#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/guest_gpu/command_processor/computeDispatchOrigin.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/pipelineLinkedStore.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#endif

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#if defined(ANYPS5_KYTY)
#include "common/fallback.h"
#endif
#include "common/file.h"
#include "common/hackNotice.h"
#include "common/hostStats.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/urgentWait.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineChainThreads.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/programLock.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#endif
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/RayQueryOracle.h"
#include "graphics/shader/recompiler/ir/passes/RayQueryResults.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};
constexpr auto SlowCreation             = std::chrono::seconds {5};
constexpr auto SlowCreationSaveInterval = std::chrono::seconds {20};
constexpr auto DriverCacheTimerPeriod   = std::chrono::milliseconds {250};
constexpr auto WaitEasePeriod           = std::chrono::seconds {1};
#if defined(ANYPS5_KYTY)
constexpr size_t MaxQueuedRehydrates = 64;
#endif

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

#if !defined(ANYPS5_KYTY)
vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}
#endif

#if defined(ANYPS5_KYTY)

static_assert(ShaderRecompiler::IR::ResourcePlan::ChainScratchSlots >= MaxPipelineChainThreads);

const PipelineChainThreadSetting& PipelineChainThreads() {
	static const auto setting = PipelineChainThreadCount(std::getenv("KYTY_PIPELINE_CHAIN_THREADS"));
	return setting;
}
#endif

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties, bool split_sets) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}{}\n", properties.vendorID, properties.deviceID,
	                   properties.driverVersion, uuid, split_sets ? ":sets3" : "");
}

#if defined(ANYPS5_KYTY)
std::string ReadDriverCacheSignature(const std::filesystem::path& path, size_t size) {
	if (!Common::File::IsFileExisting(path)) {
		return {};
	}
	Common::File file(path, Common::File::Mode::Read);
	if (file.IsInvalid()) {
		return {};
	}
	std::string signature(size, '\0');
	uint32_t    read = 0;
	file.Read(signature.data(), static_cast<uint32_t>(size), &read);
	file.Close();
	return read == size ? signature : std::string {};
}

std::filesystem::path DriverCachePath(const std::string& title_id, const std::string& signature) {
	const std::filesystem::path directory = PipelineCacheDirectory();
	const auto                  shared    = directory / (title_id + ".bin");
	const auto own = directory / fmt::format("{}.{:016x}.bin", title_id, XXH3_64bits(signature.data(), signature.size()));
	const bool shared_exists = Common::File::IsFileExisting(shared);
	if (shared_exists && ReadDriverCacheSignature(shared, signature.size()) == signature) {
		return shared;
	}
	if (shared_exists || Common::File::IsFileExisting(own)) {
		return own;
	}
	return shared;
}
#endif

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadAheadStrict(void* userdata, uint64_t address, std::span<uint32_t> values) {
	return !values.empty() && static_cast<GuestReadLog*>(userdata)->Read(address, values.data(),
	                                                                     values.size_bytes(), true);
}

struct AheadWrites {
	static constexpr size_t   Capacity        = 512;
	static constexpr uint64_t BlockShift      = 16;
	static constexpr size_t   FilterBits      = 12;
	static constexpr uint64_t MaxFilterBlocks = 4096;
	std::array<std::pair<uint64_t, uint64_t>, Capacity> ranges {};
	std::array<uint32_t, size_t {1} << FilterBits>     filter {};
	uint32_t                                            wide = 0;
	size_t                                              next = 0;

	static size_t Slot(uint64_t block) {
		return static_cast<size_t>((block * 0x9e3779b97f4a7c15ull) >> (64u - FilterBits));
	}
	void Count(uint64_t begin, uint64_t end, int delta) {
		if (begin >= end) return;
		const auto first = begin >> BlockShift;
		const auto last  = (end - 1) >> BlockShift;
		if (last - first >= MaxFilterBlocks) {
			wide = static_cast<uint32_t>(static_cast<int>(wide) + delta);
			return;
		}
		for (auto block = first; block <= last; block++) {
			auto& count = filter[Slot(block)];
			count += delta;
		}
	}
	[[nodiscard]] bool Has(uint64_t begin, uint64_t end) const {
		return std::ranges::any_of(ranges, [&](const auto& range) { return range.first == begin && range.second == end; });
	}
	void Add(uint64_t begin, uint64_t end) {
		if (Has(begin, end)) return;
		Count(ranges[next].first, ranges[next].second, -1);
		ranges[next] = {begin, end};
		Count(begin, end, 1);
		next = (next + 1) % Capacity;
	}
	[[nodiscard]] bool Contains(uint64_t address) const {
		if (wide == 0 && filter[Slot(address >> BlockShift)] == 0) return false;
		for (const auto& [begin, end]: ranges) {
			if (address >= begin && address < end) return true;
		}
		return false;
	}
};
AheadWrites                               g_ahead_writes;
std::atomic<uint64_t>                     g_ahead_writes_sequence {0};
thread_local std::unique_ptr<AheadWrites> t_ahead_writes_copy;
thread_local uint64_t                     t_ahead_writes_copied = UINT64_MAX;

AheadWrites& ThreadAheadWrites() {
	return t_ahead_writes_copy != nullptr ? *t_ahead_writes_copy : g_ahead_writes;
}

struct AheadGuestWrites {
	struct Write {
		uint64_t sequence = 0;
		uint64_t address = 0;
		uint32_t bytes = 0;
		std::array<uint32_t, 2> immediate {};
		std::shared_ptr<const std::vector<uint32_t>> owned {};
		std::shared_ptr<std::atomic_bool> publication {};
		bool known = false;

		[[nodiscard]] uint64_t End() const { return address + bytes; }
		[[nodiscard]] const uint32_t* Data() const { return owned ? owned->data() : immediate.data(); }
		[[nodiscard]] bool Published(uint64_t executed) const {
			return publication ? publication->load(std::memory_order_acquire) : sequence <= executed;
		}
		[[nodiscard]] bool Settled() const {
			return publication && publication->load(std::memory_order_acquire);
		}
	};
	static constexpr size_t   FilterBits = 12;
	static constexpr uint64_t PageShift  = 12;
	static constexpr size_t   SweepSize  = 256;
	std::deque<Write>                                           writes;
	std::unique_ptr<std::array<uint32_t, size_t {1} << FilterBits>> filter;
	size_t                                                      sequenced = 0;

	static size_t Slot(uint64_t page) {
		return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> (64u - FilterBits));
	}
	void Count(const Write& write, int delta) {
		if (!filter) filter = std::make_unique<std::array<uint32_t, size_t {1} << FilterBits>>();
		for (auto page = write.address >> PageShift; page <= (write.End() - 1) >> PageShift; page++) {
			auto& count = (*filter)[Slot(page)];
			count += delta;
		}
	}
	[[nodiscard]] bool MayTouch(uint64_t address, uint64_t size) const {
		if (writes.empty() || size == 0 || !filter) return false;
		for (auto page = address >> PageShift; page <= (address + size - 1) >> PageShift; page++) {
			if ((*filter)[Slot(page)] != 0) return true;
		}
		return false;
	}
	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const {
		if (!MayTouch(address, size)) return false;
		return std::ranges::any_of(writes, [address, size](const Write& write) {
			return write.address < address + size && address < write.End() && !write.Settled();
		});
	}
	[[nodiscard]] bool HasUnknown(uint64_t address, uint64_t size) const {
		if (!MayTouch(address, size)) return false;
		return std::ranges::any_of(writes, [address, size](const Write& write) {
			return !write.known && write.address < address + size && address < write.End() &&
			       (!write.publication || !write.publication->load(std::memory_order_acquire));
		});
	}
	bool Apply(uint64_t address, void* data, uint64_t size) const {
		if (!MayTouch(address, size)) return false;
		bool applied = false;
		for (const auto& write: writes) {
			const auto begin = std::max(address, write.address);
			const auto end   = std::min(address + size, write.End());
			if (begin >= end) continue;
			const bool settled = write.Settled();
			if (!write.known || settled) {
				if (settled) {
					Libs::LibKernel::Memory::TryReadBacking(begin,
					    static_cast<uint8_t*>(data) + (begin - address), end - begin);
				}
				continue;
			}
			std::memcpy(static_cast<uint8_t*>(data) + (begin - address),
			            reinterpret_cast<const uint8_t*>(write.Data()) + (begin - write.address),
			            end - begin);
			applied = true;
		}
		return applied;
	}
};
thread_local AheadGuestWrites t_ahead_guest_writes;

thread_local CommandScheduler* t_execute_scheduler = nullptr;
thread_local bool t_ahead_unknown_write = false;
thread_local bool t_ahead_unread_load = false;

bool WaitUnknownGuestWrites(uint64_t address, uint64_t size, bool mark_unknown = true) {
	if (!t_ahead_guest_writes.HasUnknown(address, size)) return true;
	if (t_execute_scheduler == nullptr) {
		if (mark_unknown) t_ahead_unknown_write = true;
		return false;
	}
	t_execute_scheduler->WaitGuestWrites(address, size);
	return true;
}

bool AheadPendingWrite(uint64_t address, uint32_t& value, bool& unknown) {
	auto& state = t_ahead_guest_writes;
	if (!state.MayTouch(address, sizeof(value))) return false;
	if (!WaitUnknownGuestWrites(address, sizeof(value), false)) {
		unknown = true;
		return false;
	}
	if (!Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value))) value = 0;
	return state.Apply(address, &value, sizeof(value));
}

bool ReadOrderedShaderState(void*, uint64_t address, void* data, uint64_t size) {
	WaitUnknownGuestWrites(address, size);
#if defined(ANYPS5_KYTY)
	if (t_execute_scheduler != nullptr && !t_ahead_guest_writes.MayTouch(address, size)) {
		t_execute_scheduler->WaitGuestWrites(address, size);
	}
#endif
	if (!Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) ||
	    !Libs::LibKernel::Memory::TryReadAroundGpuWrites(address, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(address), size);
	}
	t_ahead_guest_writes.Apply(address, data, size);
	return true;
}

struct GpuProducedBounds {
	static constexpr size_t                     Capacity = 256;
	std::array<std::atomic<uint64_t>, Capacity> addresses {};
	std::array<std::atomic<uint64_t>, 4>        bloom {};
	std::atomic<uint32_t>                       count {0};

	static uint64_t Mix(uint64_t address) {
		return (address ^ (address >> 17u)) * 0x9e3779b97f4a7c15ull;
	}
	[[nodiscard]] bool Contains(uint64_t address) const {
		const auto hash = Mix(address);
		const auto bit  = uint64_t {1} << ((hash >> 58u) & 63u);
		if ((bloom[(hash >> 56u) & 3u].load(std::memory_order_acquire) & bit) == 0) return false;
		const auto known = std::min<size_t>(count.load(std::memory_order_acquire), Capacity);
		for (size_t i = 0; i < known; i++) {
			if (addresses[i].load(std::memory_order_relaxed) == address) return true;
		}
		return false;
	}
	void Add(uint64_t address) {
		if (Contains(address)) return;
		const auto index = count.load(std::memory_order_relaxed);
		addresses[index % Capacity].store(address, std::memory_order_relaxed);
		count.store(index + 1, std::memory_order_release);
		const auto hash = Mix(address);
		bloom[(hash >> 56u) & 3u].fetch_or(uint64_t {1} << ((hash >> 58u) & 63u), std::memory_order_release);
	}
};
GpuProducedBounds g_gpu_produced_bounds;

void LearnGpuProducedBound(uint64_t address) {
	g_gpu_produced_bounds.Add(address);
}

bool AheadGpuProduced(uint64_t address) {
	if (!ThreadAheadWrites().Contains(address) && !g_gpu_produced_bounds.Contains(address) &&
	    !Libs::LibKernel::Memory::MayHaveGpuBytesAhead(address, sizeof(uint32_t))) {
		return false;
	}
	t_ahead_unread_load = true;
	return true;
}

void NoteAheadWrites(const ShaderRecompiler::IR::ResourcePlan&     plan,
                     const ShaderRecompiler::IR::ResourceSnapshot& resources) {
	for (size_t i = 0; i < plan.info.buffers.size() && i < resources.buffers.size(); i++) {
		const auto& descriptor = resources.buffers[i];
		if (!plan.info.buffers[i].written || descriptor.dword_count != 4u) continue;
		const uint64_t base    = descriptor.dwords[0] | (uint64_t {descriptor.dwords[1] & 0xffffu} << 32u);
		const uint32_t stride  = (descriptor.dwords[1] >> 16u) & 0x3fffu;
		const uint64_t size    = uint64_t {descriptor.dwords[2]} * (stride != 0u ? stride : 1u);
		if (base == 0 || size == 0) continue;
		if (t_ahead_writes_copy != nullptr) {
			t_ahead_writes_copy->Add(base, base + size);
			continue;
		}
		if (g_ahead_writes.Has(base, base + size)) continue;
		const auto sequence = g_ahead_writes_sequence.load(std::memory_order_relaxed);
		g_ahead_writes_sequence.store(sequence + 1, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		g_ahead_writes.Add(base, base + size);
		g_ahead_writes_sequence.store(sequence + 2, std::memory_order_release);
	}
}

void RecordAheadLoad(void* userdata, uint64_t address, uint32_t value, uint32_t flat_slot) {
	static_cast<GuestReadLog*>(userdata)->RecordLoad(address, value, flat_slot);
}

void RecordAheadLoads(void* userdata, std::span<const uint64_t> loads) {
	static_cast<GuestReadLog*>(userdata)->RecordLoads(loads);
}

class ProgramLockMaybe {
public:
#if defined(ANYPS5_KYTY)
	explicit ProgramLockMaybe(ProgramSpinLock& lock, bool take,
	                          std::source_location where = std::source_location::current())
	    : m_flag(take ? &lock.flag : nullptr) {
		if (m_flag != nullptr) ProgramLock::Acquire(*m_flag, where);
	}
	~ProgramLockMaybe() {
		if (m_flag != nullptr) ProgramLock::Release(*m_flag);
	}
#else
	explicit ProgramLockMaybe(ProgramSpinLock& lock, bool take): m_flag(take ? &lock.flag : nullptr) {
		if (m_flag == nullptr) return;
		while (m_flag->test_and_set(std::memory_order_acquire)) {
			while (m_flag->test(std::memory_order_relaxed)) {
				Common::SpinPause();
			}
		}
	}
	~ProgramLockMaybe() {
		if (m_flag != nullptr) m_flag->clear(std::memory_order_release);
	}
#endif
	ProgramLockMaybe(const ProgramLockMaybe&)            = delete;
	ProgramLockMaybe& operator=(const ProgramLockMaybe&) = delete;

private:
	std::atomic_flag* m_flag;
};

class KYTY_SCOPED_CAPABILITY ProgramLockGuard {
public:
#if defined(ANYPS5_KYTY)
	explicit ProgramLockGuard(ProgramSpinLock& lock, std::source_location where = std::source_location::current())
	    KYTY_ACQUIRE(lock) KYTY_NO_THREAD_SAFETY_ANALYSIS
	    : m_flag(&lock.flag) {
		ProgramLock::Acquire(*m_flag, where);
	}
	~ProgramLockGuard() KYTY_RELEASE() KYTY_NO_THREAD_SAFETY_ANALYSIS { ProgramLock::Release(*m_flag); }
#else
	explicit ProgramLockGuard(ProgramSpinLock& lock) KYTY_ACQUIRE(lock) KYTY_NO_THREAD_SAFETY_ANALYSIS
	    : m_flag(&lock.flag) {
		while (m_flag->test_and_set(std::memory_order_acquire)) {
			while (m_flag->test(std::memory_order_relaxed)) {
				Common::SpinPause();
			}
		}
	}
	~ProgramLockGuard() KYTY_RELEASE() KYTY_NO_THREAD_SAFETY_ANALYSIS { m_flag->clear(std::memory_order_release); }
#endif
	ProgramLockGuard(const ProgramLockGuard&)            = delete;
	ProgramLockGuard& operator=(const ProgramLockGuard&) = delete;

private:
	std::atomic_flag* m_flag;
};

thread_local bool t_ahead_unlocked = false;
#if defined(ANYPS5_KYTY)
thread_local PipelineCache::ChainRefusal t_chain_refusal = PipelineCache::ChainRefusal::Attempts;
thread_local bool t_execute_unlocked = false;
thread_local bool t_ahead_missing    = false;
struct TranslatedModule {
	uint64_t id       = 0;
	uint64_t plain    = 0;
	uint64_t shader   = 0;
	bool     fragment = false;
};
thread_local TranslatedModule t_translated_module;
thread_local std::array<const ShaderModule*, 32> t_rehydrate_compute {};
thread_local size_t                              t_rehydrate_compute_count = 0;
thread_local std::array<uint64_t, 8>             t_rehydrate_graphics {};
thread_local size_t                              t_rehydrate_graphics_count = 0;

template <typename Modules>
void RecordRehydrateCompute(const Modules& modules) {
	for (const auto& module: modules) {
		if (t_rehydrate_compute_count >= t_rehydrate_compute.size()) return;
		t_rehydrate_compute[t_rehydrate_compute_count++] = &module;
	}
}

template <typename Modules>
void RecordRehydrateGraphics(const ShaderModule* generic, const Modules& modules) {
	const auto push = [](uint64_t id) {
		if (id == 0u || t_rehydrate_graphics_count >= t_rehydrate_graphics.size()) return;
		const auto used = std::span(t_rehydrate_graphics).first(t_rehydrate_graphics_count);
		if (std::ranges::find(used, id) == used.end()) {
			t_rehydrate_graphics[t_rehydrate_graphics_count++] = id;
		}
	};
	if (generic != nullptr) {
		push(generic->id);
		return;
	}
	for (const auto& module: modules) {
		push(module.id);
		if (t_rehydrate_graphics_count >= t_rehydrate_graphics.size()) return;
	}
}
#endif

bool ReadShaderGuestMemory(void* userdata, uint64_t address, std::span<uint32_t> values) {
	const auto* heap = static_cast<const ShaderRecompiler::IR::ImageHeapSource*>(userdata);
	if (t_execute_scheduler && t_ahead_guest_writes.MayTouch(address, values.size_bytes())) {
		WaitUnknownGuestWrites(address, values.size_bytes());
		if (Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes())) {
			t_ahead_guest_writes.Apply(address, values.data(), values.size_bytes());
			return true;
		}
	}
	if (heap != nullptr && heap->ReadFallback(address, values)) return true;
#if defined(ANYPS5_KYTY)
	if (ProgramLock::Enabled()) {
		return !values.empty() && ProgramLock::TimedGuestRead(address, values);
	}
#endif
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

void SkipCallExpansionFailure(uint64_t hash, const ShaderRecompiler::ShaderSource& source) {
	Common::SkipLog::Fail(Common::SkipLog::Cause::CallTables, hash);
	Common::HackNotice::Report("dispatch whose call tables do not expand skipped",
	                           "PipelineCache::GetProgram", hash, 0, source.refresh_failure);
}

}


std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

std::filesystem::path PipelineCacheDirectory() {
	std::filesystem::path directory = "_PipelineCache";
	if (Config::RayTracingStatsEnabled() && RayTracing::NativeTraversals()) {
		directory /= "rt-stats";
	}
	return directory;
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return PipelineCacheDirectory() / (title_id + ".shaders");
}

void GuestReadLog::Append(uint64_t address, const void* data, uint32_t size, bool strict,
                          bool zero_test) {
	m_gpu_written = m_gpu_written || Libs::LibKernel::Memory::MayBeGpuWritten(address, size);
	const auto offset = static_cast<uint32_t>(m_bytes.size());
	m_bytes.insert(m_bytes.end(), static_cast<const uint8_t*>(data),
	               static_cast<const uint8_t*>(data) + size);
	if (!m_entries.empty() && !zero_test) {
		auto& last = m_entries.back();
		if (last.strict == strict && !last.zero_test && last.address + last.size == address &&
		    last.offset + last.size == offset &&
		    (!strict || last.size + size <= StrictCheckBytes)) {
			last.size += size;
			return;
		}
	}
	m_entries.push_back({.address = address, .size = size, .offset = offset, .strict = strict,
	                     .zero_test = zero_test});
}

bool GuestReadLog::Read(uint64_t address, void* data, uint64_t size, bool strict) {
	if (size == 0 || size > UINT32_MAX) {
		Fail(AheadRefusal::Read);
		return false;
	}
	if (!WaitUnknownGuestWrites(address, size)) {
		Fail(AheadRefusal::Read);
		return false;
	}
	const auto watched = strict && size >= StrictWatch::MinSize
	                         ? Libs::LibKernel::Memory::WatchStrictRead(address, size)
	                         : 0;
	if (!Libs::LibKernel::Memory::TryReadBacking(address, data, size)) {
		Fail(AheadRefusal::Read);
		return false;
	}
	const bool ahead = t_ahead_guest_writes.Apply(address, data, size);
	Append(address, data, static_cast<uint32_t>(size), strict);
	if (watched != 0 && !ahead) {
		m_entries.back().watched = watched;
	}
	return true;
}

bool GuestReadLog::ReadCallBytes(uint64_t address, std::span<uint32_t> values) {
	if (values.empty() || Libs::LibKernel::Memory::MayBeGpuWritten(address, values.size_bytes()) ||
	    Libs::LibKernel::Memory::MayHaveGpuBytesAhead(address, values.size_bytes())) {
		Fail(AheadRefusal::Calls);
		return false;
	}
	return Read(address, values.data(), values.size_bytes(), true);
}

void GuestReadLog::RecordLoad(uint64_t address, uint32_t value, uint32_t flat_slot) {
	if (flat_slot == ShaderRecompiler::IR::ZeroTestSlot) {
		Append(address, &value, sizeof(value), false, true);
		return;
	}
	if (ShaderRecompiler::IR::IsDescriptorSlot(flat_slot)) {
		const auto source = ShaderRecompiler::IR::DescriptorSlotSource(flat_slot);
		const auto word   = ShaderRecompiler::IR::DescriptorSlotWord(flat_slot);
		const auto kind   = m_plan != nullptr && source < m_plan->descriptor_refresh.size()
		                        ? m_plan->descriptor_refresh[source]
		                        : ShaderRecompiler::IR::DescriptorRefresh::None;
		const auto offset = static_cast<uint32_t>(m_bytes.size());
		Append(address, &value, sizeof(value), false);
		const auto mask = ShaderRecompiler::IR::DescriptorRefreshMask(kind, word);
		if (mask != 0) {
			auto&      entry = m_entries.back();
			const auto index = static_cast<uint32_t>(m_words.size());
			m_words.push_back(
			    {.offset = offset, .stage = m_stage, .source = source, .word = word, .mask = mask});
			if (entry.words_begin == entry.words_end) {
				entry.words_begin = index;
			}
			entry.words_end = index + 1;
		}
		return;
	}
	if (flat_slot != ShaderRecompiler::IR::NoFlatSlot) {
		AddFlatLoad(address, flat_slot);
		return;
	}
	Append(address, &value, sizeof(value), false);
}

void GuestReadLog::AddFlatLoad(uint64_t address, uint32_t flat_slot) {
	const bool unread = (flat_slot & ShaderRecompiler::IR::UnreadFlatSlotFlag) != 0;
	const auto slot   = flat_slot & ~ShaderRecompiler::IR::UnreadFlatSlotFlag;
	if (!unread && !m_flat_loads.empty()) {
		auto&      last = m_flat_loads.back();
		const auto next = last.address + uint64_t {last.count} * sizeof(uint32_t);
		if (!last.unread && last.stage == m_stage && next == address && last.slot + last.count == slot &&
		    (address & 0xfffu) != 0) {
			last.count++;
			return;
		}
	}
	m_flat_loads.push_back({.address = address, .stage = m_stage, .slot = slot, .count = 1, .unread = unread});
}

void GuestReadLog::RecordLoads(std::span<const uint64_t> loads) {
	auto bytes_end = m_bytes.size();
	m_bytes.resize(bytes_end + loads.size() / 2u * sizeof(uint32_t));
	const auto append = [&](uint64_t address, uint32_t value, bool zero_test) {
		m_gpu_written =
		    m_gpu_written || Libs::LibKernel::Memory::MayBeGpuWritten(address, sizeof(value));
		const auto offset = static_cast<uint32_t>(bytes_end);
		std::memcpy(m_bytes.data() + bytes_end, &value, sizeof(value));
		bytes_end += sizeof(value);
		if (!m_entries.empty() && !zero_test) {
			auto& last = m_entries.back();
			if (!last.strict && !last.zero_test && last.address + last.size == address &&
			    last.offset + last.size == offset) {
				last.size += sizeof(value);
				return;
			}
		}
		m_entries.push_back({.address = address, .size = sizeof(value), .offset = offset,
		                     .strict = false, .zero_test = zero_test});
	};
	for (size_t i = 0; i + 1 < loads.size(); i += 2) {
		const auto address = loads[i];
		if (address < ShaderRecompiler::IR::SrtGuestMemoryStart) {
			continue;
		}
		const auto value     = static_cast<uint32_t>(loads[i + 1]);
		const auto flat_slot = static_cast<uint32_t>(loads[i + 1] >> 32u);
		if (flat_slot == ShaderRecompiler::IR::ZeroTestSlot) {
			append(address, value, true);
			continue;
		}
		if (ShaderRecompiler::IR::IsDescriptorSlot(flat_slot)) {
			const auto source = ShaderRecompiler::IR::DescriptorSlotSource(flat_slot);
			const auto word   = ShaderRecompiler::IR::DescriptorSlotWord(flat_slot);
			const auto kind   = m_plan != nullptr && source < m_plan->descriptor_refresh.size()
			                        ? m_plan->descriptor_refresh[source]
			                        : ShaderRecompiler::IR::DescriptorRefresh::None;
			const auto offset = static_cast<uint32_t>(bytes_end);
			append(address, value, false);
			const auto mask = ShaderRecompiler::IR::DescriptorRefreshMask(kind, word);
			if (mask != 0) {
				auto&      entry = m_entries.back();
				const auto index = static_cast<uint32_t>(m_words.size());
				m_words.push_back(
				    {.offset = offset, .stage = m_stage, .source = source, .word = word, .mask = mask});
				if (entry.words_begin == entry.words_end) {
					entry.words_begin = index;
				}
				entry.words_end = index + 1;
			}
			continue;
		}
		if (flat_slot != ShaderRecompiler::IR::NoFlatSlot) {
			AddFlatLoad(address, flat_slot);
			continue;
		}
		append(address, value, false);
	}
	m_bytes.resize(bytes_end);
}

#if defined(ANYPS5_KYTY)
static bool FlatWordsReadOnCpu(const ShaderRecompiler::IR::CompiledShaderInfo& program, uint32_t slot, uint32_t count) {
	const auto& info = program.info;
	if (info.ray_query || info.bvh || !info.ray_query_reach.empty() ||
	    program.bindings.ray_query_dword != ShaderRecompiler::IR::PushData::NoStart) {
		return true;
	}
	const auto within = [&](uint32_t word) { return word >= slot && word - slot < count; };
	for (const auto& [low, high]: info.address_bases) {
		if (within(low) || within(high)) return true;
	}
	using ShaderRecompiler::IR::BdaReadWord;
	for (const auto& span: program.bda_read_plan.spans) {
		if ((span.low.kind == BdaReadWord::Kind::Flat && within(span.low.value)) ||
		    (span.high.kind == BdaReadWord::Kind::Flat && within(span.high.value))) {
			return true;
		}
	}
	return false;
}

static void ReadDeferredSlotsWithoutGpuWrites(std::vector<uint32_t>& flat) {
	auto&  deferred = ShaderRecompiler::IR::SrtDeferredSlotsOfThread();
	size_t kept     = 0;
	for (size_t i = 0; i < deferred.size(); ++i) {
		const auto [address, slot] = deferred[i];
		if (slot >= flat.size()) continue;
		if (Libs::LibKernel::Memory::MayFaultOnGpuRead(address, sizeof(uint32_t))) {
			deferred[kept++] = deferred[i];
			continue;
		}
		uint32_t value = 0;
		ReadOrderedShaderState(nullptr, address, &value, sizeof(value));
		flat[slot] = value;
	}
	deferred.resize(kept);
}

static bool HasFlattenedSrtBinding(const ShaderRecompiler::IR::CompiledShaderInfo& program) {
	return program.bindings.descriptor_counts[static_cast<size_t>(
	           ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt)] != 0;
}

static void PartitionDeferredFlatSlots(const ShaderModule& module, size_t flat_size,
                                       std::vector<std::pair<uint64_t, uint32_t>>&       cpu_reads,
                                       std::vector<ShaderRecompiler::IR::GpuFlatLoad>&   gpu_loads) {
	gpu_loads.clear();
	auto& deferred = ShaderRecompiler::IR::SrtDeferredSlotsOfThread();
	if (deferred.empty()) return;
	const bool has_flat = HasFlattenedSrtBinding(module.info);
	for (const auto& [address, slot]: deferred) {
		if (slot >= flat_size) continue;
		if (has_flat && !FlatWordsReadOnCpu(module.info, slot, 1u) &&
		    Libs::LibKernel::Memory::MayFaultOnGpuRead(address, sizeof(uint32_t))) {
			if (!gpu_loads.empty()) {
				auto& back = gpu_loads.back();
				if (back.address + back.count * sizeof(uint32_t) == address && back.slot + back.count == slot) {
					++back.count;
					continue;
				}
			}
			gpu_loads.push_back({address, slot, 1u});
		} else {
			cpu_reads.emplace_back(address, slot);
		}
	}
	deferred.clear();
}

static void ReadDeferredCpuSlots(std::span<const std::pair<uint64_t, uint32_t>> cpu_reads,
                                 std::vector<uint32_t>&                           flat) {
	for (const auto& [address, slot]: cpu_reads) {
		uint32_t value = 0;
		ReadOrderedShaderState(nullptr, address, &value, sizeof(value));
		flat[slot] = value;
	}
}

static bool InSelfSizedHeader(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              const ShaderRecompiler::IR::ResourceSnapshot& snapshot, uint64_t address, uint64_t bytes) {
	const auto& user = snapshot.user_data;
	const auto  word = [&](uint32_t reg, uint32_t& value) {
		const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
		if (reg < program.user_data_base || index >= user.size()) return false;
		value = user[index];
		return true;
	};
	for (const auto& buffer: program.info.self_sized_buffers) {
		uint32_t low  = 0;
		uint32_t high = 0;
		if (!word(buffer.base_low_register, low) || !word(buffer.base_high_register, high)) continue;
		const auto base = low | (uint64_t {high & 0xffffu} << 32u);
		if (base != 0 && address >= base && address - base < RenderContext::SelfSizedHeaderBytes &&
		    bytes <= RenderContext::SelfSizedHeaderBytes - (address - base)) {
			return true;
		}
	}
	return false;
}

void GuestReadLog::NoteDeferredLoads(std::span<uint64_t> addresses) {
	std::ranges::sort(addresses);
	for (auto& load: m_flat_loads) {
		if (load.stage != m_stage || load.deferred) continue;
		const auto first = std::ranges::lower_bound(addresses, load.address);
		if (first == addresses.end() || *first - load.address >= uint64_t {load.count} * sizeof(uint32_t)) continue;
		load.deferred = true;
		m_deferred_words += load.count;
	}
}

void GuestReadLog::NoteAroundLoads(std::span<uint64_t> addresses) {
	if (addresses.empty()) return;
	std::ranges::sort(addresses);
	for (auto& entry: m_entries) {
		if (entry.strict) continue;
		const auto first = std::ranges::lower_bound(addresses, entry.address);
		if (first == addresses.end() || *first - entry.address >= entry.size) continue;
		entry.around = true;
		m_around     = true;
	}
}

void GuestReadLog::RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot>                resources,
                                    bool                                                             gpu_copies_allowed,
                                    std::span<const ShaderRecompiler::IR::CompiledShaderInfo* const> programs) const {
	m_deferred_gpu_words = 0;
#else
void GuestReadLog::RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources,
                                    bool gpu_copies) const {
#endif
	for (auto& snapshot: resources) {
		snapshot.gpu_flat_loads.clear();
	}
	auto&      checked = m_checked;
	const auto gen     = m_checked_gen != 0 ? m_checked_gen : NextCheckedGen();
	for (const auto& load: m_flat_loads) {
		if (load.stage >= resources.size() ||
		    uint64_t {load.slot} + load.count > resources[load.stage].flattened_srt.size()) {
			continue;
		}
#if defined(ANYPS5_KYTY)
		const ShaderRecompiler::IR::CompiledShaderInfo* stage_program =
		    load.stage < programs.size() ? programs[load.stage] : nullptr;
		const bool gpu_copies =
		    gpu_copies_allowed && stage_program != nullptr && HasFlattenedSrtBinding(*stage_program) &&
		    !FlatWordsReadOnCpu(*stage_program, load.slot, load.count);
#endif
		const auto page_index = load.address >> 12u;
		auto&      page       = checked[CheckedPageSlot(page_index)];
		if (page.gen != gen || page.page != page_index) {
			const auto queried = Libs::LibKernel::Memory::QueryAroundBackingPage(load.address);
			page.page          = page_index;
			page.gen           = gen;
			page.owned         = queried.gpu_owned;
			page.backing       = queried.backing;
		}
		auto*      values = resources[load.stage].flattened_srt.data() + load.slot;
		const auto bytes  = load.count * sizeof(uint32_t);
#if defined(ANYPS5_KYTY)
		const bool header =
		    stage_program != nullptr && InSelfSizedHeader(*stage_program, resources[load.stage], load.address, bytes);
#else
		const bool header = false;
#endif
		if (gpu_copies && (header || (page.owned && page.backing != nullptr &&
		                              Libs::LibKernel::Memory::HasGpuWrittenBytes(load.address, bytes)))) {
			resources[load.stage].gpu_flat_loads.push_back({load.address, load.slot, load.count});
#if defined(ANYPS5_KYTY)
			if (load.deferred) m_deferred_gpu_words += load.count;
#endif
			continue;
		}
		if (t_ahead_guest_writes.Overlaps(load.address, bytes) ||
		    (t_execute_scheduler != nullptr && t_execute_scheduler->HasPendingGuestOperations(load.address, bytes))) {
			ReadOrderedShaderState(nullptr, load.address, values, bytes);
			continue;
		}
		const bool around =
		    page.owned &&
		    (page.backing != nullptr ? Libs::LibKernel::Memory::TryReadAroundGpuWritesOnPage(
		                                   load.address, values, bytes, page.backing)
		                             : Libs::LibKernel::Memory::TryReadAroundGpuWrites(
		                                   load.address, values, bytes));
		if (!around) {
			if (gpu_copies && page.owned && page.backing != nullptr) {
				resources[load.stage].gpu_flat_loads.push_back({load.address, load.slot, load.count});
#if defined(ANYPS5_KYTY)
				if (load.deferred) m_deferred_gpu_words += load.count;
#endif
				continue;
			}
			if (page.owned || ((load.address ^ (load.address + bytes - 1)) >> 12u) != 0) {
				ReadOrderedShaderState(nullptr, load.address, values, bytes);
			} else {
				std::memcpy(values, reinterpret_cast<const void*>(load.address), bytes);
			}
		}
	}
}

void GuestReadLog::ReadNow(const Entry& entry, uint8_t* bytes) const {
	ReadOrderedShaderState(nullptr, entry.address, bytes, entry.size);
}

bool GuestReadLog::ZeroTestHolds(const Entry& entry) const {
	uint32_t previous = 0;
	uint32_t current  = 0;
	std::memcpy(&previous, m_bytes.data() + entry.offset, sizeof(previous));
	if (Libs::LibKernel::Memory::MayFaultOnGpuRead(entry.address, sizeof(current))) {
		LearnGpuProducedBound(entry.address);
	}
	ReadNow(entry, reinterpret_cast<uint8_t*>(&current));
	return (current != 0) == (previous != 0);
}

bool GuestReadLog::OnlyRefreshableBitsChanged(const Entry& entry) const {
	static thread_local std::vector<uint8_t> now;
	now.resize(entry.size);
	ReadNow(entry, now.data());
	const auto* recorded = m_bytes.data() + entry.offset;
	auto        word     = entry.words_begin;
	for (uint32_t done = 0; done < entry.size; done += sizeof(uint32_t)) {
		uint32_t current  = 0;
		uint32_t previous = 0;
		const auto bytes  = std::min<uint32_t>(entry.size - done, sizeof(uint32_t));
		std::memcpy(&current, now.data() + done, bytes);
		std::memcpy(&previous, recorded + done, bytes);
		while (word < entry.words_end && m_words[word].offset < entry.offset + done) {
			word++;
		}
		const auto mask = word < entry.words_end && m_words[word].offset == entry.offset + done
		                      ? m_words[word].mask
		                      : 0u;
		if (((current ^ previous) & ~mask) != 0) {
			return false;
		}
	}
	return true;
}

bool GuestReadLog::DwordAligned() const {
	return std::ranges::all_of(m_entries, [](const Entry& entry) {
		return entry.address % 4u == 0 && entry.size % 4u == 0 && entry.offset % 4u == 0;
	});
}

bool GuestReadLog::FirstMismatch(uint32_t& index, uint64_t& address, uint32_t& size, uint32_t& old_value,
                                 uint32_t& new_value) const {
	static thread_local std::vector<uint8_t> now;
	for (uint32_t i = 0; i < m_entries.size(); ++i) {
		const auto& entry = m_entries[i];
		const auto* recorded = m_bytes.data() + entry.offset;
		if (entry.zero_test) {
			if (!ZeroTestHolds(entry)) {
				index = i; address = entry.address; size = entry.size;
				std::memcpy(&old_value, recorded, 4);
				ReadNow(entry, reinterpret_cast<uint8_t*>(&new_value));
				return true;
			}
			continue;
		}
		now.resize(entry.size);
		if (entry.strict) {
			if (!Libs::LibKernel::Memory::TryReadGpuCleanBacking(entry.address, now.data(), entry.size)) now.assign(entry.size, 0xcd);
		} else {
			ReadNow(entry, now.data());
		}
		if (std::memcmp(now.data(), recorded, entry.size) == 0) continue;
		if (entry.words_begin != entry.words_end && OnlyRefreshableBitsChanged(entry)) continue;
		index = i; address = entry.address; size = entry.size;
		for (uint32_t at = 0; at + 4 <= entry.size; at += 4) {
			std::memcpy(&old_value, recorded + at, 4);
			std::memcpy(&new_value, now.data() + at, 4);
			if (old_value != new_value) break;
		}
		return true;
	}
	return false;
}

uint32_t GuestReadLog::WordAt(size_t index) const {
	uint32_t value = 0;
	std::memcpy(&value, m_bytes.data() + index * 4u, 4);
	return value;
}

void GuestReadLog::SetWord(size_t index, uint32_t value) {
	std::memcpy(m_bytes.data() + index * 4u, &value, 4);
}

bool GuestReadLog::SameReads(const GuestReadLog& other) const {
	return m_entries.size() == other.m_entries.size() &&
	       std::ranges::equal(m_entries, other.m_entries, [](const Entry& a, const Entry& b) {
		       return a.address == b.address && a.size == b.size && a.offset == b.offset &&
		              a.strict == b.strict && a.zero_test == b.zero_test;
	       });
}

bool GuestReadLog::CollectChanges(std::vector<std::pair<uint32_t, uint32_t>>& changed) const {
	if (m_failed) {
		return false;
	}
	static thread_local std::vector<uint8_t> current;
	for (const auto& entry: m_entries) {
		if (entry.address % 4u != 0 || entry.size % 4u != 0 || entry.offset % 4u != 0) {
			return false;
		}
		const auto* recorded = m_bytes.data() + entry.offset;
		current.resize(entry.size);
		if (entry.strict) {
			if (!Libs::LibKernel::Memory::TryReadGpuCleanBacking(entry.address, current.data(),
			                                                     entry.size)) {
				return false;
			}
		} else {
			ReadNow(entry, current.data());
		}
		if (std::memcmp(current.data(), recorded, entry.size) == 0) {
			continue;
		}
		for (uint32_t at = 0; at < entry.size; at += 4u) {
			uint32_t now = 0, before = 0;
			std::memcpy(&now, current.data() + at, 4);
			std::memcpy(&before, recorded + at, 4);
			if (now != before) {
				changed.emplace_back((entry.offset + at) / 4u, now);
			}
		}
	}
	return true;
}

void GuestReadLog::RefreshDescriptorWords(
    std::span<ShaderRecompiler::IR::ResourceSnapshot>          resources,
    std::span<const ShaderRecompiler::IR::ResourcePlan* const> plans,
    std::span<std::vector<DeferredHeapRequest>>                heap_requests) const {
	using ShaderRecompiler::IR::DescriptorRefresh;
	static thread_local std::vector<uint8_t> now;
	for (const auto index: m_refresh) {
		const auto& entry = m_entries[index];
		now.resize(entry.size);
		ReadNow(entry, now.data());
		for (uint32_t w = entry.words_begin; w < entry.words_end; w++) {
			const auto& load = m_words[w];
			uint32_t    value    = 0;
			uint32_t    previous = 0;
			std::memcpy(&value, now.data() + (load.offset - entry.offset), sizeof(value));
			std::memcpy(&previous, m_bytes.data() + load.offset, sizeof(previous));
			if (value == previous || load.stage >= resources.size() || load.stage >= plans.size() ||
			    plans[load.stage] == nullptr) {
				continue;
			}
			const auto& plan     = *plans[load.stage];
			auto&       snapshot = resources[load.stage];
			ShaderRecompiler::IR::ReadySrtWalker(plan);
			const auto flat_word = uint64_t {load.source} * 8u + load.word;
			if (flat_word < plan.descriptor_word_flat.size() &&
			    plan.descriptor_word_flat[flat_word] < snapshot.flattened_srt.size()) {
				snapshot.flattened_srt[plan.descriptor_word_flat[flat_word]] = value;
			}
			const auto refresh = [&](ShaderRecompiler::IR::DescriptorValue& descriptor) {
				if (load.word >= descriptor.dword_count ||
				    std::ranges::all_of(descriptor.dwords, [](uint32_t dword) { return dword == 0; })) {
					return;
				}
				descriptor.dwords[load.word] =
				    (descriptor.dwords[load.word] & ~load.mask) | (value & load.mask);
			};
			const auto kind = load.source < plan.descriptor_refresh.size()
			                      ? plan.descriptor_refresh[load.source]
			                      : DescriptorRefresh::None;
			if (kind == DescriptorRefresh::Buffer) {
				for (uint32_t k = 0; k < plan.info.buffers.size() && k < snapshot.buffers.size(); ++k) {
					if (plan.info.buffers[k].source == load.source) refresh(snapshot.buffers[k]);
				}
			} else if (kind == DescriptorRefresh::Image) {
				for (uint32_t k = 0; k < plan.info.images.size() && k < snapshot.images.size(); ++k) {
					if (plan.info.images[k].source != load.source) continue;
					refresh(snapshot.images[k]);
					if (load.stage < heap_requests.size()) {
						for (auto& request: heap_requests[load.stage]) {
							if (request.kind == DeferredHeapRequest::Kind::List && request.resource == k &&
							    request.values.size() == 1u) {
								refresh(request.values[0]);
							}
						}
					}
				}
			}
		}
	}
	m_refresh.clear();
}

static bool SameGuestBytes(const void* guest, const uint8_t* recorded, uint32_t size) {
	const auto load = [](const void* address, uint32_t offset, auto value) {
		std::memcpy(&value, static_cast<const uint8_t*>(address) + offset, sizeof(value));
		return value;
	};
	switch (size) {
		case 4: return load(guest, 0, uint32_t {}) == load(recorded, 0, uint32_t {});
		case 8: return load(guest, 0, uint64_t {}) == load(recorded, 0, uint64_t {});
		case 16:
			return ((load(guest, 0, uint64_t {}) ^ load(recorded, 0, uint64_t {})) |
			        (load(guest, 8, uint64_t {}) ^ load(recorded, 8, uint64_t {}))) == 0;
		case 32:
			return ((load(guest, 0, uint64_t {}) ^ load(recorded, 0, uint64_t {})) |
			        (load(guest, 8, uint64_t {}) ^ load(recorded, 8, uint64_t {})) |
			        (load(guest, 16, uint64_t {}) ^ load(recorded, 16, uint64_t {})) |
			        (load(guest, 24, uint64_t {}) ^ load(recorded, 24, uint64_t {}))) == 0;
		default: return std::memcmp(guest, recorded, size) == 0;
	}
}

bool GuestReadLog::StillValid() const {
	m_refresh.clear();
	m_stale = StaleRead::None;
	if (m_failed) {
		m_stale = StaleRead::Failed;
		return false;
	}
	std::array<uint8_t, StrictCheckBytes> buffer {};
	auto&      checked = m_checked;
	const auto gen     = NextCheckedGen();
	const auto refreshable = [&](const Entry& entry) {
		if (entry.words_begin == entry.words_end || !OnlyRefreshableBitsChanged(entry)) {
			return false;
		}
		m_refresh.push_back(static_cast<uint32_t>(&entry - m_entries.data()));
		return true;
	};
	for (const auto& entry: m_entries) {
		const auto* recorded = m_bytes.data() + entry.offset;
		if (entry.zero_test) {
			if (!ZeroTestHolds(entry)) {
				m_stale = entry.around ? StaleRead::AroundGpuWrite : StaleRead::ZeroTest;
				return false;
			}
			continue;
		}
		if (t_ahead_guest_writes.Overlaps(entry.address, entry.size)) {
			bool equal = true;
			for (uint32_t done = 0; equal && done < entry.size; done += buffer.size()) {
				const auto size = std::min<uint64_t>(entry.size - done, buffer.size());
				ReadOrderedShaderState(nullptr, entry.address + done, buffer.data(), size);
				equal = std::memcmp(buffer.data(), recorded + done, size) == 0;
			}
			if (!equal && (entry.strict || !refreshable(entry))) {
				m_stale = entry.strict ? StaleRead::Strict : StaleRead::CpuWrite;
				return false;
			}
			continue;
		}
		if (!entry.strict) {
			const auto  first_page   = entry.address >> 12u;
			const auto  last_page    = (entry.address + entry.size - 1) >> 12u;
			bool        gpu_owned    = false;
			const auto* page_backing = static_cast<const uint8_t*>(nullptr);
			if (first_page == last_page) {
				auto& page = checked[CheckedPageSlot(first_page)];
				if (page.gen != gen || page.page != first_page) {
					const auto queried = Libs::LibKernel::Memory::QueryAroundBackingPage(entry.address);
					page.page          = first_page;
					page.gen           = gen;
					page.owned         = queried.gpu_owned;
					page.backing       = queried.backing;
				}
				gpu_owned    = page.owned;
				page_backing = page.backing;
			} else {
				gpu_owned = Libs::LibKernel::Memory::MayFaultOnGpuRead(entry.address, entry.size);
			}
			bool around = gpu_owned;
			for (uint32_t done = 0; around && done < entry.size; done += sizeof(buffer)) {
				const auto bytes = std::min<uint32_t>(entry.size - done, sizeof(buffer));
				around           = page_backing != nullptr
				                       ? Libs::LibKernel::Memory::TryReadAroundGpuWritesOnPage(
				                             entry.address + done, buffer.data(), bytes, page_backing)
				                       : Libs::LibKernel::Memory::TryReadAroundGpuWrites(
				                             entry.address + done, buffer.data(), bytes);
				if (around && std::memcmp(buffer.data(), recorded + done, bytes) != 0) {
					if (!refreshable(entry)) {
						m_stale = entry.around ? StaleRead::AroundGpuWrite : StaleRead::GpuWrite;
						return false;
					}
					break;
				}
			}
			if (around) {
				continue;
			}
			if (gpu_owned) {
				for (uint32_t done = 0; done + sizeof(uint32_t) <= entry.size; done += sizeof(uint32_t)) {
					if (Libs::LibKernel::Memory::HasGpuWrittenBytes(entry.address + done, sizeof(uint32_t))) {
						LearnGpuProducedBound(entry.address + done);
					}
				}
			}
			if (!SameGuestBytes(reinterpret_cast<const void*>(entry.address), recorded,
			                    entry.size) &&
			    !refreshable(entry)) {
				m_stale = entry.around ? StaleRead::AroundGpuWrite : StaleRead::CpuWrite;
				return false;
			}
			continue;
		}
		if (!Libs::LibKernel::Memory::GpuCleanBackingEqualsSince(entry.address, recorded, entry.size, entry.watched,
		                                                        ParallelEqual)) {
			m_stale = StaleRead::Strict;
			return false;
		}
	}
	return true;
}

#if !defined(ANYPS5_KYTY)
bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}
#endif

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

void PipelineCache::Program::UseLinkedPlan(ShaderRecompiler::IR::ResourcePlan plan) {
	auto next = std::make_shared<const ShaderRecompiler::IR::ResourcePlan>(std::move(plan));
	if (!call_source || call_source->expand_calls || !call_source->linked) {
		resource_plan = std::move(next);
		PublishAheadCallSnapshot();
		return;
	}
	const auto code     = FunctionCode();
	auto       previous = std::exchange(plan_code, std::vector<uint32_t>(code.begin(), code.end()));
	auto       parked   = std::exchange(resource_plan, std::move(next));
	std::erase_if(linked_plans, [&](const LinkedPlan& kept) { return kept.function_code == plan_code; });
	KeepLinkedPlan(previous, std::move(parked));
	PublishAheadCallSnapshot();
}

void PipelineCache::Program::KeepLinkedPlan(std::span<const uint32_t>                                 code,
                                            std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> plan) {
	const auto same = [&](std::span<const uint32_t> other) { return std::ranges::equal(other, code); };
	if (!plan || code.empty() || same(plan_code) || linked_plans.size() >= LinkedPlanCap ||
	    std::ranges::any_of(linked_plans, [&](const LinkedPlan& kept) { return same(kept.function_code); })) {
		return;
	}
	linked_plans.push_back({.function_code = {code.begin(), code.end()}, .plan = std::move(plan)});
}

bool PipelineCache::Program::RestoreLinkedPlan() {
	if (!call_source || call_source->expand_calls || !call_source->linked || plan_code.empty()) return false;
	const auto code = FunctionCode();
	if (!std::ranges::equal(plan_code, code)) {
		const auto found = std::ranges::find_if(linked_plans, [&](const LinkedPlan& kept) {
			return std::ranges::equal(kept.function_code, code);
		});
		if (found == linked_plans.end()) return false;
		std::swap(resource_plan, found->plan);
		std::swap(plan_code, found->function_code);
	}
	PublishAheadCallSnapshot();
	return true;
}

void PipelineCache::Program::PublishAheadCallSnapshot() {
	if (!call_source || call_source->refresh_failed || !call_source->linked.has_value()) {
		ahead_call_snapshot.reset();
		return;
	}
	auto snapshot          = std::make_shared<AheadCallSnapshot>();
	snapshot->expand_calls = call_source->expand_calls;
	if (call_source->expand_calls) {
		if (!expand_cache) {
			ahead_call_snapshot.reset();
			return;
		}
		snapshot->expand_base      = expand_cache->base;
		snapshot->expand_user_data = expand_cache->user_data;
		snapshot->expand_reads     = expand_cache->reads;
	} else {
		snapshot->call_targets = &call_source->call_targets;
		snapshot->call_sites.reserve(call_source->calls.size());
		for (size_t i = 0; i < call_source->calls.size(); ++i) {
			const auto& function = call_source->linked->functions[i];
			const auto  expected = std::span(call_source->linked->code).subspan(function.offset, function.size);
			snapshot->call_sites.push_back({.target   = call_source->calls[i].target,
			                                .expected = {expected.begin(), expected.end()}});
		}
	}
	snapshot->call_words = call_source->call_words;
	snapshot->source_reads = call_source->reads;
	const auto code      = FunctionCode();
	snapshot->function_code.assign(code.begin(), code.end());
	ahead_call_snapshot = std::move(snapshot);
}

#if defined(ANYPS5_KYTY)
bool PipelineCache::Program::Failed(const ShaderRecompiler::IR::ResourceSpecialization& candidate,
                                    uint32_t push_data_cursor) const {
	return std::ranges::any_of(failed_variants, [&](const FailedVariant& variant) {
		return variant.push_data_cursor == push_data_cursor && variant.specialization == candidate &&
		       std::ranges::equal(variant.function_code, FunctionCode());
	});
}

void PipelineCache::Program::NoteFailed(uint32_t push_data_cursor) {
	const auto code = FunctionCode();
	failed_variants.push_back({.specialization   = specialization,
	                           .push_data_cursor = push_data_cursor,
	                           .function_code    = {code.begin(), code.end()}});
}

bool PipelineCache::Program::SpeculativeFailed(const ShaderRecompiler::IR::ResourceSpecialization& candidate,
                                               uint32_t push_data_cursor) const {
	return speculative_failures.size() >= SpeculativeFailureCap ||
	       std::ranges::any_of(speculative_failures, [&](const FailedVariant& variant) {
		       return variant.push_data_cursor == push_data_cursor && variant.specialization == candidate &&
		              std::ranges::equal(variant.function_code, FunctionCode());
	       });
}

void PipelineCache::Program::NoteSpeculativeFailure(
    const ShaderRecompiler::IR::ResourceSpecialization& failed, uint32_t push_data_cursor) {
	if (SpeculativeFailed(failed, push_data_cursor)) return;
	const auto code = FunctionCode();
	speculative_failures.push_back({.specialization   = failed,
	                                .push_data_cursor = push_data_cursor,
	                                .function_code    = {code.begin(), code.end()}});
}

PipelineCache::Program::Speculation PipelineCache::Program::JudgeSpeculativeCompile(
    ShaderType stage, const ShaderRecompiler::IR::ResourceSpecialization& candidate, uint32_t push_data_cursor,
    bool unread) {
	if (unread && !Common::Fallback::Containable()) return Speculation::Uncontained;
	if (SpeculativeFailed(candidate, push_data_cursor)) return Speculation::Kept;
	if (!ShaderRecompiler::IR::SpecializedBuffersValid(candidate, stage == ShaderType::Compute)) {
		NoteSpeculativeFailure(candidate, push_data_cursor);
		return Speculation::Refused;
	}
	return Speculation::Compile;
}

bool PipelineCache::TakesSpeculativeCompile(Program& program, const ProgramKey& key,
                                            const ShaderRecompiler::IR::ResourceSpecialization& candidate,
                                            uint32_t push_data_cursor, bool unread) {
	switch (program.JudgeSpeculativeCompile(key.stage, candidate, push_data_cursor, unread)) {
		case Program::Speculation::Compile: return true;
		case Program::Speculation::Kept: m_speculative_skipped.fetch_add(1, std::memory_order_relaxed); break;
		case Program::Speculation::Refused:
			m_speculative_refused.fetch_add(1, std::memory_order_relaxed);
			Common::HackNotice::Report("compile ahead refused: a buffer descriptor no program of this stage compiles",
			                           "PipelineCache::TakesSpeculativeCompile", key.hash, 0);
			break;
		case Program::Speculation::Uncontained: break;
	}
	return false;
}

ShaderModule* PipelineCache::Program::ShareModule(const ShaderRecompiler::IR::ResourceSpecialization& requested,
                                                  const ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
                                                  uint32_t push_data_cursor, bool calls,
                                                  std::span<const uint32_t> code) {
	if (!ShaderRecompiler::IR::SharesEmptyBuffers()) return nullptr;
	for (const auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (candidate.shared_variant || candidate.linked_prepared ||
		    layout.push_data_start_dword !=
		        ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, layout.ShaderDataDwords()) ||
		    (calls && !std::ranges::equal(candidate.function_code, code)) ||
		    !ShaderRecompiler::IR::SharesModuleCode(*resource_plan, snapshot, requested, candidate.specialization)) {
			continue;
		}
		auto& shared          = modules.emplace_back(candidate);
		shared.specialization = requested;
		shared.shared_variant = true;
		static const bool logged = [] {
			const char* value = std::getenv("KYTY_SHADER_VARIANT_LOG");
			return value != nullptr && (std::strcmp(value, "1") == 0 || std::strcmp(value, "2") == 0);
		}();
		if (logged) {
			PipelineCacheLog("[kyty-variant] share stage={} shader={:016x} module={:016x} @{}",
			                 ShaderRecompiler::StageName(resource_plan->stage), resource_plan->shader_hash, shared.id,
			                 std::chrono::steady_clock::now().time_since_epoch().count());
		}
		return &shared;
	}
	return nullptr;
}

void PipelineCache::Program::PromoteEmptyBuffers(const ShaderRecompiler::IR::ResourceSnapshot& snapshot,
                                                 ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                                 uint32_t push_data_cursor) const {
	if (!ShaderRecompiler::IR::SharesEmptyBuffers()) return;
	auto promoted = specialization;
	bool changed  = false;
	for (const auto& module: modules) {
		const auto& candidate = module.specialization.buffers;
		if (module.shared_variant || module.linked_prepared || candidate.size() != promoted.buffers.size()) continue;
		for (uint32_t i = 0; i < candidate.size(); i++) {
			const auto& form = candidate[i];
			if (form.zero_stride_oob || form.scalar_empty || form == specialization.buffers[i] ||
			    promoted.buffers[i] != specialization.buffers[i] ||
			    !ShaderRecompiler::IR::EmptyBufferServes(*resource_plan, snapshot, i, specialization.buffers[i],
			                                             form)) {
				continue;
			}
			promoted.buffers[i] = form;
			changed             = true;
		}
	}
	if (changed && !Failed(promoted, push_data_cursor)) {
		specialization = std::move(promoted);
	}
}
#endif

void PipelineCache::Program::RefreshExpandedShaderSource(ShaderRecompiler::ShaderSource& source,
                                                          std::unique_ptr<ExpandCache>& cache,
                                                          const ShaderRecompiler::IR::SrtRuntime& runtime) {
	if (cache && runtime.read_specialization_memory && source.linked && !source.refresh_failed &&
	    cache->base == runtime.shader_base && std::ranges::equal(cache->user_data, runtime.user_data)) {
		std::vector<uint32_t> observed;
		const bool unchanged = std::ranges::all_of(cache->reads, [&](const ExpandReadSnapshot& read) {
			observed.resize(read.words.size());
			return runtime.read_specialization_memory(runtime.userdata, read.address, observed) &&
			       observed == read.words;
		});
		if (unchanged) return;
	}

	struct Capture {
		const ShaderRecompiler::IR::SrtRuntime& source;
		std::vector<ExpandReadSnapshot>         reads;
		bool                                    complete = true;
	} capture {runtime, {}};
	auto capturing_runtime                       = runtime;
	capturing_runtime.userdata                   = &capture;
	capturing_runtime.read_specialization_memory = [](void* userdata, uint64_t address, std::span<uint32_t> words) {
		auto& captured = *static_cast<Capture*>(userdata);
		if (!captured.source.read_specialization_memory ||
		    !captured.source.read_specialization_memory(captured.source.userdata, address, words)) {
			captured.complete = false;
			return false;
		}
		captured.reads.push_back({address, {words.begin(), words.end()}});
		return true;
	};
	ShaderRecompiler::RefreshShaderSource(source, capturing_runtime);
	if (source.refresh_failed || !source.linked || !capture.complete) {
		cache.reset();
		return;
	}
	cache = std::make_unique<ExpandCache>(ExpandCache {
	    .base      = runtime.shader_base,
	    .user_data = {runtime.user_data.begin(), runtime.user_data.end()},
	    .reads     = std::move(capture.reads),
	});
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	if (call_source->expand_calls) {
		RefreshExpandedShaderSource(*call_source, expand_cache, runtime);
	} else {
		ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	}
	return revision != call_source->revision;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 uint32_t push_data_cursor, bool& failed) {
	failed = !ShaderRecompiler::IR::MaterializeResources(*resource_plan, runtime, resources,
	                                                     specialization);
	if (failed) {
		return nullptr;
	}
#if defined(ANYPS5_KYTY)
	return MatchModule<HasCalls>(push_data_cursor);
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::MatchModule(uint32_t push_data_cursor) {
#endif
	const auto matches = [&](const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword != ShaderRecompiler::IR::PushData::StartFor(
		        push_data_cursor, layout.ShaderDataDwords()) ||
		    candidate.specialization != specialization) {
			return false;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) return false;
		}
		return true;
	};
	auto& last = last_module[GuestGpu::IsGpuThread() ? 0u : 1u];
	if (last < modules.size() && matches(modules[last])) {
		return &modules[last];
	}
	const auto found = std::ranges::find_if(modules, matches);
	if (found == modules.end()) {
#if defined(ANYPS5_KYTY)
		if (auto* shared = ShareModule(specialization, resources, push_data_cursor, HasCalls,
		                               HasCalls ? FunctionCode() : std::span<const uint32_t> {})) {
			last = modules.size() - 1;
			return shared;
		}
#endif
		return nullptr;
	}
	last = static_cast<size_t>(found - modules.begin());
	return &*found;
}

void PipelineCache::AddedModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv,
                                const std::vector<uint32_t>&            plain_spirv,
                                const ShaderRecompiler::CompileOptions& options,
                                std::span<const uint32_t> code, uint32_t push_data_cursor) {
	CountAddedModule(key, program, module);
	PersistAddedModule(key, program, module, spirv, plain_spirv, options, code, push_data_cursor);
}

void PipelineCache::CountAddedModule(const ProgramKey& key, const Program& program, const ShaderModule& module) {
	m_compiled[static_cast<size_t>(key.stage)]++;
#if defined(ANYPS5_KYTY)
	if (ProgramLock::Narrow()) {
		ProgramLock::DeferLine(fmt::format(
		    "Shaders: VS {} | PS {} | CS {} | GS {} | LS {} | HS {} | TES {}\n",
		    m_compiled[static_cast<size_t>(ShaderType::Vertex)], m_compiled[static_cast<size_t>(ShaderType::Pixel)],
		    m_compiled[static_cast<size_t>(ShaderType::Compute)], m_compiled[static_cast<size_t>(ShaderType::Mesh)],
		    m_compiled[static_cast<size_t>(ShaderType::Local)],
		    m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
		    m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]));
	} else
#endif
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
#if defined(ANYPS5_KYTY)
	NoteWaitCause(key, program, module);
	if (key.stage != ShaderType::Compute) {
		t_translated_module = {.id       = module.id,
		                       .plain    = module.plain != nullptr ? module.plain->id : 0u,
		                       .shader   = module.info.shader_hash,
		                       .fragment = key.stage == ShaderType::Pixel};
	}
#endif
}

void PipelineCache::PersistAddedModule(const ProgramKey& key, const Program& program,
                                       const ShaderModule& module, const std::vector<uint32_t>& spirv,
                                       const std::vector<uint32_t>&            plain_spirv,
                                       const ShaderRecompiler::CompileOptions& options,
                                       std::span<const uint32_t> code, uint32_t push_data_cursor) {
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, spirv, plain_spirv);
		RecordModule(key, options, code, push_data_cursor, module);
	} else if (!program.call_source->expand_calls) {
		RecordModule(key, options, code, push_data_cursor, module);
	}
}

void PipelineCache::DestroyModule(const ShaderModule& module) const {
	m_graphics.device.destroyShaderModule(module.module, nullptr);
	if (module.plain != nullptr) {
		m_graphics.device.destroyShaderModule(module.plain->module, nullptr);
	}
}

#if defined(ANYPS5_KYTY)
const ShaderModule* PipelineCache::RestoreLinkedModule(const ProgramKey& key, Program& program,
                                                       const ShaderRecompiler::CompileOptions& options,
                                                       std::span<const uint32_t> code, uint32_t cursor) {
	if (!m_linked_store || !program.call_source || program.call_source->expand_calls ||
	    ShaderRecompiler::MarkedProgram(key.hash))
		return nullptr;
	const auto* entry = m_linked_store->Find(key.hash, key.user_data_count, key.static_state, code,
	                                         program.FunctionCode(), program.specialization, cursor);
	if (entry == nullptr || GpuBreadcrumbs::NeedsBvhPaths(entry->module) || entry->module.guest_traversal != key.guest_traversal ||
	    entry->module.rt_mode != RayTracingModuleMode(entry->module.bvh, key.stage, options.native_ray_tracing,
	                                                   options.rt_emulation, options.rt_oracle)) return nullptr;
	const std::array<const ShaderModule*, 1> stages {&entry->module};
	if (!SampledDescriptorBudgetFits(stages)) return nullptr;
	auto prepared = entry->module;
	prepared.module = CompileStageSPV(entry->spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
	if (prepared.module == nullptr) return nullptr;
	prepared.plan = program.resource_plan.get();
	prepared.held_plan = program.resource_plan;
	prepared.linked_prepared = true;
	return &program.modules.emplace_back(std::move(prepared));
}
#endif

const ShaderModule* PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions  options,
                                           ShaderRecompiler::TranslateResult translated,
                                           uint32_t                          push_data_cursor,
                                           std::span<const uint32_t>         code) {
	std::vector<uint32_t> spirv;
	std::vector<uint32_t> plain_spirv;
	auto built = BuildModule(key, options, std::move(translated), program.specialization,
	                         program.FunctionCode(), push_data_cursor, spirv, plain_spirv);
	if (!built) {
#if defined(ANYPS5_KYTY)
		program.NoteFailed(push_data_cursor);
#endif
		return nullptr;
	}
	auto& module = program.modules.emplace_back(std::move(*built));
	module.plan = program.resource_plan.get();
	module.held_plan = program.resource_plan;
	AddedModule(key, program, module, spirv, plain_spirv, options, code, push_data_cursor);
	return &module;
}

#if defined(ANYPS5_KYTY)
namespace {

bool ShaderVariantLog() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_SHADER_VARIANT_LOG");
		return value != nullptr && (std::strcmp(value, "1") == 0 || std::strcmp(value, "2") == 0);
	}();
	return on;
}

void NoteWholeGraphicsCompile(const std::array<const ShaderModule*, 4>& stages,
                              std::chrono::steady_clock::time_point started) {
	if (!GraphicsDefects::Drawing()) return;
	const auto* route = PipelineRouteNote();
	const auto* stage = stages[3] != nullptr ? stages[3] : stages[0];
	std::array<uint64_t, 4> modules {};
	for (size_t i = 0; i < modules.size(); ++i) modules[i] = stages[i] != nullptr ? stages[i]->id : 0u;
	GraphicsDefects::Note(GraphicsDefects::Kind::Whole, route != nullptr ? route : "whole",
	                      std::chrono::steady_clock::now() - started, stage != nullptr ? stage->info.shader_hash : 0u,
	                      modules);
}

void LogRuntimePipelineMiss(const char* kind, const char* route, uint64_t variant, uint64_t shader) {
	Common::FrameProfile::Count(Common::FrameProfile::Counter::PipelinesMissed);
	if (!ShaderVariantLog()) return;
	PipelineCacheLog("[kyty-startup] runtime_pipeline kind={} route={} variant={:016x} shader={:016x} monotonic_ns={}",
	                 kind, route, variant, shader,
	                 std::chrono::duration_cast<std::chrono::nanoseconds>(
	                     std::chrono::steady_clock::now().time_since_epoch()).count());
}

void LogComputeDispatchOrigin(const ShaderModule& module, const char* route) {
	if (!ComputeDispatchTrace::FirstVariant(module.id)) return;
	const auto origin = ComputeDispatchTrace::current;
	PipelineCacheLog("[kyty-compute-origin] route={} variant={:016x} shader={:016x} submit={} packet={:016x} caller_return={:016x}",
	                 route, module.id, module.info.shader_hash, origin.submit, origin.packet, origin.caller_return);
}


uint64_t ResourceShapeFingerprint(const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	ShaderRecompiler::IR::Writer writer;
	ShaderRecompiler::IR::IoAll(writer, specialization.images, specialization.samplers);
	return XXH3_64bits(writer.bytes.data(), writer.bytes.size());
}

}

bool PipelineCache::ComputePipelineReady(const ShaderModule& module, bool ahead) {
	const auto ready = [&](const auto& pipelines) {
		const auto found = pipelines.find(module.id);
		return found != pipelines.end() && found->second.pipeline && found->second.pipeline_layout;
	};
	if (!ahead && ready(m_compute_pipelines)) return true;
	{
		std::lock_guard lock(m_async_mutex);
		if ((ahead && m_installed_compute_ready.contains(module.id)) || ready(m_async_ready_compute) ||
		    m_released_compute.contains(module.id) || m_rehydrating_compute.contains(module.id)) {
			return true;
		}
	}
	return !ahead && m_manifest_warm && LoadStartupComputeNow(module);
}

bool PipelineCache::CanCoverEmptyComputePipeline(const ShaderModule& empty, const ShaderModule& populated) {
	if (empty.plan == nullptr || empty.plan != populated.plan || !HasShaderModule(populated) ||
	    empty.shared_variant || populated.shared_variant || empty.linked_prepared || populated.linked_prepared ||
	    !empty.function_code.empty() || !populated.function_code.empty() ||
	    empty.guest_traversal != populated.guest_traversal || empty.bvh != populated.bvh ||
	    empty.rt_mode != populated.rt_mode) {
		return false;
	}
	const auto& wanted = empty.info.bindings;
	const auto& candidate = populated.info.bindings;
	return wanted.push_data_start_dword == candidate.push_data_start_dword &&
	       wanted.ShaderDataDwords() == candidate.ShaderDataDwords() &&
	       ShaderRecompiler::IR::PopulatedBuffersCoverEmptySpecialization(*empty.plan, empty.specialization,
	                                                                     populated.specialization);
}

void PipelineCache::NoteInstalledComputeReady(uint64_t module_id, const Pipeline& pipeline) {
	if (!pipeline.pipeline || !pipeline.pipeline_layout) return;
	std::lock_guard lock(m_async_mutex);
	m_installed_compute_ready.insert(module_id);
}

thread_local ComputeServeMiss t_compute_serve_miss;

ComputeServeMiss LastComputeServeMiss() {
	return t_compute_serve_miss;
}

std::string DescribeComputeServeMiss(const ComputeServeMiss& miss) {
	const auto describe = [](const char* route, const ShaderRecompiler::IR::ServeRefusal& refusal) {
		auto text = fmt::format("{} {}", route, ShaderRecompiler::IR::ServeRefusalName(refusal.step));
		if (refusal.index != UINT32_MAX) text += fmt::format(" slot {}", refusal.index);
		if (refusal.rebound) text += " after-rebind";
		return text;
	};
	auto text = describe("align", miss.align);
	if (miss.rebind.step != ShaderRecompiler::IR::ServeRefusal::Step::None) text += ' ' + describe("rebind", miss.rebind);
	return text;
}

std::vector<ShaderRecompiler::IR::ComputeModuleState> PipelineCache::ComputeModuleStates(const Program& program) {
	std::vector<ShaderRecompiler::IR::ComputeModuleState> states;
	states.reserve(program.modules.size());
	for (const auto& module: program.modules) {
		const auto& layout = module.info.bindings;
		states.push_back({.specialization = &module.specialization,
		                  .shared         = module.shared_variant,
		                  .push_start     = layout.push_data_start_dword,
		                  .data_dwords    = layout.ShaderDataDwords()});
	}
	return states;
}

ShaderRecompiler::IR::ComputeModuleProbe PipelineCache::ComputeModuleProbeOf(const Program& program, bool ahead) {
	return {.built          = [&program](size_t index) { return HasShaderModule(program.modules[index]); },
	        .pipeline_ready = [this, &program, ahead](size_t index) {
		        return ComputePipelineReady(program.modules[index], ahead);
	        }};
}

size_t PipelineCache::FindReadyComputeVariant(const Program& program,
                                              ShaderRecompiler::IR::ResourceSnapshot& resources,
                                              const ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                              uint32_t push_data_cursor, const ShaderModule* exact, bool ahead,
                                              bool rematerialize, const ShaderRecompiler::IR::SrtRuntime* runtime) {
	const auto states = ComputeModuleStates(program);
	const auto probe  = ComputeModuleProbeOf(program, ahead);
	size_t exact_index = SIZE_MAX;
	for (size_t index = 0; exact != nullptr && index < program.modules.size(); ++index) {
		if (&program.modules[index] == exact) exact_index = index;
	}
	return ShaderRecompiler::IR::FindReadyComputeModule(*program.resource_plan, states, exact_index, program.served_module,
	                                                    program.call_source != nullptr, resources, specialization,
	                                                    push_data_cursor, rematerialize, runtime, &probe);
}

ShaderModule* PipelineCache::ServeComputeVariant(Program& program, const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 uint32_t push_data_cursor, const ShaderModule* exact) {
	ShaderRecompiler::IR::ClearServeRefusal();
	t_compute_serve_miss = {};
	const auto& plan = *program.resource_plan;
	using Refusal = ShaderRecompiler::IR::ServeRefusal;
	const auto unserved = [&](const Refusal& align, const Refusal& rebind) -> ShaderModule* {
		t_compute_serve_miss = {.shader = plan.shader_hash, .align = align, .rebind = rebind};
		const auto natural = ResourceShapeFingerprint(program.specialization);
		if (program.unserved_logged.size() < 64 && std::ranges::find(program.unserved_logged, natural) == program.unserved_logged.end()) {
			program.unserved_logged.push_back(natural);
			PipelineCacheLog("[kyty-gpl] unserved compute 0x{:016x} variants {} {} @{}", plan.shader_hash, program.modules.size(),
			                 DescribeComputeServeMiss(t_compute_serve_miss),
			                 std::chrono::steady_clock::now().time_since_epoch().count());
		}
		return nullptr;
	};
	const auto states = ComputeModuleStates(program);
	const auto probe  = ComputeModuleProbeOf(program, false);
	size_t exact_index = SIZE_MAX;
	for (size_t index = 0; exact != nullptr && index < program.modules.size(); ++index) {
		if (&program.modules[index] == exact) exact_index = index;
	}
	const auto choice = ShaderRecompiler::IR::ServeComputeDispatch(plan, states, exact_index, program.served_module,
	                                                               program.call_source != nullptr, program.resources,
	                                                               program.specialization, runtime, push_data_cursor,
	                                                               &probe);
	if (choice.index == SIZE_MAX) return unserved(choice.align, choice.rebind);
	const auto best_index = choice.index;
	auto* best = &program.modules[best_index];
	program.served_module = best_index;
	if (ShaderVariantLog()) {
		const auto natural = ResourceShapeFingerprint(program.specialization);
		if (const auto logged = natural ^ best->id; logged != program.served_logged) {
			program.served_logged = logged;
			PipelineCacheLog("[kyty-variant] serve stage=CS shader={:016x} module={:016x} natural={:016x} images={}/{} "
			                 "samplers={}/{} pipeline=ready @{}",
			                 plan.shader_hash, best->id, natural, program.specialization.images.size(),
			                 best->specialization.images.size(), program.specialization.samplers.size(),
			                 best->specialization.samplers.size(),
			                 std::chrono::steady_clock::now().time_since_epoch().count());
		}
	}
	return best;
}

void PipelineCache::WidenComputeVariant(Program& program, uint64_t hash, uint32_t push_data_cursor,
                                        std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization,
                                                                ShaderRecompiler::IR::ResourceSnapshot>>& natural) {
	if (program.call_source != nullptr || program.modules.empty() ||
	    !ShaderRecompiler::IR::GenericComputeVariants()) {
		return;
	}
	std::vector<const ShaderRecompiler::IR::ResourceSpecialization*> known;
	for (const auto& module: program.modules) {
		const auto& layout = module.info.bindings;
		if (module.shared_variant ||
		    layout.push_data_start_dword !=
		        ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, layout.ShaderDataDwords())) {
			continue;
		}
		known.push_back(&module.specialization);
	}
	ShaderRecompiler::IR::ResourceSpecialization widened;
	ShaderRecompiler::IR::ResourceSnapshot       aligned;
	if (known.empty() ||
	    !ShaderRecompiler::IR::WidenSpecialization(*program.resource_plan, program.resources, program.specialization,
	                                               known, widened) ||
	    widened == program.specialization || program.Failed(widened, push_data_cursor) ||
	    !ShaderRecompiler::IR::AlignResources(*program.resource_plan, program.resources, program.specialization,
	                                          widened, &aligned)) {
		return;
	}
	natural.emplace(std::move(program.specialization), std::move(program.resources));
	program.specialization = std::move(widened);
	program.resources      = std::move(aligned);
	if (ShaderVariantLog()) {
		PipelineCacheLog("[kyty-variant] widen stage=CS shader={:016x} natural={:016x} images={}/{} samplers={}/{} "
		                 "known={} @{}",
		                 hash, ResourceShapeFingerprint(natural->first), natural->first.images.size(),
		                 program.specialization.images.size(), natural->first.samplers.size(),
		                 program.specialization.samplers.size(), known.size(),
		                 std::chrono::steady_clock::now().time_since_epoch().count());
	}
}

void PipelineCache::FallbackComputeVariant(Program& program, uint64_t hash,
                                           const ShaderRecompiler::IR::SrtRuntime& runtime, uint32_t push_data_cursor,
                                           std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization,
                                                                   ShaderRecompiler::IR::ResourceSnapshot>>& natural) {
	if (program.call_source != nullptr || !program.modules.empty() ||
	    !ShaderRecompiler::IR::GenericComputeVariants() ||
	    !ShaderRecompiler::IR::NeedsComputeFallback(*program.resource_plan, program.specialization)) {
		return;
	}
	const ShaderRecompiler::IR::ResourceSpecialization* recorded[] = {&program.specialization};
	ShaderRecompiler::IR::ResourceSpecialization fallback;
	ShaderRecompiler::IR::ResourceSnapshot       resources;
	if (!ShaderRecompiler::IR::MaterializeFallbackResources(*program.resource_plan, runtime, resources, fallback, recorded) ||
	    fallback == program.specialization || program.Failed(fallback, push_data_cursor)) {
		return;
	}
	natural.emplace(std::move(program.specialization), std::move(program.resources));
	program.specialization = std::move(fallback);
	program.resources      = std::move(resources);
	if (ShaderVariantLog()) {
		PipelineCacheLog("[kyty-variant] fallback stage=CS shader={:016x} natural={:016x} images={}/{} built @{}",
		                 hash, ResourceShapeFingerprint(natural->first), natural->first.images.size(),
		                 program.specialization.images.size(), std::chrono::steady_clock::now().time_since_epoch().count());
	}
}
#endif

const ShaderModule* PipelineCache::Program::GenericModule(uint32_t cursor) const {
	if (modules.empty()) return nullptr;
	const auto& module = modules.front();
	const auto& layout = module.info.bindings;
	return layout.push_data_start_dword == ShaderRecompiler::IR::PushData::StartFor(cursor, layout.ShaderDataDwords())
	           ? &module : nullptr;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetRuntimeBufferProgram(const ShaderParams& params, InputInfo& input_info,
                                                           uint32_t& push_data_cursor, bool prefer_generic) {
	m_runtime_buffers  = true;
	const auto* module = GetProgram(params, input_info, push_data_cursor, prefer_generic);
	m_runtime_buffers  = false;
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetRuntimeSamplerProgram(const ShaderParams& params, InputInfo& input_info,
                                                            uint32_t& push_data_cursor, bool prefer_generic) {
	m_runtime_samplers = true;
	const auto* module = GetProgram(params, input_info, push_data_cursor, prefer_generic);
	m_runtime_samplers = false;
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              uint32_t& push_data_cursor, bool prefer_generic) {
	Common::SkipLog::Request(params.hash);
	if (m_foreground_compile.Cancelled()) {
		Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, params.hash);
		return nullptr;
	}
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .userdata                   = m_image_heap,
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_image_heap,
	};
	auto options = StageCompileOptions(input_info, m_graphics.subgroup_size);
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts      = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
#if defined(ANYPS5_KYTY)
	runtime.defer_flat_loads = true;
	struct DeferredSlotsGuard {
		~DeferredSlotsGuard() { ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear(); }
	};
	ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
	const DeferredSlotsGuard deferred_slots_guard;
#endif
	runtime.runtime_stride = RuntimeStride(options.stage, params.hash);
	runtime.runtime_compute_buffer_addresses = options.stage == ShaderType::Compute;
	const ShaderKeySwitches switches {.lane_pairs       = m_lane_pairs,
	                                  .runtime_buffers  = m_runtime_buffers,
	                                  .runtime_samplers = m_runtime_samplers};
	SetShaderLookupKey(m_lookup_key, params, input_info, m_guest_traversal, switches);
	const bool runtime_buffers  = switches.runtime_buffers;
	const bool runtime_samplers = switches.runtime_samplers;
	const auto route_runtime_buffers = [&]() KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
		const auto  base_key = m_lookup_key;
		const auto* served   = GetRuntimeBufferProgram(params, input_info, push_data_cursor, prefer_generic);
		m_lookup_key         = base_key;
		if (served != nullptr) {
			if (const auto base = m_program_cache.find(base_key); base != m_program_cache.end()) {
				base->second.prefer_runtime_buffers = true;
			}
		}
		return served;
	};
	const auto clear_runtime_sampler_hint = [&](ProgramKey base_key) KYTY_REQUIRES(m_program_lock) {
		if (const auto exact_base = m_program_cache.find(base_key); exact_base != m_program_cache.end()) {
			exact_base->second.prefer_runtime_samplers = false;
		}
		if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (const auto generic_base = FindGenericGraphicsProgram(m_program_cache, base_key);
			    generic_base != m_program_cache.end()) {
				generic_base->second.prefer_runtime_samplers = false;
			}
		}
	};
	const auto route_runtime_samplers = [&]() KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
		auto        base_key = m_lookup_key;
		const auto* served   = GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
		m_lookup_key         = base_key;
		if (served != nullptr) {
			if (const auto base = m_program_cache.find(base_key); base != m_program_cache.end()) {
				base->second.prefer_runtime_samplers = true;
			}
			if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
				if (prefer_generic) {
					if (const auto generic_base = FindGenericGraphicsProgram(m_program_cache, base_key);
					    generic_base != m_program_cache.end()) {
						generic_base->second.prefer_runtime_samplers = true;
					}
				}
			}
		}
		return served;
	};
#if defined(ANYPS5_KYTY)
	struct ScopedProgramUnlock {
		PipelineCache& cache;
		bool           active;

		ScopedProgramUnlock(PipelineCache& cache_ref, bool unlock) KYTY_NO_THREAD_SAFETY_ANALYSIS
		    : cache(cache_ref), active(unlock) {
			if (active) cache.UnlockPrograms();
		}
		~ScopedProgramUnlock() KYTY_NO_THREAD_SAFETY_ANALYSIS {
			if (active) cache.LockPrograms();
		}
		ScopedProgramUnlock(const ScopedProgramUnlock&)            = delete;
		ScopedProgramUnlock& operator=(const ScopedProgramUnlock&) = delete;
	};
#endif
	[[maybe_unused]] const auto materialize_generic = [&](Program& program, const ShaderModule& module)
	                                                      KYTY_REQUIRES(m_program_lock) -> bool {
#if defined(ANYPS5_KYTY)
		std::vector<std::pair<uint64_t, uint32_t>> cpu_reads;
		bool                                       ok = false;
		if (t_execute_unlocked) {
			const auto plan      = program.resource_plan;
			const auto saved_key = m_lookup_key;
			{
				const ScopedProgramUnlock unlock(*this, true);
				ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
				ok = ShaderRecompiler::IR::MaterializeGenericGraphics(
				    *plan, runtime, program.resources, program.specialization, module.specialization);
				if (ok) {
					PartitionDeferredFlatSlots(module, program.resources.flattened_srt.size(), cpu_reads,
					                           program.resources.gpu_flat_loads);
					ReadDeferredCpuSlots(cpu_reads, program.resources.flattened_srt);
				} else {
					ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
				}
			}
			m_lookup_key = saved_key;
			return ok;
		}
		ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
		ok = ShaderRecompiler::IR::MaterializeGenericGraphics(
		    *program.resource_plan, runtime, program.resources, program.specialization, module.specialization);
		if (ok) {
			PartitionDeferredFlatSlots(module, program.resources.flattened_srt.size(), cpu_reads,
			                           program.resources.gpu_flat_loads);
			ReadDeferredCpuSlots(cpu_reads, program.resources.flattened_srt);
		} else {
			ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
		}
		return ok;
#else
		return ShaderRecompiler::IR::MaterializeGenericGraphics(
		    *program.resource_plan, runtime, program.resources, program.specialization, module.specialization);
#endif
	};
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		if (prefer_generic && !runtime_buffers && !runtime_samplers) {
			auto found = FindGenericGraphicsProgram(m_program_cache, m_lookup_key);
			if (found != m_program_cache.end() && found->second.prefer_runtime_samplers) {
				const auto  base_key = m_lookup_key;
				const auto* served   = GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
				m_lookup_key         = base_key;
				if (served != nullptr) return served;
				clear_runtime_sampler_hint(base_key);
				found = FindGenericGraphicsProgram(m_program_cache, m_lookup_key);
			}
			if (found != m_program_cache.end()) {
				auto&       program    = found->second;
				const auto* module     = program.GenericModule(push_data_cursor);
				const bool  generic_ok = module != nullptr && materialize_generic(program, *module);
				if (generic_ok) {
					input_info.stage = {.module = module, .resources = &program.resources};
					module->info.bindings.AdvancePushData(push_data_cursor);
					return module;
				}
#if defined(ANYPS5_KYTY)
				if (module != nullptr) {
					const auto refusal = ShaderRecompiler::IR::TakeGenericGraphicsRefusal();
					const auto unbound = [&]() KYTY_REQUIRES(m_program_lock) {
						if (m_generic_unbound_logged.insert(params.hash).second) {
							PipelineCacheLog("[kyty-gpl] generic unbound 0x{:016x}: {}", params.hash, refusal);
						}
						NoteGenericServe(GenericServe::Unbound, params.hash);
					};
					if (ShaderRecompiler::IR::GenericSamplerMaterializationFailed() &&
					    ShaderRecompiler::IR::HasIndirectSamplers(*program.resource_plan)) {
						auto       sampler_key = WithRuntimeSamplers(m_lookup_key);
						const auto exact       = m_program_cache.find(sampler_key);
						const auto sister      = FindGenericGraphicsProgram(m_program_cache, sampler_key);
						if ((sister != m_program_cache.end() && sister->second.GenericModule(push_data_cursor) != nullptr) ||
						    (exact != m_program_cache.end() && !exact->second.modules.empty())) {
							const auto* served = route_runtime_samplers();
							if (served == nullptr || !served->info.bindings.generic_graphics) unbound();
							return served;
						}
					}
					unbound();
				} else {
					NoteGenericServe(GenericServe::NoModule, params.hash);
				}
			} else {
				NoteGenericServe(GenericServe::NoModule, params.hash);
#endif
			}
		}
	}
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
#if defined(ANYPS5_KYTY)
		const ShaderModule*                        bound_module = &module;
		std::vector<std::pair<uint64_t, uint32_t>> cpu_reads;
		PartitionDeferredFlatSlots(module, entry->second.resources.flattened_srt.size(), cpu_reads,
		                           entry->second.resources.gpu_flat_loads);
		if (!cpu_reads.empty()) {
			auto& flat = entry->second.resources.flattened_srt;
			if (t_execute_unlocked) {
				const auto key       = entry->first;
				const auto saved_key = m_lookup_key;
				{
					const ScopedProgramUnlock unlock(*this, true);
					ReadDeferredCpuSlots(cpu_reads, flat);
				}
				m_lookup_key = saved_key;
				entry        = m_program_cache.find(key);
				if (entry == m_program_cache.end()) return nullptr;
			} else {
				ReadDeferredCpuSlots(cpu_reads, flat);
			}
		}
		input_info.stage = {.module = bound_module, .resources = &entry->second.resources};
		bound_module->info.bindings.AdvancePushData(push_data_cursor);
		return bound_module;
#else
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data_cursor);
		return &module;
#endif
	};
#if defined(ANYPS5_KYTY)
	const auto serve_sampler_form = [&]() KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			return nullptr;
		} else {
			if (!prefer_generic || runtime_buffers || !runtime_samplers) return nullptr;
			const auto found = FindGenericGraphicsProgram(m_program_cache, m_lookup_key);
			if (found == m_program_cache.end()) return nullptr;
			auto&       program    = found->second;
			const auto* module     = program.GenericModule(push_data_cursor);
			const bool  generic_ok = module != nullptr && materialize_generic(program, *module);
			if (!generic_ok) {
				if (module != nullptr && t_execute_unlocked) {
					entry = m_program_cache.find(m_lookup_key);
				}
				return nullptr;
			}
			input_info.stage = {.module = module, .resources = &program.resources};
			module->info.bindings.AdvancePushData(push_data_cursor);
			return module;
		}
	};
#endif
	bool       failed       = false;
	bool       retry_runtime_buffers = false;
	bool       retry_runtime_samplers = false;
	const auto skip_failure = [&](const ShaderRecompiler::IR::ResourcePlan& plan) KYTY_REQUIRES(m_program_lock)
	    -> const ShaderModule* {
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (!runtime_buffers && ShaderRecompiler::IR::IndirectBufferMaterializationFailed() &&
			    ShaderRecompiler::IR::HasIndirectBuffers(plan)) {
				retry_runtime_buffers = true;
				if (m_runtime_buffer_logged.insert(params.hash).second) {
					PipelineCacheLog("[kyty] compute shader 0x{:016x}: its buffer descriptors chosen in memory tables are "
					                 "read at run time and its buffers reached by address when its candidates cannot be "
					                 "bound",
					                 params.hash);
				}
				return nullptr;
			}
		}
		if (!runtime_samplers && ShaderRecompiler::IR::IndirectSamplerMaterializationFailed()) {
			retry_runtime_samplers = true;
			if (m_runtime_sampler_logged.insert(params.hash).second) {
				PipelineCacheLog("[kyty] shader 0x{:016x}: its sampler descriptors chosen in memory tables are read at "
				                 "run time and served from a fixed set of samplers when its candidates cannot be bound",
				                 params.hash);
			}
			return nullptr;
		}
		Common::SkipLog::Fail(Common::SkipLog::Cause::UnresolvableResources, params.hash);
		Common::HackNotice::Report("draw or dispatch with unresolvable resources skipped",
		                           "PipelineCache::GetProgram", params.hash, 0);
		return nullptr;
	};
	bool source_changed = false;
	if (entry != m_program_cache.end()) {
		if (entry->second.skip_dispatch) {
			if (entry->second.serve_runtime_samplers)
				return GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
#if defined(ANYPS5_KYTY)
			if (const auto* sister = serve_sampler_form()) return sister;
#endif
			Common::SkipLog::Fail(entry->second.skip_cause, params.hash);
			return nullptr;
		}
		if (!runtime_samplers && entry->second.prefer_runtime_samplers) {
			const auto  base_key = m_lookup_key;
			const auto* served   = GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
			m_lookup_key         = base_key;
			if (served != nullptr) return served;
			clear_runtime_sampler_hint(base_key);
			entry = m_program_cache.find(m_lookup_key);
		}
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (!runtime_buffers && entry != m_program_cache.end() && entry->second.prefer_runtime_buffers) {
				const auto  base_key = m_lookup_key;
				const auto* served   = GetRuntimeBufferProgram(params, input_info, push_data_cursor, prefer_generic);
				m_lookup_key         = base_key;
				if (served != nullptr) return served;
				if (const auto base = m_program_cache.find(base_key); base != m_program_cache.end()) {
					base->second.prefer_runtime_buffers = false;
				}
				entry = m_program_cache.find(m_lookup_key);
			}
		}
		auto& cached = entry->second;
		ShaderModule* module = nullptr;
#if defined(ANYPS5_KYTY)
		bool specialized = false;
		if (t_execute_unlocked) {
			const auto& key          = entry->first;
			bool        materialized = true;
			UnlockPrograms();
			if (cached.call_source) {
				source_changed     = cached.RefreshCallSource(runtime);
				runtime.call_words = cached.call_source->call_words;
				runtime.source_reads = &cached.call_source->reads;
				if (source_changed && !cached.call_source->refresh_failed) {
					LockPrograms();
					source_changed = !cached.RestoreLinkedPlan();
					UnlockPrograms();
				}
				materialized       = !source_changed && !cached.call_source->refresh_failed;
			}
			if (materialized) {
				ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
				failed = !ShaderRecompiler::IR::MaterializeResources(*cached.resource_plan, runtime, cached.resources,
				                                                     cached.specialization);
				if (!failed) ReadDeferredSlotsWithoutGpuWrites(cached.resources.flattened_srt);
			}
			LockPrograms();
			entry = m_program_cache.find(key);
			if (cached.call_source && cached.call_source->refresh_failed) {
				cached.PublishAheadCallSnapshot();
				SkipCallExpansionFailure(params.hash, *cached.call_source);
				cached.skip_dispatch = true;
				cached.skip_cause    = Common::SkipLog::Cause::CallTables;
				return nullptr;
			}
			if (cached.call_source && !source_changed) {
				cached.PublishAheadCallSnapshot();
			}
			if (materialized && !failed) {
				module = cached.call_source ? cached.MatchModule<true>(push_data_cursor)
				                            : cached.MatchModule<false>(push_data_cursor);
				specialized = true;
			}
			if (!failed && module == nullptr) {
				m_lookup_key = key;
			}
		} else
#endif
		if (cached.call_source) {
			source_changed = cached.RefreshCallSource(runtime);
			if (cached.call_source->refresh_failed) {
				cached.PublishAheadCallSnapshot();
				SkipCallExpansionFailure(params.hash, *cached.call_source);
				cached.skip_dispatch = true;
				cached.skip_cause    = Common::SkipLog::Cause::CallTables;
				return nullptr;
			}
			runtime.call_words = cached.call_source->call_words;
			runtime.source_reads = &cached.call_source->reads;
			if (source_changed && cached.RestoreLinkedPlan()) {
				source_changed = false;
			} else if (!source_changed) {
				cached.PublishAheadCallSnapshot();
			}
			if (!source_changed) {
#if defined(ANYPS5_KYTY)
				ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
#endif
				module = cached.FindModule<true>(runtime, push_data_cursor, failed);
			}
#if defined(ANYPS5_KYTY)
			specialized = !source_changed;
#endif
		} else {
#if defined(ANYPS5_KYTY)
			ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
#endif
			module = cached.FindModule<false>(runtime, push_data_cursor, failed);
#if defined(ANYPS5_KYTY)
			specialized = true;
#endif
		}
		if (failed) {
#if defined(ANYPS5_KYTY)
			if (const auto* sister = serve_sampler_form()) return sister;
#endif
			skip_failure(*cached.resource_plan);
			if (retry_runtime_buffers) return route_runtime_buffers();
			return retry_runtime_samplers ? route_runtime_samplers() : nullptr;
		}
#if defined(ANYPS5_KYTY)
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			const bool generic = specialized && !m_queue_only && ShaderRecompiler::IR::GenericComputeVariants();
			if (generic && (module == nullptr || !ComputePipelineReady(*module))) {
				if (auto* served = ServeComputeVariant(cached, runtime, push_data_cursor, module)) {
					return bind(*served);
				}
			}
		}
#endif
		if (module != nullptr) return bind(*module);
#if defined(ANYPS5_KYTY)
		if (const auto* sister = serve_sampler_form()) return sister;
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (specialized && !runtime_buffers && !runtime_samplers &&
			    cached.specialization.buffers.size() > cached.resource_plan->info.buffers.size() &&
			    ShaderRecompiler::IR::HasIndirectBuffers(*cached.resource_plan)) {
				const auto prepared = m_program_cache.find(WithRuntimeBuffers(entry->first));
				if (prepared != m_program_cache.end() && !prepared->second.modules.empty())
					return route_runtime_buffers();
			}
		}
		if (specialized && !cached.failed_variants.empty() &&
		    cached.Failed(cached.specialization, push_data_cursor)) {
			ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
			Common::SkipLog::Fail(Common::SkipLog::Cause::FailedVariant, params.hash);
			return nullptr;
		}
#endif
	}
#if defined(ANYPS5_KYTY)
	if (entry == m_program_cache.end()) {
		if (const auto* sister = serve_sampler_form()) return sister;
	}
	bool translating = false;
	struct TranslateScope {
		uint64_t                              hash;
		const bool&                           retry_buffers;
		const bool&                           retry_samplers;
		const char*                           reason;
		const bool&                           translated_now;
		std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
		~TranslateScope() {
			static const auto threshold = std::chrono::milliseconds([] {
				const char* value = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
				return value != nullptr ? std::strtoll(value, nullptr, 10) : 100;
			}());
			const auto now   = std::chrono::steady_clock::now();
			if (const auto translated = std::exchange(t_translated_module, {}); translated.id != 0) {
				GraphicsDefects::NoteTranslation(translated.fragment, now - started, translated.shader, translated.id,
				                                 translated.plain);
			}
			auto       cause = TakeAddedCause();
			if (cause.empty() && (retry_samplers || retry_buffers)) {
				cause = retry_samplers ? " cause=other-key:rs" : " cause=other-key:rb";
			}
			if (cause.empty()) cause = fmt::format(" cause={}", reason);
			if (translated_now) {
				Common::FrameProfile::Count(Common::FrameProfile::Counter::Translations);
				Common::FrameProfile::Count(
				    Common::FrameProfile::Counter::TranslateUs,
				    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - started).count()));
			}
			if (translated_now || now - started >= threshold) {
				PipelineCacheLog("[kyty-gpl] translate {:.3f} s 0x{:016x}{} @{}",
				                 std::chrono::duration<double>(now - started).count(), hash, cause,
				                 now.time_since_epoch().count());
			}
		}
	} const translate_scope {params.hash, retry_runtime_buffers, retry_runtime_samplers,
	                         entry == m_program_cache.end() ? "new-program"
	                         : source_changed               ? "call-target"
	                                                        : "no-module",
	                         translating};
	(void)TakeAddedCause();
	t_translated_module = {};
#endif
	if (m_queue_only) {
		if (!m_in_flight.contains(m_lookup_key)) {
#if defined(ANYPS5_KYTY)
			std::optional<ShaderRecompiler::IR::ResourceSpecialization> promoted;
			if (entry != m_program_cache.end()) {
				promoted = entry->second.specialization;
				entry->second.PromoteEmptyBuffers(entry->second.resources, *promoted, push_data_cursor);
			}
			QueueCompile(m_lookup_key, params, input_info, push_data_cursor,
			             promoted ? &*promoted : nullptr, m_guest_traversal, false, m_lane_pairs);
#else
			QueueCompile(m_lookup_key, params, input_info, push_data_cursor,
			             entry != m_program_cache.end() ? &entry->second.specialization : nullptr, m_guest_traversal,
			             false, m_lane_pairs);
#endif
			m_queued = true;
		}
		return nullptr;
	}
#if defined(ANYPS5_KYTY)
	struct TranslationWait {
		explicit TranslationWait(uint64_t hash) { StallSnapshot::EnterCompileWait(this, "shader-translation", hash); }
		~TranslationWait() { StallSnapshot::LeaveCompileWait(this); }
	} const translation_wait(params.hash);
#endif
	const GuestClockHold clock_hold;
	if (WaitForCompile(m_lookup_key)) {
		return GetProgram(params, input_info, push_data_cursor, prefer_generic);
	}

#if defined(ANYPS5_KYTY)
	const ProgramKey saved_lookup_key = m_lookup_key;
	std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization, ShaderRecompiler::IR::ResourceSnapshot>>
	           natural;
	const auto build = [&]() KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
		const ProgramKey lookup_key = saved_lookup_key;
		entry                       = m_program_cache.find(lookup_key);
		SetShaderCompileOptions(options, params.hash, user_data, params.back_code,
		                        RayTracing::NativeTraversals() && !m_guest_traversal, switches);
		const bool                      had_entry            = (entry != m_program_cache.end());
		ShaderRecompiler::ShaderSource* existing_call_source = had_entry ? entry->second.call_source.get() : nullptr;

		ShaderRecompiler::ShaderSource                  source;
		std::unique_ptr<Program::ExpandCache>           expand_cache;
		ShaderRecompiler::TranslateResult               translated;
		std::optional<ShaderRecompiler::IR::ResourcePlan> extracted_plan;
		ShaderRecompiler::IR::ResourceSnapshot          mat_resources;
		ShaderRecompiler::IR::ResourceSpecialization    mat_specialization;
		bool                                            mat_ok           = true;
		bool                                            unsupported_call = false;
		bool                                            refresh_failed   = false;
		uint32_t                                        unsupported_pc   = UINT32_MAX;

		{
			const ScopedProgramUnlock unlock(*this, t_execute_unlocked);
			if (!had_entry) {
				DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
				                                    ShaderRecompiler::StageName(options.stage), params.hash));
				source = ShaderRecompiler::PrepareShaderSource(params.code, options);
				if (source.unsupported_call_pc != UINT32_MAX && !source.expand_calls) {
					unsupported_call = true;
					unsupported_pc   = source.unsupported_call_pc;
				}
			}
			if (!unsupported_call) {
				auto* current = !had_entry ? &source : existing_call_source;
				if (current != nullptr) {
					if (current->HasCalls()) {
						if (!had_entry) {
							if (current->expand_calls) {
								Program::RefreshExpandedShaderSource(*current, expand_cache, runtime);
							} else {
								ShaderRecompiler::RefreshShaderSource(*current, runtime);
							}
							if (current->refresh_failed) refresh_failed = true;
							runtime.call_words = current->call_words;
						}
						if (!refresh_failed) {
							translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
							translated.program.source_reads = current->reads;
							translating                     = true;
						}
					} else {
						translated  = ShaderRecompiler::TranslateProgram(current->decoded, options);
						translating = true;
					}
				} else {
					translated  = ShaderRecompiler::TranslateProgram(params.code, options);
					translating = true;
				}
				if (!refresh_failed) {
					if (!had_entry || source_changed) {
						extracted_plan.emplace(ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
					}
					if (!had_entry) {
						ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
						mat_ok = ShaderRecompiler::IR::MaterializeResources(*extracted_plan, runtime, mat_resources,
						                                                    mat_specialization);
						if (mat_ok) ReadDeferredSlotsWithoutGpuWrites(mat_resources.flattened_srt);
					}
				}
			}
		}

		m_lookup_key = lookup_key;
		entry        = m_program_cache.find(lookup_key);
		if (unsupported_call) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, unsupported_pc);
			Common::SkipLog::Fail(Common::SkipLog::Cause::UnsupportedCall, params.hash);
			if (entry == m_program_cache.end()) {
				m_program_cache.emplace(
				    lookup_key, Program {.skip_dispatch = true, .skip_cause = Common::SkipLog::Cause::UnsupportedCall});
			}
			return nullptr;
		}
		if (refresh_failed) {
			SkipCallExpansionFailure(params.hash, source);
			if (entry == m_program_cache.end()) {
				m_program_cache.emplace(
				    lookup_key, Program {.skip_dispatch = true, .skip_cause = Common::SkipLog::Cause::CallTables});
			}
			return nullptr;
		}
		if (entry == m_program_cache.end()) {
			auto retained = source.HasCalls()
			                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
			                    : nullptr;
			entry         = m_program_cache.emplace(lookup_key, Program {
			                                                        .call_source  = std::move(retained),
			                                                        .expand_cache = std::move(expand_cache),
			                                                    })
			            .first;
			auto& program = entry->second;
			program.UseLinkedPlan(std::move(*extracted_plan));
			program.resources      = std::move(mat_resources);
			program.specialization = std::move(mat_specialization);
			if (!mat_ok) return skip_failure(*program.resource_plan);
		} else if (!had_entry) {
			if (entry->second.skip_dispatch) {
				if (entry->second.serve_runtime_samplers) {
					retry_runtime_samplers = true;
					return nullptr;
				}
				Common::SkipLog::Fail(entry->second.skip_cause, params.hash);
				return nullptr;
			}
			if (!mat_ok) return skip_failure(*entry->second.resource_plan);
			entry->second.resources      = std::move(mat_resources);
			entry->second.specialization = std::move(mat_specialization);
			if (const auto* existing = entry->second.call_source ? entry->second.MatchModule<true>(push_data_cursor)
			                                                     : entry->second.MatchModule<false>(push_data_cursor)) {
				return bind(*existing);
			}
		} else if (source_changed) {
			entry->second.UseLinkedPlan(std::move(*extracted_plan));
			ShaderRecompiler::IR::SrtDeferredSlotsOfThread().clear();
			if (const auto* module = entry->second.FindModule<true>(runtime, push_data_cursor, failed)) {
				return bind(*module);
			}
			if (failed) return skip_failure(*entry->second.resource_plan);
		}
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (const auto* prepared =
			        RestoreLinkedModule(entry->first, entry->second, options, params.code, push_data_cursor)) {
				return bind(*prepared);
			}
		}
		entry->second.PromoteEmptyBuffers(entry->second.resources, entry->second.specialization, push_data_cursor);
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			FallbackComputeVariant(entry->second, params.hash, runtime, push_data_cursor, natural);
			if (!natural) WidenComputeVariant(entry->second, params.hash, push_data_cursor, natural);
		}
		if (!t_execute_unlocked) {
			const auto* module =
			    CompileModule(entry->second, entry->first, options, std::move(translated), push_data_cursor, params.code);
			if (module == nullptr) Common::SkipLog::Fail(Common::SkipLog::Cause::ModuleNotBuilt, params.hash);
			return module != nullptr ? bind(*module) : nullptr;
		}

		const auto                  spec_copy = entry->second.specialization;
		const auto                  fc_span   = entry->second.FunctionCode();
		const std::vector<uint32_t> func_code_copy(fc_span.begin(), fc_span.end());
		std::vector<uint32_t>       spirv;
		std::vector<uint32_t>       plain_spirv;
		std::optional<ShaderModule> built_mod;
		{
			const ScopedProgramUnlock unlock(*this, true);
			built_mod = BuildModule(lookup_key, options, std::move(translated), spec_copy, func_code_copy,
			                        push_data_cursor, spirv, plain_spirv);
		}
		m_lookup_key = lookup_key;
		entry        = m_program_cache.find(lookup_key);
		if (!built_mod) {
			entry->second.NoteFailed(push_data_cursor);
			Common::SkipLog::Fail(Common::SkipLog::Cause::ModuleNotBuilt, params.hash);
			return nullptr;
		}
		const auto& layout  = built_mod->info.bindings;
		const auto  prog_fc = entry->second.FunctionCode();
		for (const auto& other: entry->second.modules) {
			if (other.specialization == built_mod->specialization &&
			    other.info.bindings.push_data_start_dword == layout.push_data_start_dword &&
			    std::ranges::equal(other.function_code, prog_fc)) {
				DestroyModule(*built_mod);
				return bind(other);
			}
		}
		auto& added = entry->second.modules.emplace_back(std::move(*built_mod));
		added.plan  = entry->second.resource_plan.get();
		added.held_plan = entry->second.resource_plan;
		CountAddedModule(lookup_key, entry->second, added);
		const Program*      added_program = &entry->second;
		const ShaderModule* added_module  = &added;
		{
			const ScopedProgramUnlock unlock(*this, true);
			PersistAddedModule(lookup_key, *added_program, *added_module, spirv, plain_spirv, options, params.code,
			                   push_data_cursor);
		}
		m_lookup_key = lookup_key;
		entry        = m_program_cache.find(lookup_key);
		return bind(*added_module);
	};
	const ShaderModule* built = nullptr;
	if (Common::Fallback::Run("draw or dispatch skipped: the shader recompiler stopped",
	                          "PipelineCache::GetProgram", params.hash, 0,
	                          [&]() KYTY_NO_THREAD_SAFETY_ANALYSIS { built = build(); })) {
		if (retry_runtime_buffers) return route_runtime_buffers();
		if (retry_runtime_samplers) return route_runtime_samplers();
		return built;
	}
	m_lookup_key                      = saved_lookup_key;
	const bool serve_runtime_samplers = ShaderRecompiler::IR::TakeRuntimeSamplerStop() && !runtime_samplers;
	if (serve_runtime_samplers && m_runtime_sampler_logged.insert(params.hash).second) {
		PipelineCacheLog("[kyty] shader 0x{:016x}: its sampler descriptors loaded at run time are served from a fixed "
		                 "set of samplers",
		                 params.hash);
	}
	Common::SkipLog::Fail(Common::SkipLog::Cause::RecompilerStopped, params.hash);
	if (const auto found = m_program_cache.find(m_lookup_key); found != m_program_cache.end()) {
		auto& program = found->second;
		program.NoteFailed(push_data_cursor);
		if (natural) {
			program.specialization = std::move(natural->first);
			program.resources      = std::move(natural->second);
			natural.reset();
			if (Common::Fallback::Run("draw or dispatch skipped: the shader recompiler stopped",
			                          "PipelineCache::GetProgram", params.hash, 0,
			                          [&]() KYTY_NO_THREAD_SAFETY_ANALYSIS { built = build(); })) {
				return built;
			}
			m_lookup_key = saved_lookup_key;
			Common::SkipLog::Fail(Common::SkipLog::Cause::RecompilerStopped, params.hash);
			program.NoteFailed(push_data_cursor);
		}
		program.serve_runtime_samplers = serve_runtime_samplers;
		if (program.modules.empty() && !m_in_flight.contains(saved_lookup_key)) {
			program.skip_dispatch = true;
			program.skip_cause    = Common::SkipLog::Cause::RecompilerStopped;
		}
		if (serve_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
	} else {
		m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch          = true,
		                                               .serve_runtime_samplers = serve_runtime_samplers,
		                                               .skip_cause             = Common::SkipLog::Cause::RecompilerStopped});
		if (serve_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor, prefer_generic);
	}
	return nullptr;
#else
	SetShaderCompileOptions(options, params.hash, user_data, params.back_code,
	                        RayTracing::NativeTraversals() && !m_guest_traversal, switches);
	ShaderRecompiler::ShaderSource source;
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX && !source.expand_calls) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			Common::SkipLog::Fail(Common::SkipLog::Cause::UnsupportedCall, params.hash);
			m_program_cache.emplace(m_lookup_key,
			                        Program {.skip_dispatch = true, .skip_cause = Common::SkipLog::Cause::UnsupportedCall});
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	std::unique_ptr<Program::ExpandCache> expand_cache;
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (current->HasCalls()) {
			if (entry == m_program_cache.end()) {
				if (current->expand_calls) {
					Program::RefreshExpandedShaderSource(*current, expand_cache, runtime);
				} else {
					ShaderRecompiler::RefreshShaderSource(*current, runtime);
				}
				if (current->refresh_failed) {
					SkipCallExpansionFailure(params.hash, *current);
					m_program_cache.emplace(m_lookup_key,
					                        Program {.skip_dispatch = true, .skip_cause = Common::SkipLog::Cause::CallTables});
					return nullptr;
				}
				runtime.call_words = current->call_words;
			}
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = source.HasCalls()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .expand_cache  = std::move(expand_cache),
		}).first;
		auto& program = entry->second;
		program.UseLinkedPlan(ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
		if (!ShaderRecompiler::IR::MaterializeResources(*program.resource_plan, runtime,
		                                                program.resources, program.specialization)) {
			return skip_failure(*program.resource_plan);
		}
	} else if (source_changed) {
		entry->second.UseLinkedPlan(ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data_cursor, failed)) {
			return bind(*module);
		}
		if (failed) return skip_failure(entry->second.resource_plan);
	}
	const auto* module = CompileModule(entry->second, entry->first, options, std::move(translated),
	                                   push_data_cursor, params.code);
	if (module == nullptr) Common::SkipLog::Fail(Common::SkipLog::Cause::ModuleNotBuilt, params.hash);
	return module != nullptr ? bind(*module) : nullptr;
#endif
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store, bool compile_compute_pipelines,
                             size_t large_manifest_workers, size_t manifest_workers, PipelineRetention retention)
    : m_graphics(graphics), m_image_heap(image_heap), m_compile_compute_pipelines(compile_compute_pipelines),
      m_large_manifest_workers(large_manifest_workers), m_manifest_workers(manifest_workers), m_retention(retention),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (m_retention == PipelineRetention::ReleaseSaved) {
		std::error_code error;
		const auto      directory = shader_store.empty() ? std::filesystem::temp_directory_path(error) : shader_store.parent_path();
		m_spill                   = SpirvSpill::Open(directory);
		PipelineCacheLog("Shader cache: pipelines are released once saved{}",
		                 m_spill != nullptr ? fmt::format(", new shader modules wait in a spill file in {}", Common::PathToString(directory))
		                                    : std::string(", new shader modules stay in the driver (no spill file)"));
	}
	m_descriptor_limits = ReadSampledDescriptorLimits(m_graphics);
	const bool driver_cache_restored = InitializeDriverCache();
#if defined(ANYPS5_KYTY)
	if (m_graphics.pipeline_library_enabled) {
		m_libraries = std::make_unique<PipelineLibraries>(*this);
	}
#endif
	if (Config::PipelineManifestRecord() && !shader_store.empty()) {
		PipelineCacheLog("Shader cache: not used while the pipeline manifest records");
		WarmUp({}, driver_cache_restored);
	} else {
		WarmUp(shader_store, driver_cache_restored);
	}
	OpenManifest();
	WarmSrtWalkers();
	const uint32_t compile_workers =
	    std::clamp<uint32_t>(std::thread::hardware_concurrency() / 2u, CompileWorkers, 16u);
	{
		std::lock_guard lock(m_job_mutex);
		for (uint32_t i = 0; i < compile_workers; i++) {
			m_workers.emplace_back([this](const std::stop_token& stop) { CompileWorker(stop); });
			++m_workers_active;
		}
	}
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) {
		const auto& chain = PipelineChainThreads();
		{
			std::lock_guard lock(m_chain_mutex);
			for (uint32_t i = 0; i < chain.threads; i++) {
				m_chain_threads.emplace_back([this, i] { ChainWorker(i); });
				++m_chain_active;
			}
		}
		if (chain.capped) {
			PipelineCacheLog("[kyty-gpl] KYTY_PIPELINE_CHAIN_THREADS={} is above {}: {} pipeline chain threads run",
			                 chain.requested, MaxPipelineChainThreads, chain.threads);
		}
		PipelineCacheLog("[kyty-gpl] pipeline chains on: {} threads", m_chain_threads.size());
	}
#endif
	if (Config::AsyncPipelinesEnabled()) {
		const uint32_t async_threads = [] {
			const uint32_t fallback =
			    std::clamp<uint32_t>(std::thread::hardware_concurrency() / 4u, 3u, 8u);
			const char* value = std::getenv("KYTY_ASYNC_PIPELINE_THREADS");
			if (value == nullptr || *value == '\0') return fallback;
			char*      end    = nullptr;
			const auto parsed = std::strtoull(value, &end, 10);
			return *end == '\0' && parsed != 0 ? static_cast<uint32_t>(std::clamp<uint64_t>(parsed, 1u, 16u))
			                                   : fallback;
		}();
		{
			std::lock_guard lock(m_async_mutex);
			for (uint32_t i = 0; i < async_threads; i++) {
				m_async_threads.emplace_back([this](const std::stop_token& stop) { AsyncPipelineWorker(stop); });
				++m_async_active;
			}
#if defined(ANYPS5_KYTY)
			if (!m_graphics.precache_rebuild_vulkan) {
				constexpr uint32_t RehydrateThreads = 6;
				for (uint32_t i = 0; i < RehydrateThreads; i++) {
					m_rehydrate_threads.emplace_back([this](const std::stop_token& stop) { RehydrateWorker(stop); });
					++m_async_active;
				}
			}
#endif
		}
	}
	m_async_handoff = !m_async_threads.empty() || m_manifest_warm;
	StartPrecompile();
}

void PipelineCache::CancelCompileWaits() {
	{
		std::lock_guard lock(m_async_mutex);
		m_foreground_compile.Cancel();
	}
	m_async_finished.notify_all();
}

void PipelineCache::CancelCompileWaitsForShutdown() {
	Common::FrameProfile::SetFailureSink(nullptr);
	Common::FrameProfile::Stop();
	CancelCompileWaits();
}

void PipelineCache::CancelCompileWaitsOn(std::stop_token stop) {
	m_cancel_on_stop.emplace(std::move(stop), std::function<void()>([this] { CancelCompileWaitsForShutdown(); }));
}

bool PipelineCache::StopCompileWorkersUntil(std::chrono::steady_clock::time_point deadline) {
	if (m_compile_workers_stopped) return true;
	m_cancel_on_stop.reset();
	CancelCompileWaits();
	m_driver_cache_timer.request_stop();
	RequestStopPrecompile();
#if defined(ANYPS5_KYTY)
	RequestStopChains();
#endif
	RequestStopWorkers();
	RequestStopManifest();
	RequestStopAsyncPipelines();
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) m_libraries->RequestStop();
#endif
	if (!m_foreground_compile.JoinUntil(deadline)) return false;
	if (!WaitPrecompileUntil(deadline)) return false;
#if defined(ANYPS5_KYTY)
	if (!WaitChainsUntil(deadline)) return false;
#endif
	if (!WaitWorkersUntil(deadline)) return false;
	if (!WaitManifestUntil(deadline)) return false;
	if (!WaitAsyncPipelinesUntil(deadline)) return false;
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr && !m_libraries->StopUntil(deadline)) return false;
#endif
	StopCompileWorkers();
	return true;
}

void PipelineCache::StopCompileWorkers() {
	if (m_compile_workers_stopped) return;
	m_walker_warmer.reset();
	m_cancel_on_stop.reset();
	CancelCompileWaits();
	m_foreground_compile.Join();
	for (const auto& abandoned: m_foreground_compile.TakeAbandoned()) {
		MemoryTelemetry::Destroy(m_graphics.device, abandoned.pipeline.pipeline);
		m_graphics.device.destroyPipelineLayout(abandoned.pipeline.pipeline_layout, nullptr);
		m_graphics.device.destroyDescriptorSetLayout(abandoned.pipeline.descriptor_set_layout, nullptr);
		m_graphics.device.destroyDescriptorSetLayout(abandoned.pipeline.fragment_set_layout, nullptr);
	}
	m_precompile = {};
#if defined(ANYPS5_KYTY)
	StopChains();
#endif
	StopWorkers();
	CloseManifest();
	StopAsyncPipelines();
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) m_libraries->Stop();
#endif
	m_compile_workers_stopped = true;
}

PipelineCache::~PipelineCache() {
	StopCompileWorkers();
	LogSrtWalkers("at the end of the session");
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) {
		for (const auto& optimized: m_libraries->TakeOptimized()) {
			MemoryTelemetry::Destroy(m_graphics.device, optimized.pipeline);
		}
	}
	LogDriverCompileSummary("session");
	for (const auto& optimized: m_optimized_deferred) {
		MemoryTelemetry::Destroy(m_graphics.device, optimized.pipeline);
	}
	for (const auto retired: m_retired_pipelines) {
		MemoryTelemetry::Destroy(m_graphics.device, retired);
	}
#endif
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			MemoryTelemetry::Destroy(m_graphics.device, pipeline.pipeline);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_native_graphics_pipelines);
	destroy(m_compute_pipelines);
	destroy(m_async_ready);
	destroy(m_async_ready_compute);
	for (const auto& native: m_async_native | std::views::values) {
		MemoryTelemetry::Destroy(m_graphics.device, native.pipeline.pipeline);
		m_graphics.device.destroyPipelineLayout(native.pipeline.pipeline_layout, nullptr);
		m_graphics.device.destroyDescriptorSetLayout(native.pipeline.descriptor_set_layout, nullptr);
		m_graphics.device.destroyDescriptorSetLayout(native.pipeline.fragment_set_layout, nullptr);
	}
#if defined(ANYPS5_KYTY)
	m_libraries.reset();
#endif
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
#if defined(ANYPS5_KYTY)
			if (module.shared_variant) continue;
#endif
			DestroyModule(module);
		}
	}
	for (const auto& variants: m_table_programs | std::views::values) {
		for (const auto& variant: variants) {
			if (variant.module) {
				DestroyModule(*variant.module);
			}
		}
	}
	Save();
	MemoryTelemetry::Destroy(m_graphics.device, m_driver_cache);
}

bool PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return false;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return false;
	}
#if defined(ANYPS5_KYTY)
	if (m_graphics.pipeline_cache_persistent) {
		if (m_graphics.compute_pipeline_binaries && !Config::GraphicsDebugDumpEnabled()) {
			m_graphics.compute_pipeline_binary_directory =
			    PipelineCacheDirectory() / (PipelineCacheTitleStem(title_id) + ".compute-v1");
			PipelineCacheLog("Vulkan pipeline binaries: {}",
			                 Common::PathToString(m_graphics.compute_pipeline_binary_directory));
		}
		m_driver_cache_path = DriverCachePath(
		    title_id, DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties(), SplitDescriptorSets(m_graphics)));
	}
#else
	m_driver_cache_path     = PipelineCacheDirectory() / (title_id + ".bin");
#endif
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = !m_driver_cache_path.empty() && Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else if (!m_driver_cache_path.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	DriverCacheFile::Payload       initial_data;
	MemoryTelemetry::PipelineBytes tracked_bytes;
	if (cache_exists) {
		const auto read = DriverCacheFile::Read(
		    m_driver_cache_path, DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties(), SplitDescriptorSets(m_graphics)), initial_data,
		    [&](size_t bytes) { tracked_bytes.Set(bytes); });
		if (read == DriverCacheFile::ReadResult::InvalidSize) {
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		} else if (read == DriverCacheFile::ReadResult::Mismatch) {
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (driver or data mismatch)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size;
	create.pInitialData    = initial_data.size == 0 ? nullptr : initial_data.data.get();
	auto result = MemoryTelemetry::Create(m_graphics.device, create, m_driver_cache);
	if (result != vk::Result::eSuccess && initial_data.size != 0) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data = {};
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = MemoryTelemetry::Create(m_graphics.device, create, m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return false;
	}
	if (initial_data.size != 0) {
		m_driver_cache_saved_size = initial_data.size;
		m_driver_cache_saved_hash = initial_data.hash;
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
	if (m_driver_cache_path.empty()) {
		return false;
	}
	m_driver_cache_posted = std::chrono::steady_clock::now();
	m_driver_cache_timer = std::jthread([this](const std::stop_token& stop) {
		while (!stop.stop_requested()) {
			std::this_thread::sleep_for(DriverCacheTimerPeriod);
			std::lock_guard lock(m_driver_cache_mutex);
			PostDueDriverCache();
		}
	});
	return initial_data.size != 0;
}

void PipelineCache::CheckpointDriverCache(bool slow_creation) {
	if (m_driver_cache == nullptr || m_driver_cache_path.empty()) {
		return;
	}
	std::lock_guard lock(m_driver_cache_mutex);
	m_driver_cache_dirty = true;
	if (slow_creation) {
		m_next_driver_cache_save = std::min(m_next_driver_cache_save,
		                                    m_driver_cache_posted + SlowCreationSaveInterval);
	}
	PostDueDriverCache();
}

void PipelineCache::NoteCreatedPipeline(std::chrono::steady_clock::time_point started) {
#if defined(ANYPS5_KYTY)
	m_pipelines_created.fetch_add(1, std::memory_order_relaxed);
#endif
	if (!ConsumeDriverCacheWritten()) {
		return;
	}
	CheckpointDriverCache(std::chrono::steady_clock::now() - started >= SlowCreation);
}

void PipelineCache::PostDueDriverCache(bool force) {
	if (!m_driver_cache_dirty) {
		return;
	}
	if (const auto now = std::chrono::steady_clock::now(); force || now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_driver_cache_posted    = now;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		++m_driver_cache_pending;
		m_store.Post([this] {
			WriteDriverCache(true);
			std::lock_guard lock(m_driver_cache_mutex);
			--m_driver_cache_pending;
		});
	}
}

void PipelineCache::Save() {
	m_driver_cache_timer = {};
	m_store.Finish();
	FlushDriverCache();
}

void PipelineCache::FlushDriverCache() {
	bool dirty = false;
	{
		std::lock_guard lock(m_driver_cache_mutex);
		dirty = std::exchange(m_driver_cache_dirty, false) || m_driver_cache_pending != 0;
	}
	if (dirty) {
		WriteDriverCache(false);
	}
}

void PipelineCache::WriteDriverCache(bool checkpoint) {
	std::lock_guard write(m_driver_cache_write_mutex);
	size_t                     size = 0;
	vk::Result                 result;
	std::unique_ptr<uint8_t[]> payload;
	MemoryTelemetry::PipelineBytes tracked_bytes;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0) {
			break;
		}
		if (const auto memory = Common::ReadSystemMemory();
		    memory && !ManifestAdmission::CheckpointFits(size, memory->total, memory->available)) {
			if (checkpoint) {
				std::lock_guard lock(m_driver_cache_mutex);
				m_driver_cache_dirty = true;
			} else {
				PipelineCacheLog("Vulkan pipeline cache: save skipped ({:.2f} MB, {:.2f} MB of memory available)",
				                 static_cast<double>(size) / 1'000'000.0,
				                 static_cast<double>(memory->available) / 1'000'000.0);
			}
			return;
		}
		payload = std::make_unique_for_overwrite<uint8_t[]>(size);
		tracked_bytes.Set(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.get());
		if (result != vk::Result::eIncomplete) {
			break;
		}
		payload.reset();
		tracked_bytes.Set(0);
	}
	if (result != vk::Result::eSuccess || size == 0) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	const auto payload_hash = XXH3_64bits(payload.get(), size);
	if (size == m_driver_cache_saved_size && payload_hash == m_driver_cache_saved_hash) {
		return;
	}
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	const auto written = DriverCacheFile::Write(
	    m_driver_cache_path,
	    DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties(), SplitDescriptorSets(m_graphics)),
	    std::span<const uint8_t>(payload.get(), size), DriverCacheFile::ChunkBytes, payload_hash);
	if (written == DriverCacheFile::WriteResult::NoSpace) {
		PipelineCacheLog("Vulkan pipeline cache: not saved, not enough disk space for {:.2f} MB in {}",
		                 static_cast<double>(size) / 1'000'000.0,
		                 Common::PathToString(m_driver_cache_path.parent_path()));
		return;
	}
	if (written != DriverCacheFile::WriteResult::Written) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	m_driver_cache_saved_size = size;
	m_driver_cache_saved_hash = payload_hash;
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(size) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state, bool prefer_generic) {
	ResolveGraphicsPrograms(command.GetRegisters(), command.GetUserConfig(), command.GetShaders(),
	                        state, nullptr, prefer_generic);
}

bool PipelineCache::GetGraphicsProgramsAhead(const HW::Context&    context,
                                             const HW::UserConfig& user_config,
                                             const HW::Shader& shaders, DrawRenderState& state,
                                             ProgramResolution& ahead) {
	return ResolveGraphicsPrograms(context, user_config, shaders, state, &ahead);
}

#if defined(ANYPS5_KYTY)
struct PipelineCache::ChainJob {
	ShaderParams                         pixel_params;
	ShaderPixelInputInfo                 pixel_info;
	std::array<ShaderParams, 3>          vertex_params;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	uint32_t                             vertex_count     = 1;
	PipelineStaticParameters             params;
};
#endif

bool PipelineCache::ResolveGraphicsPrograms(const HW::Context&    context,
                                            const HW::UserConfig& user_config,
                                            const HW::Shader& shaders, DrawRenderState& state,
                                            ProgramResolution* ahead, bool prefer_generic) KYTY_NO_THREAD_SAFETY_ANALYSIS {
	if (ahead == nullptr) Common::SkipLog::Request(0);
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = shaders.GetVs();
	const auto& pixel_regs        = shaders.GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	uint32_t    sx_active_targets   = 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
			if (context.GetRenderTarget(slot).base.addr != 0) {
				sx_active_targets |= 1u << slot;
			}
		}
	}
	const auto& db = sh.db_shader_control;
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	if (pixel_active) {
		const auto& sx = context.GetSxDownconvert();
		const auto unsupported = sx.UnsupportedManualTargets(sx_active_targets);
		if (unsupported != 0u) {
			if (ahead != nullptr) {
				ahead->reads.Fail(AheadRefusal::Stage);
				return false;
			}
			if (context.GetColorControl().mode == 1u) {
				EXIT("unsupported SX_PS_DOWNCONVERT conversion: mrt_mask=0x%02x control=0x%02x "
				     "formats=0x%08x\n", unsupported, sx.control, sx.formats);
			}
		}
	}
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
#if defined(ANYPS5_KYTY)
	if (ahead != nullptr && !t_ahead_unlocked && ProgramLock::Narrow()) {
		SyncAheadWrites(AheadWritesSequence());
	}
#endif
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
#if defined(ANYPS5_KYTY)
		if (!Config::TessellationEnabled()) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::TessellationOff);
			return false;
		}
#endif
		if ((context.GetShaderStages() & 0x20u) != 0) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::TessellationWithGeometry);
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return false;
		}
#if defined(ANYPS5_KYTY)
		if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", "PipelineCache::ResolveGraphicsPrograms",
		                           0, vertex_regs.ls_regs.data_addr, ahead != nullptr,
		                           [&] { vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info); })) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::StageNotPrepared);
			vertex_info[0].stage = {};
			if (ahead != nullptr) ahead->reads.Fail(AheadRefusal::Stage);
			return ahead == nullptr;
		}
#else
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
#endif
#if defined(ANYPS5_KYTY)
		const auto skip_tessellation = [&] {
			Common::SkipLog::Fail(Common::SkipLog::Cause::TessellationLayout, vertex_params[1].hash);
			vertex_info[0].stage = {};
			if (ahead != nullptr) ahead->reads.Fail(AheadRefusal::Stage);
			return ahead == nullptr;
		};
#endif
		auto tess = vertex_info[0].tess;
		{
			const ProgramLockGuard lock(m_program_lock);
			if (!ResolveTessellationLayout(sh, vertex_params[0], vertex_params[1], vertex_regs.ls_regs.data_addr,
			                               ahead != nullptr, tess)) {
				if (ahead != nullptr) {
					ahead->reads.Fail(AheadRefusal::Stage);
					return false;
				}
				Common::SkipLog::Fail(Common::SkipLog::Cause::TessellationLayout, vertex_params[0].hash);
				vertex_info[0].stage = {};
				return true;
			}
		}
#if defined(ANYPS5_KYTY)
		if (tess.merged_hull != 0) {
			const auto& device = m_graphics.GetPhysicalDeviceProperties().limits;
			const ShaderRecompiler::TessellationLimits limits {
			    .per_vertex_input_components  = device.maxTessellationControlPerVertexInputComponents,
			    .per_vertex_output_components = device.maxTessellationControlPerVertexOutputComponents,
			    .per_patch_output_components  = device.maxTessellationControlPerPatchOutputComponents,
			    .total_output_components      = device.maxTessellationControlTotalOutputComponents,
			};
			if (!Common::Fallback::Run(
			        "draw or dispatch skipped: its shader stage could not be prepared",
			        "PipelineCache::ResolveGraphicsPrograms", vertex_params[1].hash,
			        vertex_regs.ls_regs.data_addr, ahead != nullptr,
			        [&] { ShaderRecompiler::RequireMergedHullLimits(tess, limits); })) {
				return skip_tessellation();
			}
		}
#endif
		for (auto& stage: vertex_info) {
			stage.tess = tess;
		}
	} else {
#if defined(ANYPS5_KYTY)
		if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", "PipelineCache::ResolveGraphicsPrograms",
		                           0, vertex_regs.es_regs.data_addr, ahead != nullptr,
		                           [&] { vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]); })) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::StageNotPrepared);
			vertex_info[0].stage = {};
			if (ahead != nullptr) ahead->reads.Fail(AheadRefusal::Stage);
			return ahead == nullptr;
		}
#else
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
#endif
	}
	if (ahead != nullptr && ahead->reads.Failed()) {
		return false;
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || mesh_active || tess_active ||
		                     !pixel_active || (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     user_config.GetPrimType() != Prospero::PrimitiveType::kTriList);
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::MeshLimits, vertex_params[0].hash);
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			if (ahead != nullptr) {
				ahead->reads.Fail(AheadRefusal::Stage);
			}
			return false;
		}
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
#if defined(ANYPS5_KYTY)
		if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", "PipelineCache::ResolveGraphicsPrograms",
		                           0, pixel_regs.ps_regs.data_addr, ahead != nullptr,
		                           [&] { pixel_params = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info); })) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::StageNotPrepared);
			vertex_info[0].stage = {};
			if (ahead != nullptr) ahead->reads.Fail(AheadRefusal::Stage);
			return ahead == nullptr;
		}
#else
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
#endif
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
#if defined(ANYPS5_KYTY)
			const auto& blend_control = context.GetBlendControl(slot);
			const bool  replace       = blend_control.color_srcblend == 1u && blend_control.color_destblend == 0u &&
			                            blend_control.color_comb_fcn == 0u;
			const bool  blend         = blend_control.enable && !rt.info.blend_bypass && !replace;
			const auto  write_mask    = mapping.ApplyMask(target_mask) & mapping.ApplyMask(shader_mask) & 7u;
			if (write_mask == 0u || pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u src=%u dst=%u fcn=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend), blend_control.color_srcblend,
				     blend_control.color_destblend, blend_control.color_comb_fcn);
			}
			if (blend || write_mask != 7u) {
				const auto& depth       = context.GetDepthControl();
				const auto& stencil     = context.GetStencilMask();
				const bool  ds_tests    = depth.z_enable || depth.stencil_enable || depth.depth_bounds_enable;
				const bool  ds_writes   = (depth.z_enable && depth.z_write_enable) ||
				                          (depth.stencil_enable &&
				                           (stencil.stencil_writemask != 0u || stencil.stencil_writemask_bf != 0u));
				const auto  unsupported = [&](uint8_t factor) {
					return factor > static_cast<uint8_t>(Prospero::BlendFactor::kSrcAlphaSaturate);
				};
				const char* refusal = nullptr;
				if (!m_graphics.fragment_shader_pixel_interlock_enabled) {
					refusal = "the device lacks fragmentShaderPixelInterlock";
				} else if (rt.attrib.num_samples != 0u || rt.attrib.num_fragments != 0u) {
					refusal = "the target is multisampled";
				} else if (blend && (unsupported(blend_control.color_srcblend) ||
				                     unsupported(blend_control.color_destblend) ||
				                     blend_control.color_comb_fcn > 4u)) {
					refusal = "the blend uses a constant or second-source factor";
				} else if (pixel_info.ps_depth_export_enable || pixel_info.ps_sample_mask_export_enable ||
				           sh.AlphaToMask()) {
					refusal = "the pixel shader exports depth or coverage";
				} else if (pixel_info.ps_pixel_kill_enable && !pixel_info.ps_early_z && ds_writes) {
					refusal = "the pixel shader kills pixels under late tests of a draw writing depth or stencil";
				}
				if (refusal != nullptr) {
					EXIT("unsupported packed UNorm render-target blend: slot=%u export=%u write_mask=0x%x "
					     "blend=%u src=%u dst=%u fcn=%u: %s\n",
					     slot, export_index, write_mask, static_cast<uint32_t>(blend),
					     blend_control.color_srcblend, blend_control.color_destblend,
					     blend_control.color_comb_fcn, refusal);
				}
				const ShaderPackedBlend packed {
				    .src_factor = static_cast<uint8_t>(blend ? blend_control.color_srcblend : 1u),
				    .dst_factor = static_cast<uint8_t>(blend ? blend_control.color_destblend : 0u),
				    .op         = static_cast<uint8_t>(blend ? blend_control.color_comb_fcn : 0u),
				    .write_mask = static_cast<uint8_t>(write_mask),
				    .blend      = blend,
				    .clamp      = rt.info.blend_clamp};
				pixel_info.target_packed_blend_mask |= 1u << export_index;
				pixel_info.target_packed_blend[export_index] = packed.Encode();
				pixel_info.target_packed_blend_tests |= ds_tests;
			}
#else
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
#endif
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
#if defined(ANYPS5_KYTY)
		if ((pixel_info.target_packed_blend_mask & 1u) != 0u &&
		    pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
			pixel_info.alpha_blend_source       = ShaderAlphaBlendSource::None;
			pixel_info.dual_source_blending     = false;
			pixel_info.target_output_mode[1]    = 0;
			pixel_info.target_export_mapping[1] = {};
		}
#endif
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	using ShaderRecompiler::IR::PushData;
	if (ahead != nullptr) {
#if defined(ANYPS5_KYTY)
		t_ahead_missing            = false;
		t_rehydrate_graphics_count = 0;
#endif
		bool       resolved     = false;
		const auto run_ahead    = [&] {
			const ProgramLockMaybe lock(m_program_lock, !t_ahead_unlocked);
			const ShaderModule* pixel_module = nullptr;
			if (pixel_active) {
				auto push_data_cursor = PushData::GraphicsStageCursor(ShaderType::Pixel);
				pixel_module = GetAhead(pixel_params, pixel_info, push_data_cursor, *ahead);
			}
			for (uint32_t i = 0; i < (tess_active ? 3u : 1u) && !ahead->reads.Failed(); i++) {
				auto push_data_cursor = PushData::GraphicsStageCursor(vertex_info[i].logical_stage);
				GetAhead(vertex_params[i], vertex_info[i], push_data_cursor, *ahead);
			}
			if (ahead->reads.Failed()) {
#if defined(ANYPS5_KYTY)
				if (t_ahead_missing && pixel_active && !m_chain_threads.empty() && PreparesGraphicsLibraries()) {
					auto job          = std::make_unique<ChainJob>();
					job->pixel_params = pixel_params;
					job->pixel_info   = pixel_info;
					job->vertex_count = tess_active ? 3u : 1u;
					for (uint32_t i = 0; i < job->vertex_count; i++) {
						job->vertex_params[i] = vertex_params[i];
						job->vertex_info[i]   = vertex_info[i];
					}
					job->params           = LibraryStaticParameters(context, user_config, tess_active,
					                                                vertex_info[0].tess, true,
					                                                pixel_info.ps_sample_shading);
					QueueChain(std::move(job));
				}
#endif
				return;
			}
			if (pixel_module != nullptr) {
				for (const auto& output: pixel_module->info.info.outputs) {
					if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
					    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
						state.mrt_mask |= 1u << output.location;
					}
				}
				state.mrt_mask &= color_output_mask;
			}
			resolved = true;
		};
		run_ahead();
#if defined(ANYPS5_KYTY)
		for (size_t i = 0; i < t_rehydrate_graphics_count; i++) {
			RehydrateReleasedGraphicsAhead(t_rehydrate_graphics[i]);
		}
#endif
		return resolved;
	}
	const ProgramLockMaybe lock(m_program_lock, true);
	if (pixel_active) {
		auto push_data_cursor = PushData::GraphicsStageCursor(ShaderType::Pixel);
		const auto* pixel_module = GetProgram(pixel_params, pixel_info, push_data_cursor, prefer_generic);
		if (pixel_module == nullptr) {
			vertex_info[0].stage = {};
			return true;
		}
		for (const auto& output: pixel_module->info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		auto push_data_cursor = PushData::GraphicsStageCursor(vertex_info[i].logical_stage);
		GetProgram(vertex_params[i], vertex_info[i], push_data_cursor, prefer_generic);
	}
	return true;
}

bool DeferredImageHeap::Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
                                ShaderRecompiler::IR::ImageHeapView&          view) {
	if (request.root == nullptr || (request.fixed_kinds.empty() && (!m_allow_tables || !request.table))) {
		if (!m_allow_tables) m_refused = true;
		return false;
	}
	auto& entry = Add(DeferredHeapRequest::Kind::Table, view);
	entry.root  = *request.root;
	entry.fixed_kinds.assign(request.fixed_kinds.begin(), request.fixed_kinds.end());
	entry.table             = request;
	entry.table.root        = nullptr;
	entry.table.fixed_kinds = {};
	return true;
}

bool DeferredImageHeap::AcquireList(const ShaderRecompiler::IR::ImageHeapList& list, ShaderRecompiler::IR::ImageHeapView& view) {
	if (list.root == nullptr || list.table != nullptr || list.fixed_kinds.empty()) {
		if (!m_allow_tables) m_refused = true;
		return false;
	}
	auto& entry    = Add(DeferredHeapRequest::Kind::List, view);
	entry.root     = *list.root;
	entry.owner    = list.owner;
	entry.resource = list.resource;
	entry.fixed_kinds.assign(list.fixed_kinds.begin(), list.fixed_kinds.end());
	entry.values.assign(list.values.begin(), list.values.end());
	return true;
}

bool DeferredImageHeap::NullSlots(ShaderRecompiler::IR::ImageHeapView& view) {
	Add(DeferredHeapRequest::Kind::Null, view);
	return true;
}

DeferredHeapRequest& DeferredImageHeap::Add(DeferredHeapRequest::Kind kind, ShaderRecompiler::IR::ImageHeapView& view) {
	view        = {.slots = m_requests.size(), .slot_count = Slots};
	auto& entry = m_requests.emplace_back();
	entry.kind  = kind;
	return entry;
}

bool PlaceDeferredHeap(const ShaderModule& module, const ShaderRecompiler::IR::ResourceSnapshot& resources,
                       std::vector<DeferredHeapRequest>& requests) {
	const auto& images = module.info.info.images;
	const auto& flat   = resources.flattened_srt;
	for (uint32_t root = 0; root < images.size(); ++root) {
		const auto& image = images[root];
		if (!image.heap || image.indirect_root != root) continue;
		const auto offset = image.indirect_mapping_offset;
		if (offset >= flat.size() || flat.size() - offset < 3u || flat[offset] != DeferredImageHeap::Slots ||
		    flat[offset + 2u] != 0u || flat[offset + 1u] >= requests.size() ||
		    requests[flat[offset + 1u]].offset != UINT32_MAX)
			return false;
		requests[flat[offset + 1u]].offset = offset;
	}
	return true;
}

bool ProgramResolution::AcquireDeferredHeap(ShaderRecompiler::IR::ImageHeapSource& heap) {
	for (uint32_t stage = 0; stage < stages; ++stage) {
		auto& flat = resources[stage].flattened_srt;
		for (auto& request: heap_requests[stage]) {
			if (request.offset == UINT32_MAX) continue;
			ShaderRecompiler::IR::ImageHeapView view;
			bool                                acquired = false;
			if (request.kind == DeferredHeapRequest::Kind::Null) {
				acquired = heap.NullSlots(view);
			} else if (request.kind == DeferredHeapRequest::Kind::List) {
				acquired = heap.AcquireList({.owner       = request.owner,
				                             .resource    = request.resource,
				                             .root        = &request.root,
				                             .values      = request.values,
				                             .fixed_kinds = request.fixed_kinds},
				                            view);
			} else {
				auto table        = request.table;
				table.root        = &request.root;
				table.fixed_kinds = request.fixed_kinds;
				acquired          = heap.Acquire(table, view) &&
				           (!table.table || view.kinds.empty() ||
				            (view.kinds.size() == 1u &&
				             ShaderRecompiler::IR::ImageTableHeapExemplar(request.root, view.kinds[0])));
			}
			if (!acquired || request.offset >= flat.size() || flat.size() - request.offset < 3u) return false;
			flat[request.offset]      = view.slot_count;
			flat[request.offset + 1u] = static_cast<uint32_t>(view.slots);
			flat[request.offset + 2u] = static_cast<uint32_t>(view.slots >> 32u);
		}
	}
	return true;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetAhead(const ShaderParams& params, InputInfo& input_info,
                                            uint32_t& push_data_cursor, ProgramResolution& ahead) {
	thread_local ProgramKey base_key;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		base_key.stage = input_info.logical_stage;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		base_key.stage = ShaderType::Pixel;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		base_key.stage = ShaderType::Compute;
	}
	base_key.hash            = params.hash;
	base_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, base_key.static_state);
	const bool unlocked = t_ahead_unlocked;

	bool permanent_samplers = false;
	bool hinted_samplers    = false;
	bool hinted_buffers     = false;
	{
		const ProgramLockMaybe lock(m_program_lock, unlocked);
		auto                   hint_entry = m_program_cache.end();
		if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			const auto generic_entry = FindGenericGraphicsProgram(m_program_cache, base_key);
			if (generic_entry != m_program_cache.end() && generic_entry->second.GenericModule(push_data_cursor) != nullptr) {
				hint_entry = generic_entry;
			}
		}
		const auto exact_entry = m_program_cache.find(base_key);
		if (exact_entry != m_program_cache.end() && exact_entry->second.skip_dispatch &&
		    exact_entry->second.serve_runtime_samplers) {
			permanent_samplers = true;
		} else {
			if (hint_entry == m_program_cache.end()) hint_entry = exact_entry;
			if (hint_entry != m_program_cache.end()) {
				hinted_samplers =
				    hint_entry->second.prefer_runtime_samplers || hint_entry->second.serve_runtime_samplers;
				if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
					hinted_buffers = hint_entry->second.prefer_runtime_buffers;
				}
			}
		}
	}

	const auto try_resolve = [&](ProgramKey key, bool allow_queue) KYTY_NO_THREAD_SAFETY_ANALYSIS -> const ShaderModule* {
		Program*            program   = nullptr;
		const ShaderModule* generic   = nullptr;
		bool                has_calls = false;
		std::shared_ptr<const Program::AheadCallSnapshot>         call_snapshot;
		std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> call_plan;
		std::vector<std::pair<uint64_t, uint64_t>>                call_reads;
		{
			const ProgramLockMaybe lock(m_program_lock, unlocked);
			auto entry = m_program_cache.end();
			if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
				entry = FindGenericGraphicsProgram(m_program_cache, key);
				if (entry != m_program_cache.end()) generic = entry->second.GenericModule(push_data_cursor);
			}
			if (!generic) entry = m_program_cache.find(key);
#if defined(ANYPS5_KYTY)
			if (entry != m_program_cache.end()) {
				if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
					RecordRehydrateCompute(entry->second.modules);
				} else {
					RecordRehydrateGraphics(generic, entry->second.modules);
				}
			}
			if (ahead.translate_only) {
				if (ahead.reads.Failed()) {
					m_submit_ahead.refused.fetch_add(1, std::memory_order_relaxed);
				} else if (entry != m_program_cache.end() || m_in_flight.contains(key)) {
					m_submit_ahead.known.fetch_add(1, std::memory_order_relaxed);
				} else if (m_speculative_failed_programs.contains(key)) {
					m_submit_ahead.refused.fetch_add(1, std::memory_order_relaxed);
				} else if (allow_queue) {
					QueueCompile(key, params, input_info, push_data_cursor, nullptr, false, true);
					NoteSubmitAheadRequest(key);
				}
				return nullptr;
			}
			NoteSubmitAheadLookup(key, entry != m_program_cache.end() ? &entry->second : nullptr);
#endif
			if (entry == m_program_cache.end() && ahead.stages != ProgramResolution::MaxStages) {
#if defined(ANYPS5_KYTY)
				if (allow_queue) {
					if (!m_speculative_failed_programs.contains(key)) {
						QueueCompile(key, params, input_info, push_data_cursor, nullptr, false, true);
					} else {
						m_speculative_skipped.fetch_add(1, std::memory_order_relaxed);
					}
					t_ahead_missing = true;
				}
#else
				if (allow_queue) QueueCompile(key, params, input_info, push_data_cursor, nullptr);
#endif
			}
			constexpr bool is_compute = std::is_same_v<InputInfo, ShaderComputeInputInfo>;
			auto           refusal    =
			    entry == m_program_cache.end()                ? AheadRefusal::Compiling
			    : ahead.stages == ProgramResolution::MaxStages || entry->second.skip_dispatch ? AheadRefusal::Shape
			    : !is_compute && generic == nullptr &&
			            std::ranges::any_of(entry->second.modules,
			                                [](const ShaderModule& module) { return module.info.info.uses_image_heap; })
			        ? AheadRefusal::ImageHeap
			        : AheadRefusal::None;
			if (refusal == AheadRefusal::None && entry->second.call_source != nullptr) {
				if (generic == nullptr && entry->second.ahead_call_snapshot != nullptr) {
					const auto& snapshot = *entry->second.ahead_call_snapshot;
					const auto  user     = std::span(params.user_data).first(params.user_data_count);
					if (!snapshot.expand_calls ||
					    (snapshot.expand_base == params.Base() &&
					     std::ranges::equal(snapshot.expand_user_data, user))) {
						has_calls     = true;
						call_snapshot = entry->second.ahead_call_snapshot;
					}
				}
				if (!has_calls) {
					refusal = AheadRefusal::Calls;
				}
			}
			if (refusal != AheadRefusal::None) {
				ahead.reads.Fail(refusal);
				return nullptr;
			}
			call_plan = entry->second.resource_plan;
			program   = &entry->second;
		}
		const auto stage_index    = ahead.stages++;
		auto&      resources      = ahead.resources[stage_index];
		auto&      specialization = ahead.specializations[stage_index];
		const auto* active_plan   = call_plan.get();
		ahead.held_plans[stage_index] = std::move(call_plan);
		ahead.plans[stage_index]      = active_plan;
		ahead.reads.SetStage(stage_index, generic ? nullptr : active_plan);
		const auto pending_write = t_ahead_guest_writes.writes.empty() ? nullptr : AheadPendingWrite;
		auto&             heap_requests = ahead.heap_requests[stage_index];
		DeferredImageHeap deferred_heap(heap_requests, generic != nullptr);
		heap_requests.clear();
		ShaderRecompiler::IR::SrtRuntime runtime {
		    .user_data                  = std::span(params.user_data).first(params.user_data_count),
		    .shader_base                = params.Base(),
		    .userdata                   = &ahead.reads,
		    .read_specialization_memory = ReadAheadStrict,
		    .image_heap                 = std::is_same_v<InputInfo, ShaderComputeInputInfo> ||
		                                  (generic != nullptr && generic->info.info.uses_image_heap)
		                                  ? &deferred_heap
		                                  : nullptr,
		    .record_load                = RecordAheadLoad,
		    .record_loads               = RecordAheadLoads,
		    .gpu_produced               = AheadGpuProduced,
		    .pending_write              = pending_write,
		};
		if (has_calls) {
			runtime.call_words = call_snapshot->call_words;
			runtime.source_reads = &call_snapshot->source_reads;
			if (call_snapshot->expand_calls) {
				std::vector<uint32_t> observed;
				for (const auto& read: call_snapshot->expand_reads) {
					observed.resize(read.words.size());
					if (!ahead.reads.ReadCallBytes(read.address, observed) || observed != read.words) {
						ahead.reads.Fail(AheadRefusal::Calls);
						return nullptr;
					}
				}
			} else {
				std::vector<uint32_t> flat;
				if (!ShaderRecompiler::IR::WalkSrt(*call_snapshot->call_targets, runtime, flat, &call_reads)) {
					ahead.reads.Fail(AheadRefusal::Calls);
					return nullptr;
				}
				std::vector<uint32_t> observed;
				std::vector<uint64_t> call_addresses;
				for (const auto& site: call_snapshot->call_sites) {
					uint32_t low  = 0;
					uint32_t high = 0;
					if (!ShaderRecompiler::IR::WalkedValue(*call_snapshot->call_targets, site.target[0], low) ||
					    !ShaderRecompiler::IR::WalkedValue(*call_snapshot->call_targets, site.target[1], high)) {
						ahead.reads.Fail(AheadRefusal::Calls);
						return nullptr;
					}
					const auto address = ((uint64_t {high} << 32u) | low) & ~uint64_t {3};
					if (address == 0u) {
						ahead.reads.Fail(AheadRefusal::Calls);
						return nullptr;
					}
					observed.resize(site.expected.size());
					if (!ahead.reads.ReadCallBytes(address, observed) || observed != site.expected) {
						ahead.reads.Fail(AheadRefusal::Calls);
						return nullptr;
					}
					if (std::ranges::find(call_addresses, address) == call_addresses.end()) {
						call_addresses.push_back(address);
						call_reads.emplace_back(address, site.expected.size() * sizeof(uint32_t));
					}
				}
				runtime.source_reads = &call_reads;
			}
		}
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			runtime.workgroup_counts      = input_info.workgroup_counts;
			runtime.indirect_args_address = input_info.indirect_args_address;
		}
		runtime.runtime_stride = RuntimeStride(key.stage, params.hash);
		runtime.runtime_compute_buffer_addresses = key.stage == ShaderType::Compute;
		t_ahead_unread_load = false;
		t_ahead_unknown_write = false;
#if defined(ANYPS5_KYTY)
		runtime.defer_flat_loads  = true;
		runtime.note_around_loads = true;
		ShaderRecompiler::IR::SrtDeferredLoadsOfThread().clear();
		ShaderRecompiler::IR::SrtAroundLoadsOfThread().clear();
#endif
		const bool materialized = generic
		    ? ShaderRecompiler::IR::MaterializeGenericGraphics(*active_plan, runtime, resources,
		                                                       specialization, generic->specialization)
		    : ShaderRecompiler::IR::MaterializeResources(*active_plan, runtime, resources, specialization);
		if (!materialized || t_ahead_unknown_write) {
			ahead.reads.Fail(!materialized && deferred_heap.Refused() ? AheadRefusal::ImageHeap : AheadRefusal::Materialize);
			return nullptr;
		}
#if defined(ANYPS5_KYTY)
		if (!ShaderRecompiler::IR::SrtDeferredLoadsOfThread().empty()) {
			ahead.reads.NoteDeferredLoads(ShaderRecompiler::IR::SrtDeferredLoadsOfThread());
		}
		ahead.reads.NoteAroundLoads(ShaderRecompiler::IR::SrtAroundLoadsOfThread());
#endif
		NoteAheadWrites(*active_plan, resources);
		if (generic && generic->info.info.uses_image_heap && !PlaceDeferredHeap(*generic, resources, heap_requests)) {
			ahead.reads.Fail(AheadRefusal::ImageHeap);
			return nullptr;
		}
		if (generic) {
			input_info.stage = {.module = generic, .resources = &resources};
#if defined(ANYPS5_KYTY)
			ahead.stage_infos[stage_index] = &generic->info;
#endif
			generic->info.bindings.AdvancePushData(push_data_cursor);
			return generic;
		}
		const auto matches = [&](const ShaderModule& candidate) {
			const auto& layout = candidate.info.bindings;
			return layout.push_data_start_dword ==
			           ShaderRecompiler::IR::PushData::StartFor(push_data_cursor,
			                                                    layout.ShaderDataDwords()) &&
			       candidate.specialization == specialization &&
			       (!has_calls || std::ranges::equal(candidate.function_code, call_snapshot->function_code));
		};
		const ProgramLockMaybe lock(m_program_lock, unlocked);
		auto&                  modules = program->modules;
		auto&                  last    = program->last_module[1];
		auto                   module  = last < modules.size() && matches(modules[last])
		                    ? modules.begin() + static_cast<std::ptrdiff_t>(last)
		                    : std::ranges::find_if(modules, matches);
#if defined(ANYPS5_KYTY)
		const bool same_call_state =
		    !has_calls || (program->ahead_call_snapshot == call_snapshot && program->resource_plan.get() == active_plan);
		if (module == modules.end() && same_call_state &&
		    program->ShareModule(specialization, resources, push_data_cursor, has_calls,
		                         has_calls ? std::span<const uint32_t>(call_snapshot->function_code)
		                                   : std::span<const uint32_t> {})) {
			module = modules.end() - 1;
		}
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			const auto* exact = module != modules.end() ? &*module : nullptr;
			if (ShaderRecompiler::IR::GenericComputeVariants() && (exact == nullptr || !ComputePipelineReady(*exact, true)) &&
			    (FindReadyComputeVariant(*program, resources, specialization, push_data_cursor, exact, true) != SIZE_MAX ||
			     FindReadyComputeVariant(*program, resources, specialization, push_data_cursor, exact, true, true) != SIZE_MAX)) {
				ahead.reads.Fail(AheadRefusal::Variant);
				return nullptr;
			}
		}
#endif
		if (module == modules.end()) {
			if (deferred_heap.Refused()) {
				ahead.reads.Fail(AheadRefusal::ImageHeap);
				return nullptr;
			}
			if (has_calls) {
				ahead.reads.Fail(AheadRefusal::Calls);
				return nullptr;
			}
#if defined(ANYPS5_KYTY)
			if (!program->failed_variants.empty() && program->Failed(specialization, push_data_cursor)) {
				ahead.reads.Fail(AheadRefusal::Variant);
				return nullptr;
			}
#endif
			const bool queued = allow_queue && (t_ahead_unread_load || !ahead.reads.MayHaveReadGpuWrites());
			if (queued) {
#if defined(ANYPS5_KYTY)
				auto promoted = specialization;
				program->PromoteEmptyBuffers(resources, promoted, push_data_cursor);
				if (TakesSpeculativeCompile(*program, key, promoted, push_data_cursor, t_ahead_unread_load)) {
					QueueCompile(key, params, input_info, push_data_cursor, &promoted, false, true);
					t_ahead_missing = true;
				}
#else
				QueueCompile(key, params, input_info, push_data_cursor, &specialization);
#endif
			}
			ahead.reads.Fail(queued ? AheadRefusal::Variant : AheadRefusal::GpuVariant);
			return nullptr;
		}
		if (module->info.info.uses_image_heap) {
			if (!PlaceDeferredHeap(*module, resources, heap_requests)) {
				ahead.reads.Fail(AheadRefusal::ImageHeap);
				return nullptr;
			}
		} else {
			heap_requests.clear();
		}
		last = static_cast<size_t>(module - modules.begin());
		input_info.stage = {.module = &*module, .resources = &resources};
#if defined(ANYPS5_KYTY)
		ahead.stage_infos[stage_index] = &module->info;
#endif
		module->info.bindings.AdvancePushData(push_data_cursor);
		return &*module;
	};

	if (permanent_samplers) {
		return try_resolve(WithRuntimeSamplers(base_key), true);
	}
	const auto try_hint = [&](const ProgramKey& hint_key) -> const ShaderModule* {
		const auto     reads_cp     = ahead.reads.SaveCheckpoint();
		const uint32_t saved_stages = ahead.stages;
		const uint32_t saved_cursor = push_data_cursor;
		const auto     saved_stage  = input_info.stage;
		const auto*    hinted       = try_resolve(hint_key, false);
		if (hinted != nullptr && !ahead.reads.Failed()) {
			return hinted;
		}
		ahead.reads.RestoreCheckpoint(reads_cp);
		for (uint32_t s = saved_stages; s < ahead.stages; ++s) {
			ahead.held_plans[s].reset();
			ahead.plans[s] = nullptr;
			ahead.heap_requests[s].clear();
#if defined(ANYPS5_KYTY)
			ahead.stage_infos[s] = nullptr;
#endif
		}
		ahead.stages     = saved_stages;
		push_data_cursor = saved_cursor;
		input_info.stage = saved_stage;
		return nullptr;
	};
	if (hinted_buffers) {
		if (const auto* hinted = try_hint(WithRuntimeBuffers(base_key))) return hinted;
	}
	if (hinted_samplers) {
		if (const auto* hinted = try_hint(WithRuntimeSamplers(base_key))) return hinted;
	}
	return try_resolve(base_key, true);
}

struct PipelineCache::CompileJob {
	std::stop_source                                            admission_stop;
	ProgramKey                                                  key;
	ShaderParams                                                params;
	std::unique_ptr<ShaderVertexInputInfo>                      vertex;
	std::unique_ptr<ShaderPixelInputInfo>                       pixel;
	std::unique_ptr<ShaderComputeInputInfo>                     compute;
	uint32_t                                                    push_data_cursor = 0;
	std::optional<ShaderRecompiler::IR::ResourceSpecialization> specialization;
	TableVariant*                                               table = nullptr;
	bool                                                        guest_traversal = false;
	bool                                                        speculative     = false;
	bool                                                        lane_pairs      = false;
};

#if defined(ANYPS5_KYTY)
void PipelineCache::LockPrograms(std::source_location where) KYTY_NO_THREAD_SAFETY_ANALYSIS {
	ProgramLock::Acquire(m_program_lock.flag, where);
}

void PipelineCache::UnlockPrograms() KYTY_NO_THREAD_SAFETY_ANALYSIS {
	ProgramLock::Release(m_program_lock.flag);
}
#else
void PipelineCache::LockPrograms() KYTY_NO_THREAD_SAFETY_ANALYSIS {
	while (m_program_lock.flag.test_and_set(std::memory_order_acquire)) {
		while (m_program_lock.flag.test(std::memory_order_relaxed)) {
			Common::SpinPause();
		}
	}
}

void PipelineCache::UnlockPrograms() KYTY_NO_THREAD_SAFETY_ANALYSIS {
	m_program_lock.flag.clear(std::memory_order_release);
}
#endif

template <typename InputInfo>
void PipelineCache::QueueCompile(const ProgramKey& key, const ShaderParams& params,
                                 const InputInfo&                                    input_info,
                                 uint32_t                                            push_data_cursor,
                                 const ShaderRecompiler::IR::ResourceSpecialization* specialization,
                                 bool guest_traversal, bool speculative, bool lane_pairs) {
	if (m_in_flight.contains(key)) {
		return;
	}
	auto job              = std::make_unique<CompileJob>();
	job->key              = key;
	job->params           = params;
	job->push_data_cursor = push_data_cursor;
	job->guest_traversal  = guest_traversal;
	job->speculative      = speculative;
	job->lane_pairs       = lane_pairs;
	if (specialization != nullptr) {
		job->specialization = *specialization;
	}
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		job->vertex = std::make_unique<ShaderVertexInputInfo>(input_info);
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		job->pixel = std::make_unique<ShaderPixelInputInfo>(input_info);
	} else {
		job->compute = std::make_unique<ShaderComputeInputInfo>(input_info);
	}
	m_in_flight.emplace(key, job->admission_stop);
	{
		std::lock_guard lock(m_job_mutex);
		m_jobs.push_back(std::move(job));
	}
	m_job_available.notify_one();
}

bool PipelineCache::WaitForCompile(const ProgramKey& key) {
	const auto pending = m_in_flight.find(key);
	if (pending == m_in_flight.end()) return false;
	if (pending->second) {
		pending->second->request_stop();
#if defined(ANYPS5_KYTY)
		NoteSubmitAheadDone(key, nullptr);
#endif
		m_in_flight.erase(pending);
		return false;
	}
	const auto copy = key;
	for (;;) {
		UnlockPrograms();
		RunUrgentCommandsWhileWaiting();
		std::this_thread::yield();
		LockPrograms();
		const auto active = m_in_flight.find(copy);
		if (m_foreground_compile.Cancelled() || active == m_in_flight.end() || active->second) return true;
	}
}

template <typename InputInfo>
void PipelineCache::RunCompileJob(CompileJob& job, InputInfo& input_info) {
	std::optional<ShaderModule>                       module;
	std::optional<ShaderRecompiler::IR::ResourcePlan> plan;
	std::vector<uint32_t>                             spirv;
	std::vector<uint32_t>                             plain_spirv;
	auto options = StageCompileOptions(input_info, m_graphics.subgroup_size);
#if defined(ANYPS5_KYTY)
	const auto compile = [&] {
#else
	[&] {
#endif
		const auto user_data = std::span(job.params.user_data).first(job.params.user_data_count);
		auto switches        = RuntimeDescriptorSwitches(job.key.static_state);
		switches.lane_pairs  = job.lane_pairs;
		SetShaderCompileOptions(options, job.params.hash, user_data, job.params.back_code,
		                        RayTracing::NativeTraversals() && !job.guest_traversal, switches);
		auto source = ShaderRecompiler::PrepareShaderSource(job.params.code, options);
		if (!source.calls.empty() || source.unsupported_call_pc != UINT32_MAX) {
			return;
		}
		auto translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
		plan            = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		auto specialization = job.specialization;
		if (!specialization) {
			GuestReadLog                           reads;
			ShaderRecompiler::IR::ResourceSnapshot resources;
			specialization.emplace();
			ShaderRecompiler::IR::SrtRuntime runtime {
			    .user_data                  = user_data,
			    .shader_base                = job.params.Base(),
			    .userdata                   = &reads,
			    .read_specialization_memory = ReadAheadStrict,
			    .record_load                = RecordAheadLoad,
			    .record_loads               = RecordAheadLoads,
			};
			if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
				runtime.workgroup_counts      = input_info.workgroup_counts;
				runtime.indirect_args_address = input_info.indirect_args_address;
			}
			runtime.runtime_stride = RuntimeStride(options.stage, job.params.hash);
			runtime.runtime_compute_buffer_addresses = options.stage == ShaderType::Compute;
			if (!ShaderRecompiler::IR::MaterializeResources(*plan, runtime, resources,
			                                                *specialization)) {
				specialization.reset();
			}
		}
		if (specialization) {
			module = BuildModule(job.key, options, std::move(translated), *specialization, {},
			                     job.push_data_cursor, spirv, plain_spirv);
		}
#if defined(ANYPS5_KYTY)
	};
	const bool compiled = Common::Fallback::Run(
	    job.speculative ? "compile ahead dropped: the shader recompiler stopped"
	                    : "background shader compile dropped: the shader recompiler stopped",
	    "PipelineCache::RunCompileJob", job.params.hash, 0, job.speculative, compile);
	if (!compiled) {
		module.reset();
	}
#else
	}();
#endif
	const bool serve_runtime_samplers =
	    !module && ShaderRecompiler::IR::TakeRuntimeSamplerStop() && !options.runtime_sampler_descriptors;
	LockPrograms();
	if (serve_runtime_samplers) {
		m_program_cache.try_emplace(job.key, Program {.skip_dispatch          = true,
		                                              .serve_runtime_samplers = true,
		                                              .skip_cause             = Common::SkipLog::Cause::RecompilerStopped});
	}
#if defined(ANYPS5_KYTY)
	if (!compiled && job.speculative) {
		m_speculative_failed.fetch_add(1, std::memory_order_relaxed);
		if (!job.specialization) {
			m_speculative_failed_programs.insert(job.key);
		} else if (const auto entry = m_program_cache.find(job.key); entry != m_program_cache.end()) {
			entry->second.NoteSpeculativeFailure(*job.specialization, job.push_data_cursor);
		}
	}
	Program* finished = nullptr;
#endif
	const Program*      added_program = nullptr;
	const ShaderModule* added_module  = nullptr;
	if (module) {
		auto entry = m_program_cache.find(job.key);
		if (entry == m_program_cache.end()) {
			entry = m_program_cache.try_emplace(
			            job.key, Program {.resource_plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(*plan))})
			            .first;
		}
#if defined(ANYPS5_KYTY)
		finished = &entry->second;
#endif
		auto&       modules = entry->second.modules;
		const auto& layout  = module->info.bindings;
		const bool  known   = std::ranges::any_of(modules, [&](const ShaderModule& other) {
			return other.specialization == module->specialization &&
			       other.info.bindings.push_data_start_dword == layout.push_data_start_dword;
		});
		if (known) {
			DestroyModule(*module);
		} else {
			auto& added = modules.emplace_back(std::move(*module));
			added.plan  = entry->second.resource_plan.get();
			added.held_plan = entry->second.resource_plan;
			CountAddedModule(job.key, entry->second, added);
			added_program = &entry->second;
			added_module  = &added;
		}
	} else if (job.guest_traversal && plan) {
#if defined(ANYPS5_KYTY)
		finished = &m_program_cache.try_emplace(
		               job.key, Program {.resource_plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(*plan))})
		               .first->second;
#else
		m_program_cache.try_emplace(
		    job.key, Program {.resource_plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(*plan))});
#endif
	}
#if defined(ANYPS5_KYTY)
	NoteSubmitAheadDone(job.key, finished);
#endif
	m_in_flight.erase(job.key);
	UnlockPrograms();
	if (added_module != nullptr) {
		PersistAddedModule(job.key, *added_program, *added_module, spirv, plain_spirv, options,
		                   job.params.code, job.push_data_cursor);
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			CreateComputePipelineAhead(*added_module);
		}
	}
}

void PipelineCache::CompileWorker(const std::stop_token& stop) {
	struct ActiveGuard {
		PipelineCache& owner;
		~ActiveGuard() {
			{
				std::lock_guard guard_lock(owner.m_job_mutex);
				--owner.m_workers_active;
			}
			owner.m_workers_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_ShaderCompile");
	for (;;) {
		std::unique_ptr<CompileJob> job;
		{
			std::unique_lock lock(m_job_mutex);
			m_job_available.wait(lock, [&] { return m_stopping || !m_jobs.empty(); });
			if (m_stopping) {
				return;
			}
			job = std::move(m_jobs.front());
			m_jobs.pop_front();
		}
		const std::stop_callback stopping(stop, [&] { job->admission_stop.request_stop(); });
		const auto ticket = AdmitWorker(job->admission_stop.get_token(), job->params.code.size(), false);
		if (!ticket) {
			if (stop.stop_requested() || !job->admission_stop.stop_requested()) return;
			continue;
		}
		if (job->table == nullptr) {
			const ProgramLockGuard lock(m_program_lock);
			if (job->admission_stop.stop_requested()) continue;
			m_in_flight.at(job->key).reset();
		}
		if (job->table != nullptr) {
			if (job->vertex != nullptr) {
				RunTableJob(*job, *job->vertex);
			} else if (job->pixel != nullptr) {
				RunTableJob(*job, *job->pixel);
			} else {
				RunTableJob(*job, *job->compute);
			}
		} else if (job->vertex != nullptr) {
			RunCompileJob(*job, *job->vertex);
		} else if (job->pixel != nullptr) {
			RunCompileJob(*job, *job->pixel);
		} else {
			RunCompileJob(*job, *job->compute);
		}
	}
}

void PipelineCache::RequestStopWorkers() {
	{
		std::lock_guard lock(m_job_mutex);
		m_stopping = true;
		for (auto& thread: m_workers) {
			thread.request_stop();
		}
	}
	m_job_available.notify_all();
}

bool PipelineCache::WaitWorkersUntil(std::chrono::steady_clock::time_point deadline) {
	std::unique_lock lock(m_job_mutex);
	return m_workers_done.wait_until(lock, deadline, [this] { return m_workers_active == 0; });
}

void PipelineCache::StopWorkers() {
	RequestStopWorkers();
	m_workers.clear();
}

#if defined(ANYPS5_KYTY)
void PipelineCache::QueueChain(std::unique_ptr<ChainJob>&& job) {
	thread_local std::vector<uint32_t>                  words;
	thread_local std::unique_ptr<std::array<uint64_t, 4096>> seen;
	uint64_t hash = XXH3_64bits(&job->params, sizeof(job->params));
	BuildStageStaticKey(job->pixel_info, words);
	hash = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint32_t), hash ^ job->pixel_params.hash);
	for (uint32_t i = 0; i < job->vertex_count; i++) {
		BuildStageStaticKey(job->vertex_info[i], words);
		hash = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint32_t), hash ^ job->vertex_params[i].hash);
	}
	hash |= 1u;
	if (!seen) seen = std::make_unique<std::array<uint64_t, 4096>>();
	auto& entry = (*seen)[hash & (seen->size() - 1u)];
	if (entry == hash) {
		return;
	}
	entry = hash;
	{
		std::lock_guard lock(m_chain_mutex);
		if (m_chain_stopping || m_chain_jobs.size() >= 256) {
			m_chain_dropped.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		m_chain_jobs.push_back(std::move(job));
	}
	m_chain_queued.fetch_add(1, std::memory_order_relaxed);
	m_chain_available.notify_one();
}

void PipelineCache::RequestStopChains() {
	{
		std::lock_guard lock(m_chain_mutex);
		m_chain_stopping = true;
		m_chain_jobs.clear();
	}
	m_chain_available.notify_all();
}

bool PipelineCache::WaitChainsUntil(std::chrono::steady_clock::time_point deadline) {
	std::unique_lock lock(m_chain_mutex);
	return m_chain_done.wait_until(lock, deadline, [this] { return m_chain_active == 0; });
}

void PipelineCache::StopChains() {
	RequestStopChains();
	m_chain_threads.clear();
}

void PipelineCache::ChainWorker(uint32_t index) {
	struct ActiveGuard {
		PipelineCache& owner;
		~ActiveGuard() {
			{
				std::lock_guard lock(owner.m_chain_mutex);
				--owner.m_chain_active;
			}
			owner.m_chain_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_PipelineChain");
	PlaceBackgroundCompileThread(false);
	ShaderRecompiler::IR::UsePlanScratchSlot(ShaderRecompiler::IR::ResourcePlan::FirstChainScratchSlot + index);
	for (;;) {
		std::unique_ptr<ChainJob> job;
		{
			std::unique_lock lock(m_chain_mutex);
			m_chain_available.wait(lock, [&] { return m_chain_stopping || !m_chain_jobs.empty(); });
			if (m_chain_stopping) {
				return;
			}
			job = std::move(m_chain_jobs.front());
			m_chain_jobs.pop_front();
		}
		const auto started = std::chrono::steady_clock::now();
		RunChain(*job);
		m_chain_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                               std::chrono::steady_clock::now() - started)
		                                               .count()),
		                     std::memory_order_relaxed);
	}
}

template <typename InputInfo>
const ShaderModule* PipelineCache::ChainModule(const ShaderParams& params, InputInfo& input_info,
                                               uint32_t& push_data_cursor,
                                               ShaderRecompiler::IR::ResourceSnapshot& resources) {
	ProgramKey key;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		key.stage = input_info.logical_stage;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderPixelInputInfo>);
		key.stage = ShaderType::Pixel;
	}
	key.hash            = params.hash;
	key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, key.static_state);
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	bool                                         materialized = false;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		LockPrograms();
		while (m_in_flight.contains(key)) {
			UnlockPrograms();
			{
				std::lock_guard lock(m_chain_mutex);
				if (m_chain_stopping) {
					t_chain_refusal = ChainRefusal::Stopping;
					return nullptr;
				}
			}
			std::this_thread::sleep_for(std::chrono::microseconds(200));
			LockPrograms();
		}
		const auto entry   = m_program_cache.find(key);
		Program*   program = entry != m_program_cache.end() ? &entry->second : nullptr;
		if (program != nullptr &&
		    (program->skip_dispatch || program->call_source ||
		     std::ranges::any_of(program->modules,
		                         [](const ShaderModule& module) { return module.info.info.uses_image_heap; }))) {
			UnlockPrograms();
			t_chain_refusal = ChainRefusal::NotChainable;
			return nullptr;
		}
		if (program != nullptr && !materialized) {
			UnlockPrograms();
			GuestReadLog                     reads;
			ShaderRecompiler::IR::SrtRuntime runtime {
			    .user_data                  = std::span(params.user_data).first(params.user_data_count),
			    .shader_base                = params.Base(),
			    .userdata                   = &reads,
			    .read_specialization_memory = ReadAheadStrict,
			    .record_load                = RecordAheadLoad,
			    .record_loads               = RecordAheadLoads,
			};
			if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
				runtime.workgroup_counts      = input_info.workgroup_counts;
				runtime.indirect_args_address = input_info.indirect_args_address;
			}
			runtime.runtime_stride = RuntimeStride(key.stage, params.hash);
			runtime.runtime_compute_buffer_addresses = key.stage == ShaderType::Compute;
			if (!ShaderRecompiler::IR::MaterializeResources(*program->resource_plan, runtime, resources,
			                                                specialization)) {
				t_chain_refusal = ChainRefusal::NotReadableAhead;
				return nullptr;
			}
			materialized = true;
			LockPrograms();
		}
#if defined(ANYPS5_KYTY)
		if (program != nullptr && materialized && program->Failed(specialization, push_data_cursor)) {
			UnlockPrograms();
			t_chain_refusal = ChainRefusal::FailedVariant;
			return nullptr;
		}
#endif
		if (program != nullptr) {
			auto module = std::ranges::find_if(program->modules, [&](const ShaderModule& candidate) {
				const auto& layout = candidate.info.bindings;
				return layout.push_data_start_dword ==
				           ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, layout.ShaderDataDwords()) &&
				       candidate.specialization == specialization;
			});
#if defined(ANYPS5_KYTY)
			if (module == program->modules.end() && materialized &&
			    program->ShareModule(specialization, resources, push_data_cursor, false, {})) {
				module = program->modules.end() - 1;
			}
			if (module != program->modules.end() && module->info.info.uses_image_heap) {
				UnlockPrograms();
				t_chain_refusal = ChainRefusal::NotChainable;
				return nullptr;
			}
#endif
			if (module != program->modules.end()) {
				UnlockPrograms();
				module->info.bindings.AdvancePushData(push_data_cursor);
				return &*module;
			}
		}
		if (m_in_flight.contains(key)) {
			UnlockPrograms();
			continue;
		}
#if defined(ANYPS5_KYTY)
		if (program != nullptr && materialized) {
			program->PromoteEmptyBuffers(resources, specialization, push_data_cursor);
		}
		if (program != nullptr ? !TakesSpeculativeCompile(*program, key, specialization, push_data_cursor, false)
		                       : m_speculative_failed_programs.contains(key)) {
			UnlockPrograms();
			t_chain_refusal = ChainRefusal::CompileRefused;
			return nullptr;
		}
#endif
		m_in_flight.emplace(key, std::nullopt);
		UnlockPrograms();
		CompileJob job {.key = key, .params = params, .push_data_cursor = push_data_cursor};
#if defined(ANYPS5_KYTY)
		job.speculative = true;
#endif
		if (materialized) {
			job.specialization = specialization;
		}
		RunCompileJob(job, input_info);
		m_chain_compiled.fetch_add(1, std::memory_order_relaxed);
		if (!materialized) {
			LockPrograms();
			const bool added = m_program_cache.contains(key);
			UnlockPrograms();
			if (!added) {
				t_chain_refusal = ChainRefusal::NotCompiled;
				return nullptr;
			}
		}
	}
	t_chain_refusal = ChainRefusal::Attempts;
	return nullptr;
}

void PipelineCache::RunChain(ChainJob& job) {
	using ShaderRecompiler::IR::PushData;
	auto pixel_cursor = PushData::GraphicsStageCursor(ShaderType::Pixel);
	ShaderRecompiler::IR::ResourceSnapshot pixel_resources;
	ShaderRecompiler::IR::ResourceSnapshot vertex_resources;
	std::array<const ShaderModule*, 4>     stages {};
	const auto refused = [&] {
		m_chain_failed.fetch_add(1, std::memory_order_relaxed);
		m_chain_refused[static_cast<size_t>(t_chain_refusal)].fetch_add(1, std::memory_order_relaxed);
	};
	const auto* pixel = ChainModule(job.pixel_params, job.pixel_info, pixel_cursor, pixel_resources);
	if (pixel == nullptr) {
		refused();
		return;
	}
	for (uint32_t i = 0; i < job.vertex_count; i++) {
		auto cursor = PushData::GraphicsStageCursor(job.vertex_info[i].logical_stage);
		stages[i] = ChainModule(job.vertex_params[i], job.vertex_info[i], cursor, vertex_resources);
		if (stages[i] == nullptr) {
			refused();
			return;
		}
	}
	stages[3] = RecordsNoMipStats({.module = pixel, .resources = &pixel_resources}) ? pixel->plain.get() : pixel;
	GraphicsPipelineKey key {};
	key.static_params = job.params;
	for (uint32_t i = 0; i < stages.size(); i++) {
		key.stage_ids[i] = stages[i] != nullptr ? stages[i]->id : 0;
	}
	if (!SampledDescriptorBudgetFits(stages)) {
		t_chain_refusal = ChainRefusal::DescriptorBudget;
		refused();
		return;
	}
	m_libraries->PrepareNow(key, stages, false);
	m_chain_prepared.fetch_add(1, std::memory_order_relaxed);
}
#endif

void PipelineCache::QueueAsyncPipeline(const AsyncPipelineJob& job) {
	{
		std::lock_guard lock(m_async_mutex);
		if (job.compute) {
			m_async_jobs.push_front(job);
		} else {
			m_async_jobs.push_back(job);
		}
	}
	m_async_available.notify_one();
}

template <typename Matches>
bool PipelineCache::TakeQueuedAsyncPipeline(Matches&& matches, AsyncPipelineJob* taken) {
#if defined(ANYPS5_KYTY)
	for (auto* jobs: {&m_rehydrate_jobs, &m_async_jobs, &m_async_sibling_jobs}) {
#else
	for (auto* jobs: {&m_async_jobs, &m_async_sibling_jobs}) {
#endif
		const auto job = std::ranges::find_if(*jobs, matches);
		if (job != jobs->end()) {
			if (taken != nullptr) *taken = *job;
			jobs->erase(job);
			return true;
		}
	}
	return false;
}

void PipelineCache::QueueSiblingPipeline(const GraphicsPipelineKey&                key,
                                         const std::array<const ShaderModule*, 4>& stages,
                                         const ShaderModule*                       pixel) {
	if (m_async_threads.empty() || pixel == nullptr || pixel->plain == nullptr || stages[3] == nullptr) {
		return;
	}
	AsyncPipelineJob job {.key = key, .stages = stages};
	job.stages[3]        = stages[3] == pixel ? pixel->plain.get() : pixel;
	job.key.stage_ids[3] = job.stages[3]->id;
	if (m_graphics_pipelines.contains(job.key) || m_async_ready.contains(job.key) ||
	    m_async_failed_graphics.contains(job.key) ||
	    (m_manifest_warm && m_claimed_graphics.contains(job.key)) ||
	    !m_async_pending_graphics.insert(job.key).second) {
		return;
	}
	ClaimPipeline(job.key);
	m_async_sibling_jobs.push_back(job);
	m_async_available.notify_one();
}

void PipelineCache::EaseMemoryWhileWaiting(std::unique_lock<std::mutex>& lock) {
#if defined(ANYPS5_KYTY)
	auto* const render = m_render.load(std::memory_order_acquire);
	if (render == nullptr || !GuestGpu::IsGpuThread()) return;
	lock.unlock();
	render->GetBufferCache().PaceGuestMirror();
	lock.lock();
#else
	(void)lock;
#endif
}

bool PipelineCache::WaitGraphicsPipeline(std::unique_lock<std::mutex>& lock, const GraphicsPipelineKey& key,
                                         std::optional<std::chrono::steady_clock::time_point> until) {
	const auto finished = [&] { return m_foreground_compile.Cancelled() || m_async_stopping || !m_async_pending_graphics.contains(key); };
	if (!until) {
		while (!m_async_finished.wait_for(lock, WaitEasePeriod, finished)) EaseMemoryWhileWaiting(lock);
		return true;
	}
	for (;;) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= *until) return finished();
		if (m_async_finished.wait_until(lock, std::min(*until, now + WaitEasePeriod), finished)) return true;
		EaseMemoryWhileWaiting(lock);
	}
}

uint32_t PipelineCache::UseClock() {
	static const auto start = std::chrono::steady_clock::now();
	return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count()) + 1u;
}

void PipelineCache::LogPipelineUse() {
	const auto now = std::chrono::steady_clock::now();
	if (now - m_use_logged < std::chrono::seconds(60)) return;
	m_use_logged = now;
	const auto clock = UseClock();
	struct Counts {
		uint64_t live = 0, never = 0, s10 = 0, s60 = 0, s300 = 0;
	};
	const auto count = [clock](const auto& map) {
		Counts counts;
		for (const auto& [key, pipeline]: map) {
			if (!pipeline.pipeline) continue;
			counts.live++;
			if (pipeline.last_use == 0) {
				counts.never++;
				continue;
			}
			const auto age = clock - std::min(clock, pipeline.last_use);
			if (age <= 10) counts.s10++;
			if (age <= 60) counts.s60++;
			if (age <= 300) counts.s300++;
		}
		return counts;
	};
	const auto graphics = count(m_graphics_pipelines);
	const auto compute  = count(m_compute_pipelines);
	PipelineCacheLog("[kyty-pipeline-use] graphics live {} used in the last 10 s {} 60 s {} 300 s {} never bound {}; compute live {} "
	                 "used in the last 10 s {} 60 s {} 300 s {} never bound {}",
	                 graphics.live, graphics.s10, graphics.s60, graphics.s300, graphics.never, compute.live, compute.s10, compute.s60,
	                 compute.s300, compute.never);
}

#if defined(ANYPS5_KYTY)
void PipelineCache::TrimIdlePipelinesUnderPressure(uint64_t frame_number) {
	auto* const render = m_render.load(std::memory_order_acquire);
	if (render == nullptr || !m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr uint64_t SoftPipelineBytes = 300ull << 20u;
	constexpr uint64_t HardPipelineBytes = 350ull << 20u;
	const uint64_t     driver_pipeline   = m_graphics.DriverPipelineBytes();
	const bool         pipeline_soft     = driver_pipeline >= SoftPipelineBytes;
	const bool         pipeline_hard     = driver_pipeline >= HardPipelineBytes;
	const auto         now               = std::chrono::steady_clock::now();
	const auto         trim_period =
	    pipeline_hard ? std::chrono::seconds(1) : (pipeline_soft ? std::chrono::seconds(2) : std::chrono::seconds(8));
	if (m_last_pipeline_trim != std::chrono::steady_clock::time_point{} && now - m_last_pipeline_trim < trim_period) {
		return;
	}
	if (m_last_pipeline_trim != std::chrono::steady_clock::time_point{} &&
	    frame_number > m_last_pipeline_trim_frame) {
		const auto elapsed_ms = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::milliseconds>(now - m_last_pipeline_trim).count());
		const uint64_t sample_ms =
		    std::min<uint64_t>(elapsed_ms / (frame_number - m_last_pipeline_trim_frame), 5000u);
		m_avg_frame_ms = m_avg_frame_ms == 0 ? sample_ms : ((m_avg_frame_ms * 3u + sample_ms) / 4u);
	}
	m_last_pipeline_trim       = now;
	m_last_pipeline_trim_frame = frame_number;
	const auto local           = m_graphics.GetLocalMemoryUsage();
	const bool crowded =
	    pipeline_soft || m_graphics.LocalMemoryCrowded() || (local.target != 0 && local.usage >= local.target);
	if (!crowded) {
		return;
	}
	if (pipeline_soft) {
		(void)ReleaseCachedReadyPipelines();
		if (m_libraries != nullptr) {
			(void)m_libraries->ReleaseUnused(
			    pipeline_hard ? std::chrono::steady_clock::duration::zero() : std::chrono::seconds(5), false);
		}
	}
	if (m_libraries != nullptr &&
	    (m_libraries->OptimizedReady() != m_optimized_seen ||
	     (!m_optimized_deferred.empty() &&
	      m_graphics_pipelines.size() + m_native_graphics_pipelines.size() != m_optimized_scanned))) {
		ApplyOptimizedPipelines();
	}
	if (m_graphics.precache_rebuild_vulkan) {
		return;
	}
	const bool binaries_usable = PipelineBinariesUsable(m_graphics);
	const bool cache_lookup    = m_driver_cache != nullptr && m_graphics.pipeline_cache_lookup_enabled;
	const auto is_restorable   = [&](const Pipeline& pipeline) {
		return pipeline.cache_restorable || (pipeline.stored && (binaries_usable || cache_lookup));
	};
	constexpr uint64_t CriticalPipelineBytes = 400ull << 20u;
	const bool         pipeline_critical     = driver_pipeline >= CriticalPipelineBytes;
	const bool         severe                = pipeline_soft ||
	                                           (local.budget != 0 &&
	                                            (local.usage * 100u >= local.budget * 95u ||
	                                             (local.target != 0 && local.usage >= local.target + (local.target / 16u))));
	const uint32_t base_idle_s     = pipeline_critical ? 3u : (pipeline_hard ? 6u : (pipeline_soft ? 12u : (severe ? 20u : 45u)));
	const uint32_t max_idle_s      = pipeline_critical ? 6u : (pipeline_hard ? 15u : (pipeline_soft ? 30u : (severe ? 90u : 150u)));
	const uint32_t min_idle_frames = pipeline_critical ? 3u : (pipeline_hard ? 8u : (pipeline_soft ? 15u : (severe ? 30u : 60u)));
	const uint32_t frame_idle_s    = static_cast<uint32_t>((m_avg_frame_ms * min_idle_frames + 999u) / 1000u);
	const uint32_t min_idle        = std::clamp(std::max(base_idle_s, frame_idle_s), base_idle_s, max_idle_s);
	const size_t   max_evict       = pipeline_hard ? 256u : (pipeline_soft ? 192u : 128u);
	const uint32_t   clock           = UseClock();
	const auto       has_deferred_optimized = [this](const GraphicsPipelineKey& key, bool native) {
		return std::ranges::any_of(m_optimized_deferred, [&](const OptimizedGraphicsPipeline& optimized) {
			return optimized.native == native && optimized.key == key;
		});
	};
	enum class CandidateKind : uint8_t { Graphics, Compute };
	struct Candidate {
		uint32_t            last_use = 0;
		CandidateKind       kind     = CandidateKind::Compute;
		GraphicsPipelineKey graphics_key {};
		uint64_t            compute_id = 0;
	};
	std::vector<Candidate> candidates;
	const auto consider = [&](Pipeline& pipeline, uint32_t& effective_last) {
		if (!pipeline.pipeline) {
			return false;
		}
		if (pipeline.last_use == 0) {
			if (pipeline.created_at == 0) {
				pipeline.created_at = clock;
				return false;
			}
			effective_last = pipeline.created_at;
		} else {
			effective_last = pipeline.last_use;
		}
		const uint32_t age = clock > effective_last ? clock - effective_last : 0u;
		return age >= min_idle;
	};
	for (auto& [key, pipeline]: m_graphics_pipelines) {
		uint32_t effective_last = 0;
		if (!consider(pipeline, effective_last)) continue;
		if (!is_restorable(pipeline)) continue;
		if ((m_libraries != nullptr && m_libraries->HasPendingOptimized(key)) || has_deferred_optimized(key, false)) {
			continue;
		}
		candidates.push_back({.last_use = effective_last, .kind = CandidateKind::Graphics, .graphics_key = key});
	}
	const auto find_compute_module = [this](uint64_t id) -> const ShaderModule* {
		LockPrograms();
		const ShaderModule* found = nullptr;
		for (const auto& [prog_key, program]: m_program_cache) {
			if (prog_key.stage != ShaderType::Compute) continue;
			for (const auto& mod: program.modules) {
				if (mod.id == id) {
					found = &mod;
					break;
				}
			}
			if (found != nullptr) break;
		}
		UnlockPrograms();
		return found;
	};
	for (auto& [id, pipeline]: m_compute_pipelines) {
		uint32_t effective_last = 0;
		if (!consider(pipeline, effective_last)) continue;
		bool restorable = is_restorable(pipeline);
		if (!restorable && binaries_usable) {
			if (const auto* module = find_compute_module(id);
			    module != nullptr && ComputePipelineOnDisk(m_graphics, *module)) {
				pipeline.cache_restorable = true;
				restorable                = true;
			}
		}
		if (!restorable) continue;
		candidates.push_back({.last_use = effective_last, .kind = CandidateKind::Compute, .compute_id = id});
	}
	if (candidates.empty()) {
		return;
	}
	constexpr size_t MinBatchEvict = 8u;
	if (!pipeline_hard && candidates.size() < MinBatchEvict &&
	    m_last_pipeline_evict != std::chrono::steady_clock::time_point{} &&
	    now - m_last_pipeline_evict < std::chrono::seconds(30)) {
		return;
	}
	const size_t evict_count = std::min(candidates.size(), max_evict);
	std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(evict_count), candidates.end(),
	                  [](const Candidate& a, const Candidate& b) { return a.last_use < b.last_use; });
	candidates.resize(evict_count);
	std::vector<Pipeline>            retired_pipelines;
	std::vector<vk::Pipeline>        retired_handles;
	std::vector<GraphicsPipelineKey> released_graphics;
	std::vector<uint64_t>            released_compute;
	retired_pipelines.reserve(evict_count);
	retired_handles.reserve(evict_count);
	size_t evicted_graphics = 0;
	size_t evicted_compute  = 0;
	for (const auto& candidate: candidates) {
		if (candidate.kind == CandidateKind::Graphics) {
			if (const auto found = m_graphics_pipelines.find(candidate.graphics_key); found != m_graphics_pipelines.end()) {
				retired_handles.push_back(found->second.pipeline);
				retired_pipelines.push_back(found->second);
				released_graphics.push_back(candidate.graphics_key);
				m_graphics_pipelines.erase(found);
				evicted_graphics++;
			}
		} else {
			if (const auto found = m_compute_pipelines.find(candidate.compute_id); found != m_compute_pipelines.end()) {
				retired_handles.push_back(found->second.pipeline);
				retired_pipelines.push_back(found->second);
				released_compute.push_back(candidate.compute_id);
				m_compute_pipelines.erase(found);
				evicted_compute++;
			}
		}
	}
	if (retired_pipelines.empty()) {
		return;
	}
	if (evicted_graphics != 0) {
		m_last_graphics_key      = {};
		m_last_graphics_pipeline = nullptr;
	}
	{
		std::lock_guard lock(m_async_mutex);
		for (const auto& key: released_graphics) {
			m_released_graphics.insert(key);
		}
		for (const auto id: released_compute) {
			m_installed_compute_ready.erase(id);
			m_async_asked_compute.erase(id);
			m_released_compute.insert(id);
		}
	}
	render->GetRenderExecutor().InvalidatePipelines(retired_handles, evicted_graphics != 0);
	auto& descriptor_heap = render->GetDescriptorHeap();
	for (const auto& pipeline: retired_pipelines) {
		descriptor_heap.ForgetLayout(pipeline.descriptor_set_layout);
		descriptor_heap.ForgetLayout(pipeline.fragment_set_layout);
	}
	render->GetCommandScheduler().DeferHostOperation(
	    [device = m_graphics.device, retired = std::move(retired_pipelines)]() mutable {
		    for (auto& pipeline: retired) {
			    MemoryTelemetry::Destroy(device, pipeline.pipeline);
			    device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			    DescriptorHeap::UnregisterLayout(pipeline.descriptor_set_layout);
			    device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
			    DescriptorHeap::UnregisterLayout(pipeline.fragment_set_layout);
			    device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
		    }
	    });
	m_last_pipeline_evict = now;
	const size_t evicted_total = evicted_graphics + evicted_compute;
	MemoryTelemetry::released_pressure.fetch_add(evicted_total, std::memory_order_relaxed);
	PipelineCacheLog(
	    "[kyty-pipeline-lru] evicted {} idle pipelines (graphics={} compute={}, min_idle_s={}, avg_frame_ms={}, live={})",
	    evicted_total, evicted_graphics, evicted_compute, min_idle, m_avg_frame_ms, LivePipelines());
}
#endif

void PipelineCache::RequestStopAsyncPipelines() {
	{
		std::lock_guard lock(m_async_mutex);
		m_async_stopping = true;
		m_async_jobs.clear();
		m_async_sibling_jobs.clear();
#if defined(ANYPS5_KYTY)
		m_rehydrate_jobs.clear();
		for (auto& thread: m_rehydrate_threads) {
			thread.request_stop();
		}
#endif
		for (auto& thread: m_async_threads) {
			thread.request_stop();
		}
	}
	m_async_available.notify_all();
#if defined(ANYPS5_KYTY)
	m_rehydrate_available.notify_all();
#endif
	m_async_finished.notify_all();
}

bool PipelineCache::WaitAsyncPipelinesUntil(std::chrono::steady_clock::time_point deadline) {
	std::unique_lock lock(m_async_mutex);
	return m_async_done.wait_until(lock, deadline, [this] { return m_async_active == 0; });
}

void PipelineCache::StopAsyncPipelines() {
	RequestStopAsyncPipelines();
	m_async_threads.clear();
#if defined(ANYPS5_KYTY)
	m_rehydrate_threads.clear();
#endif
}

#if defined(ANYPS5_KYTY)
void PipelineCache::RehydrateWorker(const std::stop_token& stop) {
	struct ActiveGuard {
		PipelineCache& owner;
		~ActiveGuard() {
			{
				std::lock_guard lock(owner.m_async_mutex);
				--owner.m_async_active;
			}
			owner.m_async_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_PipelineRehydrate");
	for (;;) {
		AsyncPipelineJob job;
		{
			std::unique_lock lock(m_async_mutex);
			m_rehydrate_available.wait(lock, [&] {
				return m_async_stopping || stop.stop_requested() || !m_rehydrate_jobs.empty();
			});
			if (m_async_stopping || stop.stop_requested()) {
				return;
			}
			job = m_rehydrate_jobs.front();
			m_rehydrate_jobs.pop_front();
		}
		constexpr uint64_t RehydrateWorkerStopBytes = 310ull << 20u;
		if (m_graphics.DriverPipelineBytes() >= RehydrateWorkerStopBytes) {
			{
				std::lock_guard lock(m_async_mutex);
				if (job.compute) {
					m_rehydrating_compute.erase(job.module->id);
					m_released_compute.insert(job.module->id);
					m_released_compute_modules[job.module->id] = job.module;
					m_claimed_compute.erase(job.module->id);
					m_async_pending_compute.erase(job.module->id);
				} else {
					m_async_released_graphics.erase(job.key);
					m_released_graphics.insert(job.key);
					m_claimed_graphics.erase(job.key);
					m_async_pending_graphics.erase(job.key);
				}
			}
			m_async_finished.notify_all();
			continue;
		}
		Pipeline pipeline;
		bool     cache_hit = false;
		if (job.compute) {
			cache_hit = FindComputePipeline(m_graphics, pipeline, *job.module, m_driver_cache);
			NoteReleasedReuse(cache_hit, "compute", job.module->id);
			const bool ready = cache_hit && pipeline.pipeline != nullptr && pipeline.pipeline_layout != nullptr;
			if (ready) {
				pipeline.stored           = true;
				pipeline.cache_restorable = true;
			}
			{
				std::lock_guard lock(m_async_mutex);
				m_rehydrating_compute.erase(job.module->id);
				if (ready) {
					m_async_ready_compute.try_emplace(job.module->id, pipeline);
					m_cached_ready_compute.insert(job.module->id);
				} else {
					m_claimed_compute.erase(job.module->id);
				}
				m_async_pending_compute.erase(job.module->id);
			}
		} else {
			cache_hit = CreateGraphicsPipelineNow(pipeline, job.key, job.stages, GraphicsProbe::CachedLibraries);
			NoteReleasedReuse(cache_hit, "graphics", GraphicsPipelineKeyHash {}(job.key));
			const bool ready = cache_hit && pipeline.pipeline != nullptr && pipeline.pipeline_layout != nullptr;
			if (ready) {
				pipeline.stored           = true;
				pipeline.cache_restorable = true;
			}
			{
				std::lock_guard lock(m_async_mutex);
				m_async_released_graphics.erase(job.key);
				if (ready) {
					m_async_ready.try_emplace(job.key, pipeline);
					m_cached_ready_graphics.insert(job.key);
				} else {
					m_claimed_graphics.erase(job.key);
				}
				m_async_pending_graphics.erase(job.key);
			}
		}
		m_async_finished.notify_all();
	}
}
#endif

void PipelineCache::AsyncPipelineWorker(const std::stop_token& stop) {
	struct ActiveGuard {
		PipelineCache& owner;
		~ActiveGuard() {
			{
				std::lock_guard lock(owner.m_async_mutex);
				--owner.m_async_active;
			}
			owner.m_async_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_PipelineAsync");
	for (;;) {
		AsyncPipelineJob job;
		{
			std::unique_lock lock(m_async_mutex);
			m_async_available.wait(lock, [&] {
				return m_async_stopping || !m_async_jobs.empty() || !m_async_sibling_jobs.empty();
			});
			if (m_async_stopping) {
				return;
			}
			auto& jobs = !m_async_jobs.empty() ? m_async_jobs : m_async_sibling_jobs;
			job        = jobs.front();
			jobs.pop_front();
		}
		size_t words = job.compute ? job.module->spirv_words : 0;
		for (const auto* stage: job.stages) {
			if (stage != nullptr) words += stage->spirv_words;
		}
		Pipeline   pipeline;
		pipeline.native_bindings = job.native;
		const auto started = std::chrono::steady_clock::now();
		bool cache_hit = false;
		bool reused    = false;
#if defined(ANYPS5_KYTY)
		if (job.compute) {
			cache_hit = (job.module->linked_prepared || PipelineBinariesUsable(m_graphics)) &&
			            FindComputePipeline(m_graphics, pipeline, *job.module, m_driver_cache);
			reused    = cache_hit;
			if (cache_hit) pipeline.cache_restorable = true;
		} else {
			const auto probe = job.awaited ? GraphicsProbe::CachedLibraries : GraphicsProbe::Whole;
			cache_hit = CreateGraphicsPipelineNow(pipeline, job.key, job.stages, probe);
			if (!cache_hit) pipeline.native_bindings = job.native;
		}
#endif
		if (!cache_hit) {
			const auto ticket = AdmitWorker(stop, words, true, job.awaited);
			if (!ticket) return;
			if (job.compute) {
				NoteDriverCacheWritten(false);
				NotePipelineBinarySaved(false);
#if defined(ANYPS5_KYTY)
				CreatePipelineInternal(m_graphics, pipeline, *job.module, m_driver_cache,
				                       ComputePipelineCacheMode::KnownMiss);
#else
				CreatePipelineInternal(m_graphics, pipeline, *job.module, m_driver_cache);
#endif
				const bool driver_cache_written = ConsumeDriverCacheWritten();
				const bool binary_saved         = ConsumePipelineBinarySaved();
				if (driver_cache_written) NoteDriverCacheWritten(true);
				pipeline.cache_restorable = binary_saved ||
				                            (driver_cache_written && m_driver_cache != nullptr &&
				                             m_graphics.pipeline_cache_lookup_enabled);
			} else {
#if defined(ANYPS5_KYTY)
				if (!CreateGraphicsPipelineFast(pipeline, job.key, job.stages)) {
					NoteDriverCacheWritten(false);
					NotePipelineBinarySaved(false);
					const auto whole = std::chrono::steady_clock::now();
					bool restored = false;
					CreatePipelineInternal(m_graphics, pipeline, job.key, job.stages, m_driver_cache, &restored);
					if (!restored) NoteWholeGraphicsCompile(job.stages, whole);
					const bool driver_cache_written = ConsumeDriverCacheWritten();
					const bool binary_saved         = ConsumePipelineBinarySaved();
					if (driver_cache_written) NoteDriverCacheWritten(true);
					pipeline.cache_restorable = restored || binary_saved ||
					                            (driver_cache_written && m_driver_cache != nullptr &&
					                             m_graphics.pipeline_cache_lookup_enabled);
				}
#else
				NoteDriverCacheWritten(false);
				NotePipelineBinarySaved(false);
				CreatePipelineInternal(m_graphics, pipeline, job.key, job.stages, m_driver_cache);
				const bool driver_cache_written = ConsumeDriverCacheWritten();
				const bool binary_saved         = ConsumePipelineBinarySaved();
				if (driver_cache_written) NoteDriverCacheWritten(true);
				pipeline.cache_restorable = binary_saved ||
				                            (driver_cache_written && m_driver_cache != nullptr &&
				                             m_graphics.pipeline_cache_lookup_enabled);
#endif
			}
		}
		const bool created = pipeline.pipeline != nullptr && pipeline.pipeline_layout != nullptr;
		if (created && !reused) {
			NoteCreatedPipeline(started);
		}
		if (created && job.native) StoreNativePipeline(job.key, job.stages);
		{
			std::lock_guard lock(m_async_mutex);
			if (job.native) {
				auto& native = m_async_native.at(job.key);
				if (created) {
					native.pipeline = pipeline;
				}
				native.done->store(true, std::memory_order_release);
			} else if (job.compute) {
				if (created) {
					m_async_ready_compute.try_emplace(job.module->id, pipeline);
				}
				m_async_pending_compute.erase(job.module->id);
			} else {
				if (created) {
					m_async_ready.try_emplace(job.key, pipeline);
				} else {
					m_async_failed_graphics.insert(job.key);
				}
				m_async_pending_graphics.erase(job.key);
			}
		}
		m_async_finished.notify_all();
	}
}

SampledDescriptorLimits ReadSampledDescriptorLimits(const GraphicContext& graphics) {
	const auto& heap_limits = graphics.GetVulkan12Properties();
	return {.plain                = graphics.GetPhysicalDeviceProperties().limits,
	        .heap_images          = graphics.image_heap_capacity != 0u ? graphics.image_heap_capacity
	                                                                   : ImageHeap::LayoutCapacity(graphics),
	        .heap_set_images      = heap_limits.maxDescriptorSetUpdateAfterBindSampledImages,
	        .heap_stage_images    = heap_limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	        .heap_stage_resources = heap_limits.maxPerStageUpdateAfterBindResources,
	        .runtime_table_images = graphics.runtime_table_limit};
}

bool PipelineCache::SampledDescriptorBudgetFits(std::span<const ShaderModule* const> stages) const {
	const auto overrun = SampledDescriptorsOverrun(stages, m_descriptor_limits);
	if (!overrun) return true;
	Common::HackNotice::Report(overrun->samplers ? "pipeline exceeds sampler descriptor budget"
	                                             : "pipeline exceeds image or stage resource budget",
	                           "PipelineCache", overrun->shader_hash, overrun->total);
	return false;
}

void PipelineCache::ClaimPipeline(const GraphicsPipelineKey& key) {
	if (m_manifest_warm) {
		m_claimed_graphics.insert(key);
	}
}

void PipelineCache::ClaimComputePipeline(uint64_t module_id) {
	if (m_manifest_warm) {
		m_claimed_compute.insert(module_id);
	}
}

#if defined(ANYPS5_KYTY)
void PipelineCache::RequestComputePipelineAhead(const ShaderModule& module) {
	if (m_async_threads.empty()) {
		return;
	}
	std::atomic_ref<bool> requested(module.pipeline_requested);
	if (requested.load(std::memory_order_relaxed) || requested.exchange(true, std::memory_order_relaxed)) {
		return;
	}
	CreateComputePipelineAhead(module);
}
#endif

void PipelineCache::CreateComputePipelineAhead(const ShaderModule& module) {
#if defined(ANYPS5_KYTY)
	std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
#endif
	if (m_async_threads.empty()) {
		return;
	}
#if defined(ANYPS5_KYTY)
	bool queued_rehydrate = false;
#endif
	{
		std::lock_guard lock(m_async_mutex);
#if defined(ANYPS5_KYTY)
		constexpr uint64_t AheadRehydrateBytes = 280ull << 20u;
		const bool released = m_released_compute.contains(module.id);
		if (released && (m_rehydrate_jobs.size() >= MaxQueuedRehydrates ||
		                 m_graphics.DriverPipelineBytes() >= AheadRehydrateBytes)) {
			return;
		}
		if (m_async_ready_compute.contains(module.id) ||
		    m_installed_compute_ready.contains(module.id) ||
		    (!released && m_manifest_warm && m_claimed_compute.contains(module.id)) ||
		    !m_async_pending_compute.insert(module.id).second) {
			return;
		}
		if (released) {
			m_released_compute.erase(module.id);
			m_released_compute_modules.erase(module.id);
			ClaimComputePipeline(module.id);
			if (!m_rehydrate_threads.empty()) {
				m_rehydrating_compute.insert(module.id);
				m_rehydrate_jobs.push_front({.compute = true, .released = true, .module = &module});
				queued_rehydrate = true;
			} else {
				m_async_jobs.push_front({.compute = true, .released = true, .module = &module});
			}
		} else {
			ClaimComputePipeline(module.id);
			m_async_jobs.push_front({.compute = true, .released = false, .module = &module});
		}
#else
		if (m_async_ready_compute.contains(module.id) ||
		    (m_manifest_warm && m_claimed_compute.contains(module.id)) ||
		    !m_async_pending_compute.insert(module.id).second) {
			return;
		}
		ClaimComputePipeline(module.id);
		m_async_jobs.push_front({.compute = true, .module = &module});
#endif
	}
#if defined(ANYPS5_KYTY)
	if (queued_rehydrate) {
		m_rehydrate_available.notify_one();
	} else {
		m_async_available.notify_one();
	}
	LogComputeDispatchOrigin(module, "ahead");
#else
	m_async_available.notify_one();
#endif
}

#if defined(ANYPS5_KYTY)
void PipelineCache::RehydrateReleasedComputeAhead(std::span<const ShaderModule* const> modules) {
	constexpr uint64_t AheadRehydrateBytes = 280ull << 20u;
	if (m_rehydrate_threads.empty() || modules.empty() ||
	    m_graphics.DriverPipelineBytes() >= AheadRehydrateBytes) {
		return;
	}
	size_t queued = 0;
	{
		std::lock_guard lock(m_async_mutex);
		if (m_released_compute.empty()) {
			return;
		}
		for (const ShaderModule* mod: modules) {
			if (m_rehydrate_jobs.size() >= MaxQueuedRehydrates) break;
			if (mod == nullptr) continue;
			if (!m_released_compute.contains(mod->id) ||
			    m_async_ready_compute.contains(mod->id) ||
			    m_installed_compute_ready.contains(mod->id) ||
			    !m_async_pending_compute.insert(mod->id).second) {
				continue;
			}
			m_released_compute.erase(mod->id);
			m_released_compute_modules.erase(mod->id);
			m_rehydrating_compute.insert(mod->id);
			ClaimComputePipeline(mod->id);
			m_rehydrate_jobs.push_back({.compute = true, .released = true, .module = mod});
			queued++;
		}
	}
	if (queued > 0) {
		m_rehydrate_available.notify_all();
	}
}

void PipelineCache::RehydrateReleasedGraphicsAhead(uint64_t stage_module_id) {
	constexpr uint64_t AheadRehydrateBytes = 280ull << 20u;
	if (m_rehydrate_threads.empty() || stage_module_id == 0u ||
	    m_graphics.DriverPipelineBytes() >= AheadRehydrateBytes) {
		return;
	}
	size_t queued = 0;
	{
		std::lock_guard lock(m_async_mutex);
		queued = QueueReleasedGraphicsRehydrates(stage_module_id, MaxQueuedRehydrates);
	}
	if (queued > 0) {
		m_rehydrate_available.notify_all();
	}
}

size_t PipelineCache::QueueReleasedGraphicsRehydrates(uint64_t stage_module_id, size_t limit) {
	const auto found = m_released_graphics_by_stage.find(stage_module_id);
	if (found == m_released_graphics_by_stage.end()) return 0;
	size_t queued = 0;
	auto& entries = found->second;
	std::erase_if(entries, [&](const ReleasedGraphicsEntry& entry) {
		if (!m_released_graphics.contains(entry.key) || m_async_ready.contains(entry.key)) return true;
		if (queued >= limit || m_rehydrate_jobs.size() >= MaxQueuedRehydrates ||
		    !m_async_pending_graphics.insert(entry.key).second) return false;
		m_released_graphics.erase(entry.key);
		ClaimPipeline(entry.key);
		m_async_released_graphics.insert(entry.key);
		m_rehydrate_jobs.push_back({.compute = false, .released = true, .key = entry.key, .stages = entry.stages});
		++queued;
		return true;
	});
	if (entries.empty()) m_released_graphics_by_stage.erase(found);
	return queued;
}

void PipelineCache::PreRehydrateWarmPipelines(bool has_headroom) {
	constexpr uint64_t AheadRehydrateBytes = 280ull << 20u;
	auto* const render = m_render.load(std::memory_order_acquire);
	if (!has_headroom || m_rehydrate_threads.empty() || render == nullptr || render->FlipNumber() < 60u ||
	    m_graphics.DriverPipelineBytes() >= AheadRehydrateBytes) {
		return;
	}
	size_t queued = 0;
	{
		constexpr size_t MaxPreRehydrate = 12000u;
		std::lock_guard lock(m_async_mutex);
		if (m_async_stopping || m_pre_rehydrated >= MaxPreRehydrate ||
		    m_rehydrate_jobs.size() >= MaxQueuedRehydrates ||
		    (m_released_compute_modules.empty() && m_released_graphics_by_stage.empty())) {
			return;
		}
		std::vector<std::pair<uint32_t, const ShaderModule*>> ranked_compute;
		if (!m_released_compute_modules.empty()) {
			ranked_compute.reserve(m_released_compute_modules.size());
			for (const auto& [id, mod]: m_released_compute_modules) {
				if (mod != nullptr) {
					ranked_compute.emplace_back(UseRank(mod->info.shader_hash), mod);
				}
			}
			const size_t limit = std::min(MaxQueuedRehydrates - m_rehydrate_jobs.size(), ranked_compute.size());
			std::partial_sort(ranked_compute.begin(), ranked_compute.begin() + static_cast<ptrdiff_t>(limit),
			                  ranked_compute.end(),
			                  [](const auto& a, const auto& b) { return a.first < b.first; });
			for (size_t i = 0; i < limit && m_pre_rehydrated < MaxPreRehydrate; i++) {
				const ShaderModule* mod = ranked_compute[i].second;
				m_released_compute_modules.erase(mod->id);
				if (m_released_compute.erase(mod->id) == 0 ||
				    m_async_ready_compute.contains(mod->id) ||
				    m_installed_compute_ready.contains(mod->id) ||
				    !m_async_pending_compute.insert(mod->id).second) {
					continue;
				}
				m_rehydrating_compute.insert(mod->id);
				ClaimComputePipeline(mod->id);
				m_rehydrate_jobs.push_back({.compute = true, .released = true, .module = mod});
				queued++;
				m_pre_rehydrated++;
			}
		}
		std::vector<std::pair<uint32_t, uint64_t>> ranked_anchors;
		if (!m_released_graphics_by_stage.empty() && m_rehydrate_jobs.size() < MaxQueuedRehydrates &&
		    m_pre_rehydrated < MaxPreRehydrate) {
			ranked_anchors.reserve(m_released_graphics_by_stage.size());
			for (const auto& [anchor, entries]: m_released_graphics_by_stage) {
				if (entries.empty()) {
					continue;
				}
				const auto& stages = entries.front().stages;
				const ShaderModule* anchor_mod = stages[3] != nullptr ? stages[3] : stages[0];
				const uint32_t rank = anchor_mod != nullptr ? UseRank(anchor_mod->info.shader_hash) : NoRank;
				ranked_anchors.emplace_back(rank, anchor);
			}
			std::sort(ranked_anchors.begin(), ranked_anchors.end(),
			          [](const auto& a, const auto& b) { return a.first < b.first; });
			for (const auto& [rank, anchor]: ranked_anchors) {
				if (m_rehydrate_jobs.size() >= MaxQueuedRehydrates || m_pre_rehydrated >= MaxPreRehydrate) break;
				const auto count = QueueReleasedGraphicsRehydrates(anchor, MaxPreRehydrate - m_pre_rehydrated);
				queued += count;
				m_pre_rehydrated += count;
			}
		}
	}
	if (queued > 0) {
		m_rehydrate_available.notify_all();
	}
}
#endif

std::pair<const ShaderRecompiler::IR::ResourcePlan*, const ShaderRecompiler::IR::ResourceSpecialization*>
PipelineCache::ProgramPlanOf(const ShaderModule& module) const {
	if (module.plan == nullptr) {
		return {nullptr, nullptr};
	}
	return {module.plan, &module.specialization};
}

bool PipelineCache::SpecializeDirectResources(const ShaderRecompiler::IR::ResourcePlan&     plan,
                                              ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
                                              ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	const ProgramLockGuard lock(m_program_lock);
	return ShaderRecompiler::IR::SpecializeDirectResources(plan, snapshot, specialization);
}

template <typename InputInfo>
PipelineCache::TableProgram PipelineCache::GetTableProgram(
    const ShaderParams& params, const InputInfo& input_info,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization, uint32_t push_data_cursor) {
	ProgramKey key;
	SetTableShaderProgramKey(key, params, input_info);
	const ProgramLockGuard lock(m_program_lock);
	auto&                  variants = m_table_programs[key];
	for (auto& variant: variants) {
		if (variant.push_data_cursor != push_data_cursor || !(variant.specialization == specialization)) {
			continue;
		}
		if (!variant.done) {
			return {.status = TableStatus::Pending, .waiting = variant.waiting};
		}
		if (!variant.module) {
			return {.status = TableStatus::Refused, .refusal = &variant.refusal};
		}
		return {.module = &*variant.module, .status = TableStatus::Ready};
	}
	auto& variant            = variants.emplace_back();
	variant.specialization   = specialization;
	variant.push_data_cursor = push_data_cursor;
	auto job                 = std::make_unique<CompileJob>();
	job->key                 = key;
	job->params              = params;
	job->push_data_cursor    = push_data_cursor;
	job->specialization      = specialization;
	job->table               = &variant;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		job->vertex = std::make_unique<ShaderVertexInputInfo>(input_info);
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		job->pixel = std::make_unique<ShaderPixelInputInfo>(input_info);
	} else {
		job->compute = std::make_unique<ShaderComputeInputInfo>(input_info);
	}
	{
		std::lock_guard job_lock(m_job_mutex);
		m_jobs.push_back(std::move(job));
	}
	m_job_available.notify_one();
	return {.status = TableStatus::Pending, .waiting = variant.waiting};
}

template <typename InputInfo>
void PipelineCache::RunTableJob(CompileJob& job, InputInfo& input_info) {
	std::optional<ShaderModule> module;
	std::string                 refusal;
	std::vector<uint32_t>       spirv;
	std::vector<uint32_t>       plain_spirv;
	[&] {
		auto options = StageCompileOptions(input_info, m_graphics.subgroup_size, true);
		const auto user_data = std::span(job.params.user_data).first(job.params.user_data_count);
		if (options.stage == ShaderType::Mesh || options.stage == ShaderType::TessellationControl ||
		    options.stage == ShaderType::Local || options.stage == ShaderType::TessellationEvaluation) {
			refusal = "mesh and tessellation stages are not served";
			return;
		}
		SetShaderCompileOptions(options, job.params.hash, user_data, job.params.back_code, false, {});
		auto source = ShaderRecompiler::PrepareShaderSource(job.params.code, options);
		if (!source.calls.empty() || source.unsupported_call_pc != UINT32_MAX) {
			refusal = "GPU-selected calls";
			return;
		}
		auto translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
		module = BuildModule(job.key, options, std::move(translated), *job.specialization, {},
		                     job.push_data_cursor, spirv, plain_spirv, &refusal);
	}();
	if (module) StoreTableModule(job.key, job.push_data_cursor, *module, spirv, plain_spirv);
	LockPrograms();
	job.table->module  = std::move(module);
	job.table->refusal = job.table->module ? std::string {} : std::move(refusal);
	job.table->done    = true;
	job.table->waiting->store(true, std::memory_order_release);
	UnlockPrograms();
}

PipelineCache::TableProgram PipelineCache::GetVertexProgramTable(
    const ShaderParams& params, const ShaderVertexInputInfo& input_info,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization, uint32_t& push_data_cursor) {
	const auto result = GetTableProgram(params, input_info, specialization, push_data_cursor);
	if (result.module != nullptr) {
		result.module->info.bindings.AdvancePushData(push_data_cursor);
	}
	return result;
}

PipelineCache::TableProgram PipelineCache::GetPixelProgramTable(
    const ShaderParams& params, const ShaderPixelInputInfo& input_info,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization, uint32_t& push_data_cursor) {
	const auto result = GetTableProgram(params, input_info, specialization, push_data_cursor);
	if (result.module != nullptr) {
		result.module->info.bindings.AdvancePushData(push_data_cursor);
	}
	return result;
}

static const ShaderModule* ForDispatchQueue(const ShaderModule* module, const ShaderComputeInputInfo& input_info) {
	if (module == nullptr || !input_info.async_compute || !module->info.info.reads_queue_id) return module;
	Common::SkipLog::Fail(Common::SkipLog::Cause::StageNotPrepared, module->info.shader_hash);
	Common::HackNotice::Report("async compute dispatch of a program that reads its queue id skipped",
	                           "PipelineCache::GetComputeProgram", module->info.shader_hash, 0);
	return nullptr;
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info,
                                                     bool                         guest_traversal) {
	input_info.host_subgroup_size = m_graphics.ComputeHostSubgroupSize();
#if defined(ANYPS5_KYTY)
	ShaderParams params;
	if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", "PipelineCache::GetComputeProgram", 0, regs.cs_regs.data_addr,
	                           [&] { params = PrepareProgram(regs, input_info); })) {
		Common::SkipLog::Request(0);
		Common::SkipLog::Fail(Common::SkipLog::Cause::StageNotPrepared);
		return nullptr;
	}
#else
	const auto        params      = PrepareProgram(regs, input_info);
#endif
	SetComputeLdsStorage(input_info);
	uint32_t push_data_cursor = 0u;
	const ProgramLockGuard lock(m_program_lock);
	m_guest_traversal             = guest_traversal;
	const auto*            module = GetProgram(params, input_info, push_data_cursor);
	m_guest_traversal             = false;
	return ForDispatchQueue(module, input_info);
}

const ShaderModule* PipelineCache::GetComputeProgramQueued(const HW::ComputeShaderInfo& regs,
                                                           ShaderComputeInputInfo& input_info, bool& queued,
                                                           const char* source, bool guest_traversal,
                                                           bool lane_pairs) {
	input_info.host_subgroup_size = m_graphics.ComputeHostSubgroupSize();
#if defined(ANYPS5_KYTY)
	ShaderParams params;
	if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", source, 0,
	                           regs.cs_regs.data_addr, [&] { params = PrepareProgram(regs, input_info); })) {
		return nullptr;
	}
#else
	const auto params = PrepareProgram(regs, input_info);
#endif
	SetComputeLdsStorage(input_info);
	uint32_t push_data_cursor = 0u;
	const ProgramLockGuard lock(m_program_lock);
	m_guest_traversal  = guest_traversal;
	m_lane_pairs       = lane_pairs;
	m_queue_only       = true;
	m_queued           = false;
	const auto* module = GetProgram(params, input_info, push_data_cursor);
	m_guest_traversal  = false;
	m_lane_pairs       = false;
	m_queue_only       = false;
	queued             = m_queued;
	return ForDispatchQueue(module, input_info);
}

const ShaderModule* PipelineCache::GetGuestComputeProgramQueued(const HW::ComputeShaderInfo& regs,
                                                                ShaderComputeInputInfo& input_info, bool& queued) {
	return GetComputeProgramQueued(regs, input_info, queued, "PipelineCache::GetGuestComputeProgramQueued", true,
	                               false);
}

const ShaderModule* PipelineCache::GetLanePairsComputeProgramQueued(const HW::ComputeShaderInfo& regs,
                                                                    ShaderComputeInputInfo& input_info, bool& queued) {
	return GetComputeProgramQueued(regs, input_info, queued, "PipelineCache::GetLanePairsComputeProgramQueued",
	                               false, true);
}

void PipelineCache::NoteAheadGuestWrite(uint64_t sequence, const GpuGuestWrite& guest) {
	if (guest.address == 0 || guest.bytes == 0) return;
	auto& state = t_ahead_guest_writes;
	auto& write = state.writes.emplace_back();
	write.sequence = sequence;
	write.address = guest.address;
	write.bytes = guest.bytes;
	write.publication = guest.publication;
	write.known = guest.known;
	if (guest.owned) {
		write.owned = guest.owned;
	} else if (write.known && guest.bytes <= sizeof(write.immediate)) {
		std::memcpy(write.immediate.data(), guest.Words().data(), guest.bytes);
	} else if (write.known) {
		write.owned = std::make_shared<std::vector<uint32_t>>(guest.Words().begin(), guest.Words().end());
	}
	state.Count(write, 1);
	if (!write.publication) state.sequenced++;
}

void PipelineCache::BeginAheadThread(uint32_t slot) {
	ShaderRecompiler::IR::UsePlanScratchSlot(slot);
	t_ahead_unlocked = true;
}

#if defined(ANYPS5_KYTY)
bool PipelineCache::HasExecuteGuestWrite(uint64_t address, uint64_t size) {
	return t_execute_scheduler != nullptr && t_ahead_guest_writes.MayTouch(address, size);
}

bool PipelineCache::ReadExecuteGuestWord(uint64_t address, uint32_t& value) {
	bool unknown = false;
	return t_execute_scheduler != nullptr && AheadPendingWrite(address, value, unknown);
}

bool PipelineCache::NarrowProgramLock() {
	return ProgramLock::Narrow();
}

void PipelineCache::BeginExecuteThread(CommandScheduler& scheduler) {
	t_execute_scheduler = &scheduler;
	static std::atomic_flag claimed;
	if (!ProgramLock::Narrow() || claimed.test_and_set(std::memory_order_relaxed)) {
		return;
	}
	ShaderRecompiler::IR::UsePlanScratchSlot(2);
	t_execute_unlocked = true;
}

bool PipelineCache::SetExecuteUnlockedForTest(bool enabled) noexcept {
	return std::exchange(t_execute_unlocked, enabled);
}
#endif

uint64_t PipelineCache::AheadWritesSequence() {
	return g_ahead_writes_sequence.load(std::memory_order_relaxed);
}

void PipelineCache::SyncAheadWrites(uint64_t sequence) {
	if (t_ahead_writes_copy == nullptr) {
		t_ahead_writes_copy = std::make_unique<AheadWrites>();
	}
	if (t_ahead_writes_copied == sequence) {
		return;
	}
	for (;;) {
		const auto before = g_ahead_writes_sequence.load(std::memory_order_acquire);
		if ((before & 1u) != 0) {
			Common::SpinPause();
			continue;
		}
		std::memcpy(static_cast<void*>(t_ahead_writes_copy.get()), &g_ahead_writes, sizeof(AheadWrites));
		std::atomic_thread_fence(std::memory_order_acquire);
		if (g_ahead_writes_sequence.load(std::memory_order_relaxed) == before) {
			t_ahead_writes_copied = before;
			return;
		}
	}
}

void PipelineCache::RetireAheadGuestWrites(uint64_t executed) {
	auto& state = t_ahead_guest_writes;
	const auto retire = [&state](const AheadGuestWrites::Write& write) {
		state.Count(write, -1);
		if (!write.publication) state.sequenced--;
	};
	while (!state.writes.empty() && state.writes.front().Published(executed)) {
		retire(state.writes.front());
		state.writes.pop_front();
	}
	if (state.sequenced == 0 && state.writes.size() <= AheadGuestWrites::SweepSize) return;
	std::erase_if(state.writes, [&](const AheadGuestWrites::Write& write) {
		if (!write.Published(executed)) return false;
		retire(write);
		return true;
	});
}

const ShaderModule* PipelineCache::GetComputeProgramAhead(const HW::ComputeShaderInfo& regs,
                                                          ShaderComputeInputInfo&      input_info,
                                                          ProgramResolution&           ahead) KYTY_NO_THREAD_SAFETY_ANALYSIS {
	input_info.host_subgroup_size = m_graphics.ComputeHostSubgroupSize();
#if defined(ANYPS5_KYTY)
	ShaderParams params;
	if (!Common::Fallback::Run("draw or dispatch skipped: its shader stage could not be prepared", "PipelineCache::GetComputeProgramAhead", 0, regs.cs_regs.data_addr,
	                           true, [&] { params = PrepareProgram(regs, input_info); })) {
		ahead.reads.Fail(AheadRefusal::Stage);
		return nullptr;
	}
#else
	const auto params             = PrepareProgram(regs, input_info);
#endif
	SetComputeLdsStorage(input_info);
	uint32_t push_data_cursor = 0u;
#if defined(ANYPS5_KYTY)
	if (!t_ahead_unlocked && ProgramLock::Narrow()) {
		SyncAheadWrites(AheadWritesSequence());
	}
#endif
#if defined(ANYPS5_KYTY)
	t_rehydrate_compute_count = 0;
	const ShaderModule* module = nullptr;
	{
		const ProgramLockMaybe lock(m_program_lock, !t_ahead_unlocked);
		module = ForDispatchQueue(GetAhead(params, input_info, push_data_cursor, ahead), input_info);
	}
	if (module != nullptr) {
		RequestComputePipelineAhead(*module);
	} else if (t_rehydrate_compute_count > 0) {
		RehydrateReleasedComputeAhead(std::span(t_rehydrate_compute).first(t_rehydrate_compute_count));
	}
	return module;
#else
	const ProgramLockMaybe lock(m_program_lock, !t_ahead_unlocked);
	return ForDispatchQueue(GetAhead(params, input_info, push_data_cursor, ahead), input_info);
#endif
}

constexpr uint64_t PipelineSyncWords = 12000;
constexpr uint64_t PipelineSyncUiVsWords = 8000;
constexpr std::chrono::milliseconds PipelineWait {20};
constexpr uint32_t SmallTargetSync = 1024;

bool SmallColorTargetDraw(const HW::Context& context) {
	constexpr uint32_t limit = SmallTargetSync;
	const auto mask  = context.GetRenderTargetMask();
	bool       found = false;
	for (uint32_t slot = 0; slot < 8; slot++) {
		const auto& target = context.GetRenderTarget(slot);
		if (((mask >> (slot * 4u)) & 0x0fu) == 0 || target.base.addr == 0) {
			continue;
		}
		if (target.attrib2.width + 1u > limit || target.attrib2.height + 1u > limit) {
			return false;
		}
		found = true;
	}
	return found;
}

#if defined(ANYPS5_KYTY)
static const char* AsyncDrawName(PipelineCache::AsyncDraw async) {
	using AsyncDraw = PipelineCache::AsyncDraw;
	switch (async) {
		case AsyncDraw::Off: return "off";
		case AsyncDraw::WritesMemory: return "writes-memory";
		case AsyncDraw::LinearTarget: return "linear-target";
		case AsyncDraw::Occlusion: return "occlusion";
		case AsyncDraw::SmallTarget: return "small-target";
		case AsyncDraw::Eligible: return "eligible";
	}
	return "?";
}
#endif

#if defined(ANYPS5_KYTY)
void PipelineCache::NoteFirstWait(std::chrono::steady_clock::time_point started, bool ready) {
	const auto waited = std::chrono::steady_clock::now() - started;
	m_async_first_waits.fetch_add(1, std::memory_order_relaxed);
	m_async_first_wait_ns.fetch_add(
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
	    std::memory_order_relaxed);
	if (ready) {
		m_async_first_ready.fetch_add(1, std::memory_order_relaxed);
	}
}
#endif

#if defined(ANYPS5_KYTY)
PipelineCache::AsyncDraw PipelineCache::HeldDraw(const CommandBuffer& command, const DrawRenderState& state,
                                                 const DrawTargets& targets) const {
	if (!Config::AsyncPipelinesEnabled()) {
		return AsyncDraw::Off;
	}
	const auto writes_memory = [](const ShaderStageRuntime& stage) {
		if (stage.module == nullptr) {
			return true;
		}
		const auto& program = stage.module->info;
		return program.has_address_writes ||
		       std::ranges::any_of(program.info.buffers, [](const auto& buffer) { return buffer.written; }) ||
		       std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; });
	};
	for (const auto& stage: state.VertexStages()) {
		if (writes_memory(stage.stage)) {
			return AsyncDraw::WritesMemory;
		}
	}
	if (state.ps_active && writes_memory(state.ps_input_info.stage)) {
		return AsyncDraw::WritesMemory;
	}
	for (uint32_t i = 0; i < targets.color_count; i++) {
		if (!targets.colors[i].desc.info.IsTiled()) {
			return AsyncDraw::LinearTarget;
		}
	}
	if (static_cast<bool>(targets.depth.image_id) && !targets.depth.desc.info.IsTiled()) {
		return AsyncDraw::LinearTarget;
	}
	if (auto* const render = m_render.load(std::memory_order_acquire);
	    render != nullptr && render->GetOcclusionQueries().Counting()) {
		return AsyncDraw::Occlusion;
	}
	return SmallColorTargetDraw(command.GetRegisters()) ? AsyncDraw::SmallTarget : AsyncDraw::Off;
}

bool PipelineCache::LiveTargets(const DrawTargets& targets) const {
	auto* const render = m_render.load(std::memory_order_acquire);
	if (render == nullptr) {
		return false;
	}
	const auto frame = render->FlipNumber();
	const auto drawn = [&](ImageId id) {
		const auto& stamps = render->GetTextureCache().GetImage(id).target_frames;
		return (frame >= 1u && stamps[(frame - 1u) & 3u] == frame) ||
		       (frame >= 2u && stamps[(frame - 2u) & 3u] == frame - 1u);
	};
	for (uint32_t i = 0; i < targets.color_count; i++) {
		if (!drawn(targets.colors[i].image_id)) {
			return false;
		}
	}
	return !static_cast<bool>(targets.depth.image_id) || drawn(targets.depth.image_id);
}
#endif

PipelineCache::Pipeline* PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets,
                                                            bool                   allow_async,
                                                            bool                   native_bindings, bool ready_only,
                                                            MeshLayerWindow        layer_window) {
	KYTY_FRAME_STAGE(PipelineLookup);
	if (m_foreground_compile.Cancelled()) {
		const auto* module = state.ps_active ? state.ps_input_info.stage.module : state.vertex_info[0].stage.module;
		Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module != nullptr ? module->info.shader_hash : 0);
		return nullptr;
	}
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr &&
	    (m_libraries->OptimizedReady() != m_optimized_seen ||
	     (!m_optimized_deferred.empty() &&
	      m_graphics_pipelines.size() + m_native_graphics_pipelines.size() != m_optimized_scanned))) {
		ApplyOptimizedPipelines();
	}
#endif

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
		if (state.ps_plain && stages[3] != nullptr && stages[3]->plain != nullptr) {
			stages[3] = stages[3]->plain.get();
		}
	}
	if (!SampledDescriptorBudgetFits(stages)) return nullptr;
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();
#if defined(ANYPS5_KYTY)
	const auto packed_blend_slots = ps_active ? ShaderPixelPackedBlendSlots(ps_input_info) : 0u;
#endif

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
#if defined(ANYPS5_KYTY)
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.blend_enable[slot] = false;
		}
		if ((packed_blend_slots & (1u << slot)) != 0u) {
			static_params.color_mask[slot] = 0u;
			rendering.color_formats[slot]  = vk::Format::eUndefined;
		}
#endif
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = ImageViewOps::DepthAspectMask(depth.desc.view_info.format);
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
#if defined(ANYPS5_KYTY)
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled() || DynamicDepthClip();
#else
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
#endif
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
#if defined(ANYPS5_KYTY)
		static_params.merged_hull = vs_input_info.tess.merged_hull;
#endif
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		static_params.patch_control_points = 3;
	}
	if (mesh && layer_window.count != 0u) {
		static_params.mesh_layer_base  = layer_window.base;
		static_params.mesh_layer_count = layer_window.count;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			};
		}
	}

	if (native_bindings) {
		if (auto iter = m_native_graphics_pipelines.find(key); iter != m_native_graphics_pipelines.end()) {
			return &iter->second;
		}
		if (allow_async && !m_async_threads.empty()) {
			std::unique_lock lock(m_async_mutex);
			auto             found = m_async_native.find(key);
			if (found == m_async_native.end()) {
				found = m_async_native.try_emplace(key).first;
				m_async_jobs.push_back({.native = true, .key = key, .stages = stages});
				m_pipeline_waiting = found->second.done;
				lock.unlock();
#if defined(ANYPS5_KYTY)
				LogRuntimePipelineMiss("native_graphics", "queued", GraphicsPipelineKeyHash {}(key), stages[0]->info.shader_hash);
#endif
				m_async_available.notify_one();
				return nullptr;
			}
			if (!found->second.done->load(std::memory_order_acquire)) {
				m_pipeline_waiting = found->second.done;
				return nullptr;
			}
			const auto created = found->second.pipeline;
			m_async_native.erase(found);
			lock.unlock();
			if (created.pipeline != nullptr && created.pipeline_layout != nullptr) {
				return &m_native_graphics_pipelines.try_emplace(key, created).first->second;
			}
		}
#if defined(ANYPS5_KYTY)
		LogRuntimePipelineMiss("native_graphics", "sync", GraphicsPipelineKeyHash {}(key), stages[0]->info.shader_hash);
#endif
		const GuestClockHold clock_hold;
		auto&                cached = m_native_graphics_pipelines[key];
		cached.native_bindings      = true;
		if (!CompileGraphicsPipeline(cached, key, stages)) return nullptr;
		EXIT_NOT_IMPLEMENTED(cached.pipeline == nullptr || cached.pipeline_layout == nullptr);
		StoreNativePipeline(key, stages);
		return &cached;
	}
	if (m_last_graphics_pipeline != nullptr && key == m_last_graphics_key) {
		NoteFloatModes(*m_last_graphics_pipeline, key, command.GetShaders());
		return m_last_graphics_pipeline;
	}
	if (const auto found = m_graphics_pipelines.find(key); found != m_graphics_pipelines.end()) {
		m_last_graphics_key      = key;
		m_last_graphics_pipeline = &found->second;
		if (!found->second.use_noted) {
			NoteUse(found->second, stages);
		}
		NoteFloatModes(found->second, key, command.GetShaders());
		return &found->second;
	}
#if defined(ANYPS5_KYTY)
	if (TakeReleasedGraphics(key)) {
		Pipeline   created;
		const bool reused = CreateGraphicsPipelineNow(created, key, stages, GraphicsProbe::CachedLibraries);
		NoteReleasedReuse(reused, "graphics", GraphicsPipelineKeyHash {}(key));
		if (reused) {
			created.stored           = true;
			created.cache_restorable = true;
			auto& ready              = m_graphics_pipelines.try_emplace(key, created).first->second;
			m_last_graphics_key      = key;
			m_last_graphics_pipeline = &ready;
			NoteUse(ready, stages);
			NoteFloatModes(ready, key, command.GetShaders());
			return &ready;
		}
	}
	const AsyncDraw held      = allow_async ? AsyncDraw::Eligible : HeldDraw(command, state, targets);
	const bool      probe_now = Config::AsyncPipelinesProbe() &&
	                       (allow_async || held == AsyncDraw::Occlusion || held == AsyncDraw::SmallTarget) &&
	                       LiveTargets(targets);
	allow_async = allow_async || probe_now;
	const char* sync_why = AsyncDrawName(held);
#endif
	if (allow_async) {
		uint64_t vertex_words = 0;
		for (uint32_t i = 0; i < 3u; i++) {
			if (stages[i] != nullptr) {
				vertex_words += stages[i]->spirv_words;
			}
		}
		const uint64_t spirv_words =
		    vertex_words + (stages[3] != nullptr ? stages[3]->spirv_words : 0u);
		const bool layer_draw = !depth.depth_test_enable && !depth.depth_write_enable &&
		                        vertex_words <= PipelineSyncUiVsWords;
		const bool small_program = spirv_words <= PipelineSyncWords;
#if defined(ANYPS5_KYTY)
		if (small_program || layer_draw) {
			sync_why = small_program ? "small-program" : "layer";
		}
		allow_async = (!small_program && !layer_draw) || probe_now;
#else
		allow_async = !small_program && !layer_draw;
#endif
	}
	std::optional<StallScope> stall;
#if defined(ANYPS5_KYTY)
	const uint64_t stall_hash = stages[3] != nullptr ? stages[3]->info.shader_hash : stages[0]->info.shader_hash;
	std::optional<GuestClockHold> async_wait_hold;
#endif
	if (m_async_handoff || ready_only) {
#if defined(ANYPS5_KYTY)
		if (allow_async && m_async_threads.empty()) {
			sync_why = "no-threads";
		}
#endif
		allow_async = allow_async && !m_async_threads.empty();
		std::unique_lock lock(m_async_mutex);
		std::optional<std::chrono::steady_clock::time_point> wait_until;
#if defined(ANYPS5_KYTY)
		std::chrono::steady_clock::time_point wait_from;
#endif
		for (;;) {
			if (m_foreground_compile.Cancelled()) {
				const auto* module = stages[3] != nullptr ? stages[3] : stages[0];
				Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module != nullptr ? module->info.shader_hash : 0);
				return nullptr;
			}
			if (auto node = m_async_ready.extract(key); !node.empty()) {
				lock.unlock();
#if defined(ANYPS5_KYTY)
				if (wait_until) {
					NoteFirstWait(wait_from, true);
				}
#endif
				auto& ready              = m_graphics_pipelines.insert(std::move(node)).position->second;
				m_last_graphics_key      = key;
				m_last_graphics_pipeline = &ready;
				if (!ready.stored) {
					StorePipeline(key);
				}
				NoteUse(ready, stages);
				NoteFloatModes(ready, key, command.GetShaders());
				return &ready;
			}
			if (ready_only) {
#if defined(ANYPS5_KYTY)
				if (!m_async_stopping && m_async_pending_graphics.contains(key) &&
				    (m_async_released_graphics.contains(key) || WantManifestGraphics(key))) {
					AsyncPipelineJob stolen {};
					if (m_async_released_graphics.contains(key) &&
					    TakeQueuedAsyncPipeline(
					        [&](const AsyncPipelineJob& job) {
						        return !job.compute && !job.native && job.released && job.key == key;
					        },
					        &stolen)) {
						m_async_released_graphics.erase(key);
						lock.unlock();
						if (auto* ready = CachedReadyGraphicsPipeline(key, stages, command.GetShaders(), stall_hash, true)) {
							return ready;
						}
						return nullptr;
					}
					if (!stall) {
						stall.emplace(*this, "graphics-wait", stall_hash, "generic");
						stall->Stages(stages);
					}
					WaitGraphicsPipeline(lock, key, std::nullopt);
					continue;
				}
				const bool released = m_released_graphics.erase(key) != 0;
				const bool claimed  = m_claimed_graphics.contains(key);
				const bool cached   = released || (!claimed && !m_async_pending_graphics.contains(key) &&
				                                   !m_uncached_graphics.contains(key));
				if (cached) {
					ClaimPipeline(key);
					m_async_pending_graphics.insert(key);
				}
#endif
				lock.unlock();
#if defined(ANYPS5_KYTY)
				if (cached) {
					if (auto* ready = CachedReadyGraphicsPipeline(key, stages, command.GetShaders(), stall_hash, released)) {
						return ready;
					}
				}
				if (!claimed && m_libraries != nullptr && !m_unlinkable_graphics.contains(key) &&
				    m_libraries->Linkable(key, stages)) {
					if (auto* linked = LinkReadyGraphicsPipeline(key, stages, command.GetShaders(), stall_hash)) {
						return linked;
					}
				}
#endif
				NoteMissingGraphicsPipeline(key, command.GetShaders());
				return nullptr;
			}
			if (m_async_stopping) {
				break;
			}
			if (!m_async_pending_graphics.contains(key)) {
				if (!allow_async || m_async_failed_graphics.contains(key)) {
#if defined(ANYPS5_KYTY)
					if (allow_async) {
						sync_why = "failed";
					}
					if (wait_until) {
						NoteFirstWait(wait_from, false);
					}
#endif
					ClaimPipeline(key);
					QueueSiblingPipeline(key, stages, ps_active ? ps_input_info.stage.module : nullptr);
					break;
				}
#if defined(ANYPS5_KYTY)
				if (!probe_now && m_manifest_warm && !m_claimed_graphics.contains(key) &&
				    !m_uncached_graphics.contains(key) && ManifestStartupLoading()) {
					ClaimPipeline(key);
					m_async_pending_graphics.insert(key);
					lock.unlock();
					if (auto* ready = CachedReadyGraphicsPipeline(key, stages, command.GetShaders(), stall_hash, false)) {
						return ready;
					}
					lock.lock();
					continue;
				}
				if (probe_now) {
					lock.unlock();
					Pipeline   created;
					const auto probe_started = std::chrono::steady_clock::now();
					bool       made          = false;
					{
						const StallScope probe(*this, "graphics-probe", stall_hash, sync_why, false);
						made = CreateGraphicsPipelineNow(created, key, stages);
					}
					m_async_probes.fetch_add(1, std::memory_order_relaxed);
					m_async_probe_ns.fetch_add(
					    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
					                              std::chrono::steady_clock::now() - probe_started)
					                              .count()),
					    std::memory_order_relaxed);
					lock.lock();
					if (made) {
						ClaimPipeline(key);
						QueueSiblingPipeline(key, stages, ps_active ? ps_input_info.stage.module : nullptr);
						lock.unlock();
						m_async_created_now.fetch_add(1, std::memory_order_relaxed);
						auto& ready              = m_graphics_pipelines.try_emplace(key, created).first->second;
						m_last_graphics_key      = key;
						m_last_graphics_pipeline = &ready;
						StorePipeline(key);
						NoteCreatedPipeline(probe_started);
						NoteUse(ready, stages);
						NoteFloatModes(ready, key, command.GetShaders());
						return &ready;
					}
				}
#endif
				m_async_pending_graphics.insert(key);
				ClaimPipeline(key);
				QueueSiblingPipeline(key, stages, ps_active ? ps_input_info.stage.module : nullptr);
				lock.unlock();
#if defined(ANYPS5_KYTY)
				LogRuntimePipelineMiss("graphics", "queued", GraphicsPipelineKeyHash {}(key), stall_hash);
				CaptureQueuedPipeline(key, command.GetShaders());
#endif
				QueueAsyncPipeline({.key = key, .stages = stages, .awaited = true});
#if defined(ANYPS5_KYTY)
				wait_from  = std::chrono::steady_clock::now();
				wait_until = probe_now ? wait_from : wait_from + PipelineWait;
				if (!probe_now) {
					async_wait_hold.emplace();
				}
#else
				wait_until = std::chrono::steady_clock::now() + PipelineWait;
#endif
				lock.lock();
				continue;
			}
			if (allow_async) {
				if (const auto sibling = std::ranges::find(m_async_sibling_jobs, key, &AsyncPipelineJob::key);
				    sibling != m_async_sibling_jobs.end()) {
					m_async_jobs.push_back(*sibling);
					m_async_sibling_jobs.erase(sibling);
					m_async_available.notify_one();
				}
			}
			if (wait_until && std::chrono::steady_clock::now() < *wait_until &&
			    WaitGraphicsPipeline(lock, key, *wait_until)) {
				continue;
			}
			if (m_async_stopping) {
				break;
			}
			AsyncPipelineJob stolen {};
			if (TakeQueuedAsyncPipeline(
			        [&](const AsyncPipelineJob& job) {
				        return !job.compute && !job.native && job.key == key;
			        },
			        &stolen)) {
				m_async_pending_graphics.erase(key);
#if defined(ANYPS5_KYTY)
				if (stolen.released) {
					m_async_released_graphics.erase(key);
					m_async_finished.notify_all();
					lock.unlock();
					if (auto* ready = CachedReadyGraphicsPipeline(key, stages, command.GetShaders(), stall_hash, true)) {
						return ready;
					}
					lock.lock();
					ClaimPipeline(key);
					QueueSiblingPipeline(key, stages, ps_active ? ps_input_info.stage.module : nullptr);
					break;
				}
#endif
				ClaimPipeline(key);
				m_async_finished.notify_all();
#if defined(ANYPS5_KYTY)
				if (wait_until) {
					NoteFirstWait(wait_from, false);
				}
#endif
				break;
			}
			if (!stall) {
#if defined(ANYPS5_KYTY)
				stall.emplace(*this, "graphics-wait", stall_hash, sync_why);
				stall->Stages(stages);
#else
				stall.emplace(*this);
#endif
			}
			if (m_manifest_warm) WantManifestGraphics(key);
			WaitGraphicsPipeline(lock, key, std::nullopt);
		}
	}
	auto& pipeline = m_graphics_pipelines[key];

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	const auto started = std::chrono::steady_clock::now();
	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		if (!stall) {
#if defined(ANYPS5_KYTY)
			stall.emplace(*this, "graphics-sync", stall_hash, sync_why);
			stall->Stages(stages);
#else
			stall.emplace(*this);
#endif
		}
		if (!CompileGraphicsPipeline(pipeline, key, stages)) return nullptr;
#if defined(ANYPS5_KYTY)
		const auto* route = PipelineRouteNote();
		LogRuntimePipelineMiss("graphics", route == nullptr ? "sync" : route,
		                       GraphicsPipelineKeyHash {}(key), stall_hash);
#endif
	}
#if defined(ANYPS5_KYTY)
	CaptureQueuedPipeline(key, command.GetShaders());
#endif
	StorePipeline(key);
	NoteCreatedPipeline(started);
	NoteUse(pipeline, stages);
	NoteFloatModes(pipeline, key, command.GetShaders());
	m_last_graphics_key      = key;
	m_last_graphics_pipeline = &pipeline;

	return &pipeline;
}

bool PipelineCache::CompileGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                            const std::array<const ShaderModule*, 4>& stages) {
	auto compiled = m_foreground_compile.Run([this, key, stages, native = pipeline.native_bindings] {
		NoteDriverCacheWritten(false);
		NotePipelineBinarySaved(false);
		ForegroundPipeline created;
		created.pipeline.native_bindings = native;
#if defined(ANYPS5_KYTY)
		PipelineRouteNote() = nullptr;
		if (!CreateGraphicsPipelineFast(created.pipeline, key, stages)) {
			const auto whole = std::chrono::steady_clock::now();
			bool restored = false;
			CreatePipelineInternal(m_graphics, created.pipeline, key, stages, m_driver_cache, &restored);
			if (!restored) NoteWholeGraphicsCompile(stages, whole);
			const bool driver_cache_written = ConsumeDriverCacheWritten();
			const bool binary_saved         = ConsumePipelineBinarySaved();
			created.driver_cache_written    = driver_cache_written;
			created.cache_restorable = restored || binary_saved ||
			                           (driver_cache_written && m_driver_cache != nullptr &&
			                            m_graphics.pipeline_cache_lookup_enabled);
			created.pipeline.cache_restorable = created.cache_restorable;
		} else {
			created.driver_cache_written = ConsumeDriverCacheWritten();
			created.cache_restorable     = created.pipeline.cache_restorable;
		}
		created.route = PipelineRouteNote();
#else
		CreatePipelineInternal(m_graphics, created.pipeline, key, stages, m_driver_cache);
		const bool driver_cache_written   = ConsumeDriverCacheWritten();
		const bool binary_saved           = ConsumePipelineBinarySaved();
		created.driver_cache_written      = driver_cache_written;
		created.cache_restorable          = binary_saved ||
		                                    (driver_cache_written && m_driver_cache != nullptr &&
		                                     m_graphics.pipeline_cache_lookup_enabled);
		created.pipeline.cache_restorable = created.cache_restorable;
#endif
		return created;
	});
	if (!compiled) {
		const auto* module = stages[3] != nullptr ? stages[3] : stages[0];
		Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module != nullptr ? module->info.shader_hash : 0);
		return false;
	}
#if defined(ANYPS5_KYTY)
	PipelineRouteNote() = compiled->route;
#endif
	NoteDriverCacheWritten(compiled->driver_cache_written);
	pipeline = std::move(compiled->pipeline);
	return true;
}

#if defined(ANYPS5_KYTY)
bool PipelineCache::CreateGraphicsPipelineNow(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                              const std::array<const ShaderModule*, 4>& stages, GraphicsProbe probe) {
	if (m_graphics.precache_rebuild_vulkan) return false;
	const bool cached = PipelineBinariesUsable(m_graphics) ||
	                    (m_graphics.pipeline_cache_lookup_enabled && m_driver_cache != nullptr);
	const bool link_cached = probe == GraphicsProbe::CachedLibraries;
	const bool linked = probe != GraphicsProbe::Whole && (!link_cached || cached) &&
	                    m_libraries != nullptr && PipelineLibraries::Eligible(stages);
	if (!cached && !linked) {
		return false;
	}
	CreateGraphicsPipelineLayout(m_graphics, pipeline, key, stages);
	if (cached && CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache,
	                                          vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
	                                          pipeline.pipeline) == vk::Result::eSuccess &&
	    pipeline.pipeline) {
		pipeline.cache_restorable = true;
		return true;
	}
	const auto link_mode = link_cached ? PipelineLibraries::LinkMode::CacheOnly : PipelineLibraries::LinkMode::Ready;
	if (linked && m_libraries->Link(pipeline, key, stages, link_mode)) {
		if (link_cached) {
			pipeline.cache_restorable = true;
		} else {
			m_libraries->QueueOptimized(pipeline, key, stages);
		}
		return true;
	}
	MemoryTelemetry::Destroy(m_graphics.device, pipeline.pipeline);
	m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
	pipeline = {};
	return false;
}

bool PipelineCache::CreateGraphicsPipelineFast(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                               const std::array<const ShaderModule*, 4>& stages) {
	auto& route = PipelineRouteNote();
	if (m_libraries == nullptr || m_graphics.precache_rebuild_vulkan) {
		route = "whole";
		return false;
	}
	if (!PipelineLibraries::Eligible(stages)) {
		route = "whole-no-pixel";
		return false;
	}
	CreateGraphicsPipelineLayout(m_graphics, pipeline, key, stages);
	if (PipelineBinariesUsable(m_graphics) || (m_graphics.pipeline_cache_lookup_enabled && m_driver_cache != nullptr)) {
		vk::Pipeline cached = nullptr;
		if (CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache,
		                                vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
		                                cached) == vk::Result::eSuccess &&
		    cached) {
			pipeline.pipeline         = cached;
			pipeline.cache_restorable = true;
			route                     = "driver-cache";
			return true;
		}
	}
	if (m_libraries->Link(pipeline, key, stages)) {
		m_libraries->QueueOptimized(pipeline, key, stages);
		return true;
	}
	route = "whole-failed-link";
	NoteDriverCacheWritten(false);
	NotePipelineBinarySaved(false);
	bool       restored = false;
	const auto whole    = std::chrono::steady_clock::now();
	const auto result   = CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache, {},
	                                                  pipeline.pipeline, &restored);
	if (!restored) NoteWholeGraphicsCompile(stages, whole);
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, vs 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), stages[0]->info.shader_hash,
		     stages[3] != nullptr ? stages[3]->info.shader_hash : uint64_t {0});
	}
	const bool driver_cache_written = ConsumeDriverCacheWritten();
	const bool binary_saved         = ConsumePipelineBinarySaved();
	if (driver_cache_written) NoteDriverCacheWritten(true);
	pipeline.cache_restorable = restored || binary_saved ||
	                            (driver_cache_written && m_driver_cache != nullptr &&
	                             m_graphics.pipeline_cache_lookup_enabled);
	return true;
}

PipelineCache::Pipeline* PipelineCache::CachedReadyGraphicsPipeline(const GraphicsPipelineKey&                 key,
                                                                    const std::array<const ShaderModule*, 4>& stages,
                                                                    const HW::Shader& shaders, uint64_t shader_hash,
                                                                    bool released) {
	Pipeline created;
	bool     made = false;
	{
		StallScope stall(*this, "graphics-cache", shader_hash, "generic", false);
		stall.Stages(stages);
		made = CreateGraphicsPipelineNow(created, key, stages, GraphicsProbe::CachedLibraries);
	}
	if (released) NoteReleasedReuse(made, "graphics", GraphicsPipelineKeyHash {}(key));
	{
		std::scoped_lock lock(m_async_mutex);
		m_async_pending_graphics.erase(key);
		if (!made) {
			m_claimed_graphics.erase(key);
			m_uncached_graphics.insert(key);
		}
	}
	m_async_finished.notify_all();
	if (!made) return nullptr;
	NoteStartupFirstUseLoad();
	created.stored           = true;
	created.cache_restorable = true;
	auto& ready              = m_graphics_pipelines.try_emplace(key, created).first->second;
	m_last_graphics_key      = key;
	m_last_graphics_pipeline = &ready;
	if (!released) StorePipeline(key);
	NoteUse(ready, stages);
	NoteFloatModes(ready, key, shaders);
	LogRuntimePipelineMiss("graphics", "driver-cache", GraphicsPipelineKeyHash {}(key), shader_hash);
	return &ready;
}

PipelineCache::Pipeline* PipelineCache::LinkReadyGraphicsPipeline(const GraphicsPipelineKey&                 key,
                                                                  const std::array<const ShaderModule*, 4>& stages,
                                                                  const HW::Shader& shaders, uint64_t shader_hash) {
	{
		std::scoped_lock lock(m_async_mutex);
		if (m_claimed_graphics.contains(key)) return nullptr;
		ClaimPipeline(key);
	}
	const auto started = std::chrono::steady_clock::now();
	Pipeline   created;
	CreateGraphicsPipelineLayout(m_graphics, created, key, stages);
	PipelineRouteNote() = nullptr;
	bool linked = false;
	{
		StallScope stall(*this, "graphics-link", shader_hash, "ready-libraries");
		stall.Stages(stages);
		linked = m_libraries->Link(created, key, stages, PipelineLibraries::LinkMode::Ready);
	}
	if (!linked) {
		DestroyPreparedPipeline(created);
		m_unlinkable_graphics.insert(key);
		std::scoped_lock lock(m_async_mutex);
		m_claimed_graphics.erase(key);
		return nullptr;
	}
	m_libraries->QueueOptimized(created, key, stages);
	auto& ready              = m_graphics_pipelines.try_emplace(key, created).first->second;
	m_last_graphics_key      = key;
	m_last_graphics_pipeline = &ready;
	StorePipeline(key);
	NoteCreatedPipeline(started);
	NoteUse(ready, stages);
	NoteFloatModes(ready, key, shaders);
	const auto* route = PipelineRouteNote();
	LogRuntimePipelineMiss("graphics", route == nullptr ? "linked" : route, GraphicsPipelineKeyHash {}(key), shader_hash);
	return &ready;
}

void PipelineCache::ApplyOptimizedPipelines() {
	if (const auto ready = m_libraries->OptimizedReady(); ready != m_optimized_seen) {
		m_optimized_seen = ready;
		for (auto& optimized: m_libraries->TakeOptimized()) {
			m_optimized_deferred.push_back(optimized);
		}
	}
	std::vector<vk::Pipeline> retired;
	std::erase_if(m_optimized_deferred, [&](const OptimizedGraphicsPipeline& optimized) {
		auto&      pipelines = optimized.native ? m_native_graphics_pipelines : m_graphics_pipelines;
		const auto found     = pipelines.find(optimized.key);
		if (found == pipelines.end()) {
			return false;
		}
		if (found->second.pipeline) {
			retired.push_back(found->second.pipeline);
		}
		found->second.pipeline         = optimized.pipeline;
		found->second.cache_restorable = found->second.cache_restorable || optimized.cache_restorable;
		return true;
	});
	m_optimized_scanned = m_graphics_pipelines.size() + m_native_graphics_pipelines.size();
	if (!retired.empty()) {
		if (auto* const render = m_render.load(std::memory_order_acquire); render != nullptr) {
			render->GetRenderExecutor().InvalidatePipelines(retired, false);
			render->GetCommandScheduler().DeferHostOperation(
			    [device = m_graphics.device, retired = std::move(retired)]() mutable {
				    for (const auto handle: retired) {
					    MemoryTelemetry::Destroy(device, handle);
				    }
			    });
		} else {
			m_retired_pipelines.insert(m_retired_pipelines.end(), retired.begin(), retired.end());
		}
	}
}

bool PipelineCache::PreparesGraphicsLibraries() const {
	return m_libraries != nullptr && m_libraries->Active();
}

void PipelineCache::PrepareGraphicsLibraries(const HW::Context& context, const HW::UserConfig& user_config,
                                             const DrawRenderState& state) {
	const auto                         vertex_info = state.VertexStages();
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (state.ps_active) {
		stages[3] = state.ps_input_info.stage.module;
	}
	struct Last {
		std::array<const ShaderModule*, 4> stages {};
		HW::ModeControl                    mode;
		HW::ClipControl                    clip;
		Prospero::PrimitiveType            primitive {};
		uint32_t                           target_mask = 0;
		uint32_t                           target0     = 0;
	};
	thread_local Last last;
	const auto&       mode        = context.GetModeControl();
	const auto&       clip        = context.GetClipControl();
	const auto        primitive   = user_config.GetPrimType();
	const auto        target_mask = context.GetRenderTargetMask();
	const auto        target0     = context.GetRenderTarget(0).attrib.num_fragments;
	if (last.stages == stages && std::memcmp(&last.mode, &mode, sizeof(mode)) == 0 &&
	    std::memcmp(&last.clip, &clip, sizeof(clip)) == 0 && last.primitive == primitive &&
	    last.target_mask == target_mask && last.target0 == target0) {
		return;
	}
	last.stages      = stages;
	last.mode        = mode;
	last.clip        = clip;
	last.primitive   = primitive;
	last.target_mask = target_mask;
	last.target0     = target0;
	if (stages[3] != nullptr && stages[3]->plain != nullptr && RecordsNoMipStats(state.ps_input_info.stage)) {
		stages[3] = stages[3]->plain.get();
	}
	if (!PipelineLibraries::Eligible(stages) || !SampledDescriptorBudgetFits(stages)) {
		return;
	}
	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		key.stage_ids[i] = stages[i] != nullptr ? stages[i]->id : 0;
	}
	auto& params = key.static_params;
	params       = LibraryStaticParameters(context, user_config, vertex_info.size() == 3,
	                                       vertex_info[0].tess, state.ps_active,
	                                       state.ps_input_info.ps_sample_shading);
	struct Seen {
		std::array<uint64_t, 4>  stage_ids;
		PipelineStaticParameters params;
	};
	Seen seen {};
	seen.stage_ids = key.stage_ids;
	seen.params    = params;
	thread_local std::unique_ptr<std::array<uint64_t, 4096>> prepared;
	if (!prepared) prepared = std::make_unique<std::array<uint64_t, 4096>>();
	const auto hash  = XXH3_64bits(&seen, sizeof(seen)) | 1u;
	auto&      entry = (*prepared)[hash & (prepared->size() - 1u)];
	if (entry == hash) {
		return;
	}
	entry = hash;
	m_libraries->Prepare(key, stages, false);
}
#endif

bool PipelineCache::GetGenericCheckStage(const ShaderStageRuntime& exact, ShaderStageRuntime& generic,
                                         ShaderRecompiler::IR::ResourceSnapshot& aligned) {
#if defined(ANYPS5_KYTY)
	const auto& module = *exact.module;
	const ProgramLockGuard lock(m_program_lock);
	if (module.plan == nullptr || !m_baked_stride_programs.contains(module.info.shader_hash) ||
	    !ComputePipelineReady(module)) return false;
	for (auto& [key, program]: m_program_cache) {
		if (program.resource_plan.get() != module.plan || program.call_source || program.served_module >= program.modules.size()) continue;
		const auto& served = program.modules[program.served_module];
		if (&served == &module || module.specialization != program.specialization ||
		    !ComputePipelineReady(served) || served.info.bindings.push_data_start_dword != module.info.bindings.push_data_start_dword ||
		    !ShaderRecompiler::IR::AlignResources(*module.plan, *exact.resources, module.specialization, served.specialization,
		                                         &aligned)) return false;
		generic = {.module = &served, .resources = &aligned};
		return true;
	}
#endif
	return false;
}

PipelineCache::Pipeline* PipelineCache::TryGetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_FRAME_STAGE(PipelineLookup);
	if (m_foreground_compile.Cancelled()) {
		const auto* module = input_info.stage.module;
		Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module != nullptr ? module->info.shader_hash : 0);
		return nullptr;
	}
	const auto& module = *input_info.stage.module;
	if (const auto found = m_compute_pipelines.find(module.id); found != m_compute_pipelines.end()) {
		return &found->second;
	}
	if (m_async_threads.empty()) {
		return GetComputePipeline(input_info);
	}
	{
		std::unique_lock lock(m_async_mutex);
#if defined(ANYPS5_KYTY)
		if (m_released_compute.contains(module.id) || m_rehydrating_compute.contains(module.id)) {
			lock.unlock();
			return GetComputePipeline(input_info);
		}
#endif
		if (!m_async_ready_compute.contains(module.id)) {
			if (m_async_pending_compute.contains(module.id)) {
				if (m_manifest_warm) WantManifestCompute(module.id);
				return nullptr;
			}
			if (m_async_asked_compute.insert(module.id).second) {
				m_async_pending_compute.insert(module.id);
				ClaimComputePipeline(module.id);
				m_async_jobs.push_front({.compute = true, .module = &module});
				lock.unlock();
				m_async_available.notify_one();
#if defined(ANYPS5_KYTY)
				LogRuntimePipelineMiss("compute", "queued", module.id, module.info.shader_hash);
				LogComputeDispatchOrigin(module, "queued");
#endif
				return nullptr;
			}
		}
	}
	return GetComputePipeline(input_info);
}

PipelineCache::Pipeline* PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);
	KYTY_FRAME_STAGE(PipelineLookup);

	if (m_foreground_compile.Cancelled()) {
		const auto* module = input_info.stage.module;
		Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module != nullptr ? module->info.shader_hash : 0);
		return nullptr;
	}
	const auto& module = *input_info.stage.module;

	const ShaderModule* const stages[] = {&module};
	if (const auto found = m_compute_pipelines.find(module.id); found != m_compute_pipelines.end()) {
		if (!found->second.use_noted) {
			NoteUse(found->second, stages);
		}
		return &found->second;
	}
#if defined(ANYPS5_KYTY)
	std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
#endif
	std::optional<StallScope> stall;
	std::optional<bool> stolen_manifest_compile;
	const auto complete_manifest = [&](bool compiled) {
		if (stolen_manifest_compile) CompleteQueuedManifestCompute(*stolen_manifest_compile, compiled);
	};
	if (m_async_handoff) {
		std::unique_lock lock(m_async_mutex);
		for (;;) {
			if (m_foreground_compile.Cancelled()) {
				Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module.info.shader_hash);
				return nullptr;
			}
			if (auto node = m_async_ready_compute.extract(module.id); !node.empty()) {
#if defined(ANYPS5_KYTY)
				m_installed_compute_ready.insert(module.id);
#endif
				lock.unlock();
				auto& ready = m_compute_pipelines.insert(std::move(node)).position->second;
#if defined(ANYPS5_KYTY)
				if (ShaderVariantLog()) {
					PipelineCacheLog("[kyty-variant] ready-pipeline stage=CS module={:016x}", module.id);
				}
#endif
				NoteUse(ready, stages);
				return &ready;
			}
			if (m_async_stopping || !m_async_pending_compute.contains(module.id)) {
				ClaimComputePipeline(module.id);
				break;
			}
			AsyncPipelineJob stolen {};
			if (TakeQueuedAsyncPipeline(
			        [&](const AsyncPipelineJob& job) {
				        return job.compute && job.module->id == module.id;
			        },
			        &stolen)) {
				m_async_pending_compute.erase(module.id);
#if defined(ANYPS5_KYTY)
				if (stolen.released) {
					m_rehydrating_compute.erase(module.id);
					m_released_compute.insert(module.id);
				}
#endif
				ClaimComputePipeline(module.id);
				m_async_finished.notify_all();
				break;
			}
			if (m_manifest_warm && (stolen_manifest_compile = TakeQueuedManifestCompute(module.id))) {
				m_async_pending_compute.erase(module.id);
				ClaimComputePipeline(module.id);
				m_async_finished.notify_all();
				break;
			}
			if (!stall) {
#if defined(ANYPS5_KYTY)
				stall.emplace(*this, "compute-wait", module);
#else
				stall.emplace(*this);
#endif
			}
			if (m_manifest_warm) WantManifestCompute(module.id);
			while (!m_async_finished.wait_for(lock, WaitEasePeriod, [&] {
				return m_foreground_compile.Cancelled() || m_async_stopping || !m_async_pending_compute.contains(module.id);
			})) {
				EaseMemoryWhileWaiting(lock);
			}
		}
	}
	auto& pipeline = m_compute_pipelines[module.id];
#if defined(ANYPS5_KYTY)
	if (TakeReleasedCompute(module.id)) {
		const bool reused = FindComputePipeline(m_graphics, pipeline, module, m_driver_cache);
		NoteReleasedReuse(reused, "compute", module.id);
		if (reused) {
			if (ShaderVariantLog()) {
				PipelineCacheLog("[kyty-variant] ready-pipeline stage=CS module={:016x} from=cache", module.id);
			}
			pipeline.stored           = true;
			pipeline.cache_restorable = true;
			NoteInstalledComputeReady(module.id, pipeline);
			NoteUse(pipeline, stages);
			complete_manifest(false);
			return &pipeline;
		}
	}
	if ((module.linked_prepared || PipelineBinariesUsable(m_graphics)) &&
	    FindComputePipeline(m_graphics, pipeline, module, m_driver_cache)) {
		pipeline.cache_restorable = true;
		NoteInstalledComputeReady(module.id, pipeline);
		NoteUse(pipeline, stages);
		complete_manifest(false);
		return &pipeline;
	}
#endif

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	const auto started = std::chrono::steady_clock::now();
	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		if (!stall) {
#if defined(ANYPS5_KYTY)
			stall.emplace(*this, "compute-sync", module);
#else
			stall.emplace(*this);
#endif
		}
#if defined(ANYPS5_KYTY)
		LogRuntimePipelineMiss("compute", "sync", module.id, module.info.shader_hash);
		LogComputeDispatchOrigin(module, "sync");
#endif
		auto compiled = m_foreground_compile.Run([this, &module] {
			NoteDriverCacheWritten(false);
			NotePipelineBinarySaved(false);
			ForegroundPipeline created;
#if defined(ANYPS5_KYTY)
			CreatePipelineInternal(m_graphics, created.pipeline, module, m_driver_cache, ComputePipelineCacheMode::Full);
#else
			CreatePipelineInternal(m_graphics, created.pipeline, module, m_driver_cache);
#endif
			const bool driver_cache_written   = ConsumeDriverCacheWritten();
			const bool binary_saved           = ConsumePipelineBinarySaved();
			created.driver_cache_written      = driver_cache_written;
			created.cache_restorable          = binary_saved ||
			                                    (driver_cache_written && m_driver_cache != nullptr &&
			                                     m_graphics.pipeline_cache_lookup_enabled);
			created.pipeline.cache_restorable = created.cache_restorable;
			return created;
		});
		if (!compiled) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled, module.info.shader_hash);
			complete_manifest(false);
			return nullptr;
		}
		NoteDriverCacheWritten(compiled->driver_cache_written);
		pipeline = std::move(compiled->pipeline);
	}
#if defined(ANYPS5_KYTY)
	NoteInstalledComputeReady(module.id, pipeline);
#endif
	NoteCreatedPipeline(started);
	NoteUse(pipeline, stages);
	complete_manifest(pipeline.pipeline != nullptr);

	return &pipeline;
}
}
