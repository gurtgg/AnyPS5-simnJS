#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/guest_gpu/command_processor/computeDispatchOrigin.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/pipelineLinkedStore.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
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
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};
constexpr auto SlowCreation             = std::chrono::seconds {5};
constexpr auto SlowCreationSaveInterval = std::chrono::seconds {20};
constexpr auto DriverCacheTimerPeriod   = std::chrono::milliseconds {250};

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

bool ReadAheadShaderState(void* userdata, uint64_t address, void* data, uint64_t size) {
	if (address < 0x40000u && size != 0u) {
		std::memset(data, 0, size);
		return true;
	}
	return static_cast<GuestReadLog*>(userdata)->Read(address, data, size, false);
}

struct AheadWrites {
	static constexpr size_t   Capacity        = 256;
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
	std::deque<Write>                              writes;
	std::array<uint32_t, size_t {1} << FilterBits> filter {};
	size_t                                         sequenced = 0;

	static size_t Slot(uint64_t page) {
		return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> (64u - FilterBits));
	}
	void Count(const Write& write, int delta) {
		for (auto page = write.address >> PageShift; page <= (write.End() - 1) >> PageShift; page++) {
			auto& count = filter[Slot(page)];
			count += delta;
		}
	}
	[[nodiscard]] bool MayTouch(uint64_t address, uint64_t size) const {
		if (writes.empty() || size == 0) return false;
		for (auto page = address >> PageShift; page <= (address + size - 1) >> PageShift; page++) {
			if (filter[Slot(page)] != 0) return true;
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

bool WaitUnknownGuestWrites(uint64_t address, uint64_t size) {
	if (!t_ahead_guest_writes.HasUnknown(address, size)) return true;
	if (t_execute_scheduler == nullptr) {
		t_ahead_unknown_write = true;
		return false;
	}
	t_execute_scheduler->WaitGuestWrites(address, size);
	return true;
}

bool AheadPendingWrite(uint64_t address, uint32_t& value) {
	auto& state = t_ahead_guest_writes;
	if (!state.MayTouch(address, sizeof(value)) || !WaitUnknownGuestWrites(address, sizeof(value))) return false;
	if (!Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value))) value = 0;
	return state.Apply(address, &value, sizeof(value));
}

bool ReadOrderedShaderState(void*, uint64_t address, void* data, uint64_t size) {
	WaitUnknownGuestWrites(address, size);
	if (!Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) ||
	    !Libs::LibKernel::Memory::TryReadAroundGpuWrites(address, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(address), size);
	}
	t_ahead_guest_writes.Apply(address, data, size);
	return true;
}

struct GpuProducedBounds {
	static constexpr size_t                     Capacity = 64;
	std::array<std::atomic<uint64_t>, Capacity> addresses {};
	std::atomic<uint32_t>                       count {0};

	[[nodiscard]] bool Contains(uint64_t address) const {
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
	}
};
GpuProducedBounds g_gpu_produced_bounds;

void LearnGpuProducedBound(uint64_t address) {
	g_gpu_produced_bounds.Add(address);
}

bool AheadGpuProduced(uint64_t address) {
	if (!ThreadAheadWrites().Contains(address) && !g_gpu_produced_bounds.Contains(address) &&
	    !Libs::LibKernel::Memory::MayFaultOnGpuRead(address, sizeof(uint32_t))) {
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

bool LdsLaneSyncEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY76_LDS_SYNC");
		const bool  on    = value == nullptr || std::strcmp(value, "0") != 0;
		Log::WriteToConsoleAndLog(on ? "76 LDS lane sync: on (wave64 halves)\n" : "76 LDS lane sync: off\n");
		return on;
	}();
	return enabled;
}

bool F32ProductNoContractionEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_F32_PRODUCT_NO_CONTRACTION");
		const bool  on    = value == nullptr || std::strcmp(value, "0") != 0;
		Log::WriteToConsoleAndLog(on ? "f32 product NoContraction: on\n" : "f32 product NoContraction: off\n");
		return on;
	}();
	return enabled;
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

void GuestReadLog::RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources, bool gpu_copies_allowed,
                                    const ShaderRecompiler::IR::CompiledShaderInfo* program) const {
	m_deferred_gpu_words = 0;
#else
void GuestReadLog::RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources,
                                    bool gpu_copies) const {
#endif
	for (auto& snapshot: resources) {
		snapshot.gpu_flat_loads.clear();
	}
	auto& checked = m_checked;
	for (const auto& load: m_flat_loads) {
		if (load.stage >= resources.size() ||
		    uint64_t {load.slot} + load.count > resources[load.stage].flattened_srt.size()) {
			continue;
		}
#if defined(ANYPS5_KYTY)
		const bool gpu_copies =
		    gpu_copies_allowed && ((!load.deferred && !load.unread) ||
		                           (program != nullptr && !FlatWordsReadOnCpu(*program, load.slot, load.count)));
#endif
		const auto page_index = load.address >> 12u;
		auto&      page       = checked[page_index % checked.size()];
		if (page.page != page_index) {
			page.page    = page_index;
			page.owned   = Libs::LibKernel::Memory::MayFaultOnGpuRead(load.address & ~0xfffull, 4096);
			page.backing = page.owned ? Libs::LibKernel::Memory::FindAroundBackingPage(load.address)
			                          : nullptr;
		}
		auto*      values = resources[load.stage].flattened_srt.data() + load.slot;
		const auto bytes  = load.count * sizeof(uint32_t);
#if defined(ANYPS5_KYTY)
		const bool header = program != nullptr && InSelfSizedHeader(*program, resources[load.stage], load.address, bytes);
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
		if (t_ahead_guest_writes.Overlaps(load.address, bytes)) {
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
			std::memcpy(values, reinterpret_cast<const void*>(load.address), bytes);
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
    std::span<const ShaderRecompiler::IR::ResourcePlan* const> plans) const {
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
					if (plan.info.images[k].source == load.source) refresh(snapshot.images[k]);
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
	auto& checked = m_checked;
	checked.fill({});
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
				auto& page = checked[first_page % checked.size()];
				if (page.page != first_page) {
					page.page    = first_page;
					page.owned   = Libs::LibKernel::Memory::MayFaultOnGpuRead(entry.address, entry.size);
					page.backing = page.owned
					                   ? Libs::LibKernel::Memory::FindAroundBackingPage(entry.address)
					                   : nullptr;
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

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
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
                                                  uint32_t push_data_cursor, bool calls) {
	if (!ShaderRecompiler::IR::SharesEmptyBuffers()) return nullptr;
	const auto code = FunctionCode();
	for (const auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (candidate.shared_variant || candidate.linked_prepared ||
		    layout.push_data_start_dword !=
		        ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, layout.ShaderDataDwords()) ||
		    (calls && !std::ranges::equal(candidate.function_code, code)) ||
		    !ShaderRecompiler::IR::SharesModuleCode(resource_plan, snapshot, requested, candidate.specialization)) {
			continue;
		}
		auto& shared          = modules.emplace_back(candidate);
		shared.specialization = requested;
		shared.shared_variant = true;
		static const bool logged = [] {
			const char* value = std::getenv("KYTY_SHADER_VARIANT_LOG");
			return value != nullptr && std::strcmp(value, "1") == 0;
		}();
		if (logged) {
			PipelineCacheLog("[kyty-variant] share stage={} shader={:016x} module={:016x} @{}",
			                 ShaderRecompiler::StageName(resource_plan.stage), resource_plan.shader_hash, shared.id,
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
			    !ShaderRecompiler::IR::EmptyBufferServes(resource_plan, snapshot, i, specialization.buffers[i],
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

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 uint32_t push_data_cursor, bool& failed) {
	failed = !ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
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
		if (auto* shared = ShareModule(specialization, resources, push_data_cursor, HasCalls)) {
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
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, spirv, plain_spirv);
		RecordModule(key, options, code, push_data_cursor, module);
	} else if (!program.call_source->expand_calls) {
		RecordModule(key, options, code, push_data_cursor, module);
	}
#if defined(ANYPS5_KYTY)
	NoteWaitCause(key, program, module);
#endif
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
	prepared.plan = &program.resource_plan;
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
	module.plan = &program.resource_plan;
	AddedModule(key, program, module, spirv, plain_spirv, options, code, push_data_cursor);
	return &module;
}

#if defined(ANYPS5_KYTY)
namespace {

bool SpecializesComputeInBackground() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GENERIC_COMPUTE_SPECIALIZE");
		return value == nullptr || std::string_view(value) != "0";
	}();
	return on;
}

bool ShaderVariantLog() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_SHADER_VARIANT_LOG");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return on;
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
		    m_released_compute.contains(module.id)) {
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
	return ShaderRecompiler::IR::FindReadyComputeModule(program.resource_plan, states, exact_index, program.served_module,
	                                                    program.call_source != nullptr, resources, specialization,
	                                                    push_data_cursor, rematerialize, runtime, &probe);
}

ShaderModule* PipelineCache::ServeComputeVariant(Program& program, const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 uint32_t push_data_cursor, const ShaderModule* exact) {
	ShaderRecompiler::IR::ClearServeRefusal();
	t_compute_serve_miss = {};
	const auto& plan = program.resource_plan;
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

void PipelineCache::SpecializeComputeVariant(const ProgramKey& key, Program& program, const ShaderParams& params,
                                             const ShaderComputeInputInfo&                       input_info,
                                             const ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                             uint32_t push_data_cursor) {
	if (!SpecializesComputeInBackground() || program.call_source != nullptr || m_in_flight.contains(key) ||
	    program.Failed(specialization, push_data_cursor)) {
		return;
	}
	QueueCompile(key, params, input_info, push_data_cursor, &specialization, m_guest_traversal, false, m_lane_pairs, true);
	if (ShaderVariantLog()) {
		PipelineCacheLog("[kyty-variant] specialize stage=CS shader={:016x} natural={:016x} @{}", params.hash,
		                 ResourceShapeFingerprint(specialization),
		                 std::chrono::steady_clock::now().time_since_epoch().count());
	}
}

void PipelineCache::WidenComputeVariant(const ProgramKey& key, Program& program, const ShaderParams& params,
                                        const ShaderComputeInputInfo& input_info, uint32_t push_data_cursor,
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
	    !ShaderRecompiler::IR::WidenSpecialization(program.resource_plan, program.resources, program.specialization,
	                                               known, widened) ||
	    widened == program.specialization || program.Failed(widened, push_data_cursor) ||
	    !ShaderRecompiler::IR::AlignResources(program.resource_plan, program.resources, program.specialization,
	                                          widened, &aligned)) {
		return;
	}
	natural.emplace(std::move(program.specialization), std::move(program.resources));
	program.specialization = std::move(widened);
	program.resources      = std::move(aligned);
	if (ShaderVariantLog()) {
		PipelineCacheLog("[kyty-variant] widen stage=CS shader={:016x} natural={:016x} images={}/{} samplers={}/{} "
		                 "known={} @{}",
		                 params.hash, ResourceShapeFingerprint(natural->first), natural->first.images.size(),
		                 program.specialization.images.size(), natural->first.samplers.size(),
		                 program.specialization.samplers.size(), known.size(),
		                 std::chrono::steady_clock::now().time_since_epoch().count());
	}
	SpecializeComputeVariant(key, program, params, input_info, natural->first, push_data_cursor);
}

bool PipelineCache::FallbackComputeVariant(const ProgramKey& key, Program& program, const ShaderParams& params,
                                           const ShaderComputeInputInfo&           input_info,
                                           const ShaderRecompiler::IR::SrtRuntime& runtime, uint32_t push_data_cursor,
                                           std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization,
                                                                   ShaderRecompiler::IR::ResourceSnapshot>>* natural) {
	if (program.call_source != nullptr || !ShaderRecompiler::IR::GenericComputeVariants() ||
	    !ShaderRecompiler::IR::NeedsComputeFallback(program.resource_plan, program.specialization)) {
		return true;
	}
	if (natural == nullptr) {
		if (!SpecializesComputeInBackground()) return true;
		if (!m_in_flight.empty()) return false;
	}
	std::vector<const ShaderRecompiler::IR::ResourceSpecialization*> recorded;
	for (const auto& module: program.modules) {
		if (!module.shared_variant) recorded.push_back(&module.specialization);
	}
	recorded.push_back(&program.specialization);
	ShaderRecompiler::IR::ResourceSpecialization fallback;
	ShaderRecompiler::IR::ResourceSnapshot       resources;
	if (!ShaderRecompiler::IR::MaterializeFallbackResources(program.resource_plan, runtime, resources, fallback, recorded)) {
		program.fallback_shape = program.specialization;
		return true;
	}
	if (fallback == program.specialization || program.Failed(fallback, push_data_cursor)) {
		program.fallback_shape = fallback;
		return true;
	}
	const bool known = std::ranges::any_of(program.modules, [&](const ShaderModule& module) {
		const auto& layout = module.info.bindings;
		return !module.shared_variant && module.specialization == fallback &&
		       layout.push_data_start_dword ==
		           ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, layout.ShaderDataDwords());
	});
	if (known) {
		program.fallback_shape = fallback;
		return true;
	}
	const auto log = [&](const char* how) {
		if (!ShaderVariantLog()) return;
		PipelineCacheLog("[kyty-variant] fallback stage=CS shader={:016x} natural={:016x} images={}/{} run-time-tables={} {} @{}",
		                 params.hash,
		                 ResourceShapeFingerprint(natural != nullptr && natural->has_value() ? (*natural)->first
		                                                                                      : program.specialization),
		                 (natural != nullptr && natural->has_value() ? (*natural)->first : program.specialization).images.size(),
		                 (natural != nullptr && natural->has_value() ? program.specialization : fallback).images.size(),
		                 std::ranges::count_if((natural != nullptr && natural->has_value() ? program.specialization : fallback).images,
		                                       [](const ShaderRecompiler::IR::ResourceSpecialization::Image& image) {
			                                       return image.table_capacity == ShaderRecompiler::IR::RuntimeTableCapacity;
		                                       }),
		                 how,
		                 std::chrono::steady_clock::now().time_since_epoch().count());
	};
	if (natural != nullptr &&
	    (!SpecializesComputeInBackground() ||
	     (program.modules.empty() && ShaderRecompiler::IR::ComputeFallbackFirst(program.resource_plan, program.specialization)))) {
		natural->emplace(std::move(program.specialization), std::move(program.resources));
		program.specialization = std::move(fallback);
		program.resources      = std::move(resources);
		log("built");
		SpecializeComputeVariant(key, program, params, input_info, (*natural)->first, push_data_cursor);
		return true;
	}
	if (m_in_flight.contains(key)) return false;
	program.fallback_pending.reset();
	QueueCompile(key, params, input_info, push_data_cursor, &fallback, m_guest_traversal, false, m_lane_pairs, true);
	program.fallback_pending = fallback;
	log("queued");
	return true;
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
                                                           uint32_t& push_data_cursor) {
	m_runtime_buffers  = true;
	const auto* module = GetProgram(params, input_info, push_data_cursor);
	m_runtime_buffers  = false;
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetRuntimeSamplerProgram(const ShaderParams& params, InputInfo& input_info,
                                                            uint32_t& push_data_cursor) {
	m_runtime_samplers = true;
	const auto* module = GetProgram(params, input_info, push_data_cursor);
	m_runtime_samplers = false;
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              uint32_t& push_data_cursor, bool prefer_generic) {
	if (m_foreground_compile.Cancelled()) return nullptr;
	Common::SkipLog::Request(params.hash);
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
	runtime.runtime_stride = RuntimeStride(options.stage, params.hash);
	const ShaderKeySwitches switches {.lane_pairs       = m_lane_pairs,
	                                  .runtime_buffers  = m_runtime_buffers,
	                                  .runtime_samplers = m_runtime_samplers};
	SetShaderLookupKey(m_lookup_key, params, input_info, m_guest_traversal, switches);
	const bool runtime_buffers  = switches.runtime_buffers;
	const bool runtime_samplers = switches.runtime_samplers;
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		if (prefer_generic && !runtime_buffers && !runtime_samplers) {
			const auto found = FindGenericGraphicsProgram(m_program_cache, m_lookup_key);
			if (found != m_program_cache.end()) {
				auto& program = found->second;
				const auto* module = program.GenericModule(push_data_cursor);
				if (module && ShaderRecompiler::IR::MaterializeGenericGraphics(program.resource_plan, runtime,
				        program.resources, program.specialization, module->specialization)) {
					input_info.stage = {.module = module, .resources = &program.resources};
					module->info.bindings.AdvancePushData(push_data_cursor);
					return module;
				}
#if defined(ANYPS5_KYTY)
				NoteGenericServe(module != nullptr ? GenericServe::Unbound : GenericServe::NoModule, params.hash);
			} else {
				NoteGenericServe(GenericServe::NoModule, params.hash);
#endif
			}
		}
	}
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) {
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data_cursor);
		return &module;
	};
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
		auto& cached = entry->second;
		if (cached.skip_dispatch) {
			if (cached.serve_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor);
			Common::SkipLog::Fail(cached.skip_cause, params.hash);
			return nullptr;
		}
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
				materialized       = !source_changed && !cached.call_source->refresh_failed;
			}
			if (materialized) {
				failed = !ShaderRecompiler::IR::MaterializeResources(cached.resource_plan, runtime, cached.resources,
				                                                     cached.specialization);
			}
			LockPrograms();
			entry = m_program_cache.find(key);
			if (cached.call_source && cached.call_source->refresh_failed) {
				SkipCallExpansionFailure(params.hash, *cached.call_source);
				cached.skip_dispatch = true;
				cached.skip_cause    = Common::SkipLog::Cause::CallTables;
				return nullptr;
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
				SkipCallExpansionFailure(params.hash, *cached.call_source);
				cached.skip_dispatch = true;
				cached.skip_cause    = Common::SkipLog::Cause::CallTables;
				return nullptr;
			}
			runtime.call_words = cached.call_source->call_words;
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data_cursor, failed);
#if defined(ANYPS5_KYTY)
			specialized = !source_changed;
#endif
		} else {
			module = cached.FindModule<false>(runtime, push_data_cursor, failed);
#if defined(ANYPS5_KYTY)
			specialized = true;
#endif
		}
		if (failed) {
			skip_failure(cached.resource_plan);
			if (retry_runtime_buffers) return GetRuntimeBufferProgram(params, input_info, push_data_cursor);
			return retry_runtime_samplers ? GetRuntimeSamplerProgram(params, input_info, push_data_cursor) : nullptr;
		}
#if defined(ANYPS5_KYTY)
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			const bool generic = specialized && !m_queue_only && ShaderRecompiler::IR::GenericComputeVariants();
			if (cached.fallback_pending && !m_in_flight.contains(entry->first)) cached.fallback_pending.reset();
			if (generic && cached.fallback_known && !cached.fallback_pending && cached.fallback_shape &&
			    ShaderRecompiler::IR::FallbackRoomExceeded(cached.resource_plan, *cached.fallback_shape, cached.specialization)) {
				cached.fallback_known = false;
				cached.fallback_wait  = 0;
			}
			if (generic && !cached.fallback_known) {
				if (cached.fallback_wait != 0u) {
					--cached.fallback_wait;
				} else if (FallbackComputeVariant(entry->first, cached, params, input_info, runtime, push_data_cursor, nullptr)) {
					cached.fallback_known = true;
				} else {
					cached.fallback_wait = 64u;
				}
			}
			if (generic && module != nullptr && !ComputePipelineReady(*module)) {
				if (auto* served = ServeComputeVariant(cached, runtime, push_data_cursor, module)) {
					if (SpecializesComputeInBackground() && !CanCoverEmptyComputePipeline(*module, *served)) {
						CreateComputePipelineAhead(*module);
					}
					return bind(*served);
				}
			} else if (generic && module == nullptr) {
				if (auto* served = ServeComputeVariant(cached, runtime, push_data_cursor, nullptr)) {
					if (served->linked_prepared ||
					    !ShaderRecompiler::IR::PopulatedBuffersCoverEmptySpecialization(
					        cached.resource_plan, cached.specialization, served->specialization)) {
						SpecializeComputeVariant(entry->first, cached, params, input_info, cached.specialization,
						                         push_data_cursor);
					}
					return bind(*served);
				}
			}
		}
#endif
		if (module != nullptr) return bind(*module);
#if defined(ANYPS5_KYTY)
		if (specialized && !cached.failed_variants.empty() &&
		    cached.Failed(cached.specialization, push_data_cursor)) {
			Common::SkipLog::Fail(Common::SkipLog::Cause::FailedVariant, params.hash);
			return nullptr;
		}
#endif
	}
#if defined(ANYPS5_KYTY)
	struct TranslateScope {
		uint64_t                              hash;
		const bool&                           retry_buffers;
		const bool&                           retry_samplers;
		std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
		~TranslateScope() {
			static const auto threshold = std::chrono::milliseconds([] {
				const char* value = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
				return value != nullptr ? std::strtoll(value, nullptr, 10) : 100;
			}());
			const auto now   = std::chrono::steady_clock::now();
			auto       cause = TakeAddedCause();
			if (cause.empty() && (retry_samplers || retry_buffers)) {
				cause = retry_samplers ? " cause=other-key:rs" : " cause=other-key:rb";
			}
			if (now - started >= threshold) {
				PipelineCacheLog("[kyty-gpl] translate {:.3f} s 0x{:016x}{} @{}",
				                 std::chrono::duration<double>(now - started).count(), hash, cause,
				                 now.time_since_epoch().count());
			}
		}
	} const translate_scope {params.hash, retry_runtime_buffers, retry_runtime_samplers};
	(void)TakeAddedCause();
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
	std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization, ShaderRecompiler::IR::ResourceSnapshot>>
	           natural;
	const auto build = [&]() KYTY_REQUIRES(m_program_lock) -> const ShaderModule* {
#endif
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
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (current->HasCalls()) {
			if (entry == m_program_cache.end()) {
				ShaderRecompiler::RefreshShaderSource(*current, runtime);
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
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		if (!ShaderRecompiler::IR::MaterializeResources(program.resource_plan, runtime,
		                                                program.resources, program.specialization)) {
			return skip_failure(program.resource_plan);
		}
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data_cursor, failed)) {
			return bind(*module);
		}
		if (failed) return skip_failure(entry->second.resource_plan);
	}
#if defined(ANYPS5_KYTY)
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		if (const auto* prepared = RestoreLinkedModule(entry->first, entry->second, options, params.code, push_data_cursor)) {
			return bind(*prepared);
		}
	}
	entry->second.PromoteEmptyBuffers(entry->second.resources, entry->second.specialization, push_data_cursor);
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		FallbackComputeVariant(entry->first, entry->second, params, input_info, runtime, push_data_cursor, &natural);
		if (!natural) WidenComputeVariant(entry->first, entry->second, params, input_info, push_data_cursor, natural);
	}
#endif
	const auto* module = CompileModule(entry->second, entry->first, options, std::move(translated),
	                                   push_data_cursor, params.code);
	if (module == nullptr) Common::SkipLog::Fail(Common::SkipLog::Cause::ModuleNotBuilt, params.hash);
	return module != nullptr ? bind(*module) : nullptr;
#if defined(ANYPS5_KYTY)
	};
	const ShaderModule* built = nullptr;
	if (Common::Fallback::Run("draw or dispatch skipped: the shader recompiler stopped",
	                          "PipelineCache::GetProgram", params.hash, 0,
	                          [&]() KYTY_NO_THREAD_SAFETY_ANALYSIS { built = build(); })) {
		if (retry_runtime_buffers) return GetRuntimeBufferProgram(params, input_info, push_data_cursor);
		if (retry_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor);
		return built;
	}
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
			Common::SkipLog::Fail(Common::SkipLog::Cause::RecompilerStopped, params.hash);
			program.NoteFailed(push_data_cursor);
		}
		program.serve_runtime_samplers = serve_runtime_samplers;
		if (program.modules.empty() && !m_in_flight.contains(found->first)) {
			program.skip_dispatch = true;
			program.skip_cause    = Common::SkipLog::Cause::RecompilerStopped;
		}
		if (serve_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor);
	} else {
		m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch          = true,
		                                               .serve_runtime_samplers = serve_runtime_samplers,
		                                               .skip_cause             = Common::SkipLog::Cause::RecompilerStopped});
		if (serve_runtime_samplers) return GetRuntimeSamplerProgram(params, input_info, push_data_cursor);
	}
	return nullptr;
#endif
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store, bool compile_compute_pipelines,
                             size_t large_manifest_workers, size_t manifest_workers)
    : m_graphics(graphics), m_image_heap(image_heap), m_compile_compute_pipelines(compile_compute_pipelines),
      m_large_manifest_workers(large_manifest_workers), m_manifest_workers(manifest_workers),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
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
	for (uint32_t i = 0; i < CompileWorkers; i++) {
		m_workers.emplace_back([this](const std::stop_token& stop) { CompileWorker(stop); });
	}
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) {
		const auto& chain = PipelineChainThreads();
		for (uint32_t i = 0; i < chain.threads; i++) {
			m_chain_threads.emplace_back([this, i] { ChainWorker(i); });
		}
		if (chain.capped) {
			PipelineCacheLog("[kyty-gpl] KYTY_PIPELINE_CHAIN_THREADS={} is above {}: {} pipeline chain threads run",
			                 chain.requested, MaxPipelineChainThreads, chain.threads);
		}
		PipelineCacheLog("[kyty-gpl] pipeline chains on: {} threads", m_chain_threads.size());
	}
#endif
	if (Config::AsyncPipelinesEnabled()) {
		constexpr uint32_t AsyncThreads = 3;
		for (uint32_t i = 0; i < AsyncThreads; i++) {
			m_async_threads.emplace_back([this](const std::stop_token& stop) { AsyncPipelineWorker(stop); });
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

void PipelineCache::CancelCompileWaitsOn(std::stop_token stop) {
	m_cancel_on_stop.emplace(std::move(stop), std::function<void()>([this] { CancelCompileWaits(); }));
}

PipelineCache::~PipelineCache() {
	m_walker_warmer.reset();
	LogSrtWalkers("at the end of the session");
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
	if (m_libraries != nullptr) {
		m_libraries->Stop();
		for (const auto& optimized: m_libraries->TakeOptimized()) {
			MemoryTelemetry::Destroy(m_graphics.device, optimized.pipeline);
		}
	}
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
		m_driver_cache_path = DriverCachePath(title_id, DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties(), SplitDescriptorSets(m_graphics)));
		if (m_graphics.compute_pipeline_binaries && !Config::GraphicsDebugDumpEnabled()) {
			m_graphics.compute_pipeline_binary_directory =
			    PipelineCacheDirectory() / (PipelineCacheTitleStem(title_id) + ".compute-v1");
			PipelineCacheLog("Vulkan compute pipeline binaries: {}",
			                 Common::PathToString(m_graphics.compute_pipeline_binary_directory));
		}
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
		m_store.Post([this] { WriteDriverCache(true); });
	}
}

void PipelineCache::Save() {
	m_driver_cache_timer = {};
	m_store.Finish();
	bool dirty = false;
	{
		std::lock_guard lock(m_driver_cache_mutex);
		dirty = std::exchange(m_driver_cache_dirty, false);
	}
	if (dirty) {
		WriteDriverCache(false);
	}
}

void PipelineCache::WriteDriverCache(bool checkpoint) {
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
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	const auto written = DriverCacheFile::Write(m_driver_cache_path,
	                                            DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties(), SplitDescriptorSets(m_graphics)),
	                                            std::span<const uint8_t>(payload.get(), size));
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
	const ShaderGuestReaderScope reader(ahead != nullptr ? ReadAheadShaderState
	                                   : !t_ahead_guest_writes.writes.empty() ? ReadOrderedShaderState : nullptr,
	                                    ahead != nullptr ? &ahead->reads : nullptr);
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
	const ProgramLockMaybe lock(m_program_lock, ahead == nullptr || !t_ahead_unlocked);
	if (ahead != nullptr) {
#if defined(ANYPS5_KYTY)
		t_ahead_missing             = false;
#endif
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
			return false;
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
		return true;
	}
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

template <typename InputInfo>
const ShaderModule* PipelineCache::GetAhead(const ShaderParams& params, InputInfo& input_info,
                                            uint32_t& push_data_cursor, ProgramResolution& ahead) {
	thread_local ProgramKey key;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		key.stage = input_info.logical_stage;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		key.stage = ShaderType::Pixel;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		key.stage = ShaderType::Compute;
	}
	key.hash            = params.hash;
	key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, key.static_state);
	const bool unlocked = t_ahead_unlocked;
	Program*   program  = nullptr;
	const ShaderModule* generic = nullptr;
	{
		const ProgramLockMaybe lock(m_program_lock, unlocked);
		auto entry = m_program_cache.end();
		if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			entry = FindGenericGraphicsProgram(m_program_cache, key);
			if (entry != m_program_cache.end()) generic = entry->second.GenericModule(push_data_cursor);
		}
		if (!generic) entry = m_program_cache.find(key);
#if defined(ANYPS5_KYTY)
		if (ahead.translate_only) {
			if (ahead.reads.Failed()) {
				m_submit_ahead.refused.fetch_add(1, std::memory_order_relaxed);
			} else if (entry != m_program_cache.end() || m_in_flight.contains(key)) {
				m_submit_ahead.known.fetch_add(1, std::memory_order_relaxed);
			} else if (m_speculative_failed_programs.contains(key)) {
				m_submit_ahead.refused.fetch_add(1, std::memory_order_relaxed);
			} else {
				QueueCompile(key, params, input_info, push_data_cursor, nullptr, false, true);
				NoteSubmitAheadRequest(key);
			}
			return nullptr;
		}
		NoteSubmitAheadLookup(key, entry != m_program_cache.end() ? &entry->second : nullptr);
#endif
		if (entry == m_program_cache.end() && ahead.stages != ProgramResolution::MaxStages) {
#if defined(ANYPS5_KYTY)
			if (!m_speculative_failed_programs.contains(key)) {
				QueueCompile(key, params, input_info, push_data_cursor, nullptr, false, true);
			} else {
				m_speculative_skipped.fetch_add(1, std::memory_order_relaxed);
			}
			t_ahead_missing = true;
#else
			QueueCompile(key, params, input_info, push_data_cursor, nullptr);
#endif
		}
		const auto refusal =
		    entry == m_program_cache.end()                ? AheadRefusal::Compiling
		    : ahead.stages == ProgramResolution::MaxStages || entry->second.skip_dispatch ? AheadRefusal::Shape
		    : entry->second.call_source                   ? AheadRefusal::Calls
		    : std::ranges::any_of(entry->second.modules,
		                          [](const ShaderModule& module) { return module.info.info.uses_image_heap; })
		        ? AheadRefusal::ImageHeap
		        : AheadRefusal::None;
		if (refusal != AheadRefusal::None) {
			ahead.reads.Fail(refusal);
			return nullptr;
		}
		program = &entry->second;
	}
	const auto stage_index    = ahead.stages++;
	auto&      resources      = ahead.resources[stage_index];
	auto&      specialization = ahead.specializations[stage_index];
	ahead.plans[stage_index] = &program->resource_plan;
	ahead.reads.SetStage(stage_index, generic ? nullptr : &program->resource_plan);
	const auto pending_write = t_ahead_guest_writes.writes.empty() ? nullptr : AheadPendingWrite;
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = std::span(params.user_data).first(params.user_data_count),
	    .shader_base                = params.Base(),
	    .userdata                   = &ahead.reads,
	    .read_specialization_memory = ReadAheadStrict,
	    .record_load                = RecordAheadLoad,
	    .record_loads               = RecordAheadLoads,
	    .gpu_produced               = AheadGpuProduced,
	    .pending_write              = pending_write,
	};
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts      = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	runtime.runtime_stride = RuntimeStride(key.stage, params.hash);
	t_ahead_unread_load = false;
	t_ahead_unknown_write = false;
#if defined(ANYPS5_KYTY)
	runtime.defer_flat_loads  = true;
	runtime.note_around_loads = true;
	ShaderRecompiler::IR::SrtDeferredLoadsOfThread().clear();
	ShaderRecompiler::IR::SrtAroundLoadsOfThread().clear();
#endif
	const bool materialized = generic
	    ? ShaderRecompiler::IR::MaterializeGenericGraphics(program->resource_plan, runtime, resources,
	                                                       specialization, generic->specialization)
	    : ShaderRecompiler::IR::MaterializeResources(program->resource_plan, runtime, resources, specialization);
	if (!materialized || t_ahead_unknown_write) {
		ahead.reads.Fail(AheadRefusal::Materialize);
		return nullptr;
	}
#if defined(ANYPS5_KYTY)
	if (!ShaderRecompiler::IR::SrtDeferredLoadsOfThread().empty()) {
		ahead.reads.NoteDeferredLoads(ShaderRecompiler::IR::SrtDeferredLoadsOfThread());
	}
	ahead.reads.NoteAroundLoads(ShaderRecompiler::IR::SrtAroundLoadsOfThread());
#endif
	NoteAheadWrites(program->resource_plan, resources);
	if (generic) {
		input_info.stage = {.module = generic, .resources = &resources};
		generic->info.bindings.AdvancePushData(push_data_cursor);
		return generic;
	}
	const auto matches = [&](const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		return layout.push_data_start_dword ==
		           ShaderRecompiler::IR::PushData::StartFor(push_data_cursor,
		                                                    layout.ShaderDataDwords()) &&
		       candidate.specialization == specialization;
	};
	const ProgramLockMaybe lock(m_program_lock, unlocked);
	auto&                  modules = program->modules;
	auto&                  last    = program->last_module[1];
	auto                   module  = last < modules.size() && matches(modules[last])
	                    ? modules.begin() + static_cast<std::ptrdiff_t>(last)
	                    : std::ranges::find_if(modules, matches);
#if defined(ANYPS5_KYTY)
	if (module == modules.end() && program->ShareModule(specialization, resources, push_data_cursor, false)) {
		module = modules.end() - 1;
	}
	if (module != modules.end() && module->info.info.uses_image_heap) {
		ahead.reads.Fail(AheadRefusal::ImageHeap);
		return nullptr;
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
#if defined(ANYPS5_KYTY)
		if (!program->failed_variants.empty() && program->Failed(specialization, push_data_cursor)) {
			ahead.reads.Fail(AheadRefusal::Variant);
			return nullptr;
		}
#endif
		const bool queued = t_ahead_unread_load || !ahead.reads.MayHaveReadGpuWrites();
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
	last = static_cast<size_t>(module - modules.begin());
	input_info.stage = {.module = &*module, .resources = &resources};
	module->info.bindings.AdvancePushData(push_data_cursor);
	return &*module;
}

struct PipelineCache::CompileJob {
	std::stop_source                                            admission_stop;
	std::vector<uint32_t>                                       code;
	std::vector<uint32_t>                                       back_code;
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
                                 bool guest_traversal, bool speculative, bool lane_pairs, bool own_source) {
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
	if (own_source) {
		job->code.assign(params.code.begin(), params.code.end());
		job->back_code.assign(params.back_code.begin(), params.back_code.end());
		job->params.code = job->code;
		job->params.back_code = job->back_code;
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
#if defined(ANYPS5_KYTY)
	if (const auto program = m_program_cache.find(key);
	    program != m_program_cache.end() && program->second.fallback_pending && !program->second.modules.empty()) {
		return false;
	}
#endif
	if (pending->second) {
		pending->second->request_stop();
#if defined(ANYPS5_KYTY)
		NoteSubmitAheadDone(key, nullptr);
		if (const auto program = m_program_cache.find(key);
		    program != m_program_cache.end() && program->second.fallback_pending) {
			program->second.fallback_pending.reset();
			program->second.fallback_known = false;
		}
#endif
		m_in_flight.erase(pending);
		return false;
	}
	const auto copy = key;
	for (;;) {
		UnlockPrograms();
		GuestGpu::RunUrgentCommandsWhileWaiting();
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
	if (const auto waiting = m_program_cache.find(job.key); waiting != m_program_cache.end() &&
	                                                         waiting->second.fallback_pending && job.specialization &&
	                                                         *job.specialization == *waiting->second.fallback_pending) {
		if (module) {
			waiting->second.fallback_shape = std::move(waiting->second.fallback_pending);
		} else {
			const auto code = waiting->second.FunctionCode();
			waiting->second.failed_variants.push_back({.specialization   = *job.specialization,
			                                           .push_data_cursor = job.push_data_cursor,
			                                           .function_code    = {code.begin(), code.end()}});
			waiting->second.fallback_known = false;
		}
		waiting->second.fallback_pending.reset();
	}
#endif
	if (module) {
		auto entry = m_program_cache.find(job.key);
		if (entry == m_program_cache.end()) {
			entry = m_program_cache.try_emplace(job.key, Program {.resource_plan = std::move(*plan)})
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
			added.plan  = &entry->second.resource_plan;
			AddedModule(job.key, entry->second, added, spirv, plain_spirv, options, job.params.code,
			            job.push_data_cursor);
			if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
				CreateComputePipelineAhead(added);
			}
		}
	} else if (job.guest_traversal && plan) {
#if defined(ANYPS5_KYTY)
		finished = &m_program_cache.try_emplace(job.key, Program {.resource_plan = std::move(*plan)}).first->second;
#else
		m_program_cache.try_emplace(job.key, Program {.resource_plan = std::move(*plan)});
#endif
	}
#if defined(ANYPS5_KYTY)
	NoteSubmitAheadDone(job.key, finished);
#endif
	m_in_flight.erase(job.key);
	UnlockPrograms();
}

void PipelineCache::CompileWorker(const std::stop_token& stop) {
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

void PipelineCache::StopWorkers() {
	{
		std::lock_guard lock(m_job_mutex);
		m_stopping = true;
	}
	m_job_available.notify_all();
	m_workers.clear();
}

#if defined(ANYPS5_KYTY)
void PipelineCache::QueueChain(std::unique_ptr<ChainJob>&& job) {
	thread_local std::vector<uint32_t>       words;
	thread_local std::array<uint64_t, 4096> seen {};
	uint64_t hash = XXH3_64bits(&job->params, sizeof(job->params));
	BuildStageStaticKey(job->pixel_info, words);
	hash = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint32_t), hash ^ job->pixel_params.hash);
	for (uint32_t i = 0; i < job->vertex_count; i++) {
		BuildStageStaticKey(job->vertex_info[i], words);
		hash = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint32_t), hash ^ job->vertex_params[i].hash);
	}
	hash |= 1u;
	auto& entry = seen[hash & (seen.size() - 1u)];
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

void PipelineCache::StopChains() {
	{
		std::lock_guard lock(m_chain_mutex);
		m_chain_stopping = true;
		m_chain_jobs.clear();
	}
	m_chain_available.notify_all();
	m_chain_threads.clear();
}

void PipelineCache::ChainWorker(uint32_t index) {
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
			if (!ShaderRecompiler::IR::MaterializeResources(program->resource_plan, runtime, resources,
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
			    program->ShareModule(specialization, resources, push_data_cursor, false)) {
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
bool PipelineCache::TakeQueuedAsyncPipeline(Matches&& matches) {
	for (auto* jobs: {&m_async_jobs, &m_async_sibling_jobs}) {
		const auto job = std::ranges::find_if(*jobs, matches);
		if (job != jobs->end()) {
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

bool PipelineCache::WaitGraphicsPipeline(std::unique_lock<std::mutex>& lock, const GraphicsPipelineKey& key,
                                         std::optional<std::chrono::steady_clock::time_point> until) {
	const auto finished = [&] { return m_foreground_compile.Cancelled() || m_async_stopping || !m_async_pending_graphics.contains(key); };
	if (!until) {
		m_async_finished.wait(lock, finished);
		return true;
	}
	return m_async_finished.wait_until(lock, *until, finished);
}

void PipelineCache::StopAsyncPipelines() {
	{
		std::lock_guard lock(m_async_mutex);
		m_async_stopping = true;
		m_async_jobs.clear();
		m_async_sibling_jobs.clear();
	}
	m_async_available.notify_all();
	m_async_finished.notify_all();
	m_async_threads.clear();
}

void PipelineCache::AsyncPipelineWorker(const std::stop_token& stop) {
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
			cache_hit = (job.module->linked_prepared || CanUseComputeBinaries(m_graphics, *job.module)) &&
			            FindComputePipeline(m_graphics, pipeline, *job.module, m_driver_cache);
			reused    = cache_hit;
		} else {
			cache_hit = CreateGraphicsPipelineNow(pipeline, job.key, job.stages, false);
			if (!cache_hit) pipeline.native_bindings = job.native;
		}
#endif
		if (!cache_hit) {
			const auto ticket = AdmitWorker(stop, words, true);
			if (!ticket) return;
			if (job.compute) {
#if defined(ANYPS5_KYTY)
				CreatePipelineInternal(m_graphics, pipeline, *job.module, m_driver_cache,
				                       ComputePipelineCacheMode::KnownMiss);
#else
				CreatePipelineInternal(m_graphics, pipeline, *job.module, m_driver_cache);
#endif
			} else {
#if defined(ANYPS5_KYTY)
				if (!CreateGraphicsPipelineFast(pipeline, job.key, job.stages))
#endif
					CreatePipelineInternal(m_graphics, pipeline, job.key, job.stages, m_driver_cache);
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
	vk::PhysicalDeviceVulkan12Properties heap_limits {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &heap_limits;
	graphics.physical_device.getProperties2(&properties);
	return {.plain                = graphics.GetPhysicalDeviceProperties().limits,
	        .heap_images          = ShaderRecompiler::IR::ImageHeapCapacity,
	        .heap_set_images      = heap_limits.maxDescriptorSetUpdateAfterBindSampledImages,
	        .heap_stage_images    = heap_limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	        .heap_stage_resources = heap_limits.maxPerStageUpdateAfterBindResources,
	        .runtime_table_images = graphics.runtime_table_limit};
}

SampledDescriptorDemand SampledDescriptorDemandOf(std::span<const ShaderModule* const> stages) {
	using namespace ShaderRecompiler::IR;
	SampledDescriptorDemand demand;
	for (const auto* stage: stages) {
		if (stage == nullptr) continue;
		const auto& bindings = stage->info.bindings;
		const uint64_t samplers = bindings.descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Samplers)];
		uint64_t images = 0, resources = 0;
		for (auto mask = bindings.descriptor_mask; mask != 0; mask &= mask - 1u) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<DescriptorBindingKind>(index);
			if (kind != DescriptorBindingKind::Samplers) resources += bindings.descriptor_counts[index];
			if (ImageBindingResourceClass(kind) == ImageResourceClass::Sampled) images += bindings.descriptor_counts[index];
		}
		if (demand.shader_hash == 0 || images > demand.stage_sampled_images) demand.shader_hash = stage->info.shader_hash;
		demand.samplers += samplers;
		demand.sampled_images += images;
		demand.stage_samplers       = std::max(demand.stage_samplers, samplers);
		demand.stage_sampled_images = std::max(demand.stage_sampled_images, images);
		demand.stage_resources      = std::max(demand.stage_resources, resources);
		demand.heap                 = demand.heap || stage->info.info.uses_image_heap;
		demand.runtime_tables       = demand.runtime_tables || bindings.UsesRuntimeTables();
	}
	return demand;
}

std::optional<SampledDescriptorOverrun> SampledDescriptorsOverrun(const SampledDescriptorDemand& demand,
                                                                  const SampledDescriptorLimits& limits) {
	const auto& plain = limits.plain;
	const auto  heap   = demand.heap ? limits.heap_images : 0u;
	const auto  tables = demand.runtime_tables ? limits.runtime_table_images : 0u;
	const struct {
		bool        samplers;
		const char* limit;
		uint64_t    needed;
		uint64_t    allowed;
		bool        applies;
	} checks[] = {
	    {true, "samplers per stage", demand.stage_samplers, plain.maxPerStageDescriptorSamplers, true},
	    {true, "samplers per set", demand.samplers, plain.maxDescriptorSetSamplers, true},
	    {false, "run-time image tables, which the device does not provide", 1u, limits.runtime_table_images != 0u ? 1u : 0u,
	     demand.runtime_tables},
	    {false, "sampled images per stage", demand.stage_sampled_images + tables, plain.maxPerStageDescriptorSampledImages, true},
	    {false, "sampled images per set", demand.sampled_images + tables, plain.maxDescriptorSetSampledImages, true},
	    {false, "resources per stage", demand.stage_resources + tables, plain.maxPerStageResources, true},
	    {false, "sampled images per pipeline layout with update after bind next to the image heap",
	     demand.sampled_images + tables + heap, limits.heap_set_images, demand.heap},
	    {false, "sampled images per stage with update after bind next to the image heap",
	     demand.stage_sampled_images + tables + heap, limits.heap_stage_images, demand.heap},
	    {false, "resources per stage with update after bind next to the image heap", demand.stage_resources + tables + heap,
	     limits.heap_stage_resources, demand.heap},
	};
	for (const auto& check: checks) {
		if (check.applies && check.needed > check.allowed) {
			return SampledDescriptorOverrun {.samplers    = check.samplers,
			                                 .limit       = check.limit,
			                                 .shader_hash = demand.shader_hash,
			                                 .total       = check.needed,
			                                 .allowed     = check.allowed};
		}
	}
	return std::nullopt;
}

std::optional<SampledDescriptorOverrun> SampledDescriptorsOverrun(std::span<const ShaderModule* const> stages,
                                                                  const SampledDescriptorLimits&       limits) {
	return SampledDescriptorsOverrun(SampledDescriptorDemandOf(stages), limits);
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
	{
		std::lock_guard lock(m_async_mutex);
		if (m_async_ready_compute.contains(module.id) ||
#if defined(ANYPS5_KYTY)
		    m_installed_compute_ready.contains(module.id) ||
#endif
		    (m_manifest_warm && m_claimed_compute.contains(module.id)) ||
		    !m_async_pending_compute.insert(module.id).second) {
			return;
		}
		ClaimComputePipeline(module.id);
		m_async_jobs.push_front({.compute = true, .module = &module});
	}
	m_async_available.notify_one();
#if defined(ANYPS5_KYTY)
	LogComputeDispatchOrigin(module, "ahead");
#endif
}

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
	uint32_t push_data_cursor =
	    input_info.dispatch_indirect_threads ? ShaderRecompiler::IR::PushData::NoStart : 0u;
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
	uint32_t push_data_cursor =
	    input_info.dispatch_indirect_threads ? ShaderRecompiler::IR::PushData::NoStart : 0u;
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
	return t_execute_scheduler != nullptr && AheadPendingWrite(address, value);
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
	uint32_t push_data_cursor =
	    input_info.dispatch_indirect_threads ? ShaderRecompiler::IR::PushData::NoStart : 0u;
#if defined(ANYPS5_KYTY)
	if (!t_ahead_unlocked && ProgramLock::Narrow()) {
		SyncAheadWrites(AheadWritesSequence());
	}
#endif
#if defined(ANYPS5_KYTY)
	const ShaderModule* module = nullptr;
	{
		const ProgramLockMaybe lock(m_program_lock, !t_ahead_unlocked);
		module = ForDispatchQueue(GetAhead(params, input_info, push_data_cursor, ahead), input_info);
	}
	if (module != nullptr) {
		RequestComputePipelineAhead(*module);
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
	if (m_render != nullptr && m_render->GetOcclusionQueries().Counting()) {
		return AsyncDraw::Occlusion;
	}
	return SmallColorTargetDraw(command.GetRegisters()) ? AsyncDraw::SmallTarget : AsyncDraw::Off;
}

bool PipelineCache::LiveTargets(const DrawTargets& targets) const {
	if (m_render == nullptr) {
		return false;
	}
	const auto frame = m_render->FlipNumber();
	const auto drawn = [&](ImageId id) {
		const auto& stamps = m_render->GetTextureCache().GetImage(id).target_frames;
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
                                                            bool                   native_bindings, bool ready_only) {
	KYTY_FRAME_STAGE(PipelineLookup);
	if (m_foreground_compile.Cancelled()) return nullptr;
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
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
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
		const bool reused = CreateGraphicsPipelineNow(created, key, stages, false);
		NoteReleasedReuse(reused, "graphics", GraphicsPipelineKeyHash {}(key));
		if (reused) {
			created.stored           = true;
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
			if (m_foreground_compile.Cancelled()) return nullptr;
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
				if (!m_async_stopping && m_async_pending_graphics.contains(key) && WantManifestGraphics(key)) {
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
				QueueAsyncPipeline({.key = key, .stages = stages});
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
			if (TakeQueuedAsyncPipeline([&](const AsyncPipelineJob& job) {
				    return !job.compute && !job.native && job.key == key;
			    })) {
				m_async_pending_graphics.erase(key);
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
		ForegroundPipeline created;
		created.pipeline.native_bindings = native;
#if defined(ANYPS5_KYTY)
		PipelineRouteNote() = nullptr;
		if (!CreateGraphicsPipelineFast(created.pipeline, key, stages))
#endif
			CreatePipelineInternal(m_graphics, created.pipeline, key, stages, m_driver_cache);
#if defined(ANYPS5_KYTY)
		created.route = PipelineRouteNote();
#endif
		return created;
	});
	if (!compiled) return false;
#if defined(ANYPS5_KYTY)
	PipelineRouteNote() = compiled->route;
#endif
	pipeline = std::move(compiled->pipeline);
	return true;
}

#if defined(ANYPS5_KYTY)
bool PipelineCache::CreateGraphicsPipelineNow(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                              const std::array<const ShaderModule*, 4>& stages, bool allow_link) {
	const bool cached = m_graphics.pipeline_cache_lookup_enabled && m_driver_cache != nullptr;
	const bool linked = allow_link && m_libraries != nullptr && PipelineLibraries::Eligible(stages);
	if (!cached && !linked) {
		return false;
	}
	CreateGraphicsPipelineLayout(m_graphics, pipeline, key, stages);
	if (cached && CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache,
	                                          vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
	                                          pipeline.pipeline) == vk::Result::eSuccess &&
	    pipeline.pipeline) {
		return true;
	}
	if (linked && m_libraries->Link(pipeline, key, stages, true)) {
		m_libraries->QueueOptimized(pipeline, key, stages);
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
	if (m_libraries == nullptr) {
		route = "whole";
		return false;
	}
	if (!PipelineLibraries::Eligible(stages)) {
		route = "whole-no-pixel";
		return false;
	}
	CreateGraphicsPipelineLayout(m_graphics, pipeline, key, stages);
	if (m_graphics.pipeline_cache_lookup_enabled && m_driver_cache != nullptr) {
		vk::Pipeline cached = nullptr;
		if (CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache,
		                                vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
		                                cached) == vk::Result::eSuccess &&
		    cached) {
			pipeline.pipeline = cached;
			route             = "driver-cache";
			return true;
		}
	}
	if (m_libraries->Link(pipeline, key, stages)) {
		m_libraries->QueueOptimized(pipeline, key, stages);
		return true;
	}
	route = "whole-failed-link";
	const auto result = CreateGraphicsPipelineWhole(m_graphics, pipeline, key, stages, m_driver_cache, {},
	                                                pipeline.pipeline);
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, vs 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), stages[0]->info.shader_hash, stages[3]->info.shader_hash);
	}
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
		made = CreateGraphicsPipelineNow(created, key, stages, false);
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
		linked = m_libraries->Link(created, key, stages, true);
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
	std::erase_if(m_optimized_deferred, [&](const OptimizedGraphicsPipeline& optimized) {
		auto&      pipelines = optimized.native ? m_native_graphics_pipelines : m_graphics_pipelines;
		const auto found     = pipelines.find(optimized.key);
		if (found == pipelines.end()) {
			return false;
		}
		m_retired_pipelines.push_back(found->second.pipeline);
		found->second.pipeline = optimized.pipeline;
		return true;
	});
	m_optimized_scanned = m_graphics_pipelines.size() + m_native_graphics_pipelines.size();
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
	thread_local std::array<uint64_t, 4096> prepared {};
	const auto hash  = XXH3_64bits(&seen, sizeof(seen)) | 1u;
	auto&      entry = prepared[hash & (prepared.size() - 1u)];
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
		if (&program.resource_plan != module.plan || program.call_source || program.served_module >= program.modules.size()) continue;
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
	if (m_foreground_compile.Cancelled()) return nullptr;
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
		if (m_released_compute.contains(module.id)) {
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

	if (m_foreground_compile.Cancelled()) return nullptr;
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
	if (m_async_handoff) {
		std::unique_lock lock(m_async_mutex);
		for (;;) {
			if (m_foreground_compile.Cancelled()) return nullptr;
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
			if (TakeQueuedAsyncPipeline([&](const AsyncPipelineJob& job) {
				    return job.compute && job.module->id == module.id;
			    })) {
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
			m_async_finished.wait(lock, [&] {
				return m_foreground_compile.Cancelled() || m_async_stopping || !m_async_pending_compute.contains(module.id);
			});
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
			pipeline.stored = true;
			NoteInstalledComputeReady(module.id, pipeline);
			NoteUse(pipeline, stages);
			return &pipeline;
		}
	}
	if ((module.linked_prepared || CanUseComputeBinaries(m_graphics, module)) &&
	    FindComputePipeline(m_graphics, pipeline, module, m_driver_cache)) {
		NoteInstalledComputeReady(module.id, pipeline);
		NoteUse(pipeline, stages);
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
			ForegroundPipeline created;
#if defined(ANYPS5_KYTY)
			CreatePipelineInternal(m_graphics, created.pipeline, module, m_driver_cache, ComputePipelineCacheMode::KnownMiss);
#else
			CreatePipelineInternal(m_graphics, created.pipeline, module, m_driver_cache);
#endif
			return created;
		});
		if (!compiled) return nullptr;
		pipeline = std::move(compiled->pipeline);
	}
#if defined(ANYPS5_KYTY)
	NoteInstalledComputeReady(module.id, pipeline);
#endif
	NoteCreatedPipeline(started);
	NoteUse(pipeline, stages);

	return &pipeline;
}
}
