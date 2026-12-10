#include "common/assert.h"
#include "common/common.h"
#include "common/frameProfile.h"
#if defined(ANYPS5_KYTY)
#include "common/logging/log.h"
#endif
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/binaryCaptureGate.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#endif
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <bit>
#include <cinttypes>
#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <xxhash.h>
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <process.h>
#else
#include <unistd.h>
#endif
#endif
#include <fmt/format.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

struct DriverCreation {
	bool        active = false;
	const char* names[4] {};
	uint64_t    hashes[4] {};
	uint64_t    words = 0;
	uint64_t    module = 0;
};

thread_local DriverCreation t_driver_creation;
thread_local bool           t_driver_cache_written  = false;
thread_local bool           t_pipeline_binary_saved = false;

constexpr size_t                                   MaxDriverCreations = 64;
std::array<std::atomic<int64_t>, MaxDriverCreations> g_driver_creations {};

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

class ScopedDriverCreation {
public:
	ScopedDriverCreation(const std::array<const char*, 4>& names,
	                     const std::array<uint64_t, 4>&    hashes) {
		t_driver_creation.active = true;
		t_driver_creation.words  = 0;
		for (size_t i = 0; i < 4; i++) {
			t_driver_creation.names[i]  = names[i];
			t_driver_creation.hashes[i] = hashes[i];
		}
		const int64_t now = SteadyNs();
		for (size_t i = 0; i < MaxDriverCreations; i++) {
			int64_t free = 0;
			if (g_driver_creations[i].compare_exchange_strong(free, now, std::memory_order_acq_rel)) {
				m_slot = static_cast<int>(i);
				break;
			}
		}
	}
	~ScopedDriverCreation() {
		t_driver_creation = {};
		if (m_slot >= 0) {
			g_driver_creations[static_cast<size_t>(m_slot)].store(0, std::memory_order_release);
		}
	}

	ScopedDriverCreation(const ScopedDriverCreation&)            = delete;
	ScopedDriverCreation& operator=(const ScopedDriverCreation&) = delete;

private:
	int m_slot = -1;
};

#if defined(ANYPS5_KYTY)
bool PipelineCompileAuditEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PIPELINE_COMPILE_AUDIT");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

vk::Result CreateAuditedPipeline(const GraphicContext& graphics, const char* kind, uint64_t variant,
                                 vk::PipelineCreateFlags flags, vk::Pipeline& out, auto&& create,
                                 bool verify = false, bool* restored = nullptr) {
	if (restored != nullptr) *restored = false;
	const bool audit = PipelineCompileAuditEnabled();
	if (!audit && !verify) {
		return create(flags);
	}

	constexpr auto no_compile = vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	const bool     lookup     = static_cast<bool>(flags & no_compile);
	const auto     log        = [&](const char* event, vk::Result result) {
		if (!audit) return;
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-driver-pipeline] kind={} variant={:016x} mode={} event={} result={} source={} monotonic_ns={}\n",
		    kind, variant, lookup ? "lookup" : "create", event, vk::to_string(result), PipelineWorkSourceName(),
		    SteadyNs()));
	};
	if (graphics.precache_rebuild_vulkan) {
		const auto result = create(flags);
		log("unverified", result);
		return result;
	}
	if (!graphics.pipeline_cache_lookup_enabled) {
		log("unverified", vk::Result::eErrorFeatureNotPresent);
		return create(flags);
	}

	const auto probe = create(flags | no_compile);
	if (probe == vk::Result::eSuccess && out) {
		if (restored != nullptr) *restored = true;
		log("no_compile", probe);
		return probe;
	}
	const bool compile_required = probe == vk::Result::ePipelineCompileRequired;
	log(compile_required ? "compile_required" : "unverified", probe);
	if (lookup) {
		return probe;
	}
	if (out) {
		MemoryTelemetry::Destroy(graphics.device, out);
		out = nullptr;
	}
	return create(flags);
}

bool GuestComputeCompileDiagnosticsOn(const GraphicContext& graphics) {
	return graphics.guest_pipelines_started.load(std::memory_order_acquire) &&
	       (graphics.report_compute_compile_defect != nullptr || Common::FrameProfile::On());
}

void ReportComputeCompileDefect(const GraphicContext& graphics, uint64_t hash) {
	if (!GuestComputeCompileDiagnosticsOn(graphics)) return;
	if (graphics.report_compute_compile_defect != nullptr) graphics.report_compute_compile_defect(hash);
	if (Common::FrameProfile::On()) [[unlikely]] {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::ComputeCompileDefects);
		Common::FrameProfile::Tally(Common::FrameProfile::EventKind::Defect, Common::FrameProfile::OpKind::Dispatch,
		                           hash, "DEFECT: compute pipeline compiled after startup");
	}
}

void AuditBinaryCreation(const char* kind, uint64_t variant, bool lookup, std::string_view mode,
                         vk::Result result) {
	if (!PipelineCompileAuditEnabled()) {
		return;
	}
	const bool compiled = mode == "binary-capture";
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-driver-pipeline] kind={} variant={:016x} mode={} event={} result={} monotonic_ns={}\n", kind, variant,
	    lookup ? "lookup" : "create", compiled ? "compile_required" : "no_compile",
	    vk::to_string(compiled ? vk::Result::ePipelineCompileRequired : result), SteadyNs()));
}

constexpr uint32_t                MaxComputeBinaryCount = 16;
constexpr uint32_t                MaxComputeBinaryBytes = 32u << 20;
constexpr std::array<char, 8>     ComputeBinaryInlineMagic {'K', 'Y', 'T', 'Y', 'C', 'B', '1', '\0'};
constexpr std::array<char, 8>     ComputeBinaryIndexMagic {'K', 'Y', 'T', 'Y', 'C', 'B', '2', '\0'};
std::atomic<uint64_t>             g_compute_binary_files {0};

struct BinaryLookup {
	const char* reason = "absent";
	vk::Result  result = vk::Result::eSuccess;
};

struct LastBinaryLookup {
	std::filesystem::path path;
	uint64_t              generation = 0;
	BinaryLookup          lookup;
	bool                  pending_known_miss = false;
};

thread_local LastBinaryLookup t_last_binary_lookup;

BinaryCaptureGate<256> g_binary_capture;

std::string DriverCreationName() {
	std::string text;
	for (size_t i = 0; i < 4; i++) {
		if (t_driver_creation.names[i] == nullptr) {
			continue;
		}
		if (!text.empty()) {
			text += ' ';
		}
		text += fmt::format("{}={:016x}", t_driver_creation.names[i], t_driver_creation.hashes[i]);
	}
	return text;
}

std::string BinaryLookupText(const BinaryLookup& lookup) {
	if (lookup.result == vk::Result::eSuccess) {
		return lookup.reason;
	}
	return fmt::format("{}:{}", lookup.reason, vk::to_string(lookup.result));
}

using DriverClock = std::chrono::steady_clock;

struct DriverCompileTotals {
	uint64_t calls = 0;
	DriverClock::duration elapsed {};
};

constexpr std::array<std::string_view, 4> DriverCompileKinds {"compute", "graphics", "graphics_library", "graphics_link"};
std::array<DriverCompileTotals, DriverCompileKinds.size()> g_driver_compile_totals;
std::mutex g_driver_compile_mutex;
thread_local std::optional<DriverClock::duration> t_driver_call_duration;

auto TimeDriverCall(auto&& create, DriverClock::duration& elapsed) {
	t_driver_call_duration.reset();
	const auto started = DriverClock::now();
	const auto result = create();
	elapsed = t_driver_call_duration.value_or(DriverClock::now() - started);
	return result;
}

void LogDriverCompile(const char* kind, std::string_view file, std::string_view binary, std::string_view cache,
                      DriverClock::duration elapsed, vk::Result result, bool saved) {
	const auto slot = std::ranges::find(DriverCompileKinds, std::string_view(kind)) - DriverCompileKinds.begin();
	{
		std::scoped_lock lock(g_driver_compile_mutex);
		auto& totals = g_driver_compile_totals[slot];
		++totals.calls;
		totals.elapsed += elapsed;
	}
	if (Common::FrameProfile::On()) [[unlikely]] {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::Compiles);
		Common::FrameProfile::Count(Common::FrameProfile::Counter::CompileUs,
		                            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()));
		Common::FrameProfile::Count(Common::FrameProfile::Counter::CompileWords, t_driver_creation.words);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-pipeline-compile] kind={} {} words={} file={} binary={} cache={} ms={:.1f} result={} saved={} module={:016x}\n", kind,
	    DriverCreationName(), t_driver_creation.words, file, binary, cache,
	    std::chrono::duration<double, std::milli>(elapsed).count(), vk::to_string(result), saved ? 1 : 0, t_driver_creation.module));
}

void LogBinaryRefused(const char* kind, std::string_view file, const std::filesystem::path& path, const BinaryLookup& lookup) {
	const auto& last = t_last_binary_lookup;
	if (last.path == path && std::string_view(last.lookup.reason) == lookup.reason && last.lookup.result == lookup.result) {
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format("[kyty-pipeline-binary] refused kind={} {} words={} file={} reason={}\n", kind,
	                                      DriverCreationName(), t_driver_creation.words, file,
	                                      BinaryLookupText(lookup)));
}

struct ComputeBinaryKey {
	uint32_t                                                  size = 0;
	std::array<uint8_t, VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR> bytes {};

	[[nodiscard]] bool     Valid() const { return size != 0 && size <= bytes.size(); }
	[[nodiscard]] uint64_t Hash() const { return XXH3_64bits(bytes.data(), size); }
	bool                   operator==(const ComputeBinaryKey&) const = default;
};

ComputeBinaryKey ComputeBinaryDeviceKey(const GraphicContext& graphics) {
	const auto&    properties = graphics.physical_device_properties;
	const uint32_t ids[] {properties.vendorID, properties.deviceID, properties.driverVersion,
	                      static_cast<uint32_t>(graphics.driver_id)};
	ComputeBinaryKey key;
	static_assert(sizeof(ids) + VK_UUID_SIZE == VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR);
	key.size = VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
	std::memcpy(key.bytes.data(), ids, sizeof(ids));
	std::memcpy(key.bytes.data() + sizeof(ids), properties.pipelineCacheUUID.data(), VK_UUID_SIZE);
	return key;
}

ComputeBinaryKey ComputeBinaryKeyOf(const vk::PipelineBinaryKeyKHR& key) {
	ComputeBinaryKey out;
	if (key.keySize == 0 || key.keySize > out.bytes.size()) {
		return out;
	}
	out.size = key.keySize;
	std::memcpy(out.bytes.data(), key.key.data(), key.keySize);
	return out;
}

struct ComputeBinaryHeader {
	std::array<char, 8> magic = ComputeBinaryIndexMagic;
	ComputeBinaryKey    device;
	ComputeBinaryKey    pipeline;
	uint32_t            count = 0;
};
static_assert(sizeof(ComputeBinaryHeader) == 84);
static_assert(std::is_trivially_copyable_v<ComputeBinaryHeader>);

struct ComputeBinaryRecord {
	ComputeBinaryKey key;
	uint32_t         size     = 0;
	uint64_t         checksum = 0;
};
static_assert(sizeof(ComputeBinaryRecord) == 48);
static_assert(std::is_trivially_copyable_v<ComputeBinaryRecord>);

constexpr size_t MaxComputeBinaryFile =
    sizeof(ComputeBinaryHeader) + MaxComputeBinaryCount * sizeof(ComputeBinaryRecord) + MaxComputeBinaryBytes;

bool IsDriverDictionary(const ComputeBinaryKey& key) {
	constexpr std::string_view Marker = "_NVDICT_";
	return key.Valid() && std::string_view(reinterpret_cast<const char*>(key.bytes.data()), key.size).find(Marker) !=
	                          std::string_view::npos;
}

struct DriverDictionaryRegistry {
	std::mutex                                                 mutex;
	std::unordered_map<VkDevice, std::unordered_set<uint64_t>> loaded;
};

DriverDictionaryRegistry& LoadedDriverDictionaries() {
	static DriverDictionaryRegistry registry;
	return registry;
}

bool DriverDictionariesLoaded(vk::Device device, std::span<const ComputeBinaryRecord> records) {
	auto&           registry = LoadedDriverDictionaries();
	std::lock_guard lock(registry.mutex);
	const auto      it = registry.loaded.find(static_cast<VkDevice>(device));
	if (it == registry.loaded.end()) return false;
	return std::ranges::all_of(records, [&](const ComputeBinaryRecord& record) {
		return !IsDriverDictionary(record.key) || it->second.contains(record.checksum);
	});
}

void RememberDriverDictionaries(vk::Device device, std::span<const ComputeBinaryRecord> records) {
	auto&           registry = LoadedDriverDictionaries();
	std::lock_guard lock(registry.mutex);
	auto&           set = registry.loaded[static_cast<VkDevice>(device)];
	for (const auto& record: records) {
		if (!IsDriverDictionary(record.key)) continue;
		if (set.size() >= 64 && !set.contains(record.checksum)) set.clear();
		set.insert(record.checksum);
	}
}

void ForgetDriverDictionaries(vk::Device device, std::span<const ComputeBinaryRecord> records) {
	auto&           registry = LoadedDriverDictionaries();
	std::lock_guard lock(registry.mutex);
	const auto      it = registry.loaded.find(static_cast<VkDevice>(device));
	if (it == registry.loaded.end()) return;
	for (const auto& record: records) {
		if (IsDriverDictionary(record.key)) it->second.erase(record.checksum);
	}
}

struct ComputeBinaryHandles {
	vk::Device                         device;
	std::vector<vk::PipelineBinaryKHR> handles;

	ComputeBinaryHandles(vk::Device owner, uint32_t count): device(owner), handles(count) {}
	~ComputeBinaryHandles() {
		for (const auto handle: handles) {
			if (handle) {
				device.destroyPipelineBinaryKHR(handle, nullptr);
			}
		}
	}
	ComputeBinaryHandles(const ComputeBinaryHandles&)            = delete;
	ComputeBinaryHandles& operator=(const ComputeBinaryHandles&) = delete;
};

bool KnownComputeBinaryMagic(const ComputeBinaryHeader& header) {
	return header.magic == ComputeBinaryIndexMagic || header.magic == ComputeBinaryInlineMagic;
}

std::string ComputeBinaryRecordName(uint64_t device, uint64_t checksum) {
	return fmt::format("{:016x}-{:016x}.rec", device, checksum);
}

std::filesystem::path ComputeBinaryRecordPath(const std::filesystem::path& index, const ComputeBinaryKey& device,
                                              uint64_t checksum) {
	return index.parent_path() / ComputeBinaryRecordName(device.Hash(), checksum);
}

bool ReadComputeBinaryRecord(const std::filesystem::path& path, const ComputeBinaryRecord& record,
                             std::vector<uint8_t>& bytes, BinaryLookup& lookup) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		lookup.reason = "record-missing";
		return false;
	}
	if (file.tellg() != static_cast<std::streamoff>(record.size)) {
		lookup.reason = "record-size";
		return false;
	}
	bytes.resize(record.size);
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
		lookup.reason = "record-read";
		return false;
	}
	if (XXH3_64bits(bytes.data(), bytes.size()) != record.checksum) {
		lookup.reason = "record-checksum";
		return false;
	}
	return true;
}

template <class CreateInfo>
std::optional<vk::Result> RestorePipelineBinary(vk::Device device, const std::filesystem::path& path,
                                                const ComputeBinaryHeader& expected, CreateInfo info,
                                                vk::Pipeline& pipeline, BinaryLookup& lookup, bool allow_empty,
                                                bool omit_driver_dictionary) {
	lookup = {};
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		return std::nullopt;
	}
	const auto end = file.tellg();
	lookup.reason  = "size";
	if (end < static_cast<std::streamoff>(sizeof(ComputeBinaryHeader)) ||
	    end > static_cast<std::streamoff>(MaxComputeBinaryFile)) {
		return std::nullopt;
	}
	std::vector<uint8_t> bytes(static_cast<size_t>(end));
	file.seekg(0);
	lookup.reason = "read";
	if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
		return std::nullopt;
	}
	ComputeBinaryHeader header;
	std::memcpy(&header, bytes.data(), sizeof(header));
	lookup.reason = "header";
	if (!KnownComputeBinaryMagic(header) || !header.device.Valid() || !header.pipeline.Valid() ||
	    header.device != expected.device || header.pipeline != expected.pipeline ||
	    (header.count == 0 && !allow_empty) ||
	    header.count > MaxComputeBinaryCount) {
		return std::nullopt;
	}
	const bool shared = header.magic == ComputeBinaryIndexMagic;
	const auto instantiate = [&]() -> std::optional<vk::Result> {
		const auto result = MemoryTelemetry::Create(device, nullptr, info, pipeline);
		if (result == vk::Result::eSuccess && pipeline) {
			lookup = {.reason = "restored"};
			return result;
		}
		if (pipeline) {
			MemoryTelemetry::Destroy(device, pipeline);
			pipeline = nullptr;
		}
		if (result == vk::Result::eErrorDeviceLost) return result;
		lookup = {.reason = "driver-pipeline", .result = result};
		return std::nullopt;
	};
	if (header.count == 0) {
		return bytes.size() == sizeof(header) ? instantiate() : std::nullopt;
	}
	size_t offset = sizeof(header);
	lookup.reason = "records";
	if (bytes.size() - offset < header.count * sizeof(ComputeBinaryRecord)) {
		return std::nullopt;
	}
	std::vector<ComputeBinaryRecord> records(header.count);
	std::memcpy(records.data(), bytes.data() + offset, header.count * sizeof(ComputeBinaryRecord));
	offset += header.count * sizeof(ComputeBinaryRecord);
	if (shared && offset != bytes.size()) {
		lookup.reason = "size";
		return std::nullopt;
	}
	const auto is_dictionary = [](const ComputeBinaryRecord& record) { return IsDriverDictionary(record.key); };
	const auto dictionaries  = omit_driver_dictionary ? std::ranges::count_if(records, is_dictionary) : 0;
	const bool can_omit      = dictionaries != 0 && std::cmp_not_equal(dictionaries, header.count);
	std::vector<vk::PipelineBinaryKeyKHR>  all_keys(header.count);
	std::vector<vk::PipelineBinaryDataKHR> all_data(header.count);
	std::vector<std::vector<uint8_t>>      stored(shared ? header.count : 0);
	uint64_t                               total = 0;
	for (uint32_t i = 0; i < header.count; i++) {
		const auto& record = records[i];
		total += record.size;
		if (!record.key.Valid() || record.size == 0 || total > MaxComputeBinaryBytes ||
		    (!shared && bytes.size() - offset < record.size)) {
			return std::nullopt;
		}
		uint8_t* blob = bytes.data() + offset;
		if (shared) {
			if (!ReadComputeBinaryRecord(ComputeBinaryRecordPath(path, header.device, record.checksum), record, stored[i],
			                             lookup)) {
				return std::nullopt;
			}
			blob = stored[i].data();
		} else {
			if (XXH3_64bits(blob, record.size) != record.checksum) {
				lookup.reason = "checksum";
				return std::nullopt;
			}
			offset += record.size;
		}
		all_keys[i].keySize = record.key.size;
		std::memcpy(all_keys[i].key.data(), record.key.bytes.data(), record.key.size);
		all_data[i].dataSize = record.size;
		all_data[i].pData    = blob;
	}
	if (offset != bytes.size()) {
		lookup.reason = "size";
		return std::nullopt;
	}
	const auto try_restore = [&](bool omit) -> std::optional<vk::Result> {
		uint32_t                               count = 0;
		std::vector<vk::PipelineBinaryKeyKHR>  keys(header.count);
		std::vector<vk::PipelineBinaryDataKHR> data(header.count);
		for (uint32_t i = 0; i < header.count; i++) {
			if (omit && is_dictionary(records[i])) continue;
			keys[count] = all_keys[i];
			data[count] = all_data[i];
			count++;
		}
		const vk::PipelineBinaryKeysAndDataKHR keys_and_data {.binaryCount         = count,
		                                                      .pPipelineBinaryKeys = keys.data(),
		                                                      .pPipelineBinaryData = data.data()};
		const vk::PipelineBinaryCreateInfoKHR  create {.pKeysAndDataInfo = &keys_and_data};
		ComputeBinaryHandles                   handles(device, count);
		vk::PipelineBinaryHandlesInfoKHR       created {.pipelineBinaryCount = count,
		                                                .pPipelineBinaries   = handles.handles.data()};
		const auto result = device.createPipelineBinariesKHR(&create, nullptr, &created);
		if (result == vk::Result::eErrorDeviceLost) {
			return result;
		}
		if (result != vk::Result::eSuccess) {
			lookup = {.reason = "driver-binaries", .result = result};
			return std::nullopt;
		}
		vk::PipelineBinaryInfoKHR binaries {.pNext             = info.pNext,
		                                    .binaryCount       = count,
		                                    .pPipelineBinaries = handles.handles.data()};
		const auto saved_next = info.pNext;
		info.pNext            = &binaries;
		auto out              = instantiate();
		info.pNext            = saved_next;
		return out;
	};
	const bool omit_now = can_omit && DriverDictionariesLoaded(device, records);
	auto       restored = try_restore(omit_now);
	if (!restored && omit_now && std::string_view(lookup.reason) == "driver-pipeline") {
		ForgetDriverDictionaries(device, records);
		restored = try_restore(false);
	}
	if (restored && *restored == vk::Result::eSuccess && dictionaries != 0) {
		RememberDriverDictionaries(device, records);
	}
	return restored;
}

uint64_t ProcessId() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint64_t>(_getpid());
#else
	return static_cast<uint64_t>(getpid());
#endif
}

std::filesystem::path BinaryCachePath(const std::filesystem::path& path) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	auto native = path;
	native.make_preferred();
	if (native.native().starts_with(LR"(\\?\)") || native.native().starts_with(LR"(\\.\)")) return native;
	std::error_code error;
	const auto absolute = std::filesystem::absolute(native, error);
	if (error) return native;
	const auto normalized = absolute.lexically_normal();
	const auto& full = normalized.native();
	if (full.starts_with(LR"(\\)")) return std::filesystem::path(LR"(\\?\UNC\)" + full.substr(2));
	return std::filesystem::path(LR"(\\?\)" + full);
#else
	return path;
#endif
}

bool ReplaceComputeBinaryFile(const std::filesystem::path& path, std::span<const std::span<const uint8_t>> parts) {
	std::error_code error;
	std::filesystem::create_directories(path.parent_path(), error);
	auto temporary = path;
	temporary += fmt::format(".{}.{}.{}.tmp", ProcessId(), SteadyNs(),
	                         g_compute_binary_files.fetch_add(1, std::memory_order_relaxed));
	bool written = false;
	{
		std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
		if (file) {
			for (const auto part: parts) {
				if (!part.empty()) {
					file.write(reinterpret_cast<const char*>(part.data()), static_cast<std::streamsize>(part.size()));
				}
			}
			file.close();
			written = static_cast<bool>(file);
		}
	}
	if (written) {
		std::filesystem::rename(temporary, path, error);
		written = !error;
	}
	if (!written) {
		std::filesystem::remove(temporary, error);
	}
	return written;
}

bool ComputeBinaryRecordStored(const std::filesystem::path& path, std::span<const uint8_t> blob) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file || file.tellg() != static_cast<std::streamoff>(blob.size())) return false;
	std::vector<uint8_t> bytes(blob.size());
	file.seekg(0);
	return file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())) &&
	       std::ranges::equal(bytes, blob);
}

bool WriteComputeBinaryRecord(const std::filesystem::path& path, std::span<const uint8_t> blob) {
	if (ComputeBinaryRecordStored(path, blob)) return true;
	const std::span<const uint8_t> parts[] {blob};
	return ReplaceComputeBinaryFile(path, parts) || ComputeBinaryRecordStored(path, blob);
}

bool WriteComputeBinaryIndex(const std::filesystem::path& path, const ComputeBinaryHeader& header,
                             std::span<const ComputeBinaryRecord> records) {
	const std::span<const uint8_t> parts[] {
	    {reinterpret_cast<const uint8_t*>(&header), sizeof(header)},
	    {reinterpret_cast<const uint8_t*>(records.data()), records.size_bytes()}};
	return ReplaceComputeBinaryFile(path, parts);
}

bool SaveComputeBinary(vk::Device device, const std::filesystem::path& path, ComputeBinaryHeader header,
                       vk::Pipeline pipeline, bool allow_empty) {
	const vk::PipelineBinaryCreateInfoKHR create {.pipeline = pipeline};
	vk::PipelineBinaryHandlesInfoKHR      counted {};
	if (device.createPipelineBinariesKHR(&create, nullptr, &counted) != vk::Result::eSuccess ||
	    counted.pipelineBinaryCount > MaxComputeBinaryCount) {
		return false;
	}
	if (counted.pipelineBinaryCount == 0) return allow_empty && WriteComputeBinaryIndex(path, header, {});
	ComputeBinaryHandles             handles(device, counted.pipelineBinaryCount);
	vk::PipelineBinaryHandlesInfoKHR created {.pipelineBinaryCount = counted.pipelineBinaryCount,
	                                          .pPipelineBinaries   = handles.handles.data()};
	if (device.createPipelineBinariesKHR(&create, nullptr, &created) != vk::Result::eSuccess ||
	    created.pipelineBinaryCount != counted.pipelineBinaryCount) {
		return false;
	}
	std::vector<ComputeBinaryRecord>  records(created.pipelineBinaryCount);
	std::vector<std::vector<uint8_t>> blobs(created.pipelineBinaryCount);
	uint64_t                          total = 0;
	for (uint32_t i = 0; i < created.pipelineBinaryCount; i++) {
		const vk::PipelineBinaryDataInfoKHR info {.pipelineBinary = handles.handles[i]};
		vk::PipelineBinaryKeyKHR            key {};
		size_t                              size = 0;
		if (device.getPipelineBinaryDataKHR(&info, &key, &size, nullptr) != vk::Result::eSuccess || size == 0 ||
		    size > MaxComputeBinaryBytes - total) {
			return false;
		}
		blobs[i].resize(size);
		if (device.getPipelineBinaryDataKHR(&info, &key, &size, blobs[i].data()) != vk::Result::eSuccess ||
		    size != blobs[i].size()) {
			return false;
		}
		records[i].key      = ComputeBinaryKeyOf(key);
		records[i].size     = static_cast<uint32_t>(size);
		records[i].checksum = XXH3_64bits(blobs[i].data(), size);
		if (!records[i].key.Valid()) {
			return false;
		}
		total += size;
	}
	header.count = created.pipelineBinaryCount;
	for (uint32_t i = 0; i < header.count; i++) {
		if (!WriteComputeBinaryRecord(ComputeBinaryRecordPath(path, header.device, records[i].checksum), blobs[i])) {
			return false;
		}
	}
	return WriteComputeBinaryIndex(path, header, records);
}

bool PipelineBinaryOnDisk(const std::filesystem::path& path, const ComputeBinaryHeader& expected, bool allow_empty) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) return false;
	const auto end = static_cast<uint64_t>(file.tellg());
	if (end < sizeof(ComputeBinaryHeader) || end > MaxComputeBinaryFile) return false;
	ComputeBinaryHeader header;
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || !KnownComputeBinaryMagic(header) ||
	    header.device != expected.device || header.pipeline != expected.pipeline || header.count > MaxComputeBinaryCount ||
	    (header.count == 0 && !allow_empty)) {
		return false;
	}
	std::vector<ComputeBinaryRecord> records(header.count);
	if (header.count != 0 &&
	    !file.read(reinterpret_cast<char*>(records.data()), static_cast<std::streamsize>(header.count * sizeof(ComputeBinaryRecord)))) {
		return false;
	}
	const bool shared = header.magic == ComputeBinaryIndexMagic;
	uint64_t   total  = sizeof(ComputeBinaryHeader) + header.count * sizeof(ComputeBinaryRecord);
	for (const auto& record: records) {
		if (!record.key.Valid() || record.size == 0) return false;
		if (shared) {
			std::error_code error;
			const auto      size = std::filesystem::file_size(ComputeBinaryRecordPath(path, header.device, record.checksum), error);
			if (error || size != record.size) return false;
		} else {
			total += record.size;
		}
	}
	return total == end;
}

template <class CreateInfo>
std::optional<vk::Result> CreatePipelineWithBinary(const GraphicContext& graphics, CreateInfo info,
                                                  ComputePipelineCacheMode cache_mode, vk::Pipeline& pipeline,
                                                  const char*& mode, const char* kind, bool allow_empty = false,
                                                  uint64_t shader_hash = 0) {
	const auto device = graphics.device;
	info.flags &= ~vk::PipelineCreateFlags(vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
	vk::PipelineBinaryKeyKHR  exact {};
	vk::PipelineCreateInfoKHR keyed {.pNext = &info};
	if (device.getPipelineKeyKHR(&keyed, &exact) != vk::Result::eSuccess) {
		return std::nullopt;
	}
	const ComputeBinaryHeader header {.device = ComputeBinaryDeviceKey(graphics), .pipeline = ComputeBinaryKeyOf(exact)};
	if (!header.device.Valid() || !header.pipeline.Valid()) {
		return std::nullopt;
	}
	const auto path = BinaryCachePath(graphics.compute_pipeline_binary_directory /
	                                  fmt::format("{:016x}-{:016x}.bin", header.device.Hash(), header.pipeline.Hash()));
	if (cache_mode == ComputePipelineCacheMode::Probe) {
		mode = "probe";
		return PipelineBinaryOnDisk(path, header, allow_empty) ? std::optional(vk::Result::eSuccess) : std::nullopt;
	}
	std::optional<BinaryCaptureGate<256>::CaptureLease> capture_lease;
	uint64_t                                            generation       = 0;
	bool                                                waited_published = false;
	if (cache_mode == ComputePipelineCacheMode::Lookup) {
		generation = g_binary_capture.Generation(path);
	} else {
		capture_lease.emplace(g_binary_capture.AcquireCapture(path));
		generation       = capture_lease->Generation();
		waited_published = capture_lease->WaitedPublished();
	}
	const auto            name = path.filename().string();
	BinaryLookup          lookup {.reason = "skipped"};
	auto&                 last            = t_last_binary_lookup;
	const bool            same_lookup     = last.path == path;
	const bool            retry_published = waited_published ||
	                                        (same_lookup && last.pending_known_miss && last.generation != generation);
	if (cache_mode != ComputePipelineCacheMode::KnownMiss || retry_published) {
		const auto restored =
		    RestorePipelineBinary(device, path, header, info, pipeline, lookup, allow_empty,
		                          graphics.driver_id == vk::DriverId::eNvidiaProprietary);
		if (PipelineCompileAuditEnabled()) {
			std::string key;
			for (uint32_t i = 0; i < header.pipeline.size; i++) {
				key += fmt::format("{:02x}", header.pipeline.bytes[i]);
			}
			const auto result = restored ? vk::to_string(*restored) : "none";
			std::fprintf(stderr,
			             "[kyty-pipeline-binary-lookup] kind=%s %s file=%s key_size=%u key=%s opened=%d "
			             "restored=%d reason=%s result=%s\n",
			             kind, DriverCreationName().c_str(), name.c_str(), header.pipeline.size, key.c_str(),
			             std::string_view(lookup.reason) != "absent" ? 1 : 0,
			             restored && *restored == vk::Result::eSuccess ? 1 : 0,
			             BinaryLookupText(lookup).c_str(), result.c_str());
		}
		if (restored) {
			last.pending_known_miss = false;
			mode                    = "binary";
			t_pipeline_binary_saved = *restored == vk::Result::eSuccess;
			return restored;
		}
		if (std::string_view(lookup.reason) != "absent") {
			LogBinaryRefused(kind, name, path, lookup);
		}
		last = {.path = path, .generation = generation, .lookup = lookup,
		        .pending_known_miss = cache_mode == ComputePipelineCacheMode::Lookup};
	} else if (same_lookup) {
		lookup = last.lookup;
		last.pending_known_miss = false;
	}
	if (cache_mode == ComputePipelineCacheMode::Lookup) {
		return std::nullopt;
	}
	const char* cache = cache_mode == ComputePipelineCacheMode::KnownMiss ? "miss" : "none";
	const vk::PipelineCreateFlags2CreateInfoKHR flags {
	    .pNext = info.pNext,
	    .flags = vk::PipelineCreateFlags2KHR(static_cast<VkPipelineCreateFlags2KHR>(
	                 static_cast<VkPipelineCreateFlags>(info.flags))) |
	             vk::PipelineCreateFlagBits2KHR::eCaptureDataKHR};
	auto capture  = info;
	capture.pNext = &flags;
	if constexpr (std::is_same_v<CreateInfo, vk::ComputePipelineCreateInfo>) {
		ReportComputeCompileDefect(graphics, shader_hash);
	}
	DriverClock::duration elapsed {};
	const auto result = TimeDriverCall([&] { return MemoryTelemetry::Create(device, nullptr, capture, pipeline); }, elapsed);
	if (result != vk::Result::eSuccess || !pipeline) {
		if (pipeline) {
			MemoryTelemetry::Destroy(device, pipeline);
			pipeline = nullptr;
		}
		LogDriverCompile(kind, name, BinaryLookupText(lookup), cache, elapsed, result, false);
		if (result == vk::Result::eErrorDeviceLost) {
			return result;
		}
		return std::nullopt;
	}
	const bool saved = SaveComputeBinary(device, path, header, pipeline, allow_empty);
	if (capture_lease) capture_lease->Finish(saved);
	t_pipeline_binary_saved = saved;
	LogDriverCompile(kind, name, BinaryLookupText(lookup), cache, elapsed, result, saved);
	const vk::ReleaseCapturedPipelineDataInfoKHR release {.pipeline = pipeline};
	static_cast<void>(device.releaseCapturedPipelineDataKHR(&release, nullptr));
	mode = "binary-capture";
	return result;
}
#endif

}

#if defined(ANYPS5_KYTY)
void RecordPipelineDriverDuration(std::chrono::steady_clock::duration elapsed) {
	t_driver_call_duration = elapsed;
}
#endif

bool ConsumeDriverCacheWritten() noexcept {
	return std::exchange(t_driver_cache_written, false);
}

void NoteDriverCacheWritten(bool written) noexcept {
	t_driver_cache_written = written;
}

bool ConsumePipelineBinarySaved() noexcept {
	return std::exchange(t_pipeline_binary_saved, false);
}

void NotePipelineBinarySaved(bool saved) noexcept {
	t_pipeline_binary_saved = saved;
}

#if defined(ANYPS5_KYTY)

uint64_t DriverPipelineCompileCount() noexcept {
	std::scoped_lock lock(g_driver_compile_mutex);
	return g_driver_compile_totals[0].calls + g_driver_compile_totals[1].calls + g_driver_compile_totals[2].calls;
}

void LogDriverCompileSummary(std::string_view scope) {
	const auto totals = [] {
		std::scoped_lock lock(g_driver_compile_mutex);
		return g_driver_compile_totals;
	}();
	for (size_t i = 0; i < totals.size(); ++i) {
		const auto& [calls, elapsed] = totals[i];
		const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-pipeline-compile-summary] scope={} kind={} calls={} driver_ms={:.1f} driver_ms_per_compile={:.1f}\n",
		    scope, DriverCompileKinds[i], calls, ms, calls != 0 ? ms / static_cast<double>(calls) : 0.0));
	}
}

bool PipelineBinariesUsable(const GraphicContext& graphics) {
	const auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	return !graphics.precache_rebuild_vulkan && graphics.compute_pipeline_binaries &&
	       !graphics.compute_pipeline_binary_directory.empty() && dispatcher.vkGetPipelineKeyKHR != nullptr &&
	       dispatcher.vkCreatePipelineBinariesKHR != nullptr && dispatcher.vkDestroyPipelineBinaryKHR != nullptr &&
	       dispatcher.vkGetPipelineBinaryDataKHR != nullptr && dispatcher.vkReleaseCapturedPipelineDataKHR != nullptr;
}

uint64_t ComputeBinaryDeviceKeyHash(const GraphicContext& graphics) {
	if (!graphics.compute_pipeline_binaries || VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineKeyKHR == nullptr) return 0;
	return ComputeBinaryDeviceKey(graphics).Hash();
}

std::optional<std::vector<std::string>> ComputeBinaryRecordNames(const std::filesystem::path& index) {
	std::ifstream file(BinaryCachePath(index), std::ios::binary | std::ios::ate);
	if (!file) return std::nullopt;
	const auto          end = static_cast<uint64_t>(file.tellg());
	ComputeBinaryHeader header;
	file.seekg(0);
	if (end < sizeof(header) || !file.read(reinterpret_cast<char*>(&header), sizeof(header)) ||
	    !KnownComputeBinaryMagic(header) || !header.device.Valid() || header.count > MaxComputeBinaryCount) {
		return std::nullopt;
	}
	std::vector<std::string> names;
	if (header.magic != ComputeBinaryIndexMagic) return names;
	std::vector<ComputeBinaryRecord> records(header.count);
	if (end != sizeof(header) + records.size() * sizeof(ComputeBinaryRecord) ||
	    (header.count != 0 && !file.read(reinterpret_cast<char*>(records.data()),
	                                     static_cast<std::streamsize>(records.size() * sizeof(ComputeBinaryRecord))))) {
		return std::nullopt;
	}
	for (const auto& record: records) {
		names.push_back(ComputeBinaryRecordName(header.device.Hash(), record.checksum));
	}
	return names;
}

#endif

DriverCreations GetDriverCreations(double slow_seconds) {
	DriverCreations result;
	const int64_t   now = SteadyNs();
	for (const auto& slot: g_driver_creations) {
		const int64_t began = slot.load(std::memory_order_acquire);
		if (began == 0) {
			continue;
		}
		const double seconds = static_cast<double>(now - began) / 1e9;
		result.running++;
		if (seconds >= slow_seconds) {
			result.slow++;
		}
		result.longest = std::max(result.longest, seconds);
	}
	return result;
}

void DescribeDriverPipelineCreation(std::string& report) {
	const auto& creation = t_driver_creation;
	if (!creation.active) {
		return;
	}
	report += "pipeline being created by the driver:";
	for (size_t i = 0; i < 4; i++) {
		if (creation.names[i] != nullptr) {
			report += fmt::format(" {} 0x{:016x}", creation.names[i], creation.hashes[i]);
		}
	}
	report += "\n";
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static uint64_t CheckLayoutLimits(GraphicContext& graphics, const PipelineCache::Pipeline& pipeline,
                                  std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	SampledDescriptorDemand demand {.heap = pipeline.uses_image_heap, .runtime_tables = pipeline.uses_runtime_tables};
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {}, stage_sampled {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer ||
		                     binding.descriptorType == vk::DescriptorType::eStorageBufferDynamic;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		const bool sampled = binding.descriptorType == vk::DescriptorType::eSampledImage;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) demand.samplers += binding.descriptorCount;
		if (sampled) demand.sampled_images += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampled) stage_sampled[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64 "/%u\n", stage,
				     stage_buffers[stage], limits.maxPerStageDescriptorStorageBuffers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	demand.stage_samplers       = *std::ranges::max_element(stage_samplers);
	demand.stage_sampled_images = *std::ranges::max_element(stage_sampled);
	demand.stage_resources      = *std::ranges::max_element(stage_resources);
	if (const auto overrun = SampledDescriptorsOverrun(demand, ReadSampledDescriptorLimits(graphics))) {
		EXIT("pipeline needs %" PRIu64 " %s; the device allows %" PRIu64 "\n", overrun->total, overrun->limit,
		     overrun->allowed);
	}
	return descriptor_count;
}

static void CreateLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto descriptor_count = CheckLayoutLimits(graphics, pipeline, bindings);
	pipeline.uses_push_descriptors =
	    !pipeline.native_bindings && descriptor_count <= graphics.max_push_descriptors;

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
	if (!pipeline.uses_push_descriptors && !pipeline.native_bindings) {
		DescriptorHeap::RegisterLayout(pipeline.descriptor_set_layout, bindings);
	}
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};
	EXIT_IF(pipeline.uses_runtime_tables && (!graphics.runtime_table_layout || !graphics.empty_set_layout));
	std::array<vk::DescriptorSetLayout, 4> set_layouts {
	    pipeline.descriptor_set_layout,
	    pipeline.uses_image_heap ? graphics.image_heap_layout : graphics.empty_set_layout,
	    graphics.runtime_table_layout, nullptr};
	uint32_t set_count = pipeline.uses_runtime_tables ? 3u : pipeline.uses_image_heap ? 2u : 1u;
	if (pipeline.uses_ray_query && graphics.ray_query_layout) {
		set_layouts[set_count++] = graphics.ray_query_layout;
	}

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = set_count;
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;

	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                          &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

std::optional<uint32_t> MeshLdsWgpPadDwords(size_t usage, size_t workgroup_limit, size_t max_pad_bytes) {
	constexpr size_t KiB = 1024;
	constexpr size_t CuBytes = 64 * KiB;
	if (usage == 0 || usage > CuBytes || workgroup_limit != CuBytes) return 0;
	const auto has_reserve = [](size_t allocation, size_t cu_min, size_t wgp_min) {
		const size_t cu_groups  = std::min(CuBytes / allocation, size_t {4});
		const size_t wgp_groups = std::min(2 * CuBytes / allocation, size_t {8});
		return CuBytes - cu_groups * allocation >= cu_min &&
		       2 * CuBytes - wgp_groups * allocation >= wgp_min;
	};
	const size_t base = (usage + KiB - 1) & ~(KiB - 1);
	for (size_t pad = 0; pad <= CuBytes - base; pad += KiB) {
		if (has_reserve(base + pad, 4 * KiB, 8 * KiB)) {
			if (pad > max_pad_bytes) return std::nullopt;
			return static_cast<uint32_t>(pad / sizeof(uint32_t));
		}
	}
	if (has_reserve(base, 3 * KiB, 3 * KiB)) return 0;
	return std::nullopt;
}

std::optional<uint32_t> QueryMeshLdsWgpPadDwords(const GraphicContext& graphics, vk::Pipeline pipeline,
                                                 const ShaderModule& module, uint32_t existing_pad_dwords,
                                                 bool allow_missing_statistics) {
	VkShaderStatisticsInfoAMD stats {};
	size_t size = sizeof(stats);
	if (!graphics.fn_get_shader_info || !pipeline) return std::nullopt;
	const auto result = graphics.fn_get_shader_info(graphics.device, pipeline, VK_SHADER_STAGE_MESH_BIT_EXT,
	                                                 VK_SHADER_INFO_TYPE_STATISTICS_AMD, &size, &stats);
	if (result == VK_ERROR_FEATURE_NOT_PRESENT && allow_missing_statistics) return 0;
	if (result != VK_SUCCESS || size != sizeof(stats)) return std::nullopt;
	const auto& limits = graphics.mesh_shader_properties;
	const uint32_t payload = module.mesh_task ? ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount * 4u : 0u;
	const uint32_t combined = limits.maxMeshPayloadAndSharedMemorySize;
	const uint32_t limit = std::min(limits.maxMeshSharedMemorySize, combined > payload ? combined - payload : 0u);
	const uint64_t shared = module.mesh_shared_bytes + uint64_t {existing_pad_dwords} * sizeof(uint32_t);
	const size_t budget = module.mesh_shared_bytes != 0 && shared < limit ? limit - shared : 0;
	const auto& usage = stats.resourceUsage;
	return MeshLdsWgpPadDwords(usage.ldsUsageSizeInBytes, usage.ldsSizePerLocalWorkGroup, budget);
}

#if defined(ANYPS5_KYTY)
static vk::Result CreateLoggedGraphicsPipeline(vk::Device device, vk::PipelineCache cache,
                                                const vk::GraphicsPipelineCreateInfo& info, vk::Pipeline& pipeline,
                                                const char* kind = "graphics") {
	if (info.flags & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired) {
		return MemoryTelemetry::Create(device, cache, info, pipeline);
	}
	DriverClock::duration elapsed {};
	const auto result = TimeDriverCall([&] { return MemoryTelemetry::Create(device, cache, info, pipeline); }, elapsed);
	LogDriverCompile(kind, "-", "off", cache ? "direct" : "none", elapsed, result, false);
	return result;
}
#endif

struct MeshLayerSpecialization {
	std::array<vk::SpecializationMapEntry, 3> mesh_entries {};
	std::array<uint32_t, 3>                   mesh_data {};
	vk::SpecializationInfo                    mesh_info {};
	vk::SpecializationMapEntry                fragment_entry {};
	uint32_t                                  fragment_data = 0;
	vk::SpecializationInfo                    fragment_info {};

	void Configure(uint32_t layer_base, uint32_t layer_count, bool fragment_reads_layer,
	               uint32_t allocation_dwords = 0) {
		uint32_t mesh_count = 0;
		const auto add_mesh = [&](uint32_t id, uint32_t value) {
			mesh_entries[mesh_count] = {.constantID = id,
			                            .offset     = mesh_count * static_cast<uint32_t>(sizeof(uint32_t)),
			                            .size       = sizeof(uint32_t)};
			mesh_data[mesh_count]    = value;
			mesh_count++;
		};
		if (allocation_dwords != 0u) {
			add_mesh(ShaderRecompiler::Spirv::MeshAllocationLengthSpecId, allocation_dwords);
		}
		if (layer_count != 0u) {
			add_mesh(ShaderRecompiler::Spirv::MeshLayerBaseSpecId, layer_base);
			add_mesh(ShaderRecompiler::Spirv::MeshLayerCountSpecId, layer_count);
		}
		mesh_info = {.mapEntryCount = mesh_count,
		             .pMapEntries   = mesh_entries.data(),
		             .dataSize      = mesh_count * sizeof(uint32_t),
		             .pData         = mesh_data.data()};

		fragment_entry = {.constantID = ShaderRecompiler::Spirv::MeshLayerBaseSpecId,
		                  .offset     = 0,
		                  .size       = sizeof(uint32_t)};
		fragment_data  = layer_base;
		fragment_info  = {.mapEntryCount =
		                      layer_count != 0u && layer_base != 0u && fragment_reads_layer ? 1u : 0u,
		                  .pMapEntries = &fragment_entry,
		                  .dataSize    = sizeof(uint32_t),
		                  .pData       = &fragment_data};
	}

	[[nodiscard]] const vk::SpecializationInfo* Mesh() const {
		return mesh_info.mapEntryCount != 0u ? &mesh_info : nullptr;
	}

	[[nodiscard]] const vk::SpecializationInfo* Fragment() const {
		return fragment_info.mapEntryCount != 0u ? &fragment_info : nullptr;
	}
};

static bool FragmentReadsLayer(const ShaderModule* pixel) {
	return pixel != nullptr &&
	       std::ranges::any_of(pixel->info.info.inputs, [](const auto& input) {
		       return input.kind == ShaderRecompiler::IR::StageInputKind::Layer;
	       });
}

static vk::Result PadMeshPipeline(const GraphicContext& graphics, const ShaderModule& module,
                                  vk::PipelineShaderStageCreateInfo& mesh_stage, vk::PipelineCache cache,
                                  const vk::GraphicsPipelineCreateInfo& info, vk::Pipeline& pipeline,
                                  uint32_t layer_base, uint32_t layer_count) {
	uint32_t total_pad = 0;
	for (unsigned attempt = 0;; ++attempt) {
		const auto pad = QueryMeshLdsWgpPadDwords(graphics, pipeline, module, total_pad, total_pad == 0);
		if (pad == 0) return vk::Result::eSuccess;
		MemoryTelemetry::Destroy(graphics.device, pipeline);
		pipeline = nullptr;
		if (!pad || attempt == 2) return vk::Result::eErrorInitializationFailed;
		total_pad += *pad;
		MeshLayerSpecialization padded;
		padded.Configure(layer_base, layer_count, false,
		                 ShaderRecompiler::Spirv::MeshAllocationBaseDwords + total_pad);
		const auto* saved              = mesh_stage.pSpecializationInfo;
		mesh_stage.pSpecializationInfo = padded.Mesh();
#if defined(ANYPS5_KYTY)
		const auto result = CreateLoggedGraphicsPipeline(graphics.device, cache, info, pipeline);
#else
		const auto result = MemoryTelemetry::Create(graphics.device, cache, info, pipeline);
#endif
		mesh_stage.pSpecializationInfo = saved;
		if (result != vk::Result::eSuccess) return result;
	}
}

#if defined(ANYPS5_KYTY)
namespace {

vk::ShaderStageFlags GraphicsPushStages(const GraphicContext& graphics) {
	auto stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eTessellationControl |
	              vk::ShaderStageFlagBits::eTessellationEvaluation | vk::ShaderStageFlagBits::eFragment;
	if (graphics.mesh_shader_enabled) {
		stages |= vk::ShaderStageFlagBits::eMeshEXT | vk::ShaderStageFlagBits::eTaskEXT;
	}
	return stages;
}

vk::DescriptorSetLayout CreateSetLayout(GraphicContext& graphics, std::span<const vk::DescriptorSetLayoutBinding> bindings,
                                        bool push, bool registered) {
	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = push ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                           : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	vk::DescriptorSetLayout layout = nullptr;
	EXIT_IF(graphics.device.createDescriptorSetLayout(&create, nullptr, &layout) != vk::Result::eSuccess);
	if (registered && !push) {
		DescriptorHeap::RegisterLayout(layout, bindings);
	}
	return layout;
}

uint64_t DescriptorCount(std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	uint64_t count = 0;
	for (const auto& binding: bindings) count += binding.descriptorCount;
	return count;
}

bool PreRasterizationSetPushed(const GraphicContext& graphics,
                               std::span<const vk::DescriptorSetLayoutBinding> pre_rasterization, bool native) {
	return !native && DescriptorCount(pre_rasterization) <= graphics.max_push_descriptors;
}

void CreateSplitPipelineLayout(GraphicContext& graphics, PipelineCache::Pipeline& pipeline, bool pre_rasterization,
                               bool fragment) {
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0, ShaderRecompiler::IR::NativePushConstantSize};
	const std::array<vk::DescriptorSetLayout, 4> set_layouts {
	    pre_rasterization ? pipeline.descriptor_set_layout : vk::DescriptorSetLayout {}, graphics.image_heap_layout,
	    fragment ? pipeline.fragment_set_layout : vk::DescriptorSetLayout {}, graphics.ray_query_layout};
	static_assert(PreRasterizationDescriptorSet == 0 && ShaderRecompiler::IR::ImageHeapSet == 1 &&
	              FragmentDescriptorSet == 2);
	vk::PipelineLayoutCreateInfo info {};
	info.flags                  = vk::PipelineLayoutCreateFlagBits::eIndependentSetsEXT;
	info.setLayoutCount         = (pipeline.uses_ray_query && graphics.ray_query_layout) ? 4u : 3u;
	info.pSetLayouts            = set_layouts.data();
	info.pushConstantRangeCount = 1;
	info.pPushConstantRanges    = &push_constants;
	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&info, nullptr, &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

struct GraphicsLayoutBindings {
	std::vector<vk::DescriptorSetLayoutBinding> pre_rasterization;
	std::vector<vk::DescriptorSetLayoutBinding> fragment;
	vk::ShaderStageFlags                        whole_push_stages  = vk::ShaderStageFlagBits::eFragment;
	bool                                        image_heap         = false;
	bool                                        pre_ray_query      = false;
	bool                                        fragment_ray_query = false;

	GraphicsLayoutBindings(const PipelineLibraries::Stages& stages, bool native) {
		if (stages[0] != nullptr && stages[0]->mesh_task) whole_push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
		for (size_t index = 0; index < stages.size(); index++) {
			const auto* stage = stages[index];
			if (stage == nullptr) continue;
			const auto flag = NativeShaderStage(stage->info.stage);
			AddGraphicsLayoutBindings(index == 3 ? fragment : pre_rasterization, stage->info, flag, native);
			whole_push_stages |= flag;
			image_heap |= stage->info.info.uses_image_heap;
			(index == 3 ? fragment_ray_query : pre_ray_query) |= stage->info.info.ray_query;
		}
	}

	void Apply(GraphicContext& graphics, PipelineCache::Pipeline& pipeline) const {
		pipeline.uses_image_heap |= image_heap;
		pipeline.uses_ray_query |= pre_ray_query || fragment_ray_query;
		std::vector<vk::DescriptorSetLayoutBinding> all = pre_rasterization;
		all.insert(all.end(), fragment.begin(), fragment.end());
		if (!SplitDescriptorSets(graphics)) {
			pipeline.push_stages = whole_push_stages;
			CreateLayouts(graphics, pipeline, all);
			return;
		}
		pipeline.push_stages = GraphicsPushStages(graphics);
		(void)CheckLayoutLimits(graphics, pipeline, all);
		pipeline.split_sets            = true;
		pipeline.uses_push_descriptors = PreRasterizationSetPushed(graphics, pre_rasterization, pipeline.native_bindings);
		const bool registered          = !pipeline.native_bindings;
		pipeline.descriptor_set_layout =
		    CreateSetLayout(graphics, pre_rasterization, pipeline.uses_push_descriptors, registered);
		pipeline.fragment_set_layout = CreateSetLayout(graphics, fragment, false, registered && !fragment.empty());
		CreateSplitPipelineLayout(graphics, pipeline, true, true);
	}

	void ApplyLibrary(GraphicContext& graphics, PipelineCache::Pipeline& layout, PipelineLibraryPart part) const {
		EXIT_IF(!SplitDescriptorSets(graphics));
		layout.push_stages       = GraphicsPushStages(graphics);
		layout.split_sets        = true;
		const bool fragment_part = part == PipelineLibraryPart::FragmentShader;
		layout.uses_ray_query    = fragment_part ? fragment_ray_query : pre_ray_query;
		if (fragment_part) {
			layout.fragment_set_layout = CreateSetLayout(graphics, fragment, false, false);
		} else {
			layout.uses_push_descriptors =
			    PreRasterizationSetPushed(graphics, pre_rasterization, layout.native_bindings);
			layout.descriptor_set_layout =
			    CreateSetLayout(graphics, pre_rasterization, layout.uses_push_descriptors, false);
		}
		CreateSplitPipelineLayout(graphics, layout, !fragment_part, fragment_part);
	}
};

class GraphicsPipelineState {
public:
	GraphicsPipelineState(GraphicContext& graphics, const GraphicsPipelineKey& key,
	                      const std::array<const ShaderModule*, 4>& stages, bool generated_shaders,
	                      uint32_t acquired_stages = 0xfu)
	    : m_graphics(graphics), m_key(key), m_stages(stages) {
		const auto& rendering     = key.rendering;
		const auto& vertex_input  = key.vertex_input;
		const auto& static_params = key.static_params;
		static const ShaderModule no_vertex {};
		const auto& vertex        = stages[0] != nullptr ? *stages[0] : no_vertex;
		const auto* pixel         = stages[3];
		with_depth = rendering.depth_format != vk::Format::eUndefined ||
		             rendering.stencil_format != vk::Format::eUndefined;
		mesh = stages[0] != nullptr && vertex.info.stage == ShaderType::Mesh;
		EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
		const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

		if (vertex.mesh_task) {
			task_module = generated_shaders ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device)
			                                : vk::ShaderModule {};
		}
		if (rect_list && generated_shaders) {
			std::span<const RectListParameter> parameters;
			if (pixel != nullptr) parameters = pixel->rect_parameters;
			const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
			tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
			tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
		}

		if (mesh && static_params.mesh_layer_count != 0u) {
			layer_spec.Configure(static_params.mesh_layer_base, static_params.mesh_layer_count,
			                     FragmentReadsLayer(pixel));
		}

		for (size_t i = 0; i < stages.size(); i++) {
			if (const auto* stage = stages[i]; stage != nullptr && (acquired_stages & (1u << i)) != 0) {
				const auto handle = AcquireShaderModule(graphics.device, *stage);
				if (handle) {
					m_acquired[i] = stage;
				} else {
					m_missing = true;
				}
				const auto                    native = NativeShaderStage(stage->info.stage);
				const vk::SpecializationInfo* spec   = nullptr;
				if (native == vk::ShaderStageFlagBits::eMeshEXT) {
					spec = layer_spec.Mesh();
				} else if (native == vk::ShaderStageFlagBits::eFragment) {
					spec = layer_spec.Fragment();
				}
				shader_stages[shader_stage_count++] = {.stage               = native,
				                                       .module              = handle,
				                                       .pName               = "main",
				                                       .pSpecializationInfo = spec};
			}
		}
		if (task_module) {
			shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
			                                       .module = task_module,
			                                       .pName  = "main"};
		}
		if (tess_control_shader_module) {
			shader_stages[shader_stage_count++] = {.stage =
			                                           vk::ShaderStageFlagBits::eTessellationControl,
			                                       .module = tess_control_shader_module,
			                                       .pName  = "main"};
			shader_stages[shader_stage_count++] = {.stage =
			                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
			                                       .module = tess_eval_shader_module,
			                                       .pName  = "main"};
		}

		for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
			input_desc[binding].binding   = binding;
			input_desc[binding].stride    = vertex_input.bindings[binding].stride;
			input_desc[binding].inputRate = vertex_input.bindings[binding].instance
			                                    ? vk::VertexInputRate::eInstance
			                                    : vk::VertexInputRate::eVertex;
		}
		for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
			input_attr[index].binding  = vertex_input.attributes[index].binding;
			input_attr[index].location = index;
			input_attr[index].offset   = vertex_input.attributes[index].offset;
			input_attr[index].format   = vertex.vertex_formats[index];
		}

		vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
		vertex_input_info.pVertexBindingDescriptions      = input_desc;
		vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
		vertex_input_info.pVertexAttributeDescriptions    = input_attr;

		input_assembly.topology = static_params.topology;
		input_assembly.primitiveRestartEnable =
		    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

		depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);
		viewport_state.pNext                = &depth_clip_control;

		clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;
#if !defined(__APPLE__)
		rasterizer.depthClampEnable = VK_TRUE;
		rasterizer.pNext            = &clip_ext;
#endif
		EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
		                     !graphics.provoking_vertex_last_enabled);
		if (graphics.provoking_vertex_last_enabled) {
			provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
			    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
			provoking_vertex.pNext = rasterizer.pNext;
			rasterizer.pNext       = &provoking_vertex;
		}
		rasterizer.polygonMode = static_params.polygon_mode;

		multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
		multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
		multisampling.minSampleShading     = 1.0f;
		multisampling.alphaToCoverageEnable =
		    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

		for (uint32_t i = 0; i < rendering.color_count; i++) {
			EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
			color_blend_attachment[i].colorWriteMask =
			    vk::ColorComponentFlags {static_params.color_mask[i]};
			color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
			color_blend_attachment[i].srcColorBlendFactor =
			    GetBlendFactor(static_params.color_srcblend[i]);
			color_blend_attachment[i].dstColorBlendFactor =
			    GetBlendFactor(static_params.color_destblend[i]);
			color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
			color_blend_attachment[i].srcAlphaBlendFactor =
			    (static_params.separate_alpha_blend[i]
			         ? GetBlendFactor(static_params.alpha_srcblend[i])
			         : color_blend_attachment[i].srcColorBlendFactor);
			color_blend_attachment[i].dstAlphaBlendFactor =
			    (static_params.separate_alpha_blend[i]
			         ? GetBlendFactor(static_params.alpha_destblend[i])
			         : color_blend_attachment[i].dstColorBlendFactor);
			color_blend_attachment[i].alphaBlendOp =
			    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
			                                           : color_blend_attachment[i].colorBlendOp);
		}

		color_blending.attachmentCount = rendering.color_count;
		color_blending.pAttachments    = color_blend_attachment;

		dynamic_states = {
		    vk::DynamicState::eViewportWithCount,
		    vk::DynamicState::eScissorWithCount,
		    vk::DynamicState::eLineWidth,
		    vk::DynamicState::eCullMode,
		    vk::DynamicState::eFrontFace,
		    vk::DynamicState::eDepthTestEnable,
		    vk::DynamicState::eDepthWriteEnable,
		    vk::DynamicState::eDepthCompareOp,
		    vk::DynamicState::eDepthBiasEnable,
		    vk::DynamicState::eDepthBias,
		    vk::DynamicState::eStencilTestEnable,
		    vk::DynamicState::eStencilOp,
		    vk::DynamicState::eStencilCompareMask,
		    vk::DynamicState::eStencilReference,
		    vk::DynamicState::eStencilWriteMask,
		    vk::DynamicState::eBlendConstants,
		};
#if !defined(__APPLE__)
		dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
		dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
		if (graphics.attachment_feedback_loop_enabled) {
			dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
		}
		if (graphics.dynamic_depth_clip_enabled) {
			dynamic_states.push_back(vk::DynamicState::eDepthClipEnableEXT);
		}
		dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
		dynamic_state.pDynamicStates    = dynamic_states.data();

		rendering_info.colorAttachmentCount    = rendering.color_count;
		rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
		rendering_info.depthAttachmentFormat   = rendering.depth_format;
		rendering_info.stencilAttachmentFormat = rendering.stencil_format;
		tessellation_state.patchControlPoints  = static_params.patch_control_points;

		pipeline_info.pNext               = &rendering_info;
		pipeline_info.stageCount          = shader_stage_count;
		pipeline_info.pStages             = shader_stages.data();
		pipeline_info.pVertexInputState   = mesh ? nullptr : &vertex_input_info;
		pipeline_info.pInputAssemblyState = mesh ? nullptr : &input_assembly;
		pipeline_info.pTessellationState =
		    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
		pipeline_info.pViewportState      = &viewport_state;
		pipeline_info.pRasterizationState = &rasterizer;
		pipeline_info.pMultisampleState   = &multisampling;
		pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
		pipeline_info.pColorBlendState    = &color_blending;
		pipeline_info.pDynamicState       = &dynamic_state;
	}
	~GraphicsPipelineState() {
		for (const auto* stage: m_acquired) {
			if (stage != nullptr) ReleaseShaderModule(m_graphics.device, *stage);
		}
		m_graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
		m_graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
		m_graphics.device.destroyShaderModule(task_module, nullptr);
	}
	KYTY_CLASS_NO_COPY(GraphicsPipelineState);

	std::array<vk::ShaderModule, 3> ReleaseGeneratedModules() {
		return {
		    std::exchange(task_module, nullptr),
		    std::exchange(tess_control_shader_module, nullptr),
		    std::exchange(tess_eval_shader_module, nullptr),
		};
	}

	void ApplyLayout(PipelineCache::Pipeline& pipeline) {
		GraphicsLayoutBindings(m_stages, pipeline.native_bindings).Apply(m_graphics, pipeline);
	}

	vk::Result Create(vk::PipelineCache cache, vk::PipelineLayout layout, vk::PipelineCreateFlags flags,
	                  vk::Pipeline& out, bool probe = false) {
		const bool lookup = static_cast<bool>(flags & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
		if (!lookup && !probe) {
			t_driver_cache_written  = false;
			t_pipeline_binary_saved = false;
		}
		m_restored = false;
		if (m_missing) return vk::Result::eErrorInitializationFailed;
		pipeline_info.layout = layout;
		const ScopedDriverCreation creation(
		    {Name(0, mesh ? "ms" : "vs"), Name(1, "hs"), Name(2, "ds"), Name(3, "ps")},
		    {Hash(0), Hash(1), Hash(2), Hash(3)});
		for (const auto* stage: m_stages) {
			t_driver_creation.words += stage != nullptr ? stage->spirv_words : 0;
		}
		if (PipelineBinariesUsable(m_graphics) && !(m_graphics.fn_get_shader_info && mesh && m_stages[3])) {
			const char* mode = "none";
			pipeline_info.flags = flags;
			const auto cache_mode = probe    ? ComputePipelineCacheMode::Probe
			                        : lookup ? ComputePipelineCacheMode::Lookup
			                                 : ComputePipelineCacheMode::Full;
			const auto binary = CreatePipelineWithBinary(m_graphics, pipeline_info, cache_mode, out, mode, "graphics");
			if (probe) return binary.value_or(vk::Result::ePipelineCompileRequired);
			if (binary) {
				m_restored = std::string_view(mode) == "binary";
				AuditBinaryCreation("graphics", PipelineCache::GraphicsPipelineKeyHash {}(m_key), lookup, mode, *binary);
				return *binary;
			}
		}
		if (probe) return vk::Result::ePipelineCompileRequired;
		if (lookup && (!cache || !m_graphics.pipeline_cache_lookup_enabled)) return vk::Result::ePipelineCompileRequired;
		const auto create = [&](vk::PipelineCreateFlags create_flags) {
			pipeline_info.flags = create_flags;
			const auto result = CreateLoggedGraphicsPipeline(m_graphics.device, cache, pipeline_info, out);
			if (result == vk::Result::eSuccess && m_graphics.fn_get_shader_info && mesh && m_stages[3]) {
				return PadMeshPipeline(m_graphics, *m_stages[0], shader_stages[0], cache, pipeline_info, out,
				                       m_key.static_params.mesh_layer_base,
				                       m_key.static_params.mesh_layer_count);
			}
			return result;
		};
		bool       cache_restored = false;
		const bool verify         = !lookup && cache && m_graphics.pipeline_cache_lookup_enabled && GraphicsDefects::Drawing();
		const auto result         = CreateAuditedPipeline(m_graphics, "graphics", PipelineCache::GraphicsPipelineKeyHash {}(m_key),
		                                                  flags, out, create, verify, &cache_restored);
		m_restored = cache_restored;
		if (!lookup && !cache_restored && cache && result == vk::Result::eSuccess) {
			t_driver_cache_written = true;
		}
		return result;
	}

	vk::Pipeline CreateLibrary(vk::PipelineLayout layout, PipelineLibraryPart part, vk::PipelineCache cache,
	                           vk::PipelineCreateFlags extra, bool probe = false) {
		if (m_missing) return {};
		using Flag = vk::GraphicsPipelineLibraryFlagBitsEXT;
		vk::GraphicsPipelineLibraryCreateInfoEXT library {};
		vk::PipelineRenderingCreateInfo          view_only {};
		vk::GraphicsPipelineCreateInfo           create {};
		std::array<vk::PipelineShaderStageCreateInfo, 6> picked {};
		uint32_t                                         picked_count = 0;
		const auto pick = [&](bool fragment) {
			for (uint32_t i = 0; i < shader_stage_count; i++) {
				if ((shader_stages[i].stage == vk::ShaderStageFlagBits::eFragment) == fragment) {
					picked[picked_count++] = shader_stages[i];
				}
			}
			create.stageCount = picked_count;
			create.pStages    = picked.data();
		};
		create.flags         = vk::PipelineCreateFlagBits::eLibraryKHR;
		create.pDynamicState = &dynamic_state;
		switch (part) {
			case PipelineLibraryPart::VertexInput:
				library.flags              = Flag::eVertexInputInterface;
				create.pVertexInputState   = &vertex_input_info;
				create.pInputAssemblyState = &input_assembly;
				break;
			case PipelineLibraryPart::PreRasterization:
				library.flags = Flag::ePreRasterizationShaders;
				library.pNext = &view_only;
				pick(false);
				create.pViewportState      = &viewport_state;
				create.pRasterizationState = &rasterizer;
				create.pTessellationState  = pipeline_info.pTessellationState;
				create.layout              = layout;
				break;
			case PipelineLibraryPart::FragmentShader:
				library.flags = Flag::eFragmentShader;
				library.pNext = &view_only;
				pick(true);
				create.pMultisampleState =
				    FragmentLibraryMultisample(m_key.static_params, FragmentReadsSamples(m_stages[3])) ? &multisampling
				                                                                                       : nullptr;
				create.pDepthStencilState = &depth_stencil_info;
				create.layout             = layout;
				break;
			case PipelineLibraryPart::FragmentOutput:
				library.flags             = Flag::eFragmentOutputInterface;
				library.pNext             = &rendering_info;
				create.pMultisampleState  = &multisampling;
				create.pColorBlendState   = &color_blending;
				break;
		}
		create.pNext       = &library;
		vk::Pipeline handle = nullptr;
		vk::Result   result = vk::Result::eSuccess;
		{
			const ScopedDriverCreation creation(
			    {Name(0, "vs-lib"), Name(1, "hs-lib"), Name(2, "ds-lib"), Name(3, "ps-lib")},
			    {Hash(0), Hash(1), Hash(2), Hash(3)});
			const auto flags = create.flags | extra;
			const auto key = PipelineCache::GraphicsPipelineKeyHash {}(m_key);
			const bool lookup = static_cast<bool>(extra & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
			if (!lookup) {
				t_driver_cache_written = false;
			}
			std::optional<vk::Result> binary;
			m_restored = false;
			if (PipelineBinariesUsable(m_graphics)) {
				const char* mode = "none";
				create.flags = flags;
				const auto cache_mode = probe    ? ComputePipelineCacheMode::Probe
				                        : lookup ? ComputePipelineCacheMode::Lookup
				                                 : ComputePipelineCacheMode::Full;
				binary = CreatePipelineWithBinary(m_graphics, create, cache_mode, handle, mode, "graphics_library",
				                                  create.stageCount == 0);
				if (probe) {
					m_on_disk = binary.has_value();
					return {};
				}
				if (binary) AuditBinaryCreation("graphics_library", key, lookup, mode, *binary);
				m_restored = binary && std::string_view(mode) == "binary";
			}
			if (probe) return {};
			const auto build = [&](vk::PipelineCreateFlags flags) {
				create.flags = flags;
				return CreateLoggedGraphicsPipeline(m_graphics.device, cache, create, handle, "graphics_library");
			};
			bool cache_restored = false;
			if (binary) {
				result = *binary;
			} else if (lookup && (!cache || !m_graphics.pipeline_cache_lookup_enabled)) {
				result = vk::Result::ePipelineCompileRequired;
			} else {
				const bool verify =
				    !lookup && cache && m_graphics.pipeline_cache_lookup_enabled && GraphicsDefects::Drawing();
				result = CreateAuditedPipeline(m_graphics, "graphics_library", key, flags, handle, build, verify, &cache_restored);
				if (cache_restored) m_restored = true;
			}
			if (!lookup && !binary && !m_restored && cache && result == vk::Result::eSuccess) {
				t_driver_cache_written = true;
			}
		}
		if (result != vk::Result::eSuccess && result != vk::Result::ePipelineCompileRequired) {
			Log::WriteToConsoleAndLog(fmt::format("[kyty-gpl] graphics pipeline library {} failed: {}\n",
			                                      static_cast<uint32_t>(part), vk::to_string(result)));
		}
		return result == vk::Result::eSuccess ? handle : vk::Pipeline {};
	}

	[[nodiscard]] uint64_t Hash(size_t stage) const {
		return m_stages[stage] != nullptr ? m_stages[stage]->info.shader_hash : uint64_t {0};
	}
	[[nodiscard]] const char* Name(size_t stage, const char* stage_name) const {
		return m_stages[stage] != nullptr ? stage_name : nullptr;
	}
	[[nodiscard]] bool Restored() const { return m_restored; }
	[[nodiscard]] bool OnDisk() const { return m_on_disk; }

	GraphicContext&                            m_graphics;
	const GraphicsPipelineKey&                 m_key;
	const std::array<const ShaderModule*, 4>& m_stages;
	std::array<const ShaderModule*, 4>        m_acquired {};
	bool                                       m_missing  = false;
	bool                                       m_restored = false;
	bool                                       m_on_disk  = false;
	bool                                       mesh       = false;
	bool                                       with_depth = false;
	vk::ShaderModule                           tess_control_shader_module = nullptr;
	vk::ShaderModule                           tess_eval_shader_module    = nullptr;
	vk::ShaderModule                           task_module                = nullptr;
	MeshLayerSpecialization                    layer_spec;
	std::array<vk::PipelineShaderStageCreateInfo, 6> shader_stages {};
	uint32_t                                         shader_stage_count = 0;
	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};
	vk::PipelineVertexInputStateCreateInfo                     vertex_input_info {};
	vk::PipelineInputAssemblyStateCreateInfo                   input_assembly {};
	vk::PipelineViewportDepthClipControlCreateInfoEXT          depth_clip_control {};
	vk::PipelineViewportStateCreateInfo                        viewport_state {};
	vk::PipelineRasterizationDepthClipStateCreateInfoEXT       clip_ext {};
	vk::PipelineRasterizationStateCreateInfo                   rasterizer {};
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	vk::PipelineMultisampleStateCreateInfo                     multisampling {};
	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	vk::PipelineColorBlendStateCreateInfo       color_blending {};
	vk::PipelineDepthStencilStateCreateInfo     depth_stencil_info {};
	std::vector<vk::DynamicState>               dynamic_states;
	vk::PipelineDynamicStateCreateInfo          dynamic_state {};
	vk::PipelineTessellationStateCreateInfo     tessellation_state {};
	vk::PipelineRenderingCreateInfo             rendering_info {};
	vk::GraphicsPipelineCreateInfo              pipeline_info {};
};

}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache,
                            bool*                                      restored) {
	GraphicsPipelineState state(graphics, key, stages, true);
	state.ApplyLayout(pipeline);
	const auto result = state.Create(driver_cache, pipeline.pipeline_layout, {}, pipeline.pipeline);
	if (restored != nullptr) *restored = state.Restored();
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, %s 0x%016" PRIx64 ", hs 0x%016" PRIx64
		     ", ds 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), state.mesh ? "ms" : "vs", state.Hash(0), state.Hash(1),
		     state.Hash(2), state.Hash(3));
	}
}

void CreateGraphicsLibraryLayout(GraphicContext& graphics, PipelineCache::Pipeline& layout,
                                 const std::array<const ShaderModule*, 4>& stages, PipelineLibraryPart part) {
	GraphicsLayoutBindings(stages, layout.native_bindings).ApplyLibrary(graphics, layout, part);
}

void CreateGraphicsPipelineLayout(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                  const GraphicsPipelineKey&,
                                  const std::array<const ShaderModule*, 4>& stages) {
	GraphicsLayoutBindings(stages, pipeline.native_bindings).Apply(graphics, pipeline);
}

vk::Result CreateGraphicsPipelineWhole(GraphicContext& graphics, const PipelineCache::Pipeline& layout,
                                       const GraphicsPipelineKey&                 key,
                                       const std::array<const ShaderModule*, 4>& stages,
                                       vk::PipelineCache cache, vk::PipelineCreateFlags flags,
                                       vk::Pipeline& out, bool* restored) {
	GraphicsPipelineState state(graphics, key, stages, true);
	const auto            result = state.Create(cache, layout.pipeline_layout, flags, out);
	if (restored != nullptr) *restored = state.Restored();
	return result;
}

bool GraphicsPipelineWholeOnDisk(GraphicContext& graphics, vk::PipelineLayout layout, const GraphicsPipelineKey& key,
                                 const std::array<const ShaderModule*, 4>& stages) {
	if (!PipelineBinariesUsable(graphics)) return false;
	GraphicsPipelineState state(graphics, key, stages, true);
	vk::Pipeline          none = nullptr;
	return state.Create(nullptr, layout, {}, none, true) == vk::Result::eSuccess;
}

BuiltGraphicsPipelineLibrary CreateGraphicsPipelineLibrary(
    GraphicContext& graphics, vk::PipelineLayout layout, bool, const GraphicsPipelineKey& key,
    const std::array<const ShaderModule*, 4>& stages, PipelineLibraryPart part, vk::PipelineCache cache,
    vk::PipelineCreateFlags flags) {
	const uint32_t acquired = part == PipelineLibraryPart::PreRasterization ? 0x7u
	                          : part == PipelineLibraryPart::FragmentShader ? 0x8u
	                                                                        : 0u;
	GraphicsPipelineState state(graphics, key, stages, part == PipelineLibraryPart::PreRasterization, acquired);
	const auto pipeline = state.CreateLibrary(layout, part, cache, flags);
	if (!pipeline) {
		return {};
	}
	return {.pipeline = pipeline, .owned_modules = state.ReleaseGeneratedModules(), .restored = state.Restored()};
}

bool GraphicsPipelineLibraryOnDisk(GraphicContext& graphics, vk::PipelineLayout layout, const GraphicsPipelineKey& key,
                                   const std::array<const ShaderModule*, 4>& stages, PipelineLibraryPart part) {
	if (!PipelineBinariesUsable(graphics) ||
	    (part != PipelineLibraryPart::PreRasterization && part != PipelineLibraryPart::FragmentShader)) {
		return false;
	}
	GraphicsPipelineState state(graphics, key, stages, part == PipelineLibraryPart::PreRasterization,
	                            part == PipelineLibraryPart::PreRasterization ? 0x7u : 0x8u);
	static_cast<void>(state.CreateLibrary(layout, part, nullptr, {}, true));
	return state.OnDisk();
}

vk::Pipeline LinkGraphicsPipeline(GraphicContext& graphics, vk::PipelineLayout layout,
                                  const GraphicsPipelineKey& key, std::span<const vk::Pipeline> libraries,
                                  vk::PipelineCreateFlags flags) {
	vk::PipelineLibraryCreateInfoKHR linked {};
	linked.libraryCount = static_cast<uint32_t>(libraries.size());
	linked.pLibraries   = libraries.data();
	vk::GraphicsPipelineCreateInfo create {};
	create.pNext        = &linked;
	create.layout       = layout;
	vk::Pipeline handle = nullptr;
	const auto link = [&](vk::PipelineCreateFlags create_flags) {
		create.flags = create_flags;
		return CreateLoggedGraphicsPipeline(graphics.device, nullptr, create, handle, "graphics_link");
	};
	const auto result = CreateAuditedPipeline(graphics, "graphics_link", PipelineCache::GraphicsPipelineKeyHash {}(key),
	                                         flags, handle, link);
	if (result != vk::Result::eSuccess) {
		MemoryTelemetry::Destroy(graphics.device, handle);
		return {};
	}
	return handle;
}
#else
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache,
                            bool*                                      restored) {
	if (restored != nullptr) *restored = false;
	const auto& rendering     = key.rendering;
	const auto& vertex_input  = key.vertex_input;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
	}

	MeshLayerSpecialization layer_spec;
	if (mesh && static_params.mesh_layer_count != 0u) {
		layer_spec.Configure(static_params.mesh_layer_base, static_params.mesh_layer_count,
		                     FragmentReadsLayer(pixel));
	}

	vk::PipelineShaderStageCreateInfo             shader_stages[4] {};
	uint32_t                                      shader_stage_count = 0;
	std::array<std::optional<ShaderModuleUse>, 4> stage_uses;
	for (size_t i = 0; i < stages.size(); i++) {
		if (const auto* stage = stages[i]; stage != nullptr) {
			stage_uses[i].emplace(graphics.device, *stage);
			const auto                    native = NativeShaderStage(stage->info.stage);
			const vk::SpecializationInfo* spec   = nullptr;
			if (native == vk::ShaderStageFlagBits::eMeshEXT) {
				spec = layer_spec.Mesh();
			} else if (native == vk::ShaderStageFlagBits::eFragment) {
				spec = layer_spec.Fragment();
			}
			shader_stages[shader_stage_count++] = {.stage               = native,
			                                       .module              = stage_uses[i]->Get(),
			                                       .pName               = "main",
			                                       .pSpecializationInfo = spec};
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;
		input_attr[index].format   = vertex.vertex_formats[index];
	}

	vk::PipelineVertexInputStateCreateInfo vertex_input_info {};
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.pNext = &depth_clip_control;

	vk::PipelineRasterizationDepthClipStateCreateInfoEXT clip_ext {};
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineRasterizationStateCreateInfo rasterizer {};
#if !defined(__APPLE__)
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	vk::PipelineMultisampleStateCreateInfo multisampling {};
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	vk::PipelineColorBlendStateCreateInfo color_blending {};
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.push_stages = vk::ShaderStageFlagBits::eFragment;
	if (task_module) {
		pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
	}
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			AddLayoutBindings(descriptor_bindings, stage->info, native_stage, pipeline.native_bindings);
			pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
			pipeline.uses_ray_query |= stage->info.info.ray_query;
			pipeline.push_stages |= native_stage;
		}
	}
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};

	std::vector<vk::DynamicState> dynamic_states {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}
	if (graphics.dynamic_depth_clip_enabled) {
		dynamic_states.push_back(vk::DynamicState::eDepthClipEnableEXT);
	}

	vk::PipelineDynamicStateCreateInfo dynamic_state {};
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	vk::GraphicsPipelineCreateInfo  pipeline_info {};
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState   = &multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState    = &color_blending;
	pipeline_info.pDynamicState       = &dynamic_state;
	pipeline_info.layout              = pipeline.pipeline_layout;

	const auto hash = [&](size_t stage) {
		return stages[stage] != nullptr ? stages[stage]->info.shader_hash : uint64_t {0};
	};
	const auto name = [&](size_t stage, const char* stage_name) {
		return stages[stage] != nullptr ? stage_name : nullptr;
	};
	vk::Result result = vk::Result::eSuccess;
	t_driver_cache_written = false;
	{
		const ScopedDriverCreation creation(
		    {name(0, mesh ? "ms" : "vs"), name(1, "hs"), name(2, "ds"), name(3, "ps")},
		    {hash(0), hash(1), hash(2), hash(3)});
		result = MemoryTelemetry::Create(graphics.device, driver_cache, pipeline_info, pipeline.pipeline);
	}
	if (result == vk::Result::eSuccess && graphics.fn_get_shader_info && mesh && pixel) {
		result = PadMeshPipeline(graphics, vertex, shader_stages[0], driver_cache, pipeline_info, pipeline.pipeline,
		                         static_params.mesh_layer_base, static_params.mesh_layer_count);
	}
	if (driver_cache && result == vk::Result::eSuccess) {
		t_driver_cache_written = true;
	}
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, %s 0x%016" PRIx64 ", hs 0x%016" PRIx64
		     ", ds 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), mesh ? "ms" : "vs", hash(0), hash(1), hash(2), hash(3));
	}

	graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
	graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
	graphics.device.destroyShaderModule(task_module, nullptr);
}

#endif

vk::Result CreateComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                 const ShaderModule& module, vk::PipelineCache driver_cache,
                                 ComputePipelineCacheMode cache_mode, std::chrono::nanoseconds* driver_time) {
	const bool lookup = cache_mode == ComputePipelineCacheMode::Lookup;
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	const ShaderModuleUse module_use(graphics.device, module);
	if (!module_use.Get()) return vk::Result::eErrorInitializationFailed;
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = module_use.Get();
	comp_shader_stage_info.pName  = "main";
	const auto wave_size = module.info.wave_size;
	if (graphics.compute_subgroup_size_control_enabled &&
	    wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.native_bindings = module.info.table_mode;
	AddGraphicsLayoutBindings(descriptor_bindings, module.info, vk::ShaderStageFlagBits::eCompute, module.info.table_mode);
	pipeline.uses_image_heap     = module.info.info.uses_image_heap;
	pipeline.uses_runtime_tables = module.info.bindings.UsesRuntimeTables();
	pipeline.uses_ray_query      = module.info.info.ray_query;
	pipeline.push_stages         = vk::ShaderStageFlagBits::eCompute;
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::ComputePipelineCreateInfo info {};
	if (module.info.info.uses_gds) {
		info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
	}
	if (lookup) {
		info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = pipeline.pipeline_layout;

	using Clock = std::chrono::steady_clock;
	bool timing = driver_time != nullptr;
#if defined(ANYPS5_KYTY)
	static const auto log_ms = []() -> std::optional<int64_t> {
		const char* value = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
		if (value == nullptr) {
			return std::nullopt;
		}
		return std::strtoll(value, nullptr, 10);
	}();
	timing = timing || log_ms.has_value();
#endif
	Clock::time_point finished {};
	Clock::duration elapsed {};
	vk::Result result;
#if defined(ANYPS5_KYTY)
	const char* mode = lookup ? "lookup" : "create";
#endif
	{
		const ScopedDriverCreation creation({"cs", nullptr, nullptr, nullptr},
		                                    {module.info.shader_hash, 0, 0, 0});
		if (!lookup) {
			t_driver_cache_written  = false;
			t_pipeline_binary_saved = false;
		}
		const auto started = timing ? Clock::now() : Clock::time_point {};
#if defined(ANYPS5_KYTY)
		t_driver_creation.words = module.spirv_words;
		t_driver_creation.module = module.id;
		const bool driver_lookup = lookup && graphics.pipeline_cache_lookup_enabled && driver_cache;
		std::optional<vk::Result> binary;
		if (PipelineBinariesUsable(graphics)) {
			binary = CreatePipelineWithBinary(graphics, info, cache_mode, pipeline.pipeline, mode, "compute", false,
			                                  module.info.shader_hash);
		}
		const bool probe = cache_mode == ComputePipelineCacheMode::Probe;
		if (binary) {
			if (!probe) AuditBinaryCreation("compute", module.id, lookup, mode, *binary);
			result = *binary;
		} else if (probe || (lookup && !driver_lookup)) {
			result = vk::Result::ePipelineCompileRequired;
		} else {
			const auto create = [&](vk::PipelineCreateFlags flags) {
				info.flags = flags;
				const auto call = [&] { return MemoryTelemetry::Create(graphics.device, driver_cache, info, pipeline.pipeline); };
				if (flags & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired) return call();
				ReportComputeCompileDefect(graphics, module.info.shader_hash);
				DriverClock::duration elapsed {};
				const auto result = TimeDriverCall(call, elapsed);
				const char* binary_state = PipelineBinariesUsable(graphics) ? "failed" : "off";
				const char* cache = cache_mode == ComputePipelineCacheMode::KnownMiss ? "miss"
				                    : driver_cache                                     ? "direct"
				                                                                       : "none";
				LogDriverCompile("compute", "-", binary_state, cache, elapsed, result, false);
				return result;
			};
			const bool verify = !lookup && cache_mode == ComputePipelineCacheMode::Full && driver_cache &&
			                    GuestComputeCompileDiagnosticsOn(graphics);
			bool       cache_restored = false;
			result = CreateAuditedPipeline(graphics, "compute", module.id, info.flags, pipeline.pipeline, create, verify,
			                               &cache_restored);
			if (!lookup && !cache_restored && driver_cache && result == vk::Result::eSuccess) {
				t_driver_cache_written = true;
			}
		}
#else
		result = MemoryTelemetry::Create(graphics.device, driver_cache, info, pipeline.pipeline);
		if (!lookup && driver_cache && result == vk::Result::eSuccess) {
			t_driver_cache_written = true;
		}
#endif
		if (timing) {
			finished = Clock::now();
			elapsed  = finished - started;
		}
	}
	if (driver_time != nullptr) {
		*driver_time = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed);
	}
#if defined(ANYPS5_KYTY)
	if (lookup && result == vk::Result::eSuccess) t_last_binary_lookup.pending_known_miss = false;
	if (log_ms && std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= *log_ms) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-gpl] compute-driver {:.6f} s 0x{:016x} module={} spirv_words={} mode={} result={} @{}\n",
		    std::chrono::duration<double>(elapsed).count(), module.info.shader_hash, module.id,
		    module.spirv_words, mode, vk::to_string(result),
		    finished.time_since_epoch().count()));
	}
#endif
	return result;
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            ComputePipelineCacheMode cache_mode) {
	const auto result = CreateComputePipeline(graphics, pipeline, module, driver_cache, cache_mode);
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateComputePipelines failed: %s, cs 0x%016" PRIx64 "\n", vk::to_string(result).c_str(),
		     module.info.shader_hash);
	}
}

#if defined(ANYPS5_KYTY)
bool ComputePipelineOnDisk(GraphicContext& graphics, const ShaderModule& module) {
	if (!PipelineBinariesUsable(graphics)) return false;
	PipelineCache::Pipeline probe;
	const bool found = CreateComputePipeline(graphics, probe, module, nullptr, ComputePipelineCacheMode::Probe) ==
	                   vk::Result::eSuccess;
	MemoryTelemetry::Destroy(graphics.device, probe.pipeline);
	graphics.device.destroyPipelineLayout(probe.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(probe.descriptor_set_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(probe.fragment_set_layout, nullptr);
	return found;
}
#endif

bool FindComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                         const ShaderModule& module, vk::PipelineCache cache, vk::Result* lookup_result) {
	if (lookup_result != nullptr) *lookup_result = vk::Result::eErrorFeatureNotPresent;
	if (graphics.precache_rebuild_vulkan) return false;
	const bool driver_lookup = graphics.pipeline_cache_lookup_enabled && cache != nullptr;
#if defined(ANYPS5_KYTY)
	if (!driver_lookup && !PipelineBinariesUsable(graphics)) {
		return false;
	}
#else
	if (!driver_lookup) {
		return false;
	}
#endif
#if defined(ANYPS5_KYTY)
	if (lookup_result != nullptr) t_last_binary_lookup.pending_known_miss = false;
#endif
	const auto result = CreateComputePipeline(graphics, pipeline, module, cache, ComputePipelineCacheMode::Lookup);
	if (lookup_result != nullptr) {
		*lookup_result = result;
#if defined(ANYPS5_KYTY)
		const auto binary_result = t_last_binary_lookup.pending_known_miss ? t_last_binary_lookup.lookup.result
		                                                                  : vk::Result::eSuccess;
		if (result == vk::Result::ePipelineCompileRequired) {
			if (static_cast<VkResult>(binary_result) < VK_SUCCESS) {
				*lookup_result = binary_result;
			} else if (!driver_lookup && binary_result != vk::Result::ePipelineCompileRequired) {
				*lookup_result = vk::Result::eErrorFeatureNotPresent;
			}
		}
#endif
	}
	if (result == vk::Result::eSuccess && pipeline.pipeline != nullptr) {
		return true;
	}
	MemoryTelemetry::Destroy(graphics.device, pipeline.pipeline);
	graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
	pipeline = {};
	return false;
}

}
