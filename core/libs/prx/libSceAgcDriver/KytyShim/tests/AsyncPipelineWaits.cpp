#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"
#include "TestVulkanDevice.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#include "common/skipLog.h"
#include "common/threads.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "prx/libc/include/Shutdown.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"
#if defined(__linux__)
#include "../src/Faults.hpp"
#endif

#include <spirv-tools/libspirv.hpp>
#include <xxhash.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <csignal>
#include <time.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

struct PipelineCacheTestAccess {
	using Clock = std::chrono::steady_clock;

	static auto HoldCompilationSlot(PipelineCache& cache) { return cache.AdmitWorker({}, 0, false); }
	static bool WaitForOptimization(PipelineCache& cache, std::stop_token stop) {
		return static_cast<bool>(cache.AdmitOptimization(stop, 100'000));
	}
	static vk::PipelineCache CheckpointTo(PipelineCache& cache, const std::filesystem::path& path) {
		if (!cache.m_driver_cache &&
		    MemoryTelemetry::Create(cache.m_graphics.device, vk::PipelineCacheCreateInfo {}, cache.m_driver_cache) != vk::Result::eSuccess) {
			return {};
		}
		cache.m_driver_cache_path = path;
		cache.CheckpointDriverCache();
		return cache.m_driver_cache;
	}
	static bool AsyncWorkersRunning(const PipelineCache& cache) { return !cache.m_async_threads.empty(); }
	static void QueueComputeAhead(PipelineCache& cache, const ShaderModule& module) {
		cache.CreateComputePipelineAhead(module);
	}
	static void MarkGraphicsPending(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		cache.m_async_pending_graphics.insert(key);
	}
	static void FinishGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
		{
			std::lock_guard lock(cache.m_async_mutex);
			cache.m_async_failed_graphics.insert(key);
			cache.m_async_pending_graphics.erase(key);
		}
		cache.m_async_finished.notify_all();
	}
	static bool WaitGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                         std::optional<Clock::time_point> until) {
		std::unique_lock lock(cache.m_async_mutex);
		return cache.WaitGraphicsPipeline(lock, key, until);
	}
	static void StopAsync(PipelineCache& cache) { cache.StopAsyncPipelines(); }
	static bool CompileGraphics(PipelineCache& cache, PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const std::array<const ShaderModule*, 4>& stages) {
		return cache.CompileGraphicsPipeline(pipeline, key, stages);
	}
	static bool FindGraphics(PipelineCache& cache, PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
	                         const std::array<const ShaderModule*, 4>& stages) {
		return cache.CreateGraphicsPipelineNow(pipeline, key, stages, PipelineCache::GraphicsProbe::Whole);
	}
	static bool WarmGraphicsShaderLibraries(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                        const PipelineLibraries::Stages& stages) {
		return cache.m_libraries->PrepareRecorded(key, stages, true) && cache.m_libraries->Linkable(key, stages);
	}
	static void QueueAwaitedGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                 const PipelineLibraries::Stages& stages) {
		MarkGraphicsPending(cache, key);
		cache.QueueAsyncPipeline({.key = key, .stages = stages, .awaited = true});
	}
	static std::shared_ptr<void> HoldBackgroundSlots(PipelineCache& cache, uint32_t count, std::stop_token stop) {
		auto held = std::make_shared<std::vector<std::unique_ptr<PipelineCache::CompilationTicket>>>();
		for (uint32_t i = 0; i < count; ++i) {
			held->emplace_back(new PipelineCache::CompilationTicket(cache.AdmitOptimization(stop, 1)));
			if (!*held->back()) return nullptr;
		}
		return held;
	}
	static void QueueStartupCompute(PipelineCache& cache, const ShaderModule& module) {
		cache.m_restore_jobs.push_back({.compute = true, .module = &module});
	}
	static void QueueStartupGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                 const std::array<const ShaderModule*, 4>& stages) {
		cache.m_restore_jobs.push_back({.key = key, .stages = stages});
	}
	static void StartStartupJobs(PipelineCache& cache) {
		cache.m_manifest_warm = true;
		cache.m_async_handoff = true;
		cache.StartManifestWorkers();
	}
	static void CloseManifest(PipelineCache& cache) { cache.CloseManifest(); }
	static bool ComputeQueued(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return std::ranges::any_of(cache.m_async_jobs,
		                           [id](const auto& job) { return job.compute && job.module->id == id; });
	}
	static bool ComputePending(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_pending_compute.contains(id);
	}
	static bool GraphicsPending(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_pending_graphics.contains(key);
	}
	static bool GraphicsReady(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready.contains(key);
	}
	static bool WantGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.WantManifestGraphics(key);
	}
	static PipelineCache::ManifestBacklog Backlog(const PipelineCache& cache) { return cache.GetManifestBacklog(); }
	static bool UseDriverCache(PipelineCache& cache) {
		if (!cache.m_graphics.pipeline_cache_lookup_enabled) return false;
		return cache.m_driver_cache || MemoryTelemetry::Create(cache.m_graphics.device, vk::PipelineCacheCreateInfo {},
		                                                       cache.m_driver_cache) == vk::Result::eSuccess;
	}
	static vk::PipelineCache DriverCache(const PipelineCache& cache) { return cache.m_driver_cache; }
	static void InstallDriverCache(PipelineCache& cache, vk::PipelineCache driver_cache) {
		MemoryTelemetry::Destroy(cache.m_graphics.device, cache.m_driver_cache);
		cache.m_driver_cache = driver_cache;
	}
	static void WarmDriverCache(PipelineCache& cache, const ShaderModule& module) {
		PipelineCache::Pipeline pipeline;
		CreatePipelineInternal(cache.m_graphics, pipeline, module, cache.m_driver_cache, ComputePipelineCacheMode::Full);
		cache.DestroyPreparedPipeline(pipeline);
	}
	static bool ComputeReady(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready_compute.contains(id) || cache.m_released_compute.contains(id);
	}
	struct Retained {
		bool compute_kept      = false;
		bool compute_released  = false;
		bool graphics_kept     = false;
		bool graphics_released = false;
	};
	static Retained RetainedOf(PipelineCache& cache, uint64_t id, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return {.compute_kept      = cache.m_async_ready_compute.contains(id),
		        .compute_released  = cache.m_released_compute.contains(id),
		        .graphics_kept     = cache.m_async_ready.contains(key),
		        .graphics_released = cache.m_released_graphics.contains(key)};
	}
	static bool ReadyAtFirstUse(PipelineCache& cache, const ShaderModule& module) {
		return cache.ComputePipelineReady(module);
	}
	static std::pair<uint32_t, uint32_t> StartupJobs(const PipelineCache& cache) {
		const auto backlog = cache.GetManifestBacklog();
		return {backlog.startup_done, backlog.startup_total};
	}
	static bool ContainsRuntimeStride(const PipelineCache& cache, uint64_t hash) {
		return cache.RuntimeStride(ShaderType::Compute, hash);
	}
	static void ApplyDecideRuntimeStrides(PipelineCache& cache, std::span<PipelineManifest*> manifests) {
		cache.DecideRuntimeStrides(manifests);
	}
	static void AppendComputeModule(PipelineCache& cache, uint64_t hash, uint64_t id,
	                                const std::vector<uint32_t>& spirv) {
		ShaderModule module;
		module.id               = id;
		module.info.stage       = ShaderType::Compute;
		module.info.shader_hash = hash;
		module.bvh              = ShaderBvh::None;
		module.rt_mode          = 0;
		module.spirv_words      = static_cast<uint32_t>(spirv.size());
		ShaderRecompiler::IR::ResourcePlan plan;
		std::vector<uint8_t>               record;
		if (EncodeModuleRecord(ShaderType::Compute, hash, 0u, {}, plan, module, spirv, {}, record)) {
			cache.m_store.Append(std::move(record));
		}
	}
	static size_t ComputeModuleCount(const PipelineCache& cache, uint64_t hash) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const PipelineCache::ProgramKey key {.stage = ShaderType::Compute, .hash = hash};
		const auto it = cache.m_program_cache.find(key);
		return it != cache.m_program_cache.end() ? it->second.modules.size() : 0u;
	}
	static void RecordManifestModule(PipelineCache& cache, const std::filesystem::path& path, ManifestModule module) {
		cache.RecordManifestModuleForTest(path, std::move(module));
	}
	static const ShaderModule* SeedGenericGraphicsProgram(
	    PipelineCache& cache, const ShaderParams& params, const ShaderPixelInputInfo& input,
	    std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> plan,
	    const ShaderRecompiler::IR::ResourceSpecialization&       specialization) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		ShaderProgramKey key {};
		SetShaderLookupKey(key, params, input, false, {.generic_graphics = true});
		PipelineCache::Program program;
		program.resource_plan = std::move(plan);
		ShaderModule module;
		module.id                            = 0x77770001ull;
		module.info.stage                    = ShaderType::Pixel;
		module.info.shader_hash              = params.hash;
		module.info.bindings.generic_graphics = true;
		module.specialization                = specialization;
		program.modules.push_back(std::move(module));
		auto [it, inserted] = cache.m_program_cache.emplace(key, std::move(program));
		return &it->second.modules.front();
	}
	static const ShaderModule* GetGenericGraphicsProgramUnlocked(
	    PipelineCache& cache, const ShaderParams& params, ShaderPixelInputInfo& input,
	    uint32_t& push_data_cursor) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const bool previous = PipelineCache::SetExecuteUnlockedForTest(true);
		cache.LockPrograms();
		const auto* result = cache.GetProgram(params, input, push_data_cursor, true);
		cache.UnlockPrograms();
		(void)PipelineCache::SetExecuteUnlockedForTest(previous);
		return result;
	}
	static void TryAcquireAndReleaseProgramLock(PipelineCache& cache) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		cache.LockPrograms();
		cache.UnlockPrograms();
	}
	struct RuntimeRoutingState {
		bool found                   = false;
		bool modules_empty           = false;
		bool prefer_runtime_samplers = false;
		bool prefer_runtime_buffers  = false;
		bool serve_runtime_samplers  = false;
	};
	static RuntimeRoutingState ProgramRouting(const PipelineCache& cache, ShaderType stage, uint64_t hash,
	                                          bool runtime_buffers = false, bool runtime_samplers = false,
	                                          bool generic = false) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		for (const auto& [key, program]: cache.m_program_cache) {
			if (key.stage != stage || key.hash != hash) continue;
			const auto switches = RuntimeDescriptorSwitches(key.static_state);
			if (switches.runtime_buffers == runtime_buffers &&
			    switches.runtime_samplers == runtime_samplers &&
			    switches.generic_graphics == generic) {
				return {.found                   = true,
				        .modules_empty           = program.modules.empty(),
				        .prefer_runtime_samplers = program.prefer_runtime_samplers,
				        .prefer_runtime_buffers  = program.prefer_runtime_buffers,
				        .serve_runtime_samplers  = program.serve_runtime_samplers};
			}
		}
		return {};
	}
	static void SetProgramSkipDispatch(PipelineCache& cache, ShaderType stage, uint64_t hash,
	                                   bool runtime_buffers, bool runtime_samplers, bool skip)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS {
		for (auto& [key, program]: cache.m_program_cache) {
			if (key.stage != stage || key.hash != hash) continue;
			const auto switches = RuntimeDescriptorSwitches(key.static_state);
			if (switches.runtime_buffers == runtime_buffers &&
			    switches.runtime_samplers == runtime_samplers &&
			    !switches.generic_graphics) {
				program.skip_dispatch = skip;
			}
		}
	}
	static bool ResolveGraphics(PipelineCache& cache, const HW::Context& context, const HW::UserConfig& user_config,
	                            const HW::Shader& shaders, DrawRenderState& state, bool prefer_generic)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS {
		return cache.ResolveGraphicsPrograms(context, user_config, shaders, state, nullptr, prefer_generic);
	}
	static const ShaderModule* SeedGraphicsProgram(
	    PipelineCache& cache, const ShaderParams& params, const ShaderPixelInputInfo& input,
	    std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> plan,
	    const ShaderRecompiler::IR::ResourceSpecialization& specialization, bool generic_graphics,
	    bool has_flat_srt, std::optional<uint32_t> cpu_consumed_slot,
	    uint32_t push_data_cursor) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		ShaderProgramKey        key {};
		const ShaderKeySwitches switches {
		    .lane_pairs       = cache.m_lane_pairs,
		    .generic_graphics = generic_graphics,
		    .runtime_buffers  = cache.m_runtime_buffers,
		    .runtime_samplers = cache.m_runtime_samplers,
		};
		SetShaderLookupKey(key, params, input, cache.m_guest_traversal, switches);
		PipelineCache::Program program;
		program.resource_plan = std::move(plan);
		ShaderModule module;
		module.id                             = generic_graphics ? 0x77770002ull : 0x77770003ull;
		module.info.stage                     = ShaderType::Pixel;
		module.info.shader_hash               = params.hash;
		module.info.bindings.generic_graphics = generic_graphics;
		module.info.bindings.descriptor_counts[static_cast<size_t>(
		    ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt)] = has_flat_srt ? 1u : 0u;
		module.info.bindings.push_data_start_dword =
		    ShaderRecompiler::IR::PushData::StartFor(push_data_cursor, module.info.bindings.ShaderDataDwords());
		if (cpu_consumed_slot.has_value()) {
			module.info.info.address_bases.push_back({*cpu_consumed_slot, *cpu_consumed_slot});
		}
		module.specialization = specialization;
		program.modules.push_back(std::move(module));
		auto [it, inserted] = cache.m_program_cache.insert_or_assign(key, std::move(program));
		return &it->second.modules.front();
	}
	static const ShaderModule* GetGraphicsProgramUnlocked(
	    PipelineCache& cache, const ShaderParams& params, ShaderPixelInputInfo& input, uint32_t& push_data_cursor,
	    bool prefer_generic) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const bool previous = PipelineCache::SetExecuteUnlockedForTest(true);
		cache.LockPrograms();
		const auto* result = cache.GetProgram(params, input, push_data_cursor, prefer_generic);
		cache.UnlockPrograms();
		(void)PipelineCache::SetExecuteUnlockedForTest(previous);
		return result;
	}
	struct MemoryOverrideState {
		bool     enabled        = false;
		uint64_t budget         = 0;
		uint64_t usage          = 0;
		uint64_t pipeline_bytes = 0;
	};
	static MemoryOverrideState SetSimulatedPressure(GraphicContext& graphics, uint64_t budget, uint64_t usage,
	                                                uint64_t pipeline_bytes) {
		MemoryOverrideState prev {
		    .enabled        = graphics.m_memory_override_enabled.load(std::memory_order_relaxed),
		    .budget         = graphics.m_memory_budget_override.load(std::memory_order_relaxed),
		    .usage          = graphics.m_memory_usage_override.load(std::memory_order_relaxed),
		    .pipeline_bytes = graphics.driver_pipeline_bytes_override,
		};
		graphics.m_memory_override_enabled.store(true, std::memory_order_relaxed);
		graphics.m_memory_budget_override.store(budget, std::memory_order_relaxed);
		graphics.m_memory_usage_override.store(usage, std::memory_order_relaxed);
		graphics.driver_pipeline_bytes_override = pipeline_bytes;
		return prev;
	}
	static void RestoreSimulatedPressure(GraphicContext& graphics, const MemoryOverrideState& prev) {
		graphics.m_memory_override_enabled.store(prev.enabled, std::memory_order_relaxed);
		graphics.m_memory_budget_override.store(prev.budget, std::memory_order_relaxed);
		graphics.m_memory_usage_override.store(prev.usage, std::memory_order_relaxed);
		graphics.driver_pipeline_bytes_override = prev.pipeline_bytes;
	}
	static PipelineCache::Pipeline* InsertGraphicsPipeline(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                                       PipelineCache::Pipeline pipeline) {
		return &cache.m_graphics_pipelines.insert_or_assign(key, std::move(pipeline)).first->second;
	}
	static bool HasGraphicsPipeline(const PipelineCache& cache, const GraphicsPipelineKey& key) {
		return cache.m_graphics_pipelines.contains(key);
	}
	static bool HasReleasedGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_released_graphics.contains(key);
	}
	static void ResetTrimTimers(PipelineCache& cache) {
#if defined(ANYPS5_KYTY)
		cache.m_last_pipeline_trim       = {};
		cache.m_last_pipeline_evict      = {};
		cache.m_last_pipeline_trim_frame = 0;
		cache.m_avg_frame_ms             = 0;
#else
		(void)cache;
#endif
	}
	static void BindAllGraphicsHolders(PipelineCache& cache, RenderExecutor& executor, const GraphicsPipelineKey& key,
	                                   PipelineCache::Pipeline* pipeline, uint64_t template_key,
	                                   vk::DescriptorUpdateTemplate commit_template) {
		cache.m_last_graphics_key      = key;
		cache.m_last_graphics_pipeline = pipeline;
		executor.m_prepared_graphics_pipeline = pipeline;
		if (executor.m_draw_templates == nullptr) {
			executor.m_draw_templates = std::make_unique<DrawTemplateTable>();
		}
		auto& draw_template    = executor.m_draw_templates->Insert(template_key);
		draw_template.pipeline = pipeline;
		executor.BindThinDrawForTest(pipeline->pipeline, &pipeline->last_use);
		if (commit_template) {
			executor.m_commit_templates.insert_or_assign(template_key, commit_template);
		}
	}
	struct HolderState {
		bool last_graphics_cleared = false;
		bool prepared_cleared      = false;
		bool draw_template_cleared = false;
		bool thin_draw_cleared     = false;
		bool commit_cleared        = false;
	};
	static HolderState CheckHoldersCleared(const PipelineCache& cache, const RenderExecutor& executor,
	                                       uint64_t template_key) {
		return {
		    .last_graphics_cleared = cache.m_last_graphics_pipeline == nullptr,
		    .prepared_cleared      = executor.m_prepared_graphics_pipeline == nullptr,
		    .draw_template_cleared = executor.m_draw_templates == nullptr ||
		                             executor.m_draw_templates->Find(template_key) == nullptr,
		    .thin_draw_cleared = executor.ThinDrawEntryCountForTest() == 0,
		    .commit_cleared    = executor.m_commit_templates.empty(),
		};
	}
	static PipelineCache::Pipeline* RestoreReleasedGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                                        const std::array<const ShaderModule*, 4>& stages) {
		if (!cache.TakeReleasedGraphics(key)) return nullptr;
		PipelineCache::Pipeline created;
		if (!cache.CreateGraphicsPipelineNow(created, key, stages, PipelineCache::GraphicsProbe::CachedLibraries)) {
			return nullptr;
		}
		created.stored           = true;
		created.cache_restorable = true;
		auto& ready              = cache.m_graphics_pipelines.try_emplace(key, created).first->second;
		cache.m_last_graphics_key      = key;
		cache.m_last_graphics_pipeline = &ready;
		return &ready;
	}
};

}

namespace {

using namespace Libs::Graphics;
using Access = PipelineCacheTestAccess;
using namespace std::chrono_literals;

constexpr const char* Name = "kyty_shim_async_pipeline_waits";

constexpr auto Asleep  = 300ms;
constexpr auto Woken   = 10s;
constexpr double MaxCpuMs = 60.0;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

void Require(bool condition, const std::string& what) {
	if (!condition) throw std::runtime_error(what);
}

bool WaitForGuestRelease(PipelineCache& cache, uint32_t& done, uint32_t& total, bool& paused) {
	const auto deadline = std::chrono::steady_clock::now() + Woken;
	while (!cache.WaitForStartupManifest(250ms, done, total, paused)) {
		if (std::chrono::steady_clock::now() >= deadline) return false;
	}
	return true;
}

double ThreadCpuMs() {
#if defined(_WIN32)
	FILETIME created {}, exited {}, kernel {}, user {};
	if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return 0.0;
	const auto ticks = [](const FILETIME& time) {
		return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
	};
	return static_cast<double>(ticks(kernel) + ticks(user)) / 1e4;
#else
	timespec now {};
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
	return static_cast<double>(now.tv_sec) * 1e3 + static_cast<double>(now.tv_nsec) / 1e6;
#endif
}

struct Gate {
	PFN_vkCreateComputePipelines   real = nullptr;
	std::mutex                     mutex;
	std::condition_variable        changed;
	bool                           open    = true;
	uint32_t                       entered = 0;
	std::vector<std::thread::id>   creators;
};

Gate g_gate;

struct DriverGate {
	std::mutex              mutex;
	std::condition_variable changed;
	bool                    open    = true;
	uint32_t                entered = 0;

	void Pass() {
		std::unique_lock lock(mutex);
		if (open) return;
		entered++;
		changed.notify_all();
		changed.wait(lock, [this] { return open; });
	}
	void Set(bool value) {
		{
			std::lock_guard lock(mutex);
			open = value;
		}
		changed.notify_all();
	}
	uint32_t Entered() {
		std::lock_guard lock(mutex);
		return entered;
	}
	bool WaitEntered(uint32_t from) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return entered > from; });
	}
};

DriverGate                       g_graphics_gate;
DriverGate                       g_module_gate;
PFN_vkCreateGraphicsPipelines    g_create_graphics_pipelines = nullptr;
thread_local bool                t_module_pass = false;
bool                             g_driver_misses_lookups = false;

struct CachedPipeline {
	VkPipelineCache               cache = VK_NULL_HANDLE;
	std::array<VkShaderModule, 6> modules {};

	bool operator==(const CachedPipeline&) const = default;
};

bool WholeGraphics(const VkGraphicsPipelineCreateInfo& info) {
	if (info.stageCount == 0 || (info.flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0) return false;
	for (const auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next != nullptr; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) return false;
	}
	return true;
}

CachedPipeline CachedGraphics(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info) {
	CachedPipeline pipeline {.cache = cache};
	const auto     count = std::min<size_t>(info.stageCount, pipeline.modules.size());
	for (size_t i = 0; i < count; ++i) pipeline.modules[i] = info.pStages[i].module;
	return pipeline;
}

VKAPI_ATTR VkResult VKAPI_CALL GatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                           const VkComputePipelineCreateInfo* infos,
                                                           const VkAllocationCallbacks*       allocator,
                                                           VkPipeline*                        pipelines) {
	{
		std::unique_lock lock(g_gate.mutex);
		g_gate.entered++;
		g_gate.creators.push_back(std::this_thread::get_id());
		g_gate.changed.notify_all();
		g_gate.changed.wait(lock, [] { return g_gate.open; });
	}
	return g_gate.real(device, cache, count, infos, allocator, pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL GatedCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                            const VkGraphicsPipelineCreateInfo* infos,
                                                            const VkAllocationCallbacks*        allocator,
                                                            VkPipeline*                         pipelines) {
	g_graphics_gate.Pass();
	return g_create_graphics_pipelines(device, cache, count, infos, allocator, pipelines);
}

struct StartupGate {
	enum class GraphicsProbe { Native, LibraryHit, LibraryMiss };

	std::mutex                                           mutex;
	std::condition_variable                              changed;
	std::unordered_set<VkShaderModule>                   created;
	bool                                                 graphics_open    = true;
	uint32_t                                             graphics_entered = 0;
	uint32_t                                             graphics_created = 0;
	uint32_t                                             graphics_lookups = 0;
	uint32_t                                             graphics_link_lookups = 0;
	GraphicsProbe                                        graphics_probe = GraphicsProbe::Native;
	VkPipelineCache                                      graphics_cache   = VK_NULL_HANDLE;
	std::vector<CachedPipeline>                          stored;

	void Reset() {
		std::lock_guard lock(mutex);
		created.clear();
		stored.clear();
		graphics_open    = true;
		graphics_entered = 0;
		graphics_created = 0;
		graphics_lookups = 0;
		graphics_link_lookups = 0;
		graphics_probe = GraphicsProbe::Native;
		graphics_cache   = VK_NULL_HANDLE;
	}
	void SetGraphics(bool open) {
		{
			std::lock_guard lock(mutex);
			graphics_open = open;
		}
		changed.notify_all();
	}
	bool Created(VkShaderModule module) {
		std::lock_guard lock(mutex);
		return created.contains(module);
	}
	bool WaitGraphicsEntered(uint32_t count) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return graphics_entered >= count; });
	}
	uint32_t GraphicsCreated() {
		std::lock_guard lock(mutex);
		return graphics_created;
	}
};

StartupGate g_startup_gate;

VKAPI_ATTR VkResult VKAPI_CALL StartupGatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                  const VkComputePipelineCreateInfo* infos,
                                                                  const VkAllocationCallbacks*       allocator,
                                                                  VkPipeline*                        pipelines) {
	{
		std::lock_guard lock(g_startup_gate.mutex);
		for (uint32_t i = 0; i < count; ++i) g_startup_gate.created.insert(infos[i].stage.module);
	}
	g_startup_gate.changed.notify_all();
	return g_gate.real(device, cache, count, infos, allocator, pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL StartupGatedCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                   const VkGraphicsPipelineCreateInfo* infos,
                                                                   const VkAllocationCallbacks*        allocator,
                                                                   VkPipeline*                         pipelines) {
	StartupGate::GraphicsProbe probe;
	{
		std::unique_lock lock(g_startup_gate.mutex);
		++g_startup_gate.graphics_entered;
		g_startup_gate.changed.notify_all();
		g_startup_gate.changed.wait(lock, [] { return g_startup_gate.graphics_open; });
		g_startup_gate.graphics_created += count;
		g_startup_gate.graphics_cache = cache;
		probe = g_startup_gate.graphics_probe;
		for (uint32_t i = 0; i < count; ++i) {
			if (!(infos[i].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)) continue;
			++g_startup_gate.graphics_lookups;
			const auto* chain = static_cast<const VkBaseInStructure*>(infos[i].pNext);
			if (chain != nullptr && chain->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR)
				++g_startup_gate.graphics_link_lookups;
		}
	}
	g_startup_gate.changed.notify_all();
	if (probe != StartupGate::GraphicsProbe::Native && count == 1 &&
	    (infos[0].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)) {
		const auto* chain = static_cast<const VkBaseInStructure*>(infos[0].pNext);
		const bool library_or_link = chain != nullptr &&
		    (chain->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT ||
		     chain->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR);
		if (!library_or_link || probe == StartupGate::GraphicsProbe::LibraryMiss) {
			pipelines[0] = VK_NULL_HANDLE;
			return VK_PIPELINE_COMPILE_REQUIRED;
		}
		auto info = infos[0];
		info.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
		return g_create_graphics_pipelines(device, cache, count, &info, allocator, pipelines);
	}
	const auto result = g_create_graphics_pipelines(device, cache, count, infos, allocator, pipelines);
	if (!g_driver_misses_lookups || count != 1 || cache == VK_NULL_HANDLE || !WholeGraphics(infos[0])) return result;
	const auto cached = CachedGraphics(cache, infos[0]);
	{
		std::lock_guard lock(g_startup_gate.mutex);
		auto&           stored = g_startup_gate.stored;
		if (!(infos[0].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)) {
			if (result == VK_SUCCESS) stored.push_back(cached);
			return result;
		}
		if (result != VK_PIPELINE_COMPILE_REQUIRED || std::ranges::find(stored, cached) == stored.end()) return result;
	}
	auto info = infos[0];
	info.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
	return g_create_graphics_pipelines(device, cache, count, &info, allocator, pipelines);
}

struct LoadGate {
	std::mutex                         mutex;
	std::condition_variable            changed;
	std::unordered_set<VkShaderModule> misses;
	std::unordered_set<VkShaderModule> held_lookups;
	std::unordered_set<VkShaderModule> passed;
	std::unordered_set<VkShaderModule> entered;
	std::unordered_set<VkShaderModule> compiled;
	std::vector<CachedPipeline>        stored;
	bool                               open           = true;
	uint32_t                           compiling      = 0;
	uint32_t                           most_compiling = 0;

	void Reset() {
		std::lock_guard lock(mutex);
		misses.clear();
		held_lookups.clear();
		passed.clear();
		entered.clear();
		compiled.clear();
		stored.clear();
		open           = false;
		compiling      = 0;
		most_compiling = 0;
	}
	void Open() {
		{
			std::lock_guard lock(mutex);
			open = true;
		}
		changed.notify_all();
	}
	void Pass(VkShaderModule module) {
		{
			std::lock_guard lock(mutex);
			passed.insert(module);
		}
		changed.notify_all();
	}
	bool WaitEntered(VkShaderModule module) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return entered.contains(module); });
	}
	bool WaitCompiling(uint32_t count) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return compiling >= count; });
	}
	bool Stored(const CachedPipeline& pipeline) {
		std::lock_guard lock(mutex);
		return std::ranges::find(stored, pipeline) != stored.end();
	}
};

LoadGate g_load_gate;

VKAPI_ATTR VkResult VKAPI_CALL LoadGatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                               const VkComputePipelineCreateInfo* infos,
                                                               const VkAllocationCallbacks*       allocator,
                                                               VkPipeline*                        pipelines) {
	const auto module    = infos[0].stage.module;
	const bool lookup    = (infos[0].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
	bool       compiling = false;
	{
		std::unique_lock lock(g_load_gate.mutex);
		const bool miss = g_load_gate.misses.contains(module);
		if (lookup && miss) {
			for (uint32_t i = 0; i < count; ++i) pipelines[i] = VK_NULL_HANDLE;
			return VK_PIPELINE_COMPILE_REQUIRED;
		}
		if ((lookup && g_load_gate.held_lookups.contains(module)) || (!lookup && miss)) {
			compiling = !lookup;
			if (compiling) g_load_gate.most_compiling = std::max(g_load_gate.most_compiling, ++g_load_gate.compiling);
			g_load_gate.entered.insert(module);
			g_load_gate.changed.notify_all();
			g_load_gate.changed.wait(lock, [&] { return g_load_gate.open || g_load_gate.passed.contains(module); });
		}
	}
	auto                 result = g_gate.real(device, cache, count, infos, allocator, pipelines);
	const CachedPipeline cached {.cache = cache, .modules = {module}};
	if (lookup && result == VK_PIPELINE_COMPILE_REQUIRED && g_load_gate.Stored(cached)) {
		auto info = infos[0];
		info.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
		result = g_gate.real(device, cache, count, &info, allocator, pipelines);
	}
	{
		std::lock_guard lock(g_load_gate.mutex);
		if (compiling) {
			--g_load_gate.compiling;
			g_load_gate.compiled.insert(module);
		}
		if (g_driver_misses_lookups && !lookup && result == VK_SUCCESS && cache != VK_NULL_HANDLE) {
			g_load_gate.stored.push_back(cached);
		}
	}
	g_load_gate.changed.notify_all();
	return result;
}

struct LoadGateScope {
	PFN_vkCreateComputePipelines previous = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	LoadGateScope(const LoadGateScope&)            = delete;
	LoadGateScope& operator=(const LoadGateScope&) = delete;
	LoadGateScope() {
		g_load_gate.Reset();
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = LoadGatedCreateComputePipelines;
	}
	~LoadGateScope() {
		g_load_gate.Open();
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = previous;
	}
};

void SetGate(bool open) {
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.open = open;
	}
	g_gate.changed.notify_all();
}

uint32_t ComputeEntered() {
	std::lock_guard lock(g_gate.mutex);
	return g_gate.entered;
}

bool WaitComputeEntered(uint32_t from) {
	std::unique_lock lock(g_gate.mutex);
	return g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > from; });
}

struct OpenGates {
	OpenGates(const OpenGates&)            = delete;
	OpenGates& operator=(const OpenGates&) = delete;
	OpenGates()                            = default;
	~OpenGates() {
		SetGate(true);
		g_graphics_gate.Set(true);
		g_module_gate.Set(true);
	}
};

bool Created(std::thread::id thread) {
	std::lock_guard lock(g_gate.mutex);
	return std::ranges::find(g_gate.creators, thread) != g_gate.creators.end();
}

std::vector<uint32_t> Assemble(const char* source, const char* what) {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(source, &spirv), std::string(what) + " does not assemble");
	return spirv;
}

std::vector<uint32_t> EmptyComputeShader() {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)",
	                       &spirv),
	        "the compute shader does not assemble");
	return spirv;
}

std::vector<uint32_t> SizedComputeShader(uint32_t width) {
	const auto source = std::string(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize )") +
	                    std::to_string(width) + R"( 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)";
	return Assemble(source.c_str(), "a sized compute shader");
}

struct Module {
	GraphicContext&        graphics;
	ShaderModule           module;
	ShaderComputeInputInfo input;

	Module(GraphicContext& context, const std::vector<uint32_t>& code, uint64_t id): graphics(context) {
		module.info.stage  = ShaderType::Compute;
		module.spirv_words = static_cast<uint32_t>(code.size());
		module.id          = id;
		const vk::ShaderModuleCreateInfo info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
		Require(graphics.device.createShaderModule(&info, nullptr, &module.module) == vk::Result::eSuccess,
		        "could not create the shader module");
		input.stage.module = &module;
	}
	~Module() { graphics.device.destroyShaderModule(module.module, nullptr); }
	Module(const Module&)            = delete;
	Module& operator=(const Module&) = delete;
};

struct ComputeWait {
	const PipelineCache::Pipeline* pipeline = nullptr;
	std::thread::id                thread;
	double                         cpu_ms = 0.0;
};

std::future<ComputeWait> WaitCompute(PipelineCache& cache, const Module& module, bool record_skip = false) {
	return std::async(std::launch::async, [&cache, &module, record_skip] {
		ComputeWait wait;
		wait.thread      = std::this_thread::get_id();
		const auto start = ThreadCpuMs();
		if (record_skip) Common::SkipLog::Request(module.module.info.shader_hash);
		wait.pipeline    = cache.GetComputePipeline(module.input);
		if (record_skip && wait.pipeline == nullptr) {
			Common::SkipLog::LostAfterLookup(Common::SkipLog::Kind::Dispatch, module.module.info.shader_hash);
		}
		wait.cpu_ms      = ThreadCpuMs() - start;
		return wait;
	});
}

struct NoImageHeap final: ShaderRecompiler::IR::ImageHeapSource {
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest&, ShaderRecompiler::IR::ImageHeapView&) override {
		return false;
	}
};

std::atomic<uint64_t> g_compile_defect_hash;

void PrecookedDispatchDoesNotWait(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	NoImageHeap heap;
	Module cooked(graphics, code, 0xa5c0010u);
	Module missing(graphics, SizedComputeShader(2), 0xa5c0011u);
	cooked.module.info.shader_hash = 0xa5c0010u;
	missing.module.info.shader_hash = 0xa5c0011u;
	graphics.report_compute_compile_defect = [](uint64_t hash) noexcept {
		g_compile_defect_hash.store(hash, std::memory_order_relaxed);
	};
	{
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		Access::QueueStartupCompute(cache, cooked.module);
		Access::StartStartupJobs(cache);
		const auto deadline = std::chrono::steady_clock::now() + Woken;
		while (!Access::ComputeReady(cache, cooked.module.id) && std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(1ms);
		}
		Require(Access::ComputeReady(cache, cooked.module.id), "the precooked program did not load at startup");
		Check(g_compile_defect_hash.load() == 0, "startup reported a compute compile defect");
		uint32_t done = 0, total = 0;
		bool paused = false;
		Require(WaitForGuestRelease(cache, done, total, paused), "startup did not release the guest");
		const auto entered = ComputeEntered();
		SetGate(false);
		auto dispatch = WaitCompute(cache, cooked);
		const bool ready = dispatch.wait_for(Woken) == std::future_status::ready;
		SetGate(true);
		Require(ready, "a dispatch of a precooked program waited for compilation");
		Check(dispatch.get().pipeline != nullptr && ComputeEntered() == entered,
		      "a dispatch of a precooked program did not use the precooked pipeline");
		Check(g_compile_defect_hash.load() == 0, "a precooked dispatch reported a compute compile defect");
		Check(cache.GetComputePipeline(missing.input) != nullptr, "the missing program did not recover by compiling");
		Check(g_compile_defect_hash.load() == missing.module.info.shader_hash,
		      "the post-startup compile did not report its program hash");
	}
	graphics.guest_pipelines_started.store(false, std::memory_order_relaxed);
	graphics.report_compute_compile_defect = nullptr;
}

struct GraphicsWait {
	bool   finished = false;
	double cpu_ms   = 0.0;
};

std::future<GraphicsWait> WaitGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
	return std::async(std::launch::async, [&cache, key] {
		GraphicsWait wait;
		const auto   start = ThreadCpuMs();
		wait.finished      = Access::WaitGraphics(cache, key, std::nullopt);
		wait.cpu_ms        = ThreadCpuMs() - start;
		return wait;
	});
}

void ComputeWaitWokenByWorker(PipelineCache& cache, GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const Module module(graphics, code, 0xa5c0001u);
	SetGate(false);
	uint32_t entered = 0;
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.creators.clear();
		entered = g_gate.entered;
	}
	auto held = Access::HoldCompilationSlot(cache);
	Require(static_cast<bool>(held), "could not reserve the compilation slot");
	Access::QueueComputeAhead(cache, module.module);
	{
		std::unique_lock lock(g_gate.mutex);
		Check(!g_gate.changed.wait_for(lock, Asleep, [&] { return g_gate.entered > entered; }),
		      "a queued compute pipeline bypassed the occupied compilation slot");
	}
	held.Reset();
	{
		std::unique_lock lock(g_gate.mutex);
		Require(g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > entered; }),
		        "the async worker did not start the queued compute pipeline");
	}
	auto waiter = WaitCompute(cache, module);
	Check(waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the compute wait returned while the worker was still creating the pipeline");
	SetGate(true);
	Require(waiter.wait_for(Woken) == std::future_status::ready,
	        "the compute wait did not wake when the worker finished");
	const auto wait = waiter.get();
	Check(wait.pipeline != nullptr && wait.pipeline->pipeline, "the compute wait returned no pipeline");
	Check(!Created(wait.thread), "the waiting dispatch created the pipeline itself instead of taking the worker's");
	Check(wait.cpu_ms < MaxCpuMs, "the compute wait used " + std::to_string(wait.cpu_ms) + " ms of CPU: it spins");
}

PFN_vkCreateShaderModule g_create_shader_module = nullptr;
thread_local StallSnapshot::CompileWait* t_translation = nullptr;
thread_local std::vector<uint32_t>*      t_module_code = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL ObserveShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                    const VkAllocationCallbacks* allocator, VkShaderModule* module) {
	if (t_translation != nullptr) *t_translation = StallSnapshot::LongestCompileWait();
	if (t_module_code != nullptr) t_module_code->assign(info->pCode, info->pCode + info->codeSize / sizeof(uint32_t));
	if (!t_module_pass) g_module_gate.Pass();
	return g_create_shader_module(device, info, allocator, module);
}

void TranslateBeforeWorkerAdmission(PipelineCache& cache) {
	static constexpr uint32_t code[] = {0xbf810000u};
	HW::ComputeShaderInfo regs {};
	regs.cs_regs.data_addr = reinterpret_cast<uintptr_t>(code);
	regs.cs_regs.wave_size = 32;
	regs.cs_regs.num_thread_x = regs.cs_regs.num_thread_y = regs.cs_regs.num_thread_z = 1;
	ShaderMapUserData(regs.cs_regs.data_addr, {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(code)});
	auto held = Access::HoldCompilationSlot(cache);
	Require(static_cast<bool>(held), "could not reserve the translation slot");
	ShaderComputeInputInfo input {};
	ProgramResolution ahead;
	Require(cache.GetComputeProgramAhead(regs, input, ahead) == nullptr && ahead.reads.Refusal() == AheadRefusal::Compiling,
	        "the program was not queued for translation");
	StallSnapshot::CompileWait translation;
	auto waiter = std::async(std::launch::async, [&] {
		t_translation = &translation;
		const auto* module = cache.GetComputeProgram(regs, input);
		t_translation = nullptr;
		return module;
	});
	const bool ready = waiter.wait_for(2s) == std::future_status::ready;
	held.Reset();
	Check(ready, "foreground translation waited for an unstarted worker");
	const auto* module = waiter.get();
	Require(module != nullptr, "foreground translation returned no module");
	Check(translation.count == 1 && translation.hash == ShaderHashAt(regs.cs_regs.data_addr) &&
	          translation.what != nullptr && std::string_view(translation.what) == "shader-translation" &&
	          !StallSnapshot::Stuck(StallSnapshot::Holder::NotIssued, StallSnapshot::StuckPeriods, translation),
	      "the watchdog did not recognize the foreground translation");
	Check(StallSnapshot::LongestCompileWait().count == 0, "the completed translation remained in the watchdog");
	Check(cache.GetComputeProgram(regs, input) == module, "the translated module was not reused");
}

void GraphicsWaitWokenAtTheEnd(PipelineCache& cache) {
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9a0001u, 0, 0, 0x9a0002u};
	Access::MarkGraphicsPending(cache, key);
	const auto timed_from = std::chrono::steady_clock::now();
	Check(!Access::WaitGraphics(cache, key, timed_from + 50ms), "a timed graphics wait reported a pipeline it never got");
	Check(std::chrono::steady_clock::now() - timed_from >= 45ms, "a timed graphics wait returned before its deadline");
	auto waiter = WaitGraphics(cache, key);
	Check(waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the graphics wait returned while its pipeline was still pending");
	Access::FinishGraphics(cache, key);
	Require(waiter.wait_for(Woken) == std::future_status::ready,
	        "the graphics wait did not wake when its pipeline left the pending set");
	const auto wait = waiter.get();
	Check(wait.finished, "the graphics wait did not report its pipeline as finished");
	Check(wait.cpu_ms < MaxCpuMs, "the graphics wait used " + std::to_string(wait.cpu_ms) + " ms of CPU: it spins");
	const auto ready_from = std::chrono::steady_clock::now();
	Check(Access::WaitGraphics(cache, key, ready_from + Woken) && std::chrono::steady_clock::now() - ready_from < 1s,
	      "a timed graphics wait on a finished pipeline slept");
}

void StopWakesEveryWait(PipelineCache& cache, GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const Module        module(graphics, code, 0xa5c0002u);
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9b0001u, 0, 0, 0x9b0002u};
	Access::MarkGraphicsPending(cache, key);
	auto held = Access::HoldCompilationSlot(cache);
	std::stop_source optimization_stop;
	auto optimizer = std::async(std::launch::async, [&] {
		return Access::WaitForOptimization(cache, optimization_stop.get_token());
	});
	Check(optimizer.wait_for(Asleep) == std::future_status::timeout, "the optimizer bypassed the occupied compilation slot");
	optimization_stop.request_stop();
	Require(optimizer.wait_for(Woken) == std::future_status::ready, "the stopped optimizer did not wake");
	Check(!optimizer.get(), "the stopped optimizer acquired a ticket");
	Access::QueueComputeAhead(cache, module.module);
	const auto taken_by = std::chrono::steady_clock::now() + Woken;
	while (Access::ComputeQueued(cache, module.module.id) && std::chrono::steady_clock::now() < taken_by) {
		std::this_thread::sleep_for(1ms);
	}
	Require(!Access::ComputeQueued(cache, module.module.id), "no async worker took the queued compute pipeline");
	auto graphics_waiter = WaitGraphics(cache, key);
	auto compute_waiter  = WaitCompute(cache, module);
	Check(graphics_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the graphics wait returned before the stop");
	Check(compute_waiter.wait_for(0ms) == std::future_status::timeout, "the compute wait returned before the stop");
	Access::StopAsync(cache);
	Require(graphics_waiter.wait_for(Woken) == std::future_status::ready, "the stop did not wake the graphics wait");
	Require(compute_waiter.wait_for(Woken) == std::future_status::ready, "the stop did not wake the compute wait");
	Check(graphics_waiter.get().finished, "the graphics wait woken by the stop reported a timeout");
	const auto compute = compute_waiter.get();
	Check(compute.pipeline != nullptr && compute.pipeline->pipeline,
	      "the compute wait woken by the stop did not create its pipeline");
	Check(compute.cpu_ms < MaxCpuMs + 200.0,
	      "the compute wait woken by the stop used " + std::to_string(compute.cpu_ms) + " ms of CPU");
}

void CancelForegroundCompile(PipelineCache& cache, const Module& module) {
	std::unique_lock lock(g_gate.mutex);
	g_gate.open = false;
	const auto entered = g_gate.entered;
	auto waiter = WaitCompute(cache, module);
	Require(g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > entered; }),
	        "the foreground compile did not enter the driver");
	lock.unlock();
	cache.CancelCompileWaits();
	Require(waiter.wait_for(Woken) == std::future_status::ready, "shutdown waited for the driver compile");
	Check(waiter.get().pipeline == nullptr, "the cancelled dispatch received a pipeline");
	SetGate(true);
}

void BoundedShutdownDefersOnBlockedCompiles(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	{
		NoImageHeap  heap;
		const Module foreground(graphics, code, 0xa5c00f0u);
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		struct GateReset {
			~GateReset() { SetGate(true); }
		} gate_reset;
		SetGate(false);
		const auto entered = ComputeEntered();
		auto waiter = WaitCompute(cache, foreground);
		Require(WaitComputeEntered(entered), "the foreground compile did not enter the driver for bounded shutdown");
		cache.CancelCompileWaits();
		Require(waiter.wait_for(Woken) == std::future_status::ready,
		        "cancelled foreground compile waiter did not wake while worker stayed blocked");
		Check(waiter.get().pipeline == nullptr, "the cancelled compile wait received a pipeline");
		const auto start = std::chrono::steady_clock::now();
		const bool stopped = cache.StopCompileWorkersUntil(start + 120ms);
		Check(!stopped, "StopCompileWorkersUntil returned true while a foreground compile was blocked");
		Check(std::chrono::steady_clock::now() - start < 2s, "StopCompileWorkersUntil blocked past its deadline");
		SetGate(true);
		Require(cache.StopCompileWorkersUntil(std::chrono::steady_clock::now() + Woken),
		        "StopCompileWorkersUntil did not drain after the compile unblocked");
	}
}

std::atomic<uint32_t> g_shutdown_sink_calls {0};

void BoundedRendererShutdown() {
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		Require(std::getenv("ANYPS5_REQUIRE_VULKAN") == nullptr, unavailable);
		return;
	}
	Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
	struct ComputeGateScope {
		PFN_vkCreateComputePipelines previous;
		PFN_vkCreateComputePipelines previous_real;

		ComputeGateScope()
		    : previous(VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines), previous_real(g_gate.real) {
			g_gate.real                                            = previous;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = GatedCreateComputePipelines;
		}
		~ComputeGateScope() {
			SetGate(true);
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = previous;
			g_gate.real                                            = previous_real;
		}
	} gate_scope;
	const auto unique_id = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto profile_dir =
	    std::filesystem::temp_directory_path() / ("kyty-deferred-profile-" + std::to_string(unique_id));
	struct TempDirCleanup {
		std::filesystem::path path;
		~TempDirCleanup() {
			Common::FrameProfile::Stop();
			std::error_code error;
			std::filesystem::remove_all(path, error);
		}
	} profile_cleanup {profile_dir};
	Require(Common::FrameProfile::Start(profile_dir.string(), 0, 300),
	        "could not start frame profile for deferred shutdown test");
	Common::FrameProfile::EndFrame(-1);
	const auto    code = EmptyComputeShader();
	const Module  blocked(gpu.graphics, code, 0xa5c00f1u);
	Module        waiting(gpu.graphics, SizedComputeShader(701), 0xa5c00f2u);
	waiting.module.info.shader_hash = 0xa5c00f2u;
	RenderContext renderer(gpu.graphics, {});
	std::future<ComputeWait> cancelled_dispatch;
	struct GateReset {
		~GateReset() { SetGate(true); }
	} gate_reset;
	struct SinkGuard {
		~SinkGuard() { Common::FrameProfile::SetFailureSink(nullptr); }
	} sink_guard;
	g_shutdown_sink_calls.store(0, std::memory_order_relaxed);
	Common::FrameProfile::SetFailureSink([](uint8_t, uint8_t, int32_t, int32_t) noexcept {
		g_shutdown_sink_calls.fetch_add(1, std::memory_order_relaxed);
	});
	const auto record_path =
	    std::filesystem::temp_directory_path() / ("kyty-deferred-shutdown-" + std::to_string(unique_id) + ".kpm");
	struct TempFileCleanup {
		std::filesystem::path path;
		~TempFileCleanup() {
			std::error_code error;
			std::filesystem::remove(path, error);
			auto tmp = path;
			tmp += ".tmp";
			std::filesystem::remove(tmp, error);
		}
	} cleanup {record_path};
	ManifestModule recorded_module {};
	recorded_module.stage     = ShaderType::Compute;
	recorded_module.code_hash = 0xa5c00f1u;
	recorded_module.input     = ShaderComputeInputInfo {};
	NormalizeManifestInput(recorded_module);
	Access::RecordManifestModule(renderer.GetPipelineCache(), record_path, recorded_module);
	Require(Access::AsyncWorkersRunning(renderer.GetPipelineCache()),
	        "the renderer pipeline cache started no async workers");
	renderer.InitializeGpu(nullptr);
	SetGate(false);
	const auto entered = ComputeEntered();
	Access::QueueComputeAhead(renderer.GetPipelineCache(), blocked.module);
	Require(WaitComputeEntered(entered), "the async worker did not enter the driver for renderer shutdown");
	const auto entered_foreground = ComputeEntered();
	cancelled_dispatch = WaitCompute(renderer.GetPipelineCache(), waiting, true);
	Require(WaitComputeEntered(entered_foreground), "the foreground dispatch did not enter the driver for shutdown");
	const auto start   = std::chrono::steady_clock::now();
	const bool stopped = renderer.ShutdownGpu(true);
	const auto elapsed = std::chrono::steady_clock::now() - start;
	Check(!stopped, "ShutdownGpu(true) completed while a compile worker was still blocked");
	Check(elapsed < 4s, "ShutdownGpu(true) exceeded the 2 s budget while blocked in compile");
	Check(!renderer.GetGpu().IsStopping(), "ShutdownGpu(true) stopped the GPU after deferring on compile workers");
	const bool dispatch_woken = cancelled_dispatch.wait_for(5s) == std::future_status::ready;
	if (!dispatch_woken) SetGate(true);
	const auto dispatch = cancelled_dispatch.get();
	Check(dispatch_woken && dispatch.pipeline == nullptr,
	      "deferred ShutdownGpu(true) did not cancel the waiting foreground dispatch");
	Check(g_shutdown_sink_calls.load(std::memory_order_acquire) == 0,
	      "deferred ShutdownGpu(true) recorded a compile-cancelled failure into the failure sink");
	Check(!Common::FrameProfile::On(), "deferred ShutdownGpu(true) left frame profiling active");
	Check(std::filesystem::exists(profile_dir / "frames.jsonl"),
	      "deferred ShutdownGpu(true) did not write frames.jsonl");
	Check(std::filesystem::exists(profile_dir / "report.md"),
	      "deferred ShutdownGpu(true) did not write report.md");
	if (std::filesystem::exists(profile_dir / "report.md")) {
		std::ifstream report_in(profile_dir / "report.md");
		const std::string report((std::istreambuf_iterator<char>(report_in)), std::istreambuf_iterator<char>());
		Check(report.find("rendering: failed") == std::string::npos &&
		          report.find("compile-cancelled") == std::string::npos,
		      "deferred ShutdownGpu(true) recorded compile-cancelled skips in report.md");
	}
	Check(std::filesystem::exists(record_path),
	      "deferred ShutdownGpu(true) did not write the manifest recording file");
	if (std::filesystem::exists(record_path)) {
		std::ifstream        in(record_path, std::ios::binary | std::ios::ate);
		const auto           size = in.tellg();
		std::vector<uint8_t> bytes(size > 0 ? static_cast<size_t>(size) : 0);
		if (size > 0 && in.seekg(0)) {
			in.read(reinterpret_cast<char*>(bytes.data()), size);
		}
		PipelineManifest loaded;
		uint32_t         skipped = 0;
		const bool loaded_ok = LoadManifest(bytes, loaded, &skipped);
		Check(loaded_ok && skipped == 0 && loaded.modules.size() == 1 && loaded.modules[0].code_hash == 0xa5c00f1u,
		      "deferred ShutdownGpu(true) wrote an unreadable or incomplete manifest recording");
	}
	SetGate(true);
	Require(renderer.ShutdownGpu(true), "ShutdownGpu(true) did not complete after the compile unblocked");
}

struct GraphicsModules {
	GraphicContext&                    graphics;
	ShaderModule                       vertex;
	ShaderModule                       pixel;
	std::array<const ShaderModule*, 4> stages {&vertex, nullptr, nullptr, &pixel};
	GraphicsPipelineKey                key {};

	explicit GraphicsModules(GraphicContext& context): graphics(context) {
		const auto vs = Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %position
               OpDecorate %position BuiltIn Position
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
         %v4 = OpTypeVector %float 4
        %out = OpTypePointer Output %v4
   %position = OpVariable %out Output
       %zero = OpConstant %float 0
        %one = OpConstant %float 1
     %origin = OpConstantComposite %v4 %zero %zero %zero %one
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpStore %position %origin
               OpReturn
               OpFunctionEnd
)", "the vertex shader");
		const auto ps = Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %color
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %color Location 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
         %v4 = OpTypeVector %float 4
        %out = OpTypePointer Output %v4
      %color = OpVariable %out Output
        %one = OpConstant %float 1
      %white = OpConstantComposite %v4 %one %one %one %one
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpStore %color %white
               OpReturn
               OpFunctionEnd
)", "the pixel shader");
		Create(vertex, vs, ShaderType::Vertex, 0x7665727400000001ull);
		Create(pixel, ps, ShaderType::Pixel, 0x7069786500000001ull);
		key.stage_ids                        = {0x9d0001u, 0, 0, 0x9d0002u};
		key.rendering.color_count            = 1u;
		key.rendering.color_formats[0]       = vk::Format::eR8G8B8A8Unorm;
		key.rendering.depth_format           = vk::Format::eUndefined;
		key.rendering.stencil_format         = vk::Format::eUndefined;
		key.static_params.samples            = 1u;
		key.static_params.topology           = vk::PrimitiveTopology::eTriangleList;
		key.static_params.polygon_mode       = vk::PolygonMode::eFill;
		key.static_params.depth_clip_enable  = true;
		key.static_params.color_mask[0]      = 0x0fu;
		key.static_params.color_srcblend[0]  = static_cast<uint32_t>(Prospero::BlendFactor::kOne);
		key.static_params.color_destblend[0] = static_cast<uint32_t>(Prospero::BlendFactor::kZero);
		key.static_params.color_comb_fcn[0]  = static_cast<uint32_t>(Prospero::BlendOp::kAdd);
	}
	~GraphicsModules() {
		graphics.device.destroyShaderModule(vertex.module, nullptr);
		graphics.device.destroyShaderModule(pixel.module, nullptr);
	}
	GraphicsModules(const GraphicsModules&)            = delete;
	GraphicsModules& operator=(const GraphicsModules&) = delete;

	void Destroy(PipelineCache::Pipeline& pipeline) const {
		if (pipeline.pipeline) graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
		if (pipeline.pipeline_layout) graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
		if (pipeline.descriptor_set_layout) graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		if (pipeline.fragment_set_layout) graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
		pipeline = {};
	}

private:
	void Create(ShaderModule& module, const std::vector<uint32_t>& code, ShaderType stage, uint64_t hash) {
		module.info.stage       = stage;
		module.info.shader_hash = hash;
		module.spirv_words      = static_cast<uint32_t>(code.size());
		module.id               = hash;
		const vk::ShaderModuleCreateInfo info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
		Require(graphics.device.createShaderModule(&info, nullptr, &module.module) == vk::Result::eSuccess,
		        "could not create a graphics shader module");
	}
};

struct Device {
	GraphicContext graphics;

	~Device() {
		if (graphics.image_heap_layout) graphics.device.destroyDescriptorSetLayout(graphics.image_heap_layout, nullptr);
		if (graphics.device) graphics.device.destroy(nullptr);
		if (graphics.instance) graphics.instance.destroy(nullptr);
	}
};

void CancelWakesWorkerWaits(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	NoImageHeap   heap;
	const Module  ahead(graphics, code, 0xa5c0004u);
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	Require(Access::AsyncWorkersRunning(cache), "the pipeline cache started no async workers");
	OpenGates opened;
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.creators.clear();
	}
	const auto creations = ComputeEntered();
	SetGate(false);
	Access::QueueComputeAhead(cache, ahead.module);
	Require(WaitComputeEntered(creations), "the async worker did not start the queued compute pipeline");
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9c0001u, 0, 0, 0x9c0002u};
	Access::MarkGraphicsPending(cache, key);
	auto compute_waiter  = WaitCompute(cache, ahead);
	auto graphics_waiter = WaitGraphics(cache, key);
	Check(compute_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the compute wait returned while the worker was still creating the pipeline");
	Check(graphics_waiter.wait_for(0ms) == std::future_status::timeout,
	      "the graphics wait returned while its pipeline was still pending");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool compute_woken  = compute_waiter.wait_for(2s) == std::future_status::ready;
	const bool graphics_woken = graphics_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(compute_woken, "the cancellation did not wake the compute wait while the worker was in the driver");
	Check(graphics_woken, "the cancellation did not wake the graphics wait");
	if (!compute_woken || !graphics_woken) {
		SetGate(true);
		return;
	}
	const auto compute = compute_waiter.get();
	Check(compute.pipeline == nullptr, "the cancelled compute wait received a pipeline");
	Check(!Created(compute.thread), "the cancelled compute wait started a compile of its own");
	(void)graphics_waiter.get();
	std::printf("%s: cancellation woke the compute and graphics waits on the worker in %.1f ms\n", Name, woken_ms);
}

void CancelWakesTranslationWait(GraphicContext& graphics) {
	static constexpr uint32_t program[] = {0xbf800000u, 0xbf810000u};
	NoImageHeap   heap;
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	OpenGates     opened;
	HW::ComputeShaderInfo regs {};
	regs.cs_regs.data_addr = reinterpret_cast<uintptr_t>(program);
	regs.cs_regs.wave_size = 32;
	regs.cs_regs.num_thread_x = regs.cs_regs.num_thread_y = regs.cs_regs.num_thread_z = 1;
	ShaderMapUserData(regs.cs_regs.data_addr, {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(program)});
	const auto translations = g_module_gate.Entered();
	g_module_gate.Set(false);
	ShaderComputeInputInfo queued {};
	ProgramResolution      resolution;
	Require(cache.GetComputeProgramAhead(regs, queued, resolution) == nullptr &&
	            resolution.reads.Refusal() == AheadRefusal::Compiling,
	        "the program was not queued for translation");
	Require(g_module_gate.WaitEntered(translations), "the worker did not reach the end of the translation");
	auto program_waiter = std::async(std::launch::async, [&] {
		t_module_pass = true;
		ShaderComputeInputInfo input {};
		return cache.GetComputeProgram(regs, input);
	});
	Check(program_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the program wait returned while the worker was still translating");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool woken    = program_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(woken, "the cancellation did not wake the wait for a translation in progress");
	if (!woken) {
		g_module_gate.Set(true);
		return;
	}
	Check(program_waiter.get() == nullptr, "the cancelled program wait received a module");
	std::printf("%s: cancellation woke the wait for a worker translation in %.1f ms\n", Name, woken_ms);
}

struct WholePipelines {
	GraphicContext& graphics;
	bool            libraries;

	explicit WholePipelines(GraphicContext& context)
	    : graphics(context), libraries(std::exchange(context.pipeline_library_enabled, false)) {}
	~WholePipelines() { graphics.pipeline_library_enabled = libraries; }
	WholePipelines(const WholePipelines&)            = delete;
	WholePipelines& operator=(const WholePipelines&) = delete;
};

void SyncCompilesRunTogether(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const WholePipelines  whole(graphics);
	NoImageHeap           heap;
	const Module          compute(graphics, code, 0xa5c0005u);
	const GraphicsModules draw(graphics);
	PipelineCache         cache(graphics, &heap, {}, true, 1, 1);
	OpenGates             opened;
	{
		PipelineCache::Pipeline pipeline;
		pipeline.native_bindings = true;
		Require(Access::CompileGraphics(cache, pipeline, draw.key, draw.stages) && pipeline.pipeline,
		        "the synchronous graphics compile produced no pipeline");
		draw.Destroy(pipeline);
	}
	const auto graphics_from = g_graphics_gate.Entered();
	const auto compute_from  = ComputeEntered();
	g_graphics_gate.Set(false);
	SetGate(false);
	auto graphics_waiter = std::async(std::launch::async, [&] {
		PipelineCache::Pipeline pipeline;
		pipeline.native_bindings = true;
		const bool compiled      = Access::CompileGraphics(cache, pipeline, draw.key, draw.stages);
		return std::pair {compiled, std::move(pipeline)};
	});
	Require(g_graphics_gate.WaitEntered(graphics_from), "the synchronous graphics compile did not reach the driver");
	auto compute_waiter = WaitCompute(cache, compute);
	Check(WaitComputeEntered(compute_from),
	      "a synchronous compute compile waited for the synchronous graphics compile in the driver");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool graphics_woken = graphics_waiter.wait_for(2s) == std::future_status::ready;
	const bool compute_woken  = compute_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(graphics_woken, "the cancellation did not wake the synchronous graphics compile");
	Check(compute_woken, "the cancellation did not wake the synchronous compute compile");
	if (!graphics_woken || !compute_woken) {
		SetGate(true);
		g_graphics_gate.Set(true);
		return;
	}
	auto [compiled, pipeline] = graphics_waiter.get();
	Check(!compiled && !pipeline.pipeline, "the cancelled graphics compile returned a pipeline");
	Check(compute_waiter.get().pipeline == nullptr, "the cancelled compute compile returned a pipeline");
	std::printf("%s: graphics and compute compiled together; cancellation woke both in %.1f ms\n", Name, woken_ms);
}

void StartupJobsYieldToTheTitle(GraphicContext& graphics, const std::vector<uint32_t>& code, uint32_t later) {
	constexpr uint32_t    Workers = 4;
	const WholePipelines  whole(graphics);
	NoImageHeap           heap;
	const Module          wanted(graphics, code, 0xa5c0010u);
	const Module          first(graphics, code, 0xa5c0011u);
	const Module          second(graphics, code, 0xa5c0012u);
	const Module          queued(graphics, code, 0xa5c0013u);
	const GraphicsModules draw(graphics);
	std::vector<std::unique_ptr<Module>> behind;
	for (uint32_t i = 0; i < later; ++i) behind.push_back(std::make_unique<Module>(graphics, code, 0xa5c1000u + i));
	const auto handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	struct Restore {
		PFN_vkCreateComputePipelines  compute  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
		PFN_vkCreateGraphicsPipelines graphics = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		Restore(const Restore&)            = delete;
		Restore& operator=(const Restore&) = delete;
		Restore() {
			g_startup_gate.Reset();
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines  = StartupGatedCreateComputePipelines;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
		}
		~Restore() {
			g_startup_gate.SetGraphics(true);
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines  = compute;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = graphics;
		}
	};
	const Restore restore;
	PipelineCache cache(graphics, &heap, {}, true, Workers, Workers);
	std::stop_source give_up;
	auto holding = std::async(std::launch::async, [&] {
		return Access::HoldBackgroundSlots(cache, ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs,
		                                   give_up.get_token());
	});
	if (holding.wait_for(Woken) != std::future_status::ready) give_up.request_stop();
	auto held = holding.get();
	Require(held != nullptr, "the test could not hold the background driver slots");

	Access::QueueStartupCompute(cache, wanted.module);
	Access::QueueStartupGraphics(cache, draw.key, draw.stages);
	Access::QueueStartupCompute(cache, first.module);
	Access::QueueStartupCompute(cache, second.module);
	Access::QueueStartupCompute(cache, queued.module);
	for (const auto& module: behind) Access::QueueStartupCompute(cache, module->module);
	const auto count = 5 + later;
	Access::StartStartupJobs(cache);
	Check(Access::Backlog(cache).background, "the startup jobs did not run as background work while the title starts at once");
	const auto claimed_until = std::chrono::steady_clock::now() + Woken;
	const auto claimed       = [&] {
		return Access::ComputePending(cache, wanted.module.id) && Access::GraphicsPending(cache, draw.key) &&
		       Access::ComputePending(cache, first.module.id) && Access::ComputePending(cache, second.module.id) &&
		       Access::ComputePending(cache, queued.module.id);
	};
	while (!claimed() && std::chrono::steady_clock::now() < claimed_until) std::this_thread::sleep_for(1ms);
	Require(claimed(), "the startup workers did not take the first five jobs");
	std::this_thread::sleep_for(Asleep);
	Check(!g_startup_gate.Created(handle(wanted)) && !g_startup_gate.Created(handle(first)) &&
	          !g_startup_gate.Created(handle(second)) && g_startup_gate.GraphicsCreated() == 0,
	      "a startup job entered the driver beside the background driver compilations before the title was released");

	uint32_t   done = 0, total = 0;
	bool       paused   = false;
	const auto released = std::chrono::steady_clock::now();
	Check(WaitForGuestRelease(cache, done, total, paused), "the title waited for the startup jobs");
	const auto release_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - released).count();
	Check(release_ms < 100.0, "the title waited " + std::to_string(release_ms) + " ms for the startup jobs");
	Check(total == count && done == 0, "the startup jobs were not all pending when the title started");

	const auto asked        = std::chrono::steady_clock::now();
	auto       queued_wait  = WaitCompute(cache, queued);
	const bool queued_ready = queued_wait.wait_for(Woken) == std::future_status::ready;
	const auto queued_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(queued_ready, "a dispatch waited for the startup jobs ahead of its pipeline");
	if (!queued_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(queued_wait.get().pipeline != nullptr, "the dispatch received no pipeline for its queued job");
	Check(Access::Backlog(cache).startup_promoted == 1,
	      "the startup job waiting for a compile place was not compiled ahead of the others for the dispatch");

	const auto promoted       = std::chrono::steady_clock::now();
	auto       wanted_wait    = WaitCompute(cache, wanted);
	const bool wanted_ready   = wanted_wait.wait_for(Woken) == std::future_status::ready;
	const auto wanted_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - promoted).count();
	Check(wanted_ready, "a dispatch waited behind unrelated startup jobs for the pipeline its startup job was creating");
	if (!wanted_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(wanted_wait.get().pipeline != nullptr, "the dispatch received no pipeline for the promoted job");
	Check(g_startup_gate.Created(handle(wanted)) && Access::Backlog(cache).startup_promoted == 2,
	      "the startup worker did not compile the pipeline the dispatch needed ahead of the other startup jobs");

	g_startup_gate.SetGraphics(false);
	const auto drawn      = std::chrono::steady_clock::now();
	auto       draw_wait  = WaitGraphics(cache, draw.key);
	Check(Access::WantGraphics(cache, draw.key), "the startup worker did not hold the graphics pipeline the draw needs");
	Check(g_startup_gate.WaitGraphicsEntered(1), "the promoted graphics pipeline did not reach the driver");
	g_startup_gate.SetGraphics(true);
	const bool draw_ready = draw_wait.wait_for(Woken) == std::future_status::ready;
	const auto draw_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - drawn).count();
	Check(draw_ready, "a draw waited behind unrelated startup jobs for its startup graphics pipeline");
	if (!draw_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(draw_wait.get().finished, "the draw wait reported no pipeline");
	Check(Access::GraphicsReady(cache, draw.key), "the promoted graphics pipeline is not ready for the draw");
	Check(Access::Backlog(cache).startup_promoted == 3, "the graphics startup job was not promoted");

	Check(Access::ComputePending(cache, first.module.id) && Access::ComputePending(cache, second.module.id) &&
	          !g_startup_gate.Created(handle(first)) && !g_startup_gate.Created(handle(second)),
	      "the unrelated startup jobs did not keep waiting while the title's pipelines were served");
	Check(Access::StartupJobs(cache).first < count, "the startup jobs finished before the title's pipelines were served");

	held.reset();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != count) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == count,
	      "the startup jobs did not all finish in the background (" + std::to_string(progress.first) + " of " +
	          std::to_string(count) + " done)");
	Check(g_startup_gate.Created(handle(first)) && g_startup_gate.Created(handle(second)),
	      "the unrelated startup pipelines were not created in the background");
	std::printf("%s: the title started after %.1f ms with %u of %u startup jobs done; a pipeline waiting for a compile "
	            "place came in %.1f ms, "
	            "a promoted compute pipeline in %.1f ms and a promoted graphics pipeline in %.1f ms while the "
	            "background driver slots stayed full\n",
	            Name, release_ms, done, total, queued_ms, wanted_ms, draw_ms);
}

void StartupLoadsPassTheCompiles(GraphicContext& graphics) {
	constexpr uint32_t   Workers = 6;
	constexpr uint32_t   Misses  = 10;
	constexpr uint32_t   Hits    = 400;
	const WholePipelines whole(graphics);
	NoImageHeap          heap;
	std::vector<std::unique_ptr<Module>> misses;
	std::vector<std::unique_ptr<Module>> hits;
	for (uint32_t i = 0; i < Misses; ++i) {
		misses.push_back(std::make_unique<Module>(graphics, SizedComputeShader(1 + i), 0xa5d0000u + i));
	}
	for (uint32_t i = 0; i < Hits; ++i) {
		hits.push_back(std::make_unique<Module>(graphics, SizedComputeShader(1 + Misses + i), 0xa5e0000u + i));
	}
	const auto          handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	const LoadGateScope gate;
	PipelineCache       cache(graphics, &heap, {}, true, Workers, Workers);
	if (!Access::UseDriverCache(cache)) {
		std::printf("%s: skipped the driver cache loads, the device has no pipeline cache lookup\n", Name);
		return;
	}
	for (const auto& module: hits) Access::WarmDriverCache(cache, module->module);
	{
		std::lock_guard lock(g_load_gate.mutex);
		for (const auto& module: misses) g_load_gate.misses.insert(handle(*module));
	}
	for (const auto& module: misses) Access::QueueStartupCompute(cache, module->module);
	for (const auto& module: hits) Access::QueueStartupCompute(cache, module->module);
	const auto count   = Misses + Hits;
	const auto started = std::chrono::steady_clock::now();
	Access::StartStartupJobs(cache);
	uint32_t done = 0, total = 0;
	bool     paused = false;
	Check(WaitForGuestRelease(cache, done, total, paused) && total == count,
	      "the title waited for the startup jobs");
	const auto loaded = [&] {
		return static_cast<uint32_t>(std::ranges::count_if(hits, [&](const auto& module) {
			return Access::ComputeReady(cache, module->module.id);
		}));
	};
	const auto until = started + Woken;
	auto       ready = loaded();
	while (ready < Hits && std::chrono::steady_clock::now() < until) {
		std::this_thread::sleep_for(1ms);
		ready = loaded();
	}
	const auto load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
	const auto rate    = static_cast<double>(ready) * 1000.0 / load_ms;
	std::printf("%s: %u of %u driver cache loads done in %.1f ms (%.0f pipelines/s) with %u startup compilations "
	            "held in the driver\n",
	            Name, ready, Hits, load_ms, rate, Misses);
	Check(ready == Hits, "the driver cache loads waited behind the startup compilations");
	const auto places = ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs;
	Check(g_load_gate.WaitCompiling(places), "the startup compilations did not take their driver places");
	std::this_thread::sleep_for(Asleep);
	{
		std::lock_guard lock(g_load_gate.mutex);
		Check(g_load_gate.compiling == places && g_load_gate.most_compiling == places,
		      "the startup compilations did not keep to their driver places while the title runs (" +
		          std::to_string(g_load_gate.most_compiling) + " at most)");
	}
	const auto waiting = Access::Backlog(cache);
	Check(waiting.deferred_running == places && waiting.deferred_waiting == Misses - places,
	      "the compilations beyond their places did not wait in the compile queue");
	const Module* target = nullptr;
	{
		std::lock_guard lock(g_load_gate.mutex);
		for (const auto& module: misses) {
			if (!g_load_gate.entered.contains(handle(*module))) target = module.get();
		}
	}
	Require(target != nullptr, "every startup compilation entered the driver");
	g_load_gate.Pass(handle(*target));
	const auto asked     = std::chrono::steady_clock::now();
	auto       wait      = WaitCompute(cache, *target);
	const bool served    = wait.wait_for(Woken) == std::future_status::ready;
	const auto served_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(served, "a dispatch waited behind unrelated startup compilations for its own");
	if (!served) {
		g_load_gate.Open();
		(void)wait.get();
		Access::StopAsync(cache);
		return;
	}
	Check(wait.get().pipeline != nullptr, "the dispatch received no pipeline for its startup compilation");
	{
		std::lock_guard lock(g_load_gate.mutex);
		Check(g_load_gate.compiled.size() == 1 && g_load_gate.compiled.contains(handle(*target)) &&
		          g_load_gate.most_compiling == places + ManifestAdmission::PromotedDriverJobs,
		      "the promoted compilation did not take the place kept for the title while the others waited");
	}
	Check(Access::Backlog(cache).startup_promoted == 1, "the dispatch's startup compilation was not promoted");
	g_load_gate.Open();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != count) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == count,
	      "the startup jobs did not all finish in the background (" + std::to_string(progress.first) + " of " +
	          std::to_string(count) + " done)");
	const auto finished = Access::Backlog(cache);
	Check(finished.startup_deferred == Misses && finished.deferred_waiting == 0 && finished.deferred_running == 0,
	      "the compile queue did not count and finish every startup compilation");
	std::printf("%s: the promoted compilation came in %.1f ms beside %u held ones; %u of %u startup jobs done\n", Name,
	            served_ms, places, progress.first, count);
}

void PrecookReleasesSavedPipelines(GraphicContext& graphics) {
	constexpr uint32_t   Count = 8;
	const WholePipelines whole(graphics);
	NoImageHeap          heap;
	std::vector<std::unique_ptr<Module>> modules;
	for (uint32_t i = 0; i < Count; ++i) {
		modules.push_back(std::make_unique<Module>(graphics, SizedComputeShader(700 + i), 0xa600000u + i));
	}
	const GraphicsModules draw(graphics);
	const auto run = [&](PipelineRetention retention, const char* mode) {
		PipelineCache cache(graphics, &heap, {}, true, 2, 2, retention);
		const auto    released_before = MemoryTelemetry::released_pipelines.load();
		for (const auto& module: modules) Access::QueueStartupCompute(cache, module->module);
		Access::QueueStartupGraphics(cache, draw.key, draw.stages);
		Access::StartStartupJobs(cache);
		const auto settled = [&](const Access::Retained& state) {
			return (state.compute_kept || state.compute_released);
		};
		const auto until = std::chrono::steady_clock::now() + Woken;
		bool       done  = false;
		while (!done && std::chrono::steady_clock::now() < until) {
			done = std::ranges::all_of(modules, [&](const auto& module) {
				       return settled(Access::RetainedOf(cache, module->module.id, draw.key));
			       }) &&
			       [&] {
				       const auto state = Access::RetainedOf(cache, 0, draw.key);
				       return state.graphics_kept || state.graphics_released;
			       }();
			if (!done) std::this_thread::sleep_for(1ms);
		}
		Require(done, std::string("the startup pipelines were not all created (") + mode + ")");
		uint32_t compute_kept = 0, compute_released = 0;
		for (const auto& module: modules) {
			const auto state = Access::RetainedOf(cache, module->module.id, draw.key);
			compute_kept += state.compute_kept ? 1u : 0u;
			compute_released += state.compute_released ? 1u : 0u;
		}
		const auto graphics_state = Access::RetainedOf(cache, 0, draw.key);
		const auto released       = MemoryTelemetry::released_pipelines.load() - released_before;
		std::printf("%s: %s: %u compute pipelines kept, %u released; graphics pipeline %s; %llu pipelines destroyed\n",
		            Name, mode, compute_kept, compute_released,
		            graphics_state.graphics_kept ? "kept" : graphics_state.graphics_released ? "released" : "missing",
		            static_cast<unsigned long long>(released));
		return std::tuple {compute_kept, compute_released, graphics_state, released};
	};
	const auto [kept_compute, kept_released, kept_graphics, kept_destroyed] = run(PipelineRetention::Keep, "title");
	Check(kept_compute == Count && kept_released == 0 && kept_graphics.graphics_kept &&
	          !kept_graphics.graphics_released && kept_destroyed == 0,
	      "the title no longer keeps the pipelines it prepared at startup");
	const auto [saved_compute, saved_released, saved_graphics, saved_destroyed] =
	    run(PipelineRetention::ReleaseSaved, "precook");
	Check(saved_compute == 0 && saved_released == Count && !saved_graphics.graphics_kept &&
	          saved_graphics.graphics_released && saved_destroyed == Count + 1,
	      "the precook kept pipelines it had already saved");
}

void SpilledModulesComeBack(GraphicContext& graphics) {
	const auto spill = SpirvSpill::Open(std::filesystem::temp_directory_path());
#if defined(__linux__)
	Require(spill != nullptr, "the precook could not open its spill file");
#else
	if (spill == nullptr) {
		std::printf("%s: skipped the spill file, it needs O_TMPFILE\n", Name);
		return;
	}
#endif
	const auto   code = SizedComputeShader(900);
	ShaderModule module;
	module.info.stage  = ShaderType::Compute;
	module.spirv_words = static_cast<uint32_t>(code.size());
	module.id          = 0xa620001u;
	module.stored      = spill->Keep(code, false);
	Require(module.stored != nullptr && spill->Bytes() != 0, "the shader module was not spilled");
	std::vector<uint32_t> seen;
	for (uint32_t pass = 0; pass < 2; ++pass) {
		PipelineCache::Pipeline pipeline;
		t_module_code     = &seen;
		const auto result = CreateComputePipeline(graphics, pipeline, module, nullptr, ComputePipelineCacheMode::Full);
		t_module_code     = nullptr;
		Check(result == vk::Result::eSuccess && pipeline.pipeline, "no pipeline came from a spilled shader module");
		Check(seen == code, "the spilled shader module came back with other SPIR-V");
		Check(module.stored->Users() == 0, "the spilled shader module stayed in the driver after its pipeline");
		MemoryTelemetry::Destroy(graphics.device, pipeline.pipeline);
		graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
		graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
		seen.clear();
	}
	std::printf("%s: a spilled shader module (%zu words, %llu bytes in the spill) built two pipelines and left the driver\n",
	            Name, code.size(), static_cast<unsigned long long>(spill->Bytes()));
}

void FirstUseSkipsTheQueue(GraphicContext& graphics) {
	constexpr uint32_t   Workers = 2;
	const WholePipelines whole(graphics);
	NoImageHeap          heap;
	const Module         first(graphics, SizedComputeShader(600), 0xa5f0001u);
	const Module         second(graphics, SizedComputeShader(601), 0xa5f0002u);
	const Module         needed(graphics, SizedComputeShader(602), 0xa5f0003u);
	const Module         later(graphics, SizedComputeShader(603), 0xa5f0004u);
	const auto           handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	const LoadGateScope  gate;
	PipelineCache        cache(graphics, &heap, {}, true, Workers, Workers);
	if (!Access::UseDriverCache(cache)) {
		std::printf("%s: skipped the first use from the driver cache, the device has no pipeline cache lookup\n", Name);
		return;
	}
	for (const auto* module: {&first, &second, &needed, &later}) Access::WarmDriverCache(cache, module->module);
	{
		std::lock_guard lock(g_load_gate.mutex);
		g_load_gate.held_lookups = {handle(first), handle(second)};
	}
	for (const auto* module: {&first, &second, &needed, &later}) Access::QueueStartupCompute(cache, module->module);
	Access::StartStartupJobs(cache);
	Require(g_load_gate.WaitEntered(handle(first)) && g_load_gate.WaitEntered(handle(second)),
	        "the startup workers did not start their driver cache loads");
	const auto asked = std::chrono::steady_clock::now();
	const bool ready = Access::ReadyAtFirstUse(cache, needed.module);
	const auto ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(ready, "a dispatch did not get its startup pipeline from the driver cache while every worker was busy");
	Check(!Access::ComputeReady(cache, first.module.id) && !Access::ComputeReady(cache, second.module.id) &&
	          !Access::ComputeReady(cache, later.module.id),
	      "the unrelated startup jobs finished before the dispatch was served");
	auto       wait   = WaitCompute(cache, needed);
	const bool served = wait.wait_for(Woken) == std::future_status::ready;
	Check(served && wait.get().pipeline != nullptr, "the dispatch did not take the pipeline loaded at its first use");
	Check(Access::Backlog(cache).startup_first_use == 1, "the first use from the driver cache was not counted");
	g_load_gate.Open();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != 4) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == 4, "the startup jobs did not all finish after the first use");
	Check(Access::ComputeReady(cache, later.module.id), "the startup job behind the busy workers was not loaded");
	std::printf("%s: a startup pipeline needed while both workers were busy came from the driver cache in %.1f ms\n", Name,
	            ready_ms);
}

void SaveDriverCache(PipelineCache& cache, GraphicContext& graphics) {
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = std::filesystem::temp_directory_path() / ("kyty_driver_cache_" + std::to_string(stamp));
	Require(std::filesystem::create_directory(root), "could not create the checkpoint fixture directory");
	const auto path = root / "driver.bin";
	const auto handle = Access::CheckpointTo(cache, path);
	Require(static_cast<bool>(handle), "could not initialize the driver cache");
	size_t size = 0;
	Require(graphics.device.getPipelineCacheData(handle, &size, nullptr) == vk::Result::eSuccess && size != 0,
	        "the driver returned no cache data");
	std::vector<uint8_t> expected(size);
	Require(graphics.device.getPipelineCacheData(handle, &size, expected.data()) == vk::Result::eSuccess,
	        "the driver could not read its cache");
	expected.resize(size);
	cache.Save();
	std::ifstream saved(path, std::ios::binary);
	std::string signature;
	std::getline(saved, signature);
	uint64_t hash = 0;
	saved.read(reinterpret_cast<char*>(&hash), sizeof(hash));
	std::vector<uint8_t> payload(size);
	saved.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(size));
	Check(signature.starts_with("KytyPC2:") && saved && payload == expected && hash == XXH3_64bits(payload.data(), size) &&
	      saved.peek() == std::ifstream::traits_type::eof(),
	      "the checkpoint must contain the complete driver payload after its signature and hash");
	saved.close();
	std::filesystem::remove_all(root);
}

void RebuildGraphicsApplicationCache(GraphicContext& graphics) {
	if (!graphics.pipeline_cache_lookup_enabled) return;
	const WholePipelines  whole(graphics);
	const GraphicsModules draw(graphics);
	const auto&           key = draw.key;
	NoImageHeap           heap;
	struct Restore {
		GraphicContext& graphics;
		const bool rebuild = graphics.precache_rebuild_vulkan;
		const PFN_vkCreateGraphicsPipelines create = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		~Restore() {
			graphics.precache_rebuild_vulkan = rebuild;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create;
		}
	} restore {graphics};
	g_startup_gate.Reset();
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
	graphics.precache_rebuild_vulkan = true;
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	Require(Access::UseDriverCache(cache), "could not initialize the graphics application cache");
	Access::QueueStartupGraphics(cache, key, draw.stages);
	Access::StartStartupJobs(cache);
	const auto deadline = std::chrono::steady_clock::now() + Woken;
	while (!Access::GraphicsReady(cache, key) && std::chrono::steady_clock::now() < deadline)
		std::this_thread::sleep_for(1ms);
	const bool ready = Access::GraphicsReady(cache, key);
	Access::CloseManifest(cache);
	Check(ready, "the graphics rebuild did not prepare its application-cache pipeline");
	{
		std::lock_guard lock(g_startup_gate.mutex);
		Check(g_startup_gate.graphics_created == 1 && g_startup_gate.graphics_lookups == 0 &&
		          g_startup_gate.graphics_cache != VK_NULL_HANDLE,
		      "the graphics rebuild did not issue exactly one direct application-cache create");
	}
	graphics.precache_rebuild_vulkan = false;
	PipelineCache::Pipeline pipeline;
	Check(Access::FindGraphics(cache, pipeline, key, draw.stages),
	      "the rebuilt graphics pipeline did not pass a protected warm lookup");
	draw.Destroy(pipeline);
	std::lock_guard lock(g_startup_gate.mutex);
	Check(g_startup_gate.graphics_created == 2 && g_startup_gate.graphics_lookups == 1,
	      "the warm graphics replay did not issue exactly one protected lookup");
}

void CacheOnlyGraphicsLinksSkipAdmission(GraphicContext& graphics) {
	if (!graphics.pipeline_library_enabled || !graphics.pipeline_cache_lookup_enabled) return;
	const GraphicsModules draw(graphics);
	const auto& key = draw.key;
	NoImageHeap heap;
	struct Restore {
		const PFN_vkCreateGraphicsPipelines create = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		~Restore() { VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create; }
	} restore;
	for (const auto probe: {StartupGate::GraphicsProbe::LibraryHit, StartupGate::GraphicsProbe::LibraryMiss}) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = restore.create;
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		Require(Access::UseDriverCache(cache), "could not initialize the graphics application cache");
		Require(Access::WarmGraphicsShaderLibraries(cache, key, draw.stages),
		        "could not prepare the test's graphics shader libraries");
		g_startup_gate.Reset();
		{
			std::lock_guard lock(g_startup_gate.mutex);
			g_startup_gate.graphics_probe = probe;
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
		auto held = Access::HoldCompilationSlot(cache);
		Require(static_cast<bool>(held), "could not reserve the compilation slot");
		Access::QueueAwaitedGraphics(cache, key, draw.stages);
		const bool hit = probe == StartupGate::GraphicsProbe::LibraryHit;
		const bool seen = g_startup_gate.WaitGraphicsEntered(2);
		const auto deadline = std::chrono::steady_clock::now() + (hit ? Woken : Asleep);
		const bool finished = seen && Access::WaitGraphics(cache, key, deadline);
		{
			std::lock_guard lock(g_startup_gate.mutex);
			Check(g_startup_gate.graphics_link_lookups == uint32_t {hit} &&
			          g_startup_gate.graphics_lookups == (hit ? 4u : 2u) &&
			          g_startup_gate.graphics_created == g_startup_gate.graphics_lookups,
			      "probing warm graphics libraries must not compile a pipeline");
		}
		held.Reset();
		Check(seen && finished == hit, "only the protected graphics link hit should bypass compilation admission");
		Check(Access::WaitGraphics(cache, key, std::chrono::steady_clock::now() + Woken) &&
		          Access::GraphicsReady(cache, key), "the graphics worker did not publish the linked pipeline");
	}
}

uint64_t ReadIndexKeptBytes(const std::filesystem::path& index_path) {
	std::ifstream file(index_path, std::ios::binary);
	uint64_t      magic      = 0;
	uint64_t      kept_bytes = 0;
	file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	file.read(reinterpret_cast<char*>(&kept_bytes), sizeof(kept_bytes));
	return file ? kept_bytes : 0u;
}

void TestShaderStoreIndexTailCatchup(GraphicContext& graphics) {
	const auto dir = std::filesystem::temp_directory_path() /
	                 ("kyty-store-tail-catchup-" +
	                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	std::error_code error;
	std::filesystem::remove_all(dir, error);
	std::filesystem::create_directories(dir, error);
	const auto store_path  = dir / "tail.shaders";
	const auto index_path  = dir / "tail.shaders.idx";
	const auto saved_index = dir / "saved.idx";
	const auto code        = EmptyComputeShader();
	NoImageHeap heap;

	{
		PipelineCache cache(graphics, &heap, store_path, false, 1, 1);
		Access::AppendComputeModule(cache, 0x5101ull, 0x101ull, code);
	}
	const auto size1 = std::filesystem::file_size(store_path, error);
	Check(size1 > 0u && std::filesystem::exists(index_path, error),
	      "first session did not write shader store and index");
	Check(ReadIndexKeptBytes(index_path) == size1, "first session index kept_bytes did not match store size");
	std::filesystem::copy_file(index_path, saved_index, std::filesystem::copy_options::overwrite_existing, error);
	Require(!error, "could not snapshot initial shader store index");

	{
		PipelineCache cache(graphics, &heap, store_path, false, 1, 1);
		Access::AppendComputeModule(cache, 0x5101ull, 0x102ull, code);
		Access::AppendComputeModule(cache, 0x5102ull, 0x201ull, code);
	}
	const auto size2 = std::filesystem::file_size(store_path, error);
	Check(size2 > size1, "second session did not append new records to shader store");
	std::filesystem::copy_file(saved_index, index_path, std::filesystem::copy_options::overwrite_existing, error);
	Require(!error, "could not restore stale shader store index");
	Require(ReadIndexKeptBytes(index_path) == size1, "stale shader store index kept_bytes mismatch");

	{
		PipelineCache cache(graphics, &heap, store_path, false, 1, 1);
		Check(Access::ComputeModuleCount(cache, 0x5101ull) == 2u,
		      "tail catchup did not restore both modules for existing program");
		Check(Access::ComputeModuleCount(cache, 0x5102ull) == 1u,
		      "tail catchup did not restore new program from unindexed tail");
		Check(ReadIndexKeptBytes(index_path) == size2,
		      "startup did not update shader store index after loading unindexed tail");
		Access::AppendComputeModule(cache, 0x5103ull, 0x301ull, code);
	}
	const auto size3 = std::filesystem::file_size(store_path, error);
	Check(size3 > size2, "third session did not append new module after tail catchup");
	Check(ReadIndexKeptBytes(index_path) == size3,
	      "shutdown did not update shader store index after startup tail catchup");

	{
		PipelineCache cache(graphics, &heap, store_path, false, 1, 1);
		Check(Access::ComputeModuleCount(cache, 0x5101ull) == 2u &&
		          Access::ComputeModuleCount(cache, 0x5102ull) == 1u &&
		          Access::ComputeModuleCount(cache, 0x5103ull) == 1u,
		      "clean reload after tail catchup lost restored modules");
	}
	std::filesystem::remove_all(dir, error);
}

void DriverCacheHitOnGraphicsCreateIsRestored(GraphicContext& graphics) {
	if (!graphics.pipeline_library_enabled || !graphics.pipeline_cache_lookup_enabled) return;
	struct RestoreBinary {
		GraphicContext& graphics;
		bool            binary_enabled;
		~RestoreBinary() { graphics.compute_pipeline_binaries = binary_enabled; }
	} restore_binary {graphics, graphics.compute_pipeline_binaries};
	graphics.compute_pipeline_binaries = false;

	const GraphicsModules draw(graphics);
	const auto&           key  = draw.key;
	NoImageHeap heap;

	PipelineCache::Pipeline whole_layout;
	CreateGraphicsPipelineLayout(graphics, whole_layout, key, draw.stages);
	struct LayoutGuard {
		const GraphicsModules&   draw;
		PipelineCache::Pipeline& layout;
		~LayoutGuard() { draw.Destroy(layout); }
	} whole_guard {draw, whole_layout};

	std::vector<uint8_t> cache_bytes;
	{
		PipelineCache warm_cache(graphics, &heap, {}, true, 1, 1);
		Require(Access::UseDriverCache(warm_cache), "could not create driver cache for warm test");
		Require(Access::WarmGraphicsShaderLibraries(warm_cache, key, draw.stages),
		        "could not warm graphics shader libraries");
		vk::Pipeline whole_pipe = nullptr;
		const auto   whole_result =
		    CreateGraphicsPipelineWhole(graphics, whole_layout, key, draw.stages, Access::DriverCache(warm_cache), {},
		                                whole_pipe);
		Require(whole_result == vk::Result::eSuccess && whole_pipe != nullptr,
		        "could not warm whole graphics pipeline");
		MemoryTelemetry::Destroy(graphics.device, whole_pipe);

		size_t size = 0;
		Require(graphics.device.getPipelineCacheData(Access::DriverCache(warm_cache), &size, nullptr) ==
		                vk::Result::eSuccess &&
		            size != 0,
		        "could not query warmed driver cache size");
		cache_bytes.resize(size);
		Require(graphics.device.getPipelineCacheData(Access::DriverCache(warm_cache), &size, cache_bytes.data()) ==
		            vk::Result::eSuccess,
		        "could not read warmed driver cache data");
		cache_bytes.resize(size);
	}

	const vk::PipelineCacheCreateInfo cache_info {.initialDataSize = cache_bytes.size(),
	                                              .pInitialData    = cache_bytes.data()};
	PipelineCache second_cache(graphics, &heap, {}, true, 1, 1);
	vk::PipelineCache                 warmed_cache = nullptr;
	Require(MemoryTelemetry::Create(graphics.device, cache_info, warmed_cache) == vk::Result::eSuccess,
	        "could not create second driver cache from warmed data");
	Access::InstallDriverCache(second_cache, warmed_cache);

	struct RestoreCreate {
		const PFN_vkCreateGraphicsPipelines create = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		~RestoreCreate() { VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create; }
	} restore_create;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
	const auto check_create = [](bool restored) {
		std::lock_guard lock(g_startup_gate.mutex);
		const auto creates = g_startup_gate.graphics_created;
		const auto lookups = g_startup_gate.graphics_lookups;
		Check(lookups == 1 && (creates == 1 || creates == 2),
		      "graphics create did not issue one no-compile probe before its optional full create");
		Check(restored == (creates == lookups), "graphics create misclassified its driver cache result");
		Check(ConsumeDriverCacheWritten() == (creates > lookups),
		      "graphics create did not mark the driver cache written according to its full create");
	};

	GraphicsDefects::NoteDrawing();
	const auto defects_before = GraphicsDefects::Total();

	for (const auto part: {PipelineLibraryPart::FragmentShader, PipelineLibraryPart::PreRasterization}) {
		PipelineCache::Pipeline part_layout;
		CreateGraphicsLibraryLayout(graphics, part_layout, draw.stages, part);
		LayoutGuard part_guard {draw, part_layout};
		g_startup_gate.Reset();
		auto built =
		    CreateGraphicsPipelineLibrary(graphics, part_layout.pipeline_layout, false, key, draw.stages, part,
		                                  warmed_cache, {});
		Check(built.pipeline != nullptr, "warmed graphics library create returned null pipeline");
		check_create(built.restored);
		MemoryTelemetry::Destroy(graphics.device, built.pipeline);
		for (const auto module: built.owned_modules) {
			if (module) graphics.device.destroyShaderModule(module, nullptr);
		}
	}

	vk::Pipeline whole_hit      = nullptr;
	bool         whole_restored = false;
	g_startup_gate.Reset();
	const auto   whole_result =
	    CreateGraphicsPipelineWhole(graphics, whole_layout, key, draw.stages, warmed_cache, {}, whole_hit,
	                                &whole_restored);
	Check(whole_result == vk::Result::eSuccess && whole_hit != nullptr,
	      "warmed whole graphics create failed");
	check_create(whole_restored);
	MemoryTelemetry::Destroy(graphics.device, whole_hit);

	g_startup_gate.Reset();
	Check(Access::WarmGraphicsShaderLibraries(second_cache, key, draw.stages),
	      "warmed recorded graphics shader libraries failed");
	std::lock_guard lock(g_startup_gate.mutex);
	Check(g_startup_gate.graphics_lookups == 2, "recorded shader libraries did not each probe once");
	Check(GraphicsDefects::Total() - defects_before ==
	          g_startup_gate.graphics_created - g_startup_gate.graphics_lookups,
	      "recorded shader library defects did not match the number of full driver creates");
}

void CheckPipelineLruEviction() {
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		Require(std::getenv("ANYPS5_REQUIRE_VULKAN") == nullptr, unavailable);
		return;
	}
	Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
	auto& graphics = gpu.graphics;
	if (!graphics.pipeline_cache_lookup_enabled) return;
	struct RestoreContextFlags {
		GraphicContext& graphics;
		bool            binary_enabled;
		bool            library_enabled;
		~RestoreContextFlags() {
			graphics.compute_pipeline_binaries = binary_enabled;
			graphics.pipeline_library_enabled  = library_enabled;
		}
	} restore_flags {graphics, graphics.compute_pipeline_binaries, graphics.pipeline_library_enabled};
	graphics.compute_pipeline_binaries = false;
	graphics.pipeline_library_enabled  = false;

	struct RestoreCreate {
		const PFN_vkCreateGraphicsPipelines create;
		const PFN_vkCreateGraphicsPipelines prev_global;
		RestoreCreate()
		    : create(VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines),
		      prev_global(g_create_graphics_pipelines) {
			g_create_graphics_pipelines = create;
		}
		~RestoreCreate() {
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create;
			g_create_graphics_pipelines                             = prev_global;
		}
	} restore_create;
	g_startup_gate.Reset();
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;

	vk::DescriptorSetLayoutBinding temp_binding {};
	temp_binding.binding         = 0;
	temp_binding.descriptorType  = vk::DescriptorType::eUniformBuffer;
	temp_binding.descriptorCount = 1;
	temp_binding.stageFlags      = vk::ShaderStageFlagBits::eVertex;
	vk::DescriptorSetLayoutCreateInfo temp_layout_info {};
	temp_layout_info.bindingCount = 1;
	temp_layout_info.pBindings    = &temp_binding;
	vk::DescriptorSetLayout temp_layout = nullptr;
	Require(graphics.device.createDescriptorSetLayout(&temp_layout_info, nullptr, &temp_layout) == vk::Result::eSuccess,
	        "could not create temporary descriptor set layout for commit template");
	struct TempLayoutGuard {
		vk::Device              device;
		vk::DescriptorSetLayout layout;
		~TempLayoutGuard() {
			if (layout) device.destroyDescriptorSetLayout(layout, nullptr);
		}
	} temp_layout_guard {graphics.device, temp_layout};

	const GraphicsModules draw_a(graphics);
	RenderContext         render(graphics, {});
	auto&                 cache     = render.GetPipelineCache();
	auto&                 executor  = render.GetRenderExecutor();
	auto&                 scheduler = render.GetCommandScheduler();
	Require(Access::UseDriverCache(cache), "could not create driver cache for pipeline LRU eviction test");

	const auto&             key_a = draw_a.key;
	PipelineCache::Pipeline pipe_a;
	Require(Access::CompileGraphics(cache, pipe_a, key_a, draw_a.stages),
	        "could not compile restorable graphics pipeline A");
	Check(pipe_a.pipeline != nullptr, "graphics pipeline A handle is null");
	Check(pipe_a.cache_restorable, "driver-cached graphics pipeline A was not marked cache_restorable");
	pipe_a.stored = true;
	auto* ptr_a   = Access::InsertGraphicsPipeline(cache, key_a, pipe_a);

	GraphicsPipelineKey key_b    = key_a;
	key_b.static_params.topology = vk::PrimitiveTopology::eLineList;
	PipelineCache::Pipeline pipe_b;
	CreateGraphicsPipelineLayout(graphics, pipe_b, key_b, draw_a.stages);
	Require(CreateGraphicsPipelineWhole(graphics, pipe_b, key_b, draw_a.stages, nullptr, {}, pipe_b.pipeline) ==
	                vk::Result::eSuccess &&
	            pipe_b.pipeline != nullptr,
	        "could not compile non-restorable graphics pipeline B");
	pipe_b.stored           = false;
	pipe_b.cache_restorable = false;
	auto* ptr_b             = Access::InsertGraphicsPipeline(cache, key_b, pipe_b);

	vk::DescriptorUpdateTemplateEntry template_entry {};
	template_entry.dstBinding      = 0;
	template_entry.dstArrayElement = 0;
	template_entry.descriptorCount = 1;
	template_entry.descriptorType  = vk::DescriptorType::eUniformBuffer;
	template_entry.offset          = 0;
	template_entry.stride          = sizeof(vk::DescriptorBufferInfo);
	vk::DescriptorUpdateTemplateCreateInfo template_info {};
	template_info.descriptorUpdateEntryCount = 1;
	template_info.pDescriptorUpdateEntries   = &template_entry;
	template_info.templateType               = vk::DescriptorUpdateTemplateType::eDescriptorSet;
	template_info.descriptorSetLayout        = temp_layout;
	vk::DescriptorUpdateTemplate commit_template = nullptr;
	Require(graphics.device.createDescriptorUpdateTemplate(&template_info, nullptr, &commit_template) ==
	            vk::Result::eSuccess,
	        "could not create commit descriptor update template");

	constexpr uint64_t TemplateKey = 0x1018ull;
	Access::BindAllGraphicsHolders(cache, executor, key_a, ptr_a, TemplateKey, commit_template);

	while (PipelineCache::UseClock() <= 4u) {
		std::this_thread::sleep_for(50ms);
	}
	ptr_a->last_use   = 1u;
	ptr_a->created_at = 1u;
	ptr_b->last_use   = 1u;
	ptr_b->created_at = 1u;
	Access::ResetTrimTimers(cache);

	const auto prev_pressure = Access::SetSimulatedPressure(graphics, 6ull << 30u, 5ull << 30u, 420ull << 20u);
	struct RestorePressureGuard {
		GraphicContext&             graphics;
		Access::MemoryOverrideState prev;
		~RestorePressureGuard() { Access::RestoreSimulatedPressure(graphics, prev); }
	} pressure_guard {graphics, prev_pressure};

	render.RunGarbageCollector();

	Check(!Access::HasGraphicsPipeline(cache, key_a), "restorable idle graphics pipeline A was not evicted");
	Check(Access::HasReleasedGraphics(cache, key_a), "evicted graphics pipeline A was not recorded in m_released_graphics");
	Check(Access::HasGraphicsPipeline(cache, key_b), "non-restorable graphics pipeline B was evicted");

	const auto holders = Access::CheckHoldersCleared(cache, executor, TemplateKey);
	Check(holders.last_graphics_cleared, "m_last_graphics_pipeline was not cleared on eviction");
	Check(holders.prepared_cleared, "m_prepared_graphics_pipeline was not cleared on eviction");
	Check(holders.draw_template_cleared, "m_draw_templates was not cleared on eviction");
	Check(holders.thin_draw_cleared, "m_thin.draw_table was not cleared on eviction");
	Check(holders.commit_cleared, "m_commit_templates was not cleared on eviction");

	scheduler.Flush();
	scheduler.Wait(scheduler.CurrentTick());

	const uint64_t compiles_before = DriverPipelineCompileCount();
	auto*          recreated       = Access::RestoreReleasedGraphics(cache, key_a, draw_a.stages);
	Check(recreated != nullptr && recreated->pipeline != nullptr,
	      "evicted graphics pipeline A was not restored on next use");
	Check(DriverPipelineCompileCount() == compiles_before,
	      "restoring evicted graphics pipeline A triggered a driver compile");
}

struct GatedImageHeap final: ShaderRecompiler::IR::ImageHeapSource {
	std::binary_semaphore entered {0};
	std::binary_semaphore gate {0};

	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest&, ShaderRecompiler::IR::ImageHeapView&) override {
		return false;
	}
	bool NullSlots(ShaderRecompiler::IR::ImageHeapView& view) override {
		view = {};
		entered.release();
		gate.acquire();
		return true;
	}
};

void GenericGraphicsUnlocksProgramLock(GraphicContext& graphics) {
	GatedImageHeap heap;
	PipelineCache  cache(graphics, &heap, {}, false, 1, 1);

	auto plan                        = std::make_shared<ShaderRecompiler::IR::ResourcePlan>();
	plan->stage                      = ShaderType::Pixel;
	plan->shader_hash                = 0x77770001ull;
	plan->resource_tracking_complete = true;
	plan->srt_plan_complete          = true;
	plan->descriptor_sources.resize(1);
	plan->descriptor_sources[0].dword_count = 8;
	plan->descriptor_sources[0].indirect_descriptor.emplace();
	plan->info.images.resize(1);
	plan->info.images[0].source        = 0;
	plan->info.images[0].indirect_root = 0;
	plan->control_flow.resize(3);
	plan->control_flow[0].condition  = ShaderRecompiler::IR::Value(false);
	plan->control_flow[0].successors = {1u, 2u};
	plan->control_flow[1].sources    = {0u};
	plan->control_flow[1].images     = {0u};
	ShaderRecompiler::IR::CompileSrtWalker(*plan, {});

	ShaderRecompiler::IR::ResourceSpecialization generic_shape;
	generic_shape.images.resize(2);
	generic_shape.images[0] = {.indirect_root = 0, .indirect_mapping_offset = 0, .heap = true};
	generic_shape.images[1] = {.indirect_root = 0, .indirect_mapping_offset = 0, .heap = true};

	ShaderParams params;
	params.hash = 0x77770001ull;
	ShaderPixelInputInfo input {};

	const auto* seeded = Access::SeedGenericGraphicsProgram(cache, params, input, plan, generic_shape);
	uint32_t    cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(ShaderType::Pixel);

	std::promise<const ShaderModule*> result_promise;
	auto                              result_future = result_promise.get_future();
	std::jthread worker([&] {
		result_promise.set_value(Access::GetGenericGraphicsProgramUnlocked(cache, params, input, cursor));
	});

	if (!heap.entered.try_acquire_for(5s)) {
		heap.gate.release();
		Check(false, "generic graphics worker did not enter MaterializeGenericGraphics");
		return;
	}

	std::promise<void> lock_promise;
	auto               lock_future = lock_promise.get_future();
	std::jthread       contender([&] {
		Access::TryAcquireAndReleaseProgramLock(cache);
		lock_promise.set_value();
	});
	const bool acquired_while_materializing = lock_future.wait_for(2s) == std::future_status::ready;
	heap.gate.release();
	if (!acquired_while_materializing) {
		contender.join();
		Check(false, "m_program_lock remained held during MaterializeGenericGraphics");
		return;
	}
	Check(result_future.wait_for(5s) == std::future_status::ready && result_future.get() == seeded,
	      "unlocked generic graphics lookup did not return the seeded generic module");
}

void CachedRuntimeDescriptorRouting(GraphicContext& graphics);
#if defined(__linux__)
void GraphicsRevalidateCpuConsumedGpuWrittenBetweenResolveAndExecute(GraphicContext& graphics) {
	constexpr uint64_t PageBytes  = 4096u;
	constexpr uint64_t GuestBytes = 0x200000u;
	void*              guest      = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) != 0 || guest == nullptr) {
		Check(false, "revalidate cpu flat load: map guest memory");
		return;
	}
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	KytyShim::InstallFaultChain();
	struct Cleanup {
		RenderContext& renderer;
		uint64_t       base;
		uint64_t       bytes;
		~Cleanup() {
			renderer.GetGpu().WaitForIdle();
			renderer.UnmapMemory(base, bytes);
			KytyShim::RemoveFaultChain();
			Libs::LibKernel::Memory::InstallGpuResources(nullptr);
			renderer.ShutdownGpu();
			(void)sceKernelMunmap(base, bytes);
		}
	} const cleanup {renderer, base_addr, GuestBytes};
	renderer.MapMemory(base_addr, GuestBytes);
	if (!renderer.GetGpu().Pipelined()) {
		return;
	}

	const auto cpu_addr     = base_addr + 0x010000u;
	const auto gpu_addr     = base_addr + 0x080000u;
	const auto no_flat_addr = base_addr + 0x100000u;
	uint32_t   init_cpu     = 0x11110000u;
	uint32_t   init_gpu     = 0x22220000u;
	uint32_t   init_noflat  = 0x33330000u;
	Libs::LibKernel::Memory::WriteBacking(cpu_addr, &init_cpu, sizeof(init_cpu));
	Libs::LibKernel::Memory::WriteBacking(gpu_addr, &init_gpu, sizeof(init_gpu));
	Libs::LibKernel::Memory::WriteBacking(no_flat_addr, &init_noflat, sizeof(init_noflat));

	ShaderRecompiler::IR::CompiledShaderInfo info_cpu;
	info_cpu.bindings.descriptor_counts[static_cast<size_t>(
	    ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt)] = 1u;
	info_cpu.info.address_bases.push_back({0u, 1u});

	ShaderRecompiler::IR::CompiledShaderInfo info_gpu;
	info_gpu.bindings.descriptor_counts[static_cast<size_t>(
	    ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt)] = 1u;

	ShaderRecompiler::IR::CompiledShaderInfo info_no_flat;

	ProgramResolution res;
	res.Reset();
	res.stages         = 3u;
	res.stage_infos[0] = &info_cpu;
	res.stage_infos[1] = &info_gpu;
	res.stage_infos[2] = &info_no_flat;
	res.resources[0].flattened_srt = {0u, 0u};
	res.resources[1].flattened_srt = {0u};
	res.resources[2].flattened_srt = {0u};

	res.reads.SetStage(0u);
	res.reads.RecordLoad(cpu_addr, init_cpu, 0u);
	res.reads.SetStage(1u);
	res.reads.RecordLoad(gpu_addr, init_gpu, 0u);
	res.reads.SetStage(2u);
	res.reads.RecordLoad(no_flat_addr, init_noflat, 0u);

	renderer.GetGpu().SendCommandSync([&] {
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers   = renderer.GetBufferCache();
		if (!scheduler.Recording()) {
			scheduler.BeginCommand();
		}
		const auto fill = [&](uint64_t addr, uint32_t word) {
			const auto [buf, off] = buffers.ObtainRange(addr, sizeof(word), true);
			Check(buf != nullptr, "revalidate cpu flat load: obtain GPU buffer range");
			if (buf != nullptr) {
				buf->Fill(off, sizeof(word), word);
			}
		};
		fill(cpu_addr, 0x44440000u);
		fill(gpu_addr, 0x55550000u);
		fill(no_flat_addr, 0x66660000u);
		(void)PageBytes;

		Check(res.Revalidate(true), "graphics revalidation with GPU writes in current tick succeeds");
		Check(res.resources[0].gpu_flat_loads.empty() && res.resources[0].flattened_srt[0] == 0x44440000u,
		      "CPU-consumed Resolve-succeeded flat address reads current-tick GPU write on CPU");
		Check(res.resources[1].gpu_flat_loads.size() == 1u &&
		          res.resources[1].gpu_flat_loads[0].address == gpu_addr &&
		          res.resources[1].gpu_flat_loads[0].slot == 0u &&
		          res.resources[1].gpu_flat_loads[0].count == 1u,
		      "GPU-only Resolve-succeeded flat address in another graphics stage stays deferred to GPU");
		Check(Libs::LibKernel::Memory::MayFaultOnGpuRead(gpu_addr, sizeof(uint32_t)),
		      "GPU-only flat address page remains GPU-modified without CPU readback");
		Check(res.resources[2].gpu_flat_loads.empty() && res.resources[2].flattened_srt[0] == 0x66660000u,
		      "graphics stage without FlattenedSrt binding stays on CPU and sees current-tick GPU write");
	});
}

void GraphicsDeferredCpuFlatReadUnlocksProgramLock(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x100000u;
	void*              guest      = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) != 0 || guest == nullptr) {
		Check(false, "deferred flat unlock: map guest memory");
		return;
	}
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);

	const auto cpu_addr   = base_addr + 0x10000u;
	const auto gpu_addr   = base_addr + 0x20000u;
	const auto sharp_addr = base_addr + 0x30000u;
	const std::array<uint32_t, 4> sharp {static_cast<uint32_t>(base_addr + 0x40000u),
	                                     static_cast<uint32_t>((base_addr + 0x40000u) >> 32u), 1024u,
	                                     0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u)};
	std::memcpy(reinterpret_cast<void*>(sharp_addr), sharp.data(), sizeof(sharp));

	const std::vector<uint32_t> code {0x34020082u, 0xf4000200u, 0xfa000000u, 0xf4080301u, 0xfa000000u,
	                                  0xbf8c0000u, 0x7e040208u, 0xe0701000u, 0x80030201u, 0xbf810000u};
	ShaderPixelInputInfo        compile_pixel {};
	std::vector<uint32_t>       compile_user(16u, 0u);
	ShaderRecompiler::CompileOptions compile_opts;
	compile_opts.stage            = ShaderType::Pixel;
	compile_opts.wave_size        = 64u;
	compile_opts.shader_hash      = 0x77770009ull;
	compile_opts.user_data        = compile_user;
	compile_opts.input_info.pixel = &compile_pixel;
	const auto prepared_source    = ShaderRecompiler::PrepareShaderSource(code, compile_opts);
	auto       translated         = ShaderRecompiler::TranslateProgram(prepared_source.decoded, compile_opts);
	auto       plan               = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(
        ShaderRecompiler::IR::ExtractResourcePlan(translated.program));

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	KytyShim::InstallFaultChain();
	struct Cleanup {
		RenderContext& renderer;
		uint64_t       base;
		uint64_t       bytes;
		~Cleanup() {
			renderer.GetGpu().WaitForIdle();
			renderer.UnmapMemory(base, bytes);
			KytyShim::RemoveFaultChain();
			Libs::LibKernel::Memory::InstallGpuResources(nullptr);
			renderer.ShutdownGpu();
			(void)sceKernelMunmap(base, bytes);
		}
	} const cleanup {renderer, base_addr, GuestBytes};
	renderer.MapMemory(base_addr, GuestBytes);
	if (!renderer.GetGpu().Pipelined()) {
		return;
	}

	uint32_t flat_slot = UINT32_MAX;
	{
		uint32_t trial_word = 0x12345678u;
		Libs::LibKernel::Memory::WriteBacking(cpu_addr, &trial_word, sizeof(trial_word));
		const std::array<uint32_t, 4> user {static_cast<uint32_t>(cpu_addr), static_cast<uint32_t>(cpu_addr >> 32u),
		                                    static_cast<uint32_t>(sharp_addr),
		                                    static_cast<uint32_t>(sharp_addr >> 32u)};
		ShaderRecompiler::IR::ResourceSnapshot       trial_res;
		ShaderRecompiler::IR::ResourceSpecialization trial_spec;
		ShaderRecompiler::IR::SrtRuntime trial_rt {.user_data = user, .runtime_stride = true};
		trial_rt.record_load = [](void* ud, uint64_t address, uint32_t, uint32_t slot) {
			const auto& ctx = *static_cast<std::pair<uint64_t, uint32_t*>*>(ud);
			if (address == ctx.first && slot != ShaderRecompiler::IR::NoFlatSlot &&
			    !ShaderRecompiler::IR::IsDescriptorSlot(slot) && slot != ShaderRecompiler::IR::ZeroTestSlot) {
				*ctx.second = slot & ~ShaderRecompiler::IR::UnreadFlatSlotFlag;
			}
		};
		std::pair<uint64_t, uint32_t*> ctx {cpu_addr, &flat_slot};
		trial_rt.userdata = &ctx;
		Check(ShaderRecompiler::IR::MaterializeResources(*plan, trial_rt, trial_res, trial_spec),
		      "deferred flat unlock: trial materialization succeeds");
		Check(flat_slot != UINT32_MAX, "deferred flat unlock: shader emits a flattened SRT slot");
		if (flat_slot == UINT32_MAX) {
			return;
		}
		ShaderPixelInputInfo seed_input {};
		ShaderParams         seed_params;
		seed_params.hash            = 0x77770009ull;
		seed_params.user_data_count = static_cast<uint32_t>(user.size());
		uint32_t cursor             = ShaderRecompiler::IR::PushData::GraphicsStageCursor(ShaderType::Pixel);
		auto&    cache     = renderer.GetPipelineCache();
		(void)Access::SeedGraphicsProgram(cache, seed_params, seed_input, plan, trial_spec, true, true, flat_slot,
		                                  cursor);
		(void)Access::SeedGraphicsProgram(cache, seed_params, seed_input, plan, trial_spec, false, true, flat_slot,
		                                  cursor);
	}

	const auto run_case = [&](bool prefer_generic, bool cpu_consumed, uint64_t target_addr, uint32_t gpu_value) {
		ShaderPixelInputInfo input {};
		const std::array<uint32_t, 4> user {static_cast<uint32_t>(target_addr), static_cast<uint32_t>(target_addr >> 32u),
		                                    static_cast<uint32_t>(sharp_addr),
		                                    static_cast<uint32_t>(sharp_addr >> 32u)};
		ShaderParams params;
		params.hash = 0x77770009ull;
		std::copy_n(user.data(), user.size(), params.user_data.data());
		params.user_data_count = static_cast<uint32_t>(user.size());
		auto& cache            = renderer.GetPipelineCache();
		if (!cpu_consumed) {
			ShaderRecompiler::IR::ResourceSnapshot       spec_res;
			ShaderRecompiler::IR::ResourceSpecialization spec;
			uint32_t word = 0u;
			Libs::LibKernel::Memory::WriteBacking(target_addr, &word, sizeof(word));
			ShaderRecompiler::IR::SrtRuntime rt {.user_data = user, .runtime_stride = true};
			(void)ShaderRecompiler::IR::MaterializeResources(*plan, rt, spec_res, spec);
			const uint32_t cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(ShaderType::Pixel);
			(void)Access::SeedGraphicsProgram(cache, params, input, plan, spec, prefer_generic, true, std::nullopt,
			                                  cursor);
		}
		renderer.GetGpu().SendCommandSync([&] {
			auto& scheduler = renderer.GetCommandScheduler();
			auto& buffers   = renderer.GetBufferCache();
			if (!scheduler.Recording()) {
				scheduler.BeginCommand();
			}
			const auto [buf, off] = buffers.ObtainRange(target_addr, sizeof(gpu_value), true);
			Check(buf != nullptr, "deferred flat unlock: obtain GPU buffer range");
			if (buf != nullptr) {
				buf->Fill(off, sizeof(gpu_value), gpu_value);
			}
			struct HookState {
				PipelineCache& cache;
				bool           flushed  = false;
				bool           unlocked = true;
			} hook_state {cache};
			scheduler.SetSubmitHook(
			    [](void* userdata, Libs::Graphics::CommandBuffer&, SubmitInfo&) {
				    auto&              state = *static_cast<HookState*>(userdata);
				    state.flushed            = true;
				    std::promise<void> done;
				    auto               fut = done.get_future();
				    std::jthread       contender([&] {
					    Access::TryAcquireAndReleaseProgramLock(state.cache);
					    done.set_value();
				    });
				    if (fut.wait_for(2s) != std::future_status::ready) {
					    state.unlocked = false;
					    contender.detach();
				    }
			    },
			    &hook_state);
			uint32_t    cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(ShaderType::Pixel);
			const auto* mod    = Access::GetGraphicsProgramUnlocked(cache, params, input, cursor, prefer_generic);
			scheduler.SetSubmitHook(nullptr, nullptr);
			Check(mod != nullptr && input.stage.resources != nullptr, "deferred flat unlock: GetProgram returns module");
			if (mod == nullptr || input.stage.resources == nullptr) {
				return;
			}
			if (cpu_consumed) {
				Check(hook_state.flushed && hook_state.unlocked,
				      std::string("CPU-required graphics flat read flushes current tick outside m_program_lock (") +
				          (prefer_generic ? "generic)" : "cached)"));
				Check(input.stage.resources->gpu_flat_loads.empty() &&
				          input.stage.resources->flattened_srt[flat_slot] == gpu_value,
				      "CPU-required graphics flat read observes current-tick GPU write");
			} else {
				Check(!hook_state.flushed && input.stage.resources->gpu_flat_loads.size() == 1u,
				      "GPU-only graphics flat read defers to gpu_flat_loads without flushing");
			}
		});
	};
	run_case(true, true, cpu_addr, 0x77771234u);
	run_case(false, true, cpu_addr, 0x77775678u);
	run_case(true, false, gpu_addr, 0x88881234u);
}
#endif

bool DriverMissesEveryLookup(GraphicContext& graphics) {
	if (!graphics.pipeline_cache_lookup_enabled) return false;
	const auto                         code = SizedComputeShader(3);
	const vk::ShaderModuleCreateInfo   module_info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
	const vk::PipelineLayoutCreateInfo layout_info {};
	const vk::PipelineCacheCreateInfo  cache_info {};
	vk::ShaderModule                   module;
	vk::PipelineLayout                 layout;
	vk::PipelineCache                  cache;
	Require(graphics.device.createShaderModule(&module_info, nullptr, &module) == vk::Result::eSuccess &&
	            graphics.device.createPipelineLayout(&layout_info, nullptr, &layout) == vk::Result::eSuccess &&
	            graphics.device.createPipelineCache(&cache_info, nullptr, &cache) == vk::Result::eSuccess,
	        "could not prepare the driver cache probe");
	vk::ComputePipelineCreateInfo info {
	    .stage  = {.stage = vk::ShaderStageFlagBits::eCompute, .module = module, .pName = "main"},
	    .layout = layout,
	};
	vk::Pipeline created;
	vk::Pipeline found;
	const auto   create = graphics.device.createComputePipelines(cache, 1, &info, nullptr, &created);
	info.flags          = vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	const auto   lookup = create == vk::Result::eSuccess
	                          ? graphics.device.createComputePipelines(cache, 1, &info, nullptr, &found)
	                          : create;
	graphics.device.destroyPipeline(found, nullptr);
	graphics.device.destroyPipeline(created, nullptr);
	graphics.device.destroyPipelineCache(cache, nullptr);
	graphics.device.destroyPipelineLayout(layout, nullptr);
	graphics.device.destroyShaderModule(module, nullptr);
	Require(create == vk::Result::eSuccess, "the driver cache probe could not create its pipeline");
	Require(lookup == vk::Result::eSuccess || lookup == vk::Result::ePipelineCompileRequired,
	        "the driver cache probe lookup failed: " + vk::to_string(lookup));
	return lookup == vk::Result::ePipelineCompileRequired;
}

int Run(GraphicContext& graphics) {
	Require(Config::AsyncPipelinesEnabled(), "the test needs KYTY_ASYNC_PIPELINES on");
	const auto code = EmptyComputeShader();
	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics);
	g_driver_misses_lookups = DriverMissesEveryLookup(graphics);
	if (g_driver_misses_lookups) {
		std::printf("%s: the driver answers VK_PIPELINE_COMPILE_REQUIRED to a lookup of a pipeline it has just created in "
		            "the same pipeline cache; the test's gates answer the lookups of the pipelines created in a pipeline "
		            "cache\n",
		            Name);
	}
	g_create_shader_module = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule = ObserveShaderModule;
	g_gate.real = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = GatedCreateComputePipelines;
	g_create_graphics_pipelines = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = GatedCreateGraphicsPipelines;
	PrecookedDispatchDoesNotWait(graphics, code);
	{
		NoImageHeap   heap;
		const Module foreground(graphics, code, 0xa5c0003u);
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		Require(Access::AsyncWorkersRunning(cache), "the pipeline cache started no async workers");
		TranslateBeforeWorkerAdmission(cache);
		ComputeWaitWokenByWorker(cache, graphics, code);
		GraphicsWaitWokenAtTheEnd(cache);
		StopWakesEveryWait(cache, graphics, code);
		SaveDriverCache(cache, graphics);
		CancelForegroundCompile(cache, foreground);
	}
	BoundedShutdownDefersOnBlockedCompiles(graphics, code);
	CancelWakesWorkerWaits(graphics, code);
	CancelWakesTranslationWait(graphics);
	SyncCompilesRunTogether(graphics, code);
	StartupJobsYieldToTheTitle(graphics, code, 0);
	StartupJobsYieldToTheTitle(graphics, code, 64);
	StartupLoadsPassTheCompiles(graphics);
	FirstUseSkipsTheQueue(graphics);
	PrecookReleasesSavedPipelines(graphics);
	SpilledModulesComeBack(graphics);
	RebuildGraphicsApplicationCache(graphics);
	{
		NoImageHeap   heap;
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		PipelineManifest manifest;
		ManifestModule   empty_only {};
		empty_only.stage     = ShaderType::Compute;
		empty_only.code_hash = 0x1111000011110001ull;
		empty_only.specialization.buffers.push_back({.packed_stride = 0u, .zero_stride_oob = true, .scalar_empty = true});
		ManifestModule baked_direct {};
		baked_direct.stage     = ShaderType::Compute;
		baked_direct.code_hash = 0x1111000011110002ull;
		baked_direct.specialization.buffers.push_back(
		    {.packed_stride = 16u | ShaderRecompiler::IR::StructuredBufferBounds});
		manifest.modules.push_back(empty_only);
		manifest.modules.push_back(baked_direct);
		std::array<PipelineManifest*, 1> manifests {&manifest};
		Access::ApplyDecideRuntimeStrides(cache, manifests);
		Check(Access::ContainsRuntimeStride(cache, empty_only.ProgramHash()),
		      "empty-only compute manifest keeps runtime stride enabled");
		Check(!Access::ContainsRuntimeStride(cache, baked_direct.ProgramHash()),
		      "baked direct compute manifest disables runtime stride");
	}
	CacheOnlyGraphicsLinksSkipAdmission(graphics);
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = g_create_graphics_pipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = g_gate.real;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule = g_create_shader_module;
	TestShaderStoreIndexTailCatchup(graphics);
	DriverCacheHitOnGraphicsCreateIsRestored(graphics);
	GenericGraphicsUnlocksProgramLock(graphics);
	CachedRuntimeDescriptorRouting(graphics);
	return g_failures != 0 ? 1 : 0;
}

void CachedRuntimeDescriptorRouting(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes      = 0x200000u;
	constexpr int      CpuReadWrite    = 0x03;
	constexpr uint32_t FormatTexture   = static_cast<uint32_t>(Prospero::BufferFormat::k8UScaled);
	constexpr uint32_t Format32UInt    = 20u;
	constexpr uint32_t Format32x3Float = 74u;
	constexpr uint32_t SwizzleXyzw     = 0xfacu;
	constexpr uint32_t RowStride       = 120u;
	constexpr uint32_t RowOffset       = 8u;
	constexpr std::array<uint32_t, 18> SamplerTableWords {
	    0xbe940b02u, 0x8714ff14u, 0x0001ffffu, 0x8f158414u, 0xf4280606u, 0x2a000000u,
	    0xf40c0200u, 0xfa000000u, 0xbf8cc07fu, 0x7e0802f0u, 0x7e0a02f0u, 0x7e0c0280u,
	    0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0xe0781000u, 0x80010006u, 0xbf810000u,
	};
	constexpr std::array<uint32_t, 25> RowLoopWords {
	    0x7e0e0300u, 0x7e100280u, 0x7e120280u, 0x7e140280u, 0x340c0084u, 0xbe8d0380u, 0xbf0a0c0du,
	    0xbf84000eu, 0x930eff0du, 0x00000078u, 0x800e880eu, 0xf4280200u, 0x1c000000u, 0xbf8cc07fu,
	    0xe0082000u, 0x80020007u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u, 0x3a14050au, 0x800d810du,
	    0xbf82fff0u, 0xe07c1000u, 0x80010806u, 0xbf810000u,
	};
	constexpr std::array<uint32_t, 16> VertexWords {
	    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
	    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u,
	};
	auto sampler_pixel_words = SamplerTableWords;
	sampler_pixel_words[15] = 0xf800180fu;
	sampler_pixel_words[16] = 0x03020100u;

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, GuestBytes, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest test memory for runtime descriptor routing");
	struct GuestMappingGuard {
		uint64_t address = 0;
		uint64_t bytes   = 0;
		~GuestMappingGuard() {
			if (address != 0) (void)sceKernelMunmap(address, bytes);
		}
	} const mapping_guard {reinterpret_cast<uint64_t>(guest), GuestBytes};
	std::memset(guest, 0, GuestBytes);

	const auto base            = mapping_guard.address;
	const auto cs_sampler_code = base + 0x1000u;
	const auto cs_buffer_code  = base + 0x2000u;
	const auto vs_code         = base + 0x3000u;
	const auto ps_code         = base + 0x4000u;
	const auto srt_addr        = base + 0x10000u;
	const auto tex_addr        = base + 0x18000u;
	const auto vertex_addr     = base + 0x20000u;
	const auto table_addr      = base + 0x40000u;
	const auto out_addr        = base + 0x1e0000u;

	const auto poke32 = [](uint64_t address, uint32_t value) {
		std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
	};
	const auto make_sharp = [](uint64_t address, uint32_t records, uint32_t format, uint32_t swizzle, uint32_t select) {
		return std::array<uint32_t, 4> {
		    static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu), records,
		    swizzle | (format << 12u) | (1u << 24u) | (select << 28u)};
	};
	const auto make_vertices = [](uint64_t address, uint32_t swizzle) {
		return std::array<uint32_t, 4> {
		    static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu) | (12u << 16u), 64u,
		    swizzle | (Format32x3Float << 12u)};
	};
	const auto select = [](uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
		return x | (y << 3u) | (z << 6u) | (w << 9u);
	};

	std::memcpy(reinterpret_cast<void*>(cs_sampler_code), SamplerTableWords.data(), sizeof(SamplerTableWords));
	std::memcpy(reinterpret_cast<void*>(cs_buffer_code), RowLoopWords.data(), sizeof(RowLoopWords));
	std::memcpy(reinterpret_cast<void*>(vs_code), VertexWords.data(), sizeof(VertexWords));
	std::memcpy(reinterpret_cast<void*>(ps_code), sampler_pixel_words.data(),
	            sampler_pixel_words.size() * sizeof(uint32_t));
	static Libs::Graphics::ShaderUserData vs_user_data {};
	static Libs::Graphics::ShaderUserData ps_user_data {};
	ShaderMapUserData(cs_sampler_code,
	                  {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(SamplerTableWords)});
	ShaderMapUserData(cs_buffer_code,
	                  {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(RowLoopWords)});
	ShaderMapUserData(vs_code, {.type            = Prospero::ShaderBinaryType::kGs,
	                            .user_data       = &vs_user_data,
	                            .code_size_bytes = sizeof(VertexWords)});
	ShaderMapUserData(ps_code, {.type            = Prospero::ShaderBinaryType::kPs,
	                            .user_data       = &ps_user_data,
	                            .code_size_bytes = static_cast<uint32_t>(sampler_pixel_words.size() * sizeof(uint32_t))});

	const auto make_tsharp = [&](uint32_t swizzle) {
		const auto tex_base = tex_addr >> 8u;
		return std::array<uint32_t, 8> {
		    static_cast<uint32_t>(tex_base),
		    static_cast<uint32_t>((tex_base >> 32u) & 0xffu) | (FormatTexture << 20u) | (3u << 30u),
		    15u,
		    swizzle | (9u << 28u),
		    0u,
		    0u,
		    0u,
		    0u,
		};
	};
	const auto write_tsharp = [&](const std::array<uint32_t, 8>& tsharp) {
		for (uint32_t word = 0; word < 8u; ++word) poke32(srt_addr + word * 4u, tsharp[word]);
	};
	const auto tsharp_rt  = make_tsharp(select(6u, 5u, 4u, 7u));
	const auto tsharp_ord = make_tsharp(SwizzleXyzw);
	poke32(table_addr, 0x12u);

	const std::array<std::array<uint32_t, 4>, 2> rows {
	    make_vertices(vertex_addr, SwizzleXyzw),
	    make_vertices(vertex_addr, select(4u, 5u, 3u, 7u)),
	};
	for (uint32_t row = 0; row < rows.size(); ++row) {
		for (uint32_t word = 0; word < 4u; ++word) {
			poke32(vertex_addr + 0x1000u + RowOffset + row * RowStride + word * 4u, rows[row][word]);
		}
	}

	std::vector<DeferredHeapRequest> heap_requests;
	DeferredImageHeap                heap(heap_requests, false);
	PipelineCache                    cache(graphics, &heap, {}, true, 1, 1);

	{
		const auto cs_hash = ShaderHashAt(cs_sampler_code);
		HW::ComputeShaderInfo regs {};
		regs.cs_regs.data_addr    = cs_sampler_code;
		regs.cs_regs.wave_size    = 64;
		regs.cs_regs.num_thread_x = 64;
		regs.cs_regs.num_thread_y = 1;
		regs.cs_regs.num_thread_z = 1;
		regs.cs_regs.user_sgpr    = 16;
		regs.cs_user_sgpr.value[0] = static_cast<uint32_t>(srt_addr);
		regs.cs_user_sgpr.value[1] = static_cast<uint32_t>(srt_addr >> 32u);
		regs.cs_user_sgpr.value[2] = 0u;
		const auto output          = make_sharp(out_addr, 64u * 16u, Format32UInt, SwizzleXyzw, 3u);
		std::copy(output.begin(), output.end(), regs.cs_user_sgpr.value + 4);
		const auto set_sampler_table = [&](uint32_t records) {
			const auto table = make_sharp(table_addr, records, Format32UInt, SwizzleXyzw, 3u);
			std::copy(table.begin(), table.end(), regs.cs_user_sgpr.value + 12);
		};

		write_tsharp(tsharp_rt);
		set_sampler_table(0x100020u);
		ShaderComputeInputInfo input1 {};
		const auto*            first = cache.GetComputeProgram(regs, input1);
		Require(first != nullptr, "compute runtime sampler fallback did not return a module");
		const auto base_state =
		    Access::ProgramRouting(cache, ShaderType::Compute, cs_hash, false, false, false);
		Check(base_state.found && base_state.modules_empty && base_state.prefer_runtime_samplers,
		      "compute runtime sampler routing was not cached on the empty base program");
		ShaderComputeInputInfo input2 {};
		Check(cache.GetComputeProgram(regs, input2) == first,
		      "cached compute runtime sampler routing did not reuse the sister module");
		ShaderComputeInputInfo input3 {};
		ProgramResolution      ahead3;
		const auto*            ahead_mod = cache.GetComputeProgramAhead(regs, input3, ahead3);
		Check(ahead_mod == first && !ahead3.reads.Failed(),
		      "compute ahead lookup did not resolve through cached prefer_runtime_samplers");

		poke32(table_addr + 16u, 0x24u);
		set_sampler_table(0x100040u);
		ShaderComputeInputInfo input4 {};
		Check(cache.GetComputeProgram(regs, input4) == first,
		      "compute runtime sampler routing did not survive a sampler table change");
		ShaderComputeInputInfo input5 {};
		ProgramResolution      ahead5;
		Check(cache.GetComputeProgramAhead(regs, input5, ahead5) == first && !ahead5.reads.Failed(),
		      "compute ahead lookup did not resolve through cached runtime routing after table change");

		write_tsharp(tsharp_ord);
		set_sampler_table(0x40u);
		Access::SetProgramSkipDispatch(cache, ShaderType::Compute, cs_hash, false, true, true);
		ShaderComputeInputInfo input6 {};
		const auto*            ordinary = cache.GetComputeProgram(regs, input6);
		Require(ordinary != nullptr && ordinary != first,
		        "compute execute recovery did not fall back to the ordinary module when runtime routing failed");
		const auto cleared_state =
		    Access::ProgramRouting(cache, ShaderType::Compute, cs_hash, false, false, false);
		Check(cleared_state.found && !cleared_state.prefer_runtime_samplers && !cleared_state.modules_empty,
		      "compute execute recovery did not clear prefer_runtime_samplers");

		Access::SetProgramSkipDispatch(cache, ShaderType::Compute, cs_hash, false, true, false);
		write_tsharp(tsharp_rt);
		set_sampler_table(0x100020u);
		ShaderComputeInputInfo input7 {};
		Check(cache.GetComputeProgram(regs, input7) == first,
		      "compute runtime sampler routing did not re-engage on a huge table");
		Check(Access::ProgramRouting(cache, ShaderType::Compute, cs_hash, false, false, false).prefer_runtime_samplers,
		      "compute runtime sampler hint was not re-set after fallback");

		write_tsharp(tsharp_ord);
		set_sampler_table(0x40u);
		ShaderComputeInputInfo input8 {};
		ProgramResolution      ahead8;
		const auto*            recovered_ahead = cache.GetComputeProgramAhead(regs, input8, ahead8);
		Check(recovered_ahead == ordinary && !ahead8.reads.Failed(),
		      "compute ahead lookup did not fall back cleanly from hinted runtime routing to the ordinary module");
	}

	if (graphics.subgroup_size == 0u || graphics.subgroup_size >= 32u) {
		HW::ComputeShaderInfo regs {};
		regs.cs_regs.data_addr    = cs_buffer_code;
		regs.cs_regs.wave_size    = 64;
		regs.cs_regs.num_thread_x = 64;
		regs.cs_regs.num_thread_y = 1;
		regs.cs_regs.num_thread_z = 1;
		regs.cs_regs.user_sgpr    = 16;
		const auto table           = make_sharp(vertex_addr + 0x1000u, 0x1000u, Format32UInt, SwizzleXyzw, 3u);
		const auto output          = make_sharp(out_addr, 64u * 16u, Format32UInt, SwizzleXyzw, 3u);
		std::copy(table.begin(), table.end(), regs.cs_user_sgpr.value);
		std::copy(output.begin(), output.end(), regs.cs_user_sgpr.value + 4);
		regs.cs_user_sgpr.value[12] = static_cast<uint32_t>(rows.size());

		ShaderComputeInputInfo input1 {};
		const auto*            first = cache.GetComputeProgram(regs, input1);
		Require(first != nullptr, "compute runtime buffer fallback did not return a module");
		const auto base_state =
		    Access::ProgramRouting(cache, ShaderType::Compute, ShaderHashAt(cs_buffer_code), false, false, false);
		Check(base_state.found && base_state.modules_empty && base_state.prefer_runtime_buffers,
		      "compute runtime buffer routing was not cached on the empty base program");
		ShaderComputeInputInfo input2 {};
		Check(cache.GetComputeProgram(regs, input2) == first,
		      "cached compute runtime buffer routing did not reuse the sister module");
		ShaderComputeInputInfo input3 {};
		ProgramResolution      ahead;
		const auto*            ahead_mod = cache.GetComputeProgramAhead(regs, input3, ahead);
		Check(ahead_mod == first && !ahead.reads.Failed(),
		      "compute ahead lookup did not resolve through cached prefer_runtime_buffers");
	} else {
		std::printf("kyty_shim_runtime_descriptor_routing: skipped compute runtime_buffers on host subgroup size %u\n",
		            graphics.subgroup_size);
	}

	{
		const auto     ps_hash = ShaderHashAt(ps_code);
		HW::Context    ctx;
		HW::UserConfig ucfg;
		HW::Shader     sh;
		ctx.SetShaderMask(0xfu);
		ctx.SetRenderTargetMask(0xfu);
		ctx.SetTargetOutputMode(0u, 1u);
		ctx.SetColorControl({.mode = 1u});
		ucfg.SetPrimitiveType(Prospero::PrimitiveType::kTriList);
		sh.SetEsShaderBase(vs_code);
		sh.SetGsShaderResource2({.user_sgpr = 1u});
		sh.SetPsShaderBase(ps_code);
		sh.SetPsShaderResource2({.user_sgpr = 16u});
		sh.SetPsUserSgpr(0u, static_cast<uint32_t>(srt_addr));
		sh.SetPsUserSgpr(1u, static_cast<uint32_t>(srt_addr >> 32u));
		sh.SetPsUserSgpr(2u, 0u);
		const auto set_ps_sampler_table = [&](uint32_t records) {
			const auto table = make_sharp(table_addr, records, Format32UInt, SwizzleXyzw, 3u);
			for (uint32_t w = 0; w < 4u; ++w) sh.SetPsUserSgpr(12u + w, table[w]);
		};

		write_tsharp(tsharp_rt);
		set_ps_sampler_table(0x100020u);
		DrawRenderState state1;
		Require(Access::ResolveGraphics(cache, ctx, ucfg, sh, state1, false) &&
		            state1.ps_input_info.stage.module != nullptr,
		        "graphics runtime sampler fallback did not return a pixel module");
		const auto* first_ps = state1.ps_input_info.stage.module;
		const auto  base_state =
		    Access::ProgramRouting(cache, ShaderType::Pixel, ps_hash, false, false, false);
		Check(base_state.found && base_state.modules_empty && base_state.prefer_runtime_samplers,
		      "graphics runtime sampler routing was not cached on the empty base program");
		DrawRenderState state2;
		Require(Access::ResolveGraphics(cache, ctx, ucfg, sh, state2, false),
		        "cached graphics runtime sampler lookup returned no modules");
		Check(state2.ps_input_info.stage.module == first_ps,
		        "cached graphics runtime sampler routing did not reuse the sister module");
		DrawRenderState   state3;
		ProgramResolution ahead3;
		Check(cache.GetGraphicsProgramsAhead(ctx, ucfg, sh, state3, ahead3) && !ahead3.reads.Failed() &&
		          state3.ps_input_info.stage.module == first_ps,
		      "graphics ahead lookup did not resolve through cached prefer_runtime_samplers");

		poke32(table_addr + 32u, 0x36u);
		set_ps_sampler_table(0x100040u);
		DrawRenderState state4;
		Require(Access::ResolveGraphics(cache, ctx, ucfg, sh, state4, false) &&
		            state4.ps_input_info.stage.module == first_ps,
		        "graphics runtime sampler routing did not survive a sampler table change");
		DrawRenderState   state5;
		ProgramResolution ahead5;
		Check(cache.GetGraphicsProgramsAhead(ctx, ucfg, sh, state5, ahead5) && !ahead5.reads.Failed() &&
		          state5.ps_input_info.stage.module == first_ps,
		      "graphics ahead lookup did not resolve through cached runtime routing after table change");

		write_tsharp(tsharp_ord);
		set_ps_sampler_table(0x40u);
		Access::SetProgramSkipDispatch(cache, ShaderType::Pixel, ps_hash, false, true, true);
		DrawRenderState state6;
		Require(Access::ResolveGraphics(cache, ctx, ucfg, sh, state6, false) &&
		            state6.ps_input_info.stage.module != nullptr &&
		            state6.ps_input_info.stage.module != first_ps,
		        "graphics execute recovery did not fall back to the ordinary module when runtime routing failed");
		const auto* ordinary_ps = state6.ps_input_info.stage.module;
		const auto  cleared_state =
		    Access::ProgramRouting(cache, ShaderType::Pixel, ps_hash, false, false, false);
		Check(cleared_state.found && !cleared_state.prefer_runtime_samplers && !cleared_state.modules_empty,
		      "graphics execute recovery did not clear prefer_runtime_samplers");

		Access::SetProgramSkipDispatch(cache, ShaderType::Pixel, ps_hash, false, true, false);
		write_tsharp(tsharp_rt);
		set_ps_sampler_table(0x100020u);
		DrawRenderState state7;
		Require(Access::ResolveGraphics(cache, ctx, ucfg, sh, state7, false) &&
		            state7.ps_input_info.stage.module == first_ps,
		        "graphics runtime sampler routing did not re-engage on a huge table");
		Check(Access::ProgramRouting(cache, ShaderType::Pixel, ps_hash, false, false, false).prefer_runtime_samplers,
		      "graphics runtime sampler hint was not re-set after fallback");

		write_tsharp(tsharp_ord);
		set_ps_sampler_table(0x40u);
		DrawRenderState   state8;
		ProgramResolution ahead8;
		Check(cache.GetGraphicsProgramsAhead(ctx, ucfg, sh, state8, ahead8) && !ahead8.reads.Failed() &&
		          state8.ps_input_info.stage.module == ordinary_ps,
		      "graphics ahead lookup did not fall back cleanly from hinted runtime routing to the ordinary module");
	}
}

#if defined(__linux__)
constexpr const char* SigtermName = "kyty_shim_async_pipeline_sigterm";
std::future<ComputeWait>* g_sigterm_wait = nullptr;
std::chrono::steady_clock::time_point g_sigterm_sent;
std::filesystem::path* g_sigterm_profile_dir = nullptr;
std::atomic<uint32_t>  g_sigterm_sink_calls {0};

void CheckSigterm() {
	const bool woken = g_sigterm_wait->wait_for(5s) == std::future_status::ready;
	const auto woken_ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_sigterm_sent).count();
	SetGate(true);
	if (!woken) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM did not end the compile wait\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	if (g_sigterm_wait->get().pipeline != nullptr) {
		std::fprintf(stderr, "FAILED: %s: the dispatch cancelled by SIGTERM received a pipeline\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	if (g_sigterm_sink_calls.load(std::memory_order_acquire) != 0) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM recorded a compile-cancelled failure into the failure sink\n",
		             SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	if (Common::FrameProfile::On()) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM left frame profiling active\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	const auto report_path = *g_sigterm_profile_dir / "report.md";
	std::error_code error;
	if (!std::filesystem::exists(report_path, error)) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM did not write report.md\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	std::ifstream report_in(report_path);
	const std::string report((std::istreambuf_iterator<char>(report_in)), std::istreambuf_iterator<char>());
	report_in.close();
	std::filesystem::remove_all(*g_sigterm_profile_dir, error);
	if (report.find("rendering: failed") != std::string::npos ||
	    report.find("compile-cancelled") != std::string::npos) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM recorded compile-cancelled skips in report.md\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	std::printf("%s: SIGTERM ended the compile wait in %.1f ms\n%s: ok\n", SigtermName, woken_ms, SigtermName);
	std::fflush(stdout);
}

int RunSigterm(GraphicContext& graphics) {
	Require(Config::AsyncPipelinesEnabled(), "the test needs KYTY_ASYNC_PIPELINES on");
	const auto code = EmptyComputeShader();
	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics);
	g_gate.real = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = GatedCreateComputePipelines;
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	g_sigterm_profile_dir =
	    new std::filesystem::path(std::filesystem::temp_directory_path() /
	                              ("kyty-sigterm-profile-" + std::to_string(stamp)));
	Require(Common::FrameProfile::Start(g_sigterm_profile_dir->string(), 0, 300),
	        "could not start frame profile for SIGTERM test");
	Common::FrameProfile::EndFrame(-1);
	g_sigterm_sink_calls.store(0, std::memory_order_relaxed);
	Common::FrameProfile::SetFailureSink([](uint8_t, uint8_t, int32_t, int32_t) noexcept {
		g_sigterm_sink_calls.fetch_add(1, std::memory_order_relaxed);
	});
	auto* heap   = new NoImageHeap;
	auto* module = new Module(graphics, code, 0xa5c0006u);
	module->module.info.shader_hash = 0xa5c0006u;
	auto* cache  = new PipelineCache(graphics, heap, {}, true, 1, 1);
	KernelEnableHostTermination_nid_no_patch();
	cache->CancelCompileWaitsOn(LibcShutdownToken_nid_postfix());
	LibcRegisterShutdown_nid_postfix(CheckSigterm);
	const auto entered = ComputeEntered();
	SetGate(false);
	g_sigterm_wait = new std::future<ComputeWait>(WaitCompute(*cache, *module, true));
	Require(WaitComputeEntered(entered), "the compile did not reach the driver");
	g_sigterm_sent = std::chrono::steady_clock::now();
	Require(kill(getpid(), SIGTERM) == 0, "could not send SIGTERM");
	if (g_sigterm_wait->wait_for(5s) != std::future_status::ready) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM did not end the compile wait\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	LibcAwaitExit_nid_postfix();
}
#endif

}

extern "C" int RunKytyAsyncPipelineSigtermTest() {
#if defined(__linux__)
	try {
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		auto*       device = new Device;
		std::string error;
		if (!CreateHeadlessVulkan(device->graphics, nullptr, error)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr &&
			                      !error.starts_with("missing required Vulkan device extension ");
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", SigtermName, required ? "FAILED" : "skipped",
			             error.c_str());
			return required ? 1 : 77;
		}
		return RunSigterm(device->graphics);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", SigtermName, error.what());
		return 1;
	}
#else
	std::puts("kyty_shim_async_pipeline_sigterm: skipped, SIGTERM is a Linux signal");
	return 77;
#endif
}

extern "C" int RunKytyAsyncPipelineWaitsTest() {
	try {
		const Common::SoftExitScope soft_exit;
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		BoundedRendererShutdown();
		if (g_failures != 0) return 1;
		{
			Device      device;
			std::string error;
			if (!CreateHeadlessVulkan(device.graphics, nullptr, error)) {
				const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr &&
				                      !error.starts_with("missing required Vulkan device extension ");
				std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", Name, required ? "FAILED" : "skipped",
				             error.c_str());
				return required ? 1 : 77;
			}
			if (Run(device.graphics) != 0) return 1;
		}
		CheckPipelineLruEviction();
		if (g_failures != 0) return 1;
		std::printf("%s: ok\n", Name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", Name, error.what());
		return 1;
	}
}

extern "C" int RunKytyGenericGraphicsUnlockTest() {
	constexpr const char* name = "kyty_shim_generic_graphics_unlock";
	try {
		const Common::SoftExitScope soft_exit;
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n",
			             name, required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		GenericGraphicsUnlocksProgramLock(gpu.graphics);
#if defined(__linux__)
		GraphicsRevalidateCpuConsumedGpuWrittenBetweenResolveAndExecute(gpu.graphics);
		GraphicsDeferredCpuFlatReadUnlocksProgramLock(gpu.graphics);
#endif
		if (g_failures != 0) return 1;
		std::printf("%s: ok\n", name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", name, error.what());
		return 1;
	}
}

extern "C" int RunKytyRuntimeDescriptorRoutingTest() {
	constexpr const char* name = "kyty_shim_runtime_descriptor_routing";
	try {
		const Common::SoftExitScope soft_exit;
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.InitializeWithUniformBufferStandardLayout(true, false)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", name, required ? "FAILED" : "skipped",
			             unavailable);
			return required ? 1 : 77;
		}
		struct HeapLayoutGuard {
			GraphicContext& graphics;
			~HeapLayoutGuard() {
				if (graphics.image_heap_layout) {
					graphics.device.destroyDescriptorSetLayout(graphics.image_heap_layout, nullptr);
					graphics.image_heap_layout = nullptr;
				}
			}
		} const heap_layout_guard {gpu.graphics};
		gpu.graphics.image_heap_layout = ImageHeap::CreateLayout(gpu.graphics);
		vk::PhysicalDeviceVulkan11Properties properties11 {};
		vk::PhysicalDeviceProperties2        properties2 {.pNext = &properties11};
		gpu.graphics.physical_device.getProperties2(&properties2);
		gpu.graphics.subgroup_size = properties11.subgroupSize;
		CachedRuntimeDescriptorRouting(gpu.graphics);
		if (g_failures != 0) return 1;
		std::printf("%s: ok\n", name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", name, error.what());
		return 1;
	}
}
