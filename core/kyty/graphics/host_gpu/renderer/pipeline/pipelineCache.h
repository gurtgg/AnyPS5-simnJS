#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "graphics/host_gpu/memoryTelemetry.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/frameProfile.h"
#include "common/threadSafety.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineWaitCause.h"
#include "graphics/host_gpu/renderer/pipeline/foregroundCompile.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "common/skipLog.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <functional>
#include <iosfwd>
#include <span>
#if defined(ANYPS5_KYTY)
#include <source_location>
#endif
#include <stop_token>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <vector>

namespace Libs::Graphics {

struct KYTY_CAPABILITY("programs lock") ProgramSpinLock {
	std::atomic_flag flag;
};

struct DeferredHeapRequest;

enum class AheadRefusal : uint8_t {
	None,
	Read,
	Stage,
	Compiling,
	Shape,
	Calls,
	ImageHeap,
	Materialize,
	Variant,
	GpuVariant,
	Count
};

enum class StaleRead : uint8_t {
	None,
	Failed,
	ZeroTest,
	CpuWrite,
	GpuWrite,
	Strict,
	AroundGpuWrite,
	Count
};

class GuestReadLog {
public:
	void Clear() {
		m_entries.clear();
		m_bytes.clear();
		m_flat_loads.clear();
		m_words.clear();
		m_refresh.clear();
		m_stage       = 0;
		m_plan        = nullptr;
		m_failed      = false;
		m_refusal     = AheadRefusal::None;
		m_stale       = StaleRead::None;
		m_gpu_written = false;
		m_around      = false;
		(void)NextCheckedGen();
#if defined(ANYPS5_KYTY)
		m_deferred_words     = 0;
		m_deferred_gpu_words = 0;
#endif
	}
	bool               Read(uint64_t address, void* data, uint64_t size, bool strict);
	bool               ReadCallBytes(uint64_t address, std::span<uint32_t> values);
	void               RecordLoad(uint64_t address, uint32_t value, uint32_t flat_slot);
	void               RecordLoads(std::span<const uint64_t> loads);
	void SetStage(uint32_t stage, const ShaderRecompiler::IR::ResourcePlan* plan = nullptr) {
		m_stage = stage;
		m_plan  = plan;
	}
	void Fail(AheadRefusal why = AheadRefusal::Read) {
		if (!m_failed) m_refusal = why;
		m_failed = true;
	}
	[[nodiscard]] bool         Failed() const { return m_failed; }
	[[nodiscard]] AheadRefusal Refusal() const { return m_refusal; }
	[[nodiscard]] StaleRead    Stale() const { return m_stale; }
	[[nodiscard]] bool MayHaveReadGpuWrites() const { return m_gpu_written; }
	[[nodiscard]] bool ReadAroundGpuWrites() const { return m_around; }
	void               NoteAroundLoads(std::span<uint64_t> addresses);
	[[nodiscard]] bool StillValid() const;
	[[nodiscard]] bool HasDescriptorRefresh() const { return !m_refresh.empty(); }
	void RefreshDescriptorWords(std::span<ShaderRecompiler::IR::ResourceSnapshot>          resources,
	                            std::span<const ShaderRecompiler::IR::ResourcePlan* const> plans,
	                            std::span<std::vector<DeferredHeapRequest>>                heap_requests = {}) const;
#if defined(ANYPS5_KYTY)
	void RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot>                resources,
	                      bool                                                             gpu_copies = false,
	                      std::span<const ShaderRecompiler::IR::CompiledShaderInfo* const> programs   = {}) const;
	void RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources, bool gpu_copies,
	                      const ShaderRecompiler::IR::CompiledShaderInfo* program) const {
		const std::array<const ShaderRecompiler::IR::CompiledShaderInfo*, 1> single {program};
		RefreshFlatLoads(
		    resources, gpu_copies,
		    program != nullptr ? std::span<const ShaderRecompiler::IR::CompiledShaderInfo* const>(single)
		                       : std::span<const ShaderRecompiler::IR::CompiledShaderInfo* const> {});
	}
	void                   NoteDeferredLoads(std::span<uint64_t> addresses);
	[[nodiscard]] uint32_t DeferredWords() const { return m_deferred_words; }
	[[nodiscard]] uint32_t DeferredGpuWords() const { return m_deferred_gpu_words; }
#else
	void RefreshFlatLoads(std::span<ShaderRecompiler::IR::ResourceSnapshot> resources,
	                      bool gpu_copies = false) const;
#endif

	[[nodiscard]] bool     DwordAligned() const;
	[[nodiscard]] size_t   WordCount() const { return m_bytes.size() / 4u; }
	[[nodiscard]] uint32_t WordAt(size_t index) const;
	void                   SetWord(size_t index, uint32_t value);
	[[nodiscard]] bool     SameReads(const GuestReadLog& other) const;
	[[nodiscard]] bool     CollectChanges(std::vector<std::pair<uint32_t, uint32_t>>& changed) const;
	[[nodiscard]] bool     FirstMismatch(uint32_t& index, uint64_t& address, uint32_t& size, uint32_t& old_value,
	                                     uint32_t& new_value) const;
	struct Checkpoint {
		size_t                                    entries     = 0;
		size_t                                    bytes       = 0;
		size_t                                    flat_loads  = 0;
		size_t                                    words       = 0;
		size_t                                    refresh     = 0;
		uint32_t                                  stage       = 0;
		const ShaderRecompiler::IR::ResourcePlan* plan        = nullptr;
		bool                                      failed      = false;
		AheadRefusal                              refusal     = AheadRefusal::None;
		StaleRead                                 stale       = StaleRead::None;
		bool                                      gpu_written = false;
		bool                                      around      = false;
#if defined(ANYPS5_KYTY)
		uint32_t                                  deferred_words     = 0;
		uint32_t                                  deferred_gpu_words = 0;
#endif
	};
	[[nodiscard]] Checkpoint SaveCheckpoint() const {
		return {
		    .entries     = m_entries.size(),
		    .bytes       = m_bytes.size(),
		    .flat_loads  = m_flat_loads.size(),
		    .words       = m_words.size(),
		    .refresh     = m_refresh.size(),
		    .stage       = m_stage,
		    .plan        = m_plan,
		    .failed      = m_failed,
		    .refusal     = m_refusal,
		    .stale       = m_stale,
		    .gpu_written = m_gpu_written,
		    .around      = m_around,
#if defined(ANYPS5_KYTY)
		    .deferred_words     = m_deferred_words,
		    .deferred_gpu_words = m_deferred_gpu_words,
#endif
		};
	}
	void RestoreCheckpoint(const Checkpoint& checkpoint) {
		m_entries.resize(checkpoint.entries);
		m_bytes.resize(checkpoint.bytes);
		m_flat_loads.resize(checkpoint.flat_loads);
		m_words.resize(checkpoint.words);
		m_refresh.resize(checkpoint.refresh);
		m_stage       = checkpoint.stage;
		m_plan        = checkpoint.plan;
		m_failed      = checkpoint.failed;
		m_refusal     = checkpoint.refusal;
		m_stale       = checkpoint.stale;
		m_gpu_written = checkpoint.gpu_written;
		m_around      = checkpoint.around;
#if defined(ANYPS5_KYTY)
		m_deferred_words     = checkpoint.deferred_words;
		m_deferred_gpu_words = checkpoint.deferred_gpu_words;
#endif
	}

private:
	static constexpr uint64_t StrictCheckBytes = 64;
	struct Entry {
		uint64_t address = 0;
		uint32_t size    = 0;
		uint32_t offset  = 0;
		bool     strict  = false;
		bool     zero_test = false;
		bool     around    = false;
		uint64_t watched = 0;
		uint32_t words_begin = 0;
		uint32_t words_end   = 0;
	};
	struct Word {
		uint32_t offset = 0;
		uint32_t stage  = 0;
		uint32_t source = 0;
		uint32_t word   = 0;
		uint32_t mask   = 0;
	};
	void ReadNow(const Entry& entry, uint8_t* bytes) const;
	[[nodiscard]] bool OnlyRefreshableBitsChanged(const Entry& entry) const;
	struct FlatLoad {
		uint64_t address = 0;
		uint32_t stage   = 0;
		uint32_t slot    = 0;
		uint32_t count   = 1;
		bool     unread  = false;
#if defined(ANYPS5_KYTY)
		bool deferred = false;
#endif
	};
	void                  Append(uint64_t address, const void* data, uint32_t size, bool strict,
	                             bool zero_test = false);
	void                  AddFlatLoad(uint64_t address, uint32_t flat_slot);
	[[nodiscard]] bool ZeroTestHolds(const Entry& entry) const;
	std::vector<Entry>    m_entries;
	std::vector<uint8_t>  m_bytes;
	std::vector<FlatLoad> m_flat_loads;
	std::vector<Word>     m_words;
	mutable std::vector<uint32_t> m_refresh;
	static constexpr size_t CheckedPageSlots = 32;
	[[nodiscard]] static size_t CheckedPageSlot(uint64_t page_index) noexcept {
		return static_cast<size_t>((page_index * 0x9e3779b97f4a7c15ull) >> 59u) & (CheckedPageSlots - 1u);
	}
	struct CheckedPage {
		uint64_t       page    = UINT64_MAX;
		const uint8_t* backing = nullptr;
		uint32_t       gen     = 0;
		bool           owned   = false;
	};
	uint32_t NextCheckedGen() const noexcept {
		if (++m_checked_gen == 0) {
			m_checked.fill({});
			m_checked_gen = 1;
		}
		return m_checked_gen;
	}
	mutable std::array<CheckedPage, CheckedPageSlots> m_checked {};
	mutable uint32_t                                  m_checked_gen = 0;
	uint32_t              m_stage       = 0;
	const ShaderRecompiler::IR::ResourcePlan* m_plan = nullptr;
	bool                  m_failed      = false;
	AheadRefusal          m_refusal     = AheadRefusal::None;
	mutable StaleRead     m_stale       = StaleRead::None;
	bool                  m_gpu_written = false;
	bool                  m_around      = false;
#if defined(ANYPS5_KYTY)
	uint32_t         m_deferred_words     = 0;
	mutable uint32_t m_deferred_gpu_words = 0;
#endif
};

struct DeferredHeapRequest {
	enum class Kind : uint8_t { Null, Table, List };
	Kind                                               kind = Kind::Null;
	ShaderRecompiler::IR::ImageResource                root;
	std::vector<uint32_t>                              fixed_kinds;
	std::vector<ShaderRecompiler::IR::DescriptorValue> values;
	ShaderRecompiler::IR::ImageHeapRequest             table;
	const void*                                        owner    = nullptr;
	uint32_t                                           resource = 0;
	uint32_t                                           offset   = UINT32_MAX;
};

struct ProgramResolution {
	static constexpr uint32_t MaxStages = 4;

	std::array<ShaderRecompiler::IR::ResourceSnapshot, MaxStages>       resources;
	std::array<ShaderRecompiler::IR::ResourceSpecialization, MaxStages> specializations;
	std::array<const ShaderRecompiler::IR::ResourcePlan*, MaxStages>    plans {};
	std::array<std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan>, MaxStages> held_plans {};
#if defined(ANYPS5_KYTY)
	std::array<const ShaderRecompiler::IR::CompiledShaderInfo*, MaxStages> stage_infos {};
#endif
	GuestReadLog                                                        reads;
	std::array<std::vector<DeferredHeapRequest>, MaxStages>             heap_requests;
	uint32_t                                                            stages = 0;
	bool                                                                refreshed_words = false;
	bool                                                                translate_only  = false;

	void Reset() {
		reads.Clear();
		for (auto& requests: heap_requests) requests.clear();
		for (auto& plan: held_plans) plan.reset();
		plans.fill(nullptr);
#if defined(ANYPS5_KYTY)
		stage_infos.fill(nullptr);
#endif
		stages          = 0;
		refreshed_words = false;
	}
	[[nodiscard]] bool AcquireDeferredHeap(ShaderRecompiler::IR::ImageHeapSource& heap);
#if defined(ANYPS5_KYTY)
	[[nodiscard]] bool Revalidate(bool gpu_flat_loads = false,
	                              const ShaderRecompiler::IR::CompiledShaderInfo* program = nullptr) {
		if (!reads.StillValid()) {
			return false;
		}
		refreshed_words = reads.HasDescriptorRefresh();
		reads.RefreshDescriptorWords(std::span(resources).first(stages), std::span(plans).first(stages),
		                             std::span(heap_requests).first(stages));
		if (program != nullptr) {
			reads.RefreshFlatLoads(std::span(resources).first(stages), gpu_flat_loads, program);
		} else {
			reads.RefreshFlatLoads(std::span(resources).first(stages), gpu_flat_loads,
			                       std::span<const ShaderRecompiler::IR::CompiledShaderInfo* const>(stage_infos).first(stages));
		}
		return true;
	}
#else
	[[nodiscard]] bool Revalidate(bool gpu_flat_loads = false) {
		if (!reads.StillValid()) {
			return false;
		}
		refreshed_words = reads.HasDescriptorRefresh();
		reads.RefreshDescriptorWords(std::span(resources).first(stages), std::span(plans).first(stages),
		                             std::span(heap_requests).first(stages));
		reads.RefreshFlatLoads(std::span(resources).first(stages), gpu_flat_loads);
		return true;
	}
#endif
};

class DeferredImageHeap final: public ShaderRecompiler::IR::ImageHeapSource {
public:
	static constexpr uint32_t Slots = UINT32_MAX;

	explicit DeferredImageHeap(std::vector<DeferredHeapRequest>& requests, bool allow_tables = true)
	    : m_requests(requests), m_allow_tables(allow_tables) {}

	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request, ShaderRecompiler::IR::ImageHeapView& view) override;
	bool AcquireList(const ShaderRecompiler::IR::ImageHeapList& list, ShaderRecompiler::IR::ImageHeapView& view) override;
	bool NullSlots(ShaderRecompiler::IR::ImageHeapView& view) override;
	[[nodiscard]] bool Refused() const noexcept { return m_refused; }

private:
	DeferredHeapRequest& Add(DeferredHeapRequest::Kind kind, ShaderRecompiler::IR::ImageHeapView& view);

	std::vector<DeferredHeapRequest>& m_requests;
	bool                              m_allow_tables = true;
	bool                              m_refused      = false;
};

[[nodiscard]] bool PlaceDeferredHeap(const ShaderModule& module, const ShaderRecompiler::IR::ResourceSnapshot& resources,
                                     std::vector<DeferredHeapRequest>& requests);

class CommandScheduler;
struct GpuGuestWrite;
struct GraphicContext;
#if defined(ANYPS5_KYTY)
class RenderContext;
#endif
struct ShaderParams;
struct ManifestModule;
struct PipelineManifest;
class CommandBuffer;

namespace HW {
class Context;
class UserConfig;
class Shader;
}

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
}

namespace ShaderRecompiler::IR {
class ImageHeapSource;
}

namespace ShaderRecompiler::Spirv {
struct Profile;
}

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
#if defined(ANYPS5_KYTY)
	uint32_t                   merged_hull                                        = 0;
#endif
	uint32_t                   mesh_layer_base                                    = 0;
	uint32_t                   mesh_layer_count                                   = 0;
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

struct alignas(4) GraphicsPipelineKey {
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;
};

#pragma pack(pop)

static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

struct ManifestFloatMode {
	uint8_t float_mode = 0;
	bool    ieee       = false;
	bool    dx10_clamp = false;
	bool    recorded   = false;

	bool operator==(const ManifestFloatMode& other) const = default;
};

using ManifestFloatModes = std::array<ManifestFloatMode, 4>;

#if defined(ANYPS5_KYTY)
namespace HW {
struct ModeControl;
}

[[nodiscard]] vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back);

class PipelineLibraries;

struct OptimizedGraphicsPipeline {
	GraphicsPipelineKey key {};
	bool                native           = false;
	bool                cache_restorable = false;
	vk::Pipeline        pipeline         = nullptr;
};

[[nodiscard]] PipelineStaticParameters LibraryStaticParameters(const HW::Context&    context,
                                                               const HW::UserConfig& user_config,
                                                               bool                  tessellation,
                                                               const ShaderTessellationInputInfo& tess,
                                                               bool ps_active, bool ps_sample_shading);
#endif

[[nodiscard]] std::shared_ptr<const ShaderModule> MakePlainModule(const ShaderModule&   module,
                                                                  std::span<const uint32_t> spirv,
                                                                  vk::Device device, bool split);

[[nodiscard]] bool SmallColorTargetDraw(const HW::Context& context);
[[nodiscard]] bool RecordsNoMipStats(const ShaderStageRuntime& stage);
[[nodiscard]] std::optional<uint32_t> MeshLdsWgpPadDwords(size_t usage, size_t workgroup_limit, size_t max_pad_bytes);
[[nodiscard]] std::optional<uint32_t> QueryMeshLdsWgpPadDwords(const GraphicContext& graphics, vk::Pipeline pipeline,
                                                            const ShaderModule& module, uint32_t existing_pad_dwords = 0,
                                                            bool allow_missing_statistics = false);

struct MeshLayerWindow {
	uint32_t base  = 0;
	uint32_t count = 0;
};

struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

struct DrawRenderState {
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	bool                                 ps_plain                 = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	~ShaderStoreWriter();
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	explicit operator bool() const { return m_open.load(std::memory_order_acquire); }
	void SeedSeenPrograms(std::vector<ShaderProgramKey>&& keys);
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	void Finish();

private:
	friend struct PipelineCacheTestAccess;
	struct IndexState;

	std::atomic<bool>                        m_open {false};
	bool                                     m_finished = false;
	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	std::jthread                             m_thread;
	std::unique_ptr<IndexState>              m_index;
};

class PrecompileMean {
public:
	void Add(double seconds) {
		m_samples++;
		m_mean = m_samples <= Window ? m_mean + (seconds - m_mean) / m_samples
		                             : m_mean + (seconds - m_mean) / Window;
	}
	[[nodiscard]] double Get() const { return m_samples >= MinSamples ? m_mean : 0.0; }

private:
	static constexpr uint32_t MinSamples = 8;
	static constexpr uint32_t Window     = 32;
	double                    m_mean     = 0.0;
	uint32_t                  m_samples  = 0;
};

class LinkedComputeStore;
class StoreFile;
class SpirvSpill;
struct ManifestModule;

struct ComputeServeMiss {
	uint64_t                           shader = 0;
	ShaderRecompiler::IR::ServeRefusal align;
	ShaderRecompiler::IR::ServeRefusal rebind;
};
[[nodiscard]] ComputeServeMiss LastComputeServeMiss();
[[nodiscard]] std::string      DescribeComputeServeMiss(const ComputeServeMiss& miss);

struct SampledDescriptorLimits {
	vk::PhysicalDeviceLimits plain;
	uint64_t                 heap_images          = 0;
	uint64_t                 heap_set_images      = 0;
	uint64_t                 heap_stage_images    = 0;
	uint64_t                 heap_stage_resources = 0;
	uint64_t                 runtime_table_images = 0;
};
struct SampledDescriptorDemand {
	uint64_t samplers             = 0;
	uint64_t sampled_images       = 0;
	uint64_t stage_samplers       = 0;
	uint64_t stage_sampled_images = 0;
	uint64_t stage_resources      = 0;
	bool     heap                 = false;
	bool     runtime_tables       = false;
	uint64_t shader_hash          = 0;
};
struct SampledDescriptorOverrun {
	bool        samplers    = false;
	const char* limit       = "";
	uint64_t    shader_hash = 0;
	uint64_t    total       = 0;
	uint64_t    allowed     = 0;
};
[[nodiscard]] SampledDescriptorLimits ReadSampledDescriptorLimits(const GraphicContext& graphics);
[[nodiscard]] SampledDescriptorDemand SampledDescriptorDemandOf(std::span<const ShaderModule* const> stages);
[[nodiscard]] std::optional<SampledDescriptorOverrun> SampledDescriptorsOverrun(const SampledDescriptorDemand& demand,
                                                                              const SampledDescriptorLimits& limits);
[[nodiscard]] std::optional<SampledDescriptorOverrun>
SampledDescriptorsOverrun(std::span<const ShaderModule* const> stages, const SampledDescriptorLimits& limits);

enum class PipelineRetention : uint8_t {
	Keep,
	ReleaseSaved,
};

class PipelineCache {
public:
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {}, bool compile_compute_pipelines = true,
	              size_t large_manifest_workers = 4, size_t manifest_workers = 0,
	              PipelineRetention retention = PipelineRetention::Keep);
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	void Save();
	void FlushDriverCache();
	static bool HasStartupPipelineData();
	bool WaitForStartupManifest(std::chrono::milliseconds timeout, uint32_t& done, uint32_t& total,
	                            bool& memory_paused, std::string* strict_failure = nullptr);
	void FlushManifestRecording();
	[[nodiscard]] bool StopCompileWorkersUntil(std::chrono::steady_clock::time_point deadline);
	void StopCompileWorkers();
	void StopManifestAdmission();
	void CancelCompileWaits();
	void CancelCompileWaitsForShutdown();
	void CancelCompileWaitsOn(std::stop_token stop);
	[[nodiscard]] bool WaitForManifestCompletion(std::chrono::milliseconds timeout) const;

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		vk::DescriptorSetLayout fragment_set_layout   = nullptr;
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    split_sets            = false;
		bool                    uses_image_heap       = false;
		bool                    uses_runtime_tables   = false;
		bool                    uses_ray_query        = false;
		bool                    stored                = false;
		bool                    cache_restorable      = false;
		bool                    use_noted             = false;
		uint32_t                last_use              = 0;
		uint32_t                created_at            = 0;
		bool                    native_bindings       = false;
		bool                    linked_dispatch_noted = false;
		ManifestFloatModes      float_modes {};
		uint64_t                float_modes_generation = 0;
	};

	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state, bool prefer_generic = true);
	bool GetGraphicsProgramsAhead(const HW::Context& context, const HW::UserConfig& user_config,
	                              const HW::Shader& shaders, DrawRenderState& state,
	                              ProgramResolution& ahead);
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info,
	                                      bool                         guest_traversal = false);
	const ShaderModule* GetGuestComputeProgramQueued(const HW::ComputeShaderInfo& regs,
	                                                 ShaderComputeInputInfo& input_info, bool& queued);
	const ShaderModule* GetLanePairsComputeProgramQueued(const HW::ComputeShaderInfo& regs,
	                                                     ShaderComputeInputInfo& input_info, bool& queued);
	static void NoteAheadGuestWrite(uint64_t sequence, const GpuGuestWrite& write);
	static void RetireAheadGuestWrites(uint64_t executed);
	[[nodiscard]] static uint64_t AheadWritesSequence();
	static void SyncAheadWrites(uint64_t sequence);
	static void BeginAheadThread(uint32_t slot);
#if defined(ANYPS5_KYTY)
	struct SubmitAheadCounts {
		uint64_t requested_graphics = 0, requested_compute = 0, finished = 0, used_ready = 0, used_compiling = 0,
		         known = 0, refused = 0, dropped = 0;
	};
	[[nodiscard]] SubmitAheadCounts GetSubmitAheadCounts() const;
#endif
#if defined(ANYPS5_KYTY)
	[[nodiscard]] static bool NarrowProgramLock();
	static void BeginExecuteThread(CommandScheduler& scheduler);
	[[nodiscard]] static bool HasExecuteGuestWrite(uint64_t address, uint64_t size);
	[[nodiscard]] static bool ReadExecuteGuestWord(uint64_t address, uint32_t& value);
#endif
	const ShaderModule* GetComputeProgramAhead(const HW::ComputeShaderInfo& regs,
	                                           ShaderComputeInputInfo&      input_info,
	                                           ProgramResolution&           ahead);

	Pipeline* GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets, bool allow_async = false,
	                              bool native_bindings = false, bool ready_only = false,
	                              MeshLayerWindow layer_window = {});
#if defined(ANYPS5_KYTY)
	[[nodiscard]] bool PreparesGraphicsLibraries() const;
	void SetRenderContext(RenderContext* context) { m_render.store(context, std::memory_order_release); }
	[[nodiscard]] static uint32_t UseClock();
	void LogPipelineUse();
	void TrimIdlePipelinesUnderPressure(uint64_t frame_number);
	enum class AsyncDraw : uint8_t {
		Off,
		WritesMemory,
		LinearTarget,
		Occlusion,
		SmallTarget,
		Eligible,
	};
	void PrepareGraphicsLibraries(const HW::Context& context, const HW::UserConfig& user_config,
	                              const DrawRenderState& state);
#endif
	Pipeline* GetComputePipeline(const ShaderComputeInputInfo& input_info);
	bool GetGenericCheckStage(const ShaderStageRuntime& exact, ShaderStageRuntime& generic,
	                          ShaderRecompiler::IR::ResourceSnapshot& aligned);
	Pipeline* TryGetComputePipeline(const ShaderComputeInputInfo& input_info);
	[[nodiscard]] const std::shared_ptr<const std::atomic<bool>>& PipelineWaiting() const {
		return m_pipeline_waiting;
	}

	enum class ChainRefusal : uint8_t {
		Stopping,
		NotChainable,
		NotReadableAhead,
		FailedVariant,
		CompileRefused,
		NotCompiled,
		Attempts,
		DescriptorBudget,
		Count
	};
	enum class TableStatus : uint8_t {
		Ready,
		Pending,
		Refused,
	};
	struct TableProgram {
		const ShaderModule* module = nullptr;
		TableStatus         status = TableStatus::Refused;
		const std::string*  refusal = nullptr;
		std::shared_ptr<const std::atomic<bool>> waiting;
	};
	std::pair<const ShaderRecompiler::IR::ResourcePlan*, const ShaderRecompiler::IR::ResourceSpecialization*>
	ProgramPlanOf(const ShaderModule& module) const;
	bool SpecializeDirectResources(const ShaderRecompiler::IR::ResourcePlan&     plan,
	                               ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
	                               ShaderRecompiler::IR::ResourceSpecialization& specialization);
	TableProgram GetVertexProgramTable(const ShaderParams& params, const ShaderVertexInputInfo& input_info,
	                                   const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                                   uint32_t& push_data_cursor);
	TableProgram GetPixelProgramTable(const ShaderParams& params, const ShaderPixelInputInfo& input_info,
	                                  const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                                  uint32_t& push_data_cursor);

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

private:
	friend struct PipelineCacheTestAccess;
	friend class PipelineLibraries;

	template <class Key, class Value, class Hash = std::hash<Key>>
	using CacheMap = std::unordered_map<Key, Value, Hash, std::equal_to<Key>,
	                                    MemoryTelemetry::PipelineAllocator<std::pair<const Key, Value>>>;

	struct Program {
		struct ExpandReadSnapshot {
			uint64_t              address = 0;
			std::vector<uint32_t> words;
		};
		struct ExpandCache {
			uint64_t                        base = 0;
			std::vector<uint32_t>           user_data;
			std::vector<ExpandReadSnapshot> reads;
		};
		struct CallSiteCheck {
			std::array<ShaderRecompiler::IR::Value, 2> target;
			std::vector<uint32_t>                      expected;
		};
		struct AheadCallSnapshot {
			bool                                      expand_calls = false;
			uint64_t                                  expand_base  = 0;
			std::vector<uint32_t>                     expand_user_data;
			std::vector<ExpandReadSnapshot>           expand_reads;
			const ShaderRecompiler::IR::ResourcePlan* call_targets = nullptr;
			std::vector<CallSiteCheck>                call_sites;
			std::vector<uint32_t>                     call_words;
			std::vector<uint32_t>                     function_code;
			std::vector<std::pair<uint64_t, uint64_t>> source_reads;
		};
		const ShaderModule* GenericModule(uint32_t cursor) const;
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		std::unique_ptr<ExpandCache>                   expand_cache;
		std::shared_ptr<const AheadCallSnapshot>       ahead_call_snapshot;
		std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> resource_plan =
		    std::make_shared<const ShaderRecompiler::IR::ResourcePlan>();
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::deque<ShaderModule, MemoryTelemetry::PipelineAllocator<ShaderModule>>                     modules;
		bool                                         skip_dispatch = false;
		bool                                         serve_runtime_samplers = false;
		bool                                         prefer_runtime_samplers = false;
		bool                                         prefer_runtime_buffers  = false;
		Common::SkipLog::Cause                               skip_cause = Common::SkipLog::Cause::Unknown;
		bool                                         submit_ahead = false;
		std::array<size_t, 2>                        last_module {SIZE_MAX, SIZE_MAX};
#if defined(ANYPS5_KYTY)
		struct FailedVariant {
			ShaderRecompiler::IR::ResourceSpecialization specialization;
			uint32_t                                     push_data_cursor = 0;
			std::vector<uint32_t>                        function_code;
		};
		static constexpr size_t    SpeculativeFailureCap = 64;
		std::vector<FailedVariant> failed_variants;
		std::vector<FailedVariant> speculative_failures;
		size_t                     served_module = SIZE_MAX;
		uint64_t                   served_logged = 0;
		std::vector<uint64_t>      unserved_logged;

		[[nodiscard]] bool Failed(const ShaderRecompiler::IR::ResourceSpecialization& candidate,
		                          uint32_t push_data_cursor) const;
		void               NoteFailed(uint32_t push_data_cursor);
		[[nodiscard]] bool SpeculativeFailed(const ShaderRecompiler::IR::ResourceSpecialization& candidate,
		                                     uint32_t push_data_cursor) const;
		void               NoteSpeculativeFailure(const ShaderRecompiler::IR::ResourceSpecialization& specialization,
		                                          uint32_t push_data_cursor);
		enum class Speculation : uint8_t { Compile, Kept, Refused, Uncontained };
		[[nodiscard]] Speculation JudgeSpeculativeCompile(ShaderType stage,
		                                                  const ShaderRecompiler::IR::ResourceSpecialization& candidate,
		                                                  uint32_t push_data_cursor, bool unread);
		ShaderModule*      ShareModule(const ShaderRecompiler::IR::ResourceSpecialization& requested,
		                               const ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
		                               uint32_t push_data_cursor, bool calls, std::span<const uint32_t> code);
		void               PromoteEmptyBuffers(const ShaderRecompiler::IR::ResourceSnapshot& snapshot,
		                                       ShaderRecompiler::IR::ResourceSpecialization& specialization,
		                                       uint32_t push_data_cursor) const;
#endif

		struct LinkedPlan {
			std::vector<uint32_t>                                     function_code;
			std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> plan;
		};
		static constexpr size_t LinkedPlanCap = 32;
		std::vector<uint32_t>   plan_code;
		std::vector<LinkedPlan> linked_plans;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		void UseLinkedPlan(ShaderRecompiler::IR::ResourcePlan plan);
		void KeepLinkedPlan(std::span<const uint32_t>                                 code,
		                    std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan> plan);
		[[nodiscard]] bool RestoreLinkedPlan();
		void PublishAheadCallSnapshot();
		static void RefreshExpandedShaderSource(ShaderRecompiler::ShaderSource& source,
		                                        std::unique_ptr<ExpandCache>& cache,
		                                        const ShaderRecompiler::IR::SrtRuntime& runtime);
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         uint32_t push_data_cursor, bool& failed);
#if defined(ANYPS5_KYTY)
		template <bool HasCalls>
		ShaderModule* MatchModule(uint32_t push_data_cursor);
#endif
	};

	using ProgramKey = ShaderProgramKey;

	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

#if defined(ANYPS5_KYTY)
	std::unique_ptr<LinkedComputeStore>    m_linked_store;
#endif
	GraphicContext&                        m_graphics;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	SampledDescriptorLimits                m_descriptor_limits;
	const bool m_compile_compute_pipelines;
	const size_t m_large_manifest_workers;
	const size_t m_manifest_workers;
	const PipelineRetention m_retention;
	std::shared_ptr<SpirvSpill> m_spill;
	friend struct PipelineCacheTestAccess;
	[[nodiscard]] size_t ManifestWorkerCount() const;
	CacheMap<ProgramKey, Program, ProgramKeyHash> m_program_cache KYTY_GUARDED_BY(m_program_lock);
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key KYTY_GUARDED_BY(m_program_lock);
	bool                                   m_guest_traversal KYTY_GUARDED_BY(m_program_lock) = false;
	bool                                   m_lane_pairs KYTY_GUARDED_BY(m_program_lock)      = false;
	bool                                   m_runtime_buffers KYTY_GUARDED_BY(m_program_lock) = false;
	std::unordered_set<uint64_t>           m_runtime_buffer_logged KYTY_GUARDED_BY(m_program_lock);
	bool                                   m_runtime_samplers KYTY_GUARDED_BY(m_program_lock) = false;
	std::unordered_set<uint64_t>           m_runtime_sampler_logged KYTY_GUARDED_BY(m_program_lock);
	std::unordered_set<uint64_t>           m_generic_unbound_logged KYTY_GUARDED_BY(m_program_lock);
	bool                                   m_queue_only KYTY_GUARDED_BY(m_program_lock)      = false;
	bool                                   m_queued KYTY_GUARDED_BY(m_program_lock)          = false;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::mutex                    m_driver_cache_mutex;
	std::mutex                    m_driver_cache_write_mutex;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	std::chrono::steady_clock::time_point m_driver_cache_posted;
	bool                          m_driver_cache_dirty      = false;
	size_t                        m_driver_cache_pending    = 0;
	size_t                        m_driver_cache_saved_size = 0;
	uint64_t                      m_driver_cache_saved_hash = 0;
	CacheMap<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	CacheMap<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_native_graphics_pipelines;
	struct ForegroundPipeline {
		Pipeline    pipeline;
		const char* route                = nullptr;
		bool        driver_cache_written = true;
		bool        cache_restorable     = false;
	};
	ForegroundCompile<ForegroundPipeline> m_foreground_compile;
	std::chrono::steady_clock::time_point m_use_logged {};
#if defined(ANYPS5_KYTY)
	std::chrono::steady_clock::time_point m_last_pipeline_trim {};
	std::chrono::steady_clock::time_point m_last_pipeline_evict {};
	uint64_t                              m_last_pipeline_trim_frame = 0;
	uint64_t                              m_avg_frame_ms             = 0;
#endif
	std::optional<std::stop_callback<std::function<void()>>> m_cancel_on_stop;
	bool m_compile_workers_stopped = false;
	bool CompileGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                             const std::array<const ShaderModule*, 4>& stages);
	CacheMap<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts KYTY_GUARDED_BY(m_program_lock);
	GraphicsPipelineKey m_last_graphics_key {};
	Pipeline*           m_last_graphics_pipeline = nullptr;
	ProgramSpinLock m_program_lock;

	struct CompileJob;
	static constexpr uint32_t CompileWorkers = 6;
	std::unordered_map<ProgramKey, std::optional<std::stop_source>, ProgramKeyHash> m_in_flight KYTY_GUARDED_BY(m_program_lock);
#if defined(ANYPS5_KYTY)
	std::unordered_set<ProgramKey, ProgramKeyHash> m_speculative_failed_programs KYTY_GUARDED_BY(m_program_lock);
	std::atomic<uint64_t> m_speculative_failed {0}, m_speculative_refused {0}, m_speculative_skipped {0};
	std::array<uint64_t, 3> m_speculative_logged {};
	std::unordered_set<ProgramKey, ProgramKeyHash> m_submit_ahead_pending KYTY_GUARDED_BY(m_program_lock);
	struct SubmitAheadStats {
		std::atomic<uint64_t> requested_graphics {0}, requested_compute {0}, known {0}, refused {0};
		std::atomic<uint64_t> finished {0}, used_ready {0}, used_compiling {0}, dropped {0};
	};
	SubmitAheadStats        m_submit_ahead;
	std::array<uint64_t, 8> m_submit_ahead_logged {};
	void NoteSubmitAheadRequest(const ProgramKey& key) KYTY_REQUIRES(m_program_lock);
	void NoteSubmitAheadLookup(const ProgramKey& key, Program* program) KYTY_REQUIRES(m_program_lock);
	void NoteSubmitAheadDone(const ProgramKey& key, Program* program) KYTY_REQUIRES(m_program_lock);
	[[nodiscard]] bool TakesSpeculativeCompile(Program& program, const ProgramKey& key,
	                                           const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                                           uint32_t push_data_cursor, bool unread) KYTY_REQUIRES(m_program_lock);
#endif
	std::mutex                                               m_job_mutex;
	std::condition_variable                                  m_job_available;
	std::condition_variable                                  m_workers_done;
	std::deque<std::unique_ptr<CompileJob>>                  m_jobs;
	bool                                                     m_stopping = false;
	size_t                                                   m_workers_active = 0;
	std::vector<std::jthread>                                m_workers;

	ShaderStoreWriter m_store;
	std::jthread      m_driver_cache_timer;

	bool ResolveGraphicsPrograms(const HW::Context& context, const HW::UserConfig& user_config,
	                             const HW::Shader& shaders, DrawRenderState& state,
	                             ProgramResolution* ahead, bool prefer_generic = true);
	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               uint32_t& push_data_cursor, bool prefer_generic = true) KYTY_REQUIRES(m_program_lock);
	template <typename InputInfo>
	const ShaderModule* GetRuntimeBufferProgram(const ShaderParams& params, InputInfo& input_info,
	                                            uint32_t& push_data_cursor, bool prefer_generic = true) KYTY_REQUIRES(m_program_lock);
	template <typename InputInfo>
	const ShaderModule* GetRuntimeSamplerProgram(const ShaderParams& params, InputInfo& input_info,
	                                             uint32_t& push_data_cursor, bool prefer_generic = true) KYTY_REQUIRES(m_program_lock);
	template <typename InputInfo>
	const ShaderModule* GetAhead(const ShaderParams& params, InputInfo& input_info,
	                             uint32_t& push_data_cursor, ProgramResolution& ahead)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS;
#if defined(ANYPS5_KYTY)
	const ShaderModule* RestoreLinkedModule(const ProgramKey& key, Program& program,
	                                        const ShaderRecompiler::CompileOptions& options,
	                                        std::span<const uint32_t> code, uint32_t cursor);
#endif
	const ShaderModule* CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions  options,
	                            ShaderRecompiler::TranslateResult translated,
	                            uint32_t push_data_cursor, std::span<const uint32_t> code);
	std::optional<ShaderModule> BuildModule(const ProgramKey& key, const ShaderRecompiler::CompileOptions& options,
	                         ShaderRecompiler::TranslateResult                   translated,
	                         const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                         std::span<const uint32_t> function_code, uint32_t push_data_cursor,
	                         std::vector<uint32_t>& spirv, std::vector<uint32_t>& plain_spirv,
	                         std::string* table_refusal = nullptr) const;
	void AddedModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv,
	                 const ShaderRecompiler::CompileOptions& options,
	                 std::span<const uint32_t> code, uint32_t push_data_cursor);
	void CountAddedModule(const ProgramKey& key, const Program& program, const ShaderModule& module);
	void PersistAddedModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                        const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv,
	                        const ShaderRecompiler::CompileOptions& options,
	                        std::span<const uint32_t> code, uint32_t push_data_cursor);
	void DestroyModule(const ShaderModule& module) const;
#if defined(ANYPS5_KYTY)
	void LockPrograms(std::source_location where = std::source_location::current()) KYTY_ACQUIRE(m_program_lock);
	[[nodiscard]] static bool SetExecuteUnlockedForTest(bool enabled) noexcept;
#else
	void LockPrograms() KYTY_ACQUIRE(m_program_lock);
#endif
	void UnlockPrograms() KYTY_RELEASE(m_program_lock);
	void AssumeProgramsConfined() noexcept KYTY_ASSERT_CAPABILITY(m_program_lock) {}
	const ShaderModule* GetComputeProgramQueued(const HW::ComputeShaderInfo& regs, ShaderComputeInputInfo& input_info,
	                                            bool& queued, const char* source, bool guest_traversal,
	                                            bool lane_pairs);
	template <typename InputInfo>
	void QueueCompile(const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
	                  uint32_t                                            push_data_cursor,
	                  const ShaderRecompiler::IR::ResourceSpecialization* specialization,
	                  bool                                                guest_traversal = false,
	                  bool                                                speculative     = false,
	                  bool                                                lane_pairs      = false)
	    KYTY_REQUIRES(m_program_lock);
	bool WaitForCompile(const ProgramKey& key) KYTY_REQUIRES(m_program_lock);
	template <typename InputInfo>
	void RunCompileJob(CompileJob& job, InputInfo& input_info);
	void CompileWorker(const std::stop_token& stop);
	void RequestStopWorkers();
	[[nodiscard]] bool WaitWorkersUntil(std::chrono::steady_clock::time_point deadline);
	void StopWorkers();
#if defined(ANYPS5_KYTY)
	bool ComputePipelineReady(const ShaderModule& module, bool ahead = false);
	static bool CanCoverEmptyComputePipeline(const ShaderModule& empty, const ShaderModule& populated);
	void NoteInstalledComputeReady(uint64_t module_id, const Pipeline& pipeline);
	std::vector<ShaderRecompiler::IR::ComputeModuleState> ComputeModuleStates(const Program& program);
	ShaderRecompiler::IR::ComputeModuleProbe ComputeModuleProbeOf(const Program& program, bool ahead);
	size_t FindReadyComputeVariant(const Program& program, ShaderRecompiler::IR::ResourceSnapshot& resources,
	                               const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                               uint32_t push_data_cursor, const ShaderModule* exact, bool ahead,
	                               bool rematerialize = false, const ShaderRecompiler::IR::SrtRuntime* runtime = nullptr);
	ShaderModule* ServeComputeVariant(Program& program, const ShaderRecompiler::IR::SrtRuntime& runtime,
	                                  uint32_t push_data_cursor, const ShaderModule* exact);
	void          WidenComputeVariant(Program& program, uint64_t hash, uint32_t push_data_cursor,
	                                  std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization,
	                                                          ShaderRecompiler::IR::ResourceSnapshot>>& natural)
	    KYTY_REQUIRES(m_program_lock);
	void          FallbackComputeVariant(Program& program, uint64_t hash,
	                                     const ShaderRecompiler::IR::SrtRuntime& runtime, uint32_t push_data_cursor,
	                                     std::optional<std::pair<ShaderRecompiler::IR::ResourceSpecialization,
	                                                             ShaderRecompiler::IR::ResourceSnapshot>>& natural)
	    KYTY_REQUIRES(m_program_lock);
#endif

	struct TableVariant {
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		uint32_t                                     push_data_cursor = 0;
		bool                                         done             = false;
		std::shared_ptr<std::atomic<bool>>           waiting = std::make_shared<std::atomic<bool>>(false);
		std::optional<ShaderModule>                  module;
		std::string                                  refusal;
	};
	std::unordered_map<ProgramKey, std::deque<TableVariant>, ProgramKeyHash> m_table_programs KYTY_GUARDED_BY(m_program_lock);
	template <typename InputInfo>
	TableProgram GetTableProgram(const ShaderParams& params, const InputInfo& input_info,
	                             const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                             uint32_t push_data_cursor);
	template <typename InputInfo>
	void RunTableJob(CompileJob& job, InputInfo& input_info);

	struct AsyncPipelineJob {
		bool                               compute  = false;
		bool                               native   = false;
		bool                               released = false;
		GraphicsPipelineKey                key {};
		std::array<const ShaderModule*, 4> stages {};
		const ShaderModule*                module  = nullptr;
		bool                               awaited = false;
		bool                               library = false;
	};
	std::deque<AsyncPipelineJob> m_restore_jobs;
	std::vector<GraphicsPipelineKey> m_stage_raster_keys;
	std::vector<GraphicsPipelineKey> m_stage_fragment_keys;
	std::unordered_set<uint64_t>     m_stage_library_queued;
	void                             ChooseStageLibraryKeys();
	void                             QueueStageLibrary(const ShaderModule& module, bool native);
	void                             QueueGenericSamplerForm(const ManifestModule& form, std::span<const uint32_t> words);
	void                             AddGenericSamplerForm(ManifestModule sister, std::span<const uint32_t> words);
	void                             AddDeferredSamplerForms();
	void                         QueueStoredStageLibraries();
	void CreateManifestStageLibrary(const AsyncPipelineJob& job, const std::stop_token& stop, bool resumed = false);
	void PrepareManifestLibraries(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                              bool from_assets, const std::stop_token& stop, bool resumed);
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_async_pending_graphics;
	std::unordered_set<uint64_t>                                     m_async_pending_compute;
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_async_failed_graphics;
	CacheMap<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_async_ready;
	struct AsyncNativePipeline {
		std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
		Pipeline                           pipeline;
	};
	CacheMap<GraphicsPipelineKey, AsyncNativePipeline, GraphicsPipelineKeyHash> m_async_native;
	std::shared_ptr<const std::atomic<bool>>                                   m_pipeline_waiting;
	CacheMap<uint64_t, Pipeline>                                     m_async_ready_compute;
#if defined(ANYPS5_KYTY)
	std::unordered_set<uint64_t>                                               m_installed_compute_ready;
	struct ReleasedGraphicsEntry {
		GraphicsPipelineKey                key {};
		std::array<const ShaderModule*, 4> stages {};
	};
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash>           m_released_graphics;
	std::unordered_map<uint64_t, std::vector<ReleasedGraphicsEntry>>           m_released_graphics_by_stage;
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash>           m_async_released_graphics;
	std::unordered_set<uint64_t>                                               m_released_compute;
	std::unordered_map<uint64_t, const ShaderModule*>                          m_released_compute_modules;
	size_t                                                                     m_pre_rehydrated = 0;
	std::unordered_set<uint64_t>                                               m_rehydrating_compute;
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash>           m_cached_ready_graphics;
	std::unordered_set<uint64_t>                                               m_cached_ready_compute;
	[[nodiscard]] bool StartupStages(std::span<const ShaderModule* const> stages) const;
	[[nodiscard]] bool TakeReleasedGraphics(const GraphicsPipelineKey& key);
	[[nodiscard]] bool TakeReleasedCompute(uint64_t module_id);
	void               NoteReleasedReuse(bool reused, const char* kind, uint64_t key);
	void               DestroyPreparedPipeline(Pipeline& pipeline) const;
	size_t             ReleaseCachedReadyPipelines();
	void               RehydrateReleasedComputeAhead(std::span<const ShaderModule* const> modules);
	void               RehydrateReleasedGraphicsAhead(uint64_t stage_module_id);
	size_t             QueueReleasedGraphicsRehydrates(uint64_t stage_module_id, size_t limit);
	void               PreRehydrateWarmPipelines(bool has_headroom);
#endif
	std::unordered_set<uint64_t>                                               m_async_asked_compute;
	std::mutex                                                       m_async_mutex;
	std::condition_variable                                          m_async_available;
	std::condition_variable                                          m_async_finished;
	std::condition_variable                                          m_async_done;
	std::deque<AsyncPipelineJob>                                     m_async_jobs;
	std::deque<AsyncPipelineJob>                                     m_async_sibling_jobs;
	void QueueSiblingPipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                          const ShaderModule* pixel);
	bool                                                             m_async_stopping = false;
	size_t                                                           m_async_active = 0;
	std::vector<std::jthread>                                        m_async_threads;
#if defined(ANYPS5_KYTY)
	std::condition_variable                                          m_rehydrate_available;
	std::deque<AsyncPipelineJob>                                     m_rehydrate_jobs;
	std::vector<std::jthread>                                        m_rehydrate_threads;
#endif
	bool                                                             m_async_handoff = false;
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_claimed_graphics;
	std::unordered_set<uint64_t>                                     m_claimed_compute;

	std::mutex              m_precompile_mutex;
	std::condition_variable m_precompile_done;
	bool                    m_precompile_active = false;
	std::jthread            m_precompile;
	void                    StartPrecompile();
	void                    RequestStopPrecompile();
	[[nodiscard]] bool      WaitPrecompileUntil(std::chrono::steady_clock::time_point deadline);
	void                    Precompile(const std::stop_token& stop);

	struct PipelineStall {
		uint32_t                              threads = 0;
		std::chrono::steady_clock::time_point since;
		std::chrono::steady_clock::time_point ended;
#if defined(ANYPS5_KYTY)
		uint64_t                              hash = 0;
		std::chrono::steady_clock::time_point hash_since;
		const char*                           what = nullptr;
		const char*                           why  = nullptr;
#endif
	};
	class GuestClockHold {
	public:
		GuestClockHold();
		~GuestClockHold();
		KYTY_CLASS_NO_COPY(GuestClockHold);
	};
	class StallScope {
	public:
		explicit StallScope(PipelineCache& cache);
#if defined(ANYPS5_KYTY)
		StallScope(PipelineCache& cache, const char* what, uint64_t hash, const char* why = nullptr,
		           bool hold_clock = true);
		StallScope(PipelineCache& cache, const char* what, const ShaderModule& module);
		void Stages(const std::array<const ShaderModule*, 4>& stages);
#endif
		~StallScope();
		KYTY_CLASS_NO_COPY(StallScope);

	private:
		StallScope(PipelineCache& cache, bool hold_clock);
		PipelineCache&                m_cache;
		std::optional<GuestClockHold> m_clock_hold;
		Common::FrameProfile::Scope   m_frame_stage {Common::FrameProfile::Stage::CompileWait};
#if defined(ANYPS5_KYTY)
		std::chrono::steady_clock::time_point m_started;
		const char*                           m_what = nullptr;
		uint64_t                              m_hash = 0;
		const char*                           m_why  = nullptr;
		std::array<uint64_t, 4>               m_variants {};
		std::array<uint64_t, 4>               m_programs {};
		bool                                  m_compute = false;
#endif
	};
	mutable std::mutex m_stall_mutex;
	PipelineStall      m_stall;
	[[nodiscard]] PipelineStall GetPipelineStall() const;
#if defined(ANYPS5_KYTY)
	struct ShaderWait {
		const StallScope* scope;
		uint64_t hash;
		std::chrono::steady_clock::time_point since;
		const char* what;
		const char* why;
	};
	std::vector<ShaderWait> m_shader_waits;
	struct StallStats {
		uint64_t count      = 0;
		uint64_t total_ns   = 0;
		uint64_t max_ns     = 0;
		uint64_t over_100ms = 0;
		uint64_t over_500ms = 0;
		uint64_t pipelines  = 0;
	};
	StallStats            m_stall_stats;
	StallStats            m_stall_logged;
	std::atomic<uint64_t> m_pipelines_created {0};
	void                  LogStallStats(bool force);
	std::unordered_map<uint64_t, std::string> m_wait_causes;
	void NoteWaitCause(const ProgramKey& key, const Program& program, const ShaderModule& module)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS;
	[[nodiscard]] std::string ProgramWaitCause(const ProgramKey& key, const Program& program,
	                                           const ShaderModule& module) const KYTY_NO_THREAD_SAFETY_ANALYSIS;
	[[nodiscard]] std::string StallCause(std::span<const uint64_t> variants, std::span<const uint64_t> programs,
	                                     bool compute, const char* route) const;
	[[nodiscard]] static std::string TakeAddedCause();
	[[nodiscard]] std::string StartupRefusal(uint64_t program, bool generic) const;
	[[nodiscard]] int KnownProgram(uint64_t program) const;

public:
	static void NoteGenericServe(GenericServe state, uint64_t program = 0);
	[[nodiscard]] size_t LivePipelines() const noexcept { return m_graphics_pipelines.size() + m_compute_pipelines.size(); }

private:
#endif

#if defined(ANYPS5_KYTY)
	std::unique_ptr<PipelineLibraries>     m_libraries;
	std::vector<vk::Pipeline>              m_retired_pipelines;
	std::vector<OptimizedGraphicsPipeline> m_optimized_deferred;
	uint64_t                               m_optimized_seen = 0;
	size_t                                 m_optimized_scanned = 0;
	[[nodiscard]] AsyncDraw HeldDraw(const CommandBuffer& command, const DrawRenderState& state,
	                                 const DrawTargets& targets) const;
	[[nodiscard]] bool LiveTargets(const DrawTargets& targets) const;
	std::atomic<RenderContext*> m_render {nullptr};
	enum class GraphicsProbe { Whole, ReadyLibraries, CachedLibraries };
	bool CreateGraphicsPipelineNow(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                               const std::array<const ShaderModule*, 4>& stages,
	                               GraphicsProbe probe = GraphicsProbe::ReadyLibraries);
	bool CreateGraphicsPipelineFast(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                                const std::array<const ShaderModule*, 4>& stages);
	Pipeline* CachedReadyGraphicsPipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                                      const HW::Shader& shaders, uint64_t shader_hash, bool released);
	Pipeline* LinkReadyGraphicsPipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                                    const HW::Shader& shaders, uint64_t shader_hash);
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_unlinkable_graphics;
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_uncached_graphics;
	void ApplyOptimizedPipelines();

	struct ChainJob;
	std::mutex                              m_chain_mutex;
	std::condition_variable                 m_chain_available;
	std::condition_variable                 m_chain_done;
	std::deque<std::unique_ptr<ChainJob>>   m_chain_jobs;
	bool                                    m_chain_stopping = false;
	size_t                                  m_chain_active = 0;
	std::vector<std::jthread>               m_chain_threads;
	std::atomic<uint64_t> m_async_first_waits {0}, m_async_first_wait_ns {0}, m_async_first_ready {0},
	    m_async_probes {0}, m_async_probe_ns {0}, m_async_created_now {0};
	std::atomic<uint64_t> m_chain_queued {0}, m_chain_dropped {0}, m_chain_prepared {0}, m_chain_failed {0},
	    m_chain_compiled {0}, m_chain_ns {0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(ChainRefusal::Count)> m_chain_refused {};
	void NoteFirstWait(std::chrono::steady_clock::time_point started, bool ready);
	void QueueChain(std::unique_ptr<ChainJob>&& job);
	void ChainWorker(uint32_t index);
	void RequestStopChains();
	[[nodiscard]] bool WaitChainsUntil(std::chrono::steady_clock::time_point deadline);
	void StopChains();
	void RunChain(ChainJob& job);
	template <typename InputInfo>
	const ShaderModule* ChainModule(const ShaderParams& params, InputInfo& input_info, uint32_t& push_data_cursor,
	                                ShaderRecompiler::IR::ResourceSnapshot& resources);
#endif
	void QueueAsyncPipeline(const AsyncPipelineJob& job);
	template <typename Matches>
	bool TakeQueuedAsyncPipeline(Matches&& matches, AsyncPipelineJob* taken = nullptr);
	void AsyncPipelineWorker(const std::stop_token& stop);
#if defined(ANYPS5_KYTY)
	void RehydrateWorker(const std::stop_token& stop);
#endif
	void RequestStopAsyncPipelines();
	[[nodiscard]] bool WaitAsyncPipelinesUntil(std::chrono::steady_clock::time_point deadline);
	void StopAsyncPipelines();
	bool WaitGraphicsPipeline(std::unique_lock<std::mutex>& lock, const GraphicsPipelineKey& key,
	                          std::optional<std::chrono::steady_clock::time_point> until);
	void EaseMemoryWhileWaiting(std::unique_lock<std::mutex>& lock);
	void CreateComputePipelineAhead(const ShaderModule& module);
#if defined(ANYPS5_KYTY)
	void RequestComputePipelineAhead(const ShaderModule& module);
#endif
	bool SampledDescriptorBudgetFits(std::span<const ShaderModule* const> stages) const;
	void ClaimPipeline(const GraphicsPipelineKey& key);
	void ClaimComputePipeline(uint64_t module_id);
	bool InitializeDriverCache();
	void CheckpointDriverCache(bool slow_creation = false);
	void NoteCreatedPipeline(std::chrono::steady_clock::time_point started);
	void PostDueDriverCache(bool force = false);
	void WriteDriverCache(bool checkpoint);

	void WarmUp(const std::filesystem::path& path, bool driver_cache_restored);
	void WarmUpNativePipelines() KYTY_REQUIRES(m_program_lock);
	void CollectDeferredWalkers() KYTY_REQUIRES(m_program_lock);
	void WarmSrtWalkers();
	void LogSrtWalkers(std::string_view when) const;
	struct DeferredWalker {
		const ShaderRecompiler::IR::ResourcePlan* plan = nullptr;
		std::vector<uint64_t>                     hashes;
	};
	std::vector<DeferredWalker>                            m_deferred_walkers;
	std::unique_ptr<ShaderRecompiler::IR::SrtWalkerWarmer> m_walker_warmer;
	size_t RestoreStoreRecords(std::span<const uint8_t> bytes, std::span<const uint8_t> header);
	size_t RestoreShaderStore(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t stamp,
	                          bool& used_index, bool& read_failed, std::string& mismatch_reason);
	std::vector<ProgramKey> RestoredProgramKeys();
	std::shared_ptr<const StoreFile> m_store_file;
	struct StoreRecord;
	bool ReadRecord(std::span<const uint8_t> frame, uint64_t offset, StoreRecord& record) const;
	bool AddRecord(StoreRecord& record) KYTY_REQUIRES(m_program_lock);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv);
	void StoreTableModule(const ProgramKey& key, uint32_t cursor, const ShaderModule& module,
	                      const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreNativePipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages);
	bool ResolveTessellationLayout(const HW::ShaderRegisters& sh, const ShaderParams& ls,
	                               const ShaderParams& hs, uint64_t address, bool lookup_only,
	                               ShaderTessellationInputInfo& tess) KYTY_REQUIRES(m_program_lock);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	[[nodiscard]] ModuleMap MapModules() const KYTY_REQUIRES(m_program_lock);
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);

	std::unordered_set<uint64_t> m_baked_stride_programs;
	[[nodiscard]] bool RuntimeStride(ShaderType stage, uint64_t program_hash) const {
		return stage == ShaderType::Vertex || stage == ShaderType::Mesh || stage == ShaderType::Pixel ||
		       (stage == ShaderType::Compute && !m_baked_stride_programs.contains(program_hash));
	}
	void DecideRuntimeStrides(std::span<PipelineManifest*> manifests);

	struct ManifestState;

	class CompilationTicket {
	public:
		CompilationTicket() = default;
		CompilationTicket(ManifestState* state, uint64_t ticket): m_state(state), m_ticket(ticket) {}
		CompilationTicket(const CompilationTicket&) = delete;
		CompilationTicket& operator=(const CompilationTicket&) = delete;
		~CompilationTicket();
		explicit operator bool() const { return m_state != nullptr; }
		void Reset();

	private:
		ManifestState* m_state = nullptr;
		uint64_t m_ticket = 0;
	};

	CompilationTicket AdmitWorker(const std::stop_token& stop, size_t words, bool driver, bool awaited = false);
	CompilationTicket AdmitOptimization(const std::stop_token& stop, size_t words);
	struct ManifestStateDeleter {
		void operator()(ManifestState* state) const;
	};
	std::unique_ptr<ManifestState, ManifestStateDeleter> m_manifest;
	bool                           m_manifest_warm = false;

	void OpenManifest();
	void RequestStopManifest();
	[[nodiscard]] bool WaitManifestUntil(std::chrono::steady_clock::time_point deadline);
	void CloseManifest();
	void RecordModule(const ProgramKey& key, const ShaderRecompiler::CompileOptions& options,
	                  std::span<const uint32_t> code, uint32_t push_data_cursor,
	                  const ShaderModule& module);
	void NoteMissingGraphicsPipeline(const GraphicsPipelineKey& key, const HW::Shader& shaders);
	bool RecordPipeline(const GraphicsPipelineKey& key, const ManifestFloatModes& float_modes);
	void CaptureQueuedPipeline(const GraphicsPipelineKey& key, const HW::Shader& shaders);
	void NoteFloatModes(Pipeline& pipeline, const GraphicsPipelineKey& key, const HW::Shader& shaders);
	void RecordLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	static void OnShaderMapped(void* userdata, uint64_t hash, std::span<const uint32_t> code);
	bool ProvideCode(uint64_t hash, std::span<const uint32_t> code, bool from_guest);
	void PrepareSamplerCandidatePlan(uint32_t index, std::span<const uint32_t> code, const std::stop_token& stop);
	void CodeStoreThread(const std::stop_token& stop);
	bool ScanGameFiles(const std::stop_token&                                          stop,
	                   const std::function<void(uint64_t, std::span<const uint32_t>)>& append);
	void ManifestWorker(const std::stop_token& stop, bool allow_large, bool prefer_translation);
	void StartManifestWorkers();
	bool WantManifestGraphics(const GraphicsPipelineKey& key);
	bool WantManifestCompute(uint64_t module_id);
	std::optional<bool> TakeQueuedManifestCompute(uint64_t module_id);
	void CompleteQueuedManifestCompute(bool counted, bool compiled);
	[[nodiscard]] bool ManifestStartupLoading() const;
	bool LoadStartupComputeNow(const ShaderModule& module);
	void NoteStartupFirstUseLoad();
	std::pair<uint32_t, uint32_t> AddManifestRecords(PipelineManifest& loaded);
	void ReloadSharedManifest();
	void BuildManifestModule(uint32_t index, std::span<const uint32_t> code,
	                         std::span<const uint32_t> back_code, const std::stop_token& stop, bool guest_traversal = false);
	void FinishStartupIfIdle();
	void CreateManifestPipeline(uint32_t index, const std::stop_token& stop);
	void CreateManifestGraphicsPipeline(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
	                                    bool from_assets, bool stored, const std::stop_token& stop, bool resumed = false,
	                                    uint32_t manifest_index = UINT32_MAX);
	void CreateManifestComputePipeline(const ShaderModule& module, bool from_assets, const std::stop_token& stop,
	                                   bool resumed = false);
	static ProgramKey ManifestProgramKey(const ManifestModule& record, bool guest_traversal,
	                                    const ShaderComputeInputInfo* compute_input = nullptr);
	void SetComputeLdsStorage(ShaderComputeInputInfo& input) const;
	void SetHostInput(ManifestModule& module) const;
	const ShaderModule* FindCompiledModule(
	    const ProgramKey& key, const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	    uint32_t push_data_cursor, bool generic_graphics = false,
	    std::span<const uint32_t> function_code = {}) const KYTY_REQUIRES(m_program_lock);
	void ManifestProgress(bool force);
	void SaveManifestRecording();
	void RecordManifestModuleForTest(const std::filesystem::path& path, ManifestModule module);
	struct ManifestBacklog {
		uint32_t modules         = 0;
		uint32_t compute_modules = 0;
		uint32_t pipelines       = 0;
		uint32_t running         = 0;
		bool     scanning        = false;
		uint32_t startup_total   = 0;
		uint32_t startup_done    = 0;
		bool     memory_paused   = false;
		uint64_t modules_done    = 0;
		uint64_t modules_total   = 0;
		uint64_t compute_done    = 0;
		uint64_t compute_total   = 0;
		uint64_t failures        = 0;
		uint64_t pipelines_done  = 0;
		uint64_t pipelines_total = 0;
		uint32_t threads         = 0;
		double   module_seconds   = 0.0;
		double   pipeline_seconds = 0.0;
		uint64_t modules_found     = 0;
		uint64_t modules_built     = 0;
		uint64_t pipelines_created = 0;
		uint32_t startup_promoted  = 0;
		bool     background        = false;
		uint32_t startup_deferred  = 0;
		uint32_t startup_first_use = 0;
		uint32_t deferred_waiting  = 0;
		uint32_t deferred_running  = 0;
	};
	[[nodiscard]] ManifestBacklog GetManifestBacklog(bool detailed = false) const;

	struct UseOrder;
	struct UseOrderDeleter {
		void operator()(UseOrder* order) const;
	};
	std::unique_ptr<UseOrder, UseOrderDeleter> m_use_order;
	void OpenUseOrder(const std::filesystem::path& path);
	void NoteUse(Pipeline& pipeline, std::span<const ShaderModule* const> stages);
	static constexpr uint32_t NoRank     = UINT32_MAX;
	static constexpr uint32_t MappedRank = NoRank - 1;
	[[nodiscard]] uint32_t    UseRank(uint64_t program_hash) const;
};

uint32_t RayTracingModuleMode(ShaderBvh bvh, ShaderType stage, bool native, bool emulation, uint32_t oracle);

std::string PipelineCacheTitleId();
std::filesystem::path ShaderStorePath();
std::filesystem::path PipelineCacheDirectory();
std::string PipelineCacheTitleStem(const std::string& title);
uint64_t ShaderStoreBuildStamp();
std::filesystem::path SelectShaderStorePath(const std::filesystem::path& path, std::span<const uint8_t> header,
                                            uint64_t current_stamp);
std::string StoreMismatch(std::span<const uint8_t> bytes, std::span<const uint8_t> header, uint64_t current_stamp);
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics, uint64_t stamp);
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);
[[nodiscard]] bool ValidNativeGraphicsStages(const GraphicsPipelineKey& key,
                                             const std::array<const ShaderModule*, 4>& stages);

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache,
                            bool*                                      restored = nullptr);
enum class ComputePipelineCacheMode { Full, Lookup, KnownMiss, Probe };
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            ComputePipelineCacheMode cache_mode = ComputePipelineCacheMode::Full);
vk::Result CreateComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                 const ShaderModule& module, vk::PipelineCache driver_cache,
                                 ComputePipelineCacheMode cache_mode,
                                 std::chrono::nanoseconds* driver_time = nullptr);
bool FindComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                         const ShaderModule& module, vk::PipelineCache cache, vk::Result* lookup_result = nullptr);
#if defined(ANYPS5_KYTY)
[[nodiscard]] bool ComputePipelineOnDisk(GraphicContext& graphics, const ShaderModule& module);
[[nodiscard]] bool PipelineBinariesUsable(const GraphicContext& graphics);
[[nodiscard]] uint64_t ComputeBinaryDeviceKeyHash(const GraphicContext& graphics);
[[nodiscard]] std::optional<std::vector<std::string>> ComputeBinaryRecordNames(const std::filesystem::path& index);
#endif
bool ConsumeDriverCacheWritten() noexcept;
void NoteDriverCacheWritten(bool written) noexcept;
bool ConsumePipelineBinarySaved() noexcept;
void NotePipelineBinarySaved(bool saved) noexcept;
#if defined(ANYPS5_KYTY)
[[nodiscard]] uint64_t DriverPipelineCompileCount() noexcept;
#else
[[nodiscard]] inline uint64_t DriverPipelineCompileCount() noexcept { return 0; }
#endif
struct DriverCreations {
	uint32_t running = 0;
	uint32_t slow    = 0;
	double   longest = 0.0;
};
[[nodiscard]] DriverCreations GetDriverCreations(double slow_seconds);
void DescribeDriverPipelineCreation(std::string& report);

enum class StoreRecordKind : uint8_t { Module, GraphicsPipeline, TessellationLayout, TableModule, NativeGraphicsPipeline };

struct DecodedStoreRecord {
	StoreRecordKind                   kind         = StoreRecordKind::Module;
	uint64_t                          checksum     = 0;
	ShaderProgramKey                  key;
	ShaderRecompiler::IR::ResourcePlan plan;
	bool                              plan_loaded  = false;
	ShaderModule                      module;
	std::vector<uint32_t>             spirv;
	std::vector<uint32_t>             plain_spirv;
	uint32_t                          table_cursor = 0;
	GraphicsPipelineKey               pipeline {};
	uint64_t                          layout_key   = 0;
	ShaderTessellationInputInfo       layout;
};

[[nodiscard]] bool ReadStoreHeaderStamp(std::span<const uint8_t> bytes, uint64_t& stamp);
[[nodiscard]] bool FormatStoreHeaderDiff(std::span<const uint8_t> stored_header,
                                         std::span<const uint8_t> expected_header, std::string& diff);
[[nodiscard]] bool EncodeStoreFrame(std::span<const uint8_t> record, std::vector<uint8_t>& framed,
                                    uint64_t* checksum = nullptr);
[[nodiscard]] bool NextStoreFrame(std::span<const uint8_t> bytes, std::span<const uint8_t>& frame,
                                  uint64_t* checksum = nullptr);
[[nodiscard]] bool EncodePipelineRecord(const GraphicsPipelineKey& key, bool native, std::vector<uint8_t>& record);
[[nodiscard]] bool EncodeLayoutRecord(uint64_t key, const ShaderTessellationInputInfo& layout,
                                      std::vector<uint8_t>& record);
[[nodiscard]] bool EncodeStoreModuleMeta(const ShaderProgramKey& key, const ShaderModule& module,
                                         std::span<const uint8_t> plan_bytes, std::vector<uint8_t>& meta);
[[nodiscard]] bool DecodeStoreModuleMeta(std::span<const uint8_t> meta, bool load_plan, ShaderProgramKey& key,
                                         ShaderModule& module, ShaderRecompiler::IR::ResourcePlan& plan,
                                         bool& plan_loaded);
[[nodiscard]] bool EncodeModuleRecord(ShaderType stage, uint64_t hash, uint32_t user_data_count,
                                      const std::vector<uint32_t>&              static_state,
                                      const ShaderRecompiler::IR::ResourcePlan& plan,
                                      const ShaderModule& module, const std::vector<uint32_t>& spirv,
                                      const std::vector<uint32_t>& plain_spirv,
                                      std::vector<uint8_t>&        record);
[[nodiscard]] bool EncodeTableModuleRecord(const ShaderProgramKey& key, uint32_t cursor, const ShaderModule& module,
                                           const std::vector<uint32_t>& spirv,
                                           const std::vector<uint32_t>& plain_spirv,
                                           std::vector<uint8_t>&        record);
void AddGraphicsLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                               const ShaderRecompiler::IR::CompiledShaderInfo& program,
                               vk::ShaderStageFlagBits stage, bool native_bindings);
[[nodiscard]] bool DecodeStoredSpirv(std::span<const uint8_t> frame, uint64_t checksum, bool plain,
                                     std::vector<uint32_t>& spirv);
[[nodiscard]] bool DecodeStoreRawRecord(std::span<const uint8_t> raw, DecodedStoreRecord& record,
                                        std::vector<uint8_t>* plan_bytes = nullptr, bool load_plan = true);
[[nodiscard]] bool DecodeStoreRecord(std::span<const uint8_t> frame, DecodedStoreRecord& record,
                                     std::vector<uint8_t>* plan_bytes = nullptr);

#if defined(ANYPS5_KYTY)
[[nodiscard]] std::vector<uint8_t> ComputeShaderStoreHeader(const GraphicContext& graphics);
bool LoadStoredComputeModule(std::istream& input, std::span<const uint8_t> expected_header,
                             uint64_t id, ShaderModule& module, std::vector<uint32_t>& spirv,
                             std::string& error);
#endif

}

#endif
