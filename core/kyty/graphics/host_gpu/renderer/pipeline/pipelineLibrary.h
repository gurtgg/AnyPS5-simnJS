#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELIBRARY_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELIBRARY_H_

#if defined(ANYPS5_KYTY)

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

enum class PipelineLibraryPart : uint32_t {
	VertexInput      = 0,
	PreRasterization = 1,
	FragmentShader   = 2,
	FragmentOutput   = 3,
};

[[nodiscard]] bool PipelineLibrariesWanted();
void               SetDynamicDepthClip(bool dynamic);
[[nodiscard]] bool DynamicDepthClip();

std::string GraphicsLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native);
std::string GraphicsLibraryLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native,
                                     PipelineLibraryPart part);
void        CreateGraphicsLibraryLayout(GraphicContext& graphics, PipelineCache::Pipeline& layout,
                                        const std::array<const ShaderModule*, 4>& stages, PipelineLibraryPart part);
void       CreateGraphicsPipelineLayout(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                        const GraphicsPipelineKey&                 key,
                                        const std::array<const ShaderModule*, 4>& stages);
vk::Result CreateGraphicsPipelineWhole(GraphicContext& graphics, const PipelineCache::Pipeline& layout,
                                       const GraphicsPipelineKey&                 key,
                                       const std::array<const ShaderModule*, 4>& stages,
                                       vk::PipelineCache cache, vk::PipelineCreateFlags flags,
                                       vk::Pipeline& out, bool* restored = nullptr);
struct BuiltGraphicsPipelineLibrary {
	vk::Pipeline                    pipeline = nullptr;
	std::array<vk::ShaderModule, 3> owned_modules {};
	bool                            restored = false;
};

BuiltGraphicsPipelineLibrary CreateGraphicsPipelineLibrary(
    GraphicContext& graphics, vk::PipelineLayout layout, bool native_bindings, const GraphicsPipelineKey& key,
    const std::array<const ShaderModule*, 4>& stages, PipelineLibraryPart part, vk::PipelineCache cache = nullptr,
    vk::PipelineCreateFlags flags = {});
[[nodiscard]] bool GraphicsPipelineWholeOnDisk(GraphicContext& graphics, vk::PipelineLayout layout,
                                               const GraphicsPipelineKey&                 key,
                                               const std::array<const ShaderModule*, 4>& stages);
[[nodiscard]] bool GraphicsPipelineLibraryOnDisk(GraphicContext& graphics, vk::PipelineLayout layout,
                                                 const GraphicsPipelineKey&                 key,
                                                 const std::array<const ShaderModule*, 4>& stages,
                                                 PipelineLibraryPart                        part);
vk::Pipeline LinkGraphicsPipeline(GraphicContext& graphics, vk::PipelineLayout layout,
                                  const GraphicsPipelineKey& key, std::span<const vk::Pipeline> libraries,
                                  vk::PipelineCreateFlags flags = {});

void PlaceBackgroundCompileThread(bool low_priority);

[[nodiscard]] const char*& PipelineRouteNote();

[[nodiscard]] inline bool FragmentReadsSamples(const ShaderModule* pixel) {
	return pixel != nullptr && std::ranges::any_of(pixel->info.info.inputs, [](const auto& input) {
		       return input.kind == ShaderRecompiler::IR::StageInputKind::SampleId ||
		              input.kind == ShaderRecompiler::IR::StageInputKind::BaryCoordSmoothSample;
	       });
}

[[nodiscard]] inline bool FragmentLibraryMultisample(const PipelineStaticParameters& params, bool reads_samples) {
	return params.sample_shading_enable || reads_samples;
}

[[nodiscard]] std::string LibraryPartKey(PipelineLibraryPart part, const GraphicsPipelineKey& key,
                                         const std::array<const ShaderModule*, 4>& stages, vk::PipelineLayout layout);

struct StageLibraryStates {
	static constexpr size_t PreRasterizationKept = 8;
	static constexpr size_t FragmentKept         = 4;
	static constexpr size_t MinimumShare         = 200;

	std::vector<GraphicsPipelineKey> pre_rasterization;
	std::vector<GraphicsPipelineKey> fragment;
};

[[nodiscard]] StageLibraryStates ChooseStageLibraryStates(std::span<const GraphicsPipelineKey> recorded);

[[nodiscard]] inline bool RectListPreRasterization(const GraphicsPipelineKey&                 key,
                                                   const std::array<const ShaderModule*, 4>& stages) {
	return key.static_params.patch_control_points != 0 && stages[0] != nullptr && stages[1] == nullptr &&
	       stages[2] == nullptr && stages[3] != nullptr && stages[0]->info.stage == ShaderType::Vertex;
}

[[nodiscard]] inline bool StagePart(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages) {
	if (RectListPreRasterization(key, stages)) return true;
	return (stages[0] == nullptr || stages[3] == nullptr) && key.static_params.patch_control_points == 0;
}

[[nodiscard]] inline bool RecordedLibrariesWanted(const std::array<const ShaderModule*, 4>& stages) {
	return stages[0] != nullptr && (stages[3] != nullptr || std::ranges::any_of(stages, [](const ShaderModule* stage) {
		       return stage != nullptr && stage->info.bindings.generic_graphics;
	       }));
}

template <typename Parts>
[[nodiscard]] bool LibraryStateRequested(const Parts& pre_rasterization, const Parts& fragment_shader,
                                         const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
                                         vk::PipelineLayout pre_rasterization_layout, vk::PipelineLayout fragment_layout) {
	return pre_rasterization.contains(
	           LibraryPartKey(PipelineLibraryPart::PreRasterization, key, stages, pre_rasterization_layout)) &&
	       fragment_shader.contains(LibraryPartKey(PipelineLibraryPart::FragmentShader, key, stages, fragment_layout));
}

template <typename Parts>
[[nodiscard]] bool LibraryStateRequested(const Parts& pre_rasterization, const Parts& fragment_shader,
                                         const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
                                         vk::PipelineLayout layout) {
	return LibraryStateRequested(pre_rasterization, fragment_shader, key, stages, layout, layout);
}

class PipelineLibraries {
public:
	using Stages = std::array<const ShaderModule*, 4>;

	using Optimized = OptimizedGraphicsPipeline;

	explicit PipelineLibraries(PipelineCache& cache);
	~PipelineLibraries();
	KYTY_CLASS_NO_COPY(PipelineLibraries);

	static constexpr size_t RecordedKept = 6144;

	[[nodiscard]] static bool Eligible(const Stages& stages);
	enum class LinkMode { Build, Ready, CacheOnly };
	bool Link(PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key, const Stages& stages,
	          LinkMode mode = LinkMode::Build);
	[[nodiscard]] bool Linkable(const GraphicsPipelineKey& key, const Stages& stages);
	[[nodiscard]] bool LibrariesOnDisk(const GraphicsPipelineKey& key, const Stages& stages, bool native);
	void Prepare(const GraphicsPipelineKey& key, const Stages& stages, bool native);
	void PrepareNow(const GraphicsPipelineKey& key, const Stages& stages, bool native);
	[[nodiscard]] bool PrepareRecorded(const GraphicsPipelineKey& key, const Stages& stages, bool compile);
	[[nodiscard]] bool PrepareStage(const GraphicsPipelineKey& key, const Stages& stages, bool native, bool compile);
	[[nodiscard]] bool StageOnDisk(const GraphicsPipelineKey& key, const Stages& stages, bool native);
	size_t             ReleaseUnused(std::chrono::steady_clock::duration unused, bool include_linked = false);
	[[nodiscard]] bool HasPendingOptimized(const GraphicsPipelineKey& key);
	void QueueOptimized(const PipelineCache::Pipeline& linked, const GraphicsPipelineKey& key,
	                    const Stages& stages);
	[[nodiscard]] uint64_t OptimizedReady() const {
		return m_optimized_ready.load(std::memory_order_acquire);
	}
	std::vector<Optimized> TakeOptimized();
	void                   RequestStop();
	[[nodiscard]] bool     StopUntil(std::chrono::steady_clock::time_point deadline);
	void                   Stop();
	void                   LogStats();
	void                   Tick();
	[[nodiscard]] bool     Active() const { return m_active.load(std::memory_order_relaxed); }

private:
	struct Library;
	struct OptimizedJob {
		GraphicsPipelineKey key {};
		Stages              stages {};
		bool                native = false;
		vk::PipelineLayout  layout = nullptr;
	};

	enum class Origin : uint8_t { Link, Ahead, Recorded, CacheOnly };
	enum class BuildMode : uint8_t { Compile, Cached, RecordedCompile, RecordedCached };

	std::shared_ptr<Library> Request(PipelineLibraryPart part, std::string&& key,
	                                 const GraphicsPipelineKey& pipeline_key, const Stages& stages,
	                                 bool native, vk::PipelineLayout layout, bool urgent, Origin origin);
	vk::Pipeline             Await(const std::shared_ptr<Library>& library);
	void                     BuildIfQueued(const std::shared_ptr<Library>& library);
	[[nodiscard]] bool       Restorable() const;
	bool                     Claim(const std::shared_ptr<Library>& library);
	void                     BuildClaimed(const std::shared_ptr<Library>& library, bool restore);
	bool                     Build(const std::shared_ptr<Library>& library, BuildMode mode = BuildMode::Compile);
	bool                     ReadyFromCache(const std::shared_ptr<Library>& library, bool claim_background = true);
	bool                     BuildRecorded(const std::shared_ptr<Library>& library, const std::string& key, bool compile);
	struct PartLayouts {
		vk::PipelineLayout pre_rasterization = nullptr;
		vk::PipelineLayout fragment          = nullptr;
		[[nodiscard]] bool Valid() const { return pre_rasterization && fragment; }
		[[nodiscard]] vk::PipelineLayout Of(PipelineLibraryPart part) const {
			return part == PipelineLibraryPart::FragmentShader     ? fragment
			       : part == PipelineLibraryPart::PreRasterization ? pre_rasterization
			                                                       : vk::PipelineLayout {};
		}
	};
	PartLayouts              Layouts(const Stages& stages, bool native, bool existing_only = false);
	bool                     SpeculationCovered(const GraphicsPipelineKey& key, const Stages& stages, bool native,
	                                            const PartLayouts& layouts);
	vk::PipelineLayout       LibraryLayout(PipelineLibraryPart part, const Stages& stages, bool native,
	                                      bool existing_only = false);
	void                     Worker();
	void                     OptimizedWorker(const std::stop_token& stop);

	PipelineCache&  m_cache;
	GraphicContext& m_graphics;

	std::mutex                                                              m_mutex;
	std::condition_variable                                                 m_available;
	std::condition_variable                                                 m_done;
	std::condition_variable                                                 m_workers_done;
	std::array<std::unordered_map<std::string, std::shared_ptr<Library>>, 4> m_parts;
	std::unordered_map<std::string, PipelineCache::Pipeline>                 m_layouts;
	std::deque<std::shared_ptr<Library>>                                     m_queue;
	bool                                                                     m_stopping = false;
	size_t                                                                   m_workers_active = 0;
	std::vector<std::jthread>                                                m_workers;

	std::mutex                m_optimized_mutex;
	std::condition_variable   m_optimized_available;
	std::condition_variable   m_optimized_done;
	std::deque<OptimizedJob>  m_optimized_jobs;
	std::unordered_map<GraphicsPipelineKey, uint32_t, PipelineCache::GraphicsPipelineKeyHash> m_optimized_in_flight;
	std::vector<Optimized>    m_optimized;
	bool                      m_optimized_stopping = false;
	size_t                    m_optimized_active = 0;
	std::atomic<uint64_t>     m_optimized_ready {0};
	std::vector<std::jthread> m_optimized_workers;

	std::array<std::atomic<uint64_t>, 4> m_built {};
	std::array<std::atomic<uint64_t>, 4> m_build_ns {};
	std::atomic<uint64_t>                m_linked {0};
	std::atomic<uint64_t>                m_link_ns {0};
	std::atomic<uint64_t>                m_wait_ns {0};
	std::atomic<uint64_t>                m_ahead_requested {0};
	std::atomic<uint64_t>                m_ahead_used {0};
	std::atomic<uint64_t>                m_ahead_covered {0};
	std::atomic<uint64_t>                m_claimed {0};
	std::atomic<uint64_t>                m_failed {0};
	std::atomic<uint64_t>                m_optimized_built {0};
	std::atomic<uint64_t>                m_optimized_ns {0};
	std::atomic<int64_t>                 m_last_link {0};
	std::atomic<bool>                    m_active {false};
	std::atomic<uint64_t>                m_built_ahead {0};
	std::array<std::atomic<uint64_t>, 2> m_recorded_cached {};
	std::array<std::atomic<uint64_t>, 2> m_recorded_compiled {};
	std::array<std::atomic<uint64_t>, 2> m_recorded_compile_ns {};
	std::atomic<uint64_t>                m_recorded_cache_ns {0};
	std::atomic<uint64_t>                m_recorded_used {0};
	std::atomic<uint64_t>                m_recorded_over {0};
	std::atomic<uint64_t>                m_from_cache {0};
	std::atomic<uint64_t>                m_from_cache_ns {0};
	std::atomic<uint64_t>                m_released {0};
	std::array<std::atomic<uint64_t>, 2> m_stage_requested {};
	std::array<std::atomic<uint64_t>, 2> m_stage_on_disk {};
	size_t                               m_recorded_kept = 0;
};

}

#endif

#endif
