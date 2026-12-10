#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "common/alignment.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawTemplates.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/lodStats.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/thinExecute.h"
#include "graphics/host_gpu/renderer/waveSplitCheck.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

struct RenderExecutor::BoundBufferSpec {
	uint64_t                 address   = 0;
	uint64_t                 size      = 0;
	vk::DeviceSize           alignment = 1;
	uint32_t                 slot      = 0;
	bool                     written   = false;
	bool                     formatted = false;
	vk::DescriptorBufferInfo expected {};
};

struct RenderExecutor::BoundImageSpec {
	ImageId                 image_id;
	uint32_t                image_version   = 0;
	uint64_t                data_addr       = 0;
	uint64_t                data_size       = 0;
	vk::ImageView           image_view      = nullptr;
	vk::ImageLayout         expected_layout = vk::ImageLayout::eGeneral;
	ImageSubresourceRange   range {};
	bool                    storage = false;
	TextureCache::ImageDesc desc {};
};

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

struct BoundWriteSpec {
	uint32_t           binding  = 0;
	vk::DescriptorType type     = vk::DescriptorType::eStorageBuffer;
	uint32_t           count    = 0;
	uint32_t           offset   = 0;
	bool               is_image = false;
};

}

struct RenderExecutor::BoundSetSpec {
	uint32_t                              set_index                           = 0;
	bool                                  uses_push_descriptors               = false;
	vk::DescriptorSetLayout               descriptor_set_layout               = nullptr;
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	std::vector<vk::DescriptorImageInfo>  image_infos;
	std::vector<BoundWriteSpec>           writes_spec;
	std::vector<uint32_t>                 stage_srt_words[2];
	bool                                  stage_srt_uniform[2] {};
	uint32_t                              stage_srt_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_srt_uniform_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_shader_data_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_mip_stats_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_fault_buffer_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_buffers_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_buffers_count[2] {};
	uint32_t                              stage_uniforms_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_uniforms_count[2] {};
};

struct RenderExecutor::BoundDispatchEntry {
	static constexpr size_t MaxEntries = 4096;

	uint64_t                                     learned           = 0;
	uint64_t                                     args_addr         = 0;
	vk::Pipeline                                 pipeline          = nullptr;
	uint32_t*                                    last_use          = nullptr;
	vk::PipelineLayout                           layout            = nullptr;
	vk::ShaderStageFlags                         push_stages       = {};
	bool                                         thread_dimensions = false;
	bool                                         writes            = false;
	bool                                         uses_dma          = false;
	bool                                         bda_writes        = false;
	bool                                         uses_hack_marks   = false;
	const ShaderModule*                          module            = nullptr;
	Thin::BoundDrawStagePush                     stage_push;
	RenderExecutor::BoundSetSpec                 set;
	GuestReadLog                                 reads;
	std::vector<RenderExecutor::BoundBufferSpec> buffers;
	std::vector<RenderExecutor::BoundImageSpec>  images;
	uint64_t                                     image_set_epoch   = 0;
	uint64_t                                     touched_tick      = 0;
};

struct RenderExecutor::BoundDrawEntry {
	static constexpr size_t MaxEntries = 4096;

	struct BoundVertexRange {
		uint64_t base_address = 0;
		uint64_t size         = 0;
	};

	struct BoundVertexBinding {
		uint32_t range_index  = UINT32_MAX;
		uint64_t offset_delta = 0;
		uint64_t bound_size   = 0;
	};

	uint64_t                                                          learned                  = 0;
	vk::Pipeline                                                      pipeline                 = nullptr;
	uint32_t*                                                         last_use                 = nullptr;
	vk::PipelineLayout                                                layout                   = nullptr;
	vk::ShaderStageFlags                                              push_stages              = {};
	uint32_t                                                          mrt_mask                 = 0;
	bool                                                              ps_active                = false;
	bool                                                              ps_plain                 = false;
	bool                                                              indexed_viewports        = false;
	bool                                                              has_object_id            = false;
	bool                                                              has_ancillary            = false;
	bool                                                              vertex_writes            = false;
	uint32_t                                                          ancillary_prim_type      = 0;
	bool                                                              uses_dma                 = false;
	bool                                                              bda_writes               = false;
	bool                                                              uses_hack_marks          = false;
	vk::PipelineStageFlags                                            shader_write_stages      = {};
	GuestReadLog                                                      reads;
	std::vector<RenderExecutor::BoundBufferSpec>                      buffers;
	std::vector<RenderExecutor::BoundImageSpec>                       images;
	uint64_t                                                          image_set_epoch          = 0;
	uint64_t                                                          touched_tick             = 0;
	uint32_t                                                          set_count                = 0;
	std::array<RenderExecutor::BoundSetSpec, 2>                       sets {};
	std::array<Thin::BoundDrawStagePush, 2>                           stage_push {};
	uint32_t                                                          stage_count              = 0;
	std::array<const ShaderModule*, 2>                                modules {};
	std::vector<BoundVertexRange>                                     vertex_ranges;
	std::array<BoundVertexBinding, PreparedVertexBuffers::MaxBuffers> vertex_bindings {};
	uint32_t                                                          vertex_count             = 0;
	RenderState                                                       rendering {};
	vk::ImageAspectFlags                                              feedback_aspects {};
	uint32_t                                                          target_count             = 0;
	uint32_t                                                          color_count              = 0;
	std::array<uint32_t, RENDER_COLOR_ATTACHMENTS_MAX + 1>            target_images {};
	std::array<uint64_t, RENDER_COLOR_ATTACHMENTS_MAX + 1>            target_serials {};
	std::array<vk::ImageLayout, RENDER_COLOR_ATTACHMENTS_MAX + 1>     target_layouts {};
	std::array<vk::AccessFlags2, RENDER_COLOR_ATTACHMENTS_MAX + 1>    target_access {};
};

struct RenderExecutor::ThinDispatches {
	Thin::DispatchTable table;
	std::unordered_map<Thin::BoundDispatchKey, BoundDispatchEntry, Thin::BoundDispatchKeyHash> bound_table;
	std::unordered_map<Thin::ResolvedDispatchKey, BoundDispatchEntry, Thin::ResolvedDispatchKeyHash>
	                                                                                             resolved_dispatch_table;
	std::unordered_map<Thin::BoundDrawKey, BoundDrawEntry, Thin::BoundDrawKeyHash>               draw_table;
	std::unordered_map<Thin::ResolvedDrawKey, BoundDrawEntry, Thin::ResolvedDrawKeyHash>         resolved_draw_table;
	uint64_t            last_context_id      = 0;
	uint64_t            last_context_key     = 0;
	uint64_t            last_user_config_id  = 0;
	uint64_t            last_user_config_key = 0;
	Thin::Counters      counters;
	ThinOperation*      current   = nullptr;
	uint32_t            ticks     = 0;
	uint64_t            log_ns     = 0;
	uint64_t            log_frame  = 0;
	uint64_t            open_ns    = 0;
	uint64_t            open_frame = 0;
};

static constexpr uint64_t ThinSummaryNs     = 10'000'000'000ull;
static constexpr uint32_t ThinSummaryPeriod = 1024;

RenderExecutor::ThinDispatches& RenderExecutor::OwnThin() {
	if (!m_thin) {
		m_thin             = {new ThinDispatches, [](ThinDispatches* thin) { delete thin; }};
		m_thin->open_ns    = Common::SteadyNs();
		m_thin->open_frame = m_context.FrameNumber();
	}
	return *m_thin;
}

void RenderExecutor::ReportThin() {
	if (!m_thin || m_thin->current != nullptr) {
		return;
	}
	auto& thin = *m_thin;
	if (std::ranges::none_of(thin.counters.kinds, [](const auto& kind) { return kind.operations != 0; })) {
		return;
	}
	const auto now   = Common::SteadyNs();
	const auto frame = m_context.FrameNumber();
	const auto since = thin.log_ns != 0 ? thin.log_ns : thin.open_ns;
	const auto first = thin.log_ns != 0 ? thin.log_frame : thin.open_frame;
	Log::WriteToConsoleAndLog(thin.counters.Summary(static_cast<double>(now - since) / 1e9, frame - first));
	thin.log_ns    = now;
	thin.log_frame = frame;
	thin.counters  = {};
}

void RenderExecutor::InvalidatePipelines(std::span<const vk::Pipeline> retired, bool invalidate_graphics_pointers) {
	if (invalidate_graphics_pointers) {
		m_prepared_graphics_pipeline = nullptr;
		if (m_draw_templates != nullptr) {
			m_draw_templates->Clear();
		}
		if (!m_commit_templates.empty()) {
			std::vector<vk::DescriptorUpdateTemplate> retired_templates;
			retired_templates.reserve(m_commit_templates.size());
			for (const auto& [hash, update_template]: m_commit_templates) {
				if (update_template) {
					retired_templates.push_back(update_template);
				}
			}
			m_commit_templates.clear();
			if (!retired_templates.empty()) {
				m_context.GetCommandScheduler().DeferHostOperation(
				    [device = m_context.GetGraphics().device,
				     retired_templates = std::move(retired_templates)]() mutable {
					    for (const auto update_template: retired_templates) {
						    device.destroyDescriptorUpdateTemplate(update_template, nullptr);
					    }
				    });
			}
		}
	}
	if (retired.empty() || !m_thin) {
		return;
	}
	std::vector<VkPipeline> handles;
	handles.reserve(retired.size());
	for (const auto pipeline: retired) {
		if (pipeline) {
			handles.push_back(static_cast<VkPipeline>(pipeline));
		}
	}
	if (handles.empty()) {
		return;
	}
	std::ranges::sort(handles);
	const auto is_retired = [&handles](vk::Pipeline pipeline) {
		return pipeline && std::ranges::binary_search(handles, static_cast<VkPipeline>(pipeline));
	};
	auto& thin = *m_thin;
	thin.table.EraseIf([&](const auto& entry) { return is_retired(entry.second.plan.pipeline); });
	std::erase_if(thin.bound_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.resolved_dispatch_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.draw_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.resolved_draw_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
}

void RenderExecutor::BindThinDrawForTest(vk::Pipeline pipeline, uint32_t* last_use) {
	auto&              thin = OwnThin();
	Thin::BoundDrawKey key {};
	BoundDrawEntry     entry {};
	entry.pipeline = pipeline;
	entry.last_use = last_use;
	thin.draw_table.insert_or_assign(key, std::move(entry));
}

size_t RenderExecutor::ThinDrawEntryCountForTest() const noexcept {
	return m_thin ? m_thin->draw_table.size() : 0u;
}

RenderExecutor::ThinOperation::ThinOperation(RenderExecutor& executor, Thin::OperationKind kind)
    : m_executor(executor), m_kind(kind) {
	auto& thin   = executor.OwnThin();
	m_outer      = std::exchange(thin.current, this);
	if (++thin.ticks % Thin::TimingPeriod == 0) {
		m_begin = Common::SteadyNs();
	}
}

RenderExecutor::ThinOperation::~ThinOperation() {
	auto& thin   = *m_executor.m_thin;
	thin.current = m_outer;
	if (m_served) {
		thin.counters.NoteServed(m_kind);
	} else {
		thin.counters.NoteRefused(m_kind, m_refusals);
	}
	if (m_begin != 0) {
		thin.counters.NoteTime(m_kind, m_served, Common::SteadyNs() - m_begin);
	}
	if (thin.ticks % ThinSummaryPeriod != 0) {
		return;
	}
	const auto now   = Common::SteadyNs();
	const auto frame = m_executor.m_context.FrameNumber();
	if (thin.log_ns == 0) {
		thin.log_ns    = now;
		thin.log_frame = frame;
		thin.counters  = {};
		return;
	}
	if (now - thin.log_ns < ThinSummaryNs) {
		return;
	}
	Log::WriteToConsoleAndLog(
	    thin.counters.Summary(static_cast<double>(now - thin.log_ns) / 1e9, frame - thin.log_frame));
	thin.log_ns    = now;
	thin.log_frame = frame;
	thin.counters  = {};
}

bool RenderExecutor::TryThinDispatch(CommandBuffer& buffer, const HW::ComputeShaderInfo& cs_regs,
                                     const uint32_t (&groups)[3], uint32_t mode, bool async_compute,
                                     uint64_t args_addr, bool cpu_args,
                                     const vk::DispatchIndirectCommand& indirect_args) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return false;
	}
	const auto frame  = m_context.FrameNumber();
	op->m_key         = Thin::MakeDispatchKey(cs_regs.cs_regs, ShaderMapGeneration(), mode, async_compute, op->m_kind);
	const auto* entry = thin.table.Find(op->m_key, frame);
	if (entry == nullptr) {
		op->m_learning = true;
		return false;
	}
	if (op->m_kind != Thin::OperationKind::Direct && args_addr == 0) {
		op->m_refusals = entry->refusals != 0 ? entry->refusals : Thin::Bit(Thin::Refusal::IndirectArgs);
		return false;
	}
	const auto user_sgprs = std::span<const uint32_t> {
	    cs_regs.cs_user_sgpr.value, std::min<size_t>(cs_regs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)};
	if (entry->refusals != 0) {
		if (!entry->bound_eligible) {
			op->m_refusals = entry->refusals;
			return false;
		}
		op->m_bound_key = Thin::MakeBoundDispatchKey(op->m_key, user_sgprs);
		const auto found = thin.bound_table.find(op->m_bound_key);
		if (found == thin.bound_table.end() || frame < found->second.learned ||
		    frame - found->second.learned >= Thin::DispatchTable::RelearnFrames) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		auto& bound = found->second;
		if ((args_addr != 0 && bound.args_addr != args_addr) || m_context.GetOcclusionQueries().Counting() ||
		    (args_addr != 0 &&
		     m_context.GetOcclusionQueries().MayPrepareRead(args_addr, sizeof(vk::DispatchIndirectCommand))) ||
		    !ValidateBoundStageResources(bound.reads, bound.buffers, bound.images, bound.image_set_epoch)) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		auto& texture_cache = m_context.GetTextureCache();
		for (const auto& buf: bound.buffers) {
			if (buf.written && buf.address != 0 && buf.size != 0 && texture_cache.CoversMeta(buf.address, buf.size)) {
				return false;
			}
		}
		for (const auto& buf: bound.buffers) {
			if (buf.written && buf.address != 0 && buf.size != 0) {
				texture_cache.InvalidateMemoryFromGPU(buf.address, buf.size);
			}
		}
		if (bound.uses_hack_marks) {
			m_context.PrepareHackMarks();
		}
		uint32_t group_counts[3] {groups[0], groups[1], groups[2]};
		if (bound.thread_dimensions && args_addr == 0) {
			const uint32_t sizes[] {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
			                        cs_regs.cs_regs.num_thread_z};
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				const auto size    = std::max(sizes[axis], 1u);
				group_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
			}
		}
		std::vector<uint32_t> local_shader_data = bound.stage_push.shader_data;
		if (bound.thread_dimensions && args_addr == 0 &&
		    bound.stage_push.dispatch_thread != ShaderRecompiler::IR::PushData::NoStart) {
			ShaderRecompiler::IR::WriteDispatchExtent(&local_shader_data[bound.stage_push.dispatch_thread], groups,
			                                          m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress());
		}
		CommitThinDispatch(buffer, bound, cs_regs, group_counts, args_addr, cpu_args, indirect_args,
		                   local_shader_data, {}, {}, {});
		return true;
	}
	if (op->m_kind != Thin::OperationKind::Direct) {
		op->m_refusals = Thin::Bit(Thin::Refusal::IndirectArgs);
		return false;
	}
	const auto& plan = entry->plan;
	buffer.EndRendering();
	uint32_t       group_counts[3] {groups[0], groups[1], groups[2]};
	const uint32_t no_threads[3] {};
	if (plan.thread_dimensions) {
		const uint32_t sizes[] {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                        cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size    = std::max(sizes[axis], 1u);
			group_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
		}
	}
	ShaderRecompiler::IR::PushData push;
	Thin::PackPushData(plan.push,
	                   std::span<const uint32_t> {cs_regs.cs_user_sgpr.value,
	                                              std::min<size_t>(cs_regs.cs_regs.user_sgpr,
	                                                               HW::UserSgprInfo::SGPRS_MAX)},
	                   plan.thread_dimensions ? groups : no_threads, push);
	m_context.GetOcclusionQueries().WriteForReaders();
	const auto vk_buffer = buffer.Handle();
	if (plan.push.start != ShaderRecompiler::IR::PushData::NoStart) {
		vk_buffer.pushConstants(plan.layout, plan.push_stages, 0, sizeof(push), push.dwords.data());
	}
	auto& scheduler = m_context.GetCommandScheduler();
#if defined(ANYPS5_KYTY)
	if (GpuBreadcrumbs::PerOperation()) {
		GpuBreadcrumbs::NoteProgram(*plan.module);
		scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), plan.module->info.shader_hash);
	} else {
		scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), plan.shader_hash);
	}
#endif
	const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
	if (plan.writes && !chained) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (plan.last_use != nullptr) *plan.last_use = PipelineCache::UseClock();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, plan.pipeline);
	m_context.NoteFirstGuestCommand(true);
	vk_buffer.dispatch(group_counts[0], group_counts[1], group_counts[2]);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	m_deferred_barrier       = true;
	m_deferred_barrier_queue = m_guest_queue;
	op->m_served             = true;
	return true;
}

bool RenderExecutor::PrepareThinStageResources(
    const ShaderStageRuntime& runtime, std::span<const uint32_t> clip_planes, uint32_t clip_plane_dwords,
    uint32_t clip_plane_dword, std::span<const uint32_t> draw_words, std::span<const uint32_t> dispatch_threads,
    std::vector<uint32_t>& shader_data_out, std::vector<vk::DescriptorBufferInfo>& buffers_out,
    std::vector<vk::DescriptorBufferInfo>& uniforms_out, std::vector<std::pair<uint64_t, uint64_t>>& written_ranges) {
	const auto& program   = runtime.module->info;
	const auto& snapshot  = *runtime.resources;
	const auto& layout    = program.bindings;
	const auto  dwords    = layout.ShaderDataDwords();
	shader_data_out.assign(dwords, 0u);
	for (size_t i = 0; i < program.info.user_data_registers.size() && i < shader_data_out.size(); ++i) {
		const auto reg = program.info.user_data_registers[i];
		if (reg >= program.user_data_base) {
			const auto idx = reg - program.user_data_base;
			if (idx < snapshot.user_data.size()) {
				shader_data_out[i] = snapshot.user_data[idx];
			}
		}
	}
	if (layout.memory_offset_dword < layout.ClipPlaneDword() && layout.ClipPlaneDword() <= shader_data_out.size()) {
		std::fill(shader_data_out.begin() + layout.memory_offset_dword,
		          shader_data_out.begin() + layout.ClipPlaneDword(), 0u);
	}
	if (clip_plane_dwords != 0) {
		if (clip_plane_dword + clip_plane_dwords > shader_data_out.size() || clip_planes.size() < clip_plane_dwords) {
			return false;
		}
		std::copy_n(clip_planes.begin(), clip_plane_dwords, shader_data_out.begin() + clip_plane_dword);
	}
	if (layout.draw_word_count != 0) {
		if (layout.DrawWordDword() + layout.draw_word_count > shader_data_out.size() ||
		    draw_words.size() < layout.draw_word_count) {
			return false;
		}
		std::copy_n(draw_words.begin(), layout.draw_word_count, shader_data_out.begin() + layout.DrawWordDword());
	}
	auto& buffer_cache = m_context.GetBufferCache();
	if (layout.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		if (layout.dispatch_thread_dword + ShaderRecompiler::IR::DispatchExtentDwords > shader_data_out.size() ||
		    (!dispatch_threads.empty() && dispatch_threads.size() < 3u)) {
			return false;
		}
		const uint32_t threads[3] {dispatch_threads.empty() ? 0u : dispatch_threads[0],
		                           dispatch_threads.empty() ? 0u : dispatch_threads[1],
		                           dispatch_threads.empty() ? 0u : dispatch_threads[2]};
		ShaderRecompiler::IR::WriteDispatchExtent(&shader_data_out[layout.dispatch_thread_dword], threads,
		                                          buffer_cache.GetNullBuffer().BufferDeviceAddress());
	}

	const auto& graphics     = m_context.GetGraphics();
	const auto& limits       = graphics.GetPhysicalDeviceProperties().limits;
	const auto& occlusion    = m_context.GetOcclusionQueries();
	const auto  buf_count    = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	const auto  uni_count    = layout.descriptor_counts[static_cast<size_t>(BindingKind::UniformBuffers)];
	buffers_out.assign(buf_count, vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	uniforms_out.assign(uni_count, vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	for (uint32_t r = 0; r < program.info.buffers.size(); ++r) {
		const auto& resource = program.info.buffers[r];
		const auto  slot     = resource.descriptor_index;
		if (slot == UINT32_MAX) {
			continue;
		}
		if (!resource.proven_writes.empty() || (program.stage == ShaderType::Compute && !resource.reach.empty()) ||
		    slot >= buffers_out.size()) {
			return false;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[r]);
		const auto address    = descriptor.Base48();
		auto       size       = descriptor.GetSize();
		if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 && !resource.scalar) {
			size = std::max(size, uint64_t {resource.max_byte_extent});
		}
		if (descriptor.NumRecords() == UINT32_MAX) {
			return false;
		}
		uint32_t                 buffer_offset = 0;
		vk::DescriptorBufferInfo view {nullptr, 0, vk::WholeSize};
		if (address != 0 && size != 0) {
			if (address < BufferCache::CACHING_PAGESIZE || size >= (uint64_t {1} << 30u) ||
			    !GuestRange {address, size}.Valid() || occlusion.MayPrepareRead(address, size)) {
				return false;
			}
			const auto alignment =
			    resource.uniform_index == UINT32_MAX
			        ? graphics.StorageMinAlignment()
			        : std::max<vk::DeviceSize>(graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
			const auto [obtained, offset] = buffer_cache.ObtainRange(
			    address, size, resource.written, resource.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
			const auto aligned_offset = Common::AlignDown(offset, alignment);
			const auto adjustment     = offset - aligned_offset;
			if (adjustment >= 256 || size > limits.maxStorageBufferRange - adjustment) {
				return false;
			}
			buffer_offset = static_cast<uint32_t>(adjustment);
			view          = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset, size + adjustment};
			if (resource.written) {
				written_ranges.emplace_back(address, size);
			}
		}
		buffers_out[slot] = view;
		if (slot / 4u + layout.memory_offset_dword < layout.ClipPlaneDword()) {
			const auto dword = layout.memory_offset_dword + slot / 4u;
			const auto shift = (slot % 4u) * 8u;
			shader_data_out[dword] |= buffer_offset << shift;
		}
		if (layout.MemorySizeDword() + slot < shader_data_out.size()) {
			shader_data_out[layout.MemorySizeDword() + slot] =
			    address != 0 && size != 0 ? static_cast<uint32_t>(size + buffer_offset) : 0u;
		}
		if (resource.uniform_index != UINT32_MAX) {
			if (resource.uniform_index >= uniforms_out.size()) {
				return false;
			}
			auto uniform_view = view;
			if (uniform_view.buffer != nullptr) {
				uniform_view.range = std::min(
				    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
				    vk::DeviceSize {limits.maxUniformBufferRange});
			}
			uniforms_out[resource.uniform_index] = uniform_view;
		}
	}
	if (!ShaderRecompiler::IR::WriteSnapshotWords(layout, program.info.buffers, snapshot, shader_data_out)) {
		return false;
	}
	if (layout.stride_count != 0u) {
		for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
			const auto index = program.info.buffers[i].descriptor_index;
			if (index >= layout.stride_count || i >= snapshot.buffers.size() ||
			    !ShaderRecompiler::IR::HasRuntimeStride(program.info.buffers[i].packed_stride)) {
				continue;
			}
			ShaderBufferResource descriptor;
			std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
			shader_data_out[layout.StrideDword() + index] = ShaderRecompiler::IR::RuntimeStrideData(descriptor);
		}
	}
	for (uint32_t i = 0; i < layout.mip_stats_count; ++i) {
		const auto& resource = program.info.images[i];
		const auto& value    = snapshot.images[i];
		shader_data_out[layout.MipStatsDword() + i] =
		    !resource.heap && resource.table_capacity == 0u && value.dword_count >= 8u
		        ? LodStatsReport::ImageField(value.dwords.data())
		        : LodStatsReport::NoCounterFlag;
	}
	return true;
}

void RenderExecutor::CommitThinDispatch(CommandBuffer& buffer, BoundDispatchEntry& bound,
                                        const HW::ComputeShaderInfo& cs_regs, const uint32_t (&groups)[3],
                                        uint64_t args_addr, bool cpu_args,
                                        const vk::DispatchIndirectCommand& indirect_args,
                                        std::span<const uint32_t> shader_data, std::span<const uint32_t> srt_override,
                                        std::span<const vk::DescriptorBufferInfo> buffer_override,
                                        std::span<const vk::DescriptorBufferInfo> uniform_override) {
	(void)cs_regs;
	EmitBoundImagesAndBarriers(buffer, bound.images, bound.touched_tick);
	buffer.EndRendering();
	m_context.GetOcclusionQueries().WriteForReaders();

	vk::Buffer dispatch_buffer = nullptr;
	uint64_t   dispatch_offset = 0;
	bool       args_synced     = false;
	if (args_addr != 0) {
		args_synced = RecordIndirectDispatchArgs(buffer, args_addr, cpu_args, indirect_args, 0,
		                                         bound.module->info.shader_hash, dispatch_buffer, dispatch_offset);
	}

	const std::array<std::span<const uint32_t>, 2>                 shader_data_spans {shader_data, {}};
	const std::array<std::span<const uint32_t>, 2>                 srt_overrides {srt_override, {}};
	const std::array<std::span<const vk::DescriptorBufferInfo>, 2> buffer_overrides {buffer_override, {}};
	const std::array<std::span<const vk::DescriptorBufferInfo>, 2> uniform_overrides {uniform_override, {}};
	CommitBoundSet(buffer, vk::PipelineBindPoint::eCompute, bound.layout, bound.set, shader_data_spans, srt_overrides,
	               buffer_overrides, uniform_overrides);

	const auto vk_buffer = buffer.Handle();
	if (!bound.stage_push.uses_shader_data_buffer &&
	    bound.stage_push.start != ShaderRecompiler::IR::PushData::NoStart) {
		ShaderRecompiler::IR::PushData push;
		std::ranges::copy(shader_data, push.dwords.begin() + bound.stage_push.start);
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, sizeof(push), push.dwords.data());
	}

	auto& scheduler = m_context.GetCommandScheduler();
#if defined(ANYPS5_KYTY)
	scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), bound.module->info.shader_hash);
#endif
	const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
	if (!chained) {
		if (bound.writes) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
		if (args_addr != 0 && !args_synced) {
			vk::MemoryBarrier barrier {};
			barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
			vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
			                              vk::PipelineStageFlagBits::eComputeShader |
			                              vk::PipelineStageFlagBits::eTransfer,
			                          vk::PipelineStageFlagBits::eDrawIndirect, {}, 1, &barrier, 0, nullptr, 0, nullptr);
		}
	}
	if (GpuBreadcrumbs::PerOperation()) {
		GpuBreadcrumbs::NoteProgram(*bound.module);
	}
	if (bound.last_use != nullptr) *bound.last_use = PipelineCache::UseClock();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, bound.pipeline);
	m_context.NoteFirstGuestCommand(true);
	if (args_addr != 0) {
		vk_buffer.dispatchIndirect(dispatch_buffer, dispatch_offset);
	} else {
		vk_buffer.dispatch(groups[0], groups[1], groups[2]);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	m_deferred_barrier            = true;
	m_deferred_barrier_queue      = m_guest_queue;
	OwnThin().current->m_served   = true;
}

bool RenderExecutor::TryThinResolvedDispatch(CommandBuffer& buffer, const HW::ComputeShaderInfo& cs_regs,
                                             const ShaderComputeInputInfo& input_info, const uint32_t (&groups)[3],
                                             uint32_t mode, bool async_compute, uint64_t args_addr, bool cpu_args,
                                             const vk::DispatchIndirectCommand& indirect_args) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr || m_dispatch_resource_key == 0 || m_resolved_reads == nullptr ||
	    m_resolved_reads->MayHaveReadGpuWrites() || m_resolved_reads->ReadAroundGpuWrites() ||
	    m_resolved_reads->HasDescriptorRefresh() || m_context.GetOcclusionQueries().Counting()) {
		return false;
	}
	op->m_resolved_dispatch_key =
	    Thin::MakeResolvedDispatchKey(m_dispatch_resource_key, mode, async_compute, args_addr != 0);
	const auto frame = m_context.FrameNumber();
	const auto found = thin.resolved_dispatch_table.find(op->m_resolved_dispatch_key);
	if (found == thin.resolved_dispatch_table.end() || frame < found->second.learned ||
	    frame - found->second.learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_resolved_dispatch = true;
		return false;
	}
	auto& bound = found->second;
	if (bound.module != input_info.stage.module) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	if (args_addr != 0 && occlusion.MayPrepareRead(args_addr, sizeof(vk::DispatchIndirectCommand))) {
		return false;
	}
	if (!ValidateBoundImages(bound.images, bound.image_set_epoch, false) ||
	    !ValidateBoundImages(bound.images, bound.image_set_epoch, true)) {
		op->m_learning_resolved_dispatch = true;
		return false;
	}
	const auto& program  = input_info.stage.module->info;
	const auto& snapshot = *input_info.stage.resources;
	const auto& layout   = program.bindings;
	if (!snapshot.gpu_flat_loads.empty() || input_info.lds_storage ||
	    input_info.dispatch_thread_dimensions != bound.thread_dimensions) {
		return false;
	}
	if ((layout.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt))) != 0 &&
	    snapshot.flattened_srt.empty()) {
		return false;
	}

	CacheComputeDmaBases(input_info.stage);
	if (bound.uses_dma) {
		auto& buffer_cache = m_context.GetBufferCache();
		if (const auto* mirror = buffer_cache.GetGuestMirror(); mirror != nullptr) {
			for (uint32_t r = 0; r < program.info.buffers.size(); ++r) {
				const auto& resource = program.info.buffers[r];
				if (resource.descriptor_index == UINT32_MAX || r >= snapshot.buffers.size()) {
					continue;
				}
				const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[r]);
				const auto address    = descriptor.Base48();
				auto       size       = descriptor.GetSize();
				if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 && !resource.scalar) {
					size = std::max(size, uint64_t {resource.max_byte_extent});
				}
				if (address < BufferCache::CACHING_PAGESIZE || size == 0 || size >= (uint64_t {1} << 30u) ||
				    descriptor.NumRecords() == UINT32_MAX || !GuestRange {address, size}.Valid()) {
					continue;
				}
				if (mirror->Holds(address, size) && !mirror->Requested(address, size)) {
					buffer_cache.RequestDeviceRange(address, size);
				}
			}
		}
		m_context.CacheDmaBases(input_info.stage);
		const ShaderStageRuntime* const dma_stage = &input_info.stage;
		m_context.PrepareShaderBda(std::span {&dma_stage, 1}, bound.bda_writes);
	} else if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}

	std::vector<uint32_t>                    local_shader_data;
	std::vector<vk::DescriptorBufferInfo>    stage_buffers;
	std::vector<vk::DescriptorBufferInfo>    stage_uniforms;
	std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
	const std::span<const uint32_t> threads =
	    input_info.dispatch_thread_dimensions ? std::span<const uint32_t> {input_info.dispatch_threads_num}
	                                          : std::span<const uint32_t> {};
	if (!PrepareThinStageResources(input_info.stage, {}, 0, 0, {}, threads, local_shader_data, stage_buffers,
	                               stage_uniforms, written_ranges) ||
	    local_shader_data.size() != bound.stage_push.shader_data.size()) {
		return false;
	}
	if (bound.set.stage_buffers_info_offset[0] != UINT32_MAX &&
	    stage_buffers.size() != bound.set.stage_buffers_count[0]) {
		return false;
	}
	if (bound.set.stage_uniforms_info_offset[0] != UINT32_MAX &&
	    stage_uniforms.size() != bound.set.stage_uniforms_count[0]) {
		return false;
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto& [addr, sz]: written_ranges) {
		if (texture_cache.CoversMeta(addr, sz)) {
			return false;
		}
	}
	for (const auto& [addr, sz]: written_ranges) {
		texture_cache.InvalidateMemoryFromGPU(addr, sz);
	}
	CommitThinDispatch(buffer, bound, cs_regs, groups, args_addr, cpu_args, indirect_args, local_shader_data,
	                   snapshot.flattened_srt, stage_buffers, stage_uniforms);
	return true;
}

static bool ThinPushLayout(const ShaderRecompiler::IR::CompiledShaderInfo& program, std::span<const uint32_t> user_data,
                           const uint32_t (&dispatch_threads)[3], std::span<const uint32_t> shader_data,
                           uint64_t extent_address, Thin::PushPlan& plan) {
	if (!Thin::MakePushPlan(program, static_cast<uint32_t>(user_data.size()), plan)) {
		return false;
	}
	plan.extent_address = extent_address;
	ShaderRecompiler::IR::PushData packed;
	Thin::PackPushData(plan, user_data, dispatch_threads, packed);
	return Thin::SamePushData(plan, shader_data, packed);
}

void RenderExecutor::LearnThinDispatch(const ShaderComputeInputInfo& input_info, PipelineCache::Pipeline& pipeline,
                                       const PreparedBindings& bindings, const HW::ComputeShaderInfo& cs_regs,
                                       uint32_t mode, bool writes, bool indirect_writes) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	const bool was_learning          = std::exchange(op->m_learning, false);
	const bool was_learning_bound    = std::exchange(op->m_learning_bound, false);
	const bool was_learning_resolved = std::exchange(op->m_learning_resolved_dispatch, false);
	if (!was_learning && !was_learning_bound && !was_learning_resolved) {
		return;
	}
	const auto& program           = input_info.stage.module->info;
	constexpr uint32_t OrderedAppend = 1u << 3u;
	auto facts = Thin::DescribeProgram(program, *input_info.stage.resources, input_info.stage.module->specialization);
	facts.gpu_flat_loads =
	    facts.gpu_flat_loads ||
	    (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
	     !bindings.flattened_srt_known);
	Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
	facts.lds_storage          = input_info.lds_storage || bindings.shared_memory.buffer != nullptr;
	facts.write_targets        = facts.write_targets || indirect_writes;
	facts.ordered_append       = (mode & OrderedAppend) != 0 && program.info.uses_gds;
	facts.indirect_args_on_cpu = op->m_kind != Thin::OperationKind::Direct;
	facts.checked              = Config::WaveSplitCheckPeriod() != 0 && WaveSplitCheck::Candidate(input_info);
	Thin::DispatchEntry entry;
	auto&               plan = entry.plan;
	const auto user_sgprs = std::min<uint32_t>(cs_regs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX);
	facts.push_layout     = ThinPushLayout(program, std::span<const uint32_t> {cs_regs.cs_user_sgpr.value, user_sgprs},
	                                       input_info.dispatch_threads_num, bindings.shader_data,
	                                       m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress(), plan.push);
	entry.refusals         = Thin::Classify(facts);
	entry.bound_eligible   = Thin::CanServeBoundDispatch(facts);
	entry.learned          = m_context.FrameNumber();
	plan.pipeline          = pipeline.pipeline;
	plan.last_use          = &pipeline.last_use;
	plan.layout            = pipeline.pipeline_layout;
	plan.push_stages       = pipeline.push_stages;
	plan.thread_dimensions = input_info.dispatch_thread_dimensions;
	plan.writes            = writes;
	if (GpuBreadcrumbs::PerOperation()) plan.module = input_info.stage.module;
	else plan.shader_hash = program.shader_hash;
	if (was_learning) {
		thin.table.Learn(op->m_key, entry);
	}
	op->m_refusals = entry.refusals;

	if ((op->m_kind != Thin::OperationKind::Direct && op->m_kind != Thin::OperationKind::Indirect) ||
	    entry.refusals == 0 || !entry.bound_eligible) {
		return;
	}
	if (m_resolved_reads == nullptr || m_resolved_reads->Failed() || m_resolved_reads->MayHaveReadGpuWrites() ||
	    m_resolved_reads->ReadAroundGpuWrites() || m_resolved_reads->HasDescriptorRefresh() ||
	    m_resolved_reads->WordCount() > 1024u) {
		return;
	}
	if (pipeline.split_sets || pipeline.uses_image_heap || pipeline.uses_runtime_tables || pipeline.native_bindings ||
	    pipeline.pipeline == nullptr || (!pipeline.uses_push_descriptors && pipeline.descriptor_set_layout == nullptr)) {
		return;
	}
	if (!program.info.indexed_buffer_reads.empty() || bindings.images.size() != program.info.images.size() ||
	    bindings.images.size() > 32u || !bindings.table_images.empty() || !bindings.runtime_table_images.empty() ||
	    m_context.GetOcclusionQueries().Counting()) {
		return;
	}

	auto& texture_cache      = m_context.GetTextureCache();
	BoundDispatchEntry bound;
	bound.learned            = entry.learned;
	bound.args_addr          = input_info.indirect_args_address;
	bound.pipeline           = pipeline.pipeline;
	bound.last_use           = &pipeline.last_use;
	bound.layout             = pipeline.pipeline_layout;
	bound.push_stages        = pipeline.push_stages;
	bound.thread_dimensions  = input_info.dispatch_thread_dimensions;
	bound.writes             = writes;
	bound.uses_dma           = program.info.uses_dma;
	bound.bda_writes         = program.has_address_writes;
	bound.uses_hack_marks    =
	    !program.info.uses_dma &&
	    (program.bindings.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer))) != 0;
	bound.module             = input_info.stage.module;
	bound.reads              = *m_resolved_reads;
	bound.image_set_epoch    = texture_cache.ImageSetEpoch();
	bound.touched_tick       = texture_cache.m_gc_tick;
	bound.set.set_index      = 0u;
	bound.set.uses_push_descriptors = pipeline.uses_push_descriptors;
	bound.set.descriptor_set_layout = pipeline.descriptor_set_layout;

	std::vector<uint32_t>                 resolved_shader_data;
	std::vector<vk::DescriptorBufferInfo> resolved_buffers;
	std::vector<vk::DescriptorBufferInfo> resolved_uniforms;
	if (!CaptureStageResources(bindings, bound.buffers, bound.images, resolved_shader_data, resolved_buffers,
	                           resolved_uniforms, true) ||
	    !Thin::MakeBoundDrawStagePush(program, resolved_shader_data, bound.stage_push) ||
	    !AppendStageToSet(bindings, 0u, resolved_buffers, resolved_uniforms, resolved_shader_data, bound.set)) {
		return;
	}
	if (!bound.set.writes_spec.empty() && !bound.set.uses_push_descriptors &&
	    bound.set.descriptor_set_layout == nullptr) {
		return;
	}

	const bool store_resolved = was_learning_resolved && m_dispatch_resource_key != 0 &&
	                            m_dispatch_resource_key == op->m_resolved_dispatch_key.resource_key;
	const bool store_bound = (was_learning || was_learning_bound) && !bound.uses_dma &&
	                         program.info.address_bases.empty() && program.info.user_address_bases.empty();
	if (store_bound) {
		const auto key = Thin::MakeBoundDispatchKey(
		    op->m_key, std::span<const uint32_t> {cs_regs.cs_user_sgpr.value, user_sgprs});
		if (thin.bound_table.size() >= BoundDispatchEntry::MaxEntries && !thin.bound_table.contains(key)) {
			thin.bound_table.clear();
		}
		if (store_resolved) {
			thin.bound_table.insert_or_assign(key, bound);
		} else {
			thin.bound_table.insert_or_assign(key, std::move(bound));
		}
	}
	if (store_resolved) {
		if (thin.resolved_dispatch_table.size() >= BoundDispatchEntry::MaxEntries &&
		    !thin.resolved_dispatch_table.contains(op->m_resolved_dispatch_key)) {
			thin.resolved_dispatch_table.clear();
		}
		thin.resolved_dispatch_table.insert_or_assign(op->m_resolved_dispatch_key, std::move(bound));
	}
}

bool RenderExecutor::ValidateBoundImages(std::vector<BoundImageSpec>& images, uint64_t& image_set_epoch,
                                         bool check_view) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	const bool set_moved     = image_set_epoch != set_epoch;
	if (!check_view) {
		for (const auto& img: images) {
			if (!img.image_id) {
				if (set_moved && img.data_addr != 0 && img.data_size != 0 &&
				    TemplateRangeEpoch(img.data_addr, img.data_size) > image_set_epoch) {
					return false;
				}
				continue;
			}
			const auto* image = texture_cache.m_slot_images.try_get(img.image_id);
			if (image == nullptr || !image->registered || image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    (img.storage && texture_cache.ImageVersion(img.image_id) != img.image_version) ||
			    (set_moved && TemplateRangeEpoch(img.data_addr, img.data_size) > image_set_epoch)) {
				return false;
			}
		}
		return true;
	}
	for (auto& img: images) {
		if (!img.image_id) {
			continue;
		}
		if (!img.storage && texture_cache.ImageVersion(img.image_id) == img.image_version) {
			continue;
		}
		const auto view = texture_cache.FindTexture(img.image_id, img.desc);
		if (view != img.image_view) {
			return false;
		}
		img.image_version = texture_cache.ImageVersion(img.image_id);
	}
	image_set_epoch = set_epoch;
	return true;
}

bool RenderExecutor::ValidateBoundStageResources(GuestReadLog& reads, const std::vector<BoundBufferSpec>& buffers,
                                                 std::vector<BoundImageSpec>& images, uint64_t& image_set_epoch) {
	if (!reads.StillValid() || reads.HasDescriptorRefresh()) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	for (const auto& buf: buffers) {
		if (buf.address != 0 && buf.size != 0 && occlusion.MayPrepareRead(buf.address, buf.size)) {
			return false;
		}
	}
	if (!ValidateBoundImages(images, image_set_epoch, false)) {
		return false;
	}
	auto&      buffer_cache = m_context.GetBufferCache();
	const auto max_range    = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	for (const auto& buf: buffers) {
		vk::DescriptorBufferInfo actual {nullptr, 0, vk::WholeSize};
		if (buf.address != 0 && buf.size != 0) {
			const auto [obtained, offset] = buffer_cache.ObtainRange(
			    buf.address, buf.size, buf.written, buf.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
			const auto aligned_offset = Common::AlignDown(offset, buf.alignment);
			const auto adjustment     = offset - aligned_offset;
			if (adjustment >= 256 || buf.size > max_range - adjustment) {
				return false;
			}
			actual = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset, buf.size + adjustment};
		}
		if (actual != buf.expected) {
			return false;
		}
	}
	return ValidateBoundImages(images, image_set_epoch, true);
}

void RenderExecutor::EmitBoundImagesAndBarriers(CommandBuffer& buffer, std::vector<BoundImageSpec>& images,
                                                uint64_t& touched_tick) {
	auto&           texture_cache = m_context.GetTextureCache();
	const auto      tick          = texture_cache.m_gc_tick;
	const bool      touch         = touched_tick != tick;
	Image::Barriers pending_barriers;
	for (size_t i = 0; i < images.size(); ++i) {
		const auto& img = images[i];
		if (!img.image_id) {
			continue;
		}
		bool seen = false;
		for (size_t j = 0; j < i; ++j) {
			if (images[j].image_id == img.image_id) {
				seen = true;
				break;
			}
		}
		auto* image = texture_cache.m_slot_images.try_get(img.image_id);
		if (!seen) {
			constexpr auto stages = vk::PipelineStageFlagBits2::eAllGraphics |
			                        vk::PipelineStageFlagBits2::eComputeShader;
			const auto access = img.storage
			                        ? (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite)
			                        : vk::AccessFlagBits2::eShaderRead;
			if (img.storage || !image->Settled(img.expected_layout, access)) {
				auto barriers = image->GetBarriers(img.expected_layout, access, stages, img.range);
				pending_barriers.insert(pending_barriers.end(), barriers.begin(), barriers.end());
			}
		}
		if (touch) {
			image->tick_accessed_last = tick;
			texture_cache.TouchImage(*image);
		}
	}
	if (!pending_barriers.empty()) {
		buffer.EndRendering();
		vk::DependencyInfo dependency {};
		dependency.setImageMemoryBarriers(pending_barriers);
		buffer.Handle().pipelineBarrier2(dependency);
	}
	touched_tick = tick;
}

bool RenderExecutor::CaptureStageResources(const PreparedBindings& bindings, std::vector<BoundBufferSpec>& buffers_out,
                                           std::vector<BoundImageSpec>& images_out,
                                           std::vector<uint32_t>& shader_data_out,
                                           std::vector<vk::DescriptorBufferInfo>& resolved_buffers_out,
                                           std::vector<vk::DescriptorBufferInfo>& resolved_uniforms_out,
                                           bool allow_stream_remap) {
	const auto& program       = bindings.runtime->module->info;
	const auto& graphics      = m_context.GetGraphics();
	const auto& limits        = graphics.GetPhysicalDeviceProperties().limits;
	auto&       texture_cache = m_context.GetTextureCache();
	auto&       buffer_cache  = m_context.GetBufferCache();
	const auto  stream_handle = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();

	if (bindings.buffer_sources.size() != bindings.buffers.size()) {
		return false;
	}
	shader_data_out.assign(bindings.shader_data.begin(), bindings.shader_data.end());
	resolved_buffers_out.assign(bindings.buffers.begin(), bindings.buffers.end());
	resolved_uniforms_out.assign(bindings.uniform_buffers.begin(), bindings.uniform_buffers.end());

	for (const auto& resource: program.info.buffers) {
		const auto slot = resource.descriptor_index;
		if (slot == UINT32_MAX) {
			continue;
		}
		if (!resource.proven_writes.empty() || (program.stage == ShaderType::Compute && !resource.reach.empty()) ||
		    slot >= resolved_buffers_out.size()) {
			return false;
		}
		const auto& source = bindings.buffer_sources[slot];
		const auto alignment =
		    resource.uniform_index == UINT32_MAX
		        ? graphics.StorageMinAlignment()
		        : std::max<vk::DeviceSize>(graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
		auto expected = resolved_buffers_out[slot];
		if (expected.buffer == stream_handle) {
			if (!allow_stream_remap || resource.written || source.address == 0 || source.size == 0) {
				return false;
			}
			const auto [obtained, offset] = buffer_cache.ObtainRange(
			    source.address, source.size, false, resource.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
			const auto aligned_offset = Common::AlignDown(offset, alignment);
			const auto adjustment     = offset - aligned_offset;
			if (adjustment >= 256 || source.size > limits.maxStorageBufferRange - adjustment) {
				return false;
			}
			expected                   = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset,
			                                                       source.size + adjustment};
			resolved_buffers_out[slot] = expected;
			const auto& layout         = program.bindings;
			if (slot / 4u + layout.memory_offset_dword < layout.ClipPlaneDword()) {
				const auto dword = layout.memory_offset_dword + slot / 4u;
				const auto shift = (slot % 4u) * 8u;
				shader_data_out[dword] =
				    (shader_data_out[dword] & ~(0xffu << shift)) | (static_cast<uint32_t>(adjustment) << shift);
			}
			if (layout.MemorySizeDword() + slot < shader_data_out.size()) {
				shader_data_out[layout.MemorySizeDword() + slot] =
				    static_cast<uint32_t>(source.size + adjustment);
			}
			if (resource.uniform_index != UINT32_MAX) {
				if (resource.uniform_index >= resolved_uniforms_out.size()) {
					return false;
				}
				auto uniform_view  = expected;
				uniform_view.range = std::min(std::min<vk::DeviceSize>(uniform_view.range,
				                                                         ShaderRecompiler::IR::UniformBufferBytes),
				                              vk::DeviceSize {limits.maxUniformBufferRange});
				resolved_uniforms_out[resource.uniform_index] = uniform_view;
			}
		}
		buffers_out.push_back({.address   = source.address,
		                       .size      = source.size,
		                       .alignment = alignment,
		                       .slot      = slot,
		                       .written   = resource.written,
		                       .formatted = resource.formatted,
		                       .expected  = expected});
	}

	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		const auto& binding  = bindings.images[i];
		const auto& desc     = bindings.template_stage != nullptr && i < bindings.template_stage->images.size()
		                           ? bindings.template_stage->images[i].desc
		                           : binding.desc;
		if (resource.heap || resource.table_capacity != 0u ||
		    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic || !binding.mip_views.empty() ||
		    resource.mip_count > 1u || desc.info.metadata.kind != ImageMetadataKind::None ||
		    desc.info.HasStencil()) {
			return false;
		}
		const bool storage = resource.written;
		if (binding.image_id) {
			const auto* image = texture_cache.m_slot_images.try_get(binding.image_id);
			if (image == nullptr || !image->registered || image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->info.IsDepth() || image->info.HasStencil() ||
			    image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    image->info.metadata.kind != ImageMetadataKind::None) {
				return false;
			}
			const auto expected_layout = storage ? vk::ImageLayout::eGeneral : image->ReadLayout();
			if (binding.layout != expected_layout) {
				return false;
			}
			for (const auto& prev: images_out) {
				if (prev.image_id == binding.image_id && prev.storage != storage) {
					return false;
				}
			}
			const auto& view = desc.view_info;
			images_out.push_back({.image_id        = binding.image_id,
			                      .image_version   = texture_cache.ImageVersion(binding.image_id),
			                      .data_addr       = desc.info.data.address,
			                      .data_size       = desc.info.data.size,
			                      .image_view      = binding.image_view,
			                      .expected_layout = expected_layout,
			                      .range           = {view.base_level, view.level_count, view.base_layer,
			                                          view.layer_count},
			                      .storage         = storage,
			                      .desc            = desc});
		} else {
			images_out.push_back({.data_addr       = desc.info.data.address,
			                      .data_size       = desc.info.data.size,
			                      .expected_layout = vk::ImageLayout::eGeneral});
		}
	}
	return true;
}

bool RenderExecutor::AppendStageToSet(const PreparedBindings& bindings, uint32_t stage_slot,
                                      std::span<const vk::DescriptorBufferInfo> resolved_buffers,
                                      std::span<const vk::DescriptorBufferInfo> resolved_uniforms,
                                      std::span<const uint32_t> resolved_shader_data, BoundSetSpec& set) {
	const auto& program            = bindings.runtime->module->info;
	const auto& snapshot           = *bindings.runtime->resources;
	const auto& descriptors_layout = program.bindings;
	std::array<uint32_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
	for (auto mask = descriptors_layout.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index       = std::countr_zero(mask);
		const auto kind        = static_cast<BindingKind>(index);
		const auto count       = descriptors_layout.descriptor_counts[index];
		const auto binding_num = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
		const auto vk_type     = NativeDescriptorType(descriptors_layout, kind);
		if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) != ShaderRecompiler::IR::ImageResourceClass::None) {
			const auto start                                            = static_cast<uint32_t>(set.image_infos.size());
			image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = start;
			set.image_infos.resize(start + count);
			set.writes_spec.push_back(
			    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
		} else {
			switch (kind) {
				case BindingKind::Buffers: {
					const auto start = static_cast<uint32_t>(set.buffer_infos.size());
					if (resolved_buffers.size() != count) return false;
					set.stage_buffers_info_offset[stage_slot] = start;
					set.stage_buffers_count[stage_slot]       = count;
					set.buffer_infos.insert(set.buffer_infos.end(), resolved_buffers.begin(), resolved_buffers.end());
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::UniformBuffers: {
					const auto start = static_cast<uint32_t>(set.buffer_infos.size());
					if (resolved_uniforms.size() != count) return false;
					const auto& limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
					std::vector<uint8_t> covered(count, 0u);
					for (const auto& resource: program.info.buffers) {
						if (resource.uniform_index == UINT32_MAX) continue;
						if (resource.descriptor_index == UINT32_MAX ||
						    resource.descriptor_index >= resolved_buffers.size() ||
						    resource.uniform_index >= count) {
							return false;
						}
						auto expected = resolved_buffers[resource.descriptor_index];
						if (expected.buffer != nullptr) {
							expected.range = std::min(
							    std::min<vk::DeviceSize>(expected.range, ShaderRecompiler::IR::UniformBufferBytes),
							    vk::DeviceSize {limits.maxUniformBufferRange});
						}
						if (resolved_uniforms[resource.uniform_index] != expected) {
							return false;
						}
						covered[resource.uniform_index] = 1u;
					}
					if (descriptors_layout.flattened_srt_uniform_index != UINT32_MAX) {
						if (descriptors_layout.flattened_srt_uniform_index >= count) return false;
						set.stage_srt_uniform_info_offset[stage_slot] =
						    start + descriptors_layout.flattened_srt_uniform_index;
						covered[descriptors_layout.flattened_srt_uniform_index] = 1u;
					}
					for (const auto& view: resolved_uniforms) {
						if (view.range == 0) return false;
					}
					for (const uint8_t ok: covered) {
						if (ok == 0u) return false;
					}
					set.stage_uniforms_info_offset[stage_slot] = start;
					set.stage_uniforms_count[stage_slot]       = count;
					set.buffer_infos.insert(set.buffer_infos.end(), resolved_uniforms.begin(), resolved_uniforms.end());
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::FlattenedSrt: {
					if (count != 1u || snapshot.flattened_srt.empty()) return false;
					const auto start                      = static_cast<uint32_t>(set.buffer_infos.size());
					set.stage_srt_words[stage_slot]       = snapshot.flattened_srt;
					set.stage_srt_uniform[stage_slot]     = descriptors_layout.flattened_srt_uniform;
					set.stage_srt_info_offset[stage_slot] = start;
					set.buffer_infos.push_back(bindings.flattened_srt);
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::ShaderData: {
					if (count != 1u || resolved_shader_data.empty()) return false;
					const auto start                              = static_cast<uint32_t>(set.buffer_infos.size());
					set.stage_shader_data_info_offset[stage_slot] = start;
					set.buffer_infos.push_back(bindings.shader_data_buffer);
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::MipStats: {
					if (count != 1u) return false;
					const auto  start                     = static_cast<uint32_t>(set.buffer_infos.size());
					const auto& counters                  = m_context.GetLodStats().CounterBuffer();
					set.stage_mip_stats_info_offset[stage_slot] = start;
					set.buffer_infos.push_back({counters.Handle(), 0, counters.Size()});
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::FaultBuffer: {
					if (count != 1u) return false;
					const auto  start                         = static_cast<uint32_t>(set.buffer_infos.size());
					const auto* fault                         = m_context.GetBufferCache().GetFaultBuffer();
					set.stage_fault_buffer_info_offset[stage_slot] = start;
					set.buffer_infos.push_back({fault->Handle(), 0, fault->Size()});
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::Samplers: {
					const auto start = static_cast<uint32_t>(set.image_infos.size());
					if (bindings.samplers.size() != count) return false;
					for (const auto sampler: bindings.samplers) {
						set.image_infos.push_back({sampler, nullptr, vk::ImageLayout::eUndefined});
					}
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
					break;
				}
				default: return false;
			}
		}
	}
	if (set.stage_srt_uniform_info_offset[stage_slot] != UINT32_MAX && set.stage_srt_words[stage_slot].empty()) {
		return false;
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		const auto  kind     = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
		const auto  start    = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] + resource.descriptor_index;
		if (start >= set.image_infos.size()) return false;
		set.image_infos[start] = MakeImageInfo(bindings.images[i], 0u);
	}
	return true;
}

void RenderExecutor::CommitBoundSet(CommandBuffer& buffer, vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                                    const BoundSetSpec& set,
                                    const std::array<std::span<const uint32_t>, 2>& stage_shader_data,
                                    const std::array<std::span<const uint32_t>, 2>& stage_srt_overrides,
                                    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>& stage_buffer_overrides,
                                    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>& stage_uniform_overrides) {
	if (set.writes_spec.empty()) {
		return;
	}
	auto&                                 buffer_cache = m_context.GetBufferCache();
	const auto&                           limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
	const auto                            stream = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
	std::vector<vk::DescriptorBufferInfo> local_buffers = set.buffer_infos;
	for (uint32_t slot = 0; slot < 2u; ++slot) {
		if (!stage_buffer_overrides[slot].empty() && set.stage_buffers_info_offset[slot] != UINT32_MAX) {
			std::ranges::copy(stage_buffer_overrides[slot],
			                  local_buffers.begin() + set.stage_buffers_info_offset[slot]);
		}
		if (!stage_uniform_overrides[slot].empty() && set.stage_uniforms_info_offset[slot] != UINT32_MAX) {
			std::ranges::copy(stage_uniform_overrides[slot],
			                  local_buffers.begin() + set.stage_uniforms_info_offset[slot]);
		}
		const std::span<const uint32_t> srt_words =
		    !stage_srt_overrides[slot].empty() ? stage_srt_overrides[slot] : std::span<const uint32_t> {set.stage_srt_words[slot]};
		if (!srt_words.empty()) {
			const auto bytes  = srt_words.size_bytes();
			const auto offset = buffer_cache.StreamUpload(srt_words.data(), bytes, 256);
			const vk::DescriptorBufferInfo srt_view {
			    stream, offset,
			    set.stage_srt_uniform[slot] ? std::min<vk::DeviceSize>(bytes, limits.maxUniformBufferRange) : bytes};
			if (set.stage_srt_info_offset[slot] != UINT32_MAX) {
				local_buffers[set.stage_srt_info_offset[slot]] = srt_view;
			}
			if (set.stage_srt_uniform_info_offset[slot] != UINT32_MAX) {
				auto uniform_view  = srt_view;
				uniform_view.range = std::min(
				    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
				    vk::DeviceSize {limits.maxUniformBufferRange});
				local_buffers[set.stage_srt_uniform_info_offset[slot]] = uniform_view;
			}
		}
		if (set.stage_shader_data_info_offset[slot] != UINT32_MAX) {
			const auto bytes  = stage_shader_data[slot].size_bytes();
			const auto offset = buffer_cache.StreamUpload(stage_shader_data[slot].data(), bytes, 256);
			local_buffers[set.stage_shader_data_info_offset[slot]] = {stream, offset, bytes};
		}
		if (set.stage_mip_stats_info_offset[slot] != UINT32_MAX) {
			const auto& counters                              = m_context.GetLodStats().CounterBuffer();
			local_buffers[set.stage_mip_stats_info_offset[slot]] = {counters.Handle(), 0, counters.Size()};
		}
		if (set.stage_fault_buffer_info_offset[slot] != UINT32_MAX) {
			const auto* fault                                    = buffer_cache.GetFaultBuffer();
			local_buffers[set.stage_fault_buffer_info_offset[slot]] = {fault->Handle(), 0, fault->Size()};
		}
	}
	std::vector<vk::WriteDescriptorSet> vk_writes;
	vk_writes.reserve(set.writes_spec.size());
	vk::DescriptorSet dst_set = nullptr;
	if (!set.uses_push_descriptors) {
		dst_set = m_context.GetDescriptorHeap().Commit(set.descriptor_set_layout);
	}
	for (const auto& spec: set.writes_spec) {
		vk::WriteDescriptorSet write {};
		write.dstSet          = dst_set;
		write.dstBinding      = spec.binding;
		write.descriptorCount = spec.count;
		write.descriptorType  = spec.type;
		if (spec.is_image) {
			write.pImageInfo = set.image_infos.data() + spec.offset;
		} else {
			write.pBufferInfo = local_buffers.data() + spec.offset;
		}
		vk_writes.push_back(write);
	}
	const auto vk_buffer = buffer.Handle();
	if (set.uses_push_descriptors) {
		vk_buffer.pushDescriptorSetKHR(bind_point, layout, set.set_index, static_cast<uint32_t>(vk_writes.size()),
		                               vk_writes.data());
	} else {
		m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(vk_writes.size()), vk_writes.data(),
		                                                    0, nullptr);
		vk_buffer.bindDescriptorSets(bind_point, layout, set.set_index, 1, &dst_set, 0, nullptr);
	}
}

namespace {

uint64_t CachedContextKey(uint64_t context_id, const HW::Context& hw, uint64_t& last_id, uint64_t& last_key) {
	if (context_id != 0 && context_id == last_id) {
		return last_key;
	}
	const auto key = DrawContextKey(hw);
	last_id        = context_id;
	last_key       = key;
	return key;
}

uint64_t CachedUserConfigKey(uint64_t ucfg_id, const HW::UserConfig& ucfg, uint64_t& last_id, uint64_t& last_key) {
	if (ucfg_id != 0 && ucfg_id == last_id) {
		return last_key;
	}
	const auto key = DrawUserConfigKey(ucfg);
	last_id        = ucfg_id;
	last_key       = key;
	return key;
}

uint64_t ComputeVertexLayoutHash(const ShaderVertexInputInfo& vertex_input) {
	std::array<uint32_t, 2 + 2 * ShaderVertexInputInfo::RES_MAX * 2> layout {};
	size_t                                                           count      = 0;
	const auto buffers    = std::clamp(vertex_input.buffers_num, 0, ShaderVertexInputInfo::RES_MAX);
	const auto attributes = std::clamp(vertex_input.resources_num, 0, ShaderVertexInputInfo::RES_MAX);
	layout[count++]       = static_cast<uint32_t>(buffers);
	layout[count++]       = static_cast<uint32_t>(attributes);
	for (int binding = 0; binding < buffers; binding++) {
		layout[count++] = vertex_input.buffers[binding].stride;
		layout[count++] = vertex_input.buffers[binding].fetch_index;
	}
	for (int attribute = 0; attribute < attributes; attribute++) {
		const auto binding = vertex_input.resources_dst[attribute].buffer_index;
		const auto base    = binding >= 0 && binding < buffers ? vertex_input.buffers[binding].addr : 0;
		layout[count++]    = static_cast<uint32_t>(vertex_input.resources[attribute].Base48() - base);
		layout[count++]    = static_cast<uint32_t>(binding);
	}
	const auto hash = XXH3_64bits(layout.data(), count * sizeof(uint32_t));
	return hash != 0 ? hash : 1u;
}

static void ObtainThinIndirectBuffers(BufferCache& buffer_cache, const DrawIndirectArgs& indirect, bool indexed,
                                      std::pair<Buffer*, uint64_t>& args_buffer,
                                      std::pair<Buffer*, uint64_t>& count_buffer) {
	if (indirect.address == 0) {
		return;
	}
	const auto size = static_cast<uint64_t>(indirect.count - 1u) * indirect.stride +
	                  (indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand));
	args_buffer = buffer_cache.ObtainRange(indirect.address, size, false);
	EXIT_IF((args_buffer.second & 3u) != 0);
	if (indirect.count_address != 0) {
		count_buffer = buffer_cache.ObtainRange(indirect.count_address, sizeof(uint32_t), false);
		EXIT_IF(count_buffer.first == nullptr || (count_buffer.second & 3u) != 0);
	}
}

static bool OcclusionFreeIndirect(const OcclusionQueries& occlusion, const DrawIndirectArgs& indirect, bool indexed) {
	if (indirect.address == 0) {
		return true;
	}
	const auto size = static_cast<uint64_t>(indirect.count - 1u) * indirect.stride +
	                  (indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand));
	if (occlusion.MayPrepareRead(indirect.address, size)) {
		return false;
	}
	return indirect.count_address == 0 || !occlusion.MayPrepareRead(indirect.count_address, sizeof(uint32_t));
}

}

void RenderExecutor::CommitThinDraw(
    CommandBuffer& buffer, BoundDrawEntry& bound, const RenderState& rendering, bool targets_acquired,
    const DrawCallInfo& draw, const PreparedVertexBuffers& vertex_bindings, vk::Buffer index_vk_buffer,
    vk::DeviceSize index_offset, vk::IndexType index_type, std::pair<Buffer*, uint64_t> args_buffer,
    std::pair<Buffer*, uint64_t> count_buffer, const DrawIndirectArgs& indirect,
    const std::array<std::span<const uint32_t>, 2>&                 stage_data_spans,
    const std::array<std::span<const uint32_t>, 2>&                 stage_srt_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>& stage_buffer_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>& stage_uniform_overrides, int32_t vertex_offset,
    uint32_t emit_instance) {
	const auto& ucfg = buffer.GetUserConfig();

	if (!targets_acquired) {
		CommitThinTargets(rendering, bound.target_count,
		                  std::span {bound.target_layouts.data(), bound.target_count},
		                  std::span {bound.target_access.data(), bound.target_count});
	}
	EmitBoundImagesAndBarriers(buffer, bound.images, bound.touched_tick);

	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& stage = bound.stage_push[s];
		if (!stage.uses_shader_data_buffer && stage.start != ShaderRecompiler::IR::PushData::NoStart) {
			std::ranges::copy(stage_data_spans[s], push_data.dwords.begin() + stage.start);
			has_push_data = true;
		}
	}

	m_context.GetOcclusionQueries().WriteForReaders();
	const auto vk_buffer = buffer.Handle();
	if (vertex_bindings.count != 0) {
		vk_buffer.bindVertexBuffers2(0, vertex_bindings.count, vertex_bindings.buffers.data(),
		                             vertex_bindings.offsets.data(), vertex_bindings.sizes.data(), nullptr);
	}
	for (uint32_t i = 0; i < bound.set_count; ++i) {
		CommitBoundSet(buffer, vk::PipelineBindPoint::eGraphics, bound.layout, bound.sets[i], stage_data_spans,
		               stage_srt_overrides, stage_buffer_overrides, stage_uniform_overrides);
	}
	if (index_vk_buffer != nullptr) {
		vk_buffer.bindIndexBuffer(index_vk_buffer, index_offset, index_type);
	}
	if (bound.has_object_id) {
		push_data.dwords[0] = ucfg.GetObjectId();
	}
	if (bound.has_ancillary) {
		push_data.dwords[ShaderRecompiler::IR::PushData::AncillaryDrawDword] = bound.ancillary_prim_type;
	}
	const auto draw_dwords =
	    ShaderRecompiler::IR::PushData::GraphicsDrawDwords(false, bound.has_object_id, bound.has_ancillary);
	if (has_push_data) {
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, sizeof(push_data), push_data.dwords.data());
	} else if (draw_dwords != 0) {
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, draw_dwords * sizeof(uint32_t),
		                        push_data.dwords.data());
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	UpdateGraphicsDynamicStateValues(buffer, dynamic_state, bound.indexed_viewports, m_draw_targets->depth,
	                                 rendering);
	dynamic_state.SetAttachmentFeedbackLoopAspects(bound.feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);
	dynamic_state.MoveGeneration();

	if (bound.shader_write_stages && !buffer.HasPendingShaderWrites()) {
		buffer.EndRendering();
		ShaderWriteHazardBarrier(vk_buffer, bound.shader_write_stages);
	}
	if (GpuBreadcrumbs::PerOperation()) {
		for (uint32_t s = 0; s < bound.stage_count; ++s) {
			const auto& module = *bound.modules[s];
			GpuBreadcrumbs::NoteProgram(
			    bound.ps_plain && module.info.stage == ShaderType::Pixel && module.plain ? *module.plain : module);
		}
	}
	buffer.BeginRendering(rendering);
	if (bound.last_use != nullptr) *bound.last_use = PipelineCache::UseClock();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, bound.pipeline);
	m_context.NoteFirstGuestCommand(false);

	if (args_buffer.first == nullptr) {
		EmitDrawPrimitives(ucfg, vk_buffer, draw, vertex_offset, emit_instance);
	} else {
		EmitIndirectDrawPrimitives(vk_buffer, draw.indexed, args_buffer, count_buffer, indirect.count,
		                           indirect.stride);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);
	if (bound.shader_write_stages) {
		buffer.DeferShaderWriteBarrier(bound.shader_write_stages);
		m_shader_write_queue    = m_guest_queue;
		m_shader_write_deferred = true;
	}
	OwnThin().current->m_served = true;
}

bool RenderExecutor::TryThinDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawIndexBufferSource& index_source, DrawOffsetSource offset_source,
                                 int32_t base_vertex, bool primitive_restart_enable,
                                 const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return false;
	}
	const auto& ucfg = buffer.GetUserConfig();
	const auto& hw   = buffer.GetRegisters();
	const auto& sh   = buffer.GetShaders();
	const auto& vs   = sh.GetVs();
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch || vs.ls_regs.data_addr != 0 ||
	    vs.hs_regs.data_addr != 0 ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return false;
	}
	const auto ctx_key  = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
	const auto ucfg_key = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id, thin.last_user_config_key);
	op->m_draw_key      = Thin::MakeBoundDrawKey(sh, ShaderMapGeneration(), ctx_key, ucfg_key,
	                                             static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed,
	                                             index_source.guest_element_size, primitive_restart_enable,
	                                             static_cast<uint32_t>(offset_source), indirect.address != 0,
	                                             indirect.offsets);
	const auto frame = m_context.FrameNumber();
	const auto found = thin.draw_table.find(op->m_draw_key);
	if (found == thin.draw_table.end() || frame < found->second.learned ||
	    frame - found->second.learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_bound_draw = true;
		return false;
	}
	auto&      bound = found->second;
	const auto& vp   = hw.GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left || vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    !bound.vertex_writes) {
		op->m_served = true;
		return true;
	}
	if (m_context.GetOcclusionQueries().Counting()) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	for (const auto& vr: bound.vertex_ranges) {
		if (occlusion.MayPrepareRead(vr.base_address, vr.size)) {
			return false;
		}
	}
	if (draw.indexed && index_source.size != 0 &&
	    occlusion.MayPrepareRead(index_source.address, index_source.size)) {
		return false;
	}
	if (!OcclusionFreeIndirect(occlusion, indirect, draw.indexed)) {
		return false;
	}
	if (!ValidateBoundStageResources(bound.reads, bound.buffers, bound.images, bound.image_set_epoch)) {
		op->m_learning_bound_draw = true;
		return false;
	}

	auto& buffer_cache = m_context.GetBufferCache();
	std::array<vk::Buffer, 16>     range_buffers {};
	std::array<vk::DeviceSize, 16> range_offsets {};
	if (bound.vertex_ranges.size() > range_buffers.size()) {
		return false;
	}
	for (size_t i = 0; i < bound.vertex_ranges.size(); ++i) {
		const auto& vr               = bound.vertex_ranges[i];
		const auto [buf_ptr, offset] = buffer_cache.ObtainRange(vr.base_address, vr.size, false);
		range_buffers[i]             = buf_ptr->Handle();
		range_offsets[i]             = offset;
	}
	PreparedVertexBuffers vertex_bindings {};
	vertex_bindings.count  = bound.vertex_count;
	vk::Buffer null_buffer = nullptr;
	for (uint32_t i = 0; i < bound.vertex_count; ++i) {
		const auto& vb = bound.vertex_bindings[i];
		if (vb.range_index == UINT32_MAX) {
			if (null_buffer == nullptr) {
				null_buffer = buffer_cache.GetNullBuffer().Handle();
			}
			vertex_bindings.buffers[i] = null_buffer;
			vertex_bindings.offsets[i] = 0;
			vertex_bindings.sizes[i]   = 0;
		} else {
			vertex_bindings.buffers[i] = range_buffers[vb.range_index];
			vertex_bindings.offsets[i] = range_offsets[vb.range_index] + vb.offset_delta;
			vertex_bindings.sizes[i]   = vb.bound_size;
		}
	}

	vk::Buffer     index_vk_buffer = nullptr;
	vk::DeviceSize index_offset    = 0;
	vk::IndexType  index_type      = vk::IndexType::eUint16;
	if (draw.indexed && index_source.size != 0) {
		index_type                   = index_source.guest_element_size == 4 ? vk::IndexType::eUint32
		                                                                    : vk::IndexType::eUint16;
		const auto [buf_ptr, offset] = buffer_cache.ObtainRange(index_source.address, index_source.size, false);
		index_vk_buffer              = buf_ptr->Handle();
		index_offset                 = offset;
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	ObtainThinIndirectBuffers(buffer_cache, indirect, draw.indexed, args_buffer, count_buffer);

	std::array<std::vector<uint32_t>, 2>     local_shader_data;
	std::array<std::span<const uint32_t>, 2> stage_data_spans {};
	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& stage    = bound.stage_push[s];
		local_shader_data[s] = stage.shader_data;
		if (stage.clip_plane_dwords != 0) {
			const auto& planes = hw.GetUserClipPlanes();
			std::copy_n(planes.begin(), stage.clip_plane_dwords,
			            local_shader_data[s].begin() + stage.clip_plane_dword);
		}
		stage_data_spans[s] = local_shader_data[s];
	}

	const int32_t  vertex_offset = offset_source == DrawOffsetSource::IndirectArgs
	                                   ? 0
	                                   : static_cast<int32_t>(ucfg.GetIndexOffset()) + base_vertex;
	const uint32_t emit_instance = 0u;
	std::array<uint32_t, 32> bound_image_ids {};
	uint32_t                 bound_image_count = 0;
	if (bound.images.size() > bound_image_ids.size()) {
		return false;
	}
	for (const auto& img: bound.images) {
		if (img.image_id) {
			bound_image_ids[bound_image_count++] = img.image_id.index;
		}
	}
	if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto& buf: bound.buffers) {
		if (buf.written && buf.address != 0 && buf.size != 0 && texture_cache.CoversMeta(buf.address, buf.size)) {
			op->m_learning_bound_draw = true;
			return false;
		}
	}
	for (const auto& buf: bound.buffers) {
		if (buf.written && buf.address != 0 && buf.size != 0) {
			texture_cache.InvalidateMemoryFromGPU(buf.address, buf.size);
		}
	}
	RenderState live_rendering {};
	bool        targets_acquired = false;
	if (!PrepareThinTargets(buffer, bound.mrt_mask, bound.ps_active, bound.rendering, bound.target_count,
	                        bound.color_count, std::span {bound.target_images.data(), bound.target_count},
	                        std::span {bound.target_serials.data(), bound.target_count},
	                        std::span {bound_image_ids.data(), bound_image_count}, live_rendering,
	                        targets_acquired)) {
		op->m_learning_bound_draw = true;
		return false;
	}
	CommitThinDraw(buffer, bound, live_rendering, targets_acquired, draw, vertex_bindings, index_vk_buffer,
	               index_offset, index_type, args_buffer, count_buffer, indirect, stage_data_spans, {}, {}, {},
	               vertex_offset, emit_instance);
	return true;
}

bool RenderExecutor::TryThinResolvedDraw(CommandBuffer& buffer, const DrawCallInfo& draw, const DrawRenderState& state,
                                         const DrawIndexBufferSource& index_source, DrawOffsetSource offset_source,
                                         int32_t base_vertex, bool primitive_restart_enable,
                                         const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr || m_draw_resource_key == 0 || m_resolved_reads == nullptr ||
	    m_resolved_reads->MayHaveReadGpuWrites() || m_resolved_reads->ReadAroundGpuWrites() ||
	    m_resolved_reads->HasDescriptorRefresh()) {
		return false;
	}
	const auto vertex_stages = state.VertexStages();
	if (vertex_stages.size() != 1u || state.ps_input_info.target_packed_blend_mask != 0u) {
		return false;
	}
	const auto& ucfg = buffer.GetUserConfig();
	const auto& hw   = buffer.GetRegisters();
	const auto& sh   = buffer.GetShaders();
	const auto& vs   = sh.GetVs();
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch || vs.ls_regs.data_addr != 0 ||
	    vs.hs_regs.data_addr != 0 ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return false;
	}
	const auto ctx_key            = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
	const auto ucfg_key           = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id,
	                                                    thin.last_user_config_key);
	const auto vertex_layout_hash = ComputeVertexLayoutHash(state.vertex_info[0]);
	op->m_resolved_draw_key       = Thin::MakeResolvedDrawKey(
        m_draw_resource_key, ctx_key, ucfg_key, vertex_layout_hash, static_cast<uint32_t>(ucfg.GetPrimType()),
        draw.indexed, index_source.guest_element_size, primitive_restart_enable,
        static_cast<uint32_t>(offset_source), state.ps_active, indirect.address != 0, indirect.offsets);
	const auto frame = m_context.FrameNumber();
	const auto found = thin.resolved_draw_table.find(op->m_resolved_draw_key);
	if (found == thin.resolved_draw_table.end() || frame < found->second.learned ||
	    frame - found->second.learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	auto&      bound = found->second;
	const auto& vp   = hw.GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left || vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    !bound.vertex_writes) {
		op->m_served = true;
		return true;
	}
	const auto& vs_info = state.vertex_info[0];
	if (m_context.GetOcclusionQueries().Counting() || bound.ps_active != state.ps_active ||
	    bound.stage_count != (state.ps_active ? 2u : 1u) || bound.modules[0] != vs_info.stage.module ||
	    (bound.ps_active && bound.modules[1] != state.ps_input_info.stage.module) ||
	    bound.vertex_count != static_cast<uint32_t>(vs_info.buffers_num) ||
	    (indirect.address != 0 && (!vs_info.indirect_draw || vs_info.indirect_offsets != indirect.offsets))) {
		return false;
	}
	if (!ValidateBoundImages(bound.images, bound.image_set_epoch, false) ||
	    !ValidateBoundImages(bound.images, bound.image_set_epoch, true)) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	if (VertexBuffersMayReadOcclusion(vs_info)) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	if (draw.indexed && index_source.size != 0 &&
	    occlusion.MayPrepareRead(index_source.address, index_source.size)) {
		return false;
	}
	if (!OcclusionFreeIndirect(occlusion, indirect, draw.indexed)) {
		return false;
	}

	if (bound.uses_dma) {
		std::array<const ShaderStageRuntime*, 2> dma_stages {};
		uint32_t                                 dma_count = 0;
		for (uint32_t s = 0; s < bound.stage_count; ++s) {
			const auto& runtime = s == 0 ? vs_info.stage : state.ps_input_info.stage;
			if (runtime.module->info.info.uses_dma) {
				m_context.CacheDmaBases(runtime);
				dma_stages[dma_count++] = &runtime;
			}
		}
		if (dma_count != 0) {
			m_context.PrepareShaderBda(std::span {dma_stages.data(), dma_count}, bound.bda_writes);
		}
	} else if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}

	auto&                                                 buffer_cache = m_context.GetBufferCache();
	std::array<std::vector<uint32_t>, 2>                  local_shader_data;
	std::array<std::span<const uint32_t>, 2>              stage_data_spans {};
	std::array<std::span<const uint32_t>, 2>              stage_srt_overrides {};
	std::array<std::vector<vk::DescriptorBufferInfo>, 2>  stage_buffers;
	std::array<std::vector<vk::DescriptorBufferInfo>, 2>  stage_uniforms;
	std::array<std::span<const vk::DescriptorBufferInfo>, 2> stage_buffer_overrides {};
	std::array<std::span<const vk::DescriptorBufferInfo>, 2> stage_uniform_overrides {};
	std::vector<std::pair<uint64_t, uint64_t>>            written_ranges;
	const auto                                            draw_words =
	    ShaderDrawWords::Of(state.ps_active ? &state.ps_input_info : nullptr, &vs_info);

	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& runtime  = s == 0 ? vs_info.stage : state.ps_input_info.stage;
		const auto& program  = runtime.module->info;
		const auto& snapshot = *runtime.resources;
		const auto& layout   = program.bindings;
		if (!snapshot.gpu_flat_loads.empty()) {
			return false;
		}
		if ((layout.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt))) != 0 &&
		    snapshot.flattened_srt.empty()) {
			return false;
		}
		stage_srt_overrides[s] = snapshot.flattened_srt;
		if (!PrepareThinStageResources(runtime, hw.GetUserClipPlanes(), bound.stage_push[s].clip_plane_dwords,
		                               bound.stage_push[s].clip_plane_dword, draw_words, {}, local_shader_data[s],
		                               stage_buffers[s], stage_uniforms[s], written_ranges) ||
		    local_shader_data[s].size() != bound.stage_push[s].shader_data.size()) {
			return false;
		}
		stage_data_spans[s] = local_shader_data[s];
		const uint32_t target_set =
		    bound.set_count == 2u && program.stage == ShaderType::Pixel ? 1u : 0u;
		const auto& set = bound.sets[target_set];
		if (set.stage_buffers_info_offset[s] != UINT32_MAX &&
		    stage_buffers[s].size() != set.stage_buffers_count[s]) {
			return false;
		}
		if (set.stage_uniforms_info_offset[s] != UINT32_MAX &&
		    stage_uniforms[s].size() != set.stage_uniforms_count[s]) {
			return false;
		}
		stage_buffer_overrides[s]  = stage_buffers[s];
		stage_uniform_overrides[s] = stage_uniforms[s];
	}

	PreparedVertexBuffers vertex_bindings {};
	AcquireDrawVertexBuffers(buffer, vs_info, vertex_bindings);

	vk::Buffer     index_vk_buffer = nullptr;
	vk::DeviceSize index_offset    = 0;
	vk::IndexType  index_type      = vk::IndexType::eUint16;
	if (draw.indexed && index_source.size != 0) {
		index_type                   = index_source.guest_element_size == 4 ? vk::IndexType::eUint32
		                                                                    : vk::IndexType::eUint16;
		const auto [buf_ptr, offset] = buffer_cache.ObtainRange(index_source.address, index_source.size, false);
		index_vk_buffer              = buf_ptr->Handle();
		index_offset                 = offset;
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	ObtainThinIndirectBuffers(buffer_cache, indirect, draw.indexed, args_buffer, count_buffer);

	const int32_t  vertex_offset = offset_source == DrawOffsetSource::IndirectArgs
	                                   ? 0
	                                   : static_cast<int32_t>(ucfg.GetIndexOffset()) + base_vertex;
	const uint32_t emit_instance = 0u;
	std::array<uint32_t, 32> bound_image_ids {};
	uint32_t                 bound_image_count = 0;
	if (bound.images.size() > bound_image_ids.size()) {
		return false;
	}
	for (const auto& img: bound.images) {
		if (img.image_id) {
			bound_image_ids[bound_image_count++] = img.image_id.index;
		}
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto& [addr, sz]: written_ranges) {
		if (texture_cache.CoversMeta(addr, sz)) {
			op->m_learning_resolved_draw = true;
			return false;
		}
	}
	for (const auto& [addr, sz]: written_ranges) {
		texture_cache.InvalidateMemoryFromGPU(addr, sz);
	}
	RenderState live_rendering {};
	bool        targets_acquired = false;
	if (!PrepareThinTargets(buffer, bound.mrt_mask, bound.ps_active, bound.rendering, bound.target_count,
	                        bound.color_count, std::span {bound.target_images.data(), bound.target_count},
	                        std::span {bound.target_serials.data(), bound.target_count},
	                        std::span {bound_image_ids.data(), bound_image_count}, live_rendering,
	                        targets_acquired)) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	CommitThinDraw(buffer, bound, live_rendering, targets_acquired, draw, vertex_bindings, index_vk_buffer,
	               index_offset, index_type, args_buffer, count_buffer, indirect, stage_data_spans,
	               stage_srt_overrides, stage_buffer_overrides, stage_uniform_overrides, vertex_offset, emit_instance);
	return true;
}

void RenderExecutor::LearnThinDraw(CommandBuffer& buffer, const DrawCallInfo& draw, const DrawRenderState& state,
                                   const DrawIndexBufferSource& index_source, std::span<PreparedBindings* const> stages,
                                   PipelineCache::Pipeline& pipeline, const PreparedVertexBuffers& vertex_bindings,
                                   const RenderState& rendering, vk::ImageAspectFlags feedback_aspects,
                                   vk::PipelineStageFlags shader_write_stages, Thin::RefusalMask draw_refusals,
                                   const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	const bool learn_bound    = std::exchange(op->m_learning_bound_draw, false);
	const bool learn_resolved = std::exchange(op->m_learning_resolved_draw, false);
	if (!learn_bound && !learn_resolved) {
		return;
	}
	const auto vertex_stages = state.VertexStages();
	if (vertex_stages.size() != 1u || stages.size() > 2u || index_source.host_data != nullptr ||
	    feedback_aspects != vk::ImageAspectFlags {} || state.ps_input_info.target_packed_blend_mask != 0u ||
	    m_context.GetOcclusionQueries().Counting()) {
		return;
	}
	if (pipeline.uses_image_heap || pipeline.uses_runtime_tables || pipeline.native_bindings ||
	    pipeline.pipeline == nullptr || (!pipeline.uses_push_descriptors && pipeline.descriptor_set_layout == nullptr)) {
		return;
	}
	if (m_resolved_reads == nullptr || m_resolved_reads->Failed() || m_resolved_reads->MayHaveReadGpuWrites() ||
	    m_resolved_reads->ReadAroundGpuWrites() || m_resolved_reads->HasDescriptorRefresh() ||
	    m_resolved_reads->WordCount() > 1024u) {
		return;
	}
	const auto& ucfg = buffer.GetUserConfig();
	const auto& vs   = buffer.GetShaders().GetVs();
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch || vs.ls_regs.data_addr != 0 ||
	    vs.hs_regs.data_addr != 0 ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return;
	}
	const Thin::RefusalMask allowed_draw_mask =
	    Thin::Bit(Thin::Refusal::VertexBuffers) | Thin::Bit(Thin::Refusal::IndexBuffer) |
	    Thin::Bit(Thin::Refusal::Targets) | Thin::Bit(Thin::Refusal::IndirectArgs);
	if ((draw_refusals & ~allowed_draw_mask) != 0) {
		return;
	}
	bool uses_dma        = false;
	bool bda_writes      = false;
	bool uses_hack_marks = false;
	for (const auto* prepared: stages) {
		const auto& runtime = *prepared->runtime;
		const auto& program = runtime.module->info;
		auto        facts   = Thin::DescribeProgram(program, *runtime.resources, runtime.module->specialization);
		facts.gpu_flat_loads =
		    facts.gpu_flat_loads ||
		    (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
		     !prepared->flattened_srt_known);
		Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
		facts.lds_storage = prepared->shared_memory.buffer != nullptr;
		if (!Thin::CanServeBoundDraw(facts) || !program.info.indexed_buffer_reads.empty() ||
		    prepared->images.size() != program.info.images.size() || prepared->images.size() > 32u ||
		    !prepared->table_images.empty() || !prepared->runtime_table_images.empty()) {
			return;
		}
		uses_dma |= program.info.uses_dma;
		bda_writes |= program.has_address_writes;
		uses_hack_marks |=
		    !program.info.uses_dma &&
		    (program.bindings.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer))) != 0;
	}

	BoundDrawEntry bound;
	bound.uses_dma        = uses_dma;
	bound.bda_writes      = bda_writes;
	bound.uses_hack_marks = uses_hack_marks;
	if (!CaptureThinTargets(rendering, bound.target_count, bound.color_count, bound.target_images,
	                        bound.target_serials, bound.target_layouts, bound.target_access)) {
		return;
	}
	if (bound.target_count > 1u + RENDER_COLOR_ATTACHMENTS_MAX) {
		return;
	}

	const auto& vs_info = state.vertex_info[0];
	if (vertex_bindings.count != static_cast<uint32_t>(vs_info.buffers_num)) {
		return;
	}
	bound.vertex_count = vertex_bindings.count;
	struct RangeWork {
		uint64_t addr;
		uint64_t end;
	};
	std::array<RangeWork, PreparedVertexBuffers::MaxBuffers> work_ranges {};
	uint32_t                                                 work_count = 0;
	for (uint32_t i = 0; i < bound.vertex_count; ++i) {
		if (vertex_bindings.sizes[i] == 0) {
			continue;
		}
		const uint64_t addr = vs_info.buffers[i].addr;
		const uint64_t size = vertex_bindings.sizes[i];
		if (addr == 0 || size > UINT64_MAX - addr) {
			return;
		}
		work_ranges[work_count++] = {addr, addr + size};
	}
	std::sort(work_ranges.begin(), work_ranges.begin() + work_count,
	          [](const RangeWork& a, const RangeWork& b) { return a.addr < b.addr; });
	uint32_t merged_count = 0;
	for (uint32_t i = 0; i < work_count; ++i) {
		const auto& r = work_ranges[i];
		if (merged_count != 0 && work_ranges[merged_count - 1].end >= r.addr) {
			work_ranges[merged_count - 1].end = std::max(work_ranges[merged_count - 1].end, r.end);
		} else {
			work_ranges[merged_count++] = r;
		}
	}
	if (merged_count > 16u) {
		return;
	}
	bound.vertex_ranges.reserve(merged_count);
	for (uint32_t i = 0; i < merged_count; ++i) {
		const auto clamped = Libs::LibKernel::Memory::ClampRangeSize(work_ranges[i].addr,
		                                                            work_ranges[i].end - work_ranges[i].addr);
		if (clamped == 0) {
			return;
		}
		bound.vertex_ranges.push_back({work_ranges[i].addr, clamped});
	}
	for (uint32_t i = 0; i < bound.vertex_count; ++i) {
		if (vertex_bindings.sizes[i] == 0) {
			bound.vertex_bindings[i] = {};
			continue;
		}
		const uint64_t addr = vs_info.buffers[i].addr;
		uint32_t       idx  = UINT32_MAX;
		for (uint32_t r = 0; r < bound.vertex_ranges.size(); ++r) {
			const auto& vr = bound.vertex_ranges[r];
			if (addr >= vr.base_address && addr < vr.base_address + vr.size) {
				idx = r;
				break;
			}
		}
		if (idx == UINT32_MAX) {
			return;
		}
		bound.vertex_bindings[i] = {.range_index  = idx,
		                            .offset_delta = addr - bound.vertex_ranges[idx].base_address,
		                            .bound_size   = vertex_bindings.sizes[i]};
	}

	auto&       texture_cache = m_context.GetTextureCache();
	bound.learned             = m_context.FrameNumber();
	bound.pipeline            = pipeline.pipeline;
	bound.last_use            = &pipeline.last_use;
	bound.layout              = pipeline.pipeline_layout;
	bound.push_stages         = pipeline.push_stages;
	bound.mrt_mask            = state.mrt_mask;
	bound.ps_active           = state.ps_active;
	bound.ps_plain            = state.ps_plain;
	const auto& outputs       = vs_info.stage.module->info.info.outputs;
	bound.indexed_viewports   = std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
        return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
    });
	bound.has_object_id = state.ps_active && state.ps_input_info.object_primitive_id;
	bound.has_ancillary = state.ps_active && state.ps_input_info.ps_ancillary;
	if (bound.has_ancillary) {
		bound.ancillary_prim_type = AncillaryPrimitiveType(ucfg, state, false);
	}
	bound.vertex_writes       = HasShaderBufferWrites(vs_info.stage);
	bound.shader_write_stages = shader_write_stages;
	bound.reads               = *m_resolved_reads;
	bound.image_set_epoch     = texture_cache.ImageSetEpoch();
	bound.touched_tick        = texture_cache.m_gc_tick;
	bound.rendering           = rendering;
	bound.feedback_aspects    = feedback_aspects;
	bound.stage_count         = static_cast<uint32_t>(stages.size());

	if (!pipeline.split_sets) {
		bound.set_count                    = 1u;
		bound.sets[0].set_index            = 0u;
		bound.sets[0].uses_push_descriptors = pipeline.uses_push_descriptors;
		bound.sets[0].descriptor_set_layout = pipeline.descriptor_set_layout;
	} else {
		bound.set_count                    = 2u;
		bound.sets[0].set_index            = PreRasterizationDescriptorSet;
		bound.sets[0].uses_push_descriptors = pipeline.uses_push_descriptors;
		bound.sets[0].descriptor_set_layout = pipeline.descriptor_set_layout;
		bound.sets[1].set_index            = FragmentDescriptorSet;
		bound.sets[1].uses_push_descriptors = false;
		bound.sets[1].descriptor_set_layout = pipeline.fragment_set_layout;
	}

	for (uint32_t s = 0; s < stages.size(); ++s) {
		const auto& prepared = *stages[s];
		const auto& program  = prepared.runtime->module->info;
		bound.modules[s]     = prepared.runtime->module;
		std::vector<uint32_t>                 resolved_shader_data;
		std::vector<vk::DescriptorBufferInfo> resolved_buffers;
		std::vector<vk::DescriptorBufferInfo> resolved_uniforms;
		if (!CaptureStageResources(prepared, bound.buffers, bound.images, resolved_shader_data,
		                           resolved_buffers, resolved_uniforms, true)) {
			return;
		}
		if (!Thin::MakeBoundDrawStagePush(program, resolved_shader_data, bound.stage_push[s])) {
			return;
		}
		const uint32_t target_set =
		    pipeline.split_sets && program.stage == ShaderType::Pixel ? 1u : 0u;
		const uint32_t stage_slot = s;
		if (!AppendStageToSet(prepared, stage_slot, resolved_buffers, resolved_uniforms,
		                      resolved_shader_data, bound.sets[target_set])) {
			return;
		}
	}
	for (uint32_t i = 0; i < bound.set_count; ++i) {
		if (!bound.sets[i].writes_spec.empty() && !bound.sets[i].uses_push_descriptors &&
		    bound.sets[i].descriptor_set_layout == nullptr) {
			return;
		}
	}

	const bool store_resolved = learn_resolved && m_draw_resource_key != 0 &&
	                            m_draw_resource_key == op->m_resolved_draw_key.resource_key;
	if (learn_bound && !bound.uses_dma) {
		if (thin.draw_table.size() >= BoundDrawEntry::MaxEntries && !thin.draw_table.contains(op->m_draw_key)) {
			thin.draw_table.clear();
		}
		if (store_resolved) {
			thin.draw_table.insert_or_assign(op->m_draw_key, bound);
		} else {
			thin.draw_table.insert_or_assign(op->m_draw_key, std::move(bound));
		}
	}
	if (store_resolved) {
		if (thin.resolved_draw_table.size() >= BoundDrawEntry::MaxEntries &&
		    !thin.resolved_draw_table.contains(op->m_resolved_draw_key)) {
			thin.resolved_draw_table.clear();
		}
		thin.resolved_draw_table.insert_or_assign(op->m_resolved_draw_key, std::move(bound));
	}
}

void RenderExecutor::NoteThinRefused(Thin::Refusal refusal, bool remember) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	op->m_refusals = Thin::Bit(refusal);
	if (remember && op->m_learning) {
		thin.table.Learn(op->m_key, {.refusals = op->m_refusals, .learned = m_context.FrameNumber()});
	}
	op->m_learning                   = false;
	op->m_learning_bound             = false;
	op->m_learning_resolved_dispatch = false;
	op->m_learning_bound_draw        = false;
	op->m_learning_resolved_draw     = false;
}

void RenderExecutor::ClassifyThinDraw(std::span<PreparedBindings* const> stages, const PipelineCache::Pipeline& pipeline,
                                      Thin::RefusalMask draw_refusals) {
	auto* op = OwnThin().current;
	if (op == nullptr) {
		return;
	}
	const uint32_t    no_threads[3] {};
	Thin::RefusalMask refusals = draw_refusals;
	for (const auto* prepared: stages) {
		const auto& runtime  = *prepared->runtime;
		const auto& program  = runtime.module->info;
		auto        facts    = Thin::DescribeProgram(program, *runtime.resources, runtime.module->specialization);
		facts.gpu_flat_loads =
		    facts.gpu_flat_loads ||
		    (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
		     !prepared->flattened_srt_known);
		Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
		facts.lds_storage    = prepared->shared_memory.buffer != nullptr;
		facts.indirect_args_on_cpu = op->m_kind == Thin::OperationKind::IndirectDraw;
		Thin::PushPlan plan;
		facts.push_layout = ThinPushLayout(program, runtime.resources->user_data, no_threads, prepared->shader_data, 0u, plan);
		refusals |= Thin::Classify(facts);
	}
	op->m_refusals = refusals;
}

}
