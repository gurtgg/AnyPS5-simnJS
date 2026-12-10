#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/emulatorConfig.h"
#include "common/hackNotice.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/renderer/cache/guestHostView.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/renderer/urgentWait.h"
#include "graphics/host_gpu/trackerTrace.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/RecordReach.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <atomic>
#include <span>
#include <string>
#include <bit>
#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <shared_mutex>
#include <mutex>
#include <cstdio>

namespace Libs::Graphics {

namespace {

constexpr uint64_t VsharpBaseReach = uint64_t {32} << 20u;

std::pair<const char*, const char*> DescribeBdaFullSync(BdaFullSyncReason reason) {
	switch (reason) {
		case BdaFullSyncReason::DirectRequest: return {"direct", "direct-request"};
		case BdaFullSyncReason::NativeRayQuery: return {"ray-query", "native-ray-query"};
		case BdaFullSyncReason::ShaderReachUnproven: return {"shader", "shader-reach-unproven"};
		case BdaFullSyncReason::RayQueryHeuristic: return {"shader", "ray-query-heuristic"};
		case BdaFullSyncReason::RecordReachUnproven: return {"shader", "record-reach-unproven"};
		case BdaFullSyncReason::RayQueryReachUnproven: return {"shader", "ray-query-reach-unproven"};
		case BdaFullSyncReason::MissingUserData: return {"shader", "missing-user-data"};
		case BdaFullSyncReason::UnmappedTable: return {"shader", "unmapped-table"};
		case BdaFullSyncReason::GpuWrittenTable: return {"shader", "gpu-written-table"};
		case BdaFullSyncReason::UnregisteredBvh: return {"shader", "unregistered-bvh"};
		case BdaFullSyncReason::InvalidRecordTable: return {"shader", "invalid-record-table"};
		case BdaFullSyncReason::RecordTableLimit: return {"shader", "record-table-limit"};
	}
	return {"unknown", "unknown"};
}

}

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this),
      m_command_scheduler(*this, graphics,
                          (Config::GpuPipelineStages() & Config::GPU_PIPELINE_RECORDING) != 0),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()),
      m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache, this),
      m_texture_cache(graphics, m_command_scheduler, m_page_manager, m_buffer_cache),
      m_image_heap(*this), m_pipeline_cache(graphics, &m_image_heap, shader_store) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
#if defined(ANYPS5_KYTY_TRACKER_TRACE)
	TrackerTrace::SetRoleQuery([]() -> uint32_t {
		return (GuestGpu::IsGpuThread() ? 1u : 0u) | (GuestGpu::IsCommandProcessorThread() ? 2u : 0u) |
		       (Common::Thread::IsMainThread() ? 4u : 0u);
	});
#endif
	m_ray_tracing = std::make_unique<RayTracing>(*this);
#if defined(ANYPS5_KYTY)
	m_pipeline_cache.SetRenderContext(this);
#endif
	Common::FrameProfile::Configure();
	if (Common::FrameProfile::GpuEvery() != 0) {
		m_frame_gpu_timer = FrameGpuTimer::Create(graphics, m_command_scheduler.GetMasterSemaphore());
		m_command_scheduler.SetFrameTimer(m_frame_gpu_timer.get());
		Common::FrameProfile::SetGpuTimer(m_frame_gpu_timer.get());
	}
}

void RenderContext::ProfileFlip() noexcept {
	using Common::FrameProfile::Gauge;
	if (m_graphics.CanReportMemoryUsage()) {
		const auto local = m_graphics.GetLocalMemoryUsage();
		Common::FrameProfile::SetGauge(Gauge::VramUsageMib, local.usage >> 20u);
		Common::FrameProfile::SetGauge(Gauge::VramBudgetMib, local.budget >> 20u);
	}
	if (auto* mirror = m_buffer_cache.GetGuestMirror(); mirror != nullptr) {
		Common::FrameProfile::SetGauge(Gauge::MirrorResidentMib, mirror->BoundBytes() >> 20u);
	}
	Common::FrameProfile::SetGauge(Gauge::Pipelines, m_pipeline_cache.LivePipelines());
	const auto ending = Common::FrameProfile::OpenFrame();
	const auto slot   = m_frame_gpu_timer != nullptr ? m_frame_gpu_timer->OnFlip(ending, Common::FrameProfile::GpuEvery()) : -1;
	Common::FrameProfile::EndFrame(slot);
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
	Common::FrameProfile::Stop();
}

void RenderContext::NoteFirstGuestCommand(bool compute) {
	const uint8_t bit = compute ? 2 : 1;
	if ((m_first_guest_commands.load(std::memory_order_relaxed) & bit) != 0 ||
	    (m_first_guest_commands.fetch_or(bit, std::memory_order_relaxed) & bit) != 0) return;
	if (!compute) GraphicsDefects::NoteDrawing();
	const auto now = std::chrono::steady_clock::now().time_since_epoch();
	std::fprintf(stderr, "[kyty-startup] first_%s monotonic_ns=%lld\n", compute ? "dispatch" : "draw",
	             static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()));
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

bool RenderContext::ShutdownGpu(bool closing_process) {
	if (closing_process) {
		Common::FrameProfile::Stop();
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		const auto defer = [this](const char* reason) {
			m_pipeline_cache.FlushManifestRecording();
			m_pipeline_cache.Save();
			std::fprintf(stderr, "[kyty] GPU shutdown: %s did not drain within the 2 s shutdown budget; leaving the GPU running until process exit\n",
			             reason);
			std::fflush(stderr);
			return false;
		};
		if (!CloseGuestMemory(deadline)) return defer("guest memory calls");
		if (m_gpu == nullptr) return true;
		m_pipeline_cache.CancelCompileWaitsForShutdown();
		if (!m_gpu->DrainSubmissionsForShutdown(deadline)) return defer("queued GPU submissions");
		const auto drain_completions = [this, deadline] {
			m_gpu->SendCommand([this] {
				if (m_command_scheduler.Active()) m_command_scheduler.Finish();
			});
			return m_gpu->WaitForIdleUntil(deadline) &&
			       m_command_scheduler.DrainPriorityOperationsUntil(deadline);
		};
		if (!drain_completions()) return defer("GPU completions");
		{
			std::unique_lock faults(m_fault_mutex, std::defer_lock);
			if (!faults.try_lock_until(deadline)) return defer("guest page faults");
			m_faults_closed.store(true, std::memory_order_release);
		}
		if (!drain_completions()) return defer("GPU completions from the final page faults");
		if (!m_pipeline_cache.StopCompileWorkersUntil(deadline)) return defer("shader compile workers");
	}
	if (m_gpu == nullptr) return true;
	m_gpu->Shutdown();
	if (m_frame_gpu_timer != nullptr) m_frame_gpu_timer->Stop();
	if (m_command_scheduler.Active()) {
		m_command_scheduler.Finish();
	}
	m_command_scheduler.DrainPriorityOperations();
	m_gpu.reset();
	Common::FrameProfile::Stop();
	m_command_scheduler.SetFrameTimer(nullptr);
	m_frame_gpu_timer.reset();
	m_video_out = nullptr;
	m_render_executor.ReportThin();
	m_pipeline_cache.FlushManifestRecording();
	m_pipeline_cache.FlushDriverCache();
	if (closing_process) m_pipeline_cache.Save();
	return true;
}

bool RenderContext::CloseGuestMemory(std::chrono::steady_clock::time_point deadline) {
	m_memory_closed.store(true, std::memory_order_release);
	std::unique_lock teardown(m_teardown_mutex, std::defer_lock);
	return teardown.try_lock_until(deadline);
}

void RenderContext::ReleaseDeviceMemory() {
	using Clock = std::chrono::steady_clock;
	const auto ms = [](Clock::duration span) { return std::chrono::duration<double, std::milli>(span).count(); };
	const auto ns = [](uint64_t span) { return static_cast<double>(span) / 1e6; };
	std::unique_lock teardown(m_fault_mutex, std::defer_lock);
	if (!teardown.try_lock_for(std::chrono::seconds(2))) {
		std::fprintf(stderr, "[kyty] GPU teardown skipped: a page fault was still inside the renderer 2 s into it\n");
		std::fflush(stderr);
		return;
	}
	if (m_device_released.exchange(true, std::memory_order_acq_rel)) return;
	m_faults_closed.store(true, std::memory_order_release);
	const auto start = Clock::now();
	m_buffer_cache.GetGuestMirror()->WaitIdle();
	const auto idle  = m_graphics.device.waitIdle();
	const auto idled = Clock::now();
	const auto freed = m_buffer_cache.ReleaseDeviceMemory();
	const auto released = Clock::now();
	teardown.unlock();
	const auto& mirror  = freed.mirror;
	const auto& imports = freed.imports;
	std::fprintf(stderr,
	             "[kyty] GPU teardown: device idle in %.1f ms (%s); mirror of %.0f GiB: %llu blocks unbound in %llu vkQueueBindSparse "
	             "calls of at most %zu ranges, %.1f ms apart (%.1f ms, longest call %.2f ms), %llu chunks freed (%.1f ms), "
	             "sparse buffer destroyed (%.1f ms); %llu imports of guest memory (%.1f MiB) released in batches of %zu "
	             "(%.1f ms, longest %.3f ms); %.1f ms in all\n",
	             ms(idled - start), vk::to_string(idle).c_str(), static_cast<double>(mirror.size) / static_cast<double>(GuestMirror::GiB),
	             static_cast<unsigned long long>(mirror.blocks), static_cast<unsigned long long>(mirror.calls),
	             GuestMirror::TeardownBindsPerCall, ns(GuestMirror::TeardownPauseNs), ns(mirror.unbind_ns), ns(mirror.longest_ns),
	             static_cast<unsigned long long>(mirror.chunks), ns(mirror.free_ns), ns(mirror.destroy_ns),
	             static_cast<unsigned long long>(imports.imports), static_cast<double>(imports.bytes) / 1048576.0,
	             GuestHostView::TeardownBatch, ns(imports.ns), ns(imports.longest_ns), ms(released - start));
	std::fflush(stderr);
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
#if defined(ANYPS5_KYTY_TRACKER_TRACE)
	const TrackerTrace::FaultScope fault_scope;
#endif
	constexpr uint64_t fault_size = 1;
	std::shared_lock teardown(m_fault_mutex);
	if (m_faults_closed.load(std::memory_order_acquire)) {
		teardown.unlock();
		if (!GuestRange {fault_vaddr, fault_size}.Valid() || !m_page_manager.IsWatched(fault_vaddr)) return false;
		for (;;) m_faults_closed.wait(true, std::memory_order_relaxed);
	}
	if (access == PageFaultAccess::Execute && LibKernel::Memory::IsGuestExecutable(fault_vaddr) &&
	    m_page_manager.AllowExecute(fault_vaddr)) {
		return true;
	}
	if (!IsMapped(fault_vaddr, fault_size)) {
		if (!GuestRange {fault_vaddr, fault_size}.Valid() || !m_page_manager.IsWatched(fault_vaddr)) {
			return false;
		}
	}
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write && GuestGpu::IsGpuThread()) {
		m_bda_generation++;
	}
	if (access == PageFaultAccess::Write) {
		const auto owner   = m_buffer_cache.InvalidateFaultedPage(fault_vaddr);
		const bool texture = m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_strict_watch.InvalidateMemory(fault_vaddr, fault_size);
		if (!GuestGpu::IsGpuThread() && !GuestGpu::IsCommandProcessorThread()) {
			m_page_manager.NoteWriteFault(fault_vaddr);
			BufferCache::CountWriteFault(owner, texture);
		}
	} else {
		m_buffer_cache.ReadMemory(fault_vaddr, fault_size, false, true);
		m_texture_cache.FlushLazyReadback(fault_vaddr, fault_size);
	}
	return true;
}

bool RenderContext::PrepareReplayedWrite(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0 || ((vaddr ^ (vaddr + size - 1)) & ~(TRACKER_PAGE_SIZE - 1)) != 0) {
		return false;
	}
	std::shared_lock teardown(m_fault_mutex);
	if (m_faults_closed.load(std::memory_order_acquire) || m_gpu == nullptr || !m_gpu->Pipelined()) {
		return false;
	}
	if (!m_buffer_cache.MayBeGpuModified(vaddr, size) || !m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
	    !m_buffer_cache.NoGpuBytesNow(vaddr, size) || m_texture_cache.IsRegionGpuModified(vaddr, size) ||
	    m_texture_cache.WriteBackTick(vaddr, size) != 0) {
		return false;
	}
	(void)m_texture_cache.InvalidateMemory(vaddr, size);
	m_strict_watch.InvalidateMemory(vaddr, size);
	return true;
}

void RenderContext::PublishReplayedWrite(uint64_t vaddr, uint64_t size) noexcept {
	BufferCache::NoteReplayedWrite();
	QueueReplayedWrite(vaddr, size);
}

void RenderContext::QueueReplayedWrite(uint64_t vaddr, uint64_t size) noexcept {
	std::shared_lock teardown(m_fault_mutex);
	if (m_faults_closed.load(std::memory_order_acquire)) {
		return;
	}
	const bool urgent = m_gpu != nullptr && m_gpu->Pipelined();
	bool       post   = false;
	{
		std::lock_guard lock(m_replayed_writes_mutex);
		m_replayed_writes.emplace_back(vaddr, size);
		m_replayed_writes_queued.store(m_replayed_writes.size(), std::memory_order_release);
		post = urgent && !std::exchange(m_replayed_writes_posted, true);
	}
	if (post) {
		m_gpu->PostUrgentCommand([this] { ApplyReplayedWrites(); }, false);
	}
}

void RenderContext::ApplyReplayedWrites() {
	std::vector<std::pair<uint64_t, uint64_t>> writes;
	std::vector<std::pair<uint64_t, uint64_t>> invalidations;
	{
		std::lock_guard lock(m_replayed_writes_mutex);
		writes.swap(m_replayed_writes);
		invalidations.swap(m_replayed_invalidations);
		m_replayed_writes_posted = false;
		m_replayed_writes_queued.store(0, std::memory_order_release);
	}
	ApplyTakenReplayedWrites(writes, false);
	bool rt_invalidated = false;
	for (const auto& [begin, end]: invalidations) {
		if (m_texture_cache.InvalidateMemory(begin, end - begin)) rt_invalidated = true;
		m_strict_watch.InvalidateMemory(begin, end - begin);
	}
	if (rt_invalidated) m_render_executor.InvalidateRenderTargetMemo();
}

void RenderContext::ApplyReplayedWrites(uint64_t vaddr, uint64_t size) {
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	std::vector<std::pair<uint64_t, uint64_t>> writes;
	{
		std::lock_guard lock(m_replayed_writes_mutex);
		const auto taken = std::ranges::partition(m_replayed_writes, [&](const std::pair<uint64_t, uint64_t>& write) {
			return write.first >= end || vaddr >= write.first + write.second;
		});
		writes.assign(taken.begin(), taken.end());
		m_replayed_writes.erase(taken.begin(), taken.end());
		m_replayed_writes_queued.store(m_replayed_writes.size(), std::memory_order_release);
	}
	if (!writes.empty()) {
		BufferCache::NoteReplayedEarly(writes.size());
		ApplyTakenReplayedWrites(writes, true);
	}
}

void RenderContext::ApplyTakenReplayedWrites(std::vector<std::pair<uint64_t, uint64_t>>& writes, bool early) {
	std::sort(writes.begin(), writes.end());
	std::vector<std::pair<uint64_t, uint64_t>> merged;
	merged.reserve(writes.size());
	uint64_t begin = 0;
	uint64_t end   = 0;
	for (const auto& [address, size]: writes) {
		const bool same_page = (address & ~(TRACKER_PAGE_SIZE - 1)) == (begin & ~(TRACKER_PAGE_SIZE - 1));
		if (end != 0 && same_page && address <= end) {
			end = std::max(end, address + size);
			continue;
		}
		if (end != 0) {
			merged.emplace_back(begin, end);
		}
		begin = address;
		end   = address + size;
	}
	if (end != 0) {
		merged.emplace_back(begin, end);
	}
	writes.clear();
	m_buffer_cache.ApplyReplayedWritesBatch(merged);
	std::vector<std::pair<uint64_t, uint64_t>> invalidations;
	if (early) {
		invalidations = std::move(merged);
	} else {
		bool rt_invalidated = false;
		for (const auto& [range_begin, range_end]: merged) {
			if (m_texture_cache.InvalidateMemory(range_begin, range_end - range_begin)) rt_invalidated = true;
			m_strict_watch.InvalidateMemory(range_begin, range_end - range_begin);
		}
		if (rt_invalidated) m_render_executor.InvalidateRenderTargetMemo();
	}
	if (invalidations.empty() || m_gpu == nullptr || !m_gpu->Pipelined()) {
		return;
	}
	bool post = false;
	{
		std::lock_guard lock(m_replayed_writes_mutex);
		m_replayed_invalidations.insert(m_replayed_invalidations.end(), invalidations.begin(), invalidations.end());
		post = !std::exchange(m_replayed_writes_posted, true);
	}
	if (post) {
		m_gpu->PostUrgentCommand([this] { ApplyReplayedWrites(); }, false);
	}
}

void RenderContext::CollectHotPageWrites(uint64_t vaddr, uint64_t size) {
	m_page_manager.CollectHotPageWrites(
	    [](void* context, uint64_t begin, uint64_t end) {
		    auto& self = *static_cast<RenderContext*>(context);
		    self.m_buffer_cache.InvalidateMemory(begin, end - begin, true);
		    self.m_texture_cache.InvalidateMemory(begin, end - begin);
		    self.m_strict_watch.InvalidateMemory(begin, end - begin);
	    },
	    this, vaddr, size);
}

static bool UrgentWriteBackWait() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_URGENT_WRITEBACK_WAIT");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	KYTY_FRAME_STAGE(Writeback);
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		if (UrgentWriteBackWait() && !GuestGpu::IsCommandProcessorThread()) {
			GetGpu().SendUrgentCommandSync(
			    [this, tick] {
				    if (tick == m_command_scheduler.CurrentTick()) {
					    m_command_scheduler.Flush();
				    }
			    },
			    false);
			m_command_scheduler.GetMasterSemaphore().Wait(tick);
		} else {
			GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
		}
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::PublishDeferredBufferReadback(uint64_t address, const void* data, uint64_t size) noexcept {
	if (LibKernel::Memory::WriteDeferredReadbackBacking(address, data, size, m_memory_closed)) return true;
	if (!m_reported_cancelled_readback.exchange(true, std::memory_order_relaxed)) {
		std::fprintf(stderr, "[kyty] GPU shutdown: cancelled deferred readback to unavailable guest backing (0x%016" PRIx64 ", %" PRIu64 " bytes)\n",
		             address, size);
	}
	return false;
}

void RenderContext::WriteFromCompletion(void* destination, const void* data,
                                        uint64_t size) noexcept {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (GuestRange {vaddr, size}.Valid() && LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		const auto page_size = TRACKER_PAGE_SIZE;
		for (auto page = vaddr & ~(page_size - 1); page < vaddr + size; page += page_size) {
			if (m_page_manager.IsWatched(page)) {
				NoteCompletionWrite(vaddr, size);
				break;
			}
		}
		return;
	}
	if (size == sizeof(uint32_t)) {
		uint32_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint32_t*>(destination) = value;
	} else if (size == sizeof(uint64_t)) {
		uint64_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint64_t*>(destination) = value;
	} else {
		std::memcpy(destination, data, size);
	}
	LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
}

void RenderContext::NoteCompletionWrite(uint64_t vaddr, uint64_t size) noexcept {
	std::vector<std::pair<uint64_t, uint64_t>> gpu_pages;
	m_buffer_cache.InvalidateUnlessGpuModified(vaddr, size, gpu_pages);
	m_texture_cache.InvalidateMemory(vaddr, size);
	const bool avoid_blocking = CommandScheduler::InDeferredOperation() && !GuestGpu::IsGpuThread() &&
	                            m_gpu != nullptr && !m_gpu->IsStopping();
	for (const auto& [address, bytes]: gpu_pages) {
		for (auto begin = address; begin < address + bytes;) {
			const auto end        = std::min((begin | (TRACKER_PAGE_SIZE - 1)) + 1, address + bytes);
			const auto range_size = end - begin;
			if (m_buffer_cache.NoGpuBytesNow(begin, range_size)) {
				const auto modified = avoid_blocking
				                          ? m_texture_cache.TryIsRegionGpuModified(begin, range_size)
				                          : std::optional<bool> {m_texture_cache.IsRegionGpuModified(begin, range_size)};
				if (!modified.has_value()) {
					const auto finish = [this, begin, range_size] {
						if (m_buffer_cache.NoGpuBytesNow(begin, range_size) &&
						    !m_texture_cache.IsRegionGpuModified(begin, range_size) &&
						    m_texture_cache.WriteBackTick(begin, range_size) == 0) {
							m_strict_watch.InvalidateMemory(begin, range_size);
							BufferCache::NoteReplayedCompletion();
							QueueReplayedWrite(begin, range_size);
						}
					};
					if (!(m_gpu->Pipelined() && m_gpu->PostReadbackCommand(finish))) {
						m_gpu->SendCommand(finish);
					}
				} else if (!*modified && m_texture_cache.WriteBackTick(begin, range_size) == 0) {
					m_strict_watch.InvalidateMemory(begin, range_size);
					BufferCache::NoteReplayedCompletion();
					QueueReplayedWrite(begin, range_size);
				}
			}
			begin = end;
		}
	}
}

void RenderContext::WriteQwordsFromCompletion(void* destination, const uint64_t* values,
                                              uint32_t count, uint64_t stride) noexcept {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (count == 0) {
		return;
	}
	const auto size = uint64_t {count - 1u} * stride + sizeof(uint64_t);
	if (GuestRange {vaddr, size}.Valid() &&
	    LibKernel::Memory::TryWriteBackingQwords(vaddr, values, count, stride)) {
		for (uint32_t i = 0; i < count; i++) {
			const auto address = vaddr + i * stride;
			if (m_page_manager.IsWatched(address & ~(TRACKER_PAGE_SIZE - 1))) {
				NoteCompletionWrite(address, sizeof(uint64_t));
			}
		}
		return;
	}
	for (uint32_t i = count; i-- > 0;) {
		WriteFromCompletion(static_cast<uint8_t*>(destination) + i * stride, &values[i],
		                    sizeof(uint64_t));
	}
}

void RenderContext::PrepareGpuWrite(const void* destination, uint64_t size) noexcept {
	const auto vaddr     = reinterpret_cast<uint64_t>(destination);
	const auto page_size = TRACKER_PAGE_SIZE;
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return;
	}
	for (auto page = vaddr & ~(page_size - 1); page < vaddr + size; page += page_size) {
		if (m_page_manager.IsWatched(page)) {
			(void)HandleFault(PageFaultAccess::Write, std::max(page, vaddr));
		}
	}
}

bool RenderContext::WriteAroundGpuWrites(void* destination, const void* data, uint64_t size) {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	if (m_texture_cache.IsRegionGpuModified(vaddr, size)) {
		if (!m_buffer_cache.WriteAroundGpuWrites(vaddr, data, size)) {
			return false;
		}
		m_texture_cache.InvalidateMemory(vaddr, size);
		return true;
	}
	return m_buffer_cache.WriteAroundGpuWrites(vaddr, data, size);
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (m_memory_closed.load(std::memory_order_acquire)) return false;
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return false;
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_strict_watch.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	if (m_memory_closed.load(std::memory_order_acquire)) return false;
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return false;
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemoryForWrite(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_strict_watch.InvalidateMemory(vaddr, size);
	return true;
}

void RenderContext::MappedRanges(uint64_t vaddr, uint64_t size, RangeSet& out) const {
	std::shared_lock lock(m_mapped_ranges_mutex);
	m_mapped_ranges.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) { out.Add(begin, end - begin); });
}

void RenderContext::FreedByGame(uint64_t vaddr, uint64_t size) {
	if (m_memory_closed.load(std::memory_order_acquire)) return;
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return;
	if (m_gpu == nullptr || m_gpu->IsStopping() || !GuestRange {vaddr, size}.Valid()) return;
	m_gpu->SendCommand([this, vaddr, size] {
		if (IsMapped(vaddr, size)) (void)m_buffer_cache.DropFreedRange(vaddr, size);
	});
}

bool RenderContext::IsMappedLocked(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	return m_mapped_ranges.Contains(vaddr, size);
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return IsMappedLocked(vaddr, size);
}

uint64_t RenderContext::MappedRangesVersion() const noexcept {
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges_version;
}

bool RenderContext::UnmappedSinceLocked(uint64_t version, uint64_t vaddr, uint64_t size) const noexcept {
	if (version == m_mapped_ranges_version) {
		return false;
	}
	if (version < m_unmap_log_floor) {
		return true;
	}
	for (auto it = m_unmap_log.rbegin(); it != m_unmap_log.rend() && it->version > version; ++it) {
		if (vaddr < it->vaddr + it->size && it->vaddr < vaddr + size) {
			return true;
		}
	}
	return false;
}

bool RenderContext::UnmappedSince(uint64_t version, uint64_t vaddr, uint64_t size) const {
	std::shared_lock lock(m_mapped_ranges_mutex);
	return UnmappedSinceLocked(version, vaddr, size);
}

bool RenderContext::AdmitMemory(uint64_t address, uint64_t size) {
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return true;
	std::shared_lock lock(m_mapped_ranges_mutex);
	return ReserveMirrorRange(address, size);
}

void RenderContext::CancelMemoryAdmission(uint64_t address, uint64_t size) {
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return;
	auto& mirror = *m_buffer_cache.GetGuestMirror();
	if (!mirror.Holds(address, size)) return;
	const auto cancel = [this, &mirror, address, size] {
		std::lock_guard lock(m_mapped_ranges_mutex);
		const auto first = address - ((address - mirror.Base()) & (GuestMirror::WindowSize - 1));
		for (auto window = first; window < address + size; window += GuestMirror::WindowSize) {
			const auto bytes = std::min(GuestMirror::WindowSize, mirror.GuestSpan() - (window - mirror.Base()));
			if (!m_mapped_ranges.Intersects(window, bytes) && !mirror.AnyRequested(window, bytes)) mirror.FreeWindow(window);
		}
	};
	if (m_gpu == nullptr || m_gpu->IsStopping()) cancel();
	else m_gpu->SendUrgentCommandSync(cancel);
}

bool RenderContext::ReserveMirrorRange(uint64_t address, uint64_t size) {
	auto& mirror = *m_buffer_cache.GetGuestMirror();
	if (!GuestRange{address, size}.Valid() || !mirror.Holds(address, size)) return false;
	const auto end = address + size;
	const bool previous = address > mirror.Base() && m_mapped_ranges.Contains(address - 1, 1);
	const bool next = end < mirror.Base() + mirror.GuestSpan() && m_mapped_ranges.Contains(end, 1);
	return mirror.MapWindows(address - previous, size + previous + next);
}

bool RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return true;
	{
		std::lock_guard lock(m_mapped_ranges_mutex);
		if (!ReserveMirrorRange(vaddr, size)) return false;
		m_mapped_ranges.Add(vaddr, size);
		m_mapped_ranges_version++;
		m_mapping_epoch.store(m_mapped_ranges_version, std::memory_order_release);
		m_bda_mapped_since_sync.emplace_back(vaddr, size);
	}
	if (m_buffer_cache.GuestMemoryImported(vaddr, size)) {
		const auto forget = [this, vaddr, size] { m_buffer_cache.ForgetGuestMemory(vaddr, size); };
		if (m_gpu == nullptr || m_gpu->IsStopping()) {
			forget();
		} else {
			m_gpu->SendUrgentCommandSync(forget);
		}
	}
	m_buffer_cache.ImportGuestMemory(vaddr, size);
	if (m_texture_cache.HasPartialCandidates()) {
		const auto map = [this, vaddr, size] { m_texture_cache.MapMemory(vaddr, size); };
		if (m_gpu == nullptr || m_gpu->IsStopping()) {
			map();
		} else {
			m_gpu->SendUrgentCommandSync(map);
		}
	}
	return true;
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	std::shared_lock teardown(m_teardown_mutex);
	if (m_memory_closed.load(std::memory_order_acquire)) return;
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size] {
		m_page_manager.ForgetHotPages(vaddr, size);
		if (m_command_scheduler.Active()) {
			m_command_scheduler.PopPendingOperations();
		}
		const bool drain = m_command_scheduler.Active() &&
		                   (m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
		                    m_texture_cache.HasGpuWrittenImages(vaddr, size) ||
		                    m_command_scheduler.HasPendingGuestOperations(vaddr, size));
		if (drain) {
			KYTY_FRAME_STAGE(Unmap);
			const auto tick = m_command_scheduler.CurrentTick();
			m_command_scheduler.Finish();
			m_command_scheduler.WaitPriorityOperations(tick);
		}
		m_buffer_cache.ForgetCommandBuffers(vaddr, size);
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_buffer_cache.ForgetGuestMemory(vaddr, size);
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		m_strict_watch.UnmapMemory(vaddr, size);
		m_occlusion_queries.OnUnmap(vaddr, size);
		if (size != 0 && vaddr <= UINT64_MAX - size) {
			m_guest_bvh_memory.erase(m_guest_bvh_memory.lower_bound(vaddr), m_guest_bvh_memory.lower_bound(vaddr + size));
			std::erase_if(m_hle_tlases, [&](const HleTlas& tlas) { return tlas.header >= vaddr && tlas.header - vaddr < size; });
		}
		auto& mirror = *m_buffer_cache.GetGuestMirror();
		std::vector<uint64_t> empty;
		{
			std::lock_guard lock(m_mapped_ranges_mutex);
			m_mapped_ranges.Subtract(vaddr, size);
			m_mapped_ranges_version++;
			m_mapping_epoch.store(m_mapped_ranges_version, std::memory_order_release);
			if (m_unmap_log.size() >= 4096) {
				m_unmap_log_floor = m_unmap_log.front().version;
				m_unmap_log.pop_front();
			}
			m_unmap_log.push_back({m_mapped_ranges_version, vaddr, size});
			if (mirror.Holds(vaddr, size)) {
				const auto first = vaddr - ((vaddr - mirror.Base()) & (GuestMirror::WindowSize - 1));
				for (auto window = first; window < vaddr + size; window += GuestMirror::WindowSize) {
					if (mirror.Offset(window) != UINT64_MAX && !m_mapped_ranges.Intersects(window, GuestMirror::WindowSize)) {
						empty.push_back(window);
					}
				}
			}
		}
		if (!empty.empty()) {
			m_buffer_cache.ReleaseWindowBlocks(empty);
			std::lock_guard lock(m_mapped_ranges_mutex);
			for (const auto window: empty) {
				if (!m_mapped_ranges.Intersects(window, GuestMirror::WindowSize)) mirror.FreeWindow(window);
			}
		}
	};
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendUrgentCommandSync(unmap);
}

void RenderContext::CacheIndexedBufferReads(const ShaderStageRuntime& runtime) {
	constexpr uint64_t MaxBytes = uint64_t {256} << 20u;
	const auto& buffers = runtime.resources->buffers;
	const auto& limits = m_graphics.GetPhysicalDeviceProperties().limits;
	const auto alignment = std::max<uint64_t>(m_graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
	const auto reliable = [&](const ShaderBufferResource& source) {
		const auto base = source.Base48();
		const auto size = source.GetSize();
		return !base || !size || ((base & 3u) == 0 && (size & 3u) == 0 && source.NumRecords() != UINT32_MAX &&
		                        size <= limits.maxStorageBufferRange - (alignment - 1) && IsMapped(base, size) &&
		                        LibKernel::Memory::IsFullyMapped(base, size));
	};
	const auto pending = [&](uint64_t address, uint64_t size) {
		return m_texture_cache.IsRegionGpuModified(address, size, true);
	};
	const auto read = [&](const ShaderBufferResource& source, uint64_t offset, std::span<uint32_t> words) {
		std::ranges::fill(words, 0u);
		const uint64_t start = offset & ~uint64_t {3};
		const uint64_t size  = source.GetSize();
		if (source.Base48() == 0 || start >= size || words.empty()) return true;
		const auto bytes = std::min<uint64_t>(words.size_bytes(), size - start);
		const auto address = source.Base48() + start;
		return !pending(address, bytes) &&
		       LibKernel::Memory::TryReadGpuCleanBacking(address, words.data(), bytes);
	};
	const auto deduplicate = [](auto& values) {
		std::ranges::sort(values);
		values.erase(std::unique(values.begin(), values.end()), values.end());
	};
	uint64_t probes = ShaderRecompiler::IR::MaxIndirectDescriptorProbes;
	RangeSet children;
	RangeSet pages;
	for (const auto& plan: runtime.module->info.info.indexed_buffer_reads) {
		if (std::max({plan.offsets, plan.keys, plan.descriptors.buffer}) >= buffers.size()) return;
		const auto offsets = DecodeNativeDescriptor<ShaderBufferResource>(buffers[plan.offsets]);
		const auto keys    = DecodeNativeDescriptor<ShaderBufferResource>(buffers[plan.keys]);
		const auto records = DecodeNativeDescriptor<ShaderBufferResource>(buffers[plan.descriptors.buffer]);
		if (!reliable(offsets) || !reliable(keys) || !reliable(records)) return;
		const auto count = offsets.Base48() == 0 ? 0 : offsets.GetSize() / sizeof(uint32_t);
		if (count >= probes) return;
		probes -= count + 1;
		std::vector<uint32_t> inputs(count + 1, 0);
		if (!read(offsets, 0, std::span(inputs).first(count))) return;
		deduplicate(inputs);
		if (inputs.size() > probes) return;
		probes -= inputs.size();
		for (auto& input: inputs) {
			const auto offset = uint64_t {input & ~3u} + (plan.key_offset & ~3u);
			if (!read(keys, offset, std::span(&input, 1))) return;
		}
		deduplicate(inputs);
		if (inputs.size() > probes) return;
		probes -= inputs.size();
		for (const auto key: inputs) {
			const uint32_t row = key * plan.descriptors.stride;
			ShaderBufferResource child {};
			if (!read(records, uint64_t {row} + plan.descriptors.offset, std::span(child.fields).first<3>())) return;
			const auto address = child.Base48();
			const auto size    = child.GetSize();
			if (address == 0 || size == 0) continue;
			if (size > MaxBytes || !IsMapped(address, size)) return;
			children.Add(address, size);
			const auto first = Common::AlignDown(address, BufferCache::CACHING_PAGESIZE);
			const auto last  = Common::AlignUp(address + size, BufferCache::CACHING_PAGESIZE);
			pages.Add(first, last - first);
		}
	}
	uint64_t total = 0;
	pages.ForEach([&](uint64_t first, uint64_t last) { total += last - first; });
	if (total > MaxBytes) return;
	bool pending_page = false;
	pages.ForEach([&](uint64_t first, uint64_t last) {
		if (!pending_page) pending_page = pending(first, last - first);
	});
	if (pending_page) return;
	std::vector<std::pair<uint64_t, uint64_t>> spans;
	children.ForEach([&](uint64_t first, uint64_t last) {
		m_buffer_cache.RequestDeviceRange(first, last - first);
		spans.emplace_back(first, last);
	});
	if (!spans.empty()) m_buffer_cache.SynchronizeBuffersInSpans(spans);
}

void RenderContext::CacheDmaBases(const ShaderStageRuntime& runtime) {
	const auto& program = runtime.module->info;
	RayTracing::TlasSource tlas_source;
	const bool has_tlas = RayTracing::FindGuestTlasSource(program.info, tlas_source);
	if (program.info.dma_base_registers.empty() && program.info.vsharp_base_registers.empty() &&
	    program.info.address_bases.empty() && !has_tlas) {
		return;
	}
	const auto&      resources = *runtime.resources;
	std::shared_lock lock(m_mapped_ranges_mutex);

	const auto cache_range = [&](uint64_t base, uint64_t window, bool contiguous) {
		if (base == 0 || base > UINT64_MAX - window) {
			return;
		}
		m_mapped_ranges.ForEachInRange(base, window, [&](uint64_t start, uint64_t end) {
			if (!contiguous || start == base) {
				m_buffer_cache.RequestDeviceRange(start, end - start);
			}
		});
	};
	const auto cache_after = [&](const std::array<uint32_t, 2>& pair, uint64_t window,
	                             bool contiguous) {
		const auto [low_reg, high_reg] = pair;
		const auto low  = static_cast<uint64_t>(low_reg) - program.user_data_base;
		const auto high = static_cast<uint64_t>(high_reg) - program.user_data_base;
		if (low_reg < program.user_data_base || high_reg < program.user_data_base ||
		    low >= resources.user_data.size() || high >= resources.user_data.size()) {
			return;
		}
		const auto base = resources.user_data[low] |
		                  (static_cast<uint64_t>(resources.user_data[high] & 0xffffu) << 32u);
		cache_range(base, window, contiguous);
	};
	for (const auto& pair: program.info.dma_base_registers) {
		cache_after(pair, BufferCache::CACHING_PAGESIZE, false);
	}
	for (const auto& pair: program.info.vsharp_base_registers) {
		cache_after(pair, VsharpBaseReach, true);
	}
	const auto& flat = resources.flattened_srt;
	for (const auto& [low, high]: program.info.address_bases) {
		if (low < flat.size() && high < flat.size()) {
			const auto base = flat[low] | (uint64_t {flat[high]} << 32u);
			cache_range(base, BufferCache::CACHING_PAGESIZE, false);
		}
	}
	if (has_tlas) {
		CacheTlasMemory(runtime);
	}
}

bool RenderContext::CacheSelfSizedBuffers(const ShaderStageRuntime& runtime) {
	constexpr uint64_t CachedBytes = SelfSizedHeaderBytes;
	const auto&        program     = runtime.module->info;
	const auto&        user_data   = runtime.resources->user_data;
	const auto         value       = [&](uint32_t reg, uint32_t& result) {
		const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
		if (reg < program.user_data_base || index >= user_data.size()) {
			return false;
		}
		result = user_data[index];
		return true;
	};
	bool             written = false;
	std::shared_lock lock(m_mapped_ranges_mutex);
	for (const auto& buffer: program.info.self_sized_buffers) {
		uint32_t low  = 0;
		uint32_t high = 0;
		if (!value(buffer.base_low_register, low) || !value(buffer.base_high_register, high)) {
			if (buffer.written) m_buffer_cache.NoteHeapShaderWrites();
			written |= buffer.written;
			continue;
		}
		written |= buffer.written;
		const auto base = low | (uint64_t {high & 0xffffu} << 32u);
		if (buffer.written) {
			const auto first = Common::AlignDown(base, 4u);
			m_buffer_cache.NoteHeapShaderWrites(first, base - first + uint64_t {UINT32_MAX} + 16u);
		}
		if (base == 0) {
			continue;
		}
		m_mapped_ranges.ForEachInRange(base, CachedBytes, [this](uint64_t start, uint64_t end) {
			m_buffer_cache.RequestDeviceRange(start, end - start);
		});
	}
	return written;
}

bool RenderContext::RayQueryMemoryReadable(uint64_t address, uint64_t size) {
	return GuestRange {address, size}.Valid() && m_mapped_ranges.Contains(address, size) &&
	       !(m_buffer_cache.MayBeGpuModified(address, size) && m_buffer_cache.IsRegionGpuModified(address, size));
}

uint64_t RenderContext::RayQueryUserPointer(const RayTracing::TlasSource& source, std::span<const uint32_t> user) {
	std::shared_lock lock(m_mapped_ranges_mutex, std::defer_lock);
	return RayTracing::UserPointer(source, user, 0, [&](uint64_t address, uint64_t size) {
		if (!lock.owns_lock()) lock.lock();
		return RayQueryMemoryReadable(address, size);
	});
}

void RenderContext::CacheTlasMemory(const ShaderStageRuntime& runtime) {
	const auto&            program = runtime.module->info;
	RayTracing::TlasSource source;
	if (!RayTracing::FindGuestTlasSource(program.info, source)) {
		return;
	}
	CacheTlasMemory(runtime, source, true);
	if (!program.info.ray_query) {
		return;
	}
	for (const auto& extra: program.info.ray_query_extra_sources) {
		CacheTlasMemory(runtime, RayTracing::ExtraTlasSource(extra), false);
	}
}

void RenderContext::CacheTlasMemory(const ShaderStageRuntime& runtime, const RayTracing::TlasSource& source,
                                    bool note_instances) {
	const auto& program   = runtime.module->info;
	const auto& resources = *runtime.resources;
	const auto readable = [this](uint64_t address, uint64_t size) {
		return RayQueryMemoryReadable(address, size);
	};
	uint64_t    header = 0;
	const auto& srt    = resources.flattened_srt;
	const auto  in_srt = [&](uint32_t slot) {
		return slot != ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot && slot < srt.size();
	};
	if (in_srt(source.header_slots[0]) && in_srt(source.header_slots[1])) {
		header = srt[source.header_slots[0]] | (uint64_t {srt[source.header_slots[1]]} << 32u);
	} else {
		const auto pointer = RayTracing::UserPointer(source, resources.user_data, program.user_data_base, readable);
		if (pointer == 0) {
			return;
		}
		if (RayTracing::HeaderInUserData(source)) {
			header = RayTracing::UserDataHeader(pointer);
		} else if (pointer > UINT64_MAX - source.header_offset ||
		           !readable(pointer + source.header_offset, sizeof(header))) {
			return;
		} else {
			std::memcpy(&header, reinterpret_cast<const void*>(pointer + source.header_offset), sizeof(header));
		}
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	const auto tlas = m_ray_tracing->ReadGuestTlas(header, source, readable, ranges);
	if (tlas.end != 0) {
		ranges.emplace_back(header, tlas.end);
	}
	for (const auto& [first, last]: ranges) {
		m_mapped_ranges.ForEachInRange(first, last - first, [this](uint64_t start, uint64_t stop) {
			m_buffer_cache.RequestDeviceRange(start, stop - start);
		});
	}
	if (note_instances && program.info.ray_query && m_ray_tracing->Enabled()) {
		m_ray_tracing->NoteTlasInstances(tlas.instances);
	}
}

bool RenderContext::SynchronizeDmaFootprint(std::span<const ShaderStageRuntime* const> stages, BdaFullSyncCause* cause) {
	if (stages.size() == 1 && stages.front()->module->info.stage == ShaderType::Compute) {
		const auto& info = stages.front()->module->info.info;
		if (info.dma_bounded && !info.dma_windows.empty() && info.dma_tables.empty() &&
		    info.dma_record_tables.empty() && info.self_sized_buffers.empty() &&
		    !info.ray_query && !info.bvh && SynchronizeDmaReach(stages, true)) {
			return true;
		}
	}
	constexpr int JoinedRuns = 6;
	for (const auto* stage: stages) {
		const auto& program = stage->module->info;
		if (!program.info.uses_dma || program.info.dma_bounded || program.info.ray_query_reach.empty()) {
			continue;
		}
		auto& traced  = m_traced_programs[program.shader_hash];
		traced.recent = static_cast<uint8_t>((traced.recent << 1u) |
		                                     (traced.unbounded_ops != m_bda_unbounded_ops ? 1u : 0u));
		traced.unbounded_ops = m_bda_unbounded_ops;
		if (std::popcount(traced.recent) >= JoinedRuns) {
			if (cause != nullptr) *cause = {BdaFullSyncReason::RayQueryHeuristic, program.shader_hash};
			return false;
		}
	}
	if (!SynchronizeDmaReach(stages, false, cause)) {
		m_bda_unbounded_ops++;
		return false;
	}
	return true;
}

bool RenderContext::SynchronizeDmaReach(std::span<const ShaderStageRuntime* const> stages, bool bind_spans, BdaFullSyncCause* cause) {
	constexpr uint64_t MaxBufferBytes = uint64_t {256} * 1024 * 1024;
	constexpr uint64_t WaveRecords = 64;
	m_dma_spans.clear();
	m_dma_sets.clear();
	std::shared_lock lock(m_mapped_ranges_mutex);
	const auto add = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) {
				m_dma_spans.emplace_back(start, end);
			});
		}
	};
	for (const auto* stage: stages) {
		const auto& program = stage->module->info;
		if (!program.info.uses_dma) {
			continue;
		}
		const auto failed = [&](BdaFullSyncReason reason, BdaFullSyncCause::RecordReachFailure recordFailure = {}) {
			if (cause != nullptr) *cause = {reason, program.shader_hash, recordFailure};
			return false;
		};
		if (!program.info.dma_bounded && program.info.ray_query_reach.empty()) {
			if (auto failure = AddRecordReach(*stage); failure.reason != nullptr) {
				failure.stage = program.stage;
				return failed(BdaFullSyncReason::RecordReachUnproven, failure);
			}
			continue;
		}
		if (!program.info.dma_bounded) {
			if (!AddRayTracingReach(*stage)) {
				return failed(BdaFullSyncReason::RayQueryReachUnproven);
			}
		}
		const auto& user_data = stage->resources->user_data;
		const auto  base_of   = [&](uint32_t reg, uint64_t& base) {
			const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
			if (reg < program.user_data_base || index + 1u >= user_data.size()) {
				return false;
			}
			base = user_data[index] | (static_cast<uint64_t>(user_data[index + 1u]) << 32u);
			return true;
		};
		const auto word_of = [&](uint32_t reg, uint64_t& word) {
			const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
			if (reg < program.user_data_base || index >= user_data.size()) {
				return false;
			}
			word = user_data[index];
			return true;
		};
		for (const auto& window: program.info.dma_windows) {
			uint64_t base = 0;
			if (!base_of(window.base_register, base)) {
				return failed(BdaFullSyncReason::MissingUserData);
			}
			const auto before = static_cast<uint64_t>(-window.first) + (bind_spans ? 8u : 4u);
			if (bind_spans && (base < before || base > UINT64_MAX - window.last)) return false;
			const auto start  = base > before ? base - before : 0;
			add(start, std::min(base, UINT64_MAX - window.last) + window.last - start);
		}
		for (const auto& table: program.info.dma_tables) {
			uint64_t base = 0;
			if (!base_of(table.base_register, base)) {
				return failed(BdaFullSyncReason::MissingUserData);
			}
			const auto entries = (base & ~uint64_t {3}) + static_cast<uint64_t>(table.immediate);
			Common::HackNotice::Report("DMA upload assumes V# indices stay within 64 records",
			                           "RenderContext::SynchronizeDmaFootprint",
			                           program.shader_hash, table.base_register);
			for (uint32_t offset = table.offset_bits;; offset = (offset - 1u) & table.offset_bits) {
				const auto address = entries + offset;
				if (!m_mapped_ranges.Contains(address, 12)) {
					return failed(BdaFullSyncReason::UnmappedTable);
				}
				if (m_buffer_cache.IsRegionGpuModified(address, 12)) {
					return failed(BdaFullSyncReason::GpuWrittenTable);
				}
				ShaderBufferResource descriptor;
				std::memcpy(descriptor.fields, reinterpret_cast<const void*>(address), 12);
				const auto stride = uint64_t {descriptor.Stride()};
				if (descriptor.Base48() != 0 && descriptor.NumRecords() != 0) {
					const auto wanted =
					    descriptor.GetSize() + std::max<uint64_t>(stride, 4u) * WaveRecords;
					if (wanted > MaxBufferBytes) {
						Common::HackNotice::Report("DMA upload of a V# range clipped to 256 MiB",
						                           "RenderContext::SynchronizeDmaFootprint",
						                           program.shader_hash, table.base_register);
					}
					add(descriptor.Base48(), std::min(wanted, MaxBufferBytes));
				}
				if (offset == 0) {
					break;
				}
			}
		}
		for (const auto& buffer: program.info.self_sized_buffers) {
			uint64_t low  = 0;
			uint64_t high = 0;
			if (!word_of(buffer.base_low_register, low) || !word_of(buffer.base_high_register, high)) {
				return failed(BdaFullSyncReason::MissingUserData);
			}
			const auto base = low | ((high & 0xffffu) << 32u);
			if (base == 0) {
				continue;
			}
			auto memory = m_guest_bvh_memory.upper_bound(base);
			if (memory == m_guest_bvh_memory.begin() || base - (--memory)->first >= memory->second) {
				return failed(BdaFullSyncReason::UnregisteredBvh);
			}
			add(base, memory->first + memory->second - base);
		}
		for (const auto& table: program.info.dma_record_tables) {
			const auto& buffers = stage->resources->buffers;
			if (table.buffer >= buffers.size()) {
				return failed(BdaFullSyncReason::InvalidRecordTable);
			}
			const auto records = DecodeNativeDescriptor<ShaderBufferResource>(buffers[table.buffer]);
			const auto first   = records.Base48();
			const auto bytes   = records.GetSize();
			if (first == 0 || bytes == 0) {
				continue;
			}
			if (table.stride == sizeof(records.fields) && table.offset == 0) {
				if (!AddBufferTable(records)) {
					return failed(BdaFullSyncReason::InvalidRecordTable);
				}
				continue;
			}
			if (bytes > MaxBufferBytes) {
				return failed(BdaFullSyncReason::RecordTableLimit);
			}
			if (!m_mapped_ranges.Contains(first, bytes)) {
				return failed(BdaFullSyncReason::UnmappedTable);
			}
			if (m_buffer_cache.IsRegionGpuModified(first, bytes)) {
				return failed(BdaFullSyncReason::GpuWrittenTable);
			}
			for (uint64_t offset = table.offset; offset + 12u <= bytes; offset += table.stride) {
				ShaderBufferResource descriptor {};
				std::memcpy(descriptor.fields, reinterpret_cast<const void*>(first + offset), 12);
				if (descriptor.Base48() == 0 || descriptor.NumRecords() == 0) {
					continue;
				}
				if (descriptor.GetSize() > MaxBufferBytes) {
					return failed(BdaFullSyncReason::RecordTableLimit);
				}
				add(descriptor.Base48(), descriptor.GetSize());
			}
		}
	}
	for (const auto& [begin, end]: m_dma_spans) {
		if (bind_spans) {
			m_buffer_cache.RequestDeviceRange(begin, end - begin);
		} else {
			m_buffer_cache.RequestUnimportedRange(begin, end - begin);
		}
	}
	const std::array bound_layout {m_mapped_ranges_version, m_buffer_cache.RegistrationEpoch(), m_buffer_cache.ImportGeneration()};
	for (auto* table: m_dma_sets) {
		if (table->bound_in == bound_layout) {
			continue;
		}
		const auto requested = m_buffer_cache.RegisterEpoch();
		table->ranges.ForEach([this](uint64_t first, uint64_t last) {
			m_mapped_ranges.ForEachInRange(first, last - first, [this](uint64_t start, uint64_t end) {
				m_buffer_cache.RequestUnimportedRange(start, end - start);
			});
		});
		table->bound_in = bound_layout;
		if (m_buffer_cache.RegisterEpoch() != requested) {
			table->synced_in = {};
		}
	}
	const auto reach_layout = ReachLayout();
	lock.unlock();
	m_buffer_cache.SynchronizeBuffersInSpans(m_dma_spans);
	for (auto* table: m_dma_sets) {
		if (table->synced_in == reach_layout) {
			continue;
		}
		table->synced_in = reach_layout;
		m_buffer_cache.SynchronizeBuffersInSet(table->ranges, table->regions);
	}
	return true;
}

BdaFullSyncCause::RecordReachFailure RenderContext::AddRecordReach(const ShaderStageRuntime& runtime) {
	using Reach = ShaderRecompiler::Decoder::RecordReach;
	constexpr uint64_t MaxRecords = 4096;
	constexpr uint32_t MaxIndex   = 1u << 20u;
	constexpr uint32_t MaxOffset  = 1u << 28u;
	const auto&        program    = runtime.module->info;
	Reach              reach;
	if (program.info.dma_record_reach.empty()) {
		return {"metadata", "missing"};
	}
	if (!Reach::Unpack(program.info.dma_record_reach, reach)) {
		return {"metadata", "invalid"};
	}
	const auto read_failure = [this](uint64_t address, uint64_t size) -> const char* {
		if (!GuestRange {address, size}.Valid()) return "invalid-range";
		if (!m_mapped_ranges.Contains(address, size)) return "unmapped";
		if (m_buffer_cache.MayBeGpuModified(address, size) && m_buffer_cache.IsRegionGpuModified(address, size)) {
			return "gpu-modified";
		}
		return nullptr;
	};
	const auto& user_data  = runtime.resources->user_data;
	const auto  descriptor = [&](const Reach::Descriptor& source, ShaderBufferResource& result) -> const char* {
		const auto index = uint64_t {source.user_sgpr} - program.user_data_base;
		if (source.user_sgpr < program.user_data_base || index + 1u >= user_data.size()) {
			return "missing-user-data";
		}
		const auto pointer = user_data[index] | (uint64_t {user_data[index + 1u]} << 32u);
		if (pointer > UINT64_MAX - source.offset) {
			return "address-overflow";
		}
		if (const auto* reason = read_failure(pointer + source.offset, sizeof(result.fields))) {
			return reason;
		}
		std::memcpy(result.fields, reinterpret_cast<const void*>(pointer + source.offset), sizeof(result.fields));
		return nullptr;
	};
	const auto load = [&](const ShaderBufferResource& buffer, uint64_t offset, void* data, uint64_t size) -> const char* {
		std::memset(data, 0, size);
		const auto bytes = buffer.GetSize();
		if (buffer.Base48() == 0 || offset > bytes || size > bytes - offset) {
			return nullptr;
		}
		if (const auto* reason = read_failure(buffer.Base48() + offset, size)) {
			return reason;
		}
		std::memcpy(data, reinterpret_cast<const void*>(buffer.Base48() + offset), size);
		return nullptr;
	};
	const auto first_span = m_dma_spans.size();
	const auto add        = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) {
				const std::pair span {start, end};
				if (std::find(m_dma_spans.begin() + static_cast<ptrdiff_t>(first_span),
				              m_dma_spans.end(), span) == m_dma_spans.end()) {
					m_dma_spans.push_back(span);
				}
			});
		}
	};
	ShaderBufferResource    header;
	ShaderBufferResource    records;
	ShaderBufferResource    pointers;
	std::array<uint32_t, 2> range {};
	if (const auto* reason = descriptor(reach.header, header)) return {"header-descriptor", reason};
	if (const auto* reason = descriptor(reach.records, records)) return {"record-descriptor", reason};
	if (const auto* reason = descriptor(reach.pointers, pointers)) return {"pointer-descriptor", reason};
	if (records.Stride() != reach.record_size) return {"record-descriptor", "stride-mismatch"};
	if (pointers.Stride() != sizeof(pointers.fields)) return {"pointer-descriptor", "stride-mismatch"};
	if (reach.record_size > 0x1000u) return {"record-size", "limit"};
	if (const auto* reason = load(header, reach.header_offset, range.data(), sizeof(range))) {
		return {"header-table", reason};
	}
	if (range[1] > MaxRecords) return {"record-count", "limit"};
	if (range[0] > MaxIndex) return {"record-start", "limit"};
	std::array<uint8_t, 0x1000> record {};
	const auto                  field = [&](uint32_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, record.data() + offset, sizeof(value));
        return value;
	};
	for (uint64_t index = range[0]; index < uint64_t {range[0]} + range[1]; index++) {
		if (const auto* reason = load(records, index * reach.record_size, record.data(), reach.record_size)) {
			return {"record-table", reason};
		}
		const auto threads = field(reach.threads_field);
		const auto first   = field(reach.first_field);
		if (static_cast<uint32_t>(first + threads) <= first) {
			continue;
		}
		const auto stride = (field(reach.stride_field) >> (reach.stride_byte * 8u)) & 0xffu;
		const auto last   = uint64_t {threads - 1u} * stride;
		const auto entry  = field(reach.pointer_field);
		std::array<uint32_t, 2> pointer {};
		if (last > MaxOffset) return {"read-span", "offset-limit"};
		if (entry > MaxIndex) return {"read-pointer-table", "index-limit"};
		if (const auto* reason = load(pointers, uint64_t {entry} * sizeof(pointers.fields),
		                              pointer.data(), sizeof(pointer))) {
			return {"read-pointer-table", reason};
		}
		const auto high = static_cast<int16_t>(pointer[1]);
		uint64_t   low_offset  = UINT64_MAX;
		uint64_t   high_offset = 0;
		for (const auto& attribute: reach.attributes) {
			uint32_t value = 0;
			if (attribute.field != Reach::None) {
				value = field(attribute.field);
				if (attribute.byte < 4u) {
					value = (value >> (attribute.byte * 8u)) & 0xffu;
				}
			}
			if (value > MaxOffset) return {"attribute", "offset-limit"};
			low_offset  = std::min(low_offset, uint64_t {value} & ~uint64_t {3});
			high_offset = std::max(high_offset, ((value + last) & ~uint64_t {3}) + attribute.end);
		}
		if (high >= 0 && low_offset < high_offset) {
			add((uint64_t {static_cast<uint16_t>(high)} << 32u | pointer[0]) + low_offset,
			    high_offset - low_offset);
		}
		for (const auto store: reach.store_fields) {
			const auto           target_entry = field(store);
			ShaderBufferResource target;
			if (target_entry > MaxIndex) return {"write-pointer-table", "index-limit"};
			if (const auto* reason = load(pointers, uint64_t {target_entry} * sizeof(target.fields),
			                              target.fields, sizeof(target.fields))) {
				return {"write-pointer-table", reason};
			}
			const auto written = IndirectWriteTables::TargetRange(target);
			add(written.address, written.size);
		}
	}
	return {};
}

void RenderContext::NoteHleTlas(uint64_t header, uint64_t size, std::vector<uint64_t> blases) {
	constexpr size_t MaxTlases = 16;
	for (auto& tlas: m_hle_tlases) {
		if (tlas.header == header) {
			tlas.size   = size;
			tlas.blases = std::move(blases);
			return;
		}
	}
	if (m_hle_tlases.size() >= MaxTlases) {
		m_hle_tlases.erase(m_hle_tlases.begin());
	}
	m_hle_tlases.push_back({header, size, std::move(blases)});
}

void RenderContext::ForgetHleTlas(uint64_t header) {
	std::erase_if(m_hle_tlases, [&](const HleTlas& tlas) { return header == 0 || tlas.header == header; });
}

void RenderContext::NoteGuestBvhMemory(uint64_t address, uint64_t size) {
	constexpr size_t MaxCaptures = 65536;
	if (m_guest_bvh_memory.size() >= MaxCaptures) {
		m_guest_bvh_memory.clear();
	}
	m_guest_bvh_memory[address] = size;
}

bool RenderContext::GuestTlasHeader(const ShaderStageRuntime& runtime, const RayTracing::TlasSource& source,
                                    uint64_t& header, uint64_t& header_at) {
	const auto& program   = runtime.module->info;
	const auto& resources = *runtime.resources;
	const auto readable = [this](uint64_t address, uint64_t size) {
		return RayQueryMemoryReadable(address, size);
	};
	header_at             = 0;
	const auto pointer = RayTracing::UserPointer(source, resources.user_data, program.user_data_base, readable);
	if (RayTracing::HeaderInUserData(source)) {
		header = RayTracing::UserDataHeader(pointer);
		return header != 0;
	}
	if (pointer != 0 && pointer <= UINT64_MAX - source.header_offset) {
		header_at = pointer + source.header_offset;
	}
	const auto& srt    = resources.flattened_srt;
	const auto  in_srt = [&](uint32_t slot) {
		return slot != ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot && slot < srt.size();
	};
	if (in_srt(source.header_slots[0]) && in_srt(source.header_slots[1])) {
		header = srt[source.header_slots[0]] | (uint64_t {srt[source.header_slots[1]]} << 32u);
		return true;
	}
	if (header_at == 0 || !readable(header_at, sizeof(header))) {
		return false;
	}
	std::memcpy(&header, reinterpret_cast<const void*>(header_at), sizeof(header));
	return true;
}

bool RenderContext::GuestBlasMemory(uint64_t blas, uint64_t& size) {
	constexpr uint64_t HeaderSize = 256;
	constexpr uint64_t SizeField  = 16;
	constexpr uint64_t MaxSize    = uint64_t {256} * 1024 * 1024;
	size                          = 0;
	if (!m_mapped_ranges.Contains(blas, HeaderSize)) {
		return true;
	}
	std::array<uint32_t, 2> magic {};
	uint32_t                field = 0;
	if (!(m_buffer_cache.MayBeGpuModified(blas, HeaderSize) && m_buffer_cache.IsRegionGpuModified(blas, HeaderSize))) {
		std::memcpy(magic.data(), reinterpret_cast<const void*>(blas), sizeof(magic));
		std::memcpy(&field, reinterpret_cast<const void*>(blas + SizeField), sizeof(field));
		if (magic[0] != 0x5f525350u || magic[1] != 0x4c485642u) {
			return false;
		}
	} else if (const auto captured = m_guest_bvh_memory.find(blas); captured != m_guest_bvh_memory.end()) {
		field = static_cast<uint32_t>(std::min<uint64_t>(captured->second, UINT32_MAX));
	} else if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(blas + SizeField, &field, sizeof(field))) {
		return false;
	}
	size = field;
	return field >= HeaderSize && field <= MaxSize;
}

bool RenderContext::AddBufferTable(const ShaderBufferResource& table) {
	constexpr uint64_t MaxTableBytes  = uint64_t {16} * 1024 * 1024;
	constexpr size_t   MaxTables      = 4;
	constexpr uint64_t EntryBytes     = sizeof(table.fields);
	const auto         address        = table.Base48();
	const auto         size           = table.GetSize() / EntryBytes * EntryBytes;
	if (address == 0 || size == 0) {
		return true;
	}
	if (table.Stride() != EntryBytes || size > MaxTableBytes || !m_mapped_ranges.Contains(address, size) ||
	    (m_buffer_cache.MayBeGpuModified(address, size) && m_buffer_cache.IsRegionGpuModified(address, size))) {
		return false;
	}
	auto cached = std::ranges::find_if(m_buffer_tables, [&](const auto& known) { return known->address == address; });
	if (cached == m_buffer_tables.end()) {
		if (m_buffer_tables.size() >= MaxTables) {
			m_buffer_tables.erase(m_buffer_tables.begin());
		}
		m_buffer_tables.push_back(std::make_unique<BufferTable>());
		cached            = std::prev(m_buffer_tables.end());
		(*cached)->address = address;
	}
	auto&       entries = **cached;
	const auto* memory  = reinterpret_cast<const uint8_t*>(address);
	const auto layout = ReachLayout();
	bool       same   = entries.copy.size() == size;
	m_table_runs.clear();
	if (entries.compared_in != layout || !same) {
		entries.compared_in = layout;
		const auto compare  = [&](uint64_t run, uint64_t bytes) {
			const auto begin = std::max(run, address);
			const auto end   = std::min(run + bytes, address + size);
			if (entries.copy.size() == size && begin < end &&
			    std::memcmp(entries.copy.data() + (begin - address), memory + (begin - address), end - begin) != 0) {
				same = false;
				m_table_runs.emplace_back(begin - address, end - begin);
			}
		};
		m_buffer_cache.ConsumeCpuWrites(CpuWriteConsumer::BufferTables, address, size, [&](uint64_t run, uint64_t bytes) {
			compare(run, bytes);
			const auto first = run & ~(TRACKER_PAGE_SIZE - 1);
			const auto last  = (run + bytes + TRACKER_PAGE_SIZE - 1) & ~(TRACKER_PAGE_SIZE - 1);
			for (const auto& other: m_buffer_tables) {
				if (other.get() != &entries && other->address < last &&
				    first < other->address + other->copy.size()) {
					other->written.emplace_back(first, last - first);
				}
			}
		});
		for (const auto& [run, bytes]: entries.written) {
			compare(run, bytes);
		}
		entries.written.clear();
	}
	if (!same) {
		const auto range_of = [](const uint8_t* entry) {
			ShaderBufferResource buffer;
			std::memcpy(buffer.fields, entry, EntryBytes);
			auto       bytes = buffer.GetSize();
			const auto base  = buffer.Base48();
			if (base < LOWER_ADDRESS_SIZE) {
				bytes = std::min(bytes, LOWER_ADDRESS_SIZE - base);
			} else if (base >= Libs::LibKernel::Memory::kExtendedMemoryBase &&
			           base - Libs::LibKernel::Memory::kExtendedMemoryBase < Libs::LibKernel::Memory::kExtendedMemorySize) {
				bytes = std::min(bytes, Libs::LibKernel::Memory::kExtendedMemorySize -
				                            (base - Libs::LibKernel::Memory::kExtendedMemoryBase));
			} else {
				bytes = 0;
			}
			return std::pair {base, base != 0 ? bytes : 0};
		};
		const auto count = static_cast<uint32_t>(size / EntryBytes);
		if (entries.copy.size() == size && entries.replaced <= count / 8) {
			for (const auto& [offset, bytes]: m_table_runs) {
				for (auto at = offset / EntryBytes * EntryBytes; at < offset + bytes; at += EntryBytes) {
					if (std::memcmp(entries.copy.data() + at, memory + at, EntryBytes) == 0) {
						continue;
					}
					std::memcpy(entries.copy.data() + at, memory + at, EntryBytes);
					entries.replaced++;
					if (const auto [base, length] = range_of(entries.copy.data() + at); length != 0) {
						m_buffer_cache.AddToSet(entries.ranges, entries.regions, base, length);
					}
				}
			}
		} else {
			entries.copy.assign(memory, memory + size);
			entries.ranges.Clear();
			entries.regions  = {};
			entries.replaced = 0;
			for (uint64_t offset = 0; offset < size; offset += EntryBytes) {
				if (const auto [base, length] = range_of(entries.copy.data() + offset); length != 0) {
					entries.ranges.Add(base, length);
				}
			}
		}
		entries.synced_in = {};
		entries.bound_in  = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
	}
	m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) { m_dma_spans.emplace_back(start, end); });
	if (std::ranges::find(m_dma_sets, &entries) == m_dma_sets.end()) {
		m_dma_sets.push_back(&entries);
	}
	return true;
}

bool RenderContext::RayQueryTableVsharp(const ShaderStageRuntime& runtime, uint32_t table, ShaderBufferResource& vsharp) {
	const auto& buffers = runtime.resources->buffers;
	if ((table & ShaderRecompiler::IR::ShaderInfo::RayQuerySrtVsharp) == 0) {
		if (table >= buffers.size()) {
			return false;
		}
		vsharp = DecodeNativeDescriptor<ShaderBufferResource>(buffers[table]);
		return true;
	}
	const auto& srt   = runtime.resources->flattened_srt;
	const auto  first = table & ~ShaderRecompiler::IR::ShaderInfo::RayQuerySrtVsharp;
	if (uint64_t {first} + 4u > srt.size()) {
		return false;
	}
	for (uint32_t dword = 0; dword < 4u; dword++) {
		vsharp.fields[dword] = srt[first + dword];
	}
	return true;
}

bool RenderContext::AddRayTracingReach(const ShaderStageRuntime& runtime) {
	const auto&                  program = runtime.module->info;
	const auto&                  reach   = program.info.ray_query_reach;
	RayTracing::TlasSource source;
	uint64_t                     header    = 0;
	uint64_t                     header_at = 0;
	if (reach.empty() || reach.size() != 1u + uint64_t {reach[0]} * 2u || !m_ray_tracing->Enabled() ||
	    !program.info.ray_query_extra_sources.empty() ||
	    !RayTracing::FindGuestTlasSource(program.info, source) ||
	    !GuestTlasHeader(runtime, source, header, header_at)) {
		return false;
	}
	const auto tlas = std::ranges::find_if(m_hle_tlases, [&](const HleTlas& known) { return known.header == header; });
	if (tlas == m_hle_tlases.end()) {
		return false;
	}
	const auto add = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size,
			                               [&](uint64_t start, uint64_t end) { m_dma_spans.emplace_back(start, end); });
		}
	};
	if (header_at != 0) {
		add(header_at, sizeof(header));
	}
	add(header, tlas->size);
	m_walk_blases.clear();
	m_ray_tracing->PendingWalks(m_walk_blases);
	for (const auto* list: {&tlas->blases, &m_walk_blases}) {
		for (const auto blas: *list) {
			uint64_t size = 0;
			if (!GuestBlasMemory(blas, size)) {
				return false;
			}
			add(blas, size);
		}
	}
	const auto& buffers = runtime.resources->buffers;
	for (uint32_t test = 0; test < reach[0]; test++) {
		const auto material = reach[1u + test * 2u];
		const auto table    = reach[2u + test * 2u];
		ShaderBufferResource table_vsharp;
		if (material >= buffers.size() || !RayQueryTableVsharp(runtime, table, table_vsharp)) {
			return false;
		}
		const auto records = DecodeNativeDescriptor<ShaderBufferResource>(buffers[material]);
		add(records.Base48(), records.GetSize());
		if (!AddBufferTable(table_vsharp)) {
			return false;
		}
	}
	m_ray_tracing->AnnounceWalks(m_walk_blases);
	return true;
}

void RenderContext::PrepareShaderBda(std::span<const ShaderStageRuntime* const> stages, bool may_write) {
	BdaFullSyncCause cause {BdaFullSyncReason::ShaderReachUnproven};
	const bool synchronized = SynchronizeDmaFootprint(stages, &cause);
	const auto track_writes = [&](const ShaderStageRuntime* stage) {
		const auto& program = stage->module->info;
		if (std::ranges::any_of(program.info.buffers, [](const auto& buffer) { return buffer.indirect_write_table; })) {
			return false;
		}
		if (!program.has_address_writes) return true;
		if (program.info.dma_windows.empty()) {
			return false;
		}
		const auto& user = stage->resources->user_data;
		for (const auto& window: program.info.dma_windows) {
			const auto index = uint64_t {window.base_register} - program.user_data_base;
			if (window.base_register < program.user_data_base || index + 1u >= user.size()) {
				return false;
			}
			const auto base = user[index] | (uint64_t {user[index + 1u]} << 32u);
			const auto before = static_cast<uint64_t>(-window.first) + 8u;
			if (base < before || base > UINT64_MAX - window.last) {
				return false;
			}
			m_buffer_cache.NoteHeapShaderWrites(base - before, before + window.last);
			const auto buffer_base = base & UINT64_C(0x0000ffffffffffff);
			if (base != buffer_base) {
				const auto first = buffer_base > before ? buffer_base - before : 0;
				m_buffer_cache.NoteHeapShaderWrites(first, buffer_base + window.last - first);
			}
		}
		return true;
	};
	const bool bounded = !may_write || std::ranges::all_of(stages, track_writes);
	PrepareBda(may_write, !synchronized, bounded ? BdaWriteTracking::ExplicitRanges : BdaWriteTracking::PageBitmap, cause);
}

void RenderContext::PrepareBda(bool may_write, bool full_sync, BdaWriteTracking tracking, BdaFullSyncCause cause) {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	m_buffer_cache.PrepareBdaFaultBuffer(may_write);
	if (may_write) {
		m_buffer_cache.NoteDeviceAddressUse(tracking);
		m_indirect_write_tables.TrackWriteBitmap();
	}
	if (full_sync) {
		const auto mapping_epoch = m_mapping_epoch.load(std::memory_order_acquire);
		const auto reg_epoch     = m_buffer_cache.RegisterEpoch();
		const bool same_layout   = reg_epoch == m_bda_sync_epochs[1] && mapping_epoch == m_bda_sync_epochs[2];
		const bool needs_sync =
		    (!same_layout || m_bda_synced_generation != m_bda_generation) &&
		    (RegionManager::CpuDirtyEpoch() != m_bda_sync_epochs[0] || !same_layout || m_buffer_cache.HasKeptPages());
		if (needs_sync || !m_buffer_cache.HasUnimportedLayout(mapping_epoch)) {
			std::shared_lock lock(m_mapped_ranges_mutex);
			const bool audit = !m_first_bda_expansion_reported && HostImportAuditEnabled();
			const auto bound_before = audit ? m_buffer_cache.GetGuestMirror()->BoundBytes() : 0;
			const auto newly_requested =
			    m_buffer_cache.RequestUnimportedRanges(m_mapped_ranges, m_mapped_ranges_version, audit);
			if (newly_requested != 0) {
				m_first_bda_expansion_reported = true;
				const auto [caller, reason] = DescribeBdaFullSync(cause.reason);
				const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
				    std::chrono::system_clock::now().time_since_epoch()).count();
				const auto& record_failure = cause.record_reach_failure;
				const auto detail = audit && record_failure.reason != nullptr
				                        ? fmt::format(" record_check={} record_failure={} record_stage={}",
				                                      record_failure.check, record_failure.reason,
				                                      ShaderRecompiler::StageName(record_failure.stage))
				                        : std::string {};
				Log::WriteToConsoleAndLog(fmt::format(
				    "[kyty-bda-full-sync] unix_ms={} frame={} tick={} mapping_epoch={} caller={} reason={} shader_hash={:016x} "
				    "newly_requested_bytes={} mirror_bound_bytes_before={}{}\n",
				    unix_ms, FrameNumber(), m_command_scheduler.CurrentTick(), m_mapped_ranges_version, caller, reason,
				    cause.shader_hash, newly_requested, bound_before, detail));
			}
			const std::array<uint64_t, 3> epochs {RegionManager::CpuDirtyEpoch(),
			                                      m_buffer_cache.RegisterEpoch(), m_mapped_ranges_version};
			const bool locked_same_layout = epochs[1] == m_bda_sync_epochs[1] && epochs[2] == m_bda_sync_epochs[2];
			if ((epochs != m_bda_sync_epochs || m_buffer_cache.HasKeptPages()) &&
			    (!locked_same_layout || m_bda_synced_generation != m_bda_generation)) {
				m_bda_synced_generation = m_bda_generation;
				for (const auto& [vaddr, size]: m_bda_mapped_since_sync) {
					m_buffer_cache.ForceSynchronization(vaddr, size);
				}
				m_bda_mapped_since_sync.clear();
				m_buffer_cache.SynchronizeBuffersInRanges(m_mapped_ranges, false);
				m_bda_sync_epochs = epochs;
			}
		}
	}
	m_fault_process_pending = true;
	m_use_scan_pending      = true;
}

void RenderContext::PrepareHackMarks() {
	m_buffer_cache.PrepareFaultBuffer();
	m_hack_marks_pending = true;
}

void RenderContext::RunGarbageCollector() {
	m_frame_number++;
	m_pipeline_cache.LogPipelineUse();
#if defined(ANYPS5_KYTY)
	m_pipeline_cache.TrimIdlePipelinesUnderPressure(m_frame_number);
#endif
	m_graphics.AdvanceFrame(static_cast<uint32_t>(m_frame_number));
	if (m_frame_number % 120 == 0) {
		m_command_scheduler.TrimCommandPool();
	}
	m_descriptor_heap.TrimCompletedPools();
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_hack_marks_pending    = true;
		m_buffer_cache.ProcessFaultBuffer();
	}
	if (m_hack_marks_pending && m_buffer_cache.ProcessHackMarks()) {
		m_hack_marks_pending = false;
	}
	m_image_heap.RunGarbageCollector();
	RunUrgentCommandsWhileWaiting();
	if (m_use_scan_countdown != 0) {
		m_use_scan_countdown--;
	} else if (m_use_scan_pending) {
		m_use_scan_pending   = false;
		m_use_scan_countdown = BufferCache::USE_SCAN_PERIOD;
		m_buffer_cache.ProcessUseBuffer();
	}
	if (m_indirect_write_tables.TakePendingWrites()) {
		m_buffer_cache.ProcessWriteBuffer([this](std::span<const uint64_t> pages) {
			m_indirect_write_tables.NoteWrites(pages);
		});
		m_command_scheduler.DeferOperation([this] { m_buffer_cache.EndIndirectWrites(); });
	}
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	RunUrgentCommandsWhileWaiting();
	m_buffer_cache.RunGarbageCollector();
	RunUrgentCommandsWhileWaiting();
	m_ray_tracing->RunGarbageCollector();
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, static_cast<uintptr_t>(registration.event_id),
		    LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS,
		    reinterpret_cast<void*>(static_cast<uintptr_t>(context_id)));
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

}
