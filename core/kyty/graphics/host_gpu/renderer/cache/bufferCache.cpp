#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/shaders/guest_apertures.inc"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "gpu_tiler_shaders/buffer_scatter_spv.h"
#include "gpu_tiler_shaders/wait_reg_mem_spv.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/spscQueue.h"
#include "common/timer.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/renderer/cache/mirrorEviction.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/submitStats.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <source_location>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;

vk::Result SubmitReadbackQueue(vk::Queue queue, const vk::SubmitInfo& submit, vk::Fence fence, uint64_t needed,
                               std::source_location where = std::source_location::current()) {
	if (!SubmitStats::Enabled()) {
		return queue.submit(1, &submit, fence);
	}
	const auto start  = Common::SteadyNs();
	const auto result = queue.submit(1, &submit, fence);
	const auto end    = Common::SteadyNs();
	SubmitStats::Record({.queue           = SubmitStats::Queue::Readback,
	                     .batches         = 1,
	                     .command_buffers = submit.commandBufferCount,
	                     .waits           = submit.waitSemaphoreCount,
	                     .call_ns         = end - start,
	                     .tick            = needed,
	                     .where           = where});
	return result;
}

template <typename Flush = std::nullptr_t>
std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write,
                                        bool wait = true, Flush flush_batch = nullptr) {
	auto [mapped, offset] = staging.Map(size, alignment, wait);
	bool flushed = false;
	if constexpr (!std::is_same_v<Flush, std::nullptr_t>) {
		if (mapped == nullptr && !wait && size <= staging.Size() && flush_batch()) {
			std::tie(mapped, offset) = staging.Map(size, alignment, true);
			flushed = true;
		}
	}
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		if (flushed) scheduler.PopPendingOperations();
		return {&staging, offset};
	}
	if (flushed) scheduler.PopPendingOperations();

	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferHostOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

constexpr uint64_t ReadAheadLimit = 256 * 1024;

struct ReadbackStats {
	std::atomic<uint64_t> cp_reads {0};
	std::atomic<uint64_t> cp_ns {0};
	std::atomic<uint64_t> cp_ordered {0};
	std::atomic<uint64_t> cp_ordered_ns {0};
	std::atomic<uint64_t> cp_not_waited {0};
	std::atomic<uint64_t> other_reads {0};
	std::atomic<uint64_t> other_ns {0};
	std::atomic<uint64_t> other_gpu_bytes {0};
	std::atomic<uint64_t> other_false_sharing {0};
	std::atomic<uint64_t> cp_staged {0};
	std::atomic<uint64_t> other_replayed {0};
	std::atomic<uint64_t> other_dispatch_ns {0};
	std::atomic<uint64_t> other_wait_ns {0};
	std::atomic<uint64_t> other_release_ns {0};
	std::atomic<uint64_t> released_async {0};
	std::atomic<uint64_t> replayed_after_copy {0};
	std::atomic<uint64_t> waited_after_copy {0};
	std::atomic<bool>     line_overflow {false};
	std::atomic<int64_t>  last_line {0};
};

ReadbackStats g_readback_stats;

struct WriteBlockStats {
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> blocks {0};
	std::atomic<uint64_t> pages {0};
	std::atomic<uint64_t> uploaded {0};
	std::atomic<uint64_t> command {0};
	std::atomic<uint64_t> segment {0};
	std::atomic<uint64_t> gpu {0};
	std::atomic<uint64_t> image {0};
	std::atomic<uint64_t> buffer {0};
	std::atomic<uint64_t> other {0};
	std::atomic<uint64_t> already_open {0};
	std::atomic<uint64_t> command_image {0};
	std::atomic<uint64_t> address_bytes {0};
	std::atomic<uint64_t> address_cpu_dirty_bytes {0};
	std::atomic<uint64_t> replayed {0};
	std::atomic<uint64_t> replayed_copied {0};
	std::atomic<uint64_t> replayed_marked {0};
	std::atomic<uint64_t> replayed_read_back {0};
	std::atomic<uint64_t> replayed_kept {0};
	std::atomic<uint64_t> replayed_completions {0};
	std::atomic<uint64_t> replayed_early {0};
	std::atomic<int64_t>  last_line {0};
};

WriteBlockStats g_write_block_stats;


struct ReadbackReplay {
	bool     allowed   = false;
	bool     published = false;
	bool     copied    = false;
	uint8_t  load_size = 0;
	uint64_t begin     = 0;
	uint64_t end       = 0;
};

thread_local ReadbackReplay g_readback_replay;
alignas(8) thread_local std::array<uint8_t, 16> g_readback_load;
thread_local uint64_t g_replay_trace_id = 0;
thread_local BufferCache::ReadbackBulkStore g_readback_bulk_store {};

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

bool MirrorCheck() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_MIRROR_CHECK");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_MIRROR_CHECK: %s (0 or 1)\n", value);
		}
		return text == "1";
	}();
	return enabled;
}

std::vector<vk::BufferMemoryBarrier> CopyBarriers(std::span<const vk::BufferCopy> copies, bool source,
                                                  const vk::BufferMemoryBarrier& model) {
	constexpr size_t   MaxBarriers = 16;
	constexpr uint64_t FirstGap    = 64 * 1024;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.reserve(copies.size());
	for (const auto& copy: copies) {
		const auto offset = source ? copy.srcOffset : copy.dstOffset;
		ranges.emplace_back(offset, offset + copy.size);
	}
	std::sort(ranges.begin(), ranges.end());
	for (uint64_t gap = 0;; gap = gap == 0 ? FirstGap : gap * 4) {
		size_t count = 0;
		for (size_t index = 0; index < ranges.size(); index++) {
			if (count != 0 && ranges[index].first <= ranges[count - 1].second + gap) {
				ranges[count - 1].second = std::max(ranges[count - 1].second, ranges[index].second);
			} else {
				ranges[count++] = ranges[index];
			}
		}
		ranges.resize(count);
		if (count <= MaxBarriers) break;
	}
	std::vector<vk::BufferMemoryBarrier> barriers(ranges.size(), model);
	for (size_t index = 0; index < ranges.size(); index++) {
		barriers[index].offset = ranges[index].first;
		barriers[index].size   = ranges[index].second - ranges[index].first;
	}
	return barriers;
}

using MirrorCopy = GuestMirror::CopyDirection;

template <typename Recorder>
void CopyMirror(const GuestMirror& mirror, const Recorder& native, vk::Buffer other,
                std::span<const vk::BufferCopy> copies, MirrorCopy direction) {
	const bool download = direction == MirrorCopy::Download;
	mirror.ForEachStorageCopy(copies, direction, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		native.copyBuffer(download ? backing : other, download ? other : backing, static_cast<uint32_t>(batch.size()),
		                  batch.data());
	});
}

void RecordMirrorDownload(const GuestMirror& mirror, const CommandRecorder& native, vk::Buffer target,
                          std::span<const vk::BufferCopy> copies) {
	mirror.ForEachStorageCopy(copies, MirrorCopy::Download, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		const vk::BufferMemoryBarrier before {
		    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		    .dstAccessMask = vk::AccessFlagBits::eTransferRead,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer = backing};
		const auto barriers = CopyBarriers(batch, true, before);
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {},
		                       0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data(), 0, nullptr);
		native.copyBuffer(backing, target, static_cast<uint32_t>(batch.size()), batch.data());
	});
}

void RecordMirrorUpload(const GuestMirror& mirror, const CommandRecorder& native, vk::Buffer source,
                        std::span<const vk::BufferCopy> copies, const vk::MemoryBarrier* source_barrier = nullptr) {
	mirror.ForEachStorageCopy(copies, MirrorCopy::Upload, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		const vk::BufferMemoryBarrier before {
		    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                     vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer = backing};
		auto barriers = CopyBarriers(batch, false, before);
		const auto flags = source_barrier == nullptr ? vk::DependencyFlagBits::eByRegion : vk::DependencyFlags {};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, flags,
		                       source_barrier != nullptr ? 1u : 0u, source_barrier,
		                       static_cast<uint32_t>(barriers.size()), barriers.data(), 0, nullptr);
		native.copyBuffer(source, backing, static_cast<uint32_t>(batch.size()), batch.data());
		for (auto& after: barriers) {
			after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
			after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		}
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr,
		                       static_cast<uint32_t>(barriers.size()), barriers.data(), 0, nullptr);
	});
}

}

struct BufferCache::ReadbackTrace {
	inline static std::atomic<uint64_t> next {1};
	uint64_t id = next.fetch_add(1, std::memory_order_relaxed);
	uint64_t address, size;
	const char* thread;
	const char* access;
	const char* path = "clean";
	uint64_t writer_tick = 0, device_tick = 0, submitted = 0, wait_tick = 0;
	uint64_t dirty = 0, shader = 0, immediate = 0;
	uint64_t decoded_load_bytes = 0;
	ReadbackCopyBytes copy_bytes;
	ReadbackBulkStore bulk_store;
	bool request_dirty = false, unknown_tick = false, pending = false, device_pending = false;
	bool imported = false, resident = false, async = false;
	int64_t join = 0, ordered = 0, dispatch_queue = 0, dispatch_work = 0, dispatch_call = 0;
	int64_t timeline = 0, fence = 0, priority = 0, publish = 0;
	int64_t release_queue = 0, release_work = 0, release_call = 0, total = 0;

	ReadbackTrace(uint64_t address, uint64_t size, bool cp, bool fault, bool write)
	    : address(address), size(size), thread(cp ? "cp" : "other"),
	      access(fault ? (write ? "write_fault" : "read_fault") : (write ? "invalidate" : "read")),
	      bulk_store(fault && write ? g_readback_bulk_store : ReadbackBulkStore {}) {}

	~ReadbackTrace() {
		const auto page = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto block = Common::AlignDown(address, CommandBlocks::BlockSize);
		std::fputs(fmt::format(
		    "[kyty-readback-detail] id={} thread={} access={} addr={:#x} size={} page={:#x} block={:#x} path={} "
		    "decoded_load_bytes={} copy_bytes={} requested_page_copy_bytes={} read_ahead_copy_bytes={} "
		    "follower_copy_bytes={} "
		    "request_dirty={} dirty_bytes={} shader_bytes={} immediate_bytes={} writer_tick={} unknown_tick={} "
		    "pending={} device_tick={} device_pending={} submitted={} wait_tick={} imported={} resident={} async={} "
		    "join_ns={} ordered_ns={} dispatch_queue_ns={} dispatch_work_ns={} dispatch_call_ns={} timeline_ns={} "
		    "fence_ns={} priority_ns={} publish_ns={} release_queue_ns={} release_work_ns={} release_call_ns={} total_ns={} "
		    "bulk_store_begin={:#x} bulk_store_bytes={} bulk_store_copy_bytes={}\n",
		    id, thread, access, address, size, page, block, path, decoded_load_bytes,
		    copy_bytes.requested + copy_bytes.read_ahead + copy_bytes.followers, copy_bytes.requested,
		    copy_bytes.read_ahead, copy_bytes.followers, request_dirty, dirty, shader, immediate,
		    writer_tick, unknown_tick, pending, device_tick, device_pending, submitted, wait_tick, imported, resident,
		    async, join, ordered, dispatch_queue, dispatch_work, dispatch_call, timeline, fence, priority, publish,
		    release_queue, release_work, release_call, total, bulk_store.begin, bulk_store.size,
		    copy_bytes.bulk_store).c_str(), stderr);
	}
};

BufferCache::ReadbackBulkStore BufferCache::ExchangeReadbackBulkStore(ReadbackBulkStore store) noexcept {
	if (store.size > UINT64_MAX - store.begin) store = {};
	return std::exchange(g_readback_bulk_store, store);
}

void BufferCache::AccumulateReadbackCopies(ReadbackCopyBytes& bytes, uint64_t address, uint64_t size,
                                           uint64_t decoded_load_bytes, std::span<const vk::BufferCopy> copies,
                                           bool follower, ReadbackBulkStore bulk_store) const {
	const auto requested_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto requested_end = Common::AlignUp(address + std::max(size, decoded_load_bytes), TRACKER_PAGE_SIZE);
	for (const auto& copy: copies) {
		const auto guest = m_storage->GuestAddress(copy.srcOffset);
		const auto copy_end = copy.size > UINT64_MAX - guest ? UINT64_MAX : guest + copy.size;
		if (bulk_store.size != 0) {
			const auto bulk_begin = std::max(guest, bulk_store.begin);
			const auto bulk_end = std::min(copy_end, bulk_store.begin + bulk_store.size);
			if (bulk_begin < bulk_end) bytes.bulk_store += bulk_end - bulk_begin;
		}
		if (follower) {
			bytes.followers += copy.size;
			continue;
		}
		const auto overlap_begin = std::max(guest, requested_begin);
		const auto overlap_end = std::min(copy_end, requested_end);
		const auto requested = overlap_begin < overlap_end ? overlap_end - overlap_begin : 0;
		bytes.requested += requested;
		bytes.read_ahead += copy.size - requested;
	}
}

void BufferCache::RecordReadbackTraceState(ReadbackTrace& trace, uint64_t address, uint64_t size) {
	if (size == 0 || size > UINT64_MAX - address) return;
	const auto first = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	const auto& [shader, immediate] = *m_trace_writers;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		trace.request_dirty = m_gpu_modified_ranges.Intersects(address, size);
		m_gpu_modified_ranges.ForEachInRange(first, end - first, [&](uint64_t begin, uint64_t stop) {
			trace.dirty += stop - begin;
			const auto latest = m_write_ticks.Latest(begin, stop);
			if (latest == UINT64_MAX) trace.unknown_tick = true;
			else trace.writer_tick = std::max(trace.writer_tick, latest);
			shader.ForEachInRange(begin, stop - begin, [&](uint64_t a, uint64_t b) { trace.shader += b - a; });
			immediate.ForEachInRange(begin, stop - begin, [&](uint64_t a, uint64_t b) { trace.immediate += b - a; });
		});
	}
	trace.pending = std::ranges::any_of(m_pending_writes, [&](const auto& write) {
		return write.first < end && first < write.first + write.second;
	});
	trace.device_tick = m_device_address_tick;
	trace.device_pending = m_device_address_pending;
	trace.submitted = m_scheduler.SubmittedTick();
	trace.imported = m_host_view->Lookup(address) != 0;
	trace.resident = IsResident(address);
}

void BufferCache::CollectDownloadCopies(uint64_t vaddr, uint64_t size, std::vector<vk::BufferCopy>& copies,
                                        uint64_t& total_size, const InFlightReadback* reserve_inflight) {
	const auto& buffer = *m_storage;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept { ranges.emplace_back(address, bytes); });
	if (!ranges.empty()) {
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			for (const auto& [address, bytes]: ranges) {
				m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
				                                       "buffer download");
				m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
					while (start < end) {
						const auto chunk = m_guest_mirror->ContiguousSize(start, end - start);
						EXIT_IF(chunk == 0);
						copies.emplace_back(buffer.Offset(start), total_size, chunk);
						total_size += Common::AlignUp(chunk, 64);
						start += chunk;
					}
				});
				if (m_gpu_modified_ranges.Subtract(address, bytes)) {
					NoteGpuModifiedChange(address, bytes, false);
				}
			}
			if (reserve_inflight != nullptr && !copies.empty()) {
				m_inflight_readbacks.push_back(*reserve_inflight);
			}
		}
		for (const auto& [address, bytes]: ranges) {
			ForgetColorMetadataChecks(address, bytes);
		}
	}
	if (!copies.empty()) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	}
}

void BufferCache::ApplyPendingReplayedWrites() {
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(0, UINT64_MAX);
	}
}

template <bool async>
bool BufferCache::DownloadMemory(uint64_t vaddr, uint64_t size, ReadbackTrace* trace,
                                 const InFlightReadback* reserve_inflight) {
	KYTY_FRAME_STAGE(Readback);
	ApplyPendingReplayedWrites();
	const auto&                 buffer = *m_storage;
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	CollectDownloadCopies(vaddr, size, copies, total_size, reserve_inflight);
	if (copies.empty()) {
		return false;
	}
	CheckMirrorCopies(copies);

	if constexpr (!async) {
		if (DownloadOnReadbackQueue(copies, total_size)) {
			if (trace) {
				AccumulateReadbackCopies(trace->copy_bytes, trace->address, trace->size,
				                         trace->decoded_load_bytes, copies, false, trace->bulk_store);
				trace->path = "gpu_copy_queue";
			}
			return true;
		}
	}
	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	RecordMirrorDownload(*m_guest_mirror, native, download.buffer->Handle(), copies);
	if (trace) {
		AccumulateReadbackCopies(trace->copy_bytes, trace->address, trace->size,
		                         trace->decoded_load_bytes, copies, false, trace->bulk_store);
		if constexpr (!async) trace->path = "gpu_main_queue";
	}

	const vk::BufferMemoryBarrier after {
	    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer = download.buffer->Handle(),
	    .offset = download.offset,
	    .size = total_size};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (auto& copy: copies) {
		copy.srcOffset = buffer.GuestAddress(copy.srcOffset);
		written_begin = std::min<uint64_t>(written_begin, copy.srcOffset);
		written_end   = std::max<uint64_t>(written_end, copy.srcOffset + copy.size);
	}
	auto publish = [total_size, copies = std::move(copies),
	                download = std::move(download), resources = m_resources] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			const auto* data = download.mapped + (copy.dstOffset - download.offset);
			if (async && resources != nullptr) {
				(void)resources->PublishDeferredBufferReadback(copy.srcOffset, data, copy.size);
			} else {
				Libs::LibKernel::Memory::WriteBacking(copy.srcOffset, data, copy.size);
			}
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish), written_begin,
		                                   written_end - written_begin);
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache, RenderContext* resources)
    : m_graphics(graphics), m_scheduler(scheduler), m_resources(resources),
      m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_null_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 16),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 256 * MiB, MemoryTelemetry::Kind::Staging),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	if (const char* trace = std::getenv("KYTY_READBACK_TRACE"); trace && std::string_view(trace) == "1") {
		m_trace_writers = std::make_unique<TraceWriters>();
	}
	m_scheduler.BeginCommand();
	m_fault_manager.PrepareFaultBuffer();
	SetVulkanObjectNameF(m_graphics.device, m_null_buffer.Handle(), "Kyty.NullBuffer");
	m_null_buffer.Fill(0, 16, 0);
	if (const auto refusal = GuestMirror::Unsupported(m_graphics); !refusal.empty()) {
		EXIT("[kyty-mirror] no mirror: %s; AnyKyty keeps the guest memory the GPU reads in a sparse buffer and needs "
		     "sparseBinding, sparseResidencyBuffer and a queue that binds sparse memory\n",
		     refusal.c_str());
	}
	const std::array<uint64_t, 1> chosen {m_graphics.mirror_size};
	m_guest_mirror = m_graphics.mirror_size != 0
	                     ? std::make_unique<GuestMirror>(m_graphics, chosen, m_graphics.mirror_base, GUEST_END - m_graphics.mirror_base)
	                     : std::make_unique<GuestMirror>(m_graphics, GuestMirror::DefaultSizes, m_graphics.mirror_base, GUEST_END - m_graphics.mirror_base);
	::Log::WriteToConsoleAndLog(fmt::format("[kyty-mirror] {}\n", m_guest_mirror->Description()));
	if (!m_guest_mirror->Available()) {
		EXIT("[kyty-mirror] %s; AnyKyty keeps the guest memory the GPU reads in a sparse buffer of 64 GiB or more and "
		     "cannot run on this GPU\n",
		     m_guest_mirror->Description().c_str());
	}
	EXIT_IF(m_guest_mirror->Base() % GuestMirror::WindowSize != 0);
	SetVulkanObjectNameF(m_graphics.device, m_guest_mirror->Handle(), "Kyty.GuestMirror[size=0x{:x}]",
	                     m_guest_mirror->Size());
	m_storage = std::make_unique<Buffer>(
	    m_graphics, m_scheduler, m_guest_mirror->Base(), m_guest_mirror->Size(),
	    MirrorWindow {m_guest_mirror->Handle(), m_guest_mirror->DeviceAddress(), m_guest_mirror->Base(), m_guest_mirror.get()});
	m_host_view = std::make_unique<GuestHostView>(m_graphics, m_scheduler, m_staging_buffer, m_guest_mirror->Base(),
	                                              m_guest_mirror->GuestSpan());
	static_assert(LOWER_ADDRESS_SIZE == (1ull << GUEST_LOWER_SIZE_BITS));
	static_assert(LibKernel::Memory::kExtendedMemoryBase == (1ull << GUEST_EXTENDED_BASE_BITS));
	static_assert(LibKernel::Memory::kExtendedMemorySize == (1ull << GUEST_EXTENDED_SIZE_BITS));
	const uint64_t metadata[] {m_guest_mirror->DeviceAddress(), m_guest_mirror->Base(),
	                           m_guest_mirror->GuestSpan(), 0,
	                           FAULT_BITMAP_OFFSET / sizeof(uint32_t) | (USE_BITMAP_OFFSET / sizeof(uint32_t)) << 32u,
	                           WRITE_BITMAP_OFFSET / sizeof(uint32_t), LibKernel::Memory::kExtendedMemoryBase,
	                           LOWER_ADDRESS_SIZE, m_host_view->TableAddress()};
	static_assert(sizeof(metadata) == HOST_TABLE_OFFSET + sizeof(uint64_t) && sizeof(metadata) <= RESIDENCY_OFFSET);
	EXIT_IF(m_host_view->TableAddress() == 0);
	const auto source = m_staging_buffer.Copy(metadata, sizeof(metadata), alignof(uint64_t));
	GetFaultBuffer()->CopyFrom(m_scheduler.Current(), m_staging_buffer, source, 0, sizeof(metadata));
	m_residency_words.resize(RESIDENCY_SIZE / sizeof(uint32_t));
	m_scheduler.SetSubmitHook(
	    [](void* self, CommandBuffer& command, SubmitInfo& submit) {
		    auto* cache = static_cast<BufferCache*>(self);
		    cache->RecordMirrorCopies(command);
		    cache->SubmitGuestMirror(submit);
	    },
	    this,
	    [](void* self) { return static_cast<const BufferCache*>(self)->HasPendingMirrorWork(); });
}

BufferCache::DeviceRelease BufferCache::ReleaseDeviceMemory() {
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		m_pending_gpu_labels.clear();
		m_pending_gpu_label_count.store(0, std::memory_order_release);
	}
	m_hot_read_pages.clear();
	m_pending_proactive_pages.clear();
	DeviceRelease release;
	if (m_guest_mirror != nullptr) release.mirror = m_guest_mirror->Teardown();
	if (m_host_view != nullptr) release.imports = m_host_view->Teardown();
	return release;
}

BufferCache::~BufferCache() {
	m_scheduler.SetSubmitHook(nullptr, nullptr);
	WaitReadbackQueueCopies();
	MemoryTelemetry::Destroy(m_graphics.device, m_wait_pipeline);
	m_graphics.device.destroyPipelineLayout(m_wait_layout);
	m_graphics.device.destroyDescriptorSetLayout(m_wait_set_layout);
	m_guest_mirror->ForEachRequested(m_guest_mirror->Base(), m_guest_mirror->GuestSpan(), [this](uint64_t begin, uint64_t end) {
		if (m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
			EXIT("BufferCache: destroyed with GPU-modified memory in the mirror\n");
		}
	});
	m_storage.reset();
	m_host_view.reset();
	m_guest_mirror.reset();
	if (m_scatter_pipeline) {
		MemoryTelemetry::Destroy(m_graphics.device, m_scatter_pipeline);
	}
	if (m_scatter_layout) {
		m_graphics.device.destroyPipelineLayout(m_scatter_layout);
	}
	if (m_readback.pool) {
		m_graphics.device.destroyFence(m_readback.fence);
		MemoryTelemetry::Destroy(m_graphics.device, m_readback.pool);
	}
	for (auto& slot: m_readback_slots) {
		if (slot.queue.pool) {
			(void)m_graphics.device.waitForFences(1, &slot.queue.fence, VK_TRUE, UINT64_MAX);
			m_graphics.device.destroyFence(slot.queue.fence);
			MemoryTelemetry::Destroy(m_graphics.device, slot.queue.pool);
		}
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_gpu_modified_ranges.Empty()) {
			EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool guest_fault) {
	m_texture_cache.NoteMetadataWrite(vaddr, size);
	for (;;) {
		bool gpu_modified = false;
		m_memory_tracker.InvalidateRegion(vaddr, size, [&gpu_modified] { gpu_modified = true; });
		if (!gpu_modified) {
			return;
		}
		ReadMemory(vaddr, size, true, guest_fault);
	}
}

void BufferCache::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid memory-invalidation range\n");
	}
	m_texture_cache.NoteMetadataWrite(vaddr, size);
	bool requested = false;
	m_memory_tracker.InvalidateRegion(vaddr, size, [&] {
		if (std::exchange(requested, true)) return;
		if (GuestGpu::IsGpuThread()) {
			DiscardGpuWrites(vaddr, size);
			return;
		}
		m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size] { DiscardGpuWrites(vaddr, size); });
	});
}

void BufferCache::DiscardGpuWrites(uint64_t vaddr, uint64_t size) {
	KYTY_FRAME_STAGE(Sync);
	const auto end   = vaddr + size;
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	if (!IsRegionRegistered(vaddr, size)) {
		return;
	}
	const auto read_inflight = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return InFlightReadbackTick(first, last);
	};
	if (const auto inflight = read_inflight(); inflight != 0) {
		m_scheduler.Wait(inflight);
		m_scheduler.WaitPriorityOperations(inflight);
		std::lock_guard readback_lock(m_readback_state_mutex);
		std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) { return readback.tick <= inflight; });
	}
	for (const auto& [begin, stop]: {std::pair {first, vaddr}, std::pair {end, last}}) {
		bool intersects = false;
		if (begin < stop) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			intersects = m_gpu_modified_ranges.Intersects(begin, stop - begin);
		}
		if (!intersects) continue;
		(void)DownloadMemory<false>(begin, stop - begin);
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (m_gpu_modified_ranges.Subtract(first, last - first)) {
			NoteGpuModifiedChange(first, last - first, false);
		}
		HandOverGpuToCpu(vaddr, size, first, last);
	}
	ForgetColorMetadataChecks(first, last - first);
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		m_texture_cache.NoteMetadataWrite(vaddr, size);
		m_memory_tracker.MarkRegionAsCpuModifiedUnlessGpuDirty(vaddr, size);
	}
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size,
                                              std::vector<std::pair<uint64_t, uint64_t>>& gpu_pages) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		m_texture_cache.NoteMetadataWrite(vaddr, size);
		m_memory_tracker.MarkRegionAsCpuModifiedUnlessGpuDirty(
		    vaddr, size, [&](uint64_t begin, uint64_t bytes) { gpu_pages.emplace_back(begin, bytes); });
	}
}

BufferCache::WriteFaultOwner BufferCache::InvalidateGuestWriteFault(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	const auto page       = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto block      = Common::AlignDown(page, FaultBlockSize);
	const bool command    = m_memory_tracker.IsCommandBlock(page);
	const bool segment    = !command && m_memory_tracker.IsSegmentBlock(page);
	const bool open_block = command || segment;
	const auto owner_of   = [&](bool gpu, bool tracked) {
		return command   ? WriteFaultOwner::CommandBuffer
		       : segment ? WriteFaultOwner::CommandSegment
		       : gpu     ? WriteFaultOwner::GpuNeighbor
		       : tracked ? WriteFaultOwner::Buffer
		                 : WriteFaultOwner::Other;
	};
	const auto end  = block + FaultBlockSize;
	uint64_t   mark = TRACKER_PAGE_SIZE;
	if (!open_block && page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) && MayMarkAhead()) {
		const auto clean = m_memory_tracker.CleanGpuPrefix(page, end - page);
		if (clean > TRACKER_PAGE_SIZE) {
			mark = clean;
		}
	}
	m_texture_cache.NoteMetadataWrite(page, mark);
	auto& stats   = g_write_block_stats;
	bool  gpu_any = false;
	if (m_memory_tracker.WriteFaultFindsOpen(page, FaultBlockSize, open_block, mark, &gpu_any)) {
		stats.already_open.fetch_add(1, std::memory_order_relaxed);
		return owner_of(gpu_any, false);
	}
	const auto probe = m_memory_tracker.FaultWrite(page, FaultBlockSize, open_block, mark);
	const auto owner = owner_of(probe.gpu, probe.tracked);
	if (probe.opened != 0) {
		stats.blocks.fetch_add(1, std::memory_order_relaxed);
		stats.pages.fetch_add(probe.opened, std::memory_order_relaxed);
	}
	if (!probe.done) {
		InvalidateMemory(vaddr, 1, true);
	}
	return owner;
}

BufferCache::WriteFaultOwner BufferCache::InvalidateFaultedPage(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	static_assert(TRACKER_REGION_SIZE % FaultBlockSize == 0);
	const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	if (!GuestGpu::IsGpuThread() && !GuestGpu::IsCommandProcessorThread() &&
	    GuestRange {Common::AlignDown(page, FaultBlockSize), FaultBlockSize}.Valid()) {
		return InvalidateGuestWriteFault(vaddr);
	}
	m_memory_tracker.NoteGuestWriteFault(page);
	const auto end = Common::AlignDown(page, FaultBlockSize) + FaultBlockSize;
	if (page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) && MayMarkAhead()) {
		const auto clean = m_memory_tracker.CleanGpuPrefix(page, end - page);
		if (clean > TRACKER_PAGE_SIZE) {
			InvalidateMemory(page, clean, true);
			return WriteFaultOwner::Other;
		}
	}
	InvalidateMemory(vaddr, 1, true);
	return WriteFaultOwner::Other;
}

bool BufferCache::MayMarkAhead() const noexcept {
	return m_indirect_writes_pending.load(std::memory_order_acquire) == 0;
}

void BufferCache::CountWriteFault(WriteFaultOwner owner, bool image) {
	auto& stats = g_write_block_stats;
	stats.faults.fetch_add(1, std::memory_order_relaxed);
	if (image && (owner == WriteFaultOwner::CommandBuffer || owner == WriteFaultOwner::CommandSegment)) {
		stats.command_image.fetch_add(1, std::memory_order_relaxed);
	}
	auto& counter = owner == WriteFaultOwner::CommandBuffer    ? stats.command
	                : owner == WriteFaultOwner::CommandSegment ? stats.segment
	                : owner == WriteFaultOwner::GpuNeighbor    ? stats.gpu
	                : image                                 ? stats.image
	                : owner == WriteFaultOwner::Buffer      ? stats.buffer
	                                                        : stats.other;
	counter.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	KYTY_FRAME_STAGE(Readback);
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto publication_size = guest_fault && size == 1
	                                  ? std::max<uint64_t>(size, g_readback_replay.load_size) : size;
	if (const auto fence = m_scheduler.PendingGuestWrites(vaddr, publication_size); fence.id != 0) {
		auto& gpu = m_scheduler.Context().GetGpu();
		if (fence.regular_tick != 0 || GuestGpu::IsGpuThread() ||
		    (fence.tick >= m_scheduler.CurrentTick() && !gpu.PostReadbackCommand([this, tick = fence.tick] {
			    if (tick >= m_scheduler.CurrentTick()) m_scheduler.Flush();
		    }))) {
			gpu.SendReadbackCommandSync([this, vaddr, publication_size] {
				m_scheduler.WaitGuestWrites(vaddr, publication_size);
			});
		} else {
			m_scheduler.WaitGuestWritesUpTo(vaddr, publication_size, fence.id);
		}
	}
	if (!GuestGpu::IsGpuThread()) {
		ReadMemoryAsync(vaddr, size, is_write, guest_fault);
		return;
	}
	auto trace = m_trace_writers ? std::make_unique<ReadbackTrace>(vaddr, size, false, guest_fault, is_write) : nullptr;
	if (trace) {
		trace->thread = "gpu";
		trace->path = "gpu_clean";
		trace->decoded_load_bytes = guest_fault && size == 1 && !is_write ? g_readback_replay.load_size : 0;
	}
	const auto request_start = trace ? SteadyNs() : 0;
	m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size, is_write, guest_fault, trace = trace.get()] {
		if (trace) RecordReadbackTraceState(*trace, vaddr, size);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			if (trace) trace->path = "gpu_unregistered";
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			if (trace) trace->path = "gpu_feedback";
			return;
		}
		const auto read        = guest_fault ? ReadAheadRange(vaddr, size) : ReadAheadSpan {vaddr, size};
		const auto pages_begin = Common::AlignDown(read.begin, TRACKER_PAGE_SIZE);
		const auto pages_end   = Common::AlignUp(read.begin + read.size, TRACKER_PAGE_SIZE);
		const auto read_inflight = [&] {
			std::lock_guard readback_lock(m_readback_state_mutex);
			return InFlightReadbackTick(pages_begin, pages_end);
		};
		if (const auto inflight = read_inflight(); inflight != 0) {
			if (trace) trace->path = "gpu_inflight";
			m_scheduler.Wait(inflight);
			m_scheduler.WaitPriorityOperations(inflight);
			std::lock_guard readback_lock(m_readback_state_mutex);
			std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) {
				return readback.tick <= inflight;
			});
		}
		const bool downloaded = DownloadMemory<false>(read.begin, read.size, trace);
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			const bool clear_gpu = downloaded || !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin);
			if (clear_gpu && is_write) {
				HandOverGpuToCpu(vaddr, size, pages_begin, pages_end);
			} else if (clear_gpu) {
				UnmarkGpuModified(read.begin, read.size);
			} else if (is_write) {
				m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			}
		}
	}, false);
	if (trace) trace->total = SteadyNs() - request_start;
}

void BufferCache::ReadMemoryAsync(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	const bool command_processor = GuestGpu::IsCommandProcessorThread();
	const auto started           = SteadyNs();
	ReadMemoryAsyncTimed(vaddr, size, is_write, guest_fault, command_processor);
	auto&      stats   = g_readback_stats;
	const auto elapsed = static_cast<uint64_t>(SteadyNs() - started);
	(command_processor ? stats.cp_reads : stats.other_reads).fetch_add(1, std::memory_order_relaxed);
	(command_processor ? stats.cp_ns : stats.other_ns).fetch_add(elapsed, std::memory_order_relaxed);
}

void BufferCache::AllowReplayAfterReadback(uint8_t load_size) noexcept {
	g_readback_replay = {.allowed = true, .load_size = load_size};
	g_replay_trace_id = 0;
}

bool BufferCache::TakeReplayAfterReadback(uint64_t* begin, uint64_t* end, const uint8_t** copied) noexcept {
	const auto replay = std::exchange(g_readback_replay, {});
	*begin            = replay.begin;
	*end              = replay.end;
	*copied           = replay.copied ? g_readback_load.data() + replay.begin % 8 : nullptr;
	return replay.published;
}

void BufferCache::NoteReplayAfterReadback(bool replayed) noexcept {
	(replayed ? g_readback_stats.replayed_after_copy : g_readback_stats.waited_after_copy)
	    .fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::WaitReadbackRelease() {
	const auto id = std::exchange(g_replay_trace_id, 0);
	const auto start = id ? SteadyNs() : 0;
	m_scheduler.Context().GetGpu().SendReadbackCommandSync([] {});
	if (id) {
		std::fprintf(stderr, "[kyty-readback-replay] id=%" PRIu64 " wait_ns=%" PRId64 "\n", id, SteadyNs() - start);
	}
}

void BufferCache::NoteReplayedRead() {
	g_readback_stats.other_replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteStagedCommandProcessorRead() {
	g_readback_stats.cp_staged.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::LogWriteBlockSummary() {
	auto&      stats = g_write_block_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto faults   = stats.faults.exchange(0, std::memory_order_relaxed);
	const auto blocks   = stats.blocks.exchange(0, std::memory_order_relaxed);
	const auto pages    = stats.pages.exchange(0, std::memory_order_relaxed);
	const auto uploaded = stats.uploaded.exchange(0, std::memory_order_relaxed);
	const auto command  = stats.command.exchange(0, std::memory_order_relaxed);
	const auto segment  = stats.segment.exchange(0, std::memory_order_relaxed);
	const auto gpu      = stats.gpu.exchange(0, std::memory_order_relaxed);
	const auto image    = stats.image.exchange(0, std::memory_order_relaxed);
	const auto buffer   = stats.buffer.exchange(0, std::memory_order_relaxed);
	const auto other    = stats.other.exchange(0, std::memory_order_relaxed);
	const auto open     = stats.already_open.exchange(0, std::memory_order_relaxed);
	const auto cmd_img  = stats.command_image.exchange(0, std::memory_order_relaxed);
	const auto opened   = RegionManager::TakeOpenedUploadBytes();
	const auto written  = MemoryTracker::TakeWrittenUploadStats();
	const auto tracker  = TrackingSpinLock::TakeContention(SpinLockClass::Tracker);
	const auto pagelock = TrackingSpinLock::TakeContention(SpinLockClass::Pages);
	const auto textures = TrackingSpinLock::TakeContention(SpinLockClass::Textures);
	const auto others   = TrackingSpinLock::TakeContention(SpinLockClass::Other);
	const auto seconds  = static_cast<double>(now - last) / 1e9;
	const auto address  = stats.address_bytes.exchange(0, std::memory_order_relaxed);
	const auto dirty    = stats.address_cpu_dirty_bytes.exchange(0, std::memory_order_relaxed);
	const auto replayed = stats.replayed.exchange(0, std::memory_order_relaxed);
	const auto copied   = stats.replayed_copied.exchange(0, std::memory_order_relaxed);
	const auto marked   = stats.replayed_marked.exchange(0, std::memory_order_relaxed);
	const auto read_back = stats.replayed_read_back.exchange(0, std::memory_order_relaxed);
	const auto kept      = stats.replayed_kept.exchange(0, std::memory_order_relaxed);
	const auto completions = stats.replayed_completions.exchange(0, std::memory_order_relaxed);
	const auto early       = stats.replayed_early.exchange(0, std::memory_order_relaxed);
	if (replayed + completions != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-write-replay] summary of the last {:.0f} s: {} guest stores on pages the GPU wrote elsewhere replayed on the "
		    "backing view without waiting for a readback, {} writes the CPU completed for the GPU (labels, DMA immediates, "
		    "EOP data, counters) on such pages queued for the GPU copy, {} of all these taken early by a command reading "
		    "them; on the execution thread, {} merged ranges copied to the GPU copy ({} of them over bytes a GPU write noted "
		    "after the store), {} marked written because their page had no GPU bytes left, {} read back because no copy "
		    "could be made\n",
		    seconds, replayed, completions, early, copied, kept, marked, read_back));
	}
	if (address != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-address-writes] summary of the last {:.0f} s: {:.1f} MiB of resident mirror pages written by shaders through "
		    "device addresses when the write bitmap was read, {:.1f} MiB of them already written by the CPU since\n",
		    seconds, static_cast<double>(address) / (1 << 20), static_cast<double>(dirty) / (1 << 20)));
	}
	if (tracker.waits + pagelock.waits + textures.waits + others.waits != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-locks] summary of the last {:.0f} s: contended acquisitions of a TrackingSpinLock and time spent waiting: "
		    "{} on tracker regions ({:.1f} ms), {} on page manager regions ({:.1f} ms), {} on the texture cache ({:.1f} ms), {} "
		    "on others ({:.1f} ms)\n",
		    seconds, tracker.waits, static_cast<double>(tracker.ns) / 1e6, pagelock.waits,
		    static_cast<double>(pagelock.ns) / 1e6, textures.waits, static_cast<double>(textures.ns) / 1e6, others.waits,
		    static_cast<double>(others.ns) / 1e6));
	}
	if (faults == 0 && uploaded == 0 && written.uploads == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-write-blocks] summary of the last {:.0f} s: {} guest write faults, {} opened their 64 KiB block ({} clean pages "
	    "marked written with them), {} left to the page path; {:.1f} MiB of buffer uploads; faults by owner, first match: {} in "
	    "a command buffer the CP read, {} elsewhere in a command buffer segment, {} in a block with a page the GPU wrote, {} "
	    "watched by an image or texture, {} in a buffer of the cache, {} other; {:.1f} MiB of pages opened with a block handed "
	    "to uploads; {} found their page already open, {} in command memory also watched by an image or table; {} uploads of "
	    "buffers the GPU writes, {} copies made again for pages the guest wrote during the copy, {} uploads that kept the "
	    "region locks through the copy\n",
	    seconds, faults, blocks, pages, faults - std::min(faults, blocks),
	    static_cast<double>(uploaded) / (1024.0 * 1024.0), command, segment, gpu, image, buffer, other,
	    static_cast<double>(opened) / (1024.0 * 1024.0), open, cmd_img, written.uploads, written.again, written.locked));
}

void BufferCache::LogReadbackSummary() {
	LogWriteBlockSummary();
	auto&      stats = g_readback_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto cp_reads    = stats.cp_reads.exchange(0, std::memory_order_relaxed);
	const auto other_reads = stats.other_reads.exchange(0, std::memory_order_relaxed);
	const auto cp_ns       = stats.cp_ns.exchange(0, std::memory_order_relaxed);
	const auto other_ns    = stats.other_ns.exchange(0, std::memory_order_relaxed);
	const auto ordered     = stats.cp_ordered.exchange(0, std::memory_order_relaxed);
	const auto ordered_ns  = stats.cp_ordered_ns.exchange(0, std::memory_order_relaxed);
	const auto not_waited  = stats.cp_not_waited.exchange(0, std::memory_order_relaxed);
	const auto gpu_bytes   = stats.other_gpu_bytes.exchange(0, std::memory_order_relaxed);
	const auto false_share = stats.other_false_sharing.exchange(0, std::memory_order_relaxed);
	const auto staged      = stats.cp_staged.exchange(0, std::memory_order_relaxed);
	const auto replayed    = stats.other_replayed.exchange(0, std::memory_order_relaxed);
	const auto dispatch_ns = stats.other_dispatch_ns.exchange(0, std::memory_order_relaxed);
	const auto wait_ns     = stats.other_wait_ns.exchange(0, std::memory_order_relaxed);
	const auto release_ns  = stats.other_release_ns.exchange(0, std::memory_order_relaxed);
	const auto async_rel   = stats.released_async.exchange(0, std::memory_order_relaxed);
	const auto replayed_cp = stats.replayed_after_copy.exchange(0, std::memory_order_relaxed);
	const auto waited_cp   = stats.waited_after_copy.exchange(0, std::memory_order_relaxed);
	if (cp_reads + other_reads + staged + replayed == 0) {
		return;
	}
	const auto seconds = [](uint64_t ns) { return static_cast<double>(ns) / 1e9; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-readback] summary of the last {:.0f} s: command processor {} readbacks in {:.3f} s ({} after the "
	    "operations it is ordered after only, {:.3f} s waiting for them, {} operations not waited for), {} register "
	    "tables read without a fault; other threads {} readbacks in {:.3f} s ({} of faulted reads on bytes the GPU "
	    "wrote, {} on other bytes of a GPU written page, {} on other bytes replayed on the backing view without a readback; "
	    "{:.3f} s handing them to the execution thread, {:.3f} s waiting for the GPU copy, {:.3f} s releasing them through "
	    "the execution thread; {} released without waiting, the faulted instruction replayed on the copy {} times and "
	    "waiting for the release {} times){}\n",
	    seconds(static_cast<uint64_t>(now - last)), cp_reads, seconds(cp_ns), ordered, seconds(ordered_ns), not_waited,
	    staged, other_reads, seconds(other_ns), gpu_bytes, false_share, replayed, seconds(dispatch_ns), seconds(wait_ns),
	    seconds(release_ns), async_rel, replayed_cp, waited_cp,
	    stats.line_overflow.load(std::memory_order_relaxed) ? "; GPU line table overflowed" : ""));
}

void BufferCache::ReadMemoryAsyncTimed(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault,
                                       bool command_processor) {
	KYTY_FRAME_STAGE(Readback);
	auto&             gpu         = m_scheduler.Context().GetGpu();
	uint64_t          tick        = 0;
	uint64_t          read_begin  = vaddr;
	uint64_t          read_size   = size;
	uint64_t          pages_begin = 0;
	uint64_t          pages_end   = 0;
	ReadbackQueueRead queue_read;
	std::vector<ReadbackPublication::Ticket> joined_publications;
	const auto request_start = m_trace_writers ? SteadyNs() : 0;
	auto trace = m_trace_writers ? std::make_shared<ReadbackTrace>(vaddr, size, command_processor, guest_fault, is_write) : nullptr;
	uint64_t cp_forward_limit = 0;
	if (command_processor) {
		const auto faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		const auto started        = SteadyNs();
		const auto skipped        = gpu.WaitForOrderedOperations(faulting_begin, faulting_end);
		auto& stats = g_readback_stats;
		if (trace) trace->ordered = SteadyNs() - started;
		stats.cp_ordered.fetch_add(1, std::memory_order_relaxed);
		stats.cp_ordered_ns.fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
		stats.cp_not_waited.fetch_add(skipped, std::memory_order_relaxed);
		if (guest_fault && !is_write) {
			const auto cap =
			    UINT64_MAX - faulting_end < ReadAheadLimit ? UINT64_MAX : faulting_end + ReadAheadLimit;
			cp_forward_limit = gpu.UnorderedForwardLimit(faulting_end, cap);
		}
	}
	const bool page_fault  = guest_fault && size == 1;
	const bool single_page = guest_fault && !command_processor && size != 0 &&
	                         Common::AlignDown(vaddr, TRACKER_PAGE_SIZE) ==
	                             Common::AlignDown(vaddr + size - 1, TRACKER_PAGE_SIZE);
	const auto load_size = page_fault && !is_write ? g_readback_replay.load_size : 0;
	if (trace) trace->decoded_load_bytes = load_size;
	bool joined = false;
	if (single_page) {
		const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		for (const auto& slot: m_readback_slots) {
			if (auto previous = slot.publication.Find(page)) {
				const auto start = trace ? SteadyNs() : 0;
				ReadbackPublication::Wait(previous);
				if (trace) trace->join += SteadyNs() - start;
				joined = true;
			}
		}
	}
	if (!m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		if (trace) {
			trace->path  = joined ? "joined_copy" : "clean_fault";
			trace->total = SteadyNs() - request_start;
		}
		return;
	}
	if (guest_fault && !command_processor && size != 0) {
		const auto fault_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto fault_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		uint64_t   pre_tick    = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			pre_tick = FindInFlightReadback(fault_begin, fault_end, joined_publications);
			if (pre_tick != 0 || joined_publications.empty() ||
			    m_gpu_modified_ranges.Intersects(fault_begin, fault_end - fault_begin)) {
				joined_publications.clear();
			}
		}
		if (!joined_publications.empty()) {
			const auto join_start = trace ? SteadyNs() : 0;
			for (const auto& publication: joined_publications) {
				ReadbackPublication::Wait(publication);
			}
			if (trace) {
				trace->path = "joined_inflight";
				trace->join += SteadyNs() - join_start;
				trace->total = SteadyNs() - request_start;
			}
			return;
		}
	}
	bool capture_load = false;
	auto&      split          = g_readback_stats;
	const auto dispatch_start = SteadyNs();
	const auto note_split     = [&](std::atomic<uint64_t>& counter, int64_t since) {
		if (!command_processor) {
			counter.fetch_add(static_cast<uint64_t>(SteadyNs() - since), std::memory_order_relaxed);
		}
	};
	const auto prepare = [&] {
		if (trace) RecordReadbackTraceState(*trace, vaddr, size);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			if (trace) trace->path = "unregistered";
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			if (trace) trace->path = "feedback";
			return;
		}
		const auto read = !guest_fault ? ReadAheadSpan {vaddr, size}
		                  : command_processor
		                      ? ReadAheadSpan {vaddr, is_write ? size : ReadAheadCpSize(vaddr, size, cp_forward_limit)}
		                      : ReadAheadRange(vaddr, size);
		read_begin   = read.begin;
		read_size    = read.size;
		pages_begin  = Common::AlignDown(read_begin, TRACKER_PAGE_SIZE);
		pages_end    = Common::AlignUp(read_begin + read_size, TRACKER_PAGE_SIZE);
		bool joined_clean = false;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			tick = FindInFlightReadback(pages_begin, pages_end, joined_publications);
			if (guest_fault && tick == 0 && !joined_publications.empty() &&
			    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
				joined_clean = true;
			} else if (!joined_publications.empty()) {
				tick = std::max(tick, InFlightReadbackTick(pages_begin, pages_end));
				joined_publications.clear();
			}
		}
		if (joined_clean) {
			if (trace) trace->path = "joined_inflight";
			m_readback_count++;
			return;
		}
		if (trace && tick != 0) trace->path = "inflight";
		m_readback_count++;
		const bool guest_read = guest_fault && !is_write;
		if (guest_read && !command_processor) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			(m_gpu_modified_ranges.Intersects(vaddr, size) ? g_readback_stats.other_gpu_bytes
			                                                : g_readback_stats.other_false_sharing)
			    .fetch_add(1, std::memory_order_relaxed);
		}
		const InFlightReadback main_inflight {pages_begin, pages_end, m_scheduler.CurrentTick(), 0, {}};
		if (tick == 0 &&
		    StartReadbackQueueRead(read_begin, read_size, pages_begin, pages_end, queue_read,
		                           guest_read && !command_processor)) {
			if (trace) {
				trace->path = "copy_queue";
				AccumulateReadbackCopies(trace->copy_bytes, vaddr, size, load_size, queue_read.copies, false,
				                         trace->bulk_store);
				for (const auto& follower: queue_read.followers) {
					AccumulateReadbackCopies(trace->copy_bytes, vaddr, size, load_size, follower.copies, true,
					                         trace->bulk_store);
				}
			}
			tick = queue_read.recorded;
			capture_load = (load_size == 4 || load_size == 8) && load_size <= pages_end - vaddr &&
			               !m_texture_cache.IsRegionGpuModified(vaddr, load_size);
		} else if (DownloadMemory<true>(read_begin, read_size, trace.get(), &main_inflight)) {
			if (trace) trace->path = "main_queue";
			tick = std::max(tick, main_inflight.tick);
		}
		if (guest_read) {
			NoteGuestReadPages(pages_begin, pages_end);
		}
		if (tick == 0) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
			return;
		}
		if (queue_read.slot == nullptr && tick >= m_scheduler.CurrentTick()) {
			if (!gpu.DeferUrgentFlush(tick)) {
				m_scheduler.Flush();
			}
		}
	};
	gpu.SendReadbackCommandSync([&] {
		const auto begin = trace ? SteadyNs() : 0;
		prepare();
		if (trace) {
			trace->dispatch_queue = begin - dispatch_start;
			trace->dispatch_work = SteadyNs() - begin;
		}
	});
	if (trace) trace->dispatch_call = SteadyNs() - dispatch_start;
	note_split(split.other_dispatch_ns, dispatch_start);
	if (!joined_publications.empty()) {
		const auto join_start = trace ? SteadyNs() : 0;
		for (const auto& publication: joined_publications) {
			ReadbackPublication::Wait(publication);
		}
		if (trace) {
			trace->join += SteadyNs() - join_start;
			trace->total = SteadyNs() - request_start;
		}
		return;
	}
	if (tick == 0) {
		if (trace) trace->total = SteadyNs() - request_start;
		return;
	}
	const auto release      = [&](Common::UniqueFunction<void>&& operation) {
		const auto release_start = SteadyNs();
		if (trace) {
			operation = [trace, release_start, run = std::move(operation)]() mutable {
				const auto begin = SteadyNs();
				run();
				trace->release_queue = begin - release_start;
				trace->release_work = SteadyNs() - begin;
			};
		}
		const bool replay_after = g_readback_replay.allowed && !is_write &&
		                          (!command_processor || (capture_load && g_readback_replay.copied));
		if (replay_after && gpu.PostReadbackCommand(std::move(operation))) {
			if (trace) {
				trace->async = true;
				g_replay_trace_id = trace->id;
			}
			g_readback_replay.published = true;
			g_readback_replay.begin     = g_readback_replay.copied ? vaddr : pages_begin;
			g_readback_replay.end       = g_readback_replay.copied ? vaddr + load_size : pages_end;
			split.released_async.fetch_add(1, std::memory_order_relaxed);
		} else {
			gpu.SendReadbackCommandSync(std::move(operation));
		}
		if (trace) trace->release_call = SteadyNs() - release_start;
		note_split(split.other_release_ns, release_start);
	};
	const auto wait_start     = SteadyNs();
	const bool direct_release = !command_processor && !(g_readback_replay.allowed && !is_write);
	if (queue_read.slot != nullptr) {
		FinishReadbackQueueRead(queue_read, trace.get(), vaddr, capture_load ? load_size : 0);
		note_split(split.other_wait_ns, wait_start);
		if (direct_release) {
			const auto release_start = SteadyNs();
			CompleteReadbackQueueRelease(vaddr, size, pages_begin, pages_end, is_write, queue_read.slot,
			                             queue_read.publication, queue_read.recorded, queue_read.batch_id,
			                             queue_read.followers);
			if (trace) {
				trace->release_call = SteadyNs() - release_start;
				trace->release_work = trace->release_call;
			}
			note_split(split.other_release_ns, release_start);
		} else {
			release([this, vaddr, size, pages_begin, pages_end, is_write, slot = queue_read.slot,
			         publication = queue_read.publication, recorded = queue_read.recorded,
			         batch_id = queue_read.batch_id, followers = std::move(queue_read.followers)] {
				CompleteReadbackQueueRelease(vaddr, size, pages_begin, pages_end, is_write, slot, publication,
				                             recorded, batch_id, followers);
			});
		}
	} else {
		m_scheduler.GetMasterSemaphore().Wait(tick);
		const auto ready = trace ? SteadyNs() : 0;
		m_scheduler.WaitPriorityOperations(tick);
		if (trace) {
			trace->wait_tick = tick;
			trace->timeline  = ready - wait_start;
			trace->priority  = SteadyNs() - ready;
		}
		note_split(split.other_wait_ns, wait_start);
		if (direct_release) {
			const auto release_start = SteadyNs();
			CompleteMainQueueRelease(vaddr, size, pages_begin, pages_end, tick, is_write);
			if (trace) {
				trace->release_call = SteadyNs() - release_start;
				trace->release_work = trace->release_call;
			}
			note_split(split.other_release_ns, release_start);
		} else {
			release([this, vaddr, size, pages_begin, pages_end, tick, is_write] {
				CompleteMainQueueRelease(vaddr, size, pages_begin, pages_end, tick, is_write);
			});
		}
	}
	if (trace) trace->total = SteadyNs() - request_start;
}

void BufferCache::NoteGuestReadPages(uint64_t pages_begin, uint64_t pages_end) {
	const auto read = ++m_guest_reads;
	for (auto page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		auto found = std::ranges::find(m_guest_read_pages, page, &GuestReadPage::page);
		if (found == m_guest_read_pages.end()) {
			if (m_guest_read_pages.size() >= MaxGuestReadPages) {
				found = std::ranges::min_element(m_guest_read_pages, {}, &GuestReadPage::read);
				m_hot_read_pages.erase(found->page);
			} else {
				found = m_guest_read_pages.emplace(m_guest_read_pages.end());
			}
			found->page = page;
			found->hits = 0;
		}
		found->read = read;
		if (found->hits < UINT32_MAX) {
			++found->hits;
		}
		if (found->hits >= 4) {
			m_hot_read_pages.insert(page);
		}
	}
}

void BufferCache::NoteProactiveWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_hot_read_pages.empty()) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	if (end - vaddr <= 256 * 1024) {
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
		for (auto page = first; page < last; page += TRACKER_PAGE_SIZE) {
			if (m_hot_read_pages.contains(page)) {
				m_pending_proactive_pages.push_back(page);
			}
		}
		return;
	}
	for (const auto page: m_hot_read_pages) {
		if (page < end && vaddr < page + TRACKER_PAGE_SIZE) {
			m_pending_proactive_pages.push_back(page);
		}
	}
}

bool BufferCache::StartReadbackQueueRead(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                         ReadbackQueueRead& read, bool followers) {
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	ApplyPendingReplayedWrites();
	uint64_t needed  = m_device_address_tick;
	bool     unknown = false;
	bool     written = false;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		m_gpu_modified_ranges.ForEachInRange(pages_begin, pages_end - pages_begin, [&](uint64_t start,
		                                                                              uint64_t end) {
			const auto latest = m_write_ticks.Latest(start, end);
			unknown |= latest == UINT64_MAX;
			needed  = std::max(needed, latest);
			written = true;
			for (const auto& [pending, bytes]: m_pending_writes) {
				unknown |= pending < end && start < pending + bytes;
			}
		});
	}
	if (!written || unknown || needed > m_scheduler.SubmittedTick()) {
		return false;
	}
	ReadbackQueueSlot* slot = nullptr;
	for (auto& candidate: m_readback_slots) {
		if (!candidate.busy.load(std::memory_order_acquire)) {
			slot = &candidate;
			break;
		}
	}
	if (slot == nullptr) {
		return false;
	}
	read.copies.clear();
	read.followers.clear();
	read.total_size = 0;
	read.batch_id   = 0;
	read.recorded   = m_scheduler.CurrentTick();
	if (++m_next_readback_batch == 0) {
		++m_next_readback_batch;
	}
	const uint64_t batch_id = m_next_readback_batch;
	read.batch_id           = batch_id;
	const InFlightReadback primary_inflight {pages_begin, pages_end, read.recorded, batch_id, {}};
	CollectDownloadCopies(vaddr, size, read.copies, read.total_size, &primary_inflight);
	if (read.copies.empty()) {
		return false;
	}
	if (followers) {
		std::erase_if(m_guest_read_pages, [&](const GuestReadPage& entry) {
			if (entry.read + GuestReadPageLifetime < m_guest_reads) {
				m_hot_read_pages.erase(entry.page);
				return true;
			}
			return false;
		});
		for (const auto& entry: m_guest_read_pages) {
			const auto page = entry.page;
			const auto end  = page + TRACKER_PAGE_SIZE;
			if ((page < pages_end && pages_begin < end) ||
			    m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			if (!Holds(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			uint64_t latest       = m_device_address_tick;
			bool     page_unknown = false;
			bool     page_eligible = false;
			{
				std::lock_guard readback_lock(m_readback_state_mutex);
				if (m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
				    InFlightReadbackTick(page, end) == 0) {
					page_eligible = true;
					m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE,
					                                     [&](uint64_t start, uint64_t finish) {
						                                     const auto tick = m_write_ticks.Latest(start, finish);
						                                     page_unknown |= tick == UINT64_MAX;
						                                     latest = std::max(latest, tick);
						                                     for (const auto& [pending, bytes]: m_pending_writes) {
							                                     page_unknown |=
							                                         pending < finish && start < pending + bytes;
						                                     }
					                                     });
				}
			}
			if (!page_eligible || page_unknown || latest > m_scheduler.SubmittedTick() ||
			    (latest > needed && !m_scheduler.IsFree(latest))) {
				continue;
			}
			auto& follower = read.followers.emplace_back();
			const InFlightReadback follower_inflight {page, end, read.recorded, batch_id, {}};
			CollectDownloadCopies(page, TRACKER_PAGE_SIZE, follower.copies, read.total_size, &follower_inflight);
			if (follower.copies.empty()) {
				read.followers.pop_back();
				continue;
			}
			follower.page = page;
			needed        = std::max(needed, latest);
		}
	}
	CheckMirrorCopies(read.copies);
	std::vector<vk::BufferCopy> regions = read.copies;
	for (const auto& follower: read.followers) {
		CheckMirrorCopies(follower.copies);
		regions.insert(regions.end(), follower.copies.begin(), follower.copies.end());
	}
	read.storage_copies.clear();
	m_guest_mirror->ForEachStorageCopy(regions, GuestMirror::CopyDirection::Download,
	                                   [&](vk::Buffer source, std::span<const vk::BufferCopy> batch) {
		                                   read.storage_copies.push_back({source, {batch.begin(), batch.end()}});
	                                   });
	auto& queue  = slot->queue;
	auto& device = m_graphics.device;
	if (!queue.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		vk::FenceCreateInfo fence_info {};
		fence_info.flags = vk::FenceCreateFlagBits::eSignaled;
		if (MemoryTelemetry::Create(device, pool_info, queue.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = queue.pool,
		     device.allocateCommandBuffers(&allocate, &queue.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &queue.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!queue.staging || queue.staging->Size() < read.total_size) {
		queue.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(read.total_size, 1024 * 1024), 1024 * 1024));
	}
	read.slot   = slot;
	read.needed = needed;
	std::vector<uint64_t> follower_pages;
	if (!read.followers.empty()) {
		follower_pages.reserve(read.followers.size());
		for (const auto& follower: read.followers) {
			follower_pages.push_back(follower.page);
		}
	}
	read.publication = slot->publication.Begin(pages_begin, pages_end, std::move(follower_pages));
	slot->busy.store(true, std::memory_order_release);
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (auto& readback: m_inflight_readbacks) {
			if (readback.batch_id == batch_id && !readback.publication) {
				readback.publication = read.publication;
			}
		}
	}
	m_scheduler.DeferHostOperation(
	    [request = read.publication] { request->copied.wait(false, std::memory_order_acquire); }, true);
	return true;
}

void BufferCache::WaitReadbackQueueCopies() {
	for (auto& slot: m_readback_slots) {
		if (const auto publication = slot.publication.Current()) {
			publication->copied.wait(false, std::memory_order_acquire);
		}
		while (slot.busy.load(std::memory_order_acquire)) {
			if (const auto publication = slot.publication.Current()) {
				publication->copied.wait(false, std::memory_order_acquire);
			} else {
				std::this_thread::yield();
			}
		}
	}
}

void BufferCache::ReadbackQueue::Finish(GraphicContext& graphics) {
	const bool oversized = staging->Size() > 16 * MiB;
	if (oversized) {
		staging.reset();
	}
	if (++completed == 256 || oversized) {
		EXIT_IF(graphics.device.resetCommandPool(pool, vk::CommandPoolResetFlagBits::eReleaseResources) != vk::Result::eSuccess);
		completed = 0;
	}
}

void BufferCache::FinishReadbackQueueRead(ReadbackQueueRead& read, ReadbackTrace* trace, uint64_t fault, uint8_t load_size) {
	KYTY_FRAME_STAGE(Readback);
	auto&      device  = m_graphics.device;
	auto&      queue   = read.slot->queue;
	const auto command = queue.command;
	(void)device.resetFences(1, &queue.fence);
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	const auto staging_handle = queue.staging->Handle();
	vk::MemoryBarrier before {};
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer,
	                        {}, 1, &before, 0, nullptr, 0, nullptr);
	for (const auto& batch: read.storage_copies) {
		command.copyBuffer(batch.source, staging_handle, static_cast<uint32_t>(batch.copies.size()),
		                   batch.copies.data());
	}
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = staging_handle;
	after.offset              = 0;
	after.size                = read.total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	int64_t start = 0;
	if (trace) {
		start            = SteadyNs();
		trace->wait_tick = read.needed;
	}
	if (read.needed != 0) {
		m_scheduler.GetMasterSemaphore().Wait(read.needed);
	}
	if (trace) {
		const auto ready = SteadyNs();
		trace->timeline  = ready - start;
		start            = ready;
	}
	vk::SubmitInfo submit {};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	{
		std::lock_guard submit_lock(m_readback_queue_mutex);
		if (const auto result = SubmitReadbackQueue(m_graphics.readback_queue, submit, queue.fence, read.needed);
		    result != vk::Result::eSuccess) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkQueueSubmit", "readback", read.needed);
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
	if (const auto result = device.waitForFences(1, &queue.fence, VK_TRUE, UINT64_MAX); result != vk::Result::eSuccess) {
		GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkWaitForFences", "readback", read.needed);
		EXIT("BufferCache: readback queue wait failed\n");
	}
	read.publication->gpu_copied.store(true, std::memory_order_release);
	read.publication->gpu_copied.notify_all();
	const auto ready = trace ? SteadyNs() : 0;
	m_scheduler.WaitPriorityOperations(read.needed);
	if (trace) {
		trace->fence = ready - start;
		start = SteadyNs();
		trace->priority = start - ready;
	}
	queue.staging->Invalidate(0, read.total_size);
	const auto* mapped = queue.staging->Mapped().data();
	for (const auto& copy: read.copies) {
		const auto guest = m_storage->GuestAddress(copy.srcOffset);
		const auto* data = mapped + copy.dstOffset;
		Libs::LibKernel::Memory::WriteBacking(guest, data, copy.size);
		if (load_size && guest <= fault && load_size <= copy.size && fault - guest <= copy.size - load_size) {
			std::memcpy(g_readback_load.data() + fault % 8, data + (fault - guest), load_size);
			g_readback_replay.copied = true;
		}
	}
	for (const auto& follower: read.followers) {
		for (const auto& copy: follower.copies) {
			Libs::LibKernel::Memory::WriteBacking(m_storage->GuestAddress(copy.srcOffset), mapped + copy.dstOffset, copy.size);
		}
	}
	queue.Finish(m_graphics);
	read.slot->busy.store(false, std::memory_order_release);
	read.publication->copied.store(true, std::memory_order_release);
	read.publication->copied.notify_all();
	if (trace) trace->publish = SteadyNs() - start;
}

uint64_t BufferCache::InFlightReadbackTick(uint64_t begin, uint64_t end) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			tick = std::max(tick, readback.tick);
		}
	}
	return tick;
}

uint64_t BufferCache::FindInFlightReadback(uint64_t begin, uint64_t end,
                                           std::vector<ReadbackPublication::Ticket>& publications) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			if (readback.publication) {
				if (readback.publication->superseded.load(std::memory_order_acquire)) {
					continue;
				}
				if (std::find(publications.begin(), publications.end(), readback.publication) == publications.end()) {
					publications.push_back(readback.publication);
				}
			} else {
				tick = std::max(tick, readback.tick);
			}
		}
	}
	return tick;
}

struct BufferCache::CopyFeedback {
	static constexpr uint64_t SlotSize  = 64 * 1024;
	static constexpr size_t   SlotCount = 512;
	struct Slot {
		uint64_t address = 0, size = 0, tick = 0, mapping_epoch = 0;
	};
	Buffer                      download;
	std::array<Slot, SlotCount> slots {};
	std::vector<std::pair<uint64_t, size_t>> index;
	size_t                                   cursor = 0;
	[[nodiscard]] auto UpperBound(uint64_t address) {
		return std::upper_bound(index.begin(), index.end(), address,
		                        [](uint64_t value, const auto& entry) { return value < entry.first; });
	}
	[[nodiscard]] auto LowerBound(uint64_t address) {
		return std::lower_bound(index.begin(), index.end(), address,
		                        [](const auto& entry, uint64_t value) { return entry.first < value; });
	}
	bool Erase(uint64_t address) {
		const auto it = LowerBound(address);
		if (it == index.end() || it->first != address) return false;
		index.erase(it);
		return true;
	}
	bool Insert(uint64_t address, size_t slot) {
		const auto it = LowerBound(address);
		if (it != index.end() && it->first == address) return false;
		index.insert(it, {address, slot});
		return true;
	}
	std::array<uint16_t, 4096> granules {};
	void                       Count(const Slot& slot, int delta) {
		for (uint64_t g = slot.address >> 24u; g <= (slot.address + slot.size - 1) >> 24u; ++g)
			granules[g & 4095u] = static_cast<uint16_t>(granules[g & 4095u] + delta);
	}
	[[nodiscard]] bool MayOverlap(uint64_t vaddr, uint64_t size) const {
		const uint64_t first = vaddr >> 24u, last = (vaddr + size - 1) >> 24u;
		if (size == 0 || last - first >= granules.size()) return true;
		for (uint64_t g = first; g <= last; ++g)
			if (granules[g & 4095u] != 0) return true;
		return false;
	}
	CopyFeedback(GraphicContext& graphics, CommandScheduler& scheduler)
	    : download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	               SlotCount * SlotSize) {
		const auto atom = graphics.physical_device_properties.limits.nonCoherentAtomSize;
		EXIT_IF(atom == 0 || SlotSize % atom != 0);
	}
};

void BufferCache::InvalidateCopyFeedback(uint64_t vaddr, uint64_t size) noexcept {
	if (!m_copy_feedback || m_copy_feedback->index.empty()) return;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size)) return;
	auto it = feedback.LowerBound(vaddr);
	if (it != feedback.index.begin()) {
		const auto  prior = std::prev(it);
		const auto& slot  = feedback.slots[prior->second];
		if (slot.address + slot.size > vaddr) it = prior;
	}
	auto last = it;
	for (; last != feedback.index.end() && last->first < vaddr + size; ++last) {
		feedback.Count(feedback.slots[last->second], -1);
		feedback.slots[last->second].address = 0;
	}
	feedback.index.erase(it, last);
	m_copy_feedback_entries = feedback.index.size();
}

void BufferCache::ScheduleCopyFeedback(uint64_t vaddr, uint64_t size) {
	if (m_resources == nullptr) return;
	const auto mapping_epoch = m_resources->MappingEpoch();
	const auto contains_gpu_dirty = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return m_gpu_modified_ranges.Contains(vaddr, size);
	};
	if (size == 0 || !GuestRange {vaddr, size}.Valid() || ((vaddr | size) & 3u) != 0 ||
	    size > CopyFeedback::SlotSize || !contains_gpu_dirty() ||
	    m_texture_cache.IsRegionRegistered(vaddr, size) || !m_resources->IsMapped(vaddr, size)) {
		return;
	}
	if (!Holds(vaddr, size)) {
		return;
	}
	if (!m_copy_feedback) m_copy_feedback = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
	auto&  feedback = *m_copy_feedback;
	auto&  master   = m_scheduler.GetMasterSemaphore();
	size_t selected = CopyFeedback::SlotCount;
	for (unsigned refresh = 0; refresh < 2 && selected == CopyFeedback::SlotCount; ++refresh) {
		if (refresh != 0) master.Refresh();
		const auto completed = master.KnownGpuTick();
		for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
			for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
				const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
				const auto& slot = feedback.slots[i];
				if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
					selected = i;
					break;
				}
			}
		}
	}
	if (selected == CopyFeedback::SlotCount) {
		return;
	}
	if (m_resources->MappingEpoch() != mapping_epoch) return;
	auto& slot = feedback.slots[selected];
	if (slot.address != 0 && feedback.Erase(slot.address)) {
		feedback.Count(slot, -1);
	}
	InvalidateCopyFeedback(vaddr, size);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	const vk::BufferCopy copy {m_guest_mirror->Offset(vaddr), selected * CopyFeedback::SlotSize, size};
	RecordMirrorDownload(*m_guest_mirror, native, feedback.download.Handle(), std::span {&copy, 1});
	const vk::BufferMemoryBarrier after {
	    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer = feedback.download.Handle(),
	    .offset = copy.dstOffset,
	    .size = size};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                       1, &after, 0, nullptr);
	slot = {vaddr, size, m_scheduler.CurrentTick(), mapping_epoch};
	if (feedback.Insert(vaddr, selected)) feedback.Count(slot, 1);
	m_copy_feedback_entries = feedback.index.size();
	feedback.cursor         = (selected + 1) % CopyFeedback::SlotCount;
}

bool BufferCache::TryReadCopyFeedback(uint64_t vaddr, uint64_t size) {
	KYTY_FRAME_STAGE(Readback);
	if (!m_copy_feedback || m_resources == nullptr) return false;
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (!m_storage->IsInBounds(begin, end - begin) || end - begin > CopyFeedback::SlotSize ||
	    m_texture_cache.IsRegionRegistered(begin, end - begin)) {
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> dirty_ranges;
	m_memory_tracker.ForEachDownloadRange<false>(begin, end - begin, [&](uint64_t address, uint64_t bytes) noexcept {
		dirty_ranges.emplace_back(address, bytes);
	});
	std::vector<std::pair<uint64_t, uint64_t>> copies;
	if (!dirty_ranges.empty()) {
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& [address, bytes]: dirty_ranges) {
			m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes, "copy feedback");
			m_gpu_modified_ranges.ForEachInRange(address, bytes,
			                                     [&](uint64_t first, uint64_t last) { copies.emplace_back(first, last - first); });
		}
	}
	if (copies.empty()) return false;
	struct Part {
		uint64_t address, size, offset;
	};
	std::vector<Part> parts;
	auto&             feedback      = *m_copy_feedback;
	const auto        mapping_epoch = m_resources->MappingEpoch();
	uint64_t          latest_tick   = 0;
	for (const auto& [address, bytes_in]: copies) {
		auto cursor = address;
		while (cursor < address + bytes_in) {
			auto it = feedback.UpperBound(cursor);
			if (it == feedback.index.begin()) return false;
			--it;
			const auto& slot = feedback.slots[it->second];
			if (cursor >= slot.address + slot.size) return false;
			if (m_resources->UnmappedSince(slot.mapping_epoch, slot.address, slot.size) ||
			    !m_resources->IsMapped(slot.address, slot.size)) {
				return false;
			}
			const auto bytes = std::min(address + bytes_in, slot.address + slot.size) - cursor;
			parts.push_back({cursor, bytes, it->second * CopyFeedback::SlotSize + cursor - slot.address});
			latest_tick = std::max(latest_tick, slot.tick);
			cursor += bytes;
		}
	}
	if (!m_scheduler.IsFree(latest_tick)) return false;
	m_scheduler.WaitPriorityOperations(latest_tick);
	if (m_resources->MappingEpoch() != mapping_epoch) return false;
	for (const auto& part: parts) feedback.download.Invalidate(part.offset, part.size);
	for (const auto& part: parts) {
		LibKernel::Memory::WriteBacking(part.address, feedback.download.Mapped().data() + part.offset, part.size);
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& [address, bytes]: copies) {
			if (m_gpu_modified_ranges.Subtract(address, bytes)) {
				NoteGpuModifiedChange(address, bytes, false);
			}
		}
		UnmarkGpuModified(begin, end - begin);
	}
	for (const auto& [address, bytes]: copies) {
		ForgetColorMetadataChecks(address, bytes);
	}
	return true;
}

bool BufferCache::TryGuestReadFromFeedback(uint64_t vaddr, uint64_t size, bool is_write) {
	if (m_copy_feedback_entries == 0 || !m_copy_feedback) return false;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size) || !IsRegionRegistered(vaddr, size)) return false;
	auto first = vaddr, last = vaddr + size;
	if (auto it = feedback.UpperBound(vaddr); it != feedback.index.begin()) {
		const auto& slot = feedback.slots[std::prev(it)->second];
		if (slot.address <= vaddr && vaddr < slot.address + slot.size) {
			first = std::min(first, slot.address);
			last  = std::max(last, slot.address + slot.size);
		}
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (InFlightReadbackTick(Common::AlignDown(first, TRACKER_PAGE_SIZE), Common::AlignUp(last, TRACKER_PAGE_SIZE)) != 0)
			return false;
	}
	if (last - first == size || !m_storage->IsInBounds(first, last - first) || !TryReadCopyFeedback(first, last - first)) {
		if (!TryReadCopyFeedback(vaddr, size)) return false;
	}
	if (is_write) m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	return true;
}

void BufferCache::ReleaseReadback(uint64_t vaddr, uint64_t size, uint64_t pages_begin,
                                  uint64_t pages_end, uint64_t tick, bool is_write) {
	std::erase_if(m_inflight_readbacks,
	              [tick](const InFlightReadback& readback) { return readback.tick <= tick; });
	if (InFlightReadbackTick(pages_begin, pages_end) == 0 &&
	    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
		if (is_write) {
			HandOverGpuToCpu(vaddr, size, pages_begin, pages_end);
		} else {
			UnmarkGpuModified(pages_begin, pages_end - pages_begin);
		}
		return;
	}
	const auto write_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto write_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	uint64_t   clean_begin = 0;
	uint64_t   clean_end   = 0;
	const auto flush_clean = [&] {
		if (clean_begin >= clean_end) return;
		if (is_write && clean_begin <= write_begin && write_end <= clean_end) {
			HandOverGpuToCpu(vaddr, size, clean_begin, clean_end);
		} else {
			UnmarkGpuModified(clean_begin, clean_end - clean_begin);
		}
		clean_begin = 0;
		clean_end   = 0;
	};
	for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		if (InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) != 0) {
			flush_clean();
			continue;
		}
		if (m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			flush_clean();
			ForgetCurrentGpuLines(page, TRACKER_PAGE_SIZE);
			continue;
		}
		if (clean_begin == 0) {
			clean_begin = page;
		}
		clean_end = page + TRACKER_PAGE_SIZE;
	}
	flush_clean();
}

void BufferCache::CompleteReadbackQueueRelease(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                               bool is_write, ReadbackQueueSlot* slot,
                                               ReadbackPublication::Ticket publication, uint64_t recorded,
                                               uint64_t batch_id,
                                               std::span<const ReadbackQueueRead::Follower> followers) {
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		const auto own = std::find_if(m_inflight_readbacks.begin(), m_inflight_readbacks.end(),
		                              [&](const InFlightReadback& readback) {
			                              return readback.begin == pages_begin && readback.end == pages_end &&
			                                     readback.tick == recorded && readback.batch_id == batch_id;
		                              });
		if (own != m_inflight_readbacks.end()) {
			m_inflight_readbacks.erase(own);
		}
		ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
		if (!followers.empty()) {
			std::vector<uint64_t> pages;
			pages.reserve(followers.size());
			for (const auto& follower: followers) {
				pages.push_back(follower.page);
			}
			std::sort(pages.begin(), pages.end());
			std::erase_if(m_inflight_readbacks, [&](const InFlightReadback& readback) {
				return readback.tick == recorded && readback.batch_id == batch_id &&
				       readback.end - readback.begin == TRACKER_PAGE_SIZE &&
				       std::binary_search(pages.begin(), pages.end(), readback.begin);
			});
			CompleteFollowerPages(followers);
		}
	}
	slot->publication.Finish(publication);
}

void BufferCache::CompleteFollowerPages(std::span<const ReadbackQueueRead::Follower> followers) {
	for (const auto& follower: followers) {
		if (InFlightReadbackTick(follower.page, follower.page + TRACKER_PAGE_SIZE) == 0) {
			if (!m_gpu_modified_ranges.Intersects(follower.page, TRACKER_PAGE_SIZE)) {
				UnmarkGpuModified(follower.page, TRACKER_PAGE_SIZE);
			} else {
				ForgetCurrentGpuLines(follower.page, TRACKER_PAGE_SIZE);
			}
		}
	}
}

void BufferCache::CompleteMainQueueRelease(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                           uint64_t tick, bool is_write) {
	std::lock_guard readback_lock(m_readback_state_mutex);
	ReleaseReadback(vaddr, size, pages_begin, pages_end, tick, is_write);
}

BufferCache::ReadAheadSpan BufferCache::ReadAheadRange(uint64_t vaddr, uint64_t size) const {
	static constexpr uint64_t MaxReadAhead = ReadAheadLimit;
	const auto                faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto                faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto                mirror_begin   = m_guest_mirror->Base();
	const auto                limit =
	    std::min(mirror_begin + m_guest_mirror->GuestSpan(), faulting_end + MaxReadAhead);
	const auto floor = faulting_begin >= mirror_begin + MaxReadAhead ? faulting_begin - MaxReadAhead : mirror_begin;
	const auto latest_write = [&](uint64_t begin, uint64_t end) {
		uint64_t latest = 0;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest = std::max(latest, m_write_ticks.Latest(first, last));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					latest = UINT64_MAX;
				}
			}
		});
		return latest;
	};
	std::lock_guard readback_lock(m_readback_state_mutex);
	const auto needed = latest_write(faulting_begin, faulting_end);
	if (needed == 0) {
		return {vaddr, size};
	}
	const auto current = m_scheduler.CurrentTick();
	const auto bound   = needed >= current ? UINT64_MAX : current - 1;
	auto end    = faulting_end;
	auto cursor = faulting_end;
	while (cursor + TRACKER_PAGE_SIZE <= limit &&
	       !m_texture_cache.IsRegionGpuModified(cursor, TRACKER_PAGE_SIZE)) {
		if (!m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE)) {
			cursor += TRACKER_PAGE_SIZE;
			continue;
		}
		const auto tick = latest_write(cursor, cursor + TRACKER_PAGE_SIZE);
		if (tick == 0 || tick > bound) {
			break;
		}
		cursor += TRACKER_PAGE_SIZE;
		end = cursor;
	}
	auto begin = faulting_begin;
	while (begin >= floor + TRACKER_PAGE_SIZE) {
		const auto page = begin - TRACKER_PAGE_SIZE;
		if (m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) ||
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			break;
		}
		const auto tick = latest_write(page, begin);
		if (tick == 0 || tick > bound) {
			break;
		}
		begin = page;
	}
	const auto read_begin = begin < faulting_begin ? begin : vaddr;
	const auto read_end   = end > faulting_end ? end : vaddr + size;
	return {read_begin, read_end - read_begin};
}

uint64_t BufferCache::ReadAheadCpSize(uint64_t vaddr, uint64_t size, uint64_t forward_limit) const {
	static constexpr uint64_t MaxReadAhead = ReadAheadLimit;
	if (size == 0 || !m_guest_mirror) {
		return size;
	}
	const auto faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto mirror_end     = m_guest_mirror->Base() + m_guest_mirror->GuestSpan();
	const auto cap            = UINT64_MAX - faulting_end < MaxReadAhead ? UINT64_MAX : faulting_end + MaxReadAhead;
	const auto limit          = std::min({mirror_end, cap, Common::AlignDown(forward_limit, TRACKER_PAGE_SIZE)});
	if (limit <= faulting_end) {
		return size;
	}
	const auto latest_write = [&](uint64_t begin, uint64_t end) {
		uint64_t latest = 0;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest = std::max(latest, m_write_ticks.Latest(first, last));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					latest = UINT64_MAX;
				}
			}
		});
		return latest;
	};
	auto end = faulting_end;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		const auto fault_tick = latest_write(faulting_begin, faulting_end);
		const auto needed     = std::max(fault_tick, m_device_address_tick);
		const auto submitted  = m_scheduler.SubmittedTick();
		if (m_device_address_pending || fault_tick == 0 || needed > submitted) {
			return size;
		}
		const auto completed = m_scheduler.GetMasterSemaphore().KnownGpuTick();
		auto       cursor    = faulting_end;
		while (cursor + TRACKER_PAGE_SIZE <= limit &&
		       !m_texture_cache.IsRegionGpuModified(cursor, TRACKER_PAGE_SIZE) &&
		       m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE) &&
		       InFlightReadbackTick(cursor, cursor + TRACKER_PAGE_SIZE) == 0) {
			const auto tick = latest_write(cursor, cursor + TRACKER_PAGE_SIZE);
			if (tick == 0 || tick > submitted || (tick > needed && tick > completed)) {
				break;
			}
			cursor += TRACKER_PAGE_SIZE;
			end = cursor;
		}
	}
	if (end > faulting_end && m_scheduler.HasPendingGuestOperations(faulting_end, end - faulting_end)) {
		auto safe_end = faulting_end;
		while (safe_end < end && !m_scheduler.HasPendingGuestOperations(safe_end, TRACKER_PAGE_SIZE)) {
			safe_end += TRACKER_PAGE_SIZE;
		}
		end = safe_end;
	}
	return end > faulting_end ? end - vaddr : size;
}

bool BufferCache::NoteRefaultedBlocks(uint64_t vaddr, uint64_t size) {
	const auto expires = SteadyNs() + int64_t {MirrorEviction::YoungMs} * 3'000'000;
	const auto block = m_guest_mirror->BlockSize();
	Common::ScopedLock lock {m_refault_mutex};
	bool refaulted = false;
	for (const auto& stale: m_stale_ring) {
		const auto first = std::max(vaddr, stale.begin);
		const auto last = std::min(vaddr + size, stale.end);
		if (last <= first) continue;
		refaulted = true;
		const auto begin = first & ~(block - 1);
		const auto end = Common::AlignUp(last, block);
		const auto existing = std::ranges::find_if(m_refault_ring, [begin, end](const RefaultRange& range) {
			return range.begin == begin && range.end == end;
		});
		if (existing != m_refault_ring.end()) {
			existing->expires = expires;
		} else {
			m_refault_ring[m_refault_ring_next++ % m_refault_ring.size()] = {begin, end, expires};
		}
	}
	return refaulted;
}

void BufferCache::ForgetRefaultedBlocks(uint64_t vaddr, uint64_t size, bool age_eviction) {
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const auto end = vaddr + size;
	const auto clear = [vaddr, end](auto& ring) {
		for (auto& range: ring) {
			if (range.begin < end && vaddr < range.end) range = {};
		}
	};
	Common::ScopedLock lock {m_refault_mutex};
	clear(m_refault_ring);
	clear(m_stale_ring);
	if (age_eviction) m_stale_ring[m_stale_ring_next++ % m_stale_ring.size()] = {vaddr, end};
}

bool BufferCache::IsRefaultedBlock(uint64_t address, uint64_t size, int64_t now) const {
	if (size == 0 || UINT64_MAX - address < size) return false;
	const auto query_end = address + size;
	Common::ScopedLock lock {m_refault_mutex};
	if (m_refault_ring_next == 0) return false;
	for (const auto& [begin, end, expires]: m_refault_ring) {
		if (end <= begin || expires <= now) continue;
		if (begin < query_end && address < end) return true;
	}
	return false;
}

void BufferCache::KeepRefaultedBlocks(GuestMirror::Runs& victims) const {
	KeepRefaultedBlocks(victims, SteadyNs());
}

void BufferCache::KeepRefaultedBlocks(GuestMirror::Runs& victims, int64_t now) const {
	if (victims.empty()) return;
	Common::ScopedLock lock {m_refault_mutex};
	if (m_refault_ring_next == 0) return;
	GuestMirror::Runs kept;
	kept.reserve(victims.size());
	bool changed = false;
	for (const auto& run: victims) {
		GuestMirror::Runs pieces {run};
		for (const auto& [begin, end, expires]: m_refault_ring) {
			if (pieces.empty()) break;
			if (expires <= now) continue;
			GuestMirror::Runs next;
			for (const auto& [first, last]: pieces) {
				if (last <= begin || end <= first) {
					next.emplace_back(first, last);
					continue;
				}
				changed = true;
				if (first < begin) next.emplace_back(first, begin);
				if (end < last) next.emplace_back(end, last);
			}
			pieces.swap(next);
		}
		kept.insert(kept.end(), pieces.begin(), pieces.end());
	}
	if (changed) victims.swap(kept);
}

void BufferCache::CacheFaultedMemory(uint64_t vaddr, uint64_t size) {
	if (NoteRefaultedBlocks(vaddr, size)) {
		Common::HackNotice::Report(
		    "mirror block evicted by age reached again by a device-address fault",
		    "BufferCache::CacheFaultedMemory", 0, 0,
		    "a shader read that memory before its block was bound again (first read may be zero)");
	}
	EnsureRangeContents(vaddr, size);
	m_guest_mirror->NoteDevice(vaddr, size);
}

void BufferCache::FinishHostCopies() {
	KYTY_FRAME_STAGE(Upload);
	DrainHostCopies();
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && m_protect_jobs != 0) {
		copies->WaitFor(m_protect_jobs);
		m_protect_jobs = 0;
	}
}

bool BufferCache::RequestHeapTable(uint64_t vaddr, uint64_t size) {
	const bool owned = m_guest_mirror->Owned(vaddr, size);
	RequestDeviceRange(vaddr, size);
	return owned;
}

void BufferCache::UploadHeapTable(uint64_t vaddr, uint64_t size, const HeapTableBytes& uploaded) {
	RequestRange(vaddr, size);
	if (!m_memory_tracker.IsRegionCpuModified(vaddr, size)) return;
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, false,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, m_storage->Offset(address), bytes);
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    if (copies.empty()) return;
		    TakeOrderedCopies(copies, total_size);
		    if (copies.empty()) return;
		    FinishHostCopies();
		    m_heap_bytes.resize(total_size);
		    for (const auto& copy: copies) {
			    const auto address = m_storage->GuestAddress(copy.dstOffset);
			    if (!LibKernel::Memory::CopySparseMemory(address, m_heap_bytes.data() + copy.srcOffset, copy.size)) {
				    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			    }
			    uploaded(address, std::span<const uint8_t>(m_heap_bytes.data() + copy.srcOffset, copy.size));
		    }
		    Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
		    g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);
		    const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
		                                     vk::BufferUsageFlagBits::eTransferSrc,
		                                     [&](uint8_t* mapped, uint64_t base_offset) {
			                                     std::memcpy(mapped, m_heap_bytes.data(), total_size);
			                                     for (auto& copy: copies) copy.srcOffset += base_offset;
		                                     },
		                                     !m_upload_batching && m_upload_batch_counts.empty(),
		                                     [this] { return FlushAndSubmitUploadBatch(); });
		    RecordUpload(copies, source.first->Handle());
		    copies.clear();
		    total_size = 0;
	    },
	    m_device_sync_pass);
}

void BufferCache::EnsureRangeContents(uint64_t vaddr, uint64_t size) {
	RequestRange(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);
}

std::pair<uint64_t, uint64_t> BufferCache::OwnedRun(uint64_t vaddr, uint64_t size, uint64_t low, uint64_t high) const {
	std::pair<uint64_t, uint64_t> found {vaddr, vaddr + size};
	m_guest_mirror->ForEachOwned(low, high - low, [&](uint64_t begin, uint64_t end) {
		if (begin <= vaddr && vaddr + size <= end) found = {begin, end};
	});
	return found;
}

void BufferCache::ImportGuestMemory(uint64_t vaddr, uint64_t size) {
	m_host_view->Import(vaddr, size);
}

void BufferCache::PrepareFaultBuffer(bool may_write) {
	MaterializeWaitLabels(0, UINT64_MAX);
	m_fault_manager.PrepareFaultBuffer();
	m_host_view->Publish();
	m_host_view->NoteReach();
	if (may_write) m_host_view->NoteStore(m_scheduler.CurrentTick());
	m_guest_stores = m_guest_stores || (may_write && m_host_view->Enabled());
}

void BufferCache::PrepareBdaFaultBuffer(bool may_write) {
	PrepareFaultBuffer(may_write);
	m_tracks_bda_uses = true;
}

uint64_t BufferCache::ImportGeneration() {
	m_host_view->Publish();
	return m_host_view->Generation();
}

void BufferCache::RequestUnimportedRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const auto begin = std::max(vaddr, m_guest_mirror->Base());
	const auto end   = std::min(vaddr + size, m_guest_mirror->Base() + m_guest_mirror->GuestSpan());
	if (begin >= end) return;
	m_host_view->Claim(begin, end - begin);
	m_host_view->Publish();
	m_host_view->ForEachGap(begin, end - begin, [this](uint64_t from, uint64_t to) { RequestDeviceRange(from, to - from); });
}

bool BufferCache::SettleInFlightReadbacks(uint64_t vaddr, uint64_t size) {
	uint64_t tick = 0;
	{
		std::vector<ReadbackPublication::Ticket> publications;
		std::lock_guard readback_lock(m_readback_state_mutex);
		tick = FindInFlightReadback(vaddr, vaddr + size, publications);
	}
	if (tick == 0 || tick >= m_scheduler.CurrentTick()) return false;
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	std::lock_guard readback_lock(m_readback_state_mutex);
	std::erase_if(m_inflight_readbacks, [tick](const InFlightReadback& readback) {
		return !readback.publication && readback.tick <= tick;
	});
	return true;
}

bool BufferCache::HasUnimportedLayout(uint64_t mapping_epoch) const noexcept {
	if (m_host_view == nullptr || m_host_view->HasRefreshableHoles()) return false;
	return std::array<uint64_t, 3> {mapping_epoch, RegistrationEpoch(), m_host_view->Generation()} == m_unimported_layout;
}

uint64_t BufferCache::RequestUnimportedRanges(const RangeSet& mapped, uint64_t mapping_epoch, bool measure_expansion) {
	m_host_view->Refresh(m_guest_mirror->Base(), m_guest_mirror->GuestSpan());
	const std::array layout {mapping_epoch, RegistrationEpoch(), m_host_view->Generation()};
	if (layout == m_unimported_layout) return 0;
	uint64_t bytes           = 0;
	uint64_t newly_requested = 0;
	mapped.ForEachInRange(m_guest_mirror->Base(), m_guest_mirror->GuestSpan(), [&](uint64_t begin, uint64_t end) {
		m_host_view->ForEachUnheldGap(begin, end - begin, [&](uint64_t from, uint64_t to) {
			RequestDeviceRange(from, to - from, measure_expansion ? &newly_requested : nullptr);
			bytes += to - from;
		});
	});
	m_unimported_bytes  = bytes;
	m_unimported_layout = layout;
	return newly_requested;
}

bool BufferCache::IsResident(uint64_t vaddr) const noexcept {
	const auto block = GuestOffset(vaddr) / MIRROR_BLOCK_SIZE;
	return vaddr >= m_guest_mirror->Base() && block / RESIDENCY_BLOCKS < m_residency_words.size() &&
	       (m_residency_words[block / RESIDENCY_BLOCKS] >> (block % RESIDENCY_BLOCKS) & 1u) != 0;
}

void BufferCache::NotePromotion(uint64_t begin, uint64_t end) {
	if (begin < TRACKER_PAGE_SIZE) begin = TRACKER_PAGE_SIZE;
	if (begin >= end) return;
	m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
	if (m_guest_stores) m_promoted.push_back({begin, end, m_scheduler.CurrentTick()});
}

void BufferCache::TakeOrderedCopies(std::vector<vk::BufferCopy>& copies, uint64_t& total_size) {
	if (m_promoted.empty()) return;
	std::erase_if(m_promoted, [this](const Promoted& run) { return m_scheduler.GetMasterSemaphore().IsFree(run.tick); });
	if (m_promoted.empty()) return;
	const auto& buffer = *m_storage;
	m_ordered_staged.clear();
	m_ordered_direct.clear();
	uint64_t   staged = 0;
	const auto stage  = [&](uint64_t address, uint64_t bytes) {
		if (bytes == 0) return;
		if (!m_ordered_staged.empty() && m_ordered_staged.back().dstOffset + m_ordered_staged.back().size == buffer.Offset(address) &&
		    buffer.GuestAddress(m_ordered_staged.back().dstOffset) + m_ordered_staged.back().size == address) {
			m_ordered_staged.back().size += bytes;
		} else {
			m_ordered_staged.emplace_back(staged, buffer.Offset(address), bytes);
		}
		staged += bytes;
	};
	const auto promoted = [this](uint64_t address) {
		return std::ranges::any_of(m_promoted, [address](const Promoted& run) { return address >= run.begin && address < run.end; });
	};
	uint64_t ordered = 0;
	for (const auto& copy: copies) {
		const auto end = buffer.GuestAddress(copy.dstOffset) + copy.size;
		for (auto cursor = buffer.GuestAddress(copy.dstOffset); cursor < end;) {
			const auto stop = std::min(end, Common::AlignDown(cursor, MIRROR_BLOCK_SIZE) + MIRROR_BLOCK_SIZE);
			auto       done = cursor;
			if (promoted(cursor)) {
				m_host_view->ForEachSource(cursor, stop - cursor, [&](uint64_t begin, uint64_t bytes, vk::Buffer source, uint64_t offset) {
					stage(done, begin - done);
					m_ordered_direct.emplace_back(source, vk::BufferCopy {offset, buffer.Offset(begin), bytes});
					NoteHeapTransfer(begin, bytes);
					ordered += bytes;
					done = begin + bytes;
				});
			}
			stage(done, stop - done);
			cursor = stop;
		}
	}
	if (m_ordered_direct.empty()) return;
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	const vk::MemoryBarrier written {.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	std::vector<vk::BufferCopy> regions;
	for (size_t first = 0; first < m_ordered_direct.size();) {
		regions.clear();
		auto last = first;
		for (; last < m_ordered_direct.size() && m_ordered_direct[last].first == m_ordered_direct[first].first; last++) {
			regions.push_back(m_ordered_direct[last].second);
		}
		RecordMirrorUpload(*m_guest_mirror, native, m_ordered_direct[first].first, regions, &written);
		first = last;
	}
	m_host_view->NoteReach();
	m_host_view->NoteOrderedCopy(ordered);
	copies.assign(m_ordered_staged.begin(), m_ordered_staged.end());
	total_size = staged;
}

void BufferCache::ForgetGuestMemory(uint64_t vaddr, uint64_t size) {
	ForgetRefaultedBlocks(vaddr, size);
	m_host_view->Forget(vaddr, size);
}

void BufferCache::RequestDeviceRange(uint64_t vaddr, uint64_t size, uint64_t* newly_requested) {
	if (vaddr == 0 || size == 0 || !GuestRange {vaddr, size}.Valid()) return;
	RequestRange(vaddr, size, newly_requested);
	m_guest_mirror->NoteDevice(vaddr, size);
}

uint64_t BufferCache::Frame() const noexcept {
	return m_resources != nullptr ? m_resources->FlipNumber() : m_gc_tick;
}

void BufferCache::RequestRange(uint64_t vaddr, uint64_t size, uint64_t* newly_requested) {
	static_assert(GuestMirror::PageBits == CACHING_PAGEBITS);
	if (m_guest_mirror->HasSpoiled() || m_guest_mirror->Starved() != 0) RelieveGuestMirror();
	if (!m_guest_mirror->MapWindows(vaddr, size, true)) {
		EXIT("the GPU requested an unadmitted mirror range 0x%" PRIx64 "+0x%" PRIx64 "\n", vaddr, size);
	}
	m_guest_mirror->Use(vaddr, size);
	if (m_guest_mirror->Owned(vaddr, size)) {
		return;
	}
	AdmitMirrorGrowth(vaddr, size);
	m_fresh.clear();
	m_guest_mirror->NoteRange(vaddr, size, &m_fresh);
	if (!m_fresh.empty() && !m_mirror_pacer.Pressured() && vaddr < m_fresh.front().first && vaddr + size <= m_fresh.back().second) {
		auto last = m_fresh.back().second;
		if (std::find(m_growth_ends.begin(), m_growth_ends.end(), m_fresh.front().first) != m_growth_ends.end()) {
			const auto leap = std::min({StreamLeap, m_guest_mirror->WindowRemaining(last - 1) - 1,
			                            m_guest_mirror->Size() - (m_guest_mirror->Offset(last - 1) + 1),
			                            m_guest_mirror->GuestSpan() - (last - m_guest_mirror->Base())});
			m_guest_mirror->NoteRange(last, leap, &m_fresh);
			m_guest_mirror->Use(last, leap);
			last += leap;
		}
		m_growth_ends[m_growth_next++ % m_growth_ends.size()] = last;
	}
	if (newly_requested != nullptr) {
		for (const auto& [begin, end]: m_fresh) *newly_requested += end - begin;
	}
	for (const auto& [begin, end]: m_fresh) {
		NoteBlockRegions(begin, end, true);
		m_mirror_pacer.NoteFresh(end - begin);
		m_admit_fresh_bytes += end - begin;
	}
	m_fresh.clear();
	const auto begin = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	m_guest_mirror->Own(begin, Common::AlignUp(vaddr + size, CACHING_PAGESIZE) - begin, &m_fresh);
	const auto block = m_guest_mirror->BlockSize();
	for (const auto& [first, last]: m_fresh) {
		SetResident(Common::AlignDown(first, block), Common::AlignUp(last, block), true);
	}
	if (!m_fresh.empty()) {
		m_register_epoch++;
	}
}

void BufferCache::SetResident(uint64_t begin, uint64_t end, bool resident) {
	const auto first = GuestOffset(begin) / MIRROR_BLOCK_SIZE;
	const auto last = GuestOffset(end - 1) / MIRROR_BLOCK_SIZE;
	uint64_t changed = UINT64_MAX, finish = 0;
	constexpr uint32_t resident_mask = (1u << RESIDENCY_BLOCKS) - 1;
	for (auto word = first / RESIDENCY_BLOCKS; word <= last / RESIDENCY_BLOCKS; ++word) {
		const auto low = word == first / RESIDENCY_BLOCKS ? first % RESIDENCY_BLOCKS : 0;
		const auto high = word == last / RESIDENCY_BLOCKS ? last % RESIDENCY_BLOCKS : RESIDENCY_BLOCKS - 1;
		const uint32_t mask = ((2u << high) - 1u) & (~0u << low);
		auto& bits = m_residency_words[word];
		const auto group = GuestAddress(word * RESIDENCY_BLOCKS * MIRROR_BLOCK_SIZE);
		const auto slot = static_cast<uint32_t>(m_guest_mirror->Offset(std::max(begin, group)) >> GuestMirror::WindowBits);
		const auto next = resident ? (slot << RESIDENCY_BLOCKS) | (bits & resident_mask) | mask : bits & ~mask;
		for (auto fresh = (next & ~bits) & resident_mask; fresh != 0;) {
			const auto start = static_cast<uint32_t>(std::countr_zero(fresh));
			const auto length = static_cast<uint32_t>(std::countr_one(fresh >> start));
			const auto from = group + start * MIRROR_BLOCK_SIZE;
			NotePromotion(from, from + length * MIRROR_BLOCK_SIZE);
			fresh &= ~(((1u << length) - 1u) << start);
		}
		if (bits != next) {
			bits = next;
			changed = std::min(changed, word);
			finish = word + 1;
		}
	}
	if (changed == UINT64_MAX) return;
	const auto bytes = (finish - changed) * sizeof(uint32_t);
	const auto source = m_staging_buffer.Copy(m_residency_words.data() + changed, bytes, sizeof(uint32_t));
	GetFaultBuffer()->CopyFrom(m_scheduler.Current(), m_staging_buffer, source,
	                           RESIDENCY_OFFSET + changed * sizeof(uint32_t), bytes);
}

void BufferCache::NoteBlockRegions(uint64_t begin, uint64_t end, bool insert) {
	const auto block = m_guest_mirror->BlockSize();
	GrowRegionTables((end - 1) / TRACKER_REGION_SIZE);
	for (auto index = begin / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < end; index++) {
		const auto from   = std::max(begin, index * TRACKER_REGION_SIZE);
		const auto to     = std::min(end, (index + 1) * TRACKER_REGION_SIZE);
		const auto blocks = static_cast<uint32_t>(std::max<uint64_t>((to - from) / block, 1));
		const auto bit    = uint64_t {1} << (index % 64);
		if (insert) {
			m_region_buffer_count[index] += blocks;
			m_buffer_region_bits[index / 64] |= bit;
			m_forced_region_bits[index / 64] |= bit;
			m_region_forces[index]++;
		} else {
			m_region_buffer_count[index] -= std::min(m_region_buffer_count[index], blocks);
			if (m_region_buffer_count[index] == 0) {
				m_buffer_region_bits[index / 64] &= ~bit;
			}
		}
	}
}


bool BufferCache::NoImageStartsAt(uint64_t vaddr) const noexcept {
	return GuestRange {vaddr, 1}.Valid() && !m_texture_cache.MayHoldRegisteredPages(vaddr, 1);
}

bool BufferCache::SynchronizeRange(uint64_t vaddr, uint64_t size, bool is_written, bool is_texel_buffer) {
	if (!is_written && !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
			return SynchronizeRangeFromImage(vaddr, size);
		}
		return false;
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, m_storage->Offset(address), bytes);
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    UploadAndRecordCopies(copies, total_size);
		    copies.clear();
		    total_size = 0;
	    },
	    m_device_sync_pass);
	if (is_texel_buffer && !is_written && !NoImageStartsAt(vaddr)) {
		return SynchronizeRangeFromImage(vaddr, size);
	}
	return false;
}

void BufferCache::RecordUpload(std::span<const vk::BufferCopy> copies, vk::Buffer source) {
	if (source && m_upload_batching && source == m_staging_buffer.Handle()) {
		m_upload_batch_counts.push_back(static_cast<uint32_t>(copies.size()));
		m_upload_batch_copies.insert(m_upload_batch_copies.end(), copies.begin(), copies.end());
	} else if (source) {
		if (m_upload_batching) RecordUploadBatch();
		auto& command = m_scheduler.Current();
		command.EndRendering();
		RecordMirrorUpload(*m_guest_mirror, command.Handle(), source, copies);
	}
}

void BufferCache::SynchronizeRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (!m_wait_labels.empty()) {
		for (const auto& [address, bytes]: ranges) MaterializeWaitLabels(address, bytes);
	}
	if (m_span_copies.size() < ranges.size()) {
		m_span_copies.resize(ranges.size());
	}
	m_span_sizes.assign(ranges.size(), 0);
	for (size_t index = 0; index < ranges.size(); index++) {
		m_span_copies[index].clear();
	}
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRanges(
	    ranges,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    m_span_copies[index].emplace_back(m_span_sizes[index], m_storage->Offset(address), bytes);
		    m_span_sizes[index] += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    for (size_t index = 0; index < ranges.size(); index++) {
			    UploadAndRecordCopies(m_span_copies[index], m_span_sizes[index]);
		    }
	    },
	    m_device_sync_pass);
}

void BufferCache::UploadAndRecordCopies(std::vector<vk::BufferCopy>& copies, uint64_t total_size, uint64_t max_chunk) {
	if (copies.empty() || total_size == 0) {
		return;
	}
	const uint64_t staging_limit =
	    max_chunk != 0 ? max_chunk : std::max<uint64_t>(m_staging_buffer.Size() / 2, 1);
	if (total_size <= staging_limit) {
		const auto source = UploadCopies(copies, total_size);
		RecordUpload(copies, source);
		return;
	}
	const uint64_t split_limit =
	    staging_limit >= 16 ? Common::AlignDown(staging_limit, uint64_t {16}) : staging_limit;
	std::vector<vk::BufferCopy> chunk;
	uint64_t                    chunk_size  = 0;
	const auto                  flush_chunk = [&] {
		if (chunk.empty()) {
			return;
		}
		const auto source = UploadCopies(chunk, chunk_size);
		RecordUpload(chunk, source);
		chunk.clear();
		chunk_size = 0;
	};
	for (const auto& copy: copies) {
		uint64_t remaining = copy.size;
		uint64_t dst       = copy.dstOffset;
		while (remaining != 0) {
			if (chunk_size != 0 && remaining > staging_limit - chunk_size) {
				flush_chunk();
			}
			const uint64_t room = staging_limit - chunk_size;
			const uint64_t take = remaining > room ? split_limit : remaining;
			chunk.emplace_back(chunk_size, dst, take);
			chunk_size += take;
			dst += take;
			remaining -= take;
		}
	}
	flush_chunk();
}

vk::Buffer BufferCache::UploadCopies(std::vector<vk::BufferCopy>& copies, uint64_t total_size) {
	KYTY_FRAME_STAGE(Upload);
	const auto& buffer = *m_storage;
	if (copies.empty()) {
		return nullptr;
	}
	TakeOrderedCopies(copies, total_size);
	if (copies.empty()) {
		return nullptr;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);

	auto*      host_copies = m_scheduler.HostCopies();
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() &&
	                         GuestGpu::IsGpuThread();
	const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		const bool in_ring =
		    hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
		if (auto& deferred = MemoryTracker::DeferredProtects(); !deferred.empty()) {
			MemoryTracker::CoalesceDeferredProtects();
			bool queued = in_ring;
			for (const auto& copy: copies) {
				queued = queued && LibKernel::Memory::FindBackingPointer(buffer.GuestAddress(copy.dstOffset), copy.size) != nullptr;
			}
			for (const auto& item: deferred) {
				if (queued) {
					host_copies->Call(
					    [](void* manager, uint64_t address, uint64_t size) {
						    static_cast<RegionManager*>(manager)->ApplyDeferredProtection(address, size);
					    },
					    item.manager, item.address, item.size);
				} else {
					item.manager->ApplyDeferredProtection(item.address, item.size);
				}
			}
			deferred.clear();
			if (queued) m_protect_jobs = host_copies->Flush();
		}
		for (auto& copy: copies) {
			const auto  address = buffer.GuestAddress(copy.dstOffset);
			const void* backing =
			    in_ring || m_windows_transient_uploads ? LibKernel::Memory::FindBackingPointer(address, copy.size) : nullptr;
			auto* const destination = mapped + copy.srcOffset;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
			void* alias = m_windows_transient_uploads ? LibKernel::Memory::AcquireWindowsSparseDirectUploadAlias(backing, copy.size) : nullptr;
#endif
			if (in_ring && backing != nullptr) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
				host_copies->Copy(destination, alias != nullptr ? alias : backing, copy.size);
				if (alias != nullptr) {
					host_copies->Call([](void* view, uint64_t, uint64_t) { LibKernel::Memory::ReleaseWindowsSparseDirectUploadAlias(view); }, alias, 0, 0);
				}
#else
				host_copies->Copy(destination, backing, copy.size);
#endif
			} else {
				if (m_protect_jobs != 0 && host_copies != nullptr) {
					host_copies->WaitFor(m_protect_jobs);
					m_protect_jobs = 0;
				}
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
				if (alias != nullptr) {
					std::memcpy(destination, alias, copy.size);
					LibKernel::Memory::ReleaseWindowsSparseDirectUploadAlias(alias);
				} else
#endif
				if (!LibKernel::Memory::CopySparseMemory(address, destination, copy.size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
			}
			copy.srcOffset += base_offset;
		}
	}, !m_upload_batching, [this] { return FlushAndSubmitUploadBatch(); });
	return source.first->Handle();
}

void BufferCache::StreamGuestData(uint8_t* destination, uint64_t vaddr, uint64_t size) {
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (const void* source = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size)) {
			if (m_stream_in_place) {
				copies->CopyInline(destination, source, size);
			} else {
				copies->Copy(destination, source, size);
			}
			return;
		}
	}
	if (!LibKernel::Memory::TryReadBacking(vaddr, destination, size) &&
	    !LibKernel::Memory::CopySparseMemory(vaddr, destination, size)) {
		EXIT("BufferCache: failed to read sparse guest buffer memory at 0x%" PRIx64 " size 0x%" PRIx64
		     "\n",
		     vaddr, size);
	}
}

std::optional<uint64_t> BufferCache::StreamGuestRange(uint64_t vaddr, uint64_t size) {
	MaterializeWaitLabels(vaddr, size);
	if (size == 0 || m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const uint64_t base   = vaddr & ~uint64_t {255};
	const uint64_t bytes  = vaddr + size - base;
	const void*    source = Libs::LibKernel::Memory::FindBackingPointer(base, bytes);
	if (source == nullptr) {
		return std::nullopt;
	}
	auto [mapped, offset] = m_stream_buffer.Map(bytes, 256, false);
	if (mapped == nullptr) {
		return std::nullopt;
	}
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (m_stream_in_place) {
			copies->CopyInline(mapped, source, bytes);
		} else {
			copies->Copy(mapped, source, bytes);
		}
	} else {
		std::memcpy(mapped, source, bytes);
	}
	m_stream_buffer.Commit();
	return offset + (vaddr - base);
}

std::optional<uint64_t> BufferCache::FindStreamCopy(uint64_t vaddr, uint64_t size) {
	MaterializeWaitLabels(vaddr, size);
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const auto& stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
	if (stream.vaddr == vaddr && stream.size == size &&
	    stream.window == m_scheduler.Context().GetRenderExecutor().DrawWindow() &&
	    stream.lap == m_stream_buffer.Lap() && stream.write_generation == GpuWriteGeneration()) {
		return stream.offset;
	}
	return std::nullopt;
}

void BufferCache::NoteStreamCopy(uint64_t vaddr, uint64_t size, uint64_t offset) {
	(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots] = {
	    .vaddr            = vaddr,
	    .size             = size,
	    .window           = m_scheduler.Context().GetRenderExecutor().DrawWindow(),
	    .lap              = m_stream_buffer.Lap(),
	    .write_generation = GpuWriteGeneration(),
	    .offset           = offset};
}

StreamBuffer& BufferCache::GetTableUploadBuffer() {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB, MemoryTelemetry::Kind::Upload);
	}
	return *m_table_upload;
}

vk::DeviceAddress BufferCache::TableUpload(const void* data, uint64_t size) {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB, MemoryTelemetry::Kind::Upload);
	}
	return m_table_upload->BufferDeviceAddress() + m_table_upload->Copy(data, size, 16);
}

std::pair<Buffer*, uint64_t> BufferCache::UploadHeapData(
    uint64_t size, const std::function<void(uint8_t*, uint64_t)>& write) {
	return UploadMemory(m_graphics, m_scheduler, m_stream_buffer, size, 16,
	                    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eShaderDeviceAddress |
	                        vk::BufferUsageFlagBits::eStorageBuffer, write, false);
}

uint64_t BufferCache::StreamUpload(const void* data, uint64_t size, uint64_t alignment) {
	auto* copies = m_scheduler.HostCopies();
	if (copies == nullptr || !m_stream_buffer.IsCoherent() || !GuestGpu::IsGpuThread()) {
		return m_stream_buffer.Copy(data, size, alignment);
	}
	const auto [mapped, offset] = m_stream_buffer.Map(size, alignment);
	EXIT_IF(mapped == nullptr);
	copies->CopyInline(mapped, data, size);
	m_stream_buffer.Commit();
	return offset;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRange(uint64_t vaddr, uint64_t size, bool is_written,
                                                      bool is_texel_buffer, ObtainFrom from, HeapWriteSource writer) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	MaterializeWaitLabels(vaddr, size);
	if (is_written) {
		m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	}
	return ObtainSynchronizedRange(vaddr, size, is_written, is_texel_buffer, from, writer);
}

void BufferCache::CheckMirrorRange(uint64_t vaddr, uint64_t size) noexcept {
	if (m_guest_mirror->Requested(vaddr, size)) return;
	m_guest_mirror->NoteUnboundRead();
	if (MirrorCheck()) {
		EXIT("[kyty-mirror] 0x%" PRIx64 " + 0x%" PRIx64 " is used from the mirror while a block of it is not bound\n",
		     vaddr, size);
	}
}

void BufferCache::CheckMirrorCopies(std::span<const vk::BufferCopy> copies) noexcept {
	for (const auto& copy: copies) {
		CheckMirrorRange(m_storage->GuestAddress(copy.srcOffset), copy.size);
	}
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainSynchronizedRange(uint64_t vaddr, uint64_t size, bool is_written,
                                                                  bool is_texel_buffer, ObtainFrom from, HeapWriteSource writer) {
	if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	if (!is_written && size <= CACHING_PAGESIZE && from == ObtainFrom::Any &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		const auto window = m_scheduler.Context().GetRenderExecutor().DrawWindow();
		auto&      stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
		if (stream.vaddr == vaddr && stream.size == size && stream.window == window && stream.lap == m_stream_buffer.Lap() &&
		    stream.write_generation == GpuWriteGeneration()) {
			return {&m_stream_buffer, stream.offset};
		}
		if (m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
			const auto alignment =
			    std::max<uint64_t>(m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
			auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
			if (mapped != nullptr) {
				StreamGuestData(mapped, vaddr, size);
				m_stream_buffer.Commit();
				stream = {.vaddr            = vaddr,
				          .size             = size,
				          .window           = window,
				          .lap              = m_stream_buffer.Lap(),
				          .write_generation = GpuWriteGeneration(),
				          .offset           = offset};
				return {&m_stream_buffer, offset};
			}
		}
	}
	RequestRange(vaddr, size);
	if (!is_written) {
		(void)SynchronizeRange(vaddr, size, false, is_texel_buffer);
		return {m_storage.get(), m_storage->Offset(vaddr)};
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	const auto        pending_labels = m_pending_gpu_label_count.load(std::memory_order_acquire);
	const auto        remove_epoch   = m_gpu_modified_remove_epoch.load(std::memory_order_acquire);
	const WrittenMemo now {.vaddr                     = vaddr,
	                       .size                      = size,
	                       .cpu_epoch                 = RegionManager::CpuDirtyEpoch(),
	                       .gpu_epoch                 = RegionManager::GpuCleanEpoch(),
	                       .region_epoch              = CpuModificationEpoch(vaddr, size),
	                       .registration              = RegistrationEpoch(),
	                       .gpu_modified_remove_epoch = remove_epoch};
	auto&      memo        = (*m_written_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % WrittenMemoSlots];
	const bool memo_covers = memo.Covers(now);
	if (pending_labels == 0 && memo_covers && memo.gpu_modified_remove_epoch == remove_epoch) {
		if (MirrorCheck()) CheckMirrorRange(vaddr, size);
	} else {
		bool     need_sync           = false;
		uint64_t locked_remove_epoch = remove_epoch;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			InvalidatePendingGpuLabelsLocked(vaddr, size);
			const bool added = m_gpu_modified_ranges.Add(vaddr, size);
			if (added) {
				NoteGpuModifiedChange(vaddr, size, true);
			}
			locked_remove_epoch = m_gpu_modified_remove_epoch.load(std::memory_order_relaxed);
			need_sync           = added || !memo_covers;
			if (need_sync && !added) {
				NoteGpuLines(vaddr, size);
			}
		}
		if (need_sync) {
			(void)SynchronizeRange(vaddr, size, true, is_texel_buffer);
			WrittenMemo updated               = now;
			updated.gpu_modified_remove_epoch = locked_remove_epoch;
			memo                              = updated;
		} else {
			if (MirrorCheck()) CheckMirrorRange(vaddr, size);
			memo.gpu_modified_remove_epoch = locked_remove_epoch;
		}
	}
	ForgetColorMetadataChecks(vaddr, size);
	NoteWrite(vaddr, size, writer);
	return {m_storage.get(), m_storage->Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRangeWithProvenWrites(uint64_t vaddr, uint64_t size, std::span<const GuestRange> writes) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || writes.empty());
	MaterializeWaitLabels(vaddr, size);
	if ((vaddr & 3u) != 0) {
		return ObtainRange(vaddr, size, true, false, ObtainFrom::Any, HeapWriteSource::Shader);
	}
	RequestRange(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);

	for (const auto& range: writes) {
		m_gpu_write_epochs.NoteWrite(range.address, range.size);
		m_scheduler.Context().CollectHotPageWrites(range.address, range.size);
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			InvalidatePendingGpuLabelsLocked(range.address, range.size);
			if (m_gpu_modified_ranges.Add(range.address, range.size)) {
				NoteGpuModifiedChange(range.address, range.size, true);
			}
		}
		(void)SynchronizeRange(range.address, range.size, true, false);
		ForgetColorMetadataChecks(range.address, range.size);
		NoteWrite(range.address, range.size, HeapWriteSource::Shader);
	}
	return {m_storage.get(), m_storage->Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainReach(uint64_t vaddr, uint64_t size, GuestRange reach, bool is_written,
                                                      bool is_texel_buffer, std::span<const GuestRange> writes) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || reach.size == 0 || reach.address < vaddr ||
	        reach.End() > vaddr + size);
	if (!m_guest_mirror->MapWindows(vaddr, size)) {
		return ObtainRange(vaddr, size, is_written, is_texel_buffer, ObtainFrom::Any, HeapWriteSource::Shader);
	}
	const auto [buffer, offset] =
	    writes.empty() ? ObtainRange(reach.address, reach.size, is_written, is_texel_buffer, ObtainFrom::Mirror,
	                                 HeapWriteSource::Shader)
	                   : ObtainRangeWithProvenWrites(reach.address, reach.size, writes);
	const auto base = m_storage->Offset(vaddr);
	EXIT_IF(buffer != m_storage.get() || offset != base + (reach.address - vaddr));
	return {m_storage.get(), base};
}

bool BufferCache::PrepareDeviceAddressRead(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return true;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		Common::HackNotice::Report("device address read outside guest memory skipped with the ray tracing data that "
		                           "needed it",
		                           "BufferCache::PrepareDeviceAddressRead", 0, 0,
		                           fmt::format("0x{:x}, {} bytes", vaddr, size));
		return false;
	}
	MaterializeWaitLabels(vaddr, size);
	RequestRange(vaddr, size);
	m_guest_mirror->NoteDevice(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);
	return true;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRangeForImage(uint64_t vaddr, uint64_t size) {
	if (m_guest_mirror->Holds(vaddr, size) && Holds(vaddr, size)) {
		if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
			m_resources->ApplyReplayedWrites(vaddr, size);
		}
		m_guest_mirror->Use(vaddr, size);
		(void)SynchronizeRange(vaddr, size, false, false);
		return {m_storage.get(), m_storage->Offset(vaddr)};
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainRange(vaddr, size, false, false);
	}
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size) &&
		    !Libs::LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::DrainHostCopies() {
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
		copies->Drain();
	}
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds,
                             uint64_t label_dependency_tick) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gpu_write_epochs.NoteNonGuest();
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	if ((value & 0xfu) == 0) {
		(void)m_texture_cache.ClearMeta({vaddr, size});
	}
	const bool wait_label = label_dependency_tick != 0 &&
	                        (!m_scheduler.IsFree(label_dependency_tick) ||
	                         m_scheduler.PriorityOperationsPendingThrough(label_dependency_tick));
	if (!IsRegionGpuModified(vaddr, size) && !wait_label) {
		InvalidateMemory(vaddr, size);
		m_texture_cache.InvalidateMemory(vaddr, size);
		DrainHostCopies();
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		m_texture_cache.NoteMetaFill(vaddr, size, value, true);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainRange(vaddr, size, true, true);
	m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
	dst->Fill(dst_offset, size, value);
	m_texture_cache.ApplyPartialBufferCopy(vaddr, size, *dst, dst_offset);
	m_texture_cache.NoteMetaFill(vaddr, size, value, false);
}

bool BufferCache::ReplicateBuffer(uint64_t destination, uint64_t count, uint64_t source,
                                  uint64_t pattern) {
	const auto size = count * sizeof(uint32_t);
	const auto from = pattern * sizeof(uint32_t);
	if (destination == 0 || source == 0 || ((destination | source) & 3u) != 0 || count == 0 ||
	    pattern == 0 || (destination < source + from && source < destination + size) ||
	    IsRegionGpuModified(destination, size) || IsRegionGpuModified(source, from) ||
	    m_texture_cache.FindImageFromRange(source, from)) {
		return false;
	}
	m_gpu_write_epochs.NoteWrite(destination, size);
	(void)m_texture_cache.ClearMeta({destination, size});
	InvalidateMemory(destination, size);
	m_texture_cache.InvalidateMemory(destination, size);
	DrainHostCopies();
	auto*      target = reinterpret_cast<uint8_t*>(destination);
	const auto first  = std::min(size, from);
	std::memcpy(target, reinterpret_cast<const void*>(source), first);
	for (uint64_t written = first; written < size;) {
		const auto chunk = std::min(written, size - written);
		std::memcpy(target + written, target, chunk);
		written += chunk;
	}
	LibKernel::Memory::NoteEmulatorWrite(destination, size);
	return true;
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds, uint64_t label_dependency_tick) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	if (dst_memory) {
		m_gpu_write_epochs.NoteWrite(dst_vaddr, size);
	} else {
		m_gpu_write_epochs.NoteNonGuest();
	}
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	const bool wait_label = label_dependency_tick != 0 &&
	                        (!m_scheduler.IsFree(label_dependency_tick) ||
	                         m_scheduler.PriorityOperationsPendingThrough(label_dependency_tick));
	if (src_memory && dst_memory && !wait_label && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		DrainHostCopies();
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		LibKernel::Memory::NoteEmulatorWrite(dst_vaddr, size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	auto [src, src_offset] = src_memory ? ObtainRange(src_vaddr, size, false, true)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainRange(dst_vaddr, size, true, true)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	if (dst_memory) {
		m_texture_cache.ProtectPendingImageWriteBacks(dst_vaddr, size);
	}
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	if (dst_memory) {
		m_texture_cache.ApplyPartialBufferCopy(dst_vaddr, size, *dst, dst_offset);
	}
}

void BufferCache::WriteTicks::Assign(uint64_t begin, uint64_t end, uint64_t tick) {
	if (begin >= end) {
		return;
	}
	auto& recent = m_recent[((begin ^ (end << 24u)) * 0x9e3779b97f4a7c15ull) >> 56u];
	if (recent.begin == begin && recent.end == end && recent.tick == tick) {
		return;
	}
	recent = {begin, end, tick};
	auto it = m_ranges.lower_bound(begin);
	if (it != m_ranges.end() && it->first == begin && it->second.end == end) {
		it->second.tick = tick;
		return;
	}
	if (it != m_ranges.begin()) {
		const auto previous = std::prev(it);
		if (previous->second.end > begin) {
			const auto right       = previous->second;
			previous->second.end = begin;
			it                     = m_ranges.emplace_hint(it, begin, right);
		}
	}
	while (it != m_ranges.end() && it->first < end) {
		if (it->second.end > end) {
			const auto tail = it->second;
			m_ranges.erase(it);
			m_ranges.emplace(end, tail);
			break;
		}
		it = m_ranges.erase(it);
	}
	m_ranges.emplace(begin, Range {end, tick});
}

uint64_t BufferCache::WriteTicks::Latest(uint64_t begin, uint64_t end) const {
	auto it = m_ranges.upper_bound(begin);
	if (it != m_ranges.begin()) {
		--it;
	}
	uint64_t latest = 0;
	uint64_t cursor = begin;
	for (; it != m_ranges.end() && it->first < end && cursor < end; ++it) {
		if (it->second.end <= cursor) {
			continue;
		}
		if (it->first > cursor) {
			return UINT64_MAX;
		}
		latest = std::max(latest, it->second.tick);
		cursor = it->second.end;
	}
	return cursor >= end ? latest : UINT64_MAX;
}

void BufferCache::NoteWaitLabel(uint64_t address, uint32_t bytes, uint64_t tick) {
	if (m_resources != nullptr && bytes != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, bytes);
	}
	for (uint32_t offset = 0; offset < bytes; offset += sizeof(uint32_t)) {
		m_wait_labels.insert_or_assign(address + offset, tick);
	}
}

void BufferCache::MaterializeWaitLabels(uint64_t address, uint64_t bytes) {
	if (m_resources != nullptr && bytes != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, bytes);
	}
	MaterializePendingLabels(address, bytes);
}

void BufferCache::MaterializePendingLabels(uint64_t address, uint64_t bytes) {
	if (m_wait_labels.empty() || bytes == 0) return;
	const auto end = bytes > UINT64_MAX - address ? UINT64_MAX : address + bytes;
	const auto begin = Common::AlignDown(address, sizeof(uint32_t));
	for (;;) {
		const auto it = m_wait_labels.lower_bound(begin);
		if (it == m_wait_labels.end() || it->first >= end) return;
		const auto word_address = it->first;
		m_wait_labels.erase(it);
		if (const auto label = m_scheduler.FindPendingLabel(word_address, sizeof(uint32_t))) {
			if (!label->gpu_ordered) {
				WriteWaitLabel(word_address, static_cast<uint32_t>(label->value));
			}
		} else if (const auto tick = m_scheduler.PendingGuestTick(word_address, sizeof(uint32_t)); tick != 0) {
			KYTY_FRAME_STAGE(Label);
			if (tick == m_scheduler.CurrentTick()) {
				Common::FrameProfile::Count(Common::FrameProfile::Counter::LabelSubmitPending);
			}
			m_scheduler.WaitGuestWrites(word_address, sizeof(uint32_t));
		}
	}
}

void BufferCache::WriteStreamLabel(uint64_t address, const void* data, uint64_t size) {
	if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, size);
	}
	m_scheduler.Context().CollectHotPageWrites(address, size);
	m_texture_cache.InvalidateMemoryFromGPU(address, size);
	const auto [buffer, offset] = ObtainSynchronizedRange(address, size, true, true);
	if (m_upload_batching) FlushUploadBatch();
	m_texture_cache.ProtectPendingImageWriteBacks(address, size);
	const auto source_offset = StreamUpload(data, size, sizeof(uint32_t));
	buffer->CopyFrom(m_scheduler.Current(), m_stream_buffer, source_offset, offset, size);
	m_texture_cache.ApplyPartialBufferCopy(address, size, *buffer, offset);
}

bool BufferCache::TryWriteGpuOrderedData(uint64_t address, const void* data, uint64_t size) {
	if (data == nullptr || size == 0 || (address & 3u) != 0 || (size & 3u) != 0 ||
	    !GuestRange {address, size}.Valid() || m_texture_cache.MayHoldImages(address, size)) {
		return false;
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_inflight_readbacks.empty() &&
		    InFlightReadbackTick(address, address + size) != 0) {
			return false;
		}
		InvalidatePendingGpuLabelsLocked(address, size);
	}
	m_gpu_write_epochs.NoteWrite(address, size);
	WriteStreamLabel(address, data, size);
	return true;
}

bool BufferCache::HasPendingMirrorWork() const noexcept {
	return !m_mirror_dirty.empty() || m_ahead_mirror_requests.HasPending() ||
	       !m_pending_proactive_pages.empty() ||
	       (m_guest_mirror != nullptr && m_guest_mirror->HasPendingBinds());
}

void BufferCache::InvalidateGpuOrderedLabels(uint64_t vaddr, uint64_t size) {
	if (m_scheduler.HasGpuOrderedLabels()) {
		m_scheduler.InvalidateGpuOrderedLabels(vaddr, size);
	}
}

void BufferCache::WriteWaitLabel(uint64_t address, uint32_t value) {
	WriteStreamLabel(address, &value, sizeof(value));
}

void BufferCache::InvalidatePendingGpuLabelsLocked(uint64_t vaddr, uint64_t size) noexcept {
	if (m_pending_gpu_labels.empty() || size == 0) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	std::erase_if(m_pending_gpu_labels, [vaddr, end](const PendingGpuLabel& entry) {
		return entry.address < end && vaddr < entry.address + entry.size;
	});
	m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
}

bool BufferCache::WriteGpuLabel(uint64_t address, const void* data, uint64_t size, GpuLabelToken* token) {
	if (data == nullptr || (size != sizeof(uint32_t) && size != sizeof(uint64_t)) ||
	    (address & 3u) != 0 || !GuestRange {address, size}.Valid() ||
	    m_storage == nullptr || m_guest_mirror == nullptr || !Holds(address, size) ||
	    (m_texture_cache.MayHoldImages(address, size) &&
	     m_texture_cache.IsRegionRegistered(address, size))) {
		return false;
	}
	std::vector<ReadbackPublication::Ticket> publications;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_inflight_readbacks.empty() &&
		    FindInFlightReadback(address, address + size, publications) != 0) {
			return false;
		}
	}
	if (!publications.empty()) {
		for (const auto& publication: publications) {
			publication->gpu_copied.wait(false, std::memory_order_acquire);
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& publication: publications) {
			publication->superseded.store(true, std::memory_order_release);
		}
	}
	WriteStreamLabel(address, data, size);
	if (token != nullptr && m_resources != nullptr) {
		uint64_t value = 0;
		std::memcpy(&value, data, size);
		uint64_t seq = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			InvalidatePendingGpuLabelsLocked(address, size);
			seq = ++m_gpu_label_seq;
			m_pending_gpu_labels.push_back({address, size, seq});
			m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
		}
		NotePageLabelTick(address, size);
		*token = {
		    .address       = address,
		    .size          = size,
		    .seq           = seq,
		    .mapping_epoch = m_resources->MappingEpoch(),
		    .bda_epoch     = m_device_address_epoch.load(std::memory_order_acquire),
		    .value         = value,
		};
	}
	return true;
}

void BufferCache::CompleteGpuLabel(const GpuLabelToken& token) {
	if (token.seq == 0 || token.size == 0 || m_resources == nullptr) {
		return;
	}
	const auto pages_begin = Common::AlignDown(token.address, TRACKER_PAGE_SIZE);
	const auto pages_end   = Common::AlignUp(token.address + token.size, TRACKER_PAGE_SIZE);
	bool       completed   = false;
	{
		auto       mapped_lock = m_resources->TryLockMappedRangesShared();
		const bool mapped_ok   = mapped_lock.owns_lock() &&
		                         !m_resources->UnmappedSinceLocked(token.mapping_epoch, token.address, token.size) &&
		                         m_resources->IsMappedLocked(token.address, token.size);
		if (!mapped_ok && mapped_lock.owns_lock()) {
			mapped_lock.unlock();
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		struct PendingLabelCountSync {
			const std::vector<PendingGpuLabel>& labels;
			std::atomic<uint32_t>&              count;
			~PendingLabelCountSync() noexcept {
				count.store(static_cast<uint32_t>(labels.size()), std::memory_order_release);
			}
		};
		const PendingLabelCountSync sync_label_count {m_pending_gpu_labels, m_pending_gpu_label_count};
		const auto it = std::find_if(m_pending_gpu_labels.begin(), m_pending_gpu_labels.end(),
		                             [&](const PendingGpuLabel& entry) {
			                             return entry.seq == token.seq && entry.address == token.address &&
			                                    entry.size == token.size;
		                             });
		if (it == m_pending_gpu_labels.end()) {
			return;
		}
		m_pending_gpu_labels.erase(it);
		if (!mapped_ok ||
		    m_device_address_epoch.load(std::memory_order_acquire) != token.bda_epoch ||
		    m_texture_cache.MayHoldImages(token.address, token.size) ||
		    InFlightReadbackTick(pages_begin, pages_end) != 0 ||
		    !m_gpu_modified_ranges.Contains(token.address, token.size)) {
			return;
		}
		const void* backing = LibKernel::Memory::FindBackingPointer(token.address, token.size);
		if (backing == nullptr) {
			return;
		}
		void* dst = const_cast<void*>(backing);
		if (token.size == sizeof(uint32_t) && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
			*static_cast<volatile uint32_t*>(dst) = static_cast<uint32_t>(token.value);
		} else if (token.size == sizeof(uint64_t) && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
			*static_cast<volatile uint64_t*>(dst) = token.value;
		} else {
			std::memcpy(dst, &token.value, token.size);
		}
		if (m_gpu_modified_ranges.Subtract(token.address, token.size)) {
			NoteGpuModifiedChange(token.address, token.size, false);
		}
		for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
			    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
			} else {
				ForgetCurrentGpuLines(page, TRACKER_PAGE_SIZE);
			}
		}
		completed = true;
	}
	if (completed) {
		LibKernel::Memory::NoteEmulatorWrite(token.address, token.size);
	}
}

void BufferCache::CompareWaitLabel(uint64_t address, uint32_t bytes, uint64_t reference, uint64_t mask,
                                   uint32_t function, Buffer& result) {
	KYTY_FRAME_STAGE(Label);
	struct Push {
		uint32_t reference[2];
		uint32_t mask[2];
		uint32_t index;
		uint32_t wide;
		uint32_t function;
	};
	if (!m_wait_pipeline) {
		const vk::DescriptorSetLayoutBinding bindings[] {
		    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
		    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
		};
		vk::DescriptorSetLayoutCreateInfo set {};
		set.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
		set.setBindings(bindings);
		RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(&set, nullptr, &m_wait_set_layout),
		                     "create wait label descriptor layout");
		const vk::PushConstantRange range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo layout {};
		layout.setSetLayouts(m_wait_set_layout);
		layout.setPushConstantRanges(range);
		RequireVulkanSuccess(m_graphics.device.createPipelineLayout(&layout, nullptr, &m_wait_layout),
		                     "create wait label pipeline layout");
		m_wait_pipeline = CreateComputePipeline(m_graphics.device, WAIT_REG_MEM_SPV, m_wait_layout, "create wait label pipeline");
	}
	const auto [buffer, offset] = ObtainRange(address, bytes, false);
	const auto base = Common::AlignDown(offset, m_graphics.StorageMinAlignment());
	const vk::DescriptorBufferInfo infos[] {
	    {buffer->Handle(), base, offset - base + bytes},
	    {result.Handle(), 0, sizeof(uint32_t)},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding = i;
		writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
		writes[i].descriptorCount = 1;
		writes[i].pBufferInfo = &infos[i];
	}
	const Push push {{static_cast<uint32_t>(reference), static_cast<uint32_t>(reference >> 32u)},
	                 {static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32u)},
	                 static_cast<uint32_t>((offset - base) / 4u), bytes == 8u, function};
	m_scheduler.EndRendering();
	const auto native = m_scheduler.Current().Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eHostWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	                       vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0, nullptr, 0, nullptr);
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_wait_pipeline);
	native.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_wait_layout, 0, writes);
	native.pushConstants(m_wait_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(1, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                       vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eAllCommands,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
}

void BufferCache::CommitWriteTicks() {
	if (m_pending_writes.empty() && !m_device_address_pending) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto& [vaddr, size]: m_pending_writes) {
		m_write_ticks.Assign(vaddr, vaddr + size, tick);
	}
	if (!m_mirror_lines.empty()) {
		for (const auto& [vaddr, size]: m_pending_writes) {
			MarkMirrorLinesWritten(vaddr, size, tick);
		}
	}
	m_pending_writes.clear();
	if (m_device_address_pending) {
		m_device_address_pending = false;
		m_device_address_tick    = tick;
	}
}

void BufferCache::MarkMirrorLinesWritten(uint64_t vaddr, uint64_t size, uint64_t tick) {
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	for (auto it = m_mirror_lines.lower_bound(Common::AlignDown(vaddr, MirrorLineSize));
	     it != m_mirror_lines.end() && it->first < end; ++it) {
		InvalidateAheadMirrorLine(it->first);
		auto& line = it->second;
		line.tick  = 0;
		if (line.dirty_tick != tick) {
			line.dirty_tick = tick;
			m_mirror_dirty.push_back(it->first);
		}
	}
}

void BufferCache::AddMirrorLine(uint64_t line) {
	if (m_mirror_free_slots.empty()) {
		if (m_mirror_lines.size() < MaxMirrorLines) {
			m_mirror_free_slots.push_back(static_cast<uint32_t>(m_mirror_lines.size()));
		} else {
			std::vector<uint64_t> uses;
			uses.reserve(m_mirror_lines.size());
			for (const auto& [address, entry]: m_mirror_lines) {
				uses.push_back(entry.last_use);
			}
			std::nth_element(uses.begin(), uses.begin() + uses.size() / 2, uses.end());
			const auto oldest = uses[uses.size() / 2];
			for (auto it = m_mirror_lines.begin(); it != m_mirror_lines.end();) {
				if (it->second.last_use <= oldest) {
					InvalidateAheadMirrorLine(it->first);
					m_mirror_free_slots.push_back(it->second.slot);
					it = m_mirror_lines.erase(it);
				} else {
					++it;
				}
			}
		}
	}
	MirrorLine entry;
	entry.slot = m_mirror_free_slots.back();
	m_mirror_free_slots.pop_back();
	entry.last_use = ++m_mirror_uses;
	entry.dirty_tick = m_scheduler.CurrentTick();
	m_mirror_lines.emplace(line, entry);
	m_mirror_dirty.push_back(line);
}

bool BufferCache::TryReadMirroredGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	KYTY_FRAME_STAGE(Readback);
	if (size == 0 || size > MirrorMaxRead || m_device_address_pending ||
	    !GuestGpu::IsGpuThread()) {
		return false;
	}
	ApplyPendingReplayedWrites();
	uint64_t needed  = m_device_address_tick;
	bool     unknown = false;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (InFlightReadbackTick(vaddr, vaddr + size) != 0) {
			return false;
		}
		for (const auto& [address, bytes]: m_pending_writes) {
			if (address < vaddr + size && vaddr < address + bytes) {
				return false;
			}
		}
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
			const auto latest = m_write_ticks.Latest(start, end);
			unknown |= latest == UINT64_MAX;
			needed = std::max(needed, latest);
		});
	}
	if (unknown) {
		return false;
	}
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
	uint64_t   wait  = 0;
	bool       held  = true;
	std::array<uint32_t, MirrorMaxRead / MirrorLineSize + 1> slots {};
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			AddMirrorLine(line);
			held = false;
			continue;
		}
		auto& entry    = it->second;
		entry.last_use = ++m_mirror_uses;
		slots[(line - first) / MirrorLineSize] = entry.slot;
		if (entry.tick == 0 || entry.tick < needed) {
			held = false;
			if (entry.dirty_tick != m_scheduler.CurrentTick()) {
				entry.dirty_tick = m_scheduler.CurrentTick();
				m_mirror_dirty.push_back(line);
			}
		}
		wait = std::max(wait, entry.tick);
	}
	if (!held || wait >= m_scheduler.CurrentTick()) {
		return false;
	}
	m_scheduler.GetMasterSemaphore().Wait(wait);
	m_scheduler.WaitPriorityOperations(needed);
	if (!Libs::LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return false;
	}
	const auto* mapped = m_mirror->Mapped().data();
	std::lock_guard readback_lock(m_readback_state_mutex);
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		while (start < end) {
			const auto line   = Common::AlignDown(start, MirrorLineSize);
			const auto chunk  = std::min(end, line + MirrorLineSize) - start;
			const auto slot   = slots[(line - first) / MirrorLineSize];
			const auto offset = uint64_t {slot} * MirrorLineSize + (start - line);
			m_mirror->Invalidate(offset, chunk);
			std::memcpy(static_cast<uint8_t*>(data) + (start - vaddr), mapped + offset, chunk);
			Libs::LibKernel::Memory::WriteBacking(start, mapped + offset, chunk);
			start += chunk;
		}
	});
	if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
		NoteGpuModifiedChange(vaddr, size, false);
		UnmarkPagesWithoutGpuBytes(vaddr, size);
		const auto page_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto page_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		if (InFlightReadbackTick(page_begin, page_end) == 0) {
			ForgetCurrentGpuLines(vaddr, size);
		}
	}
	if (m_mirror && m_mirror->IsCoherent()) {
		m_ahead_mirror_mapped.store(mapped, std::memory_order_release);
		for (auto line = first; line < last; line += MirrorLineSize) {
			if (m_gpu_modified_ranges.Intersects(line, MirrorLineSize)) {
				const auto it = m_mirror_lines.find(line);
				if (it != m_mirror_lines.end() && it->second.tick != 0) {
					PublishAheadMirrorLine(line, it->second.slot, it->second.tick);
				}
			}
		}
	}
	return true;
}

void BufferCache::UnmarkPagesWithoutGpuBytes(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end; page += TRACKER_PAGE_SIZE) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) &&
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
		    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
			UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
}

void BufferCache::RecordMirrorCopies(CommandBuffer& command) {
	if (!m_wait_labels.empty()) {
		const auto oldest = m_scheduler.OldestPriorityTick();
		std::erase_if(m_wait_labels, [oldest](const auto& word) { return word.second < oldest; });
	}
	if (!GuestGpu::IsGpuThread()) {
		return;
	}
	uint64_t requested_line = 0;
	while (m_ahead_mirror_requests.Pop(requested_line)) {
		if (m_mirror_lines.find(requested_line) == m_mirror_lines.end() && Holds(requested_line, MirrorLineSize)) {
			AddMirrorLine(requested_line);
		}
	}
	if (m_mirror_dirty.empty()) {
		RecordProactiveFeedback();
		return;
	}
	if (!m_mirror) {
		m_mirror = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                    vk::BufferUsageFlagBits::eTransferDst,
		                                    uint64_t {MaxMirrorLines} * MirrorLineSize);
		if (m_mirror->IsCoherent()) {
			m_ahead_mirror_mapped.store(m_mirror->Mapped().data(), std::memory_order_release);
		}
	}
	std::sort(m_mirror_dirty.begin(), m_mirror_dirty.end());
	m_mirror_dirty.erase(std::unique(m_mirror_dirty.begin(), m_mirror_dirty.end()),
	                     m_mirror_dirty.end());
	const auto tick = m_scheduler.CurrentTick();
	command.EndRendering();
	const auto native = command.Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
	                       nullptr);
	std::vector<vk::BufferCopy> copies;
	const bool publish  = m_ahead_mirror_mapped.load(std::memory_order_relaxed) != nullptr;
	for (const auto line: m_mirror_dirty) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end() || !Holds(line, MirrorLineSize)) {
			continue;
		}
		copies.push_back({m_storage->Offset(line), uint64_t {it->second.slot} * MirrorLineSize, MirrorLineSize});
		it->second.tick = tick;
		if (publish) {
			PublishAheadMirrorLine(line, it->second.slot, tick);
		}
	}
	CopyMirror(*m_guest_mirror, native, m_mirror->Handle(), copies, MirrorCopy::Download);
	m_mirror_dirty.clear();
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
	RecordProactiveFeedback();
}

void BufferCache::RecordProactiveFeedback() {
	if (m_pending_proactive_pages.empty() || m_resources == nullptr || m_storage == nullptr ||
	    m_guest_mirror == nullptr) {
		m_pending_proactive_pages.clear();
		return;
	}
	static constexpr size_t   MaxPagesPerFlush = 8;
	static constexpr uint64_t MaxBytesPerFlush = 16 * 1024;
	std::sort(m_pending_proactive_pages.begin(), m_pending_proactive_pages.end());
	m_pending_proactive_pages.erase(std::unique(m_pending_proactive_pages.begin(), m_pending_proactive_pages.end()),
	                                m_pending_proactive_pages.end());
	std::vector<uint64_t> candidates;
	candidates.swap(m_pending_proactive_pages);
	const auto mapping_epoch = m_resources->MappingEpoch();
	std::vector<uint64_t> eligible;
	eligible.reserve(candidates.size());
	for (const auto page: candidates) {
		if (!Holds(page, TRACKER_PAGE_SIZE) ||
		    m_texture_cache.IsRegionRegistered(page, TRACKER_PAGE_SIZE) ||
		    !m_resources->IsMapped(page, TRACKER_PAGE_SIZE)) {
			continue;
		}
		eligible.push_back(page);
	}
	if (eligible.empty() || m_resources->MappingEpoch() != mapping_epoch) {
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	uint64_t                                   total_bytes = 0;
	size_t                                     page_count  = 0;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto page: eligible) {
			if (page_count >= MaxPagesPerFlush || total_bytes >= MaxBytesPerFlush) {
				break;
			}
			if (InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) != 0 ||
			    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			bool added = false;
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE, [&](uint64_t first, uint64_t last) {
				const auto bytes = last - first;
				if (bytes == 0 || ((first | bytes) & 3u) != 0 || bytes > TRACKER_PAGE_SIZE ||
				    bytes > CopyFeedback::SlotSize || bytes > MaxBytesPerFlush - total_bytes) {
					return;
				}
				ranges.emplace_back(first, bytes);
				total_bytes += bytes;
				added = true;
			});
			if (added) {
				++page_count;
			}
		}
	}
	if (ranges.empty() || m_resources->MappingEpoch() != mapping_epoch) {
		return;
	}
	if (!m_copy_feedback) {
		m_copy_feedback = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
	}
	auto& feedback = *m_copy_feedback;
	auto& master   = m_scheduler.GetMasterSemaphore();
	master.Refresh();
	const auto completed = master.KnownGpuTick();
	const auto tick      = m_scheduler.CurrentTick();
	std::vector<vk::BufferCopy> copies;
	copies.reserve(ranges.size());
	for (const auto& [vaddr, size]: ranges) {
		size_t selected = CopyFeedback::SlotCount;
		for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
			for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
				const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
				const auto& slot = feedback.slots[i];
				if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
					selected = i;
					break;
				}
			}
		}
		if (selected == CopyFeedback::SlotCount) {
			break;
		}
		auto& slot = feedback.slots[selected];
		if (slot.address != 0 && feedback.Erase(slot.address)) {
			feedback.Count(slot, -1);
		}
		InvalidateCopyFeedback(vaddr, size);
		copies.push_back({m_guest_mirror->Offset(vaddr), selected * CopyFeedback::SlotSize, size});
		slot = {vaddr, size, tick, mapping_epoch};
		if (feedback.Insert(vaddr, selected)) {
			feedback.Count(slot, 1);
		}
		feedback.cursor = (selected + 1) % CopyFeedback::SlotCount;
	}
	m_copy_feedback_entries = feedback.index.size();
	if (copies.empty()) {
		return;
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	RecordMirrorDownload(*m_guest_mirror, native, feedback.download.Handle(), copies);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
}

namespace {

constexpr size_t AheadMirrorHash(uint64_t line) noexcept {
	uint64_t h = (line >> 6u) * 0x9e3779b97f4a7c15ull;
	h ^= h >> 30u;
	return static_cast<size_t>(h);
}

}

void BufferCache::PublishAheadMirrorLine(uint64_t line, uint32_t slot, uint64_t copy_tick) noexcept {
	const auto base   = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
	size_t     target = AheadMirrorSlots;
	for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
		const auto idx   = (base + probe) & (AheadMirrorSlots - 1);
		const auto& entry = m_ahead_mirror_table[idx];
		if (entry.copy_tick.load(std::memory_order_relaxed) == 0) {
			if (target == AheadMirrorSlots) target = idx;
			continue;
		}
		if (entry.line.load(std::memory_order_relaxed) == line) {
			target = idx;
			break;
		}
	}
	if (target == AheadMirrorSlots) {
		target = base;
	}
	auto&      entry     = m_ahead_mirror_table[target];
	const bool was_empty = entry.copy_tick.load(std::memory_order_relaxed) == 0;
	const auto seq       = entry.seq.load(std::memory_order_relaxed);
	entry.seq.store(seq + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	entry.line.store(line, std::memory_order_relaxed);
	entry.slot.store(slot, std::memory_order_relaxed);
	entry.copy_tick.store(copy_tick, std::memory_order_relaxed);
	entry.seq.store(seq + 2, std::memory_order_release);
	if (was_empty) {
		m_ahead_mirror_active.fetch_add(1, std::memory_order_relaxed);
	}
}

void BufferCache::InvalidateAheadMirrorLine(uint64_t line) noexcept {
	if (m_ahead_mirror_active.load(std::memory_order_relaxed) == 0) return;
	const auto base = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
	for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
		auto& entry = m_ahead_mirror_table[(base + probe) & (AheadMirrorSlots - 1)];
		if (entry.copy_tick.load(std::memory_order_relaxed) == 0 || entry.line.load(std::memory_order_relaxed) != line) {
			continue;
		}
		const auto seq = entry.seq.load(std::memory_order_relaxed);
		entry.seq.store(seq + 1, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		entry.copy_tick.store(0, std::memory_order_relaxed);
		entry.line.store(0, std::memory_order_relaxed);
		entry.seq.store(seq + 2, std::memory_order_release);
		m_ahead_mirror_active.fetch_sub(1, std::memory_order_relaxed);
	}
}

void BufferCache::InvalidateAheadMirror(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0 || !GuestGpu::IsGpuThread() || m_ahead_mirror_active.load(std::memory_order_relaxed) == 0 ||
	    m_mirror_lines.empty()) {
		return;
	}
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last  = size > UINT64_MAX - vaddr ? UINT64_MAX : Common::AlignUp(vaddr + size, MirrorLineSize);
	if (last <= first || last <= m_mirror_lines.begin()->first || first > m_mirror_lines.rbegin()->first) return;
	for (auto it = m_mirror_lines.lower_bound(first); it != m_mirror_lines.end() && it->first < last; ++it) {
		InvalidateAheadMirrorLine(it->first);
	}
}

bool BufferCache::TryReadAheadMirrored(uint64_t vaddr, void* data, uint64_t size) const noexcept {
	if (size == 0 || size > MirrorMaxRead) return false;
	const auto* mapped = m_ahead_mirror_mapped.load(std::memory_order_acquire);
	if (mapped == nullptr) {
		const auto first = Common::AlignDown(vaddr, MirrorLineSize);
		const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
		for (auto line = first; line < last; line += MirrorLineSize) {
			m_ahead_mirror_requests.Push(line);
		}
		return false;
	}
	const auto completed_tick = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	const auto first          = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last           = Common::AlignUp(vaddr + size, MirrorLineSize);
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto base  = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
		bool       found = false;
		for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
			const auto& entry = m_ahead_mirror_table[(base + probe) & (AheadMirrorSlots - 1)];
			for (uint32_t attempt = 0; attempt < 2; attempt++) {
				const auto s1 = entry.seq.load(std::memory_order_acquire);
				if ((s1 & 1u) != 0) continue;
				const auto entry_line = entry.line.load(std::memory_order_relaxed);
				const auto slot       = entry.slot.load(std::memory_order_relaxed);
				const auto copy_tick  = entry.copy_tick.load(std::memory_order_relaxed);
				std::atomic_thread_fence(std::memory_order_acquire);
				const auto s2 = entry.seq.load(std::memory_order_relaxed);
				if (s1 != s2) continue;
				if (copy_tick != 0 && entry_line == line && copy_tick <= completed_tick) {
					const auto chunk_begin = std::max(vaddr, line);
					const auto chunk_end   = std::min(vaddr + size, line + MirrorLineSize);
					const auto offset      = uint64_t {slot} * MirrorLineSize + (chunk_begin - line);
					std::memcpy(static_cast<uint8_t*>(data) + (chunk_begin - vaddr), mapped + offset,
					            chunk_end - chunk_begin);
					std::atomic_thread_fence(std::memory_order_acquire);
					if (entry.seq.load(std::memory_order_acquire) != s1) {
						return false;
					}
					found = true;
				}
				break;
			}
			if (found) break;
		}
		if (!found) {
			m_ahead_mirror_requests.Push(line);
			return false;
		}
	}
	return true;
}

bool BufferCache::DownloadOnReadbackQueue(std::span<const vk::BufferCopy> copies, uint64_t total_size) {
	KYTY_FRAME_STAGE(Readback);
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	m_readback_count++;
	const auto& buffer         = *m_storage;
	uint64_t needed = m_device_address_tick;
	const auto readback_begin = buffer.GuestAddress(copies.front().srcOffset);
	const auto readback_end   = buffer.GuestAddress(copies.back().srcOffset) + copies.back().size;
	for (const auto& copy: copies) {
		const auto begin = buffer.GuestAddress(copy.srcOffset);
		const auto end   = begin + copy.size;
		for (const auto& [vaddr, size]: m_pending_writes) {
			if (vaddr < end && begin < vaddr + size) {
				return false;
			}
		}
		needed = std::max(needed, m_write_ticks.Latest(begin, end));
	}
	if (needed >= m_scheduler.CurrentTick()) {
		return false;
	}

#if defined(ANYPS5_KYTY)
	const auto submit_from = std::chrono::steady_clock::now();
	bool       submit_reported = false;
	for (uint32_t spins = 0; m_scheduler.SubmittedTick() < needed; ++spins) {
		if (!submit_reported && (spins & 1023u) == 1023u &&
		    std::chrono::steady_clock::now() - submit_from >= std::chrono::seconds(10)) {
			submit_reported = true;
			std::fprintf(stderr,
			             "[kyty] a readback of 0x%" PRIx64 "-0x%" PRIx64 " has waited 10 s for tick %" PRIu64
			             " to be submitted (submitted %" PRIu64 ")\n",
			             readback_begin, readback_end, needed, m_scheduler.SubmittedTick());
		}
		Common::SpinPause();
	}
#else
	while (m_scheduler.SubmittedTick() < needed) {
		Common::SpinPause();
	}
#endif
	auto& device = m_graphics.device;
	if (!m_readback.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		const vk::FenceCreateInfo fence_info {};
		if (MemoryTelemetry::Create(device, pool_info, m_readback.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = m_readback.pool,
		     device.allocateCommandBuffers(&allocate, &m_readback.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &m_readback.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!m_readback.staging || m_readback.staging->Size() < total_size) {
		m_readback.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(total_size, 1024 * 1024), 4 * MiB));
	}
	auto&                       staging = *m_readback.staging;
	const auto command = m_readback.command;
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	vk::MemoryBarrier before {};
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer,
	                        {}, 1, &before, 0, nullptr, 0, nullptr);
	CopyMirror(*m_guest_mirror, command, staging.Handle(), copies, MirrorCopy::Download);
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = staging.Handle();
	after.offset              = 0;
	after.size                = total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	if (needed != 0) {
		m_scheduler.GetMasterSemaphore().Wait(needed);
	}
	vk::SubmitInfo submit {};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	{
		std::lock_guard submit_lock(m_readback_queue_mutex);
		if (const auto result = SubmitReadbackQueue(m_graphics.readback_queue, submit, m_readback.fence, needed);
		    result != vk::Result::eSuccess) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkQueueSubmit", "readback", needed);
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
#if defined(ANYPS5_KYTY)
	constexpr auto     SpinLimit = std::chrono::seconds(10);
	constexpr uint64_t StallNs   = 10'000'000'000ull;
	const auto         spin_from = std::chrono::steady_clock::now();
	for (uint32_t spins = 0;; ++spins) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			break;
		}
		if (status != vk::Result::eNotReady) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, status, "vkGetFenceStatus", "readback", needed);
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		if ((spins & 1023u) == 1023u && std::chrono::steady_clock::now() - spin_from >= SpinLimit) {
			StallSnapshot::StallWatch watch;
			const auto report = [&] {
				auto& master = m_scheduler.GetMasterSemaphore();
				master.Refresh();
				if (needed != 0 && !master.IsFree(needed)) {
					master.ReportStall(needed, watch);
					return;
				}
				static std::atomic_flag reported = ATOMIC_FLAG_INIT;
				if (!reported.test_and_set()) {
					std::fprintf(stderr,
					             "[kyty] a readback copy of 0x%" PRIx64 "-0x%" PRIx64 " on the readback queue has not "
					             "finished in 10 s although the GPU reached its tick %" PRIu64 " (GPU at %" PRIu64
					             "): the readback queue is stuck\n",
					             readback_begin, readback_end, needed, master.KnownGpuTick());
				}
			};
			report();
			auto result = device.waitForFences(1, &m_readback.fence, VK_TRUE, StallNs);
			while (result == vk::Result::eTimeout) {
				report();
				result = device.waitForFences(1, &m_readback.fence, VK_TRUE, StallNs);
			}
			if (result != vk::Result::eSuccess) {
				GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkWaitForFences", "readback", needed);
				EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(result).c_str());
			}
			break;
		}
		Common::SpinPause();
	}
#else
	for (;;) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			break;
		}
		if (status != vk::Result::eNotReady) {
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		Common::SpinPause();
	}
#endif
	(void)device.resetFences(1, &m_readback.fence);
	m_scheduler.WaitPriorityOperations(needed);
	staging.Invalidate(0, total_size);
	const auto* mapped = staging.Mapped().data();
	for (const auto& copy: copies) {
		Libs::LibKernel::Memory::WriteBacking(buffer.GuestAddress(copy.srcOffset),
		                                      mapped + copy.dstOffset, copy.size);
	}
	m_readback.Finish(m_graphics);
	return true;
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	return m_guest_mirror->AnyOwned(vaddr, size);
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
	m_texture_cache.NoteMetadataWrite(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::IsRegionTrackedGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

void BufferCache::NoteReplayedWrite() {
	g_write_block_stats.replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteReplayedCompletion() {
	g_write_block_stats.replayed_completions.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteReplayedEarly(uint64_t count) {
	g_write_block_stats.replayed_early.fetch_add(count, std::memory_order_relaxed);
}

void BufferCache::ApplyReplayedWrite(uint64_t vaddr, uint64_t size) {
	auto&      stats = g_write_block_stats;
	const auto begin = Common::AlignDown(vaddr, uint64_t {4});
	const auto end   = Common::AlignUp(vaddr + size, uint64_t {4});
	if (size == 0 || end - begin > TRACKER_PAGE_SIZE || !GuestRange {begin, end - begin}.Valid()) {
		return;
	}
	if (!m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
		m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
		stats.replayed_marked.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	std::array<uint8_t, TRACKER_PAGE_SIZE> data;
	const bool noted_after = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return m_gpu_modified_ranges.Intersects(begin, end - begin);
	}();
	if (!LibKernel::Memory::TryReadBacking(begin, data.data(), end - begin) ||
	    !WriteAroundGpuWrites(begin, data.data(), end - begin, false)) {
		stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
		InvalidateMemory(begin, end - begin, true);
		return;
	}
	stats.replayed_copied.fetch_add(1, std::memory_order_relaxed);
	if (noted_after) stats.replayed_kept.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::ApplyReplayedWritesBatch(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (ranges.empty()) return;
	auto& stats = g_write_block_stats;
	constexpr uint64_t MaxChunkBytes = 64 * 1024;
	struct PendingCopy {
		uint64_t begin;
		uint64_t end;
		uint64_t payload_offset;
		uint64_t size;
	};
	std::vector<uint8_t>     payload;
	std::vector<PendingCopy> pending;
	std::vector<vk::BufferCopy> copies;
	std::array<uint8_t, TRACKER_PAGE_SIZE> data {};

	const auto flush_chunk = [&] {
		if (pending.empty()) return;
		const auto base_offset = StreamUpload(payload.data(), payload.size(), 4);
		copies.clear();
		copies.reserve(pending.size());
		for (const auto& entry: pending) {
			copies.push_back({base_offset + entry.payload_offset, m_storage->Offset(entry.begin), entry.size});
		}
		auto& command = m_scheduler.Current();
		command.EndRendering();
		const auto native = command.Handle();
		vk::MemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
		                       1, &before, 0, nullptr, 0, nullptr);
		CopyMirror(*m_guest_mirror, native, GetUtilityBuffer(MemoryUsage::Stream).Handle(), copies, MirrorCopy::Upload);
		vk::MemoryBarrier after {};
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
		                       1, &after, 0, nullptr, 0, nullptr);
		for (const auto& entry: pending) {
			NoteWrite(entry.begin, entry.size);
			m_gpu_write_epochs.NoteWrite(entry.begin, entry.size);
		}
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			for (const auto& entry: pending) {
				InvalidatePendingGpuLabelsLocked(entry.begin, entry.size);
				if (m_gpu_modified_ranges.Intersects(entry.begin, entry.size)) {
					stats.replayed_kept.fetch_add(1, std::memory_order_relaxed);
				}
				if (m_inflight_readbacks.empty() || InFlightReadbackTick(entry.begin, entry.end) == 0) {
					if (m_gpu_modified_ranges.Subtract(entry.begin, entry.size)) {
						NoteGpuModifiedChange(entry.begin, entry.size, false);
						UnmarkPagesWithoutGpuBytes(entry.begin, entry.size);
						const auto page_begin = Common::AlignDown(entry.begin, TRACKER_PAGE_SIZE);
						const auto page_end   = Common::AlignUp(entry.end, TRACKER_PAGE_SIZE);
						if (InFlightReadbackTick(page_begin, page_end) == 0) {
							ForgetCurrentGpuLines(entry.begin, entry.size);
						}
					}
				}
			}
		}
		stats.replayed_copied.fetch_add(pending.size(), std::memory_order_relaxed);
		payload.clear();
		pending.clear();
	};

	for (const auto& [raw_begin, raw_end]: ranges) {
		if (raw_end <= raw_begin) continue;
		const auto begin = Common::AlignDown(raw_begin, uint64_t {4});
		const auto end   = Common::AlignUp(raw_end, uint64_t {4});
		const auto size  = end - begin;
		if (size > TRACKER_PAGE_SIZE || !GuestRange {begin, size}.Valid()) continue;
		if (!m_memory_tracker.IsRegionGpuModified(begin, size)) {
			m_memory_tracker.MarkRegionAsCpuModified(begin, size);
			stats.replayed_marked.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		Buffer* buffer = Holds(begin, size) ? m_storage.get() : nullptr;
		if (buffer == nullptr && (IsRegionRegistered(begin, size) || HasGpuDirtyBytes(begin, size))) {
			flush_chunk();
			stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
			InvalidateMemory(begin, size, true);
			continue;
		}
		if (buffer == nullptr) {
			stats.replayed_copied.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		if (payload.size() + size > MaxChunkBytes || (!pending.empty() && begin < pending.back().end)) {
			flush_chunk();
		}
		if (!LibKernel::Memory::TryReadBacking(begin, data.data(), size)) {
			flush_chunk();
			stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
			InvalidateMemory(begin, size, true);
			continue;
		}
		const auto payload_offset = payload.size();
		payload.insert(payload.end(), data.data(), data.data() + size);
		pending.push_back({begin, end, payload_offset, size});
	}
	flush_chunk();
}

bool BufferCache::WriteAroundGpuWrites(uint64_t vaddr, const void* data, uint64_t size, bool write_backing) {
	constexpr uint64_t MaxBytes = 4096;
	if (size == 0 || size > MaxBytes || (vaddr & 3u) != 0 || (size & 3u) != 0 ||
	    !GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	const auto held = Holds(vaddr, size);
	if (!held && IsRegionRegistered(vaddr, size)) {
		return false;
	}
	if (!held && HasGpuDirtyBytes(vaddr, size)) {
		return false;
	}
	if (write_backing && !Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return false;
	}
	if (!held) {
		return true;
	}
	auto&      stream  = GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset  = StreamUpload(data, size, 4);
	auto&      command = m_scheduler.Current();
	command.EndRendering();
	std::array<vk::BufferCopy, 2> copies;
	size_t count = 0;
	for (uint64_t done = 0; done < size;) {
		const auto bytes = m_guest_mirror->ContiguousSize(vaddr + done, size - done);
		if (bytes == 0 || count == copies.size()) EXIT("BufferCache: invalid mirror write range\n");
		copies[count++] = vk::BufferCopy {offset + done, m_guest_mirror->Offset(vaddr + done), bytes};
		done += bytes;
	}
	RecordMirrorUpload(*m_guest_mirror, command.Handle(), stream.Handle(), std::span(copies).first(count));
	NoteWrite(vaddr, size);
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	std::lock_guard readback_lock(m_readback_state_mutex);
	InvalidatePendingGpuLabelsLocked(vaddr, size);
	if (m_inflight_readbacks.empty() || InFlightReadbackTick(vaddr, vaddr + size) == 0) {
		if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
			NoteGpuModifiedChange(vaddr, size, false);
			UnmarkPagesWithoutGpuBytes(vaddr, size);
			const auto page_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto page_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			if (InFlightReadbackTick(page_begin, page_end) == 0) {
				ForgetCurrentGpuLines(vaddr, size);
			}
		}
	}
	return true;
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return HasTrackedGpuDirtyBytes(vaddr, size);
}

bool BufferCache::HasTrackedGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr / PageSize;
	std::lock_guard readback_lock(m_readback_state_mutex);
	if (!m_inflight_readbacks.empty() && size != 0 &&
	    InFlightReadbackTick(vaddr, vaddr + size) != 0) {
		return true;
	}
	if (size == 0 || (vaddr + size - 1) / PageSize != page) {
		return m_gpu_modified_ranges.Intersects(vaddr, size);
	}
	auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
	if (mask.page != page) {
		mask.page = page;
		mask.bits.fill(0);
		const auto base = page * PageSize;
		m_gpu_modified_ranges.ForEachInRange(base, PageSize, [&](uint64_t start, uint64_t end) {
			const auto low  = std::max(start, base) - base;
			const auto high = std::min(end, base + PageSize) - base - 1;
			for (auto word = low / 64; word <= high / 64; word++) {
				const auto from = word == low / 64 ? low % 64 : 0;
				const auto to   = word == high / 64 ? high % 64 : 63;
				mask.bits[word] |= (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			}
		});
	}
	const auto first = vaddr % PageSize;
	const auto last  = first + size - 1;
	for (auto word = first / 64; word <= last / 64; word++) {
		const auto low  = word == first / 64 ? first % 64 : 0;
		const auto high = word == last / 64 ? last % 64 : 63;
		const auto bits = (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
		if ((mask.bits[word] & bits) != 0) {
			return true;
		}
	}
	return false;
}

namespace {

constexpr uint64_t GpuLinePageBits  = 12;
constexpr uint64_t GpuLineBits      = 6;
constexpr uint64_t GpuLineMaxPages  = uint64_t {1} << 16u;
constexpr uint64_t GpuLineMemoPages = 256;
constexpr uint64_t GpuLineChunk     = 512;

uint64_t GpuLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base  = page << GpuLinePageBits;
	const auto low   = (std::max(vaddr, base) - base) >> GpuLineBits;
	const auto high  = (std::min(vaddr + size, base + (uint64_t {1} << GpuLinePageBits)) - base - 1) >> GpuLineBits;
	return (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
}

uint64_t GpuFullLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base           = page << GpuLinePageBits;
	const auto page_end       = base + (uint64_t {1} << GpuLinePageBits);
	const auto clamped_begin  = std::max(vaddr, base) - base;
	const auto clamped_end    = std::min(vaddr + size, page_end) - base;
	const auto first_full     = (clamped_begin + 63u) >> GpuLineBits;
	const auto last_full_excl = clamped_end >> GpuLineBits;
	if (first_full >= last_full_excl) {
		return 0;
	}
	return (~uint64_t {0} >> (64u - last_full_excl)) & (~uint64_t {0} << first_full);
}

template <typename Fn>
void ForEachGpuDwordMask(uint64_t page, uint64_t vaddr, uint64_t size, Fn&& fn) {
	const auto base          = page << GpuLinePageBits;
	const auto page_end      = base + (uint64_t {1} << GpuLinePageBits);
	const auto clamped_begin = std::max(vaddr, base) - base;
	const auto clamped_end   = std::min(vaddr + size, page_end) - base;
	if (clamped_begin >= clamped_end) {
		return;
	}
	const auto first_dw = clamped_begin >> 2u;
	const auto last_dw  = (clamped_end - 1u) >> 2u;
	for (auto word = first_dw / 64u; word <= last_dw / 64u; word++) {
		const auto lo   = word == first_dw / 64u ? (first_dw & 63u) : 0u;
		const auto hi   = word == last_dw / 64u ? (last_dw & 63u) : 63u;
		const auto mask = (~uint64_t {0} >> (63u - hi)) & (~uint64_t {0} << lo);
		fn(static_cast<size_t>(word), mask);
	}
}

size_t GpuLineHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u);
}

size_t GpuDwordHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 48u) & ~(size_t {8} - 1u);
}

size_t PageWriteTickHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 52u);
}

}

BufferCache::GpuDwordSlot* BufferCache::FindGpuDwordSlot(uint64_t page) noexcept {
	const auto key  = page + 1;
	const auto base = GpuDwordHash(page);
	for (size_t way = 0; way < GpuDwordWays; way++) {
		auto& slot = m_gpu_dword_slots[base + way];
		if (slot.page.load(std::memory_order_relaxed) == key) {
			return &slot;
		}
	}
	return nullptr;
}

void BufferCache::ReleaseGpuDwordSlot(GpuDwordSlot& slot) noexcept {
	const auto seq = slot.seq.load(std::memory_order_relaxed);
	slot.seq.store(seq + 1, std::memory_order_release);
	slot.page.store(0, std::memory_order_release);
	for (auto& word: slot.dwords) {
		word.store(0, std::memory_order_release);
	}
	slot.seq.store(seq + 2, std::memory_order_release);
}

BufferCache::GpuDwordSlot* BufferCache::FindOrCreateGpuDwordSlot(uint64_t page) noexcept {
	const auto    key       = page + 1;
	const auto    base      = GpuDwordHash(page);
	GpuDwordSlot* free_slot = nullptr;
	for (size_t way = 0; way < GpuDwordWays; way++) {
		auto&      slot    = m_gpu_dword_slots[base + way];
		const auto current = slot.page.load(std::memory_order_relaxed);
		if (current == key) {
			return &slot;
		}
		if (current == 0 && free_slot == nullptr) {
			free_slot = &slot;
		}
	}
	if (free_slot == nullptr) {
		return nullptr;
	}
	const auto seq = free_slot->seq.load(std::memory_order_relaxed);
	free_slot->seq.store(seq + 1, std::memory_order_release);
	for (auto& word: free_slot->dwords) {
		word.store(0, std::memory_order_release);
	}
	free_slot->page.store(key, std::memory_order_release);
	free_slot->seq.store(seq + 2, std::memory_order_release);
	return free_slot;
}

bool BufferCache::NoteGpuLinePages(uint64_t vaddr, uint64_t size, bool mark_ever, bool set_overflow) noexcept {
	if (size == 0) {
		return true;
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	for (auto page = first; page <= last; page++) {
		const auto   line_mask    = GpuLineMask(page, vaddr, size);
		auto         full_mask    = GpuFullLineMask(page, vaddr, size);
		const auto   partial_mask = line_mask & ~full_mask;
		const auto   key          = page + 1;
		GpuLineSlot* target       = nullptr;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			auto&    slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			uint64_t current = slot.page.load(std::memory_order_acquire);
			if (current == 0 && slot.page.compare_exchange_strong(current, key, std::memory_order_acq_rel)) {
				current = key;
			}
			if (current == key) {
				target = &slot;
				break;
			}
		}
		if (target == nullptr) {
			if (set_overflow) {
				m_gpu_line_overflow.store(true, std::memory_order_release);
				g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			}
			return false;
		}
		GpuDwordSlot* dw_slot = partial_mask != 0 ? FindOrCreateGpuDwordSlot(page) : FindGpuDwordSlot(page);
		if (dw_slot != nullptr) {
			ForEachGpuDwordMask(page, vaddr, size, [&](size_t word, uint64_t mask) {
				dw_slot->dwords[word].fetch_or(mask, std::memory_order_release);
			});
		} else if (partial_mask != 0) {
			full_mask |= partial_mask;
		}
		if (full_mask != 0) {
			target->full_lines.fetch_or(full_mask, std::memory_order_release);
		}
		if (mark_ever) {
			target->ever.fetch_or(line_mask, std::memory_order_release);
		}
		target->current.fetch_or(line_mask, std::memory_order_release);
	}
	return true;
}

bool BufferCache::TryNoteCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	return NoteGpuLinePages(vaddr, size, false, false);
}

void BufferCache::ApplyKeptGpuLinePage(GpuLineSlot& slot, uint64_t page, uint64_t kept_lines,
                                       uint64_t kept_full) noexcept {
	if (kept_lines == 0) {
		slot.current.store(0, std::memory_order_release);
		slot.full_lines.store(0, std::memory_order_release);
		if (auto* dw = FindGpuDwordSlot(page)) {
			ReleaseGpuDwordSlot(*dw);
		}
		return;
	}
	const auto kept_partial = kept_lines & ~kept_full;
	if (kept_partial == 0) {
		slot.full_lines.store(kept_full, std::memory_order_release);
		slot.current.store(kept_lines, std::memory_order_release);
		if (auto* dw = FindGpuDwordSlot(page)) {
			ReleaseGpuDwordSlot(*dw);
		}
		return;
	}
	GpuDwordSlot* dw = FindOrCreateGpuDwordSlot(page);
	if (dw == nullptr) {
		kept_full |= kept_partial;
	}
	if (dw != nullptr) {
		std::array<uint64_t, 16> kept_dwords {};
		const auto               base = page << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, uint64_t {1} << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			ForEachGpuDwordMask(page, from, to - from, [&](size_t word, uint64_t mask) { kept_dwords[word] |= mask; });
		});
		for (size_t word = 0; word < kept_dwords.size(); word++) {
			if (kept_dwords[word] != 0) {
				dw->dwords[word].fetch_or(kept_dwords[word], std::memory_order_release);
			}
		}
		slot.full_lines.store(kept_full, std::memory_order_release);
		for (size_t word = 0; word < kept_dwords.size(); word++) {
			dw->dwords[word].store(kept_dwords[word], std::memory_order_release);
		}
		slot.current.store(kept_lines, std::memory_order_release);
		return;
	}
	slot.full_lines.store(kept_full, std::memory_order_release);
	slot.current.store(kept_lines, std::memory_order_release);
}

void BufferCache::RefreshGpuLineSlot(GpuLineSlot& slot, uint64_t page) noexcept {
	uint64_t   kept_lines = 0;
	uint64_t   kept_full  = 0;
	const auto base       = page << GpuLinePageBits;
	m_gpu_modified_ranges.ForEachInRange(base, uint64_t {1} << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
		kept_lines |= GpuLineMask(page, from, to - from);
		kept_full |= GpuFullLineMask(page, from, to - from);
	});
	ApplyKeptGpuLinePage(slot, page, kept_lines, kept_full);
}

void BufferCache::NoteGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		const auto end = vaddr + size;
		for (auto* list: {&m_gpu_line_current_ranges, &m_gpu_line_ever_ranges}) {
			bool kept = false;
			for (auto& range: *list) {
				if (range.begin.load(std::memory_order_relaxed) <= vaddr && end <= range.end.load(std::memory_order_relaxed)) {
					kept = true;
					break;
				}
			}
			for (auto& range: *list) {
				if (kept) {
					break;
				}
				if (range.end.load(std::memory_order_relaxed) == 0) {
					range.begin.store(vaddr, std::memory_order_release);
					range.end.store(end, std::memory_order_release);
					kept = true;
				}
			}
			if (!kept) {
				m_gpu_line_overflow.store(true, std::memory_order_release);
				g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			}
		}
		return;
	}
	const bool memo = last - first >= GpuLineMemoPages;
	if (memo) {
		for (const auto& range: m_gpu_line_memo) {
			if (range.begin.load(std::memory_order_relaxed) <= vaddr && vaddr + size <= range.end.load(std::memory_order_relaxed)) {
				return;
			}
		}
	}
	if (!NoteGpuLinePages(vaddr, size, true, true)) {
		return;
	}
	if (memo) {
		auto& range = m_gpu_line_memo[m_gpu_line_memo_next++ % GpuLineMemo];
		range.end.store(0, std::memory_order_relaxed);
		range.begin.store(vaddr, std::memory_order_relaxed);
		range.end.store(vaddr + size, std::memory_order_release);
	}
}

void BufferCache::ForgetCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	for (auto& range: m_gpu_line_memo) {
		if (vaddr < range.end.load(std::memory_order_relaxed) && range.begin.load(std::memory_order_relaxed) < end) {
			range.end.store(0, std::memory_order_release);
		}
	}
	constexpr uint64_t MaxDemoteDirtyPages = 4096;
	for (auto& range: m_gpu_line_current_ranges) {
		const auto range_end   = range.end.load(std::memory_order_relaxed);
		const auto range_begin = range.begin.load(std::memory_order_relaxed);
		if (range_end == 0 || vaddr >= range_end || range_begin >= end) {
			continue;
		}
		if (!m_gpu_modified_ranges.Intersects(range_begin, range_end - range_begin)) {
			range.end.store(0, std::memory_order_release);
			continue;
		}
		uint64_t                                   dirty_pages = 0;
		std::vector<std::pair<uint64_t, uint64_t>> subranges;
		m_gpu_modified_ranges.ForEachInRange(range_begin, range_end - range_begin, [&](uint64_t from, uint64_t to) {
			if (dirty_pages > MaxDemoteDirtyPages) {
				return;
			}
			const auto p0 = from >> GpuLinePageBits;
			const auto p1 = (to - 1) >> GpuLinePageBits;
			dirty_pages += p1 - p0 + 1;
			if (dirty_pages <= MaxDemoteDirtyPages) {
				subranges.emplace_back(from, to);
			}
		});
		if (dirty_pages <= MaxDemoteDirtyPages) {
			bool demoted = true;
			for (const auto& [from, to]: subranges) {
				if (!TryNoteCurrentGpuLines(from, to - from)) {
					demoted = false;
					break;
				}
			}
			if (demoted) {
				range.end.store(0, std::memory_order_release);
			}
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineSlots) {
		for (size_t i = 0; i < GpuLineSlots; i++) {
			auto&      slot = m_gpu_line_slots[i];
			const auto key  = slot.page.load(std::memory_order_acquire);
			if (key != 0 && key - 1 >= first && key - 1 <= last &&
			    slot.current.load(std::memory_order_relaxed) != 0) {
				RefreshGpuLineSlot(slot, key - 1);
			}
		}
		return;
	}
	std::array<GpuLineSlot*, GpuLineChunk> slots {};
	std::array<uint64_t, GpuLineChunk>     kept {};
	std::array<uint64_t, GpuLineChunk>     kept_full {};
	for (auto chunk = first; chunk <= last; chunk += GpuLineChunk) {
		const auto chunk_last = std::min(last, chunk + GpuLineChunk - 1);
		bool       any        = false;
		for (auto page = chunk; page <= chunk_last; page++) {
			auto&      found = slots[page - chunk];
			const auto key   = page + 1;
			found            = nullptr;
			for (size_t probe = 0; probe < GpuLineProbes; probe++) {
				auto&      slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
				const auto current = slot.page.load(std::memory_order_acquire);
				if (current == key) {
					if (slot.current.load(std::memory_order_relaxed) != 0) {
						found = &slot;
						any   = true;
					}
					break;
				}
				if (current == 0) {
					break;
				}
			}
		}
		if (!any) {
			continue;
		}
		std::fill_n(kept.begin(), chunk_last - chunk + 1, 0);
		std::fill_n(kept_full.begin(), chunk_last - chunk + 1, 0);
		const auto base = chunk << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, (chunk_last - chunk + 1) << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			const auto from_page = std::max(from >> GpuLinePageBits, chunk);
			const auto to_page   = std::min((to - 1) >> GpuLinePageBits, chunk_last);
			for (auto page = from_page; page <= to_page; page++) {
				kept[page - chunk] |= GpuLineMask(page, from, to - from);
				kept_full[page - chunk] |= GpuFullLineMask(page, from, to - from);
			}
		});
		for (auto page = chunk; page <= chunk_last; page++) {
			if (auto* slot = slots[page - chunk]; slot != nullptr) {
				ApplyKeptGpuLinePage(*slot, page, kept[page - chunk], kept_full[page - chunk]);
			}
		}
	}
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	InvalidateAheadMirror(vaddr, size);
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	ForgetCurrentGpuLines(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
}

void BufferCache::HandOverGpuToCpu(uint64_t cpu_vaddr, uint64_t cpu_size, uint64_t gpu_begin, uint64_t gpu_end) {
	InvalidateAheadMirror(gpu_begin, gpu_end - gpu_begin);
	m_memory_tracker.HandOverGpuToCpu(gpu_begin, gpu_end - gpu_begin, cpu_vaddr, cpu_size);
	ForgetCurrentGpuLines(Common::AlignDown(gpu_begin, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(gpu_end, TRACKER_PAGE_SIZE) - Common::AlignDown(gpu_begin, TRACKER_PAGE_SIZE));
}

bool BufferCache::GpuLinesClean(uint64_t vaddr, uint64_t size, bool ever) const noexcept {
	if (size == 0 || m_gpu_line_overflow.load(std::memory_order_acquire)) {
		return false;
	}
	const auto end = vaddr + size;
	for (const auto& range: ever ? m_gpu_line_ever_ranges : m_gpu_line_current_ranges) {
		const auto range_end = range.end.load(std::memory_order_acquire);
		if (range_end != 0 && vaddr < range_end && range.begin.load(std::memory_order_acquire) < end) {
			return false;
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	for (auto page = first; page <= last; page++) {
		const auto key   = page + 1;
		bool       found = false;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			const auto& slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			const auto  current = slot.page.load(std::memory_order_acquire);
			if (current == key) {
				const auto line_mask = GpuLineMask(page, vaddr, size);
				if (ever) {
					if ((slot.ever.load(std::memory_order_acquire) & line_mask) != 0) {
						return false;
					}
					found = true;
					break;
				}
				const auto overlap = slot.current.load(std::memory_order_acquire) & line_mask;
				if (overlap == 0) {
					found = true;
					break;
				}
				if ((slot.full_lines.load(std::memory_order_acquire) & overlap) != 0) {
					return false;
				}
				const auto dw_base  = GpuDwordHash(page);
				bool       dw_clean = false;
				for (size_t way = 0; way < GpuDwordWays; way++) {
					const auto& dw  = m_gpu_dword_slots[dw_base + way];
					const auto  seq = dw.seq.load(std::memory_order_acquire);
					if ((seq & 1u) != 0) {
						return false;
					}
					if (dw.page.load(std::memory_order_acquire) != key) {
						continue;
					}
					bool dirty = false;
					ForEachGpuDwordMask(page, vaddr, size, [&](size_t word, uint64_t mask) {
						if ((dw.dwords[word].load(std::memory_order_acquire) & mask) != 0) {
							dirty = true;
						}
					});
					std::atomic_thread_fence(std::memory_order_acquire);
					if (dirty || dw.seq.load(std::memory_order_acquire) != seq ||
					    (slot.full_lines.load(std::memory_order_acquire) & overlap) != 0) {
						return false;
					}
					dw_clean = true;
					break;
				}
				if (!dw_clean) {
					return false;
				}
				found = true;
				break;
			}
			if (current == 0) {
				found = true;
				break;
			}
		}
		if (!found) {
			return false;
		}
	}
	return true;
}

bool BufferCache::NeverGpuWritten(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, true);
}

bool BufferCache::NoGpuBytesNow(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, false);
}

void BufferCache::NotePageWriteTick(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	constexpr uint64_t MaxPages = 64;
	const auto         tick     = m_scheduler.CurrentTick();
	const auto         first    = vaddr >> GpuLinePageBits;
	const auto         last     = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= MaxPages) {
		if (m_bulk_write_tick.load(std::memory_order_relaxed) != tick) {
			m_bulk_write_tick.store(tick, std::memory_order_release);
		}
		return;
	}
	for (auto page = first; page <= last; ++page) {
		auto& slot = m_page_write_ticks[PageWriteTickHash(page)];
		if (slot.load(std::memory_order_relaxed) != tick) {
			slot.store(tick, std::memory_order_release);
		}
	}
}

void BufferCache::NotePageLabelTick(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto tick  = m_scheduler.CurrentTick();
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	for (auto page = first; page <= last; ++page) {
		auto& slot = m_page_label_ticks[PageWriteTickHash(page)];
		if (slot.load(std::memory_order_relaxed) < tick) {
			slot.store(tick, std::memory_order_release);
		}
	}
}

void BufferCache::NoteDeviceAddressWriteTick() noexcept {
	const auto tick = m_scheduler.CurrentTick();
	if (m_device_address_write_tick.load(std::memory_order_relaxed) != tick) {
		m_device_address_write_tick.store(tick, std::memory_order_release);
	}
}

bool BufferCache::CanRetireReplayPage(uint64_t address) const noexcept {
	const auto submitted = m_scheduler.SubmittedTick();
	if (m_device_address_write_tick.load(std::memory_order_acquire) > submitted ||
	    m_bulk_write_tick.load(std::memory_order_acquire) > submitted) {
		return false;
	}
	const auto page = address >> GpuLinePageBits;
	const auto slot = PageWriteTickHash(page);
	if (m_page_write_ticks[slot].load(std::memory_order_acquire) > submitted) {
		return false;
	}
	const auto label_tick = m_page_label_ticks[slot].load(std::memory_order_acquire);
	if (label_tick != 0 && label_tick > m_scheduler.KnownGpuTick()) {
		return false;
	}
	return true;
}

void BufferCache::NoteGpuModifiedChange(uint64_t vaddr, uint64_t size, bool dirty) {
	constexpr uint64_t PageSize = 4096;
	if (size == 0) {
		return;
	}
	if (!dirty) {
		m_gpu_modified_remove_epoch.fetch_add(1, std::memory_order_release);
	}
	InvalidateAheadMirror(vaddr, size);
	InvalidatePendingGpuLabelsLocked(vaddr, size);
	if (!dirty && m_trace_writers) {
		m_trace_writers->shader.Subtract(vaddr, size);
		m_trace_writers->immediate.Subtract(vaddr, size);
	}
	if (dirty) {
		NoteGpuLines(vaddr, size);
	}
	const auto first = vaddr / PageSize;
	const auto last  = (vaddr + size - 1) / PageSize;
	const auto apply = [&](DirtyPageMask& mask) {
		const auto base = mask.page * PageSize;
		const auto low  = std::max(vaddr, base) - base;
		const auto high = std::min(vaddr + size, base + PageSize) - base - 1;
		for (auto word = low / 64; word <= high / 64; word++) {
			const auto from = word == low / 64 ? low % 64 : 0;
			const auto to   = word == high / 64 ? high % 64 : 63;
			const auto bits = (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			mask.bits[word] = dirty ? mask.bits[word] | bits : mask.bits[word] & ~bits;
		}
	};
	if (last - first >= m_dirty_masks.size()) {
		for (auto& mask: m_dirty_masks) {
			if (mask.page >= first && mask.page <= last) {
				apply(mask);
			}
		}
		return;
	}
	for (auto page = first; page <= last; page++) {
		auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
		if (mask.page == page) {
			apply(mask);
		}
	}
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

bool BufferCache::DropFreedRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return false;
	ForgetRefaultedBlocks(vaddr, size);
	ForgetCommandBuffers(vaddr, size);
	if (!IsRegionRegistered(vaddr, size)) return false;
	InvalidateMemory(vaddr, size);
	return true;
}

void BufferCache::SubmitGuestMirror(SubmitInfo& submit) {
	const auto wait = m_guest_mirror->Submit();
	if (wait.semaphore) submit.AddGatedWait(wait.semaphore, wait.value, wait.gate, wait.owner);
}

void BufferCache::TickGuestMirror() {
	auto&      mirror = *m_guest_mirror;
	const auto now    = static_cast<uint64_t>(SteadyNs());
	if (m_guest_mirror_line == 0) {
		m_guest_mirror_line   = now;
		m_guest_mirror_frames = Frame();
		return;
	}
	if (now - m_guest_mirror_line < 10'000'000'000) return;
	const auto local      = m_graphics.CanReportMemoryUsage() ? m_graphics.GetLocalMemoryUsage() : LocalMemorySample {};
	const auto seconds    = static_cast<double>(now - m_guest_mirror_line) / 1e9;
	const auto frames     = Frame() - std::exchange(m_guest_mirror_frames, Frame());
	const auto evictions  = std::exchange(m_guest_mirror_evictions, 0);
	const auto stats      = mirror.TakeStats();
	const auto per        = [frames](uint64_t value) { return frames != 0 ? static_cast<double>(value) / static_cast<double>(frames) : 0.0; };
	const auto block      = mirror.BlockSize();
	m_guest_mirror_line   = now;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-mirror] summary of the last {:.1f} s: {} frames; {} blocks of {} KiB bound ({:.1f} MiB, {} chunks of {} MiB) "
	    "in a mirror of {} GiB; {} blocks bound in {} vkQueueBindSparse calls ({:.3f} calls and {:.2f} blocks per frame), {:.2f} "
	    "ms in the calls, {:.1f} ms until they were done (longest {:.2f} ms); {} submissions waited for a bind; {} blocks unbound "
	    "in {} evictions by age; {} chunks in host memory; {} waits for the binder before an eviction; "
	    "{} blocks noted outside the mirror; "
	    "{} reads of unbound blocks; "
	    "{} binds waited for device memory ({:.1f} ms), {} blocks given back early for them, {} blocks left unbound; "
	    "device-local memory {} MiB used for a {} MiB target ({} MiB budget); {} bind requests, {:.3f} ms from the request to the bound block on "
	    "average (longest {:.2f} ms)\n",
	    seconds, frames, stats.bound_blocks, block >> 10u, static_cast<double>(stats.bound_blocks * block) / static_cast<double>(MiB),
	    stats.chunks, std::max(GuestMirror::ChunkBytes, block) / MiB, mirror.Size() / GuestMirror::GiB, stats.blocks, stats.calls,
	    per(stats.calls), per(stats.blocks), static_cast<double>(stats.call_ns) / 1e6, static_cast<double>(stats.done_ns) / 1e6,
	    static_cast<double>(stats.longest_ns) / 1e6, stats.waits, stats.unbound_blocks, evictions, stats.spilled_chunks, stats.settles,
	    mirror.OutsideBlocks(),
	    stats.unbound_reads, stats.starvations, static_cast<double>(stats.starved_ns) / 1e6, stats.early_unbinds, stats.spoiled_blocks,
	    local.usage / MiB, local.target / MiB, local.budget / MiB, stats.requests,
	    stats.requests != 0 ? static_cast<double>(stats.request_ns) / 1e6 / static_cast<double>(stats.requests) : 0.0,
	    static_cast<double>(stats.request_longest_ns) / 1e6));
	if (m_host_view->Enabled()) {
		const auto host                     = m_host_view->Totals();
		const auto holes                    = m_host_view->TakeHoleChecks();
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] {} imports of guest memory ({:.1f} MiB), {} refused; {} unmapped imports kept until the GPU work "
		    "recorded before their unmap was done ({} still kept, {} waits for a dispatch that may store through them); "
		    "{:.1f} MiB "
		    "copied in command order into blocks bound behind a dispatch that stores by device address; {:.1f} MiB of mapped "
		    "memory without an import bound for the dispatches whose reach is not known; {} shader accesses went to guest "
		    "memory through an import ({:.2f} per frame); {} unimported holes checked for populated pages, {} kept "
		    "unchecked, {} of them only by the block counts of their own backing file; {} of {} refreshes found no "
		    "backing file or hole changed since a refresh that checked none\n",
		    host.imports, static_cast<double>(host.bytes) / static_cast<double>(MiB), host.refused, host.retired, host.retiring, host.waits,
		    static_cast<double>(host.ordered) / static_cast<double>(MiB),
		    static_cast<double>(m_unimported_bytes) / static_cast<double>(MiB), m_host_accesses, per(m_host_accesses),
		    holes.checked, holes.kept, holes.kept_by_file, holes.quiet, holes.refreshes));
		m_host_accesses = 0;
		if (!m_host_access_read) {
			if (!m_host_access_download) {
				m_host_access_download = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
				                                                  vk::BufferUsageFlagBits::eTransferDst, 16);
			}
			m_host_access_download->CopyFrom(m_scheduler.Current(), *GetFaultBuffer(), HOST_ACCESS_OFFSET, 0, sizeof(uint32_t));
			m_host_access_read = true;
			m_scheduler.DeferHostOperation([this] {
				m_host_access_download->Invalidate(0, sizeof(uint32_t));
				uint32_t value = 0;
				std::memcpy(&value, m_host_access_download->Mapped().data(), sizeof(value));
				m_host_accesses += static_cast<uint32_t>(value - m_host_access_seen);
				m_host_access_seen = value;
				m_host_access_read = false;
			});
		}
	}
}

void BufferCache::RunGarbageCollector() {
	m_gc_tick++;
	m_host_view->Reap();
	const auto stamp = m_mirror_pacer.StampAt(SteadyNs());
	m_guest_mirror->Age(stamp);
	m_mirror_pacer.Fold(stamp);
	TickGuestMirror();
	RelieveGuestMirror();
	if (m_guest_mirror->Starved() == 0) EvictOldBlocks();
}

void BufferCache::PaceGuestMirror() {
	RelieveGuestMirror();
	if (m_guest_mirror->Starved() == 0 && m_mirror_pacer.Due(SteadyNs())) EvictOldBlocks();
}

void BufferCache::RelieveGuestMirror() {
	if (m_guest_mirror->HasSpoiled()) {
		const auto spoiled = m_guest_mirror->TakeSpoiled();
		uint64_t   bytes   = 0;
		for (const auto& [begin, end]: spoiled) bytes += end - begin;
		if (!spoiled.empty()) {
			ForgetBlocks(spoiled);
			m_mirror_given_up += bytes;
			::Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-mirror] {:.1f} MiB of requested blocks in {} ranges could not be backed by device memory (first 0x{:x}); "
			    "the operations recorded meanwhile saw them unbound, they are uploaded again on their next request "
			    "({:.1f} MiB so far)\n",
			    static_cast<double>(bytes) / static_cast<double>(MiB), spoiled.size(), spoiled.front().first,
			    static_cast<double>(m_mirror_given_up) / static_cast<double>(MiB)));
			const auto reclaim = std::max<uint64_t>(bytes, GuestMirror::ChunkBytes * 2);
			const auto cold    = GiveBackColdBlocks(reclaim, "spoiled blocks after device-memory exhaustion");
			if (cold < reclaim) {
				(void)GiveBackBlocks(reclaim - cold, m_mirror_pacer.Recent(),
				                     "clean blocks unused since the frame before",
				                     "spoiled blocks after device-memory exhaustion");
			}
		}
	}
	const auto starved = m_guest_mirror->Starved();
	if (starved == 0) return;
	const auto now = SteadyNs();
	if (now - m_last_relief_ns < ReliefPeriodNs) return;
	m_last_relief_ns = now;
	const auto cold  = GiveBackColdBlocks(starved, "a bind waiting for device memory");
	if (cold < starved) {
		(void)GiveBackBlocks(starved - cold, m_mirror_pacer.Recent(),
		                     "clean blocks unused since the frame before",
		                     "a bind waiting for device memory");
	}
}

uint64_t BufferCache::GiveBackColdBlocks(uint64_t bytes, const char* reason) {
	return GiveBackBlocks(bytes, m_mirror_pacer.Cutoff(m_mirror_pacer.StampAt(SteadyNs())), "cold clean blocks", reason);
}

uint64_t BufferCache::GiveBackBlocks(uint64_t bytes, uint32_t cutoff, const char* what, const char* reason) {
	if (cutoff == 0 || bytes == 0) return 0;
	if (m_tracks_bda_uses && !ProcessUseBuffer(true)) return 0;
	GuestMirror::Runs victims;
	const auto block    = m_guest_mirror->BlockSize();
	const auto now      = SteadyNs();
	const auto is_clean = [this, block](uint64_t address) {
		if (m_memory_tracker.IsRegionGpuModified(address, block)) {
			return false;
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		return !m_gpu_modified_ranges.Intersects(address, block);
	};
	m_guest_mirror->PickCold(bytes, cutoff, victims, [&](uint64_t address) {
		return is_clean(address) && !IsRefaultedBlock(address, block, now);
	});
	if (m_tracks_bda_uses) m_guest_mirror->FilterAgeVictims(victims);
	uint64_t given = 0;
	for (const auto& [begin, end]: victims) given += end - begin;
	if (given < bytes) {
		GuestMirror::Runs fallback;
		m_guest_mirror->PickCold(bytes - given, cutoff, fallback, [&](uint64_t address) {
			return is_clean(address) && IsRefaultedBlock(address, block, now);
		});
		if (m_tracks_bda_uses) m_guest_mirror->FilterAgeVictims(fallback);
		for (const auto& [begin, end]: fallback) {
			given += end - begin;
			victims.emplace_back(begin, end);
		}
	}
	if (given == 0) return 0;
	auto&      master    = m_scheduler.GetMasterSemaphore();
	const auto submitted = master.SubmittedTick();
	if (submitted != 0 && !master.IsFree(submitted)) master.Wait(submitted);
	ForgetBlocks(victims);
	m_guest_mirror_evictions++;
	m_mirror_given_back += given;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-mirror] gave back {:.1f} MiB of {} in {} ranges for {} ({:.1f} MiB wanted, {:.1f} MiB given back so far)\n",
	    static_cast<double>(given) / static_cast<double>(MiB), what, victims.size(), reason,
	    static_cast<double>(bytes) / static_cast<double>(MiB), static_cast<double>(m_mirror_given_back) / static_cast<double>(MiB)));
	return given;
}

void BufferCache::AdmitMirrorGrowth(uint64_t vaddr, uint64_t size) {
	if (!m_graphics.CanReportMemoryUsage()) return;
	const bool cumulative = m_admit_fresh_bytes >= GuestMirror::AdmitBytes;
	if (size < GuestMirror::AdmitBytes && !cumulative) return;
	const auto growth = m_guest_mirror->UnrequestedBytes(vaddr, size);
	if (growth < GuestMirror::AdmitBytes && !cumulative) return;
	m_admit_fresh_bytes = 0;
	const auto local    = m_graphics.GetLocalMemoryUsage();
	const auto ceiling  = local.target != 0 ? std::min(local.target, local.budget) : local.budget;
	if (ceiling == 0) return;
	const auto wanted = local.usage + growth + MirrorEviction::Margin;
	if (wanted <= ceiling) return;
	const auto  over   = wanted - ceiling;
	const char* reason = growth < GuestMirror::AdmitBytes ? "cumulative mirror growth" : "a large request";
	const auto  cold   = GiveBackColdBlocks(over, reason);
	const auto  given  = cold + (cold < over ? GiveBackBlocks(over - cold, m_mirror_pacer.Recent(),
	                                                          "clean blocks unused since the frame before", reason)
	                                         : 0);
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-mirror] a request of {:.1f} MiB at 0x{:x} would take device memory to {:.1f} MiB, over the {:.1f} MiB target "
	    "({:.1f} MiB budget): {:.1f} MiB of cold blocks and {:.1f} MiB of blocks unused since the frame before given back "
	    "first, {:.1f} MiB still over\n",
	    static_cast<double>(growth) / static_cast<double>(MiB), vaddr, static_cast<double>(wanted) / static_cast<double>(MiB),
	    static_cast<double>(ceiling) / static_cast<double>(MiB), static_cast<double>(local.budget) / static_cast<double>(MiB),
	    static_cast<double>(cold) / static_cast<double>(MiB), static_cast<double>(given - cold) / static_cast<double>(MiB),
	    static_cast<double>(over - std::min(over, given)) / static_cast<double>(MiB)));
}

void BufferCache::EvictOldBlocks() {
	KYTY_FRAME_STAGE(Evict);
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	GuestMirror::EvictionContext context {};
	(void)m_mirror_pacer.Run(
	    SteadyNs(),
	    [this, &context] {
		    const auto local = m_graphics.GetLocalMemoryUsage();
		    context = {Frame(), local.usage, local.target};
		    return MirrorEviction::Memory {local.usage, local.target, local.taken, m_guest_mirror->HostChunks()};
	    },
	    [this, &context](uint64_t over, uint32_t older_than) -> GuestMirror::Runs& {
		    m_guest_mirror->PickVictims(over, older_than, m_victims, &context);
		    return m_victims;
	    },
	    [this](GuestMirror::Runs& victims) -> uint64_t {
		    if (victims.empty()) return 0;
		    DrainHostCopies();
		    if (m_tracks_bda_uses) {
			    if (!ProcessUseBuffer(true)) return 0;
			    m_guest_mirror->FilterAgeVictims(victims);
			    if (victims.empty()) return 0;
		    }
		    KeepRefaultedBlocks(victims);
		    if (victims.empty()) return 0;
		    EvictBlocks(victims, true);
		    m_guest_mirror_evictions++;
		    return victims.size();
	    });
}

void BufferCache::ReleaseWindowBlocks(std::span<const uint64_t> windows) {
	GuestMirror::Runs runs;
	for (const auto address: windows) {
		m_guest_mirror->ForEachRequested(address, GuestMirror::WindowSize,
		    [&](uint64_t begin, uint64_t end) { runs.emplace_back(begin, end); });
	}
	EvictBlocks(runs);
	m_guest_mirror->WaitIdle();
}

void BufferCache::EvictBlocks(const GuestMirror::Runs& runs, bool age_eviction) {
	KYTY_FRAME_STAGE(Evict);
	if (runs.empty()) {
		return;
	}
	for (const auto& [begin, end]: runs) {
		if (m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
			(void)DownloadMemory<true>(begin, end - begin);
		}
	}
	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	WaitReadbackQueueCopies();
	ForgetBlocks(runs, age_eviction);
}

void BufferCache::ForgetBlocks(const GuestMirror::Runs& runs, bool age_eviction) {
	if (runs.empty()) return;
	for (const auto& [begin, end]: runs) {
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			UnmarkGpuModified(begin, end - begin);
		}
		m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
		if (m_record_released) {
			m_released_ranges.Add(begin, end - begin);
		}
		ForgetRefaultedBlocks(begin, end - begin, age_eviction);
		SetResident(begin, end, false);
		NoteBlockRegions(begin, end, false);
	}
	const auto epoch = m_registration_epoch.load(std::memory_order_relaxed) + 1;
	for (const auto& [begin, end]: runs) {
		for (auto region = begin / TRACKER_REGION_SIZE; region * TRACKER_REGION_SIZE < end; ++region) {
			m_region_registrations[region].store(epoch, std::memory_order_release);
		}
	}
	m_registration_epoch.store(epoch, std::memory_order_release);
	m_guest_mirror->Release(runs);
	for (const auto& [begin, end]: runs) {
		m_gpu_write_epochs.NoteWrite(begin, end - begin);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

bool BufferCache::ProcessUseBuffer(bool before_eviction) {
	return m_fault_manager.ProcessUseBuffer([this](std::span<const uint64_t> pages) {
		for (const auto page: pages) {
			m_guest_mirror->Use(page, MIRROR_BLOCK_SIZE);
		}
	}, before_eviction);
}

void BufferCache::NoteGpuWrites(uint64_t vaddr, uint64_t size, HeapWriteSource writer) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid GPU write range\n");
	}
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	const auto written = [&](uint64_t start, uint64_t finish) {
		m_guest_mirror->Use(start, finish - start);
		NoteWrite(start, finish - start, writer);
		uint64_t marked = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			NoteGpuLines(start, finish - start);
			m_memory_tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(start, finish - start, [&](uint64_t page, uint64_t bytes) {
				const auto first = std::max(page, start);
				const auto last  = std::min(page + bytes, finish);
				marked += last - first;
				InvalidatePendingGpuLabelsLocked(first, last - first);
				if (m_gpu_modified_ranges.Add(first, last - first)) {
					NoteGpuModifiedChange(first, last - first, true);
				}
			});
			if (marked < finish - start) {
				ForgetCurrentGpuLines(start, finish - start);
			}
		}
		g_write_block_stats.address_bytes.fetch_add(finish - start, std::memory_order_relaxed);
		g_write_block_stats.address_cpu_dirty_bytes.fetch_add(finish - start - std::min(marked, finish - start),
		                                                      std::memory_order_relaxed);
	};
	m_guest_mirror->ForEachRequested(vaddr, size, [&](uint64_t start, uint64_t finish) {
		uint64_t run = UINT64_MAX;
		for (auto block = start; block < finish; block = std::min(finish, Common::AlignDown(block, MIRROR_BLOCK_SIZE) + MIRROR_BLOCK_SIZE)) {
			if (IsResident(block)) {
				if (run == UINT64_MAX) run = block;
			} else if (run != UINT64_MAX) {
				written(run, block);
				run = UINT64_MAX;
			}
		}
		if (run != UINT64_MAX) written(run, finish);
	});
}

void BufferCache::RecordUploadBatch() {
	if (m_upload_batch_counts.empty()) {
		return;
	}
	EXIT_IF(m_scheduler.CurrentTick() != m_upload_batch_tick);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	if (m_upload_batch_counts.size() > 1 && ScatterUploadBatch(native)) {
		m_upload_batch_counts.clear();
		m_upload_batch_copies.clear();
		return;
	}
	if (m_guest_mirror->Storage(0).bytes < m_guest_mirror->Size()) {
		RecordMirrorUpload(*m_guest_mirror, native, m_staging_buffer.Handle(), m_upload_batch_copies);
		m_upload_batch_counts.clear();
		m_upload_batch_copies.clear();
		return;
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
	                       vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	CopyMirror(*m_guest_mirror, native, m_staging_buffer.Handle(), m_upload_batch_copies, MirrorCopy::Upload);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	m_upload_batch_counts.clear();
	m_upload_batch_copies.clear();
}

void BufferCache::FlushUploadBatch() {
	m_upload_batching = false;
	RecordUploadBatch();
}

bool BufferCache::FlushAndSubmitUploadBatch() {
	RecordUploadBatch();
	if (!m_scheduler.Active() || m_scheduler.Current().IsInvalid()) return false;
	m_scheduler.Flush();
	m_upload_batch_tick = m_scheduler.CurrentTick();
	return true;
}

bool BufferCache::ScatterUploadBatch(const CommandRecorder& native) {
	struct Job {
		uint64_t source;
		uint64_t destination;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(Job) == 32);
	constexpr uint64_t ScatterJobBytes = 4 * 1024;
	constexpr uint32_t MaxJobs         = 65535;
	const auto         staging         = m_staging_buffer.BufferDeviceAddress();
	uint64_t           job_count       = 0;
	if (staging == 0) {
		return false;
	}
	for (const auto& copy: m_upload_batch_copies) {
		if (((copy.srcOffset | copy.dstOffset | copy.size) & 3u) != 0) {
			return false;
		}
		if (copy.size > m_guest_mirror->Storage(copy.dstOffset).bytes) return false;
		job_count += (copy.size + ScatterJobBytes - 1) / ScatterJobBytes;
	}
	if (job_count == 0 || job_count > MaxJobs) {
		return false;
	}
	const auto bytes            = job_count * sizeof(Job);
	const auto [mapped, offset] = m_staging_buffer.Map(bytes, 16, false);
	if (mapped == nullptr) {
		return false;
	}
	uint8_t* job = mapped;
	for (const auto& copy: m_upload_batch_copies) {
		const auto destination = m_guest_mirror->Storage(copy.dstOffset).address;
		for (uint64_t done = 0; done < copy.size; done += ScatterJobBytes) {
			const Job value {staging + copy.srcOffset + done, destination + done,
			                 static_cast<uint32_t>(std::min(ScatterJobBytes, copy.size - done)), 0, 0};
			std::memcpy(job, &value, sizeof(value));
			job += sizeof(value);
		}
	}
	m_staging_buffer.Commit();
	if (!m_scatter_pipeline) {
		const auto                   device = m_graphics.device;
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, 16};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_scatter_layout),
		                     "create buffer scatter pipeline layout");
		const auto                        module = CompileSPV(BUFFER_SCATTER_SPV, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = m_scatter_layout;
		const auto result    = MemoryTelemetry::Create(device, nullptr, pipeline_info, m_scatter_pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create buffer scatter pipeline");
		SetVulkanObjectNameF(device, m_scatter_pipeline, "Kyty.BufferScatter");
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	struct Push {
		uint64_t jobs;
		uint32_t job_count;
		uint32_t pad;
	} push {staging + offset, static_cast<uint32_t>(job_count), 0};
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_scatter_pipeline);
	native.pushConstants(m_scatter_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(push.job_count, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	return true;
}

struct BufferCache::UploadBatch {
	BufferCache& cache;
	explicit UploadBatch(BufferCache& owner): cache(owner) {
		cache.m_upload_batching   = true;
		cache.m_upload_batch_tick = cache.m_scheduler.CurrentTick();
	}
	~UploadBatch() { cache.FlushUploadBatch(); }
	UploadBatch(const UploadBatch&)            = delete;
	UploadBatch& operator=(const UploadBatch&) = delete;
};

void BufferCache::SynchronizeBuffersInSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	if (spans.empty()) {
		return;
	}
	const UploadBatch batch {*this};
	auto              active = spans;
	if (spans.size() > 1) {
		m_sync_spans.assign(spans.begin(), spans.end());
		std::ranges::sort(m_sync_spans);
		size_t merged = 0;
		for (const auto& span: m_sync_spans) {
			if (merged != 0 && span.first <= m_sync_spans[merged - 1].second) {
				m_sync_spans[merged - 1].second = std::max(m_sync_spans[merged - 1].second, span.second);
			} else {
				m_sync_spans[merged++] = span;
			}
		}
		m_sync_spans.resize(merged);
		active = m_sync_spans;
	}
	m_span_ranges.clear();
	RegionBits dirty;
	uint64_t   dirty_region = UINT64_MAX;
	bool       region_dirty = false;
	for (const auto& [first, last]: active) {
		for (auto at = first; at < last;) {
			const auto index = at / TRACKER_REGION_SIZE;
			const auto base  = index * TRACKER_REGION_SIZE;
			const auto end   = std::min(last, base + TRACKER_REGION_SIZE);
			if (index != dirty_region) {
				dirty_region        = index;
				const auto word     = index / 64;
				const bool has_bufs = word < m_buffer_region_bits.size() &&
				                      ((m_buffer_region_bits[word] & (uint64_t {1} << (index % 64))) != 0);
				region_dirty = has_bufs && m_memory_tracker.CopyRegionCpuDirty(index, dirty);
			}
			const auto end_page = (end - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE;
			for (auto page = (at - base) / TRACKER_PAGE_SIZE; region_dirty && page < end_page;) {
				const auto [run, after] = dirty.FirstRangeFrom(page);
				if (run >= end_page) {
					break;
				}
				const auto begin  = std::max(base + run * TRACKER_PAGE_SIZE, at);
				const auto finish = std::min(base + std::min<uint64_t>(after, end_page) * TRACKER_PAGE_SIZE, end);
				CollectSpanRanges(begin, finish - begin, m_span_ranges);
				page = after;
			}
			at = end;
		}
	}
	if (!m_span_ranges.empty()) {
		SynchronizeRanges(m_span_ranges);
	}
}

void BufferCache::GrowRegionTables(uint64_t region) {
	if (region < m_region_buffer_count.size()) {
		return;
	}
	const auto words = region / 64 + 1;
	m_region_buffer_count.resize(words * 64, 0);
	m_synced_region_epochs.resize(words * 64, 0);
	m_buffer_region_bits.resize(words, 0);
	m_forced_region_bits.resize(words, 0);
	m_region_forces.resize(words * 64, 0);
}

void BufferCache::ForceSynchronization(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_buffer_region_bits.empty()) {
		return;
	}
	const auto first = vaddr / TRACKER_REGION_SIZE;
	const auto last  = std::min<uint64_t>((vaddr + size - 1) / TRACKER_REGION_SIZE, m_region_buffer_count.size() - 1);
	for (auto index = first; index <= last; index++) {
		m_forced_region_bits[index / 64] |= uint64_t {1} << (index % 64);
		m_region_forces[index]++;
	}
}

void BufferCache::AddToSet(RangeSet& set, SetRegions& state, uint64_t address, uint64_t size) {
	const bool covered = state.version == set.Version();
	if (!set.Add(address, size)) {
		return;
	}
	const auto end = address + size;
	for (auto index = address / TRACKER_REGION_SIZE; index <= (end - 1) / TRACKER_REGION_SIZE; index++) {
		if (index < state.regions.size()) {
			state.regions[index] = {};
		}
	}
	if (!covered) {
		return;
	}
	for (auto at = address; at < end;) {
		const auto index    = at / TRACKER_REGION_SIZE;
		const auto base     = index * TRACKER_REGION_SIZE;
		const auto stop     = std::min(end, base + TRACKER_REGION_SIZE);
		const auto found    = std::ranges::lower_bound(state.covered, index);
		const auto position = static_cast<size_t>(found - state.covered.begin());
		if (found == state.covered.end()) {
			state.covered.push_back(index);
			state.covered_pages.emplace_back();
		} else if (*found != index) {
			return;
		}
		state.covered_pages[position].SetRange((at - base) / TRACKER_PAGE_SIZE,
		                                       (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
		at = stop;
	}
	state.version = set.Version();
}

void BufferCache::SynchronizeBuffersInSet(const RangeSet& set, SetRegions& state) {
	const UploadBatch batch {*this};
	const auto sync = ++m_device_syncs;
	m_device_sync_pass = sync;
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages() || cache.m_kept_pages;
		}
	} end_pass {*this};
	auto& regions = state.regions;
	if (regions.size() < m_region_buffer_count.size()) {
		regions.resize(m_region_buffer_count.size());
	}
	if (state.version != set.Version()) {
		state.version = set.Version();
		state.covered.clear();
		state.covered_pages.clear();
		set.ForEach([&](uint64_t begin, uint64_t end) {
			for (auto at = begin; at < end;) {
				const auto index = at / TRACKER_REGION_SIZE;
				const auto base  = index * TRACKER_REGION_SIZE;
				const auto stop  = std::min(end, base + TRACKER_REGION_SIZE);
				if (state.covered.empty() || state.covered.back() != index) {
					state.covered.push_back(index);
					state.covered_pages.emplace_back();
				}
				state.covered_pages.back().SetRange((at - base) / TRACKER_PAGE_SIZE,
				                                    (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
				at = stop;
			}
		});
	}
	m_set_visits.clear();
	size_t covered = 0;
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			while (covered < state.covered.size() && state.covered[covered] < index) {
				covered++;
			}
			if (covered != state.covered.size() && state.covered[covered] == index) {
				m_set_visits.emplace_back(index, covered);
			}
		}
	}
	const auto visit = [&](const std::pair<uint64_t, size_t>& region, std::vector<std::pair<uint64_t, uint64_t>>& chunk) {
		const auto index = region.first;
		const auto epoch  = m_memory_tracker.RegionCpuDirtyEpoch(index);
		const auto forces = m_region_forces[index] + 1;
		auto&      synced = regions[index];
		const auto kept   = m_memory_tracker.RegionKeptSync(index);
		if (synced.second == forces && (epoch == 0 || synced.first == epoch) &&
		    (kept == 0 || kept < state.pass)) {
			return;
		}
		RegionBits dirty;
		if (m_memory_tracker.CopyRegionCpuDirty(index, dirty)) {
			dirty &= state.covered_pages[region.second];
			const auto base = index * TRACKER_REGION_SIZE;
			for (size_t page = 0; page < TRACKER_REGION_PAGES;) {
				const auto [first, after] = dirty.FirstRangeFrom(page);
				if (first >= TRACKER_REGION_PAGES) {
					break;
				}
				set.ForEachInRange(base + first * TRACKER_PAGE_SIZE, (after - first) * TRACKER_PAGE_SIZE,
				                   [&](uint64_t start, uint64_t end) {
					                   CollectSpanRanges(start, end - start, chunk);
				                   });
				page = after;
			}
		}
		synced = {epoch, forces};
	};
	constexpr uint32_t Grain  = 8;
	const auto         count  = static_cast<uint32_t>(m_set_visits.size());
	const auto         chunks = (count + Grain - 1) / Grain;
	if (m_set_chunks.size() < chunks) {
		m_set_chunks.resize(chunks);
	}
	GetExecHelpers().ParallelFor(count, Grain, [&](uint32_t begin, uint32_t end) {
		auto& chunk = m_set_chunks[begin / Grain];
		chunk.clear();
		for (auto visited = begin; visited < end; visited++) {
			visit(m_set_visits[visited], chunk);
		}
	});
	m_span_ranges.clear();
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		const auto& collected = m_set_chunks[chunk];
		m_span_ranges.insert(m_span_ranges.end(), collected.begin(), collected.end());
	}
	if (!m_span_ranges.empty()) {
		SynchronizeRanges(m_span_ranges);
	}
	state.pass = sync;
}

void BufferCache::SynchronizeBuffersInRanges(const RangeSet& ranges, bool all) {
	const UploadBatch batch {*this};
	const auto sync    = ++m_device_syncs;
	m_device_sync_pass = sync;
	(void)m_memory_tracker.TakeKeptPages();
	const bool previous_transient_uploads = m_windows_transient_uploads;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	m_windows_transient_uploads = LibKernel::Memory::WindowsSparseDirectTransientUploadsEnabled();
#endif
	struct EndPass {
		BufferCache& cache;
		bool transient_uploads;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages();
			cache.m_windows_transient_uploads = transient_uploads;
		}
	} end_pass {*this, previous_transient_uploads};
	m_sync_regions.clear();
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		const auto forced = m_forced_region_bits[word];
		m_forced_region_bits[word] = 0;
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			const auto epoch = m_memory_tracker.RegionCpuDirtyEpoch(index);
			const auto kept = m_memory_tracker.RegionKeptSync(index);
			if (!all && (forced & (uint64_t {1} << (index % 64))) == 0 &&
			    (epoch == 0 || m_synced_region_epochs[index] == epoch) &&
			    (kept == 0 || kept < m_device_full_pass)) {
				continue;
			}
			m_sync_regions.emplace_back(index, epoch);
		}
	}
	for (const auto& [index, epoch]: m_sync_regions) {
		ranges.ForEachInRange(index * TRACKER_REGION_SIZE, TRACKER_REGION_SIZE,
		                      [this](uint64_t start, uint64_t end) {
			                      SynchronizeBuffersInRange(start, end - start);
		                      });
		m_synced_region_epochs[index] = epoch;
	}
	m_device_full_pass = sync;
}

void BufferCache::SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t MaxGap = 32 * TRACKER_PAGE_SIZE;
	m_memory_tracker.ForEachCpuDirtySpan(vaddr, size, MaxGap, [&](uint64_t span, uint64_t bytes) {
		m_span_ranges.clear();
		CollectSpanRanges(span, bytes, m_span_ranges);
		if (m_span_ranges.size() == 1) {
			(void)SynchronizeRange(m_span_ranges[0].first, m_span_ranges[0].second, false, false);
		} else if (!m_span_ranges.empty()) {
			SynchronizeRanges(m_span_ranges);
		}
	});
}

void BufferCache::CollectSpanRanges(uint64_t span, uint64_t bytes, std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	m_guest_mirror->ForEachRequested(span, bytes, [&](uint64_t start, uint64_t finish) {
		while (start < finish) {
			const auto length = m_guest_mirror->ContiguousSize(start, finish - start);
			EXIT_IF(length == 0);
			ranges.emplace_back(start, length);
			start += length;
		}
	});
}

}
