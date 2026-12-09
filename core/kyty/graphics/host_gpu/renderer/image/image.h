#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/image/imageChangeJournal.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <compare>
#include <limits>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct TableImageRef {
	ImageId  id;
	uint64_t serial = 0;

	bool operator==(const TableImageRef&) const = default;

	template<class Images>
	[[nodiscard]] auto Get(Images& images) const {
		auto* image = images.try_get(id);
		return image != nullptr && image->serial == serial ? image : nullptr;
	}
};

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool render_target = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout      = vk::ImageLayout::eUndefined;
	vk::ImageLayout  attachment_host_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
};

class Image final {
public:
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info);
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info,
	      ImageAllocation allocation);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	struct AppliedColorClear {
		uint32_t            level       = 0;
		uint32_t            first_layer = 0;
		uint32_t            layer_count = 0;
		vk::Format          format      = vk::Format::eUndefined;
		vk::ClearColorValue color {};
	};

	[[nodiscard]] vk::ImageView FindView(
	    const ImageViewInfo& view_info,
	    std::source_location caller = std::source_location::current());
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range,
	                                   bool                                 from_color_clear = false);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, CommandRecorder command_buffer,
	             bool from_color_clear = false);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	void PrepareTransfer(CommandRecorder command, Image& source, ImageSubresourceRange source_range,
	                     ImageSubresourceRange destination_range, vk::PipelineStageFlagBits2 stage);
	void CopyImage(Image& source);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);

	[[nodiscard]] static uint64_t CpuDirtyEpoch() noexcept {
		return s_cpu_dirty_epoch.load(std::memory_order_relaxed);
	}

	void MarkCpuDirty() {
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_relaxed);
		if (m_gpu_modified) m_gpu_overwritten_by_cpu = true;
		m_cpu_dirty       = true;
		m_maybe_cpu_dirty = false;
		DropPartialDirty();
		HeapChanged();
	}

	[[nodiscard]] bool CanTakePartialDirty() const noexcept {
		return !m_maybe_cpu_dirty && (!m_cpu_dirty || m_partial_dirty);
	}
	void InvalidateCpuWritePartial(uint64_t begin, uint64_t end) {
		if (!CanTakePartialDirty() || begin >= end) {
			EXIT("image cannot take a partial CPU write\n");
		}
		if (!m_cpu_dirty) {
			m_cpu_dirty     = true;
			m_partial_dirty = true;
			m_dirty_ranges.clear();
		}
		AddRange(m_dirty_ranges, begin, end);
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_relaxed);
		HeapChanged();
	}
	[[nodiscard]] bool IsPartiallyCpuDirty() const noexcept { return m_cpu_dirty && m_partial_dirty; }
	[[nodiscard]] const std::vector<std::pair<uint64_t, uint64_t>>& CpuDirtyRanges() const noexcept {
		return m_dirty_ranges;
	}
	void DropPartialDirty() noexcept {
		m_partial_dirty = false;
		m_dirty_ranges.clear();
	}
	static void AddRange(std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t begin,
	                     uint64_t end) {
		auto at = ranges.begin();
		while (at != ranges.end() && at->second < begin) {
			++at;
		}
		auto last = at;
		while (last != ranges.end() && last->first <= end) {
			begin = std::min(begin, last->first);
			end   = std::max(end, last->second);
			++last;
		}
		at = ranges.erase(at, last);
		ranges.insert(at, {begin, end});
	}

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		if (!IsCpuDirty()) {
			m_maybe_cpu_hash  = HashGuestEdges();
			m_maybe_cpu_dirty = true;
			s_cpu_dirty_epoch.fetch_add(1, std::memory_order_relaxed);
			HeapChanged();
		}
	}
	void ResolveMaybeCpuHash(uint64_t hash) {
		m_maybe_cpu_dirty = false;
		m_cpu_dirty       = hash != m_maybe_cpu_hash;
		StateChanged();
	}

	void RefreshComplete() {
		m_cpu_dirty       = false;
		m_maybe_cpu_dirty = false;
		DropPartialDirty();
		StateChanged();
	}

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	[[nodiscard]] bool HasGpuContent() const noexcept { return m_gpu_modified && !m_dcc_clear_only; }
	void               MarkGpuModified() noexcept {
		m_gpu_overwritten_by_cpu = false;
		m_dcc_clear_only         = false;
		if (!m_gpu_modified) {
			m_gpu_modified = true;
			StateChanged();
		}
	}
	void ClearGpuModified() noexcept {
		m_gpu_overwritten_by_cpu = false;
		m_dcc_clear_only         = false;
		if (m_gpu_modified) {
			m_gpu_modified = false;
			gpu_cleared_epoch.fetch_add(1u, std::memory_order_release);
			StateChanged();
		}
	}
	void MarkDccClearOnly() noexcept {
		if (m_gpu_modified) m_dcc_clear_only = true;
	}
	bool ConsumeGpuOverwrittenByCpu() noexcept {
		const bool overwritten   = m_gpu_overwritten_by_cpu;
		m_gpu_overwritten_by_cpu = false;
		return overwritten;
	}

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept {
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_relaxed);
		m_buffer_modified = true;
		HeapChanged();
	}
	void ClearBufferModified() noexcept {
		if (m_buffer_modified) {
			m_buffer_modified = false;
			StateChanged();
		}
	}

	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const noexcept {
		return info.data.address < address + size && address < info.data.End();
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	[[nodiscard]] vk::ImageLayout PreferredLayout(vk::ImageLayout optimal) const noexcept {
		return m_graphics.unified_image_layouts_enabled ? vk::ImageLayout::eGeneral : optimal;
	}
	[[nodiscard]] vk::ImageLayout TransferSrcLayout() const noexcept {
		return PreferredLayout(vk::ImageLayout::eTransferSrcOptimal);
	}
	[[nodiscard]] vk::ImageLayout TransferDstLayout() const noexcept {
		return PreferredLayout(vk::ImageLayout::eTransferDstOptimal);
	}
	[[nodiscard]] vk::ImageLayout ReadLayout() const noexcept {
		return info.IsDepth() ? PreferredLayout(vk::ImageLayout::eDepthStencilReadOnlyOptimal) : vk::ImageLayout::eGeneral;
	}
	static constexpr vk::AccessFlags2 ReaderAccess =
	    vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eShaderRead |
	    vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageRead;
	[[nodiscard]] bool ReadReady(const VulkanImageState& state, vk::ImageLayout layout,
	                             vk::AccessFlags2 access) const noexcept {
		if (state.layout != layout) {
			return false;
		}
		if (m_graphics.unified_image_layouts_enabled && layout == vk::ImageLayout::eGeneral &&
		    access && !(access & ~ReaderAccess)) {
			return static_cast<bool>(state.access_mask) && !(state.access_mask & ~ReaderAccess);
		}
		return state.access_mask == access;
	}
	[[nodiscard]] bool Settled(vk::ImageLayout layout, vk::AccessFlags2 access) const noexcept {
		return backing.subresource_states.empty() && ReadReady(backing.state, layout, access);
	}
	struct HeapChange {
		GuestRange data;
		uint64_t   serial      = 0;
		bool       layout_only = false;
	};

	[[nodiscard]] uint64_t ContentVersion() const noexcept {
		return content_version.load(std::memory_order_seq_cst);
	}
	[[nodiscard]] static uint64_t DccWatchedChangeEpoch() noexcept {
		return dcc_watched_change_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] static uint64_t GpuClearedEpoch() noexcept {
		return gpu_cleared_epoch.load(std::memory_order_acquire);
	}
	void NotifyDccClearWatched() const noexcept {
		if (dcc_clear_watched.load(std::memory_order_seq_cst) &&
		    dcc_clear_watched.exchange(false, std::memory_order_seq_cst)) {
			dcc_watched_change_epoch.fetch_add(1u, std::memory_order_release);
		}
	}
	void ContentChanged() const noexcept {
		content_version.fetch_add(1u, std::memory_order_seq_cst);
		NotifyDccClearWatched();
	}
	void LayoutChanged(bool notify_heap, bool layout_only = false) const {
		state_epoch.fetch_add(1u, std::memory_order_relaxed);
		if (version != nullptr) {
			change_journal.Push(version_index);
			version->fetch_add(1u, std::memory_order_release);
		}
		if (notify_heap && heap_refs.load(std::memory_order_relaxed) != 0u) {
			std::scoped_lock lock {heap_mutex};
			heap_changes.push_back({info.data, serial, layout_only});
			heap_changes_pending.store(true, std::memory_order_release);
		}
		NotifyDepthCopies();
	}
	void StateChanged() const noexcept {
		ContentChanged();
		state_epoch.fetch_add(1u, std::memory_order_relaxed);
		if (version != nullptr) {
			change_journal.Push(version_index);
			version->fetch_add(1u, std::memory_order_release);
		}
		NotifyDepthCopies();
	}
	struct DepthCopyWatcher {
		std::atomic<uint32_t>* version = nullptr;
		uint32_t               index   = 0;
	};
	void AddDepthCopyWatcher(std::atomic<uint32_t>* copy_version, uint32_t copy_index) {
		if (copy_version == nullptr) {
			return;
		}
		std::scoped_lock lock {depth_copy_mutex};
		for (const auto& existing: depth_copy_watchers) {
			if (existing.index == copy_index && existing.version == copy_version) {
				return;
			}
		}
		depth_copy_watchers.push_back({copy_version, copy_index});
		depth_copy_count.fetch_add(1u, std::memory_order_release);
	}
	void ClearDepthCopyWatchers() {
		if (depth_copy_count.load(std::memory_order_acquire) == 0u) {
			return;
		}
		std::scoped_lock lock {depth_copy_mutex};
		depth_copy_watchers.clear();
		depth_copy_count.store(0u, std::memory_order_release);
	}
	void NotifyDepthCopies() const noexcept {
		if (depth_copy_count.load(std::memory_order_acquire) == 0u) {
			return;
		}
		std::scoped_lock lock {depth_copy_mutex};
		for (const auto& watcher: depth_copy_watchers) {
			if (watcher.version != nullptr) {
				change_journal.Push(watcher.index);
				watcher.version->fetch_add(1u, std::memory_order_release);
			}
		}
	}
	static inline std::atomic<uint64_t> state_epoch {0};
	static inline std::atomic<uint64_t> dcc_watched_change_epoch {0};
	static inline std::atomic<uint64_t> gpu_cleared_epoch {0};
	static inline std::atomic<bool>     heap_changes_pending {false};
	static inline ImageChangeJournal    change_journal;
	[[nodiscard]] static uint64_t       StateEpoch() noexcept { return state_epoch.load(std::memory_order_relaxed); }
	void HeapChanged() const {
		ContentChanged();
		LayoutChanged(true);
	}

	static inline std::mutex              heap_mutex;
	static inline std::mutex              depth_copy_mutex;
	static inline std::vector<HeapChange> heap_changes;
	static inline std::atomic<uint64_t>   serials {0};
	static inline std::atomic<uint64_t>   gpu_write_sequences {0};

	const uint64_t   serial = serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	uint64_t         validity = 0;
	ImageInfo        info;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	GuestRange       gpu_modified_pages_range {};
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	std::vector<std::pair<uint64_t, uint64_t>> untracked_holes;
	bool             partial_candidate = false;
	ImageId          depth_id {};
	uint64_t                       write_count            = 0;
	uint64_t                       uploads                = 0;
	uint64_t                       gpu_write_sequence     = 0;
	uint64_t                       applied_clears_version = 0;
	std::optional<uint64_t>        color_metadata_base;
	std::vector<AppliedColorClear> applied_clears;
	bool             is_depth_copy      = false;
	ImageId          depth_copy_source {};
	uint64_t         depth_copy_writes  = UINT64_MAX;
	std::atomic<uint32_t>         depth_copy_count {0};
	std::vector<DepthCopyWatcher> depth_copy_watchers;
	bool             is_stencil_copy     = false;
	bool             retile_stencil_copy = false;
	uint64_t         stencil_copy_writes = 0;
	std::vector<ImageId> stencil_ids;
	ImageSubresourceRange stencil_subresources;
	uint32_t         registrations      = 0;
	uint64_t         tick_accessed_last = 0;
	size_t           lru_id             = 0;
	[[nodiscard]] bool HasPendingHtileClear() const noexcept {
		return pending_htile_clear.load(std::memory_order_acquire);
	}
	std::atomic<bool>     pending_htile_clear {false};
	std::atomic<uint32_t> heap_refs {0};
	uint64_t         lru_tick           = 0;
	uint32_t         table_pins         = 0;
	uint64_t         readback_begin     = 0;
	uint64_t         readback_end       = 0;
#if defined(ANYPS5_KYTY)
	std::array<uint64_t, 4> target_frames {};
#endif
	std::atomic<uint32_t>*        version         = nullptr;
	uint32_t                      version_index   = 0;
	mutable std::atomic<uint64_t> content_version {0};
	mutable std::atomic<bool>     dcc_clear_watched {false};

private:
	friend struct ImageTestAccess;

	[[nodiscard]] static vk::ImageAspectFlags FullAspectMask(vk::Format format) noexcept;
	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash  = 0;
	bool              m_cpu_dirty       = false;
	bool              m_maybe_cpu_dirty = false;
	bool              m_partial_dirty   = false;
	std::vector<std::pair<uint64_t, uint64_t>> m_dirty_ranges;
	bool              m_gpu_modified           = false;
	bool              m_gpu_overwritten_by_cpu = false;
	bool              m_dcc_clear_only         = false;
	bool              m_buffer_modified        = false;

	inline static std::atomic<uint64_t> s_next_serial {0};
	inline static std::atomic<uint64_t> s_cpu_dirty_epoch {1};
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);

}

}

#endif
