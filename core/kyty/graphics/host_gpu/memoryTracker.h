#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
#include "graphics/host_gpu/commandBlocks.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/trackerTrace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <cstdlib>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool MayBeGpuModified(uint64_t vaddr, uint64_t size) const {
		TrackerTrace::Call trace(TrackerTrace::Op::MayBeGpuModified, vaddr, size);
		const bool result = [&] {
			if (size == 0 || size > TRACKER_ADDRESS_SIZE || vaddr > TRACKER_ADDRESS_SIZE - size) return true;
			const auto last = (vaddr + size - 1) / TRACKER_REGION_SIZE;
			for (auto index = vaddr / TRACKER_REGION_SIZE; index <= last && index < REGION_COUNT; index++) {
				const auto* manager = m_regions[index].load(std::memory_order_acquire);
				if (manager != nullptr && manager->HasGpuDirty()) return true;
			}
			return false;
		}();
		trace.Result(result);
		return result;
	}
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	void               HandOverGpuToCpu(uint64_t gpu_vaddr, uint64_t gpu_size, uint64_t cpu_vaddr, uint64_t cpu_size);
	template <typename Flush>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		TrackerTrace::Call trace(TrackerTrace::Op::InvalidateRegion, vaddr, size);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				Common::ScopedLock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
					return true;
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
				return false;
			}();
			if (should_flush) {
				trace.Add(TrackerTrace::Ev::Flush, manager->CpuAddress() + offset, bytes);
				const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Flush);
				on_flush();
			}
		});
	}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		TrackerTrace::Call trace(TrackerTrace::Op::ForEachDownloadRange, vaddr, size, clear);
		const auto traced = [&](uint64_t address, uint64_t bytes) noexcept {
			trace.Add(TrackerTrace::Ev::Range, address, bytes);
			const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
			func(address, bytes);
		};
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			manager->ForEachModifiedRange<DirtySource::Gpu, false>(offset, bytes, traced);
			if constexpr (clear) {
				manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
			}
		});
	}

	[[nodiscard]] uint32_t RegionKeptSync(uint64_t index) const {
		TrackerTrace::Call trace(TrackerTrace::Op::RegionKeptSync, index);
		if (index >= REGION_COUNT) {
			EXIT("invalid memory tracker region\n");
		}
		const auto* manager = m_regions[index].load(std::memory_order_acquire);
		const auto result = manager != nullptr ? manager->KeptSync() : 0;
		trace.Result(result);
		return result;
	}

	void NoteGuestWriteFault(uint64_t vaddr) {
		TrackerTrace::Call trace(TrackerTrace::Op::NoteGuestWriteFault, vaddr);
		const auto index = vaddr / TRACKER_REGION_SIZE;
		if (index >= REGION_COUNT) {
			return;
		}
		if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) {
			Common::ScopedLock lock(manager->lock);
			manager->NoteGuestWriteFault(vaddr % TRACKER_REGION_SIZE);
		}
	}

	[[nodiscard]] RegionManager::WriteBlockProbe OpenWriteBlock(uint64_t vaddr, uint64_t block_size, bool open_block) {
		TrackerTrace::Call trace(TrackerTrace::Op::OpenWriteBlock, vaddr, block_size, open_block);
		const auto index = vaddr / TRACKER_REGION_SIZE;
		if (index >= REGION_COUNT) {
			trace.Result(0, false, false);
			return {};
		}
		auto* manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			trace.Result(0, false, false);
			return {};
		}
		Common::ScopedLock lock(manager->lock);
		const auto probe = manager->OpenWriteBlock(vaddr % TRACKER_REGION_SIZE, block_size, open_block);
		trace.Result(probe.opened, probe.gpu, probe.tracked);
		return probe;
	}

	[[nodiscard]] RegionManager::WriteFaultProbe FaultWrite(uint64_t vaddr, uint64_t block_size, bool open_block,
	                                                        uint64_t mark_size) {
		TrackerTrace::Call trace(TrackerTrace::Op::FaultWrite, vaddr, block_size, open_block, mark_size);
		const auto index = vaddr / TRACKER_REGION_SIZE;
		if (index >= REGION_COUNT) {
			trace.Result(0, false, false, false);
			return {};
		}
		auto* manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			trace.Result(0, false, false, true);
			return {.done = true};
		}
		Common::ScopedLock lock(manager->lock);
		const auto probe = manager->FaultWrite(vaddr % TRACKER_REGION_SIZE, block_size, open_block, mark_size);
		trace.Result(probe.opened, probe.gpu, probe.tracked, probe.done);
		return probe;
	}

	[[nodiscard]] bool WriteFaultFindsOpen(uint64_t vaddr, uint64_t block_size, bool open_block, uint64_t mark_size,
	                                       bool* gpu) {
		TrackerTrace::Call trace(TrackerTrace::Op::WriteFaultFindsOpen, vaddr, block_size, open_block, mark_size);
		*gpu             = false;
		const auto index = vaddr / TRACKER_REGION_SIZE;
		if (index >= REGION_COUNT) {
			trace.Result(false, *gpu);
			return false;
		}
		auto* manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			trace.Result(true, *gpu);
			return true;
		}
		if (!manager->WriteFaultFindsOpen(vaddr % TRACKER_REGION_SIZE, block_size, open_block, mark_size, gpu)) {
			trace.Result(false, *gpu);
			return false;
		}
		manager->NoteCpuWriteOnOpenPage(vaddr % TRACKER_REGION_SIZE, block_size, open_block, mark_size);
		trace.Result(true, *gpu);
		return true;
	}

	[[nodiscard]] bool EverGpuWritten(uint64_t vaddr, uint64_t size) const {
		TrackerTrace::Call trace(TrackerTrace::Op::EverGpuWritten, vaddr, size);
		const bool result = [&] {
			if (size == 0 || !GuestRange {vaddr, size}.Valid()) return false;
			for (auto index = vaddr / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < vaddr + size; ++index) {
				const auto* manager = m_regions[index].load(std::memory_order_acquire);
				if (manager == nullptr) continue;
				const auto begin = std::max(vaddr, index * TRACKER_REGION_SIZE);
				const auto end   = std::min(vaddr + size, (index + 1) * TRACKER_REGION_SIZE);
				if (manager->EverGpuWritten(begin - index * TRACKER_REGION_SIZE, end - begin)) return true;
			}
			return false;
		}();
		trace.Result(result);
		return result;
	}

	[[nodiscard]] uint64_t CleanGpuPrefix(uint64_t vaddr, uint64_t size) const {
		if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
			return 0;
		}
		uint64_t clean = 0;
		for (auto index = vaddr / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < vaddr + size; ++index) {
			const auto  begin   = std::max(vaddr, index * TRACKER_REGION_SIZE);
			const auto  end     = std::min(vaddr + size, (index + 1) * TRACKER_REGION_SIZE);
			const auto  bytes   = end - begin;
			const auto* manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr) {
				clean += bytes;
				continue;
			}
			const auto prefix = manager->CleanGpuPrefixUnlocked(begin - index * TRACKER_REGION_SIZE, bytes);
			clean += prefix;
			if (prefix < bytes) {
				break;
			}
		}
		return clean;
	}

	[[nodiscard]] bool TouchesCommandMemory(uint64_t vaddr, uint64_t size) const noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::TouchesCommandMemory, vaddr, size);
		const bool result = [&] {
			if (size == 0) return false;
			for (auto block = vaddr & ~(CommandBlocks::BlockSize - 1); block < vaddr + size; block += CommandBlocks::BlockSize) {
				if (m_command_blocks.Contains(block) || m_segment_blocks.Contains(block)) return true;
			}
			return false;
		}();
		trace.Result(result);
		return result;
	}

	void MarkCommandBlocks(uint64_t vaddr, uint64_t size) {
		TrackerTrace::Call trace(TrackerTrace::Op::MarkCommandBlocks, vaddr, size);
		m_command_blocks.Mark(vaddr, size);
	}
	void MarkSegmentBlocks(uint64_t vaddr, uint64_t size) {
		TrackerTrace::Call trace(TrackerTrace::Op::MarkSegmentBlocks, vaddr, size);
		m_segment_blocks.Mark(vaddr, size);
	}
	void ForgetCommandBlocks(uint64_t vaddr, uint64_t size) {
		TrackerTrace::Call trace(TrackerTrace::Op::ForgetCommandBlocks, vaddr, size);
		m_command_blocks.Forget(vaddr, size);
		m_segment_blocks.Forget(vaddr, size);
	}
	[[nodiscard]] bool IsCommandBlock(uint64_t vaddr) const noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::IsCommandBlock, vaddr);
		const bool result = m_command_blocks.Contains(vaddr);
		trace.Result(result);
		return result;
	}
	[[nodiscard]] bool IsSegmentBlock(uint64_t vaddr) const noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::IsSegmentBlock, vaddr);
		const bool result = m_segment_blocks.Contains(vaddr);
		trace.Result(result);
		return result;
	}

	[[nodiscard]] bool TakeKeptPages() {
		TrackerTrace::Call trace(TrackerTrace::Op::TakeKeptPages);
		const bool result = m_kept_pages.exchange(false, std::memory_order_relaxed);
		trace.Result(result);
		return result;
	}

	[[nodiscard]] uint64_t RegionCpuDirtyEpoch(uint64_t index) const {
		TrackerTrace::Call trace(TrackerTrace::Op::RegionCpuDirtyEpoch, index);
		if (index >= REGION_COUNT) {
			EXIT("invalid memory tracker region\n");
		}
		const auto* manager = m_regions[index].load(std::memory_order_acquire);
		const auto result = manager != nullptr ? manager->RegionCpuDirtyEpoch() : 0;
		trace.Result(result);
		return result;
	}

	[[nodiscard]] uint64_t CpuModificationEpoch(uint64_t vaddr, uint64_t size) const {
		TrackerTrace::Call trace(TrackerTrace::Op::CpuModificationEpoch, vaddr, size);
		if (size == 0 || !GuestRange {vaddr, size}.Valid() ||
		    vaddr / TRACKER_REGION_SIZE != (vaddr + size - 1) / TRACKER_REGION_SIZE)
		{
			trace.Result(0);
			return 0;
		}
		const auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		const auto result = manager == nullptr ? 0 : manager->CpuModificationEpoch();
		trace.Result(result);
		return result;
	}
	[[nodiscard]] uint64_t RangeCpuModificationEpoch(uint64_t vaddr, uint64_t size) const {
		if (size == 0 || !GuestRange {vaddr, size}.Valid() ||
		    vaddr / TRACKER_REGION_SIZE != (vaddr + size - 1) / TRACKER_REGION_SIZE)
		{
			return 0;
		}
		const auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		return manager == nullptr ? 0 : manager->RangeCpuModificationEpoch(vaddr % TRACKER_REGION_SIZE, size);
	}
	[[nodiscard]] bool DeferredProtectionPending(uint64_t vaddr) const {
		TrackerTrace::Call trace(TrackerTrace::Op::DeferredProtectionPending, vaddr);
		if (!GuestRange {vaddr, 1}.Valid()) {
			trace.Result(false);
			return false;
		}
		const auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		const bool result = manager != nullptr && manager->DeferredProtectionPending();
		trace.Result(result);
		return result;
	}
	void NoteHostWrite(uint64_t vaddr, uint64_t size) {
		TrackerTrace::Call trace(TrackerTrace::Op::NoteHostWrite, vaddr, size);
		if (size == 0 || !GuestRange {vaddr, size}.Valid()) return;
		for (auto index = vaddr / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < vaddr + size; ++index)
			if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) manager->NoteHostWrite();
	}

	[[nodiscard]] uint64_t RegionGpuCleanEpoch(uint64_t index) const {
		TrackerTrace::Call trace(TrackerTrace::Op::RegionGpuCleanEpoch, index);
		if (index >= REGION_COUNT) {
			EXIT("invalid memory tracker region\n");
		}
		const auto* manager = m_regions[index].load(std::memory_order_acquire);
		const auto result = manager != nullptr ? manager->RegionGpuCleanEpoch() : 0;
		trace.Result(result);
		return result;
	}

	template <typename Func>
	void ForEachCpuDirtySpan(uint64_t vaddr, uint64_t size, uint64_t max_gap, Func&& func) {
		TrackerTrace::Call trace(TrackerTrace::Op::ForEachCpuDirtySpan, vaddr, size, max_gap);
		ValidateRange(vaddr, size);
		const auto                                  end = vaddr + size;
		std::vector<std::pair<uint64_t, uint64_t>> spans;
		const auto add = [&](uint64_t begin, uint64_t finish) {
			begin  = std::max(begin, vaddr);
			finish = std::min(finish, end);
			if (begin >= finish) {
				return;
			}
			if (!spans.empty() && begin <= spans.back().second + max_gap) {
				spans.back().second = finish;
			} else {
				spans.emplace_back(begin, finish);
			}
		};
		for (uint64_t index = vaddr / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < end;
		     index++) {
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			const auto start   = std::max(index * TRACKER_REGION_SIZE, vaddr);
			const auto finish  = std::min((index + 1) * TRACKER_REGION_SIZE, end);
			if (manager == nullptr) {
				add(start, finish);
				continue;
			}
			if (!manager->HasCpuDirty()) {
				continue;
			}
			Common::ScopedLock lock(manager->lock);
			manager->ForEachModifiedRange<DirtySource::Cpu, false>(
			    start - index * TRACKER_REGION_SIZE, finish - start,
			    [&](uint64_t address, uint64_t bytes) { add(address, address + bytes); });
		}
		for (const auto& [begin, finish]: spans) {
			trace.Add(TrackerTrace::Ev::Range, begin, finish - begin);
			const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
			func(begin, finish - begin);
		}
	}

	bool CopyRegionCpuDirty(uint64_t index, RegionBits& pages) {
		TrackerTrace::Call trace(TrackerTrace::Op::CopyRegionCpuDirty, index);
		const bool result = CopyRegionCpuDirtyUntraced(index, pages);
		trace.Result(result);
		if (trace.Active() && result) {
			std::array<uint64_t, TRACKER_REGION_PAGES / 64> words{};
			for (size_t page = 0; page < TRACKER_REGION_PAGES; page++) {
				words[page / 64] |= static_cast<uint64_t>(pages.Get(page)) << (page % 64);
			}
			TrackerTrace::Event(TrackerTrace::Ev::Bits, words.data(), words.size());
		}
		return result;
	}

	bool CopyRegionCpuDirtyUntraced(uint64_t index, RegionBits& pages) {
		if (index >= REGION_COUNT) {
			EXIT("invalid memory tracker region\n");
		}
		auto* manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			pages.Fill();
			return true;
		}
		if (!manager->HasCpuDirty()) {
			return false;
		}
		Common::ScopedLock lock(manager->lock);
		return manager->CopyCpuDirty(pages);
	}

	template <typename Func>
	void ConsumeCpuWrites(CpuWriteConsumer consumer, uint64_t vaddr, uint64_t size, Func&& func) {
		TrackerTrace::Call trace(TrackerTrace::Op::ConsumeCpuWrites, static_cast<uint32_t>(consumer), vaddr, size);
		std::vector<std::pair<uint64_t, uint64_t>> runs;
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			manager->ConsumeCpuWritten(consumer, offset, bytes,
			                           [&](uint64_t address, uint64_t length) {
				                           if (!runs.empty() &&
				                               runs.back().first + runs.back().second == address) {
					                           runs.back().second += length;
				                           } else {
					                           runs.emplace_back(address, length);
				                           }
			                           });
		});
		const auto end = vaddr + size;
		for (const auto& [address, length]: runs) {
			const auto begin  = std::max(address, vaddr);
			const auto finish = std::min(address + length, end);
			if (begin < finish) {
				trace.Add(TrackerTrace::Ev::Range, begin, finish - begin);
				const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
				func(begin, finish - begin);
			}
		}
	}

	void MarkRegionAsCpuModifiedUnlessGpuDirty(uint64_t vaddr, uint64_t size) noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::MarkRegionAsCpuModifiedUnlessGpuDirty, vaddr, size);
		Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			manager->MarkCpuDirtyUnlessGpuDirty(offset, bytes);
		});
	}

	template <typename Func>
	void MarkRegionAsCpuModifiedUnlessGpuDirty(uint64_t vaddr, uint64_t size, Func&& gpu_dirty) {
		std::vector<std::pair<uint64_t, uint64_t>> runs;
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			manager->MarkCpuDirtyUnlessGpuDirty(offset, bytes, [&](uint64_t address, uint64_t length) {
				if (!runs.empty() && runs.back().first + runs.back().second == address) {
					runs.back().second += length;
				} else {
					runs.emplace_back(address, length);
				}
			});
		});
		const auto end = vaddr + size;
		for (const auto& [address, length]: runs) {
			const auto begin  = std::max(address, vaddr);
			const auto finish = std::min(address + length, end);
			if (begin < finish) {
				gpu_dirty(begin, finish - begin);
			}
		}
	}

	template <typename Func>
	void MarkRegionAsGpuModifiedUnlessCpuDirty(uint64_t vaddr, uint64_t size, Func&& func) {
		TrackerTrace::Call trace(TrackerTrace::Op::MarkRegionAsGpuModifiedUnlessCpuDirty, vaddr, size);
		std::vector<std::pair<uint64_t, uint64_t>> runs;
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			manager->MarkGpuDirtyUnlessCpuDirty(
			    offset, bytes,
			    [&](uint64_t address, uint64_t length) { runs.emplace_back(address, length); });
		});
		for (const auto& [address, length]: runs) {
			trace.Add(TrackerTrace::Ev::Range, address, length);
			const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
			func(address, length);
		}
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func, uint32_t device_sync = 0) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		const bool defer = !is_written && DeferProtections();
		TrackerTrace::Call trace(TrackerTrace::Op::ForEachUploadRange, vaddr, size, is_written, device_sync, defer);
		const auto traced_range = [&](uint64_t address, uint64_t bytes) noexcept {
			trace.Add(TrackerTrace::Ev::Range, address, bytes);
			const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
			range_func(address, bytes);
		};
		const auto traced_upload = [&]() noexcept { TracedUpload(trace, upload_func); };
		if (is_written) {
			s_written_uploads.fetch_add(1, std::memory_order_relaxed);
			UploadWritten(vaddr, size, traced_range, traced_upload);
			return;
		}
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!manager->IsModifiedUnlocked<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			if (device_sync != 0) {
				const std::pair<uint64_t, uint64_t> range {offset, bytes};
				Common::ScopedLock                    lock(manager->lock);
				DeferScope deferred(defer, manager);
				if (manager->ConsumeCpuDirtyRangesKeepingBusy(
				        std::span(&range, 1), device_sync,
			        [&](size_t, uint64_t address, uint64_t run) noexcept { traced_range(address, run); },
				        deferred.Sink())) {
					m_kept_pages.store(true, std::memory_order_relaxed);
				}
				return;
			}
			Common::ScopedLock lock(manager->lock);
			DeferScope         deferred(defer, manager);
			manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, traced_range, deferred.Sink());
		});
		traced_upload();
		ApplyDeferredProtections();
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges,
	                         RangeFunc&& range_func, UploadFunc&& upload_func,
	                         uint32_t device_sync = 0) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, size_t, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		const bool defer = DeferProtections();
		TrackerTrace::Call trace(TrackerTrace::Op::ForEachUploadRanges, ranges.size(), device_sync, defer);
		if (trace.Active()) {
			for (const auto& [address, bytes]: ranges) trace.Add(TrackerTrace::Ev::ArgRange, address, bytes);
		}
		struct Piece {
			uint64_t region;
			uint64_t offset;
			uint64_t size;
			size_t   range;
		};
		static thread_local std::vector<Piece>                         spare_pieces;
		static thread_local std::vector<std::pair<uint64_t, uint64_t>> spare_offsets;
		auto pieces  = std::exchange(spare_pieces, {});
		auto offsets = std::exchange(spare_offsets, {});
		pieces.clear();
		for (size_t index = 0; index < ranges.size(); index++) {
			const auto [address, size] = ranges[index];
			ValidateRange(address, size);
			for (auto at = address; at < address + size;) {
				const auto region = at / TRACKER_REGION_SIZE;
				const auto end    = std::min(address + size, (region + 1) * TRACKER_REGION_SIZE);
				pieces.push_back({region, at - region * TRACKER_REGION_SIZE, end - at, index});
				at = end;
			}
		}
		for (size_t first = 0; first < pieces.size();) {
			auto last = first + 1;
			while (last < pieces.size() && pieces[last].region == pieces[first].region) {
				last++;
			}
			auto* manager = GetOrCreateRegion(pieces[first].region);
			if (manager->HasCpuDirty()) {
				offsets.clear();
				for (auto piece = first; piece < last; piece++) {
					offsets.emplace_back(pieces[piece].offset, pieces[piece].size);
				}
				Common::ScopedLock lock(manager->lock);
				DeferScope       deferred(defer, manager);
				const auto piece_func = [&](size_t piece, uint64_t address, uint64_t bytes) noexcept {
					trace.Add(TrackerTrace::Ev::IndexedRange, pieces[first + piece].range, address, bytes);
					const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Range);
					range_func(pieces[first + piece].range, address, bytes);
				};
				const std::span<const std::pair<uint64_t, uint64_t>> region_ranges(offsets);
				if (device_sync == 0) {
					manager->ConsumeCpuDirtyRanges(region_ranges, piece_func, deferred.Sink());
				} else if (manager->ConsumeCpuDirtyRangesKeepingBusy(region_ranges, device_sync, piece_func,
				                                                    deferred.Sink())) {
					m_kept_pages.store(true, std::memory_order_relaxed);
				}
			}
			first = last;
		}
		pieces.clear();
		offsets.clear();
		spare_pieces  = std::move(pieces);
		spare_offsets = std::move(offsets);
		TracedUpload(trace, upload_func);
		ApplyDeferredProtections();
	}

	struct WrittenUploadStats {
		uint64_t uploads = 0;
		uint64_t again   = 0;
		uint64_t locked  = 0;
	};
	[[nodiscard]] static WrittenUploadStats TakeWrittenUploadStats() noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::TakeWrittenUploadStats);
		const WrittenUploadStats result {.uploads = s_written_uploads.exchange(0, std::memory_order_relaxed),
		                                 .again   = s_written_again.exchange(0, std::memory_order_relaxed),
		                                 .locked  = s_written_locked.exchange(0, std::memory_order_relaxed)};
		trace.Result(result.uploads, result.again, result.locked);
		return result;
	}

	struct DeferredProtect {
		RegionManager* manager = nullptr;
		uint64_t       address = 0, size = 0;
	};
	struct UploadScope {
		bool previous;
		UploadScope() noexcept: previous(std::exchange(s_upload_takes_protections, true)) {}
		~UploadScope() { s_upload_takes_protections = previous; }
		UploadScope(const UploadScope&)            = delete;
		UploadScope& operator=(const UploadScope&) = delete;
	};
	[[nodiscard]] static std::vector<DeferredProtect>& DeferredProtects() noexcept { return s_deferred; }
	static void CoalesceDeferredProtects() {
		if (s_deferred.size() <= 1) return;
		std::sort(s_deferred.begin(), s_deferred.end(), [](const DeferredProtect& a, const DeferredProtect& b) {
			return a.manager != b.manager ? a.manager < b.manager : a.address < b.address;
		});
		size_t write = 0;
		for (size_t read = 1; read < s_deferred.size(); ++read) {
			auto& cur  = s_deferred[write];
			auto& next = s_deferred[read];
			if (next.manager == cur.manager && next.address <= cur.address + cur.size) {
				cur.size = std::max(cur.address + cur.size, next.address + next.size) - cur.address;
				next.manager->CancelDeferredProtection();
			} else if (++write != read) {
				s_deferred[write] = next;
			}
		}
		s_deferred.resize(write + 1);
	}

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;
	static_assert(CommandBlocks::AddressSize == TRACKER_ADDRESS_SIZE);
	static_assert(TRACKER_REGION_SIZE % CommandBlocks::BlockSize == 0);

	inline static thread_local bool                         s_upload_takes_protections = false;
#if defined(ANYPS5_KYTY) && defined(_WIN32) && (!defined(__clang__) || defined(ANYPS5_KYTY_DLL))
	static thread_local std::vector<DeferredProtect> s_deferred;
#else
	inline static thread_local std::vector<DeferredProtect> s_deferred;
#endif
	[[nodiscard]] static bool DeferProtections() noexcept { return s_upload_takes_protections; }
	template <typename UploadFunc>
	static void TracedUpload(TrackerTrace::Call& trace, UploadFunc& upload_func) noexcept {
		if (!trace.Active()) {
			upload_func();
			return;
		}
		const auto before = s_deferred.size();
		{
			const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Upload);
			upload_func();
		}
		const auto after = s_deferred.size();
		trace.Add(TrackerTrace::Ev::DeferredTaken, before, after);
		if (after != 0 && after < before) {
			for (const auto& item: s_deferred) {
				trace.Add(TrackerTrace::Ev::DeferredRetained, item.manager->CpuAddress() / TRACKER_REGION_SIZE,
				          item.address, item.size);
			}
		}
	}
	struct DeferScope {
		RegionManager*                          manager = nullptr;
		std::vector<PageManager::DeferredRange> ranges;
		DeferScope(bool defer, RegionManager* region) noexcept: manager(defer ? region : nullptr) {}
		[[nodiscard]] std::vector<PageManager::DeferredRange>* Sink() noexcept {
			return manager != nullptr ? &ranges : nullptr;
		}
		~DeferScope() {
			if (manager == nullptr) return;
			for (const auto& range: ranges) {
				if (!s_deferred.empty() && s_deferred.back().manager == manager &&
				    s_deferred.back().address + s_deferred.back().size == range.address) {
					s_deferred.back().size += range.size;
				} else {
					manager->BeginDeferredProtection();
					s_deferred.push_back({manager, range.address, range.size});
				}
			}
		}
		DeferScope(const DeferScope&)            = delete;
		DeferScope& operator=(const DeferScope&) = delete;
	};
	static constexpr uint32_t WrittenUploadPasses = 4;

	inline static std::atomic<uint64_t> s_written_uploads {0};
	inline static std::atomic<uint64_t> s_written_again {0};
	inline static std::atomic<uint64_t> s_written_locked {0};

	template <bool create, typename RangeFunc>
	bool TakeWrittenOrHandOver(uint64_t vaddr, uint64_t size, RangeFunc& range_func) {
		bool written = false;
		Iterate<create>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			Common::ScopedLock lock(manager->lock);
			if (manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
				written = true;
			} else {
				manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
			}
		});
		return written;
	}

	template <typename RangeFunc, typename UploadFunc>
	void UploadWritten(uint64_t vaddr, uint64_t size, RangeFunc& range_func, UploadFunc& upload_func) {
		bool written = TakeWrittenOrHandOver<true>(vaddr, size, range_func);
		upload_func();
		ApplyDeferredProtections();
		for (uint32_t pass = 1; written; pass++) {
			if (pass == WrittenUploadPasses) {
				s_written_locked.fetch_add(1, std::memory_order_relaxed);
				Iterate<false>(vaddr, size,
				               [&](RegionManager* manager, uint64_t offset, uint64_t bytes) KYTY_NO_THREAD_SAFETY_ANALYSIS {
					               manager->lock.lock();
					               manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
				               });
				upload_func();
				ApplyDeferredProtections();
				Iterate<false>(vaddr, size,
				               [](RegionManager* manager, uint64_t offset, uint64_t bytes) KYTY_NO_THREAD_SAFETY_ANALYSIS {
					               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
					               manager->lock.unlock();
				               });
				return;
			}
			written = TakeWrittenOrHandOver<false>(vaddr, size, range_func);
			if (written) {
				s_written_again.fetch_add(1, std::memory_order_relaxed);
				upload_func();
				ApplyDeferredProtections();
			}
		}
	}

	static void ApplyDeferredProtections() {
		CoalesceDeferredProtects();
		for (const auto& deferred: s_deferred) deferred.manager->ApplyDeferredProtection(deferred.address, deferred.size);
		s_deferred.clear();
	}

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	friend struct BufferCacheTestAccess;

	std::atomic<bool> m_kept_pages {false};
	CommandBlocks     m_command_blocks;
	CommandBlocks     m_segment_blocks;

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
};

}

#endif
