#include "TestVulkanDevice.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/hostStats.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>

namespace Libs::Graphics {

struct StreamBufferTestAccess {
	static bool CheckWatchRetention(GraphicContext& graphics, CommandScheduler& scheduler) {
		const uint64_t stride = std::max<uint64_t>(4, graphics.physical_device_properties.limits.nonCoherentAtomSize);
		const uint64_t size = 1024 * stride;
		StreamBuffer ring(graphics, scheduler, MemoryUsage::Upload, size);
		for (uint32_t value = 0; value < 1024; ++value) {
			if (ring.Copy(&value, sizeof(value), stride) != value * stride) return false;
			scheduler.Flush();
		}
		const auto peak = ring.m_current_watches.size();
		std::vector<uint8_t> pattern(size, 0x96);
		(void)ring.Copy(pattern.data(), size);
		scheduler.Flush();
		(void)ring.Copy(pattern.data(), size);
		return peak == 1024 && ring.m_lap == 2 && ring.m_current_watches.size() == 256 &&
		       std::memcmp(ring.Mapped().data(), pattern.data(), size) == 0;
	}
};

struct VramBudgetTestAccess {
	static void CollectAt(TextureCache& cache, std::chrono::steady_clock::time_point now) { cache.CollectAt(now); }
	static void SetReportedMemory(GraphicContext& graphics, uint64_t budget, uint64_t usage) {
		graphics.m_memory_override_enabled = true;
		graphics.m_memory_budget_override  = budget;
		graphics.m_memory_usage_override   = usage;
	}

	static bool Collecting(const TextureCache& cache) { return cache.m_collecting; }

	static bool CheckParkedDepth(TextureCache& cache, uint64_t address) {
		ImageInfo info;
		info.data.address    = address;
		info.pixel_format    = vk::Format::eD16Unorm;
		info.guest_format    = Prospero::BufferFormat::k16UNorm;
		info.extent          = vk::Extent3D {64, 64, 1};
		info.pitch           = 64;
		info.bytes_per_block = sizeof(uint16_t);
		info.UpdateSize();

		Common::ScopedLock lock {cache.m_lock};
		const auto baseline = MemoryTelemetry::parked_local.load();
		ImageId second;
		uint64_t bytes = 0;
		uint64_t local = 0;
		for (size_t i = 0; i < 257; ++i) {
			const auto id = cache.InsertImage(info);
			if (i == 1) second = id;
			const auto& image = cache.m_slot_images[id];
			bytes = image.AccountedSize();
			if (i != 0 && image.backing.charge.local) local += image.backing.charge.bytes;
			cache.ParkImage(id);
		}
		const bool bounded = bytes != 0 && cache.m_parked_images.size() == 256 &&
		                     cache.m_parked_bytes == 256 * bytes && MemoryTelemetry::parked_local.load() == baseline + local;
		const auto restored = cache.UnparkImage(info);
		const bool reused = restored == second && cache.m_parked_bytes == 255 * bytes;
		cache.DiscardParkedImages(address, info.data.size);
		if (restored) cache.FreeImage(restored);
		return bounded && reused && cache.m_parked_images.empty() && cache.m_parked_bytes == 0 &&
		       MemoryTelemetry::parked_local.load() == baseline;
	}

	static bool CheckScratch(TextureCache& cache) {
		constexpr uint64_t MiB = 1024 * 1024;
		auto& tiler = cache.m_tiler;
		const auto large = tiler.GetScratchBuffer(68 * MiB);
		const auto small = tiler.GetScratchBuffer(4 * MiB, large.buffer);
		auto& scheduler = tiler.m_scheduler;
		Buffer download(tiler.m_graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 8);
		const auto copy = [&](uint32_t value, uint64_t offset) {
			tiler.m_scratch[0]->Fill(0, 4, value);
			download.CopyFrom(scheduler.Current(), *tiler.m_scratch[0], 0, offset, 4);
		};
		copy(0x77115aae, 0);
		for (unsigned i = 0; i < 120; ++i) tiler.TrimScratch();
		const bool kept = tiler.m_scratch[0] && tiler.m_scratch[0]->Handle() == large.buffer;
		for (unsigned i = 0; i < 120; ++i) {
			(void)tiler.GetScratchBuffer(MiB);
			tiler.TrimScratch();
		}
		const bool shrank = !tiler.m_scratch[0] && tiler.m_scratch[1]->Handle() == small.buffer;
		(void)tiler.GetScratchBuffer(MiB);
		const bool small_again = tiler.m_scratch[0]->Size() == MiB;
		(void)tiler.GetScratchBuffer(68 * MiB);
		copy(0x22441234, 4);
		scheduler.Wait(scheduler.CurrentTick());
		download.Invalidate(0, 8);
		const uint32_t expected[] = {0x77115aae, 0x22441234};
		return kept && shrank && small_again && tiler.m_scratch[0]->Size() == 68 * MiB &&
		       std::memcmp(download.Mapped().data(), expected, sizeof(expected)) == 0;
	}

	static bool CheckCommandPool(GraphicContext& graphics, CommandScheduler& scheduler) {
		MasterSemaphore timeline(graphics);
		CommandScheduler::CommandPool pool(graphics, timeline);
		constexpr size_t Words = 16384;
		std::vector<uint32_t> words(Words, 0xa55a4321);
		Buffer download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, Words * 4);
		vk::CommandBuffer held;
		for (size_t i = 0; i < 12; ++i) {
			auto [command, slot] = pool.CommitDeferred();
			vk::CommandBufferBeginInfo begin {};
			EXIT_IF(command.begin(&begin) != vk::Result::eSuccess);
			command.updateBuffer(download.Handle(), 0, Words * 4, words.data());
			vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite, .dstAccessMask = vk::AccessFlagBits::eHostRead};
			command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
			                        {}, 1, &barrier, 0, nullptr, 0, nullptr);
			EXIT_IF(command.end() != vk::Result::eSuccess);
			if (slot == 6) held = command;
			else pool.Retire(slot, 1);
			if (slot != i) return false;
		}
		const auto before = pool.m_buffers.size();
		Common::HostStatsSampler stats;
		const auto rss_before = stats.Sample().process_resident.value_or(0);
		vk::SemaphoreSignalInfo signal {.semaphore = timeline.Handle(), .value = 1};
		EXIT_IF(graphics.device.signalSemaphore(&signal) != vk::Result::eSuccess);
		pool.TrimCompleted();
		const auto partial = pool.m_buffers.size();
		vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &held};
		EXIT_IF(graphics.queue.submit(1, &submit, {}) != vk::Result::eSuccess);
		EXIT_IF(graphics.queue.waitIdle() != vk::Result::eSuccess);
		pool.Retire(6, 0);
		pool.TrimCompleted();
		const auto rss_after = stats.Sample().process_resident.value_or(0);
		std::printf("command buffers %zu -> %zu -> %zu, process resident bytes %llu -> %llu\n",
		            before, partial, pool.m_buffers.size(), static_cast<unsigned long long>(rss_before),
		            static_cast<unsigned long long>(rss_after));
		download.Invalidate(0, Words * 4);
		return before == 12 && partial == 7 && pool.m_buffers.size() == 4 &&
		       std::memcmp(download.Mapped().data(), words.data(), Words * 4) == 0;
	}

	static bool CheckReadbackReserve(GraphicContext& graphics, CommandScheduler& scheduler) {
		constexpr uint64_t MiB = 1024 * 1024;
		BufferCache::ReadbackQueue queue;
		vk::CommandPoolCreateInfo info {.queueFamilyIndex = graphics.queue_family};
		EXIT_IF(graphics.device.createCommandPool(&info, nullptr, &queue.pool) != vk::Result::eSuccess);
		const auto allocate = [&](uint64_t size) {
			queue.staging = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
			                                         vk::BufferUsageFlagBits::eTransferDst, size);
		};
		allocate(16 * MiB);
		for (size_t i = 0; i < 256; ++i) queue.Finish(graphics);
		const bool retained = queue.staging && queue.completed == 0;
		allocate(17 * MiB);
		queue.Finish(graphics);
		graphics.device.destroyCommandPool(queue.pool);
		return retained && !queue.staging && queue.completed == 0;
	}

	static bool MeasureArena(RenderContext& renderer) {
		auto& graphics = renderer.GetGraphics();
		auto& scheduler = renderer.GetCommandScheduler();
		constexpr uint64_t MiB = 1024 * 1024;
		RayTracing::Arena arena(graphics, scheduler);
		const auto a = arena.Allocate(24 * MiB, 256);
		const auto b = arena.Allocate(24 * MiB, 256);
		const auto c = arena.Allocate(24 * MiB, 256);
		const auto d = arena.Allocate(40 * MiB, 256);
		const auto used = arena.Used();
		const auto reserved = arena.Reserved();
		arena.Free(d);
		arena.Free(c);
		arena.Free(b);
		arena.Free(a);
		std::printf("BLAS arena MiB used/reserved %llu/%llu -> %llu/%llu\n",
		            static_cast<unsigned long long>(used / MiB), static_cast<unsigned long long>(reserved / MiB),
		            static_cast<unsigned long long>(arena.Used() / MiB), static_cast<unsigned long long>(arena.Reserved() / MiB));
		RayTracing::TlasObject tlas {};
		renderer.GetRayTracing()->CreateTlasObject(tlas, 65536);
		std::printf("native TLAS storage for 65536 instances: %llu bytes\n",
		            static_cast<unsigned long long>(tlas.storage->Size()));
		graphics.device.destroyAccelerationStructureKHR(tlas.handle);
		return used == 112 * MiB && reserved == 168 * MiB && arena.Used() == 0 && arena.Reserved() == 64 * MiB;
	}

	static uint64_t TextureStop(const TextureCache& cache) { return cache.m_stop_gc_memory; }
	static uint64_t TexturePressure(const TextureCache& cache) { return cache.m_pressure_gc_memory; }
	static uint64_t TextureCritical(const TextureCache& cache) { return cache.m_critical_gc_memory; }

	static std::vector<vk::DescriptorPool> PendingDescriptorPools(const DescriptorHeap& heap) {
		std::vector<vk::DescriptorPool> pools;
		for (const auto& [pool, tick]: heap.m_pending_pools) {
			pools.push_back(pool.pool);
		}
		return pools;
	}

	static ImageId CreateImage(TextureCache& cache, const ImageInfo& info) {
		Common::ScopedLock lock {cache.m_lock};
		return cache.InsertImage(info);
	}

	static void MarkMixedOwnership(TextureCache& cache, ImageId id) {
		Common::ScopedLock lock {cache.m_lock};
		cache.m_slot_images[id].MarkGpuModified();
		cache.m_slot_images[id].MarkBufferModified();
	}

	static uint64_t Serial(TextureCache& cache, ImageId id) {
		Common::ScopedLock lock {cache.m_lock};
		return cache.m_slot_images[id].serial;
	}

	static bool IsImageRegistered(TextureCache& cache, ImageId id) {
		Common::ScopedLock lock {cache.m_lock};
		const auto*        image = cache.m_slot_images.try_get(id);
		return image != nullptr && image->registered;
	}

	static bool CheckColdTexturePressure(GraphicContext& graphics, RenderContext& renderer, ImageInfo info) {
		constexpr uint64_t GiB = 1ull << 30u;
		auto& cache = renderer.GetTextureCache();
		auto& executor = renderer.GetRenderExecutor();
		const auto cold = CreateImage(cache, info);
		info.data.address += info.data.size;
		const auto pinned = CreateImage(cache, info);
		info.data.address += info.data.size;
		const auto written = CreateImage(cache, info);
		{
			Common::ScopedLock lock {cache.m_lock};
			cache.m_slot_images[pinned].table_pins++;
		}
		MarkMixedOwnership(cache, written);
		const auto now = std::chrono::steady_clock::now();
		for (int pass = 0; pass < 3; pass++) {
			CollectAt(cache, now + std::chrono::milliseconds(pass));
		}
		info.data.address += info.data.size;
		const auto recent = CreateImage(cache, info);

		SetReportedMemory(graphics, 6 * GiB, 4 * GiB);
		executor.BeginGuestOperation(0, false, true, false);
		const bool retained_below_pressure = IsImageRegistered(cache, cold);
		cache.m_next_pressure_retirement = {};
		SetReportedMemory(graphics, 6 * GiB, 5 * GiB);
		executor.BeginGuestOperation(0, false, true, false);
		bool passed = false;
		{
			Common::ScopedLock lock {cache.m_lock};
			passed = retained_below_pressure && cache.m_slot_images.try_get(cold) == nullptr &&
			         cache.m_slot_images[pinned].registered && cache.m_slot_images[written].registered &&
			         cache.m_slot_images[recent].registered;
			cache.m_slot_images[pinned].table_pins--;
			for (const auto id: {cold, pinned, written, recent}) {
				if (cache.m_slot_images.try_get(id) != nullptr) cache.FreeImage(id);
			}
		}
		renderer.GetCommandScheduler().Finish();
		graphics.TrimRecycledImages();
		SetReportedMemory(graphics, 6 * GiB, 0);
		return passed;
	}

	static bool CheckRefaultedMirrorPins(RenderContext& renderer, uint64_t address, uint64_t guest_bytes) {
		auto& buffers = renderer.GetBufferCache();
		const auto block = buffers.m_guest_mirror->BlockSize();
		const auto base  = address & ~(block - 1);
		buffers.ForgetRefaultedBlocks(base, block, true);
		const bool noted      = buffers.NoteRefaultedBlocks(base, block);
		const bool is_pinned  = buffers.IsRefaultedBlock(base, block, 0);
		const bool is_expired = !buffers.IsRefaultedBlock(base, block, INT64_MAX);
		GuestMirror::Runs victims = {{base, base + block}, {base + block, base + 2 * block}};
		buffers.KeepRefaultedBlocks(victims);
		const bool pinned = victims.size() == 1 && victims[0].first == base + block &&
		                    victims[0].second == base + 2 * block;
		GuestMirror::Runs expired = {{base, base + block}};
		buffers.KeepRefaultedBlocks(expired, INT64_MAX);
		const bool expirable = expired.size() == 1 && expired[0].first == base;
		buffers.ForgetRefaultedBlocks(base, block);
		GuestMirror::Runs cleared = {{base, base + block}};
		buffers.KeepRefaultedBlocks(cleared);
		if (!(noted && is_pinned && is_expired && pinned && expirable && cleared.size() == 1 &&
		      cleared[0].first == base && !buffers.IsRefaultedBlock(base, block, 0))) {
			return false;
		}
		bool requested = false;
		buffers.m_guest_mirror->ForEachRequested(buffers.m_guest_mirror->Base(), buffers.m_guest_mirror->GuestSpan(),
		                                         [&](uint64_t, uint64_t) { requested = true; });
		if ((address % block) != 0 || 2 * block > guest_bytes || requested ||
		    !buffers.m_guest_mirror->Holds(address, 2 * block)) {
			std::printf("CheckRefaultedMirrorPins: integration skipped (align=%llu, bytes=%llu, requested=%d, holds=%d)\n",
			            static_cast<unsigned long long>(address % block),
			            static_cast<unsigned long long>(guest_bytes),
			            requested ? 1 : 0,
			            buffers.m_guest_mirror->Holds(address, 2 * block) ? 1 : 0);
			return true;
		}
		const auto first  = address;
		const auto second = address + block;
		if (!buffers.m_guest_mirror->MapWindows(first, 2 * block, true)) {
			return false;
		}
		buffers.m_guest_mirror->NoteRange(first, 2 * block);
		buffers.m_guest_mirror->Flush();
		if (!buffers.m_guest_mirror->IsBound(first) || !buffers.m_guest_mirror->IsBound(second)) {
			return false;
		}
		buffers.ForgetBlocks({{first, first + block}}, true);
		buffers.CacheFaultedMemory(first, block);
		buffers.m_guest_mirror->Flush();
		if (!buffers.m_guest_mirror->IsBound(first)) {
			return false;
		}
		buffers.m_guest_mirror->Age(1);
		buffers.m_guest_mirror->Use(second, block);
		buffers.m_guest_mirror->Age(2);
		const auto given_one = buffers.GiveBackBlocks(block, UINT32_MAX, "test", "test");
		const bool spared_pinned = given_one == block && buffers.m_guest_mirror->IsBound(first) &&
		                           !buffers.m_guest_mirror->IsBound(second);
		const auto given_two = buffers.GiveBackBlocks(block, UINT32_MAX, "test", "test");
		const bool fallback_reclaimed = given_two == block && !buffers.m_guest_mirror->IsBound(first);
		buffers.ForgetRefaultedBlocks(first, 2 * block);
		return spared_pinned && fallback_reclaimed;
	}
};

}

namespace {

using namespace Libs::Graphics;

constexpr uint64_t MiB = 1024ull * 1024;
constexpr uint64_t GiB          = 1024ull * 1024 * 1024;
constexpr uint64_t GuestBytes   = 0x20000;
constexpr uint64_t LazyCaseOffset = 256 * 1024;
constexpr uint64_t SpillGuestBytes = LazyCaseOffset + 3 * 256 * 256 * sizeof(uint32_t);
constexpr int      CpuReadWrite = 0x03;

const char* CheckDescriptorPoolRetirement(GraphicContext& graphics) {
	MasterSemaphore timeline(graphics);
	DescriptorHeap heap(graphics, timeline);
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eStorageBuffer, 1,
	                                               vk::ShaderStageFlagBits::eCompute};
	vk::DescriptorSetLayoutCreateInfo create {};
	create.bindingCount = 1;
	create.pBindings = &binding;
	vk::DescriptorSetLayout layout;
	if (graphics.device.createDescriptorSetLayout(&create, nullptr, &layout) != vk::Result::eSuccess) {
		return "could not create the test descriptor layout";
	}
	DescriptorHeap::RegisterLayout(layout, std::span {&binding, 1});
	constexpr uint32_t SetsPerPool = 1024;
	constexpr size_t   Spare       = DescriptorHeap::SparePools;
	for (uint32_t i = 0; i < (Spare + 2) * SetsPerPool + 1; i++) {
		(void)heap.Commit(layout);
	}
	const auto first = timeline.NextTick();
	for (uint32_t i = 0; i < SetsPerPool; i++) {
		(void)heap.Commit(layout);
	}
	const auto last = timeline.NextTick();
	const auto pending = VramBudgetTestAccess::PendingDescriptorPools(heap);
	heap.TrimCompletedPools();
	const auto in_flight = VramBudgetTestAccess::PendingDescriptorPools(heap);

	vk::SemaphoreSignalInfo signal {};
	signal.semaphore = timeline.Handle();
	signal.value = first;
	EXIT_IF(graphics.device.signalSemaphore(&signal) != vk::Result::eSuccess);
	heap.TrimCompletedPools();
	const auto fresh = VramBudgetTestAccess::PendingDescriptorPools(heap);
	for (uint64_t trim = 0; trim < DescriptorHeap::SpareIdleTrims; trim++) {
		heap.TrimCompletedPools();
	}
	const auto partial = VramBudgetTestAccess::PendingDescriptorPools(heap);

	signal.value = last;
	EXIT_IF(graphics.device.signalSemaphore(&signal) != vk::Result::eSuccess);
	heap.TrimCompletedPools();
	const auto ready = VramBudgetTestAccess::PendingDescriptorPools(heap);
	graphics.device.destroyDescriptorSetLayout(layout, nullptr);

	if (pending.size() != Spare + 3 || in_flight != pending) {
		return "descriptor trimming did not preserve pools awaiting GPU completion";
	}
	if (fresh != pending) {
		return "descriptor trimming destroyed completed pools that were retired recently";
	}
	if (!std::ranges::equal(partial, std::span {pending}.subspan(2)) ||
	    !std::ranges::equal(ready, std::span {pending}.subspan(3))) {
		return "descriptor trimming failed to retain the spare completed pools and all pending pools";
	}
	return nullptr;
}

const char* CheckBufferCharges(GraphicContext& graphics, CommandScheduler& scheduler) {
	using namespace MemoryTelemetry;
	for (const auto& [usage, category]: {std::pair {MemoryUsage::DeviceLocal, Kind::Buffer},
	                                    std::pair {MemoryUsage::Download, Kind::Download},
	                                    std::pair {MemoryUsage::Upload, Kind::Upload},
	                                    std::pair {MemoryUsage::Stream, Kind::Stream}}) {
		const auto& heaps = totals[static_cast<size_t>(category)];
		const auto bytes = [&] { return heaps[0].bytes.load() + heaps[1].bytes.load(); };
		const auto before = bytes();
		{
			Buffer buffer(graphics, scheduler, usage, 0, vk::BufferUsageFlagBits::eTransferSrc, 4096);
			if (bytes() < before + 4096) return "buffer allocation not charged to its usage";
		}
		if (bytes() != before) return "destroyed buffer retained a charge";
	}
	return nullptr;
}

const char* CheckImageRecyclePolicy(GraphicContext& graphics) {
	vk::ImageCreateInfo color_info {};
	color_info.imageType     = vk::ImageType::e2D;
	color_info.format        = vk::Format::eR8G8B8A8Unorm;
	color_info.extent        = vk::Extent3D {64, 64, 1};
	color_info.mipLevels     = 1;
	color_info.arrayLayers   = 1;
	color_info.samples       = vk::SampleCountFlagBits::e1;
	color_info.tiling        = vk::ImageTiling::eOptimal;
	color_info.usage         = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
	                           vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eColorAttachment;
	color_info.sharingMode   = vk::SharingMode::eExclusive;
	color_info.initialLayout = vk::ImageLayout::eUndefined;

	const bool expect_small_pool = graphics.small_texture_pool != nullptr;
	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
	(void)graphics.TrimRecycledImages();

	VulkanImage texture {};
	VulkanImage target {};
	VulkanImage reused_texture {};
	VulkanImage second_texture {};
	VulkanImage reused_target {};
	VulkanImage heap_texture {};
	VulkanImage heap_target {};
	VulkanImage crowded {};
	const auto  cleanup = [&] {
		for (auto* image: {&texture, &target, &reused_texture, &second_texture, &reused_target,
		                   &heap_texture, &heap_target, &crowded}) {
			if (image->image != nullptr) {
				graphics.DeleteImage(*image);
			}
		}
		(void)graphics.TrimRecycledImages();
	};

	if (!graphics.CreateImage(color_info, texture, ImageAllocation::Texture)) {
		cleanup();
		return "could not create small sampled color image for recycle policy check";
	}
	if (!texture.recyclable || texture.allocation_policy != ImageAllocation::Texture ||
	    texture.small_pool != expect_small_pool) {
		cleanup();
		return "small sampled color image did not record Texture pool placement";
	}
	const auto texture_handle = texture.image;
	graphics.DeleteImage(texture);
	if (graphics.RecycledImageCount() != 1) {
		cleanup();
		return "deleted small sampled color image did not enter the recycle pool";
	}

	if (!graphics.CreateImage(color_info, target, ImageAllocation::PreferDevice)) {
		cleanup();
		return "could not create PreferDevice target image with matching create info";
	}
	if (target.image == texture_handle || target.small_pool ||
	    target.allocation_policy != ImageAllocation::PreferDevice || graphics.RecycledImageCount() != 1) {
		cleanup();
		return "PreferDevice target reused a recycled Texture pool image";
	}

	if (!graphics.CreateImage(color_info, reused_texture, ImageAllocation::Texture)) {
		cleanup();
		return "could not reuse recycled Texture image";
	}
	if (reused_texture.image != texture_handle || reused_texture.small_pool != expect_small_pool ||
	    reused_texture.allocation_policy != ImageAllocation::Texture || graphics.RecycledImageCount() != 0) {
		cleanup();
		return "Texture allocation did not reuse its matching recycled pool image";
	}

	const auto target_handle = target.image;
	graphics.DeleteImage(target);
	if (graphics.RecycledImageCount() != 1) {
		cleanup();
		return "deleted PreferDevice target did not enter the recycle pool";
	}

	if (!graphics.CreateImage(color_info, second_texture, ImageAllocation::Texture)) {
		cleanup();
		return "could not create Texture image while a recycled target was cached";
	}
	if (second_texture.image == target_handle || second_texture.small_pool != expect_small_pool ||
	    second_texture.allocation_policy != ImageAllocation::Texture || graphics.RecycledImageCount() != 1) {
		cleanup();
		return "Texture allocation reused a recycled PreferDevice target";
	}

	if (!graphics.CreateImage(color_info, reused_target, ImageAllocation::PreferDevice)) {
		cleanup();
		return "could not reuse recycled PreferDevice target";
	}
	if (reused_target.image != target_handle || reused_target.small_pool ||
	    reused_target.allocation_policy != ImageAllocation::PreferDevice || graphics.RecycledImageCount() != 0) {
		cleanup();
		return "PreferDevice target did not reuse its matching recycled target";
	}

	graphics.DeleteImage(reused_texture);
	graphics.DeleteImage(second_texture);
	graphics.DeleteImage(reused_target);
	(void)graphics.TrimRecycledImages();

	if (!graphics.CreateImage(color_info, heap_texture, ImageAllocation::HeapTexture)) {
		cleanup();
		return "could not create HeapTexture image for recycle policy check";
	}
	if (!heap_texture.recyclable || heap_texture.allocation_policy != ImageAllocation::HeapTexture ||
	    heap_texture.small_pool != expect_small_pool) {
		cleanup();
		return "small HeapTexture image did not record HeapTexture pool placement";
	}
	const auto heap_handle = heap_texture.image;
	graphics.DeleteImage(heap_texture);
	if (graphics.RecycledImageCount() != 1) {
		cleanup();
		return "deleted HeapTexture image did not enter the recycle pool";
	}

	if (!graphics.CreateImage(color_info, heap_target, ImageAllocation::PreferDevice)) {
		cleanup();
		return "could not create PreferDevice target while a recycled HeapTexture was cached";
	}
	if (heap_target.image == heap_handle || heap_target.small_pool ||
	    heap_target.allocation_policy != ImageAllocation::PreferDevice || graphics.RecycledImageCount() != 1) {
		cleanup();
		return "PreferDevice target reused a recycled HeapTexture pool image";
	}

	graphics.DeleteImage(heap_target);
	(void)graphics.TrimRecycledImages();

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 6 * GiB);
	if (!graphics.CreateImage(color_info, crowded, ImageAllocation::PreferDevice)) {
		cleanup();
		return "could not create image for crowded recycle bypass check";
	}
	if (!crowded.recyclable) {
		cleanup();
		return "crowded recycle bypass check expected a recyclable image";
	}
	graphics.DeleteImage(crowded);
	if (graphics.RecycledImageCount() != 0) {
		cleanup();
		return "deleted image entered the recycle pool while local memory was crowded";
	}
	(void)graphics.TrimRecycledImages();
	return nullptr;
}

const char* CheckVramBudget(GraphicContext& graphics, TextureCache& textures, BufferCache& buffers) {
	const auto tex_stop_large  = VramBudgetTestAccess::TextureStop(textures);
	const auto tex_pressure_large = VramBudgetTestAccess::TexturePressure(textures);
	const auto tex_critical_large = VramBudgetTestAccess::TextureCritical(textures);

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
	textures.RunGarbageCollector();
	buffers.RunGarbageCollector();

	const auto tex_stop_small  = VramBudgetTestAccess::TextureStop(textures);
	const auto tex_pressure_small = VramBudgetTestAccess::TexturePressure(textures);
	const auto tex_critical_small = VramBudgetTestAccess::TextureCritical(textures);

	if (tex_stop_small >= tex_stop_large || tex_pressure_small >= tex_pressure_large ||
	    tex_critical_small >= tex_critical_large) {
		return "texture cache GC did not refresh thresholds when reported budget decreased";
	}
	if (tex_stop_small != 3 * GiB || tex_pressure_small != (18 * GiB + 4) / 5) {
		return "unexpected eviction thresholds under the smaller budget";
	}

	const auto check_pressure = [&](uint64_t used, bool expected) {
		VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, used);
		textures.RunGarbageCollector();
		return VramBudgetTestAccess::Collecting(textures) == expected;
	};
	if (!check_pressure(tex_pressure_small - 1, false) || !check_pressure(tex_pressure_small, true) ||
	    !check_pressure(tex_stop_small + 1, true) || !check_pressure(tex_stop_small, false) ||
	    !check_pressure(tex_stop_small + 1, false)) {
		return "eviction hysteresis failed at a budget boundary";
	}
	vk::ImageCreateInfo recycle_info {};
	recycle_info.imageType     = vk::ImageType::e2D;
	recycle_info.format        = vk::Format::eR8G8B8A8Unorm;
	recycle_info.extent        = vk::Extent3D {64, 64, 1};
	recycle_info.mipLevels     = 1;
	recycle_info.arrayLayers   = 1;
	recycle_info.samples       = vk::SampleCountFlagBits::e1;
	recycle_info.tiling        = vk::ImageTiling::eOptimal;
	recycle_info.usage         = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
	recycle_info.sharingMode   = vk::SharingMode::eExclusive;
	recycle_info.initialLayout = vk::ImageLayout::eUndefined;

	graphics.TrimRecycledImages();
	const auto& charges = MemoryTelemetry::totals[static_cast<size_t>(MemoryTelemetry::Kind::Texture)];
	const auto texture_bytes = [&] { return charges[0].bytes.load() + charges[1].bytes.load(); };
	const auto baseline = texture_bytes();
	VulkanImage recycled_image {};
	if (!graphics.CreateImage(recycle_info, recycled_image)) {
		return "could not create recyclable image for recycle pool check";
	}
	const auto bytes = recycled_image.charge.bytes;
	if (bytes == 0 || texture_bytes() != baseline + bytes) return "image allocation was not counted";
	graphics.DeleteImage(recycled_image);
	if (texture_bytes() != baseline + bytes) return "recycling released a live image charge";
	if (!graphics.CreateImage(recycle_info, recycled_image) || texture_bytes() != baseline + bytes) {
		return "reusing a recycled image changed its charge";
	}
	const auto start = std::chrono::steady_clock::now();
	graphics.LogMemoryMinute("sample", 0);
	const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
	std::printf("memory sample including log write: %.1f us\n", elapsed.count());
	graphics.DeleteImage(recycled_image);
	if (!graphics.TrimRecycledImages() || graphics.TrimRecycledImages()) {
		return "trim did not report draining the recycled image pool";
	}
	if (texture_bytes() != baseline) return "trim left a dead image charge";
	if (!graphics.CreateImage(recycle_info, recycled_image)) return "could not recreate image for GC";
	graphics.DeleteImage(recycled_image);
	if (graphics.RecycledImageCount() == 0) {
		return "deleted recyclable image did not enter the recycle pool";
	}

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 6 * GiB);
	textures.RunGarbageCollector();
	if (graphics.RecycledImageCount() != 0) {
		return "pressure GC pass did not drain the recycled image pool";
	}
	return CheckImageRecyclePolicy(graphics);
}

bool CanSpill(const GraphicContext& graphics, const VulkanImage& backing) {
	if (!graphics.spill_allocator) return false;
	const auto types = graphics.device.getImageMemoryRequirements(backing.image).memoryTypeBits;
	for (uint32_t type = 0; type < graphics.physical_device_memory_properties.memoryTypeCount; ++type) {
		if ((types & (uint32_t {1} << type)) && !graphics.IsLocalMemoryType(type)) return true;
	}
	return false;
}

const char* CheckSpillContent(GraphicContext& graphics, CommandScheduler& scheduler, TextureCache& textures,
                             uint64_t address, uint32_t width, uint32_t levels) {
	TextureCache::ImageDesc desc {};
	desc.info.data.address = address;
	desc.info.pixel_format = vk::Format::eR32Uint;
	desc.info.guest_format = Prospero::BufferFormat::k32UInt;
	desc.info.extent = vk::Extent3D {width, width, 1};
	desc.info.pitch = width;
	desc.info.resources.levels = levels;
	desc.info.UpdateSize();
	desc.type = TextureCache::BindingType::Storage;
	desc.view_info.format = desc.info.pixel_format;
	desc.view_info.usage = vk::ImageUsageFlagBits::eStorage;
	const auto bytes = desc.info.data.size;
	std::vector<uint8_t> expected(3 * bytes, 0xa5);
	std::fill(expected.begin() + 2 * bytes, expected.end(), 0x3c);
	Libs::LibKernel::Memory::WriteBacking(address, expected.data(), expected.size());
	for (size_t i = 0; i < bytes; ++i) expected[i] = static_cast<uint8_t>((i * 37) ^ (i >> 7));

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
	const auto source = textures.FindImage(desc);
	if (!textures.FindTexture(source, desc)) return "could not bind storage before the spill";
	auto& image = textures.GetImage(source);
	const bool source_local = image.backing.charge.local;
	if (image.backing.spilled) return "source image unexpectedly spilled below threshold";
	Buffer upload(graphics, scheduler, MemoryUsage::Upload, 0, vk::BufferUsageFlagBits::eTransferSrc, bytes);
	std::memcpy(upload.Mapped().data(), expected.data(), bytes);
	upload.Flush(0, bytes);
	const auto first_layer_copies = desc.info.BufferCopies();
	image.Upload(first_layer_copies, upload.Handle(), 0, bytes);

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 5 * GiB);
	desc.type = TextureCache::BindingType::Texture;
	desc.info.data.size = 0;
	desc.info.resources.layers = 2;
	desc.info.UpdateSize();
	desc.view_info.usage = vk::ImageUsageFlagBits::eSampled;
	desc.view_info.type = vk::ImageViewType::e2DArray;
	desc.view_info.layer_count = 2;
	const auto replacement = textures.FindImage(desc);
	const auto view = textures.FindTexture(replacement, desc);
	auto& expanded = textures.GetImage(replacement);
	const bool spilled_to_system = expanded.backing.spilled && !expanded.backing.charge.local;
	const bool placed = !CanSpill(graphics, expanded.backing) || spilled_to_system;
	const bool expanded_local = expanded.backing.charge.local;
	Buffer download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, expected.size());
	const auto matches_gpu_texels = [&](Image& current, size_t size) {
		current.Download(desc.info.BufferCopies(), download.Handle(), 0, size);
		textures.ProcessDownloadImages();
		const auto tick = scheduler.CurrentTick();
		scheduler.Wait(tick);
		scheduler.WaitPriorityOperations(tick);
		download.Invalidate(0, size);
		return std::memcmp(download.Mapped().data(), expected.data(), size) == 0;
	};
	const bool expanded_matches = matches_gpu_texels(expanded, 2 * bytes);
	if (source == replacement || !view || !placed || VramBudgetTestAccess::IsImageRegistered(textures, source)) {
		return "cache did not replace the image with the requested backing";
	}
	if (!expanded_matches) {
		return "replacement image lost texels or changed the added layer";
	}

	textures.FlushLazyReadback(address, bytes);
	std::vector<uint8_t> guest(2 * bytes);
	if (!Libs::LibKernel::Memory::TryReadBacking(address, guest.data(), guest.size()) ||
	    std::memcmp(guest.data(), expected.data(), guest.size()) != 0) {
		return "replacement lost guest readback of GPU-written texels";
	}

	for (size_t i = 0; i < bytes; ++i) expected[i] ^= 0xff;
	std::memcpy(upload.Mapped().data(), expected.data(), bytes);
	upload.Flush(0, bytes);
	expanded.Upload(first_layer_copies, upload.Handle(), 0, bytes);
	textures.MarkGpuWritten(replacement);

	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
	desc.info.data.size = 0;
	desc.info.resources.layers = 3;
	desc.info.UpdateSize();
	desc.view_info.layer_count = 3;
	const auto recovered = textures.FindImage(desc);
	const auto recovered_view = textures.FindTexture(recovered, desc);
	auto& recovered_image = textures.GetImage(recovered);
	const bool recovered_local = recovered_image.backing.charge.local;
	std::printf("texture with %u levels, %llu bytes per layer: %s -> %s -> %s\n", levels,
	            static_cast<unsigned long long>(bytes), source_local ? "local" : "system",
	            expanded_local ? "local" : "system", recovered_local ? "local" : "system");
	const bool recovered_matches = matches_gpu_texels(recovered_image, expected.size());
	if (recovered == replacement || !recovered_view || VramBudgetTestAccess::IsImageRegistered(textures, replacement)) {
		return "cache did not replace the image after the budget recovered";
	}
	if (spilled_to_system && source_local && !recovered_local) {
		return "replacement remained in system memory after the budget recovered";
	}
	if (!recovered_matches) {
		return "recovered image lost texels or changed the added layer";
	}
	return nullptr;
}

const char* CheckGuestEviction(GraphicContext& graphics, RenderContext& renderer, uint64_t address) {
	auto& textures = renderer.GetTextureCache();
	if (!VramBudgetTestAccess::CheckParkedDepth(textures, address)) return "parked depth image budget or reuse";
	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR8G8B8A8Unorm;
	info.guest_format = Prospero::BufferFormat::k8_8_8_8UNorm;
	info.extent       = vk::Extent3D {64, 64, 1};
	info.pitch        = 64;
	info.UpdateSize();
	if (!VramBudgetTestAccess::CheckColdTexturePressure(graphics, renderer, info)) {
		return "operation-boundary pressure trim did not retire only the cold clean texture";
	}

	TextureCache::ImageDesc desc {.info = info};
	desc.view_info.format = info.pixel_format;
	const auto id = textures.FindImage(desc);
	if (textures.GetImage(id).backing.spilled) {
		return "ordinary texture spilled below the pressure threshold";
	}
	if (!VramBudgetTestAccess::IsImageRegistered(textures, id)) {
		return "test image was not registered";
	}

	info.data.address += info.data.size;
	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 5 * GiB);
	desc.info = info;
	const auto mixed = textures.FindImage(desc);
	const auto& crowded = textures.GetImage(mixed).backing;
	const bool can_spill = CanSpill(graphics, crowded);
	if (crowded.charge.kind != MemoryTelemetry::Kind::Texture || (can_spill && (!crowded.spilled || crowded.charge.local))) {
		return "ordinary texture did not use compatible system memory under pressure";
	}
	VramBudgetTestAccess::MarkMixedOwnership(textures, mixed);
	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
	auto now = std::chrono::steady_clock::now();
	const auto collect = [&] {
		now += std::chrono::milliseconds(1);
		VramBudgetTestAccess::CollectAt(textures, now);
	};
	collect();
	collect();
	info.data.address += info.data.size;
	const auto unread = VramBudgetTestAccess::CreateImage(textures, info);
	info.data.address += info.data.size;
	const auto unread_mixed = VramBudgetTestAccess::CreateImage(textures, info);
	VramBudgetTestAccess::MarkMixedOwnership(textures, unread_mixed);
	info.data.address += info.data.size;
	const auto renewed = VramBudgetTestAccess::CreateImage(textures, info);
	VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 6 * GiB);
	info.data.address += info.data.size;
	desc.info = info;
	desc.type = TextureCache::BindingType::RenderTarget;
	desc.view_info.usage = vk::ImageUsageFlagBits::eColorAttachment;
	const auto target = textures.FindImage(desc);
	if (textures.GetImage(target).backing.spilled) return "new color target spilled under pressure";

	desc.type = TextureCache::BindingType::Texture;
	desc.heap = true;
	desc.info.resources.layers = 2;
	desc.info.UpdateSize();
	desc.view_info.usage = vk::ImageUsageFlagBits::eSampled;
	const auto expanded = textures.FindImage(desc);
	const auto& backing = textures.GetImage(expanded).backing;
	if (expanded == target || backing.charge.kind != MemoryTelemetry::Kind::HeapTexture ||
	    (can_spill && (!backing.spilled || backing.charge.local))) {
		return "expanded heap texture lost its allocation policy under pressure";
	}

	textures.EvictUnread(unread, VramBudgetTestAccess::Serial(textures, unread));
	textures.EvictUnread(unread_mixed, VramBudgetTestAccess::Serial(textures, unread_mixed));
	textures.EvictUnread(renewed, VramBudgetTestAccess::Serial(textures, renewed) + 1u);
	collect();
	if (VramBudgetTestAccess::IsImageRegistered(textures, unread)) {
		return "an unread texture handed over by the image heap was not evicted in the same pass";
	}
	if (!VramBudgetTestAccess::IsImageRegistered(textures, unread_mixed)) {
		return "the unread eviction discarded an image with GPU writes and mixed ownership";
	}
	if (!VramBudgetTestAccess::IsImageRegistered(textures, renewed)) {
		return "the unread eviction freed an image whose serial no longer matches";
	}
	for (uint32_t i = 0; i < 4; i++) {
		collect();
	}
	if (VramBudgetTestAccess::IsImageRegistered(textures, id)) {
		return "critical memory pressure did not evict a recent unused texture";
	}
	if (!VramBudgetTestAccess::IsImageRegistered(textures, mixed)) {
		return "GC discarded an image with GPU writes and mixed ownership";
	}
	return nullptr;
}

bool CheckScheduledPoolTrim(RenderContext& renderer, CommandProcessor& producer, bool deferred) {
	auto& graphics = renderer.GetGraphics();
	CommandScheduler scheduler(renderer, graphics, deferred);
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
	const uint32_t expected[] = {0x2761548c, 0xd328cbe1};
	Buffer output(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, sizeof(expected));
	output.Fill(0, 4, expected[0]);
	scheduler.TrimCommandPool();
	output.Fill(4, 4, expected[1]);
	scheduler.Wait(scheduler.CurrentTick());
	output.Invalidate(0, sizeof(expected));
	return std::memcmp(output.Mapped().data(), expected, sizeof(expected)) == 0;
}

bool CheckLocalMemoryTarget() {
	constexpr uint64_t MiB = 1ull << 20;
	constexpr uint64_t size = 16 * GiB;
	const auto target = [&](uint64_t used) {
		return LocalMemoryBudget::Target(13 * GiB, 10 * GiB, size, BoardMemory {size, used});
	};
	return target(10 * GiB) == 11776 * MiB && target(13 * GiB) == 11776 * MiB &&
	       target(14 * GiB) == 10752 * MiB && target(9 * GiB) == 11776 * MiB &&
	       LocalMemoryBudget::Target(12277 * MiB, 9918 * MiB, size, BoardMemory {16376 * MiB, 13583 * MiB}) == 10741 * MiB &&
	       LocalMemoryBudget::Target(13 * GiB, 0, size, BoardMemory {size, size}) == 0 &&
	       LocalMemoryBudget::Target(13 * GiB, 10 * GiB, size, std::nullopt) == 11776 * MiB;
}

PFN_vkGetPhysicalDeviceMemoryProperties2 g_spill_test_properties = nullptr;
PFN_vkCreateBuffer g_spill_test_create = nullptr;
PFN_vkAllocateMemory g_spill_test_allocate = nullptr;
uint32_t g_spill_test_main_requests = 0;
uint32_t g_spill_test_host_requests = 0;
bool g_spill_test_reject = false;
uint32_t g_spill_test_fail_main_until = 0;
uint32_t g_spill_test_concurrent_trim_at = 0;
GraphicContext* g_spill_test_recycled_fixture = nullptr;

void VKAPI_CALL ReportTinyLocalBudget(VkPhysicalDevice physical, VkPhysicalDeviceMemoryProperties2* properties) {
	g_spill_test_properties(physical, properties);
	for (auto* next = reinterpret_cast<VkBaseOutStructure*>(properties->pNext); next != nullptr; next = next->pNext) {
		if (next->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) continue;
		auto* budget = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(next);
		for (uint32_t heap = 0; heap < properties->memoryProperties.memoryHeapCount; ++heap) {
			if (properties->memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
				budget->heapBudget[heap] = MiB;
				budget->heapUsage[heap] = 0;
			}
		}
	}
}

VkResult VKAPI_CALL CountMainBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                    const VkAllocationCallbacks* callbacks, VkBuffer* buffer) {
	++g_spill_test_main_requests;
	if (g_spill_test_concurrent_trim_at != 0 && g_spill_test_main_requests == g_spill_test_concurrent_trim_at &&
	    g_spill_test_recycled_fixture != nullptr) {
		(void)g_spill_test_recycled_fixture->TrimRecycledImages();
	}
	return g_spill_test_create(device, info, callbacks, buffer);
}

VkResult VKAPI_CALL CountSpillBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                     const VkAllocationCallbacks* callbacks, VkBuffer* buffer) {
	++g_spill_test_host_requests;
	return g_spill_test_create(device, info, callbacks, buffer);
}

VkResult VKAPI_CALL AllocateSpillTestMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                            const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory) {
	if (g_spill_test_reject ||
	    (g_spill_test_fail_main_until != 0 && g_spill_test_main_requests <= g_spill_test_fail_main_until) ||
	    (g_spill_test_recycled_fixture != nullptr && g_spill_test_recycled_fixture->RecycledImageCount() > 0)) {
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	return g_spill_test_allocate(device, info, callbacks, memory);
}

const char* InitBudgetTestFixture(GraphicContext& graphics, GraphicContext& fixture, bool reject) {
	g_spill_test_main_requests      = 0;
	g_spill_test_host_requests      = 0;
	g_spill_test_reject             = reject;
	g_spill_test_fail_main_until    = 0;
	g_spill_test_concurrent_trim_at = 0;
	g_spill_test_recycled_fixture   = nullptr;
	g_spill_test_properties       = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceMemoryProperties2;
	g_spill_test_create           = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateBuffer;
	g_spill_test_allocate         = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory;
	VmaVulkanFunctions main_functions {};
	main_functions.vkGetInstanceProcAddr                   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	main_functions.vkGetDeviceProcAddr                     = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	main_functions.vkGetPhysicalDeviceMemoryProperties2KHR = &ReportTinyLocalBudget;
	main_functions.vkCreateBuffer                          = &CountMainBuffer;
	main_functions.vkAllocateMemory                        = &AllocateSpillTestMemory;
	auto host_functions                                    = main_functions;
	host_functions.vkCreateBuffer                          = &CountSpillBuffer;
	fixture.instance                                       = graphics.instance;
	fixture.physical_device                                = graphics.physical_device;
	fixture.physical_device_properties                     = graphics.physical_device_properties;
	fixture.physical_device_memory_properties              = graphics.physical_device_memory_properties;
	fixture.device                                         = graphics.device;
	fixture.queue_family                                   = graphics.queue_family;
	fixture.maintenance4_enabled                           = true;
	fixture.memory_budget_ext_enabled                      = true;
	VmaAllocatorCreateInfo create {};
	create.instance                   = fixture.instance;
	create.physicalDevice             = fixture.physical_device;
	create.device                     = fixture.device;
	create.pVulkanFunctions           = &main_functions;
	create.vulkanApiVersion           = VULKAN_TARGET_API_VERSION;
	create.flags                      = VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT | VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	create.preferredLargeHeapBlockSize = 64 * MiB;
	if (vmaCreateAllocator(&create, &fixture.allocator) != VK_SUCCESS) return "could not create the test allocator";
	create.pVulkanFunctions = &host_functions;
	if (vmaCreateAllocator(&create, &fixture.spill_allocator) != VK_SUCCESS) {
		vmaDestroyAllocator(fixture.allocator);
		return "could not create the test spill allocator";
	}
	return nullptr;
}

const char* CheckBufferBudgetPreflight(GraphicContext& graphics, CommandScheduler& scheduler, bool reject) {
	GraphicContext fixture;
	if (const auto* failure = InitBudgetTestFixture(graphics, fixture, reject)) return failure;
	bool refused = false;
	bool local = false;
	try {
		const Common::SoftExitScope soft;
		const Buffer probe(fixture, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 64 * MiB);
		local = probe.IsDeviceLocal();
	} catch (const Common::SoftExitError&) {
		refused = true;
	}
	(void)fixture.TrimRecycledImages();
	vmaDestroyAllocator(fixture.spill_allocator);
	vmaDestroyAllocator(fixture.allocator);
	if (reject) {
		if (!refused || g_spill_test_main_requests != 1 || g_spill_test_host_requests != 2)
			return "failed budget preflight retried the main allocator without its limit";
	} else if (refused || local || g_spill_test_main_requests != 0 || g_spill_test_host_requests != 1) {
		return "buffer allocation ignored the reported local budget";
	}
	return nullptr;
}

const char* CheckBufferTrimRetry(GraphicContext& graphics, CommandScheduler& scheduler, bool concurrent_trim) {
	GraphicContext fixture;
	if (const auto* failure = InitBudgetTestFixture(graphics, fixture, false)) return failure;
	const vk::ImageCreateInfo image_info {
	    .imageType     = vk::ImageType::e2D,
	    .format        = vk::Format::eR8G8B8A8Unorm,
	    .extent        = {64, 64, 1},
	    .mipLevels     = 1,
	    .arrayLayers   = 1,
	    .samples       = vk::SampleCountFlagBits::e1,
	    .tiling        = vk::ImageTiling::eOptimal,
	    .usage         = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
	    .sharingMode   = vk::SharingMode::eExclusive,
	    .initialLayout = vk::ImageLayout::eUndefined};
	VulkanImage image {};
	const bool  created    = fixture.CreateImage(image_info, image);
	const bool  recyclable = created && image.recyclable;
	if (created) fixture.DeleteImage(image);
	const char* failure = nullptr;
	if (!recyclable) {
		failure = "could not create a recyclable fixture image";
	} else if (fixture.RecycledImageCount() == 0) {
		failure = "recyclable fixture image did not enter the recycle pool";
	} else {
		g_spill_test_main_requests      = 0;
		g_spill_test_host_requests      = 0;
		g_spill_test_concurrent_trim_at = concurrent_trim ? 1 : 0;
		g_spill_test_recycled_fixture   = &fixture;
		bool refused = false;
		bool local   = false;
		try {
			const Common::SoftExitScope soft;
			const Buffer probe(fixture, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 64 * MiB);
			local = probe.IsDeviceLocal();
		} catch (const Common::SoftExitError&) {
			refused = true;
		}
		g_spill_test_concurrent_trim_at = 0;
		g_spill_test_recycled_fixture   = nullptr;
		if (refused || fixture.RecycledImageCount() != 0 || local ||
		    g_spill_test_main_requests != 1 || g_spill_test_host_requests != 3) {
			failure = concurrent_trim
			              ? "concurrent memory release did not trigger post-trim buffer retry"
			              : "post-trim buffer retry did not preserve local budget enforcement";
		}
	}
	(void)fixture.TrimRecycledImages();
	vmaDestroyAllocator(fixture.spill_allocator);
	vmaDestroyAllocator(fixture.allocator);
	return failure;
}

const char* CheckBufferReleaseRetry(GraphicContext& graphics, CommandScheduler& scheduler) {
	(void)graphics.TrimRecycledImages();
	g_spill_test_main_requests      = 0;
	g_spill_test_host_requests      = 0;
	g_spill_test_reject             = false;
	g_spill_test_fail_main_until    = 0;
	g_spill_test_concurrent_trim_at = 0;
	g_spill_test_recycled_fixture   = nullptr;
	g_spill_test_create             = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateBuffer;
	g_spill_test_allocate           = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory;
	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	functions.vkCreateBuffer        = &CountMainBuffer;
	functions.vkAllocateMemory      = &AllocateSpillTestMemory;
	GraphicContext fixture;
	fixture.instance                          = graphics.instance;
	fixture.physical_device                   = graphics.physical_device;
	fixture.physical_device_properties        = graphics.physical_device_properties;
	fixture.physical_device_memory_properties = graphics.physical_device_memory_properties;
	fixture.device                            = graphics.device;
	fixture.queue_family                      = graphics.queue_family;
	VmaAllocatorCreateInfo create {};
	create.instance                   = fixture.instance;
	create.physicalDevice             = fixture.physical_device;
	create.device                     = fixture.device;
	create.pVulkanFunctions           = &functions;
	create.vulkanApiVersion           = VULKAN_TARGET_API_VERSION;
	create.flags                      = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	create.preferredLargeHeapBlockSize = MiB;
	if (vmaCreateAllocator(&create, &fixture.allocator) != VK_SUCCESS) return "could not create the release retry allocator";
	const char* failure = nullptr;
	g_spill_test_reject = true;
	bool refused = false;
	try {
		const Common::SoftExitScope soft;
		const Buffer probe(fixture, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 2 * MiB);
		(void)probe.Size();
	} catch (const Common::SoftExitError&) {
		refused = true;
	}
	g_spill_test_reject = false;
	if (!refused || g_spill_test_main_requests != 2) {
		failure = "buffer allocation retried after an empty trim";
	}
	if (failure == nullptr) {
		const vk::ImageCreateInfo image_info {
		    .imageType     = vk::ImageType::e2D,
		    .format        = vk::Format::eR8G8B8A8Unorm,
		    .extent        = {64, 64, 1},
		    .mipLevels     = 1,
		    .arrayLayers   = 1,
		    .samples       = vk::SampleCountFlagBits::e1,
		    .tiling        = vk::ImageTiling::eOptimal,
		    .usage         = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
		    .sharingMode   = vk::SharingMode::eExclusive,
		    .initialLayout = vk::ImageLayout::eUndefined};
		VulkanImage image {};
		const bool  created    = fixture.CreateImage(image_info, image);
		const bool  recyclable = created && image.recyclable;
		if (created) fixture.DeleteImage(image);
		if (!recyclable || fixture.RecycledImageCount() == 0) {
			failure = "could not stage a recycled image for concurrent release retry";
		} else {
			g_spill_test_main_requests      = 0;
			g_spill_test_fail_main_until    = 2;
			g_spill_test_concurrent_trim_at = 2;
			g_spill_test_recycled_fixture   = &fixture;
			refused = false;
			try {
				const Common::SoftExitScope soft;
				const Buffer probe(fixture, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 2 * MiB);
				(void)probe.Size();
			} catch (const Common::SoftExitError&) {
				refused = true;
			}
			g_spill_test_fail_main_until    = 0;
			g_spill_test_concurrent_trim_at = 0;
			g_spill_test_recycled_fixture   = nullptr;
			if (refused || fixture.RecycledImageCount() != 0 || g_spill_test_main_requests != 3) {
				failure = "buffer allocation skipped retry after a concurrent memory release";
			}
		}
	}
	(void)fixture.TrimRecycledImages();
	vmaDestroyAllocator(fixture.allocator);
	return failure;
}

const char* CheckVramCase(GraphicContext& graphics, uint64_t address, bool acceleration_storage, bool spill_content) {
	if (!CheckLocalMemoryTarget()) return "incorrect pressure target for shared device memory";
	if (graphics.memory_budget_ext_enabled && graphics.GetLocalMemoryUsage().budget == 0) {
		return "the driver reported an empty device-local memory budget";
	}
	VramBudgetTestAccess::SetReportedMemory(graphics, (address == 0 ? 16 : 6) * GiB, 0);
	if (address == 0 && !spill_content) {
		if (const auto* failure = CheckDescriptorPoolRetirement(graphics)) {
			return failure;
		}
	}

	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	if (const auto* failure = CheckBufferCharges(graphics, scheduler)) return failure;
	if (address == 0) {
		if (const auto* failure = CheckBufferReleaseRetry(graphics, scheduler)) return failure;
	}
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	if (address == 0) {
		for (const bool deferred: {false, true}) {
			if (!CheckScheduledPoolTrim(renderer, producer, deferred)) return "scheduled command pool trim lost a GPU write";
		}
		if (!VramBudgetTestAccess::CheckCommandPool(graphics, scheduler)) return "command pool retirement lost a recording";
		if (!StreamBufferTestAccess::CheckWatchRetention(graphics, scheduler)) return "stream ring did not release idle timeline watches";
		if (!VramBudgetTestAccess::CheckReadbackReserve(graphics, scheduler)) return "readback retained an oversized buffer";
		if (!VramBudgetTestAccess::CheckScratch(textures)) return "scratch did not shrink and regrow after a burst";
		if (renderer.GetBufferCache().GetUtilityBuffer(MemoryUsage::Upload).Size() != (256ull << 20)) return "upload ring capacity";
		if (acceleration_storage && !VramBudgetTestAccess::MeasureArena(renderer)) return "acceleration storage retention";
	}
	if (spill_content) {
		if (const auto* failure = CheckSpillContent(graphics, scheduler, textures, address, 128, 2)) return failure;
		return CheckSpillContent(graphics, scheduler, textures, address + LazyCaseOffset, 256, 1);
	}
	const auto* failure = address == 0 ? CheckVramBudget(graphics, textures, renderer.GetBufferCache())
	                                  : CheckGuestEviction(graphics, renderer, address);
	if (failure == nullptr && address != 0) {
		VramBudgetTestAccess::SetReportedMemory(graphics, 6 * GiB, 0);
		if (!VramBudgetTestAccess::CheckRefaultedMirrorPins(renderer, address, GuestBytes)) {
			failure = "refaulted mirror block pins did not respect pinning, expiry, or clearing";
		}
	}
	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	return failure;
}

int RunVramTest(bool mapped, bool wait_for_minute, bool spill_content) {
	const uint64_t guest_bytes = spill_content ? SpillGuestBytes : GuestBytes;
	const char* name = spill_content ? "kyty_shim_texture_spill_content" :
	                   mapped ? "kyty_shim_vram_budget_guest_eviction" : "kyty_shim_vram_budget";
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true, true, !mapped)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n",
		             name, required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fprintf(stderr, "%s: FAILED: could not create the allocator\n", name);
		return 1;
	}

	uint64_t address = 0;
	if (mapped) {
		void* guest = nullptr;
		if (sceKernelMapFlexibleMemory(&guest, guest_bytes, CpuReadWrite, 0) != 0 || guest == nullptr) {
			std::fprintf(stderr, "%s: FAILED: could not map guest backing\n", name);
			return 1;
		}
		address = reinterpret_cast<uint64_t>(guest);
	}
	const bool invalid_range = mapped && !GuestRange {address, guest_bytes}.Valid();
	gpu.graphics.StartMemoryMinutes();
	const char* failure = invalid_range ? nullptr : CheckVramCase(gpu.graphics, address, gpu.acceleration_storage, spill_content);
	gpu.graphics.TrimRecycledImages();
	if (wait_for_minute) std::this_thread::sleep_for(std::chrono::seconds(61));
	gpu.graphics.StopMemoryMinutes();
	if (!failure) {
		for (const auto& heaps: MemoryTelemetry::totals) {
			for (const auto& total: heaps) {
				if (total.bytes != 0 || total.count != 0) failure = "destroyed renderer retained an allocation charge";
			}
		}
		if (MemoryTelemetry::resident != 0 || MemoryTelemetry::imported != 0 || MemoryTelemetry::pipeline_ram != 0 ||
		    MemoryTelemetry::live_objects<vk::Pipeline> != 0 || MemoryTelemetry::live_objects<vk::PipelineCache> != 0 ||
		    MemoryTelemetry::live_objects<vk::DescriptorPool> != 0 || MemoryTelemetry::live_objects<vk::CommandPool> != 0) {
			failure = "destroyed renderer retained a memory or object charge";
		}
	}
	if (mapped && sceKernelMunmap(address, guest_bytes) != 0) {
		std::fprintf(stderr, "%s: FAILED: could not unmap guest backing\n", name);
		return 1;
	}
	if (invalid_range) {
		std::fprintf(stderr, "%s: skipped, guest range 0x%llx is outside Kyty bounds\n",
		             name, static_cast<unsigned long long>(address));
		return 77;
	}
	if (failure != nullptr) {
		std::fprintf(stderr, "%s: FAILED: %s\n", name, failure);
		return 1;
	}
	std::printf("%s: ok\n", name);
	return 0;
}

}

extern "C" int RunKytyVramBudgetTest(bool guest_eviction, bool wait_for_minute) {
	return RunVramTest(guest_eviction, wait_for_minute, false);
}

extern "C" int RunKytyTextureSpillContentTest() {
	return RunVramTest(true, false, true);
}

#if defined(_WIN32)
extern "C" int RunKytyDepthAttachmentSpillTest() {
	constexpr const char* Name = "kyty_shim_depth_attachment_spill";
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* reason = gpu.Initialize(false, false, true)) {
		std::fprintf(stderr, "%s: %s\n", Name, reason);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr ? 1 : 77;
	}
	auto& graphics = gpu.graphics;
	const auto& properties = graphics.GetPhysicalDeviceProperties();
	if (properties.vendorID != 0x10de || properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu ||
	    !graphics.memory_budget_ext_enabled || !graphics.maintenance4_enabled || graphics.NonDeviceLocalMemoryTypes() == 0) {
		std::fprintf(stderr, "%s: skipped, no compatible Windows device-local fallback\n", Name);
		return 77;
	}
	const vk::ImageCreateInfo image_info {
	    .imageType = vk::ImageType::e2D, .format = vk::Format::eD24UnormS8Uint, .extent = {1024, 1024, 1},
	    .mipLevels = 1, .arrayLayers = 1, .samples = vk::SampleCountFlagBits::e1, .tiling = vk::ImageTiling::eOptimal,
	    .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
	    .sharingMode = vk::SharingMode::eExclusive, .initialLayout = vk::ImageLayout::eUndefined};
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	const auto requirements = graphics.device.getImageMemoryRequirements<vk::MemoryRequirements2, vk::MemoryDedicatedRequirements>(query);
	if (!(requirements.get<vk::MemoryRequirements2>().memoryRequirements.memoryTypeBits &
	      graphics.NonDeviceLocalMemoryTypes())) {
		std::fprintf(stderr, "%s: skipped, depth format has no compatible host memory type\n", Name);
		return 77;
	}
	std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> limits {};
	limits.fill(1);
	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	VmaAllocatorCreateInfo create {};
	create.instance = graphics.instance;
	create.physicalDevice = graphics.physical_device;
	create.device = graphics.device;
	create.pVulkanFunctions = &functions;
	create.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	create.flags = VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	create.preferredLargeHeapBlockSize = 64 * MiB;
	create.pHeapSizeLimit = limits.data();
	if (vmaCreateAllocator(&create, &graphics.allocator) != VK_SUCCESS) {
		std::fprintf(stderr, "%s: FAILED: could not create the limited allocator\n", Name);
		return 1;
	}
	for (uint32_t heap = 0; heap < graphics.physical_device_memory_properties.memoryHeapCount; ++heap) {
		if (graphics.physical_device_memory_properties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			limits[heap] = VK_WHOLE_SIZE;
		}
	}
	if (vmaCreateAllocator(&create, &graphics.spill_allocator) != VK_SUCCESS) {
		std::fprintf(stderr, "%s: FAILED: could not create the spill allocator\n", Name);
		return 1;
	}
	VulkanImage image {};
	const bool created = graphics.CreateImage(image_info, image);
	const bool spilled_local = created && image.spilled && image.charge.local;
	if (created) graphics.DeleteImage(image);
	if (!spilled_local) {
		std::fprintf(stderr, "%s: FAILED: a depth attachment could not use the bounded local fallback\n", Name);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
#endif

extern "C" int RunKytyBufferBudgetPreflightTest() {
	constexpr const char* Name = "kyty_shim_buffer_budget_preflight";
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* reason = gpu.Initialize(false, true, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "%s: %s\n", Name, reason);
		return required ? 1 : 77;
	}
	auto& graphics = gpu.graphics;
	if (!graphics.memory_budget_ext_enabled || !graphics.maintenance4_enabled) {
		std::fprintf(stderr, "%s: skipped, the device lacks %s\n", Name,
		             graphics.memory_budget_ext_enabled ? "maintenance4" : "VK_EXT_memory_budget");
		return 77;
	}
	if (graphics.NonDeviceLocalMemoryTypes() == 0) {
		std::fprintf(stderr, "%s: skipped, every memory heap has VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: no host heap for the spill allocator\n",
		             Name);
		return 77;
	}
	if (!graphics.CreateAllocator()) {
		std::fprintf(stderr, "%s: FAILED: could not create the allocator\n", Name);
		return 1;
	}
	RenderContext renderer(graphics);
	for (const bool reject: {false, true}) {
		if (const auto* failure = CheckBufferBudgetPreflight(graphics, renderer.GetCommandScheduler(), reject)) {
			std::fprintf(stderr, "%s: FAILED: %s\n", Name, failure);
			return 1;
		}
	}
	(void)graphics.TrimRecycledImages();
	for (const bool concurrent_trim: {false, true}) {
		if (const auto* failure = CheckBufferTrimRetry(graphics, renderer.GetCommandScheduler(), concurrent_trim)) {
			std::fprintf(stderr, "%s: FAILED: %s\n", Name, failure);
			return 1;
		}
	}
	if (graphics.TrimRecycledImages()) {
		std::fprintf(stderr, "%s: FAILED: TrimRecycledImages reported work with an empty pool\n", Name);
		return 1;
	}
	const vk::ImageCreateInfo image_info {
	    .imageType     = vk::ImageType::e2D,
	    .format        = vk::Format::eR8G8B8A8Unorm,
	    .extent        = {64, 64, 1},
	    .mipLevels     = 1,
	    .arrayLayers   = 1,
	    .samples       = vk::SampleCountFlagBits::e1,
	    .tiling        = vk::ImageTiling::eOptimal,
	    .usage         = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
	    .sharingMode   = vk::SharingMode::eExclusive,
	    .initialLayout = vk::ImageLayout::eUndefined};
	VulkanImage image {};
	if (graphics.CreateImage(image_info, image)) {
		const bool recyclable = image.recyclable;
		graphics.DeleteImage(image);
		if (recyclable && (!graphics.TrimRecycledImages() || graphics.TrimRecycledImages())) {
			std::fprintf(stderr, "%s: FAILED: TrimRecycledImages did not report draining a recycled image\n", Name);
			return 1;
		}
		if (!recyclable) (void)graphics.TrimRecycledImages();
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
