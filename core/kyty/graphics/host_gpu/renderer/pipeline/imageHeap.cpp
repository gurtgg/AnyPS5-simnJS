#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "gpu_tiler_shaders/image_heap_fill_spv.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <xxhash.h>

namespace Libs::Graphics {
namespace {

namespace IR    = ShaderRecompiler::IR;
namespace Slots = ImageHeapSlots;

constexpr uint64_t MinTableBytes            = 64ull * 1024ull;
constexpr uint32_t LargeTableIdleFrames     = 32;
constexpr uint32_t ElementMask              = (1u << IR::ImageHeapKindShift) - 1u;
constexpr uint32_t RefillFrames             = 16;
constexpr uint32_t EvictFrames              = 64;
constexpr uint32_t PressureEvictFrames      = RefillFrames + 2u;
static_assert(PressureEvictFrames > RefillFrames);
constexpr uint32_t SweepFrames              = 32;
constexpr uint32_t CheckReportFrames        = 300;
constexpr size_t   MaxChecks                = 256;
constexpr size_t   MaxRangesPerView         = 32;
constexpr uint32_t DirectoryGap             = 16;
constexpr size_t   MaxGpuRuns               = 64;
constexpr size_t   MaxFoundRanges           = 64;
constexpr uint32_t ReportFrames             = 300;
constexpr uint64_t CompareBytes             = 32;
constexpr size_t   MaxReadbacks             = 4;
constexpr uint32_t UnreadMs                 = 60'000;
constexpr uint32_t ParkCheckMs              = 1'000;
constexpr uint64_t ParkPercent              = 60;
constexpr uint64_t ParkStopPercent          = 50;
constexpr uint64_t MaxParkBytes             = uint64_t {512} << 20u;
constexpr size_t   MaxParks                 = 1024;
constexpr uint32_t CrowdedUnreadMs          = 2'000;
constexpr uint32_t CrowdedCheckMs           = 250;
constexpr uint64_t MaxCrowdedParkBytes      = uint64_t {1} << 30u;
constexpr size_t   MaxCrowdedParks          = 16384;
constexpr uint32_t ReleaseFrames            = 2;
constexpr uint32_t ProbeScansBeforeIndex    = 8;
constexpr uint32_t ReportReadsMs            = 10'000;
constexpr uint64_t CostlyTickBarriers       = 2048;
constexpr uint32_t MaxCostLines             = 400;
constexpr uint64_t DeclineLines             = 4;
constexpr uint32_t MaxUnreadableLines       = 24;
constexpr std::array<const char*, 10> DeclineNames {"range",          "mirror window", "size change in one draw",
                                                    "unmapped",       "overflowed view", "list root", "list table",
                                                    "list fixed kinds", "list victims", "list slots"};
static_assert(Slots::ArmShift == IR::ImageHeapKindShift);
static_assert(IR::ImageHeapCapacity - 1u <= Slots::IndexMask);
static_assert(std::has_single_bit(IR::ImageHeapCapacity));
static_assert(std::has_single_bit(IR::MinImageHeapCapacity));
static_assert(std::has_single_bit(IR::DefaultFallbackImageHeapCapacity));
static_assert(Slots::HeapCapacity == IR::ImageTableEntryLimit);

bool IsRecoverablePoolError(vk::Result result) noexcept {
	return result == vk::Result::eErrorOutOfDeviceMemory || result == vk::Result::eErrorOutOfHostMemory ||
	       result == vk::Result::eErrorOutOfPoolMemory || result == vk::Result::eErrorFragmentedPool;
}

constexpr bool FrameBefore(uint32_t a, uint32_t b) noexcept {
	return static_cast<int32_t>(a - b) < 0;
}

constexpr bool FrameWithin(uint32_t now, uint32_t then, uint32_t age) noexcept {
	return static_cast<int32_t>(now - then) <= static_cast<int32_t>(age);
}

constexpr uint32_t FrameAge(uint32_t now, uint32_t then) noexcept {
	const auto diff = static_cast<int32_t>(now - then);
	return diff <= 0 ? 0u : static_cast<uint32_t>(diff);
}

vk::Result TryCreateLayout(vk::Device device, uint32_t capacity, vk::DescriptorSetLayout& layout) {
	const std::array<vk::DescriptorBindingFlags, 2> binding_flags {
	    vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind |
	        vk::DescriptorBindingFlagBits::eUpdateUnusedWhilePending,
	    vk::DescriptorBindingFlags {}};
	vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info {};
	flags_info.bindingCount  = static_cast<uint32_t>(binding_flags.size());
	flags_info.pBindingFlags = binding_flags.data();
	const std::array<vk::DescriptorSetLayoutBinding, 2> bindings {
	    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, capacity,
	                                    vk::ShaderStageFlagBits::eAll, nullptr},
	    vk::DescriptorSetLayoutBinding {IR::ImageHeapReadsBinding, vk::DescriptorType::eStorageBuffer, 1u,
	                                    vk::ShaderStageFlagBits::eAll, nullptr}};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.pNext        = &flags_info;
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool;
	layout_info.bindingCount = static_cast<uint32_t>(bindings.size());
	layout_info.pBindings    = bindings.data();
	return device.createDescriptorSetLayout(&layout_info, nullptr, &layout);
}

void Widen(size_t& begin, size_t& end, size_t first, size_t last) {
	const bool empty = begin == end;
	begin            = empty ? first : std::min(begin, first);
	end              = empty ? last : std::max(end, last);
}

uint64_t Probes(uint64_t size, uint64_t first, uint64_t step) {
	return size >= first + 4u ? (size - first - 4u) / step + 1u : 0u;
}

size_t CountUnique(std::vector<Slots::KeyWordArray>& keys) {
	std::ranges::sort(keys);
	return static_cast<size_t>(std::ranges::unique(keys).begin() - keys.begin());
}

std::unique_ptr<Buffer> SlotBuffer(RenderContext& context, uint64_t size) {
	return std::make_unique<Buffer>(
	    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc |
	        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
	    std::bit_ceil(size + 4u));
}

IR::ImageResource ResolutionProfile(const IR::ImageResource& root, bool skip_degamma, bool depth_compare) {
	auto resolved                       = root;
	resolved.source                     = 0;
	resolved.descriptor_index           = UINT32_MAX;
	resolved.first_use_pc               = 0;
	resolved.indirect_root              = IR::ImageResource::NoIndirectImage;
	resolved.indirect_mapping_offset    = 0;
	resolved.indirect_search_iterations = 0;
	resolved.indirect_resources.clear();
	resolved.table                      = IR::ImageResource::NoImageTable;
	resolved.table_capacity             = 0;
	resolved.table_mapping_offset       = 0;
	resolved.table_entry_mask           = 0;
	resolved.table_descriptor_base      = UINT32_MAX;
	resolved.paired_view                = IR::ImageResource::NoIndirectImage;
	resolved.mip_mode                   = IR::ImageMipMode::None;
	resolved.unfiltered_access_only     = false;
	resolved.sample_access_only         = false;
	resolved.numeric_class              = Prospero::TextureNumericClass::Unsupported;
	resolved.cube                       = false;
	resolved.skip_degamma               = skip_degamma;
	resolved.depth_compare              = depth_compare;
	switch (resolved.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			resolved.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			resolved.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
			break;
		default: break;
	}
	return resolved;
}

template <typename Range>
void MergeRanges(std::vector<Range>& ranges, std::vector<Range>& merged, uint64_t count) {
	std::ranges::sort(ranges, {}, &Range::begin);
	merged.clear();
	for (const auto& range: ranges) {
		const auto end = static_cast<uint32_t>(std::min<uint64_t>(range.end, count));
		if (range.begin >= end) continue;
		if (!merged.empty() && range.begin <= merged.back().end) {
			merged.back().end = std::max(merged.back().end, end);
		} else {
			merged.push_back({range.begin, end});
		}
	}
}

std::unique_ptr<Buffer> HostBuffer(RenderContext& context, uint64_t size) {
	return std::make_unique<Buffer>(
	    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0,
	    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer |
	        vk::BufferUsageFlagBits::eShaderDeviceAddress,
	    size);
}

bool SlotCheckRequested() {
	const char* value = std::getenv("KYTY_IMAGE_HEAP_SLOT_CHECK");
	return value != nullptr && value[0] == '1';
}

template <typename Native>
void GlobalBarrier(const Native& native, vk::PipelineStageFlags source, vk::AccessFlags source_access,
                   vk::PipelineStageFlags destination, vk::AccessFlags destination_access) {
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = source_access;
	barrier.dstAccessMask = destination_access;
	native.pipelineBarrier(source, destination, {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

constexpr auto AnyAccess = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

bool RangeOverlapsAny(const GuestRange& range, std::span<const GuestRange> changes) {
	if (range.size == 0 || changes.empty()) return false;
	for (const auto& change: changes) {
		if (change.size != 0 && ImageRangeOverlaps(range, change)) return true;
	}
	return false;
}

uint64_t CpuEpochOfRanges(const BufferCache& buffers, const GuestRange& data, const GuestRange& metadata) {
	uint64_t epoch = data.size != 0 ? buffers.CpuDirtyEpoch(data.address, data.size) : 0;
	if (metadata.size != 0) epoch += buffers.CpuDirtyEpoch(metadata.address, metadata.size);
	return epoch;
}

template <typename T>
void EraseSortedIndices(std::vector<T>& items, std::span<const size_t> remove) {
	if (remove.empty()) return;
	size_t dst    = remove.front();
	size_t cursor = 0;
	for (size_t src = dst; src < items.size(); ++src) {
		while (cursor < remove.size() && remove[cursor] < src) ++cursor;
		if (cursor < remove.size() && remove[cursor] == src) continue;
		if (dst != src) items[dst] = std::move(items[src]);
		++dst;
	}
	items.resize(dst);
}

}

size_t ImageHeap::KeyHash::operator()(const Key& key) const noexcept {
	return XXH3_64bits_withSeed(key.value.dwords.data(), sizeof(key.value.dwords), key.profile);
}

uint32_t ImageHeap::DirectoryBucketsForCapacity(uint32_t capacity) noexcept {
	return Slots::DirectoryBucketsForCapacity(capacity);
}

uint64_t ImageHeap::EstimatedHeapDeviceBytes(uint32_t capacity) noexcept {
	return Slots::EstimatedHeapDeviceBytes(capacity);
}

ImageHeap::Budget ImageHeap::PlanBudget(uint32_t device_limit, uint64_t local_memory_budget,
                                        uint32_t max_capacity) noexcept {
	return Slots::PlanHeapBudget(device_limit, local_memory_budget, max_capacity);
}

std::atomic<uint8_t>  ImageHeap::s_test_fail_stage {0u};
std::atomic<uint32_t> ImageHeap::s_test_fail_above {0u};

ImageHeap::Budget ImageHeap::PlanBudget(const GraphicContext& graphics, uint32_t max_capacity) {
	vk::PhysicalDeviceVulkan12Properties limits {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &limits;
	graphics.physical_device.getProperties2(&properties);
	vk::PhysicalDeviceVulkan12Features features12 {};
	vk::PhysicalDeviceFeatures2        features {};
	features.pNext = &features12;
	graphics.physical_device.getFeatures2(&features);
	const uint32_t device_limit = Slots::DeviceDescriptorLimit({
	    .max_set_update_after_bind_sampled_images       = limits.maxDescriptorSetUpdateAfterBindSampledImages,
	    .max_per_stage_update_after_bind_sampled_images = limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	    .max_per_stage_update_after_bind_resources      = limits.maxPerStageUpdateAfterBindResources,
	    .max_update_after_bind_descriptors_in_all_pools = limits.maxUpdateAfterBindDescriptorsInAllPools,
	    .sampled_image_update_after_bind                = graphics.image_heap_descriptor_indexing &&
	                                       features12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE,
	    .partially_bound                                = graphics.image_heap_descriptor_indexing &&
	                                       features12.descriptorBindingPartiallyBound == VK_TRUE,
	    .update_unused_while_pending                    = graphics.image_heap_descriptor_indexing &&
	                                       features12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE,
	});
	return PlanBudget(device_limit, std::numeric_limits<uint64_t>::max(), max_capacity);
}

uint32_t ImageHeap::LayoutCapacity(const GraphicContext& graphics) {
	return PlanBudget(graphics, Slots::HeapCapacity).effective_capacity;
}

ImageHeap::ImageHeap(RenderContext& context): m_context(context), m_check(SlotCheckRequested()) {
	auto&          graphics = context.GetGraphics();
	const uint32_t max_cap  = graphics.image_heap_capacity != 0u ? graphics.image_heap_capacity
	                                                             : Slots::HeapCapacity;
	m_budget = PlanBudget(graphics, max_cap);
	EXIT_NOT_IMPLEMENTED(m_budget.effective_capacity < IR::MinImageHeapCapacity);

	const auto     fail_stage = static_cast<TestFailureStage>(s_test_fail_stage.load(std::memory_order_relaxed));
	const uint32_t fail_above = s_test_fail_above.load(std::memory_order_relaxed);
	uint32_t       capacity   = m_budget.effective_capacity;
	while (true) {
		vk::DescriptorSetLayout layout = nullptr;
		vk::DescriptorPool      pool   = nullptr;
		vk::DescriptorSet       set    = nullptr;
		auto                    result =
		    fail_stage == TestFailureStage::Layout && capacity > fail_above
		        ? vk::Result::eErrorOutOfDeviceMemory
		        : TryCreateLayout(graphics.device, capacity, layout);
		if (result == vk::Result::eSuccess) {
			if (fail_stage == TestFailureStage::Pool && capacity > fail_above) {
				result = vk::Result::eErrorOutOfDeviceMemory;
			} else {
				const std::array<vk::DescriptorPoolSize, 2> pool_sizes {
				    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, capacity},
				    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 1u}};
				vk::DescriptorPoolCreateInfo pool_info {};
				pool_info.flags         = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
				pool_info.maxSets       = 1;
				pool_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
				pool_info.pPoolSizes    = pool_sizes.data();
				result                  = MemoryTelemetry::Create(graphics.device, pool_info, pool);
			}
		}
		if (result == vk::Result::eSuccess) {
			if (fail_stage == TestFailureStage::Set && capacity > fail_above) {
				result = vk::Result::eErrorOutOfPoolMemory;
			} else {
				vk::DescriptorSetAllocateInfo allocate {};
				allocate.descriptorPool     = pool;
				allocate.descriptorSetCount = 1;
				allocate.pSetLayouts        = &layout;
				result                      = graphics.device.allocateDescriptorSets(&allocate, &set);
			}
		}
		if (result == vk::Result::eSuccess) {
			m_layout   = layout;
			m_pool     = pool;
			m_set      = set;
			m_capacity = capacity;
			break;
		}
		if (pool) MemoryTelemetry::Destroy(graphics.device, pool);
		if (layout) graphics.device.destroyDescriptorSetLayout(layout, nullptr);
		EXIT_IF(!IsRecoverablePoolError(result) || capacity <= IR::MinImageHeapCapacity);
		++m_heap_stats.pool_fallbacks;
		capacity >>= 1u;
	}

	m_budget.effective_capacity   = m_capacity;
	m_budget.directory_buckets    = DirectoryBucketsForCapacity(m_capacity);
	m_budget.estimated_heap_bytes = EstimatedHeapDeviceBytes(m_capacity);
	m_slots_kept_from_tables      = m_capacity / 8u;
	m_slots_kept_for_lists        = m_capacity / 64u;
	m_stamp_bytes                 = uint64_t {m_capacity} * sizeof(uint32_t);
	m_reads_bytes                 = uint64_t {m_capacity} / 8u;
	m_directory                   = Slots::Directory(m_budget.directory_buckets);
	graphics.image_heap_layout    = m_layout;
	graphics.image_heap_capacity  = m_capacity;

	m_elements.emplace_back();
	m_elements.front().freed = true;
	m_uses.emplace_back();
	m_heap_stats.peak_occupied = 1u;
	m_writes.push_back({0u, {nullptr, nullptr, vk::ImageLayout::eShaderReadOnlyOptimal}});
	WriteDescriptors();
	m_epoch = std::chrono::steady_clock::now();
	m_read_stamps.Resize(m_capacity);
	m_reads = std::make_unique<Buffer>(graphics, context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	                                   vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc |
	                                       vk::BufferUsageFlagBits::eStorageBuffer,
	                                   m_reads_bytes);
	const vk::DescriptorBufferInfo reads {m_reads->Handle(), 0, m_reads_bytes};
	vk::WriteDescriptorSet         write {};
	write.dstSet          = m_set;
	write.dstBinding      = IR::ImageHeapReadsBinding;
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &reads;
	graphics.device.updateDescriptorSets(1, &write, 0, nullptr);
}

vk::DescriptorSetLayout ImageHeap::CreateLayout(const GraphicContext& graphics) {
	return CreateLayout(graphics.device, LayoutCapacity(graphics));
}

vk::DescriptorSetLayout ImageHeap::CreateLayout(vk::Device device, uint32_t capacity) {
	vk::DescriptorSetLayout layout = nullptr;
	EXIT_IF(TryCreateLayout(device, capacity, layout) != vk::Result::eSuccess);
	return layout;
}

ImageHeap::~ImageHeap() {
	auto& graphics               = m_context.GetGraphics();
	graphics.image_heap_layout   = nullptr;
	graphics.image_heap_capacity = 0;
	if (m_fill_pipeline) MemoryTelemetry::Destroy(graphics.device, m_fill_pipeline);
	if (m_fill_layout) graphics.device.destroyPipelineLayout(m_fill_layout, nullptr);
	MemoryTelemetry::Destroy(graphics.device, m_pool);
	graphics.device.destroyDescriptorSetLayout(m_layout, nullptr);
}

void ImageHeap::BeginDraw() {
	++m_draw;
	if (!m_repends.empty()) FlushRepends();
	m_have_fallback = false;
	m_active.clear();
	m_active_lists.clear();
	m_context.GetBufferCache().BeginHeapDraw();
	ServiceMisses();
}

bool ImageHeap::Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) {
	KYTY_PROFILER_FUNCTION();
	const auto size = request.size & ~uint64_t {3};
	const auto* mirror = m_context.GetBufferCache().GetGuestMirror();
	if (!GuestRange {request.base, request.size}.Valid() || size / 4u > UINT32_MAX - 8u ||
	    request.first >= size || request.step / 4u > UINT32_MAX || request.root == nullptr ||
	    request.count == 0u || request.step == 0u ||
	    ((request.base | request.first | request.step) & 3u) != 0u) {
		return Declined(Decline::Range, request.base, request.size, request.first);
	}
	if (mirror == nullptr || !mirror->InOneWindow(request.base, request.size)) {
		return Declined(Decline::Window, request.base, request.size);
	}
	auto memory = std::ranges::find_if(
	    m_memories, [&](const auto& candidate) { return candidate->base == request.base; });
	if (memory != m_memories.end() && (*memory)->size != size && (*memory)->draw == m_draw) {
		return Declined(Decline::Resized, request.base, size, (*memory)->size);
	}
	if (memory == m_memories.end() || (*memory)->size != size) {
		if (!m_context.IsMapped(request.base, size)) return Declined(Decline::Unmapped, request.base, size);
		if (memory == m_memories.end()) {
			memory = std::ranges::find_if(m_memories, [&](const auto& candidate) {
				return candidate->size == size && candidate->idle != 0u &&
				       candidate->draw <= m_suspend_draw;
			});
		}
		if (memory == m_memories.end()) {
			std::scoped_lock lock {m_mutex};
			memory = m_memories.insert(m_memories.end(), std::make_unique<Memory>());
		}
		Resize(**memory, request.base, size);
		WatchTables();
	}
	(*memory)->draw    = m_draw;
	const auto profile = Profile(request.table ? TableProfile(*request.root) : IR::ImageHeapResource(*request.root, 0u),
	                             request.table, request.bounded, !request.table && !request.fixed_kinds.empty());
	const auto bytes   = (*memory)->size;
	const auto probes  = Probes(size, request.first, request.step);
	const auto limit   = request.count < probes ? request.count : UINT64_MAX;
	const auto first   = limit == UINT64_MAX ? request.first % request.step : request.first;
	auto&      shape   = FindShape(request.step, first, profile, request.fixed_kinds);
	auto&      views   = (*memory)->views;
	auto       view    = std::ranges::find_if(views, [&](const auto& candidate) {
		return &candidate->shape == &shape && candidate->limit == limit;
	});
	if (view == views.end()) {
		auto created = std::make_unique<View>(View {.memory = **memory,
		                                            .shape  = shape,
		                                            .limit  = limit,
		                                            .count  = std::min(limit, Probes(bytes, first, request.step))});
		view         = views.insert(views.end(), std::move(created));
	}
	auto& selected = **view;
	SyncMemory(selected.memory);
	if (m_admission_draw != m_draw) {
		AdvanceSweep();
		m_admission_draw = m_draw;
		TakeGpuWrites();
	}
	UpdateProbes(selected.memory);
	if (selected.full || !selected.pending.empty()) {
		Upload(selected.memory.base, selected.memory.base + selected.memory.size);
		UpdateProbes(selected.memory);
	}
	if (selected.overflowed && selected.capacity &&
	    (selected.overflow_epoch != m_capacity_epoch || selected.demand.required != 0u) &&
	    CouldFit(selected.demand, ReclaimSlots(ReserveFor(selected.shape.profile)))) {
		selected.discover     = true;
		selected.discover_all = true;
	}
	if (std::exchange(selected.discover, false)) Discover(selected);
	if (selected.overflowed) {
		UseFallback(selected.memory);
		return Declined(Decline::Overflow, request.base, size,
		                (uint64_t {selected.capacity} << 32u) | selected.demand.required);
	}
	if (selected.buffer == nullptr) {
		selected.buffer  = SlotBuffer(m_context, bytes);
		selected.full    = true;
		selected.clear   = true;
		selected.written = 0;
	}
	if (request.table && (shape.kinds.size() != 1u || !IR::ImageTableHeapExemplar(m_profiles[profile], shape.kinds[0]))) {
		UseFallback(selected.memory);
	}
	selected.arms = static_cast<uint32_t>(shape.kind_keys.size());
	if (std::ranges::find(m_active, &selected) == m_active.end()) m_active.push_back(&selected);
	result = {.slots      = selected.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(bytes / 4u),
	          .kinds      = shape.kinds};
	return true;
}

bool ImageHeap::NullSlots(IR::ImageHeapView& result) {
	if (m_null_slots == nullptr) {
		m_null_slots = SlotBuffer(m_context, sizeof(uint32_t));
		m_null_clear = true;
	}
	result = {.slots = m_null_slots->BufferDeviceAddress(), .slot_count = 1u, .kinds = {}};
	return true;
}

IR::ImageResource ImageHeap::TableProfile(const IR::ImageResource& root) {
	auto profile                       = root;
	profile.source                     = 0;
	profile.descriptor_index           = UINT32_MAX;
	profile.first_use_pc               = 0;
	profile.indirect_root              = IR::ImageResource::NoIndirectImage;
	profile.indirect_mapping_offset    = 0;
	profile.indirect_search_iterations = 0;
	profile.indirect_resources.clear();
	profile.table                      = IR::ImageResource::NoImageTable;
	profile.table_capacity             = 0;
	profile.table_mapping_offset       = 0;
	profile.table_entry_mask           = 0;
	profile.table_descriptor_base      = UINT32_MAX;
	profile.paired_view                = IR::ImageResource::NoIndirectImage;
	profile.mip_mode                   = IR::ImageMipMode::None;
	profile.unfiltered_access_only     = false;
	profile.sample_access_only         = false;
	return profile;
}

uint32_t ImageHeap::KeyProfileFor(uint32_t profile, const Slots::KeyWordArray& words) const {
	const auto& keys = m_key_profiles[profile];
	if (keys.skip_degamma == keys.base && keys.depth_compare == keys.base) {
		return keys.base;
	}
	const auto format = static_cast<Prospero::BufferFormat>((words[1] >> 20u) & 0x1ffu);
	if (keys.skip_degamma != keys.base && Prospero::IsSrgbFormat(format)) {
		return keys.skip_degamma;
	}
	if (keys.depth_compare != keys.base && FindGuestDepthFormatPolicy(format) != nullptr) {
		return keys.depth_compare;
	}
	return keys.base;
}

uint32_t ImageHeap::Profile(const IR::ImageResource& root, bool table, bool bounded, bool fixed) {
	for (uint32_t profile = 0; profile < m_profiles.size(); ++profile) {
		if (m_table_profiles[profile] == table && m_bounded_profiles[profile] == bounded &&
		    m_fixed_profiles[profile] == fixed && m_profiles[profile] == root) {
			return profile;
		}
	}
	m_profiles.push_back(root);
	m_table_profiles.push_back(table);
	m_bounded_profiles.push_back(bounded);
	m_fixed_profiles.push_back(fixed);
	const auto profile = static_cast<uint32_t>(m_profiles.size() - 1u);
	m_key_profiles.push_back({.base = profile, .skip_degamma = profile, .depth_compare = profile});
	if (fixed) {
		const auto shared       = Profile(root, table, bounded, false);
		m_key_profiles[profile] = m_key_profiles[shared];
		return profile;
	}
	const auto base_root = ResolutionProfile(root, false, false);
	const auto base      = (!table && !bounded && base_root == root) ? profile : Profile(base_root, false, false);
	uint32_t   skip_degamma = base;
	if (root.skip_degamma) {
		const auto degamma_root = ResolutionProfile(root, true, false);
		skip_degamma            = (!table && !bounded && degamma_root == root) ? profile : Profile(degamma_root, false, false);
	}
	uint32_t depth_compare = base;
	if (root.depth_compare) {
		const auto depth_root = ResolutionProfile(root, false, true);
		depth_compare         = (!table && !bounded && depth_root == root) ? profile : Profile(depth_root, false, false);
	}
	m_key_profiles[profile] = {.base = base, .skip_degamma = skip_degamma, .depth_compare = depth_compare};
	return profile;
}

ImageHeap::Shape& ImageHeap::FindShape(uint64_t step, uint64_t first, uint32_t profile, std::span<const uint32_t> fixed) {
	auto& shape = m_shapes[{.step = step, .first = first, .profile = profile, .fixed = {fixed.begin(), fixed.end()}}];
	if (shape == nullptr) {
		shape = std::make_unique<Shape>(Shape {.step    = step,
		                                       .first   = first,
		                                       .profile = profile,
		                                       .id      = static_cast<uint32_t>(m_shape_ids.size())});
		if (!fixed.empty()) {
			shape->kind_keys.assign(fixed.begin(), fixed.end());
			shape->kinds.assign(fixed.size(), DescriptorValue {.dword_count = 8u});
			shape->fixed = true;
		}
		m_shape_ids.push_back(shape.get());
	}
	return *shape;
}

ImageHeap::Shape& ImageHeap::ListShape(uint32_t profile, std::span<const uint32_t> fixed) {
	if (!fixed.empty()) {
		auto& shape = m_fixed_list_shapes[profile];
		if (shape == nullptr) {
			shape = std::make_unique<Shape>(Shape {.profile = profile});
			shape->kind_keys.assign(fixed.begin(), fixed.end());
			shape->kinds.assign(fixed.size(), DescriptorValue {.dword_count = 8u});
			shape->fixed = true;
		}
		return *shape;
	}
	auto& shape = m_list_shapes[profile];
	if (shape == nullptr) shape = std::make_unique<Shape>(Shape {.profile = profile});
	return *shape;
}

void ImageHeap::Discover(View& view) {
	const auto& memory    = view.memory;
	auto&       shape     = view.shape;
	const auto  key_words = m_profiles[shape.profile].r128 ? 4u : 8u;
	if (std::exchange(view.discover_all, false)) {
		view.found.assign(1u, {0u, static_cast<uint32_t>(view.count)});
		view.overflowed = false;
	}
	MergeRanges(view.found, m_ranges, view.count);
	view.found.clear();
	++m_stats.discoveries;
	if (!FitsFreeSlots(view)) {
		Refuse(view, Refusal::Capacity);
		return;
	}
	view.demand = {};
	const std::span<const uint32_t> words {memory.words};
	const auto                      first = shape.first / 4u;
	const auto                      step  = shape.step / 4u;
	Slots::KeyWordArray             last {};
	for (const auto& range: m_ranges) {
		m_stats.probes += range.end - range.begin;
		for (auto probe = range.begin; probe < range.end; ++probe) {
			const auto key = Slots::ReadKey(words, first + uint64_t {probe} * step, key_words);
			if (Slots::NullKey(key) || key == last) continue;
			uint32_t kind = 0;
			if (const auto refusal = AdmitKey(shape, key, kind); refusal != Refusal::None) {
				Refuse(view, refusal);
				return;
			}
			last = key;
		}
	}
}

ImageHeap::Refusal ImageHeap::AdmitKey(Shape& shape, const Slots::KeyWordArray& words, uint32_t& kind) {
	kind = 0;
	if (Slots::NullKey(words)) return Refusal::None;
	const auto& profile = m_profiles[shape.profile];
	const bool table = m_table_profiles[shape.profile];
	const Key key {.value = {.dwords = words, .dword_count = 8u}, .profile = KeyProfileFor(shape.profile, words)};
	const auto* known = m_directory.Find(key.value.dwords, shape.profile);
	const auto unviewable = [&] {
		auto probe = key.value;
		return IR::BoundedTableDropsImage(profile, key.value) && IR::ComputeHeapKind(profile, probe) == 0u;
	};
	const bool listed     = shape.fixed && (!m_bounded_profiles[shape.profile] || table
	                                            ? IR::ImageDescriptorIsNull(key.value)
	                                            : IR::BoundedTableDropsImage(profile, key.value));
	const bool foreign    = shape.fixed && !listed && !table && unviewable();
	const bool dropped    = listed || foreign;
	const auto unreadable = shape.fixed && !dropped ? Refusal::Arms : Refusal::None;
	if (auto& lines = foreign ? m_foreign_lines : m_unreadable_lines;
	    known == nullptr && (foreign || unreadable != Refusal::None) && lines < MaxUnreadableLines) {
		auto       probe = key.value;
		const auto typed = unreadable == Refusal::None ? 0u : IR::ComputeHeapKind(profile, probe);
		if (foreign || typed == 0u) {
			++lines;
			std::fprintf(stderr,
			             "[kyty-image-heap] fixed shape %u (dimension %u, r128 %d, bounded %d, depth compare %d) %s (format %u, "
			             "type %u, kind %u) T# %08x %08x %08x %08x %08x %08x %08x %08x\n",
			             shape.id, static_cast<uint32_t>(profile.dimension), profile.r128 ? 1 : 0,
			             m_bounded_profiles[shape.profile] ? 1 : 0, profile.depth_compare ? 1 : 0,
			             foreign ? "reads as null" : "cannot view", (words[1] >> 20u) & 0x1ffu, words[3] >> 28u, typed,
			             words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
		}
	}
	if (known != nullptr && (known->flags & Slots::NegativeFlag) != 0u) {
		return (known->flags & Slots::DeadFlag) != 0u ? Refusal::None : unreadable;
	}
	auto value = key.value;
	kind = known != nullptr ? known->value >> Slots::KindShift
	       : table         ? IR::ImageTableHeapKind(profile, value)
	       : shape.fixed   ? (dropped ? 0u : IR::ComputeHeapKind(profile, value))
	                       : IR::ImageHeapKind(profile, value);
	if (known != nullptr && kind != 0u) {
		const auto armed = std::ranges::find(shape.kind_keys, kind);
		if (armed != shape.kind_keys.end() &&
		    (!table || IR::ImageTableHeapExemplar(profile, shape.kinds[static_cast<size_t>(armed - shape.kind_keys.begin())]) ||
		     !IR::ImageTableHeapExemplar(profile, value))) {
			return Refusal::None;
		}
	}
	if (kind == 0u) {
		if (known == nullptr && unreadable != Refusal::None && Unseen(shape, words)) {
			kind = shape.kind_keys.front();
			return Refusal::None;
		}
		if (known == nullptr) (void)m_directory.Insert(key.value.dwords, shape.profile, 0u, Slots::NegativeFlag);
		return unreadable;
	}
	const auto index = Entry(key, kind, true, ReserveFor(shape.profile), table);
	if (index == 0u || !m_elements[index].table || m_elements[index].freed) return Refusal::Capacity;
	m_elements[index].born = m_frame;
	if (!PublishProfile(index, shape.profile)) return Refusal::Capacity;
	uint32_t arm = 0;
	return Arm(shape, kind, key.value, Slots::MaxArms, arm) ? Refusal::None : Refusal::Arms;
}

void ImageHeap::ReportOccupancy() {
	std::vector<uint32_t> counts(m_profiles.size(), 0u);
	for (uint32_t index = 1; index < m_elements.size(); ++index) {
		const auto& element = m_elements[index];
		if (!element.freed && element.key.profile < counts.size()) ++counts[element.key.profile];
	}
	for (uint32_t profile = 0; profile < counts.size(); ++profile) {
		if (counts[profile] < 256u) continue;
		const auto& root = m_profiles[profile];
		std::fprintf(stderr,
		             "[kyty-image-heap] %u slots under key profile %u (table %d, dimension %u, numeric %u, mip mode %u, mip "
		             "count %u, swizzle 0x%x, conversion %u, depth compare %d, skip degamma %d, cube %d, r128 %d)\n",
		             counts[profile], profile, m_table_profiles[profile] ? 1 : 0, static_cast<uint32_t>(root.dimension),
		             static_cast<uint32_t>(root.numeric_class), static_cast<uint32_t>(root.mip_mode), root.mip_count,
		             root.shader_swizzle, static_cast<uint32_t>(root.conversion_format), root.depth_compare ? 1 : 0,
		             root.skip_degamma ? 1 : 0, root.cube ? 1 : 0, root.r128 ? 1 : 0);
	}
}

void ImageHeap::Refuse(View& view, Refusal refusal) {
	if (refusal == Refusal::Capacity && !std::exchange(m_occupancy_reported, true)) ReportOccupancy();
	if (refusal == Refusal::Capacity && view.demand.required == 0u) {
		view.demand = {m_insertions, FreeSlots(ReserveFor(view.shape.profile)) + 1u};
	}
	if (!view.overflowed) ++m_stats.overflows;
	view.overflowed     = true;
	view.full           = true;
	view.capacity       = refusal == Refusal::Capacity;
	view.overflow_epoch = m_capacity_epoch;
	view.found.clear();
}

bool ImageHeap::Unseen(const Shape& shape, const Slots::KeyWordArray& words) {
	const auto profile = shape.profile;
	if (shape.kind_keys.empty()) return false;
	if (m_unseen.size() <= profile) m_unseen.resize(m_profiles.size());
	auto& unseen = m_unseen[profile];
	if (unseen.read) return false;
	if (unseen.index == 0u) {
		const auto index = Allocate(0u);
		if (index == 0u) return false;
		auto& element = m_elements[index];
		element.refs  = 1u;
		element.born  = m_frame;
		m_writes.push_back({index, {nullptr, nullptr, vk::ImageLayout::eGeneral}});
		unseen.index = index;
		m_unseen_profiles.emplace(index, profile);
	}
	const auto value = unseen.index | shape.kind_keys.front() << Slots::KindShift;
	if (!m_directory.Insert(words, profile, value, 0u)) {
		if (!m_dead.empty() || m_directory.Negative() != 0u) PurgeDirectory(true);
		if (!m_directory.Insert(words, profile, value, 0u)) {
			if (m_unseen[profile].keys.empty()) {
				if (const auto index = std::exchange(m_unseen[profile].index, 0u); index != 0u) {
					m_unseen_profiles.erase(index);
					Release(index);
				}
			}
			return false;
		}
	}
	m_unseen[profile].keys.push_back(words);
	++m_unseen_keys;
	return true;
}

void ImageHeap::SeeUnviewable(uint32_t profile) {
	auto& unseen = m_unseen[profile];
	if (unseen.read) return;
	unseen.read = true;
	std::fprintf(stderr,
	             "[kyty-image-heap] a shader read one of the %zu textures of heap profile %u that its fixed arms cannot "
	             "view: tables holding them take the exact path from now on\n",
	             unseen.keys.size(), profile);
	for (const auto& words: unseen.keys) (void)m_directory.Erase(words, profile);
	m_unseen_keys -= unseen.keys.size();
	unseen.keys.clear();
	unseen.keys.shrink_to_fit();
	if (const auto index = std::exchange(unseen.index, 0u); index != 0u) {
		m_unseen_profiles.erase(index);
		Release(index);
	}
	Invalidate(profile);
}

void ImageHeap::AdmitLate(const Slots::Miss& miss) {
	if (miss.shape >= m_shape_ids.size()) return;
	auto& shape = *m_shape_ids[miss.shape];
	if (shape.profile != miss.profile) return;
	uint32_t   kind    = 0;
	const auto refusal = AdmitKey(shape, miss.words, kind);
	if (kind == 0u && refusal == Refusal::None) {
		++m_stats.null_misses;
		return;
	}
	++m_stats.late;
	for (const auto& memory: m_memories) {
		if (miss.guest < memory->base || miss.guest - memory->base >= memory->size) continue;
		const auto offset = miss.guest - memory->base;
		for (const auto& view: memory->views) {
			if (&view->shape != &shape || offset < shape.first || (offset - shape.first) % shape.step != 0 ||
			    (offset - shape.first) / shape.step >= view->count) continue;
			const auto probe = static_cast<uint32_t>((offset - shape.first) / shape.step);
			if (refusal != Refusal::None) {
				Refuse(*view, refusal);
			} else if (!view->full) {
				view->pending.push_back({probe, probe + 1u});
			}
		}
	}
}

uint32_t ImageHeap::InternList(Shape& shape, uint32_t kind, const Key& key) {
	const auto index = Entry(key, kind, false, 0u, m_table_profiles[shape.profile]);
	if (index == 0u) return 0u;
	uint32_t   arm   = 0;
	(void)Arm(shape, kind, key.value, UINT32_MAX, arm);
	++m_elements[index].refs;
	return arm << IR::ImageHeapKindShift | index;
}

uint32_t ImageHeap::Entry(const Key& key, uint32_t kind, bool table, uint32_t reserve, bool speculative) {
	auto [found, inserted] = m_index.try_emplace(key, 0u);
	if (inserted) {
		const auto index = Allocate(reserve);
		if (index == 0u) {
			m_index.erase(found);
			m_sweep_frame = std::min(m_sweep_frame, m_frame);
			return 0u;
		}
		++m_insertions;
		found->second = index;
		auto& element = m_elements[index];
		element.key         = key;
		element.kind        = kind;
		element.born        = m_frame;
		element.speculative = speculative;
		m_pending.push_back(index);
	} else {
		auto& element = m_elements[found->second];
		if (element.speculative && !speculative) {
			element.speculative = false;
			if (!element.image && !element.parked &&
			    std::ranges::find(m_pending, found->second) == m_pending.end()) {
				m_pending.push_back(found->second);
			}
		}
	}
	const auto index   = found->second;
	auto&      element = m_elements[index];
	if (table) element.table = true;
	return index;
}

bool ImageHeap::Arm(Shape& shape, uint32_t kind, const DescriptorValue& value, uint32_t limit,
                    uint32_t& arm) {
	arm = static_cast<uint32_t>(std::ranges::find(shape.kind_keys, kind) - shape.kind_keys.begin());
	if (arm == shape.kind_keys.size()) {
		if (arm >= limit || shape.fixed) return false;
		shape.kind_keys.push_back(kind);
		shape.kinds.push_back(value);
	} else if (m_table_profiles[shape.profile] &&
	           !IR::ImageTableHeapExemplar(m_profiles[shape.profile], shape.kinds[arm]) &&
	           IR::ImageTableHeapExemplar(m_profiles[shape.profile], value)) {
		shape.kinds[arm] = value;
	}
	return true;
}

bool ImageHeap::PublishProfile(uint32_t index, uint32_t profile) {
	auto& element = m_elements[index];
	if (element.freed || !element.table) return false;
	if (!element.hashed && !element.table_profiles.empty()) Hash(index);
	if (m_elements[index].freed || !m_elements[index].table) return false;
	if (std::ranges::find(m_elements[index].table_profiles, profile) != m_elements[index].table_profiles.end()) {
		return m_elements[index].hashed;
	}
	const auto insert = [&] {
		const auto& current = m_elements[index];
		return m_directory.Insert(current.key.value.dwords, profile, index | current.kind << Slots::KindShift, 0u);
	};
	if (!insert()) {
		if (!m_dead.empty() || m_directory.Negative() != 0u) PurgeDirectory(true);
		if (m_elements[index].freed || !insert()) {
			if (!m_elements[index].freed && m_elements[index].table_profiles.empty()) {
				m_elements[index].table = false;
				Settle(index);
			}
			return false;
		}
	}
	auto& current = m_elements[index];
	current.table = true;
	current.table_profiles.push_back(profile);
	current.hashed = true;
	return true;
}

void ImageHeap::Hash(uint32_t index) {
	auto& element = m_elements[index];
	if (element.hashed) return;
	const auto profiles = std::move(element.table_profiles);
	element.table_profiles.clear();
	++element.refs;
	for (const auto profile: profiles) {
		m_elements[index].table = true;
		if (!PublishProfile(index, profile)) Invalidate(profile);
	}
	auto& current = m_elements[index];
	--current.refs;
	if (!current.table_profiles.empty()) {
		current.table  = true;
		current.hashed = true;
		return;
	}
	current.table = false;
	Settle(index);
}

void ImageHeap::Settle(uint32_t index) {
	const auto& element = m_elements[index];
	if (element.freed || element.table || element.refs != 0u) return;
	Forget(index);
	Free(index);
}

void ImageHeap::Forget(uint32_t index) {
	auto& element = m_elements[index];
	if (element.state == State::Live) element.state = State::Stale;
	if (const auto found = m_index.find(element.key);
	    found != m_index.end() && found->second == index) {
		m_index.erase(found);
	}
}

void ImageHeap::UnpinImage(uint32_t index) {
	const auto& element = m_elements[index];
	if (!element.image) return;
	const auto found = m_by_serial.find(element.serial);
	if (found != m_by_serial.end()) {
		std::erase(found->second, index);
		if (found->second.empty()) m_by_serial.erase(found);
	}
	auto& textures = m_context.GetTextureCache();
	if (auto* image = textures.m_slot_images.try_get(element.image);
	    image != nullptr && image->serial == element.serial) {
		if (image->heap_refs.fetch_sub(1u, std::memory_order_relaxed) == 1u &&
		    m_held_filter.Overlaps(image->info.data)) {
			m_held_dirty = true;
		}
		image->tick_accessed_last = textures.m_gc_tick;
	}
}

void ImageHeap::Free(uint32_t index) {
	if (m_elements[index].freed) return;
	UnpinImage(index);
	m_elements[index].freed = true;
	if (m_elements[index].dcc_settled) m_dcc_settled_dirty = true;
	if (m_elements[index].dcc_watched) m_dcc_watched_dirty = true;
	m_capacity_changed      = true;
	m_released.push_back(index);
}

void ImageHeap::Invalidate(uint32_t profile) {
	for (const auto& memory: m_memories) {
		for (const auto& view: memory->views) {
			if (view->shape.profile == profile) {
				view->full         = true;
				view->discover     = true;
				view->discover_all = true;
			}
		}
	}
}

bool ImageHeap::SelectTableListVictims(const ListKey& keep, size_t slots, std::vector<ListKey>& victims) {
	constexpr size_t MaxTableListSlots = 4u * 1024u * 1024u;
	if (const auto held = m_lists.find(keep); held != m_lists.end()) {
		slots = std::max(slots, held->second.slots.capacity());
	}
	if (slots > MaxTableListSlots) return false;

	const auto table_list = [&](const auto& item) {
		return item.first != keep && item.second.shape != nullptr && m_table_profiles[item.second.shape->profile];
	};
	size_t total = slots;
	size_t active = slots;
	for (const auto& item: m_lists) {
		if (!table_list(item)) continue;
		const auto& list = item.second;
		total += list.slots.capacity();
		if (list.draw == m_draw) active += list.slots.capacity();
	}
	if (total <= MaxTableListSlots) return true;
	if (active > MaxTableListSlots) return false;

	std::vector<decltype(m_lists)::iterator> candidates;
	for (auto it = m_lists.begin(); it != m_lists.end(); ++it) {
		if (table_list(*it) && it->second.draw != m_draw) candidates.push_back(it);
	}
	std::ranges::sort(candidates, {}, [](auto it) { return it->second.draw; });
	for (const auto it: candidates) {
		victims.push_back(it->first);
		total -= it->second.slots.capacity();
		if (total <= MaxTableListSlots) return true;
	}
	return false;
}

bool ImageHeap::AcquireList(const IR::ImageHeapList& list, IR::ImageHeapView& result) {
	KYTY_PROFILER_FUNCTION();
	if (list.root == nullptr) {
		return Declined(Decline::ListRoot, 0u, 0u);
	}
	const auto* table = list.table;
	size_t      first = 1, step = 1, count = list.values.size();
	if (table != nullptr) {
		if ((table->offset & 31u) != 0 || table->mapping.empty() || table->mapping[0] != table->mapping.size() - 1u) {
			return Declined(Decline::ListTable, table->offset, table->mapping.size());
		}
		first = table->offset / 4u;
		step  = 8;
		count = table->mapping[0];
		if (count == 0 || count > IR::ImageTableEntryLimit ||
		    std::ranges::any_of(std::span(table->mapping).subspan(1),
		                        [&](uint32_t index) { return index >= table->slots.size(); })) {
			return Declined(Decline::ListTable, table->offset, count);
		}
	}
	const auto profile = Profile(table != nullptr ? TableProfile(*list.root) : IR::ImageHeapResource(*list.root, 0u),
	                             table != nullptr, false, table == nullptr && !list.fixed_kinds.empty());
	auto&      shape   = ListShape(profile, table != nullptr ? std::span<const uint32_t> {} : list.fixed_kinds);
	if (shape.fixed && !std::ranges::equal(shape.kind_keys, list.fixed_kinds)) {
		return Declined(Decline::ListShape, profile, list.fixed_kinds.size(), shape.kind_keys.size());
	}
	const ListKey key {list.owner, list.resource};
	const auto    slots = first + (count == 0 ? 0 : (count - 1u) * step + 1u) + 1u;
	std::vector<ListKey> victims;
	if (table != nullptr && !SelectTableListVictims(key, slots, victims)) {
		return Declined(Decline::ListVictims, 0u, slots);
	}
	m_scratch.assign(slots, 0u);
	bool       complete = true;
	const auto touched  = shape.fixed ? ReadStamp(std::chrono::steady_clock::now()) : 0u;
	bool       unparked = false;
	for (size_t index = 0; index < count; ++index) {
		auto       value = table != nullptr ? table->slots[table->mapping[index + 1u]] : list.values[index];
		const auto kind  = table != nullptr ? IR::ImageTableHeapKind(m_profiles[profile], value)
		                   : shape.fixed    ? IR::ComputeHeapKind(m_profiles[profile], value)
		                                    : IR::ImageHeapKind(m_profiles[profile], value);
		if (kind == 0u || (shape.fixed && std::ranges::find(shape.kind_keys, kind) == shape.kind_keys.end())) continue;
		const Key element_key {.value = value, .profile = KeyProfileFor(profile, value.dwords)};
		if (shape.fixed) {
			if (const auto found = m_index.find(element_key); found != m_index.end() && m_elements[found->second].parked) {
				m_elements[found->second].parked = false;
				++m_read_stats.unparked;
				Mark(found->second, State::Stale);
				unparked = true;
			}
		}
		const auto element = InternList(shape, kind, element_key);
		if ((table != nullptr || shape.fixed) && element == 0u) {
			complete = false;
			break;
		}
		if (shape.fixed && (element & ElementMask) != 0u) {
			auto& held_element = m_elements[element & ElementMask];
			held_element.since = std::max(held_element.since, touched);
		}
		m_scratch[first + index * step] = element;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	for (const auto& victim_key: victims) {
		const auto found = m_lists.find(victim_key);
		auto& victim = found->second;
		for (size_t slot = 0; slot < victim.slots.size(); ++slot) Assign(victim, slot, 0u);
		if (victim.buffer != nullptr && scheduler.Active()) {
			scheduler.DeferOperation([buffer = std::move(victim.buffer)] {});
		}
		m_lists.erase(found);
	}
	if (!complete) {
		for (const auto pending: m_scratch) Release(pending);
		return Declined(Decline::ListSlots, 0u, slots, FreeSlots(0u));
	}
	auto& held = m_lists[key];
	held.shape = &shape;
	held.draw  = m_draw;
	for (auto slot = slots - 1u; slot < held.slots.size(); ++slot) Assign(held, slot, 0u);
	const auto previous = held.slots.size();
	if (table != nullptr) {
		held.slots.reserve(slots);
		held.uses.reserve(slots);
	}
	held.slots.resize(slots, 0u);
	held.uses.resize(slots);
	if (previous < slots) Widen(held.dirty_begin, held.dirty_end, previous, slots);
	held.dirty_end   = std::min(held.dirty_end, slots);
	held.dirty_begin = std::min(held.dirty_begin, held.dirty_end);
	for (size_t slot = 0; slot < m_scratch.size(); ++slot) Assign(held, slot, m_scratch[slot]);
	if (held.buffer == nullptr || slots * sizeof(uint32_t) > held.buffer->Size()) {
		if (held.buffer != nullptr && scheduler.Active()) {
			scheduler.DeferOperation([buffer = std::move(held.buffer)] {});
		}
		held.buffer = SlotBuffer(m_context, (slots - 1u) * sizeof(uint32_t));
		Widen(held.dirty_begin, held.dirty_end, 0u, slots);
	}
	if (std::ranges::find(m_active_lists, &held) == m_active_lists.end()) {
		m_active_lists.push_back(&held);
	}
	result = {.slots      = held.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(slots - 1u),
	          .kinds      = shape.kinds};
	if (unparked) Repoint();
	return true;
}

void ImageHeap::Assign(List& list, size_t slot, uint32_t entry) {
	const auto previous = std::exchange(list.slots[slot], entry);
	if (previous != entry) {
		Unlink(list, slot, previous);
		Link(list, slot, entry);
	}
	Release(previous);
	if (previous != entry) Widen(list.dirty_begin, list.dirty_end, slot, slot + 1u);
}

void ImageHeap::Link(List& list, size_t slot, uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u) return;
	auto& element_uses = m_uses[index];
	list.uses[slot]    = static_cast<uint32_t>(element_uses.size());
	element_uses.push_back({.list = &list, .slot = static_cast<uint32_t>(slot)});
}

void ImageHeap::Unlink(List& list, size_t slot, uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u) return;
	auto&      element_uses = m_uses[index];
	const auto position     = list.uses[slot];
	const auto moved        = element_uses.back();
	element_uses[position]  = moved;
	moved.list->uses[moved.slot] = position;
	element_uses.pop_back();
}

void ImageHeap::UploadLists(CommandBuffer& buffer) {
	m_list_copies.clear();
	for (auto* list: m_active_lists) {
		if (list->dirty_begin == list->dirty_end) continue;
		const auto words = std::span(list->slots).subspan(list->dirty_begin, list->dirty_end - list->dirty_begin);
		const auto [source, offset] = m_context.GetBufferCache().UploadHeapData(
		    words.size_bytes(), [&](uint8_t* mapped, uint64_t) {
			    std::memcpy(mapped, words.data(), words.size_bytes());
		    });
		m_list_copies.push_back({.source      = source->Handle(),
		                         .destination = list->buffer->Handle(),
		                         .copy        = {offset, list->dirty_begin * sizeof(uint32_t), words.size_bytes()}});
		list->dirty_begin = list->dirty_end = 0;
	}
	if (m_list_copies.empty()) return;
	buffer.EndRendering();
	const auto native = buffer.Handle();
	GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess, vk::PipelineStageFlagBits::eTransfer,
	              vk::AccessFlagBits::eTransferWrite);
	for (const auto& upload: m_list_copies) native.copyBuffer(upload.source, upload.destination, 1, &upload.copy);
	GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
	              vk::PipelineStageFlagBits::eAllCommands, AnyAccess);
}

void ImageHeap::Release(uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u || --m_elements[index].refs != 0u) return;
	Settle(index);
}

void ImageHeap::Retire() {
	if (m_released.empty()) return;
	const auto released = [&](uint32_t index) { return m_elements[index].freed; };
	if (std::erase_if(m_held, [&](const Discovery& entry) { return released(entry.index); }) != 0u) {
		RebuildHeldBounds();
	}
	std::erase_if(m_dcc_active, [&](const DccEntry& entry) { return released(entry.last.index); });
	if (std::erase_if(m_dcc_settled, [&](const DccEntry& entry) {
		    if (!released(entry.last.index)) return false;
		    m_elements[entry.last.index].dcc_settled = false;
		    return true;
	    }) != 0u) {
		m_dcc_settled_dirty = true;
		RebuildDccSettledBounds();
	}
	if (std::erase_if(m_dcc_watched, [&](const DccEntry& entry) {
		    if (!released(entry.last.index)) return false;
		    m_elements[entry.last.index].dcc_watched = false;
		    return true;
	    }) != 0u) {
		m_dcc_watched_dirty = true;
		RebuildDccWatchedBounds();
	}
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	for (const auto index: m_released) {
		if (m_retired.empty() || tick >= m_retired.back().first) {
			m_retired.emplace_back(tick, index);
		} else {
			const auto pos = std::ranges::upper_bound(m_retired, tick, {}, &std::pair<uint64_t, uint32_t>::first);
			m_retired.emplace(pos, tick, index);
		}
	}
	m_released.clear();
}

void ImageHeap::Mark(uint32_t index, State state) {
	auto& element = m_elements[index];
	element.state = state;
	if (element.dcc_settled) m_dcc_settled_dirty = true;
	if (element.dcc_watched) m_dcc_watched_dirty = true;
	if (!m_uses[index].empty()) m_marked.push_back(index);
	if (const auto found = m_index.find(element.key);
	    found != m_index.end() && found->second == index) {
		m_index.erase(found);
	}
	if (!element.table) return;
	element.table = false;
	for (const auto profile: element.table_profiles) {
		if (element.hashed) (void)m_directory.Erase(element.key.value.dwords, profile);
		if (state != State::Stale &&
		    m_directory.Insert(element.key.value.dwords, profile, 0u, Slots::NegativeFlag | Slots::DeadFlag)) {
			m_dead.emplace_back(element.key.value.dwords, profile);
		}
		m_repends.emplace_back(profile, element.key.value.dwords);
	}
	element.hashed = false;
	if (state == State::Stale) m_requeue.push_back(index);
	Settle(index);
}

template <typename Fn>
bool ImageHeap::ForEachChanged(Fn&& fn) {
	if (m_changes.empty()) return false;
	m_changed.clear();
	for (const auto& change: m_changes) {
		const auto found = m_by_serial.find(change.serial);
		if (found == m_by_serial.end()) continue;
		for (const auto index: found->second) {
			const auto& element = m_elements[index];
			if (!element.freed && (element.table || element.refs != 0u) && element.image &&
			    element.serial == change.serial) {
				m_changed.push_back(index);
			}
		}
	}
	std::ranges::sort(m_changed);
	m_changed.erase(std::ranges::unique(m_changed).begin(), m_changed.end());
	if (m_verify_discovery) {
		std::vector<uint32_t> expected;
		for (uint32_t index = 1; index < m_elements.size(); ++index) {
			const auto& element = m_elements[index];
			if (!element.freed && (element.table || element.refs != 0u) && element.image &&
			    std::ranges::binary_search(m_changes, element.serial, {}, &Image::HeapChange::serial)) {
				expected.push_back(index);
			}
		}
		if (expected != m_changed) EXIT("Image heap serial index differs from the full scan");
	}
	for (const auto index: m_changed) fn(index);
	return !m_changed.empty();
}

void ImageHeap::Repoint() {
	std::ranges::sort(m_marked);
	m_marked.erase(std::ranges::unique(m_marked).begin(), m_marked.end());
	m_visits.clear();
	for (const auto index: m_marked) {
		if (m_elements[index].state == State::Live) continue;
		m_visits.insert(m_visits.end(), m_uses[index].begin(), m_uses[index].end());
	}
	m_marked.clear();
	if (m_visits.empty()) return;
	size_t order = 0;
	for (auto& [owner, list]: m_lists) list.order = order++;
	std::ranges::sort(m_visits, {}, [](const Use& use) { return std::pair {use.list->order, use.slot}; });
	for (const auto& use: m_visits) {
		auto&       list    = *use.list;
		const auto& element = m_elements[list.slots[use.slot] & ElementMask];
		if (element.state == State::Buried) {
			Assign(list, use.slot, 0u);
		} else if (element.state == State::Stale) {
			const auto key  = element.key;
			const auto kind = element.kind;
			Assign(list, use.slot, InternList(*list.shape, kind, key));
		}
	}
}

void ImageHeap::Requeue() {
	for (const auto index: m_requeue) {
		const auto key         = m_elements[index].key;
		const auto kind        = m_elements[index].kind;
		const bool speculative = m_elements[index].speculative;
		auto       profiles    = std::move(m_elements[index].table_profiles);
		uint32_t   reserve     = ReserveFor(key.profile);
		for (const auto profile: profiles) {
			reserve = std::max(reserve, ReserveFor(profile));
		}
		const auto replacement = Entry(key, kind, true, reserve, speculative);
		if (replacement != 0u) {
			++m_elements[replacement].refs;
			for (const auto profile: profiles) {
				m_elements[replacement].table = true;
				if (!PublishProfile(replacement, profile)) Invalidate(profile);
			}
			auto& element = m_elements[replacement];
			--element.refs;
			if (element.table_profiles.empty()) {
				element.table = false;
				Settle(replacement);
			}
		}
	}
	m_requeue.clear();
}

void ImageHeap::TakeChanges() {
	m_changes.clear();
	if (!Image::heap_changes_pending.load(std::memory_order_acquire)) {
		return;
	}
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::swap(m_changes, Image::heap_changes);
		Image::heap_changes_pending.store(false, std::memory_order_release);
	}
	if (m_changes.size() <= 1u) {
		return;
	}
	std::ranges::sort(m_changes, [](const Image::HeapChange& a, const Image::HeapChange& b) {
		return a.serial != b.serial ? a.serial < b.serial : (!a.layout_only && b.layout_only);
	});
	const auto [first, last] = std::ranges::unique(m_changes, {}, &Image::HeapChange::serial);
	m_changes.erase(first, last);
}

ImageId ImageHeap::CurrentImage(const Image::HeapChange& change) {
	auto& textures = m_context.GetTextureCache();
	if (const auto found = m_by_serial.find(change.serial); found != m_by_serial.end()) {
		for (const auto index: found->second) {
			const auto& element = m_elements[index];
			if (!element.freed && element.image && element.serial == change.serial) {
				const auto* image = textures.m_slot_images.try_get(element.image);
				if (image != nullptr && image->serial == change.serial) {
					return image->registered && !image->depth_id ? element.image : ImageId {};
				}
			}
		}
	}
	Common::ScopedLock lock {textures.m_lock};
	ImageId          current;
	textures.ForEachImageWithAddress(change.data.address, [&](ImageId id, const Image& image) {
		if (image.serial == change.serial && !image.depth_id) current = id;
	});
	return current;
}

uint32_t ImageHeap::ReserveFor(uint32_t profile) const {
	return m_table_profiles[profile] ? m_slots_kept_from_tables : m_slots_kept_for_lists;
}

size_t ImageHeap::FreeSlots(uint32_t reserve) const {
	const auto available = m_capacity - m_elements.size() + m_free.size();
	return available - std::min<size_t>(available, reserve);
}

void ImageHeap::ReclaimCompleted(uint64_t tick) {
	const auto current_tick = m_context.GetCommandScheduler().CurrentTick();
	while (!m_retired.empty() && m_retired.front().first <= tick && m_retired.front().first < current_tick) {
		m_free.push_back(m_retired.front().second);
		m_retired.pop_front();
	}
}

size_t ImageHeap::ReclaimSlots(uint32_t reserve) {
	Retire();
	auto&      master = m_context.GetCommandScheduler().GetMasterSemaphore();
	const auto tick   = master.CurrentTick();
	ReclaimCompleted(master.KnownGpuTick());
	if (!m_retired.empty() && m_retired.front().first < tick && m_reclaim_tick != tick) {
		m_reclaim_tick = tick;
		master.Refresh();
		ReclaimCompleted(master.KnownGpuTick());
	}
	return FreeSlots(reserve);
}

bool ImageHeap::CouldFit(const SlotDemand& demand, size_t available) const {
	return demand.required <= available || demand.required - available <= m_insertions - demand.insertions;
}

bool ImageHeap::FitsFreeSlots(View& view) {
	const auto& shape   = view.shape;
	const bool  table   = m_table_profiles[shape.profile];
	const auto  reserve = ReserveFor(shape.profile);
	uint64_t    probes  = 0;
	for (const auto& range: m_ranges) probes += range.end - range.begin;
	if (probes <= FreeSlots(reserve)) return true;
	const auto available = ReclaimSlots(reserve);
	if (!CouldFit(view.demand, available)) return false;
	if (probes <= available) return true;
	const auto&                     profile   = m_profiles[shape.profile];
	const auto                      key_words = profile.r128 ? 4u : 8u;
	const std::span<const uint32_t> words {view.memory.words};
	const auto                      first = shape.first / 4u;
	const auto                      step  = shape.step / 4u;
	m_absent.clear();
	for (const auto& range: m_ranges) {
		for (auto probe = range.begin; probe < range.end; ++probe) {
			const auto key = Slots::ReadKey(words, first + uint64_t {probe} * step, key_words);
			if (Slots::NullKey(key)) continue;
			const Key wanted {.value = {.dwords = key, .dword_count = 8u}, .profile = KeyProfileFor(shape.profile, key)};
			if (m_index.contains(wanted)) continue;
			auto       value = wanted.value;
			const auto kind  = table         ? IR::ImageTableHeapKind(profile, value)
			                   : shape.fixed ? IR::ComputeHeapKind(profile, value)
			                                 : IR::ImageHeapKind(profile, value);
			if (kind != 0u) m_absent.push_back(key);
		}
	}
	const auto required = CountUnique(m_absent);
	if (required <= available) return true;
	view.demand       = {m_insertions, required};
	m_pressure_sweep  = true;
	m_pressure_needed = std::max<uint32_t>(
	    m_pressure_needed, static_cast<uint32_t>(std::min<size_t>(required - available, m_capacity)));
	if (FrameBefore(m_frame, m_sweep_frame)) m_sweep_frame = m_frame;
	return false;
}

uint32_t ImageHeap::Allocate(uint32_t reserve) {
	auto&      scheduler = m_context.GetCommandScheduler();
	const auto reclaim   = [&] {
		const auto current_tick = scheduler.CurrentTick();
		while (!m_retired.empty() && m_retired.front().first < current_tick &&
		       scheduler.IsFree(m_retired.front().first)) {
			m_free.push_back(m_retired.front().second);
			m_retired.pop_front();
		}
	};
	reclaim();
	const auto retire_reserve = reserve == 0u ? m_slots_kept_from_tables : reserve;
	if (FreeSlots(retire_reserve) == 0u) {
		Retire();
		reclaim();
		if (reserve == 0u && m_free.empty() && m_elements.size() == m_capacity && !m_retired.empty() &&
		    m_retired.front().first < scheduler.CurrentTick()) {
			scheduler.Wait(m_retired.front().first);
			reclaim();
		}
	}
	if (FreeSlots(reserve) == 0u && reserve != 0u) {
		++m_heap_stats.allocation_failures;
		m_pressure_sweep  = true;
		m_pressure_needed = std::max<uint32_t>(m_pressure_needed, 1u);
		if (FrameBefore(m_frame, m_sweep_frame)) m_sweep_frame = m_frame;
		return 0u;
	}
	if (m_free.empty()) {
		if (m_elements.size() == m_capacity) {
			++m_heap_stats.allocation_failures;
			m_pressure_sweep  = true;
			m_pressure_needed = std::max<uint32_t>(m_pressure_needed, 1u);
			if (FrameBefore(m_frame, m_sweep_frame)) m_sweep_frame = m_frame;
			if (reserve == 0u) {
				static std::atomic_bool reported {false};
				if (!reported.exchange(true, std::memory_order_relaxed)) {
					LOGF("Image heap: all %u slots are in use; a heap view that needs another one is released and its "
					     "draws bind their textures without the heap\n",
					     m_capacity);
				}
			}
			return 0u;
		}
		m_elements.emplace_back();
		m_elements.back().generation = 1u;
		m_uses.emplace_back();
		++m_heap_stats.allocations;
		m_heap_stats.peak_occupied = std::max(m_heap_stats.peak_occupied, m_elements.size() - m_free.size());
		if (FreeSlots(m_slots_kept_from_tables) < m_capacity / 16u) {
			m_pressure_sweep = true;
			if (FrameBefore(m_frame, m_sweep_frame)) m_sweep_frame = m_frame;
		}
		return static_cast<uint32_t>(m_elements.size() - 1u);
	}
	const auto index = m_free.back();
	m_free.pop_back();
	const auto next_generation   = m_elements[index].generation + 1u;
	m_elements[index]            = {};
	m_elements[index].generation = next_generation == 0u ? 1u : next_generation;
	++m_heap_stats.allocations;
	++m_heap_stats.reuses;
	m_heap_stats.peak_occupied = std::max(m_heap_stats.peak_occupied, m_elements.size() - m_free.size());
	if (FreeSlots(m_slots_kept_from_tables) < m_capacity / 16u) {
		m_pressure_sweep = true;
		if (FrameBefore(m_frame, m_sweep_frame)) m_sweep_frame = m_frame;
	}
	return index;
}

void ImageHeap::Resize(Memory& memory, uint64_t base, uint64_t size) {
	const bool shrinks = size < memory.size || base != memory.base;
	{
		std::scoped_lock lock {m_mutex};
		memory.base = base;
		memory.size = size;
	}
	memory.fresh   = true;
	memory.cpu_all = false;
	memory.gpu_all = false;
	memory.written.clear();
	memory.gpu_written.clear();
	memory.unread.clear();
	memory.gpu_bytes.Clear();
	memory.words.assign(size / 4u, 0u);
	memory.fallback_draw = 0;
	auto& scheduler = m_context.GetCommandScheduler();
	for (auto& view: memory.views) {
		view->count = std::min(view->limit, Probes(size, view->shape.first, view->shape.step));
		view->full  = true;
		view->pending.clear();
		view->probe_index.clear();
		view->probe_index_dirty = true;
		view->found.clear();
		view->demand = {};
		if (shrinks) view->clear = true;
		if (view->buffer != nullptr && (size / 4u + 1u) * sizeof(uint32_t) > view->buffer->Size()) {
			if (scheduler.Active()) {
				scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
			}
			view->buffer  = SlotBuffer(m_context, size);
			view->clear   = true;
			view->written = 0;
		}
	}
}

void ImageHeap::ServiceMisses() {
	auto& scheduler = m_context.GetCommandScheduler();
	while (!m_rings.empty() && m_rings.front().tick != scheduler.CurrentTick() &&
	       scheduler.IsFree(m_rings.front().tick)) {
		auto ring = std::move(m_rings.front());
		m_rings.pop_front();
		Service(ring);
		m_free_rings.push_back(std::move(ring.buffer));
	}
}

void ImageHeap::Service(Ring& ring) {
	auto& buffer = *ring.buffer;
	buffer.Invalidate(0, Slots::RingBytes);
	const auto* bytes = buffer.Mapped().data();
	uint32_t    count = 0;
	std::memcpy(&count, bytes, sizeof(count));
	m_check_stats.misses += count;
	if (count > Slots::RingCapacity) {
		++m_stats.ring_overflows;
		for (const auto& memory: m_memories) {
			for (const auto& view: memory->views) view->full = true;
		}
	}
	for (uint32_t i = 0; i < std::min(count, Slots::RingCapacity); ++i) {
		Slots::Miss miss;
		std::memcpy(&miss, bytes + Slots::RingHeaderBytes + i * sizeof(miss), sizeof(miss));
		AdmitLate(miss);
	}
}

void ImageHeap::AddBytes(View& view, uint64_t begin, uint64_t end, bool discover) {
	const auto&    shape = view.shape;
	const uint64_t bytes = m_profiles[shape.profile].r128 ? 16u : 32u;
	const uint64_t first = begin < shape.first + bytes ? 0u : (begin - shape.first - bytes) / shape.step + 1u;
	const uint64_t last  = end <= shape.first ? 0u
	                                          : std::min<uint64_t>((end - shape.first - 1u) / shape.step + 1u,
	                                                               view.count);
	if (first >= last) return;
	const Range range {static_cast<uint32_t>(first), static_cast<uint32_t>(last)};
	if (!view.full) view.pending.push_back(range);
	if (!discover) return;
	view.discover = true;
	view.demand   = {};
	if (view.overflowed || view.found.size() >= MaxFoundRanges) {
		view.discover_all = true;
		view.found.clear();
	}
	if (!view.discover_all) view.found.push_back(range);
}

void ImageHeap::Repend(const Key& key, uint32_t profile) {
	const auto key_words = m_profiles[profile].r128 ? 4u : 8u;
	for (const auto& memory: m_memories) {
		const std::span<const uint32_t> words {memory->words};
		for (const auto& view: memory->views) {
			if (view->shape.profile != profile || view->full) continue;
			memory->gpu_bytes.ForEach([&](uint64_t begin, uint64_t end) {
				AddBytes(*view, begin - memory->base, end - memory->base, false);
			});
			const auto first = view->shape.first / 4u;
			const auto step  = view->shape.step / 4u;
			for (uint32_t probe = 0; probe < view->count; ++probe) {
				const auto at = first + uint64_t {probe} * step;
				if (at < words.size() && words[at] == key.value.dwords[0] &&
				    Slots::ReadKey(words, at, key_words) == key.value.dwords) {
					view->pending.push_back({probe, probe + 1u});
				}
			}
		}
	}
}

void ImageHeap::FlushRepends() {
	if (m_repends.empty()) return;
	std::ranges::sort(m_repends);
	m_repends.erase(std::ranges::unique(m_repends).begin(), m_repends.end());
	using Repended = std::pair<uint32_t, Slots::KeyWordArray>;
	for (const auto& memory: m_memories) {
		const std::span<const uint32_t> words {memory->words};
		for (const auto& view: memory->views) {
			if (view->full) continue;
			const auto profile = view->shape.profile;
			const auto keys    = std::ranges::equal_range(m_repends, profile, {}, &Repended::first);
			if (keys.empty()) continue;
			memory->gpu_bytes.ForEach([&](uint64_t begin, uint64_t end) {
				AddBytes(*view, begin - memory->base, end - memory->base, false);
			});
			const auto key_words = m_profiles[profile].r128 ? 4u : 8u;
			const auto first     = view->shape.first / 4u;
			const auto step      = view->shape.step / 4u;
			if (view->probe_index_dirty && keys.size() <= 8u && view->probe_scans++ < ProbeScansBeforeIndex) {
				if (keys.size() == 1u) {
					const auto&    target_key = keys[0].second;
					const uint32_t lead       = target_key[0];
					for (uint32_t probe = 0; probe < view->count; ++probe) {
						const auto at = first + uint64_t {probe} * step;
						if (at < words.size() && words[at] == lead &&
						    Slots::ReadKey(words, at, key_words) == target_key) {
							view->pending.push_back({probe, probe + 1u});
						}
					}
				} else {
					for (uint32_t probe = 0; probe < view->count; ++probe) {
						const auto at = first + uint64_t {probe} * step;
						if (at >= words.size()) continue;
						const uint32_t word = words[at];
						for (const auto& repended: keys) {
							if (repended.second[0] == word &&
							    Slots::ReadKey(words, at, key_words) == repended.second) {
								view->pending.push_back({probe, probe + 1u});
								break;
							}
						}
					}
				}
				continue;
			}
			if (view->probe_index_dirty) {
				view->probe_index.clear();
				for (uint32_t probe = 0; probe < view->count; ++probe) {
					const auto at = first + uint64_t {probe} * step;
					if (at < words.size() && words[at] != 0u) {
						view->probe_index.emplace_back(words[at], probe);
					}
				}
				std::ranges::sort(view->probe_index, {}, &std::pair<uint32_t, uint32_t>::first);
				view->probe_index_dirty = false;
				view->probe_scans       = 0;
			}
			for (const auto& repended: keys) {
				const uint32_t lead = repended.second[0];
				if (lead == 0u) {
					for (uint32_t probe = 0; probe < view->count; ++probe) {
						const auto at = first + uint64_t {probe} * step;
						if (at < words.size() && words[at] == 0u &&
						    Slots::ReadKey(words, at, key_words) == repended.second) {
							view->pending.push_back({probe, probe + 1u});
						}
					}
					continue;
				}
				const auto found =
				    std::ranges::equal_range(view->probe_index, lead, {}, &std::pair<uint32_t, uint32_t>::first);
				for (const auto& [entry_lead, probe]: found) {
					const auto at = first + uint64_t {probe} * step;
					if (at < words.size() && Slots::ReadKey(words, at, key_words) == repended.second) {
						view->pending.push_back({probe, probe + 1u});
					}
				}
			}
		}
	}
	m_repends.clear();
}

void ImageHeap::SyncMemory(Memory& memory) {
	if (memory.prepared == m_draw) return;
	memory.prepared = m_draw;
	auto&      cache = m_context.GetBufferCache();
	const bool owned = cache.RequestHeapTable(memory.base, memory.size);
	m_context.CollectHotPageWrites(memory.base, memory.size);
	m_unread.Clear();
	cache.ConsumeCpuWrites(CpuWriteConsumer::ImageHeapTables, memory.base, memory.size,
	                       [&](uint64_t run, uint64_t bytes) {
		                       m_unread.Add(run, bytes);
		                       const auto first = Common::AlignDown(run, TRACKER_PAGE_SIZE);
		                       const auto last  = Common::AlignUp(run + bytes, TRACKER_PAGE_SIZE);
		                       for (const auto& other: m_memories) {
			                       const auto begin = std::max(first, other->base);
			                       const auto end   = std::min(last, other->base + other->size);
			                       if (other.get() == &memory || begin >= end || other->fresh) continue;
			                       if (other->unread.size() >= MaxGpuRuns) {
				                       other->fresh = true;
				                       other->unread.clear();
			                       } else {
				                       other->unread.emplace_back(begin, end);
			                       }
		                       }
	                       });
	for (const auto& [begin, end]: memory.unread) m_unread.Add(begin, end - begin);
	memory.unread.clear();
	if (memory.fresh) m_unread.Add(memory.base, memory.size);
	if (m_unread.Empty()) return;
	m_runs.clear();
	m_unread.ForEach([&](uint64_t begin, uint64_t end) { m_runs.emplace_back(begin, end); });
	for (const auto& [begin, end]: m_runs) {
		if (!memory.fresh && owned && cache.IsRegionCpuModified(begin, end - begin) && Unchanged(memory, begin, end)) {
			++m_stats.unchanged;
			m_unread.Subtract(begin, end - begin);
			memory.unread.emplace_back(begin, end);
		} else {
			Upload(begin, end);
		}
	}
	if (m_unread.Empty()) return;
	m_runs.clear();
	m_unread.ForEach([&](uint64_t begin, uint64_t end) { m_runs.emplace_back(begin, end); });
	for (const auto& [begin, end]: m_runs) ReadStable(memory, begin, end);
}

bool ImageHeap::Unchanged(const Memory& memory, uint64_t begin, uint64_t end) const {
	const auto first = std::max(begin, memory.base);
	const auto last  = std::min(end, memory.base + memory.size);
	if (first >= last) return true;
	if (!memory.gpu_bytes.Empty() && memory.gpu_bytes.Intersects(first, last - first)) return false;
	const auto* backing = LibKernel::Memory::FindBackingPointer(first, last - first);
	return backing != nullptr &&
	       std::memcmp(backing, reinterpret_cast<const uint8_t*>(memory.words.data()) + (first - memory.base),
	                   last - first) == 0;
}

void ImageHeap::Upload(uint64_t begin, uint64_t end) {
	m_context.GetBufferCache().UploadHeapTable(begin, end - begin, [&](uint64_t address, std::span<const uint8_t> bytes) {
		for (const auto& other: m_memories) ApplyBytes(*other, address, bytes, true);
		m_unread.Subtract(address, bytes.size());
	});
}

void ImageHeap::ReadStable(Memory& memory, uint64_t begin, uint64_t end) {
	auto&      cache = m_context.GetBufferCache();
	const auto size  = end - begin;
	cache.FinishHostCopies();
	m_bytes.resize(size);
	if (!LibKernel::Memory::TryReadBacking(begin, m_bytes.data(), size)) return;
	if (cache.MayBeGpuModified(begin, size) && cache.HasGpuDirtyBytes(begin, size)) memory.gpu_bytes.Add(begin, size);
	ApplyBytes(memory, begin, m_bytes, false);
	m_context.CollectHotPageWrites(begin, size);
	if (!cache.IsRegionCpuModified(begin, size)) return;
	++m_stats.unstable;
	Upload(begin, end);
}

void ImageHeap::ApplyBytes(Memory& memory, uint64_t address, std::span<const uint8_t> bytes, bool uploaded) {
	const auto begin = std::max(address, memory.base);
	const auto end   = std::min(address + bytes.size(), memory.base + memory.size);
	if (begin >= end) return;
	const auto  length  = end - begin;
	auto*       current = reinterpret_cast<uint8_t*>(memory.words.data()) + (begin - memory.base);
	const auto* latest  = bytes.data() + (begin - address);
	++m_stats.reads;
	m_stats.read_bytes += length;
	const bool gpu = !memory.gpu_bytes.Empty() && memory.gpu_bytes.Intersects(begin, length);
	if (uploaded && gpu) {
		memory.gpu_bytes.Subtract(begin, length);
		memory.synced = 0;
	}
	if (memory.fresh || memory.cpu_all) {
		std::memcpy(current, latest, length);
		for (auto& view: memory.views) view->probe_index_dirty = true;
		return;
	}
	if (uploaded && gpu) {
		memory.written.emplace_back(begin, end);
	} else if (std::memcmp(current, latest, length) == 0) {
		return;
	} else {
		memory.synced = 0;
		for (uint64_t at = 0; at < length;) {
			const auto block = std::min(CompareBytes, length - at);
			if (std::memcmp(current + at, latest + at, block) == 0) {
				at += block;
				continue;
			}
			auto last = at + block;
			while (last < length) {
				const auto next = std::min(CompareBytes, length - last);
				if (std::memcmp(current + last, latest + last, next) == 0) break;
				last += next;
			}
			memory.written.emplace_back(begin + at, begin + last);
			m_stats.changed_bytes += last - at;
			at = last;
		}
	}
	std::memcpy(current, latest, length);
	for (auto& view: memory.views) view->probe_index_dirty = true;
	if (memory.written.size() > MaxGpuRuns) {
		memory.cpu_all = true;
		memory.written.clear();
	}
}

void ImageHeap::UpdateProbes(Memory& memory) {
	if (memory.synced == m_draw) return;
	memory.synced = m_draw;
	const bool fresh   = std::exchange(memory.fresh, false);
	const bool cpu_all = std::exchange(memory.cpu_all, false) || fresh;
	const bool gpu_all = std::exchange(memory.gpu_all, false);
	for (const auto& view: memory.views) {
		if (cpu_all) {
			view->discover     = true;
			view->discover_all = true;
			view->demand       = {};
			view->found.clear();
		}
		if (cpu_all || gpu_all || m_frame - view->filled >= RefillFrames) view->full = true;
		if (cpu_all) continue;
		for (const auto& [begin, end]: memory.written) AddBytes(*view, begin - memory.base, end - memory.base, true);
		for (const auto& [begin, end]: memory.gpu_written) AddBytes(*view, begin - memory.base, end - memory.base, false);
	}
	memory.written.clear();
	memory.gpu_written.clear();
}

void ImageHeap::AppendJobs(View& view) {
	const auto& memory = view.memory;
	const auto* mirror = m_context.GetBufferCache().GetGuestMirror();
	Slots::Job job {.table       = mirror->DeviceAddress() + mirror->Offset(memory.base),
	                .slots       = view.buffer->BufferDeviceAddress(),
	                .guest       = memory.base,
	                .table_words = static_cast<uint32_t>(memory.size / 4u),
	                .first_word  = static_cast<uint32_t>(view.shape.first / 4u),
	                .step_words  = static_cast<uint32_t>(view.shape.step / 4u),
	                .count       = static_cast<uint32_t>(view.count),
	                .profile     = view.shape.profile,
	                .key_words   = m_profiles[view.shape.profile].r128 ? 4u : 8u,
	                .arm_count   = std::min(view.arms, Slots::MaxArms),
	                .shape       = view.shape.id};
	std::copy_n(view.shape.kind_keys.begin(), job.arm_count, job.kinds.begin());
	if (view.full) {
		job.begin = 0u;
		job.end   = std::max(job.count, view.written);
		Slots::PushJob(m_jobs, m_groups, job);
		return;
	}
	MergeRanges(view.pending, m_ranges, UINT32_MAX);
	if (m_ranges.size() > MaxRangesPerView) {
		m_ranges.front().end = m_ranges.back().end;
		m_ranges.resize(1u);
	}
	for (const auto& range: m_ranges) {
		job.begin = range.begin;
		job.end   = std::min(range.end, job.count);
		Slots::PushJob(m_jobs, m_groups, job);
	}
}

void ImageHeap::RecordFills(CommandBuffer& buffer) {
	TakeGpuWrites();
	if (!m_active.empty() && !m_repends.empty()) FlushRepends();
	m_jobs.clear();
	m_groups.clear();
	m_cleared.clear();
	for (auto* view: m_active) {
		if (view->overflowed) continue;
		UpdateProbes(view->memory);
		if (!view->full && view->pending.empty()) continue;
		AppendJobs(*view);
		if (view->clear) {
			m_cleared.push_back(view);
			view->clear = false;
		}
		if (view->full) {
			view->written = static_cast<uint32_t>(view->count);
			view->filled  = m_frame;
		}
		view->full = false;
		view->pending.clear();
	}
	if (std::exchange(m_reads_clear, false)) m_reads->Fill(0u, m_reads_bytes, 0u);
	if (std::exchange(m_null_clear, false)) m_null_slots->Fill(0u, m_null_slots->Size(), 0u);
	if (m_jobs.empty() && m_cleared.empty() && !(m_check && !m_active.empty())) return;
	buffer.EndRendering();
	PrepareGpu();
	for (auto* view: m_cleared) view->buffer->Fill(0u, view->buffer->Size(), 0u);
	FlushDirectory(buffer);
	Dispatch(buffer);
	if (m_check) RecordChecks(buffer);
}

void ImageHeap::PrepareGpu() {
	if (m_fill_pipeline) return;
	auto&      graphics  = m_context.GetGraphics();
	auto&      scheduler = m_context.GetCommandScheduler();
	const auto flags     = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc |
	                   vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	m_buckets = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, flags,
	                                     uint64_t {m_directory.BucketCountValue()} * sizeof(Slots::Bucket));
	m_used    = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, flags, m_stamp_bytes);
	m_used->Fill(0u, m_stamp_bytes, 0u);
	const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Slots::Push)};
	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push;
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout_info, nullptr, &m_fill_layout),
	                     "create image heap fill pipeline layout");
	const auto                        module = CompileSPV(IMAGE_HEAP_FILL_SPV, graphics.device);
	vk::PipelineShaderStageCreateInfo stage {};
	stage.stage  = vk::ShaderStageFlagBits::eCompute;
	stage.module = module;
	stage.pName  = "main";
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.stage  = stage;
	pipeline_info.layout = m_fill_layout;
	const auto result =
	    MemoryTelemetry::Create(graphics.device, nullptr, pipeline_info, m_fill_pipeline);
	graphics.device.destroyShaderModule(module, nullptr);
	RequireVulkanSuccess(result, "create image heap fill pipeline");
	SetVulkanObjectNameF(graphics.device, m_fill_pipeline, "Kyty.ImageHeapFill");
}

void ImageHeap::FlushDirectory(CommandBuffer& buffer) {
	if (!m_directory.Dirty()) return;
	const auto buckets = m_directory.Buckets();
	std::vector<std::pair<uint32_t, uint32_t>> runs;
	m_directory.TakeDirty([&](uint32_t first, uint32_t count) {
		if (!runs.empty() && first <= runs.back().second + DirectoryGap) {
			runs.back().second = first + count;
			return;
		}
		runs.emplace_back(first, first + count);
	});
	uint64_t total = 0;
	for (const auto& [first, end]: runs) total += uint64_t {end - first} * sizeof(Slots::Bucket);
	std::vector<vk::BufferCopy> copies;
	copies.reserve(runs.size());
	const auto upload = m_context.GetBufferCache().UploadHeapData(total, [&](uint8_t* mapped, uint64_t offset) {
		uint64_t at = 0;
		for (const auto& [first, end]: runs) {
			const auto bytes = uint64_t {end - first} * sizeof(Slots::Bucket);
			std::memcpy(mapped + at, buckets.data() + first, bytes);
			copies.push_back({offset + at, uint64_t {first} * sizeof(Slots::Bucket), bytes});
			at += bytes;
		}
	});
	const auto native = buffer.Handle();
	GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess, vk::PipelineStageFlagBits::eTransfer,
	              vk::AccessFlagBits::eTransferWrite);
	native.copyBuffer(upload.first->Handle(), m_buckets->Handle(), static_cast<uint32_t>(copies.size()), copies.data());
	GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
	              vk::PipelineStageFlagBits::eAllCommands, AnyAccess);
}

ImageHeap::Ring& ImageHeap::CurrentRing() {
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	if (m_rings.empty() || m_rings.back().tick != tick) {
		Ring ring {.tick = tick};
		if (m_free_rings.empty()) {
			ring.buffer = HostBuffer(m_context, Slots::RingBytes);
		} else {
			ring.buffer = std::move(m_free_rings.back());
			m_free_rings.pop_back();
		}
		ring.buffer->Fill(0u, Slots::RingHeaderBytes, 0u);
		m_rings.push_back(std::move(ring));
	}
	return m_rings.back();
}

void ImageHeap::Dispatch(CommandBuffer& buffer) {
	if (m_jobs.empty()) return;
	++m_stats.fills;
	m_stats.groups += m_groups.size();
	const auto job_bytes   = m_jobs.size() * sizeof(Slots::Job);
	const auto group_bytes = m_groups.size() * sizeof(uint32_t);
	const auto [source, offset] = m_context.GetBufferCache().UploadHeapData(
	    job_bytes + group_bytes, [&](uint8_t* mapped, uint64_t) {
		    std::memcpy(mapped, m_jobs.data(), job_bytes);
		    std::memcpy(mapped + job_bytes, m_groups.data(), group_bytes);
	    });
	auto* feedback = CurrentRing().buffer.get();
	Slots::Push push {.jobs          = source->BufferDeviceAddress() + offset,
	                  .groups        = source->BufferDeviceAddress() + offset + job_bytes,
	                  .buckets       = m_buckets->BufferDeviceAddress(),
	                  .ring          = feedback->BufferDeviceAddress(),
	                  .used          = m_used->BufferDeviceAddress(),
	                  .frame         = m_frame,
	                  .ring_capacity = Slots::RingCapacity,
	                  .bucket_mask   = m_directory.BucketMaskValue()};
	const auto native = buffer.Handle();
	GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess,
	              vk::PipelineStageFlagBits::eComputeShader,
	              vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_fill_pipeline);
	const auto total = static_cast<uint32_t>(m_groups.size());
	for (uint32_t first = 0; first < total; first += Slots::MaxGroups) {
		push.group_offset = first;
		native.pushConstants(m_fill_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		native.dispatch(std::min(Slots::MaxGroups, total - first), 1, 1);
	}
	GlobalBarrier(native, vk::PipelineStageFlagBits::eComputeShader, vk::AccessFlagBits::eShaderWrite,
	              vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	              AnyAccess | vk::AccessFlagBits::eHostRead);
}

void ImageHeap::Snapshot(CommandBuffer& buffer, std::unique_ptr<Buffer>& target) {
	if (target == nullptr) target = HostBuffer(m_context, m_stamp_bytes);
	const auto native = buffer.Handle();
	GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess, vk::PipelineStageFlagBits::eTransfer,
	              vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
	const vk::BufferCopy copy {0, 0, m_stamp_bytes};
	native.copyBuffer(m_used->Handle(), target->Handle(), 1, &copy);
	GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
	              vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	              AnyAccess | vk::AccessFlagBits::eHostRead);
	m_sweep_tick = m_context.GetCommandScheduler().CurrentTick();
}

void ImageHeap::AdvanceSweep() {
	if (!m_used || !StepSweep()) return;
	auto& buffer = m_context.GetCommandScheduler().Current();
	buffer.EndRendering();
	FlushDirectory(buffer);
	const bool first = m_sweep == Sweep::Snapshot;
	Snapshot(buffer, first ? m_sweep_first : m_sweep_second);
	if (!first) m_sweep = Sweep::Confirm;
}

bool ImageHeap::StepSweep() {
	auto& scheduler = m_context.GetCommandScheduler();
	switch (m_sweep) {
		case Sweep::Idle:
			if (FrameBefore(m_frame, m_sweep_frame)) return false;
			PurgeDirectory();
			m_sweep    = Sweep::Snapshot;
			m_sweep_at = m_frame;
			return true;
		case Sweep::Snapshot: {
			if (m_sweep_tick == scheduler.CurrentTick() || !scheduler.IsFree(m_sweep_tick)) return false;
			m_sweep_first->Invalidate(0, m_stamp_bytes);
			m_stamps.resize(m_capacity);
			std::memcpy(m_stamps.data(), m_sweep_first->Mapped().data(), m_stamp_bytes);
			m_candidates.clear();
			const bool     pressure = m_pressure_sweep || FreeSlots(m_slots_kept_from_tables) < m_capacity / 16u;
			const uint32_t min_age  = pressure ? PressureEvictFrames : EvictFrames;
			std::vector<uint32_t> eligible;
			for (uint32_t index = 1; index < m_elements.size(); ++index) {
				const auto& element = m_elements[index];
				if (element.freed || !element.table || !element.hashed || element.refs != 0u ||
				    element.evicting || FrameWithin(m_sweep_at, element.born, min_age) ||
				    (m_stamps[index] != 0u && FrameWithin(m_sweep_at, m_stamps[index], min_age))) {
					continue;
				}
				eligible.push_back(index);
			}
			if (pressure && !eligible.empty()) {
				const size_t batch = std::max<size_t>(m_pressure_needed, m_capacity / 16u);
				if (eligible.size() > batch) {
					const auto age_of = [&](uint32_t index) {
						const uint32_t born_age = FrameAge(m_sweep_at, m_elements[index].born);
						if (m_stamps[index] == 0u) return born_age;
						return std::min(born_age, FrameAge(m_sweep_at, m_stamps[index]));
					};
					const auto order = [&](uint32_t a, uint32_t b) {
						const auto age_a = age_of(a);
						const auto age_b = age_of(b);
						if (age_a != age_b) return age_a > age_b;
						const auto read_a = m_read_stamps.Stamp(a);
						const auto read_b = m_read_stamps.Stamp(b);
						if (read_a != read_b) return read_a < read_b;
						return a < b;
					};
					std::ranges::nth_element(eligible, eligible.begin() + static_cast<ptrdiff_t>(batch), order);
					eligible.resize(batch);
				}
			}
			std::vector<bool> invalidate(m_profiles.size());
			for (const auto index: eligible) {
				auto& element    = m_elements[index];
				element.evicting = true;
				element.hashed   = false;
				if (element.dcc_settled) m_dcc_settled_dirty = true;
				if (element.dcc_watched) m_dcc_watched_dirty = true;
				for (const auto profile: element.table_profiles) {
					(void)m_directory.Erase(element.key.value.dwords, profile);
					invalidate[profile] = true;
				}
				if (const auto found = m_index.find(element.key);
				    found != m_index.end() && found->second == index) {
					m_index.erase(found);
				}
				m_candidates.push_back({.index = index, .generation = element.generation});
			}
			for (uint32_t profile = 0; profile < invalidate.size(); ++profile) {
				if (invalidate[profile]) Invalidate(profile);
			}
			m_capacity_changed |= !m_candidates.empty();
			if (m_candidates.empty()) {
				m_sweep       = Sweep::Idle;
				m_sweep_frame = m_frame + (pressure ? PressureEvictFrames : SweepFrames);
				if (!pressure) {
					m_pressure_sweep  = false;
					m_pressure_needed = 0;
				}
				return false;
			}
			m_sweep = Sweep::Removed;
			return true;
		}
		case Sweep::Removed: return true;
		case Sweep::Confirm: {
			if (m_sweep_tick == scheduler.CurrentTick() || !scheduler.IsFree(m_sweep_tick)) return false;
			m_sweep_second->Invalidate(0, m_stamp_bytes);
			const auto* second = reinterpret_cast<const uint32_t*>(m_sweep_second->Mapped().data());
			for (const auto candidate: m_candidates) {
				if (candidate.index >= m_elements.size()) continue;
				auto& element = m_elements[candidate.index];
				if (element.generation != candidate.generation || !element.evicting) continue;
				element.evicting = false;
				if (element.dcc_settled) m_dcc_settled_dirty = true;
				if (element.dcc_watched) m_dcc_watched_dirty = true;
				if (element.freed || !element.table) continue;
				uint32_t stamp = 0;
				std::memcpy(&stamp, second + candidate.index, sizeof(stamp));
				if (stamp == m_stamps[candidate.index]) {
					++m_heap_stats.evictions;
					element.table = false;
					Settle(candidate.index);
					continue;
				}
				++m_heap_stats.eviction_aborts;
				if (m_index.try_emplace(element.key, candidate.index).second) {
					Hash(candidate.index);
					continue;
				}
				element.table = false;
				for (const auto profile: element.table_profiles) Invalidate(profile);
				Settle(candidate.index);
			}
			m_candidates.clear();
			m_sweep           = Sweep::Idle;
			m_pressure_sweep  = false;
			m_pressure_needed = 0;
			m_sweep_frame     = m_frame + SweepFrames;
			return false;
		}
	}
	return false;
}

void ImageHeap::PurgeDirectory(bool force) {
	for (const auto& [words, profile]: m_dead) {
		if (const auto* bucket = m_directory.Find(words, profile);
		    bucket != nullptr && (bucket->flags & Slots::DeadFlag) != 0u) {
			(void)m_directory.Erase(words, profile);
			Invalidate(profile);
		}
	}
	m_capacity_changed |= !m_dead.empty();
	m_dead.clear();
	const auto limit = force ? size_t {0} : m_directory.BucketCountValue() / 8u;
	if (m_directory.Negative() <= limit) return;
	m_capacity_changed = true;
	for (uint32_t profile = 0; profile < m_profiles.size(); ++profile) Invalidate(profile);
	m_directory.Rebuild([](const Slots::Bucket& bucket) { return (bucket.flags & Slots::NegativeFlag) == 0u; },
	                    [&](const Slots::Bucket& bucket) {
		                    const auto index = bucket.value & Slots::IndexMask;
		                    if (const auto found = m_unseen_profiles.find(index);
		                        found != m_unseen_profiles.end() && found->second == bucket.profile) {
			                    m_unseen_keys -= std::erase(m_unseen[bucket.profile].keys, bucket.words);
			                    Invalidate(bucket.profile);
			                    return;
		                    }
		                    auto& element = m_elements[index];
		                    std::erase(element.table_profiles, bucket.profile);
		                    element.table  = !element.table_profiles.empty();
		                    element.hashed = element.table;
		                    Invalidate(bucket.profile);
		                    Settle(index);
	                    });
}

void ImageHeap::RecordChecks(CommandBuffer& buffer) {
	auto& cache = m_context.GetBufferCache();
	for (auto* view: m_active) {
		if (view->overflowed || view->checked == m_frame || m_checks.size() >= MaxChecks) continue;
		const auto& memory = view->memory;
		if (memory.words.empty() || !memory.gpu_bytes.Empty() ||
		    (cache.MayBeGpuModified(memory.base, memory.size) && cache.HasGpuDirtyBytes(memory.base, memory.size))) {
			continue;
		}
		view->checked = m_frame;
		Slots::Job job {.table_words = static_cast<uint32_t>(memory.size / 4u),
		                .first_word  = static_cast<uint32_t>(view->shape.first / 4u),
		                .step_words  = static_cast<uint32_t>(view->shape.step / 4u),
		                .count       = static_cast<uint32_t>(view->count),
		                .profile     = view->shape.profile,
		                .key_words   = m_profiles[view->shape.profile].r128 ? 4u : 8u,
		                .arm_count   = std::min(view->arms, Slots::MaxArms)};
		std::copy_n(view->shape.kind_keys.begin(), job.arm_count, job.kinds.begin());
		Check check {.first = job.first_word, .step = job.step_words};
		check.expected.resize(job.count);
		for (uint32_t probe = 0; probe < job.count; ++probe) {
			check.expected[probe] = Slots::ExpectedSlot(m_directory, memory.words, job, probe).slot;
		}
		const auto bytes = (memory.size / 4u + 1u) * sizeof(uint32_t);
		check.buffer     = HostBuffer(m_context, bytes);
		const auto native = buffer.Handle();
		GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess, vk::PipelineStageFlagBits::eTransfer,
		              vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
		const vk::BufferCopy copy {0, 0, bytes};
		native.copyBuffer(view->buffer->Handle(), check.buffer->Handle(), 1, &copy);
		GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
		              vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
		              AnyAccess | vk::AccessFlagBits::eHostRead);
		check.tick = m_context.GetCommandScheduler().CurrentTick();
		m_checks.push_back(std::move(check));
	}
}

void ImageHeap::FinishChecks() {
	auto& scheduler = m_context.GetCommandScheduler();
	while (!m_checks.empty() && m_checks.front().tick != scheduler.CurrentTick() &&
	       scheduler.IsFree(m_checks.front().tick)) {
		auto check = std::move(m_checks.front());
		m_checks.pop_front();
		const auto words = check.buffer->Size() / sizeof(uint32_t);
		check.buffer->Invalidate(0, check.buffer->Size());
		const auto* slots = reinterpret_cast<const uint32_t*>(check.buffer->Mapped().data());
		std::vector<uint8_t> probed(words, uint8_t {0});
		for (size_t probe = 0; probe < check.expected.size(); ++probe) {
			const auto slot = uint64_t {check.first} + probe * check.step;
			if (slot >= words) break;
			probed[slot] = 1u;
			uint32_t value = 0;
			std::memcpy(&value, slots + slot, sizeof(value));
			if (value == check.expected[probe]) continue;
			++(value == 0u ? m_check_stats.late : m_check_stats.mismatches);
		}
		for (size_t slot = 0; slot < words; ++slot) {
			uint32_t value = 0;
			std::memcpy(&value, slots + slot, sizeof(value));
			m_check_stats.extras += probed[slot] == 0u && value != 0u ? 1u : 0u;
		}
		++m_check_stats.views;
		m_check_stats.slots += check.expected.size();
	}
	if (m_frame >= m_check_stats.reported + CheckReportFrames) {
		m_check_stats.reported = m_frame;
		std::fprintf(stderr,
		             "[kyty-image-heap] slot check: %" PRIu64 " views, %" PRIu64 " slots, %" PRIu64
		             " mismatched, %" PRIu64 " late, %" PRIu64 " extra, %" PRIu64 " misses, %" PRIu64
		             " ring overflows, %zu directory entries, %" PRIu64 " heap groups\n",
		             m_check_stats.views, m_check_stats.slots, m_check_stats.mismatches, m_check_stats.late,
		             m_check_stats.extras, m_check_stats.misses, m_stats.ring_overflows, m_directory.Size(),
		             m_stats.groups);
	}
}

ImageHeap::Discovery ImageHeap::RecordDiscovery(uint32_t index, const TextureCache::ImageDesc& desc,
                                               ImageId image, uint64_t mappings, uint64_t backing) {
	const auto& info = desc.info;
	Discovery   last {index, m_elements[index].generation, info.data, info.metadata.range, 0, mappings, backing, {}};
	if (info.data.Empty()) return last;
	auto& textures = m_context.GetTextureCache();
	if (m_elements[index].speculative &&
	    ((!LibKernel::Memory::IsBackingOrZeroReadable(info.data.address, info.data.size) &&
	      !textures.IsRegionGpuModified(info.data.address, info.data.size)) ||
	     (info.HasMetadata() && !info.metadata.range.Valid()))) return last;
	if (info.IsDepth() || info.HasStencil()) {
		last.image_epoch = textures.ImageSetEpoch();
		return last;
	}
	Common::ScopedLock lock {textures.m_lock};
	uint32_t count = 0;
	textures.ForEachImageInRegion(info.data.address, info.data.size, [&](ImageId id, Image& owner) {
		++count;
		if (owner.depth_id) return;
		if (image) {
			if (owner.info.IsDepth() || owner.info.HasStencil()) return;
			if (id == image &&
			    (TextureCache::SameBacking(owner.info, info, false) ||
			     (desc.type == TextureCache::BindingType::Texture &&
			      TextureCache::PromotedR8Serves(owner.info, info)))) {
				last.sole_image = id;
			}
		} else if (!owner.info.HasStencil() && !owner.info.IsBlock() && desc.heap &&
		           owner.heap_refs.load(std::memory_order_relaxed) != 0u &&
		           owner.info.data.address == info.data.address && owner.info.type == info.type &&
		           owner.info.extent != info.extent &&
		           (owner.HasGpuContent() || owner.binding.is_target ||
		            owner.binding.shader_write) &&
		           !(info.IsBlock() && owner.info.BlockExtent() == info.BlockExtent())) {
			last.sole_image = id;
		}
	});
	if (image && count != 1u) last.sole_image = {};
	last.image_epoch = textures.ImageSetEpoch();
	return last;
}

bool ImageHeap::RangeUnchanged(Discovery& last, RangeEpochCache* epoch_cache) {
	if (!last.sole_image || last.image_epoch == 0) return false;
	auto& textures = m_context.GetTextureCache();
	const auto images = textures.ImageSetEpoch();
	if (images != last.image_epoch) {
		bool overlaps = false;
		bool known    = false;
		if (epoch_cache != nullptr) {
			if (!epoch_cache->img_valid || epoch_cache->img_from != last.image_epoch ||
			    epoch_cache->img_to != images) {
				m_image_set_changes.clear();
				epoch_cache->img_known = textures.ForEachImageSetChangeSince(
				    last.image_epoch, [&](uint64_t start, uint64_t size) {
					    m_image_set_changes.emplace_back(start, size);
				    });
				epoch_cache->img_from  = last.image_epoch;
				epoch_cache->img_to    = images;
				epoch_cache->img_valid = true;
			}
			known    = epoch_cache->img_known;
			overlaps = std::ranges::any_of(m_image_set_changes, [&](const auto& change) {
				return ImageRangeOverlaps(last.data, {change.first, change.second});
			});
		} else {
			known = textures.ForEachImageSetChangeSince(last.image_epoch, [&](uint64_t start, uint64_t size) {
				overlaps |= ImageRangeOverlaps(last.data, {start, size});
			});
		}
		if (!known || overlaps) return false;
		last.image_epoch = images;
	}
	const auto mappings = m_context.MappingEpoch();
	if (mappings != last.mapping_epoch) {
		if (m_context.UnmappedSince(last.mapping_epoch, last.data.address, last.data.size)) return false;
		last.mapping_epoch = mappings;
	}
	const auto backing = LibKernel::Memory::BackingEpoch();
	if (backing != last.backing_epoch) {
		bool known    = false;
		bool overlaps = false;
		if (epoch_cache != nullptr) {
			if (!epoch_cache->bak_valid || epoch_cache->bak_from != last.backing_epoch ||
			    epoch_cache->bak_to != backing) {
				m_cached_backing_changes.clear();
				epoch_cache->bak_known =
				    LibKernel::Memory::BackingChangesSince(last.backing_epoch, m_cached_backing_changes);
				epoch_cache->bak_from  = last.backing_epoch;
				epoch_cache->bak_to    = backing;
				epoch_cache->bak_valid = true;
			}
			known    = epoch_cache->bak_known;
			overlaps = std::ranges::any_of(m_cached_backing_changes, [&](const auto& change) {
				const GuestRange range {change.first, change.second};
				return ImageRangeOverlaps(last.data, range) ||
				       (last.metadata.size != 0 && ImageRangeOverlaps(last.metadata, range));
			});
		} else {
			m_backing_changes.clear();
			known = LibKernel::Memory::BackingChangesSince(last.backing_epoch, m_backing_changes);
			if (known) {
				overlaps = std::ranges::any_of(m_backing_changes, [&](const auto& change) {
					const GuestRange range {change.first, change.second};
					return ImageRangeOverlaps(last.data, range) ||
					       (last.metadata.size != 0 && ImageRangeOverlaps(last.metadata, range));
				});
			}
		}
		if (!known || overlaps) return false;
		last.backing_epoch = backing;
	}
	return true;
}

void ImageHeap::ExpandDiscoveryBounds(GuestPageFilter& filter, const Discovery& last) noexcept {
	filter.Expand(last.data);
	filter.Expand(last.metadata);
}

void ImageHeap::RebuildDccSettledBounds() noexcept {
	m_dcc_settled_filter.Reset();
	for (const auto& entry: m_dcc_settled) {
		ExpandDiscoveryBounds(m_dcc_settled_filter, entry.last);
	}
}

void ImageHeap::ExpandWatchedBounds(GuestPageFilter& filter, const Discovery& last,
                                    const TextureCache::ColorClearWatchAliases& aliases) noexcept {
	ExpandDiscoveryBounds(filter, last);
	for (uint8_t i = 0; i < aliases.count; ++i) {
		filter.Expand(aliases.ranges[i]);
	}
}

void ImageHeap::RebuildDccWatchedBounds() noexcept {
	m_dcc_watched_filter.Reset();
	for (const auto& entry: m_dcc_watched) {
		ExpandWatchedBounds(m_dcc_watched_filter, entry.last, entry.watch_aliases);
	}
}

void ImageHeap::RebuildHeldBounds() noexcept {
	m_held_filter.Reset();
	m_held_has_unsoled = false;
	for (const auto& entry: m_held) {
		ExpandDiscoveryBounds(m_held_filter, entry);
		if (!entry.sole_image) {
			m_held_has_unsoled = true;
		}
	}
}

void ImageHeap::LogRebindStats() {
	if (m_rebind_stats.window_ns != 0 && (m_rebind_stats.rebinds & 255u) != 0u) {
		return;
	}
	const auto now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                             std::chrono::steady_clock::now().time_since_epoch())
	                                             .count());
	if (m_rebind_stats.window_ns == 0) {
		m_rebind_stats.window_ns = now;
		return;
	}
	if (now - m_rebind_stats.window_ns < 10'000'000'000ull) {
		return;
	}
	const auto seconds = static_cast<double>(now - m_rebind_stats.window_ns) / 1e9;
	const auto taken   = m_rebind_stats;
	m_rebind_stats     = {.window_ns = now};
	if (taken.rebinds == 0) {
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-image-heap-rebind] summary of the last {:.0f} s: rebinds={} changes={} away_pending={} pending={} "
	    "writes={} dcc_settled={} (skips={} scans={}) dcc_watched={} (skips={} scans={}) dcc_active={} (checks={} skips={} "
	    "sf_hot={} sf_ep={} sf_sole={} sf_alias={} sf_unreg={} sf_did={} sf_tgt={} sf_noep={} "
	    "dh_inv={} dh_tgt={} dh_ver={} dh_ep={} dh_gpu={} dh_cpu={}) held={} (skips={} scans={}) "
	    "elements={}\n",
	    seconds, taken.rebinds, taken.changes, taken.away_pending, taken.pending, taken.writes,
	    m_dcc_settled.size(), taken.dcc_settled_skips, taken.dcc_settled_scans, m_dcc_watched.size(),
	    taken.dcc_watched_skips, taken.dcc_watched_scans, m_dcc_active.size(),
	    taken.dcc_active_checks, taken.dcc_active_skips, taken.dcc_stamp_fail_hot, taken.dcc_stamp_fail_epoch,
	    taken.dcc_stamp_fail_sole, taken.dcc_stamp_fail_alias, taken.dcc_stamp_fail_unreg, taken.dcc_stamp_fail_did,
	    taken.dcc_stamp_fail_tgt, taken.dcc_stamp_fail_noep, taken.dcc_hold_fail_inv, taken.dcc_hold_fail_tgt,
	    taken.dcc_hold_fail_ver, taken.dcc_hold_fail_ep, taken.dcc_hold_fail_gpu, taken.dcc_hold_fail_cpu,
	    m_held.size(), taken.held_skips, taken.held_scans, m_elements.size()));
}

bool ImageHeap::ReuseDcc(DccEntry& entry, bool& settled, bool& watched, RangeEpochCache* epoch_cache) {
	watched = false;
	if (!RangeUnchanged(entry.last, epoch_cache)) return false;
	auto& textures = m_context.GetTextureCache();
	const auto& desc = entry.desc;
	uint64_t    uploads = 0;
	{
		Common::ScopedLock lock {textures.m_lock};
		auto& image = textures.m_slot_images[entry.last.sole_image];
		if (image.serial != m_elements[entry.last.index].serial ||
		    !CoversColorMetadataSurface(image.info, image.color_metadata_base, desc.info) ||
		    textures.m_surface_metas.contains(desc.info.metadata.range.address))
			return false;
		uploads = image.uploads;
	}
	bool watched_fast = false;
	settled = textures.ColorClearSettled(desc, entry.clear_memo);
	if (!settled) {
		auto fail = TextureCache::ColorClearFailReason::None;
		if (!textures.ColorClearApplied(entry.last.sole_image, desc, nullptr, &fail, nullptr, nullptr,
		                                &watched_fast, nullptr, &entry.watch_aliases)) {
			const bool written = fail == TextureCache::ColorClearFailReason::VerDiff ||
			                     fail == TextureCache::ColorClearFailReason::GpuEpoch;
			if (!written || entry.frame != m_frame || entry.uploads != uploads || m_verify_discovery) return false;
			const auto overlaps = [](const GuestRange& range, uint64_t start, uint64_t size) {
				return start < range.End() && range.address < start + size;
			};
			bool       cleared = false;
			const bool known   = textures.ForEachColorClearChangeSince(entry.clears, [&](uint64_t start, uint64_t size) {
				cleared |= overlaps(entry.last.data, start, size) || overlaps(entry.last.metadata, start, size);
			});
			if (!known || cleared) return false;
			++m_cost.deferred;
		}
	}
	watched = !settled && watched_fast;
	entry.uploads = uploads;
	textures.GetImage(entry.last.sole_image).tick_accessed_last = textures.m_gc_tick;
	return true;
}

uint64_t ImageHeap::CpuEpochOf(const Discovery& last) {
	return CpuEpochOfRanges(m_context.GetBufferCache(), last.data, last.metadata);
}

ImageHeap::DccStamp ImageHeap::StampDcc(const DccEntry& entry) {
	DccStamp stamp;
	const auto&  element      = m_elements[entry.last.index];
	const auto   target_image = entry.last.sole_image ? entry.last.sole_image : element.image;
	if (m_verify_discovery || !target_image || target_image != element.image || element.evicting ||
	    entry.last.image_epoch == 0) {
		++m_rebind_stats.dcc_stamp_fail_noep;
		return stamp;
	}
	auto&       textures = m_context.GetTextureCache();
	auto&       buffers  = m_context.GetBufferCache();
	const auto* image      = textures.m_slot_images.try_get(target_image);
	if (image == nullptr || image->serial != element.serial) return stamp;
	const uint64_t global_cpu = RegionManager::CpuDirtyEpoch();
	uint64_t       cpu        = CpuEpochOf(entry.last);
	if (!entry.last.sole_image) {
		if (textures.HasHotPages()) {
			++m_rebind_stats.dcc_stamp_fail_hot;
			return {};
		}
		if (!image->registered) {
			++m_rebind_stats.dcc_stamp_fail_unreg;
			return {};
		}
		if (image->depth_id) {
			++m_rebind_stats.dcc_stamp_fail_did;
			return {};
		}
		if (image->binding.is_target || image->pending_htile_clear.load(std::memory_order_acquire)) {
			++m_rebind_stats.dcc_stamp_fail_tgt;
			return {};
		}
		if (entry.last.image_epoch != textures.ImageSetEpoch() ||
		    entry.last.mapping_epoch != m_context.MappingEpoch() ||
		    entry.last.backing_epoch != LibKernel::Memory::BackingEpoch()) {
			++m_rebind_stats.dcc_stamp_fail_epoch;
			return {};
		}
		std::vector<std::pair<uint64_t, uint64_t>> backing_tmp;
		const auto add_backing = [&](GuestRange range) -> bool {
			if (range.Empty()) return true;
			const auto share = LibKernel::Memory::SoleBackingStamp(range.address, range.size, nullptr);
			if (share == LibKernel::Memory::BackingShare::Sole) return true;
			if (share != LibKernel::Memory::BackingShare::Aliased) return false;
			const auto resolved = LibKernel::Memory::CollectBackingAliases(
			    range.address, range.size, backing_tmp, nullptr, MaxStampBackingAliases);
			if (resolved != LibKernel::Memory::BackingShare::Aliased || backing_tmp.empty()) return false;
			for (const auto& [addr, len]: backing_tmp) {
				const GuestRange alias_range {addr, len};
				if (alias_range.Empty() || alias_range == range) continue;
				bool seen = false;
				for (uint8_t k = 0; k < stamp.backing_alias_count; ++k) {
					if (stamp.backing_aliases[k] == alias_range) {
						seen = true;
						break;
					}
				}
				if (seen) continue;
				if (stamp.backing_alias_count >= MaxStampBackingAliases) return false;
				stamp.backing_aliases[stamp.backing_alias_count++] = alias_range;
			}
			return true;
		};
		if (!add_backing(entry.last.data) || !add_backing(entry.last.metadata) ||
		    !add_backing(image->info.data) || !add_backing(image->info.metadata.range)) {
			++m_rebind_stats.dcc_stamp_fail_sole;
			return {};
		}
		stamp.aliased    = true;
		stamp.image_data = image->info.data;
		stamp.image_meta = image->info.metadata.range;
		if (image->info.data != entry.last.data || image->info.metadata.range != entry.last.metadata) {
			cpu += CpuEpochOfRanges(buffers, image->info.data, image->info.metadata.range);
		}
		bool unsupported = false;
		std::array<GuestRange, MaxStampAliases> alias_data {};
		std::array<GuestRange, MaxStampAliases> alias_meta {};
		{
			Common::ScopedLock lock {textures.m_lock};
			const auto add_region = [&](const GuestRange& region) KYTY_REQUIRES(textures.m_lock) {
				if (unsupported || region.size == 0) return;
				textures.ForEachImageInRegion(region.address, region.size, [&](ImageId id, Image& owner) {
					if (unsupported || id == target_image) return;
					for (uint8_t i = 0; i < stamp.alias_count; ++i) {
						if (stamp.aliases[i].id == id) return;
					}
					if (stamp.alias_count >= MaxStampAliases || owner.depth_id) {
						unsupported = true;
						return;
					}
					const auto idx = stamp.alias_count++;
					stamp.aliases[idx] = {id, owner.serial, owner.ContentVersion(), owner.uploads};
					alias_data[idx]    = owner.info.data;
					alias_meta[idx]    = owner.info.metadata.range;
				});
			};
			add_region(entry.last.data);
			if (entry.last.metadata.size != 0) add_region(entry.last.metadata);
			if (image->info.data != entry.last.data) add_region(image->info.data);
			if (image->info.metadata.range.size != 0 && image->info.metadata.range != entry.last.metadata) {
				add_region(image->info.metadata.range);
			}
		}
		const bool allow_zero_aliases = image->info.IsDepth() || image->info.HasStencil();
		if (unsupported || (!allow_zero_aliases && stamp.alias_count == 0)) {
			++m_rebind_stats.dcc_stamp_fail_alias;
			return {};
		}
		for (uint8_t i = 0; i < stamp.alias_count; ++i) {
			if (!add_backing(alias_data[i]) || !add_backing(alias_meta[i])) {
				++m_rebind_stats.dcc_stamp_fail_sole;
				return {};
			}
			cpu += CpuEpochOfRanges(buffers, alias_data[i], alias_meta[i]);
		}
		for (uint8_t i = 0; i < stamp.backing_alias_count; ++i) {
			const auto& extra = stamp.backing_aliases[i];
			cpu += buffers.CpuDirtyEpoch(extra.address, extra.size);
		}
		std::sort(stamp.aliases.begin(), stamp.aliases.begin() + stamp.alias_count,
		          [](const DccStampAlias& a, const DccStampAlias& b) { return a.id < b.id; });
	}
	stamp.image     = target_image;
	stamp.content   = image->ContentVersion();
	stamp.uploads   = image->uploads;
	stamp.gpu       = buffers.GpuWriteGeneration();
	stamp.clears    = textures.ColorClearEpoch();
	stamp.metas     = textures.SurfaceMetaInsertEpoch();
	stamp.hot       = textures.HotPromotionCount();
	stamp.hot_pages  = textures.HasHotPages();
	stamp.cpu        = cpu;
	stamp.global_cpu = global_cpu;
	stamp.gc         = textures.m_gc_tick;
	stamp.frame     = m_frame;
	stamp.valid     = true;
	return stamp;
}

bool ImageHeap::DccStampHolds(DccEntry& entry, RangeEpochCache* epoch_cache) {
	auto&       stamp          = entry.stamp;
	const auto& element        = m_elements[entry.last.index];
	const auto  expected_image = stamp.aliased ? element.image : entry.last.sole_image;
	if (!stamp.valid || stamp.frame != m_frame || stamp.image != expected_image ||
	    stamp.image != element.image || element.evicting || m_verify_discovery) {
		++m_rebind_stats.dcc_hold_fail_inv;
		return false;
	}
	if (stamp.aliased && entry.last.sole_image) {
		++m_rebind_stats.dcc_hold_fail_inv;
		return false;
	}
	auto& textures = m_context.GetTextureCache();
	if (stamp.hot_pages != textures.HasHotPages() || stamp.hot != textures.HotPromotionCount()) {
		++m_rebind_stats.dcc_hold_fail_ep;
		return false;
	}
	const auto* image = textures.m_slot_images.try_get(stamp.image);
	if (image == nullptr || image->serial != element.serial) {
		++m_rebind_stats.dcc_hold_fail_inv;
		return false;
	}
	if (image->binding.is_target || image->pending_htile_clear.load(std::memory_order_acquire)) {
		++m_rebind_stats.dcc_hold_fail_tgt;
		return false;
	}
	if (image->ContentVersion() != stamp.content || image->uploads != stamp.uploads) {
		++m_rebind_stats.dcc_hold_fail_ver;
		return false;
	}
	std::array<GuestRange, MaxStampAliases> alias_data {};
	std::array<GuestRange, MaxStampAliases> alias_meta {};
	const auto& last     = entry.last;
	const auto  overlaps = [&](const std::pair<uint64_t, uint64_t>& change) {
		const GuestRange range {change.first, change.second};
		if (range.size == 0) return false;
		if (ImageRangeOverlaps(last.data, range) ||
		    (last.metadata.size != 0 && ImageRangeOverlaps(last.metadata, range))) {
			return true;
		}
		if (stamp.aliased) {
			if ((stamp.image_data.size != 0 && ImageRangeOverlaps(stamp.image_data, range)) ||
			    (stamp.image_meta.size != 0 && ImageRangeOverlaps(stamp.image_meta, range))) {
				return true;
			}
			for (uint8_t i = 0; i < stamp.alias_count; ++i) {
				if (ImageRangeOverlaps(alias_data[i], range) ||
				    (alias_meta[i].size != 0 && ImageRangeOverlaps(alias_meta[i], range))) {
					return true;
				}
			}
			for (uint8_t i = 0; i < stamp.backing_alias_count; ++i) {
				if (ImageRangeOverlaps(stamp.backing_aliases[i], range)) {
					return true;
				}
			}
		}
		return false;
	};
	if (stamp.aliased) {
		if (image->info.data != stamp.image_data || image->info.metadata.range != stamp.image_meta) {
			return false;
		}
		for (uint8_t i = 0; i < stamp.alias_count; ++i) {
			const auto& alias     = stamp.aliases[i];
			const auto* alias_img = textures.m_slot_images.try_get(alias.id);
			if (alias_img == nullptr || alias_img->serial != alias.serial ||
			    alias_img->ContentVersion() != alias.content || alias_img->uploads != alias.uploads ||
			    alias_img->binding.is_target || alias_img->pending_htile_clear.load(std::memory_order_acquire)) {
				return false;
			}
			alias_data[i] = alias_img->info.data;
			alias_meta[i] = alias_img->info.metadata.range;
		}
		const auto images = textures.ImageSetEpoch();
		if (images != entry.last.image_epoch) {
			bool known    = false;
			bool conflict = false;
			if (epoch_cache != nullptr) {
				if (!epoch_cache->img_valid || epoch_cache->img_from != entry.last.image_epoch ||
				    epoch_cache->img_to != images) {
					m_image_set_changes.clear();
					epoch_cache->img_known = textures.ForEachImageSetChangeSince(
					    entry.last.image_epoch, [&](uint64_t start, uint64_t size) {
						    m_image_set_changes.emplace_back(start, size);
					    });
					epoch_cache->img_from  = entry.last.image_epoch;
					epoch_cache->img_to    = images;
					epoch_cache->img_valid = true;
				}
				known    = epoch_cache->img_known;
				conflict = std::ranges::any_of(m_image_set_changes, overlaps);
			} else {
				known = textures.ForEachImageSetChangeSince(entry.last.image_epoch, [&](uint64_t start, uint64_t size) {
					conflict |= overlaps({start, size});
				});
			}
			if (!known || conflict) return false;
			entry.last.image_epoch = images;
		}
		const auto mappings = m_context.MappingEpoch();
		if (mappings != entry.last.mapping_epoch) {
			const auto range_unmapped = [&](const GuestRange& r) {
				return r.size != 0 && m_context.UnmappedSince(entry.last.mapping_epoch, r.address, r.size);
			};
			if (range_unmapped(last.data) || range_unmapped(last.metadata) ||
			    range_unmapped(stamp.image_data) || range_unmapped(stamp.image_meta)) {
				return false;
			}
			for (uint8_t i = 0; i < stamp.alias_count; ++i) {
				if (range_unmapped(alias_data[i]) || range_unmapped(alias_meta[i])) return false;
			}
			for (uint8_t i = 0; i < stamp.backing_alias_count; ++i) {
				if (range_unmapped(stamp.backing_aliases[i])) return false;
			}
			entry.last.mapping_epoch = mappings;
		}
		const auto backing = LibKernel::Memory::BackingEpoch();
		if (backing != entry.last.backing_epoch) {
			bool known    = false;
			bool conflict = false;
			if (epoch_cache != nullptr) {
				if (!epoch_cache->bak_valid || epoch_cache->bak_from != entry.last.backing_epoch ||
				    epoch_cache->bak_to != backing) {
					m_cached_backing_changes.clear();
					epoch_cache->bak_known =
					    LibKernel::Memory::BackingChangesSince(entry.last.backing_epoch, m_cached_backing_changes);
					epoch_cache->bak_from  = entry.last.backing_epoch;
					epoch_cache->bak_to    = backing;
					epoch_cache->bak_valid = true;
				}
				known    = epoch_cache->bak_known;
				conflict = std::ranges::any_of(m_cached_backing_changes, overlaps);
			} else {
				m_backing_changes.clear();
				known = LibKernel::Memory::BackingChangesSince(entry.last.backing_epoch, m_backing_changes);
				if (known) conflict = std::ranges::any_of(m_backing_changes, overlaps);
			}
			if (!known || conflict) return false;
			entry.last.backing_epoch = backing;
		}
	} else if (!RangeUnchanged(entry.last, epoch_cache)) {
		++m_rebind_stats.dcc_hold_fail_ep;
		return false;
	}
	const auto unchanged = [&](EpochChanges& changes, uint64_t& since, uint64_t now, const auto& collect) {
		if (since == now) return true;
		if (!changes.valid || changes.from != since || changes.to != now) {
			changes.ranges.clear();
			changes.known = collect(since, changes.ranges);
			changes.from  = since;
			changes.to    = now;
			changes.valid = true;
		}
		if (!changes.known || std::ranges::any_of(changes.ranges, overlaps)) return false;
		since = now;
		return true;
	};
	using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;
	if (!unchanged(m_dcc_clear_changes, stamp.clears, textures.ColorClearEpoch(), [&](uint64_t since, Ranges& ranges) {
		    return textures.ForEachColorClearChangeSince(since, [&](uint64_t start, uint64_t size) { ranges.emplace_back(start, size); });
	    })) {
		++m_rebind_stats.dcc_hold_fail_ep;
		return false;
	}
	if (!unchanged(m_dcc_meta_changes, stamp.metas, textures.SurfaceMetaInsertEpoch(), [&](uint64_t since, Ranges& ranges) {
		    return textures.ForEachSurfaceMetaInsertSince(since,
		                                                  [&](uint64_t start, uint64_t size) { ranges.emplace_back(start, size); });
	    })) {
		++m_rebind_stats.dcc_hold_fail_ep;
		return false;
	}
	auto& buffers = m_context.GetBufferCache();
	if (const auto gpu = buffers.GpuWriteGeneration(); gpu != stamp.gpu) {
		if (!buffers.GpuUnwrittenSince(stamp.gpu, last.data.address, last.data.size) ||
		    (last.metadata.size != 0 && !buffers.GpuUnwrittenSince(stamp.gpu, last.metadata.address, last.metadata.size))) {
			++m_rebind_stats.dcc_hold_fail_gpu;
			return false;
		}
		if (stamp.aliased) {
			if ((stamp.image_data.size != 0 && !buffers.GpuUnwrittenSince(stamp.gpu, stamp.image_data.address, stamp.image_data.size)) ||
			    (stamp.image_meta.size != 0 && !buffers.GpuUnwrittenSince(stamp.gpu, stamp.image_meta.address, stamp.image_meta.size))) {
				++m_rebind_stats.dcc_hold_fail_gpu;
				return false;
			}
			for (uint8_t i = 0; i < stamp.alias_count; ++i) {
				if (!buffers.GpuUnwrittenSince(stamp.gpu, alias_data[i].address, alias_data[i].size) ||
				    (alias_meta[i].size != 0 &&
				     !buffers.GpuUnwrittenSince(stamp.gpu, alias_meta[i].address, alias_meta[i].size))) {
					++m_rebind_stats.dcc_hold_fail_gpu;
					return false;
				}
			}
			for (uint8_t i = 0; i < stamp.backing_alias_count; ++i) {
				const auto& extra = stamp.backing_aliases[i];
				if (!buffers.GpuUnwrittenSince(stamp.gpu, extra.address, extra.size)) {
					++m_rebind_stats.dcc_hold_fail_gpu;
					return false;
				}
			}
		}
		stamp.gpu = gpu;
	}
	if (const auto global_cpu = RegionManager::CpuDirtyEpoch(); global_cpu != stamp.global_cpu) {
		uint64_t cpu = CpuEpochOf(last);
		if (stamp.aliased) {
			if (stamp.image_data != last.data || stamp.image_meta != last.metadata) {
				cpu += CpuEpochOfRanges(buffers, stamp.image_data, stamp.image_meta);
			}
			for (uint8_t i = 0; i < stamp.alias_count; ++i) {
				cpu += CpuEpochOfRanges(buffers, alias_data[i], alias_meta[i]);
			}
			for (uint8_t i = 0; i < stamp.backing_alias_count; ++i) {
				const auto& extra = stamp.backing_aliases[i];
				cpu += buffers.CpuDirtyEpoch(extra.address, extra.size);
			}
		}
		if (cpu != stamp.cpu) {
			++m_rebind_stats.dcc_hold_fail_cpu;
			return false;
		}
		stamp.global_cpu = global_cpu;
	}
	if (stamp.gc != textures.m_gc_tick) {
		textures.GetImage(stamp.image).tick_accessed_last = textures.m_gc_tick;
		stamp.gc                                          = textures.m_gc_tick;
	}
	return true;
}

void ImageHeap::Rebind(RenderExecutor& executor) {
	KYTY_PROFILER_FUNCTION();
	KYTY_FRAME_STAGE(ImageHeap);
	++m_rebind_stats.rebinds;
	auto& textures = m_context.GetTextureCache();
	auto& buffers  = m_context.GetBufferCache();
	auto& cost     = CostOf(m_context.GetCommandScheduler().CurrentTick());
	++cost.rebinds;
	auto       mark = CommandRecorder::RecordedBarriers();
	const auto lap  = [&](uint64_t& into) {
		const auto now = CommandRecorder::RecordedBarriers();
		into += now - mark;
		mark = now;
	};
	if (m_check) FinishChecks();
	TakeChanges();
	m_rebind_stats.changes += m_changes.size();
	cost.changes += m_changes.size();
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) {
			auto& image = textures.m_slot_images[id];
			if (change.layout_only && !image.HasPendingHtileClear() && image.stencil_ids.empty()) {
				image.tick_accessed_last = textures.m_gc_tick;
			} else {
				++cost.updates;
				textures.UpdateImage(id);
				if (const auto stencil = textures.FindStencilPlane(image, image.info.stencil)) {
					textures.UpdateImage(stencil);
				}
			}
			m_away.emplace_back(change.serial, id);
		}
		return static_cast<bool>(id);
	});
	lap(cost.update_barriers);
	bool stale = ForEachChanged([&](uint32_t index) { Mark(index, State::Stale); });
	const auto resolve = [&](const Element& element) {
		const auto& profile        = m_profiles[element.key.profile];
		auto        resource       = IR::ImageHeapResource(profile, element.kind);
		resource.conversion_format = profile.conversion_format;
		return executor.ResolveTexture(resource, element.key.value, element.speculative);
	};
	RangeEpochCache epoch_cache {};
	const auto      retry = [&](Discovery& last, DccEntry* dcc, bool* settled_out = nullptr,
	                            RangeEpochCache* cache = nullptr, bool* watched_out = nullptr,
	                            bool* resolved_out = nullptr) {
		if (settled_out != nullptr) *settled_out = false;
		if (watched_out != nullptr) *watched_out = false;
		if (resolved_out != nullptr) *resolved_out = false;
		const auto index = last.index;
		const auto& element = m_elements[index];
		if (element.generation != last.generation || element.state != State::Live || element.freed) return true;
		if (element.evicting) return false;
		bool settled = false;
		bool watched = false;
		const bool kept = dcc != nullptr ? ReuseDcc(*dcc, settled, watched, cache) : [&] {
			if (!RangeUnchanged(last, cache)) return false;
			Common::ScopedLock lock {textures.m_lock};
			const auto* holder = textures.m_slot_images.try_get(last.sole_image);
			return last.image_epoch == textures.ImageSetEpoch() && holder != nullptr && holder->registered &&
			       holder->heap_refs.load(std::memory_order_relaxed) != 0 &&
			       (holder->HasGpuContent() || holder->binding.is_target || holder->binding.shader_write);
		}();
		if (settled_out != nullptr) *settled_out = settled;
		if (watched_out != nullptr) *watched_out = watched;
		if (kept && !m_verify_discovery) return false;
		if (resolved_out != nullptr) *resolved_out = true;
		++cost.resolves;
		const auto mappings = m_context.MappingEpoch();
		const auto backing = LibKernel::Memory::BackingEpoch();
		const auto binding = resolve(element);
		const bool same = binding.image_id == element.image &&
		                  (!element.image || textures.m_slot_images[element.image].serial == element.serial);
		const bool leaves = !element.image && binding.desc.info.data.Empty();
		if (kept && (!same || leaves || last.data != binding.desc.info.data ||
		             last.metadata != binding.desc.info.metadata.range ||
		             (dcc != nullptr && dcc->desc.view_info != binding.desc.view_info))) {
			EXIT("Image heap discovery disagrees at slot %u", index);
		}
		if (same) {
			if (!leaves) {
				last = RecordDiscovery(index, binding.desc, binding.image_id, mappings, backing);
				if (dcc != nullptr) {
					dcc->desc       = binding.desc;
					dcc->clear_memo = 0;
					dcc->frame      = m_frame;
					dcc->clears     = textures.ColorClearEpoch();
					const auto* image = binding.image_id ? textures.m_slot_images.try_get(binding.image_id) : nullptr;
					dcc->uploads      = image != nullptr ? image->uploads : 0u;
				}
			}
			return leaves;
		}
		Mark(index, State::Stale);
		stale = true;
		return true;
	};
	const auto settled_matches = [&](uint64_t image_epoch, uint64_t mapping_epoch, uint64_t backing_epoch,
	                                 uint64_t clear_epoch, uint64_t meta_epoch, uint64_t gc_tick) {
		return image_epoch == m_dcc_settled_image_epoch && mapping_epoch == m_dcc_settled_mapping_epoch &&
		       backing_epoch == m_dcc_settled_backing_epoch && clear_epoch == m_dcc_settled_clear_epoch &&
		       meta_epoch == m_dcc_settled_meta_epoch && gc_tick == m_dcc_settled_gc_tick;
	};
	const auto capture_settled_epochs = [&](uint64_t image_epoch, uint64_t mapping_epoch, uint64_t backing_epoch,
	                                        uint64_t clear_epoch, uint64_t meta_epoch, uint64_t gc_tick) {
		m_dcc_settled_image_epoch   = image_epoch;
		m_dcc_settled_mapping_epoch = mapping_epoch;
		m_dcc_settled_backing_epoch = backing_epoch;
		m_dcc_settled_clear_epoch   = clear_epoch;
		m_dcc_settled_meta_epoch    = meta_epoch;
		m_dcc_settled_gc_tick       = gc_tick;
		m_dcc_settled_dirty         = false;
	};
	const auto collect_overlap_changes = [&](const GuestPageFilter& filter, uint64_t& cur_img, uint64_t prev_img,
	                                           uint64_t& cur_map, uint64_t prev_map, uint64_t& cur_bak, uint64_t prev_bak,
	                                           uint64_t& cur_clr, uint64_t prev_clr, uint64_t& cur_meta, uint64_t prev_meta) {
		bool full_scan = filter.Empty();
		m_dcc_dirty_ranges.clear();
		const auto add = [&](uint64_t start, uint64_t size) {
			if (size != 0 && filter.Overlaps({start, size})) {
				m_dcc_dirty_ranges.push_back({start, size});
			}
		};
		if (cur_img != prev_img) {
			if (!textures.ForEachImageSetChangeSince(prev_img, add)) full_scan = true;
		}
		if (cur_map != prev_map) {
			if (!m_context.ForEachUnmapSince(prev_map, add)) full_scan = true;
		}
		if (cur_bak != prev_bak) {
			m_backing_changes.clear();
			if (!LibKernel::Memory::BackingChangesSince(prev_bak, m_backing_changes)) {
				full_scan = true;
			} else {
				for (const auto& ch: m_backing_changes) add(ch.first, ch.second);
			}
		}
		if (cur_clr != prev_clr) {
			if (!textures.ForEachColorClearChangeSince(prev_clr, add)) full_scan = true;
		}
		if (cur_meta != prev_meta) {
			if (!textures.ForEachSurfaceMetaInsertSince(prev_meta, add)) full_scan = true;
		}
		return full_scan;
	};
	std::vector<DccEntry> demoted;
	{
		auto       image_epoch   = textures.ImageSetEpoch();
		auto       mapping_epoch = m_context.MappingEpoch();
		auto       backing_epoch = LibKernel::Memory::BackingEpoch();
		auto       clear_epoch   = textures.ColorClearEpoch();
		auto       meta_epoch    = textures.SurfaceMetaInsertEpoch();
		const auto gc_tick       = textures.m_gc_tick;
		if (!m_dcc_settled.empty()) {
			bool full_scan = m_verify_discovery;
			if (!full_scan) {
				full_scan = collect_overlap_changes(
				    m_dcc_settled_filter, image_epoch, m_dcc_settled_image_epoch, mapping_epoch,
				    m_dcc_settled_mapping_epoch, backing_epoch, m_dcc_settled_backing_epoch, clear_epoch,
				    m_dcc_settled_clear_epoch, meta_epoch, m_dcc_settled_meta_epoch);
			}
			if (!full_scan && m_dcc_dirty_ranges.empty() && !m_dcc_settled_dirty) {
				if (gc_tick != m_dcc_settled_gc_tick) {
					for (const auto& entry: m_dcc_settled) {
						textures.GetImage(entry.last.sole_image).tick_accessed_last = gc_tick;
					}
				}
				capture_settled_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gc_tick);
				++m_rebind_stats.dcc_settled_skips;
			} else if (full_scan) {
				++m_rebind_stats.dcc_settled_scans;
				const size_t before = m_dcc_settled.size();
				std::erase_if(m_dcc_settled, [&](DccEntry& entry) {
					bool settled = false;
					if (retry(entry.last, &entry, &settled, &epoch_cache)) {
						m_elements[entry.last.index].dcc_settled = false;
						return true;
					}
					if (!settled || m_verify_discovery) {
						m_elements[entry.last.index].dcc_settled = false;
						entry.stamp                              = {};
						demoted.push_back(std::move(entry));
						return true;
					}
					return false;
				});
				if (m_dcc_settled.size() != before) RebuildDccSettledBounds();
				capture_settled_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gc_tick);
			} else {
				++m_rebind_stats.dcc_settled_scans;
				m_dcc_dirty_indices.clear();
				for (size_t i = 0; i < m_dcc_settled.size(); ++i) {
					auto&       entry           = m_dcc_settled[i];
					const auto& el              = m_elements[entry.last.index];
					const bool  element_changed = el.generation != entry.last.generation || el.state != State::Live ||
					                              el.freed || el.evicting;
					const bool  range_hit       = RangeOverlapsAny(entry.last.data, m_dcc_dirty_ranges) ||
					                              RangeOverlapsAny(entry.last.metadata, m_dcc_dirty_ranges);
					if (!element_changed && !range_hit) {
						entry.last.image_epoch   = image_epoch;
						entry.last.mapping_epoch = mapping_epoch;
						entry.last.backing_epoch = backing_epoch;
						if (gc_tick != m_dcc_settled_gc_tick) {
							textures.GetImage(entry.last.sole_image).tick_accessed_last = gc_tick;
						}
						continue;
					}
					m_dcc_dirty_indices.push_back(i);
				}
				std::vector<size_t> remove_indices;
				for (const size_t i: m_dcc_dirty_indices) {
					auto& entry   = m_dcc_settled[i];
					bool  settled = false;
					if (retry(entry.last, &entry, &settled, &epoch_cache)) {
						m_elements[entry.last.index].dcc_settled = false;
						remove_indices.push_back(i);
					} else if (!settled) {
						m_elements[entry.last.index].dcc_settled = false;
						entry.stamp                              = {};
						demoted.push_back(std::move(entry));
						remove_indices.push_back(i);
					}
				}
				if (!remove_indices.empty()) {
					EraseSortedIndices<DccEntry>(m_dcc_settled, remove_indices);
					RebuildDccSettledBounds();
				}
				capture_settled_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gc_tick);
			}
		}
	}
	const auto watched_matches = [&](uint64_t image_epoch, uint64_t mapping_epoch, uint64_t backing_epoch,
	                                 uint64_t clear_epoch, uint64_t meta_epoch, uint64_t gpu_epoch,
	                                 uint64_t hot_gen, uint64_t clear_watch, uint64_t change, uint64_t gc_tick) {
		return image_epoch == m_dcc_watched_image_epoch && mapping_epoch == m_dcc_watched_mapping_epoch &&
		       backing_epoch == m_dcc_watched_backing_epoch && clear_epoch == m_dcc_watched_clear_epoch &&
		       meta_epoch == m_dcc_watched_meta_epoch && gpu_epoch == m_dcc_watched_gpu_epoch &&
		       hot_gen == m_dcc_watched_hot_gen && clear_watch == m_dcc_watched_clear_watch &&
		       change == m_dcc_watched_change && gc_tick == m_dcc_watched_gc_tick;
	};
	const auto capture_watched_epochs = [&](uint64_t image_epoch, uint64_t mapping_epoch, uint64_t backing_epoch,
	                                        uint64_t clear_epoch, uint64_t meta_epoch, uint64_t gpu_epoch,
	                                        uint64_t hot_gen, uint64_t clear_watch, uint64_t change, uint64_t gc_tick) {
		m_dcc_watched_image_epoch   = image_epoch;
		m_dcc_watched_mapping_epoch = mapping_epoch;
		m_dcc_watched_backing_epoch = backing_epoch;
		m_dcc_watched_clear_epoch   = clear_epoch;
		m_dcc_watched_meta_epoch    = meta_epoch;
		m_dcc_watched_gpu_epoch     = gpu_epoch;
		m_dcc_watched_hot_gen       = hot_gen;
		m_dcc_watched_clear_watch   = clear_watch;
		m_dcc_watched_change        = change;
		m_dcc_watched_gc_tick       = gc_tick;
		m_dcc_watched_dirty         = false;
	};
	{
		auto       image_epoch   = textures.ImageSetEpoch();
		auto       mapping_epoch = m_context.MappingEpoch();
		auto       backing_epoch = LibKernel::Memory::BackingEpoch();
		auto       clear_epoch   = textures.ColorClearEpoch();
		auto       meta_epoch    = textures.SurfaceMetaInsertEpoch();
		const auto gpu_epoch     = buffers.GpuWriteGeneration();
		const auto hot_gen       = textures.HotPromotionCount();
		const auto clear_watch   = textures.DccWatchClearEpoch();
		const auto change        = Image::DccWatchedChangeEpoch();
		const auto gc_tick       = textures.m_gc_tick;
		const bool has_hot       = textures.HasHotPages();
		if (!m_dcc_watched.empty()) {
			const bool watched_change = change != m_dcc_watched_change;
			bool full_scan = m_verify_discovery || has_hot || hot_gen != m_dcc_watched_hot_gen ||
			                 clear_watch != m_dcc_watched_clear_watch;
			if (!full_scan) {
				full_scan = collect_overlap_changes(
				    m_dcc_watched_filter, image_epoch, m_dcc_watched_image_epoch, mapping_epoch,
				    m_dcc_watched_mapping_epoch, backing_epoch, m_dcc_watched_backing_epoch, clear_epoch,
				    m_dcc_watched_clear_epoch, meta_epoch, m_dcc_watched_meta_epoch);
				if (!full_scan && gpu_epoch != m_dcc_watched_gpu_epoch) {
					const bool known = buffers.ForEachGpuWriteSince(
					    m_dcc_watched_gpu_epoch, [&](uint64_t start, uint64_t size) {
						    if (size != 0 && m_dcc_watched_filter.Overlaps({start, size})) {
							    m_dcc_dirty_ranges.push_back({start, size});
						    }
					    });
					if (!known) full_scan = true;
				}
			}
			if (!full_scan && !watched_change && m_dcc_dirty_ranges.empty() && !m_dcc_watched_dirty) {
				if (gc_tick != m_dcc_watched_gc_tick) {
					for (const auto& entry: m_dcc_watched) {
						textures.GetImage(entry.last.sole_image).tick_accessed_last = gc_tick;
					}
				}
				capture_watched_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gpu_epoch,
				                       hot_gen, clear_watch, change, gc_tick);
				++m_rebind_stats.dcc_watched_skips;
			} else if (full_scan) {
				++m_rebind_stats.dcc_watched_scans;
				std::erase_if(m_dcc_watched, [&](DccEntry& entry) {
					bool settled = false;
					bool watched = false;
					if (retry(entry.last, &entry, &settled, &epoch_cache, &watched)) {
						m_elements[entry.last.index].dcc_watched = false;
						return true;
					}
					if (!watched || m_verify_discovery) {
						m_elements[entry.last.index].dcc_watched = false;
						entry.stamp                              = {};
						demoted.push_back(std::move(entry));
						return true;
					}
					return false;
				});
				RebuildDccWatchedBounds();
				const auto post_hot_gen     = textures.HotPromotionCount();
				const auto post_clear_watch = textures.DccWatchClearEpoch();
				const auto post_change      = Image::DccWatchedChangeEpoch();
				if (!textures.HasHotPages() && post_hot_gen == hot_gen &&
				    post_clear_watch == clear_watch && post_change == change) {
					capture_watched_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch,
					                       gpu_epoch, hot_gen, clear_watch, change, gc_tick);
				} else {
					m_dcc_watched_dirty = true;
				}
			} else {
				++m_rebind_stats.dcc_watched_scans;
				m_dcc_dirty_indices.clear();
				for (size_t i = 0; i < m_dcc_watched.size(); ++i) {
					auto&       entry           = m_dcc_watched[i];
					const auto& el              = m_elements[entry.last.index];
					const bool  element_changed = el.generation != entry.last.generation || el.state != State::Live ||
					                              el.freed || el.evicting;
					const auto* image           = textures.m_slot_images.try_get(entry.last.sole_image);
					const bool  image_changed   = image == nullptr || !image->registered || image->serial != el.serial ||
					                              !image->dcc_clear_watched.load(std::memory_order_acquire) ||
					                              image->uploads != entry.uploads;
					bool        range_hit       = !m_dcc_dirty_ranges.empty() &&
					                              (RangeOverlapsAny(entry.last.data, m_dcc_dirty_ranges) ||
					                               RangeOverlapsAny(entry.last.metadata, m_dcc_dirty_ranges));
					for (uint8_t a = 0; !range_hit && !m_dcc_dirty_ranges.empty() && a < entry.watch_aliases.count; ++a) {
						range_hit = RangeOverlapsAny(entry.watch_aliases.ranges[a], m_dcc_dirty_ranges);
					}
					if (!element_changed && !image_changed && !range_hit) {
						entry.last.image_epoch   = image_epoch;
						entry.last.mapping_epoch = mapping_epoch;
						entry.last.backing_epoch = backing_epoch;
						if (gc_tick != m_dcc_watched_gc_tick) {
							textures.GetImage(entry.last.sole_image).tick_accessed_last = gc_tick;
						}
						continue;
					}
					m_dcc_dirty_indices.push_back(i);
				}
				bool                bounds_dirty = false;
				std::vector<size_t> remove_indices;
				for (const size_t i: m_dcc_dirty_indices) {
					auto&      entry    = m_dcc_watched[i];
					const auto old_data = entry.last.data;
					const auto old_meta = entry.last.metadata;
					const auto old_cnt  = entry.watch_aliases.count;
					bool       settled  = false;
					bool       watched  = false;
					if (retry(entry.last, &entry, &settled, &epoch_cache, &watched)) {
						m_elements[entry.last.index].dcc_watched = false;
						remove_indices.push_back(i);
					} else if (!watched) {
						m_elements[entry.last.index].dcc_watched = false;
						entry.stamp                              = {};
						demoted.push_back(std::move(entry));
						remove_indices.push_back(i);
					} else if (entry.last.data != old_data || entry.last.metadata != old_meta ||
					           entry.watch_aliases.count != old_cnt) {
						bounds_dirty = true;
					}
				}
				if (!remove_indices.empty()) {
					EraseSortedIndices<DccEntry>(m_dcc_watched, remove_indices);
					bounds_dirty = true;
				}
				if (bounds_dirty) {
					RebuildDccWatchedBounds();
				}
				const auto post_hot_gen     = textures.HotPromotionCount();
				const auto post_clear_watch = textures.DccWatchClearEpoch();
				const auto post_change      = Image::DccWatchedChangeEpoch();
				if (!textures.HasHotPages() && post_hot_gen == hot_gen &&
				    post_clear_watch == clear_watch && post_change == change) {
					capture_watched_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch,
					                       gpu_epoch, hot_gen, clear_watch, change, gc_tick);
				} else {
					m_dcc_watched_dirty = true;
				}
			}
		}
	}
	std::erase_if(m_dcc_active, [&](DccEntry& entry) {
		const auto& element = m_elements[entry.last.index];
		if (element.generation == entry.last.generation && element.state == State::Live && !element.freed &&
		    DccStampHolds(entry, &epoch_cache)) {
			++m_rebind_stats.dcc_active_skips;
			return false;
		}
		++m_rebind_stats.dcc_active_checks;
		++cost.dcc;
		auto       pre_image_epoch   = textures.ImageSetEpoch();
		auto       pre_mapping_epoch = m_context.MappingEpoch();
		auto       pre_backing_epoch = LibKernel::Memory::BackingEpoch();
		auto       pre_clear_epoch   = textures.ColorClearEpoch();
		auto       pre_meta_epoch    = textures.SurfaceMetaInsertEpoch();
		auto       pre_gpu_epoch     = buffers.GpuWriteGeneration();
		auto       pre_hot_gen       = textures.HotPromotionCount();
		auto       pre_clear_watch   = textures.DccWatchClearEpoch();
		auto       pre_change        = Image::DccWatchedChangeEpoch();
		auto       pre_gc_tick       = textures.m_gc_tick;
		bool       pre_has_hot       = textures.HasHotPages();
		bool       settled           = false;
		bool       watched           = false;
		bool       resolved          = false;
		if (retry(entry.last, &entry, &settled, &epoch_cache, &watched, &resolved)) return true;
		if (resolved) {
			auto post   = StampDcc(entry);
			entry.stamp = (post.valid && post.frame == m_frame) ? post : DccStamp {};
			if (!m_verify_discovery && entry.last.sole_image && entry.last.image_epoch != 0) {
				pre_image_epoch   = textures.ImageSetEpoch();
				pre_mapping_epoch = m_context.MappingEpoch();
				pre_backing_epoch = LibKernel::Memory::BackingEpoch();
				pre_clear_epoch   = textures.ColorClearEpoch();
				pre_meta_epoch    = textures.SurfaceMetaInsertEpoch();
				pre_gpu_epoch     = buffers.GpuWriteGeneration();
				pre_hot_gen       = textures.HotPromotionCount();
				pre_clear_watch   = textures.DccWatchClearEpoch();
				pre_change        = Image::DccWatchedChangeEpoch();
				pre_gc_tick       = textures.m_gc_tick;
				pre_has_hot       = textures.HasHotPages();
				bool post_settled = false;
				bool post_watched = false;
				if (ReuseDcc(entry, post_settled, post_watched, &epoch_cache)) {
					settled = post_settled;
					watched = post_watched;
				}
			}
		} else {
			entry.stamp = StampDcc(entry);
		}
		if (settled && !m_verify_discovery) {
			const auto image_epoch   = textures.ImageSetEpoch();
			const auto mapping_epoch = m_context.MappingEpoch();
			const auto backing_epoch = LibKernel::Memory::BackingEpoch();
			const auto clear_epoch   = textures.ColorClearEpoch();
			const auto meta_epoch    = textures.SurfaceMetaInsertEpoch();
			const auto gc_tick       = textures.m_gc_tick;
			if (m_dcc_settled.empty()) {
				capture_settled_epochs(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gc_tick);
				m_elements[entry.last.index].dcc_settled = true;
				ExpandDiscoveryBounds(m_dcc_settled_filter, entry.last);
				m_dcc_settled.push_back(std::move(entry));
				return true;
			}
			if (!m_dcc_settled_dirty &&
			    settled_matches(image_epoch, mapping_epoch, backing_epoch, clear_epoch, meta_epoch, gc_tick)) {
				m_elements[entry.last.index].dcc_settled = true;
				ExpandDiscoveryBounds(m_dcc_settled_filter, entry.last);
				m_dcc_settled.push_back(std::move(entry));
				return true;
			}
		}
		if (!settled && watched && !m_verify_discovery && !pre_has_hot) {
			const auto post_image_epoch   = textures.ImageSetEpoch();
			const auto post_mapping_epoch = m_context.MappingEpoch();
			const auto post_backing_epoch = LibKernel::Memory::BackingEpoch();
			const auto post_clear_epoch   = textures.ColorClearEpoch();
			const auto post_meta_epoch    = textures.SurfaceMetaInsertEpoch();
			const auto post_gpu_epoch     = buffers.GpuWriteGeneration();
			const auto post_hot_gen       = textures.HotPromotionCount();
			const auto post_clear_watch   = textures.DccWatchClearEpoch();
			const auto post_change        = Image::DccWatchedChangeEpoch();
			const auto post_gc_tick       = textures.m_gc_tick;
			if (!textures.HasHotPages() && post_image_epoch == pre_image_epoch &&
			    post_mapping_epoch == pre_mapping_epoch && post_backing_epoch == pre_backing_epoch &&
			    post_clear_epoch == pre_clear_epoch && post_meta_epoch == pre_meta_epoch &&
			    post_gpu_epoch == pre_gpu_epoch && post_hot_gen == pre_hot_gen &&
			    post_clear_watch == pre_clear_watch && post_change == pre_change && post_gc_tick == pre_gc_tick) {
				if (m_dcc_watched.empty()) {
					capture_watched_epochs(post_image_epoch, post_mapping_epoch, post_backing_epoch, post_clear_epoch,
					                       post_meta_epoch, post_gpu_epoch, post_hot_gen, post_clear_watch,
					                       post_change, post_gc_tick);
					m_elements[entry.last.index].dcc_watched = true;
					ExpandWatchedBounds(m_dcc_watched_filter, entry.last, entry.watch_aliases);
					m_dcc_watched.push_back(std::move(entry));
					return true;
				}
				if (!m_dcc_watched_dirty &&
				    watched_matches(post_image_epoch, post_mapping_epoch, post_backing_epoch, post_clear_epoch,
				                    post_meta_epoch, post_gpu_epoch, post_hot_gen, post_clear_watch, post_change,
				                    post_gc_tick)) {
					m_elements[entry.last.index].dcc_watched = true;
					ExpandWatchedBounds(m_dcc_watched_filter, entry.last, entry.watch_aliases);
					m_dcc_watched.push_back(std::move(entry));
					return true;
				}
			}
		}
		return false;
	});
	if (!demoted.empty()) {
		m_dcc_active.insert(m_dcc_active.end(), std::make_move_iterator(demoted.begin()),
		                    std::make_move_iterator(demoted.end()));
	}
	if (const auto serial = Image::serials.load(std::memory_order_relaxed),
	               gpu_cleared_epoch = Image::GpuClearedEpoch();
	    m_held_serial != serial || m_held_gpu_cleared_epoch != gpu_cleared_epoch || m_held_dirty) {
		const auto image_epoch   = textures.ImageSetEpoch();
		const auto mapping_epoch = m_context.MappingEpoch();
		const auto backing_epoch = LibKernel::Memory::BackingEpoch();
		bool       skip_held     = false;
		if (m_held.empty()) {
			skip_held                = true;
			m_held_dirty             = false;
			m_held_has_unsoled       = false;
			m_held_gpu_cleared_epoch = gpu_cleared_epoch;
		} else if (!m_verify_discovery && !m_held_dirty && !m_held_has_unsoled && !m_held_filter.Empty() &&
		           gpu_cleared_epoch == m_held_gpu_cleared_epoch) {
			if (image_epoch != m_held_image_epoch) {
				bool       overlaps = false;
				const bool known    = textures.ForEachImageSetChangeSince(
				    m_held_image_epoch, [&](uint64_t start, uint64_t size) {
					    overlaps |= m_held_filter.Overlaps({start, size});
				    });
				if (known && !overlaps) {
					m_held_image_epoch = image_epoch;
				}
			}
			if (mapping_epoch != m_held_mapping_epoch) {
				bool       overlaps = false;
				const bool known    = m_context.ForEachUnmapSince(
				    m_held_mapping_epoch, [&](uint64_t start, uint64_t size) {
					    overlaps |= m_held_filter.Overlaps({start, size});
				    });
				if (known && !overlaps) {
					m_held_mapping_epoch = mapping_epoch;
				}
			}
			if (backing_epoch != m_held_backing_epoch) {
				m_backing_changes.clear();
				if (LibKernel::Memory::BackingChangesSince(m_held_backing_epoch, m_backing_changes) &&
				    !std::ranges::any_of(m_backing_changes, [&](const auto& change) {
					    return change.second != 0 && m_held_filter.Overlaps({change.first, change.second});
				    })) {
					m_held_backing_epoch = backing_epoch;
				}
			}
			skip_held = (image_epoch == m_held_image_epoch && mapping_epoch == m_held_mapping_epoch &&
			             backing_epoch == m_held_backing_epoch);
		}
		m_held_serial = serial;
		if (skip_held) {
			++m_rebind_stats.held_skips;
		} else {
			++m_rebind_stats.held_scans;
			cost.held += m_held.size();
			const auto pre_img         = textures.ImageSetEpoch();
			const auto pre_map         = m_context.MappingEpoch();
			const auto pre_bak         = LibKernel::Memory::BackingEpoch();
			const auto pre_gpu_cleared = Image::GpuClearedEpoch();
			m_held_dirty               = false;
			std::erase_if(m_held, [&](Discovery& entry) { return retry(entry, nullptr, nullptr, &epoch_cache); });
			RebuildHeldBounds();
			m_held_image_epoch       = pre_img;
			m_held_mapping_epoch     = pre_map;
			m_held_backing_epoch     = pre_bak;
			m_held_gpu_cleared_epoch = pre_gpu_cleared;
			if (textures.ImageSetEpoch() != pre_img || m_context.MappingEpoch() != pre_map ||
			    LibKernel::Memory::BackingEpoch() != pre_bak ||
			    Image::GpuClearedEpoch() != pre_gpu_cleared) {
				m_held_dirty = true;
			}
		}
	}
	lap(cost.retry_barriers);
	if (stale) Repoint();
	Requeue();
	m_rebind_stats.pending += m_pending.size();
	cost.pending += m_pending.size();
	const auto stamp = m_pending.empty() ? 0u : ReadStamp(std::chrono::steady_clock::now());
	struct Bound {
		uint32_t       index    = 0;
		uint64_t       mappings = 0;
		uint64_t       backing  = 0;
		TextureBinding binding;
	};
	std::vector<Bound>   bound;
	std::vector<ImageId> refresh;
	const auto pin = [&](uint32_t index, TextureBinding& binding) {
		auto& element = m_elements[index];
		auto& image   = textures.GetImage(binding.image_id);
		if (element.image != binding.image_id || element.serial != image.serial) {
			UnpinImage(index);
			m_by_serial[image.serial].push_back(index);
			image.heap_refs.fetch_add(1u, std::memory_order_relaxed);
		}
		element.image  = binding.image_id;
		element.serial = image.serial;
		element.since  = stamp;
		binding.layout = image.ReadLayout();
	};
	const auto finish = [&](uint32_t index, TextureBinding& binding, uint64_t mappings, uint64_t backing) {
		auto& image        = textures.GetImage(binding.image_id);
		binding.image_view = textures.FindTexture(binding.image_id, binding.desc);
		if (binding.desc.info.metadata.kind == ImageMetadataKind::Dcc) {
			m_dcc_active.push_back({RecordDiscovery(index, binding.desc, binding.image_id, mappings, backing),
			                        binding.desc, 0, image.uploads, textures.ColorClearEpoch(), m_frame});
		}
		m_away.emplace_back(image.serial, binding.image_id);
		m_writes.push_back({index, {nullptr, binding.image_view,
		                            binding.image_view ? binding.layout : vk::ImageLayout::eGeneral}});
		if (m_elements[index].table) Hash(index);
	};
	const auto place = [&](uint32_t index, TextureBinding binding, uint64_t mappings,
	                       uint64_t backing) -> std::optional<TextureBinding> {
		if (binding.image_id) {
			pin(index, binding);
			return binding;
		}
		if (binding.declined) {
			m_declined.push_back(index);
		} else if (!binding.desc.info.data.Empty()) {
			const auto push_img         = textures.ImageSetEpoch();
			const auto push_map         = m_context.MappingEpoch();
			const auto push_bak         = LibKernel::Memory::BackingEpoch();
			const auto push_gpu_cleared = Image::GpuClearedEpoch();
			if (m_held.empty()) {
				m_held_image_epoch       = push_img;
				m_held_mapping_epoch     = push_map;
				m_held_backing_epoch     = push_bak;
				m_held_gpu_cleared_epoch = push_gpu_cleared;
				m_held_dirty             = false;
				m_held_has_unsoled       = false;
			} else if (push_img != m_held_image_epoch || push_map != m_held_mapping_epoch ||
			           push_bak != m_held_backing_epoch ||
			           push_gpu_cleared != m_held_gpu_cleared_epoch) {
				m_held_dirty = true;
			}
			m_held.push_back(RecordDiscovery(index, binding.desc, {}, mappings, backing));
			ExpandDiscoveryBounds(m_held_filter, m_held.back());
			if (!m_held.back().sole_image) {
				m_held_has_unsoled = true;
			}
		}
		m_writes.push_back({index, {nullptr, nullptr, vk::ImageLayout::eGeneral}});
		if (m_elements[index].table) Hash(index);
		return std::nullopt;
	};
	for (const auto index: m_pending) {
		if (m_elements[index].freed) continue;
		if (!m_parking.empty() && m_parking.erase(m_elements[index].key) != 0u) {
			auto& element  = m_elements[index];
			element.parked = true;
			m_writes.push_back({index, {nullptr, nullptr, vk::ImageLayout::eGeneral}});
			if (element.table) Hash(index);
			continue;
		}
		const auto mappings = m_context.MappingEpoch();
		const auto backing  = LibKernel::Memory::BackingEpoch();
		if (auto binding = place(index, resolve(m_elements[index]), mappings, backing)) {
			refresh.push_back(binding->image_id);
			bound.push_back({index, mappings, backing, std::move(*binding)});
		}
	}
	textures.RefreshImages(refresh);
	for (auto& item: bound) {
		const auto* image = textures.m_slot_images.try_get(item.binding.image_id);
		if (image != nullptr && image->serial == item.binding.image_serial &&
		    m_elements[item.index].image == item.binding.image_id && image->registered && !image->depth_id &&
		    !image->binding.needs_rebind) {
			finish(item.index, item.binding, item.mappings, item.backing);
			continue;
		}
		const auto mappings = m_context.MappingEpoch();
		const auto backing  = LibKernel::Memory::BackingEpoch();
		if (auto binding = place(item.index, resolve(m_elements[item.index]), mappings, backing)) {
			finish(item.index, *binding, mappings, backing);
		}
	}
	m_pending.clear();
	m_parking.clear();
	if (!m_declined.empty()) {
		for (const auto index: m_declined) Mark(index, State::Buried);
		m_declined.clear();
		Repoint();
	}
	m_rebind_stats.writes += m_writes.size();
	m_rebind_stats.away_pending += m_away.size();
	WriteDescriptors();
	lap(cost.pending_barriers);
	LogRebindStats();
}

void ImageHeap::WriteDescriptors() {
	if (m_writes.empty()) return;
	std::vector<vk::WriteDescriptorSet> writes(m_writes.size());
	for (size_t write = 0; write < m_writes.size(); ++write) {
		writes[write].dstSet          = m_set;
		writes[write].dstArrayElement = m_writes[write].first;
		writes[write].descriptorCount = 1;
		writes[write].descriptorType  = vk::DescriptorType::eSampledImage;
		writes[write].pImageInfo      = &m_writes[write].second;
	}
	m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(writes.size()),
	                                                    writes.data(), 0, nullptr);
	m_writes.clear();
}

void ImageHeap::Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point,
                       vk::PipelineLayout layout) {
	KYTY_PROFILER_FUNCTION();
	auto& cost = CostOf(m_context.GetCommandScheduler().CurrentTick());
	++cost.commits;
	auto       mark = CommandRecorder::RecordedBarriers();
	const auto lap  = [&](uint64_t& into) {
		const auto now = CommandRecorder::RecordedBarriers();
		into += now - mark;
		mark = now;
	};
	WriteDescriptors();
	RecordFills(buffer);
	lap(cost.fill_barriers);
	cost.lists += m_active_lists.size();
	UploadLists(buffer);
	lap(cost.list_barriers);
	m_active_lists.clear();
	m_active.clear();
	Retire();
	auto& textures = m_context.GetTextureCache();
	TakeChanges();
	if (!m_changes.empty()) {
		std::vector<Image::HeapChange> keep;
		std::erase_if(m_changes, [&](const Image::HeapChange& change) {
			const auto id = CurrentImage(change);
			if (!id) {
				keep.push_back(change);
				return false;
			}
			m_away.emplace_back(change.serial, id);
			auto& image = textures.m_slot_images[id];
			if (change.layout_only && !image.HasPendingHtileClear() && image.stencil_ids.empty()) {
				image.tick_accessed_last = textures.m_gc_tick;
			} else {
				keep.push_back(change);
			}
			return true;
		});
		if (!m_changes.empty()) {
			ForEachChanged([&](uint32_t index) {
				m_away.emplace_back(m_elements[index].serial, m_elements[index].image);
			});
			m_changes.clear();
		}
		if (!keep.empty()) {
			std::scoped_lock lock {Image::heap_mutex};
			Image::heap_changes.insert(Image::heap_changes.end(), keep.begin(), keep.end());
		}
	}
	if (!m_away.empty()) {
		std::ranges::sort(m_away);
		m_away.erase(std::ranges::unique(m_away).begin(), m_away.end());
		Image::Barriers pending;
		std::erase_if(m_away, [&](const std::pair<uint64_t, ImageId>& away) {
			auto* image = textures.m_slot_images.try_get(away.second);
			if (image == nullptr || image->serial != away.first ||
			    image->heap_refs.load(std::memory_order_relaxed) == 0u) {
				return true;
			}
			if (image->binding.is_target || image->binding.shader_write ||
			    image->binding.force_general) {
				return false;
			}
			auto barriers = image->GetBarriers(
			    image->ReadLayout(), vk::AccessFlagBits2::eShaderRead,
			    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader,
			    std::nullopt);
			if (!barriers.empty()) {
				++cost.transits;
				pending.insert(pending.end(), barriers.begin(), barriers.end());
			}
			return true;
		});
		if (!pending.empty()) {
			buffer.EndRendering();
			vk::DependencyInfo dependency {};
			dependency.setImageMemoryBarriers(pending);
			buffer.Handle().pipelineBarrier2(dependency);
		}
	}
	lap(cost.transit_barriers);
	buffer.Handle().bindDescriptorSets(bind_point, layout, IR::ImageHeapSet, 1, &m_set, 0,
	                                   nullptr);
}

void ImageHeap::UnmapMemory(uint64_t address, uint64_t size) {
	TakeChanges();
	const auto other = [&](const Image::HeapChange& change) {
		return change.data.Empty() || !ImageRangeOverlaps(change.data, {address, size});
	};
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::ranges::copy_if(m_changes, std::back_inserter(Image::heap_changes), other);
	}
	std::erase_if(m_changes, other);
	std::scoped_lock lock {m_mutex};
	if (std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		    if (address >= memory->base + memory->size || memory->base >= address + size) {
			    return false;
		    }
		    Drop(*memory);
		    return true;
	    }) != 0u) {
		WatchTables();
	}
	if (ForEachChanged([&](uint32_t index) { Mark(index, State::Buried); })) Repoint();
}

void ImageHeap::RunGarbageCollector() {
	CollectAt(std::chrono::steady_clock::now());
}

void ImageHeap::CollectAt(std::chrono::steady_clock::time_point now) {
	++m_frame;
	if (std::exchange(m_capacity_changed, false)) ++m_capacity_epoch;
	const auto stamp = ReadStamp(now);
	TakeReads();
	if (m_context.GetCommandScheduler().Active()) {
		AdvanceSweep();
		RecordReads(stamp);
		Retire();
	}
	ParkUnread(stamp);
	{
		std::scoped_lock lock {m_mutex};
		if (std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
			    memory->idle = memory->draw > m_suspend_draw ? 0u : memory->idle + 1u;
			    if (memory->idle < (memory->size < MinTableBytes ? 1u : LargeTableIdleFrames)) {
				    return false;
			    }
			    Drop(*memory);
			    return true;
		    }) != 0u) {
			WatchTables();
		}
		m_suspend_draw = m_draw;
	}
	Report();
	ReportReads(stamp);
}

uint32_t ImageHeap::ReadStamp(std::chrono::steady_clock::time_point now) const {
	const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - m_epoch).count();
	return static_cast<uint32_t>(std::max<int64_t>(elapsed, 0)) + 1u;
}

void ImageHeap::TakeReads() {
	auto& scheduler = m_context.GetCommandScheduler();
	while (!m_readbacks.empty()) {
		auto& front = m_readbacks.front();
		if (front.tick == scheduler.CurrentTick() || !scheduler.IsFree(front.tick)) break;
		front.buffer->Invalidate(0, m_reads_bytes);
		m_read_stamps.MarkWords(
		    std::span(reinterpret_cast<const uint32_t*>(front.buffer->Mapped().data()), m_reads_bytes / sizeof(uint32_t)));
		m_read_stamps.Fold(front.stamp, [&](uint64_t index) {
			if (index < m_elements.size() && m_elements[index].parked) m_unparked.push_back(static_cast<uint32_t>(index));
			if (m_unseen_profiles.empty()) return;
			if (const auto found = m_unseen_profiles.find(static_cast<uint32_t>(index)); found != m_unseen_profiles.end()) {
				m_unseen_hits.push_back(found->second);
			}
		});
		m_read_seen = front.stamp;
		m_recent_reads[m_read_stats.readbacks % RecentReads] = front.stamp;
		m_recent_count = std::min(m_recent_count + 1u, RecentReads);
		++m_read_stats.readbacks;
		m_free_readbacks.push_back(std::move(front.buffer));
		m_readbacks.pop_front();
	}
	for (const auto profile: m_unseen_hits) SeeUnviewable(profile);
	m_unseen_hits.clear();
	if (m_unparked.empty()) return;
	for (const auto index: m_unparked) {
		auto& element = m_elements[index];
		if (!element.parked || element.freed || element.state != State::Live) continue;
		element.parked = false;
		++m_read_stats.unparked;
		Mark(index, State::Stale);
	}
	m_unparked.clear();
	Repoint();
}

void ImageHeap::RecordReads(uint32_t stamp) {
	if (m_readbacks.size() >= MaxReadbacks) return;
	auto& scheduler = m_context.GetCommandScheduler();
	auto& buffer    = scheduler.Current();
	buffer.EndRendering();
	if (std::exchange(m_reads_clear, false)) m_reads->Fill(0u, m_reads_bytes, 0u);
	std::unique_ptr<Buffer> target;
	if (m_free_readbacks.empty()) {
		target = HostBuffer(m_context, m_reads_bytes);
	} else {
		target = std::move(m_free_readbacks.back());
		m_free_readbacks.pop_back();
	}
	const auto native = buffer.Handle();
	GlobalBarrier(native, vk::PipelineStageFlagBits::eAllCommands, AnyAccess, vk::PipelineStageFlagBits::eTransfer,
	              vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
	const vk::BufferCopy copy {0, 0, m_reads_bytes};
	native.copyBuffer(m_reads->Handle(), target->Handle(), 1, &copy);
	GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferRead,
	              vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite);
	native.fillBuffer(m_reads->Handle(), 0, m_reads_bytes, 0u);
	GlobalBarrier(native, vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
	              vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	              AnyAccess | vk::AccessFlagBits::eHostRead);
	m_readbacks.push_back({.buffer = std::move(target), .tick = scheduler.CurrentTick(), .stamp = stamp});
}

const Image* ImageHeap::Parkable(const Element& element, uint32_t index, uint32_t cutoff) const {
	if (element.freed || element.parked || element.evicting || element.state != State::Live || !element.image ||
	    (!element.table && element.refs == 0u) || m_read_stamps.Pending(index)) {
		return nullptr;
	}
	const auto last = std::max(element.since, m_read_stamps.Stamp(index));
	if (last == 0u || (last >= cutoff && (m_read_seen < last || m_read_seen - last < UnreadMs))) return nullptr;
	const auto* image = m_context.GetTextureCache().m_slot_images.try_get(element.image);
	if (image == nullptr || image->serial != element.serial || !image->registered || image->depth_id ||
	    image->is_depth_copy || image->is_stencil_copy || image->usage.render_target || image->usage.video_out ||
	    TextureCache::IsTargetImage(*image) || image->binding.is_target || image->binding.shader_write ||
	    image->binding.force_general || image->IsGpuModified() || image->IsBufferModified() ||
	    image->gpu_write_sequence != 0u || image->info.metadata.kind != ImageMetadataKind::None ||
	    image->info.data.Empty()) {
		return nullptr;
	}
	return image;
}

uint32_t ImageHeap::CrowdedCutoff() const {
	if (m_recent_count < RecentReads || m_read_seen <= CrowdedUnreadMs) return 0u;
	return std::min(m_read_seen - CrowdedUnreadMs, m_recent_reads[m_read_stats.readbacks % RecentReads]);
}

void ImageHeap::ParkUnread(uint32_t stamp) {
	if (m_read_seen == 0u || stamp - m_park_check < (m_crowded ? CrowdedCheckMs : ParkCheckMs)) return;
	m_park_check = stamp;
	const auto local = m_context.GetGraphics().GetLocalMemoryUsage();
	if (local.budget == 0u) return;
	auto&    scheduler = m_context.GetCommandScheduler();
	uint64_t releasing = 0;
	std::erase_if(m_releasing, [&](const Releasing& entry) {
		if (m_frame > entry.frame + ReleaseFrames && scheduler.IsFree(entry.tick)) return true;
		releasing += entry.bytes;
		return false;
	});
	const auto usage = local.usage - std::min(local.usage, releasing + m_context.GetGraphics().LocalBlockSpace());
	m_pressure = usage * 100u >= local.target * (m_pressure ? ParkStopPercent : ParkPercent);
	m_crowded  = usage >= GraphicContext::HeapImageThreshold(local.target, m_crowded);
	if (!m_pressure) return;
	if (m_crowded) {
		ParkLeastRead(usage - std::min(usage, GraphicContext::HeapImageThreshold(local.target, true)));
		return;
	}
	uint64_t bytes = 0;
	size_t   parks = 0;
	for (uint32_t index = 1; index < m_elements.size() && parks < MaxParks && bytes < MaxParkBytes; ++index) {
		const auto& element = m_elements[index];
		const auto* image   = Parkable(element, index, 0u);
		if (image == nullptr) continue;
		bytes += image->AccountedSize();
		++parks;
		m_parking.insert(element.key);
		Mark(index, State::Stale);
	}
	if (parks == 0u) return;
	m_read_stats.parked += parks;
	m_read_stats.parked_bytes += bytes;
	Repoint();
}

void ImageHeap::ParkLeastRead(uint64_t wanted) {
	auto&      textures = m_context.GetTextureCache();
	const auto cutoff   = CrowdedCutoff();
	m_cold.clear();
	m_read_stats.live       = 0;
	m_read_stats.live_bytes = 0;
	for (const auto& [serial, slots]: m_by_serial) {
		const auto& element = m_elements[slots.front()];
		const auto* image   = textures.m_slot_images.try_get(element.image);
		if (image == nullptr || image->serial != serial ||
		    !m_context.GetGraphics().ImageCountsAgainstLocalBudget(image->backing) ||
		    image->backing.charge.bytes == 0u) {
			continue;
		}
		++m_read_stats.live;
		m_read_stats.live_bytes += image->backing.charge.bytes;
		if (image->table_pins != 0 || image->binding.is_bound || !image->stencil_ids.empty() ||
		    image->heap_refs.load(std::memory_order_relaxed) != slots.size()) {
			continue;
		}
		uint32_t newest = 0;
		const bool cold = std::ranges::all_of(slots, [&](uint32_t index) {
			const auto& slot = m_elements[index];
			newest = std::max({newest, slot.since, m_read_stamps.Stamp(index)});
			return Parkable(slot, index, cutoff) != nullptr;
		});
		if (cold) m_cold.push_back({.last = newest, .index = slots.front(), .bytes = image->backing.charge.bytes});
	}
	m_read_stats.cold       = m_cold.size();
	m_read_stats.cold_bytes = 0;
	for (const auto& cold: m_cold) m_read_stats.cold_bytes += cold.bytes;
	std::ranges::sort(m_cold, {}, [](const Cold& cold) { return std::pair {cold.last, cold.index}; });
	uint64_t bytes = 0;
	size_t   parks = 0;
	std::vector<uint32_t> aliases;
	for (const auto& cold: m_cold) {
		if (bytes >= wanted || bytes >= MaxCrowdedParkBytes || parks >= MaxCrowdedParks) break;
		const auto& element = m_elements[cold.index];
		const auto  id      = element.image;
		const auto  serial  = element.serial;
		const auto& slots   = m_by_serial.at(serial);
		if (slots.size() > MaxCrowdedParks - parks) continue;
		aliases.assign(slots.begin(), slots.end());
		for (const auto index: aliases) {
			m_parking.insert(m_elements[index].key);
			Mark(index, State::Stale);
		}
		parks += aliases.size();
		bytes += cold.bytes;
		textures.EvictUnread(id, serial);
	}
	FlushRepends();
	if (parks == 0u) return;
	m_read_stats.crowded += parks;
	m_read_stats.crowded_bytes += bytes;
	m_releasing.push_back({.tick = m_context.GetCommandScheduler().CurrentTick(), .frame = m_frame, .bytes = bytes});
	Repoint();
}

void ImageHeap::ReportReads(uint32_t stamp) {
	if ((m_frame < m_read_stats.reported + ReportFrames && stamp - m_read_stats.reported_ms < ReportReadsMs) ||
	    m_read_stats.readbacks == 0u) {
		return;
	}
	m_read_stats.reported    = m_frame;
	m_read_stats.reported_ms = stamp;
	std::fprintf(stderr,
	             "[kyty-image-heap-reads] %" PRIu64 " readbacks, %" PRIu64 " unread slots parked (%" PRIu64
	             " MiB), %" PRIu64 " read again, pressure %s; crowded %s: %" PRIu64
	             " least read slots parked (%" PRIu64 " MiB); last crowded check: %" PRIu64
	             " distinct images pinned in device-local memory (%" PRIu64 " MiB), %" PRIu64 " with all slots unread for 2 s and %zu readbacks (%" PRIu64
	             " MiB); %u ms\n",
	             m_read_stats.readbacks, m_read_stats.parked, m_read_stats.parked_bytes >> 20u, m_read_stats.unparked,
	             m_pressure ? "on" : "off", m_crowded ? "on" : "off", m_read_stats.crowded, m_read_stats.crowded_bytes >> 20u,
	             m_read_stats.live, m_read_stats.live_bytes >> 20u, m_read_stats.cold, RecentReads,
	             m_read_stats.cold_bytes >> 20u, stamp);
}

void ImageHeap::Report() {
	if (m_frame < m_stats.reported + ReportFrames) return;
	m_stats.reported = m_frame;
	if (m_stats.reads + m_stats.discoveries + m_stats.fills + m_stats.late + m_stats.null_misses +
	        m_stats.fallback_reads + m_heap_stats.allocations == 0u) {
		return;
	}
	std::fprintf(stderr,
	             "[kyty-image-heap] capacity=%u (target=%u, buckets=%u, est_heap_mib=%.1f); "
	             "peak=%zu alloc=%" PRIu64 " reuse=%" PRIu64 " evict=%" PRIu64 " abort=%" PRIu64
	             " fail=%" PRIu64 "; %" PRIu64 " table reads (%" PRIu64 " bytes, %" PRIu64
	             " changed, %" PRIu64 " unstable, %" PRIu64 " unchanged runs), %" PRIu64 " discoveries (%" PRIu64
	             " probes), %" PRIu64
	             " fills (%" PRIu64 " groups), %" PRIu64 " late misses, %" PRIu64 " null misses, %" PRIu64
	             " ring overflows, %" PRIu64 " fallback reads (%" PRIu64 " stale), %" PRIu64 " overflowed views\n",
	             m_capacity, m_budget.target_capacity, m_budget.directory_buckets,
	             static_cast<double>(m_budget.estimated_heap_bytes) / (1024.0 * 1024.0), m_heap_stats.peak_occupied,
	             m_heap_stats.allocations, m_heap_stats.reuses, m_heap_stats.evictions, m_heap_stats.eviction_aborts,
	             m_heap_stats.allocation_failures, m_stats.reads, m_stats.read_bytes, m_stats.changed_bytes,
	             m_stats.unstable, m_stats.unchanged, m_stats.discoveries, m_stats.probes, m_stats.fills, m_stats.groups,
	             m_stats.late, m_stats.null_misses, m_stats.ring_overflows, m_stats.fallback_reads,
	             m_stats.stale_fallbacks, m_stats.overflows);
	const auto& total = m_cost_total;
	std::string declines;
	for (size_t reason = 0; reason < m_declines.size(); ++reason) {
		if (m_declines[reason] == 0u) continue;
		if (!declines.empty()) declines += ", ";
		declines += DeclineNames[reason];
		declines += ' ';
		declines += std::to_string(m_declines[reason]);
	}
	std::fprintf(stderr,
	             "[kyty-image-heap] %" PRIu64 " ticks: %" PRIu64 " rebinds, %" PRIu64 " commits, %" PRIu64
	             " barriers (most in one tick %" PRIu64 "; updated images %" PRIu64 ", retried discoveries %" PRIu64
	             ", new slots %" PRIu64 ", fills %" PRIu64 ", slot lists %" PRIu64 ", read transitions %" PRIu64 "); %" PRIu64
	             " images updated, %" PRIu64 " discoveries resolved again, %" PRIu64
	             " written dcc images left for the next frame; %" PRIu64
	             " textures the fixed arms cannot view wait on a sentinel; views refused: %s\n",
	             m_cost_ticks, total.rebinds, total.commits, total.Barriers(), total.tick, total.update_barriers,
	             total.retry_barriers, total.pending_barriers, total.fill_barriers, total.list_barriers,
	             total.transit_barriers, total.updates, total.resolves, total.deferred, m_unseen_keys,
	             declines.empty() ? "none" : declines.c_str());
}

ImageHeap::TickCost& ImageHeap::CostOf(uint64_t tick) {
	if (m_cost.tick == tick) return m_cost;
	const auto& done = m_cost;
	if (done.rebinds + done.commits != 0u) {
		++m_cost_ticks;
		m_cost_total.rebinds += done.rebinds;
		m_cost_total.commits += done.commits;
		m_cost_total.changes += done.changes;
		m_cost_total.updates += done.updates;
		m_cost_total.dcc += done.dcc;
		m_cost_total.held += done.held;
		m_cost_total.resolves += done.resolves;
		m_cost_total.deferred += done.deferred;
		m_cost_total.pending += done.pending;
		m_cost_total.transits += done.transits;
		m_cost_total.lists += done.lists;
		m_cost_total.update_barriers += done.update_barriers;
		m_cost_total.retry_barriers += done.retry_barriers;
		m_cost_total.pending_barriers += done.pending_barriers;
		m_cost_total.fill_barriers += done.fill_barriers;
		m_cost_total.list_barriers += done.list_barriers;
		m_cost_total.transit_barriers += done.transit_barriers;
		m_cost_total.tick = std::max(m_cost_total.tick, done.Barriers());
		if (done.Barriers() >= CostlyTickBarriers && m_cost_lines < MaxCostLines) {
			++m_cost_lines;
			std::fprintf(stderr,
			             "[kyty-image-heap] tick %" PRIu64 ": %" PRIu64 " barriers in %" PRIu64 " rebinds and %" PRIu64
			             " commits (updated images %" PRIu64 ", retried discoveries %" PRIu64 ", new slots %" PRIu64
			             ", fills %" PRIu64 ", slot lists %" PRIu64 ", read transitions %" PRIu64 "); %" PRIu64
			             " heap changes, %" PRIu64 " images updated, %" PRIu64 " active dcc discoveries checked, %" PRIu64
			             " held discoveries retried, %" PRIu64 " resolved again, %" PRIu64
			             " written dcc images left for the next frame, %" PRIu64 " new slots, %" PRIu64
			             " slot lists, %" PRIu64 " read transitions\n",
			             done.tick, done.Barriers(), done.rebinds, done.commits, done.update_barriers,
			             done.retry_barriers, done.pending_barriers, done.fill_barriers, done.list_barriers,
			             done.transit_barriers, done.changes, done.updates, done.dcc, done.held, done.resolves,
			             done.deferred, done.pending, done.lists, done.transits);
		}
	}
	m_cost = {.tick = tick};
	return m_cost;
}

bool ImageHeap::Declined(Decline reason, uint64_t base, uint64_t size, uint64_t detail) {
	static_assert(DeclineNames.size() == static_cast<size_t>(Decline::Count));
	const auto index = static_cast<size_t>(reason);
	const auto count = ++m_declines[index];
	if (count <= DeclineLines || std::has_single_bit(count)) {
		std::fprintf(stderr,
		             "[kyty-image-heap] heap view refused (%s, %" PRIu64 " so far): table 0x%" PRIx64 ", %" PRIu64
		             " bytes, detail 0x%" PRIx64 ", %zu slots in use of %u\n",
		             DeclineNames[index], count, base, size, detail, m_elements.size() - m_free.size(), m_capacity);
	}
	return false;
}

void ImageHeap::WatchTables() {
	m_watched.clear();
	for (const auto& memory: m_memories) m_watched.emplace_back(memory->base, memory->size);
	m_context.GetBufferCache().WatchHeapTables(m_watched);
}

void ImageHeap::UseFallback(Memory& memory) {
	if (memory.fallback_draw != m_draw) {
		++m_stats.fallback_reads;
		if (!memory.gpu_bytes.Empty()) ++m_stats.stale_fallbacks;
	}
	memory.fallback_draw = m_draw;
	m_have_fallback      = true;
}

bool ImageHeap::ReadFallback(uint64_t address, std::span<uint32_t> words) const {
	if (!m_have_fallback) return false;
	for (const auto& memory: m_memories) {
		if (memory->fallback_draw == m_draw && address >= memory->base && words.size_bytes() <= memory->size &&
		    address - memory->base <= memory->size - words.size_bytes()) {
			std::memcpy(words.data(), reinterpret_cast<const uint8_t*>(memory->words.data()) + (address - memory->base),
			            words.size_bytes());
			return true;
		}
	}
	return false;
}

void ImageHeap::ApplyGpuWrite(uint64_t begin, uint64_t end) {
	for (const auto& memory: m_memories) {
		const auto first = std::max(begin, memory->base);
		const auto last  = std::min(end, memory->base + memory->size);
		if (first >= last) continue;
		memory->synced = 0;
		memory->gpu_bytes.Add(first, last - first);
		if (memory->gpu_all) continue;
		if (memory->gpu_written.size() >= MaxGpuRuns) {
			memory->gpu_all = true;
			memory->gpu_written.clear();
			continue;
		}
		memory->gpu_written.emplace_back(first, last);
	}
}

void ImageHeap::TakeGpuWrites() {
	m_context.GetBufferCache().TakeHeapTableWrites([&](uint64_t begin, uint64_t end) { ApplyGpuWrite(begin, end); });
}

void ImageHeap::Drop(Memory& memory) {
	auto& scheduler = m_context.GetCommandScheduler();
	for (auto& view: memory.views) {
		std::erase(m_active, view.get());
		if (scheduler.Active()) {
			scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
		}
	}
}

}
