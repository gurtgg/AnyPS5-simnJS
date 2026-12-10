#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <string_view>
#include <charconv>
#include <atomic>
#include <array>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace Libs::Graphics {

namespace {

struct RecycledImage {
	vk::ImageCreateInfo         create;
	VkImage                     image             = VK_NULL_HANDLE;
	VmaAllocation               allocation        = nullptr;
	MemoryTelemetry::Allocation charge;
	ImageAllocation             allocation_policy = ImageAllocation::PreferDevice;
	bool                        small_pool        = false;
};

constexpr size_t   RecycledImagesMax         = 128;
constexpr uint64_t RecycledImageBytesMax     = 256ull * 1024 * 1024;
constexpr uint64_t LargeHeap                 = 4ull << 30u;
constexpr uint64_t LargeHeapBlockSize        = 64ull << 20u;
constexpr uint64_t SpillHeapBlockSize        = 8ull << 20u;
constexpr uint64_t SmallTexturePoolBlockSize = 16ull << 20u;
constexpr uint64_t SmallTextureMaxBytes      = 128ull << 10u;

std::mutex                 g_recycled_mutex;
std::vector<RecycledImage> g_recycled;
uint64_t                   g_recycled_bytes = 0;

bool Recyclable(const vk::ImageCreateInfo& create) {
	return create.pNext == nullptr && create.tiling == vk::ImageTiling::eOptimal &&
	       create.sharingMode == vk::SharingMode::eExclusive &&
	       create.initialLayout == vk::ImageLayout::eUndefined;
}

bool SameCreateInfo(const vk::ImageCreateInfo& a, const vk::ImageCreateInfo& b) {
	return a.flags == b.flags && a.imageType == b.imageType && a.format == b.format &&
	       a.extent == b.extent && a.mipLevels == b.mipLevels && a.arrayLayers == b.arrayLayers &&
	       a.samples == b.samples && a.usage == b.usage;
}

class ImageGraveyard {
public:
	ImageGraveyard() = default;
	~ImageGraveyard() {
		Flush();
		{
			std::lock_guard lock(m_mutex);
			m_stop = true;
		}
		m_wake.notify_one();
		if (m_thread.joinable()) {
			m_thread.join();
		}
	}
	ImageGraveyard(const ImageGraveyard&)            = delete;
	ImageGraveyard& operator=(const ImageGraveyard&) = delete;

	void Push(VmaAllocator allocator, VkImage image, VmaAllocation allocation, MemoryTelemetry::Allocation charge) {
		{
			std::lock_guard lock(m_mutex);
			if (!m_thread.joinable()) {
				m_thread = std::thread([this] { Run(); });
			}
			m_items.push_back({allocator, image, allocation, charge});
		}
		m_wake.notify_one();
	}

	bool Flush() {
		std::unique_lock lock(m_mutex);
		const bool       drained = !m_items.empty() || m_busy;
		m_idle.wait(lock, [this] { return m_items.empty() && !m_busy; });
		return drained;
	}

private:
	struct Item {
		VmaAllocator  allocator;
		VkImage       image;
		VmaAllocation allocation;
		MemoryTelemetry::Allocation charge;
	};

	void Run() {
		std::vector<Item> batch;
		std::unique_lock  lock(m_mutex);
		for (;;) {
			m_wake.wait(lock, [this] { return m_stop || !m_items.empty(); });
			if (m_items.empty()) {
				return;
			}
			batch.swap(m_items);
			m_busy = true;
			lock.unlock();
			for (auto& item: batch) {
				vmaDestroyImage(item.allocator, item.image, item.allocation);
				item.charge.Release();
			}
			batch.clear();
			lock.lock();
			m_busy = false;
			m_idle.notify_all();
		}
	}

	std::mutex              m_mutex;
	std::condition_variable m_wake;
	std::condition_variable m_idle;
	std::vector<Item>       m_items;
	bool                    m_busy = false;
	bool                    m_stop = false;
	std::thread             m_thread;
};

ImageGraveyard& Graveyard() {
	static ImageGraveyard graveyard;
	return graveyard;
}

bool DestroyRecycledImages(VmaAllocator allocator) {
	bool freed = false;
	{
		std::lock_guard lock(g_recycled_mutex);
		freed = !g_recycled.empty();
		for (auto& entry: g_recycled) {
			vmaDestroyImage(allocator, entry.image, entry.allocation);
			entry.charge.Release();
		}
		g_recycled.clear();
		g_recycled_bytes = 0;
	}
	const bool drained = Graveyard().Flush();
	return freed || drained;
}

void ReadHeapBudgets(const GraphicContext& graphics, std::array<VmaBudget, VK_MAX_MEMORY_HEAPS>& budgets) {
	vmaGetHeapBudgets(graphics.allocator, budgets.data());
	if (graphics.spill_allocator == nullptr) {
		return;
	}
	std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> spill_budgets {};
	vmaGetHeapBudgets(graphics.spill_allocator, spill_budgets.data());
	for (uint32_t heap = 0; heap < graphics.physical_device_memory_properties.memoryHeapCount; heap++) {
		if (!graphics.memory_budget_ext_enabled) {
			budgets[heap].usage += spill_budgets[heap].usage;
		}
		budgets[heap].statistics.allocationCount += spill_budgets[heap].statistics.allocationCount;
		budgets[heap].statistics.allocationBytes += spill_budgets[heap].statistics.allocationBytes;
		budgets[heap].statistics.blockCount += spill_budgets[heap].statistics.blockCount;
		budgets[heap].statistics.blockBytes += spill_budgets[heap].statistics.blockBytes;
	}
}

}

static uint64_t MemoryBudgetCap() {
	static const uint64_t cap = []() -> uint64_t {
		const char* value = std::getenv("KYTY_MEMORY_BUDGET_MB");
		if (value == nullptr || value[0] == '\0') {
			return UINT64_MAX;
		}
		const std::string_view text(value);
		uint64_t               mib = 0;
		const auto [end, error]    = std::from_chars(text.data(), text.data() + text.size(), mib, 10);
		if (error != std::errc() || end != text.data() + text.size() || mib == 0 || mib > (UINT64_MAX >> 20u)) {
			std::fprintf(stderr, "KYTY_MEMORY_BUDGET_MB: '%s' is not a positive number of MiB; the automatic limit applies\n",
			             value);
			return UINT64_MAX;
		}
		return mib << 20u;
	}();
	return cap;
}

static std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> HeapSizeLimits(const GraphicContext& graphics) {
	constexpr uint64_t DesktopReserve        = 3072ull << 20u;
	constexpr uint64_t HeadlessReserve       = 1024ull << 20u;
	constexpr uint64_t HeadlessExternalUsage = 768ull << 20u;
	std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> limits {};
	limits.fill(VK_WHOLE_SIZE);
	if (graphics.physical_device_properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) {
		return limits;
	}
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budgets {};
	vk::PhysicalDeviceMemoryProperties2         memory {};
	if (graphics.memory_budget_ext_enabled) {
		memory.pNext = &budgets;
	}
	graphics.physical_device.getMemoryProperties2(&memory);
	const auto& heaps = memory.memoryProperties;
	for (uint32_t heap = 0; heap < heaps.memoryHeapCount; heap++) {
		const uint64_t size = heaps.memoryHeaps[heap].size;
		if (!(heaps.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) || size < LargeHeap) {
			continue;
		}
		const uint64_t available = graphics.memory_budget_ext_enabled && budgets.heapBudget[heap] != 0
		                               ? std::min<uint64_t>(budgets.heapBudget[heap], size)
		                               : size;
		const bool     headless = graphics.memory_budget_ext_enabled && budgets.heapBudget[heap] != 0 &&
		                          size - available < HeadlessExternalUsage;
		const uint64_t forced   = MemoryBudgetCap();
		const uint64_t base_res = headless ? HeadlessReserve : DesktopReserve;
		const uint64_t reserve  = std::min(base_res, available / 4);
		const uint64_t limit    = forced != UINT64_MAX ? std::min(forced, size) : available - reserve;
		limits[heap] = limit;
		std::fprintf(stderr, "Vulkan memory: device-local heap %u of %" PRIu64 " MiB limited to %" PRIu64 " MiB (%s)\n",
		             heap, size >> 20u, limit >> 20u,
		             forced != UINT64_MAX
		                 ? "KYTY_MEMORY_BUDGET_MB"
		                 : (headless ? "budget less the headless reserve" : "budget less the desktop reserve"));
	}
	return limits;
}

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}
	if (memory_priority_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
	}
	info.preferredLargeHeapBlockSize = LargeHeapBlockSize;
	const auto heap_limits = HeapSizeLimits(*this);
	info.pHeapSizeLimit    = heap_limits.data();

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	if (memory_budget_ext_enabled) m_local_memory_budget.Initialize(physical_device, physical_device_properties, MemoryBudgetCap());
	if (maintenance4_enabled) {
		VkImageCreateInfo sample_image {};
		sample_image.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		sample_image.imageType     = VK_IMAGE_TYPE_2D;
		sample_image.format        = VK_FORMAT_R8G8B8A8_UNORM;
		sample_image.extent        = {64, 64, 1};
		sample_image.mipLevels     = 1;
		sample_image.arrayLayers   = 1;
		sample_image.samples       = VK_SAMPLE_COUNT_1_BIT;
		sample_image.tiling        = VK_IMAGE_TILING_OPTIMAL;
		sample_image.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		sample_image.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
		sample_image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		VmaAllocationCreateInfo sample_alloc {};
		sample_alloc.usage   = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		uint32_t memory_type = UINT32_MAX;
		if (vmaFindMemoryTypeIndexForImageInfo(allocator, &sample_image, &sample_alloc, &memory_type) == VK_SUCCESS &&
		    memory_type < physical_device_memory_properties.memoryTypeCount &&
		    IsLocalMemoryType(memory_type)) {
			VmaPoolCreateInfo pool_info {};
			pool_info.memoryTypeIndex = memory_type;
			pool_info.blockSize       = SmallTexturePoolBlockSize;
			pool_info.priority        = memory_priority_ext_enabled ? 0.35f : 0.0f;
			if (vmaCreatePool(allocator, &pool_info, &small_texture_pool) == VK_SUCCESS) {
				small_texture_pool_memory_type = memory_type;
			} else {
				small_texture_pool             = nullptr;
				small_texture_pool_memory_type = UINT32_MAX;
			}
		}
	}
	if (std::any_of(heap_limits.begin(), heap_limits.end(), [](VkDeviceSize limit) { return limit != VK_WHOLE_SIZE; })) {
		info.pHeapSizeLimit              = nullptr;
		info.preferredLargeHeapBlockSize = SpillHeapBlockSize;
		const auto spill                 = static_cast<vk::Result>(vmaCreateAllocator(&info, &spill_allocator));
		if (spill != vk::Result::eSuccess) {
			std::fprintf(stderr, "Vulkan memory: no spill allocator (%s): an allocation past the heap limits fails\n",
			             vk::to_string(spill).c_str());
			spill_allocator = nullptr;
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (GpuBreadcrumbs::Requested()) GpuBreadcrumbs::Shutdown(*this);
	if (allocator == nullptr) {
		return;
	}
	DestroyRecycledImages(allocator);
	if (small_texture_pool != nullptr) {
		vmaDestroyPool(allocator, small_texture_pool);
		small_texture_pool             = nullptr;
		small_texture_pool_memory_type = UINT32_MAX;
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
	if (spill_allocator != nullptr) {
		vmaDestroyAllocator(spill_allocator);
		spill_allocator = nullptr;
	}
}

void GraphicContext::AdvanceFrame(uint32_t frame) {
	if (allocator != nullptr) {
		vmaSetCurrentFrameIndex(allocator, frame);
	}
	if (spill_allocator != nullptr) {
		vmaSetCurrentFrameIndex(spill_allocator, frame);
	}
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
	if (spill_allocator != nullptr) {
		vmaGetHeapBudgets(spill_allocator, budgets);
		for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
			LOGF("VMA spill heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
			     ", blocks=%" PRIu64 "\n",
			     i, static_cast<uint64_t>(budgets[i].usage),
			     static_cast<uint64_t>(budgets[i].budget),
			     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
			     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
		}
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (m_memory_override_enabled) {
		return m_memory_usage_override;
	}
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
	ReadHeapBudgets(*this, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
	ReadHeapBudgets(*this, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

LocalMemorySample GraphicContext::GetLocalMemoryUsage() const {
	if (m_memory_override_enabled) {
		return {.usage  = m_memory_usage_override,
		        .budget = m_memory_budget_override,
		        .target = m_memory_budget_override,
		        .taken  = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()};
	}
	return memory_budget_ext_enabled ? m_local_memory_budget.Read(physical_device) : LocalMemorySample {};
}

uint64_t GraphicContext::LocalBlockSpace() const {
	if (m_memory_override_enabled) {
		return 0;
	}
	uint64_t space = 0;
	for (VmaAllocator vma: {allocator, spill_allocator}) {
		if (vma == nullptr) {
			continue;
		}
		VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
		vmaGetHeapBudgets(vma, budgets);
		for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
			const auto& statistics = budgets[heap].statistics;
			if ((physical_device_memory_properties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) &&
			    statistics.blockBytes > statistics.allocationBytes) {
				space += statistics.blockBytes - statistics.allocationBytes;
			}
		}
	}
	return space;
}

bool GraphicContext::LocalMemoryCrowded() const {
	auto local = GetLocalMemoryUsage();
	if (!local.budget) return false;
	if (physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
		local.usage = std::max(local.usage, GetDeviceMemoryUsage());
	}
	const auto space = LocalBlockSpace();
	return local.usage - std::min(local.usage, space) >= HeapImageThreshold(local.target);
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (m_memory_override_enabled) {
		return m_memory_budget_override;
	}
	if (allocator == nullptr) {
		return 0;
	}
	std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
	ReadHeapBudgets(*this, budgets);
	const VkPhysicalDeviceMemoryProperties* limited = nullptr;
	vmaGetMemoryProperties(allocator, &limited);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget        = 0;
	uint64_t local         = 0;
	uint64_t usage         = 0;
	bool     limit_applied = false;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			const uint64_t reported = CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			const uint64_t capped =
			    limited != nullptr && heap < limited->memoryHeapCount && limited->memoryHeaps[heap].size < properties.size
			        ? (limit_applied = true, std::min<uint64_t>(reported, limited->memoryHeaps[heap].size))
			        : reported;
			budget += capped;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		const uint64_t adjusted =
		    limit_applied ? budget : budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
		return std::min(adjusted, MemoryBudgetCap());
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::min(std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0}),
	                MemoryBudgetCap());
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	return CreateImage(image_info, image, ImageAllocation::PreferDevice);
}

uint32_t GraphicContext::NonDeviceLocalMemoryTypes() const {
	uint32_t types = 0;
	for (uint32_t type = 0; type < physical_device_memory_properties.memoryTypeCount; ++type) {
		const auto heap = physical_device_memory_properties.memoryTypes[type].heapIndex;
		if (!(physical_device_memory_properties.memoryHeaps[heap].flags &
		      vk::MemoryHeapFlagBits::eDeviceLocal)) {
			types |= uint32_t {1} << type;
		}
	}
	return types;
}

static uint32_t TextureSpillTypes(const GraphicContext& graphics) {
	if (graphics.spill_allocator == nullptr) {
		return 0;
	}
	const VkPhysicalDeviceMemoryProperties* limited = nullptr;
	vmaGetMemoryProperties(graphics.allocator, &limited);
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(graphics.allocator, budgets);
	const auto& physical = graphics.physical_device_memory_properties;
	bool pressure = false;
	for (uint32_t heap = 0; heap < limited->memoryHeapCount; ++heap) {
		const auto limit = limited->memoryHeaps[heap].size;
		if (limit < physical.memoryHeaps[heap].size &&
		    budgets[heap].statistics.blockBytes >= limit / 2) {
			pressure = true;
			break;
		}
	}
	if (!pressure && !graphics.LocalMemoryCrowded()) {
		return 0;
	}
	return graphics.NonDeviceLocalMemoryTypes();
}

static bool FitsSmallTexturePool(const GraphicContext& graphics, const vk::ImageCreateInfo& image_info,
                                 ImageAllocation allocation) {
	constexpr auto unsupported_flags = vk::ImageCreateFlagBits::eSparseBinding |
	                                   vk::ImageCreateFlagBits::eSparseResidency |
	                                   vk::ImageCreateFlagBits::eSparseAliased |
	                                   vk::ImageCreateFlagBits::eDisjoint |
	                                   vk::ImageCreateFlagBits::eProtected;
	if (graphics.small_texture_pool == nullptr || graphics.small_texture_pool_memory_type == UINT32_MAX ||
	    !graphics.maintenance4_enabled || allocation == ImageAllocation::PreferDevice ||
	    image_info.pNext != nullptr || image_info.tiling != vk::ImageTiling::eOptimal ||
	    image_info.samples != vk::SampleCountFlagBits::e1 || (image_info.flags & unsupported_flags) ||
	    !(image_info.usage & vk::ImageUsageFlagBits::eSampled) ||
	    (image_info.usage & vk::ImageUsageFlagBits::eDepthStencilAttachment) ||
	    image_info.extent.width > 512u || image_info.extent.height > 512u ||
	    image_info.extent.depth > 16u || image_info.arrayLayers > 6u) {
		return false;
	}
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	const auto details = graphics.device.getImageMemoryRequirements<vk::MemoryRequirements2,
	                                                               vk::MemoryDedicatedRequirements>(query);
	const auto& requirements = details.get<vk::MemoryRequirements2>().memoryRequirements;
	const auto& dedicated    = details.get<vk::MemoryDedicatedRequirements>();
	return !dedicated.requiresDedicatedAllocation && requirements.size <= SmallTextureMaxBytes &&
	       (requirements.memoryTypeBits & (uint32_t {1} << graphics.small_texture_pool_memory_type)) != 0u;
}

#if defined(_WIN32)
struct LocalImageSpillPlan {
	uint32_t types       = 0;
	uint32_t reuse_types = 0;
	uint64_t required    = 0;
	uint64_t growth      = 0;
	uint64_t headroom    = 0;
	uint64_t reuse_slack = 0;
};

static LocalImageSpillPlan LocalImageSpillTypes(const GraphicContext& graphics,
                                               const vk::ImageCreateInfo& image_info) {
	constexpr auto unsupported_flags = vk::ImageCreateFlagBits::eSparseBinding |
	                                   vk::ImageCreateFlagBits::eSparseResidency |
	                                   vk::ImageCreateFlagBits::eSparseAliased |
	                                   vk::ImageCreateFlagBits::eDisjoint |
	                                   vk::ImageCreateFlagBits::eProtected;
	const auto& device = graphics.GetPhysicalDeviceProperties();
	if (device.vendorID != 0x10de || device.deviceType != vk::PhysicalDeviceType::eDiscreteGpu ||
	    !graphics.memory_budget_ext_enabled || !graphics.maintenance4_enabled || image_info.pNext != nullptr ||
	    image_info.tiling != vk::ImageTiling::eOptimal || (image_info.flags & unsupported_flags) ||
	    !(image_info.usage & (vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eDepthStencilAttachment))) {
		return {};
	}

	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	const auto details = graphics.device.getImageMemoryRequirements<vk::MemoryRequirements2,
	                                                               vk::MemoryDedicatedRequirements>(query);
	const auto& requirements = details.get<vk::MemoryRequirements2>().memoryRequirements;
	const bool can_reuse = !details.get<vk::MemoryDedicatedRequirements>().requiresDedicatedAllocation;
	LocalImageSpillPlan plan {.required = requirements.size,
	                         .growth = std::max<uint64_t>(requirements.size, LargeHeapBlockSize)};
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
	vk::PhysicalDeviceMemoryProperties2 memory {.pNext = &budget};
	graphics.physical_device.getMemoryProperties2(&memory);
	const VkPhysicalDeviceMemoryProperties* limited = nullptr;
	vmaGetMemoryProperties(graphics.allocator, &limited);
	std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> spill_budgets {};
	vmaGetHeapBudgets(graphics.spill_allocator, spill_budgets.data());
	for (uint32_t type = 0; type < memory.memoryProperties.memoryTypeCount; ++type) {
		const auto bit = uint32_t {1} << type;
		if ((requirements.memoryTypeBits & bit) == 0) continue;
		const auto heap = memory.memoryProperties.memoryTypes[type].heapIndex;
		const auto& properties = memory.memoryProperties.memoryHeaps[heap];
		if (!(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) || properties.size < LargeHeap ||
		    limited->memoryHeaps[heap].size >= properties.size) {
			continue;
		}
		const auto usage = std::max<uint64_t>(budget.heapUsage[heap], spill_budgets[heap].usage);
		const auto target = LocalMemoryBudget::Target(budget.heapBudget[heap], usage, properties.size, std::nullopt);
		const auto headroom = target - std::min(target, usage);
		plan.headroom = std::max(plan.headroom, headroom);
		if (plan.growth <= headroom) plan.types |= bit;
		if (can_reuse) {
			const auto& stats = spill_budgets[heap].statistics;
			const auto slack = stats.blockBytes - std::min(stats.blockBytes, stats.allocationBytes);
			plan.reuse_slack = std::max(plan.reuse_slack, slack);
			if (plan.required <= slack) plan.reuse_types |= bit;
		}
	}
	return plan;
}
#endif

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 ImageAllocation allocation) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	image.spilled = false;

	const bool heap_texture = allocation == ImageAllocation::HeapTexture;
	const auto category = (image_info.usage & vk::ImageUsageFlagBits::eDepthStencilAttachment)
	                          ? MemoryTelemetry::Kind::Depth
	                          : heap_texture ? MemoryTelemetry::Kind::HeapTexture : MemoryTelemetry::Kind::Texture;
	const bool depth_attachment = category == MemoryTelemetry::Kind::Depth;
	const bool prefer_device_target =
	    depth_attachment || (allocation == ImageAllocation::PreferDevice &&
	                         static_cast<bool>(image_info.usage & vk::ImageUsageFlagBits::eColorAttachment));
	const float main_priority  = prefer_device_target ? 1.0f : heap_texture ? 0.2f : 0.35f;
	const float spill_priority = prefer_device_target ? 0.5f : 0.1f;

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags    = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage    = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	alloc_info.priority = memory_priority_ext_enabled ? main_priority : 0.0f;

	const bool       wants_small_pool = FitsSmallTexturePool(*this, image_info, allocation);
	bool             from_small_pool  = false;
	vk::Image::CType native_image     = VK_NULL_HANDLE;
	if (Recyclable(image_info)) {
		std::lock_guard lock(g_recycled_mutex);
		const auto      found =
		    std::find_if(g_recycled.begin(), g_recycled.end(), [&](const auto& entry) {
			    return SameCreateInfo(entry.create, image_info) &&
			           entry.allocation_policy == allocation &&
			           entry.small_pool == wants_small_pool;
		    });
		if (found != g_recycled.end()) {
			native_image     = found->image;
			image.allocation = found->allocation;
			image.charge     = found->charge;
			from_small_pool  = found->small_pool;
			image.charge.Reclassify(category);
			g_recycled_bytes -= found->charge.bytes;
			g_recycled.erase(found);
		}
	}
	if (native_image == VK_NULL_HANDLE) {
		VmaAllocationInfo info {};
		const auto* create = static_cast<const vk::ImageCreateInfo::NativeType*>(image_info);
		auto result = vk::Result::eErrorOutOfDeviceMemory;
		VkResult pressure_spill_result = VK_RESULT_MAX_ENUM;
		VkResult main_result = VK_RESULT_MAX_ENUM;
		VkResult main_retry_result = VK_RESULT_MAX_ENUM;
		VkResult host_fallback_result = VK_RESULT_MAX_ENUM;
		VkResult unrestricted_fallback_result = VK_RESULT_MAX_ENUM;
		VkResult local_fallback_result = VK_RESULT_MAX_ENUM;
		VkResult local_reuse_result = VK_RESULT_MAX_ENUM;
		uint32_t host_fallback_types = 0;
		uint32_t local_fallback_types = 0;
		uint32_t local_reuse_types = 0;
		uint64_t local_fallback_headroom = 0;
		uint64_t local_fallback_growth = 0;
		uint64_t local_required = 0;
		uint64_t local_reuse_slack = 0;
		const bool texture = heap_texture ||
		                     (allocation == ImageAllocation::Texture && category != MemoryTelemetry::Kind::Depth);
		const uint32_t pressure_spill_types = texture ? TextureSpillTypes(*this) : 0;
		if (pressure_spill_types != 0) {
			VmaAllocationCreateInfo spill_info {};
			spill_info.flags          = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT |
			                            VMA_ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT;
			spill_info.usage          = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
			spill_info.memoryTypeBits = pressure_spill_types;
			spill_info.priority       = memory_priority_ext_enabled ? spill_priority : 0.0f;
			pressure_spill_result =
			    vmaCreateImage(spill_allocator, create, &spill_info, &native_image, &image.allocation, &info);
			result = static_cast<vk::Result>(pressure_spill_result);
			image.spilled = result == vk::Result::eSuccess;
		}
		if (result != vk::Result::eSuccess && wants_small_pool) {
			VmaAllocationCreateInfo pool_alloc {};
			pool_alloc.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			pool_alloc.pool  = small_texture_pool;
			main_result =
			    vmaCreateImage(allocator, create, &pool_alloc, &native_image, &image.allocation, &info);
			result          = static_cast<vk::Result>(main_result);
			from_small_pool = result == vk::Result::eSuccess;
		}
		if (result != vk::Result::eSuccess) {
			main_result =
			    vmaCreateImage(allocator, create, &alloc_info, &native_image, &image.allocation, &info);
			result = static_cast<vk::Result>(main_result);
		}
		if (result != vk::Result::eSuccess) {
			DestroyRecycledImages(allocator);
			main_retry_result =
			    vmaCreateImage(allocator, create, &alloc_info, &native_image, &image.allocation, &info);
			result = static_cast<vk::Result>(main_retry_result);
		}
		if (result != vk::Result::eSuccess && spill_allocator != nullptr) {
			host_fallback_types = NonDeviceLocalMemoryTypes();
			VmaAllocationCreateInfo spill_info {};
			spill_info.flags          = VMA_ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT;
			spill_info.usage          = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
			spill_info.memoryTypeBits = host_fallback_types;
			spill_info.priority       = memory_priority_ext_enabled ? spill_priority : 0.0f;
			if (host_fallback_types != 0) {
				host_fallback_result =
				    vmaCreateImage(spill_allocator, create, &spill_info, &native_image, &image.allocation, &info);
				result = static_cast<vk::Result>(host_fallback_result);
			}
			if (host_fallback_types == 0 || result == vk::Result::eErrorFeatureNotPresent) {
				if (result == vk::Result::eErrorFeatureNotPresent) {
					static std::atomic<uint32_t> optimal_fallback_reported {0};
					if (optimal_fallback_reported.fetch_add(1, std::memory_order_relaxed) < 4) {
						LOGF("Vulkan memory: optimal image %ux%u cannot use host memory; spilling without "
						     "type filter\n",
						     image_info.extent.width, image_info.extent.height);
					}
				}
				spill_info.memoryTypeBits = 0;
				unrestricted_fallback_result =
				    vmaCreateImage(spill_allocator, create, &spill_info, &native_image, &image.allocation, &info);
				result = static_cast<vk::Result>(unrestricted_fallback_result);
			}
#if defined(_WIN32)
			if ((depth_attachment || (image_info.usage & vk::ImageUsageFlagBits::eSampled)) &&
			    main_retry_result == VK_ERROR_OUT_OF_DEVICE_MEMORY && host_fallback_result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
				static std::mutex local_spill_mutex;
				std::scoped_lock lock(local_spill_mutex);
				const auto plan = LocalImageSpillTypes(*this, image_info);
				local_fallback_types = texture || depth_attachment ? plan.types : 0;
				local_reuse_types = plan.reuse_types;
				local_fallback_headroom = plan.headroom;
				local_fallback_growth = plan.growth;
				local_required = plan.required;
				local_reuse_slack = plan.reuse_slack;
				const bool reuse = local_fallback_types == 0;
				if (!reuse || local_reuse_types != 0) {
					spill_info.flags = reuse ? VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT
					                         : VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
					spill_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
					spill_info.memoryTypeBits = reuse ? local_reuse_types : local_fallback_types;
					spill_info.priority = memory_priority_ext_enabled ? main_priority : 0.0f;
					const auto local_result =
					    vmaCreateImage(spill_allocator, create, &spill_info, &native_image, &image.allocation, &info);
					(reuse ? local_reuse_result : local_fallback_result) = local_result;
					result = static_cast<vk::Result>(local_result);
					if (result == vk::Result::eSuccess) {
						static std::atomic<uint32_t> texture_reported {0};
						static std::atomic<uint32_t> image_reported {0};
						auto& reported = texture ? texture_reported : image_reported;
						if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
							std::fprintf(stderr,
							             "[kyty-image-alloc] local fallback succeeded type=%u bytes=%" PRIu64
							             " headroom=%" PRIu64 " growth=%" PRIu64
							             " mode=%s reuse_slack=%" PRIu64 " allocation=%u extent=%ux%u\n",
							             info.memoryType, uint64_t {info.size}, plan.headroom, plan.growth,
							             reuse ? "reuse" : "growth", plan.reuse_slack, static_cast<unsigned>(allocation),
							             create->extent.width, create->extent.height);
						}
					}
				}
			}
#endif
			if (result == vk::Result::eSuccess) {
				image.spilled = true;
				static std::atomic<uint32_t> reported {0};
				if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
					LOGF("Vulkan memory: an image of %ux%u past the heap limit is placed by the spill allocator\n",
					     image_info.extent.width, image_info.extent.height);
				}
			}
		}
		if (result != vk::Result::eSuccess) {
			std::fprintf(
			    stderr,
			    "[kyty-image-alloc] failed result=%d allocation=%u extent=%ux%ux%u format=%d type=%d "
			    "tiling=%d usage=0x%x flags=0x%x mips=%u layers=%u samples=0x%x "
			    "pressure_spill=%d pressure_spill_types=0x%x main=%d main_retry=%d "
			    "host_fallback=%d host_fallback_types=0x%x unrestricted_fallback=%d "
			    "local_fallback=%d local_fallback_types=0x%x local_fallback_headroom=%" PRIu64
			    " local_fallback_growth=%" PRIu64 " local_reuse=%d local_reuse_types=0x%x "
			    "local_required=%" PRIu64 " local_reuse_slack=%" PRIu64 " unattempted=%d\n",
			    static_cast<int>(result), static_cast<unsigned>(allocation), create->extent.width,
			    create->extent.height, create->extent.depth, static_cast<int>(create->format),
			    static_cast<int>(create->imageType), static_cast<int>(create->tiling), create->usage,
			    create->flags, create->mipLevels, create->arrayLayers, static_cast<unsigned>(create->samples),
			    static_cast<int>(pressure_spill_result), pressure_spill_types, static_cast<int>(main_result),
			    static_cast<int>(main_retry_result), static_cast<int>(host_fallback_result), host_fallback_types,
			    static_cast<int>(unrestricted_fallback_result), static_cast<int>(local_fallback_result),
			    local_fallback_types, local_fallback_headroom, local_fallback_growth, static_cast<int>(local_reuse_result),
			    local_reuse_types, local_required, local_reuse_slack, static_cast<int>(VK_RESULT_MAX_ENUM));
			image.image = native_image;
			LogMemoryBudget();
			return false;
		}
		image.charge.Add(category, IsLocalMemoryType(info.memoryType), info.size);
	}
	image.image = native_image;

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.recyclable        = Recyclable(image_info) && !image.spilled;
	image.allocation_policy = allocation;
	image.small_pool        = from_small_pool;
	image.flags             = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	vk::ImageCreateInfo create {};
	create.flags         = image.flags;
	create.imageType     = image.image_type;
	create.format        = image.format;
	create.extent        = image.extent;
	create.mipLevels     = image.mip_levels;
	create.arrayLayers   = image.layers;
	create.samples       = static_cast<vk::SampleCountFlagBits>(image.samples);
	create.tiling        = vk::ImageTiling::eOptimal;
	create.usage         = image.usage;
	create.sharingMode   = vk::SharingMode::eExclusive;
	create.initialLayout = vk::ImageLayout::eUndefined;
	if (image.recyclable && !LocalMemoryCrowded()) {
		std::lock_guard lock(g_recycled_mutex);
		g_recycled.push_back({create, image.image, image.allocation, image.charge,
		                      image.allocation_policy, image.small_pool});
		g_recycled_bytes += image.charge.bytes;
		while (g_recycled.size() > RecycledImagesMax || g_recycled_bytes > RecycledImageBytesMax) {
			const auto& oldest = g_recycled.front();
			Graveyard().Push(allocator, oldest.image, oldest.allocation, oldest.charge);
			g_recycled_bytes -= oldest.charge.bytes;
			g_recycled.erase(g_recycled.begin());
		}
	} else {
		Graveyard().Push(image.spilled ? spill_allocator : allocator, image.image, image.allocation, image.charge);
	}
	image.charge            = {};
	image.image             = nullptr;
	image.allocation        = nullptr;
	image.spilled           = false;
	image.allocation_policy = ImageAllocation::PreferDevice;
	image.small_pool        = false;
}

bool GraphicContext::TrimRecycledImages() {
	if (allocator == nullptr) {
		return false;
	}
	return DestroyRecycledImages(allocator);
}

size_t GraphicContext::RecycledImageCount() const {
	std::lock_guard lock(g_recycled_mutex);
	return g_recycled.size();
}

}
