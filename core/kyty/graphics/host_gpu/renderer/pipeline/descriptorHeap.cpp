#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeapSlots.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <utility>

namespace Libs::Graphics {
namespace {

constexpr uint32_t   DescriptorHeapCount = 1024;
constexpr std::array DescriptorPoolSizes = {
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize {vk::DescriptorType::eUniformBuffer, 4096},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, DescriptorHeap::MaxSampledImages},
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 1024},
};

constexpr uint32_t LargeSetsPerPool             = 4;
constexpr uint32_t ExactTransientSampledImages = 32768u;
constexpr uint64_t OneShotSampledImageBudget   = 1u << 20u;
constexpr uint32_t TablePoolDescriptors         = 1u << 18u;
constexpr size_t   SpareTablePools              = 4;
constexpr uint32_t TablePoolSets                = 256;
constexpr uint32_t MinRuntimeTableImages        = 4096;

std::mutex                                                                       g_layout_mutex;
std::unordered_map<vk::DescriptorSetLayout, std::vector<vk::DescriptorPoolSize>> g_layout_sizes;
std::unordered_map<vk::DescriptorSetLayout, uint64_t>                            g_layout_signatures;

vk::DescriptorPoolSize* FindSize(std::vector<vk::DescriptorPoolSize>& sizes,
                                 vk::DescriptorType                   type) {
	const auto size = std::find_if(sizes.begin(), sizes.end(),
	                               [&](const auto& size) { return size.type == type; });
	return size == sizes.end() ? nullptr : &*size;
}

bool DescriptorMemoryPressure(vk::Result result) {
	return result == vk::Result::eErrorOutOfHostMemory || result == vk::Result::eErrorOutOfDeviceMemory;
}

bool DescriptorPoolFull(vk::Result result) {
	return result == vk::Result::eErrorOutOfPoolMemory || result == vk::Result::eErrorFragmentedPool;
}

void ReportPersistentDescriptorFailure(const char* operation, vk::Result result,
                                       std::span<const vk::DescriptorPoolSize> sizes, size_t persistent_sets) {
	std::string counts;
	for (const auto& size: sizes) {
		counts += " " + vk::to_string(size.type) + "=" + std::to_string(size.descriptorCount);
	}
	if (!DescriptorMemoryPressure(result) && !DescriptorPoolFull(result)) {
		EXIT("persistent descriptor %s failed: %s (%zu live sets, layout:%s)\n", operation,
		     vk::to_string(result).c_str(), persistent_sets, counts.c_str());
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-descriptors] persistent descriptor {} failed: {} ({} live sets, layout:{})\n",
	    operation, vk::to_string(result), persistent_sets, counts));
}

bool Holds(std::span<const vk::DescriptorPoolSize> pool, std::span<const vk::DescriptorPoolSize> layout) {
	return std::ranges::all_of(layout, [&](const auto& needed) {
		const auto size = std::ranges::find(pool, needed.type, &vk::DescriptorPoolSize::type);
		return size != pool.end() && size->descriptorCount >= needed.descriptorCount;
	});
}

std::vector<vk::DescriptorPoolSize> LargePoolSizes(std::span<const vk::DescriptorPoolSize> layout) {
	std::vector<vk::DescriptorPoolSize> sizes(DescriptorPoolSizes.begin(),
	                                          DescriptorPoolSizes.end());
	for (const auto& needed: layout) {
		const auto count = needed.descriptorCount * LargeSetsPerPool;
		if (auto* size = FindSize(sizes, needed.type); size != nullptr) {
			size->descriptorCount = std::max(size->descriptorCount, count);
		} else {
			sizes.push_back({needed.type, count});
		}
	}
	return sizes;
}

}

void DescriptorHeap::RegisterLayout(vk::DescriptorSetLayout                         layout,
                                    std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	std::vector<vk::DescriptorPoolSize> sizes;
	for (const auto& binding: bindings) {
		if (binding.descriptorCount == 0) {
			continue;
		}
		if (auto* size = FindSize(sizes, binding.descriptorType); size != nullptr) {
			size->descriptorCount += binding.descriptorCount;
		} else {
			sizes.push_back({binding.descriptorType, binding.descriptorCount});
		}
	}
	uint64_t signature = 0xcbf29ce484222325ull;
	for (const auto& binding: bindings) {
		for (const uint64_t value: {uint64_t {binding.binding}, static_cast<uint64_t>(binding.descriptorType),
		                            uint64_t {binding.descriptorCount}, static_cast<uint64_t>(VkShaderStageFlags(binding.stageFlags))}) {
			signature = (signature ^ value) * 0x100000001b3ull;
			signature ^= signature >> 29u;
		}
	}
	std::lock_guard lock(g_layout_mutex);
	g_layout_sizes[layout]      = std::move(sizes);
	g_layout_signatures[layout] = signature | 1u;
}

void DescriptorHeap::UnregisterLayout(vk::DescriptorSetLayout layout) {
	if (!layout) {
		return;
	}
	std::lock_guard lock(g_layout_mutex);
	g_layout_sizes.erase(layout);
	g_layout_signatures.erase(layout);
}

uint64_t DescriptorHeap::LayoutSignature(vk::DescriptorSetLayout layout) {
	std::lock_guard lock(g_layout_mutex);
	const auto      found = g_layout_signatures.find(layout);
	return found != g_layout_signatures.end() ? found->second : 0u;
}

DescriptorHeap::DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore)
    : m_graphics(graphics), m_master_semaphore(master_semaphore) {
	CreateDescriptorPool(DescriptorPoolSizes);
	CreateRuntimeTableLayout();
	if (m_graphics.ray_query_enabled && m_graphics.driver_id == vk::DriverId::eAmdProprietary) {
		const vk::DescriptorSetLayoutBinding binding {
		    0u, vk::DescriptorType::eAccelerationStructureKHR, 1u, vk::ShaderStageFlagBits::eAll, nullptr};
		vk::DescriptorSetLayoutCreateInfo layout_info {};
		layout_info.bindingCount = 1;
		layout_info.pBindings    = &binding;
		EXIT_IF(m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_graphics.ray_query_layout) !=
		        vk::Result::eSuccess);
	}
}

void DescriptorHeap::CreateRuntimeTableLayout() {
	if (!m_graphics.runtime_descriptor_arrays) return;
	vk::PhysicalDeviceVulkan12Properties properties12 {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &properties12;
	m_graphics.physical_device.getProperties2(&properties);
	const auto&    limits = properties.properties.limits;
	const uint64_t fixed = MaxSampledImages;
	uint64_t       heap  = m_graphics.image_heap_capacity;
	if (heap == 0u) {
		vk::PhysicalDeviceVulkan12Features features12 {};
		vk::PhysicalDeviceFeatures2        features {};
		features.pNext = &features12;
		m_graphics.physical_device.getFeatures2(&features);
		const uint32_t device_limit = ImageHeapSlots::DeviceDescriptorLimit({
		    .max_set_update_after_bind_sampled_images       = properties12.maxDescriptorSetUpdateAfterBindSampledImages,
		    .max_per_stage_update_after_bind_sampled_images = properties12.maxPerStageDescriptorUpdateAfterBindSampledImages,
		    .max_per_stage_update_after_bind_resources      = properties12.maxPerStageUpdateAfterBindResources,
		    .max_update_after_bind_descriptors_in_all_pools = properties12.maxUpdateAfterBindDescriptorsInAllPools,
		    .sampled_image_update_after_bind                = m_graphics.image_heap_descriptor_indexing &&
		                                       features12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE,
		    .partially_bound                                = m_graphics.image_heap_descriptor_indexing &&
		                                       features12.descriptorBindingPartiallyBound == VK_TRUE,
		    .update_unused_while_pending                    = m_graphics.image_heap_descriptor_indexing &&
		                                       features12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE,
		});
		uint64_t       local_budget = m_graphics.GetLocalMemoryUsage().target;
		if (local_budget == 0u) {
			const auto& memory = m_graphics.physical_device_memory_properties;
			for (uint32_t h = 0; h < memory.memoryHeapCount; ++h) {
				if (memory.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
					local_budget += memory.memoryHeaps[h].size;
				}
			}
		}
		heap = ImageHeapSlots::PlanHeapBudget(device_limit, local_budget).effective_capacity;
	}
	const auto     room   = [](uint64_t limit, uint64_t used) { return limit > used ? limit - used : uint64_t {0}; };
	const auto     count  = std::min<uint64_t>(
        {uint64_t {MaxRuntimeTableImages}, room(limits.maxPerStageDescriptorSampledImages, fixed),
	          room(limits.maxDescriptorSetSampledImages, fixed),
	          room(properties12.maxPerStageDescriptorUpdateAfterBindSampledImages, fixed + heap),
	          room(properties12.maxDescriptorSetUpdateAfterBindSampledImages, fixed + heap),
	          room(limits.maxPerStageResources, fixed + heap + 1u),
	          room(properties12.maxPerStageUpdateAfterBindResources, fixed + heap + 1u)});
	if (count < MinRuntimeTableImages) return;
	const vk::DescriptorBindingFlags flags =
	    vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eVariableDescriptorCount;
	vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info {};
	flags_info.bindingCount  = 1;
	flags_info.pBindingFlags = &flags;
	vk::DescriptorSetLayoutBinding binding {ShaderRecompiler::IR::RuntimeTableBinding, vk::DescriptorType::eSampledImage,
	                                        static_cast<uint32_t>(count), vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.pNext        = &flags_info;
	layout_info.bindingCount = 1;
	layout_info.pBindings    = &binding;
	vk::DescriptorSetVariableDescriptorCountLayoutSupport variable_support {};
	vk::DescriptorSetLayoutSupport                       support {};
	support.pNext = &variable_support;
	m_graphics.device.getDescriptorSetLayoutSupport(&layout_info, &support);
	if (support.supported != VK_TRUE || variable_support.maxVariableDescriptorCount < MinRuntimeTableImages) return;
	binding.descriptorCount = std::min(binding.descriptorCount, variable_support.maxVariableDescriptorCount);
	EXIT_IF(m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_graphics.runtime_table_layout) !=
	        vk::Result::eSuccess);
	const vk::DescriptorSetLayoutCreateInfo empty_info {};
	EXIT_IF(m_graphics.device.createDescriptorSetLayout(&empty_info, nullptr, &m_graphics.empty_set_layout) !=
	        vk::Result::eSuccess);
	m_graphics.runtime_table_limit = binding.descriptorCount;
	ShaderRecompiler::IR::SetRuntimeImageTableLimit(m_graphics.runtime_table_limit);
	LOGF("Run-time image tables: up to %u sampled images per dispatch\n", m_graphics.runtime_table_limit);
}

vk::Result DescriptorHeap::NextRuntimeTablePool(uint32_t descriptors) {
	if (m_table_pool.pool != nullptr) m_table_pending.emplace_back(m_table_pool, m_master_semaphore.CurrentTick());
	m_table_pool = {};
	++m_table_generation;
	if (!m_table_pending.empty() && !m_master_semaphore.IsFree(m_table_pending.front().second)) {
		m_master_semaphore.Refresh();
	}
	while (!m_table_pending.empty() && m_master_semaphore.IsFree(m_table_pending.front().second)) {
		const auto pool = m_table_pending.front().first;
		m_table_pending.pop_front();
		if (m_table_spare.size() < SpareTablePools) {
			EXIT_IF(m_graphics.device.resetDescriptorPool(pool.pool, {}) != vk::Result::eSuccess);
			m_table_spare.push_back(pool);
		} else {
			MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
		}
	}
	const auto spare = std::ranges::find_if(m_table_spare, [&](const TablePool& pool) { return pool.descriptors >= descriptors; });
	if (spare != m_table_spare.end()) {
		m_table_pool = *spare;
		m_table_spare.erase(spare);
	} else {
		const vk::DescriptorPoolSize size {vk::DescriptorType::eSampledImage, std::max(TablePoolDescriptors, descriptors)};
		vk::DescriptorPoolCreateInfo create {};
		create.maxSets       = TablePoolSets;
		create.poolSizeCount = 1;
		create.pPoolSizes    = &size;
		const auto result = MemoryTelemetry::Create(m_graphics.device, create, m_table_pool.pool);
		if (result != vk::Result::eSuccess) return result;
		m_table_pool.descriptors = size.descriptorCount;
	}
	m_table_free      = m_table_pool.descriptors;
	m_table_free_sets = TablePoolSets;
	return vk::Result::eSuccess;
}

vk::DescriptorSet DescriptorHeap::CommitRuntimeTable(uint32_t descriptors, bool under_pressure) {
	EXIT_IF(!m_graphics.runtime_table_layout || descriptors == 0u || descriptors > m_graphics.runtime_table_limit);
	vk::DescriptorSetVariableDescriptorCountAllocateInfo variable {};
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts  = &descriptors;
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.pNext              = &variable;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_graphics.runtime_table_layout;
	vk::DescriptorSet set;
	const auto allocate_set = [&] {
		allocate.descriptorPool = m_table_pool.pool;
		return m_graphics.device.allocateDescriptorSets(&allocate, &set);
	};
	auto result = vk::Result::eErrorOutOfPoolMemory;
	if (m_table_pool.pool != nullptr && m_table_free >= descriptors && m_table_free_sets != 0u) {
		result = allocate_set();
	}
	if (!under_pressure && DescriptorPoolFull(result)) {
		result = NextRuntimeTablePool(descriptors);
		if (result == vk::Result::eSuccess) result = allocate_set();
	}
	if (result != vk::Result::eSuccess) {
		if (!DescriptorMemoryPressure(result) && !DescriptorPoolFull(result)) {
			EXIT("runtime table set allocation failed: %s (%u sampled images)\n",
			     vk::to_string(result).c_str(), descriptors);
		}
		const auto reclaimed = ReclaimCompletedPools();
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-descriptors] runtime table fallback for {} sampled images after {} ({} pools reclaimed)\n",
		    descriptors, vk::to_string(result), reclaimed));
		const std::array sizes {vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, descriptors}};
		return AllocateOneShot(m_graphics.runtime_table_layout, sizes, &variable, result);
	}
	m_table_free -= descriptors;
	--m_table_free_sets;
	return set;
}

vk::DescriptorSet DescriptorHeap::CommitPersistentRuntimeTable(uint32_t descriptors) {
	EXIT_IF(!m_graphics.runtime_table_layout || descriptors == 0u || descriptors > m_graphics.runtime_table_limit);
	const std::array sizes {vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, descriptors}};
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = 1;
	create.poolSizeCount = 1;
	create.pPoolSizes    = sizes.data();
	vk::DescriptorPool pool;
	const auto pool_result = MemoryTelemetry::Create(m_graphics.device, create, pool);
	if (pool_result != vk::Result::eSuccess) {
		m_one_shot_pressure |= DescriptorMemoryPressure(pool_result);
		ReportPersistentDescriptorFailure("runtime table pool creation", pool_result, sizes, m_persistent_pools.size());
		return {};
	}
	vk::DescriptorSetVariableDescriptorCountAllocateInfo variable {};
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts  = &descriptors;
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.pNext              = &variable;
	allocate.descriptorPool     = pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_graphics.runtime_table_layout;
	vk::DescriptorSet set;
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, &set);
	if (result != vk::Result::eSuccess) {
		m_one_shot_pressure |= DescriptorMemoryPressure(result);
		MemoryTelemetry::Destroy(m_graphics.device, pool);
		ReportPersistentDescriptorFailure("runtime table set allocation", result, sizes, m_persistent_pools.size());
		return {};
	}
	m_persistent_pools.emplace(set, pool);
	return set;
}

DescriptorHeap::~DescriptorHeap() {
	MemoryTelemetry::Destroy(m_graphics.device, m_table_pool.pool);
	for (const auto& [pool, tick]: m_table_pending) {
		if (tick < m_master_semaphore.CurrentTick()) m_master_semaphore.Wait(tick);
		MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	}
	for (const auto& pool: m_table_spare) MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	if (m_graphics.runtime_table_layout) m_graphics.device.destroyDescriptorSetLayout(m_graphics.runtime_table_layout, nullptr);
	if (m_graphics.empty_set_layout) m_graphics.device.destroyDescriptorSetLayout(m_graphics.empty_set_layout, nullptr);
	if (m_graphics.ray_query_layout) m_graphics.device.destroyDescriptorSetLayout(m_graphics.ray_query_layout, nullptr);
	m_graphics.runtime_table_layout = nullptr;
	m_graphics.empty_set_layout     = nullptr;
	m_graphics.ray_query_layout     = nullptr;
	m_graphics.runtime_table_limit  = 0;
	ShaderRecompiler::IR::SetRuntimeImageTableLimit(0);
	MemoryTelemetry::Destroy(m_graphics.device, m_current_pool.pool);
	for (const auto& [set, pool]: m_persistent_pools) {
		MemoryTelemetry::Destroy(m_graphics.device, pool);
	}
	for (const auto& [pool, tick]: m_pending_pools) {
		m_master_semaphore.Wait(tick);
		MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	}
	for (const auto& entry: m_one_shot_pools) MemoryTelemetry::Destroy(m_graphics.device, entry.first.pool);
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout layout) {
	KYTY_PROFILER_FUNCTION();
	auto& batch = m_sets[layout];
	if (batch.size != 0) {
		return batch.sets[--batch.size];
	}
	const auto& needs   = LayoutSizes(layout);
	const auto sampled = std::ranges::find(needs, vk::DescriptorType::eSampledImage, &vk::DescriptorPoolSize::type);
	if (sampled != needs.end() && sampled->descriptorCount >= ExactTransientSampledImages) {
		(void)ReclaimCompletedOneShotPools();
		auto exact = TryAllocateOneShot(layout, needs, nullptr);
		if (DescriptorMemoryPressure(exact.result)) {
			const auto reclaimed = ReclaimCompletedPools();
			if (reclaimed != 0) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "[kyty-descriptors] exact transient allocation returned {} for {} sampled images. "
				    "Retrying after reclaiming {} descriptor pools\n",
				    vk::to_string(exact.result), sampled->descriptorCount, reclaimed));
				exact = TryAllocateOneShot(layout, needs, nullptr);
			}
		}
		if (exact.result == vk::Result::eSuccess) return exact.set;
		if (!DescriptorMemoryPressure(exact.result) && !DescriptorPoolFull(exact.result)) {
			EXIT("exact transient descriptor %s failed: %s (%u sampled images)\n",
			     exact.operation, vk::to_string(exact.result).c_str(), sampled->descriptorCount);
		}
	}

	if (Allocate(layout, batch)) {
		return batch.sets[--batch.size];
	}

	RetireCurrentPool();
	if (!m_master_semaphore.IsFree(m_pending_pools.front().second)) {
		m_master_semaphore.Refresh();
	}
	auto reusable = m_pending_pools.end();
	for (auto it = m_pending_pools.begin(); it != m_pending_pools.end() && m_master_semaphore.IsFree(it->second); ++it) {
		if (Holds(it->first.sizes, needs)) {
			reusable = it;
			break;
		}
	}
	if (reusable != m_pending_pools.end()) {
		auto pool = std::move(reusable->first);
		m_pending_pools.erase(reusable);
		EXIT_IF(m_graphics.device.resetDescriptorPool(pool.pool, {}) != vk::Result::eSuccess);
		UsePool(std::move(pool));
	} else if (Holds(DescriptorPoolSizes, needs)) {
		CreateDescriptorPool(DescriptorPoolSizes);
	} else {
		CreateDescriptorPool(LargePoolSizes(needs));
	}

	m_sets.clear();
	auto& fresh_batch = m_sets[layout];
	if (Allocate(layout, fresh_batch)) {
		return fresh_batch.sets[--fresh_batch.size];
	}

	const auto sizes = LargePoolSizes(needs);
	RetireCurrentPool();
	CreateDescriptorPool(sizes);
	m_sets.clear();
	auto& large_batch = m_sets[layout];
	if (!Allocate(layout, large_batch)) {
		std::string counts;
		for (const auto& size: sizes) {
			counts += " " + vk::to_string(size.type) + "=" + std::to_string(size.descriptorCount);
		}
		EXIT("descriptor set does not fit a pool sized for it:%s\n", counts.c_str());
	}
	return large_batch.sets[--large_batch.size];
}

vk::DescriptorSet DescriptorHeap::CommitPersistent(vk::DescriptorSetLayout layout) {
	const auto&                  sizes = LayoutSizes(layout);
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = 1;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	vk::DescriptorPool pool;
	const auto pool_result = MemoryTelemetry::Create(m_graphics.device, create, pool);
	if (pool_result != vk::Result::eSuccess) {
		ReportPersistentDescriptorFailure("pool creation", pool_result, sizes, m_persistent_pools.size());
		return {};
	}
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &layout;
	vk::DescriptorSet set;
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, &set);
	if (result != vk::Result::eSuccess) {
		MemoryTelemetry::Destroy(m_graphics.device, pool);
		ReportPersistentDescriptorFailure("set allocation", result, sizes, m_persistent_pools.size());
		return {};
	}
	m_persistent_pools.emplace(set, pool);
	return set;
}

void DescriptorHeap::ReleasePersistent(vk::DescriptorSet set) {
	if (set) {
		const auto pool = m_persistent_pools.find(set);
		EXIT_IF(pool == m_persistent_pools.end());
		MemoryTelemetry::Destroy(m_graphics.device, pool->second);
		m_persistent_pools.erase(pool);
	}
}

void DescriptorHeap::ForgetLayout(vk::DescriptorSetLayout layout) {
	if (!layout) {
		return;
	}
	m_sets.erase(layout);
	m_layout_sizes.erase(layout);
}

void DescriptorHeap::TrimCompletedPools() {
	++m_trims;
	if (m_pending_pools.size() <= SparePools && m_one_shot_pools.empty()) {
		return;
	}
	m_master_semaphore.Refresh();
	(void)ReclaimCompletedOneShotPools();
	while (m_pending_pools.size() > SparePools && m_master_semaphore.IsFree(m_pending_pools[SparePools].second) &&
	       m_trims - m_pending_pools.front().first.retired_trim > SpareIdleTrims) {
		MemoryTelemetry::Destroy(m_graphics.device, m_pending_pools.front().first.pool);
		m_pending_pools.pop_front();
	}
}

uint64_t DescriptorHeap::LayoutDescriptors(vk::DescriptorSetLayout layout) {
	uint64_t descriptors = 0;
	for (const auto& size: LayoutSizes(layout)) descriptors += size.descriptorCount;
	return descriptors;
}

const std::vector<vk::DescriptorPoolSize>&
DescriptorHeap::LayoutSizes(vk::DescriptorSetLayout layout) {
	auto found = m_layout_sizes.find(layout);
	if (found == m_layout_sizes.end()) {
		std::vector<vk::DescriptorPoolSize> sizes;
		{
			std::lock_guard lock(g_layout_mutex);
			if (const auto registered = g_layout_sizes.find(layout);
			    registered != g_layout_sizes.end()) {
				sizes = registered->second;
			}
		}
		found = m_layout_sizes.emplace(layout, std::move(sizes)).first;
	}
	return found->second;
}

void DescriptorHeap::RetireCurrentPool() {
	m_current_pool.retired_trim = m_trims;
	m_pending_pools.emplace_back(std::move(m_current_pool), m_master_semaphore.CurrentTick());
	m_current_pool = {};
}

size_t DescriptorHeap::ReclaimCompletedOneShotPools() {
	size_t reclaimed = 0;
	while (!m_one_shot_pools.empty() && m_master_semaphore.IsFree(m_one_shot_pools.front().second)) {
		const auto& pool = m_one_shot_pools.front().first;
		MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
		m_one_shot_sampled_images -= pool.sampled_images;
		m_one_shot_pools.pop_front();
		++reclaimed;
	}
	return reclaimed;
}

uint64_t DescriptorHeap::PendingOneShotSampledImagesUnderPressure() {
	const bool pressure = std::exchange(m_one_shot_pressure, false);
	if (m_one_shot_sampled_images == 0 || (!pressure && m_one_shot_sampled_images < OneShotSampledImageBudget)) return 0;
	m_master_semaphore.Refresh();
	(void)ReclaimCompletedOneShotPools();
	return pressure || m_one_shot_sampled_images >= OneShotSampledImageBudget ? m_one_shot_sampled_images : 0;
}

size_t DescriptorHeap::ReclaimCompletedPools() {
	m_master_semaphore.Refresh();
	size_t reclaimed = ReclaimCompletedOneShotPools();
	while (!m_pending_pools.empty() && m_master_semaphore.IsFree(m_pending_pools.front().second)) {
		MemoryTelemetry::Destroy(m_graphics.device, m_pending_pools.front().first.pool);
		m_pending_pools.pop_front();
		++reclaimed;
	}
	while (!m_table_pending.empty() && m_master_semaphore.IsFree(m_table_pending.front().second)) {
		MemoryTelemetry::Destroy(m_graphics.device, m_table_pending.front().first.pool);
		m_table_pending.pop_front();
		++reclaimed;
	}
	for (const auto& pool: m_table_spare) MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	reclaimed += m_table_spare.size();
	m_table_spare.clear();
	return reclaimed;
}

size_t DescriptorHeap::ReclaimOneShotUnderPressure() {
	const auto completed = ReclaimCompletedPools();
#if defined(ANYPS5_KYTY)
	if (completed != 0) return completed;
	const auto submitted = m_master_semaphore.SubmittedTick();
	const auto current   = m_master_semaphore.CurrentTick();
	const auto reached   = m_master_semaphore.KnownGpuTick();
	uint64_t   target    = 0;
	const auto consider  = [&](const auto& pending) {
		if (pending.empty()) return;
		const auto tick = pending.front().second;
		if (reached < tick && tick <= submitted && tick < current && (target == 0 || tick < target)) target = tick;
	};
	consider(m_one_shot_pools);
	consider(m_pending_pools);
	consider(m_table_pending);
	if (target == 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-descriptors] no submitted retirement to wait for (GPU {}, submitted {}, current {}; "
		    "{} exact, {} transient, {} table pools pending)\n",
		    reached, submitted, current, m_one_shot_pools.size(), m_pending_pools.size(), m_table_pending.size()));
		return 0;
	}
	m_master_semaphore.Wait(target);
	const size_t reclaimed = ReclaimCompletedPools();
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-descriptors] waited for submitted retirement {} (GPU {}, submitted {}, current {}); "
	    "reclaimed {} descriptor pools\n",
	    target, reached, submitted, current, reclaimed));
	return reclaimed;
#else
	return completed;
#endif
}

bool DescriptorHeap::Allocate(vk::DescriptorSetLayout layout, Batch& batch) {
	const auto& needs = LayoutSizes(layout);
	uint32_t    count = std::min(DescriptorSetBatch, m_free_sets);
	for (const auto& needed: needs) {
		const auto* free = FindSize(m_free, needed.type);
		count =
		    std::min(count, free == nullptr ? 0 : free->descriptorCount / needed.descriptorCount);
		if (needed.type == vk::DescriptorType::eSampledImage &&
		    needed.descriptorCount >= ShaderRecompiler::IR::MaxIndirectDescriptorProbes / 2u) {
			count = std::min(count, 1u);
		}
	}
	if (count == 0) {
		return false;
	}

	std::array<vk::DescriptorSetLayout, DescriptorSetBatch> layouts;
	layouts.fill(layout);

	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_current_pool.pool;
	allocate.descriptorSetCount = count;
	allocate.pSetLayouts        = layouts.data();

	auto result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
	if (DescriptorMemoryPressure(result)) {
		const auto reclaimed = ReclaimCompletedPools();
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-descriptors] transient allocation of {} sets failed: {}. Reclaimed {} descriptor pools\n",
		    count, vk::to_string(result), reclaimed));
		if (count > 1 || reclaimed != 0) {
			count = 1;
			allocate.descriptorSetCount = count;
			result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
		}
		if (DescriptorMemoryPressure(result)) {
			batch.sets[0] = AllocateOneShot(layout, result);
			batch.size = 1;
			return true;
		}
	}
	if (result != vk::Result::eSuccess) {
		if (!DescriptorPoolFull(result)) {
			EXIT("transient descriptor allocation of %u sets failed: %s\n", count, vk::to_string(result).c_str());
		}
		m_free_sets = 0;
		return false;
	}
	m_free_sets -= count;
	for (const auto& needed: needs) {
		FindSize(m_free, needed.type)->descriptorCount -= needed.descriptorCount * count;
	}
	batch.size = count;
	return true;
}

vk::DescriptorSet DescriptorHeap::AllocateOneShot(vk::DescriptorSetLayout layout, vk::Result previous_result) {
	return AllocateOneShot(layout, LayoutSizes(layout), nullptr, previous_result);
}

vk::DescriptorSet DescriptorHeap::AllocateOneShot(vk::DescriptorSetLayout layout,
                                                 std::span<const vk::DescriptorPoolSize> sizes,
                                                 const void* next, vk::Result previous_result) {
	std::string counts;
	for (const auto& size: sizes) {
		counts += " " + vk::to_string(size.type) + "=" + std::to_string(size.descriptorCount);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-descriptors] trying a one-shot descriptor pool after {}. Layout:{}\n",
	    vk::to_string(previous_result), counts));

	auto one_shot = TryAllocateOneShot(layout, sizes, next);
	bool trimmed  = false;
	while (DescriptorMemoryPressure(one_shot.result)) {
		if (ReclaimOneShotUnderPressure() == 0) {
			if (trimmed) break;
			trimmed = true;
			m_graphics.TrimRecycledImages();
			Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-descriptors] one-shot {} still failed with {} after every submitted retirement; trimmed recycled images\n",
			    one_shot.operation, vk::to_string(one_shot.result)));
		}
		one_shot = TryAllocateOneShot(layout, sizes, next);
	}
	if (one_shot.result != vk::Result::eSuccess) {
		EXIT("one-shot descriptor %s failed: %s (layout:%s)\n", one_shot.operation,
		     vk::to_string(one_shot.result).c_str(), counts.c_str());
	}
	return one_shot.set;
}

DescriptorHeap::OneShotAllocation DescriptorHeap::TryAllocateOneShot(
    vk::DescriptorSetLayout layout, std::span<const vk::DescriptorPoolSize> sizes, const void* next) {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = 1;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	vk::DescriptorPool pool;
	const auto pool_result = MemoryTelemetry::Create(m_graphics.device, create, pool);
	if (pool_result != vk::Result::eSuccess) {
		m_one_shot_pressure |= DescriptorMemoryPressure(pool_result);
		return {nullptr, pool_result, "pool creation"};
	}

	vk::DescriptorSetAllocateInfo allocate {};
	allocate.pNext              = next;
	allocate.descriptorPool     = pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &layout;
	vk::DescriptorSet set;
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, &set);
	if (result != vk::Result::eSuccess) {
		m_one_shot_pressure |= DescriptorMemoryPressure(result);
		MemoryTelemetry::Destroy(m_graphics.device, pool);
		return {nullptr, result, "set allocation"};
	}

	const auto sampled = std::ranges::find(sizes, vk::DescriptorType::eSampledImage, &vk::DescriptorPoolSize::type);
	const auto sampled_images = sampled != sizes.end() ? sampled->descriptorCount : 0;
	m_one_shot_pools.emplace_back(OneShotPool {pool, sampled_images}, m_master_semaphore.CurrentTick());
	m_one_shot_sampled_images += sampled_images;
	return {set, result, nullptr};
}

void DescriptorHeap::CreateDescriptorPool(std::span<const vk::DescriptorPoolSize> sizes) {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = DescriptorHeapCount;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	Pool pool;
	pool.sizes.assign(sizes.begin(), sizes.end());
	auto result  = MemoryTelemetry::Create(m_graphics.device, create, pool.pool);
	bool trimmed = false;
	while (DescriptorMemoryPressure(result)) {
		if (ReclaimOneShotUnderPressure() == 0) {
			if (trimmed) break;
			trimmed = true;
			m_graphics.TrimRecycledImages();
		}
		Log::WriteToConsoleAndLog(fmt::format("[kyty-descriptors] descriptor pool creation returned {}; retrying after reclaiming\n",
		                                      vk::to_string(result)));
		result = MemoryTelemetry::Create(m_graphics.device, create, pool.pool);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("descriptor pool creation failed: %s with nothing left to reclaim\n", vk::to_string(result).c_str());
	}
	UsePool(std::move(pool));
}

void DescriptorHeap::UsePool(Pool pool) {
	m_current_pool = std::move(pool);
	m_free         = m_current_pool.sizes;
	m_free_sets    = DescriptorHeapCount;
}

}
