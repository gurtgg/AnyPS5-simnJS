#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <mutex>
#include <string>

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

constexpr uint32_t LargeSetsPerPool              = 8;
constexpr uint32_t LargePoolMaxSets              = 64;
constexpr uint64_t MaxBatchedLayoutDescriptors   = 4096u;
constexpr uint32_t PersistentBucketSets          = 32;
constexpr uint32_t PersistentRuntimeBucketSets   = 16;
constexpr uint32_t TablePoolDescriptors          = 1u << 18u;
constexpr size_t   SpareTablePools               = 4;
constexpr uint32_t TablePoolSets                 = 256;
constexpr uint32_t MinRuntimeTableImages         = 4096;

std::mutex                                                                       g_layout_mutex;
std::unordered_map<vk::DescriptorSetLayout, std::vector<vk::DescriptorPoolSize>> g_layout_sizes;
std::unordered_map<vk::DescriptorSetLayout, uint64_t>                            g_layout_signatures;

vk::DescriptorPoolSize* FindSize(std::vector<vk::DescriptorPoolSize>& sizes,
                                 vk::DescriptorType                   type) {
	const auto size = std::find_if(sizes.begin(), sizes.end(),
	                               [&](const auto& size) { return size.type == type; });
	return size == sizes.end() ? nullptr : &*size;
}

bool Holds(std::span<const vk::DescriptorPoolSize> pool, std::span<const vk::DescriptorPoolSize> layout) {
	return std::ranges::all_of(layout, [&](const auto& needed) {
		const auto size = std::ranges::find(pool, needed.type, &vk::DescriptorPoolSize::type);
		return size != pool.end() && size->descriptorCount >= needed.descriptorCount;
	});
}

uint64_t TotalDescriptors(std::span<const vk::DescriptorPoolSize> sizes) {
	uint64_t total = 0;
	for (const auto& size: sizes) total += size.descriptorCount;
	return total;
}

bool AllocateSingle(vk::Device device, vk::DescriptorPool pool, std::vector<vk::DescriptorPoolSize>& free_sizes,
                    uint32_t& free_sets, vk::DescriptorSetLayout layout,
                    std::span<const vk::DescriptorPoolSize> needs, vk::DescriptorSet& set) {
	if (pool == nullptr || free_sets == 0 || !Holds(free_sizes, needs)) return false;
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &layout;
	const auto result           = device.allocateDescriptorSets(&allocate, &set);
	if (result != vk::Result::eSuccess) {
		EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory && result != vk::Result::eErrorFragmentedPool);
		free_sets = 0;
		return false;
	}
	--free_sets;
	for (const auto& needed: needs) {
		FindSize(free_sizes, needed.type)->descriptorCount -= needed.descriptorCount;
	}
	return true;
}

std::vector<vk::DescriptorPoolSize> LargePoolSizes(std::span<const vk::DescriptorPoolSize> layout) {
	std::vector<vk::DescriptorPoolSize> sizes(DescriptorPoolSizes.begin(),
	                                          DescriptorPoolSizes.end());
	for (const auto& needed: layout) {
		const auto count = needed.descriptorCount * LargeSetsPerPool;
		if (auto* size = FindSize(sizes, needed.type); size != nullptr) {
			size->descriptorCount += count;
		} else {
			sizes.push_back({needed.type, count});
		}
	}
	return sizes;
}

std::vector<vk::DescriptorPoolSize> PersistentPoolSizes(std::span<const vk::DescriptorPoolSize> layout) {
	std::vector<vk::DescriptorPoolSize> sizes;
	sizes.reserve(layout.size());
	for (const auto& needed: layout) {
		uint64_t count = uint64_t {needed.descriptorCount} * 8u;
		if (needed.type == vk::DescriptorType::eSampledImage) {
			count = std::max<uint64_t>(uint64_t {needed.descriptorCount} * 4u, DescriptorHeap::MaxSampledImages);
		} else if (needed.descriptorCount <= 128u) {
			count = uint64_t {needed.descriptorCount} * PersistentBucketSets;
		}
		sizes.push_back({needed.type, static_cast<uint32_t>(std::min<uint64_t>(count, UINT32_MAX))});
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

uint64_t DescriptorHeap::LayoutSignature(vk::DescriptorSetLayout layout) {
	std::lock_guard lock(g_layout_mutex);
	const auto      found = g_layout_signatures.find(layout);
	return found != g_layout_signatures.end() ? found->second : 0u;
}

DescriptorHeap::DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore)
    : m_graphics(graphics), m_master_semaphore(master_semaphore) {
	CreateDescriptorPool(DescriptorPoolSizes);
	CreateRuntimeTableLayout();
}

void DescriptorHeap::CreateRuntimeTableLayout() {
	if (!m_graphics.runtime_descriptor_arrays) return;
	vk::PhysicalDeviceVulkan12Properties properties12 {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &properties12;
	m_graphics.physical_device.getProperties2(&properties);
	const auto&    limits = properties.properties.limits;
	const uint64_t fixed  = MaxSampledImages;
	const uint64_t heap   = ShaderRecompiler::IR::ImageHeapCapacity;
	const auto     room   = [](uint64_t limit, uint64_t used) { return limit > used ? limit - used : uint64_t {0}; };
	const auto     count  = std::min<uint64_t>(
        {uint64_t {MaxRuntimeTableImages}, room(limits.maxPerStageDescriptorSampledImages, fixed),
	          room(limits.maxDescriptorSetSampledImages, fixed),
	          room(properties12.maxPerStageDescriptorUpdateAfterBindSampledImages, fixed + heap),
	          room(properties12.maxDescriptorSetUpdateAfterBindSampledImages, fixed + heap),
	          room(limits.maxPerStageResources, fixed + heap), room(properties12.maxPerStageUpdateAfterBindResources, fixed + heap)});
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

void DescriptorHeap::NextRuntimeTablePool(uint32_t descriptors) {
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
		EXIT_IF(MemoryTelemetry::Create(m_graphics.device, create, m_table_pool.pool) != vk::Result::eSuccess);
		m_table_pool.descriptors = size.descriptorCount;
	}
	m_table_free      = m_table_pool.descriptors;
	m_table_free_sets = TablePoolSets;
}

vk::DescriptorSet DescriptorHeap::CommitRuntimeTable(uint32_t descriptors) {
	EXIT_IF(!m_graphics.runtime_table_layout || descriptors == 0u || descriptors > m_graphics.runtime_table_limit);
	if (m_table_pool.pool == nullptr || m_table_free < descriptors || m_table_free_sets == 0u) {
		NextRuntimeTablePool(descriptors);
	}
	vk::DescriptorSetVariableDescriptorCountAllocateInfo variable {};
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts  = &descriptors;
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.pNext              = &variable;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_graphics.runtime_table_layout;
	vk::DescriptorSet set;
	allocate.descriptorPool = m_table_pool.pool;
	if (m_graphics.device.allocateDescriptorSets(&allocate, &set) != vk::Result::eSuccess) {
		NextRuntimeTablePool(descriptors);
		allocate.descriptorPool = m_table_pool.pool;
		EXIT_IF(m_graphics.device.allocateDescriptorSets(&allocate, &set) != vk::Result::eSuccess);
	}
	m_table_free -= descriptors;
	--m_table_free_sets;
	return set;
}

vk::DescriptorSet DescriptorHeap::CommitPersistentRuntimeTable(uint32_t descriptors) {
	EXIT_IF(!m_graphics.runtime_table_layout || descriptors == 0u || descriptors > m_graphics.runtime_table_limit);
	vk::DescriptorSetVariableDescriptorCountAllocateInfo variable {};
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts  = &descriptors;
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.pNext              = &variable;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_graphics.runtime_table_layout;

	const auto try_bucket = [&](size_t index, vk::DescriptorSet& set) {
		auto& bucket = m_persistent_buckets[index];
		if (!bucket.runtime_table || bucket.pool == nullptr || bucket.free_sets == 0u ||
		    bucket.free_sizes.empty() || bucket.free_sizes[0].descriptorCount < descriptors) {
			return false;
		}
		allocate.descriptorPool = bucket.pool;
		const auto result       = m_graphics.device.allocateDescriptorSets(&allocate, &set);
		if (result != vk::Result::eSuccess) {
			EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory && result != vk::Result::eErrorFragmentedPool);
			bucket.free_sets = 0;
			return false;
		}
		--bucket.free_sets;
		bucket.free_sizes[0].descriptorCount -= descriptors;
		++bucket.live_sets;
		m_persistent_pools.emplace(set, index);
		return true;
	};

	vk::DescriptorSet set;
	for (size_t i = 0; i < m_persistent_buckets.size(); ++i) {
		if (try_bucket(i, set)) return set;
	}

	const uint64_t pool_descriptors =
	    std::min<uint64_t>(std::max<uint64_t>(uint64_t {descriptors} * 4u, uint64_t {524288u}), UINT32_MAX);
	const vk::DescriptorPoolSize size {vk::DescriptorType::eSampledImage, static_cast<uint32_t>(pool_descriptors)};
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = PersistentRuntimeBucketSets;
	create.poolSizeCount = 1;
	create.pPoolSizes    = &size;
	PersistentPool bucket;
	EXIT_IF(MemoryTelemetry::Create(m_graphics.device, create, bucket.pool) != vk::Result::eSuccess);
	bucket.free_sizes    = {size};
	bucket.free_sets     = PersistentRuntimeBucketSets;
	bucket.runtime_table = true;

	size_t target_index = m_persistent_buckets.size();
	for (size_t i = 0; i < m_persistent_buckets.size(); ++i) {
		if (m_persistent_buckets[i].pool == nullptr) {
			target_index = i;
			break;
		}
	}
	if (target_index == m_persistent_buckets.size()) {
		m_persistent_buckets.push_back(std::move(bucket));
	} else {
		m_persistent_buckets[target_index] = std::move(bucket);
	}
	EXIT_IF(!try_bucket(target_index, set));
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
	m_graphics.runtime_table_layout = nullptr;
	m_graphics.empty_set_layout     = nullptr;
	m_graphics.runtime_table_limit  = 0;
	ShaderRecompiler::IR::SetRuntimeImageTableLimit(0);
	MemoryTelemetry::Destroy(m_graphics.device, m_current_pool.pool);
	MemoryTelemetry::Destroy(m_graphics.device, m_large_pool.pool);
	for (const auto& bucket: m_persistent_buckets) {
		MemoryTelemetry::Destroy(m_graphics.device, bucket.pool);
	}
	for (const auto& [pool, tick]: m_pending_pools) {
		m_master_semaphore.Wait(tick);
		MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	}
	for (const auto& [pool, tick]: m_large_pending_pools) {
		m_master_semaphore.Wait(tick);
		MemoryTelemetry::Destroy(m_graphics.device, pool.pool);
	}
}

vk::DescriptorSet DescriptorHeap::CommitLarge(vk::DescriptorSetLayout               layout,
                                              std::span<const vk::DescriptorPoolSize> needs) {
	vk::DescriptorSet set;
	if (AllocateSingle(m_graphics.device, m_large_pool.pool, m_large_free, m_large_free_sets, layout, needs, set)) {
		return set;
	}

	RetireLargePool();
	const auto find_reusable = [&] {
		return std::ranges::find_if(m_large_pending_pools, [&](const auto& entry) {
			return m_master_semaphore.IsFree(entry.second) && Holds(entry.first.sizes, needs);
		});
	};
	auto reusable = find_reusable();
	if (reusable == m_large_pending_pools.end()) {
		m_master_semaphore.Refresh();
		reusable = find_reusable();
	}
	if (reusable != m_large_pending_pools.end()) {
		auto pool = std::move(reusable->first);
		m_large_pending_pools.erase(reusable);
		EXIT_IF(m_graphics.device.resetDescriptorPool(pool.pool, {}) != vk::Result::eSuccess);
		UseLargePool(std::move(pool));
	} else {
		CreateLargePool(LargePoolSizes(needs));
	}
	if (AllocateSingle(m_graphics.device, m_large_pool.pool, m_large_free, m_large_free_sets, layout, needs, set)) {
		return set;
	}

	const auto sizes = LargePoolSizes(needs);
	RetireLargePool();
	CreateLargePool(sizes);
	if (!AllocateSingle(m_graphics.device, m_large_pool.pool, m_large_free, m_large_free_sets, layout, needs, set)) {
		std::string counts;
		for (const auto& size: sizes) {
			counts += " " + vk::to_string(size.type) + "=" + std::to_string(size.descriptorCount);
		}
		EXIT("large descriptor set does not fit a pool sized for it:%s\n", counts.c_str());
	}
	return set;
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout layout) {
	KYTY_PROFILER_FUNCTION();
	const auto& needs = LayoutSizes(layout);
	if (TotalDescriptors(needs) > MaxBatchedLayoutDescriptors || !Holds(DescriptorPoolSizes, needs)) {
		return CommitLarge(layout, needs);
	}
	auto& batch = m_sets[layout];
	if (batch.size != 0) {
		return batch.sets[--batch.size];
	}
	if (Allocate(layout, batch)) {
		return batch.sets[--batch.size];
	}

	RetireCurrentPool();
	if (!m_master_semaphore.IsFree(m_pending_pools.front().second)) {
		m_master_semaphore.Refresh();
	}
	if (m_master_semaphore.IsFree(m_pending_pools.front().second) && Holds(m_pending_pools.front().first.sizes, needs)) {
		auto pool = std::move(m_pending_pools.front().first);
		m_pending_pools.pop_front();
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
	const auto&       sizes = LayoutSizes(layout);
	vk::DescriptorSet set;
	for (size_t i = 0; i < m_persistent_buckets.size(); ++i) {
		auto& bucket = m_persistent_buckets[i];
		if (!bucket.runtime_table &&
		    AllocateSingle(m_graphics.device, bucket.pool, bucket.free_sizes, bucket.free_sets, layout, sizes, set)) {
			++bucket.live_sets;
			m_persistent_pools.emplace(set, i);
			return set;
		}
	}

	const auto                   pool_sizes = PersistentPoolSizes(sizes);
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = PersistentBucketSets;
	create.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
	create.pPoolSizes    = pool_sizes.data();
	PersistentPool bucket;
	EXIT_IF(MemoryTelemetry::Create(m_graphics.device, create, bucket.pool) != vk::Result::eSuccess);
	bucket.free_sizes = pool_sizes;
	bucket.free_sets  = PersistentBucketSets;

	size_t target_index = m_persistent_buckets.size();
	for (size_t i = 0; i < m_persistent_buckets.size(); ++i) {
		if (m_persistent_buckets[i].pool == nullptr) {
			target_index = i;
			break;
		}
	}
	if (target_index == m_persistent_buckets.size()) {
		m_persistent_buckets.push_back(std::move(bucket));
	} else {
		m_persistent_buckets[target_index] = std::move(bucket);
	}
	auto& created = m_persistent_buckets[target_index];
	EXIT_IF(!AllocateSingle(m_graphics.device, created.pool, created.free_sizes, created.free_sets, layout, sizes, set));
	++created.live_sets;
	m_persistent_pools.emplace(set, target_index);
	return set;
}

void DescriptorHeap::ReleasePersistent(vk::DescriptorSet set) {
	if (set) {
		const auto found = m_persistent_pools.find(set);
		EXIT_IF(found == m_persistent_pools.end());
		auto& bucket = m_persistent_buckets[found->second];
		m_persistent_pools.erase(found);
		EXIT_IF(bucket.live_sets == 0u);
		if (--bucket.live_sets == 0u) {
			MemoryTelemetry::Destroy(m_graphics.device, bucket.pool);
			bucket = {};
		}
	}
}

void DescriptorHeap::TrimCompletedPools() {
	++m_trims;
	if (m_pending_pools.size() <= SparePools && m_large_pending_pools.size() <= SparePools) {
		return;
	}
	m_master_semaphore.Refresh();
	while (m_pending_pools.size() > SparePools && m_master_semaphore.IsFree(m_pending_pools[SparePools].second) &&
	       m_trims - m_pending_pools.front().first.retired_trim > SpareIdleTrims) {
		MemoryTelemetry::Destroy(m_graphics.device, m_pending_pools.front().first.pool);
		m_pending_pools.pop_front();
	}
	while (m_large_pending_pools.size() > SparePools &&
	       m_master_semaphore.IsFree(m_large_pending_pools[SparePools].second) &&
	       m_trims - m_large_pending_pools.front().first.retired_trim > SpareIdleTrims) {
		MemoryTelemetry::Destroy(m_graphics.device, m_large_pending_pools.front().first.pool);
		m_large_pending_pools.pop_front();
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

void DescriptorHeap::RetireLargePool() {
	if (m_large_pool.pool != nullptr) {
		m_large_pool.retired_trim = m_trims;
		m_large_pending_pools.emplace_back(std::move(m_large_pool), m_master_semaphore.CurrentTick());
		m_large_pool = {};
	}
	m_large_free.clear();
	m_large_free_sets = 0;
}

bool DescriptorHeap::Allocate(vk::DescriptorSetLayout layout, Batch& batch) {
	const auto&    needs     = LayoutSizes(layout);
	const uint32_t max_batch =
	    (TotalDescriptors(needs) <= MaxBatchedLayoutDescriptors && Holds(DescriptorPoolSizes, needs))
	        ? DescriptorSetBatch
	        : 1u;
	uint32_t       count     = std::min(max_batch, m_free_sets);
	for (const auto& needed: needs) {
		const auto* free = FindSize(m_free, needed.type);
		count =
		    std::min(count, free == nullptr ? 0 : free->descriptorCount / needed.descriptorCount);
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

	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
	if (result != vk::Result::eSuccess) {
		EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory &&
		        result != vk::Result::eErrorFragmentedPool);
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

void DescriptorHeap::CreateDescriptorPool(std::span<const vk::DescriptorPoolSize> sizes) {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = DescriptorHeapCount;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	Pool pool;
	pool.sizes.assign(sizes.begin(), sizes.end());
	EXIT_IF(MemoryTelemetry::Create(m_graphics.device, create, pool.pool) !=
	        vk::Result::eSuccess);
	UsePool(std::move(pool));
}

void DescriptorHeap::CreateLargePool(std::span<const vk::DescriptorPoolSize> sizes) {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = LargePoolMaxSets;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	Pool pool;
	pool.sizes.assign(sizes.begin(), sizes.end());
	EXIT_IF(MemoryTelemetry::Create(m_graphics.device, create, pool.pool) != vk::Result::eSuccess);
	UseLargePool(std::move(pool));
}

void DescriptorHeap::UsePool(Pool pool) {
	m_current_pool = std::move(pool);
	m_free         = m_current_pool.sizes;
	m_free_sets    = DescriptorHeapCount;
}

void DescriptorHeap::UseLargePool(Pool pool) {
	m_large_pool      = std::move(pool);
	m_large_free      = m_large_pool.sizes;
	m_large_free_sets = LargePoolMaxSets;
}

}
