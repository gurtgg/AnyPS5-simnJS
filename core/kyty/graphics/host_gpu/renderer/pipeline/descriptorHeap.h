#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <deque>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

class DescriptorHeap {
public:
	DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore);
	~DescriptorHeap();
	KYTY_CLASS_NO_COPY(DescriptorHeap);

	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout);
	[[nodiscard]] vk::DescriptorSet CommitPersistent(vk::DescriptorSetLayout layout);
	[[nodiscard]] vk::DescriptorSet CommitRuntimeTable(uint32_t descriptors);
	[[nodiscard]] vk::DescriptorSet CommitPersistentRuntimeTable(uint32_t descriptors);
	[[nodiscard]] uint64_t          RuntimeTablePoolGeneration() const { return m_table_generation; }
	[[nodiscard]] uint64_t          LayoutDescriptors(vk::DescriptorSetLayout layout);
	void ReleasePersistent(vk::DescriptorSet set);
	void TrimCompletedPools();

	static void RegisterLayout(vk::DescriptorSetLayout                         layout,
	                           std::span<const vk::DescriptorSetLayoutBinding> bindings);
	[[nodiscard]] static uint64_t LayoutSignature(vk::DescriptorSetLayout layout);

	static constexpr uint32_t MaxSampledImages      = 262144;
	static constexpr uint32_t MaxRuntimeTableImages = 262144;
	static constexpr size_t   SparePools            = 4;
	static constexpr uint64_t SpareIdleTrims        = 120;

private:
	friend struct VramBudgetTestAccess;
	friend struct RuntimeTablePoolsTestAccess;

	static constexpr uint32_t DescriptorSetBatch = 32;

	struct Batch {
		std::array<vk::DescriptorSet, DescriptorSetBatch> sets {};
		uint32_t                                          size = 0;
	};

	struct Pool {
		vk::DescriptorPool                  pool = nullptr;
		std::vector<vk::DescriptorPoolSize> sizes;
		uint64_t                            retired_trim = 0;
	};

	struct PersistentPool {
		vk::DescriptorPool                  pool = nullptr;
		std::vector<vk::DescriptorPoolSize> free_sizes;
		uint32_t                            free_sets     = 0;
		uint32_t                            live_sets     = 0;
		bool                                runtime_table = false;
	};

	[[nodiscard]] bool Allocate(vk::DescriptorSetLayout layout, Batch& batch);
	[[nodiscard]] vk::DescriptorSet CommitLarge(vk::DescriptorSetLayout               layout,
	                                            std::span<const vk::DescriptorPoolSize> needs);
	[[nodiscard]] const std::vector<vk::DescriptorPoolSize>&
	     LayoutSizes(vk::DescriptorSetLayout layout);
	void CreateDescriptorPool(std::span<const vk::DescriptorPoolSize> sizes);
	void CreateLargePool(std::span<const vk::DescriptorPoolSize> sizes);
	void UsePool(Pool pool);
	void UseLargePool(Pool pool);
	void RetireCurrentPool();
	void RetireLargePool();
	void CreateRuntimeTableLayout();
	void NextRuntimeTablePool(uint32_t descriptors);

	struct TablePool {
		vk::DescriptorPool pool        = nullptr;
		uint32_t           descriptors = 0;
	};

	GraphicContext&  m_graphics;
	MasterSemaphore& m_master_semaphore;
	Pool             m_current_pool;
	std::vector<vk::DescriptorPoolSize>                m_free;
	uint32_t                                           m_free_sets = 0;
	std::deque<std::pair<Pool, uint64_t>>              m_pending_pools;
	Pool                                               m_large_pool;
	std::vector<vk::DescriptorPoolSize>                m_large_free;
	uint32_t                                           m_large_free_sets = 0;
	std::deque<std::pair<Pool, uint64_t>>              m_large_pending_pools;
	uint64_t                                           m_trims = 0;
	std::deque<PersistentPool>                         m_persistent_buckets;
	std::unordered_map<vk::DescriptorSet, size_t>      m_persistent_pools;
	std::unordered_map<vk::DescriptorSetLayout, Batch> m_sets;
	std::unordered_map<vk::DescriptorSetLayout, std::vector<vk::DescriptorPoolSize>> m_layout_sizes;
	TablePool                                          m_table_pool;
	uint32_t                                           m_table_free      = 0;
	uint32_t                                           m_table_free_sets = 0;
	uint64_t                                           m_table_generation = 0;
	std::deque<std::pair<TablePool, uint64_t>>         m_table_pending;
	std::vector<TablePool>                             m_table_spare;
};

}

#endif
