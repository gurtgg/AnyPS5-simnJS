#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <cstring>
#include <numeric>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

namespace {

constexpr size_t InitialWatchCount = 256;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, MemoryTelemetry::Kind category,
               bool prefer_host)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	buffer_info.usage       = flags;
	const std::array<uint32_t, 2> families {graphics.queue_family, graphics.readback_family};
	if (graphics.readback_family != static_cast<uint32_t>(-1)) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = 2;
		buffer_info.pQueueFamilyIndices   = families.data();
	}

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	VmaAllocator      used_allocator = graphics.allocator;
	const bool        device_usage = usage == MemoryUsage::DeviceLocal || usage == MemoryUsage::Stream;
	const uint32_t    non_device_local_types =
	    device_usage && graphics.spill_allocator != nullptr ? graphics.NonDeviceLocalMemoryTypes() : 0;
	bool                 spill_attempted = false;
	bool                 spill_first     = false;
	vk::MemoryRequirements requirements {};
	uint32_t             local_types     = 0;
	const auto           fitting_local   = [&]() -> uint32_t {
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
        vmaGetHeapBudgets(graphics.allocator, budgets.data());
        const auto& memory   = graphics.physical_device_memory_properties;
        uint32_t    fitting  = 0;
        for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
            const auto bit = uint32_t {1} << type;
            if ((local_types & bit) == 0) {
                continue;
            }
            const auto heap = memory.memoryTypes[type].heapIndex;
            if (budgets[heap].usage <= budgets[heap].budget &&
                requirements.size <= budgets[heap].budget - budgets[heap].usage) {
                fitting |= bit;
            }
        }
        return fitting;
	};
	if (non_device_local_types != 0 && graphics.memory_budget_ext_enabled && graphics.maintenance4_enabled) {
		const vk::DeviceBufferMemoryRequirements query {.pCreateInfo = &buffer_info};
		requirements      = graphics.device.getBufferMemoryRequirements(query).memoryRequirements;
		const auto& memory = graphics.physical_device_memory_properties;
		uint32_t spill_types = requirements.memoryTypeBits & non_device_local_types;
		if (usage == MemoryUsage::Stream) {
			for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
				if (!(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible)) {
					spill_types &= ~(uint32_t {1} << type);
				}
			}
		}
		if (spill_types != 0) {
			uint32_t pure_local_types = 0;
			for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
				const auto bit = uint32_t {1} << type;
				if ((requirements.memoryTypeBits & bit) == 0 ||
				    (usage == MemoryUsage::Stream &&
				     !(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible))) {
					continue;
				}
				const auto heap = memory.memoryTypes[type].heapIndex;
				if (memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
					local_types |= bit;
					if (!(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible)) {
						pure_local_types |= bit;
					}
				}
			}
			if (usage == MemoryUsage::DeviceLocal && pure_local_types != 0) {
				local_types = pure_local_types;
			}
			if (prefer_host) {
				spill_first = true;
			} else if (local_types != 0) {
				const uint32_t fitting_local_types = fitting_local();
				spill_first                        = fitting_local_types == 0;
				if (!spill_first) {
					allocation_info.memoryTypeBits = fitting_local_types | spill_types;
				}
			}
		}
	}
	const auto log_spill = [](uint64_t spilled_size) {
		static std::atomic<uint32_t> reported {0};
		if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
			LOGF("Buffer allocation past the heap limit placed by the spill allocator: size=%" PRIu64 "\n",
			     spilled_size);
		}
	};
	const float buffer_priority =
	    (category == MemoryTelemetry::Kind::Stream || category == MemoryTelemetry::Kind::Tiling) ? 1.0f
	    : device_usage                                                                           ? 0.6f
	                                                                                             : 0.2f;
	allocation_info.priority = graphics.memory_priority_ext_enabled ? buffer_priority : 0.0f;
	const auto try_host_spill = [&](VkBuffer* buffer, VmaAllocation* allocation,
	                                VmaAllocationInfo* info) {
		VmaAllocationCreateInfo spill_info = allocation_info;
		spill_info.flags                   = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
		spill_info.usage                   = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		spill_info.memoryTypeBits          = non_device_local_types;
		spill_info.requiredFlags           = 0;
		spill_info.preferredFlags          = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		spill_info.pool                    = VK_NULL_HANDLE;
		spill_info.priority                = graphics.memory_priority_ext_enabled ? 0.2f : 0.0f;
		auto spill_result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
		    buffer, allocation, info));
		if (spill_result == vk::Result::eErrorOutOfDeviceMemory) {
			spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			spill_result = static_cast<vk::Result>(vmaCreateBuffer(
			    graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
			    buffer, allocation, info));
		}
		return spill_result;
	};
	const uint64_t release_epoch = MemoryTelemetry::allocation_releases.load(std::memory_order_acquire);
	auto result = vk::Result::eErrorOutOfDeviceMemory;
	if (spill_first) {
		spill_attempted = true;
		result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
		if (result == vk::Result::eSuccess) {
			used_allocator = graphics.spill_allocator;
			log_spill(size);
		}
	}
	if (result != vk::Result::eSuccess) {
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
		    &native_buffer, &m_allocation, &allocation_result));
	}
	if (result == vk::Result::eSuccess && non_device_local_types != 0 &&
	    graphics.memory_budget_ext_enabled) {
		const auto& memory = graphics.physical_device_memory_properties;
		const auto  heap   = memory.memoryTypes[allocation_result.memoryType].heapIndex;
		if (memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
			vmaGetHeapBudgets(graphics.allocator, budgets.data());
			if (budgets[heap].usage > budgets[heap].budget) {
				VkBuffer          spill_buffer = VK_NULL_HANDLE;
				VmaAllocation     spill_allocation = nullptr;
				VmaAllocationInfo spill_result {};
				if (try_host_spill(&spill_buffer, &spill_allocation, &spill_result) ==
				    vk::Result::eSuccess) {
					vmaDestroyBuffer(graphics.allocator, native_buffer, m_allocation);
					MemoryTelemetry::allocation_releases.fetch_add(1, std::memory_order_release);
					native_buffer    = spill_buffer;
					m_allocation     = spill_allocation;
					allocation_result = spill_result;
					used_allocator  = graphics.spill_allocator;
					log_spill(size);
				}
			}
		}
	}
	if (result == vk::Result::eErrorOutOfDeviceMemory && !spill_attempted && device_usage &&
	    graphics.spill_allocator != nullptr) {
		if (non_device_local_types != 0) {
			spill_attempted = true;
			result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
			if (result == vk::Result::eSuccess) {
				used_allocator = graphics.spill_allocator;
				log_spill(size);
			}
		}
	}
	if (result == vk::Result::eErrorOutOfDeviceMemory && !spill_attempted) {
		LOGF("Buffer allocation ran out of device memory with budget enforcement: size=%" PRIu64
		     ", memory_usage=%u; retrying without the budget limit\n",
		     size, static_cast<unsigned>(usage));
		graphics.LogMemoryBudget();
		allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	}
	m_allocator = used_allocator;
	if (result != vk::Result::eSuccess && graphics.spill_allocator != nullptr && !spill_attempted) {
		VmaAllocationCreateInfo spill_info = allocation_info;
		spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		spill_info.requiredFlags = 0;
		spill_info.pool          = VK_NULL_HANDLE;
		if (usage == MemoryUsage::DeviceLocal) {
			spill_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		}
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
		                    &native_buffer, &m_allocation, &allocation_result));
		if (result == vk::Result::eSuccess) {
			m_allocator = graphics.spill_allocator;
			log_spill(size);
		}
	}
	if ((result == vk::Result::eErrorOutOfDeviceMemory || result == vk::Result::eErrorOutOfHostMemory) &&
	    (graphics.TrimRecycledImages() ||
	     MemoryTelemetry::allocation_releases.load(std::memory_order_acquire) != release_epoch)) {
		LOGF("Buffer allocation failed with %s: size=%" PRIu64 ", memory_usage=%u; retrying after memory release\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage));
		const bool retry_spill_first =
		    spill_attempted && graphics.spill_allocator != nullptr && local_types != 0 && fitting_local() == 0;
		if (retry_spill_first) {
			result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
			if (result == vk::Result::eSuccess) {
				m_allocator = graphics.spill_allocator;
				log_spill(size);
			} else {
				result = static_cast<vk::Result>(
				    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
				                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
				m_allocator = graphics.allocator;
			}
		} else {
			if (!spill_attempted) {
				allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			}
			result = static_cast<vk::Result>(
			    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
			                    &native_buffer, &m_allocation, &allocation_result));
			m_allocator = graphics.allocator;
			if (result != vk::Result::eSuccess && graphics.spill_allocator != nullptr) {
				VmaAllocationCreateInfo spill_info = allocation_info;
				spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
				spill_info.requiredFlags           = 0;
				spill_info.pool                    = VK_NULL_HANDLE;
				if (usage == MemoryUsage::DeviceLocal) spill_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
				result = static_cast<vk::Result>(
				    vmaCreateBuffer(graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
				                    &native_buffer, &m_allocation, &allocation_result));
				if (result == vk::Result::eSuccess) {
					m_allocator = graphics.spill_allocator;
					log_spill(size);
				}
			}
		}
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
		EXIT("Buffer allocation failed: %s, size=%" PRIu64 ", memory_usage=%u, flags=0x%x\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage),
		     static_cast<unsigned>(static_cast<VkBufferUsageFlags>(flags)));
	}

	using MemoryTelemetry::Kind;
	if (category == Kind::Buffer) {
		switch (usage) {
			case MemoryUsage::Upload: category = Kind::Upload; break;
			case MemoryUsage::Download: category = Kind::Download; break;
			case MemoryUsage::Stream: category = Kind::Stream; break;
			case MemoryUsage::DeviceLocal: break;
		}
	}
	m_charge.Add(category, graphics.IsLocalMemoryType(allocation_result.memoryType), allocation_result.size);
	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(m_allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
#if defined(ANYPS5_KYTY)
	m_device_local = (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
#endif
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, uint64_t cpu_address, uint64_t size,
               MirrorWindow mirror)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal), m_cpu_address(cpu_address),
      m_handle_offset(cpu_address - mirror.base), m_device_address(mirror.address), m_buffer(mirror.buffer), m_size(size),
      m_mirror(mirror.mirror), m_window(true) {
	EXIT_IF(mirror.buffer == nullptr || size == 0 || mirror.address == 0);
#if defined(ANYPS5_KYTY)
	m_device_local = true;
#endif
}

uint64_t Buffer::Offset(uint64_t address) const noexcept {
	return m_mirror != nullptr ? m_mirror->Offset(address) : address - m_cpu_address + m_handle_offset;
}

uint64_t Buffer::GuestAddress(uint64_t offset) const noexcept {
	return m_mirror != nullptr ? m_mirror->Address(offset) : m_cpu_address - m_handle_offset + offset;
}

bool Buffer::IsInBounds(uint64_t address, uint64_t size) const noexcept {
	if (m_mirror != nullptr) return size != 0 && m_mirror->ContiguousSize(address, size) == size;
	return address >= m_cpu_address && size <= Size() && address - m_cpu_address <= Size() - size;
}

Buffer::~Buffer() {
	if (m_buffer == nullptr || m_window) {
		return;
	}
	vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
	m_charge.Release();
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || !HoldsOffsets(offset, size)) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || !source.HoldsOffsets(source_offset, size) || !HoldsOffsets(destination_offset, size)) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size, MemoryTelemetry::Kind category)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size, category),
      m_current_watches(InitialWatchCount), m_previous_watches(InitialWatchCount) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		const auto demand = std::max(InitialWatchCount, *invalidation_mark);
		if (m_current_watches.size() / 4 >= demand) {
			std::vector<Watch>(demand).swap(m_current_watches);
		}
		m_lap++;
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor == m_current_watches.size()) {
		m_current_watches.resize(2 * m_current_watches.size());
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		KYTY_FRAME_STAGE(Stream);
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

}
