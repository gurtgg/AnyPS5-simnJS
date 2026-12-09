#include "graphics/host_gpu/renderer/cache/guestHostView.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "kernel/memory.h"
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#endif

#include <fmt/format.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <thread>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr auto ImportHandle = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
constexpr auto ImportUsage  = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eStorageBuffer |
                             vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto TableUsage   = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;

#ifdef __linux__
constexpr auto DmaBufHandle = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT;

struct ExportedDmaBuf {
	int fd;
	~ExportedDmaBuf() {
		if (fd >= 0) ::close(fd);
	}
};
#endif

uint32_t PickType(const vk::PhysicalDeviceMemoryProperties& memory, uint32_t bits) {
	constexpr auto wanted = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
		if ((bits & (1u << type)) != 0 && (memory.memoryTypes[type].propertyFlags & wanted) == wanted) return type;
	}
	return UINT32_MAX;
}

uint64_t HeapBudgetCap() {
	const char* value = std::getenv("KYTY_HOST_IMPORT_BUDGET_MB");
	if (value == nullptr || value[0] == '\0') return UINT64_MAX;
	const std::string_view text(value);
	uint64_t               mib = 0;
	const auto [end, error]    = std::from_chars(text.data(), text.data() + text.size(), mib, 10);
	if (error != std::errc() || end != text.data() + text.size() || mib == 0 || mib > (UINT64_MAX >> 20u)) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] KYTY_HOST_IMPORT_BUDGET_MB: '{}' is not a positive number of MiB; the driver budget applies\n", value));
		return UINT64_MAX;
	}
	return mib << 20u;
}

bool WindowsViewImports() noexcept {
#ifdef _WIN32
#ifndef ANYPS5_KYTY_DLL
	if (LibKernel::Memory::WindowsSparseDirectShadowEnabled()) return false;
#endif
	return true;
#else
	return false;
#endif
}

}

bool HostImportAuditEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_HOST_IMPORT_AUDIT");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

GuestHostView::GuestHostView(GraphicContext& graphics, CommandScheduler& scheduler, StreamBuffer& staging, uint64_t base,
                             uint64_t size)
    : m_graphics(graphics), m_scheduler(scheduler), m_staging(staging), m_base(base), m_size(size),
      m_alignment(graphics.host_pointer_alignment), m_heap_budget_cap(HeapBudgetCap()) {
	if (size == 0) return;
	m_chunks.resize((size + (uint64_t {1} << ChunkBits) - 1) >> ChunkBits);
	m_root = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, TableUsage,
	                                  m_chunks.size() * sizeof(uint64_t), MemoryTelemetry::Kind::Buffer,
	                                  graphics.IsLowVramDiscreteGpu());
	m_root->Fill(0, m_root->Size(), 0);
	const char* missing = nullptr;
	if (!graphics.external_memory_host_enabled) {
		missing = "the device has no VK_EXT_external_memory_host";
	} else if (m_alignment == 0 || !std::has_single_bit(m_alignment)) {
		missing = "minImportedHostPointerAlignment is not a power of two";
	} else {
		const vk::PhysicalDeviceExternalBufferInfo info {.usage = ImportUsage, .handleType = ImportHandle};
		vk::ExternalBufferProperties               properties {};
		graphics.physical_device.getExternalBufferProperties(&info, &properties);
		const auto features = properties.externalMemoryProperties.externalMemoryFeatures;
		if (!(features & vk::ExternalMemoryFeatureFlagBits::eImportable)) {
			missing = "the device cannot import host memory for a buffer read by device address";
		} else if (features & vk::ExternalMemoryFeatureFlagBits::eDedicatedOnly) {
			missing = "the device only takes such a buffer as a dedicated allocation, which a host pointer cannot be";
		}
	}
	m_host_pointer_import = missing == nullptr;
	m_enabled = m_host_pointer_import;
#ifdef __linux__
	if (graphics.external_memory_dma_buf_enabled) {
		const vk::PhysicalDeviceExternalBufferInfo info {.usage = ImportUsage, .handleType = DmaBufHandle};
		vk::ExternalBufferProperties               properties {};
		graphics.physical_device.getExternalBufferProperties(&info, &properties);
		const auto features = properties.externalMemoryProperties.externalMemoryFeatures;
		const auto page_size = ::sysconf(_SC_PAGESIZE);
		if (page_size > 0 && std::has_single_bit(static_cast<uint64_t>(page_size)) &&
		    (features & vk::ExternalMemoryFeatureFlagBits::eImportable) && !(features & vk::ExternalMemoryFeatureFlagBits::eDedicatedOnly)) {
			m_dma_buf_exporter = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
		}
		if (m_dma_buf_exporter >= 0) {
			m_alignment = std::max(m_host_pointer_import ? m_alignment : PageSize, static_cast<uint64_t>(page_size));
			m_enabled = true;
			::Log::WriteToConsoleAndLog("[kyty-host-view] DMA-BUF imports enabled for populated guest backing\n");
		}
	}
#endif
	if (!m_enabled) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] guest memory is not imported: {}; a dispatch whose reach is not known binds all mapped "
		    "guest memory in the mirror first\n",
		    missing));
	}
}

GuestHostView::~GuestHostView() {
	for (auto& [guest, import]: m_imports) Destroy(import);
	for (auto& import: m_arrivals) Destroy(import);
	for (auto& [tick, import]: m_retired) Destroy(import);
	if (HostImportAuditEnabled() && m_enabled) ReportImportAudit(true);
#ifdef __linux__
	if (m_dma_buf_exporter >= 0) ::close(m_dma_buf_exporter);
#endif
}

GuestHostView::TeardownStats GuestHostView::Teardown() {
	TeardownStats         stats;
	std::vector<Imported> doomed;
	{
		std::lock_guard lock(m_mutex);
		if (m_closed.exchange(true, std::memory_order_acq_rel)) return stats;
		doomed = std::move(m_arrivals);
		m_arrivals.clear();
		m_arrived.store(false, std::memory_order_release);
		m_holes.clear();
		m_has_holes.store(false, std::memory_order_release);
		m_has_refreshable_holes.store(false, std::memory_order_release);
		doomed.reserve(doomed.size() + m_imports.size());
		for (auto& [guest, import]: m_imports) doomed.push_back(import);
		m_imports.clear();
		m_covered.Clear();
		for (auto& [tick, import]: m_retired) doomed.push_back(import);
		m_retired.clear();
		m_retired_bytes = 0;
		m_retiring.store(0, std::memory_order_relaxed);
		m_stats.bytes = 0;
	}
	const auto start = std::chrono::steady_clock::now();
	for (size_t index = 0; index < doomed.size(); index++) {
		if (index != 0 && index % TeardownBatch == 0) std::this_thread::sleep_for(std::chrono::nanoseconds(TeardownPauseNs));
		stats.bytes += doomed[index].bytes;
		const auto one = std::chrono::steady_clock::now();
		Destroy(doomed[index]);
		stats.longest_ns = std::max<uint64_t>(
		    stats.longest_ns, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - one).count());
	}
	stats.imports  = doomed.size();
	stats.ns       = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
	return stats;
}

uint64_t GuestHostView::TableAddress() const noexcept {
	return m_root != nullptr ? m_root->BufferDeviceAddress() : 0;
}

uint64_t GuestHostView::Lookup(uint64_t vaddr) const {
	const auto at = m_imports.upper_bound(vaddr);
	if (at == m_imports.begin()) return 0;
	const auto& import = std::prev(at)->second;
	return vaddr - import.guest < import.bytes ? import.address + (vaddr - import.guest) : 0;
}

GuestHostView::HoleChecks GuestHostView::TakeHoleChecks() {
	std::lock_guard lock(m_mutex);
	const auto      taken = m_hole_checks;
	m_hole_checks         = {};
	return taken;
}

GuestHostView::Stats GuestHostView::Totals() const {
	auto stats    = m_stats;
	stats.imports = m_imports.size();
	std::lock_guard lock(m_mutex);
	stats.refused  = m_refused;
	stats.retiring = m_retired.size();
	stats.holes    = m_holes.size();
	for (const auto& [guest, hole]: m_holes) stats.pending += hole.end - guest;
	return stats;
}

bool GuestHostView::Overlaps(uint64_t vaddr, uint64_t size) const {
	if (!Enabled() || size == 0) return false;
	std::lock_guard lock(m_mutex);
	const auto      within = [&](const Imported& import) { return import.guest < vaddr + size && vaddr < import.guest + import.bytes; };
	auto            at     = m_imports.upper_bound(vaddr);
	if (at != m_imports.begin() && within(std::prev(at)->second)) return true;
	if (at != m_imports.end() && within(at->second)) return true;
	auto hole = m_holes.upper_bound(vaddr);
	if (hole != m_holes.begin() && std::prev(hole)->second.end > vaddr) return true;
	if (hole != m_holes.end() && hole->first < vaddr + size) return true;
	return std::ranges::any_of(m_arrivals, within);
}

void GuestHostView::HolesIn(uint64_t vaddr, uint64_t size, std::vector<std::pair<uint64_t, uint64_t>>& holes) const {
	holes.clear();
	if (size == 0 || UINT64_MAX - vaddr < size || !HasHoles()) return;
	const auto      end  = vaddr + size;
	std::lock_guard lock(m_mutex);
	auto            at   = m_holes.upper_bound(vaddr);
	if (at != m_holes.begin() && std::prev(at)->second.end > vaddr) --at;
	for (; at != m_holes.end() && at->first < end; ++at) {
		if (at->second.deferred) continue;
		holes.emplace_back(std::max(vaddr, at->first), std::min(end, at->second.end));
	}
}

void GuestHostView::KeepHolesLocked(const std::vector<HoleRun>& holes, uint64_t guest_blocks, uint64_t direct_blocks,
                                    uint64_t epoch) {
	const auto stamp = [](Hole& into, const Hole& other) {
		if (into.blocks != other.blocks || into.direct_blocks != other.direct_blocks || into.epoch != other.epoch) {
			into.blocks        = UINT64_MAX;
			into.direct_blocks = UINT64_MAX;
			into.epoch         = UINT64_MAX;
		}
	};
	for (const auto& run: holes) {
		if (run.guest >= run.end) continue;
		auto guest = run.guest;
		Hole hole {.end = run.end, .host = run.host, .blocks = guest_blocks, .direct_blocks = direct_blocks, .epoch = epoch,
		           .deferred = run.deferred};
		auto next  = m_holes.lower_bound(guest);
		if (next != m_holes.end() && next->first == guest) next = m_holes.erase(next);
		if (next != m_holes.begin()) {
			const auto before = std::prev(next);
			const bool same_backing = before->second.host == nullptr
			                              ? hole.host == nullptr
			                              : hole.host != nullptr && before->second.host + (guest - before->first) == hole.host;
			if (before->second.end == guest && same_backing && before->second.deferred == hole.deferred) {
				stamp(hole, before->second);
				hole.host = before->second.host;
				guest     = before->first;
				m_holes.erase(before);
			}
		}
		if (next != m_holes.end()) {
			const bool same_backing = hole.host == nullptr
			                              ? next->second.host == nullptr
			                              : next->second.host != nullptr && hole.host + (hole.end - guest) == next->second.host;
			if (next->first == hole.end && same_backing && next->second.deferred == hole.deferred) {
				stamp(hole, next->second);
				hole.end = next->second.end;
				m_holes.erase(next);
			}
		}
		m_holes.emplace(guest, hole);
	}
	m_has_holes.store(!m_holes.empty(), std::memory_order_release);
	m_has_refreshable_holes.store(
	    std::ranges::any_of(m_holes, [](const auto& entry) { return entry.second.deferred || entry.second.host != nullptr; }),
	    std::memory_order_release);
	if (!holes.empty()) {
		m_holes_version++;
		m_generation.fetch_add(1, std::memory_order_release);
	}
}

void GuestHostView::DropHolesLocked(uint64_t begin, uint64_t end) {
	auto at = m_holes.upper_bound(begin);
	if (at != m_holes.begin() && std::prev(at)->second.end > begin) --at;
	std::vector<std::pair<uint64_t, Hole>> kept;
	const bool                             changed = at != m_holes.end() && at->first < end;
	while (at != m_holes.end() && at->first < end) {
		const auto guest = at->first;
		const auto hole  = at->second;
		if (guest < begin) {
			kept.emplace_back(guest, Hole {.end           = begin,
			                                .host          = hole.host,
			                                .blocks        = hole.blocks,
			                                .direct_blocks = hole.direct_blocks,
			                                .epoch         = hole.epoch,
			                                .deferred      = hole.deferred});
		}
		if (hole.end > end) {
			kept.emplace_back(end, Hole {.end           = hole.end,
			                              .host          = hole.host != nullptr ? hole.host + (end - guest) : nullptr,
			                              .blocks        = hole.blocks,
			                              .direct_blocks = hole.direct_blocks,
			                              .epoch         = hole.epoch,
			                              .deferred      = hole.deferred});
		}
		at = m_holes.erase(at);
	}
	for (const auto& [guest, hole]: kept) m_holes.emplace(guest, hole);
	m_has_holes.store(!m_holes.empty(), std::memory_order_release);
	m_has_refreshable_holes.store(
	    std::ranges::any_of(m_holes, [](const auto& entry) { return entry.second.deferred || entry.second.host != nullptr; }),
	    std::memory_order_release);
	if (changed) {
		m_holes_version++;
		m_generation.fetch_add(1, std::memory_order_release);
	}
}

void GuestHostView::Refuse(uint64_t guest, uint64_t bytes, const char* why) {
	std::lock_guard lock(m_mutex);
	m_refused++;
	if (m_refusal_logged) return;
	m_refusal_logged = true;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-host-view] guest memory 0x{:x} + 0x{:x} is not imported: {}; a dispatch whose reach is not known binds it "
	    "in the mirror first\n",
	    guest, bytes, why));
}

uint64_t GuestHostView::Share(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import) {
	std::lock_guard lock(m_hosted_mutex);
	const auto      next = m_shareable.upper_bound(host);
	if (next != m_shareable.begin()) {
		auto&       hosted     = m_hosted.at(std::prev(next)->second);
		const auto& allocation = hosted.allocation;
		if (host < allocation.host + allocation.bytes) {
			const auto offset = static_cast<uint64_t>(host - allocation.host);
			import.buffer     = allocation.buffer;
			import.memory     = allocation.memory;
			import.address    = allocation.address + offset;
			import.offset     = offset;
			import.guest      = guest;
			import.host       = host;
			import.bytes      = std::min(bytes, allocation.bytes - offset);
			hosted.users++;
			return import.bytes;
		}
	}
	return next == m_shareable.end() ? bytes : std::min(bytes, static_cast<uint64_t>(next->first - host));
}

void GuestHostView::Seal(const Imported& import) {
	if (!import.memory) return;
	std::lock_guard lock(m_hosted_mutex);
	const auto      found = m_hosted.find(static_cast<VkDeviceMemory>(import.memory));
	if (found == m_hosted.end()) return;
	const auto at = m_shareable.find(found->second.allocation.host);
	if (at != m_shareable.end() && at->second == found->first) m_shareable.erase(at);
}

bool GuestHostView::Unshare(Imported& import) {
	if (!import.memory) return true;
	Seal(import);
	std::lock_guard lock(m_hosted_mutex);
	const auto      found = m_hosted.find(static_cast<VkDeviceMemory>(import.memory));
	if (found == m_hosted.end()) return true;
	if (--found->second.users != 0) return false;
	import = found->second.allocation;
	m_hosted.erase(found);
	return true;
}

void GuestHostView::Destroy(Imported& import) {
	if (!Unshare(import)) {
		import = {};
		return;
	}
	if (import.buffer) m_graphics.device.destroyBuffer(import.buffer);
	if (import.memory) {
		m_graphics.device.freeMemory(import.memory);
		import.charge.Release();
		MemoryTelemetry::imported.fetch_sub(import.bytes, std::memory_order_relaxed);
		if (import.audit != nullptr) {
			import.audit->live_allocations.fetch_sub(1, std::memory_order_relaxed);
			import.audit->live_bytes.fetch_sub(import.bytes, std::memory_order_relaxed);
			ReportImportAudit();
		}
	}
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (import.alias != nullptr) (void)ReleaseWindowsSparseDirectBackingAlias_nid_no_patch(import.alias);
#endif
	import = {};
}

bool GuestHostView::ImportPiece(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing, Imported& import, ImportAudit* audit) {
	const auto pointer = reinterpret_cast<uintptr_t>(host);
	auto       first   = pointer;
	auto       last    = pointer + bytes;
	if (m_alignment > PageSize) {
		first = Common::AlignUp(first, m_alignment);
		last  = Common::AlignDown(last, m_alignment);
	}
	if (first >= last || first % m_alignment != 0 || (last - first) % m_alignment != 0 || (first - pointer) % PageSize != 0 ||
	    (last - first) % PageSize != 0 || guest % PageSize != 0) {
		Refuse(guest, bytes, "its host pages do not meet the import alignment");
		return false;
	}
	host += first - pointer;
	guest += first - pointer;
	bytes = last - first;
	if (backing.owner != 0) backing.offset += first - pointer;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (backing.owner != 0 && !AcquireWindowsSparseDirectBackingAlias_nid_no_patch(host, bytes, backing.offset, backing.owner,
	                                                                             m_alignment, &import.alias)) {
		Refuse(guest, bytes, "the sparse direct backing could not be retained");
		return false;
	}
#endif
	void* const memory_host = import.alias != nullptr ? import.alias : host;
	const auto device = m_graphics.device;
	const vk::ImportMemoryHostPointerInfoEXT imported {.handleType = ImportHandle, .pHostPointer = memory_host};
	const void* import_info = &imported;
	uint32_t memory_type_bits = 0;
	auto handle = ImportHandle;
#ifdef __linux__
	ExportedDmaBuf dma_buf {backing.populated ? LibKernel::Memory::ExportBackingDmaBuf(m_dma_buf_exporter, host, bytes) : -1};
	const vk::ImportMemoryFdInfoKHR dma_import {.handleType = DmaBufHandle, .fd = dma_buf.fd};
	if (dma_buf.fd >= 0) {
		vk::MemoryFdPropertiesKHR properties {};
		if (device.getMemoryFdPropertiesKHR(DmaBufHandle, dma_buf.fd, &properties) == vk::Result::eSuccess) {
			handle = DmaBufHandle;
			import_info = &dma_import;
			memory_type_bits = properties.memoryTypeBits;
		}
	}
#endif
	if (handle == ImportHandle) {
		if (!m_host_pointer_import) {
			Refuse(guest, bytes, "its backing could not be exported as DMA-BUF");
			return false;
		}
		vk::MemoryHostPointerPropertiesEXT properties {};
		if (device.getMemoryHostPointerPropertiesEXT(ImportHandle, memory_host, &properties) != vk::Result::eSuccess) {
			Destroy(import);
			Refuse(guest, bytes, "the driver gives no memory type for its host pages");
			return false;
		}
		memory_type_bits = properties.memoryTypeBits;
	}
	const vk::ExternalMemoryBufferCreateInfo external {.handleTypes = handle};
	const vk::BufferCreateInfo               info {.pNext = &external, .size = bytes, .usage = ImportUsage};
	if (device.createBuffer(&info, nullptr, &import.buffer) != vk::Result::eSuccess) {
		Destroy(import);
		Refuse(guest, bytes, "the driver refused the buffer");
		return false;
	}
	vk::MemoryRequirements requirements {};
	device.getBufferMemoryRequirements(import.buffer, &requirements);
	const auto type = PickType(m_graphics.physical_device_memory_properties, requirements.memoryTypeBits & memory_type_bits);
	if (type == UINT32_MAX || requirements.size > bytes) {
		Destroy(import);
		Refuse(guest, bytes,
		       type == UINT32_MAX ? "no memory type the host can see takes both the buffer and its host pages"
		                          : "the buffer does not fit the size of its host pages");
		return false;
	}
	if (!FitsHeap(type, bytes)) {
		Destroy(import);
		Refuse(guest, bytes, "it would pass the budget of its memory heap");
		return false;
	}
	const vk::MemoryAllocateFlagsInfo flags {.pNext = import_info, .flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
	const vk::MemoryAllocateInfo allocate {.pNext = &flags, .allocationSize = bytes, .memoryTypeIndex = type};
	const auto allocated = device.allocateMemory(&allocate, nullptr, &import.memory);
	if (allocated == vk::Result::eSuccess) {
#ifdef __linux__
		if (handle == DmaBufHandle) dma_buf.fd = -1;
#endif
		import.bytes = bytes;
		import.charge.Add(MemoryTelemetry::Kind::Other, m_graphics.IsLocalMemoryType(type), bytes);
		MemoryTelemetry::imported.fetch_add(bytes, std::memory_order_relaxed);
		if (audit != nullptr) {
			import.audit = audit;
			audit->allocations.fetch_add(1, std::memory_order_relaxed);
			audit->allocated_bytes.fetch_add(bytes, std::memory_order_relaxed);
			audit->live_allocations.fetch_add(1, std::memory_order_relaxed);
			audit->live_bytes.fetch_add(bytes, std::memory_order_relaxed);
			ReportImportAudit();
		}
	}
	if (allocated != vk::Result::eSuccess || device.bindBufferMemory(import.buffer, import.memory, 0) != vk::Result::eSuccess) {
		Destroy(import);
		Refuse(guest, bytes, "the driver refused to import its host pages");
		return false;
	}
	const vk::BufferDeviceAddressInfo address {.buffer = import.buffer};
	import.address = device.getBufferAddress(&address);
	import.guest   = guest;
	import.host    = host;
	import.backing = backing;
	return true;
}

bool GuestHostView::FitsHeap(uint32_t type, uint64_t bytes) {
	if (!m_graphics.memory_budget_ext_enabled) return true;
	const auto                                  heap = m_graphics.physical_device_memory_properties.memoryTypes[type].heapIndex;
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budgets {};
	vk::PhysicalDeviceMemoryProperties2         memory {.pNext = &budgets};
	m_graphics.physical_device.getMemoryProperties2(&memory);
	const uint64_t reported = budgets.heapBudget[heap] != 0 ? budgets.heapBudget[heap] : UINT64_MAX;
	const uint64_t budget   = std::min(reported, m_heap_budget_cap);
	if (budget == UINT64_MAX) return true;
	const uint64_t margin = std::max(HeapMargin, budget / HeapMarginShare);
	const uint64_t limit  = budget > margin ? budget - margin : 0;
	const uint64_t usage  = budgets.heapUsage[heap];
	if (usage <= limit && bytes <= limit - usage) return true;
	if (!m_heap_full_logged.exchange(true, std::memory_order_relaxed)) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] memory heap {} uses {} of a {} byte budget; host imports that would take it past {} bytes are "
		    "refused\n",
		    heap, usage, budget, limit));
	}
	return false;
}

void GuestHostView::ImportRun(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
                              Backing backing, ImportAudit* audit) {
	if (audit == nullptr && HostImportAuditEnabled()) {
		audit = &m_unchecked_import_audit;
		audit->runs.fetch_add(1, std::memory_order_relaxed);
		audit->run_bytes.fetch_add(bytes, std::memory_order_relaxed);
		ReportImportAudit();
	}
	const bool shared = backing.owner == 0 && WindowsViewImports();
	while (bytes != 0) {
		auto     piece = std::min(bytes, PieceBytes - (guest & (PieceBytes - 1)));
		Imported import;
		if (shared) piece = Share(host, guest, piece, import);
		if (!import.memory && ImportPiece(host, guest, piece, backing, import, audit) && shared) {
			std::lock_guard lock(m_hosted_mutex);
			m_hosted[static_cast<VkDeviceMemory>(import.memory)] = {.allocation = import, .users = 1};
			m_shareable[import.host] = static_cast<VkDeviceMemory>(import.memory);
		}
		if (import.memory) made.push_back(import);
		host += piece;
		guest += piece;
		bytes -= piece;
		if (backing.owner != 0) backing.offset += piece;
	}
}

#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
bool GuestHostView::ImportWindowsDirect(uint8_t* host, uint64_t guest, uint64_t bytes,
                                       std::vector<Imported>& made, std::vector<HoleRun>& holes) {
	using namespace LibKernel::Memory;
	if (!WindowsSparseDirectShadowEnabled()) return false;
	const uint8_t* view = nullptr;
	uint64_t guest_bytes = 0;
	uint64_t view_bytes = 0;
	if (!GuestViewRange(&view, &guest_bytes, &view_bytes)) return true;
	const auto base = reinterpret_cast<uintptr_t>(view);
	const auto start = reinterpret_cast<uintptr_t>(host);
	const auto first = made.size();
	WindowsSparseDirectShadow shadow {};
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	uint64_t deferred = 0;
	const bool direct = start < base + view_bytes && bytes > (start < base + guest_bytes ? base + guest_bytes - start : 0);
	const bool known = direct && QueryWindowsSparseDirectShadow(host, bytes, JoinBytes, shadow, &runs);
	if (known && WindowsSparseDirectImportsEnabled()) {
		size_t next = 0;
		for (uint64_t offset = 0; offset < bytes;) {
			const auto address = guest + offset;
			const auto size = std::min(bytes - offset, PieceBytes - (address & (PieceBytes - 1)));
			while (next < runs.size() && runs[next].first + runs[next].second <= offset) ++next;
			if (size == PieceBytes && (next == runs.size() || runs[next].first >= offset + size)) {
				holes.push_back({.guest = address, .end = address + size, .deferred = true});
				deferred += size;
			} else {
				ImportRun(host + offset, address, size, made, {shadow.owner, shadow.offset + offset, false});
			}
			offset += size;
		}
	} else if (!direct || shadow.owner != 0) {
		ImportRun(host, guest, bytes, made, {shadow.owner, shadow.offset, false});
	}
	uint64_t imported = 0;
	for (auto index = first; index < made.size(); ++index) imported += made[index].bytes;
	if (known) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-sparse-direct-shadow] guest=0x{:x} owner={} requested_bytes={} actual_import_bytes={} "
		    "allocated_bytes={} candidate_bytes={} candidate_runs={} deferred_bytes={}\n",
		    guest, shadow.owner, bytes, imported, shadow.allocated_bytes, shadow.candidate_bytes, shadow.candidate_runs, deferred));
	} else {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-sparse-direct-shadow] guest=0x{:x} requested_bytes={} actual_import_bytes={} coverage=unknown\n", guest, bytes, imported));
	}
	return true;
}
#endif

void GuestHostView::ImportPopulated(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
                                    std::vector<HoleRun>& holes,
                                    LibKernel::Memory::PopulatedRunsCursor* cursor_cache) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (ImportWindowsDirect(host, guest, bytes, made, holes)) return;
#endif
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportQueries);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportRequestedBytes, bytes);
	const bool available = cursor_cache != nullptr
	                           ? LibKernel::Memory::TryGetPopulatedRuns(host, bytes, JoinBytes, runs, *cursor_cache)
	                           : LibKernel::Memory::TryGetPopulatedRuns(host, bytes, JoinBytes, runs);
	ImportAudit* audit   = nullptr;
	if (HostImportAuditEnabled()) {
		audit = available ? &m_populated_import_audit : &m_fallback_import_audit;
		audit->checks.fetch_add(1, std::memory_order_relaxed);
		audit->checked_bytes.fetch_add(bytes, std::memory_order_relaxed);
		uint64_t run_bytes = bytes;
		if (available) {
			run_bytes = 0;
			for (const auto& run: runs) run_bytes += run.second;
		}
		audit->runs.fetch_add(available ? runs.size() : 1, std::memory_order_relaxed);
		audit->run_bytes.fetch_add(run_bytes, std::memory_order_relaxed);
		ReportImportAudit();
	}
	if (!available) {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportFallbacks);
		Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportFallbackBytes, bytes);
		ImportRun(host, guest, bytes, made, {}, audit);
		return;
	}
	uint64_t done = 0;
	for (const auto& [offset, run]: runs) {
		if (done < offset) holes.push_back({.guest = guest + done, .end = guest + offset, .host = host + done});
		ImportRun(host + offset, guest + offset, run, made, {0, 0, true}, audit);
		done = offset + run;
	}
	if (done < bytes) holes.push_back({.guest = guest + done, .end = guest + bytes, .host = host + done});
}

void GuestHostView::ReportImportAudit(bool final) {
	using namespace std::chrono;
	if (!final) {
		const auto now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
		auto       next = m_next_import_audit_ms.load(std::memory_order_relaxed);
		if (now < next || !m_next_import_audit_ms.compare_exchange_strong(next, now + 250, std::memory_order_relaxed)) return;
	}
	const auto unix_ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
	const auto fields = [](std::string_view path, const ImportAudit& audit) {
		return fmt::format(" {}_checks={} {}_checked_bytes={} {}_runs={} {}_run_bytes={} {}_allocations={} {}_allocated_bytes={}"
		                   " {}_live_allocations={} {}_live_bytes={}",
		                   path, audit.checks.load(std::memory_order_relaxed),
		                   path, audit.checked_bytes.load(std::memory_order_relaxed),
		                   path, audit.runs.load(std::memory_order_relaxed),
		                   path, audit.run_bytes.load(std::memory_order_relaxed),
		                   path, audit.allocations.load(std::memory_order_relaxed),
		                   path, audit.allocated_bytes.load(std::memory_order_relaxed),
		                   path, audit.live_allocations.load(std::memory_order_relaxed),
		                   path, audit.live_bytes.load(std::memory_order_relaxed));
	};
	::Log::WriteToConsoleAndLog(fmt::format("[kyty-host-import] unix_ms={} final={}{}{}{}\n", unix_ms, final,
	                                      fields("fallback", m_fallback_import_audit),
	                                      fields("populated", m_populated_import_audit),
	                                      fields("unchecked", m_unchecked_import_audit)));
}

void GuestHostView::Import(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || vaddr >= m_base + m_size || UINT64_MAX - vaddr < size || vaddr + size <= m_base) return;
	const auto begin = Common::AlignUp(std::max(vaddr, m_base), PageSize);
	const auto end   = Common::AlignDown(std::min(vaddr + size, m_base + m_size), PageSize);
	if (begin >= end) return;
	std::vector<Imported>                            made;
	std::vector<HoleRun>                             holes;
	std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	if (LibKernel::Memory::TryGetBackingPieces(begin, end - begin, pieces)) {
		auto guest = begin;
		for (const auto& [host, bytes]: pieces) {
			ImportPopulated(const_cast<uint8_t*>(host), guest, bytes, made, holes);
			guest += bytes;
		}
	} else {
		uint8_t* run       = nullptr;
		uint64_t run_guest = 0;
		uint64_t run_bytes = 0;
		for (auto page = begin; page < end; page += PageSize) {
			auto* host = const_cast<uint8_t*>(static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(page, PageSize)));
			if (host != nullptr && run != nullptr && host == run + run_bytes) {
				run_bytes += PageSize;
				continue;
			}
			if (run != nullptr) ImportPopulated(run, run_guest, run_bytes, made, holes);
			run       = host;
			run_guest = page;
			run_bytes = PageSize;
		}
		if (run != nullptr) ImportPopulated(run, run_guest, run_bytes, made, holes);
#ifdef _WIN32
		std::vector<std::pair<uint64_t, uint64_t>> zero_runs;
		if (LibKernel::Memory::TryGetZeroRuns(begin, end - begin, zero_runs)) {
			for (const auto& [zstart, zbytes]: zero_runs) {
				holes.push_back({.guest = zstart, .end = zstart + zbytes, .host = nullptr});
			}
		}
#endif
	}
	if (made.empty() && holes.empty()) return;
	std::lock_guard lock(m_mutex);
	KeepHolesLocked(holes, UINT64_MAX, UINT64_MAX, UINT64_MAX);
	if (made.empty()) return;
	m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
	m_arrived.store(true, std::memory_order_release);
}

void GuestHostView::Refresh(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || UINT64_MAX - vaddr < size || !HasRefreshableHoles()) return;
	uint64_t       guest_blocks  = 0;
	uint64_t       direct_blocks = 0;
	const uint8_t* view          = nullptr;
	uint64_t       guest_bytes   = 0;
	uint64_t       view_bytes    = 0;
	const bool     counted       = LibKernel::Memory::TryGetBackingFileBlocks(guest_blocks, direct_blocks) &&
	                     LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes);
	if (!counted) {
		guest_blocks  = UINT64_MAX;
		direct_blocks = UINT64_MAX;
	}
	const auto epoch = LibKernel::Memory::BackingEpoch();
	const auto end   = vaddr + size;
	const auto fresh = [&](uint64_t guest, const Hole& hole) {
		if (!counted || hole.epoch != epoch || hole.host == nullptr || hole.host < view) return false;
		const auto offset = static_cast<uint64_t>(hole.host - view);
		const auto bytes  = hole.end - guest;
		if (offset > view_bytes || bytes > view_bytes - offset) return false;
		const bool in_guest  = offset < guest_bytes;
		const bool in_direct = offset + bytes > guest_bytes;
		return (!in_guest || hole.blocks == guest_blocks) && (!in_direct || hole.direct_blocks == direct_blocks);
	};
	std::vector<std::pair<uint64_t, Hole>> stale;
	uint64_t                               holes_version_before = 0;
	{
		std::lock_guard lock(m_mutex);
		m_hole_checks.refreshes++;
		if (counted && m_quiet.version == m_holes_version && m_quiet.epoch == epoch && m_quiet.guest == guest_blocks &&
		    m_quiet.direct == direct_blocks && m_quiet.begin <= vaddr && end <= m_quiet.end) {
			m_hole_checks.quiet++;
			return;
		}
		auto at = m_holes.upper_bound(vaddr);
		if (at != m_holes.begin() && std::prev(at)->second.end > vaddr) --at;
		std::vector<std::pair<uint64_t, uint64_t>> deferred;
		for (; at != m_holes.end() && at->first < end; ++at) {
			if (at->second.deferred) {
				deferred.emplace_back(at->first, at->second.end);
				continue;
			}
			if (at->second.host == nullptr) continue;
			if (fresh(at->first, at->second)) {
				m_hole_checks.kept++;
				if (at->second.blocks + at->second.direct_blocks != guest_blocks + direct_blocks) {
					m_hole_checks.kept_by_file++;
				}
				continue;
			}
			stale.emplace_back(*at);
		}
		for (const auto& [from, to]: deferred) DropHolesLocked(from, to);
		holes_version_before = m_holes_version;
		m_hole_checks.checked += stale.size();
		if (counted && stale.empty()) {
			m_quiet = {.begin   = vaddr,
			           .end     = end,
			           .guest   = guest_blocks,
			           .direct  = direct_blocks,
			           .epoch   = epoch,
			           .version = m_holes_version};
		}
	}
	if (stale.empty()) return;
	if (counted) {
		std::ranges::sort(stale, {}, [](const auto& entry) { return entry.second.host; });
	}
	LibKernel::Memory::PopulatedRunsCursor cursor_cache;
	std::vector<Imported>                  made;
	std::vector<HoleRun>                   holes;
	std::vector<std::pair<uint64_t, Hole>> written;
	std::vector<std::pair<uint64_t, Hole>> unchanged;
	for (const auto& entry: stale) {
		const auto& [guest, hole] = entry;
		const auto made_before    = made.size();
		const auto holes_before   = holes.size();
		ImportPopulated(hole.host, guest, hole.end - guest, made, holes, counted ? &cursor_cache : nullptr);
		if (made.size() == made_before && holes.size() == holes_before + 1 && holes.back().guest == guest && holes.back().end == hole.end) {
			holes.pop_back();
			unchanged.push_back(entry);
		} else {
			written.push_back(entry);
		}
	}
	{
		std::lock_guard lock(m_mutex);
		for (const auto& [guest, hole]: unchanged) {
			const auto found = m_holes.find(guest);
			if (found != m_holes.end() && found->second.end == hole.end && found->second.host == hole.host) {
				found->second.blocks        = guest_blocks;
				found->second.direct_blocks = direct_blocks;
				found->second.epoch         = epoch;
			}
		}
		for (const auto& [guest, hole]: written) DropHolesLocked(guest, hole.end);
		KeepHolesLocked(holes, guest_blocks, direct_blocks, epoch);
		if (counted && written.empty() && made.empty() && m_holes_version == holes_version_before) {
			m_quiet = {.begin   = vaddr,
			           .end     = end,
			           .guest   = guest_blocks,
			           .direct  = direct_blocks,
			           .epoch   = epoch,
			           .version = m_holes_version};
		}
		if (!made.empty()) {
			m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
			m_arrived.store(true, std::memory_order_release);
		}
	}
	Publish();
}

void GuestHostView::Claim(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || UINT64_MAX - vaddr < size || !HasHoles()) return;
	const auto                             first = Common::AlignDown(vaddr, JoinBytes);
	const auto                             last  = Common::AlignUp(vaddr + size, JoinBytes);
	std::vector<std::pair<uint64_t, Hole>> claimed;
	{
		std::lock_guard lock(m_mutex);
		auto            at = m_holes.upper_bound(first);
		if (at != m_holes.begin() && std::prev(at)->second.end > first) --at;
		for (; at != m_holes.end() && at->first < last; ++at) claimed.emplace_back(*at);
	}
	if (claimed.empty()) return;
	std::vector<Imported> made;
	std::vector<HoleRun>  holes;
	for (const auto& [guest, hole]: claimed) {
		const auto begin = std::max(guest, hole.deferred ? Common::AlignDown(vaddr, PieceBytes) : first);
		const auto end   = std::min(hole.end, hole.deferred ? Common::AlignUp(vaddr + size, PieceBytes) : last);
		if (guest < begin) holes.push_back({.guest = guest, .end = begin, .host = hole.host, .deferred = hole.deferred});
		if (hole.host != nullptr) {
			auto* host = hole.host + (begin - guest);
#ifdef __linux__
			if (m_dma_buf_exporter >= 0) {
				ImportPopulated(host, begin, end - begin, made, holes);
			} else
#endif
			{
				ImportRun(host, begin, end - begin, made);
			}
		}
		if (end < hole.end) {
			holes.push_back({.guest = end,
			                 .end = hole.end,
			                 .host = hole.host != nullptr ? hole.host + (end - guest) : nullptr,
			                 .deferred = hole.deferred});
		}
	}
	{
		std::lock_guard lock(m_mutex);
		for (const auto& [guest, hole]: claimed) DropHolesLocked(guest, hole.end);
		KeepHolesLocked(holes, UINT64_MAX, UINT64_MAX, UINT64_MAX);
		if (!made.empty()) {
			m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
			m_arrived.store(true, std::memory_order_release);
		}
	}
	Publish();
}

Buffer& GuestHostView::Chunk(uint64_t index) {
	auto& chunk = m_chunks[index];
	if (!chunk) {
		chunk = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, TableUsage,
		                                 EntriesPerChunk * sizeof(uint64_t), MemoryTelemetry::Kind::Buffer,
		                                 m_graphics.IsLowVramDiscreteGpu());
		chunk->Fill(0, chunk->Size(), 0);
		const uint64_t address = chunk->BufferDeviceAddress();
		const auto     source  = m_staging.Copy(&address, sizeof(address), sizeof(address));
		m_root->CopyFrom(m_scheduler.Current(), m_staging, source, index * sizeof(uint64_t), sizeof(address));
	}
	return *chunk;
}

void GuestHostView::WriteEntries(const Imported& import, bool present) {
	const auto end = import.guest + import.bytes;
	for (auto at = import.guest; at < end;) {
		const auto offset = at - m_base;
		const auto first  = (offset >> PageBits) & (EntriesPerChunk - 1);
		const auto count  = std::min<uint64_t>(EntriesPerChunk - first, (end - at) >> PageBits);
		auto&      chunk  = Chunk(offset >> ChunkBits);
		if (present) {
			m_words.resize(count);
			for (uint64_t index = 0; index < count; index++) {
				m_words[index] = import.address + (at - import.guest) + (index << PageBits);
			}
			const auto source = m_staging.Copy(m_words.data(), count * sizeof(uint64_t), sizeof(uint64_t));
			chunk.CopyFrom(m_scheduler.Current(), m_staging, source, first * sizeof(uint64_t), count * sizeof(uint64_t));
		} else {
			chunk.Fill(first * sizeof(uint64_t), count * sizeof(uint64_t), 0);
		}
		at += count << PageBits;
	}
}

void GuestHostView::Publish() {
	Reap();
	if (!m_arrived.load(std::memory_order_acquire) || m_closed.load(std::memory_order_acquire)) return;
	std::vector<Imported> taken;
	std::vector<Imported> late;
	{
		std::lock_guard lock(m_mutex);
		for (auto& import: m_arrivals) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
			if (import.backing.owner != 0 &&
			    (LibKernel::Memory::FindBackingPointer(import.guest, import.bytes) != import.host ||
			     !ValidateWindowsSparseDirectBacking_nid_no_patch(import.host, import.bytes, import.backing.offset, import.backing.owner))) {
				late.push_back(import);
				continue;
			}
#endif
			bool held = false;
			ForEachSource(import.guest, import.bytes, [&](uint64_t, uint64_t, vk::Buffer, uint64_t) { held = true; });
			if (held) {
				late.push_back(import);
			} else {
				if (m_imports.emplace(import.guest, import).second) m_covered.Add(import.guest, import.bytes);
				taken.push_back(import);
			}
		}
		m_arrivals.clear();
		m_arrived.store(false, std::memory_order_release);
	}
	for (auto& import: late) {
		Refuse(import.guest, import.bytes, "an import of an earlier mapping still holds its range");
		Destroy(import);
	}
	for (const auto& import: taken) {
		WriteEntries(import, true);
		m_stats.bytes += import.bytes;
	}
	if (!taken.empty()) m_generation.fetch_add(1, std::memory_order_release);
}

void GuestHostView::Retire(Imported& import, uint64_t tick) {
	Seal(import);
	if (!m_reached) {
		Destroy(import);
		return;
	}
	{
		std::lock_guard lock(m_mutex);
		m_retired.emplace_back(tick, import);
		m_retired_bytes += import.bytes;
	}
	m_retiring.fetch_add(1, std::memory_order_release);
	m_stats.retired++;
	import = {};
}

void GuestHostView::Reap() {
	if (m_retiring.load(std::memory_order_acquire) == 0) return;
	std::vector<Imported> done;
	{
		std::lock_guard lock(m_mutex);
		while (!m_retired.empty() && m_scheduler.IsFree(m_retired.front().first)) {
			m_retired_bytes -= m_retired.front().second.bytes;
			done.push_back(m_retired.front().second);
			m_retired.pop_front();
		}
	}
	if (done.empty()) return;
	m_retiring.fetch_sub(done.size(), std::memory_order_release);
	for (auto& import: done) Destroy(import);
}

bool GuestHostView::WaitTick(uint64_t tick) {
	if (tick == 0 || m_scheduler.IsFree(tick)) return true;
	if (tick < m_scheduler.CurrentTick() || m_scheduler.Active()) {
		m_scheduler.Wait(tick);
		return true;
	}
	if (const auto submitted = m_scheduler.CurrentTick() - 1; submitted != 0 && !m_scheduler.IsFree(submitted)) {
		m_scheduler.Wait(submitted);
	}
	return m_scheduler.IsFree(tick);
}

void GuestHostView::TrimRetired() {
	for (;;) {
		uint64_t oldest = 0;
		{
			std::lock_guard lock(m_mutex);
			if (m_retired_bytes <= RetiredBytesLimit || m_retired.empty()) return;
			oldest = m_retired.front().first;
		}
		const bool freed = WaitTick(oldest);
		Reap();
		if (!freed) return;
	}
}

void GuestHostView::Forget(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || vaddr >= m_base + m_size || UINT64_MAX - vaddr < size || vaddr + size <= m_base) return;
	Publish();
	const auto            begin = Common::AlignDown(std::max(vaddr, m_base), PageSize);
	const auto            end   = Common::AlignUp(std::min(vaddr + size, m_base + m_size), PageSize);
	std::vector<Imported> doomed;
	{
		std::lock_guard lock(m_mutex);
		DropHolesLocked(begin, end);
	}
	{
		auto at = m_imports.upper_bound(begin);
		if (at != m_imports.begin() && std::prev(at)->second.guest + std::prev(at)->second.bytes > begin) --at;
		std::lock_guard lock(m_mutex);
		while (at != m_imports.end() && at->first < end) {
			doomed.push_back(at->second);
			m_covered.Subtract(at->second.guest, at->second.bytes);
			at = m_imports.erase(at);
		}
	}
	if (doomed.empty()) return;
	for (const auto& import: doomed) {
		WriteEntries(import, false);
		m_stats.bytes -= import.bytes;
	}
	m_generation.fetch_add(1, std::memory_order_release);
	if (m_reached && m_store_tick != 0 && !m_scheduler.IsFree(m_store_tick)) {
		(void)WaitTick(m_store_tick);
		m_stats.waits++;
	}
	const auto            tick = m_scheduler.CurrentTick();
	std::vector<Imported> kept;
	for (auto& import: doomed) {
		auto* const host  = import.host;
		const auto  guest = import.guest;
		const auto  bytes = import.bytes;
		auto backing = import.backing;
		Retire(import, tick);
		if (guest < begin) ImportRun(host, guest, begin - guest, kept, backing);
		if (guest + bytes > end) {
			if (backing.owner != 0) backing.offset += end - guest;
			ImportRun(host + (end - guest), end, guest + bytes - end, kept, backing);
		}
	}
	{
		std::lock_guard lock(m_mutex);
		for (const auto& import: kept) {
			if (m_imports.emplace(import.guest, import).second) m_covered.Add(import.guest, import.bytes);
		}
	}
	for (const auto& import: kept) {
		WriteEntries(import, true);
		m_stats.bytes += import.bytes;
	}
	TrimRetired();
}

}
