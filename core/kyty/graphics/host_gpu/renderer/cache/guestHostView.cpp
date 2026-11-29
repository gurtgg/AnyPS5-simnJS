#include "graphics/host_gpu/renderer/cache/guestHostView.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "kernel/memory.h"

#include <fmt/format.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <thread>

namespace Libs::Graphics {

namespace {

constexpr auto ImportHandle = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
constexpr auto ImportUsage  = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eStorageBuffer |
                             vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto TableUsage   = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;

uint32_t PickType(const vk::PhysicalDeviceMemoryProperties& memory, uint32_t bits) {
	constexpr auto wanted = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
		if ((bits & (1u << type)) != 0 && (memory.memoryTypes[type].propertyFlags & wanted) == wanted) return type;
	}
	return UINT32_MAX;
}

}

GuestHostView::GuestHostView(GraphicContext& graphics, CommandScheduler& scheduler, StreamBuffer& staging, uint64_t base,
                             uint64_t size)
    : m_graphics(graphics), m_scheduler(scheduler), m_staging(staging), m_base(base), m_size(size),
      m_alignment(graphics.host_pointer_alignment) {
	if (size == 0) return;
	m_chunks.resize((size + (uint64_t {1} << ChunkBits) - 1) >> ChunkBits);
	m_root = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, TableUsage,
	                                  m_chunks.size() * sizeof(uint64_t));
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
	if (missing != nullptr) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] guest memory is not imported: {}; a dispatch whose reach is not known binds all mapped "
		    "guest memory in the mirror first\n",
		    missing));
		return;
	}
	m_enabled = true;
}

GuestHostView::~GuestHostView() {
	for (auto& [guest, import]: m_imports) Destroy(import);
	for (auto& import: m_arrivals) Destroy(import);
	for (auto& [tick, import]: m_retired) Destroy(import);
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
		doomed.reserve(doomed.size() + m_imports.size());
		for (auto& [guest, import]: m_imports) doomed.push_back(import);
		m_imports.clear();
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
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const auto      end  = vaddr + size;
	std::lock_guard lock(m_mutex);
	auto            at   = m_holes.upper_bound(vaddr);
	if (at != m_holes.begin() && std::prev(at)->second.end > vaddr) --at;
	for (; at != m_holes.end() && at->first < end; ++at) {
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
	if (!holes.empty()) m_holes_version++;
	for (const auto& run: holes) {
		if (run.guest >= run.end) continue;
		auto guest = run.guest;
		Hole hole {.end = run.end, .host = run.host, .blocks = guest_blocks, .direct_blocks = direct_blocks, .epoch = epoch};
		auto next  = m_holes.lower_bound(guest);
		if (next != m_holes.end() && next->first == guest) next = m_holes.erase(next);
		if (next != m_holes.begin()) {
			const auto before = std::prev(next);
			const bool same_backing = before->second.host == nullptr
			                              ? hole.host == nullptr
			                              : hole.host != nullptr && before->second.host + (guest - before->first) == hole.host;
			if (before->second.end == guest && same_backing) {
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
			if (next->first == hole.end && same_backing) {
				stamp(hole, next->second);
				hole.end = next->second.end;
				m_holes.erase(next);
			}
		}
		m_holes.emplace(guest, hole);
	}
}

void GuestHostView::DropHolesLocked(uint64_t begin, uint64_t end) {
	auto at = m_holes.upper_bound(begin);
	if (at != m_holes.begin() && std::prev(at)->second.end > begin) --at;
	std::vector<std::pair<uint64_t, Hole>> kept;
	if (at != m_holes.end() && at->first < end) m_holes_version++;
	while (at != m_holes.end() && at->first < end) {
		const auto guest = at->first;
		const auto hole  = at->second;
		if (guest < begin) {
			kept.emplace_back(guest, Hole {.end           = begin,
			                                .host          = hole.host,
			                                .blocks        = hole.blocks,
			                                .direct_blocks = hole.direct_blocks,
			                                .epoch         = hole.epoch});
		}
		if (hole.end > end) {
			kept.emplace_back(end, Hole {.end           = hole.end,
			                              .host          = hole.host != nullptr ? hole.host + (end - guest) : nullptr,
			                              .blocks        = hole.blocks,
			                              .direct_blocks = hole.direct_blocks,
			                              .epoch         = hole.epoch});
		}
		at = m_holes.erase(at);
	}
	for (const auto& [guest, hole]: kept) m_holes.emplace(guest, hole);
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

void GuestHostView::Destroy(Imported& import) {
	if (import.slab != nullptr) ReleaseSlab(import.slab);
	import = {};
}

void GuestHostView::DestroySlab(HostSlab& slab) {
	if (slab.buffer) m_graphics.device.destroyBuffer(slab.buffer);
	if (slab.memory) {
		m_graphics.device.freeMemory(slab.memory);
		slab.charge.Release();
		MemoryTelemetry::imported.fetch_sub(slab.bytes, std::memory_order_relaxed);
	}
	slab.buffer  = nullptr;
	slab.memory  = nullptr;
	slab.address = 0;
	slab.bytes   = 0;
}

bool GuestHostView::CreateSlab(uint8_t* host, uint64_t bytes, uint64_t guest, HostSlab& slab) {
	const auto                         device = m_graphics.device;
	vk::MemoryHostPointerPropertiesEXT properties {};
	if (device.getMemoryHostPointerPropertiesEXT(ImportHandle, host, &properties) != vk::Result::eSuccess) {
		Refuse(guest, bytes, "the driver gives no memory type for its host pages");
		return false;
	}
	const vk::ExternalMemoryBufferCreateInfo external {.handleTypes = ImportHandle};
	const vk::BufferCreateInfo               info {.pNext = &external, .size = bytes, .usage = ImportUsage};
	if (device.createBuffer(&info, nullptr, &slab.buffer) != vk::Result::eSuccess) {
		slab.buffer = nullptr;
		Refuse(guest, bytes, "the driver refused the buffer");
		return false;
	}
	vk::MemoryRequirements requirements {};
	device.getBufferMemoryRequirements(slab.buffer, &requirements);
	const auto type = PickType(m_graphics.physical_device_memory_properties, requirements.memoryTypeBits & properties.memoryTypeBits);
	if (type == UINT32_MAX || requirements.size > bytes) {
		DestroySlab(slab);
		Refuse(guest, bytes,
		       type == UINT32_MAX ? "no memory type the host can see takes both the buffer and its host pages"
		                          : "the buffer does not fit the size of its host pages");
		return false;
	}
	const vk::ImportMemoryHostPointerInfoEXT imported {.handleType = ImportHandle, .pHostPointer = host};
	const vk::MemoryAllocateFlagsInfo        flags {.pNext = &imported, .flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
	const vk::MemoryAllocateInfo allocate {.pNext = &flags, .allocationSize = bytes, .memoryTypeIndex = type};
	const auto allocated = device.allocateMemory(&allocate, nullptr, &slab.memory);
	if (allocated == vk::Result::eSuccess) {
		slab.bytes = bytes;
		slab.charge.Add(MemoryTelemetry::Kind::Other, m_graphics.IsLocalMemoryType(type), bytes);
		MemoryTelemetry::imported.fetch_add(bytes, std::memory_order_relaxed);
	}
	if (allocated != vk::Result::eSuccess || device.bindBufferMemory(slab.buffer, slab.memory, 0) != vk::Result::eSuccess) {
		DestroySlab(slab);
		Refuse(guest, bytes, "the driver refused to import its host pages");
		return false;
	}
	const vk::BufferDeviceAddressInfo address {.buffer = slab.buffer};
	slab.address = device.getBufferAddress(&address);
	slab.host    = host;
	return true;
}

bool GuestHostView::AcquireSlab(uint8_t* host, uint64_t bytes, uint64_t guest, HostSlab*& out_slab, uint64_t& out_offset) {
	out_slab   = nullptr;
	out_offset = 0;
#ifdef _WIN32
	constexpr uint64_t SlabBytes = uint64_t {1} << 20u;
	uint64_t           backing_base  = 0;
	uint64_t           backing_bytes = 0;
	uint64_t           backing_token = 0;
	MEMORY_BASIC_INFORMATION mbi {};
	if (LibKernel::Memory::QueryHostBacking(host, &backing_base, &backing_bytes, &backing_token) &&
	    backing_token != 0 && VirtualQuery(host, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.State == MEM_COMMIT) {
		const auto host_addr    = reinterpret_cast<uintptr_t>(host);
		const auto commit_base  = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
		const auto commit_end   = commit_base + mbi.RegionSize;
		const auto span_base    = std::max<uint64_t>(backing_base, commit_base);
		const auto span_end     = std::min<uint64_t>(backing_base + backing_bytes, commit_end);
		const auto align        = std::max(m_alignment, PageSize);
		const auto aligned_base = Common::AlignUp(span_base, align);
		const auto aligned_end  = Common::AlignDown(span_end, align);
		if (aligned_base < aligned_end) {
			const auto slab_host_addr = std::max<uint64_t>(aligned_base, Common::AlignDown(host_addr, SlabBytes));
			const auto slab_end_addr  = std::min<uint64_t>(aligned_end, Common::AlignUp(host_addr + bytes, SlabBytes));
			if (host_addr >= slab_host_addr && host_addr + bytes <= slab_end_addr) {
				auto* const    slab_host  = reinterpret_cast<uint8_t*>(slab_host_addr);
				const uint64_t slab_bytes = slab_end_addr - slab_host_addr;
				const SlabKey  key {.host = slab_host, .token = backing_token};
				bool           covered_existing = true;
				{
					std::lock_guard lock(m_slab_mutex);
					if (const auto found = m_slabs.find(key); found != m_slabs.end()) {
						auto* const existing      = found->second.get();
						const auto  existing_addr = reinterpret_cast<uintptr_t>(existing->host);
						if (host_addr >= existing_addr && host_addr + bytes <= existing_addr + existing->bytes) {
							existing->refs++;
							out_slab   = existing;
							out_offset = host_addr - existing_addr;
							return true;
						}
						covered_existing = false;
					}
				}
				if (covered_existing) {
					auto created    = std::make_unique<HostSlab>();
					created->token  = backing_token;
					created->pooled = true;
					created->refs   = 1;
					const uint64_t slab_guest = guest - (host_addr - slab_host_addr);
					if (CreateSlab(slab_host, slab_bytes, slab_guest, *created)) {
						std::unique_ptr<HostSlab> extra;
						{
							std::lock_guard lock(m_slab_mutex);
							if (const auto found = m_slabs.find(key); found != m_slabs.end()) {
								auto* const existing      = found->second.get();
								const auto  existing_addr = reinterpret_cast<uintptr_t>(existing->host);
								if (host_addr >= existing_addr && host_addr + bytes <= existing_addr + existing->bytes) {
									existing->refs++;
									out_slab   = existing;
									out_offset = host_addr - existing_addr;
									extra      = std::move(created);
								} else {
									created->pooled = false;
									out_slab        = created.release();
									out_offset      = host_addr - slab_host_addr;
									return true;
								}
							} else {
								out_slab   = created.get();
								out_offset = host_addr - slab_host_addr;
								m_slabs.emplace(key, std::move(created));
								return true;
							}
						}
						if (extra != nullptr) {
							DestroySlab(*extra);
							return true;
						}
					}
				}
			}
		}
	}
#endif
	auto slab = std::make_unique<HostSlab>();
	if (!CreateSlab(host, bytes, guest, *slab)) return false;
	slab->refs   = 1;
	slab->pooled = false;
	out_slab     = slab.release();
	out_offset   = 0;
	return true;
}

void GuestHostView::ReleaseSlab(HostSlab* slab) {
	if (slab == nullptr) return;
	std::unique_ptr<HostSlab> doomed;
	{
		std::lock_guard lock(m_slab_mutex);
		if (slab->refs == 0 || --slab->refs != 0) return;
		if (slab->pooled) {
			if (const auto found = m_slabs.find({slab->host, slab->token});
			    found != m_slabs.end() && found->second.get() == slab) {
				doomed = std::move(found->second);
				m_slabs.erase(found);
			} else {
				doomed.reset(slab);
			}
		} else {
			doomed.reset(slab);
		}
	}
	if (doomed != nullptr) DestroySlab(*doomed);
}

bool GuestHostView::ImportPiece(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import) {
	const auto pointer = reinterpret_cast<uintptr_t>(host);
	auto       first   = pointer;
	auto       last    = pointer + bytes;
	if (m_alignment > PageSize) {
		first = Common::AlignUp(first, m_alignment);
		last  = Common::AlignDown(last, m_alignment);
	}
	if (first >= last || first % m_alignment != 0 || (last - first) % m_alignment != 0 || (first - pointer) % PageSize != 0 ||
	    (last - first) % PageSize != 0 || guest % PageSize != 0) {
		Refuse(guest, bytes, "its host pages do not line up with minImportedHostPointerAlignment");
		return false;
	}
	host += first - pointer;
	guest += first - pointer;
	bytes = last - first;
	if (!AcquireSlab(host, bytes, guest, import.slab, import.buffer_offset)) {
		import = {};
		return false;
	}
	import.buffer  = import.slab->buffer;
	import.address = import.slab->address + import.buffer_offset;
	import.guest   = guest;
	import.bytes   = bytes;
	import.host    = host;
	return true;
}

void GuestHostView::ImportRun(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made) {
	while (bytes != 0) {
		auto piece = std::min(bytes, PieceBytes - (guest & (PieceBytes - 1)));
#ifdef _WIN32
		constexpr uint64_t SlabBytes = uint64_t {1} << 20u;
		const auto         host_addr = reinterpret_cast<uintptr_t>(host);
		const auto         align     = std::max(m_alignment, PageSize);
		piece                        = std::min(piece, SlabBytes - (host_addr & (SlabBytes - 1)));
		uint64_t backing_base        = 0;
		uint64_t backing_bytes       = 0;
		uint64_t backing_token       = 0;
		if (LibKernel::Memory::QueryHostBacking(host, &backing_base, &backing_bytes, &backing_token) &&
		    backing_base + backing_bytes > host_addr) {
			const auto avail = Common::AlignDown(backing_base + backing_bytes - host_addr, align);
			if (avail != 0) piece = std::min<uint64_t>(piece, avail);
		}
		MEMORY_BASIC_INFORMATION mbi {};
		if (VirtualQuery(host, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.State == MEM_COMMIT) {
			const auto reg_end = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
			if (reg_end > host_addr) {
				const auto avail = Common::AlignDown(reg_end - host_addr, align);
				if (avail != 0) piece = std::min<uint64_t>(piece, avail);
			}
		}
#endif
		Imported import;
		if (ImportPiece(host, guest, piece, import)) made.push_back(import);
		host += piece;
		guest += piece;
		bytes -= piece;
	}
}

void GuestHostView::ImportPopulated(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
                                    std::vector<HoleRun>& holes) {
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	if (!LibKernel::Memory::TryGetPopulatedRuns(host, bytes, JoinBytes, runs)) {
		ImportRun(host, guest, bytes, made);
		return;
	}
	uint64_t done = 0;
	for (const auto& [offset, run]: runs) {
		if (done < offset) holes.push_back({.guest = guest + done, .end = guest + offset, .host = host + done});
		ImportRun(host + offset, guest + offset, run, made);
		done = offset + run;
	}
	if (done < bytes) holes.push_back({.guest = guest + done, .end = guest + bytes, .host = host + done});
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
	if (!Enabled() || size == 0 || UINT64_MAX - vaddr < size) return;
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
		for (; at != m_holes.end() && at->first < end; ++at) {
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
	std::vector<Imported>                  made;
	std::vector<HoleRun>                   holes;
	std::vector<std::pair<uint64_t, Hole>> written;
	std::vector<std::pair<uint64_t, Hole>> unchanged;
	for (const auto& entry: stale) {
		const auto& [guest, hole] = entry;
		const auto made_before    = made.size();
		const auto holes_before   = holes.size();
		ImportPopulated(hole.host, guest, hole.end - guest, made, holes);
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
		if (!made.empty()) {
			m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
			m_arrived.store(true, std::memory_order_release);
		}
	}
	Publish();
}

void GuestHostView::Claim(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || UINT64_MAX - vaddr < size) return;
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
		const auto begin = std::max(guest, first);
		const auto end   = std::min(hole.end, last);
		if (guest < begin) holes.push_back({.guest = guest, .end = begin, .host = hole.host});
		if (hole.host != nullptr) ImportRun(hole.host + (begin - guest), begin, end - begin, made);
		if (end < hole.end) {
			holes.push_back({.guest = end,
			                 .end = hole.end,
			                 .host = hole.host != nullptr ? hole.host + (end - guest) : nullptr});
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
		                                 EntriesPerChunk * sizeof(uint64_t));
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
			bool held = false;
			ForEachSource(import.guest, import.bytes, [&](uint64_t, uint64_t, vk::Buffer, uint64_t) { held = true; });
			if (held) {
				late.push_back(import);
			} else {
				m_imports.emplace(import.guest, import);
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
	if (!taken.empty()) m_generation++;
}

void GuestHostView::Retire(Imported& import, uint64_t tick) {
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
			at = m_imports.erase(at);
		}
	}
	if (doomed.empty()) return;
	for (const auto& import: doomed) {
		WriteEntries(import, false);
		m_stats.bytes -= import.bytes;
	}
	m_generation++;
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
		Retire(import, tick);
		if (guest < begin) ImportRun(host, guest, begin - guest, kept);
		if (guest + bytes > end) ImportRun(host + (end - guest), end, guest + bytes - end, kept);
	}
	{
		std::lock_guard lock(m_mutex);
		for (const auto& import: kept) m_imports.emplace(import.guest, import);
	}
	for (const auto& import: kept) {
		WriteEntries(import, true);
		m_stats.bytes += import.bytes;
	}
	TrimRetired();
}

}
