#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace Libs::Graphics;

namespace Libs::Graphics {

struct BufferCacheTestAccess {
	using ReadbackQueueRead = BufferCache::ReadbackQueueRead;

	static void DiscardGpuWrites(BufferCache& cache, uint64_t address, uint64_t size) {
		cache.DiscardGpuWrites(address, size);
	}
	static void EvictBlock(BufferCache& cache, uint64_t address) {
		const uint64_t begin = Common::AlignDown(address, BufferCache::MIRROR_BLOCK_SIZE);
		const uint64_t end   = begin + BufferCache::MIRROR_BLOCK_SIZE;
		cache.EvictBlocks({{begin, end}});
		cache.m_guest_mirror->WaitIdle();
	}
	static uint64_t HostWriteEpoch(const BufferCache& cache, uint64_t address) {
		if (!GuestRange {address, 1}.Valid()) return 0;
		const auto* manager =
		    cache.m_memory_tracker.m_regions[address / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		return manager == nullptr ? 0 : manager->m_host_write_epoch.load(std::memory_order_acquire);
	}
	static bool CompleteDeferredProtectionWindow(BufferCache& cache, uint64_t address, uint64_t size) {
		if (size == 0 || !GuestRange {address, size}.Valid() ||
		    address / TRACKER_REGION_SIZE != (address + size - 1) / TRACKER_REGION_SIZE)
		{
			return false;
		}
		auto* manager = cache.m_memory_tracker.GetOrCreateRegion(address / TRACKER_REGION_SIZE);
		manager->BeginDeferredProtection();
		const bool saw_pending =
		    cache.DeferredProtectionPending(address) && cache.RangeCpuModificationEpoch(address, size) == 0;
		manager->ApplyDeferredProtection(address, size);
		return saw_pending && !cache.DeferredProtectionPending(address);
	}
	static bool StartReadbackQueueRead(BufferCache& cache, uint64_t vaddr, uint64_t size,
	                                   uint64_t pages_begin, uint64_t pages_end, ReadbackQueueRead& read) {
		return cache.StartReadbackQueueRead(vaddr, size, pages_begin, pages_end, read, false);
	}
	static void FinishReadbackQueueRead(BufferCache& cache, ReadbackQueueRead& read) {
		cache.FinishReadbackQueueRead(read, nullptr, 0, 0);
	}
	static void CompleteReadbackQueueRelease(BufferCache& cache, uint64_t vaddr, uint64_t size,
	                                         uint64_t pages_begin, uint64_t pages_end,
	                                         ReadbackQueueRead& read) {
		cache.CompleteReadbackQueueRelease(vaddr, size, pages_begin, pages_end, false, read.slot,
		                                   read.publication, read.recorded, read.batch_id, read.followers);
	}
	static bool HasActiveInFlightPublication(const BufferCache& cache, uint64_t begin, uint64_t end) {
		std::vector<ReadbackPublication::Ticket> publications;
		std::lock_guard lock(cache.m_readback_state_mutex);
		return cache.FindInFlightReadback(begin, end, publications) != 0 || !publications.empty();
	}
	static std::unique_lock<std::shared_mutex> LockMappedRangesExclusive(RenderContext& renderer) {
		return std::unique_lock<std::shared_mutex>(renderer.m_mapped_ranges_mutex);
	}
	static bool HasPendingGpuLabel(const BufferCache& cache, uint64_t seq) {
		std::lock_guard lock(cache.m_readback_state_mutex);
		return std::any_of(cache.m_pending_gpu_labels.begin(), cache.m_pending_gpu_labels.end(),
		                   [seq](const BufferCache::PendingGpuLabel& entry) { return entry.seq == seq; });
	}
	struct ScopedMainQueueInFlight {
		BufferCache& cache;
		uint64_t     batch_id;

		ScopedMainQueueInFlight(BufferCache& cache_ref, uint64_t begin, uint64_t end, uint64_t tick)
		    : cache(cache_ref), batch_id(0xdeadbeefcafebabeull) {
			std::lock_guard lock(cache.m_readback_state_mutex);
			cache.m_inflight_readbacks.push_back({begin, end, tick, batch_id, {}});
		}
		~ScopedMainQueueInFlight() {
			std::lock_guard lock(cache.m_readback_state_mutex);
			std::erase_if(cache.m_inflight_readbacks, [this](const BufferCache::InFlightReadback& readback) {
				return readback.batch_id == batch_id && !readback.publication;
			});
		}
		ScopedMainQueueInFlight(const ScopedMainQueueInFlight&)            = delete;
		ScopedMainQueueInFlight& operator=(const ScopedMainQueueInFlight&) = delete;
	};
	struct ScopedCopyQueueInFlight {
		BufferCache&                cache;
		ReadbackPublication::Ticket publication;

		ScopedCopyQueueInFlight(BufferCache& cache_ref, uint64_t begin, uint64_t end, uint64_t tick,
		                        ReadbackPublication::Ticket ticket)
		    : cache(cache_ref), publication(std::move(ticket)) {
			std::lock_guard lock(cache.m_readback_state_mutex);
			cache.m_inflight_readbacks.push_back({begin, end, tick, 0, publication});
		}
		~ScopedCopyQueueInFlight() {
			std::lock_guard lock(cache.m_readback_state_mutex);
			std::erase_if(cache.m_inflight_readbacks, [this](const BufferCache::InFlightReadback& readback) {
				return readback.publication == publication;
			});
		}
		ScopedCopyQueueInFlight(const ScopedCopyQueueInFlight&)            = delete;
		ScopedCopyQueueInFlight& operator=(const ScopedCopyQueueInFlight&) = delete;
	};
};

}

namespace {

constexpr uint32_t ProducerValue = 0x12345678;
constexpr uint64_t ReleaseValue = 0x89abcdef12345678ull;
constexpr uint64_t OlderSignal = 1;
constexpr uint64_t ProducerSignal = 2;

void Require(bool passed, const char* description) {
	if (!passed) {
		throw std::runtime_error(description);
	}
}

class TimelineGate {
public:
	explicit TimelineGate(vk::Device device) : m_device(device) {
		const vk::SemaphoreTypeCreateInfo type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo info {.pNext = &type};
		Require(m_device.createSemaphore(&info, nullptr, &m_semaphore) == vk::Result::eSuccess,
		        "could not create the host-controlled timeline");
	}

	~TimelineGate() {
		if (!m_producer_released) {
			const vk::SemaphoreSignalInfo info {.semaphore = m_semaphore, .value = ProducerSignal};
			(void)m_device.signalSemaphore(info);
		}
		(void)m_device.waitIdle();
		m_device.destroySemaphore(m_semaphore);
	}

	TimelineGate(const TimelineGate&) = delete;
	TimelineGate& operator=(const TimelineGate&) = delete;

	void Signal(uint64_t value) {
		const vk::SemaphoreSignalInfo info {.semaphore = m_semaphore, .value = value};
		Require(m_device.signalSemaphore(info) == vk::Result::eSuccess,
		        "could not advance the host-controlled timeline");
		m_producer_released = value == ProducerSignal;
	}

	[[nodiscard]] vk::Semaphore Handle() const { return m_semaphore; }

private:
	vk::Device m_device;
	vk::Semaphore m_semaphore;
	bool m_producer_released = false;
};

void WaitForTick(CommandScheduler& scheduler, uint64_t tick) {
	auto& master = scheduler.GetMasterSemaphore();
	const auto semaphore = master.Handle();
	const vk::SemaphoreWaitInfo info {
	    .semaphoreCount = 1, .pSemaphores = &semaphore, .pValues = &tick};
	constexpr uint64_t TimeoutNs = 5'000'000'000;
	Require(scheduler.Graphics().device.waitSemaphores(info, TimeoutNs) == vk::Result::eSuccess,
	        "GPU did not finish the released test submission");
	master.Refresh();
	scheduler.WaitPriorityOperations(tick);
}

const char* ProbeCrossQueueLabelOrder(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x10000;
	auto* guest = static_cast<uint64_t*>(
	    GuestArena::GuestArenaAllocate_nid_postfix(GuestBytes, GuestBytes));
	Require(guest != nullptr, "could not allocate guest test memory");
	GuestArena::GuestArenaCommit_nid_postfix(guest, GuestBytes, 0x04, GuestBytes);
	guest[0] = ReleaseValue;
	const auto label = reinterpret_cast<uint64_t>(guest);
	const auto dump_address = label + 0x2000;
	const char* failure = nullptr;

	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		CommandProcessor consumer(renderer, 0x20);
		producer.Reset();
		consumer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		auto& queries = renderer.GetOcclusionQueries();
		Require(queries.Enabled(), "the test needs an occlusion query pool");
		Buffer output(graphics, scheduler, MemoryUsage::Download, 0,
		              vk::BufferUsageFlagBits::eTransferDst, sizeof(ProducerValue));
		TimelineGate gate(graphics.device);

		const auto older_tick = scheduler.CurrentTick();
		queries.Dump(scheduler, dump_address);
		SubmitInfo older;
		older.AddWait(gate.Handle(), OlderSignal);
		scheduler.Flush(older);

		const auto producer_tick = scheduler.CurrentTick();
		Require(older_tick < producer_tick && queries.LastPendingDumpTick() == older_tick,
		        "the RELEASE_MEM must see an older pending occlusion dump");
		output.Fill(0, sizeof(ProducerValue), ProducerValue);
		producer.ReleaseMem(2, 0, guest, ReleaseValue, 0, false);
		Require(scheduler.HasPendingGuestOperations(label, sizeof(ReleaseValue)),
		        "RELEASE_MEM did not queue a deferred label");
		SubmitInfo submission;
		submission.AddWait(gate.Handle(), ProducerSignal);
		scheduler.Flush(submission);

		gate.Signal(OlderSignal);
		WaitForTick(scheduler, older_tick);
		Require(!queries.HasPendingDumps() && !scheduler.IsFree(producer_tick),
		        "the older dump must finish while the producer is still gated");
		constexpr uint32_t MemEqual = 0x13;
		const std::array<uint32_t, 9> wait {
		    KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0), MemEqual,
		    static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u),
		    static_cast<uint32_t>(ReleaseValue), static_cast<uint32_t>(ReleaseValue >> 32u),
		    UINT32_MAX, UINT32_MAX, 0};
		Pm4Execution waiting;
		const auto before = consumer.Process(waiting, wait);

		gate.Signal(ProducerSignal);
		WaitForTick(scheduler, producer_tick);
		output.Invalidate(0, sizeof(ProducerValue));
		uint32_t produced = 0;
		std::memcpy(&produced, output.Mapped().data(), sizeof(produced));
		Require(produced == ProducerValue, "the producer did not write the expected GPU data");
		if (before != Pm4ProcessResult::Blocked) {
			failure = "WAIT_REG_MEM passed before the producer's own GPU tick completed";
		} else if (consumer.Process(waiting, {}) != Pm4ProcessResult::Complete) {
			failure = "WAIT_REG_MEM stayed blocked after the producer's GPU tick completed";
		}
	}

	GuestArena::GuestArenaReset_nid_postfix(guest, GuestBytes);
	GuestArena::GuestArenaRelease_nid_postfix(guest, GuestBytes);
	return failure;
}

const char* ProbeOcclusionDeferredWriteOrder(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x10000;
	auto* guest = static_cast<uint8_t*>(
	    GuestArena::GuestArenaAllocate_nid_postfix(GuestBytes, GuestBytes));
	Require(guest != nullptr, "could not allocate occlusion test memory");
	GuestArena::GuestArenaCommit_nid_postfix(guest, GuestBytes, 0x04, GuestBytes);
	const auto base = reinterpret_cast<uint64_t>(guest);
	const auto dump1 = base + 0x2000;
	const auto dump2 = base + 0x2200;
	const auto dump3 = base + 0x2400;
	std::memset(guest + 0x2000, 0xef, OcclusionCounters::DumpSize);
	std::memset(guest + 0x2200, 0xef, OcclusionCounters::DumpSize);
	std::memset(guest + 0x2400, 0xef, OcclusionCounters::DumpSize);
	std::array<uint32_t, 64> zeros {};
	const char* failure = nullptr;

	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		producer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		auto& queries = renderer.GetOcclusionQueries();
		Require(queries.Enabled(), "the test needs an occlusion query pool");

		queries.Dump(scheduler, dump1);
		scheduler.DeferLabelWrite(
		    [&renderer, dump2, zeros] {
			    renderer.WriteFromCompletion(reinterpret_cast<void*>(dump2), zeros.data(),
			                                 zeros.size() * sizeof(uint32_t));
		    },
		    dump2, std::span<const uint32_t>(zeros), CommandScheduler::LabelProducer::WriteData);
		queries.Dump(scheduler, dump2);
		if (scheduler.FindPendingLabel(dump2, sizeof(uint32_t)).has_value()) {
			failure = "occlusion dump did not invalidate prior pending zero label";
		}

		const auto tick1 = scheduler.CurrentTick();
		scheduler.Flush();
		WaitForTick(scheduler, tick1);

		uint64_t q1 = 0;
		uint64_t q2 = 0;
		std::memcpy(&q1, guest + 0x2000, sizeof(q1));
		std::memcpy(&q2, guest + 0x2200, sizeof(q2));
		if (failure == nullptr && ((q1 & OcclusionCounters::ReadyBit) == 0 || (q2 & OcclusionCounters::ReadyBit) == 0)) {
			failure = "same-tick deferred zero write overwrote later occlusion dump";
		}

		if (failure == nullptr) {
			queries.Dump(scheduler, dump3);
			scheduler.DeferLabelWrite(
			    [&renderer, dump3, zeros] {
				    renderer.WriteFromCompletion(reinterpret_cast<void*>(dump3), zeros.data(),
				                                 zeros.size() * sizeof(uint32_t));
			    },
			    dump3, std::span<const uint32_t>(zeros), CommandScheduler::LabelProducer::WriteData);
			const auto tick2 = scheduler.CurrentTick();
			scheduler.Flush();
			WaitForTick(scheduler, tick2);

			uint64_t q3 = 0;
			std::memcpy(&q3, guest + 0x2400, sizeof(q3));
			if (q3 != 0) {
				failure = "later deferred zero write on same tick did not win over prior occlusion dump";
			}
		}
	}

	GuestArena::GuestArenaReset_nid_postfix(guest, GuestBytes);
	GuestArena::GuestArenaRelease_nid_postfix(guest, GuestBytes);
	return failure;
}

const char* ProbeBufferWriteCoverageCase(GraphicContext& graphics, bool per_invocation) {
	constexpr uint64_t Page = 0x4000;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t FirstWrite = 0x12345678u;
	constexpr uint32_t LastWrite = 0x9abcdeffu;
	constexpr uint32_t GuestWrite = 0xabcd9876u;
	constexpr std::array ShaderCode {
	    0x7e0002ffu, FirstWrite,
	    0xe0700004u, 0x80000000u,
	    0x7e0002ffu, LastWrite,
	    0xe0700010u, 0x80000000u,
	    0xbf810000u,
	};

	constexpr std::array DispatchShaderCode {
	    0x8f048804u, 0x34000082u, 0x4a000004u,
	    0x7e0202ffu, FirstWrite,
	    0xe0701004u, 0x80000100u,
	    0x7e0202ffu, LastWrite,
	    0xe0701300u, 0x80000100u,
	    0xbf810000u,
	};
	constexpr uint32_t FirstWord = 1;
	const auto last_word = per_invocation ? 192u : 4u;
	const auto local_x   = per_invocation ? 64u : 1u;
	const auto groups_x  = per_invocation ? 2u : 1u;
	const auto words     = local_x * groups_x;
	const auto shader    = per_invocation ? std::span<const uint32_t>(DispatchShaderCode)
	                                      : std::span<const uint32_t>(ShaderCode);

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest backing for the storage buffer");
	const auto code = reinterpret_cast<uint64_t>(guest);
	const auto output = code + Page;
	std::memcpy(guest, shader.data(), shader.size_bytes());
	ShaderMapUserData(code, {.type = Prospero::ShaderBinaryType::kCs,
	                        .code_size_bytes = static_cast<uint32_t>(shader.size_bytes())});

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		producer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		constexpr uint32_t Format32UInt = 20;
		constexpr uint32_t Control = (0x01016facu & ~(0x7fu << 12u)) |
		                             (Format32UInt << 12u) | (3u << 28u);
		const std::array<uint32_t, 26> commands {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code >> 8u),
		    static_cast<uint32_t>(code >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213,
		    (4u << 1u) | (uint32_t {per_invocation} << Pm4::COMPUTE_PGM_RSRC2_TGID_X_EN_SHIFT),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, local_x, 1, 1,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, static_cast<uint32_t>(output),
		    static_cast<uint32_t>((output >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), groups_x, 1, 1, 0x41,
		};
		Pm4Execution dispatch;
		Require(producer.Process(dispatch, commands) == Pm4ProcessResult::Complete,
		        "the storage-buffer dispatch did not finish recording");
		if (per_invocation) {
			struct Check {
				uint32_t bytes;
				uint64_t reference;
				uint64_t mask;
				uint32_t function;
				std::unique_ptr<Buffer> result;
			};
			const uint64_t pair = uint64_t {FirstWrite} << 32u | FirstWrite;
			std::vector<Check> checks;
			for (const uint32_t bytes: {4u, 8u}) {
				const uint64_t value = bytes == 8u ? pair : FirstWrite;
				const uint64_t mask = bytes == 8u ? UINT64_C(0xff00ff00ff00ff00) : UINT64_C(0xff00ff00);
				const auto masked = value & mask;
				std::vector<uint64_t> references {masked - 1u, masked, masked + 1u};
				if (bytes == 8u) {
					const auto high = masked & UINT64_C(0xffffffff00000000);
					references.push_back(high - 1u);
					references.push_back(high + (uint64_t {1} << 32u));
				}
				for (uint32_t function = 0; function <= 6; ++function) {
					for (const auto reference: references) {
						auto result = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
						                                       vk::BufferUsageFlagBits::eStorageBuffer, sizeof(uint32_t));
						renderer.GetBufferCache().CompareWaitLabel(output + 2u * sizeof(uint32_t), bytes, reference,
						                                           mask, function, *result);
						checks.push_back({bytes, reference, mask, function, std::move(result)});
					}
				}
			}
			scheduler.Finish();
			for (auto& check: checks) {
				check.result->Invalidate(0, sizeof(uint32_t));
				uint32_t passed;
				std::memcpy(&passed, check.result->Mapped().data(), sizeof(passed));
				Require(passed == TestWaitRegMemValue(check.bytes == 8u ? pair : FirstWrite, check.reference,
				                                      check.mask, check.function), "GPU wait comparison differs from PM4");
			}
		}
		const std::array guest_words {0u, FirstWord + words, last_word + words};
		for (const auto index: guest_words) {
			Libs::LibKernel::Memory::WriteBacking(output + sizeof(uint32_t) * index, &GuestWrite,
			                                     sizeof(GuestWrite));
		}
		std::array<uint32_t, 384> backing {};
		BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), output + sizeof(backing),
		                                       Page - sizeof(backing));
		if (!Libs::LibKernel::Memory::TryReadBacking(output, backing.data(), sizeof(backing))) {
			failure = "could not read the guest backing";
		} else if (!std::ranges::all_of(std::span(backing).subspan(FirstWord, words),
		                               [](uint32_t word) { return word == FirstWrite; }) ||
		           !std::ranges::all_of(std::span(backing).subspan(last_word, words),
		                               [](uint32_t word) { return word == LastWrite; })) {
			failure = "read-back missed a compute store";
		} else if (!std::ranges::all_of(guest_words, [&](uint32_t index) {
			           return backing[index] == GuestWrite;
		           })) {
			failure = per_invocation ? "read-back overwrote a guest word outside the dispatch writes"
			                         : "read-back overwrote a guest word outside the fixed stores";
		}
	}
	Require(sceKernelMunmap(code, 2 * Page) == 0, "could not unmap the test backing");
	return failure;
}
const char* ProbeBufferWriteCoverage(GraphicContext& graphics) {
	if (const auto* failure = ProbeBufferWriteCoverageCase(graphics, false)) {
		return failure;
	}
	return ProbeBufferWriteCoverageCase(graphics, true);
}

const char* ProbeCpuKick(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t Signal = 1;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Page, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map CPU label backing");
	auto* words = static_cast<volatile uint32_t*>(guest);
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const std::array<uint32_t, 12> blocked {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13, low(address), high(address), Signal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(address + 4), high(address + 4), Signal,
	};
	const std::array<uint32_t, 8> independent {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
	    low(address + 8), high(address + 8), Signal, 0, 0,
	};
	bool isolated = false;
	bool resumed = false;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		gpu.Submit(blocked);
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		gpu.SubmitCompute(0x20, independent);
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (words[2] == 0 && std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		isolated = words[2] == Signal && words[1] == 0;
		if (!isolated) {
			std::fprintf(stderr, "before CPU signal: blocked marker=%u, independent marker=%u\n",
			             static_cast<uint32_t>(words[1]), static_cast<uint32_t>(words[2]));
		}
		words[0] = Signal;
		gpu.WaitForIdle();
		renderer.ShutdownGpu();
		resumed = words[1] == Signal;
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap CPU label backing");
	if (!isolated) return "the CPU wait did not isolate the other queue";
	return resumed ? nullptr : "the CPU write did not resume the blocked queue";
}

const char* ProbeGuestCpuRead(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map the guest label page");
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const auto target = address + 8;
	const auto unrelated = address + 16;
	const std::array<uint32_t, 22> commands {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
	    low(address), high(address), ProducerValue, 0, 0,
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13, low(address), high(address), ProducerValue, UINT32_MAX, 0,
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), (1u << 31u) | (2u << 29u) | (3u << 20u),
	    ProducerValue, 0, low(target), high(target), sizeof(ProducerValue),
	};
	bool recorded = false;
	bool blocked = false;
	bool isolated = false;
	uint32_t observed = 0;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		TimelineGate gate(graphics.device);
		struct Submission {
			CommandScheduler& scheduler;
			vk::Semaphore gate;
			uint64_t target;
			uint64_t unrelated;
			std::binary_semaphore recorded {0};
			std::binary_semaphore release_unrelated {0};
			bool gated = false;
			bool queued = false;
		} submission {scheduler, gate.Handle(), target, unrelated};
		gpu.SendCommandSync([&] {
			scheduler.SetSubmitHook([](void* data, Libs::Graphics::CommandBuffer&, SubmitInfo& info) {
				auto& state = *static_cast<Submission*>(data);
				if (!state.gated) {
					state.gated = true;
					info.AddWait(state.gate, ProducerSignal);
				}
				if (state.queued || !state.scheduler.HasPendingGuestOperations(state.target, sizeof(ProducerValue))) return;
				state.queued = true;
				state.scheduler.DeferPriorityOperation([&state] { state.release_unrelated.acquire(); },
				                                      state.unrelated, sizeof(ProducerValue));
				state.recorded.release();
			}, &submission);
		});
		gpu.Submit(commands);
		recorded = submission.recorded.try_acquire_for(std::chrono::seconds(5));
		if (recorded) {
			std::binary_semaphore started {0};
			std::binary_semaphore finished {0};
			std::jthread reader([&] {
				started.release();
				renderer.GetBufferCache().ReadMemory(target, sizeof(observed), false, true);
				observed = *reinterpret_cast<volatile const uint32_t*>(target);
				finished.release();
			});
			started.acquire();
			blocked = !finished.try_acquire_for(std::chrono::milliseconds(25));
			gate.Signal(ProducerSignal);
			isolated = finished.try_acquire_for(std::chrono::seconds(2));
			submission.release_unrelated.release();
		} else {
			gate.Signal(ProducerSignal);
			submission.release_unrelated.release();
		}
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { scheduler.SetSubmitHook(nullptr, nullptr); });
		renderer.ShutdownGpu();
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap the guest label page");
	Require(recorded, "the DMA did not enter the publication queue while the producer was gated");
	Require(blocked, "the guest CPU read completed before the DMA could publish");
	Require(isolated, "the guest CPU waited for an unrelated write in the same submission");
	return observed == ProducerValue ? nullptr : "the guest CPU saw stale DMA bytes";
}

const char* ProbeRendererShutdown(GraphicContext& graphics) {
	struct Completion {
		std::binary_semaphore host_submit {0};
		bool finishing = false;
		bool saw_stopping_gpu = false;
	} completion;
	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	auto& scheduler = renderer.GetCommandScheduler();
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	scheduler.SetSubmitHook([](void* data, Libs::Graphics::CommandBuffer&, Libs::Graphics::SubmitInfo&) {
		auto& completion = *static_cast<Completion*>(data);
		if (!GuestGpu::IsGpuThread() && !completion.finishing) {
			completion.finishing = true;
			completion.host_submit.release();
		}
	}, &completion);
	scheduler.DeferHostOperation([&] {
		if (completion.host_submit.try_acquire_for(std::chrono::seconds(5)) && completion.finishing) {
			completion.saw_stopping_gpu = renderer.GetGpu().IsStopping();
		}
	}, true);

	renderer.ShutdownGpu();
	scheduler.SetSubmitHook(nullptr, nullptr);
	if (!completion.finishing) {
		completion.host_submit.release();
		scheduler.DrainPriorityOperations();
		return "the renderer did not finish its scheduler during GPU shutdown";
	}
	if (!completion.saw_stopping_gpu) {
		return "the queued completion did not observe the stopped GPU during shutdown";
	}
	renderer.ShutdownGpu();
	return nullptr;
}

const char* ProbeProcessRendererShutdown(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t Value = 0x9fec2a84;
	void* backing = nullptr;
	Require(sceKernelMapFlexibleMemory(&backing, Page, 0x03, 0) == 0 && backing != nullptr,
	        "could not map shutdown readback backing");
	const auto address = reinterpret_cast<uint64_t>(backing);
	std::atomic<bool> completed {false};
	std::atomic<bool> published {false};
	std::atomic<bool> cancelled {false};
	bool shutdown = false;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		scheduler.DeferHostOperation([&] {
			completed.store(&renderer.GetGpu() == &gpu && !gpu.IsStopping(), std::memory_order_release);
			published.store(renderer.PublishDeferredBufferReadback(address, &Value, sizeof(Value)),
			                std::memory_order_release);
			cancelled.store(!renderer.PublishDeferredBufferReadback(UINT64_MAX, &Value, sizeof(Value)),
			                std::memory_order_release);
		}, true);
		shutdown = renderer.ShutdownGpu(true);
	}
	const auto written = *static_cast<const uint32_t*>(backing);
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap shutdown readback backing");
	if (!shutdown || !completed.load(std::memory_order_acquire)) {
		return "the process shutdown did not finish its pending GPU completion before closing the GPU";
	}
	if (!published.load(std::memory_order_acquire) || written != Value) {
		return "the process shutdown did not publish readback to retained guest backing";
	}
	if (!cancelled.load(std::memory_order_acquire)) {
		return "the process shutdown did not cancel readback to unavailable guest backing";
	}
	return nullptr;
}

const char* ProbeProcessRendererShutdownBlockedLabel(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t Signal = 1;
	void* label = nullptr;
	Require(sceKernelMapFlexibleMemory(&label, Page, 0x03, 0) == 0 && label != nullptr,
	        "could not map shutdown label backing");
	const auto address = reinterpret_cast<uint64_t>(label);
	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const std::array<uint32_t, 12> blocked {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13, low(address), high(address), Signal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(address + 4), high(address + 4), Signal,
	};
	auto* words = static_cast<volatile uint32_t*>(label);
	bool timed_out = false;
	bool completed = false;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		gpu.Submit(blocked);
		timed_out = !renderer.ShutdownGpu(true);
		words[0] = Signal;
		if (timed_out && &renderer.GetGpu() == &gpu && !gpu.IsStopping()) {
			completed = renderer.ShutdownGpu(true) && words[1] == Signal;
		}
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap shutdown label backing");
	if (!timed_out) return "terminal shutdown passed an unsatisfied guest label";
	return completed ? nullptr : "terminal shutdown discarded accepted work while waiting for a guest label";
}

int RunProbe(const char* name, const char* (*probe)(GraphicContext&)) {
	try {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", name,
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (const auto* failure = probe(gpu.graphics)) {
			std::fprintf(stderr, "%s: FAILED: %s\n", name, failure);
			return 1;
		}
		std::printf("%s: ok\n", name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "%s: FAILED: %s\n", name, error.what());
		return 1;
	}
}

const char* ProbeNarrowCompareWaitEpochs(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint64_t Block = BufferCache::MIRROR_BLOCK_SIZE;
	constexpr uint64_t RegionSize = 0x400000;
	constexpr uint64_t Mapped = 3 * RegionSize;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t InitialVal = 0x11111111u;
	constexpr uint32_t TargetVal = 0x22222222u;
	constexpr uint32_t UnrelatedVal = 0x33333333u;
	constexpr uint32_t Done1 = 0xCAFE1001u;
	constexpr uint32_t Done2 = 0xCAFE1002u;
	constexpr uint32_t Done3 = 0xCAFE1003u;
	constexpr uint32_t MemEqual = 0x13;

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest memory for narrow compare-wait epoch test");
	std::memset(guest, 0, Mapped);
	const auto raw = reinterpret_cast<uint64_t>(guest);
	const auto region0 = (raw + RegionSize - 1u) & ~(RegionSize - 1u);
	const auto region1 = region0 + RegionSize;
	const auto label1 = region0 + Block + 4;
	const auto label2 = region0 + 2 * Block + 4;
	const auto same_region_cpu_peer = region0 + 3 * Block + 4;
	const auto same_region_evict_peer = region0 + 4 * Block + 4;
	const auto same_region_deferred_peer = region0 + 5 * Block;
	const auto label3 = region0 + 6 * Block + 4;
	const auto other_region_peer = region1 + Block + 4;
	const auto done1_addr = region1 + 2 * Block;
	const auto done2_addr = region1 + 2 * Block + 0x10;
	const auto done3_addr = region1 + 2 * Block + 0x20;
	const auto* done1 = reinterpret_cast<volatile uint32_t*>(done1_addr);
	const auto* done2 = reinterpret_cast<volatile uint32_t*>(done2_addr);
	const auto* done3 = reinterpret_cast<volatile uint32_t*>(done3_addr);

	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const std::array<uint32_t, 12> wait1_cmd {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label1), high(label1), TargetVal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done1_addr), high(done1_addr), Done1,
	};
	const std::array<uint32_t, 12> wait2_cmd {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label2), high(label2), TargetVal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done2_addr), high(done2_addr), Done2,
	};
	const std::array<uint32_t, 12> wait3_cmd {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label3), high(label3), TargetVal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done3_addr), high(done3_addr), Done3,
	};

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		Require(renderer.MapMemory(raw, Mapped), "could not register guest test memory");
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers = renderer.GetBufferCache();
		const auto read_word = [&](const volatile uint32_t* ptr) {
			std::optional<uint32_t> value;
			const auto address = reinterpret_cast<uint64_t>(ptr);
			gpu.SendUrgentCommandSync([&] {
				if (!scheduler.HasPendingGuestOperations(address, sizeof(*ptr)) &&
				    buffers.NoGpuBytesNow(address, sizeof(*ptr))) {
					value = static_cast<uint32_t>(*ptr);
				}
			}, false);
			return value;
		};
		const auto wait_word = [&](const volatile uint32_t* ptr, uint32_t expected) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			for (;;) {
				if (read_word(ptr) == expected) return true;
				if (std::chrono::steady_clock::now() >= deadline) return false;
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
		};
		const auto wait_compare_submits = [&](uint64_t target) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			while (gpu.LabelCompareSubmits() < target && std::chrono::steady_clock::now() < deadline) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			return gpu.LabelCompareSubmits() >= target;
		};
		const auto mark_dirty = [&](uint64_t addr, uint32_t value) {
			gpu.SendCommandSync([&] {
				(void)buffers.ObtainRange(addr, 64, true, true);
				buffers.FillBuffer(addr, 4, value, false);
				scheduler.Flush();
			});
		};
		const auto unblock_label = [&](uint64_t addr, uint32_t value) {
			buffers.InvalidateMemory(addr, 4, true);
			*reinterpret_cast<volatile uint32_t*>(addr) = value;
		};

		const std::array<uint32_t, 1> init_nop {0x80000000u};
		gpu.Submit(init_nop);
		gpu.WaitForIdle();

		gpu.SendCommandSync([&] {
			(void)buffers.ObtainRange(same_region_cpu_peer, 64, false, false);
			(void)buffers.ObtainRange(same_region_evict_peer, 64, false, false);
			scheduler.Flush();
		});
		gpu.WaitForIdle();

		mark_dirty(label1, InitialVal);
		auto base_cmp = gpu.LabelCompareSubmits();
		gpu.Submit(wait1_cmd);
		if (!wait_compare_submits(base_cmp + 1)) {
			failure = "narrow-epoch wait1 did not submit initial CompareWaitLabel";
		} else {
			const auto reg_before = buffers.RegistrationEpoch();
			const auto region_reg_before = buffers.RegionRegistrationEpoch(label1);
			const auto cpu_mod_before = buffers.CpuModificationEpoch(label1, 4);
			const auto range_before = buffers.RangeCpuModificationEpoch(label1, 4);
			gpu.SendCommandSync([&] {
				(void)buffers.ObtainRange(other_region_peer, 64, true, true);
				buffers.FillBuffer(other_region_peer, 4, UnrelatedVal, false);
				scheduler.Flush();
				BufferCacheTestAccess::EvictBlock(buffers, other_region_peer);
				buffers.InvalidateMemory(same_region_cpu_peer, 4, true);
				*reinterpret_cast<volatile uint32_t*>(same_region_cpu_peer) = UnrelatedVal;
			});
			std::this_thread::sleep_for(std::chrono::milliseconds(25));
			gpu.SendCommandSync([&] {});
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
			if (buffers.RegistrationEpoch() <= reg_before) {
				failure = "other-region eviction did not advance global RegistrationEpoch";
			} else if (buffers.RegionRegistrationEpoch(label1) != region_reg_before) {
				failure = "other-region eviction unexpectedly changed label1 RegionRegistrationEpoch";
			} else if (buffers.CpuModificationEpoch(label1, 4) <= cpu_mod_before) {
				failure = "sibling-page CPU write did not advance CpuModificationEpoch";
			} else if (buffers.RangeCpuModificationEpoch(label1, 4) != range_before) {
				failure = "sibling-page CPU write unexpectedly changed RangeCpuModificationEpoch";
			} else if (read_word(done1) != 0) {
				failure = "unrelated region eviction or sibling CPU write unblocked wait1";
			} else if (gpu.LabelCompareSubmits() != base_cmp + 1) {
				failure = "unrelated region eviction or sibling CPU write re-triggered CompareWaitLabel";
			}

			if (failure == nullptr) {
				const auto cmp_before = gpu.LabelCompareSubmits();
				const auto deferred_range_before = buffers.RangeCpuModificationEpoch(label1, 4);
				bool completed_window = false;
				if (!gpu.HoldSubmissions(1000)) {
					failure = "could not hold submissions for deferred reprotection window";
				} else {
					completed_window = BufferCacheTestAccess::CompleteDeferredProtectionWindow(
					    buffers, same_region_deferred_peer, Page);
					gpu.ReleaseSubmissions();
				}
				if (failure == nullptr && !completed_window) {
					failure = "deferred reprotection window did not observe pending protection and complete";
				} else if (failure == nullptr &&
				           (buffers.RangeCpuModificationEpoch(label1, 4) <= deferred_range_before ||
				            buffers.IsRegionCpuDirty(label1, 4) ||
				            buffers.DeferredProtectionPending(label1))) {
					failure = "completed deferred reprotection window did not leave clean page with bumped RangeCpuModificationEpoch";
				} else if (failure == nullptr && !wait_compare_submits(cmp_before + 1)) {
					failure = "deferred reprotection completing between polls did not invalidate cached compare";
				}
			}

			if (failure == nullptr) {
				gpu.SendCommandSync([&] {});
				const auto cmp_before = gpu.LabelCompareSubmits();
				const auto host_write_before = buffers.RangeCpuModificationEpoch(label1, 4);
				buffers.NoteHostWrite(label1, 4);
				if (buffers.RangeCpuModificationEpoch(label1, 4) <= host_write_before ||
				    buffers.IsRegionCpuDirty(label1, 4)) {
					failure = "NoteHostWrite did not advance RangeCpuModificationEpoch without marking label CPU-dirty";
				} else if (!wait_compare_submits(cmp_before + 1)) {
					failure = "NoteHostWrite without InvalidateMemory did not invalidate cached compare";
				}
			}

			if (failure == nullptr) {
				gpu.SendCommandSync([&] {});
				const auto cmp_before = gpu.LabelCompareSubmits();
				const auto same_reg_before = buffers.RegionRegistrationEpoch(label1);
				const auto same_range_before = buffers.RangeCpuModificationEpoch(label1, 4);
				gpu.SendCommandSync([&] {
					BufferCacheTestAccess::EvictBlock(buffers, same_region_evict_peer);
				});
				if (buffers.RegionRegistrationEpoch(label1) <= same_reg_before) {
					failure = "same-region eviction did not advance label1 RegionRegistrationEpoch";
				} else if (buffers.RangeCpuModificationEpoch(label1, 4) != same_range_before ||
				           buffers.IsRegionCpuDirty(label1, 4)) {
					failure = "same-region sibling eviction unexpectedly dirtied label1 or bumped RangeCpuModificationEpoch";
				} else if (!wait_compare_submits(cmp_before + 1)) {
					failure = "same-region registration epoch bump did not invalidate cached compare";
				}
			}

			if (failure == nullptr) {
				gpu.SendCommandSync([&] {});
				const auto cmp_before = gpu.LabelCompareSubmits();
				gpu.SendCommandSync([&] {
					buffers.FillBuffer(label1, 4, TargetVal, false);
					scheduler.Flush();
				});
				if (!wait_word(done1, Done1) || gpu.LabelCompareSubmits() != cmp_before + 1) {
					failure = "same-label GPU write did not wake wait1 with one CompareWaitLabel";
				}
			}
		}
		if (failure != nullptr) {
			unblock_label(label1, TargetVal);
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label2, InitialVal);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait2_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "narrow-epoch wait2 did not submit initial CompareWaitLabel";
			} else if (!gpu.HoldSubmissions(1000)) {
				failure = "could not hold submissions for same-label CPU write";
			} else {
				buffers.InvalidateMemory(label2, 4, true);
				*reinterpret_cast<volatile uint32_t*>(label2) = TargetVal;
				gpu.ReleaseSubmissions();
				if (!wait_word(done2, Done2) || gpu.LabelCompareSubmits() != base_cmp + 1) {
					failure = "same-label CPU write did not wake wait2 cleanly";
				}
			}
			if (failure != nullptr) {
				unblock_label(label2, TargetVal);
			}
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			*reinterpret_cast<volatile uint32_t*>(label3) = InitialVal;
			gpu.SendCommandSync([&] {
				(void)buffers.ObtainRange(label3, 64, false, false);
				scheduler.Flush();
			});
			gpu.WaitForIdle();
			{
				BufferCacheTestAccess::ScopedMainQueueInFlight inflight(
				    buffers, label3, label3 + 4, scheduler.CurrentTick() + 1);
				base_cmp = gpu.LabelCompareSubmits();
				gpu.Submit(wait3_cmd);
				if (!wait_compare_submits(base_cmp + 1)) {
					failure = "narrow-epoch wait3 did not submit initial CompareWaitLabel";
				} else if (read_word(done3) != 0) {
					failure = "narrow-epoch wait3 passed before CPU write and upload";
				} else {
					bool heap_uploaded = false;
					bool clean_after_upload = false;
					bool no_deferred_after_upload = false;
					bool host_epoch_unchanged = false;
					bool range_epoch_bumped = false;
					bool gpu_dirty_preserved = false;
					gpu.SendCommandSync([&] {
						const auto host_before = BufferCacheTestAccess::HostWriteEpoch(buffers, label3);
						const auto range_before = buffers.RangeCpuModificationEpoch(label3, 4);
						buffers.InvalidateMemory(label3, 4, true);
						*reinterpret_cast<volatile uint32_t*>(label3) = TargetVal;
						buffers.UploadHeapTable(label3, 4, [&](uint64_t, std::span<const uint8_t>) {
							heap_uploaded = true;
						});
						scheduler.Flush();
						clean_after_upload = !buffers.IsRegionCpuDirty(label3, 4);
						no_deferred_after_upload = !buffers.DeferredProtectionPending(label3);
						host_epoch_unchanged = BufferCacheTestAccess::HostWriteEpoch(buffers, label3) == host_before;
						range_epoch_bumped = buffers.RangeCpuModificationEpoch(label3, 4) > range_before;
						gpu_dirty_preserved = buffers.HasGpuDirtyBytes(label3, 4);
					});
					if (!heap_uploaded || !clean_after_upload || !no_deferred_after_upload) {
						failure = "UploadHeapTable did not upload and immediately clean the CPU-dirty label page";
					} else if (!host_epoch_unchanged || !range_epoch_bumped || !gpu_dirty_preserved) {
						failure = "CPU dirty + UploadHeapTable did not advance RangeCpuModificationEpoch independently of HostWriteEpoch";
					} else if (!wait_word(done3, Done3) || gpu.LabelCompareSubmits() != base_cmp + 2) {
						failure = "CPU dirty + UploadHeapTable between polls did not invalidate cached compare and wake wait3";
					}
				}
				if (failure != nullptr) {
					unblock_label(label3, TargetVal);
				}
			}
		}

		gpu.WaitForIdle();
		gpu.SendCommandSync([&] {
			BufferCacheTestAccess::DiscardGpuWrites(buffers, raw, Mapped);
		});
		renderer.UnmapMemory(raw, Mapped);
		gpu.WaitForIdle();
		renderer.ShutdownGpu();
	}

	Require(sceKernelMunmap(raw, Mapped) == 0, "could not unmap narrow compare-wait epoch test memory");
	return failure;
}

}

extern "C" int RunKytyCrossQueueLabelOrderTest(bool buffer_write_coverage) {
	if (buffer_write_coverage) {
		return RunProbe("kyty_shim_buffer_write_coverage", ProbeBufferWriteCoverage);
	}
	return RunProbe("kyty_shim_cross_queue_label_order", [](GraphicContext& graphics) -> const char* {
		if (const auto* failure = ProbeCrossQueueLabelOrder(graphics)) return failure;
		if (const auto* failure = ProbeOcclusionDeferredWriteOrder(graphics)) return failure;
		return ProbeNarrowCompareWaitEpochs(graphics);
	});
}

extern "C" int RunKytyRendererShutdownTest() {
	return RunProbe("kyty_shim_renderer_shutdown", [](GraphicContext& graphics) -> const char* {
		if (const auto* failure = ProbeRendererShutdown(graphics)) return failure;
		if (const auto* failure = ProbeProcessRendererShutdown(graphics)) return failure;
		return ProbeProcessRendererShutdownBlockedLabel(graphics);
	});
}

extern "C" int RunKytyCpuKickTest() {
	return RunProbe("kyty_shim_cross_queue_cpu_kick", ProbeCpuKick);
}

const char* ProbeGpuOrderedReleaseMem(GraphicContext& graphics) {
	constexpr uint64_t Block = 0x10000;
	constexpr uint64_t Mapped = 2 * Block;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t FillPattern = 0xaaaa5555u;
	constexpr uint32_t OverwritePattern = 0xdeadbeefu;
	constexpr uint32_t Value32 = 0x11223344u;
	constexpr uint32_t Sentinel = 0x55667788u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest test memory");
	const auto raw = reinterpret_cast<uint64_t>(guest);
	const auto block = (raw + Block - 1) / Block * Block;
	const auto label32 = block;
	const auto label64 = block + 8;
	const auto label_overwritten = block + 32;
	const auto label_adjacent = block + 64;
	const auto label_sole = block + 0x4000;
	*reinterpret_cast<uint32_t*>(label_overwritten) = Sentinel;
	const char* failure = nullptr;
	std::string inflight_failure;

	{
		RenderContext renderer(graphics);
		Require(renderer.MapMemory(raw, Mapped), "could not register guest test memory");
		CommandProcessor producer(renderer, 0);
		CommandProcessor consumer(renderer, 0x20);
		producer.Reset();
		consumer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers = renderer.GetBufferCache();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

		uint64_t dummy = ReleaseValue;
		Require(!buffers.WriteGpuLabel(block, nullptr, sizeof(uint32_t)), "WriteGpuLabel accepted null data");
		Require(!buffers.WriteGpuLabel(block, &dummy, 0), "WriteGpuLabel accepted zero size");
		Require(!buffers.WriteGpuLabel(block, &dummy, 12), "WriteGpuLabel accepted unsupported size");
		Require(!buffers.WriteGpuLabel(block + 2, &dummy, sizeof(uint32_t)),
		        "WriteGpuLabel accepted unaligned address");
		Require(!buffers.WriteGpuLabel(0, &dummy, sizeof(uint32_t)), "WriteGpuLabel accepted null address");
		Require(!buffers.WriteGpuLabel(block, &dummy, sizeof(uint32_t)),
		        "WriteGpuLabel accepted an unowned range");

		TimelineGate gate(graphics.device);
		(void)buffers.ObtainRange(block, 64, true, true);
		buffers.FillBuffer(block, 64, FillPattern, false);
		(void)buffers.ObtainRange(label_sole, sizeof(Value32), true, true);
		buffers.FillBuffer(label_sole, sizeof(Value32), FillPattern, false);

		const auto tick_before = scheduler.CurrentTick();
		Require(buffers.IsRegionGpuModified(label_adjacent, sizeof(Value32)) &&
		            !buffers.HasGpuDirtyBytes(label_adjacent, sizeof(Value32)),
		        "the adjacent label must be on a GPU-written page with clean bytes");
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label_adjacent), Value32, 0, false);
		const auto pending_adjacent = scheduler.FindPendingLabel(label_adjacent, sizeof(Value32));
		Require(scheduler.CurrentTick() == tick_before && pending_adjacent && pending_adjacent->gpu_ordered,
		        "the adjacent label did not record a GPU-ordered write");
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label_sole), Value32, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "sole-page RELEASE_MEM drained the command buffer");
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label32), Value32, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "32-bit RELEASE_MEM drained the command buffer");
		producer.ReleaseMem(2, 0, reinterpret_cast<void*>(label64), ReleaseValue, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "64-bit RELEASE_MEM drained the command buffer");
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label_overwritten), Value32, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "overwritten RELEASE_MEM drained the command buffer");
		Require(scheduler.FindPendingLabel(label_overwritten, sizeof(Value32)).has_value(),
		        "overwritten slot did not record GPU-ordered pending label before FillBuffer");
		buffers.FillBuffer(label_overwritten, sizeof(OverwritePattern), OverwritePattern, false);
		Require(!scheduler.FindPendingLabel(label_overwritten, sizeof(OverwritePattern)).has_value(),
		        "intervening GPU write did not invalidate pending GPU-ordered label");

		const auto pending32 = scheduler.FindPendingLabel(label32, sizeof(Value32));
		const auto pending64 = scheduler.FindPendingLabel(label64, sizeof(ReleaseValue));
		Require(pending32.has_value() && pending32->value == Value32 && pending32->gpu_ordered,
		        "32-bit GPU-ordered label did not record pending metadata");
		Require(pending64.has_value() && pending64->value == ReleaseValue && pending64->gpu_ordered,
		        "64-bit GPU-ordered label did not record pending metadata");
		Require(buffers.HasGpuDirtyBytes(label32, sizeof(Value32)) &&
		            buffers.HasGpuDirtyBytes(label64, sizeof(ReleaseValue)),
		        "GPU-ordered RELEASE_MEM unexpectedly cleared dirty cache tracking");

		const auto [src_buf, src_offset] = buffers.ObtainRange(block, 68, false, false);
		Buffer download(graphics, scheduler, MemoryUsage::Download, 0,
		                vk::BufferUsageFlagBits::eTransferDst, 68);
		download.CopyFrom(scheduler.Current(), *src_buf, src_offset, 0, 68);

		SubmitInfo submission;
		submission.AddWait(gate.Handle(), ProducerSignal);
		scheduler.Flush(submission);

		constexpr uint32_t MemEqual = 0x13;
		const std::array<uint32_t, 9> wait {
		    KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0), MemEqual,
		    static_cast<uint32_t>(label64), static_cast<uint32_t>(label64 >> 32u),
		    static_cast<uint32_t>(ReleaseValue), static_cast<uint32_t>(ReleaseValue >> 32u),
		    UINT32_MAX, UINT32_MAX, 0};
		Pm4Execution waiting;
		const auto before = consumer.Process(waiting, wait);

		gate.Signal(ProducerSignal);
		WaitForTick(scheduler, tick_before);
		scheduler.WaitPriorityOperations(tick_before);

		download.Invalidate(0, 68);
		uint32_t got32 = 0;
		uint64_t got64 = 0;
		uint32_t got_tail = 0;
		uint32_t got_overwritten = 0;
		uint32_t got_adjacent = 0;
		std::memcpy(&got32, download.Mapped().data(), sizeof(got32));
		std::memcpy(&got64, download.Mapped().data() + 8, sizeof(got64));
		std::memcpy(&got_tail, download.Mapped().data() + 16, sizeof(got_tail));
		std::memcpy(&got_overwritten, download.Mapped().data() + 32, sizeof(got_overwritten));
		std::memcpy(&got_adjacent, download.Mapped().data() + 64, sizeof(got_adjacent));
		Require(got32 == Value32, "GPU buffer missed the 32-bit GPU-ordered label");
		Require(got64 == ReleaseValue, "GPU buffer missed the 64-bit GPU-ordered label");
		Require(got_tail == FillPattern, "GPU-ordered label overwrote adjacent GPU data");
		Require(got_overwritten == OverwritePattern, "GPU buffer missed the intervening GPU write over label");
		Require(got_adjacent == Value32, "GPU buffer missed the adjacent GPU-ordered label");
		uint32_t backing32 = 0;
		uint64_t backing64 = 0;
		uint32_t backing_adjacent = 0;
		uint32_t backing_sole = 0;
		uint32_t backing_overwritten = 0;
		if (!Libs::LibKernel::Memory::TryReadBacking(label32, &backing32, sizeof(backing32)) ||
		    backing32 != Value32 || buffers.HasGpuDirtyBytes(label32, sizeof(Value32))) {
			failure = "CompleteGpuLabel did not retire the 32-bit label to backing memory";
		} else if (!Libs::LibKernel::Memory::TryReadBacking(label64, &backing64, sizeof(backing64)) ||
		           backing64 != ReleaseValue || buffers.HasGpuDirtyBytes(label64, sizeof(ReleaseValue))) {
			failure = "CompleteGpuLabel did not retire the 64-bit label to backing memory";
		} else if (!Libs::LibKernel::Memory::TryReadBacking(label_adjacent, &backing_adjacent,
		                                                    sizeof(backing_adjacent)) ||
		           backing_adjacent != Value32 || buffers.HasGpuDirtyBytes(label_adjacent, sizeof(Value32))) {
			failure = "CompleteGpuLabel did not retire the adjacent label to backing memory";
		} else if (!Libs::LibKernel::Memory::TryReadBacking(label_sole, &backing_sole, sizeof(backing_sole)) ||
		           backing_sole != Value32 || buffers.HasGpuDirtyBytes(label_sole, sizeof(Value32)) ||
		           buffers.IsRegionGpuModified(label_sole, sizeof(Value32))) {
			failure = "CompleteGpuLabel did not unmark a page whose only dirty range retired";
		} else if (!buffers.HasGpuDirtyBytes(label_overwritten, sizeof(OverwritePattern)) ||
		           !Libs::LibKernel::Memory::TryReadBacking(label_overwritten, &backing_overwritten,
		                                                    sizeof(backing_overwritten)) ||
		           backing_overwritten != Sentinel) {
			failure = "CompleteGpuLabel retired a stale label after an overlapping GPU write";
		} else if (before != Pm4ProcessResult::Blocked) {
			failure = "WAIT_REG_MEM passed before the gated GPU-ordered label completed";
		} else {
			const auto after_first = consumer.Process(waiting, {});
			if (after_first != Pm4ProcessResult::Complete) {
				failure = "WAIT_REG_MEM did not complete directly from retired backing memory";
			}
		}
		BufferCacheTestAccess::DiscardGpuWrites(buffers, block, 68);
		BufferCacheTestAccess::DiscardGpuWrites(buffers, label_sole, sizeof(Value32));
		if (failure == nullptr) {
			const auto null_tick = scheduler.CurrentTick();
			{
				const BufferCacheTestAccess::ScopedMainQueueInFlight main_inflight(
				    buffers, label32, label32 + sizeof(uint32_t), null_tick);
				Require(!buffers.WriteGpuLabel(label32, &dummy, sizeof(uint32_t)),
				        "WriteGpuLabel accepted a main-queue in-flight readback without a publication");
			}
			if (graphics.readback_queue) {
				const auto inflight_block = block + 0x8000u;
				const auto pages_begin    = Common::AlignDown(inflight_block, TRACKER_PAGE_SIZE);
				const auto pages_end      = Common::AlignUp(inflight_block + 64u, TRACKER_PAGE_SIZE);
				try {
					(void)buffers.ObtainRange(inflight_block, 64, true, true);
					buffers.FillBuffer(inflight_block, 64, FillPattern, false);
					buffers.CommitWriteTicks();

					auto allow_backing = std::make_shared<std::binary_semaphore>(0);
					scheduler.DeferHostOperation([allow_backing] {
						(void)allow_backing->try_acquire_for(std::chrono::seconds(5));
					}, true);
					TimelineGate readback_gate(graphics.device);
					SubmitInfo   fill_submit;
					fill_submit.AddWait(readback_gate.Handle(), ProducerSignal);
					const auto tick_fill = scheduler.CurrentTick();
					scheduler.Flush(fill_submit);

					const auto submit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
					while (scheduler.SubmittedTick() < tick_fill &&
					       std::chrono::steady_clock::now() < submit_deadline) {
						std::this_thread::yield();
					}
					Require(scheduler.SubmittedTick() >= tick_fill,
					        "fill submission did not reach SubmittedTick");

					buffers.FillBuffer(block + 64, sizeof(OverwritePattern), OverwritePattern, false);
					const auto tick_before_label = scheduler.CurrentTick();

					BufferCacheTestAccess::ReadbackQueueRead queue_read;
					Require(BufferCacheTestAccess::StartReadbackQueueRead(
					            buffers, inflight_block, 64, pages_begin, pages_end, queue_read) &&
					            queue_read.slot != nullptr && queue_read.publication != nullptr,
					        "could not start copy-queue readback for in-flight WriteGpuLabel test");
					Require(buffers.IsRegionGpuModified(inflight_block, sizeof(Value32)),
					        "page must remain GPU-modified while copy-queue readback is in flight");

					std::binary_semaphore release_gate(0);
					struct ThreadCleanup {
						TimelineGate&          gate;
						std::binary_semaphore& release;
						std::atomic<bool>      signaled {false};
						std::thread            worker;
						std::thread            releaser;
						~ThreadCleanup() {
							if (!signaled.load(std::memory_order_acquire)) gate.Signal(ProducerSignal);
							if (releaser.joinable()) releaser.join();
							if (worker.joinable()) {
								release.release();
								worker.join();
							}
						}
					} threads {readback_gate, release_gate};

					threads.worker = std::thread([&] {
						BufferCacheTestAccess::FinishReadbackQueueRead(buffers, queue_read);
						release_gate.acquire();
						BufferCacheTestAccess::CompleteReadbackQueueRelease(
						    buffers, inflight_block, 64, pages_begin, pages_end, queue_read);
					});
					threads.releaser = std::thread([&] {
						std::this_thread::sleep_for(std::chrono::milliseconds(5));
						readback_gate.Signal(ProducerSignal);
						threads.signaled.store(true, std::memory_order_release);
					});

					producer.ReleaseMem(1, 0, reinterpret_cast<void*>(inflight_block), Value32, 0, false);
					if (threads.releaser.joinable()) threads.releaser.join();

					const auto pending_inflight = scheduler.FindPendingLabel(inflight_block, sizeof(Value32));
					Require(scheduler.CurrentTick() == tick_before_label,
					        "in-flight copy-queue readback caused WriteGpuLabel to drain the command buffer");
					Require(pending_inflight.has_value() && pending_inflight->value == Value32 &&
					            pending_inflight->gpu_ordered,
					        "in-flight copy-queue Wait did not record GPU-ordered pending label");
					Require(queue_read.publication->gpu_copied.load(std::memory_order_acquire),
					        "WriteGpuLabel returned before the in-flight publication GPU copy finished");
					Require(queue_read.publication->superseded.load(std::memory_order_acquire),
					        "WriteGpuLabel did not mark the awaited publication superseded");
					Require(!BufferCacheTestAccess::HasActiveInFlightPublication(
					            buffers, inflight_block, inflight_block + sizeof(Value32)),
					        "superseded publication was still returned as active in-flight");
					Require(!queue_read.publication->copied.load(std::memory_order_acquire),
					        "WriteGpuLabel waited for backing publication after the readback GPU copy");
					allow_backing->release();
					queue_read.publication->copied.wait(false, std::memory_order_acquire);
					uint32_t backing_before = 0;
					Require(Libs::LibKernel::Memory::TryReadBacking(inflight_block, &backing_before,
					                                                sizeof(backing_before)) &&
					            backing_before == FillPattern,
					        "in-flight readback did not publish pre-label FillPattern before WriteGpuLabel");

					release_gate.release();
					if (threads.worker.joinable()) threads.worker.join();

					Require(buffers.IsRegionGpuModified(inflight_block, sizeof(Value32)) &&
					            buffers.HasGpuDirtyBytes(inflight_block, sizeof(Value32)),
					        "delayed CompleteReadbackQueueRelease cleared the new GPU-ordered label tracking");

					const auto [verify_buf, verify_offset] = buffers.ObtainRange(inflight_block, 8, false, false);
					Buffer verify_download(graphics, scheduler, MemoryUsage::Download, 0,
					                       vk::BufferUsageFlagBits::eTransferDst, 8);
					verify_download.CopyFrom(scheduler.Current(), *verify_buf, verify_offset, 0, 8);
					SubmitInfo verify_submit;
					scheduler.Flush(verify_submit);
					WaitForTick(scheduler, tick_before_label);
					verify_download.Invalidate(0, 8);
					uint32_t word0 = 0;
					uint32_t word1 = 0;
					std::memcpy(&word0, verify_download.Mapped().data(), sizeof(word0));
					std::memcpy(&word1, verify_download.Mapped().data() + 4, sizeof(word1));
					Require(word0 == Value32 && word1 == FillPattern,
					        "GPU buffer after in-flight readback wait missed Value32 or clobbered FillPattern");
				} catch (const std::exception& error) {
					inflight_failure = error.what();
					failure          = inflight_failure.c_str();
				}
				BufferCacheTestAccess::DiscardGpuWrites(buffers, block, Block);
			}
		}
		if (failure == nullptr) {
			try {
				scheduler.Finish();
				{
					std::binary_semaphore prio_started(0);
					std::binary_semaphore prio_release(0);
					std::atomic<bool>     prio_done {false};
					std::atomic<bool>     regular_done {false};
					struct PopCleanup {
						std::binary_semaphore& release;
						CommandScheduler&      scheduler;
						std::atomic<bool>      released {false};
						std::thread            unblocker;
						~PopCleanup() {
							if (!released.exchange(true, std::memory_order_acq_rel)) {
								release.release();
							}
							if (unblocker.joinable()) unblocker.join();
							scheduler.Finish();
						}
					} pop_cleanup {prio_release, scheduler};

					const auto pop_tick = scheduler.CurrentTick();
					scheduler.DeferHostOperation(
					    [&] {
						    prio_started.release();
						    (void)prio_release.try_acquire_for(std::chrono::seconds(5));
						    prio_done.store(true, std::memory_order_release);
					    },
					    true);
					scheduler.DeferHostOperation(
					    [&] { regular_done.store(true, std::memory_order_release); }, false);
					scheduler.Flush();
					scheduler.Wait(pop_tick);
					Require(prio_started.try_acquire_for(std::chrono::seconds(5)),
					        "priority operation did not start");

					scheduler.PopPendingOperations();
					Require(!prio_done.load(std::memory_order_acquire),
					        "PopPendingOperations(false) blocked until the active priority operation completed");
					Require(!regular_done.load(std::memory_order_acquire),
					        "PopPendingOperations(false) ran a regular operation ahead of an active priority operation");

					pop_cleanup.unblocker = std::thread([&] {
						std::this_thread::sleep_for(std::chrono::milliseconds(10));
						if (!pop_cleanup.released.exchange(true, std::memory_order_acq_rel)) {
							prio_release.release();
						}
					});
					scheduler.PopPendingOperations(true);
					if (pop_cleanup.unblocker.joinable()) pop_cleanup.unblocker.join();
					Require(prio_done.load(std::memory_order_acquire) &&
					            regular_done.load(std::memory_order_acquire),
					        "PopPendingOperations(true) did not wait for the priority op and drain regular ops");
				}
				{
					std::vector<uint32_t> order;
					order.reserve(4);
					const auto batch_tick = scheduler.CurrentTick();
					for (uint32_t i = 1; i <= 4; ++i) {
						scheduler.DeferHostOperation([&order, i] { order.push_back(i); }, true);
					}
					scheduler.Flush();
					scheduler.WaitPriorityOperations(batch_tick);
					Require(order.size() == 4 && order[0] == 1 && order[1] == 2 && order[2] == 3 &&
					            order[3] == 4,
					        "PriorityOperationsThread did not execute same-tick priority ops in FIFO order");
				}
				{
					std::binary_semaphore t1_started(0);
					std::binary_semaphore t1_release(0);
					std::binary_semaphore t2_release(0);
					std::atomic<bool>     t1_done {false};
					std::atomic<bool>     t2_done {false};
					struct CrossTickCleanup {
						std::binary_semaphore& r1;
						std::binary_semaphore& r2;
						CommandScheduler&      scheduler;
						std::atomic<bool>      released1 {false};
						std::atomic<bool>      released2 {false};
						std::thread            t1_unblocker;
						~CrossTickCleanup() {
							if (!released1.exchange(true, std::memory_order_acq_rel)) r1.release();
							if (!released2.exchange(true, std::memory_order_acq_rel)) r2.release();
							if (t1_unblocker.joinable()) t1_unblocker.join();
							scheduler.Finish();
						}
					} cross_cleanup {t1_release, t2_release, scheduler};

					const auto t1 = scheduler.CurrentTick();
					scheduler.DeferHostOperation(
					    [&] {
						    t1_started.release();
						    (void)t1_release.try_acquire_for(std::chrono::seconds(5));
						    t1_done.store(true, std::memory_order_release);
					    },
					    true);
					scheduler.Flush();
					const auto t2 = scheduler.CurrentTick();
					Require(t2 > t1, "Flush did not advance scheduler tick between T1 and T2");
					scheduler.DeferHostOperation(
					    [&] {
						    (void)t2_release.try_acquire_for(std::chrono::seconds(5));
						    t2_done.store(true, std::memory_order_release);
					    },
					    true);
					scheduler.Flush();
					scheduler.Wait(t2);
					Require(t1_started.try_acquire_for(std::chrono::seconds(5)),
					        "T1 priority operation did not start");

					cross_cleanup.t1_unblocker = std::thread([&] {
						std::this_thread::sleep_for(std::chrono::milliseconds(10));
						if (!cross_cleanup.released1.exchange(true, std::memory_order_acq_rel)) {
							t1_release.release();
						}
					});
					scheduler.WaitPriorityOperations(t1);
					if (cross_cleanup.t1_unblocker.joinable()) cross_cleanup.t1_unblocker.join();
					Require(t1_done.load(std::memory_order_acquire),
					        "WaitPriorityOperations(T1) returned before T1 completed");
					Require(!t2_done.load(std::memory_order_acquire),
					        "T2 priority operation completed before its gate was released");

					if (!cross_cleanup.released2.exchange(true, std::memory_order_acq_rel)) {
						t2_release.release();
					}
					scheduler.WaitPriorityOperations(t2);
					Require(t2_done.load(std::memory_order_acquire),
					        "WaitPriorityOperations(T2) did not complete after releasing T2");
				}
			} catch (const std::exception& error) {
				inflight_failure = error.what();
				failure          = inflight_failure.c_str();
			}
		}
		if (failure == nullptr) {
			const auto contended_label = block + 0xC000u;
			*reinterpret_cast<volatile uint32_t*>(contended_label) = Sentinel;
			(void)buffers.ObtainRange(contended_label, sizeof(Value32), true, true);
			buffers.FillBuffer(contended_label, sizeof(Value32), FillPattern, false);
			BufferCache::GpuLabelToken contended_token {};
			Require(buffers.WriteGpuLabel(contended_label, &Value32, sizeof(Value32), &contended_token),
			        "WriteGpuLabel failed for contended unmap-lock regression test");
			const auto tick_contended = scheduler.CurrentTick();
			scheduler.Flush();
			WaitForTick(scheduler, tick_contended);
			Require(BufferCacheTestAccess::HasPendingGpuLabel(buffers, contended_token.seq),
			        "contended label token was not tracked as pending before CompleteGpuLabel");

			std::binary_semaphore locked {0};
			std::binary_semaphore release_holder {0};
			std::binary_semaphore completed_signal {0};
			std::thread holder([&] {
				auto exclusive_mapped = BufferCacheTestAccess::LockMappedRangesExclusive(renderer);
				locked.release();
				release_holder.acquire();
			});
			locked.acquire();

			std::thread completer([&] {
				buffers.CompleteGpuLabel(contended_token);
				completed_signal.release();
			});
			const bool did_not_block = completed_signal.try_acquire_for(std::chrono::seconds(2));
			bool pending_after = true;
			bool still_dirty = false;
			uint32_t backing_while_locked = 0;
			bool backing_untouched = false;
			if (did_not_block) {
				pending_after = BufferCacheTestAccess::HasPendingGpuLabel(buffers, contended_token.seq);
				still_dirty = buffers.HasGpuDirtyBytes(contended_label, sizeof(Value32)) &&
				              buffers.IsRegionGpuModified(contended_label, sizeof(Value32));
				backing_untouched =
				    Libs::LibKernel::Memory::TryReadBacking(contended_label, &backing_while_locked,
				                                            sizeof(backing_while_locked)) &&
				    backing_while_locked == Sentinel;
			}
			release_holder.release();
			holder.join();
			completer.join();

			if (!did_not_block) {
				failure = "CompleteGpuLabel blocked while mapped_ranges_mutex was held exclusively";
			} else if (pending_after) {
				failure = "CompleteGpuLabel leaked pending label entry when mapped_ranges_mutex was held";
			} else if (!still_dirty) {
				failure = "CompleteGpuLabel cleared GPU-modified tracking without retiring to backing memory";
			} else if (!backing_untouched) {
				failure = "CompleteGpuLabel wrote to backing memory while mapped_ranges_mutex was held exclusively";
			} else {
				const auto [verify_buf, verify_offset] = buffers.ObtainRange(contended_label, sizeof(Value32), false, false);
				Buffer verify_download(graphics, scheduler, MemoryUsage::Download, 0,
				                       vk::BufferUsageFlagBits::eTransferDst, sizeof(Value32));
				verify_download.CopyFrom(scheduler.Current(), *verify_buf, verify_offset, 0, sizeof(Value32));
				const auto tick_verify = scheduler.CurrentTick();
				scheduler.Flush();
				WaitForTick(scheduler, tick_verify);
				verify_download.Invalidate(0, sizeof(Value32));
				uint32_t readback_val = 0;
				std::memcpy(&readback_val, verify_download.Mapped().data(), sizeof(readback_val));
				if (readback_val != Value32) {
					failure = "GPU buffer did not retain the GPU-written label after deferred CompleteGpuLabel";
				}
			}
			BufferCacheTestAccess::DiscardGpuWrites(buffers, contended_label, sizeof(Value32));
		}
		if (failure == nullptr) {
			const auto settle_label = block + 0xE000u;
			(void)buffers.ObtainRange(settle_label, sizeof(Value32), true, true);
			buffers.FillBuffer(settle_label, sizeof(Value32), FillPattern, false);
			const auto tick_settle = scheduler.CurrentTick();
			scheduler.Flush();
			WaitForTick(scheduler, tick_settle);
			auto publication = std::make_shared<ReadbackPublication::Request>(
			    Common::AlignDown(settle_label, TRACKER_PAGE_SIZE),
			    Common::AlignUp(settle_label + sizeof(Value32), TRACKER_PAGE_SIZE));
			const BufferCacheTestAccess::ScopedCopyQueueInFlight copy_inflight(
			    buffers, settle_label, settle_label + sizeof(Value32), tick_settle, publication);
			{
				const BufferCacheTestAccess::ScopedMainQueueInFlight main_inflight(
				    buffers, settle_label, settle_label + sizeof(Value32), tick_settle);
				Require(!buffers.WriteGpuLabel(settle_label, &Value32, sizeof(Value32)),
				        "WriteGpuLabel accepted a label behind a finished main-queue readback");
				Require(buffers.SettleInFlightReadbacks(settle_label, sizeof(Value32)),
				        "SettleInFlightReadbacks did not settle a finished main-queue readback");
				Require(BufferCacheTestAccess::HasActiveInFlightPublication(buffers, settle_label,
				                                                            settle_label + sizeof(Value32)),
				        "SettleInFlightReadbacks dropped a copy-queue readback that was not copied yet");
			}
			publication->gpu_copied.store(true, std::memory_order_release);
			publication->gpu_copied.notify_all();
			publication->copied.store(true, std::memory_order_release);
			publication->copied.notify_all();
			Require(buffers.WriteGpuLabel(settle_label, &Value32, sizeof(Value32)),
			        "WriteGpuLabel refused the label after its main-queue readback settled");
			Require(publication->superseded.load(std::memory_order_acquire),
			        "WriteGpuLabel did not supersede the copy-queue readback after settling");
			const auto tick_settled_label = scheduler.CurrentTick();
			scheduler.Flush();
			WaitForTick(scheduler, tick_settled_label);
			BufferCacheTestAccess::DiscardGpuWrites(buffers, settle_label, sizeof(Value32));
		}
		scheduler.Finish();
		renderer.UnmapMemory(raw, Mapped);
	}

	Require(sceKernelMunmap(raw, Mapped) == 0, "could not unmap the guest test memory");
	return failure;
}

extern "C" int RunKytyGpuOrderedReleaseMemTest() {
	return RunProbe("kyty_shim_gpu_ordered_release_mem", ProbeGpuOrderedReleaseMem);
}

extern "C" int RunKytyGuestCpuReadTest() {
	return RunProbe("kyty_shim_cross_queue_label_guest_cpu_read", ProbeGuestCpuRead);
}

namespace {

const char* ProbeShaderWaitPoll(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint64_t RegionSize = 0x400000;
	constexpr uint64_t Mapped = 3 * RegionSize;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t InitialVal = 0x11111111u;
	constexpr uint32_t Target1 = 0x42420001u;
	constexpr uint32_t UnrelatedVal = 0x42420099u;
	constexpr uint32_t Done1 = 0xCAFE0001u;
	constexpr uint32_t Target2 = 0x42420002u;
	constexpr uint32_t Done2 = 0xCAFE0002u;
	constexpr uint32_t Target3Hi = 0x42420003u;
	constexpr uint32_t Done3 = 0xCAFE0003u;

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest test memory");
	std::memset(guest, 0, Mapped);
	const auto raw = reinterpret_cast<uint64_t>(guest);
	const auto region0 = (raw + RegionSize - 1u) & ~(RegionSize - 1u);
	const auto region1 = region0 + RegionSize;
	const auto code_target1 = region0 + 0 * Page;
	const auto code_unrelated = region0 + 1 * Page;
	const auto buf1 = region0 + 2 * Page;
	const auto buf2 = region0 + 4 * Page;
	const auto buf3 = region0 + 5 * Page;
	const auto buf4 = region0 + 6 * Page;
	const auto buf5 = region0 + 7 * Page;
	const auto buf6 = region0 + 8 * Page;
	const auto buf_q = region0 + 9 * Page;
	const auto buf_u = region1;
	const auto ctrl = region1 + Page;

	const auto label1 = buf1 + 4;
	const auto unrelated = buf_u + 4;
	const auto label2 = buf2 + 4;
	const auto label3 = buf3 + 8;
	const auto label4 = buf4 + 8;
	const auto label5 = buf5 + 8;
	const auto label6 = buf6 + 4;
	const auto label_q = buf_q + 4;

	const auto done1_addr = ctrl + 0x00;
	const auto q1_done_addr = ctrl + 0x10;
	const auto done2_addr = ctrl + 0x20;
	const auto done3_addr = ctrl + 0x30;
	const auto done4_addr = ctrl + 0x40;
	const auto done5_addr = ctrl + 0x50;
	const auto done6_addr = ctrl + 0x60;
	const auto done_q_addr = ctrl + 0x70;
	const auto blocker_addr = ctrl + 0x80;

	const auto* done1 = reinterpret_cast<volatile uint32_t*>(done1_addr);
	const auto* q1_done = reinterpret_cast<volatile uint32_t*>(q1_done_addr);
	const auto* done2 = reinterpret_cast<volatile uint32_t*>(done2_addr);
	const auto* done3 = reinterpret_cast<volatile uint32_t*>(done3_addr);
	const auto* done4 = reinterpret_cast<volatile uint32_t*>(done4_addr);
	const auto* done5 = reinterpret_cast<volatile uint32_t*>(done5_addr);
	const auto* done6 = reinterpret_cast<volatile uint32_t*>(done6_addr);
	const auto* done_q = reinterpret_cast<volatile uint32_t*>(done_q_addr);
	auto*       blocker = reinterpret_cast<volatile uint32_t*>(blocker_addr);

	const std::array ShaderTarget1 {
	    0x7e0002ffu, Target1,
	    0xe0700004u, 0x80000000u,
	    0xbf810000u,
	};
	const std::array ShaderUnrelated {
	    0x7e0002ffu, UnrelatedVal,
	    0xe0700004u, 0x80000000u,
	    0xbf810000u,
	};
	std::memcpy(reinterpret_cast<void*>(code_target1), ShaderTarget1.data(), sizeof(ShaderTarget1));
	std::memcpy(reinterpret_cast<void*>(code_unrelated), ShaderUnrelated.data(), sizeof(ShaderUnrelated));
	ShaderMapUserData(code_target1, {.type = Prospero::ShaderBinaryType::kCs,
	                                 .code_size_bytes = static_cast<uint32_t>(sizeof(ShaderTarget1))});
	ShaderMapUserData(code_unrelated, {.type = Prospero::ShaderBinaryType::kCs,
	                                   .code_size_bytes = static_cast<uint32_t>(sizeof(ShaderUnrelated))});

	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	constexpr uint32_t Format32UInt = 20;
	constexpr uint32_t Control = (0x01016facu & ~(0x7fu << 12u)) | (Format32UInt << 12u) | (3u << 28u);
	constexpr uint32_t MemEqual = 0x13;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers = renderer.GetBufferCache();
		const auto read_word = [&](const volatile uint32_t* ptr) {
			std::optional<uint32_t> value;
			const auto address = reinterpret_cast<uint64_t>(ptr);
			gpu.SendUrgentCommandSync([&] {
				if (!scheduler.HasPendingGuestOperations(address, sizeof(*ptr)) &&
				    buffers.NoGpuBytesNow(address, sizeof(*ptr))) {
					value = static_cast<uint32_t>(*ptr);
				}
			}, false);
			return value;
		};
		const auto wait_word = [&](const volatile uint32_t* ptr, uint32_t expected) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			for (;;) {
				if (read_word(ptr) == expected) return true;
				if (std::chrono::steady_clock::now() >= deadline) return false;
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
		};
		const auto wait_compare_submits = [&](uint64_t target) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			while (gpu.LabelCompareSubmits() < target && std::chrono::steady_clock::now() < deadline) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			return gpu.LabelCompareSubmits() >= target;
		};

		const std::array<uint32_t, 1> init_nop {0x80000000u};
		gpu.Submit(init_nop);
		gpu.WaitForIdle();

		const auto mark_dirty = [&](uint64_t addr, uint32_t value, uint64_t dirty_bytes = 64) {
			gpu.SendCommandSync([&] {
				(void)buffers.ObtainRange(addr, dirty_bytes, true, true);
				buffers.FillBuffer(addr, 4, value, false);
				scheduler.Flush();
			});
		};
		const auto unblock_label = [&](uint64_t addr, uint64_t value, uint32_t bytes) {
			buffers.InvalidateMemory(addr, bytes, true);
			std::memcpy(reinterpret_cast<void*>(addr), &value, bytes);
		};

		const std::array<uint32_t, 12> wait1_cmd {
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label1), high(label1), Target1, UINT32_MAX, 0,
		    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done1_addr), high(done1_addr), Done1,
		};
		const std::array<uint32_t, 34> unrelated_cmd {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code_unrelated >> 8u),
		    static_cast<uint32_t>(code_unrelated >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (4u << 1u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 1u, 1u, 1u,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, low(buf_u),
		    static_cast<uint32_t>((buf_u >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1u, 1u, 1u, 0x41,
		    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
		    low(q1_done_addr), high(q1_done_addr), 1u, 0, 0,
		};
		const std::array<uint32_t, 26> target1_cmd {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code_target1 >> 8u),
		    static_cast<uint32_t>(code_target1 >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (4u << 1u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 1u, 1u, 1u,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, low(buf1),
		    static_cast<uint32_t>((buf1 >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1u, 1u, 1u, 0x41,
		};
		const std::array<uint32_t, 12> wait2_cmd {
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label2), high(label2), Target2, UINT32_MAX, 0,
		    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done2_addr), high(done2_addr), Done2,
		};
		const uint64_t target3_64 = (uint64_t {Target3Hi} << 32u) | InitialVal;
		const auto make_wait64 = [&](uint64_t lbl, uint64_t daddr) {
			return std::array<uint32_t, 14> {
			    KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0), MemEqual, low(lbl), high(lbl),
			    static_cast<uint32_t>(target3_64), static_cast<uint32_t>(target3_64 >> 32u),
			    UINT32_MAX, UINT32_MAX, 0,
			    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(daddr), high(daddr), Done3,
			};
		};
		const auto wait3_cmd = make_wait64(label3, done3_addr);
		const auto wait4_cmd = make_wait64(label4, done4_addr);
		const auto wait5_cmd = make_wait64(label5, done5_addr);
		const std::array<uint32_t, 12> wait6_cmd {
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label6), high(label6), Target1, UINT32_MAX, 0,
		    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done6_addr), high(done6_addr), Done1,
		};
		const std::array<uint32_t, 7> blocker_cmd {
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(blocker_addr), high(blocker_addr), 1u, UINT32_MAX, 0,
		};
		const std::array<uint32_t, 26> target_q_cmd {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code_target1 >> 8u),
		    static_cast<uint32_t>(code_target1 >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (4u << 1u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 1u, 1u, 1u,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, low(buf_q),
		    static_cast<uint32_t>((buf_q >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1u, 1u, 1u, 0x41,
		};
		const std::array<uint32_t, 12> wait_q_cmd {
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), MemEqual, low(label_q), high(label_q), Target1, UINT32_MAX, 0,
		    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(done_q_addr), high(done_q_addr), Done1,
		};

		const std::array<uint32_t, 34> warm_target1_cmd {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code_target1 >> 8u),
		    static_cast<uint32_t>(code_target1 >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (4u << 1u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 1u, 1u, 1u,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, low(buf_u),
		    static_cast<uint32_t>((buf_u >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1u, 1u, 1u, 0x41,
		    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
		    low(q1_done_addr), high(q1_done_addr), Done1, 0, 0,
		};

		gpu.SubmitCompute(0x20, warm_target1_cmd);
		if (!wait_word(q1_done, Done1)) {
			failure = "warmup target1 shader dispatch did not complete";
		} else {
			gpu.WaitForIdle();
			buffers.InvalidateMemory(q1_done_addr, sizeof(uint32_t), true);
			buffers.InvalidateMemory(buf_u, Page, true);
			*reinterpret_cast<volatile uint32_t*>(q1_done_addr) = 0u;
		}

		uint64_t idle_compares_out = 0;
		uint64_t unrelated_delta_out = 0;
		uint64_t base_cmp = 0;
		if (failure == nullptr) {
			mark_dirty(unrelated, InitialVal);
			mark_dirty(label1, InitialVal);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait1_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "idle shader wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				const auto idle_compares = gpu.LabelCompareSubmits() - base_cmp;
				idle_compares_out = idle_compares;
				if (read_word(done1) != 0) {
					failure = "idle shader wait unexpectedly passed";
				} else if (idle_compares != 1) {
					std::fprintf(stderr, "idle shader wait compares=%llu\n",
					             static_cast<unsigned long long>(idle_compares));
					failure = "idle shader wait re-submitted CompareWaitLabel during backoff";
				}
			}
		}

		if (failure == nullptr) {
			const auto before_q1 = gpu.LabelCompareSubmits();
			gpu.SubmitCompute(0x20, unrelated_cmd);
			if (!wait_word(q1_done, 1)) {
				failure = "unrelated compute-queue work did not complete";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(15));
				const auto delta_compares = gpu.LabelCompareSubmits() - before_q1;
				unrelated_delta_out = delta_compares;
				if (read_word(done1) != 0) {
					failure = "unrelated compute-queue write unblocked queue 0 wait";
				} else if (delta_compares != 0) {
					std::fprintf(stderr, "unrelated delta_compares=%llu\n",
					             static_cast<unsigned long long>(delta_compares));
					failure = "unrelated compute-queue write re-triggered CompareWaitLabel";
				}
			}
		}

		if (failure == nullptr) {
			const auto         before_cmd = gpu.LabelCompareSubmits();
			std::atomic<bool>  host_cmd_ran {false};
			gpu.SendCommand([&] { host_cmd_ran.store(true, std::memory_order_release); });
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			while (!host_cmd_ran.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
			if (!host_cmd_ran.load(std::memory_order_acquire) || read_word(done1) != 0 ||
			    gpu.LabelCompareSubmits() != before_cmd) {
				failure = "queued host command re-triggered CompareWaitLabel on unchanged label";
			}
		}

		if (failure == nullptr) {
			const auto before_wake = gpu.LabelCompareSubmits();
			const auto wake_start  = std::chrono::steady_clock::now();
			gpu.SubmitCompute(0x20, target1_cmd);
			if (!wait_word(done1, Done1)) {
				failure = "cross-queue shader write did not wake blocked CompareWaitLabel wait";
			} else {
				const auto wake_us = std::chrono::duration_cast<std::chrono::microseconds>(
				    std::chrono::steady_clock::now() - wake_start).count();
				const auto wake_compares = gpu.LabelCompareSubmits() - before_wake;
				if (wake_compares != 1) {
					std::fprintf(stderr, "wake_compares=%llu\n", static_cast<unsigned long long>(wake_compares));
					failure = "cross-queue shader wake submitted unexpected CompareWaitLabel count";
				} else {
					std::printf("kyty_shim_shader_wait_poll: idle_compares=%llu unrelated_delta_compares=%llu "
					            "wake_us=%lld wake_compares=1\n",
					            static_cast<unsigned long long>(idle_compares_out),
					            static_cast<unsigned long long>(unrelated_delta_out),
					            static_cast<long long>(wake_us));
				}
			}
		}
		if (failure != nullptr) {
			unblock_label(label1, Target1, 4);
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label_q, InitialVal);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.SubmitCompute(0x20, blocker_cmd);
			gpu.SubmitCompute(0x20, target_q_cmd);
			gpu.Submit(wait_q_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "queued-command wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done_q) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "queued-command wait passed early or spun while compute write was queued";
				}
			}
			Require(gpu.HoldSubmissions(1000), "could not hold submissions for the queued wait release");
			*blocker = 1u;
			gpu.ReleaseSubmissions();
			if (failure == nullptr && (!wait_word(done_q, Done1) || gpu.LabelCompareSubmits() - base_cmp != 2)) {
				failure = "already-queued compute write did not wake wait cleanly";
			}
			if (failure != nullptr) {
				unblock_label(label_q, Target1, 4);
			}
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label2, InitialVal);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait2_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "host-write shader wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done2) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "host-write shader wait passed early or spun before invalidation";
				} else if (!gpu.HoldSubmissions(1000)) {
					failure = "could not hold submissions for the host write";
				} else {
					buffers.InvalidateMemory(label2, 4, true);
					*reinterpret_cast<volatile uint32_t*>(label2) = Target2;
					gpu.ReleaseSubmissions();
					if (!wait_word(done2, Done2) || gpu.LabelCompareSubmits() - base_cmp != 1) {
						failure = "host invalidation and CPU write did not wake wait without extra compare";
					}
				}
			}
			if (failure != nullptr) {
				unblock_label(label2, Target2, 4);
			}
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label3, InitialVal, 4);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait3_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "cpu-upper-word 64-bit wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done3) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "cpu-upper-word 64-bit wait passed early or spun";
				} else {
					if (!gpu.HoldSubmissions(1000)) {
						failure = "could not hold submissions for cpu-upper-word write";
					} else {
						buffers.InvalidateMemory(label3 + 4, 4, true);
						*reinterpret_cast<volatile uint32_t*>(label3 + 4) = Target3Hi;
						gpu.ReleaseSubmissions();
						const bool woken3 = wait_word(done3, Done3);
						const auto cmp3 = gpu.LabelCompareSubmits() - base_cmp;
						if (!woken3 || cmp3 != 1) {
							std::fprintf(stderr, "label3 done=0x%x compares=%llu\n", read_word(done3).value_or(UINT32_MAX),
							             static_cast<unsigned long long>(cmp3));
							failure = "cpu partial upper-word write did not wake 64-bit shader-byte wait";
						}
					}
				}
			}
			if (failure != nullptr) {
				unblock_label(label3, target3_64, 8);
			}
		}
		gpu.WaitForIdle();

		uint64_t replayed_compares = 0;
		if (failure == nullptr && gpu.Pipelined()) {
			mark_dirty(label4, InitialVal, 4);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait4_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "replayed-write 64-bit wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done4) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "replayed-write 64-bit wait passed early or spun";
				} else {
					Libs::LibKernel::Memory::WriteBacking(label4 + 4, &Target3Hi, sizeof(Target3Hi));
					renderer.PublishReplayedWrite(label4 + 4, sizeof(Target3Hi));
					const bool woken4 = wait_word(done4, Done3);
					const auto cmp4 = gpu.LabelCompareSubmits() - base_cmp;
					replayed_compares = cmp4;
					if (!woken4 || (cmp4 != 1 && cmp4 != 2)) {
						std::fprintf(stderr, "label4 done=0x%x compares=%llu\n", read_word(done4).value_or(UINT32_MAX),
						             static_cast<unsigned long long>(cmp4));
						failure = "replayed upper-word write did not wake 64-bit shader-byte wait";
					}
				}
			}
			if (failure != nullptr) {
				unblock_label(label4, target3_64, 8);
			}
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label5, InitialVal, 4);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait5_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "fill-buffer 64-bit wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done5) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "fill-buffer 64-bit wait passed early or spun";
				} else {
					gpu.SendCommand([&] {
						(void)buffers.ObtainRange(label5 + 4, 4, true, true);
						buffers.FillBuffer(label5 + 4, 4, Target3Hi, false);
						scheduler.Flush();
					});
					const bool woken5 = wait_word(done5, Done3);
					const auto cmp5 = gpu.LabelCompareSubmits() - base_cmp;
					if (!woken5 || cmp5 != 2) {
						std::fprintf(stderr, "label5 done=0x%x compares=%llu\n", read_word(done5).value_or(UINT32_MAX),
						             static_cast<unsigned long long>(cmp5));
						failure = "FillBuffer partial upper-word write did not wake 64-bit shader-byte wait";
					}
				}
			}
			if (failure != nullptr) {
				unblock_label(label5, target3_64, 8);
			}
		}
		gpu.WaitForIdle();

		if (failure == nullptr) {
			mark_dirty(label6, InitialVal);
			base_cmp = gpu.LabelCompareSubmits();
			gpu.Submit(wait6_cmd);
			if (!wait_compare_submits(base_cmp + 1)) {
				failure = "bda-epoch wait did not submit initial CompareWaitLabel";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(40));
				if (read_word(done6) != 0 || gpu.LabelCompareSubmits() - base_cmp != 1) {
					failure = "bda-epoch wait passed early or spun";
				} else {
					gpu.SendCommand([&] {
						const auto [buf, off] = buffers.ObtainRange(label6, 4, false);
						scheduler.Current().Handle().fillBuffer(buf->Handle(), off, 4, Target1);
						buffers.NoteDeviceAddressUse();
						scheduler.Flush();
					});
					const bool woken6 = wait_word(done6, Done1);
					const auto cmp6 = gpu.LabelCompareSubmits() - base_cmp;
					if (!woken6 || cmp6 != 2) {
						std::fprintf(stderr, "label6 done=0x%x compares=%llu\n", read_word(done6).value_or(UINT32_MAX),
						             static_cast<unsigned long long>(cmp6));
						failure = "NoteDeviceAddressUse write did not wake shader-byte wait";
					} else {
						std::printf("kyty_shim_shader_wait_poll: replayed_compares=%llu\n",
						            static_cast<unsigned long long>(replayed_compares));
					}
				}
			}
			if (failure != nullptr) {
				unblock_label(label6, Target1, 4);
			}
		}

		gpu.WaitForIdle();
		gpu.SendCommandSync([&] {
			BufferCacheTestAccess::DiscardGpuWrites(buffers, raw, Mapped);
		});
		renderer.UnmapMemory(raw, Mapped);
		gpu.WaitForIdle();
		renderer.ShutdownGpu();
	}

	Require(sceKernelMunmap(raw, Mapped) == 0, "could not unmap shader-wait test memory");
	return failure;
}

}

extern "C" int RunKytyShaderWaitPollTest() {
	return RunProbe("kyty_shim_shader_wait_poll", ProbeShaderWaitPoll);
}
