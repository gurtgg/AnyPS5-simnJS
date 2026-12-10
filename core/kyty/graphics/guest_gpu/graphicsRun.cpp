#include "graphics/guest_gpu/graphicsRun.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#if defined(ANYPS5_KYTY)
#include "common/fallback.h"
#include "common/frameProfile.h"
#include "common/runtimeSwitches.h"
#endif
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/command_processor/submitScan.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/labelOrder.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/guest_gpu/psrShaders.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/host_gpu/renderer/urgentWait.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/agc.h"
#include "libs/errno.h"

#include <fmt/ranges.h>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <optional>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <thread>
#include <utility>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics {

static thread_local CommandProcessor* g_current_processor = nullptr;
static thread_local Pm4Execution*     g_current_execution = nullptr;
static thread_local bool              g_gpu_thread        = false;
static thread_local bool              g_cp_thread         = false;
static thread_local GuestGpu*         g_gpu_state         = nullptr;
static std::atomic<uint32_t>          g_deferred_labels {0};

#if defined(ANYPS5_KYTY)
namespace {
bool HasPendingLabel(CommandScheduler& scheduler, uint64_t address, uint64_t size);
void SettlePendingLabels(CommandScheduler& scheduler, uint64_t address, uint64_t size);
}
#endif


constexpr size_t OperationQueueSize = 4096;
constexpr size_t ResolvedQueueSize = 256;
constexpr uint32_t ExternalLabelPollUs = 1000;

static bool TableContinueEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_XPR");
		return value == nullptr || value[0] == 0 || value[0] == '2';
	}();
	return enabled;
}

static bool IsDrawOperation(GpuOperationKind kind) {
	return kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	       kind == GpuOperationKind::DrawIndirect;
}

static void CopyFromGuest(void* destination, const volatile void* source, size_t size) {
	auto*      out     = static_cast<uint8_t*>(destination);
	const auto address = reinterpret_cast<uint64_t>(source);
	if ((address & 7u) == 0 && (size & 7u) == 0) {
		const auto* words = static_cast<const volatile uint64_t*>(source);
		for (size_t i = 0; i < size / 8u; i++) {
			const uint64_t word = words[i];
			std::memcpy(out + i * 8u, &word, 8u);
		}
		return;
	}
	if ((address & 3u) == 0 && (size & 3u) == 0) {
		const auto* words = static_cast<const volatile uint32_t*>(source);
		for (size_t i = 0; i < size / 4u; i++) {
			const uint32_t word = words[i];
			std::memcpy(out + i * 4u, &word, 4u);
		}
		return;
	}
	const auto* bytes = static_cast<const volatile uint8_t*>(source);
	for (size_t i = 0; i < size; i++) {
		out[i] = bytes[i];
	}
}

namespace {
constexpr size_t SubmitScanEnds = static_cast<size_t>(SubmitScanEnd::Error) + 1;
}

struct GuestGpu::SubmitAhead {
	struct Request {
		HW::Shader                   shaders;
		std::unique_ptr<HW::Context> context;
		HW::UserConfig               user_config;
		ShaderIndirectOffsets        offsets;
		SubmitScanDispatch           dispatch;
		bool                         draw          = false;
		bool                         indirect_draw = false;
		bool                         async_compute = false;
	};
	struct Queue {
		std::mutex                                         mutex;
		std::unique_ptr<CommandProcessor>                  shadow;
		std::unique_ptr<std::array<uint64_t, 8192>>        seen;
		std::unordered_map<uint64_t, bool>                 psr;
	};
	static constexpr size_t MaxRequests = 512;
	static constexpr size_t MaxPsrAddresses = 4096;

	std::array<Queue, QueueCount> queues;
	std::mutex                    mutex;
	std::condition_variable_any   ready;
	std::deque<Request>           requests;
	bool                          stopped = false;
	bool                          finished = false;
	std::jthread                  thread;

	std::atomic<uint64_t>                            submissions {0}, draws {0}, dispatches {0};
	std::atomic<uint64_t>                            sent_draws {0}, sent_dispatches {0}, seen_before {0};
	std::atomic<uint64_t>                            full {0}, library {0}, unindexed {0}, failed {0};
	std::array<std::atomic<uint64_t>, SubmitScanEnds> ends {};
	std::atomic<uint64_t>                            logged_at {0};

	bool Push(Request&& request) {
		{
			std::lock_guard lock(mutex);
			if (stopped || requests.size() >= MaxRequests) {
				return false;
			}
			requests.push_back(std::move(request));
		}
		ready.notify_one();
		return true;
	}
};

GuestGpu::GuestGpu(RenderContext& renderer)
    : m_renderer(renderer),
      m_pipelined((Config::GpuPipelineStages() & Config::GPU_PIPELINE_COMMAND_PROCESSOR) != 0),
      m_resolving(m_pipelined && (Config::GpuPipelineStages() & Config::GPU_PIPELINE_RESOLVE) != 0),
      m_operations(OperationQueueSize), m_resolved(ResolvedQueueSize),
      m_neutral_state {&m_neutral_context, &m_neutral_user_config, &m_neutral_shaders} {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_gfx_cp->Reset();
	if (m_pipelined) {
		m_pending_writes = std::make_unique<GuestWrite[]>(PendingWriteCapacity);
		m_gfx_cp->AttachPipeline(this);
		m_executor = std::jthread([this] { ExecutionThread(); });
		if (m_resolving) {
			m_resolver = std::jthread([this] { ResolveThread(); });
		}
	}
	Scout::Start(renderer);
	m_submit_ahead         = std::make_unique<SubmitAhead>();
	m_submit_ahead->thread = std::jthread([this](std::stop_token stop) {
		SubmitAheadThread(std::move(stop));
		{
			std::lock_guard lock(m_submit_ahead->mutex);
			m_submit_ahead->finished = true;
		}
		m_submit_ahead->ready.notify_all();
	});
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

bool GuestGpu::DrainSubmissionsForShutdown(std::chrono::steady_clock::time_point deadline) {
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting_submissions = false;
#if defined(ANYPS5_KYTY)
		m_hold.store(false, std::memory_order_release);
#endif
		m_work_epoch.fetch_add(1, std::memory_order_release);
		m_work_available.SignalAll();
	}
	RequestSubmitAheadStop();
	if (!WaitForIdleUntil(deadline)) return false;
	if (m_submit_ahead == nullptr) return true;
	std::unique_lock lock(m_submit_ahead->mutex);
	return m_submit_ahead->ready.wait_until(lock, deadline, [this] { return m_submit_ahead->finished; });
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_epoch.fetch_add(1, std::memory_order_release);
		m_work_available.SignalAll();
	}
	StopSubmitAhead();
	if (m_thread.joinable()) {
		m_thread.join();
	}
	Scout::Stop();
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		m_gfx_cp->EmitHostCommand(std::move(command));
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	EXIT_IF(!IsGpuThread() && !g_cp_thread);
	if (m_pending_commands.load(std::memory_order_acquire) != 0) {
		m_renderer.CollectHotPageWrites();
	}
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		if (m_pipelined) {
			m_gfx_cp->EmitHostCommand(std::move(command));
		} else {
			command();
		}
		NoteProgress();
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		ExecuteSync(std::move(command));
		return;
	}
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	});
	done.acquire();
}

void GuestGpu::SendUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread() || g_cp_thread) {
		SendCommandSync(std::move(command));
		return;
	}
	PostUrgentCommandSync(std::move(command), drain_copies);
}

void GuestGpu::SendReadbackCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (m_pipelined && g_cp_thread) {
		PostUrgentCommandSync(std::move(command), false);
		return;
	}
	SendUrgentCommandSync(std::move(command), false);
}

bool GuestGpu::PostReadbackCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread()) {
		return false;
	}
	PostUrgentCommand(std::move(command), false);
	return true;
}

uint64_t GuestGpu::OrderedSequence(uint64_t begin, uint64_t end) {
	EXIT_IF(!g_cp_thread);
	ForgetPublishedWrites();
	uint64_t needed = m_cp_ordered;
	for (size_t i = 0; i < m_pending_count; i++) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.address < end && begin < write.address + write.size && !IsPublished(write)) {
			needed = std::max(needed, write.sequence);
		}
	}
	return std::min(needed, m_emitted);
}

uint64_t GuestGpu::WaitForOrderedOperations(uint64_t begin, uint64_t end) {
	const auto needed = OrderedSequence(begin, end);
	if (needed != 0) {
		WaitForExecution(needed);
	}
	return m_emitted - std::max(needed, m_executed.Load());
}

uint64_t GuestGpu::UnorderedForwardLimit(uint64_t begin, uint64_t limit) {
	EXIT_IF(!g_cp_thread);
	if (limit <= begin) {
		return begin;
	}
	ForgetPublishedWrites();
	for (size_t i = 0; i < m_pending_count; i++) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.size == 0 || IsPublished(write)) {
			continue;
		}
		const auto write_end = UINT64_MAX - write.address < write.size ? UINT64_MAX : write.address + write.size;
		if (write.address < limit && begin < write_end) {
			const auto stop = Common::AlignDown(write.address, TRACKER_PAGE_SIZE);
			if (stop <= begin) {
				return begin;
			}
			limit = std::min(limit, stop);
		}
	}
	return limit;
}

void GuestGpu::PostUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	std::binary_semaphore done {0};
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back({std::move(command), &done});
		m_urgent_drains += drain_copies ? 1 : 0;
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
	done.acquire();
}

void GuestGpu::PostUrgentCommand(Common::UniqueFunction<void>&& command, bool drain_copies) {
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back({std::move(command), nullptr});
		m_urgent_drains += drain_copies ? 1 : 0;
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
}

bool GuestGpu::DeferUrgentFlush(uint64_t tick) noexcept {
	if (!InUrgentCommands()) {
		return false;
	}
	m_urgent_flush_tick       = std::max(m_urgent_flush_tick, tick);
	m_urgent_command_deferred = true;
	return true;
}

void GuestGpu::RunUrgentCommands() {
	if (InUrgentCommands() || m_urgent_pending.load(std::memory_order_acquire) == 0) {
		return;
	}
	const ScopedInUrgentCommands scope;
	std::vector<UrgentCommand> commands;
	for (uint32_t pass = 0; pass < 64 && m_urgent_pending.load(std::memory_order_acquire) != 0; pass++) {
		commands.clear();
		bool drain = false;
		{
			std::lock_guard lock(m_urgent_mutex);
			commands.swap(m_urgent_commands);
			drain = std::exchange(m_urgent_drains, 0) != 0;
			m_urgent_pending.store(0, std::memory_order_relaxed);
		}
		auto& executor = m_renderer.GetRenderExecutor();
		if (drain) {
			executor.InvalidateRenderTargetMemo();
		} else {
			executor.AdvanceDrawWindow();
		}
		m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
		if (drain) {
			if (auto* copies = m_renderer.GetCommandScheduler().HostCopies(); copies != nullptr) {
				copies->Drain();
			}
		}
		m_urgent_flush_tick = 0;
		for (auto& command: commands) {
			m_urgent_command_deferred = false;
			command.fn();
			if (!m_urgent_command_deferred && command.done != nullptr) {
				std::exchange(command.done, nullptr)->release();
			}
		}
		const auto flush_tick = std::exchange(m_urgent_flush_tick, 0);
		if (flush_tick != 0 && m_renderer.GetCommandScheduler().CurrentTick() <= flush_tick) {
			m_renderer.GetCommandScheduler().Flush();
		}
		for (auto& command: commands) {
			if (command.done != nullptr) {
				command.done->release();
			}
		}
	}
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	Common::FrameProfile::Count(Common::FrameProfile::Counter::GuestSubmits);
	if (commands.empty()) {
		return;
	}
#if defined(ANYPS5_KYTY)
	m_renderer.GetGraphics().BeginGuestPipelines();
#endif
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
	ScanAhead(0, commands);
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	Common::FrameProfile::Count(Common::FrameProfile::Counter::GuestSubmits);
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

#if defined(ANYPS5_KYTY)
	m_renderer.GetGraphics().BeginGuestPipelines();
#endif
	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
	ScanAhead(1 + compute_queue, commands);
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Common::FrameProfile::Count(Common::FrameProfile::Counter::GuestFlips);
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
#if defined(ANYPS5_KYTY)
	NoteFrameSubmitted();
#endif
}

#if defined(ANYPS5_KYTY)
ptrdiff_t GuestGpu::SuspendPointDepth() {
	static const ptrdiff_t depth = [] {
		constexpr ptrdiff_t DefaultDepth = 8;
		const char*         value        = std::getenv("KYTY_SUSPEND_POINT_DEPTH");
		if (value == nullptr || value[0] == '\0') {
			return DefaultDepth;
		}
		char*      end    = nullptr;
		const auto parsed = std::strtol(value, &end, 10);
		if (end == value || *end != '\0' || parsed < 1 || parsed > SuspendPointDepthMax) {
			EXIT("invalid KYTY_SUSPEND_POINT_DEPTH: %s (1 to %td)\n", value, SuspendPointDepthMax);
		}
		return static_cast<ptrdiff_t>(parsed);
	}();
	return depth;
}
#endif

#if defined(ANYPS5_KYTY)
void GuestGpu::NoteFrameSubmitted() {
	m_frame_submitted.store(true, std::memory_order_release);
}
#endif

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	using Common::FrameProfile::Counter;
	{
		Common::FrameProfile::TimedCount wait(Counter::GuestSuspendPointUs);
		m_suspend_point_ready->acquire();
	}
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
#if defined(ANYPS5_KYTY)
	submission.frame_end = m_frame_submitted.exchange(false, std::memory_order_acq_rel);
	if (submission.frame_end) {
		Common::FrameProfile::TimedCount wait(Counter::GuestFrameReadyUs);
		m_frame_ready->acquire();
	}
#endif
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
		if (m_pipelined) {
			processor->AttachPipeline(this);
		}
	}
	return *processor;
}

uint64_t GuestGpu::EmitOperation(GpuOperation&& operation) {
	const auto sequence = ++m_emitted;
	operation.sequence  = sequence;
	if (operation.memory_effects == GuestMemoryEffects::Unknown) m_untracked_guest_write = sequence;
	m_operations.Push(std::move(operation));
	return sequence;
}

void GuestGpu::NotifyAfterExecution(uint64_t sequence) {
	auto armed = m_notify_execution.load(std::memory_order_relaxed);
	while (sequence < armed &&
	       !m_notify_execution.compare_exchange_weak(armed, sequence, std::memory_order_release,
	                                                  std::memory_order_relaxed)) {
	}
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_executed.Load() >= sequence) NotifyLabelProgress();
}

bool GuestGpu::IsPublished(const GuestWrite& write) const {
	return write.publication ? write.publication->load(std::memory_order_acquire)
	                         : write.sequence <= m_executed.Load();
}

void GuestGpu::ForgetPublishedWrites() {
	while (m_pending_count != 0 && IsPublished(m_pending_writes[m_pending_first])) {
		m_pending_writes[m_pending_first] = {};
		m_pending_first = (m_pending_first + 1) % PendingWriteCapacity;
		m_pending_count--;
	}
}

const GuestGpu::GuestWrite* GuestGpu::FindPendingWrite(uint64_t address, uint64_t size) {
	ForgetPublishedWrites();
	const auto end = address + size;
	for (size_t i = m_pending_count; i-- > 0;) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.address < end && address < write.address + write.size && !IsPublished(write)) {
			return &write;
		}
	}
	return nullptr;
}

void GuestGpu::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size, const void* value,
                              std::shared_ptr<std::atomic_bool> publication, GpuWriteSource source,
                              std::shared_ptr<const std::vector<uint32_t>> owned) {
	ForgetPublishedWrites();
	GuestWrite write {.sequence = sequence, .address = address, .size = size,
	                 .queue = m_current_queue, .source = source, .publication = std::move(publication)};
	if (IsPublished(write)) return;
	if (m_pending_count == PendingWriteCapacity) {
		WaitForExecution(m_pending_writes[m_pending_first].sequence);
		ForgetPublishedWrites();
		if (m_pending_count == PendingWriteCapacity) {
			ExecuteSync([this] {
				auto& scheduler = m_renderer.GetCommandScheduler();
				scheduler.Wait(scheduler.CurrentTick());
				scheduler.DrainPriorityOperations();
			});
			ForgetPublishedWrites();
		}
	}
	if (owned) {
		write.known = true;
		write.owned = std::move(owned);
	} else if (value != nullptr && size <= sizeof(write.value)) {
		write.known = true;
		std::memcpy(write.value, value, size);
	}
	EXIT_IF(m_pending_count == PendingWriteCapacity);
	m_pending_writes[(m_pending_first + m_pending_count) % PendingWriteCapacity] = std::move(write);
	m_pending_count++;
	if (OtherQueueWaitsOn(address, size)) NotifyLabelProgress();
}

void GuestGpu::ReadDecisionMemory(const volatile void* address, void* value, size_t size) {
	if (const auto* write = FindPendingWrite(reinterpret_cast<uint64_t>(address), size)) {
		const auto begin = reinterpret_cast<uint64_t>(address);
		if (write->known && write->address <= begin && begin + size <= write->address + write->size) {
			std::memcpy(value, write->Bytes() + (begin - write->address), size);
			NoteOrderedSequence(write->sequence);
			return;
		}
		WaitForExecution(write->sequence);
	}
	const auto begin = reinterpret_cast<uint64_t>(address);
#if defined(ANYPS5_KYTY)
	if (HasPendingLabel(m_renderer.GetCommandScheduler(), begin, size)) {
		ExecuteSync([this, begin, size] { SettlePendingLabels(m_renderer.GetCommandScheduler(), begin, size); });
	}
#endif
	CopyFromGuest(value, address, size);
}

void GuestGpu::ExecuteSync(Common::UniqueFunction<void>&& command) {
	m_gfx_cp->EmitHostCommand(std::move(command));
	WaitForExecution();
}

#if defined(KYTY_READBACK_TEST_GATE)
struct ReadbackExecutorGate::State {
	State(GuestGpu& owner, std::chrono::milliseconds hold) : owner(owner), hold(hold) {}
	GuestGpu& owner;
	const std::chrono::milliseconds hold;
	std::binary_semaphore entered {0};
	std::atomic_bool released {false};
	std::atomic_bool exited {false};
};

std::atomic<std::shared_ptr<ReadbackExecutorGate::State>> ReadbackExecutorGate::s_armed;
static std::atomic_bool g_readback_gate_used {false};

ReadbackExecutorGate::~ReadbackExecutorGate() {
	Release();
	if (auto state = m_state) s_armed.compare_exchange_strong(state, {});
}

bool ReadbackExecutorGate::Arm(std::chrono::milliseconds hold) {
	if (m_state || !m_gpu.Pipelined()) return false;
	auto state = std::make_shared<State>(m_gpu, hold);
	std::shared_ptr<State> unarmed;
	if (!s_armed.compare_exchange_strong(unarmed, state)) return false;
	m_state = std::move(state);
	g_readback_gate_used.store(true, std::memory_order_release);
	(m_gpu.m_resolving ? m_gpu.m_resolved : m_gpu.m_operations).Interrupt();
	return true;
}

bool ReadbackExecutorGate::WaitForEntry(std::chrono::milliseconds timeout) const {
	return m_state && m_state->entered.try_acquire_for(timeout);
}

bool ReadbackExecutorGate::HasExited() const noexcept {
	return !m_state || m_state->exited.load(std::memory_order_acquire);
}

void ReadbackExecutorGate::Release() noexcept {
	if (m_state) m_state->released.store(true, std::memory_order_release);
}

void ReadbackExecutorGate::Service(GuestGpu& gpu) {
	if (!g_readback_gate_used.load(std::memory_order_acquire)) return;
	auto state = s_armed.load(std::memory_order_acquire);
	if (!state || &state->owner != &gpu) return;
	using Clock = std::chrono::steady_clock;
	const auto deadline = state->hold.count() == 0 ? Clock::time_point::max() : Clock::now() + state->hold;
	state->entered.release();
	while (!state->released.load(std::memory_order_acquire) && Clock::now() < deadline) {
		RunUrgentCommandsWhileWaiting();
		std::this_thread::yield();
	}
	state->exited.store(true, std::memory_order_release);
	s_armed.compare_exchange_strong(state, {});
}
#endif

void GuestGpu::ExecutionThread() {
	KYTY_PROFILER_THREAD("Thread_GpuExecute");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Execution);
	g_gpu_thread = true;
	const ScopedUrgentWaitHooks urgent_hooks({
	    .context = this,
	    .has_pending =
	        [](void* context) noexcept {
		        return static_cast<GuestGpu*>(context)->m_urgent_pending.load(std::memory_order_acquire) != 0;
	        },
	    .run = [](void* context) { static_cast<GuestGpu*>(context)->RunUrgentCommands(); },
	});
#if defined(ANYPS5_KYTY)
	PipelineCache::BeginExecuteThread(m_renderer.GetCommandScheduler());
#endif
	auto& operations = m_resolving ? m_resolved : m_operations;
	for (;;) {
#if defined(KYTY_READBACK_TEST_GATE)
		ReadbackExecutorGate::Service(*this);
#endif
		if (m_urgent_pending.load(std::memory_order_relaxed) != 0) {
			KYTY_FRAME_STAGE(Urgent);
			RunUrgentCommands();
		}
		auto operation = operations.TryPop();
		if (!operation) {
			m_executed.Notify();
			{
				KYTY_FRAME_STAGE(Idle);
				operation = operations.Pop();
			}
			if (!operation) {
				if (operations.IsStopped()) {
					break;
				}
				continue;
			}
		}
		if (m_urgent_pending.load(std::memory_order_acquire) != 0) {
			KYTY_FRAME_STAGE(Urgent);
			RunUrgentCommands();
		}
#if defined(KYTY_READBACK_TEST_GATE)
		ReadbackExecutorGate::Service(*this);
#endif
		if (!m_resolving && operation->kind != GpuOperationKind::Callback) {
			const auto* next = operations.TryPeek();
			operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
		}
		if (operation->kind != GpuOperationKind::Callback) {
			PipelineCache::RetireAheadGuestWrites(m_executed.Load());
		}
		m_executing_sequence = operation->sequence;
		operation->processor->Execute(*operation);
		if (operation->guest_write.publication &&
		    !operation->guest_write.publication->load(std::memory_order_acquire)) {
			PipelineCache::NoteAheadGuestWrite(operation->sequence, operation->guest_write);
		}
		const auto sequence = operation->sequence;
		operation.reset();
		m_executed.Advance(sequence);
		std::atomic_thread_fence(std::memory_order_seq_cst);
		auto armed = m_notify_execution.load(std::memory_order_acquire);
		if (sequence >= armed && m_notify_execution.compare_exchange_strong(
		                             armed, UINT64_MAX, std::memory_order_acq_rel)) {
			NotifyLabelProgress();
		}
		if (m_urgent_pending.load(std::memory_order_acquire) != 0) {
			KYTY_FRAME_STAGE(Urgent);
			RunUrgentCommands();
		}
		if ((sequence & 1023u) == 0) {
			BufferCache::LogReadbackSummary();
			m_renderer.GetRenderExecutor().LogResolveSummary();
#if defined(ANYPS5_KYTY)
			CommandProcessor::LogLabelSummary();
#endif
		}
	}
	m_executed.Notify();
	g_gpu_thread = false;
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets);

void GuestGpu::ResolveThread() {
	KYTY_PROFILER_THREAD("Thread_GpuResolve");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Resolve);
	auto& executor = m_renderer.GetRenderExecutor();
#if defined(ANYPS5_KYTY)
	if (PipelineCache::NarrowProgramLock()) {
		PipelineCache::BeginAheadThread(0);
	}
#endif
	for (;;) {
		auto operation = m_operations.TryPop();
		if (!operation) {
			{
				KYTY_FRAME_STAGE(Idle);
				operation = m_operations.Pop();
			}
			if (!operation) {
				break;
			}
		}
		KYTY_FRAME_STAGE(Resolve);
		if (operation->kind == GpuOperationKind::Callback) {
			PipelineCache::NoteAheadGuestWrite(operation->sequence, operation->guest_write);
		} else {
			PipelineCache::RetireAheadGuestWrites(m_executed.Load());
		}
		uint32_t table_hint = 0;
		if (operation->kind == GpuOperationKind::DrawIndex || operation->kind == GpuOperationKind::DrawIndirect) {
			table_hint = executor.TableHint(*operation->state.shaders);
			if ((table_hint & 1u) != 0 && Scout::Running()) {
				const auto& shaders = *operation->state.shaders;
				const auto& vs      = shaders.GetVs();
				const auto& ps      = shaders.GetPs();
				int32_t     start   = -1;
				if (operation->kind == GpuOperationKind::DrawIndirect) {
					ShaderIndirectOffsets offsets;
					if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets) &&
					    (offsets.vertex != ShaderIndirectOffsets::None || offsets.instance != ShaderIndirectOffsets::None))
						start = static_cast<int32_t>(uint32_t {offsets.instance} << 8u | offsets.vertex);
				}
				const std::array<uint64_t, 3> key {vs.es_regs.data_addr, ps.ps_regs.data_addr, static_cast<uint32_t>(start)};
				auto& ticket = m_table_tickets[m_table_ticket_next & (TableTicketRing - 1)];
				if (Scout::EvaluateAhead(
				        key, XXH3_64bits(key.data(), sizeof(key)),
				        {vs.gs_user_sgpr.value, std::min<uint32_t>(vs.gs_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        {ps.ps_user_sgpr.value, std::min<uint32_t>(ps.ps_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        ticket)) {
					operation->table_ticket = &ticket;
					m_table_ticket_next++;
				}
			}
		}
		const bool resolve_dispatch = operation->kind == GpuOperationKind::DispatchDirect ||
		                              operation->kind == GpuOperationKind::DispatchIndirect;
		const auto resolve_begin    = operation->kind != GpuOperationKind::Callback ? Common::SteadyNs() : 0;
		if ((operation->kind == GpuOperationKind::DrawIndex ||
		     operation->kind == GpuOperationKind::DrawIndirect) &&
		    table_hint == 1u) {
			operation->ahead_note = RenderExecutor::AheadNote::TableSkip;
		} else if (operation->kind == GpuOperationKind::DrawIndex ||
		           operation->kind == GpuOperationKind::DrawAuto) {
			operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
			operation->resolved =
			    executor.ResolveDrawAhead(*operation->state.context, *operation->state.user_config,
			                              *operation->state.shaders, {}, false, operation->state.context_id,
			                              operation->state.user_config_id);
		} else if (operation->kind == GpuOperationKind::DrawIndirect) {
			ShaderIndirectOffsets offsets;
			if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets)) {
				operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
				operation->resolved = executor.ResolveDrawAhead(
				    *operation->state.context, *operation->state.user_config,
				    *operation->state.shaders, offsets, true, operation->state.context_id,
				    operation->state.user_config_id);
			}
		} else if (operation->kind == GpuOperationKind::DispatchDirect ||
		           operation->kind == GpuOperationKind::DispatchIndirect) {
			operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
			const ComputeDispatchTrace::Scope origin(operation->dispatch.origin);
			if (operation->kind == GpuOperationKind::DispatchDirect) {
				const uint32_t groups[] = {operation->dispatch.thread_group_x,
				                           operation->dispatch.thread_group_y,
				                           operation->dispatch.thread_group_z};
				operation->resolved = executor.ResolveDispatchAhead(
				    *operation->state.context, *operation->state.shaders, groups,
				    operation->dispatch.mode, operation->processor->IsAsyncComputeQueue());
			} else {
				operation->resolved = executor.ResolveIndirectDispatchAhead(
				    *operation->state.context, *operation->state.shaders, operation->dispatch.mode,
				    operation->dispatch.args_addr,
				    operation->processor->IsAsyncComputeQueue());
			}
		}
		if (operation->kind != GpuOperationKind::Callback) {
			if (operation->resolved != nullptr) {
				operation->ahead_note = RenderExecutor::AheadNote::Prepared;
			}
			RenderExecutor::NoteAhead(resolve_dispatch, operation->ahead_note, Common::SteadyNs() - resolve_begin);
			const auto* next = m_operations.TryPeek();
			operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
		}
		m_resolved.Push(std::move(*operation));
	}
	m_resolved.Stop();
}

namespace {

class FilterKey {
public:
	void Add(uint64_t value) {
		if (m_count < m_words.size()) m_words[m_count++] = value;
	}
	[[nodiscard]] uint64_t Hash() const { return XXH3_64bits(m_words.data(), m_count * sizeof(uint64_t)) | 1u; }

private:
	std::array<uint64_t, 64> m_words {};
	size_t                   m_count = 0;
};

uint64_t DrawFilterKey(const HW::Context& context, const HW::UserConfig& user_config, const HW::Shader& shaders,
                       const ShaderIndirectOffsets& offsets, bool indirect) {
	const auto& vs = shaders.GetVs();
	const auto& ps = shaders.GetPs();
	const auto& sh = context.GetShaderRegisters();
	FilterKey   key;
	key.Add(vs.es_regs.data_addr);
	key.Add(vs.ls_regs.data_addr);
	key.Add(vs.hs_regs.data_addr);
	key.Add(vs.gs_regs.data_addr);
	key.Add(ps.ps_regs.data_addr);
	key.Add(uint64_t {vs.gs_regs.rsrc1.float_mode} | uint64_t {vs.gs_regs.rsrc2.user_sgpr} << 8u |
	        uint64_t {vs.gs_regs.rsrc2.lds_size} << 16u | uint64_t {vs.hs_regs.rsrc2.user_sgpr} << 24u |
	        uint64_t {vs.hs_regs.rsrc2.lds_size} << 32u | uint64_t {ps.ps_regs.rsrc1.float_mode} << 48u |
	        uint64_t {ps.ps_regs.rsrc2.user_sgpr} << 56u);
	key.Add(uint64_t {context.GetShaderStages()} | uint64_t {context.GetRenderTargetMask()} << 32u);
	for (uint32_t slot = 0; slot < 8; slot++) {
		const auto& target = context.GetRenderTarget(slot);
		key.Add(static_cast<uint64_t>(target.info.format) | static_cast<uint64_t>(target.info.channel_type) << 16u |
		        static_cast<uint64_t>(target.info.channel_order) << 32u |
		        uint64_t {target.info.blend_bypass ? 1u : 0u} << 48u | uint64_t {target.base.addr != 0 ? 1u : 0u} << 49u);
	}
	key.Add(uint64_t {sh.m_paClVsOutCntl} | uint64_t {sh.m_geNggSubgrpCntl} << 32u);
	key.Add(uint64_t {sh.m_geMaxOutputPerSubgroup} | uint64_t {sh.m_vgtGsMaxVertOut} << 32u);
	key.Add(uint64_t {sh.m_vgtGsOutPrimType} | uint64_t {sh.m_vgtDrawPayloadCntl} << 32u);
	key.Add(uint64_t {sh.m_paClObjprimIdCntl} | uint64_t {sh.m_vgtLsHsConfig} << 32u);
	key.Add(uint64_t {sh.m_vgtTfParam} | uint64_t {sh.ps_input_ena} << 32u);
	key.Add(uint64_t {sh.ps_input_addr} | uint64_t {sh.ps_in_control} << 32u);
	key.Add(uint64_t {sh.baryc_cntl} | uint64_t {sh.m_cbShaderMask} << 32u);
	uint64_t modes = 0;
	std::memcpy(&modes, sh.target_output_mode, sizeof(modes));
	key.Add(modes);
	const auto& db = sh.db_shader_control;
	key.Add(uint64_t {db.shader_z_behavior} | uint64_t {db.shader_kill_enable} << 8u |
	        uint64_t {db.shader_z_export_enable} << 9u | uint64_t {db.shader_mask_export_enable} << 10u |
	        uint64_t {db.shader_dual_export_enable} << 11u | uint64_t {db.shader_execute_on_noop} << 12u |
	        uint64_t {db.alpha_to_mask_disable} << 13u | uint64_t {sh.alpha_to_mask_enable} << 14u |
	        uint64_t {indirect} << 15u | uint64_t {offsets.vertex} << 16u | uint64_t {offsets.instance} << 24u |
	        static_cast<uint64_t>(user_config.GetPrimType()) << 32u);
	key.Add(XXH3_64bits(sh.ps_interpolator_settings, sizeof(sh.ps_interpolator_settings)));
	return key.Hash();
}

uint64_t DispatchFilterKey(const HW::CsStageRegisters& cs, const SubmitScanDispatch& dispatch, bool async_compute) {
	FilterKey key;
	key.Add(cs.data_addr);
	key.Add(uint64_t {cs.num_thread_x} | uint64_t {cs.num_thread_y} << 32u);
	key.Add(uint64_t {cs.num_thread_z} | uint64_t {cs.lds_size} << 32u | uint64_t {cs.shared_vgprs} << 48u);
	key.Add(uint64_t {cs.vgprs} | uint64_t {cs.float_mode} << 8u | uint64_t {cs.wave_size} << 16u |
	        uint64_t {cs.user_sgpr} << 24u | uint64_t {cs.tidig_comp_cnt} << 32u | uint64_t {cs.scratch_en} << 40u |
	        uint64_t {cs.tgid_x_en} << 41u | uint64_t {cs.tgid_y_en} << 42u | uint64_t {cs.tgid_z_en} << 43u |
	        uint64_t {cs.tg_size_en} << 44u | uint64_t {dispatch.indirect} << 45u | uint64_t {async_compute} << 46u |
	        uint64_t {(dispatch.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0} << 47u);
	return key.Hash();
}

}

void GuestGpu::ScanAhead(uint32_t queue_id, std::span<const uint32_t> commands) {
	if (m_submit_ahead == nullptr || commands.empty() || queue_id >= QueueCount) {
		return;
	}
	auto& ahead = *m_submit_ahead;
	auto& queue = ahead.queues[queue_id];
	struct Sink final: SubmitScanSink {
		SubmitAhead&        ahead;
		SubmitAhead::Queue& queue;
		Sink(SubmitAhead& a, SubmitAhead::Queue& q): ahead(a), queue(q) {}

		bool Fresh(uint64_t key) {
			if ((*queue.seen)[key % queue.seen->size()] != key) return true;
			ahead.seen_before.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		void Remember(uint64_t key) { (*queue.seen)[key % queue.seen->size()] = key; }
		void Send(SubmitAhead::Request&& request, uint64_t key, std::atomic<uint64_t>& sent) {
			if (!ahead.Push(std::move(request))) {
				ahead.full.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			Remember(key);
			sent.fetch_add(1, std::memory_order_relaxed);
		}

		void Draw(CommandProcessor& shadow, const IndirectDrawRegisters* indirect) override {
			ShaderIndirectOffsets offsets;
			if (indirect != nullptr && !IndirectDrawOffsets(*indirect, offsets)) {
				ahead.unindexed.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			const auto& context     = shadow.GetCtx();
			const auto& user_config = shadow.GetUcfg();
			const auto& shaders     = shadow.GetShCtx();
			const auto  key         = DrawFilterKey(context, user_config, shaders, offsets, indirect != nullptr);
			if (!Fresh(key)) return;
			SubmitAhead::Request request {.shaders       = shaders,
			                              .context       = std::make_unique<HW::Context>(context),
			                              .user_config   = user_config,
			                              .offsets       = offsets,
			                              .draw          = true,
			                              .indirect_draw = indirect != nullptr};
			Send(std::move(request), key, ahead.sent_draws);
		}

		void Dispatch(CommandProcessor& shadow, const SubmitScanDispatch& dispatch) override {
			const auto& shaders = shadow.GetShCtx();
			const auto& cs      = shaders.GetCs().cs_regs;
			if (cs.data_addr == 0) return;
			const bool async_compute = shadow.IsAsyncComputeQueue();
			const auto key           = DispatchFilterKey(cs, dispatch, async_compute);
			if (!Fresh(key)) return;
			auto known = queue.psr.find(cs.data_addr);
			if (known == queue.psr.end()) {
				if (queue.psr.size() >= SubmitAhead::MaxPsrAddresses) queue.psr.clear();
				known = queue.psr.emplace(cs.data_addr, Psr::IdentifyShader(cs.data_addr) != Psr::Shader::None).first;
			}
			if (known->second) {
				ahead.library.fetch_add(1, std::memory_order_relaxed);
				Remember(key);
				return;
			}
			SubmitAhead::Request request {
			    .shaders = shaders, .dispatch = dispatch, .draw = false, .async_compute = async_compute};
			Send(std::move(request), key, ahead.sent_dispatches);
		}
	} sink(ahead, queue);
	{
		std::lock_guard lock(queue.mutex);
		if (queue.shadow == nullptr) {
			queue.shadow = std::make_unique<CommandProcessor>(
			    m_renderer, queue_id == 0 ? 0 : static_cast<int>(ComputeQueueBase + queue_id - 1));
			queue.shadow->Reset();
			queue.seen = std::make_unique<std::array<uint64_t, 8192>>();
		}
		const auto result = ScanSubmission(commands, *queue.shadow, m_renderer, sink);
		ahead.submissions.fetch_add(1, std::memory_order_relaxed);
		ahead.draws.fetch_add(result.draws, std::memory_order_relaxed);
		ahead.dispatches.fetch_add(result.dispatches, std::memory_order_relaxed);
		ahead.ends[static_cast<size_t>(result.end)].fetch_add(1, std::memory_order_relaxed);
	}
	const auto now  = Common::SteadyNs();
	auto       last = ahead.logged_at.load(std::memory_order_relaxed);
	if (last == 0) {
		ahead.logged_at.compare_exchange_strong(last, now, std::memory_order_relaxed);
	} else if (now - last >= 10'000'000'000ull &&
	           ahead.logged_at.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		const auto load = [](const std::atomic<uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-submit-scan] submissions {}; draws {}, dispatches {}; sent to translation: draws {}, dispatches {}; "
		    "seen before {}; queue full {}; ray tracing library programs {}; indirect draws with a draw index {}; "
		    "scans ended by rewind {}, unreadable memory {}, unknown packets {}, budget {}, errors {}; translation "
		    "errors {}\n",
		    load(ahead.submissions), load(ahead.draws), load(ahead.dispatches), load(ahead.sent_draws),
		    load(ahead.sent_dispatches), load(ahead.seen_before), load(ahead.full), load(ahead.library),
		    load(ahead.unindexed), load(ahead.ends[static_cast<size_t>(SubmitScanEnd::Rewind)]),
		    load(ahead.ends[static_cast<size_t>(SubmitScanEnd::Unreadable)]),
		    load(ahead.ends[static_cast<size_t>(SubmitScanEnd::Malformed)]),
		    load(ahead.ends[static_cast<size_t>(SubmitScanEnd::Budget)]),
		    load(ahead.ends[static_cast<size_t>(SubmitScanEnd::Error)]), load(ahead.failed)));
	}
}

void GuestGpu::SubmitAheadThread(std::stop_token stop) {
	KYTY_PROFILER_THREAD("Thread_GpuSubmitAhead");
	if (PipelineCache::NarrowProgramLock()) {
		PipelineCache::BeginAheadThread(1);
	}
	auto& ahead    = *m_submit_ahead;
	auto& executor = m_renderer.GetRenderExecutor();
	for (;;) {
		SubmitAhead::Request request;
		{
			std::unique_lock lock(ahead.mutex);
			if (!ahead.ready.wait(lock, stop, [&] { return !ahead.requests.empty(); })) {
				return;
			}
			request = std::move(ahead.requests.front());
			ahead.requests.pop_front();
		}
		const bool translated = Common::Fallback::Run(
		    "translation ahead dropped: the draw or dispatch found at submission could not be prepared",
		    "GuestGpu::SubmitAheadThread", 0, 0, true, [&] {
			    if (request.draw) {
				    executor.TranslateDrawAhead(*request.context, request.user_config, request.shaders,
				                                request.offsets, request.indirect_draw);
			    } else {
				    executor.TranslateDispatchAhead(request.shaders, request.dispatch.thread_groups,
				                                    request.dispatch.mode, request.dispatch.indirect,
				                                    request.dispatch.args_addr, request.async_compute);
			    }
		    });
		if (!translated) {
			ahead.failed.fetch_add(1, std::memory_order_relaxed);
		}
	}
}

void GuestGpu::RequestSubmitAheadStop() {
	if (m_submit_ahead == nullptr) {
		return;
	}
	{
		std::lock_guard lock(m_submit_ahead->mutex);
		m_submit_ahead->stopped = true;
		m_submit_ahead->requests.clear();
	}
	m_submit_ahead->thread.request_stop();
	m_submit_ahead->ready.notify_all();
}

void GuestGpu::StopSubmitAhead() {
	RequestSubmitAheadStop();
	if (m_submit_ahead != nullptr && m_submit_ahead->thread.joinable()) {
		m_submit_ahead->thread.join();
	}
}

void GuestGpu::StopExecution() {
	WaitForExecution();
	m_operations.Stop();
	if (m_resolver.joinable()) {
		m_resolver.join();
	}
	if (m_executor.joinable()) {
		m_executor.join();
	}
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_ctx_dirty    = true;
	m_ucfg_dirty   = true;
	m_sh_ctx_dirty = true;
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances.value              = 1;
	m_num_instances.sequence++;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
	if (TableContinueEnabled()) {
		if (m_draw_observer == nullptr) m_draw_observer = std::make_unique<DrawStateObserver>();
		m_draw_observer->Invalidate();
	}
}

void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	m_ctx_dirty = true;
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

GpuOperation CommandProcessor::MakeOperation(GpuOperationKind kind) {
	GpuOperation operation;
	operation.kind          = kind;
	operation.processor     = this;
	operation.submit_id     = m_submit_id;
	operation.num_instances = m_num_instances;
	operation.after_wait    = std::exchange(m_wait_since_operation, false);
	operation.guest_sync    = std::exchange(m_acquire_since_operation, false) || operation.after_wait;
	operation.clean         = m_draw_observer != nullptr &&
	                          (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawIndirect) &&
	                          m_draw_observer->LastClean();
	if (m_scout_sequence != 0 && (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	                              kind == GpuOperationKind::DrawIndirect)) {
		operation.scout_sequence = m_scout_sequence;
	}
	if (m_pipeline == nullptr) {
		operation.state = {&m_ctx, &m_ucfg, &m_sh_ctx};
	} else if (kind == GpuOperationKind::Callback) {
		operation.state = m_pipeline->NeutralState();
	} else {
		operation.state = SnapshotState(m_pipeline->NextSequence());
	}
	return operation;
}

template <typename T>
const T* CommandProcessor::Snapshot(SnapshotRing<T>& ring, const T& live, bool& dirty,
                                    uint64_t sequence, uint64_t* id) {
	static_assert(std::is_trivially_copyable_v<T>);
	if (dirty || ring.current == SnapshotRing<T>::Size) {
		if (ring.slots == nullptr) {
			ring.slots = std::make_unique<typename SnapshotRing<T>::Slot[]>(SnapshotRing<T>::Size);
			ring.last_use = std::make_unique<uint64_t[]>(SnapshotRing<T>::Size);
		}
		auto& slot = ring.slots[ring.next];
		m_pipeline->WaitForExecution(ring.last_use[ring.next]);
		slot.value   = live;
		slot.id      = s_snapshot_ids.fetch_add(1, std::memory_order_relaxed) + 1;
		ring.current = ring.next;
		ring.next    = (ring.next + 1) % SnapshotRing<T>::Size;
		dirty        = false;
	}
	ring.last_use[ring.current] = sequence;
	if (id != nullptr) {
		*id = ring.slots[ring.current].id;
	}
	return &ring.slots[ring.current].value;
}

GpuRegisterState CommandProcessor::SnapshotState(uint64_t sequence) {
	GpuRegisterState state;
	state.context     = Snapshot(m_ctx_snapshots, m_ctx, m_ctx_dirty, sequence, &state.context_id);
	state.user_config = Snapshot(m_ucfg_snapshots, m_ucfg, m_ucfg_dirty, sequence, &state.user_config_id);
	state.shaders     = Snapshot(m_sh_ctx_snapshots, m_sh_ctx, m_sh_ctx_dirty, sequence);
	return state;
}

uint64_t CommandProcessor::Emit(GpuOperation&& operation) {
	if (m_pipeline != nullptr) {
		EXIT_IF(operation.kind != GpuOperationKind::Callback &&
		        m_pipeline->NextSequence() !=
		            m_ctx_snapshots.last_use[m_ctx_snapshots.current]);
		return m_pipeline->EmitOperation(std::move(operation));
	}
	Execute(operation);
	return 0;
}

void CommandProcessor::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size,
                                      const void* value, std::shared_ptr<std::atomic_bool> publication,
                                      GpuWriteSource source,
                                      std::shared_ptr<const std::vector<uint32_t>> owned) {
	YieldIfWaitedOn(address, size);
	if (m_interrupt_event_id == 0 && size != 0 && Scout::Running()) Scout::NoteWrite(reinterpret_cast<const void*>(address), static_cast<uint32_t>(std::min<uint64_t>(size, UINT32_MAX)));
	if (m_pipeline != nullptr && size != 0) {
		m_pipeline->NoteGuestWrite(sequence, address, size, value, std::move(publication), source, std::move(owned));
	}
}

void CommandProcessor::EmitHostCommand(Common::UniqueFunction<void>&& command, std::source_location origin) {
	EmitCallback(std::move(command), {}, GuestMemoryEffects::Unknown, origin);
}

void CommandProcessor::ReadDecisionMemory(const volatile void* address, void* value,
                                          size_t size) {
	if (m_pipeline != nullptr) {
		m_pipeline->ReadDecisionMemory(address, value, size);
		return;
	}
#if defined(ANYPS5_KYTY)
	SettlePendingLabels(GetScheduler(), reinterpret_cast<uint64_t>(address), size);
#endif
	CopyFromGuest(value, address, size);
}

uint64_t CommandProcessor::EmitCallback(GpuCallback&& callback, const GpuGuestWrite& write,
                                        GuestMemoryEffects effects, std::source_location origin) {
	auto operation        = MakeOperation(GpuOperationKind::Callback);
	if (GpuBreadcrumbs::PerOperation()) operation.callback_name = origin.function_name();
	operation.callback    = std::move(callback);
	operation.guest_write = write;
	operation.memory_effects = effects;
	return Emit(std::move(operation));
}

static const char* OperationName(GpuOperationKind kind) {
	switch (kind) {
		case GpuOperationKind::DrawIndex: return "draw";
		case GpuOperationKind::DrawAuto: return "draw-auto";
		case GpuOperationKind::DrawIndirect: return "draw-indirect";
		case GpuOperationKind::DispatchDirect: return "dispatch";
		case GpuOperationKind::DispatchIndirect: return "dispatch-indirect";
		case GpuOperationKind::Callback: return "callback";
	}
	return "other";
}

constexpr Common::FrameProfile::Stage OperationStages[] = {
    Common::FrameProfile::Stage::Draw,     Common::FrameProfile::Stage::Draw,     Common::FrameProfile::Stage::Draw,
    Common::FrameProfile::Stage::Dispatch, Common::FrameProfile::Stage::Dispatch, Common::FrameProfile::Stage::Callback};
constexpr Common::FrameProfile::OpKind OperationKinds[] = {
    Common::FrameProfile::OpKind::Draw,     Common::FrameProfile::OpKind::Draw,     Common::FrameProfile::OpKind::Draw,
    Common::FrameProfile::OpKind::Dispatch, Common::FrameProfile::OpKind::Dispatch, Common::FrameProfile::OpKind::Callback};
constexpr Common::FrameProfile::Counter OperationCounters[] = {
    Common::FrameProfile::Counter::Draws,      Common::FrameProfile::Counter::Draws,
    Common::FrameProfile::Counter::Draws,      Common::FrameProfile::Counter::Dispatches,
    Common::FrameProfile::Counter::Dispatches, Common::FrameProfile::Counter::Callbacks};
static_assert(std::size(OperationStages) == static_cast<size_t>(GpuOperationKind::Callback) + 1);

void CommandProcessor::Execute(GpuOperation& operation) {
	const Common::FrameProfile::Operation frame_stage(OperationStages[static_cast<size_t>(operation.kind)],
	                                                  OperationKinds[static_cast<size_t>(operation.kind)]);
	Common::FrameProfile::Count(OperationCounters[static_cast<size_t>(operation.kind)]);
	EXIT_IF(operation.processor != this);
	m_renderer.GetBufferCache().PaceGuestMirror();
	StallSnapshot::NoteOperation(GetScheduler().CurrentTick(), OperationName(operation.kind),
	                             static_cast<uint32_t>(m_interrupt_event_id), operation.submit_id);
	if (operation.scout_sequence != 0 && Scout::Running()) Scout::EnterSubmission(operation.scout_sequence);
	BindState(operation.state);
	m_renderer.GetRenderExecutor().SetTableTicket(operation.table_ticket);
	m_renderer.NoteOperation(operation.submit_id, operation.after_wait);
	auto& executor = m_renderer.GetRenderExecutor();
	executor.UseContextId(operation.state.context_id, operation.state.user_config_id);
	executor.BeginGuestOperation(static_cast<uint32_t>(m_interrupt_event_id),
	                             operation.kind == GpuOperationKind::DispatchDirect ||
	                                 operation.kind == GpuOperationKind::DispatchIndirect,
	                             operation.kind == GpuOperationKind::DrawIndex ||
	                                 operation.kind == GpuOperationKind::DrawAuto ||
	                                 operation.kind == GpuOperationKind::DrawIndirect,
	                             operation.guest_sync);
	if (operation.after_wait) {
		executor.InvalidateRenderTargetMemo();
	}
	if (operation.kind != GpuOperationKind::DrawIndex &&
	    operation.kind != GpuOperationKind::DrawAuto &&
	    operation.kind != GpuOperationKind::DrawIndirect) {
		executor.InvalidateRenderTargetMemo();
		if (auto* copies = GetScheduler().HostCopies();
		    copies != nullptr && operation.kind == GpuOperationKind::Callback) {
			copies->Drain();
		}
	}
	m_renderer.GetBufferCache().SetStreamInPlace(operation.stream_in_place);
	struct CommitWriteTicks {
		BufferCache& buffers;
		~CommitWriteTicks() { buffers.CommitWriteTicks(); }
	} commit_write_ticks {m_renderer.GetBufferCache()};
	std::optional<GpuBreadcrumbs::OperationScope> crumb;
	if (GpuBreadcrumbs::PerOperation() && GetScheduler().Recording()) {
		crumb.emplace(GetScheduler(), OperationName(operation.kind), operation.submit_id,
		              operation.kind == GpuOperationKind::Callback && operation.callback ? operation.callback_name : nullptr);
	}
	switch (operation.kind) {
		case GpuOperationKind::DrawIndex:
		case GpuOperationKind::DrawAuto: {
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note);
			if (operation.kind == GpuOperationKind::DrawIndex) {
				ExecuteDrawIndex(operation, operation.draw_index);
			} else {
				ExecuteDrawAuto(operation, operation.draw_auto);
			}
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DrawIndirect:
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note);
			ExecuteDrawIndirect(operation);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		case GpuOperationKind::DispatchDirect: {
			const auto& dispatch = operation.dispatch;
			const ComputeDispatchTrace::Scope origin(dispatch.origin);
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note);
			ExecuteDispatchDirect(operation, dispatch.thread_group_x, dispatch.thread_group_y,
			                      dispatch.thread_group_z, dispatch.mode);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DispatchIndirect: {
			const ComputeDispatchTrace::Scope origin(operation.dispatch.origin);
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note);
			ExecuteDispatchIndirect(operation);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::Callback:
			if (operation.callback) {
				operation.callback();
			}
			break;
	}
	crumb.reset();
	if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
		(void)copies->Flush();
	}
}

void CommandProcessor::BindState(const GpuRegisterState& state) {
	GetScheduler().Begin(*state.context, *state.user_config, *state.shaders);
}

void CommandProcessor::BufferInit() {
	if (m_pipeline == nullptr) {
		Emit(MakeOperation(GpuOperationKind::Callback));
	}
}

bool GuestGpu::ShouldCoalesceFlush(uint64_t tick) noexcept {
	constexpr uint32_t MaxCoalescedFlushes = 8;
	constexpr int64_t  MaxCoalesceNs       = 1'000'000;
	if (!m_pipelined) {
		return false;
	}
	if (m_coalesce_tick != tick) {
		m_coalesce_tick     = tick;
		m_coalesced_flushes = 0;
		m_coalesce_start_ns = 0;
	}
	if (m_latest_flush_sequence.load(std::memory_order_acquire) <= m_executing_sequence) {
		m_coalesced_flushes = 0;
		m_coalesce_start_ns = 0;
		return false;
	}
	const auto now = Common::SteadyNs();
	if (m_coalesced_flushes == 0) {
		m_coalesce_start_ns = now;
	}
	if (m_coalesced_flushes >= MaxCoalescedFlushes || now - m_coalesce_start_ns >= MaxCoalesceNs) {
		m_coalesced_flushes = 0;
		m_coalesce_start_ns = 0;
		return false;
	}
	++m_coalesced_flushes;
	return true;
}

void CommandProcessor::BufferFlush(bool force) {
	const auto sequence = EmitCallback([this, force] {
		auto& scheduler = GetScheduler();
		if (!scheduler.HasWorkOnCurrentTick()) {
			return;
		}
		if (!force && m_pipeline != nullptr &&
		    m_pipeline->ShouldCoalesceFlush(scheduler.CurrentTick())) {
			return;
		}
		KYTY_FRAME_STAGE(GuestFlush);
		scheduler.Flush();
	}, {}, GuestMemoryEffects::Tracked);
	if (m_pipeline != nullptr) {
		m_pipeline->NoteFlushEmitted(sequence);
	}
}

void CommandProcessor::BufferWait() {
	EmitCallback([this] {
		KYTY_FRAME_STAGE(Sync);
		GetScheduler().Finish();
	});
}

void CommandProcessor::RunGarbageCollector() {
	EmitCallback([this] { m_renderer.RunGarbageCollector(); });
}

#if defined(ANYPS5_KYTY)
void CommandProcessor::WaitForRewind(bool valid, const uint32_t* control) {
	if (!valid && control != nullptr && g_current_execution != nullptr && !g_current_execution->m_rewind_polled) {
		const auto address = reinterpret_cast<uint64_t>(control);
		constexpr auto bytes = sizeof(*control);
		const bool pending = m_pipeline != nullptr &&
		    (m_pipeline->m_executed.Load() < m_pipeline->m_untracked_guest_write ||
		     m_pipeline->FindPendingWrite(address, bytes) != nullptr);
		const bool gpu_writable = GuestRange {address, bytes}.Valid() &&
		    (m_renderer.GetBufferCache().IndirectWritesPending() ||
		     m_renderer.GetTextureCache().MayHoldGpuModifiedImages(address, bytes) ||
		     LibKernel::Memory::MayHaveGpuBytesAhead(address, bytes));
		if (!pending && !gpu_writable && !GetScheduler().HasPendingGuestOperations(address, bytes)) {
			Common::SpinWait spin(std::chrono::microseconds(20));
			const auto value = g_current_execution->PollRewindOnce(*control, [&] { return spin.Spin(); });
			EXIT_NOT_IMPLEMENTED((value & ~0x81000000u) != 0);
			valid = (value & 0x80000000u) != 0u;
		}
	}
	if (!valid) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->NoteBlockedRewind(reinterpret_cast<uint64_t>(control));
		}
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#else
void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#endif

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

bool CommandProcessor::WaitForLabelOnCpu(bool write_data) {
	if (m_label_write_sequence != 0) {
		if (m_label_write_recorded.load(std::memory_order_acquire) < m_label_write_sequence) {
			SuspendPm4();
			return false;
		}
		m_label_dependency_tick = std::max(m_label_dependency_tick, m_label_write_tick.load(std::memory_order_relaxed));
		m_label_write_sequence = 0;
	}
	const auto tick = m_label_dependency_tick;
	if (tick == 0) return true;
	auto& scheduler = GetScheduler();
	if (scheduler.IsFree(tick) && !scheduler.PriorityOperationsPendingThrough(tick)) {
		m_label_dependency_tick = 0;
		return true;
	}
	if (tick == scheduler.CurrentTick() && m_label_flush_tick != tick) {
		m_label_flush_tick = tick;
		g_current_execution->m_label_flush_queued = true;
		EmitCallback([this, tick, write_data] {
			KYTY_FRAME_STAGE(Label);
			if (GetScheduler().CurrentTick() == tick) {
				using Counter = Common::FrameProfile::Counter;
				Common::FrameProfile::Count(write_data ? Counter::LabelSubmitCpuWrite : Counter::LabelSubmitCpuDependency);
				GetScheduler().Flush();
			}
		});
	}
	SuspendPm4();
	return false;
}

static bool HasWaitImage(TextureCache& textures, uint64_t address, uint32_t bytes) {
	return textures.IsRegionRegistered(address, bytes);
}

void CommandProcessor::RecordWaitPoint(uint64_t address, uint32_t bytes, uint64_t tick) {
	GetScheduler().RecordLabelWaitBarrier();
	if (tick != 0) m_renderer.GetBufferCache().NoteWaitLabel(address, bytes, tick);
}

void CommandProcessor::SampleWait(const std::shared_ptr<Pm4Execution::WaitProbe>& probe) {
	KYTY_FRAME_STAGE(Label);
	using Result = Pm4Execution::WaitResult;
	using Counter = Common::FrameProfile::Counter;
	auto& scheduler = GetScheduler();
	auto& buffers = m_renderer.GetBufferCache();
	auto* const notifier = m_pipeline != nullptr ? m_pipeline : g_gpu_state;
	const auto [address, reference, mask, bytes, function, wait] = probe->condition;
	probe->flushed_sample = false;
	scheduler.PopPendingOperations();
	probe->dependency_tick = std::max(probe->dependency_tick, m_label_write_tick.load(std::memory_order_relaxed));
	const bool valid = GuestRange {address, bytes}.Valid();
	std::optional<CommandScheduler::PendingLabel> label;
	if (wait && valid && m_pipeline != nullptr) {
		label = scheduler.FindPendingLabel(address, bytes);
		if (label && TestWaitRegMemValue(label->value, reference, mask, function) &&
		    (label->gpu_ordered || !buffers.HasGpuDirtyBytes(address, bytes)) &&
		    !HasWaitImage(m_renderer.GetTextureCache(), address, bytes)) {
			if (label->gpu_ordered) {
				GetScheduler().RecordLabelWaitBarrier();
			} else {
				RecordWaitPoint(address, bytes, label->tick);
			}
			Common::FrameProfile::Count(IsAsyncComputeQueue() ? Counter::LabelGpuCompute : Counter::LabelGpuGraphics);
			if (label->producer == CommandScheduler::LabelProducer::WriteData) {
				Common::FrameProfile::Count(Counter::LabelGpuWrite);
			} else if (label->producer == CommandScheduler::LabelProducer::DmaData) {
				Common::FrameProfile::Count(Counter::LabelGpuDma);
			}
			probe->dependency_tick = std::max(probe->dependency_tick, label->tick);
			probe->result.store(Result::Passed, std::memory_order_release);
			if (notifier != nullptr) notifier->NotifyLabelProgress();
			return;
		}
	}
	const auto pending = scheduler.PendingGuestTick(address, bytes);
	const bool cached = valid && buffers.MayBeGpuModified(address, bytes);
	const bool image = valid && m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes);
	bool dirty = cached && buffers.HasGpuDirtyBytes(address, bytes);
	if (const auto tick = probe->dependency_tick; tick != 0 && !wait) {
		if (!scheduler.IsFree(tick) || scheduler.PriorityOperationsPendingThrough(tick)) {
			probe->compare_valid = false;
			if (tick == scheduler.CurrentTick()) {
				Common::FrameProfile::Count(Counter::LabelSubmitCpuDependency);
				scheduler.Flush();
				probe->flushed = true;
				probe->flushed_sample = true;
			}
			probe->result.store(Result::Retry, std::memory_order_release);
			if (notifier != nullptr) notifier->NotifyLabelProgress();
			return;
		}
		probe->dependency_tick = 0;
	}
	if (pending != 0) {
		probe->compare_valid = false;
		if (pending == scheduler.CurrentTick()) {
			auto counter = Counter::LabelSubmitPending;
			if (label) {
				counter = label->producer == CommandScheduler::LabelProducer::ReleaseMem
				              ? Counter::LabelSubmitRelease : Counter::LabelSubmitWrite;
			}
			Common::FrameProfile::Count(counter);
			scheduler.Flush();
			probe->flushed = true;
			probe->flushed_sample = true;
		}
		probe->result.store(Result::Retry, std::memory_order_release);
		if (notifier != nullptr) notifier->NotifyLabelProgress();
		return;
	}
	if (dirty && !image) {
		m_renderer.CollectHotPageWrites(address, bytes);
		buffers.MaterializeWaitLabels(address, bytes);
		dirty = buffers.HasGpuDirtyBytes(address, bytes);
	}
	if (dirty && !image) {
		if (!probe->counted_shader) {
			probe->counted_shader = true;
			Common::FrameProfile::Count(Counter::CpWaitShaderBytes);
		}
		const auto cpu_epoch     = buffers.CpuModificationEpoch(address, bytes);
		const auto backing_epoch = LibKernel::Memory::BackingEpoch();
		const bool unchanged     = probe->compare_valid &&
		    probe->compare_cpu_epoch != 0 &&
		    cpu_epoch == probe->compare_cpu_epoch &&
		    backing_epoch == probe->compare_backing_epoch &&
		    buffers.DeviceAddressWriteEpoch() == probe->compare_bda_epoch &&
		    buffers.RegistrationEpoch() == probe->compare_register_epoch &&
		    !buffers.IsRegionCpuDirty(address, bytes) &&
		    buffers.GpuUnwrittenSince(probe->compare_gpu_write_gen, address, bytes);
		if (unchanged) {
			if (wait) {
				probe->host_retry = std::chrono::steady_clock::now() +
				                    std::chrono::microseconds(ExternalLabelPollUs);
			}
			probe->result.store(Result::Failed, std::memory_order_release);
			if (notifier != nullptr) notifier->NotifyLabelProgress();
			return;
		}
		if (!m_wait_output || m_wait_output.use_count() != 1) {
			m_wait_output = std::make_shared<Buffer>(m_renderer.GetGraphics(), scheduler, MemoryUsage::Download, 0,
			                                         vk::BufferUsageFlagBits::eStorageBuffer, sizeof(uint32_t));
		}
		buffers.CompareWaitLabel(address, bytes, reference, mask, function, *m_wait_output);
		probe->compare_gpu_write_gen  = buffers.GpuWriteGeneration();
		probe->compare_bda_epoch      = buffers.DeviceAddressWriteEpoch();
		probe->compare_cpu_epoch      = buffers.CpuModificationEpoch(address, bytes);
		probe->compare_register_epoch = buffers.RegistrationEpoch();
		probe->compare_backing_epoch  = LibKernel::Memory::BackingEpoch();
		probe->compare_valid          = true;
		probe->flushed                = true;
		probe->flushed_sample         = true;
		scheduler.DeferHostOperation([output = m_wait_output, probe, notifier] {
			output->Invalidate(0, sizeof(uint32_t));
			uint32_t passed;
			std::memcpy(&passed, output->Mapped().data(), sizeof(passed));
			if (!passed && probe->condition.wait) {
				probe->host_retry = std::chrono::steady_clock::now() +
				                    std::chrono::microseconds(ExternalLabelPollUs);
			}
			probe->result.store(passed ? Result::Passed : Result::Failed, std::memory_order_release);
			if (notifier != nullptr) notifier->NotifyLabelProgress();
		}, true);
		Common::FrameProfile::Count(Counter::LabelSubmitCompare);
		if (notifier != nullptr) notifier->NoteLabelCompareSubmit();
		scheduler.Flush();
		return;
	}
	probe->compare_valid = false;
	uint64_t value = 0;
	const void* source = cached && !image ? LibKernel::Memory::FindBackingPointer(address, bytes) : nullptr;
	CopyFromGuest(&value, source ? source : reinterpret_cast<const void*>(address), bytes);
	const bool passed = TestWaitRegMemValue(value, reference, mask, function);
	if (wait && !passed && !probe->flushed && scheduler.Active()) {
		Common::FrameProfile::Count(Counter::LabelSubmitHost);
		scheduler.Flush();
		probe->flushed = true;
		probe->flushed_sample = true;
	}
	if (wait && !passed) {
		probe->host_retry = std::chrono::steady_clock::now() + std::chrono::microseconds(ExternalLabelPollUs);
	}
	probe->result.store(passed ? Result::Passed : Result::Failed, std::memory_order_release);
	if (notifier != nullptr) notifier->NotifyLabelProgress();
}

std::optional<bool> CommandProcessor::CompareMemory(uint64_t address, uint32_t bytes, uint64_t reference,
                                                    uint64_t mask, uint32_t function, bool wait) {
	using Result = Pm4Execution::WaitResult;
	const Pm4Execution::WaitCondition condition {address, reference, mask, bytes, function, wait};
	auto& probe = g_current_execution->m_wait_probe;
	using Counter = Common::FrameProfile::Counter;
	if (probe && probe->condition == condition && probe->execution_sequence != 0) {
		if (m_pipeline->m_executed.Load() < probe->execution_sequence) {
			m_pipeline->NotifyAfterExecution(probe->execution_sequence);
			SuspendPm4();
			return std::nullopt;
		}
		probe.reset();
	}
	if (!probe || probe->condition != condition) {
		probe.reset();
		const bool count_instruction = !std::exchange(g_current_execution->m_compare_counted, true);
		if (count_instruction) {
			Common::FrameProfile::Count(wait ? Counter::CpWaitInstr : Counter::CpDecisionInstr);
			if (!wait) Common::FrameProfile::Count(Counter::LabelDecision);
		}
		if (function == 0) return true;
		const auto* writer = m_pipeline != nullptr ? m_pipeline->FindPendingWrite(address, bytes) : nullptr;
		if (writer && writer->known && writer->address <= address &&
		    address + bytes <= writer->address + writer->size) {
			uint64_t value = 0;
			std::memcpy(&value, writer->Bytes() + (address - writer->address), bytes);
			const bool passed = TestWaitRegMemValue(value, reference, mask, function);
			if (count_instruction && wait) {
				Common::FrameProfile::Count(passed ? Counter::CpWaitKnownTrue : Counter::CpWaitKnownFalse);
				Common::FrameProfile::Count(writer->queue == m_pipeline->m_current_queue
				                                ? Counter::CpWaitKnownSameQueue : Counter::CpWaitKnownOtherQueue);
				switch (writer->source) {
					case GpuWriteSource::ReleaseMem: Common::FrameProfile::Count(Counter::CpWaitReleaseMem); break;
					case GpuWriteSource::WriteData: Common::FrameProfile::Count(Counter::CpWaitWriteData); break;
					case GpuWriteSource::DmaData: Common::FrameProfile::Count(Counter::CpWaitDmaData); break;
					default: break;
				}
			} else if (count_instruction) {
				Common::FrameProfile::Count(Counter::CpDecisionKnown);
			}
			if ((passed || !wait) && writer->publication &&
			    writer->sequence >= m_pipeline->m_untracked_guest_write &&
			    GuestRange {address, bytes}.Valid() &&
			    !HasWaitImage(m_renderer.GetTextureCache(), address, bytes)) {
				const auto sequence = m_pipeline->NextSequence();
				m_label_write_sequence = sequence;
				EmitCallback([this, address, bytes, sequence] {
					auto& scheduler = GetScheduler();
					const auto pending = scheduler.PendingGuestTick(address, bytes);
					const auto label = scheduler.FindPendingLabel(address, bytes);
					const bool gpu_ordered = label && label->gpu_ordered;
					if ((!label && pending != 0) ||
					    (!gpu_ordered && m_renderer.GetBufferCache().HasGpuDirtyBytes(address, bytes)) ||
					    HasWaitImage(m_renderer.GetTextureCache(), address, bytes)) {
						Common::FrameProfile::Count(Counter::CpWaitFallback);
						if (pending != 0) {
							scheduler.Wait(pending);
							scheduler.WaitPriorityOperations(pending);
							scheduler.PopPendingOperations(true);
						}
					}
					if (gpu_ordered) {
						GetScheduler().RecordLabelWaitBarrier();
					} else {
						RecordWaitPoint(address, bytes, label ? label->tick : 0);
					}
					const auto tick = std::max(label ? label->tick : 0, m_label_write_tick.load(std::memory_order_relaxed));
					m_label_write_tick.store(tick, std::memory_order_relaxed);
					m_label_write_recorded.store(sequence, std::memory_order_release);
					m_pipeline->NotifyLabelProgress();
				}, {}, GuestMemoryEffects::Tracked);
				Common::FrameProfile::Count(Counter::CpWaitPoint);
				return passed;
			}
		} else if (count_instruction && wait) {
			Common::FrameProfile::Count(writer ? Counter::CpWaitUnknownValue : Counter::CpWaitNoWriter);
		}
		if (!wait && !WaitForLabelOnCpu()) return std::nullopt;
		const auto required = m_pipeline != nullptr ? m_pipeline->m_untracked_guest_write : 0;
		const bool ready = m_pipeline != nullptr && m_pipeline->m_executed.Load() >= required;
		if (!writer && m_pipeline &&
		    (wait || (m_label_dependency_tick == 0 && m_label_write_sequence == 0)) &&
		    GuestRange {address, bytes}.Valid() && !GetScheduler().HasPendingGuestOperations(address, bytes) &&
		    !m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes) &&
		    !LibKernel::Memory::MayFaultOnGpuRead(address, bytes)) {
			if (const auto* backing = LibKernel::Memory::FindBackingPointer(address, bytes)) {
				uint64_t value = 0;
				CopyFromGuest(&value, backing, bytes);
				const bool passed = TestWaitRegMemValue(value, reference, mask, function);
				if (passed || !wait) {
					if (ready) {
						if (wait) Common::FrameProfile::Count(Counter::CpWaitHostReady);
						return passed;
					}
					if (wait && !ready) {
						probe = std::make_shared<Pm4Execution::WaitProbe>();
						probe->condition = condition;
						probe->execution_sequence = required;
						m_pipeline->NotifyAfterExecution(required);
						Common::FrameProfile::Count(Counter::CpWaitExecution);
						SuspendPm4();
						return std::nullopt;
					}
				}
			}
		}
		probe = std::make_shared<Pm4Execution::WaitProbe>();
		probe->condition = condition;
		probe->dependency_tick = m_label_dependency_tick;
	} else {
		const auto previous = probe->result.load(std::memory_order_acquire);
		if (previous == Result::Passed || (previous == Result::Failed && !wait)) {
			m_label_dependency_tick = probe->dependency_tick;
			probe.reset();
			return previous == Result::Passed;
		}
		const bool other_progress = previous == Result::Failed && probe->compare_valid && g_gpu_state != nullptr &&
		                            g_gpu_state->ProgressEpoch() != probe->sampled_progress_epoch;
		if (previous == Result::Pending ||
		    (previous == Result::Failed && g_gpu_state != nullptr && !other_progress &&
		     std::chrono::steady_clock::now() < probe->host_retry)) {
			SuspendPm4();
			return std::nullopt;
		}
		probe->result.store(Result::Pending, std::memory_order_relaxed);
	}
	probe->sampled_progress_epoch = g_gpu_state != nullptr ? g_gpu_state->ProgressEpoch() : 0;
	if (m_pipeline != nullptr) {
		EmitCallback([this, probe] { SampleWait(probe); }, {}, GuestMemoryEffects::Tracked);
	} else {
		SampleWait(probe);
	}
	const auto sampled = probe->result.load(std::memory_order_acquire);
	if (sampled == Result::Passed || (sampled == Result::Failed && !wait)) {
		m_label_dependency_tick = probe->dependency_tick;
		probe.reset();
		return sampled == Result::Passed;
	}
	SuspendPm4();
	return std::nullopt;
}

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	EXIT_NOT_IMPLEMENTED(func > 6);
	if (CompareMemory(reinterpret_cast<uint64_t>(addr), sizeof(T), ref, mask, func, true).value_or(false)) {
		m_wait_since_operation = true;
		m_renderer.CollectHotPageWrites();
	} else {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T), ref, mask,
			                             func);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T));
#endif
		}
	}
}

void CommandProcessor::YieldIfWaitedOn(uint64_t address, uint64_t size) {
	if (g_gpu_state != nullptr && g_current_execution != nullptr &&
	    g_gpu_state->OtherQueueWaitsOn(address, size)) {
		g_current_execution->m_yield = true;
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
		YieldIfWaitedOn(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
	} else if (*counter == 0) {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter), 0,
			                             ~uint64_t {0}, 6);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
#endif
		}
		SuspendPm4();
	} else {
		(*counter)--;
		m_renderer.CollectHotPageWrites();
	}
}

void CommandProcessor::WriteData(uint64_t address, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		case 10:
		case 11:
			if ((write_control >> 30u) > 1u) {
				EXIT("unsupported writeData engine 0x%02" PRIx32 "\n", write_control >> 30u);
			}
			break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}
	if (dw_num == 0) {
		return;
	}
	if (dst_sel == 6) {
		EmitCallback([this, address, src, dw_num, write_one_address] {
			auto& buffers = m_renderer.GetBufferCache();
			auto  offset  = address;
			for (uint32_t i = 0; i < dw_num; i++, offset += !write_one_address) {
				buffers.FillBuffer((offset & 0xffffu) * 4u, 4u, src[i], true);
			}
		});
		return;
	}
	auto* dst = reinterpret_cast<uint32_t*>(address);
	const uint32_t bytes = (write_one_address ? 1u : dw_num) * sizeof(uint32_t);
	const auto* data = write_one_address ? src + dw_num - 1 : src;
	const GpuGuestWrite write {.address = address, .bytes = bytes, .data = data, .known = true};
	if (TryDeferLabelWrite(write, GpuWriteSource::WriteData)) return;
	if (!WaitForLabelOnCpu(true)) return;

	const auto sequence = EmitCallback([this, dst, src, dw_num, write_one_address] {
		ExecuteWriteData(dst, src, dw_num, write_one_address);
	}, write, GuestMemoryEffects::Tracked);
	NoteGuestWrite(sequence, address, bytes, data, {}, GpuWriteSource::WriteData);
}

bool CommandProcessor::TryDeferLabelWrite(GpuGuestWrite write, GpuWriteSource source, bool repeat_word) {
	const auto [address, bytes] = std::pair {write.address, write.bytes};
	constexpr uint32_t MaxDeferredWriteBytes = 4096;
	if (m_pipeline == nullptr || bytes == 0 || bytes > MaxDeferredWriteBytes || ((address | bytes) & 3u) != 0 ||
	    !GuestRange {address, bytes}.Valid() ||
	    (m_label_dependency_tick == 0 && m_label_write_sequence == 0 &&
	     m_pipeline->FindPendingWrite(address, bytes) == nullptr &&
	     !GetScheduler().HasPendingGuestOperations(address, bytes)) ||
	    m_renderer.GetTextureCache().MayHoldImages(address, bytes) ||
	    LibKernel::Memory::FindBackingPointer(address, bytes) == nullptr) {
		return false;
	}

	if (bytes > sizeof(write.immediate)) {
		auto words = std::make_shared<std::vector<uint32_t>>(bytes / sizeof(uint32_t), write.immediate[0]);
		if (!repeat_word) CopyFromGuest(words->data(), write.data, bytes);
		write.owned = std::move(words);
	} else if (repeat_word) {
		write.immediate[1] = write.immediate[0];
	} else {
		CopyFromGuest(write.immediate.data(), write.data, bytes);
	}
	write.data = nullptr;
	write.publication = std::make_shared<std::atomic_bool>(false);
	const auto dependency = m_label_dependency_tick;
	const auto sequence = m_pipeline->NextSequence();
	m_label_write_sequence = sequence;
	EmitCallback([this, address, bytes, immediate = write.immediate, owned = write.owned,
	              publication = write.publication, dependency, sequence, source] {
		const auto* data = owned ? owned->data() : immediate.data();
		auto& scheduler = GetScheduler();
		auto& buffers = m_renderer.GetBufferCache();
		auto& textures = m_renderer.GetTextureCache();
		auto* dst = reinterpret_cast<uint32_t*>(address);
		const bool dma = source == GpuWriteSource::DmaData;
		uint64_t tick = 0;
		if (buffers.HasGpuDirtyBytes(address, bytes) || textures.MayHoldImages(address, bytes) ||
		    (dma && textures.IsMeta(address))) {
			const bool can_gpu_order = buffers.HasGpuDirtyBytes(address, bytes) &&
			    !textures.MayHoldImages(address, bytes) && (!dma || !textures.IsMeta(address)) &&
			    (!dma || buffers.IsRegionGpuModified(address, bytes)) &&
			    !scheduler.HasPendingGuestOperations(address, bytes);
			bool wrote_gpu = false;
			if (can_gpu_order) {
				if (dma) {
					buffers.FillBuffer(address, bytes, immediate[0], false);
					wrote_gpu = true;
				} else {
					wrote_gpu = buffers.TryWriteGpuOrderedData(address, data, bytes);
				}
			}
			if (wrote_gpu) {
				tick = scheduler.CurrentTick();
				g_deferred_labels.fetch_add(1, std::memory_order_relaxed);
				using Producer = CommandScheduler::LabelProducer;
				scheduler.DeferLabelWrite([this, owned, publication] {
					publication->store(true, std::memory_order_release);
					g_deferred_labels.fetch_sub(1, std::memory_order_release);
					m_pipeline->NotifyLabelProgress();
				}, address, std::span(data, bytes / sizeof(uint32_t)),
				   dma ? Producer::DmaData : Producer::WriteData, true);
				Common::FrameProfile::Count(Common::FrameProfile::Counter::LabelDeferredWrite);
			} else {
				const auto required = std::max(dependency, m_label_write_tick.load(std::memory_order_relaxed));
				if (required != 0 &&
				    (!scheduler.IsFree(required) || scheduler.PriorityOperationsPendingThrough(required))) {
					KYTY_FRAME_STAGE(Label);
					if (required == scheduler.CurrentTick()) {
						Common::FrameProfile::Count(Common::FrameProfile::Counter::LabelSubmitCpuWrite);
					}
					scheduler.Wait(required);
					scheduler.WaitPriorityOperations(required);
				}
				if (dma) {
					ExecuteDmaData(false, address, 2, false, immediate[0], bytes);
				} else {
					ExecuteWriteData(dst, data, bytes / sizeof(uint32_t), false);
				}
				publication->store(true, std::memory_order_release);
			}
		} else {
			tick = scheduler.CurrentTick();
			g_deferred_labels.fetch_add(1, std::memory_order_relaxed);
			using Producer = CommandScheduler::LabelProducer;
			scheduler.DeferLabelWrite([this, dst, bytes, immediate, owned, publication] {
				m_renderer.WriteFromCompletion(dst, owned ? owned->data() : immediate.data(), bytes);
				publication->store(true, std::memory_order_release);
				g_deferred_labels.fetch_sub(1, std::memory_order_release);
				m_pipeline->NotifyLabelProgress();
			}, address, std::span(data, bytes / sizeof(uint32_t)), dma ? Producer::DmaData : Producer::WriteData);
			if (dma && (immediate[0] & 0xfu) == 0) textures.DropPendingMetaClears(address, bytes);
			buffers.NoteWaitLabel(address, bytes, tick);
			Common::FrameProfile::Count(Common::FrameProfile::Counter::LabelDeferredWrite);
		}
		m_label_write_tick.store(tick, std::memory_order_relaxed);
		m_label_write_recorded.store(sequence, std::memory_order_release);
		m_pipeline->NotifyLabelProgress();
	}, write, GuestMemoryEffects::Tracked);
	NoteGuestWrite(sequence, address, bytes, write.Words().data(), write.publication, source, write.owned);
	return true;
}

void CommandProcessor::ExecuteWriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num,
                                        bool write_one_address) {
	const auto* data = write_one_address ? src + dw_num - 1 : src;
	const auto bytes = uint64_t {write_one_address ? 1u : dw_num} * sizeof(uint32_t);
#if defined(ANYPS5_KYTY)
	SettlePendingLabels(GetScheduler(), reinterpret_cast<uint64_t>(dst), bytes);
#endif
	if (m_renderer.WriteAroundGpuWrites(dst, data, bytes)) {
		LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
		return;
	}
	m_renderer.PrepareGpuWrite(dst, bytes);
	auto* output = static_cast<volatile uint32_t*>(dst);
	for (uint32_t i = 0; i < dw_num; i++) {
		*output = src[i];
		output += !write_one_address;
	}
	LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const bool valid = GuestRange {dst_address, num_bytes}.Valid();
	const auto publication = m_pipeline != nullptr ? std::make_shared<std::atomic_bool>(false) : nullptr;
	const auto dependency = m_label_dependency_tick;
	const auto sequence = m_pipeline != nullptr ? m_pipeline->NextSequence() : 0;
	if (publication) m_label_write_sequence = sequence;
	EmitCallback([this, dst_address, num_bytes, valid, publication, dependency, sequence] {
		auto& scheduler = GetScheduler();
		auto& buffers = m_renderer.GetBufferCache();
		auto* address = reinterpret_cast<void*>(dst_address);
		const auto record = [this, sequence](uint64_t tick) {
			if (sequence != 0) {
				m_label_write_tick.store(tick, std::memory_order_relaxed);
				m_label_write_recorded.store(sequence, std::memory_order_release);
				m_pipeline->NotifyLabelProgress();
			}
		};
		const auto done = [this, publication] {
			if (publication) {
				publication->store(true, std::memory_order_release);
				m_pipeline->NotifyLabelProgress();
			}
		};
		if (valid && !buffers.HasGpuDirtyBytes(dst_address, num_bytes) &&
		    !m_renderer.GetTextureCache().MayHoldImages(dst_address, num_bytes) &&
		    LibKernel::Memory::FindBackingPointer(dst_address, num_bytes) != nullptr) {
			g_deferred_labels.fetch_add(1, std::memory_order_relaxed);
			scheduler.DeferPriorityOperation([this, address, num_bytes, done] {
				const auto value = Sync::ReadReferenceClock();
				m_renderer.WriteFromCompletion(address, &value, num_bytes);
				done();
				g_deferred_labels.fetch_sub(1, std::memory_order_release);
			}, dst_address, num_bytes);
			buffers.NoteWaitLabel(dst_address, num_bytes, scheduler.CurrentTick());
			record(scheduler.CurrentTick());
			if (m_pipeline == nullptr) {
				KYTY_FRAME_STAGE(Eop);
				scheduler.Flush();
			}
			return;
		}
		const auto required = std::max(dependency, m_label_write_tick.load(std::memory_order_relaxed));
		if (required != 0) {
			scheduler.Wait(required);
			scheduler.WaitPriorityOperations(required);
		}
#if defined(ANYPS5_KYTY)
		SettlePendingLabels(scheduler, dst_address, num_bytes);
#endif
		const auto value = Sync::ReadReferenceClock();
		m_renderer.PrepareGpuWrite(address, num_bytes);
		std::memcpy(address, &value, num_bytes);
		LibKernel::Memory::NoteEmulatorWrite(dst_address, num_bytes);
		done();
		record(0);
	}, {.address = dst_address, .bytes = num_bytes, .publication = publication},
	   GuestMemoryEffects::Tracked);
	NoteGuestWrite(sequence, dst_address, num_bytes, nullptr, publication, GpuWriteSource::Clock);
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	bool src_gds = false;
	if (src_sel != 2) {
		if (!decode_gds(src_sel, src_gds)) {
			EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
		}
		if (src_gds && dst_gds) {
			EXIT("unsupported dmaData GDS-to-GDS copy\n");
		}
	}
	if (!dst_gds && src_sel == 2 &&
	    TryDeferLabelWrite({.address = dst_address_or_offset, .bytes = num_bytes,
	                        .immediate = {static_cast<uint32_t>(src_address_or_offset_or_immediate)},
	                        .known = true}, GpuWriteSource::DmaData, true)) {
		return;
	}
	const auto dependency = m_label_dependency_tick;
	const auto sequence = EmitCallback([=, this] {
		ExecuteDmaData(dst_gds, dst_address_or_offset, src_sel, src_gds,
		               src_address_or_offset_or_immediate, num_bytes, dependency);
	});
	if (!dst_gds) {
		NoteGuestWrite(sequence, dst_address_or_offset, num_bytes);
	}
}

void CommandProcessor::ExecuteDmaData(bool dst_gds, uint64_t dst_address_or_offset,
                                      uint8_t src_sel, bool src_gds,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes, uint64_t label_dependency_tick) {
	const auto required =
	    std::max(label_dependency_tick, m_label_write_tick.load(std::memory_order_relaxed));
#if defined(ANYPS5_KYTY)
	if (!dst_gds) SettlePendingLabels(GetScheduler(), dst_address_or_offset, num_bytes);
	if (src_sel != 2 && !src_gds) {
		SettlePendingLabels(GetScheduler(), src_address_or_offset_or_immediate, num_bytes);
	}
#endif
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds,
		    required);
		return;
	}
	if (!src_gds) {
		m_renderer.GetOcclusionQueries().WaitForCounters(src_address_or_offset_or_immediate,
		                                                 num_bytes);
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds, required);
}

void GuestGpu::Enqueue(Submission submission) {
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting || !m_accepting_submissions);
	if (submission.queue_id == 0 && submission.type == SubmissionType::Commands) {
		if (Scout::Running()) {
			submission.scout_sequence = ++m_scout_sequence;
		}
	}
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::NotifyLabelProgress() {
	Common::LockGuard lock(m_queue_mutex);
	m_label_progress = true;
	m_work_available.Signal();
}

void GuestGpu::WaitForIdle() {
	(void)WaitForIdleUntil(std::chrono::steady_clock::time_point::max());
}

bool GuestGpu::WaitForIdleUntil(std::chrono::steady_clock::time_point deadline) {
	using Clock = std::chrono::steady_clock;
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	const bool unlimited = deadline == Clock::time_point::max();
	uint64_t target = 0;
	{
		Common::LockGuard lock(m_queue_mutex);
		while (m_processing || !m_commands.empty() || m_submission_count != 0) {
			if (unlimited) {
				m_idle.Wait(&m_queue_mutex);
			} else {
				const auto now = Clock::now();
				if (now >= deadline) return false;
				const auto remaining = std::chrono::ceil<std::chrono::microseconds>(deadline - now).count();
				m_idle.WaitFor(&m_queue_mutex, static_cast<uint32_t>(std::min<int64_t>(remaining, 100000)));
			}
		}
		target = m_emitted;
	}
	if (!m_pipelined) return true;
	if (unlimited) {
		WaitForExecution(target);
		return true;
	}
	while (m_executed.Load() < target) {
		const auto now = Clock::now();
		if (now >= deadline) return false;
		std::this_thread::sleep_until(std::min(deadline, now + std::chrono::milliseconds(1)));
	}
	return true;
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	g_gpu_thread = !gpu->m_pipelined;
	g_cp_thread  = gpu->m_pipelined;
	g_gpu_state  = gpu;
	if (gpu->m_pipelined) {
		Config::ConfigureGpuStageThread(Config::GpuStageThread::CommandProcessor);
	}

	for (;;) {
		Submission submission;
		Common::UniqueFunction<void> command;
		bool should_stop = false;
		if (gpu->m_pipelined) {
			bool     no_work = false;
			uint64_t epoch   = 0;
			{
				Common::LockGuard lock(gpu->m_queue_mutex);
				no_work = gpu->m_commands.empty() && gpu->m_submission_count == 0 &&
				          !gpu->m_stopping;
			}
			if (no_work) {
				{
					Common::LockGuard lock(gpu->m_queue_mutex);
					epoch = gpu->m_work_epoch.load(std::memory_order_acquire);
					if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
						gpu->m_processing = false;
						gpu->m_idle.SignalAll();
					}
				}
				Common::SpinWait spin;
				while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch && spin.Spin()) {
				}
			}
		}
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				KYTY_FRAME_STAGE(Idle);
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
			} else if (gpu->m_hold.load(std::memory_order_acquire) && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
				continue;
#endif
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					gpu->m_processing = false;
					if (!std::exchange(gpu->m_label_progress, false)) {
						const bool poll_external = std::ranges::any_of(gpu->m_queues, [](const auto& queue) {
							if (queue.empty()) return false;
							const auto& probe = queue.front().execution.m_wait_probe;
							return !probe || probe->result.load(std::memory_order_acquire) !=
							                     Pm4Execution::WaitResult::Pending;
						});
						KYTY_FRAME_STAGE(WaitLabel);
						if (poll_external) {
							gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, ExternalLabelPollUs);
						} else {
							gpu->m_work_available.Wait(&gpu->m_queue_mutex);
						}
					}
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
				gpu->m_in_submission = true;
#endif
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			if (gpu->m_pipelined) {
				gpu->StopExecution();
			}
			g_gpu_state  = nullptr;
			g_gpu_thread = false;
			g_cp_thread  = false;
			return;
		}

		if (command) {
			EXIT_IF(g_current_processor != nullptr);
			gpu->NoteProgress();
			if (gpu->m_pipelined) {
				gpu->m_gfx_cp->EmitHostCommand(std::move(command));
				continue;
			}
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				command();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			return gpu->Process(submission);
		}();
		if (complete) {
		}

		Common::LockGuard lock(gpu->m_queue_mutex);
#if defined(ANYPS5_KYTY)
		gpu->m_last_submission_sequence = gpu->m_emitted;
		gpu->m_in_submission = false;
		if (gpu->m_hold.load(std::memory_order_acquire)) {
			gpu->m_idle.SignalAll();
		}
#endif
		if (submission.yielded) {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (!complete) {
			submission.blocked = !submission.yielded;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (gpu->m_pipelined) {
			continue;
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

#if defined(ANYPS5_KYTY)
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size, uint64_t reference,
                               uint64_t mask, uint32_t function) {
#else
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size) {
#endif
	auto& range = m_wait_ranges[m_current_queue];
	if (range.begin == range.end) {
		m_waiting_queues++;
	}
	range = {address, address + size};
#if defined(ANYPS5_KYTY)
	RecordBlockedWait(address, reference, mask, function, static_cast<uint32_t>(size));
#endif
}
#if defined(ANYPS5_KYTY)

void GuestGpu::NoteBlockedRewind(uint64_t control) {
	RecordBlockedWait(control, 0, 0, 0, 0);
}

void GuestGpu::RecordBlockedWait(uint64_t address, uint64_t reference, uint64_t mask,
                                 uint32_t function, uint32_t bytes) {
	auto&      slot     = m_blocked_slots[m_current_queue];
	const auto sequence = slot.sequence.load(std::memory_order_relaxed);
	slot.sequence.store(sequence + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	slot.address.store(address, std::memory_order_relaxed);
	slot.reference.store(reference, std::memory_order_relaxed);
	slot.mask.store(mask, std::memory_order_relaxed);
	slot.shape.store(function | (uint64_t {bytes} << 32u), std::memory_order_relaxed);
	slot.sequence.store(sequence + 2, std::memory_order_release);
}

size_t GuestGpu::BlockedWaits(BlockedWait* waits, size_t capacity) const {
	size_t count = 0;
	for (uint32_t queue = 0; queue < QueueCount && count < capacity; queue++) {
		const auto& slot = m_blocked_slots[queue];
		for (int attempt = 0; attempt < 4; attempt++) {
			const auto before = slot.sequence.load(std::memory_order_acquire);
			if ((before & 1u) != 0) {
				continue;
			}
			BlockedWait wait;
			wait.address     = slot.address.load(std::memory_order_relaxed);
			wait.reference   = slot.reference.load(std::memory_order_relaxed);
			wait.mask        = slot.mask.load(std::memory_order_relaxed);
			const auto shape = slot.shape.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.sequence.load(std::memory_order_relaxed) != before) {
				continue;
			}
			if (wait.address != 0) {
				wait.function  = static_cast<uint32_t>(shape);
				wait.bytes     = static_cast<uint32_t>(shape >> 32u);
				wait.queue     = queue;
				waits[count++] = wait;
			}
			break;
		}
	}
	return count;
}

bool GuestGpu::HoldSubmissions(uint32_t timeout_ms) {
	EXIT_IF(IsGpuThread() || g_cp_thread);
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	uint64_t target = 0;
	{
		Common::LockGuard lock(m_queue_mutex);
		m_hold.store(true, std::memory_order_release);
		while (m_in_submission) {
			const auto now = std::chrono::steady_clock::now();
			if (now >= deadline) {
				m_hold.store(false, std::memory_order_release);
				m_work_epoch.fetch_add(1, std::memory_order_release);
				m_work_available.Signal();
				return false;
			}
			const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count();
			m_idle.WaitFor(&m_queue_mutex, static_cast<uint32_t>(std::min<int64_t>(remaining, 50)));
		}
		target = m_last_submission_sequence;
	}
	while (m_pipelined && m_executed.Load() < target) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline) {
			ReleaseSubmissions();
			return false;
		}
		std::this_thread::sleep_until(std::min(deadline, now + std::chrono::milliseconds(1)));
	}
	return true;
}

void GuestGpu::ReleaseSubmissions() {
	Common::LockGuard lock(m_queue_mutex);
	m_hold.store(false, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}
#endif

bool GuestGpu::OtherQueueWaitsOn(uint64_t address, uint64_t size) const {
	if (m_waiting_queues == 0) {
		return false;
	}
	for (uint32_t queue = 0; queue < QueueCount; queue++) {
		const auto& range = m_wait_ranges[queue];
		if (queue != m_current_queue && range.begin < address + size && address < range.end) {
			return true;
		}
	}
	return false;
}

bool GuestGpu::HasReadyCommands(std::optional<uint32_t> exclude_queue) {
	Common::LockGuard lock(m_queue_mutex);
	for (uint32_t id = 0; id < QueueCount; ++id) {
		if (exclude_queue && id == *exclude_queue) {
			continue;
		}
		const auto& queue = m_queues[id];
		if (!queue.empty() && !queue.front().blocked && queue.front().type == SubmissionType::Commands) {
			return true;
		}
	}
	return false;
}

void GuestGpu::ResetDeferredFlush() noexcept {
	m_deferred_flush_count    = 0;
	m_deferred_flush_start_ns = 0;
}

bool GuestGpu::CanDeferFlush(bool has_ready) noexcept {
	constexpr uint32_t MaxDeferredFlushes = 8;
	constexpr int64_t  MaxDeferredFlushNs = 1'000'000;
	if (!has_ready) {
		return false;
	}
	const auto now = Common::SteadyNs();
	if (m_deferred_flush_count == 0) {
		m_deferred_flush_start_ns = now;
	}
	if (m_deferred_flush_count >= MaxDeferredFlushes ||
	    now - m_deferred_flush_start_ns >= MaxDeferredFlushNs) {
		return false;
	}
	++m_deferred_flush_count;
	return true;
}

bool GuestGpu::Process(Submission& submission) {
	m_current_queue = submission.queue_id;
#if defined(ANYPS5_KYTY)
	if (m_blocked_slots[m_current_queue].address.load(std::memory_order_relaxed) != 0) {
		RecordBlockedWait(0, 0, 0, 0, 0);
	}
#endif
	if (auto& range = m_wait_ranges[m_current_queue]; range.begin != range.end) {
		range = {};
		m_waiting_queues--;
	}
	submission.yielded = false;
	auto& cp           = GetProcessor(submission.queue_id);

	cp.BufferInit();
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Commands: {
			if (submission.scout_sequence != 0) submission.execution.SetScoutSequence(submission.scout_sequence);
			const auto result  = cp.Process(submission.execution, submission.commands);
			complete           = result == Pm4ProcessResult::Complete;
			submission.yielded = result == Pm4ProcessResult::Yielded;
			m_batch_open |= submission.execution.MadeProgress();
			const auto& execution = submission.execution;
			const bool waiting_for_sample = execution.m_wait_probe || execution.m_register_read ||
			    execution.m_label_flush_queued ||
			    (!execution.m_buffer_stack.empty() && execution.m_buffer_stack.back().fetch_sequence != 0);
			const bool waiting_on_host = execution.m_wait_probe &&
			    execution.m_wait_probe->result.load(std::memory_order_acquire) == Pm4Execution::WaitResult::Failed;
			const bool waiting_on_rewind = !complete && execution.m_current_opcode == Pm4::IT_REWIND;
			if (waiting_on_host && execution.m_wait_probe->flushed_sample &&
			    ProgressEpoch() == execution.m_wait_probe->sampled_progress_epoch) {
				m_batch_open = false;
				ResetDeferredFlush();
			}
			const bool deferred_active = m_deferred_flush_count != 0;
			if (m_batch_open) {
				const bool can_defer_blocked = waiting_on_host || waiting_on_rewind;
				bool flush = false;
				if (submission.yielded) {
					flush = deferred_active && !CanDeferFlush(true);
				} else if (!waiting_for_sample && !complete && !waiting_on_rewind) {
					flush = true;
				} else if ((!waiting_for_sample && complete) || can_defer_blocked) {
					const bool ready =
					    HasReadyCommands(complete ? std::nullopt : std::optional<uint32_t> {m_current_queue});
					if (deferred_active || can_defer_blocked) {
						flush = !CanDeferFlush(ready);
					} else {
						flush = !ready;
					}
				}
				if (flush) {
					cp.BufferFlush(!complete || deferred_active);
					m_batch_open = false;
					ResetDeferredFlush();
				}
			}
#if defined(ANYPS5_KYTY)
			if (submission.execution.MadeProgress()) {
				submission.wait_flushed = 0;
			} else if (!complete && !submission.yielded && !waiting_for_sample) {
				const auto& range = m_wait_ranges[m_current_queue];
				if (range.begin != range.end) {
					const auto newest = m_renderer.GetCommandScheduler().NewestPendingGuestOperation(
					    range.begin, range.end - range.begin, submission.wait_flushed);
					if (newest != 0) {
						cp.BufferFlush();
						m_batch_open = false;
						ResetDeferredFlush();
						submission.wait_flushed = newest;
					}
				}
			}
#endif
			break;
		}
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint:
			cp.RunGarbageCollector();
			cp.EmitHostCommand([this, ready = m_suspend_point_ready] {
				m_renderer.GetCommandScheduler().DeferHostOperation([ready] { ready->release(); },
				                                                    true);
			});
#if defined(ANYPS5_KYTY)
			if (submission.frame_end) {
				cp.EmitHostCommand([this, frame = m_frame_ready] {
					m_renderer.GetCommandScheduler().DeferHostOperation([frame] { frame->release(); },
					                                                    true);
				});
			}
#endif
			cp.BufferFlush();
			m_batch_open = false;
			ResetDeferredFlush();
			cp.Reset();
			break;
	}

	return complete;
}

static std::atomic<uint64_t> g_guest_submissions {0};

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		m_submit_id = g_guest_submissions.fetch_add(1, std::memory_order_relaxed) + 1;
		m_renderer.CollectHotPageWrites();
		m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(commands.data()), commands.size_bytes());
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_yield         = false;
	execution.m_made_progress = false;
	execution.m_label_flush_queued = false;

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	ProcessPm4(execution);
	if (execution.m_buffer_stack.empty()) {
		return Pm4ProcessResult::Complete;
	}
	return execution.m_suspended ? Pm4ProcessResult::Blocked : Pm4ProcessResult::Yielded;
}

static void CompletePendingGuestWrites(CommandScheduler& scheduler, uint64_t address, uint64_t bytes) {
	if (scheduler.HasPendingGuestOperations(address, bytes)) {
		KYTY_FRAME_STAGE(Sync);
		scheduler.WaitGuestWrites(address, bytes);
	}
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain, bool dump) {
	EXIT_IF(g_current_execution == nullptr || !g_current_execution->m_next_buffer.commands.empty());
	const auto address = reinterpret_cast<uint64_t>(commands.data());
	const auto size = commands.size_bytes();
	auto sequence = std::exchange(m_fetch_sync_sequence, 0);
	if (sequence != 0 && GuestRange {address, size}.Valid()) {
		auto& buffers = m_renderer.GetBufferCache();
		const bool command_processor = GuestGpu::IsCommandProcessorThread();
		const bool buffer_readback = LibKernel::Memory::MayFaultOnGpuRead(address, size) ||
		    (command_processor && buffers.MayBeGpuModified(address, size) && buffers.IsRegionGpuModified(address, size));
		const bool needs_executor = m_pipeline->m_executed.Load() < sequence ||
		    GetScheduler().HasPendingGuestOperations(address, size) || m_renderer.GetTextureCache().IsRegionGpuModified(address, size);
		const bool can_readback_here = command_processor && buffer_readback && !needs_executor &&
		    m_pipeline->OrderedSequence(Common::AlignDown(address, TRACKER_PAGE_SIZE),
		                                Common::AlignUp(address + size, TRACKER_PAGE_SIZE)) <= m_pipeline->m_executed.Load();
		if (can_readback_here) {
			buffers.ReadMemory(address, size);
		} else if (needs_executor || buffer_readback) {
			sequence = EmitCallback([this, address, size] {
				CompletePendingGuestWrites(GetScheduler(), address, size);
				auto& cache = m_renderer.GetBufferCache();
				if (cache.MayBeGpuModified(address, size) && cache.IsRegionGpuModified(address, size)) {
					cache.ReadMemory(address, size);
				}
				m_renderer.GetTextureCache().FlushLazyReadback(address, size);
			});
		}
	}
	g_current_execution->m_next_buffer = {.commands = commands, .fetch_sequence = sequence, .indirect = true, .dump = dump};
	g_current_execution->m_chain = chain;
}

void CommandProcessor::SyncFetchWithExecution() {
	if (m_pipeline != nullptr) {
		m_fetch_sync_sequence = m_pipeline->NextSequence() - 1;
		m_pipeline->NoteOrderedSequence(m_fetch_sync_sequence);
	}
}

const uint32_t* CommandProcessor::StageIndirectRegisters(uint32_t opcode, const uint32_t* packet,
                                                         uint32_t packet_dw) {
	if ((opcode != Pm4::IT_SET_CONTEXT_REG_INDIRECT && opcode != Pm4::IT_SET_SH_REG_INDIRECT &&
	     opcode != Pm4::IT_SET_UCONFIG_REG_INDIRECT) ||
	    packet_dw < 5 || m_pipeline == nullptr) {
		return packet;
	}
	const auto     address = (uint64_t {packet[1]} & 0xfffffffcu) | (uint64_t {packet[2]} << 32u);
	const uint32_t count   = packet[4] & 0x3fffu;
	const uint64_t bytes   = uint64_t {count} * ((packet[3] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0 ? 8u : 4u);
	if (address == 0 || bytes == 0 || !GuestRange {address, bytes}.Valid()) return packet;
	const auto staged_packet = [&](const uint32_t* words) {
		const auto staged = reinterpret_cast<uint64_t>(words);
		std::copy_n(packet, m_indirect_packet.size(), m_indirect_packet.begin());
		m_indirect_packet[1] = static_cast<uint32_t>(staged) | (packet[1] & 3u);
		m_indirect_packet[2] = static_cast<uint32_t>(staged >> 32u);
		return m_indirect_packet.data();
	};
	if (const auto* write = m_pipeline->FindPendingWrite(address, bytes);
	    write && write->known && write->address <= address && address + bytes <= write->address + write->size) {
		m_indirect_stage.resize(bytes / sizeof(uint32_t));
		std::memcpy(m_indirect_stage.data(), write->Bytes() + (address - write->address), bytes);
		m_pipeline->NoteOrderedSequence(write->sequence);
		BufferCache::NoteStagedCommandProcessorRead();
		return staged_packet(m_indirect_stage.data());
	}
	auto& read = g_current_execution->m_register_read;
	if (read && std::equal(read->packet.begin(), read->packet.end(), packet)) {
		return m_pipeline->m_executed.Load() >= read->sequence ? staged_packet(read->words.data()) : nullptr;
	}
	const auto ordered = m_pipeline->OrderedSequence(address, address + bytes);
	auto& buffers = m_renderer.GetBufferCache();
	if (m_pipeline->m_executed.Load() >= ordered && !GetScheduler().HasPendingGuestOperations(address, bytes)) {
		if (!LibKernel::Memory::MayFaultOnGpuRead(address, bytes) &&
		    !m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes)) return packet;
		if (buffers.NeverGpuWritten(address, bytes) && !m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes)) {
			m_indirect_stage.resize(bytes / sizeof(uint32_t));
			if (LibKernel::Memory::TryReadBacking(address, m_indirect_stage.data(), bytes)) {
				BufferCache::NoteStagedCommandProcessorRead();
				return staged_packet(m_indirect_stage.data());
			}
		}
	}
	read = std::make_shared<Pm4Execution::RegisterRead>();
	read->words.resize(bytes / sizeof(uint32_t));
	std::copy_n(packet, read->packet.size(), read->packet.begin());
	read->sequence = EmitCallback([this, address, bytes, read] {
		CompletePendingGuestWrites(GetScheduler(), address, bytes);
		if (LibKernel::Memory::TryReadGpuCleanBacking(address, read->words.data(), bytes)) {
			BufferCache::NoteStagedCommandProcessorRead();
		} else {
			auto& buffers = m_renderer.GetBufferCache();
			if (!m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes) && buffers.IsRegionGpuModified(address, bytes)) {
				buffers.ReadMemory(address, bytes);
			}
			CopyFromGuest(read->words.data(), reinterpret_cast<const volatile void*>(address), bytes);
		}
	});
	return nullptr;
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	auto& execution = *g_current_execution;
	execution.m_suspended = true;
	if (!Common::FrameProfile::On() ||
	    execution.m_suspend_started != std::chrono::steady_clock::time_point{}) return;
	execution.m_suspend_started = std::chrono::steady_clock::now();
	using Counter = Common::FrameProfile::Counter;
	auto counter = Counter::CpSuspendOther;
	switch (execution.m_current_opcode) {
		case Pm4::IT_WAIT_REG_MEM:
		case Pm4::IT_WAIT_REG_MEM_64: counter = Counter::CpSuspendWaitRegMem; break;
		case Pm4::IT_MEM_SEMAPHORE: counter = Counter::CpSuspendMemSemaphore; break;
		case Pm4::IT_REWIND: counter = Counter::CpSuspendRewind; break;
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT: counter = Counter::CpSuspendIndirectRegister; break;
		case Pm4::IT_INDIRECT_BUFFER: counter = Counter::CpSuspendIndirectBuffer; break;
		case Pm4::IT_COND_EXEC: counter = Counter::CpSuspendConditional; break;
		case Pm4::IT_SET_PREDICATION: counter = Counter::CpSuspendPredication; break;
		case Pm4::IT_WRITE_DATA:
		case Pm4::IT_COPY_DATA:
		case Pm4::IT_DMA_DATA: counter = Counter::CpSuspendWrite; break;
		default: break;
	}
	Common::FrameProfile::Count(counter);
}

void CommandProcessor::ResumePm4(Pm4Execution& execution) {
	execution.m_compare_counted = false;
	execution.m_rewind_polled = false;
	const auto started = std::exchange(execution.m_suspend_started, {});
	if (started == std::chrono::steady_clock::time_point{}) return;
	using Counter = Common::FrameProfile::Counter;
	const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
	    std::chrono::steady_clock::now() - started).count();
	Common::FrameProfile::Count(Counter::CpSuspendUs, us);
	constexpr std::array limits {100, 250, 500, 1000, 2000, 4000, 8000};
	const auto bucket = std::upper_bound(limits.begin(), limits.end(), us) - limits.begin();
	Common::FrameProfile::Count(static_cast<Counter>(static_cast<unsigned>(Counter::CpSuspendLt100Us) + bucket));
}

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	const bool debug_dump = graphics_debug_dump_enabled();
	const auto note_progress = [&] {
		execution.m_made_progress = true;
		if (g_gpu_state != nullptr) g_gpu_state->NoteProgress();
	};
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}

		if (cursor.indirect) {
			if (cursor.fetch_sequence && m_pipeline->m_executed.Load() < cursor.fetch_sequence) {
				execution.m_current_opcode = Pm4::IT_INDIRECT_BUFFER;
				SuspendPm4();
				return;
			}
			m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(cursor.commands.data()), cursor.commands.size_bytes());
			if (cursor.dump) GraphicsDbgDumpDcb("ci", static_cast<uint32_t>(cursor.commands.size()), cursor.commands.data());
			ResumePm4(execution);
			cursor.indirect = false;
			cursor.fetch_sequence = 0;
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;
		execution.m_current_opcode = opcode;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			execution.m_register_read.reset();
			execution.m_wait_probe.reset();
			ResumePm4(execution);
			cursor.offset_dw++;
			note_progress();
			continue;
		}

		if (remaining_dw < 2) {
			static std::atomic<uint32_t> tail_log_count {0};
			if (tail_log_count.fetch_add(1, std::memory_order_relaxed) < 16) {
				LOGF("CP: trailing dword 0x%08" PRIx32 " at offset=0x%05" PRIx32 "\n", packet[0],
				     total_dw - remaining_dw);
			}
			execution.m_register_read.reset();
			execution.m_wait_probe.reset();
			ResumePm4(execution);
			cursor.offset_dw++;
			note_progress();
			continue;
		}

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			if (m_draw_observer != nullptr) m_draw_observer->ObservePacket(opcode, packet, packet_dw, true);
			execution.m_register_read.reset();
			execution.m_wait_probe.reset();
			ResumePm4(execution);
			cursor.offset_dw += packet_dw;
			note_progress();
			continue;
		}

		const auto* const view = StageIndirectRegisters(opcode, packet, std::min(KYTY_PM4_LEN(packet_header), remaining_dw));
		if (view == nullptr) {
			SuspendPm4();
			return;
		}

		auto handler = g_cp_op_func[opcode];
		if (m_draw_observer != nullptr) {
			m_draw_observer->ObservePacket(opcode, view, std::min(KYTY_PM4_LEN(packet_header), remaining_dw), false);
		}

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(packet - offset), total_dw, offset,
			     reinterpret_cast<uint64_t>(packet));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		switch (opcode) {
			case Pm4::IT_MEM_SEMAPHORE:
			case Pm4::IT_SET_PREDICATION:
			case Pm4::IT_REWIND:
			case Pm4::IT_CP_DMA:
			case Pm4::IT_GET_LOD_STATS:
				if (!WaitForLabelOnCpu()) return;
				break;
			default: break;
		}

		const bool scout_draw = execution.m_scout_sequence != 0 && Scout::IsDraw(opcode);
		if (scout_draw) {
			m_scout_sequence = execution.m_scout_sequence;
		}
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, view + 1, remaining_dw, total_dw) + 1;
		EXIT_IF(packet_dw > remaining_dw);
		if (scout_draw) {
			m_scout_sequence = 0;
		}
		if (execution.m_suspended) {
			return;
		}
		execution.m_register_read.reset();
		execution.m_wait_probe.reset();
		ResumePm4(execution);
		cursor.offset_dw += packet_dw;
		note_progress();
		if (!execution.m_next_buffer.commands.empty()) {
			if (execution.m_chain) {
				cursor = execution.m_next_buffer;
			} else {
				execution.m_buffer_stack.push_back(execution.m_next_buffer);
			}
			execution.m_next_buffer = {};
		}
		if (execution.m_yield) {
			return;
		}
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances.value = num_instances;
	m_num_instances.sequence++;
}

uint32_t CommandProcessor::ResolveNumInstances(const GpuOperation& operation) {
	if (m_has_indirect_instances &&
	    m_indirect_instances_sequence == operation.num_instances.sequence) {
		const auto& gpu = m_gpu_indirect_instances;
		if (gpu.address != 0) {
			uint32_t count = gpu.count;
			if (gpu.count_address != 0) {
				const uint32_t written =
				    *reinterpret_cast<const volatile uint32_t*>(gpu.count_address);
				count = std::min(written, count);
			}
			m_indirect_instances =
			    count != 0 ? *reinterpret_cast<const volatile uint32_t*>(
			                     gpu.address + uint64_t {count - 1} * gpu.stride +
			                     offsetof(vk::DrawIndirectCommand, instanceCount))
			               : m_indirect_instances;
			m_gpu_indirect_instances = {};
		}
		return m_indirect_instances;
	}
	return operation.num_instances.value;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			constexpr uint64_t      ready_bit = 1ull << 63u;
			std::array<uint64_t, 32> results {};
			ReadDecisionMemory(address, results.data(), sizeof(results));
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						if (!m_occlusion_wait_requested) {
							m_occlusion_wait_requested = true;
							EmitCallback([this] {
								KYTY_FRAME_STAGE(Query);
								auto& queries = m_renderer.GetOcclusionQueries();
								if (queries.HasPendingDumps()) {
									GetScheduler().Finish();
									GetScheduler().WaitPriorityOperations(GetScheduler().CurrentTick() - 1);
									queries.PublishCompleted(true);
								}
							});
						}
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
			m_occlusion_wait_requested = false;
		} break;
		case 0x03: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			const auto nonzero = CompareMemory(reinterpret_cast<uint64_t>(address), sizeof(uint64_t), 0, UINT64_MAX, 4);
			if (!nonzero) return;
			value = *nonzero;
			break;
		}
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	args.index_type_and_size = m_index_type_and_size;
	auto operation       = MakeOperation(GpuOperationKind::DrawIndex);
	operation.draw_index = args;
	Emit(std::move(operation));
}

void CommandProcessor::ExecuteDrawIndex(const GpuOperation& operation, DrawIndexArgs args) {

	if (args.instance_count == 0) {
		args.instance_count = ResolveNumInstances(operation);
	}
	auto& executor = m_renderer.GetRenderExecutor();
	if (args.indirect.address == 0 &&
	    executor.TableXprTry(CurrentBuffer(), 0, 1, 0, 0, 0, vk::IndexType::eUint16, &args, operation.clean)) {
		executor.NoteTableServed();
		return;
	}
	executor.DrawIndex(CurrentBuffer(), args);
	if (args.indirect.address == 0) {
		executor.NativeXprEndDraw();
	}
}

const void* CommandProcessor::IndexAddress(uint64_t base, uint32_t type_and_size,
                                           uint32_t first_index) {
	uint64_t index_size = 0;
	switch (type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", type_and_size);
	}
	return reinterpret_cast<const void*>(base + first_index * index_size);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	return IndexAddress(m_index_base_addr, m_index_type_and_size, first_index);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed, const uint32_t* run_offsets) {
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	auto operation          = MakeOperation(GpuOperationKind::DrawIndirect);
	operation.draw_indirect = {.args_base         = m_draw_indirect_args_base_addr,
	                           .data_offset       = data_offset,
	                           .max_count         = max_count_or_count,
	                           .count_addr        = count_addr,
	                           .stride            = stride_in_bytes,
	                           .draw_initiator    = draw_initiator,
	                           .index_buffer_size = m_index_buffer_size,
	                           .index_type        = static_cast<uint8_t>(m_index_type_and_size),
	                           .indexed           = indexed,
	                           .multi             = true,
	                           .index_base        = m_index_base_addr,
	                           .registers         = registers,
	                           .run_offsets       = run_offsets};
	Emit(std::move(operation));
}

bool CommandProcessor::TakesDrawRuns() const {
	const auto& executor = m_renderer.GetRenderExecutor();
	return executor.TableDrewDraws() && (executor.TableHint(m_sh_ctx) & 1u) != 0;
}

void CommandProcessor::DrawIndirectRun(const uint32_t* packets, uint32_t count, IndirectDrawRegisters registers,
                                       uint32_t draw_initiator) {
	DrawIndirectMulti(packets[0], count, nullptr, sizeof(vk::DrawIndexedIndirectCommand), registers, draw_initiator,
	                  true, packets);
}

static bool PatchUserSgpr(HW::Shader& shaders, uint32_t location, uint32_t value) {
	const auto in  = [location](uint32_t base) { return location >= base && location < base + 32u; };
	const auto set = [value](const HW::UserSgprInfo& sgprs, uint32_t id, auto&& setter) {
		if (sgprs.value[id] == value) {
			return false;
		}
		setter(id, value);
		return true;
	};
	if (in(Pm4::SPI_SHADER_USER_DATA_GS_0)) {
		return set(shaders.GetVs().gs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_GS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetGsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_HS_0)) {
		return set(shaders.GetVs().hs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_HS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetHsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_PS_0)) {
		return set(shaders.GetPs().ps_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_PS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetPsUserSgpr(id, v); });
	}
	EXIT("unsupported indirect draw offset register 0x%" PRIx32 "\n", location);
	return false;
}

bool CommandProcessor::PatchIndirectDrawOffsets(const GpuOperation& operation,
                                                uint32_t vertex_offset, uint32_t instance_offset,
                                                uint32_t first_index, uint32_t draw_index) {
	const auto& registers = operation.draw_indirect.registers;
	if (registers.vertex_offset == Pm4::SH_NOP && registers.instance_offset == Pm4::SH_NOP &&
	    registers.index_offset == Pm4::SH_NOP && registers.draw_index == Pm4::SH_NOP) {
		return false;
	}
	const std::pair<uint32_t, uint32_t> writes[] = {{registers.vertex_offset, vertex_offset},
	                                                {registers.instance_offset, instance_offset},
	                                                {registers.index_offset, first_index},
	                                                {registers.draw_index, draw_index}};
	if (m_pipeline == nullptr) {
		for (const auto& [location, value]: writes) {
			if (location == Pm4::SH_NOP) {
				continue;
			}
			EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
			                     g_hw_sh_indirect_func[location] == nullptr);
			g_hw_sh_indirect_func[location](*this, location, value);
		}
		return true;
	}
	if (m_indirect_shaders == nullptr) {
		m_indirect_shaders = std::make_unique<HW::Shader>();
	}
	*m_indirect_shaders = *operation.state.shaders;
	bool changed        = false;
	for (const auto& [location, value]: writes) {
		if (location != Pm4::SH_NOP) {
			changed |= PatchUserSgpr(*m_indirect_shaders, location, value);
		}
	}
	if (changed) {
		m_renderer.GetRenderExecutor().UseResolvedDraw(nullptr);
	}
	GetScheduler().Begin(*operation.state.context, *operation.state.user_config,
	                     *m_indirect_shaders);
	return true;
}

void CommandProcessor::ExecuteDrawIndirect(const GpuOperation& operation) {
	const auto& indirect = operation.draw_indirect;
	if (indirect.max_count == 0) {
		return;
	}
	const auto  args_addr = indirect.args_base + indirect.data_offset;
	const auto& registers = indirect.registers;
	const auto record_address = [&](uint32_t i) {
		return indirect.run_offsets != nullptr ? indirect.args_base + indirect.run_offsets[5 * i]
		                                       : args_addr + uint64_t {i} * indirect.stride;
	};
	const auto count_address = reinterpret_cast<uint64_t>(indirect.count_addr);
	uint32_t   first_cpu_draw = 0;
	DrawIndirectArgs records {args_addr, indirect.max_count, indirect.stride};
	records.count_address = count_address;
	if ((count_address == 0 || (m_renderer.GetGraphics().indirect_draws_enabled &&
	                            (count_address & 3u) == 0)) &&
	    IndirectDrawOffsets(registers, records.offsets) &&
	    (!indirect.indexed || indirect.index_buffer_size != 0)) {
		m_gpu_indirect_instances = records;
		if (indirect.run_offsets != nullptr) {
			m_gpu_indirect_instances.address = record_address(indirect.max_count - 1);
			m_gpu_indirect_instances.count   = 1;
		}
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;

		auto& executor = m_renderer.GetRenderExecutor();
		if (indirect.indexed && count_address == 0 && indirect.max_count <= 64 &&
		    indirect.stride >= sizeof(vk::DrawIndexedIndirectCommand) && (indirect.stride & 3u) == 0 &&
		    (indirect.index_type == 0 || indirect.index_type == 1) &&
		    executor.TableXprTry(CurrentBuffer(), args_addr, indirect.max_count, indirect.stride,
		                         indirect.index_base,
		                         uint64_t {indirect.index_buffer_size} * (indirect.index_type == 0 ? 2u : 4u),
		                         indirect.index_type == 0 ? vk::IndexType::eUint16 : vk::IndexType::eUint32,
		                         nullptr, operation.clean, records.offsets, indirect.run_offsets)) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, indirect.max_count);
			executor.NoteTableServed();
			return;
		}
		while (indirect.run_offsets != nullptr && first_cpu_draw < indirect.max_count) {
			DrawIndirectArgs record = records;
			record.address          = record_address(first_cpu_draw);
			record.count            = 1;
			const bool drawn_one =
			    executor.DrawIndex(CurrentBuffer(), {.index_count         = indirect.index_buffer_size,
			                                         .index_addr          = IndexAddress(indirect.index_base,
			                                                                             indirect.index_type, 0),
			                                         .index_type_and_size = indirect.index_type,
			                                         .indirect            = record});
			executor.NativeXprEndDraw();
			if (!drawn_one) break;
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, 1);
			if (++first_cpu_draw == indirect.max_count) return;
		}
		if (indirect.run_offsets == nullptr) {
			const bool drawn =
			    indirect.indexed
			        ? executor.DrawIndex(CurrentBuffer(),
			                             {.index_count         = indirect.index_buffer_size,
			                              .index_addr          = IndexAddress(indirect.index_base,
			                                                                  indirect.index_type, 0),
			                              .index_type_and_size = indirect.index_type,
			                              .indirect            = records})
			        : executor.DrawAuto(CurrentBuffer(), {.indirect = records});
			executor.NativeXprEndDraw();
			if (drawn) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws,
				                           indirect.max_count);
				return;
			}
		}
	}

	uint32_t draw_count = indirect.max_count;
	if (indirect.count_addr != nullptr) {
		draw_count = *indirect.count_addr;
		if (draw_count > indirect.max_count) {
			draw_count = indirect.max_count;
		}
	}
	m_gpu_indirect_instances = {};
	if (draw_count <= first_cpu_draw) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count - first_cpu_draw);

	const uint32_t max_indices = indirect.index_buffer_size != 0 ? indirect.index_buffer_size : UINT32_MAX;
	for (uint32_t i = first_cpu_draw; i < draw_count; i++) {
		const auto* record_addr = reinterpret_cast<const void*>(record_address(i));

		if (!indirect.indexed) {
			vk::DrawIndirectCommand args {};
			std::memcpy(&args, record_addr, sizeof(args));
			m_indirect_instances          = args.instanceCount;
			m_indirect_instances_sequence = operation.num_instances.sequence;
			m_has_indirect_instances      = true;
			PatchIndirectDrawOffsets(operation, args.firstVertex, args.firstInstance, 0, i);
			ExecuteDrawAuto(operation, {.vertex_count   = args.vertexCount,
			                            .instance_count = args.instanceCount,
			                            .first_vertex   = args.firstVertex,
			                            .first_instance = args.firstInstance,
			                            .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		vk::DrawIndexedIndirectCommand args {};
		std::memcpy(&args, record_addr, sizeof(args));
		PatchIndirectDrawOffsets(operation, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);

		const auto*    index_addr = IndexAddress(indirect.index_base, indirect.index_type, args.firstIndex);
		const uint32_t index_count = std::min(args.indexCount, max_indices);
		m_indirect_instances          = args.instanceCount;
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;
		ExecuteDrawIndex(operation, {.index_count         = index_count,
		                             .index_addr          = index_addr,
		                             .instance_count      = args.instanceCount,
		                             .index_type_and_size = indirect.index_type,
		                             .base_vertex    = args.vertexOffset,
		                             .first_instance = args.firstInstance,
		                             .offset_source  = DrawOffsetSource::IndirectArgs});
	}
}

Psr::Shader CommandProcessor::ComputePsrShader(uint64_t data_addr) {
	auto [it, inserted] = m_cs_psr_shaders.try_emplace(data_addr, Psr::Shader::None);
	if (inserted) {
		it->second = Psr::IdentifyShader(data_addr);
	}
	return it->second;
}

static void ReadGuestAroundGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(vaddr, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

static uint32_t ReadRefitBlasSize(uint64_t blas) {
	uint32_t size = 0;
	ReadGuestAroundGpuWrites(blas + 16, &size, sizeof(size));
	return size;
}

static void ReportRefitOutsideGuest(std::span<const std::pair<uint64_t, uint32_t>> dropped) {
	for (const auto& [blas, size]: dropped) {
		Common::HackNotice::Report("BLAS refit skipped for a BLAS outside guest memory", "CommandProcessor::EmitHleRefit",
		                           0, 0, fmt::format("BLAS 0x{:x}, {} bytes", blas, size));
	}
}

bool CommandProcessor::HleBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader       = ComputePsrShader(data_addr);
	const bool base515      = Psr::LibraryGeneration() == Psr::Generation::Base515;
	const bool refit_shader = shader == Shader::QbvhFanRefitCopyDispatchArgs ||
	                          shader == Shader::QbvhFanRefitAsync ||
	                          shader == Shader::QbvhFanRefitRecoverAabbs ||
	                          shader == Shader::QbvhRefitBottomLevel ||
	                          (base515 && shader == Shader::QbvhFanRefitAsyncShaderMesh);
	if (base515 && m_hle_refit_window && shader != Shader::QbvhFanRefitCopyDispatchArgs) {
		EmitHleRefitArgs();
	}
	if (!refit_shader) {
#if defined(ANYPS5_KYTY)
		if (shader == Shader::BasicsFillDword) {
			return false;
		}
#endif
		if (m_hle_refit_window && shader != Shader::None) {
			Psr::StopReplacement("a BLAS refit runs a pass the native refit does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_refit_window = false;
				EmitHleRefit();
			}
		}
		return false;
	}
	if (!m_hle_refit_window) {
		if (shader != Shader::QbvhFanRefitCopyDispatchArgs || !Psr::ReplacementEnabled()) {
			return false;
		}
		m_hle_refit_window = true;
		m_hle_refit_blases.clear();
		m_hle_refit_geometries.clear();
		m_hle_refit_finished = 0;
		m_hle_refit_args     = 0;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
#if defined(ANYPS5_KYTY)
	const bool base148 = Psr::LibraryGeneration() == Psr::Generation::Base148;
#endif
	if (shader == Shader::QbvhFanRefitCopyDispatchArgs) {
#if defined(ANYPS5_KYTY)
		const uint64_t blas = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
		if (!base148 || std::find(m_hle_refit_blases.begin(), m_hle_refit_blases.end(), blas) ==
		                    m_hle_refit_blases.end()) {
			m_hle_refit_blases.push_back(blas);
		}
#else
		m_hle_refit_blases.push_back((uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) &
		                             0xffffffffffffull);
#endif
	} else if (shader == Shader::QbvhFanRefitAsyncShaderMesh) {
		return false;
	} else if (shader == Shader::QbvhFanRefitAsync) {
#if defined(ANYPS5_KYTY)
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252 || base148;
#else
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252;
#endif
		m_hle_refit_geometries.push_back(
		    {.blas     = uint64_t {user[4]} | (uint64_t {user[5] & 0xffffu} << 32u),
		     .table    = uint64_t {user[0]} | (uint64_t {user[1] & 0xffffu} << 32u),
		     .geometry = geometry_s6 ? user[6] : user[8]});
	} else if (shader == Shader::QbvhRefitBottomLevel &&
	           ++m_hle_refit_finished == m_hle_refit_blases.size()) {
		m_hle_refit_window = false;
		EmitHleRefit();
	}
	return true;
}

void CommandProcessor::EmitHleRefitArgs() {
	if (m_hle_refit_args >= m_hle_refit_blases.size()) {
		return;
	}
	std::vector<uint64_t> blases(m_hle_refit_blases.begin() + static_cast<ptrdiff_t>(m_hle_refit_args),
	                             m_hle_refit_blases.end());
	m_hle_refit_args = m_hle_refit_blases.size();
	EmitHostCommand([this, blases = std::move(blases)] {
		auto&                                     context = m_renderer;
		auto&                                     cache   = context.GetBufferCache();
		auto                                      refit   = blases;
		std::vector<uint32_t>                     sizes;
		std::vector<RayTracing::HleRefitGeometry> none;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, none, ReadRefitBlasSize));
		for (size_t i = 0; i < refit.size(); i++) {
			if (refit[i] != 0 && sizes[i] > RayTracing::HleRefitBlasHeaderBytes) {
				(void)cache.ObtainRange(refit[i], sizes[i], true);
				cache.NoteHeapShaderWrites(refit[i], sizes[i]);
			}
		}
		context.PrepareBda(true, false, BdaWriteTracking::ExplicitRanges);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, {}, 2, true);
	});
}

void CommandProcessor::EmitHleRefit() {
	const auto     generation    = Psr::LibraryGeneration();
#if defined(ANYPS5_KYTY)
	const uint32_t header_layout = generation == Psr::Generation::Base252 || generation == Psr::Generation::Base148
	                                   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#else
	const uint32_t header_layout = generation == Psr::Generation::Base252   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#endif
	if (header_layout == 2) {
		EmitHleRefitArgs();
	}
	EmitHostCommand([this, blases = m_hle_refit_blases, refs = m_hle_refit_geometries, header_layout] {
		auto&                                          context = m_renderer;
		auto&                                          cache   = context.GetBufferCache();
		std::vector<RayTracing::HleRefitGeometry> geometries;
		geometries.reserve(refs.size());
		uint64_t last_vertices = 0;
		uint64_t last_vertices_end = 0;
		for (const auto& ref: refs) {
			if (ref.blas == 0 || ref.table == 0) {
				continue;
			}
			std::array<uint32_t, 30> entry {};
			ReadGuestAroundGpuWrites(ref.table + uint64_t {ref.geometry} * 120u, entry.data(),
			                         sizeof(entry));
			RayTracing::HleRefitGeometry geometry {.blas = ref.blas, .geometry = ref.geometry};
			std::memcpy(geometry.vsharp.data(), &entry[2], sizeof(geometry.vsharp));
			std::memcpy(geometry.matrix.data(), &entry[14], sizeof(geometry.matrix));
			ShaderBufferResource vsharp;
			std::memcpy(vsharp.fields, geometry.vsharp.data(), sizeof(vsharp.fields));
			const auto vertices_end = vsharp.Base48() + vsharp.GetSize();
			if (vsharp.Base48() != 0 && vsharp.GetSize() != 0 &&
			    (vsharp.Base48() != last_vertices || vertices_end > last_vertices_end)) {
				if (!cache.PrepareDeviceAddressRead(vsharp.Base48(), vsharp.GetSize())) {
					continue;
				}
				last_vertices     = vsharp.Base48();
				last_vertices_end = vertices_end;
			}
			geometries.push_back(geometry);
		}
		auto                  refit = blases;
		std::vector<uint32_t> sizes;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, geometries, ReadRefitBlasSize));
		constexpr uint32_t header_bytes = RayTracing::HleRefitBlasHeaderBytes;
		for (size_t i = 0; i < refit.size(); i++) {
			const auto blas = refit[i];
			const auto size = sizes[i];
			if (blas != 0 && size > header_bytes && header_layout == 2) {
				(void)cache.ObtainRange(blas, size, true);
			} else if (blas != 0 && size > header_bytes) {
				(void)cache.PrepareDeviceAddressRead(blas, header_bytes);
				(void)cache.ObtainRange(blas + header_bytes, size - header_bytes, true);
			}
			if (blas != 0 && size > header_bytes) cache.NoteHeapShaderWrites(blas, size);
		}
		context.PrepareBda(true, false, BdaWriteTracking::ExplicitRanges);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, geometries, header_layout);
	});
}

bool CommandProcessor::HleTlasBuild::Native() const {
	return count == 0 || (input != 0 && stride >= 96 && stride % 16 == 0 &&
	                      count <= RayTracing::HleTlasMaxInstances);
}

bool CommandProcessor::HleTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::None) {
		return false;
	}
	if (!Psr::IsTopLevelBuildShader(shader)) {
		if (m_hle_tlas_window) {
			Psr::StopReplacement("a top level build runs a pass the native build does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_tlas_window = false;
				if (!m_hle_tlas_observe) {
					m_hle_tlas_builds.resize(m_hle_tlas_finished);
					EmitHleTlas();
				}
			}
		}
		return false;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto  list = [&] {
		const bool base252 = Psr::LibraryGeneration() == Psr::Generation::Base252;
		const auto v       = base252 ? 4u : 6u;
		return HleTlasBuild {.input  = uint64_t {user[v]} | (uint64_t {user[v + 1] & 0xffffu} << 32u),
		                     .stride = (user[v + 1] >> 16u) & 0x3fffu,
		                     .count  = user[v + 2],
		                     .format = base252 ? RayTracing::HleTlasFormat::Base252
		                                       : RayTracing::HleTlasFormat::Base460};
	};
	if (m_guest_tlas_builds != 0) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_guest_tlas_builds++;
		} else if (shader == Shader::CollapseToQbvhSimpleTop) {
			m_guest_tlas_builds--;
		}
		return false;
	}
	if (!m_hle_tlas_window) {
		if (shader != Shader::MortonComputeBoundingBoxForInstances || !Psr::ReplacementEnabled()) {
			return false;
		}
		if (!list().Native()) {
			m_guest_tlas_builds = 1;
			return false;
		}
		m_hle_tlas_window = true;
		m_hle_tlas_builds.clear();
		m_hle_tlas_finished = 0;
		m_hle_tlas_observe = !m_hle_tlas_known;
	}
	if (m_hle_tlas_observe) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_hle_tlas_builds.emplace_back();
		} else if (shader == Shader::CollapseToQbvhSimpleTop && ++m_hle_tlas_finished >= m_hle_tlas_builds.size()) {
			m_hle_tlas_window = false;
			m_hle_tlas_known  = Psr::ReplacementEnabled();
		}
		return false;
	}
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		m_hle_tlas_builds.push_back(list());
	}
	if (shader != Shader::CollapseToQbvhSimpleTop) {
		return true;
	}
	if (m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		m_hle_tlas_builds[m_hle_tlas_finished].header =
		    (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
	}
	if (++m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		return true;
	}
	m_hle_tlas_window = false;
	EmitHleTlas();
	return true;
}

void CommandProcessor::EmitHleTlas() {
	EmitHostCommand([this, builds = m_hle_tlas_builds] {
		auto&                 context = m_renderer;
		auto&                 cache   = context.GetBufferCache();
		std::vector<uint8_t>  list;
		std::vector<uint64_t> blases;
		std::vector<uint8_t>  recorded(builds.size());
		for (size_t index = 0; index < builds.size(); index++) {
			const auto& build = builds[index];
			if (build.header == 0 || !build.Native()) {
				Common::HackNotice::Report(
				    "native TLAS build skipped for an instance list it cannot read",
				    "CommandProcessor::HleTlasDispatch", 0, build.stride,
				    fmt::format("{} instances of {} bytes at 0x{:x}, TLAS at 0x{:x}", build.count,
				                build.stride, build.input, build.header));
				continue;
			}
			std::array<uint32_t, 32> header {};
			const auto size = RayTracing::HleTlasHeader(build.count, build.format, header);
			if (!GuestRange {build.header, size}.Valid()) {
				Common::HackNotice::Report("native TLAS build skipped for a TLAS outside guest memory",
				                           "CommandProcessor::HleTlasDispatch", 0, build.stride,
				                           fmt::format("TLAS at 0x{:x}, {} bytes", build.header, size));
				continue;
			}
			if (build.count != 0) {
				const auto bytes = uint64_t {build.stride} * build.count;
				if (!cache.PrepareDeviceAddressRead(build.input, bytes)) {
					continue;
				}
				list.resize(bytes);
				ReadGuestAroundGpuWrites(build.input, list.data(), bytes);
				blases.clear();
				for (uint32_t i = 0; i < build.count; i++) {
					uint64_t blas = 0;
					std::memcpy(&blas, list.data() + uint64_t {i} * build.stride, sizeof(blas));
					if (blas != 0) {
						blases.push_back(blas);
					}
				}
				std::ranges::sort(blases);
				blases.erase(std::unique(blases.begin(), blases.end()), blases.end());
				constexpr uint64_t BlasReadSize = 256 + 64;
				for (const auto blas: blases) {
					if (context.IsMapped(blas, BlasReadSize) && !cache.IsRegionGpuModified(blas, BlasReadSize)) {
						(void)cache.PrepareDeviceAddressRead(blas, BlasReadSize);
					}
				}
			}
			Libs::LibKernel::Memory::WriteBacking(build.header, header.data(), sizeof(header));
			cache.InvalidateUnlessGpuModified(build.header, sizeof(header));
			cache.NoteHeapTransfer(build.header, 256u);
			(void)cache.ObtainRange(build.header + 256u, size - 256u, true);
			context.NoteHleTlas(build.header, size, build.count != 0 ? blases : std::vector<uint64_t> {});
			recorded[index] = 1;
		}
		context.PrepareBda(true, false, BdaWriteTracking::ExplicitRanges);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		for (size_t index = 0; index < builds.size(); index++) {
			if (recorded[index] != 0) {
				const auto& build = builds[index];
				context.GetRayTracing()->RecordHleTlas(command.Handle(), build.input,
				                                            build.count, build.stride,
				                                            build.header, build.format);
			}
		}
	});
}

void CommandProcessor::PsrBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::Trinity) {
		Psr::StopReplacement("the game builds kTrinity BVHs", ShaderRegisteredName(data_addr));
	}
	const auto generation = Psr::LibraryGeneration();
	if (!Psr::ReplacementEnabled() ||
	    (generation != Psr::Generation::Base460 && generation != Psr::Generation::Base252 &&
	     generation != Psr::Generation::Base148)) {
		m_psr_blas_builds.clear();
		m_psr_captured.clear();
		return;
	}
	const bool base252 = generation == Psr::Generation::Base252;
	const bool base148 = generation == Psr::Generation::Base148;
	auto       pass    = shader;
	if (base252 && shader == Shader::CollapseToQbvhSimpleTop && !m_hle_tlas_window && m_guest_tlas_builds == 0) {
		pass = Shader::CollapseToQbvhSimpleBottom;
	}
	if (pass != Shader::MortonComputeBoundingBoxForVertices && pass != Shader::MortonComputeCodeForMesh &&
	    pass != Shader::CollapseToQbvhSimpleBottom && pass != Shader::MortonCaptureMemory &&
	    pass != Shader::DecompressHeaderBase && pass != Shader::DecompressComputeFanNode) {
		return;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto address = [&](uint32_t sgpr) {
		return uint64_t {user[sgpr]} | (uint64_t {user[sgpr + 1] & 0xffffu} << 32u);
	};
	if (shader == Shader::MortonCaptureMemory) {
		if (m_psr_captured.size() >= 4096) {
			m_psr_captured.clear();
		}
		m_psr_captured[address(0)] = user[2];
		if (!base148) {
			EmitHostCommand([this, memory = address(0), size = user[2]] { m_renderer.NoteGuestBvhMemory(memory, size); });
		}
		return;
	}
	if (shader == Shader::DecompressHeaderBase || shader == Shader::DecompressComputeFanNode) {
		const auto blas = base148 ? uint64_t {user[7]} | (uint64_t {user[2] & 0xffffu} << 32u)
		                          : uint64_t {user[6]} | (uint64_t {user[1] & 0xffffu} << 32u);
		const auto it   = m_psr_captured.find(blas);
		if (it == m_psr_captured.end()) {
			return;
		}
		if (shader == Shader::DecompressComputeFanNode) {
			m_psr_decompressed      = blas;
			m_psr_decompressed_size = it->second;
		}
		return;
	}
	constexpr uint32_t GeometryStride = 120;
	constexpr uint32_t MaxGeometries  = 1024;
	constexpr size_t MaxBuilds = 4096;
	if (shader == Shader::MortonComputeBoundingBoxForVertices || shader == Shader::MortonComputeCodeForMesh) {
		const auto table = address(0);
		const auto count = user[2];
		const auto geometry = shader == Shader::MortonComputeBoundingBoxForVertices ? user[9]
		                      : base252 || base148                                  ? user[6] >> 18u
		                                                                            : user[7];
		if (m_psr_blas_builds.size() >= MaxBuilds) {
			m_psr_blas_builds.clear();
		}
		auto& state = m_psr_blas_builds[address(4)];
		if (table != state.table || count != state.seen.size()) {
			state.table = count != 0 && count <= MaxGeometries ? table : 0;
			state.seen.assign(state.table != 0 ? count : 0, 0);
		}
		if (geometry < state.seen.size()) {
			state.seen[geometry] = 1;
		}
		return;
	}
	const auto blas = address(0);
	const auto primitives = base252 || base148 ? user[14] + 1u : user[14];
	const auto it         = m_psr_blas_builds.find(address(2));
	if (it == m_psr_blas_builds.end()) {
		return;
	}
	const auto table = it->second.table;
	const auto seen  = std::move(it->second.seen);
	m_psr_blas_builds.erase(it);
	if (blas == 0 || table == 0 || std::ranges::find(seen, 0) != seen.end()) {
		return;
	}
	RayTracing::GuestBlasBuild build {.blas_va = blas, .header_layout = base148 ? 2u : base252 ? 1u : 0u};
	std::vector<uint32_t>            entries(seen.size() * GeometryStride / 4);
	ReadGuestAroundGpuWrites(table, entries.data(), entries.size() * 4);
	uint64_t triangles = 0;
	for (size_t g = 0; g < seen.size(); g++) {
		const auto* entry = &entries[g * GeometryStride / 4];
		if (entry[0] != 1) {
			return;
		}
		build.geometries.emplace_back(entry[8], (entry[1] & 1u) != 0);
		triangles += entry[8];
	}
	if (triangles == 0 || primitives < triangles) {
		return;
	}
	m_psr_blas_built = std::move(build);
}

void CommandProcessor::GuestTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		EmitHostCommand([this] { m_renderer.ForgetHleTlas(0); });
	} else if (shader == Shader::CollapseToQbvhSimpleTop) {
		const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
		EmitHostCommand([this, header = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull] {
			m_renderer.ForgetHleTlas(header);
		});
	}
}

void CommandProcessor::EmitPsrBlasBuilt() {
	if (m_psr_decompressed != 0) {
		EmitHostCommand([this, blas = m_psr_decompressed, size = m_psr_decompressed_size] {
			m_renderer.GetRayTracing()->NoteGuestBlasDecompressed(blas, size);
		});
		m_psr_decompressed = 0;
	}
	if (m_psr_blas_built.blas_va == 0) {
		return;
	}
	EmitHostCommand([this, build = std::move(m_psr_blas_built)] {
		m_renderer.GetRayTracing()->NoteGuestBlasBuilds(std::span(&build, 1));
	});
	m_psr_blas_built = {};
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode, std::span<const uint32_t> packet) {
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	auto operation     = MakeOperation(GpuOperationKind::DispatchDirect);
	operation.dispatch = {.thread_group_x = thread_group_x,
	                      .thread_group_y = thread_group_y,
	                      .thread_group_z = thread_group_z,
	                      .mode           = mode,
	                      .origin         = ComputeDispatchTrace::Capture(packet, operation.submit_id)};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchDirect(const GpuOperation& operation, uint32_t thread_group_x,
                                             uint32_t thread_group_y, uint32_t thread_group_z,
                                             uint32_t mode) {


	m_renderer.GetRenderExecutor().DispatchDirect(CurrentBuffer(), thread_group_x,
	                                              thread_group_y, thread_group_z, mode,
	                                              IsAsyncComputeQueue());
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	EmitHostCommand([this, request] {
		m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
	});
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode, std::span<const uint32_t> packet) {
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	auto operation     = MakeOperation(GpuOperationKind::DispatchIndirect);
	operation.dispatch = {.mode = mode, .args_addr = args_addr,
	                      .origin = ComputeDispatchTrace::Capture(packet, operation.submit_id)};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchIndirect(const GpuOperation& operation) {
	const auto& dispatch = operation.dispatch;

	if ((dispatch.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		m_renderer.GetRenderExecutor().DispatchIndirectThreads(CurrentBuffer(), dispatch.args_addr,
		                                                       dispatch.mode,
		                                                       IsAsyncComputeQueue());
		return;
	}
	m_renderer.GetRenderExecutor().DispatchIndirect(CurrentBuffer(),
	                                                dispatch.args_addr, dispatch.mode,
	                                                IsAsyncComputeQueue());
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	auto operation      = MakeOperation(GpuOperationKind::DrawAuto);
	operation.draw_auto = args;
	Emit(std::move(operation));
}

void CommandProcessor::ExecuteDrawAuto(const GpuOperation& operation, DrawAutoArgs args) {

	if (args.instance_count == 0) {
		args.instance_count = ResolveNumInstances(operation);
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	EmitCallback([this, label] {
		KYTY_FRAME_STAGE(Flip);
		GetScheduler().Flush();
		KYTY_FRAME_STAGE(WaitFlip);
		m_renderer.GetVideoOut().WaitFlipDone(label);
	});
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}

	using Counter = Common::FrameProfile::Counter;
	if (data_sel != 0) Common::FrameProfile::Count(Counter::LabelsReleased);
	if (data_sel == 1 || data_sel == 2) Common::FrameProfile::Count(Counter::LabelsReleasedData);
	if (data_sel == 3) Common::FrameProfile::Count(Counter::LabelsReleasedClock);
	const auto publication = m_pipeline != nullptr && data_sel != 0
	                             ? std::make_shared<std::atomic_bool>(false) : nullptr;
	const auto destination = reinterpret_cast<uint64_t>(address);
	GpuGuestWrite write {.address = destination, .publication = publication};
	if (data_sel >= 1 && data_sel <= 3) {
		write.bytes = data_sel == 1 ? sizeof(uint32_t) : sizeof(uint64_t);
		write.known = data_sel != 3;
		std::memcpy(write.immediate.data(), &data, write.bytes);
	} else if (data_sel == 5) {
		write.bytes = (static_cast<uint32_t>(data) >> 16u) * sizeof(uint32_t);
	}
	const auto sequence = EmitCallback([=, this] {
		ExecuteReleaseMem(data_sel, interrupt, address, data, interrupt_context_id, publication);
	}, write, GuestMemoryEffects::Tracked);
	switch (data_sel) {
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			NoteGuestWrite(sequence, destination, sizeof(value), &value, publication, GpuWriteSource::ReleaseMem);
			break;
		}
		case 2: NoteGuestWrite(sequence, destination, sizeof(data), &data, publication, GpuWriteSource::ReleaseMem); break;
		case 3: NoteGuestWrite(sequence, destination, sizeof(data), nullptr, publication, GpuWriteSource::Clock); break;
		case 5:
			NoteGuestWrite(sequence, destination,
			               uint64_t {static_cast<uint32_t>(data) >> 16u} * sizeof(uint32_t), nullptr, publication);
			break;
		default: break;
	}
}

#if defined(ANYPS5_KYTY)
namespace {
constexpr size_t LabelWaitBuckets = 8;
constexpr std::array<uint64_t, LabelWaitBuckets - 1> LabelWaitLimitsNs {100'000,   250'000,   500'000,  1'000'000,
                                                                       2'000'000, 4'000'000, 8'000'000};

struct LabelOrderStats {
	std::atomic<uint64_t> gpu_ordered {0};
	std::atomic<uint64_t> drains {0};
	std::atomic<uint64_t> drain_ns {0};
	std::atomic<int64_t>  last_line {0};
	std::atomic<uint64_t> deferred {0};
	std::atomic<uint64_t> immediate {0};
	std::array<std::atomic<uint64_t>, LabelOrder::ReasonCount> reasons {};
	std::array<std::atomic<uint64_t>, LabelWaitBuckets>        waits {};
	std::array<std::atomic<uint64_t>, LabelWaitBuckets>        wait_ns {};
	std::mutex                                                 addresses_mutex;
	std::unordered_set<uint64_t>                               addresses;
};
LabelOrderStats g_label_stats;

bool HasPendingLabel(CommandScheduler& scheduler, uint64_t address, uint64_t size) {
	return g_deferred_labels.load(std::memory_order_acquire) != 0 && scheduler.HasPendingGuestOperations(address, size);
}

void SettlePendingLabels(CommandScheduler& scheduler, uint64_t address, uint64_t size) {
	if (HasPendingLabel(scheduler, address, size)) CompletePendingGuestWrites(scheduler, address, size);
}

void NoteLabelAddress(uint64_t address) {
	std::lock_guard lock(g_label_stats.addresses_mutex);
	g_label_stats.addresses.insert(address);
}

void NoteLabelDrain(const LabelOrder::Facts& facts, uint64_t waited_ns) {
	auto& stats = g_label_stats;
	stats.reasons[static_cast<size_t>(LabelOrder::DrainReason(facts))].fetch_add(1, std::memory_order_relaxed);
	const auto bucket = static_cast<size_t>(
	    std::upper_bound(LabelWaitLimitsNs.begin(), LabelWaitLimitsNs.end(), waited_ns) - LabelWaitLimitsNs.begin());
	stats.waits[bucket].fetch_add(1, std::memory_order_relaxed);
	stats.wait_ns[bucket].fetch_add(waited_ns, std::memory_order_relaxed);
}

int64_t LabelClockNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}
}

void CommandProcessor::LogLabelSummary() {
	auto&      stats = g_label_stats;
	const auto now   = LabelClockNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto take      = [](std::atomic<uint64_t>& value) { return value.exchange(0, std::memory_order_relaxed); };
	const auto gpu_ordered = take(stats.gpu_ordered);
	const auto drains    = take(stats.drains);
	const auto drain_ns  = take(stats.drain_ns);
	const auto deferred  = take(stats.deferred);
	const auto immediate = take(stats.immediate);
	std::array<uint64_t, LabelOrder::ReasonCount> reasons {};
	std::array<uint64_t, LabelWaitBuckets>        waits {};
	std::array<double, LabelWaitBuckets>          wait_ms {};
	for (size_t i = 0; i < reasons.size(); i++) {
		reasons[i] = take(stats.reasons[i]);
	}
	for (size_t i = 0; i < waits.size(); i++) {
		waits[i]   = take(stats.waits[i]);
		wait_ms[i] = static_cast<double>(take(stats.wait_ns[i])) / 1e6;
	}
	size_t addresses = 0;
	{
		std::lock_guard lock(stats.addresses_mutex);
		addresses = stats.addresses.size();
		stats.addresses.clear();
	}
	if (gpu_ordered + drains == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-labels] summary of the last {:.0f} s: {} RELEASE_MEM labels written in GPU order; "
	    "the execute thread drained the GPU {} times to keep a label in order ({:.3f} s)\n",
	    static_cast<double>(now - last) / 1e9, gpu_ordered, drains, static_cast<double>(drain_ns) / 1e9));
	const auto reason = [&reasons](LabelOrder::Reason id) { return reasons[static_cast<size_t>(id)]; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-label-drains] summary of the last {:.0f} s: {} RELEASE_MEM labels at {} addresses: {} deferred to the end "
	    "of a tick, {} written at once, {} written after a drain, {} ordered on GPU; drained because: {} not deferable, "
	    "{} reference clock, {} around writes off, {} GPU label unavailable; drain waits under "
	    "0.1/0.25/0.5/1/2/4/8 ms and above: {} ({:.1f} ms, in the same order {:.1f})\n",
	    static_cast<double>(now - last) / 1e9, deferred + immediate + drains + gpu_ordered, addresses, deferred,
	    immediate, drains, gpu_ordered, reason(LabelOrder::Reason::NotDeferable), reason(LabelOrder::Reason::Clock),
	    reason(LabelOrder::Reason::AroundOff), reason(LabelOrder::Reason::GpuLabelUnavailable), fmt::join(waits, "/"),
	    static_cast<double>(drain_ns) / 1e6, fmt::join(wait_ms, "/")));
}

bool CommandProcessor::LabelsAroundGpuWrites() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_LABELS_AROUND_GPU_WRITES");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_LABELS_AROUND_GPU_WRITES: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

#endif
void CommandProcessor::ExecuteReleaseMem(uint32_t data_sel, bool interrupt, void* address,
                                         uint64_t data, uint32_t interrupt_context_id,
                                         const std::shared_ptr<std::atomic_bool>& publication) {
	KYTY_FRAME_STAGE(Eop);
	(void)CurrentBuffer().Handle();

	const auto write_label = [this, address](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		if (GuestRange {vaddr, size}.Valid() && m_renderer.GetBufferCache().IsRegionGpuModified(vaddr, size) &&
		    m_renderer.InvalidateMemoryForWrite(vaddr, size) &&
		    LibKernel::Memory::IsBackingReadable(vaddr, size) &&
		    LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			return;
		}
		m_renderer.PrepareGpuWrite(address, size);
		std::memcpy(address, value, size);
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
	};
#if defined(ANYPS5_KYTY)
	bool drained = false;
#endif
	if (data_sel != 0) {
		const auto     vaddr = reinterpret_cast<uint64_t>(address);
		const uint64_t size  = data_sel == 1 ? sizeof(uint32_t) : sizeof(uint64_t);
		auto&          buffers   = m_renderer.GetBufferCache();
		const bool     deferable = data_sel <= 3 && GuestRange {vaddr, size}.Valid();
		const bool     gpu_page  = deferable && buffers.IsRegionGpuModified(vaddr, size);
#if defined(ANYPS5_KYTY)
		const LabelOrder::Facts facts {.deferable = deferable, .gpu_page = gpu_page,
		                              .around_enabled = m_labels_around_gpu_writes, .clock = data_sel == 3};
		const auto route = LabelOrder::Current(facts);
		if (route == LabelOrder::Route::Defer) {
#else
		if (deferable && !gpu_page) {
#endif
			m_renderer.PrepareGpuWrite(address, size);
#if defined(ANYPS5_KYTY)
			g_label_stats.deferred.fetch_add(1, std::memory_order_relaxed);
			NoteLabelAddress(vaddr);
#endif
			g_deferred_labels.fetch_add(1, std::memory_order_relaxed);
			auto write_deferred = [this, address, data, data_sel, publication] {
				if (data_sel == 1) {
					const auto value = static_cast<uint32_t>(data);
					m_renderer.WriteFromCompletion(address, &value, sizeof(value));
				} else {
					const uint64_t value = data_sel == 3 ? Sync::ReadReferenceClock() : data;
					m_renderer.WriteFromCompletion(address, &value, sizeof(value));
				}
				g_deferred_labels.fetch_sub(1, std::memory_order_release);
				if (publication) {
					publication->store(true, std::memory_order_release);
					m_pipeline->NotifyLabelProgress();
				}
			};
			if (data_sel == 3) {
				GetScheduler().DeferPriorityOperation(std::move(write_deferred), vaddr, size);
			} else {
				GetScheduler().DeferLabelWrite(std::move(write_deferred), vaddr, size, data);
			}
			if (interrupt) {
				DeferEopInterrupt(interrupt_context_id);
			}
			if (data_sel == 3) GetScheduler().Flush();
			return;
		}
#if defined(ANYPS5_KYTY)
		if (route == LabelOrder::Route::TryGpu) {
			const uint32_t value32 = static_cast<uint32_t>(data);
			const void*    payload = data_sel == 1 ? static_cast<const void*>(&value32)
			                                       : static_cast<const void*>(&data);
			BufferCache::GpuLabelToken token {};
			bool written = buffers.WriteGpuLabel(vaddr, payload, size, &token);
			if (!written && buffers.SettleInFlightReadbacks(vaddr, size)) {
				written = buffers.WriteGpuLabel(vaddr, payload, size, &token);
			}
			if (written) {
				g_label_stats.gpu_ordered.fetch_add(1, std::memory_order_relaxed);
				NoteLabelAddress(vaddr);
				g_deferred_labels.fetch_add(1, std::memory_order_relaxed);
				GetScheduler().DeferLabelWrite(
				    [this, token, publication] {
					    m_renderer.GetBufferCache().CompleteGpuLabel(token);
					    g_deferred_labels.fetch_sub(1, std::memory_order_release);
					    if (publication) {
						    publication->store(true, std::memory_order_release);
						    m_pipeline->NotifyLabelProgress();
					    }
				    },
				    vaddr, size, data, CommandScheduler::LabelProducer::ReleaseMem, true);
				if (interrupt) {
					DeferEopInterrupt(interrupt_context_id);
				}
				return;
			}
		}
#endif
		auto&      scheduler = GetScheduler();
		const auto tick      = scheduler.CurrentTick();
#if defined(ANYPS5_KYTY)
		const auto started = LabelClockNs();
#endif
		scheduler.Wait(tick);
		scheduler.WaitPriorityOperations(tick);
#if defined(ANYPS5_KYTY)
		const auto waited = static_cast<uint64_t>(LabelClockNs() - started);
		g_label_stats.drains.fetch_add(1, std::memory_order_relaxed);
		g_label_stats.drain_ns.fetch_add(waited, std::memory_order_relaxed);
		NoteLabelDrain(facts, waited);
		NoteLabelAddress(vaddr);
		drained = true;
#endif
	}
#if defined(ANYPS5_KYTY)
	if (data_sel != 0 && data_sel != 5 && !drained) {
		g_label_stats.immediate.fetch_add(1, std::memory_order_relaxed);
		NoteLabelAddress(reinterpret_cast<uint64_t>(address));
	}
#endif
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	if (interrupt) {
		DeferEopInterrupt(interrupt_context_id);
	}
	if (publication) {
		publication->store(true, std::memory_order_release);
		m_pipeline->NotifyLabelProgress();
	}
}

void CommandProcessor::WriteBackImages() {
	if (!m_renderer.GetTextureCache().StorageReadbackEnabled()) {
		return;
	}
	EmitCallback([this] {
		KYTY_FRAME_STAGE(Writeback);
		if (m_renderer.GetTextureCache().WriteBackImages()) {
			GetScheduler().Flush();
		}
	});
}

void CommandProcessor::DeferEopInterrupt(uint32_t interrupt_context_id) {
	(void)CurrentBuffer().Handle();
	GetScheduler().DeferHostOperation(
	    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
		    renderer.TriggerInterrupt(event_id, interrupt_context_id);
	    },
	    true);
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (event_type == 0x39 && !m_renderer.GetOcclusionQueries().Enabled() && !WaitForLabelOnCpu()) {
		return;
	}
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	const auto sequence = EmitCallback([this, event_type, event_index, event_address] {
		ExecuteTriggerEvent(event_type, event_index, event_address);
	});
	if (event_type == 0x00000039) {
		NoteGuestWrite(sequence, event_address, 16u * 2u * sizeof(uint64_t));
	}
}

void CommandProcessor::ExecuteTriggerEvent(uint32_t event_type, uint32_t event_index,
                                           uint64_t event_address) {
	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	switch (event_type) {
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: break;
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			auto& queries = m_renderer.GetOcclusionQueries();
			if (queries.Enabled()) {
				queries.Dump(GetScheduler(), event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
#if defined(ANYPS5_KYTY)
			if (Common::Fallback::Enabled()) {
				Common::HackNotice::Report("GPU event ignored: Kyty does not know the event type",
				                           "ExecuteTriggerEvent", 0, uint64_t {event_index} << 32u | event_type);
				break;
			}
#endif
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::WriteLodStats(void* dst, uint32_t size, uint32_t control) {
	EmitCallback([this, dst, size, control] {
		m_renderer.GetLodStats().Report(reinterpret_cast<uint64_t>(dst), size, control);
	});
}

#if defined(ANYPS5_KYTY)
static void NoteAbFlip() {
	if (!Common::Ab::Configured()) return;
	for (const auto& line: Common::Ab::AtFlip()) ::Log::WriteToConsoleAndLog(line);
}

#endif
void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	Common::FrameProfile::Count(Common::FrameProfile::Counter::GuestFlips);
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}

	EmitCallback([this, handle, index, flip_mode, flip_arg] {
		KYTY_FRAME_STAGE(Flip);
		auto& command = CurrentBuffer();
		m_renderer.GetOcclusionQueries().OnFrame();
#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
#else
		GetScheduler().DeferHostOperation(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); },
		    true);
#endif
		SubmitInfo submit {.ends_frame = true};
		GetScheduler().Flush(submit);
#if defined(ANYPS5_KYTY)
		NoteAbFlip();
#endif
	});
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	if (g_current_processor != nullptr) {
		EXIT("invalid graphics-thread CPU flip preparation\n");
	}
	m_renderer.CollectHotPageWrites();
	EmitCallback([this, request_id] {
		KYTY_FRAME_STAGE(Flip);
		struct ProcessorScope {
			explicit ProcessorScope(CommandProcessor& processor) {
				g_current_processor = &processor;
			}
			~ProcessorScope() { g_current_processor = nullptr; }
		};
		ProcessorScope processor_scope(*this);

#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		m_renderer.GetVideoOut().PrepareFlip(request_id, CurrentBuffer());
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
#else
		GetScheduler().DeferHostOperation(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); }, true);
#endif
		SubmitInfo submit {.ends_frame = true};
		GetScheduler().Flush(submit);
#if defined(ANYPS5_KYTY)
		NoteAbFlip();
#endif
	});
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_thread;
}

bool GuestGpu::IsCommandProcessorThread() noexcept {
	return g_cp_thread;
}

}
