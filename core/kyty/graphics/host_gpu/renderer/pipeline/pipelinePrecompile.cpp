#include "common/emulatorConfig.h"
#include "common/hostStats.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#endif
#include "graphics/presentation/blockingNoticeGate.h"
#include "graphics/presentation/precompileNotice.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

extern "C" void KernelPauseGuestClock_nid_no_patch();
extern "C" void KernelResumeGuestClock_nid_no_patch();

namespace Libs::Graphics {

namespace {

constexpr auto     WatchPeriod = std::chrono::milliseconds(100);
constexpr auto     LogPeriod   = std::chrono::seconds(10);
constexpr auto     StallShown  = std::chrono::seconds(3);
constexpr auto     StallGap    = std::chrono::seconds(1);
constexpr auto     ManifestBarDelay  = std::chrono::seconds(1);
constexpr auto     ManifestBarLinger = std::chrono::seconds(2);

template <typename... Args>
void PrecompileLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

#if defined(ANYPS5_KYTY)
struct DrawGeneric {
	GenericServe state   = GenericServe::Served;
	uint64_t     program = 0;
};
thread_local DrawGeneric t_draw_generic;
thread_local std::string t_added_cause;

#endif

struct Estimate {
	uint32_t pending  = 0;
	uint64_t finished = 0;
	uint32_t shaders  = 0;
	uint64_t shaders_finished = 0;
	uint32_t running  = 0;
	uint64_t modules_found     = 0;
	uint64_t modules_built     = 0;
	uint64_t pipelines_created = 0;
};

}

PipelineCache::GuestClockHold::GuestClockHold() {
	KernelPauseGuestClock_nid_no_patch();
}

PipelineCache::GuestClockHold::~GuestClockHold() {
	KernelResumeGuestClock_nid_no_patch();
}

PipelineCache::StallScope::StallScope(PipelineCache& cache): StallScope(cache, true) {}

PipelineCache::StallScope::StallScope(PipelineCache& cache, bool hold_clock): m_cache(cache) {
	if (hold_clock) {
		m_clock_hold.emplace();
	}
	std::scoped_lock lock(cache.m_stall_mutex);
	if (cache.m_stall.threads++ == 0) {
		cache.m_stall.since = std::chrono::steady_clock::now();
	}
}

#if defined(ANYPS5_KYTY)
PipelineCache::StallScope::StallScope(PipelineCache& cache, const char* what, uint64_t hash, const char* why,
                                      bool hold_clock)
    : StallScope(cache, hold_clock) {
	PipelineRouteNote() = nullptr;
	Common::FrameProfile::Count(Common::FrameProfile::Counter::Waits);
	m_what    = what;
	m_hash    = hash;
	m_why     = why;
	StallSnapshot::EnterCompileWait(this, what, hash);
	std::scoped_lock lock(cache.m_stall_mutex);
	m_started = std::chrono::steady_clock::now();
	if (hash != 0) cache.m_shader_waits.push_back({this, hash, m_started, what, why});
}

static const char* ComputeWrites(const ShaderModule& module) {
	const auto& program = module.info;
	if (program.has_address_writes ||
	    std::ranges::any_of(program.info.buffers, [](const auto& buffer) { return buffer.written; })) {
		return "writes-buffers";
	}
	if (std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; })) {
		return "writes-images";
	}
	return "writes-nothing";
}

PipelineCache::StallScope::StallScope(PipelineCache& cache, const char* what, const ShaderModule& module)
    : StallScope(cache, what, module.info.shader_hash, ComputeWrites(module)) {
	m_variants[0] = module.id;
	m_programs[0] = module.info.shader_hash;
	m_compute     = true;
}

void PipelineCache::StallScope::Stages(const std::array<const ShaderModule*, 4>& stages) {
	for (size_t i = 0; i < stages.size(); i++) {
		m_variants[i] = stages[i] != nullptr ? stages[i]->id : 0u;
		m_programs[i] = stages[i] != nullptr ? stages[i]->info.shader_hash : 0u;
	}
}

void PipelineCache::NoteGenericServe(GenericServe state, uint64_t program) {
	if (state != GenericServe::Served && state != GenericServe::PipelineMissing &&
	    t_draw_generic.state != GenericServe::Served) {
		return;
	}
	t_draw_generic = {state, program};
}

std::string PipelineCache::TakeAddedCause() {
	return std::exchange(t_added_cause, {});
}

void PipelineCache::NoteWaitCause(const ProgramKey& key, const Program& program, const ShaderModule& module) {
	auto cause = ProgramWaitCause(key, program, module);
	t_added_cause = fmt::format(" cause={} variant={:016x}", cause, module.id);
	std::scoped_lock lock(m_stall_mutex);
	if (module.plain != nullptr) m_wait_causes.insert_or_assign(module.plain->id, cause);
	m_wait_causes.insert_or_assign(module.id, std::move(cause));
}

std::string PipelineCache::ProgramWaitCause(const ProgramKey& key, const Program& program,
                                            const ShaderModule& module) const {
	ProgramWaitFacts facts {.compute = key.stage == ShaderType::Compute, .draw = t_draw_generic.state,
	                        .calls = program.call_source != nullptr};
	size_t closest = SIZE_MAX;
	for (const auto& other: program.modules) {
		if (&other == &module) continue;
		size_t distance = 0;
		auto   reasons  = SpecializationDifference(module.specialization, other.specialization, distance);
		if (!std::ranges::equal(other.function_code, module.function_code)) {
			reasons += reasons.empty() ? "function-code" : "+function-code";
			distance++;
		}
		if (distance < closest) {
			closest          = distance;
			facts.difference = std::move(reasons);
		}
	}
	facts.other_variant = closest != SIZE_MAX;
	if (!facts.compute) {
		auto generic_key = key;
		const auto generic     = FindGenericGraphicsProgram(m_program_cache, generic_key);
		facts.generic_prepared = generic != m_program_cache.end() && !generic->second.modules.empty();
		facts.generic_refusal  = StartupRefusal(key.hash, true);
	}
	facts.recipe_refusal = StartupRefusal(key.hash, false);
	std::set<std::string> keys;
	const auto has = [](const ProgramKey& candidate, uint32_t marker) {
		return std::ranges::find(candidate.static_state, marker) != candidate.static_state.end();
	};
	for (const auto& [other, candidate]: m_program_cache) {
		if (other.stage != key.stage || other.hash != key.hash || &candidate == &program || candidate.modules.empty() ||
		    has(other, GenericGraphicsKey)) {
			continue;
		}
		bool named = false;
		for (const auto [marker, name]: {std::pair {RuntimeBuffersKey, "rb"},
		                                 std::pair {RuntimeSamplersKey, "rs"},
		                                 std::pair {TableShaderKeyMarker, "table"},
		                                 std::pair {LanePairsKey, "lane-pairs"}}) {
			if (has(other, marker) != has(key, marker)) {
				keys.insert(name);
				named = true;
			}
		}
		if (other.guest_traversal != key.guest_traversal) {
			keys.insert("guest-traversal");
		} else if (other.user_data_count != key.user_data_count) {
			keys.insert("user-data");
		} else if (!named) {
			keys.insert("static-interface");
		}
	}
	facts.other_keys = fmt::format("{}", fmt::join(keys, "+"));
	facts.known      = KnownProgram(key.hash);
	return DescribeProgramWait(facts);
}

std::string PipelineCache::StallCause(std::span<const uint64_t> variants, std::span<const uint64_t> programs,
                                      bool compute, const char* route) const {
	StallWaitFacts facts {.compute = compute, .draw = t_draw_generic.state, .route = route != nullptr ? route : ""};
	uint64_t       variant = compute || variants[3] == 0 ? variants[0] : variants[3];
	{
		std::scoped_lock lock(m_stall_mutex);
		for (const auto candidate: variants) {
			if (candidate == 0) continue;
			if (const auto found = m_wait_causes.find(candidate); found != m_wait_causes.end()) {
				facts.module_cause = found->second;
				variant            = candidate;
				break;
			}
		}
	}
	if (facts.module_cause.empty() && facts.draw == GenericServe::NoModule) {
		facts.generic_refusal = StartupRefusal(t_draw_generic.program != 0 ? t_draw_generic.program : programs[0], true);
	}
	return fmt::format(" cause={} variant={:016x}", DescribeStallWait(facts), variant);
}
#endif

PipelineCache::StallScope::~StallScope() {
#if defined(ANYPS5_KYTY)
	if (m_what != nullptr) StallSnapshot::LeaveCompileWait(this);
	const auto now = std::chrono::steady_clock::now();
	uint64_t   ns  = 0;
	{
		std::scoped_lock lock(m_cache.m_stall_mutex);
		if (--m_cache.m_stall.threads == 0) {
			m_cache.m_stall.ended = now;
		}
		if (m_hash != 0) std::erase_if(m_cache.m_shader_waits, [this](const auto& wait) { return wait.scope == this; });
		if (m_what != nullptr) {
			ns           = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now - m_started).count());
			auto& stats = m_cache.m_stall_stats;
			stats.count++;
			stats.total_ns += ns;
			stats.max_ns = std::max(stats.max_ns, ns);
			stats.over_100ms += ns >= 100'000'000u ? 1u : 0u;
			stats.over_500ms += ns >= 500'000'000u ? 1u : 0u;
		}
	}
	static const uint64_t log_ns = [] {
		const char* value = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
		return (value != nullptr ? std::strtoull(value, nullptr, 10) : 100u) * 1'000'000u;
	}();
	if (m_what != nullptr && ns >= log_ns) {
		const char* route = PipelineRouteNote();
		const auto  cause = m_variants[0] != 0 ? m_cache.StallCause(m_variants, m_programs, m_compute, route)
		                                       : std::string {};
		PrecompileLog("[kyty-gpl] stall {:.3f} s {} 0x{:016x} {}{}{}{} @{}", static_cast<double>(ns) / 1e9, m_what,
		              m_hash, route != nullptr ? route : "", m_why != nullptr ? " why=" : "",
		              m_why != nullptr ? m_why : "", cause, now.time_since_epoch().count());
	}
	if (m_what != nullptr && Common::FrameProfile::On()) [[unlikely]] {
		const auto  text  = m_variants[0] != 0 ? m_cache.StallCause(m_variants, m_programs, m_compute, PipelineRouteNote())
		                                       : std::string {};
		const auto  found = text.find("cause=");
		const auto  end   = found == std::string::npos ? found : text.find(' ', found);
		const auto  named = found == std::string::npos ? std::string(m_why != nullptr ? m_why : "")
		                                               : text.substr(found + 6, end == std::string::npos ? end : end - found - 6);
		Common::FrameProfile::Event(Common::FrameProfile::EventKind::Stall,
		                            m_compute ? Common::FrameProfile::OpKind::Dispatch : Common::FrameProfile::OpKind::Draw,
		                            m_hash, m_variants[0], static_cast<double>(ns) / 1e6,
		                            named.empty() ? std::string(m_what) : fmt::format("{} {}", m_what, named));
	}
#else
	std::scoped_lock lock(m_cache.m_stall_mutex);
	if (--m_cache.m_stall.threads == 0) {
		m_cache.m_stall.ended = std::chrono::steady_clock::now();
	}
#endif
}

#if defined(ANYPS5_KYTY)
void PipelineCache::NoteSubmitAheadRequest(const ProgramKey& key) {
	m_submit_ahead_pending.insert(key);
	auto& requested = key.stage == ShaderType::Compute ? m_submit_ahead.requested_compute
	                                                   : m_submit_ahead.requested_graphics;
	requested.fetch_add(1, std::memory_order_relaxed);
}

void PipelineCache::NoteSubmitAheadLookup(const ProgramKey& key, Program* program) {
	if (program != nullptr) {
		if (program->submit_ahead) {
			program->submit_ahead = false;
			m_submit_ahead.used_ready.fetch_add(1, std::memory_order_relaxed);
		}
		return;
	}
	if (!m_submit_ahead_pending.empty() && m_submit_ahead_pending.erase(key) != 0) {
		m_submit_ahead.used_compiling.fetch_add(1, std::memory_order_relaxed);
	}
}

void PipelineCache::NoteSubmitAheadDone(const ProgramKey& key, Program* program) {
	if (m_submit_ahead_pending.empty() || m_submit_ahead_pending.erase(key) == 0) {
		return;
	}
	if (program != nullptr) {
		program->submit_ahead = true;
		m_submit_ahead.finished.fetch_add(1, std::memory_order_relaxed);
	} else {
		m_submit_ahead.dropped.fetch_add(1, std::memory_order_relaxed);
	}
}

PipelineCache::SubmitAheadCounts PipelineCache::GetSubmitAheadCounts() const {
	const auto load = [](const std::atomic<uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
	return {.requested_graphics = load(m_submit_ahead.requested_graphics),
	        .requested_compute  = load(m_submit_ahead.requested_compute),
	        .finished           = load(m_submit_ahead.finished),
	        .used_ready         = load(m_submit_ahead.used_ready),
	        .used_compiling     = load(m_submit_ahead.used_compiling),
	        .known              = load(m_submit_ahead.known),
	        .refused            = load(m_submit_ahead.refused),
	        .dropped            = load(m_submit_ahead.dropped)};
}

void PipelineCache::LogStallStats(bool force) {
	const auto                    ahead = GetSubmitAheadCounts();
	const std::array<uint64_t, 8> submit_ahead {ahead.requested_graphics, ahead.requested_compute, ahead.finished,
	                                            ahead.used_ready,         ahead.used_compiling,    ahead.known,
	                                            ahead.refused,            ahead.dropped};
	if (force || submit_ahead != m_submit_ahead_logged) {
		m_submit_ahead_logged = submit_ahead;
		PrecompileLog("[kyty-submit-ahead] translations requested at submission {} ({} graphics, {} compute); "
		              "finished {}; used {} ({} ready at the draw or dispatch, {} still compiling); already known {}; "
		              "refused as failed before {}; dropped {}",
		              ahead.requested_graphics + ahead.requested_compute, ahead.requested_graphics,
		              ahead.requested_compute, ahead.finished, ahead.used_ready + ahead.used_compiling, ahead.used_ready,
		              ahead.used_compiling, ahead.known, ahead.refused, ahead.dropped);
	}
	const std::array<uint64_t, 3> speculative {m_speculative_failed.load(std::memory_order_relaxed),
	                                           m_speculative_refused.load(std::memory_order_relaxed),
	                                           m_speculative_skipped.load(std::memory_order_relaxed)};
	if (force || speculative != m_speculative_logged) {
		m_speculative_logged = speculative;
		PrecompileLog("[kyty-spec-compile] compiles ahead failed {} and refused before compiling {}, each kept for its "
		              "variant; {} later compiles ahead skipped as kept",
		              speculative[0], speculative[1], speculative[2]);
	}
	StallStats stats;
	{
		std::scoped_lock lock(m_stall_mutex);
		m_stall_stats.pipelines = m_pipelines_created.load(std::memory_order_relaxed);
		stats                   = m_stall_stats;
		if (!force && stats.count == m_stall_logged.count && stats.pipelines == m_stall_logged.pipelines) {
			return;
		}
		m_stall_logged = stats;
	}
	PrecompileLog("[kyty-gpl] stalls {} total {:.3f} s max {:.3f} s >=0.1s {} >=0.5s {}; driver pipelines {}",
	              stats.count, static_cast<double>(stats.total_ns) / 1e9, static_cast<double>(stats.max_ns) / 1e9,
	              stats.over_100ms, stats.over_500ms, stats.pipelines);
	if (!m_async_threads.empty()) {
		const auto waits = m_async_first_waits.load(std::memory_order_relaxed);
		const auto* render = m_render.load(std::memory_order_acquire);
		PrecompileLog("[kyty-async] mode {}: first draws waited {} times for {:.3f} s, {} served by the worker; "
		              "probes {} for {:.3f} s, {} created at once; flips {}",
		              Config::AsyncPipelinesProbe() ? 2 : 1, waits,
		              static_cast<double>(m_async_first_wait_ns.load(std::memory_order_relaxed)) / 1e9,
		              m_async_first_ready.load(std::memory_order_relaxed),
		              m_async_probes.load(std::memory_order_relaxed),
		              static_cast<double>(m_async_probe_ns.load(std::memory_order_relaxed)) / 1e9,
		              m_async_created_now.load(std::memory_order_relaxed),
		              render != nullptr ? render->FlipNumber() : 0u);
	}
	if (m_libraries != nullptr) {
		m_libraries->LogStats();
	}
	if (!m_chain_threads.empty()) {
		const auto prepared = m_chain_prepared.load(std::memory_order_relaxed);
		const auto failed   = m_chain_failed.load(std::memory_order_relaxed);
		const auto runs     = prepared + failed;
		static constexpr std::array<std::string_view, static_cast<size_t>(ChainRefusal::Count)> RefusalNames {
		    "stopping", "not chainable (calls, image heap or skipped program)", "resources not readable ahead",
		    "failed variant", "compile ahead refused", "not compiled", "attempts", "descriptor budget"};
		std::string refusals;
		for (size_t i = 0; i < RefusalNames.size(); i++) {
			const auto count = m_chain_refused[i].load(std::memory_order_relaxed);
			if (count == 0) continue;
			refusals += fmt::format("{}{} {}", refusals.empty() ? " (" : ", ", RefusalNames[i], count);
		}
		if (!refusals.empty()) refusals += "; the draw resolves its stages itself";
		if (!refusals.empty()) refusals += ")";
		PrecompileLog("[kyty-gpl] chains queued {} dropped {} prepared {} failed {}{} modules compiled {} ({:.1f} ms avg)",
		              m_chain_queued.load(std::memory_order_relaxed), m_chain_dropped.load(std::memory_order_relaxed),
		              prepared, failed, refusals, m_chain_compiled.load(std::memory_order_relaxed),
		              runs != 0 ? static_cast<double>(m_chain_ns.load(std::memory_order_relaxed)) / 1e6 /
		                              static_cast<double>(runs)
		                        : 0.0);
	}
}
#endif

PipelineCache::PipelineStall PipelineCache::GetPipelineStall() const {
	std::scoped_lock lock(m_stall_mutex);
	auto stall = m_stall;
#if defined(ANYPS5_KYTY)
	if (!m_shader_waits.empty()) {
		stall.hash = m_shader_waits.front().hash;
		stall.hash_since = m_shader_waits.front().since;
		stall.what = m_shader_waits.front().what;
		stall.why = m_shader_waits.front().why;
	}
#endif
	return stall;
}

void PipelineCache::StartPrecompile() {
	std::lock_guard lock(m_precompile_mutex);
	m_precompile_active = true;
	m_precompile = std::jthread([this](const std::stop_token& stop) {
		struct ActiveGuard {
			PipelineCache& owner;
			~ActiveGuard() {
				{
					std::lock_guard guard_lock(owner.m_precompile_mutex);
					owner.m_precompile_active = false;
				}
				owner.m_precompile_done.notify_all();
			}
		};
		const ActiveGuard active_guard {*this};
		Precompile(stop);
	});
}

void PipelineCache::RequestStopPrecompile() {
	std::lock_guard lock(m_precompile_mutex);
	if (m_precompile.joinable()) m_precompile.request_stop();
}

bool PipelineCache::WaitPrecompileUntil(std::chrono::steady_clock::time_point deadline) {
	std::unique_lock lock(m_precompile_mutex);
	return m_precompile_done.wait_until(lock, deadline, [this] { return !m_precompile_active; });
}

void PipelineCache::Precompile(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_PipelinePrecompile");
	using Clock = std::chrono::steady_clock;

	const auto estimate = [this] {
		const auto backlog = GetManifestBacklog();
		Estimate   e;
		e.pending          = backlog.pipelines;
		e.finished         = backlog.pipelines_done;
		e.shaders          = backlog.modules;
		e.shaders_finished = backlog.modules_done;
		e.running          = backlog.running;
		e.modules_found     = backlog.modules_found;
		e.modules_built     = backlog.modules_built;
		e.pipelines_created = backlog.pipelines_created;
		return e;
	};

	BlockingNoticeGate                     gate;
	bool                                   stalled    = false;
	Clock::time_point                      stall_since;
	Clock::time_point                      stall_logged;
#if defined(ANYPS5_KYTY)
	uint64_t                               stall_created = 0;
	uint64_t                               stall_modules = 0;
	uint64_t                               stall_waits   = 0;
#else
	uint64_t                               stall_base = 0;
#endif
	bool                                   shown       = false;
	Clock::time_point                      notice_shown_at;
	bool                                   bar_shown = false;
	std::optional<Clock::time_point>       bar_work_since;
	Clock::time_point                      bar_last_work;
	uint64_t                               bar_base = 0;
	const auto seconds = [](Clock::duration duration) { return std::chrono::duration<double>(duration).count(); };

	std::mutex                  sleep_mutex;
	std::condition_variable_any sleeper;
	const auto                  sleep = [&](Clock::duration period) {
		std::unique_lock lock(sleep_mutex);
		sleeper.wait_for(lock, stop, period, [] { return false; });
	};
#if defined(ANYPS5_KYTY)
	Clock::time_point next_heap_check {};
#if defined(__GLIBC__)
	struct SavedRelease {
		Clock::time_point logged = Clock::now();
		size_t            libraries = 0;
		uint32_t          trims     = 0;
		Clock::duration   trim_time {};
		uint64_t          returned  = 0;
		uint64_t          rss       = 0;
	} saved_release;
#endif
	Clock::time_point stats_logged = Clock::now();
	Clock::time_point shader_wait_logged;
#endif
	while (!stop.stop_requested()) {
		sleep(WatchPeriod);
#if defined(ANYPS5_KYTY)
		bool vram_pressure = false;
		if (m_graphics.CanReportMemoryUsage()) {
			const auto local = m_graphics.GetLocalMemoryUsage();
			vram_pressure    = local.target != 0 && local.usage > local.target;
		}
		constexpr uint64_t PipelineTrimBytes = 300ull << 20u;
		const bool         pipeline_pressure = m_graphics.DriverPipelineBytes() >= PipelineTrimBytes;
		if (Clock::now() >= next_heap_check) {
#if defined(__GLIBC__)
			if (m_retention == PipelineRetention::ReleaseSaved) {
				next_heap_check = Clock::now() + std::chrono::seconds(pipeline_pressure ? 2 : 5);
				if (vram_pressure || pipeline_pressure) {
					if (const auto released = ReleaseCachedReadyPipelines(); released != 0) {
						PrecompileLog("[kyty-heap-trim] released {} prepared pipelines the title has not used yet; they "
						              "are created again from the cache at first use",
						              released);
					}
				}
				if (m_libraries != nullptr) {
					saved_release.libraries += m_libraries->ReleaseUnused(Clock::duration::zero(), false);
					if (vram_pressure || pipeline_pressure) {
						const auto idle = pipeline_pressure ? std::chrono::seconds(5) : std::chrono::seconds(15);
						saved_release.libraries += m_libraries->ReleaseUnused(idle, false);
					}
				}
				const auto trim_start = Clock::now();
				const auto trim       = Common::TrimUnusedHeap();
				saved_release.trim_time += Clock::now() - trim_start;
				if (trim) {
					saved_release.trims++;
					saved_release.returned += trim->rss_before - std::min(trim->rss_before, trim->rss_after);
					saved_release.rss = trim->rss_after;
				}
				if (Clock::now() - saved_release.logged >= std::chrono::minutes(1)) {
					if (saved_release.libraries != 0 || saved_release.trims != 0) {
						const auto gib = [](uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ull << 30); };
						PrecompileLog("[kyty-heap-trim] last minute: released {} pipeline libraries once built, {} heap trims "
						              "returned {:.2f} GiB in {:.0f} ms, resident {:.2f} GiB after the last trim, {:.2f} GiB of "
						              "SPIR-V spilled",
						              saved_release.libraries, saved_release.trims, gib(saved_release.returned),
						              std::chrono::duration<double, std::milli>(saved_release.trim_time).count(),
						              gib(saved_release.rss), gib(m_spill != nullptr ? m_spill->Bytes() : 0));
					}
					saved_release = {};
				}
			} else
#endif
			{
				next_heap_check    = Clock::now() + std::chrono::seconds(pipeline_pressure ? 2 : 5);
				bool host_pressure = false;
#if defined(__GLIBC__)
				const auto memory = Common::ReadSystemMemory();
				host_pressure     = memory && memory->available < ManifestAdmission::Reserve(memory->total);
#endif
				if (host_pressure || vram_pressure || pipeline_pressure) {
					if (const auto released = ReleaseCachedReadyPipelines(); released != 0) {
						PrecompileLog("[kyty-heap-trim] released {} prepared pipelines the title has not used yet; they "
						              "are created again from the cache at first use",
						              released);
					}
					if (m_libraries != nullptr) {
						const auto unlinked = m_libraries->ReleaseUnused(Clock::duration::zero(), false);
						const auto idle     = pipeline_pressure ? std::chrono::seconds(5)
						                      : vram_pressure   ? std::chrono::seconds(15)
						                                        : std::chrono::minutes(1);
						const auto released = unlinked + m_libraries->ReleaseUnused(idle, false);
						if (released != 0) {
							PrecompileLog("[kyty-heap-trim] released {} idle pipeline libraries (vram_pressure={}); "
							              "they come back from the driver cache at a draw",
							              released, (vram_pressure || pipeline_pressure) ? 1 : 0);
						}
					}
#if defined(__GLIBC__)
					if (host_pressure) {
						const auto start = Clock::now();
						if (const auto trim = Common::TrimUnusedHeap()) {
							PrecompileLog("[kyty-heap-trim] available={} malloc_free={} rss_before={} rss_after={} elapsed_ms={}",
							              memory->available, trim->free_bytes, trim->rss_before, trim->rss_after,
							              std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count());
						}
					}
#endif
					if (!vram_pressure && !pipeline_pressure) {
						next_heap_check = Clock::now() + std::chrono::seconds(30);
					}
				}
			}
		}
		if (m_libraries != nullptr) {
			m_libraries->Tick();
		}
#if defined(__GLIBC__)
		if (const auto memory = Common::ReadSystemMemory()) {
			const bool has_headroom = !vram_pressure && memory->available > ManifestAdmission::Reserve(memory->total) * 2u;
			PreRehydrateWarmPipelines(has_headroom);
		}
#endif
		if (Clock::now() - stats_logged >= LogPeriod) {
			stats_logged = Clock::now();
			LogStallStats(false);
		}
#endif
		const auto e     = estimate();
		const auto stall = GetPipelineStall();
		const auto now   = Clock::now();
		const auto left  = std::max(e.pending, stall.threads);
#if defined(ANYPS5_KYTY)
		if (stall.hash != 0 && stall.hash_since != shader_wait_logged && now - stall.hash_since >= StallShown) {
			shader_wait_logged = stall.hash_since;
			PrecompileLog("[kyty-gpl] waiting_shader shader={:016x} elapsed_s={:.1f} monotonic_ns={}",
			              stall.hash, seconds(now - stall.hash_since),
			              std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
		}
#endif
		if (!stalled && stall.threads != 0 && now - stall.since >= StallShown) {
			stalled      = true;
			stall_since  = stall.since;
			stall_logged = now;
#if defined(ANYPS5_KYTY)
			stall_created = m_pipelines_created.load(std::memory_order_relaxed);
			stall_modules = m_chain_compiled.load(std::memory_order_relaxed);
			{
				std::scoped_lock lock(m_stall_mutex);
				stall_waits = m_stall_stats.count;
			}
#else
			stall_base = e.finished;
#endif
			PrecompileLog("Pipeline stall: the game has waited {:.1f} s for the pipelines the driver compiles "
			              "({} left)",
			              seconds(now - stall_since), left);
		} else if (stalled && stall.threads == 0 && now - stall.ended >= StallGap) {
			stalled = false;
#if defined(ANYPS5_KYTY)
			const uint64_t created = m_pipelines_created.load(std::memory_order_relaxed) - stall_created;
			const uint64_t modules = m_chain_compiled.load(std::memory_order_relaxed) - stall_modules;
			uint64_t       waits   = 0;
			{
				std::scoped_lock lock(m_stall_mutex);
				waits = m_stall_stats.count - stall_waits;
			}
			PrecompileLog("Pipeline stall: the game goes on after {:.1f} s ({} compiles finished meanwhile: {} "
			              "pipelines created by the driver, {} shader modules built by the chains; {} waits ended)",
			              seconds(stall.ended - stall_since), created + modules, created, modules, waits);
#else
			PrecompileLog("Pipeline stall: the game goes on after {:.1f} s ({} pipelines compiled meanwhile)",
			              seconds(stall.ended - stall_since), e.finished - stall_base);
#endif
		} else if (stalled && now - stall_logged >= LogPeriod) {
			stall_logged = now;
			PrecompileLog("Pipeline stall: {} pipelines left at {:.0f} s", left, seconds(now - stall_since));
		}
		if (m_manifest_warm) {
			const uint64_t finished = e.finished + e.shaders_finished;
			const uint32_t left     = e.pending + e.running + e.shaders;
			if (left != 0) {
				bar_last_work = now;
				if (!bar_shown && !bar_work_since) {
					bar_work_since = now;
					bar_base       = finished;
				}
			} else if (!bar_shown) {
				bar_work_since.reset();
			}
			if (!bar_shown && bar_work_since && now - *bar_work_since >= ManifestBarDelay) {
				bar_shown = true;
				PrecompileLog("Pipeline manifest bar: shown ({} pipelines left, {} shaders to translate)",
				              e.pending + e.running, e.shaders);
			} else if (bar_shown && now - bar_last_work >= ManifestBarLinger) {
				bar_shown = false;
				PrecompileLog("Pipeline manifest bar: hidden after {:.1f} s ({} shaders and pipelines done)",
				              seconds(now - *bar_work_since), finished - std::min(bar_base, finished));
				bar_work_since.reset();
			}
			if (bar_shown) {
				const auto done = static_cast<uint32_t>(finished - std::min(bar_base, finished));
				ShowManifestProgress({.done       = done,
				                      .total      = done + left,
				                      .pipelines  = e.pending + e.running,
				                      .shaders    = e.shaders,
				                      .cached     = e.modules_found,
				                      .translated = e.modules_built,
				                      .compiled   = e.pipelines_created});
			} else {
				HideManifestProgress();
			}
		}

		BlockingWait waiting {.threads = stall.threads, .since = stall.since};
#if defined(ANYPS5_KYTY)
		waiting.hash       = stall.hash;
		waiting.hash_since = stall.hash_since;
		waiting.cause      = stall.what;
		waiting.why        = stall.why;
#endif
		const auto notice = gate.Update(now, waiting);
		if (!notice) {
			if (shown) {
				shown = false;
				HidePrecompileNotice();
				PrecompileLog("Pipeline notice: hidden after {:.1f} s, {:.1f} s after the last wait of a draw or dispatch",
				              seconds(now - notice_shown_at), seconds(now - gate.LastBlocked()));
			}
			continue;
		}
		if (!shown) {
			shown           = true;
			notice_shown_at = now;
			PrecompileLog("Pipeline notice: shown, a draw or dispatch has waited {} s ({} game threads waiting, shader {:016x}, "
			              "{} pipelines pending, {} driver creations running)",
			              notice->seconds, notice->waiting_threads, notice->waiting_hash, e.pending,
			              GetDriverCreations(0.0).running);
		}
		ShowPrecompileNotice(*notice);
	}
	HidePrecompileNotice();
	HideManifestProgress();
#if defined(ANYPS5_KYTY)
	LogStallStats(true);
#endif
}

}
