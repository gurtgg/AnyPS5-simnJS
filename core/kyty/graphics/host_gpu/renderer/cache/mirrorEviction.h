#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_MIRROREVICTION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_MIRROREVICTION_H_

#include "graphics/host_gpu/renderer/cache/usageBitmap.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

struct MirrorEviction {
	static constexpr uint64_t MiB        = uint64_t {1} << 20u;
	static constexpr uint64_t Margin     = 256 * MiB;
	static constexpr uint64_t MaxBytes   = 512 * MiB;
	static constexpr uint64_t RushBytes  = 64 * MiB;
	static constexpr uint32_t YoungMs    = 3'000;
	static constexpr uint32_t YoungFolds = 3;
	static constexpr int64_t  CheckNs    = 1'000'000'000;
	static constexpr int64_t  RushNs     = 100'000'000;
	static constexpr int64_t  HorizonNs  = 1'000'000'000;
	static constexpr uint32_t NoChunk    = UINT32_MAX;

	struct Memory {
		uint64_t usage   = 0;
		uint64_t target  = 0;
		int64_t  taken   = 0;
		uint64_t spilled = 0;
	};

	struct Candidate {
		uint64_t block  = 0;
		uint32_t chunk  = NoChunk;
		uint32_t age    = 0;
		bool     device = false;
		bool     host   = false;
	};

	struct ChunkState {
		uint32_t live  = 0;
		bool     local = true;
	};

	[[nodiscard]] static constexpr uint32_t Stamp(int64_t since_ns) noexcept {
		const auto ms = std::max<int64_t>(since_ns, 0) / 1'000'000;
		return static_cast<uint32_t>(std::min<int64_t>(ms, int64_t {UINT32_MAX} - 1)) + 1u;
	}

	[[nodiscard]] static constexpr uint32_t OlderThan(uint32_t stamp) noexcept { return stamp > YoungMs ? stamp - YoungMs : 0u; }

	[[nodiscard]] static constexpr uint64_t Over(uint64_t usage, uint64_t target) noexcept {
		if (target == 0 || usage + Margin <= target) return 0;
		return usage + Margin - target;
	}

	template <typename Bound, typename Device, typename Host>
	static void Collect(uint64_t words, Bound&& bound, Device&& device, Host&& host, const UsageBitmap& used, uint32_t older_than,
	                    std::vector<Candidate>& out) {
		out.clear();
		if (older_than == 0) return;
		for (uint64_t word = 0; word < words; word++) {
			const uint64_t devices = device(word);
			const uint64_t hosts   = host(word);
			for (uint64_t bits = bound(word) & ~used.PendingWord(word); bits != 0; bits &= bits - 1) {
				const auto block = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
				const auto age   = used.Stamp(block);
				if (age >= older_than) continue;
				out.push_back({block, NoChunk, age, (devices >> (block % 64) & 1u) != 0, (hosts >> (block % 64) & 1u) != 0});
			}
		}
	}

	template <typename Settle, typename ChunkOf>
	static void Locate(std::vector<Candidate>& candidates, Settle&& settle, ChunkOf&& chunk_of) {
		if (candidates.empty()) return;
		settle();
		for (auto& candidate: candidates) candidate.chunk = chunk_of(candidate.block);
	}

	class Admission {
	public:
		[[nodiscard]] bool Local(const Memory& memory, uint64_t bytes, int64_t now) {
			Forget(std::max(memory.taken, now - HorizonNs));
			if (memory.target != 0 && Expected(memory.usage) + bytes > memory.target) return false;
			m_changes.push_back({now, static_cast<int64_t>(bytes)});
			return true;
		}

		void Freed(uint64_t bytes, int64_t now) {
			Forget(now - HorizonNs);
			m_changes.push_back({now, -static_cast<int64_t>(bytes)});
		}

	private:
		struct Change {
			int64_t at    = 0;
			int64_t bytes = 0;
		};

		void Forget(int64_t before) {
			std::erase_if(m_changes, [before](const Change& change) { return change.at < before; });
		}

		[[nodiscard]] uint64_t Expected(uint64_t usage) const noexcept {
			int64_t delta = 0;
			for (const auto& change: m_changes) delta += change.bytes;
			if (delta >= 0) return usage + static_cast<uint64_t>(delta);
			return usage - std::min(usage, static_cast<uint64_t>(-delta));
		}

		std::vector<Change> m_changes;
	};

	static void Choose(std::vector<Candidate>& candidates, std::span<const uint32_t> live, uint32_t slots, uint64_t block_bytes,
	                   uint64_t over, std::vector<uint64_t>& out, uint64_t max_bytes = MaxBytes) {
		out.clear();
		if (over == 0 || candidates.empty() || slots == 0 || block_bytes == 0) return;
		const auto chunks      = live.size();
		const auto chunk_bytes = uint64_t {slots} * block_bytes;
		uint64_t   spare       = 0;
		for (const auto used: live) {
			if (used != 0) spare += uint64_t {slots - std::min(used, slots)} * block_bytes;
		}
		std::vector<uint32_t> picked(chunks, 0), newest(chunks, 0);
		std::vector<uint8_t>  device(chunks, 0), chosen(chunks, 0);
		for (const auto& candidate: candidates) {
			if (candidate.chunk >= chunks) continue;
			picked[candidate.chunk]++;
			newest[candidate.chunk] = std::max(newest[candidate.chunk], candidate.age);
			device[candidate.chunk] |= candidate.device ? 1u : 0u;
		}
		std::vector<uint32_t> whole;
		for (uint32_t chunk = 0; chunk < chunks; chunk++) {
			if (live[chunk] != 0 && picked[chunk] == live[chunk]) whole.push_back(chunk);
		}
		std::sort(whole.begin(), whole.end(), [&](uint32_t a, uint32_t b) {
			if (device[a] != device[b]) return device[a] < device[b];
			if (live[a] != live[b]) return live[a] < live[b];
			if (newest[a] != newest[b]) return newest[a] < newest[b];
			return a < b;
		});
		uint64_t reclaimed = 0, evicted = 0;
		for (const auto chunk: whole) {
			if (reclaimed >= over) break;
			const auto bytes = uint64_t {live[chunk]} * block_bytes;
			if (evicted + bytes > max_bytes) continue;
			chosen[chunk] = 1;
			reclaimed += chunk_bytes;
			evicted += bytes;
			spare -= std::min(spare, chunk_bytes - bytes);
		}
		std::vector<Candidate> rest;
		for (const auto& candidate: candidates) {
			if (candidate.chunk < chunks && chosen[candidate.chunk] != 0) {
				out.push_back(candidate.block);
			} else {
				rest.push_back(candidate);
			}
		}
		if (reclaimed < over) {
			const auto missing = over - reclaimed;
			const auto partial = std::min(missing > spare ? missing - spare : 0, max_bytes - evicted);
			const auto count   = std::min<uint64_t>((partial + block_bytes - 1) / block_bytes, rest.size());
			const auto left    = [&](const Candidate& candidate) -> uint32_t {
				if (candidate.chunk >= chunks) return slots;
				return live[candidate.chunk] - std::min(live[candidate.chunk], picked[candidate.chunk]);
			};
			std::partial_sort(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(count), rest.end(),
			                  [&](const Candidate& a, const Candidate& b) {
				                  if (a.device != b.device) return !a.device;
				                  if (left(a) != left(b)) return left(a) < left(b);
				                  if (a.age != b.age) return a.age < b.age;
				                  return a.block < b.block;
			                  });
			for (uint64_t index = 0; index < count; index++) out.push_back(rest[index].block);
		}
		std::sort(out.begin(), out.end());
	}

	static void Reclaim(const std::vector<Candidate>& candidates, std::span<const ChunkState> chunks, uint64_t block_bytes,
	                    std::vector<uint64_t>& out) {
		std::vector<uint32_t> picked(chunks.size(), 0), newest(chunks.size(), 0);
		std::vector<uint8_t>  addressed(chunks.size(), 0);
		for (const auto& candidate: candidates) {
			if (candidate.chunk >= chunks.size() || chunks[candidate.chunk].local) continue;
			picked[candidate.chunk]++;
			newest[candidate.chunk] = std::max(newest[candidate.chunk], candidate.age);
			addressed[candidate.chunk] |= candidate.device ? 1u : 0u;
		}
		std::vector<uint32_t> whole;
		for (uint32_t chunk = 0; chunk < chunks.size(); chunk++) {
			if (!chunks[chunk].local && chunks[chunk].live != 0 && picked[chunk] == chunks[chunk].live && addressed[chunk] == 0) {
				whole.push_back(chunk);
			}
		}
		std::sort(whole.begin(), whole.end(), [&](uint32_t a, uint32_t b) { return newest[a] != newest[b] ? newest[a] < newest[b] : a < b; });
		std::vector<uint8_t> chosen(chunks.size(), 0);
		uint64_t             bytes = 0;
		for (const auto chunk: whole) {
			const auto live = uint64_t {chunks[chunk].live} * block_bytes;
			if (bytes + live > MaxBytes) continue;
			chosen[chunk] = 1;
			bytes += live;
		}
		for (const auto& candidate: candidates) {
			if (candidate.chunk < chunks.size() && chosen[candidate.chunk] != 0) out.push_back(candidate.block);
		}
	}

	class Picker {
		struct IgnoreTrace {
			void operator()(std::span<const Candidate>, std::span<const ChunkState>) const noexcept {}
		};

	public:
		template <typename Bound, typename Device, typename Host, typename Settle, typename ChunkOf, typename Chunks,
		          typename Trace = IgnoreTrace>
		const std::vector<uint64_t>& Pick(uint64_t words, Bound&& bound, Device&& device, Host&& host, const UsageBitmap& used,
		                                  uint32_t older_than, uint64_t over, uint32_t slots, uint64_t block_bytes, Settle&& settle,
		                                  ChunkOf&& chunk_of, Chunks&& chunks, Trace&& trace = {},
		                                  uint64_t max_bytes = MaxBytes) {
			m_chosen.clear();
			Collect(words, bound, device, host, used, older_than, m_candidates);
			if (over == 0) std::erase_if(m_candidates, [](const Candidate& candidate) { return !candidate.host; });
			if (m_candidates.empty()) {
				trace({}, {});
				return m_chosen;
			}
			Locate(m_candidates, settle, chunk_of);
			m_chunks.clear();
			chunks(m_chunks);
			trace(m_candidates, m_chunks);
			Reclaim(m_candidates, m_chunks, block_bytes, m_chosen);
			if (over != 0) {
				m_live.assign(m_chunks.size(), 0);
				for (size_t chunk = 0; chunk < m_chunks.size(); chunk++) {
					if (m_chunks[chunk].local) m_live[chunk] = m_chunks[chunk].live;
				}
				std::erase_if(m_candidates, [this](const Candidate& candidate) {
					return candidate.chunk < m_chunks.size() && !m_chunks[candidate.chunk].local;
				});
				Choose(m_candidates, m_live, slots, block_bytes, over, m_pressed, max_bytes);
				m_chosen.insert(m_chosen.end(), m_pressed.begin(), m_pressed.end());
			}
			std::sort(m_chosen.begin(), m_chosen.end());
			return m_chosen;
		}

	private:
		std::vector<Candidate>  m_candidates;
		std::vector<ChunkState> m_chunks;
		std::vector<uint32_t>   m_live;
		std::vector<uint64_t>   m_pressed;
		std::vector<uint64_t>   m_chosen;
	};

	class Pacer {
	public:
		[[nodiscard]] uint32_t StampAt(int64_t now_ns) noexcept {
			if (m_epoch == 0) m_epoch = now_ns;
			return Stamp(now_ns - m_epoch);
		}

		void Fold(uint32_t stamp) noexcept { m_folds[m_count++ % YoungFolds] = stamp; }

		[[nodiscard]] uint32_t LastFold() const noexcept {
			return m_count != 0 ? m_folds[(m_count - 1) % YoungFolds] : 0;
		}

		[[nodiscard]] uint32_t Cutoff(uint32_t now) const noexcept {
			if (m_count < YoungFolds) return 0;
			return std::min(OlderThan(now), m_folds[m_count % YoungFolds]);
		}

		void NoteFresh(uint64_t bytes) noexcept { m_fresh += bytes; }

		[[nodiscard]] bool Pressured() const noexcept { return m_pressured; }

		[[nodiscard]] bool Due(int64_t now_ns) const noexcept {
			const auto since = now_ns - m_check;
			return since >= CheckNs || (m_pressured && m_fresh >= RushBytes && since >= RushNs);
		}

		template <typename Sample, typename Pick, typename Evict>
		uint64_t Run(int64_t now_ns, Sample&& sample, Pick&& pick, Evict&& evict) {
			if (!Due(now_ns)) return 0;
			m_check = now_ns;
			m_fresh = 0;
			const Memory memory = sample();
			const auto   over   = Over(memory.usage, memory.target);
			m_pressured         = over != 0;
			if (over == 0 && memory.spilled == 0) return 0;
			const auto cutoff = Cutoff(StampAt(now_ns));
			if (cutoff == 0) return 0;
			return evict(pick(over, cutoff));
		}

	private:
		std::array<uint32_t, YoungFolds> m_folds {};
		uint64_t                         m_count     = 0;
		int64_t                          m_epoch     = 0;
		int64_t                          m_check     = INT64_MIN / 2;
		uint64_t                         m_fresh     = 0;
		bool                             m_pressured = false;
	};
};

}

#endif
