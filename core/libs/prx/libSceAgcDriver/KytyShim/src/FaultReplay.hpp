#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#endif

namespace KytyShim::FaultReplay {

#ifdef _WIN32
using Context = CONTEXT;

inline std::uint64_t* Register(CONTEXT& context, int index) {
    DWORD64* const registers[16] = {&context.Rax, &context.Rcx, &context.Rdx, &context.Rbx, &context.Rsp, &context.Rbp,
                                    &context.Rsi, &context.Rdi, &context.R8,  &context.R9,  &context.R10, &context.R11,
                                    &context.R12, &context.R13, &context.R14, &context.R15};
    return reinterpret_cast<std::uint64_t*>(registers[index]);
}

inline std::uint64_t InstructionPointer(const CONTEXT& context) { return context.Rip; }
inline void          SetInstructionPointer(CONTEXT& context, std::uint64_t rip) { context.Rip = rip; }
inline std::uint64_t StackPointer(const CONTEXT& context) { return context.Rsp; }
inline std::uint64_t Flags(const CONTEXT& context) { return context.EFlags; }
inline void          SetFlags(CONTEXT& context, std::uint64_t flags) { context.EFlags = static_cast<DWORD>(flags); }
#else
using Context = ucontext_t;

constexpr int GeneralRegisters[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                      REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};

inline std::uint64_t* Register(ucontext_t& context, int index) {
    return reinterpret_cast<std::uint64_t*>(&context.uc_mcontext.gregs[GeneralRegisters[index]]);
}

inline std::uint64_t InstructionPointer(const ucontext_t& context) { return static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_RIP]); }
inline void          SetInstructionPointer(ucontext_t& context, std::uint64_t rip) { context.uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(rip); }
inline std::uint64_t StackPointer(const ucontext_t& context) { return static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_RSP]); }
inline std::uint64_t Flags(const ucontext_t& context) { return static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_EFL]); }
inline void          SetFlags(ucontext_t& context, std::uint64_t flags) { context.uc_mcontext.gregs[REG_EFL] = static_cast<greg_t>(flags); }
#endif

constexpr std::uint64_t TrapFlag = 0x100;
constexpr std::uint64_t Span     = 64;
constexpr std::size_t   Slots    = 1024;

struct Operand {
    int           base  = -1;
    int           index = -1;
    std::uint32_t scale = 0;
    std::int64_t  disp  = 0;
    int           reg   = -1;
    int           vvvv  = -1;
    std::uint8_t  width = static_cast<std::uint8_t>(Span);
};

struct StoreRange {
    std::uint64_t begin = 0;
    std::uint64_t size  = 0;
};

struct Slot {
    std::atomic<std::int64_t> thread {0};
    int                       reg      = 0;
    std::uint64_t             delta    = 0;
    std::uint64_t             expected = 0;
    std::uint64_t             rip      = 0;
    std::uint64_t             rsp      = 0;
    bool                      trap     = false;
    bool                      restores = true;
    StoreRange                store {};
#ifndef _WIN32
    sigset_t                  mask {};
#endif
};

inline Slot              g_slots[Slots];
inline std::atomic<bool> g_broken {false};

struct ReplayStormSlot {
    std::atomic<std::uint64_t> page_and_count {0};
    std::atomic<std::uint64_t> window_ns {0};
    std::atomic<std::uint64_t> retirement {UINT64_MAX};
};

struct ReplayStormTracker {
    static constexpr std::size_t   Slots          = 256u;
    static constexpr std::uint64_t Threshold      = 256u;
    static constexpr std::uint64_t WindowNs       = 50'000'000ull;
    static constexpr std::uint64_t CooldownNs     = 50'000'000ull;
    static constexpr std::uint64_t MaxCooldownNs  = 800'000'000ull;
    static constexpr std::uint64_t BackoffResetNs = 2'000'000'000ull;
    static constexpr std::uint64_t NeverRetired   = UINT64_MAX;
    static constexpr std::uint64_t CooldownMask   = 7u;
    static constexpr std::uint64_t MaxBackoff     = 4u;
    static_assert((CooldownNs << MaxBackoff) == MaxCooldownNs);

    alignas(64) ReplayStormSlot slots[Slots];

    template <typename NowNs, typename CanRetire>
    bool ShouldRetire(std::uint64_t address, NowNs&& now_ns, CanRetire&& can_retire) {
        const std::uint64_t page  = address >> 12u;
        auto&               slot  = slots[(page ^ (page >> 8u) ^ (page >> 16u)) & (Slots - 1u)];
        const std::uint64_t prev  = slot.page_and_count.load(std::memory_order_relaxed);
        std::uint64_t       count = 1u;
        if ((prev >> 12u) == page) {
            count = (prev & 0xfffu) + 1u;
            if (count > 0xfffu) count = 0xfffu;
        }
        if (count == 1u) {
            slot.window_ns.store(now_ns(), std::memory_order_relaxed);
            slot.page_and_count.store((page << 12u) | count, std::memory_order_relaxed);
            return false;
        }
        if (count >= Threshold) {
            const std::uint64_t now   = now_ns();
            const std::uint64_t start = slot.window_ns.load(std::memory_order_relaxed);
            if (now < start || now - start > WindowNs) {
                slot.window_ns.store(now, std::memory_order_relaxed);
                slot.page_and_count.store((page << 12u) | 1u, std::memory_order_relaxed);
                return false;
            }
            auto       retirement = slot.retirement.load(std::memory_order_relaxed);
            const auto time       = now & ~CooldownMask;
            const auto last       = retirement & ~CooldownMask;
            const auto backoff    = retirement & CooldownMask;
            const bool first      = retirement == NeverRetired;
            if (first || (time >= last && time - last >= (CooldownNs << backoff))) {
                if (!can_retire(address)) {
                    slot.page_and_count.store((page << 12u) | (Threshold - 32u), std::memory_order_relaxed);
                    return false;
                }
                const auto next_backoff = first || time - last > BackoffResetNs
                                              ? 0u : (backoff < MaxBackoff ? backoff + 1u : MaxBackoff);
                if (slot.retirement.compare_exchange_strong(retirement, time | next_backoff,
                                                           std::memory_order_relaxed)) {
                    slot.page_and_count.store(page << 12u, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        slot.page_and_count.store((page << 12u) | count, std::memory_order_relaxed);
        return false;
    }

    template <typename NowNs>
    bool ShouldRetire(std::uint64_t address, NowNs&& now_ns) {
        return ShouldRetire(address, std::forward<NowNs>(now_ns), [](std::uint64_t) { return true; });
    }
};

enum class RegisterUse { None, FullWrite, Read };

struct Prefixes {
    bool operand16 = false;
    bool repne     = false;
    bool rep       = false;
};

inline bool HasModRmOneByte(std::uint8_t op) {
    if (op < 0x40) return (op & 7u) < 4u;
    return op == 0x63 || op == 0x69 || op == 0x6B || (op >= 0x80 && op <= 0x8F) || op == 0xC0 || op == 0xC1 || op == 0xC6 ||
           op == 0xC7 || (op >= 0xD0 && op <= 0xD3) || (op >= 0xD8 && op <= 0xDF) || op == 0xF6 || op == 0xF7 || op == 0xFE ||
           op == 0xFF;
}

inline bool HasModRmTwoByte(std::uint8_t op) {
    if ((op >= 0x05 && op <= 0x09) || op == 0x0B || op == 0x0E || (op >= 0x30 && op <= 0x37) || op == 0x77) return false;
    if ((op >= 0x80 && op <= 0x8F) || (op >= 0xA0 && op <= 0xA2) || (op >= 0xA8 && op <= 0xAA) || (op >= 0xC8 && op <= 0xCF)) return false;
    return true;
}

inline bool ClassifyOneByte(std::uint8_t op, std::uint32_t reg, const Prefixes& prefixes, RegisterUse& use, bool& byte_reg) {
    if (op < 0x40) {
        use      = RegisterUse::Read;
        byte_reg = (op & 1u) == 0;
        return (op & 7u) >= 2 || (op & 0x38u) == 0x38;
    }
    switch (op) {
        case 0x80:
        case 0x81:
        case 0x82:
        case 0x83: use = RegisterUse::None; return reg == 7;
        case 0x86:
        case 0x87:
        case 0x88:
        case 0x89:
        case 0x8F:
        case 0xC0:
        case 0xC1:
        case 0xC6:
        case 0xC7:
        case 0xD0:
        case 0xD1:
        case 0xD2:
        case 0xD3:
        case 0xFE: return false;
        case 0x63:
        case 0x69:
        case 0x6B:
        case 0x8B: use = prefixes.operand16 ? RegisterUse::Read : RegisterUse::FullWrite; return true;
        case 0x84:
        case 0x8A:
            use      = RegisterUse::Read;
            byte_reg = true;
            return true;
        case 0x85: use = RegisterUse::Read; return true;
        case 0x8C:
        case 0x8E: return false;
        case 0xDD: use = RegisterUse::None; return reg != 4;
        case 0xF6:
        case 0xF7: use = RegisterUse::None; return reg < 2;
        case 0xFF: use = RegisterUse::None; return reg == 2 || reg == 4 || reg == 6;
        default: use = RegisterUse::None; return true;
    }
}

inline bool ClassifyTwoByte(std::uint8_t op, std::uint32_t reg, const Prefixes& prefixes, RegisterUse& use) {
    use = RegisterUse::None;
    if (op == 0x0D || (op >= 0x18 && op <= 0x1F) || (op >= 0x50 && op <= 0x7F) || (op >= 0xD0 && op <= 0xFE)) return true;
    if ((op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F)) {
        if ((op == 0x2C || op == 0x2D) && (prefixes.repne || prefixes.rep)) use = RegisterUse::FullWrite;
        return true;
    }
    if (op >= 0x40 && op <= 0x4F) {
        use = RegisterUse::Read;
        return true;
    }
    switch (op) {
        case 0xAE: return reg == 2;
        case 0xA3:
        case 0xAF: use = RegisterUse::Read; return true;
        case 0xB6:
        case 0xB7:
        case 0xBE:
        case 0xBF: use = prefixes.operand16 ? RegisterUse::Read : RegisterUse::FullWrite; return true;
        case 0xB8:
            use = prefixes.operand16 ? RegisterUse::Read : RegisterUse::FullWrite;
            return prefixes.rep;
        case 0xBC:
        case 0xBD: use = prefixes.rep && !prefixes.operand16 ? RegisterUse::FullWrite : RegisterUse::Read; return true;
        case 0xBA: return reg == 4;
        case 0xC2:
        case 0xC4:
        case 0xC5:
        case 0xC6: return true;
        default: return false;
    }
}

inline bool ClassifyThreeByte38(std::uint8_t op, const Prefixes& prefixes, RegisterUse& use) {
    use = RegisterUse::None;
    if (op < 0xF0) return true;
    if (op != 0xF0 && op != 0xF1) return false;
    use = op == 0xF0 && !prefixes.repne && !prefixes.operand16 ? RegisterUse::FullWrite : RegisterUse::Read;
    return true;
}

inline bool ClassifyVex(std::uint32_t map, std::uint8_t op, std::uint32_t reg, RegisterUse& use, bool& vvvv_read) {
    use = RegisterUse::None;
    if (map == 1) {
        if (op == 0x2C || op == 0x2D) use = RegisterUse::FullWrite;
        return op != 0xAE || reg == 2 || reg == 3;
    }
    if (map == 2) {
        if ((op >= 0x90 && op <= 0x93) || op == 0xF6) return false;
        if (op == 0xF2 || op == 0xF5 || op == 0xF7) {
            use       = RegisterUse::FullWrite;
            vvvv_read = true;
            return true;
        }
        if (op == 0xF3) return reg >= 1 && reg <= 3;
        return op < 0xF0;
    }
    if (map == 3) {
        if (op == 0x60 || op == 0x61) return false;
        if (op == 0xF0) use = RegisterUse::FullWrite;
        return op < 0xF0 || op == 0xF0;
    }
    return false;
}

inline bool DecodeMemoryWithLength(const std::uint8_t* code, std::size_t i, std::uint32_t mod, std::uint32_t rm, bool rex_x, bool rex_b,
                                   Operand& out, bool allow_rip_relative, bool* rip_relative, std::size_t* end_offset) {
    if (rip_relative != nullptr) *rip_relative = false;
    if (rm == 4) {
        const auto sib   = code[i++];
        const int  index = static_cast<int>(((sib >> 3u) & 7u) | (rex_x ? 8u : 0u));
        out.scale        = sib >> 6u;
        out.index        = index == 4 ? -1 : index;
        if ((sib & 7u) == 5 && mod == 0) {
            std::int32_t disp = 0;
            std::memcpy(&disp, code + i, sizeof(disp));
            out.disp = disp;
            i += 4;
            if (end_offset != nullptr) *end_offset = i;
            return i <= 15;
        }
        out.base = static_cast<int>((sib & 7u) | (rex_b ? 8u : 0u));
    } else if (rm == 5 && mod == 0) {
        if (!allow_rip_relative) return false;
        std::int32_t disp = 0;
        std::memcpy(&disp, code + i, sizeof(disp));
        out.disp = disp;
        i += 4;
        if (rip_relative != nullptr) *rip_relative = true;
        if (end_offset != nullptr) *end_offset = i;
        return i <= 15;
    } else {
        out.base = static_cast<int>(rm | (rex_b ? 8u : 0u));
    }
    if (mod == 1) {
        out.disp = static_cast<std::int8_t>(code[i]);
        i += 1;
    } else if (mod == 2) {
        std::int32_t disp = 0;
        std::memcpy(&disp, code + i, sizeof(disp));
        out.disp = disp;
        i += 4;
    }
    if (end_offset != nullptr) *end_offset = i;
    return i <= 15;
}

inline bool DecodeMemory(const std::uint8_t* code, std::size_t i, std::uint32_t mod, std::uint32_t rm, bool rex_x, bool rex_b, Operand& out) {
    return DecodeMemoryWithLength(code, i, mod, rm, rex_x, rex_b, out, false, nullptr, nullptr);
}

inline std::uint8_t GpWidth(bool rex_w, const Prefixes& prefixes) {
    return rex_w ? 8 : (prefixes.operand16 ? 2 : 4);
}

inline std::uint8_t WidthOneByte(std::uint8_t op, std::uint32_t reg, const Prefixes& prefixes, bool rex_w) {
    if (op < 0x40) return (op & 1u) == 0 ? 1 : GpWidth(rex_w, prefixes);
    switch (op) {
        case 0x63: return prefixes.operand16 && !rex_w ? 2 : 4;
        case 0x69:
        case 0x6B:
        case 0x81:
        case 0x83:
        case 0x85:
        case 0x8B:
        case 0xF7: return GpWidth(rex_w, prefixes);
        case 0x80:
        case 0x82:
        case 0x84:
        case 0x8A:
        case 0xF6: return 1;
        case 0xFF: return (reg == 2 || reg == 4 || reg == 6) && !prefixes.operand16 ? 8 : static_cast<std::uint8_t>(Span);
        default: return static_cast<std::uint8_t>(Span);
    }
}

inline std::uint8_t WidthTwoByte(std::uint8_t op, std::uint32_t reg, const Prefixes& prefixes, bool rex_w) {
    if (op >= 0x40 && op <= 0x4F) return GpWidth(rex_w, prefixes);
    if (op == 0xB6 || op == 0xBE) return 1;
    if (op == 0xB7 || op == 0xBF) return 2;
    if (op == 0xAF || op == 0xB8 || op == 0xBC || op == 0xBD) return GpWidth(rex_w, prefixes);
    if (op == 0xAE) return reg == 2 ? 4 : static_cast<std::uint8_t>(Span);
    if (prefixes.rep && prefixes.repne) return static_cast<std::uint8_t>(Span);
    switch (op) {
        case 0x10:
        case 0x51:
        case 0x52:
        case 0x53:
        case 0x58:
        case 0x59:
        case 0x5C:
        case 0x5D:
        case 0x5E:
        case 0x5F:
        case 0xC2: return prefixes.rep ? 4 : (prefixes.repne ? 8 : 16);
        case 0x12: return prefixes.rep ? 16 : 8;
        case 0x16: return prefixes.rep ? 16 : (prefixes.repne ? static_cast<std::uint8_t>(Span) : 8);
        case 0x28:
        case 0x54:
        case 0x55:
        case 0x56:
        case 0x57: return !prefixes.rep && !prefixes.repne ? 16 : static_cast<std::uint8_t>(Span);
        case 0x2C:
        case 0x2D: return prefixes.rep ? 4 : (prefixes.repne ? 8 : static_cast<std::uint8_t>(Span));
        case 0x2E:
        case 0x2F: return (prefixes.rep || prefixes.repne) ? static_cast<std::uint8_t>(Span) : (prefixes.operand16 ? 8 : 4);
        case 0x5B: return !prefixes.repne ? 16 : static_cast<std::uint8_t>(Span);
        case 0x6E: return !prefixes.rep && !prefixes.repne ? (rex_w ? 8 : 4) : static_cast<std::uint8_t>(Span);
        case 0x6F:
            if (prefixes.repne) return static_cast<std::uint8_t>(Span);
            if (prefixes.rep) return prefixes.operand16 ? static_cast<std::uint8_t>(Span) : 16;
            return prefixes.operand16 ? 16 : 8;
        case 0x7E: return prefixes.rep && !prefixes.operand16 ? 8 : static_cast<std::uint8_t>(Span);
        default: return static_cast<std::uint8_t>(Span);
    }
}

inline std::uint8_t WidthThreeByte38(std::uint8_t op, const Prefixes& prefixes, bool rex_w) {
    if (op == 0xF0) return prefixes.repne ? 1 : (!prefixes.rep ? GpWidth(rex_w, prefixes) : static_cast<std::uint8_t>(Span));
    if (op == 0xF1) return prefixes.repne ? GpWidth(rex_w, prefixes) : static_cast<std::uint8_t>(Span);
    return op < 0xF0 ? 16 : static_cast<std::uint8_t>(Span);
}

inline std::uint8_t WidthVex(std::uint32_t map, std::uint8_t op, std::uint32_t reg, bool vex_w, bool vex_l, std::uint32_t vex_pp) {
    const std::uint8_t vector = vex_l ? 32 : 16;
    if (map == 1) {
        switch (op) {
            case 0x10:
            case 0x51:
            case 0x52:
            case 0x53:
            case 0x58:
            case 0x59:
            case 0x5C:
            case 0x5D:
            case 0x5E:
            case 0x5F:
            case 0xC2: return vex_pp == 2 ? 4 : (vex_pp == 3 ? 8 : vector);
            case 0x12: return vex_pp == 2 ? vector : (vex_pp == 3 ? (vex_l ? 32 : 8) : 8);
            case 0x16: return vex_pp <= 1 ? 8 : vector;
            case 0x2C:
            case 0x2D: return vex_pp == 2 ? 4 : (vex_pp == 3 ? 8 : vector);
            case 0x2E:
            case 0x2F: return vex_pp == 0 ? 4 : (vex_pp == 1 ? 8 : vector);
            case 0x6E: return vex_pp == 1 ? (vex_w ? 8 : 4) : vector;
            case 0x7E: return vex_pp == 2 ? 8 : vector;
            case 0xAE: return reg == 2 || reg == 3 ? 4 : static_cast<std::uint8_t>(Span);
            default: return vector;
        }
    }
    if (map == 2) {
        if (op == 0xF2 || op == 0xF3 || op == 0xF5 || op == 0xF7) return vex_w ? 8 : 4;
        if (vex_pp == 1) {
            if (!vex_w) {
                if (op == 0x18 || op == 0x58) return 4;
                if (op == 0x19 || op == 0x59) return 8;
                if (op == 0x1A || op == 0x5A) return 16;
                if (op == 0x78) return 1;
                if (op == 0x79) return 2;
            }
            if (op >= 0x99 && op <= 0xBF && (op & 0x09u) == 0x09u) return vex_w ? 8 : 4;
        }
        return op < 0xF0 ? vector : static_cast<std::uint8_t>(Span);
    }
    if (map == 3) {
        if (op == 0xF0) return vex_w ? 8 : 4;
        if (vex_pp == 1 && op == 0x0A) return 4;
        if (vex_pp == 1 && op == 0x0B) return 8;
        return op < 0xF0 ? vector : static_cast<std::uint8_t>(Span);
    }
    return static_cast<std::uint8_t>(Span);
}

inline bool Decode(const std::uint8_t* code, Operand& out) {
    std::size_t i = 0;
    Prefixes    prefixes;
    for (; i < 14; i++) {
        const auto b = code[i];
        if (b == 0x66) {
            prefixes.operand16 = true;
            continue;
        }
        if (b == 0xF2) {
            prefixes.repne = true;
            continue;
        }
        if (b == 0xF3) {
            prefixes.rep = true;
            continue;
        }
        if (b == 0xF0 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x26) continue;
        if (b == 0x64 || b == 0x65 || b == 0x67) return false;
        break;
    }
    if (i >= 14) return false;
    bool rex   = false;
    bool rex_w = false;
    bool rex_r = false;
    bool rex_x = false;
    bool rex_b = false;
    if ((code[i] & 0xF0u) == 0x40u) {
        rex   = true;
        rex_w = (code[i] & 8u) != 0;
        rex_r = (code[i] & 4u) != 0;
        rex_x = (code[i] & 2u) != 0;
        rex_b = (code[i] & 1u) != 0;
        i++;
    }
    const auto    b      = code[i];
    bool          vex    = false;
    bool          vex_w  = false;
    bool          vex_l  = false;
    std::uint32_t vex_pp = 0;
    std::uint32_t map    = 0;
    std::uint8_t  opcode = 0;
    std::uint32_t vvvv   = 0;
    if (b == 0xC5) {
        if (rex) return false;
        vex    = true;
        map    = 1;
        rex_r  = (code[i + 1] & 0x80u) == 0;
        vvvv   = (~code[i + 1] >> 3u) & 0xFu;
        vex_l  = (code[i + 1] & 4u) != 0;
        vex_pp = code[i + 1] & 3u;
        opcode = code[i + 2];
        i += 3;
    } else if (b == 0xC4) {
        if (rex) return false;
        vex    = true;
        rex_r  = (code[i + 1] & 0x80u) == 0;
        rex_x  = (code[i + 1] & 0x40u) == 0;
        rex_b  = (code[i + 1] & 0x20u) == 0;
        map    = code[i + 1] & 0x1Fu;
        vex_w  = (code[i + 2] & 0x80u) != 0;
        vvvv   = (~code[i + 2] >> 3u) & 0xFu;
        vex_l  = (code[i + 2] & 4u) != 0;
        vex_pp = code[i + 2] & 3u;
        opcode = code[i + 3];
        i += 4;
    } else if (b == 0x62 || b == 0x8D) {
        return false;
    } else if (b == 0x0F) {
        const auto next = code[i + 1];
        if (next == 0x38 || next == 0x3A) {
            map    = next == 0x38 ? 2u : 3u;
            opcode = code[i + 2];
            i += 3;
        } else {
            if (!HasModRmTwoByte(next)) return false;
            map    = 1;
            opcode = next;
            i += 2;
        }
    } else {
        if (!HasModRmOneByte(b)) return false;
        opcode = b;
        i += 1;
    }
    if (vex && map == 1 && opcode == 0x77) return false;
    const auto  byte      = code[i++];
    const auto  mod       = byte >> 6u;
    const auto  rm        = byte & 7u;
    const auto  reg_field = (byte >> 3u) & 7u;
    if (mod == 3) return false;
    RegisterUse  use       = RegisterUse::None;
    bool         byte_reg  = false;
    bool         vvvv_read = false;
    bool         known     = false;
    std::uint8_t width     = static_cast<std::uint8_t>(Span);
    if (vex) {
        known = ClassifyVex(map, opcode, reg_field, use, vvvv_read);
        width = WidthVex(map, opcode, reg_field, vex_w, vex_l, vex_pp);
    } else if (map == 0) {
        known = ClassifyOneByte(opcode, reg_field, prefixes, use, byte_reg);
        width = WidthOneByte(opcode, reg_field, prefixes, rex_w);
    } else if (map == 1) {
        known = ClassifyTwoByte(opcode, reg_field, prefixes, use);
        width = WidthTwoByte(opcode, reg_field, prefixes, rex_w);
    } else if (map == 2) {
        known = ClassifyThreeByte38(opcode, prefixes, use);
        width = WidthThreeByte38(opcode, prefixes, rex_w);
    } else {
        known = opcode != 0x60 && opcode != 0x61 && opcode < 0xF0;
        width = 16;
    }
    if (!known) return false;
    out = {};
    out.width = width;
    if (use == RegisterUse::Read) {
        out.reg = byte_reg && !rex && reg_field >= 4 ? static_cast<int>(reg_field - 4) : static_cast<int>(reg_field | (rex_r ? 8u : 0u));
    }
    if (vvvv_read) out.vvvv = static_cast<int>(vvvv);
    return DecodeMemory(code, i, mod, rm, rex_x, rex_b, out);
}

inline std::uint32_t DecodeStore(const std::uint8_t* code, Operand& out) {
    std::size_t i = 0;
    Prefixes    prefixes;
    for (; i < 14; i++) {
        const auto b = code[i];
        if (b == 0x66) {
            prefixes.operand16 = true;
            continue;
        }
        if (b == 0xF2) {
            prefixes.repne = true;
            continue;
        }
        if (b == 0xF3) {
            prefixes.rep = true;
            continue;
        }
        if (b == 0x2E || b == 0x36 || b == 0x3E || b == 0x26) continue;
        if (b == 0xF0 || b == 0x64 || b == 0x65 || b == 0x67) return 0;
        break;
    }
    if (i >= 14) return 0;
    bool rex   = false;
    bool rex_w = false;
    bool rex_r = false;
    bool rex_x = false;
    bool rex_b = false;
    if ((code[i] & 0xF0u) == 0x40u) {
        rex   = true;
        rex_w = (code[i] & 8u) != 0;
        rex_r = (code[i] & 4u) != 0;
        rex_x = (code[i] & 2u) != 0;
        rex_b = (code[i] & 1u) != 0;
        i++;
    }
    const bool    none        = !prefixes.operand16 && !prefixes.rep && !prefixes.repne;
    const bool    p66         = prefixes.operand16 && !prefixes.rep && !prefixes.repne;
    const bool    pf3         = prefixes.rep && !prefixes.repne && !prefixes.operand16;
    const bool    pf2         = prefixes.repne && !prefixes.rep && !prefixes.operand16;
    const auto    first       = code[i];
    std::uint32_t size        = 0;
    bool          gpr_source  = false;
    bool          byte_source = false;
    bool          immediate   = false;
    if (first == 0xC5 || first == 0xC4) {
        if (rex || !none) return 0;
        std::uint32_t map  = 1;
        std::uint32_t pp   = 0;
        std::uint32_t vvvv = 0;
        bool          wide = false;
        bool          w    = false;
        if (first == 0xC5) {
            const auto payload = code[i + 1];
            rex_r              = (payload & 0x80u) == 0;
            vvvv               = (~payload >> 3u) & 0xFu;
            wide               = (payload & 4u) != 0;
            pp                 = payload & 3u;
            i += 2;
        } else {
            const auto selector = code[i + 1];
            const auto payload  = code[i + 2];
            rex_r               = (selector & 0x80u) == 0;
            rex_x               = (selector & 0x40u) == 0;
            rex_b               = (selector & 0x20u) == 0;
            map                 = selector & 0x1Fu;
            w                   = (payload & 0x80u) != 0;
            vvvv                = (~payload >> 3u) & 0xFu;
            wide                = (payload & 4u) != 0;
            pp                  = payload & 3u;
            i += 3;
        }
        if (map != 1 || vvvv != 0) return 0;
        const std::uint32_t vector = wide ? 32 : 16;
        switch (code[i++]) {
            case 0x11: size = pp == 2 ? 4 : pp == 3 ? 8 : vector; break;
            case 0x13:
            case 0x17: size = pp <= 1 && !wide ? 8 : 0; break;
            case 0x29:
            case 0x2B: size = pp <= 1 ? vector : 0; break;
            case 0x7F: size = pp == 1 || pp == 2 ? vector : 0; break;
            case 0x7E: size = pp == 1 && !wide ? (w ? 8 : 4) : 0; break;
            case 0xD6: size = pp == 1 && !wide ? 8 : 0; break;
            case 0xE7: size = pp == 1 ? vector : 0; break;
            default: return 0;
        }
    } else if (first == 0x0F) {
        const auto opcode = code[i + 1];
        i += 2;
        switch (opcode) {
            case 0x11: size = pf3 ? 4 : pf2 ? 8 : none || p66 ? 16 : 0; break;
            case 0x13:
            case 0x17: size = none || p66 ? 8 : 0; break;
            case 0x29:
            case 0x2B: size = none || p66 ? 16 : 0; break;
            case 0x7F: size = p66 || pf3 ? 16 : none ? 8 : 0; break;
            case 0x7E: size = none || p66 ? (rex_w ? 8 : 4) : 0; break;
            case 0xD6: size = p66 ? 8 : 0; break;
            case 0xE7: size = p66 ? 16 : none ? 8 : 0; break;
            case 0xC3:
                size       = none ? (rex_w ? 8 : 4) : 0;
                gpr_source = true;
                break;
            default: return 0;
        }
    } else {
        if (prefixes.rep || prefixes.repne) return 0;
        i++;
        switch (first) {
            case 0x88:
                size        = 1;
                gpr_source  = true;
                byte_source = true;
                break;
            case 0x89:
                size       = rex_w ? 8 : prefixes.operand16 ? 2 : 4;
                gpr_source = true;
                break;
            case 0xC6:
                size      = 1;
                immediate = true;
                break;
            case 0xC7:
                size      = rex_w ? 8 : prefixes.operand16 ? 2 : 4;
                immediate = true;
                break;
            default: return 0;
        }
    }
    if (size == 0) return 0;
    const auto byte      = code[i++];
    const auto mod       = byte >> 6u;
    const auto rm        = byte & 7u;
    const auto reg_field = (byte >> 3u) & 7u;
    if (mod == 3 || (immediate && reg_field != 0)) return 0;
    out = {};
    if (gpr_source) {
        out.reg = byte_source && !rex && reg_field >= 4 ? static_cast<int>(reg_field - 4) : static_cast<int>(reg_field | (rex_r ? 8u : 0u));
    }
    return DecodeMemory(code, i, mod, rm, rex_x, rex_b, out) ? size : 0;
}

inline int ShiftedRegister(const Operand& operand) {
    int shifted = -1;
    if (operand.base >= 0 && operand.base != 4 && operand.base != operand.index) {
        shifted = operand.base;
    } else if (operand.base < 0 && operand.index >= 0 && operand.index != 4 && operand.scale == 0) {
        shifted = operand.index;
    }
    if (shifted < 0 || shifted == operand.reg || shifted == operand.vvvv) return -1;
    return shifted;
}

inline int ReplayRegister(const std::uint8_t* code) {
    Operand operand;
    return Decode(code, operand) ? ShiftedRegister(operand) : -1;
}

inline std::int64_t CurrentThread() {
#ifdef _WIN32
    return static_cast<std::int64_t>(GetCurrentThreadId());
#else
    return static_cast<std::int64_t>(::syscall(SYS_gettid));
#endif
}

inline Slot* Find(std::int64_t thread) {
    for (std::size_t probe = 0; probe < Slots; probe++) {
        auto& slot = g_slots[(static_cast<std::size_t>(thread) + probe) % Slots];
        if (slot.thread.load(std::memory_order_acquire) == thread) return &slot;
    }
    return nullptr;
}

inline Slot* Claim(std::int64_t thread) {
    for (std::size_t probe = 0; probe < Slots; probe++) {
        auto&        slot = g_slots[(static_cast<std::size_t>(thread) + probe) % Slots];
        std::int64_t free = 0;
        if (slot.thread.compare_exchange_strong(free, thread, std::memory_order_acq_rel)) return &slot;
    }
    return nullptr;
}

#ifndef _WIN32
inline void BlockAsynchronousSignals(sigset_t& mask) {
    std::memset(&mask, 0xFF, sizeof(mask));
    for (const int number : {SIGTRAP, SIGSEGV, SIGBUS, SIGILL, SIGFPE}) {
        sigdelset(&mask, number);
    }
}
#endif

inline bool Finish(Context& context, bool retired = true, StoreRange* stored = nullptr) {
    auto* slot = Find(CurrentThread());
    if (slot == nullptr) return false;
    auto* reg = Register(context, slot->reg);
    if ((!retired || slot->restores) && *reg == slot->expected) *reg -= slot->delta;
    SetFlags(context, slot->trap ? (Flags(context) | TrapFlag) : (Flags(context) & ~TrapFlag));
#ifndef _WIN32
    context.uc_sigmask = slot->mask;
#endif
    if (stored != nullptr) *stored = retired ? slot->store : StoreRange {};
    slot->thread.store(0, std::memory_order_release);
    return true;
}

inline std::uint8_t PlainLoadSize(const std::uint8_t* code) {
    const bool rex = (code[0] & 0xf0u) == 0x40u;
    if (code[rex ? 1 : 0] != 0x8b) return 0;
    return rex && (code[0] & 8u) != 0 ? 8 : 4;
}

inline std::uint8_t AddressOnlyLength(const std::uint8_t* code) {
    return code[0] == 0x0F && code[1] == 0x01 && code[2] == 0xFA ? 3 : 0;
}

template <typename Protected>
bool StepAddressOnly(Context& context, std::uint64_t address, Protected&& protected_by_us) {
    const auto rip    = InstructionPointer(context);
    const auto length = AddressOnlyLength(reinterpret_cast<const std::uint8_t*>(rip));
    if (length == 0 || !protected_by_us(address)) return false;
    SetInstructionPointer(context, rip + length);
    return true;
}

struct BulkStoreRange {
    std::uint64_t begin = 0;
    std::uint64_t size  = 0;
};

template <typename ReadByte>
std::size_t ReadBulkStoreInstruction(std::uint8_t (&code)[3], ReadByte read) {
    if (!read(0, code[0]) || (code[0] != 0xf3 && code[0] != 0x66) || !read(1, code[1])) return 0;

    const bool third_byte = (code[0] == 0xf3 && (code[1] == 0x66 || code[1] == 0x48)) ||
                            (code[0] == 0x66 && code[1] == 0xf3);
    if (!third_byte) return 2;
    return read(2, code[2]) ? 3 : 0;
}

inline BulkStoreRange DecodeBulkStore(std::span<const std::uint8_t> code, std::uint64_t destination, std::uint64_t count,
                                      std::uint64_t flags, std::uint64_t fault) noexcept {
    if (code.size() < 2) return {};
    std::uint64_t width = 0;
    if (code[0] == 0xf3 && code[1] == 0xaa) {
        width = 1;
    } else if (code[0] == 0xf3 && code[1] == 0xab) {
        width = 4;
    } else if (code.size() >= 3 && code[2] == 0xab) {
        if ((code[0] == 0x66 && code[1] == 0xf3) || (code[0] == 0xf3 && code[1] == 0x66)) width = 2;
        if (code[0] == 0xf3 && code[1] == 0x48) width = 8;
    }
    if (width == 0 || count == 0 || count > UINT64_MAX / width || fault < destination || fault - destination >= width) {
        return {};
    }

    constexpr std::uint64_t DirectionFlag = 0x400;
    const auto size  = count * width;
    const auto prior = (flags & DirectionFlag) != 0 ? size - width : 0;
    if (prior > destination) return {};
    const auto begin = destination - prior;
    if (size > UINT64_MAX - begin) return {};
    return {begin, size};
}

inline std::uint64_t EffectiveAddress(Context& context, const Operand& operand) {
    const auto value = [&](int reg) { return *Register(context, reg); };
    return (operand.base >= 0 ? value(operand.base) : 0) + (operand.index >= 0 ? value(operand.index) << operand.scale : 0) +
           static_cast<std::uint64_t>(operand.disp);
}

inline int Resume(Context& context, std::uint64_t rip, std::uint64_t rsp) {
    auto* active = Find(CurrentThread());
    if (active == nullptr) return -1;
    if (active->rip != rip || active->rsp != rsp) return 0;
    (void)Finish(context, false);
    g_broken.store(true, std::memory_order_relaxed);
    return 1;
}

inline bool Arm(Context& context, int shifted, std::uint64_t delta, std::uint64_t rip, std::uint64_t rsp, bool restores, StoreRange store) {
    auto* slot = Claim(CurrentThread());
    if (slot == nullptr) return false;
    auto* reg = Register(context, shifted);
    *reg += delta;
    slot->restores = restores;
    slot->store    = store;
    slot->reg      = shifted;
    slot->delta    = delta;
    slot->expected = *reg;
    slot->rip      = rip;
    slot->rsp      = rsp;
    slot->trap     = (Flags(context) & TrapFlag) != 0;
#ifndef _WIN32
    slot->mask = context.uc_sigmask;
    BlockAsynchronousSignals(context.uc_sigmask);
#endif
    SetFlags(context, Flags(context) | TrapFlag);
    return true;
}

enum class EmulatedLoadKind : std::uint8_t {
    None,
    GprZero,
    GprSign32,
    GprSign64,
    GprLow8,
    GprHigh8,
    GprLow16,
    GprSign16,
    SseLow,
    Sse128,
    VexLow,
    Vex128,
    Vex256,
};

struct EmulatedLoad {
    EmulatedLoadKind kind         = EmulatedLoadKind::None;
    int              dst          = -1;
    std::uint8_t     size         = 0;
    std::uint8_t     align        = 1;
    std::uint8_t     length       = 0;
    bool             rip_relative = false;
};

inline bool DecodeEmulatableLoad(const std::uint8_t* code, Operand& out, EmulatedLoad& load) {
    load          = {};
    std::size_t i = 0;
    Prefixes    prefixes;
    for (; i < 14; i++) {
        const auto b = code[i];
        if (b == 0x66) {
            prefixes.operand16 = true;
            continue;
        }
        if (b == 0xF2) {
            prefixes.repne = true;
            continue;
        }
        if (b == 0xF3) {
            prefixes.rep = true;
            continue;
        }
        if (b == 0x2E || b == 0x36 || b == 0x3E || b == 0x26) continue;
        if (b == 0xF0 || b == 0x64 || b == 0x65 || b == 0x67) return false;
        break;
    }
    if (i >= 14) return false;
    bool rex   = false;
    bool rex_w = false;
    bool rex_r = false;
    bool rex_x = false;
    bool rex_b = false;
    if ((code[i] & 0xF0u) == 0x40u) {
        rex   = true;
        rex_w = (code[i] & 8u) != 0;
        rex_r = (code[i] & 4u) != 0;
        rex_x = (code[i] & 2u) != 0;
        rex_b = (code[i] & 1u) != 0;
        i++;
    }
    if (i >= 14) return false;
    const bool none  = !prefixes.operand16 && !prefixes.rep && !prefixes.repne;
    const bool p66   = prefixes.operand16 && !prefixes.rep && !prefixes.repne;
    const bool pf3   = prefixes.rep && !prefixes.repne && !prefixes.operand16;
    const bool pf2   = prefixes.repne && !prefixes.rep && !prefixes.operand16;
    const auto first = code[i];
    bool       is_gpr_high8_candidate = false;
    if (first == 0xC5 || first == 0xC4) {
        if (rex || !none) return false;
        std::uint32_t map  = 1;
        std::uint32_t pp   = 0;
        std::uint32_t vvvv = 0;
        bool          wide = false;
        bool          w    = false;
        if (first == 0xC5) {
            if (i + 3 >= 15) return false;
            const auto payload = code[i + 1];
            rex_r              = (payload & 0x80u) == 0;
            vvvv               = (~payload >> 3u) & 0xFu;
            wide               = (payload & 4u) != 0;
            pp                 = payload & 3u;
            i += 2;
        } else {
            if (i + 4 >= 15) return false;
            const auto selector = code[i + 1];
            const auto payload  = code[i + 2];
            rex_r               = (selector & 0x80u) == 0;
            rex_x               = (selector & 0x40u) == 0;
            rex_b               = (selector & 0x20u) == 0;
            map                 = selector & 0x1Fu;
            w                   = (payload & 0x80u) != 0;
            vvvv                = (~payload >> 3u) & 0xFu;
            wide                = (payload & 4u) != 0;
            pp                  = payload & 3u;
            i += 3;
        }
        if (map != 1 || vvvv != 0) return false;
        const auto op = code[i++];
        if (op == 0x10) {
            if (pp == 2 && !wide) {
                load.kind = EmulatedLoadKind::VexLow;
                load.size = 4;
            } else if (pp == 3 && !wide) {
                load.kind = EmulatedLoadKind::VexLow;
                load.size = 8;
            } else if (pp <= 1) {
                load.kind = wide ? EmulatedLoadKind::Vex256 : EmulatedLoadKind::Vex128;
                load.size = wide ? 32 : 16;
            } else {
                return false;
            }
        } else if (op == 0x28 && pp <= 1) {
            load.kind  = wide ? EmulatedLoadKind::Vex256 : EmulatedLoadKind::Vex128;
            load.size  = wide ? 32 : 16;
            load.align = load.size;
        } else if (op == 0x6F && (pp == 1 || pp == 2)) {
            load.kind  = wide ? EmulatedLoadKind::Vex256 : EmulatedLoadKind::Vex128;
            load.size  = wide ? 32 : 16;
            load.align = pp == 1 ? load.size : 1;
        } else if (op == 0x6E && pp == 1 && !wide) {
            load.kind = EmulatedLoadKind::VexLow;
            load.size = w ? 8 : 4;
        } else if (op == 0x7E && pp == 2 && !wide) {
            load.kind = EmulatedLoadKind::VexLow;
            load.size = 8;
        } else {
            return false;
        }
    } else if (first == 0x0F) {
        if (i + 2 >= 15) return false;
        const auto op = code[i + 1];
        i += 2;
        if (op == 0xB6 || op == 0xB7) {
            if (prefixes.rep || prefixes.repne) return false;
            load.size = op == 0xB6 ? 1 : 2;
            load.kind = (prefixes.operand16 && !rex_w) ? EmulatedLoadKind::GprLow16 : EmulatedLoadKind::GprZero;
        } else if (op == 0xBE || op == 0xBF) {
            if (prefixes.rep || prefixes.repne) return false;
            load.size = op == 0xBE ? 1 : 2;
            load.kind = rex_w ? EmulatedLoadKind::GprSign64
                              : (prefixes.operand16 ? EmulatedLoadKind::GprSign16 : EmulatedLoadKind::GprSign32);
        } else if (op == 0x10) {
            if (pf3) {
                load.kind = EmulatedLoadKind::SseLow;
                load.size = 4;
            } else if (pf2) {
                load.kind = EmulatedLoadKind::SseLow;
                load.size = 8;
            } else if (none || p66) {
                load.kind = EmulatedLoadKind::Sse128;
                load.size = 16;
            } else {
                return false;
            }
        } else if (op == 0x28 && (none || p66)) {
            load.kind  = EmulatedLoadKind::Sse128;
            load.size  = 16;
            load.align = 16;
        } else if (op == 0x6F && (p66 || pf3)) {
            load.kind  = EmulatedLoadKind::Sse128;
            load.size  = 16;
            load.align = p66 ? 16 : 1;
        } else if (op == 0x6E && p66) {
            load.kind = EmulatedLoadKind::SseLow;
            load.size = rex_w ? 8 : 4;
        } else if (op == 0x7E && pf3) {
            load.kind = EmulatedLoadKind::SseLow;
            load.size = 8;
        } else {
            return false;
        }
    } else {
        if (prefixes.rep || prefixes.repne) return false;
        i += 1;
        if (first == 0x8B) {
            load.size = rex_w ? 8 : (prefixes.operand16 ? 2 : 4);
            load.kind = (!rex_w && prefixes.operand16) ? EmulatedLoadKind::GprLow16 : EmulatedLoadKind::GprZero;
        } else if (first == 0x8A) {
            load.size              = 1;
            is_gpr_high8_candidate = !rex;
            load.kind              = EmulatedLoadKind::GprLow8;
        } else if (first == 0x63) {
            if (rex_w) {
                load.size = 4;
                load.kind = EmulatedLoadKind::GprSign64;
            } else if (prefixes.operand16) {
                load.size = 2;
                load.kind = EmulatedLoadKind::GprLow16;
            } else {
                load.size = 4;
                load.kind = EmulatedLoadKind::GprZero;
            }
        } else {
            return false;
        }
    }
    if (i >= 15) return false;
    const auto byte      = code[i++];
    const auto mod       = byte >> 6u;
    const auto rm        = byte & 7u;
    const auto reg_field = (byte >> 3u) & 7u;
    if (mod == 3) return false;
    out       = {};
    out.width = load.size;
    if (is_gpr_high8_candidate && reg_field >= 4) {
        load.kind = EmulatedLoadKind::GprHigh8;
        load.dst  = static_cast<int>(reg_field - 4);
    } else {
        load.dst = static_cast<int>(reg_field | (rex_r ? 8u : 0u));
    }
    std::size_t end_offset = 0;
    if (!DecodeMemoryWithLength(code, i, mod, rm, rex_x, rex_b, out, true, &load.rip_relative, &end_offset)) {
        return false;
    }
    load.length = static_cast<std::uint8_t>(end_offset);
    return load.length > 0 && load.length <= 15;
}

inline bool ApplyEmulatedLoad(Context& context, const EmulatedLoad& load, std::uint64_t ea, const void* target) {
    if (load.kind == EmulatedLoadKind::None || target == nullptr || load.dst < 0 || load.dst >= 16) return false;
    if (load.align > 1 && (ea & (static_cast<std::uint64_t>(load.align) - 1u)) != 0) return false;
    switch (load.kind) {
        case EmulatedLoadKind::GprZero: {
            std::uint64_t v = 0;
            std::memcpy(&v, target, load.size);
            *Register(context, load.dst) = v;
            break;
        }
        case EmulatedLoadKind::GprSign32: {
            std::int32_t s = 0;
            if (load.size == 1) {
                std::int8_t b = 0;
                std::memcpy(&b, target, 1);
                s = b;
            } else {
                std::int16_t w = 0;
                std::memcpy(&w, target, 2);
                s = w;
            }
            *Register(context, load.dst) = static_cast<std::uint64_t>(static_cast<std::uint32_t>(s));
            break;
        }
        case EmulatedLoadKind::GprSign64: {
            std::int64_t s = 0;
            if (load.size == 1) {
                std::int8_t b = 0;
                std::memcpy(&b, target, 1);
                s = b;
            } else if (load.size == 2) {
                std::int16_t w = 0;
                std::memcpy(&w, target, 2);
                s = w;
            } else {
                std::int32_t d = 0;
                std::memcpy(&d, target, 4);
                s = d;
            }
            *Register(context, load.dst) = static_cast<std::uint64_t>(s);
            break;
        }
        case EmulatedLoadKind::GprLow8: {
            std::uint8_t v = 0;
            std::memcpy(&v, target, 1);
            auto* reg = Register(context, load.dst);
            *reg      = (*reg & ~0xFFull) | static_cast<std::uint64_t>(v);
            break;
        }
        case EmulatedLoadKind::GprHigh8: {
            std::uint8_t v = 0;
            std::memcpy(&v, target, 1);
            auto* reg = Register(context, load.dst);
            *reg      = (*reg & ~0xFF00ull) | (static_cast<std::uint64_t>(v) << 8u);
            break;
        }
        case EmulatedLoadKind::GprLow16: {
            std::uint16_t v = 0;
            if (load.size == 1) {
                std::uint8_t b = 0;
                std::memcpy(&b, target, 1);
                v = b;
            } else {
                std::memcpy(&v, target, 2);
            }
            auto* reg = Register(context, load.dst);
            *reg      = (*reg & ~0xFFFFull) | static_cast<std::uint64_t>(v);
            break;
        }
        case EmulatedLoadKind::GprSign16: {
            std::int8_t b = 0;
            std::memcpy(&b, target, 1);
            const auto v = static_cast<std::uint16_t>(static_cast<std::int16_t>(b));
            auto* reg    = Register(context, load.dst);
            *reg         = (*reg & ~0xFFFFull) | static_cast<std::uint64_t>(v);
            break;
        }
        case EmulatedLoadKind::SseLow:
        case EmulatedLoadKind::Sse128: {
#ifdef _WIN32
            if ((context.ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) return false;
            auto* xmm = &context.Xmm0 + load.dst;
            if (load.kind == EmulatedLoadKind::SseLow) {
                std::memset(xmm, 0, 16);
                std::memcpy(xmm, target, load.size);
            } else {
                std::memcpy(xmm, target, 16);
            }
            break;
#else
            if (context.uc_mcontext.fpregs == nullptr) return false;
            auto* xmm = &context.uc_mcontext.fpregs->_xmm[load.dst];
            if (load.kind == EmulatedLoadKind::SseLow) {
                std::memset(xmm, 0, 16);
                std::memcpy(xmm, target, load.size);
            } else {
                std::memcpy(xmm, target, 16);
            }
            break;
#endif
        }
        case EmulatedLoadKind::VexLow:
        case EmulatedLoadKind::Vex128:
        case EmulatedLoadKind::Vex256: {
#ifdef _WIN32
            if ((context.ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) return false;
            if ((context.ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) return false;
            DWORD64 xmask = 0;
            if (!GetXStateFeaturesMask(&context, &xmask)) return false;
            if ((xmask & ~DWORD64 {7}) != 0) return false;
            const bool has_avx = (xmask & XSTATE_MASK_AVX) != 0;
            DWORD      avx_len = 0;
            auto*      ymm_hi  = has_avx ? static_cast<std::uint8_t*>(LocateXStateFeature(&context, XSTATE_AVX, &avx_len))
                                         : nullptr;
            if (has_avx && (ymm_hi == nullptr || avx_len < 256u)) return false;
            if (load.kind == EmulatedLoadKind::Vex256 && !has_avx) return false;
            auto* xmm = &context.Xmm0 + load.dst;
            if (load.kind == EmulatedLoadKind::VexLow) {
                std::memset(xmm, 0, 16);
                std::memcpy(xmm, target, load.size);
                if (has_avx) std::memset(ymm_hi + static_cast<std::size_t>(load.dst) * 16u, 0, 16);
            } else if (load.kind == EmulatedLoadKind::Vex128) {
                std::memcpy(xmm, target, 16);
                if (has_avx) std::memset(ymm_hi + static_cast<std::size_t>(load.dst) * 16u, 0, 16);
            } else {
                std::memcpy(xmm, target, 16);
                std::memcpy(ymm_hi + static_cast<std::size_t>(load.dst) * 16u,
                            static_cast<const std::uint8_t*>(target) + 16u, 16);
            }
            break;
#else
            return false;
#endif
        }
        default: return false;
    }
    SetInstructionPointer(context, InstructionPointer(context) + load.length);
    return true;
}

template <typename Replayable, typename Backing>
bool Start(Context& context, std::uint64_t address, Replayable&& replayable, Backing&& backing,
           bool plain_load = false, bool allow_emulate = false) {
    const auto rip = InstructionPointer(context);
    const auto rsp = StackPointer(context);
    if (const int resumed = Resume(context, rip, rsp); resumed >= 0) return resumed != 0;
    const auto* code       = reinterpret_cast<const std::uint8_t*>(rip);
    const auto  plain_span = plain_load ? PlainLoadSize(code) : 0;
    if (plain_load && plain_span == 0) return false;
    if (allow_emulate && (Flags(context) & TrapFlag) == 0) {
        Operand      emu_operand;
        EmulatedLoad emu_load;
        if (DecodeEmulatableLoad(code, emu_operand, emu_load)) {
            const auto span = plain_load ? static_cast<std::uint64_t>(plain_span) : static_cast<std::uint64_t>(emu_load.size);
            if (!plain_load || emu_load.size == plain_span) {
                const auto ea = emu_load.rip_relative
                    ? (rip + emu_load.length + static_cast<std::uint64_t>(emu_operand.disp))
                    : EffectiveAddress(context, emu_operand);
                if (ea <= address && address - ea < span) {
                    if (!replayable(ea, span)) return false;
                    const auto* target_ptr = backing(ea, span);
                    if (target_ptr == nullptr) return false;
                    if (ApplyEmulatedLoad(context, emu_load, ea, target_ptr)) return true;
                    Operand fallback_operand;
                    if (Decode(code, fallback_operand)) {
                        const int shifted = ShiftedRegister(fallback_operand);
                        if (shifted >= 0) {
                            bool restores = true;
                            if (plain_load) {
                                const bool rex  = (code[0] & 0xf0u) == 0x40u;
                                const auto dest = ((code[rex ? 2 : 1] >> 3u) & 7u) | (rex && (code[0] & 4u) ? 8u : 0u);
                                restores        = static_cast<unsigned>(shifted) != dest;
                            }
                            return Arm(context, shifted, reinterpret_cast<std::uint64_t>(target_ptr) - ea, rip, rsp, restores, {});
                        }
                    }
                    return false;
                }
            }
        }
    }
    Operand operand;
    if (!Decode(code, operand)) return false;
    const auto span = plain_load ? plain_span : operand.width;
    const auto ea   = EffectiveAddress(context, operand);
    if (ea > address || address - ea >= span) return false;
    const int shifted = ShiftedRegister(operand);
    if (shifted < 0 || !replayable(ea, span)) return false;
    const auto target = reinterpret_cast<std::uint64_t>(backing(ea, span));
    if (target == 0) return false;
    bool restores = true;
    if (plain_load) {
        const bool rex  = (code[0] & 0xf0u) == 0x40u;
        const auto dest = ((code[rex ? 2 : 1] >> 3u) & 7u) | (rex && (code[0] & 4u) ? 8u : 0u);
        restores        = static_cast<unsigned>(shifted) != dest;
    }
    return Arm(context, shifted, target - ea, rip, rsp, restores, {});
}

template <typename Replayable, typename Backing>
bool StartStore(Context& context, std::uint64_t address, Replayable&& replayable, Backing&& backing) {
    const auto rip = InstructionPointer(context);
    const auto rsp = StackPointer(context);
    if (const int resumed = Resume(context, rip, rsp); resumed >= 0) return resumed != 0;
    Operand    operand;
    const auto size = DecodeStore(reinterpret_cast<const std::uint8_t*>(rip), operand);
    if (size == 0) return false;
    const auto ea = EffectiveAddress(context, operand);
    if (ea > address || address - ea >= size) return false;
    const int shifted = ShiftedRegister(operand);
    if (shifted < 0 || !replayable(ea, std::uint64_t {size})) return false;
    const auto target = reinterpret_cast<std::uint64_t>(backing(ea, std::uint64_t {size}));
    if (target == 0) return false;
    return Arm(context, shifted, target - ea, rip, rsp, true, {ea, size});
}

}
