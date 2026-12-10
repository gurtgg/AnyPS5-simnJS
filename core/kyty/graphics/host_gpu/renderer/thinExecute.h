#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_THINEXECUTE_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_THINEXECUTE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Thin {

enum class Refusal : uint8_t {
	Unresolved,
	Specialized,
	PipelineWait,
	CpuBuffers,
	CpuSrt,
	MemorySync,
	GpuFlatLoads,
	VertexBuffers,
	IndexBuffer,
	CpuImages,
	ImageTables,
	ImageHeap,
	CpuSamplers,
	IndirectArgs,
	SharedMemory,
	Gds,
	RayTracing,
	WriteTargets,
	CpuConsumed,
	OrderedAppend,
	Checks,
	PushLayout,
	Instrumentation,
	Targets,
	MeshDraw,
	SpecializedBehind,
	Count,
};

inline constexpr size_t RefusalCount = static_cast<size_t>(Refusal::Count);
using RefusalMask                    = uint32_t;
static_assert(RefusalCount <= 32);

[[nodiscard]] constexpr RefusalMask Bit(Refusal refusal) {
	return RefusalMask {1} << static_cast<uint32_t>(refusal);
}

enum class Owner : uint8_t { A, B, C, D, E, Count };

[[nodiscard]] constexpr Owner RefusalOwner(Refusal refusal) {
	switch (refusal) {
		case Refusal::Specialized:
		case Refusal::SpecializedBehind:
		case Refusal::PipelineWait: return Owner::B;
		case Refusal::CpuBuffers:
		case Refusal::CpuSrt:
		case Refusal::MemorySync:
		case Refusal::GpuFlatLoads:
		case Refusal::VertexBuffers:
		case Refusal::IndexBuffer: return Owner::A;
		case Refusal::CpuImages:
		case Refusal::ImageTables:
		case Refusal::ImageHeap:
		case Refusal::CpuSamplers: return Owner::E;
		case Refusal::IndirectArgs: return Owner::D;
		default: return Owner::C;
	}
}

[[nodiscard]] constexpr uint32_t OwnerMask(RefusalMask refusals) {
	uint32_t owners = 0;
	for (uint32_t index = 0; index < RefusalCount; ++index) {
		if ((refusals >> index) & 1u) owners |= 1u << static_cast<uint32_t>(RefusalOwner(static_cast<Refusal>(index)));
	}
	return owners;
}

[[nodiscard]] std::string_view RefusalName(Refusal refusal);

enum class OperationKind : uint8_t { Direct, Indirect, Draw, IndirectDraw, Count };

struct DispatchKey {
	uint64_t                data_addr      = 0;
	uint64_t                map_generation = 0;
	std::array<uint32_t, 3> threads {};
	uint32_t                mode   = 0;
	uint32_t                words0 = 0;
	uint32_t                words1 = 0;
	uint32_t                words2 = 0;

	bool operator==(const DispatchKey& other) const = default;
};

[[nodiscard]] DispatchKey MakeDispatchKey(const HW::CsStageRegisters& regs, uint64_t map_generation, uint32_t mode,
                                          bool async_compute, OperationKind kind);

struct DispatchKeyHash {
	size_t operator()(const DispatchKey& key) const noexcept;
};

struct BoundDispatchKey {
	DispatchKey                                            dispatch;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> user_sgpr {};
	uint32_t                                               user_sgpr_count = 0;

	bool operator==(const BoundDispatchKey& other) const = default;
};

[[nodiscard]] BoundDispatchKey MakeBoundDispatchKey(const DispatchKey& dispatch, std::span<const uint32_t> user_sgpr);

struct BoundDispatchKeyHash {
	size_t operator()(const BoundDispatchKey& key) const noexcept;
};

struct ResolvedDispatchKey {
	uint64_t resource_key = 0;
	uint32_t mode         = 0;
	uint32_t flags        = 0;

	bool operator==(const ResolvedDispatchKey& other) const = default;
};

[[nodiscard]] ResolvedDispatchKey MakeResolvedDispatchKey(uint64_t resource_key, uint32_t mode, bool async_compute,
                                                          bool indirect);

struct ResolvedDispatchKeyHash {
	size_t operator()(const ResolvedDispatchKey& key) const noexcept;
};

struct BoundDrawKey {
	uint64_t                                          map_generation           = 0;
	uint64_t                                          context_key              = 0;
	uint64_t                                          user_config_key          = 0;
	uint64_t                                          es_data_addr             = 0;
	uint64_t                                          gs_data_addr             = 0;
	uint64_t                                          gs_user_data_addr        = 0;
	uint64_t                                          ps_data_addr             = 0;
	uint32_t                                          gs_rsrc1                 = 0;
	uint32_t                                          gs_rsrc2                 = 0;
	uint32_t                                          ps_rsrc1                 = 0;
	uint32_t                                          ps_rsrc2                 = 0;
	uint32_t                                          flags                    = 0;
	ShaderIndirectOffsets                             indirect_offsets {};
	uint32_t                                          gs_user_sgpr_count       = 0;
	uint32_t                                          ps_user_sgpr_count       = 0;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> gs_user_sgpr {};
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> ps_user_sgpr {};

	bool operator==(const BoundDrawKey& other) const = default;
};

[[nodiscard]] BoundDrawKey MakeBoundDrawKey(const HW::Shader& shaders, uint64_t map_generation, uint64_t context_key,
                                            uint64_t user_config_key, uint32_t prim_type, bool indexed,
                                            uint32_t index_element_size, bool primitive_restart_enable,
                                            uint32_t offset_source, bool indirect = false,
                                            const ShaderIndirectOffsets& indirect_offsets = {});

struct BoundDrawKeyHash {
	size_t operator()(const BoundDrawKey& key) const noexcept;
};

struct ResolvedDrawKey {
	uint64_t              resource_key       = 0;
	uint64_t              context_key        = 0;
	uint64_t              user_config_key    = 0;
	uint64_t              vertex_layout_hash = 0;
	uint32_t              flags              = 0;
	ShaderIndirectOffsets indirect_offsets {};

	bool operator==(const ResolvedDrawKey& other) const = default;
};

[[nodiscard]] ResolvedDrawKey MakeResolvedDrawKey(uint64_t resource_key, uint64_t context_key,
                                                  uint64_t user_config_key, uint64_t vertex_layout_hash,
                                                  uint32_t prim_type, bool indexed, uint32_t index_element_size,
                                                  bool primitive_restart_enable, uint32_t offset_source,
                                                  bool has_ps, bool indirect = false,
                                                  const ShaderIndirectOffsets& indirect_offsets = {});

struct ResolvedDrawKeyHash {
	size_t operator()(const ResolvedDrawKey& key) const noexcept;
};

struct ProgramFacts {
	uint64_t descriptor_mask      = 0;
	bool     buffers              = false;
	bool     images               = false;
	bool     image_tables         = false;
	bool     image_heap           = false;
	bool     samplers             = false;
	bool     flattened_srt        = false;
	bool     specialization_reads = false;
	bool     descriptor_specialization = false;
	bool     gpu_flat_loads       = false;
	bool     uniform_fill         = false;
	bool     memory_access        = false;
	bool     memory_ready         = false;
	bool     indexed_buffer_reads = false;
	bool     gds                  = false;
	bool     ray_tracing          = false;
	bool     lds_storage          = false;
	bool     write_targets        = false;
	bool     ordered_append       = false;
	bool     pipeline_ready       = false;
	bool     push_layout          = false;
	bool     indirect_args_on_cpu = false;
	bool     consumed_on_cpu      = false;
	bool     checked              = false;
};

[[nodiscard]] bool SpecializedOnDescriptors(const ShaderRecompiler::IR::ResourceSpecialization& specialization);

[[nodiscard]] ProgramFacts DescribeProgram(const ShaderRecompiler::IR::CompiledShaderInfo&     program,
                                           const ShaderRecompiler::IR::ResourceSnapshot&      snapshot,
                                           const ShaderRecompiler::IR::ResourceSpecialization& specialization);

void NotePipeline(ProgramFacts& facts, bool pipeline, bool uses_image_heap);

[[nodiscard]] RefusalMask Classify(const ProgramFacts& facts);

[[nodiscard]] bool CanServeBoundDispatch(const ProgramFacts& facts);

[[nodiscard]] bool CanServeBoundDraw(const ProgramFacts& facts);

struct PushPlan {
	uint32_t                                                    start           = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t                                                    dwords          = 0;
	uint32_t                                                    dispatch_thread = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t                                                    count           = 0;
	uint64_t                                                    extent_address  = 0;
	std::array<uint8_t, ShaderRecompiler::IR::PushData::DwordCount> sgprs {};
};

[[nodiscard]] bool MakePushPlan(const ShaderRecompiler::IR::CompiledShaderInfo& program, uint32_t user_sgpr_count,
                                PushPlan& plan);

void PackPushData(const PushPlan& plan, std::span<const uint32_t> user_sgpr, const uint32_t (&dispatch_threads)[3],
                  ShaderRecompiler::IR::PushData& out);

[[nodiscard]] bool SamePushData(const PushPlan& plan, std::span<const uint32_t> shader_data,
                                const ShaderRecompiler::IR::PushData& packed);

struct BoundDrawStagePush {
	uint32_t              start                   = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t              dispatch_thread         = ShaderRecompiler::IR::PushData::NoStart;
	bool                  uses_shader_data_buffer = false;
	uint32_t              clip_plane_dwords       = 0;
	uint32_t              clip_plane_dword        = 0;
	uint32_t              draw_word_count         = 0;
	uint32_t              draw_word_dword         = 0;
	std::vector<uint32_t> shader_data;
};

[[nodiscard]] bool MakeBoundDrawStagePush(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                          std::span<const uint32_t> shader_data, BoundDrawStagePush& out);

struct DispatchPlan {
	vk::Pipeline            pipeline    = nullptr;
	uint32_t*               last_use    = nullptr;
	vk::PipelineLayout      layout      = nullptr;
	vk::ShaderStageFlags    push_stages = {};
	PushPlan                push;
	bool                    thread_dimensions = false;
	bool                    writes            = false;
	union {
		uint64_t            shader_hash = 0;
		const ShaderModule* module;
	};
};

struct DispatchEntry {
	RefusalMask  refusals       = 0;
	bool         bound_eligible = false;
	uint64_t     learned        = 0;
	DispatchPlan plan;
};

class DispatchTable {
public:
	static constexpr size_t   MaxEntries     = 1u << 16u;
	static constexpr uint64_t RelearnFrames  = 64;

	[[nodiscard]] const DispatchEntry* Find(const DispatchKey& key, uint64_t frame) const;
	void                               Learn(const DispatchKey& key, const DispatchEntry& entry);
	void                               Clear() { m_entries.clear(); }
	template <typename Predicate>
	void                               EraseIf(Predicate&& predicate) {
		std::erase_if(m_entries, predicate);
	}
	[[nodiscard]] size_t               Size() const { return m_entries.size(); }

private:
	std::unordered_map<DispatchKey, DispatchEntry, DispatchKeyHash> m_entries;
};

struct Counters {
	struct Kind {
		uint64_t                           operations = 0;
		uint64_t                           served     = 0;
		std::array<uint64_t, RefusalCount> refused {};
		std::array<uint64_t, RefusalCount> first {};
		uint64_t                           without_c  = 0;
		uint64_t                           without_cd = 0;
		uint64_t                           thin_ns    = 0;
		uint64_t                           thin_timed = 0;
		uint64_t                           full_ns    = 0;
		uint64_t                           full_timed = 0;
	};
	std::array<Kind, static_cast<size_t>(OperationKind::Count)> kinds {};

	void NoteServed(OperationKind kind);
	void NoteRefused(OperationKind kind, RefusalMask refusals);
	void NoteTime(OperationKind kind, bool thin, uint64_t ns);
	[[nodiscard]] std::string Summary(double seconds, uint64_t frames) const;
};

inline constexpr uint32_t TimingPeriod = 64;

}

#endif
