#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/runtimeSwitches.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <optional>
#include <array>
#include <atomic>
#include <utility>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

constexpr uint64_t AddressMask            = 0x0000ffffffffffffull;

struct DescriptorValueHash {
	size_t operator()(const DescriptorValue& value) const noexcept {
		uint64_t hash = 0xcbf29ce484222325ull ^ value.dword_count;
		for (const auto dword: value.dwords) {
			hash = (hash ^ dword) * 0x100000001b3ull;
			hash ^= hash >> 29u;
		}
		return static_cast<size_t>(hash);
	}
};

struct RecordBlocks {
	size_t                mapping_offset = 0;
	size_t                entries        = 0;
	std::vector<uint32_t> blocks;
};
thread_local std::vector<RecordBlocks> t_record_blocks;
thread_local std::span<const ResourceSpecialization::Image> t_slot_views;
thread_local bool t_fallback_forms = false;
thread_local std::span<const uint32_t> t_fallback_slots;
thread_local std::vector<uint8_t> t_fixed_images;

struct FixedHeap {
	std::vector<uint32_t>                      kinds;
	std::vector<ResourceSpecialization::Image> views;
	uint32_t                                   offset  = UINT32_MAX;
	bool*                                      written = nullptr;
	const ImageResource*                       root    = nullptr;
};

uint32_t FixedHeapKind(const ResourceSpecialization::Image& view) {
	return 1u + static_cast<uint32_t>(view.numeric_class) * 2u + (view.cube ? 1u : 0u);
}

FixedHeap GenericHeapViews(std::span<const ResourceSpecialization::Image> views, uint32_t resource) {
	FixedHeap fixed;
	if (resource >= views.size() || !views[resource].heap || views[resource].indirect_root != resource) return fixed;
	fixed.views.push_back(views[resource]);
	for (size_t i = 0; i < views.size(); ++i) {
		if (i == resource || views[i].indirect_root != resource) continue;
		fixed.views.push_back(views[i]);
		fixed.kinds.push_back(FixedHeapKind(views[i]));
	}
	return fixed;
}

void MarkFixedImage(size_t index) {
	if (t_fixed_images.size() <= index) t_fixed_images.resize(index + 1u, 0u);
	t_fixed_images[index] = 1u;
}

void WriteHeapWords(std::vector<uint32_t>& flattened, size_t offset, const ImageHeapView& view) {
	if (flattened.size() < offset + 3u) flattened.resize(offset + 3u, 0u);
	flattened[offset]      = view.slot_count;
	flattened[offset + 1u] = static_cast<uint32_t>(view.slots);
	flattened[offset + 2u] = static_cast<uint32_t>(view.slots >> 32u);
}

void AppendFixedHeap(std::vector<uint32_t>& flattened, std::vector<DescriptorValue>& descriptors,
                     std::vector<ResourceSpecialization::Image>& specializations, uint32_t resource,
                     const FixedHeap& fixed, const ImageHeapView& view) {
	if (fixed.offset != UINT32_MAX) {
		flattened[fixed.offset]      = view.slot_count;
		flattened[fixed.offset + 1u] = static_cast<uint32_t>(view.slots);
		flattened[fixed.offset + 2u] = static_cast<uint32_t>(view.slots >> 32u);
		if (fixed.written != nullptr) *fixed.written = true;
		return;
	}
	auto root                    = fixed.views.front();
	root.indirect_mapping_offset = static_cast<uint32_t>(flattened.size());
	specializations[resource]    = root;
	MarkFixedImage(resource);
	WriteHeapWords(flattened, root.indirect_mapping_offset, view);
	for (size_t child = 1; child < fixed.views.size(); ++child) {
		auto spec                    = fixed.views[child];
		spec.indirect_mapping_offset = root.indirect_mapping_offset;
		descriptors.push_back({.dword_count = 8u});
		MarkFixedImage(specializations.size());
		specializations.push_back(spec);
	}
}

struct FallbackForms {
	explicit FallbackForms(std::span<const uint32_t> slots) {
		t_fallback_forms = true;
		t_fallback_slots = slots;
	}
	~FallbackForms() {
		t_fallback_forms = false;
		t_fallback_slots = {};
	}
	FallbackForms(const FallbackForms&)            = delete;
	FallbackForms& operator=(const FallbackForms&) = delete;
};

struct SlotViews {
	explicit SlotViews(std::span<const ResourceSpecialization::Image> views) { t_slot_views = views; }
	~SlotViews() { t_slot_views = {}; }
	SlotViews(const SlotViews&)            = delete;
	SlotViews& operator=(const SlotViews&) = delete;
};

bool DenseRoot(const ResourceSpecialization::Image& image, uint32_t root) {
	return image.indirect_root == root && !image.heap && image.table_capacity == 0u && image.indirect_search_iterations == 0u &&
	       image.indirect_mapping_offset != RuntimeImageBank;
}

uint32_t ForcedSlots(uint32_t root) {
	const auto views = t_slot_views;
	if (root >= views.size() || !DenseRoot(views[root], root)) {
		return t_fallback_forms && root < t_fallback_slots.size() ? t_fallback_slots[root] : 0u;
	}
	uint32_t slots = 0;
	for (uint32_t index = 0; index < views.size(); ++index) slots += index != root && views[index].indirect_root == root;
	return slots;
}

void FlushRecordBlocks(std::vector<uint32_t>& flattened_srt) {
	for (auto& record: t_record_blocks) {
		const auto base = static_cast<uint32_t>(flattened_srt.size());
		for (size_t entry = 0; entry < record.entries; ++entry) {
			flattened_srt[record.mapping_offset + 2u + entry * 2u] += base;
		}
		flattened_srt.insert(flattened_srt.end(), record.blocks.begin(), record.blocks.end());
	}
	t_record_blocks.clear();
}

constexpr size_t MinIndirectMappingCapacity = 8u;
constexpr uint64_t MaxRecordTableElements = uint64_t {1} << 21u;
constexpr uint64_t MaxFallbackDenseImages = 256u;
constexpr uint64_t MaxFallbackSampledImages = 262144u;
std::atomic<size_t> g_compute_indirect_keys {MinIndirectMappingCapacity};
std::atomic<size_t> g_compute_indirect_images {1u};
std::atomic<bool> g_stable_indirect_layouts {false};
std::atomic<uint32_t> g_runtime_image_table_limit {0};
std::atomic<bool> g_host_r8_srgb_views {true};
std::atomic<bool> g_host_r8g8_srgb_views {true};
thread_local std::vector<uint32_t> t_exact_heap_images;
thread_local bool t_fixed_form_overflow = false;

bool SpecializationFail(std::string_view message) {
	uint64_t hash = 14695981039346656037ull;
	for (const char ch: message) {
		hash ^= static_cast<uint8_t>(ch);
		hash *= 1099511628211ull;
	}
	static thread_local std::array<uint64_t, 64> recent {};
	static thread_local uint32_t                 recent_next = 0;
	for (const uint64_t seen: recent) {
		if (seen == hash) return false;
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> reported;
	{
		std::lock_guard lock(mutex);
		if (reported.contains(hash)) {
			recent[recent_next++ & 63u] = hash;
			return false;
		}
		if (reported.size() < 4096u) {
			reported.insert(hash);
		}
	}
	recent[recent_next++ & 63u] = hash;
	std::fprintf(stderr, "shader resource specialization failed: %.*s\n",
	             static_cast<int>(message.size()), message.data());
	return false;
}

bool SpecializationFailOnce(uint64_t shader_hash, std::string_view message) {
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> reported;
	{
		std::lock_guard lock(mutex);
		if (!reported.insert(shader_hash).second) return false;
	}
	return SpecializationFail(message);
}

Decoder::ImageDimension DescriptorDimension(const DescriptorValue&  descriptor,
                                            Decoder::ImageDimension requested) {
	const bool is_array = requested == Decoder::ImageDimension::Dim1DArray ||
	                      requested == Decoder::ImageDimension::Dim2DArray ||
	                      requested == Decoder::ImageDimension::Dim2DMsaaArray;
	switch (static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu)) {
		case Prospero::ImageType::kColor1D: return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor1DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim1DArray;
			}
			return Decoder::ImageDimension::Dim1D;
		case Prospero::ImageType::kColor3D: return Decoder::ImageDimension::Dim3D;
		case Prospero::ImageType::kCube: return Decoder::ImageDimension::Dim2DArray;
		case Prospero::ImageType::kColor2DArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DArray;
			}
			return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaaArray:
			if (is_array) {
				return Decoder::ImageDimension::Dim2DMsaaArray;
			}
			return Decoder::ImageDimension::Dim2DMsaa;
		case Prospero::ImageType::kColor2D: return Decoder::ImageDimension::Dim2D;
		case Prospero::ImageType::kColor2DMsaa: return Decoder::ImageDimension::Dim2DMsaa;
		default: return Decoder::ImageDimension::Unknown;
	}
}

bool NullImageDescriptor(const DescriptorValue& descriptor) {
	return descriptor.dwords[0] == 0 && (descriptor.dwords[1] & 0xffu) == 0;
}

bool NullBufferDescriptor(Value value) {
	const auto* handle = value.Resolve().TryInstruction();
	if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetBufferResource ||
	    handle->NumArgs() != 4u) return false;
	for (size_t index = 0; index < 4u; ++index)
		if (handle->Arg(index).Resolve() != Value(0u)) return false;
	return true;
}

bool ValidImageDescriptor(const DescriptorValue& descriptor, bool r128 = false) {
	const auto& words = descriptor.dwords;
	if ((words[1] & 0x20000000u) != 0u || (words[2] & 0x70003000u) != 0u ||
	    (!r128 && ((words[4] & 0xe000e000u) != 0u || (words[5] & 0xf9000000u) != 0u ||
	               (words[6] & 0x00007b00u) != 0u))) {
		return false;
	}
	const auto type   = static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu);
	const auto format = static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	if (type < Prospero::ImageType::kColor1D || format == Prospero::BufferFormat::kInvalid ||
	    format > Prospero::BufferFormat::kBc7Srgb) {
		return false;
	}
	if (r128 && type != Prospero::ImageType::kColor1D && type != Prospero::ImageType::kColor2D &&
	    type != Prospero::ImageType::kColor2DMsaa) {
		return false;
	}
	if (!IsValidImageSwizzle(words[3] & 0xfffu)) return false;
	const bool array = type == Prospero::ImageType::kColor1DArray ||
	                   type == Prospero::ImageType::kColor2DArray ||
	                   type == Prospero::ImageType::kColor2DMsaaArray ||
	                   type == Prospero::ImageType::kCube;
	if (array && ((words[4] >> 16u) & 0x1fffu) > (words[4] & 0x1fffu)) {
		return false;
	}
	const auto base_level = (words[3] >> 12u) & 0xfu;
	const auto last_level = (words[3] >> 16u) & 0xfu;
	if (type == Prospero::ImageType::kColor2DMsaa ||
	    type == Prospero::ImageType::kColor2DMsaaArray) {
		const auto max_mip    = (descriptor.dwords[5] >> 4u) & 0xfu;
		return base_level == 0 && last_level >= 1 && last_level <= 3 &&
		       (r128 || max_mip == last_level);
	}
	return base_level <= last_level;
}

uint32_t DescriptorImageSwizzle(const DescriptorValue& descriptor) {
	return descriptor.dwords[3] & 0xfffu;
}

uint32_t CanonicalStorageSwizzle(uint32_t swizzle, Prospero::BufferFormat format) {
	const auto info = Format::GetFormatInfo(format);
	if (info.type == Format::ComponentType::Unknown || info.component_count == 0u ||
	    info.component_count > 4u) {
		return swizzle;
	}
	for (uint32_t channel = 0; channel < info.component_count; channel++) {
		uint32_t source = 0;
		while (source < 4u && ((swizzle >> (source * 3u)) & 7u) != 4u + channel) source++;
		if (source != channel) return swizzle;
	}
	return ShaderImageIdentitySwizzle;
}

Prospero::BufferFormat ImageConversionFormat(Prospero::BufferFormat format) {
	return Prospero::RemapTextureFormat(format) != format ? format
	                                                      : Prospero::BufferFormat::kInvalid;
}

bool ValidatePackedUnormSampling(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                                 uint32_t image_index) {
	ShaderTextureResource texture;
	std::copy_n(snapshot.images[image_index].dwords.begin(), std::size(texture.fields),
	            texture.fields);
	if (texture.Type() != Prospero::ImageType::kColor2D ||
	    texture.BaseLevel() != texture.LastLevel() || texture.MinLod() != 0u ||
	    texture.CornerSample()) {
		return SpecializationFail("packed UNorm sampling requires a centered, single-mip 2D image");
	}
	for (const auto& pair: program.info.sampled_pairs) {
		if (pair.image != image_index) continue;
		if (pair.sampler >= snapshot.samplers.size() ||
		    program.descriptor_sources[program.info.samplers[pair.sampler].source].indirect_descriptor) {
			return SpecializationFail("packed UNorm sampling requires a direct sampler");
		}
		ShaderSamplerResource sampler;
		std::copy_n(snapshot.samplers[pair.sampler].dwords.begin(), std::size(sampler.fields),
		            sampler.fields);
		const auto linear = static_cast<uint32_t>(Prospero::SamplerFilter::kBilinear);
		const auto clamp = static_cast<uint32_t>(Prospero::SamplerClampMode::kClampLastTexel);
		if (sampler.XyMagFilter() != linear || sampler.XyMinFilter() != linear ||
		    sampler.ClampX() != clamp || sampler.ClampY() != clamp ||
		    sampler.ForceUnormCoords() || sampler.MaxAnisoRatio() != 0u ||
		    sampler.FilterMode() != 0u || sampler.MinLod() != 0u || sampler.ForceSrgb() ||
		    sampler.TruncCoord() || (sampler.fields[0] & (1u << 19u)) != 0u) {
			return SpecializationFail(fmt::format(
			    "packed UNorm image {} requires normalized bilinear clamp sampling (sampler {})",
			    image_index, pair.sampler));
		}
	}
	return true;
}

enum class SamplerClass : uint8_t { Float, Integer, Compare };

SamplerClass ClassifySampler(const ImageResource& image) {
	if (image.depth_compare) {
		return SamplerClass::Compare;
	}
	return image.numeric_class == Prospero::TextureNumericClass::Uint ||
	               image.numeric_class == Prospero::TextureNumericClass::Sint
	           ? SamplerClass::Integer : SamplerClass::Float;
}

bool DescriptorIsCube(const DescriptorValue& descriptor) {
	return static_cast<Prospero::ImageType>((descriptor.dwords[3] >> 28u) & 0xfu) ==
	       Prospero::ImageType::kCube;
}

static bool ReadsMipCountAtRunTime(const ResourcePlan& program, uint32_t root) {
	return program.stage == ShaderType::Compute && root < program.info.images.size() &&
	       program.info.images[root].mip_mode == ImageMipMode::Dynamic;
}

uint32_t ImageMipCount(const ImageResource& image, const DescriptorValue& descriptor) {
	if (image.mip_mode != ImageMipMode::Dynamic || NullImageDescriptor(descriptor)) {
		return 1;
	}
	const auto base = (descriptor.dwords[3] >> 12u) & 0xfu;
	const auto last = (descriptor.dwords[3] >> 16u) & 0xfu;
	return last - base + 1u;
}

bool DecodeBufferDescriptor(const DescriptorValue& descriptor, ShaderBufferResource& result) {
	if (descriptor.dword_count != std::size(result.fields)) {
		return false;
	}
	std::copy_n(descriptor.dwords.begin(), std::size(result.fields), result.fields);
	return true;
}

const DescriptorSource* Source(const ResourcePlan& program, uint32_t source) {
	if (source >= program.descriptor_sources.size()) {
		return nullptr;
	}
	return &program.descriptor_sources[source];
}

bool ReadTable(uint64_t base, uint64_t size, uint64_t offset,
               const SrtRuntime& runtime, std::span<uint32_t> words) {
	const auto count = std::min<uint64_t>(words.size(), offset < size ? (size - offset) / 4u : 0u);
	std::ranges::fill(words.subspan(count), 0u);
	if (count == 0u) {
		return true;
	}
	if (base > AddressMask || offset > AddressMask - base) {
		return false;
	}
	const auto address = base + offset;
	const auto prefix = words.first(count);
	return prefix.size_bytes() - 1u <= AddressMask - address &&
	       runtime.read_specialization_memory != nullptr &&
	       runtime.read_specialization_memory(runtime.userdata, address, prefix);
}

bool ReadScalarTable(uint64_t base, uint64_t size, uint64_t offset,
                     const SrtRuntime& runtime, std::span<uint32_t> words) {
	return ReadTable(base & AddressMask & ~uint64_t {3}, size, offset & ~uint64_t {3}, runtime, words);
}

bool TableInGuestMemory(uint64_t base, uint64_t size, const SrtRuntime& runtime) {
	std::array<uint32_t, 1> word {};
	return base != 0u && size >= 4u && ReadScalarTable(base, size, 0u, runtime, word) &&
	       ReadScalarTable(base, size, size - 4u, runtime, word);
}

bool NormalizeIndirectBuffer(DescriptorValue& value, bool indexed, const BufferResource& resource,
                             bool selected_store, uint32_t read_components) {
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(value, descriptor)) return false;
	const bool formatted_read = resource.formatted && resource.read && !resource.written;
	if (selected_store && (descriptor.Type() != 0u || descriptor.Format() == Prospero::BufferFormat::kInvalid) &&
	    std::ranges::any_of(descriptor.fields, [](uint32_t word) { return word != 0; })) {
		return SpecializationFail("selected store has a non-null invalid buffer descriptor");
	}
	if (descriptor.Type() != 0u || descriptor.Format() == Prospero::BufferFormat::kInvalid ||
	    (!formatted_read && (descriptor.Base48() == 0u || descriptor.GetSize() == 0u))) {
		value.dwords.fill(0u);
		return true;
	}
	const bool byte_indexed = indexed && descriptor.Stride() == 1u && descriptor.OutOfBounds() == 3u;
	if (descriptor.SwizzleEnabled() || descriptor.AddTid() ||
	    (descriptor.OutOfBounds() != (indexed ? 0u : 3u) && !byte_indexed)) {
		return SpecializationFail(fmt::format(
		    "indirect buffers require exact linear index or byte bounds: "
		    "descriptor={:08x},{:08x},{:08x},{:08x} swizzle={} add_tid={} oob={} "
		    "indexed={} formatted={} read={} written={} max_extent={}",
		    value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
		    descriptor.SwizzleEnabled(), descriptor.AddTid(), descriptor.OutOfBounds(), indexed,
		    resource.formatted, resource.read, resource.written, resource.max_byte_extent));
	}
	if (resource.formatted) {
		const auto format = Format::GetFormatInfo(descriptor.Format());
		if (!indexed || format.type == Format::ComponentType::Unknown)
			return SpecializationFail("indirect formatted buffers require a supported indexed format");
		for (uint32_t component = 0; formatted_read && component < 4u; component++) {
			if ((read_components & (1u << component)) != 0u &&
			    Format::ResolveFormattedSource(format, GetDstSel(descriptor.DstSelXYZW(), component)).kind ==
			        Format::FormattedSourceKind::Invalid)
				return SpecializationFail(fmt::format(
				    "indirect formatted buffer descriptor has a reserved dst_sel: "
				    "descriptor={:08x},{:08x},{:08x},{:08x} component={}",
				    value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3], component));
		}
		if (!formatted_read) {
			const bool scalar = resource.max_byte_extent == 4u &&
			    (descriptor.Format() == Prospero::BufferFormat::k32UInt ||
			     descriptor.Format() == Prospero::BufferFormat::k8SInt);
			const bool rgba16 = resource.max_byte_extent == 16u &&
			    descriptor.Format() == Prospero::BufferFormat::k16_16_16_16Float;
			const auto swizzle = descriptor.DstSelXYZW();
			const bool identity = rgba16 ? swizzle == DstSel(4, 5, 6, 7)
			    : swizzle == DstSel(4, 0, 0, 0) || (selected_store && swizzle == DstSel(4, 0, 0, 1));
			if ((!scalar && !rgba16) || descriptor.Stride() != format.byte_size ||
			    !identity)
				return SpecializationFail("indirect formatted stores require tight identity SInt8, UInt32 or RGBA16Float records");
		}
		if (formatted_read &&
		    (descriptor.Base48() == 0u || descriptor.Stride() == 0u || descriptor.NumRecords() == 0u)) {
			value.dwords[1] &= ~(0x3fffu << 16u);
			value.dwords[2] = 0u;
			return true;
		}
		const auto alignment = std::min(4u, format.byte_size);
		if ((!byte_indexed && (descriptor.Stride() < format.byte_size ||
		                       (descriptor.Stride() & (alignment - 1u)) != 0u)) ||
		    (descriptor.Base48() & (alignment - 1u)) != 0u)
			return SpecializationFail("indirect formatted buffers require aligned full-format records");
	} else if ((!indexed && descriptor.Stride() != 1u) ||
	           (indexed && resource.max_byte_extent != 1u && descriptor.Stride() != 4u)) {
		return SpecializationFail("indirect buffer stores require exact linear DWORD or byte bounds");
	}
	return true;
}

bool IsBoundedDescriptorTable(const ResourcePlan& program,
                              const DescriptorSource::IndirectDescriptor& indirect) {
	const auto* table = Source(program, indirect.table_source);
	return indirect.sources.empty() && (!indirect.selector || indirect.table_scalar) &&
	       (indirect.key_count.IsEmpty() || indirect.table_maximum) && indirect.workgroup_axis == UINT32_MAX &&
	       table != nullptr && (table->dword_count == 4u || indirect.table_scalar);
}

bool CanReadIndexedSelector(const ShaderBufferResource& material, uint32_t offset) {
	if (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
	    material.OutOfBounds() != 0u) return false;
	if (material.Format() == Prospero::BufferFormat::kInvalid || material.NumRecords() == 0u ||
	    offset >= material.Stride()) return true;
	return material.Base48() != 0u &&
	       ((material.Base48() | material.Stride() | offset) & 3u) == 0u &&
	       material.NumRecords() <= MaxIndirectDescriptorProbes &&
	       uint64_t {material.NumRecords() - 1u} * material.Stride() + offset + 4u <=
	           uint64_t {UINT32_MAX} + 1u;
}

bool EvaluateIndirectCount(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect,
                           const SrtRuntime& runtime, uint32_t& count) {
	if (indirect.workgroup_axis != UINT32_MAX) {
		if (runtime.workgroup_counts.size() != 3u || indirect.workgroup_axis >= 3u) return false;
		count = std::ranges::find(runtime.workgroup_counts, 0u) != runtime.workgroup_counts.end()
		    ? 0u : runtime.workgroup_counts[indirect.workgroup_axis];
		return true;
	}
	if (!WalkedValue(program, indirect.key_count, count)) return false;
	if (indirect.signed_count && std::bit_cast<int32_t>(count) < 0) count = 0;
	return true;
}

bool ResolveSelectorKeys(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect,
                         const DescriptorValue& material_value, const SrtRuntime& runtime,
                         std::vector<uint32_t>& keys) {
	const auto* selector = &*indirect.selector;
	keys.clear();
	const auto read_selector = [&](uint64_t base, uint64_t size, uint64_t offset,
	                               std::span<uint32_t> words) {
		return selector->global ? ReadTable(base, size, offset, runtime, words)
		                        : ReadScalarTable(base, size, offset, runtime, words);
	};
	const auto read_keys = [&](uint64_t base, uint64_t size, uint64_t first,
	                           uint64_t step, uint64_t count) {
		keys.resize(count);
		if (count == 0u) return true;
		if (step == 4u) {
			return read_selector(base, size, first, keys);
		}
		if (step < 4u) return false;
		for (uint64_t copied = 0; copied < count;) {
			const auto offset = first + copied * step;
			const auto bias = selector->global ? 0u : offset & 3u;
			const auto length = std::min(count - copied,
			    1u + (uint64_t {MaxIndirectDescriptorProbes - 1u} * 4u - bias) / step);
			keys.resize(count + (bias + (length - 1u) * step) / 4u + 1u);
			const auto batch = std::span(keys).subspan(count);
			if (!read_selector(base, size, offset, batch)) {
				keys.resize(count);
				return false;
			}
			for (uint64_t index = 0; index < length; ++index)
				keys[copied + index] = batch[(bias + index * step) / 4u];
			copied += length;
		}
		keys.resize(count);
		return true;
	};
	const auto read_ranks = [&](uint64_t base, uint64_t size, uint64_t first, uint64_t step,
	                            uint32_t ranks) {
		keys.reserve(std::popcount(ranks));
		for (; ranks != 0u; ranks &= ranks - 1u) {
			const auto offset = first + std::countr_zero(ranks) * step;
			uint32_t key = 0;
			if (offset > UINT32_MAX || !read_selector(base, size, offset, {&key, 1})) return false;
			keys.push_back(key);
		}
		return true;
	};
	if (selector->rows) {
		const auto& rows = *selector->rows;
		DescriptorValue count_value;
		ShaderBufferResource counts, material;
		if (!WalkedDescriptor(program, rows.source, count_value) ||
		    !DecodeBufferDescriptor(count_value, counts) ||
		    !DecodeBufferDescriptor(material_value, material) || selector->stride != 4u ||
		    selector->offset != 0u || rows.stride == 0u || (rows.stride & 3u) != 0u ||
		    counts.GetSize() / 4u > MaxIndirectDescriptorProbes) return false;
		std::vector<uint32_t> lengths(counts.GetSize() / 4u);
		if (!ReadScalarTable(counts.Base48(), counts.GetSize(), 0u, runtime, lengths)) return false;
		uint32_t total = 0;
		for (size_t row = 0; row < lengths.size(); ++row) {
			const auto length = lengths[row];
			if (length > MaxIndirectDescriptorProbes - total ||
			    (length != 0u && uint64_t {row} * rows.stride + uint64_t {length} * 4u >
			                         UINT32_MAX + 1ull)) return false;
			total += length;
		}
		keys.reserve(total);
		std::vector<uint32_t> batch;
		for (size_t row = 0; row < lengths.size();) {
			if (lengths[row] == 0u) { ++row; continue; }
			const auto first = uint64_t {row} * rows.stride / 4u;
			auto end = first + lengths[row];
			size_t next = row + 1u;
			for (; next < lengths.size(); ++next) {
				if (lengths[next] == 0u) continue;
				const auto candidate_end =
				    std::max(end, uint64_t {next} * rows.stride / 4u + lengths[next]);
				if (candidate_end - first > MaxIndirectDescriptorProbes) break;
				end = candidate_end;
			}
			batch.resize(end - first);
			if (!ReadScalarTable(material.Base48(), material.GetSize(), first * 4u, runtime, batch))
				return false;
			for (; row < next; ++row) {
				if (lengths[row] == 0u) continue;
				const auto begin = batch.begin() + (uint64_t {row} * rows.stride / 4u - first);
				keys.insert(keys.end(), begin, begin + lengths[row]);
			}
		}
	} else if (selector->bitset) {
		ShaderBufferResource material;
		std::array<uint32_t, 8> storage {};
		const auto record_words = std::min<size_t>(selector->stride / 4u, storage.size());
		const auto masks = std::span(storage).first(record_words);
		uint32_t first = 0, count = 0;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !WalkedValue(program, indirect.selector_first, first) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count != masks.size() * 32u ||
		    selector->stride != masks.size_bytes() || selector->offset != 0u ||
		    material.Type() != 0u || material.Stride() != selector->stride ||
		    material.SwizzleEnabled() || material.AddTid() || material.OutOfBounds() != 0u ||
		    (material.Base48() & 3u) != 0u) return false;
		if (material.Format() != Prospero::BufferFormat::kInvalid) {
			const auto words = material.GetSize() / sizeof(uint32_t);
			for (uint64_t first_word = 0; first_word < words; first_word += keys.size()) {
				keys.resize(std::min<uint64_t>(words - first_word, MaxIndirectDescriptorProbes));
				if (!ReadScalarTable(material.Base48(), material.GetSize(), first_word * 4u,
				                     runtime, keys)) return false;
				for (size_t word = 0; word < keys.size(); ++word) masks[word % masks.size()] |= keys[word];
				if (std::ranges::all_of(masks, [](uint32_t mask) { return mask == UINT32_MAX; })) break;
			}
			keys.clear();
			for (uint32_t word = 0; word < masks.size(); ++word) {
				auto mask = masks[word];
				while (mask != 0u) {
					const auto rank = word * 32u + std::countr_zero(mask);
					keys.push_back(first + count - 1u - rank);
					mask &= mask - 1u;
				}
			}
		}
	} else if (!selector->byte_ranges.empty()) {
		if (material_value.dword_count != 2u) return false;
		const auto base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		std::array<bool, 256> selected {};
		for (const auto [offset, size]: selector->byte_ranges) {
			if (size > MaxIndirectDescriptorProbes || ((offset | size) & 3u) != 0u) return false;
			keys.resize(size / 4u);
			if (!ReadScalarTable(base, UINT64_MAX, offset, runtime, keys)) return false;
			for (const auto word: keys)
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
					selected[(word >> shift) & 255u] = true;
		}
		keys.clear();
		for (uint32_t key = 0; key < selected.size(); ++key)
			if (selected[key]) keys.push_back(key);
	} else if (!indirect.selector_first.IsEmpty()) {
		ShaderBufferResource material;
		uint64_t             base = 0, size = UINT64_MAX;
		uint32_t             first = 0, count = 0;
		if (material_value.dword_count == 2u) {
			if (selector->stride == 0u) return false;
			base = (uint64_t {material_value.dwords[1]} << 32u) | material_value.dwords[0];
		} else {
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			base = material.Base48();
			size = material.GetSize();
		}
		if (!WalkedValue(program, indirect.selector_first, first) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count > MaxIndirectDescriptorProbes)
			return false;
		const auto step = selector->stride != 0u ? selector->stride : material.Stride();
		if (selector->stride == 0u &&
		    (material.Type() != 0u || material.SwizzleEnabled() || material.AddTid() ||
		     material.OutOfBounds() != 0u || uint64_t {selector->offset} + 4u > step ||
		     uint64_t {first} + count > material.NumRecords())) return false;
		const auto last = count != 0u ? uint64_t {first} + count - 1u : 0u;
		if (last > UINT32_MAX) return false;
		const auto end = count != 0u ? last * step + selector->offset + 4u : 0u;
		if (end > uint64_t {UINT32_MAX} + 1u) return false;
		const auto start = uint64_t {first} * step + selector->offset;
		if (selector->ranks) {
			const auto& mask = *selector->ranks;
			DescriptorValue mask_value;
			ShaderBufferResource masks;
			if (count > 32u || !WalkedDescriptor(program, mask.source, mask_value) ||
			    !DecodeBufferDescriptor(mask_value, masks)) return false;
			const auto words = mask.stride / 4u;
			const auto chunk =
			    words <= MaxIndirectDescriptorProbes ? MaxIndirectDescriptorProbes : 1u;
			uint32_t ranks = 0;
			for (auto at = uint64_t {mask.offset}; at + 4u <= masks.GetSize();
			     at += uint64_t {std::max(chunk, words)} * 4u) {
				keys.resize(std::min<uint64_t>((masks.GetSize() - at) / 4u, chunk));
				if (!ReadScalarTable(masks.Base48(), masks.GetSize(), at, runtime, keys))
					return false;
				for (size_t word = 0; word < keys.size(); word += words) ranks |= keys[word];
			}
			keys.clear();
			if (count < 32u) ranks &= (1u << count) - 1u;
			if (!read_ranks(base, size, start, step, ranks)) return false;
		} else if (!read_keys(base, size, start, step, count)) {
			return false;
		}
	} else if (!indirect.selector_mask.IsEmpty()) {
		uint32_t mask = 0;
		uint32_t count = 0;
		if (material_value.dword_count != 2u ||
		    !WalkedValue(program, indirect.selector_mask, mask) ||
		    !EvaluateIndirectCount(program, indirect, runtime, count) || count == 0u || count > 32u) {
			return false;
		}
		if (count < 32u) mask &= (1u << count) - 1u;
		const auto material_base =
		    (static_cast<uint64_t>(material_value.dwords[1]) << 32u) | material_value.dwords[0];
		if (!read_ranks(material_base, UINT64_MAX, selector->offset, selector->stride, mask))
			return false;
	} else if (selector->stride == 0u) {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) ||
		    !CanReadIndexedSelector(material, selector->offset)) return false;
		const auto records = material.NumRecords();
		if (material.Format() != Prospero::BufferFormat::kInvalid && records > selector->first_record &&
		    selector->offset < material.Stride() &&
		    !read_keys(material.Base48(), material.GetSize(),
		               uint64_t {selector->first_record} * material.Stride() + selector->offset,
		               uint64_t {selector->record_step} * material.Stride(),
		               (records - selector->first_record - 1u) / selector->record_step + 1u)) return false;
		keys.push_back(0u);
	} else {
		ShaderBufferResource material;
		if (!DecodeBufferDescriptor(material_value, material) || selector->stride < 4u ||
		    !std::has_single_bit(selector->stride) ||
		    ((selector->offset & 3u) != 0u && indirect.selector_byte_bias.IsEmpty()))
			return false;
		const auto domain_count = (uint64_t {1} << 32u) / selector->stride;
		uint32_t bias = 0;
		if (!indirect.selector_byte_bias.IsEmpty() &&
		    !WalkedValue(program, indirect.selector_byte_bias, bias)) return false;
		const auto first = (uint64_t {selector->offset} + (bias % selector->stride)) & ~uint64_t {3};
		const auto available = material.GetSize() > first ? material.GetSize() - first : 0u;
		const auto count = std::min(domain_count,
		    available < 4u ? 0u : (available - 4u) / selector->stride + 1u);
		if (count > MaxIndirectDescriptorProbes ||
		    !read_keys(material.Base48(), material.GetSize(), first, selector->stride, count)) return false;
		if (count < domain_count) keys.push_back(0u);
	}
	if (selector->byte_ranges.empty()) {
		for (auto& key: keys) {
			auto field = (key >> selector->bit_offset) & selector->bit_mask;
			if (selector->non_negative && static_cast<int32_t>(field) < 0) field = 0u;
			key = std::min(field, selector->maximum);
		}
		if (selector->excluded) std::erase(keys, *selector->excluded);
		std::ranges::sort(keys);
		keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
	}
	return true;
}

template <typename Specialization, typename Normalize>
bool MaterializeIndirectDescriptor(const ResourcePlan&                         program,
                                   uint32_t source_index,
                                   uint32_t resource_index, uint32_t dword_count, uint32_t read_dwords,
                                   const SrtRuntime& runtime, ResourceSnapshot& snapshot,
                                   std::vector<DescriptorValue>& descriptors,
                                   std::vector<Specialization>&  specializations,
                                   Normalize&& normalize, uint32_t fixed_keys = 0u,
                                   uint32_t fixed_children = 0u, const FixedHeap* fixed_heap = nullptr) {
	const auto& indirect = *program.descriptor_sources[source_index].indirect_descriptor;
	const auto  descriptor_bytes = read_dwords * sizeof(uint32_t);
	const auto& sources = indirect.sources;
	const auto* selector = indirect.selector ? &*indirect.selector : nullptr;
	const bool byte_keys = IsBoundedDescriptorTable(program, indirect);
	const auto scratch = PlanScratch(program);
	auto* selector_keys = selector != nullptr
	    ? &scratch.selector_keys[program.selector_groups[source_index]] : nullptr;
	auto& keys = selector_keys != nullptr ? selector_keys->values : scratch.material_keys;
	auto& byte_offsets = scratch.material_keys;
	const auto children_begin = descriptors.size();
	const auto root_resource = specializations[resource_index];
	std::unordered_map<DescriptorValue, uint32_t, DescriptorValueHash> ordinals;
	const auto intern_candidate = [&](const DescriptorValue& candidate) {
		if (candidate == descriptors[resource_index]) return 0u;
		const auto [found, inserted] = ordinals.try_emplace(
		    candidate, static_cast<uint32_t>(descriptors.size() - children_begin + 1u));
		if (inserted) {
			descriptors.push_back(candidate);
			auto child = root_resource;
			child.indirect_root = resource_index;
			specializations.push_back(child);
		}
		return found->second;
	};
	uint64_t table_base = 0;
	uint64_t table_size = UINT64_MAX;
	DescriptorValue table_value;
	ShaderBufferResource table;
	const auto failed = [&](std::string_view reason, std::string_view details = {}) {
		const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
		return SpecializationFail(fmt::format(
		    "indirect {} resource={} source={} table_source={} words={:08x},{:08x},{:08x},{:08x} "
		    "base={:#x} size={} type={} runtime_stride={} records={} swizzle={} addtid={} oob={} "
		    "maximum={} offset={} immediate={} record_bytes={} child_count={} child_stride={} "
		    "child_offset={} indexed_pointer={} candidates={} {}",
		    reason, resource_index, source_index, indirect.table_source,
		    table_value.dwords[0], table_value.dwords[1], table_value.dwords[2], table_value.dwords[3],
		    table_base, table_size, table.Type(), table.Stride(), table.NumRecords(),
		    table.SwizzleEnabled(), table.AddTid(), table.OutOfBounds(),
		    indirect.table_maximum ? fmt::format("{}", *indirect.table_maximum) : "none",
		    indirect.table_offset, indirect.table_immediate, indirect.table_record_bytes,
		    pointer != nullptr ? pointer->count : 1u, pointer != nullptr ? pointer->stride : 0u,
		    pointer != nullptr ? pointer->offset : 0u, pointer != nullptr && pointer->indexed,
		    descriptors.size(), details));
	};
	const auto read_failed = [&](std::string_view reason, uint32_t row, uint32_t child,
	                             uint64_t base, uint64_t offset, size_t bytes) {
		return failed(reason, fmt::format("row={} child={} read_base={:#x} read_offset={:#x} "
		                                 "read_address={:#x} requested_bytes={}", row, child, base, offset,
		    (base & AddressMask & ~uint64_t {3}) + (offset & ~uint64_t {3}), bytes));
	};
	const auto scalar_buffer_offset = [&](uint64_t offset) {
		return (offset & ~uint64_t {3}) + (indirect.table_immediate & ~3u);
	};
	const auto normalization_failed = [&](uint64_t offset, uint32_t key, uint64_t step,
	                                      std::string_view key_kind) {
		return failed("candidate", fmt::format("candidate_offset={:#x} {}={} stride={} step={}",
		    offset & ~uint64_t {3}, key_kind, key, indirect.table_stride, step));
	};
	if (indirect.pointer_table && indirect.pointer_table->buffer) {
		const auto& pointer = *indirect.pointer_table;
		if (!WalkedDescriptor(program, indirect.table_source, table_value) ||
		    !DecodeBufferDescriptor(table_value, table)) return false;
		table_base = table.Base48();
		table_size = table.GetSize();
		descriptors[resource_index] = {.dword_count = dword_count};
		const uint64_t first = scalar_buffer_offset(indirect.table_offset);
		const uint64_t rows = table_size >= first + 8u
		    ? (table_size - first - 8u) / indirect.table_stride + 1u : 0u;
		std::vector<uint32_t> words(table_size / 4u);
		if (rows != 0u && !ReadScalarTable(table_base, table_size, 0u, runtime, words))
			return read_failed("pointer table read", 0u, 0u, table_base, 0u, table_size);
		const auto row_word = [&](uint64_t row, uint64_t byte) {
			const auto word = (row * indirect.table_stride + byte) / 4u;
			return (uint64_t {words[word + 1u]} << 32u) | words[word];
		};
		std::optional<uint64_t> function_slot;
		if (pointer.function != 0u) {
			const auto pointer_slot = first - (indirect.table_offset & ~3u);
			for (uint64_t slot = 0; slot + 8u <= indirect.table_stride && !function_slot; slot += 8u) {
				if (slot < pointer_slot + 8u && pointer_slot < slot + 8u) continue;
				for (uint64_t row = 0; row < rows; ++row) {
					if (((indirect.table_offset & ~3u) + row * indirect.table_stride + slot + 8u) > table_size) break;
					if ((row_word(row, (indirect.table_offset & ~3u) + slot) & AddressMask) ==
					    (pointer.function & AddressMask)) {
						function_slot = slot;
						break;
					}
				}
			}
			if (!function_slot) return failed("record function", fmt::format("function={:#x}", pointer.function));
		}
		std::unordered_set<uint64_t> functions {pointer.function & AddressMask};
		for (const auto alias: pointer.functions) functions.insert(alias & AddressMask);
		std::vector<uint64_t> records;
		for (uint64_t row = 0; row < rows; ++row) {
			if (function_slot &&
			    ((indirect.table_offset & ~3u) + row * indirect.table_stride + *function_slot + 8u > table_size ||
			     !functions.contains(row_word(row, (indirect.table_offset & ~3u) + *function_slot) & AddressMask))) continue;
			const auto word = (first + row * indirect.table_stride) / 4u;
			const auto record = ((uint64_t {words[word + 1u]} << 32u) | words[word]) & AddressMask;
			if (record != 0u) records.push_back(record);
		}
		std::ranges::sort(records);
		records.erase(std::unique(records.begin(), records.end()), records.end());
		std::vector<std::pair<uint32_t, uint32_t>> entries;
		struct KeyedTable {
			uint64_t base  = 0;
			uint64_t count = 0;
			size_t   entry = 0;
		};
		std::unordered_map<uint32_t, KeyedTable> keyed_tables;
		std::unordered_set<DescriptorValue, DescriptorValueHash> tables;
		std::vector<uint32_t> blocks;
		bool heap_list = false;
		if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
			const auto& image = program.info.images[resource_index];
			heap_list = runtime.image_heap != nullptr && dword_count == 8u &&
			            image.resource_class == ImageResourceClass::Sampled &&
			            image.mip_mode != ImageMipMode::Dynamic;
		}
		std::vector<uint32_t>        element_words;
		std::vector<DescriptorValue> heap_values;
		std::vector<size_t>          heap_blocks;
		for (const auto record: records) {
			DescriptorValue record_table {.dword_count = 4u};
			if (!ReadScalarTable(record, UINT64_MAX, pointer.offset, runtime,
			                     std::span(record_table.dwords).first(4u)))
				return read_failed("record table read", 0u, 0u, record, pointer.offset, 16u);
			const std::array<uint32_t, 4> table_words {record_table.dwords[0], record_table.dwords[1],
			                                           record_table.dwords[2], record_table.dwords[3]};
			if (!tables.insert(record_table).second) continue;
			ShaderBufferResource elements;
			if (!DecodeBufferDescriptor(record_table, elements)) return false;
			const uint64_t element_base = elements.Base48();
			const uint64_t element_size = elements.GetSize();
			const uint64_t count = pointer.element_stride == 0u ? 1u
			    : element_size >= pointer.element_offset + descriptor_bytes
			        ? (element_size - pointer.element_offset - descriptor_bytes) / pointer.element_stride + 1u
			        : 0u;
			if (count != 0u && !TableInGuestMemory(element_base, element_size, runtime)) continue;
			if (count > MaxRecordTableElements)
				return failed("record table elements", fmt::format("record={:#x} count={}", record, count));
			const auto block = static_cast<uint32_t>(blocks.size());
			blocks.push_back(static_cast<uint32_t>(count));
			if (element_base != 0u && count > 1u) {
				element_words.resize((element_size + 3u) / 4u);
				if (!ReadScalarTable(element_base, element_size, 0u, runtime, element_words))
					return read_failed("record table read", 0u, 0u, element_base, 0u, element_size);
			}
			for (uint32_t element = 0; element < count; ++element) {
				const auto offset = pointer.element_offset + uint64_t {element} * pointer.element_stride;
				DescriptorValue candidate {.dword_count = dword_count};
				if (element_base != 0u && offset + descriptor_bytes <= element_size && count > 1u) {
					std::copy_n(element_words.begin() + static_cast<std::ptrdiff_t>(offset / 4u),
					            read_dwords, candidate.dwords.begin());
				} else if (element_base != 0u && offset + descriptor_bytes <= element_size &&
				    !ReadScalarTable(element_base, element_size, offset, runtime,
				                     std::span(candidate.dwords).first(read_dwords)))
					return read_failed("record descriptor read", 0u, element, element_base, offset, descriptor_bytes);
				if (!normalize(candidate)) return normalization_failed(offset, element, pointer.element_stride, "element");
				if (heap_list) {
					heap_blocks.push_back(blocks.size());
					heap_values.push_back(candidate);
					blocks.push_back(0u);
				} else {
					blocks.push_back(intern_candidate(candidate));
				}
			}
			const auto [same_key, inserted] =
			    keyed_tables.try_emplace(table_words[0], KeyedTable {element_base, count, entries.size()});
			if (inserted) {
				entries.emplace_back(table_words[0], block);
			} else if (same_key->second.base != element_base) {
				return failed("record tables", "two record tables share the first word of their V#");
			} else if (count > same_key->second.count) {
				same_key->second.count                 = count;
				entries[same_key->second.entry].second = block;
			}
		}
		ImageHeapView heap_view;
		if (heap_list) {
			const bool avoid_heap = t_fallback_forms && heap_values.size() <= MaxFallbackDenseImages;
			heap_list = !avoid_heap && runtime.image_heap->AcquireList(
			    {.owner = &program, .resource = resource_index,
			     .root = &program.info.images[resource_index], .values = heap_values},
			    heap_view);
			const auto heap_kinds = heap_view.kinds;
			for (size_t i = 0; i < heap_blocks.size(); ++i) {
				blocks[heap_blocks[i]] = heap_list ? static_cast<uint32_t>(i + 1u)
				                                   : intern_candidate(heap_values[i]);
			}
			if (heap_list) {
				for (const auto& kind: heap_kinds) {
					descriptors.push_back(kind);
					auto child          = root_resource;
					child.indirect_root = resource_index;
					specializations.push_back(child);
				}
			}
		}
		if (descriptors.size() == children_begin) return true;
		std::ranges::sort(entries);
		for (size_t i = 1; i < entries.size(); ++i) {
			if (entries[i].first == entries[i - 1u].first)
				return failed("record tables", "two record tables share the first word of their V#");
		}
		if (entries.empty()) return true;
		const bool stable_layout = g_stable_indirect_layouts.load(std::memory_order_relaxed);
		const auto key_capacity  = !stable_layout ? entries.size() : std::max<size_t>(
		    program.stage == ShaderType::Compute ? g_compute_indirect_keys.load(std::memory_order_relaxed)
		                                         : MinIndirectMappingCapacity,
		    std::bit_ceil(entries.size()));
		const auto list_offset    = snapshot.flattened_srt.size();
		const auto mapping_offset = list_offset + (heap_list ? 3u : 0u);
		snapshot.flattened_srt.resize(mapping_offset + 1u + key_capacity * 2u, 0u);
		if (heap_list) {
			snapshot.flattened_srt[list_offset]      = heap_view.slot_count;
			snapshot.flattened_srt[list_offset + 1u] = static_cast<uint32_t>(heap_view.slots);
			snapshot.flattened_srt[list_offset + 2u] = static_cast<uint32_t>(heap_view.slots >> 32u);
		}
		snapshot.flattened_srt[mapping_offset] = static_cast<uint32_t>(entries.size());
		for (size_t entry = 0; entry < entries.size(); ++entry) {
			snapshot.flattened_srt[mapping_offset + 1u + entry * 2u] = entries[entry].first;
			snapshot.flattened_srt[mapping_offset + 2u + entry * 2u] = entries[entry].second;
		}
		t_record_blocks.push_back({mapping_offset, entries.size(), std::move(blocks)});
#if defined(ANYPS5_KYTY)
		if (((std::is_same_v<Specialization, ResourceSpecialization::Image> && !heap_list) ||
		     std::is_same_v<Specialization, ResourceSpecialization::Sampler> ||
		     std::is_same_v<Specialization, ResourceSpecialization::Buffer>) && stable_layout) {
#else
		if (((std::is_same_v<Specialization, ResourceSpecialization::Image> && !heap_list) ||
		     std::is_same_v<Specialization, ResourceSpecialization::Sampler>) && stable_layout) {
#endif
			const auto children = descriptors.size() - children_begin;
			const auto total    = std::max<size_t>(
                program.stage == ShaderType::Compute
                    ? g_compute_indirect_images.load(std::memory_order_relaxed)
                    : 1u,
                std::bit_ceil(children + 1u));
			for (auto padded = children; padded + 1u < total; ++padded) {
				descriptors.push_back(descriptors.back());
				specializations.push_back(specializations.back());
			}
		}
		auto& root                      = specializations[resource_index];
		root.indirect_root              = resource_index;
		root.indirect_mapping_offset    = static_cast<uint32_t>(mapping_offset);
		root.indirect_search_iterations = std::bit_width(key_capacity);
		if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
			root.heap = heap_list;
			if (heap_list) {
				for (auto child = children_begin; child < specializations.size(); ++child) {
					specializations[child].heap = true;
				}
			}
		}
		return true;
	}
	if (sources.empty()) {
		if (selector == nullptr) keys.clear();
		DescriptorValue material_value;
		if ((selector != nullptr && fixed_heap == nullptr && (byte_keys || !selector_keys->resolved) &&
		     !WalkedDescriptor(program, selector->source, material_value)) ||
		    !WalkedDescriptor(program, indirect.table_source, table_value)) {
			return false;
		}
		if (table_value.dword_count == 2u) {
			table_base = (static_cast<uint64_t>(table_value.dwords[1]) << 32u) | table_value.dwords[0];
			if (byte_keys) {
				table_base += uint64_t {indirect.table_offset} + (indirect.table_immediate & ~3u);
				table_size = (uint64_t {*indirect.table_maximum} + 1u) * indirect.table_stride;
			}
		} else if (DecodeBufferDescriptor(table_value, table)) {
			table_base = table.Base48();
			table_size = table.GetSize();
		} else {
			return false;
		}
		if (byte_keys && table_size > UINT32_MAX) return failed("table geometry");
		bool use_selector = selector != nullptr && fixed_heap == nullptr;
		if (byte_keys && use_selector) {
			ShaderBufferResource material;
			if (!DecodeBufferDescriptor(material_value, material)) return false;
			use_selector = CanReadIndexedSelector(material, selector->offset);
			if (use_selector && material.Format() != Prospero::BufferFormat::kInvalid &&
			    material.NumRecords() != 0u && selector->offset < material.Stride()) {
				const auto begin = material.Base48() + selector->offset;
				const auto end = begin + uint64_t {material.NumRecords() - 1u} * material.Stride() + 4u;
				for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
					const auto& buffer = program.info.buffers[i];
					if (!buffer.written) continue;
					ShaderBufferResource written;
					if (program.descriptor_sources[buffer.source].indirect_descriptor ||
					    !DecodeBufferDescriptor(snapshot.buffers[i], written) ||
					    (written.Base48() != 0u && written.GetSize() != 0u &&
					     begin < written.Base48() + written.GetSize() &&
					     written.Base48() < end)) {
						use_selector = false;
						break;
					}
				}
			}
		}
		if (byte_keys && !use_selector) {
			if (!indirect.table_scalar && table.Format() == Prospero::BufferFormat::kInvalid) {
				descriptors[resource_index] = {.dword_count = dword_count};
				return true;
			}
			if (indirect.table_record_bytes != 0u &&
			     (table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			      table.OutOfBounds() != 0u || (table_base & 3u) != 0u ||
			      (table.Stride() & 3u) != 0u || table.Stride() < indirect.table_record_bytes))
				return failed("table geometry");
			const auto* pointer = indirect.pointer_table ? &*indirect.pointer_table : nullptr;
			const bool indexed_pointer = pointer != nullptr && pointer->indexed;
			const auto child_count = pointer != nullptr ? pointer->count : 1u;
			uint64_t domain = indirect.table_maximum ? uint64_t {*indirect.table_maximum} + 1u
			                                       : uint64_t {1} << 32u;
			if (!indirect.key_count.IsEmpty()) {
				uint32_t key_count = 0u;
				if (!EvaluateIndirectCount(program, indirect, runtime, key_count)) return false;
				domain = std::min(domain, uint64_t {key_count});
			}
			if (indexed_pointer &&
			    (!indirect.table_maximum || table.Type() != 0u || table.SwizzleEnabled() || table.AddTid() ||
			     table.OutOfBounds() != 0u || (table_base & 3u) != 0u || (table.Stride() & 3u) != 0u ||
			     uint64_t {indirect.table_immediate} + 8u > table.Stride() ||
			     domain > table.NumRecords()))
				return failed("indexed pointer geometry", fmt::format("rows={}", domain));
			const bool affine = indirect.table_stride != 0u || indexed_pointer;
			const bool image_heap = dword_count == 8u && pointer == nullptr;
			uint32_t   forced_slots = 0;
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
				forced_slots = ForcedSlots(resource_index);
			}
			const uint64_t step = indexed_pointer ? table.Stride()
			    : indirect.table_maximum ? indirect.table_stride
			    : affine ? std::max(uint64_t {1} << std::countr_zero(indirect.table_stride), uint64_t {4})
			             : 4u;
			uint64_t first = 0u;
			if (table_value.dword_count != 2u)
				first = scalar_buffer_offset(indirect.table_maximum ? indirect.table_offset
				                                                : indirect.table_offset % step);
			if (!indirect.table_maximum) domain /= step;
			const auto count = table_size >= first + 4u
			    ? std::min((table_size - first - 4u) / step + 1u, domain)
			    : 0u;
			const bool large_fallback = t_fallback_forms &&
			    (count * child_count > MaxFallbackDenseImages || forced_slots > MaxFallbackDenseImages);
			const bool avoid_heap = (fixed_heap == nullptr || fixed_heap->offset == UINT32_MAX) && !large_fallback &&
			                        (t_fallback_forms || forced_slots != 0u);
			descriptors[resource_index] = {.dword_count = dword_count};
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
				const auto& image = program.info.images[resource_index];
				ImageHeapView view;
				const auto fixed_kinds = fixed_heap != nullptr ? std::span<const uint32_t>(fixed_heap->kinds)
				                                               : std::span<const uint32_t> {};
				const bool can_heap = image_heap && !avoid_heap && runtime.image_heap != nullptr &&
				                      image.resource_class == ImageResourceClass::Sampled &&
				                      image.mip_mode != ImageMipMode::Dynamic;
				if (can_heap && count == 0u && fixed_heap != nullptr) {
					if (!runtime.image_heap->NullSlots(view)) return false;
					AppendFixedHeap(snapshot.flattened_srt, descriptors, specializations, resource_index, *fixed_heap, view);
					return true;
				}
				const auto* heap_root = fixed_heap != nullptr && fixed_heap->root != nullptr ? fixed_heap->root : &image;
				if (can_heap && runtime.image_heap->Acquire({table_base, table_size, step, first, count, heap_root, false, fixed_kinds, byte_keys},
				                                view)) {
					snapshot.specialization_reads.emplace_back(table_base, table_size);
					if (fixed_heap != nullptr) {
						AppendFixedHeap(snapshot.flattened_srt, descriptors, specializations, resource_index, *fixed_heap,
						                view);
						return true;
					}
					if (view.kinds.empty()) return true;
					auto root = root_resource;
					root.indirect_root = resource_index;
					root.indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
					root.heap = true;
					specializations[resource_index] = root;
					snapshot.flattened_srt.insert(snapshot.flattened_srt.end(),
					    {view.slot_count, static_cast<uint32_t>(view.slots), static_cast<uint32_t>(view.slots >> 32u)});
					for (const auto& kind: view.kinds) {
						descriptors.push_back(kind);
						specializations.push_back(root);
					}
					return true;
				}
			}
			if (fixed_heap != nullptr) return false;
#if defined(ANYPS5_KYTY)
			if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) {
				const auto& image = program.info.images[resource_index];
				if (pointer != nullptr && !avoid_heap && dword_count == 8u && runtime.image_heap != nullptr && child_count != 0u &&
				    image.resource_class == ImageResourceClass::Sampled && image.mip_mode != ImageMipMode::Dynamic &&
				    count * child_count <= MaxIndirectDescriptorProbes) {
					std::vector<DescriptorValue> values(count * child_count, DescriptorValue {.dword_count = dword_count});
					bool read = true;
					for (uint32_t word = 0; read && word < count; ++word) {
						const auto table_offset = affine ? first + word * step : uint64_t {word} * 4u;
						std::array<uint32_t, 2> address {};
						if (!ReadScalarTable(table_base, table_size, table_offset, runtime, address)) {
							read = false;
							break;
						}
						const auto pointer_base = (uint64_t {address[1]} << 32u) | address[0];
						for (uint32_t child = 0; child < child_count; ++child) {
							auto& candidate = values[word * child_count + child];
							if (!ReadScalarTable(pointer_base, UINT64_MAX, uint64_t {child} * pointer->stride + pointer->offset,
							                     runtime, std::span(candidate.dwords).first(read_dwords)) ||
							    !normalize(candidate)) {
								read = false;
								break;
							}
						}
					}
					ImageHeapView view;
					if (read && !values.empty() &&
					    runtime.image_heap->AcquireList({.owner = &program, .resource = resource_index, .root = &image, .values = values},
					                                    view)) {
						if (view.kinds.empty()) return true;
						auto root = root_resource;
						root.indirect_root           = resource_index;
						root.indirect_mapping_offset = static_cast<uint32_t>(snapshot.flattened_srt.size());
						root.heap                    = true;
						specializations[resource_index] = root;
						const auto slots = view.slots + sizeof(uint32_t);
						snapshot.flattened_srt.insert(snapshot.flattened_srt.end(),
						    {view.slot_count - 1u, static_cast<uint32_t>(slots), static_cast<uint32_t>(slots >> 32u)});
						for (const auto& kind: view.kinds) {
							descriptors.push_back(kind);
							specializations.push_back(root);
						}
						return true;
					}
				}
			}
#endif
			if (child_count == 0u || (!image_heap && count * child_count > MaxIndirectDescriptorProbes))
				return failed("candidate count", fmt::format("rows={} limit={}", count, MaxIndirectDescriptorProbes));
			auto& heap_words = PlanScratch(program).material_keys;
			if (image_heap) {
				heap_words.resize(table_size / 4u);
				if (!ReadScalarTable(table_base, table_size, 0u, runtime, heap_words))
					return read_failed("image heap read", 0u, 0u, table_base, 0u, heap_words.size() * sizeof(uint32_t));
			}
			const auto mapping_offset = snapshot.flattened_srt.size();
			snapshot.flattened_srt.resize(mapping_offset + 2u, 0u);
			for (uint32_t word = 0; word < count; ++word) {
				const auto table_offset = affine ? first + word * step : uint64_t {word} * 4u;
				uint64_t pointer_base = 0u;
				if (pointer != nullptr) {
					std::array<uint32_t, 2> address {};
					if (!ReadScalarTable(table_base, table_size, table_offset, runtime, address))
						return read_failed("parent pointer read", word, 0u, table_base, table_offset, sizeof(address));
					pointer_base = (uint64_t {address[1]} << 32u) | address[0];
				}
				for (uint32_t child = 0; child < child_count; ++child) {
					DescriptorValue candidate {.dword_count = dword_count};
					if (pointer != nullptr) {
						if (!ReadScalarTable(pointer_base, UINT64_MAX,
						        uint64_t {child} * pointer->stride + pointer->offset, runtime,
						        std::span(candidate.dwords).first(read_dwords)))
							return read_failed("child descriptor read", word, child, pointer_base,
							    uint64_t {child} * pointer->stride + pointer->offset, descriptor_bytes);
					} else if (!image_heap) {
						if (!ReadScalarTable(table_base, table_size, table_offset, runtime,
						                     std::span(candidate.dwords).first(read_dwords))) return false;
					} else {
						const auto table_word = table_offset / 4u;
						std::copy_n(heap_words.begin() + table_word,
						            std::min<size_t>(read_dwords, heap_words.size() - table_word),
						            candidate.dwords.begin());
					}
					if (!normalize(candidate))
						return normalization_failed(table_offset, word, step,
						                            indirect.table_maximum ? "key" : "probe");
					const auto ordinal = intern_candidate(candidate);
					if (ordinal == 0u) continue;
					const auto mapping_word = image_heap ? table_offset / 4u : word * child_count + child;
					snapshot.flattened_srt.resize(mapping_offset + 2u + mapping_word, 0u);
					snapshot.flattened_srt[mapping_offset + 1u + mapping_word] = ordinal;
				}
			}

			if (descriptors.size() == children_begin) {
				snapshot.flattened_srt.resize(mapping_offset);
			} else {
				snapshot.flattened_srt[mapping_offset] =
				    static_cast<uint32_t>(snapshot.flattened_srt.size() - mapping_offset - 1u);
#if defined(ANYPS5_KYTY)
				if (g_stable_indirect_layouts.load(std::memory_order_relaxed)) {
					const auto used = snapshot.flattened_srt.size() - mapping_offset - 1u;
					snapshot.flattened_srt.resize(mapping_offset + 1u + std::bit_ceil(std::max<size_t>(used, 1u)), 0u);
				}
				if (g_stable_indirect_layouts.load(std::memory_order_relaxed)) {
					const auto children = descriptors.size() - children_begin;
					const auto total    = std::max<size_t>(
					    {program.stage == ShaderType::Compute ? g_compute_indirect_images.load(std::memory_order_relaxed) : 1u,
					     std::bit_ceil(children + 1u), forced_slots >= children ? size_t {forced_slots} + 1u : size_t {0}});
					for (auto padded = children; padded + 1u < total; ++padded) {
						descriptors.push_back(descriptors.back());
						specializations.push_back(specializations.back());
					}
				}
#endif
				auto& root = specializations[resource_index];
				root.indirect_root = resource_index;
				root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
				root.indirect_search_iterations = 0u;
			}
			return true;
		}
		if (selector == nullptr) {
			uint32_t key_count = 0;
			uint32_t first_key = 0;
			if (!EvaluateIndirectCount(program, indirect, runtime, key_count)) return false;
			if (!indirect.selector_first.IsEmpty() && !WalkedValue(program, indirect.selector_first, first_key))
				return false;
			const auto first_offset = indirect.indexed
			    ? uint64_t {indirect.table_offset} + indirect.table_immediate
			    : scalar_buffer_offset(indirect.table_offset);
			if (indirect.table_stride == 0u || key_count > MaxIndirectDescriptorProbes ||
			    (indirect.selector_first.IsEmpty() && key_count != 0u &&
			         first_offset + uint64_t {key_count - 1u} * indirect.table_stride + descriptor_bytes >
			             UINT32_MAX + 1ull)) {
				return false;
			}
			keys.resize(key_count);
			std::iota(keys.begin(), keys.end(), first_key);
			if (!keys.empty() && keys.back() < keys.front())
				std::rotate(keys.begin(), keys.begin() + (UINT32_MAX - first_key + 1ull), keys.end());
			if (indirect.workgroup_shift != 0u) {
				for (auto& key: keys)
					key = static_cast<uint32_t>(uint64_t {key} * indirect.workgroup_multiplier >>
					                            indirect.workgroup_shift);
				keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
			}
		} else {
			if (!indirect.selector_mask.IsEmpty() && table_value.dword_count != 2u) return false;
			if (!selector_keys->resolved) {
				if (!ResolveSelectorKeys(program, indirect, material_value, runtime, keys)) return false;
				selector_keys->resolved = true;
			}
		}
		if (byte_keys) {
			byte_offsets.clear();
			byte_offsets.reserve(keys.size());
			for (const auto key: keys) {
				const auto indexed_offset = uint64_t {key * indirect.table_stride + indirect.table_offset};
				const auto offset = table_value.dword_count == 4u
				    ? scalar_buffer_offset(indexed_offset)
				    : (indexed_offset & ~uint64_t {3}) + (indirect.table_immediate & ~3u);
				byte_offsets.push_back(offset <= UINT32_MAX ? static_cast<uint32_t>(offset) : UINT32_MAX);
			}
			std::ranges::sort(byte_offsets);
			byte_offsets.erase(std::unique(byte_offsets.begin(), byte_offsets.end()), byte_offsets.end());
		}
	}

	const auto mapping_offset = snapshot.flattened_srt.size();
	const auto selected_keys = byte_keys ? std::span<const uint32_t>(byte_offsets)
	                                    : std::span<const uint32_t>(keys);
	const auto key_count = sources.empty() ? selected_keys.size() : sources.size();
	if (fixed_keys != 0u && key_count > fixed_keys) {
		t_fixed_form_overflow = true;
		return false;
	}
	const bool stable_layout = g_stable_indirect_layouts.load(std::memory_order_relaxed);
	const auto key_capacity  = fixed_keys != 0u ? size_t {fixed_keys} : !stable_layout ? key_count : std::max<size_t>(
	    program.stage == ShaderType::Compute ? g_compute_indirect_keys.load(std::memory_order_relaxed)
	                                         : MinIndirectMappingCapacity,
	    std::bit_ceil(key_count));
	snapshot.flattened_srt.resize(mapping_offset + 1u + key_capacity * 2u);
	snapshot.flattened_srt[mapping_offset] = static_cast<uint32_t>(key_count);
	for (uint32_t entry = 0; entry < key_count; ++entry) {
		const auto key = sources.empty() ? selected_keys[entry] : entry;
		uint64_t table_offset = 0;
		DescriptorValue candidate;
		candidate.dword_count = dword_count;
		if (sources.empty()) {
			const auto indexed_offset = uint64_t {key * indirect.table_stride + indirect.table_offset};
			table_offset = byte_keys ? key
			    : table_value.dword_count == 4u ? scalar_buffer_offset(indexed_offset)
			                                  : (indexed_offset & ~uint64_t {3}) +
			                                        (indirect.table_immediate & ~3u);
			if (!(byte_keys && key == UINT32_MAX) && table_offset <= UINT32_MAX &&
			    !ReadScalarTable(table_base, table_size, table_offset, runtime,
			                     std::span(candidate.dwords).first(read_dwords))) {
				return read_failed("table descriptor read", key, 0u, table_base, table_offset, descriptor_bytes);
			}
		} else if (!WalkedDescriptor(program, sources[entry], candidate)) {
			return false;
		}
		if (!normalize(candidate))
			return normalization_failed(table_offset, key, indirect.table_stride, "key");
		uint32_t ordinal = 0;
		if (entry == 0 && !byte_keys) {
			descriptors[resource_index] = candidate;
		} else {
			ordinal = intern_candidate(candidate);
		}
		snapshot.flattened_srt[mapping_offset + 1u + entry * 2u] = key;
		snapshot.flattened_srt[mapping_offset + 2u + entry * 2u] = ordinal;
	}
	if (fixed_keys != 0u) {
		const auto children = descriptors.size() - children_begin;
		if (children > fixed_children) {
			t_fixed_form_overflow = true;
			return false;
		}
		auto child          = root_resource;
		child.indirect_root = resource_index;
		for (auto padded = children; padded < fixed_children; ++padded) {
			descriptors.push_back(descriptors[resource_index]);
			specializations.push_back(child);
		}
		auto& root                      = specializations[resource_index];
		root.indirect_root              = resource_index;
		root.indirect_mapping_offset    = static_cast<uint32_t>(mapping_offset);
		root.indirect_search_iterations = std::bit_width(key_capacity);
	} else if (descriptors.size() == children_begin) {
		snapshot.flattened_srt.resize(mapping_offset);
	} else {
#if defined(ANYPS5_KYTY)
		if ((std::is_same_v<Specialization, ResourceSpecialization::Image> ||
		     std::is_same_v<Specialization, ResourceSpecialization::Buffer>) && stable_layout) {
#else
		if (std::is_same_v<Specialization, ResourceSpecialization::Image> && stable_layout) {
#endif
			const auto children = descriptors.size() - children_begin;
			const auto total    = std::max<size_t>(
                program.stage == ShaderType::Compute
                    ? g_compute_indirect_images.load(std::memory_order_relaxed)
                    : 1u,
                std::bit_ceil(children + 1u));
			for (auto padded = children;
			     padded + 1u < total; ++padded) {
				descriptors.push_back(descriptors.back());
				specializations.push_back(specializations.back());
			}
		}
		auto& root                      = specializations[resource_index];
		root.indirect_root              = resource_index;
		root.indirect_mapping_offset = static_cast<uint32_t>(mapping_offset);
		root.indirect_search_iterations = std::bit_width(key_capacity);
	}
	return true;
}

bool TableExemplar(const ImageResource& root, const DescriptorValue& descriptor, bool float_only) {
	if (NullImageDescriptor(descriptor) || DescriptorIsCube(descriptor) != root.cube) {
		return false;
	}
	const auto format = static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	const auto numeric_class = Prospero::SampledTextureNumericClass(format);
	return DescriptorDimension(descriptor, root.dimension) == root.dimension &&
	       numeric_class != Prospero::TextureNumericClass::Unsupported &&
	       (!float_only || numeric_class == Prospero::TextureNumericClass::Float) &&
	       ImageConversionFormat(format) == Prospero::BufferFormat::kInvalid &&
	       !Prospero::IsFmaskTextureFormat(format);
}

class TableSlotIndex {
public:
	void Reset(const uint32_t* words, size_t entries) {
		const auto capacity = std::bit_ceil(std::max<size_t>(entries * 2u, 16u));
		if (m_cells.size() < capacity) {
			m_cells.resize(capacity);
		}
		std::fill_n(m_cells.begin(), capacity, Cell {});
		m_mask  = capacity - 1u;
		m_words = words;
	}
	std::pair<uint32_t, bool> TryEmplace(uint32_t entry, uint32_t slot, uint32_t key_words) {
		const auto* key = m_words + static_cast<size_t>(entry) * 8u;
		uint64_t    h   = 0x9e3779b97f4a7c15ull;
		for (uint32_t i = 0; i < key_words; i += 2u) {
			uint64_t lane = (uint64_t {key[i + 1u]} << 32u) | key[i];
			h             = (h ^ lane) * 0xff51afd7ed558ccdull;
			h ^= h >> 32u;
		}
		for (auto at = static_cast<size_t>(h) & m_mask;; at = (at + 1u) & m_mask) {
			auto& cell = m_cells[at];
			if (cell.entry_plus_one == 0u) {
				cell = {.entry_plus_one = entry + 1u, .slot = slot};
				return {slot, true};
			}
			if (std::memcmp(m_words + static_cast<size_t>(cell.entry_plus_one - 1u) * 8u, key,
			                key_words * sizeof(uint32_t)) == 0) {
				return {cell.slot, false};
			}
		}
	}

private:
	struct Cell {
		uint32_t entry_plus_one = 0;
		uint32_t slot           = 0;
	};
	std::vector<Cell> m_cells;
	size_t            m_mask  = 0;
	const uint32_t*   m_words = nullptr;
};

uint32_t ImageTableCapacity(size_t slots) {
	return std::bit_ceil(std::max<uint32_t>(static_cast<uint32_t>(slots), 256u));
}

bool ImageTableEntries(const ShaderBufferResource& table, const DescriptorSource::IndirectDescriptor& indirect,
                       uint64_t& entries) {
	const auto size = table.GetSize();
	entries         = std::min<uint64_t>(size > indirect.table_offset ? (size - indirect.table_offset) / 32u : 0u,
	                                     uint64_t {indirect.table_mask >> 5u} + 1u);
	if (entries <= ImageTableEntryLimit) return true;
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> reported;
	std::lock_guard                     lock(mutex);
	if (reported.insert(table.Base48()).second) {
		SpecializationFail(fmt::format("image table {:#x} has {} entries, more than the {} the image heap holds",
		                               table.Base48(), entries, ImageTableEntryLimit));
	}
	return false;
}

bool MaterializeImageTable(const ResourcePlan& program,
                           const DescriptorSource::IndirectDescriptor& indirect,
                           const DescriptorValue& table_value, uint32_t image_index,
                           const SrtRuntime& runtime, ResourceSnapshot& snapshot,
                           ResourceSpecialization& specialization,
                           const std::vector<ImageTableSnapshotPtr>& previous,
                           std::vector<uint32_t>& mapping_offsets) {
	ShaderBufferResource table;
	if (table_value.dword_count != 4u || !DecodeBufferDescriptor(table_value, table) ||
	    (indirect.table_offset & 31u) != 0u) {
		return false;
	}
	const auto base       = table.Base48();
	const auto size       = table.GetSize();
	const auto entry_mask = indirect.table_mask >> 5u;
	uint64_t   entries    = 0;
	if (!ImageTableEntries(table, indirect, entries)) return false;
	const auto& root = program.info.images[image_index];
	const auto same_table = [&](const ImageTableSnapshotPtr& candidate) {
		return candidate && candidate->Matches(base, size, indirect.table_offset, entry_mask, root.r128);
	};
	auto found = std::ranges::find_if(snapshot.image_tables, same_table);
	if (found == snapshot.image_tables.end()) {
		static thread_local std::vector<uint32_t> words;
		words.resize(static_cast<size_t>(entries) * 8u);
		if (!words.empty() && !ReadScalarTable(base, size, indirect.table_offset, runtime, words)) {
			return false;
		}
		const auto unchanged = [&](const ImageTableSnapshotPtr& old) {
			return same_table(old) && !old->slots.empty() && old->raw == words;
		};
		static thread_local std::array<ImageTableSnapshotPtr, 4> built;
		static thread_local uint32_t built_next = 0;
		ImageTableSnapshotPtr selected;
		if (const auto old = std::ranges::find_if(previous, unchanged); old != previous.end()) {
			selected = *old;
		} else if (const auto cached = std::ranges::find_if(built, unchanged); cached != built.end()) {
			selected = *cached;
		} else {
			ImageTableSnapshot next {.base = base, .size = size, .offset = indirect.table_offset,
			                         .entry_mask = entry_mask, .r128 = root.r128};
			static std::atomic<uint64_t> next_slots_id {0};
			next.slots_id = ++next_slots_id;
			next.raw.swap(words);
			next.slots.push_back(DescriptorValue {.dword_count = 8u});
			next.mapping.assign(static_cast<size_t>(entries) + 1u, 0u);
			next.mapping[0] = static_cast<uint32_t>(entries);
			static thread_local TableSlotIndex flat_slot_of;
			flat_slot_of.Reset(next.raw.data(), static_cast<size_t>(entries));
			const uint32_t key_words = root.r128 ? 4u : 8u;
			for (uint32_t entry = 0; entry < entries; entry++) {
				DescriptorValue candidate {.dword_count = 8u};
				std::copy_n(next.raw.begin() + entry * 8u, key_words, candidate.dwords.begin());
				if (NullImageDescriptor(candidate) || !ValidImageDescriptor(candidate, root.r128)) {
					continue;
				}
				const auto new_slot = static_cast<uint32_t>(next.slots.size());
				uint32_t   slot     = new_slot;
				bool       inserted = false;
				std::tie(slot, inserted) = flat_slot_of.TryEmplace(entry, new_slot, key_words);
				if (inserted) {
					next.slots.push_back(candidate);
				}
				next.mapping[entry + 1u] = slot;
			}
			next.raw.shrink_to_fit();
			next.slots.shrink_to_fit();
			selected = std::make_shared<const ImageTableSnapshot>(std::move(next));
			built[built_next++ % built.size()] = selected;
		}
		snapshot.image_tables.push_back(std::move(selected));
		auto& flattened = snapshot.flattened_srt;
		const auto offset = flattened.size();
		mapping_offsets.push_back(static_cast<uint32_t>(offset));
		const auto& mapping = snapshot.image_tables.back()->mapping;
		const auto stored_words = g_stable_indirect_layouts.load(std::memory_order_relaxed)
		                              ? Common::AlignUp(mapping.size(), StableSrtWords)
		                              : mapping.size();
		const auto end = offset + stored_words;
		if (stored_words != mapping.size() && end > flattened.capacity()) {
			flattened.reserve(std::max(end, offset * 2u));
		}
		flattened.insert(flattened.end(), mapping.begin(), mapping.end());
		if (stored_words != mapping.size()) {
			flattened.resize(end, 0u);
		}
		found = snapshot.image_tables.end() - 1;
	}
	const auto& slots = (*found)->slots;
	const auto table_index     = static_cast<uint32_t>(found - snapshot.image_tables.begin());
	auto&      image           = specialization.images[image_index];
	image.table                = table_index;
	image.table_capacity       = ImageTableCapacity(slots.size());
	image.table_mapping_offset = mapping_offsets[table_index];
	image.table_entry_mask     = entry_mask;
	const auto& table_snapshot = **found;
	struct Exemplar {
		uint64_t                                slots_id = 0;
		std::weak_ptr<const ImageTableSnapshot>  snapshot;
		Decoder::ImageDimension                 dimension = Decoder::ImageDimension::Unknown;
		bool                                    cube = false;
		uint32_t                                slot = UINT32_MAX;
	};
	static thread_local std::array<Exemplar, 8> exemplars;
	static thread_local unsigned next_exemplar = 0;
	const bool remember = table_snapshot.slots_id != 0 && slots.size() >= 32;
	if (remember) {
		for (const auto& example: exemplars) {
			if (example.slots_id != table_snapshot.slots_id || example.dimension != root.dimension ||
			    example.cube != root.cube || example.snapshot.lock().get() != &table_snapshot) {
				continue;
			}
			snapshot.images[image_index] =
			    example.slot == UINT32_MAX ? DescriptorValue {.dword_count = 8u} : slots[example.slot];
			return true;
		}
	}
	uint32_t slot = UINT32_MAX;
	for (const bool float_only: {true, false}) {
		const auto exemplar = std::ranges::find_if(slots, [&](const DescriptorValue& value) {
			return TableExemplar(root, value, float_only);
		});
		if (exemplar != slots.end()) {
			slot = static_cast<uint32_t>(exemplar - slots.begin());
			break;
		}
	}
	snapshot.images[image_index] = slot == UINT32_MAX ? DescriptorValue {.dword_count = 8u} : slots[slot];
	if (remember) {
		exemplars[next_exemplar++ % exemplars.size()] =
		    {table_snapshot.slots_id, *found, root.dimension, root.cube, slot};
	}

	return true;
}

bool SamplerSkipsDegamma(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                         uint32_t image_index) {
	const auto& image = program.info.images[image_index];
	if (image.paired_view != ImageResource::NoIndirectImage) return image.skip_degamma;
	return std::ranges::any_of(program.info.sampled_pairs, [&](const auto& pair) {
		return pair.image == image_index && pair.sampler < snapshot.samplers.size() &&
		       (snapshot.samplers[pair.sampler].dwords[0] >> 31u) != 0u;
	});
}

#if defined(ANYPS5_KYTY)
bool AcquireImageTableHeap(const ResourcePlan& program, const DescriptorSource::IndirectDescriptor& indirect,
                           const DescriptorValue& table_value, uint32_t image_index, const SrtRuntime& runtime,
                           ResourceSnapshot& snapshot, const ImageTableSnapshot* captured, ImageHeapView& view,
                           DescriptorValue& exemplar, bool placeholder = false) {
	const auto&          root = program.info.images[image_index];
	ShaderBufferResource table;
	if (root.resource_class != ImageResourceClass::Sampled ||
	    root.mip_mode == ImageMipMode::Dynamic ||
	    table_value.dword_count != 4u ||
	    !DecodeBufferDescriptor(table_value, table) || (indirect.table_offset & 31u) != 0u) {
		return false;
	}
	const auto base    = table.Base48();
	const auto size    = table.GetSize();
	uint64_t   entries = 0;
	if (!ImageTableEntries(table, indirect, entries)) return false;
	view     = {};
	exemplar = {.dword_count = 8u};
	if (entries == 0u) {
		if (!placeholder) return false;
		return runtime.image_heap == nullptr || runtime.image_heap->NullSlots(view);
	}
	const auto profile = ImageTableHeapProfile(root, SamplerSkipsDegamma(program, snapshot, image_index));
	if (captured != nullptr) {
		if (runtime.image_heap == nullptr ||
		    !captured->Matches(base, size, indirect.table_offset, indirect.table_mask >> 5u, root.r128))
			return false;
		const auto found = std::ranges::find_if(captured->slots, [&](const auto& value) {
			return ImageTableSlotCompatible(profile, value) && ImageTableHeapExemplar(profile, value);
		});
		if (found == captured->slots.end() ||
		    !runtime.image_heap->AcquireList({.owner = &program, .resource = image_index, .root = &profile,
		                                      .values = {}, .table = captured}, view)) return false;
		exemplar = *found;
		snapshot.specialization_reads.emplace_back(base, size);
	} else if (runtime.image_heap != nullptr) {
		if (!runtime.image_heap->Acquire({.base  = base,
		                                  .size  = size,
		                                  .step  = 32u,
		                                  .first = indirect.table_offset,
		                                  .count = entries,
		                                  .root  = &profile,
		                                  .table = true},
		                                 view) ||
		    (view.kinds.empty() ? !placeholder
		                        : view.kinds.size() != 1u || !ImageTableHeapExemplar(profile, view.kinds[0]))) {
			return false;
		}
		snapshot.specialization_reads.emplace_back(base, size);
		if (!view.kinds.empty()) exemplar = view.kinds[0];
	} else {
		static thread_local std::vector<uint32_t> words;
		words.resize(static_cast<size_t>(entries) * 8u);
		if (!ReadScalarTable(base, size, indirect.table_offset, runtime, words)) {
			return false;
		}
		bool found = false;
		for (size_t entry = 0; !found && entry < entries; ++entry) {
			std::copy_n(words.begin() + static_cast<std::ptrdiff_t>(entry * 8u), root.r128 ? 4u : 8u,
			            exemplar.dwords.begin());
			found = ImageTableSlotCompatible(profile, exemplar) && ImageTableHeapExemplar(profile, exemplar);
		}
		if (!found) {
			if (!placeholder) return false;
			exemplar = {.dword_count = 8u};
		}
		view.slot_count = static_cast<uint32_t>((size & ~uint64_t {3}) / 4u);
	}
	return true;
}

bool MaterializeImageTableHeap(const ResourcePlan& program,
                               const DescriptorSource::IndirectDescriptor& indirect,
                               const DescriptorValue& table_value, uint32_t image_index,
                               const SrtRuntime& runtime, ResourceSnapshot& snapshot,
                               ResourceSpecialization& specialization,
                               const ImageTableSnapshot* captured = nullptr) {
	ImageHeapView   view;
	DescriptorValue exemplar;
	if (!AcquireImageTableHeap(program, indirect, table_value, image_index, runtime, snapshot, captured, view,
	                           exemplar))
		return false;
	auto heap_root                      = specialization.images[image_index];
	heap_root.indirect_root             = image_index;
	heap_root.indirect_mapping_offset   = static_cast<uint32_t>(snapshot.flattened_srt.size());
	heap_root.heap                      = true;
	specialization.images[image_index]  = heap_root;
	snapshot.images[image_index]        = {.dword_count = 8u};
	snapshot.flattened_srt.insert(snapshot.flattened_srt.end(),
	                              {view.slot_count, static_cast<uint32_t>(view.slots),
	                               static_cast<uint32_t>(view.slots >> 32u)});
	snapshot.images.push_back(exemplar);
	specialization.images.push_back(heap_root);
	return true;
}
#endif

}

bool ImageTableSlotCompatible(const ImageResource& root, const DescriptorValue& descriptor) {
	if (NullImageDescriptor(descriptor) || !ValidImageDescriptor(descriptor, root.r128) ||
	    DescriptorIsCube(descriptor) != root.cube) {
		return false;
	}
	const auto format = static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
	const auto dimension = DescriptorDimension(descriptor, root.dimension);
	const auto is_2d     = [](Decoder::ImageDimension value) {
		return value == Decoder::ImageDimension::Dim2D ||
		       value == Decoder::ImageDimension::Dim2DArray;
	};
	return (dimension == root.dimension || (is_2d(dimension) && is_2d(root.dimension))) &&
	       Prospero::SampledTextureNumericClass(format) == root.numeric_class &&
	       ImageConversionFormat(format) == root.conversion_format &&
	       !Prospero::IsFmaskTextureFormat(format);
}

struct SamplerPlan {
	struct Binding {
		uint32_t     source;
		SamplerClass type;
	};
	std::vector<std::array<uint32_t, 3>> mapping;
	std::vector<Binding>                bindings;
};

template <typename T, typename Keep>
void CompactImages(std::vector<T>& images, Keep&& keep) {
	size_t count = 0;
	for (size_t index = 0; index < images.size(); ++index) {
		if (!keep(index)) continue;
		if (count != index) images[count] = std::move(images[index]);
		++count;
	}
	images.resize(count);
}

struct ImageRemap {
	explicit ImageRemap(const ResourceSpecialization& specialization)
	    : indices(specialization.images.size()),
	      source_count(static_cast<uint32_t>(specialization.images.size())) {
		for (uint32_t index = 0; index < source_count; index++) {
			indices[index] = specialization.images[index].fmask ? UINT32_MAX : count++;
		}
	}

	uint32_t operator[](uint32_t index) const {
		EXIT_IF(index >= source_count);
		return indices[index];
	}

	template <typename T>
	void Apply(std::vector<T>& images) const {
		EXIT_IF(images.size() != source_count);
		if (count == source_count) {
			return;
		}
		CompactImages(images, [&](size_t index) { return indices[index] != UINT32_MAX; });
	}

private:
	std::vector<uint32_t> indices;
	uint32_t                                    source_count;
	uint32_t                                    count = 0;
};

static bool MemoryImageCandidates(const ResourcePlan& program, const ImageResource& base) {
	const auto* source = Source(program, base.source);
	return source != nullptr && source->indirect_descriptor.has_value() &&
	       source->indirect_descriptor->sources.empty();
}

static auto CandidateOrder(const ResourceSpecialization::Image& image) {
	return std::tuple(image.numeric_class, image.dimension, image.mip_count, image.conversion_format, image.shader_swizzle,
	                  image.srgb_decode, image.cube, image.skip_degamma, image.fmask, image.heap, image.indirect_mapping_offset,
	                  image.indirect_search_iterations, image.table, image.table_capacity, image.table_mapping_offset,
	                  image.table_entry_mask);
}

static bool DenseCandidates(const std::vector<ResourceSpecialization::Image>& images, uint32_t root,
                            std::vector<uint32_t>& slots) {
	if (!DenseRoot(images[root], root)) return false;
	slots.clear();
	for (uint32_t index = 0; index < images.size(); ++index) {
		if (index != root && images[index].indirect_root == root) slots.push_back(index);
	}
	return slots.size() > 1u;
}

static void TakeCandidateClass(ResourceSpecialization::Image& root, const ResourceSpecialization::Image& kind) {
	root.numeric_class     = kind.numeric_class;
	root.dimension         = kind.dimension;
	root.mip_count         = kind.mip_count;
	root.conversion_format = kind.conversion_format;
	root.shader_swizzle    = kind.shader_swizzle;
	root.cube              = kind.cube;
}

static void ReadTableMappingsAtRunTime(ResourceSpecialization& shape, ResourceSnapshot* snapshot) {
	uint32_t slot = 0;
	for (auto& image: shape.images) {
		if (image.fmask) continue;
		if (image.table_capacity != 0 && image.table_mapping_offset != RuntimeTableMapping) {
			if (snapshot != nullptr) {
				if (snapshot->graphics_image_banks.size() <= slot) snapshot->graphics_image_banks.resize(slot + 1);
				snapshot->graphics_image_banks[slot] = image.table_mapping_offset;
			}
			image.table_mapping_offset = RuntimeTableMapping;
		}
		++slot;
	}
}

void NormalizeComputeTableMappings(ResourceSpecialization& shape, ResourceSnapshot* snapshot) {
	ReadTableMappingsAtRunTime(shape, snapshot);
}

void OrderDenseCandidates(ResourceSpecialization& specialization) {
	auto&                                      images = specialization.images;
	std::vector<uint32_t>                      slots;
	std::vector<ResourceSpecialization::Image> ordered;
	for (uint32_t root = 0; root < images.size(); ++root) {
		if (!DenseCandidates(images, root, slots)) continue;
		ordered.clear();
		for (const auto slot: slots) ordered.push_back(images[slot]);
		std::ranges::stable_sort(ordered, {}, CandidateOrder);
		if (ordered.front() == ordered.back()) continue;
		size_t most = 0;
		size_t run  = 0;
		for (size_t begin = 0; begin < ordered.size();) {
			size_t end = begin + 1u;
			while (end < ordered.size() && ordered[end] == ordered[begin]) ++end;
			if (end - begin > run) {
				run  = end - begin;
				most = begin;
			}
			begin = end;
		}
		TakeCandidateClass(images[root], ordered[most]);
		for (size_t at = 0; at < slots.size(); ++at) images[slots[at]] = ordered[at];
	}
}

static bool PlacePreparedCandidates(ResourceSnapshot& snapshot, ResourceSpecialization& shape,
                                    uint32_t root, std::span<const uint32_t> slots,
                                    std::span<uint32_t> entries) {
	const auto target = t_slot_views;
	if (target.size() != shape.images.size() || !DenseRoot(target[root], root)) return false;
	if (std::ranges::all_of(slots, [&](uint32_t slot) { return shape.images[slot] == target[slot]; })) return false;
	std::map<decltype(CandidateOrder(target[root])), std::vector<uint32_t>> available;
	for (uint32_t ordinal = slots.size(); ordinal != 0; --ordinal) {
		const auto& view = target[slots[ordinal - 1u]];
		if (view.indirect_root != root) return false;
		available[CandidateOrder(view)].push_back(ordinal);
	}
	std::vector<uint32_t> remap(slots.size() + 1u);
	for (const auto ordinal: entries) {
		if (ordinal > slots.size()) return false;
		if (ordinal != 0) remap[ordinal] = UINT32_MAX;
	}
	std::vector<DescriptorValue> values(slots.size(), {.dword_count = 8u});
	for (uint32_t i = 0; i < slots.size(); ++i) {
		if (remap[i + 1u] == 0) continue;
		const auto& value = snapshot.images[slots[i]];
		if (NullImageDescriptor(value)) continue;
		auto& free = available[CandidateOrder(shape.images[slots[i]])];
		if (free.empty()) return false;
		remap[i + 1u] = free.back();
		values[free.back() - 1u] = value;
		free.pop_back();
	}
	auto remaining = available.begin();
	for (uint32_t i = 1; i < remap.size(); ++i) {
		if (remap[i] != UINT32_MAX) continue;
		while (remaining != available.end() && remaining->second.empty()) ++remaining;
		if (remaining == available.end()) return false;
		remap[i] = remaining->second.back();
		remaining->second.pop_back();
	}
	for (size_t i = 0; i < slots.size(); ++i) {
		shape.images[slots[i]] = target[slots[i]];
		snapshot.images[slots[i]] = values[i];
	}
	if (NullImageDescriptor(snapshot.images[root])) TakeCandidateClass(shape.images[root], target[root]);
	for (auto& ordinal: entries) ordinal = remap[ordinal];
	return true;
}

static void OrderDenseCandidates(ResourceSnapshot& snapshot, ResourceSpecialization& specialization) {
	auto& images = specialization.images;
	auto& flat   = snapshot.flattened_srt;
	if (snapshot.images.size() != images.size()) return;
	constexpr uint32_t                         Empty = UINT32_MAX;
	std::vector<uint32_t>                      slots, kind_of, order, cursor, remap;
	std::vector<ResourceSpecialization::Image> kinds, ordered;
	std::vector<DescriptorValue>               values;
	for (uint32_t root = 0; root < images.size(); ++root) {
		if (!DenseCandidates(images, root, slots)) continue;
		const size_t mapping = images[root].indirect_mapping_offset;
		if (mapping >= flat.size() || flat[mapping] > flat.size() - mapping - 1u) continue;
		const auto entries = std::span(flat).subspan(mapping + 1u, flat[mapping]);
		uint32_t   used    = 0;
		for (const auto ordinal: entries) used = std::max(used, ordinal);
		if (used == 0u || used > slots.size()) continue;
		const auto padded = [&] {
			for (size_t at = used; at < slots.size(); ++at) {
				if (!(images[slots[at]] == images[slots[used - 1u]])) return false;
			}
			return true;
		};
		if (!padded()) continue;
		kinds.clear();
		cursor.clear();
		kind_of.assign(used, Empty);
		bool empty = NullImageDescriptor(snapshot.images[root]);
		for (uint32_t child = 0; child < used; ++child) {
			if (NullImageDescriptor(snapshot.images[slots[child]])) {
				empty = true;
				continue;
			}
			const auto& image = images[slots[child]];
			uint32_t    kind  = 0;
			while (kind < kinds.size() && !(kinds[kind] == image)) ++kind;
			if (kind == kinds.size()) {
				kinds.push_back(image);
				cursor.push_back(0u);
			}
			kind_of[child] = kind;
			++cursor[kind];
		}
		if (kinds.size() < 2u) {
			if (!t_slot_views.empty()) PlacePreparedCandidates(snapshot, specialization, root, slots, entries);
			continue;
		}
		order.resize(kinds.size());
		std::iota(order.begin(), order.end(), 0u);
		std::ranges::sort(order, {}, [&](uint32_t kind) { return CandidateOrder(kinds[kind]); });
		uint32_t most = order.front();
		for (const auto kind: order) {
			if (cursor[kind] > cursor[most]) most = kind;
		}
		if (empty) {
			for (uint32_t child = 0; child < used; ++child) {
				if (kind_of[child] != Empty) continue;
				kind_of[child] = most;
				++cursor[most];
			}
			TakeCandidateClass(images[root], kinds[most]);
		}
		const auto padding = static_cast<uint32_t>(slots.size() - used);
		uint32_t   next    = 0;
		for (const auto kind: order) {
			const auto count = cursor[kind];
			cursor[kind]     = next;
			next += count + (kind == most ? padding : 0u);
		}
		ordered.assign(slots.size(), {});
		values.assign(slots.size(), {});
		remap.assign(used + 1u, 0u);
		for (uint32_t child = 0; child < used; ++child) {
			const auto at     = cursor[kind_of[child]]++;
			ordered[at]       = kinds[kind_of[child]];
			values[at]        = snapshot.images[slots[child]];
			remap[child + 1u] = at + 1u;
		}
		for (uint32_t pad = 0; pad < padding; ++pad) {
			const auto at = cursor[most] + pad;
			ordered[at]   = ordered[at - 1u];
			values[at]    = values[at - 1u];
		}
		for (size_t at = 0; at < slots.size(); ++at) {
			images[slots[at]]          = ordered[at];
			snapshot.images[slots[at]] = values[at];
		}
		for (auto& ordinal: entries) ordinal = remap[ordinal];
		if (!t_slot_views.empty()) PlacePreparedCandidates(snapshot, specialization, root, slots, entries);
	}
}

static bool BuildResourceSpecialization(const ResourcePlan& program, ResourceSnapshot& snapshot,
                                        ResourceSpecialization& specialization,
                                        std::span<const uint8_t> fixed_images = {}) {
	const auto fixed_image = [&](size_t index) { return index < fixed_images.size() && fixed_images[index] != 0u; };
	for (uint32_t i = 0; i < specialization.images.size(); i++) {
		if (fixed_image(i)) continue;
		const auto& descriptor = snapshot.images[i];
		auto&       image      = specialization.images[i];
		const auto  base_index = i < program.info.images.size() ? i : image.indirect_root;
		if (base_index >= program.info.images.size()) {
			return SpecializationFail(fmt::format("image resource {} has an invalid root", i));
		}
		const auto& base = program.info.images[base_index];
		if (base.resource_class == ImageResourceClass::None ||
		    (base.atomic && base.resource_class != ImageResourceClass::Storage)) {
			return SpecializationFail(fmt::format("image resource {} has an invalid class", i));
		}
		image.mip_count = ReadsMipCountAtRunTime(program, base_index) ? ImageBankMipViews : ImageMipCount(base, descriptor);
		if (NullImageDescriptor(descriptor)) {
			image.numeric_class = base.atomic ? Prospero::TextureNumericClass::Uint
			                                  : Prospero::TextureNumericClass::Float;
			if (image.dimension == Decoder::ImageDimension::Unknown) {
				image.dimension = Decoder::ImageDimension::Dim2D;
				image.cube      = false;
			}
			continue;
		}
		const auto descriptor_dimension = DescriptorDimension(descriptor, base.dimension);
		if (descriptor_dimension == Decoder::ImageDimension::Unknown) {
			return SpecializationFail(fmt::format(
			    "image descriptor {} has unsupported type {}: {:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    i, (descriptor.dwords[3] >> 28u) & 0xfu, descriptor.dwords[0], descriptor.dwords[1],
			    descriptor.dwords[2], descriptor.dwords[3], descriptor.dwords[4],
			    descriptor.dwords[5], descriptor.dwords[6], descriptor.dwords[7]));
		}
		image.dimension = descriptor_dimension;
		image.cube      = DescriptorIsCube(descriptor);
		const auto format =
		    static_cast<Prospero::BufferFormat>((descriptor.dwords[1] >> 20u) & 0x1ffu);
		const bool narrow_atomic = base.atomic && !base.atomic64 && format == Prospero::BufferFormat::k8UInt;
		enum class ImageUse { Atomic, Storage, Sampled };
		const auto unsupported_format = [&](ImageUse use) {
			static constexpr std::array kinds = {"atomic", "storage", "sampled"};
			static std::atomic_flag reported[kinds.size()][1u << 9u] {};
			const auto kind = static_cast<size_t>(use);
			if (reported[kind][static_cast<uint32_t>(format)].test_and_set(std::memory_order_relaxed))
				return false;
			auto message = fmt::format(
			    "{} image descriptor {} uses unsupported format {}: root={} source={} "
			    "first_use_pc={:#x} r128={} words={:08x},{:08x},{:08x},{:08x},"
			    "{:08x},{:08x},{:08x},{:08x}",
			    kinds[kind], i, static_cast<uint32_t>(format), base_index, base.source, base.first_use_pc,
			    base.r128, descriptor.dwords[0], descriptor.dwords[1], descriptor.dwords[2],
			    descriptor.dwords[3], descriptor.dwords[4], descriptor.dwords[5],
			    descriptor.dwords[6], descriptor.dwords[7]);
			const auto* source = Source(program, base.source);
			if (i >= program.info.images.size() && source != nullptr &&
			    source->indirect_descriptor &&
			    IsBoundedDescriptorTable(program, *source->indirect_descriptor) &&
			    !specialization.images[base_index].heap &&
			    specialization.images[base_index].indirect_search_iterations == 0u &&
			    !source->indirect_descriptor->pointer_table) {
				const auto& indirect = *source->indirect_descriptor;
				const size_t mapping = specialization.images[base_index].indirect_mapping_offset;
				const auto& flat = snapshot.flattened_srt;
				if (mapping < flat.size() && flat[mapping] <= flat.size() - mapping - 1u) {
					uint32_t ordinal = 0;
					for (size_t child = program.info.images.size(); child <= i; ++child)
						ordinal += specialization.images[child].indirect_root == base_index;
					uint32_t matches = 0;
					uint64_t first_offset = 0;
					for (uint32_t probe = 0; probe < flat[mapping]; ++probe) {
						if (flat[mapping + 1u + probe] != ordinal) continue;
						if (matches++ == 0u) first_offset = uint64_t {probe} * 4u;
					}
					message += fmt::format(" table_source={} ordinal={} dense_matches={}",
					                       indirect.table_source, ordinal, matches);
					if (matches != 0u)
						message += fmt::format(" first_candidate_offset={:#x}", first_offset);
				}
			}
			return SpecializationFail(message);
		};
		if (base.atomic && !narrow_atomic && !Prospero::IsSupportedAtomicImageFormat(format, base.atomic64)) {
			return unsupported_format(ImageUse::Atomic);
		}
		const bool storage      = base.resource_class == ImageResourceClass::Storage;
		image.fmask             = Prospero::IsFmaskTextureFormat(format);
		if (image.fmask) {
			if (storage || base.depth_compare ||
			    image.indirect_root != ImageResource::NoIndirectImage ||
			    std::ranges::any_of(program.info.sampled_pairs,
			                        [&](const auto& pair) { return pair.image == i; })) {
				return SpecializationFail("FMASK requires a direct image load");
			}
		}
		const bool depth_bits =
		    !image.heap && !storage && base.unfiltered_access_only && format == Prospero::BufferFormat::k16UInt &&
		    static_cast<Prospero::TileMode>((descriptor.dwords[3] >> 20u) & 0x1fu) ==
		        Prospero::TileMode::kDepth;
		image.conversion_format =
		    image.heap ? Prospero::BufferFormat::kInvalid : (depth_bits ? format : ImageConversionFormat(format));
		image.skip_degamma = ((base.paired_view != ImageResource::NoIndirectImage && image.table_capacity != 0u) ||
		                      (!image.heap && Prospero::IsSrgbFormat(format))) &&
		                     SamplerSkipsDegamma(program, snapshot, base_index);
		if (!storage && !base.depth_compare && !image.skip_degamma &&
		    image.indirect_root == ImageResource::NoIndirectImage &&
		    (format == Prospero::BufferFormat::k8Srgb || format == Prospero::BufferFormat::k8_8Srgb)) {
			image.srgb_decode = format;
		}
		if (!image.heap && (storage || image.conversion_format != Prospero::BufferFormat::kInvalid)) {
			image.shader_swizzle = DescriptorImageSwizzle(descriptor);
		}
		const auto raw_sint_format = RawSignedStorageFormat(base, format);
		const bool raw_sint_storage = raw_sint_format != Prospero::BufferFormat::kInvalid;
		if (raw_sint_storage && raw_sint_format != Prospero::BufferFormat::k32UInt)
			image.conversion_format = format;
		if (storage && image.conversion_format == Prospero::BufferFormat::kInvalid) {
			image.shader_swizzle = CanonicalStorageSwizzle(image.shader_swizzle, format);
		}
		image.numeric_class = Prospero::SampledTextureNumericClass(
		    depth_bits ? Prospero::BufferFormat::k16UNorm : Prospero::RemapTextureFormat(format));
		if (!storage && format == Prospero::BufferFormat::k11_11_10UNorm) {
			if (image.indirect_root != ImageResource::NoIndirectImage || image.table_capacity != 0u) {
				return SpecializationFail("packed UNorm sampling requires a direct image");
			}
			if (std::ranges::any_of(program.info.sampled_pairs,
			                       [&](const auto& pair) { return pair.image == i; }) &&
			    !ValidatePackedUnormSampling(program, snapshot, i)) return false;
		}
		if (storage) {
			if (!base.atomic &&
			    ((!raw_sint_storage && image.numeric_class == Prospero::TextureNumericClass::Sint) ||
			     image.numeric_class == Prospero::TextureNumericClass::Unsupported)) {
				return unsupported_format(ImageUse::Storage);
			}
			if (raw_sint_storage || base.atomic) {
				image.numeric_class = Prospero::TextureNumericClass::Uint;
			}
			if (narrow_atomic) {
				image.conversion_format = format;
			}
		} else if (image.numeric_class == Prospero::TextureNumericClass::Unsupported ||
		           (base.depth_compare &&
		            image.numeric_class != Prospero::TextureNumericClass::Float)) {
			return unsupported_format(ImageUse::Sampled);
		}
	}
	for (uint32_t root_index = 0; root_index < specialization.images.size(); root_index++) {
		auto& root = specialization.images[root_index];
		if (root.indirect_root != root_index || fixed_image(root_index)) {
			continue;
		}
		const auto key_count = root.indirect_mapping_offset < snapshot.flattened_srt.size()
		                           ? snapshot.flattened_srt[root.indirect_mapping_offset]
		                           : 0u;
		size_t mapping_words = 3u;
		if (!root.heap)
			mapping_words = 1u + size_t {key_count} * (root.indirect_search_iterations == 0u ? 1u : 2u);
		if (key_count == 0u ||
		    root.indirect_mapping_offset + mapping_words > snapshot.flattened_srt.size()) {
			return SpecializationFail("indirect image specialization has an invalid key mapping");
		}
		uint32_t exemplar       = ImageResource::NoIndirectImage;
		uint32_t resource_count = 0;
		for (uint32_t resource = 0; resource < specialization.images.size(); resource++) {
			if (specialization.images[resource].indirect_root != root_index) {
				continue;
			}
			resource_count++;
			if (exemplar == ImageResource::NoIndirectImage &&
			    !NullImageDescriptor(snapshot.images[resource])) {
				exemplar = resource;
			}
		}
		if (resource_count < 2u || exemplar == ImageResource::NoIndirectImage) {
			return SpecializationFail("indirect image specialization has no typed candidate");
		}
		const auto& image_class = specialization.images[exemplar];
		const auto& base = program.info.images[root_index];
		const bool null_strays = MemoryImageCandidates(program, base) && base.sample_access_only &&
		                         image_class.dimension == base.dimension;
		const auto coordinates = [](Decoder::ImageDimension dimension) {
			switch (dimension) {
				case Decoder::ImageDimension::Dim1D: return 1u;
				case Decoder::ImageDimension::Dim1DArray:
				case Decoder::ImageDimension::Dim2D:
				case Decoder::ImageDimension::Dim2DMsaa: return 2u;
				case Decoder::ImageDimension::Dim3D:
				case Decoder::ImageDimension::Dim2DArray:
				case Decoder::ImageDimension::Dim2DMsaaArray: return 3u;
				default: return 0u;
			}
		};
		const bool storage_swizzle = base.unfiltered_access_only &&
		    base.resource_class == ImageResourceClass::Storage;
		const auto is_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim2D ||
			       dimension == Decoder::ImageDimension::Dim2DArray;
		};
		const auto is_1d_or_2d = [](Decoder::ImageDimension dimension) {
			return dimension == Decoder::ImageDimension::Dim1D ||
			       dimension == Decoder::ImageDimension::Dim2D;
		};
		const auto leading = [&](Decoder::ImageDimension dimension, const DescriptorValue& value) {
			const bool sliced =
			    static_cast<Prospero::ImageType>((value.dwords[3] >> 28u) & 0xfu) ==
			        Prospero::ImageType::kColor2DArray &&
			    (value.dwords[4] & 0x1fffu) != ((value.dwords[4] >> 16u) & 0x1fffu);
			return !sliced &&
			       (dimension == Decoder::ImageDimension::Dim2D || dimension == base.dimension);
		};
		const bool leading_coordinates = (base.dimension == Decoder::ImageDimension::Dim2D ||
		                                  base.dimension == Decoder::ImageDimension::Dim3D) &&
		    leading(image_class.dimension, snapshot.images[exemplar]) &&
		    std::ranges::none_of(program.memory_info, [&](const MemoryInfo& memory) {
			    return memory.kind == ResourceKind::Image && memory.resource == root_index &&
			           (memory.image_has_mip || (memory.image_sample_flags &
			               (Decoder::ImageSampleFlagLod | Decoder::ImageSampleFlagDerivative |
			                Decoder::ImageSampleFlagLodClamp)) != 0u);
		    });
		for (uint32_t candidate = 0; candidate < specialization.images.size(); candidate++) {
			auto& image = specialization.images[candidate];
			if (image.indirect_root != root_index) {
				continue;
			}
			const auto null_candidate = [&] {
				image.numeric_class     = image_class.numeric_class;
				image.dimension         = image_class.dimension;
				image.mip_count         = image_class.mip_count;
				image.conversion_format = image_class.conversion_format;
				image.shader_swizzle    = image_class.shader_swizzle;
				image.cube              = image_class.cube;
			};
			if (NullImageDescriptor(snapshot.images[candidate])) {
				null_candidate();
			}
			const bool same_coordinates = image.dimension == image_class.dimension &&
			                              image.cube == image_class.cube;
			const bool unfiltered_coordinates = base.unfiltered_access_only &&
			    base.dimension == Decoder::ImageDimension::Dim2D &&
			    !image.cube && !image_class.cube && is_1d_or_2d(image.dimension) &&
			    is_1d_or_2d(image_class.dimension);
			const bool prefix_coordinates =
			    leading_coordinates && leading(image.dimension, snapshot.images[candidate]);
			const bool other_coordinates =
			    !same_coordinates && !(is_2d(image.dimension) && is_2d(image_class.dimension)) &&
			    !unfiltered_coordinates && !prefix_coordinates;
			if (other_coordinates && null_strays && !image.cube && coordinates(image.dimension) != 0u &&
			    coordinates(image.dimension) < coordinates(base.dimension)) {
				snapshot.images[candidate].dwords.fill(0u);
				null_candidate();
			} else if (other_coordinates ||
			           image.conversion_format != image_class.conversion_format ||
			           (!storage_swizzle && image.shader_swizzle != image_class.shader_swizzle)) {
				return SpecializationFail(
				    fmt::format("indirect image table at pc 0x{:08x} has incompatible candidates",
				                program.info.images[root_index].first_use_pc));
			}
		}
	}
	OrderDenseCandidates(snapshot, specialization);
	if (program.stage == ShaderType::Compute && !snapshot.image_tables.empty()) {
		NormalizeComputeTableMappings(specialization, &snapshot);
	}
	CompactImages(snapshot.images, [&](size_t index) { return !specialization.images[index].fmask; });
	return true;
}

bool BuildSamplerPlan(const ShaderInfo& base, SamplerPlan& plan) {
	plan.mapping.resize(base.samplers.size());
	plan.bindings.resize(base.samplers.size());
	std::vector<uint8_t> usage(base.samplers.size());
	for (const auto& pair: base.sampled_pairs) {
		if (pair.image >= base.images.size() || pair.sampler >= base.samplers.size()) {
			return false;
		}
		usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[pair.image]));
		for (const auto candidate: base.images[pair.image].indirect_resources) {
			if (candidate >= base.images.size()) return false;
			usage[pair.sampler] |= 1u << static_cast<uint32_t>(ClassifySampler(base.images[candidate]));
		}
		for (const auto candidate: base.samplers[pair.sampler].indirect_resources) {
			if (candidate >= base.samplers.size()) return false;
			usage[candidate] |= usage[pair.sampler];
		}
	}
	for (uint32_t index = 0; index < base.samplers.size(); index++) {
		auto& mapping = plan.mapping[index];
		mapping.fill(UINT32_MAX);
		const auto classes = usage[index] == 0u ? 1u : usage[index];
		bool       first   = true;
		for (uint32_t type = 0; type < mapping.size(); type++) {
			if ((classes & (1u << type)) == 0u) continue;
			const auto target = first ? index : static_cast<uint32_t>(plan.bindings.size());
			if (!first) plan.bindings.emplace_back();
			mapping[type]         = target;
			plan.bindings[target] = {index, static_cast<SamplerClass>(type)};
			first                = false;
		}
	}
	return true;
}

namespace {

template <typename Key>
class PtrSet {
public:
	bool Insert(Key key) {
		if ((m_count + 1u) * 2u > Capacity()) Grow();
		const auto mask  = Capacity() - 1u;
		auto*      slots = Data();
		for (auto slot = Hash(key) & mask;; slot = (slot + 1u) & mask) {
			if (slots[slot] == nullptr) {
				slots[slot] = key;
				++m_count;
				return true;
			}
			if (slots[slot] == key) return false;
		}
	}

private:
	static size_t Hash(Key key) {
		auto hash = (reinterpret_cast<uintptr_t>(key) >> 4u) * 0x9e3779b97f4a7c15ull;
		hash ^= hash >> 32u;
		return static_cast<size_t>(hash);
	}

	[[nodiscard]] Key* Data() {
		return m_overflow.empty() ? m_inline.data() : m_overflow.data();
	}

	[[nodiscard]] size_t Capacity() const {
		return m_overflow.empty() ? m_inline.size() : m_overflow.size();
	}

	void Grow() {
		const size_t     old_cap = Capacity();
		const size_t     new_cap = old_cap * 2u;
		std::vector<Key> next(new_cap, nullptr);
		const size_t     mask = new_cap - 1u;
		const Key*       old  = Data();
		for (size_t i = 0; i < old_cap; ++i) {
			if (old[i] == nullptr) continue;
			for (auto slot = Hash(old[i]) & mask;; slot = (slot + 1u) & mask) {
				if (next[slot] == nullptr) {
					next[slot] = old[i];
					break;
				}
			}
		}
		m_overflow = std::move(next);
	}

	std::array<Key, 64> m_inline {};
	std::vector<Key>    m_overflow;
	size_t              m_count = 0u;
};

template <typename Key, typename Mapped>
class PtrMap {
public:
	struct Slot {
		Key    key = nullptr;
		Mapped value {};
	};

	void Reserve(size_t expected) {
		if (expected * 2u <= Capacity()) return;
		size_t cap = Capacity();
		while (cap < expected * 2u) cap *= 2u;
		Rehash(cap);
	}

	bool Insert(Key key, const Mapped& value) {
		if ((m_count + 1u) * 2u > Capacity()) Rehash(Capacity() * 2u);
		const auto mask  = Capacity() - 1u;
		auto*      slots = Data();
		for (auto slot = Hash(key) & mask;; slot = (slot + 1u) & mask) {
			if (slots[slot].key == nullptr) {
				slots[slot].key   = key;
				slots[slot].value = value;
				++m_count;
				return true;
			}
			if (slots[slot].key == key) return false;
		}
	}

	std::pair<Slot*, bool> TryEmplace(Key key) {
		if ((m_count + 1u) * 2u > Capacity()) Rehash(Capacity() * 2u);
		const auto mask  = Capacity() - 1u;
		auto*      slots = Data();
		for (auto slot = Hash(key) & mask;; slot = (slot + 1u) & mask) {
			if (slots[slot].key == nullptr) {
				slots[slot].key = key;
				++m_count;
				return {&slots[slot], true};
			}
			if (slots[slot].key == key) return {&slots[slot], false};
		}
	}

	[[nodiscard]] const Mapped* Find(Key key) const {
		if (key == nullptr) return nullptr;
		const auto  mask  = Capacity() - 1u;
		const auto* slots = Data();
		for (auto slot = Hash(key) & mask;; slot = (slot + 1u) & mask) {
			if (slots[slot].key == nullptr) return nullptr;
			if (slots[slot].key == key) return &slots[slot].value;
		}
	}

	Mapped& FindExisting(Key key) {
		const auto mask  = Capacity() - 1u;
		auto*      slots = Data();
		for (auto slot = Hash(key) & mask;; slot = (slot + 1u) & mask) {
			if (slots[slot].key == key) return slots[slot].value;
		}
	}

private:
	static size_t Hash(Key key) {
		auto hash = (reinterpret_cast<uintptr_t>(key) >> 4u) * 0x9e3779b97f4a7c15ull;
		hash ^= hash >> 32u;
		return static_cast<size_t>(hash);
	}

	[[nodiscard]] Slot* Data() {
		return m_overflow.empty() ? m_inline.data() : m_overflow.data();
	}

	[[nodiscard]] const Slot* Data() const {
		return m_overflow.empty() ? m_inline.data() : m_overflow.data();
	}

	[[nodiscard]] size_t Capacity() const {
		return m_overflow.empty() ? m_inline.size() : m_overflow.size();
	}

	void Rehash(size_t new_cap) {
		const size_t      old_cap = Capacity();
		std::vector<Slot> next(new_cap);
		const size_t      mask = new_cap - 1u;
		const Slot*       old  = Data();
		for (size_t i = 0; i < old_cap; ++i) {
			if (old[i].key == nullptr) continue;
			for (auto slot = Hash(old[i].key) & mask;; slot = (slot + 1u) & mask) {
				if (next[slot].key == nullptr) {
					next[slot] = old[i];
					break;
				}
			}
		}
		m_overflow = std::move(next);
	}

	std::array<Slot, 64> m_inline {};
	std::vector<Slot>    m_overflow;
	size_t               m_count = 0u;
};

}

template <typename Predicate>
static std::vector<ResourceBlock> ResourceControlFlow(const Program& program,
                                                      const PtrMap<const Block*, uint32_t>& indices,
                                                      const Predicate& predicate) {
	std::vector<ResourceBlock> blocks(program.blocks.size());
	for (uint32_t i = 0; i < blocks.size(); i++) {
		auto&                 block      = blocks[i];
		const auto&           info       = *program.blocks[i];
		const auto&           terminator = info.terminator;
		const std::array      targets {terminator.true_block, terminator.false_block};
		std::span<Block* const> successors;
		switch (terminator.kind) {
			case CFG::TerminatorKind::Branch: successors = std::span(targets).first(1); break;
			case CFG::TerminatorKind::ConditionalBranch:
				successors      = targets;
				block.condition = info.condition;
				break;
			case CFG::TerminatorKind::IndirectBranch: successors = info.ImmSuccessors(); break;
			case CFG::TerminatorKind::Return: break;
			default: return {};
		}
		for (const auto successor: successors) {
			const auto* found = indices.Find(successor);
			if (found == nullptr) {
				return {};
			}
			block.successors.push_back(*found);
		}
		for (const auto& inst: *program.blocks[i]) {
			const auto op = inst.GetOpcode();
			if (op == ValueOpcode::ReadConst) {
				block.srt_reads.push_back(inst.Arg(1).Resolve().U32());
				continue;
			}
			const auto buffer = BufferAccessOf(op);
			const auto image  = ImageOpcodeInfoOf(op);
			if (buffer == BufferAccess::None && image.access == ImageAccess::None) {
				continue;
			}
			const auto& memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			if (memory.planning_only || memory.kind == ResourceKind::IndirectBuffer) {
				continue;
			}
			if (buffer != BufferAccess::None) {
				block.sources.push_back(program.info.buffers.at(memory.resource).source);
			} else {
				block.sources.push_back(program.info.images.at(memory.resource).source);
				block.images.push_back(memory.resource);
				if (image.needs_sampler) {
					block.sources.push_back(program.info.samplers.at(memory.sampler).source);
				}
			}
		}
		for (auto* list: {&block.sources, &block.images}) {
			if (list->size() > 1u) {
				std::ranges::sort(*list);
				list->erase(std::unique(list->begin(), list->end()), list->end());
			}
		}
	}
	for (auto& block: blocks) block.condition = predicate(block.condition);
	if (std::ranges::none_of(
	        blocks, [](const ResourceBlock& block) { return !block.condition.IsEmpty(); })) {
		return {};
	}
	return blocks;
}

static bool IsFullDispatchPredicate(Value value, uint32_t depth = 0) {
	value = value.Resolve();
	if (value == Value(true)) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth > 32) return false;
	if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return IsFullDispatchPredicate(inst->Arg(0), depth + 1) &&
		       IsFullDispatchPredicate(inst->Arg(1), depth + 1);
	}
	if (inst->GetOpcode() != ValueOpcode::ULessThan32) return false;
	const auto* global = inst->Arg(0).Resolve().TryInstruction();
	const auto* extent = inst->Arg(1).Resolve().TryInstruction();
	if (global == nullptr || global->GetOpcode() != ValueOpcode::GetBuiltin ||
	    global->Arg(0).Resolve() != Value(static_cast<uint32_t>(StageInputKind::GlobalInvocationId)) ||
	    extent == nullptr || extent->GetOpcode() != ValueOpcode::GetDispatchThreadExtent)
		return false;
	const auto axis = global->Arg(1).Resolve();
	return axis.IsImmediate() && axis.U32() < 3 && extent->Arg(0).Resolve() == axis;
}

static std::optional<std::array<uint64_t, 3>> FillIndex(Value value, uint32_t axis, Value guard) {
	return AffineIndex<3>(value, [&](Value at) { return ResolveActiveU32(at, guard); },
	    [&](Value at) -> std::optional<size_t> {
		    const auto* inst = at.TryInstruction();
		    if (inst == nullptr || inst->GetOpcode() != ValueOpcode::GetBuiltin ||
		        inst->Arg(1) != Value(axis)) return {};
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId))) return 1u;
		    if (inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::WorkgroupId))) return 2u;
		    return {};
	    });
}

static UniformFillPlan AnalyzeUniformFill(const Program& program) {
	if (program.stage != ShaderType::Compute || program.blocks.empty() ||
	    !program.info.samplers.empty()) {
		return {};
	}
	const auto single_block = [&](const Block* single) -> const Inst* {
		const Inst* found = nullptr;
		for (const auto& inst: *single) {
			if (AddressOpcodeInfoOf(inst.GetOpcode()).access != AddressAccess::None) return nullptr;
			if (!inst.MayHaveSideEffects()) continue;
			if (found != nullptr || (BufferAccessOf(inst.GetOpcode()) != BufferAccess::Write &&
			                         inst.GetOpcode() != ValueOpcode::ImageWrite)) {
				return nullptr;
			}
			found = &inst;
		}
		return found;
	};
	const Inst* store = nullptr;
	if (program.blocks.size() == 1u) {
		const auto* entry = program.blocks.front();
		if (entry == nullptr || entry->terminator.kind != CFG::TerminatorKind::Return) return {};
		store = single_block(entry);
	} else {
		std::unordered_set<const Block*> visited;
		const auto*                      block = program.blocks.front();
		for (;;) {
			if (block == nullptr || !visited.insert(block).second) return {};
			for (const auto& inst: *block) {
				if (AddressOpcodeInfoOf(inst.GetOpcode()).access != AddressAccess::None) return {};
				if (!inst.MayHaveSideEffects()) continue;
				if (store != nullptr || (BufferAccessOf(inst.GetOpcode()) != BufferAccess::Write &&
				                         inst.GetOpcode() != ValueOpcode::ImageWrite))
					return {};
				store = &inst;
			}
			const auto& term = block->terminator;
			if (term.kind == CFG::TerminatorKind::Return) break;
			if (term.kind != CFG::TerminatorKind::Branch) return {};
			block = term.true_block;
		}
		if (visited.size() != program.blocks.size()) return {};
	}
	if (store == nullptr) return {};
	for (const auto& buffer: program.info.buffers) {
		if (buffer.read && (!buffer.scalar || buffer.written)) return {};
	}
	const auto& memory = program.memory_info.at(store->Flags<MemoryFlags>().index);
	UniformFillPlan result;
	result.fill.resource = memory.resource;
	Value data;
	Value guard(true);
	if (store->GetOpcode() == ValueOpcode::ImageWrite) {
		if (program.info.images.size() != 1 || memory.dmask != 1 || memory.data_bits != 32 ||
		    memory.image_has_mip || memory.image_sample_flags != 0 || memory.image_r128 ||
		    memory.image_dimension != Decoder::ImageDimension::Dim2DArray ||
		    store->Arg(3).Resolve() != Value(true)) return {};
		const auto& image = program.info.images[memory.resource];
		if (image.read || image.atomic || image.mip_mode != ImageMipMode::None) return {};
		const auto* address = store->Arg(1).ResolveInstruction();
		if (address == nullptr || address->GetOpcode() != ValueOpcode::MakeImageAddress) return {};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const auto index = FillIndex(address->Arg(axis), axis, guard);
			if (!index || (*index)[0] != 0) return {};
			if (axis < 2) {
				if ((*index)[1] != 1 || (*index)[2] == 0) return {};
			} else if ((*index)[1] != 0 || (*index)[2] != 1) {
				return {};
			}
			result.fill.group_stride[axis] = static_cast<uint32_t>((*index)[2]);
		}
		const auto* values = store->Arg(2).ResolveInstruction();
		if (values == nullptr || values->GetOpcode() != ValueOpcode::CompositeConstructU32x4)
			return {};
		result.fill.kind  = UniformFillKind::Image;
		result.fill.words = 1;
		data = values->Arg(0);
	} else {
		if (!program.info.images.empty()) return {};
		const auto           op = store->GetOpcode();
		constexpr std::array stores {ValueOpcode::StoreBufferU32, ValueOpcode::StoreBufferU32x2,
		                             ValueOpcode::StoreBufferU32x3, ValueOpcode::StoreBufferU32x4};
		const auto           store_op = std::ranges::find(stores, op);
		if (store_op == stores.end() || store->Arg(2).Resolve() != Value(0u) ||
		    store->Arg(3).Resolve() != Value(0u))
			return {};
		guard = store->Arg(5).Resolve();
		if (!IsFullDispatchPredicate(guard)) return {};
		if (!memory.formatted || memory.typed || !memory.idxen || memory.offen || memory.offset != 0 ||
		    memory.data_bits != 32 ||
		    memory.data_dwords != static_cast<uint32_t>(store_op - stores.begin() + 1))
			return {};
		const auto address = FillIndex(store->Arg(1), 0, guard);
		if (!address || (*address)[0] != 0 || (*address)[1] != 1 || (*address)[2] == 0) return {};
		result.fill.kind = UniformFillKind::Buffer;
		result.fill.group_stride[0] = static_cast<uint32_t>((*address)[2]);
		result.fill.words = memory.data_dwords;
		data = store->Arg(4);
	}
	data = ResolveActiveU32(data, guard);
	const auto*          vector = data.TryInstruction();
	constexpr std::array composites {ValueOpcode::CompositeConstructU32x2,
	                                 ValueOpcode::CompositeConstructU32x3,
	                                 ValueOpcode::CompositeConstructU32x4};
	if (result.fill.words > 1 &&
	    (vector == nullptr || vector->GetOpcode() != composites[result.fill.words - 2]))
		return {};
	for (uint32_t i = 0; i < result.fill.words; ++i) {
		const auto word = ResolveActiveU32(result.fill.words == 1 ? data : vector->Arg(i), guard);
		if (word.GetType() != Type::U32 ||
		    !ValidateRuntimeValue(program, word, RuntimeValueType::Integer))
			return {};
		result.values[i] = word;
	}
	return result;
}

static bool DerivePlanState(ResourcePlan& plan, bool defer_walker = false) {
	for (const auto group: plan.selector_groups) {
		if (group == plan.selector_keys.size()) plan.selector_keys.emplace_back();
		if (group != UINT32_MAX && group >= plan.selector_keys.size()) return false;
	}
	if (plan.srt_plan_complete && plan.resource_tracking_complete) {
		if (defer_walker) {
			DeferSrtWalker(plan);
		} else {
			CompileSrtWalker(plan);
		}
	}
	return true;
}

static void FindBufferSpecializationUses(const Program& program, ResourcePlan& plan) {
	const auto& buffers = program.info.buffers;
	plan.buffer_vector_access.assign(buffers.size(), 0u);
	plan.buffer_feeds_descriptors.assign(buffers.size(), 0u);
	for (uint32_t index = 0; index < buffers.size(); ++index) {
		if (buffers[index].indirect_root != BufferResource::NoIndirectBuffer ||
		    !buffers[index].indirect_resources.empty()) {
			plan.buffer_vector_access[index] = plan.buffer_feeds_descriptors[index] = 1u;
		}
	}
	for (const auto& memory: program.memory_info) {
		if (!memory.planning_only && memory.resource < buffers.size() &&
		    (memory.kind == ResourceKind::Buffer || memory.kind == ResourceKind::IndirectBuffer)) {
			plan.buffer_vector_access[memory.resource] = 1u;
		}
	}
	PtrSet<const Inst*>      visited;
	std::vector<const Inst*> pending;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			const auto opcode = inst.GetOpcode();
			if (opcode == ValueOpcode::GetBufferResource || opcode == ValueOpcode::GetImageResource ||
			    opcode == ValueOpcode::GetSamplerResource) {
				if (visited.Insert(&inst)) pending.push_back(&inst);
			}
		}
	}
	while (!pending.empty()) {
		const auto* inst = pending.back();
		pending.pop_back();
		if (inst->GetOpcode() == ValueOpcode::ReadConstBuffer) {
			const auto& memory = program.memory_info.at(inst->Flags<MemoryFlags>().index);
			if (memory.kind == ResourceKind::ScalarBuffer && !memory.planning_only &&
			    memory.resource < buffers.size()) {
				plan.buffer_feeds_descriptors[memory.resource] = 1u;
			}
		}
		for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
			if (const auto* source = inst->Arg(arg).Resolve().TryInstruction();
			    source != nullptr && visited.Insert(source)) {
				pending.push_back(source);
			}
		}
	}
}

ResourcePlan ExtractResourcePlan(const Program& program) {
	RuntimeValueValidator validator(program);
	ResourcePlan plan;
	plan.stage                      = program.stage;
	plan.shader_hash                = program.shader_hash;
	plan.user_data_base             = program.user_data_base;
	plan.user_data_count            = program.user_data_count;
	plan.info                       = program.info;
	plan.memory_info                = program.memory_info;
	plan.source_reads               = program.source_reads;
	plan.srt_plan_complete          = program.srt_plan_complete;
	plan.resource_tracking_complete = program.resource_tracking_complete;
	FindBufferSpecializationUses(program, plan);

	PtrMap<const Inst*, Inst*> cloned;
	struct ValueCloner {
		const Program&              program;
		ResourcePlan&               plan;
		RuntimeValueValidator&      validator;
		PtrMap<const Inst*, Inst*>& cloned;

		Value operator()(Value value) const {
			value              = value.Resolve();
			const auto* source = value.TryInstruction();
			if (source == nullptr) {
				return value;
			}
			const auto op = source->GetOpcode();
			if (op == ValueOpcode::ReadConst) {
				const auto slot = source->Arg(1).Resolve();
				EXIT_IF(!slot.IsImmediate() || slot.GetType() != Type::U32 ||
				        slot.U32() >= program.srt_reads.size());
				return (*this)(program.srt_reads[slot.U32()].value);
			}
			if (op == ValueOpcode::ReadFirstLane && validator.Validate(source->Arg(0))) {
				return (*this)(source->Arg(0));
			}
			if (op == ValueOpcode::Phi) {
				const auto invariant = ResolveInvariantPhi(program, value);
				if (!invariant.IsEmpty() && invariant != value) {
					return (*this)(invariant);
				}
			}
			if (const auto* found = cloned.Find(source); found != nullptr) {
				return Value(*found);
			}
			if (op == ValueOpcode::LoadBufferU32) plan.capture_specialization_reads = true;
			auto& target = plan.value_storage.emplace_back(op, source->Flags<uint64_t>());
			if (op == ValueOpcode::LoadAddressU32 || op == ValueOpcode::ReadConstBuffer ||
			    op == ValueOpcode::LoadBufferU32) {
				target.SetFlags(MemoryFlags {.index = source->Flags<MemoryFlags>().index});
			}
			cloned.Insert(source, &target);
			if (op == ValueOpcode::Phi) {
				for (size_t index = 0; index < source->NumArgs(); index++) {
					target.AddPhiOperand(nullptr, (*this)(source->Arg(index)));
				}
			} else {
				for (size_t index = 0; index < source->NumArgs(); index++) {
					target.SetArg(index, (*this)(source->Arg(index)));
				}
			}
			return Value(&target);
		}
	};
	const ValueCloner Clone {program, plan, validator, cloned};

	bool capture_indirect_reads = false;
	plan.descriptor_sources.reserve(program.descriptor_sources.size());
	for (const auto& source: program.descriptor_sources) {
		auto& target          = plan.descriptor_sources.emplace_back();
		target.dword_count    = source.dword_count;
		target.indirect_descriptor = source.indirect_descriptor;
		if (target.indirect_descriptor.has_value()) {
			capture_indirect_reads = true;
			target.indirect_descriptor->key_count = Clone(target.indirect_descriptor->key_count);
			target.indirect_descriptor->selector_first =
			    Clone(target.indirect_descriptor->selector_first);
			target.indirect_descriptor->selector_mask =
			    Clone(target.indirect_descriptor->selector_mask);
			target.indirect_descriptor->selector_byte_bias = Clone(target.indirect_descriptor->selector_byte_bias);
		}
		for (uint32_t dword = 0; dword < source.dword_count; dword++) {
			target.dwords[dword] = Clone(source.dwords[dword]);
		}
	}
	std::vector<uint32_t> group_sources;
	plan.selector_groups.resize(plan.descriptor_sources.size(), UINT32_MAX);
	for (uint32_t source = 0; source < plan.descriptor_sources.size(); ++source) {
		const auto& descriptor = program.descriptor_sources[source].indirect_descriptor;
		if (!descriptor || !descriptor->selector) continue;
		const auto& a = *descriptor;
		uint32_t group = 0;
		for (; group < group_sources.size(); ++group) {
			const auto& b = *program.descriptor_sources[group_sources[group]].indirect_descriptor;
			if (EquivalentSelectorDomain(program, a, b)) break;
		}
		if (group == group_sources.size()) group_sources.push_back(source);
		plan.selector_groups[source] = group;
	}
	plan.srt_reads.reserve(program.srt_reads.size());
	for (const auto& read: program.srt_reads) {
		plan.srt_reads.push_back({Clone(read.value), read.flat_offset});
	}
	bool capture_control_reads = false;
	bool uniform_control = false;
	const auto control_value_count = plan.value_storage.size();
	const bool needs_control_flow = !program.has_address_writes &&
	                                (program.blocks.size() > 1u ||
	                                 (!program.blocks.empty() &&
	                                  program.blocks[0]->terminator.kind != CFG::TerminatorKind::Return));
	if (needs_control_flow) {
		struct ControlValue {
			Value value;
			bool  complete = false;
		};
		PtrMap<const Block*, uint32_t> block_indices;
		bool                           valid_blocks = true;
		block_indices.Reserve(program.blocks.size());
		for (uint32_t i = 0; i < program.blocks.size(); i++) {
			if (!block_indices.Insert(program.blocks[i], i)) {
				valid_blocks = false;
				break;
			}
		}
		if (valid_blocks) {
			PtrMap<const Inst*, ControlValue> predicates;
			struct PredicateCloner {
				const Program&                        program;
				ResourcePlan&                         plan;
				RuntimeValueValidator&                validator;
				const ValueCloner&                    clone_value;
				const PtrMap<const Block*, uint32_t>& block_indices;
				PtrMap<const Inst*, ControlValue>&    predicates;
				bool&                                 uniform_control;
				bool&                                 capture_control_reads;

				Value operator()(Value value) const {
					value = value.Resolve();
					if (value.IsEmpty()) return {};
					const auto* inst = value.TryInstruction();
					if (inst == nullptr) {
						uniform_control |= value.GetType() == Type::U1;
						return validator.Validate(value, RuntimeValueType::Integer) ? value : Value {};
					}
					const auto [slot, inserted] = predicates.TryEmplace(inst);
					if (!inserted) {
						if (slot->value.complete || !slot->value.value.IsEmpty()) return slot->value.value;
						if (value.GetType() != Type::U1 && value.GetType() != Type::U32) return {};
						auto& undef = plan.value_storage.emplace_back(
						    value.GetType() == Type::U1 ? ValueOpcode::UndefU1 : ValueOpcode::UndefU32);
						return slot->value.value = Value(&undef);
					}
					const auto opaque = [&]() -> Value {
						if (value.GetType() != Type::U1 && value.GetType() != Type::U32) return {};
						auto& undef = plan.value_storage.emplace_back(
						    value.GetType() == Type::U1 ? ValueOpcode::UndefU1 : ValueOpcode::UndefU32);
						return predicates.FindExisting(inst).value = Value(&undef);
					};
					const auto finish = [&](Value projected) {
						auto& entry    = predicates.FindExisting(inst);
						entry.complete = true;
						return entry.value = projected;
					};
					if (validator.Validate(value, RuntimeValueType::Integer)) {
						uniform_control = true;
						if (!capture_control_reads &&
						    !validator.Validate(value, RuntimeValueType::ImmutableInteger)) {
							capture_control_reads = true;
						}
						return finish(clone_value(value));
					}
					const auto op = inst->GetOpcode();
					if (op == ValueOpcode::ConditionRef) return finish((*this)(inst->Arg(0)));
					if (op == ValueOpcode::Phi) {
						if (inst->Parent() == nullptr || inst->Parent()->terminator.loop_header ||
						    inst->NumPhiBlocks() != inst->NumArgs() || inst->NumArgs() == 0u ||
						    (value.GetType() != Type::U1 && value.GetType() != Type::U32)) return finish(opaque());
						std::vector<uint32_t> predecessors;
						predecessors.reserve(inst->NumArgs());
						for (size_t index = 0; index < inst->NumArgs(); ++index) {
							const auto* predecessor = block_indices.Find(inst->PhiBlock(index));
							if (predecessor == nullptr) return finish(opaque());
							predecessors.push_back(*predecessor);
						}
						auto& node = plan.value_storage.emplace_back(op, inst->Flags<uint64_t>());
						plan.control_phi_predecessors.emplace(&node, std::move(predecessors));
						for (size_t index = 0; index < inst->NumArgs(); ++index)
							node.AddPhiOperand(nullptr, (*this)(inst->Arg(index)));
						return finish(Value(&node));
					}
					if (op != ValueOpcode::LogicalAnd && op != ValueOpcode::LogicalOr &&
					    op != ValueOpcode::LogicalNot && op != ValueOpcode::IEqual32 &&
					    op != ValueOpcode::INotEqual32 && op != ValueOpcode::ULessThan32 &&
					    op != ValueOpcode::ULessThanEqual32 &&
					    op != ValueOpcode::SelectU1 && op != ValueOpcode::SelectU32) return finish(opaque());
					auto& node = plan.value_storage.emplace_back(op);
					for (size_t index = 0; index < inst->NumArgs(); ++index)
						node.SetArg(index, (*this)(inst->Arg(index)));
					return finish(Value(&node));
				}
			};
			const PredicateCloner ClonePredicate {
			    program,    plan,          validator,       Clone,                 block_indices,
			    predicates, uniform_control, capture_control_reads};
			plan.control_flow = ResourceControlFlow(program, block_indices, ClonePredicate);
			if (!uniform_control) {
				plan.control_flow.clear();
				plan.control_phi_predecessors.clear();
				auto first = std::next(plan.value_storage.begin(), control_value_count);
				for (auto it = first; it != plan.value_storage.end(); ++it) it->Invalidate();
				plan.value_storage.erase(first, plan.value_storage.end());
			}
		}
	}
	plan.uniform_fill = program.uniform_fill.fill.kind != UniformFillKind::None
	    ? program.uniform_fill : AnalyzeUniformFill(program);
	for (auto& value: plan.uniform_fill.values) value = Clone(value);
	plan.uniform_fill.pattern_size = Clone(plan.uniform_fill.pattern_size);
	plan.uniform_fill.element_count = Clone(plan.uniform_fill.element_count);
	plan.capture_specialization_reads |=
	    capture_indirect_reads || capture_control_reads || !plan.source_reads.empty();
	const bool scalar_plan_reads = std::ranges::all_of(plan.value_storage, [&](const Inst& node) {
		switch (node.GetOpcode()) {
			case ValueOpcode::ReadConstBuffer:
			case ValueOpcode::LoadAddressU32: {
				const auto index = node.Flags<MemoryFlags>().index;
				if (index >= plan.memory_info.size()) return false;
				const auto kind = plan.memory_info[index].kind;
				return kind == ResourceKind::ScalarBuffer || kind == ResourceKind::ScalarAddress;
			}
			case ValueOpcode::LoadAddressU8:
			case ValueOpcode::LoadAddressU16:
			case ValueOpcode::LoadDeviceAddressU32:
			case ValueOpcode::LoadBufferU8:
			case ValueOpcode::LoadBufferU16:
			case ValueOpcode::LoadBufferU32:
			case ValueOpcode::LoadBufferU32x2:
			case ValueOpcode::LoadBufferU32x3:
			case ValueOpcode::LoadBufferU32x4:
			case ValueOpcode::LoadSharedU8:
			case ValueOpcode::LoadSharedU16:
			case ValueOpcode::LoadSharedU32:
			case ValueOpcode::LoadSharedU32x2:
			case ValueOpcode::LoadSharedU32x3:
			case ValueOpcode::LoadSharedU32x4:
			case ValueOpcode::LoadRelativeVgpr: return false;
			default: return true;
		}
	});
	const bool scalar_compute_tables =
	    program.stage == ShaderType::Compute && plan.source_reads.empty() && scalar_plan_reads &&
	    !program.scalar_cache_invalidates &&
	    std::ranges::all_of(plan.descriptor_sources, [](const DescriptorSource& source) {
		    const auto& indirect = source.indirect_descriptor;
		    return !indirect || (indirect->table_scalar && !indirect->selector && !indirect->pointer_table);
	    });
	if ((capture_indirect_reads || !plan.source_reads.empty()) && !scalar_compute_tables)
		plan.resource_tracking_complete &= !program.has_address_writes;
	DerivePlanState(plan);
	return plan;
}

bool ReadsStrideAtRunTime(const ResourcePlan& program, uint32_t index,
                          const ResourceSpecialization::Buffer& buffer) {
	if (index >= program.info.buffers.size() || index >= program.buffer_vector_access.size() ||
	    !program.buffer_vector_access[index] || buffer.zero_stride_oob ||
	    (buffer.packed_stride & (1u << 14u)) != 0u) {
		return false;
	}
	const auto source = program.info.buffers[index].source;
	return source < program.descriptor_sources.size() &&
	       !program.descriptor_sources[source].indirect_descriptor.has_value();
}

void ReadStridesAtRunTime(const ResourcePlan& program, ResourceSpecialization& specialization) {
	for (uint32_t i = 0; i < specialization.buffers.size(); i++) {
		if (ReadsStrideAtRunTime(program, i, specialization.buffers[i])) {
			specialization.buffers[i].packed_stride = RuntimeStrideKey(specialization.buffers[i].packed_stride);
		}
	}
}

constexpr uint32_t GenericSelectedImageKeys   = 8u;
constexpr uint32_t GenericSelectedImageViews  = 4u;
constexpr uint32_t GenericSelectedSamplerKeys = 256u;
constexpr uint32_t GenericSelectedSamplers    = 16u;

static bool GenericSelectedSource(const ResourcePlan& plan, uint32_t index) {
	const auto& indirect = *plan.descriptor_sources[index].indirect_descriptor;
	if (!indirect.selector || indirect.table_array || !indirect.sources.empty() || indirect.pointer_table ||
	    indirect.table_scalar || indirect.workgroup_axis != UINT32_MAX || IsBoundedDescriptorTable(plan, indirect))
		return false;
	bool used = false;
	for (const auto& buffer: plan.info.buffers) {
		if (buffer.source == index) return false;
	}
	for (const auto& image: plan.info.images) {
		if (image.source != index) continue;
		if (image.resource_class != ImageResourceClass::Sampled || image.written || image.atomic) return false;
		used = true;
	}
	for (const auto& sampler: plan.info.samplers) {
		if (sampler.source != index) continue;
		if (sampler.runtime_descriptor) return false;
		used = true;
	}
	return used;
}

static uint32_t RuntimeBufferAddressData(const ShaderBufferResource& descriptor) {
	auto address = descriptor.PackedStride();
	if (descriptor.Stride() == 0u) address &= ~(1u << 14u);
	if (descriptor.OutOfBounds() == 0u) address |= StructuredBufferBounds;
	if (descriptor.OutOfBounds() == 3u || descriptor.NumRecords() == 0u) address |= ExactBufferBounds;
	return address;
}

bool WriteSnapshotWords(const Bindings& layout, std::span<const BufferResource> buffers, const ResourceSnapshot& snapshot,
                        std::span<uint32_t> shader_data) {
	if (layout.stride_count != 0u) {
		for (size_t i = 0; i < buffers.size() && i < snapshot.buffers.size(); ++i) {
			const auto& buffer = buffers[i];
			if (buffer.descriptor_index >= layout.stride_count || !HasRuntimeStride(buffer.packed_stride)) continue;
			ShaderBufferResource descriptor;
			std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
			shader_data[layout.StrideDword() + buffer.descriptor_index] =
			    (buffer.packed_stride & RuntimeBufferAddressing) != 0u
			        ? RuntimeBufferAddressData(descriptor) : RuntimeStrideData(descriptor);
		}
	}
	if (layout.format_count != 0) {
		for (size_t i = 0; i < buffers.size() && i < snapshot.buffers.size(); ++i) {
			const auto& buffer = buffers[i];
			if (buffer.formatted && buffer.descriptor_index < layout.format_count)
				shader_data[layout.FormatDword() + buffer.descriptor_index] = snapshot.buffers[i].dwords[3];
		}
	}
	if (layout.image_bank_count != 0) {
		if (snapshot.graphics_image_banks.size() < layout.image_bank_count) return false;
		std::copy_n(snapshot.graphics_image_banks.begin(), layout.image_bank_count, shader_data.begin() + layout.ImageBankDword());
	}
	return true;
}

uint32_t RuntimeTableRanges(std::span<const ImageResource> images, const ResourceSnapshot& snapshot,
                            std::vector<RuntimeTableRange>& ranges) {
	ranges.clear();
	uint32_t total = 0;
	for (uint32_t root = 0; root < images.size(); ++root) {
		const auto& image = images[root];
		if (image.table_capacity != RuntimeTableCapacity) continue;
		const auto kind  = DescriptorBindingForImage(image);
		const auto known = std::ranges::find_if(ranges, [&](const RuntimeTableRange& range) {
			const auto& other = images[range.root];
			return range.first && range.table == image.table && other.skip_degamma == image.skip_degamma &&
			       DescriptorBindingForImage(other) == kind;
		});
		if (known != ranges.end()) {
			ranges.push_back({.root = root, .table = image.table, .base = known->base, .count = known->count});
			continue;
		}
		const auto slots = image.table < snapshot.image_tables.size() && snapshot.image_tables[image.table]
		                       ? snapshot.image_tables[image.table]->slots.size()
		                       : size_t {0};
		const auto count = static_cast<uint32_t>(std::max<size_t>(1u, slots));
		ranges.push_back({.root = root, .table = image.table, .base = total, .count = count, .first = true});
		total += count;
	}
	return total;
}

static bool GenericHeapSource(const ResourcePlan& plan, uint32_t index, bool selector = false) {
	const auto& source   = plan.descriptor_sources[index];
	const auto& indirect = *source.indirect_descriptor;
	if (!indirect.table_scalar || (indirect.selector && !selector) || indirect.table_array || !indirect.sources.empty() ||
	    indirect.pointer_table || indirect.workgroup_axis != UINT32_MAX || source.dword_count != 8u ||
	    !IsBoundedDescriptorTable(plan, indirect))
		return false;
	bool used = false;
	for (const auto& buffer: plan.info.buffers) {
		if (buffer.source == index) return false;
	}
	for (const auto& sampler: plan.info.samplers) {
		if (sampler.source == index) return false;
	}
	for (const auto& image: plan.info.images) {
		if (image.source != index) continue;
		if (image.resource_class != ImageResourceClass::Sampled || image.written || image.atomic || image.r128 ||
		    image.mip_mode != ImageMipMode::None || image.dimension == Decoder::ImageDimension::Unknown)
			return false;
		used = true;
	}
	return used;
}

std::vector<uint32_t> GenericHeapKinds(const ImageResource& image) {
	std::vector<uint32_t> kinds;
	const uint32_t        faces = image.dimension == Decoder::ImageDimension::Dim2DArray ? 2u : 1u;
	for (const auto numeric: {Prospero::TextureNumericClass::Float, Prospero::TextureNumericClass::Uint,
	                          Prospero::TextureNumericClass::Sint}) {
		if (image.depth_compare && numeric != Prospero::TextureNumericClass::Float) continue;
		for (uint32_t face = 0; face < faces; ++face) kinds.push_back(1u + static_cast<uint32_t>(numeric) * 2u + face);
	}
	return kinds;
}

bool ComputeHeapImage(const ResourcePlan& plan, uint32_t index) {
	if (plan.stage != ShaderType::Compute || index >= plan.info.images.size()) return false;
	const auto& image = plan.info.images[index];
	if (image.resource_class != ImageResourceClass::Sampled || image.written || image.atomic ||
	    image.mip_mode != ImageMipMode::None || image.dimension == Decoder::ImageDimension::Unknown ||
	    image.source >= plan.descriptor_sources.size())
		return false;
	const auto& source = plan.descriptor_sources[image.source];
	if (!source.indirect_descriptor) return source.dword_count == 4u || source.dword_count == 8u;
	if (source.indirect_descriptor->table_array) return source.dword_count == 8u;
	return GenericHeapSource(plan, image.source, true);
}

static ResourceSpecialization::Image ComputeHeapRoot(const ImageResource& image, uint32_t root, uint32_t offset) {
	ResourceSpecialization::Image view;
	view.numeric_class           = Prospero::TextureNumericClass::Float;
	view.dimension               = image.dimension;
	view.indirect_root           = root;
	view.indirect_mapping_offset = offset;
	view.heap                    = true;
	return view;
}

template <class Emit>
static void ComputeHeapForms(const ImageResource& image, uint32_t index, uint32_t offset, Emit&& emit) {
	const auto root = ComputeHeapRoot(image, index, offset);
	emit(root);
	for (const auto kind: GenericHeapKinds(image)) {
		auto child          = root;
		child.numeric_class = static_cast<Prospero::TextureNumericClass>((kind - 1u) / 2u);
		child.cube          = ((kind - 1u) & 1u) != 0u;
		emit(child);
	}
}

static void AddComputeHeapImage(const ResourcePlan& plan, uint32_t index, uint32_t offset, ResourceSnapshot& snapshot,
                                ResourceSpecialization& specialization) {
	bool root = true;
	ComputeHeapForms(plan.info.images[index], index, offset, [&](const ResourceSpecialization::Image& form) {
		if (std::exchange(root, false)) {
			snapshot.images[index]       = {.dword_count = 8u};
			specialization.images[index] = form;
			MarkFixedImage(index);
			return;
		}
		MarkFixedImage(specialization.images.size());
		snapshot.images.push_back({.dword_count = 8u});
		specialization.images.push_back(form);
	});
}

static uint32_t ActiveView(const ResourcePlan& program, uint32_t index) {
	const auto& image = program.info.images[index];
	return image.skip_degamma && image.paired_view != ImageResource::NoIndirectImage ? image.paired_view : index;
}

static bool FillComputeHeapImage(const ResourcePlan& program, uint32_t index, uint32_t offset, const SrtRuntime& runtime,
                                 ResourceSnapshot& snapshot, ResourceSpecialization& specialization) {
	const auto& image  = program.info.images[index];
	const auto& source = program.descriptor_sources[image.source];
	auto*       heap   = runtime.image_heap;
	auto&       flat   = snapshot.flattened_srt;
	bool        written = false;
	const auto  write   = [&](const ImageHeapView& view) {
        flat[offset]      = view.slot_count;
        flat[offset + 1u] = static_cast<uint32_t>(view.slots);
        flat[offset + 2u] = static_cast<uint32_t>(view.slots >> 32u);
        written           = true;
	};
	const auto null_slots = [&] {
		ImageHeapView view;
		if (heap->NullSlots(view)) write(view);
		return written;
	};
	if (heap == nullptr) return true;
	auto profile         = image;
	profile.skip_degamma = SamplerSkipsDegamma(program, snapshot, index);
	const auto    kinds  = GenericHeapKinds(image);
	if (!WalkedActive(program, image.source) || !WalkedImageActive(program, ActiveView(program, index))) return null_slots();
	ImageHeapView view;
	if (!source.indirect_descriptor) {
		DescriptorValue value {.dword_count = source.dword_count};
		if (!WalkedDescriptor(program, image.source, value) || !ValidImageDescriptor(value, image.r128)) value.dwords.fill(0u);
		value.dword_count = 8u;
		if (heap->AcquireList({.owner       = &program,
		                       .resource    = index,
		                       .root        = &profile,
		                       .values      = std::span(&value, 1u),
		                       .fixed_kinds = kinds},
		                      view))
			write(view);
		return written;
	}
	if (const auto& indirect = *source.indirect_descriptor; indirect.table_array) {
		DescriptorValue      table_value;
		ShaderBufferResource table;
		if (!WalkedDescriptor(program, indirect.table_source, table_value) || table_value.dword_count != 4u ||
		    !DecodeBufferDescriptor(table_value, table) || (indirect.table_offset & 31u) != 0u)
			return false;
		const auto base    = table.Base48();
		const auto size    = table.GetSize();
		uint64_t   entries = 0;
		if (!ImageTableEntries(table, indirect, entries)) return false;
		if (entries == 0u) return null_slots();
		if (!heap->Acquire({.base        = base,
		                    .size        = size,
		                    .step        = 32u,
		                    .first       = indirect.table_offset,
		                    .count       = entries,
		                    .root        = &profile,
		                    .fixed_kinds = kinds},
		                   view))
			return false;
		snapshot.specialization_reads.emplace_back(base, size);
		write(view);
		return written;
	}
	const auto& indirect  = *source.indirect_descriptor;
	const auto  images    = snapshot.images.size();
	const auto  views     = specialization.images.size();
	const auto  words     = flat.size();
	const auto  reads     = snapshot.specialization_reads.size();
	const auto  keep_root = specialization.images[index];
	FixedHeap   fixed {.kinds = kinds, .views = {keep_root}, .offset = offset, .written = &written, .root = &profile};
	const bool  bounded   = IsBoundedDescriptorTable(program, indirect);
	const bool  done      = MaterializeIndirectDescriptor(
        program, image.source, index, 8u, 8u, runtime, snapshot, snapshot.images, specialization.images,
        [&](DescriptorValue& value) {
            if (bounded ? BoundedTableDropsImage(image, value)
                        : NullImageDescriptor(value) || !ValidImageDescriptor(value, image.r128))
                value.dwords.fill(0u);
            return true;
        },
        0u, 0u, &fixed);
	if (!done || !written) {
		written = false;
		snapshot.images.resize(images);
		specialization.images.resize(views);
		flat.resize(words);
		snapshot.specialization_reads.resize(reads);
	}
	snapshot.images[index]       = {.dword_count = 8u};
	specialization.images[index] = keep_root;
	return written;
}

static bool SelectedSource(const ResourcePlan& plan, uint32_t index) {
	return index < plan.descriptor_sources.size() && plan.descriptor_sources[index].indirect_descriptor &&
	       !plan.descriptor_sources[index].indirect_descriptor->table_array;
}

static std::vector<uint32_t>         BankKinds(const ImageResource& image);
static ResourceSpecialization::Image BankArm(const ImageResource& image, uint32_t kind);
static uint32_t                      StorageArm(const ImageResource& image, const DescriptorValue& value, uint32_t& swizzle);

static bool GraphicsHeapImage(const ResourcePlan& plan, uint32_t index) {
	if (plan.stage == ShaderType::Compute || index >= plan.info.images.size()) return false;
	const auto& image = plan.info.images[index];
	if (image.resource_class != ImageResourceClass::Sampled || image.written || image.atomic ||
	    image.mip_mode != ImageMipMode::None || image.paired_view != ImageResource::NoIndirectImage ||
	    image.dimension == Decoder::ImageDimension::Unknown || image.source >= plan.descriptor_sources.size())
		return false;
	const auto& source = plan.descriptor_sources[image.source];
	return !source.indirect_descriptor && (source.dword_count == 4u || source.dword_count == 8u);
}

static bool GraphicsBankImage(const ResourcePlan& plan, uint32_t index) {
	if (plan.stage == ShaderType::Compute || index >= plan.info.images.size()) return false;
	const auto& image = plan.info.images[index];
	if (image.resource_class != ImageResourceClass::Storage || image.cube || image.atomic || image.depth_compare ||
	    image.r128 || image.mip_mode != ImageMipMode::None || image.paired_view != ImageResource::NoIndirectImage ||
	    image.dimension == Decoder::ImageDimension::Unknown || image.source >= plan.descriptor_sources.size())
		return false;
	const auto& source = plan.descriptor_sources[image.source];
	return !source.indirect_descriptor && source.dword_count == 8u && BankKinds(image).size() == 2u;
}

static bool GraphicsAtomicImage(const ResourcePlan& plan, uint32_t index) {
	if (plan.stage == ShaderType::Compute || index >= plan.info.images.size()) return false;
	const auto& image = plan.info.images[index];
	if (image.resource_class != ImageResourceClass::Storage || !image.atomic || image.cube || image.depth_compare ||
	    image.r128 || image.mip_mode != ImageMipMode::None || image.paired_view != ImageResource::NoIndirectImage ||
	    image.dimension == Decoder::ImageDimension::Unknown || image.source >= plan.descriptor_sources.size())
		return false;
	const auto& source = plan.descriptor_sources[image.source];
	return !source.indirect_descriptor && source.dword_count == 8u;
}

static ResourceSpecialization::Image GraphicsAtomicArm(const ImageResource& image, uint32_t index) {
	auto arm = BankArm(image, 1u + static_cast<uint32_t>(Prospero::TextureNumericClass::Uint) * 2u);
	arm.indirect_root           = index;
	arm.indirect_mapping_offset = RuntimeImageBank;
	return arm;
}

static ResourceSpecialization::Image GraphicsNarrowAtomicArm(const ImageResource& image, uint32_t index) {
	auto arm              = GraphicsAtomicArm(image, index);
	arm.conversion_format = Prospero::BufferFormat::k8UInt;
	return arm;
}

static uint32_t GraphicsNarrowAtomicView(const ResourcePlan& program, uint32_t index,
                                         const ResourceSpecialization& specialization) {
	if (program.info.images[index].atomic64) return UINT32_MAX;
	for (size_t view = program.info.images.size(); view < specialization.images.size(); ++view) {
		if (specialization.images[view].indirect_root == index) return static_cast<uint32_t>(view);
	}
	return UINT32_MAX;
}

static bool FillGraphicsAtomicImage(const ResourcePlan& program, uint32_t index, ResourceSnapshot& snapshot,
                                    const ResourceSpecialization& specialization) {
	const auto& image = program.info.images[index];
	if (snapshot.graphics_image_banks.size() <= index) snapshot.graphics_image_banks.resize(index + 1u, 0u);
	snapshot.graphics_image_banks[index] = ShaderImageIdentitySwizzle << ImageBankSwizzleShift;
	DescriptorValue value {.dword_count = 8u};
	if (!WalkedActive(program, image.source) || !WalkedImageActive(program, index) ||
	    !WalkedDescriptor(program, image.source, value) || NullImageDescriptor(value) || !ValidImageDescriptor(value))
		return false;
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	const bool narrow = !image.atomic64 && format == Prospero::BufferFormat::k8UInt;
	const auto view   = narrow ? GraphicsNarrowAtomicView(program, index, specialization) : index;
	if ((!narrow && !Prospero::IsSupportedAtomicImageFormat(format, image.atomic64)) || view == UINT32_MAX ||
	    Prospero::IsFmaskTextureFormat(format) || ImageConversionFormat(format) != Prospero::BufferFormat::kInvalid ||
	    DescriptorIsCube(value) || DescriptorDimension(value, image.dimension) != image.dimension ||
	    CanonicalStorageSwizzle(DescriptorImageSwizzle(value), format) != ShaderImageIdentitySwizzle)
		return false;
	snapshot.images[view] = value;
	snapshot.graphics_image_banks[index] |= narrow ? 1u : 0u;
	return true;
}

static bool GraphicsHeapViewable(const ResourcePlan& program, uint32_t index, const ResourceSnapshot& snapshot) {
	const auto&     image = program.info.images[index];
	DescriptorValue value {.dword_count = program.descriptor_sources[image.source].dword_count};
	if (!WalkedActive(program, image.source) || !WalkedImageActive(program, index) ||
	    !WalkedDescriptor(program, image.source, value) || NullImageDescriptor(value) ||
	    !ValidImageDescriptor(value, image.r128))
		return true;
	if (value.dword_count >= 8u && ((value.dwords[5] >> 25u) & 1u) != 0u) return false;
	value.dword_count    = 8u;
	auto profile         = image;
	profile.skip_degamma = SamplerSkipsDegamma(program, snapshot, index);
	const auto kinds     = GenericHeapKinds(image);
	return std::ranges::find(kinds, ComputeHeapKind(ImageHeapResource(profile, 0u), value)) != kinds.end();
}

static bool GraphicsBankViewable(const ResourcePlan& program, uint32_t index) {
	const auto&     image = program.info.images[index];
	DescriptorValue value {.dword_count = 8u};
	if (!WalkedActive(program, image.source) || !WalkedImageActive(program, index) ||
	    !WalkedDescriptor(program, image.source, value) || NullImageDescriptor(value) || !ValidImageDescriptor(value))
		return !image.written;
	uint32_t swizzle = 0;
	return StorageArm(image, value, swizzle) != UINT32_MAX;
}

static bool GraphicsImageExact(const ResourcePlan& program, uint32_t image) {
	static std::mutex                              mutex;
	static std::set<std::pair<uint64_t, uint32_t>> reported;
	{
		std::lock_guard lock(mutex);
		if (!reported.emplace(program.shader_hash, image).second) return false;
	}
	std::fprintf(stderr, "[kyty] graphics shader 0x%016llx stage %u: image %u takes the exact path\n",
	             static_cast<unsigned long long>(program.shader_hash), static_cast<uint32_t>(program.stage), image);
	return false;
}

static void ReadBufferAddressesAtRunTime(const ResourcePlan& program, ResourceSpecialization& specialization);

bool GenericGraphicsShape(const ResourcePlan& plan, ResourceSpecialization& shape, const char** refusal) {
	const auto refuse = [&](const char* reason) {
		if (refusal != nullptr) *refusal = reason;
		return false;
	};
	if (plan.stage != ShaderType::Vertex && plan.stage != ShaderType::Pixel && plan.stage != ShaderType::Mesh)
		return refuse("stage");
	if (!plan.resource_tracking_complete) return refuse("resource_tracking_incomplete");
	if (!plan.srt_plan_complete) return refuse("srt_plan_incomplete");
	if (!plan.source_reads.empty()) return refuse("source_reads");
	uint32_t table_source = UINT32_MAX;
	for (uint32_t i = 0; i < plan.descriptor_sources.size(); ++i) {
		const auto& source = plan.descriptor_sources[i];
		if (!source.indirect_descriptor) continue;
		if (!source.indirect_descriptor->table_array) {
			if (GenericSelectedSource(plan, i) || GenericHeapSource(plan, i)) continue;
			return refuse("indirect_descriptor_not_table_array");
		}
		if (table_source != UINT32_MAX) return refuse("several_indirect_tables");
		if (source.dword_count != 8u) return refuse("indirect_table_not_8_dwords");
		table_source = i;
	}
	for (const auto& memory: plan.memory_info) {
		if (memory.planning_only) continue;
		if (memory.kind != ResourceKind::Buffer || !memory.formatted) continue;
		if (memory.data_bits != 32u) return refuse("formatted_buffer_not_32_bit");
		if (memory.typed &&
		    Format::GetFormatInfo(Format::DecodeTBufferFormat(memory.data_format, memory.number_format)).type ==
		        Format::ComponentType::Unknown)
			return refuse("typed_buffer_format_unknown");
	}
	shape = {};
	shape.buffers.resize(plan.info.buffers.size());
	for (const auto& buffer: plan.info.buffers) {
		if (buffer.formatted && buffer.atomic) return refuse("formatted_buffer_atomic");
	}
	ReadStridesAtRunTime(plan, shape);
	ReadBufferAddressesAtRunTime(plan, shape);
	for (uint32_t i = 0; i < plan.info.buffers.size(); ++i) {
		constexpr auto live_format = RuntimeBufferAddressing | RuntimeBufferFormat;
		if (plan.info.buffers[i].formatted && plan.info.buffers[i].written &&
		    (shape.buffers[i].packed_stride & live_format) != live_format)
			return refuse("formatted_buffer_written");
	}
	auto flattened = static_cast<uint32_t>(plan.srt_reads.size());
	for (const auto& image: plan.info.images) {
		const bool table = image.source == table_source && table_source != UINT32_MAX;
		if (image.mip_mode != ImageMipMode::None) return refuse("image_mip_mode");
		if (!table && image.paired_view != ImageResource::NoIndirectImage) return refuse("image_paired_view");
		if (table && (image.resource_class != ImageResourceClass::Sampled || image.atomic || image.written ||
		              image.r128))
			return refuse("table_image_not_plain_sampled");
		const auto index = static_cast<uint32_t>(shape.images.size());
		auto& view = shape.images.emplace_back();
		if (table || GraphicsHeapImage(plan, index) ||
		    (image.source < plan.descriptor_sources.size() && plan.descriptor_sources[image.source].indirect_descriptor &&
		     GenericHeapSource(plan, image.source))) {
			view.indirect_root           = index;
			view.indirect_mapping_offset = flattened;
			view.heap                    = true;
			flattened += 3u;
		} else if (SelectedSource(plan, image.source)) {
			view.indirect_root              = index;
			view.indirect_mapping_offset    = flattened;
			view.indirect_search_iterations = std::bit_width(GenericSelectedImageKeys);
			flattened += 1u + GenericSelectedImageKeys * 2u;
		} else if (GraphicsBankImage(plan, index)) {
			view                         = BankArm(image, BankKinds(image).front());
			view.indirect_root           = index;
			view.indirect_mapping_offset = RuntimeImageBank;
			continue;
		} else if (GraphicsAtomicImage(plan, index)) {
			view = GraphicsAtomicArm(image, index);
			continue;
		}
		view.dimension = image.dimension == Decoder::ImageDimension::Unknown ? Decoder::ImageDimension::Dim2D : image.dimension;
		view.numeric_class = image.atomic ? Prospero::TextureNumericClass::Uint : Prospero::TextureNumericClass::Float;
		view.cube = view.heap ? false : image.cube;
	}
	for (uint32_t i = 0; i < plan.info.images.size(); ++i) {
		if (shape.images[i].heap) {
			const auto& image = plan.info.images[i];
			const auto  kinds = image.source == table_source
			                        ? std::vector<uint32_t> {1u + static_cast<uint32_t>(Prospero::TextureNumericClass::Float) * 2u +
			                                                 (image.cube ? 1u : 0u)}
			                        : GenericHeapKinds(image);
			for (const auto kind: kinds) {
				auto child          = shape.images[i];
				child.numeric_class = static_cast<Prospero::TextureNumericClass>((kind - 1u) / 2u);
				child.cube          = ((kind - 1u) & 1u) != 0u;
				shape.images.push_back(child);
			}
			continue;
		}
		if (shape.images[i].indirect_mapping_offset == RuntimeImageBank) {
			if (plan.info.images[i].atomic) {
				if (!plan.info.images[i].atomic64) shape.images.push_back(GraphicsNarrowAtomicArm(plan.info.images[i], i));
				continue;
			}
			const auto kinds = BankKinds(plan.info.images[i]);
			for (size_t arm = 1; arm < kinds.size(); ++arm) {
				auto child                    = BankArm(plan.info.images[i], kinds[arm]);
				child.indirect_root           = i;
				child.indirect_mapping_offset = RuntimeImageBank;
				shape.images.push_back(child);
			}
			continue;
		}
		if (shape.images[i].indirect_search_iterations == 0u) continue;
		auto child                       = shape.images[i];
		child.indirect_mapping_offset    = 0;
		child.indirect_search_iterations = 0;
		for (uint32_t view = 1; view < GenericSelectedImageViews; ++view) shape.images.push_back(child);
	}
	for (uint32_t i = 0; i < plan.info.images.size(); ++i) {
		const auto& resource = plan.info.images[i];
		if (resource.depth_compare || resource.atomic || shape.images[i].indirect_search_iterations != 0u ||
		    shape.images[i].heap || shape.images[i].indirect_mapping_offset == RuntimeImageBank)
			continue;
		shape.images[i].indirect_root = i;
		auto view = shape.images[i];
		view.numeric_class = Prospero::TextureNumericClass::Uint;
		shape.images.push_back(view);
		if (resource.resource_class == ImageResourceClass::Sampled) {
			view.numeric_class = Prospero::TextureNumericClass::Sint;
			shape.images.push_back(view);
		}
	}
	shape.samplers.resize(plan.info.samplers.size());
	for (uint32_t i = 0; i < plan.info.samplers.size(); ++i) {
		if (!SelectedSource(plan, plan.info.samplers[i].source)) continue;
		auto& root                      = shape.samplers[i];
		root.indirect_root              = i;
		root.indirect_mapping_offset    = flattened;
		root.indirect_search_iterations = std::bit_width(GenericSelectedSamplerKeys);
		flattened += 1u + GenericSelectedSamplerKeys * 2u;
	}
	for (uint32_t i = 0; i < plan.info.samplers.size(); ++i) {
		if (shape.samplers[i].indirect_search_iterations == 0u) continue;
		for (uint32_t sampler = 1; sampler < GenericSelectedSamplers; ++sampler)
			shape.samplers.push_back({.indirect_root = i});
	}
	return true;
}

static bool LiveFormattedBindable(const ResourcePlan& plan, uint32_t index, uint32_t packed,
                                  const ShaderBufferResource& descriptor) {
	if ((packed & RuntimeBufferFormat) == 0u) return ((descriptor.Base48() | descriptor.GetSize()) & 3u) == 0u;
	if (descriptor.NumRecords() == 0u) return true;
	const auto format = Format::GetFormatInfo(descriptor.Format());
	if (format.type == Format::ComponentType::Unknown) return false;
	const auto components = FormattedReadComponents(plan, index);
	for (uint32_t component = 0; component < 4u; ++component) {
		if ((components & (1u << component)) != 0u &&
		    Format::ResolveFormattedSource(format, GetDstSel(descriptor.DstSelXYZW(), component)).kind ==
		        Format::FormattedSourceKind::Invalid)
			return false;
	}
	return true;
}

static bool DirectBufferSlot(const ResourcePlan& program, uint32_t index,
                             const ResourceSpecialization::Buffer& buffer);

thread_local std::string t_generic_graphics_refusal;

static bool RefuseGenericGraphics(std::string reason) {
	t_generic_graphics_refusal = std::move(reason);
	return false;
}

std::string TakeGenericGraphicsRefusal() {
	return std::exchange(t_generic_graphics_refusal, {});
}

bool BindGenericGraphics(const ResourcePlan& plan, ResourceSnapshot& snapshot,
                         const ResourceSpecialization& live, const ResourceSpecialization& generic) {
	const auto bank_root = [&](size_t root) {
		return root < plan.info.images.size() && generic.images[root].indirect_mapping_offset == RuntimeImageBank;
	};
	size_t selected_views = 0;
	for (size_t i = plan.info.images.size(); i < generic.images.size(); ++i) {
		const auto root = generic.images[i].indirect_root;
		selected_views += root < generic.images.size() &&
		                  (generic.images[root].indirect_search_iterations != 0u || generic.images[root].heap ||
		                   bank_root(root));
	}
	if (live.images.size() > generic.images.size() || live.samplers != generic.samplers ||
	    live.buffers.size() != generic.buffers.size() || snapshot.buffers.size() != generic.buffers.size() ||
	    snapshot.images.size() != live.images.size() || snapshot.samplers.size() != live.samplers.size() ||
	    plan.info.buffers.size() != live.buffers.size() ||
	    plan.info.images.size() + selected_views != live.images.size()) {
		std::string roots;
		for (size_t root = 0; root < plan.info.images.size(); ++root) {
			const auto children = [&](const ResourceSpecialization& shape) {
				return std::ranges::count_if(std::span(shape.images).subspan(std::min(plan.info.images.size(), shape.images.size())),
				                             [&](const ResourceSpecialization::Image& view) { return view.indirect_root == root; });
			};
			const auto had = children(live), wanted = children(generic);
			if (had != wanted) roots += fmt::format(" root {} has {} views for {}", root, had, wanted);
		}
		return RefuseGenericGraphics(fmt::format(
		    "counts: images {} for {} ({} roots, {} selected views), samplers {} for {}{}, buffers {} for {}{}", live.images.size(),
		    generic.images.size(), plan.info.images.size(), selected_views, live.samplers.size(), generic.samplers.size(),
		    live.samplers == generic.samplers ? "" : " differ", live.buffers.size(), generic.buffers.size(), roots));
	}
	const auto banks = std::move(snapshot.graphics_image_banks);
	snapshot.graphics_image_banks.assign(live.images.size(), 0);
	for (size_t i = 0; i < live.images.size(); ++i) {
		const auto root = i < plan.info.images.size() ? i : live.images[i].indirect_root;
		if (root >= plan.info.images.size()) return RefuseGenericGraphics(fmt::format("image {} has no root", i));
		const auto& image = plan.info.images[root];
		auto expected = generic.images[i];
		if (bank_root(root)) {
			if (i == root && i < banks.size()) snapshot.graphics_image_banks[i] = banks[i];
			if (live.images[i] != expected) return RefuseGenericGraphics(fmt::format("bank image {} differs from its form", i));
			continue;
		}
		if (expected.indirect_root == i && expected.indirect_search_iterations == 0u && !expected.heap) {
			expected.indirect_root = ImageResource::NoIndirectImage;
			if (live.images[i].numeric_class == Prospero::TextureNumericClass::Uint ||
			    (image.resource_class == ImageResourceClass::Sampled &&
			     live.images[i].numeric_class == Prospero::TextureNumericClass::Sint))
				expected.numeric_class = live.images[i].numeric_class;
		}
		if (live.images[i] != expected)
			return RefuseGenericGraphics(fmt::format("image {} of root {} differs from its form (class {}/{}, dimension {}/{}, "
			                                         "mips {}/{}, conversion {}/{}, heap {}/{}, mapping {}/{}, keys {}/{})",
			                                         i, root, static_cast<uint32_t>(live.images[i].numeric_class),
			                                         static_cast<uint32_t>(expected.numeric_class),
			                                         static_cast<uint32_t>(live.images[i].dimension),
			                                         static_cast<uint32_t>(expected.dimension), live.images[i].mip_count,
			                                         expected.mip_count, static_cast<uint32_t>(live.images[i].conversion_format),
			                                         static_cast<uint32_t>(expected.conversion_format), live.images[i].heap,
			                                         expected.heap, live.images[i].indirect_mapping_offset,
			                                         expected.indirect_mapping_offset, live.images[i].indirect_search_iterations,
			                                         expected.indirect_search_iterations));
		if ((image.written || image.atomic) &&
		    (NullImageDescriptor(snapshot.images[i]) || !ValidImageDescriptor(snapshot.images[i], image.r128)))
			return RefuseGenericGraphics(fmt::format("written image {} has no valid descriptor", i));
	}
	for (uint32_t i = 0; i < live.buffers.size(); ++i) {
		auto buffer = live.buffers[i];
		const auto& resource = plan.info.buffers[i];
		ShaderBufferResource descriptor;
		if (!DecodeBufferDescriptor(snapshot.buffers[i], descriptor))
			return RefuseGenericGraphics(fmt::format("buffer {} descriptor", i));
		if ((resource.written || resource.atomic) && (!descriptor.Base48() || !descriptor.GetSize()))
			return RefuseGenericGraphics(fmt::format("written buffer {} is empty", i));
		if ((generic.buffers[i].packed_stride & RuntimeBufferAddressing) != 0u) {
			if (descriptor.AddTid() || buffer.indirect_root != BufferResource::NoIndirectBuffer ||
			    (resource.formatted && !LiveFormattedBindable(plan, i, generic.buffers[i].packed_stride, descriptor)))
				return RefuseGenericGraphics(fmt::format("buffer {} reached by address", i));
			continue;
		}
		const bool empty_records = descriptor.NumRecords() == 0u;
		if (HasRuntimeStride(generic.buffers[i].packed_stride)) {
			if (ReadsStrideAtRunTime(plan, i, buffer)) {
				buffer.packed_stride = RuntimeStrideKey(buffer.packed_stride);
			}
#if defined(ANYPS5_KYTY)
			else if (empty_records && SharesEmptyBuffers() && buffer.zero_stride_oob &&
			         (buffer.packed_stride & (1u << 14u)) == 0u && DirectBufferSlot(plan, i, buffer)) {
				buffer.packed_stride   = RuntimeStrideKey(buffer.packed_stride);
				buffer.zero_stride_oob = false;
				buffer.scalar_empty    = false;
			}
#endif
		}
#if defined(ANYPS5_KYTY)
		else if (empty_records && SharesEmptyBuffers() && buffer.scalar_empty && !buffer.zero_stride_oob &&
		         !resource.scalar && DirectBufferSlot(plan, i, buffer)) {
			buffer.scalar_empty = false;
		}
#endif
		if (resource.formatted) {
			if (((descriptor.Base48() | descriptor.GetSize()) & 3u) != 0u)
				return RefuseGenericGraphics(fmt::format("formatted buffer {} alignment", i));
			const auto components = FormattedReadComponents(plan, i);
			if (components != 0u) {
				const auto format = Format::GetFormatInfo(buffer.descriptor_format);
				if (!empty_records && format.type == Format::ComponentType::Unknown)
					return RefuseGenericGraphics(fmt::format("formatted buffer {} format", i));
				if (format.type != Format::ComponentType::Unknown) {
					for (uint32_t component = 0; component < 4u; ++component) {
						if ((components & (1u << component)) != 0u &&
						    Format::ResolveFormattedSource(format, GetDstSel(buffer.descriptor_swizzle, component)).kind ==
						        Format::FormattedSourceKind::Invalid)
							return RefuseGenericGraphics(fmt::format("formatted buffer {} component {}", i, component));
					}
				}
			}
			buffer.descriptor_format = Prospero::BufferFormat::kInvalid;
			buffer.descriptor_swizzle = DstSel(4, 5, 6, 7);
		}
		if (!(buffer == generic.buffers[i])) return RefuseGenericGraphics(fmt::format("buffer {} differs from its form", i));
	}
	snapshot.images.resize(generic.images.size(), {.dword_count = 8});
	for (size_t i = live.images.size(); i < generic.images.size(); ++i) {
		const auto& child = generic.images[i];
		const auto root = child.indirect_root;
		if (child.numeric_class != live.images[root].numeric_class) continue;
		snapshot.images[i] = std::exchange(snapshot.images[root], DescriptorValue {.dword_count = 8});
		snapshot.graphics_image_banks[root] = child.numeric_class == Prospero::TextureNumericClass::Uint ? 1u : 2u;
	}
	return true;
}

uint32_t FormattedReadComponents(const ResourcePlan& program, uint32_t index) {
	uint32_t mask = 0;
	for (const auto& memory: program.memory_info) {
		if (memory.kind != ResourceKind::Buffer || memory.resource != index || !memory.formatted ||
		    memory.typed) {
			continue;
		}
		const auto count = std::min(memory.data_bits == 16u ? memory.component_count : memory.data_dwords, 4u);
		mask |= (1u << count) - 1u;
	}
	return mask;
}

FormattedBufferDefect FindFormattedBufferDefect(const ResourcePlan* plan, const BufferResource& resource,
                                                uint32_t index, const ShaderBufferResource& descriptor) {
	if (!resource.formatted) return FormattedBufferDefect::None;
	const auto buffer_count = plan != nullptr ? plan->info.buffers.size() : 0u;
	const auto root         = index < buffer_count ? index : resource.indirect_root;
	const auto reads        = root < buffer_count ? FormattedReadComponents(*plan, root) : 0xfu;
	if (reads == 0u) return FormattedBufferDefect::None;
	const auto info = Format::GetFormatInfo(descriptor.Format());
	if (info.type == Format::ComponentType::Unknown) return FormattedBufferDefect::UndecodableFormat;
	if (!resource.read) return FormattedBufferDefect::None;
	for (uint32_t component = 0; component < 4u; ++component) {
		if ((reads & (1u << component)) != 0u &&
		    Format::ResolveFormattedSource(info, GetDstSel(descriptor.DstSelXYZW(), component)).kind ==
		        Format::FormattedSourceKind::Invalid) {
			return FormattedBufferDefect::ReservedDstSel;
		}
	}
	return FormattedBufferDefect::None;
}

static bool DirectBufferSlot(const ResourcePlan& program, uint32_t index,
                             const ResourceSpecialization::Buffer& buffer) {
	if (index >= program.info.buffers.size() || buffer.indirect_root != BufferResource::NoIndirectBuffer) {
		return false;
	}
	const auto& base = program.info.buffers[index];
	return base.source < program.descriptor_sources.size() &&
	       !program.descriptor_sources[base.source].indirect_descriptor.has_value() &&
	       base.indirect_root == BufferResource::NoIndirectBuffer && base.indirect_resources.empty();
}

static void ReadBufferAddressesAtRunTime(const ResourcePlan& program, ResourceSpecialization& specialization) {
	const bool compute = program.stage == ShaderType::Compute;
	for (uint32_t i = 0; i < specialization.buffers.size(); ++i) {
		auto& buffer = specialization.buffers[i];
		if (!DirectBufferSlot(program, i, buffer)) {
			if (compute) {
				buffer.zero_stride_oob = false;
				buffer.scalar_empty    = false;
			}
			continue;
		}
		if (i >= program.buffer_vector_access.size() || !program.buffer_vector_access[i]) {
			if (compute) {
				buffer.packed_stride   = 0u;
				buffer.zero_stride_oob = false;
				if (!program.info.buffers[i].formatted) {
					buffer.descriptor_format  = Prospero::BufferFormat::kInvalid;
					buffer.descriptor_swizzle = DstSel(4, 5, 6, 7);
				}
			}
			continue;
		}
		if (!compute && i < program.buffer_feeds_descriptors.size() && program.buffer_feeds_descriptors[i]) continue;
		const auto has_format = program.info.buffers[i].formatted &&
		    std::ranges::any_of(program.memory_info, [i](const MemoryInfo& memory) {
			    return memory.kind == ResourceKind::Buffer && memory.resource == i && memory.formatted && !memory.typed;
		    });
		const auto format = has_format ? RuntimeBufferFormat : 0u;
		buffer = {.packed_stride = RuntimeBufferStride | RuntimeBufferAddressing | format};
	}
}

void ReadComputeBufferAddressesAtRunTime(const ResourcePlan& program, ResourceSpecialization& specialization) {
	if (program.stage == ShaderType::Compute) ReadBufferAddressesAtRunTime(program, specialization);
}

#if defined(ANYPS5_KYTY)
bool SharesEmptyBuffers() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_SHARE_EMPTY_BUFFERS");
		return value == nullptr || std::string_view(value) != "0";
	}();
	return on;
}

static void ShareEmptyBuffer(const ResourcePlan& program, uint32_t index, bool runtime_stride,
                             ResourceSpecialization::Buffer& buffer) {
	if (!DirectBufferSlot(program, index, buffer)) return;
	const bool vector = index < program.buffer_vector_access.size() && program.buffer_vector_access[index];
	if (!vector) {
		buffer.scalar_empty = false;
	} else if (runtime_stride && !program.info.buffers[index].formatted) {
		buffer.packed_stride   = RuntimeBufferStride;
		buffer.zero_stride_oob = false;
		buffer.scalar_empty    = false;
	} else {
		buffer.scalar_empty = true;
	}
}

void ShareNullBufferVariants(const ResourcePlan& program, ResourceSpecialization& specialization,
                             bool runtime_stride) {
	if (!SharesEmptyBuffers()) return;
	for (uint32_t i = 0; i < specialization.buffers.size(); i++) {
		auto& buffer = specialization.buffers[i];
		if (buffer.scalar_empty || (buffer.zero_stride_oob && buffer.packed_stride == 0u)) {
			ShareEmptyBuffer(program, i, runtime_stride, buffer);
		}
	}
}

std::optional<uint32_t> EmptyBufferReadBits(const ResourceSpecialization::Buffer& buffer, uint32_t component) {
	const auto selector = GetDstSel(buffer.descriptor_swizzle, component);
	const auto format   = Format::GetFormatInfo(buffer.descriptor_format);
	if (buffer.zero_stride_oob) {
		return format.type != Format::ComponentType::Unknown && selector == 1u
		           ? Format::FormattedConstantBits(format, Format::FormattedSourceKind::One)
		           : 0u;
	}
	const auto source = Format::ResolveFormattedSource(format, selector);
	if (source.kind == Format::FormattedSourceKind::Invalid) return std::nullopt;
	return Format::FormattedConstantBits(format, source.kind);
}

bool SpecializedBuffersValid(const ResourceSpecialization& specialization, bool compute) {
	return std::ranges::none_of(specialization.buffers, [&](const ResourceSpecialization::Buffer& buffer) {
		if (!compute && (buffer.packed_stride & (1u << 20u)) != 0u) return true;
		for (uint32_t component = 0; component < 4u; component++) {
			const auto selector = GetDstSel(buffer.descriptor_swizzle, component);
			if (selector == 2u || selector == 3u) return true;
		}
		return false;
	});
}

static bool CompatibleEmptyBuffer(const ResourcePlan& program, uint32_t index,
                                  const ResourceSpecialization::Buffer& requested,
                                  const ResourceSpecialization::Buffer& candidate) {
	if (!DirectBufferSlot(program, index, requested) || !DirectBufferSlot(program, index, candidate) ||
	    requested.indirect_mapping_offset != candidate.indirect_mapping_offset ||
	    requested.indirect_search_iterations != candidate.indirect_search_iterations) {
		return false;
	}
	const auto components = FormattedReadComponents(program, index);
	for (uint32_t component = 0; component < 4u; component++) {
		if (((components >> component) & 1u) == 0u) continue;
		const auto wanted = EmptyBufferReadBits(requested, component);
		const auto served = EmptyBufferReadBits(candidate, component);
		if (!wanted || !served || *wanted != *served) return false;
	}
	return true;
}

bool EmptyBufferServes(const ResourcePlan& program, const ResourceSnapshot& snapshot, uint32_t index,
                       const ResourceSpecialization::Buffer& requested,
                       const ResourceSpecialization::Buffer& candidate) {
	return SharesEmptyBuffers() && index < snapshot.buffers.size() && snapshot.buffers[index].dword_count == 4u &&
	       snapshot.buffers[index].dwords[2] == 0u && CompatibleEmptyBuffer(program, index, requested, candidate);
}

bool SameModuleCode(const ResourcePlan& program, const ResourceSpecialization& requested,
                    const ResourceSpecialization& candidate) {
	if (requested.buffers.size() != candidate.buffers.size() || requested.images != candidate.images ||
	    requested.samplers != candidate.samplers) {
		return false;
	}
	for (uint32_t i = 0; i < requested.buffers.size(); i++) {
		const auto& wanted = requested.buffers[i];
		const auto& served = candidate.buffers[i];
		if (wanted == served) continue;
		if (i >= program.info.buffers.size() || program.info.buffers[i].scalar || wanted.scalar_empty == served.scalar_empty) {
			return false;
		}
		auto unmarked         = wanted;
		unmarked.scalar_empty = served.scalar_empty;
		if (!(unmarked == served)) return false;
	}
	return true;
}

bool EmptyBuffersServe(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                       const ResourceSpecialization& requested, const ResourceSpecialization& candidate) {
	if (requested.buffers.size() != candidate.buffers.size() || requested.images != candidate.images ||
	    requested.samplers != candidate.samplers) {
		return false;
	}
	bool served = false;
	for (uint32_t i = 0; i < requested.buffers.size(); i++) {
		if (requested.buffers[i] == candidate.buffers[i]) continue;
		if (!EmptyBufferServes(program, snapshot, i, requested.buffers[i], candidate.buffers[i])) return false;
		served = true;
	}
	return served;
}

bool SharesModuleCode(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                      const ResourceSpecialization& requested, const ResourceSpecialization& candidate) {
	if (!SharesEmptyBuffers()) return false;
	return EmptyBuffersServe(program, snapshot, requested, candidate) || SameModuleCode(program, requested, candidate);
}

bool PopulatedBuffersCoverEmptySpecialization(const ResourcePlan& program, const ResourceSpecialization& empty,
                                              const ResourceSpecialization& populated) {
	if (!SharesEmptyBuffers() || program.stage != ShaderType::Compute ||
	    empty.buffers.size() != populated.buffers.size() || empty.images != populated.images ||
	    empty.samplers != populated.samplers) {
		return false;
	}
	bool covered = false;
	for (uint32_t i = 0; i < empty.buffers.size(); i++) {
		const auto& wanted = empty.buffers[i];
		const auto& candidate = populated.buffers[i];
		if (wanted == candidate) continue;
		if (!wanted.scalar_empty || !wanted.zero_stride_oob || wanted.packed_stride != 0u ||
		    candidate.scalar_empty || candidate.zero_stride_oob ||
		    i >= program.info.buffers.size() || program.info.buffers[i].scalar ||
		    i >= program.buffer_vector_access.size() || !program.buffer_vector_access[i] ||
		    !CompatibleEmptyBuffer(program, i, wanted, candidate)) {
			return false;
		}
		covered = true;
	}
	return covered;
}
#endif

std::optional<std::pair<uint64_t, uint64_t>> BufferReachBytes(std::span<const BufferReachTerm> reach, uint64_t stride,
                                                             const BufferReachDispatch& dispatch,
                                                             std::span<const uint32_t> user_data, uint32_t user_data_base) {
	if (reach.empty()) return {};
	std::array<uint64_t, 3> local {}, group {}, global {};
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		if (dispatch.groups[axis] == 0u) return {};
		const uint64_t threads = std::max(dispatch.threads[axis], 1u);
		local[axis]            = threads - 1u;
		group[axis]            = dispatch.groups[axis] - 1u;
		global[axis]           = threads * dispatch.groups[axis] - 1u;
	}
	const auto add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
	const auto mul = [](uint64_t a, uint64_t b) { return a != 0u && b > UINT64_MAX / a ? UINT64_MAX : a * b; };
	uint64_t   low = UINT64_MAX, high = 0;
	for (const auto& term: reach) {
		std::array<uint64_t, 2> user {};
		for (size_t slot = 0; slot < user.size(); ++slot) {
			const auto reg = term.user_registers[slot];
			if (reg == BufferReachTerm::NoUserData) continue;
			if (reg < user_data_base || reg - user_data_base >= user_data.size()) return {};
			user[slot] = user_data[reg - user_data_base];
		}
		const auto least = [&](const BufferReachAffine& form) {
			uint64_t value = form.constant;
			for (size_t slot = 0; slot < user.size(); ++slot) value = add(value, mul(form.user[slot], user[slot]));
			return value;
		};
		const auto most = [&](const BufferReachAffine& form) {
			uint64_t value = least(form);
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				value = add(value, mul(form.local[axis], local[axis]));
				value = add(value, mul(form.group[axis], group[axis]));
				value = add(value, mul(form.global[axis], global[axis]));
			}
			return value;
		};
		const auto index = most(term.index);
		const auto bytes = most(term.bytes);
		if (index > UINT32_MAX || bytes > UINT32_MAX) return {};
		const auto last = index * stride + bytes + term.width;
		if (last > uint64_t {UINT32_MAX} + 1u) return {};
		low  = std::min(low, (least(term.index) * stride + least(term.bytes)) & ~uint64_t {3});
		high = std::max(high, last);
	}
	return std::pair {low, high};
}

uint32_t RuntimeStrideData(const ShaderBufferResource& descriptor) {
	const uint32_t stride = descriptor.Stride();
#if defined(ANYPS5_KYTY)
	if (descriptor.NumRecords() == 0u && SharesEmptyBuffers()) return stride | ExactBufferBounds;
#endif
	if (descriptor.OutOfBounds() == 3u) return stride | ExactBufferBounds;
	return stride | (stride != 0u && descriptor.OutOfBounds() == 0u ? StructuredBufferBounds : 0u);
}

thread_local bool t_indirect_buffer_failure = false;

bool IndirectBufferMaterializationFailed() {
	return t_indirect_buffer_failure;
}

bool HasIndirectBuffers(const ResourcePlan& program) {
	return std::ranges::any_of(program.info.buffers, [&](const BufferResource& buffer) {
		return buffer.source < program.descriptor_sources.size() &&
		       program.descriptor_sources[buffer.source].indirect_descriptor.has_value();
	});
}

bool HasIndirectSamplers(const ResourcePlan& program) {
	return std::ranges::any_of(program.info.samplers, [&](const SamplerResource& sampler) {
		const auto* descriptor = sampler.runtime_descriptor ? nullptr : Source(program, sampler.source);
		return descriptor != nullptr && descriptor->indirect_descriptor && descriptor->indirect_descriptor->sources.empty();
	});
}

DescriptorValue RuntimeSamplerCandidate(const SamplerResource& sampler) {
	constexpr std::array<uint32_t, SamplerResource::RuntimeAddressClasses> clamps {0u, 1u, 2u, 6u};
	auto key = sampler.runtime_key;
	const bool integer = sampler.integer_border;
	const bool compare = sampler.depth_compare;
	const auto mip_classes = integer ? 2u : SamplerResource::RuntimeMipClasses;
	const auto mip = key % mip_classes;
	key /= mip_classes;
	uint32_t mag = 0, min = 0, function = 0;
	bool aniso = false;
	if (!integer && !compare) {
		const auto filter = key % SamplerResource::RuntimeFilterClasses;
		key /= SamplerResource::RuntimeFilterClasses;
		aniso = filter == 4u;
		mag = aniso ? 3u : filter >> 1u;
		min = aniso ? 3u : filter & 1u;
	}
	const auto y = key % clamps.size();
	key /= clamps.size();
	const auto x = key % clamps.size();
	if (compare) {
		key /= clamps.size();
		mag = min = key & 1u;
		function = key >> 1u;
	}
	DescriptorValue value {.dword_count = 4u};
	value.dwords[0] = clamps[x] | (clamps[y] << 3u) | (clamps[y] << 6u) |
	                  (aniso ? 4u << 9u : 0u) | (function << 12u);
	value.dwords[1] = 0xfffu << 12u;
	value.dwords[2] = (mag << 20u) | (min << 22u) | (mip << 26u);
	return value;
}

thread_local bool t_indirect_sampler_failure = false;
thread_local bool t_generic_sampler_failure  = false;

bool IndirectSamplerMaterializationFailed() {
	return t_indirect_sampler_failure;
}

bool GenericSamplerMaterializationFailed() {
	return t_generic_sampler_failure;
}

struct FixedCandidates {
	uint32_t keys     = 0;
	uint32_t children = 0;
};

template <typename View>
static FixedCandidates GenericCandidates(std::span<const View> views, uint32_t resource) {
	if (resource >= views.size() || views[resource].indirect_root != resource ||
	    views[resource].indirect_search_iterations == 0u)
		return {};
	FixedCandidates fixed {.keys = 1u << (views[resource].indirect_search_iterations - 1u)};
	for (size_t i = 0; i < views.size(); ++i) fixed.children += i != resource && views[i].indirect_root == resource;
	return fixed;
}

template <typename Specialization>
static void AppendIdleCandidates(std::vector<uint32_t>& flattened_srt, std::vector<DescriptorValue>& descriptors,
	                             std::vector<Specialization>& specializations, std::span<const Specialization> views,
	                             uint32_t resource, uint32_t dword_count, uint32_t keys) {
	auto& root                   = specializations[resource];
	root                         = views[resource];
	root.indirect_mapping_offset = static_cast<uint32_t>(flattened_srt.size());
	flattened_srt.resize(flattened_srt.size() + 1u + keys * 2u, 0u);
	if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) MarkFixedImage(resource);
	for (size_t i = 0; i < views.size(); ++i) {
		if (i == resource || views[i].indirect_root != resource) continue;
		descriptors.push_back({.dword_count = dword_count});
		if constexpr (std::is_same_v<Specialization, ResourceSpecialization::Image>) MarkFixedImage(specializations.size());
		specializations.push_back(views[i]);
	}
}

void AddComputeBankImage(const ResourcePlan& plan, uint32_t index, ResourceSnapshot& snapshot,
                         ResourceSpecialization& specialization);
void FillComputeBankImage(const ResourcePlan& plan, uint32_t index, ResourceSnapshot& snapshot,
                          const ResourceSpecialization& specialization);
bool ComputeImageViewable(const ResourcePlan& plan, uint32_t index);

static bool MaterializeResourcesOnce(const ResourcePlan& program, const SrtRuntime& runtime,
                                     ResourceSnapshot& snapshot, ResourceSpecialization& specialization,
                                     [[maybe_unused]] std::span<const ResourceSpecialization::Image> views,
                                     [[maybe_unused]] const ResourceSnapshot* original,
                                     [[maybe_unused]] const ResourceSpecialization* natural,
                                     const ResourceSpecialization* fixed_layout,
                                     [[maybe_unused]] uint32_t* unavailable_heap,
                                     [[maybe_unused]] bool prefer_heap_tables);

static void ReportExactHeapImage(uint64_t shader_hash, uint32_t image) {
	static std::mutex                                       mutex;
	static std::set<std::pair<uint64_t, uint32_t>>          reported;
	{
		std::lock_guard lock(mutex);
		if (!reported.emplace(shader_hash, image).second) return;
	}
	std::fprintf(stderr,
	             "[kyty] compute shader 0x%016llx: image %u takes the exact path, the image heap cannot hold its slots\n",
	             static_cast<unsigned long long>(shader_hash), image);
}

static bool MaterializeResourcesForViews(const ResourcePlan& program, const SrtRuntime& runtime,
                                         ResourceSnapshot& snapshot, ResourceSpecialization& specialization,
                                         std::span<const ResourceSpecialization::Image> views,
                                         const ResourceSnapshot* original = nullptr,
                                         const ResourceSpecialization* natural = nullptr,
                                         const ResourceSpecialization* fixed_layout = nullptr,
                                         uint32_t* unavailable_heap = nullptr, bool prefer_heap_tables = false) {
	t_exact_heap_images.clear();
	for (;;) {
		const auto refused = t_exact_heap_images.size();
		if (MaterializeResourcesOnce(program, runtime, snapshot, specialization, views, original, natural, fixed_layout,
		                             unavailable_heap, prefer_heap_tables))
			return true;
		if (t_exact_heap_images.size() == refused) return false;
		ReportExactHeapImage(program.shader_hash, t_exact_heap_images.back());
	}
}

static bool MaterializeResourcesOnce(const ResourcePlan& program, const SrtRuntime& runtime,
                                     ResourceSnapshot& snapshot, ResourceSpecialization& specialization,
                                     [[maybe_unused]] std::span<const ResourceSpecialization::Image> views,
                                     [[maybe_unused]] const ResourceSnapshot* original,
                                     [[maybe_unused]] const ResourceSpecialization* natural,
                                     const ResourceSpecialization* fixed_layout,
                                     [[maybe_unused]] uint32_t* unavailable_heap,
                                     [[maybe_unused]] bool prefer_heap_tables) {
	t_indirect_buffer_failure = false;
	t_indirect_sampler_failure = false;
	t_generic_sampler_failure  = false;
	t_fixed_form_overflow      = false;
	t_record_blocks.clear();
	t_fixed_images.clear();
	const SlotViews slot_views(program.stage == ShaderType::Compute ? views : std::span<const ResourceSpecialization::Image> {});
	for (auto& keys: PlanScratch(program).selector_keys) keys.resolved = false;
	if (!program.resource_tracking_complete) {
		const auto indirect = std::ranges::count_if(program.descriptor_sources, [](const DescriptorSource& source) {
			return source.indirect_descriptor.has_value();
		});
		const auto vector_tables = std::ranges::count_if(program.descriptor_sources, [](const DescriptorSource& source) {
			return source.indirect_descriptor &&
			       (!source.indirect_descriptor->table_scalar || source.indirect_descriptor->selector ||
			        source.indirect_descriptor->pointer_table);
		});
		return SpecializationFailOnce(program.shader_hash, fmt::format(
		    "resource plan incomplete hash=0x{:016x} stage={}: shader resource tracking stopped, or memory writes "
		    "through addresses alongside captured descriptor reads (indirect sources={}, of them read by vector "
		    "loads, a selector or a pointer table={}, call-source reads={})",
		    program.shader_hash, static_cast<uint32_t>(program.stage), indirect, vector_tables,
		    program.source_reads.size()));
	}
	const auto uses_workgroup_count = [](const DescriptorSource& source) {
		return source.indirect_descriptor && source.indirect_descriptor->workgroup_axis != UINT32_MAX;
	};
	const auto& source_reads = runtime.source_reads != nullptr ? *runtime.source_reads : program.source_reads;
	const bool capture_reads = program.capture_specialization_reads || !source_reads.empty() ||
	    (runtime.indirect_args_address != 0u &&
	     std::ranges::any_of(program.descriptor_sources, uses_workgroup_count));
	auto& reads = snapshot.specialization_reads;
	reads = source_reads;
	if (!WalkSrt(program, runtime, snapshot.flattened_srt, capture_reads ? &reads : nullptr)) {
		if (runtime.record_load != nullptr) return false;
		return SpecializationFail(fmt::format("SRT refresh complete={} reads={} user_data={}",
		    program.srt_plan_complete, program.srt_reads.size(), runtime.user_data.size()));
	}
	snapshot.flattened_srt.insert(snapshot.flattened_srt.end(), runtime.call_words.begin(),
	                              runtime.call_words.end());
	std::vector<uint32_t> heap_words;
	std::vector<uint8_t>  banked;
	if (!program.info.images.empty()) {
		heap_words.assign(program.info.images.size(), UINT32_MAX);
		banked.assign(program.info.images.size(), 0u);
		if (program.stage == ShaderType::Compute) {
			for (uint32_t i = 0; i < program.info.images.size(); ++i) {
				const bool heap = ComputeHeapImage(program, i) && std::ranges::find(t_exact_heap_images, i) == t_exact_heap_images.end();
				const bool bank = !heap && ComputeBankImage(program, i);
				if ((!heap && !bank) || !ComputeImageViewable(program, i)) continue;
				banked[i] = bank ? 1u : 0u;
				if (!heap) continue;
				heap_words[i] = static_cast<uint32_t>(snapshot.flattened_srt.size());
				snapshot.flattened_srt.resize(snapshot.flattened_srt.size() + 3u, 0u);
			}
		}
	}
	SrtReadCapture capture {runtime, reads};
	auto observed = capture_reads ? capture.ObservedRuntime() : runtime;
	std::array<uint32_t, 3> workgroup_counts {};
	if (runtime.indirect_args_address != 0u) {
		for (uint32_t source = 0; source < program.descriptor_sources.size(); ++source) {
			if (!WalkedActive(program, source) ||
			    !uses_workgroup_count(program.descriptor_sources[source])) continue;
			if ((runtime.indirect_args_address & 3u) != 0u ||
			    !ReadTable(runtime.indirect_args_address, sizeof(workgroup_counts), 0u,
			               observed, workgroup_counts)) {
				return SpecializationFail(fmt::format(
				    "indirect dispatch arguments at 0x{:x} unreadable hash=0x{:016x}",
				    runtime.indirect_args_address, program.shader_hash));
			}
			observed.workgroup_counts = workgroup_counts;
			break;
		}
	}
	snapshot.uniform_fill = {};
	const auto& fill = program.uniform_fill;
	if (fill.fill.kind == UniformFillKind::Replicate) {
		uint32_t count = 0;
		uint32_t size  = 0;
		if (WalkedValue(program, fill.element_count, count) &&
		    WalkedValue(program, fill.pattern_size, size) && count != 0 && size != 0) {
			snapshot.uniform_fill                  = fill.fill;
			snapshot.uniform_fill.bounded_elements = count;
			snapshot.uniform_fill.pattern_elements = size;
		}
	}
	auto words = fill.fill.kind == UniformFillKind::Replicate ? 0u : fill.fill.words;
	std::array<uint32_t, 4> stored {};
	bool uniform_fill = words != 0;
	if (uniform_fill && !fill.pattern_size.IsEmpty())
		uniform_fill = WalkedValue(program, fill.pattern_size, words) && words >= 1 && words <= 4;
	uint32_t elements = 0;
	if (uniform_fill && !fill.element_count.IsEmpty())
		uniform_fill = WalkedValue(program, fill.element_count, elements) && elements != 0;
	for (uint32_t i = 0; i < words && uniform_fill; ++i) {
		uniform_fill = WalkedValue(program, fill.values[i], stored[i]) && stored[i] == stored[0];
	}
	if (uniform_fill) {
		snapshot.uniform_fill = fill.fill;
		snapshot.uniform_fill.value = stored[0];
		snapshot.uniform_fill.bounded_elements = elements;
	}
	const auto program_failed = [&](std::string_view message) {
		return SpecializationFail(fmt::format("{} hash=0x{:016x} stage={} shader_base=0x{:x}", message,
		    program.shader_hash, static_cast<uint32_t>(program.stage), runtime.shader_base));
	};
	const auto evaluate = [&](uint32_t source, DescriptorValue& value) {
		if (source >= program.descriptor_sources.size()) {
			return false;
		}
		if (WalkedActive(program, source)) {
			return WalkedDescriptor(program, source, value) ||
			    program_failed(fmt::format("descriptor evaluation source={} dwords={}", source,
			        program.descriptor_sources[source].dword_count));
		}
		value = {};
		value.dword_count = program.descriptor_sources[source].dword_count;
		return true;
	};
	const auto resource_failed = [&](std::string_view kind, uint32_t resource, uint32_t source,
	                                 size_t candidates) {
		t_indirect_buffer_failure |= kind == "buffer";
		return program_failed(fmt::format("indirect {} resource={} source={} candidates={}",
		    kind, resource, source, candidates));
	};
	snapshot.buffers.resize(program.info.buffers.size());
	specialization.buffers.assign(program.info.buffers.size(), {});
	bool has_selected_store = false;
	for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
		const auto base_index =
		    i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
		if (base_index >= program.info.buffers.size()) {
			return SpecializationFail(fmt::format("buffer {} has no root buffer hash=0x{:016x}", i,
			                                      program.shader_hash));
		}
		const auto& base = program.info.buffers[base_index];
		if (i < program.info.buffers.size()) {
			const auto* source = Source(program, base.source);
			if (source == nullptr) {
				return SpecializationFail(fmt::format("buffer {} has no descriptor source {} hash=0x{:016x}", i,
				                                      base.source, program.shader_hash));
			}
			if (source->indirect_descriptor.has_value()) {
				snapshot.buffers[i] = {.dword_count = 4u};
				if (WalkedActive(program, base.source)) {
					const auto& indirect = *source->indirect_descriptor;
					const bool selected_store = base.written && indirect.indexed && indirect.selector &&
					                            indirect.selector->stride == 0 && !indirect.table_scalar;
					has_selected_store |= selected_store;
					if (!MaterializeIndirectDescriptor(
					        program, base.source, i, 4u, 4u, observed, snapshot,
					        snapshot.buffers, specialization.buffers,
					        [&](DescriptorValue& value) {
						        return NormalizeIndirectBuffer(
						            value, indirect.indexed, base, selected_store, FormattedReadComponents(program, i));
					        }))
						return resource_failed("buffer", i, base.source, snapshot.buffers.size());
				}
			} else if (!evaluate(base.source, snapshot.buffers[i])) {
				return false;
			}
		}
		auto&                descriptor_value = snapshot.buffers[i];
		ShaderBufferResource descriptor;
		if (!DecodeBufferDescriptor(descriptor_value, descriptor)) {
			return SpecializationFail(fmt::format("buffer descriptor {} has invalid width", i));
		}
		if (descriptor.Type() != 0) {
			descriptor_value.dwords.fill(0);
			descriptor = {};
		}
		auto       packed_stride = descriptor.PackedStride();
		const auto stride        = packed_stride & 0x3fffu;
		const bool swizzle       = stride != 0u && ((packed_stride >> 14u) & 1u) != 0u;
		if (stride == 0u) {
			packed_stride &= ~((1u << 14u) | (3u << 16u));
		} else if (!swizzle) {
			packed_stride &= ~(3u << 16u);
		}
		if (stride != 0u && descriptor.OutOfBounds() == 0u) packed_stride |= StructuredBufferBounds;
		if (descriptor.OutOfBounds() == 3u) packed_stride |= ExactBufferBounds;
		auto& buffer         = specialization.buffers[i];
		buffer.packed_stride = packed_stride;
		buffer.descriptor_format =
		    base.formatted ? descriptor.Format() : Prospero::BufferFormat::kInvalid;
		buffer.descriptor_swizzle = base.formatted ? descriptor.DstSelXYZW() : DstSel(4, 5, 6, 7);
		buffer.zero_stride_oob    = descriptor.OutOfBounds() == 0u && stride == 0u;
		buffer.scalar_empty       = base.scalar && descriptor.GetSize() == 0u;
		if (i < program.buffer_vector_access.size() && !program.buffer_vector_access[i]) {
			buffer.packed_stride   = 0u;
			buffer.zero_stride_oob = false;
		}
		if (i < program.buffer_feeds_descriptors.size() && !program.buffer_feeds_descriptors[i]) {
			buffer.scalar_empty = false;
		}
		if (runtime.runtime_stride && ReadsStrideAtRunTime(program, i, buffer)) {
			buffer.packed_stride = RuntimeStrideKey(buffer.packed_stride);
		}
#if defined(ANYPS5_KYTY)
		if (descriptor.NumRecords() == 0u && SharesEmptyBuffers()) {
			ShareEmptyBuffer(program, i, runtime.runtime_stride, buffer);
		}
#endif
	}
	if (runtime.runtime_compute_buffer_addresses) ReadComputeBufferAddressesAtRunTime(program, specialization);
	snapshot.images.resize(program.info.images.size());
	specialization.images.resize(program.info.images.size());
	auto previous_tables = std::move(snapshot.image_tables);
	snapshot.image_tables.clear();
	std::vector<uint32_t> table_mappings;
#if defined(ANYPS5_KYTY)
	std::vector<uint32_t> deferred_tables;
	std::vector<uint32_t> deferred_heaps;
#endif
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		if (heap_words[i] != UINT32_MAX) AddComputeHeapImage(program, i, heap_words[i], snapshot, specialization);
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		if (banked[i] != 0u) AddComputeBankImage(program, i, snapshot, specialization);
	}
	const bool graphics = fixed_layout != nullptr && program.stage != ShaderType::Compute;
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		if (heap_words[i] != UINT32_MAX || banked[i] != 0u) continue;
		if (graphics && i < fixed_layout->images.size() && fixed_layout->images[i].heap && GraphicsHeapImage(program, i)) {
			heap_words[i] = static_cast<uint32_t>(snapshot.flattened_srt.size());
			snapshot.flattened_srt.resize(snapshot.flattened_srt.size() + 3u, 0u);
			AddComputeHeapImage(program, i, heap_words[i], snapshot, specialization);
			continue;
		}
		if (graphics && i < fixed_layout->images.size() &&
		    fixed_layout->images[i].indirect_mapping_offset == RuntimeImageBank && GraphicsBankImage(program, i)) {
			banked[i] = 1u;
			AddComputeBankImage(program, i, snapshot, specialization);
			continue;
		}
		if (graphics && i < fixed_layout->images.size() &&
		    fixed_layout->images[i].indirect_mapping_offset == RuntimeImageBank && GraphicsAtomicImage(program, i)) {
			banked[i] = 2u;
			MarkFixedImage(i);
			specialization.images[i] = GraphicsAtomicArm(program.info.images[i], i);
			snapshot.images[i]       = {.dword_count = 8u};
			if (!program.info.images[i].atomic64) {
				MarkFixedImage(specialization.images.size());
				specialization.images.push_back(GraphicsNarrowAtomicArm(program.info.images[i], i));
				snapshot.images.push_back({.dword_count = 8u});
			}
			continue;
		}
		const auto& image = program.info.images[i];
		const auto active_view = image.skip_degamma && image.paired_view != ImageResource::NoIndirectImage
		                             ? image.paired_view : i;
		specialization.images[i] = {
		    .numeric_class = image.numeric_class,
		    .dimension = image.dimension,
		    .mip_count = image.mip_count,
		    .conversion_format = image.conversion_format,
		    .shader_swizzle = image.shader_swizzle,
		    .indirect_root = image.indirect_root,
		    .indirect_mapping_offset = image.indirect_mapping_offset,
		    .indirect_search_iterations = image.indirect_search_iterations,
		    .table = image.table,
		    .table_capacity = image.table_capacity,
		    .table_mapping_offset = image.table_mapping_offset,
		    .table_entry_mask = image.table_entry_mask,
		    .cube = image.cube,
		};
		const auto* source = Source(program, image.source);
		if (source == nullptr) {
			return false;
		}
		if (source->indirect_descriptor.has_value()) {
			snapshot.images[i] = {.dword_count = 8u};
			const auto fixed = fixed_layout != nullptr
			                       ? GenericCandidates(std::span(fixed_layout->images), i) : FixedCandidates {};
			const auto fixed_heap = fixed_layout != nullptr ? GenericHeapViews(std::span(fixed_layout->images), i)
			                                                : FixedHeap {};
			if (!WalkedActive(program, image.source) || !WalkedImageActive(program, active_view)) {
				if (fixed.keys != 0u)
					AppendIdleCandidates(snapshot.flattened_srt, snapshot.images, specialization.images,
					                     std::span(fixed_layout->images), i, 8u, fixed.keys);
				if (!fixed_heap.views.empty()) {
					ImageHeapView idle;
					if (runtime.image_heap == nullptr || !runtime.image_heap->NullSlots(idle)) return false;
					AppendFixedHeap(snapshot.flattened_srt, snapshot.images, specialization.images, i, fixed_heap, idle);
				}
				continue;
			}
			const auto& indirect = *source->indirect_descriptor;
			if (indirect.table_array) {
#if defined(ANYPS5_KYTY)
				if (!fixed_heap.views.empty()) {
					AppendFixedHeap(snapshot.flattened_srt, snapshot.images, specialization.images, i, fixed_heap, {});
					deferred_heaps.push_back(i);
					continue;
				}
				deferred_tables.push_back(i);
#else
				DescriptorValue table;
				if (!WalkedDescriptor(program, indirect.table_source, table) ||
				    !MaterializeImageTable(program, indirect, table, i, observed, snapshot,
				                           specialization, previous_tables, table_mappings)) {
					return false;
				}
#endif
				continue;
			}
			const bool bounded_table = IsBoundedDescriptorTable(program, indirect);
			const auto first_child   = snapshot.images.size();
			const auto first_view    = specialization.images.size();
			const auto mapping_words = snapshot.flattened_srt.size();
			if (!MaterializeIndirectDescriptor(
			        program, image.source, i, 8u, image.r128 ? 4u : 8u, observed, snapshot, snapshot.images,
			        specialization.images, [&](DescriptorValue& value) {
				        if ((bounded_table ? BoundedTableDropsImage(image, value)
				                           : NullImageDescriptor(value) || !ValidImageDescriptor(value, image.r128)) ||
				            (image.sample_access_only && !image.depth_compare &&
				             DescriptorImageSwizzle(value) == 0u))
					        value.dwords.fill(0u);
				        return true;
			        }, fixed.keys, fixed.children, fixed_heap.views.empty() ? nullptr : &fixed_heap)) {
				return fixed.keys != 0u || !fixed_heap.views.empty()
				           ? false
				           : resource_failed("image", i, image.source, snapshot.images.size());
			}
			const auto& selected = specialization.images[i];
			const bool  idle_selection =
			    fixed.keys != 0u && !selected.heap && selected.indirect_mapping_offset == mapping_words &&
			    mapping_words < snapshot.flattened_srt.size() &&
			    (snapshot.flattened_srt[mapping_words] == 0u ||
			     (NullImageDescriptor(snapshot.images[i]) &&
			      std::all_of(snapshot.images.begin() + static_cast<std::ptrdiff_t>(first_child), snapshot.images.end(),
			                  [](const DescriptorValue& value) { return NullImageDescriptor(value); })));
			if (idle_selection) {
				snapshot.images.resize(first_child);
				specialization.images.resize(first_view);
				snapshot.flattened_srt.resize(mapping_words);
				snapshot.images[i] = {.dword_count = 8u};
				AppendIdleCandidates(snapshot.flattened_srt, snapshot.images, specialization.images,
				                     std::span(fixed_layout->images), i, 8u, fixed.keys);
			}
		} else {
			if (!evaluate(image.source, snapshot.images[i])) {
				return false;
			}
			if (!WalkedImageActive(program, active_view) ||
			    !ValidImageDescriptor(snapshot.images[i], image.r128)) {
				snapshot.images[i].dwords.fill(0);
			}
		}
	}
	snapshot.samplers.resize(program.info.samplers.size());
	specialization.samplers.assign(program.info.samplers.size(), {});
	for (uint32_t i = 0; i < snapshot.samplers.size(); ++i) {
		const auto base_index =
		    i < program.info.samplers.size() ? i : specialization.samplers[i].indirect_root;
		if (base_index >= program.info.samplers.size()) return false;
		if (i < program.info.samplers.size() && program.info.samplers[i].runtime_descriptor) {
			snapshot.samplers[i] = {.dword_count = 4u};
			continue;
		}
		if (i < program.info.samplers.size()) {
			auto source = program.info.samplers[i].source;
			const auto* descriptor = Source(program, source);
			if (descriptor == nullptr) return false;
			const auto* indirect = descriptor->indirect_descriptor ? &*descriptor->indirect_descriptor : nullptr;
			if (indirect != nullptr && indirect->sources.empty()) {
				snapshot.samplers[i] = {.dword_count = 4u};
				const auto fixed = fixed_layout != nullptr
				                       ? GenericCandidates(std::span(fixed_layout->samplers), i) : FixedCandidates {};
				if (!WalkedActive(program, source)) {
					if (fixed.keys != 0u)
						AppendIdleCandidates(snapshot.flattened_srt, snapshot.samplers, specialization.samplers,
						                     std::span(fixed_layout->samplers), i, 4u, fixed.keys);
				} else if (!MaterializeIndirectDescriptor(
				        program, source, i, 4u, 4u, observed, snapshot, snapshot.samplers,
				        specialization.samplers,
				        [](DescriptorValue&) { return true; }, fixed.keys, fixed.children)) {
					t_generic_sampler_failure = fixed_layout != nullptr && !t_fixed_form_overflow;
					if (fixed.keys != 0u) return false;
					t_indirect_sampler_failure = true;
					return resource_failed("sampler", i, source, snapshot.samplers.size());
				}
			} else {
				if (indirect != nullptr) source = indirect->sources[0];
				if (!evaluate(source, snapshot.samplers[i])) return false;
			}
		}
		if (program.info.samplers[base_index].gather_lod) {
			const auto control = snapshot.samplers[i].dwords[2];
			const auto filter = (control >> 26u) & 3u;
			const auto perf_mip = (snapshot.samplers[i].dwords[1] >> 24u) & 15u;
			if (filter > 2u || (filter != 0u && (control & 0xfffffu) != 0u) ||
			    (filter == 2u && perf_mip != 0u)) {
				return SpecializationFail(
				    "explicit-LOD gather requires None, unbiased Point, or unbiased Linear without mip snapping");
			}
		}
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		if (heap_words[i] != UINT32_MAX && graphics &&
		    (!GraphicsHeapViewable(program, i, snapshot) ||
		     !FillComputeHeapImage(program, i, heap_words[i], observed, snapshot, specialization)))
			return GraphicsImageExact(program, i);
		if (heap_words[i] != UINT32_MAX && !graphics &&
		    !FillComputeHeapImage(program, i, heap_words[i], observed, snapshot, specialization)) {
			t_exact_heap_images.push_back(i);
			return false;
		}
		if (banked[i] == 2u) {
			if (!FillGraphicsAtomicImage(program, i, snapshot, specialization)) return GraphicsImageExact(program, i);
			continue;
		}
		if (banked[i] != 0u && graphics && !GraphicsBankViewable(program, i)) return GraphicsImageExact(program, i);
		if (banked[i] != 0u) FillComputeBankImage(program, i, snapshot, specialization);
	}
#if defined(ANYPS5_KYTY)
	for (const auto i: deferred_heaps) {
		const auto&     indirect = *Source(program, program.info.images[i].source)->indirect_descriptor;
		DescriptorValue table;
		ImageHeapView   heap_view;
		DescriptorValue exemplar;
		if (!WalkedDescriptor(program, indirect.table_source, table) ||
		    !AcquireImageTableHeap(program, indirect, table, i, observed, snapshot, nullptr, heap_view, exemplar, true))
			return false;
		WriteHeapWords(snapshot.flattened_srt, specialization.images[i].indirect_mapping_offset, heap_view);
	}
	for (const auto i: deferred_tables) {
		const auto&     indirect = *Source(program, program.info.images[i].source)->indirect_descriptor;
		DescriptorValue table;
		if (!WalkedDescriptor(program, indirect.table_source, table)) {
			return false;
		}
		const bool use_table = (t_fallback_forms && !prefer_heap_tables) ||
		                       (i < views.size() && views[i].table_capacity != 0);
		const ImageTableSnapshot* captured = nullptr;
		if (natural != nullptr && original != nullptr && i < views.size() && views[i].heap &&
		    natural->images[i].table < original->image_tables.size()) {
			captured = original->image_tables[natural->images[i].table].get();
		}
		if (!use_table) {
			if (MaterializeImageTableHeap(program, indirect, table, i, observed, snapshot, specialization, captured)) continue;
			if (unavailable_heap != nullptr && i < views.size() && views[i].heap) {
				*unavailable_heap = i;
				return false;
			}
		}
		if (!MaterializeImageTable(program, indirect, table, i, observed, snapshot, specialization,
		                           previous_tables, table_mappings)) return false;
	}
#endif
	FlushRecordBlocks(snapshot.flattened_srt);
	if (has_selected_store) {
		for (size_t i = 0; i < snapshot.buffers.size(); ++i) {
			const auto root = i < program.info.buffers.size() ? i : specialization.buffers[i].indirect_root;
			if (!program.info.buffers[root].written) continue;
			ShaderBufferResource dest;
			if (!DecodeBufferDescriptor(snapshot.buffers[i], dest)) return false;
			const auto begin = dest.Base48();
			const auto size = dest.GetSize();
			if (begin == 0u || size == 0u) continue;
			for (const auto [address, bytes]: snapshot.specialization_reads) {
				if (bytes && begin < address + bytes && address < begin + size)
					return program_failed("selected buffer write overlaps captured descriptor or selector data");
			}
		}
	}
	snapshot.user_data.assign(runtime.user_data.begin(), runtime.user_data.end());
	return BuildResourceSpecialization(program, snapshot, specialization, t_fixed_images);
}

bool MaterializeResources(const ResourcePlan& program, const SrtRuntime& runtime,
                          ResourceSnapshot& snapshot, ResourceSpecialization& specialization) {
	return MaterializeResourcesForViews(program, runtime, snapshot, specialization, {});
}

static bool StoresAtRunTimeFormat(const Format::BufferFormatInfo& format) {
	if (format.component_count == 0u || format.packed_bitfield || format.byte_size == 0u) return false;
	const auto bits = format.component_bits[0];
	if (bits != 8u && bits != 16u && bits != 32u) return false;
	for (uint32_t component = 1; component < format.component_count; ++component)
		if (format.component_bits[component] != bits) return false;
	switch (format.type) {
		case Format::ComponentType::Uint:
		case Format::ComponentType::Sint: return true;
		case Format::ComponentType::Uscaled:
		case Format::ComponentType::Sscaled: return bits != 32u;
		case Format::ComponentType::Float: return bits != 8u;
		case Format::ComponentType::Unorm:
		case Format::ComponentType::Snorm: return bits != 32u;
		default: return false;
	}
}

static bool EncodableFormattedAccesses(const ResourcePlan& plan, uint32_t index) {
	return std::ranges::none_of(plan.memory_info, [&](const MemoryInfo& mem) {
		return mem.kind == ResourceKind::Buffer && mem.resource == index && mem.formatted && !mem.typed &&
		       mem.data_bits != 32u && mem.data_bits != 16u;
	});
}

static bool ReadFallbackBufferFormat(const ResourcePlan& plan, const ResourceSnapshot& snapshot, uint32_t index,
                                     ResourceSpecialization::Buffer& buffer) {
	if (!DirectBufferSlot(plan, index, buffer) || index >= snapshot.buffers.size() ||
	    index >= plan.buffer_vector_access.size() || !plan.buffer_vector_access[index]) return false;
	const auto& resource = plan.info.buffers[index];
	if (!resource.formatted || resource.atomic || resource.scalar || (buffer.packed_stride & (1u << 14u)) != 0u ||
	    (resource.written && !EncodableFormattedAccesses(plan, index))) return false;
	ShaderBufferResource descriptor;
	if (!DecodeBufferDescriptor(snapshot.buffers[index], descriptor) ||
	    ((descriptor.Base48() | descriptor.GetSize()) & 3u) != 0u ||
	    (buffer.zero_stride_oob && descriptor.NumRecords() != 0u)) return false;
	const auto format = Format::GetFormatInfo(descriptor.Format());
	if (descriptor.NumRecords() != 0u && format.type == Format::ComponentType::Unknown) return false;
	if (resource.written && descriptor.NumRecords() != 0u && !StoresAtRunTimeFormat(format)) return false;
	const auto components = FormattedReadComponents(plan, index);
	if (!components && (!resource.written || resource.read)) return false;
	if (format.type != Format::ComponentType::Unknown) {
		for (uint32_t i = 0; i < 4; ++i) {
			if ((components & (1u << i)) != 0 &&
			    Format::ResolveFormattedSource(format, GetDstSel(descriptor.DstSelXYZW(), i)).kind ==
			        Format::FormattedSourceKind::Invalid) return false;
		}
	}
	buffer.packed_stride = RuntimeStrideKey(buffer.packed_stride) | RuntimeBufferFormat;
	buffer.zero_stride_oob = false;
	buffer.scalar_empty = false;
	buffer.descriptor_format = Prospero::BufferFormat::kInvalid;
	buffer.descriptor_swizzle = DstSel(4, 5, 6, 7);
	return true;
}

#if defined(ANYPS5_KYTY)
static bool RecordedPopulatedBuffer(const ResourcePlan& plan, uint32_t index, ResourceSpecialization::Buffer& form) {
	constexpr uint32_t recorded =
	    BufferStrideMask | (1u << 14u) | (3u << 16u) | (1u << 20u) | StructuredBufferBounds | ExactBufferBounds;
	if (!DirectBufferSlot(plan, index, form) || form.zero_stride_oob || form.scalar_empty ||
	    (form.packed_stride & ~recorded) != 0u) {
		return false;
	}
	if (ReadsStrideAtRunTime(plan, index, form)) form.packed_stride = RuntimeStrideKey(form.packed_stride);
	return true;
}

static void TakeKnownPopulatedBuffer(const ResourcePlan& plan, const ResourceSnapshot& snapshot, uint32_t index,
                                     std::span<const ResourceSpecialization* const> known,
                                     ResourceSpecialization::Buffer&                buffer) {
	using Form = std::pair<ResourceSpecialization::Buffer, uint32_t>;
	std::vector<Form> forms;
	for (const auto* other: known) {
		if (other == nullptr || other->buffers.size() <= index) continue;
		auto form = other->buffers[index];
		if (!RecordedPopulatedBuffer(plan, index, form) || !EmptyBufferServes(plan, snapshot, index, buffer, form)) continue;
		const auto found = std::ranges::find(forms, form, &Form::first);
		if (found == forms.end()) {
			forms.emplace_back(form, 1u);
		} else {
			++found->second;
		}
	}
	if (const auto best = std::ranges::max_element(forms, {}, &Form::second); best != forms.end()) buffer = best->first;
}

static bool OneNarrowFormat(const ResourcePlan& plan, uint32_t index, std::span<const ResourceSpecialization* const> known,
                            const ResourceSpecialization::Buffer& live) {
	std::optional<Prospero::BufferFormat> format;
	bool                                  single = true;
	const auto note = [&](ResourceSpecialization::Buffer form) {
		if (!RecordedPopulatedBuffer(plan, index, form) ||
		    Format::GetFormatInfo(form.descriptor_format).type == Format::ComponentType::Unknown) {
			return;
		}
		single = single && (!format || *format == form.descriptor_format);
		format = form.descriptor_format;
	};
	note(live);
	for (const auto* other: known) {
		if (other != nullptr && index < other->buffers.size()) note(other->buffers[index]);
	}
	return single && format && (Format::GetFormatInfo(*format).byte_size & 3u) != 0u;
}

static void ChooseFallbackBuffer(const ResourcePlan& plan, const ResourceSnapshot& snapshot, uint32_t index,
                                 std::span<const ResourceSpecialization* const> known,
                                 ResourceSpecialization::Buffer&                buffer) {
	const bool store_only =
	    index < plan.info.buffers.size() && plan.info.buffers[index].written && !plan.info.buffers[index].read;
	if ((store_only || !OneNarrowFormat(plan, index, known, buffer)) && ReadFallbackBufferFormat(plan, snapshot, index, buffer))
		return;
	if (buffer.zero_stride_oob || buffer.scalar_empty) TakeKnownPopulatedBuffer(plan, snapshot, index, known, buffer);
}
#endif

constexpr uint64_t FallbackCandidateBudget = 4096u;

static std::vector<uint32_t> RecordedCandidateSlots(const ResourcePlan& program,
                                                    std::span<const ResourceSpecialization* const> known) {
	const auto            roots = program.info.images.size();
	std::vector<uint32_t> slots(roots, 0u);
	for (const auto* other: known) {
		if (other == nullptr || other->images.size() < roots) continue;
		const auto children = std::span(other->images).subspan(roots);
		for (uint32_t root = 0; root < roots; ++root) {
			const auto& image = other->images[root];
			if (image.indirect_root != root || image.heap || image.table_capacity != 0u) continue;
			const auto count = std::ranges::count(children, root, &ResourceSpecialization::Image::indirect_root);
			slots[root] = std::max(slots[root], static_cast<uint32_t>(count));
		}
	}
	uint64_t doubled = 0;
	for (const auto count: slots)
		if (count != 0u) doubled += std::bit_ceil(uint64_t {count} * 2u + 1u) - 1u;
	for (auto& count: slots) {
		if (count == 0u) continue;
		count = static_cast<uint32_t>(doubled <= FallbackCandidateBudget ? std::bit_ceil(uint64_t {count} * 2u + 1u) - 1u
		                                                                 : std::bit_ceil(uint64_t {count} + 1u) - 1u);
	}
	return slots;
}

static bool WidenFallbackTables(const ResourcePlan& program, ResourceSpecialization& shape,
                                std::span<const ResourceSpecialization* const> known) {
	const bool runtime_tables = RuntimeImageTableLimit() != 0u;
	const auto roots = std::min(program.info.images.size(), shape.images.size());
	if (runtime_tables) {
		for (uint32_t root = 0; root < roots; ++root) {
			auto& image = shape.images[root];
			if (image.table_capacity != 0u && !image.fmask &&
			    program.info.images[root].resource_class == ImageResourceClass::Sampled)
				image.table_capacity = RuntimeTableCapacity;
		}
	}
	const auto fixed = [&](const ResourceSpecialization::Image& image) {
		return image.table_capacity != 0u && image.table_capacity != RuntimeTableCapacity;
	};
	constexpr uint64_t Budget = 245760u;
	std::map<uint32_t, std::pair<uint32_t, uint32_t>> capacities;
	for (uint32_t root = 0; root < roots; ++root) {
		const auto& image = shape.images[root];
		if (!fixed(image)) continue;
		auto& [own, recorded] = capacities[image.table];
		own                   = std::max(own, image.table_capacity);
		for (const auto* other: known) {
			if (other != nullptr && root < other->images.size() && fixed(other->images[root]))
				recorded = std::max(recorded, other->images[root].table_capacity);
		}
	}
	if (capacities.empty()) return true;
	const auto capacity = [&](uint32_t table, uint32_t factor, bool use_recorded) {
		const auto& [own, recorded] = capacities[table];
		const uint64_t scaled       = uint64_t {own} * (factor == 0u ? 2u : factor);
		const uint64_t base         = use_recorded ? std::max<uint64_t>(scaled, recorded) : scaled;
		if (factor == 0u && base >= ImageTableEntryLimit / 2u) return ImageTableEntryLimit;
		return static_cast<uint32_t>(std::min<uint64_t>(base, ImageTableEntryLimit));
	};
	uint64_t direct = 0u;
	std::set<std::tuple<uint32_t, DescriptorBindingKind, bool>> bindings;
	for (uint32_t index = 0; index < shape.images.size(); ++index) {
		const auto& image = shape.images[index];
		const auto root = index < roots ? index : image.indirect_root;
		if (root >= roots || program.info.images[root].resource_class != ImageResourceClass::Sampled ||
		    image.heap || image.fmask) continue;
		direct += image.mip_count;
		if (!fixed(image)) continue;
		auto resource = program.info.images[root];
		resource.dimension = image.dimension;
		resource.cube = image.cube;
		resource.numeric_class = image.numeric_class;
		const auto kind = DescriptorBindingForImage(resource);
		if (!kind.has_value()) return false;
		bindings.emplace(image.table, *kind, image.skip_degamma);
	}
	const auto sampled = [&](uint32_t factor, bool use_recorded) {
		uint64_t total = direct;
		for (const auto& binding: bindings) total += capacity(std::get<0>(binding), factor, use_recorded);
		return total;
	};
	uint32_t factor = 1u;
	bool use_recorded = true;
	if (sampled(0u, true) <= Budget) {
		factor = 0u;
	} else if (sampled(2u, true) <= Budget) {
		factor = 2u;
	} else if (sampled(1u, true) > MaxFallbackSampledImages) {
		use_recorded = false;
		if (sampled(1u, false) > MaxFallbackSampledImages) return false;
	}
	for (uint32_t root = 0; root < roots; ++root) {
		auto& image = shape.images[root];
		if (fixed(image)) image.table_capacity = capacity(image.table, factor, use_recorded);
	}
	return true;
}

static uint32_t BankKind(Prospero::TextureNumericClass numeric, bool cube) {
	return 1u + static_cast<uint32_t>(numeric) * 2u + (cube ? 1u : 0u);
}

static uint32_t BankKind(const ResourceSpecialization::Image& view) {
	return BankKind(view.numeric_class, view.cube);
}

static std::vector<uint32_t> BankKinds(const ImageResource& image) {
	if (image.resource_class == ImageResourceClass::Storage && image.atomic)
		return {BankKind(Prospero::TextureNumericClass::Uint, false)};
	if (image.resource_class == ImageResourceClass::Storage)
		return {BankKind(Prospero::TextureNumericClass::Float, false), BankKind(Prospero::TextureNumericClass::Uint, false)};
	return GenericHeapKinds(image);
}

static bool BankableImage(const ResourcePlan& program, const ResourceSpecialization::Image& view, uint32_t index) {
	if (index >= program.info.images.size()) return false;
	const auto& image  = program.info.images[index];
	const auto* source = Source(program, image.source);
	const bool  sampled = image.resource_class == ImageResourceClass::Sampled && !image.written;
	const bool  storage = image.resource_class == ImageResourceClass::Storage && !image.depth_compare;
	return source != nullptr && !source->indirect_descriptor && view.indirect_root == ImageResource::NoIndirectImage &&
	       !view.heap && view.table_capacity == 0u && !view.fmask &&
	       view.conversion_format != Prospero::BufferFormat::k11_11_10UNorm && (sampled || storage) && !image.atomic &&
	       !image.r128 && image.mip_mode == ImageMipMode::None && image.paired_view == ImageResource::NoIndirectImage &&
	       image.dimension != Decoder::ImageDimension::Unknown && BankKinds(image).size() > 1u;
}

static ResourceSpecialization::Image BankArm(const ImageResource& image, uint32_t kind) {
	ResourceSpecialization::Image arm;
	arm.numeric_class = static_cast<Prospero::TextureNumericClass>((kind - 1u) / 2u);
	arm.cube          = ((kind - 1u) & 1u) != 0u;
	arm.dimension     = arm.cube ? Decoder::ImageDimension::Dim2DArray : image.dimension;
	return arm;
}

static uint32_t BankBits(ResourceSpecialization::Image& view) {
	uint32_t bits = ShaderImageIdentitySwizzle << ImageBankSwizzleShift;
	if (view.numeric_class == Prospero::TextureNumericClass::Float) {
		if (view.srgb_decode == Prospero::BufferFormat::k8Srgb) bits |= ImageBankSrgb8;
		if (view.srgb_decode == Prospero::BufferFormat::k8_8Srgb) bits |= ImageBankSrgb88;
		if ((bits & (ImageBankSrgb8 | ImageBankSrgb88)) != 0u) view.srgb_decode = Prospero::BufferFormat::kInvalid;
		if (view.skip_degamma) bits |= ImageBankSkipDegamma;
		view.skip_degamma = false;
	}
	return bits;
}

static void BankDirectImages(const ResourcePlan& program, ResourceSnapshot& snapshot,
                             ResourceSpecialization& specialization) {
	if (snapshot.images.size() != specialization.images.size()) return;
	const auto roots = std::min<size_t>(program.info.images.size(), specialization.images.size());
	for (uint32_t root = 0; root < roots; ++root) {
		auto first = specialization.images[root];
		if (!BankableImage(program, first, root)) continue;
		const auto& image = program.info.images[root];
		const auto  kinds = BankKinds(image);
		const auto  bits  = BankBits(first);
		const auto  own   = std::ranges::find(kinds, BankKind(first));
		if (own == kinds.end() || !(BankArm(image, *own) == first)) continue;
		const auto descriptor = snapshot.images[root];
		const auto chosen     = static_cast<uint32_t>(own - kinds.begin());
		for (uint32_t arm = 0; arm < kinds.size(); ++arm) {
			auto view                    = BankArm(image, kinds[arm]);
			view.indirect_root           = root;
			view.indirect_mapping_offset = RuntimeImageBank;
			const auto value = arm == chosen ? descriptor : DescriptorValue {.dword_count = descriptor.dword_count};
			if (arm == 0u) {
				specialization.images[root] = view;
				snapshot.images[root]       = value;
			} else {
				specialization.images.push_back(view);
				snapshot.images.push_back(value);
			}
		}
		if (snapshot.graphics_image_banks.size() <= root) snapshot.graphics_image_banks.resize(root + 1u, 0u);
		snapshot.graphics_image_banks[root] = chosen | bits;
	}
}

bool ComputeBankImage(const ResourcePlan& plan, uint32_t index) {
	if (plan.stage != ShaderType::Compute || index >= plan.info.images.size()) return false;
	const auto& image = plan.info.images[index];
	if (image.resource_class != ImageResourceClass::Storage || image.cube || image.atomic64 || image.depth_compare || image.r128 ||
	    image.paired_view != ImageResource::NoIndirectImage ||
	    image.dimension == Decoder::ImageDimension::Unknown || image.source >= plan.descriptor_sources.size())
		return false;
	const auto& source = plan.descriptor_sources[image.source];
	return !source.indirect_descriptor && source.dword_count == 8u;
}

template <class Emit>
static void ComputeBankForms(const ImageResource& image, uint32_t index, Emit&& emit) {
	for (const auto kind: BankKinds(image)) {
		auto view                    = BankArm(image, kind);
		view.indirect_root           = index;
		view.indirect_mapping_offset = RuntimeImageBank;
		if (image.mip_mode == ImageMipMode::Dynamic) view.mip_count = ImageBankMipViews;
		emit(view);
	}
}

void AddComputeBankImage(const ResourcePlan& plan, uint32_t index, ResourceSnapshot& snapshot,
                         ResourceSpecialization& specialization) {
	bool root = true;
	ComputeBankForms(plan.info.images[index], index, [&](const ResourceSpecialization::Image& view) {
		if (std::exchange(root, false)) {
			MarkFixedImage(index);
			specialization.images[index] = view;
			snapshot.images[index]       = {.dword_count = 8u};
			return;
		}
		MarkFixedImage(specialization.images.size());
		specialization.images.push_back(view);
		snapshot.images.push_back({.dword_count = 8u});
	});
}

void ReadComputeImagesAtRunTime(const ResourcePlan& plan, ResourceSpecialization& specialization, uint32_t call_words) {
	const auto roots = static_cast<uint32_t>(plan.info.images.size());
	if (plan.stage != ShaderType::Compute || specialization.images.size() < roots) return;
	const auto fixed = ComputeDataImages(plan, specialization);
	if (std::ranges::none_of(fixed, [](uint8_t kind) { return kind != 0u; })) return;
	std::vector<ResourceSpecialization::Image> images(specialization.images.begin(), specialization.images.begin() + roots);
	std::vector<ResourceSpecialization::Image> appended;
	auto offset = static_cast<uint32_t>(plan.srt_reads.size()) + call_words;
	for (uint32_t root = 0; root < roots; ++root) {
		if (fixed[root] != 1u) continue;
		bool first = true;
		ComputeHeapForms(plan.info.images[root], root, offset, [&](const ResourceSpecialization::Image& form) {
			if (std::exchange(first, false)) images[root] = form;
			else appended.push_back(form);
		});
		offset += 3u;
	}
	for (uint32_t root = 0; root < roots; ++root) {
		if (fixed[root] != 2u) continue;
		bool first = true;
		ComputeBankForms(plan.info.images[root], root, [&](const ResourceSpecialization::Image& form) {
			if (std::exchange(first, false)) images[root] = form;
			else appended.push_back(form);
		});
	}
	for (size_t index = roots; index < specialization.images.size(); ++index) {
		const auto root = specialization.images[index].indirect_root;
		if (root < roots && fixed[root] != 0u) continue;
		appended.push_back(specialization.images[index]);
	}
	images.insert(images.end(), appended.begin(), appended.end());
	specialization.images = std::move(images);
}

void ReadComputeMipCountsAtRunTime(const ResourcePlan& plan, ResourceSpecialization& specialization) {
	const auto roots = static_cast<uint32_t>(plan.info.images.size());
	for (uint32_t index = 0; index < specialization.images.size(); ++index) {
		auto& view = specialization.images[index];
		if (ReadsMipCountAtRunTime(plan, index < roots ? index : view.indirect_root)) view.mip_count = ImageBankMipViews;
	}
}

void NormalizeComputeRecipe(const ResourcePlan& plan, ResourceSpecialization& specialization, uint32_t call_words) {
	ReadComputeMipCountsAtRunTime(plan, specialization);
	ReadComputeBufferAddressesAtRunTime(plan, specialization);
	ReadComputeImagesAtRunTime(plan, specialization, call_words);
}

static bool ComputeSelectionSource(const ResourcePlan& plan, uint32_t source) {
	if (source >= plan.descriptor_sources.size() || !plan.descriptor_sources[source].indirect_descriptor) return false;
	const auto& indirect = *plan.descriptor_sources[source].indirect_descriptor;
	if (indirect.pointer_table) return indirect.pointer_table->buffer;
	return !indirect.table_array && (!IsBoundedDescriptorTable(plan, indirect) || indirect.selector.has_value());
}

template <class View>
static std::optional<uint32_t> SearchedListEnd(const View& view) {
	if (view.indirect_search_iterations == 0u) return std::nullopt;
	return view.indirect_mapping_offset + 1u + (2u << (view.indirect_search_iterations - 1u));
}

void AddComputeSelectionForms(const ResourcePlan& plan, ResourceSpecialization& specialization, uint32_t call_words) {
	const auto roots = static_cast<uint32_t>(plan.info.images.size());
	if (plan.stage != ShaderType::Compute || specialization.images.size() < roots ||
	    specialization.buffers.size() < plan.info.buffers.size())
		return;
	const auto data   = ComputeDataImages(plan, specialization);
	auto       offset = static_cast<uint32_t>(plan.srt_reads.size()) + call_words;
	for (uint32_t root = 0; root < roots; ++root) {
		if (!ComputeHeapImage(plan, root) || data[root] != 1u) continue;
		const auto& view = specialization.images[root];
		if (!view.heap || view.indirect_root != root || view.indirect_mapping_offset != offset) return;
		offset += 3u;
	}
	for (uint32_t index = 0; index < plan.info.buffers.size(); ++index) {
		const auto& buffer = specialization.buffers[index];
		if (buffer.indirect_root != index) continue;
		const auto end = SearchedListEnd(buffer);
		if (!end || buffer.indirect_mapping_offset != offset) return;
		offset = *end;
	}
	const auto indirect = [&](uint32_t root) -> const DescriptorSource::IndirectDescriptor* {
		const auto source = plan.info.images[root].source;
		return source < plan.descriptor_sources.size() && plan.descriptor_sources[source].indirect_descriptor
		           ? &*plan.descriptor_sources[source].indirect_descriptor : nullptr;
	};
	const auto keys  = static_cast<uint32_t>(g_compute_indirect_keys.load(std::memory_order_relaxed));
	const auto views = g_compute_indirect_images.load(std::memory_order_relaxed);
	auto       shape = specialization.images;
	std::vector<std::vector<ResourceSpecialization::Image>> children(roots);
	bool forms = false;
	for (uint32_t root = 0; root < roots; ++root) {
		const auto* table = indirect(root);
		if (data[root] != 0u || table == nullptr || table->table_array) continue;
		auto& view = shape[root];
		if (view.indirect_root == root) {
			const auto end = SearchedListEnd(view);
			if (forms || view.heap || !end || view.indirect_mapping_offset != offset) return;
			offset = *end;
			continue;
		}
		if (view.indirect_root != ImageResource::NoIndirectImage || !ComputeSelectionSource(plan, plan.info.images[root].source))
			continue;
		auto child                      = view;
		child.indirect_root             = root;
		view.indirect_root              = root;
		view.indirect_mapping_offset    = offset;
		view.indirect_search_iterations = std::bit_width(keys);
		children[root].assign(views - 1u, child);
		offset += 1u + keys * 2u;
		forms = true;
	}
	if (!forms) return;
	for (uint32_t index = 0; index < plan.info.samplers.size() && index < specialization.samplers.size(); ++index) {
		if (specialization.samplers[index].indirect_root == index) return;
	}
	for (uint32_t root = 0; root < roots; ++root) {
		const auto* table = indirect(root);
		const auto& view  = specialization.images[root];
		if (table != nullptr && table->table_array &&
		    (view.indirect_root != ImageResource::NoIndirectImage || view.heap || view.table != ImageResource::NoImageTable ||
		     view.table_capacity != 0u))
			return;
	}
	for (const auto& added: children) shape.insert(shape.end(), added.begin(), added.end());
	specialization.images = std::move(shape);
}

template <class Views, class Padded>
static void PadSelectionLists(Views& views, size_t roots, size_t floor, Padded&& padded) {
	if (views.size() < roots) return;
	for (size_t root = 0; root < roots; ++root) {
		if (views[root].indirect_root != root || !padded(static_cast<uint32_t>(root), views[root])) continue;
		size_t children = 0;
		size_t last     = 0;
		for (size_t index = roots; index < views.size(); ++index) {
			if (views[index].indirect_root != root) continue;
			++children;
			last = index;
		}
		if (children == 0u) continue;
		const auto total = std::max(floor, std::bit_ceil(children + 1u));
		if (children + 1u >= total) continue;
		const auto child = views[last];
		views.insert(views.begin() + static_cast<std::ptrdiff_t>(last + 1u), total - 1u - children, child);
	}
}

void PadComputeSelections(const ResourcePlan& plan, ResourceSpecialization& specialization) {
	if (plan.stage != ShaderType::Compute) return;
	const auto floor = g_compute_indirect_images.load(std::memory_order_relaxed);
	const auto indirect = [&](uint32_t source) -> const DescriptorSource::IndirectDescriptor* {
		return source < plan.descriptor_sources.size() && plan.descriptor_sources[source].indirect_descriptor
		           ? &*plan.descriptor_sources[source].indirect_descriptor : nullptr;
	};
	PadSelectionLists(specialization.images, plan.info.images.size(), floor,
	                  [&](uint32_t root, const ResourceSpecialization::Image& view) {
		                  const auto* table = indirect(plan.info.images[root].source);
		                  return table != nullptr && !table->table_array && !view.heap &&
		                         view.indirect_mapping_offset != RuntimeImageBank;
	                  });
	PadSelectionLists(specialization.buffers, plan.info.buffers.size(), floor,
	                  [&](uint32_t root, const ResourceSpecialization::Buffer&) {
		                  return indirect(plan.info.buffers[root].source) != nullptr;
	                  });
	PadSelectionLists(specialization.samplers, plan.info.samplers.size(), floor,
	                  [&](uint32_t root, const ResourceSpecialization::Sampler& view) {
		                  const auto* table = indirect(plan.info.samplers[root].source);
		                  return table != nullptr && ((table->pointer_table && table->pointer_table->buffer) ||
		                                              view.indirect_search_iterations == 0u);
	                  });
}

static uint32_t StorageArm(const ImageResource& image, const DescriptorValue& value, uint32_t& swizzle) {
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	if (image.atomic && format != Prospero::BufferFormat::k32UInt && format != Prospero::BufferFormat::k32SInt) return UINT32_MAX;
	const auto raw_sint   = RawSignedStorageFormat(image, format);
	auto       conversion = ImageConversionFormat(format);
	if (raw_sint != Prospero::BufferFormat::kInvalid && raw_sint != Prospero::BufferFormat::k32UInt) conversion = format;
	auto numeric = Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (raw_sint != Prospero::BufferFormat::kInvalid) numeric = Prospero::TextureNumericClass::Uint;
	if (DescriptorIsCube(value) || DescriptorDimension(value, image.dimension) != image.dimension ||
	    Prospero::IsFmaskTextureFormat(format) || conversion != Prospero::BufferFormat::kInvalid ||
	    (numeric != Prospero::TextureNumericClass::Float && numeric != Prospero::TextureNumericClass::Uint))
		return UINT32_MAX;
	swizzle         = CanonicalStorageSwizzle(DescriptorImageSwizzle(value), format);
	const auto kinds = BankKinds(image);
	const auto arm   = std::ranges::find(kinds, BankKind(numeric, false));
	return arm == kinds.end() ? UINT32_MAX : static_cast<uint32_t>(arm - kinds.begin());
}

bool ComputeImageViewable(const ResourcePlan& plan, uint32_t index) {
	const auto& image  = plan.info.images[index];
	const auto& source = plan.descriptor_sources[image.source];
	DescriptorValue value {.dword_count = 8u};
	if (source.indirect_descriptor || !WalkedActive(plan, image.source) || !WalkedImageActive(plan, ActiveView(plan, index)) ||
	    !WalkedDescriptor(plan, image.source, value) || NullImageDescriptor(value) || !ValidImageDescriptor(value, image.r128))
		return true;
	uint32_t   swizzle = 0;
	const auto kinds   = GenericHeapKinds(image);
	const bool viewable = image.resource_class == ImageResourceClass::Storage
	                          ? StorageArm(image, value, swizzle) != UINT32_MAX
	                          : std::ranges::find(kinds, ComputeHeapKind(image, value)) != kinds.end();
	if (!viewable) {
		static std::mutex                                mutex;
		static std::set<std::pair<uint64_t, uint32_t>> reported;
		const auto                                     format = (value.dwords[1] >> 20u) & 0x1ffu;
		bool                                           first  = false;
		{
			std::lock_guard lock(mutex);
			first = reported.emplace(plan.shader_hash, index).second;
		}
		if (first)
			std::fprintf(stderr,
			             "[kyty] compute shader 0x%016llx: image %u of format %u has no %s arm and takes the exact path\n",
			             static_cast<unsigned long long>(plan.shader_hash), index, format,
			             image.atomic ? "atomic bank" : image.resource_class == ImageResourceClass::Storage ? "storage bank" : "heap");
	}
	return viewable;
}

bool ComputeImageViewHeapable(const ResourcePlan& plan, uint32_t index, const ResourceSpecialization::Image& view) {
	const auto& image = plan.info.images[index];
	if (view.fmask || view.conversion_format != Prospero::BufferFormat::kInvalid) return false;
	if (image.resource_class == ImageResourceClass::Storage)
		return !view.cube && view.dimension == image.dimension && view.mip_count <= ImageBankMipViews &&
		       (view.numeric_class == Prospero::TextureNumericClass::Uint ||
		        (view.numeric_class == Prospero::TextureNumericClass::Float && !image.atomic));
	const bool flat_2d = image.dimension == Decoder::ImageDimension::Dim2DArray &&
	                     view.dimension == Decoder::ImageDimension::Dim2D && !view.cube;
	if ((view.dimension != image.dimension && !flat_2d) ||
	    (view.cube && image.dimension != Decoder::ImageDimension::Dim2DArray) ||
	    (view.srgb_decode == Prospero::BufferFormat::k8Srgb && !g_host_r8_srgb_views.load(std::memory_order_relaxed)) ||
	    (view.srgb_decode == Prospero::BufferFormat::k8_8Srgb && !g_host_r8g8_srgb_views.load(std::memory_order_relaxed)))
		return false;
	return view.numeric_class == Prospero::TextureNumericClass::Float ||
	       (!image.depth_compare && (view.numeric_class == Prospero::TextureNumericClass::Uint ||
	                                 view.numeric_class == Prospero::TextureNumericClass::Sint));
}

std::vector<uint8_t> ComputeDataImages(const ResourcePlan& plan, const ResourceSpecialization& specialization) {
	const auto           roots = static_cast<uint32_t>(plan.info.images.size());
	std::vector<uint8_t> data(roots, 0u);
	for (uint32_t root = 0; root < roots; ++root)
		data[root] = ComputeHeapImage(plan, root) ? 1u : ComputeBankImage(plan, root) ? 2u : 0u;
	for (size_t index = 0; index < specialization.images.size(); ++index) {
		const auto root = index < roots ? static_cast<uint32_t>(index) : specialization.images[index].indirect_root;
		if (root >= roots || data[root] == 0u ||
		    plan.descriptor_sources[plan.info.images[root].source].indirect_descriptor)
			continue;
		if (!ComputeImageViewHeapable(plan, root, specialization.images[index])) data[root] = 0u;
	}
	return data;
}

void FillComputeBankImage(const ResourcePlan& plan, uint32_t index, ResourceSnapshot& snapshot,
                          const ResourceSpecialization& specialization) {
	const auto& image = plan.info.images[index];
	uint32_t    arms[2] {index, UINT32_MAX};
	for (size_t view = plan.info.images.size(); view < specialization.images.size(); ++view) {
		if (specialization.images[view].indirect_root == index) {
			arms[1] = static_cast<uint32_t>(view);
			break;
		}
	}
	if (snapshot.graphics_image_banks.size() <= index) snapshot.graphics_image_banks.resize(index + 1u, 0u);
	snapshot.graphics_image_banks[index] = ShaderImageIdentitySwizzle << ImageBankSwizzleShift;
	DescriptorValue value {.dword_count = 8u};
	if (!WalkedActive(plan, image.source) || !WalkedImageActive(plan, index) ||
	    !WalkedDescriptor(plan, image.source, value) || NullImageDescriptor(value) || !ValidImageDescriptor(value))
		return;
	uint32_t   swizzle = ShaderImageIdentitySwizzle;
	const auto chosen  = StorageArm(image, value, swizzle);
	if (chosen == UINT32_MAX || arms[chosen] == UINT32_MAX) return;
	snapshot.images[arms[chosen]]        = value;
	snapshot.graphics_image_banks[index] = chosen | (swizzle << ImageBankSwizzleShift);
}

bool MaterializeFallbackResources(const ResourcePlan& program, const SrtRuntime& runtime,
                                  ResourceSnapshot& snapshot, ResourceSpecialization& specialization,
                                  std::span<const ResourceSpecialization* const> known) {
	const bool buffer_failure  = t_indirect_buffer_failure;
	const bool sampler_failure = t_indirect_sampler_failure;
	const auto          slots = RecordedCandidateSlots(program, known);
	const FallbackForms fallback(slots);
	auto fallback_runtime = runtime;
	fallback_runtime.runtime_stride = true;
	bool ok = MaterializeResourcesForViews(program, fallback_runtime, snapshot, specialization, {});
	if (ok && !WidenFallbackTables(program, specialization, known)) {
		ResourceSnapshot       retry;
		ResourceSpecialization retry_shape;
		ok = RuntimeImageTableLimit() == 0u &&
		     MaterializeResourcesForViews(program, fallback_runtime, retry, retry_shape, {}, nullptr, nullptr,
		                                  nullptr, nullptr, true) &&
		     WidenFallbackTables(program, retry_shape, known);
		if (ok) {
			snapshot       = std::move(retry);
			specialization = std::move(retry_shape);
		}
	}
	if (ok) {
		for (uint32_t i = 0; i < specialization.buffers.size(); ++i) {
			if ((specialization.buffers[i].packed_stride & RuntimeBufferAddressing) != 0u) continue;
#if defined(ANYPS5_KYTY)
			ChooseFallbackBuffer(program, snapshot, i, known, specialization.buffers[i]);
#else
			ReadFallbackBufferFormat(program, snapshot, i, specialization.buffers[i]);
#endif
		}
		ReadTableMappingsAtRunTime(specialization, &snapshot);
		BankDirectImages(program, snapshot, specialization);
	}
	t_indirect_buffer_failure  = buffer_failure;
	t_indirect_sampler_failure = sampler_failure;
	return ok;
}

bool MaterializeGenericGraphics(const ResourcePlan& plan, const SrtRuntime& runtime, ResourceSnapshot& snapshot,
                                ResourceSpecialization& live, const ResourceSpecialization& generic) {
	if (plan.resource_tracking_complete && plan.srt_plan_complete && plan.descriptor_sources.empty() &&
	    plan.srt_reads.empty() && plan.source_reads.empty() && !plan.capture_specialization_reads &&
	    plan.uniform_fill.fill.kind == UniformFillKind::None && runtime.call_words.empty() &&
	    generic.buffers.empty() && generic.images.empty() && generic.samplers.empty()) {
		ReadySrtWalker(plan);
		if (runtime.user_data.size() < plan.srt_user_data) return false;
		snapshot = {};
		live = {};
		snapshot.user_data.assign(runtime.user_data.begin(), runtime.user_data.end());
		return true;
	}
	t_generic_graphics_refusal.clear();
	if (!MaterializeResourcesForViews(plan, runtime, snapshot, live, generic.images, nullptr, nullptr, &generic))
		return RefuseGenericGraphics(t_generic_graphics_refusal.empty() ? "materialization" : t_generic_graphics_refusal);
	return BindGenericGraphics(plan, snapshot, live, generic);
}

bool SpecializeDirectResources(const ResourcePlan& program, ResourceSnapshot& snapshot,
                               ResourceSpecialization& specialization) {
	if (snapshot.buffers.size() != program.info.buffers.size() ||
	    snapshot.images.size() != program.info.images.size() ||
	    snapshot.samplers.size() != program.info.samplers.size()) {
		return false;
	}
	specialization.buffers.assign(program.info.buffers.size(), {});
	for (uint32_t i = 0; i < snapshot.buffers.size(); ++i) {
		const auto& base   = program.info.buffers[i];
		const auto* source = Source(program, base.source);
		if (source == nullptr || source->indirect_descriptor.has_value() ||
		    base.indirect_root != BufferResource::NoIndirectBuffer) {
			return false;
		}
		auto&                descriptor_value = snapshot.buffers[i];
		ShaderBufferResource descriptor;
		if (!DecodeBufferDescriptor(descriptor_value, descriptor)) return false;
		if (descriptor.Type() != 0) {
			descriptor_value.dwords.fill(0);
			descriptor = {};
		}
		auto       packed_stride = descriptor.PackedStride();
		const auto stride        = packed_stride & 0x3fffu;
		const bool swizzle       = stride != 0u && ((packed_stride >> 14u) & 1u) != 0u;
		if (stride == 0u) {
			packed_stride &= ~((1u << 14u) | (3u << 16u));
		} else if (!swizzle) {
			packed_stride &= ~(3u << 16u);
		}
		if (stride != 0u && descriptor.OutOfBounds() == 0u) packed_stride |= StructuredBufferBounds;
		if (descriptor.OutOfBounds() == 3u) packed_stride |= ExactBufferBounds;
		auto& buffer              = specialization.buffers[i];
		buffer.packed_stride      = packed_stride;
		buffer.descriptor_format  = base.formatted ? descriptor.Format() : Prospero::BufferFormat::kInvalid;
		buffer.descriptor_swizzle = base.formatted ? descriptor.DstSelXYZW() : DstSel(4, 5, 6, 7);
		buffer.zero_stride_oob    = descriptor.OutOfBounds() == 0u && stride == 0u;
		buffer.scalar_empty       = base.scalar && descriptor.GetSize() == 0u;
		if (i < program.buffer_vector_access.size() && !program.buffer_vector_access[i]) {
			buffer.packed_stride   = 0u;
			buffer.zero_stride_oob = false;
		}
		if (i < program.buffer_feeds_descriptors.size() && !program.buffer_feeds_descriptors[i]) {
			buffer.scalar_empty = false;
		}
	}
	specialization.images.resize(program.info.images.size());
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& image  = program.info.images[i];
		const auto* source = Source(program, image.source);
		if (source == nullptr || source->indirect_descriptor.has_value() ||
		    image.indirect_root != ImageResource::NoIndirectImage || image.table_capacity != 0) {
			return false;
		}
		specialization.images[i] = {
		    .numeric_class     = image.numeric_class,
		    .dimension         = image.dimension,
		    .mip_count         = image.mip_count,
		    .conversion_format = image.conversion_format,
		    .shader_swizzle    = image.shader_swizzle,
		    .cube              = image.cube,
		};
		if (!ValidImageDescriptor(snapshot.images[i], image.r128)) snapshot.images[i].dwords.fill(0);
	}
	specialization.samplers.assign(program.info.samplers.size(), {});
	for (uint32_t i = 0; i < snapshot.samplers.size(); ++i) {
		const auto& sampler = program.info.samplers[i];
		const auto* source  = Source(program, sampler.source);
		if (source == nullptr || source->indirect_descriptor.has_value()) return false;
		if (sampler.gather_lod) {
			const auto control  = snapshot.samplers[i].dwords[2];
			const auto filter   = (control >> 26u) & 3u;
			const auto perf_mip = (snapshot.samplers[i].dwords[1] >> 24u) & 15u;
			if (filter > 2u || (filter != 0u && (control & 0xfffffu) != 0u) ||
			    (filter == 2u && perf_mip != 0u)) {
				return false;
			}
		}
	}
	return BuildResourceSpecialization(program, snapshot, specialization);
}

bool ImageDescriptorIsNull(const DescriptorValue& descriptor) {
	return NullImageDescriptor(descriptor);
}

bool BoundedTableDropsImage(const ImageResource& root, const DescriptorValue& descriptor) {
	return NullImageDescriptor(descriptor) || !ValidImageDescriptor(descriptor, root.r128) ||
	       DescriptorDimension(descriptor, root.dimension) != root.dimension;
}

uint32_t ImageHeapKind(const ImageResource& root, DescriptorValue& value) {
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	const auto tile = static_cast<Prospero::TileMode>((value.dwords[3] >> 20u) & 0x1fu);
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (NullImageDescriptor(value) || !ValidImageDescriptor(value, root.r128) ||
	    DescriptorDimension(value, root.dimension) != root.dimension ||
	    Prospero::IsFmaskTextureFormat(format) || format == Prospero::BufferFormat::k11_11_10UNorm ||
	    ImageConversionFormat(format) != Prospero::BufferFormat::kInvalid ||
	    (root.unfiltered_access_only && format == Prospero::BufferFormat::k16UInt &&
	     tile == Prospero::TileMode::kDepth) ||
	    numeric_class == Prospero::TextureNumericClass::Unsupported ||
	    (root.depth_compare && numeric_class != Prospero::TextureNumericClass::Float)) {
		value.dwords.fill(0u);
		return 0u;
	}
	return 1u + static_cast<uint32_t>(numeric_class) * 2u + (DescriptorIsCube(value) ? 1u : 0u);
}

uint32_t ComputeHeapKind(const ImageResource& root, DescriptorValue& value) {
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	if (!root.skip_degamma &&
	    ((format == Prospero::BufferFormat::k8Srgb && !g_host_r8_srgb_views.load(std::memory_order_relaxed)) ||
	     (format == Prospero::BufferFormat::k8_8Srgb && !g_host_r8g8_srgb_views.load(std::memory_order_relaxed)))) {
		value.dwords.fill(0u);
		return 0u;
	}
	if (root.dimension != Decoder::ImageDimension::Dim2DArray ||
	    DescriptorDimension(value, root.dimension) != Decoder::ImageDimension::Dim2D)
		return ImageHeapKind(root, value);
	auto flat      = root;
	flat.dimension = Decoder::ImageDimension::Dim2D;
	return ImageHeapKind(flat, value);
}

void SetHostSrgbViews(bool r8, bool r8g8) {
	g_host_r8_srgb_views.store(r8, std::memory_order_relaxed);
	g_host_r8g8_srgb_views.store(r8g8, std::memory_order_relaxed);
}

ImageResource ImageTableHeapProfile(const ImageResource& root, bool skip_degamma) {
	ImageResource profile;
	profile.resource_class         = ImageResourceClass::Sampled;
	profile.read                   = true;
	profile.heap                   = true;
	profile.numeric_class          = Prospero::TextureNumericClass::Float;
	profile.dimension              = root.dimension;
	profile.mip_mode               = root.mip_mode;
	profile.unfiltered_access_only = root.unfiltered_access_only;
	profile.sample_access_only     = root.sample_access_only;
	profile.depth_compare          = root.depth_compare;
	profile.skip_degamma           = skip_degamma;
	profile.cube                   = root.cube;
	profile.r128                   = root.r128;
	return profile;
}

uint32_t ImageTableHeapKind(const ImageResource& profile, DescriptorValue& value) {
	if (!ImageTableSlotCompatible(profile, value)) {
		value.dwords.fill(0u);
		return 0u;
	}
	return 1u + static_cast<uint32_t>(profile.numeric_class) * 2u + (profile.cube ? 1u : 0u);
}

bool ImageTableHeapExemplar(const ImageResource& profile, const DescriptorValue& value) {
	return TableExemplar(profile, value, true);
}

ImageResource ImageTableHeapResource(const ImageResource& profile, const DescriptorValue& value) {
	auto       resource = profile;
	const auto format = static_cast<Prospero::BufferFormat>((value.dwords[1] >> 20u) & 0x1ffu);
	resource.skip_degamma = profile.skip_degamma && Prospero::IsSrgbFormat(format);
	return resource;
}

ImageResource ImageHeapResource(const ImageResource& root, uint32_t kind) {
	ImageResource resource;
	resource.resource_class         = ImageResourceClass::Sampled;
	resource.read                   = true;
	resource.heap                   = true;
	resource.dimension              = root.dimension;
	resource.unfiltered_access_only = root.unfiltered_access_only;
	resource.depth_compare          = root.depth_compare;
	resource.skip_degamma           = root.skip_degamma;
	resource.r128                   = root.r128;
	if (kind != 0u) {
		resource.numeric_class = static_cast<Prospero::TextureNumericClass>((kind - 1u) / 2u);
		resource.cube          = ((kind - 1u) & 1u) != 0u;
	}
	return resource;
}

void SetRuntimeImageTableLimit(uint32_t descriptors) {
	g_runtime_image_table_limit.store(descriptors, std::memory_order_relaxed);
}

uint32_t RuntimeImageTableLimit() {
	return g_runtime_image_table_limit.load(std::memory_order_relaxed);
}

void SetComputeIndirectFloors(size_t keys, size_t images) {
	g_compute_indirect_keys.store(std::max(std::bit_ceil(keys), MinIndirectMappingCapacity),
	                              std::memory_order_relaxed);
	g_compute_indirect_images.store(std::max<size_t>(std::bit_ceil(images), 1u),
	                                std::memory_order_relaxed);
	g_stable_indirect_layouts.store(true, std::memory_order_relaxed);
}

void ConfigureRecompiler() {
	SetComputeIndirectFloors(256u, 16u);
}

bool ResourceSpecializationFits(const Program& program, const ResourceSpecialization& specialization) {
	return ResourceSpecializationFits(program.info, specialization);
}

bool ResourceSpecializationFits(const ShaderInfo& info, const ResourceSpecialization& specialization) {
	const auto fits = [](size_t count, const auto& elements, uint32_t none) {
		if (count > elements.size()) return false;
		for (size_t index = 0; index < elements.size(); index++) {
			const auto root = elements[index].indirect_root;
			if (index >= count ? root >= count : root != none && root >= elements.size()) return false;
		}
		return true;
	};
	return fits(info.buffers.size(), specialization.buffers, BufferResource::NoIndirectBuffer) &&
	       fits(info.images.size(), specialization.images, ImageResource::NoIndirectImage) &&
	       fits(info.samplers.size(), specialization.samplers,
	            SamplerResource::NoIndirectSampler);
}

uint64_t ApplyResourceSpecialization(Program& program, const ResourceSpecialization& specialization, uint32_t sampler_limit) {
	EXIT_IF(!program.resource_tracking_complete || program.shader_info_complete);
	EXIT_IF(program.info.buffers.size() > specialization.buffers.size() ||
	        program.info.images.size() > specialization.images.size() ||
	        program.info.samplers.size() > specialization.samplers.size());

	auto& buffers = program.info.buffers;
	const auto original_buffer_count = buffers.size();
	buffers.reserve(specialization.buffers.size());
	for (uint32_t index = 0; index < specialization.buffers.size(); ++index) {
		const auto& source = specialization.buffers[index];
		if (index >= buffers.size()) {
			EXIT_IF(source.indirect_root >= original_buffer_count);
			buffers.push_back(buffers[source.indirect_root]);
		}
		auto& buffer                      = buffers[index];
		buffer.packed_stride              = source.packed_stride;
		buffer.descriptor_format          = source.descriptor_format;
		buffer.descriptor_swizzle         = source.descriptor_swizzle;
		buffer.indirect_root              = source.indirect_root;
		buffer.indirect_mapping_offset    = source.indirect_mapping_offset;
		buffer.indirect_search_iterations = source.indirect_search_iterations;
		buffer.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < buffers.size(); ++index) {
		const auto root = buffers[index].indirect_root;
		if (root != BufferResource::NoIndirectBuffer) {
			EXIT_IF(root >= buffers.size());
			buffers[root].indirect_resources.push_back(index);
		}
	}
	auto& images = program.info.images;
	const auto original_image_count = images.size();
	images.reserve(specialization.images.size());
	for (uint32_t index = 0; index < specialization.images.size(); index++) {
		const auto& source = specialization.images[index];
		if (index >= images.size()) {
			EXIT_IF(source.indirect_root >= original_image_count);
			images.push_back(images[source.indirect_root]);
		}
		auto& image                      = images[index];
		image.numeric_class              = source.numeric_class;
		image.dimension                  = source.dimension;
		image.mip_count                  = source.mip_count;
		image.conversion_format          = source.conversion_format;
		image.shader_swizzle             = source.shader_swizzle;
		image.srgb_decode                = source.srgb_decode;
		image.indirect_root              = source.indirect_root;
		image.indirect_mapping_offset    = source.indirect_mapping_offset;
		image.indirect_search_iterations = source.indirect_search_iterations;
		image.table                      = source.table;
		image.table_capacity             = source.table_capacity;
		image.table_mapping_offset       = source.table_mapping_offset;
		image.table_entry_mask           = source.table_entry_mask;
		image.cube                       = source.cube;
		image.skip_degamma               = source.skip_degamma;
		image.heap                       = source.heap;
		image.indirect_resources.clear();
	}
	for (uint32_t index = 0; index < images.size(); index++) {
		const auto root = images[index].indirect_root;
		if (root != ImageResource::NoIndirectImage) {
			EXIT_IF(root >= images.size());
			images[root].indirect_resources.push_back(index);
		}
	}

	auto& samplers      = program.info.samplers;
	auto& sampled_pairs = program.info.sampled_pairs;
	const auto base_sampler_count = samplers.size();
	samplers.reserve(specialization.samplers.size());
	for (uint32_t index = 0; index < specialization.samplers.size(); ++index) {
		const auto& source = specialization.samplers[index];
		if (index >= samplers.size()) {
			EXIT_IF(source.indirect_root >= base_sampler_count);
			samplers.push_back(samplers[source.indirect_root]);
			samplers.back().indirect_resources.clear();
		}
		samplers[index].indirect_root = source.indirect_root;
		samplers[index].indirect_mapping_offset = source.indirect_mapping_offset;
		samplers[index].indirect_search_iterations = source.indirect_search_iterations;
	}
	for (uint32_t index = 0; index < samplers.size(); ++index) {
		const auto root = samplers[index].indirect_root;
		if (root != SamplerResource::NoIndirectSampler) {
			EXIT_IF(root >= samplers.size());
			samplers[root].indirect_resources.push_back(index);
		}
	}
	SamplerPlan sampler_plan;
	EXIT_IF(!BuildSamplerPlan(program.info, sampler_plan));
	const auto original_sampler_count = samplers.size();
	samplers.reserve(sampler_plan.bindings.size());
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		if (index >= original_sampler_count) {
			samplers.push_back(samplers[binding.source]);
		}
		samplers[index].snapshot_index = binding.source;
		samplers[index].force_point_filtering = binding.type == SamplerClass::Integer;
		samplers[index].integer_border        = binding.type == SamplerClass::Integer;
		samplers[index].depth_compare         = binding.type == SamplerClass::Compare;
	}
	for (uint32_t index = 0; index < sampler_plan.bindings.size(); index++) {
		const auto& binding = sampler_plan.bindings[index];
		for (auto& candidate: samplers[index].indirect_resources) {
			candidate = sampler_plan.mapping[candidate][static_cast<uint32_t>(binding.type)];
			EXIT_IF(candidate == UINT32_MAX);
		}
	}
	uint64_t sampler_count = samplers.size();
	for (const auto& sampler: samplers) {
		if (sampler.runtime_descriptor)
			sampler_count += SamplerResource::RuntimeKeyCount(sampler.depth_compare, sampler.integer_border) - 1u;
	}
	if (sampler_count > sampler_limit) return sampler_count;
	samplers.reserve(sampler_count);
	for (uint32_t i = 0; i < sampler_plan.bindings.size(); ++i) {
		if (!samplers[i].runtime_descriptor) continue;
		auto child = samplers[i];
		auto& candidates = samplers[i].indirect_resources;
		candidates = {i};
		const auto count = SamplerResource::RuntimeKeyCount(child.depth_compare, child.integer_border);
		for (uint32_t key = 1; key < count; ++key) {
			child.runtime_key = key;
			candidates.push_back(static_cast<uint32_t>(samplers.size()));
			samplers.push_back(child);
		}
	}
	for (auto& pair: sampled_pairs) {
		const auto type = static_cast<uint32_t>(ClassifySampler(images[pair.image]));
		pair.sampler = sampler_plan.mapping[pair.sampler][type];
		EXIT_IF(pair.sampler == UINT32_MAX);
		samplers[pair.sampler].depth_compare |= images[pair.image].depth_compare;
		for (const auto candidate: samplers[pair.sampler].indirect_resources)
			samplers[candidate].depth_compare |= images[pair.image].depth_compare;
	}

	auto& memory_info = program.memory_info;
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
			if (memory.kind == ResourceKind::ScalarBuffer && !memory.planning_only &&
			    specialization.buffers[memory.resource].scalar_empty &&
			    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer)
				inst.ReplaceUsesWith(Value(0u));
		}
	}
	const ImageRemap image_remap(specialization);
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto& inst = *it;
			if (inst.GetOpcode() == ValueOpcode::GetImageResource) {
				inst.SetFlags(image_remap[inst.Flags<uint32_t>()]);
				continue;
			}
			if (BufferAccessOf(inst.GetOpcode()) == BufferAccess::Read) {
				const auto& memory = memory_info[inst.Flags<MemoryFlags>().index];
				const bool native_oob = memory.kind == ResourceKind::Buffer &&
				    specialization.buffers[memory.resource].zero_stride_oob &&
				    buffers[memory.resource].indirect_root == BufferResource::NoIndirectBuffer;
				const bool null_indirect = memory.kind == ResourceKind::IndirectBuffer &&
				    NullBufferDescriptor(inst.Arg(0));
				if (native_oob || null_indirect) {
					const auto count = BufferComponentCount(inst.GetOpcode());
					std::array<Value, 4> values {Value(0u), Value(0u), Value(0u), Value(0u)};
					if (native_oob && memory.formatted && !memory.typed) {
						const auto& buffer = buffers[memory.resource];
						const auto format = Format::GetFormatInfo(buffer.descriptor_format);
						const bool d16 = memory.data_bits == 16u;
						const auto components = d16 ? memory.component_count : count;
						std::array<uint32_t, 4> constants {};
						for (uint32_t component = 0; component < components; component++) {
							if (format.type == Format::ComponentType::Unknown ||
							    GetDstSel(buffer.descriptor_swizzle, component) != 1u) continue;
							auto one = Format::FormattedConstantBits(
							    format, Format::FormattedSourceKind::One);
							if (d16 && one == 0x3f800000u) one = 0x3c00u;
							constants[d16 ? component / 2u : component] |=
							    one << (d16 ? (component % 2u) * 16u : 0u);
						}
						for (uint32_t component = 0; component < count; component++) {
							if (constants[component] == 0u) continue;
							values[component] = Value(&*block->PrependNewInst(
							    it, ValueOpcode::SelectU32,
							    {inst.Arg(inst.NumArgs() - 1), Value(constants[component]), Value(0u)}));
						}
					}
					Value result = values[0];
					switch (inst.GetType()) {
						case Type::U8: result = Value(uint8_t {0}); break;
						case Type::U16: result = Value(uint16_t {0}); break;
						case Type::U32x2:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x2,
							                                      {values[0], values[1]}));
							break;
						case Type::U32x3:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x3,
							                                      {values[0], values[1], values[2]}));
							break;
						case Type::U32x4:
							result = Value(&*block->PrependNewInst(it, ValueOpcode::CompositeConstructU32x4,
							                                      {values[0], values[1], values[2], values[3]}));
							break;
						default: break;
					}
					inst.ReplaceUsesWith(result);
				}
				continue;
			}
			const auto image_opcode = ImageOpcodeInfoOf(inst.GetOpcode());
			if (image_opcode.access == ImageAccess::None) {
				continue;
			}
			const auto index = inst.Flags<MemoryFlags>().index;
			EXIT_IF(index >= memory_info.size());
			auto& memory = memory_info[index];
			EXIT_IF(memory.resource >= images.size());
			const auto& image = images[memory.resource];
			if (specialization.images[memory.resource].fmask) {
				EXIT_IF(inst.GetOpcode() != ValueOpcode::ImageRead || memory.data_bits != 32u);
				constexpr uint32_t indices[] = {0x76543210u, 0xfedcba98u};
				std::array<Value, 2> fragments;
				for (uint32_t component = 0; component < fragments.size(); component++) {
					const auto selected = block->PrependNewInst(
					    it, ValueOpcode::SelectU32, {inst.Arg(2), Value(indices[component]), Value(0u)});
					fragments[component] = Value(&*selected);
				}
				const auto result = block->PrependNewInst(
				    it, ValueOpcode::CompositeConstructU32x4,
				    {fragments[0], fragments[1], Value(0u), Value(0u)});
				inst.ReplaceUsesWith(Value(&*result));
				continue;
			}
			if (image_opcode.needs_sampler &&
			    memory.sampler < original_sampler_count) {
				const auto type = static_cast<uint32_t>(ClassifySampler(image));
				memory.sampler = sampler_plan.mapping[memory.sampler][type];
				EXIT_IF(memory.sampler == UINT32_MAX);
			}
			EXIT_IF(!program.generic_graphics && image.indirect_root == memory.resource &&
			        image.indirect_mapping_offset != RuntimeImageBank &&
			        inst.GetOpcode() != ValueOpcode::ImageSampleRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageGatherRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageQueryLod &&
			        inst.GetOpcode() != ValueOpcode::ImageQueryDimensions &&
			        inst.GetOpcode() != ValueOpcode::ImageRead &&
			        inst.GetOpcode() != ValueOpcode::ImageWrite);
			EXIT_IF(image.table_capacity != 0u && inst.GetOpcode() != ValueOpcode::ImageSampleRaw &&
			        inst.GetOpcode() != ValueOpcode::ImageQueryDimensions);
			memory.resource = image_remap[memory.resource];
		}
	}
	for (auto& pair: sampled_pairs) {
		pair.image = image_remap[pair.image];
	}
	for (auto& image: images) {
		if (image.paired_view != ImageResource::NoIndirectImage) image.paired_view = image_remap[image.paired_view];
		if (image.indirect_root != ImageResource::NoIndirectImage) {
			image.indirect_root = image_remap[image.indirect_root];
		}
		for (auto& resource: image.indirect_resources) {
			resource = image_remap[resource];
		}
	}
	image_remap.Apply(images);
	return sampler_count;
}

bool LoadResourcePlan(std::span<const uint8_t> bytes, ResourcePlan& plan) {
	return DecodeResourcePlan(bytes, plan) && DerivePlanState(plan, true);
}

#if defined(ANYPS5_KYTY)
bool GenericComputeVariants() {
	return Common::RuntimeSwitches::On(Common::RuntimeSwitches::Switch::GenericComputeVariant);
}

namespace {

enum class SlotLayout : uint8_t { Plain, Search, Heap };

struct RootShape {
	SlotLayout            layout     = SlotLayout::Plain;
	uint32_t              offset     = 0;
	uint32_t              words      = 0;
	uint32_t              iterations = 0;
	std::vector<uint32_t> children;
};

struct SrtRegion {
	uint32_t offset = 0;
	uint32_t words  = 0;
};

constexpr uint32_t MaxShapeIterations = 24u;

ResourceSpecialization::Image SlotForm(ResourceSpecialization::Image image) {
	image.indirect_root              = 0;
	image.indirect_mapping_offset    = 0;
	image.indirect_search_iterations = 0;
	return image;
}

ResourceSpecialization::Sampler SlotForm(ResourceSpecialization::Sampler sampler) {
	sampler.indirect_root              = 0;
	sampler.indirect_mapping_offset    = 0;
	sampler.indirect_search_iterations = 0;
	return sampler;
}

uint32_t SearchWords(uint32_t iterations) {
	return 1u + 2u * (1u << (iterations - 1u));
}

uint32_t RoomFor(uint32_t count) {
	return static_cast<uint32_t>(std::bit_ceil(uint64_t {count} * 2u + 1u) - 1u);
}

bool SourceRelocates(const ResourcePlan& program, uint32_t source, bool& deferred) {
	const auto* descriptor = Source(program, source);
	deferred               = false;
	if (descriptor == nullptr) return false;
	if (!descriptor->indirect_descriptor) return true;
	const auto& indirect = *descriptor->indirect_descriptor;
	if (indirect.pointer_table && indirect.pointer_table->buffer) return false;
	deferred = indirect.table_array;
	return true;
}

bool ShapeRoot(RootShape& shape, uint32_t offset, uint32_t iterations, bool heap) {
	shape.offset     = offset;
	shape.iterations = iterations;
	if (heap) {
		if (iterations != 0u) return false;
		shape.layout = SlotLayout::Heap;
		shape.words  = 3u;
		return true;
	}
	if (iterations == 0u || iterations > MaxShapeIterations) return false;
	shape.layout = SlotLayout::Search;
	shape.words  = SearchWords(iterations);
	return true;
}

bool ImageShapes(const ResourcePlan& program, const std::vector<ResourceSpecialization::Image>& images,
                 std::vector<RootShape>& shapes, std::vector<uint8_t>& deferred, bool tables = false) {
	const auto base = program.info.images.size();
	if (images.size() < base) return false;
	shapes.assign(base, {});
	deferred.assign(base, 0u);
	for (uint32_t index = 0; index < images.size(); ++index) {
		const auto& image = images[index];
		if (image.fmask) return false;
		if (image.table != ImageResource::NoImageTable || image.table_capacity != 0u) {
			if (!tables || index >= base || image.table_capacity == 0u || image.indirect_root != ImageResource::NoIndirectImage)
				return false;
			continue;
		}
		if (index >= base) {
			if (image.indirect_root >= base || shapes[image.indirect_root].layout == SlotLayout::Plain) return false;
			shapes[image.indirect_root].children.push_back(index);
			continue;
		}
		if (image.indirect_root == ImageResource::NoIndirectImage) {
			if (image.heap) return false;
			continue;
		}
		bool table = false;
		if (image.indirect_root != index || !SourceRelocates(program, program.info.images[index].source, table) ||
		    !ShapeRoot(shapes[index], image.indirect_mapping_offset, image.indirect_search_iterations, image.heap) ||
		    (table && !image.heap)) {
			return false;
		}
		deferred[index] = table ? 1u : 0u;
	}
	return std::ranges::none_of(shapes, [](const RootShape& shape) {
		return shape.layout != SlotLayout::Plain && shape.children.empty();
	});
}

bool SamplerShapes(const ResourcePlan& program, const std::vector<ResourceSpecialization::Sampler>& samplers,
                   std::vector<RootShape>& shapes) {
	const auto base = program.info.samplers.size();
	if (samplers.size() < base) return false;
	shapes.assign(base, {});
	for (uint32_t index = 0; index < samplers.size(); ++index) {
		const auto& sampler = samplers[index];
		if (index >= base) {
			if (sampler.indirect_root >= base || shapes[sampler.indirect_root].layout == SlotLayout::Plain) return false;
			shapes[sampler.indirect_root].children.push_back(index);
			continue;
		}
		if (sampler.indirect_root == SamplerResource::NoIndirectSampler) continue;
		bool table = false;
		if (sampler.indirect_root != index || !SourceRelocates(program, program.info.samplers[index].source, table) ||
		    table || !ShapeRoot(shapes[index], sampler.indirect_mapping_offset, sampler.indirect_search_iterations, false)) {
			return false;
		}
	}
	return std::ranges::none_of(shapes, [](const RootShape& shape) {
		return shape.layout != SlotLayout::Plain && shape.children.empty();
	});
}

void AddRegions(const std::vector<RootShape>& shapes, std::vector<SrtRegion>& regions) {
	for (const auto& shape: shapes) {
		if (shape.layout != SlotLayout::Plain) regions.push_back({shape.offset, shape.words});
	}
}

bool RegionsTile(std::vector<SrtRegion> regions, size_t end, size_t& prefix) {
	std::ranges::sort(regions, {}, &SrtRegion::offset);
	size_t total = 0;
	for (const auto& region: regions) total += region.words;
	if (total > end) return false;
	prefix      = end - total;
	auto cursor = prefix;
	for (const auto& region: regions) {
		if (region.offset != cursor) return false;
		cursor += region.words;
	}
	return true;
}

bool RegionsFollow(std::vector<SrtRegion> regions, size_t prefix, size_t& end) {
	std::ranges::sort(regions, {}, &SrtRegion::offset);
	end = prefix;
	if (!regions.empty() && regions.front().offset != prefix) return false;
	for (const auto& region: regions) {
		if (region.offset < end) return false;
		end = size_t {region.offset} + region.words;
	}
	return true;
}

template <typename Slot>
bool PlaceSearch(const RootShape& from, const RootShape& to, const std::vector<Slot>& wanted,
                 const std::vector<Slot>& served, std::span<const DescriptorValue> descriptors,
                 std::span<const uint32_t> source, std::vector<DescriptorValue>* placed,
                 std::vector<uint32_t>* flat) {
	if (from.layout == SlotLayout::Plain) return true;
	const auto count = source[from.offset];
	if (count > (from.words - 1u) / 2u || count > (to.words - 1u) / 2u) return false;
	std::vector<uint32_t> remap(from.children.size() + 1u, 0u);
	std::vector<uint8_t>  taken(to.children.size(), 0u);
	for (uint32_t entry = 0; entry < count; ++entry) {
		const auto ordinal = source[from.offset + 2u + entry * 2u];
		if (ordinal > from.children.size()) return false;
		if (ordinal == 0u || remap[ordinal] != 0u) continue;
		const auto form     = SlotForm(wanted[from.children[ordinal - 1u]]);
		size_t     position = 0;
		while (position < to.children.size() &&
		       (taken[position] != 0u || !(SlotForm(served[to.children[position]]) == form))) {
			++position;
		}
		if (position == to.children.size()) return false;
		taken[position] = 1u;
		remap[ordinal]  = static_cast<uint32_t>(position + 1u);
		if (placed != nullptr) (*placed)[to.children[position]] = descriptors[from.children[ordinal - 1u]];
	}
	if (flat != nullptr) {
		(*flat)[to.offset] = count;
		for (uint32_t entry = 0; entry < count; ++entry) {
			(*flat)[to.offset + 1u + entry * 2u] = source[from.offset + 1u + entry * 2u];
			(*flat)[to.offset + 2u + entry * 2u] = remap[source[from.offset + 2u + entry * 2u]];
		}
	}
	return true;
}

template <typename Slot>
bool PlaceHeap(const RootShape& from, const RootShape& to, const std::vector<Slot>& wanted,
               const std::vector<Slot>& served, std::span<const DescriptorValue> descriptors,
               std::span<const uint32_t> source, std::vector<DescriptorValue>* placed,
               std::vector<uint32_t>* flat) {
	if (from.children.size() > to.children.size()) return false;
	for (size_t arm = 0; arm < from.children.size(); ++arm) {
		if (!(SlotForm(wanted[from.children[arm]]) == SlotForm(served[to.children[arm]]))) return false;
		if (placed != nullptr) (*placed)[to.children[arm]] = descriptors[from.children[arm]];
	}
	if (flat != nullptr) {
		std::copy_n(source.begin() + from.offset, 3u, flat->begin() + to.offset);
	}
	return true;
}

template <typename Slot>
bool PlaceRoots(const std::vector<RootShape>& from, const std::vector<RootShape>& to,
                const std::vector<Slot>& wanted, const std::vector<Slot>& served,
                std::span<const DescriptorValue> descriptors, std::span<const uint32_t> source,
                std::vector<DescriptorValue>* placed, std::vector<uint32_t>* flat) {
	for (uint32_t root = 0; root < from.size(); ++root) {
		if (!(SlotForm(wanted[root]) == SlotForm(served[root]))) return false;
		if (placed != nullptr) {
			(*placed)[root] = descriptors[root];
			for (const auto child: to[root].children) (*placed)[child] = {.dword_count = descriptors[root].dword_count};
		}
		const auto& origin = from[root];
		const auto& target = to[root];
		if (target.layout == SlotLayout::Plain) {
			if (origin.layout != SlotLayout::Plain) return false;
		} else if (target.layout == SlotLayout::Search) {
			if (origin.layout == SlotLayout::Heap ||
			    !PlaceSearch(origin, target, wanted, served, descriptors, source, placed, flat)) {
				return false;
			}
		} else if (origin.layout != SlotLayout::Heap ||
		           !PlaceHeap(origin, target, wanted, served, descriptors, source, placed, flat)) {
			return false;
		}
	}
	return true;
}

template <typename Slot>
struct RootPlan {
	SlotLayout                                layout     = SlotLayout::Plain;
	uint32_t                                  iterations = 0;
	std::vector<std::pair<Slot, uint32_t>>    groups;
};

template <typename Slot>
RootPlan<Slot> PlanOf(const RootShape& shape, const std::vector<Slot>& slots) {
	RootPlan<Slot> plan {.layout = shape.layout, .iterations = shape.iterations};
	for (const auto child: shape.children) {
		const auto form = SlotForm(slots[child]);
		if (shape.layout == SlotLayout::Search) {
			const auto found = std::ranges::find_if(plan.groups, [&](const auto& group) {
				return SlotForm(group.first) == form;
			});
			if (found != plan.groups.end()) {
				++found->second;
				continue;
			}
		}
		plan.groups.emplace_back(slots[child], 1u);
	}
	return plan;
}

template <typename Slot>
void MergePlan(RootPlan<Slot>& plan, const RootPlan<Slot>& other) {
	if (other.layout == SlotLayout::Search &&
	    (plan.layout == SlotLayout::Plain || plan.layout == SlotLayout::Search)) {
		plan.layout     = SlotLayout::Search;
		plan.iterations = std::max(plan.iterations, other.iterations);
		for (const auto& [slot, count]: other.groups) {
			const auto found = std::ranges::find_if(plan.groups, [&](const auto& group) {
				return SlotForm(group.first) == SlotForm(slot);
			});
			if (found == plan.groups.end()) {
				plan.groups.emplace_back(slot, count);
			} else {
				found->second = std::max(found->second, count);
			}
		}
		return;
	}
	if (other.layout != SlotLayout::Heap || plan.layout != SlotLayout::Heap ||
	    other.groups.size() <= plan.groups.size()) {
		return;
	}
	for (size_t arm = 0; arm < plan.groups.size(); ++arm) {
		if (!(SlotForm(plan.groups[arm].first) == SlotForm(other.groups[arm].first))) return;
	}
	plan.groups = other.groups;
}

template <typename Slot>
uint32_t KnownCount(const std::vector<RootPlan<Slot>>& known, const Slot& form) {
	uint32_t count = 0;
	for (const auto& plan: known) {
		if (plan.layout != SlotLayout::Search) continue;
		for (const auto& [slot, slots]: plan.groups) {
			if (SlotForm(slot) == SlotForm(form)) count = std::max(count, slots);
		}
	}
	return count;
}

template <typename Slot>
void PlaceRoot(uint32_t root, const RootPlan<Slot>& plan, const Slot& form, std::vector<Slot>& slots,
               uint32_t& cursor) {
	auto& base = slots[root];
	base       = form;
	if (plan.layout == SlotLayout::Plain) return;
	base.indirect_root           = root;
	base.indirect_mapping_offset = cursor;
	if (plan.layout == SlotLayout::Search) {
		base.indirect_search_iterations = plan.iterations;
		cursor += SearchWords(plan.iterations);
	} else {
		base.indirect_search_iterations = 0u;
		cursor += 3u;
	}
	const auto root_slot = base;
	for (const auto& [slot, count]: plan.groups) {
		auto child          = slot;
		child.indirect_root = root;
		if (plan.layout == SlotLayout::Heap) {
			child.indirect_mapping_offset    = root_slot.indirect_mapping_offset;
			child.indirect_search_iterations = 0u;
		}
		for (uint32_t copy = 0; copy < count; ++copy) slots.push_back(child);
	}
}

bool CompatibleComputeBuffer(const ResourcePlan& plan, uint32_t index, ResourceSpecialization::Buffer live,
                             const ResourceSpecialization::Buffer& served, const ResourceSnapshot* snapshot) {
	if ((served.packed_stride & RuntimeBufferFormat) != 0u) {
		if (live == served) return true;
		return snapshot && ReadFallbackBufferFormat(plan, *snapshot, index, live) && live == served;
	}
	if (HasRuntimeStride(served.packed_stride) && ReadsStrideAtRunTime(plan, index, live)) {
		constexpr uint32_t runtime = BufferStrideMask | StructuredBufferBounds | ExactBufferBounds;
		live.packed_stride = (live.packed_stride & ~runtime) | (served.packed_stride & runtime);
	}
	if (live == served) return true;
#if defined(ANYPS5_KYTY)
	if (snapshot != nullptr && EmptyBufferServes(plan, *snapshot, index, live, served)) return true;
#endif
	return false;
}

}

static thread_local ServeRefusal t_serve_refusal;
static thread_local bool         t_serve_rebound = false;

static bool RefuseServe(ServeRefusal::Step step, uint32_t index = UINT32_MAX) {
	if (t_serve_refusal.step == ServeRefusal::Step::None || t_serve_rebound > t_serve_refusal.rebound ||
	    (t_serve_rebound == t_serve_refusal.rebound && step >= t_serve_refusal.step)) {
		t_serve_refusal = {.step = step, .index = index, .rebound = t_serve_rebound};
	}
	return false;
}

void ClearServeRefusal() {
	t_serve_refusal = {};
}

void NoteServeRefusal(ServeRefusal::Step step) {
	RefuseServe(step);
}

ServeRefusal ClosestServeRefusal() {
	return t_serve_refusal;
}

const char* ServeRefusalName(ServeRefusal::Step step) {
	switch (step) {
		case ServeRefusal::Step::None: return "none";
		case ServeRefusal::Step::Disabled: return "disabled";
		case ServeRefusal::Step::Calls: return "calls";
		case ServeRefusal::Step::NoCandidate: return "no-candidate";
		case ServeRefusal::Step::PushLayout: return "push-layout";
		case ServeRefusal::Step::PipelineNotReady: return "pipeline-not-ready";
		case ServeRefusal::Step::ResourceCount: return "resource-count";
		case ServeRefusal::Step::Buffer: return "buffer";
		case ServeRefusal::Step::Sampler: return "sampler";
		case ServeRefusal::Step::ImageView: return "image-view";
		case ServeRefusal::Step::ImageAddressing: return "image-addressing";
		case ServeRefusal::Step::TableConversion: return "table-conversion";
		case ServeRefusal::Step::HeapKinds: return "heap-kinds";
		case ServeRefusal::Step::HeapUnavailable: return "heap-view-unavailable";
		case ServeRefusal::Step::SameAddressing: return "same-addressing";
		case ServeRefusal::Step::TableView: return "table-view";
		case ServeRefusal::Step::TableViewCount: return "table-view-count";
		case ServeRefusal::Step::UnstableLayout: return "unstable-layout";
		case ServeRefusal::Step::RootShapes: return "root-shapes";
		case ServeRefusal::Step::Layout: return "layout";
		case ServeRefusal::Step::Placement: return "placement";
		case ServeRefusal::Step::Rematerialize: return "rematerialize";
	}
	return "unknown";
}

namespace {

struct BankPlacement {
	uint32_t root = 0;
	uint32_t arm  = 0;
	uint32_t slot = 0;
	uint32_t bits = 0;
};

bool Banked(const ResourceSpecialization::Image& image) {
	return image.indirect_root != ImageResource::NoIndirectImage && image.indirect_mapping_offset == RuntimeImageBank;
}

ResourceSpecialization::Image Unbanked(ResourceSpecialization::Image image) {
	image.indirect_root           = ImageResource::NoIndirectImage;
	image.indirect_mapping_offset = 0;
	return image;
}

bool HasImageBanks(const ResourceSpecialization& shape) {
	return std::ranges::any_of(shape.images, Banked);
}

bool LiftBanks(const ResourcePlan& program, const ResourceSpecialization& live, const ResourceSpecialization& target,
               ResourceSpecialization& lifted, std::vector<BankPlacement>& placements, uint32_t* refused = nullptr) {
	const auto roots = program.info.images.size();
	if (target.images.size() < roots) return false;
	auto first_arm = target.images.size();
	for (size_t index = roots; index < target.images.size(); ++index) {
		if (Banked(target.images[index])) {
			first_arm = std::min(first_arm, index);
		} else if (first_arm != target.images.size()) {
			return false;
		}
	}
	lifted = target;
	lifted.images.resize(first_arm);
	placements.clear();
	for (uint32_t root = 0; root < roots; ++root) {
		if (!Banked(target.images[root])) continue;
		std::vector<uint32_t> arms {root};
		for (auto index = first_arm; index < target.images.size(); ++index)
			if (target.images[index].indirect_root == root) arms.push_back(static_cast<uint32_t>(index));
		if (root >= live.images.size()) return false;
		auto       wanted = live.images[root];
		const auto bits   = BankBits(wanted);
		uint32_t   chosen = UINT32_MAX;
		for (uint32_t arm = 0; arm < arms.size() && chosen == UINT32_MAX; ++arm) {
			auto form = wanted;
			if (program.info.images[root].mip_mode == ImageMipMode::Dynamic && form.mip_count <= ImageBankMipViews)
				form.mip_count = target.images[arms[arm]].mip_count;
			if (Unbanked(target.images[arms[arm]]) == form) chosen = arm;
		}
		if (chosen == UINT32_MAX) {
			if (refused != nullptr) *refused = root;
			return false;
		}
		lifted.images[root] = live.images[root];
		placements.push_back({.root = root, .arm = chosen, .slot = arms[chosen], .bits = bits});
	}
	return true;
}

void SpreadBanks(const ResourceSpecialization& target, std::span<const BankPlacement> placements, ResourceSnapshot& aligned) {
	while (aligned.images.size() < target.images.size()) aligned.images.push_back({.dword_count = 8u});
	for (const auto& place: placements) {
		if (place.slot != place.root) {
			const auto value               = aligned.images[place.root];
			aligned.images[place.slot]     = value;
			aligned.images[place.root]     = {.dword_count = value.dword_count};
		}
		if (aligned.graphics_image_banks.size() <= place.root) aligned.graphics_image_banks.resize(place.root + 1u, 0u);
		aligned.graphics_image_banks[place.root] = place.arm | place.bits;
	}
}

}

static bool RuntimeTablesFit(const ResourceSnapshot& snapshot, const ResourceSpecialization& specialization,
                             const ResourceSpecialization& target) {
	uint64_t live = 0;
	for (size_t i = 0; i < target.images.size() && i < specialization.images.size(); ++i) {
		if (target.images[i].table_capacity != RuntimeTableCapacity) continue;
		const auto table = specialization.images[i].table;
		if (specialization.images[i].table_capacity == 0u || table >= snapshot.image_tables.size() ||
		    !snapshot.image_tables[table])
			continue;
		live += std::max<size_t>(1u, snapshot.image_tables[table]->slots.size());
	}
	return live <= RuntimeImageTableLimit();
}

bool AlignResources(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                    const ResourceSpecialization& specialization, const ResourceSpecialization& target,
                    ResourceSnapshot* aligned) {
	if (!GenericComputeVariants() || program.stage != ShaderType::Compute ||
	    specialization.buffers.size() != target.buffers.size() ||
	    snapshot.buffers.size() != specialization.buffers.size() ||
	    snapshot.images.size() != specialization.images.size() ||
	    snapshot.samplers.size() != specialization.samplers.size()) {
		return RefuseServe(ServeRefusal::Step::ResourceCount);
	}
	for (uint32_t index = 0; index < specialization.buffers.size(); ++index) {
		const auto& wanted = specialization.buffers[index];
		const auto& served = target.buffers[index];
		if (!CompatibleComputeBuffer(program, index, wanted, served, &snapshot) &&
		    (wanted.indirect_root != BufferResource::NoIndirectBuffer || served.indirect_root != BufferResource::NoIndirectBuffer ||
		     !EmptyBufferServes(program, snapshot, index, wanted, served))) {
			return RefuseServe(ServeRefusal::Step::Buffer, index);
		}
	}
	if (!RuntimeTablesFit(snapshot, specialization, target)) return RefuseServe(ServeRefusal::Step::TableView);
	if (specialization.images == target.images && specialization.samplers == target.samplers) {
		if (aligned != nullptr && aligned != &snapshot) *aligned = snapshot;
		return true;
	}
	if (HasImageBanks(target)) {
		ResourceSpecialization     lifted;
		std::vector<BankPlacement> placements;
		uint32_t                   refused = UINT32_MAX;
		if (!LiftBanks(program, specialization, target, lifted, placements, &refused))
			return RefuseServe(refused != UINT32_MAX ? ServeRefusal::Step::ImageView : ServeRefusal::Step::RootShapes, refused);
		if (!AlignResources(program, snapshot, specialization, lifted, aligned)) return false;
		if (aligned != nullptr) SpreadBanks(target, placements, *aligned);
		return true;
	}
	if (!snapshot.image_tables.empty() && specialization.images.size() == target.images.size() &&
	    specialization.samplers == target.samplers) {
		uint32_t mismatch = UINT32_MAX;
		for (uint32_t index = 0; mismatch == UINT32_MAX && index < specialization.images.size(); ++index) {
			auto view = specialization.images[index];
			const auto& served = target.images[index];
			if (view.table_capacity != 0 && view.table < snapshot.image_tables.size() && snapshot.image_tables[view.table] &&
			    served.table_capacity >= snapshot.image_tables[view.table]->slots.size()) {
				view.table_capacity = served.table_capacity;
				if (served.table_mapping_offset == RuntimeTableMapping) view.table_mapping_offset = RuntimeTableMapping;
			}
			if (!(view == served)) mismatch = index;
		}
		if (mismatch == UINT32_MAX) {
			if (aligned != nullptr) {
				if (aligned != &snapshot) *aligned = snapshot;
				for (uint32_t i = 0; i < target.images.size(); ++i) {
					if (target.images[i].table_capacity == 0 || target.images[i].table_mapping_offset != RuntimeTableMapping ||
					    specialization.images[i].table_mapping_offset == RuntimeTableMapping) continue;
					if (aligned->graphics_image_banks.size() <= i) aligned->graphics_image_banks.resize(i + 1);
					aligned->graphics_image_banks[i] = specialization.images[i].table_mapping_offset;
				}
			}
			return true;
		}
		(void)RefuseServe(ServeRefusal::Step::TableView, mismatch);
	}
	struct TableMove {
		uint32_t table  = 0;
		uint32_t offset = 0;
		uint32_t words  = 0;
	};
	std::vector<ResourceSpecialization::Image> table_images;
	std::vector<TableMove> table_moves;
	std::vector<uint32_t>  table_roots;
	if (!snapshot.image_tables.empty()) {
		if (specialization.samplers.size() < program.info.samplers.size()) return RefuseServe(ServeRefusal::Step::Sampler);
		table_images = specialization.images;
		const auto roots = program.info.images.size();
		if (std::ranges::any_of(table_images, &ResourceSpecialization::Image::fmask) ||
		    std::ranges::any_of(target.images, &ResourceSpecialization::Image::fmask))
			return RefuseServe(ServeRefusal::Step::TableViewCount);
		for (uint32_t i = 0; i < table_images.size(); ++i) {
			auto& view = table_images[i];
			if (view.table_capacity == 0u) continue;
			if (i >= roots || i >= target.images.size()) return RefuseServe(ServeRefusal::Step::TableViewCount, i);
			const auto& served = target.images[i];
			if (served.table_capacity == 0u) return RefuseServe(ServeRefusal::Step::TableViewCount);
			if (served.table_mapping_offset != RuntimeTableMapping ||
			    view.table >= snapshot.image_tables.size() || !snapshot.image_tables[view.table] ||
			    served.table_capacity < snapshot.image_tables[view.table]->slots.size())
				return RefuseServe(ServeRefusal::Step::TableView, i);
			auto offset = view.table_mapping_offset;
			if (offset == RuntimeTableMapping) {
				if (i >= snapshot.graphics_image_banks.size()) return RefuseServe(ServeRefusal::Step::TableView, i);
				offset = snapshot.graphics_image_banks[i];
			}
			view.table_capacity       = served.table_capacity;
			view.table_mapping_offset = RuntimeTableMapping;
			table_roots.push_back(i);
			if (std::ranges::none_of(table_moves, [&](const TableMove& move) { return move.table == view.table; })) {
				const auto words =
				    static_cast<uint32_t>(Common::AlignUp(snapshot.image_tables[view.table]->mapping.size(), StableSrtWords));
				if (size_t {offset} + words > snapshot.flattened_srt.size()) return RefuseServe(ServeRefusal::Step::Layout);
				table_moves.push_back({.table = view.table, .offset = offset, .words = words});
			}
		}
		for (uint32_t i = 0; i < target.images.size(); ++i)
			if (target.images[i].table_capacity != 0u && (i >= table_images.size() || table_images[i].table_capacity == 0u))
				return RefuseServe(ServeRefusal::Step::TableViewCount);
	}
	const auto& live_images = snapshot.image_tables.empty() ? specialization.images : table_images;
	if (!g_stable_indirect_layouts.load(std::memory_order_relaxed)) return RefuseServe(ServeRefusal::Step::UnstableLayout);
	std::vector<RootShape> images_from, images_to, samplers_from, samplers_to;
	std::vector<uint8_t>   deferred_from, deferred_to;
	const bool             tables = !table_moves.empty();
	if (!ImageShapes(program, live_images, images_from, deferred_from, tables) ||
	    !ImageShapes(program, target.images, images_to, deferred_to, tables) || deferred_from != deferred_to ||
	    !SamplerShapes(program, specialization.samplers, samplers_from) ||
	    !SamplerShapes(program, target.samplers, samplers_to)) {
		return RefuseServe(ServeRefusal::Step::RootShapes);
	}
	std::vector<SrtRegion> regions_from, regions_to;
	AddRegions(images_from, regions_from);
	AddRegions(samplers_from, regions_from);
	AddRegions(images_to, regions_to);
	AddRegions(samplers_to, regions_to);
	size_t prefix = 0;
	size_t end    = 0;
	std::vector<uint8_t> moved(table_moves.size(), 0u);
	{
		auto with_tables = regions_from;
		for (const auto& move: table_moves) with_tables.push_back({move.offset, move.words});
		if (RegionsTile(with_tables, snapshot.flattened_srt.size(), prefix)) {
			std::ranges::fill(moved, 1u);
		} else if (RegionsTile(regions_from, snapshot.flattened_srt.size(), prefix)) {
			for (size_t move = 0; move < table_moves.size(); ++move)
				if (size_t {table_moves[move].offset} + table_moves[move].words > prefix) return RefuseServe(ServeRefusal::Step::Layout);
		} else {
			return RefuseServe(ServeRefusal::Step::Layout);
		}
	}
	if (!RegionsFollow(regions_to, prefix, end) ||
	    std::ranges::any_of(snapshot.gpu_flat_loads, [&](const GpuFlatLoad& load) {
		    return size_t {load.slot} + load.count > prefix;
	    })) {
		return RefuseServe(ServeRefusal::Step::Layout);
	}
	std::vector<uint32_t> table_offsets(table_moves.size(), 0u);
	size_t                total = end;
	for (size_t move = 0; move < table_moves.size(); ++move) {
		table_offsets[move] = moved[move] != 0u ? static_cast<uint32_t>(total) : table_moves[move].offset;
		if (moved[move] != 0u) total += table_moves[move].words;
	}
	std::vector<DescriptorValue> images;
	std::vector<DescriptorValue> samplers;
	std::vector<uint32_t>        flat;
	if (aligned != nullptr) {
		images.assign(target.images.size(), {});
		samplers.assign(target.samplers.size(), {});
		flat.assign(total, 0u);
		std::copy_n(snapshot.flattened_srt.begin(), prefix, flat.begin());
		for (size_t move = 0; move < table_moves.size(); ++move) {
			if (moved[move] == 0u) continue;
			std::copy_n(snapshot.flattened_srt.begin() + table_moves[move].offset, table_moves[move].words,
			            flat.begin() + table_offsets[move]);
		}
	}
	const std::span<const uint32_t> source(snapshot.flattened_srt);
	if (!PlaceRoots(images_from, images_to, live_images, target.images,
	                std::span<const DescriptorValue>(snapshot.images), source,
	                aligned != nullptr ? &images : nullptr, aligned != nullptr ? &flat : nullptr) ||
	    !PlaceRoots(samplers_from, samplers_to, specialization.samplers, target.samplers,
	                std::span<const DescriptorValue>(snapshot.samplers), source,
	                aligned != nullptr ? &samplers : nullptr, aligned != nullptr ? &flat : nullptr)) {
		return RefuseServe(ServeRefusal::Step::Placement);
	}
	if (aligned != nullptr) {
		aligned->buffers              = snapshot.buffers;
		aligned->images               = std::move(images);
		aligned->samplers             = std::move(samplers);
		aligned->flattened_srt        = std::move(flat);
		aligned->image_tables         = tables ? snapshot.image_tables : std::vector<ImageTableSnapshotPtr> {};
		if (aligned != &snapshot) aligned->graphics_image_banks = snapshot.graphics_image_banks;
		for (const auto root: table_roots) {
			const auto table = live_images[root].table;
			const auto found = std::ranges::find(table_moves, table, &TableMove::table);
			if (aligned->graphics_image_banks.size() <= root) aligned->graphics_image_banks.resize(root + 1u, 0u);
			aligned->graphics_image_banks[root] = table_offsets[static_cast<size_t>(found - table_moves.begin())];
		}
		aligned->user_data            = snapshot.user_data;
		aligned->specialization_reads = snapshot.specialization_reads;
		aligned->uniform_fill         = snapshot.uniform_fill;
		aligned->gpu_flat_loads       = snapshot.gpu_flat_loads;
	}
	return true;
}

namespace {

ResourceSpecialization::Image ImageViewForm(ResourceSpecialization::Image image) {
	image = SlotForm(image);
	image.heap = false;
	image.table = ImageResource::NoImageTable;
	image.table_capacity = 0;
	image.table_mapping_offset = 0;
	image.table_entry_mask = 0;
	return image;
}

ResourceSpecialization::Image TableHeapViewForm(ResourceSpecialization::Image image) {
	image = ImageViewForm(image);
	image.skip_degamma = false;
	return image;
}

enum class ImageAddressing { Plain, Search, Heap, Table };

ImageAddressing Addressing(const ResourceSpecialization::Image& image) {
	if (image.table_capacity != 0) return ImageAddressing::Table;
	if (image.heap) return ImageAddressing::Heap;
	return image.indirect_root != ImageResource::NoIndirectImage ? ImageAddressing::Search : ImageAddressing::Plain;
}

}

bool CanRebindComputeImages(const ResourcePlan& program, const ResourceSpecialization& specialization,
                            const ResourceSpecialization& target, const ResourceSnapshot* snapshot) {
	if (HasImageBanks(target)) {
		ResourceSpecialization     lifted;
		std::vector<BankPlacement> placements;
		uint32_t                   refused = UINT32_MAX;
		if (!LiftBanks(program, specialization, target, lifted, placements, &refused))
			return RefuseServe(refused != UINT32_MAX ? ServeRefusal::Step::ImageView : ServeRefusal::Step::RootShapes, refused);
		return CanRebindComputeImages(program, specialization, lifted, snapshot);
	}
	const auto roots = program.info.images.size();
	if (!GenericComputeVariants() || program.stage != ShaderType::Compute ||
	    specialization.images.size() < roots || target.images.size() < roots ||
	    specialization.buffers.size() != target.buffers.size()) return RefuseServe(ServeRefusal::Step::ResourceCount);
	if (specialization.samplers != target.samplers) return RefuseServe(ServeRefusal::Step::Sampler);
	for (uint32_t i = 0; i < specialization.buffers.size(); ++i) {
		if (!CompatibleComputeBuffer(program, i, specialization.buffers[i], target.buffers[i], snapshot) &&
		    (!snapshot || !EmptyBufferServes(program, *snapshot, i, specialization.buffers[i], target.buffers[i])))
			return RefuseServe(ServeRefusal::Step::Buffer, i);
	}
	bool changes_addressing = false;
	for (uint32_t index = 0; index < roots; ++index) {
		const auto& live = specialization.images[index];
		const auto& served = target.images[index];
		const auto from = Addressing(live);
		const auto to = Addressing(served);
		const bool to_slots = from == ImageAddressing::Heap && DenseRoot(served, index);
		const bool to_table = to == ImageAddressing::Table && from == ImageAddressing::Heap;
		const bool to_heap = from == ImageAddressing::Table && to == ImageAddressing::Heap;
		const bool view_match =
		    (to_table || to_heap) ? TableHeapViewForm(live) == TableHeapViewForm(served)
		                          : ImageViewForm(live) == ImageViewForm(served);
		if (!to_slots && !(DenseRoot(live, index) && DenseRoot(served, index)) && !view_match)
			return RefuseServe(ServeRefusal::Step::ImageView, index);
		if (from == to) {
			const auto slots = [&](const ResourceSpecialization& shape) {
				return std::ranges::count(std::span(shape.images).subspan(roots), index, &ResourceSpecialization::Image::indirect_root);
			};
			changes_addressing = changes_addressing || (DenseRoot(served, index) && slots(specialization) <= slots(target) && specialization.images != target.images);
			continue;
		}
		const auto* source = Source(program, program.info.images[index].source);
		if (to_slots) {
			if (source == nullptr || !source->indirect_descriptor || source->indirect_descriptor->table_array) {
				return RefuseServe(ServeRefusal::Step::ImageAddressing, index);
			}
			const auto holds = [&](const ResourceSpecialization::Image& kind) {
				return std::ranges::any_of(std::span(target.images).subspan(roots), [&](const auto& slot) {
					return slot.indirect_root == index && ImageViewForm(slot) == ImageViewForm(kind);
				});
			};
			for (const auto& kind: std::span(specialization.images).subspan(roots)) {
				if (kind.indirect_root == index && !holds(kind)) return RefuseServe(ServeRefusal::Step::HeapKinds, index);
			}
			changes_addressing = true;
			continue;
		}
		if (!to_table && !to_heap) return RefuseServe(ServeRefusal::Step::ImageAddressing, index);
		if (source == nullptr || !source->indirect_descriptor || !source->indirect_descriptor->table_array ||
		    program.info.images[index].resource_class != ImageResourceClass::Sampled ||
		    program.info.images[index].mip_mode == ImageMipMode::Dynamic ||
		    (to_table ? served : live).table_entry_mask != (source->indirect_descriptor->table_mask >> 5u))
			return RefuseServe(ServeRefusal::Step::TableConversion, index);
		const auto& heap = to_table ? specialization.images : target.images;
		const auto children = std::span(heap).subspan(roots);
		const auto child = std::ranges::find(children, index, &ResourceSpecialization::Image::indirect_root);
		if (child == children.end() || TableHeapViewForm(*child) != TableHeapViewForm(to_table ? served : live) ||
		    std::find_if(std::next(child), children.end(), [&](const auto& other) {
			    return other.indirect_root == index;
		    }) != children.end()) return RefuseServe(ServeRefusal::Step::HeapKinds, index);
		changes_addressing = true;
	}
	return changes_addressing || RefuseServe(ServeRefusal::Step::SameAddressing);
}

bool RebindComputeImages(const ResourcePlan& program, const SrtRuntime& runtime, const ResourceSnapshot& snapshot,
                         const ResourceSpecialization& specialization, const ResourceSpecialization& target,
                         ResourceSnapshot& aligned) {
	if (!CanRebindComputeImages(program, specialization, target, &snapshot)) return false;
	ResourceSnapshot rebound;
	ResourceSpecialization shape;
	uint32_t unavailable_heap = UINT32_MAX;
	ResourceSpecialization     lifted;
	std::vector<BankPlacement> placements;
	const bool banked = HasImageBanks(target) && LiftBanks(program, specialization, target, lifted, placements);
	if (!MaterializeResourcesForViews(program, runtime, rebound, shape, banked ? lifted.images : target.images, &snapshot,
	                                  &specialization, nullptr, &unavailable_heap)) {
		if (unavailable_heap != UINT32_MAX) return RefuseServe(ServeRefusal::Step::HeapUnavailable, unavailable_heap);
		return RefuseServe(ServeRefusal::Step::Rematerialize);
	}
	t_serve_rebound = true;
	const bool fits = AlignResources(program, rebound, shape, target, &rebound);
	t_serve_rebound = false;
	if (!fits) return false;
	aligned = std::move(rebound);
	return true;
}

static bool OversizedDenseRebind(const ResourcePlan& program, const ResourceSpecialization& live,
                                 const ResourceSpecialization& target) {
	const auto roots = program.info.images.size();
	if (target.images.size() <= roots + MaxFallbackDenseImages) return false;
	const auto children = std::span(target.images).subspan(roots);
	for (uint32_t root = 0; root < roots; ++root) {
		if (live.images[root].heap && DenseRoot(target.images[root], root) &&
		    static_cast<uint64_t>(std::ranges::count(children, root, &ResourceSpecialization::Image::indirect_root)) >
		        MaxFallbackDenseImages) return true;
	}
	return false;
}

size_t FindComputeVariant(const ResourcePlan& program, std::span<const ComputeVariantCandidate> candidates, size_t served,
                          ResourceSnapshot& resources, const ResourceSpecialization& specialization, bool rematerialize,
                          const SrtRuntime* runtime, const std::function<bool(size_t)>& ready) {
	std::vector<size_t> oversized;
	const auto compatible = [&](size_t index) {
		const auto& candidate = candidates[index];
		if (!candidate.usable) return false;
		if (runtime != nullptr) {
			const auto& target = *candidate.specialization;
			if (!CanRebindComputeImages(program, specialization, target, &resources) || !ready(index)) return false;
			if (OversizedDenseRebind(program, specialization, target)) {
				oversized.push_back(index);
				return false;
			}
			return RebindComputeImages(program, *runtime, resources, specialization, target, resources);
		}
		return (rematerialize ? CanRebindComputeImages(program, specialization, *candidate.specialization, &resources)
		                      : AlignResources(program, resources, specialization, *candidate.specialization, nullptr)) &&
		       ready(index);
	};
	if (served < candidates.size() && compatible(served)) return served;
	size_t best_index = SIZE_MAX;
	size_t best_slots = SIZE_MAX;
	for (const bool heap_free: {true, false}) {
		if (runtime == nullptr && heap_free) continue;
		for (size_t index = 0; index < candidates.size(); ++index) {
			const auto& shape = *candidates[index].specialization;
			const auto  slots = shape.images.size() + shape.samplers.size();
			if (index == served || slots >= best_slots) continue;
			if (runtime != nullptr &&
			    std::ranges::none_of(shape.images, &ResourceSpecialization::Image::heap) != heap_free) {
				continue;
			}
			if (!compatible(index)) continue;
			if (runtime != nullptr) return index;
			best_index = index;
			best_slots = slots;
		}
	}
	std::stable_sort(oversized.begin(), oversized.end(), [&](size_t a, size_t b) {
		return candidates[a].specialization->images.size() < candidates[b].specialization->images.size();
	});
	for (const auto index: oversized) {
		if (RebindComputeImages(program, *runtime, resources, specialization, *candidates[index].specialization, resources))
			return index;
	}
	return best_index;
}

ComputeServeChoice ChooseComputeVariant(const ResourcePlan& program, std::span<const ComputeVariantCandidate> candidates,
                                        size_t served, ResourceSnapshot& resources,
                                        const ResourceSpecialization& specialization, const SrtRuntime& runtime,
                                        const std::function<bool(size_t)>& ready) {
	const auto closest = [] {
		auto refusal = ClosestServeRefusal();
		if (refusal.step == ServeRefusal::Step::None) refusal.step = ServeRefusal::Step::NoCandidate;
		return refusal;
	};
	auto best = FindComputeVariant(program, candidates, served, resources, specialization, false, nullptr, ready);
	if (best == SIZE_MAX) {
		const auto align = closest();
		ClearServeRefusal();
		best = FindComputeVariant(program, candidates, served, resources, specialization, true, &runtime, ready);
		if (best == SIZE_MAX) return {.align = align, .rebind = closest()};
		return {.index = best};
	}
	if (!AlignResources(program, resources, specialization, *candidates[best].specialization, &resources)) {
		return {.align = closest()};
	}
	return {.index = best};
}

static std::vector<ComputeVariantCandidate> ComputeCandidatesOf(std::span<const ComputeModuleState> modules, size_t exact) {
	std::vector<ComputeVariantCandidate> candidates;
	candidates.reserve(modules.size());
	for (size_t index = 0; index < modules.size(); ++index) {
		const auto& module = modules[index];
		candidates.push_back({.specialization = module.specialization, .usable = index != exact && !module.shared});
	}
	return candidates;
}

enum class ModuleReadiness : uint8_t { Unknown, NotBuilt, PushLayout, NotReady, Ready };

static std::function<bool(size_t)> ComputeReadyOf(std::span<const ComputeModuleState> modules, uint32_t push_data_cursor,
                                                  const ComputeModuleProbe* probe, std::vector<ModuleReadiness>& memo) {
	memo.assign(modules.size(), ModuleReadiness::Unknown);
	return [modules, push_data_cursor, probe, memo = &memo](size_t index) {
		auto& state = (*memo)[index];
		if (state == ModuleReadiness::Unknown) {
			const auto& module = modules[index];
			if (!(probe != nullptr ? probe->built(index) : module.built)) {
				state = ModuleReadiness::NotBuilt;
			} else if (module.push_start != PushData::StartFor(push_data_cursor, module.data_dwords)) {
				state = ModuleReadiness::PushLayout;
			} else {
				state = (probe != nullptr ? probe->pipeline_ready(index) : module.pipeline_ready) ? ModuleReadiness::Ready
				                                                                                  : ModuleReadiness::NotReady;
			}
		}
		if (state == ModuleReadiness::PushLayout) NoteServeRefusal(ServeRefusal::Step::PushLayout);
		if (state == ModuleReadiness::NotReady) NoteServeRefusal(ServeRefusal::Step::PipelineNotReady);
		return state == ModuleReadiness::Ready;
	};
}

size_t FindReadyComputeModule(const ResourcePlan& program, std::span<const ComputeModuleState> modules, size_t exact,
                              size_t served, bool calls, ResourceSnapshot& resources,
                              const ResourceSpecialization& specialization, uint32_t push_data_cursor,
                              bool rematerialize, const SrtRuntime* runtime, const ComputeModuleProbe* probe) {
	if (calls || !GenericComputeVariants()) {
		NoteServeRefusal(calls ? ServeRefusal::Step::Calls : ServeRefusal::Step::Disabled);
		return SIZE_MAX;
	}
	const auto                   candidates = ComputeCandidatesOf(modules, exact);
	std::vector<ModuleReadiness> memo;
	return FindComputeVariant(program, candidates, served, resources, specialization, rematerialize, runtime,
	                          ComputeReadyOf(modules, push_data_cursor, probe, memo));
}

ComputeServeChoice ServeComputeDispatch(const ResourcePlan& program, std::span<const ComputeModuleState> modules,
                                        size_t exact, size_t served, bool calls, ResourceSnapshot& resources,
                                        const ResourceSpecialization& specialization, const SrtRuntime& runtime,
                                        uint32_t push_data_cursor, const ComputeModuleProbe* probe) {
	if (calls || !GenericComputeVariants()) {
		const ServeRefusal refusal {.step = calls ? ServeRefusal::Step::Calls : ServeRefusal::Step::Disabled};
		return {.align = refusal, .rebind = refusal};
	}
	const auto                   candidates = ComputeCandidatesOf(modules, exact);
	std::vector<ModuleReadiness> memo;
	return ChooseComputeVariant(program, candidates, served, resources, specialization, runtime,
	                            ComputeReadyOf(modules, push_data_cursor, probe, memo));
}

bool ComputeFallbackFirst(const ResourcePlan& program, const ResourceSpecialization& specialization) {
	for (uint32_t i = 0; i < specialization.images.size(); ++i) {
		const auto& image = specialization.images[i];
		if (image.heap || image.table_capacity != 0u || DenseRoot(image, i)) return true;
	}
	return std::ranges::any_of(program.info.buffers, [](const BufferResource& buffer) {
		return buffer.formatted && !buffer.atomic && !buffer.scalar;
	});
}

bool NeedsComputeFallback(const ResourcePlan& program, const ResourceSpecialization& specialization) {
	if (ComputeFallbackFirst(program, specialization)) return true;
	for (uint32_t i = 0; i < specialization.images.size(); ++i)
		if (BankableImage(program, specialization.images[i], i)) return true;
	return false;
}

bool WidenSpecialization(const ResourcePlan& program, const ResourceSnapshot& snapshot,
                         const ResourceSpecialization&                  specialization,
                         std::span<const ResourceSpecialization* const> known, ResourceSpecialization& widened) {
	if (!GenericComputeVariants() || program.stage != ShaderType::Compute ||
	    !g_stable_indirect_layouts.load(std::memory_order_relaxed)) {
		return false;
	}
	std::vector<RootShape> images, samplers;
	std::vector<uint8_t>   deferred;
	if (!ImageShapes(program, specialization.images, images, deferred) ||
	    !SamplerShapes(program, specialization.samplers, samplers)) {
		return false;
	}
	std::vector<SrtRegion> regions;
	AddRegions(images, regions);
	AddRegions(samplers, regions);
	size_t prefix = 0;
	if (!RegionsTile(regions, snapshot.flattened_srt.size(), prefix)) return false;
	using Image   = ResourceSpecialization::Image;
	using Sampler = ResourceSpecialization::Sampler;
	std::vector<RootPlan<Image>>   image_plans;
	std::vector<RootPlan<Sampler>> sampler_plans;
	for (uint32_t root = 0; root < images.size(); ++root) image_plans.push_back(PlanOf(images[root], specialization.images));
	for (uint32_t root = 0; root < samplers.size(); ++root) {
		sampler_plans.push_back(PlanOf(samplers[root], specialization.samplers));
	}
	std::vector<Image>   image_forms(specialization.images.begin(),
	                                 specialization.images.begin() + static_cast<std::ptrdiff_t>(images.size()));
	std::vector<Sampler> sampler_forms(specialization.samplers.begin(),
	                                   specialization.samplers.begin() + static_cast<std::ptrdiff_t>(samplers.size()));
	std::vector<std::vector<RootPlan<Image>>>   known_images(images.size());
	std::vector<std::vector<RootPlan<Sampler>>> known_samplers(samplers.size());
	for (const auto* other: known) {
		std::vector<RootShape> other_images, other_samplers;
		std::vector<uint8_t>   other_deferred;
		if (other == nullptr || !ImageShapes(program, other->images, other_images, other_deferred) ||
		    other_deferred != deferred || !SamplerShapes(program, other->samplers, other_samplers)) {
			continue;
		}
		for (uint32_t root = 0; root < images.size(); ++root) {
			if (!(SlotForm(other->images[root]) == SlotForm(specialization.images[root]))) continue;
			auto plan = PlanOf(other_images[root], other->images);
			if (image_plans[root].layout == SlotLayout::Plain && plan.layout == SlotLayout::Search) {
				image_forms[root] = other->images[root];
			}
			MergePlan(image_plans[root], plan);
			known_images[root].push_back(std::move(plan));
		}
		for (uint32_t root = 0; root < samplers.size(); ++root) {
			if (!(SlotForm(other->samplers[root]) == SlotForm(specialization.samplers[root]))) continue;
			auto plan = PlanOf(other_samplers[root], other->samplers);
			if (sampler_plans[root].layout == SlotLayout::Plain && plan.layout == SlotLayout::Search) {
				sampler_forms[root] = other->samplers[root];
			}
			MergePlan(sampler_plans[root], plan);
			known_samplers[root].push_back(std::move(plan));
		}
	}
	const auto make_room = [](auto& plans, const auto& shapes, const auto& slots, const auto& known_plans) {
		for (uint32_t root = 0; root < plans.size(); ++root) {
			if (plans[root].layout != SlotLayout::Search || shapes[root].layout != SlotLayout::Search) continue;
			const auto natural = PlanOf(shapes[root], slots);
			for (const auto& [slot, count]: natural.groups) {
				if (count <= KnownCount(known_plans[root], slot)) continue;
				for (auto& group: plans[root].groups) {
					if (SlotForm(group.first) == SlotForm(slot)) group.second = std::max(group.second, RoomFor(count));
				}
			}
		}
	};
	make_room(image_plans, images, specialization.images, known_images);
	make_room(sampler_plans, samplers, specialization.samplers, known_samplers);
	widened = specialization;
	widened.images.resize(images.size());
	widened.samplers.resize(samplers.size());
	auto cursor = static_cast<uint32_t>(prefix);
	for (uint32_t root = 0; root < images.size(); ++root) {
		if (deferred[root] == 0u) PlaceRoot(root, image_plans[root], image_forms[root], widened.images, cursor);
	}
	for (uint32_t root = 0; root < samplers.size(); ++root) {
		PlaceRoot(root, sampler_plans[root], sampler_forms[root], widened.samplers, cursor);
	}
	for (uint32_t root = 0; root < images.size(); ++root) {
		if (deferred[root] != 0u) PlaceRoot(root, image_plans[root], image_forms[root], widened.images, cursor);
	}
	return true;
}
#endif

}
