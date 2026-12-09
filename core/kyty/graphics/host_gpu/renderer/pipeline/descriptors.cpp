#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/frameProfile.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/lodStats.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libc/include/RunReport.hpp"

#include <algorithm>
#include <optional>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

constexpr size_t MaxTableElements   = size_t {1} << 16u;
constexpr size_t TableElementBudget = 16 * MaxTableElements;
constexpr size_t TableStateBudgetBytes     = size_t {4} << 30u;
constexpr size_t PersistentDescriptorBytes = 40;

size_t TableStateBudget(const TextureCache& texture_cache) noexcept {
	const uint64_t target = texture_cache.MemoryBudget();
	if (target == 0) {
		return TableStateBudgetBytes;
	}
	return std::min<size_t>(TableStateBudgetBytes,
	                        std::max<size_t>(size_t {256} << 20u, static_cast<size_t>(target / 4u)));
}

bool LocalMemoryOverTarget(const GraphicContext& graphics) {
	if (!graphics.CanReportMemoryUsage()) {
		return false;
	}
	const auto local = graphics.GetLocalMemoryUsage();
	return local.target != 0 && local.usage > local.target;
}

constexpr auto TableOversized = [](const auto& table) {
	return table.elements.size() > (table.element_limit != 0u ? size_t {table.element_limit} : MaxTableElements);
};

constexpr size_t   MaxRuntimeStates             = 64;
constexpr size_t   MaxRuntimeRingSets           = 8;
constexpr uint32_t MinRuntimeStateCapacity      = 4096;
constexpr uint32_t RuntimeResolutionElements    = 1u << 18u;
constexpr uint64_t IdleTableFrames              = 120;
constexpr uint64_t IdleTablePressureFrames      = 30;

uint64_t RuntimeStateDescriptorBudget() {
	static const bool legacy = [] {
		const char* value = std::getenv("KYTY_RUNTIME_TABLE_LEGACY_BUDGET");
		if (value == nullptr || value[0] == '\0' || std::string_view(value) == "0") return false;
		if (std::string_view(value) != "1") {
			EXIT("invalid KYTY_RUNTIME_TABLE_LEGACY_BUDGET: %s (0 or 1)\n", value);
		}
		::Log::WriteToConsoleAndLog("[kyty-runtime-tables] legacy retention budget enabled (2097152 descriptors)\n");
		return true;
	}();
	return uint64_t {1} << (legacy ? 21u : 24u);
}

#if defined(_WIN32)
bool ExactLargeRuntimeTableCapacity(const GraphicContext& graphics) {
	const auto& device = graphics.GetPhysicalDeviceProperties();
	if (device.vendorID != 0x10de || device.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) return false;
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_RUNTIME_EXACT_CAPACITY");
		if (value == nullptr || value[0] == '\0' || std::string_view(value) == "0") return false;
		if (std::string_view(value) != "1") {
			EXIT("invalid KYTY_TABLE_RUNTIME_EXACT_CAPACITY: %s (0 or 1)\n", value);
		}
		::Log::WriteToConsoleAndLog("[kyty-runtime-tables] exact capacity enabled for large Windows NVIDIA sets\n");
		return true;
	}();
	return enabled;
}
#endif

bool SameGuestRange(const GuestRange& a, const GuestRange& b) {
	return a.address == b.address && a.size == b.size;
}

uint32_t RuntimeTableKey(const ShaderRecompiler::IR::ImageTableSnapshot* table) {
	if (table == nullptr) return 0u;
	uint64_t key = (table->base * 0x9e3779b97f4a7c15ull) ^ ((table->size + table->offset) * 0xc2b2ae3d27d4eb4full) ^
	               (uint64_t {table->entry_mask} << 1u) ^ (table->r128 ? 1u : 0u);
	key ^= key >> 32u;
	return static_cast<uint32_t>(key) | 1u;
}

uint32_t PaddedRuntimeTableStride(uint32_t count) {
	if (count >= 4096u) return (count + 4095u) & ~4095u;
	if (count >= 256u) return (count + 1023u) & ~1023u;
	if (count > 1u) return (count + 63u) & ~63u;
	return count;
}

}

bool TableDescriptorWrites(vk::DriverId driver) {
	enum class Forced { None, Writes, Copies };
	static const Forced forced = [] {
		const char* value = std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES");
		if (value == nullptr || value[0] == '\0') {
			return Forced::None;
		}
		if (std::string_view(value) == "1") {
			return Forced::Writes;
		}
		if (std::string_view(value) != "0") {
			EXIT("invalid KYTY_TABLE_DESCRIPTOR_WRITES: %s (0 or 1)\n", value);
		}
		return Forced::Copies;
	}();
	if (forced == Forced::None) {
		return driver == vk::DriverId::eMesaRadv;
	}
	return forced == Forced::Writes;
}

TableResolutionSettings ReadTableResolutionSettings() {
	TableResolutionSettings settings;
	if (const char* value = std::getenv("KYTY_TABLE_RESOLUTIONS"); value != nullptr && value[0] != '\0') {
		const std::string_view text(value);
		size_t                 capacity = 0;
		bool                   valid    = text.size() <= 4;
		for (const char digit: text) {
			valid    = valid && digit >= '0' && digit <= '9';
			capacity = capacity * 10 + static_cast<size_t>(digit - '0');
		}
		if (!valid || capacity == 0 || capacity > MaxTableResolutions) {
			EXIT("invalid KYTY_TABLE_RESOLUTIONS: %s (1 to %zu)\n", value, MaxTableResolutions);
		}
		settings.capacity = capacity;
	}
	return settings;
}

template <typename Fn>
void ForEachImageTable(const std::vector<ShaderRecompiler::IR::ImageResource>& images, Fn&& fn) {
	for (uint32_t i = 0; i < images.size(); i++) {
		const auto& image = images[i];
		if (image.table_capacity == 0u || image.table_capacity == ShaderRecompiler::IR::RuntimeTableCapacity) {
			continue;
		}
		const auto kind  = *ShaderRecompiler::IR::DescriptorBindingForImage(image);
		bool       first = true;
		for (uint32_t j = 0; j < i && first; j++) {
			first = images[j].table_capacity == 0u || images[j].table_capacity == ShaderRecompiler::IR::RuntimeTableCapacity ||
			        images[j].table_descriptor_base != image.table_descriptor_base ||
			        ShaderRecompiler::IR::DescriptorBindingForImage(images[j]) != kind;
		}
		if (first) {
			fn(i, kind);
		}
	}
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	} else if (texture.bank_mip_views) {
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

void AppendImageTableGaps(const vk::WriteDescriptorSet& whole, std::span<const ImageTableFill> tables,
                          std::vector<vk::WriteDescriptorSet>& gap_writes) {
	EXIT_IF(whole.dstArrayElement != 0 || whole.pImageInfo == nullptr);
	uint32_t next = 0;
	for (const auto& table: tables) {
		EXIT_IF(table.base < next || table.base + table.capacity > whole.descriptorCount);
		if (table.base > next) {
			auto gap            = whole;
			gap.dstArrayElement = next;
			gap.descriptorCount = table.base - next;
			gap.pImageInfo      = whole.pImageInfo + next;
			gap_writes.push_back(gap);
		}
		next = table.base + table.capacity;
	}
	if (next < whole.descriptorCount) {
		auto tail            = whole;
		tail.dstArrayElement = next;
		tail.descriptorCount = whole.descriptorCount - next;
		tail.pImageInfo      = whole.pImageInfo + next;
		gap_writes.push_back(tail);
	}
}

void AppendImageTableFills(const vk::WriteDescriptorSet& whole, std::span<const ImageTableFill> tables, bool writes,
                           vk::DescriptorSet persistent, std::span<const vk::DescriptorImageInfo> slot_infos,
                           std::span<const uint8_t> slot_live, std::vector<vk::WriteDescriptorSet>& table_writes,
                           std::vector<vk::CopyDescriptorSet>& table_copies) {
	EXIT_IF(!slot_live.empty() && slot_live.size() != slot_infos.size());
	const auto copy_range = [&](uint32_t element, uint32_t count) {
		vk::CopyDescriptorSet copy {};
		copy.srcSet          = persistent;
		copy.srcBinding      = whole.dstBinding;
		copy.srcArrayElement = element;
		copy.dstBinding      = whole.dstBinding;
		copy.dstArrayElement = element;
		copy.descriptorCount = count;
		table_copies.push_back(copy);
	};
	const auto copy_table = [&](const ImageTableFill& table, uint32_t offset, uint32_t count) {
		copy_range(table.base + offset, count);
		table_copies.back().srcArrayElement = table.Source() + offset;
	};
	const auto live = [&](uint32_t slot) { return slot_live.empty() || slot_live[slot] != 0; };
	for (const auto& table: tables) {
		EXIT_IF(table.base + table.capacity > whole.descriptorCount);
		if (!writes) {
			copy_table(table, 0u, table.capacity);
			continue;
		}
		EXIT_IF(size_t {table.first_slot} + table.capacity > slot_infos.size());
		for (uint32_t begin = 0; begin < table.capacity;) {
			const bool run_live = live(table.first_slot + begin);
			uint32_t   end      = begin + 1;
			while (end < table.capacity && live(table.first_slot + end) == run_live) {
				end++;
			}
			if (run_live) {
				auto write            = whole;
				write.dstArrayElement = table.base + begin;
				write.descriptorCount = end - begin;
				write.pImageInfo      = slot_infos.data() + table.first_slot + begin;
				table_writes.push_back(write);
			} else {
				copy_table(table, begin, end - begin);
			}
			begin = end;
		}
	}
}

void AppendImageTableSeed(uint32_t binding, vk::DescriptorType type, const ImageTableFill& table, bool writes,
                          vk::DescriptorSet set, vk::DescriptorSet persistent,
                          std::span<const vk::DescriptorImageInfo> slot_infos,
                          std::vector<vk::WriteDescriptorSet>&     seed_writes,
                          std::vector<vk::CopyDescriptorSet>&      seed_copies) {
	if (writes) {
		EXIT_IF(size_t {table.first_slot} + table.capacity > slot_infos.size());
		vk::WriteDescriptorSet seed {};
		seed.dstSet          = persistent;
		seed.dstBinding      = binding;
		seed.dstArrayElement = table.Source();
		seed.descriptorCount = table.capacity;
		seed.descriptorType  = type;
		seed.pImageInfo      = slot_infos.data() + table.first_slot;
		seed_writes.push_back(seed);
		return;
	}
	vk::CopyDescriptorSet copy {};
	copy.srcSet          = set;
	copy.srcBinding      = binding;
	copy.srcArrayElement = table.base;
	copy.dstSet          = persistent;
	copy.dstBinding      = binding;
	copy.dstArrayElement = table.Source();
	copy.descriptorCount = table.capacity;
	seed_copies.push_back(copy);
}

void PatchTableSetUpdate(vk::DescriptorSet set, std::vector<vk::WriteDescriptorSet>& writes,
                         std::span<const vk::WriteDescriptorSet> table_writes,
                         std::span<vk::CopyDescriptorSet>         copies,
                         std::span<const vk::WriteDescriptorSet> slot_set_writes) {
	writes.insert(writes.end(), table_writes.begin(), table_writes.end());
	for (auto& write: writes) {
		write.dstSet = set;
	}
	for (auto& copy: copies) {
		copy.dstSet = set;
	}
	writes.insert(writes.end(), slot_set_writes.begin(), slot_set_writes.end());
}

bool MarkLiveTableSlots(std::span<const uint32_t> slots, std::span<const vk::DescriptorImageInfo> slot_infos,
                        std::span<const vk::DescriptorImageInfo> infos, std::span<const uint8_t> element_live,
                        std::vector<uint8_t>& slot_live) {
	EXIT_IF(slots.size() != slot_infos.size() || element_live.size() != infos.size());
	slot_live.resize(slots.size());
	bool all_live = true;
	for (size_t slot = 0; slot < slots.size(); slot++) {
		const auto element = slots[slot];
		const auto view    = slot_infos[slot].imageView;
		const bool live    = view == nullptr || (element < infos.size() && element_live[element] != 0 &&
		                                      view == infos[element].imageView);
		slot_live[slot] = live ? 1 : 0;
		all_live        = all_live && live;
	}
	return all_live;
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static std::vector<GuestRange>
BoundBufferWrites(const ShaderRecompiler::IR::BufferResource& resource, uint64_t address,
                  uint64_t size, uint64_t invocations_x) {
	std::vector<GuestRange> writes;
	writes.reserve(resource.proven_writes.size());
	for (const auto& span: resource.proven_writes) {
		const auto words = span.per_invocation ? invocations_x : 1u;
		if (words == 0 || span.offset >= size || words > (size - span.offset) / sizeof(uint32_t)) {
			return {};
		}
		const GuestRange range {address + span.offset, words * sizeof(uint32_t)};
		if (!writes.empty() && range.address <= writes.back().End()) {
			auto& previous = writes.back();
			previous.size = std::max(previous.End(), range.End()) - previous.address;
		} else {
			writes.push_back(range);
		}
	}
	return writes;
}

static constexpr uint64_t BufferReachMinimum = uint64_t {4} << 20u;
static constexpr uint64_t BufferReachNotice  = uint64_t {256} << 20u;

static std::optional<GuestRange> BufferReachRange(const ShaderRecompiler::IR::CompiledShaderInfo& program, size_t index,
                                                  const ShaderRecompiler::IR::ResourceSnapshot& snapshot,
                                                  const PreparedBindings::BufferSource& source,
                                                  const ShaderRecompiler::IR::BufferReachDispatch& dispatch) {
	namespace IR         = ShaderRecompiler::IR;
	const auto& resource = program.info.buffers[index];
	if (resource.reach.empty() || source.address == 0 || source.size < BufferReachMinimum || index >= snapshot.buffers.size()) {
		return {};
	}
	const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[index]);
	const auto packed     = resource.packed_stride;
	if ((packed & IR::RuntimeBufferAddressing) != 0u &&
	    ((descriptor.SwizzleEnabled() && descriptor.Stride() != 0u) || descriptor.AddTid())) {
		return {};
	}
	const uint64_t stride = IR::HasRuntimeStride(packed) ? descriptor.Stride() : packed & IR::BufferStrideMask;
	const auto     bytes  = IR::BufferReachBytes(resource.reach, stride, dispatch, snapshot.user_data, program.user_data_base);
	if (!bytes) return {};
	const auto high = std::min(bytes->second, source.size);
	const auto low  = std::min(bytes->first, high);
	if (low == 0 && high == source.size) return {};
	if (low == high) return GuestRange {source.address, sizeof(uint32_t)};
	return GuestRange {source.address + low, high - low};
}

static void NoteBufferReach(const ShaderRecompiler::IR::CompiledShaderInfo& program, size_t index,
                            const PreparedBindings::BufferSource& source, const GuestRange& reach) {
	static std::mutex                             mutex;
	static std::unordered_map<uint64_t, uint64_t> noted;
	{
		std::lock_guard lock(mutex);
		auto&           largest = noted[program.shader_hash ^ (uint64_t {index} * 0x9e3779b97f4a7c15ull)];
		if (source.size <= largest) return;
		largest = source.size;
	}
	::Log::WriteToConsoleAndLog(fmt::format("[kyty-mirror] shader 0x{:016x} resource {} reaches {:.1f} MiB at 0x{:x} of its "
	                                        "{:.1f} MiB range at 0x{:x}\n",
	                                        program.shader_hash, index, static_cast<double>(reach.size) / (1024.0 * 1024.0),
	                                        reach.address, static_cast<double>(source.size) / (1024.0 * 1024.0),
	                                        source.address));
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset,
                    uint64_t invocations_x, bool use_proven_writes, std::optional<GuestRange> reach = std::nullopt) {
	buffer_offset = 0;

	const auto& [address, size] = source;
	if (address == 0 || size == 0) {
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment =
	    resource.uniform_index == UINT32_MAX
	        ? graphics.StorageMinAlignment()
	        : std::max<vk::DeviceSize>(
	              graphics.StorageMinAlignment(),
	              graphics.GetPhysicalDeviceProperties().limits.minUniformBufferOffsetAlignment);
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto&      queries  = context.GetOcclusionQueries();
	const bool counters = queries.PrepareRead(address, size);
	auto& cache = context.GetBufferCache();
	auto [buffer, offset] = [&] {
		if (reach) {
			auto writes = use_proven_writes ? BoundBufferWrites(resource, address, size, invocations_x) : std::vector<GuestRange> {};
			if (!std::ranges::all_of(writes, [&](const GuestRange& write) {
				    return write.address >= reach->address && write.End() <= reach->End();
			    })) {
				writes.clear();
			}
			return cache.ObtainReach(address, size, *reach, resource.written, resource.formatted, writes);
		}
		if (use_proven_writes) {
			const auto writes = BoundBufferWrites(resource, address, size, invocations_x);
			if (!writes.empty()) {
				return cache.ObtainRangeWithProvenWrites(address, size, writes);
			}
		}
		return cache.ObtainRange(address, size, resource.written, resource.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
	}();
	if (counters) {
		queries.NoteReadTarget(address, size, *buffer, offset);
	}
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range = Common::AlignDown(
	    vk::DeviceSize {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange},
	    vk::DeviceSize {4});
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const auto available = std::min<vk::DeviceSize>(max_range, buffer->Size() - aligned_offset);
	const auto range = std::min(Common::AlignUp(size + adjustment, vk::DeviceSize {4}), available);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, range};
	if (resource.written) {
		const auto written = reach.value_or(GuestRange {address, size});
		context.GetTextureCache().InvalidateMemoryFromGPU(written.address, written.size);
	}
	return result;
}

static vk::DescriptorBufferInfo StreamedStorageBuffer(RenderContext& context, uint64_t offset, uint64_t size,
                                                      const ShaderRecompiler::IR::BufferResource& resource,
                                                      uint32_t&                                   buffer_offset) {
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = resource.uniform_index == UINT32_MAX
	                            ? graphics.StorageMinAlignment()
	                            : std::max<vk::DeviceSize>(
	                                  graphics.StorageMinAlignment(),
	                                  graphics.GetPhysicalDeviceProperties().limits.minUniformBufferOffsetAlignment);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	buffer_offset             = static_cast<uint32_t>(offset - aligned_offset);
	const auto& stream        = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto  available     = stream.Size() - aligned_offset;
	const auto  range         = std::min(Common::AlignUp(size + buffer_offset, vk::DeviceSize {4}), available);
	return {stream.Handle(), aligned_offset, range};
}

static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

struct SampledDepthBindingSupport {
	bool resource_ok = false;
	bool encoding_ok = false;
	bool view_ok     = false;

	[[nodiscard]] bool Supported() const { return resource_ok && encoding_ok && view_ok; }
};

static SampledDepthBindingSupport
CheckSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                         const ShaderTextureResource& descriptor, const Image& image,
                         vk::Format view_format) {
	return {
	    .resource_ok = IsSupportedSampledDepthResource(resource),
	    .encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                   IsSupportedDepthTextureEncoding(descriptor, resource.r128),
	    .view_ok =
	        IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW()),
	};
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const auto [resource_ok, encoding_ok, view_ok] =
	    CheckSampledDepthBinding(resource, descriptor, image, view_format);
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? uint_resource && (ShaderRecompiler::IR::NarrowImageAtomic(resource)
	                            ? format == resource.conversion_format
	                            : Prospero::IsSupportedAtomicImageFormat(format, resource.atomic64))
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: shader=0x%016" PRIx64 " resource=%d descriptor=%d encoding=%d "
	     "format=%d class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     Common::HackNotice::CurrentShaderSlot(), resource_ok, descriptor_ok,
	     encoding_ok, format_ok, static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static bool TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, vk::Format format,
                            const SurfaceFormatInfo& surface_format, bool storage,
                            uint32_t view_levels, uint32_t image_layers, ImageViewInfo& view,
                            std::string& unsupported) {
	view             = {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		unsupported =
		    fmt::format("texture minimum LOD exceeds last mip level: min_lod={} last_level={}",
		                descriptor.MinLod(), descriptor.LastLevel());
		return false;
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	const auto base_layer = descriptor.Type() == Prospero::ImageType::kColor1D ||
	                                descriptor.Type() == Prospero::ImageType::kColor2D
	                            ? 0u
	                            : descriptor.BaseArray5();
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				unsupported = "texture array base layer is out of bounds";
				return false;
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = base_layer;
			if (view.base_layer >= image_layers) {
				unsupported = "texture base layer is out of bounds";
				return false;
			}
			view.layer_count = 1;
			break;
		default: unsupported = "unsupported texture view dimension"; return false;
	}
	return true;
}

static bool MatchTextureMipView(ImageInfo& info, ImageInfo physical, uint32_t physical_levels,
                                bool metadata, uint32_t view_levels, uint32_t& base_level);

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	if (base_level >= physical_levels) {
		ImageInfo  physical = info;
		const auto mip      = info.MipExtent(base_level);
		physical.extent     = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		if (MatchTextureMipView(info, std::move(physical), view_levels, metadata, view_levels,
		                        base_level)) {
			return true;
		}
	}
	return MatchTextureMipView(info, info, physical_levels, metadata, view_levels, base_level);
}

static bool MatchTextureMipView(ImageInfo& info, ImageInfo physical, uint32_t physical_levels,
                                bool metadata, uint32_t view_levels, uint32_t& base_level) {
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		const auto& left  = physical.mip_layout[target];
		const auto& right = info.mip_layout[source];
		return left.offset == right.offset && left.size == right.size &&
		       left.pitch == right.pitch && left.height == right.height &&
		       left.tail_x == right.tail_x && left.tail_y == right.tail_y &&
		       left.surface_z == right.surface_z &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

static TextureDescDerivation DeriveTextureDesc(const ShaderRecompiler::IR::ImageResource& resource,
                                               const ShaderTextureResource& descriptor) {
	using RunReport::NullImageCause;
	const auto unsupported = [](NullImageCause cause, std::string reason,
	                            vk::Format format = vk::Format::eUndefined,
	                            vk::Format view = vk::Format::eUndefined) {
		TextureDescDerivation derived;
		derived.unsupported = std::move(reason);
		derived.refusal = cause;
		derived.pixel_format = format;
		derived.view_format = view;
		return derived;
	};
	const bool storage = resource.written;
	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		return unsupported(NullImageCause::InvalidMipView, fmt::format(
		    "unsupported texture mip view: base={} last={} levels={} max={} type={} tile={} "
		    "class={} numeric={} dimension={} mip_mode={} read={} written={} "
		    "dwords={:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x}",
		    base_level, last_level, levels, descriptor.MaxMip(),
		    static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		    static_cast<uint32_t>(resource.resource_class),
		    static_cast<uint32_t>(resource.numeric_class),
		    static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		    resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		    descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		    descriptor.fields[6], descriptor.fields[7]));
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool shader_conversion =
	    surface_format.conversion_format != Prospero::BufferFormat::kInvalid;
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		return unsupported(NullImageCause::NumericClassMismatch, fmt::format("sampled image numeric class mismatch: numeric={} format={} "
		                               "addr={:#018x}",
		                               static_cast<uint32_t>(resource.numeric_class),
		                               static_cast<uint32_t>(format), address),
		                   surface_format.vk_format, surface_format.vk_format);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	const bool    promoted_r8  = storage && ShaderRecompiler::IR::NarrowImageAtomic(resource);
	auto pixel_format = promoted_r8 ? vk::Format::eR32Uint : surface_format.vk_format;
	if (resource.depth_compare) {
		if (const auto* depth_format = FindGuestDepthFormatPolicy(format)) {
			pixel_format = depth_format->depth_attachment_format;
		}
	}
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto block_bytes   = Prospero::BlockCompressedBytesPerBlock(format);
	const bool meta_compress = block_bytes == 0 && !resource.r128 && descriptor.MetaCompress();
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (meta_compress && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (promoted_r8 && (samples != 1 || (meta_compress && desc.info.metadata.kind != ImageMetadataKind::Dcc))) {
		return unsupported(NullImageCause::UnsupportedElementFormat,
		                   fmt::format("8-bit atomic storage needs a single-sample image without non-DCC metadata: "
		                               "samples={} tile={} addr={:#018x}",
		                               samples, static_cast<uint32_t>(tile), address),
		                   pixel_format, view_format);
	}
	const bool element_layout = desc.info.HasElementLayout();
	if (!element_layout || !desc.info.HasTiledLayout()) {
		const auto cause = element_layout ? NullImageCause::UnsupportedTiling : NullImageCause::UnsupportedElementFormat;
		auto derived = unsupported(cause, fmt::format(
		    "{}: format={} tile={} type={} extent={}x{}x{} "
		    "levels={} layers={} addr={:#018x} "
		    "dwords={:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x}",
		    element_layout ? "unsupported tiled texture layout"
		                   : "unsupported texture element format",
		    static_cast<uint32_t>(format), static_cast<uint32_t>(tile),
		    static_cast<uint32_t>(descriptor.Type()), width, height, depth, levels, image_layers,
		    address, descriptor.fields[0], descriptor.fields[1], descriptor.fields[2],
		    descriptor.fields[3], descriptor.fields[4], descriptor.fields[5], descriptor.fields[6],
		    descriptor.fields[7]), pixel_format, view_format);
		derived.unknown_tiling = true;
		derived.desc.info      = std::move(desc.info);
		return derived;
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           meta_compress, view_levels,
		                           view_base)) {
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				return unsupported(NullImageCause::InvalidMipView, fmt::format(
				    "unsupported texture mip view changes physical layout: base={} last={} max={} "
				    "extent={}x{}x{} tile={}",
				    base_level, last_level, max_mip, width, height, depth,
				    static_cast<uint32_t>(tile)), pixel_format, view_format);
			}
			view_levels                = physical_levels - base_level;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	const auto alignment = desc.info.DataAlignment();
	if (desc.info.data.size == 0 || alignment == 0 ||
	    (address & (static_cast<uint64_t>(alignment) - 1u)) != 0) {
		return unsupported(NullImageCause::InvalidDataRange, fmt::format(
		    "unsupported texture data range: addr={:#018x} size={:#x} alignment={:#x} "
		    "dwords={:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x},{:08x}",
		    address, desc.info.data.size, alignment, descriptor.fields[0], descriptor.fields[1],
		    descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		    descriptor.fields[6], descriptor.fields[7]), pixel_format, view_format);
	}
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (meta_compress && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	std::string view_unsupported;
	if (!TextureViewInfo(resource, descriptor, view_format, surface_format, storage, view_levels,
	                     desc.info.resources.layers, desc.view_info, view_unsupported)) {
		return unsupported(NullImageCause::InvalidView, std::move(view_unsupported), pixel_format, view_format);
	}
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;
	const auto data_size = desc.info.data.size;
	return {std::move(desc), shader_conversion, pixel_format, view_format, data_size};
}

size_t RenderExecutor::TextureDescKeyHash::operator()(const TextureDescKey& key) const noexcept {
	std::array<uint64_t, 7> lanes {};
	static_assert(sizeof(key.dwords) + sizeof(key.view) <= sizeof(lanes));
	std::memcpy(lanes.data(), key.dwords.data(), sizeof(key.dwords));
	std::memcpy(reinterpret_cast<uint8_t*>(lanes.data()) + sizeof(key.dwords), key.view.data(),
	            sizeof(key.view));
	constexpr std::array<uint64_t, 7> Multipliers {
	    0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0xd6e8feb86659fd93ull,
	    0xff51afd7ed558ccdull, 0xc4ceb9fe1a85ec53ull, 0x94d049bb133111ebull};
	uint64_t hash = 0;
	for (size_t i = 0; i < lanes.size(); i++) {
		const auto mixed = (lanes[i] ^ (lanes[i] >> 31u)) * Multipliers[i];
		hash ^= (mixed << (i * 9u % 64u)) | (mixed >> ((64u - i * 9u % 64u) % 64u));
	}
	hash ^= hash >> 32u;
	hash *= 0x9e3779b97f4a7c15ull;
	return static_cast<size_t>(hash ^ (hash >> 29u));
}

RenderExecutor::TextureDescKey
RenderExecutor::MakeTextureDescKey(const ShaderRecompiler::IR::ImageResource&   resource,
                                   const ShaderRecompiler::IR::DescriptorValue& value) {
	TextureDescKey key {};
	key.dwords  = value.dwords;
	key.view[0] = static_cast<uint32_t>(resource.resource_class) |
	              (static_cast<uint32_t>(resource.numeric_class) << 8u) |
	              (static_cast<uint32_t>(resource.dimension) << 16u) |
	              (static_cast<uint32_t>(resource.mip_mode) << 24u);
	key.view[1] = resource.mip_count;
	key.view[2] = static_cast<uint32_t>(resource.conversion_format);
	key.view[3] = resource.shader_swizzle;
	key.view[4] =
	    static_cast<uint32_t>(resource.read) | (static_cast<uint32_t>(resource.written) << 1u) |
	    (static_cast<uint32_t>(resource.atomic) << 2u) |
	    (static_cast<uint32_t>(resource.depth_compare) << 3u) |
	    (static_cast<uint32_t>(resource.cube) << 4u) | (static_cast<uint32_t>(resource.r128) << 5u) |
	    (static_cast<uint32_t>(resource.heap) << 6u) | (static_cast<uint32_t>(resource.skip_degamma) << 7u);
	return key;
}

bool RenderExecutor::ReuseTextureLookup(TextureDescDerivation& derived, TextureBinding& binding) {
	auto&       texture_cache = m_context.GetTextureCache();
	auto&       found         = derived.found;
	auto*       image         = found.image.Get(texture_cache.m_slot_images);
	const auto& range         = found.desc.info.data;
	if (image == nullptr || !image->registered || image->binding.needs_rebind ||
	    texture_cache.HasPendingHtileClear(found.image.id, *image) ||
	    ImageLookupState::Of(found.image.id, *image) != found.state) {
		found.valid = false;
		return false;
	}
	if (const auto set_epoch = texture_cache.ImageSetEpoch(); found.image_set_epoch != set_epoch) {
		if (texture_cache.ImageEpochInRegion(range.address, range.size) > found.image_set_epoch) {
			found.valid = false;
			return false;
		}
		found.image_set_epoch = set_epoch;
	}
	image->tick_accessed_last = texture_cache.m_gc_tick;
	texture_cache.TouchImage(*image);
	if (binding.copied_from != &derived || binding.copied_revision != found.revision ||
	    binding.image_id != found.image.id || binding.image_serial != found.image.serial ||
	    binding.image_view != found.view) {
		binding.image_id        = found.image.id;
		binding.image_serial    = found.image.serial;
		binding.image_view      = found.view;
		binding.desc            = found.desc;
		binding.copied_from     = &derived;
		binding.copied_revision = found.revision;
	}
	binding.layout = vk::ImageLayout::eUndefined;
	binding.mip_views.clear();
	binding.lookup = &derived;
	binding.reused = true;
	return true;
}

static const ShaderRecompiler::IR::ImageResource& BankedImageView(const ShaderRecompiler::IR::ImageResource& resource,
                                                                 const ShaderRecompiler::IR::ResourceSnapshot& snapshot,
                                                                 ShaderRecompiler::IR::ImageResource&         skipping) {
	const auto root = resource.indirect_root;
	if (root == ShaderRecompiler::IR::ImageResource::NoIndirectImage ||
	    resource.indirect_mapping_offset != ShaderRecompiler::IR::RuntimeImageBank || root >= snapshot.graphics_image_banks.size() ||
	    (snapshot.graphics_image_banks[root] & ShaderRecompiler::IR::ImageBankSkipDegamma) == 0u)
		return resource;
	skipping              = resource;
	skipping.skip_degamma = true;
	return skipping;
}

static void ReportDeclinedTiling(const ShaderRecompiler::IR::ImageResource&   resource,
                                 const ShaderRecompiler::IR::DescriptorValue& value,
                                 bool table_candidate, const ImageInfo& info) {
	const bool indirect =
	    resource.indirect_root != ShaderRecompiler::IR::ImageResource::NoIndirectImage &&
	    resource.indirect_mapping_offset != ShaderRecompiler::IR::RuntimeImageBank;
	if (!table_candidate && !resource.heap && !indirect) {
		return;
	}
	static std::mutex                           mutex;
	static std::vector<std::array<uint32_t, 8>> seen;
	{
		std::scoped_lock lock {mutex};
		if (seen.size() >= 64u || std::ranges::find(seen, value.dwords) != seen.end()) {
			return;
		}
		seen.push_back(value.dwords);
	}
	std::fprintf(stderr,
	             "[kyty-tiled] declined %s candidate: shader 0x%016llx, format %u, tile mode %u, "
	             "%ux%ux%u, %u levels, words %08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	             table_candidate ? "table" : resource.heap ? "image heap" : "indirect image",
	             static_cast<unsigned long long>(Common::HackNotice::CurrentShaderSlot()),
	             static_cast<uint32_t>(info.guest_format), static_cast<uint32_t>(info.tile_mode),
	             info.extent.width, info.extent.height, info.extent.depth, info.resources.levels,
	             value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
	             value.dwords[4], value.dwords[5], value.dwords[6], value.dwords[7]);
}

static void NoteNullImage(RunReport::NullImageCause cause, vk::Format image_format, vk::Format view_format) {
	Common::FrameProfile::RecordFailure(static_cast<uint8_t>(RunReport::FailureKind::NullImage),
	                                    static_cast<uint8_t>(cause), static_cast<int32_t>(image_format),
	                                    static_cast<int32_t>(view_format));
	if (Common::FrameProfile::On()) [[unlikely]] {
		const auto format = fmt::format("{} as {}", vk::to_string(image_format), vk::to_string(view_format));
		Common::FrameProfile::Failure(Common::FrameProfile::EventKind::NullImage, Common::FrameProfile::OpKind::None,
		                              Common::HackNotice::CurrentShaderSlot(),
		                              RunReport::NullImageNames[static_cast<size_t>(cause)], format);
	}
}

static void NoteBufferFormatDefects(const ShaderModule& module, const ShaderRecompiler::IR::ResourceSnapshot& snapshot) {
	namespace IR = ShaderRecompiler::IR;
	const auto& buffers = module.info.info.buffers;
	const auto  program = module.info.shader_hash;
	for (uint32_t i = 0; i < buffers.size() && i < snapshot.buffers.size(); ++i) {
		const auto& resource = buffers[i];
		if (!resource.formatted || snapshot.buffers[i].dword_count != 4u) continue;
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[i]);
		if (descriptor.NumRecords() == 0u) continue;
		const auto found = IR::FindFormattedBufferDefect(module.plan, resource, i, descriptor);
		if (found == IR::FormattedBufferDefect::None) continue;
		const auto defect = found == IR::FormattedBufferDefect::UndecodableFormat ? RunReport::BufferDefect::UndecodableFormat
		                                                                          : RunReport::BufferDefect::ReservedDstSel;
		Common::FrameProfile::RecordFailure(static_cast<uint8_t>(RunReport::FailureKind::Buffer),
		                                    RunReport::BufferDefectCause(defect, static_cast<uint32_t>(descriptor.Format())),
		                                    static_cast<int32_t>(static_cast<uint32_t>(program)),
		                                    static_cast<int32_t>(static_cast<uint32_t>(program >> 32u)));
	}
}

static TextureBinding DeclineTableView(TextureCache::ImageDesc& desc, vk::Format image_format,
                                       vk::Format view_format) {
	NoteNullImage(RunReport::NullImageCause::IncompatibleView, image_format, view_format);
	Common::HackNotice::Report(
	    "bindless table texture bound as null image",
	    "RenderExecutor::ResolveTexture (incompatible image view)", 0, 0,
	    fmt::format("texture 0x{:016x} image format {} view format {}", desc.info.data.address,
	                static_cast<int>(image_format), static_cast<int>(view_format)), false);
	TextureBinding binding {ImageId {}, nullptr, std::move(desc)};
	binding.declined = true;
	return binding;
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value,
                                              bool table_candidate, TableTextureRanges* examined) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto       descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage    = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull()) {
		return {.layout = vk::ImageLayout::eGeneral};
	}

	using RunReport::NullImageCause;
	const auto key    = MakeTextureDescKey(resource, value);
	auto       cached = m_texture_descs.find(key);
	if (cached == m_texture_descs.end()) {
		auto derived = DeriveTextureDesc(resource, descriptor);
		if (derived.unknown_tiling) {
			ReportDeclinedTiling(resource, value, table_candidate, derived.desc.info);
			derived.desc = {};
		}
		if (m_texture_descs.size() >= MaxTextureDescs) {
			m_clear_texture_descs = true;
		}
		cached = m_texture_descs.emplace(key, std::move(derived)).first;
	}
	auto& derived = cached->second;
	const bool candidate =
	    table_candidate || resource.heap ||
	    (resource.indirect_root != ShaderRecompiler::IR::ImageResource::NoIndirectImage &&
	     resource.indirect_mapping_offset != ShaderRecompiler::IR::RuntimeImageBank);
	if (!candidate && !derived.unsupported.empty()) {
		EXIT("%s\n", derived.unsupported.c_str());
	}
	if (candidate) {
		const auto& info = derived.desc.info;
		const auto cause = !derived.unsupported.empty() ? derived.refusal
		                   : !info.data.Valid() ? NullImageCause::DataOutsideGuestMemory
		                   : info.metadata.kind != ImageMetadataKind::None &&
		                         !GuestRange {info.metadata.range.address, std::max<uint64_t>(info.metadata.range.size, 1)}.Valid()
		                       ? NullImageCause::MetadataOutsideGuestMemory
		                       : NullImageCause::Count;
		if (cause != NullImageCause::Count) {
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				const auto* declined = derived.unsupported.empty() ? RunReport::NullImageNames[static_cast<size_t>(cause)].data()
				                                                  : derived.unsupported.c_str();
				LOGF("Texture: a T# candidate the host cannot view is bound as a null image "
				     "(shader 0x%016" PRIx64 "): %s\n",
				     Common::HackNotice::CurrentShaderSlot(), declined);
			}
			NoteNullImage(cause, derived.pixel_format, derived.view_format);
			return {.layout = vk::ImageLayout::eGeneral};
		}
	}
	if (resource.heap &&
	    !m_context.IsMapped(derived.desc.info.data.address, derived.desc.info.data.size)) {
		NoteNullImage(NullImageCause::UnmappedMemory, derived.pixel_format, derived.view_format);
		return {.layout = vk::ImageLayout::eGeneral};
	}
	const bool reusable = !table_candidate && !storage && examined == nullptr &&
	                      resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic &&
	                      derived.desc.info.metadata.kind == ImageMetadataKind::None &&
	                      !derived.desc.info.HasStencil();
	if (reusable && derived.found.valid) {
		TextureBinding binding;
		if (ReuseTextureLookup(derived, binding)) {
			return binding;
		}
	}
	auto        desc              = derived.desc;
	const bool  shader_conversion = derived.shader_conversion;
	const auto  pixel_format      = derived.pixel_format;
	const auto  view_format       = derived.view_format;

	if (examined != nullptr) {
		examined->data = desc.info.data;
		examined->metadata =
		    desc.info.metadata.kind != ImageMetadataKind::None ? desc.info.metadata.range : GuestRange {};
	}
	if (table_candidate &&
	    ((!Libs::LibKernel::Memory::IsBackingOrZeroReadable(desc.info.data.address, desc.info.data.size) &&
	      !texture_cache.IsRegionGpuModified(desc.info.data.address, desc.info.data.size)) ||
	     (desc.info.metadata.kind != ImageMetadataKind::None &&
	      !Libs::LibKernel::Memory::IsBackingOrZeroReadable(desc.info.metadata.range.address,
	                                                        desc.info.metadata.range.size)))) {
		NoteNullImage(NullImageCause::UnreadableMemory, pixel_format, view_format);
		return {.layout = vk::ImageLayout::eGeneral};
	}
	desc.candidate = candidate;
	ImageId     depth_source;
	auto        refusal = NullImageCause::TextureCacheDeclined;
	auto        id      = table_candidate
	                          ? texture_cache.FindImageSpeculative(desc, shader_conversion, &depth_source, &refusal)
	                          : texture_cache.FindImage(desc, shader_conversion, &refusal);
	if (!id && depth_source) {
		id = texture_cache.FindDepthCopy(depth_source, desc.info);
	}
	if (!id) {
		NoteNullImage(refusal, pixel_format, view_format);
		if (table_candidate) {
			Common::HackNotice::Report("bindless table texture bound as null image",
			                           "RenderExecutor::ResolveTexture (texture cache declined)", 0, 0,
			                           RunReport::NullImageNames[static_cast<size_t>(refusal)], false);
			return {id, nullptr, std::move(desc)};
		}
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	const ImageId live_stencil_copy =
	    stencil_association && storage ? texture_cache.FindLiveStencilStorageCopy(id, desc) : ImageId {};
	if (live_stencil_copy) {
		id = live_stencil_copy;
		ValidateStorageColorView(texture_cache.GetImage(id).info.pixel_format, view_format,
		                         descriptor.DstSelXYZW());
	} else if (stencil_association) {
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		if (candidate &&
		    !CheckSampledDepthBinding(resource, descriptor, *image, pixel_format).Supported()) {
			if (table_candidate) {
				return DeclineTableView(desc, image->info.pixel_format, pixel_format);
			}
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				LOGF("Texture: a T# candidate the host cannot sample as depth is bound as a null "
				     "image (shader 0x%016" PRIx64 ", texture 0x%016" PRIx64
				     ", T# words 6-7 %08x,%08x)\n",
				     Common::HackNotice::CurrentShaderSlot(), desc.info.data.address,
				     descriptor.fields[6], descriptor.fields[7]);
			}
			NoteNullImage(NullImageCause::IncompatibleDepthView, image->info.pixel_format, pixel_format);
			return {.layout = vk::ImageLayout::eGeneral};
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		const auto format = ShaderRecompiler::IR::ReadsDepthBits(resource)
		                        ? Prospero::BufferFormat::k16UNorm
		                        : descriptor.Format();
		desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), format, pixel_format,
		                                          resource.skip_degamma);
		if (IsPromotedR8(image->info) && !IsPromotedR8(desc.info) &&
		    PromotedR8ViewFormat(desc.view_info.format) != vk::Format::eUndefined) {
			desc.view_info = PromotedR8SampledView(desc.view_info);
		}
		if (table_candidate && !IsSupportedSampledColorView(image->info.pixel_format,
		                                                    desc.view_info.format,
		                                                    descriptor.DstSelXYZW())) {
			return DeclineTableView(desc, image->info.pixel_format, desc.view_info.format);
		}
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	TextureBinding binding {id, nullptr, std::move(desc)};
	binding.image_serial = texture_cache.GetImage(id).serial;
	if (reusable && !stencil_association && !image->info.HasStencil()) {
		binding.lookup = &derived;
	}
	return binding;
}

TextureBinding RenderExecutor::ResolveTableTexture(
    const ShaderRecompiler::IR::ImageResource&   root,
    const ShaderRecompiler::IR::DescriptorValue& value, TableTextureRanges* examined) {
	if (ShaderRecompiler::IR::ImageTableSlotCompatible(root, value)) {
		auto texture = ResolveTexture(root, value, true, examined);
		if (texture.image_id) return texture;
	}
	return {.layout = vk::ImageLayout::eGeneral};
}

size_t RenderExecutor::TableDescriptorHash::operator()(
    const std::array<uint32_t, 8>& dwords) const noexcept {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (const auto dword: dwords) {
		hash = (hash ^ dword) * 0x100000001b3ull;
		hash ^= hash >> 29u;
	}
	return static_cast<size_t>(hash);
}

size_t RenderExecutor::TableResolutionKeyHash::operator()(
    const ShaderRecompiler::IR::ImageResource& root) const noexcept {
	const std::array<uint32_t, 16> fields {root.descriptor_index,
	                                       static_cast<uint32_t>(root.resource_class),
	                                       static_cast<uint32_t>(root.numeric_class),
	                                       static_cast<uint32_t>(root.dimension),
	                                       static_cast<uint32_t>(root.mip_mode),
	                                       root.mip_count,
	                                       static_cast<uint32_t>(root.conversion_format),
	                                       root.shader_swizzle,
	                                       static_cast<uint32_t>(root.srgb_decode),
	                                       (root.read ? 1u : 0u) | (root.written ? 2u : 0u) |
	                                           (root.atomic ? 4u : 0u) | (root.atomic64 ? 8u : 0u) |
	                                           (root.unfiltered_access_only ? 16u : 0u) |
	                                           (root.sample_access_only ? 32u : 0u) |
	                                           (root.depth_compare ? 64u : 0u) |
	                                           (root.skip_degamma ? 128u : 0u) | (root.cube ? 256u : 0u) |
	                                           (root.r128 ? 512u : 0u) | (root.heap ? 1024u : 0u),
	                                       root.indirect_root,
	                                       root.indirect_mapping_offset,
	                                       root.indirect_search_iterations,
	                                       static_cast<uint32_t>(root.indirect_resources.size()),
	                                       root.table_descriptor_base,
	                                       root.source};
	uint64_t hash = 0xcbf29ce484222325ull;
	const auto mix = [&hash](uint32_t value) {
		hash = (hash ^ value) * 0x100000001b3ull;
		hash ^= hash >> 29u;
	};
	for (const auto field: fields) {
		mix(field);
	}
	for (const auto resource: root.indirect_resources) {
		mix(resource);
	}
	return static_cast<size_t>(hash);
}

void RenderExecutor::ConfigureTableResolutions() {
	const auto settings = ReadTableResolutionSettings();
	m_table_resolutions.Configure(settings.capacity);
}

void RenderExecutor::RetireTableResolution(TableResolution& table) {
	m_table_element_count -= std::min(m_table_element_count, table.elements.size());
	if (!table.elements.empty()) {
		m_retired_table_elements.push_back(std::move(table.elements));
	}
	table.elements.clear();
	table.slots.clear();
	table.slots_id = 0;
}

void RenderExecutor::TrimTableResolutions() {
	const auto weight = [](const TableResolution& table) { return table.elements.size(); };
	const auto retire = [this](TableResolution& table) { RetireTableResolution(table); };
	while (m_table_element_count > TableElementBudget / 4 * 3 &&
	       m_table_resolutions.ClearLeastRecent(weight, retire)) {
	}
}

size_t RenderExecutor::TableStateBytes(const TableBindingState& state) {
	const auto bytes = [](const auto& items) { return items.capacity() * sizeof(*items.data()); };
	uint64_t   descriptors    = static_cast<bool>(state.slot_set) ? state.slot_set_descriptors : 0u;
	size_t     ring_snap_bytes = 0;
	for (const auto& entry: state.ring) {
		descriptors += entry.descriptors;
		ring_snap_bytes += entry.non_table_bytes.capacity();
	}
	const size_t version_map_bytes =
	    state.version_to_element.bucket_count() * sizeof(void*) +
	    state.version_to_element.size() * (sizeof(std::pair<const uint32_t, uint32_t>) + 2 * sizeof(void*));
	return sizeof(state) + bytes(state.ranges) + bytes(state.values) + bytes(state.elements) + bytes(state.slots) +
	       bytes(state.infos) + bytes(state.slot_infos) + bytes(state.element_slot_head) +
	       bytes(state.element_slot_count) + bytes(state.slot_prev) + bytes(state.slot_next) + version_map_bytes +
	       bytes(state.spans) + bytes(state.always) + bytes(state.always_settled) + bytes(state.always_watched) +
	       bytes(state.unchecked_backing) + bytes(state.marks) +
	       bytes(state.checked) + bytes(state.ring) + ring_snap_bytes + bytes(state.slot_log) + state.watch.Bytes() +
	       descriptors * PersistentDescriptorBytes;
}

size_t RenderExecutor::TrimTableBindings() {
	size_t slots = 0;
	size_t bytes = 0;
	for (const auto& [program, state]: m_table_states) {
		slots += state.values.capacity();
		bytes += TableStateBytes(state);
	}
	m_table_state_bytes = bytes;
	const size_t budget         = TableStateBudget(m_context.GetTextureCache());
	const size_t RingTrimTarget = budget * 3 / 4;
	if (bytes <= RingTrimTarget) {
		return slots;
	}
	constexpr uint64_t RecentPreparations = 256;
	std::vector<std::tuple<bool, uint64_t, uint64_t>> candidates;
	candidates.reserve(m_table_states.size());
	const auto frame = CurrentFrame();
	for (const auto& [program, state]: m_table_states) {
		if (state.last_prepared > m_table_reset_stamp) {
			continue;
		}
		const bool recent = frame != 0u ? state.last_frame >= frame
		                                : m_table_prepare_stamp - state.last_prepared < RecentPreparations;
		candidates.emplace_back(recent, state.last_prepared, program);
	}
	std::ranges::sort(candidates);
	auto& semaphore = m_context.GetCommandScheduler().GetMasterSemaphore();
	auto& heap      = m_context.GetDescriptorHeap();
	semaphore.Refresh();
	const auto trim_rings = [&](bool trim_recent, size_t keep_per_key, size_t target_bytes,
	                            uint64_t min_idle_prepares = 0u) {
		for (const auto& [recent, stamp, program]: candidates) {
			if (bytes <= target_bytes) {
				break;
			}
			if (recent != trim_recent) {
				continue;
			}
			const auto found = m_table_states.find(program);
			if (found == m_table_states.end() || found->second.ring.size() <= keep_per_key) {
				continue;
			}
			auto& state = found->second;
			for (;;) {
				if (bytes <= target_bytes || state.ring.size() <= keep_per_key) {
					break;
				}
				size_t victim_idx = state.ring.size();
				for (size_t i = 0; i < state.ring.size(); i++) {
					const auto& entry = state.ring[i];
					if (!semaphore.IsFree(entry.tick)) {
						continue;
					}
					if (min_idle_prepares != 0u &&
					    (m_table_prepare_stamp < entry.last_used_prepare ||
					     m_table_prepare_stamp - entry.last_used_prepare <= min_idle_prepares)) {
						continue;
					}
					size_t peers = 0;
					for (const auto& peer: state.ring) {
						if (peer.signature == entry.signature && peer.placement == entry.placement) {
							++peers;
						}
					}
					if (peers <= keep_per_key) {
						continue;
					}
					if (victim_idx == state.ring.size() || entry.tick < state.ring[victim_idx].tick) {
						victim_idx = i;
					}
				}
				if (victim_idx == state.ring.size()) {
					break;
				}
				const auto freed_bytes = state.ring[victim_idx].descriptors * PersistentDescriptorBytes +
				                         state.ring[victim_idx].non_table_bytes.capacity();
				heap.ReleasePersistent(state.ring[victim_idx].set);
				state.ring.erase(state.ring.begin() + static_cast<std::ptrdiff_t>(victim_idx));
				bytes -= std::min(bytes, freed_bytes);
			}
		}
	};
	trim_rings(false, 1u, RingTrimTarget);
	const size_t IdleExcessTarget = budget * 7 / 8;
	if (bytes > IdleExcessTarget) {
		trim_rings(true, 8u, IdleExcessTarget, 256u);
	}
	const size_t RecentTrimTarget = budget * 15 / 16;
	if (bytes > RecentTrimTarget) {
		trim_rings(true, 8u, RecentTrimTarget);
	}
	if (bytes > budget) {
		trim_rings(true, 4u, budget);
	}
	m_table_state_bytes = bytes;
	if (bytes <= budget) {
		return slots;
	}
	for (auto& [recent, order, program]: candidates) {
		if (recent) {
			order = UINT64_MAX - order;
		}
	}
	std::ranges::sort(candidates);
	for (const auto& [recent, stamp, program]: candidates) {
		if (bytes <= budget) {
			break;
		}
		const auto found = m_table_states.find(program);
		auto&      state = found->second;
		if (!std::ranges::all_of(state.ring, [&](const auto& entry) { return semaphore.IsFree(entry.tick); })) {
			continue;
		}
		UnpinTableBindings(state);
		heap.ReleasePersistent(state.slot_set);
		for (const auto& entry: state.ring) {
			heap.ReleasePersistent(entry.set);
		}
		slots -= state.values.capacity();
		bytes -= std::min(bytes, TableStateBytes(state));
		m_table_states.erase(found);
		m_table_stats.retired_bindings++;
		m_runtime_stats.fixed_retired++;
	}
	m_table_state_bytes = bytes;
	return slots;
}

void RenderExecutor::LogTableSummary(size_t binding_slots) {
	auto&      stats = m_table_stats;
	const auto now   = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now().time_since_epoch())
                                                 .count());
	if (stats.window_ns == 0) {
		stats.window_ns = now;
		return;
	}
	if (now - stats.window_ns < 10'000'000'000ull) {
		return;
	}
	const auto seconds = static_cast<double>(now - stats.window_ns) / 1e9;
	const auto cache   = m_table_resolutions.TakeCounters();
	const auto taken   = stats;
	stats              = {.resets = taken.resets, .window_ns = now, .idle_logged = taken.idle_logged};
	if (taken.bindings == 0 || (taken.prepared == 0 && taken.idle_logged)) {
		return;
	}
	stats.idle_logged = taken.prepared == 0;
	size_t max_ring   = 0;
	for (const auto& [program, state]: m_table_states) {
		max_ring = std::max(max_ring, state.ring.size());
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-tables] summary of the last {:.0f} s: {} of {} binding preparations had image tables; {} reused "
	    "their table state, {} rebuilt it ({} without a finished state, {} after a table entry it used was "
	    "renewed, {} with other tables); {} finished states left invalid ({} for a renewed table entry, {} for "
	    "a size mismatch); table cache of {} entries, one generation per entry: {} lookups, {} hits, {} new keys, "
	    "{} keys made again after an eviction, {} evictions, {} cleared past {} elements, {} cleared for the element "
	    "budget, {} generation bumps; {} entries in use, {} keys seen, {} elements; "
	    "{} shader bindings retained with {} slots ({:.1f} MiB of a {} MiB ceiling), {} bindings retired; {} reused "
	    "tables rebound over {} elements, "
	    "{} elements checked, {} full scans; ring: inflight={} patched={} expired={} alloc={} evicted={} "
	    "ring_transient={} copied_slots={} max_ring={}; watch_visits: pending={} untracked={} img={} elem={} bound={}; "
	    "pending_stay: depth={} storage={} target={} view={} layout={} other={}; "
	    "rebind_depth=(dc={} sc={} di={} sp={}) view_why=(htile={} unreg={} dirty={} state={})\n",
	    seconds, taken.prepared, taken.bindings, taken.reused, taken.prepared - taken.reused, taken.unfinished,
	    taken.renewed, taken.layout, taken.left_renewed + taken.left_size, taken.left_renewed, taken.left_size,
	    m_table_resolutions.Capacity(), cache.lookups, cache.hits, cache.created, cache.recreated, cache.evicted,
	    cache.overflowed, MaxTableElements, cache.trimmed, cache.generations, m_table_resolutions.Size(),
	    m_table_resolutions.KnownKeys(), m_table_element_count, m_table_states.size(), binding_slots,
	    static_cast<double>(m_table_state_bytes) / static_cast<double>(1u << 20u),
	    TableStateBudget(m_context.GetTextureCache()) >> 20u,
	    taken.retired_bindings, taken.rebinds, taken.elements, taken.candidates, taken.full_scans,
	    taken.ring_reused_inflight, taken.ring_patched, taken.ring_log_expired,
	    taken.ring_cold_alloc, taken.ring_evicted, taken.ring_transient, taken.copy_descriptors, max_ring,
	    taken.cand_pending, taken.cand_untracked, taken.cand_img_journal, taken.cand_elem_journal, taken.cand_bound,
	    taken.pending_depth, taken.pending_storage, taken.pending_target, taken.pending_view, taken.pending_layout,
	    taken.pending_other, taken.pending_rebind_dc, taken.pending_rebind_sc, taken.pending_rebind_di,
	    taken.pending_rebind_sp, taken.pending_view_htile, taken.pending_view_unreg, taken.pending_view_dirty,
	    taken.pending_view_state));
}

RenderExecutor::TableResolution&
RenderExecutor::FindTableResolution(const ShaderRecompiler::IR::ImageResource& root, uint32_t table_key) {
	auto view                 = root;
	view.source               = table_key;
	view.first_use_pc         = 0;
	view.table                = ShaderRecompiler::IR::ImageResource::NoImageTable;
	view.table_capacity       = 0;
	view.table_mapping_offset = 0;
	view.table_entry_mask     = 0;
	view.descriptor_index      = UINT32_MAX;
	view.table_descriptor_base = UINT32_MAX;
	view.paired_view           = ShaderRecompiler::IR::ImageResource::NoIndirectImage;
	view.indirect_mapping_offset = 0;
	view.indirect_search_iterations = 0;
	view.indirect_resources.clear();
	if (view.indirect_root != ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
		view.indirect_root = 0;
	}
	auto& resolution = m_table_resolutions.Find(
	    view, [this](TableResolution& table) { RetireTableResolution(table); }, TableOversized);
	resolution.element_limit = table_key != 0u ? RuntimeResolutionElements : 0u;
	return resolution;
}

bool RenderExecutor::TableElementBackingReadable(const TableElementResolution& element) {
	const auto& data = element.range;
	const bool  data_readable =
	    Libs::LibKernel::Memory::IsBackingOrZeroReadable(data.address, data.size) ||
	    m_context.GetTextureCache().IsRegionGpuModified(data.address, data.size);
	return data_readable &&
	       (element.metadata_range.Empty() ||
	        Libs::LibKernel::Memory::IsBackingOrZeroReadable(element.metadata_range.address,
	                                                         element.metadata_range.size));
}

RenderExecutor::TableElementResolution&
RenderExecutor::ResolveTableElement(TableResolution&                             table,
                                    const ShaderRecompiler::IR::DescriptorValue& value,
                                    uint64_t stamp, TableElementResolution* known) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
	bool       inserted      = false;
	if (known == nullptr) {
		static constexpr std::array<uint32_t, 8> null_descriptor {};
		const auto& key = ShaderRecompiler::IR::ImageTableSlotCompatible(table.root, value)
		                      ? value.dwords
		                      : null_descriptor;
		const auto [entry, emplaced] = table.elements.try_emplace(key);
		known                        = &entry->second;
		inserted                     = emplaced;
		m_table_element_count += emplaced ? 1 : 0;
	}
	auto& element = *known;
	if (inserted) {
		if (m_free_table_element_versions.empty()) {
			element.version_slot = static_cast<uint32_t>(m_table_element_versions.size());
			m_table_element_versions.push_back(0);
		} else {
			element.version_slot = m_free_table_element_versions.back();
			m_free_table_element_versions.pop_back();
		}
	}
	if (!inserted && element.prepared_stamp == stamp) {
		return element;
	}
	const auto set_epoch = texture_cache.ImageSetEpoch();
	const bool settled =
	    !element.volatile_dcc ||
	    texture_cache.ColorClearSettled(element.texture.desc, element.clear_memo) ||
	    texture_cache.ColorClearApplied(element.texture.image_id, element.texture.desc);
	if (!inserted && settled) {
		if (element.permanent ||
		    (element.checked_epoch == set_epoch && element.backing_epoch == backing_epoch)) {
			return element;
		}
		if (element.backing_epoch != backing_epoch && element.backing_checkable &&
		    TableElementBackingReadable(element) == element.backing_readable) {
			element.backing_epoch = backing_epoch;
		}
		const auto image_epoch =
		    element.range.Valid()
		        ? texture_cache.ImageEpochInRegion(element.range.address, element.range.size)
		        : 0;
		if (image_epoch <= element.image_epoch && element.backing_epoch == backing_epoch) {
			element.checked_epoch = set_epoch;
			return element;
		}
	}
	const auto prepared_stamp = element.prepared_stamp;
	const auto prepared_index = element.prepared_index;
	const auto version_slot   = element.version_slot;
	const auto old_image      = element.texture.TableImage();
	const bool old_declined   = element.texture.declined;
	const auto old_view_h     = element.texture.image_view;
	const auto old_layout     = element.texture.layout;
	const auto old_desc_type  = element.texture.desc.type;
	const auto old_view_info  = element.texture.desc.view_info;
	const auto old_view       = element.view;
	element                   = {};
	element.prepared_stamp    = prepared_stamp;
	element.prepared_index    = prepared_index;
	element.version_slot      = version_slot;
	element.image_epoch       = set_epoch;
	element.checked_epoch     = set_epoch;
	element.backing_epoch     = backing_epoch;
	TableTextureRanges examined {};
	element.texture = ResolveTableTexture(table.root, value, &examined);
	const bool same_binding = !inserted && element.texture.TableImage() == old_image &&
	                          element.texture.declined == old_declined &&
	                          element.texture.desc.type == old_desc_type &&
	                          element.texture.desc.view_info == old_view_info;
	if (same_binding) {
		if (element.texture.image_id) {
			element.texture.image_view = old_view_h;
			element.texture.layout     = old_layout;
			element.view               = old_view;
		}
	} else {
		TableElementChanged(element);
	}
	const auto& data = element.texture.desc.info.data;
	if (!data.Empty()) {
		element.range        = data;
		element.volatile_dcc = element.texture.desc.info.metadata.kind == ImageMetadataKind::Dcc;
		if (element.texture.desc.info.metadata.kind != ImageMetadataKind::None) {
			element.metadata_range = element.texture.desc.info.metadata.range;
		}
		element.backing_checkable = data.Valid();
		element.backing_readable  = element.backing_checkable && TableElementBackingReadable(element);
	} else if (!ShaderRecompiler::IR::ImageTableSlotCompatible(table.root, value)) {
		element.permanent = true;
	} else {
		element.range             = examined.data;
		element.metadata_range    = examined.metadata;
		element.backing_checkable = examined.data.Valid() && examined.metadata.ValidOrEmpty();
		element.backing_readable  = element.backing_checkable && TableElementBackingReadable(element);
	}
	return element;
}

vk::Sampler RenderExecutor::NativeSampler(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                          uint32_t                                        index,
                                          const ShaderRecompiler::IR::DescriptorValue&    value) {
	const auto& sampler = program.info.samplers[index];
	auto descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(
	    sampler.runtime_descriptor ? ShaderRecompiler::IR::RuntimeSamplerCandidate(sampler) : value);
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	uint64_t hash = sampler.integer_border ? 0x9e3779b97f4a7c15ull : 0;
	hash ^= static_cast<uint64_t>(sampler.depth_compare);
	for (const auto field: descriptor.fields) {
		hash = (hash ^ field) * 0x100000001b3ull;
	}
	auto& entry = m_sampler_memo[(hash ^ (hash >> 32u)) % m_sampler_memo.size()];
	if (entry.sampler != nullptr && entry.integer_border == sampler.integer_border && entry.depth_compare == sampler.depth_compare &&
	    std::memcmp(entry.fields.data(), descriptor.fields, sizeof(entry.fields)) == 0) {
		return entry.sampler;
	}
	const auto native = m_context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border, sampler.depth_compare);
	std::memcpy(entry.fields.data(), descriptor.fields, sizeof(entry.fields));
	entry.integer_border = sampler.integer_border;
	entry.depth_compare  = sampler.depth_compare;
	entry.sampler        = native;
	return native;
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      cache  = context.GetBufferCache();
	const auto offset = cache.StreamUpload(data.data(), data.size_bytes(), 256);
	auto&      buffer = cache.GetUtilityBuffer(MemoryUsage::Stream);
	return {buffer.Handle(), offset, data.size_bytes()};
}

static void CopyGpuFlatLoads(RenderContext& context, const vk::DescriptorBufferInfo& target,
                             std::span<const ShaderRecompiler::IR::GpuFlatLoad> loads,
                             vk::PipelineStageFlags consumer_stage) {
	auto& cache = context.GetBufferCache();
	std::vector<std::pair<vk::Buffer, vk::BufferCopy>> copies;
	copies.reserve(loads.size());
	for (const auto& load: loads) {
		const auto bytes            = uint64_t {load.count} * sizeof(uint32_t);
		const auto [buffer, offset] = cache.ObtainRange(load.address, bytes, false);
		copies.push_back({buffer->Handle(),
		                  vk::BufferCopy {offset, target.offset + uint64_t {load.slot} * sizeof(uint32_t),
		                                  bytes}});
	}
	auto& command = context.GetCommandScheduler().Current();
	command.EndRendering();
	const auto        native = command.Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
	                       nullptr);
	for (const auto& [source, copy]: copies) {
		native.copyBuffer(source, target.buffer, 1, &copy);
	}
	vk::BufferMemoryBarrier2 after {};
	after.srcStageMask        = vk::PipelineStageFlagBits2::eCopy;
	after.srcAccessMask       = vk::AccessFlagBits2::eTransferWrite;
	after.dstStageMask        = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(consumer_stage)};
	after.dstAccessMask       = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eUniformRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = target.buffer;
	after.offset              = target.offset;
	after.size                = target.range;
	vk::DependencyInfo dependency {};
	dependency.setBufferMemoryBarriers(after);
	native.pipelineBarrier2(dependency);
}

static bool TableTextureStale(const TextureBinding& texture, const Image* image) {
	if (!texture.image_id) {
		return false;
	}
	if (image == nullptr || (!image->registered && !image->info.data.Empty()) ||
	    image->binding.needs_rebind || (image->is_depth_copy && !image->depth_copy_source)) {
		return true;
	}
	return !image->info.IsDepth() && !image->is_stencil_copy &&
	       !image->info.data.Empty() &&
	       !ImageViewOps::FormatsCompatible(image->backing.format, texture.desc.view_info.format);
}

static bool TableViewKeepable(const ImageLookupState& state, const Image& image) {
	return !state.cpu_dirty && !state.buffer_modified &&
	       !image.HasPendingHtileClear() && !image.is_stencil_copy &&
	       (!image.info.data.Empty() || image.is_depth_copy);
}

static bool TableViewCurrent(const TextureCache& texture_cache, const Image& image,
                             const TextureBinding& texture, const TableViewMemo& view) {
	return view.valid && texture.image_view &&
	       ImageLookupState::Of(texture.image_id, image) == view.state &&
	       !image.HasPendingHtileClear() &&
	       (!image.is_depth_copy || texture_cache.DepthCopyCurrent(image));
}

static bool ReadsStencilPlane(const Image& image, const TextureCache::ImageDesc& desc) {
	return image.info.HasStencil() && desc.info.data.address >= image.info.stencil.address &&
	       desc.info.data.End() <= image.info.stencil.End();
}

static bool TableWatchDepthUnsafe(const Image& image, const TextureBinding& texture) {
	return image.is_stencil_copy || static_cast<bool>(image.depth_id) ||
	       (image.info.IsDepth() && ReadsStencilPlane(image, texture.desc));
}

static bool DepthTableElement(TextureCache& texture_cache, const TextureBinding& texture) {
	if (!texture.image_id) return false;
	const auto& image = texture_cache.GetImage(texture.image_id);
	return image.info.IsDepth() &&
	       (TableWatchDepthUnsafe(image, texture) || image.info.metadata.kind == ImageMetadataKind::Htile);
}

static bool ImageReadReady(const Image& image, const TextureBinding& texture) {
	const auto layout = image.info.IsDepth() && (!image.info.data.Empty() || image.is_depth_copy)
	                        ? image.ReadLayout()
	                        : vk::ImageLayout::eGeneral;
	if (texture.layout != layout) {
		return false;
	}
	const auto ready = [&](const VulkanImageState& state) {
		return image.ReadReady(state, layout, vk::AccessFlagBits2::eShaderRead);
	};
	const auto& subresources = image.backing.subresource_states;
	const auto& view         = texture.desc.view_info;
	ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
	                             view.layer_count};
	if (image.info.IsVolume()) {
		range.base_layer  = 0;
		range.layer_count = 1;
	}
	const auto& resources = image.info.resources;
	const bool  partial   = range.base_level != 0 || range.level_count != resources.levels ||
	                     range.base_layer != 0 || range.layer_count != resources.layers;
	if (!partial && subresources.empty()) {
		return ready(image.backing.state);
	}
	if (subresources.empty()) {
		return ready(image.backing.state);
	}
	if (subresources.size() != size_t {resources.levels} * resources.layers) {
		return false;
	}
	for (uint32_t level = range.base_level; level < range.base_level + range.level_count; level++) {
		for (uint32_t layer = range.base_layer; layer < range.base_layer + range.layer_count;
		     layer++) {
			const auto index = size_t {level} * resources.layers + layer;
			if (index >= subresources.size() || !ready(subresources[index])) {
				return false;
			}
		}
	}
	return true;
}

static bool TableImageReady(const Image& image, const TextureBinding& texture) {
	return !image.binding.is_target && !image.binding.shader_write && !image.binding.force_general &&
	       texture.desc.type != TextureCache::BindingType::Storage && ImageReadReady(image, texture);
}

void RenderExecutor::MarkTablePages(TableBindingState& state, PreparedBindings& prepared,
                                    uint64_t address, uint64_t size) {
	if (size == 0) {
		return;
	}
	constexpr uint32_t PageBits = TextureCache::ImagePageBits;
	const uint64_t     first    = address >> PageBits;
	const uint64_t     last =
	    (size > UINT64_MAX - address ? UINT64_MAX : address + size - 1) >> PageBits;
	const uint64_t from = first > state.max_span ? first - state.max_span : 0;
	auto span = std::ranges::lower_bound(state.spans, from, {}, &TableBindingState::PageSpan::first);
	for (; span != state.spans.end() && span->first <= last; ++span) {
		if (span->last >= first) {
			prepared.MarkTableElement(state.marks, state.mark_stamp, span->element);
		}
	}
}

void RenderExecutor::MarkTableChanges(TableBindingState& state, PreparedBindings& prepared) {
	const auto backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
	if (backing_epoch != state.backing_epoch) {
		for (const auto element: state.unchecked_backing) {
			prepared.MarkTableElement(state.marks, state.mark_stamp, element);
		}
		m_table_changes.clear();
		if (Libs::LibKernel::Memory::BackingChangesSince(state.backing_epoch, m_table_changes)) {
			for (const auto& [address, size]: m_table_changes) {
				MarkTablePages(state, prepared, address, size);
			}
		} else {
			for (uint32_t element = 0; element < state.elements.size(); element++) {
				prepared.MarkTableElement(state.marks, state.mark_stamp, element);
			}
		}
		state.backing_epoch = backing_epoch;
	}
	auto&      texture_cache = m_context.GetTextureCache();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	if (set_epoch != state.set_epoch) {
		m_table_changes.clear();
		const bool known = texture_cache.ForEachImageSetChangeSince(
		    state.set_epoch,
		    [&](uint64_t address, uint64_t size) { m_table_changes.emplace_back(address, size); });
		if (known) {
			for (const auto& [address, size]: m_table_changes) {
				MarkTablePages(state, prepared, address, size);
			}
		} else {
			for (uint32_t element = 0; element < state.elements.size(); element++) {
				prepared.MarkTableElement(state.marks, state.mark_stamp, element);
			}
		}
		state.set_epoch = set_epoch;
	}
}

void RenderExecutor::RebuildTableSpans(TableBindingState& state) {
	constexpr uint32_t PageBits = TextureCache::ImagePageBits;
	state.spans.clear();
	state.max_span = 0;
	for (uint32_t element = 0; element < state.elements.size(); element++) {
		auto&       entry      = state.elements[element];
		const auto& resolution = *entry.resolution;
		entry.span_range       = resolution.range;
		entry.span_metadata    = resolution.metadata_range;
		for (const auto& range: {resolution.range, resolution.metadata_range}) {
			if (range.size == 0) {
				continue;
			}
			const uint64_t first = range.address >> PageBits;
			const uint64_t last  = (range.size > UINT64_MAX - range.address
			                            ? UINT64_MAX
			                            : range.address + range.size - 1) >>
			                      PageBits;
			state.spans.push_back({first, last, element});
			state.max_span = std::max(state.max_span, last - first);
		}
	}
	std::ranges::sort(state.spans, {}, &TableBindingState::PageSpan::first);
}

void RenderExecutor::AddTableSpans(TableBindingState& state, uint32_t element) {
	constexpr uint32_t PageBits   = TextureCache::ImagePageBits;
	auto&              entry      = state.elements[element];
	const auto&        resolution = *entry.resolution;
	entry.span_range              = resolution.range;
	entry.span_metadata           = resolution.metadata_range;
	for (const auto& range: {resolution.range, resolution.metadata_range}) {
		if (range.size == 0) {
			continue;
		}
		const uint64_t first = range.address >> PageBits;
		const uint64_t last  = (range.size > UINT64_MAX - range.address
		                            ? UINT64_MAX
		                            : range.address + range.size - 1) >>
		                      PageBits;
		state.spans.push_back({first, last, element});
		state.max_span = std::max(state.max_span, last - first);
	}
}

void RenderExecutor::MergeTableSpans(TableBindingState& state, size_t sorted) {
	auto& spans = state.spans;
	if (sorted == spans.size()) {
		return;
	}
	const auto middle = spans.begin() + static_cast<std::ptrdiff_t>(sorted);
	std::stable_sort(middle, spans.end(), [](const auto& a, const auto& b) {
		return a.first < b.first;
	});
	m_table_spans.clear();
	m_table_spans.reserve(spans.size());
	std::ranges::merge(std::ranges::subrange(spans.begin(), middle),
	                   std::ranges::subrange(middle, spans.end()),
	                   std::back_inserter(m_table_spans), {}, &TableBindingState::PageSpan::first,
	                   &TableBindingState::PageSpan::first);
	spans.swap(m_table_spans);
}

void RenderExecutor::UnpinTableBindings(TableBindingState& state) {
	auto& texture_cache = m_context.GetTextureCache();
	for (auto& element: state.elements) {
		if (element.pinned.id) {
			texture_cache.UnpinImage(element.pinned);
			element.pinned = {};
		}
	}
	state.valid = false;
	state.watch.Invalidate();
}

void RenderExecutor::TrackTableElement(TableBindingState& state, uint32_t element) {
	using Checked       = TableBindingState::Checked;
	const auto& checked = state.checked[element];
	state.watch.Track(element, checked.image != Checked::None, checked.image < Checked::NullImage, checked.image,
	                  checked.element);
}

void RenderExecutor::AttachTableSlot(TableBindingState& state, uint32_t slot, uint32_t element) {
	const uint32_t head = state.element_slot_head[element];
	state.slot_prev[slot] = UINT32_MAX;
	state.slot_next[slot] = head;
	if (head != UINT32_MAX) {
		state.slot_prev[head] = slot;
	}
	state.element_slot_head[element] = slot;
	if (state.element_slot_count[element]++ == 0) {
		EXIT_IF(state.unused_elements == 0);
		state.unused_elements--;
	}
}

void RenderExecutor::DetachTableSlot(TableBindingState& state, uint32_t slot) {
	const uint32_t element = state.slots[slot];
	const uint32_t prev    = state.slot_prev[slot];
	const uint32_t next    = state.slot_next[slot];
	if (prev != UINT32_MAX) {
		state.slot_next[prev] = next;
	} else {
		state.element_slot_head[element] = next;
	}
	if (next != UINT32_MAX) {
		state.slot_prev[next] = prev;
	}
	state.slot_prev[slot] = UINT32_MAX;
	state.slot_next[slot] = UINT32_MAX;
	EXIT_IF(state.element_slot_count[element] == 0);
	if (--state.element_slot_count[element] == 0) {
		state.unused_elements++;
	}
}

void RenderExecutor::IndexTableSlots(TableBindingState& state) {
	const auto elements = state.elements.size();
	const auto slots    = state.slots.size();
	state.element_slot_head.assign(elements, UINT32_MAX);
	state.element_slot_count.assign(elements, 0);
	state.slot_prev.assign(slots, UINT32_MAX);
	state.slot_next.assign(slots, UINT32_MAX);
	state.unused_elements = static_cast<uint32_t>(elements);
	state.version_to_element.clear();
	state.version_to_element.reserve(elements);
	for (uint32_t index = 0; index < elements; index++) {
		state.version_to_element.emplace(state.elements[index].resolution->version_slot, index);
	}
	for (uint32_t slot = static_cast<uint32_t>(slots); slot-- > 0;) {
		AttachTableSlot(state, slot, state.slots[slot]);
	}
}

void RenderExecutor::PatchTableSlots(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                     const ShaderRecompiler::IR::ResourceSnapshot&   snapshot,
                                     TableBindingState& state, PreparedBindings& prepared, uint64_t stamp) {
	auto& texture_cache = m_context.GetTextureCache();
	const ShaderRecompiler::IR::DescriptorValue null_value {.dword_count = 8u};
	std::vector<uint32_t> roots;
	ForEachImageTable(program.info.images,
	                  [&](uint32_t root_index, auto ) { roots.push_back(root_index); });
	const size_t sorted_spans = state.spans.size();
	for (const auto& changed: m_table_changed_slots) {
		auto&       range = state.ranges[changed.range];
		const auto& table = *snapshot.image_tables.at(program.info.images.at(roots.at(changed.range)).table);
		const auto& value = changed.index != 0u && changed.index < table.slots.size()
		                        ? table.slots[changed.index]
		                        : null_value;
		state.values[changed.slot] = value;
		auto&                   resolution = *range.resolution;
		auto&                   memo       = resolution.slots[changed.index];
		TableElementResolution* element    = nullptr;
		bool                    resolved   = false;
		if (memo.element != nullptr && memo.dwords == value.dwords) {
			element = memo.element;
		} else {
			if (const auto found = resolution.elements.find(value.dwords);
			    found != resolution.elements.end()) {
				element = &found->second;
			} else {
				element  = &ResolveTableElement(resolution, value, stamp);
				resolved = true;
			}
			resolution.slots_id = 0;
			memo = {value.dwords, element, element->version_slot};
		}
		const auto version_slot = memo.version_slot;
		if (const auto found = state.version_to_element.find(version_slot);
		    found != state.version_to_element.end()) {
			const auto index = found->second;
			if (index < state.elements.size() && state.elements[index].resolution == element) {
				if (state.slots[changed.slot] != index) {
					DetachTableSlot(state, changed.slot);
					state.slots[changed.slot] = index;
					AttachTableSlot(state, changed.slot, index);
					m_table_moved_slots.push_back(changed.slot);
				}
				continue;
			}
		}
		if (!resolved) {
			(void)ResolveTableElement(resolution, value, stamp, element);
		}
		const auto index = static_cast<uint32_t>(state.elements.size());
		state.elements.push_back({.resolution = element, .table = &resolution, .source = value});
		auto& entry = state.elements.back();
		if (element->volatile_dcc || (!state.compute && DepthTableElement(texture_cache, element->texture))) {
			state.always.push_back(index);
		} else if (!element->permanent && !element->backing_checkable) {
			state.unchecked_backing.push_back(index);
		}
		entry.pinned = element->texture.TableImage();
		texture_cache.PinImage(entry.pinned);
		state.infos.emplace_back();
		state.marks.push_back(0);
		state.checked.emplace_back();
		state.element_slot_head.push_back(UINT32_MAX);
		state.element_slot_count.push_back(0);
		state.unused_elements++;
		AddTableSpans(state, index);
		EXIT_IF(version_slot == UINT32_MAX);
		state.version_to_element[version_slot] = index;
		DetachTableSlot(state, changed.slot);
		state.slots[changed.slot] = index;
		AttachTableSlot(state, changed.slot, index);
		prepared.MarkTableElement(state.marks, state.mark_stamp, index);
	}
	MergeTableSpans(state, sorted_spans);
	if (state.unused_elements > std::max<size_t>(64, state.elements.size() / 16)) {
		DropUnusedTableElements(state, prepared);
	}
}

void RenderExecutor::DropUnusedTableElements(TableBindingState& state, PreparedBindings& prepared) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto count         = static_cast<uint32_t>(state.elements.size());
	auto&      remap         = m_table_remap;
	remap.assign(count, UINT32_MAX);
	uint32_t kept = 0;
	for (uint32_t element = 0; element < count; element++) {
		auto& entry = state.elements[element];
		if (state.element_slot_count[element] == 0) {
			if (entry.pinned.id) {
				texture_cache.UnpinImage(entry.pinned);
			}
			continue;
		}
		remap[element] = kept;
		if (kept != element) {
			state.elements[kept] = std::move(entry);
			state.infos[kept]    = state.infos[element];
			state.marks[kept]    = state.marks[element];
			state.checked[kept]  = state.checked[element];
		}
		kept++;
	}
	state.elements.resize(kept);
	state.infos.resize(kept);
	state.marks.resize(kept);
	state.checked.resize(kept);
	for (auto& slot: state.slots) {
		slot = remap[slot];
	}
	const auto renumber = [&](std::vector<uint32_t>& elements) {
		std::erase_if(elements, [&](uint32_t element) { return remap[element] == UINT32_MAX; });
		for (auto& element: elements) {
			element = remap[element];
		}
	};
	renumber(state.always);
	renumber(state.always_settled);
	if (std::erase_if(state.always_watched, [&](TableBindingState::WatchedAlways& entry) {
		    if (remap[entry.element] == UINT32_MAX) {
			    return true;
		    }
		    entry.element = remap[entry.element];
		    return false;
	    }) != 0u) {
		state.watched_dirty = true;
	}
	state.watched_filter.Reset();
	for (const auto& entry: state.always_watched) {
		const auto& resolution = *state.elements[entry.element].resolution;
		state.watched_filter.Expand(resolution.range);
		state.watched_filter.Expand(resolution.metadata_range);
		for (uint8_t i = 0; i < entry.aliases.count; ++i) {
			state.watched_filter.Expand(entry.aliases.ranges[i]);
		}
	}
	renumber(state.unchecked_backing);
	renumber(prepared.table_visits);
	std::erase_if(state.spans, [&](const auto& span) { return remap[span.element] == UINT32_MAX; });
	for (auto& span: state.spans) {
		span.element = remap[span.element];
	}
	IndexTableSlots(state);
	if (state.watch.Valid()) {
		state.watch.Remap(kept);
		for (uint32_t element = 0; element < kept; element++) {
			TrackTableElement(state, element);
		}
	}
}

void RenderExecutor::FinishTableBindings(TableBindingState& state,
                                         const PreparedBindings& prepared) {
	KYTY_FRAME_STAGE(Tables);
	if (!TableResolutions::Current(state.ranges)) {
		m_table_stats.left_renewed++;
		UnpinTableBindings(state);
		return;
	}
	if (state.elements.size() != m_table_image_infos.size() ||
	    state.values.size() != prepared.table_slots.size()) {
		m_table_stats.left_size++;
		UnpinTableBindings(state);
		return;
	}
	auto& texture_cache = m_context.GetTextureCache();
	state.infos         = m_table_image_infos;
	state.slots         = prepared.table_slots;
	state.slot_infos.resize(state.slots.size());
	for (size_t slot = 0; slot < state.slots.size(); slot++) {
		state.slot_infos[slot] = state.infos[state.slots[slot]];
	}
	IndexTableSlots(state);
	state.always.clear();
	state.always_settled.clear();
	state.always_watched.clear();
	state.watched_filter.Reset();
	state.settled_dirty             = false;
	state.watched_clear_epoch       = 0;
	state.watched_backing_epoch     = 0;
	state.watched_set_epoch         = 0;
	state.watched_meta_epoch        = 0;
	state.watched_gpu_epoch         = 0;
	state.watched_hot_gen           = 0;
	state.watched_clear_watch_epoch = 0;
	state.watched_image_epoch       = 0;
	state.watched_dirty             = false;
	state.unchecked_backing.clear();
	for (uint32_t index = 0; index < state.elements.size(); index++) {
		auto&       element    = state.elements[index];
		const auto& resolution = *element.resolution;
		if (resolution.volatile_dcc || (!state.compute && DepthTableElement(texture_cache, resolution.texture))) {
			state.always.push_back(index);
		} else if (!resolution.permanent && !resolution.backing_checkable) {
			state.unchecked_backing.push_back(index);
		}
		element.pinned = resolution.texture.TableImage();
		texture_cache.PinImage(element.pinned);
	}
	RebuildTableSpans(state);
	state.marks.assign(state.elements.size(), 0);
	state.checked.assign(state.elements.size(), {});
	state.mark_stamp = 0;
	state.watch.Invalidate();
	state.valid = true;
}

uint64_t RenderExecutor::TableIdentity(const ShaderRecompiler::IR::ImageTableSnapshot& table) {
	uint64_t key = 0xcbf29ce484222325ull;
	for (const uint64_t value: {table.base, table.size, uint64_t {table.offset} | (uint64_t {table.entry_mask} << 32u),
	                            uint64_t {table.r128 ? 1u : 0u}}) {
		key = (key ^ value) * 0x100000001b3ull;
		key ^= key >> 29u;
	}
	return key;
}

uint64_t RenderExecutor::FixedTableKey(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                       const ShaderRecompiler::IR::ResourceSnapshot&   snapshot) {
	uint64_t   key = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(program.stage);
	const auto mix = [&key](uint64_t value) {
		key = (key ^ value) * 0x100000001b3ull;
		key ^= key >> 29u;
	};
	m_fixed_resolutions.clear();
	ForEachImageTable(program.info.images, [&](uint32_t root_index, BindingKind kind) {
		const auto& root = program.info.images.at(root_index);
		m_fixed_resolutions.push_back(&FindTableResolution(root));
		mix(reinterpret_cast<uintptr_t>(m_fixed_resolutions.back()));
		mix(root.table_capacity);
		mix(static_cast<uint64_t>(kind));
		mix(TableIdentity(*snapshot.image_tables.at(root.table)));
	});
	return key;
}

vk::DescriptorSetLayout RenderExecutor::TableSourceLayout(std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	std::vector<uint32_t> signature;
	for (const auto& binding: bindings) {
		signature.push_back(binding.binding);
		signature.push_back(static_cast<uint32_t>(binding.descriptorType));
		signature.push_back(binding.descriptorCount);
	}
	if (const auto found = m_table_source_layouts.find(signature); found != m_table_source_layouts.end()) return found->second;
	vk::DescriptorSetLayoutCreateInfo info {};
	info.bindingCount = static_cast<uint32_t>(bindings.size());
	info.pBindings    = bindings.data();
	vk::DescriptorSetLayout layout;
	EXIT_IF(m_context.GetGraphics().device.createDescriptorSetLayout(&info, nullptr, &layout) != vk::Result::eSuccess);
	DescriptorHeap::RegisterLayout(layout, bindings);
	m_table_source_layouts.emplace(std::move(signature), layout);
	return layout;
}

namespace {

struct WatchedClearSnapshot {
	uint64_t clear       = 0;
	uint64_t backing     = 0;
	uint64_t set         = 0;
	uint64_t meta        = 0;
	uint64_t gpu         = 0;
	uint64_t hot_gen     = 0;
	uint64_t clear_watch = 0;
	uint64_t image       = 0;
	bool     has_hot     = false;

	static WatchedClearSnapshot Read(const TextureCache& texture_cache, const BufferCache& buffer_cache) {
		return {
		    .clear       = texture_cache.ColorClearEpoch(),
		    .backing     = Libs::LibKernel::Memory::BackingEpoch(),
		    .set         = texture_cache.ImageSetEpoch(),
		    .meta        = texture_cache.SurfaceMetaInsertEpoch(),
		    .gpu         = buffer_cache.GpuWriteGeneration(),
		    .hot_gen     = texture_cache.HotPromotionCount(),
		    .clear_watch = texture_cache.DccWatchClearEpoch(),
		    .image       = Image::DccWatchedChangeEpoch(),
		    .has_hot     = texture_cache.HasHotPages(),
		};
	}

	bool operator==(const WatchedClearSnapshot&) const = default;
};

static void ExpandTableWatchedFilter(GuestPageFilter& filter, const GuestRange& range,
                                     const GuestRange&                           metadata_range,
                                     const TextureCache::ColorClearWatchAliases& aliases) noexcept {
	filter.Expand(range);
	filter.Expand(metadata_range);
	for (uint8_t i = 0; i < aliases.count; ++i) {
		filter.Expand(aliases.ranges[i]);
	}
}

template <typename State>
static bool WatchedEpochsMatch(const State& state, const WatchedClearSnapshot& snap) noexcept {
	return snap.clear == state.watched_clear_epoch && snap.backing == state.watched_backing_epoch &&
	       snap.set == state.watched_set_epoch && snap.meta == state.watched_meta_epoch &&
	       snap.gpu == state.watched_gpu_epoch && snap.hot_gen == state.watched_hot_gen &&
	       snap.clear_watch == state.watched_clear_watch_epoch && snap.image == state.watched_image_epoch;
}

template <typename State>
static void StoreWatchedEpochs(State& state, const WatchedClearSnapshot& snap) noexcept {
	state.watched_clear_epoch       = snap.clear;
	state.watched_backing_epoch     = snap.backing;
	state.watched_set_epoch         = snap.set;
	state.watched_meta_epoch        = snap.meta;
	state.watched_gpu_epoch         = snap.gpu;
	state.watched_hot_gen           = snap.hot_gen;
	state.watched_clear_watch_epoch = snap.clear_watch;
	state.watched_image_epoch       = snap.image;
	state.watched_dirty             = false;
}

template <typename State>
static void AdvanceTableWatchedEpochs(State& state, TextureCache& texture_cache, const BufferCache& buffer_cache,
                                      const WatchedClearSnapshot& snap) {
	if (state.watched_dirty || snap.has_hot || state.watched_filter.Empty() ||
	    snap.backing != state.watched_backing_epoch || snap.hot_gen != state.watched_hot_gen ||
	    snap.clear_watch != state.watched_clear_watch_epoch || snap.image != state.watched_image_epoch) {
		return;
	}
	const auto& filter = state.watched_filter;
	if (snap.clear != state.watched_clear_epoch) {
		bool       overlaps = false;
		const bool known    = texture_cache.ForEachColorClearChangeSince(
		    state.watched_clear_epoch,
		    [&](uint64_t start, uint64_t size) { overlaps |= filter.Overlaps({start, size}); });
		if (known && !overlaps) state.watched_clear_epoch = snap.clear;
	}
	if (snap.set != state.watched_set_epoch) {
		bool       overlaps = false;
		const bool known    = texture_cache.ForEachImageSetChangeSince(
		    state.watched_set_epoch,
		    [&](uint64_t start, uint64_t size) { overlaps |= filter.Overlaps({start, size}); });
		if (known && !overlaps) state.watched_set_epoch = snap.set;
	}
	if (snap.meta != state.watched_meta_epoch) {
		bool       overlaps = false;
		const bool known    = texture_cache.ForEachSurfaceMetaInsertSince(
		    state.watched_meta_epoch,
		    [&](uint64_t start, uint64_t size) { overlaps |= filter.Overlaps({start, size}); });
		if (known && !overlaps) state.watched_meta_epoch = snap.meta;
	}
	if (snap.gpu != state.watched_gpu_epoch) {
		bool       overlaps = false;
		const bool known    = buffer_cache.ForEachGpuWriteSince(
		    state.watched_gpu_epoch,
		    [&](uint64_t start, uint64_t size) { overlaps |= filter.Overlaps({start, size}); });
		if (known && !overlaps) state.watched_gpu_epoch = snap.gpu;
	}
}

}

bool RenderExecutor::ReuseTableBindings(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                        const ShaderRecompiler::IR::ResourceSnapshot&   snapshot,
                                        TableBindingState& state, uint64_t stamp,
                                        PreparedBindings& prepared) {
	if (!state.valid) {
		m_table_stats.unfinished++;
		return false;
	}
	const ShaderRecompiler::IR::DescriptorValue null_value {.dword_count = 8u};
	size_t                                      range_index = 0;
	size_t                                      slot_index  = 0;
	bool                                        same        = true;
	bool                                        renewed     = false;
	m_table_changed_slots.clear();
	ForEachImageTable(program.info.images, [&](uint32_t root_index, auto ) {
		if (!same) {
			return;
		}
		const auto& root = program.info.images.at(root_index);
		if (range_index == state.ranges.size()) {
			same = false;
			return;
		}
		auto& cached = state.ranges[range_index++];
		if (range_index > m_fixed_resolutions.size() || cached.capacity != root.table_capacity ||
		    cached.identity != TableIdentity(*snapshot.image_tables.at(root.table)) ||
		    cached.resolution != m_fixed_resolutions[range_index - 1]) {
			same = false;
			return;
		}
		if (!m_table_resolutions.Touch(*cached.resolution, cached.generation, TableOversized)) {
			renewed = true;
			same    = false;
			return;
		}
		const auto& table = *snapshot.image_tables.at(root.table);
		static_assert(sizeof(ShaderRecompiler::IR::DescriptorValue) == 9 * sizeof(uint32_t) &&
		              std::has_unique_object_representations_v<ShaderRecompiler::IR::DescriptorValue>);
		if (table.slots_id != 0 &&
		    (table.slots_id == cached.slots_id || std::ranges::find(cached.known_ids, table.slots_id) != cached.known_ids.end())) {
			slot_index += root.table_capacity;
			return;
		}
		cached.slots_id     = table.slots_id;
		const uint32_t new_active =
		    std::min<uint32_t>(root.table_capacity, static_cast<uint32_t>(table.slots.size()));
		if (cached.active_slots == new_active &&
		    (new_active <= 1u ||
		     std::memcmp(state.values.data() + slot_index + 1, table.slots.data() + 1,
		                 size_t {new_active - 1u} * sizeof(ShaderRecompiler::IR::DescriptorValue)) == 0)) {
			if (table.slots_id != 0) cached.known_ids[cached.known_next++ % cached.known_ids.size()] = table.slots_id;
			slot_index += root.table_capacity;
			return;
		}
		const auto     changed   = m_table_changed_slots.size();
		const uint32_t check_end = std::max(cached.active_slots, new_active);
		for (uint32_t slot = 1; slot < check_end; slot++) {
			const auto& value = slot < table.slots.size() ? table.slots[slot] : null_value;
			if (!(state.values[slot_index + slot] == value)) {
				m_table_changed_slots.push_back(
				    {static_cast<uint32_t>(slot_index + slot), static_cast<uint32_t>(range_index - 1), slot});
			}
		}
		cached.active_slots = new_active;
		slot_index += root.table_capacity;
		if (m_table_changed_slots.size() != changed) {
			cached.known_ids.fill(0);
			cached.known_next = 0;
		}
		if (table.slots_id != 0) cached.known_ids[cached.known_next++ % cached.known_ids.size()] = table.slots_id;
	});
	if (!same) {
		(renewed ? m_table_stats.renewed : m_table_stats.layout)++;
		return false;
	}
	if (range_index != state.ranges.size()) {
		m_table_stats.layout++;
		return false;
	}
	state.mark_stamp++;
	prepared.table_visits.clear();
	m_table_moved_slots.clear();
	if (!m_table_changed_slots.empty()) {
		PatchTableSlots(program, snapshot, state, prepared, stamp);
	}
	auto&      texture_cache = m_context.GetTextureCache();
	auto&      buffer_cache  = m_context.GetBufferCache();
	const auto can_reuse_clear = [&](const TableElementResolution& resolution) {
		return resolution.volatile_dcc && (state.compute || !DepthTableElement(texture_cache, resolution.texture));
	};
	const auto is_settleable = [&](uint32_t element) {
		auto& resolution = *state.elements[element].resolution;
		return can_reuse_clear(resolution) &&
		       texture_cache.ColorClearSettled(resolution.texture.desc, resolution.clear_memo);
	};
	const auto clear_epoch   = texture_cache.ColorClearEpoch();
	const auto backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	if (!state.always_settled.empty() &&
	    (state.settled_dirty || clear_epoch != state.settled_clear_epoch ||
	     backing_epoch != state.settled_backing_epoch || set_epoch != state.settled_set_epoch)) {
		std::erase_if(state.always_settled, [&](uint32_t element) {
			if (is_settleable(element)) {
				return false;
			}
			state.always.push_back(element);
			prepared.MarkTableElement(state.marks, state.mark_stamp, element);
			return true;
		});
		const auto post_clear   = texture_cache.ColorClearEpoch();
		const auto post_backing = Libs::LibKernel::Memory::BackingEpoch();
		const auto post_set     = texture_cache.ImageSetEpoch();
		if (post_clear == clear_epoch && post_backing == backing_epoch && post_set == set_epoch) {
			state.settled_clear_epoch   = post_clear;
			state.settled_backing_epoch = post_backing;
			state.settled_set_epoch     = post_set;
			state.settled_dirty         = false;
		} else {
			state.settled_dirty = true;
		}
	}
	if (!state.always_watched.empty()) {
		const auto pre_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
		AdvanceTableWatchedEpochs(state, texture_cache, buffer_cache, pre_snap);
		if (state.watched_dirty || pre_snap.has_hot || !WatchedEpochsMatch(state, pre_snap)) {
			std::erase_if(state.always_watched, [&](TableBindingState::WatchedAlways& entry) {
				auto& resolution = *state.elements[entry.element].resolution;
				bool  watched_fast = false;
				if (!is_settleable(entry.element) && can_reuse_clear(resolution) &&
				    texture_cache.ColorClearApplied(resolution.texture.image_id, resolution.texture.desc, nullptr,
				                                    nullptr, nullptr, nullptr, &watched_fast, nullptr,
				                                    &entry.aliases) &&
				    watched_fast) {
					return false;
				}
				state.elements[entry.element].always_watched = false;
				state.always.push_back(entry.element);
				if (!is_settleable(entry.element)) {
					prepared.MarkTableElement(state.marks, state.mark_stamp, entry.element);
				}
				return true;
			});
			state.watched_filter.Reset();
			for (const auto& entry: state.always_watched) {
				const auto& resolution = *state.elements[entry.element].resolution;
				ExpandTableWatchedFilter(state.watched_filter, resolution.range, resolution.metadata_range,
				                         entry.aliases);
			}
			const auto post_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
			if (!post_snap.has_hot && post_snap == pre_snap) {
				StoreWatchedEpochs(state, post_snap);
			} else {
				state.watched_dirty = true;
			}
		}
	}
	std::erase_if(state.always, [&](uint32_t element) {
		if (is_settleable(element)) {
			const auto cur_clear   = texture_cache.ColorClearEpoch();
			const auto cur_backing = Libs::LibKernel::Memory::BackingEpoch();
			const auto cur_set     = texture_cache.ImageSetEpoch();
			if (state.always_settled.empty()) {
				state.settled_clear_epoch   = cur_clear;
				state.settled_backing_epoch = cur_backing;
				state.settled_set_epoch     = cur_set;
				state.settled_dirty         = false;
			} else if (cur_clear != state.settled_clear_epoch || cur_backing != state.settled_backing_epoch ||
			           cur_set != state.settled_set_epoch) {
				state.settled_dirty = true;
			}
			state.always_settled.push_back(element);
			return true;
		}
		const auto& resolution = *state.elements[element].resolution;
		if (can_reuse_clear(resolution)) {
			const auto                             pre_snap     = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
			bool                                   watched_fast = false;
			TextureCache::ColorClearWatchAliases aliases {};
			if (texture_cache.ColorClearApplied(resolution.texture.image_id, resolution.texture.desc, nullptr, nullptr,
			                                    nullptr, nullptr, &watched_fast, nullptr, &aliases)) {
				if (watched_fast && !pre_snap.has_hot) {
					const auto post_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
					if (!post_snap.has_hot && post_snap == pre_snap) {
						if (state.always_watched.empty()) {
							StoreWatchedEpochs(state, post_snap);
						} else if (!WatchedEpochsMatch(state, post_snap)) {
							state.watched_dirty = true;
						}
						state.elements[element].always_watched = true;
						ExpandTableWatchedFilter(state.watched_filter, resolution.range, resolution.metadata_range,
						                         aliases);
						state.always_watched.push_back({element, aliases});
						return true;
					}
				}
				return false;
			}
		}
		prepared.MarkTableElement(state.marks, state.mark_stamp, element);
		return false;
	});
	MarkTableChanges(state, prepared);
	for (const auto element: prepared.table_visits) {
		auto& entry = state.elements[element];
		if (entry.always_watched) {
			state.watched_dirty = true;
		}
		(void)ResolveTableElement(*entry.table, entry.source, stamp, entry.resolution);
	}
	prepared.table_moved_slots = m_table_moved_slots;
	return true;
}

void RenderExecutor::RebindReusedTables(PreparedBindings& prepared) {
	auto&       state         = *static_cast<TableBindingState*>(prepared.table_state);
	const auto& program       = prepared.runtime->module->info;
	auto&       texture_cache = m_context.GetTextureCache();
	const auto  tick          = texture_cache.m_gc_tick;
	const auto stale = [&](const TextureBinding& binding) {
		return TableTextureStale(binding, binding.TableImage().Get(texture_cache.m_slot_images));
	};
	const auto unchanged = [&](uint32_t index) {
		const auto& element = state.elements[index];
		const auto& texture = element.resolution->texture;
		const auto& view    = element.resolution->view;
		if (!texture.image_id) {
			return element.pinned == texture.TableImage() && texture.image_view == nullptr &&
			       state.infos[index].imageView == nullptr &&
			       texture.layout == state.infos[index].imageLayout;
		}
		const auto* image = texture.TableImage().Get(texture_cache.m_slot_images);
		return image != nullptr && !image->binding.needs_rebind &&
		       texture.TableImage() == element.pinned && texture.image_view != nullptr &&
		       texture.image_view == state.infos[index].imageView &&
		       texture.layout == state.infos[index].imageLayout &&
		       (image->info.data.Empty() ||
		        (image->registered && view.valid &&
		         ImageLookupState::Of(texture.image_id, *image) == view.state)) &&
		       !image->HasPendingHtileClear() &&
		       (!image->is_depth_copy || texture_cache.DepthCopyCurrent(*image)) && TableImageReady(*image, texture);
	};
	const auto bound_stamp = ++m_bound_image_stamp;
	m_bound_image_indices.clear();
	for (const auto ref: m_bound_images) {
		const auto id = ref.id;
		if (!id) {
			continue;
		}
		const auto* image = ref.Get(texture_cache.m_slot_images);
		if (image != nullptr && !image->binding.is_target && !image->binding.shader_write &&
		    !image->binding.force_general && !image->binding.needs_rebind) {
			continue;
		}
		if (id.index >= m_bound_image_marks.size()) {
			m_bound_image_marks.resize(size_t {id.index} + 1, 0);
		}
		m_bound_image_marks[id.index] = bound_stamp;
		m_bound_image_indices.push_back(id.index);
	}
	using Checked              = TableBindingState::Checked;
	const auto still_unchanged = [&](const Checked& checked) {
		if (checked.image == Checked::None ||
		    m_table_element_versions[checked.element] != checked.element_version) {
			return false;
		}
		return checked.image == Checked::NullImage ||
		       ((checked.image >= m_bound_image_marks.size() ||
		         m_bound_image_marks[checked.image] != bound_stamp) &&
		        texture_cache.ImageVersion(ImageId {checked.image}) == checked.image_version);
	};
	const auto element_count = static_cast<uint32_t>(state.elements.size());
	EXIT_IF(state.checked.size() != element_count);
	m_table_checks.clear();
	auto& watch = state.watch;
	watch.Begin(element_count);
	const auto image_seq   = Image::change_journal.Head();
	const auto element_seq = m_table_element_journal->Head();
	uint64_t                 considered = 0;
	TableWatch::CollectStats watch_stats;
	const bool full = !watch.Collect(Image::change_journal, image_seq, *m_table_element_journal, element_seq,
	                                 m_bound_image_indices,
	                                 [&](uint32_t index) {
		                                 if (!watch.Consider(index)) {
			                                 return;
		                                 }
		                                 considered++;
		                                 if (state.marks[index] != state.mark_stamp &&
		                                     !still_unchanged(state.checked[index])) {
			                                 m_table_checks.push_back(index);
		                                 }
	                                 },
	                                 &watch_stats, &m_table_watch_scratch);
	m_table_stats.cand_pending += watch_stats.pending;
	m_table_stats.cand_untracked += watch_stats.untracked;
	m_table_stats.cand_img_journal += watch_stats.image_journal;
	m_table_stats.cand_elem_journal += watch_stats.element_journal;
	m_table_stats.cand_bound += watch_stats.bound;
	if (!full) {
		std::ranges::sort(m_table_checks);
	} else {
		m_table_checks.clear();
		considered = element_count;
		m_table_element_flags.assign((size_t {element_count} + 7) & ~size_t {7}, 0);
		GetExecHelpers().ParallelFor(element_count, 2048, [&](uint32_t begin, uint32_t end) {
			for (uint32_t index = begin; index < end; index++) {
				m_table_element_flags[index] =
				    state.marks[index] != state.mark_stamp && !still_unchanged(state.checked[index]) ? 1 : 0;
			}
		});
		for (uint32_t first = 0; first < element_count; first += 8) {
			uint64_t word = 0;
			std::memcpy(&word, m_table_element_flags.data() + first, sizeof(word));
			for (; word != 0; word &= word - 1) {
				m_table_checks.push_back(first + static_cast<uint32_t>(std::countr_zero(word)) / 8u);
			}
		}
	}
	m_table_stats.rebinds++;
	m_table_stats.elements += element_count;
	m_table_stats.candidates += considered;
	m_table_stats.full_scans += full ? 1 : 0;
	const auto check_count = static_cast<uint32_t>(m_table_checks.size());
	m_table_flags.assign(check_count, 0);
	GetExecHelpers().ParallelFor(check_count, 1024, [&](uint32_t begin, uint32_t end) {
		for (uint32_t check = begin; check < end; check++) {
			const auto index   = m_table_checks[check];
			auto&      checked = state.checked[index];
			const auto& resolution = *state.elements[index].resolution;
			const auto  image_id   = resolution.texture.image_id;
			const auto  slot       = resolution.version_slot;
			const Checked seen {
			    .image           = image_id ? image_id.index : Checked::NullImage,
			    .image_version   = image_id ? texture_cache.ImageVersion(image_id) : 0u,
			    .element         = slot,
			    .element_version = slot < m_table_element_versions.size()
			                           ? m_table_element_versions[slot]
			                           : 0u};
			if (!unchanged(index)) {
				m_table_flags[check] = 1;
				checked              = {};
				continue;
			}
			const auto* image = image_id ? texture_cache.m_slot_images.try_get(image_id) : nullptr;
			if (slot >= m_table_element_versions.size() ||
			    (image != nullptr && TableWatchDepthUnsafe(*image, resolution.texture))) {
				checked = {};
				continue;
			}
			checked = seen;
		}
	});
	for (uint32_t check = 0; check < check_count; check++) {
		if (m_table_flags[check] != 0) {
			prepared.MarkTableElement(state.marks, state.mark_stamp, m_table_checks[check]);
		}
	}
	size_t visited = 0;
	for (;;) {
		for (; visited < prepared.table_visits.size(); visited++) {
			auto& element            = state.elements[prepared.table_visits[visited]];
			auto& texture            = element.resolution->texture;
			auto& view               = element.resolution->view;
			bool  resolution_changed = false;
			if (stale(texture)) {
				if (auto* old_image = texture.TableImage().Get(texture_cache.m_slot_images)) {
					old_image->binding = {};
				}
				texture            = ResolveTableTexture(element.table->root, element.source);
				view.valid         = false;
				resolution_changed = true;
			}
			BindImage(texture.image_id, false);
			if (!texture.image_id) {
				if (texture.image_view != nullptr || view.valid) {
					resolution_changed = true;
				}
				view.valid = false;
			} else if (auto* image = texture.TableImage().Get(texture_cache.m_slot_images);
			    image != nullptr && TableViewCurrent(texture_cache, *image, texture, view)) {
				image->tick_accessed_last = tick;
				texture_cache.TouchImage(*image);
			} else {
				const auto old_view_h = texture.image_view;
				const auto old_state  = view.state;
				const bool old_valid  = view.valid;
				texture.image_view    = texture_cache.FindTexture(texture.image_id, texture.desc);
				auto& acquired        = texture_cache.GetImage(texture.image_id);
				view.state            = ImageLookupState::Of(texture.image_id, acquired);
				view.valid            = TableViewKeepable(view.state, acquired);
				if (texture.image_view != old_view_h || view.state != old_state || view.valid != old_valid) {
					resolution_changed = true;
				}
			}
			if (texture.TableImage() != element.pinned) {
				texture_cache.UnpinImage(element.pinned);
				element.pinned = texture.TableImage();
				texture_cache.PinImage(element.pinned);
			}
			if (resolution_changed) {
				TableElementChanged(*element.resolution);
			}
			state.checked[prepared.table_visits[visited]] = {};
		}
		MarkTableChanges(state, prepared);
		if (visited == prepared.table_visits.size()) {
			break;
		}
		for (auto index = visited; index < prepared.table_visits.size(); index++) {
			auto& element = state.elements[prepared.table_visits[index]];
			(void)ResolveTableElement(*element.table, element.source, m_table_prepare_stamp,
			                          element.resolution);
		}
	}
	for (const auto index: prepared.table_visits) {
		const auto& element    = state.elements[index];
		const auto& resolution = *element.resolution;
		if (resolution.range.address != element.span_range.address ||
		    resolution.range.size != element.span_range.size ||
		    resolution.metadata_range.address != element.span_metadata.address ||
		    resolution.metadata_range.size != element.span_metadata.size) {
			RebuildTableSpans(state);
			break;
		}
	}
	EXIT_IF(state.elements.size() != element_count);
	watch.BeginTracking(full);
	if (full) {
		for (uint32_t index = 0; index < element_count; index++) {
			TrackTableElement(state, index);
		}
	} else {
		for (uint32_t check = 0; check < check_count; check++) {
			const auto index = m_table_checks[check];
			if (state.checked[index].image == TableBindingState::Checked::None) {
				const auto& resolution = *state.elements[index].resolution;
				if (const auto* image = resolution.texture.TableImage().Get(texture_cache.m_slot_images);
				    image != nullptr) {
					if (image->is_depth_copy) ++m_table_stats.pending_rebind_dc;
					if (image->is_stencil_copy) ++m_table_stats.pending_rebind_sc;
					if (image->depth_id) ++m_table_stats.pending_rebind_di;
					if (image->info.IsDepth() && ReadsStencilPlane(*image, resolution.texture.desc)) {
						++m_table_stats.pending_rebind_sp;
					}
				}
			}
			if (m_table_flags[check] == 0) {
				TrackTableElement(state, index);
			}
		}
		for (const auto index: prepared.table_visits) {
			TrackTableElement(state, index);
		}
	}
	watch.Finish(image_seq, element_seq);
}

void RenderExecutor::FlushDeferredDispatchBarrier() {
	m_dispatch_chained = false;
	if (!m_deferred_barrier) {
		return;
	}
	m_deferred_barrier = false;
	ShaderAccessBarrier(m_context.GetCommandScheduler().Current().Handle(),
	                    vk::PipelineStageFlagBits::eComputeShader);
}

void RenderExecutor::BeginGuestOperation(uint32_t queue, bool dispatch, bool draw,
                                         bool guest_sync) {
	auto& descriptors = m_context.GetDescriptorHeap();
	auto& scheduler   = m_context.GetCommandScheduler();
	const auto pending = descriptors.PendingOneShotSampledImagesUnderPressure();
	const auto retired = draw || dispatch ? m_context.GetTextureCache().RetireColdTexturesUnderPressure() : 0;
	if (pending != 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-descriptors] retiring one-shot pools at GPU operation boundary, {} sampled images outstanding at tick {}\n",
		    pending, scheduler.CurrentTick()));
	}
	if (pending != 0 || retired != 0) {
		FlushDeferredDispatchBarrier();
		scheduler.Finish();
		descriptors.TrimCompletedPools();
		if (retired != 0) {
			m_context.GetGraphics().TrimRecycledImages();
			Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-image-alloc] retired {} bytes of cold textures at GPU operation boundary\n", retired));
		}
		m_shader_write_deferred = false;
		InvalidateRenderTargetMemo();
	}
	if (!draw || guest_sync || queue != m_guest_queue) {
		if (auto* native_rt = m_context.GetRayTracing(); native_rt != nullptr) {
			native_rt->NoteGuestOperation();
		}
	}
	m_guest_queue = queue;
	m_context.GetOcclusionQueries().DropReadTargets();
	if (m_shader_write_deferred && (!draw || guest_sync || queue != m_shader_write_queue)) {
		m_shader_write_deferred = false;
		m_context.GetCommandScheduler().EndRendering();
	}
	if (m_deferred_barrier && dispatch && !guest_sync && queue == m_deferred_barrier_queue) {
		m_dispatch_chained = true;
		return;
	}
	FlushDeferredDispatchBarrier();
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back({id, image.serial});
}

TableImageRef RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
#if defined(ANYPS5_KYTY)
	const auto frame                 = m_context.FlipNumber();
	image.target_frames[frame & 3u] = frame + 1u;
#endif
	m_bound_images.push_back({id, image.serial});
	return {id, image.serial};
}

void RenderExecutor::ResetBindings() {
	KYTY_FRAME_STAGE(ResetBindings);
	m_table_reset_stamp = m_table_prepare_stamp;
	for (auto& elements: m_retired_table_elements) {
		for (auto& [dwords, element]: elements) {
			if (element.version_slot < m_table_element_versions.size()) {
				BumpTableElementVersion(element.version_slot);
				m_free_table_element_versions.push_back(element.version_slot);
			}
		}
	}
	m_retired_table_elements.clear();
	if (m_table_element_count > TableElementBudget) {
		TrimTableResolutions();
	}
	if ((++m_table_stats.resets & 63u) == 0) {
		m_context.GetDescriptorHeap().TrimCompletedPools();
		LogTableSummary(TrimTableBindings());
	}
	if ((++m_runtime_stats.resets & 63u) == 0) {
		TrimRuntimeTableStates();
		RetireIdleTableStates();
		LogRuntimeTableSummary();
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto ref: m_bound_images) {
		auto* image = ref.Get(texture_cache.m_slot_images);
		if (image == nullptr) continue;
		if (image->is_stencil_copy && image->binding.shader_write) {
			texture_cache.FinishStencilStorageWrite(ref.id);
		}
		image->binding = {};
	}
	m_bound_images.clear();
	if (m_clear_texture_descs) {
		m_clear_texture_descs = false;
		m_texture_descs.clear();
		m_texture_descs_generation++;
	}
}

PreparedBindings& RenderExecutor::ComputeBindings(const ShaderStageRuntime& runtime) {
	return PooledBindings(m_compute_binding_sets, runtime);
}

PreparedBindings& RenderExecutor::GraphicsStageBindings(const ShaderStageRuntime& runtime) {
	return PooledBindings(m_graphics_binding_sets, runtime);
}

PreparedBindings& RenderExecutor::PooledBindings(std::span<BindingSet> sets, const ShaderStageRuntime& runtime) {
	const auto& images = runtime.resources->images;
	uint64_t    key    = 0xcbf29ce484222325ull ^ images.size();
	const auto  mix    = [&](const ShaderRecompiler::IR::DescriptorValue& value) {
		for (const auto word: value.dwords) {
			key = (key ^ word) * 0x100000001b3ull;
		}
	};
	const size_t step = std::max<size_t>(images.size() / 8u, 1u);
	for (size_t i = 0; i < images.size(); i += step) {
		mix(images[i]);
	}
	if (!images.empty()) {
		mix(images.back());
	}
	const void*        program    = &runtime.module->info;
	BindingSet* oldest     = nullptr;
	BindingSet* own_oldest = nullptr;
	uint32_t    own        = 0;
	for (auto& set: sets) {
		if (set.program == program) {
			if (set.key == key) {
				set.used = ++m_binding_set_clock;
				return set.bindings;
			}
			++own;
			if (own_oldest == nullptr || set.used < own_oldest->used) {
				own_oldest = &set;
			}
		}
		if (oldest == nullptr || set.used < oldest->used) {
			oldest = &set;
		}
	}
	auto& chosen = oldest->used != 0u && own >= 2u ? *own_oldest : *oldest;
	if (chosen.program != program && chosen.bindings.images.capacity() > BindingSetKeptImages) {
		chosen.bindings = {};
	}
	chosen.program = program;
	chosen.key     = key;
	chosen.used    = ++m_binding_set_clock;
	return chosen.bindings;
}

bool RenderExecutor::RuntimeTablesFit(const ShaderStageRuntime& stage) {
	const auto& program = stage.module->info;
	if (!program.bindings.UsesRuntimeTables()) return true;
	const auto live = ShaderRecompiler::IR::RuntimeTableRanges(program.info.images, *stage.resources, m_runtime_table_ranges);
	const auto limit = m_context.GetGraphics().runtime_table_limit;
	m_runtime_table_ranges.clear();
	if (live <= limit) return true;
	Common::SkipLog::Fail(Common::SkipLog::Cause::RuntimeTableLimit, program.shader_hash);
	return false;
}

uint32_t RenderExecutor::LayoutRuntimeTableRanges(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                                  const ShaderRecompiler::IR::ResourceSnapshot&     snapshot) {
	const uint32_t tight_total =
	    ShaderRecompiler::IR::RuntimeTableRanges(program.info.images, snapshot, m_runtime_table_ranges);
	const uint32_t limit = m_context.GetGraphics().runtime_table_limit;
	if (tight_total == 0u || tight_total > limit) return tight_total;
	size_t primary_count = 0;
	for (const auto& range: m_runtime_table_ranges) {
		if (range.first) ++primary_count;
	}
	if (primary_count <= 1u) return tight_total;
	std::vector<std::pair<uint32_t, uint32_t>> remapped;
	remapped.reserve(primary_count);
	uint64_t cursor = 0;
	size_t   seen   = 0;
	for (const auto& range: m_runtime_table_ranges) {
		if (!range.first) continue;
		++seen;
		remapped.emplace_back(range.base, static_cast<uint32_t>(cursor));
		cursor += seen == primary_count ? uint64_t {range.count} : uint64_t {PaddedRuntimeTableStride(range.count)};
		if (cursor > limit) return tight_total;
	}
	for (auto& range: m_runtime_table_ranges) {
		const auto found = std::ranges::find_if(remapped, [&](const auto& pair) { return pair.first == range.base; });
		if (found != remapped.end()) range.base = found->second;
	}
	return static_cast<uint32_t>(cursor);
}

const ShaderRecompiler::IR::DescriptorValue& RenderExecutor::RuntimeTableValue(const RuntimeTableState::Range& range,
                                                                              uint32_t                        slot) {
	static constexpr ShaderRecompiler::IR::DescriptorValue null_value {.dword_count = 8u};
	return slot != 0u && range.table && slot < range.table->slots.size() ? range.table->slots[slot] : null_value;
}

void RenderExecutor::MarkRuntimeSlot(RuntimeTableState& state, PreparedBindings& prepared, uint32_t slot) {
	if (slot < state.elements.size() && state.elements[slot] != nullptr && state.marks[slot] != state.mark_stamp) {
		state.marks[slot] = state.mark_stamp;
		prepared.runtime_table_slots.push_back(slot);
	}
}

void RenderExecutor::AddRuntimeSpans(RuntimeTableState& state, uint32_t slot) {
	constexpr uint32_t PageBits = TextureCache::ImagePageBits;
	const auto&        element  = *state.elements[slot];
	state.span_ranges[slot]     = {element.range, element.metadata_range};
	for (const auto& range: {element.range, element.metadata_range}) {
		if (range.size == 0) continue;
		const uint64_t first = range.address >> PageBits;
		const uint64_t last =
		    (range.size > UINT64_MAX - range.address ? UINT64_MAX : range.address + range.size - 1) >> PageBits;
		state.spans.push_back({first, last, slot});
		state.max_span = std::max(state.max_span, last - first);
	}
}

void RenderExecutor::MarkRuntimePages(RuntimeTableState& state, PreparedBindings& prepared, uint64_t address,
                                      uint64_t size) {
	if (size == 0) return;
	if (state.sorted_spans != state.spans.size()) {
		std::ranges::sort(state.spans, {}, &TableBindingState::PageSpan::first);
		state.sorted_spans = state.spans.size();
	}
	constexpr uint32_t PageBits = TextureCache::ImagePageBits;
	const uint64_t     first    = address >> PageBits;
	const uint64_t     last     = (size > UINT64_MAX - address ? UINT64_MAX : address + size - 1) >> PageBits;
	const uint64_t     from     = first > state.max_span ? first - state.max_span : 0;
	auto span = std::ranges::lower_bound(state.spans, from, {}, &TableBindingState::PageSpan::first);
	for (; span != state.spans.end() && span->first <= last; ++span) {
		if (span->last >= first) MarkRuntimeSlot(state, prepared, span->element);
	}
}

void RenderExecutor::ReleaseRuntimeTableState(RuntimeTableState& state) {
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto ref: state.pinned) {
		if (ref.id) texture_cache.UnpinImage(ref);
	}
	for (const auto& entry: state.ring) m_runtime_set_garbage.emplace_back(entry.set, entry.tick);
	m_runtime_state_descriptors -= std::min(m_runtime_state_descriptors, uint64_t {state.capacity} * state.ring.size());
	if (m_runtime_last_state == &state) m_runtime_last_state = nullptr;
	state = {};
	m_runtime_stats.retired++;
}

void RenderExecutor::BuildRuntimeTableState(RuntimeTableState& state, uint32_t total, uint64_t stamp) {
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto ref: state.pinned) {
		if (ref.id) texture_cache.UnpinImage(ref);
	}
	if (total > state.capacity) {
		for (const auto& entry: state.ring) m_runtime_set_garbage.emplace_back(entry.set, entry.tick);
		m_runtime_state_descriptors -= std::min(m_runtime_state_descriptors, uint64_t {state.capacity} * state.ring.size());
		state.ring.clear();
		state.current  = UINT32_MAX;
		const auto& graphics = m_context.GetGraphics();
		auto capacity = std::max(std::bit_ceil(total), MinRuntimeStateCapacity);
#if defined(_WIN32)
		if (total >= ShaderRecompiler::IR::MaxIndirectDescriptorProbes / 2u &&
		    ExactLargeRuntimeTableCapacity(graphics)) {
			capacity = total;
		}
#endif
		state.capacity = std::min(graphics.runtime_table_limit, capacity);
	}
	state.total = total;
	state.elements.assign(total, nullptr);
	state.infos.assign(total, vk::DescriptorImageInfo {nullptr, nullptr, vk::ImageLayout::eUndefined});
	state.pinned.assign(total, {});
	state.span_ranges.assign(total, {});
	state.flags.assign(total, 0);
	state.marks.assign(total, 0);
	state.image_slots.clear();
	state.element_slots.clear();
	state.image_links = 0;
	state.spans.clear();
	state.max_span = 0;
	state.always.clear();
	state.always_settled.clear();
	state.always_watched.clear();
	state.watched_filter.Reset();
	state.unchecked.clear();
	state.log.clear();
	state.settled_clear_epoch       = 0;
	state.settled_backing_epoch     = 0;
	state.settled_set_epoch         = 0;
	state.settled_dirty             = false;
	state.watched_clear_epoch       = 0;
	state.watched_backing_epoch     = 0;
	state.watched_set_epoch         = 0;
	state.watched_meta_epoch        = 0;
	state.watched_gpu_epoch         = 0;
	state.watched_hot_gen           = 0;
	state.watched_clear_watch_epoch = 0;
	state.watched_image_epoch       = 0;
	state.watched_dirty             = false;
	state.version++;
	state.log_floor    = state.version;
	state.grow_version = state.version;
	for (const auto& range: state.ranges) {
		for (uint32_t index = 0; index < range.count; ++index) {
			const auto slot    = range.first + index;
			auto&      element = ResolveTableElement(*range.resolution, RuntimeTableValue(range, index), stamp);
			state.elements[slot] = &element;
			state.element_slots[element.version_slot].push_back(slot);
			AddRuntimeSpans(state, slot);
		}
	}
	std::ranges::sort(state.spans, {}, &TableBindingState::PageSpan::first);
	state.sorted_spans = state.spans.size();
	state.built        = true;
	m_runtime_stats.built++;
}

void RenderExecutor::DiffRuntimeTable(RuntimeTableState& state, size_t range_index,
                                      const ShaderRecompiler::IR::ImageTableSnapshotPtr& table, uint32_t count,
                                      uint64_t stamp, PreparedBindings& prepared) {
	auto& range  = state.ranges[range_index];
	auto  before = range;
	range.table  = table;
	for (uint32_t index = 0; index < count; ++index) {
		const auto& value = RuntimeTableValue(range, index);
		if (value == RuntimeTableValue(before, index)) continue;
		const auto slot    = range.first + index;
		auto&      element = ResolveTableElement(*range.resolution, value, stamp);
		if (&element != state.elements[slot]) {
			state.elements[slot] = &element;
			state.element_slots[element.version_slot].push_back(slot);
			state.image_links++;
			AddRuntimeSpans(state, slot);
		}
		MarkRuntimeSlot(state, prepared, slot);
	}
	m_runtime_stats.diffed++;
}

void RenderExecutor::PrepareRuntimeTables(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                          const ShaderRecompiler::IR::ResourceSnapshot& snapshot, uint64_t stamp,
                                          PreparedBindings& prepared) {
	KYTY_FRAME_STAGE(Tables);
	prepared.runtime_table_images.clear();
	prepared.runtime_table_sources.clear();
	prepared.runtime_table_slots.clear();
	prepared.runtime_state = nullptr;
	auto&      texture_cache = m_context.GetTextureCache();
	auto&      buffer_cache  = m_context.GetBufferCache();
	const auto image_head    = Image::change_journal.Head();
	const auto element_head  = m_table_element_journal->Head();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	const auto backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
	const auto clear_epoch   = texture_cache.ColorClearEpoch();
	auto&      ranges        = m_runtime_ranges;
	ranges.clear();
	uint64_t   key = 0xcbf29ce484222325ull;
	const auto mix = [&key](uint64_t value) {
		key = (key ^ value) * 0x100000001b3ull;
		key ^= key >> 29u;
	};
	uint32_t total      = 0;
	uint32_t live_slots = 0;
	for (const auto& range: m_runtime_table_ranges) {
		if (!range.first) continue;
		const auto table = range.table < snapshot.image_tables.size() ? snapshot.image_tables[range.table]
		                                                              : ShaderRecompiler::IR::ImageTableSnapshotPtr {};
		auto& resolution = FindTableResolution(program.info.images[range.root], RuntimeTableKey(table.get()));
		ranges.push_back({&resolution, resolution.generation, table, range.root, range.base, range.count});
		total = std::max(total, range.base + range.count);
		live_slots += range.count;
		mix(reinterpret_cast<uintptr_t>(&resolution));
		if (table) {
			mix(table->base);
			mix(table->size);
			mix(table->offset | (uint64_t {table->entry_mask} << 32u) | (uint64_t {table->r128 ? 1u : 0u} << 63u));
		}
	}
	if (total == 0) return;
	mix(ranges.size());
	m_runtime_stats.dispatches++;
	m_runtime_stats.slots_live += live_slots;
	auto&      state      = m_runtime_states[key];
	const auto same_table = [](const ShaderRecompiler::IR::ImageTableSnapshotPtr& a,
	                           const ShaderRecompiler::IR::ImageTableSnapshotPtr& b) {
		return a == b || (a && b && a->Matches(b->base, b->size, b->offset, b->entry_mask, b->r128));
	};
	bool same_key = state.built && state.ranges.size() == ranges.size();
	bool layout   = same_key && total <= state.capacity;
	for (size_t i = 0; same_key && i < ranges.size(); ++i) {
		const auto& kept = state.ranges[i];
		same_key = kept.resolution == ranges[i].resolution && same_table(kept.table, ranges[i].table);
		layout   = layout && same_key && kept.generation == ranges[i].generation && kept.first == ranges[i].first;
	}
	if (state.built && !same_key) ReleaseRuntimeTableState(state);
	state.last_used  = ++m_runtime_state_clock;
	state.last_frame = CurrentFrame();
	state.mark_stamp++;
	prepared.runtime_state = &state;
	m_runtime_last_state   = &state;
	const auto mark_all    = [&] {
		m_runtime_stats.full_marks++;
		for (const auto& range: state.ranges) {
			for (uint32_t index = 0; index < range.count; ++index) MarkRuntimeSlot(state, prepared, range.first + index);
		}
	};
	if (!layout) {
		state.ranges = ranges;
		BuildRuntimeTableState(state, total, stamp);
		for (const auto& range: state.ranges) {
			for (uint32_t index = 0; index < range.count; ++index) MarkRuntimeSlot(state, prepared, range.first + index);
		}
	} else {
		const uint32_t old_total    = state.total;
		const auto     resize_slots = [&](uint32_t count) {
			state.elements.resize(count, nullptr);
			state.infos.resize(count, vk::DescriptorImageInfo {nullptr, nullptr, vk::ImageLayout::eUndefined});
			state.pinned.resize(count, {});
			state.span_ranges.resize(count, {});
			state.flags.resize(count, 0);
			state.marks.resize(count, 0);
			state.total = count;
		};
		for (size_t i = 0; i < ranges.size(); ++i) {
			const uint32_t old_count = state.ranges[i].count;
			const uint32_t new_count = ranges[i].count;
			if (new_count < old_count) {
				for (uint32_t index = new_count; index < old_count; ++index) {
					const uint32_t slot = state.ranges[i].first + index;
					if (state.pinned[slot].id) texture_cache.UnpinImage(state.pinned[slot]);
					state.pinned[slot]      = {};
					state.elements[slot]    = nullptr;
					state.infos[slot]       = {nullptr, nullptr, vk::ImageLayout::eUndefined};
					state.span_ranges[slot] = {};
					state.flags[slot]       = 0;
				}
			}
		}
		if (total > old_total) resize_slots(total);
		bool resized = total != old_total;
		for (size_t i = 0; i < ranges.size(); ++i) {
			const uint32_t old_count = state.ranges[i].count;
			const uint32_t new_count = ranges[i].count;
			const uint32_t overlap   = std::min(old_count, new_count);
			if (state.ranges[i].table != ranges[i].table) {
				DiffRuntimeTable(state, i, ranges[i].table, overlap, stamp, prepared);
			}
			state.ranges[i].count = new_count;
			if (new_count > old_count) {
				resized = true;
				auto& range = state.ranges[i];
				for (uint32_t index = old_count; index < new_count; ++index) {
					const uint32_t slot    = range.first + index;
					auto&          element = ResolveTableElement(*range.resolution, RuntimeTableValue(range, index), stamp);
					state.elements[slot] = &element;
					state.element_slots[element.version_slot].push_back(slot);
					state.image_links++;
					AddRuntimeSpans(state, slot);
					MarkRuntimeSlot(state, prepared, slot);
				}
			}
			if (new_count < old_count) resized = true;
		}
		if (total < state.total) resize_slots(total);
		if (resized) state.grow_version = state.version + 1u;
		const uint32_t seen_stamp = m_table_watch_scratch.NextStamp();
		const auto     mark_image = [&](uint32_t image) {
			if (state.image_slots.empty() || !m_table_watch_scratch.MarkImage(image, seen_stamp)) {
				return;
			}
			if (const auto found = state.image_slots.find(image); found != state.image_slots.end()) {
				for (const auto slot: found->second) MarkRuntimeSlot(state, prepared, slot);
			}
		};
		if (image_head != state.image_seq && !Image::change_journal.ForEach(state.image_seq, image_head, mark_image)) {
			mark_all();
		}
		if (element_head != state.element_seq &&
		    !m_table_element_journal->ForEach(state.element_seq, element_head, [&](uint32_t version) {
			    if (state.element_slots.empty() || !m_table_watch_scratch.MarkSlot(version, seen_stamp)) {
				    return;
			    }
			    if (const auto found = state.element_slots.find(version); found != state.element_slots.end()) {
				    for (const auto slot: found->second) MarkRuntimeSlot(state, prepared, slot);
			    }
		    })) {
			mark_all();
		}
		if (set_epoch != state.set_epoch) {
			m_table_changes.clear();
			if (texture_cache.ForEachImageSetChangeSince(state.set_epoch, [&](uint64_t address, uint64_t size) {
				    m_table_changes.emplace_back(address, size);
			    })) {
				for (const auto& [address, size]: m_table_changes) MarkRuntimePages(state, prepared, address, size);
			} else {
				mark_all();
			}
		}
		if (backing_epoch != state.backing_epoch) {
			std::erase_if(state.unchecked, [&](uint32_t slot) {
				if (slot >= state.flags.size() || state.elements[slot] == nullptr ||
				    (state.flags[slot] & RuntimeTableState::Unchecked) == 0) {
					if (slot < state.flags.size()) state.flags[slot] &= ~RuntimeTableState::UncheckedListed;
					return true;
				}
				MarkRuntimeSlot(state, prepared, slot);
				return false;
			});
			m_table_changes.clear();
			if (Libs::LibKernel::Memory::BackingChangesSince(state.backing_epoch, m_table_changes)) {
				for (const auto& [address, size]: m_table_changes) MarkRuntimePages(state, prepared, address, size);
			} else {
				mark_all();
			}
		}
		const auto is_settleable = [&](uint32_t slot) {
			if ((state.flags[slot] & RuntimeTableState::Always) == 0) return false;
			auto& element = *state.elements[slot];
			if (!element.volatile_dcc || !element.view.valid) return false;
			const auto& ref   = state.pinned[slot];
			const auto* image = ref.id ? ref.Get(texture_cache.m_slot_images) : nullptr;
			if (image != nullptr && image->is_depth_copy && !texture_cache.DepthCopyCurrent(*image)) return false;
			return texture_cache.ColorClearSettled(element.texture.desc, element.clear_memo);
		};
		if (!state.always_settled.empty() &&
		    (state.settled_dirty || clear_epoch != state.settled_clear_epoch ||
		     backing_epoch != state.settled_backing_epoch || set_epoch != state.settled_set_epoch)) {
			std::erase_if(state.always_settled, [&](uint32_t slot) {
				if (slot >= state.flags.size() || state.elements[slot] == nullptr) return true;
				auto& flags = state.flags[slot];
				if ((flags & RuntimeTableState::AlwaysSettled) == 0) {
					flags &= ~RuntimeTableState::AlwaysSettledListed;
					return true;
				}
				if (is_settleable(slot)) return false;
				flags &= ~(RuntimeTableState::AlwaysSettled | RuntimeTableState::AlwaysSettledListed);
				if ((flags & RuntimeTableState::Always) != 0) {
					m_runtime_stats.always++;
					MarkRuntimeSlot(state, prepared, slot);
					if ((flags & RuntimeTableState::AlwaysListed) == 0) {
						flags |= RuntimeTableState::AlwaysListed;
						state.always.push_back(slot);
					}
				}
				return true;
			});
			const auto post_clear_epoch   = texture_cache.ColorClearEpoch();
			const auto post_backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
			const auto post_set_epoch     = texture_cache.ImageSetEpoch();
			if (post_clear_epoch == clear_epoch && post_backing_epoch == backing_epoch &&
			    post_set_epoch == set_epoch) {
				state.settled_clear_epoch   = post_clear_epoch;
				state.settled_backing_epoch = post_backing_epoch;
				state.settled_set_epoch     = post_set_epoch;
				state.settled_dirty         = false;
			} else {
				state.settled_dirty = true;
			}
		}
		if (!state.always_watched.empty()) {
			const auto pre_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
			AdvanceTableWatchedEpochs(state, texture_cache, buffer_cache, pre_snap);
			if (state.watched_dirty || pre_snap.has_hot || !WatchedEpochsMatch(state, pre_snap)) {
				std::erase_if(state.always_watched, [&](RuntimeTableState::WatchedAlways& entry) {
					const auto slot  = entry.slot;
					auto&      flags = state.flags[slot];
					if ((flags & RuntimeTableState::AlwaysWatched) == 0) {
						flags &= ~RuntimeTableState::AlwaysWatchedListed;
						return true;
					}
					if ((flags & RuntimeTableState::Always) != 0) {
						auto&       element      = *state.elements[slot];
						const auto& ref          = state.pinned[slot];
						const auto* image        = ref.id ? ref.Get(texture_cache.m_slot_images) : nullptr;
						bool        watched_fast = false;
						if (element.volatile_dcc && element.view.valid && image != nullptr && !image->is_depth_copy &&
						    element.texture.image_id == ref.id &&
						    !texture_cache.ColorClearSettled(element.texture.desc, element.clear_memo) &&
						    texture_cache.ColorClearApplied(ref.id, element.texture.desc, nullptr, nullptr, nullptr,
						                                    nullptr, &watched_fast, nullptr, &entry.aliases) &&
						    watched_fast) {
							return false;
						}
					}
					flags &= ~(RuntimeTableState::AlwaysWatched | RuntimeTableState::AlwaysWatchedListed);
					if ((flags & RuntimeTableState::Always) != 0) {
						if (!is_settleable(slot)) {
							m_runtime_stats.always++;
							MarkRuntimeSlot(state, prepared, slot);
						}
						if ((flags & RuntimeTableState::AlwaysListed) == 0) {
							flags |= RuntimeTableState::AlwaysListed;
							state.always.push_back(slot);
						}
					}
					return true;
				});
				state.watched_filter.Reset();
				for (const auto& entry: state.always_watched) {
					const auto& element = *state.elements[entry.slot];
					ExpandTableWatchedFilter(state.watched_filter, element.range, element.metadata_range,
					                         entry.aliases);
				}
				const auto post_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
				if (!post_snap.has_hot && post_snap == pre_snap) {
					StoreWatchedEpochs(state, post_snap);
				} else {
					state.watched_dirty = true;
				}
			}
		}
		std::erase_if(state.always, [&](uint32_t slot) {
			if (slot >= state.flags.size() || state.elements[slot] == nullptr) return true;
			auto& flags = state.flags[slot];
			if ((flags & RuntimeTableState::Always) == 0) {
				flags &= ~RuntimeTableState::AlwaysListed;
				return true;
			}
			if (is_settleable(slot)) {
				const auto cur_clear   = texture_cache.ColorClearEpoch();
				const auto cur_backing = Libs::LibKernel::Memory::BackingEpoch();
				const auto cur_set     = texture_cache.ImageSetEpoch();
				flags &= ~RuntimeTableState::AlwaysListed;
				flags |= RuntimeTableState::AlwaysSettled;
				if ((flags & RuntimeTableState::AlwaysSettledListed) == 0) {
					flags |= RuntimeTableState::AlwaysSettledListed;
					if (state.always_settled.empty()) {
						state.settled_clear_epoch   = cur_clear;
						state.settled_backing_epoch = cur_backing;
						state.settled_set_epoch     = cur_set;
						state.settled_dirty         = false;
					} else if (cur_clear != state.settled_clear_epoch || cur_backing != state.settled_backing_epoch ||
					           cur_set != state.settled_set_epoch) {
						state.settled_dirty = true;
					}
					state.always_settled.push_back(slot);
				} else if (cur_clear != state.settled_clear_epoch || cur_backing != state.settled_backing_epoch ||
				           cur_set != state.settled_set_epoch) {
					state.settled_dirty = true;
				}
				return true;
			}
			auto&       element = *state.elements[slot];
			const auto& ref     = state.pinned[slot];
			const auto* image   = ref.id ? ref.Get(texture_cache.m_slot_images) : nullptr;
			if (element.volatile_dcc && element.view.valid && image != nullptr &&
			    (!image->is_depth_copy || texture_cache.DepthCopyCurrent(*image)) &&
			    element.texture.image_id == ref.id) {
				const auto                             pre_snap     = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
				bool                                   watched_fast = false;
				TextureCache::ColorClearWatchAliases aliases {};
				if (texture_cache.ColorClearApplied(ref.id, element.texture.desc, nullptr, nullptr, nullptr, nullptr,
				                                    &watched_fast, nullptr, &aliases)) {
					if (!image->is_depth_copy && watched_fast && !pre_snap.has_hot) {
						const auto post_snap = WatchedClearSnapshot::Read(texture_cache, buffer_cache);
						if (!post_snap.has_hot && post_snap == pre_snap) {
							flags &= ~RuntimeTableState::AlwaysListed;
							flags |= RuntimeTableState::AlwaysWatched;
							if ((flags & RuntimeTableState::AlwaysWatchedListed) == 0) {
								flags |= RuntimeTableState::AlwaysWatchedListed;
								if (state.always_watched.empty()) {
									StoreWatchedEpochs(state, post_snap);
								} else if (!WatchedEpochsMatch(state, post_snap)) {
									state.watched_dirty = true;
								}
								ExpandTableWatchedFilter(state.watched_filter, element.range, element.metadata_range,
								                         aliases);
								state.always_watched.push_back({slot, aliases});
							} else {
								state.watched_dirty = true;
							}
							return true;
						}
					}
					return false;
				}
			}
			m_runtime_stats.always++;
			MarkRuntimeSlot(state, prepared, slot);
			return false;
		});
		for (const auto ref: m_bound_images) {
			if (!ref.id) continue;
			const auto* image = ref.Get(texture_cache.m_slot_images);
			if (image != nullptr && !image->binding.is_target && !image->binding.shader_write &&
			    !image->binding.force_general && !image->binding.needs_rebind) {
				continue;
			}
			mark_image(ref.id.index);
		}
	}
	state.image_seq     = image_head;
	state.element_seq   = element_head;
	state.set_epoch     = set_epoch;
	state.backing_epoch = backing_epoch;
	const auto& slots   = prepared.runtime_table_slots;
	prepared.runtime_table_images.reserve(slots.size());
	prepared.runtime_table_sources.reserve(slots.size());
	size_t range_index = 0;
	for (const auto slot: slots) {
		if (slot < state.ranges[range_index].first || slot >= state.ranges[range_index].first + state.ranges[range_index].count) {
			range_index = 0;
			while (slot >= state.ranges[range_index].first + state.ranges[range_index].count) range_index++;
		}
		const auto& range   = state.ranges[range_index];
		const auto& value   = RuntimeTableValue(range, slot - range.first);
		auto*       element = state.elements[slot];
		(void)ResolveTableElement(*range.resolution, value, stamp, element);
		BindImage(element->texture.image_id, false);
		prepared.runtime_table_images.push_back(&element->texture);
		prepared.runtime_table_sources.push_back({&element->view, &value, ranges[range_index].root, element->version_slot});
	}
	m_runtime_stats.slots_checked += slots.size();
	m_runtime_stats.untouched += slots.empty() ? 1u : 0u;
	Common::FrameProfile::Count(Common::FrameProfile::Counter::TableSlotsResolved, slots.size());
}

void RenderExecutor::WriteRuntimeSlots(const RuntimeTableState& state, vk::DescriptorSet set,
                                       std::span<const uint32_t> slots) {
	KYTY_FRAME_STAGE(DescriptorWrites);
	m_runtime_writes.clear();
	const auto write = [&](uint32_t first, uint32_t count) {
		vk::WriteDescriptorSet entry {};
		entry.dstSet          = set;
		entry.dstBinding      = ShaderRecompiler::IR::RuntimeTableBinding;
		entry.dstArrayElement = first;
		entry.descriptorCount = count;
		entry.descriptorType  = vk::DescriptorType::eSampledImage;
		entry.pImageInfo      = state.infos.data() + first;
		m_runtime_writes.push_back(entry);
		m_runtime_stats.slots_written += count;
		Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten, count);
	};
	if (slots.empty()) {
		for (const auto& range: state.ranges) {
			if (range.count != 0u) write(range.first, range.count);
		}
	} else {
		for (size_t begin = 0; begin < slots.size();) {
			size_t end = begin + 1;
			while (end < slots.size() && slots[end] == slots[end - 1] + 1u) end++;
			write(slots[begin], static_cast<uint32_t>(end - begin));
			begin = end;
		}
	}
	if (!m_runtime_writes.empty()) {
		m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(m_runtime_writes.size()),
		                                                    m_runtime_writes.data(), 0, nullptr);
	}
}

vk::DescriptorSet RenderExecutor::CommitRuntimeTables(PreparedBindings& prepared) {
	auto&       state         = *static_cast<RuntimeTableState*>(prepared.runtime_state);
	auto&       texture_cache = m_context.GetTextureCache();
	auto&       heap          = m_context.GetDescriptorHeap();
	const auto& slots         = prepared.runtime_table_slots;
	EXIT_IF(slots.size() != prepared.runtime_table_images.size());
	size_t changed = 0;
	for (size_t k = 0; k < slots.size(); ++k) {
		const auto  slot    = slots[k];
		const auto& texture = *prepared.runtime_table_images[k];
		const auto& element = *state.elements[slot];
		const auto  ref     = texture.image_id ? texture.TableImage() : TableImageRef {};
		const bool  renewed = !(ref == state.pinned[slot]);
		if (renewed) {
			if (state.pinned[slot].id) texture_cache.UnpinImage(state.pinned[slot]);
			if (ref.id) {
				texture_cache.PinImage(ref);
				state.image_slots[ref.id.index].push_back(slot);
				state.image_links++;
			}
			state.pinned[slot] = ref;
		}
		const auto* image = ref.id ? ref.Get(texture_cache.m_slot_images) : nullptr;
		const bool  depth_copy_stale = image != nullptr && image->is_depth_copy && !texture_cache.DepthCopyCurrent(*image);
		const bool  always = element.volatile_dcc || (image != nullptr && (depth_copy_stale || !element.view.valid));
		const bool  unchecked = !element.permanent && !element.backing_checkable;
		auto&       flags     = state.flags[slot];
		if ((flags & RuntimeTableState::AlwaysWatched) != 0) {
			state.watched_dirty = true;
		}
		const bool  settled_still = !renewed && always && element.volatile_dcc && element.view.valid &&
		                           !depth_copy_stale &&
		                           (flags & RuntimeTableState::AlwaysSettled) != 0 && !state.settled_dirty &&
		                           element.clear_memo != 0 && element.clear_memo == state.settled_clear_epoch &&
		                           texture_cache.ColorClearEpoch() == state.settled_clear_epoch &&
		                           Libs::LibKernel::Memory::BackingEpoch() == state.settled_backing_epoch &&
		                           texture_cache.ImageSetEpoch() == state.settled_set_epoch;
		flags = static_cast<uint8_t>((flags & ~(RuntimeTableState::Always | RuntimeTableState::Unchecked |
		                                        RuntimeTableState::AlwaysWatched |
		                                        (settled_still ? 0u : RuntimeTableState::AlwaysSettled))) |
		                             (always ? RuntimeTableState::Always : 0u) | (unchecked ? RuntimeTableState::Unchecked : 0u));
		if (always && (flags & (RuntimeTableState::AlwaysListed | RuntimeTableState::AlwaysSettled |
		                        RuntimeTableState::AlwaysWatched)) == 0) {
			flags |= RuntimeTableState::AlwaysListed;
			state.always.push_back(slot);
		}
		if (unchecked && (flags & RuntimeTableState::UncheckedListed) == 0) {
			flags |= RuntimeTableState::UncheckedListed;
			state.unchecked.push_back(slot);
		}
		const auto& spans = state.span_ranges[slot];
		if (!SameGuestRange(spans.first, element.range) || !SameGuestRange(spans.second, element.metadata_range)) {
			AddRuntimeSpans(state, slot);
		}
		const auto info = MakeImageInfo(texture, 0u);
		if (renewed || info != state.infos[slot]) {
			state.infos[slot] = info;
			state.log.emplace_back(++state.version, slot);
			changed++;
		}
	}
	if (state.spans.size() > 4u * size_t {state.total} + 4096u) {
		state.spans.clear();
		state.max_span = 0;
		for (const auto& range: state.ranges) {
			for (uint32_t index = 0; index < range.count; ++index) AddRuntimeSpans(state, range.first + index);
		}
		std::ranges::sort(state.spans, {}, &TableBindingState::PageSpan::first);
		state.sorted_spans = state.spans.size();
	}
	if (state.image_links > 2u * size_t {state.total} + 4096u) {
		state.image_slots.clear();
		state.element_slots.clear();
		state.image_links = 0;
		for (const auto& range: state.ranges) {
			for (uint32_t index = 0; index < range.count; ++index) {
				const uint32_t slot = range.first + index;
				if (state.pinned[slot].id) state.image_slots[state.pinned[slot].id.index].push_back(slot);
				if (state.elements[slot] != nullptr) state.element_slots[state.elements[slot]->version_slot].push_back(slot);
			}
		}
	}
	if (changed > state.total / 4u || state.log.size() > std::max<size_t>(4096u, state.total / 4u)) {
		state.log.clear();
		state.log_floor = state.version;
	}
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	if (state.current < state.ring.size() && state.ring[state.current].version == state.version) {
		auto& entry = state.ring[state.current];
		entry.tick  = tick;
		m_runtime_stats.reused++;
		return entry.set;
	}
	auto&                   semaphore = m_context.GetCommandScheduler().GetMasterSemaphore();
	RuntimeTableState::Set* chosen    = nullptr;
	bool                    under_pressure = false;
	for (int pass = 0; pass < 2 && chosen == nullptr; ++pass) {
		if (pass == 1) semaphore.Refresh();
		for (auto& entry: state.ring) {
			if (semaphore.IsFree(entry.tick) && (chosen == nullptr || entry.version > chosen->version)) chosen = &entry;
		}
	}
	if (chosen == nullptr && state.ring.size() < MaxRuntimeRingSets) {
		if (const auto set = heap.CommitPersistentRuntimeTable(state.capacity)) {
			chosen = &state.ring.emplace_back(RuntimeTableState::Set {set, 0, 0});
			m_runtime_state_descriptors += state.capacity;
		} else {
			TrimRuntimeTableStates();
			under_pressure = true;
		}
	}
	const auto changed_since = [&](uint64_t version) {
		m_runtime_write_slots.clear();
		for (auto entry = state.log.rbegin(); entry != state.log.rend() && entry->first > version; ++entry) {
			const uint32_t slot = entry->second;
			if (slot < state.elements.size() && state.elements[slot] != nullptr) {
				m_runtime_write_slots.push_back(slot);
			}
		}
		std::ranges::sort(m_runtime_write_slots);
		m_runtime_write_slots.erase(std::unique(m_runtime_write_slots.begin(), m_runtime_write_slots.end()),
		                            m_runtime_write_slots.end());
	};
	if (chosen == nullptr) {
		const auto set    = heap.CommitRuntimeTable(state.total, under_pressure);
		const auto source = state.current < state.ring.size() ? state.ring[state.current] : RuntimeTableState::Set {};
		if (source.set && source.version != 0u && source.version >= state.log_floor &&
		    source.version >= state.grow_version && !state.ranges.empty()) {
			std::vector<vk::CopyDescriptorSet> copies;
			copies.reserve(state.ranges.size());
			uint32_t copied_slots = 0;
			for (const auto& range: state.ranges) {
				if (range.count == 0u) continue;
				vk::CopyDescriptorSet copy {};
				copy.srcSet          = source.set;
				copy.srcBinding      = ShaderRecompiler::IR::RuntimeTableBinding;
				copy.srcArrayElement = range.first;
				copy.dstSet          = set;
				copy.dstBinding      = ShaderRecompiler::IR::RuntimeTableBinding;
				copy.dstArrayElement = range.first;
				copy.descriptorCount = range.count;
				copies.push_back(copy);
				copied_slots += range.count;
			}
			Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten, copied_slots);
			m_context.GetGraphics().device.updateDescriptorSets(0, nullptr, static_cast<uint32_t>(copies.size()),
			                                                    copies.data());
			changed_since(source.version);
			if (!m_runtime_write_slots.empty()) WriteRuntimeSlots(state, set, m_runtime_write_slots);
			m_runtime_stats.copied++;
		} else {
			WriteRuntimeSlots(state, set, {});
			m_runtime_stats.transient++;
		}
		return set;
	}
	if (chosen->version != 0u && chosen->version >= state.log_floor) {
		changed_since(chosen->version);
		if (!m_runtime_write_slots.empty()) WriteRuntimeSlots(state, chosen->set, m_runtime_write_slots);
		m_runtime_stats.patched++;
	} else {
		WriteRuntimeSlots(state, chosen->set, {});
		m_runtime_stats.rewritten++;
	}
	chosen->version = state.version;
	chosen->tick    = tick;
	state.current   = static_cast<uint32_t>(chosen - state.ring.data());
	uint64_t oldest = state.version;
	for (const auto& entry: state.ring) {
		if (entry.version >= state.log_floor) oldest = std::min(oldest, entry.version);
	}
	const auto kept = std::ranges::upper_bound(state.log, oldest, {}, &std::pair<uint64_t, uint32_t>::first);
	state.log.erase(state.log.begin(), kept);
	return chosen->set;
}

void RenderExecutor::TrimRuntimeTableStates() {
	auto& semaphore = m_context.GetCommandScheduler().GetMasterSemaphore();
	auto& heap      = m_context.GetDescriptorHeap();
	if (!m_runtime_set_garbage.empty()) {
		semaphore.Refresh();
		std::erase_if(m_runtime_set_garbage, [&](const std::pair<vk::DescriptorSet, uint64_t>& entry) {
			if (!semaphore.IsFree(entry.second)) return false;
			heap.ReleasePersistent(entry.first);
			return true;
		});
	}
	const auto budget = RuntimeStateDescriptorBudget();
	if (m_runtime_state_descriptors <= budget && m_runtime_states.size() <= MaxRuntimeStates) return;
	std::vector<std::pair<uint64_t, uint64_t>> oldest;
	oldest.reserve(m_runtime_states.size());
	for (const auto& [key, state]: m_runtime_states) oldest.emplace_back(state.last_used, key);
	std::ranges::sort(oldest);
	for (const auto& [used, key]: oldest) {
		if (m_runtime_state_descriptors <= budget / 4u * 3u && m_runtime_states.size() <= MaxRuntimeStates) {
			break;
		}
		if (used == m_runtime_state_clock) continue;
		const auto found = m_runtime_states.find(key);
		ReleaseRuntimeTableState(found->second);
		m_runtime_states.erase(found);
	}
}

uint64_t RenderExecutor::CurrentFrame() const {
#if defined(ANYPS5_KYTY)
	return m_context.FlipNumber();
#else
	return 0;
#endif
}

size_t RenderExecutor::RuntimeStateBytes(const RuntimeTableState& state) {
	const auto bytes = [](const auto& items) { return items.capacity() * sizeof(*items.data()); };
	size_t     links = 0;
	for (const auto& [image, slots]: state.image_slots) links += bytes(slots) + 64u;
	for (const auto& [element, slots]: state.element_slots) links += bytes(slots) + 64u;
	return sizeof(state) + bytes(state.ranges) + bytes(state.elements) + bytes(state.infos) + bytes(state.pinned) +
	       bytes(state.span_ranges) + bytes(state.flags) + bytes(state.marks) + bytes(state.spans) + bytes(state.always) +
	       bytes(state.always_settled) + bytes(state.always_watched) + bytes(state.unchecked) + bytes(state.ring) + bytes(state.log) + links;
}

void RenderExecutor::ReleaseTableBindingState(TableBindingState& state) {
	auto& heap = m_context.GetDescriptorHeap();
	UnpinTableBindings(state);
	heap.ReleasePersistent(state.slot_set);
	for (const auto& entry: state.ring) heap.ReleasePersistent(entry.set);
	m_table_state_bytes -= std::min(m_table_state_bytes, TableStateBytes(state));
	m_table_stats.retired_bindings++;
	m_runtime_stats.fixed_retired++;
}

void RenderExecutor::RetireIdleTableStates() {
	const auto  frame         = CurrentFrame();
	const auto& texture_cache = m_context.GetTextureCache();
	const bool  critical      = texture_cache.CriticalPressure() || LocalMemoryOverTarget(m_context.GetGraphics());
	const bool  collecting    = texture_cache.Collecting();
	const auto  idle          = critical ? uint64_t {1} : collecting ? IdleTablePressureFrames : IdleTableFrames;
	if (frame <= idle) return;
	m_runtime_stats.pressure_trims += (critical || collecting) ? 1u : 0u;
	for (auto entry = m_runtime_states.begin(); entry != m_runtime_states.end();) {
		if (entry->second.last_frame + idle < frame && entry->second.last_used != m_runtime_state_clock) {
			ReleaseRuntimeTableState(entry->second);
			entry = m_runtime_states.erase(entry);
			m_runtime_stats.idle_retired++;
		} else {
			++entry;
		}
	}
	auto& semaphore = m_context.GetCommandScheduler().GetMasterSemaphore();
	bool  refreshed = false;
	for (auto entry = m_table_states.begin(); entry != m_table_states.end();) {
		auto& state = entry->second;
		if (state.last_frame + idle >= frame || state.last_prepared > m_table_reset_stamp) {
			++entry;
			continue;
		}
		if (!refreshed) {
			semaphore.Refresh();
			refreshed = true;
		}
		if (!std::ranges::all_of(state.ring, [&](const auto& ring) { return semaphore.IsFree(ring.tick); })) {
			++entry;
			continue;
		}
		ReleaseTableBindingState(state);
		entry = m_table_states.erase(entry);
		m_runtime_stats.idle_retired++;
	}
}

void RenderExecutor::LogRuntimeTableSummary() {
	auto&      stats = m_runtime_stats;
	const auto now   = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
#if defined(ANYPS5_KYTY)
	const uint64_t frame = m_context.FlipNumber();
#else
	const uint64_t frame = 0;
#endif
	if (stats.window_ns == 0) {
		stats.window_ns = now;
		stats.frame     = frame;
		return;
	}
	if (now - stats.window_ns < 10'000'000'000ull) return;
	const auto taken = stats;
	stats            = {.window_ns = now, .frame = frame, .resets = taken.resets};
	if (taken.dispatches == 0 && taken.fixed_prepared == 0) return;
	const auto seconds    = static_cast<double>(now - taken.window_ns) / 1e9;
	const auto frames     = frame - taken.frame;
	size_t     runtime_bytes = 0;
	for (const auto& [key, state]: m_runtime_states) runtime_bytes += RuntimeStateBytes(state);
	const auto dispatches = static_cast<double>(taken.dispatches);
	const auto per_frame  = [&](uint64_t value) {
		return frames != 0 ? static_cast<double>(value) / static_cast<double>(frames) : static_cast<double>(value);
	};
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-runtime-tables] summary of the last {:.0f} s, {} frames: {} dispatches with run-time image tables ({:.1f} per "
	    "frame); {} bound their set with no slot work, {} bound it again after checking slots, {} patched a set, {} wrote a "
	    "whole set, {} used a transient set; {} state builds, {} table content changes, {} journal overflows; per dispatch: "
	    "{:.0f} live slots, {:.1f} slots checked, {:.1f} slots written, {:.1f} always checked; per frame: {:.0f} slots "
	    "resolved, {:.0f} written; {} states, {} retired, {:.1f} MiB of set capacity; fixed tables per frame: {:.1f} "
	    "preparations, {:.1f} reused their state, {:.1f} rebuilt it, {:.1f} new states, {:.1f} states evicted; {} fixed "
	    "states kept ({:.1f} MiB of a {} MiB ceiling); {} sets copied and patched, {} idle states retired, {} VRAM "
	    "pressure checks; per frame: {:.0f} image barriers, {:.0f} of them for table images; host memory: {:.1f} MiB of "
	    "table elements ({} elements), {:.1f} MiB of run-time table states\n",
	    seconds, frames, taken.dispatches, per_frame(taken.dispatches), taken.untouched, taken.reused - taken.untouched,
	    taken.patched, taken.rewritten, taken.transient, taken.built, taken.diffed, taken.full_marks,
	    dispatches != 0 ? static_cast<double>(taken.slots_live) / dispatches : 0.0,
	    dispatches != 0 ? static_cast<double>(taken.slots_checked) / dispatches : 0.0,
	    dispatches != 0 ? static_cast<double>(taken.slots_written) / dispatches : 0.0,
	    dispatches != 0 ? static_cast<double>(taken.always) / dispatches : 0.0, per_frame(taken.slots_checked),
	    per_frame(taken.slots_written), m_runtime_states.size(), taken.retired,
	    static_cast<double>(m_runtime_state_descriptors * PersistentDescriptorBytes) / static_cast<double>(1u << 20u),
	    per_frame(taken.fixed_prepared), per_frame(taken.fixed_reused), per_frame(taken.fixed_prepared - taken.fixed_reused),
	    per_frame(taken.fixed_created), per_frame(taken.fixed_retired), m_table_states.size(),
	    static_cast<double>(m_table_state_bytes) / static_cast<double>(1u << 20u),
	    TableStateBudget(m_context.GetTextureCache()) >> 20u, taken.copied,
	    taken.idle_retired, taken.pressure_trims, per_frame(taken.image_barriers), per_frame(taken.table_barriers),
	    static_cast<double>(m_table_element_count * (sizeof(TableElementResolution) + 64u)) / static_cast<double>(1u << 20u),
	    m_table_element_count, static_cast<double>(runtime_bytes) / static_cast<double>(1u << 20u)));
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	KYTY_FRAME_STAGE(PrepareBindings);
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	Common::FrameProfile::NoteShader(program.shader_hash);
	const auto& snapshot = *runtime.resources;
	const Common::HackNotice::ScopedShader shader_scope(program.shader_hash);
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.flattened_srt_known = false;
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.template_stage  = nullptr;
	prepared.template_images = 0;
	prepared.images.resize(program.info.images.size());
	prepared.shader_data.clear();
	const bool same_program = prepared.last_program == &program &&
	                          prepared.last_descs_generation == m_texture_descs_generation;
	const bool same_images  = same_program && prepared.last_images == snapshot.images;
	const bool same_slots = same_program && prepared.last_images.size() == snapshot.images.size() &&
	                        prepared.image_descs.size() == program.info.images.size();
	if (!same_slots) {
		prepared.image_descs.assign(program.info.images.size(), nullptr);
	}
	ShaderRecompiler::IR::ImageResource skipping;
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (program.info.images[i].heap) {
			prepared.images[i] = {};
			continue;
		}
		const auto& resource = BankedImageView(program.info.images[i], snapshot, skipping);
		const bool  banked   = resource.indirect_root != ShaderRecompiler::IR::ImageResource::NoIndirectImage &&
		                    resource.indirect_mapping_offset == ShaderRecompiler::IR::RuntimeImageBank;
		if (!resource.written && !banked &&
		    resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			auto* derived = prepared.image_descs[i];
			if (!same_images &&
			    (derived == nullptr || !same_slots || prepared.last_images[i] != snapshot.images[i])) {
				const auto cached =
				    m_texture_descs.find(MakeTextureDescKey(resource, snapshot.images[i]));
				derived = cached != m_texture_descs.end() ? &cached->second : nullptr;
			}
			if (derived != nullptr && derived->found.valid &&
			    ReuseTextureLookup(*derived, prepared.images[i])) {
				prepared.image_descs[i] = derived;
				BindImage(prepared.images[i].image_id, false);
				continue;
			}
		}
		auto binding = ResolveTexture(resource, snapshot.images[i]);
		prepared.image_descs[i] = binding.lookup;
		BindImage(binding.image_id, binding.desc.type == TextureCache::BindingType::Storage);
		binding.mip_views.swap(prepared.images[i].mip_views);
		binding.mip_views.clear();
		prepared.images[i] = std::move(binding);
	}
	if (!same_images) {
		prepared.last_images = snapshot.images;
	}
	prepared.table_images.clear();
	prepared.table_sources.clear();
	prepared.table_slots.clear();
	prepared.table_state   = nullptr;
	prepared.tables_reused = false;
	prepared.table_visits.clear();
	prepared.table_moved_slots.clear();
	std::optional<Common::FrameProfile::Scope> tables_stage(std::in_place, Common::FrameProfile::Stage::Tables);
	m_table_stats.bindings++;
	const auto stamp = ++m_table_prepare_stamp;
	TableBindingState* table_state = nullptr;
	if (std::ranges::any_of(program.info.images, [](const ShaderRecompiler::IR::ImageResource& image) {
		    return image.table_capacity != 0u && image.table_capacity != ShaderRecompiler::IR::RuntimeTableCapacity;
	    })) {
		const auto key = FixedTableKey(program, snapshot);
		if (!m_table_states.contains(key)) {
			(void)TrimTableBindings();
			m_runtime_stats.fixed_created++;
		}
		table_state           = &m_table_states[key];
		table_state->compute  = program.stage == ShaderType::Compute;
		table_state->last_prepared = stamp;
		table_state->last_frame    = CurrentFrame();
		prepared.table_state  = table_state;
		prepared.tables_reused =
		    ReuseTableBindings(program, snapshot, *table_state, stamp, prepared);
		m_table_stats.prepared++;
		m_table_stats.reused += prepared.tables_reused ? 1 : 0;
		m_runtime_stats.fixed_prepared++;
		m_runtime_stats.fixed_reused += prepared.tables_reused ? 1 : 0;
		if (!prepared.tables_reused) {
			UnpinTableBindings(*table_state);
			table_state->valid         = false;
			table_state->set_epoch     = m_context.GetTextureCache().ImageSetEpoch();
			table_state->backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
			table_state->ranges.clear();
			table_state->values.clear();
			table_state->elements.clear();
		}
	}
	ForEachImageTable(program.info.images, [&](uint32_t root_index, auto ) {
		if (prepared.tables_reused) {
			return;
		}
		const auto& root  = program.info.images.at(root_index);
		const auto& table = *snapshot.image_tables.at(root.table);
		static constexpr ShaderRecompiler::IR::DescriptorValue null_value {.dword_count = 8u};
		EXIT_IF(table_state->ranges.size() >= m_fixed_resolutions.size());
		auto& resolution = *m_fixed_resolutions[table_state->ranges.size()];
		table_state->ranges.push_back({.resolution   = &resolution,
		                               .capacity     = root.table_capacity,
		                               .active_slots = std::min<uint32_t>(root.table_capacity, static_cast<uint32_t>(table.slots.size())),
		                               .slots_id     = table.slots_id,
		                               .generation   = resolution.generation,
		                               .identity     = TableIdentity(table)});
		const auto add = [&](TableElementResolution&                      element,
		                     const ShaderRecompiler::IR::DescriptorValue& value) {
			if (element.prepared_stamp != stamp) {
				element.prepared_stamp = stamp;
				element.prepared_index = static_cast<uint32_t>(prepared.table_images.size());
				BindImage(element.texture.image_id, false);
				prepared.table_images.push_back(&element.texture);
				prepared.table_sources.push_back({&element.view, &value, root_index, element.version_slot});
				table_state->elements.push_back({.resolution = &element, .table = &resolution, .source = value});
			}
			prepared.table_slots.push_back(element.prepared_index);
		};
		if (resolution.slots.size() < root.table_capacity) {
			resolution.slots.resize(root.table_capacity);
		}
		const auto present = std::min<size_t>(root.table_capacity, std::max<size_t>(1, table.slots.size()));
		const auto first_slot = prepared.table_slots.size();
		const auto visit = [&](TableElementResolution& element, const auto& value) {
			if (element.prepared_stamp != stamp) {
				(void)ResolveTableElement(resolution, value, stamp, &element);
			}
			add(element, value);
		};
		if (table.slots_id != 0 && resolution.slots_id == table.slots_id &&
		    present <= resolution.matching_slots) {
			if (present > resolution.grouped_slots) {
				for (size_t first = 0; first < present;) {
					auto& head = resolution.slots[first];
					size_t end = first + 1;
					while (end < present && resolution.slots[end].element == head.element) {
						++end;
					}
					head.run_end = static_cast<uint32_t>(end);
					first = end;
				}
				resolution.grouped_slots = static_cast<uint32_t>(present);
			}
			for (size_t first = 0; first < present;) {
				const auto& memo = resolution.slots[first];
				const auto& value = first != 0 ? table.slots[first] : null_value;
				visit(*memo.element, value);
				const auto end = std::min<size_t>(memo.run_end, present);
				if (end > first + 1) {
					prepared.table_slots.insert(prepared.table_slots.end(), end - first - 1,
					                            memo.element->prepared_index);
				}
				first = end;
			}
		} else {
			for (size_t slot = 0; slot < present; ++slot) {
				const auto& value = slot != 0 ? table.slots[slot] : null_value;
				auto& memo = resolution.slots[slot];
				if (memo.element != nullptr && memo.dwords == value.dwords) {
					visit(*memo.element, value);
				} else {
					auto& element = ResolveTableElement(resolution, value, stamp);
					memo          = {value.dwords, &element, element.version_slot};
					add(element, value);
				}
			}
			resolution.slots_id = table.slots_id;
			resolution.matching_slots = static_cast<uint32_t>(present);
			resolution.grouped_slots = 0;
		}
		const auto padding = root.table_capacity - present;
		const auto null_index = prepared.table_slots[first_slot];
		prepared.table_slots.insert(prepared.table_slots.end(), padding, null_index);
		auto& values = table_state->values;
		values.push_back(null_value);
		if (present > 1) {
			values.insert(values.end(), table.slots.begin() + 1, table.slots.begin() + present);
		}
		values.insert(values.end(), padding, null_value);
	});
	prepared.runtime_table_images.clear();
	prepared.runtime_table_sources.clear();
	prepared.runtime_table_slots.clear();
	prepared.runtime_state = nullptr;
	m_runtime_table_ranges.clear();
	if (program.bindings.UsesRuntimeTables()) {
		const auto total = LayoutRuntimeTableRanges(program, snapshot);
		EXIT_IF(total > m_context.GetGraphics().runtime_table_limit);
	}
	if (Common::FrameProfile::On()) [[unlikely]] {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::TableSlotsResolved,
		                            (prepared.tables_reused ? prepared.table_visits.size() : prepared.table_slots.size()) +
		                                prepared.runtime_table_images.size());
	}
	tables_stage.reset();
	if (!same_program || prepared.samplers.size() != program.info.samplers.size() ||
	    prepared.last_samplers != snapshot.samplers) {
		prepared.samplers.clear();
		prepared.samplers.reserve(program.info.samplers.size());
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			prepared.samplers.push_back(NativeSampler(
			    program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
		}
		prepared.last_samplers = snapshot.samplers;
	}
	prepared.last_program          = &program;
	prepared.last_descs_generation = m_texture_descs_generation;
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	for (const auto& range: m_runtime_table_ranges) {
		if (range.root < program.bindings.runtime_table_count)
			prepared.shader_data[program.bindings.RuntimeTableDword() + range.root] = range.base;
	}
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

bool RenderExecutor::DrawTemplateEligible(std::span<const ShaderStageRuntime* const> stages) {
	if (stages.size() > std::tuple_size_v<decltype(DrawTemplate::stages)>) {
		return false;
	}
	for (const auto* stage: stages) {
		const auto& program = stage->module->info;
		if (program.info.uses_image_heap || program.info.images.size() > 64u) {
			return false;
		}
		for (const auto& image: program.info.images) {
			if (image.heap || image.table_capacity != 0u || image.written ||
			    image.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				return false;
			}
		}
	}
	return true;
}

DrawTemplate* RenderExecutor::FindDrawTemplate(uint64_t key,
                                               std::span<const ShaderStageRuntime* const> stages) {
	if (m_draw_templates == nullptr) {
		return nullptr;
	}
	auto* found = m_draw_templates->Find(key);
	return found != nullptr && DrawTemplateStagesMatch(*found, stages) ? found : nullptr;
}

bool RenderExecutor::DrawTemplateStagesMatch(const DrawTemplate&                        found,
                                             std::span<const ShaderStageRuntime* const> stages) {
	if (found.stage_count != stages.size()) {
		return false;
	}
	for (uint32_t s = 0; s < found.stage_count; s++) {
		const auto& stage    = found.stages[s];
		const auto& snapshot = *stages[s]->resources;
		if (stage.program != &stages[s]->module->info || stage.image_values != snapshot.images ||
		    stage.sampler_values != snapshot.samplers) {
			return false;
		}
	}
	return true;
}

bool RenderExecutor::DrawTemplateRefused(uint64_t key) const {
	const auto* found = m_draw_templates != nullptr ? m_draw_templates->Find(key) : nullptr;
	return found != nullptr && found->stage_count == 0 &&
	       found->refused_tick == m_context.GetTextureCache().m_gc_tick;
}

void RenderExecutor::PrepareBindingsFromTemplate(const ShaderStageRuntime& runtime,
                                                 const DrawTemplateStage&  stage,
                                                 PreparedBindings&         prepared) {
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	prepared.runtime            = &runtime;
	prepared.gds                = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt      = {};
	prepared.flattened_srt_known = false;
	prepared.shader_data_buffer = {};
	prepared.shared_memory      = {};
	prepared.template_stage  = &stage;
	prepared.template_images = 0;
	prepared.images.resize(stage.images.size());
	for (size_t i = 0; i < stage.images.size(); i++) {
		const auto& source  = stage.images[i];
		auto&       binding = prepared.images[i];
		binding.image_id     = source.image_id;
		binding.image_serial = source.image_serial;
		binding.image_view   = source.image_view;
		binding.layout       = source.layout;
		if (!binding.mip_views.empty()) {
			binding.mip_views.clear();
		}
		binding.lookup      = nullptr;
		binding.copied_from = nullptr;
		binding.reused      = true;
		if (source.image_id) {
			prepared.template_images |= uint64_t {1} << i;
			binding.desc.type = source.desc.type;
		} else {
			binding.desc = source.desc;
		}
	}
	prepared.table_images.clear();
	prepared.table_sources.clear();
	prepared.table_slots.clear();
	prepared.table_state   = nullptr;
	prepared.tables_reused = false;
	prepared.table_visits.clear();
	prepared.table_moved_slots.clear();
	prepared.samplers.assign(stage.samplers.begin(), stage.samplers.end());
	prepared.last_program = nullptr;
	prepared.shader_data.clear();
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

uint64_t RenderExecutor::TemplateRangeEpoch(uint64_t address, uint64_t size) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	if (set_epoch != m_template_pages_epoch) {
		if (m_template_page_epochs.empty()) {
			m_template_page_epochs.assign(TemplatePageBuckets, 0);
		}
		auto       change = m_template_pages_epoch;
		const bool known  = texture_cache.ForEachImageSetChangeSince(
            m_template_pages_epoch, [&](uint64_t change_address, uint64_t change_size) {
                change++;
                if (change_size == 0) {
                    return;
                }
                const auto last = (change_address + change_size - 1) >> TextureCache::ImagePageBits;
                for (auto page = change_address >> TextureCache::ImagePageBits; page <= last; page++) {
                    m_template_page_epochs[page & (TemplatePageBuckets - 1)] = change;
                }
            });
		if (known) {
			m_template_pages_epoch = change;
		} else {
			m_template_pages_epoch = set_epoch;
			m_template_pages_floor = set_epoch;
		}
	}
	uint64_t   epoch = m_template_pages_floor;
	const auto last  = (address + std::max<uint64_t>(size, 1) - 1) >> TextureCache::ImagePageBits;
	for (auto page = address >> TextureCache::ImagePageBits; page <= last; page++) {
		epoch = std::max(epoch, m_template_page_epochs[page & (TemplatePageBuckets - 1)]);
	}
	return epoch;
}

bool RenderExecutor::CheckTemplateImages(PreparedBindings& prepared) {
	auto&      stage         = *const_cast<DrawTemplateStage*>(prepared.template_stage);
	auto&      texture_cache = m_context.GetTextureCache();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	const auto tick          = texture_cache.m_gc_tick;
	const bool touch         = stage.touched_tick != tick;
	const bool set_moved     = stage.image_set_epoch != set_epoch;
	bool       changed       = false;
	ShaderRecompiler::IR::ImageResource skipping;
	for (auto mask = prepared.template_images; mask != 0; mask &= mask - 1) {
		const auto  i      = static_cast<uint32_t>(std::countr_zero(mask));
		const auto& source = stage.images[i];
		bool current = texture_cache.ImageVersion(source.image_id) == stage.image_versions[i];
		if (current && set_moved) {
			const auto& range = source.desc.info.data;
			current           = TemplateRangeEpoch(range.address, range.size) <= stage.image_set_epoch;
		}
		if (!current) {
			const auto& program  = prepared.runtime->module->info;
			const auto& snapshot = *prepared.runtime->resources;
			const Common::HackNotice::ScopedShader shader_scope(program.shader_hash);
			prepared.template_images &= ~(uint64_t {1} << i);
			prepared.images[i] = ResolveTexture(BankedImageView(program.info.images[i], snapshot, skipping), snapshot.images[i]);
			BindImage(prepared.images[i].image_id, false);
			changed = true;
			continue;
		}
		if (touch) {
			auto& image              = texture_cache.GetImage(source.image_id);
			image.tick_accessed_last = tick;
			texture_cache.TouchImage(image);
		}
	}
	if (changed) {
		return false;
	}
	stage.image_set_epoch = set_epoch;
	stage.touched_tick    = tick;
	return true;
}

void RenderExecutor::StoreDrawTemplate(uint64_t key, std::span<PreparedBindings* const> stages) {
	if (stages.size() > std::tuple_size_v<decltype(DrawTemplate::stages)>) {
		return;
	}
	if (m_draw_templates == nullptr) {
		m_draw_templates = std::make_unique<DrawTemplateTable>();
	}
	auto& texture_cache = m_context.GetTextureCache();
	auto& stored        = m_draw_templates->Insert(key);
	stored.stage_count  = 0;
	stored.refused_tick = 0;
	stored.commit_valid = false;
	for (const auto* prepared: stages) {
		const auto& snapshot  = *prepared->runtime->resources;
		auto&       stage     = stored.stages[stored.stage_count++];
		stage.program         = &prepared->runtime->module->info;
		stage.image_values    = snapshot.images;
		stage.sampler_values  = snapshot.samplers;
		stage.samplers        = prepared->samplers;
		stage.image_set_epoch = texture_cache.ImageSetEpoch();
		stage.touched_tick    = texture_cache.m_gc_tick;
		stage.images.resize(prepared->images.size());
		stage.image_versions.resize(prepared->images.size());
		for (size_t i = 0; i < prepared->images.size(); i++) {
			const auto& binding = prepared->images[i];
			auto&       copy    = stage.images[i];
			copy.image_id       = binding.image_id;
			copy.image_serial   = binding.image_serial;
			copy.image_view     = binding.image_view;
			const bool held = prepared->template_stage != nullptr && i < 64u &&
			                  ((prepared->template_images >> i) & 1u) != 0;
			if (!held) {
				copy.desc = binding.desc;
			} else if (const auto& source = prepared->template_stage->images[i]; &source != &copy) {
				copy.desc = source.desc;
			}
			copy.layout         = binding.layout;
			copy.mip_views.clear();
			copy.lookup             = nullptr;
			copy.reused             = false;
			stage.image_versions[i] = 0;
			if (!binding.image_id) {
				continue;
			}
			const auto* image = binding.TableImage().Get(texture_cache.m_slot_images);
			if (image == nullptr || !image->registered || image->version == nullptr ||
			    image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->binding.shader_write ||
			    (image->info.IsDepth() && ReadsStencilPlane(*image, copy.desc)) ||
			    image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    binding.image_view == nullptr ||
			    binding.desc.type != TextureCache::BindingType::Texture ||
			    !ImageReadReady(*image, copy)) {
				stored.stage_count  = 0;
				stored.refused_tick = texture_cache.m_gc_tick;
				return;
			}
			stage.image_versions[i] = texture_cache.ImageVersion(binding.image_id);
		}
	}
}

bool RenderExecutor::TemplateCommitsSupported() {
	static const bool supported = VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdPushDescriptorSetWithTemplateKHR != nullptr &&
	                              VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateDescriptorUpdateTemplate != nullptr &&
	                              VULKAN_HPP_DEFAULT_DISPATCHER.vkUpdateDescriptorSetWithTemplate != nullptr;
	return supported;
}

bool RenderExecutor::StageTemplateCommit(const PipelineCache::Pipeline& pipeline, const DescriptorSetTarget& target) {
	EXIT_IF(m_commit_staged_count == m_commit_staged.size());
	auto& staged = m_commit_staged[m_commit_staged_count];
	staged.data.clear();
	staged.slots.clear();
	std::vector<vk::DescriptorUpdateTemplateEntry> entries;
	entries.reserve(m_descriptor_writes.size());
	for (size_t i = 0; i < m_descriptor_writes.size(); i++) {
		const auto& write = m_descriptor_writes[i];
		const auto  stage = m_commit_capture_kinds[i].first;
		const auto  kind  = m_commit_capture_kinds[i].second;
		const bool  image = write.pImageInfo != nullptr;
		if (write.pTexelBufferView != nullptr || image == (write.pBufferInfo != nullptr) ||
		    write.descriptorCount == 0 || write.descriptorCount > UINT16_MAX) {
			return false;
		}
		const size_t stride = image ? sizeof(vk::DescriptorImageInfo) : sizeof(vk::DescriptorBufferInfo);
		const size_t offset = (staged.data.size() + 7u) & ~size_t {7};
		const size_t bytes  = stride * write.descriptorCount;
		staged.data.resize(offset + bytes);
		std::memcpy(staged.data.data() + offset,
		            image ? static_cast<const void*>(write.pImageInfo) : static_cast<const void*>(write.pBufferInfo),
		            bytes);
		entries.push_back({write.dstBinding, write.dstArrayElement, write.descriptorCount, write.descriptorType,
		                   offset, stride});
		if (!image) {
			staged.slots.push_back({stage, kind, static_cast<uint16_t>(write.descriptorCount),
			                        static_cast<uint32_t>(offset)});
		}
	}
	const std::array<uint64_t, 3> owner {reinterpret_cast<uint64_t>(static_cast<VkPipelineLayout>(pipeline.pipeline_layout)),
	                                     target.index, target.push ? 1u : 0u};
	uint64_t hash = XXH3_64bits(entries.data(), entries.size() * sizeof(vk::DescriptorUpdateTemplateEntry));
	hash          = XXH3_64bits_withSeed(owner.data(), sizeof(owner), hash);
	auto& update_template = m_commit_templates[hash];
	if (!update_template) {
		vk::DescriptorUpdateTemplateCreateInfo create {};
		create.descriptorUpdateEntryCount = static_cast<uint32_t>(entries.size());
		create.pDescriptorUpdateEntries   = entries.data();
		create.templateType               = target.push ? vk::DescriptorUpdateTemplateType::ePushDescriptors
		                                                : vk::DescriptorUpdateTemplateType::eDescriptorSet;
		create.descriptorSetLayout        = target.layout;
		create.pipelineBindPoint          = vk::PipelineBindPoint::eGraphics;
		create.pipelineLayout             = pipeline.pipeline_layout;
		create.set                        = target.index;
		if (m_context.GetGraphics().device.createDescriptorUpdateTemplate(&create, nullptr, &update_template) !=
		    vk::Result::eSuccess) {
			update_template = nullptr;
			return false;
		}
	}
	staged.index           = target.index;
	staged.push            = target.push;
	staged.layout          = target.layout;
	staged.update_template = update_template;
	m_commit_staged_count++;
	return true;
}

void RenderExecutor::CommitTemplateBindings(CommandBuffer& buffer, const PipelineCache::Pipeline& pipeline,
                                            std::span<PreparedBindings* const> stages, const DrawTemplate& found) {
	KYTY_FRAME_STAGE(Commit);
	auto                           vk_buffer = buffer.Handle();
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: stages) {
		const auto& program = prepared->runtime->module->info;
		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data, push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}
	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(push_data),
		                        push_data.dwords.data());
	}
	for (uint32_t commit_index = 0; commit_index < found.commit_count; commit_index++) {
		const auto& commit = found.commits[commit_index];
		m_commit_data.resize(commit.data.size());
		std::memcpy(m_commit_data.data(), commit.data.data(), commit.data.size());
		for (const auto& slot: commit.slots) {
			const auto& descriptors = *stages[slot.stage];
			auto*       views       = m_commit_data.data() + slot.offset;
			const auto  put         = [&](const vk::DescriptorBufferInfo* source, size_t count) {
				EXIT_IF(count != slot.count);
				std::memcpy(views, source, sizeof(vk::DescriptorBufferInfo) * count);
			};
			switch (static_cast<BindingKind>(slot.kind)) {
				case BindingKind::Buffers: put(descriptors.buffers.data(), descriptors.buffers.size()); break;
				case BindingKind::UniformBuffers:
					put(descriptors.uniform_buffers.data(), descriptors.uniform_buffers.size());
					break;
				case BindingKind::FaultBuffer: {
					auto&       cache = m_context.GetBufferCache();
					const auto* fault = cache.GetFaultBuffer();
					const vk::DescriptorBufferInfo view {fault->Handle(), 0, fault->Size()};
					put(&view, 1);
					break;
				}
				case BindingKind::MipStats: {
					const auto&                    counters = m_context.GetLodStats().CounterBuffer();
					const vk::DescriptorBufferInfo view {counters.Handle(), 0, counters.Size()};
					put(&view, 1);
					break;
				}
				case BindingKind::FlattenedSrt: put(&descriptors.flattened_srt, 1); break;
				case BindingKind::ShaderData: put(&descriptors.shader_data_buffer, 1); break;
				case BindingKind::SharedMemory: put(&descriptors.shared_memory, 1); break;
				case BindingKind::Gds: put(&descriptors.gds, 1); break;
				default: EXIT("invalid template commit binding kind %u\n", static_cast<uint32_t>(slot.kind));
			}
		}
		KYTY_FRAME_STAGE(DescriptorWrites);
		Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten, commit.slots.size());
		if (commit.push) {
			vk_buffer.pushDescriptorSetWithTemplateKHR(commit.update_template, pipeline.pipeline_layout, commit.index,
			                                           m_commit_data.data(), m_commit_data.size());
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(commit.layout);
			vk_buffer.updateWithTemplateAndBindDescriptorSet(m_context.GetGraphics().device, commit.update_template,
			                                                 vk::PipelineBindPoint::eGraphics, pipeline.pipeline_layout,
			                                                 commit.index, set, m_commit_data.data(),
			                                                 m_commit_data.size());
		}
	}
}

[[gnu::noinline]] static bool NullBufferNoticed(uint64_t shader_hash) noexcept {
	return !Common::HackNotice::Report("V# outside guest memory bound as a null buffer",
	                                   "RenderExecutor::FindBuffers", shader_hash, 0);
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	for (const auto* stage: stages) {
		if (!stage->runtime->module->info.info.indexed_buffer_reads.empty()) {
			m_context.CacheIndexedBufferReads(*stage->runtime);
		}
	}
	for (auto* stage: stages) {
		auto&       prepared = *stage;
		const auto& program  = prepared.runtime->module->info;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
			const auto& metadata = program.info.buffers[resource];
			if (metadata.descriptor_index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[metadata.descriptor_index];
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			const auto address = descriptor.Base48();
			auto size = descriptor.GetSize();
			if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 &&
			    !metadata.scalar) {
				size = std::max(size, uint64_t {metadata.max_byte_extent});
			}
			if (address == 0 || size == 0) {
				source = {};
				continue;
			}
			const bool     unbounded     = descriptor.NumRecords() == UINT32_MAX;
			const uint64_t declared_size = size;
			const bool     oversized     = unbounded || size >= (uint64_t {1} << 30u);
			if (unbounded) {
				if (program.info.buffers[resource].written) {
					for (const auto* reader: stages) {
						const bool own_compute_reads =
						    reader == stage && program.stage == ShaderType::Compute;
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size && !own_compute_reads) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
				const auto& graphics = m_context.GetGraphics();
				const auto  limit =
				    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
				    (graphics.StorageMinAlignment() - 1);
				size = std::min(std::min(size, uint64_t {256} * 1024 * 1024), limit);
			}
			if (address < BufferCache::CACHING_PAGESIZE || oversized ||
			    !GuestRange {address, size}.Valid()) {
#if defined(ANYPS5_KYTY)
				if (address < TRACKER_PAGE_SIZE || !GuestRange {address, 1}.Valid() ||
				    !Libs::LibKernel::Memory::IsFullyMapped(address, 1)) {
					if (!NullBufferNoticed(program.shader_hash)) {
						::Log::WriteToConsoleAndLog(fmt::format(
						    "Buffer: a V# whose base is outside guest memory is bound as a null buffer "
						    "(shader 0x{:016x}, resource {}, base 0x{:016x}, size 0x{:x}, "
						    "V# {:08x} {:08x} {:08x} {:08x})\n",
						    program.shader_hash, resource, address, size, descriptor.fields[0],
						    descriptor.fields[1], descriptor.fields[2], descriptor.fields[3]));
					}
					source = {};
					continue;
				}
#endif
				if (address < TRACKER_PAGE_SIZE || !GuestRange {address, 1}.Valid()) {
					source = {};
					continue;
				}
				if (oversized && !unbounded) {
					const auto& graphics = m_context.GetGraphics();
					const auto  limit =
					    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
					    (graphics.StorageMinAlignment() - 1);
					if (declared_size > limit) {
						size = std::min(std::min(size, uint64_t {256} * 1024 * 1024), limit);
					} else {
						size = std::min(size, limit);
					}
				}
				const uint64_t aperture_end = address < GuestLowerEnd ? GuestLowerEnd : GuestExtendedEnd;
				if (size > aperture_end - address) {
					size = aperture_end - address;
				}
				size = Libs::LibKernel::Memory::ClampRangeSize(address, size);
				if (size == 0 || !GuestRange {address, size}.Valid()) {
					source = {};
					continue;
				}
			}
			if (program.stage == ShaderType::Compute && program.info.uses_dma) {
				const auto* mirror = m_context.GetBufferCache().GetGuestMirror();
				if (mirror->Holds(address, size) && !mirror->Requested(address, size)) {
					m_context.GetBufferCache().RequestDeviceRange(address, size);
				}
			}
			source = {address, size};
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared, uint64_t invocations_x,
                                   const ShaderRecompiler::IR::BufferReachDispatch* dispatch) {
	KYTY_PROFILER_FUNCTION();
	KYTY_FRAME_STAGE(BindBuffers);
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	prepared.uniform_buffers.resize(
	    layout.descriptor_counts[static_cast<size_t>(BindingKind::UniformBuffers)]);
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.begin() + layout.ClipPlaneDword(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	auto&       cache            = m_context.GetBufferCache();
	auto&       queries          = m_context.GetOcclusionQueries();
	const auto  cur_frame        = m_context.GetCommandScheduler().CurrentTick();
	const auto  cur_mapping      = m_context.MappingEpoch();
	const auto  cur_backing      = LibKernel::Memory::BackingEpoch();
	const auto  cur_registration = cache.RegistrationEpoch();
	const auto  stream_handle    = cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
	if (cur_frame != m_compute_buffer_view_frame || cur_mapping != m_compute_buffer_view_mapping ||
	    cur_backing != m_compute_buffer_view_backing ||
	    cur_registration != m_compute_buffer_view_registration) {
		if (++m_compute_buffer_view_gen == 0u) {
			*m_compute_buffer_views   = {};
			m_compute_buffer_view_way = {};
			m_compute_buffer_view_gen = 1u;
		}
		m_compute_buffer_view_frame        = cur_frame;
		m_compute_buffer_view_mapping      = cur_mapping;
		m_compute_buffer_view_backing      = cur_backing;
		m_compute_buffer_view_registration = cur_registration;
	}
	auto&       mirror                 = *cache.GetGuestMirror();
	bool        mirror_healthy         = !mirror.HasSpoiled() && mirror.Starved() == 0;
	uint64_t    global_cpu_dirty_epoch = RegionManager::CpuDirtyEpoch();
	const bool  need_materialize       = cache.HasPendingLabelsOrReplayedWrites();
	for (size_t i = 0; i < program.info.buffers.size(); ++i) {
		const auto& resource = program.info.buffers[i];
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		uint32_t buffer_offset = 0;
		const auto& source = prepared.buffer_sources[index];
		const uint32_t flags = (resource.uniform_index != UINT32_MAX ? 1u : 0u) |
		                       (resource.formatted ? 2u : 0u);
		const bool     share = m_draw_buffer_views_on && !resource.written && source.address != 0 && source.size != 0;
		const DrawStreamRead* streamed = nullptr;
		if (m_draw_stream_read_count != 0 && !resource.written && (flags & 2u) == 0) {
			for (uint32_t i = 0; i < m_draw_stream_read_count; i++) {
				const auto& read = m_draw_stream_reads[i];
				if (read.address == source.address && read.size == source.size && read.offset != UINT64_MAX) {
					streamed = &read;
					break;
				}
			}
		}
		const DrawBufferView* shared = nullptr;
		if (share && streamed == nullptr) {
			for (uint32_t i = 0; i < m_draw_buffer_view_count; i++) {
				const auto& view = m_draw_buffer_views[i];
				if (view.address == source.address && view.size == source.size && view.flags == flags) {
					shared = &view;
					break;
				}
			}
		}
		if (streamed != nullptr) {
			prepared.buffers[index] = StreamedStorageBuffer(m_context, streamed->offset, source.size, resource, buffer_offset);
		} else if (shared != nullptr) {
			prepared.buffers[index] = shared->view;
			buffer_offset           = shared->offset;
		} else {
			std::optional<GuestRange> reach;
			if (dispatch != nullptr) {
				reach = BufferReachRange(program, i, snapshot, source, *dispatch);
				if (reach && source.size >= BufferReachNotice) NoteBufferReach(program, i, source, *reach);
			}
			const uint64_t reach_addr = reach ? reach->address : 0u;
			const uint64_t reach_size = reach ? reach->size : 0u;
			const uint64_t lookup_addr = reach ? reach_addr : source.address;
			const uint64_t lookup_size = reach ? reach_size : source.size;
			const bool     use_ro_cache = !resource.written && !resource.formatted &&
			                              resource.proven_writes.empty() && source.address != 0 &&
			                              source.size != 0 &&
			                              GuestRange {lookup_addr, lookup_size}.Valid() &&
			                              !queries.MayPrepareRead(source.address, source.size);
			ComputeBufferView* compute_hit = nullptr;
			size_t             compute_set = 0;
			if (use_ro_cache) {
				const uint64_t hash =
				    (source.address >> 4) ^ (source.size >> 4) ^ (reach_addr >> 4) ^ (uint64_t {flags} * 0x9e3779b97f4a7c15ull);
				compute_set = static_cast<size_t>(((hash * 0x9e3779b97f4a7c15ull) >> 54) & (ComputeBufferViewSets - 1));
				if (mirror_healthy) {
					for (auto& entry: (*m_compute_buffer_views)[compute_set]) {
						if (entry.generation == m_compute_buffer_view_gen &&
						    entry.address == source.address && entry.size == source.size &&
						    entry.reach_address == reach_addr && entry.reach_size == reach_size &&
						    entry.flags == flags) {
							if (need_materialize) {
								cache.MaterializeWaitLabels(lookup_addr, lookup_size);
								global_cpu_dirty_epoch = RegionManager::CpuDirtyEpoch();
							}
							if (entry.global_cpu_epoch == global_cpu_dirty_epoch) {
								compute_hit = &entry;
							} else if (!cache.IsRegionCpuDirty(lookup_addr, lookup_size) &&
							           cache.CpuDirtyEpoch(lookup_addr, lookup_size) == entry.cpu_epoch) {
								entry.global_cpu_epoch = global_cpu_dirty_epoch;
								compute_hit            = &entry;
							}
							break;
						}
					}
				}
			}
			if (compute_hit != nullptr) {
				prepared.buffers[index] = compute_hit->view;
				buffer_offset           = compute_hit->offset;
				if (share && !reach && m_draw_buffer_view_count < m_draw_buffer_views.size()) {
					m_draw_buffer_views[m_draw_buffer_view_count++] = {source.address, source.size, flags, buffer_offset,
					                                                   prepared.buffers[index]};
				}
			} else {
				bool use_proven_writes = !resource.proven_writes.empty();
				if (use_proven_writes && (resource.packed_stride & ShaderRecompiler::IR::RuntimeBufferAddressing) != 0u) {
					const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[i]);
					use_proven_writes = !descriptor.AddTid() &&
					                    (descriptor.Stride() == 0u || !descriptor.SwizzleEnabled()) &&
					                    descriptor.OutOfBounds() != 0u;
				}
				prepared.buffers[index] = NativeStorageBuffer(m_context, source, resource, buffer_offset, invocations_x,
				                                             use_proven_writes, reach);
				mirror_healthy         = !mirror.HasSpoiled() && mirror.Starved() == 0;
				global_cpu_dirty_epoch = RegionManager::CpuDirtyEpoch();
				if (use_ro_cache && mirror_healthy && prepared.buffers[index].buffer != nullptr &&
				    prepared.buffers[index].buffer != stream_handle &&
				    !cache.IsRegionCpuDirty(lookup_addr, lookup_size)) {
					auto&   set = (*m_compute_buffer_views)[compute_set];
					uint8_t way = m_compute_buffer_view_way[compute_set] & 3u;
					bool    matched = false;
					for (uint8_t w = 0; w < 4u; ++w) {
						if (set[w].generation == m_compute_buffer_view_gen &&
						    set[w].address == source.address && set[w].size == source.size &&
						    set[w].reach_address == reach_addr && set[w].reach_size == reach_size &&
						    set[w].flags == flags) {
							way     = w;
							matched = true;
							break;
						}
					}
					if (!matched) {
						m_compute_buffer_view_way[compute_set] = static_cast<uint8_t>((way + 1u) & 3u);
					}
					set[way] = {
					    .address          = source.address,
					    .size             = source.size,
					    .reach_address    = reach_addr,
					    .reach_size       = reach_size,
					    .global_cpu_epoch = global_cpu_dirty_epoch,
					    .cpu_epoch        = cache.CpuDirtyEpoch(lookup_addr, lookup_size),
					    .generation       = m_compute_buffer_view_gen,
					    .flags            = flags,
					    .offset           = buffer_offset,
					    .view             = prepared.buffers[index],
					};
				}
				if (share && !reach && m_draw_buffer_view_count < m_draw_buffer_views.size()) {
					m_draw_buffer_views[m_draw_buffer_view_count++] = {source.address, source.size, flags, buffer_offset,
					                                                   prepared.buffers[index]};
				}
			}
		}
		pack_memory_offset(index, buffer_offset);
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
		if (resource.uniform_index != UINT32_MAX) {
			auto view = prepared.buffers[index];
			if (view.buffer != nullptr) {
				view.range = std::min(
				    std::min<vk::DeviceSize>(view.range, ShaderRecompiler::IR::UniformBufferBytes),
				    vk::DeviceSize {m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxUniformBufferRange});
			}
			prepared.uniform_buffers[resource.uniform_index] = view;
		}
	}
	EXIT_IF(!ShaderRecompiler::IR::WriteSnapshotWords(layout, program.info.buffers, snapshot, prepared.shader_data));
	if (Common::FrameProfile::FailureRecording()) [[unlikely]] NoteBufferFormatDefects(*prepared.runtime->module, snapshot);
	for (uint32_t i = 0; i < layout.mip_stats_count; i++) {
		const auto& resource = program.info.images[i];
		const auto& value    = snapshot.images[i];
		prepared.shader_data[layout.MipStatsDword() + i] =
		    !resource.heap && resource.table_capacity == 0u && value.dword_count >= 8u
		        ? LodStatsReport::ImageField(value.dwords.data())
		        : LodStatsReport::NoCounterFlag;
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt       = NativeUpload(m_context, snapshot.flattened_srt);
		if (layout.flattened_srt_uniform) {
			prepared.flattened_srt.range = std::min<vk::DeviceSize>(
			    prepared.flattened_srt.range,
			    m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxUniformBufferRange);
		}
		prepared.flattened_srt_known = snapshot.gpu_flat_loads.empty();
		if (!snapshot.gpu_flat_loads.empty()) {
			CopyGpuFlatLoads(m_context, prepared.flattened_srt, snapshot.gpu_flat_loads,
			                 ShaderPipelineStages(NativeShaderStage(program.stage)));
			snapshot.gpu_flat_loads.clear();
		}
		if (layout.flattened_srt_uniform_index != UINT32_MAX) {
			auto view  = prepared.flattened_srt;
			view.range = std::min(
			    std::min<vk::DeviceSize>(view.range, ShaderRecompiler::IR::UniformBufferBytes),
			    vk::DeviceSize {m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxUniformBufferRange});
			prepared.uniform_buffers[layout.flattened_srt_uniform_index] = view;
		}
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::CompleteShaderData(PreparedBindings& prepared, std::span<const uint32_t> clip_planes,
                                        std::span<const uint32_t> draw_words) {
	const auto& layout = prepared.runtime->module->info.bindings;
	if (layout.clip_plane_dwords == 0 && layout.draw_word_count == 0) return;
	EXIT_IF(layout.clip_plane_dwords > clip_planes.size() || layout.draw_word_count > draw_words.size());
	std::copy_n(clip_planes.begin(), layout.clip_plane_dwords, prepared.shader_data.begin() + layout.ClipPlaneDword());
	std::copy_n(draw_words.begin(), layout.draw_word_count, prepared.shader_data.begin() + layout.DrawWordDword());
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	KYTY_FRAME_STAGE(BindImages);
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	const Common::HackNotice::ScopedShader shader_scope(program.shader_hash);
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	const auto stale = [&](const TextureBinding& binding) {
		return TableTextureStale(binding, binding.TableImage().Get(texture_cache.m_slot_images));
	};
	std::vector<uint8_t> stale_tables(prepared.table_images.size());
	const auto check_range = [&](size_t first, size_t last) {
		for (size_t k = first; k < last; ++k) {
			stale_tables[k] = stale(*prepared.table_images[k]);
		}
	};
	if (stale_tables.size() < 8192 || stale_tables.size() > UINT32_MAX) {
		check_range(0, stale_tables.size());
	} else {
		GetExecHelpers().ParallelFor(static_cast<uint32_t>(stale_tables.size()), 1024,
		                            [&](uint32_t first, uint32_t last) { check_range(first, last); });
	}
	ShaderRecompiler::IR::ImageResource skipping;
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto* old_image = images[i].TableImage().Get(texture_cache.m_slot_images);
		if (old_image == nullptr || !old_image->registered || old_image->binding.needs_rebind) {
			if (old_image != nullptr) {
				old_image->binding = {};
			}
			images[i] = ResolveTexture(BankedImageView(program.info.images[i], snapshot, skipping), snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
			if (!images[i].image_id) continue;
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		binding.bank_mip_views = false;
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			const auto levels = binding.desc.view_info.level_count;
			binding.bank_mip_views = resource.mip_count == ShaderRecompiler::IR::ImageBankMipViews;
			EXIT_IF(resource.mip_count == 0u || levels == 0u || levels > resource.mip_count ||
			        (levels != resource.mip_count && !binding.bank_mip_views));
			binding.mip_views.reserve(levels);
			for (uint32_t mip = 0; mip < levels; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else if (!binding.reused) {
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
		}
		auto&      image   = texture_cache.GetImage(binding.image_id);
		if (binding.lookup != nullptr && !binding.reused) {
			auto& found           = binding.lookup->found;
			found.image           = binding.TableImage();
			found.desc            = binding.desc;
			found.view            = binding.image_view;
			found.image_set_epoch = texture_cache.ImageSetEpoch();
			found.state           = ImageLookupState::Of(binding.image_id, image);
			found.revision        = ++m_texture_lookup_revision;
			found.valid           = true;
			binding.copied_from     = binding.lookup;
			binding.copied_revision = found.revision;
		}
		binding.lookup = nullptr;
		binding.reused = false;
	}
	if (program.bindings.UsesRuntimeTables()) {
		(void)LayoutRuntimeTableRanges(program, snapshot);
		PrepareRuntimeTables(program, snapshot, m_table_prepare_stamp, prepared);
	}
	const auto tick = m_context.GetTextureCache().m_gc_tick;
	EXIT_IF(prepared.table_sources.size() != prepared.table_images.size());
	const auto element_changed = [&](uint32_t slot) { BumpTableElementVersion(slot); };
	const auto rebind_table = [&](TextureBinding& texture, const PreparedBindings::TableImageSource& source, bool was_stale) {
		auto& view = *source.view;
		if (was_stale || stale(texture)) {
			if (auto* old_image = texture.TableImage().Get(texture_cache.m_slot_images)) {
				old_image->binding = {};
			}
			texture = ResolveTableTexture(program.info.images.at(source.root), *source.descriptor);
			BindImage(texture.image_id, false);
			view.valid = false;
			element_changed(source.version);
		}
		if (!texture.image_id) {
			view.valid = false;
			return;
		}
		if (auto* image = texture.TableImage().Get(texture_cache.m_slot_images);
		    image != nullptr && TableViewCurrent(texture_cache, *image, texture, view)) {
			image->tick_accessed_last = tick;
			texture_cache.TouchImage(*image);
			return;
		}
		texture.image_view = texture_cache.FindTexture(texture.image_id, texture.desc);
		auto& image        = texture_cache.GetImage(texture.image_id);
		view.state = ImageLookupState::Of(texture.image_id, image);
		view.valid = TableViewKeepable(view.state, image);
		element_changed(source.version);
	};
	for (size_t k = 0; k < prepared.table_images.size(); k++) {
		rebind_table(*prepared.table_images[k], prepared.table_sources[k], stale_tables[k] != 0u);
	}
	EXIT_IF(prepared.runtime_table_sources.size() != prepared.runtime_table_images.size());
	for (size_t k = 0; k < prepared.runtime_table_images.size(); k++) {
		rebind_table(*prepared.runtime_table_images[k], prepared.runtime_table_sources[k], false);
	}
	if (prepared.tables_reused) {
		RebindReusedTables(prepared);
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             std::span<RenderColorInfo> colors) {
	bool                                     dma_write = false;
	std::array<const ShaderStageRuntime*, 4> dma_stages {};
	uint32_t                                 dma_stage_count = 0;
	bool                                     uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		if (stage->runtime->module->info.info.uses_dma) {
			m_context.CacheDmaBases(*stage->runtime);
			dma_write |= stage->runtime->module->info.has_address_writes;
			EXIT_IF(dma_stage_count == dma_stages.size());
			dma_stages[dma_stage_count++] = stage->runtime;
		}
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (dma_stage_count != 0) {
		m_context.PrepareShaderBda(std::span {dma_stages.data(), dma_stage_count}, dma_write);
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	std::array<bool, 4> rebind {};
	EXIT_IF(stages.size() > rebind.size());
	for (bool settled = false; !settled;) {
		settled = true;
		for (size_t i = 0; i < stages.size(); i++) {
			if (stages[i]->template_stage != nullptr && !CheckTemplateImages(*stages[i])) {
				rebind[i] = true;
				settled   = false;
			}
		}
	}
	for (size_t i = 0; i < stages.size(); i++) {
		auto& stage = *stages[i];
		if (rebind[i]) {
			const auto& source = *stage.template_stage;
			for (auto mask = stage.template_images; mask != 0; mask &= mask - 1) {
				const auto index = std::countr_zero(mask);
				stage.images[index].desc = source.images[index].desc;
			}
			stage.template_stage = nullptr;
		}
		if (stage.template_stage == nullptr) {
			RebindImages(stage);
		}
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: colors) {
		EXIT_IF(!target.image_id);
		const auto old_image = target.TableImage().Get(cache.m_slot_images);
		if (old_image == nullptr || !old_image->registered ||
		    old_image->binding.needs_rebind) {
			if (old_image != nullptr) {
				old_image->binding = {};
			}
			InvalidateRenderTargetMemo();
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			target.image_serial = BindRenderTarget(target.image_id).serial;
		}
	}
	if (DrawBuffersEnabled()) {
		StreamDrawReads(stages);
	}
	m_draw_buffer_view_count = 0;
	m_draw_buffer_views_on   = DrawStateTemplatesEnabled();
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
	m_draw_buffer_views_on   = false;
	m_draw_stream_read_count = 0;
}

void RenderExecutor::StreamDrawReads(std::span<PreparedBindings* const> stages) {
	constexpr uint64_t MaxRange = 16384;
	constexpr uint64_t MaxGap   = 4096;
	constexpr uint64_t MaxSpan  = 65536;
	m_draw_stream_read_count    = 0;
	std::array<std::pair<uint64_t, uint64_t>, 8> written {};
	uint32_t                                     written_count = 0;
	auto&                                        queries       = m_context.GetOcclusionQueries();
	auto&                                        cache         = m_context.GetBufferCache();
	for (const auto* stage: stages) {
		const auto& program = stage->runtime->module->info;
		for (const auto& resource: program.info.buffers) {
			if (resource.descriptor_index == UINT32_MAX) continue;
			const auto& source = stage->buffer_sources[resource.descriptor_index];
			if (source.address == 0 || source.size == 0) continue;
			if (resource.written) {
				if (written_count == written.size()) {
					m_draw_stream_read_count = 0;
					return;
				}
				written[written_count++] = {source.address, source.address + source.size};
				continue;
			}
			if (source.size > MaxRange || m_draw_stream_read_count == m_draw_stream_reads.size() ||
			    resource.formatted ||
			    queries.MayPrepareRead(source.address, source.size) ||
			    !cache.IsRegionCpuModified(source.address, source.size)) {
				continue;
			}
			const auto same = [&](const DrawStreamRead& read) {
				return read.address == source.address && read.size == source.size;
			};
			if (std::none_of(m_draw_stream_reads.begin(), m_draw_stream_reads.begin() + m_draw_stream_read_count, same)) {
				m_draw_stream_reads[m_draw_stream_read_count++] = {source.address, source.size, UINT64_MAX};
			}
		}
	}
	uint32_t copied = 0;
	uint32_t count  = 0;
	for (uint32_t i = 0; i < m_draw_stream_read_count; i++) {
		auto       read     = m_draw_stream_reads[i];
		const bool overlaps = std::any_of(written.begin(), written.begin() + written_count, [&](const auto& range) {
			return read.address < range.second && range.first < read.address + read.size;
		});
		if (overlaps) continue;
		if (const auto offset = cache.FindStreamCopy(read.address, read.size)) {
			read.offset                   = *offset;
			m_draw_stream_reads[count++]  = m_draw_stream_reads[copied];
			m_draw_stream_reads[copied++] = read;
		} else {
			m_draw_stream_reads[count++] = read;
		}
	}
	std::sort(m_draw_stream_reads.begin() + copied, m_draw_stream_reads.begin() + count,
	          [](const DrawStreamRead& a, const DrawStreamRead& b) { return a.address < b.address; });
	m_draw_stream_read_count = count;
	for (uint32_t first = copied; first < count;) {
		uint64_t begin = m_draw_stream_reads[first].address;
		uint64_t end   = begin + m_draw_stream_reads[first].size;
		uint32_t last  = first + 1;
		for (; last < count; last++) {
			const auto& read = m_draw_stream_reads[last];
			const auto  next = std::max(end, read.address + read.size);
			if (read.address > end + MaxGap || next - begin > MaxSpan) break;
			end = next;
		}
		if (const auto offset = cache.StreamGuestRange(begin, end - begin)) {
			for (uint32_t i = first; i < last; i++) {
				m_draw_stream_reads[i].offset = *offset + (m_draw_stream_reads[i].address - begin);
				cache.NoteStreamCopy(m_draw_stream_reads[i].address, m_draw_stream_reads[i].size,
				                     m_draw_stream_reads[i].offset);
			}
		}
		first = last;
	}
}

void RenderExecutor::ReclaimIdleRingBytes(const TableBindingState* current_state, uint64_t current_signature,
                                          uint64_t current_placement, size_t target_bytes) {
	auto&        semaphore   = m_context.GetCommandScheduler().GetMasterSemaphore();
	auto&        heap        = m_context.GetDescriptorHeap();
	size_t       freed_total = 0;
	const size_t goal        = std::max(target_bytes, size_t {32} << 20u);
	semaphore.Refresh();
	for (int pass = 0; pass < 2; ++pass) {
		if (pass == 1 && freed_total >= target_bytes) {
			break;
		}
		while (freed_total < goal) {
			TableBindingState* best_state   = nullptr;
			size_t             best_idx     = 0;
			uint64_t           best_prepare = UINT64_MAX;
			for (auto& [program, other]: m_table_states) {
				if (other.ring.empty()) {
					continue;
				}
				const bool     is_current_state = (&other == current_state);
				const uint64_t state_stale_prep =
				    m_table_prepare_stamp >= other.last_prepared ? m_table_prepare_stamp - other.last_prepared : 0u;
				if (!is_current_state && pass == 1 && state_stale_prep <= 16u) {
					continue;
				}
				for (size_t i = 0; i < other.ring.size(); ++i) {
					const auto& entry = other.ring[i];
					if (!semaphore.IsFree(entry.tick)) {
						continue;
					}
					if (is_current_state && entry.signature == current_signature &&
					    entry.placement == current_placement) {
						continue;
					}
					const uint64_t entry_stale_prep = m_table_prepare_stamp >= entry.last_used_prepare
					                                      ? m_table_prepare_stamp - entry.last_used_prepare
					                                      : 0u;
					const uint64_t stale_prep = is_current_state ? entry_stale_prep : state_stale_prep;
					if (pass == 1 && stale_prep <= 16u) {
						continue;
					}
					if (pass == 0 && stale_prep <= 128u) {
						size_t peers = 0;
						for (const auto& peer: other.ring) {
							if (peer.signature == entry.signature && peer.placement == entry.placement && ++peers > 1u) {
								break;
							}
						}
						if (peers <= 1u) {
							continue;
						}
					}
					if (best_state == nullptr || entry.last_used_prepare < best_prepare) {
						best_state   = &other;
						best_idx     = i;
						best_prepare = entry.last_used_prepare;
					}
				}
			}
			if (best_state == nullptr) {
				break;
			}
			auto&        victim      = best_state->ring[best_idx];
			const size_t freed_bytes = victim.descriptors * PersistentDescriptorBytes +
			                           victim.non_table_bytes.capacity();
			heap.ReleasePersistent(victim.set);
			best_state->ring.erase(best_state->ring.begin() + static_cast<std::ptrdiff_t>(best_idx));
			m_table_state_bytes -= std::min(m_table_state_bytes, freed_bytes);
			freed_total += freed_bytes;
		}
	}
}

RenderExecutor::TableBindingState::RingSet* RenderExecutor::AcquireTableRingSet(TableBindingState&      state,
                                                                               vk::DescriptorSetLayout layout,
                                                                               uint64_t signature, uint64_t placement,
                                                                               TableBindingState::RingOutcome* outcome) {
	const size_t budget      = TableStateBudget(m_context.GetTextureCache());
	const auto   ring_limits = [budget](size_t bytes) noexcept -> std::pair<size_t, size_t> {
		if (bytes < budget * 3 / 4) return {size_t {512}, size_t {96}};
		if (bytes < budget * 7 / 8) return {size_t {384}, size_t {64}};
		if (bytes < budget * 15 / 16) return {size_t {256}, size_t {48}};
		return {size_t {128}, size_t {24}};
	};
	auto [ring_limit, placement_limit] = ring_limits(m_table_state_bytes);
	auto&                       semaphore    = m_context.GetCommandScheduler().GetMasterSemaphore();
	auto&                       heap         = m_context.GetDescriptorHeap();
	TableBindingState::RingSet* best         = nullptr;
	size_t                      placement_count = 0;
	for (int pass = 0; pass < 2; pass++) {
		for (auto& entry: state.ring) {
			if (entry.signature == signature && entry.placement == placement) {
				if (pass == 0) {
					++placement_count;
				}
				if (semaphore.IsFree(entry.tick) && (best == nullptr || entry.version > best->version)) {
					best = &entry;
				}
			}
		}
		if (best != nullptr) {
			if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::MatchedFree;
			return best;
		}
		if (pass == 0) {
			semaphore.Refresh();
		}
	}
	const auto assign = [&](TableBindingState::RingSet& entry) {
		entry.layout            = layout;
		entry.signature         = signature;
		entry.placement         = placement;
		entry.version           = 0;
		entry.non_table_hash    = 0;
		entry.last_used_prepare = m_table_prepare_stamp;
		entry.non_table_bytes.clear();
		return &entry;
	};
	const auto commit_with_reclaim = [&](uint64_t descriptors) {
		auto set = heap.CommitPersistent(layout);
		if (set) return set;
		semaphore.Refresh();
		std::vector<TableBindingState*> candidates;
		for (auto& [key, table]: m_table_states) {
			if (&table != &state && table.last_prepared <= m_table_reset_stamp && !table.ring.empty()) {
				candidates.push_back(&table);
			}
		}
		std::ranges::sort(candidates, {}, &TableBindingState::last_prepared);
		uint64_t reclaimed = 0;
		size_t   freed     = 0;
		for (auto* table: candidates) {
			std::erase_if(table->ring, [&](const TableBindingState::RingSet& entry) {
				if (reclaimed >= descriptors || !semaphore.IsFree(entry.tick)) return false;
				heap.ReleasePersistent(entry.set);
				reclaimed += entry.descriptors;
				freed += entry.descriptors * PersistentDescriptorBytes + entry.non_table_bytes.capacity();
				return true;
			});
			if (reclaimed >= descriptors) break;
		}
		m_table_state_bytes -= std::min(m_table_state_bytes, freed);
		if (reclaimed != 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-descriptors] reclaimed {} completed fixed table descriptors before retrying {}\n",
			    reclaimed, descriptors));
			set = heap.CommitPersistent(layout);
		}
		return set;
	};
	const uint64_t layout_descriptors = heap.LayoutDescriptors(layout);
	const size_t   needed_bytes       = layout_descriptors * PersistentDescriptorBytes;
	if (m_table_state_bytes + needed_bytes >= budget * 15 / 16 &&
	    ((state.ring.size() < ring_limit && placement_count < placement_limit) || placement_count == 0u)) {
		ReclaimIdleRingBytes(&state, signature, placement, needed_bytes);
		const auto updated = ring_limits(m_table_state_bytes);
		ring_limit         = updated.first;
		placement_limit    = updated.second;
	}
	if (m_table_state_bytes + needed_bytes < budget * 15 / 16 &&
	    ((state.ring.size() < ring_limit && placement_count < placement_limit) || placement_count == 0u)) {
		const auto set = commit_with_reclaim(layout_descriptors);
		if (!set) {
			if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::TransientFallback;
			return nullptr;
		}
		auto& entry       = state.ring.emplace_back();
		entry.set         = set;
		entry.descriptors = layout_descriptors;
		m_table_state_bytes += needed_bytes;
		if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::ColdAlloc;
		return assign(entry);
	}
	TableBindingState::RingSet* same_dup   = nullptr;
	TableBindingState::RingSet* other_dup  = nullptr;
	TableBindingState::RingSet* same_sole  = nullptr;
	TableBindingState::RingSet* other_sole = nullptr;
	const auto                  pick_older = [](TableBindingState::RingSet*& slot, TableBindingState::RingSet& entry) {
		if (slot == nullptr || entry.last_used_prepare < slot->last_used_prepare ||
		    (entry.last_used_prepare == slot->last_used_prepare && entry.tick < slot->tick)) {
			slot = &entry;
		}
	};
	for (auto& entry: state.ring) {
		if (!semaphore.IsFree(entry.tick)) {
			continue;
		}
		uint32_t peers = 0;
		for (const auto& peer: state.ring) {
			if (peer.signature == entry.signature && peer.placement == entry.placement) {
				if (++peers > 1u) {
					break;
				}
			}
		}
		const bool same = entry.signature == signature;
		if (peers > 1u) {
			pick_older(same ? same_dup : other_dup, entry);
		} else {
			pick_older(same ? same_sole : other_sole, entry);
		}
	}
	auto* victim = same_dup != nullptr  ? same_dup
	             : other_dup != nullptr ? other_dup
	             : same_sole != nullptr ? same_sole
	                                    : other_sole;
	if (victim == nullptr) {
		if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::TransientFallback;
		return nullptr;
	}
	if (victim->signature == signature) {
		if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::Evicted;
		return assign(*victim);
	}
	const uint64_t old_descriptors = victim->descriptors;
	heap.ReleasePersistent(victim->set);
	m_table_state_bytes -= std::min(m_table_state_bytes, old_descriptors * PersistentDescriptorBytes);
	victim->set = commit_with_reclaim(layout_descriptors);
	if (!victim->set) {
		m_table_state_bytes -= std::min(m_table_state_bytes, victim->non_table_bytes.capacity());
		state.ring.erase(state.ring.begin() + (victim - state.ring.data()));
		if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::TransientFallback;
		return nullptr;
	}
	victim->descriptors = heap.LayoutDescriptors(layout);
	m_table_state_bytes += victim->descriptors * PersistentDescriptorBytes;
	if (outcome != nullptr) *outcome = TableBindingState::RingOutcome::Evicted;
	return assign(*victim);
}

bool RenderExecutor::ProveTableSlotsLive(const TableBindingState& state) {
	auto& texture_cache = m_context.GetTextureCache();
	EXIT_IF(state.infos.size() != state.elements.size());
	MarkLiveTableElements(
	    state.infos,
	    [&](size_t index) -> const std::vector<CachedImageView>* {
		    const auto* image = state.elements[index].pinned.Get(texture_cache.m_slot_images);
		    return image != nullptr ? &image->views : nullptr;
	    },
	    m_table_element_live);
	return MarkLiveTableSlots(state.slots, state.slot_infos, state.infos, m_table_element_live,
	                          m_table_slot_live);
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	KYTY_FRAME_STAGE(Commit);
	auto                           vk_buffer              = buffer.Handle();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}
	if (m_descriptor_images.size() < image_descriptor_count) {
		m_descriptor_images.resize(image_descriptor_count);
	}
	m_commit_capture_failed = false;
	m_commit_staged_count   = 0;
	if (!pipeline.split_sets) {
		CommitSetBindings(buffer, pipeline_bind_point, pipeline, prepared_bindings, prepared_bindings,
		                  {.index = 0, .layout = pipeline.descriptor_set_layout, .push = pipeline.uses_push_descriptors},
		                  push_data, has_push_data);
	} else {
		std::array<PreparedBindings*, 8> pre_rasterization {};
		std::array<PreparedBindings*, 8> fragment {};
		size_t                           pre_count = 0, fragment_count = 0;
		for (auto* prepared: prepared_bindings) {
			if (prepared->runtime->module->info.stage == ShaderType::Pixel) {
				EXIT_IF(fragment_count == fragment.size());
				fragment[fragment_count++] = prepared;
			} else {
				EXIT_IF(pre_count == pre_rasterization.size());
				pre_rasterization[pre_count++] = prepared;
			}
		}
		CommitSetBindings(buffer, pipeline_bind_point, pipeline, prepared_bindings,
		                  std::span(pre_rasterization).first(pre_count),
		                  {.index  = PreRasterizationDescriptorSet,
		                   .layout = pipeline.descriptor_set_layout,
		                   .push   = pipeline.uses_push_descriptors},
		                  push_data, has_push_data);
		CommitSetBindings(buffer, pipeline_bind_point, pipeline, prepared_bindings,
		                  std::span(fragment).first(fragment_count),
		                  {.index = FragmentDescriptorSet, .layout = pipeline.fragment_set_layout, .push = false},
		                  push_data, has_push_data);
	}
	if (m_commit_capture != nullptr && !m_commit_capture_failed) {
		auto& stored         = *m_commit_capture;
		stored.commit_count  = m_commit_staged_count;
		stored.commit_layout = pipeline.pipeline_layout;
		stored.commit_valid  = m_commit_staged_count != 0;
		for (uint32_t index = 0; index < m_commit_staged_count; index++) {
			std::swap(stored.commits[index], m_commit_staged[index]);
		}
	}
	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}
}

void RenderExecutor::CommitSetBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
                                       const PipelineCache::Pipeline&     pipeline,
                                       std::span<PreparedBindings* const> prepared_bindings,
                                       std::span<PreparedBindings* const> bindings, const DescriptorSetTarget& target,
                                       ShaderRecompiler::IR::PushData& push_data, bool& has_push_data) {
	auto vk_buffer = buffer.Handle();
	m_descriptor_writes.clear();
	m_descriptor_copies.clear();
	m_slot_set_writes.clear();
	m_table_fills.clear();
	m_table_writes.clear();
	const bool fill_writes = TableDescriptorWrites(m_context.GetGraphics().driver_id);
	m_commit_capture_ok = m_commit_capture != nullptr && !m_commit_capture_failed && !pipeline.uses_runtime_tables;
	m_commit_capture_kinds.clear();
	size_t image_cursor = 0;
	vk::DescriptorBufferInfo address_buffer {};
	vk::DescriptorBufferInfo                mip_stats_view;
	struct TableRange {
		TableBindingState* state;
		BindingKind        kind;
		uint32_t           binding;
		uint32_t           base;
		uint32_t           capacity;
		uint32_t           first_slot;
		bool               copied;
		uint32_t           source_base;
	};
	const auto append_coalesced_writes = [&](std::span<const uint32_t>                sorted_slots,
	                                         std::span<const TableRange>              ranges,
	                                         std::span<const vk::DescriptorImageInfo> slot_infos,
	                                         vk::DescriptorSet dst_set, bool use_source_base,
	                                         std::vector<vk::WriteDescriptorSet>& out) {
		for (size_t i = 0; i < sorted_slots.size();) {
			const uint32_t start = sorted_slots[i];
			const auto     table = std::ranges::find_if(ranges, [&](const TableRange& range) {
				return start >= range.first_slot && start - range.first_slot < range.capacity;
			});
			EXIT_IF(table == ranges.end());
			const uint32_t table_end = table->first_slot + table->capacity;
			size_t         end       = i + 1;
			while (end < sorted_slots.size() && sorted_slots[end] == start + (end - i) &&
			       sorted_slots[end] < table_end) {
				end++;
			}
			vk::WriteDescriptorSet write {};
			write.dstSet          = dst_set;
			write.dstBinding      = table->binding;
			write.dstArrayElement = (use_source_base ? table->source_base : table->base) + (start - table->first_slot);
			write.descriptorCount = static_cast<uint32_t>(end - i);
			write.descriptorType  = NativeDescriptorType(table->kind);
			write.pImageInfo      = &slot_infos[start];
			out.push_back(write);
			i = end;
		}
	};
	std::vector<TableRange> table_ranges;
	bool                    has_stream_upload = false;

	for (auto* prepared: bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		const auto  stage_index = static_cast<uint8_t>(
		    std::ranges::find(prepared_bindings, prepared) - prepared_bindings.begin());
		if (descriptors.gds.buffer != nullptr || descriptors.table_state != nullptr) {
			m_commit_capture_ok = false;
		}
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			vk_buffer.pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		struct Use {
			vk::ImageLayout layout;
			vk::AccessFlags2 access;
			std::optional<ImageSubresourceRange> range;
			bool operator==(const Use&) const = default;
		};
		Image::Barriers pending;
		std::unordered_map<vk::Image, Use> uses;
		bool counting_tables = false;
		const auto flush_images = [&] {
			if (!pending.empty()) {
				vk::DependencyInfo dependency {};
				dependency.setImageMemoryBarriers(pending);
				vk_buffer.pipelineBarrier2(dependency);
				pending.clear();
				uses.clear();
			}
		};
		const auto prepare_image = [&](Image& image, vk::ImageLayout layout, vk::AccessFlags2 access,
		                               std::optional<ImageSubresourceRange> range) {
			constexpr auto stages = vk::PipelineStageFlagBits2::eAllGraphics |
			                        vk::PipelineStageFlagBits2::eComputeShader;
			auto barriers = image.GetBarriers(layout, access, stages, range);
			if (barriers.empty()) return;
			m_runtime_stats.image_barriers += barriers.size();
			m_runtime_stats.table_barriers += counting_tables ? barriers.size() : 0u;
			const Use use {layout, access, range};
			if (const auto found = uses.find(image.backing.image); found != uses.end()) {
				if (found->second == use) return;
				flush_images();
			}
			if (pending.empty()) {
				buffer.EndRendering();
				pending = std::move(barriers);
			} else {
				pending.insert(pending.end(), barriers.begin(), barriers.end());
			}
			uses.emplace(image.backing.image, use);
		};
		const auto transit = [&](TextureBinding& binding) {
			if (!binding.image_id) return;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				prepare_image(image, image.binding.attachment_host_layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {});
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				prepare_image(image, vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {});
			} else if (storage) {
				prepare_image(image, vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range);
			} else if (!image.Settled(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead)) {
				const std::optional<ImageSubresourceRange> target_range =
				    (counting_tables && image.backing.subresource_states.empty())
				        ? std::nullopt
				        : std::optional<ImageSubresourceRange> {range};
				prepare_image(image, image.ReadLayout(), vk::AccessFlagBits2::eShaderRead, target_range);
			}
			binding.layout = image.backing.state.layout;
		};
		for (size_t i = 0; i < descriptors.images.size(); i++) {
			if (i >= 64u || ((descriptors.template_images >> i) & 1u) == 0) {
				transit(descriptors.images[i]);
			}
		}
		counting_tables = true;
		for (auto* binding: descriptors.table_images) {
			transit(*binding);
		}
		for (auto* binding: descriptors.runtime_table_images) {
			transit(*binding);
		}
		auto* table_state = static_cast<TableBindingState*>(descriptors.table_state);
		if (descriptors.tables_reused) {
			for (const auto index: descriptors.table_visits) {
				transit(table_state->elements[index].resolution->texture);
			}
		}
		counting_tables = false;

		flush_images();

		const bool copy_tables = !target.push && table_state != nullptr &&
		                         descriptors.tables_reused && table_state->slot_set_current;
		const auto stage_ranges = table_ranges.size();
		if (table_state != nullptr) {
			uint32_t first_slot = 0;
			std::array<uint32_t, ShaderRecompiler::IR::ImageBindingCount> source_bases {};
			ForEachImageTable(program.info.images, [&](uint32_t root_index, BindingKind kind) {
				const auto& root = program.info.images[root_index];
				const auto  binding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
				auto&       source  = source_bases[ShaderRecompiler::IR::ImageBindingIndex(kind)];
				table_ranges.push_back({.state       = table_state,
				                        .kind        = kind,
				                        .binding     = binding,
				                        .base        = root.table_descriptor_base,
				                        .capacity    = root.table_capacity,
				                        .first_slot  = first_slot,
				                        .copied      = copy_tables,
				                        .source_base = source});
				source += root.table_capacity;
				first_slot += root.table_capacity;
			});
			if (!copy_tables) {
				table_state->slot_set_current = false;
				table_state->slot_log.clear();
				table_state->slot_log_floor = ++table_state->slot_version;
			}
		}
		const std::span<const TableRange> stage_tables =
		    std::span {table_ranges}.subspan(stage_ranges);

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(program.bindings, kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
				ImageTableBinding fill {.state = table_state, .whole = write};
				for (const auto& table: stage_tables) {
					if (copy_tables && table.kind == kind) {
						EXIT_IF(fill.count == fill.tables.size());
						fill.tables[fill.count++] = {.base        = table.base,
						                             .capacity    = table.capacity,
						                             .first_slot  = table.first_slot,
						                             .source_base = table.source_base};
					}
				}
				if (fill.count != 0) {
					const auto end = fill.tables.begin() + static_cast<std::ptrdiff_t>(fill.count);
					std::sort(fill.tables.begin(), end,
					          [](const auto& a, const auto& b) { return a.base < b.base; });
					fill.persistent       = table_state->slot_set;
					fill.slot_infos       = table_state->slot_infos;
					fill.whole.pImageInfo = m_descriptor_images.data() + image_start;
					AppendImageTableGaps(fill.whole, std::span {fill.tables.data(), fill.count},
					                     m_descriptor_writes);
					m_table_fills.push_back(fill);
					continue;
				}
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::UniformBuffers:
						EXIT_IF(descriptors.uniform_buffers.size() != write.descriptorCount);
						for (const auto& view: descriptors.uniform_buffers) {
							EXIT_IF(view.range == 0);
						}
						write.pBufferInfo = descriptors.uniform_buffers.data();
						break;
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* fault = cache.GetFaultBuffer();
						address_buffer = {fault->Handle(), 0, fault->Size()};
						write.pBufferInfo = &address_buffer;
						break;
					}
					case BindingKind::MipStats: {
						const auto& counters = m_context.GetLodStats().CounterBuffer();
						mip_stats_view       = {counters.Handle(), 0, counters.Size()};
						write.pBufferInfo    = &mip_stats_view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							has_stream_upload = true;
							view              = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							has_stream_upload = true;
							view              = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
#if defined(ANYPS5_KYTY)
					case BindingKind::PackedTargets:
						EXIT_IF(descriptors.packed_targets.size() != write.descriptorCount);
						write.pImageInfo    = descriptors.packed_targets.data();
						m_commit_capture_ok = false;
						break;
#endif
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
			if (m_commit_capture_ok) {
				m_commit_capture_kinds.emplace_back(stage_index, static_cast<uint8_t>(index));
			}
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}
		size_t table_element = 0;
		m_table_image_infos.clear();
		if (descriptors.tables_reused) {
			auto& texture_cache = m_context.GetTextureCache();
			using Checked       = TableBindingState::Checked;
			for (const auto index: descriptors.table_visits) {
				const auto& element    = table_state->elements[index];
				const auto& resolution = *element.resolution;
				const auto& texture    = resolution.texture;
				const auto& view       = resolution.view;
				table_state->infos[index] = MakeImageInfo(texture, 0u);
				const auto slot           = resolution.version_slot;
				if (slot >= m_table_element_versions.size()) {
					continue;
				}
				if (!texture.image_id) {
					if (element.pinned == texture.TableImage() && texture.image_view == nullptr &&
					    table_state->infos[index].imageView == nullptr &&
					    texture.layout == table_state->infos[index].imageLayout) {
						table_state->checked[index] = {
						    Checked::NullImage, 0u, slot, m_table_element_versions[slot]};
						table_state->watch.TrackCommitted(index, false, Checked::NullImage, slot);
					}
					continue;
				}
				const auto*    image         = texture.TableImage().Get(texture_cache.m_slot_images);
				const uint32_t image_version = texture_cache.ImageVersion(texture.image_id);
				if (image != nullptr && !image->binding.needs_rebind && !image->binding.is_target &&
				    !image->binding.shader_write && !image->binding.force_general &&
				    texture.desc.type != TextureCache::BindingType::Storage &&
				    texture.TableImage() == element.pinned && texture.image_view != nullptr &&
				    texture.image_view == table_state->infos[index].imageView &&
				    texture.layout == table_state->infos[index].imageLayout &&
				    (image->info.data.Empty() ||
				     (image->registered && view.valid &&
				      ImageLookupState::Of(texture.image_id, *image) == view.state)) &&
				    (!image->is_depth_copy || texture_cache.DepthCopyCurrent(*image)) &&
				    !TableWatchDepthUnsafe(*image, texture) && ImageReadReady(*image, texture)) {
					table_state->checked[index] = {texture.image_id.index, image_version, slot,
					                               m_table_element_versions[slot]};
					table_state->watch.TrackCommitted(index, true, texture.image_id.index, slot);
				} else if (image == nullptr) {
					m_table_stats.pending_other++;
				} else if (TableWatchDepthUnsafe(*image, texture) ||
				           (image->is_depth_copy && !texture_cache.DepthCopyCurrent(*image))) {
					m_table_stats.pending_depth++;
				} else if (texture.desc.type == TextureCache::BindingType::Storage || image->binding.shader_write ||
				           image->binding.force_general) {
					m_table_stats.pending_storage++;
				} else if (image->binding.is_target || image->binding.needs_rebind) {
					m_table_stats.pending_target++;
				} else if (!image->info.data.Empty() &&
				           (!image->registered || !view.valid ||
				            ImageLookupState::Of(texture.image_id, *image) != view.state)) {
					m_table_stats.pending_view++;
					const auto current_state = ImageLookupState::Of(texture.image_id, *image);
					if (image->info.metadata.kind == ImageMetadataKind::Htile) {
						m_table_stats.pending_view_htile++;
					} else if (!image->registered) {
						m_table_stats.pending_view_unreg++;
					} else if (current_state.cpu_dirty || current_state.buffer_modified) {
						m_table_stats.pending_view_dirty++;
					} else {
						m_table_stats.pending_view_state++;
					}
				} else if (!ImageReadReady(*image, texture)) {
					m_table_stats.pending_layout++;
				} else {
					m_table_stats.pending_other++;
				}
			}
			m_table_dirty_slots.clear();
			const auto write_slot = [&](uint32_t slot, const vk::DescriptorImageInfo& info) {
				auto&      slot_info = table_state->slot_infos[slot];
				const bool changed   = slot_info.sampler != info.sampler ||
				                     slot_info.imageView != info.imageView ||
				                     slot_info.imageLayout != info.imageLayout;
				if (copy_tables && changed) {
					table_state->slot_log.emplace_back(++table_state->slot_version, slot);
					m_table_dirty_slots.push_back(slot);
				}
				slot_info = info;
			};
			for (const auto index: descriptors.table_visits) {
				const auto& info = table_state->infos[index];
				for (uint32_t slot = table_state->element_slot_head[index]; slot != UINT32_MAX;
				     slot          = table_state->slot_next[slot]) {
					write_slot(slot, info);
				}
			}
			for (const auto slot: descriptors.table_moved_slots) {
				write_slot(slot, table_state->infos[table_state->slots[slot]]);
			}
			if (copy_tables && !m_table_dirty_slots.empty()) {
				if (m_table_dirty_slots.size() > 1) {
					std::ranges::sort(m_table_dirty_slots);
					const auto [first, last] = std::ranges::unique(m_table_dirty_slots);
					m_table_dirty_slots.erase(first, last);
				}
				append_coalesced_writes(m_table_dirty_slots, stage_tables, table_state->slot_infos,
				                        table_state->slot_set, true, m_slot_set_writes);
			}
		}
		ForEachImageTable(program.info.images, [&](uint32_t root_index, BindingKind kind) {
			const auto& root  = program.info.images[root_index];
			const auto  start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   root.table_descriptor_base;
			if (copy_tables) {
				table_element += root.table_capacity;
				return;
			}
			if (descriptors.tables_reused) {
				EXIT_IF(table_element + root.table_capacity > table_state->slot_infos.size());
				std::copy_n(table_state->slot_infos.begin() +
				                static_cast<std::ptrdiff_t>(table_element),
				            root.table_capacity,
				            m_descriptor_images.begin() + static_cast<std::ptrdiff_t>(start));
				table_element += root.table_capacity;
				return;
			}
			if (m_table_image_infos.empty()) {
				m_table_image_infos.reserve(descriptors.table_images.size());
				for (const auto* texture: descriptors.table_images) {
					m_table_image_infos.push_back(MakeImageInfo(*texture, 0u));
				}
			}
			EXIT_IF(table_element + root.table_capacity > descriptors.table_slots.size());
			for (uint32_t slot = 0; slot < root.table_capacity; slot++) {
				m_descriptor_images[start + slot] =
				    m_table_image_infos[descriptors.table_slots[table_element++]];
			}
		});
		if (table_state != nullptr && !descriptors.tables_reused) {
			FinishTableBindings(*table_state, descriptors);
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (m_commit_capture != nullptr && !m_descriptor_writes.empty()) {
		m_commit_capture_failed = !m_commit_capture_ok || m_commit_capture_kinds.size() != m_descriptor_writes.size() ||
		                          !m_table_fills.empty() || !m_slot_set_writes.empty() || !table_ranges.empty() ||
		                          !StageTemplateCommit(pipeline, target);
	}
	if (!m_descriptor_writes.empty()) {
		KYTY_FRAME_STAGE(DescriptorWrites);
		EXIT_IF(!target.layout);
		if (target.push) {
			Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten, m_descriptor_writes.size());
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, target.index,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			auto&      heap   = m_context.GetDescriptorHeap();
			const auto device = m_context.GetGraphics().device;
			TableBindingState* ring_state = nullptr;
			bool               ring_ok    = !table_ranges.empty();
			for (const auto& table: table_ranges) {
				ring_ok    = ring_ok && table.copied && (ring_state == nullptr || ring_state == table.state);
				ring_state = table.state;
			}
			TableBindingState::RingSet*    ring             = nullptr;
			uint64_t                       sig_key          = 0;
			uint64_t                       placement        = 0;
			uint64_t                       non_table_hash   = 0;
			bool                           snapshot_ok      = false;
			bool                           ring_bound_exact = false;
			TableBindingState::RingOutcome ring_outcome     = TableBindingState::RingOutcome::TransientFallback;
			if (ring_ok) {
				const auto signature = DescriptorHeap::LayoutSignature(target.layout);
				sig_key              = signature != 0u
				                           ? signature
				                           : reinterpret_cast<uintptr_t>(static_cast<VkDescriptorSetLayout>(target.layout));
				placement            = sig_key;
				for (const auto& table: table_ranges) {
					for (const uint64_t value: {uint64_t {table.binding}, uint64_t {table.base}, uint64_t {table.capacity}}) {
						placement = (placement ^ value) * 0x100000001b3ull;
						placement ^= placement >> 29u;
					}
				}
				if (!has_stream_upload) {
					snapshot_ok = true;
					m_table_non_table_bytes.clear();
					const auto append_u32 = [&](uint32_t v) {
						const auto at = m_table_non_table_bytes.size();
						m_table_non_table_bytes.resize(at + sizeof(v));
						std::memcpy(m_table_non_table_bytes.data() + at, &v, sizeof(v));
					};
					const auto append_u64 = [&](uint64_t v) {
						const auto at = m_table_non_table_bytes.size();
						m_table_non_table_bytes.resize(at + sizeof(v));
						std::memcpy(m_table_non_table_bytes.data() + at, &v, sizeof(v));
					};
					for (const auto& w: m_descriptor_writes) {
						if (w.pNext != nullptr) {
							snapshot_ok = false;
							break;
						}
						append_u32(w.dstBinding);
						append_u32(w.dstArrayElement);
						append_u32(w.descriptorCount);
						append_u32(static_cast<uint32_t>(w.descriptorType));
						if (w.pBufferInfo != nullptr) {
							append_u32(1u);
							for (uint32_t i = 0; i < w.descriptorCount; ++i) {
								append_u64(reinterpret_cast<uint64_t>(static_cast<VkBuffer>(w.pBufferInfo[i].buffer)));
								append_u64(uint64_t {w.pBufferInfo[i].offset});
								append_u64(uint64_t {w.pBufferInfo[i].range});
							}
						} else if (w.pImageInfo != nullptr) {
							append_u32(2u);
							for (uint32_t i = 0; i < w.descriptorCount; ++i) {
								append_u64(reinterpret_cast<uint64_t>(static_cast<VkSampler>(w.pImageInfo[i].sampler)));
								append_u64(
								    reinterpret_cast<uint64_t>(static_cast<VkImageView>(w.pImageInfo[i].imageView)));
								append_u32(static_cast<uint32_t>(w.pImageInfo[i].imageLayout));
							}
						} else if (w.pTexelBufferView != nullptr) {
							append_u32(3u);
							for (uint32_t i = 0; i < w.descriptorCount; ++i) {
								append_u64(
								    reinterpret_cast<uint64_t>(static_cast<VkBufferView>(w.pTexelBufferView[i])));
							}
						} else {
							snapshot_ok = false;
							break;
						}
					}
					if (snapshot_ok) {
						non_table_hash = XXH3_64bits(m_table_non_table_bytes.data(), m_table_non_table_bytes.size());
						if (m_slot_set_writes.empty() && ring_state->slot_version != 0u) {
							for (auto& entry: ring_state->ring) {
								if (!m_context.GetCommandScheduler().GetMasterSemaphore().IsFree(entry.tick) &&
								    entry.signature == sig_key && entry.placement == placement &&
								    entry.version == ring_state->slot_version &&
								    entry.non_table_hash == non_table_hash &&
								    entry.non_table_bytes.size() == m_table_non_table_bytes.size() &&
								    (m_table_non_table_bytes.empty() ||
								     std::memcmp(entry.non_table_bytes.data(), m_table_non_table_bytes.data(),
								                 m_table_non_table_bytes.size()) == 0)) {
									entry.tick              = m_context.GetCommandScheduler().CurrentTick();
									entry.last_used_prepare = m_table_prepare_stamp;
									m_table_stats.ring_reused_inflight++;
									vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout,
									                             target.index, 1, &entry.set, 0, nullptr);
									ring_bound_exact = true;
									break;
								}
							}
						}
					}
				}
				if (ring_bound_exact) {
					m_descriptor_writes.clear();
					m_table_writes.clear();
					m_descriptor_copies.clear();
					m_slot_set_writes.clear();
				} else {
					ring = AcquireTableRingSet(*ring_state, target.layout, sig_key, placement, &ring_outcome);
					if (ring == nullptr) {
						m_table_stats.ring_transient++;
					} else if (ring_outcome == TableBindingState::RingOutcome::ColdAlloc) {
						m_table_stats.ring_cold_alloc++;
					} else if (ring_outcome == TableBindingState::RingOutcome::Evicted) {
						m_table_stats.ring_evicted++;
					} else if (ring->version >= ring_state->slot_log_floor) {
						m_table_stats.ring_patched++;
					} else {
						m_table_stats.ring_log_expired++;
					}
				}
			}
			if (!ring_bound_exact) {
				const auto set = ring != nullptr ? ring->set : heap.Commit(target.layout);
				if (ring != nullptr && ring->version >= ring_state->slot_log_floor) {
					if (m_table_ring_seen.size() < ring_state->slot_infos.size()) {
						m_table_ring_seen.resize(ring_state->slot_infos.size(), 0);
					}
					m_table_ring_slots.clear();
					const auto seen_stamp = ++m_table_ring_stamp;
					for (auto change = std::ranges::upper_bound(ring_state->slot_log, ring->version, {},
					                                            [](const auto& entry) { return entry.first; });
					     change != ring_state->slot_log.end(); ++change) {
						const auto slot = change->second;
						if (m_table_ring_seen[slot] == seen_stamp) {
							continue;
						}
						m_table_ring_seen[slot] = seen_stamp;
						m_table_ring_slots.push_back(slot);
					}
					if (!m_table_ring_slots.empty()) {
						if (m_table_ring_slots.size() > 1) {
							std::ranges::sort(m_table_ring_slots);
						}
						append_coalesced_writes(m_table_ring_slots, table_ranges, ring_state->slot_infos, nullptr, false,
						                        m_descriptor_writes);
					}
				} else {
					AppendTableBindingFills(
					    m_table_fills, fill_writes,
					    [&](const void* state) {
						    return ProveTableSlotsLive(*static_cast<const TableBindingState*>(state))
						               ? std::span<const uint8_t> {}
						               : std::span<const uint8_t> {m_table_slot_live};
					    },
					    m_table_writes, m_descriptor_copies);
				}
				if (ring != nullptr) {
					ring->tick              = m_context.GetCommandScheduler().CurrentTick();
					ring->last_used_prepare = m_table_prepare_stamp;
					ring->version           = ring_state->slot_version;
					const size_t prev_cap = ring->non_table_bytes.capacity();
					if (snapshot_ok) {
						ring->non_table_hash = non_table_hash;
						ring->non_table_bytes.assign(m_table_non_table_bytes.begin(), m_table_non_table_bytes.end());
					} else {
						ring->non_table_hash = 0;
						ring->non_table_bytes.clear();
					}
					const size_t new_cap = ring->non_table_bytes.capacity();
					if (new_cap >= prev_cap) {
						m_table_state_bytes += new_cap - prev_cap;
					} else {
						m_table_state_bytes -= std::min(m_table_state_bytes, prev_cap - new_cap);
					}
				}
				for (const auto& table: table_ranges) {
					auto& state = *table.state;
					auto& log   = state.slot_log;
					if (log.size() > 4096 && !state.ring.empty()) {
						uint64_t oldest_live = state.slot_version;
						for (const auto& entry: state.ring) {
							if (entry.version >= state.slot_log_floor) {
								oldest_live = std::min(oldest_live, entry.version);
							}
						}
						if (oldest_live > state.slot_log_floor) {
							const auto erase_end = std::ranges::upper_bound(
							    log, oldest_live, {}, &std::pair<uint64_t, uint32_t>::first);
							log.erase(log.begin(), erase_end);
							state.slot_log_floor = oldest_live;
						}
					}
					if (log.size() > 65536) {
						if (m_table_ring_seen.size() < state.slot_infos.size()) {
							m_table_ring_seen.resize(state.slot_infos.size(), 0);
						}
						const auto seen_stamp = ++m_table_ring_stamp;
						m_table_log_compact.clear();
						for (auto it = log.rbegin(); it != log.rend(); ++it) {
							if (it->second < m_table_ring_seen.size() &&
							    m_table_ring_seen[it->second] != seen_stamp) {
								m_table_ring_seen[it->second] = seen_stamp;
								m_table_log_compact.push_back(*it);
							}
						}
						std::ranges::reverse(m_table_log_compact);
						log.swap(m_table_log_compact);
					}
					if (log.size() > 65536) {
						const auto keep      = log.end() - 32768;
						state.slot_log_floor = (keep - 1)->first;
						log.erase(log.begin(), keep);
					}
				}
				PatchTableSetUpdate(set, m_descriptor_writes, m_table_writes, m_descriptor_copies, m_slot_set_writes);
				m_table_writes.clear();
				Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten,
				                            m_descriptor_writes.size() + m_descriptor_copies.size());
				if (table_ranges.empty() && m_descriptor_copies.empty() && m_slot_set_writes.empty()) {
					vk_buffer.updateAndBindDescriptorSet(device, pipeline_bind_point, pipeline.pipeline_layout,
					                                     target.index, set,
					                                     static_cast<uint32_t>(m_descriptor_writes.size()),
					                                     m_descriptor_writes.data());
				} else {
					for (const auto& copy: m_descriptor_copies) {
						m_table_stats.copy_descriptors += copy.descriptorCount;
					}
					device.updateDescriptorSets(static_cast<uint32_t>(m_descriptor_writes.size()),
					                            m_descriptor_writes.data(),
					                            static_cast<uint32_t>(m_descriptor_copies.size()),
					                            m_descriptor_copies.data());
					m_descriptor_copies.clear();
					for (const auto& table: table_ranges) {
						auto& state = *table.state;
						if (table.copied || !state.valid) {
							continue;
						}
						if (!state.source_layout) {
							std::vector<vk::DescriptorSetLayoutBinding> sources;
							for (const auto& other: table_ranges) {
								if (other.state != &state) continue;
								const auto found = std::ranges::find(sources, other.binding, &vk::DescriptorSetLayoutBinding::binding);
								const auto end   = other.source_base + other.capacity;
								if (found == sources.end()) {
									sources.push_back({other.binding, NativeDescriptorType(other.kind), end, vk::ShaderStageFlagBits::eAll});
								} else {
									found->descriptorCount = std::max(found->descriptorCount, end);
								}
							}
							std::ranges::sort(sources, {}, &vk::DescriptorSetLayoutBinding::binding);
							state.source_layout        = TableSourceLayout(sources);
							state.slot_set             = heap.CommitPersistent(state.source_layout);
							if (state.slot_set) state.slot_set_descriptors = heap.LayoutDescriptors(state.source_layout);
						}
						if (!state.slot_set) continue;
						AppendImageTableSeed(table.binding, NativeDescriptorType(table.kind),
						                     {.base        = table.base,
						                      .capacity    = table.capacity,
						                      .first_slot  = table.first_slot,
						                      .source_base = table.source_base},
						                     fill_writes, set, state.slot_set, state.slot_infos, m_table_writes,
						                     m_descriptor_copies);
						state.slot_set_current = true;
					}
					if (!m_table_writes.empty() || !m_descriptor_copies.empty()) {
						Common::FrameProfile::Count(Common::FrameProfile::Counter::DescriptorsWritten,
						                            m_table_writes.size() + m_descriptor_copies.size());
						for (const auto& copy: m_descriptor_copies) {
							m_table_stats.copy_descriptors += copy.descriptorCount;
						}
						device.updateDescriptorSets(static_cast<uint32_t>(m_table_writes.size()),
						                            m_table_writes.data(),
						                            static_cast<uint32_t>(m_descriptor_copies.size()),
						                            m_descriptor_copies.data());
					}
					vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, target.index, 1, &set,
					                             0, nullptr);
				}
			}
		}
	}
	if (pipeline.uses_runtime_tables) {
		PreparedBindings* owner = nullptr;
		for (auto* prepared: prepared_bindings) {
			if (prepared->runtime_state == nullptr) continue;
			EXIT_IF(owner != nullptr);
			owner = prepared;
		}
		vk::DescriptorSet set;
		if (owner != nullptr) {
			set = CommitRuntimeTables(*owner);
		} else {
			auto& heap = m_context.GetDescriptorHeap();
			if (!m_runtime_empty_set) m_runtime_empty_set = heap.CommitPersistentRuntimeTable(1u);
			set = m_runtime_empty_set ? m_runtime_empty_set : heap.CommitRuntimeTable(1u, true);
		}
		m_runtime_table_set = set;
		vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, ShaderRecompiler::IR::RuntimeTableSet, 1,
		                             &set, 0, nullptr);
	}
}

}
