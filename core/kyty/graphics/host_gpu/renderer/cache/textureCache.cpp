#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/frameProfile.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "prx/libc/include/RunReport.hpp"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/cache/compareWriteBack.h"
#endif
#include "graphics/host_gpu/renderer/cache/completionInvalidation.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <optional>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstdio>
#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <string_view>
#endif
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

struct TextureCache::WriteBack {
	WriteBack(GuestRange range, uint64_t tick): range(range), tick(tick) {}

	const GuestRange range;
	const uint64_t tick;
	Common::AnnotatedMutex publication_mutex;
	RangeSet superseded KYTY_GUARDED_BY(publication_mutex);
};

namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
constexpr size_t   MaxParkedImages  = 256;
constexpr uint64_t MaxParkedBytes   = uint64_t {128} << 20;
constexpr uint64_t ParkedImageTicks = 2048;
constexpr uint64_t LazyReadbackBytes = 256 * 1024;
constexpr uint64_t PartialDirtyMinSize = uint64_t {8} << 20;
constexpr uint64_t PartialDirtyGranule = uint64_t {256} << 10;
constexpr uint64_t PartialUploadMaxShare = 2;
constexpr uint64_t PartialUploadChunk = uint64_t {64} << 20;
constexpr uint64_t GcDownloadAge = 80;
constexpr uint64_t GcCriticalAge = 2;
constexpr uint64_t GcPressuredAge = 8;

[[nodiscard]] bool BaseTrimEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TEXTURE_BASE_TRIM");
		if (value == nullptr || *value == 0 || std::string_view(value) == "1") return true;
		if (std::string_view(value) == "0") return false;
		EXIT("KYTY_TEXTURE_BASE_TRIM must be 0 or 1, not %s\n", value);
		return false;
	}();
	return enabled;
}

[[nodiscard]] std::optional<ImageInfo> BaseLevelChain(const ImageInfo& info, uint32_t base) {
	if (base == 0 || base >= info.resources.levels || info.resources.levels > info.mip_layout.size() ||
	    info.samples != 1 || !info.IsTiled() || info.IsVolume() || info.IsDepth() || info.HasStencil() ||
	    info.HasMetadata()) {
		return std::nullopt;
	}
	ImageInfo  chain  = info;
	const auto extent = info.MipExtent(base);
	chain.extent           = {extent.width, extent.height, info.extent.depth};
	chain.resources.levels = info.resources.levels - base;
	chain.data.size        = 0;
	chain.UpdateSize();
	if (chain.data.size == 0 || chain.data.size > info.data.size ||
	    (chain.TransferLayers() > 1 && chain.tiled_slice_stride != info.tiled_slice_stride)) {
		return std::nullopt;
	}
	for (uint32_t level = 0; level < chain.resources.levels; level++) {
		const auto& left  = chain.mip_layout[level];
		const auto& right = info.mip_layout[base + level];
		if (left.offset != right.offset || left.size != right.size || left.pitch != right.pitch ||
		    left.height != right.height || left.tail_x != right.tail_x || left.tail_y != right.tail_y ||
		    left.surface_z != right.surface_z || chain.MipExtent(level) != info.MipExtent(base + level) ||
		    (level >= chain.first_tail_level) != (base + level >= info.first_tail_level)) {
			return std::nullopt;
		}
	}
	return chain;
}

[[nodiscard]] bool ChainLevel(const ImageInfo& full, const ImageInfo& image, uint32_t& level) {
	if (image.data.address != full.data.address || image.tile_mode != full.tile_mode ||
	    image.guest_format != full.guest_format || image.pixel_format != full.pixel_format ||
	    image.type != full.type || image.samples != full.samples ||
	    image.resources.layers != full.resources.layers || image.HasMetadata() != full.HasMetadata() ||
	    full.resources.levels > full.mip_layout.size() || image.resources.levels > image.mip_layout.size()) {
		return false;
	}
	for (uint32_t base = 0; base < full.resources.levels; base++) {
		if (image.extent.width != std::max(full.extent.width >> base, 1u) ||
		    image.extent.height != std::max(full.extent.height >> base, 1u)) {
			continue;
		}
		if (image.resources.levels != full.resources.levels - base) return false;
		for (uint32_t i = 0; i < image.resources.levels; i++) {
			const auto& left  = image.mip_layout[i];
			const auto& right = full.mip_layout[base + i];
			if (left.offset != right.offset || left.size != right.size || left.pitch != right.pitch ||
			    left.height != right.height) {
				return false;
			}
		}
		level = base;
		return true;
	}
	return false;
}

[[nodiscard]] bool IsR8AtomicAlias(const ImageInfo& left, const ImageInfo& right) {
	return (IsPromotedR8(left) && right.guest_format == Prospero::BufferFormat::k8UInt &&
	        right.pixel_format == vk::Format::eR8Uint && right.bytes_per_block == 1) ||
	       (IsPromotedR8(right) && left.guest_format == Prospero::BufferFormat::k8UInt &&
	        left.pixel_format == vk::Format::eR8Uint && left.bytes_per_block == 1);
}

[[nodiscard]] bool SameR8GuestLayout(const ImageInfo& left, const ImageInfo& right) {
	const bool same_metadata =
	    (!left.HasMetadata() && !right.HasMetadata()) ||
	    (left.metadata.kind == ImageMetadataKind::Dcc &&
	     right.metadata.kind == ImageMetadataKind::Dcc &&
	     left.metadata.range == right.metadata.range &&
	     left.metadata.compression == right.metadata.compression &&
	     left.metadata.dcc_alpha_msb == right.metadata.dcc_alpha_msb &&
	     left.metadata.clear_register_valid == right.metadata.clear_register_valid &&
	     left.metadata.clear_word == right.metadata.clear_word &&
	     !left.metadata.stencil_compressed && !right.metadata.stencil_compressed);
	return left.data == right.data && left.type == right.type && left.extent == right.extent &&
	       left.resources == right.resources && left.pitch == right.pitch &&
	       left.tile_mode == right.tile_mode && left.samples == 1 && right.samples == 1 &&
	       same_metadata && !left.HasStencil() &&
	       !right.HasStencil() && left.mip_layout == right.mip_layout &&
	       left.linear_slice_stride == right.linear_slice_stride &&
	       left.tiled_slice_stride == right.tiled_slice_stride;
}

[[nodiscard]] uint64_t R8HostBytes(uint64_t guest_bytes) {
	EXIT_IF(guest_bytes == 0 || guest_bytes > UINT64_MAX / 4u);
	return guest_bytes * 4u;
}

[[nodiscard]] std::vector<vk::BufferImageCopy>
R8HostCopies(std::span<const vk::BufferImageCopy> guest_copies) {
	std::vector<vk::BufferImageCopy> host_copies;
	host_copies.reserve(guest_copies.size());
	for (auto copy: guest_copies) {
		EXIT_IF(copy.bufferOffset > UINT64_MAX / 4u);
		copy.bufferOffset *= 4u;
		host_copies.push_back(copy);
	}
	return host_copies;
}

void ConvertR8Copies(TileManager& tiler, TileManager::Result source, TileManager::Result target,
                     std::span<const vk::BufferImageCopy> guest_copies,
                     TileManager::R8Direction direction) {
	const uint64_t source_element = direction == TileManager::R8Direction::Promote ? 1u : 4u;
	const uint64_t target_element = direction == TileManager::R8Direction::Promote ? 4u : 1u;
	for (const auto& copy: guest_copies) {
		const uint64_t offset = copy.bufferOffset;
		const uint64_t row_pixels = copy.bufferRowLength == 0 ? copy.imageExtent.width
		                                                       : copy.bufferRowLength;
		const uint64_t image_height = copy.bufferImageHeight == 0 ? copy.imageExtent.height
		                                                            : copy.bufferImageHeight;
		const uint64_t slices = uint64_t {copy.imageSubresource.layerCount} *
		                        copy.imageExtent.depth;
		EXIT_IF(offset > UINT64_MAX / 4u || row_pixels == 0 || image_height == 0 ||
		        source_element > UINT64_MAX / row_pixels ||
		        target_element > UINT64_MAX / row_pixels ||
		        row_pixels > UINT32_MAX / 4u || image_height > UINT64_MAX / (row_pixels * 4u) ||
		        slices == 0 || slices > UINT32_MAX || copy.imageExtent.width == 0 ||
		        copy.imageExtent.height == 0);
		const auto source_offset = offset * source_element;
		const auto target_offset = offset * target_element;
		EXIT_IF(source_offset > source.size || target_offset > target.size ||
		        source.offset > UINT64_MAX - source_offset ||
		        target.offset > UINT64_MAX - target_offset);
		const TileManager::D16Layout layout {
		    .width               = copy.imageExtent.width,
		    .height              = copy.imageExtent.height,
		    .layers              = static_cast<uint32_t>(slices),
		    .source_row_stride   = row_pixels * source_element,
		    .target_row_stride   = row_pixels * target_element,
		    .source_slice_stride = row_pixels * image_height * source_element,
		    .target_slice_stride = row_pixels * image_height * target_element,
		};
		tiler.ConvertR8({source.buffer, source.offset + source_offset, source.size - source_offset},
		                {target.buffer, target.offset + target_offset, target.size - target_offset},
		                direction, layout);
	}
}

[[nodiscard]] bool HasR8WordCapacity(TileManager::Result buffer, uint64_t bytes) {
	const auto prefix = buffer.offset & 3u;
	if (bytes > UINT64_MAX - 3u - prefix) return false;
	return Common::AlignUp(bytes + prefix, uint64_t {4}) - prefix <= buffer.size;
}

void CopyR8Buffer(CommandScheduler& scheduler, vk::Buffer source, uint64_t source_offset,
                  vk::Buffer target, uint64_t target_offset, uint64_t bytes,
                  bool padded_target) {
	EXIT_IF(source == nullptr || target == nullptr || source == target || bytes == 0 ||
	        bytes > UINT64_MAX - 3u || source_offset > UINT64_MAX - bytes);
	const auto target_bytes = padded_target ? Common::AlignUp(bytes, uint64_t {4}) : bytes;
	EXIT_IF(target_offset > UINT64_MAX - target_bytes ||
	        (padded_target && (target_offset & 3u) != 0));
	auto& current = scheduler.Current();
	current.EndRendering();
	auto command = current.Handle();
	vk::BufferMemoryBarrier barriers[2] {};
	for (auto& barrier: barriers) {
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	}
	barriers[0].buffer = source;
	barriers[0].offset = source_offset;
	barriers[0].size = bytes;
	barriers[0].srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eHostWrite |
	                            vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite;
	barriers[0].dstAccessMask = vk::AccessFlagBits::eTransferRead;
	barriers[1].buffer = target;
	barriers[1].offset = target_offset;
	barriers[1].size = target_bytes;
	barriers[1].srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
	                            vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite |
	                            vk::AccessFlagBits::eShaderWrite;
	barriers[1].dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands |
	                            vk::PipelineStageFlagBits::eHost,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 2, barriers,
	                        0, nullptr);
	if (padded_target && target_bytes != bytes) {
		const auto tail_offset = target_offset + Common::AlignDown(bytes, uint64_t {4});
		command.fillBuffer(target, tail_offset, 4, 0);
		vk::BufferMemoryBarrier tail = barriers[1];
		tail.offset = tail_offset;
		tail.size = 4;
		tail.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		tail.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &tail,
		                        0, nullptr);
	}
	const vk::BufferCopy copy {source_offset, target_offset, bytes};
	command.copyBuffer(source, target, 1, &copy);
	barriers[0].srcAccessMask = vk::AccessFlagBits::eTransferRead;
	barriers[0].dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                            vk::AccessFlagBits::eMemoryWrite;
	barriers[1].srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	barriers[1].dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                            vk::AccessFlagBits::eMemoryWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands, {}, 0, nullptr, 2, barriers,
	                        0, nullptr);
}

void AddWrittenPages(RangeSet& written, uint64_t address, uint64_t size) {
	const auto first = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	written.Add(first, Common::AlignUp(address + size, TRACKER_PAGE_SIZE) - first);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : (code == 0x20 || code == 0x10)) {
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

[[nodiscard]] size_t ColorClearMemoSlot(ImageId id, uint32_t base_level, uint32_t image_first,
                                        uint32_t count, vk::Format format, TextureCache::BindingType type,
                                        bool candidate, size_t capacity) noexcept {
	const uint64_t slot = ((uint64_t {id.index} << 24u) ^ (uint64_t {base_level} << 16u) ^
	                       (uint64_t {image_first} << 8u) ^ count ^
	                       (((static_cast<uint64_t>(type) << 1u) | static_cast<uint64_t>(candidate)) *
	                        0x9e3779b97f4a7c15ull) ^
	                       (static_cast<uint64_t>(format) * 0x517cc1b727220a95ull)) *
	                      0x9E3779B97F4A7C15ull;
	return static_cast<size_t>((slot >> 32u) % capacity);
}

[[nodiscard]] bool BackingMetadataStamps(GuestRange viewed, GuestRange image_data,
                                         uint64_t& viewed_stamp, uint64_t& image_stamp,
                                         bool& viewed_sole, bool& both_sole) {
	const auto viewed_share = LibKernel::Memory::BackingStamp(viewed.address, viewed.size, &viewed_stamp);
	if (viewed_share != LibKernel::Memory::BackingShare::Sole &&
	    viewed_share != LibKernel::Memory::BackingShare::Aliased) {
		viewed_sole = false;
		both_sole   = false;
		return false;
	}
	viewed_sole            = viewed_share == LibKernel::Memory::BackingShare::Sole;
	const auto image_share = LibKernel::Memory::BackingStamp(image_data.address, image_data.size, &image_stamp);
	if (image_share != LibKernel::Memory::BackingShare::Sole &&
	    image_share != LibKernel::Memory::BackingShare::Aliased) {
		both_sole = false;
		return false;
	}
	both_sole = viewed_sole && image_share == LibKernel::Memory::BackingShare::Sole;
	return true;
}

[[nodiscard]] bool ColorClearBackingKept(uint64_t memo_mapping, bool memo_has_stamps,
                                         uint64_t memo_viewed_stamp, uint64_t memo_image_stamp,
                                         GuestRange viewed, GuestRange image_data, uint64_t mapping) {
	if (memo_mapping == mapping) return true;
	if (!memo_has_stamps) return false;
	std::vector<std::pair<uint64_t, uint64_t>> changes;
	if (!LibKernel::Memory::BackingChangesSince(memo_mapping, changes)) return false;
	if (std::ranges::any_of(changes, [&](const auto& change) {
		    return change.second != 0 &&
		           (ImageRangeOverlaps(viewed.address, viewed.size, change.first, change.second) ||
		            (image_data.size != 0 &&
		             ImageRangeOverlaps(image_data.address, image_data.size, change.first, change.second)));
	    })) {
		return false;
	}
	uint64_t viewed_stamp = 0;
	uint64_t image_stamp  = 0;
	bool     viewed_sole  = false;
	bool     both_sole    = false;
	return BackingMetadataStamps(viewed, image_data, viewed_stamp, image_stamp, viewed_sole, both_sole) &&
	       viewed_stamp == memo_viewed_stamp && image_stamp == memo_image_stamp;
}

[[nodiscard]] bool IsUniformBytes(const uint8_t* data, size_t size, uint8_t code) noexcept {
	if (size <= 1) {
		return true;
	}
	const uint64_t splat  = uint64_t {code} * 0x0101010101010101ull;
	size_t         offset = 0;
	for (; offset + sizeof(uint64_t) <= size; offset += sizeof(uint64_t)) {
		uint64_t word = 0;
		std::memcpy(&word, data + offset, sizeof(word));
		if (word != splat) {
			return false;
		}
	}
	for (; offset < size; ++offset) {
		if (data[offset] != code) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] uint8_t ReadUniformColorClearCode(const TextureCache::ImageDesc& desc,
                                                uint64_t slice_addr, uint32_t mip_size,
                                                std::vector<uint8_t>& bytes,
                                                vk::ClearValue& clear, bool& readable) {
	readable = true;
	if (const auto* direct =
	        static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(slice_addr, mip_size));
	    direct != nullptr) {
		const uint8_t code = *direct;
		if (!DecodeColorClear(desc, code, clear.color)) return 0xff;
		return IsUniformBytes(direct, mip_size, code) ? code : 0xff;
	}
	uint8_t code = 0;
	if (!LibKernel::Memory::TryReadBackingOrZero(slice_addr, &code, sizeof(code))) {
		readable = false;
		return 0xff;
	}
	if (!DecodeColorClear(desc, code, clear.color)) return 0xff;
	bytes.resize(mip_size);
	if (!LibKernel::Memory::TryReadBackingOrZero(slice_addr, bytes.data(), bytes.size())) {
		readable = false;
		return 0xff;
	}
	return IsUniformBytes(bytes.data(), bytes.size(), code) ? code : 0xff;
}

[[nodiscard]] bool UncompressedColorCodes(uint64_t slice_addr, uint32_t mip_size, std::vector<uint8_t>& bytes) {
	bytes.resize(mip_size);
	return mip_size != 0 && LibKernel::Memory::TryReadBackingOrZero(slice_addr, bytes.data(), bytes.size()) &&
	       IsUniformBytes(bytes.data(), bytes.size(), 0xffu);
}

void AppendWatchedPage(std::vector<std::pair<uint64_t, uint64_t>>& runs, uint64_t page) {
	if (!runs.empty() && runs.back().first + runs.back().second == page) {
		runs.back().second += TRACKER_PAGE_SIZE;
	} else {
		runs.emplace_back(page, TRACKER_PAGE_SIZE);
	}
}

[[nodiscard]] bool SameSrgbUnormPair(vk::Format a, vk::Format b) noexcept {
	const auto pair = [&](vk::Format u, vk::Format s) {
		return (a == u && b == s) || (a == s && b == u);
	};
	return pair(vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8B8A8Srgb) ||
	       pair(vk::Format::eB8G8R8A8Unorm, vk::Format::eB8G8R8A8Srgb) ||
	       pair(vk::Format::eA8B8G8R8UnormPack32, vk::Format::eA8B8G8R8SrgbPack32) ||
	       pair(vk::Format::eR8Unorm, vk::Format::eR8Srgb) ||
	       pair(vk::Format::eR8G8Unorm, vk::Format::eR8G8Srgb);
}

[[nodiscard]] bool ColorClearCompatible(vk::Format a, vk::Format b) noexcept {
	return a == b || SameSrgbUnormPair(a, b);
}

[[nodiscard]] bool ColorClearCompatible(vk::Format a, const vk::ClearColorValue& ca, vk::Format b,
                                        const vk::ClearColorValue& cb) noexcept {
	if (a == b) {
		return std::memcmp(&ca, &cb, sizeof(vk::ClearColorValue)) == 0;
	}
	const bool a_zero =
	    ca.uint32[0] == 0u && ca.uint32[1] == 0u && ca.uint32[2] == 0u && ca.uint32[3] == 0u;
	const bool b_zero =
	    cb.uint32[0] == 0u && cb.uint32[1] == 0u && cb.uint32[2] == 0u && cb.uint32[3] == 0u;
	if (a_zero && b_zero) {
		return true;
	}
	if (!SameSrgbUnormPair(a, b) || std::memcmp(&ca, &cb, sizeof(vk::ClearColorValue)) != 0) {
		return false;
	}
	for (const float c: ca.float32) {
		if (c != 0.0f && c != 1.0f) return false;
	}
	return true;
}

}

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache) {
#if defined(ANYPS5_KYTY)
	const char*            write_back = std::getenv("KYTY_WRITE_BACK_IMAGES");
	const std::string_view write_back_value {write_back == nullptr ? "" : write_back};
	if (!write_back_value.empty() && write_back_value != "0" && write_back_value != "1") {
		EXIT("invalid KYTY_WRITE_BACK_IMAGES: %s (0 or 1)\n", write_back);
	}
	m_readback_storage_images = write_back_value != "0";
#endif
	if (m_graphics.CanReportMemoryUsage()) {
		UpdateMemoryThresholds(m_graphics.GetLocalMemoryUsage().target);
	}
}

void TextureCache::UpdateMemoryThresholds(uint64_t budget_bytes) {
	m_memory_budget = budget_bytes;
	m_stop_gc_memory = budget_bytes / 2;
	m_pressure_gc_memory = budget_bytes / 5 * 3 + (budget_bytes % 5 * 3 + 4) / 5;
	m_critical_gc_memory = budget_bytes - budget_bytes / 5;
}

TextureCache::~TextureCache() {
	{
		Common::ScopedLock pending {m_pending_meta_lock};
		ErasePendingMetaClearsLocked(m_pending_meta_clears.begin(), m_pending_meta_clears.end());
	}
	ClearDccMetadataWatch();
	m_slot_images.ForEach([&](ImageId id, const Image& image) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

bool TextureCache::PromotedR8Serves(const ImageInfo& promoted, const ImageInfo& requested) {
	if (!IsPromotedR8(promoted) || IsPromotedR8(requested) || requested.bytes_per_block != 1 ||
	    PromotedR8ViewFormat(requested.pixel_format) == vk::Format::eUndefined ||
	    promoted.HasStencil() || requested.HasStencil()) {
		return false;
	}
	const bool same_metadata =
	    (!promoted.HasMetadata() && !requested.HasMetadata()) ||
	    (promoted.metadata.kind == ImageMetadataKind::Dcc &&
	     SameColorMetadataSurface(promoted.metadata, requested.metadata) &&
	     promoted.metadata.dcc_alpha_msb == requested.metadata.dcc_alpha_msb &&
	     !promoted.metadata.stencil_compressed && !requested.metadata.stencil_compressed);
	if (!same_metadata) {
		return false;
	}
	auto as_promoted         = requested;
	as_promoted.pixel_format = promoted.pixel_format;
	as_promoted.guest_format = promoted.guest_format;
	return SameBacking(promoted, as_promoted, false);
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	return InsertImage(info, ImageAllocation::PreferDevice);
}

ImageId TextureCache::InsertImage(const ImageInfo& info, ImageAllocation allocation) {
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info, allocation);
	AttachImageVersion(id);
	RegisterImage(id);
	return id;
}

TextureCache::ImageVersions::~ImageVersions() {
	for (auto& chunk: m_chunks) {
		delete chunk.load(std::memory_order_relaxed);
	}
}

std::atomic<uint32_t>& TextureCache::ImageVersions::Counter(uint32_t index) {
	EXIT_IF((index >> kChunkBits) >= kMaxChunks);
	auto& slot  = m_chunks[index >> kChunkBits];
	auto* chunk = slot.load(std::memory_order_acquire);
	if (chunk == nullptr) {
		auto* created = new Chunk {};
		if (slot.compare_exchange_strong(chunk, created, std::memory_order_acq_rel)) {
			chunk = created;
		} else {
			delete created;
		}
	}
	return (*chunk)[index & (kChunkSize - 1)];
}

void TextureCache::AttachImageVersion(ImageId id) {
	auto& image   = m_slot_images[id];
	image.version       = &m_image_versions.Counter(id.index);
	image.version_index = id.index;
	image.StateChanged();
}

TextureCache::RegisteredPageCounts::~RegisteredPageCounts() {
	for (auto& leaf: m_leaves) {
		delete leaf.load(std::memory_order_relaxed);
	}
}

void TextureCache::RegisteredPageCounts::Add(size_t page, int32_t delta) {
	auto& slot = m_leaves[page >> kLeafBits];
	auto* leaf = slot.load(std::memory_order_relaxed);
	if (leaf == nullptr) {
		leaf = new Leaf {};
		slot.store(leaf, std::memory_order_release);
	}
	(*leaf)[page & (kLeafSize - 1)].fetch_add(static_cast<uint32_t>(delta),
	                                          std::memory_order_release);
}

bool TextureCache::RegisteredPageCounts::Any(size_t first, size_t last_exclusive) const noexcept {
	for (auto page = first; page < last_exclusive; page++) {
		const auto* leaf = m_leaves[page >> kLeafBits].load(std::memory_order_acquire);
		if (leaf != nullptr &&
		    (*leaf)[page & (kLeafSize - 1)].load(std::memory_order_acquire) != 0) {
			return true;
		}
	}
	return false;
}

bool TextureCache::MayHoldImages(uint64_t address, uint64_t size) const noexcept {
	ImagePageTable::PageRange pages {};
	return !ImagePageTable::TryGetPageRange(address, size, pages) ||
	       m_registered_pages.Any(pages.first, pages.last_exclusive);
}

TextureCache::AtomicPageCounts::~AtomicPageCounts() {
	static_assert((uint64_t {1} << kPageBits) == TRACKER_PAGE_SIZE);
	for (auto& mid_slot: m_root) {
		auto* mid = mid_slot.load(std::memory_order_relaxed);
		if (mid == nullptr) {
			continue;
		}
		for (auto& leaf_slot: *mid) {
			delete leaf_slot.load(std::memory_order_relaxed);
		}
		delete mid;
	}
}

void TextureCache::AtomicPageCounts::AddRange(uint64_t address, uint64_t size, int32_t delta) {
	uint64_t first          = 0;
	uint64_t last_exclusive = 0;
	if (!TryGetPageRange(address, size, first, last_exclusive) || delta == 0) {
		return;
	}
	const auto step = static_cast<uint32_t>(delta);
	for (uint64_t page = first; page < last_exclusive;) {
		const size_t   root_index = static_cast<size_t>(page >> (kMidBits + kLeafBits));
		auto&          mid_slot   = m_root[root_index];
		auto*          mid        = mid_slot.load(std::memory_order_relaxed);
		if (mid == nullptr) {
			if (delta < 0) {
				const uint64_t next = (page & ~(uint64_t {kMidPages} - 1)) + kMidPages;
				if (next <= page || next >= last_exclusive) {
					break;
				}
				page = next;
				continue;
			}
			mid = new Mid {};
			mid_slot.store(mid, std::memory_order_release);
		}
		const size_t   mid_index = static_cast<size_t>((page >> kLeafBits) & (kMidSize - 1));
		auto&          leaf_slot = (*mid)[mid_index];
		auto*          leaf      = leaf_slot.load(std::memory_order_relaxed);
		const size_t   leaf_start = static_cast<size_t>(page & (kLeafSize - 1));
		const uint64_t leaf_base  = page & ~uint64_t {kLeafSize - 1};
		const size_t   leaf_end =
		    static_cast<size_t>(std::min<uint64_t>(last_exclusive - leaf_base, kLeafSize));
		if (leaf == nullptr) {
			if (delta < 0) {
				const uint64_t next = leaf_base + leaf_end;
				if (next <= page) {
					break;
				}
				page = next;
				continue;
			}
			leaf = new Leaf {};
			leaf_slot.store(leaf, std::memory_order_release);
		}
		if (delta > 0) {
			uint32_t newly_active = 0;
			for (size_t i = leaf_start; i < leaf_end; ++i) {
				if (leaf->pages[i].load(std::memory_order_relaxed) == 0) {
					++newly_active;
				}
			}
			if (newly_active != 0) {
				leaf->active.fetch_add(newly_active, std::memory_order_acq_rel);
			}
			for (size_t i = leaf_start; i < leaf_end; ++i) {
				auto& cell = leaf->pages[i];
				cell.store(cell.load(std::memory_order_relaxed) + step, std::memory_order_release);
			}
		} else {
			uint32_t newly_empty = 0;
			for (size_t i = leaf_start; i < leaf_end; ++i) {
				auto&      cell   = leaf->pages[i];
				const auto before = cell.load(std::memory_order_relaxed);
				const auto after  = before + step;
				cell.store(after, std::memory_order_release);
				if (before != 0 && after == 0) {
					++newly_empty;
				}
			}
			if (newly_empty != 0) {
				leaf->active.fetch_sub(newly_empty, std::memory_order_acq_rel);
			}
		}
		const uint64_t next = leaf_base + leaf_end;
		if (next <= page) {
			break;
		}
		page = next;
	}
}

bool TextureCache::AtomicPageCounts::Any(uint64_t first,
                                         uint64_t last_exclusive) const noexcept {
	for (uint64_t page = first; page < last_exclusive;) {
		const size_t root_index = static_cast<size_t>(page >> (kMidBits + kLeafBits));
		const auto*  mid        = m_root[root_index].load(std::memory_order_acquire);
		if (mid == nullptr) {
			const uint64_t next = (page & ~(uint64_t {kMidPages} - 1)) + kMidPages;
			if (next <= page || next >= last_exclusive) {
				break;
			}
			page = next;
			continue;
		}
		const size_t   mid_index  = static_cast<size_t>((page >> kLeafBits) & (kMidSize - 1));
		const auto*    leaf       = (*mid)[mid_index].load(std::memory_order_acquire);
		const size_t   leaf_start = static_cast<size_t>(page & (kLeafSize - 1));
		const uint64_t leaf_base  = page & ~uint64_t {kLeafSize - 1};
		const size_t   leaf_end =
		    static_cast<size_t>(std::min<uint64_t>(last_exclusive - leaf_base, kLeafSize));
		if (leaf != nullptr && leaf->active.load(std::memory_order_acquire) != 0) {
			for (size_t i = leaf_start; i < leaf_end; ++i) {
				if (leaf->pages[i].load(std::memory_order_acquire) != 0) {
					return true;
				}
			}
		}
		const uint64_t next = leaf_base + leaf_end;
		if (next <= page) {
			break;
		}
		page = next;
	}
	return false;
}

bool TextureCache::MayHoldRegisteredPages(uint64_t address, uint64_t size) const noexcept {
	uint64_t first          = 0;
	uint64_t last_exclusive = 0;
	return !AtomicPageCounts::TryGetPageRange(address, size, first, last_exclusive) ||
	       m_registered_4k_pages.Any(first, last_exclusive);
}

bool TextureCache::MayHoldGpuModifiedImages(uint64_t address, uint64_t size) const noexcept {
	uint64_t first          = 0;
	uint64_t last_exclusive = 0;
	return !AtomicPageCounts::TryGetPageRange(address, size, first, last_exclusive) ||
	       m_gpu_modified_pages.Any(first, last_exclusive);
}

bool TextureCache::MayHoldLazyReadbackPages(uint64_t address, uint64_t size) const noexcept {
	uint64_t first          = 0;
	uint64_t last_exclusive = 0;
	return !AtomicPageCounts::TryGetPageRange(address, size, first, last_exclusive) ||
	       m_lazy_readback_pages.Any(first, last_exclusive);
}

void TextureCache::SyncGpuModifiedPages(Image& image) {
	const GuestRange want = (image.registered && !image.depth_id && image.IsGpuModified() &&
	                         !image.IsDefinitelyCpuDirty())
	                            ? image.info.data
	                            : GuestRange {};
	if (image.gpu_modified_pages_range == want) {
		return;
	}
	if (!image.gpu_modified_pages_range.Empty()) {
		m_gpu_modified_pages.AddRange(image.gpu_modified_pages_range.address,
		                              image.gpu_modified_pages_range.size, -1);
	}
	if (!want.Empty()) {
		m_gpu_modified_pages.AddRange(want.address, want.size, 1);
	}
	image.gpu_modified_pages_range = want;
}

bool TextureCache::IsSampledImageCurrent(ImageId id, const ImageDesc& desc) {
	Common::ScopedLock lock {m_lock};
	if (m_scheduler.Current().IsInvalid() || desc.type != BindingType::Texture ||
	    desc.info.data.Empty() || desc.info.IsDepth() || desc.info.HasMetadata() ||
	    desc.info.HasStencil() || desc.info.tile_mode == Prospero::TileMode::kDepth) {
		return false;
	}
	auto* image = m_slot_images.try_get(id);
	if (image == nullptr || !image->registered || image->depth_id || image->binding.needs_rebind ||
	    image->info.IsDepth() || image->info.HasMetadata() || image->info.HasStencil() ||
	    !SameBacking(image->info, desc.info, true) || !(image->info.resources == desc.info.resources)) {
		return false;
	}
	TouchImage(*image);
	return true;
}

bool TextureCache::IsSampledImageCurrent(ImageId id, const ImageDesc& desc, bool storage_dcc) {
	Common::ScopedLock lock {m_lock};
	const bool dcc = (desc.type == BindingType::Texture || (storage_dcc && desc.type == BindingType::Storage)) &&
	                 desc.info.metadata.kind == ImageMetadataKind::Dcc;
	if (m_scheduler.Current().IsInvalid() || (desc.type != BindingType::Texture && desc.type != BindingType::Storage) ||
	    desc.info.data.Empty() || desc.info.IsDepth() || (desc.info.HasMetadata() && !dcc) || desc.info.HasStencil() ||
	    desc.info.tile_mode == Prospero::TileMode::kDepth) {
		return false;
	}
	auto* image = m_slot_images.try_get(id);
	if (image == nullptr || !image->registered || image->depth_id || image->binding.needs_rebind || image->info.IsDepth() ||
	    (image->info.HasMetadata() && !dcc) || image->info.HasStencil() || !SameBacking(image->info, desc.info, true) ||
	    !(image->info.resources == desc.info.resources)) {
		return false;
	}
	if (dcc) {
		if (!CoversColorMetadataSurface(image->info, image->color_metadata_base, desc.info)) {
			return false;
		}
		if (!ColorClearSettled(desc)) {
			return false;
		}
	}
	TouchImage(*image);
	return true;
}

TextureCache::ColorClearView TextureCache::ComputeColorClearView(const ImageDesc& desc,
                                                                  uint32_t         metadata_base_layer) {
	const auto         range             = desc.info.metadata.range;
	const auto&        view              = desc.view_info;
	const auto         layers            = desc.info.TransferLayers();
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		return {.error = ColorClearViewError::InvalidBlocks};
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		return {.error = ColorClearViewError::ExceedsSlices};
	}
	const auto     slice_size = range.size / layers;
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return {.slice_size = slice_size, .mip_size = 0, .image_first = image_first, .count = count};
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	return {.viewed      = viewed,
	        .slice_size  = slice_size,
	        .mip_size    = mip.size,
	        .image_first = image_first,
	        .count       = count};
}

bool TextureCache::ColorClearSettled(const ImageDesc& desc, const ColorClearView* precomputed_view) {
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	if ((desc.info.metadata.kind != ImageMetadataKind::Dcc && desc.info.metadata.kind != ImageMetadataKind::Cmask) ||
	    range.size == 0 || view.level_count != 1) {
		return true;
	}
	const auto clear_view =
	    precomputed_view != nullptr ? *precomputed_view : ComputeColorClearView(desc, view.base_layer);
	if (clear_view.error != ColorClearViewError::None) {
		return false;
	}
	if (clear_view.mip_size == 0) {
		return true;
	}
	const auto        viewed     = clear_view.viewed;
	const auto        slice_size = clear_view.slice_size;
	const auto        mip_size   = clear_view.mip_size;
	const auto        count      = clear_view.count;
	vk::ClearColorValue clear {};
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		uint32_t keys = 0;
		for (uint32_t key = 0; key < TileManager::ColorClearSlots; key++) {
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 4u), clear)) {
				keys |= 1u << key;
			}
		}
		for (uint32_t slice = 0; slice < count; slice++) {
			if (!m_buffer_cache.IsColorMetadataChecked(viewed.address + slice_size * slice, mip_size, keys)) {
				return false;
			}
		}
		NoteSettledMetadata(viewed);
		return true;
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(viewed.address + slice_size * slice, &code, sizeof(code)) ||
		    DecodeColorClear(desc, code, clear)) {
			return false;
		}
	}
	NoteSettledMetadata(viewed);
	return true;
}

void TextureCache::NoteSettledMetadata(GuestRange range) {
	m_settled.Note(range.address, range.size);
}

void TextureCache::ForgetSettledMetadata(uint64_t vaddr, uint64_t size, bool force) {
	if (m_settled.Forget(vaddr, size, force)) {
		m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	}
}

TextureCache::DccWatchDiag TextureCache::TakeDccWatchDiag() noexcept {
	return {
	    .ok          = m_dcc_watch_diag.ok.exchange(0, std::memory_order_relaxed),
	    .fail_hot    = m_dcc_watch_diag.fail_hot.exchange(0, std::memory_order_relaxed),
	    .fail_share  = m_dcc_watch_diag.fail_share.exchange(0, std::memory_order_relaxed),
	    .fail_empty  = m_dcc_watch_diag.fail_empty.exchange(0, std::memory_order_relaxed),
	    .fail_stamp  = m_dcc_watch_diag.fail_stamp.exchange(0, std::memory_order_relaxed),
	    .fail_maxa   = m_dcc_watch_diag.fail_maxa.exchange(0, std::memory_order_relaxed),
	    .fail_gpu    = m_dcc_watch_diag.fail_gpu.exchange(0, std::memory_order_relaxed),
	    .fail_read   = m_dcc_watch_diag.fail_read.exchange(0, std::memory_order_relaxed),
	    .fail_pages  = m_dcc_watch_diag.fail_pages.exchange(0, std::memory_order_relaxed),
	    .fail_cap    = m_dcc_watch_diag.fail_cap.exchange(0, std::memory_order_relaxed),
	    .max_pages   = m_dcc_watch_diag.max_pages.exchange(0, std::memory_order_relaxed),
	    .watched_pgs = m_dcc_watch_count.load(std::memory_order_relaxed),
	};
}

bool TextureCache::ArmDccMetadataWatch(GuestRange viewed, uint64_t expected_viewed_stamp,
                                       ColorClearWatchAliases& extra_aliases) {
	extra_aliases = {};
	if (viewed.size == 0 || !viewed.Valid() || m_page_manager.HasHotPages()) {
		m_dcc_watch_diag.fail_hot.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> raw_aliases;
	uint64_t                                   stamp = 0;
	const auto                                 share = LibKernel::Memory::CollectBackingAliases(
        viewed.address, viewed.size, raw_aliases, &stamp, ColorClearWatchAliases::Max + 1u);
	if (share != LibKernel::Memory::BackingShare::Sole && share != LibKernel::Memory::BackingShare::Aliased) {
		m_dcc_watch_diag.fail_share.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (raw_aliases.empty()) {
		m_dcc_watch_diag.fail_empty.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (stamp != expected_viewed_stamp) {
		m_dcc_watch_diag.fail_stamp.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	std::vector<GuestRange> watch_ranges;
	watch_ranges.reserve(raw_aliases.size() + 1u);
	watch_ranges.push_back(viewed);
	for (const auto& [addr, len]: raw_aliases) {
		const GuestRange candidate {addr, len};
		if (!candidate.Valid() || candidate.size == 0) {
			extra_aliases = {};
			m_dcc_watch_diag.fail_maxa.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		if (candidate.address >= viewed.address && candidate.End() <= viewed.End()) {
			continue;
		}
		if (extra_aliases.count >= ColorClearWatchAliases::Max) {
			extra_aliases = {};
			m_dcc_watch_diag.fail_maxa.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		extra_aliases.ranges[extra_aliases.count++] = candidate;
		watch_ranges.push_back(candidate);
	}
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		extra_aliases = {};
		m_dcc_watch_diag.fail_gpu.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	for (const auto& range: watch_ranges) {
		if (!LibKernel::Memory::IsBackingReadable(range.address, range.size)) {
			extra_aliases = {};
			m_dcc_watch_diag.fail_read.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	std::vector<uint64_t> pages;
	for (const auto& range: watch_ranges) {
		const auto first = Common::AlignDown(range.address, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignUp(range.End(), TRACKER_PAGE_SIZE);
		for (auto page = first; page < end; page += TRACKER_PAGE_SIZE) {
			pages.push_back(page);
		}
	}
	std::ranges::sort(pages);
	const auto [unique_first, unique_last] = std::ranges::unique(pages);
	pages.erase(unique_first, unique_last);
	if (pages.empty() || pages.size() > 1024u) {
		extra_aliases = {};
		m_dcc_watch_diag.fail_pages.fetch_add(1, std::memory_order_relaxed);
		uint64_t       cur = m_dcc_watch_diag.max_pages.load(std::memory_order_relaxed);
		const uint64_t np  = pages.size();
		while (np > cur && !m_dcc_watch_diag.max_pages.compare_exchange_weak(cur, np, std::memory_order_relaxed)) {
		}
		return false;
	}
	Common::ScopedLock                         lock {m_dcc_watch_lock};
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	size_t                                     missing = 0;
	for (const auto page: pages) {
		if (!m_dcc_watched_pages.contains(page)) {
			++missing;
		}
	}
	if (m_dcc_watched_pages.size() + missing > MaxDccWatchedPages) {
		extra_aliases = {};
		m_dcc_watch_diag.fail_cap.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	for (const auto page: pages) {
		auto [it, inserted] = m_dcc_watched_pages.try_emplace(page);
		if (inserted) {
			AppendWatchedPage(runs, page);
		}
		auto& targets = it->second.targets;
		if (std::ranges::find(targets, viewed) == targets.end()) {
			targets.push_back(viewed);
		}
	}
	m_dcc_watch_begin.store(m_dcc_watched_pages.begin()->first, std::memory_order_release);
	m_dcc_watch_end.store(m_dcc_watched_pages.rbegin()->first + TRACKER_PAGE_SIZE, std::memory_order_release);
	m_dcc_watch_count.store(m_dcc_watched_pages.size(), std::memory_order_release);
	for (const auto& [begin, span]: runs) {
		m_page_manager.UpdatePageWatchers<true>(begin, span);
	}
	m_dcc_watch_diag.ok.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool TextureCache::IsDccMetadataWatched(GuestRange viewed, const ColorClearWatchAliases& extra_aliases) const {
	if (viewed.size == 0 || !viewed.Valid() || m_dcc_watch_count.load(std::memory_order_acquire) == 0) {
		return false;
	}
	const auto watch_begin     = m_dcc_watch_begin.load(std::memory_order_acquire);
	const auto watch_end       = m_dcc_watch_end.load(std::memory_order_acquire);
	const auto range_in_bounds = [&](GuestRange range) noexcept {
		if (range.size == 0 || !range.Valid()) {
			return false;
		}
		const auto first = Common::AlignDown(range.address, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignUp(range.End(), TRACKER_PAGE_SIZE);
		return first >= watch_begin && end <= watch_end;
	};
	if (!range_in_bounds(viewed)) {
		return false;
	}
	for (uint8_t i = 0; i < extra_aliases.count; ++i) {
		if (!range_in_bounds(extra_aliases.ranges[i])) {
			return false;
		}
	}
	Common::ScopedLock lock {m_dcc_watch_lock};
	const auto         pages_present = [&](GuestRange range) KYTY_REQUIRES(m_dcc_watch_lock) {
		const auto first = Common::AlignDown(range.address, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignUp(range.End(), TRACKER_PAGE_SIZE);
		auto       it    = m_dcc_watched_pages.lower_bound(first);
		for (auto page = first; page < end; page += TRACKER_PAGE_SIZE, ++it) {
			if (it == m_dcc_watched_pages.end() || it->first != page) {
				return false;
			}
		}
		return true;
	};
	if (!pages_present(viewed)) {
		return false;
	}
	for (uint8_t i = 0; i < extra_aliases.count; ++i) {
		if (!pages_present(extra_aliases.ranges[i])) {
			return false;
		}
	}
	return true;
}

void TextureCache::DisarmDccMetadataWatch(uint64_t address, uint64_t size, bool forget_settled) {
	if (size == 0 || m_dcc_watch_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	const auto first   = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto raw_end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	const auto end     = raw_end > UINT64_MAX - (TRACKER_PAGE_SIZE - 1)
	                         ? UINT64_MAX
	                         : Common::AlignUp(raw_end, TRACKER_PAGE_SIZE);
	if (end <= m_dcc_watch_begin.load(std::memory_order_acquire) ||
	    first >= m_dcc_watch_end.load(std::memory_order_acquire)) {
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	std::vector<GuestRange>                    forgotten;
	{
		Common::ScopedLock lock {m_dcc_watch_lock};
		auto it     = m_dcc_watched_pages.lower_bound(first);
		auto it_end = end == UINT64_MAX ? m_dcc_watched_pages.end() : m_dcc_watched_pages.lower_bound(end);
		if (it == it_end) {
			return;
		}
		while (it != it_end) {
			AppendWatchedPage(runs, it->first);
			for (const auto& target: it->second.targets) {
				if (std::ranges::find(forgotten, target) == forgotten.end()) {
					forgotten.push_back(target);
				}
			}
			it = m_dcc_watched_pages.erase(it);
		}
		if (m_dcc_watched_pages.empty()) {
			m_dcc_watch_begin.store(UINT64_MAX, std::memory_order_release);
			m_dcc_watch_end.store(0, std::memory_order_release);
			m_dcc_watch_count.store(0, std::memory_order_release);
		} else {
			m_dcc_watch_begin.store(m_dcc_watched_pages.begin()->first, std::memory_order_release);
			m_dcc_watch_end.store(m_dcc_watched_pages.rbegin()->first + TRACKER_PAGE_SIZE, std::memory_order_release);
			m_dcc_watch_count.store(m_dcc_watched_pages.size(), std::memory_order_release);
		}
		for (const auto& [begin, span]: runs) {
			m_page_manager.UpdatePageWatchers<false>(begin, span);
		}
	}
	if (forget_settled) {
		for (const auto& [begin, span]: runs) {
			ForgetSettledMetadata(begin, span, true);
		}
		for (const auto& target: forgotten) {
			ForgetSettledMetadata(target.address, target.size, true);
		}
	}
}

void TextureCache::ClearDccMetadataWatch() {
	if (m_dcc_watch_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	Common::ScopedLock lock {m_dcc_watch_lock};
	if (m_dcc_watched_pages.empty()) {
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	for (const auto& [page, info]: m_dcc_watched_pages) {
		AppendWatchedPage(runs, page);
	}
	m_dcc_watched_pages.clear();
	m_dcc_watch_begin.store(UINT64_MAX, std::memory_order_release);
	m_dcc_watch_end.store(0, std::memory_order_release);
	m_dcc_watch_count.store(0, std::memory_order_release);
	m_dcc_watch_clear_epoch.fetch_add(1u, std::memory_order_release);
	for (const auto& [begin, span]: runs) {
		m_page_manager.UpdatePageWatchers<false>(begin, span);
	}
}

bool TextureCache::IsTargetCurrent(ImageId id, const ImageInfo& requested) {
	Common::ScopedLock lock {m_lock};
	ImageId last {};
	ForEachImageInRegion(requested.data.address, requested.data.size, [&](ImageId candidate, Image& image) {
		if (SameBacking(image.info, requested, false)) {
			last = candidate;
		}
	});
	const auto* target = m_slot_images.try_get(id);
	if (target == nullptr || !target->registered) {
		return false;
	}
	return last == (SameBacking(target->info, requested, false) ? id : ImageId {});
}

bool TextureCache::HasImageStartingAt(uint64_t address) {
	if (!GuestRange {address, 1}.Valid() || !MayHoldRegisteredPages(address, 1)) {
		return false;
	}
	Common::ScopedLock lock {m_lock};
	bool found = false;
	ForEachImageInRegion(address, 1, [&](ImageId, Image& image) {
		found = found || (image.registered && image.info.data.address == address);
	});
	return found;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	m_registered_4k_pages.AddRange(data.address, data.size, 1);
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
		m_registered_pages.Add(page, 1);
	});
	image.registered = true;
	SyncGpuModifiedPages(image);
	++image.registrations;
	if (PartialDirtyCandidate(image)) {
		image.partial_candidate = true;
		m_partial_candidates.fetch_add(1, std::memory_order_relaxed);
	}
	image.StateChanged();
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	const auto epoch = ++m_image_set_epoch;
	m_image_set_changes[epoch % ImageSetChangeHistory] = {image.info.data.address,
	                                                      image.info.data.size};
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.HeapChanged();
	UntrackImage(id);
	if (image.partial_candidate) {
		image.partial_candidate = false;
		m_partial_candidates.fetch_sub(1, std::memory_order_relaxed);
	}
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
		m_registered_pages.Add(page, -1);
	});
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= std::min(m_total_used_memory, image.AccountedSize());
	image.registered = false;
	SyncGpuModifiedPages(image);
	m_registered_4k_pages.AddRange(image.info.data.address, image.info.data.size, -1);
	const auto epoch = ++m_image_set_epoch;
	m_image_set_changes[epoch % ImageSetChangeHistory] = {image.info.data.address,
	                                                      image.info.data.size};
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
}

uint64_t TextureCache::ImageEpochInRegion(uint64_t address, uint64_t size) {
	Common::ScopedLock lock {m_lock};
	return ImageEpochInRegionUnlocked(address, size);
}

uint64_t TextureCache::ImageEpochInRegionUnlocked(uint64_t address, uint64_t size) const {
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
		return UINT64_MAX;
	}
	uint64_t epoch = 0;
	ForEachPage(address, size, [&](uint64_t page) {
		if (const auto* page_epoch = m_image_page_epochs.Find(page)) {
			epoch = std::max(epoch, *page_epoch);
		}
	});
	return epoch;
}

size_t TextureCache::ExactLookupSlot(const ImageInfo& info) noexcept {
	uint64_t hash = info.data.address * 0x9e3779b97f4a7c15ull;
	hash ^= (info.data.size + static_cast<uint64_t>(info.pixel_format)) * 0xc2b2ae3d27d4eb4full;
	hash ^= (static_cast<uint64_t>(info.extent.width) << 32u | info.extent.height) *
	        0x165667b19e3779f9ull;
	return static_cast<size_t>(hash >> 32u) % ExactLookupWays;
}

void TextureCache::DeleteImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	DisarmLazyReadback(image);
	ReleaseDepthCopies(id);
	ReleaseStencilCopies(id);
	ReleaseDepthFeedbackCopy(id);
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association);
		}
	}
	m_download_images.erase(id);
	image.pending_htile_clear.store(false, std::memory_order_release);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id) {
			m_surface_metas.erase(metadata);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::ReleaseDepthFeedbackCopy(ImageId depth_id) {
	const auto found = m_depth_feedback_copies.find(depth_id);
	if (found == m_depth_feedback_copies.end()) {
		return;
	}
	const auto copy_id = found->second;
	m_depth_feedback_copies.erase(found);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
	} else {
		m_slot_images.erase(copy_id);
	}
}

ImageId TextureCache::CopyDepthForFeedback(ImageId depth_id, const ImageSubresourceRange& range,
                                           vk::ImageAspectFlags aspects) {
	{
		Common::ScopedLock lock {m_lock};
		MaterializeHtileClear(depth_id);
	}
	if (const auto found = m_depth_feedback_copies.find(depth_id);
	    found != m_depth_feedback_copies.end()) {
		const auto& depth = m_slot_images[depth_id].backing;
		const auto& copy  = m_slot_images[found->second].backing;
		if (copy.format != depth.format || copy.extent != depth.extent ||
		    copy.mip_levels != depth.mip_levels || copy.layers != depth.layers ||
		    copy.samples != depth.samples) {
			ReleaseDepthFeedbackCopy(depth_id);
		}
	}
	auto [entry, inserted] = m_depth_feedback_copies.try_emplace(depth_id);
	if (inserted) {
		auto info     = m_slot_images[depth_id].info;
		info.data     = {};
		info.stencil  = {};
		info.metadata = {};
		entry->second = m_slot_images.insert(m_graphics, m_scheduler, info);
		AttachImageVersion(entry->second);
	}
	auto& depth = m_slot_images[depth_id];
	auto& copy  = m_slot_images[entry->second];
	EXIT_IF(range.base_level + range.level_count > depth.backing.mip_levels ||
	        range.base_layer + range.layer_count > depth.backing.layers);
	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	copy.PrepareTransfer(command, depth, range, range, vk::PipelineStageFlagBits2::eCopy);
	std::vector<vk::ImageCopy> copies;
	for (const auto aspect: {vk::ImageAspectFlagBits::eDepth, vk::ImageAspectFlagBits::eStencil}) {
		if (!(aspects & aspect)) {
			continue;
		}
		for (uint32_t level = range.base_level; level < range.base_level + range.level_count;
		     level++) {
			vk::ImageCopy region {};
			region.srcSubresource = {aspect, level, range.base_layer, range.layer_count};
			region.dstSubresource = region.srcSubresource;
			region.extent = vk::Extent3D {std::max(depth.backing.extent.width >> level, 1u),
			                              std::max(depth.backing.extent.height >> level, 1u), 1u};
			copies.push_back(region);
		}
	}
	if (!copies.empty()) {
		command.copyImage(depth.backing.image, depth.TransferSrcLayout(),
		                  copy.backing.image, copy.TransferDstLayout(),
		                  static_cast<uint32_t>(copies.size()), copies.data());
	}
	return entry->second;
}

void TextureCache::FreeImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.IsGpuModified()) {
		NoteDiscardedTarget(id, image);
		for (const auto association: image.stencil_ids) {
			NoteDiscardedTarget(association, m_slot_images[association]);
		}
	}
	image.ClearGpuModified();
	SyncGpuModifiedPages(image);
	DeleteImage(id);
}

void TextureCache::NoteDiscardedTarget(ImageId id, const Image& image) {
	if (!IsTargetImage(image) || image.info.data.Empty() || m_download_images.contains(id) ||
	    m_readback_consumers.contains(ReadbackConsumerKey(image.info))) {
		return;
	}
	m_discarded_targets[m_discarded_next] = {image.info.data.address, image.info.data.End(),
	                                         m_gc_tick};
	m_discarded_next                      = (m_discarded_next + 1) % DiscardedTargetCount;
}

bool TextureCache::IsTargetImage(const Image& image) noexcept {
	return image.usage.render_target || image.info.IsDepth() ||
	       image.info.pixel_format == vk::Format::eS8Uint;
}

bool TextureCache::WasDiscardedTarget(const Image& image) const {
	constexpr uint64_t MaxAgeTicks = 4;
	const auto         begin       = image.info.data.address;
	const auto         end         = image.info.data.End();
	return std::ranges::any_of(m_discarded_targets, [&](const DiscardedTarget& target) {
		return target.end != 0 && target.begin <= begin && end <= target.end &&
		       target.tick + MaxAgeTicks >= m_gc_tick;
	});
}

void TextureCache::PinImage(TableImageRef ref) {
	if (auto* image = ref.Get(m_slot_images); image != nullptr) {
		image->table_pins++;
	}
}

void TextureCache::UnpinImage(TableImageRef ref) {
	if (auto* image = ref.Get(m_slot_images); image != nullptr && image->table_pins != 0) {
		image->table_pins--;
	}
}

void TextureCache::TouchImage(Image& image) {
	if (image.registered && image.lru_tick < m_gc_tick) {
		image.lru_tick = m_gc_tick;
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	RetrackHoles(image);
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		image.track_addr     = image_begin;
		image.track_addr_end = image_end;
		image.StateChanged();
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
		return;
	}
	if (image_begin < image.track_addr) {
		TrackImageHead(id);
	}
	if (image.track_addr_end < image_end) {
		TrackImageTail(id);
	}
}

void TextureCache::TrackImageHead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	if (image_begin == image.track_addr) {
		return;
	}
	if (!image.IsTracked() || image_begin > image.track_addr) {
		EXIT("TextureCache: invalid image head tracking range\n");
	}
	const auto size  = image.track_addr - image_begin;
	image.track_addr = image_begin;
	image.StateChanged();
	m_page_manager.UpdatePageWatchers<true>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_end = image.info.data.End();
	if (image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked() || image.track_addr_end > image_end) {
		EXIT("TextureCache: invalid image tail tracking range\n");
	}
	const auto address   = image.track_addr_end;
	const auto size      = image_end - address;
	image.track_addr_end = image_end;
	image.StateChanged();
	m_page_manager.UpdatePageWatchers<true>(address, size);
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.DropPartialDirty();
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	image.StateChanged();
	if (!image.untracked_holes.empty()) {
		const auto holes = std::move(image.untracked_holes);
		image.untracked_holes.clear();
		auto       cursor = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto end    = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
		for (const auto& [hole_begin, hole_end]: holes) {
			if (cursor < hole_begin) {
				m_page_manager.UpdatePageWatchers<false>(cursor, hole_begin - cursor);
			}
			cursor = std::max(cursor, hole_end);
		}
		if (cursor < end) {
			m_page_manager.UpdatePageWatchers<false>(cursor, end - cursor);
		}
		return;
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImagePages(Image& image, uint64_t begin, uint64_t end) {
	const auto tracked_begin = Common::AlignDown(image.track_addr, TRACKER_PAGE_SIZE);
	const auto tracked_end   = Common::AlignUp(image.track_addr_end, TRACKER_PAGE_SIZE);
	begin = std::max(begin, tracked_begin);
	end   = std::min(end, tracked_end);
	if (begin >= end) {
		return;
	}
	auto cursor = begin;
	for (const auto& [hole_begin, hole_end]: image.untracked_holes) {
		if (hole_end <= cursor) {
			continue;
		}
		if (hole_begin >= end) {
			break;
		}
		if (cursor < hole_begin) {
			m_page_manager.UpdatePageWatchers<false>(cursor, hole_begin - cursor);
		}
		cursor = std::max(cursor, hole_end);
	}
	if (cursor < end) {
		m_page_manager.UpdatePageWatchers<false>(cursor, end - cursor);
	}
	Image::AddRange(image.untracked_holes, begin, end);
	image.StateChanged();
}

void TextureCache::RetrackHoles(Image& image) {
	if (image.untracked_holes.empty()) {
		return;
	}
	if (!image.IsTracked()) {
		EXIT("TextureCache: untracked image keeps page holes\n");
	}
	for (const auto& [hole_begin, hole_end]: image.untracked_holes) {
		m_page_manager.UpdatePageWatchers<true>(hole_begin, hole_end - hole_begin);
	}
	image.untracked_holes.clear();
	image.StateChanged();
}

bool TextureCache::PartialDirtyCandidate(const Image& image) {
	const auto& info = image.info;
	return info.data.size >= PartialDirtyMinSize && !image.depth_id &&
	       image.backing.image != nullptr &&
	       info.metadata.compression == VideoOutCompression::Uncompressed &&
	       !image.usage.render_target && !image.usage.video_out &&
	       (!info.IsDepth() || (info.resources.levels == 1 &&
	                            DepthAspectTransferBytes(info.pixel_format) == info.bytes_per_block &&
	                            Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block)) &&
	       info.LayersTransferable();
}

bool TextureCache::TryInvalidatePartial(Image& image, uint64_t address, uint64_t size,
                                        uint64_t granule) {
	const auto& info = image.info;
	if (!PartialDirtyCandidate(image) || !image.registered || !image.IsTracked() ||
	    image.track_addr != info.data.address || image.track_addr_end != info.data.End() ||
	    !image.CanTakePartialDirty() || image.IsBufferModified() || image.IsGpuModified()) {
		return false;
	}
	const auto base  = info.data.address;
	const auto first = std::max(address, base) - base;
	const auto last  = std::min(address + size, info.data.End()) - base;
	if (first >= last || last - first > info.data.size / PartialUploadMaxShare) {
		return false;
	}
	const auto granule_begin = base + first / granule * granule;
	const auto granule_end =
	    base + std::min(info.data.size, ((last - 1) / granule + 1) * granule);
	const auto page_begin = Common::AlignDown(granule_begin, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(granule_end, TRACKER_PAGE_SIZE);
	image.InvalidateCpuWritePartial(std::max(page_begin, base), std::min(page_end, info.data.End()));
	UntrackImagePages(image, page_begin, page_end);
	return true;
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	if (!image.untracked_holes.empty()) {
		UntrackImage(id);
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	if (!image.untracked_holes.empty()) {
		UntrackImage(id);
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	const auto& info   = image.info;
	if (!info.IsTiled()) {
		if (info.data.size >= LazyReadbackBytes &&
		    !m_readback_consumers.contains(ReadbackConsumerKey(info))) {
			ArmLazyReadback(image);
			return;
		}
		m_download_images.insert(id);
	}
}

uint64_t TextureCache::ReadbackConsumerKey(const ImageInfo& info) noexcept {
	return info.data.address ^ (info.data.size * 0x9e3779b97f4a7c15ull);
}

void TextureCache::ArmLazyReadback(Image& image) {
	if (image.readback_begin != 0) {
		return;
	}
	const auto begin     = Common::AlignDown(image.info.data.address, TRACKER_PAGE_SIZE);
	const auto end       = Common::AlignUp(image.info.data.End(), TRACKER_PAGE_SIZE);
	image.readback_begin = begin;
	image.readback_end   = end;
	m_lazy_readback_pages.AddRange(begin, end - begin, 1);
	m_lazy_images.fetch_add(1, std::memory_order_release);
	m_page_manager.UpdatePageWatchers<true, true>(begin, end - begin);
}

void TextureCache::DisarmLazyReadback(Image& image) {
	if (image.readback_begin == 0) {
		return;
	}
	const auto begin     = image.readback_begin;
	const auto end       = image.readback_end;
	image.readback_begin = 0;
	image.readback_end   = 0;
	m_page_manager.UpdatePageWatchers<false, true>(begin, end - begin);
	m_lazy_images.fetch_sub(1, std::memory_order_release);
	m_lazy_readback_pages.AddRange(begin, end - begin, -1);
}

bool TextureCache::ReadbackArmedIn(const Image& image, uint64_t address, uint64_t size) noexcept {
	return image.readback_begin != 0 && image.readback_begin < address + size &&
	       address < image.readback_end;
}

bool TextureCache::HasArmedReadback(uint64_t address, uint64_t size) {
	if (size == 0 || m_lazy_images.load(std::memory_order_acquire) == 0 ||
	    !MayHoldLazyReadbackPages(address, size)) {
		return false;
	}
	const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	bool       armed      = false;
	ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId, Image& image) {
		armed = ReadbackArmedIn(image, address, size);
		return armed;
	});
	return armed;
}

void TextureCache::FlushLazyReadback(uint64_t address, uint64_t size) {
	if (size == 0 || m_lazy_images.load(std::memory_order_acquire) == 0 ||
	    !MayHoldLazyReadbackPages(address, size)) {
		return;
	}
	std::vector<std::pair<ImageId, uint64_t>> armed;
	{
		Common::ScopedLock lock {m_lock};
		const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
		ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId id, Image& image) {
			if (ReadbackArmedIn(image, address, size)) {
				armed.emplace_back(id, image.serial);
			}
		});
	}
	if (armed.empty()) {
		return;
	}
	m_scheduler.Context().GetGpu().SendUrgentCommandSync(
	    [this, armed = std::move(armed)] { FlushLazyImages(armed); }, false);
}

void TextureCache::FlushLazyImages(std::span<const std::pair<ImageId, uint64_t>> images) {
	bool downloaded = false;
	{
		Common::ScopedLock lock {m_lock};
		for (const auto& [id, serial]: images) {
			auto* image = m_slot_images.try_get(id);
			if (image == nullptr || image->serial != serial || image->readback_begin == 0) {
				continue;
			}
			m_readback_consumers.insert(ReadbackConsumerKey(image->info));
			if (image->IsGpuModified() && DownloadImageMemory(id)) {
				downloaded = true;
			}
		}
	}
	if (downloaded) {
		KYTY_FRAME_STAGE(Writeback);
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
	}
	Common::ScopedLock lock {m_lock};
	for (const auto& [id, serial]: images) {
		if (auto* image = m_slot_images.try_get(id); image != nullptr && image->serial == serial) {
			DisarmLazyReadback(*image);
		}
	}
}

void TextureCache::ValidateImageViewDesc(const ImageDesc& desc) const {
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	MaterializeHtileClear(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

static bool RefreshesAsCopySource(const Image& image) {
	return image.info.samples == 1 && image.backing.samples == 1 &&
	       image.info.metadata.compression == VideoOutCompression::Uncompressed;
}

static bool DepthColorCopyCompatible(vk::Format depth, vk::Format color) {
	switch (depth) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint:
			return color == vk::Format::eR16Sfloat || color == vk::Format::eR16Unorm ||
			       color == vk::Format::eR16Snorm || color == vk::Format::eR16Uint ||
			       color == vk::Format::eR16Sint;
		case vk::Format::eD32Sfloat:
		case vk::Format::eD32SfloatS8Uint:
			return color == vk::Format::eR32Sfloat || color == vk::Format::eR32Uint ||
			       color == vk::Format::eR32Sint;
		default: return false;
	}
}

bool TextureCache::CopyDepthColor(Image& destination, Image& source) {
	if (!m_graphics.maintenance8_enabled || source.backing.samples != destination.backing.samples ||
	    source.info.IsDepth() == destination.info.IsDepth()) {
		return false;
	}
	auto& depth = source.info.IsDepth() ? source : destination;
	auto& color = source.info.IsDepth() ? destination : source;
	if (!DepthColorCopyCompatible(depth.backing.format, color.backing.format)) {
		return false;
	}
	if (BlitHelper::CanCopyDepthColor(depth, color)) {
		if (destination.info.IsDepth()) {
			m_blit_helper.CopyColorToDepth(color, depth);
		} else {
			m_blit_helper.CopyDepthToColor(depth, color);
		}
		return true;
	}
	destination.CopyImage(source);
	return true;
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	const bool source_wide = DepthAspectTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide == (DepthAspectTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	SyncGpuModifiedPages(destination);
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (IsR8AtomicAlias(destination.info, source.info)) {
		EXIT_IF(!SameR8GuestLayout(destination.info, source.info));
		const auto copies = source.info.BufferCopies(0);
		const auto size = source.info.LinearSize();
		auto guest = m_tiler.GetScratchBuffer(size);
		if (IsPromotedR8(source.info)) {
			auto host = m_tiler.GetScratchBuffer(R8HostBytes(size), guest.buffer);
			const auto host_copies = R8HostCopies(copies);
			source.Download(host_copies, host.buffer, host.offset, host.size);
			ConvertR8Copies(m_tiler, host, guest, copies, TileManager::R8Direction::Demote);
		} else {
			source.Download(copies, guest.buffer, guest.offset, guest.size);
		}
		if (IsPromotedR8(destination.info)) {
			auto host = m_tiler.GetScratchBuffer(R8HostBytes(size), guest.buffer);
			ConvertR8Copies(m_tiler, guest, host, copies, TileManager::R8Direction::Promote);
			const auto host_copies = R8HostCopies(copies);
			destination.Upload(host_copies, host.buffer, host.offset, host.size);
		} else {
			destination.Upload(copies, guest.buffer, guest.offset, guest.size);
		}
	} else if (!CopyD16(destination, source) && !CopyDepthColor(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	FinishReplacementCopy(destination, source_id);
	destination.ClearBufferModified();
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	FinishReplacementCopy(destination, source_id);
}

void TextureCache::FinishReplacementCopy(Image& destination, ImageId source_id) {
	const auto& source = m_slot_images[source_id];
	if (!source.IsGpuModified()) {
		return;
	}
	const uint64_t own = destination.IsGpuModified() ? destination.gpu_write_sequence : 0;
	destination.MarkGpuModified();
	SyncGpuModifiedPages(destination);
	destination.gpu_write_sequence = std::max(own, source.gpu_write_sequence);
	if (source.readback_begin != 0 || m_download_images.contains(source_id)) {
		(void)DownloadImageMemory(source_id);
	}
}

static bool RetainsCachedDepthLayout(const ImageInfo& requested, const Image& cached) {
	return
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.bytes_per_block == cached.info.bytes_per_block &&
	    requested.data.address == cached.info.data.address &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 && cached.info.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() && !requested.HasMetadata() &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
}

static bool CanSnapshotBoundDepth(const ImageInfo& requested, const Image& cached) {
	const auto& depth = cached.info;
	return cached.binding.is_target && depth.IsDepth() && !depth.HasStencil() &&
	       !requested.IsDepth() && !requested.IsBlock() && !requested.HasMetadata() &&
	       !requested.HasStencil() && cached.backing.samples == 1 && requested.samples == 1 &&
	       depth.tile_mode == requested.tile_mode && depth.extent == requested.extent &&
	       depth.type == requested.type && depth.pitch == requested.pitch &&
	       depth.bytes_per_block == requested.bytes_per_block &&
	       depth.GetColorTransform() == requested.GetColorTransform() &&
	       !IsSupportedSampledDepthFormat(depth.pixel_format, requested.pixel_format) &&
	       ((depth.data == requested.data && depth.resources == requested.resources) ||
	        RetainsCachedDepthLayout(requested, cached));
}

static bool KeepsBoundDepth(TextureCache::BindingType binding, const Image& cached) {
	return (binding == TextureCache::BindingType::Texture ||
	        binding == TextureCache::BindingType::Storage) &&
	       cached.registered && cached.binding.is_target && !cached.depth_id &&
	       cached.info.IsDepth();
}

static ImageId NullForBoundDepth(const TextureCache::ImageDesc& desc, const Image& depth) {
	const auto& requested = desc.info;
	char        detail[256];
	std::snprintf(detail, sizeof(detail),
	              "%s 0x%016" PRIx64 " format %d %ux%u %ux%u%s over depth 0x%016" PRIx64
	              " format %d %ux%u %ux%u",
	              desc.type == TextureCache::BindingType::Storage ? "storage" : "texture",
	              requested.data.address, static_cast<int>(requested.pixel_format),
	              requested.extent.width, requested.extent.height, requested.resources.levels,
	              requested.resources.layers, desc.heap ? " heap" : "", depth.info.data.address,
	              static_cast<int>(depth.info.pixel_format), depth.info.extent.width,
	              depth.info.extent.height, depth.info.resources.levels,
	              depth.info.resources.layers);
	Common::HackNotice::Report("view that would replace the bound depth target bound as null image",
	                           "TextureCache::FindImageImpl", 0,
	                           static_cast<uint64_t>(desc.type), detail, false);
	return {};
}

static bool SampledDepthGrows(const ImageInfo& requested, TextureCache::BindingType binding,
                              const Image& cached) {
	const auto& depth = cached.info;
	const bool  same_depth =
	    requested.IsDepth() && (requested.pixel_format == depth.pixel_format ||
	                            requested.guest_format == depth.guest_format);
	const bool depth_view =
	    !requested.IsDepth() && IsSupportedSampledDepthFormat(depth.pixel_format, requested.pixel_format);
	return binding == TextureCache::BindingType::Texture && cached.registered && depth.IsDepth() &&
	       !cached.depth_id && (same_depth || depth_view) && !depth.HasStencil() &&
	       !requested.HasStencil() && !requested.HasMetadata() && requested.type == depth.type &&
	       !requested.IsVolume() && !depth.IsVolume() && requested.samples == 1 && depth.samples == 1 &&
	       cached.backing.samples == 1 && requested.extent == depth.extent &&
	       requested.bytes_per_block == depth.bytes_per_block &&
	       requested.resources.levels >= depth.resources.levels &&
	       requested.resources.layers >= depth.resources.layers && requested.resources != depth.resources &&
	       (depth.metadata.kind == ImageMetadataKind::None ||
	        (depth.metadata.kind == ImageMetadataKind::Htile &&
	         requested.resources.layers == depth.resources.layers));
}

static ImageInfo GrownDepthInfo(const ImageInfo& requested, const ImageInfo& depth) {
	auto grown         = requested;
	grown.pixel_format = depth.pixel_format;
	grown.guest_format = depth.guest_format;
	grown.metadata     = depth.metadata;
	return grown;
}

static bool DepthTargetOutgrows(const ImageInfo& requested, const Image& cached) {
	return requested.extent.width > cached.info.extent.width ||
	       requested.extent.height > cached.info.extent.height;
}

bool TextureCache::DepthOverlapNeedsRecreate(const ImageInfo& requested, BindingType binding,
                                             const Image& cached) {
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return false;
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	const bool color_view_of_depth =
	    cached.info.IsDepth() && !requested.IsDepth() &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format) &&
	    !(cached.info.HasStencil() && ImageViewOps::IsStencilViewFormat(requested.pixel_format));
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= color_view_of_depth;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			recreate |= DepthTargetOutgrows(requested, cached);
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	return recreate;
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, const ImageDesc& desc,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool retain_cached_layout = RetainsCachedDepthLayout(requested, cached);
	if (!DepthOverlapNeedsRecreate(requested, desc.type, cached)) {
		return cached_id;
	}
	const bool outgrown = desc.type == BindingType::DepthTarget && cached.info.IsDepth() &&
	                      DepthTargetOutgrows(requested, cached);
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data       = cached.info.data;
		info.resources  = cached.info.resources;
		info.mip_layout          = cached.info.mip_layout;
		info.tiling              = cached.info.tiling;
		info.tiled_slice_stride  = cached.info.tiled_slice_stride;
		info.linear_slice_stride = cached.info.linear_slice_stride;
		info.first_tail_level    = cached.info.first_tail_level;
	}
	info.htile_initial_clear  = false;
	auto replacement_id = UnparkImage(info);
	if (!replacement_id) {
		replacement_id = InsertImage(info, desc.Allocation());
	}
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	replacement.StateChanged();
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
		cached.StateChanged();
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (cached.info.metadata.kind == ImageMetadataKind::Htile &&
	    replacement.info.metadata.kind == ImageMetadataKind::Htile &&
	    replacement.info.metadata.range.address == cached.info.metadata.range.address) {
		const auto meta = m_surface_metas.find(cached.info.metadata.range.address);
		if (meta != m_surface_metas.end() && meta->second.owner == cached_id) {
			cached.pending_htile_clear.store(false, std::memory_order_release);
			meta->second.owner = replacement_id;
			SyncPendingHtileClear(replacement, meta->second);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (cached.depth_id || cached.backing.samples != 1 || replacement.backing.samples != 1 ||
	    outgrown || cached.AccountedSize() > MaxParkedBytes) {
		FreeImage(cached_id);
	} else {
		ParkImage(cached_id);
	}
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

static bool Writes(TextureCache::BindingType binding) {
	using Binding = TextureCache::BindingType;
	return binding == Binding::Storage || binding == Binding::RenderTarget ||
	       binding == Binding::DepthTarget;
}

static bool NeedsResolve(const ImageInfo& requested, TextureCache::BindingType binding,
                         const Image& cached) {
	return (requested.data.address == cached.info.data.address || Writes(binding) ||
	        cached.IsGpuModified()) &&
	       Matches(requested, cached.info);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainRange(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	cache.SyncGpuModifiedPages(image);
	image.MarkBufferModified();
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) KYTY_REQUIRES(cache.m_lock) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cached.StateChanged();
	cache.FreeImage(cached_id);
}

}

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         const ImageDesc& desc, ImageId cached_id,
                                                         ImageId merged_id, bool speculative) {
	const auto binding = desc.type;
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	if ((IsPromotedR8(requested) || IsPromotedR8(cached.info)) && speculative) {
		static std::atomic_bool reported {false};
		if (!reported.exchange(true, std::memory_order_relaxed)) {
			LOGF("TextureCache: a speculative image on the bytes of an 8-bit atomic image held in 32-bit texels "
			     "(0x%016" PRIx64 ") that the 32-bit image cannot serve is bound as a null image\n",
			     requested.data.address);
		}
		return {.rejected = true, .incompatible = true};
	}
	if (IsPromotedR8(requested) || IsPromotedR8(cached.info)) {
		auto*      merged = merged_id ? &m_slot_images[merged_id] : nullptr;
		const bool held   = cached.binding.is_bound || cached.binding.is_target || cached.depth_id ||
		                  (merged != nullptr && (merged->binding.is_bound || merged->binding.is_target));
		if (!held && !merged_id && IsR8AtomicAlias(requested, cached.info) &&
		    SameR8GuestLayout(requested, cached.info)) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		const bool publishable = (!cached.SafeToDownload() || CanDownload(cached)) &&
		                         (merged == nullptr || !merged->SafeToDownload() || CanDownload(*merged));
		if (held || !publishable) {
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				LOGF("TextureCache: an image on the bytes of an 8-bit atomic image held in 32-bit texels "
				     "(0x%016" PRIx64 ") is bound as a null image: %s\n",
				     requested.data.address,
				     held ? "the other image is bound by the same command" : "the other image cannot be written back");
			}
			return {.rejected = true, .incompatible = true};
		}
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && !cached.IsMaybeCpuDirty() && BcAlias::NeedsResolve(requested, binding, cached)) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool keep_bound     = KeepsBoundDepth(binding, cached);
	const bool safe_to_delete = !keep_bound && cached.table_pins == 0 &&
	                            m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (speculative && (cached.info.IsDepth() || requested.IsDepth()) &&
		    DepthOverlapNeedsRecreate(requested, binding, cached)) {
			if (!keep_bound && SampledDepthGrows(requested, binding, cached)) {
				return {ResolveDepthOverlap(GrownDepthInfo(requested, cached.info), desc, cached_id)};
			}
			const bool depth_copy =
			    binding == BindingType::Texture && requested.IsDepth() && !cached.info.IsDepth() &&
			    requested.type == cached.info.type &&
			    requested.IsVolume() == cached.info.IsVolume() && requested.samples == 1 &&
			    cached.info.samples == 1 && !requested.HasStencil() && !requested.HasMetadata() &&
			    requested.resources.levels <= cached.info.resources.levels &&
			    requested.resources.layers <= cached.info.resources.layers;
			return {.rejected = true, .depth_source = depth_copy ? cached_id : ImageId {}};
		}
		if (keep_bound && DepthOverlapNeedsRecreate(requested, binding, cached)) {
			return {.rejected = true, .bound_depth = true};
		}
		if (const auto depth_id = ResolveDepthOverlap(requested, desc, cached_id)) {
			return {depth_id};
		}
		if (requested.tile_mode != cached.info.tile_mode ||
		    (requested.resources == cached.info.resources &&
		     !std::equal(requested.mip_layout.begin(), requested.mip_layout.end(),
		                 cached.info.mip_layout.begin(),
		                 [](const ImageMipInfo& left, const ImageMipInfo& right) {
			                 return left.offset == right.offset && left.size == right.size &&
			                        left.pitch == right.pitch && left.height == right.height &&
			                        left.tail_x == right.tail_x && left.tail_y == right.tail_y &&
			                        left.surface_z == right.surface_z;
		                 }))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources &&
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format) &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		if (requested.pixel_format == cached.info.pixel_format &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		if (desc.candidate) {
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				LOGF("TextureCache: a T# candidate that overlaps another image at its address "
				     "(%ux%u over %ux%u at 0x%016" PRIx64 ") is bound as a null image\n",
				     requested.resources.levels, requested.resources.layers,
				     cached.info.resources.levels, cached.info.resources.layers,
				     requested.data.address);
			}
			return {.rejected = true};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	const int32_t requested_mip = requested.MipOf(cached.info);
	if (requested_mip >= 0) {
		const int32_t layer = requested.SliceOf(cached.info, requested_mip);
		return {cached_id, requested_mip, layer};
	}

	const int32_t mip = cached.info.MipOf(requested);
	if (mip >= 0) {
		if (keep_bound) {
			return {.rejected = true, .bound_depth = true};
		}
		const int32_t layer = cached.info.SliceOf(requested, mip);
		if (!merged_id) {
			return {ExpandImage(requested, cached_id, desc.Allocation())};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		cached.StateChanged();
		m_slot_images[merged_id].StateChanged();
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id, ImageAllocation allocation) {
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info, allocation);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
		source.StateChanged();
	}
	if (IsR8AtomicAlias(info, source.info)) {
		m_slot_images[expanded_id].RefreshComplete();
		SyncGpuModifiedPages(m_slot_images[expanded_id]);
	} else {
		InitializeImage(expanded_id);
	}
	const int32_t mip = source.info.MipOf(info);
	const int32_t layer = source.info.SliceOf(info, mip);
	if (IsR8AtomicAlias(info, source.info)) {
		CopyImage(expanded_id, source_id);
	} else if (layer >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		auto       linear = m_tiler.Detile(source.Handle(), source_offset, info);
		if (IsPromotedR8(info)) {
			if (info.IsTiled()) {
				linear.size = Common::AlignUp(linear.size, uint64_t {4});
			} else {
				EXIT_IF(source_offset > source.Size());
				linear.size = source.Size() - source_offset;
				const auto guest_size = info.LinearSize();
				EXIT_IF(guest_size > linear.size);
				if (!HasR8WordCapacity(linear, guest_size)) {
					auto staged = m_tiler.GetScratchBuffer(guest_size, linear.buffer);
					CopyR8Buffer(m_scheduler, linear.buffer, linear.offset, staged.buffer,
					             staged.offset, guest_size, true);
					linear = staged;
				}
			}
			const auto copies = info.BufferCopies(0);
			auto promoted = m_tiler.GetScratchBuffer(R8HostBytes(info.LinearSize()), linear.buffer);
			ConvertR8Copies(m_tiler, linear, promoted, copies, TileManager::R8Direction::Promote);
			const auto host_copies = R8HostCopies(copies);
			destination.Upload(host_copies, promoted.buffer, promoted.offset, promoted.size);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes,
			                           info.LinearSize());
			return;
		}
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.linear_slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = image.depth_id ? 1u : DepthAspectTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		SyncGpuModifiedPages(image);
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload && !image.IsBufferModified() && image.write_count == 0 && !image.depth_id &&
	    IsTargetImage(image) && WasDiscardedTarget(image)) {
		image.RefreshComplete();
		SyncGpuModifiedPages(image);
		return;
	}
	if (upload && image.IsPartiallyCpuDirty() && UploadImageLayers(image)) {
		image.RefreshComplete();
		SyncGpuModifiedPages(image);
		return;
	}
	if (upload) {
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainRangeForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		UploadImage(image, *source, source_offset);
		image.ClearBufferModified();
		if (image.ConsumeGpuOverwrittenByCpu()) {
			image.ClearGpuModified();
		}
	}
	image.RefreshComplete();
	SyncGpuModifiedPages(image);
}

bool TextureCache::UploadImageLayers(Image& image) {
	const auto& info = image.info;
	if (!image.IsPartiallyCpuDirty() || image.IsMaybeCpuDirty() || image.IsBufferModified() ||
	    image.depth_id || !PartialDirtyCandidate(image)) {
		return false;
	}
	const uint32_t       layers = info.resources.layers;
	const uint64_t       slice  = info.tiled_slice_stride;
	const uint64_t       base   = info.data.address;
	std::vector<uint8_t> dirty(layers, 0);
	uint32_t             dirty_layers = 0;
	for (const auto& [begin, end]: image.CpuDirtyRanges()) {
		if (begin >= end || begin < base || end > info.data.End()) {
			return false;
		}
		const auto first = static_cast<uint32_t>((begin - base) / slice);
		const auto last  = static_cast<uint32_t>((end - 1 - base) / slice);
		for (auto layer = first; layer <= last && layer < layers; layer++) {
			dirty_layers += dirty[layer] == 0 ? 1u : 0u;
			dirty[layer] = 1;
		}
	}
	if (static_cast<uint64_t>(dirty_layers) * slice > info.data.size / PartialUploadMaxShare) {
		return false;
	}
	const auto chunk_layers =
	    static_cast<uint32_t>(std::max<uint64_t>(1, PartialUploadChunk / slice));
	for (uint32_t layer = 0; layer < layers;) {
		if (dirty[layer] == 0) {
			layer++;
			continue;
		}
		uint32_t count = 1;
		while (layer + count < layers && dirty[layer + count] != 0 && count < chunk_layers) {
			count++;
		}
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainRangeForImage(base + slice * layer, slice * count);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		auto linear =
		    m_tiler.DetileLayers(source->Handle(), source_offset, info, layer, count);
		if (IsPromotedR8(info)) {
			linear.size = Common::AlignUp(linear.size, uint64_t {4});
			const auto copies = info.BufferCopiesLayers(layer, count, 0);
			auto promoted = m_tiler.GetScratchBuffer(
			    R8HostBytes(info.LayerRunLinearLayout(count).size), linear.buffer);
			ConvertR8Copies(m_tiler, linear, promoted, copies, TileManager::R8Direction::Promote);
			const auto host_copies = R8HostCopies(copies);
			image.Upload(host_copies, promoted.buffer, promoted.offset, promoted.size);
		} else {
			const auto copies = info.BufferCopiesLayers(layer, count, linear.offset);
			image.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		layer += count;
	}
	return true;
}

static bool HasSoleBacking(GuestRange range) {
	uint64_t stamp = 0;
	return LibKernel::Memory::SoleBackingStamp(range.address, range.size, &stamp) ==
	       LibKernel::Memory::BackingShare::Sole;
}

static bool FullyWatched(const Image& image) {
	return image.registered && image.track_addr == image.info.data.address &&
	       image.track_addr_end == image.info.data.End() && image.untracked_holes.empty();
}

static uint64_t TrackedCpuEpoch(BufferCache& buffers, PageManager& pages, GuestRange range) {
	const auto epoch = buffers.CpuModificationEpoch(range.address, range.size);
	if (epoch == 0 || pages.HasHotPages() || buffers.IsRegionCpuDirty(range.address, range.size)) return 0;
	return epoch;
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	uint64_t serial = 0;
	GuestRange image_data {};
	bool       promoted_r8  = false;
	vk::Format clear_format = view.format;
	{
		Common::ScopedLock lock {m_lock};
		auto& image         = m_slot_images[id];
		serial = image.serial;
		image_data   = image.info.data;
		promoted_r8  = IsPromotedR8(image.info);
		clear_format = promoted_r8 ? image.backing.format : view.format;
		bool erased = false;
		if (const auto meta = m_surface_metas.find(range.address); meta != m_surface_metas.end()) {
			if (auto* owner = m_slot_images.try_get(meta->second.owner)) {
				owner->pending_htile_clear.store(false, std::memory_order_release);
			}
			m_surface_metas.erase(meta);
			erased = true;
		}
		const bool meta_changed =
		    !CoversColorMetadataSurface(image.info, image.color_metadata_base, desc.info);
		if (erased || meta_changed) {
			if (meta_changed) {
				const auto& existing = image.info.metadata;
				const auto  mapped   = MapColorMetadataSubresource(image.info, desc.info);
				const bool  merge_color_meta =
				    mapped.has_value() && image.color_metadata_base.has_value() &&
				    *image.color_metadata_base == mapped->canonical_base &&
				    existing.kind == desc.info.metadata.kind &&
				    existing.compression == desc.info.metadata.compression &&
				    existing.range.Valid() && desc.info.metadata.range.Valid() &&
				    existing.range.address >= mapped->canonical_base &&
				    existing.range.End() <= mapped->canonical_base + mapped->total_size &&
				    existing.range.address <= desc.info.metadata.range.End() &&
				    desc.info.metadata.range.address <= existing.range.End();
				if (merge_color_meta) {
					const auto begin =
					    std::min(existing.range.address, desc.info.metadata.range.address);
					const auto end =
					    std::max(existing.range.End(), desc.info.metadata.range.End());
					image.info.metadata       = desc.info.metadata;
					image.info.metadata.range = {begin, end - begin};
				} else {
					image.info.metadata       = desc.info.metadata;
					image.color_metadata_base = mapped ? std::optional<uint64_t> {mapped->canonical_base}
					                                   : std::nullopt;
				}
				image.ContentChanged();
			}
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto clear_view = ComputeColorClearView(desc, metadata_base_layer);
	if (clear_view.error == ColorClearViewError::InvalidBlocks) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	if (clear_view.error == ColorClearViewError::ExceedsSlices) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	if (clear_view.mip_size == 0) {
		return;
	}
	const auto slice_size  = clear_view.slice_size;
	const auto mip_size    = clear_view.mip_size;
	const auto image_first = clear_view.image_first;
	const auto count       = clear_view.count;
	const auto viewed      = clear_view.viewed;
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	const ColorClearKey key {
	    serial, viewed, slice_size, desc.info.metadata.clear_word, image_first, count, view.base_level,
	    view.format, desc.info.guest_format, desc.info.metadata.kind, desc.type, desc.info.IsDepth(),
	    desc.info.metadata.dcc_alpha_msb, desc.info.metadata.clear_register_valid, desc.candidate};
	auto& memo = (*m_clear_memos)[ColorClearMemoSlot(id, view.base_level, image_first, count, view.format,
	                                                 desc.type, desc.candidate, m_clear_memos->size())];
	const auto clear_epoch = ColorClearEpoch();
	const auto mapping = LibKernel::Memory::BackingEpoch();
	std::optional<bool> kept_backing;
	const auto backing_kept = [&]() {
		if (!kept_backing) {
			kept_backing = ColorClearBackingKept(memo.mapping, memo.has_stamps, memo.viewed_stamp,
			                                     memo.image_stamp, viewed, image_data, mapping);
		}
		return *kept_backing;
	};
	const bool gpu_owned = m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size);
	const auto cur_hot_gen = m_page_manager.HotPromotionCount();
	bool       reuse_viewed_sole  = false;
	bool       viewed_sole_cached = false;
	bool       can_path_a         = false;
	bool       can_watched_path   = false;
	uint64_t   saved_cpu_epoch    = 0;
	uint64_t   saved_clear_epoch  = 0;
	ColorClearWatchAliases saved_aliases {};
	{
		Common::ScopedLock lock {m_lock};
		if (memo.key.serial == serial && memo.key.viewed == viewed && memo.has_stamps && backing_kept()) {
			reuse_viewed_sole  = true;
			viewed_sole_cached = memo.viewed_sole;
		}
		const bool base_memo_ok = !gpu_owned && memo.key == key &&
		                          m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, viewed.address, viewed.size) &&
		                          backing_kept() && LibKernel::Memory::BackingEpoch() == mapping;
		if (base_memo_ok && memo.has_stamps && memo.watched && memo.hot_gen == cur_hot_gen &&
		    !m_page_manager.HasHotPages() && memo.watch_aliases.size() <= ColorClearWatchAliases::Max) {
			bool aliases_unwritten = true;
			for (const auto& alias: memo.watch_aliases) {
				if (!m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, alias.address, alias.size)) {
					aliases_unwritten = false;
					break;
				}
			}
			if (aliases_unwritten) {
				for (const auto& alias: memo.watch_aliases) {
					saved_aliases.ranges[saved_aliases.count++] = alias;
				}
				can_watched_path  = true;
				saved_clear_epoch = memo.clear_epoch;
			}
		}
		if (base_memo_ok && memo.sole_backing && memo.cpu_epoch != 0) {
			can_path_a        = true;
			saved_cpu_epoch   = memo.cpu_epoch;
			saved_clear_epoch = memo.clear_epoch;
		}
	}
	if ((can_path_a || can_watched_path) && !ColorClearEpochKept(saved_clear_epoch, clear_epoch, viewed)) {
		can_path_a       = false;
		can_watched_path = false;
	}
	const bool watched_fast = can_watched_path && !m_page_manager.HasHotPages() &&
	                          m_page_manager.HotPromotionCount() == cur_hot_gen &&
	                          IsDccMetadataWatched(viewed, saved_aliases);
	const auto cpu_epoch =
	    (!watched_fast && !gpu_owned && (!reuse_viewed_sole || viewed_sole_cached))
	        ? TrackedCpuEpoch(m_buffer_cache, m_page_manager, viewed)
	        : 0;
	std::vector<uint8_t> codes;
	if (watched_fast || (can_path_a && cpu_epoch != 0 && cpu_epoch == saved_cpu_epoch)) {
		const auto gpu_gen = m_buffer_cache.GpuWriteGeneration();
		Common::ScopedLock lock {m_lock};
		const auto& image = m_slot_images[id];
		bool        match = watched_fast ? (memo.watched && memo.hot_gen == cur_hot_gen)
		                                 : (memo.sole_backing && memo.cpu_epoch == cpu_epoch);
		if (match && watched_fast) {
			for (const auto& alias: memo.watch_aliases) {
				if (!m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, alias.address, alias.size)) {
					match = false;
					break;
				}
			}
		}
		if (match && m_settled.Epoch() == clear_epoch &&
		    (memo.clear_epoch == saved_clear_epoch || memo.clear_epoch == clear_epoch) && memo.key == key &&
		    m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, viewed.address, viewed.size) &&
		    backing_kept() && LibKernel::Memory::BackingEpoch() == mapping) {
			memo.mapping     = mapping;
			memo.clear_epoch = clear_epoch;
			if (memo.settled) {
				memo.gpu_epoch = gpu_gen;
				return;
			}
			if (memo.applied_clear && FullyWatched(image) && !image.IsCpuDirty() && !image.IsBufferModified() &&
			    image.IsGpuModified() && memo.content_version == image.ContentVersion() &&
			    m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, image_data.address, image_data.size)) {
				memo.gpu_epoch = gpu_gen;
				return;
			}
			codes = memo.codes;
		}
	}
	const bool expand         = desc.type != BindingType::VideoOut && !desc.candidate;
	const bool disjoint       = image_data.End() <= viewed.address || viewed.End() <= image_data.address;
	const bool viewed_is_sole = reuse_viewed_sole ? viewed_sole_cached : HasSoleBacking(viewed);
	const bool independent    = disjoint && viewed_is_sole;
	const bool tracked        = independent && cpu_epoch != 0;
	const bool promoted_r8_alias = promoted_r8 && !IsPromotedR8(desc.info);
	ImageDesc  decode_desc_storage {};
	if (promoted_r8_alias) {
		decode_desc_storage                  = desc;
		decode_desc_storage.view_info.format = desc.info.pixel_format;
	}
	const ImageDesc& decode_desc = promoted_r8_alias ? decode_desc_storage : desc;
	const auto       normalize_promoted_r8_clear = [&](uint8_t code, vk::ClearColorValue& color) {
		if (promoted_r8_alias) {
			if (code != 0x00 && desc.info.pixel_format == vk::Format::eR8Unorm) {
				color.uint32 = std::array<uint32_t, 4> {color.float32[0] != 0.0f ? 0xffu : 0u, 0u, 0u, 0u};
			} else {
				color.uint32 = std::array<uint32_t, 4> {0u, 0u, 0u, 0u};
			}
		}
	};
	if (tracked || (!gpu_owned && !expand && disjoint)) NoteSettledMetadata(viewed);
	if (gpu_owned) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(decode_desc, static_cast<uint8_t>(key << 4u),
			                     clears[key].clearValue.color)) {
				normalize_promoted_r8_clear(static_cast<uint8_t>(key << 4u), clears[key].clearValue.color);
				keys |= 1u << key;
			}
		}
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip_size, keys);
		}
		if (checked) {
			return;
		}
		{
			Common::ScopedLock lock {m_lock};
			auto&            image = m_slot_images[id];
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(clear_format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainRange(viewed.address, viewed.size, expand);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip_size, keys);
				}
				const auto command = m_scheduler.Current().Handle();
				const auto area    = BeginColorRendering(image, clear_format, view.base_level,
				                                         image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				const auto had_gpu_content = image.HasGpuContent();
				command.endRendering();
				CommitGpuWrite(image);
				if (desc.candidate && desc.type == BindingType::Texture && !had_gpu_content) {
					image.MarkDccClearOnly();
				}
				return;
			}
		}
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	std::vector<uint8_t> bytes;
	const bool promoted_r8_dcc = promoted_r8 && desc.info.metadata.kind == ImageMetadataKind::Dcc;
	const auto read_code = [&](uint32_t slice, vk::ClearValue& clear) -> uint8_t {
		bool readable = true;
		const auto code = ReadUniformColorClearCode(decode_desc, run(slice), mip_size, bytes, clear, readable);
		if (!readable) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		if (code != 0xff) {
			normalize_promoted_r8_clear(code, clear.color);
		}
		if (promoted_r8_dcc && code == 0xff && !UncompressedColorCodes(run(slice), mip_size, bytes)) {
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				LOGF("TextureCache: the DCC metadata of an 8-bit atomic image (0x%016" PRIx64
				     ") holds codes that are neither one clear code nor uncompressed: its texels are read as "
				     "uncompressed, as for other formats\n",
				     desc.info.data.address);
			}
		}
		return code;
	};
	const auto consume = [&](uint32_t slice) {
		m_buffer_cache.InvalidateMemory(run(slice), bytes.size());
		LibKernel::Memory::WriteBacking(run(slice), bytes.data(), bytes.size());
	};
	if (expand && !independent) {
		for (uint32_t slice = 0; slice < count; ++slice) {
			vk::ClearValue clear {};
			if (read_code(slice, clear) == 0xff) continue;
			{
				Common::ScopedLock lock {m_lock};
				const auto& image = m_slot_images[id];
				const bool depth = image.info.IsDepth();
				if (depth) clear.depthStencil = {clear.color.float32[0], 0u};
				ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : clear_format,
				           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
				            view.base_level, 1, image_first + slice, 1}, clear);
			}
			bytes.assign(mip_size, uint8_t {0xff});
			consume(slice);
		}
		return;
	}
	if (codes.empty()) {
		codes.resize(count);
		for (uint32_t slice = 0; slice < count; ++slice) {
			vk::ClearValue clear {};
			codes[slice] = read_code(slice, clear);
		}
	}
	const bool settled = std::ranges::all_of(codes, [](uint8_t code) { return code == 0xff; });
	{
		Common::ScopedLock lock {m_lock};
		auto& image = m_slot_images[id];
		const bool same_image = memo.key.serial == serial && memo.key.viewed == viewed && backing_kept();
		bool       has_stamps   = same_image && memo.has_stamps;
		bool       viewed_sole  = same_image && memo.viewed_sole;
		bool       both_sole    = same_image && memo.sole_backing;
		uint64_t   viewed_stamp = memo.viewed_stamp;
		uint64_t   image_stamp  = memo.image_stamp;
		if (!same_image || !memo.has_stamps) {
			has_stamps = BackingMetadataStamps(viewed, image_data, viewed_stamp, image_stamp, viewed_sole, both_sole);
		}
		const bool can_reuse_applied = !settled && !expand && disjoint && has_stamps;
		const bool applied = can_reuse_applied && memo.applied_clear && FullyWatched(image) &&
		                     !m_page_manager.HasHotPages() && !image.IsCpuDirty() && !image.IsBufferModified() &&
		                     image.IsGpuModified() &&
		                     m_buffer_cache.GpuUnwrittenSince(memo.gpu_epoch, image_data.address, image_data.size) &&
		                     memo.key == key && memo.content_version == image.ContentVersion() &&
		                     memo.codes == codes && backing_kept();
		if (!settled && !applied) {
			std::vector<ClearLayers> runs;
			const bool depth = image.info.IsDepth();
			for (uint32_t slice = 0; slice < count; ++slice) {
				if (codes[slice] == 0xff) continue;
				if (slice != 0 && codes[slice] == codes[slice - 1]) {
					++runs.back().count;
					continue;
				}
				vk::ClearValue clear {};
				(void)DecodeColorClear(decode_desc, codes[slice], clear.color);
				normalize_promoted_r8_clear(codes[slice], clear.color);
				if (depth) clear.depthStencil = {clear.color.float32[0], 0u};
				runs.push_back({image_first + slice, 1, clear});
			}
			if (!runs.empty()) {
				const auto had_gpu_content = image.HasGpuContent();
				ClearImageLayers(m_scheduler.Current(), id, depth ? image.backing.format : clear_format,
				                 {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
				                  view.base_level, 1, image_first, count},
				                 runs, true);
				if (!expand && desc.type == BindingType::Texture && !had_gpu_content) {
					image.MarkDccClearOnly();
				}
			}
		}
		if (memo.key != key || !backing_kept() || !memo.has_stamps) {
			memo.has_stamps   = has_stamps;
			memo.viewed_sole  = viewed_sole;
			memo.sole_backing = both_sole;
			memo.viewed_stamp = viewed_stamp;
			memo.image_stamp  = image_stamp;
		}
		memo.key = key;
		memo.cpu_epoch = tracked && both_sole && (settled || !expand) ? cpu_epoch : 0;
		memo.watched = false;
		memo.watch_aliases.clear();
		memo.hot_gen = 0;
		memo.settled = settled;
		memo.applied_clear = can_reuse_applied && FullyWatched(image) && !image.IsCpuDirty() &&
		                     !image.IsBufferModified() && image.IsGpuModified();
		memo.gpu_epoch = m_buffer_cache.GpuWriteGeneration();
		memo.clear_epoch = clear_epoch;
		memo.mapping = mapping;
		memo.content_version = image.ContentVersion();
		if (!expand) memo.codes = std::move(codes);
	}
	if (expand && !settled) {
		bytes.assign(mip_size, uint8_t {0xff});
		for (uint32_t slice = 0; slice < count; ++slice) {
			if (codes[slice] == 0xff) continue;
			consume(slice);
		}
	}
}

bool TextureCache::ColorClearEpochKept(uint64_t memo_clear_epoch, uint64_t clear_epoch, GuestRange viewed) const {
	if (memo_clear_epoch == clear_epoch) {
		return true;
	}
	bool       overlaps = false;
	const bool known    = ForEachColorClearChangeSince(memo_clear_epoch, [&](uint64_t start, uint64_t size) {
		overlaps |= ImageRangeOverlaps(viewed.address, viewed.size, start, size);
	});
	return known && !overlaps && m_settled.Epoch() == clear_epoch;
}

bool TextureCache::ColorClearApplied(ImageId id, const ImageDesc& desc, bool* settled_out,
                                     ColorClearFailReason* fail_out,
                                     const ColorClearView* precomputed_view,
                                     const uint64_t*       expected_serial,
                                     bool*                 fast_cpu_out,
                                     uint8_t*              fast_fail_out,
                                     ColorClearWatchAliases* watch_aliases_out) {
	if (settled_out != nullptr) {
		*settled_out = false;
	}
	if (fail_out != nullptr) {
		*fail_out = ColorClearFailReason::None;
	}
	if (fast_cpu_out != nullptr) {
		*fast_cpu_out = false;
	}
	if (fast_fail_out != nullptr) {
		*fast_fail_out = 0;
	}
	if (watch_aliases_out != nullptr) {
		*watch_aliases_out = {};
	}
	const auto fail = [&](ColorClearFailReason reason) {
		if (fail_out != nullptr) {
			*fail_out = reason;
		}
		return false;
	};
	if (!id || !desc.candidate || desc.type == BindingType::VideoOut ||
	    (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	     desc.info.metadata.kind != ImageMetadataKind::Cmask)) {
		return fail(ColorClearFailReason::KeyMiss);
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	if (range.size == 0 || view.level_count != 1) {
		return fail(ColorClearFailReason::KeyMiss);
	}
	const auto clear_view =
	    precomputed_view != nullptr ? *precomputed_view : ComputeColorClearView(desc, view.base_layer);
	if (clear_view.error != ColorClearViewError::None || clear_view.mip_size == 0) {
		return fail(ColorClearFailReason::KeyMiss);
	}
	const auto viewed = clear_view.viewed;
	if (m_page_manager.HasHotPages()) {
		return fail(ColorClearFailReason::HotPages);
	}
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		return fail(ColorClearFailReason::GpuOwned);
	}
	const auto clear_epoch = ColorClearEpoch();
	const auto mapping     = LibKernel::Memory::BackingEpoch();
	const auto gpu_gen     = m_buffer_cache.GpuWriteGeneration();
	const auto cur_hot_gen = m_page_manager.HotPromotionCount();
	Common::SmallVector<uint8_t, 16> expected;
	bool                             memo_fmt_ok       = false;
	bool                             memo_has_stamps   = false;
	bool                             memo_watched      = false;
	bool                             check_sole_cpu    = false;
	bool                             is_memo_settled   = false;
	bool                             memo_can_rearm    = false;
	uint64_t                         memo_viewed_stamp = 0;
	uint64_t                         memo_cpu_epoch    = 0;
	uint64_t                         memo_clear_epoch  = 0;
	vk::Format                       matched_format    = view.format;
	ColorClearKey                    matched_key {};
	ColorClearWatchAliases           memo_aliases {};
	auto                             lock_fail = ColorClearFailReason::None;
	{
		Common::ScopedLock lock {m_lock};
		const auto*        image = m_slot_images.try_get(id);
		if (image == nullptr) {
			lock_fail = ColorClearFailReason::KeyMiss;
		} else if (expected_serial != nullptr &&
		           (image->serial != *expected_serial ||
		            !CoversColorMetadataSurface(image->info, image->color_metadata_base, desc.info) ||
		            m_surface_metas.contains(desc.info.metadata.range.address))) {
			lock_fail = ColorClearFailReason::MetaMismatch;
		} else {
			const auto image_data = image->info.data;
			const auto make_key   = [&](vk::Format fmt) {
				return ColorClearKey {
				    image->serial, viewed, clear_view.slice_size, desc.info.metadata.clear_word,
				    clear_view.image_first, clear_view.count, view.base_level, fmt,
				    desc.info.guest_format, desc.info.metadata.kind, desc.type, desc.info.IsDepth(),
				    desc.info.metadata.dcc_alpha_msb, desc.info.metadata.clear_register_valid, desc.candidate};
			};
			matched_key = make_key(view.format);
			ColorClearMemo* found = &(*m_clear_memos)[ColorClearMemoSlot(
			    id, view.base_level, clear_view.image_first, clear_view.count, view.format, desc.type,
			    desc.candidate, m_clear_memos->size())];
			if (!(found->key == matched_key) && desc.type == BindingType::Texture &&
			    view.format != desc.info.pixel_format) {
				const auto alt_key = make_key(desc.info.pixel_format);
				auto*      alt     = &(*m_clear_memos)[ColorClearMemoSlot(
				    id, view.base_level, clear_view.image_first, clear_view.count, desc.info.pixel_format,
				    desc.type, desc.candidate, m_clear_memos->size())];
				if (alt->key == alt_key) {
					found          = alt;
					matched_key    = alt_key;
					matched_format = desc.info.pixel_format;
				}
			}
			if (!(found->key == matched_key) || found->codes.size() != clear_view.count) {
				lock_fail = ColorClearFailReason::KeyMiss;
			} else if (!m_buffer_cache.GpuUnwrittenSince(found->gpu_epoch, viewed.address, viewed.size)) {
				lock_fail = ColorClearFailReason::GpuOwned;
			} else if (!ColorClearBackingKept(found->mapping, found->has_stamps, found->viewed_stamp,
			                                  found->image_stamp, viewed, image_data, mapping) ||
			           LibKernel::Memory::BackingEpoch() != mapping) {
				lock_fail = ColorClearFailReason::Backing;
			} else if (!found->settled && (!found->applied_clear || !image->registered ||
			                               !FullyWatched(*image) || image->IsCpuDirty())) {
				lock_fail = ColorClearFailReason::NotApplied;
			} else if (!found->settled && image->IsBufferModified()) {
				lock_fail = ColorClearFailReason::BufMod;
			} else if (!found->settled && !image->IsGpuModified()) {
				lock_fail = ColorClearFailReason::NotGpu;
			} else if (!found->settled && found->content_version != image->ContentVersion()) {
				lock_fail = ColorClearFailReason::VerDiff;
			} else if (!found->settled &&
			           !m_buffer_cache.GpuUnwrittenSince(found->gpu_epoch, image_data.address, image_data.size)) {
				lock_fail = ColorClearFailReason::GpuEpoch;
			} else {
				const bool promoted_view = IsPromotedR8(image->info) && view.format != vk::Format::eUndefined &&
				                           PromotedR8ViewFormat(matched_format) == view.format;
				const bool fmt_ok = ColorClearCompatible(view.format, matched_format) || promoted_view || found->settled;
				is_memo_settled   = found->settled;
				bool aliases_unwritten = found->watch_aliases.size() <= ColorClearWatchAliases::Max;
				if (found->watched && aliases_unwritten) {
					for (const auto& alias: found->watch_aliases) {
						if (!m_buffer_cache.GpuUnwrittenSince(found->gpu_epoch, alias.address, alias.size)) {
							aliases_unwritten = false;
							break;
						}
					}
				}
				if (found->watched && !aliases_unwritten) {
					found->watched = false;
					found->watch_aliases.clear();
					lock_fail = ColorClearFailReason::GpuOwned;
				} else {
					if (found->watched) {
						for (const auto& alias: found->watch_aliases) {
							memo_aliases.ranges[memo_aliases.count++] = alias;
						}
					}
					found->mapping    = mapping;
					found->gpu_epoch  = gpu_gen;
					const bool disjoint = image_data.End() <= viewed.address || viewed.End() <= image_data.address;
					memo_fmt_ok       = fmt_ok;
					memo_has_stamps   = found->has_stamps;
					memo_viewed_stamp = found->viewed_stamp;
					memo_watched      = fmt_ok && found->has_stamps && found->watched && found->hot_gen == cur_hot_gen;
					if (memo_watched) {
						image->dcc_clear_watched.store(true, std::memory_order_seq_cst);
						if (!found->settled &&
						    (!image->registered || !FullyWatched(*image) || image->IsCpuDirty() ||
						     image->IsBufferModified() || !image->IsGpuModified() ||
						     found->content_version != image->ContentVersion())) {
							lock_fail = ColorClearFailReason::VerDiff;
						}
					}
					if (lock_fail == ColorClearFailReason::None) {
						memo_can_rearm   = found->sole_backing && (disjoint || found->cpu_epoch != 0);
						memo_cpu_epoch   = found->cpu_epoch;
						memo_clear_epoch = found->clear_epoch;
						check_sole_cpu   = fmt_ok && found->sole_backing && found->cpu_epoch != 0;
						for (const auto code: found->codes) {
							expected.push_back(code);
						}
					}
				}
			}
		}
	}
	if (lock_fail != ColorClearFailReason::None) {
		return fail(lock_fail);
	}
	const bool watched_fast = memo_watched &&
	                          ColorClearEpochKept(memo_clear_epoch, clear_epoch, viewed) &&
	                          !m_page_manager.HasHotPages() && m_page_manager.HotPromotionCount() == cur_hot_gen &&
	                          IsDccMetadataWatched(viewed, memo_aliases);
	const bool cpu_fast = !watched_fast && check_sole_cpu && ColorClearEpochKept(memo_clear_epoch, clear_epoch, viewed) &&
	                      TrackedCpuEpoch(m_buffer_cache, m_page_manager, viewed) == memo_cpu_epoch;
	if (watched_fast || cpu_fast) {
		if (memo_clear_epoch != clear_epoch && m_settled.Epoch() == clear_epoch) {
			Common::ScopedLock lock {m_lock};
			auto& memo = (*m_clear_memos)[ColorClearMemoSlot(
			    id, view.base_level, clear_view.image_first, clear_view.count, matched_format,
			    desc.type, desc.candidate, m_clear_memos->size())];
			if (memo.key == matched_key && memo.clear_epoch == memo_clear_epoch) {
				memo.clear_epoch = clear_epoch;
			}
		}
		NoteSettledMetadata(viewed);
		if (is_memo_settled && settled_out != nullptr) {
			*settled_out = true;
		}
		if (fast_cpu_out != nullptr) {
			*fast_cpu_out = watched_fast;
		}
		if (watched_fast && watch_aliases_out != nullptr) {
			*watch_aliases_out = memo_aliases;
		}
		return true;
	}
	const bool             can_arm = memo_fmt_ok && memo_has_stamps && !m_page_manager.HasHotPages();
	ColorClearWatchAliases armed_aliases {};
	const bool             armed_watch   = can_arm && ArmDccMetadataWatch(viewed, memo_viewed_stamp, armed_aliases);
	const uint64_t         watch_hot_gen = m_page_manager.HotPromotionCount();
	if (armed_watch) {
		NoteSettledMetadata(viewed);
		for (uint8_t i = 0; i < armed_aliases.count; ++i) {
			NoteSettledMetadata(armed_aliases.ranges[i]);
		}
	}
	const uint64_t watch_clear_epoch = m_settled.Epoch();
	const uint64_t pre_cpu_epoch =
	    (!armed_watch && memo_can_rearm) ? TrackedCpuEpoch(m_buffer_cache, m_page_manager, viewed) : 0;
	std::vector<uint8_t> bytes;
	for (uint32_t slice = 0; slice < clear_view.count; ++slice) {
		bool           readable = true;
		vk::ClearValue clear {};
		const auto     code = ReadUniformColorClearCode(desc, viewed.address + clear_view.slice_size * slice,
		                                                clear_view.mip_size, bytes, clear, readable);
		if (!readable || code != expected.begin()[slice]) {
			return fail(ColorClearFailReason::ReadFail);
		}
	}
	if (LibKernel::Memory::BackingEpoch() != mapping) {
		return fail(ColorClearFailReason::Backing);
	}
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		return fail(ColorClearFailReason::GpuOwned);
	}
	bool all_aliases_gpu_clean = true;
	if (armed_watch) {
		for (uint8_t i = 0; i < armed_aliases.count; ++i) {
			const auto& alias = armed_aliases.ranges[i];
			if (!m_buffer_cache.GpuUnwrittenSince(gpu_gen, alias.address, alias.size)) {
				all_aliases_gpu_clean = false;
				break;
			}
		}
	}
	if (armed_watch && !all_aliases_gpu_clean) {
		return fail(ColorClearFailReason::GpuOwned);
	}
	if (armed_watch && all_aliases_gpu_clean && !m_page_manager.HasHotPages() &&
	    m_page_manager.HotPromotionCount() == watch_hot_gen &&
	    ColorClearEpochKept(watch_clear_epoch, m_settled.Epoch(), viewed) &&
	    IsDccMetadataWatched(viewed, armed_aliases)) {
		const auto post_clear_epoch  = m_settled.Epoch();
		bool       armed_ok          = false;
		bool       image_invalidated = false;
		{
			Common::ScopedLock lock {m_lock};
			const auto*        image = m_slot_images.try_get(id);
			auto&              memo  = (*m_clear_memos)[ColorClearMemoSlot(
			    id, view.base_level, clear_view.image_first, clear_view.count, matched_format,
			    desc.type, desc.candidate, m_clear_memos->size())];
			if (image != nullptr && image->serial == matched_key.serial && memo.key == matched_key &&
			    memo.has_stamps && memo.viewed_stamp == memo_viewed_stamp) {
				image->dcc_clear_watched.store(true, std::memory_order_seq_cst);
				const bool image_still_ok =
				    memo.settled || (image->registered && FullyWatched(*image) && !image->IsCpuDirty() &&
				                     !image->IsBufferModified() && image->IsGpuModified() &&
				                     memo.content_version == image->ContentVersion());
				if (image_still_ok) {
					memo.watched     = true;
					memo.hot_gen     = watch_hot_gen;
					memo.clear_epoch = post_clear_epoch;
					memo.mapping     = mapping;
					memo.watch_aliases.assign(armed_aliases.ranges.begin(),
					                          armed_aliases.ranges.begin() + armed_aliases.count);
					armed_ok = true;
				} else {
					image_invalidated = true;
				}
			}
		}
		if (image_invalidated) {
			return fail(ColorClearFailReason::VerDiff);
		}
		if (is_memo_settled && settled_out != nullptr) {
			*settled_out = true;
		}
		if (armed_ok && fast_cpu_out != nullptr) {
			*fast_cpu_out = true;
		}
		if (armed_ok && watch_aliases_out != nullptr) {
			*watch_aliases_out = armed_aliases;
		}
	} else {
		if (fast_fail_out != nullptr) {
			if (!memo_fmt_ok) {
				*fast_fail_out = 1;
			} else if (!memo_has_stamps) {
				*fast_fail_out = 2;
			} else if (!armed_watch) {
				*fast_fail_out = 3;
			} else {
				*fast_fail_out = 4;
			}
		}
		if (!armed_watch && memo_can_rearm && pre_cpu_epoch != 0 &&
		    TrackedCpuEpoch(m_buffer_cache, m_page_manager, viewed) == pre_cpu_epoch) {
			NoteSettledMetadata(viewed);
			const auto post_clear_epoch = m_settled.Epoch();
			if (post_clear_epoch == clear_epoch) {
				{
					Common::ScopedLock lock {m_lock};
					auto& memo = (*m_clear_memos)[ColorClearMemoSlot(
					    id, view.base_level, clear_view.image_first, clear_view.count, matched_format,
					    desc.type, desc.candidate, m_clear_memos->size())];
					if (memo.key == matched_key && memo.sole_backing) {
						memo.clear_epoch = post_clear_epoch;
						memo.cpu_epoch   = pre_cpu_epoch;
						memo.mapping     = mapping;
					}
				}
				if (is_memo_settled && settled_out != nullptr) {
					*settled_out = true;
				}
			}
		}
	}
	return true;
}

void TextureCache::RefreshImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
		SyncGpuModifiedPages(image);
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	bool    taken_over  = false;
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
				taken_over  = true;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		const bool adopted = taken_over && !record.depth_id;
		ReleaseStencilCopies(association);
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		const bool carried = adopted && CarryStencilContent(record, plane, depth);
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.HeapChanged();
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
		record.StateChanged();
		SyncGpuModifiedPages(record);
		if (adopted && !carried) {
			record.MarkCpuDirty();
			RefreshImage(association);
			record.ClearGpuModified();
		}
	}

	return association;
}

bool TextureCache::CarryStencilContent(Image& source, const ImageInfo& plane, Image& depth) {
	const auto& range = depth.stencil_subresources;
	if (!source.IsGpuModified() || source.IsCpuDirty() || source.IsBufferModified() ||
	    source.backing.image == nullptr || source.backing.samples != 1 ||
	    source.info.tile_mode != plane.tile_mode || source.info.pitch != plane.pitch ||
	    source.info.bytes_per_block != 1 || vk::blockSize(source.info.pixel_format) != 1 ||
	    source.info.resources.levels < range.level_count ||
	    source.info.resources.layers < range.layer_count || depth.backing.image == nullptr ||
	    depth.info.metadata.stencil_compressed || depth.info.samples != 1) {
		return false;
	}
	CopyColorToStencil(source, depth, range);
	return true;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format, RunReport::NullImageCause* refusal) {
	if (GuestGpu::IsGpuThread()) {
		m_buffer_cache.MaterializeWaitLabels(desc.info.data.address, desc.info.data.size);
	}
	return FindImageImpl(desc, exact_format, false, nullptr, refusal);
}

ImageId TextureCache::FindImageSpeculative(ImageDesc& desc, bool exact_format,
                                           ImageId* depth_source, RunReport::NullImageCause* refusal) {
	return FindImageImpl(desc, exact_format, true, depth_source, refusal);
}

ImageId TextureCache::FindDepthCopy(ImageId source_id, const ImageInfo& requested) {
	Common::ScopedLock lock {m_lock};
	return FindDepthCopyLocked(source_id, requested);
}

ImageId TextureCache::FindDepthCopyLocked(ImageId source_id, const ImageInfo& requested) {
	auto& copies = m_depth_copies[source_id];
	for (const auto copy_id: copies) {
		if (m_slot_images[copy_id].info.pixel_format == requested.pixel_format) {
			return copy_id;
		}
	}
	auto info         = m_slot_images[source_id].info;
	info.pixel_format = requested.pixel_format;
	info.data         = {};
	info.stencil      = {};
	info.metadata     = {};
	const auto copy_id = m_slot_images.insert(m_graphics, m_scheduler, info);
	AttachImageVersion(copy_id);
	auto&      copy    = m_slot_images[copy_id];
	copy.is_depth_copy     = true;
	copy.depth_copy_source = source_id;
	m_slot_images[source_id].AddDepthCopyWatcher(copy.version, copy.version_index);
	copies.push_back(copy_id);
	return copy_id;
}

bool TextureCache::DepthCopyStale(const Image& image) const {
	if (!image.is_depth_copy || !image.depth_copy_source) {
		return false;
	}
	const auto* source = m_slot_images.try_get(image.depth_copy_source);
	return source == nullptr || source->write_count != image.depth_copy_writes ||
	       source->IsCpuDirty() || source->IsBufferModified();
}

bool TextureCache::DepthCopyCurrent(const Image& image) const {
	if (!image.is_depth_copy || !image.depth_copy_source || DepthCopyStale(image)) {
		return false;
	}
	const auto& source = *m_slot_images.try_get(image.depth_copy_source);
	return !source.registered || (source.track_addr == source.info.data.address &&
	                              source.track_addr_end == source.info.data.End() &&
	                              source.untracked_holes.empty());
}

void TextureCache::RefreshDepthCopy(ImageId copy_id) {
	const auto source_id = m_slot_images[copy_id].depth_copy_source;
	if (!source_id) {
		return;
	}
	RefreshCopySource(source_id);
	auto& source = m_slot_images[source_id];
	auto& copy   = m_slot_images[copy_id];
	if (source.write_count == copy.depth_copy_writes) {
		return;
	}
	if (!CopyD16(copy, source) && !CopyDepthColor(copy, source)) {
		copy.CopyImageWithBuffer(source, m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal),
		                         m_tiler);
	}
	copy.depth_copy_writes = source.write_count;
}

void TextureCache::ReleaseDepthCopies(ImageId color_id) {
	const auto found = m_depth_copies.find(color_id);
	if (found == m_depth_copies.end()) {
		return;
	}
	if (auto* source = m_slot_images.try_get(color_id); source != nullptr) {
		source->ClearDepthCopyWatchers();
	}
	for (const auto copy_id: found->second) {
		auto& copy             = m_slot_images[copy_id];
		copy.depth_copy_source = {};
		copy.binding.needs_rebind = true;
#if defined(ANYPS5_KYTY)
		copy.HeapChanged();
#else
		copy.StateChanged();
#endif
		if (m_scheduler.Active()) {
			m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
		} else {
			m_slot_images.erase(copy_id);
		}
	}
	m_depth_copies.erase(found);
}

static bool SameParkedLayout(const ImageInfo& parked, const ImageInfo& wanted) {
	return parked.data == wanted.data && parked.stencil == wanted.stencil &&
	       parked.metadata.kind == wanted.metadata.kind &&
	       parked.metadata.range == wanted.metadata.range &&
	       parked.pixel_format == wanted.pixel_format &&
	       parked.guest_format == wanted.guest_format && parked.type == wanted.type &&
	       parked.extent == wanted.extent && parked.resources == wanted.resources &&
	       parked.pitch == wanted.pitch && parked.bytes_per_block == wanted.bytes_per_block &&
	       parked.samples == wanted.samples && parked.tile_mode == wanted.tile_mode &&
	       parked.bgra16 == wanted.bgra16;
}

void TextureCache::ParkImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.IsGpuModified()) {
		NoteDiscardedTarget(id, image);
	}
	image.ClearGpuModified();
	SyncGpuModifiedPages(image);
	DisarmLazyReadback(image);
	ReleaseDepthCopies(id);
	ReleaseDepthFeedbackCopy(id);
	m_download_images.erase(id);
	image.pending_htile_clear.store(false, std::memory_order_release);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto meta = m_surface_metas.find(image.info.metadata.range.address);
		if (meta != m_surface_metas.end() && (!meta->second.owner || meta->second.owner == id)) {
			if (auto* owner = m_slot_images.try_get(meta->second.owner)) {
				owner->pending_htile_clear.store(false, std::memory_order_release);
			}
			m_surface_metas.erase(meta);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
	}
	UnregisterImage(id);
	StencilPlanesChanged(image);
	image.binding.needs_rebind = true;
	image.StateChanged();
	const auto bytes = image.AccountedSize();
	auto& parked = m_parked_images.emplace_back(id, m_scheduler.CurrentTick(), bytes);
	parked.local_bytes.Set(image.backing.charge.local ? image.backing.charge.bytes : 0);
	m_parked_bytes += bytes;
	while (m_parked_images.size() > MaxParkedImages || m_parked_bytes > MaxParkedBytes) {
		const auto oldest = m_parked_images.front().id;
		m_parked_bytes -= m_parked_images.front().bytes;
		m_parked_images.erase(m_parked_images.begin());
		DiscardParkedImage(oldest);
	}
}

ImageId TextureCache::UnparkImage(const ImageInfo& info) {
	for (auto it = m_parked_images.begin(); it != m_parked_images.end(); ++it) {
		const auto id    = it->id;
		auto&      image = m_slot_images[id];
		if (!SameParkedLayout(image.info, info)) {
			continue;
		}
		m_parked_bytes -= it->bytes;
		m_parked_images.erase(it);
		image.info    = info;
		image.binding = {};
		RegisterImage(id);
		StencilPlanesChanged(image);
		WriteBackStencilCopies(id);
		return id;
	}
	return {};
}

void TextureCache::StencilPlanesChanged(const Image& depth) {
	for (const auto association: depth.stencil_ids) {
		const auto& plane = m_slot_images[association].info.data;
		const auto  epoch = ++m_image_set_epoch;
		m_image_set_changes[epoch % ImageSetChangeHistory] = {plane.address, plane.size};
		ForEachPage(plane.address, plane.size,
		            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
	}
}

void TextureCache::DiscardParkedImage(ImageId id) {
	auto& image = m_slot_images[id];
	for (const auto association: std::exchange(image.stencil_ids, {})) {
		FreeImage(association);
	}
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::DiscardParkedImages(uint64_t address, uint64_t size) {
	const auto tick = m_scheduler.CurrentTick();
	std::erase_if(m_parked_images, [&](const ParkedImage& parked) KYTY_REQUIRES(m_lock) {
		const auto& data = m_slot_images[parked.id].info.data;
		const bool  discard =
		    size == 0 ? tick - std::min(tick, parked.tick) > ParkedImageTicks
		              : data.address < address + size && address < data.End();
		if (discard) {
			m_parked_bytes -= parked.bytes;
			DiscardParkedImage(parked.id);
		}
		return discard;
	});
}

ImageId TextureCache::FindStencilCopy(ImageId association, const ImageInfo& requested,
                                       bool retile) {
	auto& copies = m_stencil_copies[association];
	for (const auto copy_id: copies) {
		const auto& copy = m_slot_images[copy_id];
		const auto& info = copy.info;
		if (info.pixel_format == requested.pixel_format && info.type == requested.type &&
		    info.extent == requested.extent && info.resources == requested.resources &&
		    copy.retile_stencil_copy == retile &&
		    (!retile || (info.tile_mode == requested.tile_mode && info.pitch == requested.pitch))) {
			return copy_id;
		}
	}
	auto info     = requested;
	info.data     = {};
	info.stencil  = {};
	info.metadata = {};
	const auto copy_id = m_slot_images.insert(m_graphics, m_scheduler, info);
	AttachImageVersion(copy_id);
	auto& copy             = m_slot_images[copy_id];
	copy.is_stencil_copy     = true;
	copy.retile_stencil_copy = retile;
	copy.depth_copy_source   = association;
	copies.push_back(copy_id);
	return copy_id;
}

ImageId TextureCache::FindLiveStencilStorageCopy(ImageId association, const ImageDesc& desc) {
	Common::ScopedLock lock {m_lock};
	const auto& plane = m_slot_images[association];
	const auto& depth = m_slot_images[plane.depth_id];
	if (desc.heap || !depth.registered || depth.info.stencil != plane.info.data ||
	    depth.info.metadata.stencil_compressed || depth.backing.samples != 1 ||
	    desc.info.pixel_format != vk::Format::eR8Uint || desc.info.data != plane.info.data ||
	    desc.info.type != plane.info.type || desc.info.extent != plane.info.extent ||
	    desc.info.resources != plane.info.resources) {
		return {};
	}
	if (desc.info.tile_mode == plane.info.tile_mode && desc.info.pitch == plane.info.pitch) {
		return FindStencilCopy(association, desc.info);
	}
	if (!desc.info.IsTiled() || !plane.info.IsTiled() || desc.info.samples != 1 ||
	    desc.info.type != Prospero::ImageType::kColor2D || desc.info.resources != ImageSubresources {} ||
	    desc.info.HasMetadata() || desc.view_info.base_level != 0 || desc.view_info.base_layer != 0) {
		return {};
	}
	return FindStencilCopy(association, desc.info, true);
}

void TextureCache::RetileStencilCopy(Image& copy, const Image& association, Image& depth,
                                    bool write_back) {
	const auto& plane = association.info;
	auto        view  = copy.info;
	view.data         = plane.data;
	const auto [backing, backing_offset] =
	    m_buffer_cache.ObtainSynchronizedRange(plane.data.address, plane.data.size, true, false);

	const auto tile_image = [&](Image& image, const ImageInfo& layout, uint32_t base_layer) {
		auto regions = layout.BufferCopies();
		regions.front().imageSubresource.baseArrayLayer = base_layer;
		const auto linear = m_tiler.GetScratchBuffer(layout.LinearSize());
		image.Download(regions, linear.buffer, linear.offset, linear.size);
#if defined(ANYPS5_KYTY)
		m_tiler.Tile(linear.buffer, linear.offset, linear.size, *backing, backing_offset,
		             plane.data.size, layout);
#else
		m_tiler.Tile(linear.buffer, linear.offset, linear.size, backing->Handle(), backing_offset,
		             plane.data.size, layout);
#endif
	};

	const auto layer = association.stencil_subresources.base_layer;
	tile_image(depth, plane, layer);
	if (write_back) {
		tile_image(copy, view, 0);
	}
	const auto& layout = write_back ? plane : view;
	const auto  texels = m_tiler.Detile(backing->Handle(), backing_offset, layout);
	auto        regions = layout.BufferCopies(texels.offset);
	regions.front().imageSubresource.baseArrayLayer = write_back ? layer : 0;
	auto& destination = write_back ? depth : copy;
	destination.Upload(regions, texels.buffer, texels.offset, texels.size);
}

void TextureCache::RefreshStencilCopy(ImageId copy_id) {
	const auto  association_id = m_slot_images[copy_id].depth_copy_source;
	const auto* association = association_id ? m_slot_images.try_get(association_id) : nullptr;
	if (association == nullptr || !association->depth_id) {
		return;
	}
	RefreshImage(association_id);
	MaterializeHtileClear(association->depth_id);
	const auto range = association->stencil_subresources;
	auto&      depth = m_slot_images[association->depth_id];
	auto&      copy  = m_slot_images[copy_id];
	if (depth.write_count == copy.depth_copy_writes ||
	    copy.write_count != copy.stencil_copy_writes) {
		return;
	}
	if (copy.retile_stencil_copy) {
		RetileStencilCopy(copy, *association, depth, false);
		copy.depth_copy_writes   = depth.write_count;
		copy.stencil_copy_writes = copy.write_count;
		return;
	}
	const auto levels = std::min(copy.backing.mip_levels, range.level_count);
	const auto layers = std::min(copy.backing.layers, range.layer_count);
	EXIT_IF(levels == 0 || layers == 0 || depth.backing.samples != 1 || copy.backing.samples != 1);
	std::vector<vk::BufferImageCopy> stencil_copies;
	std::vector<vk::BufferImageCopy> color_copies;
	uint64_t                         size = 0;
	for (uint32_t level = 0; level < levels; level++) {
		const vk::Extent3D extent {
		    std::min(std::max(depth.backing.extent.width >> level, 1u),
		             std::max(copy.backing.extent.width >> level, 1u)),
		    std::min(std::max(depth.backing.extent.height >> level, 1u),
		             std::max(copy.backing.extent.height >> level, 1u)),
		    1u};
		vk::BufferImageCopy region {};
		region.bufferOffset     = size;
		region.imageSubresource = {vk::ImageAspectFlagBits::eStencil, level, range.base_layer,
		                           layers};
		region.imageExtent      = extent;
		stencil_copies.push_back(region);
		region.imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
		color_copies.push_back(region);
		size += Common::AlignUp(uint64_t {extent.width} * extent.height * layers, uint64_t {4});
	}
	const auto scratch = m_tiler.GetScratchBuffer(size);
	for (auto& region: stencil_copies) {
		region.bufferOffset += scratch.offset;
	}
	for (auto& region: color_copies) {
		region.bufferOffset += scratch.offset;
	}
	depth.Download(stencil_copies, scratch.buffer, scratch.offset, size);
	copy.Upload(color_copies, scratch.buffer, scratch.offset, size);
	copy.depth_copy_writes   = depth.write_count;
	copy.stencil_copy_writes = copy.write_count;
}

void TextureCache::WriteBackStencilCopies(ImageId depth_id) {
	for (const auto association_id: m_slot_images[depth_id].stencil_ids) {
		const auto found = m_stencil_copies.find(association_id);
		if (found == m_stencil_copies.end()) {
			continue;
		}
		for (const auto copy_id: found->second) {
			(void)WriteBackStencilCopy(copy_id);
		}
	}
}

bool TextureCache::WriteBackStencilCopy(ImageId copy_id) {
	auto& copy = m_slot_images[copy_id];
	if (copy.write_count == copy.stencil_copy_writes) {
		return false;
	}
	const auto& association = m_slot_images[copy.depth_copy_source];
	const auto  range       = association.stencil_subresources;
	auto&       depth       = m_slot_images[association.depth_id];
	if (copy.retile_stencil_copy) {
		RetileStencilCopy(copy, association, depth, true);
		copy.stencil_copy_writes = copy.write_count;
		copy.depth_copy_writes   = depth.write_count;
		return true;
	}
	CopyColorToStencil(copy, depth, range);
	copy.stencil_copy_writes = copy.write_count;
	copy.depth_copy_writes   = depth.write_count;
	return true;
}

void TextureCache::CopyColorToStencil(Image& color, Image& depth,
                                      const ImageSubresourceRange& range) {
	const auto levels = std::min(color.backing.mip_levels, range.level_count);
	const auto layers = std::min(color.backing.layers, range.layer_count);
	EXIT_IF(levels == 0 || layers == 0 || depth.backing.samples != 1 || color.backing.samples != 1);
	std::vector<vk::BufferImageCopy> stencil_copies;
	std::vector<vk::BufferImageCopy> color_copies;
	uint64_t                         size = 0;
	for (uint32_t level = 0; level < levels; level++) {
		const vk::Extent3D extent {
		    std::min(std::max(depth.backing.extent.width >> level, 1u),
		             std::max(color.backing.extent.width >> level, 1u)),
		    std::min(std::max(depth.backing.extent.height >> level, 1u),
		             std::max(color.backing.extent.height >> level, 1u)),
		    1u};
		vk::BufferImageCopy region {};
		region.bufferOffset     = size;
		region.imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
		region.imageExtent      = extent;
		color_copies.push_back(region);
		region.imageSubresource = {vk::ImageAspectFlagBits::eStencil, level, range.base_layer,
		                           layers};
		stencil_copies.push_back(region);
		size += Common::AlignUp(uint64_t {extent.width} * extent.height * layers, uint64_t {4});
	}
	const auto scratch = m_tiler.GetScratchBuffer(size);
	for (auto& region: stencil_copies) {
		region.bufferOffset += scratch.offset;
	}
	for (auto& region: color_copies) {
		region.bufferOffset += scratch.offset;
	}
	color.Download(color_copies, scratch.buffer, scratch.offset, size);
	depth.Upload(stencil_copies, scratch.buffer, scratch.offset, size);
}

void TextureCache::FinishStencilStorageWrite(ImageId copy_id) {
	if (m_slot_images[copy_id].retile_stencil_copy) {
		CollectHotPagesOf(copy_id);
	}
	Common::ScopedLock lock {m_lock};
	const auto association_id = m_slot_images[copy_id].depth_copy_source;
	if (!association_id) {
		return;
	}
	auto&       plane = m_slot_images[association_id];
	const auto& depth = m_slot_images[plane.depth_id];
	if (depth.registered && depth.info.stencil == plane.info.data && WriteBackStencilCopy(copy_id)) {
		CommitGpuWrite(plane);
	}
}

void TextureCache::ReleaseStencilCopies(ImageId association) {
	const auto found = m_stencil_copies.find(association);
	if (found == m_stencil_copies.end()) {
		return;
	}
	for (const auto copy_id: found->second) {
		auto& copy                = m_slot_images[copy_id];
		copy.depth_copy_source    = {};
		copy.binding.needs_rebind = true;
#if defined(ANYPS5_KYTY)
		copy.HeapChanged();
#else
		copy.StateChanged();
#endif
		if (m_scheduler.Active()) {
			m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
		} else {
			m_slot_images.erase(copy_id);
		}
	}
	m_stencil_copies.erase(found);
}

void TextureCache::TrimToBaseLevel(ImageDesc& desc, std::optional<ImageInfo>& full) {
	static std::atomic<uint64_t> trimmed {0};
	static std::atomic<uint64_t> reused {0};
	static std::atomic<uint64_t> blocked {0};
	static std::atomic<uint64_t> skipped_bytes {0};
	const auto base  = desc.view_info.base_level;
	if (base == 0) return;
	auto       chain = BaseLevelChain(desc.info, base);
	const auto range = chain ? chain->data : desc.info.data;
	bool       gpu_written = false;
	bool       found       = false;
	bool       found_gpu   = false;
	uint32_t   found_base  = 0;
	ForEachImageInRegion(range.address, range.size, [&](ImageId, Image& image) {
		const bool written = image.usage.render_target || image.usage.video_out || image.IsGpuModified();
		uint32_t   level   = 0;
		if (image.registered && ChainLevel(desc.info, image.info, level) && level <= base) {
			if (!found || (written && !found_gpu) || (written == found_gpu && level > found_base)) {
				found      = true;
				found_gpu  = written;
				found_base = level;
			}
			return;
		}
		gpu_written |= written;
	});
	if (gpu_written) {
		blocked.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	auto cut = base;
	if (found) {
		cut = found_base;
		if (cut == 0) return;
		if (cut != base) chain = BaseLevelChain(desc.info, cut);
	} else {
		while (!chain && --cut > 0) chain = BaseLevelChain(desc.info, cut);
	}
	if (!chain || cut == 0) return;
	if (found && cut != base) reused.fetch_add(1, std::memory_order_relaxed);
	uint64_t dropped = 0;
	for (uint32_t level = 0; level < cut; level++) {
		dropped += desc.info.mip_layout[level].size;
	}
	skipped_bytes.fetch_add(dropped, std::memory_order_relaxed);
	if (const auto count = trimmed.fetch_add(1, std::memory_order_relaxed) + 1; (count & 4095u) == 1) {
		LOGF("[kyty-base-trim] %" PRIu64 " texture lookups served without their unsampled finer levels (%" PRIu64
		     " by an image cut at a coarser level), %" PRIu64 " kept whole under GPU-written images; %.0f MiB "
		     "of finer levels left out\n",
		     count, reused.load(std::memory_order_relaxed), blocked.load(std::memory_order_relaxed),
		     static_cast<double>(skipped_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
	}
	full                      = desc.info;
	desc.info                 = std::move(*chain);
	desc.view_info.base_level = base - cut;
}

ImageId TextureCache::FindImageImpl(ImageDesc& desc, bool exact_format, bool speculative,
                                    ImageId* depth_source, RunReport::NullImageCause* refusal) {
	const auto refuse = [refusal](RunReport::NullImageCause why) {
		if (refusal != nullptr) *refusal = why;
		return ImageId {};
	};
	if (desc.candidate && IsPromotedR8(desc.info) && desc.info.metadata.kind == ImageMetadataKind::Dcc) {
		return {};
	}
	ValidateImageViewDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId                  result {};
	std::optional<ImageInfo> full_chain;
	{
		Common::ScopedLock lock {m_lock};
		if (desc.type == BindingType::Texture && BaseTrimEnabled()) {
			TrimToBaseLevel(desc, full_chain);
		}
		auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
		if (exact.valid && exact.exact_format == exact_format &&
		    desc.type != BindingType::VideoOut &&
		    (!BcAlias::Writes(desc.type) || BcAlias::Writes(exact.binding)) &&
		    std::memcmp(&exact.info, &desc.info, sizeof(ImageInfo)) == 0 &&
		    (exact.epoch == m_image_set_epoch ||
		     ImageEpochInRegionUnlocked(desc.info.data.address, desc.info.data.size) <=
		         exact.epoch)) {
			exact.epoch              = m_image_set_epoch;
			auto& image              = m_slot_images[exact.id];
			image.tick_accessed_last = m_gc_tick;
			TouchImage(image);
			result = exact.id;
		}
	}
	if (result) {
		MaterializeColorClear(result, desc, metadata_base_layer);
		return result;
	}
	ImageOps::Validate(desc.info);
	{
		Common::ScopedLock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;
		ImageId stencil_copy {};

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				if (!m_slot_images[image.depth_id].registered) {
					if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
					    !desc.heap) {
						stencil_copy = FindStencilCopy(id, desc.info);
						break;
					}
					const auto depth_id = image.depth_id;
					std::erase_if(m_parked_images, [&](const ParkedImage& parked) {
						if (parked.id != depth_id) {
							return false;
						}
						m_parked_bytes -= parked.bytes;
						return true;
					});
					DiscardParkedImage(depth_id);
					continue;
				}
				result = id;
				break;
			}
			if (SameBacking(image.info, desc.info, exact_format) ||
			    (desc.type == BindingType::Texture && !exact_format && PromotedR8Serves(image.info, desc.info))) {
				result = id;
			} else if ((BcAlias::Writes(desc.type) ? !image.IsMaybeCpuDirty() : image.SafeToDownload()) &&
			           BcAlias::NeedsResolve(desc.info, desc.type, image)) {
				block_alias = true;
			}
		}
		if (stencil_copy) {
			return stencil_copy;
		}
		const bool same_backing = static_cast<bool>(result);

		if (!result && !speculative && desc.type == BindingType::Texture && !desc.heap) {
			for (const auto candidate: candidates) {
				if (CanSnapshotBoundDepth(desc.info, m_slot_images[candidate])) {
					return FindDepthCopyLocked(candidate, desc.info);
				}
			}
		}
		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			for (const auto candidate: candidates) {
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto  overlap = ResolveOverlap(merged_info, desc, candidate, result, speculative);
				if (overlap.rejected) {
					if (overlap.bound_depth) {
						(void)refuse(RunReport::NullImageCause::BoundDepthTarget);
						return NullForBoundDepth(desc, m_slot_images[candidate]);
					}
					if (overlap.incompatible) {
						return refuse(RunReport::NullImageCause::IncompatibleView);
					}
					if (depth_source != nullptr) {
						*depth_source = overlap.depth_source;
					}
					return refuse(m_slot_images[candidate].info.IsDepth() || desc.info.IsDepth()
					                  ? RunReport::NullImageCause::DepthImageShape
					                  : RunReport::NullImageCause::SmallerImage);
				}
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    uint32_t    level = 0;
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent &&
					       (image->HasGpuContent() || image->binding.is_target ||
					        image->binding.shader_write) &&
					       !(BaseTrimEnabled() &&
					         ChainLevel(full_chain ? *full_chain : desc.info, image->info, level));
			    })) {
				return refuse(RunReport::NullImageCause::HeapImageExtent);
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				const bool keep_dirty = owner.IsMaybeCpuDirty() ||
				                        (!BcAlias::Writes(desc.type) && owner.IsCpuDirty());
				if (candidate != result && owner.registered && !keep_dirty &&
				    BcAlias::NeedsResolve(m_slot_images[result].info, desc.type, owner)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			if (exact_format && resolved.info.pixel_format != desc.info.pixel_format) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				if (KeepsBoundDepth(desc.type, resolved)) {
					(void)refuse(RunReport::NullImageCause::BoundDepthTarget);
					return NullForBoundDepth(desc, resolved);
				}
				if (resolved.IsGpuModified() && RefreshesAsCopySource(resolved) &&
				    resolved.info.resources.levels == desc.info.resources.levels) {
					result = ExpandImage(desc.info, result, desc.Allocation());
				} else {
					FreeImage(result);
					result = {};
				}
			}
		}
		if (result && same_backing && desc.type != BindingType::VideoOut) {
			auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
			std::memcpy(&exact.info, &desc.info, sizeof(ImageInfo));
			exact.id           = result;
			exact.epoch        = m_image_set_epoch;
			exact.exact_format = exact_format;
			exact.binding      = desc.type;
			exact.valid        = true;
		}
		if (!result) {
			result         = InsertImage(desc.info, desc.Allocation());
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		auto& image = m_slot_images[result];
		if (desc.type == BindingType::VideoOut) image.backing.charge.Reclassify(MemoryTelemetry::Kind::Color);
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		Common::ScopedLock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::RefreshImages(std::span<const ImageId> ids) {
	if (ids.empty()) return;
	Common::ScopedLock   lock {m_lock};
	std::vector<ImageId> batch;
	for (const auto id: ids) {
		if (m_slot_images.try_get(id) != nullptr && QueueRefresh(id)) batch.push_back(id);
	}
	std::ranges::sort(batch, {}, &ImageId::index);
	batch.erase(std::ranges::unique(batch).begin(), batch.end());
	UploadImages(batch);
}

bool TextureCache::QueueRefresh(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		RefreshImage(id);
		return false;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
		SyncGpuModifiedPages(image);
	}
	const bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return false;
	}
	if (!cpu_dirty) {
		return false;
	}
	const auto binding = UploadBinding(image);
	if (image.info.samples > 1 || binding == BindingType::DepthTarget || image.IsPartiallyCpuDirty() ||
	    IsPromotedR8(image.info) ||
	    (!image.info.IsTiled() && image.info.GetColorTransform() != ColorTransform::None) ||
	    (!image.IsBufferModified() && image.write_count == 0 && IsTargetImage(image) && WasDiscardedTarget(image))) {
		InitializeImage(id);
		return false;
	}
	if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
	    (image.info.resources.layers == 0 || image.info.data.size % image.info.resources.layers != 0 ||
	     image.backing.samples != 1)) {
		EXIT("TextureCache: invalid color-attachment upload\n");
	}
	return true;
}

void TextureCache::UploadImages(std::vector<ImageId>& ids) {
	constexpr uint64_t RoundBytes   = 64ull * 1024 * 1024;
	constexpr uint64_t ScratchBytes = 256ull * 1024 * 1024;
	struct Item {
		ImageId    id;
		vk::Buffer source;
		uint64_t   offset = 0;
		uint64_t   linear = 0;
		bool       tiled  = false;
	};
	const auto                           alignment = m_tiler.DetileAlignment();
	std::vector<Item>                    items;
	std::vector<ImageId>                 rest;
	std::vector<vk::ImageMemoryBarrier2> barriers;
	uint32_t                             restarts = 0;
	while (!ids.empty()) {
		items.clear();
		auto     tick    = m_scheduler.CurrentTick();
		uint64_t bytes   = 0;
		uint64_t scratch = 0;
		for (size_t next = 0; next < ids.size(); ++next) {
			const auto& image  = m_slot_images[ids[next]];
			const bool  tiled  = image.info.IsTiled();
			const auto  linear = tiled ? Common::AlignUp(image.info.LinearSize(), alignment) : 0u;
			if (!items.empty() && (bytes + image.info.data.size > RoundBytes || scratch + linear > ScratchBytes)) break;
			const auto [source, offset] = m_buffer_cache.ObtainRangeForImage(image.info.data.address, image.info.data.size);
			if (source == nullptr) {
				EXIT("TextureCache: failed to obtain image upload source\n");
			}
			if (m_scheduler.CurrentTick() != tick) {
				if (++restarts > 2) {
					for (const auto id: ids) InitializeImage(id);
					return;
				}
				tick = m_scheduler.CurrentTick();
				items.clear();
				bytes   = 0;
				scratch = 0;
				next    = static_cast<size_t>(-1);
				continue;
			}
			items.push_back({ids[next], source->Handle(), offset, scratch, tiled});
			bytes += image.info.data.size;
			scratch += linear;
		}
		size_t                    done   = items.size();
		const TileManager::Result target = scratch != 0 ? m_tiler.GetScratchBuffer(scratch) : TileManager::Result {};
		m_scheduler.EndRendering();
		if (scratch != 0) {
			vk::MemoryBarrier2 before {};
			before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands | vk::PipelineStageFlagBits2::eHost;
			before.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eHostWrite;
			before.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
			before.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
			                       vk::AccessFlagBits2::eUniformRead;
			vk::DependencyInfo dependency {};
			dependency.setMemoryBarriers(before);
			m_scheduler.Current().Handle().pipelineBarrier2(dependency);
			for (size_t i = 0; i < items.size(); ++i) {
				if (!items[i].tiled) continue;
				m_tiler.DetileInto(items[i].source, items[i].offset, m_slot_images[items[i].id].info, target.buffer,
				                   target.offset + items[i].linear);
				if (m_scheduler.CurrentTick() != tick) {
					done = i;
					break;
				}
			}
		}
		const size_t round = items.size();
		rest.clear();
		if (done != items.size() || m_scheduler.CurrentTick() != tick) {
			if (++restarts > 2) {
				for (const auto id: ids) InitializeImage(id);
				return;
			}
			for (size_t i = 0; i < items.size(); ++i) {
				if (i >= done || !items[i].tiled) rest.push_back(items[i].id);
			}
			std::erase_if(items, [&](const Item& item) {
				return std::ranges::find(rest, item.id) != rest.end();
			});
		}
		barriers.clear();
		for (const auto& item: items) {
			auto& image = m_slot_images[item.id];
			const auto image_barriers = image.GetBarriers(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
			                                              vk::PipelineStageFlagBits2::eCopy, {});
			barriers.insert(barriers.end(), image_barriers.begin(), image_barriers.end());
		}
		if (!items.empty()) {
			m_scheduler.EndRendering();
			auto               command = m_scheduler.Current().Handle();
			vk::MemoryBarrier2 sources {};
			sources.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands | vk::PipelineStageFlagBits2::eHost;
			sources.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eHostWrite;
			sources.dstStageMask  = vk::PipelineStageFlagBits2::eCopy;
			sources.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
			vk::DependencyInfo dependency {};
			dependency.dependencyFlags = vk::DependencyFlagBits::eByRegion;
			dependency.setMemoryBarriers(sources);
			dependency.setImageMemoryBarriers(barriers);
			command.pipelineBarrier2(dependency);
			for (const auto& item: items) {
				auto&      image  = m_slot_images[item.id];
				const auto buffer = item.tiled ? target.buffer : item.source;
				const auto offset = item.tiled ? target.offset + item.linear : item.offset;
				const auto copies = image.info.BufferCopies(offset);
				command.copyBufferToImage(buffer, image.backing.image, image.TransferDstLayout(),
				                          static_cast<uint32_t>(copies.size()), copies.data());
			}
			vk::MemoryBarrier2 after {};
			after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
			after.srcAccessMask = vk::AccessFlagBits2::eTransferRead;
			after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
			after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
			vk::DependencyInfo release {};
			release.setMemoryBarriers(after);
			command.pipelineBarrier2(release);
			for (const auto& item: items) {
				auto& image = m_slot_images[item.id];
				++image.uploads;
				Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes,
				                           item.tiled ? image.info.LinearSize() : image.info.data.size);
				image.ClearBufferModified();
				if (image.ConsumeGpuOverwrittenByCpu()) {
					image.ClearGpuModified();
				}
				image.RefreshComplete();
				SyncGpuModifiedPages(image);
			}
		}
		rest.insert(rest.end(), ids.begin() + static_cast<std::ptrdiff_t>(round), ids.end());
		ids.swap(rest);
	}
}

void TextureCache::UpdateImage(ImageId id) {
	Common::ScopedLock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
	MaterializeHtileClear(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	Common::ScopedLock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
			if (!owner->registered) {
				return;
			}
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		uint64_t selected_sequence = 0;
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size != size) {
				continue;
			}
			auto sequence = image.gpu_write_sequence;
			if (image.depth_id && m_slot_images[image.depth_id].registered) {
				sequence = std::max(sequence, m_slot_images[image.depth_id].gpu_write_sequence);
			}
			if (!selected || sequence > selected_sequence) {
				selected          = id;
				selected_sequence = sequence;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc,
                                       std::source_location caller) {
	if (desc.type == BindingType::Storage) {
		CollectHotPagesOf(id);
	}
	Common::ScopedLock lock {m_lock};
	if (m_slot_images[id].is_depth_copy && desc.type == BindingType::Texture) {
		RefreshDepthCopy(id);
		return m_slot_images[id].FindView(desc.view_info, caller);
	}
	if (m_slot_images[id].is_stencil_copy &&
	    (desc.type == BindingType::Texture || desc.type == BindingType::Storage)) {
		if (desc.type == BindingType::Storage) {
			const auto association = m_slot_images[id].depth_copy_source;
			if (association) {
				const auto depth_id = m_slot_images[association].depth_id;
				EXIT_NOT_IMPLEMENTED(m_slot_images[depth_id].binding.is_target);
			}
		}
		RefreshStencilCopy(id);
		return m_slot_images[id].FindView(desc.view_info, caller);
	}
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	RefreshImage(id);
	MaterializeHtileClear(id);
	if (image.info.HasStencil() &&
	    desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(image);
			TrackImageDownload(id, image);
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info, caller);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	CollectHotPagesOf(id);
	Common::ScopedLock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (!image.usage.render_target) {
		image.usage.render_target = true;
		image.backing.charge.Reclassify(MemoryTelemetry::Kind::Color);
		image.StateChanged();
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindImageView(ImageId id, const ImageViewInfo& view_info) {
	Common::ScopedLock lock {m_lock};
	auto&              image = m_slot_images[id];
	TouchImage(image);
	return image.FindView(view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc, ImageId* stencil,
                                           vk::ClearDepthStencilValue clear) {
	CollectHotPagesOf(id);
	if (desc.info.HasMetadata() && m_pending_meta_count.load(std::memory_order_acquire) != 0 &&
	    m_page_manager.HasHotPages()) {
		m_scheduler.Context().CollectHotPageWrites(desc.info.metadata.range.address, desc.info.metadata.range.size);
	}
	Common::ScopedLock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition "
		     "(depth 0x%016" PRIx64 " format %d %ux%u %ux%u, registered %d, stencil plane %d, "
		     "rebind %d)\n",
		     image.info.data.address, static_cast<int>(image.info.pixel_format),
		     image.info.extent.width, image.info.extent.height, image.info.resources.levels,
		     image.info.resources.layers, image.registered ? 1 : 0, image.depth_id ? 1 : 0,
		     image.binding.needs_rebind ? 1 : 0);
	}
	TouchImage(image);
	if (desc.info.HasStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	image.info.stencil = desc.info.stencil;
	if (image.info.metadata != desc.info.metadata) {
		image.info.metadata = desc.info.metadata;
		image.color_metadata_base.reset();
		if (const auto mapped = MapColorMetadataSubresource(image.info, desc.info)) {
			image.color_metadata_base = mapped->canonical_base;
		}
		image.NotifyDccClearWatched();
	}
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted) {
			const auto next = m_surface_meta_insert_epoch.load(std::memory_order_relaxed) + 1u;
			m_surface_meta_inserts[next % SurfaceMetaInsertHistory] = {
			    desc.info.metadata.range.address, std::max<uint64_t>(desc.info.metadata.range.size, uint64_t {1})};
			m_surface_meta_insert_epoch.store(next, std::memory_order_release);
		}
		if (!inserted && metadata->second.owner && metadata->second.owner != id) {
			if (auto* old_owner = m_slot_images.try_get(metadata->second.owner)) {
				old_owner->pending_htile_clear.store(false, std::memory_order_release);
			}
		}
		if (inserted || metadata->second.owner != id) {
			metadata->second.clear_mask.reset();
			ApplyPendingMetaClears(image.info, metadata->second);
		} else {
			DropPendingMetaClears(image.info.metadata.range.address, image.info.metadata.range.size);
		}
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		metadata->second.owner = id;
		metadata->second.clear_value = clear;
		SyncPendingHtileClear(image, metadata->second);
		m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	} else {
		image.pending_htile_clear.store(false, std::memory_order_release);
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (desc.info.HasStencil()) {
		const auto association = AssociateStencil(id, desc.info.stencil);
		RefreshImage(association);
		if (stencil != nullptr) {
			*stencil = association;
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::CollectHotPagesOf(ImageId id) {
	if (!m_page_manager.HasHotPages()) {
		return;
	}
	uint64_t begin = 0;
	uint64_t end   = 0;
	{
		Common::ScopedLock lock {m_lock};
		const auto&      image = m_slot_images[id];
		const auto&      info = image.retile_stencil_copy && image.depth_copy_source
		                            ? m_slot_images[image.depth_copy_source].info
		                            : image.info;
		begin                 = info.data.address;
		end                   = info.data.End();
		if (info.HasStencil()) {
			begin = std::min(begin, info.stencil.address);
			end   = std::max(end, info.stencil.End());
		}
	}
	if (end > begin) {
		m_scheduler.Context().CollectHotPageWrites(begin, end - begin);
	}
}

void TextureCache::MarkGpuWritten(ImageId id) {
	CollectHotPagesOf(id);
	Common::ScopedLock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
	SyncGpuModifiedPages(image);
	image.gpu_write_sequence =
	    Image::gpu_write_sequences.fetch_add(1u, std::memory_order_relaxed) + 1u;
	DropPendingMetaClears(image.info.data.address, image.info.data.size);
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	Common::ScopedLock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
			if (depth.info.stencil.address != address) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = owner.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
			                                 : vk::ImageAspectFlagBits::eColor;
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = candidate == vk::ImageAspectFlagBits::eStencil ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	const ClearLayers run {range.baseArrayLayer, range.layerCount, clear};
	ClearImageLayers(command, id, format, range, {&run, 1});
}

void TextureCache::ClearImageLayers(CommandBuffer& command, ImageId id, vk::Format format,
                                    const vk::ImageSubresourceRange& range, std::span<const ClearLayers> runs,
                                    bool preserve_clear_content) {
	auto&      image            = m_slot_images[id];
	const bool depth_only_clear = image.info.IsDepth() && range.aspectMask == vk::ImageAspectFlagBits::eDepth;
	const bool already_clean_gpu =
	    preserve_clear_content && (!image.info.IsDepth() || depth_only_clear) && image.IsGpuModified() &&
	    !image.IsBufferModified() && !image.IsCpuDirty();
	bool keep_clear_content = false;
	bool all_runs_applied   = false;
	if (already_clean_gpu) {
		const auto encode_clear = [&](const vk::ClearValue& clear) {
			if (!depth_only_clear) return clear.color;
			vk::ClearColorValue encoded {};
			uint32_t            depth_bits = 0;
			std::memcpy(&depth_bits, &clear.depthStencil.depth, sizeof(depth_bits));
			encoded.uint32[0] = depth_bits;
			return encoded;
		};
		const auto clear_compatible = [&](const Image::AppliedColorClear& prev, const vk::ClearColorValue& color) {
			if (depth_only_clear) {
				return prev.format == format && prev.color.uint32[0] == color.uint32[0];
			}
			return ColorClearCompatible(prev.format, prev.color, format, color);
		};
		const auto cv = image.ContentVersion();
		if (image.applied_clears_version != cv) {
			image.applied_clears.clear();
			image.applied_clears_version = cv;
		}
		bool             conflict         = false;
		constexpr size_t MaxAppliedClears = 512;
		for (const auto& run: runs) {
			const uint32_t run_end   = run.first + run.count;
			const auto     run_color = encode_clear(run.clear);
			for (const auto& prev: image.applied_clears) {
				if (prev.level != range.baseMipLevel) continue;
				const uint32_t prev_end = prev.first_layer + prev.layer_count;
				if (run.first < prev_end && prev.first_layer < run_end &&
				    !clear_compatible(prev, run_color)) {
					conflict = true;
					break;
				}
			}
			if (conflict) break;
		}
		if (!conflict && image.applied_clears.size() + runs.size() <= MaxAppliedClears) {
			keep_clear_content = true;
			all_runs_applied   = true;
			for (const auto& run: runs) {
				const auto run_color = encode_clear(run.clear);
				const bool exists    = std::ranges::any_of(
				    image.applied_clears, [&](const Image::AppliedColorClear& prev) {
					    return prev.level == range.baseMipLevel && prev.first_layer == run.first &&
					           prev.layer_count == run.count && clear_compatible(prev, run_color);
				    });
				if (!exists) {
					all_runs_applied = false;
					image.applied_clears.push_back(
					    {range.baseMipLevel, run.first, run.count, format, run_color});
				}
			}
		}
	}
	const auto aspects = image.info.IsDepth() ? ImageViewOps::DepthAspectMask(image.backing.format)
	                                          : vk::ImageAspectFlagBits::eColor;
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	if (all_runs_applied && range.levelCount == 1 && !runs.empty()) {
		DropPendingMetaClears(image.info.data.address, image.info.data.size);
		return;
	}
	uint32_t cleared = 0;
	for (const auto& run: runs) cleared += run.count;
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && cleared == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	const bool needs_rendering = format != image.backing.format ||
	                             (image.info.IsVolume() && (!full_image || runs.size() != 1));
	const auto max_layers = m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers;
	const bool mixed_attachment = runs.size() > 1 && range.aspectMask == vk::ImageAspectFlagBits::eColor &&
	                              range.levelCount == 1 && range.layerCount <= max_layers &&
	                              (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
	                              (m_graphics.GetFormatProperties(format).optimalTilingFeatures &
	                               vk::FormatFeatureFlagBits::eColorAttachment);
	if (needs_rendering || mixed_attachment) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor || range.levelCount != 1);
		const auto native = command.Handle();
		for (uint32_t offset = 0; offset < range.layerCount;) {
			const auto first = range.baseArrayLayer + offset;
			const auto count = std::min(range.layerCount - offset, max_layers);
			const bool uniform = runs.size() == 1 && runs.front().first <= first &&
			                     runs.front().first + runs.front().count >= first + count;
			const auto area = BeginColorRendering(image, format, range.baseMipLevel, first, count,
			                                      uniform ? &runs.front().clear : nullptr, native,
			                                      keep_clear_content);
			if (!uniform) {
				for (const auto& run: runs) {
					const auto begin = std::max(run.first, first);
					const auto end = std::min(run.first + run.count, first + count);
					if (begin >= end) continue;
					const vk::ClearAttachment attachment {vk::ImageAspectFlagBits::eColor, 0, run.clear};
					const vk::ClearRect rect {area, begin - first, end - begin};
					native.clearAttachments(1, &attachment, 1, &rect);
				}
			}
			native.endRendering();
			offset += count;
		}
	} else {
		Image::Barriers barriers;
		for (const auto& run: runs) {
			const ImageSubresourceRange cleared {range.baseMipLevel, range.levelCount, run.first, run.count};
			const auto run_barriers =
			    image.GetBarriers(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
			                      vk::PipelineStageFlagBits2::eTransfer, cleared, keep_clear_content);
			barriers.insert(barriers.end(), run_barriers.begin(), run_barriers.end());
			if (image.info.IsVolume()) {
				break;
			}
		}
		if (!barriers.empty()) {
			vk::DependencyInfo dependency {};
			dependency.setImageMemoryBarriers(barriers);
			command.Handle().pipelineBarrier2(dependency);
		}
		for (const auto& run: runs) {
			auto native_range = range;
			native_range.baseArrayLayer = image.info.IsVolume() ? 0 : run.first;
			native_range.layerCount = image.info.IsVolume() ? 1 : run.count;
			if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
				command.Handle().clearColorImage(image.backing.image, image.TransferDstLayout(),
				                                 &run.clear.color, 1, &native_range);
			} else {
				command.Handle().clearDepthStencilImage(image.backing.image, image.TransferDstLayout(),
				                                        &run.clear.depthStencil, 1, &native_range);
			}
		}
	}
	if (keep_clear_content && image.IsGpuModified() && !image.IsBufferModified() && !image.IsCpuDirty()) {
		image.LayoutChanged(false);
		image.gpu_write_sequence = Image::gpu_write_sequences.fetch_add(1u, std::memory_order_relaxed) + 1u;
		DropPendingMetaClears(image.info.data.address, image.info.data.size);
	} else {
		CommitGpuWrite(image);
	}
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             const CommandRecorder& command,
                                             bool from_color_clear) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(image.PreferredLayout(vk::ImageLayout::eColorAttachmentOptimal),
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command, from_color_clear);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = image.PreferredLayout(vk::ImageLayout::eColorAttachmentOptimal);
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.linear_slice_stride != 0 ? info.linear_slice_stride
	                                                                : info.mip_layout[0].linear_size;
	const auto     transfer_bytes   = DepthAspectTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	if (guest_slice > full_slice_size) {
		EXIT("TextureCache: depth download of %ux%u (pitch %u, %u levels, %u layers, tile mode %u, format %d, "
		     "%u bytes per block): guest slice %" PRIu64 " bytes > linear slice %" PRIu64 "\n",
		     info.extent.width, info.extent.height, info.pitch, info.resources.levels, layers,
		     static_cast<uint32_t>(info.tile_mode), static_cast<int>(info.pixel_format),
		     info.bytes_per_block, guest_slice, static_cast<uint64_t>(full_slice_size));
	}
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
#if defined(ANYPS5_KYTY)
			m_tiler.TileImage(image, copies, destination, destination_offset, info.data.size);
#else
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
#endif
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Capacity(destination_offset)};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
#if defined(ANYPS5_KYTY)
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size, destination,
		             destination_offset, info.data.size, info);
#else
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
#endif
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (IsPromotedR8(info)) {
		EXIT_IF(destination_offset > destination.Size());
		const auto guest_size = info.LinearSize(levels);
		const auto copies = info.BufferCopies(0, levels);
		const auto host_copies = R8HostCopies(copies);
		auto host_linear = m_tiler.GetScratchBuffer(R8HostBytes(guest_size), destination.Handle());
		image.Download(host_copies, host_linear.buffer, host_linear.offset, host_linear.size);
		const bool tiled = info.IsTiled();
		auto guest_linear = tiled
		    ? m_tiler.GetScratchBuffer(guest_size, host_linear.buffer)
		    : TileManager::Result {destination.Handle(), destination_offset,
		                           destination.Size() - destination_offset};
		bool staged = false;
		if (!tiled) {
			EXIT_IF(guest_size > destination_size || guest_size > guest_linear.size);
			if (!HasR8WordCapacity(guest_linear, guest_size)) {
				auto scratch = m_tiler.GetScratchBuffer(guest_size, host_linear.buffer);
				CopyR8Buffer(m_scheduler, destination.Handle(), destination_offset,
				             scratch.buffer, scratch.offset, guest_size, true);
				guest_linear = scratch;
				staged = true;
			}
		}
		ConvertR8Copies(m_tiler, host_linear, guest_linear, copies,
		                TileManager::R8Direction::Demote);
		if (tiled) {
#if defined(ANYPS5_KYTY)
			m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
			             destination, destination_offset, destination_size, info, levels);
#else
			m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
			             destination.Handle(), destination_offset, destination_size, info, levels);
#endif
		} else if (staged) {
			CopyR8Buffer(m_scheduler, guest_linear.buffer, guest_linear.offset,
			             destination.Handle(), destination_offset, guest_size, false);
		}
		return;
	}
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
#if defined(ANYPS5_KYTY)
		m_tiler.TileImage(image, copies, destination, destination_offset, destination_size, levels);
#else
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
#endif
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeRangeFromImage(uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	Common::ScopedLock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	if (!image.SafeToDownload()) {
		return false;
	}
	auto&      buffer  = *m_storage;
	const auto address = image.info.data.address;
	uint64_t   available = 0;
	m_guest_mirror->ForEachOwned(address, image.info.data.size, [&](uint64_t begin, uint64_t end) {
		if (begin == address + available) available = end - address;
	});
	available = m_guest_mirror->ContiguousSize(address, available);
	if (available == 0) {
		return false;
	}
	const auto buf_offset = buffer.Offset(address);
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (available >= image.info.data.size) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	InvalidateCopyFeedback(image.info.data.address, copy_size);
	m_texture_cache.MaterializeHtileClear(selected);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	m_gpu_write_epochs.NoteWrite(address, copy_size);
	NoteHeapTransfer(address, copy_size);
	return true;
}

#if defined(ANYPS5_KYTY)
static bool CompareWriteBackEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_COMPARE_WRITE_BACK");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_COMPARE_WRITE_BACK: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

namespace {

class PooledBytes {
public:
	PooledBytes() = default;
	PooledBytes(std::unique_ptr<uint8_t[]> data, uint64_t capacity)
	    : m_data(std::move(data)), m_capacity(capacity) {}
	PooledBytes(PooledBytes&& other) noexcept = default;
	PooledBytes& operator=(PooledBytes&& other) noexcept {
		Return();
		m_data     = std::move(other.m_data);
		m_capacity = other.m_capacity;
		return *this;
	}
	PooledBytes(const PooledBytes&)            = delete;
	PooledBytes& operator=(const PooledBytes&) = delete;
	~PooledBytes() { Return(); }

	[[nodiscard]] uint8_t* Data() const noexcept { return m_data.get(); }
	explicit operator bool() const noexcept { return m_data != nullptr; }

	static PooledBytes Acquire(uint64_t size);

private:
	struct Free {
		std::unique_ptr<uint8_t[]> data;
		uint64_t                   capacity = 0;
	};
	struct Pool {
		~Pool() { MemoryTelemetry::cpu_copies.fetch_sub(bytes, std::memory_order_relaxed); }
		std::mutex        mutex;
		std::vector<Free> free;
		uint64_t          bytes = 0;
	};
	static constexpr uint64_t MaxPooledBytes = 64ull * 1024 * 1024;
	static Pool&              Shared() {
		static Pool pool;
		return pool;
	}
	void Return() noexcept;

	std::unique_ptr<uint8_t[]> m_data;
	uint64_t                   m_capacity = 0;
};

PooledBytes PooledBytes::Acquire(uint64_t size) {
	auto& pool = Shared();
	{
		std::scoped_lock lock {pool.mutex};
		auto             best = pool.free.end();
		for (auto it = pool.free.begin(); it != pool.free.end(); ++it) {
			if (it->capacity >= size && (best == pool.free.end() || it->capacity < best->capacity)) {
				best = it;
			}
		}
		if (best != pool.free.end()) {
			PooledBytes bytes {std::move(best->data), best->capacity};
			pool.bytes -= best->capacity;
			pool.free.erase(best);
			return bytes;
		}
	}
	auto data = std::make_unique_for_overwrite<uint8_t[]>(size);
	MemoryTelemetry::cpu_copies.fetch_add(size, std::memory_order_relaxed);
	return {std::move(data), size};
}

void PooledBytes::Return() noexcept {
	if (!m_data || m_capacity > MaxPooledBytes) {
		m_data.reset();
		return;
	}
	auto&            pool = Shared();
	std::scoped_lock lock {pool.mutex};
	pool.bytes += m_capacity;
	pool.free.push_back({std::move(m_data), m_capacity});
	while (pool.bytes > MaxPooledBytes) {
		const auto smallest = std::ranges::min_element(pool.free, {}, &Free::capacity);
		pool.bytes -= smallest->capacity;
		MemoryTelemetry::cpu_copies.fetch_sub(smallest->capacity, std::memory_order_relaxed);
		pool.free.erase(smallest);
	}
}

void WriteBackChanged(uint64_t address, const uint8_t* result, uint8_t* snapshot,
                      uint64_t size, RangeSet& written) {
	const auto counts = CompareWriteBackPieces(
	    address, result, snapshot, size, LibKernel::Memory::TryReadBacking,
	    [&written](uint64_t at, const uint8_t* data, uint64_t bytes) {
		    LibKernel::Memory::WriteBacking(at, data, bytes);
		    AddWrittenPages(written, at, bytes);
	    });
	if (counts.kept != 0) {
		char detail[128];
		std::snprintf(detail, sizeof(detail),
		              "%" PRIu64 " bytes kept, %" PRIu64 " of %" PRIu64 " bytes written",
		              counts.kept, counts.written, size);
		Common::HackNotice::Report("image write-back kept bytes the game wrote after the read",
		                           "TextureCache::DownloadImageMemory", 0, address, detail);
	}
}

}
#endif

bool TextureCache::DownloadImageMemory(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	MaterializeHtileClear(id);
	const auto range = image.info.data;
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
#if defined(ANYPS5_KYTY)
	PooledBytes snapshot;
	if (CompareWriteBackEnabled()) {
		snapshot = PooledBytes::Acquire(range.size);
		std::memcpy(snapshot.Data(), download.mapped, range.size);
	}
#endif
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	auto write_back = std::make_shared<WriteBack>(range, m_scheduler.CurrentTick());
	{
		Common::ScopedLock write_back_lock {m_write_back_mutex};
		m_write_backs.push_back(write_back);
	}
	if (m_readback_storage_images) {
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	m_scheduler.DeferPriorityOperation(
	    [this, download = std::move(download), write_back = std::move(write_back),
	     trapped = m_readback_storage_images
#if defined(ANYPS5_KYTY)
	     , snapshot = std::move(snapshot)
#endif
	] {
		    const auto range = write_back->range;
		    download.buffer->Invalidate(download.offset, range.size);
		    RangeSet written;
		    {
			    Common::ScopedLock publication_lock {write_back->publication_mutex};
			    uint64_t cursor = range.address;
			    const auto publish_until = [&](uint64_t end) {
				    if (end == cursor) {
					    return;
				    }
				    const auto offset = cursor - range.address;
				    const auto size = end - cursor;
#if defined(ANYPS5_KYTY)
				    if (snapshot) {
					    WriteBackChanged(cursor, download.mapped + offset, snapshot.Data() + offset, size, written);
					    return;
				    }
#endif
				    LibKernel::Memory::WriteBacking(cursor, download.mapped + offset, size);
				    AddWrittenPages(written, cursor, size);
			    };
			    write_back->superseded.ForEach([&](uint64_t begin, uint64_t end) {
				    publish_until(begin);
				    cursor = end;
			    });
			    publish_until(range.End());
		    }
		    written.ForEach([&](uint64_t begin, uint64_t end) {
			    m_buffer_cache.InvalidateUnlessGpuModified(begin, end - begin);
		    });
		    if (trapped) {
			    m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
		    }
		    Common::ScopedLock write_back_lock {m_write_back_mutex};
		    std::erase(m_write_backs, write_back);
	    },
	    range.address, range.size);
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	Common::ScopedLock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back->range.address < end && begin < write_back->range.End()) {
			tick = std::max(tick, write_back->tick);
		}
	}
	return tick;
}

void TextureCache::ProtectPendingImageWriteBacks(uint64_t address, uint64_t size) {
	std::vector<std::shared_ptr<WriteBack>> overlaps;
	const auto end = address + size;
	{
		Common::ScopedLock write_back_lock {m_write_back_mutex};
		for (const auto& write_back: m_write_backs) {
			if (address < write_back->range.End() && write_back->range.address < end) {
				overlaps.push_back(write_back);
			}
		}
	}
	for (const auto& write_back: overlaps) {
		const auto first = std::max(address, write_back->range.address);
		const auto last = std::min(end, write_back->range.End());
		Common::ScopedLock publication_lock {write_back->publication_mutex};
		write_back->superseded.Add(first, last - first);
	}
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size) {
	DropPendingMetaClears(address, size);
	Common::ScopedLock lock {m_lock};
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (image.info.data.address != address) {
			return;
		}
		image.ClearGpuModified();
		SyncGpuModifiedPages(image);
		image.MarkBufferModified();
	});
}

void TextureCache::ApplyPartialBufferCopy(uint64_t address, uint64_t size, const Buffer& buffer,
                                         uint64_t buffer_offset) {
	if (((address | size | buffer_offset) & 3u) != 0 || !MayHoldRegisteredPages(address, size)) {
		return;
	}
	Common::ScopedLock lock {m_lock};
	ImageId target {};
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) {
		if (target) {
			target = {};
			return true;
		}
		target = id;
		return false;
	});
	if (!target) return;

	auto&       image = m_slot_images[target];
	const auto& info  = image.info;
	if (address <= info.data.address || address + size > info.data.End() ||
	    (info.data.address & 3u) != 0 || !image.SafeToDownload() || image.depth_id ||
	    info.IsDepth() || info.HasStencil() || info.HasMetadata() || info.IsBlock() ||
	    info.type != Prospero::ImageType::kColor2D || info.resources.levels != 1 ||
	    info.resources.layers != 1 || !CanDownload(image)) {
		return;
	}

	auto& scratch = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = m_graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (info.data.size > scratch.Size() ||
	    (info.IsTiled() && (!info.HasTiledLayout() || std::max(info.data.size, info.LinearSize()) > limit))) {
		return;
	}
	DownloadImage(image, scratch, 0, info.data.size, info.resources.levels);
	scratch.CopyFrom(m_scheduler.Current(), buffer, buffer_offset, address - info.data.address,
	                 size);
	UploadImage(image, scratch, 0);
	CommitGpuWrite(image);
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	Common::ScopedLock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || IsPromotedR8(info) ||
	    address < info.data.address || source_modified) {
		return false;
	}
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.first_tail_level -= std::min(first, info.first_tail_level);
	uint64_t linear = 0;
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
		mip.linear_offset = Common::AlignUp<uint64_t>(linear, std::max(info.bytes_per_block, 4u));
		linear            = mip.linear_offset + mip.linear_size;
	}
	const auto mapping = LibKernel::Memory::BackingEpoch();
	const bool registered = m_buffer_cache.IsRegionRegistered(source, size);
	const auto cpu_epoch = registered ? TrackedCpuEpoch(m_buffer_cache, m_page_manager, {source, size}) : 0;
	auto& memo = (*m_detile_copies)[targets.front().index % m_detile_copies->size()];
	DetileCopy copy_state {image.serial, address, source, size, cpu_epoch, mapping, m_image_set_epoch,
	                       m_buffer_cache.RegistrationEpoch(), image.write_count, ImageVersion(targets.front())};
	const auto [buffer, source_offset] = m_buffer_cache.ObtainRange(source, size, false);
	const bool reusable = cpu_epoch != 0 && FullyWatched(image);
	const bool clean_copy = reusable && memo == copy_state &&
	                        m_buffer_cache.NeverGpuWritten(source, size) && m_buffer_cache.NeverGpuWritten(address, size) &&
	                        !m_scheduler.HasPendingGuestOperations(source, size) &&
	                        !m_scheduler.HasPendingGuestOperations(address, size) &&
	                        m_buffer_cache.CpuModificationEpoch(source, size) == cpu_epoch &&
	                        LibKernel::Memory::BackingEpoch() == mapping;
	if (clean_copy) {
		DropPendingMetaClears(address, size);
		return true;
	}
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	if (reusable && HasSoleBacking({source, size}) && HasSoleBacking(image.info.data)) {
		copy_state.writes = image.write_count;
		copy_state.version = ImageVersion(targets.front());
		memo = copy_state;
	}
	DropPendingMetaClears(address, size);
	return true;
}

bool TextureCache::IsRegionGpuModified(uint64_t address, uint64_t size, bool include_depth_aliases) {
	if (!GuestRange {address, size}.Valid() || !MayHoldRegisteredPages(address, size)) {
		return false;
	}
	Common::ScopedLock lock {m_lock};
	bool             modified = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		const bool aliases_modified_depth = include_depth_aliases && image.depth_id && m_slot_images[image.depth_id].IsGpuModified();
		modified = !image.IsDefinitelyCpuDirty() && (image.depth_id ? aliases_modified_depth : image.IsGpuModified());
		return modified;
	});
	return modified;
}

std::optional<bool> TextureCache::TryIsRegionGpuModified(uint64_t address, uint64_t size,
                                                         bool include_depth_aliases) KYTY_NO_THREAD_SAFETY_ANALYSIS {
	if (!GuestRange {address, size}.Valid() || !MayHoldImages(address, size)) {
		return false;
	}
	if (!m_lock.TryLockSpinning()) {
		return std::nullopt;
	}
	std::unique_lock lock {m_lock, std::adopt_lock};
	bool             modified = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		const bool aliases_modified_depth = include_depth_aliases && image.depth_id && m_slot_images[image.depth_id].IsGpuModified();
		modified = !image.IsDefinitelyCpuDirty() && (image.depth_id ? aliases_modified_depth : image.IsGpuModified());
		return modified;
	});
	return modified;
}

bool TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	DisarmDccMetadataWatch(address, size, true);
	DropPendingMetaClearsAround(address, size);
	if (m_settled.MaybeSettled(address, size)) {
		ForgetSettledMetadata(address, size);
	}
	uint64_t first          = 0;
	uint64_t last_exclusive = 0;
	if (AtomicPageCounts::TryGetPageRange(address, size, first, last_exclusive) &&
	    !m_registered_4k_pages.Any(first, last_exclusive)) {
		return false;
	}
	if (CommandScheduler::InDeferredOperation() && !GuestGpu::IsGpuThread()) {
		return InvalidateFromCompletion(address, size);
	}
	FlushLazyReadback(address, size);
	Common::ScopedLock lock {m_lock};
	return InvalidateLocked(address, size);
}

bool TextureCache::InvalidateFromCompletion(uint64_t address, uint64_t size) {
	auto& gpu = m_scheduler.Context().GetGpu();
	if (gpu.IsStopping()) {
		FlushLazyReadback(address, size);
		Common::ScopedLock lock {m_lock};
		return InvalidateLocked(address, size);
	}
	bool       invalidated = false;
	const auto path        = InvalidateWithoutWaiting(
	    m_lock, [&]() KYTY_REQUIRES(m_lock) { return HasArmedReadback(address, size); },
	    [&]() KYTY_REQUIRES(m_lock) { invalidated = InvalidateLocked(address, size); },
	    [&] { DeferInvalidation(address, size); });
	return path == CompletionInvalidation::Deferred || invalidated;
}

void TextureCache::DeferInvalidation(uint64_t address, uint64_t size) {
	auto&      gpu        = m_scheduler.Context().GetGpu();
	const auto invalidate = [this, address, size] { (void)InvalidateMemory(address, size); };
	if (gpu.Pipelined() && gpu.PostReadbackCommand(invalidate)) {
		return;
	}
	gpu.SendCommand(invalidate);
}

bool TextureCache::InvalidateLocked(uint64_t address, uint64_t size) {
	const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			if (TryInvalidatePartial(owner, address, size, PartialDirtyGranule)) {
				continue;
			}
			owner.MarkCpuDirty();
			SyncGpuModifiedPages(owner);
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
	return image_ids.size() != 0;
}

bool TextureCache::IsMeta(uint64_t address) {
	Common::ScopedLock lock {m_lock};
	return OverlapsSurfaceMetaLocked(address, 1);
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t first, uint32_t count) {
	Common::ScopedLock lock {m_lock};
	const auto found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	const auto& mask = found->second.clear_mask;
	const uint64_t end = std::min<uint64_t>(uint64_t {first} + count, mask.size());
	for (auto layer = first; layer < end; ++layer) {
		if (mask.test(layer)) return true;
	}
	return false;
}

TextureCache::MetaSlices TextureCache::FindMetaSlices(GuestRange written) {
	if (!written.Valid()) {
		return {};
	}
	auto found = m_surface_metas.upper_bound(written.address);
	if (found == m_surface_metas.begin()) {
		return {};
	}
	--found;
	const auto* owner = m_slot_images.try_get(found->second.owner);
	if (owner == nullptr || owner->info.metadata.kind != ImageMetadataKind::Htile) {
		return {};
	}
	const auto range = owner->info.metadata.range;
	if (range.address != found->first || written.address >= range.End()) {
		return {};
	}
	const auto layers = owner->info.resources.layers;
	const auto stride = layers == 0 ? 0 : range.size / layers;
	if (stride == 0 || written.size < stride) {
		return {};
	}
	const auto offset = written.address - range.address;
	const auto clipped_end = std::min(written.End(), range.End()) - range.address;
	const auto first = offset / stride + (offset % stride != 0);
	const auto end = std::min<uint64_t>({clipped_end / stride, layers, found->second.clear_mask.size()});
	if (first >= end) {
		return {};
	}
	return {&found->second, static_cast<uint32_t>(first), static_cast<uint32_t>(end - first)};
}

void TextureCache::SyncPendingHtileClear(Image& image, const MetaDataInfo& meta) noexcept {
	bool pending =
	    image.info.metadata.kind == ImageMetadataKind::Htile && image.info.IsDepth() &&
	    !image.depth_id && !meta.clear_mask.none();
	if (pending) {
		pending           = false;
		const auto layers = std::min<uint32_t>(image.backing.layers, meta.clear_mask.size());
		for (uint32_t layer = 0; layer < layers; ++layer) {
			if (meta.clear_mask.test(layer)) {
				pending = true;
				break;
			}
		}
	}
	image.pending_htile_clear.store(pending, std::memory_order_release);
}

bool TextureCache::ClearMeta(GuestRange written) {
	Common::ScopedLock lock {m_lock};
	const auto [meta, first, count] = FindMetaSlices(written);
	if (meta == nullptr) {
		return false;
	}
	for (uint32_t layer = first; layer < first + count; ++layer) {
		meta->clear_mask.set(layer);
	}
	auto& owner = m_slot_images[meta->owner];
	SyncPendingHtileClear(owner, *meta);
	++owner.write_count;
	owner.HeapChanged();
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	return true;
}

TextureCache::MetaDataInfo* TextureCache::OwnedHtile(ImageId id, const Image& image) {
	const auto& htile = image.info.metadata;
	if (htile.kind != ImageMetadataKind::Htile || !image.info.IsDepth() || image.depth_id) {
		return nullptr;
	}
	const auto found = m_surface_metas.find(htile.range.address);
	return found != m_surface_metas.end() && found->second.owner == id ? &found->second : nullptr;
}

bool TextureCache::HasPendingHtileClear(ImageId, const Image& image) const noexcept {
	return image.info.metadata.kind == ImageMetadataKind::Htile && image.HasPendingHtileClear();
}

bool TextureCache::ConsumeHtileClear(ImageId id, const ImageViewInfo& view) {
	Common::ScopedLock lock {m_lock};
	auto&              image = m_slot_images[id];
	auto*              meta  = OwnedHtile(id, image);
	if (meta == nullptr || meta->clear_mask.none() || view.layer_count == 0) {
		return false;
	}
	const uint64_t end = uint64_t {view.base_layer} + view.layer_count;
	if (end <= meta->clear_mask.size()) {
		bool all = true;
		for (auto layer = uint64_t {view.base_layer}; layer < end && all; ++layer) {
			all = meta->clear_mask.test(layer);
		}
		if (all) {
			auto& mask = meta->clear_mask;
			for (auto layer = uint64_t {view.base_layer}; layer < end; ++layer) {
				mask.reset(layer);
			}
			SyncPendingHtileClear(image, *meta);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
	}
	MaterializeHtileClear(id, view.base_layer, view.layer_count);
	return false;
}

void TextureCache::MaterializeHtileClear(ImageId id, uint32_t first_layer, uint32_t count) {
	auto& image = m_slot_images[id];
	auto* meta  = OwnedHtile(id, image);
	if (meta == nullptr || meta->clear_mask.none()) {
		return;
	}
	auto aspects = vk::ImageAspectFlags {vk::ImageAspectFlagBits::eDepth};
	if (image.info.metadata.stencil_compressed && image.info.HasStencil()) {
		aspects |= ImageViewOps::DepthAspectMask(image.backing.format) & vk::ImageAspectFlagBits::eStencil;
	}
	const auto layers = std::min({uint64_t {image.backing.layers}, uint64_t {meta->clear_mask.size()},
	                              uint64_t {first_layer} + count});
	const vk::ClearValue clear {.depthStencil = meta->clear_value};
	bool cleared = false;
	for (uint32_t first = first_layer; first < layers;) {
		if (!meta->clear_mask.test(first)) {
			++first;
			continue;
		}
		uint32_t end = first + 1;
		while (end < layers && meta->clear_mask.test(end)) {
			++end;
		}
		ClearImage(m_scheduler.Current(), id, image.backing.format,
		           {aspects, 0, 1, first, end - first}, clear);
		for (; first < end; ++first) {
			meta->clear_mask.reset(first);
		}
		cleared = true;
	}
	if (cleared) {
		SyncPendingHtileClear(image, *meta);
		m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	}
}

bool TextureCache::CoversMeta(uint64_t address, uint64_t size) {
	Common::ScopedLock lock {m_lock};
	const GuestRange written {address, size};
	const auto slices = FindMetaSlices(written);
	return slices.meta != nullptr &&
	       written.End() <= m_slot_images[slices.meta->owner].info.metadata.range.End();
}

bool TextureCache::OverlapsSurfaceMetaLocked(uint64_t address, uint64_t size) const {
	const uint64_t end   = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	auto           found = m_surface_metas.lower_bound(address);
	if (found != m_surface_metas.end() && found->first < end) {
		return true;
	}
	if (found == m_surface_metas.begin()) {
		return false;
	}
	--found;
	const auto* owner = m_slot_images.try_get(found->second.owner);
	return owner == nullptr || owner->info.metadata.range.address != found->first ||
	       owner->info.metadata.range.End() > address;
}

void TextureCache::NoteMetaFill(uint64_t address, uint64_t size, uint32_t value, bool in_memory) {
	if ((value & 0xfu) != 0 || size == 0 || (!in_memory && !GuestRange {address, size}.Valid())) {
		return;
	}
	uint64_t backing_stamp = 0;
	if (LibKernel::Memory::SoleBackingStamp(address, size, &backing_stamp) != LibKernel::Memory::BackingShare::Sole) {
		DropPendingMetaClears(address, size);
		return;
	}
	Common::ScopedLock lock {m_lock};
	if (!m_surface_metas.contains(address) && OverlapsSurfaceMetaLocked(address, size)) {
		return;
	}
	Common::ScopedLock pending {m_pending_meta_lock};
	DropPendingMetaClearsLocked(address, size);
	m_pending_meta_clears[address] = {size, m_gc_tick, value, in_memory, backing_stamp};
	std::array<uint64_t, 64> granules {};
	AddPendingMetaGranules(granules, address, size);
	for (size_t word = 0; word < granules.size(); ++word) {
		if (granules[word] != 0) {
			m_pending_meta_granules[word].fetch_or(granules[word], std::memory_order_relaxed);
		}
	}
	UpdatePendingMetaBoundsLocked();
	if (!in_memory) {
		HoldPendingMetaPagesLocked(address, size, true);
	}
}

void TextureCache::HoldPendingMetaPagesLocked(uint64_t address, uint64_t size, bool hold) {
	const auto first = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignDown(address + size - 1, TRACKER_PAGE_SIZE);
	const auto watch = [&](uint64_t begin, uint64_t end) {
		if (begin >= end) {
			return;
		}
		if (hold) {
			m_page_manager.UpdatePageWatchers<true>(begin, end - begin);
		} else {
			m_page_manager.UpdatePageWatchers<false>(begin, end - begin);
		}
	};
	const auto edge = [&](uint64_t page) KYTY_REQUIRES(m_pending_meta_lock) {
		if (hold) {
			if (++m_pending_meta_pages[page] == 1) {
				watch(page, page + TRACKER_PAGE_SIZE);
			}
		} else if (const auto found = m_pending_meta_pages.find(page);
		           found != m_pending_meta_pages.end() && --found->second == 0) {
			m_pending_meta_pages.erase(found);
			watch(page, page + TRACKER_PAGE_SIZE);
		}
	};
	edge(first);
	if (last != first) {
		watch(first + TRACKER_PAGE_SIZE, last);
		edge(last);
	}
}

void TextureCache::AddPendingMetaGranules(std::array<uint64_t, 64>& words, uint64_t address, uint64_t size) {
	const auto first = address >> PendingMetaGranuleBits;
	const auto last  = (address + size - 1) >> PendingMetaGranuleBits;
	for (auto granule = first; granule <= last && granule - first < 4096u; ++granule) {
		const auto bit = granule & 4095u;
		words[bit >> 6u] |= uint64_t {1} << (bit & 63u);
	}
}

void TextureCache::UpdatePendingMetaBoundsLocked() {
	if (m_pending_meta_clears.empty()) {
		m_pending_meta_begin.store(UINT64_MAX, std::memory_order_relaxed);
		m_pending_meta_end.store(0, std::memory_order_relaxed);
		for (auto& word: m_pending_meta_granules) {
			word.store(0, std::memory_order_relaxed);
		}
	} else {
		const auto& [last_address, last] = *m_pending_meta_clears.rbegin();
		m_pending_meta_begin.store(m_pending_meta_clears.begin()->first, std::memory_order_relaxed);
		m_pending_meta_end.store(last_address + last.size, std::memory_order_relaxed);
	}
	m_pending_meta_count.store(m_pending_meta_clears.size(), std::memory_order_release);
}

void TextureCache::DropPendingMetaClears(uint64_t address, uint64_t size) {
	if (size == 0 || m_pending_meta_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	const uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	if (end <= m_pending_meta_begin.load(std::memory_order_relaxed) ||
	    address >= m_pending_meta_end.load(std::memory_order_relaxed) || !MaybePendingMeta(address, end)) {
		return;
	}
	Common::ScopedLock lock {m_pending_meta_lock};
	DropPendingMetaClearsLocked(address, size);
}

bool TextureCache::MaybePendingMeta(uint64_t address, uint64_t end) const {
	const auto first = address >> PendingMetaGranuleBits;
	const auto last  = (end - 1) >> PendingMetaGranuleBits;
	if (last - first >= 64u) {
		return true;
	}
	for (auto granule = first; granule <= last; ++granule) {
		const auto bit = granule & 4095u;
		if (((m_pending_meta_granules[bit >> 6u].load(std::memory_order_relaxed) >> (bit & 63u)) & 1u) != 0) {
			return true;
		}
	}
	return false;
}

void TextureCache::DropPendingMetaClearsLocked(uint64_t address, uint64_t size) {
	if (size == 0) {
		return;
	}
	auto first = m_pending_meta_clears.lower_bound(address);
	if (first != m_pending_meta_clears.begin()) {
		const auto previous = std::prev(first);
		if (previous->first + previous->second.size > address) {
			first = previous;
		}
	}
	const auto last =
	    size > UINT64_MAX - address ? m_pending_meta_clears.end() : m_pending_meta_clears.lower_bound(address + size);
	if (first == last) {
		return;
	}
	ErasePendingMetaClearsLocked(first, last);
	UpdatePendingMetaBoundsLocked();
}

void TextureCache::ErasePendingMetaClearsLocked(PendingMetaClears::iterator first, PendingMetaClears::iterator last) {
	for (auto it = first; it != last; ++it) {
		if (!it->second.in_memory) {
			HoldPendingMetaPagesLocked(it->first, it->second.size, false);
		}
	}
	m_pending_meta_clears.erase(first, last);
}

void TextureCache::DropPendingMetaClearsAround(uint64_t address, uint64_t size) {
	if (size == 0 || m_pending_meta_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	const uint64_t end        = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	const uint64_t page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const uint64_t page_end   = end > UINT64_MAX - TRACKER_PAGE_SIZE ? UINT64_MAX : Common::AlignUp(end, TRACKER_PAGE_SIZE);
	if (page_end <= m_pending_meta_begin.load(std::memory_order_relaxed) ||
	    page_begin >= m_pending_meta_end.load(std::memory_order_relaxed) || !MaybePendingMeta(page_begin, page_end)) {
		return;
	}
	Common::ScopedLock pending {m_pending_meta_lock};
	auto               it = m_pending_meta_clears.lower_bound(page_begin);
	if (it != m_pending_meta_clears.begin()) {
		const auto previous = std::prev(it);
		if (previous->first + previous->second.size > page_begin) {
			it = previous;
		}
	}
	bool erased = false;
	while (it != m_pending_meta_clears.end() && it->first < page_end) {
		const auto next = std::next(it);
		if (!it->second.in_memory || (it->first < end && address < it->first + it->second.size)) {
			ErasePendingMetaClearsLocked(it, next);
			erased = true;
		}
		it = next;
	}
	if (erased) {
		UpdatePendingMetaBoundsLocked();
	}
}

static bool HoldsFill(uint64_t address, uint64_t size, uint32_t value) {
	std::array<uint32_t, 256> words {};
	for (uint64_t offset = 0; offset + sizeof(uint32_t) <= size;) {
		const auto count = std::min<uint64_t>(words.size(), (size - offset) / sizeof(uint32_t));
		if (!LibKernel::Memory::TryReadBacking(address + offset, words.data(), count * sizeof(uint32_t)) ||
		    !std::all_of(words.begin(), words.begin() + count, [value](uint32_t word) { return word == value; })) {
			return false;
		}
		offset += count * sizeof(uint32_t);
	}
	return true;
}

void TextureCache::ApplyPendingMetaClears(const ImageInfo& info, MetaDataInfo& meta) {
	if (m_pending_meta_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	const auto     range  = info.metadata.range;
	const uint64_t layers = std::max(info.resources.layers, 1u);
	const uint64_t slice  = range.size / layers;
	Common::ScopedLock lock {m_pending_meta_lock};
	auto first = m_pending_meta_clears.lower_bound(range.address);
	if (first != m_pending_meta_clears.begin()) {
		const auto previous = std::prev(first);
		if (previous->first + previous->second.size > range.address) {
			first = previous;
		}
	}
	const auto last = m_pending_meta_clears.lower_bound(range.End());
	for (auto it = first; slice != 0 && it != last; ++it) {
		const auto [address, pending] = *it;
		if (m_gc_tick - pending.tick > 1 || (info.metadata.stencil_compressed && ((pending.value >> 8u) & 0x3u) != 0)) {
			continue;
		}
		uint64_t backing_stamp = 0;
		if (LibKernel::Memory::SoleBackingStamp(address, pending.size, &backing_stamp) != LibKernel::Memory::BackingShare::Sole ||
		    backing_stamp != pending.backing_stamp) {
			continue;
		}
		for (uint64_t layer = 0; layer < layers && layer < meta.clear_mask.size(); ++layer) {
			const auto begin = range.address + layer * slice;
			if (begin >= address && begin + slice <= address + pending.size &&
			    (!pending.in_memory || HoldsFill(begin, slice, pending.value))) {
				meta.clear_mask.set(layer);
			}
		}
	}
	ErasePendingMetaClearsLocked(first, last);
	UpdatePendingMetaBoundsLocked();
}

bool TextureCache::HasGpuWrittenImages(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid() || !MayHoldRegisteredPages(address, size)) {
		return false;
	}
	Common::ScopedLock lock {m_lock};
	bool             written = false;
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) KYTY_REQUIRES(m_lock) {
		written = image.IsGpuModified() || image.readback_begin != 0 ||
		          m_download_images.contains(id);
		return written;
	});
	return written;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid() || !MayHoldRegisteredPages(address, size)) {
		return false;
	}
	Common::ScopedLock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	Common::ScopedLock lock {m_lock};
	DiscardParkedImages(address, size);
	const auto meta_first = m_surface_metas.lower_bound(address);
	const auto meta_last  = m_surface_metas.lower_bound(address + size);
	for (auto it = meta_first; it != meta_last; ++it) {
		if (auto* owner = m_slot_images.try_get(it->second.owner)) {
			owner->pending_htile_clear.store(false, std::memory_order_release);
		}
	}
	m_surface_metas.erase(meta_first, meta_last);
	DisarmDccMetadataWatch(address, size, true);
	DropPendingMetaClears(address, size);
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		if (owner->Overlaps(address, size) &&
		    (address > owner->info.data.address || address + size < owner->info.data.End()) &&
		    TryInvalidatePartial(*owner, address, size, TRACKER_PAGE_SIZE)) {
			continue;
		}
		FreeImage(id);
	}
}

void TextureCache::MapMemory(uint64_t address, uint64_t size) {
	Common::ScopedLock lock {m_lock};
	Common::SmallVector<ImageId, 8> mapped_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) {
		if (image.partial_candidate && image.Overlaps(address, size)) {
			mapped_images.push_back(id);
		}
	});
	for (const auto id: mapped_images) {
		auto& owner = m_slot_images[id];
		if (TryInvalidatePartial(owner, address, size, TRACKER_PAGE_SIZE)) {
			continue;
		}
		owner.MarkCpuDirty();
		SyncGpuModifiedPages(owner);
		UntrackImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	CollectAt(std::chrono::steady_clock::now());
}

void TextureCache::CollectAt(std::chrono::steady_clock::time_point now) {
	Common::ScopedLock lock {m_lock};
	const uint64_t tick = m_gc_tick++;
	m_gc_history.FinishPass(tick, now);
	m_tiler.TrimScratch();
	{
		Common::ScopedLock pending {m_pending_meta_lock};
		for (auto it = m_pending_meta_clears.begin(); it != m_pending_meta_clears.end();) {
			const auto next = std::next(it);
			if (m_gc_tick - it->second.tick > 1) {
				ErasePendingMetaClearsLocked(it, next);
			}
			it = next;
		}
		std::array<uint64_t, 64> granules {};
		for (const auto& [address, record]: m_pending_meta_clears) {
			AddPendingMetaGranules(granules, address, record.size);
		}
		for (size_t word = 0; word < granules.size(); ++word) {
			m_pending_meta_granules[word].store(granules[word], std::memory_order_relaxed);
		}
		UpdatePendingMetaBoundsLocked();
	}
	DiscardParkedImages(0, 0);
	const auto local = m_graphics.GetLocalMemoryUsage();
	auto used = m_total_used_memory;
	if (local.budget == 0 && m_graphics.CanReportMemoryUsage()) {
		m_collecting = false;
		m_critical_pressure = false;
		m_unread_images.clear();
		return;
	}
	if (local.budget != 0) {
		if (local.target != m_memory_budget) {
			UpdateMemoryThresholds(local.target);
		}
		used = local.usage;
		m_collecting = m_collecting ? used > m_stop_gc_memory : used >= m_pressure_gc_memory;
		constexpr uint64_t PressureHeadroom = 1792ull << 20u;
		const uint64_t     headroom         = local.budget - std::min(local.budget, local.usage);
		const bool         low_headroom     = headroom < PressureHeadroom;
		m_critical_pressure                 = m_critical_pressure ? (used > m_pressure_gc_memory || low_headroom)
		                                                          : (used >= m_critical_gc_memory || low_headroom);
		if (!m_collecting) {
			m_unread_images.clear();
			return;
		}
	} else {
		m_critical_pressure = used >= m_critical_gc_memory;
	}
	EvictUnreadImages(used);
	const auto collect = [&](bool allow_aggressive) KYTY_REQUIRES(m_lock) {
		const bool critical   = used >= m_critical_gc_memory;
		bool       pressured  = used >= m_pressure_gc_memory;
		bool       aggressive = allow_aggressive && critical;
		size_t deletions = aggressive ? 256 : pressured ? 64 : 10;
		const auto cutoff = critical  ? m_gc_history.Cutoff<GcCriticalAge>(tick)
		                  : pressured  ? m_gc_history.Cutoff<GcPressuredAge>(tick)
		                               : m_gc_history.Cutoff<16>(tick);
		if (!cutoff) return;
		std::vector<ImageId> candidates;
		m_lru_cache.ForEachItemBelow(*cutoff, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0 || (local.budget != 0 && used <= m_stop_gc_memory)) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id || !owner->stencil_ids.empty() ||
			    owner->usage.video_out || owner->binding.is_bound || owner->binding.is_target) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u || owner->table_pins != 0) {
				TouchImage(*owner);
				continue;
			}
			if (owner->usage.render_target && owner->info.extent.width <= 1024 &&
			    owner->info.extent.height <= 1024) {
				continue;
			}
			if (owner->IsGpuModified() &&
			    (!owner->SafeToDownload() || (!pressured && !m_gc_history.OldEnough<GcDownloadAge>(tick, owner->lru_tick)) || owner->info.HasStencil() ||
			     !DownloadImageMemory(id))) {
				continue;
			}
			--deletions;
			used -= std::min(used, owner->AccountedSize());
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (used < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (used < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (used >= m_critical_gc_memory) {
		collect(true);
	}
	if (m_collecting || used >= m_pressure_gc_memory) {
		m_graphics.TrimRecycledImages();
	}
}

void TextureCache::EvictUnread(ImageId id, uint64_t serial) {
	Common::ScopedLock lock {m_lock};
	m_unread_images.emplace_back(id, serial);
}

bool TextureCache::CanRetireCleanTexture(const Image& image) {
	return image.registered && !image.depth_id && image.stencil_ids.empty() &&
	       !image.is_depth_copy && !image.is_stencil_copy && !image.usage.video_out &&
	       !IsTargetImage(image) && !image.binding.is_bound && !image.binding.is_target &&
	       !image.binding.shader_write && image.heap_refs.load(std::memory_order_relaxed) == 0u &&
	       image.table_pins == 0 && !image.IsGpuModified() && !image.IsBufferModified();
}

uint64_t TextureCache::RetireColdTexturesUnderPressure() {
	constexpr uint64_t PressureHeadroom = 1792ull << 20u;
	constexpr uint64_t BatchBytes       = 128ull << 20u;
	const auto now = std::chrono::steady_clock::now();
	if (now < m_next_pressure_retirement) return 0;
	m_next_pressure_retirement = now + std::chrono::milliseconds(250);
	const auto local = m_graphics.GetLocalMemoryUsage();
	if (local.budget == 0 || local.budget - std::min(local.budget, local.usage) >= PressureHeadroom) return 0;

	Common::ScopedLock lock {m_lock};
	if (m_gc_tick == 0) return 0;
	const auto cutoff = m_gc_history.Cutoff<GcCriticalAge>(m_gc_tick - 1);
	if (!cutoff) return 0;
	std::array<ImageId, 32> retired {};
	uint64_t bytes = 0;
	size_t count = 0;
	m_lru_cache.ForEachItemBelow(*cutoff, [&](ImageId id) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto* image = m_slot_images.try_get(id);
		if (image == nullptr || !m_graphics.ImageCountsAgainstLocalBudget(image->backing) ||
		    !CanRetireCleanTexture(*image) ||
		    image->readback_begin != 0 || m_download_images.contains(id)) return false;
		const auto size = image->backing.charge.bytes;
		if (size == 0 || size > BatchBytes - bytes) return false;
		retired[count++] = id;
		bytes += size;
		return count == retired.size() || bytes >= BatchBytes;
	});
	for (const auto id: std::span(retired).first(count)) {
		FreeImage(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	return bytes;
}

void TextureCache::EvictUnreadImages(uint64_t& used) {
	for (const auto& [id, serial]: m_unread_images) {
		auto* owner = m_slot_images.try_get(id);
		if (owner == nullptr || owner->serial != serial || !CanRetireCleanTexture(*owner)) {
			continue;
		}
		used -= std::min(used, owner->AccountedSize());
		FreeImage(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	m_unread_images.clear();
}

void TextureCache::ProcessDownloadImages() {
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	Common::ScopedLock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	return downloaded;
}

}
