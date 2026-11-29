#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderRecompiler::IR;

constexpr uint32_t GarbageType = 0x9008a150u;

void Require(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "kyty_shim_shader_store_encode: %s\n", what);
    std::abort();
}

Value Corrupt(uint32_t type) {
    Value value;
    std::memcpy(&value, &type, sizeof(type));
    return value;
}

void Fill(ResourcePlan& plan, Value second) {
    auto& add = plan.value_storage.emplace_back(ValueOpcode::IAdd32);
    add.SetArg(0, Value(1u));
    add.SetArg(1, second);
    auto& multiply = plan.value_storage.emplace_back(ValueOpcode::IMul32);
    multiply.SetArg(0, Value(&add));
    multiply.SetArg(1, Value(7u));
}

void HealthyPlanRoundTrips() {
    ResourcePlan plan;
    Fill(plan, Value(2u));
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(SaveResourcePlan(plan, bytes, failure), "a healthy plan was refused");
    Require(!failure.Failed() && !bytes.empty(), "a healthy plan reported a failure or no bytes");
    ResourcePlan loaded;
    Require(DecodeResourcePlan(bytes, loaded), "a saved plan did not load back");
    Require(loaded.value_storage.size() == 2u, "the loaded plan lost instructions");
    const auto& add = loaded.value_storage.front();
    Require(add.GetOpcode() == ValueOpcode::IAdd32 && add.Arg(0) == Value(1u) && add.Arg(1) == Value(2u),
            "the loaded plan changed an operand");
    const auto& multiply = loaded.value_storage.back();
    Require(multiply.GetOpcode() == ValueOpcode::IMul32 && multiply.Arg(0) == Value(&loaded.value_storage.front()) &&
                multiply.Arg(1) == Value(7u),
            "the loaded plan changed an instruction reference");
    std::vector<uint8_t> roundTrip;
    Require(SaveResourcePlan(loaded, roundTrip, failure) && roundTrip == bytes, "the loaded plan encoded to different bytes");
}

void ImpossibleOperandRefusesThePlan() {
    ResourcePlan plan;
    Fill(plan, Corrupt(GarbageType));
    std::vector<uint8_t> bytes {1, 2, 3};
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan with an impossible operand was saved");
    Require(failure.reason == EncodeFailure::Reason::ValueType && failure.type == GarbageType,
            "the failure does not name the impossible value type");
    Require(failure.in_instruction && failure.opcode == ValueOpcode::IAdd32,
            "the failure does not name the opcode of the instruction holding the value");
    Require(bytes.empty(), "a refused plan left bytes behind");
}

void ImpossibleValueOutsideInstructionsRefusesThePlan() {
    ResourcePlan plan;
    Fill(plan, Value(2u));
    auto& source       = plan.descriptor_sources.emplace_back();
    source.dword_count = 1;
    source.dwords[0]   = Corrupt(GarbageType);
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan with an impossible descriptor value was saved");
    Require(failure.reason == EncodeFailure::Reason::ValueType && failure.type == GarbageType &&
                !failure.in_instruction,
            "the failure does not say the value sits outside the instructions");
}

void InstructionOutsideThePlanRefusesThePlan() {
    Inst         outside(ValueOpcode::IAdd32);
    ResourcePlan plan;
    Fill(plan, Value(&outside));
    std::vector<uint8_t> bytes;
    EncodeFailure        failure;
    Require(!SaveResourcePlan(plan, bytes, failure), "a plan referring to a foreign instruction was saved");
    Require(failure.reason == EncodeFailure::Reason::UnknownInstruction && failure.in_instruction &&
                failure.opcode == ValueOpcode::IAdd32,
            "the failure does not describe the foreign instruction");
}

void RefusedPlanAbandonsTheStoreEntry() {
    const ShaderModule         module;
    const std::vector<uint32_t> state {1, 2, 3};
    const std::vector<uint32_t> spirv {0x07230203u, 0u};
    const std::vector<uint32_t> plain;

    ResourcePlan healthy;
    Fill(healthy, Value(2u));
    std::vector<uint8_t> record;
    Require(EncodeModuleRecord(ShaderType::Compute, 0x1111u, 4u, state, healthy, module, spirv, plain, record),
            "a healthy program was not encoded");
    Require(!record.empty(), "a healthy program produced an empty record");

    ResourcePlan broken;
    Fill(broken, Corrupt(GarbageType));
    std::vector<uint8_t> refused {9};
    Require(!EncodeModuleRecord(ShaderType::Compute, 0x2222u, 4u, state, broken, module, spirv, plain, refused),
            "a program with an impossible value was encoded");
    Require(refused.size() == 1u && refused.front() == 9u, "a refused program touched the record");
    Require(!EncodeModuleRecord(ShaderType::Compute, 0x2222u, 4u, state, broken, module, spirv, plain, refused),
            "a second encode of the same refused program was encoded");
    Require(!EncodeModuleRecord(ShaderType::Pixel, 0x3333u, 4u, state, broken, module, spirv, plain, refused),
            "a refused program of another hash was encoded");

    std::vector<uint8_t> after;
    Require(EncodeModuleRecord(ShaderType::Compute, 0x1111u, 4u, state, healthy, module, spirv, plain, after),
            "a healthy program was not encoded after a refusal");
    Require(after == record, "a refusal changed the encoding of the next program");
}

void GraphicsStageDataRoundTrips() {
    const auto vertex = PushData::GraphicsStageCursor(ShaderType::Vertex);
    const auto pixel = PushData::GraphicsStageCursor(ShaderType::Pixel);
    Require(PushData::GraphicsStageCursor(ShaderType::Mesh) == vertex &&
            PushData::GraphicsStageCursor(ShaderType::Local) == vertex, "pre-raster stage window changed");
    for (uint32_t size = 1; size <= PushData::DwordCount; ++size) {
        const auto v = PushData::StartFor(vertex, size);
        const auto p = PushData::StartFor(pixel, size);
        Require(v == PushData::NoStart || (v >= PushData::MeshDrawDwordCount && v + size <= pixel),
                "vertex data overlaps draw or pixel data");
        Require(p == PushData::NoStart || (p == pixel && p + size <= PushData::DwordCount),
                "pixel data exceeds push constants");
    }
    Bindings layout;
    layout.memory_offset_dword = 2;
    layout.clip_plane_dwords = 12;
    layout.push_data_start_dword = PushData::StartFor(vertex, layout.ShaderDataDwords());
    Require(layout.ClipPlaneDword() == 2 && layout.push_data_start_dword == PushData::NoStart,
            "clip planes did not spill with their stage");
    Writer writer;
    Io(writer, layout);
    Reader reader {.bytes = writer.bytes};
    Bindings restored;
    Io(reader, restored);
    Require(reader.ok && reader.bytes.empty() && restored == layout, "stored clip-plane layout changed");
}

void GenericStageDataRoundTrips() {
    Bindings layout;
    layout.stride_count = 3;
    layout.generic_graphics = true;
    layout.format_count = 2;
    layout.image_bank_count = 7;
    layout.clip_plane_dwords = 4;
    Writer writer;
    IoAll(writer, layout);
    Reader reader{writer.bytes};
    Bindings restored;
    IoAll(reader, restored);
    Require(reader.ok && reader.bytes.empty() && restored.generic_graphics && restored.stride_count == 3 &&
            restored.format_count == 2 && restored.image_bank_count == 7 &&
            restored.ClipPlaneDword() == layout.ClipPlaneDword() &&
            restored.ShaderDataDwords() == layout.ShaderDataDwords(), "generic stage ABI did not round trip");
    ResourcePlan plan;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.srt_user_data = 2;
    const std::array<uint32_t, 2> words{4, 7};
    SrtRuntime runtime{.user_data = words};
    ResourceSnapshot snapshot;
    snapshot.graphics_image_banks.push_back(1);
    snapshot.specialization_reads.emplace_back(0, 4);
    ResourceSpecialization live;
    live.images.emplace_back();
    Require(MaterializeGenericGraphics(plan, runtime, snapshot, live, {}) && live.images.empty() &&
            snapshot.graphics_image_banks.empty() && snapshot.specialization_reads.empty() &&
            std::ranges::equal(snapshot.user_data, words), "register-only stage retained an earlier draw");
    runtime.user_data = {};
    Require(!MaterializeGenericGraphics(plan, runtime, snapshot, live, {}), "missing stage registers were accepted");
}

void GenericSampledImageBanks() {
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.descriptor_sources.emplace_back();
    auto& image = plan.info.images.emplace_back();
    image.source = 0;
    image.resource_class = ImageResourceClass::Sampled;
    image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
    ResourceSpecialization shape;
    Require(GenericGraphicsShape(plan, shape) && shape.images.size() == 3, "missing typed sampled image banks");
    for (size_t bank = 0; bank < shape.images.size(); ++bank) {
        ResourceSpecialization live;
        live.images.push_back(shape.images.front());
        live.images.front().indirect_root = ImageResource::NoIndirectImage;
        live.images.front().numeric_class = shape.images[bank].numeric_class;
        ResourceSnapshot snapshot;
        snapshot.images.resize(1);
        snapshot.images[0].dwords[0] = 9;
        Require(BindGenericGraphics(plan, snapshot, live, shape), "typed view refused");
        Require(snapshot.images.size() == 3 && snapshot.graphics_image_banks.size() == 1 &&
                snapshot.graphics_image_banks[0] == bank, "wrong per-draw bank");
        for (size_t i = 0; i < snapshot.images.size(); ++i)
            Require(snapshot.images[i].dwords[0] == (i == bank ? 9u : 0u), "descriptor bound to the wrong bank");
    }
}

void TableGraphicsModuleRoundTrips() {
    using namespace ShaderStoreFormat;

    const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
    const std::vector<uint32_t> plain {0x07230203u, 0x00010300u, 0u, 2u, 0u};
    const std::vector<uint32_t> no_plain;
    for (const auto stage : {ShaderType::Vertex, ShaderType::Pixel}) {
        const ShaderProgramKey key {stage, 0x112233u, 4, {3, 9, TableShaderKeyMarker}};
        const auto cursor = PushData::GraphicsStageCursor(stage);
        const auto& plain_spirv = stage == ShaderType::Pixel ? plain : no_plain;
        ShaderModule module;
        module.info.stage = stage;
        module.info.shader_hash = key.hash;
        module.info.table_mode = true;
        auto& layout = module.info.bindings;
        layout.table_block_dwords = 2;
        layout.memory_offset_dword = 3;
        layout.push_data_start_dword = PushData::StartFor(cursor, layout.ShaderDataDwords());
        auto& table = module.info.table_plan;
        table.slots.emplace_back().low = {TablePlan::Operand::Kind::UserData, 2};
        table.cpu.push_back(1);
        table.gpu.push_back(1);
        module.specialization.samplers.emplace_back().indirect_root = 2;
        if (stage == ShaderType::Vertex) module.vertex_formats.push_back(vk::Format::eR32G32Sfloat);
        Writer identity;
        IoAll(identity, key.stage, key.hash, key.user_data_count, key.static_state,
              layout.push_data_start_dword, module.specialization);
        module.id = XXH3_64bits(identity.bytes.data(), identity.bytes.size());

        std::vector<uint8_t> bytes;
        Require(EncodeTableModuleRecord(key, cursor, module, spirv, plain_spirv, bytes),
                "could not encode a table graphics module");
        ShaderProgramKey restored_key;
        uint32_t restored_cursor = 0;
        ShaderModule restored;
        std::vector<uint32_t> restored_spirv, restored_plain;
        const auto decode = [&](std::span<const uint8_t> data) {
            Reader reader {.bytes = data};
            Record kind {};
            IoAll(reader, kind);
            return kind == Record::TableModule &&
                   DecodeTableModuleRecord(reader, restored_key, restored_cursor, restored, restored_spirv, restored_plain);
        };
        Require(decode(bytes), "could not decode a table graphics module");
        Require(restored_key == key && restored_cursor == cursor && restored.id == module.id &&
                    restored.specialization == module.specialization,
                "the table module lookup identity changed");
        Require(restored.info.table_mode && restored.info.bindings == layout && restored.info.table_plan == table &&
                    restored.vertex_formats == module.vertex_formats && restored_spirv == spirv && restored_plain == plain_spirv,
                "the table module binding layout or program changed");
        Require(!decode(std::span(bytes).first(bytes.size() - 1)), "accepted a truncated table module");
        bytes.push_back(0x21u);
        Require(!decode(bytes), "accepted trailing bytes in a table module");
        Require(!EncodeTableModuleRecord(key, cursor + 1, module, spirv, plain_spirv, bytes),
                "accepted the wrong requested data cursor");
        module.specialization.samplers.front().indirect_root++;
        Require(!EncodeTableModuleRecord(key, cursor, module, spirv, plain_spirv, bytes),
                "accepted a table module with the wrong specialization for its ID");
    }
}

void NativeGraphicsRequiresExactTableStages() {
    ShaderModule vertex;
    vertex.id = 123u;
    vertex.info.stage = ShaderType::Vertex;
    vertex.info.table_mode = true;
    vertex.info.bindings.push_data_start_dword = PushData::MeshDrawDwordCount;
    ShaderModule pixel = vertex;
    pixel.id = 456u;
    pixel.info.stage = ShaderType::Pixel;
    pixel.info.bindings.push_data_start_dword = PushData::PixelStart;
    ShaderModule plain = pixel;
    plain.id ^= PlainModuleIdXor;
    GraphicsPipelineKey key {.stage_ids = {vertex.id, 0, 0, plain.id}};
    Require(ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &plain}),
            "native pipeline could not find the recorded plain pixel stage");
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &pixel}),
            "native pipeline accepted a different pixel variant");
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, nullptr}),
            "native pipeline accepted a missing pixel stage");
    plain.info.table_mode = false;
    Require(!ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, &plain}),
            "native pipeline accepted a standard graphics layout");
    key.stage_ids[3] = 0;
    Require(ValidNativeGraphicsStages(key, {&vertex, nullptr, nullptr, nullptr}),
            "native pipeline rejected a vertex-only variant");
    key.stage_ids[1] = vertex.id;
    Require(!ValidNativeGraphicsStages(key, {&vertex, &vertex, nullptr, nullptr}),
            "native pipeline accepted an unsupported stage layout");
}

void StoredComputeModuleSelection() {
    using namespace ShaderStoreFormat;

    const auto frame = [](ShaderType stage, uint64_t id, ShaderBvh bvh = ShaderBvh::None, uint32_t mode = 0, uint8_t paths = 0) {
        ShaderStoreFormat::Key key {.stage = stage, .hash = id};
        ShaderModule module;
        module.id = id;
        module.info.stage = stage;
        module.bvh = bvh;
        module.rt_mode = mode;
        module.bvh_paths = paths;
        const std::vector<uint8_t> plan;
        const std::vector<uint32_t> spirv {0x07230203u, 0x00010300u, 0u, 1u, 0u};
        const std::vector<uint32_t> plain;
        Writer record;
        IoAll(record, Record::Module);
        IoStoreModule(record, key, module, plan, spirv, plain);
        std::string compressed(ZSTD_compressBound(record.bytes.size()), '\0');
        const auto size = ZSTD_compress(compressed.data(), compressed.size(), record.bytes.data(), record.bytes.size(), 1);
        Require(!ZSTD_isError(size), "could not encode the synthetic store frame");
        compressed.resize(size);
        const Frame header {static_cast<uint32_t>(size), static_cast<uint32_t>(record.bytes.size()),
                            XXH3_64bits(compressed.data(), size)};
        return std::string(reinterpret_cast<const char*>(&header), sizeof(header)) + compressed;
    };
    const std::array<uint8_t, 3> expected {1, 2, 3};
    const std::string header(reinterpret_cast<const char*>(expected.data()), expected.size());
    const auto compute = frame(ShaderType::Compute, 42);
    const auto pixel = frame(ShaderType::Pixel, 17);
    ShaderModule module;
    std::vector<uint32_t> spirv;
    std::string error;
    const auto load = [&](std::string contents, uint64_t id) {
        std::istringstream stream(std::move(contents));
        return LoadStoredComputeModule(stream, expected, id, module, spirv, error);
    };
    Require(load(header + pixel + compute, 42) && module.id == 42 && module.spirv_words == spirv.size() &&
                spirv.size() == 5 && spirv.front() == 0x07230203u,
            "replay did not select the requested compute record");
    Require(!load(header + compute, 43) && error.find("not found") != std::string::npos,
            "replay accepted a missing ID");
    Require(!load(header + pixel, 17) && error.find("not a compute") != std::string::npos,
            "replay accepted a graphics module");
    Require(!load(header + compute + compute, 42) && error.find("duplicate") != std::string::npos,
            "replay accepted duplicate IDs");
    const auto paths = static_cast<uint8_t>(BvhPath::Recorded) | static_cast<uint8_t>(BvhPath::Native) | static_cast<uint8_t>(BvhPath::Empty);
    Require(load(header + frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 2, paths), 42) && module.bvh_paths == paths,
            "stored compute module lost mixed BVH paths");
    const auto native = frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 2);
    const auto guest = frame(ShaderType::Compute, 42, ShaderBvh::Bvh4, 0);
    Require(load(header + native + guest, 42) && module.bvh == ShaderBvh::Bvh4 && module.rt_mode == 2 && module.bvh_paths == 0,
            "replay lost a shader shared by two traversal modes");
    Require(!load(header + native + guest + guest, 42) && error.find("duplicate") != std::string::npos,
            "replay accepted the same traversal mode twice");
    Require(!load("bad" + compute, 42) && error.find("incompatible") != std::string::npos,
            "replay accepted an incompatible header");
    Require(!load(header + compute + pixel.substr(0, pixel.size() - 1), 42),
            "replay accepted a truncated frame after the selected module");
}

void GenericShapeRefusalsNameTheirReason() {
    const auto refusal = [](const ResourcePlan& plan) -> std::string {
        ResourceSpecialization shape;
        const char* reason = nullptr;
        if (GenericGraphicsShape(plan, shape, &reason)) return "accepted";
        return reason == nullptr ? "unnamed" : reason;
    };
    const auto graphics = [] {
        ResourcePlan plan;
        plan.stage = ShaderType::Vertex;
        plan.resource_tracking_complete = true;
        plan.srt_plan_complete = true;
        return plan;
    };
    const auto table = [](bool array) {
        DescriptorSource source;
        source.dword_count = 8;
        source.indirect_descriptor.emplace();
        source.indirect_descriptor->table_array = array;
        return source;
    };

    auto loose = graphics();
    loose.descriptor_sources.push_back(table(false));
    Require(refusal(loose) == "indirect_descriptor_not_table_array", "a non-array indirect descriptor was not named");

    auto two = graphics();
    two.descriptor_sources.push_back(table(true));
    two.descriptor_sources.push_back(table(true));
    Require(refusal(two) == "several_indirect_tables", "two indirect tables were not named");

    auto written = graphics();
    written.stage = ShaderType::Pixel;
    auto& buffer = written.info.buffers.emplace_back();
    buffer.formatted = true;
    buffer.written = true;
    Require(refusal(written) == "formatted_buffer_written", "a written formatted buffer was not named");

    auto compute = graphics();
    compute.stage = ShaderType::Compute;
    Require(refusal(compute) == "stage", "a compute stage was not named");

    auto single = graphics();
    single.descriptor_sources.push_back(table(true));
    Require(refusal(single) == "accepted", "a single table array was refused");

    const auto table_image = [&](bool compare, bool written) {
        auto plan = graphics();
        plan.stage = ShaderType::Pixel;
        plan.descriptor_sources.push_back(table(true));
        auto& image = plan.info.images.emplace_back();
        image.source = 0;
        image.resource_class = ImageResourceClass::Sampled;
        image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
        image.depth_compare = compare;
        image.written = written;
        return plan;
    };
    Require(refusal(table_image(true, false)) == "accepted", "a compared table image was refused");
    Require(refusal(table_image(false, true)) == "table_image_not_plain_sampled",
            "a written table image was not named");

    const auto selected = [&] {
        auto source = table(false);
        source.indirect_descriptor->selector.emplace();
        source.indirect_descriptor->selector->source = 1;
        return source;
    };
    auto chosen = table_image(false, false);
    chosen.descriptor_sources.push_back(selected());
    auto& chosen_image = chosen.info.images.emplace_back(chosen.info.images.front());
    chosen_image.source = 1;
    Require(refusal(chosen) == "accepted", "a table with an image chosen by a selector was refused");

    auto chosen_buffer = graphics();
    chosen_buffer.descriptor_sources.push_back(selected());
    chosen_buffer.info.buffers.emplace_back().source = 0;
    Require(refusal(chosen_buffer) == "indirect_descriptor_not_table_array",
            "a buffer chosen by a selector was not named");
}

void GenericSelectedCandidates() {
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.srt_reads.resize(5);
    plan.descriptor_sources.resize(3);
    for (const uint32_t chosen: {1u, 2u}) {
        plan.descriptor_sources[chosen].dword_count = chosen == 1u ? 8u : 4u;
        auto& indirect = plan.descriptor_sources[chosen].indirect_descriptor.emplace();
        indirect.selector.emplace();
        indirect.selector->source = 0;
    }
    for (const uint32_t source: {0u, 1u}) {
        auto& image = plan.info.images.emplace_back();
        image.source = source;
        image.resource_class = ImageResourceClass::Sampled;
        image.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
    }
    plan.info.samplers.emplace_back().source = 2;
    ResourceSpecialization shape;
    Require(GenericGraphicsShape(plan, shape), "images and samplers chosen by a selector were refused");
    Require(shape.images.size() == 7 && shape.samplers.size() == 16, "wrong count of selected candidates");
    Require(shape.images[1].indirect_root == 1 && shape.images[1].indirect_mapping_offset == 5 &&
                shape.images[1].indirect_search_iterations == 4,
            "the selected image does not search a mapping placed after the walked table");
    for (uint32_t child = 2; child < 5; ++child) {
        Require(shape.images[child].indirect_root == 1 && shape.images[child].indirect_search_iterations == 0 &&
                    shape.images[child].numeric_class == Prospero::TextureNumericClass::Float,
                "a selected image candidate has the wrong shape");
    }
    Require(shape.images[0].indirect_root == 0 && shape.images[5].indirect_root == 0 &&
                shape.images[6].indirect_root == 0,
            "the direct image lost its typed banks after the selected candidates");
    Require(shape.samplers[0].indirect_root == 0 && shape.samplers[0].indirect_mapping_offset == 5 + 17 &&
                shape.samplers[0].indirect_search_iterations == 9,
            "the selected sampler does not search the mapping after the image mapping");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images.assign(shape.images.begin(), shape.images.begin() + 5);
        live.images[0].indirect_root = ImageResource::NoIndirectImage;
        live.samplers = shape.samplers;
        return live;
    };
    const auto snapshot_of = [](size_t images, size_t samplers) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        for (size_t i = 0; i < images; ++i) snapshot.images[i].dwords[0] = static_cast<uint32_t>(i + 1u);
        snapshot.samplers.resize(samplers, {.dword_count = 4});
        return snapshot;
    };
    auto snapshot = snapshot_of(5, 16);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "fixed selected candidates were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[1].dwords[0] == 2 &&
                snapshot.images[4].dwords[0] == 5 && snapshot.images[0].dwords[0] == 1,
            "selected candidates moved during the generic binding");

    auto moved = live_of();
    moved.images[1].indirect_mapping_offset = 6;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "a mapping at another offset was bound");

    auto fewer = live_of();
    fewer.images.pop_back();
    snapshot = snapshot_of(4, 16);
    Require(!BindGenericGraphics(plan, snapshot, fewer, shape), "a missing candidate was bound");

    auto typed = live_of();
    typed.images[3].numeric_class = Prospero::TextureNumericClass::Uint;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, typed, shape), "an integer candidate was bound as float");

    auto sampler_moved = live_of();
    sampler_moved.samplers[0].indirect_mapping_offset = 5;
    snapshot = snapshot_of(5, 16);
    Require(!BindGenericGraphics(plan, snapshot, sampler_moved, shape), "a sampler mapping at another offset was bound");
}

void GenericScalarTableHeap() {
    using ShaderRecompiler::Decoder::ImageDimension;
    const auto plan_of = [](ImageDimension dimension) {
        ResourcePlan plan;
        plan.stage = ShaderType::Pixel;
        plan.resource_tracking_complete = true;
        plan.srt_plan_complete = true;
        plan.srt_reads.resize(4);
        plan.descriptor_sources.resize(3);
        plan.descriptor_sources[0].dword_count = 4;
        plan.descriptor_sources[1].dword_count = 8;
        auto& indirect = plan.descriptor_sources[1].indirect_descriptor.emplace();
        indirect.table_scalar = true;
        indirect.table_source = 0;
        plan.descriptor_sources[2].dword_count = 8;
        for (const uint32_t source: {1u, 2u}) {
            auto& image = plan.info.images.emplace_back();
            image.source = source;
            image.resource_class = ImageResourceClass::Sampled;
            image.dimension = source == 1u ? dimension : ImageDimension::Dim2D;
        }
        return plan;
    };
    auto plan = plan_of(ImageDimension::Dim2DArray);
    ResourceSpecialization shape;
    const char* reason = nullptr;
    Require(GenericGraphicsShape(plan, shape, &reason), "an image of a bounded scalar table was refused");
    Require(shape.images.size() == 10, "a scalar table image does not get one heap view per fixed kind");
    Require(shape.images[0].heap && shape.images[0].indirect_root == 0 && shape.images[0].indirect_mapping_offset == 4 &&
                shape.images[0].indirect_search_iterations == 0 && !shape.images[0].cube &&
                shape.images[0].numeric_class == Prospero::TextureNumericClass::Float,
            "the heap root does not read its slots right after the walked table");
    const std::array<std::pair<Prospero::TextureNumericClass, bool>, 6> kinds {{
        {Prospero::TextureNumericClass::Float, false}, {Prospero::TextureNumericClass::Float, true},
        {Prospero::TextureNumericClass::Uint, false},  {Prospero::TextureNumericClass::Uint, true},
        {Prospero::TextureNumericClass::Sint, false},  {Prospero::TextureNumericClass::Sint, true}}};
    for (uint32_t kind = 0; kind < kinds.size(); ++kind) {
        const auto& child = shape.images[2 + kind];
        Require(child.heap && child.indirect_root == 0 && child.indirect_mapping_offset == 4 &&
                    child.numeric_class == kinds[kind].first && child.cube == kinds[kind].second,
                "a heap view is not the fixed kind of its arm");
    }
    Require(shape.images[1].indirect_root == 1 && shape.images[8].indirect_root == 1 && shape.images[9].indirect_root == 1,
            "the direct image lost its typed banks after the heap views");

    ResourceSpecialization flat;
    Require(GenericGraphicsShape(plan_of(ImageDimension::Dim2D), flat) && flat.images.size() == 7,
            "a 2D scalar table image does not get three heap views");
    auto compared = plan_of(ImageDimension::Dim2DArray);
    compared.info.images[0].depth_compare = true;
    ResourceSpecialization depth;
    Require(GenericGraphicsShape(compared, depth) && depth.images.size() == 6 &&
                depth.images[2].numeric_class == Prospero::TextureNumericClass::Float &&
                depth.images[3].numeric_class == Prospero::TextureNumericClass::Float,
            "a compared scalar table image is not limited to float views");

    const auto refused = [](const ResourcePlan& candidate) {
        ResourceSpecialization ignored;
        const char* why = nullptr;
        return !GenericGraphicsShape(candidate, ignored, &why) && std::string(why) == "indirect_descriptor_not_table_array";
    };
    auto written = plan_of(ImageDimension::Dim2DArray);
    written.info.images[0].written = true;
    Require(refused(written), "a written scalar table image was accepted");
    auto sampled = plan_of(ImageDimension::Dim2DArray);
    sampled.info.samplers.emplace_back().source = 1;
    Require(refused(sampled), "a sampler from a scalar table was accepted");
    auto wide = plan_of(ImageDimension::Dim2DArray);
    wide.info.images[0].r128 = true;
    Require(refused(wide), "a 128-bit scalar table image was accepted");
    auto pointers = plan_of(ImageDimension::Dim2DArray);
    pointers.descriptor_sources[1].indirect_descriptor->pointer_table.emplace();
    Require(refused(pointers), "a scalar table of pointers was accepted");
    auto unbounded = plan_of(ImageDimension::Dim2DArray);
    unbounded.descriptor_sources[1].indirect_descriptor->table_source = 7;
    Require(refused(unbounded), "an unbounded scalar table was accepted");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images.assign(shape.images.begin(), shape.images.begin() + 8);
        live.images[1].indirect_root = ImageResource::NoIndirectImage;
        return live;
    };
    const auto snapshot_of = [](size_t images) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        snapshot.images[1].dwords[0] = 7;
        return snapshot;
    };
    auto snapshot = snapshot_of(8);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "fixed heap views were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[1].dwords[0] == 7,
            "the direct image moved during the generic binding of heap views");

    auto moved = live_of();
    for (uint32_t i: {0u, 2u, 3u, 4u, 5u, 6u, 7u}) moved.images[i].indirect_mapping_offset = 5;
    snapshot = snapshot_of(8);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "heap slots at another offset were bound");

    auto swapped = live_of();
    std::swap(swapped.images[2], swapped.images[4]);
    snapshot = snapshot_of(8);
    Require(!BindGenericGraphics(plan, snapshot, swapped, shape), "heap views in another kind order were bound");

    auto fewer = live_of();
    fewer.images.pop_back();
    snapshot = snapshot_of(7);
    Require(!BindGenericGraphics(plan, snapshot, fewer, shape), "a missing heap view was bound");
}

void GenericTableArrayHeap() {
    using ShaderRecompiler::Decoder::ImageDimension;
    ResourcePlan plan;
    plan.stage = ShaderType::Pixel;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete = true;
    plan.srt_reads.resize(4);
    plan.descriptor_sources.resize(4);
    plan.descriptor_sources[0].dword_count = 8;
    auto& table_indirect = plan.descriptor_sources[0].indirect_descriptor.emplace();
    table_indirect.table_array = true;
    table_indirect.table_mask = 0x1fffe0u;
    plan.descriptor_sources[1].dword_count = 8;
    plan.descriptor_sources[2].dword_count = 4;
    plan.descriptor_sources[3].dword_count = 4;
    auto& sampler_indirect = plan.descriptor_sources[3].indirect_descriptor.emplace();
    sampler_indirect.selector.emplace();
    sampler_indirect.selector->source = 2;

    auto& table_image = plan.info.images.emplace_back();
    table_image.source = 0;
    table_image.resource_class = ImageResourceClass::Sampled;
    table_image.dimension = ImageDimension::Dim2D;
    auto& direct_image = plan.info.images.emplace_back();
    direct_image.source = 1;
    direct_image.resource_class = ImageResourceClass::Sampled;
    direct_image.dimension = ImageDimension::Dim2D;
    plan.info.samplers.emplace_back().source = 3;

    ResourceSpecialization shape;
    const char* reason = nullptr;
    Require(GenericGraphicsShape(plan, shape, &reason), "a table array image was refused");
    Require(shape.images.size() == 5, "table array heap shape did not place child before direct banks");
    const uint32_t expected_table_offset = 4u + 1u + 256u * 2u;
    Require(shape.samplers[0].indirect_mapping_offset == 4u, "selected sampler offset shifted");
    Require(shape.images[0].heap && shape.images[0].table_capacity == 0u && shape.images[0].indirect_root == 0u &&
                shape.images[0].indirect_mapping_offset == expected_table_offset,
            "table array root did not use heap after samplers");
    Require(shape.images[2].heap && shape.images[2].indirect_root == 0u &&
                shape.images[2].indirect_mapping_offset == expected_table_offset,
            "table array heap child did not match root");
    Require(shape.images[1].indirect_root == 1u &&
                shape.images[3].numeric_class == Prospero::TextureNumericClass::Uint &&
                shape.images[4].numeric_class == Prospero::TextureNumericClass::Sint,
            "direct image banks did not follow table array heap child");

    const auto live_of = [&] {
        ResourceSpecialization live;
        live.images.assign(shape.images.begin(), shape.images.begin() + 3);
        live.images[1].indirect_root = ImageResource::NoIndirectImage;
        live.samplers = shape.samplers;
        return live;
    };
    const auto snapshot_of = [&](size_t images) {
        ResourceSnapshot snapshot;
        snapshot.images.resize(images, {.dword_count = 8});
        snapshot.images[1].dwords[0] = 9;
        snapshot.samplers.resize(shape.samplers.size(), {.dword_count = 4});
        return snapshot;
    };
    auto snapshot = snapshot_of(3);
    Require(BindGenericGraphics(plan, snapshot, live_of(), shape), "table array heap views were refused");
    Require(snapshot.images.size() == shape.images.size() && snapshot.images[1].dwords[0] == 9,
            "direct image moved during table array heap binding");

    auto moved = live_of();
    moved.images[0].indirect_mapping_offset = expected_table_offset + 3u;
    moved.images[2].indirect_mapping_offset = expected_table_offset + 3u;
    snapshot = snapshot_of(3);
    Require(!BindGenericGraphics(plan, snapshot, moved, shape), "moved table array heap offset was bound");

    auto fallback_table = live_of();
    fallback_table.images.pop_back();
    fallback_table.images[0].heap = false;
    fallback_table.images[0].indirect_root = ImageResource::NoIndirectImage;
    fallback_table.images[0].indirect_mapping_offset = 0;
    fallback_table.images[0].table_capacity = 32768u;
    snapshot = snapshot_of(2);
    Require(!BindGenericGraphics(plan, snapshot, fallback_table, shape), "non-heap table fallback was bound");

    struct EmptyTableHeap final: ImageHeapSource {
        bool Acquire(const ImageHeapRequest& request, ImageHeapView& result) override {
            if (!request.table) return false;
            result = {.slots = 0x12340000ull, .slot_count = 64u, .kinds = {}};
            return true;
        }
        bool AcquireList(const ImageHeapList&, ImageHeapView&) override { return false; }
        bool NullSlots(ImageHeapView& result) override {
            result = {.slots = 0x56780000ull, .slot_count = 4u, .kinds = {}};
            return true;
        }
    };
    const std::array<uint32_t, 4> table_desc {0x10000000u, 0x00000000u, 1024u, 0u};
    ResourcePlan empty_plan;
    empty_plan.stage = ShaderType::Pixel;
    empty_plan.resource_tracking_complete = true;
    empty_plan.srt_plan_complete = true;
    empty_plan.srt_user_data = 4;
    empty_plan.srt_reads.resize(4);
    empty_plan.descriptor_sources.resize(2);
    empty_plan.descriptor_sources[0].dword_count = 4;
    for (size_t idx = 0; idx < 4; ++idx) empty_plan.descriptor_sources[0].dwords[idx] = Value(table_desc[idx]);
    empty_plan.descriptor_sources[1].dword_count = 8;
    auto& empty_indirect = empty_plan.descriptor_sources[1].indirect_descriptor.emplace();
    empty_indirect.table_array = true;
    empty_indirect.table_source = 0;
    empty_indirect.table_mask = 0x1fffe0u;
    auto& empty_img = empty_plan.info.images.emplace_back();
    empty_img.source = 1;
    empty_img.resource_class = ImageResourceClass::Sampled;
    empty_img.dimension = ImageDimension::Dim2D;
    ResourceSpecialization empty_shape;
    Require(GenericGraphicsShape(empty_plan, empty_shape, &reason), "empty-kinds table array shape refused");
    EmptyTableHeap empty_heap;
    const SrtRuntime empty_runtime {
        .user_data = table_desc,
        .read_specialization_memory = [](void*, uint64_t, std::span<uint32_t>) { return true; },
        .image_heap = &empty_heap,
    };
    ResourceSnapshot empty_snap;
    ResourceSpecialization empty_live;
    Require(MaterializeGenericGraphics(empty_plan, empty_runtime, empty_snap, empty_live, empty_shape),
            "empty-kinds table array heap failed to materialize");
}

void SpeculationCoveredByRequestedLibraries() {
    ShaderModule vertex;
    ShaderModule pixel;
    vertex.id = 1;
    pixel.id = 2;
    vertex.info.stage = ShaderType::Vertex;
    pixel.info.stage = ShaderType::Pixel;
    const std::array<const ShaderModule*, 4> stages {&vertex, nullptr, nullptr, &pixel};
    HW::Context context;
    const HW::UserConfig user_config;
    GraphicsPipelineKey speculative {};
    speculative.stage_ids = {1, 0, 0, 2};
    speculative.static_params = LibraryStaticParameters(context, user_config, false, {}, true, false);

    auto drawn = speculative;
    drawn.rendering.color_count = 1;
    drawn.rendering.color_formats[0] = vk::Format::eR8G8B8A8Unorm;
    drawn.vertex_input.binding_count = 1;
    drawn.static_params.topology = vk::PrimitiveTopology::eTriangleList;
    drawn.static_params.color_mask[0] = 0xf;
    drawn.static_params.blend_enable[0] = true;
    auto other_targets = drawn;
    other_targets.rendering.color_formats[0] = vk::Format::eR16G16B16A16Sfloat;
    other_targets.static_params.blend_enable[0] = false;

    std::unordered_map<std::string, int> pre_rasterization;
    std::unordered_map<std::string, int> fragment_shader;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "a speculation was covered although no library of its state was requested");
    pre_rasterization.emplace(LibraryPartKey(PipelineLibraryPart::PreRasterization, drawn, stages, nullptr), 0);
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "a speculation was covered by its pre-raster library alone");
    fragment_shader.emplace(LibraryPartKey(PipelineLibraryPart::FragmentShader, drawn, stages, nullptr), 0);
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, speculative, stages, nullptr),
            "the libraries a draw requested do not cover the speculation of its shaders");
    Require(LibraryStateRequested(pre_rasterization, fragment_shader, other_targets, stages, nullptr),
            "the libraries of a draw do not serve a draw of the same shaders to other targets");
    auto culled = speculative;
    culled.static_params.polygon_mode = vk::PolygonMode::eLine;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, culled, stages, nullptr),
            "libraries of another rasterization covered a speculation");
    auto sampled = speculative;
    sampled.static_params.samples = 4;
    Require(!LibraryStateRequested(pre_rasterization, fragment_shader, sampled, stages, nullptr),
            "libraries of another sample count covered a speculation");
}

}

int main() {
    HealthyPlanRoundTrips();
    ImpossibleOperandRefusesThePlan();
    ImpossibleValueOutsideInstructionsRefusesThePlan();
    InstructionOutsideThePlanRefusesThePlan();
    RefusedPlanAbandonsTheStoreEntry();
    GraphicsStageDataRoundTrips();
    GenericStageDataRoundTrips();
    GenericSampledImageBanks();
    GenericShapeRefusalsNameTheirReason();
    GenericSelectedCandidates();
    GenericScalarTableHeap();
    GenericTableArrayHeap();
    SpeculationCoveredByRequestedLibraries();
    TableGraphicsModuleRoundTrips();
    NativeGraphicsRequiresExactTableStages();
    StoredComputeModuleSelection();
    std::puts("kyty_shim_shader_store_encode: ok");
    return 0;
}
