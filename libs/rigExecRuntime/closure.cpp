// Runtime adapter for the shared readiness and value propagation loop.
#include "rigExecEvalCore/closure.h"
#include "rigExecMath/realMath.h"
#include "rigExecSchema/schemaNames.h"
#include "rigExecRuntime/labels.h"
#include "rigExecRuntime/store.h"
#include "opGraph.h"
#include "opNodes.h"
#include "poseInternal.h"
#include "spaces.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>

namespace rigExec {

namespace {

// Host registration is a runtime input, absent from the serialized domains.

// A point chain's step outside its op chains: its tail.
bool
_RrIsChainStep(RigExecWireStepKind kind)
{
    return kind == RigExecWireStepKind::OpChainTail;
}

// A boolean environment knob as Open reads its others (RrGeoGetenvBool):
// unset, empty or unrecognised text is \p fallback.
bool
_RrGetenvBool(const char *name, bool fallback)
{
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char *value = std::getenv(name);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (!value || !*value)
        return fallback;
    std::string lower(value);
    for (char &c : lower)
        if (c >= 'A' && c <= 'Z')
            c = char(c - 'A' + 'a');
    if (lower == "0" || lower == "false" || lower == "no" || lower == "off")
        return false;
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "on")
        return true;
    return fallback;
}

// The skip callback changes state only through MarkSkipped, whose counters
// only chain steps and op chain prologues set, RrSkipChainStep and the
// prologue's skip; other skips are no-ops.
void
_RrIndexSkipEffects(RrProgram *p)
{
    auto &skipEffects = p->store.opAdapter.skipEffects;
    skipEffects.clear();
    for (uint32_t c = 0; c < p->opGraph.ops.size(); ++c) {
        const auto &step = (*p->steps)[p->opGraph.ops[c].originalIndex];
        const bool prologue =
            (step.kind == RigExecWireStepKind::OpChainHead ||
             step.kind == RigExecWireStepKind::OpNode ||
             step.kind == RigExecWireStepKind::OpChainTail) &&
            std::any_of(
                step.writes.begin(), step.writes.end(), [](const auto &write) {
                    return write.domain() == RigExecWireSlotDomain::ChainBase;
                });
        if (_RrIsChainStep(step.kind) || prologue || RrDerivedOf(p, step) >= 0)
            skipEffects.push_back(c);
    }
}

// The leaves RrOpValue keys from input slots alone, by the slots it reads
// for them: a provider leaf its input slot, a constraint's arrays their raw
// slots. A slot past the inputs keys as undeclared, a constant.
void
_RrIndexSlotLeaves(RrProgram *p)
{
    p->slotLeafBegin.clear();
    p->slotLeaves.clear();
    p->slotKeyedLeaves.clear();
    p->otherLeaves.clear();
    const auto &state = p->store.opAdapter;
    if (!p->file || !p->file->providerProgram || !p->file->pose)
        return;
    const auto &sampled = p->file->providerProgram->sampled;
    const auto &arrays = p->file->pose->constraintArrays;
    const size_t slots = p->inputState.slotHasValue.size();
    std::vector<std::pair<uint32_t, RigExecValueId>> reads;
    const auto read = [&](int slot, RigExecValueId id) {
        if (slot >= 0 && size_t(slot) < slots)
            reads.emplace_back(uint32_t(slot), id);
    };
    using D = RigExecWireSlotDomain;
    for (const RigExecValueId id : state.leaves) {
        const auto &value = state.values[size_t(id)];
        if (value.domain == uint32_t(D::SpaceLeaf) &&
            value.slot < sampled.size()) {
            read(sampled[value.slot].inputSlot, id);
        } else if (value.domain == uint32_t(D::ConstraintInputs) &&
                   value.slot < arrays.size()) {
            for (const int slot : arrays[value.slot].rawSlots)
                read(slot, id);
        } else {
            p->otherLeaves.push_back(id);
            continue;
        }
        p->slotKeyedLeaves.push_back(id);
    }
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    p->slotLeafBegin.assign(slots + 1, 0);
    for (const auto &entry : reads)
        ++p->slotLeafBegin[entry.first + 1];
    for (size_t s = 0; s < slots; ++s)
        p->slotLeafBegin[s + 1] += p->slotLeafBegin[s];
    p->slotLeaves.reserve(reads.size());
    for (const auto &entry : reads)
        p->slotLeaves.push_back(entry.second);
}

} // namespace

namespace {
template <class T>
void
_RrAppend(std::string *key, const T &value)
{
    key->append(reinterpret_cast<const char *>(&value), sizeof(value));
}
void
_RrMemoValue(std::string *key, const RrWireValue &value)
{
    _RrAppend(key, value.tag);
    _RrAppend(key, value.bits);
    _RrAppend(key, value.matrix);
    _RrAppend(key, value.vec3d);
    _RrAppend(key, value.vec3f);
    _RrAppend(key, value.vec3i);
}
template <class T>
void
_RrMemoArray(const RrProgram *program, uint32_t slot, std::string *key)
{
    const auto *values = RrInputArray<T>(program, slot);
    const size_t count = values ? values->size() : 0;
    _RrAppend(key, count);
    if (count)
        key->append(reinterpret_cast<const char *>(values->data()),
                    sizeof(T) * count);
}
// \p versioned keys an array's elements by their content version, for a
// memo every run rebuilds and compares with the previous run's only.
void
_RrRawSlotMemo(const RrProgram *program, int slot, std::string *key,
               bool versioned = false)
{
    const auto &state = program->inputState;
    const bool declared = slot >= 0 && size_t(slot) < state.slotHasValue.size();
    _RrAppend(key, declared);
    if (!declared)
        return;
    _RrAppend(key, state.slotHasValue[size_t(slot)]);
    const auto tag = state.file->inputs[size_t(slot)].type();
    const bool array = RrInputTagIsArray(RrInputTag(uint8_t(tag)));
    // Arrays carry authorship beside their retained payload. An authored
    // set of the same bytes changes a Default read after a sampled set.
    _RrAppend(key, array ? RrInputArrayAuthored(program, uint32_t(slot))
                         : state.slotAuthored[size_t(slot)] != 0);
    _RrAppend(key, state.slotBlocked[size_t(slot)]);
    _RrAppend(key, tag);
    if (array && versioned) {
        // The elements are read only while the slot holds a value.
        if (state.slotHasValue[size_t(slot)])
            _RrAppend(key, RrInputArrayVersion(program, uint32_t(slot)));
    } else if (array) {
        switch (tag) {
        case RigExecWireInputTag::IntArray:
            _RrMemoArray<int32_t>(program, slot, key);
            break;
        case RigExecWireInputTag::FloatArray:
            _RrMemoArray<float>(program, slot, key);
            break;
        case RigExecWireInputTag::DoubleArray:
            _RrMemoArray<RigExecReal>(program, slot, key);
            break;
        case RigExecWireInputTag::Vec2fArray:
            _RrMemoArray<RrVec2f>(program, slot, key);
            break;
        case RigExecWireInputTag::Vec3fArray:
            _RrMemoArray<RrVec3f>(program, slot, key);
            break;
        case RigExecWireInputTag::Vec3dArray:
            _RrMemoArray<RigExecWireVec3d>(program, slot, key);
            break;
        case RigExecWireInputTag::Matrix4dArray:
            _RrMemoArray<RigExecWireMatrix4d>(program, slot, key);
            break;
        case RigExecWireInputTag::TokenArray:
            _RrMemoArray<uint32_t>(program, slot, key);
            break;
        case RigExecWireInputTag::BoolArray:
            _RrMemoArray<uint8_t>(program, slot, key);
            break;
        default:
            break;
        }
    } else {
        _RrMemoValue(key, state.slotCurrent[size_t(slot)]);
        if (tag == RigExecWireInputTag::Token)
            RigExecOpKeyAppend(key, program->TextOrEmpty(uint32_t(
                                        state.slotCurrent[size_t(slot)].bits)));
    }
}
// \p contentArrays keys every array by its elements, as the
// verifyLeafVersions cross-check does.
void
_RrInputMemo(const RrProgram *program, const RigExecWireStep &step,
             std::string *key, bool contentArrays = false)
{
    const auto &state = program->inputState;
    // Geometry and weight inputs key array elements by content version.
    const bool versioned = !contentArrays && _RrIsChainStep(step.kind);
    const auto appendSlot = [&](uint32_t slot) {
        _RrRawSlotMemo(program, int(slot), key, versioned);
    };
    for (uint32_t slot : step.headInputSlots)
        appendSlot(slot);
    for (const auto &read : step.headInputReads)
        RrSourceReadMemo(program, read, key, versioned);
    if (const int64_t avar = RrAvarSlotOf(state, step); avar >= 0) {
        const auto range = RrAvarReadRange(state, avar);
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto &binding = program->registeredReads[state.avarReads[i]];
            const auto &read = *binding.read;
            _RrAppend(key, binding.avar);
            _RrMemoValue(key, state.values[read.constant]);
            for (uint32_t slot : read.walk)
                appendSlot(slot);
            for (const auto &candidate : read.propertyCandidates)
                if (candidate.raw)
                    appendSlot(candidate.slot);
            for (const auto &candidate : read.doubleCandidates)
                if (candidate.raw)
                    appendSlot(candidate.slot);
            if (read.rawFallbackSlot >= 0)
                appendSlot(uint32_t(read.rawFallbackSlot));
        }
    }
    for (int number : step.overrideInputs) {
        if (number < 0 || size_t(number) + 1 >= state.overrideSlotBegin.size())
            continue;
        for (uint32_t i = state.overrideSlotBegin[size_t(number)];
             i < state.overrideSlotBegin[size_t(number) + 1]; ++i)
            appendSlot(state.overrideSlotList[i]);
    }
}
// The gates of every input read in _RrInputMemo; a step with none memoizes
// the empty key. Mirrors RigExecBakedOpInputKeyIsConstant.
bool
_RrInputMemoIsConstant(const RrInputState &state, const RigExecWireStep &step)
{
    return RrAvarSlotOf(state, step) < 0 && step.headInputSlots.empty() &&
           step.headInputReads.empty() && step.overrideInputs.empty();
}
// Indexes the input slots each keyed step's source memo (_RrInputMemo,
// RrSourceReadMemo) reads. Everything else a memo reads (file values, the
// step's read lists, the avar and override tables) is fixed at Open, so a
// memo keeps its bytes until a slot listed here is written
// (RrInputsMarkWritten).
void
_RrIndexSourceSlots(RrProgram *p)
{
    p->slotSourceBegin.clear();
    p->slotSourceOps.clear();
    const auto &state = p->store.opAdapter;
    const auto &inputs = p->inputState;
    const size_t slots = inputs.slotHasValue.size();
    std::vector<std::pair<uint32_t, uint32_t>> reads;
    const auto read = [&](int64_t slot, uint32_t c) {
        if (slot >= 0 && size_t(slot) < slots)
            reads.emplace_back(uint32_t(slot), c);
    };
    const auto input = [&](const RigExecWireInput &r, uint32_t c) {
        for (const uint32_t slot : r.walk)
            read(slot, c);
        if (r.rawFallbackSlot >= 0)
            read(r.rawFallbackSlot, c);
        for (const auto *segment : {&r.propertyCandidates, &r.doubleCandidates})
            for (const auto &hop : *segment)
                if (hop.raw)
                    read(int64_t(hop.slot), c);
    };
    for (const uint32_t c : state.sourceVisits) {
        if (c < state.constantSource.size() && state.constantSource[c])
            continue;
        const auto &step = (*p->steps)[p->opGraph.ops[c].originalIndex];
        for (const uint32_t slot : step.headInputSlots)
            read(slot, c);
        for (const auto &r : step.headInputReads)
            input(r, c);
        if (const int64_t avar = RrAvarSlotOf(inputs, step); avar >= 0) {
            const auto range = RrAvarReadRange(inputs, avar);
            for (uint32_t i = range.first; i < range.second; ++i)
                input(*p->registeredReads[inputs.avarReads[i]].read, c);
        }
        for (const int number : step.overrideInputs) {
            if (number < 0 ||
                size_t(number) + 1 >= inputs.overrideSlotBegin.size())
                continue;
            for (uint32_t i = inputs.overrideSlotBegin[size_t(number)];
                 i < inputs.overrideSlotBegin[size_t(number) + 1]; ++i)
                read(inputs.overrideSlotList[i], c);
        }
    }
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    p->slotSourceBegin.assign(slots + 1, 0);
    for (const auto &entry : reads)
        ++p->slotSourceBegin[entry.first + 1];
    for (size_t s = 0; s < slots; ++s)
        p->slotSourceBegin[s + 1] += p->slotSourceBegin[s];
    p->slotSourceOps.reserve(reads.size());
    for (const auto &entry : reads)
        p->slotSourceOps.push_back(entry.second);
}
void
_RrPropertyVersion(const RrProgram *program, uint32_t v, std::string *key)
{
    const auto &value = program->store.propertyVersions[v];
    _RrAppend(key, program->store.propertyVersionValid[v]);
    _RrAppend(key, value.tag);
    _RrAppend(key, value.f32);
    _RrAppend(key, value.f64);
    for (size_t row = 0; row < 4; ++row)
        for (size_t col = 0; col < 4; ++col)
            _RrAppend(key, value.matrix[row][col]);
    for (size_t k = 0; k < 3; ++k)
        _RrAppend(key, value.vec[k]);
}
bool
_RrShadowed(const RrStore &store, const RigExecWireStep &step, uint32_t v)
{
    bool found = false;
    for (const auto &pair : step.shadowedReads) {
        if (pair.first != int32_t(v))
            continue;
        if (store.propertyRecordStoodAside[size_t(pair.second)])
            return false;
        found = true;
    }
    return found;
}
} // namespace

namespace {
void
RrOpFrame(std::string *key, const RrPointFrame &v)
{
    RigExecOpKeyAppend(key, v.points);
    RigExecOpKeyAppend(key, v.flags);
}
template <class T>
void
RrOpArray(std::string *key, const std::vector<T> &v)
{
    RigExecOpKeyArray(key, v);
}
void
RrOpArray(std::string *key, const std::vector<RrPointFrame> &v)
{
    RigExecOpKeyAppend(key, v.size());
    for (const auto &x : v)
        RrOpFrame(key, x);
}
void
RrResetExcludedValue(RrProgram *p, uint32_t domain, uint32_t slot)
{
    auto &s = p->store;
    auto *pose = static_cast<RrPoseScratch *>(p->pose.get());
    RrPointFrame invalid;
    invalid.flags = 0;
    RrMat4r identity;
    identity.SetIdentity();
    RrMat4r invalidMatrix = identity;
    invalidMatrix[3][0] = std::numeric_limits<RigExecReal>::quiet_NaN();
    using D = RigExecWireSlotDomain;
    switch (D(domain)) {
    case D::Avars:
        std::fill(s.avars.begin() + size_t(slot) * 11,
                  s.avars.begin() + (size_t(slot) + 1) * 11, RigExecReal(0));
        break;
    case D::PoseBase:
        s.base[slot] = invalid;
        break;
    case D::PoseFin:
        s.fin[slot] = invalid;
        break;
    case D::PosedM:
        s.posedM[slot] = invalidMatrix;
        break;
    case D::FinalMatrix:
        s.finalMatrix[slot] = invalidMatrix;
        break;
    case D::BaseMatrix:
        s.baseMatrix[slot] = invalidMatrix;
        break;
    case D::SwitchFrame:
        s.switchFrames[slot] = invalidMatrix;
        break;
    case D::Aggregate:
        s.aggregates[slot] = {};
        break;
    case D::Candidates:
        std::fill(s.solverOutPresent[slot].begin(),
                  s.solverOutPresent[slot].end(), char(0));
        std::fill(s.solverOutFrames[slot].begin(),
                  s.solverOutFrames[slot].end(), invalid);
        break;
    case D::CommitTable: {
        auto &c = s.commits[slot];
        c.abandoned = true;
        std::fill(c.present.begin(), c.present.end(), char(0));
        std::fill(c.frames.begin(), c.frames.end(), invalid);
        break;
    }
    case D::ConstraintDelta:
        s.deltaPresent[slot] = 0;
        s.deltaValues[slot] = identity;
        break;
    case D::PropertyResult:
        s.propertyVersionValid[slot] = 0;
        s.propertyVersions[slot] = {};
        for (size_t r = 0; r < p->file->phasedConsumers.size(); ++r)
            if (p->file->phasedConsumers[r].version == slot)
                s.propertyRecordStoodAside[r] = 1;
        break;
    case D::WeightPacket:
        s.weightPackets[slot] = {};
        break;
    case D::WeightFrames:
        s.volumePlaced[slot] = slot < p->constants->noScaleAvars.size() &&
                               p->constants->noScaleAvars[slot];
        s.volumePlacement[slot] = invalidMatrix;
        break;
    case D::WeightFramesBase:
        s.volumePlacedBase[slot] = slot < p->constants->noScaleAvars.size() &&
                                   p->constants->noScaleAvars[slot];
        s.volumePlacementBase[slot] = invalidMatrix;
        break;
    case D::PoseWeight:
        s.poseWeights[slot] = 0;
        break;
    case D::FrameMatrix:
        s.frameMatrixValid[slot] = 0;
        s.frameMatrix[slot] = identity;
        break;
    case D::WeightField: {
        auto &v = s.weightFieldResults[slot];
        v.values.clear();
        v.count = 0;
        v.ok = false;
        v.error = "operation cycle";
        break;
    }
    case D::SpaceValue: {
        auto &v = s.providerValues[slot];
        v.value = std::monostate();
        v.initialized = false;
        v.authoritative = false;
        v.blocked = true;
        v.count = 0;
        v.error = "operation cycle";
        break;
    }
    case D::Rest:
        if (pose) {
            pose->restFrames[slot] = invalid;
            pose->restM[slot] = identity;
            for (auto &point : pose->restPts[slot])
                point = RrVec3r(0);
        }
        break;
    case D::Ladder:
        if (pose) {
            pose->selfD[slot] = pose->parentDinv[slot] =
                pose->restRoundTrip[slot] = pose->defaultRoundTrip[slot] =
                    identity;
            pose->posedAuthoredM[slot] = pose->posedD[slot] =
                pose->parentSpaceM[slot] = identity;
            pose->posedAuthored[slot] = pose->parentSpaceAuthored[slot] = 0;
            pose->rotOrder[slot] = 0;
            pose->rotationSign[slot] = 0;
        }
        break;
    default:
        RrResetExcludedGeometryValue(p, D(domain), slot);
        break;
    }
}
void
RrOpValue(const RrProgram *p, uint32_t domain, uint32_t slot, std::string *key)
{
    const auto d = RigExecWireSlotDomain(domain);
    const auto &s = p->store;
    const auto *pose = static_cast<const RrPoseScratch *>(p->pose.get());
    switch (d) {
    case RigExecWireSlotDomain::Avars:
        for (size_t i = size_t(slot) * 11;
             i < size_t(slot) * 11 + 11 && i < s.avars.size(); ++i)
            RigExecOpKeyAppend(key, s.avars[i]);
        for (size_t i = 0; i < p->slotMeta->xformSlots.size(); ++i)
            if (p->slotMeta->xformSlots[i] == int32_t(slot)) {
                RrPointFrame seed;
                RrMat4r matrix;
                RigExecOpKeyAppend(
                    key, uint8_t(RrXformSeed(*p, i, &seed, &matrix) ? 1 : 0));
                RigExecOpKeyAppend(key, matrix);
            }
        break;
    case RigExecWireSlotDomain::PoseBase:
        RrOpFrame(key, s.base[slot]);
        break;
    case RigExecWireSlotDomain::PoseFin:
        RrOpFrame(key, s.fin[slot]);
        break;
    case RigExecWireSlotDomain::PosedM:
        RigExecOpKeyAppend(key, s.posedM[slot]);
        break;
    case RigExecWireSlotDomain::FinalMatrix:
        RigExecOpKeyAppend(key, s.finalMatrix[slot]);
        break;
    case RigExecWireSlotDomain::BaseMatrix:
        RigExecOpKeyAppend(key, s.baseMatrix[slot]);
        break;
    case RigExecWireSlotDomain::SwitchFrame:
        RigExecOpKeyAppend(key, s.switchFrames[slot]);
        break;
    case RigExecWireSlotDomain::OpValue:
    case RigExecWireSlotDomain::OpGroupValue:
        RigExecOpKeyAppend(key, RrOpValueVersion(p, domain, slot));
        break;
    case RigExecWireSlotDomain::RequiredStageFramesAdmission:
        RigExecOpKeyAppend(key,
                           uint8_t(p->requiredStageFramesAdmission.admitted));
        RigExecOpKeyAppend(key, p->requiredStageFramesAdmission.firstBadTarget);
        break;
    case RigExecWireSlotDomain::Aggregate:
        RrOpArray(key, s.aggregates[slot].frames);
        RrOpArray(key, s.aggregates[slot].rests);
        break;
    case RigExecWireSlotDomain::SolverPoints:
        RrOpArray(key, s.ribbonConstant[slot]);
        break;
    case RigExecWireSlotDomain::Candidates:
        RrOpArray(key, s.solverOutFrames[slot]);
        RrOpArray(key, s.solverOutPresent[slot]);
        break;
    case RigExecWireSlotDomain::CommitTable: {
        const auto &c = s.commits[slot];
        RigExecOpKeyAppend(key, c.abandoned);
        RrOpArray(key, c.frames);
        RrOpArray(key, c.present);
        if (pose) {
            RigExecOpKeyAppend(key, pose->recordAfter[slot]);
            RigExecOpKeyAppend(key, pose->recordEveryTarget[slot]);
        }
        break;
    }
    case RigExecWireSlotDomain::ConstraintDelta:
        RigExecOpKeyAppend(key, s.deltaPresent[slot]);
        RigExecOpKeyAppend(key, s.deltaValues[slot]);
        break;
    case RigExecWireSlotDomain::PropertyResult:
        _RrPropertyVersion(p, slot, key);
        break;
    case RigExecWireSlotDomain::WeightPacket: {
        const auto &w = s.weightPackets[slot];
        RigExecOpKeyAppend(key, w.representation);
        RigExecOpKeyAppend(key, w.rangePolicy);
        RigExecOpKeyAppend(key, w.defaultWeight);
        RigExecOpKeyAppend(key, w.valid);
        RrOpArray(key, w.values);
        RrOpArray(key, w.indices);
        break;
    }
    case RigExecWireSlotDomain::WeightFrames:
        RigExecOpKeyAppend(key, s.volumePlaced[slot]);
        RigExecOpKeyAppend(key, s.volumePlacement[slot]);
        break;
    case RigExecWireSlotDomain::WeightFramesBase:
        RigExecOpKeyAppend(key, s.volumePlacedBase[slot]);
        RigExecOpKeyAppend(key, s.volumePlacementBase[slot]);
        break;
    case RigExecWireSlotDomain::PoseWeight:
        RigExecOpKeyAppend(key, s.poseWeights[slot]);
        break;
    case RigExecWireSlotDomain::FrameMatrix:
        RigExecOpKeyAppend(key, s.frameMatrixValid[slot]);
        RigExecOpKeyAppend(key, s.frameMatrix[slot]);
        break;
    case RigExecWireSlotDomain::WeightField: {
        const auto &w = s.weightFieldResults[slot];
        RigExecOpKeyAppend(key, w.count);
        RigExecOpKeyAppend(key, w.ok);
        RigExecOpKeyAppend(key, w.error);
        RrOpArray(key, w.values);
        break;
    }
    case RigExecWireSlotDomain::Rest:
        if (pose) {
            RigExecOpKeyAppend(key, pose->restM[slot]);
            RrOpFrame(key, pose->restFrames[slot]);
            RigExecOpKeyAppendRun(key, pose->restPts[slot].data(),
                                  pose->restPts[slot].size());
        }
        break;
    case RigExecWireSlotDomain::Ladder:
        if (pose) {
            RigExecOpKeyAppend(key, pose->selfD[slot]);
            RigExecOpKeyAppend(key, pose->parentDinv[slot]);
            RigExecOpKeyAppend(key, pose->restRoundTrip[slot]);
            RigExecOpKeyAppend(key, pose->defaultRoundTrip[slot]);
            RigExecOpKeyAppend(key, pose->rotOrder[slot]);
            RigExecOpKeyAppend(key, pose->posedAuthored[slot]);
            RigExecOpKeyAppend(key, pose->posedAuthoredM[slot]);
            RigExecOpKeyAppend(key, pose->posedD[slot]);
            RigExecOpKeyAppend(key, pose->parentSpaceM[slot]);
            RigExecOpKeyAppend(key, pose->parentSpaceAuthored[slot]);
            RigExecOpKeyAppend(key, pose->rotationSign[slot]);
        }
        break;
    case RigExecWireSlotDomain::SpaceValue: {
        const auto &v = s.providerValues[slot];
        RigExecOpKeyAppend(key, v.initialized);
        RigExecOpKeyAppend(key, v.authoritative);
        RigExecOpKeyAppend(key, v.blocked);
        RigExecOpKeyAppend(key, v.count);
        RigExecOpKeyAppend(key, v.error);
        RigExecOpKeyAppend(key, v.value.index());
        RigExecOpKeyPlainValue(key, v.value);
        break;
    }
    case RigExecWireSlotDomain::ConstraintInputs:
        for (int input : p->file->pose->constraintArrays[slot].rawSlots)
            _RrRawSlotMemo(p, input, key);
        break;
    case RigExecWireSlotDomain::SpaceLeaf: {
        const auto &leaf = p->file->providerProgram->sampled[slot];
        const int input = leaf.inputSlot;
        RigExecOpKeyAppend(key, input);
        if (input < 0) {
            RigExecOpKeyAppend(key, uint8_t(0));
            break;
        }
        _RrRawSlotMemo(p, input, key);
        break;
    }
    default:
        RrGeometryOpValueKey(p, d, slot, key);
        break;
    }
}
bool
RrRunOpBody(RrProgram *p, size_t i, std::string *error)
{
    const auto &step = (*p->steps)[i];
    auto &s = p->store;
    // The prologue (run framing, the RequiredStageFramesAdmission refusal)
    // and the epilogue shape live in rigExecEvalCore/closure.h; the
    // routing switch and the step's label text stay with this adapter.
    const eval::StepRun ran = eval::RunScheduledStep(
        s.stepOutputs[i], p->requiredStageFramesAdmission.admitted,
        [&step] {
            return std::any_of(
                step.reads.begin(), step.reads.end(), [](const auto &range) {
                    return range.domain() ==
                           RigExecWireSlotDomain::RequiredStageFramesAdmission;
                });
        },
        [&] {
            if (step.kind == RigExecWireStepKind::OpNode ||
                step.kind == RigExecWireStepKind::OpChainHead ||
                step.kind == RigExecWireStepKind::OpChainRange)
                return RrRunOpStep(p, i, error);
            if (_RrIsChainStep(step.kind))
                return RrRunChainStep(p, i, error);
            if (error)
                *error = "step " + std::to_string(i) + " has no body";
            return false;
        },
        [] {});
    return ran != eval::StepRun::Failed;
}
} // namespace

void
RrOpValueKey(const RrProgram *p, uint32_t domain, uint32_t slot,
             std::string *key)
{
    key->clear();
    RrOpValue(p, domain, slot, key);
}
bool
RrPublishSmallValue(const RrProgram *p, RigExecOpValueState *value)
{
    const auto &s = p->store;
    const uint32_t slot = value->slot;
    // RrOpValue's fields in its order, each as its object bytes. The
    // largest layout, a SpaceValue holding a matrix, is 155 bytes.
    RigExecOpSmallKey<192> key;
    const auto frame = [&](const RrPointFrame &v) {
        key.Append(v.points);
        key.Append(v.flags);
    };
    const auto matrix = [&](const std::vector<RrMat4r> &values) {
        if (slot >= values.size())
            return false;
        key.Append(values[slot]);
        return true;
    };
    const auto flagged = [&](const std::vector<char> &flags,
                             const std::vector<RrMat4r> &values) {
        if (slot >= flags.size() || slot >= values.size())
            return false;
        key.Append(flags[slot]);
        key.Append(values[slot]);
        return true;
    };
    using D = RigExecWireSlotDomain;
    bool keyed = false;
    switch (D(value->domain)) {
    case D::PoseBase:
        if (slot < s.base.size()) {
            frame(s.base[slot]);
            keyed = true;
        }
        break;
    case D::PoseFin:
        if (slot < s.fin.size()) {
            frame(s.fin[slot]);
            keyed = true;
        }
        break;
    case D::PosedM:
        keyed = matrix(s.posedM);
        break;
    case D::FinalMatrix:
        keyed = matrix(s.finalMatrix);
        break;
    case D::BaseMatrix:
        keyed = matrix(s.baseMatrix);
        break;
    case D::SwitchFrame:
        keyed = matrix(s.switchFrames);
        break;
    case D::PoseWeight:
        if (slot < s.poseWeights.size()) {
            key.Append(s.poseWeights[slot]);
            keyed = true;
        }
        break;
    case D::ConstraintDelta:
        keyed = flagged(s.deltaPresent, s.deltaValues);
        break;
    case D::WeightFrames:
        keyed = flagged(s.volumePlaced, s.volumePlacement);
        break;
    case D::WeightFramesBase:
        keyed = flagged(s.volumePlacedBase, s.volumePlacementBase);
        break;
    case D::FrameMatrix:
        keyed = flagged(s.frameMatrixValid, s.frameMatrix);
        break;
    case D::SpaceValue: {
        // Error text, strings and vectors key by length: they go through
        // the key.
        if (slot >= s.providerValues.size())
            break;
        const auto &v = s.providerValues[slot];
        if (!v.error.empty())
            break;
        key.Append(v.initialized);
        key.Append(v.authoritative);
        key.Append(v.blocked);
        key.Append(v.count);
        key.Append(v.error.size());
        key.Append(v.value.index());
        keyed = std::visit(
            [&](const auto &x) {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, RigExecProviderPlainFrame>) {
                    key.Append(x.points);
                    key.Append(x.flags);
                    return true;
                } else if constexpr (std::is_same_v<T, std::string> ||
                                     RigExecOpKeyIsVector<T>::value)
                    return false;
                else if constexpr (std::is_same_v<T, std::monostate>)
                    return true;
                else {
                    key.Append(x);
                    return true;
                }
            },
            v.value);
        break;
    }
    default:
        break;
    }
    if (!keyed || key.overflow)
        return false;
    RigExecOpPublishKeyBytes(value, key.bytes, key.size);
    return true;
}

static bool
RrCompileCommonGraph(RrProgram *p, std::string *error)
{
    if (!p->file) {
        // In-memory kernel fixtures bypass strict Open. Validate opted-in
        // authored relationships before compiling their declared semantic keys.
        const auto invalid = [&](const char *message) {
            if (error)
                *error = message;
            return false;
        };
        for (const auto &step : *p->steps) {
            const int64_t owner = RrSolveOf(p, step);
            if (owner < 0) {
                if (!step.semanticPredecessorKeys.empty())
                    return invalid(
                        "semantic prerequisites require a Solve body");
                continue;
            }
            if (step.semanticPredecessorKeys.empty() &&
                (!p->poses || size_t(owner) >= p->poses->solvers.size()))
                continue;
            if (!p->poses || size_t(owner) >= p->poses->solvers.size())
                return invalid("semantic solver owner has no record");
            const auto &solver = p->poses->solvers[size_t(owner)];
            if (solver.relationshipRequirements.empty() &&
                solver.solveDescriptorKey.empty() &&
                step.semanticPredecessorKeys.empty())
                continue;
            if (solver.solveDescriptorKey.empty() ||
                solver.solveDescriptorKey != step.descriptorKey)
                return invalid(
                    "semantic solver descriptor identity differs from body");
            const auto type = p->TextOrEmpty(solver.type);
            std::vector<std::string> ports;
            if (type == SchemaTypeName::RigExecFkChain)
                ports = {SchemaAttrText::rigExecControls,
                         SchemaAttrText::rigExecStartFrame};
            else if (type == SchemaTypeName::RigExecSkeleton2d)
                ports = {SchemaAttrText::rigExecStartFrame};
            else if (type == SchemaTypeName::RigExecTwoBoneIk)
                ports = {SchemaAttrText::rigExecRootControl,
                         SchemaAttrText::rigExecEffectorControl,
                         SchemaAttrText::rigExecPoleControl,
                         SchemaAttrText::rigExecSpace};
            else if (type == SchemaTypeName::RigExecSpringIk)
                ports = {SchemaAttrText::rigExecRootControl,
                         SchemaAttrText::rigExecEffectorControl,
                         SchemaAttrText::rigExecPoleControl,
                         SchemaAttrText::rigExecSpace};
            else if (type == SchemaTypeName::RigExecBlendPointFrames)
                ports = {SchemaAttrText::rigExecInputA,
                         SchemaAttrText::rigExecInputB};
            else if (type == SchemaTypeName::RigExecTwistDistribution)
                ports = {SchemaAttrText::rigExecStart,
                         SchemaAttrText::rigExecEnd};
            else if (type == SchemaTypeName::RigExecRibbon)
                ports = {SchemaAttrText::rigExecDriverCurve,
                         SchemaAttrText::rigExecStartFrame,
                         SchemaAttrText::rigExecEndFrame,
                         SchemaAttrText::rigExecTwistFrames};
            else if (type == SchemaTypeName::RigExecSplineIk)
                ports = {SchemaAttrText::rigExecRootControl,
                         SchemaAttrText::rigExecMidControl,
                         SchemaAttrText::rigExecEndControl,
                         SchemaAttrText::rigExecSpace};
            std::set<std::pair<std::string, int>> seen;
            std::map<std::string, size_t> counts;
            std::vector<std::string> keys;
            for (const auto &requirement : solver.relationshipRequirements) {
                if (std::find(ports.begin(), ports.end(), requirement.port) ==
                        ports.end() ||
                    !seen.emplace(requirement.port, requirement.solver)
                         .second ||
                    (requirement.port != SchemaAttrText::rigExecControls &&
                     !(type == SchemaTypeName::RigExecRibbon &&
                       requirement.port !=
                           SchemaAttrText::rigExecDriverCurve) &&
                     ++counts[requirement.port] > 1) ||
                    requirement.solver < 0 ||
                    size_t(requirement.solver) >= p->poses->solvers.size())
                    return invalid("invalid solver relationship requirement");
                if (type == SchemaTypeName::RigExecBlendPointFrames &&
                    ((requirement.port == SchemaAttrText::rigExecInputA &&
                      requirement.solver != solver.inA) ||
                     (requirement.port == SchemaAttrText::rigExecInputB &&
                      requirement.solver != solver.inB)))
                    return invalid(
                        "solver relationship differs from aggregate binding");
                const auto &source =
                    p->poses->solvers[size_t(requirement.solver)];
                if (source.solveDescriptorKey.empty())
                    return invalid(
                        "semantic source has no descriptor identity");
                const auto found =
                    std::find_if(p->steps->begin(), p->steps->end(),
                                 [&](const auto &candidate) {
                                     return candidate.descriptorKey ==
                                            source.solveDescriptorKey;
                                 });
                if (found == p->steps->end() ||
                    RrSolveOf(p, *found) != requirement.solver)
                    return invalid(
                        "semantic source key names no matching Solve body");
                keys.push_back(source.solveDescriptorKey);
            }
            if (type == SchemaTypeName::RigExecBlendPointFrames &&
                ((solver.inA >= 0 &&
                  !seen.count({SchemaAttrText::rigExecInputA, solver.inA})) ||
                 (solver.inB >= 0 &&
                  !seen.count({SchemaAttrText::rigExecInputB, solver.inB}))))
                return invalid(
                    "solver omits aggregate relationship requirement");
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            if (keys != step.semanticPredecessorKeys)
                return invalid("semantic keys differ from solver requirements");
        }
        const bool compiled = RigExecOpCompileAdapter(
            *p->steps, [](const auto &r) { return uint32_t(r.domain()); },
            [](const auto &r) { return r.begin(); },
            [](const auto &r) { return r.end(); },
            [&](const auto &step) {
                const auto i = size_t(&step - p->steps->data());
                return step.descriptorKey.empty()
                           ? RrStepLabel(*p, i) + "/" +
                                 std::to_string(uint32_t(step.kind)) + "/" +
                                 std::to_string(step.part)
                           : step.descriptorKey;
            },
            [p](uint32_t domain, uint32_t slot) {
                using D = RigExecWireSlotDomain;
                switch (D(domain)) {
                case D::SolverPoints:
                case D::SpaceLeaf:
                case D::DerivedBase:
                case D::ChainInput:
                case D::ConstraintInputs:
                    return true;
                case D::RequiredStageFramesAdmission:
                    return slot == 0;
                case D::PoseBase:
                case D::PoseFin:
                    return p->slotMeta &&
                           std::find(p->slotMeta->xformSlots.begin(),
                                     p->slotMeta->xformSlots.end(),
                                     int32_t(slot)) !=
                               p->slotMeta->xformSlots.end();
                default:
                    return false;
                }
            },
            &p->opGraph, &p->store.opAdapter, error, RigExecCyclePolicy::Reject,
            [p](uint32_t i) -> const std::vector<std::string> & {
                return (*p->steps)[i].semanticPredecessorKeys;
            });
        if (compiled)
            _RrIndexSkipEffects(p);
        return compiled;
    }
    if (!p->file->commonGraph) {
        if (error)
            *error = "missing common operation graph";
        return false;
    }
    const auto &wire = *p->file->commonGraph;
    if (wire.ops.size() != p->steps->size()) {
        if (error)
            *error = "common graph omits operation bodies";
        return false;
    }
    RigExecCompiledGraph graph;
    RigExecOpAdapterState state;
    for (const auto &spec : wire.valueSpecs)
        state.values.push_back({spec.domain, spec.slot});
    state.leaves = wire.leaves;
    graph.canonicalIndex = wire.canonicalIndex;
    state.excludedValues = wire.excludedValues;
    graph.longestPath = size_t(wire.longestPath);
    std::map<std::string, uint32_t> byKey;
    for (uint32_t i = 0; i < wire.ops.size(); ++i)
        if (!byKey.emplace(wire.ops[i].key, i).second) {
            if (error)
                *error = "duplicate common operation key";
            return false;
        }
    const auto excludedSolverValue = [&](uint32_t domain, uint32_t slot) {
        for (auto id : state.excludedValues)
            if (id < state.values.size() &&
                state.values[size_t(id)].domain == domain &&
                state.values[size_t(id)].slot == slot)
                return true;
        return false;
    };
    std::vector<RigExecOpDescriptor> descriptors;
    for (const auto &row : wire.ops) {
        RigExecCompiledOp op;
        op.originalIndex = row.originalIndex;
        if (op.originalIndex >= p->steps->size()) {
            if (error)
                *error = "common operation names no body";
            return false;
        }
        op.descriptor.key = row.key;
        op.descriptor.kind = row.kind;
        if (op.descriptor.kind !=
            uint32_t((*p->steps)[op.originalIndex].kind)) {
            if (error)
                *error = "common operation kind differs from its body";
            return false;
        }
        op.descriptor.reads = row.reads;
        op.descriptor.writes = row.writes;
        // Serialized generated edges are checked below, not imported as
        // semantic authority. Reconstruct only declared solver prerequisites.
        op.descriptor.volatileInput = row.volatileInput;
        op.predecessors = row.predecessors;
        op.successors = row.successors;
        for (auto id : op.descriptor.reads)
            if (id >= state.values.size()) {
                if (error)
                    *error = "common read names no value";
                return false;
            }
        for (auto id : op.descriptor.writes)
            if (id >= state.values.size()) {
                if (error)
                    *error = "common write names no value";
                return false;
            }
        const auto &body = (*p->steps)[op.originalIndex];
        std::vector<std::string> requiredKeys;
        if (const int64_t owner = RrSolveOf(p, body); owner >= 0) {
            if (!p->poses || size_t(owner) >= p->poses->solvers.size()) {
                if (error)
                    *error = "semantic solver owner has no record";
                return false;
            }
            const auto &solver = p->poses->solvers[size_t(owner)];
            for (const auto &requirement : solver.relationshipRequirements) {
                if (requirement.solver < 0 ||
                    size_t(requirement.solver) >= p->poses->solvers.size()) {
                    if (error)
                        *error = "semantic relationship target has no solver";
                    return false;
                }
                const auto &source =
                    p->poses->solvers[size_t(requirement.solver)];
                requiredKeys.push_back(source.solveDescriptorKey);
                const auto found = byKey.find(source.solveDescriptorKey);
                if (found != byKey.end()) {
                    const auto &sourceOp = wire.ops[found->second];
                    if (sourceOp.originalIndex >= p->steps->size() ||
                        RrSolveOf(p, (*p->steps)[sourceOp.originalIndex]) !=
                            requirement.solver) {
                        if (error)
                            *error =
                                "semantic relationship key names another body";
                        return false;
                    }
                    op.descriptor.predecessors.push_back(found->second);
                } else if (!excludedSolverValue(
                               uint32_t(RigExecWireSlotDomain::Aggregate),
                               uint32_t(requirement.solver)) ||
                           !excludedSolverValue(
                               uint32_t(RigExecWireSlotDomain::Candidates),
                               uint32_t(requirement.solver))) {
                    if (error)
                        *error = "semantic relationship target is neither "
                                 "active nor excluded";
                    return false;
                }
            }
        }
        std::sort(requiredKeys.begin(), requiredKeys.end());
        requiredKeys.erase(
            std::unique(requiredKeys.begin(), requiredKeys.end()),
            requiredKeys.end());
        if (body.semanticPredecessorKeys != requiredKeys) {
            if (error)
                *error = "operation semantic prerequisites differ from solver "
                         "requirements";
            return false;
        }
        const auto projection = [&](const auto &ids) {
            std::vector<std::pair<uint32_t, uint32_t>> values;
            for (auto id : ids) {
                const auto &value = state.values[size_t(id)];
                values.emplace_back(value.domain, value.slot);
            }
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()),
                         values.end());
            return values;
        };
        const auto declaration = [](const auto &ranges) {
            std::vector<std::pair<uint32_t, uint32_t>> values;
            for (const auto &range : ranges)
                for (uint32_t slot = range.begin(); slot < range.end(); ++slot)
                    values.emplace_back(uint32_t(range.domain()), slot);
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()),
                         values.end());
            return values;
        };
        if (projection(op.descriptor.reads) != declaration(body.reads) ||
            projection(op.descriptor.writes) != declaration(body.writes) ||
            op.descriptor.volatileInput) {
            if (error)
                *error =
                    "common operation values differ from its body declarations";
            return false;
        }
        std::vector<uint32_t> bodyPredecessors(body.preds.begin(),
                                               body.preds.end());
        std::sort(bodyPredecessors.begin(), bodyPredecessors.end());
        bodyPredecessors.erase(
            std::unique(bodyPredecessors.begin(), bodyPredecessors.end()),
            bodyPredecessors.end());
        if (bodyPredecessors != op.predecessors) {
            if (error)
                *error = "common operation predecessors differ from its body "
                         "declarations";
            return false;
        }
        descriptors.push_back(op.descriptor);
        graph.ops.push_back(std::move(op));
    }
    for (auto id : state.leaves)
        if (id >= state.values.size()) {
            if (error)
                *error = "common leaf names no value";
            return false;
        }
    for (auto id : state.excludedValues) {
        if (id >= state.values.size() ||
            std::find(state.leaves.begin(), state.leaves.end(), id) ==
                state.leaves.end()) {
            if (error)
                *error = "excluded output is not a declared fallback leaf";
            return false;
        }
        for (const auto &op : graph.ops)
            if (std::find(op.descriptor.writes.begin(),
                          op.descriptor.writes.end(),
                          id) != op.descriptor.writes.end()) {
                if (error)
                    *error = "excluded output has an active producer";
                return false;
            }
    }
    for (const auto &row : wire.readers)
        graph.readers.emplace(row.value, row.ops);
    for (const auto &row : wire.cycles)
        graph.cycles.push_back(row.keys);
    graph.opClusters = wire.opClusters;
    for (const auto &row : wire.clusters)
        graph.clusters.push_back(
            {row.members, row.predecessors, row.successors});
    RigExecMarkBatchClusters(&graph);
    if (!RigExecValidateOpClusters(graph, error))
        return false;
    RigExecCompiledGraph checked;
    if (!RigExecCompileOpGraph(descriptors, state.leaves,
                               RigExecCyclePolicy::Reject, &checked, error))
        return false;
    if (checked.ops.size() != graph.ops.size() ||
        checked.longestPath != graph.longestPath ||
        checked.readers != graph.readers ||
        checked.canonicalIndex != graph.canonicalIndex) {
        if (error)
            *error = "common graph differs from its producer declarations";
        return false;
    }
    for (size_t i = 0; i < graph.ops.size(); ++i) {
        if (checked.ops[i].originalIndex != i ||
            checked.ops[i].predecessors != graph.ops[i].predecessors ||
            checked.ops[i].successors != graph.ops[i].successors ||
            graph.ops[i].originalIndex != i) {
            if (error)
                *error = "common graph is not the canonical producer order";
            return false;
        }
    }
    // The checked compile has these exact canonical ops and descriptors.
    graph.volatileOps = checked.volatileOps;
    state.compiled = true;
    p->opGraph = std::move(graph);
    p->store.opAdapter = std::move(state);
    _RrIndexSkipEffects(p);
    return true;
}

bool
RrCompileOpGraph(RrProgram *p, std::string *error)
{
    if (!RrCompileCommonGraph(p, error))
        return false;
    // The windowed operations: canonical ops, inner ops and the history-tick
    // mask, settled from the common graph.
    p->windowedOps.clear();
    if (p->file)
        for (const auto &row : p->file->windowedOps) {
            RrProgram::WindowedOp op;
            op.step = row.step;
            op.frames = row.frames;
            p->windowedOps.push_back(std::move(op));
        }
    {
        std::vector<uint32_t> opOfStep(p->steps ? p->steps->size() : 0,
                                       UINT32_MAX);
        for (uint32_t c = 0; c < p->opGraph.ops.size(); ++c)
            if (p->opGraph.ops[c].originalIndex < opOfStep.size())
                opOfStep[p->opGraph.ops[c].originalIndex] = c;
        std::vector<uint32_t> ops;
        for (auto &op : p->windowedOps) {
            op.op = op.step >= 0 && size_t(op.step) < opOfStep.size()
                        ? opOfStep[size_t(op.step)]
                        : UINT32_MAX;
            ops.push_back(op.op);
        }
        p->windowOfStep.assign(p->steps ? p->steps->size() : 0, -1);
        for (size_t w = 0; w < p->windowedOps.size(); ++w) {
            const int32_t step = p->windowedOps[w].step;
            if (step >= 0 && size_t(step) < p->windowOfStep.size())
                p->windowOfStep[size_t(step)] = int32_t(w);
        }
        RigExecWindowLayout layout;
        RigExecSettleWindowLayout(p->opGraph, ops, &layout);
        p->historyMask = std::move(layout.mask);
        for (size_t w = 0; w < p->windowedOps.size(); ++w) {
            p->windowedOps[w].inner = std::move(layout.inner[w]);
            p->windowedOps[w].feedsWindow = layout.feedsWindow[w] != 0;
        }
        p->store.windowCaptures.assign(p->windowedOps.size(),
                                       RigExecWindowPacketPtr());
        p->store.windowRings.assign(p->windowedOps.size(), RigExecWindowRing());
        p->store.windowRingChanged.assign(p->windowedOps.size(), 0);
        p->store.windowRingRead.assign(p->windowedOps.size(),
                                       RigExecWindowRing());
        p->store.windowRingSerial.assign(p->windowedOps.size(), 0);
        p->store.historyTick = false;
    }
    // Wire steps are immutable after Open: one classification serves every run.
    auto &state = p->store.opAdapter;
    state.constantSource.assign(p->opGraph.ops.size(), 0);
    state.sourceVisits.clear();
    p->store.sourceAlways.clear();
    for (uint32_t c = 0; c < p->opGraph.ops.size(); ++c) {
        const auto &step = (*p->steps)[p->opGraph.ops[c].originalIndex];
        state.constantSource[c] =
            _RrInputMemoIsConstant(p->inputState, step) ? 1 : 0;
        if (!state.constantSource[c] || step.headAlwaysRuns)
            state.sourceVisits.push_back(c);
        if (step.headAlwaysRuns)
            p->store.sourceAlways.push_back(c);
    }
    _RrIndexSlotLeaves(p);
    RrIndexEpilogue(p);
    _RrIndexSourceSlots(p);
    // Each op's own failure slot, so a dispatched body never writes the
    // caller's error.
    p->store.opErrors.assign(p->opGraph.ops.size(), std::string());
    p->store.opFailed.assign(p->opGraph.ops.size(), 0);
    // RIGEXEC_VERIFY_EXECUTION_RESET, read at compile (Open for a file).
    p->store.opWorkspace.verifyReset =
        _RrGetenvBool("RIGEXEC_VERIFY_EXECUTION_RESET", false);
    return true;
}

bool
RrExecuteOpGraph(RrProgram *p, bool force, std::string *error)
{
    auto &s = p->store;
    auto &state = s.opAdapter;
    s.lastClosedClusters = 0;
    if (!state.compiled && !RrCompileOpGraph(p, error))
        return false;
    force = force || p->requiredStageFramesFullOwed;
    const bool first = !state.everRan;
    // A history tick (windowHistory.h): the masked graph on this store. It
    // leaves what it owes the ops outside its mask for the next full run.
    const bool history =
        s.historyTick && p->historyMask.size() == p->opGraph.ops.size();
    state.changedLeaves.clear();
    state.seeds.clear();
    state.candidateOps.clear();
    state.inputKeys.resize(p->opGraph.ops.size());
    state.inputScratch.resize(p->opGraph.ops.size());
    state.coveredPropertyInputs.resize(p->opGraph.ops.size());
    state.coveredTypedInputs.resize(p->opGraph.ops.size());
    s.headLines.resize(p->steps->size());
    s.headMemoKeys.resize(p->steps->size());
    s.opInputScratch.resize(p->steps->size());
    s.weightFieldChanged.assign(p->geometry->weightFields.size(), 0);
    s.restChanged.assign(p->slotMeta->paths.size(), 0);
    s.ladderChanged.assign(p->slotMeta->paths.size(), 0);
    s.topologyChanged.assign(p->geometry->revisionIndex.size() +
                                 p->geometry->derivedIndex.size(),
                             0);
    RrPropertyBegin(p);
    for (auto id : state.excludedValues) {
        const auto &value = state.values[size_t(id)];
        RrResetExcludedValue(p, value.domain, value.slot);
    }
    RigExecOpClearChanges(&state);
    const auto sample = [&](uint32_t d, uint32_t slot, std::string *key) {
        RrOpValue(p, d, slot, key);
    };
    // RIGEXEC_VERIFY_CHAIN_VERSIONS: a value keyed by a point content version
    // must tell the change its points' bytes tell; the first mismatch fails
    // the run below.
    const bool verifyChains = p->verifyChainVersions;
    if (verifyChains)
        s.chainContentKeys.resize(state.values.size());
    int64_t chainMismatch = -1;
    const auto verifyChain = [&](RigExecValueId id) {
        if (!verifyChains)
            return;
        const auto &value = state.values[size_t(id)];
        std::string content;
        if (!RrGeometryChainContentKey(p, RigExecWireSlotDomain(value.domain),
                                       value.slot, &content))
            return;
        auto &last = s.chainContentKeys[size_t(id)];
        if (!last.empty() && (last != content) != (value.changed != 0) &&
            chainMismatch < 0)
            chainMismatch = int64_t(id);
        last.swap(content);
    };
    // RIGEXEC_VERIFY_PACKET_VERSIONS: the same for a RevisionPacket's
    // envelope and weight-field versions.
    const bool verifyPackets = p->verifyPacketVersions;
    if (verifyPackets)
        s.packetContentKeys.resize(state.values.size());
    int64_t packetMismatch = -1;
    const auto verifyPacket = [&](RigExecValueId id) {
        if (!verifyPackets)
            return;
        const auto &value = state.values[size_t(id)];
        if (value.domain != uint32_t(RigExecWireSlotDomain::RevisionPacket))
            return;
        std::string content;
        if (!RrGeometryPacketContentKey(p, value.slot, &content))
            return;
        auto &last = s.packetContentKeys[size_t(id)];
        if (!last.empty() && (last != content) != (value.changed != 0) &&
            packetMismatch < 0)
            packetMismatch = int64_t(id);
        last.swap(content);
    };
    const auto publish = [&](RigExecValueId id) {
        // A fixed-size value compares in place; any other through its key.
        auto &value = state.values[size_t(id)];
        if (!RrPublishSmallValue(p, &value))
            RigExecOpPublishValue(&value, sample);
        if (value.changed)
            state.changedLeaves.push_back(id);
        verifyChain(id);
    };
    RrGeometryPublishChainInputs(p);
    // A slot-keyed leaf keeps the key an equal compare would keep until a
    // slot it reads is written; the run consumes the written slots, less
    // those whose keyed fields are where its readers were last keyed.
    auto &inputs = p->inputState;
    const bool full = first || force || p->slotLeafBegin.empty();
    RrInputsFilterWritten(&inputs, full);
    if (full) {
        for (const auto id : state.leaves)
            publish(id);
        s.slotLeafKeys = p->slotKeyedLeaves.size();
    } else {
        for (const auto id : p->otherLeaves)
            publish(id);
        auto &queue = s.leafQueue;
        queue.clear();
        for (const uint32_t slot : inputs.written)
            if (size_t(slot) + 1 < p->slotLeafBegin.size())
                queue.insert(
                    queue.end(), p->slotLeaves.begin() + p->slotLeafBegin[slot],
                    p->slotLeaves.begin() + p->slotLeafBegin[slot + 1]);
        std::sort(queue.begin(), queue.end());
        queue.erase(std::unique(queue.begin(), queue.end()), queue.end());
        const size_t others = state.changedLeaves.size();
        for (const auto id : queue)
            publish(id);
        std::inplace_merge(state.changedLeaves.begin(),
                           state.changedLeaves.begin() + others,
                           state.changedLeaves.end());
        s.slotLeafKeys = queue.size();
        if (p->verifySparseLeaves) {
            std::string scratch;
            for (const auto id : p->slotKeyedLeaves) {
                if (std::binary_search(queue.begin(), queue.end(), id))
                    continue;
                const auto &value = state.values[size_t(id)];
                scratch.clear();
                sample(value.domain, value.slot, &scratch);
                if (value.initialized && scratch == value.key)
                    continue;
                if (error)
                    *error = "sparse publication skipped leaf " +
                             std::to_string(id) + ", whose key moved";
                state.everRan = false;
                s.everRan = false;
                return false;
            }
        }
    }
    const bool verify = p->verifyConstantSources;
    const bool verifyVersions = p->verifyLeafVersions;
    // A keyed memo reads input slots and Open-time tables only
    // (_RrIndexSourceSlots), so one whose slots no call wrote since the last
    // run would rebuild to the same bytes: it is kept, as an equal compare
    // keeps it. The leaf-version check compares every memo it builds.
    const bool sparseSources =
        !first && !force && !verifyVersions &&
        p->slotSourceBegin.size() == inputs.slotHasValue.size() + 1;
    auto &sourceDirty = s.sourceDirty;
    sourceDirty.assign(p->opGraph.ops.size(), 0);
    auto &sparseVisits = s.sourceSparse;
    sparseVisits.clear();
    if (sparseSources)
        for (const uint32_t slot : inputs.written)
            if (size_t(slot) + 1 < p->slotSourceBegin.size())
                for (uint32_t k = p->slotSourceBegin[slot];
                     k < p->slotSourceBegin[slot + 1]; ++k) {
                    const uint32_t c = p->slotSourceOps[k];
                    if (!sourceDirty[c])
                        sparseVisits.push_back(c);
                    sourceDirty[c] = 1;
                }
    // A history tick keeps the slots written for the next full run, whose
    // ops outside the mask have not read them yet.
    if (!history) {
        for (const uint32_t slot : inputs.written)
            inputs.writtenFlag[slot] = 0;
        inputs.written.clear();
    }
    // A constant source memo is empty on every run, which an equal compare
    // reports unchanged. It is built on a first run; a later run visits only
    // the steps that can seed or change.
    if (verifyVersions)
        s.headContentKeys.resize(p->steps->size());
    int64_t moved = -1, disagreed = -1, kept = -1;
    s.sourceKeysBuilt = 0;
    const auto source = [&](uint32_t c) {
        // A history tick leaves an op outside its mask untouched, memo
        // included, so the next full run still sees what moved for it.
        if (s.historyTick && p->historyMask.size() == p->opGraph.ops.size() &&
            !p->historyMask[c])
            return;
        const auto i = p->opGraph.ops[c].originalIndex;
        const auto &step = (*p->steps)[i];
        bool seed = first || step.headAlwaysRuns, changed = false;
        auto &input = s.headMemoKeys[i];
        auto &scratch = s.opInputScratch[i];
        if (sparseSources && c < sourceDirty.size() && !sourceDirty[c] &&
            (c >= state.constantSource.size() || !state.constantSource[c])) {
            if (p->verifySourceKeys) {
                scratch.clear();
                _RrInputMemo(p, step, &scratch);
                if (scratch != input) {
                    ++s.sourceKeyMismatches;
                    if (kept < 0)
                        kept = int64_t(i);
                }
            }
        } else if (first || c >= state.constantSource.size() ||
                   !state.constantSource[c]) {
            scratch.clear();
            _RrInputMemo(p, step, &scratch);
            changed = input != scratch;
            input.swap(scratch);
            if (c >= state.constantSource.size() || !state.constantSource[c])
                ++s.sourceKeysBuilt;
            if (verifyVersions) {
                std::string content;
                _RrInputMemo(p, step, &content, true);
                if (!first && changed != (s.headContentKeys[i] != content) &&
                    disagreed < 0)
                    disagreed = int64_t(i);
                s.headContentKeys[i].swap(content);
            }
        } else if (verify) {
            scratch.clear();
            _RrInputMemo(p, step, &scratch);
            if (scratch != input && moved < 0)
                moved = int64_t(i);
        }
        if (seed)
            state.seeds.push_back(c);
        else if (changed)
            state.candidateOps.push_back(c);
    };
    if (first || verify || state.constantSource.size() != p->opGraph.ops.size())
        for (uint32_t c = 0; c < p->opGraph.ops.size(); ++c)
            source(c);
    else if (sparseSources && !p->verifySourceKeys) {
        // Of the visits below, only the written ones and those that run on
        // every Execute do anything: those, in the same order.
        sparseVisits.erase(
            std::remove_if(sparseVisits.begin(), sparseVisits.end(),
                           [&](uint32_t c) {
                               return c < state.constantSource.size() &&
                                      state.constantSource[c];
                           }),
            sparseVisits.end());
        sparseVisits.insert(sparseVisits.end(), s.sourceAlways.begin(),
                            s.sourceAlways.end());
        std::sort(sparseVisits.begin(), sparseVisits.end());
        sparseVisits.erase(
            std::unique(sparseVisits.begin(), sparseVisits.end()),
            sparseVisits.end());
        for (const uint32_t c : sparseVisits)
            source(c);
    } else
        for (const uint32_t c : state.sourceVisits)
            source(c);
    if (moved >= 0) {
        if (error)
            *error = "constant source memo of step " +
                     RrStepLabel(*p, size_t(moved)) + " changed";
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    if (disagreed >= 0) {
        if (error)
            *error = "source memo of step " +
                     RrStepLabel(*p, size_t(disagreed)) +
                     " moved otherwise than its array contents";
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    if (kept >= 0) {
        if (error)
            *error = "source memo of step " + RrStepLabel(*p, size_t(kept)) +
                     " moved while no slot it reads was written";
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    // A windowed op whose history ring moved runs: the ring is a leaf its body
    // reads. A ring rebuilt with the same packets did not move.
    for (size_t w = 0;
         w < p->windowedOps.size() && w < s.windowRingChanged.size(); ++w) {
        const uint32_t c = p->windowedOps[w].op;
        if (!s.windowRingChanged[w] || c >= p->opGraph.ops.size())
            continue;
        if (w < s.windowRingRead.size()) {
            if (RigExecWindowRingsEqual(s.windowRingRead[w], s.windowRings[w]))
                continue;
            s.windowRingRead[w] = s.windowRings[w];
        }
        if (w < s.windowRingSerial.size())
            ++s.windowRingSerial[w];
        const auto at =
            std::lower_bound(state.seeds.begin(), state.seeds.end(), c);
        if (at == state.seeds.end() || *at != c)
            state.seeds.insert(at, c);
    }
    std::fill(s.windowRingChanged.begin(), s.windowRingChanged.end(), char(0));
    if (p->stageInputsWritten) {
        p->stageInputsWritten = false;
        for (uint32_t c = 0; c < p->opGraph.ops.size(); ++c) {
            if (!RrStageInputSeeds(*p, p->opGraph.ops[c].originalIndex))
                continue;
            const auto at =
                std::lower_bound(state.seeds.begin(), state.seeds.end(), c);
            if (at == state.seeds.end() || *at != c)
                state.seeds.insert(at, c);
        }
        RrClearStageInputSeeds(p);
    }
    RigExecOpCallbacks callbacks;
    if (s.historyTick && p->historyMask.size() == p->opGraph.ops.size())
        callbacks.active = &p->historyMask;
    callbacks.changed = [&](RigExecValueId id) {
        return state.values[size_t(id)].changed != 0;
    };
    callbacks.inputChanged = [&](uint32_t c, RigExecValueId id) {
        const auto &v = state.values[size_t(id)];
        const auto &step = (*p->steps)[p->opGraph.ops[c].originalIndex];
        return v.changed &&
               (v.domain != uint32_t(RigExecWireSlotDomain::PropertyResult) ||
                !_RrShadowed(s, step, v.slot));
    };
    callbacks.inputsChanged = [&](uint32_t c) {
        const auto i = p->opGraph.ops[c].originalIndex;
        const auto &step = (*p->steps)[i];
        auto &input = state.inputKeys[c];
        auto &scratch = state.inputScratch[c];
        scratch.clear();
        auto &covered = state.coveredPropertyInputs[c];
        covered.clear();
        auto &coveredTyped = state.coveredTypedInputs[c];
        coveredTyped.clear();
        size_t propertyChain = 0, propertyPart = 0;
        const bool propertyStep =
            RrPropertyPartOf(p, step, &propertyChain, &propertyPart);
        const bool scalarConsumer = propertyStep ||
                                    RrAvarSlotOf(p->inputState, step) >= 0 ||
                                    RrComposeStep(p->inputState, step);
        const bool exact = RrEffectiveInputMemo(
            p, i, &scratch, &covered, scalarConsumer ? &coveredTyped : nullptr);
        std::sort(covered.begin(), covered.end());
        std::sort(coveredTyped.begin(), coveredTyped.end());
        const bool providerOp = RrProviderOpOf(p, step) >= 0;
        using Producer = eval::spaces::ProviderProducer;
        Producer answerPart = Producer::Operation;
        size_t answerRow = 0;
        const int64_t answer = RrProviderAnswerOf(p, step);
        const bool answers =
            answer >= 0 && RrProviderProducers(p).Of(uint64_t(answer),
                                                     &answerPart, &answerRow);
        for (auto id : p->opGraph.ops[c].descriptor.reads) {
            const auto &value = state.values[size_t(id)];
            if (exact && RrRefreshOf(p, step) >= 0 &&
                value.domain == uint32_t(RigExecWireSlotDomain::SpaceLeaf))
                continue;
            const bool incoming =
                propertyStep && propertyPart > 1 &&
                value.domain ==
                    uint32_t(RigExecWireSlotDomain::PropertyResult) &&
                value.slot ==
                    uint32_t(
                        p->file->propertyChains[propertyChain].versionBase) +
                        uint32_t(propertyPart - 1);
            if (exact && !incoming &&
                std::binary_search(coveredTyped.begin(), coveredTyped.end(),
                                   std::make_pair(value.domain, value.slot)))
                continue;
            if (exact &&
                ((answers && answerPart == Producer::Operation) ||
                 providerOp) &&
                value.domain == uint32_t(RigExecWireSlotDomain::SpaceValue))
                continue;
            if (exact && answers && answerPart == Producer::Sampled &&
                value.domain == uint32_t(RigExecWireSlotDomain::SpaceLeaf))
                continue;
            if (!incoming &&
                value.domain ==
                    uint32_t(RigExecWireSlotDomain::PropertyResult) &&
                (std::binary_search(covered.begin(), covered.end(),
                                    value.slot) ||
                 _RrShadowed(s, step, value.slot)))
                continue;
            RigExecOpKeyAppend(&scratch, id);
            RigExecOpKeyAppend(&scratch, value.revision);
        }
        const bool changed = !exact || input != scratch;
        input.swap(scratch);
        return changed;
    };
    // Bodies may run on workers (SetTaskDispatch): each writes only its own
    // op's outputs, published values and failure slot. The trace, the
    // cluster count, the error and the version checks are the owner's,
    // after the join, on one path for serial and parallel.
    if (s.opFailed.size() != p->opGraph.ops.size()) {
        s.opErrors.assign(p->opGraph.ops.size(), std::string());
        s.opFailed.assign(p->opGraph.ops.size(), 0);
    }
    const std::string callerError = error ? *error : std::string();
    const auto publishOp = [&](uint32_t c) {
        const auto i = p->opGraph.ops[c].originalIndex;
        const RigExecOpValueState *done = nullptr;
        // A windowed op's values also key by its ring (windowHistory.h).
        const int32_t window =
            i < p->windowOfStep.size() ? p->windowOfStep[i] : -1;
        const auto windowedSample = [&](uint32_t d, uint32_t slot,
                                        std::string *key) {
            sample(d, slot, key);
            if (window >= 0 && size_t(window) < s.windowRingSerial.size())
                RigExecOpKeyAppend(key, s.windowRingSerial[size_t(window)]);
        };
        for (auto id : p->opGraph.ops[c].descriptor.writes) {
            auto &v = state.values[size_t(id)];
            if (done && v.slot == done->slot &&
                v.domain == uint32_t(RigExecWireSlotDomain::ChainDirty))
                RigExecOpPublishValue(
                    &v, [&](uint32_t, uint32_t, std::string *key) {
                        key->append(done->key);
                    });
            else if (!RrPublishSmallValue(p, &v)) {
                if (window >= 0)
                    RigExecOpPublishValue(&v, windowedSample);
                else
                    RigExecOpPublishValue(&v, sample);
            }
            if (v.domain == uint32_t(RigExecWireSlotDomain::RevisionDone))
                done = &v;
            if (v.domain == uint32_t(RigExecWireSlotDomain::PropertyResult))
                s.propertyVersionChanged[v.slot] = v.changed;
            if (v.domain == uint32_t(RigExecWireSlotDomain::WeightField))
                s.weightFieldChanged[v.slot] = v.changed;
        }
    };
    callbacks.run = [&](uint32_t c) {
        const auto i = p->opGraph.ops[c].originalIndex;
        auto &bodyError = s.opErrors[c];
        bodyError = callerError;
        const bool ran = RrRunOpBody(p, i, &bodyError);
        s.opFailed[c] = ran ? 0 : 1;
        if (!ran)
            return false;
        publishOp(c);
        return true;
    };
    callbacks.runBatch = [&](const uint32_t *ops, size_t count) {
        size_t steps[eval::kOpBatchStepNodes];
        if (count > eval::kOpBatchStepNodes)
            return false;
        for (size_t k = 0; k < count; ++k)
            steps[k] = p->opGraph.ops[ops[k]].originalIndex;
        if (!RrRunOpBatch(p, steps, count))
            return false;
        for (size_t k = 0; k < count; ++k) {
            s.opErrors[ops[k]] = callerError;
            s.opFailed[ops[k]] = 0;
            publishOp(ops[k]);
        }
        return true;
    };
    callbacks.skip = [&](uint32_t c) {
        const auto i = p->opGraph.ops[c].originalIndex;
        eval::SkipScheduledStep(s.stepOutputs[i], [&] {
            if (_RrIsChainStep((*p->steps)[i].kind))
                RrSkipChainStep(p, i);
            if ((*p->steps)[i].kind == RigExecWireStepKind::OpChainHead ||
                (*p->steps)[i].kind == RigExecWireStepKind::OpNode ||
                (*p->steps)[i].kind == RigExecWireStepKind::OpChainTail)
                RrRunOpChainPrologue(p, i, true, nullptr);
        });
    };
    callbacks.skipEffects = &state.skipEffects;
    if (s.dispatch && s.wait) {
        callbacks.dispatch = [&](std::function<void()> task) {
            s.dispatch(std::move(task));
        };
        callbacks.wait = [&] { s.wait(); };
    }
    std::string graphError;
    s.rangeDispatch = callbacks.dispatch ? &s.dispatch : nullptr;
    const bool ok = RigExecExecuteOpGraph(
        p->opGraph, state.changedLeaves, state.seeds, force, callbacks,
        &s.opExecution, &graphError, &s.opWorkspace, &state.candidateOps);
    s.rangeDispatch = nullptr;
    // The ops that ran, by op index, in completion order: completion numbers
    // every candidate (pending) once from 1, a cluster's members
    // consecutively, and a serial run's bodies in the order they ran.
    auto &trace = s.runTrace;
    {
        const auto &ran = s.opExecution.ran;
        const auto &completion = s.opExecution.completion;
        const auto &pending = s.opWorkspace.pending;
        trace.assign(pending.size(), -1);
        for (const uint32_t c : pending)
            if (c < ran.size() && ran[c] && c < completion.size() &&
                completion[c] >= 1 && completion[c] <= pending.size())
                trace[size_t(completion[c] - 1)] = int32_t(c);
        trace.erase(std::remove(trace.begin(), trace.end(), int32_t(-1)),
                    trace.end());
    }
    // A cluster's ran ops are consecutive in that order, so counting changes
    // of cluster counts the distinct clusters. The version checks follow it
    // too, so a serial run reports the first mismatch it reported while
    // running. A failed body published nothing; the failure reported is the
    // lowest failed op (RigExecOpExecution::firstFailed).
    size_t closedClusters = 0;
    uint32_t lastCluster = UINT32_MAX;
    const int64_t failedOp = s.opExecution.firstFailed < s.opFailed.size()
                                 ? int64_t(s.opExecution.firstFailed)
                                 : -1;
    for (const int32_t entry : trace) {
        const uint32_t c = uint32_t(entry);
        if (p->opGraph.opClusters[c] != lastCluster) {
            lastCluster = p->opGraph.opClusters[c];
            ++closedClusters;
        }
        if (s.opFailed[c])
            continue;
        for (auto id : p->opGraph.ops[c].descriptor.writes) {
            verifyChain(id);
            verifyPacket(id);
        }
    }
    RigExecOpGatherChanges(&state, p->opGraph, s.opExecution.ran);
    RrFoldHeldSteps(p);
    if (!ok) {
        if (error) {
            if (failedOp >= 0)
                *error = s.opErrors[size_t(failedOp)];
            if (error->empty())
                *error = graphError;
        }
        s.failureLines.clear();
        if (failedOp >= 0 && !s.opErrors[size_t(failedOp)].empty())
            s.failureLines.push_back(s.opErrors[size_t(failedOp)]);
        else if (!graphError.empty())
            s.failureLines.push_back(graphError);
        for (const int32_t entry : trace)
            if (s.opFailed[size_t(entry)]) {
                s.opFailed[size_t(entry)] = 0;
                s.opErrors[size_t(entry)].clear();
            }
        trace.clear();
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    for (auto &entry : trace)
        entry = int32_t(p->opGraph.ops[size_t(entry)].originalIndex);
    if (chainMismatch >= 0) {
        if (error)
            *error = "value " + std::to_string(chainMismatch) +
                     ": its point content version and its points' bytes "
                     "disagree on a change";
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    if (packetMismatch >= 0) {
        if (error)
            *error = "value " + std::to_string(packetMismatch) +
                     ": its packet's array content versions and their bytes "
                     "disagree on a change";
        state.everRan = false;
        s.everRan = false;
        return false;
    }
    s.lastClosedClusters = closedClusters;
    if (history) {
        // A history program runs nothing but ticks (RigExecRuntimeReader::
        // _history): each one is its run, so the next compares with it.
        RrPropertyPublish(p);
        state.everRan = true;
        s.everRan = true;
        std::fill(s.changedSinceRun.begin(), s.changedSinceRun.end(), char(0));
        s.anyChangedSinceRun = false;
        return true;
    }
    RrPropertyPublish(p);
    // Refusal finishes preparation but owes a full pass on the next Execute.
    if (!p->requiredStageFramesAdmission.admitted) {
        state.everRan = true;
        p->requiredStageFramesFullOwed = true;
        return true;
    }
    p->requiredStageFramesFullOwed = false;
    state.everRan = true;
    s.everRan = true;
    s.animatedTouched = false;
    std::fill(s.changedSinceRun.begin(), s.changedSinceRun.end(), char(0));
    s.anyChangedSinceRun = false;
    return true;
}

bool
RrRunSteps(RrProgram *p, bool force, std::string *error)
{
    return RrExecuteOpGraph(p, force, error);
}

} // namespace rigExec
