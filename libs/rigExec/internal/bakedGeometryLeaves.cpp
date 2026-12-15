#include "rigExecSchema/schemaNames.h"
#include "rigExecScene/geometryProgram.h"
#include "rigExecMath/blendLayoutKernel.h"
#include "rigExecMath/blendRangeKernel.h"
#include "rigExec/internal/weightField.h"
#include "rigExec/internal/gpuCloth.h"
#include "rigExec/internal/bakedOpValues.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/bakedSlotDomains.h"
#include "rigExec/api/sceneDispatch.h"
#include "rigExec/internal/bakedSchedule.h"
#include "rigExec/internal/bakedGeometryShared.h"

#include "rigExec/internal/frameExtraction.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/moverRegistry.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/internal/pathText.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/api/types.h"
#include "rigExecRigTypes/rigTypes.h"
#include "frameExtraction.h"
#include "moverGraph.h"
#include "parallel.h"
#include "pathText.h"
#include "rigExecEvalCore/chain.h"
#include "rigExecEvalCore/envelope.h"
#include "rigExecEvalCore/gate.h"
#include "rigExecEvalCore/skin.h"

#include "rigExec/api/gfDualQuat.h"
#include "rigExecMath/realConvert.h"
#include "rigExecMath/skinAcceptance.h"
#include "rigExecMath/envelope.h"
#include "rigExecMath/geometryKernels.h"
#include "rigExecMath/latticeKernel.h"
#include "rigExecMath/pointRanges.h"
#include "rigExecMath/simdKernels.h"
#include "rigExecRigTypes/rigTypes.h"

#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/tf/diagnostic.h"
#include "pxr/base/tf/getenv.h"
#include "pxr/base/work/loops.h"
#include "pxr/base/tf/staticTokens.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/attributeQuery.h"
#include "pxr/usd/usd/stage.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rigExec {

void
RigExecBakedBindPathLeaves(const UsdStageRefPtr &stage,
                           RigExecBakedPathLeaves *leaves)
{
    const size_t n = leaves->decl.keys.size();
    leaves->attributes.assign(n, UsdAttribute());
    leaves->hops.assign(n, std::vector<SdfPath>());
    leaves->varying.assign(n, 0);
    leaves->values.clear();
    leaves->values.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        const RigExecRevisionLeafKey &key = leaves->decl.keys[k];
        if (stage && key.path.IsPropertyPath()) {
            leaves->attributes[k] = stage->GetAttributeAtPath(key.path);
        }
        bool varying = false;
        RigExecRevisionLeafHops(key, leaves->attributes[k], &leaves->hops[k],
                                &varying);
        leaves->varying[k] = varying ? 1 : 0;
        leaves->values.push_back(key.fallback);
    }
    leaves->compiledRig.assign(n, 0);
    leaves->overrideReached.assign(n, 0);
    for (size_t role = 0; role < leaves->decl.roles.size(); ++role) {
        const int k = leaves->decl.roles[role];
        if (k >= 0 && size_t(k) < n &&
            RigExecRevisionLeafRoleIsTopology(RigExecRevisionLeafRole(role))) {
            leaves->compiledRig[size_t(k)] = 1;
        }
    }
    leaves->changed.assign(n, 0);
    leaves->mustSample.assign(n, 0);
    leaves->sampled = false;
    RigExecBakedResetPathLeafVersions(leaves);
}

namespace {
/// The test capture (RigExecBakedProgramTesting::CapturePointReads): the
/// binding's answer for \p binding as its reader took it this run.
void
CapturePointRead(RigExecBakedProgramImpl *program,
                 const RigExecBakedPointsBinding &binding,
                 const GfVec3f *points, size_t count, bool answered)
{
    RigExecBakedProgramImpl &B = *program;
    if (!B.capturePointReads || binding.id < 0 ||
        size_t(binding.id) >= B.pointCaptures.size()) {
        return;
    }
    RigExecBakedPointCapture &capture = B.pointCaptures[size_t(binding.id)];
    capture.read = true;
    capture.bindingAnswered = answered;
    capture.bound =
        answered ? VtVec3fArray(points, points + count) : VtVec3fArray();
}

/// \p rev's packet when its weight object is measured against the points
/// entering it: its weight field's weights as a dense packet. False when
/// the field holds none.
bool
BuildCurrentPhasePacket(const RigExecBakedProgramImpl &B,
                        RigExecBakedProgramImpl::GeomRevision *rev)
{
    if (!rev->weightCurrentPhase || rev->weightObject < 0)
        return true;
    const auto &weightField = B.weightFields[size_t(rev->weightField)];
    if (!weightField.ok)
        return false;
    RigExecWeightPacket &packet = rev->currentPhasePacket;
    packet.representation = RigExecBakedGeometryTokens->denseRepresentation;
    packet.rangePolicy = B.weightObjects[size_t(rev->weightObject)].rangePolicy;
    packet.values = weightField.values;
    packet.indices.clear();
    packet.defaultWeight = 0.0f;
    packet.valid = true;
    return true;
}

/// \p rev's weight display: its valid packet resolved over the \p count
/// points it weighs (one when it weighs the operation). Kept while the
/// shared packet it reads holds its revision when \p cached.
void
PublishRevisionWeights(const RigExecBakedProgramImpl &B,
                       RigExecBakedProgramImpl::GeomRevision *rev, size_t count,
                       bool cached)
{
    rev->weightFieldPublished = false;
    if (rev->weightObject < 0 || !B.publishWeightFields)
        return;
    const RigExecWeightPacket &packet =
        rev->weightCurrentPhase ? rev->currentPhasePacket
                                : B.weightPackets[size_t(rev->weightObject)];
    if (!packet.valid)
        return;
    const size_t logicalCount = rev->weightOperationDomain ? size_t(1) : count;
    const bool shared =
        cached && !rev->weightCurrentPhase && rev->weightPacketValue >= 0 &&
        size_t(rev->weightPacketValue) < B.opAdapter.values.size();
    const uint64_t packetRevision =
        shared ? B.opAdapter.values[size_t(rev->weightPacketValue)].revision
               : 0;
    if (!shared || !rev->weightValuesHeld ||
        rev->weightValuesPacketRevision != packetRevision ||
        rev->weightValuesCount != logicalCount) {
        std::vector<float> &resolved = rev->resolveScratch;
        if (!packet.ResolveAll(logicalCount, &resolved)) {
            resolved.assign(logicalCount, 0.0f);
            for (size_t i = 0; i < logicalCount; ++i) {
                const float w = packet.Resolve(i, logicalCount);
                resolved[i] = w < 0.0f ? 0.0f : w;
            }
        }
        RigExecBakedNoteFloats(&rev->publishedWeightValues, &resolved,
                               &rev->weightValuesVersion);
        rev->weightValuesHeld = shared;
        rev->weightValuesPacketRevision = packetRevision;
        rev->weightValuesCount = logicalCount;
    }
    rev->weightFieldPublished = true;
}

// No run has read the key since its versions restarted.
constexpr uint64_t kPathLeafUnread = std::numeric_limits<uint64_t>::max();
} // namespace

void
RigExecBakedResetPathLeafVersions(RigExecBakedPathLeaves *leaves)
{
    const size_t n = leaves->values.size();
    leaves->versions.assign(n, 0);
    leaves->observed.assign(n, VtValue());
    leaves->observedVersions.assign(n, 0);
    leaves->observedRuns.assign(n, kPathLeafUnread);
}

bool
RigExecBakedSetPathLeaf(RigExecBakedPathLeaves *leaves, size_t k, VtValue value,
                        uint64_t run)
{
    if (k >= leaves->values.size()) {
        return false;
    }
    const bool changed = !RigExecBakedHeadValueSame(value, leaves->values[k]);
    // RigExecBakedResetPathLeafVersions sizes the four tables together;
    // unsized, every key over them is inexact (InputKey), so a version not
    // kept here can never pass for an unchanged one.
    if (k < leaves->versions.size() && k < leaves->observed.size() &&
        k < leaves->observedVersions.size() &&
        k < leaves->observedRuns.size()) {
        // The first write since a run read the key: what it held is what
        // that run saw.
        if (leaves->observedRuns[k] != run) {
            leaves->observed[k] = leaves->values[k];
            leaves->observedVersions[k] = leaves->versions[k];
            leaves->observedRuns[k] = run;
        }
        // At the observed version the held value has the observed bytes.
        const bool moved =
            leaves->versions[k] == leaves->observedVersions[k]
                ? changed
                : !RigExecBakedHeadValueSame(value, leaves->observed[k]);
        leaves->versions[k] = leaves->observedVersions[k] + (moved ? 1 : 0);
    }
    leaves->values[k] = std::move(value);
    return changed;
}

bool
RigExecBakedHasExternalInputRoute(const RigExecBakedProgramImpl &B,
                                  const SdfPath &path)
{
    const auto hasRoute = [&](const auto &revision) {
        if (revision.op != RigExecRevisionOp::External)
            return false;
        const auto &binding = revision.binding;
        const auto &leaves = revision.leaves;
        for (size_t i = 0; i < binding.externalInputs.size(); ++i) {
            const auto &key = binding.externalInputs[i];
            using Flavour = RigExecRevisionLeafFlavour;
            if (key.time != RigExecRevisionLeafTime::AtTime ||
                (key.flavour != Flavour::Resolved &&
                 key.flavour != Flavour::ResolvedOnly &&
                 key.flavour != Flavour::OverlayThenRaw))
                continue;
            if (key.path == path)
                return true;
            if (leaves.decl.externalBegin < 0)
                continue;
            const size_t slot = size_t(leaves.decl.externalBegin) + i;
            if (slot < leaves.hops.size() &&
                std::find(leaves.hops[slot].begin(), leaves.hops[slot].end(),
                          path) != leaves.hops[slot].end())
                return true;
        }
        return false;
    };
    for (const auto &chain : B.chains) {
        for (const auto &revision : chain.revisions)
            if (hasRoute(revision))
                return true;
        for (const auto &derived : chain.derived)
            if (hasRoute(derived.revision))
                return true;
    }
    return false;
}

bool
RigExecBakedStoreRevisionEnabled(RigExecBakedProgramImpl &B, uint32_t id,
                                 bool enabled, std::string *error)
{
    if (id >= B.revisionIndex.size()) {
        if (error)
            *error = "op nodes: revision " + std::to_string(id) +
                     " is not in the program";
        return false;
    }
    const auto &[chain, r] = B.revisionIndex[id];
    RigExecBakedProgramImpl::GeomChain &c = B.chains[size_t(chain)];
    RigExecBakedProgramImpl::GeomRevision &revision = c.revisions[size_t(r)];
    revision.parameters.enabled = enabled;
    revision.status =
        RigExecStatusForParameters(revision.parameters, std::string());
    revision.weightFieldPublished = false;
    if (BuildCurrentPhasePacket(B, &revision) && !c.groupBounds.empty())
        PublishRevisionWeights(B, &revision, size_t(c.groupBounds.back()),
                               true);
    return true;
}

void
RigExecBakedPublishMeasuredWeight(RigExecBakedProgramImpl *program,
                                  uint32_t id,
                                  const std::vector<float> &weights)
{
    RigExecBakedProgramImpl &B = *program;
    const auto &[chain, r] = B.revisionIndex[id];
    RigExecBakedProgramImpl::GeomRevision &revision =
        B.chains[size_t(chain)].revisions[size_t(r)];
    auto &field = B.weightFields[size_t(revision.weightField)];
    field.values = weights;
    field.count = weights.size();
    field.ok = true;
    field.error.clear();
    if (BuildCurrentPhasePacket(B, &revision))
        PublishRevisionWeights(B, &revision, weights.size(), true);
}

namespace {
bool gPoisonReleasedGathers = false;
} // namespace

void
RigExecBakedProgramTesting::SetPoisonReleasedGathers(bool on)
{
    gPoisonReleasedGathers = on;
}

RigExecBakedPointsBinding::~RigExecBakedPointsBinding()
{
    if (gPoisonReleasedGathers)
        std::fill(gather.begin(), gather.end(),
                  GfVec3f(std::numeric_limits<float>::quiet_NaN()));
}

bool
RigExecBakedRevisionLeaf(const RigExecBakedProgramImpl &B, uint32_t id,
                         bool *enabled, float *weight, bool *radial,
                         std::string *error)
{
    if (id >= B.revisionIndex.size()) {
        if (error)
            *error = "op nodes: revision " + std::to_string(id) +
                     " is not in the program";
        return false;
    }
    const auto &[chain, r] = B.revisionIndex[id];
    const RigExecBakedPathLeaves &leaves =
        B.chains[size_t(chain)].revisions[size_t(r)].leaves;
    using Role = RigExecRevisionLeafRole;
    const int on = leaves.decl.Role(Role::Enabled);
    const int w = leaves.decl.Role(Role::DefaultWeight);
    const VtValue a = on >= 0
                          ? RigExecBakedResolvePathLeaf(B, leaves, size_t(on))
                          : VtValue();
    const VtValue b =
        w >= 0 ? RigExecBakedResolvePathLeaf(B, leaves, size_t(w)) : VtValue();
    *enabled = a.IsHolding<bool>() ? a.UncheckedGet<bool>() : true;
    *weight = b.IsHolding<float>() ? b.UncheckedGet<float>() : 1.0f;
    const int blend = leaves.decl.Role(Role::WeightBlend);
    const VtValue c =
        blend >= 0 ? RigExecBakedResolvePathLeaf(B, leaves, size_t(blend))
                   : VtValue();
    *radial = c.IsHolding<TfToken>() &&
              c.UncheckedGet<TfToken>() == RigExecBakedGeometryTokens->radial;
    return true;
}

namespace {

/// The dense points a blend sample's lookup lent this frame, which the
/// bake stores as the sample's static points.
void
KeepSamplePoints(RigExecBakedProgramImpl::GeomBlendChannel::Sample *sample,
                 const GfVec3f *points, size_t count)
{
    std::vector<GfVec3f> &kept = sample->lastPoints;
    if (kept.size() == count &&
        (!count || !std::memcmp(kept.data(), points, count * sizeof(GfVec3f))))
        return;
    kept.assign(points, points + count);
}

} // namespace

bool
RigExecBakedLookUpRevision(RigExecBakedProgramImpl &B, uint32_t index,
                           const eval::OpLookup &lookup,
                           const RigExecTypeDesc &type, void *value,
                           std::vector<std::string> *lines, std::string *error)
{
    using Read = eval::OpRevisionRead;
    using Role = RigExecRevisionLeafRole;
    const auto fail = [&]() {
        if (error)
            *error = "op nodes: revision " + std::to_string(lookup.object) +
                     " has no input " + std::to_string(lookup.read) +
                     " of the looked-up type";
        return false;
    };
    if (lookup.object >= B.revisionIndex.size() ||
        index >= B.revisionLeafHold.size())
        return fail();
    const auto &[chain, r] = B.revisionIndex[lookup.object];
    const RigExecBakedProgramImpl::GeomChain &c = B.chains[size_t(chain)];
    const RigExecBakedPathLeaves &leaves = c.revisions[size_t(r)].leaves;
    const auto leaf = [&](int k) {
        return k >= 0 ? RigExecBakedResolvePathLeaf(B, leaves, size_t(k))
                      : VtValue();
    };
    const auto put = [&](const auto &v) {
        if (!type.triviallyCopyable || type.size != sizeof(v))
            return fail();
        std::memcpy(value, &v, sizeof(v));
        return true;
    };
    const auto lend = [&](const void *data, size_t count) {
        if (!type.borrow)
            return fail();
        type.borrow(value, data, count);
        return true;
    };
    const auto scalar = [&](int offset, auto fallback) {
        const int begin = leaves.decl.scalarBegin;
        const VtValue v = begin >= 0 ? leaf(begin + offset) : VtValue();
        using T = decltype(fallback);
        return v.IsHolding<T>() ? v.UncheckedGet<T>() : fallback;
    };
    const auto token = [&](Role role, const char *fallback) {
        const VtValue v = leaf(leaves.decl.Role(role));
        if (!v.IsHolding<TfToken>())
            return std::string(fallback);
        const TfToken &held = v.UncheckedGet<TfToken>();
        return held.IsEmpty() ? std::string() : std::string(held.GetText());
    };
    if (lookup.source == uint8_t(eval::OpLookupSource::ExternalInput)) {
        if (lookup.part < 0 || size_t(lookup.part) >= leaves.decl.keys.size())
            return fail();
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(lookup.part);
        const auto array = [&](auto *none) {
            using A = std::remove_pointer_t<decltype(none)>;
            if (!held.IsHolding<A>())
                return fail();
            const A &a = held.UncheckedGet<A>();
            return lend(a.cdata(), a.size());
        };
        using K = eval::OpExternalKind;
        switch (eval::OpExternalKindOf(type)) {
        case K::Bool:
            return held.IsHolding<bool>()
                       ? put(uint8_t(held.UncheckedGet<bool>() ? 1 : 0))
                       : fail();
        case K::Int:
            return held.IsHolding<int>()
                       ? put(int32_t(held.UncheckedGet<int>()))
                       : fail();
        case K::Float:
            if (held.IsHolding<double>())
                return put(float(held.UncheckedGet<double>()));
            return held.IsHolding<float>() ? put(held.UncheckedGet<float>())
                                           : fail();
        case K::Double:
            return held.IsHolding<double>() ? put(held.UncheckedGet<double>())
                                            : fail();
        case K::Vec3f:
            return held.IsHolding<GfVec3f>() ? put(held.UncheckedGet<GfVec3f>())
                                             : fail();
        case K::Mat4d:
            return held.IsHolding<GfMatrix4d>()
                       ? put(held.UncheckedGet<GfMatrix4d>())
                       : fail();
        case K::IntArray:
            return array(static_cast<VtIntArray *>(nullptr));
        case K::FloatArray:
            if (held.IsHolding<VtDoubleArray>()) {
                const VtDoubleArray &authored =
                    held.UncheckedGet<VtDoubleArray>();
                VtFloatArray narrowed(authored.size());
                for (size_t i = 0; i < authored.size(); ++i)
                    narrowed[i] = float(authored[i]);
                held = VtValue(std::move(narrowed));
            }
            return array(static_cast<VtFloatArray *>(nullptr));
        case K::DoubleArray:
            return array(static_cast<VtDoubleArray *>(nullptr));
        case K::Vec2fArray:
            return array(static_cast<VtVec2fArray *>(nullptr));
        case K::Vec3fArray: {
            const RigExecRevisionLeafKey &key =
                leaves.decl.keys[size_t(lookup.part)];
            if (key.time == RigExecRevisionLeafTime::AtTime &&
                (key.flavour == RigExecRevisionLeafFlavour::Resolved ||
                 key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly ||
                 key.flavour == RigExecRevisionLeafFlavour::OverlayThenRaw))
                // A phased read takes the version it is bound to first.
                for (const RigExecBakedPointsBinding &binding :
                     c.revisions[size_t(r)].pointBindings) {
                    if (binding.input != key.path)
                        continue;
                    const GfVec3f *points = nullptr;
                    size_t count = 0;
                    const bool answered =
                        RigExecBakedResolvePoints(B, binding, &points, &count);
                    CapturePointRead(&B, binding, points, count, answered);
                    if (answered)
                        return lend(points, count);
                    if (binding.diagnoseMiss && lines)
                        lines->push_back(binding.missDiagnostic);
                    break;
                }
            return array(static_cast<VtVec3fArray *>(nullptr));
        }
        case K::None:
            break;
        }
        return fail();
    }
    switch (Read(lookup.read)) {
    case Read::RestPoints:
    case Read::MushSmoothWeights: {
        const bool points = Read(lookup.read) == Read::RestPoints;
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(
            leaves.decl.Role(points ? Role::RestPoints : Role::SmoothWeights));
        if (points) {
            if (!held.IsHolding<VtVec3fArray>())
                held = VtValue(VtVec3fArray());
            const VtVec3fArray &a = held.UncheckedGet<VtVec3fArray>();
            return lend(a.cdata(), a.size());
        }
        if (!held.IsHolding<VtFloatArray>())
            held = VtValue(VtFloatArray());
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::ChainBase:
        return lend(c.lastBase.cdata(), c.lastBase.size());
    case Read::BlendChannelWeight: {
        const auto &channels = c.revisions[size_t(r)].blendChannels;
        if (lookup.part < 0 || size_t(lookup.part) >= channels.size())
            return fail();
        const RigExecBakedProgramImpl::GeomBlendChannel &channel =
            channels[size_t(lookup.part)];
        const VtValue held = leaf(channel.weightHeldLeaf);
        float weight = 0.0f;
        if (channel.poseWeight >= 0 &&
            !(held.IsHolding<bool>() && held.UncheckedGet<bool>())) {
            weight = B.poseWeights[size_t(channel.poseWeight)];
        } else {
            const VtValue v = leaf(channel.weightLeaf);
            if (v.IsHolding<float>())
                weight = v.UncheckedGet<float>();
        }
        return put(weight);
    }
    case Read::BlendSampleActivation:
    case Read::BlendSamplePoints:
    case Read::BlendSampleOffsets:
    case Read::BlendSampleIndices: {
        RigExecBakedProgramImpl::GeomBlendChannel::Sample *sample = nullptr;
        int k = lookup.part;
        for (auto &channel :
             B.chains[size_t(chain)].revisions[size_t(r)].blendChannels) {
            if (k >= 0 && size_t(k) < channel.samples.size()) {
                sample = &channel.samples[size_t(k)];
                break;
            }
            k -= int(channel.samples.size());
        }
        if (!sample)
            return fail();
        if (Read(lookup.read) == Read::BlendSampleActivation) {
            const VtValue v = leaf(sample->activationLeaf);
            return put(v.IsHolding<float>()
                           ? v.UncheckedGet<float>()
                           : RigExecBlendSampleData().activation);
        }
        if (Read(lookup.read) == Read::BlendSamplePoints &&
            sample->pointBinding.id >= 0) {
            // A phased sample reads the version it is bound to, and the
            // resolved input when that chain read no base.
            const GfVec3f *points = nullptr;
            size_t count = 0;
            const bool answered = RigExecBakedResolvePoints(
                B, sample->pointBinding, &points, &count);
            CapturePointRead(&B, sample->pointBinding, points, count, answered);
            if (answered) {
                KeepSamplePoints(sample, points, count);
                return lend(points, count);
            }
        }
        VtValue &held = B.revisionLeafHold[index];
        if (Read(lookup.read) == Read::BlendSampleIndices) {
            held = leaf(sample->indicesLeaf);
            if (!held.IsHolding<VtIntArray>())
                held = VtValue(VtIntArray());
            const VtIntArray &a = held.UncheckedGet<VtIntArray>();
            return lend(a.cdata(), a.size());
        }
        held = leaf(Read(lookup.read) == Read::BlendSamplePoints
                        ? sample->pointsLeaf
                        : sample->offsetsLeaf);
        if (!held.IsHolding<VtVec3fArray>())
            held = VtValue(VtVec3fArray());
        const VtVec3fArray &a = held.UncheckedGet<VtVec3fArray>();
        if (Read(lookup.read) == Read::BlendSamplePoints)
            KeepSamplePoints(sample, a.cdata(), a.size());
        return lend(a.cdata(), a.size());
    }
    case Read::SkinWeights: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::JointWeights));
        if (!held.IsHolding<VtFloatArray>())
            held = VtValue(VtFloatArray());
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::SkinIndices: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::JointIndices));
        if (!held.IsHolding<VtIntArray>())
            held = VtValue(VtIntArray());
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::SkinElementSize: {
        const VtValue v = leaf(leaves.decl.Role(Role::ElementSize));
        return put(int32_t(v.IsHolding<int>() ? v.UncheckedGet<int>() : 1));
    }
    case Read::SkinMethod: {
        const std::string method = token(Role::SkinningMethod, "classicLinear");
        return put(int32_t(method == "classicLinear"    ? 0
                           : method == "dualQuaternion" ? 1
                                                        : -1));
    }
    case Read::LatticeRestCage:
    case Read::LatticeLiveCage: {
        const int k = leaves.decl.Role(
            Read(lookup.read) == Read::LatticeRestCage ? Role::RestCage
                                                       : Role::LiveCage);
        if (Read(lookup.read) == Read::LatticeLiveCage && k >= 0 &&
            leaves.decl.keys[size_t(k)].flavour ==
                RigExecRevisionLeafFlavour::OverlayThenRaw) {
            // A phased read takes the version it is bound to first.
            for (const RigExecBakedPointsBinding &binding :
                 c.revisions[size_t(r)].pointBindings) {
                if (binding.input != leaves.decl.keys[size_t(k)].path)
                    continue;
                const GfVec3f *points = nullptr;
                size_t count = 0;
                const bool answered =
                    RigExecBakedResolvePoints(B, binding, &points, &count);
                CapturePointRead(&B, binding, points, count, answered);
                if (answered)
                    return lend(points, count);
                if (binding.diagnoseMiss && lines)
                    lines->push_back(binding.missDiagnostic);
                break;
            }
        }
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(k);
        if (!held.IsHolding<VtVec3fArray>())
            held = VtValue(VtVec3fArray());
        const VtVec3fArray &a = held.UncheckedGet<VtVec3fArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::WireRestCurve:
    case Read::WireLiveCurve: {
        const bool live = Read(lookup.read) == Read::WireLiveCurve;
        const int k =
            leaves.decl.Role(live ? Role::CurveLive : Role::CurveRest);
        if (live && k >= 0 &&
            leaves.decl.keys[size_t(k)].flavour ==
                RigExecRevisionLeafFlavour::OverlayThenRaw) {
            for (const RigExecBakedPointsBinding &binding :
                 c.revisions[size_t(r)].pointBindings) {
                if (binding.input != leaves.decl.keys[size_t(k)].path)
                    continue;
                const GfVec3f *points = nullptr;
                size_t count = 0;
                const bool answered =
                    RigExecBakedResolvePoints(B, binding, &points, &count);
                CapturePointRead(&B, binding, points, count, answered);
                if (answered)
                    return lend(points, count);
                if (binding.diagnoseMiss && lines)
                    lines->push_back(binding.missDiagnostic);
                break;
            }
        }
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(k);
        if (!held.IsHolding<VtVec3fArray>())
            held = VtValue(VtVec3fArray());
        const VtVec3fArray &a = held.UncheckedGet<VtVec3fArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::WireOrder: {
        const VtValue v = leaf(leaves.decl.Role(Role::CurveOrder));
        const bool holds =
            v.IsHolding<VtIntArray>() && !v.UncheckedGet<VtIntArray>().empty();
        return put(int32_t(holds ? v.UncheckedGet<VtIntArray>()[0]
                                 : RigExecMoverParameters().curveOrder));
    }
    case Read::WireKnots:
    case Read::WireBindCoords:
    case Read::WireDriverWeights:
    case Read::WireBaseWeights: {
        const Read read = Read(lookup.read);
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(
            read == Read::WireKnots           ? Role::CurveKnots
            : read == Read::WireBindCoords    ? Role::BindCoords
            : read == Read::WireDriverWeights ? Role::DriverWeights
                                              : Role::DriverBaseWeights));
        const auto array = [&](auto *none) {
            using A = std::remove_pointer_t<decltype(none)>;
            if constexpr (std::is_same_v<A, VtArray<RigExecReal>> &&
                          !std::is_same_v<RigExecReal, double>) {
                if (held.IsHolding<VtDoubleArray>()) {
                    const VtDoubleArray &authored =
                        held.UncheckedGet<VtDoubleArray>();
                    A narrowed(authored.size());
                    for (size_t i = 0; i < authored.size(); ++i)
                        narrowed[i] = RigExecToReal(authored[i]);
                    held = VtValue(std::move(narrowed));
                }
            }
            if (!held.IsHolding<A>())
                held = VtValue(A());
            const A &a = held.UncheckedGet<A>();
            return lend(a.cdata(), a.size());
        };
        return read == Read::WireKnots
                   ? array(static_cast<VtArray<RigExecReal> *>(nullptr))
               : read == Read::WireBindCoords
                   ? array(static_cast<VtVec2fArray *>(nullptr))
                   : array(static_cast<VtFloatArray *>(nullptr));
    }
    case Read::WireDropoff: {
        const VtValue v = leaf(leaves.decl.Role(Role::Dropoff));
        return put(
            v.IsHolding<float>()
                ? RigExecReal(v.UncheckedGet<float>())
                : RigExecToReal(RigExecMoverParameters().dropoffDistance));
    }
    case Read::WirePosedPoints:
        return put(uint8_t(token(Role::PointFrame, "rest") == "posed" ? 1 : 0));
    case Read::WirePosedDelta:
        return put(
            uint8_t(token(Role::DeltaFrame, "local") == "posed" ? 1 : 0));
    case Read::TopologyCounts:
    case Read::TopologyIndices:
    case Read::MushEdges: {
        const Role role =
            Read(lookup.read) == Read::TopologyCounts    ? Role::TopologyCounts
            : Read(lookup.read) == Read::TopologyIndices ? Role::TopologyIndices
                                                         : Role::MushEdges;
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(role));
        if (!held.IsHolding<VtIntArray>())
            held = VtValue(VtIntArray());
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::MushIterations:
        return put(int32_t(scalar(0, 10)));
    case Read::LatticeDivisions: {
        const VtValue v = leaf(leaves.decl.Role(Role::Divisions));
        const GfVec3i d =
            v.IsHolding<GfVec3i>() ? v.UncheckedGet<GfVec3i>() : GfVec3i(0);
        VtValue &held = B.revisionLeafHold[index];
        held = VtValue(VtIntArray{d[0], d[1], d[2]});
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::LatticeEvaluation: {
        const VtValue v = leaf(leaves.decl.Role(Role::LatticeEvaluation));
        const std::string_view text =
            v.IsHolding<TfToken>()
                ? std::string_view(v.UncheckedGet<TfToken>().GetText())
                : std::string_view("legacy");
        return put(int32_t(text == "legacy"        ? 0
                           : text == "regularGrid" ? 1
                                                   : -1));
    }
    case Read::LatticeInterpolation: {
        VtIntArray modes(3);
        const Role axes[3] = {Role::InterpolationU, Role::InterpolationV,
                              Role::InterpolationW};
        for (size_t a = 0; a < 3; ++a) {
            const VtValue v = leaf(leaves.decl.Role(axes[a]));
            RigExecLatticeInterpolation mode;
            modes[a] =
                RigExecLatticeInterpolationFromString(
                    v.IsHolding<TfToken>() ? v.UncheckedGet<TfToken>().GetText()
                                           : "bspline",
                    &mode)
                    ? int(mode)
                    : -1;
        }
        VtValue &held = B.revisionLeafHold[index];
        held = VtValue(modes);
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::LatticeOrigin:
    case Read::LatticeSpacing: {
        const bool origin = Read(lookup.read) == Read::LatticeOrigin;
        const VtValue v = leaf(
            leaves.decl.Role(origin ? Role::GridOrigin : Role::GridSpacing));
        const GfVec3f axes = v.IsHolding<GfVec3f>()
                                 ? v.UncheckedGet<GfVec3f>()
                                 : GfVec3f(origin ? -0.5f : 1.0f);
        VtValue &held = B.revisionLeafHold[index];
        held = VtValue(VtFloatArray{axes[0], axes[1], axes[2]});
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::LatticeStrength: {
        const VtValue v = leaf(leaves.decl.Role(Role::GridStrength));
        return put(v.IsHolding<float>() ? v.UncheckedGet<float>() : 1.0f);
    }
    case Read::LatticeMask: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::Mask));
        if (!held.IsHolding<VtFloatArray>())
            held = VtValue(VtFloatArray());
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::LatticeCageMatrix:
    case Read::LatticeTargetMatrix: {
        const VtValue v = leaf(leaves.decl.Role(
            Read(lookup.read) == Read::LatticeCageMatrix ? Role::SourceMatrix
                                                         : Role::TargetMatrix));
        const RrMat4r m =
            RigExecToRr(v.IsHolding<GfMatrix4d>() ? v.UncheckedGet<GfMatrix4d>()
                                                  : GfMatrix4d(1.0));
        if (!type.triviallyCopyable || type.size != sizeof(RrMat4r))
            return fail();
        std::memcpy(value, m.data(), type.size);
        return true;
    }
    case Read::LatticePointSpace: {
        const VtValue v = leaf(leaves.decl.Role(Role::PointSpace));
        const std::string_view text =
            v.IsHolding<TfToken>()
                ? std::string_view(v.UncheckedGet<TfToken>().GetText())
                : std::string_view("local");
        return put(int32_t(text == "local" ? 0 : text == "common" ? 1 : -1));
    }
    case Read::WrinkleSettings: {
        VtValue &held = B.revisionLeafHold[index];
        using R = RigExecReal;
        held = VtValue(VtArray<R>{
            R(scalar(0, 80)), R(scalar(1, 2)), R(scalar(2, 1.0f)),
            R(scalar(3, 1.0f)), R(scalar(4, 1.0f)), R(scalar(5, 0.1f)),
            R(scalar(6, 0.2f)), scalar(7, true) ? R(1) : R(0),
            scalar(8, true) ? R(1) : R(0), R(scalar(9, 0.0f)),
            R(scalar(10, 1.0f)), R(scalar(11, 0))});
        const VtArray<R> &a = held.UncheckedGet<VtArray<R>>();
        return lend(a.cdata(), a.size());
    }
    case Read::WrinkleTopology: {
        const VtValue v = leaf(leaves.decl.Role(Role::WrinkleTopology));
        const std::string_view text =
            v.IsHolding<TfToken>()
                ? std::string_view(v.UncheckedGet<TfToken>().GetText())
                : std::string_view(SchemaValueText::cloth);
        return put(int32_t(text == SchemaValueText::cloth           ? 0
                           : text == SchemaValueText::surfaceStruts ? 1
                                                                    : -1));
    }
    case Read::WrinklePinPoints: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::PinPoints));
        if (!held.IsHolding<VtIntArray>())
            held = VtValue(VtIntArray());
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::DriverFrames: {
        const int solver = c.revisions[size_t(r)].driverFramesSolver;
        if (solver < 0 || size_t(solver) >= B.aggregates.size() ||
            type.element || type.size != sizeof(rigExecRig::PointFrameArray))
            return fail();
        const RrPointFrameArray &from = B.aggregates[size_t(solver)];
        auto &out = *static_cast<rigExecRig::PointFrameArray *>(value);
        out.frames.Resize(from.frames.size());
        out.rests.Resize(from.rests.size());
        for (size_t k = 0; k < from.frames.size(); ++k) {
            out.frames[k].points = from.frames[k].points;
            out.frames[k].flags = from.frames[k].flags;
        }
        for (size_t k = 0; k < from.rests.size(); ++k)
            out.rests[k] = from.rests[k];
        return true;
    }
    case Read::MushStep:
        return put(scalar(1, 0.5f));
    case Read::MushPinBorders:
        return put(uint8_t(scalar(2, true) ? 1 : 0));
    case Read::MushDistanceWeight:
        return put(scalar(3, 0.0f));
    case Read::MushDisplacement:
        return put(scalar(4, 1.0f));
    case Read::MushInwardConstraint:
        return put(scalar(5, 0.0f));
    case Read::MushOutwardConstraint:
        return put(scalar(6, 0.0f));
    case Read::MushSmoothing: {
        RigExecDeltaMushSmoothing smoothing;
        return put(int32_t(RigExecParseDeltaMushSmoothing(
                               token(Role::MushSmoothing, "rest"), &smoothing)
                               ? int32_t(smoothing)
                               : -1));
    }
    case Read::MushFrameTransport: {
        RigExecDeltaMushFrameTransport transport;
        return put(
            int32_t(RigExecParseDeltaMushFrameTransport(
                        token(Role::MushFrameTransport, "vertex"), &transport)
                        ? int32_t(transport)
                        : -1));
    }
    case Read::MushOnlySmooth: {
        const VtValue v = leaf(leaves.decl.Role(Role::OnlySmooth));
        return put(
            uint8_t(v.IsHolding<bool>() && v.UncheckedGet<bool>() ? 1 : 0));
    }
    case Read::MushComputationToTarget: {
        const VtValue v = leaf(leaves.decl.Role(Role::ComputationToTarget));
        const RrMat4r m =
            RigExecToRr(v.IsHolding<GfMatrix4d>() ? v.UncheckedGet<GfMatrix4d>()
                                                  : GfMatrix4d(1.0));
        if (!type.triviallyCopyable || type.size != sizeof(RrMat4r))
            return fail();
        std::memcpy(value, m.data(), type.size);
        return true;
    }
    case Read::SurfacePoints: {
        const int k = leaves.decl.Role(Role::SurfacePoints);
        if (k >= 0 && leaves.decl.keys[size_t(k)].flavour ==
                          RigExecRevisionLeafFlavour::OverlayThenRaw) {
            for (const RigExecBakedPointsBinding &binding :
                 c.revisions[size_t(r)].pointBindings) {
                if (binding.input != leaves.decl.keys[size_t(k)].path)
                    continue;
                const GfVec3f *points = nullptr;
                size_t count = 0;
                const bool answered =
                    RigExecBakedResolvePoints(B, binding, &points, &count);
                CapturePointRead(&B, binding, points, count, answered);
                if (answered)
                    return lend(points, count);
                if (binding.diagnoseMiss && lines)
                    lines->push_back(binding.missDiagnostic);
                break;
            }
        }
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(k);
        if (!held.IsHolding<VtVec3fArray>())
            held = VtValue(VtVec3fArray());
        const VtVec3fArray &a = held.UncheckedGet<VtVec3fArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::SnapMode: {
        const std::string mode = token(Role::SnapMode, "onSurface");
        return put(int32_t(mode == "onSurface"        ? 0
                           : mode == "inside"         ? 1
                           : mode == "outside"        ? 2
                           : mode == "outsideSurface" ? 3
                                                      : -1));
    }
    case Read::SnapOffset: {
        const VtValue v = leaf(leaves.decl.Role(Role::SnapOffset));
        return put(v.IsHolding<float>() ? v.UncheckedGet<float>() : 0.0f);
    }
    case Read::SnapMask: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::Mask));
        if (!held.IsHolding<VtFloatArray>())
            held = VtValue(VtFloatArray());
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        return lend(a.cdata(), a.size());
    }
    case Read::SurfaceMatrix:
    case Read::SurfaceTargetMatrix: {
        const VtValue v = leaf(leaves.decl.Role(
            Read(lookup.read) == Read::SurfaceMatrix ? Role::SourceMatrix
                                                     : Role::TargetMatrix));
        const RrMat4r m =
            RigExecToRr(v.IsHolding<GfMatrix4d>() ? v.UncheckedGet<GfMatrix4d>()
                                                  : GfMatrix4d(1.0));
        if (!type.triviallyCopyable || type.size != sizeof(RrMat4r))
            return fail();
        std::memcpy(value, m.data(), type.size);
        return true;
    }
    case Read::SurfacePointSpace: {
        const std::string space = token(Role::PointSpace, "local");
        return put(int32_t(space == "local" ? 0 : space == "common" ? 1 : -1));
    }
    case Read::RibbonBindCoords: {
        VtValue &held = B.revisionLeafHold[index];
        held = leaf(leaves.decl.Role(Role::BindCoords));
        if (!held.IsHolding<VtVec2fArray>())
            held = VtValue(VtVec2fArray());
        const VtVec2fArray &a = held.UncheckedGet<VtVec2fArray>();
        return lend(a.cdata(), a.size());
    }
    default:
        return fail();
    }
}

void
RigExecBakedLookupGroups(const RigExecBakedProgramImpl &B,
                         const eval::OpLookup &lookup, const uint32_t **groups,
                         size_t *count)
{
    *groups = nullptr;
    *count = 0;
    if (lookup.object >= B.revisionIndex.size() || lookup.part < 0)
        return;
    const auto &[chain, r] = B.revisionIndex[lookup.object];
    const RigExecBakedProgramImpl::GeomRevision &revision =
        B.chains[size_t(chain)].revisions[size_t(r)];
    const auto &reached = revision.blendChannelGroups;
    if (size_t(lookup.part) >= reached.size())
        return;
    *groups = reached[size_t(lookup.part)].data();
    *count = reached[size_t(lookup.part)].size();
}

VtValue
RigExecBakedResolvePathLeaf(const RigExecBakedProgramImpl &B,
                            const RigExecBakedPathLeaves &leaves, size_t k)
{
    if (k >= leaves.decl.keys.size())
        return VtValue();
    VtValue value = k < leaves.values.size() ? leaves.values[k] : VtValue();
    const auto &key = leaves.decl.keys[k];
    // The compiled typed walk owns overlay selection and the tail-first
    // authored fallback. A direct version shortcut must not
    // discard that fallback when a produced opinion is absent or mistyped.
    if (key.flavour != RigExecRevisionLeafFlavour::Present &&
        k < leaves.walks.size() && leaves.walks[k] >= 0)
        return RigExecBakedSampleWalkedPathLeaf(B, key, leaves.walks[k]);
    const int version =
        k < leaves.exactVersions.size() ? leaves.exactVersions[k] : -1;
    const int recordIndex = k < leaves.exactRecordIndices.size()
                                ? leaves.exactRecordIndices[k]
                                : -1;
    const auto exactDoubleFallback = [&]() {
        if (k < leaves.walks.size() && leaves.walks[k] >= 0)
            return RigExecBakedSampleWalkedPathLeaf(B, key, leaves.walks[k]);
        return value.IsHolding<double>() ? value : key.fallback;
    };
    if (recordIndex >= 0 && size_t(recordIndex) < B.propertyRecords.size()) {
        const size_t r = size_t(recordIndex);
        const auto &record = B.propertyRecords[r];
        const auto &chain = B.propertyChains[record.chain];
        const size_t source = chain.versionBase +
                              std::min(record.applied, chain.revisions.size());
        const bool present = !B.recordStoodAside[r] &&
                             source < B.propertyVersionValid.size() &&
                             B.propertyVersionValid[source];
        if (key.flavour == RigExecRevisionLeafFlavour::Present) {
            const bool rawPresent = k < leaves.values.size() &&
                                    leaves.values[k].IsHolding<bool>() &&
                                    leaves.values[k].UncheckedGet<bool>();
            value = VtValue(rawPresent || present);
        } else if (present) {
            if (key.type == RigExecRevisionLeafType::Double &&
                !B.recordValues[r].IsHolding<double>())
                return exactDoubleFallback();
            value = B.recordValues[r];
            if (key.type == RigExecRevisionLeafType::Dial &&
                value.IsHolding<float>())
                value = VtValue(double(value.UncheckedGet<float>()));
            else if (key.type == RigExecRevisionLeafType::Float &&
                     value.IsHolding<double>())
                value = VtValue(float(value.UncheckedGet<double>()));
        } else if (key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly) {
            value = key.fallback;
        }
        return value;
    }
    if (version >= 0 && size_t(version) < B.propertyVersionValid.size()) {
        const bool present = B.propertyVersionValid[size_t(version)] != 0;
        if (key.flavour == RigExecRevisionLeafFlavour::Present) {
            const bool rawPresent = k < leaves.values.size() &&
                                    leaves.values[k].IsHolding<bool>() &&
                                    leaves.values[k].UncheckedGet<bool>();
            value = VtValue(rawPresent || present);
        } else if (present) {
            const auto &v = B.propertyValues[size_t(version)];
            using Arm = RigExecBakedPropertyChain::Arm;
            const int type = k < leaves.exactValueTypes.size()
                                 ? leaves.exactValueTypes[k]
                                 : -1;
            const bool asFloat = type == int(Arm::Float);
            const bool numeric = asFloat || type == int(Arm::Double);
            const bool compatible =
                ((key.type == RigExecRevisionLeafType::Float ||
                  key.type == RigExecRevisionLeafType::Dial) &&
                 numeric) ||
                (key.type == RigExecRevisionLeafType::Double &&
                 type == int(Arm::Double)) ||
                (key.type == RigExecRevisionLeafType::Matrix4d &&
                 type == int(Arm::Matrix4d)) ||
                (key.type == RigExecRevisionLeafType::Vec3f &&
                 type == int(Arm::Vec3f));
            if (!compatible) {
                if (key.type == RigExecRevisionLeafType::Double)
                    return exactDoubleFallback();
                if (key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly)
                    value = key.fallback;
                return value;
            }
            switch (key.type) {
            case RigExecRevisionLeafType::Float:
                value = VtValue(asFloat ? v.f : float(v.d));
                break;
            case RigExecRevisionLeafType::Double:
                value = VtValue(v.d);
                break;
            case RigExecRevisionLeafType::Dial: {
                value = VtValue(asFloat ? double(v.f) : v.d);
                break;
            }
            case RigExecRevisionLeafType::Matrix4d:
                value = VtValue(v.m);
                break;
            case RigExecRevisionLeafType::Vec3f:
                value = VtValue(v.v);
                break;
            default:
                break;
            }
        } else if (key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly) {
            value = key.fallback;
        }
    } else if (k < leaves.walks.size() && leaves.walks[k] >= 0) {
        value = RigExecBakedSampleWalkedPathLeaf(B, key, leaves.walks[k]);
    }
    return value;
}

const std::vector<VtValue> &
RigExecBakedResolvePathLeaves(const RigExecBakedProgramImpl &B,
                              const RigExecBakedPathLeaves &leaves)
{
    leaves.consumedValues.resize(leaves.decl.keys.size());
    for (size_t k = 0; k < leaves.decl.keys.size(); ++k)
        leaves.consumedValues[k] = RigExecBakedResolvePathLeaf(B, leaves, k);
    return leaves.consumedValues;
}

bool
RigExecRevisionLeafHopsComplete(const RigExecRevisionLeafKey &key)
{
    // A Dial read walks the connections through the overlay whatever its
    // flavour; RigExecRevisionLeafHops lists that walk for these two only.
    return key.type != RigExecRevisionLeafType::Dial ||
           key.flavour == RigExecRevisionLeafFlavour::Resolved ||
           key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly;
}

void
RigExecBakedPrepareOverridePaths(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    std::vector<SdfPath> &paths = B.overridePathsSorted;
    paths.clear();
    if (!B.interactiveOverrides) {
        return;
    }
    for (const auto &overrideValue : *B.interactiveOverrides) {
        paths.push_back(
            overrideValue.attribute.IsEmpty()
                ? overrideValue.prim.AppendProperty(overrideValue.computation)
                : overrideValue.prim.AppendProperty(overrideValue.attribute));
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
}

void
RigExecBakedSamplePathLeaves(RigExecBakedProgramImpl *program,
                             RigExecBakedPathLeaves *leaves, UsdTimeCode time,
                             bool all, const std::vector<int> &skip)
{
    RigExecBakedProgramImpl &B = *program;
    const bool overrides =
        B.interactiveOverrides && !B.interactiveOverrides->empty();
    all = all || !leaves->sampled;
    const bool overridden = overrides || leaves->overrides;
    const bool chainsMoved = leaves->chainSerial != B.pathLeafChainSerial;
    const bool timeMoved = !leaves->sampled || time != leaves->time;
    // Default and a numeric time read different opinions of an attribute
    // that holds both, whatever its variance.
    const bool defaultMoved =
        timeMoved && (time.IsDefault() || leaves->time.IsDefault());
    // The overlay the reads consult, built by the first key that reads.
    RigExecResolvedInputs sourceOnly;
    bool sourceOnlyBuilt = false;
    const auto overlay = [&]() -> const RigExecResolvedInputs * {
        if (!sourceOnlyBuilt) {
            sourceOnlyBuilt = true;
            if (B.interactiveOverrides) {
                for (const auto &overrideValue : *B.interactiveOverrides) {
                    const SdfPath path =
                        overrideValue.attribute.IsEmpty()
                            ? overrideValue.prim.AppendProperty(
                                  overrideValue.computation)
                            : overrideValue.prim.AppendProperty(
                                  overrideValue.attribute);
                    sourceOnly.SetProperty(path, overrideValue.value);
                }
            }
        }
        return &sourceOnly;
    };
    // Whether a standing override is at a path key \p k's read can reach:
    // the overlay the read consults holds nothing anywhere else.
    const auto overrideReaches = [&](size_t k) {
        if (!overrides || k >= leaves->hops.size()) {
            return false;
        }
        const std::vector<SdfPath> &paths = B.overridePathsSorted;
        for (const SdfPath &hop : leaves->hops[k]) {
            if (std::binary_search(paths.begin(), paths.end(), hop)) {
                return true;
            }
        }
        return false;
    };
    // Key \p k's value as a sample reads it now.
    const auto read = [&](const RigExecRevisionLeafKey &key, size_t k) {
        VtValue value = RigExecSampleRevisionLeaf(key, leaves->attributes[k],
                                                  overlay(), time, &B.upstream);
        if (key.flavour == RigExecRevisionLeafFlavour::Present) {
            bool present = false;
            if (B.interactiveOverrides) {
                for (const auto &overrideValue : *B.interactiveOverrides) {
                    const SdfPath path =
                        overrideValue.attribute.IsEmpty()
                            ? overrideValue.prim.AppendProperty(
                                  overrideValue.computation)
                            : overrideValue.prim.AppendProperty(
                                  overrideValue.attribute);
                    if (path == key.path && !overrideValue.value.IsEmpty())
                        present = true;
                }
            }
            value = VtValue(present);
        }
        return value;
    };
    std::vector<SdfPath> hops;
    for (size_t k = 0; k < leaves->decl.keys.size(); ++k) {
        leaves->changed[k] = 0;
        if (std::find(skip.begin(), skip.end(), int(k)) != skip.end()) {
            leaves->mustSample[k] = 1;
            continue;
        }
        const RigExecRevisionLeafKey &key = leaves->decl.keys[k];
        const bool rebind = all || leaves->VarianceStale(B.programStamp, k);
        const bool atTime = key.time == RigExecRevisionLeafTime::AtTime;
        // A standing override moves a gated key only where one stands on its
        // hops, now or at its last sample: a topology key (compiled rig state)
        // always, any key whose hops list every overlay read while
        // RIGEXEC_PATH_LEAF_GATING is on.
        const bool compiledRig =
            k < leaves->compiledRig.size() && leaves->compiledRig[k] != 0;
        const bool gated =
            compiledRig ||
            (B.pathLeafGating && RigExecRevisionLeafHopsComplete(key));
        bool reached = gated && overrideReaches(k);
        const bool overrideMoves =
            overridden && (!gated || reached ||
                           (k < leaves->overrideReached.size() &&
                            leaves->overrideReached[k] != 0));
        if (!rebind && !overrideMoves && !chainsMoved &&
            !(atTime && timeMoved && (leaves->varying[k] || defaultMoved))) {
            // RIGEXEC_VERIFY_PATH_LEAF_GATING: a key only the gate kept
            // reads what it holds.
            if (B.verifyPathLeafGating && overridden && gated && !compiledRig &&
                !RigExecBakedHeadValueSame(read(key, k), leaves->values[k])) {
                ++B.pathLeafGateMismatches;
                TF_VERIFY(false,
                          "path leaf %s skipped by its override gate reads "
                          "another value",
                          key.path.GetText());
            }
            continue;
        }
        if (rebind) {
            // An edit can author time samples where there were none.
            bool varying = false;
            RigExecRevisionLeafHops(key, leaves->attributes[k], &hops,
                                    &varying);
            leaves->varying[k] = varying ? 1 : 0;
            if (gated && k < leaves->hops.size()) {
                leaves->hops[k] = hops;
                reached = overrideReaches(k);
            }
        }
        if (gated && k < leaves->overrideReached.size()) {
            leaves->overrideReached[k] = reached ? 1 : 0;
        }
        leaves->mustSample[k] = 0;
        ++B.pathLeafSamples;
        // Sampling publishes source opinions only. Produced values are resolved
        // by the owning body after its graph dependencies complete.
        const int walk = k < leaves->walks.size() ? leaves->walks[k] : -1;
        VtValue value = read(key, k);
        leaves->changed[k] =
            RigExecBakedSetPathLeaf(leaves, k, std::move(value), B.pathLeafRun)
                ? 1
                : 0;
        if (walk >= 0 && leaves->changed[k]) {
            B.readerWalkChanged[size_t(walk)] = 1;
        }
    }
    leaves->sampled = true;
    leaves->time = time;
    leaves->stamp = B.programStamp;
    leaves->overrides = overrides;
    leaves->chainSerial = B.pathLeafChainSerial;
}

bool
RigExecBakedLeafVaryingNow(const RigExecBakedProgramImpl &B,
                           const RigExecBakedPathLeaves &leaves, size_t k)
{
    if (k >= leaves.decl.keys.size() || k >= leaves.attributes.size()) {
        return false;
    }
    if (!leaves.VarianceStale(B.programStamp, k)) {
        return k < leaves.varying.size() && leaves.varying[k] != 0;
    }
    std::vector<SdfPath> hops;
    bool varying = false;
    RigExecRevisionLeafHops(leaves.decl.keys[k], leaves.attributes[k], &hops,
                            &varying);
    return varying;
}

RigExecBakedProgramImpl::GeomRevision *
RigExecBakedLayoutRevision(RigExecBakedProgramImpl *program, size_t r)
{
    RigExecBakedProgramImpl &B = *program;
    if (r < B.revisionIndex.size()) {
        const auto &[chain, revision] = B.revisionIndex[r];
        return &B.chains[size_t(chain)].revisions[size_t(revision)];
    }
    r -= B.revisionIndex.size();
    if (r < B.derivedIndex.size()) {
        const auto &[chain, derived] = B.derivedIndex[r];
        return &B.chains[size_t(chain)].derived[size_t(derived)].revision;
    }
    return nullptr;
}

const RigExecBakedProgramImpl::GeomRevision *
RigExecBakedLayoutRevision(const RigExecBakedProgramImpl &program, size_t r)
{
    return RigExecBakedLayoutRevision(
        const_cast<RigExecBakedProgramImpl *>(&program), r);
}

} // namespace rigExec
