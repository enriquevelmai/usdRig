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
#include "rigExecOps/deform/deltaMushOp.h"
#include "rigExecOps/deform/layeredSkinOp.h"
#include "rigExecOps/deform/matrixDeformOp.h"
#include "rigExecOps/deform/pointOps.h"
#include "rigExecOps/weight/weightOps.h"
#include "rigExecRigTypes/rigTypes.h"
#include "rigExecStdTypes/stdTypes.h"
#include "frameExtraction.h"
#include "moverGraph.h"
#include "parallel.h"
#include "pathText.h"
#include "rigExecEvalCore/chain.h"
#include "rigExecEvalCore/envelope.h"
#include "rigExecEvalCore/gate.h"
#include "rigExecEvalCore/skin.h"

#include "rigExec/api/gfDualQuat.h"
#include "rigExecMath/layeredSkinKernel.h"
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

namespace {

using GpuHeldPacket = RigExecBakedProgramImpl::GeomChain::GpuHeldPacket;

// \p p's weights: the packet of \p revision's weight object, kept where
// \p held says it is the one \p p has, else \p defaultWeight's.
void
TakeWeights(const RigExecBakedProgramImpl &B,
            const RigExecBakedProgramImpl::GeomRevision &revision,
            float defaultWeight, RigExecMoverParameters *p, GpuHeldPacket *held)
{
    const int object = revision.weightObject;
    if (object < 0) {
        held->weightsObject = -1;
        p->weights = RigExecWeightPacket::Constant(defaultWeight);
        return;
    }
    const int value = revision.weightPacketValue;
    const bool known = value >= 0 && size_t(value) < B.opAdapter.values.size();
    const uint64_t moved =
        known ? B.opAdapter.values[size_t(value)].revision : 0;
    if (known && held->weightsObject == object &&
        held->weightsRevision == moved)
        return;
    p->weights = B.weightPackets[size_t(object)];
    held->weightsObject = known ? object : -1;
    held->weightsRevision = moved;
}

// A name for influence lists no packet has held before, in any program.
uint64_t
NewSkinRevision()
{
    static std::atomic<uint64_t> last{0};
    return ++last;
}

// Whether the CPU op takes \p p's influence lists over \p pointCount points
// and as many influences as it has matrices, judged again only when the
// lists or the counts moved.
bool
SkinListsAreUsable(const RigExecMoverParameters &p, size_t pointCount,
                   GpuHeldPacket *held)
{
    const size_t influences = p.skinTransforms.size();
    if (!held->judged || held->judgedPoints != pointCount ||
        held->judgedInfluences != influences ||
        held->judgedElementSize != p.skinElementSize) {
        held->judged = true;
        held->judgedElementSize = p.skinElementSize;
        held->judgedPoints = pointCount;
        held->judgedInfluences = influences;
        held->usable = std::all_of(p.skinWeights.begin(), p.skinWeights.end(),
                                   [](float w) {
                                       return std::isfinite(w) && w >= 0.0f;
                                   }) &&
                       RigExecSkinLayoutIsUsable(p, pointCount);
    }
    return held->usable;
}

// An op skin member as the translation reads it: the layout and weights
// Build pinned, the influence matrices its chain head resolved and the
// packet its weighting names. False where the CPU op would fail its frame:
// the boundary then runs the op bodies, which report it.
bool
OpSkinPacket(const RigExecBakedProgramImpl &B,
             const RigExecBakedProgramImpl::GeomRevision &revision,
             uint32_t node, size_t pointCount, RigExecMoverParameters *p,
             GpuHeldPacket *held, bool *applies)
{
    RigExecBakedOpMember member;
    if (!RigExecBakedReadOpMember(B, node, true, &member, &p->skinTransforms))
        return false;
    p->skinningMethod = revision.opSkinDualQuat
                            ? RigExecBakedGeometryTokens->dualQuaternion
                            : RigExecBakedGeometryTokens->classicLinear;
    p->skinTopology.reset();
    p->skinElementSize = revision.partitionElementSize;
    if (held->skinRevision == 0 ||
        !held->pinnedIndices.IsIdentical(revision.partitionIndices) ||
        !held->pinnedWeights.IsIdentical(revision.opSkinWeights)) {
        held->pinnedIndices = revision.partitionIndices;
        held->pinnedWeights = revision.opSkinWeights;
        p->skinIndices.assign(revision.partitionIndices.cbegin(),
                              revision.partitionIndices.cend());
        p->skinWeights.assign(revision.opSkinWeights.cbegin(),
                              revision.opSkinWeights.cend());
        held->skinRevision = NewSkinRevision();
        held->judged = false;
    }
    TakeWeights(B, revision, member.defaultWeight, p, held);
    *applies = member.enabled;
    return p->weights.valid &&
           RigExecSkinTransformsAreUsable(p->skinTransforms.data(),
                                          p->skinTransforms.size()) &&
           SkinListsAreUsable(*p, pointCount, held);
}

// An op blend member as the translation reads it: the samples Build fixed,
// the channel weights its chain head resolved and the packet its weighting
// names, its channels kept unsummed in \p channels. False where the CPU op
// would fail its frame.
bool
OpBlendPacket(const RigExecBakedProgramImpl &B,
              const RigExecBakedProgramImpl::GeomRevision &revision,
              uint32_t node, size_t pointCount, RigExecMoverParameters *p,
              std::vector<RigExecBlendChannel> *channels, GpuHeldPacket *held,
              bool *applies)
{
    RigExecBakedOpMember member;
    if (!RigExecBakedReadOpMember(B, node, false, &member, nullptr) ||
        member.weightCount != revision.opBlendSamples.size())
        return false;
    if (channels->size() != revision.opBlendSamples.size()) {
        channels->assign(revision.opBlendSamples.size(), RigExecBlendChannel());
        for (size_t ch = 0; ch < channels->size(); ++ch)
            for (const auto &held : revision.opBlendSamples[ch]) {
                RigExecBlendSampleData sample;
                sample.activation = held.activation;
                sample.layout = held.layout;
                (*channels)[ch].samples.push_back(std::move(sample));
            }
    }
    for (size_t ch = 0; ch < channels->size(); ++ch) {
        if (!std::isfinite(member.weights[ch]))
            return false;
        (*channels)[ch].weight = member.weights[ch];
    }
    p->blendSurfaceFrame = false;
    TakeWeights(B, revision, member.defaultWeight, p, held);
    *applies = member.enabled;
    return p->weights.valid &&
           RigExecBlendChannelsAreUsable(*channels, pointCount);
}

// Input \p port of op node \p node as its chain head looked it up, or null
// where the op would read it unfed.
template <class T>
const T *
LookedUp(const RigExecBakedProgramImpl &B, uint32_t node,
         const RigExecPortHandle &port)
{
    return static_cast<const T *>(RigExecBakedOpLookedUp(B, node, port));
}

// The packet a mover blends by: its weight object's, else its default
// weight's, with whether the mover is enabled. False for a packet the op
// would refuse.
bool
MoverEnvelope(const RigExecBakedProgramImpl &B,
              const RigExecBakedProgramImpl::GeomRevision &revision,
              uint32_t node, const RigExecPortHandle &enabledPort,
              const RigExecPortHandle &defaultPort, RigExecMoverParameters *p,
              GpuHeldPacket *held, bool *applies)
{
    const uint8_t *enabled = LookedUp<uint8_t>(B, node, enabledPort);
    const float *weight = LookedUp<float>(B, node, defaultPort);
    *applies = !enabled || *enabled != 0;
    TakeWeights(B, revision, weight ? *weight : 1.0f, p, held);
    return p->weights.valid;
}

// A layered skin (GeomRevision::opLayeredSkin) as a skin of the program,
// of the points entering it or of the chain's base alike: the influence
// matrices, layout and mask its op node \p candidate looked up, and the
// envelope of the MoverBlend \p node that blends its candidate in. The
// mask is the entry's envelope. False where the CPU op would fail
// its frame, and for a mask under a mover envelope that is not full
// strength: an entry holds one envelope, and the two blends in turn are not
// one.
bool
OpLayeredSkinPacket(const RigExecBakedProgramImpl &B,
                    const RigExecBakedProgramImpl::GeomRevision &revision,
                    uint32_t candidate, uint32_t node, size_t pointCount,
                    RigExecMoverParameters *p, GpuHeldPacket *held,
                    bool *applies)
{
    using rigExecStd::Mat4r;
    using rigExecStd::RigExecArray;
    const auto *transforms = LookedUp<RigExecArray<Mat4r>>(
        B, candidate, rigExecOps::LayeredSkinTransforms());
    const auto *indices = LookedUp<RigExecArray<int>>(
        B, candidate, rigExecOps::LayeredSkinIndices());
    const auto *weights = LookedUp<RigExecArray<float>>(
        B, candidate, rigExecOps::LayeredSkinWeights());
    const auto *mask = LookedUp<RigExecArray<float>>(
        B, candidate, rigExecOps::LayeredSkinMask());
    if (!transforms || !indices || !weights || !mask)
        return false;
    p->skinTransforms.resize(transforms->Size());
    for (size_t t = 0; t < transforms->Size(); ++t)
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                p->skinTransforms[t][r][c] = (*transforms)[t][r][c];
    p->skinningMethod = revision.opLayeredSkinDualQuat
                            ? RigExecBakedGeometryTokens->dualQuaternion
                            : RigExecBakedGeometryTokens->classicLinear;
    p->skinTopology.reset();
    p->skinElementSize = revision.opLayeredSkinElementSize;
    // Looked up, not pinned: copied, and judged, only when they moved.
    if (held->skinRevision == 0 || p->skinIndices.size() != indices->Size() ||
        p->skinWeights.size() != weights->Size() ||
        std::memcmp(p->skinIndices.data(), indices->Data(),
                    indices->Size() * sizeof(int)) != 0 ||
        std::memcmp(p->skinWeights.data(), weights->Data(),
                    weights->Size() * sizeof(float)) != 0) {
        p->skinIndices.assign(indices->Data(),
                              indices->Data() + indices->Size());
        p->skinWeights.assign(weights->Data(),
                              weights->Data() + weights->Size());
        held->skinRevision = NewSkinRevision();
        held->judged = false;
    }
    if (!held->judged || held->judgedPoints != pointCount ||
        held->judgedInfluences != transforms->Size() ||
        held->judgedElementSize != p->skinElementSize) {
        // The matrices and the mask are each frame's.
        held->usable = RigExecLayeredSkinAccepts(
            transforms->Data(), transforms->Size(), indices->Data(),
            indices->Size(), weights->Data(), weights->Size(),
            revision.opLayeredSkinElementSize, mask->Data(), mask->Size(),
            pointCount);
        held->judged = held->usable;
        held->judgedElementSize = p->skinElementSize;
        held->judgedPoints = pointCount;
        held->judgedInfluences = transforms->Size();
    }
    if (!held->usable ||
        !RigExecLayeredSkinAcceptsMask(mask->Data(), mask->Size(), pointCount))
        return false;
    if (!MoverEnvelope(B, revision, node, rigExecOps::MoverBlendEnabled(),
                       rigExecOps::MoverBlendDefaultWeight(), p, held, applies))
        return false;
    if (mask->Size() != 0) {
        if (!RigExecEnvelopeIsFullStrength(p->weights))
            return false;
        RigExecWeightPacket masked;
        masked.representation = RigExecBakedGeometryTokens->denseRepresentation;
        masked.rangePolicy = p->weights.rangePolicy;
        masked.values.assign(mask->Data(), mask->Data() + mask->Size());
        masked.valid = true;
        p->weights = std::move(masked);
        held->weightsObject = -1;
    }
    return RigExecSkinTransformsAreUsable(p->skinTransforms.data(),
                                          p->skinTransforms.size());
}

// An op delta mush member as the translation reads it: every setting its
// chain head looked up, else the payload's, over the topology, edges and
// iteration count Build pinned unless the member runs whole and looks them
// up too; its computation map under the provider that frames it; the rest
// points authored, else the chain's base, copied when \p restVersion says
// it moved; and the packet its weighting names. False where the CPU op
// would fail its frame.
bool
OpMushPacket(const RigExecBakedProgramImpl &B,
             const RigExecBakedProgramImpl::GeomChain &chain,
             const RigExecBakedProgramImpl::GeomRevision &revision,
             uint32_t node, size_t pointCount, RigExecMoverParameters *p,
             uint64_t *restVersion, GpuHeldPacket *held, bool *applies)
{
    namespace op = rigExecOps;
    using rigExecStd::Mat4r;
    using rigExecStd::RigExecArray;
    using rigExecStd::Vec3f;
    const auto fed = [&B, node](const RigExecPortHandle &port) {
        return RigExecBakedOpLookedUp(B, node, port);
    };
    const auto ints = [&fed](const RigExecPortHandle &port,
                             const VtIntArray &pinned, std::vector<int> *out) {
        const auto *looked =
            static_cast<const RigExecArray<int32_t> *>(fed(port));
        const int *data = looked ? looked->Data() : pinned.cdata();
        const size_t size = looked ? looked->Size() : pinned.size();
        if (out->size() != size || !std::equal(out->begin(), out->end(), data))
            out->assign(data, data + size);
    };
    // The op's own resolution, over the lists the packet held last frame.
    op::DeltaMushPayload mush;
    mush.iterations = revision.opMushIterations;
    mush.settings.smoothWeights = std::move(p->mushSettings.smoothWeights);
    mush.settings.edges = std::move(p->mushSettings.edges);
    mush.settings.leftHanded = revision.binding.normalsLeftHanded;
    if (!fed(op::DeltaMushSmoothWeights()))
        mush.settings.smoothWeights.clear();
    const char *why = nullptr;
    const bool resolved = op::ResolveDeltaMush(fed, &mush, &why);
    p->mushIterations = mush.iterations;
    p->mushStep = float(mush.step);
    p->mushPinBorders = mush.pinBorders;
    p->mushDistanceWeight = float(mush.distanceWeight);
    p->mushDisplacement = float(mush.displacement);
    RigExecDeltaMushSettings &settings = p->mushSettings;
    settings = std::move(mush.settings);
    if (!resolved)
        return false;
    ints(op::DeltaMushEdges(), revision.opMushEdges, &settings.edges);
    ints(op::DeltaMushCounts(), revision.opMushCounts, &p->topologyCounts);
    ints(op::DeltaMushIndices(), revision.opMushIndices, &p->topologyIndices);
    Mat4r map(1.0);
    if (const Mat4r *authored =
            LookedUp<Mat4r>(B, node, op::DeltaMushComputationToTarget()))
        map = *authored;
    const Mat4r *frame = LookedUp<Mat4r>(B, node, op::DeltaMushFrame());
    const bool mapped = frame || !(map == Mat4r(1.0));
    if (frame)
        map *= *frame;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            p->mushComputationToTarget[r][c] = map[r][c];
    const auto *rest =
        LookedUp<RigExecArray<Vec3f>>(B, node, op::DeltaMushRest());
    // A map or a frame carries the points to the space of authored rest
    // points alone.
    if (mapped && !(rest && rest->Size() > 0) && !settings.onlySmooth)
        return false;
    if (rest && rest->Size() > 0) {
        if (rest->Size() != pointCount)
            return false;
        p->restPoints.resize(pointCount);
        for (size_t i = 0; i < pointCount; ++i)
            p->restPoints[i] =
                GfVec3f((*rest)[i][0], (*rest)[i][1], (*rest)[i][2]);
        *restVersion = ~uint64_t(0);
    } else if (*restVersion != chain.baseVersion ||
               p->restPoints.size() != chain.lastBase.size()) {
        p->restPoints.assign(chain.lastBase.cbegin(), chain.lastBase.cend());
        *restVersion = chain.baseVersion;
    }
    if (!MoverEnvelope(B, revision, node, op::DeltaMushEnabled(),
                       op::DeltaMushDefaultWeight(), p, held, applies))
        return false;
    // A group the revision does not write passes through, which the passes
    // get from zero weights; weights that reach one fail the op.
    std::vector<float> envelope;
    if (std::find(revision.groupWritten.begin(), revision.groupWritten.end(),
                  0) != revision.groupWritten.end()) {
        if (!p->weights.ResolveAll(pointCount, &envelope))
            return false;
        for (size_t g = 0; g + 1 < chain.groupBounds.size() &&
                           g < revision.groupWritten.size();
             ++g) {
            if (revision.groupWritten[g])
                continue;
            for (int i = chain.groupBounds[g]; i < chain.groupBounds[g + 1];
                 ++i)
                if (envelope[size_t(i)] != 0.0f)
                    return false;
        }
    }
    return p->restPoints.size() == pointCount;
}

// An op matrix member as the translation reads it: the transform its
// MoverTransform node \p source made, blended by the weight the program
// measures. False where the CPU op would fail its frame.
bool
OpMatrixPacket(const RigExecBakedProgramImpl &B,
               const RigExecBakedProgramImpl::GeomRevision &revision,
               uint32_t source, uint32_t node, RigExecMoverParameters *p,
               bool *applies)
{
    const auto *transform = static_cast<const rigExecStd::Mat4d *>(
        RigExecBakedOpOutput(B, source, rigExecOps::MoverTransformOut()));
    if (!transform)
        return false;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            p->transform[r][c] = (*transform)[r][c];
            if (!std::isfinite(p->transform[r][c]))
                return false;
        }
    const uint8_t *enabled =
        LookedUp<uint8_t>(B, node, rigExecOps::MatrixDeformEnabled());
    const uint8_t *radial =
        revision.opMatrixRadialLeaf
            ? LookedUp<uint8_t>(B, node, rigExecOps::MatrixDeformRadial())
            : nullptr;
    p->radialWeight = radial ? *radial != 0 : revision.opMatrixRadial;
    p->weights = RigExecWeightPacket::Constant(1.0f);
    *applies = !enabled || *enabled != 0;
    return true;
}

// The sphere weight op node \p node measures, from the inputs it looked up.
// False where the op would fail its frame, or may: a falloff that can leave
// [0, 1] under a range policy that does not \p clamp.
bool
OpSphereWeight(const RigExecBakedProgramImpl &B, uint32_t node, bool clamp,
               RigExecGpuSphereWeight *out)
{
    namespace op = rigExecOps;
    using rigExecStd::Mat4r;
    using rigExecStd::Vec3f;
    const auto *placement =
        LookedUp<Mat4r>(B, node, op::SphereWeightPlacement());
    const auto *samples = LookedUp<rigExecStd::RigExecArray<float>>(
        B, node, op::SphereWeightFalloffSamples());
    const auto scalar = [&](const RigExecPortHandle &port, float fallback) {
        const float *value = LookedUp<float>(B, node, port);
        return value ? *value : fallback;
    };
    const auto scales = [&](const RigExecPortHandle &port, GfVec3f *value) {
        if (const Vec3f *looked = LookedUp<Vec3f>(B, node, port))
            *value = GfVec3f((*looked)[0], (*looked)[1], (*looked)[2]);
        for (int axis = 0; axis < 3; ++axis)
            if (!std::isfinite((*value)[axis]) || (*value)[axis] <= 0.0f)
                return false;
        return true;
    };
    GfVec3f scale(1.0f);
    if (!placement || !scales(op::SphereWeightScale(), &scale) ||
        !scales(op::SphereWeightPositiveScale(), &out->positive) ||
        !scales(op::SphereWeightNegativeScale(), &out->negative))
        return false;
    const Mat4r rigid = placement->RemoveScaleShear();
    const double det = double(rigid.GetDeterminant());
    if (!std::isfinite(det) ||
        std::abs(det) < double(kRigExecWeightFrameSingularDeterminant))
        return false;
    const Mat4r inverse = rigid.GetInverse();
    for (int r = 0; r < 3; ++r) {
        out->centre[r] = double(rigid[3][r]);
        if (!std::isfinite(out->centre[r]))
            return false;
        for (int c = 0; c < 3; ++c)
            out->toSphere[r][c] = double(inverse[r][c]) / double(scale[c]);
    }
    out->falloffMin = scalar(op::SphereWeightFalloffMin(), 0.0f);
    out->falloffMax = scalar(op::SphereWeightFalloffMax(), 1.0f);
    out->invert = scalar(op::SphereWeightInvert(), 0.0f);
    out->strength = scalar(op::SphereWeightStrength(), 1.0f);
    for (const float value :
         {out->falloffMin, out->falloffMax, out->invert, out->strength})
        if (!std::isfinite(value))
            return false;
    out->falloff = samples ? samples->Data() : nullptr;
    out->falloffCount = samples ? samples->Size() : 0;
    // The falloff lies between its samples, or with none between its ends.
    const float ends[2] = {out->invert, 1.0f - out->invert};
    const bool linear = out->falloffCount < 2;
    const float *data = linear ? ends : out->falloff;
    return std::all_of(
        data, data + (linear ? 2 : out->falloffCount), [&](float value) {
            const float w = value * out->strength;
            return std::isfinite(w) && (clamp || (w >= 0.0f && w <= 1.0f));
        });
}

// Whether a device measures the weight field of \p revision.
bool
MeasuredOnGpu(const RigExecBakedProgramImpl &B,
              const RigExecBakedProgramImpl::GeomRevision &revision)
{
    return revision.weightField >= 0 &&
           B.weightFields[size_t(revision.weightField)].gpuVersion >= 0;
}

// The weights the program of chain \p c measured, stored and published as
// the fields' steps and the heads that read them would: the weight display
// reads them, and no device returns them.
void
PublishMeasuredWeights(RigExecBakedProgramImpl &B, size_t c)
{
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
    std::vector<float> weights(chain.lastBase.size());
    for (size_t r = 0; r < chain.revisions.size(); ++r) {
        const int entry = chain.gpuTranslation.MeasureEntry(r);
        if (entry >= 0) {
            RigExecGpuDeformView view = RigExecGpuDeformViewOf(chain.gpuFrame);
            view.opCount = size_t(entry) + 1;
            const auto measure = [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    GfVec3f point = chain.lastBase[i];
                    RigExecRunGpuDeformPoint(view, i, point.data(),
                                             &weights[i]);
                }
            };
            if (RigExecParallelEvaluationEnabled() &&
                !RigExecFrozenSerialActive())
                WorkParallelForN(weights.size(), measure, 1024);
            else
                measure(0, weights.size());
        }
        if (MeasuredOnGpu(B, chain.revisions[r]))
            RigExecBakedPublishMeasuredWeight(
                &B, uint32_t(B.chainRevisionBegin[c] + int(r)), weights);
    }
}

// A GPU op chain's members as the translation reads them.
void
TranslateGpuOpChain(RigExecBakedProgramImpl &B,
                    RigExecBakedProgramImpl::GeomChain *chain)
{
    const size_t count = chain->revisions.size();
    chain->gpuOpPackets.resize(count);
    chain->gpuOpChannels.resize(count);
    chain->gpuHeldPackets.resize(count);
    std::vector<RigExecGpuRevisionInput> inputs(count);
    std::vector<RigExecGpuSphereWeight> spheres(count);
    bool ok = chain->gpuOpNodes.size() == count;
    chain->gpuRefusal = ok ? "" : "a member has no op node";
    // What waited looks its inputs up now; its fields hold no weights yet.
    for (const auto &revision : chain->revisions)
        if (MeasuredOnGpu(B, revision))
            B.weightFields[size_t(revision.weightField)].ok = false;
    for (const int i : chain->gpuOpSteps)
        if (ok && RigExecBakedWaitsForGpu(B, B.steps[size_t(i)]) &&
            !RigExecBakedLookUpOpStep(&B, &B.steps[size_t(i)])) {
            chain->gpuRefusal = "a weight field's inputs were not read";
            ok = false;
        }
    size_t measured = 0;
    for (size_t r = 0; ok && r < count; ++r) {
        const RigExecBakedProgramImpl::GeomRevision &revision =
            chain->revisions[r];
        RigExecGpuRevisionInput &in = inputs[r];
        in.op = revision.op;
        in.parameters = &chain->gpuOpPackets[r];
        GpuHeldPacket *held = &chain->gpuHeldPackets[r];
        if (revision.op == RigExecRevisionOp::Skin) {
            ok = OpSkinPacket(B, revision, chain->gpuOpNodes[r],
                              chain->lastBase.size(), &chain->gpuOpPackets[r],
                              held, &in.applies);
            in.skinRevision = held->skinRevision;
        } else if (revision.opLayeredSkin) {
            in.op = RigExecRevisionOp::Skin;
            in.fromBase = revision.opLayeredSkinFromBase;
            ok = r < chain->gpuOpCandidates.size() &&
                 OpLayeredSkinPacket(
                     B, revision, chain->gpuOpCandidates[r],
                     chain->gpuOpNodes[r], chain->lastBase.size(),
                     &chain->gpuOpPackets[r], held, &in.applies);
            in.skinRevision = held->skinRevision;
        } else if (revision.op == RigExecRevisionOp::DeltaMush) {
            ok = OpMushPacket(B, *chain, revision, chain->gpuOpNodes[r],
                              chain->lastBase.size(), &chain->gpuOpPackets[r],
                              &chain->gpuMushRestVersion, held, &in.applies);
        } else if (revision.op == RigExecRevisionOp::Matrix) {
            in.measured = true;
            ok = OpMatrixPacket(B, revision, chain->gpuOpCandidates[r],
                                chain->gpuOpNodes[r], &chain->gpuOpPackets[r],
                                &in.applies);
        } else {
            in.channels = &chain->gpuOpChannels[r];
            ok = OpBlendPacket(B, revision, chain->gpuOpNodes[r],
                               chain->lastBase.size(), &chain->gpuOpPackets[r],
                               &chain->gpuOpChannels[r], held, &in.applies);
        }
        if (ok && chain->gpuOpWeights[r] != kRigExecInvalidIndex) {
            const uint32_t node = chain->gpuOpWeights[r];
            const auto &field =
                B.weightFields[size_t(B.opNodeOrigins[node].object)];
            spheres[r].applies = B.publishWeightFields;
            ok = OpSphereWeight(
                B, node, B.weightObjects[size_t(field.object)].fieldClamp,
                &spheres[r]);
            in.measures = &spheres[r];
            measured = r;
        }
        if (in.measured) {
            spheres[measured].applies = spheres[measured].applies || in.applies;
        } else {
            in.weightsObject = held->weightsObject;
            in.weightsRevision = held->weightsRevision;
        }
        if (!ok)
            chain->gpuRefusal =
                revision.moverPathText +
                (revision.opLayeredSkin
                     ? ": a mask under a mover envelope, or inputs its op "
                       "fails on"
                     : ": inputs its op fails on");
    }
    chain->gpuTranslated = ok && chain->gpuTranslation.Translate(
                                     inputs, chain->lastBase.size(),
                                     &chain->gpuFrame, &chain->gpuRefusal);
    chain->gpuPending = true;
    if (chain->gpuTranslated && B.publishWeightFields)
        PublishMeasuredWeights(B, size_t(chain - B.chains.data()));
}

// A GPU op chain on the CPU at the boundary: the steps that waited and its
// tail, which publish its points as in the graph. False when a member
// failed, its lines kept on its step.
bool
RunGpuOpChainSteps(RigExecBakedProgramImpl &B,
                   const RigExecBakedProgramImpl::GeomChain &chain,
                   UsdTimeCode time, std::vector<std::string> *diagnostics)
{
    const bool boundary = B.gpuBoundary;
    B.gpuBoundary = true;
    bool ok = true;
    for (const int i : chain.gpuOpSteps) {
        RigExecBakedStep &step = B.steps[size_t(i)];
        step.diagnostics.clear();
        if (RigExecBakedIsOpStep(step.kind))
            RigExecBakedRunOpStep(&B, &step);
        else if (step.kind == RigExecBakedStepKind::OpChainTail)
            RigExecBakedRunOpChainTail(&B, &step);
        if (step.failed) {
            diagnostics->insert(diagnostics->end(), step.diagnostics.begin(),
                                step.diagnostics.end());
            ok = false;
            break;
        }
    }
    B.gpuBoundary = boundary;
    return ok;
}

// The shader-mode boundary: each translated chain publishes its program in
// place of its points, and its derived extents are measured from the
// extent sample. A chain that did not translate runs its op steps and
// publishes points as always. A chain that is read back stays pending for
// the device.
bool
ResolveShaderChains(RigExecBakedProgramImpl &B, UsdTimeCode time,
                    std::vector<std::string> *diagnostics)
{
    bool ok = true;
    std::vector<RigExecBakedProgramImpl::GeomChain *> measure;
    for (RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        if (!chain.gpu || chain.gpuReadback || !chain.gpuPending)
            continue;
        chain.gpuPending = false;
        if (!chain.haveBase)
            continue;
        if (!chain.gpuTranslated || !chain.gpuFrame.layout) {
            ok = RunGpuOpChainSteps(B, chain, time, diagnostics) && ok;
            chain.gpuPublication.reset();
            chain.gpuLastSerial = 0;
            continue;
        }
        const RigExecGpuDeformLayout &layout = *chain.gpuFrame.layout;
        const bool same = chain.gpuPublication &&
                          layout.serial == chain.gpuLastSerial &&
                          chain.gpuLastBaseVersion == chain.baseVersion &&
                          chain.gpuFrame.frame == chain.gpuLastFrame;
        if (same)
            continue;
        if (chain.gpuFrame.frame != chain.gpuLastFrame ||
            layout.serial != chain.gpuLastSerial) {
            ++chain.gpuFrameVersion;
        }
        auto publication = std::make_shared<RigExecGpuDeformPublication>();
        publication->layout = chain.gpuFrame.layout;
        publication->frame =
            std::make_shared<const std::vector<float>>(chain.gpuFrame.frame);
        publication->base = chain.lastBase;
        publication->baseVersion = chain.baseVersion;
        publication->frameVersion = chain.gpuFrameVersion;
        chain.gpuPublication = std::move(publication);
        chain.gpuLastFrame = chain.gpuFrame.frame;
        chain.gpuLastSerial = layout.serial;
        chain.gpuLastBaseVersion = chain.baseVersion;
        ++chain.resultVersion;
        chain.haveResult = true;
        std::fill(chain.resultIds.begin(), chain.resultIds.end(),
                  RigExecGroupSource());
        if (chain.derived.empty())
            continue;
        if (chain.gpuExtentSerial != layout.serial ||
            chain.gpuExtentBaseVersion != chain.baseVersion) {
            chain.gpuExtentSample = RigExecGpuDeformExtentSample(
                layout, chain.lastBase.cdata(), chain.lastBase.size());
            chain.gpuExtentSerial = layout.serial;
            chain.gpuExtentBaseVersion = chain.baseVersion;
        }
        measure.push_back(&chain);
    }
    // The extents: every measured chain's sample in pieces, side by side
    // (on one thread on a frozen worker), each piece growing its own box.
    struct Piece {
        RigExecBakedProgramImpl::GeomChain *chain;
        size_t begin, end;
        GfVec3f lo, hi;
        bool ok;
    };
    constexpr size_t kPiece = 128;
    const GfVec3f wide((std::numeric_limits<float>::max)());
    std::vector<Piece> pieces;
    for (RigExecBakedProgramImpl::GeomChain *chain : measure) {
        const size_t n = chain->gpuExtentSample.size();
        for (size_t b = 0; b < n; b += kPiece)
            pieces.push_back(
                {chain, b, std::min(n, b + kPiece), wide, -wide, false});
    }
    const auto runPieces = [&pieces](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            Piece &piece = pieces[k];
            piece.ok = RigExecGpuDeformSampleBounds(
                piece.chain->gpuFrame, piece.chain->lastBase.cdata(),
                piece.chain->gpuExtentSample, piece.begin, piece.end, &piece.lo,
                &piece.hi);
        }
    };
    // Printed by the owning thread only; a frozen worker never prints.
    const bool stats = B.gpuDeformStats && !RigExecFrozenSerialActive();
    const auto t0 = std::chrono::steady_clock::now();
    if (pieces.size() > 1 && RigExecParallelEvaluationEnabled() &&
        !RigExecFrozenSerialActive()) {
        WorkParallelForN(pieces.size(), runPieces, 1);
    } else {
        runPieces(0, pieces.size());
    }
    if (stats) {
        std::fprintf(stderr,
                     "GPUSHADER extents %zu chains %zu pieces %.3f ms\n",
                     measure.size(), pieces.size(),
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count());
    }
    size_t k = 0;
    for (RigExecBakedProgramImpl::GeomChain *chain : measure) {
        GfVec3f lo = wide, hi = -wide;
        bool measured = !chain->gpuExtentSample.empty();
        for (; k < pieces.size() && pieces[k].chain == chain; ++k) {
            measured = measured && pieces[k].ok;
            for (int axis = 0; axis < 3; ++axis) {
                lo[axis] = std::min(lo[axis], pieces[k].lo[axis]);
                hi[axis] = std::max(hi[axis], pieces[k].hi[axis]);
            }
        }
        if (measured)
            RigExecGpuDeformPadExtent(&lo, &hi);
        for (const int index : chain->gpuDerivedSteps) {
            RigExecBakedStep &step = B.steps[size_t(index)];
            const auto &[chainIndex, derivedIndex] =
                B.derivedIndex[size_t(RigExecBakedDerivedOf(B, step))];
            RigExecBakedProgramImpl::GeomChain::Derived &derived =
                chain->derived[size_t(derivedIndex)];
            step.diagnostics.clear();
            RigExecBakedPrepareDerivedBase(&derived, &step);
            if (!derived.haveBase || !measured)
                continue;
            VtVec3fArray extent(2);
            extent[0] = lo;
            extent[1] = hi;
            if (!SamePoints(extent, derived.result))
                ++derived.resultVersion;
            derived.result = extent;
            derived.haveResult = true;
        }
    }
    return ok;
}

// The graph's keys for what the boundary wrote -- a chain's points or
// program and its derived outputs -- published from their current contents,
// so a snapshot of the program finds every key standing. This run's changes
// have propagated already: the flags stay clear.
void
RekeyGpuChains(RigExecBakedProgramImpl &B,
               const std::vector<RigExecBakedProgramImpl::GeomChain *> &chains)
{
    const auto sample = [&B](uint32_t d, uint32_t slot, std::string *key) {
        RigExecBakedOpValueKey(B, RigExecBakedSlotDomain(d), slot, key);
    };
    for (const RigExecBakedProgramImpl::GeomChain *chain : chains) {
        for (const uint32_t c : chain->gpuKeyOps) {
            if (c >= B.opGraph->ops.size())
                continue;
            for (const RigExecValueId id :
                 B.opGraph->ops[c].descriptor.writes) {
                if (size_t(id) >= B.opAdapter.values.size())
                    continue;
                RigExecOpValueState &value = B.opAdapter.values[size_t(id)];
                if (!value.initialized)
                    continue;
                if (!RigExecBakedPublishSmallValue(B, &value)) {
                    RigExecOpPublishValue(&value, sample);
                }
                value.changed = 0;
            }
        }
    }
}

// Which chain a slot of a point-carrying domain belongs to, or -1.
int
GpuSlotChain(const RigExecBakedProgramImpl &B, RigExecBakedSlotDomain domain,
             uint32_t slot)
{
    switch (domain) {
    case RigExecBakedSlotDomain::ChainPoints:
        return slot < B.chains.size() ? int(slot) : -1;
    case RigExecBakedSlotDomain::RevisionOut:
        if (slot < B.chunkRevision.size()) {
            const int id = B.chunkRevision[slot];
            if (id >= 0 && size_t(id) < B.revisionIndex.size())
                return B.revisionIndex[size_t(id)].first;
        }
        return -1;
    case RigExecBakedSlotDomain::RevisionDone:
    case RigExecBakedSlotDomain::ChainDirty:
        return slot < B.revisionIndex.size() ? B.revisionIndex[slot].first : -1;
    default:
        return -1;
    }
}

// Leaves the weight fields of chain \p c to their own steps.
void
ReleaseGpuFields(RigExecBakedProgramImpl &B, size_t c)
{
    for (const auto &revision : B.chains[c].revisions)
        if (revision.weightField >= 0)
            B.weightFields[size_t(revision.weightField)].gpuVersion = -1;
}

// Why the device does not take op member \p r of \p chain, or null where
// it does: a skin, a layered skin the program skins as one entry, a blend
// whose samples are layouts and activations Build fixed, a delta mush
// that ends the chain and restores on no corner frames, whose passes follow
// the program on a device that runs them (\p mushPasses), or a matrix
// blended by a weight the program measures.
const char *
DeviceOpMemberRefusal(const RigExecBakedProgramImpl &B,
                      const RigExecBakedProgramImpl::GeomChain &chain, size_t r,
                      bool mushPasses)
{
    const RigExecBakedProgramImpl::GeomRevision &revision = chain.revisions[r];
    if (revision.opLayeredSkin)
        return nullptr;
    if (revision.opMush) {
        if (!mushPasses)
            return "the device runs no delta mush passes";
        if (r + 1 != chain.revisions.size())
            return "a mover follows the delta mush";
        return revision.opMushCornerFrames ? "corner frame transport" : nullptr;
    }
    if (revision.binding.externalSchema.GetString() ==
        SchemaTypeName::RigExecLayeredSkinMover)
        return "a layered skin carried by a transform, or whose element "
               "size, method or base input can move";
    if (revision.opWhole)
        return "its settings can move, so it runs whole";
    if (revision.opSkin)
        return nullptr;
    if (revision.opMatrix && MeasuredOnGpu(B, revision))
        return nullptr;
    if (!revision.blendChunked)
        return "its op has no program entry";
    if (revision.opBlendLiveActivations)
        return "a blend sample's activation can move";
    for (const auto &channel : revision.opBlendSamples)
        for (const auto &sample : channel)
            if (!sample.layout || sample.sparse >= 0 || sample.target >= 0)
                return "a blend sample that is no fixed sparse layout";
    return nullptr;
}

// The chain a geometry step works on, or -1 for every other step.
int
GpuStepChain(const RigExecBakedProgramImpl &B, const RigExecBakedStep &step)
{
    switch (step.kind) {
    case RigExecBakedStepKind::OpChainTail:
        return step.object;
    case RigExecBakedStepKind::OpChainHead:
    case RigExecBakedStepKind::OpChainRange: {
        const int id =
            B.opProgram && step.object >= 0 &&
                    size_t(step.object) < B.opProgram->chainRevision.size()
                ? B.opProgram->chainRevision[size_t(step.object)]
                : -1;
        return id >= 0 && size_t(id) < B.revisionIndex.size()
                   ? B.revisionIndex[size_t(id)].first
                   : -1;
    }
    default: {
        const int f = RigExecBakedWeightFieldOf(B, step);
        if (f >= 0) {
            const auto &field = B.weightFields[size_t(f)];
            return field.gpuVersion >= 0
                       ? B.revisionIndex[size_t(field.consumer)].first
                       : -1;
        }
        const int d = RigExecBakedDerivedOf(B, step);
        return d >= 0 && size_t(d) < B.derivedIndex.size()
                   ? B.derivedIndex[size_t(d)].first
                   : -1;
    }
    }
}

// The version of the points of chain \p c the weight field of its revision
// \p r measures, where the chain's program can measure it there: a lone
// sphere whose falloff Build fixed, on points the chain has made by then,
// blending a matrix. -1 for any other field.
int
GpuFieldVersion(const RigExecBakedProgramImpl &B, size_t c, size_t r)
{
    const RigExecBakedProgramImpl::GeomRevision &revision =
        B.chains[c].revisions[r];
    if (revision.weightField < 0 || !revision.opMatrix || revision.opWhole ||
        revision.weightOperationDomain)
        return -1;
    const auto &field = B.weightFields[size_t(revision.weightField)];
    if (field.cyclic || field.nodeObjects.size() != 1)
        return -1;
    const auto &weight = B.weightObjects[size_t(field.object)];
    const int falloff = weight.fieldFalloffSamplesLeaf;
    if (weight.fieldKind != eval::kWeightKindSphere ||
        (falloff >= 0 && size_t(falloff) < weight.fieldLeaves.varying.size() &&
         weight.fieldLeaves.varying[size_t(falloff)]))
        return -1;
    // The phased weight target, which is what the field's op samples.
    for (const auto &input : field.pointReads) {
        if (input.object != field.object || input.leaf != 1)
            continue;
        const RigExecBakedPointsBinding &read = input.binding;
        if (read.finalRead || read.candidates.empty() ||
            read.candidates[0].chain != int(c) ||
            read.candidates[0].version > int(r))
            return -1;
        return read.candidates[0].version;
    }
    return -1;
}

// Marks the weight fields the program of chain \p c measures. The program
// keeps one weight: revisions that read one object at one version share it,
// and a chain that measures another before its last reader takes none.
void
MarkGpuFields(RigExecBakedProgramImpl &B, size_t c)
{
    const RigExecBakedProgramImpl::WeightField *held = nullptr;
    int lastReader = -1;
    for (size_t r = 0; r < B.chains[c].revisions.size(); ++r) {
        const int version = GpuFieldVersion(B, c, r);
        if (version < 0)
            continue;
        auto &field =
            B.weightFields[size_t(B.chains[c].revisions[r].weightField)];
        field.gpuVersion = version;
        const bool shared = held && held->object == field.object &&
                            held->gpuVersion == version &&
                            held->placementPhase == field.placementPhase;
        if (!shared && version <= lastReader) {
            ReleaseGpuFields(B, c);
            return;
        }
        held = &field;
        lastReader = int(r);
    }
}

} // namespace

void
RigExecBakedSelectGpuChains(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    // Only a consumer that draws the program is handed one; any other
    // reads points, so its chains read the points back.
    if (B.gpuDeformMode == RigExecGpuDeformMode::Shader &&
        !(B.evaluator && B.evaluator->GetAcceptsGpuDeformPublications())) {
        B.gpuDeformMode = RigExecGpuDeformMode::Readback;
    }
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        chain.gpu = false;
        chain.gpuReadback = false;
        chain.gpuGroupsDeferred.clear();
        chain.gpuDerivedSteps.clear();
        ReleaseGpuFields(B, c);
    }
    if (B.gpuDeformMode == RigExecGpuDeformMode::Off) {
        return;
    }
    for (size_t c = 0; c < B.chains.size(); ++c)
        MarkGpuFields(B, c);
    const bool shader = B.gpuDeformMode == RigExecGpuDeformMode::Shader;
    // Asked only when a chain ends in a delta mush: asking starts the device.
    bool mushAsked = false, mushPasses = true;
    const auto runsMush = [&B, &mushAsked, &mushPasses] {
        if (!mushAsked) {
            std::string why;
            mushPasses = RigExecGpuDeformRunsMush(&why);
            if (!mushPasses && B.gpuDeformStats)
                std::fprintf(stderr, "GPUSTATS no delta mush passes: %s\n",
                             why.c_str());
            mushAsked = true;
        }
        return mushPasses;
    };
    // A chain whose points, versions or statuses a step outside it reads
    // must produce them inside the graph, which a GPU chain does not.
    std::vector<char> blocked(B.chains.size(), 0);
    for (const RigExecBakedStep &step : B.steps) {
        const int own = GpuStepChain(B, step);
        for (const RigExecBakedSlotRange &read : step.reads) {
            for (uint32_t slot = read.begin; slot < read.end; ++slot) {
                const int chain = GpuSlotChain(B, read.domain, slot);
                if (chain >= 0 && chain != own)
                    blocked[size_t(chain)] = 1;
            }
        }
    }
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        chain.gpuRefusal.clear();
        if (chain.revisions.empty())
            continue;
        // The first thing that keeps the chain on the CPU, and the mover
        // it is about.
        bool eligible = true;
        const auto refuse =
            [&chain,
             &eligible](const char *why,
                        const RigExecBakedProgramImpl::GeomRevision *revision =
                            nullptr) {
                if (eligible)
                    chain.gpuRefusal =
                        revision ? revision->moverPathText + ": " + why : why;
                eligible = false;
            };
        // An op chain whose every member the device takes, of one vertex
        // group or many; every other chain runs its op steps on the CPU.
        if (blocked[c])
            refuse("a step outside the chain reads its points");
        else if (chain.groupBounds.size() < 2)
            refuse("the chain is not cut into vertex groups");
        for (size_t r = 0; eligible && r < chain.revisions.size(); ++r)
            if (const char *why = DeviceOpMemberRefusal(
                    B, chain, r, !chain.revisions[r].opMush || runsMush()))
                refuse(why, &chain.revisions[r]);
        // A consumer that draws the program runs one pass per point and no
        // other, so a chain that ends in a delta mush is read back for it
        // too.
        const bool readback = !shader || (!chain.revisions.empty() &&
                                          chain.revisions.back().opMush);
        for (const auto &revision : chain.revisions) {
            // A current-phase weight field or a snapshot reads the points
            // entering a revision.
            if (revision.snapshotAfter)
                refuse("a snapshot reads the points after it", &revision);
            if (revision.weightCurrentPhase && !MeasuredOnGpu(B, revision))
                refuse("its weight field reads the points entering it",
                       &revision);
            // Sparse samples only: a dense sample's delta is measured
            // against a base the program does not hold.
            for (const auto &channel : revision.blendChannels)
                for (const auto &sample : channel.samples)
                    if (sample.blendShape.IsEmpty())
                        refuse("a dense blend sample", &revision);
        }
        // A shader chain's points never come back: a derived step that
        // reads them all (normals, a surface projector) keeps the chain on
        // the CPU. An extent is measured from a sample.
        for (const auto &derived : chain.derived) {
            if (!readback &&
                (derived.matrixTarget ||
                 derived.revision.op != RigExecRevisionOp::RecomputeExtent))
                refuse("a derived output reads every point of a drawn "
                       "program");
        }
        if (!eligible) {
            if (B.gpuDeformStats && !RigExecFrozenSerialActive())
                std::fprintf(stderr, "GPUSTATS cpu %s: %s\n",
                             RigExecPathText()(chain.target).c_str(),
                             chain.gpuRefusal.c_str());
            ReleaseGpuFields(B, c);
            continue;
        }
        chain.gpu = true;
        chain.gpuReadback = readback;
        chain.gpuGroupsDeferred.assign(chain.groupBounds.size() - 1, 0);
    }
    // The derived steps are indexed at the first boundary: compiling the
    // graph reorders the steps after this.
    B.gpuDerivedIndexed = false;
}

void
RigExecBakedSelectWindowDevices(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    for (auto &chain : B.chains) {
        chain.windowDeviceDerivedSteps.clear();
        chain.windowDeviceSteps.clear();
        for (auto &revision : chain.revisions) {
            revision.windowDevice = false;
            revision.deviceSolving = false;
            revision.devicePending = false;
            revision.deviceTicks.clear();
        }
    }
    if (B.windowedOps.empty() || !RigExecGpuClothEnabled())
        return;
    B.windowDeviceMinPoints = RigExecGpuClothMinPoints();
    // A chain whose points, versions or statuses a step outside it reads
    // must produce them inside the graph, which a boundary solve does not.
    std::vector<char> blocked(B.chains.size(), 0);
    for (const RigExecBakedStep &step : B.steps) {
        const int own = GpuStepChain(B, step);
        for (const RigExecBakedSlotRange &read : step.reads) {
            for (uint32_t slot = read.begin; slot < read.end; ++slot) {
                const int chain = GpuSlotChain(B, read.domain, slot);
                if (chain >= 0 && chain != own)
                    blocked[size_t(chain)] = 1;
            }
        }
    }
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        if (blocked[c] || chain.revisions.empty() || chain.gpu)
            continue;
        RigExecBakedProgramImpl::GeomRevision &last = chain.revisions.back();
        if (!last.opExternal || last.window < 0 ||
            size_t(last.window) >= B.windowedOps.size() ||
            B.windowedOps[size_t(last.window)].feedsWindow) {
            continue;
        }
        const int id =
            B.chainRevisionBegin[c] + int(chain.revisions.size()) - 1;
        std::vector<int> ranges, status;
        for (size_t i = 0; i < B.steps.size(); ++i) {
            const RigExecBakedStep &step = B.steps[i];
            if (GpuStepChain(B, step) != int(c))
                continue;
            if (RigExecBakedDerivedOf(B, step) >= 0) {
                chain.windowDeviceDerivedSteps.push_back(int(i));
                continue;
            }
            std::vector<int> ids;
            switch (step.kind) {
            case RigExecBakedStepKind::OpChainRange:
                RigExecBakedOpStepRevisions(B, step, &ids);
                if (std::find(ids.begin(), ids.end(), id) != ids.end())
                    ranges.push_back(int(i));
                break;
            case RigExecBakedStepKind::OpChainTail:
                status.push_back(int(i));
                break;
            default:
                break;
            }
        }
        if (ranges.empty())
            continue;
        std::sort(ranges.begin(), ranges.end(), [&B](int a, int b) {
            return B.steps[size_t(a)].part < B.steps[size_t(b)].part;
        });
        last.windowDevice = true;
        if (!last.windowCache)
            last.windowCache = std::make_shared<const RigExecGpuDeviceKey>();
        chain.windowDeviceSteps = std::move(ranges);
        chain.windowDeviceSteps.insert(chain.windowDeviceSteps.end(),
                                       status.begin(), status.end());
    }
}

bool
RigExecBakedLendRevisionWindow(RigExecBakedProgramImpl &B, RigExecRunState &run,
                               uint32_t node, int revision, std::string *error)
{
    const auto fail = [&] {
        if (error)
            *error = "op nodes: node " + std::to_string(node) +
                     " keeps no history window";
        return false;
    };
    if (revision < 0 || size_t(revision) >= B.revisionIndex.size())
        return fail();
    const auto &[c, r] = B.revisionIndex[size_t(revision)];
    RigExecBakedProgramImpl::GeomRevision &rev =
        B.chains[size_t(c)].revisions[size_t(r)];
    const int w = rev.window;
    if (w < 0 || size_t(w) >= B.windowedOps.size() ||
        size_t(w) >= B.windowRings.size() ||
        size_t(w) >= B.windowCaptures.size())
        return fail();
    RigExecWindowRun lent;
    lent.ring = &B.windowRings[size_t(w)];
    lent.capture = &B.windowCaptures[size_t(w)];
    if (rev.deviceSolving) {
        lent.solveTicks = &rev.deviceTicks;
        lent.device = rev.deviceOnDevice;
        lent.deviceSolve = &RigExecGpuClothSolveWindow;
        lent.deviceContext = rev.windowCache.get();
    } else {
        lent.captureOnly =
            B.historyTick && !B.windowedOps[size_t(w)].feedsWindow;
        if (rev.windowDevice && !B.historyTick) {
            rev.deviceTicks.clear();
            rev.devicePending = true;
            lent.deferred = &rev.deviceTicks;
        }
    }
    return run.LendWindow(RigExecNodeId(node), lent, error);
}

int
RigExecBakedWindowedRangeRevision(const RigExecBakedProgramImpl &B,
                                  const RigExecBakedStep &step)
{
    const RigExecBakedOpProgram *op = B.opProgram.get();
    if (!op || step.kind != RigExecBakedStepKind::OpChainRange ||
        step.object < 0 ||
        size_t(step.object) >= op->layout.chainDescs.size() || step.part < 0)
        return -1;
    const uint32_t groups = op->layout.chains[size_t(step.object)].Groups();
    if (!groups || uint32_t(step.part) % groups)
        return -1;
    const RigExecChainDesc &desc = op->layout.chainDescs[size_t(step.object)];
    const uint32_t segment = uint32_t(step.part) / groups;
    if (segment >= desc.members.size())
        return -1;
    const RigExecNodeId node = desc.members[segment];
    if (node >= op->layout.nodes.size() ||
        op->layout.nodes[node].op->threading != RigExecOpThreading::Windowed ||
        node >= op->nodeRevision.size())
        return -1;
    return op->nodeRevision[node];
}

namespace {

// The boundary half of a device revision (RigExecBakedSelectWindowDevices):
// the window its chunk body captured, solved on the device -- the CPU kernel
// when none solves it -- through the chunk's own kernel runner, published as
// the chain's points; then the chain's Derived steps again on those points.
void
ResolveWindowDevices(RigExecBakedProgramImpl &B, UsdTimeCode time)
{
    std::vector<int> derived;
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        if (chain.revisions.empty() || !chain.revisions.back().windowDevice ||
            !chain.haveBase) {
            continue;
        }
        const size_t r = chain.revisions.size() - 1;
        RigExecBakedProgramImpl::GeomRevision &revision = chain.revisions[r];
        // The chain published the points entering the solve: its chunk
        // deferred this run, or ChainStatus published again without it.
        const bool republished =
            chain.resultVersion != revision.deviceResultVersion;
        if (!revision.devicePending && !republished)
            continue;
        revision.devicePending = false;
        if (revision.deviceTicks.empty()) {
            revision.deviceResultVersion = chain.resultVersion;
            continue;
        }
        const GfVec3f *points = nullptr;
        size_t count = 0;
        RigExecBakedVersionPoints(chain, r, &revision.wholeEntering, &points,
                                  &count);
        // The chain's op steps again from its windowed member, which now
        // solves the deferred ticks; a failed solve keeps the points that
        // entered it, as the graph published them.
        revision.deviceSolving = true;
        revision.deviceOnDevice = count >= B.windowDeviceMinPoints;
        for (const int i : chain.windowDeviceSteps) {
            RigExecBakedStep &step = B.steps[size_t(i)];
            step.diagnostics.clear();
            if (RigExecBakedIsOpStep(step.kind))
                RigExecBakedRunOpStep(&B, &step);
            else if (step.kind == RigExecBakedStepKind::OpChainTail)
                RigExecBakedRunOpChainTail(&B, &step);
            if (step.failed) {
                step.failed = false;
                step.diagnostics.clear();
                break;
            }
        }
        revision.deviceSolving = false;
        revision.deviceResultVersion = chain.resultVersion;
        derived.insert(derived.end(), chain.windowDeviceDerivedSteps.begin(),
                       chain.windowDeviceDerivedSteps.end());
    }
    for (const int i : derived) {
        RigExecBakedStep &step = B.steps[size_t(i)];
        step.diagnostics.clear();
        RigExecBakedRunOpStep(&B, &step);
    }
}

} // namespace

bool
RigExecBakedWaitsForGpu(const RigExecBakedProgramImpl &B,
                        const RigExecBakedStep &step)
{
    if (step.kind == RigExecBakedStepKind::OpNode) {
        const int f = RigExecBakedWeightFieldOf(B, step);
        return f >= 0 && B.weightFields[size_t(f)].gpuVersion >= 0;
    }
    if (step.kind != RigExecBakedStepKind::OpChainHead || !B.opProgram ||
        step.object < 0 ||
        size_t(step.object) >= B.opProgram->chainRevision.size())
        return false;
    // A revision weighed on the points entering it heads its op chain.
    const int id = B.opProgram->chainRevision[size_t(step.object)];
    if (id < 0 || size_t(id) >= B.revisionIndex.size())
        return false;
    const auto &[c, r] = B.revisionIndex[size_t(id)];
    return MeasuredOnGpu(B, B.chains[size_t(c)].revisions[size_t(r)]);
}

bool
RigExecBakedDeferToGpu(RigExecBakedProgramImpl *program,
                       const RigExecBakedStep &step)
{
    RigExecBakedProgramImpl &B = *program;
    if (B.gpuBoundary)
        return false;
    const bool waits = RigExecBakedWaitsForGpu(B, step);
    if (!waits && step.kind != RigExecBakedStepKind::OpChainHead &&
        step.kind != RigExecBakedStepKind::OpChainRange)
        return false;
    const int c = GpuStepChain(B, step);
    if (c < 0 || !B.chains[size_t(c)].gpu)
        return false;
    RigExecBakedProgramImpl::GeomChain &chain = B.chains[size_t(c)];
    if (waits || step.kind == RigExecBakedStepKind::OpChainHead) {
        chain.gpuPending = true;
        return waits;
    }
    // Range steps of one chain run side by side: each marks its own group.
    const size_t groups = chain.gpuGroupsDeferred.size();
    if (groups && step.part >= 0)
        chain.gpuGroupsDeferred[size_t(step.part) % groups] = 1;
    return true;
}

bool
RigExecBakedResolveGpuChains(RigExecBakedProgramImpl *program, UsdTimeCode time,
                             std::vector<std::string> *diagnostics)
{
    RigExecBakedProgramImpl &B = *program;
    ResolveWindowDevices(B, time);
    if (B.gpuDeformMode != RigExecGpuDeformMode::Off && !B.gpuDerivedIndexed) {
        for (auto &chain : B.chains) {
            chain.gpuDerivedSteps.clear();
            chain.gpuKeyOps.clear();
            chain.gpuOpSteps.clear();
            chain.gpuOpNodes.clear();
            chain.gpuOpCandidates.clear();
            chain.gpuOpWeights.clear();
        }
        for (size_t i = 0; i < B.steps.size(); ++i) {
            const RigExecBakedStep &step = B.steps[i];
            const int chain = GpuStepChain(B, step);
            if (chain < 0 || !B.chains[size_t(chain)].gpu)
                continue;
            if (RigExecBakedDerivedOf(B, step) >= 0) {
                B.chains[size_t(chain)].gpuDerivedSteps.push_back(int(i));
                continue;
            }
            switch (step.kind) {
            case RigExecBakedStepKind::OpChainRange:
            case RigExecBakedStepKind::OpChainTail:
                B.chains[size_t(chain)].gpuOpSteps.push_back(int(i));
                break;
            default:
                // A head after the first may look up points an op chain
                // before it has yet to make.
                if (RigExecBakedWaitsForGpu(B, step) ||
                    B.opProgram->chainRevision[size_t(step.object)] !=
                        B.chainRevisionBegin[size_t(chain)])
                    B.chains[size_t(chain)].gpuOpSteps.push_back(int(i));
                break;
            }
        }
        if (B.opProgram) {
            const RigExecBakedOpProgram &op = *B.opProgram;
            for (size_t c = 0; c < B.chains.size(); ++c) {
                RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
                if (!chain.gpu)
                    continue;
                chain.gpuOpNodes.assign(chain.revisions.size(),
                                        kRigExecInvalidIndex);
                chain.gpuOpCandidates.assign(chain.revisions.size(),
                                             kRigExecInvalidIndex);
                for (size_t n = 0; n < op.nodeRevision.size(); ++n) {
                    const int id = op.nodeRevision[n];
                    const int r = id - B.chainRevisionBegin[c];
                    if (id < 0 || r < 0 || size_t(r) >= chain.revisions.size())
                        continue;
                    // A layered skin is two nodes: the op that makes its
                    // candidate, and the MoverBlend that blends it in. So is
                    // a matrix: the op that makes its transform, outside the
                    // op chain, and the one that deforms.
                    if (RigExecBakedOpNodeRuns(B, uint32_t(n),
                                               rigExecOps::LayeredSkin()) ||
                        RigExecBakedOpNodeRuns(B, uint32_t(n),
                                               rigExecOps::MoverTransform()))
                        chain.gpuOpCandidates[size_t(r)] = uint32_t(n);
                    else if (op.layout.chainOf[n] != kRigExecInvalidIndex)
                        chain.gpuOpNodes[size_t(r)] = uint32_t(n);
                }
                // Fields measured on one version are one sphere: any node.
                chain.gpuOpWeights.assign(chain.revisions.size(),
                                          kRigExecInvalidIndex);
                for (size_t o = 0; o < B.opNodeOrigins.size(); ++o) {
                    const RigExecBakedOpOrigin &origin = B.opNodeOrigins[o];
                    if (origin.family != RigExecBakedOpFamily::WeightField)
                        continue;
                    const auto &field = B.weightFields[size_t(origin.object)];
                    if (field.gpuVersion >= 0 &&
                        B.revisionIndex[size_t(field.consumer)].first == int(c))
                        chain.gpuOpWeights[size_t(field.gpuVersion)] =
                            uint32_t(o);
                }
                if (std::find(chain.gpuOpNodes.begin(), chain.gpuOpNodes.end(),
                              kRigExecInvalidIndex) != chain.gpuOpNodes.end())
                    chain.gpuOpNodes.clear();
            }
        }
        for (uint32_t c = 0; c < B.opGraph->ops.size(); ++c) {
            const RigExecBakedStep &step =
                B.steps[B.opGraph->ops[c].originalIndex];
            if (step.kind != RigExecBakedStepKind::OpChainTail &&
                RigExecBakedDerivedOf(B, step) < 0 &&
                !RigExecBakedWaitsForGpu(B, step))
                continue;
            const int chain = GpuStepChain(B, step);
            if (chain >= 0 && B.chains[size_t(chain)].gpu)
                B.chains[size_t(chain)].gpuKeyOps.push_back(c);
        }
        B.gpuDerivedIndexed = true;
    }
    // The chains whose head or range steps ran this run, translated here
    // from what the head resolved. Side by side, except on a frozen worker.
    std::vector<RigExecBakedProgramImpl::GeomChain *> translate;
    for (auto &chain : B.chains) {
        if (!chain.gpu)
            continue;
        for (char &deferred : chain.gpuGroupsDeferred) {
            chain.gpuPending = chain.gpuPending || deferred;
            deferred = 0;
        }
        if (chain.gpuPending && chain.haveBase) {
            translate.push_back(&chain);
        }
    }
    const auto translateRange = [&B, &translate](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
            TranslateGpuOpChain(B, translate[k]);
    };
    if (translate.size() > 1 && RigExecParallelEvaluationEnabled() &&
        !RigExecFrozenSerialActive()) {
        WorkParallelForN(translate.size(), translateRange, 1);
    } else {
        translateRange(0, translate.size());
    }
    const bool shader = B.gpuDeformMode == RigExecGpuDeformMode::Shader;
    if (!shader && B.gpuDeformMode != RigExecGpuDeformMode::Readback) {
        return true;
    }
    bool ok = !shader || ResolveShaderChains(B, time, diagnostics);
    std::vector<size_t> device, cpu, moved;
    std::vector<RigExecGpuDeformJob> jobs;
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        if (!chain.gpu || !chain.gpuPending)
            continue;
        chain.gpuPending = false;
        if (!chain.haveBase)
            continue;
        const bool unchanged =
            chain.gpuTranslated && chain.haveResult && chain.gpuFrame.layout &&
            chain.gpuFrame.layout->serial == chain.gpuLastSerial &&
            chain.gpuLastBaseVersion == chain.baseVersion &&
            chain.gpuFrame.frame == chain.gpuLastFrame;
        if (unchanged)
            continue;
        if (!chain.gpuTranslated) {
            if (B.gpuDeformStats && !RigExecFrozenSerialActive())
                std::fprintf(stderr, "GPUSTATS refused %s: %s\n",
                             RigExecPathText()(chain.target).c_str(),
                             chain.gpuRefusal.c_str());
            cpu.push_back(c);
            continue;
        }
        chain.gpuScratch.resize(chain.lastBase.size());
        RigExecGpuDeformJob job;
        // The chain's key names its device buffers: a frozen clone holds
        // its chains apart from the live program's.
        job.chain = chain.gpuDeviceKey.Use();
        job.frame = &chain.gpuFrame;
        job.base = reinterpret_cast<const float *>(chain.lastBase.cdata());
        job.baseVersion = chain.baseVersion;
        job.out = reinterpret_cast<float *>(chain.gpuScratch.data());
        jobs.push_back(job);
        device.push_back(c);
    }
    // Nothing to read back among a drawn program's chains.
    if (shader && device.empty() && cpu.empty()) {
        RekeyGpuChains(B, translate);
        return ok;
    }
    const RigExecGpuDeformRunner runner = RigExecGetGpuDeformRunner();
    const auto t0 = std::chrono::steady_clock::now();
    const bool ran = !jobs.empty() && runner && runner(&jobs);
    const auto t1 = std::chrono::steady_clock::now();
    const auto publish = [&B, &moved](size_t c,
                                      const std::vector<GfVec3f> &points) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        chain.spare.clear();
        chain.spare.resize(
            points.size(), [&points](GfVec3f *out, GfVec3f *end) {
                std::uninitialized_copy(points.begin(),
                                        points.begin() + (end - out), out);
            });
        if (!SamePoints(chain.spare, chain.result))
            ++chain.resultVersion;
        chain.result.swap(chain.spare);
        chain.haveResult = true;
        // Not the groups' join: the next join publishes again.
        std::fill(chain.resultIds.begin(), chain.resultIds.end(),
                  RigExecGroupSource());
        if (chain.gpuFrame.layout) {
            chain.gpuLastFrame = chain.gpuFrame.frame;
            chain.gpuLastSerial = chain.gpuFrame.layout->serial;
        }
        chain.gpuLastBaseVersion = chain.baseVersion;
        moved.push_back(c);
    };
    for (size_t j = 0; j < device.size(); ++j) {
        if (ran && jobs[j].ok) {
            publish(device[j], B.chains[device[j]].gpuScratch);
        } else {
            cpu.push_back(device[j]);
        }
    }
    for (const size_t c : cpu) {
        ok = RunGpuOpChainSteps(B, B.chains[c], time, diagnostics) && ok;
        moved.push_back(c);
        // Not this frame's program: the next one deforms again.
        B.chains[c].gpuLastSerial = 0;
    }
    // The derived steps, on the published points, as the graph would have
    // run them after ChainStatus.
    // Each writes only its own target's state, as in the graph, so they run
    // side by side -- except on a frozen worker, which owns one thread.
    std::vector<int> derived;
    for (const size_t c : moved) {
        derived.insert(derived.end(), B.chains[c].gpuDerivedSteps.begin(),
                       B.chains[c].gpuDerivedSteps.end());
    }
    B.gpuBoundary = true;
    const auto runDerived = [&B, &derived](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            RigExecBakedStep &step = B.steps[size_t(derived[k])];
            step.diagnostics.clear();
            RigExecBakedRunOpStep(&B, &step);
        }
    };
    if (derived.size() > 1 && RigExecParallelEvaluationEnabled() &&
        !RigExecFrozenSerialActive()) {
        WorkParallelForN(derived.size(), runDerived, 1);
    } else {
        runDerived(0, derived.size());
    }
    B.gpuBoundary = false;
    RekeyGpuChains(B, translate);
    // Printed by the owning thread only; a frozen worker never prints.
    if (B.gpuDeformStats && !RigExecFrozenSerialActive()) {
        RigExecPathText pathText;
        const auto t2 = std::chrono::steady_clock::now();
        std::fprintf(
            stderr,
            "GPUSTATS device %zu cpu %zu moved %zu run %.3f ms after %.3f ms\n",
            device.size(), cpu.size(), moved.size(),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count());
        for (const size_t c : device)
            std::fprintf(
                stderr,
                "GPUSTATS chain %s builds %zu points %zu ops %zu staticF %zu\n",
                pathText(B.chains[c].target).c_str(),
                B.chains[c].gpuTranslation.LayoutBuilds(),
                B.chains[c].lastBase.size(),
                B.chains[c].gpuFrame.layout
                    ? B.chains[c].gpuFrame.layout->OpCount()
                    : 0,
                B.chains[c].gpuFrame.layout
                    ? B.chains[c].gpuFrame.layout->staticF.size()
                    : 0);
        for (size_t j = 0; j < device.size(); ++j)
            if (!(ran && jobs[j].ok))
                std::fprintf(stderr, "GPUSTATS fallback %s (ran %d)\n",
                             pathText(B.chains[device[j]].target).c_str(),
                             int(ran));
    }
    return ok;
}

} // namespace rigExec
