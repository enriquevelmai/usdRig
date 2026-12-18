#include "rigExecSchema/schemaNames.h"
#include "rigExecScene/geometryProgram.h"
#include "rigExecScene/layeredSkinInputs.h"
#include "rigExecMath/blendLayoutKernel.h"
#include "rigExecMath/blendRangeKernel.h"
#include "rigExec/internal/weightField.h"
#include "rigExec/internal/gpuCloth.h"
#include "rigExec/internal/bakedOpValues.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/bakedBuildContext.h"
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

// The vertex partition.
// A skin revision's per-vertex work is separable -- point i reads the indices
// and weights at i * elementSize, the influence matrices they name and its
// own incoming position, and nothing else -- so a contiguous range of
// vertices is an independent sub-problem whose result is bit-identical to the
// same vertices computed as part of the whole array. What is NOT separable is
// everything around that body, which is why the range is cut here and the
// decisions stay whole.
// The cut is by vertex COUNT and the key follows from it, rather than the
// other way round: the vertex order is the mesh's and is never permuted, so
// two body regions that happen to share a range simply wait for both their
// joints -- and the other ranges still start when their own joints land,
// which is what the whole exercise buys. The schedule report prints |key| per
// chunk so that trade-off is measured per asset rather than assumed.

namespace {

// Natural chunk producer identities are independent of any scheduling order.
using SkinProducerSet = std::vector<std::pair<uint8_t, int>>;

SkinProducerSet
ChunkProducers(const RigExecBakedProgramImpl::GeomRevision &revision,
               const RigExecBakedProgramImpl::GeomChunk &chunk, bool chunked)
{
    SkinProducerSet producers;
    const uint8_t domain = uint8_t(RigExecBakedOwnMatrixDomain(revision));
    const size_t count =
        chunked ? chunk.key.size() : revision.influenceSlots.size();
    for (size_t k = 0; k < count; ++k) {
        const size_t position = chunked ? size_t(chunk.key[k]) : k;
        if (position < revision.influenceSlots.size() &&
            revision.influenceSlots[position] >= 0)
            producers.emplace_back(domain, revision.influenceSlots[position]);
    }
    std::sort(producers.begin(), producers.end());
    producers.erase(std::unique(producers.begin(), producers.end()),
                    producers.end());
    return producers;
}

} // namespace

/// How many points one vertex group of a range chain covers before the cap
/// takes over. Read at Build into groupVertexTarget.
size_t
RigExecBakedGroupVertexTargetFromEnvironment()
{
    const int authored = TfGetenvInt("RIGEXEC_BAKED_GROUP_VERTS", 1024);
    return authored < 1 ? size_t(1) : size_t(authored);
}

/// The most vertex groups one range chain is cut into. Read at Build into
/// groupCap.
size_t
RigExecBakedGroupCapFromEnvironment()
{
    const int authored = TfGetenvInt("RIGEXEC_BAKED_GROUP_CAP",
                                     int(RigExecBakedDefaultGroupCap));
    return authored < 1 ? size_t(1) : size_t(authored);
}

/// Whether a Range revision over a static sparse zero-default weight writes
/// only the groups its indices touch. Read at Build into groupGates.
bool
RigExecBakedGroupGatesFromEnvironment()
{
    return TfGetenvBool("RIGEXEC_BAKED_GROUP_GATES", true);
}

// Build: the geometry half of the program, in program order.

namespace {

RigExecBakedStep &
AddGeometryStep(RigExecBakedProgramImpl *program, RigExecBakedStepKind kind,
                int object, int part = -1)
{
    RigExecBakedStep step;
    step.kind = kind;
    step.object = object;
    step.part = part;
    step.maxDiagnostics = 0;
    program->steps.push_back(std::move(step));
    return program->steps.back();
}

/// Declares the matrices \p revision reads, which are the slots the pose half
/// published for it: the same enumeration the ProviderMatrix steps were
/// created from.
void
DeclareMatrixReads(const RigExecBakedProgramImpl::GeomRevision &revision,
                   RigExecBakedStep *step)
{
    RigExecBakedForEachMatrixRead(
        revision, [step](RigExecBakedSlotDomain domain, int slot) {
            step->reads.push_back(RigExecBakedOne(domain, slot));
        });
}

/// Declares what \p binding can read: each candidate version, or the
/// chain's published points for a final read. The tail is the resolved
/// input, which is prologue state.
void
DeclarePointBindingReads(const RigExecBakedProgramImpl &B,
                         const RigExecBakedPointsBinding &binding,
                         std::vector<RigExecBakedSlotRange> *reads)
{
    RigExecBakedDeclarePointInput(B, binding, reads);
}

/// The frame records an AtPrim transform phase of \p revision can read,
/// for its transform and for each influence entry. Their FrameMatrix steps
/// are the only writers, and all of them are pose steps.
void
DeclareFrameRecordReads(const RigExecBakedProgramImpl::GeomRevision &revision,
                        std::vector<RigExecBakedSlotRange> *reads)
{
    for (const int record : revision.transformRecords) {
        reads->push_back(
            RigExecBakedOne(RigExecBakedSlotDomain::FrameMatrix, record));
    }
    for (const std::vector<int> &records : revision.influenceRecords) {
        for (const int record : records) {
            reads->push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::FrameMatrix, record));
        }
    }
}

/// The point bindings of \p revision: its declared input phases and its
/// blend samples'.
void
DeclareRevisionPointReads(const RigExecBakedProgramImpl &B,
                          const RigExecBakedProgramImpl::GeomRevision &revision,
                          std::vector<RigExecBakedSlotRange> *reads)
{
    for (const RigExecBakedPointsBinding &binding : revision.pointBindings) {
        DeclarePointBindingReads(B, binding, reads);
    }
    for (const RigExecBakedProgramImpl::GeomBlendChannel &channel :
         revision.blendChannels) {
        for (const auto &sample : channel.samples) {
            DeclarePointBindingReads(B, sample.pointBinding, reads);
        }
    }
}

} // namespace

namespace {

/// Resets \p revision to one chunk over the whole array; a Range skin's
/// keys are cut later at its chain's group bounds (KeySkinGroups).
void
PartitionAtBuild(RigExecBakedProgramImpl::GeomRevision *revision)
{
    revision->chunks.assign(1, RigExecBakedProgramImpl::GeomChunk());
    revision->chunked = false;
    revision->partitionCandidates = 0;
    revision->partitionProducerMin = 0;
    revision->partitionProducerMax = 0;
    revision->partitionDistinctReads = 0;
    revision->partitionProducerSets.clear();
    revision->partitionIndices = VtIntArray();
    revision->partitionElementSize = 0;
    revision->partitionIndexCount = 0;
    revision->partitionPointCount = 0;
}

/// The point count Build cuts \p chain's ranges from, read on the owning
/// thread in the prologue's order: the upstream value at the target, else the
/// authored base at Default, else at the earliest time; 0 when none reads.
/// Only the partition depends on it: a run clips the ranges to the count it
/// applies to, and any partition gives a per-point kernel the same bits.
size_t
BuildPointCount(const RigExecBakedProgramImpl &B,
                const RigExecBakedProgramImpl::GeomChain &chain)
{
    const auto upstream = B.upstream.find(chain.target);
    if (upstream != B.upstream.end() &&
        upstream->second.IsHolding<VtVec3fArray>()) {
        return upstream->second.UncheckedGet<VtVec3fArray>().size();
    }
    if (!chain.baseQuery.IsValid()) {
        return 0;
    }
    VtVec3fArray points;
    if (!chain.baseQuery.Get(&points, UsdTimeCode::Default()) ||
        points.empty()) {
        points = VtVec3fArray();
        chain.baseQuery.Get(&points, UsdTimeCode::EarliestTime());
    }
    return points.size();
}

/// How many vertex groups a range chain of \p points points is cut into:
/// the group target and cap, less the trailing groups the ceil-sized bounds
/// would leave empty, so every group is non-empty. Live and Export alike.
size_t
ChainGroupCount(const RigExecBakedProgramImpl &B, size_t points)
{
    size_t groups =
        RigExecPointRangeCount(points, B.groupVertexTarget, B.groupCap);
    while (groups > 1 &&
           RigExecPointRangeBound(points, groups, groups - 1) >= points) {
        --groups;
    }
    return groups;
}

using RolePin = RigExecBakedRolePin;

/// What Build's role classification reads, the way the geometry prologue
/// will read it: the stage, the evaluator's standing interactive overrides
/// and the admitted upstream values (B.upstream). Owning thread, Build only.
struct RoleReads {
    explicit RoleReads(const RigExecBakedProgramImpl &program)
        : B(program),
          exportMode(program.roleMode == RigExecBakedRoleMode::Export)
    {
        if (B.interactiveOverrides) {
            for (const RigExecValueOverride &o : *B.interactiveOverrides) {
                const SdfPath path = o.prim.AppendProperty(
                    o.attribute.IsEmpty() ? o.computation : o.attribute);
                overlay.SetProperty(path, o.value);
                overrides.emplace_back(path, o.value);
            }
        }
    }

    /// Whether a standing override or an admitted upstream value stands on
    /// one of \p hops.
    bool Reaches(const std::vector<SdfPath> &hops) const
    {
        for (const SdfPath &hop : hops) {
            if (B.upstream.count(hop)) {
                return true;
            }
            for (const auto &entry : overrides) {
                if (entry.first == hop) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Whether \p path may never become a file constant: a property-chain
    /// target, an admitted upstream path or a path the bake keeps listed.
    bool KeptListed(const SdfPath &path) const
    {
        return B.chainTargets.count(path) || B.upstream.count(path) ||
               B.exportKeep.count(path);
    }

    /// Live: key \p k's read cannot move with the time -- no hop varies or
    /// holds a time sample, so an animated method or space is never pinned --
    /// and its walk meets no value the region computes.
    bool Pinnable(const RigExecBakedPathLeaves &leaves, int k) const
    {
        if (k < 0 || size_t(k) >= leaves.decl.keys.size() ||
            size_t(k) >= leaves.hops.size()) {
            return false;
        }
        if (size_t(k) < leaves.walks.size() && leaves.walks[size_t(k)] >= 0) {
            return false;
        }
        if (RigExecBakedLeafVaryingNow(B, leaves, size_t(k))) {
            return false;
        }
        for (const SdfPath &hop : leaves.hops[size_t(k)]) {
            if (const UsdAttribute a = B.stage->GetAttributeAtPath(hop)) {
                if (a.ValueMightBeTimeVarying() || a.GetNumTimeSamples() > 0) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Export: pinnable, a walk of exactly the head (no connection), and
    /// never kept listed.
    bool Bakeable(const RigExecBakedPathLeaves &leaves, int k) const
    {
        if (!Pinnable(leaves, k)) {
            return false;
        }
        const std::vector<SdfPath> &hops = leaves.hops[size_t(k)];
        const SdfPath &head = leaves.decl.keys[size_t(k)].path;
        if (hops.size() > 1 || (hops.size() == 1 && hops[0] != head) ||
            KeptListed(head)) {
            return false;
        }
        const UsdAttribute &a = size_t(k) < leaves.attributes.size()
                                    ? leaves.attributes[size_t(k)]
                                    : UsdAttribute();
        return !(a && a.HasAuthoredConnections());
    }

    /// The rule of the mode Build runs in.
    bool Usable(const RigExecBakedPathLeaves &leaves, int k) const
    {
        return exportMode ? Bakeable(leaves, k) : Pinnable(leaves, k);
    }

    /// Key \p k's value as the prologue will sample it. A usable key does not
    /// vary, so Default reads what every time reads.
    TfToken Token(const RigExecBakedPathLeaves &leaves, int k) const
    {
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<TfToken>() ? value.UncheckedGet<TfToken>()
                                          : TfToken();
    }

    /// Key \p k's value, sampled as Token samples.
    VtValue Value(const RigExecBakedPathLeaves &leaves, int k) const
    {
        return RigExecSampleRevisionLeaf(leaves.decl.keys[size_t(k)],
                                         leaves.attributes[size_t(k)], &overlay,
                                         UsdTimeCode::Default(), &B.upstream);
    }

    /// Key \p k's int array, sampled as Token samples; empty for k < 0.
    VtIntArray Ints(const RigExecBakedPathLeaves &leaves, int k) const
    {
        if (k < 0) {
            return VtIntArray();
        }
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<VtIntArray>() ? value.UncheckedGet<VtIntArray>()
                                             : VtIntArray();
    }

    /// Key \p k's float array, sampled as Token samples; empty for k < 0.
    VtFloatArray Floats(const RigExecBakedPathLeaves &leaves, int k) const
    {
        if (k < 0) {
            return VtFloatArray();
        }
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<VtFloatArray>()
                   ? value.UncheckedGet<VtFloatArray>()
                   : VtFloatArray();
    }

    /// Key \p k's int, sampled as Token samples; \p fallback when it holds
    /// none.
    int Int(const RigExecBakedPathLeaves &leaves, int k, int fallback) const
    {
        if (k < 0) {
            return fallback;
        }
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<int>() ? value.UncheckedGet<int>() : fallback;
    }

    /// Key \p k's Vec3i, sampled as Token samples; \p fallback when it holds
    /// none.
    GfVec3i Vec3i(const RigExecBakedPathLeaves &leaves, int k,
                  const GfVec3i &fallback) const
    {
        if (k < 0) {
            return fallback;
        }
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<GfVec3i>() ? value.UncheckedGet<GfVec3i>()
                                          : fallback;
    }

    /// Key \p k's float, sampled as Token samples; \p fallback when it
    /// holds none.
    float Float(const RigExecBakedPathLeaves &leaves, int k,
                float fallback) const
    {
        if (k < 0) {
            return fallback;
        }
        const VtValue value = RigExecSampleRevisionLeaf(
            leaves.decl.keys[size_t(k)], leaves.attributes[size_t(k)], &overlay,
            UsdTimeCode::Default(), &B.upstream);
        return value.IsHolding<float>() ? value.UncheckedGet<float>()
                                        : fallback;
    }

    const RigExecBakedProgramImpl &B;
    const bool exportMode;
    RigExecResolvedInputs overlay;
    std::vector<std::pair<SdfPath, VtValue>> overrides;
};

/// A skin mover's layout arrays as PartitionAtBuild reads them, at Default;
/// false when they cannot be cut.
bool
ReadSkinLayoutAtBuild(const RigExecBakedProgramImpl::GeomRevision &revision,
                      VtIntArray *indices, int *elementSize)
{
    *elementSize = 1;
    if (!revision.moverPrim) {
        return false;
    }
    if (const UsdAttribute a = revision.moverPrim.GetAttribute(
            RigExecBakedGeometryTokens->jointIndices)) {
        a.Get(indices, UsdTimeCode::Default());
    }
    if (const UsdAttribute a = revision.moverPrim.GetAttribute(
            RigExecBakedGeometryTokens->elementSize)) {
        a.Get(elementSize, UsdTimeCode::Default());
    }
    return *elementSize >= 1 && !indices->empty() &&
           indices->size() % size_t(*elementSize) == 0;
}

void
KeySkinGroups(RigExecBakedProgramImpl::GeomRevision *revision,
              const std::vector<int> &bounds)
{
    using GeomChunk = RigExecBakedProgramImpl::GeomChunk;
    const VtIntArray indices = revision->partitionIndices;
    const int elementSize = revision->partitionElementSize;
    const size_t slots = size_t(elementSize);
    const size_t layoutPoints = indices.size() / slots;
    const size_t influences = revision->influenceSlots.size();
    std::vector<GeomChunk> chunks(bounds.size() - 1);
    std::vector<char> claimed(influences, 0);
    for (size_t g = 0; g + 1 < bounds.size(); ++g) {
        GeomChunk &chunk = chunks[g];
        chunk.begin = bounds[g];
        chunk.end = bounds[g + 1];
        const size_t end = std::min(size_t(chunk.end), layoutPoints);
        for (size_t point = size_t(chunk.begin); point < end; ++point) {
            for (size_t slot = 0; slot < slots; ++slot) {
                const int index = indices.cdata()[point * slots + slot];
                if (index < 0 || size_t(index) >= influences ||
                    claimed[size_t(index)]) {
                    continue;
                }
                claimed[size_t(index)] = 1;
                chunk.key.push_back(index);
            }
        }
        std::sort(chunk.key.begin(), chunk.key.end());
        for (const int index : chunk.key) {
            claimed[size_t(index)] = 0;
        }
        chunk.ok = false;
        chunk.keyChanged = false;
    }
    revision->chunks = std::move(chunks);
    revision->chunked = true;
    revision->partitionIndexCount = indices.size();
    revision->partitionPointCount = layoutPoints;
    revision->partitionCandidates = revision->chunks.size();
    revision->partitionProducerSets.clear();
    std::set<SkinProducerSet> distinct;
    int producerMin = -1, producerMax = 0;
    for (const GeomChunk &chunk : revision->chunks) {
        SkinProducerSet producers = ChunkProducers(*revision, chunk, true);
        const int count = int(producers.size());
        producerMin = producerMin < 0 ? count : std::min(producerMin, count);
        producerMax = std::max(producerMax, count);
        distinct.insert(producers);
        revision->partitionProducerSets.push_back(std::move(producers));
    }
    revision->partitionProducerMin = std::max(0, producerMin);
    revision->partitionProducerMax = producerMax;
    revision->partitionDistinctReads = distinct.size();
}

bool
ClassifyRevision(const RoleReads &reads,
                 RigExecBakedProgramImpl::GeomRevision *revision,
                 std::vector<SdfPath> *pinned)
{
    using Role = RigExecRevisionLeafRole;
    const RigExecBakedPathLeaves &leaves = revision->leaves;
    const auto pinToken = [&](int k, const TfToken &token) {
        RolePin pin;
        pin.kind = RolePin::Kind::LeafToken;
        pin.leaf = k;
        pin.token = token;
        revision->pins.push_back(pin);
    };
    switch (revision->op) {
    case RigExecRevisionOp::Matrix:
        return true;
    case RigExecRevisionOp::Wire:
        return revision->binding.phases.empty();
    case RigExecRevisionOp::Lattice: {
        const int evaluation = leaves.decl.Role(Role::LatticeEvaluation);
        if (!reads.Usable(leaves, evaluation)) {
            return false;
        }
        const TfToken value = reads.Token(leaves, evaluation);
        pinToken(evaluation, value);
        if (value != RigExecBakedGeometryTokens->legacyLattice) {
            return false;
        }
        const int divisions = leaves.decl.Role(Role::Divisions);
        if (!revision->binding.phases.empty() || divisions < 0 ||
            size_t(divisions) >= leaves.hops.size() ||
            !reads.Usable(leaves, divisions) ||
            reads.Reaches(leaves.hops[size_t(divisions)])) {
            return false;
        }
        RolePin pin;
        pin.kind = RolePin::Kind::NoLayoutOverride;
        pin.leaf = divisions;
        revision->pins.push_back(pin);
        if (reads.exportMode) {
            pinned->push_back(leaves.decl.keys[size_t(evaluation)].path);
            pinned->push_back(leaves.decl.keys[size_t(divisions)].path);
        }
        return true;
    }
    case RigExecRevisionOp::BlendShape: {
        const int space = leaves.decl.Role(Role::DeltaSpace);
        if (!reads.Pinnable(leaves, space) ||
            !revision->binding.phases.empty()) {
            return false;
        }
        for (const auto &channel : revision->blendChannels)
            for (const auto &sample : channel.samples)
                if (sample.pointBinding.id >= 0)
                    return false;
        const TfToken value = reads.Token(leaves, space);
        pinToken(space, value);
        return value == RigExecBakedGeometryTokens->targetSpace;
    }
    case RigExecRevisionOp::Skin: {
        const int method = leaves.decl.Role(Role::SkinningMethod);
        const int jointIndices = leaves.decl.Role(Role::JointIndices);
        const int size = leaves.decl.Role(Role::ElementSize);
        const int jointWeights = leaves.decl.Role(Role::JointWeights);
        if (!revision->skinTopologyFixed ||
            !RigExecSkinLayoutTopologyIsFixed(revision->moverPrim) ||
            !reads.Usable(leaves, method)) {
            return false;
        }
        for (const int k : {jointIndices, size, jointWeights}) {
            if (k < 0 || size_t(k) >= leaves.hops.size() ||
                reads.Reaches(leaves.hops[size_t(k)]) ||
                !reads.Usable(leaves, k)) {
                return false;
            }
        }
        const TfToken value = reads.Token(leaves, method);
        pinToken(method, value);
        VtIntArray indices;
        int elementSize = 1;
        if (!ReadSkinLayoutAtBuild(*revision, &indices, &elementSize)) {
            revision->opSkinError = "rigExec:jointIndices does not hold "
                                    "rigExec:elementSize entries per point";
            return false;
        }
        if (value != RigExecBakedGeometryTokens->classicLinear &&
            value != RigExecBakedGeometryTokens->dualQuaternion) {
            revision->opSkinError = "rigExec:skinningMethod '" +
                                    value.GetString() +
                                    "' is not classicLinear or dualQuaternion";
            return false;
        }
        for (const int k : {jointIndices, size, jointWeights}) {
            RolePin pin;
            pin.kind = RolePin::Kind::NoLayoutOverride;
            pin.leaf = k;
            revision->pins.push_back(pin);
        }
        if (reads.exportMode) {
            for (const int k : {method, jointIndices, size, jointWeights}) {
                pinned->push_back(leaves.decl.keys[size_t(k)].path);
            }
        }
        revision->partitionIndices = indices;
        revision->partitionElementSize = elementSize;
        return true;
    }
    case RigExecRevisionOp::Smooth: {
        const int counts = leaves.decl.Role(Role::TopologyCounts);
        const int indices = leaves.decl.Role(Role::TopologyIndices);
        for (const int k : {counts, indices}) {
            if (k < 0 || size_t(k) >= leaves.hops.size() ||
                !reads.Usable(leaves, k) ||
                reads.Reaches(leaves.hops[size_t(k)])) {
                return false;
            }
        }
        for (const int k : {counts, indices}) {
            RolePin pin;
            pin.kind = RolePin::Kind::NoLayoutOverride;
            pin.leaf = k;
            revision->pins.push_back(pin);
            if (reads.exportMode) {
                pinned->push_back(leaves.decl.keys[size_t(k)].path);
            }
        }
        return true;
    }
    case RigExecRevisionOp::DeltaMush: {
        if (!revision->binding.phases.empty()) {
            return false;
        }
        const std::array<int, 4> keys = {
            leaves.decl.Role(Role::TopologyCounts),
            leaves.decl.Role(Role::TopologyIndices),
            leaves.decl.Role(Role::MushEdges), leaves.decl.scalarBegin};
        for (size_t j = 0; j < keys.size(); ++j) {
            const int k = keys[j];
            if (k < 0 && j == 2) {
                continue;
            }
            if (k < 0 || size_t(k) >= leaves.hops.size() ||
                !reads.Usable(leaves, k) ||
                reads.Reaches(leaves.hops[size_t(k)])) {
                return false;
            }
        }
        // inputs:inwardConstraint and inputs:outwardConstraint, pinned at
        // zero: a constrained mush reads every point from each group
        // (RigExecDeltaMushGroupReads), so it runs whole.
        const std::array<int, 2> constraints = {leaves.decl.scalarBegin + 5,
                                                leaves.decl.scalarBegin + 6};
        for (const int k : constraints) {
            if (size_t(k) >= leaves.hops.size() || !reads.Usable(leaves, k) ||
                reads.Reaches(leaves.hops[size_t(k)])) {
                return false;
            }
            const VtValue held = reads.Value(leaves, k);
            if (held.IsHolding<float>() && held.UncheckedGet<float>() != 0) {
                return false;
            }
        }
        for (const int k : {keys[0], keys[1], keys[2], keys[3], constraints[0],
                            constraints[1]}) {
            if (k < 0) {
                continue;
            }
            RolePin pin;
            pin.kind = RolePin::Kind::NoLayoutOverride;
            pin.leaf = k;
            revision->pins.push_back(pin);
            if (reads.exportMode) {
                pinned->push_back(leaves.decl.keys[size_t(k)].path);
            }
        }
        return true;
    }
    default:
        return false;
    }
}

bool
TopologyPinned(const RigExecBakedProgramImpl::GeomRevision &revision)
{
    using Role = RigExecRevisionLeafRole;
    const int counts = revision.leaves.decl.Role(Role::TopologyCounts);
    const int indices = revision.leaves.decl.Role(Role::TopologyIndices);
    if (counts < 0 || indices < 0) {
        return false;
    }
    bool countsPinned = false, indicesPinned = false;
    for (const RolePin &pin : revision.pins) {
        if (pin.kind == RolePin::Kind::NoLayoutOverride) {
            countsPinned = countsPinned || pin.leaf == counts;
            indicesPinned = indicesPinned || pin.leaf == indices;
        }
    }
    return countsPinned && indicesPinned;
}

/// The halo of the Range DeltaMush \p revision: per group of \p chain, the
/// other groups holding a point the group's results read, from the topology,
/// edges and iteration count Build reads (the classification pinned them).
/// The graph is the rest builder's own, over rest points that weigh nothing.
/// Returns how many points the groups \p revision writes smooth together.
size_t
BuildMushHalo(const RoleReads &reads,
              const RigExecBakedProgramImpl::GeomChain &chain,
              RigExecBakedProgramImpl::GeomRevision *revision, size_t points)
{
    using Role = RigExecRevisionLeafRole;
    const RigExecBakedPathLeaves &leaves = revision->leaves;
    const size_t groups =
        chain.groupBounds.empty() ? 0 : chain.groupBounds.size() - 1;
    const VtIntArray counts =
        reads.Ints(leaves, leaves.decl.Role(Role::TopologyCounts));
    const VtIntArray indices =
        reads.Ints(leaves, leaves.decl.Role(Role::TopologyIndices));
    const VtIntArray edges =
        reads.Ints(leaves, leaves.decl.Role(Role::MushEdges));
    const int iterations = reads.Int(leaves, leaves.decl.scalarBegin, 10);
    RigExecDeltaMushSettings settings;
    settings.onlySmooth = true;
    settings.edges.assign(edges.cbegin(), edges.cend());
    RigExecDeltaMushRestData<GfVec3f, GfVec3d> graph;
    revision->haloGroups.assign(groups, {});
    size_t smoothed = 0;
    if (RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            std::vector<GfVec3f>(points, GfVec3f(0.0f)),
            std::vector<int>(counts.cbegin(), counts.cend()),
            std::vector<int>(indices.cbegin(), indices.cend()), iterations, 0.5,
            false, 0.0, settings, &graph)) {
        std::vector<int> readList;
        for (size_t g = 0; g < groups; ++g) {
            const size_t begin = size_t(chain.groupBounds[g]);
            const size_t end = size_t(chain.groupBounds[g + 1]);
            if (!RigExecDeltaMushGroupReads(graph, begin, end, &readList)) {
                continue;
            }
            if (revision->groupWritten[g]) {
                smoothed += readList.size();
            }
            for (const int i : readList) {
                const size_t h =
                    size_t(std::upper_bound(chain.groupBounds.begin(),
                                            chain.groupBounds.end(), i) -
                           chain.groupBounds.begin()) -
                    1;
                std::vector<int> &halo = revision->haloGroups[g];
                if (h < groups && h != g &&
                    (halo.empty() || halo.back() != int(h))) {
                    halo.push_back(int(h));
                }
            }
        }
    }
    return smoothed;
}

/// The halo of the Range Smooth \p revision: per group of \p chain, the
/// other groups its points' edge neighbours lie in, from the topology Build
/// reads (the classification pinned it), and its steps' pointer tables.
void
BuildSmoothHalo(const RoleReads &reads,
                const RigExecBakedProgramImpl::GeomChain &chain,
                RigExecBakedProgramImpl::GeomRevision *revision, size_t points)
{
    using Role = RigExecRevisionLeafRole;
    const RigExecBakedPathLeaves &leaves = revision->leaves;
    const VtIntArray counts =
        reads.Ints(leaves, leaves.decl.Role(Role::TopologyCounts));
    const VtIntArray indices =
        reads.Ints(leaves, leaves.decl.Role(Role::TopologyIndices));
    RigExecMeshAdjacency adjacency;
    RigExecBuildMeshAdjacency(points, counts.cdata(), counts.size(),
                              indices.cdata(), indices.size(), &adjacency);
    RigExecSmoothHaloGroups(adjacency, chain.groupBounds,
                            &revision->haloGroups);
}

/// Static sparse weight object \p object's resolved unlisted value -- its
/// defaultWeight, the only read that enters it (types.cpp) -- as the
/// prologue will read it, when a gate may rest on it: the read is pinnable
/// (Live) or a bakeable constant (Export). \p head receives the read's
/// attribute path.
bool
GateDefault(const RoleReads &reads, int object, float *value, SdfPath *head)
{
    const RigExecBakedProgramImpl &B = reads.B;
    if (object < 0 || size_t(object) >= B.weightObjects.size()) {
        return false;
    }
    const RigExecBakedProgramImpl::WeightObject &weight =
        B.weightObjects[size_t(object)];
    if (weight.type != RigExecBakedGeometryTokens->staticWeight ||
        weight.representation !=
            RigExecBakedGeometryTokens->sparseRepresentation) {
        return false;
    }
    const RigExecBakedInput<float> &input = weight.defaultWeight;
    if (input.varying || input.walk >= 0) {
        return false;
    }
    SdfPathVector walk;
    UsdAttribute selected;
    if (input.head) {
        bool viaChain = false, varying = false;
        RigExecBakedClassifyInput<float>(input.head, UsdTimeCode::Default(),
                                         B.chainTargets, &viaChain, &varying,
                                         &selected, &walk);
        if (viaChain || varying) {
            return false;
        }
        *head = input.head.GetPath();
        if (reads.exportMode &&
            (walk.size() > 1 || input.head.HasAuthoredConnections())) {
            return false;
        }
    } else {
        *head = weight.path.AppendProperty(
            RigExecBakedGeometryTokens->weightDefault);
    }
    if (reads.exportMode) {
        if (reads.KeptListed(*head)) {
            return false;
        }
        for (const SdfPath &hop : walk) {
            if (reads.KeptListed(hop)) {
                return false;
            }
        }
    }
    // The value the walk selects -- it does not vary, so Default reads what
    // every time reads -- unless a standing override or upstream value
    // answers first along the walk.
    *value = input.constant;
    const auto number = [value](const VtValue &v) {
        if (v.IsHolding<float>()) {
            *value = v.UncheckedGet<float>();
        } else if (v.IsHolding<double>()) {
            *value = float(v.UncheckedGet<double>());
        } else {
            return false;
        }
        return true;
    };
    VtValue authored;
    if (selected && selected.Get(&authored, UsdTimeCode::Default())) {
        number(authored);
    }
    for (const SdfPath &hop : walk) {
        for (const auto &entry : reads.overrides) {
            if (entry.first == hop) {
                return number(entry.second);
            }
        }
        const auto upstream = B.upstream.find(hop);
        if (upstream != B.upstream.end()) {
            return number(upstream->second);
        }
    }
    return true;
}

/// Gates a Range \p revision: a static sparse weight object with an
/// exactly-zero resolved default the pins can hold, a packet the kernel half
/// (RigExecRevisionGateHolds) admits, and no current-phase or operation-
/// domain weighting. Writes the groups the authored indices inside
/// [0, N0) touch into \p written, pins the default and, in Export, adds its
/// read to \p pinned.
bool
GateRevision(const RoleReads &reads,
             const RigExecBakedProgramImpl::GeomChain &chain,
             RigExecBakedProgramImpl::GeomRevision *revision,
             std::vector<char> *written, std::vector<SdfPath> *pinned)
{
    const RigExecBakedProgramImpl &B = reads.B;
    if (!B.groupGates || revision->weightObject < 0 ||
        revision->weightCurrentPhase || revision->weightOperationDomain) {
        return false;
    }
    float value = 1.0f;
    SdfPath head;
    if (!GateDefault(reads, revision->weightObject, &value, &head) ||
        value != 0.0f) {
        return false;
    }
    const RigExecBakedProgramImpl::WeightObject &weight =
        B.weightObjects[size_t(revision->weightObject)];
    // The packet a run assembles from this object, as far as the gate reads
    // it: the static weight's arrays at the default the pin holds.
    RigExecMoverParameters probe;
    probe.enabled = true;
    probe.valid = true;
    probe.weights.representation = weight.representation;
    probe.weights.rangePolicy = weight.rangePolicy;
    probe.weights.values = weight.values;
    probe.weights.indices = weight.indices;
    probe.weights.defaultWeight = 0.0f;
    probe.weights.valid = true;
    probe.skinningMethod = RigExecBakedGeometryTokens->classicLinear;
    probe.blendSurfaceFrame = false;
    if (!RigExecRevisionGateHolds(revision->op, probe)) {
        return false;
    }
    const std::vector<int> &bounds = chain.groupBounds;
    written->assign(bounds.size() - 1, 0);
    for (const int index : weight.indices) {
        if (index < 0 || size_t(index) >= chain.groupPointCount) {
            continue;
        }
        const size_t g =
            size_t(std::upper_bound(bounds.begin(), bounds.end(), index) -
                   bounds.begin()) -
            1;
        if (g < written->size()) {
            (*written)[g] = 1;
        }
    }
    RolePin pin;
    pin.kind = RolePin::Kind::WeightDefaultZero;
    pin.weightObject = revision->weightObject;
    revision->pins.push_back(pin);
    if (reads.exportMode) {
        pinned->push_back(head);
    }
    return true;
}

/// Whether a Range \p revision runs as op nodes: every Range matrix does.
/// A usable rigExec:weightBlend is pinned, so a change rebuilds, and in
/// Export adds its read to \p pinned, unless \p perFrame; any other is read
/// each frame.
bool
OpMatrixHolds(const RoleReads &reads,
              RigExecBakedProgramImpl::GeomRevision *revision,
              std::vector<SdfPath> *pinned, bool perFrame)
{
    using Role = RigExecRevisionLeafRole;
    revision->opMatrixRadialLeaf = false;
    if (revision->op != RigExecRevisionOp::Matrix) {
        return false;
    }
    const RigExecBakedPathLeaves &leaves = revision->leaves;
    const int blend = leaves.decl.Role(Role::WeightBlend);
    if (blend >= 0 && (perFrame || !reads.Usable(leaves, blend))) {
        revision->opMatrixRadial = false;
        revision->opMatrixRadialLeaf = true;
        return true;
    }
    const TfToken token = blend >= 0 ? reads.Token(leaves, blend) : TfToken();
    revision->opMatrixRadial = token == RigExecBakedGeometryTokens->radial;
    if (blend >= 0) {
        RolePin pin;
        pin.kind = RolePin::Kind::LeafToken;
        pin.leaf = blend;
        pin.token = token;
        revision->pins.push_back(pin);
        if (reads.exportMode) {
            pinned->push_back(leaves.decl.keys[size_t(blend)].path);
        }
    }
    return true;
}

/// Makes the Range blend shape \p revision a BlendShape op over what Build
/// reads: each sample's activation, dense points or sparse layout, pinned
/// here when it cannot move and otherwise (or \p perFrame) looked up each
/// frame, and per
/// channel the vertex groups its samples can reach. What Build finds invalid
/// is kept in opBlendError, which fails the compile.
void
KeyBlendChannels(const RoleReads &reads,
                 const RigExecBakedProgramImpl::GeomChain &chain, size_t points,
                 RigExecBakedProgramImpl::GeomRevision *revision,
                 std::vector<SdfPath> *pinned, bool perFrame)
{
    using OpSample = RigExecBakedProgramImpl::GeomRevision::OpBlendSample;
    const RigExecBakedProgramImpl &B = reads.B;
    const RigExecBakedPathLeaves &leaves = revision->leaves;
    const size_t groups = chain.groupBounds.size() - 1;
    // A sparse shape's layout stays pinned when it cannot move.
    const auto pinnable = [&](int k) {
        return k >= 0 && size_t(k) < leaves.hops.size() &&
               reads.Usable(leaves, k) &&
               !reads.Reaches(leaves.hops[size_t(k)]);
    };
    const auto fixed = [&](int k) { return !perFrame && pinnable(k); };
    const auto fail = [&](const char *why) {
        if (revision->opBlendError.empty())
            revision->opBlendError = why;
    };
    std::vector<std::vector<OpSample>> samples(revision->blendChannels.size());
    std::vector<std::vector<uint32_t>> reached(revision->blendChannels.size());
    std::vector<int> pins;
    bool live = false;
    int flat = 0, targets = 0, sparse = 0;
    for (const auto &channel : revision->blendChannels)
        for (const auto &sample : channel.samples)
            live = live || !fixed(sample.activationLeaf);
    for (size_t c = 0; c < revision->blendChannels.size(); ++c) {
        const auto &channel = revision->blendChannels[c];
        if (channel.samples.empty())
            fail("a blend channel has no samples");
        std::vector<char> touches(groups, 0);
        for (size_t s = 0; s < channel.samples.size(); ++s) {
            const auto &sample = channel.samples[s];
            OpSample op;
            op.flat = flat++;
            if (!live) {
                op.activation =
                    reads.Float(leaves, sample.activationLeaf,
                                RigExecBlendSampleData().activation);
                if (!std::isfinite(op.activation) || op.activation <= 0.0f)
                    fail("a blend sample's activation is not finite and "
                         "above zero");
                pins.push_back(sample.activationLeaf);
            }
            if (!sample.blendShape.IsEmpty()) {
                if (!sample.shapeValid)
                    fail("a blend sample names no BlendShape");
                if (sample.layoutRefused || !fixed(sample.indicesLeaf) ||
                    !fixed(sample.offsetsLeaf)) {
                    op.sparse = sparse++;
                    std::fill(touches.begin(), touches.end(), 1);
                    samples[c].push_back(std::move(op));
                    continue;
                }
                const auto indices = reads.Ints(leaves, sample.indicesLeaf);
                const auto value = RigExecSampleRevisionLeaf(
                    leaves.decl.keys[size_t(sample.offsetsLeaf)],
                    leaves.attributes[size_t(sample.offsetsLeaf)],
                    &reads.overlay, UsdTimeCode::Default(), &B.upstream);
                const auto offsets = value.IsHolding<VtVec3fArray>()
                                         ? value.UncheckedGet<VtVec3fArray>()
                                         : VtVec3fArray();
                auto layout = std::make_shared<RigExecBlendSampleLayout>();
                if (!RigExecBuildGeometryBlendLayout(offsets, indices, points,
                                                     layout.get()) ||
                    !layout->valid || layout->pointCount != points)
                    fail("a sparse blend sample does not fit the points");
                revision->blendChannels[c].samples[s].layout = layout;
                op.layout = std::move(layout);
                pins.push_back(sample.indicesLeaf);
                pins.push_back(sample.offsetsLeaf);
                if (indices.empty())
                    std::fill(touches.begin(), touches.end(), 1);
                for (int i : indices)
                    if (i >= 0 && size_t(i) < points)
                        touches[size_t(
                            std::upper_bound(chain.groupBounds.begin(),
                                             chain.groupBounds.end(), i) -
                            chain.groupBounds.begin() - 1)] = 1;
                samples[c].push_back(std::move(op));
                continue;
            }
            std::fill(touches.begin(), touches.end(), 1);
            if (sample.pointBinding.id >= 0 || !fixed(sample.pointsLeaf)) {
                op.target = targets++;
                samples[c].push_back(std::move(op));
                continue;
            }
            const auto value = RigExecSampleRevisionLeaf(
                leaves.decl.keys[size_t(sample.pointsLeaf)],
                leaves.attributes[size_t(sample.pointsLeaf)], &reads.overlay,
                UsdTimeCode::Default(), &B.upstream);
            op.points = value.IsHolding<VtVec3fArray>()
                            ? value.UncheckedGet<VtVec3fArray>()
                            : VtVec3fArray();
            if (op.points.size() != points)
                fail("a dense blend sample does not hold one point per "
                     "point");
            pins.push_back(sample.pointsLeaf);
            samples[c].push_back(std::move(op));
        }
        if (!live) {
            std::stable_sort(samples[c].begin(), samples[c].end(),
                             [](const OpSample &a, const OpSample &b) {
                                 return a.activation < b.activation;
                             });
            for (size_t s = 1; s < samples[c].size(); ++s)
                if (samples[c][s].activation == samples[c][s - 1].activation)
                    fail("two blend samples of a channel share an "
                         "activation");
        }
        for (size_t g = 0; g < groups; ++g)
            if (touches[g])
                reached[c].push_back(uint32_t(g));
    }
    // The delta space is a compiled rig key: a change rebuilds. Carrying
    // the deltas on the surface frames reads every point's neighbours.
    using Role = RigExecRevisionLeafRole;
    const int space = leaves.decl.Role(Role::DeltaSpace);
    const TfToken spaceValue = space >= 0
                                   ? reads.Token(leaves, space)
                                   : RigExecBakedGeometryTokens->targetSpace;
    if (spaceValue != RigExecBakedGeometryTokens->targetSpace &&
        spaceValue != RigExecBakedGeometryTokens->surfaceFrame)
        fail("rigExec:deltaSpace names neither target nor surfaceFrame");
    if (space >= 0 && std::none_of(revision->pins.begin(), revision->pins.end(),
                                   [space](const RolePin &pin) {
                                       return pin.kind ==
                                                  RolePin::Kind::LeafToken &&
                                              pin.leaf == space;
                                   })) {
        RolePin pin;
        pin.kind = RolePin::Kind::LeafToken;
        pin.leaf = space;
        pin.token = spaceValue;
        revision->pins.push_back(pin);
    }
    revision->opBlendSurfaceFrame =
        spaceValue == RigExecBakedGeometryTokens->surfaceFrame;
    revision->opWhole = revision->opBlendSurfaceFrame;
    if (revision->opWhole)
        for (auto &channel : reached) {
            channel.resize(groups);
            for (size_t g = 0; g < groups; ++g)
                channel[g] = uint32_t(g);
        }
    revision->blendChunked = true;
    revision->opBlendLiveActivations = live;
    revision->opBlendSamples = std::move(samples);
    revision->blendChannelGroups = std::move(reached);
    for (const int k : pins) {
        RolePin pin;
        pin.kind = RolePin::Kind::NoLayoutOverride;
        pin.leaf = k;
        revision->pins.push_back(pin);
        if (reads.exportMode)
            pinned->push_back(leaves.decl.keys[size_t(k)].path);
    }
}

/// Whether opExternal \p revision is a layered skin the device program
/// skins as one entry: from the points entering it or the chain's base,
/// carried by no transform. Its element size, method and useBaseInput are
/// the inputs its binder pins.
void
ClassifyLayeredSkin(RigExecBakedProgramImpl::GeomRevision *revision)
{
    using namespace layeredSkinInputs;
    revision->opLayeredSkin = false;
    const std::vector<VtValue> &pinned = revision->opExternalPinnable;
    if (revision->binding.externalSchema.GetString() !=
            SchemaTypeName::RigExecLayeredSkinMover ||
        pinned.size() != kInputCount ||
        !pinned[kElementSize].IsHolding<int>() ||
        !pinned[kUseBaseInput].IsHolding<bool>() ||
        !pinned[kTransformInput].IsHolding<bool>())
        return;
    const VtValue &method = pinned[kSkinningMethod];
    const std::string name =
        method.IsHolding<TfToken>() ? method.UncheckedGet<TfToken>().GetString()
        : method.IsHolding<std::string>() ? method.UncheckedGet<std::string>()
                                          : std::string();
    const bool dualQuat = name == SchemaValueText::dualQuaternion;
    if ((!dualQuat && name != SchemaValueText::classicLinear) ||
        pinned[kTransformInput].UncheckedGet<bool>())
        return;
    revision->opLayeredSkin = true;
    revision->opLayeredSkinElementSize =
        pinned[kElementSize].UncheckedGet<int>();
    revision->opLayeredSkinDualQuat = dualQuat;
    revision->opLayeredSkinFromBase =
        pinned[kUseBaseInput].UncheckedGet<bool>();
}

void
AssignChainRoles(RigExecBakedProgramImpl *program, const RoleReads &reads,
                 RigExecBakedProgramImpl::GeomChain *chain, size_t points)
{
    RigExecBakedProgramImpl &B = *program;
    const size_t cut = ChainGroupCount(B, points);
    const bool split = cut >= 2;
    const size_t groups = split ? cut : 1;
    chain->groupBounds.clear();
    chain->groupPointCount = 0;
    chain->baseOwner.reset();
    chain->baseGroups.clear();
    chain->resultIds.clear();
    chain->spareIds.clear();
    std::vector<std::vector<SdfPath>> pinned(chain->revisions.size());
    for (size_t r = 0; r < chain->revisions.size(); ++r) {
        RigExecBakedProgramImpl::GeomRevision &revision = chain->revisions[r];
        revision.opMatrix = false;
        revision.opSmooth = false;
        revision.opSmoothCounts = VtIntArray();
        revision.opSmoothIndices = VtIntArray();
        revision.opMush = false;
        revision.opMushCounts = VtIntArray();
        revision.opMushIndices = VtIntArray();
        revision.opMushEdges = VtIntArray();
        revision.opLattice = false;
        revision.opWire = false;
        revision.opSurfaceTopologyFixed = false;
        revision.opSurfaceCounts = VtIntArray();
        revision.opSurfaceIndices = VtIntArray();
        revision.opSurfaceTriangles = VtIntArray();
        revision.opWhole = false;
        revision.opExternal = false;
        revision.opLayeredSkin = false;
        revision.opExternalPinnable.clear();
        revision.opExternalSampled.clear();
        revision.blendChunked = false;
        revision.opSkin = false;
        revision.opSkinError.clear();
        revision.opSkinWeights = VtFloatArray();
        revision.groupWritten.clear();
        revision.enteringWriter.clear();
        revision.groups.clear();
        revision.groupIds.clear();
        revision.haloGroups.clear();
        revision.pins.clear();
        revision.surfaceCache.PinTopology(false);
        PartitionAtBuild(&revision);
        if (!split && revision.op != RigExecRevisionOp::Skin) {
            revision.opWhole = revision.op != RigExecRevisionOp::Matrix &&
                               revision.op != RigExecRevisionOp::BlendShape;
            continue;
        }
        const bool smooth = revision.op == RigExecRevisionOp::Smooth;
        const bool mush = revision.op == RigExecRevisionOp::DeltaMush;
        const bool surface = revision.op == RigExecRevisionOp::SurfaceProject;
        const auto rebuildOn = [&B](const SdfPath &path) {
            if (path.IsPropertyPath()) {
                B.rebuild.insert(path);
                B.named.insert(path);
                B.prims.insert(path.GetPrimPath());
            }
        };
        for (const RigExecRevisionLeafRole role :
             {RigExecRevisionLeafRole::SkinningMethod,
              RigExecRevisionLeafRole::JointIndices,
              RigExecRevisionLeafRole::JointWeights,
              RigExecRevisionLeafRole::ElementSize,
              RigExecRevisionLeafRole::DeltaSpace,
              RigExecRevisionLeafRole::LatticeEvaluation,
              RigExecRevisionLeafRole::TopologyCounts,
              RigExecRevisionLeafRole::TopologyIndices,
              RigExecRevisionLeafRole::MushEdges,
              RigExecRevisionLeafRole::SnapTriangles}) {
            const bool topology =
                role == RigExecRevisionLeafRole::TopologyCounts ||
                role == RigExecRevisionLeafRole::TopologyIndices;
            if ((topology && !smooth && !mush && !surface) ||
                (role == RigExecRevisionLeafRole::MushEdges && !mush) ||
                (role == RigExecRevisionLeafRole::SnapTriangles && !surface)) {
                continue;
            }
            const int k = revision.leaves.decl.Role(role);
            if (k >= 0) {
                rebuildOn(revision.leaves.decl.keys[size_t(k)].path);
            }
        }
        if (mush && revision.leaves.decl.scalarBegin >= 0) {
            for (const int scalar : {0, 5, 6}) {
                rebuildOn(
                    revision.leaves.decl
                        .keys[size_t(revision.leaves.decl.scalarBegin + scalar)]
                        .path);
            }
        }
        if (!ClassifyRevision(reads, &revision, &pinned[r])) {
            revision.pins.clear();
            pinned[r].clear();
            revision.opWhole = true;
        }
    }
    if (chain->revisions.empty()) {
        return;
    }
    chain->groupPointCount = points;
    chain->groupBounds.resize(groups + 1);
    for (size_t g = 0; g <= groups; ++g) {
        chain->groupBounds[g] = int(RigExecPointRangeBound(points, groups, g));
    }
    chain->baseGroups.resize(groups);
    chain->resultIds.assign(groups, RigExecGroupSource());
    chain->spareIds.assign(groups, RigExecGroupSource());
    std::vector<int> lastWriter(groups, -1);
    for (size_t r = 0; r < chain->revisions.size(); ++r) {
        RigExecBakedProgramImpl::GeomRevision &revision = chain->revisions[r];
        revision.groupWritten.assign(groups, 1);
        const bool skin = revision.op == RigExecRevisionOp::Skin;
        if (skin && !revision.opWhole)
            KeySkinGroups(&revision, chain->groupBounds);
        if (skin && revision.opWhole) {
            revision.opSkin = true;
        } else if (skin) {
            using Role = RigExecRevisionLeafRole;
            const RigExecBakedPathLeaves &leaves = revision.leaves;
            revision.opSkin = true;
            revision.opSkinDualQuat =
                reads.Token(leaves, leaves.decl.Role(Role::SkinningMethod)) ==
                RigExecBakedGeometryTokens->dualQuaternion;
            const VtFloatArray weights =
                reads.Floats(leaves, leaves.decl.Role(Role::JointWeights));
            auto layout = std::make_shared<RigExecSkinTopology>();
            RigExecBuildSkinTopology(
                TfSpan<const int>(revision.partitionIndices.cdata(),
                                  revision.partitionIndices.size()),
                TfSpan<const float>(weights.cdata(), weights.size()),
                revision.partitionElementSize, revision.influenceSlots.size(),
                layout.get());
            revision.partitionTopology = std::move(layout);
            revision.opSkinWeights = weights;
        }
        revision.blendChunked = false;
        revision.opBlendLiveActivations = false;
        revision.opBlendSurfaceFrame = false;
        revision.opBlendError.clear();
        revision.opBlendSamples.clear();
        revision.blendChannelGroups.clear();
        if (revision.op == RigExecRevisionOp::BlendShape)
            KeyBlendChannels(reads, *chain, points, &revision, &pinned[r],
                             !split);
        revision.surfaceCache.PinTopology(TopologyPinned(revision));
        if (!skin || revision.opWhole) {
            revision.chunks.assign(groups,
                                   RigExecBakedProgramImpl::GeomChunk());
            for (size_t g = 0; g < groups; ++g) {
                revision.chunks[g].begin = chain->groupBounds[g];
                revision.chunks[g].end = chain->groupBounds[g + 1];
            }
            revision.chunked = false;
            revision.partitionIndices = VtIntArray();
        }
        if (revision.blendChunked) {
            for (size_t c = 0; c < revision.blendChannelGroups.size(); ++c)
                for (const uint32_t g : revision.blendChannelGroups[c])
                    revision.chunks[g].key.push_back(int(c));
        }
        revision.opExternal =
            revision.op == RigExecRevisionOp::External && revision.opWhole;
        if (revision.opExternal) {
            const RigExecBakedPathLeaves &leaves = revision.leaves;
            const size_t declared = revision.binding.externalInputs.size();
            revision.opExternalPinnable.assign(declared, VtValue());
            revision.opExternalSampled.assign(declared, VtValue());
            for (size_t i = 0; i < declared && leaves.decl.externalBegin >= 0;
                 ++i) {
                const int k = leaves.decl.externalBegin + int(i);
                if (reads.Usable(leaves, k))
                    revision.opExternalSampled[i] = reads.Value(leaves, k);
                if (reads.Usable(leaves, k) && size_t(k) < leaves.hops.size() &&
                    !reads.Reaches(leaves.hops[size_t(k)]))
                    revision.opExternalPinnable[i] = reads.Value(leaves, k);
            }
            ClassifyLayeredSkin(&revision);
        }
        std::vector<char> written;
        const size_t classPins = revision.pins.size();
        const size_t classPaths = pinned[r].size();
        if (split && !revision.opExternal &&
            !(revision.blendChunked && revision.opWhole) &&
            !(skin && revision.opWhole) &&
            GateRevision(reads, *chain, &revision, &written, &pinned[r])) {
            revision.groupWritten = std::move(written);
        }
        // Each group smooths the points around it too, a ring more per
        // iteration. When that is kRigExecBakedWholeMushPasses times the mesh
        // or more, the mush runs whole: in live and export alike, so both
        // bake the same steps. The halo is built either way, since the groups
        // that stay read it.
        const size_t smoothed =
            revision.op == RigExecRevisionOp::DeltaMush && !revision.opWhole
                ? BuildMushHalo(reads, *chain, &revision, points)
                : 0;
        if (RigExecBakedMushRunsWhole(smoothed, points)) {
            revision.opWhole = true;
            revision.haloGroups.clear();
            // What the classification pinned; the gate's own pin stays.
            revision.pins.erase(revision.pins.begin(),
                                revision.pins.begin() + classPins);
            pinned[r].erase(pinned[r].begin(), pinned[r].begin() + classPaths);
            revision.surfaceCache.PinTopology(false);
        }
        revision.opMatrix = OpMatrixHolds(reads, &revision, &pinned[r], !split);
        revision.opSmooth = revision.op == RigExecRevisionOp::Smooth;
        if (revision.opSmooth && !revision.opWhole) {
            using Role = RigExecRevisionLeafRole;
            revision.opSmoothCounts =
                reads.Ints(revision.leaves,
                           revision.leaves.decl.Role(Role::TopologyCounts));
            revision.opSmoothIndices =
                reads.Ints(revision.leaves,
                           revision.leaves.decl.Role(Role::TopologyIndices));
        }
        revision.opMush = revision.op == RigExecRevisionOp::DeltaMush;
        revision.opMushCornerFrames = false;
        if (revision.opMush) {
            using Role = RigExecRevisionLeafRole;
            const RigExecBakedPathLeaves &leaves = revision.leaves;
            const int transport = leaves.decl.Role(Role::MushFrameTransport);
            const int onlySmooth = leaves.decl.Role(Role::OnlySmooth);
            RigExecDeltaMushFrameTransport frames =
                RigExecDeltaMushFrameTransport::Vertex;
            if (transport >= 0)
                RigExecParseDeltaMushFrameTransport(
                    reads.Token(leaves, transport).GetString(), &frames);
            const VtValue smooths =
                onlySmooth >= 0 ? reads.Value(leaves, onlySmooth) : VtValue();
            revision.opMushCornerFrames =
                frames == RigExecDeltaMushFrameTransport::Corner &&
                !(smooths.IsHolding<bool>() && smooths.UncheckedGet<bool>());
        }
        if (revision.opMush && !revision.opWhole) {
            using Role = RigExecRevisionLeafRole;
            const RigExecBakedPathLeaves &leaves = revision.leaves;
            revision.opMushCounts =
                reads.Ints(leaves, leaves.decl.Role(Role::TopologyCounts));
            revision.opMushIndices =
                reads.Ints(leaves, leaves.decl.Role(Role::TopologyIndices));
            revision.opMushEdges =
                reads.Ints(leaves, leaves.decl.Role(Role::MushEdges));
            revision.opMushIterations =
                reads.Int(leaves, leaves.decl.scalarBegin, 10);
        }
        if (revision.op == RigExecRevisionOp::SurfaceProject) {
            using Role = RigExecRevisionLeafRole;
            const RigExecBakedPathLeaves &leaves = revision.leaves;
            const int keys[3] = {leaves.decl.Role(Role::TopologyCounts),
                                 leaves.decl.Role(Role::TopologyIndices),
                                 leaves.decl.Role(Role::SnapTriangles)};
            revision.opSurfaceTopologyFixed = true;
            for (const int k : keys) {
                if (k < 0)
                    continue;
                if (!reads.Pinnable(leaves, k))
                    revision.opSurfaceTopologyFixed = false;
                else
                    pinned[r].push_back(leaves.decl.keys[size_t(k)].path);
            }
            revision.opSurfaceCounts = reads.Ints(leaves, keys[0]);
            revision.opSurfaceIndices = reads.Ints(leaves, keys[1]);
            revision.opSurfaceTriangles = reads.Ints(leaves, keys[2]);
        }
        revision.opLattice = revision.op == RigExecRevisionOp::Lattice;
        if (revision.opLattice && !revision.opWhole) {
            using Role = RigExecRevisionLeafRole;
            const GfVec3i divisions = reads.Vec3i(
                revision.leaves, revision.leaves.decl.Role(Role::Divisions),
                RigExecMoverParameters().divisions);
            revision.opLatticeDivisions = {divisions[0], divisions[1],
                                           divisions[2]};
        }
        revision.opWire = revision.op == RigExecRevisionOp::Wire;
        if (revision.op == RigExecRevisionOp::Smooth && !revision.opWhole) {
            BuildSmoothHalo(reads, *chain, &revision, points);
        }
        B.exportPinnedPaths.insert(pinned[r].begin(), pinned[r].end());
        revision.enteringWriter = lastWriter;
        revision.groups.assign(groups, RigExecGroupState<GfVec3f>());
        revision.groupIds.assign(groups, RigExecGroupSource());
        for (size_t g = 0; g < groups; ++g) {
            if (!revision.groupWritten[g]) {
                continue;
            }
            lastWriter[g] = int(r);
            const size_t size =
                size_t(chain->groupBounds[g + 1] - chain->groupBounds[g]);
            for (auto &own : revision.groups[g].own) {
                own = std::make_shared<std::vector<GfVec3f>>(size);
            }
        }
    }
}

/// Appends RevisionOut reads of `chunkBase + g` for every written group g,
/// one range per run of consecutive written groups.
void
DeclareWrittenGroupReads(const RigExecBakedProgramImpl::GeomRevision &revision,
                         std::vector<RigExecBakedSlotRange> *reads)
{
    const size_t groups = revision.groupWritten.size();
    for (size_t g = 0; g < groups;) {
        if (!revision.groupWritten[g]) {
            ++g;
            continue;
        }
        size_t end = g + 1;
        while (end < groups && revision.groupWritten[end]) {
            ++end;
        }
        reads->push_back(RigExecBakedRange(RigExecBakedSlotDomain::RevisionOut,
                                           revision.chunkBase + int(g),
                                           revision.chunkBase + int(end)));
        g = end;
    }
}

} // namespace

void
RigExecBakedBuildGeometrySteps(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    // A .rigexec runs on the CPU: an export builds no device chain.
    B.gpuDeformMode = B.roleMode == RigExecBakedRoleMode::Export
                          ? RigExecGpuDeformMode::Off
                          : RigExecGpuDeformModeFromEnv();
    B.chainChunkBegin.assign(B.chains.size(), 0);
    B.chainChunkEnd.assign(B.chains.size(), 0);
    B.chunkRevision.clear();
    B.exportPinnedPaths.clear();
    const RoleReads roleReads(B);
    std::vector<int> derivedOps;
    int nextChunk = 0;
    for (size_t c = 0; c < B.chains.size(); ++c) {
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        // The chain's vertex groups, roles, gates and pins: every Range
        // revision of it carries the group bounds as its chunks.
        AssignChainRoles(&B, roleReads, &chain, BuildPointCount(B, chain));
        const size_t groups =
            chain.groupBounds.empty() ? 0 : chain.groupBounds.size() - 1;
        // A chain's base is sampled by its first op chain's head, or by the
        // first revision's Revision-form weight field, which that head reads
        // (RigExecBakedDeclareWeightField).
        const RigExecBakedProgramImpl::GeomRevision *leading =
            chain.revisions.empty() ? nullptr : &chain.revisions[0];
        chain.opHeadInputs =
            !(leading && leading->weightField >= 0 &&
              B.weightFields[size_t(leading->weightField)].form ==
                  RigExecBakedProgramImpl::WeightField::Form::Revision);
        // Revision ids are handed out chain by chain, so one chain's
        // revisions are a contiguous RANGE: point version v of the chain is
        // revision first + v - 1's. The group ids inside them are contiguous
        // for the same reason and at the same grain.
        B.chainChunkBegin[c] = nextChunk;
        const int first = B.chainRevisionBegin[c];
        const int last = B.chainRevisionEnd[c];
        B.revisionFuseStep.resize(size_t(last), -1);
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            RigExecBakedProgramImpl::GeomRevision &revision =
                chain.revisions[r];
            const int id = first + int(r);
            revision.influences.assign(revision.influenceSlots.size(),
                                       GfMatrix4d(1.0));
            revision.rangeRefusals = 0;
            revision.parameters = RigExecMoverParameters();
            revision.parameters.enabled = true;
            revision.parameters.valid = true;
            revision.influencesValid = true;
            revision.status =
                RigExecStatusForParameters(revision.parameters, std::string());
            revision.acceptance = eval::RevisionAcceptance::Applies;
            // RevisionOut ids: the G groups of the revision's op chain members
            // (an unwritten one has no writer and no reader).
            revision.chunkBase = nextChunk;
            nextChunk += int(groups);
            B.revisionChunkBase.push_back(revision.chunkBase);
            B.revisionChunkCount.push_back(int(groups));
            B.chunkRevision.insert(B.chunkRevision.end(), groups, id);
            if (revision.weightField >= 0)
                RigExecBakedAddWeightFieldSteps(&B, revision.weightField,
                                                false);
        }
        B.chainChunkEnd[c] = nextChunk;
        RigExecBakedStep &tail =
            AddGeometryStep(&B, RigExecBakedStepKind::OpChainTail, int(c));
        // A join line and a MoverFailed line per revision at most.
        tail.maxDiagnostics = 2 * chain.revisions.size();
        // A chain no revision moves has no head: its tail samples the base.
        if (chain.revisions.empty()) {
            tail.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::ChainInput, int(c)));
            tail.writes.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::ChainBase, int(c)));
        } else {
            tail.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::ChainBase, int(c)));
        }
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const RigExecBakedProgramImpl::GeomRevision &revision =
                chain.revisions[r];
            const int id = first + int(r);
            tail.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::RevisionPacket, id));
            if (revision.opMatrix)
                tail.reads.push_back(RigExecBakedOne(
                    RigExecBakedSlotDomain::RevisionTransforms, id));
            if (revision.weightObject >= 0)
                tail.reads.push_back(
                    RigExecBakedOne(RigExecBakedSlotDomain::WeightPacket,
                                    revision.weightObject));
            DeclareWrittenGroupReads(revision, &tail.reads);
            for (size_t g = 0; g < groups; ++g)
                if (!revision.groupWritten[g])
                    RigExecBakedDeclareGroupRead(B, int(c), r, g, &tail.reads);
            B.revisionFuseStep[size_t(id)] = int(B.steps.size()) - 1;
        }
        if (last > first) {
            tail.writes.push_back(RigExecBakedRange(
                RigExecBakedSlotDomain::RevisionDone, first, last));
            tail.writes.push_back(RigExecBakedRange(
                RigExecBakedSlotDomain::ChainDirty, first, last));
        }
        tail.writes.push_back(
            RigExecBakedOne(RigExecBakedSlotDomain::ChainPoints, int(c)));
        for (size_t d = 0; d < chain.derived.size(); ++d) {
            RigExecBakedProgramImpl::GeomChain::Derived &derived =
                chain.derived[d];
            const int id = int(B.derivedIndex.size());
            B.derivedIndex.emplace_back(int(c), int(d));
            derived.revision.influences.assign(
                derived.revision.influenceSlots.size(), GfMatrix4d(1.0));
            // An op node keeping the Derived identity, numbered after every
            // revision's weight field.
            derivedOps.push_back(int(B.steps.size()));
            RigExecBakedStep &step =
                AddGeometryStep(&B, RigExecBakedStepKind::OpNode, id);
            step.maxDiagnostics = 1;
            // Final chain points: a derived target describes the geometry
            // as published. The target's own authored base is prologue
            // state, read beside the chain's.
            step.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::ChainPoints, int(c)));
            step.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::DerivedBase, id));
            step.reads.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::ChainBase, int(c)));
            // A derived revision's binding carries phases like any other, so
            // it reads the versions they are bound to. Its fold runs inside
            // this step, so it reads the frame records an AtPrim transform
            // phase names too.
            DeclareRevisionPointReads(B, derived.revision, &step.reads);
            DeclareFrameRecordReads(derived.revision, &step.reads);
            DeclareMatrixReads(derived.revision, &step);
            step.writes.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::DerivedOut, id));
        }
    }
    for (const int at : derivedOps) {
        RigExecBakedStep &step = B.steps[size_t(at)];
        RigExecBakedOpOrigin origin;
        origin.family = RigExecBakedOpFamily::Derived;
        origin.kind = RigExecBakedOpOriginKind::Derived;
        origin.object = step.object;
        step.object = int(B.opNodeOrigins.size());
        B.opNodeOrigins.push_back(origin);
    }
}

// The report.

namespace {

/// Two decimals, so a ratio in the report lines up with the scheduler's.
std::string
Fixed2(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.2f", value);
    return buffer;
}

/// Whether \p step is an op step named by revision \p id.
bool
IsStepOfRevision(const RigExecBakedProgramImpl &B, const RigExecBakedStep &step,
                 int id)
{
    return RigExecBakedRevisionOfOpStep(B, step) == id;
}

/// The cost of revision \p id run one step at a time, and the cost of its
/// longest dependency chain -- the floor the chunks cannot go below however
/// many threads there are. The longest path is taken over the revision's own
/// steps only: an edge leaving the revision is the rest of the frame's
/// business, and what this number answers is "how much of this skin is
/// width and how much is depth".
void
SkinCosts(const RigExecBakedProgramImpl &B, int id, double *serial,
          double *criticalPath)
{
    *serial = 0.0;
    *criticalPath = 0.0;
    // Steps are in topological order, so one forward pass settles the
    // longest path into each of them.
    std::vector<double> through(B.steps.size(), 0.0);
    for (size_t index = 0; index < B.steps.size(); ++index) {
        const RigExecBakedStep &step = B.steps[index];
        if (!IsStepOfRevision(B, step, id)) {
            continue;
        }
        double before = 0.0;
        for (const int pred : step.preds) {
            if (IsStepOfRevision(B, B.steps[size_t(pred)], id)) {
                before = std::max(before, through[size_t(pred)]);
            }
        }
        through[index] = before + step.cost;
        *serial += step.cost;
        *criticalPath = std::max(*criticalPath, through[index]);
    }
}

} // namespace

std::string
RigExecBakedGeometryReport(const RigExecBakedProgramImpl &B)
{
    std::string out;
    char line[256];
    for (size_t c = 0; c < B.chains.size(); ++c) {
        const RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const RigExecBakedProgramImpl::GeomRevision &revision =
                chain.revisions[r];
            if (revision.op != RigExecRevisionOp::Skin) {
                continue;
            }
            const int id = B.chainRevisionBegin[c] + int(r);
            const size_t influences = revision.influenceSlots.size();
            const size_t chunks = revision.chunks.size();
            size_t vertexMin = size_t(-1), vertexMax = 0, vertexSum = 0;
            size_t keyMin = size_t(-1), keyMax = 0, keySum = 0, wide = 0;
            for (const RigExecBakedProgramImpl::GeomChunk &chunk :
                 revision.chunks) {
                // An unpartitioned revision is one chunk over everything,
                // which is every influence and every vertex it has.
                const size_t vertices = revision.chunked
                                            ? size_t(chunk.end - chunk.begin)
                                            : revision.partitionPointCount;
                const size_t key =
                    revision.chunked ? chunk.key.size() : influences;
                vertexMin = std::min(vertexMin, vertices);
                vertexMax = std::max(vertexMax, vertices);
                vertexSum += vertices;
                keyMin = std::min(keyMin, key);
                keyMax = std::max(keyMax, key);
                keySum += key;
                if (influences && key * 2 >= influences) {
                    ++wide;
                }
            }
            std::snprintf(
                line, sizeof(line),
                "  %s: %zu chunk(s), %zu vertex(es), %zu influence(s)%s\n",
                revision.moverPathText.c_str(), chunks, vertexSum, influences,
                revision.chunked ? "" : " [not partitioned]");
            out += line;
            std::snprintf(line, sizeof(line),
                          "    vertices/chunk min %zu mean %.1f max %zu\n",
                          vertexMin == size_t(-1) ? 0 : vertexMin,
                          chunks ? double(vertexSum) / double(chunks) : 0.0,
                          vertexMax);
            out += line;
            std::snprintf(
                line, sizeof(line),
                "    |key| min %zu mean %.1f max %zu; %zu/%zu chunk(s) reach "
                "half the influences\n",
                keyMin == size_t(-1) ? 0 : keyMin,
                chunks ? double(keySum) / double(chunks) : 0.0, keyMax, wide,
                chunks);
            out += line;
            // What the partition bought, in the scheduler's own units: the
            // revision's serial cost against its longest dependency chain.
            double skinSerial = 0.0, skinPath = 0.0;
            SkinCosts(B, id, &skinSerial, &skinPath);
            std::snprintf(
                line, sizeof(line),
                "    skin serial %.2fus critical path %.2fus%s\n", skinSerial,
                skinPath,
                skinPath > 0.0
                    ? (" (" + Fixed2(skinSerial / skinPath) + "x)").c_str()
                    : "");
            out += line;
            for (size_t k = 0; k < chunks; ++k) {
                const auto &chunk = revision.chunks[k];
                const auto producers =
                    ChunkProducers(revision, chunk, revision.chunked);
                std::snprintf(line, sizeof(line), "    [%zu] %d..%d producers",
                              k, chunk.begin, chunk.end);
                out += line;
                for (const auto &producer : producers)
                    out += " " + std::to_string(producer.first) + ":" +
                           std::to_string(producer.second);
                out += "\n";
            }
            std::snprintf(
                line, sizeof(line),
                "    natural producer count min %d max %d distinct sets %zu\n",
                revision.partitionProducerMin, revision.partitionProducerMax,
                revision.partitionDistinctReads);
            out += line;
        }
    }
    return out;
}

} // namespace rigExec
