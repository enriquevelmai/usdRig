#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/bakedBuildContext.h"

#include "rigExec/api/compile.h"
#include "rigExec/api/opFields.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/api/sceneDispatch.h"
#include "rigExec/internal/compile/rigDescData.h"
#include "rigExec/internal/crossDomainInputs.h"
#include "rigExec/api/registry.h"
#include "rigExecBuiltins/builtins.h"
#include "rigExecEvalCore/constraintLookups.h"
#include "rigExecEvalCore/opSteps.h"
#include "rigExecEvalCore/propertyLookups.h"
#include "rigExecOps/deform/blendShapeOp.h"
#include "rigExecOps/deform/deltaMushOp.h"
#include "rigExecOps/deform/latticeOp.h"
#include "rigExecOps/deform/matrixDeformOp.h"
#include "rigExecOps/deform/pointOps.h"
#include "rigExecOps/deform/ribbonOp.h"
#include "rigExecOps/deform/surfaceProjectOp.h"
#include "rigExecOps/deform/wireOp.h"
#include "rigExecOps/deform/wrinkleOp.h"
#include "rigExecOps/deform/skinOp.h"
#include "rigExecRigTypes/rigTypes.h"
#include "rigExecStdTypes/array.h"
#include "rigExecStdTypes/stdTypes.h"
#include "rigExecMath/realConvert.h"

#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/matrix4f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/vt/array.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <tuple>
#include <unordered_map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rigExec {

namespace {

using D = RigExecBakedSlotDomain;
using K = RigExecBakedStepKind;

std::function<bool(const RigExecBakedProgramImpl &, RigExecBakedOpInjection *)>
    gOpInjector;

bool
Fail(std::string *error, const std::string &why)
{
    if (error)
        *error = "op nodes: " + why;
    return false;
}

/// What the op steps read from the baked program and store in it.
struct BakedOpHost {
    RigExecBakedProgramImpl &B;
    RigExecBakedStep *step = nullptr;
    mutable eval::ConstraintStepCache constraintCache;

    const void *Matrix(eval::OpHostSource source, uint32_t slot) const
    {
        const std::vector<RrMat4r> &matrices =
            source == eval::OpHostSource::FinalMatrix ? B.finalMatrix
                                                      : B.baseMatrix;
        return slot < matrices.size() ? &matrices[slot][0][0] : nullptr;
    }
    const void *PresentMatrix(const eval::OpLookup &lookup) const
    {
        const bool record =
            lookup.source == uint8_t(eval::OpLookupSource::FrameRecord);
        const std::vector<RrMat4r> &matrices =
            record ? B.frameMatrix : B.deltaValues;
        const std::vector<char> &present =
            record ? B.frameMatrixValid : B.deltaPresent;
        return lookup.object < matrices.size() &&
                       lookup.object < present.size() && present[lookup.object]
                   ? &matrices[lookup.object][0][0]
                   : nullptr;
    }
    bool RevisionLeaf(uint32_t id, bool *enabled, float *weight, bool *radial,
                      std::string *error) const
    {
        return RigExecBakedRevisionLeaf(B, id, enabled, weight, radial, error);
    }
    bool LookUpRevision(uint32_t index, const eval::OpLookup &lookup,
                        const RigExecTypeDesc &type, void *value,
                        std::string *error) const
    {
        return RigExecBakedLookUpRevision(B, index, lookup, type, value,
                                          step ? &step->diagnostics : nullptr,
                                          error);
    }
    void LookupGroups(const eval::OpLookup &lookup, const uint32_t **groups,
                      size_t *count) const
    {
        RigExecBakedLookupGroups(B, lookup, groups, count);
    }
    bool StoreRevisionEnabled(const eval::OpHostOutput &output,
                              const void *value, std::string *error) const
    {
        return RigExecBakedStoreRevisionEnabled(
            B, output.object, *static_cast<const uint8_t *>(value) != 0, error);
    }
    bool RevisionChainHasBase(uint32_t revision) const
    {
        return revision < B.revisionIndex.size() &&
               B.chains[size_t(B.revisionIndex[revision].first)]
                   .sampledHaveBase;
    }
    const void *ChainGroupPoints(uint32_t chain, uint32_t g) const
    {
        if (chain >= B.chains.size())
            return nullptr;
        const RigExecBakedProgramImpl::GeomChain &c = B.chains[chain];
        return RigExecBakedGroupAt(c, c.revisions.size(), g).data;
    }
    const void *ChainVersionGroupPoints(const eval::OpLookup &lookup,
                                        uint32_t g) const
    {
        if (lookup.object >= B.chains.size() || lookup.part < 0 ||
            size_t(lookup.part) > B.chains[lookup.object].revisions.size())
            return nullptr;
        return RigExecBakedGroupAt(B.chains[lookup.object], size_t(lookup.part),
                                   g)
            .data;
    }
    bool LookUpProperty(uint32_t index, const eval::OpLookup &lookup,
                        const RigExecTypeDesc &type, void *value,
                        std::string *error) const
    {
        return RigExecBakedLookUpProperty(B, lookup, index, type, value, error);
    }
    bool StorePropertyVersion(const eval::OpHostOutput &output,
                              const void *value, std::string *error) const
    {
        return RigExecBakedStorePropertyVersion(B, output, value, error);
    }
    bool LookUpPoseVersion(uint32_t, const eval::OpLookup &lookup,
                           const RigExecTypeDesc &type, void *value,
                           std::string *error) const
    {
        return RigExecBakedLookUpPoseVersion(B, lookup, type, value, error);
    }
    bool StoreVolumePlacement(const eval::OpHostOutput &output,
                              const void *value, std::string *error) const
    {
        return RigExecBakedStoreVolumePlacement(B, output, value, error);
    }
    bool LookUpWeight(uint32_t, const eval::OpLookup &lookup,
                      const RigExecTypeDesc &type, void *value,
                      std::string *error) const
    {
        return RigExecBakedLookUpWeight(B, lookup, type, value, error);
    }
    bool StoreWeightPacket(const eval::OpHostOutput &output, const void *value,
                           std::string *error) const
    {
        return RigExecBakedStoreWeightPacket(B, output, value, error);
    }
    bool LookUpChainVersion(uint32_t index, const eval::OpLookup &lookup,
                            const RigExecTypeDesc &type, void *value,
                            std::string *error) const
    {
        return RigExecBakedLookUpChainVersion(B, index, lookup, type, value,
                                              error);
    }
    bool LookUpWeightField(uint32_t, const eval::OpLookup &lookup,
                           const RigExecTypeDesc &type, void *value,
                           std::string *error) const
    {
        return RigExecBakedLookUpWeightField(B, lookup, type, value, error);
    }
    bool StoreWeightField(const eval::OpHostOutput &output, const void *value,
                          std::string *error) const
    {
        return RigExecBakedStoreWeightField(B, output, value, error);
    }
    bool LookUpSpace(uint32_t, const eval::OpLookup &lookup,
                     const RigExecTypeDesc &type, void *value,
                     std::string *error) const
    {
        return RigExecBakedLookUpSpace(B, lookup, type, value, error);
    }
    bool StoreSpace(const eval::OpHostOutput &output, const void *value,
                    std::string *error) const
    {
        return RigExecBakedStoreSpace(B, step, output, value, error);
    }
    bool StoreGroup(const eval::OpHostOutput &output, uint32_t g,
                    const void *elements, size_t count,
                    std::string *error) const
    {
        return RigExecBakedStoreChainGroup(B, output, g, elements, count,
                                           error);
    }
    bool LookUpCommit(uint32_t, const eval::OpLookup &lookup,
                      const RigExecTypeDesc &type, void *value,
                      std::string *error) const
    {
        return RigExecBakedLookUpCommit(B, lookup, type, value, error);
    }
    bool StoreCommit(const eval::OpHostOutput &output, const void *value,
                     std::string *error) const
    {
        return RigExecBakedStoreCommit(B, output, value, error);
    }
    bool LookUpConstraint(uint32_t, const eval::OpLookup &lookup,
                          const RigExecTypeDesc &type, void *value,
                          std::string *error) const
    {
        return RigExecBakedLookUpConstraint(B, constraintCache, lookup, type,
                                            value, error);
    }
    bool LendWindow(RigExecRunState &run, uint32_t node,
                    std::string *error) const
    {
        const int revision =
            B.opProgram && node < B.opProgram->nodeRevision.size()
                ? B.opProgram->nodeRevision[node]
                : -1;
        if (revision >= 0)
            return RigExecBakedLendRevisionWindow(B, run, node, revision,
                                                  error);
        return RigExecBakedLendConstraintWindow(B, run, node, error);
    }
    bool StoreConstraint(const eval::OpHostOutput &output, const void *value,
                         std::string *error) const
    {
        return RigExecBakedStoreConstraint(B, step, constraintCache, output,
                                           value, error);
    }
    bool LookUpCompose(uint32_t, const eval::OpLookup &lookup,
                       const RigExecTypeDesc &type, void *value,
                       std::string *error) const
    {
        return RigExecBakedLookUpCompose(B, lookup, type, value, error);
    }
    const void *LookUpAddress(const eval::OpLookup &lookup,
                              const RigExecTypeDesc &type) const
    {
        return RigExecBakedComposeAddress(B, lookup, type);
    }
    bool StoreCompose(const eval::OpHostOutput &output, const void *value,
                      std::string *error) const
    {
        return RigExecBakedStoreCompose(B, step, output, value, error);
    }
    bool LookUpSolver(uint32_t, const eval::OpLookup &lookup,
                      const RigExecTypeDesc &type, void *value,
                      std::string *error) const
    {
        return RigExecBakedLookUpSolver(B, lookup, type, value, error);
    }
    bool StoreSolver(const eval::OpHostOutput &output, const void *value,
                     std::string *error) const
    {
        return RigExecBakedStoreSolver(B, step, output, value, error);
    }
    bool LookUpDerived(uint32_t index, const eval::OpLookup &lookup,
                       const RigExecTypeDesc &type, void *value,
                       std::string *error) const
    {
        return RigExecBakedLookUpDerived(B, index, lookup, type, value, error);
    }
    bool StoreDerived(const eval::OpHostOutput &output, const void *value,
                      std::string *error) const
    {
        return RigExecBakedStoreDerived(B, step, output, value, error);
    }
};

template <class T>
void
Bytes(const T *data, size_t count, std::vector<uint8_t> *out)
{
    const auto *bytes = reinterpret_cast<const uint8_t *>(data);
    out->assign(bytes, bytes + count * sizeof(T));
}

/// \p value's bytes as an input of standard type \p type reads them; false
/// when \p value holds another type.
bool
ConstantBytes(const VtValue &value, const RigExecTypeDesc &type,
              std::vector<uint8_t> *out)
{
    const std::string name =
        std::string(type.nameSpace) == "std" ? type.name : "";
    if (name == "Float" && value.IsHolding<float>()) {
        Bytes(&value.UncheckedGet<float>(), 1, out);
    } else if (name == "Float" && value.IsHolding<double>()) {
        const float v = float(value.UncheckedGet<double>());
        Bytes(&v, 1, out);
    } else if (name == "Double" && value.IsHolding<double>()) {
        Bytes(&value.UncheckedGet<double>(), 1, out);
    } else if (name == "Int" && value.IsHolding<int>()) {
        const int32_t v = value.UncheckedGet<int>();
        Bytes(&v, 1, out);
    } else if (name == "Bool" && value.IsHolding<bool>()) {
        const uint8_t v = value.UncheckedGet<bool>() ? 1 : 0;
        Bytes(&v, 1, out);
    } else if (name == "Mat4d" && value.IsHolding<GfMatrix4d>()) {
        Bytes(value.UncheckedGet<GfMatrix4d>().data(), 16, out);
    } else if (name == "Mat4f" && value.IsHolding<GfMatrix4d>()) {
        const GfMatrix4f v(value.UncheckedGet<GfMatrix4d>());
        Bytes(v.data(), 16, out);
    } else if (name == "IntArray" && value.IsHolding<VtIntArray>()) {
        const VtIntArray &v = value.UncheckedGet<VtIntArray>();
        Bytes(v.cdata(), v.size(), out);
    } else if (name == "FloatArray" && value.IsHolding<VtFloatArray>()) {
        const VtFloatArray &v = value.UncheckedGet<VtFloatArray>();
        Bytes(v.cdata(), v.size(), out);
    } else if (name == "DoubleArray" && value.IsHolding<VtDoubleArray>()) {
        const VtDoubleArray &v = value.UncheckedGet<VtDoubleArray>();
        Bytes(v.cdata(), v.size(), out);
    } else if (name == "Vec3fArray" && value.IsHolding<VtVec3fArray>()) {
        const VtVec3fArray &v = value.UncheckedGet<VtVec3fArray>();
        Bytes(v.cdata(), v.size(), out);
    } else {
        return false;
    }
    return true;
}

/// Which op step reads: a node's, a chain's head, or a range step over
/// one vertex group or, for a member that runs whole, all of them.
struct OpReader {
    uint32_t chain = kRigExecInvalidIndex;
    uint32_t segment = kRigExecInvalidIndex;
    uint32_t group = kRigExecInvalidIndex;
    bool head = false;
    bool whole = false;
};

/// Per node, its hostInputs entries in layout order: entries start[n] to
/// start[n + 1].
struct HostInputsByNode {
    std::vector<uint32_t> start, entries;
};

HostInputsByNode
IndexHostInputs(const eval::OpStepLayout &layout)
{
    HostInputsByNode index;
    index.start.assign(layout.nodes.size() + 1, 0);
    for (const eval::OpHostInput &input : layout.hostInputs)
        ++index.start[input.node + 1];
    for (size_t n = 0; n < layout.nodes.size(); ++n)
        index.start[n + 1] += index.start[n];
    index.entries.resize(layout.hostInputs.size());
    std::vector<uint32_t> next(index.start.begin(), index.start.end() - 1);
    for (uint32_t i = 0; i < layout.hostInputs.size(); ++i)
        index.entries[next[layout.hostInputs[i].node]++] = i;
    return index;
}

/// What port \p p of node \p n reads in \p reader's step.
void
DeclarePortReads(const RigExecBakedProgramImpl &B,
                 const RigExecBakedOpProgram &op,
                 const HostInputsByNode &inputs, uint32_t n, uint32_t p,
                 const OpReader &reader,
                 std::vector<RigExecBakedSlotRange> *reads)
{
    const eval::OpStepLayout &layout = op.layout;
    const uint32_t chain = reader.chain, segment = reader.segment,
                   group = reader.group;
    const bool whole = reader.whole;
    const RigExecNodeDesc &d = layout.nodes[n];
    const uint32_t flags = d.op->ports[p].flags;
    const auto value = [&](uint32_t v, bool listed) {
        if (v == kRigExecInvalidIndex)
            return;
        const uint32_t producer = layout.producerOf[v];
        if (producer == kRigExecInvalidIndex)
            return;
        const uint32_t from = layout.chainOf[producer];
        if (from == kRigExecInvalidIndex) {
            reads->push_back(RigExecBakedOne(D::OpValue, int(v)));
            return;
        }
        const uint32_t base = layout.groupBase[v];
        if (from == chain) {
            if (reader.head ||
                layout.chainDescs[chain].segments[layout.memberOf[producer]] ==
                    segment)
                return;
            if (!listed && !whole && (flags & kRigExecPortPointwise)) {
                reads->push_back(
                    RigExecBakedOne(D::OpGroupValue, int(base + group)));
                return;
            }
            if (!listed && !whole && (flags & kRigExecPortNeighbourhood)) {
                for (const uint32_t h :
                     op.halo[chain][layout.memberOf[n]][group])
                    reads->push_back(
                        RigExecBakedOne(D::OpGroupValue, int(base + h)));
                return;
            }
        }
        reads->push_back(
            RigExecBakedRange(D::OpGroupValue, int(base),
                              int(base + layout.chains[from].Groups())));
    };
    value(d.values[p], false);
    const uint32_t reach =
        n < op.listReachOf.size() ? op.listReachOf[n] : kRigExecInvalidIndex;
    if (reach == kRigExecInvalidIndex) {
        for (const uint32_t element : d.lists[p])
            value(element, true);
    } else if (!reader.head) {
        const std::vector<std::vector<uint32_t>> &groups = op.listReach[reach];
        if (whole || groups.empty()) {
            for (const uint32_t element : d.lists[p])
                value(element, true);
        } else if (group < groups.size()) {
            for (const uint32_t e : groups[group])
                if (e < d.lists[p].size())
                    value(d.lists[p][e], true);
        }
    }
    const auto matrix = [&](const eval::OpLookup &lookup) {
        if (lookup.source == uint8_t(eval::OpLookupSource::Matrix))
            reads->push_back(
                RigExecBakedOne(lookup.part ? D::BaseMatrix : D::FinalMatrix,
                                int(lookup.object)));
        else if (lookup.source == uint8_t(eval::OpLookupSource::FrameRecord))
            reads->push_back(
                RigExecBakedOne(D::FrameMatrix, int(lookup.object)));
        else if (lookup.source ==
                 uint8_t(eval::OpLookupSource::ConstraintDelta))
            reads->push_back(
                RigExecBakedOne(D::ConstraintDelta, int(lookup.object)));
    };
    const auto matrices = [&](const eval::OpLookup &lookup) {
        matrix(lookup);
        if (lookup.source == uint8_t(eval::OpLookupSource::Selected))
            for (int32_t e = 0; e < lookup.part; ++e)
                matrix(layout.lookups[lookup.object + uint32_t(e)]);
    };
    for (uint32_t k = inputs.start[n]; k < inputs.start[n + 1]; ++k) {
        const uint32_t i = inputs.entries[k];
        const eval::OpHostInput &input = layout.hostInputs[i];
        if (input.port != p)
            continue;
        if (input.source == eval::OpHostSource::FinalMatrix) {
            reads->push_back(
                RigExecBakedOne(D::FinalMatrix, int(input.object)));
        } else if (input.source == eval::OpHostSource::BaseMatrix) {
            reads->push_back(RigExecBakedOne(D::BaseMatrix, int(input.object)));
        } else if (layout.grouped[i]) {
            if (reader.head)
                continue;
            const bool latest = input.source == eval::OpHostSource::ChainPoints;
            const uint32_t from =
                latest ? input.object : layout.lookups[input.object].object;
            const size_t version =
                latest ? B.chains[from].revisions.size()
                       : size_t(layout.lookups[input.object].part);
            if (whole) {
                for (uint32_t h = 0; h < layout.chains[chain].Groups(); ++h)
                    RigExecBakedDeclareGroupRead(B, int(from), version, h,
                                                 reads);
                continue;
            }
            RigExecBakedDeclareGroupRead(B, int(from), version, group, reads);
            if (layout.grouped[i] == 2)
                for (const uint32_t h :
                     op.halo[chain][layout.memberOf[n]][group])
                    if (h != group)
                        RigExecBakedDeclareGroupRead(B, int(from), version, h,
                                                     reads);
        } else if (input.source == eval::OpHostSource::Lookup &&
                   (reader.head || chain == kRigExecInvalidIndex)) {
            const eval::OpLookup &lookup = layout.lookups[input.object];
            matrices(lookup);
            if (lookup.source == uint8_t(eval::OpLookupSource::RevisionLeaf) &&
                lookup.read == uint8_t(eval::OpRevisionRead::ChainBase) &&
                lookup.object < B.revisionIndex.size())
                reads->push_back(RigExecBakedOne(
                    D::ChainBase, B.revisionIndex[lookup.object].first));
            if (lookup.source == uint8_t(eval::OpLookupSource::RevisionLeaf) &&
                lookup.read == uint8_t(eval::OpRevisionRead::DriverFrames) &&
                lookup.object < B.revisionIndex.size()) {
                const auto &[c, r] = B.revisionIndex[lookup.object];
                const int solver =
                    B.chains[size_t(c)].revisions[size_t(r)].driverFramesSolver;
                if (solver >= 0)
                    reads->push_back(RigExecBakedOne(D::Aggregate, solver));
            }
            if (lookup.source == uint8_t(eval::OpLookupSource::List))
                for (int32_t e = 0; e < lookup.part; ++e) {
                    const eval::OpLookup &element =
                        layout.lookups[lookup.object + uint32_t(e)];
                    matrices(element);
                    using Read = eval::OpRevisionRead;
                    if (element.source ==
                            uint8_t(eval::OpLookupSource::RevisionLeaf) &&
                        element.read >= uint8_t(Read::BlendSampleActivation) &&
                        element.read <= uint8_t(Read::BlendSampleIndices) &&
                        element.object < B.revisionIndex.size()) {
                        const auto &[c, r] = B.revisionIndex[element.object];
                        const auto &revision =
                            B.chains[size_t(c)].revisions[size_t(r)];
                        const auto &exact = revision.leaves.exactVersions;
                        int k = element.part;
                        for (const auto &channel : revision.blendChannels) {
                            if (k < 0 || size_t(k) >= channel.samples.size()) {
                                k -= int(channel.samples.size());
                                continue;
                            }
                            const auto &sample = channel.samples[size_t(k)];
                            const int leaf =
                                element.read ==
                                        uint8_t(Read::BlendSampleActivation)
                                    ? sample.activationLeaf
                                : element.read ==
                                        uint8_t(Read::BlendSamplePoints)
                                    ? sample.pointsLeaf
                                : element.read ==
                                        uint8_t(Read::BlendSampleOffsets)
                                    ? sample.offsetsLeaf
                                    : sample.indicesLeaf;
                            if (leaf >= 0 && size_t(leaf) < exact.size() &&
                                exact[size_t(leaf)] >= 0)
                                reads->push_back(RigExecBakedOne(
                                    D::PropertyResult, exact[size_t(leaf)]));
                            break;
                        }
                        continue;
                    }
                    if (element.source !=
                            uint8_t(eval::OpLookupSource::RevisionLeaf) ||
                        element.read !=
                            uint8_t(eval::OpRevisionRead::BlendChannelWeight) ||
                        element.object >= B.revisionIndex.size())
                        continue;
                    const auto &[c, r] = B.revisionIndex[element.object];
                    const auto &channels =
                        B.chains[size_t(c)].revisions[size_t(r)].blendChannels;
                    if (element.part < 0 ||
                        size_t(element.part) >= channels.size())
                        continue;
                    const auto &channel = channels[size_t(element.part)];
                    if (channel.poseWeight >= 0)
                        reads->push_back(
                            RigExecBakedOne(D::PoseWeight, channel.poseWeight));
                    const auto &exact = B.chains[size_t(c)]
                                            .revisions[size_t(r)]
                                            .leaves.exactVersions;
                    for (const int k :
                         {channel.weightLeaf, channel.weightHeldLeaf})
                        if (k >= 0 && size_t(k) < exact.size() &&
                            exact[size_t(k)] >= 0)
                            reads->push_back(RigExecBakedOne(D::PropertyResult,
                                                             exact[size_t(k)]));
                }
        }
    }
}

void
DeclareNodeReads(const RigExecBakedProgramImpl &B,
                 const RigExecBakedOpProgram &op,
                 const HostInputsByNode &inputs, uint32_t n,
                 const OpReader &reader,
                 std::vector<RigExecBakedSlotRange> *reads)
{
    const RigExecNodeDesc &d = op.layout.nodes[n];
    for (uint32_t p = 0; p < d.values.size(); ++p)
        if (d.op->ports[p].flags & kRigExecPortInput)
            DeclarePortReads(B, op, inputs, n, p, reader, reads);
}

bool
BindOpRun(RigExecBakedProgramImpl &B, const RigExecBakedOpProgram &op,
          eval::OpStepState *state, std::string *error)
{
    std::string why;
    state->run.reset();
    state->run = RigExecRunState::Create(op.layout.program, {}, &why);
    if (!state->run)
        return Fail(error, why);
    const BakedOpHost host{B};
    if (!eval::BindOpStepState(op.layout, host, state, error))
        return false;
    if (op.layout.writtenInputs.empty())
        return true;
    RigExecInputWriter writer = state->run->BeginInputEdit();
    const rigExecStd::Mat4r identity(1.0);
    const rigExecRig::PointFrame frame;
    const uint8_t no = 0;
    const auto seed = [&](const std::vector<uint32_t> &inputs,
                          const void *first, const void *second) {
        for (size_t k = 0; k < inputs.size(); ++k)
            if (!eval::WriteOpInput(op.layout, &writer, inputs[k],
                                    k % 2 ? second : first))
                return false;
        return true;
    };
    if (!seed(op.deltaBaseInputs, &identity, &no) ||
        !seed(op.nativeInputs, &frame, &no) ||
        !seed(op.xformInputs, &frame, &identity))
        return Fail(error, "the stage inputs could not be written");
    for (const uint32_t w : op.interveningInputs)
        if (!eval::WriteOpInput(op.layout, &writer, w, &identity))
            return Fail(error, "the intervening spaces could not be written");
    writer.Commit();
    state->run->AcquireInputs();
    return true;
}

bool
HaloMember(const eval::OpStepLayout &layout, uint32_t c, uint32_t m)
{
    const RigExecChainDesc &desc = layout.chainDescs[c];
    for (const RigExecChainDesc::Feed &feed : desc.feeds[m])
        if (feed.neighbourhood)
            return true;
    for (const uint32_t i : layout.groupedOf[c])
        if (layout.grouped[i] == 2 &&
            layout.hostInputs[i].node == desc.members[m])
            return true;
    return false;
}

bool
ChainHasHalo(const eval::OpStepLayout &layout, uint32_t c)
{
    for (uint32_t m = 0; m < layout.chainDescs[c].members.size(); ++m)
        if (HaloMember(layout, c, m))
            return true;
    return false;
}

void
FindHaloGroups(RigExecBakedOpProgram *op, RigExecRunState *run)
{
    const eval::OpStepLayout &layout = op->layout;
    op->halo.assign(layout.chains.size(),
                    std::vector<std::vector<std::vector<uint32_t>>>());
    for (uint32_t c = 0; c < layout.chains.size(); ++c) {
        const RigExecChainDesc &desc = layout.chainDescs[c];
        op->halo[c].assign(desc.members.size(),
                           std::vector<std::vector<uint32_t>>());
        if (!run || !ChainHasHalo(layout, c))
            continue;
        const std::vector<int> &bounds = layout.chains[c].bounds;
        const uint32_t groups = layout.chains[c].Groups();
        std::string why;
        const bool known = run->RunChainHead(c, bounds.data(), groups, &why);
        for (uint32_t m = 0; m < desc.members.size(); ++m) {
            if (!HaloMember(layout, c, m))
                continue;
            op->halo[c][m].assign(groups, std::vector<uint32_t>());
            for (uint32_t g = 0; g < groups; ++g) {
                size_t lo = 0, hi = SIZE_MAX;
                if (known)
                    run->ChainReads(c, m, g, &lo, &hi);
                for (uint32_t h = 0; h < groups; ++h)
                    if (size_t(bounds[h]) < hi && size_t(bounds[h + 1]) > lo)
                        op->halo[c][m][g].push_back(h);
            }
        }
    }
}

/// Whether a declared input of leaf type \p leaf can feed an input of
/// \p port's type (eval::OpExternalKind).
bool
LeafFeeds(RigExecRevisionLeafType leaf, const RigExecTypeHandle *port)
{
    using T = RigExecRevisionLeafType;
    switch (leaf) {
    case T::Bool:
        return port == &rigExecStd::BoolType();
    case T::Int:
        return port == &rigExecStd::IntType();
    case T::Float:
        return port == &rigExecStd::FloatType();
    case T::Double:
    case T::Dial:
        return port == &rigExecStd::DoubleType() ||
               port == &rigExecStd::FloatType();
    case T::Vec3f:
        return port == &rigExecStd::Vec3fType();
    case T::Matrix4d:
        return port == &rigExecStd::Mat4dType();
    case T::IntArray:
        return port == &rigExecStd::IntArray();
    case T::FloatArray:
        return port == &rigExecStd::FloatArray();
    case T::DoubleArray:
        return port == &rigExecStd::DoubleArray() ||
               port == &rigExecStd::FloatArray();
    case T::Vec2fArray:
        return port == &rigExecStd::Vec2fArray();
    case T::Vec3fArray:
        return port == &rigExecStd::Vec3fArray();
    default:
        return false;
    }
}

/// A skin node and, per vertex group, the positions in its joint lists the
/// group's range reads; no groups for a whole skin, whose range reads all.
using SkinReach = std::pair<RigExecNodeId, std::vector<std::vector<uint32_t>>>;

/// A member fed node to node by the op revision before it: the two nodes
/// and the member's revision.
struct PointJoin {
    RigExecNodeId from = 0;
    RigExecNodeId to = 0;
    int revision = -1;
};

/// Per Range matrix (GeomRevision::opMatrix): a
/// MoverTransform node fed the matrices FoldInfluences would fold, the
/// transform the first present of a frame record, the constraint delta and
/// the provider table, and a MatrixDeform range chain member; per Range
/// smooth (opSmooth) a Smooth member over the compiled topology; per Range
/// delta mush (opMush) a DeltaMush member over the compiled topology, edges
/// and iteration count, its other inputs looked up per frame and its frame
/// provider selected as a matrix mover's reference; per Range lattice
/// (opLattice) a Lattice member over the divisions read at Build, its rest
/// points the chain's base and its cages looked up per frame; per Range
/// blend shape (blendChunked) a BlendShape member over the layouts and
/// activations read at Build, its channel weights looked up per frame and
/// keyed to the vertex groups they reach; per wire (opWire) a Wire member
/// whose curves, layout and binds are looked up per frame, its driver table
/// listed from the provider matrices; per volume correct a
/// VolumeCorrect member measuring the chain's base; per wrinkle a Wrinkle
/// member and per emit guide points a GuidePoints member over its solver's
/// frames, every input looked up per frame. Each member
/// stores its groups and reads the points entering its revision: the
/// output of the op revision before it in its point chain, so the two share
/// one range chain, when that one writes every group or this one reads
/// point by point, and this one's weights do not read the entering points;
/// else the stored version. A revision \p apart names always reads the
/// stored version. \p nodeRevision gets each node's revision id, \p joins
/// each node-to-node feed. False for a matrix with no transform, a delta
/// mush framed by more than one provider or a lattice divided below 2.
bool
AddPointChainOps(const RigExecBakedProgramImpl &B,
                 RigExecRigDescBuilder *builder, eval::OpStepLayout *layout,
                 const std::vector<RigExecBakedOpFeed> &packets,
                 const std::vector<RigExecBakedOpFeed> &fields,
                 const std::vector<int> &apart,
                 std::vector<std::pair<RigExecNodeId, int>> *nodeRevision,
                 std::vector<PointJoin> *joins,
                 std::vector<std::pair<int, uint32_t>> *pins,
                 std::vector<SkinReach> *reach, std::string *error)
{
    using L = eval::OpLookupSource;
    const auto bind = [&](RigExecNodeId node, const RigExecPortHandle &port,
                          const std::vector<eval::OpLookup> &candidates) {
        builder->BindInput(node, port);
        layout->hostInputs.push_back({node, port.Index(),
                                      eval::OpHostSource::Lookup,
                                      uint32_t(layout->lookups.size())});
        if (candidates.size() > 1)
            layout->lookups.push_back({uint8_t(L::Selected),
                                       uint32_t(layout->lookups.size() + 1),
                                       int32_t(candidates.size()), 0});
        layout->lookups.insert(layout->lookups.end(), candidates.begin(),
                               candidates.end());
    };
    // One array input from many lookups: a list of elements, each one
    // lookup or a selection among its candidates, or arrays joined.
    const auto bindMany =
        [&](RigExecNodeId node, const RigExecPortHandle &port, L source,
            const std::vector<std::vector<eval::OpLookup>> &elements) {
            builder->BindInput(node, port);
            const uint32_t head = uint32_t(layout->lookups.size());
            layout->hostInputs.push_back(
                {node, port.Index(), eval::OpHostSource::Lookup, head});
            layout->lookups.push_back(
                {uint8_t(source), head + 1, int32_t(elements.size()), 0});
            layout->lookups.resize(head + 1 + elements.size());
            for (size_t e = 0; e < elements.size(); ++e) {
                const std::vector<eval::OpLookup> &candidates = elements[e];
                if (candidates.size() == 1) {
                    layout->lookups[head + 1 + e] = candidates[0];
                    continue;
                }
                const eval::OpLookup selected{uint8_t(L::Selected),
                                              uint32_t(layout->lookups.size()),
                                              int32_t(candidates.size()), 0};
                layout->lookups[head + 1 + e] = selected;
                layout->lookups.insert(layout->lookups.end(),
                                       candidates.begin(), candidates.end());
            }
        };
    std::map<std::tuple<int, int32_t, bool>, RigExecNodeId> skinJoints;
    const auto skinJoint = [&](int slot, int32_t phase, bool dualQuat) {
        const auto key = std::make_tuple(std::max(slot, -1), phase, dualQuat);
        const auto found = skinJoints.find(key);
        if (found != skinJoints.end())
            return found->second;
        rigExecOps::SkinJointPayload payload;
        payload.method = dualQuat ? rigExecOps::SkinMethod::DualQuaternion
                                  : rigExecOps::SkinMethod::ClassicLinear;
        const RigExecNodeId node =
            builder->AddOp(rigExecOps::SkinJoint(), &payload);
        bind(node, rigExecOps::SkinJointInfluence(),
             {slot < 0 ? eval::OpLookup{uint8_t(L::Identity), 0, -1, 0}
                       : eval::OpLookup{uint8_t(L::Matrix), uint32_t(slot),
                                        phase, 0}});
        skinJoints.emplace(key, node);
        return node;
    };
    const auto feed = [](const std::vector<RigExecBakedOpFeed> &feeds, int at) {
        return at >= 0 && size_t(at) < feeds.size() && feeds[size_t(at)].port
                   ? &feeds[size_t(at)]
                   : nullptr;
    };
    // Every skin joint node comes first: in host order a range chain joins
    // only nodes whose other feeds were added before its head.
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains)
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions)
            if (revision.OpNodes() && revision.opSkin)
                for (const int slot : revision.influenceSlots)
                    skinJoint(slot,
                              slot < 0 ? 0 : (revision.finalPhase ? 0 : 1),
                              !revision.opWhole && revision.opSkinDualQuat);
    for (size_t c = 0; c < B.chains.size(); ++c) {
        const RigExecBakedProgramImpl::GeomChain &chain = B.chains[c];
        RigExecNodeId previous = kRigExecInvalidIndex;
        const RigExecPortHandle *previousOut = nullptr;
        bool previousWritesAll = false, previousWhole = false;
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const RigExecBakedProgramImpl::GeomRevision &revision =
                chain.revisions[r];
            if (!revision.OpNodes())
                return Fail(error, revision.moverPathText +
                                       ": no operation runs this mover");
            const int id = B.chainRevisionBegin[c] + int(r);
            const bool writesAll = std::find(revision.groupWritten.begin(),
                                             revision.groupWritten.end(),
                                             0) == revision.groupWritten.end();
            const auto points = [&](RigExecNodeId node,
                                    const RigExecPortHandle &port,
                                    bool neighbourhood,
                                    bool fedOnlyBeforeEntering = true) {
                if (previousOut && fedOnlyBeforeEntering &&
                    (previousWritesAll ||
                     (!neighbourhood && !revision.opWhole && !previousWhole)) &&
                    !revision.weightCurrentPhase &&
                    std::find(apart.begin(), apart.end(), id) == apart.end()) {
                    builder->Connect(previous, *previousOut, node, port);
                    joins->push_back({previous, node, id});
                } else
                    bind(node, port,
                         {{uint8_t(L::ChainVersion), uint32_t(c), int32_t(r),
                           0}});
            };
            const auto enabled = [&](RigExecNodeId node,
                                     const RigExecPortHandle &port) {
                bind(node, port,
                     {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                       uint8_t(eval::OpRevisionRead::Enabled)}});
                layout->hostOutputs.push_back(
                    {node, port.Index(),
                     uint8_t(eval::OpOutputTarget::RevisionEnabled),
                     uint32_t(id)});
            };
            const auto leafRead = [&](RigExecNodeId node,
                                      const RigExecPortHandle &port,
                                      eval::OpRevisionRead read) {
                bind(node, port,
                     {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                       uint8_t(read)}});
            };
            const auto stores = [&](RigExecNodeId node,
                                    const RigExecPortHandle &out) {
                builder->BindOutput(node, out);
                layout->hostOutputs.push_back(
                    {node, out.Index(),
                     uint8_t(eval::OpOutputTarget::ChainGroup), uint32_t(id)});
                nodeRevision->push_back({node, id});
                previous = node;
                previousOut = &out;
                previousWritesAll = writesAll;
                previousWhole = revision.opWhole;
            };
            const int32_t phase = revision.finalPhase ? 0 : 1;
            const bool atPrim = revision.binding.transformPhase.kind ==
                                RigExecReadPhaseKind::AtPrim;
            const auto table = [&](int slot) {
                return eval::OpLookup{uint8_t(L::Matrix), uint32_t(slot), phase,
                                      0};
            };
            const auto phased = [&](const std::vector<int> *records,
                                    eval::OpLookup last) {
                std::vector<eval::OpLookup> candidates;
                if (atPrim && records)
                    for (const int record : *records)
                        candidates.push_back(
                            {uint8_t(L::FrameRecord), uint32_t(record), -1, 0});
                candidates.push_back(last);
                return candidates;
            };
            const auto records = [&](size_t k) {
                return k < revision.influenceRecords.size()
                           ? &revision.influenceRecords[k]
                           : nullptr;
            };
            const auto constant = [&](RigExecNodeId node,
                                      const RigExecPortHandle &port,
                                      const int32_t *ints, size_t count) {
                builder->BindInput(node, port);
                eval::OpConstant bytes;
                bytes.node = node;
                bytes.port = port.Index();
                bytes.bytes.resize(count * sizeof(int32_t));
                if (count)
                    std::memcpy(bytes.bytes.data(), ints, bytes.bytes.size());
                layout->constants.push_back(std::move(bytes));
            };
            // The points the revision writes, as ascending [begin, end) pairs.
            const auto written = [&](RigExecNodeId node,
                                     const RigExecPortHandle &port) {
                std::vector<int32_t> ranges;
                for (size_t g = 0; g < revision.groupWritten.size() &&
                                   g + 1 < chain.groupBounds.size();
                     ++g) {
                    if (!revision.groupWritten[g])
                        continue;
                    if (!ranges.empty() &&
                        ranges.back() == chain.groupBounds[g])
                        ranges.back() = chain.groupBounds[g + 1];
                    else
                        ranges.insert(ranges.end(), {chain.groupBounds[g],
                                                     chain.groupBounds[g + 1]});
                }
                constant(node, port, ranges.data(), ranges.size());
            };
            const auto weighs = [&](RigExecNodeId node,
                                    const RigExecPortHandle &envelope,
                                    const RigExecPortHandle &packetPort,
                                    const RigExecPortHandle &defaultWeight) {
                if (revision.weightCurrentPhase) {
                    const RigExecBakedOpFeed *field =
                        feed(fields, revision.weightField);
                    if (!field)
                        return Fail(error, revision.moverPathText +
                                               ": its weight field makes no "
                                               "weights");
                    builder->Connect(field->node, *field->port, node, envelope);
                } else if (revision.weightObject >= 0) {
                    const RigExecBakedOpFeed *packet =
                        feed(packets, revision.weightObject);
                    if (!packet)
                        return Fail(error, revision.moverPathText +
                                               ": its weight object makes no "
                                               "packet");
                    builder->Connect(packet->node, *packet->port, node,
                                     packetPort);
                } else {
                    bind(node, defaultWeight,
                         {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                           uint8_t(eval::OpRevisionRead::DefaultWeight)}});
                }
                return true;
            };
            if (revision.opMush) {
                using Read = eval::OpRevisionRead;
                rigExecOps::DeltaMushPayload payload;
                payload.iterations = revision.opMushIterations;
                payload.settings.edges.assign(revision.opMushEdges.cbegin(),
                                              revision.opMushEdges.cend());
                payload.whole = revision.opWhole;
                payload.settings.leftHanded =
                    revision.binding.normalsLeftHanded;
                const RigExecNodeId mush =
                    builder->AddOp(rigExecOps::DeltaMush(), &payload);
                points(mush, rigExecOps::DeltaMushPoints(), true);
                if (revision.opWhole) {
                    leafRead(mush, rigExecOps::DeltaMushCounts(),
                             Read::TopologyCounts);
                    leafRead(mush, rigExecOps::DeltaMushIndices(),
                             Read::TopologyIndices);
                    leafRead(mush, rigExecOps::DeltaMushIterations(),
                             Read::MushIterations);
                    leafRead(mush, rigExecOps::DeltaMushEdges(),
                             Read::MushEdges);
                } else {
                    constant(mush, rigExecOps::DeltaMushCounts(),
                             revision.opMushCounts.cdata(),
                             revision.opMushCounts.size());
                    constant(mush, rigExecOps::DeltaMushIndices(),
                             revision.opMushIndices.cdata(),
                             revision.opMushIndices.size());
                }
                enabled(mush, rigExecOps::DeltaMushEnabled());
                for (const auto &[port, read] :
                     {std::make_pair(&rigExecOps::DeltaMushRest(),
                                     Read::RestPoints),
                      std::make_pair(&rigExecOps::DeltaMushBase(),
                                     Read::ChainBase),
                      std::make_pair(&rigExecOps::DeltaMushStep(),
                                     Read::MushStep),
                      std::make_pair(&rigExecOps::DeltaMushPinBorders(),
                                     Read::MushPinBorders),
                      std::make_pair(&rigExecOps::DeltaMushDistanceWeight(),
                                     Read::MushDistanceWeight),
                      std::make_pair(&rigExecOps::DeltaMushDisplacement(),
                                     Read::MushDisplacement),
                      std::make_pair(&rigExecOps::DeltaMushSmoothing(),
                                     Read::MushSmoothing),
                      std::make_pair(&rigExecOps::DeltaMushFrameTransport(),
                                     Read::MushFrameTransport),
                      std::make_pair(&rigExecOps::DeltaMushSmoothWeights(),
                                     Read::MushSmoothWeights),
                      std::make_pair(&rigExecOps::DeltaMushOnlySmooth(),
                                     Read::MushOnlySmooth),
                      std::make_pair(&rigExecOps::DeltaMushInwardConstraint(),
                                     Read::MushInwardConstraint),
                      std::make_pair(&rigExecOps::DeltaMushOutwardConstraint(),
                                     Read::MushOutwardConstraint),
                      std::make_pair(
                          &rigExecOps::DeltaMushComputationToTarget(),
                          Read::MushComputationToTarget)})
                    bind(mush, *port,
                         {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                           uint8_t(read)}});
                if (revision.influenceSlots.size() > 1)
                    return Fail(error, revision.moverPathText +
                                           ": a delta mush is framed by one "
                                           "provider");
                if (!revision.influenceSlots.empty())
                    bind(mush, rigExecOps::DeltaMushFrame(),
                         phased(records(0), table(revision.influenceSlots[0])));
                if (!weighs(mush, rigExecOps::DeltaMushEnvelope(),
                            rigExecOps::DeltaMushPacket(),
                            rigExecOps::DeltaMushDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(mush, rigExecOps::DeltaMushWritten());
                stores(mush, rigExecOps::DeltaMushOut());
                continue;
            }
            if (revision.opLattice) {
                using Read = eval::OpRevisionRead;
                const std::array<int, 3> &divisions =
                    revision.opLatticeDivisions;
                if (!revision.opWhole &&
                    (divisions[0] < 2 || divisions[1] < 2 || divisions[2] < 2))
                    return Fail(error, revision.moverPathText +
                                           ": a lattice's divisions are "
                                           "below 2");
                const std::vector<int> &frames = revision.influenceSlots;
                if (revision.opWhole && !frames.empty() && frames.size() != 2)
                    return Fail(error, revision.moverPathText +
                                           ": a lattice is framed by two "
                                           "providers, its cage's and its "
                                           "target's");
                rigExecOps::LatticePayload payload;
                payload.divisions = divisions;
                payload.whole = revision.opWhole;
                const RigExecNodeId lattice =
                    builder->AddOp(rigExecOps::Lattice(), &payload);
                points(lattice, rigExecOps::LatticePoints(), false);
                enabled(lattice, rigExecOps::LatticeEnabled());
                if (revision.opWhole) {
                    for (const auto &[port, read] :
                         {std::make_pair(&rigExecOps::LatticeEvaluation(),
                                         Read::LatticeEvaluation),
                          std::make_pair(&rigExecOps::LatticeDivisions(),
                                         Read::LatticeDivisions),
                          std::make_pair(&rigExecOps::LatticeInterpolation(),
                                         Read::LatticeInterpolation),
                          std::make_pair(&rigExecOps::LatticeOrigin(),
                                         Read::LatticeOrigin),
                          std::make_pair(&rigExecOps::LatticeSpacing(),
                                         Read::LatticeSpacing),
                          std::make_pair(&rigExecOps::LatticeStrength(),
                                         Read::LatticeStrength),
                          std::make_pair(&rigExecOps::LatticeMask(),
                                         Read::LatticeMask),
                          std::make_pair(&rigExecOps::LatticeCageMatrix(),
                                         Read::LatticeCageMatrix),
                          std::make_pair(&rigExecOps::LatticeTargetMatrix(),
                                         Read::LatticeTargetMatrix),
                          std::make_pair(&rigExecOps::LatticePointSpace(),
                                         Read::LatticePointSpace)})
                        leafRead(lattice, *port, read);
                    if (frames.size() == 2) {
                        bind(lattice, rigExecOps::LatticeCageFrame(),
                             phased(records(0), table(frames[0])));
                        bind(lattice, rigExecOps::LatticeTargetFrame(),
                             phased(records(1), table(frames[1])));
                    }
                }
                for (const auto &[port, read] :
                     {std::make_pair(&rigExecOps::LatticeRestPoints(),
                                     Read::ChainBase),
                      std::make_pair(&rigExecOps::LatticeRestCage(),
                                     Read::LatticeRestCage),
                      std::make_pair(&rigExecOps::LatticePosedCage(),
                                     Read::LatticeLiveCage)})
                    bind(lattice, *port,
                         {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                           uint8_t(read)}});
                if (!weighs(lattice, rigExecOps::LatticeEnvelope(),
                            rigExecOps::LatticePacket(),
                            rigExecOps::LatticeDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(lattice, rigExecOps::LatticeWritten());
                stores(lattice, rigExecOps::LatticeOut());
                continue;
            }
            if (revision.op == RigExecRevisionOp::SurfaceProject) {
                using Read = eval::OpRevisionRead;
                const std::vector<int> &frames = revision.influenceSlots;
                if (!frames.empty() && frames.size() != 2)
                    return Fail(error, revision.moverPathText +
                                           ": a surface projection is framed "
                                           "by two providers, its surface's "
                                           "and its target's");
                if (!revision.opSurfaceTopologyFixed)
                    return Fail(error,
                                revision.moverPathText +
                                    ": a surface projection's faces and "
                                    "triangles are its compiled topology; "
                                    "they cannot move or be computed");
                rigExecOps::SurfaceProjectPayload payload;
                const RigExecNodeId surface =
                    builder->AddOp(rigExecOps::SurfaceProject(), &payload);
                points(surface, rigExecOps::SurfaceProjectPoints(), false);
                enabled(surface, rigExecOps::SurfaceProjectEnabled());
                for (const auto &[port, read] :
                     {std::make_pair(&rigExecOps::SurfaceProjectSurface(),
                                     Read::SurfacePoints),
                      std::make_pair(&rigExecOps::SurfaceProjectMode(),
                                     Read::SnapMode),
                      std::make_pair(&rigExecOps::SurfaceProjectOffset(),
                                     Read::SnapOffset),
                      std::make_pair(&rigExecOps::SurfaceProjectMask(),
                                     Read::SnapMask),
                      std::make_pair(&rigExecOps::SurfaceProjectSurfaceMatrix(),
                                     Read::SurfaceMatrix),
                      std::make_pair(&rigExecOps::SurfaceProjectTargetMatrix(),
                                     Read::SurfaceTargetMatrix),
                      std::make_pair(&rigExecOps::SurfaceProjectPointSpace(),
                                     Read::SurfacePointSpace)})
                    leafRead(surface, *port, read);
                constant(surface, rigExecOps::SurfaceProjectCounts(),
                         revision.opSurfaceCounts.cdata(),
                         revision.opSurfaceCounts.size());
                constant(surface, rigExecOps::SurfaceProjectIndices(),
                         revision.opSurfaceIndices.cdata(),
                         revision.opSurfaceIndices.size());
                if (!revision.opSurfaceTriangles.empty())
                    constant(surface, rigExecOps::SurfaceProjectTriangles(),
                             revision.opSurfaceTriangles.cdata(),
                             revision.opSurfaceTriangles.size());
                if (frames.size() == 2) {
                    bind(surface, rigExecOps::SurfaceProjectSurfaceFrame(),
                         phased(records(0), table(frames[0])));
                    bind(surface, rigExecOps::SurfaceProjectTargetFrame(),
                         phased(records(1), table(frames[1])));
                }
                if (!weighs(surface, rigExecOps::SurfaceProjectEnvelope(),
                            rigExecOps::SurfaceProjectPacket(),
                            rigExecOps::SurfaceProjectDefaultWeight()))
                    return false;
                stores(surface, rigExecOps::SurfaceProjectOut());
                continue;
            }
            if (revision.op == RigExecRevisionOp::Ribbon) {
                using Read = eval::OpRevisionRead;
                const RigExecNodeId ribbon =
                    builder->AddOp(rigExecOps::Ribbon());
                points(ribbon, rigExecOps::RibbonPoints(), false);
                enabled(ribbon, rigExecOps::RibbonEnabled());
                leafRead(ribbon, rigExecOps::RibbonBindCoords(),
                         Read::RibbonBindCoords);
                leafRead(ribbon, rigExecOps::RibbonFrames(),
                         Read::DriverFrames);
                if (!weighs(ribbon, rigExecOps::RibbonEnvelope(),
                            rigExecOps::RibbonPacket(),
                            rigExecOps::RibbonDefaultWeight()))
                    return false;
                stores(ribbon, rigExecOps::RibbonOut());
                continue;
            }
            if (revision.blendChunked) {
                using Read = eval::OpRevisionRead;
                static_assert(sizeof(rigExecStd::Vec3f) == sizeof(GfVec3f),
                              "blend offsets copy as bytes");
                if (!revision.opBlendError.empty())
                    return Fail(error, revision.moverPathText + ": " +
                                           revision.opBlendError);
                rigExecOps::BlendShapePayload payload;
                payload.channels.resize(revision.opBlendSamples.size());
                std::vector<int> activations, targets, sparse;
                bool dense = false;
                for (size_t ch = 0; ch < revision.opBlendSamples.size(); ++ch)
                    for (const auto &held : revision.opBlendSamples[ch]) {
                        rigExecOps::BlendShapeSample sample;
                        sample.activation = held.activation;
                        sample.target = held.target;
                        sample.sparse = held.sparse;
                        activations.push_back(held.flat);
                        if (held.target >= 0)
                            targets.push_back(held.flat);
                        if (held.sparse >= 0)
                            sparse.push_back(held.flat);
                        if (held.layout) {
                            auto shape = std::make_shared<
                                rigExecOps::BlendShapeLayout>();
                            shape->offsets.resize(held.layout->offsets.size());
                            if (!held.layout->offsets.empty())
                                std::memcpy(shape->offsets.data(),
                                            held.layout->offsets.data(),
                                            held.layout->offsets.size() *
                                                sizeof(GfVec3f));
                            shape->indices = held.layout->indices;
                            shape->pointCount = held.layout->pointCount;
                            shape->valid = held.layout->valid;
                            sample.layout = std::move(shape);
                        } else if (held.sparse < 0) {
                            dense = true;
                            sample.points.resize(held.points.size());
                            if (!held.points.empty())
                                std::memcpy(
                                    sample.points.data(), held.points.cdata(),
                                    held.points.size() * sizeof(GfVec3f));
                        }
                        payload.channels[ch].samples.push_back(
                            std::move(sample));
                    }
                payload.surfaceFrame = revision.opBlendSurfaceFrame;
                const RigExecNodeId blend =
                    builder->AddOp(rigExecOps::BlendShape(), &payload);
                const auto list = [&](const RigExecPortHandle &port,
                                      const std::vector<int> &flats,
                                      eval::OpRevisionRead read) {
                    builder->BindInput(blend, port);
                    layout->hostInputs.push_back(
                        {blend, port.Index(), eval::OpHostSource::Lookup,
                         uint32_t(layout->lookups.size())});
                    layout->lookups.push_back(
                        {uint8_t(L::List), uint32_t(layout->lookups.size() + 1),
                         int32_t(flats.size()), 0});
                    for (const int flat : flats)
                        layout->lookups.push_back({uint8_t(L::RevisionLeaf),
                                                   uint32_t(id), int32_t(flat),
                                                   uint8_t(read)});
                };
                if (revision.opBlendLiveActivations)
                    list(rigExecOps::BlendShapeActivations(), activations,
                         Read::BlendSampleActivation);
                if (!targets.empty())
                    list(rigExecOps::BlendShapeTargets(), targets,
                         Read::BlendSamplePoints);
                if (!sparse.empty()) {
                    list(rigExecOps::BlendShapeOffsets(), sparse,
                         Read::BlendSampleOffsets);
                    list(rigExecOps::BlendShapeSampleIndices(), sparse,
                         Read::BlendSampleIndices);
                }
                if (dense || !targets.empty())
                    bind(blend, rigExecOps::BlendShapeBase(),
                         {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                           uint8_t(Read::ChainBase)}});
                if (payload.surfaceFrame) {
                    leafRead(blend, rigExecOps::BlendShapeRest(),
                             Read::ChainBase);
                    leafRead(blend, rigExecOps::BlendShapeCounts(),
                             Read::TopologyCounts);
                    leafRead(blend, rigExecOps::BlendShapeIndices(),
                             Read::TopologyIndices);
                }
                points(blend, rigExecOps::BlendShapePoints(),
                       payload.surfaceFrame);
                enabled(blend, rigExecOps::BlendShapeEnabled());
                const RigExecPortHandle &weights =
                    rigExecOps::BlendShapeWeights();
                builder->BindInput(blend, weights);
                layout->hostInputs.push_back(
                    {blend, weights.Index(), eval::OpHostSource::Lookup,
                     uint32_t(layout->lookups.size())});
                layout->lookups.push_back(
                    {uint8_t(L::List), uint32_t(layout->lookups.size() + 1),
                     int32_t(payload.channels.size()), 0});
                for (size_t ch = 0; ch < payload.channels.size(); ++ch)
                    layout->lookups.push_back(
                        {uint8_t(L::RevisionLeaf), uint32_t(id), int32_t(ch),
                         uint8_t(eval::OpRevisionRead::BlendChannelWeight)});
                if (!weighs(blend, rigExecOps::BlendShapeEnvelope(),
                            rigExecOps::BlendShapePacket(),
                            rigExecOps::BlendShapeDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(blend, rigExecOps::BlendShapeWritten());
                stores(blend, rigExecOps::BlendShapeOut());
                continue;
            }
            if (revision.opWire) {
                using Read = eval::OpRevisionRead;
                const RigExecRevisionBinding &binding = revision.binding;
                rigExecOps::WirePayload payload;
                payload.whole = revision.opWhole;
                payload.drivers = binding.driverTransformCount;
                payload.spaces = binding.driverSpaceCount;
                payload.bases = binding.driverBaseTransformCount;
                const std::vector<int> &influences = revision.influenceSlots;
                if (payload.drivers > 0 &&
                    influences.size() < size_t(payload.drivers) +
                                            size_t(payload.spaces) +
                                            size_t(payload.bases))
                    return Fail(error, revision.moverPathText +
                                           ": a wire's driver table is "
                                           "short");
                const RigExecNodeId wire =
                    builder->AddOp(rigExecOps::Wire(), &payload);
                points(wire, rigExecOps::WirePoints(), false);
                enabled(wire, rigExecOps::WireEnabled());
                for (const auto &[port, read] :
                     {std::make_pair(&rigExecOps::WireRestCurve(),
                                     Read::WireRestCurve),
                      std::make_pair(&rigExecOps::WireOrder(), Read::WireOrder),
                      std::make_pair(&rigExecOps::WireKnots(), Read::WireKnots),
                      std::make_pair(&rigExecOps::WireDropoff(),
                                     Read::WireDropoff),
                      std::make_pair(&rigExecOps::WireBindCoords(),
                                     Read::WireBindCoords)})
                    leafRead(wire, *port, read);
                if (payload.drivers > 0) {
                    // One element per influence, its frame records first
                    // when the transform phase names them.
                    const RigExecPortHandle &drivers =
                        rigExecOps::WireDrivers();
                    builder->BindInput(wire, drivers);
                    layout->hostInputs.push_back(
                        {wire, drivers.Index(), eval::OpHostSource::Lookup,
                         uint32_t(layout->lookups.size())});
                    const size_t list = layout->lookups.size();
                    layout->lookups.push_back({uint8_t(L::List),
                                               uint32_t(list + 1),
                                               int32_t(influences.size()), 0});
                    layout->lookups.resize(list + 1 + influences.size());
                    for (size_t k = 0; k < influences.size(); ++k) {
                        const std::vector<eval::OpLookup> candidates =
                            phased(records(k), table(influences[k]));
                        if (candidates.size() == 1) {
                            layout->lookups[list + 1 + k] = candidates[0];
                            continue;
                        }
                        layout->lookups[list + 1 + k] = {
                            uint8_t(L::Selected),
                            uint32_t(layout->lookups.size()),
                            int32_t(candidates.size()), 0};
                        layout->lookups.insert(layout->lookups.end(),
                                               candidates.begin(),
                                               candidates.end());
                    }
                    for (const auto &[port, read] :
                         {std::make_pair(&rigExecOps::WireDriverWeights(),
                                         Read::WireDriverWeights),
                          std::make_pair(&rigExecOps::WireBaseWeights(),
                                         Read::WireBaseWeights),
                          std::make_pair(&rigExecOps::WirePosedPoints(),
                                         Read::WirePosedPoints),
                          std::make_pair(&rigExecOps::WirePosedDelta(),
                                         Read::WirePosedDelta)})
                        leafRead(wire, *port, read);
                    if (revision.carrySpaceSlot >= 0)
                        bind(wire, rigExecOps::WireCarry(),
                             {table(revision.carrySpaceSlot)});
                } else {
                    leafRead(wire, rigExecOps::WireCurve(),
                             Read::WireLiveCurve);
                }
                if (!weighs(wire, rigExecOps::WireEnvelope(),
                            rigExecOps::WirePacket(),
                            rigExecOps::WireDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(wire, rigExecOps::WireWritten());
                stores(wire, rigExecOps::WireOut());
                continue;
            }
            if (revision.opExternal) {
                RigExecExternalOpPlan plan;
                if (!RigExecDispatchBuildExternalOp(
                        {revision.binding, revision.opExternalPinnable,
                         &revision.opExternalSampled},
                        *builder, &plan, error))
                    return false;
                const RigExecOpDesc &desc =
                    *RigExecRegistry::Get().Op(*plan.op).desc;
                if (!desc.range.run || !desc.range.plan)
                    return Fail(error, revision.moverPathText +
                                           ": its op does not run as a whole "
                                           "range member");
                for (const uint32_t k : plan.pins)
                    pins->push_back({id, k});
                const RigExecBakedPathLeaves &leaves = revision.leaves;
                for (const RigExecExternalOpFeed &feed : plan.feeds) {
                    using Source = RigExecExternalOpSource;
                    const RigExecPortDesc &port =
                        desc.ports[feed.port->Index()];
                    const RigExecTypeHandle *element =
                        feed.count ? RigExecRegistry::Get()
                                         .TypeAt(port.type->Index())
                                         .desc->element
                                   : nullptr;
                    switch (feed.source) {
                    case Source::Points:
                        if (!(port.flags & kRigExecPortNeighbourhood))
                            return Fail(error, revision.moverPathText +
                                                   ": its op reads the points "
                                                   "through an input that is "
                                                   "not a neighbourhood");
                        points(plan.node, *feed.port, true);
                        break;
                    case Source::BasePoints:
                        leafRead(plan.node, *feed.port,
                                 eval::OpRevisionRead::ChainBase);
                        break;
                    case Source::Input: {
                        // Listed scalars of the port's element type, or
                        // arrays of its type joined.
                        const uint32_t count = feed.count ? feed.count : 1;
                        const uint32_t stride =
                            feed.count && feed.stride ? feed.stride : 1;
                        bool fits =
                            leaves.decl.externalBegin >= 0 &&
                            size_t(feed.index) + size_t(count - 1) * stride <
                                revision.binding.externalInputs.size();
                        bool joined = !feed.count;
                        std::vector<std::vector<eval::OpLookup>> elements;
                        for (uint32_t e = 0; fits && e < count; ++e) {
                            const int k = leaves.decl.externalBegin +
                                          int(feed.index + e * stride);
                            const RigExecRevisionLeafType type =
                                leaves.decl.keys[size_t(k)].type;
                            if (e == 0 && feed.count)
                                joined = LeafFeeds(type, port.type);
                            fits = joined ? LeafFeeds(type, port.type)
                                          : LeafFeeds(type, element);
                            elements.push_back({{uint8_t(L::ExternalInput),
                                                 uint32_t(id), k, 0}});
                        }
                        if (!fits)
                            return Fail(error,
                                        revision.moverPathText +
                                            ": its declared input " +
                                            std::to_string(feed.index) +
                                            " does not hold op input " +
                                            (port.name ? port.name : "") +
                                            "'s type");
                        if (!feed.count)
                            bind(plan.node, *feed.port, elements[0]);
                        else
                            bindMany(plan.node, *feed.port,
                                     joined ? L::Joined : L::List, elements);
                        break;
                    }
                    case Source::Transform: {
                        std::vector<eval::OpLookup> candidates;
                        if (atPrim)
                            for (const int record : revision.transformRecords)
                                candidates.push_back({uint8_t(L::FrameRecord),
                                                      uint32_t(record), -1, 0});
                        if (revision.transformSlot < 0)
                            return Fail(error, revision.moverPathText +
                                                   ": its op reads a transform "
                                                   "it names none of");
                        candidates.push_back(table(revision.transformSlot));
                        bind(plan.node, *feed.port, candidates);
                        break;
                    }
                    case Source::Influence: {
                        const uint32_t count = feed.count ? feed.count : 1;
                        std::vector<std::vector<eval::OpLookup>> elements;
                        for (uint32_t e = 0; e < count; ++e) {
                            const size_t k = size_t(feed.index) + e;
                            if (k >= revision.influenceSlots.size() ||
                                revision.influenceSlots[k] < 0)
                                return Fail(error, revision.moverPathText +
                                                       ": its op reads an "
                                                       "influence it names "
                                                       "none of");
                            elements.push_back(phased(
                                records(k), table(revision.influenceSlots[k])));
                        }
                        if (feed.count && element != &rigExecStd::Mat4rType())
                            return Fail(error, revision.moverPathText +
                                                   ": its op lists influences "
                                                   "into an input that holds "
                                                   "no matrices");
                        if (!feed.count)
                            bind(plan.node, *feed.port, elements[0]);
                        else
                            bindMany(plan.node, *feed.port, L::List, elements);
                        break;
                    }
                    }
                }
                const RigExecNodeId blend =
                    builder->AddOp(rigExecOps::MoverBlend());
                builder->Connect(plan.node, *plan.out, blend,
                                 rigExecOps::MoverBlendCandidate());
                points(blend, rigExecOps::MoverBlendPoints(), false);
                enabled(blend, rigExecOps::MoverBlendEnabled());
                if (!weighs(blend, rigExecOps::MoverBlendEnvelope(),
                            rigExecOps::MoverBlendPacket(),
                            rigExecOps::MoverBlendDefaultWeight()))
                    return false;
                nodeRevision->push_back({plan.node, id});
                stores(blend, rigExecOps::MoverBlendOut());
                continue;
            }
            if (revision.opSkin) {
                if (!revision.opSkinError.empty())
                    return Fail(error, revision.moverPathText + ": " +
                                           revision.opSkinError);
                rigExecOps::SkinPayload payload;
                payload.method = revision.opSkinDualQuat
                                     ? rigExecOps::SkinMethod::DualQuaternion
                                     : rigExecOps::SkinMethod::ClassicLinear;
                payload.elementSize =
                    revision.opWhole ? 1 : revision.partitionElementSize;
                payload.whole = revision.opWhole;
                // One SkinJoint node per influence matrix, shared by every
                // skin reading it; a group's range reads only the joints its
                // list names (reach), so an edit reruns the groups it moves.
                const bool dualQuat =
                    !revision.opWhole && revision.opSkinDualQuat;
                std::vector<RigExecNodeId> joints;
                for (const int slot : revision.influenceSlots)
                    joints.push_back(
                        skinJoint(slot, slot < 0 ? 0 : phase, dualQuat));
                const RigExecNodeId skin =
                    builder->AddOp(rigExecOps::Skin(), &payload);
                points(skin, rigExecOps::SkinPoints(), false);
                enabled(skin, rigExecOps::SkinEnabled());
                if (revision.opWhole) {
                    leafRead(skin, rigExecOps::SkinIndices(),
                             eval::OpRevisionRead::SkinIndices);
                    leafRead(skin, rigExecOps::SkinElementSize(),
                             eval::OpRevisionRead::SkinElementSize);
                    leafRead(skin, rigExecOps::SkinMethodIn(),
                             eval::OpRevisionRead::SkinMethod);
                }
                if (revision.opWhole) {
                    bind(skin, rigExecOps::SkinWeights(),
                         {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                           uint8_t(eval::OpRevisionRead::SkinWeights)}});
                } else {
                    builder->BindInput(skin, rigExecOps::SkinWeights());
                    eval::OpConstant bytes;
                    bytes.node = skin;
                    bytes.port = rigExecOps::SkinWeights().Index();
                    bytes.bytes.resize(revision.opSkinWeights.size() *
                                       sizeof(float));
                    if (!bytes.bytes.empty())
                        std::memcpy(bytes.bytes.data(),
                                    revision.opSkinWeights.cdata(),
                                    bytes.bytes.size());
                    layout->constants.push_back(std::move(bytes));
                }
                for (const RigExecNodeId joint : joints) {
                    builder->Connect(joint, rigExecOps::SkinJointMatrix(), skin,
                                     rigExecOps::SkinJoints());
                    if (!dualQuat)
                        continue;
                    builder->Connect(joint, rigExecOps::SkinJointReal(), skin,
                                     rigExecOps::SkinJointsReal());
                    builder->Connect(joint, rigExecOps::SkinJointDual(), skin,
                                     rigExecOps::SkinJointsDual());
                    builder->Connect(joint, rigExecOps::SkinJointStretch(),
                                     skin, rigExecOps::SkinJointsStretch());
                    builder->Connect(joint, rigExecOps::SkinJointRigid(), skin,
                                     rigExecOps::SkinJointsRigid());
                }
                reach->push_back({skin, {}});
                if (!revision.opWhole) {
                    std::vector<std::vector<uint32_t>> &lists =
                        reach->back().second;
                    const auto &chunks = revision.chunks;
                    const size_t groups = chunks.size();
                    std::vector<int32_t> table = {int32_t(groups)};
                    for (size_t g = 0; g < groups; ++g)
                        table.push_back(chunks[g].begin);
                    table.push_back(groups ? chunks.back().end : 0);
                    int32_t offset = 0;
                    for (size_t g = 0; g <= groups; ++g) {
                        table.push_back(offset);
                        offset +=
                            g < groups ? int32_t(chunks[g].key.size()) : 0;
                    }
                    std::vector<int32_t> local(
                        revision.partitionIndices.cbegin(),
                        revision.partitionIndices.cend());
                    const size_t e = size_t(revision.partitionElementSize);
                    for (size_t g = 0; g < groups; ++g) {
                        const std::vector<int> &key = chunks[g].key;
                        lists.emplace_back(key.begin(), key.end());
                        table.insert(table.end(), key.begin(), key.end());
                        const size_t end =
                            std::min(size_t(chunks[g].end) * e, local.size());
                        for (size_t i = size_t(chunks[g].begin) * e; i < end;
                             ++i) {
                            const auto at = std::lower_bound(
                                key.begin(), key.end(), local[i]);
                            local[i] = at != key.end() && *at == local[i]
                                           ? int32_t(at - key.begin())
                                           : -1;
                        }
                    }
                    constant(skin, rigExecOps::SkinIndices(), local.data(),
                             local.size());
                    constant(skin, rigExecOps::SkinGroups(), table.data(),
                             table.size());
                }
                if (!weighs(skin, rigExecOps::SkinEnvelope(),
                            rigExecOps::SkinPacket(),
                            rigExecOps::SkinDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(skin, rigExecOps::SkinWritten());
                stores(skin, rigExecOps::SkinOut());
                continue;
            }
            if (revision.opSmooth) {
                rigExecOps::SmoothPayload payload;
                payload.whole = revision.opWhole;
                const RigExecNodeId smooth =
                    builder->AddOp(rigExecOps::Smooth(), &payload);
                points(smooth, rigExecOps::SmoothPoints(), true);
                if (revision.opWhole) {
                    leafRead(smooth, rigExecOps::SmoothCounts(),
                             eval::OpRevisionRead::TopologyCounts);
                    leafRead(smooth, rigExecOps::SmoothIndices(),
                             eval::OpRevisionRead::TopologyIndices);
                } else {
                    constant(smooth, rigExecOps::SmoothCounts(),
                             revision.opSmoothCounts.cdata(),
                             revision.opSmoothCounts.size());
                    constant(smooth, rigExecOps::SmoothIndices(),
                             revision.opSmoothIndices.cdata(),
                             revision.opSmoothIndices.size());
                }
                enabled(smooth, rigExecOps::SmoothEnabled());
                if (!weighs(smooth, rigExecOps::SmoothEnvelope(),
                            rigExecOps::SmoothPacket(),
                            rigExecOps::SmoothDefaultWeight()))
                    return false;
                stores(smooth, rigExecOps::SmoothOut());
                continue;
            }
            if (revision.opWhole &&
                revision.op == RigExecRevisionOp::VolumeCorrect) {
                const RigExecNodeId volume =
                    builder->AddOp(rigExecOps::VolumeCorrect());
                points(volume, rigExecOps::VolumeCorrectPoints(), false);
                enabled(volume, rigExecOps::VolumeCorrectEnabled());
                leafRead(volume, rigExecOps::VolumeCorrectBase(),
                         eval::OpRevisionRead::ChainBase);
                if (!weighs(volume, rigExecOps::VolumeCorrectEnvelope(),
                            rigExecOps::VolumeCorrectPacket(),
                            rigExecOps::VolumeCorrectDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(volume, rigExecOps::VolumeCorrectWritten());
                stores(volume, rigExecOps::VolumeCorrectOut());
                continue;
            }
            if (revision.opWhole && revision.op == RigExecRevisionOp::Wrinkle) {
                using Read = eval::OpRevisionRead;
                const rigExecOps::WrinklePayload payload;
                const RigExecNodeId wrinkle =
                    builder->AddOp(rigExecOps::Wrinkle(), &payload);
                points(wrinkle, rigExecOps::WrinklePoints(), false);
                enabled(wrinkle, rigExecOps::WrinkleEnabled());
                for (const auto &[port, read] :
                     {std::make_pair(&rigExecOps::WrinkleRest(),
                                     Read::RestPoints),
                      std::make_pair(&rigExecOps::WrinkleBase(),
                                     Read::ChainBase),
                      std::make_pair(&rigExecOps::WrinkleCounts(),
                                     Read::TopologyCounts),
                      std::make_pair(&rigExecOps::WrinkleIndices(),
                                     Read::TopologyIndices),
                      std::make_pair(&rigExecOps::WrinkleSettings(),
                                     Read::WrinkleSettings),
                      std::make_pair(&rigExecOps::WrinkleTopology(),
                                     Read::WrinkleTopology),
                      std::make_pair(&rigExecOps::WrinklePinPoints(),
                                     Read::WrinklePinPoints)})
                    leafRead(wrinkle, *port, read);
                if (!weighs(wrinkle, rigExecOps::WrinkleEnvelope(),
                            rigExecOps::WrinklePacket(),
                            rigExecOps::WrinkleDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(wrinkle, rigExecOps::WrinkleWritten());
                stores(wrinkle, rigExecOps::WrinkleOut());
                continue;
            }
            if (revision.opWhole &&
                revision.op == RigExecRevisionOp::EmitGuidePoints) {
                if (revision.driverFramesSolver < 0)
                    return Fail(error, revision.moverPathText +
                                           ": emits guide points from no "
                                           "solver's frames");
                const RigExecNodeId guides =
                    builder->AddOp(rigExecOps::GuidePoints());
                points(guides, rigExecOps::GuidePointsPoints(), false);
                enabled(guides, rigExecOps::GuidePointsEnabled());
                leafRead(guides, rigExecOps::GuidePointsFrames(),
                         eval::OpRevisionRead::DriverFrames);
                if (!weighs(guides, rigExecOps::GuidePointsEnvelope(),
                            rigExecOps::GuidePointsPacket(),
                            rigExecOps::GuidePointsDefaultWeight()))
                    return false;
                if (!writesAll && !revision.weightCurrentPhase &&
                    revision.weightObject >= 0)
                    written(guides, rigExecOps::GuidePointsWritten());
                stores(guides, rigExecOps::GuidePointsOut());
                continue;
            }
            std::vector<eval::OpLookup> transform;
            if (atPrim)
                for (const int record : revision.transformRecords)
                    transform.push_back(
                        {uint8_t(L::FrameRecord), uint32_t(record), -1, 0});
            if (revision.constraintDelta >= 0)
                transform.push_back({uint8_t(L::ConstraintDelta),
                                     uint32_t(revision.constraintDelta), -1,
                                     0});
            if (revision.transformSlot >= 0)
                transform.push_back(table(revision.transformSlot));
            if (transform.empty())
                return Fail(error, revision.moverPathText +
                                       ": a matrix mover with no transform");
            if (revision.transformSlot < 0)
                transform.push_back({uint8_t(L::Identity), 0, -1, 0});
            rigExecOps::MoverTransformPayload fold;
            fold.posedPoints = revision.posedPoints;
            const RigExecNodeId mover =
                builder->AddOp(rigExecOps::MoverTransform(), &fold);
            bind(mover, rigExecOps::MoverTransformTransform(), transform);
            const bool space = revision.transformSpaceSlot >= 0;
            if (space)
                bind(mover, rigExecOps::MoverTransformSpace(),
                     {table(revision.transformSpaceSlot)});
            const std::vector<int> &references = revision.influenceSlots;
            if (!references.empty())
                bind(mover, rigExecOps::MoverTransformReference(),
                     phased(records(0), table(references[0])));
            if (space && references.size() > 1)
                bind(mover, rigExecOps::MoverTransformReferenceSpace(),
                     phased(records(1), table(references[1])));
            if (revision.carrySpaceSlot >= 0)
                bind(mover, rigExecOps::MoverTransformCarry(),
                     {table(revision.carrySpaceSlot)});
            rigExecOps::MatrixDeformPayload payload;
            payload.radial = revision.opMatrixRadial;
            const RigExecNodeId deform =
                builder->AddOp(rigExecOps::MatrixDeform(), &payload);
            builder->Connect(mover, rigExecOps::MoverTransformOut(), deform,
                             rigExecOps::MatrixDeformTransform());
            points(deform, rigExecOps::MatrixDeformPoints(), false, false);
            enabled(deform, rigExecOps::MatrixDeformEnabled());
            if (revision.opMatrixRadialLeaf)
                bind(deform, rigExecOps::MatrixDeformRadial(),
                     {{uint8_t(L::RevisionLeaf), uint32_t(id), -1,
                       uint8_t(eval::OpRevisionRead::Radial)}});
            if (!writesAll)
                written(deform, rigExecOps::MatrixDeformWritten());
            if (!weighs(deform, rigExecOps::MatrixDeformEnvelope(),
                        rigExecOps::MatrixDeformPacket(),
                        rigExecOps::MatrixDeformDefaultWeight()))
                return false;
            nodeRevision->push_back({mover, id});
            stores(deform, rigExecOps::MatrixDeformOut());
        }
    }
    return true;
}

RigExecBakedStep &
AddOpStep(RigExecBakedProgramImpl *B, K kind, int object, int part)
{
    B->steps.emplace_back();
    RigExecBakedStep &step = B->steps.back();
    step.kind = kind;
    step.object = object;
    step.part = part;
    step.maxDiagnostics = 1;
    return step;
}

void
EmitOpSteps(RigExecBakedProgramImpl *B, const RigExecBakedOpProgram &op)
{
    const eval::OpStepLayout &layout = op.layout;
    const HostInputsByNode inputs = IndexHostInputs(layout);
    const auto outputs = [&](uint32_t n, auto &&visit) {
        const RigExecNodeDesc &d = layout.nodes[n];
        for (size_t p = 0; p < d.values.size(); ++p)
            if ((d.op->ports[p].flags & kRigExecPortOutput) &&
                d.values[p] != kRigExecInvalidIndex)
                visit(d.values[p]);
    };
    for (RigExecBakedStep &step : B->steps) {
        const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(*B, step);
        const bool constraint =
            origin &&
            (origin->family == RigExecBakedOpFamily::Constraint ||
             (origin->family == RigExecBakedOpFamily::PoseCommit &&
              RigExecBakedConstraintRunsAsOps(*B, size_t(origin->object))));
        if (!origin ||
            (origin->family != RigExecBakedOpFamily::WeightField &&
             origin->family != RigExecBakedOpFamily::WeightPacket &&
             origin->family != RigExecBakedOpFamily::Solver &&
             origin->family != RigExecBakedOpFamily::Compose &&
             origin->family != RigExecBakedOpFamily::Derived &&
             origin->family != RigExecBakedOpFamily::IkFkMatchPresent &&
             !constraint))
            continue;
        const uint32_t n = uint32_t(step.object);
        if (origin->family == RigExecBakedOpFamily::WeightField ||
            origin->family == RigExecBakedOpFamily::Solver ||
            origin->family == RigExecBakedOpFamily::Compose ||
            origin->family == RigExecBakedOpFamily::IkFkMatchPresent ||
            constraint)
            DeclareNodeReads(*B, op, inputs, n, OpReader(), &step.reads);
        outputs(n, [&](uint32_t v) {
            step.writes.push_back(RigExecBakedOne(D::OpValue, int(v)));
        });
    }
    for (uint32_t n = 0; n < layout.nodes.size(); ++n) {
        if (layout.chainOf[n] != kRigExecInvalidIndex ||
            n < B->opNodeOrigins.size())
            continue;
        RigExecBakedStep &step = AddOpStep(B, K::OpNode, int(n), -1);
        DeclareNodeReads(*B, op, inputs, n, OpReader(), &step.reads);
        outputs(n, [&](uint32_t v) {
            step.writes.push_back(RigExecBakedOne(D::OpValue, int(v)));
        });
        if (n < op.nodeRevision.size() && op.nodeRevision[n] >= 0)
            step.writes.push_back(
                RigExecBakedOne(D::RevisionTransforms, op.nodeRevision[n]));
    }
    for (uint32_t c = 0; c < layout.chains.size(); ++c) {
        const RigExecChainDesc &desc = layout.chainDescs[c];
        const uint32_t groups = layout.chains[c].Groups();
        {
            RigExecBakedStep &head = AddOpStep(B, K::OpChainHead, int(c), -1);
            OpReader reader;
            reader.chain = c;
            reader.head = true;
            for (const uint32_t n : desc.members)
                DeclareNodeReads(*B, op, inputs, n, reader, &head.reads);
            // The head of the op chain holding an all-op chain's first
            // revision samples that chain's base (ChainInputs' body).
            const uint32_t pc = layout.chains[c].pointChain;
            if (pc < B->chains.size() && B->chains[pc].opHeadInputs &&
                std::any_of(
                    desc.members.begin(), desc.members.end(), [&](uint32_t n) {
                        return n < op.nodeRevision.size() &&
                               op.nodeRevision[n] == B->chainRevisionBegin[pc];
                    })) {
                head.reads.erase(
                    std::remove(head.reads.begin(), head.reads.end(),
                                RigExecBakedOne(D::ChainBase, int(pc))),
                    head.reads.end());
                head.reads.push_back(RigExecBakedOne(D::ChainInput, int(pc)));
                head.writes.push_back(RigExecBakedOne(D::ChainBase, int(pc)));
            }
            head.writes.push_back(
                RigExecBakedOne(D::OpValue, int(layout.PlanSlot(c))));
            if (layout.chainKeyed[c])
                head.writes.push_back(RigExecBakedRange(
                    D::OpValue, int(layout.PlanGroupSlot(c, 0)),
                    int(layout.PlanGroupSlot(c, 0) + groups)));
            int last = -1;
            for (const uint32_t n : desc.members) {
                const int id =
                    n < op.nodeRevision.size() ? op.nodeRevision[n] : -1;
                if (id >= 0 && id != last) {
                    head.writes.push_back(
                        RigExecBakedOne(D::RevisionPacket, id));
                    // The head looks up the member's phased point reads.
                    const auto &[pc, pr] = B->revisionIndex[size_t(id)];
                    const RigExecBakedProgramImpl::GeomRevision &member =
                        B->chains[size_t(pc)].revisions[size_t(pr)];
                    // Each phased read can add its "resolved to nothing" line.
                    for (const RigExecBakedPointsBinding &binding :
                         member.pointBindings) {
                        RigExecBakedDeclarePointInput(*B, binding, &head.reads);
                        head.maxDiagnostics += binding.diagnoseMiss ? 1 : 0;
                    }
                    for (const auto &channel : member.blendChannels)
                        for (const auto &sample : channel.samples)
                            if (sample.pointBinding.id >= 0)
                                RigExecBakedDeclarePointInput(
                                    *B, sample.pointBinding, &head.reads);
                }
                last = id >= 0 ? id : last;
            }
        }
        for (uint32_t s = 0; s < desc.members.size(); ++s) {
            if (desc.segments[s] != s)
                continue;
            const bool whole = desc.whole[s] != 0;
            for (uint32_t g = 0; g < (whole ? 1 : groups); ++g) {
                if (!eval::OpSegmentWrites(layout.chains[c], desc, s, g))
                    continue;
                RigExecBakedStep &step =
                    AddOpStep(B, K::OpChainRange, int(c), int(s * groups + g));
                step.reads.push_back(
                    RigExecBakedOne(D::OpValue, int(layout.PlanSlot(c))));
                if (layout.chainKeyed[c])
                    step.reads.push_back(
                        whole
                            ? RigExecBakedRange(
                                  D::OpValue, int(layout.PlanGroupSlot(c, 0)),
                                  int(layout.PlanGroupSlot(c, 0) + groups))
                            : RigExecBakedOne(D::OpValue,
                                              int(layout.PlanGroupSlot(c, g))));
                for (uint32_t m = s;
                     m < desc.members.size() && desc.segments[m] == s; ++m) {
                    const uint32_t n = desc.members[m];
                    OpReader reader;
                    reader.chain = c;
                    reader.segment = s;
                    reader.group = g;
                    reader.whole = whole;
                    DeclareNodeReads(*B, op, inputs, n, reader, &step.reads);
                    outputs(n, [&](uint32_t v) {
                        const uint32_t base = layout.groupBase[v];
                        step.writes.push_back(
                            whole
                                ? RigExecBakedRange(D::OpGroupValue, int(base),
                                                    int(base + groups))
                                : RigExecBakedOne(D::OpGroupValue,
                                                  int(base + g)));
                    });
                    for (const uint32_t o : layout.hostOutputsOf[n]) {
                        const eval::OpHostOutput &output =
                            layout.hostOutputs[o];
                        if (output.target !=
                            uint8_t(eval::OpOutputTarget::ChainGroup))
                            continue;
                        for (uint32_t h = whole ? 0 : g;
                             h < (whole ? groups : g + 1); ++h) {
                            const int slot = RigExecBakedGroupSlot(
                                *B, int(output.object), h);
                            if (slot >= 0)
                                step.writes.push_back(
                                    RigExecBakedOne(D::RevisionOut, slot));
                        }
                    }
                }
                std::sort(step.reads.begin(), step.reads.end(),
                          [](const RigExecBakedSlotRange &a,
                             const RigExecBakedSlotRange &b) {
                              return std::make_tuple(a.domain, a.begin, a.end) <
                                     std::make_tuple(b.domain, b.begin, b.end);
                          });
            }
        }
    }
}

/// The op nodes the pose walk numbered, in origin order: the walk
/// interleaves provider and frame-record matrices with pose commits.
bool
AddPoseWalkOps(const RigExecBakedProgramImpl &B, RigExecRigDescBuilder *builder,
               eval::OpStepLayout *layout, std::string *error)
{
    using F = RigExecBakedOpFamily;
    for (size_t o = 0; o < B.opNodeOrigins.size(); ++o) {
        const F family = B.opNodeOrigins[o].family;
        if ((family == F::ProviderMatrix || family == F::FrameMatrix ||
             family == F::ProviderRefresh) &&
            !RigExecBakedAddSpaceOp(B, builder, layout, o, error))
            return false;
        if (family == F::PoseCommit &&
            !RigExecBakedAddPoseCommitOp(B, builder, layout, o, error))
            return false;
        if (family == F::Constraint &&
            !RigExecBakedAddConstraintOp(B, builder, layout, o, error))
            return false;
        if ((family == F::SpaceCheckpoint || family == F::PoseInterpolator ||
             family == F::RestCompose || family == F::LadderCompose ||
             family == F::Compose) &&
            !RigExecBakedAddComposeOp(B, builder, layout, o, error))
            return false;
        if (family == F::Solver &&
            !RigExecBakedAddSolverOp(B, builder, layout, o, error))
            return false;
        if (family == F::IkFkMatchPresent &&
            !RigExecBakedAddIkFkMatchPresentOp(B, builder, layout, o, error))
            return false;
    }
    return RigExecBakedConnectSolverOps(B, builder, error);
}

} // namespace

const RigExecBakedOpOrigin *
RigExecBakedOriginOf(const RigExecBakedProgramImpl &B,
                     const RigExecBakedStep &step)
{
    if (step.kind != K::OpNode || step.object < 0 ||
        size_t(step.object) >= B.opNodeOrigins.size())
        return nullptr;
    return &B.opNodeOrigins[size_t(step.object)];
}

int
RigExecBakedComposeGroupOf(const RigExecBakedProgramImpl &B,
                           const RigExecBakedStep &step)
{
    const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(B, step);
    return origin && origin->family == RigExecBakedOpFamily::Compose
               ? int(origin->object)
               : -1;
}

RigExecBakedStepIdentity
RigExecBakedIdentityOf(const RigExecBakedProgramImpl &B,
                       const RigExecBakedStep &step)
{
    const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(B, step);
    if (origin && origin->kind != RigExecBakedOpOriginKind::OpNode)
        return {origin->kind, origin->object, origin->part};
    return {RigExecBakedOriginKindOf(step.kind), step.object, step.part};
}

int
RigExecBakedRevisionOfOpStep(const RigExecBakedProgramImpl &B,
                             const RigExecBakedStep &step, int *group)
{
    if (group)
        *group = -1;
    const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(B, step);
    if (origin && origin->kind != RigExecBakedOpOriginKind::OpNode)
        return -1;
    const RigExecBakedOpProgram *op = B.opProgram.get();
    const bool chain =
        step.kind == K::OpChainHead || step.kind == K::OpChainRange;
    if (!op || step.object < 0 || (!chain && step.kind != K::OpNode))
        return -1;
    const std::vector<int> &revisions =
        chain ? op->chainRevision : op->nodeRevision;
    int id = size_t(step.object) < revisions.size()
                 ? revisions[size_t(step.object)]
                 : -1;
    if (id < 0 || step.kind != K::OpChainRange)
        return id;
    // A range step is its segment's first member's revision's.
    const uint32_t groups = op->layout.chains[size_t(step.object)].Groups();
    const std::vector<RigExecNodeId> &members =
        op->layout.chainDescs[size_t(step.object)].members;
    const uint32_t segment = uint32_t(step.part) / groups;
    if (segment < members.size() &&
        members[segment] < op->nodeRevision.size() &&
        op->nodeRevision[members[segment]] >= 0)
        id = op->nodeRevision[members[segment]];
    // A revision whose op runs as two segments (a plugin op, then its blend)
    // names only its first segment's steps.
    if (segment > 0 && segment < members.size() &&
        members[segment - 1] < op->nodeRevision.size() &&
        op->nodeRevision[members[segment - 1]] == id)
        return -1;
    if (group)
        *group = int(uint32_t(step.part) % groups);
    return id;
}

void
RigExecBakedOpStepRevisions(const RigExecBakedProgramImpl &B,
                            const RigExecBakedStep &step, std::vector<int> *ids)
{
    ids->clear();
    const RigExecBakedOpProgram *op = B.opProgram.get();
    if (!op || step.object < 0 ||
        size_t(step.object) >= op->layout.chainDescs.size() ||
        (step.kind != K::OpChainHead && step.kind != K::OpChainRange))
        return;
    const RigExecChainDesc &desc = op->layout.chainDescs[size_t(step.object)];
    uint32_t first = 0, last = uint32_t(desc.members.size());
    if (step.kind == K::OpChainRange) {
        const uint32_t groups = op->layout.chains[size_t(step.object)].Groups();
        first = groups ? uint32_t(step.part) / groups : 0;
        last = first;
        while (last < desc.members.size() && desc.segments[last] == first)
            ++last;
    }
    for (uint32_t m = first; m < last; ++m) {
        const uint32_t n = desc.members[m];
        const int id = n < op->nodeRevision.size() ? op->nodeRevision[n] : -1;
        if (id >= 0 && std::find(ids->begin(), ids->end(), id) == ids->end())
            ids->push_back(id);
    }
}

void
RigExecBakedProgramTesting::SetOpInjector(
    std::function<bool(const RigExecBakedProgramImpl &,
                       RigExecBakedOpInjection *)>
        injector)
{
    gOpInjector = std::move(injector);
}

bool
RigExecBakedBuildOpSteps(RigExecBakedProgramImpl *program, std::string *error)
{
    RigExecBakedProgramImpl &B = *program;
    B.opProgram.reset();
    B.opState.reset();
    auto op = std::make_shared<RigExecBakedOpProgram>();
    eval::OpStepLayout &layout = op->layout;
    bool matrices = false;
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains)
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions)
            matrices = matrices || revision.OpNodes();
    if ((!B.opNodeOrigins.empty() || matrices) &&
        !(RigExecSceneAvailable() ? RigExecDispatchEnsureOpRegistry(error)
                                  : RigExecEnsureBuiltinRegistry(error)))
        return false;
    std::vector<RigExecBakedOpFeed> packets, fields;
    std::vector<std::pair<RigExecNodeId, int>> nodeRevision;
    std::vector<PointJoin> joins;
    // The declared inputs External binders pinned, by revision: an authored
    // edit rebuilds, an override that reaches one stops the roles standing.
    std::vector<std::pair<int, uint32_t>> pins;
    std::vector<SkinReach> reach;
    std::vector<int> apart;
    // A member reading its own chain through a declared phase heads an op
    // chain of its own, whose head runs once that version is stored.
    for (size_t c = 0; c < B.chains.size(); ++c)
        for (size_t r = 0; r < B.chains[c].revisions.size(); ++r) {
            const RigExecBakedProgramImpl::GeomRevision &revision =
                B.chains[c].revisions[r];
            const auto own = [c](const RigExecBakedPointsBinding &binding) {
                return std::any_of(binding.candidates.begin(),
                                   binding.candidates.end(),
                                   [c](const RigExecBakedPointVersion &v) {
                                       return size_t(v.chain) == c;
                                   });
            };
            bool reads = std::any_of(revision.pointBindings.begin(),
                                     revision.pointBindings.end(), own);
            for (const auto &channel : revision.blendChannels)
                for (const auto &sample : channel.samples)
                    reads = reads || (sample.pointBinding.id >= 0 &&
                                      own(sample.pointBinding));
            // So does one whose weight field measures the version entering
            // it, which its head reads.
            const bool fieldReads =
                r > 0 && revision.weightField >= 0 &&
                B.weightFields[size_t(revision.weightField)].form ==
                    RigExecBakedProgramImpl::WeightField::Form::Revision;
            if (revision.OpNodes() && (reads || fieldReads))
                apart.push_back(B.chainRevisionBegin[c] + int(r));
        }
    std::unique_ptr<RigExecRigDescBuilder> builder;
    RigExecBakedOpInjection injection;
    bool injected = false;
    std::shared_ptr<const RigExecRigDesc> desc;
    std::string why;
    // A member the compiler did not put in the range chain of the node
    // feeding it reads its stored entering version instead, and the rig is
    // built again.
    for (;;) {
        builder = std::make_unique<RigExecRigDescBuilder>();
        layout = eval::OpStepLayout();
        packets.clear();
        fields.clear();
        nodeRevision.clear();
        joins.clear();
        pins.clear();
        reach.clear();
        if (!RigExecBakedAddPropertyOps(B, builder.get(), &layout, error) ||
            !RigExecBakedAddWeightFieldOps(B, builder.get(), &layout, false,
                                           &fields, error) ||
            !AddPoseWalkOps(B, builder.get(), &layout, error))
            return false;
        RigExecBakedAddVolumePlacementOps(B, builder.get(), &layout);
        if (!RigExecBakedAddWeightPacketOps(B, builder.get(), &layout, &packets,
                                            error) ||
            !RigExecBakedAddWeightFieldOps(B, builder.get(), &layout, true,
                                           &fields, error) ||
            !RigExecBakedAddDerivedOps(B, builder.get(), &layout, error) ||
            !RigExecBakedAddProviderOps(B, builder.get(), &layout, error) ||
            !RigExecBakedAddComposeOps(B, builder.get(), &layout, error) ||
            !AddPointChainOps(B, builder.get(), &layout, packets, fields, apart,
                              &nodeRevision, &joins, &pins, &reach, error))
            return false;
        injection = RigExecBakedOpInjection();
        injection.builder = builder.get();
        injected = gOpInjector && gOpInjector(B, &injection);
        if (B.opNodeOrigins.empty() && nodeRevision.empty() && !injected)
            return true;
        for (size_t k = 0; k < B.nativeSources.size(); ++k)
            for (uint8_t read = 0; read < 2; ++read)
                layout.writtenInputs.push_back(
                    {uint8_t(eval::OpWrittenKind::NativeSource), uint32_t(k),
                     read});
        for (size_t k = 0; k < B.xformSlots.size(); ++k)
            for (uint8_t read = 0; read < 2; ++read)
                layout.writtenInputs.push_back(
                    {uint8_t(eval::OpWrittenKind::XformSeed), uint32_t(k),
                     read});
        for (const int slot : B.interveningSlots)
            layout.writtenInputs.push_back(
                {uint8_t(eval::OpWrittenKind::Intervening), uint32_t(slot), 0});
        eval::BindOpFreeInputs(
            &layout, builder.get(),
            [&layout](uint32_t w) -> const RigExecTypeHandle & {
                const eval::OpWrittenInput &written = layout.writtenInputs[w];
                if (written.kind == uint8_t(eval::OpWrittenKind::Intervening))
                    return rigExecStd::Mat4rType();
                if (!written.read)
                    return rigExecRig::PointFrameType();
                return written.kind == uint8_t(eval::OpWrittenKind::XformSeed)
                           ? rigExecStd::Mat4rType()
                           : rigExecStd::BoolType();
            });
        desc = builder->Build(&why);
        if (!desc)
            return Fail(error, why);
        RigExecCompileOptions options;
        options.hostOrder = true;
        options.hostCompiledOrder = true;
        options.useSimd = B.useSimd;
        layout.program = RigExecCompile(*desc, options, &why);
        if (!layout.program)
            return Fail(error, why);
        std::vector<uint32_t> chainOf(RigExecProgramNodeCount(*layout.program),
                                      kRigExecInvalidIndex);
        for (size_t c = 0; c < RigExecProgramChainCount(*layout.program); ++c) {
            RigExecChainDesc chain;
            RigExecProgramChainAt(*layout.program, c, &chain);
            for (const uint32_t n : chain.members)
                chainOf[n] = uint32_t(c);
        }
        const size_t before = apart.size();
        for (const PointJoin &join : joins)
            if (chainOf[join.from] != chainOf[join.to])
                apart.push_back(join.revision);
        if (apart.size() == before)
            break;
    }
    for (const auto &[id, input] : pins) {
        const auto &[c, r] = B.revisionIndex[size_t(id)];
        RigExecBakedProgramImpl::GeomRevision &revision =
            B.chains[size_t(c)].revisions[size_t(r)];
        const int k = revision.leaves.decl.externalBegin + int(input);
        const SdfPath &path = revision.leaves.decl.keys[size_t(k)].path;
        if (path.IsPropertyPath()) {
            B.rebuild.insert(path);
            B.named.insert(path);
            B.prims.insert(path.GetPrimPath());
        }
        RigExecBakedRolePin pin;
        pin.kind = RigExecBakedRolePin::Kind::NoLayoutOverride;
        pin.leaf = k;
        revision.pins.push_back(pin);
    }
    const uint32_t lookupBase = uint32_t(layout.lookups.size());
    for (eval::OpHostInput input : injection.hostInputs) {
        if (input.source == eval::OpHostSource::Lookup)
            input.object += lookupBase;
        layout.hostInputs.push_back(input);
    }
    for (eval::OpLookup lookup : injection.lookups) {
        if (lookup.source == uint8_t(eval::OpLookupSource::List) ||
            lookup.source == uint8_t(eval::OpLookupSource::Joined) ||
            lookup.source == uint8_t(eval::OpLookupSource::Selected))
            lookup.object += lookupBase;
        layout.lookups.push_back(lookup);
    }
    layout.hostOutputs.insert(layout.hostOutputs.end(),
                              injection.hostOutputs.begin(),
                              injection.hostOutputs.end());
    const size_t chains = RigExecProgramChainCount(*layout.program);
    layout.chains.assign(chains, eval::OpChainLayout());
    op->nodeRevision.assign(RigExecProgramNodeCount(*layout.program), -1);
    for (const auto &[node, id] : nodeRevision)
        op->nodeRevision[node] = id;
    op->listReachOf.assign(op->nodeRevision.size(), kRigExecInvalidIndex);
    op->listReach.clear();
    for (SkinReach &entry : reach) {
        op->listReachOf[entry.first] = uint32_t(op->listReach.size());
        op->listReach.push_back(std::move(entry.second));
    }
    op->chainRevision.assign(chains, -1);
    std::vector<uint32_t> chainOfNode(RigExecProgramNodeCount(*layout.program),
                                      kRigExecInvalidIndex);
    std::vector<uint32_t> memberOfNode(chainOfNode.size(),
                                       kRigExecInvalidIndex);
    std::vector<size_t> members(chains, 0);
    for (size_t c = 0; c < chains; ++c) {
        RigExecChainDesc desc;
        RigExecProgramChainAt(*layout.program, c, &desc);
        members[c] = desc.members.size();
        if (!desc.members.empty())
            op->chainRevision[c] = op->nodeRevision[desc.members[0]];
        for (uint32_t m = 0; m < desc.members.size(); ++m) {
            chainOfNode[desc.members[m]] = uint32_t(c);
            memberOfNode[desc.members[m]] = m;
        }
    }
    std::vector<char> placed(chains, 0);
    for (const eval::OpHostInput &input : layout.hostInputs) {
        const uint32_t c = input.node < chainOfNode.size()
                               ? chainOfNode[input.node]
                               : kRigExecInvalidIndex;
        uint32_t from = input.object;
        if (input.source == eval::OpHostSource::Lookup) {
            RigExecNodeDesc node;
            if (c == kRigExecInvalidIndex ||
                input.object >= layout.lookups.size() ||
                layout.lookups[input.object].source !=
                    uint8_t(eval::OpLookupSource::ChainVersion) ||
                !RigExecProgramNodeAt(*layout.program, input.node, &node) ||
                input.port >= node.values.size() ||
                !(node.op->ports[input.port].flags &
                  (kRigExecPortPointwise | kRigExecPortNeighbourhood)))
                continue;
            from = layout.lookups[input.object].object;
        } else if (input.source != eval::OpHostSource::ChainPoints) {
            continue;
        }
        if (c == kRigExecInvalidIndex)
            return Fail(error, "node " + std::to_string(input.node) +
                                   " reads chain points outside a range chain");
        if (from >= B.chains.size() || B.chains[from].groupBounds.size() < 2)
            return Fail(error, "point chain " + std::to_string(from) +
                                   " is not cut into vertex groups");
        if (placed[c] && layout.chains[c].pointChain != from)
            return Fail(error, "range chain " + std::to_string(c) +
                                   " reads two point chains");
        layout.chains[c].pointChain = from;
        layout.chains[c].bounds = B.chains[from].groupBounds;
        placed[c] = 1;
    }
    for (size_t c = 0; c < chains; ++c)
        if (!placed[c])
            return Fail(error, "range chain " + std::to_string(c) +
                                   " reads no point chain");
    for (const eval::OpHostOutput &output : layout.hostOutputs) {
        if (output.target != uint8_t(eval::OpOutputTarget::ChainGroup) ||
            output.node >= chainOfNode.size() ||
            chainOfNode[output.node] == kRigExecInvalidIndex)
            continue;
        eval::OpChainLayout &chain = layout.chains[chainOfNode[output.node]];
        const size_t groups = chain.Groups();
        if (output.object >= B.revisionIndex.size() ||
            uint32_t(B.revisionIndex[output.object].first) != chain.pointChain)
            return Fail(error, "node " + std::to_string(output.node) +
                                   " stores into revision " +
                                   std::to_string(output.object) +
                                   ", which is not of its point chain");
        const auto &[pointChain, r] = B.revisionIndex[output.object];
        const std::vector<char> &written =
            B.chains[size_t(pointChain)].revisions[size_t(r)].groupWritten;
        if (written.size() != groups)
            return Fail(error, "revision " + std::to_string(output.object) +
                                   " is cut into " +
                                   std::to_string(written.size()) +
                                   " groups, its range chain into " +
                                   std::to_string(groups));
        if (chain.writes.empty())
            chain.writes.assign(members[chainOfNode[output.node]] * groups, 1);
        const size_t row = size_t(memberOfNode[output.node]) * groups;
        for (size_t g = 0; g < groups; ++g)
            chain.writes[row + g] = chain.writes[row + g] && written[g];
    }
    for (eval::OpChainLayout &chain : layout.chains)
        if (std::find(chain.writes.begin(), chain.writes.end(), 0) ==
            chain.writes.end())
            chain.writes.clear();
    op->desc = desc;
    op->useSimd = B.useSimd;
    const RigExecRegistry &registry = RigExecRegistry::Get();
    for (const RigExecBakedOpInjection::Constant &constant :
         injection.constants) {
        RigExecNodeDesc node;
        RigExecProgramNodeAt(*layout.program, constant.node, &node);
        eval::OpConstant bytes;
        bytes.node = constant.node;
        bytes.port = constant.port;
        if (!node.op || constant.port >= node.values.size() ||
            !ConstantBytes(
                constant.value,
                *registry.TypeAt(node.op->ports[constant.port].type->Index())
                     .desc,
                &bytes.bytes))
            return Fail(error, "the value fixed for input " +
                                   std::to_string(constant.port) + " of node " +
                                   std::to_string(constant.node) +
                                   " is not of its type");
        layout.constants.push_back(std::move(bytes));
    }
    if (!eval::LayOutOpSteps(&layout, error))
        return false;
    if (!eval::IndexOpWrittenInputs(layout, eval::OpWrittenKind::DeltaBase, 2,
                                    B.deltaBasePaths.size(),
                                    &op->deltaBaseInputs, error) ||
        !eval::IndexOpWrittenInputs(layout, eval::OpWrittenKind::NativeSource,
                                    2, B.nativeSources.size(),
                                    &op->nativeInputs, error) ||
        !eval::IndexOpWrittenInputs(layout, eval::OpWrittenKind::XformSeed, 2,
                                    B.xformSlots.size(), &op->xformInputs,
                                    error) ||
        !eval::IndexOpWrittenInputs(layout, eval::OpWrittenKind::Intervening, 1,
                                    B.paths.size(), &op->interveningInputs,
                                    error))
        return false;
    B.propertyKeyHold.assign(layout.lookups.size(), VtArray<GfVec2f>());
    B.propertyPointHold.assign(layout.lookups.size(), VtVec3fArray());
    B.revisionLeafHold.assign(layout.lookups.size(), VtValue());
    B.chainVersionGather.assign(layout.lookups.size(), {});
    op->outputs = injection.outputs;
    for (const auto &[name, output] : op->outputs) {
        RigExecValueRef ref;
        const RigExecTypeDesc *type =
            RigExecResolveOutput(*layout.program, output, &ref) && ref.type
                ? registry.TypeAt(ref.type->Index()).desc
                : nullptr;
        if (!type || std::string(type->nameSpace) != "std" ||
            std::string(type->name) != "Vec3fArray")
            return Fail(error, "output " + name + " is not a point array");
    }
    op->matchOutputs = eval::IndexMatchOutputs(layout);
    auto state = std::make_shared<eval::OpStepState>();
    bool halo = false;
    for (uint32_t c = 0; c < layout.chains.size() && !halo; ++c)
        halo = ChainHasHalo(layout, c);
    if (halo && !BindOpRun(B, *op, state.get(), error))
        return false;
    FindHaloGroups(op.get(), state->run.get());
    EmitOpSteps(&B, *op);
    if (state->run)
        state->run->ReleaseOwner();
    B.opProgram = std::move(op);
    B.opState = std::move(state);
    return true;
}

std::vector<std::vector<uint32_t>>
RigExecBakedOpBatchGroups(const RigExecBakedProgramImpl &B, size_t limit)
{
    std::vector<std::vector<uint32_t>> groups;
    limit = std::min(limit, eval::kOpBatchStepNodes);
    const RigExecBakedOpProgram *op = B.opProgram.get();
    if (!op || !op->layout.program || !op->desc ||
        limit < kRigExecBakedMinOpBatch)
        return groups;
    const eval::OpStepLayout &layout = op->layout;
    std::unordered_map<const RigExecOpDesc *, uint32_t> opNumber;
    std::vector<std::tuple<int, uint32_t, uint32_t>> keyed;
    for (uint32_t c = 0; c < B.opGraph->ops.size(); ++c) {
        const RigExecBakedStep &step = B.steps[B.opGraph->ops[c].originalIndex];
        if (step.kind != K::OpNode || step.isHead || step.object < 0 ||
            !eval::OpNodeBatchable(layout, size_t(step.object)) ||
            RigExecBakedDerivedOf(B, step) >= 0 ||
            RigExecBakedPropertyPartOf(B, step, nullptr, nullptr) ||
            RigExecBakedWaitsForGpu(B, step) ||
            std::any_of(step.writes.begin(), step.writes.end(),
                        [](const RigExecBakedSlotRange &write) {
                            return write.domain == D::ChainBase;
                        }))
            continue;
        const RigExecOpDesc *desc = layout.nodes[size_t(step.object)].op;
        const uint32_t number =
            opNumber.emplace(desc, uint32_t(opNumber.size())).first->second;
        keyed.emplace_back(step.level, number, c);
    }
    std::sort(keyed.begin(), keyed.end());
    for (size_t at = 0; at < keyed.size();) {
        size_t end = at;
        while (end < keyed.size() &&
               std::get<0>(keyed[end]) == std::get<0>(keyed[at]) &&
               std::get<1>(keyed[end]) == std::get<1>(keyed[at]))
            ++end;
        for (size_t from = at; end - from >= kRigExecBakedMinOpBatch;) {
            const size_t to = std::min(end, from + limit);
            if (to - from < kRigExecBakedMinOpBatch)
                break;
            groups.emplace_back();
            for (size_t k = from; k < to; ++k)
                groups.back().push_back(std::get<2>(keyed[k]));
            from = to;
        }
        at = end;
    }
    return groups;
}

bool
RigExecBakedAdoptOpBatches(RigExecBakedProgramImpl *program, std::string *error)
{
    RigExecBakedProgramImpl &B = *program;
    if (!B.opProgram || !B.opState)
        return true;
    const RigExecBakedOpProgram &source = *B.opProgram;
    const size_t nodes = source.layout.nodes.size();
    std::vector<uint32_t> levels(nodes, kRigExecInvalidIndex);
    uint32_t level = 0;
    for (const RigExecOpCluster &cluster : B.opGraph->clusters) {
        if (!cluster.batch)
            continue;
        for (const uint32_t c : cluster.members)
            levels[size_t(B.steps[B.opGraph->ops[c].originalIndex].object)] =
                level;
        ++level;
    }
    if (!level) {
        if (B.opState->run)
            return true;
        if (!BindOpRun(B, source, B.opState.get(), error))
            return false;
        B.opState->run->ReleaseOwner();
        return true;
    }
    std::string why;
    auto op = std::make_shared<RigExecBakedOpProgram>(source);
    op->layout.program =
        RigExecRebatch(*source.desc, *source.layout.program, levels, &why);
    if (!op->layout.program)
        return Fail(error, why);
    eval::IndexOpBatches(&op->layout);
    for (const RigExecOpCluster &cluster : B.opGraph->clusters) {
        if (!cluster.batch)
            continue;
        const uint32_t first = uint32_t(
            B.steps[B.opGraph->ops[cluster.members.front()].originalIndex]
                .object);
        const uint32_t batch = op->layout.batchOf[first];
        if (op->layout.batchSizes[batch] != cluster.members.size())
            return Fail(error,
                        "batch " + std::to_string(batch) + " holds " +
                            std::to_string(op->layout.batchSizes[batch]) +
                            " nodes, its cluster " +
                            std::to_string(cluster.members.size()));
    }
    eval::OpStepState &state = *B.opState;
    if (!BindOpRun(B, *op, &state, error))
        return false;
    state.run->ReleaseOwner();
    B.opProgram = std::move(op);
    return true;
}

bool
RigExecBakedRunOpBatchNodes(RigExecBakedProgramImpl *program,
                            RigExecBakedStep *const *steps, size_t count)
{
    RigExecBakedProgramImpl &B = *program;
    uint32_t nodes[eval::kOpBatchStepNodes];
    if (!B.opProgram || !B.opState || count > eval::kOpBatchStepNodes)
        return false;
    for (size_t k = 0; k < count; ++k)
        nodes[k] = uint32_t(steps[k]->object);
    std::string error;
    return eval::RunOpBatch(
        B.opProgram->layout, [&](size_t k) { return BakedOpHost{B, steps[k]}; },
        B.opState.get(), nodes, count, &error);
}

void
RigExecBakedRunOpStep(RigExecBakedProgramImpl *program, RigExecBakedStep *step)
{
    RigExecBakedProgramImpl &B = *program;
    step->failed = false;
    step->diagnostics.clear();
    if (!B.opProgram || !B.opState) {
        step->failed = true;
        step->diagnostics.push_back("op nodes: the program holds none");
        return;
    }
    if (const int d = RigExecBakedDerivedOf(B, *step); d >= 0) {
        const auto &[c, k] = B.derivedIndex[size_t(d)];
        RigExecBakedProgramImpl::GeomChain &chain = B.chains[size_t(c)];
        RigExecBakedProgramImpl::GeomChain::Derived &derived =
            chain.derived[size_t(k)];
        // A GPU chain's points arrive at the publication boundary, which
        // runs this step then (RigExecBakedResolveGpuChains).
        if (chain.gpu && !B.gpuBoundary)
            return;
        const VtVec3fArray published = derived.result;
        RigExecBakedPrepareDerivedBase(&derived, step);
        if (!chain.haveBase || !derived.haveBase) {
            if (published.cdata() != derived.result.cdata() ||
                published.size() != derived.result.size())
                ++derived.resultVersion;
            return;
        }
    }
    if (RigExecBakedDeferToGpu(&B, *step)) {
        RigExecBakedRunOpChainPrologue(&B, step, false);
        return;
    }
    const BakedOpHost host{B, step};
    eval::OpStepState &state = *B.opState;
    std::string error;
    size_t chain = 0, part = 0;
    const bool property = RigExecBakedPropertyPartOf(B, *step, &chain, &part);
    if (property) {
        step->lines.clear();
        RigExecBakedPropertyInputLines(B, chain, part, &step->lines);
    }
    if (!B.gpuBoundary)
        RigExecBakedRunOpChainPrologue(&B, step, false);
    const eval::OpStepKind kind = eval::OpStepKind(uint8_t(step->kind));
    RigExecNodeId failed = kRigExecInvalidIndex;
    const bool ran = eval::RunOpStep(B.opProgram->layout, host, &state, kind,
                                     step->object, step->part, &error, &failed);
    if (RigExecBakedDerivedOf(B, *step) >= 0)
        eval::ReleaseOpLookups(B.opProgram->layout, &state,
                               size_t(step->object));
    if (ran)
        return;
    step->failed = true;
    const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(B, *step);
    const std::vector<int> &nodeRevision = B.opProgram->nodeRevision;
    const int failedRevision =
        failed < nodeRevision.size() ? nodeRevision[failed] : -1;
    if (property)
        step->diagnostics.push_back(
            B.propertyChains[chain].revisions[part - 1].linePrefix + ": " +
            error);
    else if (origin && origin->family == RigExecBakedOpFamily::WeightPacket)
        step->diagnostics.push_back(
            B.weightProgram[size_t(origin->object)].name + ": " + error);
    else if (origin && origin->family == RigExecBakedOpFamily::PoseCommit)
        step->diagnostics.push_back(
            RigExecBakedCommitFailure(B, origin->object, error));
    else if (origin && origin->family == RigExecBakedOpFamily::Constraint)
        step->diagnostics.push_back(
            RigExecBakedConstraintFailure(B, origin->object, error));
    else if (!origin && failedRevision >= 0 &&
             size_t(failedRevision) < B.revisionIndex.size())
        step->diagnostics.push_back(
            B.chains[size_t(B.revisionIndex[size_t(failedRevision)].first)]
                .revisions[size_t(
                    B.revisionIndex[size_t(failedRevision)].second)]
                .moverPathText +
            ": " + error);
    else if (origin && origin->family == RigExecBakedOpFamily::Solver)
        step->diagnostics.push_back(
            RigExecBakedSolverFailure(B, origin->object, error));
    else if (origin && origin->family == RigExecBakedOpFamily::Derived) {
        const auto &[c, k] = B.derivedIndex[size_t(origin->object)];
        step->diagnostics.push_back(
            B.chains[size_t(c)].derived[size_t(k)].targetText + ": " + error);
    } else if (const int named = RigExecBakedRevisionOfOpStep(B, *step);
               !origin && named >= 0 && size_t(named) < B.revisionIndex.size())
        step->diagnostics.push_back(
            B.chains[size_t(B.revisionIndex[size_t(named)].first)]
                .revisions[size_t(B.revisionIndex[size_t(named)].second)]
                .moverPathText +
            ": " + error);
    else if (origin && origin->family == RigExecBakedOpFamily::WeightField)
        step->diagnostics.push_back(
            B.weightProgram[size_t(B.weightFields[size_t(origin->object)]
                                       .nodeObjects[size_t(origin->part)])]
                .name +
            ": " + error);
    else
        step->diagnostics.push_back(error);
}

bool
RigExecBakedReadOpMember(const RigExecBakedProgramImpl &B, uint32_t node,
                         bool skin, RigExecBakedOpMember *member,
                         std::vector<GfMatrix4d> *transforms)
{
    if (!B.opProgram || !B.opState)
        return false;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    if (node >= layout.lookupsOf.size())
        return false;
    *member = RigExecBakedOpMember();
    const uint32_t weightsPort = skin ? rigExecOps::SkinWeights().Index()
                                      : rigExecOps::BlendShapeWeights().Index();
    const uint32_t enabledPort = skin ? rigExecOps::SkinEnabled().Index()
                                      : rigExecOps::BlendShapeEnabled().Index();
    const uint32_t defaultPort =
        skin ? rigExecOps::SkinDefaultWeight().Index()
             : rigExecOps::BlendShapeDefaultWeight().Index();
    bool found = !skin;
    if (skin && node < layout.nodes.size()) {
        const std::vector<uint32_t> &joints =
            layout.nodes[node].lists[rigExecOps::SkinJoints().Index()];
        transforms->resize(joints.size());
        found = !joints.empty();
        for (size_t k = 0; k < joints.size(); ++k) {
            RigExecValueRef ref;
            ref.value = joints[k];
            const auto *m = static_cast<const rigExecStd::Mat4r *>(
                B.opState->run->GetValue(ref));
            if (!m)
                return false;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    (*transforms)[k][r][c] = (*m)[r][c];
        }
    }
    for (const uint32_t i : layout.lookupsOf[node]) {
        const eval::OpPortValue *value = B.opState->lookedUp[i].get();
        if (!value)
            continue;
        const uint32_t port = layout.hostInputs[i].port;
        const void *data = value->Value();
        if (port == weightsPort) {
            const auto &weights =
                *static_cast<const rigExecStd::RigExecArray<float> *>(data);
            member->weights = weights.Data();
            member->weightCount = weights.Size();
        } else if (port == enabledPort) {
            member->enabled = *static_cast<const uint8_t *>(data) != 0;
        } else if (port == defaultPort) {
            member->defaultWeight = *static_cast<const float *>(data);
        }
    }
    return found;
}

const void *
RigExecBakedOpLookedUp(const RigExecBakedProgramImpl &B, uint32_t node,
                       const RigExecPortHandle &port)
{
    if (!B.opProgram || !B.opState)
        return nullptr;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    if (node >= layout.lookupsOf.size())
        return nullptr;
    for (const uint32_t i : layout.lookupsOf[node]) {
        if (layout.hostInputs[i].port != port.Index())
            continue;
        const eval::OpPortValue *value = B.opState->lookedUp[i].get();
        return value ? value->Value() : nullptr;
    }
    return nullptr;
}

const void *
RigExecBakedOpOutput(const RigExecBakedProgramImpl &B, uint32_t node,
                     const RigExecPortHandle &port)
{
    if (!B.opProgram || !B.opState || !B.opState->run ||
        node >= B.opProgram->layout.nodes.size())
        return nullptr;
    RigExecValueRef ref;
    ref.value = B.opProgram->layout.nodes[node].values[port.Index()];
    return B.opState->run->GetValue(ref);
}

bool
RigExecBakedLookUpOpStep(RigExecBakedProgramImpl *program,
                         RigExecBakedStep *step)
{
    RigExecBakedProgramImpl &B = *program;
    if (!B.opProgram || !B.opState || step->object < 0)
        return false;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    const BakedOpHost host{B, step};
    std::string error;
    const auto lookUp = [&](RigExecNodeId node) {
        return eval::ResolveOpLookups(layout, host, B.opState.get(), node,
                                      &error, false);
    };
    if (step->kind == K::OpNode)
        return lookUp(RigExecNodeId(step->object));
    const std::vector<RigExecNodeId> &members =
        layout.chainDescs[size_t(step->object)].members;
    return std::all_of(members.begin(), members.end(), lookUp);
}

bool
RigExecBakedOpNodeRuns(const RigExecBakedProgramImpl &B, uint32_t node,
                       const RigExecOpHandle &op)
{
    return B.opProgram && node < B.opProgram->layout.nodes.size() &&
           B.opProgram->layout.nodes[node].op ==
               RigExecRegistry::Get().Op(op).desc;
}

bool
RigExecBakedDeltaBase(const RigExecBakedProgramImpl &B, size_t k,
                      RrMat4r *matrix, bool *ok)
{
    matrix->SetIdentity();
    *ok = false;
    if (!B.opProgram || !B.opState || !B.opState->run ||
        2 * k + 1 >= B.opProgram->deltaBaseInputs.size())
        return false;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    const RigExecRunState &run = *B.opState->run;
    const auto *m = static_cast<const RigExecReal *>(
        eval::OpWrittenValue(layout, run, B.opProgram->deltaBaseInputs[2 * k]));
    const auto *flag = static_cast<const uint8_t *>(eval::OpWrittenValue(
        layout, run, B.opProgram->deltaBaseInputs[2 * k + 1]));
    if (!m || !flag)
        return false;
    RigExecConvertElements(m, 16, &(*matrix)[0][0]);
    *ok = *flag != 0;
    return true;
}

bool
RigExecBakedNativeFrame(const RigExecBakedProgramImpl &B, size_t k,
                        RrPointFrame *frame, bool *ok)
{
    *frame = RrPointFrame();
    *ok = false;
    if (!B.opProgram || !B.opState || !B.opState->run ||
        2 * k + 1 >= B.opProgram->nativeInputs.size())
        return false;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    const RigExecRunState &run = *B.opState->run;
    const auto *value = static_cast<const rigExecRig::PointFrame *>(
        eval::OpWrittenValue(layout, run, B.opProgram->nativeInputs[2 * k]));
    const auto *flag = static_cast<const uint8_t *>(eval::OpWrittenValue(
        layout, run, B.opProgram->nativeInputs[2 * k + 1]));
    if (!value || !flag)
        return false;
    for (size_t i = 0; i < 4; ++i)
        frame->points[i] = RigExecConvertVec3<RrVec3r>(value->points[i]);
    frame->flags = value->flags;
    *ok = *flag != 0;
    return true;
}

bool
RigExecBakedXformSeed(const RigExecBakedProgramImpl &B, size_t k,
                      RrPointFrame *frame, RrMat4r *matrix)
{
    *frame = RrPointFrame();
    matrix->SetIdentity();
    if (!B.opProgram || !B.opState || !B.opState->run ||
        2 * k + 1 >= B.opProgram->xformInputs.size())
        return false;
    const eval::OpStepLayout &layout = B.opProgram->layout;
    const RigExecRunState &run = *B.opState->run;
    const auto *value = static_cast<const rigExecRig::PointFrame *>(
        eval::OpWrittenValue(layout, run, B.opProgram->xformInputs[2 * k]));
    const auto *m = static_cast<const RigExecReal *>(
        eval::OpWrittenValue(layout, run, B.opProgram->xformInputs[2 * k + 1]));
    if (!value || !m)
        return false;
    for (size_t i = 0; i < 4; ++i)
        frame->points[i] = RigExecConvertVec3<RrVec3r>(value->points[i]);
    frame->flags = value->flags;
    RigExecConvertElements(m, 16, &(*matrix)[0][0]);
    return true;
}

RrMat4r
RigExecBakedIntervening(const RigExecBakedProgramImpl &B, size_t slot)
{
    RrMat4r matrix;
    matrix.SetIdentity();
    if (!B.opProgram || !B.opState || !B.opState->run ||
        slot >= B.opProgram->interveningInputs.size())
        return matrix;
    const auto *m = static_cast<const RigExecReal *>(
        eval::OpWrittenValue(B.opProgram->layout, *B.opState->run,
                             B.opProgram->interveningInputs[slot]));
    if (m)
        RigExecConvertElements(m, 16, &matrix[0][0]);
    return matrix;
}

RigExecBakedStageInputEdit::RigExecBakedStageInputEdit(
    const RigExecBakedProgramImpl &B)
{
    if (!B.opProgram || !B.opState || !B.opState->run ||
        B.opProgram->layout.writtenInputs.empty())
        return;
    _op = B.opProgram.get();
    _run = B.opState->run.get();
    _writer = _run->BeginInputEdit();
}

bool
RigExecBakedStageInputEdit::_Write(const std::vector<uint32_t> &inputs,
                                   size_t k, const void *value, bool ok)
{
    if (!_run)
        return true;
    const uint8_t flag = ok ? 1 : 0;
    return _writer.IsOpen() && 2 * k + 1 < inputs.size() &&
           eval::WriteOpInput(_op->layout, &_writer, inputs[2 * k], value) &&
           eval::WriteOpInput(_op->layout, &_writer, inputs[2 * k + 1], &flag);
}

bool
RigExecBakedStageInputEdit::DeltaBase(size_t k, const GfMatrix4d &matrix,
                                      bool ok)
{
    const RrMat4r real = RigExecToRr(matrix);
    return _Write(_op ? _op->deltaBaseInputs : _none, k, real.data(), ok);
}

bool
RigExecBakedStageInputEdit::NativeSource(size_t k, const GfMatrix4d &matrix,
                                         bool ok)
{
    const RrPointFrame frame =
        ok ? RigExecFrameFromMatrix(RigExecToRr(matrix)) : RrPointFrame();
    rigExecRig::PointFrame value;
    value.points = frame.points;
    value.flags = frame.flags;
    return _Write(_op ? _op->nativeInputs : _none, k, &value, ok);
}

bool
RigExecBakedStageInputEdit::Intervening(size_t slot, const GfMatrix4d &matrix)
{
    if (!_run)
        return true;
    const RrMat4r real = RigExecToRr(matrix);
    return _writer.IsOpen() && slot < _op->interveningInputs.size() &&
           eval::WriteOpInput(_op->layout, &_writer,
                              _op->interveningInputs[slot], real.data());
}

bool
RigExecBakedStageInputEdit::XformSeed(size_t k, const GfMatrix4d &matrix)
{
    if (!_run)
        return true;
    const std::vector<uint32_t> &inputs = _op->xformInputs;
    const RrMat4r real = RigExecToRr(matrix);
    const RrPointFrame frame = RigExecFrameFromMatrix(real);
    rigExecRig::PointFrame value;
    value.points = frame.points;
    value.flags = frame.flags;
    return _writer.IsOpen() && 2 * k + 1 < inputs.size() &&
           eval::WriteOpInput(_op->layout, &_writer, inputs[2 * k], &value) &&
           eval::WriteOpInput(_op->layout, &_writer, inputs[2 * k + 1],
                              real.data());
}

bool
RigExecBakedStageInputEdit::Commit()
{
    if (!_run)
        return true;
    if (!_writer.IsOpen())
        return false;
    _writer.Commit();
    _run->AcquireInputs();
    return true;
}

bool
RigExecBakedCloneOpState(const RigExecBakedProgramImpl &source,
                         RigExecBakedProgramImpl *clone, std::string *error)
{
    clone->opProgram = source.opProgram;
    clone->opState.reset();
    if (!source.opProgram || !source.opState)
        return true;
    auto state = std::make_shared<eval::OpStepState>();
    state->run = source.opState->run->Clone();
    state->versions = source.opState->versions;
    state->groupVersions = source.opState->groupVersions;
    state->haloReads = source.opState->haloReads;
    const RigExecBakedOpProgram &op = *source.opProgram;
    const BakedOpHost host{*clone};
    if (!eval::BindOpStepState(op.layout, host, state.get(), error))
        return false;
    eval::CopyOpLookups(*source.opState, state.get());
    state->run->ReleaseOwner();
    clone->opState = std::move(state);
    return true;
}

void
RigExecBakedPublishOpOutputs(const RigExecBakedProgramImpl &B,
                             RigExecRigPose *pose)
{
    if (!B.opProgram || !B.opState)
        return;
    for (const auto &[name, output] : B.opProgram->outputs) {
        RigExecValueRef ref;
        if (!RigExecResolveOutput(*B.opProgram->layout.program, output, &ref))
            continue;
        const auto *points =
            static_cast<const rigExecStd::RigExecArray<rigExecStd::Vec3f> *>(
                B.opState->run->GetValue(ref));
        if (!points)
            continue;
        VtVec3fArray value(points->Size());
        if (points->Size())
            std::memcpy(value.data(), points->Data(),
                        points->Size() * sizeof(GfVec3f));
        pose->opOutputs[name] = VtValue(value);
    }
}

bool
RigExecBakedOpValueVersion(const RigExecBakedProgramImpl &B,
                           RigExecBakedSlotDomain domain, uint32_t slot,
                           uint64_t *version)
{
    if (!B.opState)
        return false;
    const std::vector<uint64_t> &versions =
        domain == D::OpValue ? B.opState->versions : B.opState->groupVersions;
    if (slot >= versions.size())
        return false;
    *version = versions[slot];
    return true;
}

} // namespace rigExec
