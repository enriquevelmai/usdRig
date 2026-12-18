#include "rigExecOps/deform/wireOp.h"

#include "rigExecOps/deform/weightPacket.h"
#include "rigExecOps/fieldIo.h"
#include "rigExecOps/opIo.h"
#include "rigExecOps/authoring.h"
#include "rigExecSchema/schemaNames.h"
#include "rigExecMath/borrowedSpan.h"
#include "rigExecMath/moverTransformKernel.h"
#include "rigExecMath/real.h"
#include "rigExecMath/wireBasisKernel.h"
#include "rigExecMath/realConvert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

namespace rigExecOps {

RIGEXEC_DEFINE_OP_HANDLE(Wire)

RIGEXEC_DEFINE_PORT_HANDLE(WirePoints)
RIGEXEC_DEFINE_PORT_HANDLE(WireRestCurve)
RIGEXEC_DEFINE_PORT_HANDLE(WireCurve)
RIGEXEC_DEFINE_PORT_HANDLE(WireBindCoords)
RIGEXEC_DEFINE_PORT_HANDLE(WireEnvelope)
RIGEXEC_DEFINE_PORT_HANDLE(WireWeightIndices)
RIGEXEC_DEFINE_PORT_HANDLE(WireWeights)
RIGEXEC_DEFINE_PORT_HANDLE(WireOut)
RIGEXEC_DEFINE_PORT_HANDLE(WireEnabled)
RIGEXEC_DEFINE_PORT_HANDLE(WireDefaultWeight)
RIGEXEC_DEFINE_PORT_HANDLE(WirePacket)
RIGEXEC_DEFINE_PORT_HANDLE(WireWritten)
RIGEXEC_DEFINE_PORT_HANDLE(WireOrder)
RIGEXEC_DEFINE_PORT_HANDLE(WireKnots)
RIGEXEC_DEFINE_PORT_HANDLE(WireDropoff)
RIGEXEC_DEFINE_PORT_HANDLE(WireDrivers)
RIGEXEC_DEFINE_PORT_HANDLE(WireDriverWeights)
RIGEXEC_DEFINE_PORT_HANDLE(WireBaseWeights)
RIGEXEC_DEFINE_PORT_HANDLE(WirePosedPoints)
RIGEXEC_DEFINE_PORT_HANDLE(WirePosedDelta)
RIGEXEC_DEFINE_PORT_HANDLE(WireCarry)

namespace {

using rigExec::RigExecOpIo;
using rigExecStd::Mat4r;
using rigExecStd::RigExecArray;
using rigExecStd::Vec2f;
using rigExecStd::Vec3f;
using rigExecStd::Vec3r;
using namespace opIo;
using namespace fieldIo;

/// The curve and basis records the wire kernel reads.
struct Curve {
    const std::vector<Vec3f> *points = nullptr;
    int order = 0;
    const rigExec::RigExecBorrowedSpan<rigExec::RigExecReal> *knots = nullptr;
};

struct Basis {
    std::vector<std::vector<std::pair<uint32_t, float>>> byControlPoint;
    bool ascendingIndices = false;
};

enum WireField : uint32_t {
    kOrder,
    kKnotCount,
    kKnots,
    kDropoffDistance,
    kDrivers,
    kSpaces,
    kBases,
    kWhole,
};

/// One driver measured in its space, kept for the control points that
/// share the pair. Measured in the posed frame, \c m and \c at are the
/// driver's and the space's own maps; otherwise \c m alone is the offset.
struct Measured {
    size_t driver = 0;
    size_t space = 0;
    Mat4r m;
    Mat4r at;
    bool posed = false;
    Vec3r scale = Vec3r(1.0, 1.0, 1.0);

    /// How far the driver moves \p p from where its space has it.
    Vec3r Offset(const Vec3r &p) const
    {
        return m.TransformAffine(p) - (posed ? at.TransformAffine(p) : p);
    }
};

/// What every range of a node reads this frame: the curves, their layout
/// and falloff, and the weights, sparse with their basis or dense.
struct WireState {
    bool pass = false;
    bool sparse = false;
    int order = 0;
    std::vector<rigExec::RigExecReal> knots;
    rigExec::RigExecReal dropoff = 0.0;
    std::vector<Vec3f> rest;
    std::vector<Vec3f> posed;
    std::vector<int> indices;
    std::vector<float> weights;
    std::vector<float> dense;
    std::vector<Measured> measured;
    Basis basis;
};

Vec3f
ToFloat(const Vec3r &v)
{
    return Vec3f(float(v[0]), float(v[1]), float(v[2]));
}

Vec3r
ToDouble(const Vec3f &v)
{
    return Vec3r(rigExec::RigExecReal(v[0]), rigExec::RigExecReal(v[1]),
                 rigExec::RigExecReal(v[2]));
}

/// Poses \p state's rest curve by \p table as the wire's drivers move it:
/// the base drivers move the rest curve too, always by their local offset,
/// since the drivers and \p carry map the curve they leave. The drivers add
/// their offset from their spaces, brought to a posed point frame by the
/// space's scale or by \p carry.
void
PoseDrivers(const RigExecArray<Mat4r> &table, size_t t, size_t s, size_t bt,
            const RigExecArray<float> *weights,
            const RigExecArray<float> *baseWeights, bool posedPoints,
            bool posedDelta, const Mat4r *carry, WireState *state)
{
    const size_t bs = table.Size() - t - s - bt;
    const auto pick = [](size_t count, size_t j) {
        return count <= 1 ? size_t(0) : j % count;
    };
    const auto weightAt = [&](const RigExecArray<float> *w, size_t j) {
        return !w || w->Size() == 0 ? 1.0f : (*w)[pick(w->Size(), j)];
    };
    // Kept by driver and space alone. That is enough because the base curve's
    // drivers and the curve's are different entries of the table, and every
    // driver of the curve is measured the same way in one call.
    state->measured.clear();
    const auto measured = [&](size_t first, size_t count, size_t spaceFirst,
                              size_t spaceCount, size_t j, bool inPosedSpace) {
        const size_t ti = first + pick(count, j);
        if (spaceCount == 0) {
            Measured plain;
            plain.m = table[ti];
            return plain;
        }
        const size_t si = spaceFirst + pick(spaceCount, j);
        for (const Measured &hit : state->measured)
            if (hit.driver == ti && hit.space == si)
                return hit;
        Mat4r m = table[ti];
        Mat4r space = table[si];
        const Vec3r k = rigExec::RigExecFrameScaleT<Vec3r>(space);
        if ((posedPoints || posedDelta) && k != Vec3r(1.0, 1.0, 1.0)) {
            Mat4r unscale(rigExec::RigExecReal(1.0));
            unscale.SetScale(Vec3r(rigExec::RigExecReal(1.0) / k[0],
                                   rigExec::RigExecReal(1.0) / k[1],
                                   rigExec::RigExecReal(1.0) / k[2]));
            m = m * unscale;
            space = space * unscale;
        }
        if (!inPosedSpace)
            m = rigExec::RigExecMeasureInSpaceT(m, space);
        state->measured.push_back({ti, si, m, space, inPosedSpace, k});
        return state->measured.back();
    };
    const bool carried = posedPoints && carry;
    state->posed.resize(state->rest.size());
    for (size_t j = 0; j < state->rest.size(); ++j) {
        Vec3f &rest = state->rest[j];
        if (bt > 0) {
            const Measured b = measured(t + s, bt, t + s + bt, bs, j, false);
            rest = rest +
                   ToFloat(b.Offset(ToDouble(rest))) * weightAt(baseWeights, j);
        }
        const Measured driver = measured(0, t, t, s, j, posedDelta);
        Vec3f displacement =
            ToFloat(driver.Offset(ToDouble(rest))) * weightAt(weights, j);
        if (posedPoints && (!carried || driver.posed))
            displacement = Vec3f(displacement[0] * float(driver.scale[0]),
                                 displacement[1] * float(driver.scale[1]),
                                 displacement[2] * float(driver.scale[2]));
        if (!carried) {
            state->posed[j] = rest + displacement;
            continue;
        }
        // A posed offset is already where the carry takes the curve.
        const Vec3f from = rest;
        rest = ToFloat(carry->TransformAffine(ToDouble(from)));
        state->posed[j] = driver.posed ? rest + displacement
                                       : ToFloat(carry->TransformAffine(
                                             ToDouble(from + displacement)));
    }
}

rigExec::RigExecRangePlan
Plan(const rigExec::RigExecOpBatch &batch, size_t k)
{
    return FlagAt(batch, kWhole, k) ? rigExec::RigExecRangePlan::Whole
                                    : rigExec::RigExecRangePlan::Ranges;
}

bool
Validate(const rigExec::RigExecOpCheck &check, std::string *error)
{
    const bool sparse = Fed(check, WireWeightIndices());
    if (sparse != Fed(check, WireWeights()))
        return Fail(error, "Wire", "weight indices and weights go together");
    if (int(sparse) + int(Fed(check, WireEnvelope())) +
            int(Fed(check, WireDefaultWeight())) +
            int(Fed(check, WirePacket())) >
        1)
        return Fail(error, "Wire",
                    "one of an envelope, sparse weights, a default weight "
                    "and a weight packet");
    if (Fed(check, WireCurve()) == Fed(check, WireDrivers()))
        return Fail(error, "Wire", "a curve or drivers, one of them");
    return EnvelopeFits(check, WirePoints(), WireEnvelope(), "Wire", error);
}

bool
Prepare(const rigExec::RigExecOpBatch &batch, size_t k, size_t count,
        std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    WireState &state =
        *static_cast<WireState *>(rigExec::RigExecBatchState(batch, k));
    const uint8_t *enabled = In<uint8_t>(io, WireEnabled());
    state.pass = enabled && !*enabled;
    state.sparse = false;
    state.dense.clear();
    if (state.pass)
        return true;
    if (!EnvelopeFits(*In<Points>(io, WirePoints()),
                      In<Envelope>(io, WireEnvelope()), "Wire", error))
        return false;
    const int32_t *order = In<int32_t>(io, WireOrder());
    state.order = order ? *order : ValueAt<int32_t>(batch, kOrder, k);
    if (const auto *fed =
            In<RigExecArray<rigExec::RigExecReal>>(io, WireKnots())) {
        state.knots.assign(fed->begin(), fed->end());
    } else {
        const auto authored = ListAt<rigExec::RigExecReal>(batch, kKnots, k);
        state.knots.assign(authored.data, authored.data + authored.Size());
    }
    const rigExec::RigExecBorrowedSpan<rigExec::RigExecReal> knots{
        state.knots.data(), state.knots.size()};
    const rigExec::RigExecReal *dropoff =
        In<rigExec::RigExecReal>(io, WireDropoff());
    state.dropoff =
        dropoff ? *dropoff
                : ValueAt<rigExec::RigExecReal>(batch, kDropoffDistance, k);
    const Points &rest = *In<Points>(io, WireRestCurve());
    state.rest.assign(rest.begin(), rest.end());
    if (const auto *drivers = In<RigExecArray<Mat4r>>(io, WireDrivers())) {
        const size_t t = size_t(ValueAt<int32_t>(batch, kDrivers, k));
        const size_t s = size_t(ValueAt<int32_t>(batch, kSpaces, k));
        const size_t bt = size_t(ValueAt<int32_t>(batch, kBases, k));
        if (drivers->Size() < t + s + bt)
            return Fail(error, "Wire", "the driver table is short");
        const uint8_t *posedPoints = In<uint8_t>(io, WirePosedPoints());
        const uint8_t *posedDelta = In<uint8_t>(io, WirePosedDelta());
        PoseDrivers(*drivers, t, s, bt,
                    In<RigExecArray<float>>(io, WireDriverWeights()),
                    In<RigExecArray<float>>(io, WireBaseWeights()),
                    posedPoints && *posedPoints, posedDelta && *posedDelta,
                    In<Mat4r>(io, WireCarry()), &state);
    } else {
        const Points &posed = *In<Points>(io, WireCurve());
        state.posed.assign(posed.begin(), posed.end());
    }
    const auto &bind = *In<RigExecArray<Vec2f>>(io, WireBindCoords());
    const Curve restCurve{&state.rest, state.order, &knots};
    const Curve posedCurve{&state.posed, state.order, &knots};
    const float *weight = In<float>(io, WireDefaultWeight());
    const weightPacket::PointWeights *packet =
        In<weightPacket::PointWeights>(io, WirePacket());
    const rigExec::eval::EnvelopePacketView view =
        packet ? weightPacket::PacketView(*packet)
               : rigExec::eval::EnvelopePacketView();
    if (const auto *written = In<RigExecArray<int32_t>>(io, WireWritten())) {
        bool holds = rigExec::eval::EnvelopeIsSparseWalk(view);
        size_t at = 0;
        for (size_t e = 0; holds && e < view.indexCount; ++e) {
            const int32_t index = view.indices[e];
            while (at + 1 < written->Size() && (*written)[at + 1] <= index)
                at += 2;
            holds = at + 1 < written->Size() && (*written)[at] <= index;
        }
        if (!holds)
            return Fail(error, "Wire",
                        "the weights reach a vertex group the revision does "
                        "not write");
    }
    const auto *indices = In<RigExecArray<int>>(io, WireWeightIndices());
    if (packet && rigExec::eval::EnvelopeIsSparseWalk(view)) {
        if (!rigExec::eval::SparseEnvelopeIsUsable(view, count))
            return Fail(error, "Wire",
                        "the weight packet does not resolve over the points");
        state.indices.assign(view.indices, view.indices + view.indexCount);
        state.weights.assign(view.values, view.values + view.valueCount);
        state.sparse = true;
    } else if (indices) {
        const auto &weights = *In<RigExecArray<float>>(io, WireWeights());
        state.indices.assign(indices->begin(), indices->end());
        state.weights.assign(weights.begin(), weights.end());
        state.sparse = true;
    }
    if (!state.sparse) {
        if (!rigExec::RigExecWireInputsAreUsableKernel<Vec3f, Vec3r, Vec2f>(
                restCurve, posedCurve, bind.Data(), bind.Size(), count))
            return Fail(error, "Wire", "curves or binds do not fit");
        if (weight && *weight != 1.0f) {
            if (!std::isfinite(*weight) || *weight < 0.0f || *weight > 1.0f)
                return Fail(error, "Wire",
                            "a default weight is not finite or outside "
                            "[0, 1]");
            state.dense.assign(count, *weight);
        }
        if (packet && !rigExec::eval::EnvelopeIsFullStrength(view) &&
            !weightPacket::ResolvePacket(*packet, count, &state.dense))
            return Fail(error, "Wire",
                        "the weight packet does not resolve over the points");
        return true;
    }
    if (!rigExec::RigExecNurbsCurveIsValidKernel<Vec3f, Vec3r, Vec2f>(
            &state.rest, &knots, state.order) ||
        !rigExec::RigExecNurbsCurveIsValidKernel<Vec3f, Vec3r, Vec2f>(
            &state.posed, &knots, state.order) ||
        state.rest.size() != state.posed.size() ||
        !rigExec::RigExecBuildWireBasisKernel<Vec3f, Vec3r, Vec2f>(
            bind.Data(), bind.Size(), count, state.indices, state.order, knots,
            state.rest.size(), state.dropoff, &state.basis) ||
        state.indices.size() != state.weights.size())
        return Fail(error, "Wire",
                    "curves, binds or sparse weights do not fit");
    return true;
}

bool
WireRange(const rigExec::RigExecOpBatch &batch, size_t k,
          const rigExec::RigExecOpRange &range, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    const WireState &state =
        *static_cast<const WireState *>(rigExec::RigExecBatchState(batch, k));
    const Vec3f *in = RangeIn<Vec3f>(io, range, WirePoints());
    Vec3f *const at = RangeOut<Vec3f>(io, range, WireOut());
    std::copy(in, in + (range.end - range.begin), at);
    if (state.pass)
        return true;
    if (state.sparse) {
        if (!rigExec::RigExecApplyWireBasisGroupKernel<Vec3f, Vec3r, Vec2f>(
                at, range.begin, range.end, state.basis, state.indices,
                state.weights, state.rest, state.posed))
            return Fail(error, "Wire",
                        "curves, binds or sparse weights do not fit");
        return true;
    }
    const auto &bind = *In<RigExecArray<Vec2f>>(io, WireBindCoords());
    const rigExec::RigExecBorrowedSpan<rigExec::RigExecReal> knots{
        state.knots.data(), state.knots.size()};
    const Curve rest{&state.rest, state.order, &knots};
    const Curve posed{&state.posed, state.order, &knots};
    if (!rigExec::RigExecApplyWireGroupKernel<Vec3f, Vec3r, Vec2f>(
            at, range.begin, range.end, range.count, rest, posed, bind.Data(),
            bind.Size(), state.dropoff, nullptr, 0))
        return Fail(error, "Wire", "curves or binds do not fit");
    BlendEnvelopeAt(in,
                    state.dense.empty()
                        ? RangeIn<float>(io, range, WireEnvelope())
                        : state.dense.data() + range.begin,
                    at, range.end - range.begin);
    return true;
}

void
Values(const void *payload, rigExec::RigExecFieldValues &out)
{
    const WirePayload &p = *static_cast<const WirePayload *>(payload);
    out.Set(kOrder, int32_t(p.order));
    SetList(out, kKnotCount, p.knots);
    out.Set(kDropoffDistance, p.dropoffDistance);
    out.Set(kDrivers, int32_t(p.drivers));
    out.Set(kSpaces, int32_t(p.spaces));
    out.Set(kBases, int32_t(p.bases));
    SetFlag(out, kWhole, p.whole);
}

const rigExec::RigExecFieldDesc kFields[] = {
    Value("order", rigExecStd::IntType()),
    Count("knotCount"),
    Items("knots", rigExecStd::RealType(), kKnotCount),
    Value("dropoffDistance", rigExecStd::RealType()),
    Value("drivers", rigExecStd::IntType()),
    Value("spaces", rigExecStd::IntType()),
    Value("bases", rigExecStd::IntType()),
    Flag("whole"),
};

} // namespace

namespace {

using rigExec::kRigExecPortInput;
using rigExec::kRigExecPortOptional;
using rigExec::kRigExecPortOutput;
constexpr uint32_t kOptional = kRigExecPortInput | kRigExecPortOptional;

constexpr rigExec::RigExecSchemaInfo kSchema =
    authoring::HandAuthored(rigExec::SchemaTypeName::RigExecCurveMover);
const RigExecArray<float> kNoDriverWeights;
const rigExec::RigExecPropertyInfo kDriverWeights = authoring::Property(
    rigExec::SchemaAttrText::inputsDriverWeights, &kNoDriverWeights);

const rigExec::RigExecPortDesc kPorts[] = {
    {&WirePoints(), &rigExecStd::Vec3fArray(),
     kRigExecPortInput | rigExec::kRigExecPortPointwise, "points"},
    {&WireRestCurve(), &rigExecStd::Vec3fArray(), kRigExecPortInput,
     "restCurve"},
    {&WireCurve(), &rigExecStd::Vec3fArray(), kOptional, "curve"},
    {&WireBindCoords(), &rigExecStd::Vec2fArray(), kRigExecPortInput,
     "bindCoords"},
    {&WireEnvelope(), &rigExecStd::FloatArray(),
     kOptional | rigExec::kRigExecPortPointwise, "envelope"},
    {&WireWeightIndices(), &rigExecStd::IntArray(), kOptional, "weightIndices"},
    {&WireWeights(), &rigExecStd::FloatArray(), kOptional, "weights"},
    {&WireOut(), &rigExecStd::Vec3fArray(),
     kRigExecPortOutput | rigExec::kRigExecPortPointwise, "out",
     rigExec::RigExecOutputBound::Input, &WirePoints()},
    {&WireEnabled(), &rigExecStd::BoolType(), kOptional, "enabled"},
    {&WireDefaultWeight(), &rigExecStd::FloatType(), kOptional,
     "defaultWeight"},
    {&WirePacket(), &rigExecRig::PointWeightsType(), kOptional, "packet"},
    {&WireWritten(), &rigExecStd::IntArray(), kOptional, "written"},
    {&WireOrder(), &rigExecStd::IntType(), kOptional, "order"},
    {&WireKnots(), &rigExecStd::RealArray(), kOptional, "knots"},
    {&WireDropoff(), &rigExecStd::RealType(), kOptional, "dropoff"},
    {&WireDrivers(), &rigExecStd::Mat4rArray(), kOptional, "drivers"},
    authoring::Authored({&WireDriverWeights(), &rigExecStd::FloatArray(),
                         kOptional, "driverWeights"},
                        kDriverWeights),
    {&WireBaseWeights(), &rigExecStd::FloatArray(), kOptional, "baseWeights"},
    {&WirePosedPoints(), &rigExecStd::BoolType(), kOptional, "posedPoints"},
    {&WirePosedDelta(), &rigExecStd::BoolType(), kOptional, "posedDelta"},
    {&WireCarry(), &rigExecStd::Mat4rType(), kOptional, "carry"},
};

const rigExec::RigExecOpDesc kDesc = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "Wire";
    d.schema = &kSchema;
    d.ports = kPorts;
    d.portCount = std::size(kPorts);
    d.validate = &Validate;
    d.range.plan = &Plan;
    d.range.prepare = &Prepare;
    d.range.run = &WireRange;
    d.state = StateOf<WireState>();
    d.capabilities = rigExec::kRigExecOpBakeable | rigExec::kRigExecOpRanged;
    d.payloadFields = kFields;
    d.payloadFieldCount = std::size(kFields);
    d.payloadVersion = 1;
    d.payloadValues = &Values;
    return d;
}();

} // namespace

void
RegisterWireOps(rigExec::RigExecOpRegistrar &registrar)
{
    registrar.Add(Wire(), kDesc);
}

} // namespace rigExecOps
