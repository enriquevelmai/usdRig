#include "rigExecOps/deform/deltaMushOp.h"

#include "rigExecOps/authoring.h"
#include "rigExecOps/deform/weightPacket.h"
#include "rigExecOps/fieldIo.h"
#include "rigExecOps/opIo.h"
#include "rigExecMath/deltaMushKernel.h"
#include "rigExecMath/real.h"
#include "rigExecSchema/schemaNames.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <iterator>
#include <string>
#include <vector>

namespace rigExecOps {

RIGEXEC_DEFINE_OP_HANDLE(DeltaMush)

RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushPoints)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushRest)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushCounts)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushIndices)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushComputationToTarget)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushEnvelope)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushOut)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushEnabled)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushDefaultWeight)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushPacket)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushWritten)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushStep)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushPinBorders)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushDistanceWeight)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushDisplacement)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushSmoothing)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushFrameTransport)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushSmoothWeights)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushOnlySmooth)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushFrame)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushBase)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushIterations)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushEdges)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushInwardConstraint)
RIGEXEC_DEFINE_PORT_HANDLE(DeltaMushOutwardConstraint)

namespace {

using rigExec::RigExecOpIo;
using rigExec::RigExecPortHandle;
using rigExecStd::Mat4r;
using rigExecStd::RigExecArray;
using rigExecStd::Vec3f;
using Points = RigExecArray<Vec3f>;
using namespace opIo;
using namespace fieldIo;
using weightPacket::PacketView;
using weightPacket::PointWeights;
using weightPacket::ResolvePacket;

enum DeltaMushField : uint32_t {
    kIterations,
    kStep,
    kPinBorders,
    kDistanceWeight,
    kDisplacement,
    kSmoothing,
    kFrameTransport,
    kSmoothWeightCount,
    kSmoothWeights,
    kEdgeCount,
    kEdges,
    kOnlySmooth,
    kWhole,
    kInwardConstraint,
    kOutwardConstraint,
    kLeftHanded,
};

/// Instance \p k's settings, its lists read in place.
struct MushInstance {
    bool whole = false;
    int iterations = 0;
    rigExec::RigExecReal step = 0.0;
    bool pinBorders = false;
    rigExec::RigExecReal distanceWeight = 0.0;
    rigExec::RigExecReal displacement = 0.0;
    rigExec::RigExecDeltaMushSettingsView settings;
};

MushInstance
PayloadAt(const rigExec::RigExecOpBatch &batch, size_t k)
{
    MushInstance p;
    p.whole = FlagAt(batch, kWhole, k);
    p.iterations = ValueAt<int32_t>(batch, kIterations, k);
    p.step = ValueAt<rigExec::RigExecReal>(batch, kStep, k);
    p.pinBorders = FlagAt(batch, kPinBorders, k);
    p.distanceWeight = ValueAt<rigExec::RigExecReal>(batch, kDistanceWeight, k);
    p.displacement = ValueAt<rigExec::RigExecReal>(batch, kDisplacement, k);
    p.settings.smoothing =
        EnumAt<rigExec::RigExecDeltaMushSmoothing>(batch, kSmoothing, k);
    p.settings.frameTransport = EnumAt<rigExec::RigExecDeltaMushFrameTransport>(
        batch, kFrameTransport, k);
    const auto weights = ListAt<float>(batch, kSmoothWeights, k);
    p.settings.smoothWeights = {weights.data, weights.Size()};
    const auto edges = ListAt<int32_t>(batch, kEdges, k);
    p.settings.edges = {edges.data, edges.Size()};
    p.settings.onlySmooth = FlagAt(batch, kOnlySmooth, k);
    p.settings.inwardConstraint = ValueAt<float>(batch, kInwardConstraint, k);
    p.settings.outwardConstraint = ValueAt<float>(batch, kOutwardConstraint, k);
    p.settings.leftHanded = FlagAt(batch, kLeftHanded, k);
    return p;
}

using RestData = rigExec::RigExecDeltaMushRestData<Vec3f, rigExecStd::Vec3r>;
using GroupState =
    rigExec::RigExecDeltaMushGroupState<Vec3f, rigExecStd::Vec3r>;

constexpr const char *kUnusable = "unusable topology, rest or computation map";

/// The settings a node's rest data was built with: its payload's, each
/// overridden by the input that feeds it.
struct MushSettings {
    int iterations = 0;
    rigExec::RigExecReal step = 0.0;
    bool pinBorders = false;
    rigExec::RigExecReal distanceWeight = 0.0;
    rigExec::RigExecReal displacement = 0.0;
    rigExec::RigExecDeltaMushSettings settings;

    bool operator==(const MushSettings &o) const
    {
        return iterations == o.iterations && step == o.step &&
               pinBorders == o.pinBorders &&
               distanceWeight == o.distanceWeight && settings == o.settings;
    }
};

/// A node's rest data, rebuilt only when its rest points, topology or
/// settings move; the region each range reads, from the topology, the
/// explicit edges and the iteration count alone, so it holds whatever the
/// frame's other inputs are; this frame's pass through, map, displacement
/// and the weight at every point when a default weight or a packet gives
/// them, written by prepare.
struct MushState {
    std::shared_ptr<const RestData> rest;
    MushSettings built;
    std::shared_ptr<const RestData> reach;
    std::vector<int> reachCounts, reachIndices, reachEdges;
    int reachIterations = -1;
    size_t reachCount = SIZE_MAX;
    /// Per range index: the range and the points it reads.
    std::vector<std::array<size_t, 4>> reads;
    std::vector<int> readList;
    bool pass = false;
    rigExec::RigExecReal displacement = 0.0;
    Mat4r map = Mat4r(1.0);
    std::vector<float> dense;
};

Mat4r
MapOf(const RigExecOpIo &io)
{
    const Mat4r *map = In<Mat4r>(io, DeltaMushComputationToTarget());
    return map ? *map : Mat4r(1.0);
}

bool
Validate(const rigExec::RigExecOpCheck &check, std::string *error)
{
    const int envelopes = int(Fed(check, DeltaMushEnvelope())) +
                          int(Fed(check, DeltaMushDefaultWeight())) +
                          int(Fed(check, DeltaMushPacket()));
    if (envelopes > 1)
        return Fail(error, "DeltaMush",
                    "one of an envelope, a default weight and a weight "
                    "packet");
    const size_t rest = CheckElements(check, DeltaMushRest());
    const bool based = rest == 0 && Fed(check, DeltaMushBase());
    if (!based && !SameCount(rest, CheckElements(check, DeltaMushPoints())))
        return Fail(error, "DeltaMush", kUnusable);
    return EnvelopeFits(check, DeltaMushPoints(), DeltaMushEnvelope(),
                        "DeltaMush", error);
}

template <class T>
T
FedOr(const RigExecOpIo &io, const RigExecPortHandle &port, T fallback)
{
    const T *value = In<T>(io, port);
    return value ? *value : fallback;
}

/// Instance \p k's settings: each input that is fed, else its payload.
bool
SettingsOf(const rigExec::RigExecOpBatch &batch, size_t k,
           const RigExecOpIo &io, MushSettings *out, std::string *error)
{
    const MushInstance p = PayloadAt(batch, k);
    out->iterations = FedOr<int32_t>(io, DeltaMushIterations(), p.iterations);
    const float *step = In<float>(io, DeltaMushStep());
    out->step = step ? rigExec::RigExecReal(*step) : p.step;
    const uint8_t *pin = In<uint8_t>(io, DeltaMushPinBorders());
    out->pinBorders = pin ? *pin != 0 : p.pinBorders;
    const float *distance = In<float>(io, DeltaMushDistanceWeight());
    out->distanceWeight =
        distance ? rigExec::RigExecReal(*distance) : p.distanceWeight;
    const float *displacement = In<float>(io, DeltaMushDisplacement());
    out->displacement =
        displacement ? rigExec::RigExecReal(*displacement) : p.displacement;
    rigExec::RigExecDeltaMushSettings &s = out->settings;
    const int32_t smoothing =
        FedOr<int32_t>(io, DeltaMushSmoothing(), int32_t(p.settings.smoothing));
    const int32_t transport = FedOr<int32_t>(
        io, DeltaMushFrameTransport(), int32_t(p.settings.frameTransport));
    if (smoothing < 0 ||
        smoothing > int32_t(rigExec::RigExecDeltaMushSmoothing::LengthWeighted))
        return Fail(error, "DeltaMush", "inputs:smoothing names no smoothing");
    if (transport < 0 ||
        transport > int32_t(rigExec::RigExecDeltaMushFrameTransport::Triangle))
        return Fail(error, "DeltaMush",
                    "inputs:frameTransport names no frame transport");
    s.smoothing = rigExec::RigExecDeltaMushSmoothing(smoothing);
    s.frameTransport = rigExec::RigExecDeltaMushFrameTransport(transport);
    if (const auto *weights =
            In<RigExecArray<float>>(io, DeltaMushSmoothWeights()))
        s.smoothWeights = ToVector(*weights);
    else
        s.smoothWeights.assign(p.settings.smoothWeights.begin(),
                               p.settings.smoothWeights.end());
    if (const auto *edges = In<RigExecArray<int32_t>>(io, DeltaMushEdges()))
        s.edges = ToVector(*edges);
    else
        s.edges.assign(p.settings.edges.begin(), p.settings.edges.end());
    const uint8_t *only = In<uint8_t>(io, DeltaMushOnlySmooth());
    s.onlySmooth = only ? *only != 0 : p.settings.onlySmooth;
    s.inwardConstraint = FedOr<float>(io, DeltaMushInwardConstraint(),
                                      p.settings.inwardConstraint);
    s.outwardConstraint = FedOr<float>(io, DeltaMushOutwardConstraint(),
                                       p.settings.outwardConstraint);
    s.leftHanded = p.settings.leftHanded;
    if (!rigExec::deltaMushDetail::ConstraintsInRange(s))
        return Fail(error, "DeltaMush",
                    "inputs:inwardConstraint or inputs:outwardConstraint "
                    "is not finite or outside [0, 1]");
    if (!rigExec::deltaMushDetail::ConstraintsValid(s, out->distanceWeight))
        return Fail(error, "DeltaMush",
                    "inputs:inwardConstraint and inputs:outwardConstraint "
                    "are not held by lengthWeighted smoothing and are "
                    "unverified with a distanceWeight: use simple smoothing, "
                    "or rest smoothing with no distanceWeight");
    return true;
}

/// The region the ranges read under \p settings, the ones the node runs
/// with: the rest builder's own graph over rest points that weigh nothing,
/// rebuilt only when the topology, the explicit edges, the iteration count
/// or the point count move. A whole mush has none, and neither has a
/// constrained one, however its constraints are fed: each of its ranges
/// reads every point.
void
PrepareReach(const RigExecOpIo &io, size_t count, bool whole,
             const MushSettings &settings, MushState *state)
{
    if (whole || settings.settings.Constrains()) {
        if (state->reach) {
            state->reach.reset();
            state->reachCount = SIZE_MAX;
            state->reads.clear();
        }
        return;
    }
    const auto &counts = *In<RigExecArray<int>>(io, DeltaMushCounts());
    const auto &indices = *In<RigExecArray<int>>(io, DeltaMushIndices());
    const auto same = [](const int *a, size_t n, const std::vector<int> &b) {
        return n == b.size() &&
               (!n || std::memcmp(a, b.data(), n * sizeof(int)) == 0);
    };
    if (state->reachCount == count &&
        state->reachIterations == settings.iterations &&
        same(counts.Data(), counts.Size(), state->reachCounts) &&
        same(indices.Data(), indices.Size(), state->reachIndices) &&
        settings.settings.edges == state->reachEdges)
        return;
    state->reachCount = count;
    state->reachIterations = settings.iterations;
    state->reachCounts = ToVector(counts);
    state->reachIndices = ToVector(indices);
    state->reachEdges = settings.settings.edges;
    state->reads.clear();
    rigExec::RigExecDeltaMushSettings reach;
    reach.onlySmooth = true;
    reach.edges = state->reachEdges;
    auto built = std::make_shared<RestData>();
    if (rigExec::RigExecBuildDeltaMushRestData<Vec3f, rigExecStd::Vec3r>(
            std::vector<Vec3f>(count, Vec3f(0.0f)), state->reachCounts,
            state->reachIndices, settings.iterations, 0.5, false, 0.0, reach,
            built.get()))
        state->reach = std::move(built);
    else
        state->reach.reset();
}

bool
Prepare(const rigExec::RigExecOpBatch &batch, size_t k, size_t count,
        std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    MushState &state =
        *static_cast<MushState *>(rigExec::RigExecBatchState(batch, k));
    // The reach first, from the settings as far as they resolve: the
    // ranges' reads are asked for whether the node then runs or not.
    MushSettings settings;
    std::string refused;
    const bool resolved = SettingsOf(batch, k, io, &settings, &refused);
    PrepareReach(io, count, FlagAt(batch, kWhole, k), settings, &state);
    const uint8_t *enabled = In<uint8_t>(io, DeltaMushEnabled());
    state.pass = enabled && !*enabled;
    state.dense.clear();
    if (state.pass)
        return true;
    if (!EnvelopeFits(*In<Points>(io, DeltaMushPoints()),
                      In<Envelope>(io, DeltaMushEnvelope()), "DeltaMush",
                      error))
        return false;
    if (!resolved) {
        if (error)
            *error = refused;
        return false;
    }
    const Mat4r authored = MapOf(io);
    const Mat4r *frame = In<Mat4r>(io, DeltaMushFrame());
    state.map = authored;
    if (frame)
        state.map *= *frame;
    const Points *restIn = In<Points>(io, DeltaMushRest());
    const Points *base = In<Points>(io, DeltaMushBase());
    const bool authoredRest = restIn && restIn->Size() > 0;
    if (!authoredRest && (frame || !(authored == Mat4r(1.0))) &&
        !settings.settings.onlySmooth)
        return Fail(error, "DeltaMush",
                    "a computation map or frame needs inputs:restPoints");
    const Points *rest = authoredRest || !base ? restIn : base;
    if (!rest || rest->Size() != count)
        return Fail(error, "DeltaMush", kUnusable);
    const auto &counts = *In<RigExecArray<int>>(io, DeltaMushCounts());
    const auto &indices = *In<RigExecArray<int>>(io, DeltaMushIndices());
    const auto same = [](const auto &a, const auto &b) {
        return a.Size() == b.size() &&
               (b.empty() ||
                std::memcmp(a.Data(), b.data(), b.size() * sizeof(b[0])) == 0);
    };
    if (!state.rest || !same(*rest, state.rest->rest) ||
        !same(counts, state.rest->counts) ||
        !same(indices, state.rest->indices) || !(settings == state.built)) {
        state.rest.reset();
        auto built = std::make_shared<RestData>();
        if (!rigExec::RigExecBuildDeltaMushRestData<Vec3f, rigExecStd::Vec3r>(
                ToVector(*rest), ToVector(counts), ToVector(indices),
                settings.iterations, settings.step, settings.pinBorders,
                settings.distanceWeight, settings.settings, built.get()))
            return Fail(error, "DeltaMush", kUnusable);
        state.rest = std::move(built);
        state.built = settings;
    }
    state.displacement = settings.displacement;
    const rigExec::RigExecReal d = state.displacement;
    if (!state.rest->validated || state.rest->rest.size() != count ||
        !std::isfinite(d) ||
        (state.rest->settings.smoothing ==
             rigExec::RigExecDeltaMushSmoothing::Rest &&
         (d < 0 || d > 1)) ||
        !rigExec::deltaMushDetail::ComputationMapValid(state.map))
        return Fail(error, "DeltaMush", kUnusable);
    const float *weight = In<float>(io, DeltaMushDefaultWeight());
    const PointWeights *packet = In<PointWeights>(io, DeltaMushPacket());
    if (weight && *weight != 1.0f) {
        if (!std::isfinite(*weight) || *weight < 0.0f || *weight > 1.0f)
            return Fail(error, "DeltaMush",
                        "a default weight is not finite or outside [0, 1]");
        state.dense.assign(count, *weight);
    }
    if (const auto *written =
            In<RigExecArray<int32_t>>(io, DeltaMushWritten())) {
        const rigExec::eval::EnvelopePacketView view =
            packet ? PacketView(*packet) : rigExec::eval::EnvelopePacketView();
        bool holds = rigExec::eval::EnvelopeIsSparseWalk(view);
        size_t at = 0;
        for (size_t e = 0; holds && e < view.indexCount; ++e) {
            const int32_t index = view.indices[e];
            while (at + 1 < written->Size() && (*written)[at + 1] <= index)
                at += 2;
            holds = at + 1 < written->Size() && (*written)[at] <= index;
        }
        if (!holds)
            return Fail(error, "DeltaMush",
                        "the weights reach a vertex group the revision does "
                        "not write");
    }
    if (packet && !rigExec::eval::EnvelopeIsFullStrength(PacketView(*packet)) &&
        !ResolvePacket(*packet, count, &state.dense))
        return Fail(error, "DeltaMush",
                    "the weight packet does not resolve over the points");
    return true;
}

void
MushReads(const rigExec::RigExecOpBatch &batch, size_t k,
          const rigExec::RigExecOpRange &range, size_t *begin, size_t *end)
{
    MushState &state =
        *static_cast<MushState *>(rigExec::RigExecBatchState(batch, k));
    if (state.reads.size() <= range.index)
        state.reads.resize(range.index + 1, {SIZE_MAX, 0, 0, 0});
    std::array<size_t, 4> &memo = state.reads[range.index];
    if (memo[0] != range.begin || memo[1] != range.end) {
        size_t lo = 0, hi = range.count;
        if (state.reach &&
            rigExec::RigExecDeltaMushGroupReads(*state.reach, range.begin,
                                                range.end, &state.readList) &&
            !state.readList.empty()) {
            lo = std::min(range.begin, size_t(state.readList.front()));
            hi = std::max(range.end, size_t(state.readList.back()) + 1);
        }
        memo = {range.begin, range.end, lo, hi};
    }
    *begin = memo[2];
    *end = memo[3];
}

/// Points [begin, end) of the whole kernel's result through the group
/// kernel, its region read from the whole entering array; the range's
/// scratch keeps its plan.
bool
MushRange(const rigExec::RigExecOpBatch &batch, size_t k,
          const rigExec::RigExecOpRange &range, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    const MushState &state =
        *static_cast<const MushState *>(rigExec::RigExecBatchState(batch, k));
    const rigExec::RigExecGroupPoints<Vec3f> groups =
        RangeGroups<Vec3f>(range, DeltaMushPoints());
    Vec3f *out = RangeOut<Vec3f>(io, range, DeltaMushOut());
    if (state.pass) {
        const Vec3f *in = groups.At(range.begin);
        std::copy(in, in + (range.end - range.begin), out);
        return true;
    }
    if (!rigExec::RigExecApplyDeltaMushGroup<Vec3f, rigExecStd::Vec3r, Mat4r>(
            state.rest, state.displacement, state.map, groups, range.begin,
            range.end, out, static_cast<GroupState *>(range.scratch)))
        return Fail(error, "DeltaMush", kUnusable);
    BlendEnvelopeAt(groups.At(range.begin),
                    state.dense.empty()
                        ? RangeIn<float>(io, range, DeltaMushEnvelope())
                        : state.dense.data() + range.begin,
                    out, range.end - range.begin);
    return true;
}

void
Values(const void *payload, rigExec::RigExecFieldValues &out)
{
    const DeltaMushPayload &p = *static_cast<const DeltaMushPayload *>(payload);
    out.Set(kIterations, int32_t(p.iterations));
    out.Set(kStep, p.step);
    SetFlag(out, kPinBorders, p.pinBorders);
    out.Set(kDistanceWeight, p.distanceWeight);
    out.Set(kDisplacement, p.displacement);
    SetEnum(out, kSmoothing, p.settings.smoothing);
    SetEnum(out, kFrameTransport, p.settings.frameTransport);
    SetList(out, kSmoothWeightCount, p.settings.smoothWeights);
    SetList(out, kEdgeCount, p.settings.edges);
    SetFlag(out, kOnlySmooth, p.settings.onlySmooth);
    SetFlag(out, kWhole, p.whole);
    out.Set(kInwardConstraint, p.settings.inwardConstraint);
    out.Set(kOutwardConstraint, p.settings.outwardConstraint);
    SetFlag(out, kLeftHanded, p.settings.leftHanded);
}

rigExec::RigExecRangePlan
Plan(const rigExec::RigExecOpBatch &batch, size_t k)
{
    // A constrained mush reads every point from each range, and smooths
    // them all once as one.
    return FlagAt(batch, kWhole, k) || PayloadAt(batch, k).settings.Constrains()
               ? rigExec::RigExecRangePlan::Whole
               : rigExec::RigExecRangePlan::Ranges;
}

namespace names = rigExec::SchemaAttrText;
namespace values = rigExec::SchemaValueText;
namespace types = rigExec::SchemaTypeName;
using authoring::Authored;

const int32_t kDefaultIterations = 10;
const rigExec::RigExecReal kHalf = 0.5;
const rigExec::RigExecReal kZero = 0.0;
const rigExec::RigExecReal kOne = 1.0;
const float kFree = 0.0f;
const bool kTrue = true;
const bool kFalse = false;
const uint32_t kRestSmoothing =
    uint32_t(rigExec::RigExecDeltaMushSmoothing::Rest);
const uint32_t kVertexTransport =
    uint32_t(rigExec::RigExecDeltaMushFrameTransport::Vertex);
const rigExecStd::RigExecArray<float> kNoFloats;
const rigExecStd::RigExecArray<int32_t> kNoInts;
const rigExecStd::Mat4r kIdentity(1.0);
const char *const kSmoothings[] = {values::rest, values::simple,
                                   values::lengthWeighted};
const char *const kTransports[] = {values::vertex, values::corner,
                                   values::triangle};

const rigExec::RigExecPropertyInfo kRestPoints =
    authoring::WithRole(authoring::Property(names::inputsRestPoints, nullptr),
                        rigExec::RigExecPropertyRole::Point);
const rigExec::RigExecPropertyInfo kIterationsProperty =
    authoring::Property(names::inputsIterations, &kDefaultIterations);
const rigExec::RigExecPropertyInfo kStepProperty = authoring::WithType(
    authoring::Property(names::inputsStep, &kHalf), "float");
const rigExec::RigExecPropertyInfo kPinBordersProperty =
    authoring::Property(names::inputsPinBorders, &kTrue);
const rigExec::RigExecPropertyInfo kDistanceWeightProperty =
    authoring::WithType(
        authoring::Property(names::inputsDistanceWeight, &kZero), "float");
const rigExec::RigExecPropertyInfo kDisplacementProperty = authoring::WithType(
    authoring::Property(names::inputsDisplacement, &kOne), "float");
const rigExec::RigExecPropertyInfo kSmoothingProperty = authoring::Tokens(
    names::inputsSmoothing, &kRestSmoothing, kSmoothings,
    R"(Rest uses fixed reference edge weights, each edge's reference length to
the power -distanceWeight (uniform at the default 0), and needs step and
displacement in [0,1]. Simple averages incident edge displacements.
LengthWeighted recomputes current edge lengths per iteration and divides
by length sum times edge valence, using twice the step. The latter modes
permit any finite step and detail scale.)");
const rigExec::RigExecPropertyInfo kFrameTransportProperty = authoring::Tokens(
    names::inputsFrameTransport, &kVertexTransport, kTransports,
    R"(Vertex uses an averaged surface normal and reference edge. Corner
transports detail in each directed face-corner frame and combines posed
corner-angle weights. Degenerate corners contribute zero weight. Triangle
is a vertex frame whose normal sums the triangle at each face corner and
whose edge is the first corner's; a quad corner under half the area of a
triangle on its diagonal, on the reference points, uses that triangle.)");
const rigExec::RigExecPropertyInfo kSmoothWeightsProperty = authoring::Property(
    names::inputsSmoothWeights, &kNoFloats,
    R"(Empty means one at every vertex; otherwise one finite value in [0,1] per
vertex, multiplying the smoothing step in both reference and incoming
iterations. Distinct from the common final envelope.)");
const rigExec::RigExecPropertyInfo kEdgesProperty = authoring::Uniform(
    names::inputsEdges, &kNoInts,
    R"(Optional flattened unique undirected edge pairs, including all polygon
edges and any loose edges. Empty derives polygon edges. Border pinning
uses polygon incidence.)");
const rigExec::RigExecPropertyInfo kOnlySmoothProperty = authoring::Property(
    names::inputsOnlySmooth, &kFalse,
    R"(Return the smoothed incoming shape without restoring detail.)");
const rigExec::RigExecPropertyInfo kInwardConstraintProperty =
    authoring::Property(
        names::inputsInwardConstraint, &kFree,
        R"(The share, in [0,1], every smoothing step loses of its motion below
the surface, along the vertex normal of the iteration it reads, in both
reference and incoming iterations. That normal sums the triangle at each
face corner, as the triangle frame transport's does, under any
frameTransport. Nonzero needs simple smoothing or rest smoothing with no
distanceWeight.)");
const rigExec::RigExecPropertyInfo kOutwardConstraintProperty =
    authoring::Property(
        names::inputsOutwardConstraint, &kFree,
        R"(The share, in [0,1], every smoothing step loses of its motion above
the surface; otherwise as inwardConstraint.)");
const rigExec::RigExecPropertyInfo kComputationToTarget = authoring::WithType(
    authoring::Property(
        names::inputsComputationToTarget, &kIdentity,
        R"(Nonsingular affine row-vector map from the reference/smoothing
coordinate space into the target points space. Reference points remain
in computation space; incoming points transform back before smoothing.
Explicit restPoints are required for a nonidentity map or frame
provider, except in onlySmooth mode.)"),
    authoring::kMat4rAuthored);

const rigExec::RigExecSchemaInfo kMushSchema{
    types::RigExecDeltaMushMover, nullptr, authoring::kTyped,
    rigExec::RigExecSchemaMode::HandAuthored};

const rigExec::RigExecFieldDesc kFields[] = {
    Authored(Value("iterations", rigExecStd::IntType()), kIterationsProperty),
    Authored(Value("step", rigExecStd::RealType()), kStepProperty),
    Authored(Flag("pinBorders"), kPinBordersProperty),
    Authored(Value("distanceWeight", rigExecStd::RealType()),
             kDistanceWeightProperty),
    Authored(Value("displacement", rigExecStd::RealType()),
             kDisplacementProperty),
    Authored(
        Enum("smoothing", rigExec::RigExecDeltaMushSmoothing::LengthWeighted),
        kSmoothingProperty),
    Authored(Enum("frameTransport",
                  rigExec::RigExecDeltaMushFrameTransport::Triangle),
             kFrameTransportProperty),
    Count("smoothWeightCount"),
    Authored(
        Items("smoothWeights", rigExecStd::FloatType(), kSmoothWeightCount),
        kSmoothWeightsProperty),
    Count("edgeCount"),
    Authored(Items("edges", rigExecStd::IntType(), kEdgeCount), kEdgesProperty),
    Authored(Flag("onlySmooth"), kOnlySmoothProperty),
    Flag("whole"),
    Authored(Value("inwardConstraint", rigExecStd::FloatType()),
             kInwardConstraintProperty),
    Authored(Value("outwardConstraint", rigExecStd::FloatType()),
             kOutwardConstraintProperty),
    Flag("leftHanded"),
};

} // namespace

namespace {

using rigExec::kRigExecPortInput;
using rigExec::kRigExecPortOptional;
using rigExec::kRigExecPortOutput;
constexpr uint32_t kOptional = kRigExecPortInput | kRigExecPortOptional;

const rigExec::RigExecPortDesc kPorts[] = {
    {&DeltaMushPoints(), &rigExecStd::Vec3fArray(),
     kRigExecPortInput | rigExec::kRigExecPortNeighbourhood, "points"},
    Authored({&DeltaMushRest(), &rigExecStd::Vec3fArray(), kRigExecPortInput,
              "restPoints"},
             kRestPoints),
    {&DeltaMushCounts(), &rigExecStd::IntArray(), kRigExecPortInput,
     "faceVertexCounts"},
    {&DeltaMushIndices(), &rigExecStd::IntArray(), kRigExecPortInput,
     "faceVertexIndices"},
    Authored({&DeltaMushComputationToTarget(), &rigExecStd::Mat4rType(),
              kOptional, "computationToTarget"},
             kComputationToTarget),
    {&DeltaMushEnvelope(), &rigExecStd::FloatArray(),
     kOptional | rigExec::kRigExecPortPointwise, "envelope"},
    {&DeltaMushOut(), &rigExecStd::Vec3fArray(),
     kRigExecPortOutput | rigExec::kRigExecPortPointwise, "out",
     rigExec::RigExecOutputBound::Input, &DeltaMushPoints()},
    {&DeltaMushEnabled(), &rigExecStd::BoolType(), kOptional, "enabled"},
    {&DeltaMushDefaultWeight(), &rigExecStd::FloatType(), kOptional,
     "defaultWeight"},
    {&DeltaMushPacket(), &rigExecRig::PointWeightsType(), kOptional, "packet"},
    {&DeltaMushWritten(), &rigExecStd::IntArray(), kOptional, "written"},
    {&DeltaMushStep(), &rigExecStd::FloatType(), kOptional, "step"},
    {&DeltaMushPinBorders(), &rigExecStd::BoolType(), kOptional, "pinBorders"},
    {&DeltaMushDistanceWeight(), &rigExecStd::FloatType(), kOptional,
     "distanceWeight"},
    {&DeltaMushDisplacement(), &rigExecStd::FloatType(), kOptional,
     "displacement"},
    {&DeltaMushSmoothing(), &rigExecStd::IntType(), kOptional, "smoothing"},
    {&DeltaMushFrameTransport(), &rigExecStd::IntType(), kOptional,
     "frameTransport"},
    {&DeltaMushSmoothWeights(), &rigExecStd::FloatArray(), kOptional,
     "smoothWeights"},
    {&DeltaMushOnlySmooth(), &rigExecStd::BoolType(), kOptional, "onlySmooth"},
    {&DeltaMushFrame(), &rigExecStd::Mat4rType(), kOptional, "frame"},
    {&DeltaMushBase(), &rigExecStd::Vec3fArray(), kOptional, "base"},
    {&DeltaMushIterations(), &rigExecStd::IntType(), kOptional, "iterations"},
    {&DeltaMushEdges(), &rigExecStd::IntArray(), kOptional, "edges"},
    {&DeltaMushInwardConstraint(), &rigExecStd::FloatType(), kOptional,
     "inwardConstraint"},
    {&DeltaMushOutwardConstraint(), &rigExecStd::FloatType(), kOptional,
     "outwardConstraint"},
};

const rigExec::RigExecOpDesc kDesc = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "DeltaMush";
    d.schema = &kMushSchema;
    d.ports = kPorts;
    d.portCount = std::size(kPorts);
    d.validate = &Validate;
    d.range.prepare = &Prepare;
    d.range.run = &MushRange;
    d.range.reads = &MushReads;
    d.range.plan = &Plan;
    d.range.scratch = StateOf<GroupState>();
    d.state = StateOf<MushState>();
    d.capabilities = rigExec::kRigExecOpBakeable | rigExec::kRigExecOpRanged;
    d.payloadFields = kFields;
    d.payloadFieldCount = std::size(kFields);
    d.payloadVersion = 3;
    d.payloadValues = &Values;
    return d;
}();

} // namespace

void
RegisterDeltaMushOps(rigExec::RigExecOpRegistrar &registrar)
{
    registrar.Add(DeltaMush(), kDesc);
}

} // namespace rigExecOps
