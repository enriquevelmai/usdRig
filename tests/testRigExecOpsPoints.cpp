// The point ops evaluated through the core give the bits the baked
// evaluator's Gf kernels give, envelope blend included.
#include "rigExec/api/compile.h"
#include "rigExec/api/evaluator.h"
#include "rigExec/api/registry.h"
#include "rigExec/api/rigDesc.h"
#include "rigExec/api/runState.h"
#include "rigExec/api/taskSystem.h"
#include "rigExec/internal/frameExtraction.h"
#include "rigExecMath/envelope.h"
#include "rigExecGfGeometry.h"
#include "rigExecMath/moverTransformKernel.h"
#include "rigExecMath/normalsLayoutKernel.h"
#include "rigExecMath/ribbonFramesKernel.h"
#include "rigExecMath/simdKernels.h"
#include "rigExecMath/skinKernel.h"
#include "rigExec/api/gfSingleChainIk.h"
#include "rigExec/api/gfSolvers.h"
#include "rigExec/api/gfSplineIk.h"
#include "rigExecMath/surfaceProjectorKernel.h"
#include "rigExec/api/gfWeightFields.h"
#include "rigExecRigTypes/rigTypes.h"
#include "rigExecMath/dualQuatMath.h"
#include "rigExecMath/pointBlocks.h"
#include "rigExecEvalCore/envelope.h"
#include "rigExecOps/constraint/autoClavicleOps.h"
#include "rigExecOps/constraint/constraintOps.h"
#include "rigExecOps/constraint/matchOps.h"
#include "rigExecOps/solver/chainSolverOps.h"
#include "rigExecOps/solver/frameBlendOps.h"
#include "rigExecOps/solver/poseCommitOps.h"
#include "rigExecOps/solver/ribbonFramesOps.h"
#include "rigExecOps/solver/singleChainIkOps.h"
#include "rigExecOps/solver/skeleton2dOps.h"
#include "rigExecOps/solver/splineIkOps.h"
#include "rigExecOps/deform/blendShapeOp.h"
#include "rigExecOps/deform/deltaMushOp.h"
#include "rigExecOps/deform/derivedOps.h"
#include "rigExecOps/deform/latticeOp.h"
#include "rigExecOps/deform/matrixDeformOp.h"
#include "rigExecOps/deform/pointOps.h"
#include "rigExecOps/deform/projectorOps.h"
#include "rigExecOps/deform/ribbonOp.h"
#include "rigExecOps/deform/skinOp.h"
#include "rigExecOps/deform/surfaceProjectOp.h"
#include "rigExecOps/deform/wireOp.h"
#include "rigExecOps/deform/wrinkleOp.h"
#include "rigExecOps/weight/weightOps.h"

#include "pxr/base/gf/rotation.h"

#include "opAllocationCount.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

using namespace rigExec;
using rigExecStd::RigExecArray;
using rigExecStd::RigExecArrayList;
using rigExecStd::Vec3f;
using Points = RigExecArray<Vec3f>;

namespace {
int failures = 0;
#define CHECK(value)                                                           \
    do {                                                                       \
        if (!(value)) {                                                        \
            ++failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #value);       \
        }                                                                      \
    } while (0)

/// A jittered n x n grid of quads, and its topology.
struct Grid {
    std::vector<GfVec3f> points;
    std::vector<int> counts, indices;

    Grid(int n, unsigned seed, bool flat = false)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> jitter(-0.3f, 0.3f);
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                points.emplace_back(x + jitter(rng), y + jitter(rng),
                                    flat ? 0.0f : jitter(rng) * 4.0f);
        for (int y = 0; y + 1 < n; ++y)
            for (int x = 0; x + 1 < n; ++x) {
                counts.push_back(4);
                const int i = y * n + x;
                indices.insert(indices.end(), {i, i + 1, i + n + 1, i + n});
            }
    }
};

Points
ToStd(const std::vector<GfVec3f> &v)
{
    Points out(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        out[i] = Vec3f(v[i][0], v[i][1], v[i][2]);
    return out;
}

template <class T>
RigExecArray<T>
ToArray(const std::vector<T> &v)
{
    return RigExecArray<T>(v.data(), v.size());
}

bool
SameBits(const std::vector<GfVec3f> &expected, const Points &actual)
{
    return expected.size() == actual.Size() &&
           (expected.empty() ||
            std::memcmp(expected.data(), actual.Data(),
                        expected.size() * sizeof(GfVec3f)) == 0);
}

void
Blend(const std::vector<GfVec3f> &in, const std::vector<float> &envelope,
      std::vector<GfVec3f> *out)
{
    for (size_t i = 0; i < in.size(); ++i)
        (*out)[i] = RigExecBlendEnvelope(in[i], (*out)[i], envelope[i]);
}

bool
SamePoints(const Points &a, const Points &b)
{
    return a.Size() == b.Size() &&
           (a.Empty() ||
            std::memcmp(a.Data(), b.Data(), a.Size() * sizeof(Vec3f)) == 0);
}

/// Nodes of \p op, one per payload in \p payloads, each fed \p values on
/// \p ins in one rig; the outputs, in payload order.
template <class P>
bool
RunEach(const RigExecOpHandle &op,
        const std::vector<const RigExecPortHandle *> &ins,
        const RigExecPortHandle &output, const std::vector<P> &payloads,
        const std::vector<const void *> &values, std::vector<Points> *results)
{
    RigExecRigDescBuilder b;
    std::vector<std::vector<RigExecInputId>> inputs;
    std::vector<RigExecOutputId> outs;
    for (const P &payload : payloads) {
        const RigExecNodeId node = b.AddOp(op, &payload);
        inputs.emplace_back();
        for (const RigExecPortHandle *port : ins)
            inputs.back().push_back(b.BindInput(node, *port));
        outs.push_back(b.BindOutput(node, output));
    }
    std::string error;
    auto desc = b.Build(&error);
    auto program = desc ? RigExecCompile(*desc, {}, &error) : nullptr;
    auto evaluator =
        program ? RigExecEvaluator::Create(program, {}, &error) : nullptr;
    if (!evaluator) {
        std::printf("nodes: %s\n", error.c_str());
        return false;
    }
    for (const auto &nodeInputs : inputs)
        for (size_t i = 0; i < values.size(); ++i)
            if (!evaluator->SetInput(nodeInputs[i], values[i], &error))
                return false;
    if (!evaluator->Evaluate(&error)) {
        std::printf("nodes: %s\n", error.c_str());
        return false;
    }
    results->clear();
    for (const RigExecOutputId &out : outs)
        results->push_back(
            *static_cast<const Points *>(evaluator->GetOutput(out)));
    return true;
}

bool
Contains(const std::string &text, const char *part)
{
    return text.find(part) != std::string::npos;
}

std::unique_ptr<RigExecTaskSystem> gTasks;

/// How a Node also runs its op: cut into ranges of `grain` points, on
/// worker threads or inline, with SIMD or without. The first setting of
/// each SIMD mode, whole and inline, is the one the others must match.
struct RangeSetting {
    bool simd;
    size_t grain;
    bool threads;
};

const RangeSetting kRangeSettings[] = {
    {true, 0, false},  {true, 1, true},   {true, 7, false}, {true, 64, true},
    {false, 0, false}, {false, 1, false}, {false, 5, true},
};

/// Bitwise equality of a value without padding or of an array; true for
/// other values, which no ranged op writes.
template <class T>
bool
SameResult(const T &a, const T &b)
{
    if constexpr (std::has_unique_object_representations_v<T>)
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    return true;
}

template <class T>
bool
SameResult(const RigExecArray<T> &a, const RigExecArray<T> &b)
{
    return a.Size() == b.Size() &&
           (a.Empty() ||
            std::memcmp(a.Data(), b.Data(), a.Size() * sizeof(T)) == 0);
}

/// Frames compared on their points and flags, not their padding.
bool
SameResult(const RigExecArray<rigExecRig::PointFrame> &a,
           const RigExecArray<rigExecRig::PointFrame> &b)
{
    if (a.Size() != b.Size())
        return false;
    for (size_t k = 0; k < a.Size(); ++k)
        if (a[k].flags != b[k].flags ||
            std::memcmp(a[k].points.data(), b[k].points.data(),
                        sizeof(a[k].points)) != 0)
            return false;
    return true;
}

/// One op node with the listed ports bound, the first output read. It runs
/// under every range setting; each must give the bits, or the error, of the
/// whole run in its SIMD mode, and Run answers the first.
struct Node {
    std::vector<std::unique_ptr<RigExecEvaluator>> evaluators;
    std::vector<RigExecInputId> inputs;
    RigExecOutputId out;
    /// Why the node did not compile; Run answers it.
    std::string compileError;

    Node(const RigExecOpHandle &op,
         const std::vector<const RigExecPortHandle *> &ins,
         const RigExecPortHandle &output, const void *payload = nullptr)
    {
        RigExecRigDescBuilder b;
        const RigExecNodeId node = b.AddOp(op, payload);
        for (const RigExecPortHandle *port : ins)
            inputs.push_back(b.BindInput(node, *port));
        out = b.BindOutput(node, output);
        std::string error;
        auto desc = b.Build(&error);
        for (const RangeSetting &setting : kRangeSettings) {
            RigExecCompileOptions options;
            options.useSimd = setting.simd;
            options.rangeGrain = setting.grain;
            RigExecEvaluatorOptions evaluate;
            evaluate.tasks = setting.threads ? gTasks.get() : nullptr;
            auto program =
                desc ? RigExecCompile(*desc, options, &error) : nullptr;
            auto evaluator =
                program ? RigExecEvaluator::Create(program, evaluate, &error)
                        : nullptr;
            if (!evaluator) {
                compileError = error;
                evaluators.clear();
                return;
            }
            evaluators.push_back(std::move(evaluator));
        }
    }

    template <class T>
    bool Run(const std::vector<const void *> &values, T *result,
             std::string *error = nullptr)
    {
        if (evaluators.empty()) {
            if (error)
                *error = compileError;
            return false;
        }
        bool answer = false;
        bool wholeRan[2] = {false, false};
        T whole[2];
        std::string wholeError[2];
        for (size_t s = 0; s < evaluators.size(); ++s) {
            RigExecEvaluator *evaluator = evaluators[s].get();
            if (!evaluator)
                return false;
            std::string why;
            bool ran = true;
            for (size_t i = 0; ran && i < values.size(); ++i)
                ran = evaluator->SetInput(inputs[i], values[i], &why);
            ran = ran && evaluator->Evaluate(&why);
            T value{};
            if (ran)
                value = *static_cast<const T *>(evaluator->GetOutput(out));
            const int mode = kRangeSettings[s].simd ? 0 : 1;
            if (kRangeSettings[s].grain == 0 && !kRangeSettings[s].threads) {
                wholeRan[mode] = ran;
                whole[mode] = value;
                wholeError[mode] = why;
            } else if (ran != wholeRan[mode] ||
                       (ran ? !SameResult(value, whole[mode])
                            : why != wholeError[mode])) {
                std::printf("range setting %zu differs from the whole run: "
                            "%s\n",
                            s, why.c_str());
                CHECK(false);
            }
            if (s == 0) {
                answer = ran;
                *result = value;
                if (error)
                    *error = why;
            }
        }
        return answer;
    }
};

/// A ranged Smooth's settings.
const rigExecOps::SmoothPayload kSmoothPayload;

void
TestSmooth()
{
    using namespace rigExecOps;
    Node node(Smooth(),
              {&SmoothPoints(), &SmoothCounts(), &SmoothIndices(),
               &SmoothStrength(), &SmoothEnvelope()},
              SmoothOut(), &kSmoothPayload);
    Grid grid(9, 3);
    std::vector<float> envelope(grid.points.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = i % 5 == 0 ? 0.0f : i % 7 == 0 ? 1.0f : 0.13f * (i % 8);
    const Points in = ToStd(grid.points);
    const auto envelopeArray = ToArray(envelope);
    for (const float strength : {1.0f, 0.5f, 0.0f, 1.5f, -0.25f})
        for (const bool broken : {false, true}) {
            std::vector<int> indices = grid.indices;
            if (broken)
                indices[5] = int(grid.points.size()); // addresses no point
            std::vector<GfVec3f> expected = grid.points;
            RigExecApplyLaplacianSmooth(&expected, grid.counts, indices,
                                        strength);
            Blend(grid.points, envelope, &expected);
            const auto counts = ToArray(grid.counts);
            const auto indexArray = ToArray(indices);
            Points actual;
            CHECK(
                node.Run({&in, &counts, &indexArray, &strength, &envelopeArray},
                         &actual));
            CHECK(SameBits(expected, actual));
        }
    // Unfed strength and envelope apply the smoothing outright.
    Node bare(Smooth(), {&SmoothPoints(), &SmoothCounts(), &SmoothIndices()},
              SmoothOut(), &kSmoothPayload);
    std::vector<GfVec3f> expected = grid.points;
    RigExecApplyLaplacianSmooth(&expected, grid.counts, grid.indices, 1.0);
    const auto counts = ToArray(grid.counts);
    const auto indices = ToArray(grid.indices);
    Points actual;
    CHECK(bare.Run({&in, &counts, &indices}, &actual));
    CHECK(SameBits(expected, actual));
    // An envelope of another length is refused.
    const float one = 1.0f;
    const RigExecArray<float> shortEnvelope(3);
    std::string error;
    CHECK(!node.Run({&in, &counts, &indices, &one, &shortEnvelope}, &actual,
                    &error));
    CHECK(error.find("envelope") != std::string::npos);
}

/// Smooth's mover inputs: a weight packet (sparse, dense and constant), a
/// default weight and the enabled switch give the whole kernel's smoothing
/// blended by the resolved weights, under every range setting; a default
/// weight outside [0, 1] and a packet that does not resolve are errors.
void
TestSmoothWeights()
{
    using namespace rigExecOps;
    Grid grid(17, 4);
    std::vector<GfVec3f> points = grid.points;
    points[3] = GfVec3f(-0.0f, 0.0f, -0.0f);
    const Points in = ToStd(points);
    const auto counts = ToArray(grid.counts);
    const auto indices = ToArray(grid.indices);
    std::vector<GfVec3f> smoothed = points;
    RigExecApplyLaplacianSmooth(&smoothed, grid.counts, grid.indices, 1.0);
    const auto blended = [&](const std::vector<float> &envelope) {
        std::vector<GfVec3f> expected = smoothed;
        Blend(points, envelope, &expected);
        return expected;
    };
    std::vector<int32_t> sparseIndices;
    std::vector<float> sparseWeights;
    for (int32_t i = 2; i < int32_t(points.size()); i += 5) {
        sparseIndices.push_back(i);
        sparseWeights.push_back(float(i % 9) / 8.0f);
    }
    std::vector<float> dense(points.size(), 0.0f);
    for (size_t e = 0; e < sparseIndices.size(); ++e)
        dense[size_t(sparseIndices[e])] = sparseWeights[e];
    Node packed(
        Smooth(),
        {&SmoothPoints(), &SmoothCounts(), &SmoothIndices(), &SmoothPacket()},
        SmoothOut(), &kSmoothPayload);
    rigExecRig::PointWeights packet;
    packet.valid = 1;
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Sparse);
    packet.indices = ToArray(sparseIndices);
    packet.values = ToArray(sparseWeights);
    Points actual;
    CHECK(packed.Run({&in, &counts, &indices, &packet}, &actual));
    CHECK(SameBits(blended(dense), actual));
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Dense);
    packet.indices = RigExecArray<int32_t>();
    packet.values = ToArray(dense);
    CHECK(packed.Run({&in, &counts, &indices, &packet}, &actual));
    CHECK(SameBits(blended(dense), actual));
    packet.representation =
        uint32_t(rigExecRig::WeightRepresentation::Constant);
    packet.values = RigExecArray<float>();
    packet.defaultWeight = 0.35f;
    CHECK(packed.Run({&in, &counts, &indices, &packet}, &actual));
    CHECK(SameBits(blended(std::vector<float>(points.size(), 0.35f)), actual));
    packet.defaultWeight = 1.0f;
    CHECK(packed.Run({&in, &counts, &indices, &packet}, &actual));
    CHECK(SameBits(smoothed, actual));
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Dense);
    packet.values = RigExecArray<float>(3);
    std::string error;
    CHECK(!packed.Run({&in, &counts, &indices, &packet}, &actual, &error));
    CHECK(Contains(error, "does not resolve"));

    Node uniform(Smooth(),
                 {&SmoothPoints(), &SmoothCounts(), &SmoothIndices(),
                  &SmoothDefaultWeight(), &SmoothEnabled()},
                 SmoothOut(), &kSmoothPayload);
    const uint8_t on = 1, off = 0;
    const float half = 0.5f, full = 1.0f, over = 1.5f;
    CHECK(uniform.Run({&in, &counts, &indices, &half, &on}, &actual));
    CHECK(SameBits(blended(std::vector<float>(points.size(), 0.5f)), actual));
    CHECK(uniform.Run({&in, &counts, &indices, &full, &on}, &actual));
    CHECK(SameBits(smoothed, actual));
    CHECK(uniform.Run({&in, &counts, &indices, &over, &off}, &actual));
    CHECK(SameBits(points, actual));
    CHECK(!uniform.Run({&in, &counts, &indices, &over, &on}, &actual, &error));
    CHECK(Contains(error, "default weight"));

    RigExecRigDescBuilder b;
    const RigExecNodeId node = b.AddOp(Smooth(), &kSmoothPayload);
    for (const RigExecPortHandle *port :
         {&SmoothPoints(), &SmoothCounts(), &SmoothIndices(),
          &SmoothDefaultWeight(), &SmoothPacket()})
        b.BindInput(node, *port);
    b.BindOutput(node, SmoothOut());
    auto desc = b.Build(&error);
    CHECK(!desc || !RigExecCompile(*desc, RigExecCompileOptions(), &error));
    CHECK(Contains(error, "one of an envelope"));
}

void
TestVolumeCorrect()
{
    using namespace rigExecOps;
    Node node(VolumeCorrect(),
              {&VolumeCorrectPoints(), &VolumeCorrectReference(),
               &VolumeCorrectStrength(), &VolumeCorrectEnvelope()},
              VolumeCorrectOut());
    for (const bool flat : {false, true}) {
        Grid grid(7, 11, flat);
        const Points in = ToStd(grid.points);
        std::vector<float> envelope(grid.points.size());
        for (size_t i = 0; i < envelope.size(); ++i)
            envelope[i] = 0.1f * (i % 12);
        const auto envelopeArray = ToArray(envelope);
        const RigExecReal bound =
            RigExecBoundVolume(grid.points.data(), grid.points.size());
        for (const RigExecReal reference :
             {RigExecReal(bound * 1.7), RigExecReal(bound * 0.4),
              RigExecReal(0.0)})
            for (const float strength : {1.0f, 0.35f, 0.0f}) {
                std::vector<GfVec3f> expected = grid.points;
                RigExecApplyVolumeCorrect(&expected, reference, strength);
                Blend(grid.points, envelope, &expected);
                Points actual;
                CHECK(node.Run({&in, &reference, &strength, &envelopeArray},
                               &actual));
                CHECK(SameBits(expected, actual));
            }
    }
}

rigExecStd::Mat4r
ToStd(const GfMatrix4d &m)
{
    rigExecStd::Mat4r out;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out._mtx[r][c] = RigExecReal(m[r][c]);
    return out;
}

rigExecStd::Mat4d
ToStdD(const GfMatrix4d &m)
{
    rigExecStd::Mat4d out;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out._mtx[r][c] = m[r][c];
    return out;
}

GfVec3f
TransformReal(const RrMat4r &m, const GfVec3f &p)
{
    const RrVec3r q = m.TransformAffine(RrVec3r(p[0], p[1], p[2]));
    return GfVec3f(float(q[0]), float(q[1]), float(q[2]));
}

template <class Div, class Settings>
bool
LatticeGridReal(std::vector<GfVec3f> *points, const std::vector<GfVec3f> &posed,
                const Div &divisions, const Settings &settings,
                const GfMatrix4d &targetToLattice,
                const GfMatrix4d &latticeToTarget,
                const GfMatrix4d &cageToLattice)
{
    bool ok = false;
    RigExecTestInGf(points, [&](std::vector<RrVec3f> *rr) {
        ok = RigExecApplyLatticeGridKernel<RrVec3f, RrVec3r>(
            rr, RigExecTestRr(posed), divisions, settings,
            RigExecToRr(targetToLattice), RigExecToRr(latticeToTarget),
            RigExecToRr(cageToLattice));
    });
    return ok;
}

template <class Settings>
bool
SurfaceSnapReal(std::vector<GfVec3f> *points,
                const std::vector<GfVec3f> &surface,
                const std::vector<int> &counts, const std::vector<int> &indices,
                const Settings &settings, const GfMatrix4d &toSurface,
                const GfMatrix4d &toTarget, const GfMatrix4d &surfaceToMetric)
{
    bool ok = false;
    RigExecTestInGf(points, [&](std::vector<RrVec3f> *rr) {
        ok = RigExecApplySurfaceSnapKernel<RrVec3f, RrVec3r>(
            rr, RigExecTestRr(surface), counts, indices, settings,
            RigExecToRr(toSurface), RigExecToRr(toTarget),
            RigExecToRr(surfaceToMetric));
    });
    return ok;
}

GfMatrix4d
MatrixInPointFrameReal(const GfMatrix4d &transform, const GfMatrix4d *space,
                       const GfMatrix4d *reference,
                       const GfMatrix4d *referenceSpace, bool posedPoints,
                       const GfMatrix4d *carry)
{
    RrMat4r storage[4];
    const auto real = [&](const GfMatrix4d *m, int k) -> const RrMat4r * {
        if (!m)
            return nullptr;
        storage[k] = RigExecToRr(*m);
        return &storage[k];
    };
    return RigExecToGf(RigExecMatrixInPointFrameT<RrVec3r>(
        RigExecToRr(transform), real(space, 0), real(reference, 1),
        real(referenceSpace, 2), posedPoints, real(carry, 3)));
}

void
TestDeltaMush()
{
    using namespace rigExecOps;
    const Grid rest(8, 5);
    // The posed grid: bent along x and lifted.
    std::vector<GfVec3f> posed = rest.points;
    for (GfVec3f &p : posed)
        p = GfVec3f(p[0], p[1] + 0.05f * p[0] * p[0], p[2] + 0.5f);
    std::vector<float> envelope(posed.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = 0.07f * (i % 15);
    const Points in = ToStd(posed), restArray = ToStd(rest.points);
    const auto counts = ToArray(rest.counts);
    const auto indices = ToArray(rest.indices);
    const auto envelopeArray = ToArray(envelope);

    std::vector<RigExecDeltaMushSettings> settings(8);
    settings[1].smoothing = RigExecDeltaMushSmoothing::Simple;
    settings[2].smoothing = RigExecDeltaMushSmoothing::LengthWeighted;
    settings[2].frameTransport = RigExecDeltaMushFrameTransport::Corner;
    settings[3].onlySmooth = true;
    settings[4].smoothWeights.assign(posed.size(), 0.0f);
    for (size_t i = 0; i < posed.size(); ++i)
        settings[4].smoothWeights[i] = 0.1f * (i % 11);
    // Explicit edges cover every polygon edge; add each quad's diagonal.
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            const int i = y * 8 + x;
            if (x + 1 < 8)
                settings[5].edges.insert(settings[5].edges.end(), {i, i + 1});
            if (y + 1 < 8)
                settings[5].edges.insert(settings[5].edges.end(), {i, i + 8});
            if (x + 1 < 8 && y + 1 < 8)
                settings[5].edges.insert(settings[5].edges.end(), {i, i + 9});
        }
    settings[6].frameTransport = RigExecDeltaMushFrameTransport::Triangle;
    settings[7].frameTransport = RigExecDeltaMushFrameTransport::Triangle;
    settings[7].inwardConstraint = 0.75f;
    settings[7].outwardConstraint = 0.25f;
    GfMatrix4d rotated(1.0);
    rotated.SetRotate(GfRotation(GfVec3d(0.2, 1, 0.1), 35.0));
    rotated.SetTranslateOnly(GfVec3d(0.5, -1, 2));
    GfMatrix4d projective(1.0);
    projective[0][3] = 0.5;

    for (size_t s = 0; s < settings.size(); ++s)
        for (const GfMatrix4d &map : {GfMatrix4d(1.0), rotated, projective})
            for (const bool pin : {true, false}) {
                DeltaMushPayload payload;
                payload.iterations = 4;
                payload.step = 0.4;
                payload.pinBorders = pin;
                payload.distanceWeight = s == 1 ? 0.5 : 0.0;
                payload.displacement = 0.8;
                payload.settings = settings[s];
                RigExecRigDescBuilder b;
                const RigExecNodeId node = b.AddOp(DeltaMush(), &payload);
                const RigExecInputId ins[] = {
                    b.BindInput(node, DeltaMushPoints()),
                    b.BindInput(node, DeltaMushRest()),
                    b.BindInput(node, DeltaMushCounts()),
                    b.BindInput(node, DeltaMushIndices()),
                    b.BindInput(node, DeltaMushComputationToTarget()),
                    b.BindInput(node, DeltaMushEnvelope())};
                const RigExecOutputId out = b.BindOutput(node, DeltaMushOut());
                std::string error;
                auto desc = b.Build(&error);
                auto program =
                    desc ? RigExecCompile(*desc, {}, &error) : nullptr;
                auto e = program ? RigExecEvaluator::Create(program, {}, &error)
                                 : nullptr;
                CHECK(e);
                if (!e)
                    continue;
                const auto mapArray = ToStd(map);
                const void *values[] = {&in,      &restArray, &counts,
                                        &indices, &mapArray,  &envelopeArray};
                for (size_t i = 0; i < std::size(ins); ++i)
                    CHECK(e->SetInput(ins[i], values[i], &error));
                std::vector<GfVec3f> expected = posed;
                const bool ok = RigExecApplyDeltaMush(
                    &expected, rest.points, rest.counts, rest.indices,
                    payload.iterations, payload.step, payload.pinBorders,
                    payload.distanceWeight, payload.displacement,
                    payload.settings, map);
                CHECK(map[0][3] == 0.0 || !ok);
                CHECK(map[0][3] != 0.0 || ok);
                CHECK(e->Evaluate(&error) == ok);
                if (!ok)
                    continue;
                Blend(posed, envelope, &expected);
                if (!SameBits(expected, *static_cast<const Points *>(
                                            e->GetOutput(out)))) {
                    std::printf("delta mush settings %zu pin %d differs\n", s,
                                int(pin));
                    CHECK(false);
                }
            }
    // Nodes with different settings and lists in one rig each run with
    // their own.
    std::vector<DeltaMushPayload> payloads(settings.size());
    for (size_t s = 0; s < settings.size(); ++s) {
        payloads[s].iterations = 2 + int(s);
        payloads[s].pinBorders = s % 2 == 0;
        payloads[s].settings = settings[s];
    }
    const std::vector<const RigExecPortHandle *> ports = {
        &DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
        &DeltaMushIndices(), &DeltaMushEnvelope()};
    const std::vector<const void *> values = {&in, &restArray, &counts,
                                              &indices, &envelopeArray};
    std::vector<Points> results;
    CHECK(RunEach(DeltaMush(), ports, DeltaMushOut(), payloads, values,
                  &results));
    for (size_t i = 0; i < results.size(); ++i) {
        Node single(DeltaMush(), ports, DeltaMushOut(), &payloads[i]);
        Points actual;
        CHECK(single.Run(values, &actual) && SamePoints(actual, results[i]));
    }
}

/// DeltaMush's mover inputs: its settings and frame through their ports
/// give the whole kernel over the settings and the composed map; a weight
/// packet (sparse and constant) and a default weight blend it; the enabled
/// switch passes the points through; an empty rest falls back to the base;
/// written ranges hold the packet's weights. Every range setting gives the
/// whole run's bits. Unparsed tokens, a displacement outside [0, 1] under
/// rest smoothing, a map without rest points, a default weight outside
/// [0, 1] and weights past the written ranges are errors, and so are
/// constraints outside [0, 1] or under a smoothing they are not defined
/// for; any frame transport holds them.
void
TestDeltaMushWeights()
{
    using namespace rigExecOps;
    const Grid rest(17, 4);
    std::vector<GfVec3f> posed = rest.points;
    for (GfVec3f &p : posed)
        p = GfVec3f(p[0], p[1] + 0.02f * p[0] * p[0], p[2] + 0.5f);
    const Points in = ToStd(posed), restArray = ToStd(rest.points);
    const Points none;
    const auto counts = ToArray(rest.counts);
    const auto indices = ToArray(rest.indices);
    GfMatrix4d rotated(1.0);
    rotated.SetRotate(GfRotation(GfVec3d(0.2, 1, 0.1), 35.0));
    rotated.SetTranslateOnly(GfVec3d(0.5, -1, 2));
    GfMatrix4d frame(1.0);
    frame.SetTranslate(GfVec3d(0.25, 0.5, -0.75));
    const auto mapArray = ToStd(rotated), frameArray = ToStd(frame);
    const auto mushed = [&](RigExecDeltaMushSettings settings,
                            const GfMatrix4d &map, int iterations) {
        std::vector<GfVec3f> expected = posed;
        CHECK(RigExecApplyDeltaMush(
            &expected, rest.points, rest.counts, rest.indices, iterations,
            double(0.4f), true, double(0.5f), double(0.8f), settings, map));
        return expected;
    };
    std::string error;

    DeltaMushPayload payload;
    payload.iterations = 4;
    Node ported(DeltaMush(),
                {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                 &DeltaMushIndices(), &DeltaMushStep(), &DeltaMushPinBorders(),
                 &DeltaMushDistanceWeight(), &DeltaMushDisplacement(),
                 &DeltaMushSmoothing(), &DeltaMushFrameTransport(),
                 &DeltaMushSmoothWeights(), &DeltaMushOnlySmooth(),
                 &DeltaMushComputationToTarget(), &DeltaMushFrame(),
                 &DeltaMushEnabled()},
                DeltaMushOut(), &payload);
    const float step = 0.4f, distance = 0.5f, displacement = 0.8f, over = 1.5f;
    const uint8_t on = 1, off = 0;
    const int32_t restSmoothing = int32_t(RigExecDeltaMushSmoothing::Rest),
                  corner = int32_t(RigExecDeltaMushFrameTransport::Corner),
                  unknown = -1;
    std::vector<float> smoothWeights(posed.size());
    for (size_t i = 0; i < smoothWeights.size(); ++i)
        smoothWeights[i] = 0.1f * float(i % 11);
    const auto weightsArray = ToArray(smoothWeights);
    const auto noWeights = ToArray(std::vector<float>());
    Points actual;
    for (int variant = 0; variant < 4; ++variant) {
        RigExecDeltaMushSettings settings;
        settings.smoothing = variant == 2
                                 ? RigExecDeltaMushSmoothing::LengthWeighted
                             : variant == 3 ? RigExecDeltaMushSmoothing::Rest
                                            : RigExecDeltaMushSmoothing::Simple;
        settings.frameTransport = variant == 0
                                      ? RigExecDeltaMushFrameTransport::Corner
                                      : RigExecDeltaMushFrameTransport::Vertex;
        if (variant == 0)
            settings.smoothWeights = smoothWeights;
        settings.onlySmooth = variant == 1;
        const int32_t smoothing = int32_t(settings.smoothing);
        const int32_t transport = int32_t(settings.frameTransport);
        const uint8_t only = settings.onlySmooth ? 1 : 0;
        CHECK(ported.Run({&in, &restArray, &counts, &indices, &step, &on,
                          &distance, &displacement, &smoothing, &transport,
                          variant == 0 ? &weightsArray : &noWeights, &only,
                          &mapArray, &frameArray, &on},
                         &actual));
        if (!SameBits(mushed(settings, rotated * frame, 4), actual)) {
            std::printf("delta mush ports variant %d differs\n", variant);
            CHECK(false);
        }
    }
    CHECK(ported.Run({&in, &restArray, &counts, &indices, &step, &on, &distance,
                      &displacement, &unknown, &corner, &weightsArray, &off,
                      &mapArray, &frameArray, &off},
                     &actual));
    CHECK(SameBits(posed, actual));
    CHECK(!ported.Run({&in, &restArray, &counts, &indices, &step, &on,
                       &distance, &displacement, &unknown, &corner,
                       &weightsArray, &off, &mapArray, &frameArray, &on},
                      &actual, &error));
    CHECK(Contains(error, "names no smoothing"));
    CHECK(!ported.Run({&in, &restArray, &counts, &indices, &step, &on,
                       &distance, &over, &restSmoothing, &corner, &weightsArray,
                       &off, &mapArray, &frameArray, &on},
                      &actual, &error));
    CHECK(Contains(error, "unusable"));

    DeltaMushPayload free;
    free.iterations = 3;
    Node constrained(DeltaMush(),
                     {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                      &DeltaMushIndices(), &DeltaMushSmoothing(),
                      &DeltaMushFrameTransport(), &DeltaMushInwardConstraint(),
                      &DeltaMushOutwardConstraint()},
                     DeltaMushOut(), &free);
    const int32_t triangle = int32_t(RigExecDeltaMushFrameTransport::Triangle),
                  lengthWeighted =
                      int32_t(RigExecDeltaMushSmoothing::LengthWeighted);
    const float inward = 0.5f, outward = 0.25f, zero = 0.0f;
    {
        RigExecDeltaMushSettings settings;
        settings.frameTransport = RigExecDeltaMushFrameTransport::Triangle;
        settings.inwardConstraint = inward;
        settings.outwardConstraint = outward;
        std::vector<GfVec3f> expected = posed, unheld = posed;
        CHECK(RigExecApplyDeltaMush(&expected, rest.points, rest.counts,
                                    rest.indices, 3, 0.5, true, 0, 1,
                                    settings));
        CHECK(constrained.Run({&in, &restArray, &counts, &indices,
                               &restSmoothing, &triangle, &inward, &outward},
                              &actual));
        CHECK(SameBits(expected, actual));
        settings.inwardConstraint = settings.outwardConstraint = 0;
        CHECK(RigExecApplyDeltaMush(&unheld, rest.points, rest.counts,
                                    rest.indices, 3, 0.5, true, 0, 1,
                                    settings));
        CHECK(!SameBits(unheld, actual));
    }
    CHECK(!constrained.Run({&in, &restArray, &counts, &indices, &restSmoothing,
                            &triangle, &over, &zero},
                           &actual, &error));
    CHECK(Contains(error, "outside [0, 1]"));
    {
        RigExecDeltaMushSettings settings;
        settings.frameTransport = RigExecDeltaMushFrameTransport::Corner;
        settings.inwardConstraint = inward;
        std::vector<GfVec3f> expected = posed;
        CHECK(RigExecApplyDeltaMush(&expected, rest.points, rest.counts,
                                    rest.indices, 3, 0.5, true, 0, 1,
                                    settings));
        CHECK(constrained.Run({&in, &restArray, &counts, &indices,
                               &restSmoothing, &corner, &inward, &zero},
                              &actual));
        CHECK(SameBits(expected, actual));
    }
    CHECK(!constrained.Run({&in, &restArray, &counts, &indices, &lengthWeighted,
                            &triangle, &zero, &outward},
                           &actual, &error));
    CHECK(Contains(error, "use simple smoothing"));

    Node based(DeltaMush(),
               {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                &DeltaMushIndices(), &DeltaMushStep(), &DeltaMushPinBorders(),
                &DeltaMushDistanceWeight(), &DeltaMushDisplacement(),
                &DeltaMushComputationToTarget(), &DeltaMushBase()},
               DeltaMushOut(), &payload);
    const auto identity = ToStd(GfMatrix4d(1.0));
    CHECK(based.Run({&in, &none, &counts, &indices, &step, &on, &distance,
                     &displacement, &identity, &restArray},
                    &actual));
    CHECK(SameBits(mushed(RigExecDeltaMushSettings(), GfMatrix4d(1.0), 4),
                   actual));
    CHECK(!based.Run({&in, &none, &counts, &indices, &step, &on, &distance,
                      &displacement, &mapArray, &restArray},
                     &actual, &error));
    CHECK(Contains(error, "needs inputs:restPoints"));

    std::vector<int32_t> sparseIndices;
    std::vector<float> sparseWeights;
    for (int32_t i = 2; i < 120; i += 5) {
        sparseIndices.push_back(i);
        sparseWeights.push_back(float(i % 9) / 8.0f);
    }
    std::vector<float> dense(posed.size(), 0.0f);
    for (size_t e = 0; e < sparseIndices.size(); ++e)
        dense[size_t(sparseIndices[e])] = sparseWeights[e];
    DeltaMushPayload weighted;
    weighted.iterations = 3;
    const auto blended = [&](const std::vector<float> &envelope) {
        std::vector<GfVec3f> expected = posed;
        CHECK(RigExecApplyDeltaMush(&expected, rest.points, rest.counts,
                                    rest.indices, 3));
        Blend(posed, envelope, &expected);
        return expected;
    };
    Node packed(DeltaMush(),
                {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                 &DeltaMushIndices(), &DeltaMushPacket(), &DeltaMushWritten()},
                DeltaMushOut(), &weighted);
    rigExecRig::PointWeights packet;
    packet.valid = 1;
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Sparse);
    packet.indices = ToArray(sparseIndices);
    packet.values = ToArray(sparseWeights);
    const auto written = ToArray(std::vector<int32_t>{0, 150});
    CHECK(packed.Run({&in, &restArray, &counts, &indices, &packet, &written},
                     &actual));
    CHECK(SameBits(blended(dense), actual));
    const auto short_ = ToArray(std::vector<int32_t>{0, 50, 60, 150});
    CHECK(!packed.Run({&in, &restArray, &counts, &indices, &packet, &short_},
                      &actual, &error));
    CHECK(Contains(error, "vertex group"));
    packet.representation =
        uint32_t(rigExecRig::WeightRepresentation::Constant);
    packet.indices = RigExecArray<int32_t>();
    packet.values = RigExecArray<float>();
    packet.defaultWeight = 0.35f;
    Node constant(DeltaMush(),
                  {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                   &DeltaMushIndices(), &DeltaMushPacket()},
                  DeltaMushOut(), &weighted);
    CHECK(constant.Run({&in, &restArray, &counts, &indices, &packet}, &actual));
    CHECK(SameBits(blended(std::vector<float>(posed.size(), 0.35f)), actual));

    Node uniform(DeltaMush(),
                 {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
                  &DeltaMushIndices(), &DeltaMushDefaultWeight()},
                 DeltaMushOut(), &weighted);
    const float half = 0.5f;
    CHECK(uniform.Run({&in, &restArray, &counts, &indices, &half}, &actual));
    CHECK(SameBits(blended(std::vector<float>(posed.size(), 0.5f)), actual));
    CHECK(!uniform.Run({&in, &restArray, &counts, &indices, &over}, &actual,
                       &error));
    CHECK(Contains(error, "default weight"));

    RigExecRigDescBuilder b;
    const RigExecNodeId node = b.AddOp(DeltaMush(), &weighted);
    for (const RigExecPortHandle *port :
         {&DeltaMushPoints(), &DeltaMushRest(), &DeltaMushCounts(),
          &DeltaMushIndices(), &DeltaMushDefaultWeight(), &DeltaMushPacket()})
        b.BindInput(node, *port);
    b.BindOutput(node, DeltaMushOut());
    auto desc = b.Build(&error);
    CHECK(!desc || !RigExecCompile(*desc, RigExecCompileOptions(), &error));
    CHECK(Contains(error, "one of an envelope"));
}

/// A cage of d.x * d.y * d.z points over [lo, hi], x fastest, jittered.
std::vector<GfVec3f>
Cage(const GfVec3i &d, const GfVec3f &lo, const GfVec3f &hi, float jitter,
     unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> j(-jitter, jitter);
    std::vector<GfVec3f> cage;
    for (int z = 0; z < d[2]; ++z)
        for (int y = 0; y < d[1]; ++y)
            for (int x = 0; x < d[0]; ++x) {
                const GfVec3f t(d[0] > 1 ? float(x) / (d[0] - 1) : 0.5f,
                                d[1] > 1 ? float(y) / (d[1] - 1) : 0.5f,
                                d[2] > 1 ? float(z) / (d[2] - 1) : 0.5f);
                cage.emplace_back(lo[0] + t[0] * (hi[0] - lo[0]) + j(rng),
                                  lo[1] + t[1] * (hi[1] - lo[1]) + j(rng),
                                  lo[2] + t[2] * (hi[2] - lo[2]) + j(rng));
            }
    return cage;
}

void
CheckLattice(Node &node, const std::vector<const void *> &values,
             const std::vector<GfVec3f> &expected, bool ok, const char *what)
{
    Points actual;
    std::string error;
    const bool ran = node.Run(values, &actual, &error);
    if (ran != ok || (ok && !SameBits(expected, actual))) {
        std::printf("lattice %s: ran %d, expected %d %s\n", what, int(ran),
                    int(ok), error.c_str());
        CHECK(false);
    }
}

void
TestLattice()
{
    using namespace rigExecOps;
    const Grid grid(9, 3);
    const Points in = ToStd(grid.points);
    std::vector<float> envelope(grid.points.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = 0.09f * (i % 12);
    const auto envelopeArray = ToArray(envelope);
    const Points rest = ToStd(grid.points);

    // Bound: the bind box from the rest cage, the posed cage moved.
    for (const GfVec3i &d :
         {GfVec3i(2, 2, 2), GfVec3i(3, 4, 2), GfVec3i(4, 3, 5)}) {
        const auto restCage =
            Cage(d, GfVec3f(-0.5f, -0.5f, -2), GfVec3f(8.5f, 8.5f, 2), 0, 1);
        const auto posedCage =
            Cage(d, GfVec3f(-1, -0.2f, -2.5f), GfVec3f(9, 9.5f, 1.5f), 0.4f,
                 d[0] * 7u + d[2]);
        const Points restCageArray = ToStd(restCage);
        const Points posedCageArray = ToStd(posedCage);
        LatticePayload payload;
        payload.divisions = {d[0], d[1], d[2]};
        std::vector<GfVec3f> expected = grid.points;
        RigExecApplyLattice(&expected, grid.points, restCage, posedCage, d);
        CHECK(expected != grid.points);

        Node plain(Lattice(),
                   {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                    &LatticePosedCage()},
                   LatticeOut(), &payload);
        CheckLattice(plain, {&in, &rest, &restCageArray, &posedCageArray},
                     expected, true, "bound");

        Node enveloped(Lattice(),
                       {&LatticePoints(), &LatticeRestPoints(),
                        &LatticeRestCage(), &LatticePosedCage(),
                        &LatticeEnvelope()},
                       LatticeOut(), &payload);
        Blend(grid.points, envelope, &expected);
        CheckLattice(
            enveloped,
            {&in, &rest, &restCageArray, &posedCageArray, &envelopeArray},
            expected, true, "bound enveloped");

        // A bound lattice without its rest inputs is an error.
        Node unbound(Lattice(), {&LatticePoints(), &LatticePosedCage()},
                     LatticeOut(), &payload);
        CheckLattice(unbound, {&in, &posedCageArray}, {}, false, "unbound");
    }

    // Regular grid: posed node offsets from the grid positions.
    GfMatrix4d toLattice(1.0);
    toLattice.SetRotate(GfRotation(GfVec3d(0.3, 0.2, 1), 20.0));
    toLattice.SetTranslateOnly(GfVec3d(-4, -4, 0.5));
    const GfMatrix4d fromLattice = RigExecSurfaceSnapAffineInverse(toLattice);
    GfMatrix4d cageToLattice(1.0);
    cageToLattice.SetScale(GfVec3d(1.0, 1.1, 0.9));
    const auto toLatticeStd = ToStd(toLattice);
    const auto fromLatticeStd = ToStd(fromLattice);
    const auto cageToLatticeStd = ToStd(cageToLattice);
    using Interp = RigExecLatticeInterpolation;
    for (const GfVec3i &d : {GfVec3i(4, 4, 3), GfVec3i(5, 1, 6)})
        for (const Interp mode : {Interp::BSpline, Interp::Linear,
                                  Interp::Cardinal, Interp::CatmullRom})
            for (const bool masked : {false, true}) {
                LatticePayload payload;
                payload.divisions = {d[0], d[1], d[2]};
                RigExecLatticeSettings &s = payload.settings;
                s.regularGrid = true;
                s.interpolation = {mode, Interp::BSpline, mode};
                s.origin = {-5, -5, -2};
                s.spacing = {10.0f / (d[0] > 1 ? d[0] - 1 : 1),
                             10.0f / (d[1] > 1 ? d[1] - 1 : 1),
                             4.0f / (d[2] > 1 ? d[2] - 1 : 1)};
                s.strength = masked ? 0.7f : 1.0f;
                if (masked)
                    s.mask = envelope;
                const auto posedCage = Cage(d, GfVec3f(-5, -5, -2),
                                            GfVec3f(5, 5, 2), 0.6f, 3u + d[0]);
                const Points posedCageArray = ToStd(posedCage);

                std::vector<GfVec3f> expected = grid.points;
                CHECK(LatticeGridReal(&expected, posedCage, d, s, toLattice,
                                      fromLattice, cageToLattice));
                CHECK(expected != grid.points);
                Node spaced(Lattice(),
                            {&LatticePoints(), &LatticePosedCage(),
                             &LatticeTargetToLattice(),
                             &LatticeLatticeToTarget(), &LatticeCageToLattice(),
                             &LatticeEnvelope()},
                            LatticeOut(), &payload);
                std::vector<GfVec3f> blended = expected;
                Blend(grid.points, envelope, &blended);
                CheckLattice(spaced,
                             {&in, &posedCageArray, &toLatticeStd,
                              &fromLatticeStd, &cageToLatticeStd,
                              &envelopeArray},
                             blended, true, "grid");

                // Unfed spaces are identity.
                expected = grid.points;
                CHECK(LatticeGridReal(&expected, posedCage, d, s,
                                      GfMatrix4d(1.0), GfMatrix4d(1.0),
                                      GfMatrix4d(1.0)));
                Node plain(Lattice(), {&LatticePoints(), &LatticePosedCage()},
                           LatticeOut(), &payload);
                CheckLattice(plain, {&in, &posedCageArray}, expected, true,
                             "grid identity");

                // A cage of the wrong count is refused by both.
                const Points shortCage(posedCageArray.Data(),
                                       posedCageArray.Size() - 1);
                std::vector<GfVec3f> refused = grid.points;
                CHECK(!LatticeGridReal(
                    &refused,
                    std::vector<GfVec3f>(posedCage.begin(),
                                         posedCage.end() - 1),
                    d, s, GfMatrix4d(1.0), GfMatrix4d(1.0), GfMatrix4d(1.0)));
                CheckLattice(plain, {&in, &shortCage}, {}, false, "short cage");
            }
}

/// The bound lattice's Range ports: enabled, a default weight, a weight
/// packet with its written groups, its cage errors and a rest cage with no
/// volume, each under every range setting.
void
TestLatticeWeights()
{
    using namespace rigExecOps;
    const Grid grid(9, 3);
    const Points in = ToStd(grid.points), rest = ToStd(grid.points);
    const GfVec3i d(3, 4, 2);
    const auto restCage =
        Cage(d, GfVec3f(-0.5f, -0.5f, -2), GfVec3f(8.5f, 8.5f, 2), 0, 1);
    const auto posedCage =
        Cage(d, GfVec3f(-1, -0.2f, -2.5f), GfVec3f(9, 9.5f, 1.5f), 0.4f, 5u);
    const Points restCageArray = ToStd(restCage),
                 posedCageArray = ToStd(posedCage);
    LatticePayload payload;
    payload.divisions = {d[0], d[1], d[2]};
    std::vector<GfVec3f> deformed = grid.points;
    RigExecApplyLattice(&deformed, grid.points, restCage, posedCage, d);
    const auto blended = [&](const std::vector<float> &envelope) {
        std::vector<GfVec3f> expected = deformed;
        Blend(grid.points, envelope, &expected);
        return expected;
    };
    const size_t count = grid.points.size();
    const uint8_t on = 1, off = 0;

    Node switched(Lattice(),
                  {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                   &LatticePosedCage(), &LatticeEnabled()},
                  LatticeOut(), &payload);
    CheckLattice(switched, {&in, &rest, &restCageArray, &posedCageArray, &on},
                 deformed, true, "enabled");
    CheckLattice(switched, {&in, &rest, &restCageArray, &posedCageArray, &off},
                 grid.points, true, "disabled");
    // A disabled lattice passes through whatever its cages hold.
    const Points shortCage(posedCageArray.Data(), posedCageArray.Size() - 1);
    CheckLattice(switched, {&in, &rest, &restCageArray, &shortCage, &off},
                 grid.points, true, "disabled, short cage");
    CheckLattice(switched, {&in, &rest, &restCageArray, &shortCage, &on}, {},
                 false, "short cage");
    std::vector<GfVec3f> nonFinite = posedCage;
    nonFinite[3][1] = std::numeric_limits<float>::infinity();
    const Points nonFiniteArray = ToStd(nonFinite);
    CheckLattice(switched, {&in, &rest, &restCageArray, &nonFiniteArray, &on},
                 {}, false, "non-finite cage");
    // A rest cage with no volume is a defined pass-through.
    const std::vector<GfVec3f> flat(restCage.size(), GfVec3f(1, 2, 3));
    const Points flatArray = ToStd(flat);
    CheckLattice(switched, {&in, &rest, &flatArray, &posedCageArray, &on},
                 grid.points, true, "flat rest cage");

    Node uniform(Lattice(),
                 {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                  &LatticePosedCage(), &LatticeDefaultWeight()},
                 LatticeOut(), &payload);
    const float half = 0.5f, over = 1.5f;
    CheckLattice(uniform, {&in, &rest, &restCageArray, &posedCageArray, &half},
                 blended(std::vector<float>(count, 0.5f)), true, "half");
    CheckLattice(uniform, {&in, &rest, &restCageArray, &posedCageArray, &over},
                 {}, false, "weight over 1");

    std::vector<int32_t> sparseIndices;
    std::vector<float> sparseWeights;
    for (int32_t i = 2; i < 40; i += 3) {
        sparseIndices.push_back(i);
        sparseWeights.push_back(float(i % 7) / 6.0f);
    }
    std::vector<float> dense(count, 0.0f);
    for (size_t e = 0; e < sparseIndices.size(); ++e)
        dense[size_t(sparseIndices[e])] = sparseWeights[e];
    rigExecRig::PointWeights packet;
    packet.valid = 1;
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Sparse);
    packet.indices = ToArray(sparseIndices);
    packet.values = ToArray(sparseWeights);
    Node packed(Lattice(),
                {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                 &LatticePosedCage(), &LatticePacket(), &LatticeWritten()},
                LatticeOut(), &payload);
    const auto written = ToArray(std::vector<int32_t>{0, 50});
    CheckLattice(
        packed,
        {&in, &rest, &restCageArray, &posedCageArray, &packet, &written},
        blended(dense), true, "sparse packet");
    const auto short_ = ToArray(std::vector<int32_t>{0, 10, 20, 50});
    CheckLattice(
        packed, {&in, &rest, &restCageArray, &posedCageArray, &packet, &short_},
        {}, false, "packet past its written groups");
    packet.representation =
        uint32_t(rigExecRig::WeightRepresentation::Constant);
    packet.indices = RigExecArray<int32_t>();
    packet.values = RigExecArray<float>();
    packet.defaultWeight = 0.35f;
    Node constant(Lattice(),
                  {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                   &LatticePosedCage(), &LatticePacket()},
                  LatticeOut(), &payload);
    CheckLattice(
        constant, {&in, &rest, &restCageArray, &posedCageArray, &packet},
        blended(std::vector<float>(count, 0.35f)), true, "constant packet");

    // An overflowing degree: an unbounded basis over fewer points.
    const GfVec3i wideD(1100, 2, 2);
    const auto wideRest = Cage(wideD, GfVec3f(0, 0, 0), GfVec3f(1, 1, 1), 0, 1);
    const auto widePosed =
        Cage(wideD, GfVec3f(0, 0.1f, 0), GfVec3f(1, 1.1f, 1), 0, 1);
    std::vector<GfVec3f> wideIn(25);
    for (size_t i = 0; i < wideIn.size(); ++i)
        wideIn[i] =
            GfVec3f(float(i) / 20.0f - 0.1f, 0.3f + 0.02f * float(i), 0.7f);
    std::vector<GfVec3f> wideExpected = wideIn;
    RigExecApplyLattice(&wideExpected, wideIn, wideRest, widePosed, wideD);
    LatticePayload widePayload;
    widePayload.divisions = {wideD[0], wideD[1], wideD[2]};
    Node wide(Lattice(),
              {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
               &LatticePosedCage()},
              LatticeOut(), &widePayload);
    const Points wideInArray = ToStd(wideIn), wideRestArray = ToStd(wideRest),
                 widePosedArray = ToStd(widePosed);
    CheckLattice(wide,
                 {&wideInArray, &wideInArray, &wideRestArray, &widePosedArray},
                 wideExpected, true, "unbounded basis");

    std::string error;
    for (const bool grid_ : {false, true}) {
        LatticePayload settings = payload;
        settings.settings.regularGrid = grid_;
        RigExecRigDescBuilder b;
        const RigExecNodeId node = b.AddOp(Lattice(), &settings);
        for (const RigExecPortHandle *port :
             {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
              &LatticePosedCage(), &LatticeDefaultWeight(), &LatticePacket()})
            b.BindInput(node, *port);
        b.BindOutput(node, LatticeOut());
        auto desc = b.Build(&error);
        CHECK(!desc || !RigExecCompile(*desc, RigExecCompileOptions(), &error));
        CHECK(Contains(error, "one of an envelope"));
    }
}

void
TestWrinkle()
{
    using namespace rigExecOps;
    const Grid rest(8, 9, true);
    // Compressed along x, so the constraints buckle the sheet.
    std::vector<GfVec3f> posed = rest.points;
    for (GfVec3f &p : posed)
        p = GfVec3f(p[0] * 0.7f, p[1], p[2] + 0.01f * p[1]);
    std::vector<float> envelope(posed.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = 0.08f * (i % 13);
    const Points in = ToStd(posed), restArray = ToStd(rest.points);
    const auto counts = ToArray(rest.counts);
    const auto indices = ToArray(rest.indices);
    const auto envelopeArray = ToArray(envelope);

    std::vector<RigExecWrinkleSettings> settings(5);
    settings[0].iterations = 12;
    settings[1].iterations = 6;
    settings[1].topology = RigExecWrinkleTopology::SurfaceStruts;
    settings[1].neighborDistance = 3;
    settings[2].iterations = 8;
    settings[2].pinBorders = false;
    settings[2].tangentPlaneCollisions = false;
    settings[2].smoothingIterations = 2;
    settings[2].pinPoints = {0, 5, 17};
    settings[3].iterations = 10;
    settings[3].restLengthScale = 1.2f;
    settings[3].wrinkleScale = 0.5f;
    settings[3].tangentPlaneInset = 0.05f;
    settings[4].neighborDistance = 0; // Refused by both.

    for (size_t i = 0; i < settings.size(); ++i) {
        WrinklePayload payload;
        payload.settings = settings[i];
        std::vector<GfVec3f> expected = posed;
        const bool ok = RigExecApplyWrinkle(&expected, rest.points, rest.counts,
                                            rest.indices, settings[i]);
        CHECK(ok == (i != 4));
        CHECK(!ok || expected != posed);
        Node plain(Wrinkle(),
                   {&WrinklePoints(), &WrinkleRest(), &WrinkleCounts(),
                    &WrinkleIndices()},
                   WrinkleOut(), &payload);
        Points actual;
        std::string error;
        CHECK(plain.Run({&in, &restArray, &counts, &indices}, &actual,
                        &error) == ok);
        CHECK(!ok || SameBits(expected, actual));
        if (!ok)
            continue;
        Node enveloped(Wrinkle(),
                       {&WrinklePoints(), &WrinkleRest(), &WrinkleCounts(),
                        &WrinkleIndices(), &WrinkleEnvelope()},
                       WrinkleOut(), &payload);
        Blend(posed, envelope, &expected);
        CHECK(
            enveloped.Run({&in, &restArray, &counts, &indices, &envelopeArray},
                          &actual, &error));
        if (!SameBits(expected, actual)) {
            std::printf("wrinkle settings %zu differs\n", i);
            CHECK(false);
        }
    }
}

void
TestSurfaceProject()
{
    using namespace rigExecOps;
    // A small surface (brute force) and one past the native BVH's bar.
    for (const int n : {5, 11}) {
        const Grid surface(n, 21 + n);
        Grid target(n + 2, 4 + n);
        for (GfVec3f &p : target.points)
            p = GfVec3f(p[0] * 0.9f - 0.5f, p[1] * 0.9f - 0.5f,
                        p[2] * 0.5f + 0.7f);
        const Points in = ToStd(target.points);
        const Points surfaceArray = ToStd(surface.points);
        const auto counts = ToArray(surface.counts);
        const auto indices = ToArray(surface.indices);
        std::vector<float> envelope(target.points.size());
        for (size_t i = 0; i < envelope.size(); ++i)
            envelope[i] = 0.06f * (i % 17);
        const auto envelopeArray = ToArray(envelope);

        // Legacy: default settings and unfed spaces.
        SurfaceProjectPayload legacy;
        Node plain(SurfaceProject(),
                   {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
                    &SurfaceProjectCounts(), &SurfaceProjectIndices(),
                    &SurfaceProjectStrength()},
                   SurfaceProjectOut(), &legacy);
        Node enveloped(SurfaceProject(),
                       {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
                        &SurfaceProjectCounts(), &SurfaceProjectIndices(),
                        &SurfaceProjectStrength(), &SurfaceProjectEnvelope()},
                       SurfaceProjectOut(), &legacy);
        for (const float strength : {1.0f, 0.4f, 0.0f}) {
            std::vector<GfVec3f> expected = target.points;
            RigExecApplySurfaceProject(&expected, surface.points,
                                       surface.counts, surface.indices,
                                       strength);
            CHECK(strength == 0.0f || expected != target.points);
            Points actual;
            CHECK(plain.Run({&in, &surfaceArray, &counts, &indices, &strength},
                            &actual));
            const bool same = SameBits(expected, actual);
            Blend(target.points, envelope, &expected);
            CHECK(enveloped.Run({&in, &surfaceArray, &counts, &indices,
                                 &strength, &envelopeArray},
                                &actual));
            if (!same || !SameBits(expected, actual)) {
                std::printf("surface project %d strength %g differs\n", n,
                            strength);
                CHECK(false);
            }
        }

        // Snap: modes, offsets, a mask, explicit triangles and spaces.
        GfMatrix4d toSurface(1.0);
        toSurface.SetRotate(GfRotation(GfVec3d(1, 0.4, 0.2), 15.0));
        toSurface.SetTranslateOnly(GfVec3d(0.2, -0.1, 0.3));
        const GfMatrix4d toTarget = RigExecSurfaceSnapAffineInverse(toSurface);
        GfMatrix4d toMetric(1.0);
        toMetric.SetScale(GfVec3d(1.0, 1.2, 0.8));
        const auto toSurfaceStd = ToStd(toSurface),
                   toTargetStd = ToStd(toTarget), toMetricStd = ToStd(toMetric);
        using Mode = RigExecSurfaceSnapMode;
        for (const Mode mode : {Mode::OnSurface, Mode::Inside, Mode::Outside,
                                Mode::OutsideSurface})
            for (int variant = 0; variant < 3; ++variant) {
                SurfaceProjectPayload payload;
                RigExecSurfaceSnapSettings &s = payload.settings;
                s.mode = mode;
                s.offset = variant == 0 ? 0.0f : 0.15f;
                if (variant == 1)
                    s.mask = envelope;
                if (variant == 2)
                    for (size_t q = 0; q < surface.counts.size(); ++q) {
                        const int *f = &surface.indices[q * 4];
                        s.triangles.insert(
                            s.triangles.end(),
                            {f[0], f[1], f[3], f[1], f[2], f[3]});
                    }
                std::vector<GfVec3f> expected = target.points;
                const bool ok = SurfaceSnapReal(
                    &expected, surface.points, surface.counts, surface.indices,
                    s, toSurface, toTarget, toMetric);
                CHECK(ok);
                Blend(target.points, envelope, &expected);
                Node snap(SurfaceProject(),
                          {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
                           &SurfaceProjectCounts(), &SurfaceProjectIndices(),
                           &SurfaceProjectTargetToSurface(),
                           &SurfaceProjectSurfaceToTarget(),
                           &SurfaceProjectSurfaceToMetric(),
                           &SurfaceProjectEnvelope()},
                          SurfaceProjectOut(), &payload);
                Points actual;
                CHECK(snap.Run({&in, &surfaceArray, &counts, &indices,
                                &toSurfaceStd, &toTargetStd, &toMetricStd,
                                &envelopeArray},
                               &actual));
                if (!SameBits(expected, actual)) {
                    std::printf("surface snap %d mode %d variant %d differs\n",
                                n, int(mode), variant);
                    CHECK(false);
                }
            }

        // A mask of the wrong length is refused by both.
        SurfaceProjectPayload bad;
        bad.settings.mask.assign(3, 1.0f);
        std::vector<GfVec3f> refused = target.points;
        CHECK(!SurfaceSnapReal(&refused, surface.points, surface.counts,
                               surface.indices, bad.settings, GfMatrix4d(1.0),
                               GfMatrix4d(1.0), GfMatrix4d(1.0)));
        Node refusing(SurfaceProject(),
                      {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
                       &SurfaceProjectCounts(), &SurfaceProjectIndices()},
                      SurfaceProjectOut(), &bad);
        Points actual;
        CHECK(!refusing.Run({&in, &surfaceArray, &counts, &indices}, &actual));
    }
}

void
TestMatrixDeform()
{
    using namespace rigExecOps;
    const Grid grid(9, 31);
    std::vector<GfVec3f> points = grid.points;
    points[3] = GfVec3f(-0.0f, 0.0f, -0.0f); // signed zeros at weight 0
    const Points in = ToStd(points);
    std::vector<float> envelope(points.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = i % 5 == 0 ? 0.0f : i % 7 == 0 ? 1.0f : 0.11f * (i % 9);
    envelope[3] = 0.0f;
    const auto envelopeArray = ToArray(envelope);

    GfMatrix4d turn(1.0);
    turn.SetRotate(GfRotation(GfVec3d(0.1, 0.3, 1), 70.0));
    turn.SetTranslateOnly(GfVec3d(3, -2, 5));
    GfMatrix4d scaled = GfMatrix4d(1.0).SetScale(GfVec3d(1.2, 0.8, 1.0)) * turn;
    GfMatrix4d slide(1.0);
    slide.SetTranslate(GfVec3d(0.5, 0.25, -1));
    for (const GfMatrix4d &t : {turn, scaled, slide, GfMatrix4d(1.0)})
        for (const bool radial : {false, true}) {
            MatrixDeformPayload payload;
            payload.radial = radial;
            const auto transform = ToStdD(t);
            Node full(MatrixDeform(),
                      {&MatrixDeformPoints(), &MatrixDeformTransform()},
                      MatrixDeformOut(), &payload);
            Node weighted(MatrixDeform(),
                          {&MatrixDeformPoints(), &MatrixDeformTransform(),
                           &MatrixDeformEnvelope()},
                          MatrixDeformOut(), &payload);

            // Full strength.
            std::vector<GfVec3f> expected = points;
            if (radial)
                for (GfVec3f &p : expected)
                    p = TransformReal(RigExecToRr(t), p);
            else
                RigExecApplyWeightedMatrixSimd(points.data(), expected.data(),
                                               1.0f, points.size(), t);
            Points actual;
            CHECK(full.Run({&in, &transform}, &actual));
            if (!SameBits(expected, actual)) {
                std::printf("matrix full radial %d differs\n", int(radial));
                CHECK(false);
            }

            // Weighted.
            if (radial)
                for (size_t i = 0; i < points.size(); ++i)
                    expected[i] = TransformReal(
                        RigExecPartialTransform(RigExecToRr(t), envelope[i]),
                        points[i]);
            else
                RigExecApplyWeightedMatrixSimd(points.data(), expected.data(),
                                               envelope.data(), points.size(),
                                               t);
            CHECK(weighted.Run({&in, &transform, &envelopeArray}, &actual));
            if (!SameBits(expected, actual)) {
                std::printf("matrix weighted radial %d differs\n", int(radial));
                CHECK(false);
            }
        }

    // A weight out of range and a short envelope are refused.
    MatrixDeformPayload payload;
    Node weighted(MatrixDeform(),
                  {&MatrixDeformPoints(), &MatrixDeformTransform(),
                   &MatrixDeformEnvelope()},
                  MatrixDeformOut(), &payload);
    const auto transform = ToStdD(turn);
    std::vector<float> bad = envelope;
    bad[4] = 1.5f;
    const auto badArray = ToArray(bad);
    const RigExecArray<float> shortArray(envelope.data(), envelope.size() - 1);
    Points actual;
    CHECK(!weighted.Run({&in, &transform, &badArray}, &actual));
    CHECK(!weighted.Run({&in, &transform, &shortArray}, &actual));

    // Nodes with different settings in one rig each run with their own.
    MatrixDeformPayload radial;
    radial.radial = true;
    const std::vector<MatrixDeformPayload> payloads = {payload, radial,
                                                       payload};
    const std::vector<const RigExecPortHandle *> ports = {
        &MatrixDeformPoints(), &MatrixDeformTransform(),
        &MatrixDeformEnvelope()};
    const std::vector<const void *> values = {&in, &transform, &envelopeArray};
    std::vector<Points> results;
    CHECK(RunEach(MatrixDeform(), ports, MatrixDeformOut(), payloads, values,
                  &results));
    for (size_t i = 0; i < results.size(); ++i) {
        Node single(MatrixDeform(), ports, MatrixDeformOut(), &payloads[i]);
        CHECK(single.Run(values, &actual) && SamePoints(actual, results[i]));
    }
}

using MatrixMath = rigExec::eval::MatrixKernelMath<Vec3f, rigExecStd::Vec3r,
                                                   rigExecStd::Mat4r>;

/// The matrix kernel's bits, with no walk memo, over \p in.
Points
MatrixKernel(const rigExec::eval::EnvelopePacketView &view,
             const std::vector<float> &dense, bool radial,
             const rigExecStd::Mat4r &transform, const Points &in, bool simd)
{
    Points out(in.Size());
    rigExec::eval::ApplyAcceptedMatrixKernel<MatrixMath>(
        view, dense.empty() ? nullptr : dense.data(), radial, transform,
        in.Data(), out.Data(), in.Size(), simd);
    return out;
}

rigExec::eval::EnvelopePacketView
SparseView(const RigExecArray<int32_t> &indices,
           const RigExecArray<float> &weights)
{
    rigExec::eval::EnvelopePacketView view;
    view.valid = true;
    view.rangePolicyEmpty = true;
    view.representation = rigExec::eval::kWeightSparse;
    view.indices = indices.Data();
    view.indexCount = indices.Size();
    view.values = weights.Data();
    view.valueCount = weights.Size();
    return view;
}

float
NanWithPayload(uint32_t payload)
{
    const uint32_t bits = 0x7fc00000u | (payload & 0x3fffffu);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

/// A MatrixDeform's sparse walk, a weight packet of each representation and
/// a default weight give the matrix kernel's bits under every range setting
/// (Node: ranges and the whole run alike); at the identity a sparse walk
/// writes nothing, NaN payloads and signed zeros included.
void
TestMatrixDeformWeights()
{
    using namespace rigExecOps;
    const Grid grid(23, 5);
    std::vector<GfVec3f> points = grid.points;
    points[3] = GfVec3f(-0.0f, 0.0f, -0.0f);
    points[10] = GfVec3f(NanWithPayload(0x51), 1.0f, -2.0f);
    const Points in = ToStd(points);
    std::vector<int32_t> indices;
    std::vector<float> weights;
    for (int32_t i = 1; i < int32_t(points.size()); i += 3) {
        indices.push_back(i);
        weights.push_back(i % 4 == 0 ? 1.0f : float(i % 10) / 10.0f);
    }
    const auto indexArray = ToArray(indices);
    const auto weightArray = ToArray(weights);
    std::vector<float> dense(points.size(), 0.0f);
    for (size_t e = 0; e < indices.size(); ++e)
        dense[size_t(indices[e])] = weights[e];
    const auto denseArray = ToArray(dense);
    GfMatrix4d turn(1.0);
    turn.SetRotate(GfRotation(GfVec3d(0.2, 1, 0.4), 55.0));
    turn.SetTranslateOnly(GfVec3d(-1, 2, 0.5));
    size_t checked = 0;
    for (const GfMatrix4d &t : {turn, GfMatrix4d(1.0)})
        for (const bool radial : {false, true}) {
            // Node answers its SIMD whole run and holds every other setting
            // to the whole run of its mode.
            const bool simd = true;
            {
                MatrixDeformPayload payload;
                payload.radial = radial;
                const rigExecStd::Mat4r transform = ToStd(t);
                const rigExecStd::Mat4d fed = ToStdD(t);
                const auto check = [&](const char *what, bool ran,
                                       const Points &actual,
                                       const Points &expected) {
                    const bool same = ran && SamePoints(actual, expected);
                    if (!same)
                        std::printf("matrix %s (radial %d, identity %d) "
                                    "differs from the kernel\n",
                                    what, int(radial),
                                    int(t == GfMatrix4d(1.0)));
                    CHECK(same);
                    ++checked;
                };
                Points actual;
                // Sparse weights walked entry by entry.
                const auto sparse = SparseView(indexArray, weightArray);
                const Points walked =
                    MatrixKernel(sparse, {}, radial, transform, in, simd);
                if (t == GfMatrix4d(1.0))
                    CHECK(SamePoints(walked, in));
                Node walk(MatrixDeform(),
                          {&MatrixDeformPoints(), &MatrixDeformTransform(),
                           &MatrixDeformWeightIndices(),
                           &MatrixDeformWeights()},
                          MatrixDeformOut(), &payload);
                check("sparse walk",
                      walk.Run({&in, &fed, &indexArray, &weightArray}, &actual),
                      actual, walked);
                // Weight packets: sparse, dense and constant.
                Node packed(MatrixDeform(),
                            {&MatrixDeformPoints(), &MatrixDeformTransform(),
                             &MatrixDeformPacket()},
                            MatrixDeformOut(), &payload);
                rigExecRig::PointWeights packet;
                packet.valid = 1;
                packet.representation =
                    uint32_t(rigExecRig::WeightRepresentation::Sparse);
                packet.indices = indexArray;
                packet.values = weightArray;
                check("sparse packet",
                      packed.Run({&in, &fed, &packet}, &actual), actual,
                      walked);
                packet.representation =
                    uint32_t(rigExecRig::WeightRepresentation::Dense);
                packet.indices = RigExecArray<int32_t>();
                packet.values = denseArray;
                rigExec::eval::EnvelopePacketView denseView;
                denseView.valid = true;
                denseView.rangePolicyEmpty = true;
                denseView.representation = rigExec::eval::kWeightDense;
                check("dense packet", packed.Run({&in, &fed, &packet}, &actual),
                      actual,
                      MatrixKernel(denseView, dense, radial, transform, in,
                                   simd));
                packet.representation =
                    uint32_t(rigExecRig::WeightRepresentation::Constant);
                packet.values = RigExecArray<float>();
                packet.defaultWeight = 0.35f;
                check("constant packet",
                      packed.Run({&in, &fed, &packet}, &actual), actual,
                      MatrixKernel(denseView,
                                   std::vector<float>(points.size(), 0.35f),
                                   radial, transform, in, simd));
                // A default weight.
                Node uniform(MatrixDeform(),
                             {&MatrixDeformPoints(), &MatrixDeformTransform(),
                              &MatrixDeformDefaultWeight()},
                             MatrixDeformOut(), &payload);
                const float half = 0.5f;
                check("default weight",
                      uniform.Run({&in, &fed, &half}, &actual), actual,
                      MatrixKernel(denseView,
                                   std::vector<float>(points.size(), 0.5f),
                                   radial, transform, in, simd));
            }
        }
    std::printf("matrix weights: %zu range-setting runs gave the kernel's "
                "bits\n",
                checked);
}

/// A group's sparse matrix walk through its range scratch, the walk memo
/// (pointBlocks.h), in a host's schedule. Whatever the memo holds, the
/// group's bits are the memo-less kernel's. A walk whose transform and
/// blend arm are the last walk's records its entries; from then on an
/// entry is computed exactly when its entering point or its weight moved a
/// bit, and a point outside the support that moves is forwarded with
/// nothing computed. A walk whose transform or arm moved computes every
/// entry and records none.
void
TestSparseWalkReuseKeepsTheKernelBits()
{
    using namespace rigExecOps;
    using Memo = RigExecSparseWalkMemo<Vec3f>;
    const size_t count = 1000;
    std::vector<GfVec3f> start(count);
    for (size_t i = 0; i < count; ++i)
        start[i] = GfVec3f(float(i % 31) * 0.5f - 3.0f, float(i / 31) * 0.25f,
                           float(i % 7) - 2.0f);
    // Entry 0 names point 0, outside the group cut inside the support.
    std::vector<int32_t> indices = {0};
    std::vector<float> weights = {0.4f};
    for (int32_t i = 3; i < int32_t(count); i += 7) {
        indices.push_back(i);
        weights.push_back(float((i * 37) % 100) / 100.0f * 0.9f + 0.05f);
    }
    const std::vector<int> cut = {0, 1, 700, int(count)};
    size_t entries = 0, inner = 0;
    for (const int32_t index : indices) {
        entries += index >= 1 && index < 700 ? 1 : 0;
        inner += index >= 1 && index < 333 ? 1 : 0;
    }
    CHECK(entries > 0 && inner > 0 && inner < entries);
    MatrixDeformPayload payload;
    RigExecRigDescBuilder b;
    const RigExecNodeId m = b.AddOp(MatrixDeform(), &payload);
    const RigExecInputId pointsIn = b.BindInput(m, MatrixDeformPoints());
    const RigExecInputId transformIn = b.BindInput(m, MatrixDeformTransform());
    const RigExecInputId indicesIn =
        b.BindInput(m, MatrixDeformWeightIndices());
    const RigExecInputId weightsIn = b.BindInput(m, MatrixDeformWeights());
    const RigExecInputId radialIn = b.BindInput(m, MatrixDeformRadial());
    b.BindOutput(m, MatrixDeformOut());
    std::string error;
    auto desc = b.Build(&error);
    RigExecCompileOptions options;
    options.hostOrder = true;
    auto program = desc ? RigExecCompile(*desc, options, &error) : nullptr;
    RigExecValueRef ref;
    CHECK(program && RigExecProgramChainCount(*program) == 1 &&
          RigExecResolveNodeOutput(*program, m, MatrixDeformOut(), &ref));
    if (!program) {
        std::printf("sparse walk reuse: %s\n", error.c_str());
        return;
    }
    size_t walks = 0;
    for (const bool radial : {false, true}) {
        Points entering = ToStd(start);
        // A supported point that is a NaN payload: equal only by its bits.
        entering[10] = Vec3f(NanWithPayload(0x51), 1.0f, -2.0f);
        auto indexArray = ToArray(indices);
        std::vector<float> w = weights;
        auto weightArray = ToArray(w);
        GfMatrix4d t(1.0);
        t.SetRotate(GfRotation(GfVec3d(1, 0.5, 0.2), 40.0));
        t.SetTranslateOnly(GfVec3d(0.5, -1, 2));
        rigExecStd::Mat4r transform = ToStd(t);
        rigExecStd::Mat4d fed = ToStdD(t);
        uint8_t arm = radial ? 1 : 0;
        auto state = RigExecRunState::Create(program);
        const auto bind = [&](RigExecRunState &s) {
            CHECK(s.PointInput(pointsIn, &entering));
            CHECK(s.PointInput(transformIn, &fed));
            CHECK(s.PointInput(indicesIn, &indexArray));
            CHECK(s.PointInput(weightsIn, &weightArray));
            CHECK(s.PointInput(radialIn, &arm));
        };
        bind(*state);
        const auto walk = [&](RigExecRunState &s, const std::vector<int> &at,
                              size_t computed, size_t held, const char *what) {
            weightArray = ToArray(w);
            const uint32_t groups = uint32_t(at.size() - 1);
            bool ok = s.RunChainHead(0, at.data(), groups, &error);
            for (uint32_t g = 0; ok && g < groups; ++g)
                ok = s.RunChainRange(0, 0, g, &error);
            const auto *result = static_cast<const Points *>(s.GetValue(ref));
            const Memo *memo =
                static_cast<const Memo *>(s.GetRangeScratch(m, 1));
            const Points expected =
                MatrixKernel(SparseView(indexArray, weightArray), {}, arm != 0,
                             transform, entering, true);
            ok = ok && result && memo && SamePoints(*result, expected) &&
                 memo->computed == computed && memo->reused == held;
            if (!ok)
                std::printf("  sparse walk reuse (radial %d): %s computed %u "
                            "and reused %u, expected %zu and %zu %s\n",
                            int(radial), what, memo ? memo->computed : 0u,
                            memo ? memo->reused : 0u, computed, held,
                            error.c_str());
            CHECK(ok);
            ++walks;
            return memo;
        };
        const auto run = [&](size_t computed, const char *what) {
            return walk(*state, cut, computed, entries - computed, what);
        };
        const Memo *memo = run(entries, "the first walk");
        CHECK(memo && memo->indices.empty());
        memo = run(entries, "the second walk, which records");
        CHECK(memo && memo->indices.size() == entries);
        run(0, "the same inputs");
        // Index 2 is in the group and outside the support.
        entering[2] = Vec3f(entering[2][0] + 1.0f, entering[2][1] - 2.0f,
                            entering[2][2] + 0.5f);
        run(0, "a point outside the support");
        entering[17] = Vec3f(0.0f, 1.0f, 2.0f);
        run(1, "a supported point");
        entering[17] = Vec3f(-0.0f, 1.0f, 2.0f);
        run(1, "a supported point's signed zero");
        entering[24] =
            Vec3f(entering[24][0], entering[24][1] + 1.0f, entering[24][2]);
        entering[353] =
            Vec3f(entering[353][0], entering[353][1], entering[353][2] - 1.0f);
        run(2, "two supported points");
        // Entry 3 names point 17; another finite weight in [0, 1].
        CHECK(indices[3] == 17);
        w[3] = 0.7f;
        run(1, "a weight");
        t[3][0] += 0.25;
        transform = ToStd(t);
        fed = ToStdD(t);
        memo = run(entries, "the transform");
        CHECK(memo && memo->indices.empty());
        run(entries, "the moved transform, recording");
        run(0, "the moved transform, recorded");
        arm = radial ? 0 : 1;
        run(entries, "the blend arm");
        arm = radial ? 1 : 0;
        memo = run(entries, "the blend arm back");
        CHECK(memo && memo->indices.empty());
        run(entries, "the blend arm back, recording");
        // A clone starts with empty scratch, and what it computes is not
        // the source's.
        auto copy = state->Clone();
        bind(*copy);
        walk(*copy, cut, entries, 0, "a clone");
        entering[31] =
            Vec3f(entering[31][0] + 3.0f, entering[31][1], entering[31][2]);
        walk(*copy, cut, entries, 0, "a clone, recording");
        run(1, "the source after its clone walked");
        // Another cut through the same range scratch forgets this one's.
        walk(*state, {0, 1, 333, int(count)}, inner, 0, "another cut");
        run(entries, "the first cut after another");
    }
    std::printf("sparse walk reuse: %zu walk(s) kept the kernel's bits\n",
                walks);
}

void
TestSkin()
{
    using namespace rigExecOps;
    const Grid grid(9, 31);
    const std::vector<GfVec3f> &points = grid.points;
    const Points in = ToStd(points);

    GfMatrix4d turn(1.0);
    turn.SetRotate(GfRotation(GfVec3d(0.1, 0.3, 1), 70.0));
    turn.SetTranslateOnly(GfVec3d(3, -2, 5));
    GfMatrix4d bend(1.0);
    bend.SetRotate(GfRotation(GfVec3d(1, 0, 0.2), -140.0));
    const GfMatrix4d squash =
        GfMatrix4d(1.0).SetScale(GfVec3d(1.3, 0.7, 1.0)) * bend;
    GfMatrix4d shear(1.0);
    shear[1][0] = 0.4;
    shear.SetTranslateOnly(GfVec3d(0.5, 0.25, -1));
    const std::vector<GfMatrix4d> gf = {turn, squash, shear, GfMatrix4d(1.0)};
    std::vector<rigExecStd::Mat4r> mats;
    for (const GfMatrix4d &m : gf)
        mats.push_back(ToStd(m));
    const auto transforms = ToArray(mats);

    const int elementSize = 3;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::vector<int> indices(points.size() * elementSize);
    std::vector<float> weights(indices.size());
    for (size_t i = 0; i < points.size(); ++i) {
        float total = 0.0f;
        for (int k = 0; k < elementSize; ++k) {
            const size_t s = i * elementSize + k;
            indices[s] = int((i + 3 * k) % gf.size());
            weights[s] = i % 11 == size_t(k) ? 0.0f : unit(rng);
            total += weights[s];
        }
        // Normalized, under one and over one.
        const float scale = i % 3 == 0   ? 1.0f / total
                            : i % 3 == 1 ? 0.6f
                                         : 1.0f;
        for (int k = 0; k < elementSize; ++k)
            weights[i * elementSize + k] *= scale;
    }
    const auto indexArray = ToArray(indices);
    const auto weightArray = ToArray(weights);

    RigExecSkinLayout layout;
    layout.transforms = gf.data();
    layout.transformCount = gf.size();
    layout.indices = indices.data();
    layout.weights = weights.data();
    layout.indexCount = indices.size();
    layout.elementSize = elementSize;
    layout.pointCount = points.size();
    CHECK(layout.Validate());

    for (const SkinMethod method :
         {SkinMethod::ClassicLinear, SkinMethod::DualQuaternion}) {
        SkinPayload payload;
        payload.method = method;
        payload.elementSize = elementSize;
        Node node(
            Skin(),
            {&SkinPoints(), &SkinTransforms(), &SkinIndices(), &SkinWeights()},
            SkinOut(), &payload);
        std::vector<GfVec3f> expected(points.size());
        if (method == SkinMethod::ClassicLinear)
            RigExecApplyLinearBlendSkinSimd(points.data(), expected.data(),
                                            layout);
        else
            CHECK(RigExecApplyDualQuatSkin(points.data(), expected.data(),
                                           layout));
        Points actual;
        CHECK(node.Run({&in, &transforms, &indexArray, &weightArray}, &actual));
        if (!SameBits(expected, actual)) {
            std::printf("skin method %d differs\n", int(method));
            CHECK(false);
        }
    }

    // Unusable layouts are refused.
    SkinPayload payload;
    payload.elementSize = elementSize;
    Node node(
        Skin(),
        {&SkinPoints(), &SkinTransforms(), &SkinIndices(), &SkinWeights()},
        SkinOut(), &payload);
    Points actual;
    std::vector<int> outside = indices;
    outside[5] = int(gf.size());
    const auto outsideArray = ToArray(outside);
    CHECK(!node.Run({&in, &transforms, &outsideArray, &weightArray}, &actual));
    std::vector<float> negative = weights;
    negative[5] = -0.1f;
    const auto negativeArray = ToArray(negative);
    CHECK(!node.Run({&in, &transforms, &indexArray, &negativeArray}, &actual));
    const RigExecArray<float> shortArray(weights.data(), weights.size() - 1);
    CHECK(!node.Run({&in, &transforms, &indexArray, &shortArray}, &actual));
    std::vector<rigExecStd::Mat4r> projective = mats;
    projective[1][0][3] = 0.5;
    const auto projectiveArray = ToArray(projective);
    CHECK(
        !node.Run({&in, &projectiveArray, &indexArray, &weightArray}, &actual));
    payload.elementSize = 0;
    Node empty(
        Skin(),
        {&SkinPoints(), &SkinTransforms(), &SkinIndices(), &SkinWeights()},
        SkinOut(), &payload);
    CHECK(!empty.Run({&in, &transforms, &indexArray, &weightArray}, &actual));

    // Nodes with different settings in one rig each run with their own.
    SkinPayload linear;
    linear.elementSize = elementSize;
    SkinPayload dual = linear;
    dual.method = SkinMethod::DualQuaternion;
    const std::vector<SkinPayload> payloads = {dual, linear, dual};
    const std::vector<const RigExecPortHandle *> ports = {
        &SkinPoints(), &SkinTransforms(), &SkinIndices(), &SkinWeights()};
    const std::vector<const void *> values = {&in, &transforms, &indexArray,
                                              &weightArray};
    std::vector<Points> results;
    CHECK(RunEach(Skin(), ports, SkinOut(), payloads, values, &results));
    for (size_t i = 0; i < results.size(); ++i) {
        Node single(Skin(), ports, SkinOut(), &payloads[i]);
        CHECK(single.Run(values, &actual) && SamePoints(actual, results[i]));
    }
    CHECK(results.size() == 3 && !SamePoints(results[0], results[1]));

    // One SkinJoint node per influence feeding Joints, with or without
    // vertex groups whose ranges read only their own joints, moves the
    // points bit for bit as a skin over the whole Transforms array.
    const size_t half = points.size() / 2;
    std::vector<int32_t> groups = {2, 0, int32_t(half), int32_t(points.size())};
    std::vector<int32_t> local(indices.begin(), indices.end());
    std::vector<std::vector<int32_t>> lists(2);
    for (size_t g = 0; g < 2; ++g) {
        const size_t from = g ? half : 0, to = g ? points.size() : half;
        for (size_t s = from * elementSize; s < to * elementSize; ++s)
            lists[g].push_back(indices[s]);
        std::sort(lists[g].begin(), lists[g].end());
        lists[g].erase(std::unique(lists[g].begin(), lists[g].end()),
                       lists[g].end());
        for (size_t s = from * elementSize; s < to * elementSize; ++s)
            local[s] = int32_t(
                std::lower_bound(lists[g].begin(), lists[g].end(), indices[s]) -
                lists[g].begin());
    }
    groups.insert(groups.end(), {0, int32_t(lists[0].size()),
                                 int32_t(lists[0].size() + lists[1].size())});
    for (const auto &list : lists)
        groups.insert(groups.end(), list.begin(), list.end());
    const auto groupArray = ToArray(groups);
    const auto localArray = ToArray(local);
    for (const bool simd : {false, true}) {
        for (const SkinMethod method :
             {SkinMethod::ClassicLinear, SkinMethod::DualQuaternion}) {
            const bool dualQuat = method == SkinMethod::DualQuaternion;
            SkinJointPayload jointPayload;
            jointPayload.method = method;
            SkinPayload skin;
            skin.method = method;
            skin.elementSize = elementSize;
            const auto run = [&](bool joints, bool grouped, bool palette,
                                 const std::vector<rigExecStd::Mat4r> &matrices,
                                 Points *out) {
                RigExecRigDescBuilder b;
                const RigExecNodeId node = b.AddOp(Skin(), &skin);
                std::vector<RigExecInputId> jointIns;
                RigExecInputId transformsIn, groupsIn;
                if (joints) {
                    for (size_t t = 0; t < matrices.size(); ++t) {
                        const RigExecNodeId joint =
                            b.AddOp(SkinJoint(), &jointPayload);
                        jointIns.push_back(
                            b.BindInput(joint, SkinJointInfluence()));
                        b.Connect(joint, SkinJointMatrix(), node, SkinJoints());
                        if (!palette)
                            continue;
                        b.Connect(joint, SkinJointReal(), node,
                                  SkinJointsReal());
                        b.Connect(joint, SkinJointDual(), node,
                                  SkinJointsDual());
                        b.Connect(joint, SkinJointStretch(), node,
                                  SkinJointsStretch());
                        b.Connect(joint, SkinJointRigid(), node,
                                  SkinJointsRigid());
                    }
                    if (grouped)
                        groupsIn = b.BindInput(node, SkinGroups());
                } else {
                    transformsIn = b.BindInput(node, SkinTransforms());
                }
                const RigExecInputId pointsIn = b.BindInput(node, SkinPoints()),
                                     indicesIn =
                                         b.BindInput(node, SkinIndices()),
                                     weightsIn =
                                         b.BindInput(node, SkinWeights());
                const RigExecOutputId outId = b.BindOutput(node, SkinOut());
                std::string error;
                const auto desc = b.Build(&error);
                RigExecCompileOptions options;
                options.useSimd = simd;
                const auto program =
                    desc ? RigExecCompile(*desc, options, &error) : nullptr;
                auto evaluator =
                    program ? RigExecEvaluator::Create(
                                  program, RigExecEvaluatorOptions(), &error)
                            : nullptr;
                const auto whole = ToArray(matrices);
                bool ran = evaluator &&
                           (joints || evaluator->SetInput(transformsIn, &whole,
                                                          &error)) &&
                           (!grouped ||
                            evaluator->SetInput(groupsIn, &groupArray, &error));
                for (size_t t = 0; ran && t < jointIns.size(); ++t)
                    ran =
                        evaluator->SetInput(jointIns[t], &matrices[t], &error);
                ran = ran && evaluator->SetInput(pointsIn, &in, &error) &&
                      evaluator->SetInput(indicesIn,
                                          grouped ? &localArray : &indexArray,
                                          &error) &&
                      evaluator->SetInput(weightsIn, &weightArray, &error) &&
                      evaluator->Evaluate(&error);
                if (!ran)
                    return false;
                *out =
                    *static_cast<const Points *>(evaluator->GetOutput(outId));
                return true;
            };
            Points own, shared;
            CHECK(run(false, false, false, mats, &own));
            for (const bool grouped : {false, true})
                for (const bool palette : {false, dualQuat}) {
                    CHECK(run(true, grouped, palette, mats, &shared));
                    CHECK(SamePoints(own, shared));
                    CHECK(!run(true, grouped, palette, projective, &shared));
                }
        }
    }
}

// The baked channel sum, spelled out in Gf: dense pairs lerp their deltas,
// anything sparse accumulates each endpoint over its own indices.
struct RefSample {
    float activation;
    std::vector<GfVec3f> points;
    std::vector<GfVec3f> offsets;
    std::vector<int> indices;
    bool sparse;
};

std::vector<GfVec3f>
RefBlendDeltas(const std::vector<std::vector<RefSample>> &channels,
               const std::vector<float> &weights,
               const std::vector<GfVec3f> &base)
{
    std::vector<GfVec3f> deltas(base.size(), GfVec3f(0));
    const auto add = [&](const RefSample &s, float scale) {
        if (!s.sparse) {
            for (size_t i = 0; i < base.size(); ++i)
                deltas[i] += (s.points[i] - base[i]) * scale;
        } else if (s.indices.empty()) {
            for (size_t i = 0; i < s.offsets.size(); ++i)
                deltas[i] += s.offsets[i] * scale;
        } else {
            for (size_t k = 0; k < s.indices.size(); ++k)
                deltas[size_t(s.indices[k])] += s.offsets[k] * scale;
        }
    };
    for (size_t c = 0; c < channels.size(); ++c) {
        const auto &samples = channels[c];
        const float raw = std::isfinite(weights[c]) ? weights[c] : 0.0f;
        const float w =
            std::min(std::max(raw, 0.0f), samples.back().activation);
        if (w == 0.0f)
            continue;
        size_t hi = 0;
        while (hi + 1 < samples.size() && samples[hi].activation < w)
            ++hi;
        const float aHi = samples[hi].activation;
        const float aLo = hi ? samples[hi - 1].activation : 0.0f;
        const float t = aHi > aLo ? (w - aLo) / (aHi - aLo) : 1.0f;
        const RefSample *lo = hi ? &samples[hi - 1] : nullptr;
        if (!samples[hi].sparse && (!lo || !lo->sparse)) {
            for (size_t i = 0; i < base.size(); ++i) {
                const GfVec3f dHi = samples[hi].points[i] - base[i];
                const GfVec3f dLo = lo ? lo->points[i] - base[i] : GfVec3f(0);
                deltas[i] += dLo + (dHi - dLo) * t;
            }
            continue;
        }
        if (lo)
            add(*lo, 1.0f - t);
        add(samples[hi], t);
    }
    return deltas;
}

void
TestBlendShape()
{
    using namespace rigExecOps;
    const Grid grid(9, 31);
    const std::vector<GfVec3f> &base = grid.points;
    std::vector<GfVec3f> posed = base;
    for (GfVec3f &p : posed)
        p = GfVec3f(p[0], p[1] + 0.05f * p[0] * p[0], p[2] + 0.5f);
    const size_t n = base.size();
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> unit(-0.3f, 0.3f);
    const auto moved = [&] {
        std::vector<GfVec3f> pts = base;
        for (GfVec3f &p : pts)
            p += GfVec3f(unit(rng), unit(rng), unit(rng));
        return pts;
    };
    const auto offsets = [&](size_t count) {
        std::vector<GfVec3f> o(count);
        for (GfVec3f &v : o)
            v = GfVec3f(unit(rng), unit(rng), unit(rng));
        return o;
    };
    std::vector<int> some;
    for (size_t i = 0; i < n; i += 7)
        some.push_back(int(i));
    some.push_back(3); // a repeated index accumulates twice

    // Dense pair, sparse pair, mixed pair, full-length layout, single.
    std::vector<std::vector<RefSample>> ref = {
        {{0.5f, moved(), {}, {}, false}, {1.0f, moved(), {}, {}, false}},
        {{0.4f, {}, offsets(some.size()), some, true},
         {1.0f, {}, offsets(some.size()), some, true}},
        {{0.3f, moved(), {}, {}, false},
         {0.9f, {}, offsets(some.size()), some, true}},
        {{1.0f, {}, offsets(n), {}, true}},
        {{1.0f, moved(), {}, {}, false}},
    };
    BlendShapePayload payload;
    for (const auto &samples : ref) {
        BlendShapeChannel channel;
        for (const RefSample &r : samples) {
            BlendShapeSample s;
            s.activation = r.activation;
            if (r.sparse) {
                auto layout = std::make_shared<BlendShapeLayout>();
                for (const GfVec3f &o : r.offsets)
                    layout->offsets.push_back(Vec3f(o[0], o[1], o[2]));
                layout->indices = r.indices;
                layout->pointCount = n;
                layout->valid = true;
                s.layout = layout;
            } else {
                for (const GfVec3f &q : r.points)
                    s.points.push_back(Vec3f(q[0], q[1], q[2]));
            }
            channel.samples.push_back(std::move(s));
        }
        payload.channels.push_back(std::move(channel));
    }
    std::vector<float> envelope(n);
    for (size_t i = 0; i < n; ++i)
        envelope[i] = 0.09f * (i % 13);
    const Points in = ToStd(posed), baseArray = ToStd(base);
    const auto envelopeArray = ToArray(envelope);
    const auto counts = ToArray(grid.counts);
    const auto indices = ToArray(grid.indices);

    const std::vector<std::vector<float>> weightSets = {
        {0.7f, 0.2f, 0.6f, 1.0f, 0.5f},
        {0.0f, 1.3f, 0.3f, -1.0f, NAN},
        {0.5f, 0.4f, 0.95f, 0.25f, 1.0f},
    };
    for (const bool surfaceFrame : {false, true})
        for (const auto &w : weightSets) {
            payload.surfaceFrame = surfaceFrame;
            const auto weightArray = ToArray(w);
            std::vector<GfVec3f> deltas = RefBlendDeltas(ref, w, base);
            if (surfaceFrame) {
                std::vector<GfVec3f> transported;
                CHECK(RigExecTransportSurfaceOffsets(base, posed, grid.counts,
                                                     grid.indices, deltas,
                                                     &transported));
                deltas = transported;
            }
            std::vector<GfVec3f> expected = posed;
            for (size_t i = 0; i < n; ++i)
                expected[i] = posed[i] + deltas[i];
            Node full(BlendShape(),
                      {&BlendShapePoints(), &BlendShapeWeights(),
                       &BlendShapeBase(), &BlendShapeRest(),
                       &BlendShapeCounts(), &BlendShapeIndices()},
                      BlendShapeOut(), &payload);
            Points actual;
            CHECK(full.Run(
                {&in, &weightArray, &baseArray, &baseArray, &counts, &indices},
                &actual));
            if (!SameBits(expected, actual)) {
                std::printf("blend shape frame %d differs\n",
                            int(surfaceFrame));
                CHECK(false);
            }
            Blend(posed, envelope, &expected);
            Node weighted(BlendShape(),
                          {&BlendShapePoints(), &BlendShapeWeights(),
                           &BlendShapeBase(), &BlendShapeRest(),
                           &BlendShapeCounts(), &BlendShapeIndices(),
                           &BlendShapeEnvelope()},
                          BlendShapeOut(), &payload);
            CHECK(weighted.Run({&in, &weightArray, &baseArray, &baseArray,
                                &counts, &indices, &envelopeArray},
                               &actual));
            if (!SameBits(expected, actual)) {
                std::printf("blend shape envelope frame %d differs\n",
                            int(surfaceFrame));
                CHECK(false);
            }
        }

    // Base defaults to the incoming points.
    payload.surfaceFrame = false;
    {
        const auto weightArray = ToArray(weightSets[0]);
        const std::vector<GfVec3f> deltas =
            RefBlendDeltas(ref, weightSets[0], posed);
        std::vector<GfVec3f> expected = posed;
        for (size_t i = 0; i < n; ++i)
            expected[i] = posed[i] + deltas[i];
        Node node(BlendShape(), {&BlendShapePoints(), &BlendShapeWeights()},
                  BlendShapeOut(), &payload);
        Points actual;
        CHECK(node.Run({&in, &weightArray}, &actual));
        CHECK(SameBits(expected, actual));
    }

    // Refusals: weight count, a short dense target, repeated activations,
    // and a surface frame with no rest mesh.
    Node node(BlendShape(), {&BlendShapePoints(), &BlendShapeWeights()},
              BlendShapeOut(), &payload);
    Points actual;
    const RigExecArray<float> shortWeights(weightSets[0].data(), 4);
    CHECK(!node.Run({&in, &shortWeights}, &actual));
    const auto weightArray = ToArray(weightSets[0]);
    BlendShapePayload bad = payload;
    bad.channels[4].samples[0].points.pop_back();
    Node shortTarget(BlendShape(), {&BlendShapePoints(), &BlendShapeWeights()},
                     BlendShapeOut(), &bad);
    CHECK(!shortTarget.Run({&in, &weightArray}, &actual));
    bad = payload;
    bad.channels[0].samples[0].activation = 1.0f;
    Node repeated(BlendShape(), {&BlendShapePoints(), &BlendShapeWeights()},
                  BlendShapeOut(), &bad);
    CHECK(!repeated.Run({&in, &weightArray}, &actual));
    bad = payload;
    bad.surfaceFrame = true;
    Node noRest(BlendShape(), {&BlendShapePoints(), &BlendShapeWeights()},
                BlendShapeOut(), &bad);
    CHECK(!noRest.Run({&in, &weightArray}, &actual));
}

/// Samples whose values move: activations, dense targets and sparse layouts
/// given as inputs, dense samples measured against Base, each channel
/// sorted by the activations it is given, under every range setting.
void
TestBlendShapeLiveSamples()
{
    using namespace rigExecOps;
    const Grid grid(9, 31);
    const std::vector<GfVec3f> &base = grid.points;
    const size_t n = base.size();
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> unit(-0.3f, 0.3f);
    const auto random = [&](size_t count) {
        std::vector<GfVec3f> o(count);
        for (GfVec3f &v : o)
            v = GfVec3f(unit(rng), unit(rng), unit(rng));
        return o;
    };
    const auto target = [&]() {
        std::vector<GfVec3f> t = random(n);
        for (size_t i = 0; i < n; ++i)
            t[i] += base[i];
        return t;
    };
    std::vector<int> low, high;
    for (int i = 2; i < 30; i += 3)
        low.push_back(i);
    for (int i = int(n) - 40; i < int(n); i += 5)
        high.push_back(i);
    high.push_back(high.front());
    const std::vector<GfVec3f> t0 = target(), t1 = target(), t2 = target(),
                               pinned = target();
    const std::vector<GfVec3f> lowOffsets = random(low.size()),
                               highOffsets = random(high.size());
    const std::vector<std::vector<RefSample>> ref = {
        {{0.5f, t0, {}, {}, false}, {1.0f, {}, lowOffsets, low, true}},
        {{1.0f, pinned, {}, {}, false}},
        {{1.0f, {}, highOffsets, high, true}},
        {{0.6f, t1, {}, {}, false}, {1.0f, t2, {}, {}, false}},
    };
    const auto layoutOf = [&](const std::vector<GfVec3f> &offsets,
                              const std::vector<int> &indices) {
        auto layout = std::make_shared<BlendShapeLayout>();
        for (const GfVec3f &o : offsets)
            layout->offsets.push_back(Vec3f(o[0], o[1], o[2]));
        layout->indices = indices;
        layout->pointCount = n;
        layout->valid = true;
        return layout;
    };
    BlendShapePayload payload;
    payload.channels.resize(4);
    BlendShapeSample s;
    s.target = 0;
    payload.channels[0].samples.push_back(s);
    s = BlendShapeSample();
    s.layout = layoutOf(lowOffsets, low);
    payload.channels[0].samples.push_back(s);
    s = BlendShapeSample();
    for (const GfVec3f &p : pinned)
        s.points.push_back(Vec3f(p[0], p[1], p[2]));
    payload.channels[1].samples.push_back(s);
    s = BlendShapeSample();
    s.sparse = 0;
    payload.channels[2].samples.push_back(s);
    s = BlendShapeSample();
    s.target = 2;
    payload.channels[3].samples.push_back(s);
    s = BlendShapeSample();
    s.target = 1;
    payload.channels[3].samples.push_back(s);
    const std::vector<float> w = {0.8f, 0.6f, 1.0f, 0.75f};
    const auto weights = ToArray(w);
    const auto activations =
        ToArray(std::vector<float>{0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 0.6f});
    RigExecArrayList<Vec3f> targets, offsets;
    RigExecArrayList<int32_t> indices;
    targets.Resize(3);
    targets[0] = ToStd(t0);
    targets[1] = ToStd(t1);
    targets[2] = ToStd(t2);
    offsets.Resize(1);
    offsets[0] = ToStd(highOffsets);
    indices.Resize(1);
    indices[0] = ToArray(std::vector<int32_t>(high.begin(), high.end()));
    std::vector<GfVec3f> entering = base;
    for (GfVec3f &p : entering)
        p += GfVec3f(0.01f, -0.02f, 0.005f);
    const Points in = ToStd(entering), from = ToStd(base);
    const std::vector<GfVec3f> deltas = RefBlendDeltas(ref, w, base);
    std::vector<GfVec3f> expected = entering;
    for (size_t i = 0; i < n; ++i)
        expected[i] = entering[i] + deltas[i];
    Node node(BlendShape(),
              {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapeBase(),
               &BlendShapeActivations(), &BlendShapeTargets(),
               &BlendShapeOffsets(), &BlendShapeSampleIndices()},
              BlendShapeOut(), &payload);
    const auto run = [&](const std::vector<const void *> &values, bool ok,
                         const char *what) {
        Points actual;
        std::string error;
        const bool ran = node.Run(values, &actual, &error);
        if (ran != ok || (ok && !SameBits(expected, actual))) {
            std::printf("live blend %s: ran %d, expected %d %s\n", what,
                        int(ran), int(ok), error.c_str());
            CHECK(false);
        }
    };
    run({&in, &weights, &from, &activations, &targets, &offsets, &indices},
        true, "live samples");
    const auto twice =
        ToArray(std::vector<float>{0.5f, 1.0f, 1.0f, 1.0f, 0.6f, 0.6f});
    run({&in, &weights, &from, &twice, &targets, &offsets, &indices}, false,
        "a shared activation");
    RigExecArrayList<Vec3f> shortTargets;
    shortTargets.Resize(2);
    shortTargets[0] = ToStd(t0);
    shortTargets[1] = ToStd(t1);
    run({&in, &weights, &from, &activations, &shortTargets, &offsets, &indices},
        false, "a missing target");
    RigExecArrayList<int32_t> outside;
    outside.Resize(1);
    outside[0] = ToArray(std::vector<int32_t>(high.size(), int32_t(n)));
    run({&in, &weights, &from, &activations, &targets, &offsets, &outside},
        false, "an index past the points");
}

/// The sparse blend shape's Range ports: enabled, a default weight, a weight
/// packet with its written groups, each under every range setting, over
/// channels that reach only some groups.
void
TestBlendShapeWeights()
{
    using namespace rigExecOps;
    const Grid grid(9, 31);
    const std::vector<GfVec3f> &base = grid.points;
    const size_t n = base.size();
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> unit(-0.3f, 0.3f);
    const auto offsets = [&](size_t count) {
        std::vector<GfVec3f> o(count);
        for (GfVec3f &v : o)
            v = GfVec3f(unit(rng), unit(rng), unit(rng));
        return o;
    };
    std::vector<int> low, high;
    for (int i = 2; i < 30; i += 3)
        low.push_back(i);
    for (int i = int(n) - 40; i < int(n); i += 5)
        high.push_back(i);
    high.push_back(high.front());
    const std::vector<std::vector<RefSample>> ref = {
        {{0.4f, {}, offsets(low.size()), low, true},
         {1.0f, {}, offsets(low.size()), low, true}},
        {{1.0f, {}, offsets(high.size()), high, true}},
        {{1.0f, {}, offsets(n), {}, true}},
    };
    BlendShapePayload payload;
    for (const auto &samples : ref) {
        BlendShapeChannel channel;
        for (const RefSample &r : samples) {
            BlendShapeSample s;
            s.activation = r.activation;
            auto layout = std::make_shared<BlendShapeLayout>();
            for (const GfVec3f &o : r.offsets)
                layout->offsets.push_back(Vec3f(o[0], o[1], o[2]));
            layout->indices = r.indices;
            layout->pointCount = n;
            layout->valid = true;
            s.layout = layout;
            channel.samples.push_back(std::move(s));
        }
        payload.channels.push_back(std::move(channel));
    }
    const std::vector<float> w = {0.7f, 1.0f, 0.25f};
    const auto weights = ToArray(w);
    const Points in = ToStd(base);
    std::vector<GfVec3f> moved = base;
    const std::vector<GfVec3f> deltas = RefBlendDeltas(ref, w, base);
    for (size_t i = 0; i < n; ++i)
        moved[i] = base[i] + deltas[i];
    const auto blended = [&](const std::vector<float> &envelope) {
        std::vector<GfVec3f> expected = moved;
        Blend(base, envelope, &expected);
        return expected;
    };
    const auto check = [&](Node &node, const std::vector<const void *> &values,
                           const std::vector<GfVec3f> &expected, bool ok,
                           const char *what) {
        Points actual;
        std::string error;
        const bool ran = node.Run(values, &actual, &error);
        if (ran != ok || (ok && !SameBits(expected, actual))) {
            std::printf("blend shape %s: ran %d, expected %d %s\n", what,
                        int(ran), int(ok), error.c_str());
            CHECK(false);
        }
    };
    const uint8_t on = 1, off = 0;
    Node switched(
        BlendShape(),
        {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapeEnabled()},
        BlendShapeOut(), &payload);
    check(switched, {&in, &weights, &on}, moved, true, "enabled");
    check(switched, {&in, &weights, &off}, base, true, "disabled");
    BlendShapePayload bad = payload;
    bad.channels[1].samples[0].activation = -1.0f;
    Node badSwitched(
        BlendShape(),
        {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapeEnabled()},
        BlendShapeOut(), &bad);
    check(badSwitched, {&in, &weights, &on}, {}, false, "bad activation");

    Node uniform(
        BlendShape(),
        {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapeDefaultWeight()},
        BlendShapeOut(), &payload);
    const float half = 0.5f, over = 1.5f, one = 1.0f;
    check(uniform, {&in, &weights, &half}, blended(std::vector<float>(n, 0.5f)),
          true, "half");
    check(uniform, {&in, &weights, &one}, moved, true, "full default weight");
    check(uniform, {&in, &weights, &over}, {}, false, "weight over 1");

    std::vector<int32_t> sparseIndices;
    std::vector<float> sparseWeights;
    for (int32_t i = 1; i < 60; i += 4) {
        sparseIndices.push_back(i);
        sparseWeights.push_back(float(i % 5) / 4.0f);
    }
    std::vector<float> dense(n, 0.0f);
    for (size_t e = 0; e < sparseIndices.size(); ++e)
        dense[size_t(sparseIndices[e])] = sparseWeights[e];
    rigExecRig::PointWeights packet;
    packet.valid = 1;
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Sparse);
    packet.indices = ToArray(sparseIndices);
    packet.values = ToArray(sparseWeights);
    Node packed(BlendShape(),
                {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapePacket(),
                 &BlendShapeWritten()},
                BlendShapeOut(), &payload);
    const auto written = ToArray(std::vector<int32_t>{0, 70});
    check(packed, {&in, &weights, &packet, &written}, blended(dense), true,
          "sparse packet");
    const auto short_ = ToArray(std::vector<int32_t>{0, 10, 20, 70});
    check(packed, {&in, &weights, &packet, &short_}, {}, false,
          "packet past its written groups");
    packet.representation =
        uint32_t(rigExecRig::WeightRepresentation::Constant);
    packet.indices = RigExecArray<int32_t>();
    packet.values = RigExecArray<float>();
    packet.defaultWeight = 0.35f;
    Node constant(
        BlendShape(),
        {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapePacket()},
        BlendShapeOut(), &payload);
    check(constant, {&in, &weights, &packet},
          blended(std::vector<float>(n, 0.35f)), true, "constant packet");

    std::string error;
    RigExecRigDescBuilder b;
    const RigExecNodeId node = b.AddOp(BlendShape(), &payload);
    for (const RigExecPortHandle *port :
         {&BlendShapePoints(), &BlendShapeWeights(), &BlendShapeDefaultWeight(),
          &BlendShapePacket()})
        b.BindInput(node, *port);
    b.BindOutput(node, BlendShapeOut());
    auto desc = b.Build(&error);
    CHECK(!desc || !RigExecCompile(*desc, RigExecCompileOptions(), &error));
    CHECK(Contains(error, "one of an envelope"));
}

} // namespace

void
TestRecomputeNormals()
{
    using namespace rigExecOps;
    Grid grid(8, 21);
    // A triangle, a sliver and a face naming a missing point join the quads.
    const int n = int(grid.points.size());
    grid.counts.insert(grid.counts.end(), {3, 3, 4});
    grid.indices.insert(grid.indices.end(), {0, 9, 1, 2, 2, 3, 4, 5, n + 3, 6});
    const Points in = ToStd(grid.points);
    const auto counts = ToArray(grid.counts);
    const auto indices = ToArray(grid.indices);
    for (const bool perCorner : {false, true})
        for (const bool leftHanded : {false, true}) {
            NormalsPayload payload;
            payload.perCorner = perCorner;
            payload.leftHanded = leftHanded;
            Node bare(RecomputeNormals(),
                      {&RecomputeNormalsPoints(), &RecomputeNormalsCounts(),
                       &RecomputeNormalsIndices()},
                      RecomputeNormalsOut(), &payload);
            Node node(RecomputeNormals(),
                      {&RecomputeNormalsPoints(), &RecomputeNormalsCounts(),
                       &RecomputeNormalsIndices(), &RecomputeNormalsAuthored(),
                       &RecomputeNormalsEnvelope()},
                      RecomputeNormalsOut(), &payload);
            std::vector<GfVec3f> expected = RigExecComputeVertexNormals(
                grid.points, grid.counts, grid.indices);
            // A corner naming a missing point has no per-corner layout.
            const bool laidOut = RigExecLayoutNormals(
                &expected, grid.indices.data(), grid.indices.size(), perCorner,
                leftHanded);
            CHECK(laidOut != perCorner);
            Points actual;
            std::string error;
            if (!laidOut) {
                CHECK(!bare.Run({&in, &counts, &indices}, &actual, &error));
                CHECK(error.find("corner") != std::string::npos);
                continue;
            }
            CHECK(bare.Run({&in, &counts, &indices}, &actual));
            CHECK(SameBits(expected, actual));
            std::vector<GfVec3f> authored(expected.size());
            std::vector<float> envelope(expected.size());
            for (size_t i = 0; i < authored.size(); ++i) {
                authored[i] = GfVec3f(0.1f * (i % 7), 1.0f, -0.3f);
                envelope[i] = i % 4 == 0 ? 0.0f : 0.11f * (i % 11);
            }
            std::vector<GfVec3f> blended = expected;
            Blend(authored, envelope, &blended);
            const Points authoredArray = ToStd(authored);
            const auto envelopeArray = ToArray(envelope);
            CHECK(node.Run(
                {&in, &counts, &indices, &authoredArray, &envelopeArray},
                &actual));
            CHECK(SameBits(blended, actual));
            const Points shortAuthored(3);
            CHECK(!node.Run(
                {&in, &counts, &indices, &shortAuthored, &envelopeArray},
                &actual, &error));
            CHECK(error.find("authored") != std::string::npos);
        }
    // An envelope needs the authored value.
    const NormalsPayload defaults;
    Node noAuthored(RecomputeNormals(),
                    {&RecomputeNormalsPoints(), &RecomputeNormalsCounts(),
                     &RecomputeNormalsIndices(), &RecomputeNormalsEnvelope()},
                    RecomputeNormalsOut(), &defaults);
    const RigExecArray<float> envelope(in.Size());
    Points actual;
    std::string error;
    CHECK(
        !noAuthored.Run({&in, &counts, &indices, &envelope}, &actual, &error));
    CHECK(error.find("authored") != std::string::npos);
}

void
TestRecomputeExtent()
{
    using namespace rigExecOps;
    Grid grid(6, 5);
    const Points in = ToStd(grid.points);
    Node bare(RecomputeExtent(),
              {&RecomputeExtentPoints(), &RecomputeExtentWidths()},
              RecomputeExtentOut());
    Node node(RecomputeExtent(),
              {&RecomputeExtentPoints(), &RecomputeExtentWidths(),
               &RecomputeExtentAuthored(), &RecomputeExtentEnvelope()},
              RecomputeExtentOut());
    std::vector<float> perPoint(grid.points.size());
    for (size_t i = 0; i < perPoint.size(); ++i)
        perPoint[i] = 0.05f * (i % 9);
    for (const std::vector<float> &widths :
         {std::vector<float>(), std::vector<float>{0.7f}, perPoint,
          std::vector<float>{0.2f, 0.4f}}) {
        const std::vector<GfVec3f> expected =
            RigExecComputeExtent(grid.points, widths);
        CHECK(expected.size() == 2);
        const auto widthArray = ToArray(widths);
        Points actual;
        CHECK(bare.Run({&in, &widthArray}, &actual));
        CHECK(SameBits(expected, actual));
        const std::vector<GfVec3f> authored = {GfVec3f(-9.0f), GfVec3f(9.0f)};
        const std::vector<float> envelope = {0.25f, 1.0f};
        std::vector<GfVec3f> blended = expected;
        Blend(authored, envelope, &blended);
        const Points authoredArray = ToStd(authored);
        const auto envelopeArray = ToArray(envelope);
        CHECK(node.Run({&in, &widthArray, &authoredArray, &envelopeArray},
                       &actual));
        CHECK(SameBits(blended, actual));
    }
    const Points none;
    const RigExecArray<float> noWidths;
    Points actual;
    std::string error;
    CHECK(!bare.Run({&none, &noWidths}, &actual, &error));
    CHECK(error.find("no points") != std::string::npos);
}

void
TestWire()
{
    using namespace rigExecOps;
    Grid grid(9, 17);
    // A clamped cubic along the grid's diagonal, and a posed copy.
    std::vector<GfVec3f> rest, posed;
    for (int i = 0; i < 6; ++i) {
        rest.emplace_back(1.6f * i, 1.5f * i, 0.4f * (i % 2));
        posed.push_back(rest.back() +
                        GfVec3f(0.3f * i, -0.2f * (i % 3), 0.5f + 0.1f * i));
    }
    posed[2] = rest[2]; // a control point at rest moves nothing
    WirePayload payload;
    payload.order = 4;
    payload.knots = {0, 0, 0, 0, 1, 2, 3, 3, 3, 3};
    const std::vector<RrVec3f> restCurvePoints = RigExecTestRr(rest);
    const RigExecNurbsCurve restCurve{&restCurvePoints, payload.order,
                                      &payload.knots};
    const std::vector<RrVec3f> posedCurvePoints = RigExecTestRr(posed);
    const RigExecNurbsCurve posedCurve{&posedCurvePoints, payload.order,
                                       &payload.knots};
    const std::vector<GfVec2f> bind = RigExecBindWire(grid.points, restCurve);

    const Points in = ToStd(grid.points);
    const Points restArray = ToStd(rest);
    const Points posedArray = ToStd(posed);
    RigExecArray<rigExecStd::Vec2f> bindArray(bind.size());
    for (size_t i = 0; i < bind.size(); ++i)
        bindArray[i] = rigExecStd::Vec2f(bind[i][0], bind[i][1]);
    std::vector<float> envelope(grid.points.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = i % 6 == 0 ? 0.0f : 0.09f * (i % 13);
    const auto envelopeArray = ToArray(envelope);

    for (const double dropoff : {0.0, 1.5, 4.0}) {
        payload.dropoffDistance = dropoff;
        Node dense(Wire(),
                   {&WirePoints(), &WireRestCurve(), &WireCurve(),
                    &WireBindCoords(), &WireEnvelope()},
                   WireOut(), &payload);
        std::vector<GfVec3f> expected = grid.points;
        CHECK(RigExecApplyWire(&expected, restCurve, posedCurve, bind.data(),
                               bind.size(), dropoff, 0, expected.size()));
        Blend(grid.points, envelope, &expected);
        Points actual;
        CHECK(dense.Run(
            {&in, &restArray, &posedArray, &bindArray, &envelopeArray},
            &actual));
        CHECK(SameBits(expected, actual));

        // A sparse field moves only the named points, by their weights,
        // with binds one per point or one per index.
        Node sparse(Wire(),
                    {&WirePoints(), &WireRestCurve(), &WireCurve(),
                     &WireBindCoords(), &WireWeightIndices(), &WireWeights()},
                    WireOut(), &payload);
        std::vector<int> indices;
        std::vector<float> weights;
        std::vector<GfVec2f> sparseBind;
        for (int i = 1; i < int(grid.points.size()); i += 3) {
            indices.push_back(i);
            weights.push_back(0.2f + 0.07f * (i % 9));
            sparseBind.push_back(bind[size_t(i)]);
        }
        const auto indexArray = ToArray(indices);
        const auto weightArray = ToArray(weights);
        for (const bool perIndex : {false, true}) {
            const std::vector<GfVec2f> &b = perIndex ? sparseBind : bind;
            RigExecWireBasis basis;
            CHECK(RigExecBuildWireBasis(b.data(), b.size(), grid.points.size(),
                                        indices, payload.order, payload.knots,
                                        rest.size(), dropoff, &basis));
            expected = grid.points;
            CHECK(RigExecApplyWireBasis(&expected, basis, indices, weights,
                                        rest, posed));
            RigExecArray<rigExecStd::Vec2f> bArray(b.size());
            for (size_t i = 0; i < b.size(); ++i)
                bArray[i] = rigExecStd::Vec2f(b[i][0], b[i][1]);
            CHECK(sparse.Run({&in, &restArray, &posedArray, &bArray,
                              &indexArray, &weightArray},
                             &actual));
            CHECK(SameBits(expected, actual));
        }
    }

    // Curves that disagree, binds of another length and both weightings at
    // once are refused.
    Node all(Wire(),
             {&WirePoints(), &WireRestCurve(), &WireCurve(), &WireBindCoords(),
              &WireEnvelope(), &WireWeightIndices(), &WireWeights()},
             WireOut(), &payload);
    Node dense(
        Wire(),
        {&WirePoints(), &WireRestCurve(), &WireCurve(), &WireBindCoords()},
        WireOut(), &payload);
    const Points shortCurve = ToStd({rest[0], rest[1], rest[2], rest[3]});
    const RigExecArray<rigExecStd::Vec2f> shortBind(3);
    const RigExecArray<int> oneIndex(1);
    const RigExecArray<float> oneWeight(1);
    Points actual;
    std::string error;
    CHECK(!dense.Run({&in, &restArray, &shortCurve, &bindArray}, &actual,
                     &error));
    CHECK(error.find("fit") != std::string::npos);
    CHECK(!dense.Run({&in, &restArray, &posedArray, &shortBind}, &actual,
                     &error));
    CHECK(error.find("fit") != std::string::npos);
    CHECK(!all.Run({&in, &restArray, &posedArray, &bindArray, &envelopeArray,
                    &oneIndex, &oneWeight},
                   &actual, &error));
    CHECK(error.find("one of") != std::string::npos);
    // Nodes with different falloffs in one rig each run with their own.
    std::vector<WirePayload> payloads(3, payload);
    payloads[0].dropoffDistance = 0.0;
    payloads[1].dropoffDistance = 1.5;
    payloads[2].dropoffDistance = 4.0;
    const std::vector<const RigExecPortHandle *> ports = {
        &WirePoints(), &WireRestCurve(), &WireCurve(), &WireBindCoords(),
        &WireEnvelope()};
    const std::vector<const void *> values = {&in, &restArray, &posedArray,
                                              &bindArray, &envelopeArray};
    std::vector<Points> results;
    CHECK(RunEach(Wire(), ports, WireOut(), payloads, values, &results));
    for (size_t i = 0; i < results.size(); ++i) {
        Node single(Wire(), ports, WireOut(), &payloads[i]);
        CHECK(single.Run(values, &actual) && SamePoints(actual, results[i]));
    }
}

void
PoseWireDriversReal(const std::vector<GfMatrix4d> &gfTable, size_t t, size_t s,
                    size_t bt, const std::vector<float> &weights,
                    const std::vector<float> &baseWeights, bool posedPoints,
                    bool posedDelta, const GfMatrix4d *gfCarry,
                    std::vector<GfVec3f> *rest, std::vector<GfVec3f> *posed)
{
    std::vector<RrMat4r> table;
    for (const GfMatrix4d &m : gfTable)
        table.push_back(RigExecToRr(m));
    const size_t bs = table.size() - t - s - bt;
    const auto pick = [](size_t count, size_t j) {
        return count <= 1 ? size_t(0) : j % count;
    };
    const auto offset = [&](size_t first, size_t count, size_t spaceFirst,
                            size_t spaceCount, size_t j, const GfVec3f &p,
                            bool inPosedSpace, RrVec3r *scale) {
        RrMat4r m = table[first + pick(count, j)];
        if (spaceCount == 0)
            return TransformReal(m, p) - p;
        RrMat4r space = table[spaceFirst + pick(spaceCount, j)];
        const RrVec3r k = RigExecFrameScaleT<RrVec3r>(space);
        if ((posedPoints || posedDelta) && k != RrVec3r(1.0, 1.0, 1.0)) {
            RrMat4r unscale(RigExecReal(1.0));
            unscale.SetScale(RrVec3r(RigExecReal(1.0) / k[0],
                                     RigExecReal(1.0) / k[1],
                                     RigExecReal(1.0) / k[2]));
            m = m * unscale;
            space = space * unscale;
        }
        if (scale)
            *scale = k;
        return inPosedSpace
                   ? TransformReal(m, p) - TransformReal(space, p)
                   : TransformReal(RigExecMeasureInSpaceT(m, space), p) - p;
    };
    const bool carried = posedPoints && gfCarry;
    const bool inPosedSpace = posedDelta && s > 0;
    posed->resize(rest->size());
    for (size_t j = 0; j < rest->size(); ++j) {
        GfVec3f &r = (*rest)[j];
        if (bt > 0)
            r = r + offset(t + s, bt, t + s + bt, bs, j, r, false, nullptr) *
                        (baseWeights.empty()
                             ? 1.0f
                             : baseWeights[pick(baseWeights.size(), j)]);
        RrVec3r scale(1.0, 1.0, 1.0);
        GfVec3f d = offset(0, t, t, s, j, r, inPosedSpace, &scale) *
                    (weights.empty() ? 1.0f : weights[pick(weights.size(), j)]);
        if (posedPoints && (!carried || inPosedSpace))
            d = GfVec3f(d[0] * float(scale[0]), d[1] * float(scale[1]),
                        d[2] * float(scale[2]));
        if (!carried) {
            (*posed)[j] = r + d;
            continue;
        }
        const RrMat4r carry = RigExecToRr(*gfCarry);
        const GfVec3f from = r;
        r = TransformReal(carry, from);
        (*posed)[j] = inPosedSpace ? r + d : TransformReal(carry, from + d);
    }
}

// A posed wire bends a limb the same wherever the limb is: turning and
// moving the driver and its space together only turns the bend with them,
// with the master that moved them named as the carry or not, and with a base
// motion under the driver or not.
void
TestPosedWireRidesItsSpace()
{
    using namespace rigExecOps;
    Grid grid(5, 9);
    const std::vector<GfVec3f> rest = {
        {0, 0, 0}, {2, 1, 0}, {4, 1, 0}, {6, 0, 0}};
    WirePayload payload;
    payload.order = 4;
    payload.knots = {0, 0, 0, 0, 1, 1, 1, 1};
    payload.dropoffDistance = 10.0;
    payload.drivers = payload.spaces = 1;
    const std::vector<RrVec3f> curvePoints = RigExecTestRr(rest);
    const std::vector<GfVec2f> bind = RigExecBindWire(
        grid.points,
        RigExecNurbsCurve{&curvePoints, payload.order, &payload.knots});
    RigExecArray<rigExecStd::Vec2f> bindArray(bind.size());
    for (size_t i = 0; i < bind.size(); ++i)
        bindArray[i] = rigExecStd::Vec2f(bind[i][0], bind[i][1]);
    const Points restArray = ToStd(rest);
    // The driver's bend about its pivot at (3, 1, 0).
    const GfVec3d pivot(3, 1, 0);
    GfMatrix4d to(1.0), turn(1.0), back(1.0);
    to.SetTranslate(-pivot);
    turn.SetRotate(GfRotation(GfVec3d(0, 0, 1), 25.0));
    back.SetTranslate(pivot);
    const GfMatrix4d bend = to * turn * back;
    GfMatrix4d baseMotion(1.0);
    baseMotion.SetRotate(GfRotation(GfVec3d(1, 0, 1), 10.0));
    baseMotion.SetTranslateOnly(GfVec3d(0.5, 1.0, 1.5));
    const uint8_t yes = 1, no = 0;
    const auto bent = [&](const GfMatrix4d &placed, const GfMatrix4d *carry,
                          bool based, bool spaced = true,
                          bool posedDelta = true) {
        payload.spaces = spaced ? 1 : 0;
        payload.bases = based ? 1 : 0;
        std::vector<GfVec3f> skinned;
        for (const GfVec3f &p : grid.points)
            skinned.emplace_back(placed.TransformAffine(GfVec3d(p)));
        const Points in = ToStd(skinned);
        std::vector<GfMatrix4d> matrices = {spaced ? bend * placed : bend};
        if (spaced)
            matrices.push_back(placed);
        if (based) {
            matrices.push_back(baseMotion * placed);
            matrices.push_back(placed);
        }
        RigExecArray<rigExecStd::Mat4r> table(matrices.size());
        for (size_t k = 0; k < matrices.size(); ++k)
            table[k] = ToStd(matrices[k]);
        const rigExecStd::Mat4r carried = ToStd(placed);
        std::vector<const RigExecPortHandle *> ports = {
            &WirePoints(),  &WireRestCurve(),   &WireBindCoords(),
            &WireDrivers(), &WirePosedPoints(), &WirePosedDelta()};
        std::vector<const void *> values = {
            &in, &restArray, &bindArray, &table, &yes, posedDelta ? &yes : &no};
        if (carry) {
            ports.push_back(&WireCarry());
            values.push_back(&carried);
        }
        Node node(Wire(), ports, WireOut(), &payload);
        Points out;
        std::string error;
        CHECK(node.Run(values, &out, &error));
        return out;
    };
    GfMatrix4d placed(1.0);
    placed.SetRotate(GfRotation(GfVec3d(1, 2, 0), 70.0));
    placed.SetTranslateOnly(GfVec3d(100.0, -20.0, 35.0));
    GfMatrix4d doubled(1.0);
    doubled.SetScale(2.0);
    for (const bool based : {false, true}) {
        const Points at = bent(GfMatrix4d(1.0), nullptr, based);
        double bend0 = 0.0;
        for (size_t i = 0; i < at.Size(); ++i)
            bend0 = std::max(
                bend0, std::abs(double(at[i][1]) - double(grid.points[i][1])));
        CHECK(bend0 > 0.5);
        for (const GfMatrix4d &where : {placed, doubled * placed})
            for (const GfMatrix4d *carry :
                 {(const GfMatrix4d *)nullptr, &where}) {
                const Points moved = bent(where, carry, based);
                double worst = 0.0;
                for (size_t i = 0; i < at.Size(); ++i) {
                    const GfVec3d want = where.TransformAffine(
                        GfVec3d(at[i][0], at[i][1], at[i][2]));
                    for (int c = 0; c < 3; ++c)
                        worst = std::max(
                            worst, std::abs(want[c] - double(moved[i][c])));
                }
                CHECK(worst < 1e-3);
            }
    }
    // Without a space there is no posed frame to measure in.
    const Points posedFrame = bent(placed, &placed, false, false, true),
                 localFrame = bent(placed, &placed, false, false, false);
    CHECK(posedFrame.Size() == localFrame.Size() &&
          std::equal(posedFrame.Data(), posedFrame.Data() + posedFrame.Size(),
                     localFrame.Data()));
}

void
TestWireWeights()
{
    using namespace rigExecOps;
    Grid grid(9, 23);
    std::vector<GfVec3f> rest;
    for (int i = 0; i < 6; ++i)
        rest.emplace_back(1.6f * i, 1.5f * i, 0.4f * (i % 2));
    WirePayload payload;
    payload.order = 4;
    payload.knots = {0, 0, 0, 0, 1, 2, 3, 3, 3, 3};
    payload.dropoffDistance = 2.5;
    payload.drivers = 2;
    payload.spaces = 2;
    payload.bases = 1;
    const std::vector<RrVec3f> restCurvePoints = RigExecTestRr(rest);
    const RigExecNurbsCurve restCurve{&restCurvePoints, payload.order,
                                      &payload.knots};
    const std::vector<GfVec2f> bind = RigExecBindWire(grid.points, restCurve);
    RigExecArray<rigExecStd::Vec2f> bindArray(bind.size());
    for (size_t i = 0; i < bind.size(); ++i)
        bindArray[i] = rigExecStd::Vec2f(bind[i][0], bind[i][1]);
    const Points in = ToStd(grid.points), restArray = ToStd(rest);
    const size_t count = grid.points.size();

    // Drivers, their spaces (one scaled by a master), a base driver and its
    // space.
    std::vector<GfMatrix4d> table(6, GfMatrix4d(1.0));
    table[0].SetRotate(GfRotation(GfVec3d(0, 0, 1), 20.0));
    table[0].SetTranslateOnly(GfVec3d(1.5, 0.75, -0.5));
    table[1].SetTranslate(GfVec3d(-0.25, 1.0, 0.5));
    table[2].SetScale(GfVec3d(2.0, 2.0, 2.0));
    table[2].SetTranslateOnly(GfVec3d(0.5, 0.0, 0.0));
    table[3].SetTranslate(GfVec3d(0.0, -0.5, 0.25));
    table[4].SetRotate(GfRotation(GfVec3d(1, 0, 0), -15.0));
    table[5].SetTranslate(GfVec3d(0.125, 0.25, 0.0));
    RigExecArray<rigExecStd::Mat4r> tableArray(table.size());
    for (size_t k = 0; k < table.size(); ++k)
        tableArray[k] = ToStd(table[k]);
    const std::vector<float> weights = {0.5f, 1.0f, 0.25f},
                             baseWeights = {0.75f};
    const auto weightArray = ToArray(weights);
    const auto baseArray = ToArray(baseWeights);
    GfMatrix4d carry(1.0);
    carry.SetRotate(GfRotation(GfVec3d(0, 1, 0), 30.0));
    carry.SetTranslateOnly(GfVec3d(0.0, 2.0, 1.0));
    const rigExecStd::Mat4r carryStd = ToStd(carry);
    const auto expectedFor = [&](bool posedPoints, bool posedDelta,
                                 const GfMatrix4d *carried) {
        std::vector<GfVec3f> r = rest, posed;
        PoseWireDriversReal(table, 2, 2, 1, weights, baseWeights, posedPoints,
                            posedDelta, carried, &r, &posed);
        const std::vector<RrVec3f> rcPoints = RigExecTestRr(r);
        const RigExecNurbsCurve rc{&rcPoints, payload.order, &payload.knots};
        const std::vector<RrVec3f> pcPoints = RigExecTestRr(posed);
        const RigExecNurbsCurve pc{&pcPoints, payload.order, &payload.knots};
        std::vector<GfVec3f> expected = grid.points;
        CHECK(RigExecApplyWire(&expected, rc, pc, bind.data(), bind.size(),
                               payload.dropoffDistance, 0, expected.size()));
        return expected;
    };
    Node driven(Wire(),
                {&WirePoints(), &WireRestCurve(), &WireBindCoords(),
                 &WireDrivers(), &WireDriverWeights(), &WireBaseWeights(),
                 &WirePosedPoints(), &WirePosedDelta()},
                WireOut(), &payload);
    Node carriedNode(Wire(),
                     {&WirePoints(), &WireRestCurve(), &WireBindCoords(),
                      &WireDrivers(), &WireDriverWeights(), &WireBaseWeights(),
                      &WirePosedPoints(), &WirePosedDelta(), &WireCarry()},
                     WireOut(), &payload);
    Points actual;
    std::string error;
    for (const uint8_t posedPoints : {uint8_t(0), uint8_t(1)})
        for (const uint8_t posedDelta : {uint8_t(0), uint8_t(1)}) {
            CHECK(driven.Run({&in, &restArray, &bindArray, &tableArray,
                              &weightArray, &baseArray, &posedPoints,
                              &posedDelta},
                             &actual, &error));
            CHECK(SameBits(expectedFor(posedPoints, posedDelta, nullptr),
                           actual));
            CHECK(carriedNode.Run({&in, &restArray, &bindArray, &tableArray,
                                   &weightArray, &baseArray, &posedPoints,
                                   &posedDelta, &carryStd},
                                  &actual, &error));
            CHECK(SameBits(expectedFor(posedPoints, posedDelta,
                                       posedPoints ? &carry : nullptr),
                           actual));
        }
    // A table shorter than its drivers, spaces and bases fails the frame.
    const RigExecArray<rigExecStd::Mat4r> shortTable(tableArray.Data(), 4);
    const uint8_t no = 0;
    CHECK(!driven.Run({&in, &restArray, &bindArray, &shortTable, &weightArray,
                       &baseArray, &no, &no},
                      &actual, &error));
    CHECK(Contains(error, "short"));

    // A curve-driven wire: enabled, a default weight and packets.
    std::vector<GfVec3f> posed = rest;
    for (size_t i = 0; i < posed.size(); ++i)
        posed[i] += GfVec3f(0.25f * float(i), -0.5f, 0.125f * float(i % 3));
    const Points posedArray = ToStd(posed);
    const std::vector<RrVec3f> posedCurvePoints = RigExecTestRr(posed);
    const RigExecNurbsCurve posedCurve{&posedCurvePoints, payload.order,
                                       &payload.knots};
    WirePayload plain = payload;
    plain.drivers = plain.spaces = plain.bases = 0;
    std::vector<GfVec3f> moved = grid.points;
    CHECK(RigExecApplyWire(&moved, restCurve, posedCurve, bind.data(),
                           bind.size(), plain.dropoffDistance, 0, count));
    const auto blended = [&](const std::vector<float> &envelope) {
        std::vector<GfVec3f> expected = moved;
        Blend(grid.points, envelope, &expected);
        return expected;
    };
    const uint8_t on = 1, off = 0;
    Node switched(Wire(),
                  {&WirePoints(), &WireRestCurve(), &WireCurve(),
                   &WireBindCoords(), &WireEnabled()},
                  WireOut(), &plain);
    CHECK(switched.Run({&in, &restArray, &posedArray, &bindArray, &on}, &actual,
                       &error) &&
          SameBits(moved, actual));
    CHECK(switched.Run({&in, &restArray, &posedArray, &bindArray, &off},
                       &actual, &error) &&
          SameBits(grid.points, actual));
    Node uniform(Wire(),
                 {&WirePoints(), &WireRestCurve(), &WireCurve(),
                  &WireBindCoords(), &WireDefaultWeight()},
                 WireOut(), &plain);
    const float half = 0.5f, over = 1.5f;
    CHECK(uniform.Run({&in, &restArray, &posedArray, &bindArray, &half},
                      &actual, &error) &&
          SameBits(blended(std::vector<float>(count, 0.5f)), actual));
    CHECK(!uniform.Run({&in, &restArray, &posedArray, &bindArray, &over},
                       &actual, &error));
    // A sparse walk weighs only the points it names, through the basis.
    std::vector<int32_t> indices;
    std::vector<float> sparseWeights;
    for (int32_t i = 2; i < 60; i += 3) {
        indices.push_back(i);
        sparseWeights.push_back(float(i % 7) / 6.0f);
    }
    rigExecRig::PointWeights packet;
    packet.valid = 1;
    packet.representation = uint32_t(rigExecRig::WeightRepresentation::Sparse);
    packet.indices = ToArray(indices);
    packet.values = ToArray(sparseWeights);
    const std::vector<int> basisIndices(indices.begin(), indices.end());
    RigExecWireBasis basis;
    CHECK(RigExecBuildWireBasis(bind.data(), bind.size(), count, basisIndices,
                                plain.order, plain.knots, rest.size(),
                                plain.dropoffDistance, &basis));
    std::vector<GfVec3f> walked = grid.points;
    CHECK(RigExecApplyWireBasis(&walked, basis, basisIndices, sparseWeights,
                                rest, posed));
    Node packed(Wire(),
                {&WirePoints(), &WireRestCurve(), &WireCurve(),
                 &WireBindCoords(), &WirePacket(), &WireWritten()},
                WireOut(), &plain);
    const auto written = ToArray(std::vector<int32_t>{0, 70});
    CHECK(packed.Run(
              {&in, &restArray, &posedArray, &bindArray, &packet, &written},
              &actual, &error) &&
          SameBits(walked, actual));
    const auto short_ = ToArray(std::vector<int32_t>{0, 10, 20, 70});
    CHECK(!packed.Run(
        {&in, &restArray, &posedArray, &bindArray, &packet, &short_}, &actual,
        &error));
    CHECK(Contains(error, "does not write"));
    packet.representation =
        uint32_t(rigExecRig::WeightRepresentation::Constant);
    packet.indices = RigExecArray<int32_t>();
    packet.values = RigExecArray<float>();
    packet.defaultWeight = 0.35f;
    Node constant(Wire(),
                  {&WirePoints(), &WireRestCurve(), &WireCurve(),
                   &WireBindCoords(), &WirePacket()},
                  WireOut(), &plain);
    CHECK(constant.Run({&in, &restArray, &posedArray, &bindArray, &packet},
                       &actual, &error) &&
          SameBits(blended(std::vector<float>(count, 0.35f)), actual));
}

void
TestRibbon()
{
    using namespace rigExecOps;
    Grid grid(8, 29);
    std::vector<GfVec3f> restCurve, posedCurve;
    for (int i = 0; i < 6; ++i) {
        restCurve.emplace_back(1.4f * i, 0.5f * i, 0.3f * (i % 2));
        posedCurve.emplace_back(1.3f * i, 0.5f * i + 0.2f * i * i,
                                0.4f * i - 0.3f * (i % 2));
    }
    const RigExecGfCurveFrameSamples rest = RigExecSampleCurveRMF(restCurve, 9);
    const RigExecGfCurveFrameSamples posed =
        RigExecSampleCurveRMF(posedCurve, 9);
    const auto landmarks = [](const RigExecGfCurveFrameSamples &f, size_t k) {
        const GfVec3f p[4] = {f.positions[k], f.tangents[k], f.normals[k],
                              f.binormals[k]};
        rigExecRig::PointLandmarks l;
        for (int j = 0; j < 4; ++j)
            l[j] = rigExecStd::Vec3r(p[j][0], p[j][1], p[j][2]);
        return l;
    };
    rigExecRig::PointFrameArray frames;
    frames.frames = RigExecArray<rigExecRig::PointFrame>(rest.GetSize());
    frames.rests = RigExecArray<rigExecRig::PointLandmarks>(rest.GetSize());
    for (size_t k = 0; k < rest.GetSize(); ++k) {
        frames.rests[k] = landmarks(rest, k);
        frames.frames[k].points = landmarks(posed, k);
    }
    std::vector<GfVec2f> bind(grid.points.size());
    RigExecArray<rigExecStd::Vec2f> bindArray(bind.size());
    for (size_t i = 0; i < bind.size(); ++i) {
        // Past both ends too: u clamps to [0, 1].
        bind[i] = GfVec2f(-0.1f + 1.2f * float(i) / float(bind.size()), 0.0f);
        bindArray[i] = rigExecStd::Vec2f(bind[i][0], bind[i][1]);
    }
    std::vector<float> envelope(grid.points.size());
    for (size_t i = 0; i < envelope.size(); ++i)
        envelope[i] = i % 5 == 0 ? 1.0f : 0.07f * (i % 15);
    const auto envelopeArray = ToArray(envelope);
    const Points in = ToStd(grid.points);

    Node node(Ribbon(),
              {&RibbonPoints(), &RibbonBindCoords(), &RibbonFrames(),
               &RibbonEnvelope()},
              RibbonOut());
    std::vector<GfVec3f> expected = grid.points;
    RigExecApplyRibbonTransport(&expected, bind, rest, posed);
    Blend(grid.points, envelope, &expected);
    Points actual;
    CHECK(node.Run({&in, &bindArray, &frames, &envelopeArray}, &actual));
    CHECK(SameBits(expected, actual));

    // One sample, or binds of another length, are refused.
    rigExecRig::PointFrameArray one;
    one.frames = RigExecArray<rigExecRig::PointFrame>(1);
    one.rests = RigExecArray<rigExecRig::PointLandmarks>(1);
    const RigExecArray<rigExecStd::Vec2f> shortBind(2);
    std::string error;
    CHECK(!node.Run({&in, &bindArray, &one, &envelopeArray}, &actual, &error));
    CHECK(error.find("two frame samples") != std::string::npos);
    CHECK(
        !node.Run({&in, &shortBind, &frames, &envelopeArray}, &actual, &error));
    CHECK(error.find("bind") != std::string::npos);

    // Guide points are the posed frame origins, narrowed as the native path
    // narrows them.
    Node guides(
        GuidePoints(),
        {&GuidePointsPoints(), &GuidePointsFrames(), &GuidePointsEnvelope()},
        GuidePointsOut());
    const Points guideIn =
        ToStd(std::vector<GfVec3f>(rest.GetSize(), GfVec3f(0.5f, -1.0f, 2.0f)));
    std::vector<float> guideEnvelope(rest.GetSize());
    for (size_t k = 0; k < guideEnvelope.size(); ++k)
        guideEnvelope[k] = 0.125f * float(k);
    std::vector<GfVec3f> guideExpected(rest.GetSize());
    std::vector<GfVec3f> guideStart(rest.GetSize(), GfVec3f(0.5f, -1.0f, 2.0f));
    for (size_t k = 0; k < guideExpected.size(); ++k) {
        const rigExecStd::Vec3r &o = frames.frames[k].points[0];
        guideExpected[k] = GfVec3f(GfVec3d(o[0], o[1], o[2]));
    }
    Blend(guideStart, guideEnvelope, &guideExpected);
    const auto guideEnvelopeArray = ToArray(guideEnvelope);
    CHECK(guides.Run({&guideIn, &frames, &guideEnvelopeArray}, &actual));
    CHECK(SameBits(guideExpected, actual));
    CHECK(!guides.Run({&in, &frames, &envelopeArray}, &actual, &error));
    CHECK(error.find("one frame per point") != std::string::npos);
}

bool
SameBits(const GfMatrix4d &expected, const rigExecStd::Mat4r &actual)
{
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            const double value = actual._mtx[r][c];
            if (std::memcmp(&expected[r][c], &value, sizeof(double)) != 0)
                return false;
        }
    return true;
}

bool
SameBits(const rigExecStd::Mat4r &expected, const rigExecStd::Mat4r &actual)
{
    return std::memcmp(&expected._mtx[0][0], &actual._mtx[0][0],
                       sizeof(expected._mtx)) == 0;
}

bool
SameBits(const rigExecStd::Mat4d &expected, const rigExecStd::Mat4d &actual)
{
    return std::memcmp(&expected._mtx[0][0], &actual._mtx[0][0],
                       sizeof(expected._mtx)) == 0;
}

bool
SameBits(const GfMatrix4d &expected, const rigExecStd::Mat4d &actual)
{
    return SameBits(ToStdD(expected), actual);
}

bool
SameBits(const rigExecStd::Mat4r &expected, const rigExecStd::Mat4d &actual)
{
    return SameBits(rigExec::RigExecConvertMat4<rigExecStd::Mat4d>(expected),
                    actual);
}

void
TestSurfaceProjector()
{
    using namespace rigExecOps;
    using rigExecStd::Mat4r;
    using rigExecStd::Vec3r;
    const Grid grid(9, 41, true);
    std::vector<GfVec3f> posed = grid.points;
    const GfMatrix4d move =
        GfMatrix4d().SetRotate(GfRotation(GfVec3d(0.3, 1.0, 0.2), 25.0)) *
        GfMatrix4d().SetTranslate(GfVec3d(0.5, -1.0, 2.0));
    for (size_t i = 0; i < posed.size(); ++i)
        posed[i] = GfVec3f(move.Transform(GfVec3d(posed[i])) +
                           GfVec3d(0.0, 0.0, 0.05 * double(i % 3)));
    const Points base = ToStd(grid.points), posedArray = ToStd(posed);
    const std::vector<rigExecStd::Vec3f> basePoints(base.begin(), base.end()),
        posedPoints(posedArray.begin(), posedArray.end());
    const auto counts = ToArray(grid.counts);
    const auto indices = ToArray(grid.indices);
    const GfMatrix4d offset =
        GfMatrix4d().SetScale(GfVec3d(1.5, 0.75, 1.0)) *
        GfMatrix4d().SetTranslate(GfVec3d(0.25, 0.0, -0.5));
    // The source looks down -Z at the grid.
    const GfMatrix4d down =
        GfMatrix4d().SetRotate(GfRotation(GfVec3d(1, 0, 0), 180.0));
    const GfMatrix4d sourceBase =
        down * GfMatrix4d().SetTranslate(GfVec3d(4.0, 4.0, 5.0));
    const GfMatrix4d sourceFinal =
        down * GfMatrix4d().SetRotate(GfRotation(GfVec3d(0, 0, 1), 15.0)) *
        GfMatrix4d().SetTranslate(GfVec3d(4.5, 4.0, 5.5));
    const GfMatrix4d spaceBase = GfMatrix4d(1.0);
    const GfMatrix4d spaceFinal =
        GfMatrix4d().SetTranslate(GfVec3d(0.0, 0.5, 0.25));
    const GfMatrix4d rigSpace = GfMatrix4d().SetScale(1.25);
    const GfMatrix4d worldToMesh =
        GfMatrix4d().SetTranslate(GfVec3d(-0.5, 0.0, 0.0));
    const Mat4r sourceBaseArray = ToStd(sourceBase),
                sourceFinalArray = ToStd(sourceFinal),
                spaceBaseArray = ToStd(spaceBase),
                spaceFinalArray = ToStd(spaceFinal),
                rigSpaceArray = ToStd(rigSpace),
                worldToMeshArray = ToStd(worldToMesh);
    for (const bool reproject : {false, true})
        for (const bool named : {false, true}) {
            SurfaceProjectorPayload payload;
            payload.rayOrigin = rigExecStd::Vec3r(4.0, 4.0, 5.0);
            payload.rayDirection = rigExecStd::Vec3r(0.0, 0.0, -1.0);
            payload.rayUp = rigExecStd::Vec3r(0.0, 1.0, 0.0);
            payload.shaderOffset = ToStdD(offset);
            payload.reproject = reproject;
            payload.sourceSpaceNamed = named;
            payload.spaceNamed = named;
            RigExecSurfaceProjectorInputs<Mat4r, Vec3r> in;
            in.rayOrigin = Vec3r(4.0, 4.0, 5.0);
            in.rayDirection = Vec3r(0.0, 0.0, -1.0);
            in.rayUp = Vec3r(0.0, 1.0, 0.0);
            in.shaderOffset = ToStd(offset);
            in.reproject = reproject;
            in.hasSource = true;
            in.sourceBase = sourceBaseArray;
            in.sourceFinal = sourceFinalArray;
            in.sourceSpaceNamed = named;
            in.hasSourceSpace = named;
            in.sourceSpaceBase = named ? spaceBaseArray : Mat4r(1.0);
            in.sourceSpaceFinal = named ? spaceFinalArray : Mat4r(1.0);
            in.spaceNamed = named;
            in.hasSpace = named;
            in.spaceFinal = named ? rigSpaceArray : Mat4r(1.0);
            in.worldToMesh = worldToMeshArray;
            Mat4r expected;
            std::vector<std::string> diagnostics;
            CHECK(RigExecSolveSurfaceProjectorT(in, basePoints, posedPoints,
                                                grid.counts, grid.indices, "",
                                                &expected, &diagnostics));
            Node node(
                SurfaceProjector(),
                {&SurfaceProjectorBasePoints(), &SurfaceProjectorPoints(),
                 &SurfaceProjectorCounts(), &SurfaceProjectorIndices(),
                 &SurfaceProjectorSourceBase(), &SurfaceProjectorSourceFinal(),
                 &SurfaceProjectorSourceSpaceBase(),
                 &SurfaceProjectorSourceSpaceFinal(),
                 &SurfaceProjectorSpaceFinal(), &SurfaceProjectorWorldToMesh()},
                SurfaceProjectorOut(), &payload);
            rigExecStd::Mat4d actual(0.0);
            CHECK(
                node.Run({&base, &posedArray, &counts, &indices,
                          &sourceBaseArray, &sourceFinalArray, &spaceBaseArray,
                          &spaceFinalArray, &rigSpaceArray, &worldToMeshArray},
                         &actual));
            CHECK(SameBits(expected, actual));
        }
    {
        SurfaceProjectorPayload steady;
        steady.rayOrigin = rigExecStd::Vec3r(4.0, 4.0, 5.0);
        steady.rayDirection = rigExecStd::Vec3r(0.0, 0.0, -1.0);
        steady.rayUp = rigExecStd::Vec3r(0.0, 1.0, 0.0);
        steady.shaderOffset = ToStdD(offset);
        steady.reproject = true;
        Mat4r sourceMoving = sourceFinalArray;
        std::string steadyError;
        CHECK(
            opAllocationCount::SteadyFrameAllocations(
                SurfaceProjector(), &steady,
                {&SurfaceProjectorBasePoints(), &SurfaceProjectorPoints(),
                 &SurfaceProjectorCounts(), &SurfaceProjectorIndices(),
                 &SurfaceProjectorSourceBase(), &SurfaceProjectorSourceFinal(),
                 &SurfaceProjectorWorldToMesh()},
                {&base, &posedArray, &counts, &indices, &sourceBaseArray,
                 &sourceFinalArray, &worldToMeshArray},
                SurfaceProjectorOut(), 5,
                [&](int frame) {
                    sourceMoving =
                        ToStd(sourceFinal * GfMatrix4d().SetTranslate(GfVec3d(
                                                0.05 * frame, 0.0, 0.0)));
                    return &sourceMoving;
                },
                &steadyError) == 0);
    }
    // Unfed source, spaces and worldToMesh are identity and unresolved.
    SurfaceProjectorPayload payload;
    payload.rayOrigin = rigExecStd::Vec3r(3.0, 5.0, 4.0);
    payload.rayDirection = rigExecStd::Vec3r(0.0, 0.0, -1.0);
    RigExecSurfaceProjectorInputs<Mat4r, Vec3r> in;
    in.rayOrigin = Vec3r(3.0, 5.0, 4.0);
    in.rayDirection = Vec3r(0.0, 0.0, -1.0);
    in.rayUp = Vec3r(0.0, 1.0, 0.0);
    in.shaderOffset = Mat4r(1.0);
    in.sourceBase = in.sourceFinal = in.sourceSpaceBase = in.sourceSpaceFinal =
        in.spaceFinal = in.worldToMesh = Mat4r(1.0);
    Mat4r expected;
    std::vector<std::string> diagnostics;
    CHECK(RigExecSolveSurfaceProjectorT(in, basePoints, posedPoints,
                                        grid.counts, grid.indices, "",
                                        &expected, &diagnostics));
    Node bare(SurfaceProjector(),
              {&SurfaceProjectorBasePoints(), &SurfaceProjectorPoints(),
               &SurfaceProjectorCounts(), &SurfaceProjectorIndices()},
              SurfaceProjectorOut(), &payload);
    rigExecStd::Mat4d actual(0.0);
    CHECK(bare.Run({&base, &posedArray, &counts, &indices}, &actual));
    CHECK(SameBits(expected, actual));
    // A ray that misses the surface measures no frame: the output is the
    // shaderOffset, in material and reproject mode alike.
    payload.rayOrigin = rigExecStd::Vec3r(40.0, 40.0, 5.0);
    payload.shaderOffset = ToStdD(offset);
    const std::vector<const RigExecPortHandle *> missInputs = {
        &SurfaceProjectorBasePoints(), &SurfaceProjectorPoints(),
        &SurfaceProjectorCounts(), &SurfaceProjectorIndices()};
    const std::vector<const void *> missValues = {&base, &posedArray, &counts,
                                                  &indices};
    for (const bool reproject : {false, true}) {
        payload.reproject = reproject;
        Node miss(SurfaceProjector(), missInputs, SurfaceProjectorOut(),
                  &payload);
        actual = rigExecStd::Mat4d(0.0);
        CHECK(miss.Run(missValues, &actual));
        CHECK(SameBits(ToStdD(offset), actual));
    }
    payload.reproject = false;
    std::string error;
    // A ray with no direction cannot be cast: the evaluation stops.
    payload.rayDirection = rigExecStd::Vec3r(0.0, 0.0, 0.0);
    Node noDirection(SurfaceProjector(), missInputs, SurfaceProjectorOut(),
                     &payload);
    CHECK(!noDirection.Run(missValues, &actual, &error));
    CHECK(Contains(error, "(rig:SurfaceProjector) failed: SurfaceProjector: "
                          "ray "));
    CHECK(Contains(error, "is not finite or has no direction"));
    payload.rayDirection = rigExecStd::Vec3r(0.0, 0.0, -1.0);
    // A face corner past the surface's points stops the evaluation.
    std::vector<int> pastEnd = grid.indices;
    pastEnd[0] = int(grid.points.size());
    const auto badIndices = ToArray(pastEnd);
    Node badTopology(SurfaceProjector(), missInputs, SurfaceProjectorOut(),
                     &payload);
    error.clear();
    CHECK(!badTopology.Run({&base, &posedArray, &counts, &badIndices}, &actual,
                           &error));
    CHECK(Contains(error, "surface has no usable points or topology"));
    // Half a source fails compile.
    Node half(SurfaceProjector(),
              {&SurfaceProjectorBasePoints(), &SurfaceProjectorPoints(),
               &SurfaceProjectorCounts(), &SurfaceProjectorIndices(),
               &SurfaceProjectorSourceBase()},
              SurfaceProjectorOut(), &payload);
    error.clear();
    CHECK(!half.Run({&base, &posedArray, &counts, &indices, &sourceBaseArray},
                    &actual, &error));
    CHECK(Contains(error, "(rig:SurfaceProjector) is invalid: "
                          "SurfaceProjector: a source or source space needs "
                          "its base and final"));
}

void
TestShaderDials()
{
    using namespace rigExecOps;
    Node node(ShaderDials(), {&ShaderDialsDials()}, ShaderDialsOut());
    for (const size_t count : {size_t(0), size_t(5), size_t(16), size_t(20)}) {
        std::vector<double> dials(count);
        for (size_t i = 0; i < count; ++i)
            dials[i] = i == 3 ? std::nan("") : 0.37 * double(i) - 1.0;
        const auto array = ToArray(dials);
        rigExecStd::Mat4d actual(1.0);
        CHECK(node.Run({&array}, &actual));
        CHECK(SameBits(RigExecPackShaderDialsT<rigExecStd::Mat4d>(dials),
                       actual));
    }
}

const std::array<GfVec3d, 4> kIdentityLandmarks = {
    GfVec3d(0, 0, 0), GfVec3d(1, 0, 0), GfVec3d(0, 1, 0), GfVec3d(0, 0, 1)};

/// A frame carried by translate, rotate (degrees about an axis) and scale.
RigExecPointFrame
MakeFrame(const GfVec3d &t, const GfVec3d &axis, double degrees,
          const GfVec3d &scale)
{
    GfMatrix4d s(1.0), r(1.0), m;
    s.SetScale(scale);
    r.SetRotate(GfRotation(axis, degrees));
    m = s * r;
    m.SetTranslateOnly(t);
    return RigExecMatrixToPoints(kIdentityLandmarks, m);
}

rigExecRig::PointFrame
ToRig(const RigExecPointFrame &f)
{
    const RrPointFrame real = RigExecToRr(f);
    rigExecRig::PointFrame out;
    out.points = real.points;
    out.flags = real.flags;
    return out;
}

rigExecStd::Vec3r
ToRig(const GfVec3d &v)
{
    return rigExecStd::Vec3r(v[0], v[1], v[2]);
}

rigExecStd::Mat4r
ToRig(const GfMatrix4d &m)
{
    return ToStd(m);
}

bool
SameBits(const RigExecPointFrame &expected, const rigExecRig::PointFrame &a)
{
    RrPointFrame real;
    real.points = a.points;
    real.flags = a.flags;
    const RigExecPointFrame wide = RigExecToGf(real);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j) {
            const double e = expected.points[i][j], v = wide.points[i][j];
            if (std::memcmp(&e, &v, sizeof(double)) != 0)
                return false;
        }
    return expected.flags == a.flags;
}

void
TestMoverTransform()
{
    using namespace rigExecOps;
    GfMatrix4d transform(1.0);
    transform.SetRotate(GfRotation(GfVec3d(0.2, 1, 0.4), 35.0));
    transform.SetTranslateOnly(GfVec3d(1.5, -0.5, 2));
    const GfMatrix4d space =
        GfMatrix4d(1.0).SetScale(GfVec3d(1.3, 0.7, 2.0)) *
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(1, 0, 0.3), -20.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(0.25, 1, -3));
    const GfMatrix4d unscaledSpace =
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 1, 0), 15.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(-1, 0, 0.5));
    const GfMatrix4d reference =
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 0, 1), 10.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(0.5, 0.5, 0));
    const GfMatrix4d referenceSpace =
        GfMatrix4d(1.0).SetScale(GfVec3d(1.1, 1.1, 0.9)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(0, -2, 1));
    const GfMatrix4d carry =
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 1, 1), 50.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(4, 0, -1));
    struct Case {
        const GfMatrix4d *space, *reference, *referenceSpace, *carry;
        bool posed;
    };
    const Case cases[] = {
        {nullptr, nullptr, nullptr, nullptr, false},
        {nullptr, nullptr, nullptr, nullptr, true},
        {&space, nullptr, nullptr, nullptr, false},
        {&space, nullptr, nullptr, nullptr, true},
        {&unscaledSpace, nullptr, nullptr, nullptr, true},
        {&space, nullptr, nullptr, &carry, true},
        {&space, nullptr, nullptr, &carry, false},
        {nullptr, &reference, nullptr, nullptr, true},
        {&space, &reference, nullptr, nullptr, true},
        {&space, &reference, &referenceSpace, nullptr, true},
        {&space, &reference, &referenceSpace, &carry, true},
    };
    for (const Case &c : cases) {
        MoverTransformPayload payload;
        payload.posedPoints = c.posed;
        std::vector<const RigExecPortHandle *> ports = {
            &MoverTransformTransform()};
        std::vector<rigExecStd::Mat4r> values = {ToStd(transform)};
        const auto feed = [&](const GfMatrix4d *m,
                              const RigExecPortHandle &port) {
            if (m) {
                ports.push_back(&port);
                values.push_back(ToStd(*m));
            }
        };
        feed(c.space, MoverTransformSpace());
        feed(c.reference, MoverTransformReference());
        feed(c.referenceSpace, MoverTransformReferenceSpace());
        feed(c.carry, MoverTransformCarry());
        std::vector<const void *> bound;
        for (const auto &value : values)
            bound.push_back(&value);
        Node node(MoverTransform(), ports, MoverTransformOut(), &payload);
        rigExecStd::Mat4d actual;
        std::string error;
        CHECK(node.Run(bound, &actual, &error));
        const GfMatrix4d expected =
            MatrixInPointFrameReal(transform, c.space, c.reference,
                                   c.referenceSpace, c.posed, c.carry);
        if (!SameBits(expected, actual)) {
            std::printf("mover transform case %zu differs: %s\n",
                        size_t(&c - cases), error.c_str());
            CHECK(false);
        }
    }

    // Unposed points, no space: the transform unchanged; a still space with
    // no carry and no scale: the offset alone.
    const GfMatrix4d *none = nullptr;
    CHECK(RigExecMatrixInPointFrameT<GfVec3d>(transform, none, none, none, true,
                                              none) == transform);
    CHECK(RigExecMatrixInPointFrameT<GfVec3d>(transform, &unscaledSpace, none,
                                              none, true, none) ==
          RigExecMeasureInSpaceT(transform, unscaledSpace));

    // A reference space with no space to measure is a compile error.
    MoverTransformPayload payload;
    Node orphan(MoverTransform(),
                {&MoverTransformTransform(), &MoverTransformReference(),
                 &MoverTransformReferenceSpace()},
                MoverTransformOut(), &payload);
    const auto m = ToStd(transform);
    rigExecStd::Mat4d actual;
    std::string error;
    CHECK(!orphan.Run({&m, &m, &m}, &actual, &error));
    CHECK(error.find("a reference space needs Space and Reference") !=
          std::string::npos);
}

void
TestConstraints()
{
    using namespace rigExecOps;
    const RigExecPointFrame input =
        MakeFrame(GfVec3d(0.5, -1.0, 2.0), GfVec3d(0.2, 1.0, -0.4), 37.0,
                  GfVec3d(1.0, 1.3, 0.8));
    std::vector<RigExecConstraintSource> gfSources(3);
    gfSources[0].frame = MakeFrame(GfVec3d(3, 1, -2), GfVec3d(1, 0.3, 0), 120.0,
                                   GfVec3d(2.0, 0.5, 1.0));
    gfSources[1].frame = MakeFrame(GfVec3d(-1, 4, 0.5), GfVec3d(0, 0.4, 1),
                                   -75.0, GfVec3d(0.7, 0.7, 1.9));
    gfSources[2].frame = MakeFrame(GfVec3d(2, 2, 2), GfVec3d(1, 1, 1), 170.0,
                                   GfVec3d(1.1, 1.0, 0.9));
    const double sourceWeights[3] = {0.5, 1.25, 0.0};
    rigExecRig::PointFrameArray sources;
    sources.frames = RigExecArray<rigExecRig::PointFrame>(3);
    sources.rests = RigExecArray<rigExecRig::PointLandmarks>(3);
    std::vector<RigExecReal> weightValues(3);
    for (size_t i = 0; i < 3; ++i) {
        gfSources[i].normalizedWeight = sourceWeights[i];
        sources.frames[i] = ToRig(gfSources[i].frame);
        weightValues[i] = sourceWeights[i];
    }
    const auto weights = ToArray(weightValues);
    const rigExecRig::PointFrame in = ToRig(input);
    const RigExecReal weight = 0.6, full = 1.0;
    GfMatrix4d carry(1.0);
    carry.SetRotate(GfRotation(GfVec3d(0.3, 0.1, 1.0), 64.0));
    carry.SetTranslateOnly(GfVec3d(4.0, -2.0, 1.0));
    const rigExecStd::Mat4r carryArray = ToRig(carry);
    rigExecRig::PointFrame actual;

    // Position, partial mask, at a partial and at full weight.
    ConstraintPayload position;
    const rigExecStd::Vec3r positionOffset(0.25, 0.0, -0.5);
    const auto positionAffect = ToArray(std::vector<uint8_t>{1, 0, 1});
    RigExecPositionConstraintParams positionParams;
    positionParams.offset = GfVec3d(0.25, 0.0, -0.5);
    positionParams.affect = {true, false, true};
    Node positionNode(PositionConstraint(),
                      {&PositionConstraintIn(), &PositionConstraintSources(),
                       &PositionConstraintSourceWeights(),
                       &PositionConstraintWeight(), &PositionConstraintOffset(),
                       &PositionConstraintAffect()},
                      PositionConstraintOut(), &position);
    for (const RigExecReal *w : {&weight, &full}) {
        positionParams.weight = *w;
        CHECK(positionNode.Run(
            {&in, &sources, &weights, w, &positionOffset, &positionAffect},
            &actual));
        CHECK(SameBits(
            RigExecApplyPositionConstraint(input, gfSources, positionParams),
            actual));
    }

    // Rotation, ZXY with a partial mask, bare and carried by a space.
    ConstraintPayload rotation;
    const rigExecStd::Vec3r rotationOffset(10.0, -5.0, 0.0);
    const auto rotationAffect = ToArray(std::vector<uint8_t>{1, 1, 0});
    rotation.rotationOrder = ConstraintEulerOrder::ZXY;
    RigExecRotationConstraintParams rotationParams;
    rotationParams.offsetDegrees = GfVec3d(10.0, -5.0, 0.0);
    rotationParams.affect = {true, true, false};
    rotationParams.rotationOrder = RigExecEulerOrder::ZXY;
    rotationParams.weight = weight;
    Node rotationNode(RotationConstraint(),
                      {&RotationConstraintIn(), &RotationConstraintSources(),
                       &RotationConstraintSourceWeights(),
                       &RotationConstraintWeight(), &RotationConstraintOffset(),
                       &RotationConstraintAffect()},
                      RotationConstraintOut(), &rotation);
    CHECK(rotationNode.Run(
        {&in, &sources, &weights, &weight, &rotationOffset, &rotationAffect},
        &actual));
    CHECK(SameBits(
        RigExecApplyRotationConstraint(input, gfSources, rotationParams),
        actual));
    Node rotationSpaceNode(
        RotationConstraint(),
        {&RotationConstraintIn(), &RotationConstraintSources(),
         &RotationConstraintSourceWeights(), &RotationConstraintWeight(),
         &RotationConstraintSpace(), &RotationConstraintOffset(),
         &RotationConstraintAffect()},
        RotationConstraintOut(), &rotation);
    rotationParams.carry = &carry;
    CHECK(rotationSpaceNode.Run({&in, &sources, &weights, &weight, &carryArray,
                                 &rotationOffset, &rotationAffect},
                                &actual));
    CHECK(SameBits(
        RigExecApplyRotationConstraint(input, gfSources, rotationParams),
        actual));

    // Scale blending shear; unfed source weights weigh 1 each.
    ConstraintPayload scale;
    const rigExecStd::Vec3r scaleOffset(0.1, 0.0, -0.1);
    scale.blendShear = true;
    RigExecScaleConstraintParams scaleParams;
    scaleParams.offset = GfVec3d(0.1, 0.0, -0.1);
    scaleParams.blendShear = true;
    scaleParams.weight = weight;
    Node scaleNode(ScaleConstraint(),
                   {&ScaleConstraintIn(), &ScaleConstraintSources(),
                    &ScaleConstraintWeight(), &ScaleConstraintOffset()},
                   ScaleConstraintOut(), &scale);
    std::vector<RigExecConstraintSource> unweighted = gfSources;
    for (auto &source : unweighted)
        source.normalizedWeight = 1.0;
    CHECK(scaleNode.Run({&in, &sources, &weight, &scaleOffset}, &actual));
    CHECK(SameBits(RigExecApplyScaleConstraint(input, unweighted, scaleParams),
                   actual));

    // Parent with per-source offsets, scale axes and a space.
    ConstraintPayload parent;
    const auto scaleAxes = ToArray(std::vector<uint8_t>{1, 1, 1});
    const auto rotationAxes = ToArray(std::vector<uint8_t>{0, 1, 1});
    std::vector<rigExecStd::Vec3r> translationOffsets, rotationOffsets;
    parent.rotationOrder = ConstraintEulerOrder::YZX;
    parent.blendShear = true;
    RigExecParentConstraintParams parentParams;
    parentParams.scaleAxes = {true, true, true};
    parentParams.rotationAxes = {false, true, true};
    parentParams.rotationOrder = RigExecEulerOrder::YZX;
    parentParams.blendShear = true;
    parentParams.weight = weight;
    parentParams.carry = &carry;
    for (size_t i = 0; i < 3; ++i) {
        const GfVec3d t(0.5 * i, -0.25, 1.0), r(15.0 * i, 30.0, -10.0);
        gfSources[i].translationOffset = t;
        gfSources[i].rotationOffsetDegrees = r;
        translationOffsets.push_back(ToRig(t));
        rotationOffsets.push_back(ToRig(r));
    }
    const auto translationOffsetArray = ToArray(translationOffsets);
    const auto rotationOffsetArray = ToArray(rotationOffsets);
    Node parentNode(
        ParentConstraint(),
        {&ParentConstraintIn(), &ParentConstraintSources(),
         &ParentConstraintSourceWeights(), &ParentConstraintWeight(),
         &ParentConstraintSpace(), &ParentConstraintRotationAxes(),
         &ParentConstraintScaleAxes(), &ParentConstraintTranslationOffsets(),
         &ParentConstraintRotationOffsets()},
        ParentConstraintOut(), &parent);
    CHECK(parentNode.Run({&in, &sources, &weights, &weight, &carryArray,
                          &rotationAxes, &scaleAxes, &translationOffsetArray,
                          &rotationOffsetArray},
                         &actual));
    CHECK(SameBits(RigExecApplyParentConstraint(input, gfSources, parentParams),
                   actual));
    RigExecReal movingWeight = weight;
    std::string steadyError;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              ParentConstraint(), &parent,
              {&ParentConstraintIn(), &ParentConstraintSources(),
               &ParentConstraintSourceWeights(), &ParentConstraintWeight(),
               &ParentConstraintSpace(), &ParentConstraintRotationAxes(),
               &ParentConstraintScaleAxes(),
               &ParentConstraintTranslationOffsets(),
               &ParentConstraintRotationOffsets()},
              {&in, &sources, &weights, &weight, &carryArray, &rotationAxes,
               &scaleAxes, &translationOffsetArray, &rotationOffsetArray},
              ParentConstraintOut(), 3,
              [&](int frame) {
                  movingWeight = 0.2 + 0.1 * frame;
                  return &movingWeight;
              },
              &steadyError) == 0);

    // Aim with a world up, then without one taking the minimum swing.
    ConstraintPayload aim;
    const rigExecStd::Vec3r aimVector(0.0, 0.0, 1.0), upVector(1.0, 0.0, 0.0),
        aimOffset(0.0, 0.0, 12.0);
    RigExecAimConstraintParams aimParams;
    aimParams.localAimVector = GfVec3d(0.0, 0.0, 1.0);
    aimParams.localUpVector = GfVec3d(1.0, 0.0, 0.0);
    aimParams.rotationOffsetDegrees = GfVec3d(0.0, 0.0, 12.0);
    aimParams.weight = weight;
    const GfVec3d target(5.0, 3.0, -4.0), worldUp(0.0, 1.0, 0.2);
    const rigExecStd::Vec3r targetValue = ToRig(target);
    const rigExecStd::Vec3r worldUpValue = ToRig(worldUp);
    Node aimNode(AimConstraint(),
                 {&AimConstraintIn(), &AimConstraintTarget(),
                  &AimConstraintWeight(), &AimConstraintWorldUp(),
                  &AimConstraintAimVector(), &AimConstraintUpVector(),
                  &AimConstraintOffset()},
                 AimConstraintOut(), &aim);
    aimParams.worldUpDirection = worldUp;
    CHECK(aimNode.Run({&in, &targetValue, &weight, &worldUpValue, &aimVector,
                       &upVector, &aimOffset},
                      &actual));
    CHECK(
        SameBits(RigExecApplyAimConstraint(input, target, aimParams), actual));
    aim.preserveInputUp = false;
    Node aimSwingNode(AimConstraint(),
                      {&AimConstraintIn(), &AimConstraintTarget(),
                       &AimConstraintWeight(), &AimConstraintAimVector(),
                       &AimConstraintUpVector(), &AimConstraintOffset()},
                      AimConstraintOut(), &aim);
    aimParams.worldUpDirection.reset();
    aimParams.preserveInputUp = false;
    CHECK(aimSwingNode.Run(
        {&in, &targetValue, &weight, &aimVector, &upVector, &aimOffset},
        &actual));
    CHECK(
        SameBits(RigExecApplyAimConstraint(input, target, aimParams), actual));

    // A degenerate source gives what the native kernel gives.
    rigExecRig::PointFrameArray broken = sources;
    broken.frames[0].flags |= rigExecRig::kPointFrameDegenerate;
    std::vector<RigExecConstraintSource> brokenSources = gfSources;
    brokenSources[0].frame.flags |= RigExecPointFrameDegenerate;
    positionParams.weight = weight;
    CHECK(positionNode.Run(
        {&in, &broken, &weights, &weight, &positionOffset, &positionAffect},
        &actual));
    CHECK(SameBits(
        RigExecApplyPositionConstraint(input, brokenSources, positionParams),
        actual));

    // Weights of another length, or offsets, fail the evaluation that binds
    // them, before the node runs.
    const auto shortWeights = ToArray(std::vector<RigExecReal>{1.0});
    std::string error;
    CHECK(!positionNode.Run({&in, &sources, &shortWeights, &weight,
                             &positionOffset, &positionAffect},
                            &actual, &error));
    CHECK(Contains(error, "(rig:PositionConstraint) is invalid: "
                          "PositionConstraint: needs one source weight per "
                          "source"));
    translationOffsets.pop_back();
    const auto shortOffsets = ToArray(translationOffsets);
    Node shortParent(ParentConstraint(),
                     {&ParentConstraintIn(), &ParentConstraintSources(),
                      &ParentConstraintWeight(),
                      &ParentConstraintTranslationOffsets()},
                     ParentConstraintOut(), &parent);
    CHECK(!shortParent.Run({&in, &sources, &weight, &shortOffsets}, &actual,
                           &error));
    CHECK(Contains(error, "(rig:ParentConstraint) is invalid: "
                          "ParentConstraint: needs no offsets or one per "
                          "source"));
    const auto twoFlags = ToArray(std::vector<uint8_t>{1, 1});
    CHECK(!positionNode.Run(
        {&in, &sources, &weights, &weight, &positionOffset, &twoFlags}, &actual,
        &error));
    CHECK(Contains(error, "PositionConstraint: needs three affect flags"));
}

/// The native field for \p points under \p placement, divided by \p scale,
/// with the range policy applied; false when the policy refuses.
bool
NativeWeights(
    const std::vector<GfVec3f> &points, const GfMatrix4d &placement,
    const GfVec3f *scale, bool clamp,
    const std::function<void(const GfMatrix4d &, std::vector<float> *)> &field,
    std::vector<float> *out)
{
    RrMat4r worldToLocal =
        RigExecToRr(placement).RemoveScaleShear().GetInverse();
    if (scale) {
        RrMat4r divide(RigExecReal(1.0));
        divide.SetScale(RrVec3r(RigExecReal(1.0) / RigExecReal((*scale)[0]),
                                RigExecReal(1.0) / RigExecReal((*scale)[1]),
                                RigExecReal(1.0) / RigExecReal((*scale)[2])));
        worldToLocal = worldToLocal * divide;
    }
    field(RigExecToGf(worldToLocal), out);
    for (float &w : *out)
        if (!RigExecApplyWeightRangeKernel(clamp, &w))
            return false;
    return true;
}

bool
SameBits(const std::vector<float> &expected, const RigExecArray<float> &actual)
{
    return expected.size() == actual.Size() &&
           (expected.empty() ||
            std::memcmp(expected.data(), actual.Data(),
                        expected.size() * sizeof(float)) == 0);
}

void
TestWeightFields()
{
    using namespace rigExecOps;
    const Grid grid(9, 41);
    std::vector<GfVec3f> gfPoints = grid.points;
    for (GfVec3f &p : gfPoints)
        p -= GfVec3f(4.0f, 4.0f, 0.0f);
    const Points points = ToStd(gfPoints);
    GfMatrix4d placement(1.0);
    placement.SetScale(GfVec3d(1.7, 0.6, 2.2));
    GfMatrix4d turn(1.0);
    turn.SetRotate(GfRotation(GfVec3d(0.4, 1.0, -0.3), 52.0));
    turn.SetTranslateOnly(GfVec3d(0.5, -0.75, 0.3));
    placement = placement * turn;
    const rigExecStd::Mat4r placementStd = ToRig(placement);
    const std::vector<float> lut = {0.0f, 0.1f, 0.45f, 0.9f, 1.0f};
    RigExecFalloffParams params;
    params.falloffMin = 0.5f;
    params.falloffMax = 3.25f;
    params.invert = 0.25f;
    params.strength = 0.9f;
    params.curve = lut;
    const float fMin = params.falloffMin, fMax = params.falloffMax,
                invert = params.invert, strength = params.strength;
    RigExecArray<float> actual;
    std::vector<float> expected;
    std::string error;

    // Sphere: scaled, signed scales, payload falloff curve, clamped.
    WeightFieldPayload clamped;
    clamped.falloffCurve = lut;
    clamped.clamp = true;
    const GfVec3f scale(1.5f, 0.8f, 2.0f), positive(1.0f, 2.0f, 0.5f),
        negative(0.75f, 1.0f, 3.0f);
    const Vec3f scaleStd(1.5f, 0.8f, 2.0f), positiveStd(1.0f, 2.0f, 0.5f),
        negativeStd(0.75f, 1.0f, 3.0f);
    Node sphere(SphereWeight(),
                {&SphereWeightPoints(), &SphereWeightPlacement(),
                 &SphereWeightStrength(), &SphereWeightInvert(),
                 &SphereWeightFalloffMin(), &SphereWeightFalloffMax(),
                 &SphereWeightScale(), &SphereWeightPositiveScale(),
                 &SphereWeightNegativeScale()},
                SphereWeightOut(), &clamped);
    const auto sphereField = [&](const GfMatrix4d &m, std::vector<float> *w) {
        RigExecSphereWeightField(gfPoints, m, params, w, positive, negative);
    };
    CHECK(NativeWeights(gfPoints, placement, &scale, true, sphereField,
                        &expected));
    CHECK(sphere.Run({&points, &placementStd, &strength, &invert, &fMin, &fMax,
                      &scaleStd, &positiveStd, &negativeStd},
                     &actual));
    CHECK(SameBits(expected, actual));

    // Strict: a strength past 1 refuses; a bad scale refuses.
    WeightFieldPayload strict = clamped;
    strict.clamp = false;
    Node strictSphere(SphereWeight(),
                      {&SphereWeightPoints(), &SphereWeightPlacement(),
                       &SphereWeightStrength(), &SphereWeightFalloffMax(),
                       &SphereWeightScale()},
                      SphereWeightOut(), &strict);
    const float loud = 2.0f, unit = 1.0f, wide = 10.0f;
    const Vec3f badScale(1.0f, 0.0f, 1.0f);
    CHECK(!strictSphere.Run({&points, &placementStd, &loud, &wide, &scaleStd},
                            &actual, &error));
    CHECK(strictSphere.Run({&points, &placementStd, &unit, &wide, &scaleStd},
                           &actual, &error));
    CHECK(!strictSphere.Run({&points, &placementStd, &unit, &wide, &badScale},
                            &actual, &error));
    const rigExecStd::Mat4r flat = ToRig(GfMatrix4d(0.0));
    CHECK(!strictSphere.Run({&points, &flat, &unit, &wide, &scaleStd}, &actual,
                            &error));

    // Plane: bounded along Y, and unbounded along X with fed samples.
    WeightFieldPayload bounded = clamped;
    bounded.planeAxis = WeightFieldAxis::Y;
    bounded.planeBounded = true;
    Node plane(PlaneWeight(),
               {&PlaneWeightPoints(), &PlaneWeightPlacement(),
                &PlaneWeightStrength(), &PlaneWeightInvert(),
                &PlaneWeightFalloffMin(), &PlaneWeightFalloffMax(),
                &PlaneWeightExtentU(), &PlaneWeightExtentV()},
               PlaneWeightOut(), &bounded);
    const float extentU = 2.5f, extentV = 1.75f;
    const RigExecPlaneBounds bounds{extentU, extentV};
    CHECK(NativeWeights(
        gfPoints, placement, nullptr, true,
        [&](const GfMatrix4d &m, std::vector<float> *w) {
            RigExecPlaneWeightField(gfPoints, m, 1, params, w, &bounds);
        },
        &expected));
    CHECK(plane.Run({&points, &placementStd, &strength, &invert, &fMin, &fMax,
                     &extentU, &extentV},
                    &actual));
    CHECK(SameBits(expected, actual));
    const float zero = 0.0f;
    CHECK(!plane.Run({&points, &placementStd, &strength, &invert, &fMin, &fMax,
                      &zero, &extentV},
                     &actual, &error));

    WeightFieldPayload open;
    open.clamp = true;
    open.planeAxis = WeightFieldAxis::X;
    Node openPlane(PlaneWeight(),
                   {&PlaneWeightPoints(), &PlaneWeightPlacement(),
                    &PlaneWeightFalloffMin(), &PlaneWeightFalloffMax(),
                    &PlaneWeightFalloffSamples()},
                   PlaneWeightOut(), &open);
    const std::vector<float> fed = {1.0f, 0.2f, 0.0f};
    const auto fedArray = ToArray(fed);
    RigExecFalloffParams fedParams;
    fedParams.falloffMin = -1.0f;
    fedParams.falloffMax = 1.0f;
    fedParams.curve = fed;
    const float lo = -1.0f, hi = 1.0f;
    CHECK(NativeWeights(
        gfPoints, placement, nullptr, true,
        [&](const GfMatrix4d &m, std::vector<float> *w) {
            RigExecPlaneWeightField(gfPoints, m, 0, fedParams, w);
        },
        &expected));
    CHECK(
        openPlane.Run({&points, &placementStd, &lo, &hi, &fedArray}, &actual));
    CHECK(SameBits(expected, actual));

    // Curve: a short polyline (scan) and a long one (the BVH path).
    Node curve(CurveWeight(),
               {&CurveWeightPoints(), &CurveWeightPlacement(),
                &CurveWeightStrength(), &CurveWeightInvert(),
                &CurveWeightFalloffMin(), &CurveWeightFalloffMax(),
                &CurveWeightScale(), &CurveWeightCurve()},
               CurveWeightOut(), &clamped);
    for (size_t count : {size_t(5), size_t(48)}) {
        std::vector<GfVec3f> gfCurve;
        for (size_t k = 0; k < count; ++k) {
            const float t = float(k) / float(count - 1);
            gfCurve.emplace_back(-4.0f + 8.0f * t, std::sin(6.0f * t) * 2.0f,
                                 0.5f * std::cos(3.0f * t));
        }
        const Points curvePoints = ToStd(gfCurve);
        CHECK(NativeWeights(
            gfPoints, placement, &scale, true,
            [&](const GfMatrix4d &m, std::vector<float> *w) {
                RigExecCurveWeightField(gfPoints, gfCurve, m, params, w);
            },
            &expected));
        CHECK(curve.Run({&points, &placementStd, &strength, &invert, &fMin,
                         &fMax, &scaleStd, &curvePoints},
                        &actual));
        CHECK(SameBits(expected, actual));
    }
    // Above the BVH thresholds, a steady curve allocates nothing.
    std::vector<GfVec3f> longCurve;
    for (size_t k = 0; k < 48; ++k)
        longCurve.emplace_back(-4.0f + float(k) / 6.0f, 0.25f * float(k % 3),
                               0.0f);
    const Points longCurvePoints = ToStd(longCurve);
    float steadyStrength = strength;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              CurveWeight(), &clamped,
              {&CurveWeightPoints(), &CurveWeightPlacement(),
               &CurveWeightStrength(), &CurveWeightInvert(),
               &CurveWeightFalloffMin(), &CurveWeightFalloffMax(),
               &CurveWeightScale(), &CurveWeightCurve()},
              {&points, &placementStd, &strength, &invert, &fMin, &fMax,
               &scaleStd, &longCurvePoints},
              CurveWeightOut(), 2,
              [&](int frame) {
                  steadyStrength = 0.5f + 0.05f * float(frame);
                  return &steadyStrength;
              },
              &error) == 0);

    // A sparse dynamic field over its base's support allocates nothing on
    // a steady frame.
    const WeightPacketPayload dense{rigExecRig::WeightRepresentation::Dense,
                                    false};
    const auto dynamicBase = ToArray(std::vector<float>{0.5f, 0.0f, 0.25f});
    const auto own = ToArray(std::vector<int32_t>{0, 2});
    const auto baseOwn = ToArray(std::vector<int32_t>{2, 0});
    const float scaleOne = 1.0f, biasZero = 0.0f;
    float driver = 1.0f;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              DynamicWeightField(), &dense,
              {&DynamicWeightFieldBase(), &DynamicWeightFieldDriver(),
               &DynamicWeightFieldScale(), &DynamicWeightFieldBias(),
               &DynamicWeightFieldIndices(), &DynamicWeightFieldBaseIndices()},
              {&dynamicBase, &driver, &scaleOne, &biasZero, &own, &baseOwn},
              DynamicWeightFieldOut(), 1,
              [&](int frame) {
                  driver = 0.5f + 0.1f * float(frame);
                  return &driver;
              },
              &error) == 0);

    const Points noCurve;
    CHECK(!curve.Run({&points, &placementStd, &strength, &invert, &fMin, &fMax,
                      &scaleStd, &noCurve},
                     &actual, &error));
}

rigExecRig::PointLandmarks
ToRigLandmarks(const std::array<GfVec3d, 4> &p)
{
    return RigExecLandmarksToRr(p);
}

void
TestChainSolvers()
{
    using namespace rigExecOps;
    // A three-control chain, the second a child of the first and the third
    // of the second, posed and rested apart.
    std::vector<RigExecFkChainElement> elements(3);
    rigExecRig::PointFrameArray controls;
    controls.frames = RigExecArray<rigExecRig::PointFrame>(3);
    controls.rests = RigExecArray<rigExecRig::PointLandmarks>(3);
    RigExecArray<rigExecRig::PointLandmarks> outRests(3);
    for (size_t i = 0; i < 3; ++i) {
        const double x = 2.0 * double(i);
        const RigExecPointFrame rest =
            MakeFrame(GfVec3d(x, 0.1 * x, 0), GfVec3d(0, 0, 1),
                      10.0 * double(i), GfVec3d(1.0));
        const RigExecPointFrame pose =
            MakeFrame(GfVec3d(x + 0.3, 0.5, -0.2 * x), GfVec3d(0.3, 1, 0.2),
                      25.0 + 15.0 * double(i), GfVec3d(1.0, 1.1, 0.9));
        const RigExecPointFrame outRest = MakeFrame(
            GfVec3d(x, 0.0, 0.05), GfVec3d(0, 1, 0), 5.0, GfVec3d(1.0));
        elements[i].restPoints = rest.points;
        elements[i].posePoints = pose.points;
        elements[i].outRestPoints = outRest.points;
        elements[i].parentIndex = int(i) - 1;
        controls.frames[i] = ToRig(pose);
        controls.rests[i] = ToRigLandmarks(rest.points);
        outRests[i] = ToRigLandmarks(outRest.points);
    }
    FkChainPayload fk;
    fk.parentIndices = {-1, 0, 1};
    rigExecRig::PointFrameArray actual;
    for (const bool scale : {false, true}) {
        fk.scaleSegments = scale;
        Node bare(FkChain(), {&FkChainControls()}, FkChainOut(), &fk);
        std::vector<RigExecPointFrame> expected = RigExecSolveFkChain(elements);
        if (scale)
            RigExecScaleFkSegments(elements, &expected);
        CHECK(bare.Run({&controls}, &actual));
        CHECK(actual.frames.Size() == 3);
        for (size_t i = 0; i < 3 && i < actual.frames.Size(); ++i)
            CHECK(SameBits(expected[i], actual.frames[i]));

        auto withOut = elements;
        for (auto &e : withOut)
            e.hasOutRest = true;
        expected = RigExecSolveFkChain(withOut);
        if (scale)
            RigExecScaleFkSegments(withOut, &expected);
        Node rebased(FkChain(), {&FkChainControls(), &FkChainOutRests()},
                     FkChainOut(), &fk);
        CHECK(rebased.Run({&controls, &outRests}, &actual));
        for (size_t i = 0; i < 3 && i < actual.frames.Size(); ++i)
            CHECK(SameBits(expected[i], actual.frames[i]));
    }
    std::string error;
    rigExecRig::PointFrameArray moving = controls;
    const auto moveControls = [&](int frame) {
        for (size_t i = 0; i < 3; ++i)
            moving.frames[i].points[0][1] = 0.5 + 0.25 * double(frame + int(i));
        return &moving;
    };
    CHECK(opAllocationCount::SteadyFrameAllocations(
              FkChain(), &fk, {&FkChainControls(), &FkChainOutRests()},
              {&controls, &outRests}, FkChainOut(), 0, moveControls,
              &error) == 0);
    FkJointGroupsPayload groups;
    groups.parents = {-1, 0, 1};
    groups.groups = {{0, 2, true}};
    groups.members = {1, 2};
    const RigExecArray<RigExecReal> selectors(
        std::vector<RigExecReal>{0.0}.data(), 1);
    CHECK(opAllocationCount::SteadyFrameAllocations(
              FkJointGroups(), &groups,
              {&FkJointGroupsIn(), &FkJointGroupsSelectors()},
              {&controls, &selectors}, FkJointGroupsOut(), 0, moveControls,
              &error) == 0);
    FkChainPayload loop;
    loop.parentIndices = {-1, 2, 1};
    Node badParents(FkChain(), {&FkChainControls()}, FkChainOut(), &loop);
    CHECK(!badParents.Run({&controls}, &actual, &error));

    // Two-bone IK: both stretch policies, scaled segments and a space.
    std::array<std::array<GfVec3d, 4>, 3> gfRests;
    RigExecArray<rigExecRig::PointLandmarks> rests(3);
    for (size_t i = 0; i < 3; ++i) {
        gfRests[i] = MakeFrame(GfVec3d(0, -2.0 * double(i), 0.1 * double(i)),
                               GfVec3d(0, 0, 1), -90.0, GfVec3d(1.0))
                         .points;
        rests[i] = ToRigLandmarks(gfRests[i]);
    }
    const RigExecPointFrame root = MakeFrame(
        GfVec3d(0.2, 0.0, 0.1), GfVec3d(0, 0, 1), -80.0, GfVec3d(1.0));
    const RigExecPointFrame pole =
        MakeFrame(GfVec3d(0.5, -2.0, 3.0), GfVec3d(1, 0, 0), 0.0, GfVec3d(1.0));
    GfMatrix4d gfSpace(1.0);
    gfSpace.SetScale(GfVec3d(1.3));
    const rigExecStd::Mat4r space = ToRig(gfSpace);
    const RigExecReal bend = 0.4, upperOffset = 0.1, lowerOffset = -0.05,
                      upperScale = 1.1, lowerScale = 0.95;
    const float stretch = 0.7f, softness = 0.15f, pin = 0.2f,
                softDistance = 0.3f, twist = 12.0f;
    for (const double reach : {2.5, 6.5}) {
        const RigExecPointFrame effector = MakeFrame(
            GfVec3d(0.4, -reach, 0.8), GfVec3d(1, 0, 0), 30.0, GfVec3d(1.0));
        for (const bool softPolicy : {false, true}) {
            TwoBoneIkPayload ik;
            ik.softDistancePolicy = softPolicy;
            ik.scaleSegments = softPolicy;
            ik.scaleCalibration = softPolicy ? 0.05 : 0.0;
            RigExecTwoBoneIkParams params;
            params.preferredBendRadians = bend;
            params.stretch = stretch;
            params.softness = softness;
            params.space = gfSpace;
            params.softDistancePolicy = softPolicy;
            params.scaleSegments = softPolicy;
            params.limb.scaleCalibration = ik.scaleCalibration;
            RigExecTwoBoneIkLengths(gfRests, gfSpace, upperOffset, lowerOffset,
                                    &params.upperLength, &params.lowerLength);
            RigExecSetTwoBoneLimbParams(gfRests, gfSpace, stretch, pin,
                                        upperScale, lowerScale, softDistance,
                                        twist, &params);
            const auto expected =
                RigExecSolveTwoBoneIk(root, effector, pole, gfRests, params);
            Node node(TwoBoneIk(),
                      {&TwoBoneIkRoot(), &TwoBoneIkEffector(), &TwoBoneIkPole(),
                       &TwoBoneIkRests(), &TwoBoneIkSpace(), &TwoBoneIkBend(),
                       &TwoBoneIkUpperOffset(), &TwoBoneIkLowerOffset(),
                       &TwoBoneIkStretch(), &TwoBoneIkSoftness(),
                       &TwoBoneIkPin(), &TwoBoneIkUpperScale(),
                       &TwoBoneIkLowerScale(), &TwoBoneIkSoftDistance(),
                       &TwoBoneIkTwist()},
                      TwoBoneIkOut(), &ik);
            const rigExecRig::PointFrame r = ToRig(root), e = ToRig(effector),
                                         p = ToRig(pole);
            CHECK(node.Run({&r, &e, &p, &rests, &space, &bend, &upperOffset,
                            &lowerOffset, &stretch, &softness, &pin,
                            &upperScale, &lowerScale, &softDistance, &twist},
                           &actual));
            CHECK(actual.frames.Size() == 3);
            for (size_t i = 0; i < 3 && i < actual.frames.Size(); ++i)
                CHECK(SameBits(expected[i], actual.frames[i]));
            rigExecRig::PointFrame reaching = e;
            CHECK(
                opAllocationCount::SteadyFrameAllocations(
                    TwoBoneIk(), &ik,
                    {&TwoBoneIkRoot(), &TwoBoneIkEffector(), &TwoBoneIkPole(),
                     &TwoBoneIkRests(), &TwoBoneIkSpace(), &TwoBoneIkBend(),
                     &TwoBoneIkUpperOffset(), &TwoBoneIkLowerOffset(),
                     &TwoBoneIkStretch(), &TwoBoneIkSoftness(), &TwoBoneIkPin(),
                     &TwoBoneIkUpperScale(), &TwoBoneIkLowerScale(),
                     &TwoBoneIkSoftDistance(), &TwoBoneIkTwist()},
                    {&r, &e, &p, &rests, &space, &bend, &upperOffset,
                     &lowerOffset, &stretch, &softness, &pin, &upperScale,
                     &lowerScale, &softDistance, &twist},
                    TwoBoneIkOut(), 1,
                    [&](int frame) {
                        reaching.points[0][0] = 0.4 + 0.1 * double(frame);
                        return &reaching;
                    },
                    &error) == 0);
        }
    }
    // Defaults match the native defaults; two rests refuse.
    {
        const RigExecPointFrame effector = MakeFrame(
            GfVec3d(0.4, -3.0, 0.8), GfVec3d(1, 0, 0), 30.0, GfVec3d(1.0));
        RigExecTwoBoneIkParams params;
        RigExecTwoBoneIkLengths(gfRests, GfMatrix4d(1.0), 0.0, 0.0,
                                &params.upperLength, &params.lowerLength);
        RigExecSetTwoBoneLimbParams(gfRests, GfMatrix4d(1.0), 1.0, 0.0, 1.0,
                                    1.0, 0.0, 0.0, &params);
        const auto expected =
            RigExecSolveTwoBoneIk(root, effector, pole, gfRests, params);
        TwoBoneIkPayload ik;
        Node node(TwoBoneIk(),
                  {&TwoBoneIkRoot(), &TwoBoneIkEffector(), &TwoBoneIkPole(),
                   &TwoBoneIkRests()},
                  TwoBoneIkOut(), &ik);
        const rigExecRig::PointFrame r = ToRig(root), e = ToRig(effector),
                                     p = ToRig(pole);
        CHECK(node.Run({&r, &e, &p, &rests}, &actual));
        for (size_t i = 0; i < 3 && i < actual.frames.Size(); ++i)
            CHECK(SameBits(expected[i], actual.frames[i]));
        RigExecArray<rigExecRig::PointLandmarks> two(2);
        CHECK(!node.Run({&r, &e, &p, &two}, &actual, &error));
    }

    // Spring IK: folded and past its reach, in a space.
    std::vector<std::array<GfVec3d, 4>> gfSpringRests(4);
    RigExecArray<rigExecRig::PointLandmarks> springRests(4);
    const GfVec3d springJoints[4] = {GfVec3d(0, 0, 0), GfVec3d(1.5, -2.6, 0.1),
                                     GfVec3d(0.2, -5.2, 0),
                                     GfVec3d(1.0, -7.0, 0.1)};
    for (size_t i = 0; i < 4; ++i) {
        gfSpringRests[i] = MakeFrame(springJoints[i], GfVec3d(0, 0, 1),
                                     -90.0 + 20.0 * double(i), GfVec3d(1.0))
                               .points;
        springRests[i] = ToRigLandmarks(gfSpringRests[i]);
    }
    const float bias = 0.3f, maxReach = 0.9f;
    for (const double reach : {3.5, 12.0}) {
        const RigExecPointFrame effector = MakeFrame(
            GfVec3d(0.4, -reach, 0.8), GfVec3d(1, 0, 0), 30.0, GfVec3d(1.0));
        const auto expected =
            RigExecSolveSpringIk(root, effector, &pole, gfSpringRests, gfSpace,
                                 {}, bias, maxReach, 0.0);
        Node node(SpringIk(),
                  {&SpringIkRoot(), &SpringIkEffector(), &SpringIkPole(),
                   &SpringIkRests(), &SpringIkSpace(), &SpringIkBias(),
                   &SpringIkMaxReach()},
                  SpringIkOut());
        const rigExecRig::PointFrame r = ToRig(root), e = ToRig(effector),
                                     p = ToRig(pole);
        CHECK(node.Run({&r, &e, &p, &springRests, &space, &bias, &maxReach},
                       &actual));
        CHECK(actual.frames.Size() == 4);
        for (size_t i = 0; i < 4 && i < actual.frames.Size(); ++i)
            CHECK(SameBits(expected[i], actual.frames[i]));
        rigExecRig::PointFrame reaching = e;
        CHECK(opAllocationCount::SteadyFrameAllocations(
                  SpringIk(), nullptr,
                  {&SpringIkRoot(), &SpringIkEffector(), &SpringIkPole(),
                   &SpringIkRests(), &SpringIkSpace(), &SpringIkBias(),
                   &SpringIkMaxReach()},
                  {&r, &e, &p, &springRests, &space, &bias, &maxReach},
                  SpringIkOut(), 1,
                  [&](int frame) {
                      reaching.points[0][0] = 0.4 + 0.1 * double(frame);
                      return &reaching;
                  },
                  &error) == 0);
    }
    // Five joints: the bend by weights of the right count, the plane turned
    // by the twist, and no pole.
    {
        std::vector<std::array<GfVec3d, 4>> gfRests = gfSpringRests;
        gfRests.push_back(MakeFrame(GfVec3d(0.3, -10.5, 0.1), GfVec3d(0, 0, 1),
                                    10.0, GfVec3d(1.0))
                              .points);
        RigExecArray<rigExecRig::PointLandmarks> rests(gfRests.size());
        for (size_t i = 0; i < gfRests.size(); ++i)
            rests[i] = ToRigLandmarks(gfRests[i]);
        const RigExecPointFrame effector = MakeFrame(
            GfVec3d(0.4, -6.5, 0.8), GfVec3d(1, 0, 0), 30.0, GfVec3d(1.0));
        const rigExecRig::PointFrame r = ToRig(root), e = ToRig(effector),
                                     p = ToRig(pole);
        const float twist = 35.0f;
        for (const size_t count : {size_t(3), size_t(2)})
            for (const bool poled : {true, false}) {
                RigExecArray<RigExecReal> weights(count);
                std::vector<double> gfWeights;
                for (size_t j = 0; j < count; ++j) {
                    weights[j] = j == 1 ? 0.0f : 1.0f + 0.5f * float(j);
                    gfWeights.push_back(weights[j]);
                }
                const auto expected = RigExecSolveSpringIk(
                    root, effector, poled ? &pole : nullptr, gfRests, gfSpace,
                    gfWeights, bias, maxReach, twist);
                std::vector<const RigExecPortHandle *> ports = {
                    &SpringIkRoot(),        &SpringIkEffector(),
                    &SpringIkRests(),       &SpringIkSpace(),
                    &SpringIkBias(),        &SpringIkMaxReach(),
                    &SpringIkBendWeights(), &SpringIkTwist()};
                std::vector<const void *> values = {
                    &r, &e, &rests, &space, &bias, &maxReach, &weights, &twist};
                if (poled) {
                    ports.push_back(&SpringIkPole());
                    values.push_back(&p);
                }
                Node node(SpringIk(), ports, SpringIkOut());
                CHECK(node.Run(values, &actual));
                CHECK(actual.frames.Size() == gfRests.size());
                for (size_t i = 0; i < actual.frames.Size(); ++i)
                    CHECK(SameBits(expected[i], actual.frames[i]));
            }
    }
    // Defaults match the native defaults; three rests refuse.
    {
        const RigExecPointFrame effector = MakeFrame(
            GfVec3d(0.4, -3.5, 0.8), GfVec3d(1, 0, 0), 30.0, GfVec3d(1.0));
        const auto expected =
            RigExecSolveSpringIk(root, effector, &pole, gfSpringRests,
                                 GfMatrix4d(1.0), {}, 0.5, 1.0, 0.0);
        Node node(SpringIk(),
                  {&SpringIkRoot(), &SpringIkEffector(), &SpringIkPole(),
                   &SpringIkRests()},
                  SpringIkOut());
        const rigExecRig::PointFrame r = ToRig(root), e = ToRig(effector),
                                     p = ToRig(pole);
        CHECK(node.Run({&r, &e, &p, &springRests}, &actual));
        for (size_t i = 0; i < 4 && i < actual.frames.Size(); ++i)
            CHECK(SameBits(expected[i], actual.frames[i]));
        RigExecArray<rigExecRig::PointLandmarks> three(3);
        CHECK(!node.Run({&r, &e, &p, &three}, &actual, &error));
    }
}

bool
SameBits(const std::array<GfVec3d, 4> &expected,
         const rigExecRig::PointLandmarks &actual)
{
    const rigExecRig::PointLandmarks real = RigExecLandmarksToRr(expected);
    return std::memcmp(real.data(), actual.data(), sizeof(real)) == 0;
}

void
TestFrameBlend()
{
    using namespace rigExecOps;
    const RigExecPointFrame restFrame =
        MakeFrame(GfVec3d(0.5, 0, 0), GfVec3d(0, 0, 1), 10.0, GfVec3d(1.0));
    const RigExecPointFrame outRestFrame =
        MakeFrame(GfVec3d(0, 1, 0), GfVec3d(1, 0, 0), 20.0, GfVec3d(1.0));
    const RigExecPointFrame a = MakeFrame(
        GfVec3d(1, 2, 3), GfVec3d(0.2, 1, 0.1), 40.0, GfVec3d(1.2, 0.8, 1.0));
    const RigExecPointFrame b =
        MakeFrame(GfVec3d(-1, 0.5, 2), GfVec3d(1, 0.3, -0.4), 200.0,
                  GfVec3d(0.7, 1.5, 2));
    RigExecPointFrame flat = a;
    flat.points[3] = flat.points[0];
    const rigExecRig::PointFrame rigA = ToRig(a), rigB = ToRig(b),
                                 rigFlat = ToRig(flat);
    const rigExecRig::PointLandmarks rest = ToRigLandmarks(restFrame.points),
                                     outRest =
                                         ToRigLandmarks(outRestFrame.points);
    rigExecRig::PointFrame actual;
    for (const bool logScale : {false, true}) {
        BlendFramesPayload payload;
        payload.logScale = logScale;
        const RigExecScaleBlend scaleBlend =
            logScale ? RigExecScaleBlend::Log : RigExecScaleBlend::Linear;
        Node bare(BlendFrames(),
                  {&BlendFramesA(), &BlendFramesB(), &BlendFramesRest(),
                   &BlendFramesWeight()},
                  BlendFramesOut(), &payload);
        Node rebased(BlendFrames(),
                     {&BlendFramesA(), &BlendFramesB(), &BlendFramesRest(),
                      &BlendFramesWeight(), &BlendFramesOutRest()},
                     BlendFramesOut(), &payload);
        for (const RigExecReal w : {-0.5, 0.0, 0.3, 0.75, 1.0, 2.0}) {
            CHECK(bare.Run({&rigA, &rigB, &rest, &w}, &actual));
            CHECK(SameBits(RigExecBlendFrames(a, b, restFrame.points, w,
                                              RigExecRotationBlend::ShortestArc,
                                              scaleBlend),
                           actual));
            CHECK(rebased.Run({&rigA, &rigB, &rest, &w, &outRest}, &actual));
            CHECK(SameBits(RigExecBlendFrames(a, b, restFrame.points, w,
                                              RigExecRotationBlend::ShortestArc,
                                              scaleBlend, &outRestFrame.points),
                           actual));
            // As arrays: A leads with one frame no element is, and the
            // second element re-bases onto its live joint rest.
            BlendFrameArraysPayload arrays;
            arrays.logScale = logScale;
            arrays.leadingA = 1;
            rigExecRig::PointFrameArray inA, inB, blended;
            inA.frames = RigExecArray<rigExecRig::PointFrame>(3);
            inA.rests = RigExecArray<rigExecRig::PointLandmarks>(3);
            inB.frames = RigExecArray<rigExecRig::PointFrame>(2);
            inB.rests = RigExecArray<rigExecRig::PointLandmarks>(2);
            for (size_t e = 0; e < 3; ++e) {
                inA.frames[e] = e == 0 ? rigB : rigA;
                inA.rests[e] = e == 0 ? outRest : rest;
            }
            for (size_t e = 0; e < 2; ++e) {
                inB.frames[e] = rigB;
                inB.rests[e] = rest;
            }
            RigExecArray<rigExecRig::PointLandmarks> joints(2);
            joints[0] = rest;
            joints[1] = outRest;
            RigExecArray<uint8_t> live(2);
            live[0] = 0;
            live[1] = 1;
            Node arrayBlend(BlendFrameArrays(),
                            {&BlendFrameArraysA(), &BlendFrameArraysB(),
                             &BlendFrameArraysWeight(),
                             &BlendFrameArraysJointRests(),
                             &BlendFrameArraysJointRestLive()},
                            BlendFrameArraysOut(), &arrays);
            CHECK(arrayBlend.Run({&inA, &inB, &w, &joints, &live}, &blended));
            CHECK(blended.frames.Size() == 2 && blended.rests.Size() == 2);
            if (blended.frames.Size() == 2) {
                CHECK(SameBits(
                    RigExecBlendFrames(a, b, restFrame.points, w,
                                       RigExecRotationBlend::ShortestArc,
                                       scaleBlend),
                    blended.frames[0]));
                CHECK(SameBits(
                    RigExecBlendFrames(a, b, restFrame.points, w,
                                       RigExecRotationBlend::ShortestArc,
                                       scaleBlend, &outRestFrame.points),
                    blended.frames[1]));
                CHECK(SameBits(outRestFrame.points, blended.rests[1]));
            }
            std::string arrayError;
            const RigExecReal steadyWeight = w;
            RigExecReal movingWeight = w;
            CHECK(opAllocationCount::SteadyFrameAllocations(
                      BlendFrameArrays(), &arrays,
                      {&BlendFrameArraysA(), &BlendFrameArraysB(),
                       &BlendFrameArraysWeight(), &BlendFrameArraysJointRests(),
                       &BlendFrameArraysJointRestLive()},
                      {&inA, &inB, &steadyWeight, &joints, &live},
                      BlendFrameArraysOut(), 2,
                      [&](int frame) {
                          movingWeight = 0.1 * double(frame);
                          return &movingWeight;
                      },
                      &arrayError) == 0);
            // One input passes through after its leading frames; counts
            // that differ publish no frame.
            Node onlyA(BlendFrameArrays(),
                       {&BlendFrameArraysA(), &BlendFrameArraysWeight()},
                       BlendFrameArraysOut(), &arrays);
            CHECK(onlyA.Run({&inA, &w}, &blended));
            CHECK(blended.frames.Size() == 2 && blended.rests.Size() == 2);
            arrays.leadingA = 0;
            Node uneven(BlendFrameArrays(),
                        {&BlendFrameArraysA(), &BlendFrameArraysB(),
                         &BlendFrameArraysWeight()},
                        BlendFrameArraysOut(), &arrays);
            CHECK(uneven.Run({&inA, &inB, &w}, &blended));
            CHECK(blended.frames.Size() == 0);
            // A singular input holds the stronger one, flagged.
            CHECK(bare.Run({&rigA, &rigFlat, &rest, &w}, &actual));
            CHECK(SameBits(RigExecBlendFrames(a, flat, restFrame.points, w,
                                              RigExecRotationBlend::ShortestArc,
                                              scaleBlend),
                           actual));
        }
        // A NaN weight blends as the native kernel does.
        const RigExecReal nan = std::numeric_limits<RigExecReal>::quiet_NaN();
        CHECK(bare.Run({&rigA, &rigB, &rest, &nan}, &actual));
        CHECK(SameBits(RigExecBlendFrames(a, b, restFrame.points, nan,
                                          RigExecRotationBlend::ShortestArc,
                                          scaleBlend),
                       actual));
    }

    // Twist distribution: a twist past a half turn, extra turns, an
    // unfed turn count and a singular end.
    const RigExecPointFrame endRestFrame =
        MakeFrame(GfVec3d(0, 0, 4), GfVec3d(0, 1, 0), 0.0, GfVec3d(1.0));
    const rigExecRig::PointLandmarks endRest =
        ToRigLandmarks(endRestFrame.points);
    const RigExecPointFrame start = MakeFrame(
        GfVec3d(0.1, 0.2, 0.3), GfVec3d(0, 0.2, 1), 30.0, GfVec3d(1.0));
    const RigExecPointFrame end = MakeFrame(
        GfVec3d(0.3, 0.1, 4.2), GfVec3d(0.1, 0.1, 1), 250.0, GfVec3d(1.3));
    const std::vector<double> weights = {-0.2, 0.0, 0.25, 0.5, 0.9, 1.0, 1.4};
    const std::vector<RigExecReal> realWeights(weights.begin(), weights.end());
    const auto weightArray =
        RigExecArray<RigExecReal>(realWeights.data(), realWeights.size());
    const rigExecRig::PointFrame rigStart = ToRig(start), rigEnd = ToRig(end);
    rigExecRig::PointFrameArray frames;
    Node bareTwist(DistributeTwist(),
                   {&DistributeTwistStart(), &DistributeTwistEnd(),
                    &DistributeTwistStartRest(), &DistributeTwistEndRest(),
                    &DistributeTwistWeights()},
                   DistributeTwistOut(), nullptr);
    Node turnsTwist(DistributeTwist(),
                    {&DistributeTwistStart(), &DistributeTwistEnd(),
                     &DistributeTwistStartRest(), &DistributeTwistEndRest(),
                     &DistributeTwistWeights(), &DistributeTwistTurns()},
                    DistributeTwistOut(), nullptr);
    auto check = [&](const std::vector<RigExecPointFrame> &expected) {
        CHECK(frames.frames.Size() == expected.size());
        CHECK(frames.rests.Size() == expected.size());
        for (size_t k = 0; k < expected.size() && k < frames.frames.Size();
             ++k) {
            CHECK(SameBits(expected[k], frames.frames[k]));
            CHECK(SameBits(restFrame.points, frames.rests[k]));
        }
    };
    CHECK(bareTwist.Run({&rigStart, &rigEnd, &rest, &endRest, &weightArray},
                        &frames));
    check(RigExecDistributeTwist(start, end, restFrame.points,
                                 endRestFrame.points, weights, 0.0));
    for (const RigExecReal turns : {-1.0, 2.0}) {
        CHECK(turnsTwist.Run(
            {&rigStart, &rigEnd, &rest, &endRest, &weightArray, &turns},
            &frames));
        check(RigExecDistributeTwist(start, end, restFrame.points,
                                     endRestFrame.points, weights, turns));
    }
    RigExecPointFrame flatEnd = end;
    flatEnd.points[2] = flatEnd.points[0];
    const rigExecRig::PointFrame rigFlatEnd = ToRig(flatEnd);
    CHECK(bareTwist.Run({&rigStart, &rigFlatEnd, &rest, &endRest, &weightArray},
                        &frames));
    check(RigExecDistributeTwist(start, flatEnd, restFrame.points,
                                 endRestFrame.points, weights, 0.0));
    std::string error;
    rigExecRig::PointFrame moving = rigStart;
    const RigExecReal oneTurn = 1.0;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              DistributeTwist(), nullptr,
              {&DistributeTwistStart(), &DistributeTwistEnd(),
               &DistributeTwistStartRest(), &DistributeTwistEndRest(),
               &DistributeTwistWeights(), &DistributeTwistTurns()},
              {&rigStart, &rigEnd, &rest, &endRest, &weightArray, &oneTurn},
              DistributeTwistOut(), 0,
              [&](int frame) {
                  moving.points[0][2] = 0.3 + 0.05 * double(frame);
                  return &moving;
              },
              &error) == 0);
    const RigExecReal inf = std::numeric_limits<RigExecReal>::infinity();
    CHECK(!turnsTwist.Run(
        {&rigStart, &rigEnd, &rest, &endRest, &weightArray, &inf}, &frames,
        &error));
}

void
TestSplineIk()
{
    using namespace rigExecOps;
    // A six-joint spine curving up and forward, with rest controls at its
    // root, middle and end.
    std::vector<RigExecPointFrame> joints;
    RigExecArray<rigExecRig::PointFrame> restJoints(6);
    for (size_t i = 0; i < 6; ++i) {
        const double t = double(i);
        joints.push_back(MakeFrame(GfVec3d(0.1 * t * t, t, 0.05 * t),
                                   GfVec3d(1, 0, 0), -90.0 + 4.0 * t,
                                   GfVec3d(1.0)));
        restJoints[i] = ToRig(joints.back());
    }
    const RigExecPointFrame restRoot = joints[0];
    const RigExecPointFrame restMid = MakeFrame(
        GfVec3d(0.6, 2.5, 0.1), GfVec3d(1, 0, 0), -80.0, GfVec3d(1.0));
    const RigExecPointFrame restEnd = joints[5];
    const RigExecPointFrame root = MakeFrame(
        GfVec3d(0.1, -0.2, 0.0), GfVec3d(0.2, 0.1, 1), -70.0, GfVec3d(1.0));
    const RigExecPointFrame mid = MakeFrame(
        GfVec3d(1.4, 2.2, 0.6), GfVec3d(1, 0.1, 0), -60.0, GfVec3d(1.0));
    const std::vector<double> volume = {0.0, 0.2, 0.6, 1.0, 0.6, 0.2};
    const std::vector<RigExecReal> realVolume(volume.begin(), volume.end());
    const auto volumeArray =
        RigExecArray<RigExecReal>(realVolume.data(), realVolume.size());
    const RigExecReal preserve = 0.8, follow = 0.35, roll = 0.2, twist = -0.4;
    const rigExecRig::PointFrame rigRestRoot = ToRig(restRoot),
                                 rigRestMid = ToRig(restMid),
                                 rigRestEnd = ToRig(restEnd),
                                 rigRoot = ToRig(root), rigMid = ToRig(mid);
    rigExecRig::PointFrameArray actual;
    // A stretched end, and one driven back past the root (the floor).
    for (const double reach : {6.5, -1.0}) {
        const RigExecPointFrame end = MakeFrame(
            GfVec3d(2.0, reach, 1.0), GfVec3d(0, 1, 0.3), 30.0, GfVec3d(1.0));
        const rigExecRig::PointFrame rigEnd = ToRig(end);
        for (const bool variant : {false, true}) {
            SplineIkPayload payload;
            payload.restLengthChain = variant;
            const RigExecReal minLength = variant ? 0.6 : 0.0;
            payload.aimRootTangent = variant;
            const RigExecSplineIkRest rest = RigExecSplineIkMakeRest(
                joints, restRoot, restMid, restEnd, volume,
                variant ? RigExecSplineIkRestLength::Chain
                        : RigExecSplineIkRestLength::Curve);
            RigExecSplineIkParams params;
            params.preserveVolume = preserve;
            params.midFollowWeight = follow;
            params.roll = roll;
            params.twist = twist;
            params.minLengthRatio = minLength;
            params.aimRootTangent = payload.aimRootTangent;
            RigExecSplineIkResult expected;
            RigExecSolveSplineIk(
                rest, {RigExecToRr(root), RigExecToRr(mid), RigExecToRr(end)},
                params, &expected);
            Node full(SplineIk(),
                      {&SplineIkRestJoints(), &SplineIkRestRoot(),
                       &SplineIkRestMid(), &SplineIkRestEnd(), &SplineIkRoot(),
                       &SplineIkMid(), &SplineIkEnd(), &SplineIkVolumeWeights(),
                       &SplineIkPreserveVolume(), &SplineIkMidFollow(),
                       &SplineIkRoll(), &SplineIkTwist(),
                       &SplineIkMinLengthRatio()},
                      SplineIkOut(), &payload);
            CHECK(full.Run({&restJoints, &rigRestRoot, &rigRestMid, &rigRestEnd,
                            &rigRoot, &rigMid, &rigEnd, &volumeArray, &preserve,
                            &follow, &roll, &twist, &minLength},
                           &actual));
            CHECK(actual.frames.Size() == 6 && actual.rests.Size() == 6);
            for (size_t i = 0; i < 6 && i < actual.frames.Size(); ++i) {
                CHECK(SameBits(RigExecToGf(expected.joints[i].frame),
                               actual.frames[i]));
                CHECK(SameBits(joints[i].points, actual.rests[i]));
            }
            std::vector<const rigExec::RigExecPortHandle *> ports = {
                &SplineIkRestJoints(),
                &SplineIkRestRoot(),
                &SplineIkRestMid(),
                &SplineIkRestEnd(),
                &SplineIkRoot(),
                &SplineIkMid(),
                &SplineIkEnd(),
                &SplineIkVolumeWeights(),
                &SplineIkPreserveVolume(),
                &SplineIkMidFollow(),
                &SplineIkRoll(),
                &SplineIkTwist(),
                &SplineIkMinLengthRatio(),
                &SplineIkOutRests()};
            RigExecArray<rigExecRig::PointLandmarks> outRests(6);
            for (size_t i = 0; i < 6; ++i)
                outRests[i] = ToRigLandmarks(
                    MakeFrame(GfVec3d(0.0, double(i), 1.0), GfVec3d(0, 0, 1),
                              5.0 * double(i), GfVec3d(1.0))
                        .points);
            std::vector<const void *> values = {
                &restJoints, &rigRestRoot, &rigRestMid,  &rigRestEnd, &rigRoot,
                &rigMid,     &rigEnd,      &volumeArray, &preserve,   &follow,
                &roll,       &twist,       &minLength,   &outRests};
            Node rebased(SplineIk(), ports, SplineIkOut(), &payload);
            CHECK(rebased.Run(values, &actual));
            for (size_t i = 0; i < 6 && i < actual.frames.Size(); ++i) {
                CHECK(SameBits(RigExecToGf(expected.joints[i].frame),
                               actual.frames[i]));
                CHECK(std::memcmp(&actual.rests[i], &outRests[i],
                                  sizeof(rigExecRig::PointLandmarks)) == 0);
            }
            rigExecRig::PointFrame moving = rigEnd;
            std::string steadyError;
            CHECK(opAllocationCount::SteadyFrameAllocations(
                      SplineIk(), &payload, ports, values, SplineIkOut(), 6,
                      [&](int frame) {
                          moving.points[0][0] += 0.05 * double(frame);
                          return &moving;
                      },
                      &steadyError) == 0);

            // Defaults: no volume weights, follow 0.5, no roll, twist or
            // length floor.
            const RigExecSplineIkRest bareRest = RigExecSplineIkMakeRest(
                joints, restRoot, restMid, restEnd, {},
                variant ? RigExecSplineIkRestLength::Chain
                        : RigExecSplineIkRestLength::Curve);
            RigExecSplineIkParams bareParams;
            bareParams.aimRootTangent = payload.aimRootTangent;
            RigExecSolveSplineIk(
                bareRest,
                {RigExecToRr(root), RigExecToRr(mid), RigExecToRr(end)},
                bareParams, &expected);
            Node bare(SplineIk(),
                      {&SplineIkRestJoints(), &SplineIkRestRoot(),
                       &SplineIkRestMid(), &SplineIkRestEnd(), &SplineIkRoot(),
                       &SplineIkMid(), &SplineIkEnd()},
                      SplineIkOut(), &payload);
            CHECK(bare.Run({&restJoints, &rigRestRoot, &rigRestMid, &rigRestEnd,
                            &rigRoot, &rigMid, &rigEnd},
                           &actual));
            for (size_t i = 0; i < 6 && i < actual.frames.Size(); ++i)
                CHECK(SameBits(RigExecToGf(expected.joints[i].frame),
                               actual.frames[i]));
        }
    }

    // A singular rest root holds every joint at rest, flagged.
    RigExecPointFrame flatRoot = restRoot;
    flatRoot.points[2] = flatRoot.points[0];
    const rigExecRig::PointFrame rigFlatRoot = ToRig(flatRoot);
    const RigExecSplineIkRest flatRest =
        RigExecSplineIkMakeRest(joints, flatRoot, restMid, restEnd);
    RigExecSplineIkResult expected;
    CHECK(!RigExecSolveSplineIk(
        flatRest, {RigExecToRr(root), RigExecToRr(mid), RigExecToRr(root)},
        RigExecSplineIkParams(), &expected));
    SplineIkPayload payload;
    Node bare(SplineIk(),
              {&SplineIkRestJoints(), &SplineIkRestRoot(), &SplineIkRestMid(),
               &SplineIkRestEnd(), &SplineIkRoot(), &SplineIkMid(),
               &SplineIkEnd()},
              SplineIkOut(), &payload);
    CHECK(bare.Run({&restJoints, &rigFlatRoot, &rigRestMid, &rigRestEnd,
                    &rigRoot, &rigMid, &rigRoot},
                   &actual));
    for (size_t i = 0; i < 6 && i < actual.frames.Size(); ++i)
        CHECK(
            SameBits(RigExecToGf(expected.joints[i].frame), actual.frames[i]));

    // Volume weights of the wrong length and an empty chain refuse.
    const std::vector<RigExecReal> short3 = {0.1, 0.2, 0.3};
    const auto shortArray =
        RigExecArray<RigExecReal>(short3.data(), short3.size());
    Node weighted(SplineIk(),
                  {&SplineIkRestJoints(), &SplineIkRestRoot(),
                   &SplineIkRestMid(), &SplineIkRestEnd(), &SplineIkRoot(),
                   &SplineIkMid(), &SplineIkEnd(), &SplineIkVolumeWeights()},
                  SplineIkOut(), &payload);
    std::string error;
    CHECK(!weighted.Run({&restJoints, &rigRestRoot, &rigRestMid, &rigRestEnd,
                         &rigRoot, &rigMid, &rigRoot, &shortArray},
                        &actual, &error));
    const RigExecArray<rigExecRig::PointFrame> none;
    CHECK(!bare.Run({&none, &rigRestRoot, &rigRestMid, &rigRestEnd, &rigRoot,
                     &rigMid, &rigRoot},
                    &actual, &error));
}

bool
SameAxes(const std::array<GfVec3d, 4> &expected,
         const rigExecRig::PointLandmarks &actual)
{
    const rigExecRig::PointLandmarks real = RigExecToRrEach(expected);
    return std::memcmp(real.data(), actual.data(), sizeof(real)) == 0;
}

void
TestRibbonFrames()
{
    using namespace rigExecOps;
    using RrVec = rigExecStd::Vec3f;
    const auto landmarks = [](const RigExecGfCurveFrameSamples &f, size_t k) {
        const GfVec3f p[4] = {f.positions[k], f.tangents[k], f.normals[k],
                              f.binormals[k]};
        std::array<GfVec3d, 4> l;
        for (int j = 0; j < 4; ++j)
            l[j] = GfVec3d(p[j]);
        return l;
    };
    const auto sameFloats = [](const std::vector<GfVec3f> &a,
                               const std::vector<RrVec> &b) {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < 3; ++j) {
                const float x = a[i][j], y = b[i][j];
                if (std::memcmp(&x, &y, sizeof(float)) != 0)
                    return false;
            }
        return true;
    };
    // A B-spline (six points) and a short polygon (three).
    for (const int count : {6, 3}) {
        std::vector<GfVec3f> restCurve, posedCurve;
        for (int i = 0; i < count; ++i) {
            restCurve.emplace_back(1.4f * i, 0.5f * i, 0.3f * (i % 2));
            posedCurve.emplace_back(1.3f * i, 0.5f * i + 0.2f * i * i,
                                    0.4f * i - 0.3f * (i % 2));
        }
        const Points restPts = ToStd(restCurve), posedPts = ToStd(posedCurve);
        for (const int sampleCount : {2, 9}) {
            const RigExecGfCurveFrameSamples rest =
                RigExecSampleCurveRMF(restCurve, sampleCount);
            const RigExecGfCurveFrameSamples posed =
                RigExecSampleCurveRMF(posedCurve, sampleCount);
            CHECK(posed.GetSize() == size_t(sampleCount));

            // The runtime (Rr) instantiation matches the Gf one bit for bit.
            const auto rr = rigExec::RigExecSampleCurveRMFKernel(
                posedPts.Data(), posedPts.Size(), sampleCount);
            CHECK(sameFloats(posed.positions, rr.positions));
            CHECK(sameFloats(posed.tangents, rr.tangents));
            CHECK(sameFloats(posed.normals, rr.normals));
            CHECK(sameFloats(posed.binormals, rr.binormals));

            SampleRibbonFramesPayload payload;
            payload.sampleCount = sampleCount;
            Node node(SampleRibbonFrames(),
                      {&SampleRibbonFramesPosed(), &SampleRibbonFramesRest()},
                      SampleRibbonFramesOut(), &payload);
            rigExecRig::PointFrameArray actual;
            CHECK(node.Run({&posedPts, &restPts}, &actual));
            CHECK(actual.frames.Size() == size_t(sampleCount) &&
                  actual.rests.Size() == size_t(sampleCount));
            for (size_t k = 0; k < actual.frames.Size(); ++k) {
                CHECK(SameAxes(landmarks(posed, k), actual.frames[k].points));
                CHECK(actual.frames[k].flags == rigExecRig::kPointFrameValid);
                CHECK(SameAxes(landmarks(rest, k), actual.rests[k]));
            }

            // Odd samples re-base onto a joint rest, the same both ways.
            std::vector<RigExecPointFrame> gfFrames;
            std::vector<std::array<GfVec3d, 4>> gfRests, joints;
            std::vector<rigExecRig::PointFrame> rrFrames;
            std::vector<rigExecRig::PointLandmarks> rrRests, rrJoints;
            for (size_t k = 0; k < size_t(sampleCount); ++k) {
                RigExecPointFrame f;
                f.points = landmarks(posed, k);
                gfFrames.push_back(f);
                gfRests.push_back(landmarks(rest, k));
                joints.push_back(RigExecLandmarksToAxesT(
                    MakeFrame(GfVec3d(0.1 * k, 1.0, 0.0), GfVec3d(0, 0, 1),
                              15.0 * k, GfVec3d(1.0))
                        .points));
                rrFrames.push_back(actual.frames[k]);
                rrRests.push_back(actual.rests[k]);
                rrJoints.push_back(RigExecToRrEach(joints.back()));
            }
            std::vector<RrPointFrame> realFrames;
            std::vector<std::array<RrVec3r, 4>> realRests, realJoints;
            for (size_t k = 0; k < gfFrames.size(); ++k) {
                RrPointFrame real;
                real.points = RigExecToRrEach(gfFrames[k].points);
                real.flags = gfFrames[k].flags;
                realFrames.push_back(real);
                realRests.push_back(RigExecToRrEach(gfRests[k]));
                realJoints.push_back(RigExecToRrEach(joints[k]));
            }
            rigExec::RigExecRebaseFramesKernel<RrVec3f, RrVec3r>(
                [&](size_t k) { return k % 2 ? &realJoints[k] : nullptr; },
                &realFrames, &realRests);
            for (size_t k = 0; k < gfFrames.size(); ++k) {
                gfFrames[k].points = RigExecToGfEach(realFrames[k].points);
                gfFrames[k].flags = realFrames[k].flags;
                gfRests[k] = RigExecToGfEach(realRests[k]);
            }
            rigExec::RigExecRebaseFramesKernel<rigExecStd::Vec3f,
                                               rigExecStd::Vec3r>(
                [&](size_t k) { return k % 2 ? &rrJoints[k] : nullptr; },
                &rrFrames, &rrRests);
            for (size_t k = 0; k < gfFrames.size(); ++k) {
                CHECK(SameAxes(gfFrames[k].points, rrFrames[k].points));
                CHECK(SameAxes(gfRests[k], rrRests[k]));
                CHECK(SameAxes(k % 2 ? joints[k] : landmarks(rest, k),
                               rrRests[k]));
            }
        }
    }

    // A curve of one point or of zero length publishes no frame; one
    // sample refuses.
    SampleRibbonFramesPayload payload;
    payload.sampleCount = 5;
    Node node(SampleRibbonFrames(),
              {&SampleRibbonFramesPosed(), &SampleRibbonFramesRest()},
              SampleRibbonFramesOut(), &payload);
    const Points curve = ToStd({GfVec3f(0, 0, 0), GfVec3f(1, 2, 0),
                                GfVec3f(2, 2, 1), GfVec3f(3, 1, 1)});
    const Points one = ToStd({GfVec3f(1, 2, 3)});
    // Two coincident points: a spline of four would sum float weights.
    const Points flat = ToStd(std::vector<GfVec3f>(2, GfVec3f(1, 2, 3)));
    rigExecRig::PointFrameArray actual;
    std::string error;
    CHECK(node.Run({&curve, &curve}, &actual));
    CHECK(actual.frames.Size() == 5);
    Points moving = curve;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              SampleRibbonFrames(), &payload,
              {&SampleRibbonFramesPosed(), &SampleRibbonFramesRest()},
              {&curve, &curve}, SampleRibbonFramesOut(), 0,
              [&](int frame) {
                  moving[3] =
                      rigExecStd::Vec3f(3.0f, 1.0f + 0.1f * frame, 1.0f);
                  return &moving;
              },
              &error) == 0);
    CHECK(node.Run({&one, &curve}, &actual));
    CHECK(actual.frames.Size() == 0 && actual.rests.Size() == 0);
    CHECK(node.Run({&curve, &flat}, &actual));
    CHECK(actual.frames.Size() == 0 && actual.rests.Size() == 0);
    payload.sampleCount = 1;
    Node single(SampleRibbonFrames(),
                {&SampleRibbonFramesPosed(), &SampleRibbonFramesRest()},
                SampleRibbonFramesOut(), &payload);
    CHECK(!single.Run({&curve, &curve}, &actual, &error));
}

// Skeleton2d: a steady frame of a two-bone skeleton allocates nothing.
void
TestSkeleton2dSteadyFrame()
{
    using namespace rigExecOps;
    Skeleton2dPayload payload;
    payload.order = {0, 1};
    payload.setup.resize(2);
    payload.setup[1].parent = 0;
    RigExecArray<rigExecRig::PointLandmarks> rests(2);
    rests[0] = ToRigLandmarks(
        MakeFrame(GfVec3d(0, 0, 0), GfVec3d(0, 0, 1), 0.0, GfVec3d(1.0))
            .points);
    rests[1] = ToRigLandmarks(
        MakeFrame(GfVec3d(2, 0, 0), GfVec3d(0, 0, 1), 30.0, GfVec3d(1.0))
            .points);
    RigExecArray<RigExecReal> channels(2 * rigExec::kRigExecBone2dChannelCount);
    for (size_t j = 0; j < 2; ++j) {
        RigExecReal *c =
            channels.Data() + j * rigExec::kRigExecBone2dChannelCount;
        c[3] = 1.0;
        c[12] = -1.0;
    }
    RigExecArray<RigExecReal> moving = channels;
    std::string error;
    CHECK(opAllocationCount::SteadyFrameAllocations(
              Skeleton2d(), &payload,
              {&Skeleton2dRests(), &Skeleton2dChannels()}, {&rests, &channels},
              Skeleton2dOut(), 1,
              [&](int frame) {
                  moving[2] = 10.0 + 2.0 * double(frame);
                  return &moving;
              },
              &error) == 0);
}

// PoseCommit: two joints and three descendants, the second blocked by an
// authored parent space. Nothing present keeps every carry; a present
// candidate writes itself and carries its delta onto the descendants under
// it; a singular delta is an error; a descendant without its frames does
// not compile.
void
TestPoseCommit()
{
    using namespace rigExecOps;
    using Frames = RigExecArray<rigExecRig::PointFrame>;
    const auto frames = [](std::vector<RigExecPointFrame> in) {
        Frames out(in.size());
        for (size_t k = 0; k < in.size(); ++k)
            out[k] = ToRig(in[k]);
        return out;
    };
    const auto frame = [](double x, double degrees) {
        return MakeFrame(GfVec3d(x, 0.5, 0.0), GfVec3d(0, 0, 1), degrees,
                         GfVec3d(1.0));
    };
    const std::vector<RigExecPointFrame> entering = {frame(0, 0), frame(2, 10)};
    const std::vector<RigExecPointFrame> candidate = {frame(0.5, 30),
                                                      frame(2, 10)};
    const std::vector<RigExecPointFrame> current = {frame(1, 5), frame(3, 0),
                                                    frame(4, 20)};
    const Frames enteringIn = frames(entering), candidates = frames(candidate),
                 carry = frames({frame(-1, 0), frame(-2, 0)}),
                 currentIn = frames(current),
                 closest = frames({entering[0], entering[0], entering[1]}),
                 descendantCarry =
                     frames({frame(-3, 0), frame(-4, 0), frame(-5, 0)});
    PoseCommitPayload p;
    p.slotCount = 2;
    p.closest = {0, 0, 1};
    p.blocked = {0, 1, 0};
    p.carried = {-1, -1, -1};
    p.baseCarried = {-1, -1, -1};
    p.entrySources = {0, 0};
    p.entryFrames = {0, 1};
    p.entryCandidates = {0, 1};
    rigExecRig::PointFrameArray sources;
    sources.frames = candidates;
    const std::vector<const RigExecPortHandle *> ports = {
        &PoseCommitSources(),        &PoseCommitPresent(),
        &PoseCommitEntering(),       &PoseCommitCarry(),
        &PoseCommitCurrent(),        &PoseCommitClosest(),
        &PoseCommitDescendantCarry()};
    Node slots(PoseCommit(), ports, PoseCommitSlots(), &p);
    Node descendants(PoseCommit(), ports, PoseCommitDescendants(), &p);
    RigExecArray<uint8_t> none(2), first(2);
    none[0] = none[1] = 0;
    first[0] = 1;
    first[1] = 0;
    Frames actual;
    const auto values = [&](const RigExecArray<uint8_t> &present,
                            const Frames &enter) {
        return std::vector<const void *>{&sources,        &present,   &enter,
                                         &carry,          &currentIn, &closest,
                                         &descendantCarry};
    };
    CHECK(slots.Run(values(none, enteringIn), &actual));
    CHECK(actual.Size() == 2 && SameResult(actual, carry));
    CHECK(descendants.Run(values(none, enteringIn), &actual));
    CHECK(actual.Size() == 3 && SameResult(actual, descendantCarry));

    CHECK(slots.Run(values(first, enteringIn), &actual));
    CHECK(actual.Size() == 2 && SameBits(candidate[0], actual[0]) &&
          SameBits(RigExecPointFrame(frame(-2, 0)), actual[1]));
    GfMatrix4d delta(1.0);
    CHECK(
        RigExecPointsToMatrix(entering[0].points, candidate[0].points, &delta));
    CHECK(descendants.Run(values(first, enteringIn), &actual));
    CHECK(
        actual.Size() == 3 &&
        SameBits(RigExecMatrixToPoints(current[0].points, delta), actual[0]) &&
        SameBits(frame(-4, 0), actual[1]) && SameBits(frame(-5, 0), actual[2]));

    RigExecPointFrame collapsed = entering[0];
    collapsed.points = {GfVec3d(1.0), GfVec3d(1.0), GfVec3d(1.0), GfVec3d(1.0)};
    const Frames singular = frames({collapsed, entering[1]});
    std::string error;
    CHECK(!descendants.Run(values(first, singular), &actual, &error));
    CHECK(error.find("singular hierarchy delta") != std::string::npos);

    // A descendant that is also a present candidate carries its frame; a
    // status other than solved leaves every joint at its carry.
    PoseCommitPayload carrying = p;
    carrying.carried = {-1, 0, -1};
    Node carried(PoseCommit(), ports, PoseCommitDescendants(), &carrying);
    CHECK(carried.Run(values(first, enteringIn), &actual));
    CHECK(actual.Size() == 3 && SameBits(candidate[0], actual[1]));
    CHECK(carried.Run(values(none, enteringIn), &actual));
    CHECK(actual.Size() == 3 && SameResult(actual, descendantCarry));
    std::vector<const RigExecPortHandle *> gated = ports;
    gated.push_back(&PoseCommitStatus());
    Node status(PoseCommit(), gated, PoseCommitSlots(), &p);
    for (const uint32_t result : {0u, 1u, 2u}) {
        std::vector<const void *> in = values(first, enteringIn);
        in.push_back(&result);
        CHECK(status.Run(in, &actual));
        CHECK(actual.Size() == 2 &&
              (result == 1 ? SameBits(candidate[0], actual[0])
                           : SameResult(actual, carry)));
    }

    // Solver elements are read as their out-spaces; one past the frames is
    // absent.
    PoseCommitPayload solver = p;
    solver.elementFrames = true;
    solver.entryFrames = {0, 5};
    Node elements(PoseCommit(), ports, PoseCommitSlots(), &solver);
    RigExecPointFrameArray aggregate;
    aggregate.frames = candidate;
    aggregate.rests = {entering[0].points, entering[1].points};
    sources.rests = RigExecArray<rigExecRig::PointLandmarks>(2);
    sources.rests[0] = ToRigLandmarks(entering[0].points);
    sources.rests[1] = ToRigLandmarks(entering[1].points);
    RigExecArray<uint8_t> both(2);
    both[0] = both[1] = 1;
    CHECK(elements.Run(values(both, enteringIn), &actual));
    RrPointFrameArray realAggregate;
    realAggregate.frames = RigExecToRr(aggregate.frames);
    for (const std::array<GfVec3d, 4> &rest : aggregate.rests)
        realAggregate.rests.push_back(RigExecLandmarksToRr(rest));
    CHECK(actual.Size() == 2 &&
          SameBits(RigExecToGf(RigExecExtractElementFrame(&realAggregate, 0)),
                   actual[0]) &&
          SameBits(RigExecPointFrame(frame(-2, 0)), actual[1]));
    sources.rests = {};

    Node unfed(
        PoseCommit(),
        {&PoseCommitSources(), &PoseCommitEntering(), &PoseCommitCarry()},
        PoseCommitSlots(), &p);
    CHECK(!unfed.Run({&sources, &enteringIn, &carry}, &actual, &error));
    CHECK(error.find("per descendant") != std::string::npos);
}

void
TestSingleChainIk()
{
    using namespace rigExecOps;
    // A four-joint chain with a gentle bend and a turn at each joint.
    std::vector<RigExecPointFrame> chain;
    rigExecRig::PointFrameArray input;
    input.frames = RigExecArray<rigExecRig::PointFrame>(4);
    input.rests = RigExecArray<rigExecRig::PointLandmarks>(4);
    for (size_t i = 0; i < 4; ++i) {
        const double t = double(i);
        chain.push_back(MakeFrame(GfVec3d(t, 0.2 * t * t, 0.1 * t),
                                  GfVec3d(0, 0, 1), 10.0 * t, GfVec3d(1.0)));
        input.frames[i] = ToRig(chain.back());
        input.rests[i] = ToRigLandmarks(chain.back().points);
    }
    const GfVec3d pole(0.5, 2.0, -1.0);
    const rigExecStd::Vec3r rigPole = ToRig(pole);
    const RigExecReal twist = 15.0;
    rigExecRig::PointFrameArray actual;
    const auto same = [&](const std::vector<RigExecPointFrame> &expected) {
        bool ok = expected.size() == actual.frames.Size() &&
                  actual.rests.Size() == input.rests.Size();
        for (size_t i = 0; ok && i < expected.size(); ++i)
            ok = SameBits(expected[i], actual.frames[i]) &&
                 actual.rests[i] == input.rests[i];
        return ok;
    };
    // A reachable goal and one past full reach.
    for (const GfVec3d goal :
         {GfVec3d(1.5, 1.2, 0.4), GfVec3d(9.0, 1.0, 0.0)}) {
        const RigExecPointFrame effector =
            MakeFrame(goal, GfVec3d(1, 1, 0), 25.0, GfVec3d(1.0));
        const rigExecRig::PointFrame rigEffector = ToRig(effector);
        for (const bool singleChain : {false, true})
            for (const bool preserve : {false, true})
                for (const RigExecReal weight : {1.0, 0.4, 0.0})
                    for (const RigExecReal stretch : {0.0, 0.5}) {
                        RigExecSingleChainIkParams params;
                        params.mode =
                            singleChain ? RigExecSingleChainIkMode::SingleChain
                                        : RigExecSingleChainIkMode::RotatePlane;
                        params.pole = RigExecToRr(pole);
                        params.twistDegrees = twist;
                        params.weight = weight;
                        params.preserveJointOrientation = preserve;
                        params.stretch = stretch;
                        SingleChainIkPayload payload;
                        payload.singleChain = singleChain;
                        payload.preserveJointOrientation = preserve;
                        Node node(
                            SingleChainIk(),
                            {&SingleChainIkChain(), &SingleChainIkEffector(),
                             &SingleChainIkPole(), &SingleChainIkTwist(),
                             &SingleChainIkWeight(), &SingleChainIkStretch()},
                            SingleChainIkOut(), &payload);
                        CHECK(node.Run({&input, &rigEffector, &rigPole, &twist,
                                        &weight, &stretch},
                                       &actual));
                        CHECK(same(RigExecSolveSingleChainIk(chain, effector,
                                                             params)));
                    }

        // Defaults: pole 0, 1, 0, no twist, full weight, no stretch.
        SingleChainIkPayload payload;
        Node bare(SingleChainIk(),
                  {&SingleChainIkChain(), &SingleChainIkEffector()},
                  SingleChainIkOut(), &payload);
        CHECK(bare.Run({&input, &rigEffector}, &actual));
        CHECK(same(RigExecSolveSingleChainIk(chain, effector)));
    }

    // A non-finite pole fails the solve: the chain comes back flagged.
    SingleChainIkPayload payload;
    Node node(
        SingleChainIk(),
        {&SingleChainIkChain(), &SingleChainIkEffector(), &SingleChainIkPole()},
        SingleChainIkOut(), &payload);
    const rigExecStd::Vec3r badPole(
        0.0, std::numeric_limits<RigExecReal>::quiet_NaN(), 0.0);
    const rigExecRig::PointFrame rigEffector = ToRig(chain.back());
    CHECK(node.Run({&input, &rigEffector, &badPole}, &actual));
    for (size_t i = 0; i < actual.frames.Size(); ++i)
        CHECK(actual.frames[i].flags & rigExecRig::kPointFrameDegenerate);
}

/// A node's retained topology, bind or triangulation answers later runs
/// with new posed values as a fresh node does, and a new rest rebinds.
void
TestRetainedState()
{
    using namespace rigExecOps;
    const auto check = [](const std::vector<GfVec3f> &expected,
                          const Points &actual, const char *what, int run) {
        if (!SameBits(expected, actual)) {
            std::printf("%s run %d differs from a fresh run\n", what, run);
            CHECK(false);
        }
    };
    {
        const Grid rest(8, 9, true);
        const Points restArray = ToStd(rest.points);
        const auto counts = ToArray(rest.counts);
        const auto indices = ToArray(rest.indices);
        WrinklePayload payload;
        payload.settings.iterations = 12;
        Node node(Wrinkle(),
                  {&WrinklePoints(), &WrinkleRest(), &WrinkleCounts(),
                   &WrinkleIndices()},
                  WrinkleOut(), &payload);
        for (int run = 0; run < 3; ++run) {
            std::vector<GfVec3f> posed = rest.points;
            for (GfVec3f &p : posed)
                p = GfVec3f(p[0] * (0.6f + 0.1f * run), p[1],
                            p[2] + 0.01f * p[1] * run);
            std::vector<GfVec3f> expected = posed;
            CHECK(RigExecApplyWrinkle(&expected, rest.points, rest.counts,
                                      rest.indices, payload.settings));
            const Points in = ToStd(posed);
            Points actual;
            CHECK(node.Run({&in, &restArray, &counts, &indices}, &actual));
            check(expected, actual, "wrinkle", run);
        }
    }
    {
        const Grid grid(9, 3);
        const GfVec3i d(3, 4, 2);
        const auto restCage =
            Cage(d, GfVec3f(-0.5f, -0.5f, -2), GfVec3f(8.5f, 8.5f, 2), 0, 1);
        LatticePayload payload;
        payload.divisions = {d[0], d[1], d[2]};
        Node node(Lattice(),
                  {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
                   &LatticePosedCage()},
                  LatticeOut(), &payload);
        const Points in = ToStd(grid.points), restCageArray = ToStd(restCage);
        for (int run = 0; run < 4; ++run) {
            std::vector<GfVec3f> rest = grid.points;
            if (run == 3)
                for (GfVec3f &p : rest)
                    p += GfVec3f(0.25f, -0.1f, 0.05f);
            const auto posedCage =
                Cage(d, GfVec3f(-1, -0.2f, -2.5f), GfVec3f(9, 9.5f, 1.5f), 0.4f,
                     11u + unsigned(run));
            std::vector<GfVec3f> expected = grid.points;
            RigExecApplyLattice(&expected, rest, restCage, posedCage, d);
            const Points restArray = ToStd(rest), posedArray = ToStd(posedCage);
            Points actual;
            CHECK(node.Run({&in, &restArray, &restCageArray, &posedArray},
                           &actual));
            check(expected, actual, "lattice", run);
        }
    }
    {
        const Grid surface(11, 32);
        const Grid target(13, 15);
        const auto counts = ToArray(surface.counts);
        const auto indices = ToArray(surface.indices);
        const GfMatrix4d identity(1.0);
        SurfaceProjectPayload payload;
        payload.settings.mode = RigExecSurfaceSnapMode::Outside;
        payload.settings.offset = 0.15f;
        Node node(SurfaceProject(),
                  {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
                   &SurfaceProjectCounts(), &SurfaceProjectIndices()},
                  SurfaceProjectOut(), &payload);
        for (int run = 0; run < 3; ++run) {
            std::vector<GfVec3f> moved = surface.points, points = target.points;
            for (GfVec3f &p : moved)
                p[2] += 0.05f * run * p[0];
            for (GfVec3f &p : points)
                p = GfVec3f(p[0] * 0.9f - 0.5f, p[1] * 0.9f - 0.5f,
                            p[2] * 0.5f + 0.7f - 0.1f * run);
            std::vector<GfVec3f> expected = points;
            CHECK((RigExecApplySurfaceSnapKernel<GfVec3f, GfVec3d>(
                &expected, moved, surface.counts, surface.indices,
                payload.settings, identity, identity, identity)));
            const Points in = ToStd(points), surfaceArray = ToStd(moved);
            Points actual;
            CHECK(node.Run({&in, &surfaceArray, &counts, &indices}, &actual));
            check(expected, actual, "surface snap", run);
        }
    }
}

/// One node's input values, kept alive while they are bound.
struct BoundValues {
    std::vector<std::shared_ptr<const void>> owned;
    std::vector<const void *> values;

    template <class T> void Add(T value)
    {
        auto held = std::make_shared<const T>(std::move(value));
        values.push_back(held.get());
        owned.push_back(std::move(held));
    }
};

/// \p frames runs of one rig holding one node of \p op per payload, for
/// each batch size and thread count: every node's result on every run
/// equals \p expected(frame, node), the kernel run fresh on the values
/// \p values(frame, node) binds.
template <class Values, class Expected>
void
CheckRetainedAcrossBatches(const char *what, const RigExecOpHandle &op,
                           const std::vector<const RigExecPortHandle *> &ins,
                           const RigExecPortHandle &output,
                           const std::vector<const void *> &payloads,
                           int frames, const Values &values,
                           const Expected &expected)
{
    std::vector<std::vector<std::vector<GfVec3f>>> want(frames);
    std::vector<std::vector<BoundValues>> bound(frames);
    for (int frame = 0; frame < frames; ++frame)
        for (size_t node = 0; node < payloads.size(); ++node) {
            want[frame].push_back(expected(frame, node));
            bound[frame].push_back(values(frame, node));
        }
    const size_t hardware =
        std::max<size_t>(1, std::thread::hardware_concurrency());
    for (const size_t threads : {size_t(1), size_t(2), size_t(3), hardware}) {
        auto tasks = RigExecCreateThreadTaskSystem(threads);
        for (const size_t batch : {0, 1, 2, 3, 7}) {
            RigExecRigDescBuilder b;
            std::vector<std::vector<RigExecInputId>> inputs;
            std::vector<RigExecOutputId> outs;
            for (const void *payload : payloads) {
                const RigExecNodeId node = b.AddOp(op, payload);
                inputs.emplace_back();
                for (const RigExecPortHandle *port : ins)
                    inputs.back().push_back(b.BindInput(node, *port));
                outs.push_back(b.BindOutput(node, output));
            }
            std::string error;
            RigExecCompileOptions compileOptions;
            compileOptions.maxBatchNodes = batch;
            RigExecEvaluatorOptions evaluatorOptions;
            evaluatorOptions.tasks = tasks.get();
            auto desc = b.Build(&error);
            auto program =
                desc ? RigExecCompile(*desc, compileOptions, &error) : nullptr;
            auto evaluator = program ? RigExecEvaluator::Create(
                                           program, evaluatorOptions, &error)
                                     : nullptr;
            CHECK(evaluator);
            if (!evaluator)
                return;
            for (int frame = 0; frame < frames; ++frame) {
                for (size_t node = 0; node < payloads.size(); ++node)
                    for (size_t i = 0; i < ins.size(); ++i)
                        CHECK(evaluator->SetInput(inputs[node][i],
                                                  bound[frame][node].values[i],
                                                  &error));
                CHECK(evaluator->Evaluate(&error));
                for (size_t node = 0; node < payloads.size(); ++node) {
                    const auto *actual = static_cast<const Points *>(
                        evaluator->GetOutput(outs[node]));
                    if (!actual || !SameBits(want[frame][node], *actual)) {
                        std::printf("%s: threads %zu batch %zu frame %d node "
                                    "%zu differs from a fresh run\n",
                                    what, threads, batch, frame, node);
                        CHECK(false);
                    }
                }
            }
        }
    }
}

/// Retained topology, binds and triangulations stay per node in batches
/// of any size on any thread count; a node whose rest moves rebinds.
void
TestRetainedStateBatches()
{
    using namespace rigExecOps;
    const size_t nodes = 5;
    const int frames = 4;
    {
        std::vector<Grid> rests;
        std::vector<WrinklePayload> settings(nodes);
        std::vector<const void *> payloads;
        for (size_t n = 0; n < nodes; ++n) {
            rests.emplace_back(int(6 + n), unsigned(9 + n), true);
            settings[n].settings.iterations = int(8 + n);
            payloads.push_back(&settings[n]);
        }
        const auto posed = [&](int frame, size_t n) {
            std::vector<GfVec3f> points = rests[n].points;
            for (GfVec3f &p : points)
                p = GfVec3f(p[0] * (0.6f + 0.1f * frame + 0.02f * n), p[1],
                            p[2] + 0.01f * p[1] * frame);
            return points;
        };
        CheckRetainedAcrossBatches(
            "wrinkle", Wrinkle(),
            {&WrinklePoints(), &WrinkleRest(), &WrinkleCounts(),
             &WrinkleIndices()},
            WrinkleOut(), payloads, frames,
            [&](int frame, size_t n) {
                BoundValues v;
                v.Add(ToStd(posed(frame, n)));
                v.Add(ToStd(rests[n].points));
                v.Add(ToArray(rests[n].counts));
                v.Add(ToArray(rests[n].indices));
                return v;
            },
            [&](int frame, size_t n) {
                std::vector<GfVec3f> expected = posed(frame, n);
                CHECK(RigExecApplyWrinkle(&expected, rests[n].points,
                                          rests[n].counts, rests[n].indices,
                                          settings[n].settings));
                return expected;
            });
    }
    {
        const Grid grid(9, 3);
        const GfVec3i d(3, 4, 2);
        const auto restCage =
            Cage(d, GfVec3f(-0.5f, -0.5f, -2), GfVec3f(8.5f, 8.5f, 2), 0, 1);
        LatticePayload settings;
        settings.divisions = {d[0], d[1], d[2]};
        const std::vector<const void *> payloads(nodes, &settings);
        // Odd nodes' rest points move from frame 2 on.
        const auto rest = [&](int frame, size_t n) {
            std::vector<GfVec3f> points = grid.points;
            for (GfVec3f &p : points)
                p += GfVec3f(0.01f * n, 0, 0);
            if (frame >= 2 && n % 2)
                for (GfVec3f &p : points)
                    p += GfVec3f(0.25f, -0.1f, 0.05f * frame);
            return points;
        };
        const auto posedCage = [&](int frame, size_t n) {
            return Cage(d, GfVec3f(-1, -0.2f, -2.5f), GfVec3f(9, 9.5f, 1.5f),
                        0.4f, unsigned(11 + frame * 7 + n));
        };
        CheckRetainedAcrossBatches(
            "lattice", Lattice(),
            {&LatticePoints(), &LatticeRestPoints(), &LatticeRestCage(),
             &LatticePosedCage()},
            LatticeOut(), payloads, frames,
            [&](int frame, size_t n) {
                BoundValues v;
                v.Add(ToStd(grid.points));
                v.Add(ToStd(rest(frame, n)));
                v.Add(ToStd(restCage));
                v.Add(ToStd(posedCage(frame, n)));
                return v;
            },
            [&](int frame, size_t n) {
                std::vector<GfVec3f> expected = grid.points;
                RigExecApplyLattice(&expected, rest(frame, n), restCage,
                                    posedCage(frame, n), d);
                return expected;
            });
    }
    {
        std::vector<Grid> surfaces;
        const Grid target(7, 15);
        SurfaceProjectPayload settings;
        settings.settings.mode = RigExecSurfaceSnapMode::Outside;
        settings.settings.offset = 0.15f;
        const std::vector<const void *> payloads(nodes, &settings);
        for (size_t n = 0; n < nodes; ++n)
            surfaces.emplace_back(int(5 + n), unsigned(32 + n));
        const auto moved = [&](int frame, size_t n) {
            std::vector<GfVec3f> points = surfaces[n].points;
            for (GfVec3f &p : points)
                p[2] += 0.05f * frame * p[0];
            return points;
        };
        const auto points = [&](int frame) {
            std::vector<GfVec3f> out = target.points;
            for (GfVec3f &p : out)
                p = GfVec3f(p[0] * 0.6f - 0.5f, p[1] * 0.6f - 0.5f,
                            p[2] * 0.5f + 0.7f - 0.1f * frame);
            return out;
        };
        const GfMatrix4d identity(1.0);
        CheckRetainedAcrossBatches(
            "surface snap", SurfaceProject(),
            {&SurfaceProjectPoints(), &SurfaceProjectSurface(),
             &SurfaceProjectCounts(), &SurfaceProjectIndices()},
            SurfaceProjectOut(), payloads, frames,
            [&](int frame, size_t n) {
                BoundValues v;
                v.Add(ToStd(points(frame)));
                v.Add(ToStd(moved(frame, n)));
                v.Add(ToArray(surfaces[n].counts));
                v.Add(ToArray(surfaces[n].indices));
                return v;
            },
            [&](int frame, size_t n) {
                std::vector<GfVec3f> expected = points(frame);
                CHECK((RigExecApplySurfaceSnapKernel<GfVec3f, GfVec3d>(
                    &expected, moved(frame, n), surfaces[n].counts,
                    surfaces[n].indices, settings.settings, identity, identity,
                    identity)));
                return expected;
            });
    }
}

/// Checks that need no frame fail compile, or the first evaluation that
/// gives a node inputs it cannot take, naming the node and the reason; a
/// failure only a frame can show stops that evaluation and publishes
/// nothing.
void
TestBuildTimeChecks()
{
    using namespace rigExecOps;
    std::string error;
    const auto compiles = [&](RigExecRigDescBuilder &b) {
        auto desc = b.Build(&error);
        return desc && RigExecCompile(*desc, {}, &error) != nullptr;
    };
    {
        SkinPayload skin;
        skin.elementSize = 0;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(Skin(), &skin);
        for (const RigExecPortHandle *port :
             {&SkinPoints(), &SkinTransforms(), &SkinIndices(), &SkinWeights()})
            b.BindInput(n, *port);
        b.BindOutput(n, SkinOut());
        CHECK(!compiles(b));
        CHECK(Contains(error, "node 0 (rig:Skin) is invalid: Skin: "
                              "elementSize must be at least 1"));
    }
    {
        MatrixDeformPayload matrix;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(MatrixDeform(), &matrix);
        b.BindInput(n, MatrixDeformPoints());
        b.BindInput(n, MatrixDeformTransform());
        b.BindInput(n, MatrixDeformWeightIndices());
        b.BindOutput(n, MatrixDeformOut());
        CHECK(!compiles(b));
        CHECK(Contains(error, "weight indices and weights go together"));
    }
    {
        LatticePayload lattice;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(Lattice(), &lattice);
        b.BindInput(n, LatticePoints());
        b.BindInput(n, LatticePosedCage());
        b.BindInput(n, LatticeRestPoints());
        b.BindOutput(n, LatticeOut());
        CHECK(!compiles(b));
        CHECK(Contains(error, "needs rest points and a rest cage"));
    }
    {
        BlendShapePayload blend;
        blend.surfaceFrame = true;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(BlendShape(), &blend);
        b.BindInput(n, BlendShapePoints());
        b.BindInput(n, BlendShapeWeights());
        b.BindOutput(n, BlendShapeOut());
        CHECK(!compiles(b));
        CHECK(Contains(error, "surface frame needs a usable rest mesh"));
    }
    // Counts the host writes: refused at the first evaluation that sees
    // them, and accepted once they fit.
    const Grid grid(4, 3);
    const Points in = ToStd(grid.points);
    const size_t n = grid.points.size();
    SkinPayload skin;
    skin.elementSize = 1;
    RigExecRigDescBuilder b;
    const RigExecNodeId node = b.AddOp(Skin(), &skin);
    const RigExecInputId points = b.BindInput(node, SkinPoints());
    const RigExecInputId transforms = b.BindInput(node, SkinTransforms());
    const RigExecInputId indices = b.BindInput(node, SkinIndices());
    const RigExecInputId weights = b.BindInput(node, SkinWeights());
    const RigExecInputId envelope = b.BindInput(node, SkinEnvelope());
    const RigExecOutputId out = b.BindOutput(node, SkinOut());
    auto program = RigExecCompile(*b.Build(&error), {}, &error);
    auto evaluator = RigExecEvaluator::Create(program);
    std::vector<rigExecStd::Mat4r> mats(2, rigExecStd::Mat4r(1.0));
    mats[1][3][0] = 0.5;
    const auto matArray = ToArray(mats);
    const RigExecArray<int> zeros(n);
    const RigExecArray<int> shortIndices(n - 1);
    std::vector<float> ones(n, 1.0f);
    const auto weightArray = ToArray(ones);
    std::vector<float> half(n, 0.5f);
    const auto envelopeArray = ToArray(half);
    const auto shortEnvelope = ToArray(std::vector<float>(n - 1, 0.5f));
    std::vector<int> wrong(n, 0);
    wrong[2] = 7;
    const auto outside = ToArray(wrong);
    CHECK(evaluator->SetInput(points, &in));
    CHECK(evaluator->SetInput(transforms, &matArray));
    CHECK(evaluator->SetInput(indices, &shortIndices));
    CHECK(evaluator->SetInput(weights, &weightArray));
    CHECK(evaluator->SetInput(envelope, &envelopeArray));
    CHECK(!evaluator->Evaluate(&error));
    CHECK(Contains(error, "node 0 (rig:Skin) is invalid: Skin: indices and "
                          "weights need elementSize per point"));
    CHECK(evaluator->SetInput(indices, &outside));
    CHECK(!evaluator->Evaluate(&error));
    CHECK(Contains(error, "an index is outside the influences"));
    CHECK(evaluator->SetInput(indices, &zeros));
    CHECK(evaluator->SetInput(envelope, &shortEnvelope));
    CHECK(!evaluator->Evaluate(&error));
    CHECK(Contains(error, "envelope length differs from the points"));
    CHECK(evaluator->SetInput(envelope, &envelopeArray));
    CHECK(evaluator->Evaluate(&error));
    const RigExecValueView good = evaluator->ViewOutput(out);
    const Points kept = *static_cast<const Points *>(evaluator->GetOutput(out));
    // A transform that is not finite is a frame's error: the output it was
    // writing holds no valid value; the view keeps the last good one.
    mats[0][0][0] = std::numeric_limits<double>::quiet_NaN();
    const auto badMats = ToArray(mats);
    CHECK(evaluator->SetInput(transforms, &badMats));
    CHECK(!evaluator->Evaluate(&error));
    CHECK(Contains(error, "node 0 (rig:Skin) failed: Skin: transforms must "
                          "be finite and affine"));
    std::string why;
    CHECK(!evaluator->GetOutput(out, &why));
    CHECK(Contains(why, "no valid value: node 0 (rig:Skin) failed"));
    CHECK(SamePoints(kept, *good.As<Points>(rigExecStd::Vec3fArray())));
}

/// What compile, or the first evaluation that binds the inputs, refuses of
/// the pose and solver ops, naming the node and the reason.
void
TestOpChecks()
{
    using namespace rigExecOps;
    std::string error;
    const auto compiles = [&](RigExecRigDescBuilder &b) {
        auto desc = b.Build(&error);
        return desc && RigExecCompile(*desc, {}, &error) != nullptr;
    };
    const auto bind = [](RigExecRigDescBuilder &b, RigExecNodeId n,
                         std::initializer_list<const RigExecPortHandle *> ins) {
        for (const RigExecPortHandle *port : ins)
            b.BindInput(n, *port);
    };
    {
        AutoClavicleOpPayload clavicle;
        clavicle.hasLimb = true;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(AutoClavicle(), &clavicle);
        bind(b, n,
             {&AutoClavicleTarget(), &AutoClaviclePivot(),
              &AutoClavicleAnchor(), &AutoClavicleAnchorDefault(),
              &AutoClavicleFkPosed(), &AutoClavicleFkDefault(),
              &AutoClavicleIkTarget(), &AutoClaviclePole(),
              &AutoClavicleIkBlend(), &AutoClavicleAmount()});
        b.BindOutput(n, AutoClavicleOut());
        CHECK(!compiles(b));
        CHECK(Contains(error, "node 0 (rig:AutoClavicle) is invalid: "
                              "AutoClavicle: needs three limb rest frames"));
    }
    {
        SpaceMatchPayload space;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(SpaceMatch(), &space);
        bind(b, n,
             {&SpaceMatchTarget(), &SpaceMatchChannels(),
              &SpaceMatchPosedDefault(), &SpaceMatchParentDefaultInverse(),
              &SpaceMatchParentPosed(), &SpaceMatchParentDefault(),
              &SpaceMatchSourceDefaults(), &SpaceMatchSourcePosed()});
        b.BindOutput(n, SpaceMatchValues());
        CHECK(!compiles(b));
        CHECK(Contains(error, "SpaceMatch: needs at least one space"));
        space.space.world = {0};
        space.space.hasCarry = true;
        RigExecRigDescBuilder carry;
        const RigExecNodeId c = carry.AddOp(SpaceMatch(), &space);
        bind(carry, c,
             {&SpaceMatchTarget(), &SpaceMatchChannels(),
              &SpaceMatchPosedDefault(), &SpaceMatchParentDefaultInverse(),
              &SpaceMatchParentPosed(), &SpaceMatchParentDefault(),
              &SpaceMatchSourceDefaults(), &SpaceMatchSourcePosed()});
        carry.BindOutput(c, SpaceMatchValues());
        CHECK(!compiles(carry));
        CHECK(Contains(error, "its switch's carry space is not fed"));
    }
    {
        IkFkMatchPayload match;
        RigExecRigDescBuilder b;
        const RigExecNodeId n = b.AddOp(IkFkMatch(), &match);
        const RigExecInputId sources = b.BindInput(n, IkFkMatchSources());
        bind(b, n,
             {&IkFkMatchEnabled(),
              &IkFkMatchWeight(),
              &IkFkMatchSwitch(),
              &IkFkMatchStretch(),
              &IkFkMatchSoftDistance(),
              &IkFkMatchUpperScale(),
              &IkFkMatchLowerScale(),
              &IkFkMatchPin(),
              &IkFkMatchTwist(),
              &IkFkMatchRests(),
              &IkFkMatchChannels(),
              &IkFkMatchHasSpace(),
              &IkFkMatchSpaceRest(),
              &IkFkMatchSpacePosed(),
              &IkFkMatchPoleMode(),
              &IkFkMatchPosedDefault(),
              &IkFkMatchParentDefaultInverse(),
              &IkFkMatchParentPosed(),
              &IkFkMatchParentDefault(),
              &IkFkMatchSourceDefaults(),
              &IkFkMatchSourcePosed(),
              &IkFkMatchActive()});
        b.BindOutput(n, IkFkMatchIkValues());
        auto desc = b.Build(&error);
        auto program = desc ? RigExecCompile(*desc, {}, &error) : nullptr;
        auto evaluator = program ? RigExecEvaluator::Create(program) : nullptr;
        CHECK(evaluator);
        if (!evaluator)
            return;
        const RigExecArray<rigExecStd::Mat4r> nine(9);
        CHECK(evaluator->SetInput(sources, &nine));
        CHECK(!evaluator->Evaluate(&error));
        CHECK(Contains(error, "node 0 (rig:IkFkMatch) is invalid: IkFkMatch: "
                              "needs 10 sources, 8 rests and 5 controls' "
                              "channels"));
    }
}

/// A skin, matrix, smooth and delta mush chain runs as one range chain:
/// every grain, thread count and the node-by-node run give the same bits,
/// in each SIMD mode.
void
TestRangeChain()
{
    using namespace rigExecOps;
    const Grid grid(40, 9);
    const size_t n = grid.points.size();
    const int elementSize = 2;
    std::vector<rigExecStd::Mat4r> mats(4, rigExecStd::Mat4r(1.0));
    for (size_t t = 0; t < mats.size(); ++t)
        mats[t][3][0] = 0.05 * double(t + 1);
    std::vector<int> indices(n * elementSize);
    std::vector<float> weights(n * elementSize, 0.5f);
    for (size_t i = 0; i < indices.size(); ++i)
        indices[i] = int((i * 5) % mats.size());
    const Points in = ToStd(grid.points);
    const auto matArray = ToArray(mats);
    const auto indexArray = ToArray(indices);
    const auto weightArray = ToArray(weights);
    const auto counts = ToArray(grid.counts);
    const auto faces = ToArray(grid.indices);
    rigExecStd::Mat4r move(1.0);
    move[3][1] = 0.25;
    SkinPayload skin;
    skin.elementSize = elementSize;
    MatrixDeformPayload matrix;
    DeltaMushPayload mush;
    mush.iterations = 3;
    RigExecRigDescBuilder b;
    const RigExecNodeId s = b.AddOp(Skin(), &skin);
    const RigExecNodeId m = b.AddOp(MatrixDeform(), &matrix);
    const RigExecNodeId sm = b.AddOp(Smooth(), &kSmoothPayload);
    const RigExecNodeId dm = b.AddOp(DeltaMush(), &mush);
    b.Connect(s, SkinOut(), m, MatrixDeformPoints());
    b.Connect(m, MatrixDeformOut(), sm, SmoothPoints());
    b.Connect(sm, SmoothOut(), dm, DeltaMushPoints());
    std::vector<std::pair<RigExecInputId, const void *>> inputs = {
        {b.BindInput(s, SkinPoints()), &in},
        {b.BindInput(s, SkinTransforms()), &matArray},
        {b.BindInput(s, SkinIndices()), &indexArray},
        {b.BindInput(s, SkinWeights()), &weightArray},
        {b.BindInput(m, MatrixDeformTransform()), &move},
        {b.BindInput(sm, SmoothCounts()), &counts},
        {b.BindInput(sm, SmoothIndices()), &faces},
        {b.BindInput(dm, DeltaMushRest()), &in},
        {b.BindInput(dm, DeltaMushCounts()), &counts},
        {b.BindInput(dm, DeltaMushIndices()), &faces},
    };
    const RigExecOutputId out = b.BindOutput(dm, DeltaMushOut());
    auto desc = b.Build();
    CHECK(desc);
    if (!desc)
        return;
    const size_t hardware =
        std::max<size_t>(1, std::thread::hardware_concurrency());
    auto wide = RigExecCreateThreadTaskSystem(hardware);
    for (const bool simd : {true, false}) {
        // Node by node: each op's program on its own, whole.
        Points stepped = in;
        {
            const auto step =
                [&](const RigExecOpHandle &op, const void *payload,
                    const RigExecPortHandle &pointsIn,
                    const RigExecPortHandle &pointsOut,
                    std::vector<
                        std::pair<const RigExecPortHandle *, const void *>>
                        bound) {
                    RigExecRigDescBuilder one;
                    const RigExecNodeId node = one.AddOp(op, payload);
                    std::vector<std::pair<RigExecInputId, const void *>> set = {
                        {one.BindInput(node, pointsIn), &stepped}};
                    for (const auto &[port, value] : bound)
                        set.push_back({one.BindInput(node, *port), value});
                    const RigExecOutputId result =
                        one.BindOutput(node, pointsOut);
                    RigExecCompileOptions options;
                    options.useSimd = simd;
                    auto program = RigExecCompile(*one.Build(), options);
                    auto evaluator = RigExecEvaluator::Create(program);
                    for (const auto &[id, value] : set)
                        CHECK(evaluator->SetInput(id, value));
                    CHECK(evaluator->Evaluate());
                    stepped = *static_cast<const Points *>(
                        evaluator->GetOutput(result));
                };
            step(Skin(), &skin, SkinPoints(), SkinOut(),
                 {{&SkinTransforms(), &matArray},
                  {&SkinIndices(), &indexArray},
                  {&SkinWeights(), &weightArray}});
            step(MatrixDeform(), &matrix, MatrixDeformPoints(),
                 MatrixDeformOut(), {{&MatrixDeformTransform(), &move}});
            step(Smooth(), &kSmoothPayload, SmoothPoints(), SmoothOut(),
                 {{&SmoothCounts(), &counts}, {&SmoothIndices(), &faces}});
            step(DeltaMush(), &mush, DeltaMushPoints(), DeltaMushOut(),
                 {{&DeltaMushRest(), &in},
                  {&DeltaMushCounts(), &counts},
                  {&DeltaMushIndices(), &faces}});
        }
        for (const size_t grain :
             {size_t(0), size_t(1), size_t(13), size_t(100), size_t(512)}) {
            RigExecCompileOptions options;
            options.useSimd = simd;
            options.rangeGrain = grain;
            auto program = RigExecCompile(*desc, options);
            for (RigExecTaskSystem *tasks :
                 {static_cast<RigExecTaskSystem *>(nullptr), gTasks.get(),
                  wide.get()}) {
                RigExecEvaluatorOptions evaluate;
                evaluate.tasks = tasks;
                auto evaluator = RigExecEvaluator::Create(program, evaluate);
                for (const auto &[id, value] : inputs)
                    CHECK(evaluator->SetInput(id, value));
                std::string error;
                CHECK(evaluator->Evaluate(&error));
                const auto *result =
                    static_cast<const Points *>(evaluator->GetOutput(out));
                const bool same = result && SamePoints(stepped, *result);
                if (!same)
                    std::printf("range chain: simd %d grain %zu differs\n",
                                int(simd), grain);
                CHECK(same);
            }
        }
        // In a host's schedule over groups it cuts, the skin reading the
        // host's points group by group and the chain keeping the values
        // only its own members read as one buffer per group.
        RigExecCompileOptions options;
        options.useSimd = simd;
        options.hostOrder = true;
        auto program = RigExecCompile(*desc, options);
        RigExecChainDesc chain;
        CHECK(program && RigExecProgramChainCount(*program) == 1 &&
              RigExecProgramChainAt(*program, 0, &chain));
        if (!program)
            continue;
        CHECK(chain.grouped == std::vector<char>({1, 1, 1, 0}));
        for (const uint32_t groups : {1u, 4u, 9u}) {
            std::vector<int> cut;
            for (uint32_t g = 0; g <= groups; ++g)
                cut.push_back(int(n * g / groups));
            std::vector<const void *> pointsAt(groups);
            for (uint32_t g = 0; g < groups; ++g)
                pointsAt[g] = in.Data() + cut[g];
            const RigExecOpGroups given{cut.data(), groups, pointsAt.data()};
            auto state = RigExecRunState::Create(program);
            for (const auto &[id, value] : inputs)
                CHECK(state->PointInput(id, value));
            std::string error;
            CHECK(state->PointInputGroups(inputs[0].first, &given, &error));
            CHECK(state->RunChainHead(0, cut.data(), groups, &error));
            for (uint32_t segment = 0; segment < chain.members.size();
                 ++segment)
                if (chain.segments[segment] == segment)
                    for (uint32_t g = 0; g < groups; ++g)
                        CHECK(state->RunChainRange(0, segment, g, &error));
            RigExecValueRef ref;
            CHECK(RigExecResolveNodeOutput(*program, dm, DeltaMushOut(), &ref));
            const auto *result =
                static_cast<const Points *>(state->GetValue(ref));
            const bool same = result && SamePoints(stepped, *result);
            if (!same)
                std::printf("host range chain: simd %d groups %u differs\n",
                            int(simd), groups);
            CHECK(same);
            CHECK(
                RigExecResolveNodeOutput(*program, m, MatrixDeformOut(), &ref));
            CHECK(!state->GetValue(ref));
            const RigExecInputId transform = inputs[4].first;
            CHECK(!state->PointInputGroups(transform, &given, &error));
        }
    }
}

/// The per-frame time of a deform chain (skin, matrix, smooth) over a large
/// mesh, whole and cut into the scene's ranges on worker threads; every
/// setting gives the same bits.
void
ReportRangeTiming()
{
    using namespace rigExecOps;
    const Grid grid(400, 7);
    const size_t n = grid.points.size();
    const int elementSize = 4;
    std::vector<rigExecStd::Mat4r> mats(8, rigExecStd::Mat4r(1.0));
    std::vector<int> indices(n * elementSize);
    std::vector<float> weights(n * elementSize);
    for (size_t i = 0; i < n; ++i)
        for (int s = 0; s < elementSize; ++s) {
            indices[i * elementSize + s] = int((i + size_t(s) * 3) % 8);
            weights[i * elementSize + s] = 0.25f;
        }
    const Points in = ToStd(grid.points);
    const auto indexArray = ToArray(indices);
    const auto weightArray = ToArray(weights);
    const auto counts = ToArray(grid.counts);
    const auto faces = ToArray(grid.indices);
    SkinPayload skin;
    skin.elementSize = elementSize;
    MatrixDeformPayload matrix;
    RigExecRigDescBuilder b;
    const RigExecNodeId s = b.AddOp(Skin(), &skin);
    const RigExecNodeId m = b.AddOp(MatrixDeform(), &matrix);
    const RigExecNodeId sm = b.AddOp(Smooth(), &kSmoothPayload);
    b.Connect(s, SkinOut(), m, MatrixDeformPoints());
    b.Connect(m, MatrixDeformOut(), sm, SmoothPoints());
    const RigExecInputId points = b.BindInput(s, SkinPoints());
    const RigExecInputId transforms = b.BindInput(s, SkinTransforms());
    const RigExecInputId skinIndices = b.BindInput(s, SkinIndices());
    const RigExecInputId skinWeights = b.BindInput(s, SkinWeights());
    const RigExecInputId transform = b.BindInput(m, MatrixDeformTransform());
    const RigExecInputId faceCounts = b.BindInput(sm, SmoothCounts());
    const RigExecInputId faceIndices = b.BindInput(sm, SmoothIndices());
    const RigExecOutputId out = b.BindOutput(sm, SmoothOut());
    auto desc = b.Build();
    const size_t hardware =
        std::max<size_t>(1, std::thread::hardware_concurrency());
    auto wide = RigExecCreateThreadTaskSystem(hardware);
    struct Setting {
        const char *name;
        size_t grain;
        RigExecTaskSystem *tasks;
    };
    const Setting settings[] = {
        {"whole, inline", 0, nullptr},
        {"ranges of 512, 4 threads", 512, gTasks.get()},
        {"ranges of 512, all threads", 512, wide.get()},
    };
    Points first;
    for (const Setting &setting : settings) {
        RigExecCompileOptions options;
        options.rangeGrain = setting.grain;
        options.rangeThreshold = 4096;
        RigExecEvaluatorOptions evaluate;
        evaluate.tasks = setting.tasks;
        auto program = desc ? RigExecCompile(*desc, options) : nullptr;
        auto evaluator =
            program ? RigExecEvaluator::Create(program, evaluate) : nullptr;
        CHECK(evaluator);
        if (!evaluator)
            return;
        evaluator->SetInput(points, &in);
        evaluator->SetInput(skinIndices, &indexArray);
        evaluator->SetInput(skinWeights, &weightArray);
        evaluator->SetInput(faceCounts, &counts);
        evaluator->SetInput(faceIndices, &faces);
        const int frames = 20;
        double seconds = 0.0;
        for (int frame = -2; frame < frames; ++frame) {
            for (size_t t = 0; t < mats.size(); ++t)
                mats[t][3][0] = 0.01 * double(frame + 3) * double(t);
            const auto matArray = ToArray(mats);
            rigExecStd::Mat4r move(1.0);
            move[3][1] = 0.1 * double(frame);
            evaluator->SetInput(transforms, &matArray);
            evaluator->SetInput(transform, &move);
            const auto start = std::chrono::steady_clock::now();
            CHECK(evaluator->Evaluate());
            const auto stop = std::chrono::steady_clock::now();
            if (frame >= 0)
                seconds += std::chrono::duration<double>(stop - start).count();
        }
        const auto &result =
            *static_cast<const Points *>(evaluator->GetOutput(out));
        if (first.Empty())
            first = result;
        CHECK(SamePoints(first, result));
        std::printf("range timing: %zu points, %s: %.2f ms per frame\n", n,
                    setting.name, 1000.0 * seconds / frames);
    }
}

int
main()
{
    std::vector<std::string> errors;
    gTasks = RigExecCreateThreadTaskSystem(4);
    if (!RigExecRegistry::Initialize(RigExecLinkedRegistrations(), &errors)) {
        for (const std::string &e : errors)
            std::printf("%s\n", e.c_str());
        return 1;
    }
    TestSmooth();
    TestSmoothWeights();
    TestVolumeCorrect();
    TestDeltaMush();
    TestDeltaMushWeights();
    TestLattice();
    TestLatticeWeights();
    TestWrinkle();
    TestSurfaceProject();
    TestRetainedState();
    TestRetainedStateBatches();
    TestMatrixDeform();
    TestMatrixDeformWeights();
    TestSparseWalkReuseKeepsTheKernelBits();
    TestMoverTransform();
    TestSkin();
    TestBlendShape();
    TestBlendShapeWeights();
    TestBlendShapeLiveSamples();
    TestRecomputeNormals();
    TestRecomputeExtent();
    TestWire();
    TestWireWeights();
    TestPosedWireRidesItsSpace();
    TestRibbon();
    TestSurfaceProjector();
    TestShaderDials();
    TestConstraints();
    TestWeightFields();
    TestChainSolvers();
    TestFrameBlend();
    TestRibbonFrames();
    TestSingleChainIk();
    TestPoseCommit();
    TestSplineIk();
    TestSkeleton2dSteadyFrame();
    TestRangeChain();
    TestBuildTimeChecks();
    TestOpChecks();
    ReportRangeTiming();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
