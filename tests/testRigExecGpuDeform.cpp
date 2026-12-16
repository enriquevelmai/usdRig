#include "rigExec/api/rigEvaluator.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/gpuDeformTranslation.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/types.h"
#include "rigExecGpu/gpuRunner.h"
#include "opRunners/geometryOpRunner.h"
#include "rigExecMath/gpuDeformProgram.h"
#include "rigExecMath/realConvert.h"
#include "rigExecMath/weightFieldKernel.h"

#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/rotation.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/plug/registry.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/stage.h"

#include "rigExecFrameRead.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>

using namespace rigExec;
using rigExecTest::ReadFrame;
PXR_NAMESPACE_USING_DIRECTIVE

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,        \
                         __LINE__, #cond);                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

namespace {

constexpr size_t kPoints = 2000;
// Points span about +-50 units; float rounding of a 4x3 affine there is a
// few 1e-6, and a chain compounds it.
constexpr float kTolerance = 2e-4f;

std::mt19937 g_random(1234);
uint64_t g_baseVersion = 0;

float
Uniform(float lo, float hi)
{
    return std::uniform_real_distribution<float>(lo, hi)(g_random);
}

std::vector<GfVec3f>
Mesh()
{
    std::vector<GfVec3f> points(kPoints);
    for (size_t i = 0; i < kPoints; ++i) {
        points[i] =
            GfVec3f(Uniform(-50, 50), Uniform(-50, 50), Uniform(-50, 50));
    }
    return points;
}

GfMatrix4d
RandomTransform(bool scaled)
{
    GfMatrix4d m(1.0);
    m.SetRotate(GfRotation(
        GfVec3d(Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1)).GetNormalized(),
        Uniform(-120, 120)));
    if (scaled) {
        GfMatrix4d s(1.0);
        s.SetScale(GfVec3d(Uniform(0.7f, 1.4f), Uniform(0.7f, 1.4f),
                           Uniform(0.7f, 1.4f)));
        m = s * m;
    }
    m.SetTranslateOnly(
        GfVec3d(Uniform(-20, 20), Uniform(-20, 20), Uniform(-20, 20)));
    return m;
}

RigExecWeightPacket
FullStrength()
{
    return RigExecWeightPacket::Constant(1.0f);
}

RigExecWeightPacket
DenseWeights()
{
    RigExecWeightPacket w;
    w.representation = TfToken("dense");
    w.rangePolicy = TfToken("strict");
    w.values.resize(kPoints);
    for (size_t i = 0; i < kPoints; ++i) {
        // Mostly endpoints, as authored falloffs are.
        const float r = Uniform(0, 1);
        w.values[i] = r < 0.3f ? 0.0f : r < 0.6f ? 1.0f : Uniform(0, 1);
    }
    w.valid = true;
    return w;
}

RigExecWeightPacket
SparseWeights()
{
    RigExecWeightPacket w;
    w.representation = TfToken("sparse");
    w.rangePolicy = TfToken("strict");
    for (size_t i = 0; i < kPoints; i += 3) {
        w.indices.push_back(int(i));
        w.values.push_back(Uniform(0, 1));
    }
    w.defaultWeight = 0.0f;
    w.valid = true;
    return w;
}

float
MaxError(const std::vector<GfVec3f> &a, const std::vector<float> &b)
{
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            worst = std::max(worst, std::fabs(a[i][k] - b[3 * i + k]));
    return worst;
}

std::vector<float>
Flat(const std::vector<GfVec3f> &points)
{
    std::vector<float> out(points.size() * 3);
    for (size_t i = 0; i < points.size(); ++i)
        for (int k = 0; k < 3; ++k)
            out[3 * i + k] = points[i][k];
    return out;
}

struct Revision {
    RigExecRevisionOp op;
    RigExecMoverParameters packet;
    std::vector<RigExecBlendChannel> channels;
    /// A sphere weight measured on the points entering the revision, and
    /// whether the last one measured blends it.
    const RigExecGpuSphereWeight *measures = nullptr;
    bool measured = false;
};

/// \p sphere over \p points by the CPU's field kernel.
std::vector<float>
SphereWeights(const RigExecGpuSphereWeight &sphere,
              const std::vector<GfVec3f> &points)
{
    GfMatrix4d toSphere(1.0);
    toSphere.SetRotateOnly(sphere.toSphere);
    toSphere = GfMatrix4d(1.0).SetTranslate(-sphere.centre) * toSphere;
    RigExecFalloffKernelParams falloff;
    falloff.falloffMin = sphere.falloffMin;
    falloff.falloffMax = sphere.falloffMax;
    falloff.invert = sphere.invert;
    falloff.strength = sphere.strength;
    falloff.curve = sphere.falloff;
    falloff.curveCount = sphere.falloffCount;
    std::vector<float> weights(points.size());
    RigExecSphereWeightFieldKernel<RrVec3f, RrVec3r>(
        RigExecAsRr(points.data()), 0, points.size(), RigExecToRr(toSphere),
        falloff, RigExecToRr(sphere.positive), RigExecToRr(sphere.negative),
        weights.data());
    for (float &w : weights)
        CHECK(RigExecApplyWeightRangeKernel(true, &w));
    return weights;
}

RigExecMoverParameters
MatrixPacket(const RigExecWeightPacket &weights, bool radial)
{
    RigExecMoverParameters p;
    p.kind = TfToken("matrix");
    p.valid = true;
    p.transform = RandomTransform(false);
    p.radialWeight = radial;
    p.weights = weights;
    return p;
}

RigExecMoverParameters
SkinPacket(const char *method, bool scaled, size_t influences, int k)
{
    RigExecMoverParameters p;
    p.kind = TfToken("skin");
    p.valid = true;
    p.skinningMethod = TfToken(method);
    p.skinElementSize = k;
    p.weights = FullStrength();
    for (size_t t = 0; t < influences; ++t)
        p.skinTransforms.push_back(RandomTransform(scaled && t % 3 == 0));
    for (size_t i = 0; i < kPoints; ++i) {
        float total = 0.0f;
        for (int s = 0; s < k; ++s) {
            p.skinIndices.push_back(int((i * 7 + size_t(s) * 13) % influences));
            // Some points short of one, so the complement enters.
            float w = s == k - 1 ? std::max(0.0f, (i % 5 ? 1.0f : 0.8f) - total)
                                 : Uniform(0, 1.0f - total) * 0.6f;
            if (s == 1 && i % 4 == 0)
                w = 0.0f;
            p.skinWeights.push_back(w);
            total += w;
        }
    }
    return p;
}

std::vector<RigExecBlendChannel>
BlendChannels()
{
    std::vector<RigExecBlendChannel> channels;
    for (int c = 0; c < 4; ++c) {
        RigExecBlendChannel channel;
        channel.weight = c == 3 ? 0.0f : Uniform(0.1f, 1.3f);
        const int samples = 1 + c % 3;
        for (int s = 0; s < samples; ++s) {
            auto layout = std::make_shared<RigExecBlendSampleLayout>();
            layout->pointCount = kPoints;
            for (size_t i = size_t(c + s); i < kPoints; i += size_t(5 + c)) {
                layout->indices.push_back(int(i));
                layout->offsets.emplace_back(Uniform(-2, 2), Uniform(-2, 2),
                                             Uniform(-2, 2));
            }
            layout->valid = true;
            RigExecBlendSampleData sample;
            sample.activation = float(s + 1) / float(samples);
            sample.layout = layout;
            channel.samples.push_back(sample);
        }
        channels.push_back(channel);
    }
    return channels;
}

RigExecMoverParameters
BlendPacket(const std::vector<RigExecBlendChannel> &channels,
            const RigExecWeightPacket &weights)
{
    RigExecMoverParameters p;
    p.kind = TfToken("blendShape");
    p.valid = true;
    p.weights = weights;
    const std::vector<GfVec3f> base(kPoints, GfVec3f(0));
    CHECK(RigExecSumBlendChannels(channels, base, &p.blendDeltas));
    return p;
}

RigExecMoverParameters
WirePacket(const RigExecWeightPacket &weights, bool sparseBinds)
{
    RigExecMoverParameters p;
    p.kind = TfToken("wire");
    p.valid = true;
    p.curveOrder = 4;
    p.curveKnots = {0, 0, 0, 0, 0.3, 0.6, 1, 1, 1, 1};
    for (int j = 0; j < 6; ++j) {
        p.restPoints.emplace_back(float(j) * 15.0f - 40.0f, 0.0f, 0.0f);
        p.auxPoints.push_back(p.restPoints.back() + GfVec3f(Uniform(-3, 3),
                                                            Uniform(-3, 3),
                                                            Uniform(-3, 3)));
    }
    const size_t binds = sparseBinds ? weights.indices.size() : kPoints;
    for (size_t i = 0; i < binds; ++i)
        p.wireBindCoords.push_back(GfVec2f(Uniform(0, 1), Uniform(0, 30)));
    p.dropoffDistance = 25.0;
    p.weights = weights;
    return p;
}

/// Runs \p revisions through the CPU kernels and through the translated
/// program, and returns the worst coordinate difference (or a large number
/// where either path refused). The points entering are \p base, or a random
/// cloud.
float
Compare(const std::vector<Revision> &revisions,
        RigExecGpuDeformTranslation *translation, bool expectApplies = true,
        const std::vector<GfVec3f> *base = nullptr)
{
    const std::vector<GfVec3f> mesh = base ? *base : Mesh();
    std::vector<GfVec3f> cpu = mesh;
    std::vector<RigExecGpuRevisionInput> inputs;
    RigExecWeightPacket weighed = DenseWeights();
    for (const Revision &r : revisions) {
        std::vector<GfVec3f> before = cpu;
        RigExecGeometryOpRunner runner;
        if (r.measures)
            weighed.values = SphereWeights(*r.measures, cpu);
        RigExecMoverParameters packet = r.packet;
        if (r.measured)
            packet.weights = weighed;
        const bool applied = RigExecRunGeometryOp(
            r.op, packet,
            r.op == RigExecRevisionOp::BlendShape ? &r.channels : nullptr,
            std::vector<GfVec3f>(kPoints, GfVec3f(0)), runner, cpu);
        if (!applied)
            cpu = before;
        CHECK(applied == expectApplies);
        RigExecGpuRevisionInput in;
        in.op = r.op;
        in.parameters = &r.packet;
        in.channels =
            r.op == RigExecRevisionOp::BlendShape ? &r.channels : nullptr;
        in.applies = applied;
        in.measures = r.measures;
        in.measured = r.measured;
        inputs.push_back(in);
    }
    RigExecGpuDeformFrame frame;
    std::string why;
    if (!translation->Translate(inputs, kPoints, &frame, &why)) {
        std::fprintf(stderr, "translation refused: %s\n", why.c_str());
        return 1e9f;
    }
    std::vector<float> judge = Flat(mesh);
    if (!RigExecRunGpuDeformChain(frame, judge.data()))
        return 1e9f;
    float error = MaxError(cpu, judge);
    if (RigExecGpuDeviceAvailable(nullptr)) {
        const std::vector<float> base = Flat(mesh);
        std::vector<float> device(base.size(), 0.0f);
        std::vector<RigExecGpuDeformJob> jobs(1);
        jobs[0].chain = 1;
        jobs[0].frame = &frame;
        jobs[0].base = base.data();
        jobs[0].baseVersion = ++g_baseVersion;
        jobs[0].out = device.data();
        CHECK(RigExecGpuRunDeform(&jobs));
        CHECK(jobs[0].ok);
        float worst = 0.0f;
        for (size_t k = 0; k < device.size(); ++k)
            worst = std::max(worst, std::fabs(device[k] - judge[k]));
        if (!(worst <= kTolerance)) {
            std::fprintf(stderr, "device vs judge %.3g\n", worst);
            ++g_failures;
        }
        error = std::max(error, MaxError(cpu, device));
    }
    return error;
}

float
CompareOne(RigExecRevisionOp op, const RigExecMoverParameters &packet,
           const std::vector<RigExecBlendChannel> &channels = {})
{
    RigExecGpuDeformTranslation translation;
    return Compare({{op, packet, channels}}, &translation);
}

// A bumpy sheet of kPoints points, in quads: a surface a delta mush has
// frames on, which a random cloud is not.
constexpr size_t kSheetColumns = 50;

std::vector<GfVec3f>
Sheet()
{
    std::vector<GfVec3f> points(kPoints);
    for (size_t i = 0; i < kPoints; ++i) {
        const float x = float(i % kSheetColumns), y = float(i / kSheetColumns);
        points[i] = GfVec3f(x + Uniform(-0.2f, 0.2f), y + Uniform(-0.2f, 0.2f),
                            1.5f * std::sin(0.6f * x) * std::cos(0.4f * y) +
                                Uniform(-0.25f, 0.25f));
    }
    return points;
}

void
SheetFaces(std::vector<int> *counts, std::vector<int> *indices)
{
    const int columns = int(kSheetColumns), rows = int(kPoints / kSheetColumns);
    for (int r = 0; r + 1 < rows; ++r)
        for (int c = 0; c + 1 < columns; ++c) {
            const int a = r * columns + c;
            counts->push_back(4);
            indices->insert(indices->end(),
                            {a, a + 1, a + columns + 1, a + columns});
        }
}

// A skin that bends the sheet between two frames, its weights falling off
// along x.
RigExecMoverParameters
SheetSkinPacket()
{
    RigExecMoverParameters p;
    p.kind = TfToken("skin");
    p.valid = true;
    p.skinningMethod = TfToken("classicLinear");
    p.skinElementSize = 2;
    p.weights = FullStrength();
    GfMatrix4d bent(1.0);
    bent.SetRotate(GfRotation(GfVec3d(0, 1, 0), 35.0));
    bent.SetTranslateOnly(GfVec3d(3, -2, 5));
    p.skinTransforms = {GfMatrix4d(1.0), bent};
    for (size_t i = 0; i < kPoints; ++i) {
        const float w = float(i % kSheetColumns) / float(kSheetColumns - 1);
        p.skinIndices.insert(p.skinIndices.end(), {0, 1});
        p.skinWeights.insert(p.skinWeights.end(), {1.0f - w, w});
    }
    return p;
}

RigExecMoverParameters
MushPacket(const std::vector<GfVec3f> &rest,
           RigExecDeltaMushSmoothing smoothing,
           RigExecDeltaMushFrameTransport transport,
           const RigExecWeightPacket &weights)
{
    RigExecMoverParameters p;
    p.kind = TfToken("deltaMush");
    p.valid = true;
    p.restPoints = rest;
    SheetFaces(&p.topologyCounts, &p.topologyIndices);
    p.mushIterations = 12;
    p.mushStep = 0.45f;
    p.mushSettings.smoothing = smoothing;
    p.mushSettings.frameTransport = transport;
    p.weights = weights;
    return p;
}

void
Report(const char *name, float error)
{
    std::printf("%-28s max error %.3g\n", name, error);
    if (!(error <= kTolerance)) {
        std::fprintf(stderr, "%s: error %.3g over %.3g\n", name, error,
                     kTolerance);
        ++g_failures;
    }
}

constexpr int kStartupCallers = 8;
std::atomic<bool> g_startupGo{false};
std::atomic<int> g_startupSettled{0};
bool g_startupResults[kStartupCallers] = {};

bool
CheckDeviceStartup()
{
    std::vector<std::thread> callers;
    for (int i = 0; i < kStartupCallers; ++i) {
        callers.push_back(std::thread([i] {
            while (!g_startupGo.load(std::memory_order_acquire))
                std::this_thread::yield();
            g_startupResults[i] = RigExecGpuDeviceAvailable(nullptr);
            g_startupSettled.fetch_add(1, std::memory_order_release);
        }));
    }
    g_startupGo.store(true, std::memory_order_release);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (g_startupSettled.load(std::memory_order_acquire) < kStartupCallers &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    const bool settled =
        g_startupSettled.load(std::memory_order_acquire) == kStartupCallers;
    CHECK(settled);
    if (!settled) {
        for (std::thread &t : callers)
            t.detach();
        return false;
    }
    for (std::thread &t : callers)
        t.join();
    for (int i = 1; i < kStartupCallers; ++i)
        CHECK(g_startupResults[i] == g_startupResults[0]);
    CHECK(RigExecGpuDeviceAvailable(nullptr) == g_startupResults[0]);
    CHECK(RigExecGpuDeviceAvailable(nullptr) == g_startupResults[0]);
    return true;
}

} // namespace

/// A body-sized chain on the device: 26,276 points through correctives,
/// fifty clusters and a dual-quaternion skin, timed per run.

void
SetEnv(const char *name, const char *value)
{
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

constexpr size_t kBodyPoints = 12000;
const SdfPath kSkinRig("/Asset/Rig");
const SdfPath kBodyPointsPath("/Asset/Geom/Body.points");

// A mesh moved by sparse blend shapes and skinned twice, linear then dual
// quaternion, by two animated controls: a chain of op members cut into
// vertex groups.
UsdStageRefPtr
MakeSkinRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(kSkinRig, TfToken("RigExecRoot"));
    const UsdPrim alongX = stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"),
                                             TfToken("RigExecControl"));
    const UsdPrim alongY = stage->DefinePrim(SdfPath("/Asset/Rig/AlongY"),
                                             TfToken("RigExecControl"));
    UsdAttribute tx = alongX.GetAttribute(TfToken("avars:tx"));
    UsdAttribute ty = alongY.GetAttribute(TfToken("avars:ty"));
    for (int t = 1; t <= 4; ++t) {
        tx.Set(10.0 + 0.7 * double(t), UsdTimeCode(double(t)));
        ty.Set(-20.0 + 1.3 * double(t), UsdTimeCode(double(t)));
    }
    const UsdPrim mesh =
        stage->DefinePrim(kBodyPointsPath.GetPrimPath(), TfToken("Mesh"));
    VtVec3fArray points(kBodyPoints);
    VtIntArray indices(kBodyPoints * 2);
    VtFloatArray weights(kBodyPoints * 2);
    for (size_t i = 0; i < kBodyPoints; ++i) {
        points[i] = GfVec3f(float(i % 100) * 0.5f - 25.0f,
                            float(i / 100) * 0.4f - 24.0f, float(i % 7) * 1.5f);
        indices[i * 2] = 0;
        indices[i * 2 + 1] = 1;
        weights[i * 2] = float(i % 100) / 99.0f;
        weights[i * 2 + 1] = 1.0f - weights[i * 2];
    }
    mesh.GetAttribute(TfToken("points")).Set(points);
    // Two channels of sparse targets, one with an in-between.
    const auto shape = [&](const char *name, float lift, size_t from) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(std::string("/Asset/Targets/") + name),
                              TfToken("BlendShape"));
        VtVec3fArray offsets;
        VtIntArray at;
        for (size_t i = from; i < kBodyPoints; i += 3) {
            at.push_back(int(i));
            offsets.push_back(GfVec3f(0.1f, lift, -0.05f * float(i % 5)));
        }
        prim.CreateAttribute(TfToken("offsets"),
                             SdfValueTypeNames->Vector3fArray, false)
            .Set(offsets);
        prim.CreateAttribute(TfToken("pointIndices"),
                             SdfValueTypeNames->IntArray, false)
            .Set(at);
        return prim.GetPath();
    };
    const auto input = [&](const char *name,
                           std::vector<std::pair<float, SdfPath>> samples,
                           double scale) {
        const SdfPath path =
            SdfPath("/Asset/Rig/BlendInputs").AppendChild(TfToken(name));
        const UsdPrim prim =
            stage->DefinePrim(path, TfToken("RigExecBlendInput"));
        UsdAttribute weight = prim.CreateAttribute(TfToken("inputs:weight"),
                                                   SdfValueTypeNames->Float);
        for (int t = 1; t <= 4; ++t)
            weight.Set(float(scale * t), UsdTimeCode(double(t)));
        SdfPathVector paths;
        int n = 0;
        for (const auto &[activation, target] : samples) {
            const UsdPrim sample = stage->DefinePrim(
                path.AppendChild(TfToken("K" + std::to_string(n++))),
                TfToken("RigExecBlendSample"));
            sample
                .CreateAttribute(TfToken("rigExec:activation"),
                                 SdfValueTypeNames->Float)
                .Set(activation);
            sample.CreateRelationship(TfToken("rigExec:blendShape"))
                .SetTargets({target});
            paths.push_back(sample.GetPath());
        }
        prim.CreateRelationship(TfToken("rigExec:samples")).SetTargets(paths);
        return path;
    };
    const SdfPath smile = input(
        "Smile",
        {{0.5f, shape("SmileHalf", 0.5f, 0)}, {1.0f, shape("Smile", 1.2f, 0)}},
        0.2);
    const SdfPath brow = input("Brow", {{1.0f, shape("Brow", -0.7f, 1)}}, 0.15);
    const UsdPrim blend = stage->DefinePrim(SdfPath("/Asset/Rig/Blend"),
                                            TfToken("RigExecBlendShapeMover"));
    blend.ApplyAPI(TfToken("RigExecMoverAPI"));
    blend.CreateRelationship(TfToken("rigExec:moves"))
        .SetTargets({kBodyPointsPath});
    blend.CreateRelationship(TfToken("rigExec:blendInputs"))
        .SetTargets({smile, brow});
    blend
        .CreateAttribute(TfToken("inputs:defaultWeight"),
                         SdfValueTypeNames->Float)
        .Set(1.0f);
    int k = 0;
    for (const char *method : {"classicLinear", "dualQuaternion"}) {
        const UsdPrim skin =
            stage->DefinePrim(SdfPath("/Asset/Rig/Skin_" + std::to_string(k++)),
                              TfToken("RigExecSkinMover"));
        skin.ApplyAPI(TfToken("RigExecMoverAPI"));
        skin.GetRelationship(TfToken("rigExec:moves"))
            .SetTargets({kBodyPointsPath});
        skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        skin.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets({alongX.GetPath(), alongY.GetPath()});
        skin.CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(2);
        skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(weights);
        skin.CreateAttribute(TfToken("rigExec:skinningMethod"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(method));
    }
    return stage;
}

VtVec3fArray
PointsOf(const RigExecRigPose &pose, const SdfPath &path)
{
    const auto found = ReadFrame(pose).movedProperties.find(path);
    if (!pose.valid || found == ReadFrame(pose).movedProperties.end())
        return VtVec3fArray();
    if (found->second.IsHolding<VtVec3fArray>())
        return found->second.UncheckedGet<VtVec3fArray>();
    if (!found->second.IsHolding<RigExecGpuDeformPublication>())
        return VtVec3fArray();
    // A program in place of the points: what the CPU judge makes of it.
    const auto &program =
        found->second.UncheckedGet<RigExecGpuDeformPublication>();
    VtVec3fArray points = program.base;
    if (!program.layout || !program.frame)
        return VtVec3fArray();
    const RigExecGpuDeformFrame frame{program.layout, *program.frame};
    RigExecRunGpuDeformProgram(frame, reinterpret_cast<float *>(points.data()),
                               0, points.size());
    return points;
}

VtVec3fArray
BodyOf(const RigExecRigPose &pose)
{
    return PointsOf(pose, kBodyPointsPath);
}

const RigExecBakedProgramImpl::GeomChain *
BodyChain(const RigExecRigEvaluator &evaluator)
{
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    if (!program)
        return nullptr;
    const RigExecBakedProgramImpl &B =
        RigExecBakedProgramAccess::StepGraph(*program);
    for (const auto &chain : B.chains)
        if (chain.target == kBodyPointsPath)
            return &chain;
    return nullptr;
}

// A chain of op skins and blends on the GPU: it runs no legacy chain step; its head
// runs in the graph and its members on the device at the boundary, or, with
// no device, as op bodies there, bit for bit the CPU's.
void
TestSkinOpChainOnDevice(bool device, void (*registerRunner)(), const char *name)
{
    UsdStageRefPtr stage = MakeSkinRig();
    RigExecRigEvaluator cpu(stage, kSkinRig);
    CHECK(cpu.Compile());
    SetEnv("RIGEXEC_GPU_DEFORM", "readback");
    RigExecRigEvaluator readback(stage, kSkinRig);
    CHECK(readback.Compile());
    SetEnv("RIGEXEC_GPU_DEFORM", "shader");
    RigExecRigEvaluator shader(stage, kSkinRig);
    shader.SetAcceptsGpuDeformPublications(true);
    CHECK(shader.Compile());
    SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
    if (!readback.GetBakedProgram() || !shader.GetBakedProgram()) {
        CHECK(false);
        return;
    }
    for (const RigExecRigEvaluator *evaluator : {&readback, &shader}) {
        const RigExecBakedProgramImpl &B =
            RigExecBakedProgramAccess::StepGraph(*evaluator->GetBakedProgram());
        size_t ranges = 0;
        for (const RigExecBakedStep &step : B.steps) {
            ranges += step.kind == RigExecBakedStepKind::OpChainRange;
        }
        CHECK(ranges >= 2);
        const RigExecBakedProgramImpl::GeomChain *chain = BodyChain(*evaluator);
        CHECK(chain && chain->gpu &&
              chain->gpuReadback == (evaluator == &readback));
    }

    RigExecSetGpuDeformRunner(nullptr);
    for (int t = 1; t <= 4; ++t) {
        const VtVec3fArray a = BodyOf(cpu.Evaluate(UsdTimeCode(t)));
        const VtVec3fArray b = BodyOf(readback.Evaluate(UsdTimeCode(t)));
        CHECK(a.size() == kBodyPoints && a == b);
        const RigExecBakedProgramImpl::GeomChain *chain = BodyChain(readback);
        CHECK(chain && chain->gpuTranslated && chain->gpuLastSerial == 0);
    }

    registerRunner();
    float worst = 0.0f;
    for (int t = 1; t <= 4; ++t) {
        const VtVec3fArray a = BodyOf(cpu.Evaluate(UsdTimeCode(t)));
        const RigExecRigPose deformed = readback.Evaluate(UsdTimeCode(t + 0.5));
        const VtVec3fArray b = BodyOf(readback.Evaluate(UsdTimeCode(t)));
        const VtVec3fArray c = BodyOf(shader.Evaluate(UsdTimeCode(t)));
        CHECK(deformed.valid);
        CHECK(a.size() == kBodyPoints && b.size() == a.size() &&
              c.size() == a.size());
        for (size_t i = 0; i < a.size() && i < b.size() && i < c.size(); ++i)
            for (int axis = 0; axis < 3; ++axis)
                worst = std::max({worst, std::fabs(a[i][axis] - b[i][axis]),
                                  std::fabs(a[i][axis] - c[i][axis])});
        const RigExecBakedProgramImpl::GeomChain *chain = BodyChain(readback);
        if (device)
            CHECK(chain && chain->gpuLastSerial != 0);
        else
            CHECK(a == b);
    }
    std::printf("op skin chain (%s): device and program vs CPU ops %.3g\n",
                name, worst);
    CHECK(worst <= kTolerance);
}

std::vector<RigExecBakedStepKind>
StepKinds(const RigExecRigEvaluator &evaluator)
{
    std::vector<RigExecBakedStepKind> kinds;
    if (const RigExecBakedProgram *program = evaluator.GetBakedProgram())
        for (const RigExecBakedStep &step :
             RigExecBakedProgramAccess::StepGraph(*program).steps)
            kinds.push_back(step.kind);
    std::sort(kinds.begin(), kinds.end());
    return kinds;
}

// A chain the device program does not cover -- a blend in a chain of one
// vertex group, which is looked up each frame, or a skin whose layout can
// move -- is built in GPU mode exactly as without it and runs on the CPU,
// bit for bit.
void
TestUncoveredChainsRunOnCpu()
{
    for (const bool animatedLayout : {false, true}) {
        UsdStageRefPtr stage = MakeSkinRig();
        if (animatedLayout) {
            UsdAttribute indices =
                stage->GetPrimAtPath(SdfPath("/Asset/Rig/Skin_0"))
                    .GetAttribute(TfToken("rigExec:jointIndices"));
            VtIntArray values;
            indices.Get(&values);
            indices.Set(values, UsdTimeCode(1.0));
            indices.Set(values, UsdTimeCode(4.0));
        }
        SetEnv("RIGEXEC_BAKED_GROUP_CAP", animatedLayout ? nullptr : "1");
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        SetEnv("RIGEXEC_BAKED_GROUP_CAP", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = BodyChain(readback);
        CHECK(chain && !chain->gpu && !chain->gpuRefusal.empty());
        CHECK(!StepKinds(cpu).empty() && StepKinds(cpu) == StepKinds(readback));
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = BodyOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = BodyOf(readback.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kBodyPoints && a == b);
        }
    }
}

const SdfPath kSheetPointsPath("/Asset/Geom/Sheet.points");
constexpr size_t kSheetSide = 60;

struct MushRig {
    const char *frameTransport = "triangle";
    // A mask on the layered skin, and the weight of its mover envelope.
    bool masked = false;
    float layerWeight = 1.0f;
    // The delta mush before the skins, not after them.
    bool mushFirst = false;
    // The delta mush's inputs:inwardConstraint.
    float inwardConstraint = 0.0f;
    // The sheet's orientation is leftHanded.
    bool leftHanded = false;
    // The layered skin's method, and its inputs:useBaseInput.
    const char *layerMethod = "classicLinear";
    bool layerFromBase = false;
    // AlongY turns as it moves, and scales to this.
    bool turns = false;
    float scale = 1.0f;
    // No delta mush ends the chain.
    bool mushless = false;
    // Soft modifications between the skins, each one translated patch or,
    // with `handles`, one patch scaled, turned and translated under a weight
    // measured once; another weight measured among its readers.
    int softMods = 0;
    bool handles = false;
    bool interleaved = false;
    // A control that scales frames the delta mush, under this computation
    // map along x.
    bool framed = false;
    double mapScale = 1.0;
};

// A bumpy sheet skinned by one control, skinned again by a layered skin of
// the other, then delta mushed under painted weights: a chain of op members
// cut into vertex groups that ends in a delta mush.
UsdStageRefPtr
MakeMushRig(const MushRig &rig)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(kSkinRig, TfToken("RigExecRoot"));
    const UsdPrim alongX = stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"),
                                             TfToken("RigExecControl"));
    const UsdPrim alongY = stage->DefinePrim(SdfPath("/Asset/Rig/AlongY"),
                                             TfToken("RigExecControl"));
    UsdAttribute tx = alongX.GetAttribute(TfToken("avars:tx"));
    UsdAttribute ty = alongY.GetAttribute(TfToken("avars:ty"));
    for (int t = 1; t <= 4; ++t) {
        tx.Set(2.0 + 0.7 * double(t), UsdTimeCode(double(t)));
        ty.Set(-3.0 + 1.3 * double(t), UsdTimeCode(double(t)));
        if (rig.turns) {
            const UsdTimeCode time{double(t)};
            alongY.GetAttribute(TfToken("avars:rz"))
                .Set(12.0 * double(t), time);
            alongY.GetAttribute(TfToken("avars:sx"))
                .Set(1.0 + double(rig.scale - 1.0f) * 0.25 * double(t), time);
        }
    }
    const size_t count = kSheetSide * kSheetSide;
    const UsdPrim mesh =
        stage->DefinePrim(kSheetPointsPath.GetPrimPath(), TfToken("Mesh"));
    VtVec3fArray points(count);
    VtIntArray indices(count * 2), faceCounts, faceIndices;
    VtFloatArray byColumn(count * 2), byRow(count * 2), painted(count),
        mask(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t c = i % kSheetSide, r = i / kSheetSide;
        points[i] = GfVec3f(float(c) + 0.2f * float((i * 7) % 5) - 0.4f,
                            float(r) + 0.15f * float((i * 11) % 7) - 0.45f,
                            1.5f * std::sin(0.6f * float(c)) *
                                    std::cos(0.4f * float(r)) +
                                0.1f * float((i * 13) % 6));
        indices[i * 2] = 0;
        indices[i * 2 + 1] = 1;
        byColumn[i * 2] = float(c) / float(kSheetSide - 1);
        byColumn[i * 2 + 1] = 1.0f - byColumn[i * 2];
        byRow[i * 2] = 0.5f * float(r) / float(kSheetSide - 1);
        byRow[i * 2 + 1] = 0.25f;
        painted[i] = c < 10 ? 0.0f : c < 30 ? float(c - 10) / 20.0f : 1.0f;
        mask[i] = r < 20 ? 1.0f : r < 40 ? float(40 - r) / 20.0f : 0.0f;
    }
    for (size_t r = 0; r + 1 < kSheetSide; ++r)
        for (size_t c = 0; c + 1 < kSheetSide; ++c) {
            const int a = int(r * kSheetSide + c);
            faceCounts.push_back(4);
            for (const int v :
                 {a, a + 1, a + int(kSheetSide) + 1, a + int(kSheetSide)})
                faceIndices.push_back(v);
        }
    mesh.GetAttribute(TfToken("points")).Set(points);
    mesh.GetAttribute(TfToken("faceVertexCounts")).Set(faceCounts);
    mesh.GetAttribute(TfToken("faceVertexIndices")).Set(faceIndices);
    if (rig.leftHanded)
        mesh.GetAttribute(TfToken("orientation")).Set(TfToken("leftHanded"));
    const auto skinned = [&](const UsdPrim &prim, const UsdPrim &first,
                             const UsdPrim &second, const VtFloatArray &weights,
                             float envelope) {
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.CreateRelationship(TfToken("rigExec:moves"))
            .SetTargets({kSheetPointsPath});
        prim.CreateAttribute(TfToken("inputs:defaultWeight"),
                             SdfValueTypeNames->Float)
            .Set(envelope);
        prim.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets({first.GetPath(), second.GetPath()});
        prim.CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(2);
        prim.CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        prim.CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(weights);
    };
    // A patch of the sheet about a centre that moves, under a radius that
    // moves.
    const auto addSoftMod = [&](int n) {
        const std::string name = "/Asset/Rig/Soft" + std::to_string(n);
        const UsdPrim base =
            stage->DefinePrim(SdfPath(name), TfToken("RigExecControl"));
        base.GetAttribute(TfToken("rest:space"))
            .Set(GfMatrix4d(1.0).SetTranslate(
                GfVec3d(20.0 + 12.0 * n, 25.0 + 6.0 * n, 1.0)));
        const UsdPrim weight = stage->DefinePrim(
            SdfPath(name + "/Falloff"), TfToken("RigExecSphereWeight"));
        weight.GetAttribute(TfToken("purpose")).Set(TfToken("default"));
        weight.GetAttribute(TfToken("rigExec:falloffProfile"))
            .Set(TfToken("smooth"));
        for (int t = 1; t <= 4; ++t) {
            const UsdTimeCode time{double(t)};
            base.GetAttribute(TfToken("avars:tx")).Set(1.5 * double(t), time);
            base.GetAttribute(TfToken("avars:rz")).Set(9.0 * double(t), time);
            weight.GetAttribute(TfToken("inputs:falloffMax"))
                .Set(4.0f + 1.25f * float(t), time);
        }
        const UsdRelationship target =
            weight.GetRelationship(TfToken("rigExec:weightTarget"));
        target.SetTargets({kSheetPointsPath});
        target.SetMetadata(TfToken("rigExecReadPhase"),
                           rig.handles ? std::string("/Asset/Rig/Skin")
                                       : std::string("preceding"));
        const auto move = [&](const std::string &part, const char *avar,
                              double by, const char *blend,
                              const SdfPath &by_weight) {
            const UsdPrim handle = stage->DefinePrim(SdfPath(name + "/" + part),
                                                     TfToken("RigExecControl"));
            for (int t = 1; t <= 4; ++t)
                handle.GetAttribute(TfToken(avar))
                    .Set(1.0 + by * double(t), UsdTimeCode(double(t)));
            const UsdPrim mover = stage->DefinePrim(
                SdfPath(name + part), TfToken("RigExecMatrixMover"));
            mover.ApplyAPI(TfToken("RigExecMoverAPI"));
            mover.GetRelationship(TfToken("rigExec:moves"))
                .SetTargets({kSheetPointsPath});
            mover.GetRelationship(TfToken("rigExec:transformSpace"))
                .SetTargets({base.GetPath()});
            mover.GetRelationship(TfToken("rigExec:space"))
                .SetTargets({base.GetPath()});
            mover.GetAttribute(TfToken("rigExec:pointFrame"))
                .Set(TfToken("posed"));
            mover.GetAttribute(TfToken("rigExec:weightBlend"))
                .Set(TfToken(blend));
            for (const auto &[relation, prim] :
                 {std::make_pair("rigExec:transform", handle.GetPath()),
                  std::make_pair("rigExec:weightObject", by_weight)}) {
                const UsdRelationship read =
                    mover.GetRelationship(TfToken(relation));
                read.SetTargets({prim});
                read.SetMetadata(TfToken("rigExecReadPhase"),
                                 std::string("final"));
            }
        };
        move("Translate", "avars:tz", 0.8, "linear", weight.GetPath());
        if (!rig.handles)
            return;
        SdfPath turns = weight.GetPath();
        if (rig.interleaved) {
            const UsdPrim other = stage->DefinePrim(
                SdfPath(name + "/Other"), TfToken("RigExecSphereWeight"));
            other.GetAttribute(TfToken("purpose")).Set(TfToken("default"));
            const UsdRelationship points =
                other.GetRelationship(TfToken("rigExec:weightTarget"));
            points.SetTargets({kSheetPointsPath});
            points.SetMetadata(TfToken("rigExecReadPhase"),
                               std::string("preceding"));
            other.GetAttribute(TfToken("inputs:falloffMax")).Set(9.0f);
            turns = other.GetPath();
        }
        move("Rotate", "avars:rx", 12.0, "radial", turns);
        move("Scale", "avars:sx", 0.1, "linear", weight.GetPath());
    };
    // The last mover defined runs first.
    const auto addSkins = [&] {
        const UsdPrim layer = stage->DefinePrim(
            SdfPath("/Asset/Rig/Layer"), TfToken("RigExecLayeredSkinMover"));
        skinned(layer, alongY, alongX, byRow, rig.layerWeight);
        if (rig.masked)
            layer
                .CreateAttribute(TfToken("inputs:mask"),
                                 SdfValueTypeNames->FloatArray)
                .Set(mask);
        layer
            .CreateAttribute(TfToken("rigExec:skinningMethod"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(rig.layerMethod));
        if (rig.layerFromBase)
            layer
                .CreateAttribute(TfToken("inputs:useBaseInput"),
                                 SdfValueTypeNames->Bool)
                .Set(true);
        for (int n = rig.softMods; n-- > 0;)
            addSoftMod(n);
        skinned(stage->DefinePrim(SdfPath("/Asset/Rig/Skin"),
                                  TfToken("RigExecSkinMover")),
                alongX, alongY, byColumn, 1.0f);
    };
    const auto addMush = [&] {
        const UsdPrim weights = stage->DefinePrim(
            SdfPath("/Asset/Rig/MushWeights"), TfToken("RigExecStaticWeight"));
        weights
            .CreateAttribute(TfToken("rigExec:representation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("dense"));
        weights
            .CreateAttribute(TfToken("rigExec:values"),
                             SdfValueTypeNames->FloatArray)
            .Set(painted);
        weights.CreateRelationship(TfToken("rigExec:weightTarget"))
            .SetTargets({kSheetPointsPath});
        const UsdPrim mush = stage->DefinePrim(
            SdfPath("/Asset/Rig/Mush"), TfToken("RigExecDeltaMushMover"));
        mush.ApplyAPI(TfToken("RigExecMoverAPI"));
        mush.CreateRelationship(TfToken("rigExec:moves"))
            .SetTargets({kSheetPointsPath});
        mush.CreateRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({weights.GetPath()});
        mush.CreateAttribute(TfToken("inputs:iterations"),
                             SdfValueTypeNames->Int)
            .Set(8);
        mush.CreateAttribute(TfToken("inputs:step"), SdfValueTypeNames->Float)
            .Set(0.45f);
        mush.CreateAttribute(TfToken("inputs:frameTransport"),
                             SdfValueTypeNames->Token, false,
                             SdfVariabilityUniform)
            .Set(TfToken(rig.frameTransport));
        if (rig.inwardConstraint != 0.0f)
            mush.CreateAttribute(TfToken("inputs:inwardConstraint"),
                                 SdfValueTypeNames->Float)
                .Set(rig.inwardConstraint);
        if (!rig.framed)
            return;
        // At rest on the first frame, where the mush runs as unframed.
        const UsdPrim frame = stage->DefinePrim(SdfPath("/Asset/Rig/Frame"),
                                                TfToken("RigExecControl"));
        for (int t = 1; t <= 4; ++t)
            for (const char *avar : {"avars:sx", "avars:sy", "avars:sz"})
                frame.GetAttribute(TfToken(avar))
                    .Set(1.0 + 0.3 * double(t - 1), UsdTimeCode(double(t)));
        mush.CreateRelationship(TfToken("rigExec:frame"))
            .SetTargets({frame.GetPath()});
        mush.CreateAttribute(TfToken("inputs:restPoints"),
                             SdfValueTypeNames->Point3fArray)
            .Set(points);
        GfMatrix4d map(1.0);
        map.SetScale(GfVec3d(rig.mapScale, 1, 1));
        mush.CreateAttribute(TfToken("inputs:computationToTarget"),
                             SdfValueTypeNames->Matrix4d)
            .Set(map);
    };
    if (rig.mushless) {
        addSkins();
    } else if (rig.mushFirst) {
        addSkins();
        addMush();
    } else {
        addMush();
        addSkins();
    }
    return stage;
}

VtVec3fArray
SheetOf(const RigExecRigPose &pose)
{
    return PointsOf(pose, kSheetPointsPath);
}

const RigExecBakedProgramImpl::GeomChain *
SheetChain(const RigExecRigEvaluator &evaluator)
{
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    if (!program)
        return nullptr;
    for (const auto &chain :
         RigExecBakedProgramAccess::StepGraph(*program).chains)
        if (chain.target == kSheetPointsPath)
            return &chain;
    return nullptr;
}

// A chain of a skin and a layered skin that ends in a delta mush, free or
// constrained, the last on a leftHanded sheet too, where the constraint
// holds the other side: with readback its program and the mush's passes run on the
// device at the boundary, or, with no device, as op bodies there, bit for
// bit the CPU's.
// A consumer that draws the program runs no pass: its chain is read back
// too, and publishes the same points.
void
TestMushOpChainOnDevice(bool device)
{
    VtVec3fArray rightHanded;
    for (int variant = 0; variant < 4; ++variant) {
        const bool masked = variant == 1, held = variant >= 2;
        MushRig rig;
        rig.masked = masked;
        rig.inwardConstraint = held ? 0.5f : 0.0f;
        rig.leftHanded = variant == 3;
        UsdStageRefPtr stage = MakeMushRig(rig);
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "shader");
        RigExecRigEvaluator shader(stage, kSkinRig);
        shader.SetAcceptsGpuDeformPublications(true);
        CHECK(shader.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
        CHECK(chain && chain->gpu && chain->revisions.size() == 3 &&
              chain->revisions.back().op == RigExecRevisionOp::DeltaMush);
        const RigExecBakedProgramImpl::GeomChain *drawn = SheetChain(shader);
        CHECK(drawn && drawn->gpu && drawn->gpuReadback);
        CHECK(StepKinds(cpu) == StepKinds(readback));
        CHECK(StepKinds(cpu) == StepKinds(shader));
        if (!chain || !chain->gpu)
            continue;

        RigExecSetGpuDeformRunner(nullptr);
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray c = SheetOf(shader.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && a == b && a == c);
            CHECK(chain->gpuTranslated && chain->gpuLastSerial == 0);
        }

        RigExecGpuRegisterDeformRunner();
        float worst = 0.0f;
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const RigExecRigPose between =
                readback.Evaluate(UsdTimeCode(t + 0.5));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray c = SheetOf(shader.Evaluate(UsdTimeCode(t)));
            CHECK(between.valid);
            CHECK(a.size() == kSheetSide * kSheetSide && b.size() == a.size());
            CHECK(b == c && drawn && !drawn->gpuPublication);
            for (size_t i = 0; i < a.size() && i < b.size(); ++i)
                for (int axis = 0; axis < 3; ++axis)
                    worst = std::max(worst, std::fabs(a[i][axis] - b[i][axis]));
            if (device)
                CHECK(chain->gpuLastSerial != 0);
            else
                CHECK(a == b);
        }
        std::printf("op skin, %slayered skin, %sdelta mush chain: device vs "
                    "CPU ops %.3g\n",
                    masked ? "masked " : "", held ? "constrained " : "", worst);
        CHECK(worst <= kTolerance);
        CHECK(chain->gpuTranslation.LayoutBuilds() == 1);
        const VtVec3fArray last = SheetOf(cpu.Evaluate(UsdTimeCode(4)));
        if (variant == 2)
            rightHanded = last;
        if (variant == 3)
            CHECK(last.size() == rightHanded.size() && last != rightHanded);
    }
}

// The weights \p pose displays for \p path.
std::vector<float>
WeightsOf(const RigExecRigPose &pose, const SdfPath &path)
{
    const auto found = ReadFrame(pose).weightFields.find(path);
    if (found == ReadFrame(pose).weightFields.end())
        return {};
    return {found->second.weights.begin(), found->second.weights.end()};
}

// Soft modifications between two skins, each a sphere weight measured on the
// points that reach it and the matrices it blends, in a chain that ends in a
// delta mush or is drawn as its program: the weight is measured inside the
// program, from a centre and a radius that move with the frame and build no
// layout. With no device the steps that waited run in their order, bit for
// bit the CPU's.
void
TestSoftModChainOnDevice(bool device)
{
    for (int variant = 0; variant < 3; ++variant) {
        MushRig rig;
        rig.turns = true;
        rig.softMods = variant == 1 ? 1 : 2;
        rig.handles = variant == 1;
        rig.mushless = variant == 2;
        UsdStageRefPtr stage = MakeMushRig(rig);
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", rig.mushless ? "shader" : "readback");
        RigExecRigEvaluator gpu(stage, kSkinRig);
        gpu.SetAcceptsGpuDeformPublications(rig.mushless);
        CHECK(gpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(gpu);
        CHECK(chain && chain->gpu && chain->gpuRefusal.empty());
        CHECK(StepKinds(cpu) == StepKinds(gpu));
        if (!chain || !chain->gpu)
            continue;
        const SdfPath falloff("/Asset/Rig/Soft0/Falloff");

        RigExecSetGpuDeformRunner(nullptr);
        for (int t = 1; t <= 4 && !rig.mushless; ++t) {
            const RigExecRigPose a = cpu.Evaluate(UsdTimeCode(t));
            const RigExecRigPose b = gpu.Evaluate(UsdTimeCode(t));
            CHECK(SheetOf(a).size() == kSheetSide * kSheetSide &&
                  SheetOf(a) == SheetOf(b));
            CHECK(!WeightsOf(a, falloff).empty() &&
                  WeightsOf(a, falloff) == WeightsOf(b, falloff));
            CHECK(chain->gpuTranslated && chain->gpuLastSerial == 0);
        }

        RigExecGpuRegisterDeformRunner();
        float worst = 0.0f, worstWeight = 0.0f;
        size_t inside = 0, outside = 0;
        uint64_t serial = 0;
        for (int step = 2; step <= 8; ++step) {
            const UsdTimeCode time(0.5 * double(step));
            const RigExecRigPose posed = cpu.Evaluate(time);
            const VtVec3fArray a = SheetOf(posed);
            const std::vector<float> wa = WeightsOf(posed, falloff);
            const RigExecRigPose deformed = gpu.Evaluate(time);
            const VtVec3fArray b = SheetOf(deformed);
            const std::vector<float> wb = WeightsOf(deformed, falloff);
            CHECK(a.size() == kSheetSide * kSheetSide && b.size() == a.size());
            CHECK(wa.size() == a.size() && wb.size() == a.size());
            for (size_t i = 0; i < a.size() && i < b.size(); ++i)
                for (int axis = 0; axis < 3; ++axis)
                    worst = std::max(worst, std::fabs(a[i][axis] - b[i][axis]));
            for (size_t i = 0; i < wa.size() && i < wb.size(); ++i) {
                worstWeight = std::max(worstWeight, std::fabs(wa[i] - wb[i]));
                (wa[i] > 0.0f ? inside : outside) += 1;
            }
            CHECK(chain->gpuTranslated && chain->gpuFrame.layout);
            if (!chain->gpuFrame.layout)
                break;
            if (device)
                CHECK(chain->gpuLastSerial != 0);
            if (serial)
                CHECK(chain->gpuFrame.layout->serial == serial);
            serial = chain->gpuFrame.layout->serial;
        }
        CHECK(chain->gpuTranslation.LayoutBuilds() == 1);
        CHECK(inside > 100 && outside > 100);

        // The weight display, off and on again over one frame.
        for (const bool publish : {false, true}) {
            cpu.SetPublishWeightFields(publish);
            gpu.SetPublishWeightFields(publish);
            const std::vector<float> wa =
                WeightsOf(cpu.Evaluate(UsdTimeCode(3)), falloff);
            const std::vector<float> wb =
                WeightsOf(gpu.Evaluate(UsdTimeCode(3)), falloff);
            CHECK(wa.empty() == !publish && wb.size() == wa.size());
            for (size_t i = 0; i < wa.size() && i < wb.size(); ++i)
                worstWeight = std::max(worstWeight, std::fabs(wa[i] - wb[i]));
        }
        std::printf("op skin, %s, layered skin%s chain: device vs CPU ops "
                    "%.3g, weights %.3g\n",
                    rig.handles ? "soft modification by handle"
                                : "two soft modifications",
                    rig.mushless ? "" : ", delta mush", worst, worstWeight);
        CHECK(worst <= kTolerance);
        CHECK(worstWeight <= 1e-5f);
    }
}

// What the program cannot measure keeps its chain on the CPU, bit for bit: a
// weight another reader than a matrix takes too, and one measured while
// another has readers left.
void
TestSoftModChainsOnCpu()
{
    for (const bool interleaved : {false, true}) {
        MushRig rig;
        rig.softMods = 1;
        rig.handles = rig.interleaved = interleaved;
        UsdStageRefPtr stage = MakeMushRig(rig);
        if (!interleaved)
            stage->GetPrimAtPath(SdfPath("/Asset/Rig/Layer"))
                .CreateRelationship(TfToken("rigExec:weightObject"))
                .SetTargets({SdfPath("/Asset/Rig/Soft0/Falloff")});
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
        CHECK(chain && !chain->gpu &&
              chain->gpuRefusal == "a step outside the chain reads its points");
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && a == b);
        }
    }
}

// A layered skin of the chain's base (inputs:useBaseInput), linear or dual
// quaternion, under joints that turn and scale, blended into the skin
// before it by a mask of zeros, ones and fractions or replacing it: one
// skin entry of the program that reads the entering point. Its chain ends
// in a delta mush or is drawn as its program, and agrees with the CPU ops.
void
TestBaseLayeredSkinOnDevice(bool device)
{
    VtVec3fArray entering;
    for (int variant = 0; variant < 8; ++variant) {
        MushRig rig;
        rig.layerFromBase = variant != 0;
        rig.layerMethod = variant >= 2 ? "dualQuaternion" : "classicLinear";
        rig.masked = variant != 3;
        rig.turns = true;
        rig.scale = variant == 4 ? 1.0f : 1.6f;
        rig.mushless = variant == 5;
        rig.framed = variant >= 6;
        rig.mapScale = variant == 7 ? 1.5 : 1.0;
        UsdStageRefPtr stage = MakeMushRig(rig);
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "shader");
        RigExecRigEvaluator shader(stage, kSkinRig);
        shader.SetAcceptsGpuDeformPublications(true);
        CHECK(shader.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
        const RigExecBakedProgramImpl::GeomChain *drawn = SheetChain(shader);
        CHECK(chain && chain->gpu && chain->gpuRefusal.empty());
        CHECK(drawn && drawn->gpu && drawn->gpuReadback == !rig.mushless);
        if (!chain || !chain->gpu)
            continue;

        RigExecSetGpuDeformRunner(nullptr);
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && a == b);
            CHECK(chain->gpuTranslated && chain->gpuLastSerial == 0);
        }

        RigExecGpuRegisterDeformRunner();
        float worst = 0.0f;
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray c = SheetOf(shader.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && b.size() == a.size() &&
                  c.size() == a.size());
            for (size_t i = 0; i < a.size() && i < b.size() && i < c.size();
                 ++i)
                for (int axis = 0; axis < 3; ++axis)
                    worst = std::max({worst, std::fabs(a[i][axis] - b[i][axis]),
                                      std::fabs(a[i][axis] - c[i][axis])});
            if (device)
                CHECK(chain->gpuLastSerial != 0);
            else
                CHECK(a == b);
        }
        std::printf("op skin, %s%s layered skin of the %s points%s%s: device "
                    "and program vs CPU ops %.3g\n",
                    rig.masked ? "masked " : "", rig.layerMethod,
                    rig.layerFromBase ? "base" : "entering",
                    rig.mushless ? "" : ", delta mush",
                    rig.framed ? " in a provider's frame" : "", worst);
        CHECK(worst <= kTolerance);
        CHECK(chain->gpuTranslation.LayoutBuilds() == 1);
        // The base is not what the skin before it made of it.
        const VtVec3fArray last = SheetOf(cpu.Evaluate(UsdTimeCode(4)));
        if (variant == 0)
            entering = last;
        if (variant == 1)
            CHECK(last.size() == entering.size() && last != entering);
    }
}

// A mesh too small to be cut is a chain of one vertex group, and runs on
// the device like any other: a skin and a masked layered skin of the base,
// drawn as their program or ending in a delta mush.
void
TestOneGroupChainOnDevice(bool device)
{
    for (const bool mushless : {true, false}) {
        MushRig rig;
        rig.layerFromBase = true;
        rig.layerMethod = "dualQuaternion";
        rig.masked = true;
        rig.turns = true;
        rig.mushless = mushless;
        UsdStageRefPtr stage = MakeMushRig(rig);
        SetEnv("RIGEXEC_BAKED_GROUP_CAP", "1");
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "shader");
        RigExecRigEvaluator shader(stage, kSkinRig);
        shader.SetAcceptsGpuDeformPublications(true);
        CHECK(shader.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        SetEnv("RIGEXEC_BAKED_GROUP_CAP", nullptr);
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
        const RigExecBakedProgramImpl::GeomChain *drawn = SheetChain(shader);
        CHECK(chain && chain->groupBounds.size() == 2 && chain->gpu &&
              chain->gpuRefusal.empty());
        CHECK(drawn && drawn->gpu && drawn->gpuReadback == !mushless);
        CHECK(StepKinds(cpu) == StepKinds(readback));
        if (!chain || !chain->gpu)
            continue;

        RigExecSetGpuDeformRunner(nullptr);
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && a == b);
            CHECK(chain->gpuTranslated && chain->gpuLastSerial == 0);
        }

        RigExecGpuRegisterDeformRunner();
        float worst = 0.0f;
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray c = SheetOf(shader.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && b.size() == a.size() &&
                  c.size() == a.size());
            for (size_t i = 0; i < a.size() && i < b.size() && i < c.size();
                 ++i)
                for (int axis = 0; axis < 3; ++axis)
                    worst = std::max({worst, std::fabs(a[i][axis] - b[i][axis]),
                                      std::fabs(a[i][axis] - c[i][axis])});
            if (device)
                CHECK(chain->gpuLastSerial != 0);
            else
                CHECK(a == b);
        }
        std::printf("one vertex group%s: device and program vs CPU ops %.3g\n",
                    mushless ? "" : ", delta mush", worst);
        CHECK(worst <= kTolerance);
        CHECK(chain->gpuTranslation.LayoutBuilds() == 1);
    }
}

// \p stage's sheet at \p time as \p readback's device chain leaves it, which
// is as a CPU evaluator compiled now does.
VtVec3fArray
SheetReadBack(const UsdStageRefPtr &stage, RigExecRigEvaluator &readback,
              UsdTimeCode time, const char *what, bool device)
{
    RigExecRigEvaluator cpu(stage, kSkinRig);
    CHECK(cpu.Compile());
    const VtVec3fArray a = SheetOf(cpu.Evaluate(time));
    // An edit may compile the program again, in the mode it finds.
    SetEnv("RIGEXEC_GPU_DEFORM", "readback");
    const VtVec3fArray b = SheetOf(readback.Evaluate(time));
    SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
    CHECK(a.size() == kSheetSide * kSheetSide && b.size() == a.size());
    float worst = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        for (int axis = 0; axis < 3; ++axis)
            worst = std::max(worst, std::fabs(a[i][axis] - b[i][axis]));
    if (worst > kTolerance)
        std::printf("after %s: %.3g\n", what, worst);
    CHECK(worst <= kTolerance);
    const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
    CHECK(chain && chain->gpu && chain->gpuTranslated);
    if (device)
        CHECK(chain && chain->gpuLastSerial != 0);
    return b;
}

// The weights a chain holds from frame to frame are the stage's: an edit of
// a skin's, a layered skin's, its mask's or a delta mush's reaches the
// device on the next frame, and the old ones do when they are put back.
void
TestWeightEditsReachTheDevice(bool device)
{
    MushRig rig;
    rig.masked = true;
    UsdStageRefPtr stage = MakeMushRig(rig);
    SetEnv("RIGEXEC_GPU_DEFORM", "readback");
    RigExecRigEvaluator readback(stage, kSkinRig);
    CHECK(readback.Compile());
    SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
    RigExecGpuRegisterDeformRunner();
    const auto agrees = [&](const char *what) {
        return SheetReadBack(stage, readback, UsdTimeCode(3.0), what, device);
    };
    const VtVec3fArray first = agrees("compiling");
    CHECK(agrees("nothing") == first);
    for (const auto &[prim, name] :
         {std::make_pair("/Asset/Rig/Skin", "rigExec:jointWeights"),
          std::make_pair("/Asset/Rig/Layer", "rigExec:jointWeights"),
          std::make_pair("/Asset/Rig/Layer", "inputs:mask"),
          std::make_pair("/Asset/Rig/MushWeights", "rigExec:values")}) {
        const UsdAttribute attribute =
            stage->GetPrimAtPath(SdfPath(prim)).GetAttribute(TfToken(name));
        VtFloatArray authored;
        CHECK(attribute.Get(&authored) && !authored.empty());
        VtFloatArray edited = authored;
        for (float &w : edited)
            w *= 0.5f;
        CHECK(attribute.Set(edited));
        CHECK(agrees(name) != first);
        CHECK(attribute.Set(authored));
        CHECK(agrees("undoing it") == first);
    }
}

// So are weights with time samples, frame by frame and back.
void
TestSampledWeightsReachTheDevice(bool device)
{
    RigExecGpuRegisterDeformRunner();
    for (const auto &[prim, name] :
         {std::make_pair("/Asset/Rig/Layer", "rigExec:jointWeights"),
          std::make_pair("/Asset/Rig/Layer", "inputs:mask"),
          std::make_pair("/Asset/Rig/MushWeights", "rigExec:values")}) {
        MushRig rig;
        rig.masked = true;
        UsdStageRefPtr stage = MakeMushRig(rig);
        const UsdAttribute attribute =
            stage->GetPrimAtPath(SdfPath(prim)).GetAttribute(TfToken(name));
        VtFloatArray authored;
        CHECK(attribute.Get(&authored) && !authored.empty());
        const auto compiled = [&] {
            SetEnv("RIGEXEC_GPU_DEFORM", "readback");
            auto evaluator =
                std::make_unique<RigExecRigEvaluator>(stage, kSkinRig);
            CHECK(evaluator->Compile());
            SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
            return evaluator;
        };
        const VtVec3fArray still = SheetReadBack(
            stage, *compiled(), UsdTimeCode(3.0), "compiling", device);
        for (int t = 1; t <= 4; ++t) {
            VtFloatArray sample = authored;
            for (float &w : sample)
                w *= 0.25f * float(t);
            CHECK(attribute.Set(sample, UsdTimeCode(double(t))));
        }
        const auto readback = compiled();
        VtVec3fArray third;
        for (const double t : {3.0, 1.0, 1.0, 4.0, 3.0}) {
            const VtVec3fArray sheet =
                SheetReadBack(stage, *readback, UsdTimeCode(t), name, device);
            if (t == 3.0) {
                CHECK(sheet != still);
                CHECK(third.empty() || sheet == third);
                third = sheet;
            }
        }
    }
}

// And the weights of a layer read again from its file.
void
TestReloadedWeightsReachTheDevice(bool device)
{
    const std::filesystem::path file = std::filesystem::temp_directory_path() /
                                       "testRigExecGpuDeformReload.usda";
    MushRig rig;
    rig.masked = true;
    const UsdStageRefPtr source = MakeMushRig(rig);
    CHECK(source->GetRootLayer()->Export(file.string()));
    {
        const UsdStageRefPtr stage = UsdStage::Open(file.string());
        CHECK(stage);
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        RigExecGpuRegisterDeformRunner();
        const auto agrees = [&](const char *what) {
            return SheetReadBack(stage, readback, UsdTimeCode(3.0), what,
                                 device);
        };
        const VtVec3fArray first = agrees("opening the file");
        for (const char *prim : {"/Asset/Rig/Skin", "/Asset/Rig/Layer"}) {
            const UsdAttribute attribute =
                source->GetPrimAtPath(SdfPath(prim))
                    .GetAttribute(TfToken("rigExec:jointWeights"));
            VtFloatArray authored;
            CHECK(attribute.Get(&authored) && !authored.empty());
            VtFloatArray edited = authored;
            for (float &w : edited)
                w *= 0.5f;
            const auto reload = [&](const VtFloatArray &weights) {
                CHECK(attribute.Set(weights));
                CHECK(source->GetRootLayer()->Export(file.string()));
                CHECK(stage->GetRootLayer()->Reload(/* force = */ true));
            };
            reload(edited);
            CHECK(agrees("reloading other weights") != first);
            reload(authored);
            CHECK(agrees("reloading the first ones") == first);
        }
    }
    std::error_code ignored;
    std::filesystem::remove(file, ignored);
}

// Influence lists found equal under a new name are known by it from then
// on, and the next frames compare none.
void
TestEqualSkinListsTakeTheirNewName()
{
    RigExecMoverParameters packet = SkinPacket("classicLinear", true, 9, 4);
    RigExecGpuDeformTranslation translation;
    const auto builds = [&](uint64_t revision) {
        RigExecGpuRevisionInput in;
        in.op = RigExecRevisionOp::Skin;
        in.parameters = &packet;
        in.skinRevision = revision;
        RigExecGpuDeformFrame frame;
        CHECK(translation.Translate({in}, kPoints, &frame));
        return translation.LayoutBuilds();
    };
    CHECK(builds(1) == 1);
    CHECK(builds(2) == 1);
    // Lists moved without a new name tell whether any is compared.
    packet.skinWeights[0] += 0.125f;
    CHECK(builds(2) == 1);
    CHECK(builds(3) == 2);
}

// What the device does not run of a delta mush chain stays on the CPU, bit
// for bit, with the runner registered: a mask under a mover envelope does
// not translate, and corner frames, a delta mush with a mover after it or
// one on a device with no kernel for its passes are not taken at all.
void
TestMushChainsOnCpu()
{
    RigExecGpuRegisterDeformRunner();
    for (int variant = 0; variant < 4; ++variant) {
        MushRig rig;
        if (variant == 3)
            RigExecSetGpuDeformMushProbe([](std::string *why) {
                *why = "no kernel";
                return false;
            });
        if (variant == 0)
            rig.frameTransport = "corner";
        if (variant == 1) {
            rig.masked = true;
            rig.layerWeight = 0.5f;
        }
        rig.mushFirst = variant == 2;
        UsdStageRefPtr stage = MakeMushRig(rig);
        RigExecRigEvaluator cpu(stage, kSkinRig);
        CHECK(cpu.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", "readback");
        RigExecRigEvaluator readback(stage, kSkinRig);
        CHECK(readback.Compile());
        SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
        // A build without Vulkan registers no probe over this one.
        RigExecSetGpuDeformMushProbe(nullptr);
        RigExecGpuRegisterDeformRunner();
        const RigExecBakedProgramImpl::GeomChain *chain = SheetChain(readback);
        CHECK(chain && chain->gpu == (variant == 1));
        // A chain that is not taken names the mover and says why.
        CHECK(chain &&
              (chain->gpu || chain->gpuRefusal.find("/Asset/Rig/Mush: ") == 0));
        CHECK(!StepKinds(cpu).empty() && StepKinds(cpu) == StepKinds(readback));
        for (int t = 1; t <= 4; ++t) {
            const VtVec3fArray a = SheetOf(cpu.Evaluate(UsdTimeCode(t)));
            const VtVec3fArray b = SheetOf(readback.Evaluate(UsdTimeCode(t)));
            CHECK(a.size() == kSheetSide * kSheetSide && a == b);
            CHECK(chain && !chain->gpuTranslated);
            CHECK(chain && !chain->gpuRefusal.empty());
        }
    }
}

void
TimeBodySizedChain()
{
    const size_t n = 26276;
    std::vector<RigExecGpuRevisionInput> inputs;
    std::vector<std::unique_ptr<RigExecMoverParameters>> packets;
    std::vector<RigExecBlendChannel> channels;
    for (int c = 0; c < 160; ++c) {
        RigExecBlendChannel channel;
        channel.weight = Uniform(0, 1);
        auto layout = std::make_shared<RigExecBlendSampleLayout>();
        layout->pointCount = n;
        for (size_t i = size_t(c); i < n; i += 20) {
            layout->indices.push_back(int(i));
            layout->offsets.emplace_back(0.1f, 0.2f, 0.3f);
        }
        layout->valid = true;
        RigExecBlendSampleData sample;
        sample.layout = layout;
        channel.samples.push_back(sample);
        channels.push_back(channel);
    }
    const auto add = [&](RigExecRevisionOp op, RigExecMoverParameters p,
                         const std::vector<RigExecBlendChannel> *ch) {
        packets.push_back(
            std::make_unique<RigExecMoverParameters>(std::move(p)));
        RigExecGpuRevisionInput in;
        in.op = op;
        in.parameters = packets.back().get();
        in.channels = ch;
        inputs.push_back(in);
    };
    RigExecMoverParameters blend;
    blend.kind = TfToken("blendShape");
    blend.valid = true;
    blend.weights = FullStrength();
    add(RigExecRevisionOp::BlendShape, blend, &channels);
    for (int k = 0; k < 50; ++k) {
        RigExecMoverParameters m;
        m.kind = TfToken("matrix");
        m.valid = true;
        m.transform = RandomTransform(false);
        m.radialWeight = k % 2 == 0;
        m.weights.representation = TfToken("sparse");
        m.weights.rangePolicy = TfToken("strict");
        for (size_t i = size_t(k) * 300; i < std::min(n, size_t(k) * 300 + 900);
             ++i) {
            m.weights.indices.push_back(int(i));
            m.weights.values.push_back(0.5f);
        }
        m.weights.valid = true;
        add(RigExecRevisionOp::Matrix, m, nullptr);
    }
    RigExecMoverParameters skin;
    skin.kind = TfToken("skin");
    skin.valid = true;
    skin.skinningMethod = TfToken("dualQuaternion");
    skin.skinElementSize = 10;
    skin.weights = FullStrength();
    for (int t = 0; t < 137; ++t)
        skin.skinTransforms.push_back(RandomTransform(false));
    for (size_t i = 0; i < n; ++i)
        for (int s = 0; s < 10; ++s) {
            skin.skinIndices.push_back(int((i + size_t(s) * 11) % 137));
            skin.skinWeights.push_back(0.1f);
        }
    add(RigExecRevisionOp::Skin, skin, nullptr);

    RigExecGpuDeformTranslation translation;
    RigExecGpuDeformFrame frame;
    CHECK(translation.Translate(inputs, n, &frame));
    std::vector<float> base(n * 3), out(n * 3);
    for (size_t i = 0; i < base.size(); ++i)
        base[i] = Uniform(-50, 50);
    std::vector<RigExecGpuDeformJob> jobs(1);
    jobs[0].chain = 2;
    jobs[0].frame = &frame;
    jobs[0].base = base.data();
    jobs[0].baseVersion = 1;
    jobs[0].out = out.data();
    double best = 1e9, total = 0, translateMs = 0;
    for (int run = 0; run < 20; ++run) {
        packets[1]->transform = RandomTransform(false);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(translation.Translate(inputs, n, &frame));
        translateMs = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
        const auto r0 = std::chrono::steady_clock::now();
        CHECK(RigExecGpuRunDeform(&jobs) && jobs[0].ok);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - r0)
                              .count();
        if (run > 0) {
            best = std::min(best, ms);
            total += ms;
        }
    }
    std::printf("body-sized chain: translate %.3f ms, device run best %.3f ms, "
                "mean %.3f ms; %zu ops, %zu static floats\n",
                translateMs, best, total / 19.0, frame.layout->OpCount(),
                frame.layout->staticF.size());
    std::vector<float> judge = base;
    const auto t0 = std::chrono::steady_clock::now();
    RigExecRunGpuDeformProgram(frame, judge.data(), 0, n);
    std::printf("body-sized chain on one CPU thread (judge): %.3f ms\n",
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
    float worst = 0.0f;
    for (size_t k = 0; k < out.size(); ++k)
        worst = std::max(worst, std::fabs(out[k] - judge[k]));
    std::printf("body-sized chain device vs judge %.3g\n", worst);
    CHECK(worst <= 1e-4f);
}

int
main()
{
    std::string loadError;
    if (!RigExecLoadGeometryOpCore(&loadError)) {
        std::fprintf(stderr, "%s\n", loadError.c_str());
        return 1;
    }
    if (!CheckDeviceStartup()) {
        std::fprintf(stderr, "device startup: callers stalled\n");
        return 1;
    }
    std::string description;
    const bool device = RigExecGpuDeviceAvailable(&description);
    if (device) {
        std::printf("GPU device: %s\n", description.c_str());
        TimeBodySizedChain();
    } else {
        std::printf("GPU device unavailable: CPU judge only\n");
    }
    PlugRegistry::GetInstance().RegisterPlugins(RIGEXEC_SCHEMA_RESOURCE_DIR);
    TestSkinOpChainOnDevice(device, &RigExecGpuRegisterDeformRunner, "device");
    TestUncoveredChainsRunOnCpu();
    TestMushOpChainOnDevice(device);
    TestBaseLayeredSkinOnDevice(device);
    TestOneGroupChainOnDevice(device);
    TestWeightEditsReachTheDevice(device);
    TestSampledWeightsReachTheDevice(device);
    TestReloadedWeightsReachTheDevice(device);
    TestMushChainsOnCpu();
    TestSoftModChainOnDevice(device);
    TestSoftModChainsOnCpu();
    Report("matrix full strength",
           CompareOne(RigExecRevisionOp::Matrix,
                      MatrixPacket(FullStrength(), false)));
    Report("matrix dense", CompareOne(RigExecRevisionOp::Matrix,
                                      MatrixPacket(DenseWeights(), false)));
    Report("matrix sparse", CompareOne(RigExecRevisionOp::Matrix,
                                       MatrixPacket(SparseWeights(), false)));
    Report("matrix radial dense",
           CompareOne(RigExecRevisionOp::Matrix,
                      MatrixPacket(DenseWeights(), true)));
    Report("skin linear", CompareOne(RigExecRevisionOp::Skin,
                                     SkinPacket("classicLinear", true, 9, 4)));
    {
        RigExecMoverParameters p = SkinPacket("classicLinear", false, 9, 4);
        p.weights = DenseWeights();
        Report("skin linear enveloped", CompareOne(RigExecRevisionOp::Skin, p));
    }
    Report("skin dual quaternion rigid",
           CompareOne(RigExecRevisionOp::Skin,
                      SkinPacket("dualQuaternion", false, 11, 6)));
    Report("skin dual quaternion scaled",
           CompareOne(RigExecRevisionOp::Skin,
                      SkinPacket("dualQuaternion", true, 11, 6)));
    {
        const auto channels = BlendChannels();
        Report("blend full strength",
               CompareOne(RigExecRevisionOp::BlendShape,
                          BlendPacket(channels, FullStrength()), channels));
        Report("blend dense envelope",
               CompareOne(RigExecRevisionOp::BlendShape,
                          BlendPacket(channels, DenseWeights()), channels));
    }
    Report("wire dense", CompareOne(RigExecRevisionOp::Wire,
                                    WirePacket(DenseWeights(), false)));
    Report("wire full strength", CompareOne(RigExecRevisionOp::Wire,
                                            WirePacket(FullStrength(), false)));
    Report("wire sparse", CompareOne(RigExecRevisionOp::Wire,
                                     WirePacket(SparseWeights(), false)));
    Report("wire sparse binds", CompareOne(RigExecRevisionOp::Wire,
                                           WirePacket(SparseWeights(), true)));

    // One chain in a body's order: correctives, clusters, a wire, the skin.
    {
        const auto channels = BlendChannels();
        std::vector<Revision> chain = {
            {RigExecRevisionOp::BlendShape,
             BlendPacket(channels, FullStrength()), channels},
            {RigExecRevisionOp::Matrix,
             MatrixPacket(SparseWeights(), true),
             {}},
            {RigExecRevisionOp::Matrix,
             MatrixPacket(DenseWeights(), false),
             {}},
            {RigExecRevisionOp::Wire, WirePacket(SparseWeights(), false), {}},
            {RigExecRevisionOp::Skin,
             SkinPacket("dualQuaternion", true, 13, 8),
             {}},
        };
        RigExecGpuDeformTranslation translation;
        Report("chain", Compare(chain, &translation));
        // Next frame: only the moving values change.
        chain[1].packet.transform = RandomTransform(false);
        chain[2].packet.transform = RandomTransform(false);
        chain[4].packet.skinTransforms[2] = RandomTransform(true);
        chain[0].channels[0].weight = 0.37f;
        chain[0].packet = BlendPacket(chain[0].channels, FullStrength());
        Report("chain next frame", Compare(chain, &translation));
        CHECK(translation.LayoutBuilds() == 1);
        // A new envelope is a static change.
        chain[2].packet.weights = DenseWeights();
        Report("chain new envelope", Compare(chain, &translation));
        CHECK(translation.LayoutBuilds() == 2);
    }

    // A delta mush ends a chain: the passes that follow its program.
    {
        using Smoothing = RigExecDeltaMushSmoothing;
        using Transport = RigExecDeltaMushFrameTransport;
        const std::vector<GfVec3f> sheet = Sheet();
        const Revision skin = {RigExecRevisionOp::Skin, SheetSkinPacket(), {}};
        const auto mush = [&](Smoothing smoothing, Transport transport,
                              const RigExecWeightPacket &weights) {
            return Revision{RigExecRevisionOp::DeltaMush,
                            MushPacket(sheet, smoothing, transport, weights),
                            {}};
        };
        const auto compare = [&](const std::vector<Revision> &chain) {
            RigExecGpuDeformTranslation translation;
            return Compare(chain, &translation, true, &sheet);
        };
        Report("delta mush rest, vertex",
               compare({skin, mush(Smoothing::Rest, Transport::Vertex,
                                   FullStrength())}));
        Report("delta mush rest, triangle",
               compare({skin, mush(Smoothing::Rest, Transport::Triangle,
                                   DenseWeights())}));
        Report("delta mush simple",
               compare({skin, mush(Smoothing::Simple, Transport::Triangle,
                                   SparseWeights())}));
        Report("delta mush length weighted",
               compare({skin, mush(Smoothing::LengthWeighted, Transport::Vertex,
                                   FullStrength())}));
        {
            Revision painted =
                mush(Smoothing::Rest, Transport::Triangle, DenseWeights());
            painted.packet.mushSettings.smoothWeights = DenseWeights().values;
            painted.packet.mushPinBorders = false;
            painted.packet.mushDistanceWeight = 1.0f;
            painted.packet.mushDisplacement = 0.7f;
            Report("delta mush painted", compare({skin, painted}));
            painted.packet.mushSettings.onlySmooth = true;
            Report("delta mush only smooth", compare({skin, painted}));
            painted.packet.mushIterations = 0;
            Report("delta mush no iterations", compare({skin, painted}));
        }
        {
            Revision held =
                mush(Smoothing::Rest, Transport::Triangle, DenseWeights());
            held.packet.mushSettings.inwardConstraint = 0.5f;
            held.packet.mushSettings.outwardConstraint = 0.25f;
            Report("delta mush constrained", compare({skin, held}));
            held.packet.mushSettings.leftHanded = true;
            Report("delta mush constrained, left handed",
                   compare({skin, held}));
            held.packet.mushSettings.leftHanded = false;
            held.packet.mushSettings.onlySmooth = true;
            held.packet.mushSettings.outwardConstraint = 1.0f;
            Report("delta mush constrained, only smooth",
                   compare({skin, held}));
        }
        // The mush is layout: a frame that moves the skin builds none, and
        // neither does one that moves its displacement or the weight of an
        // envelope that is one weight everywhere.
        std::vector<Revision> chain = {
            skin, mush(Smoothing::Rest, Transport::Triangle, DenseWeights())};
        RigExecGpuDeformTranslation translation;
        Report("delta mush chain", Compare(chain, &translation, true, &sheet));
        GfMatrix4d bent(1.0);
        bent.SetRotate(GfRotation(GfVec3d(0, 1, 0), -20.0));
        chain[0].packet.skinTransforms[1] = bent;
        Report("delta mush chain next frame",
               Compare(chain, &translation, true, &sheet));
        CHECK(translation.LayoutBuilds() == 1);
        chain[1].packet.mushDisplacement = 0.5f;
        Report("delta mush chain new displacement",
               Compare(chain, &translation, true, &sheet));
        chain[1].packet.mushDisplacement = 0.0f;
        Report("delta mush chain no displacement",
               Compare(chain, &translation, true, &sheet));
        CHECK(translation.LayoutBuilds() == 1);
        chain[1].packet.mushDisplacement = 0.8f;
        chain[1].packet.weights = RigExecWeightPacket::Constant(0.75f);
        Report("delta mush chain one weight",
               Compare(chain, &translation, true, &sheet));
        CHECK(translation.LayoutBuilds() == 2);
        for (const float weight : {0.25f, 0.0f, 1.0f}) {
            chain[1].packet.weights = RigExecWeightPacket::Constant(weight);
            Report("delta mush chain new weight",
                   Compare(chain, &translation, true, &sheet));
        }
        CHECK(translation.LayoutBuilds() == 2);
        // A computation map carries the points there and back, and moves
        // with the frame as the displacement does.
        GfMatrix4d carried(1.0);
        carried.SetRotate(GfRotation(GfVec3d(1, 2, 0), 35.0));
        carried = GfMatrix4d().SetScale(GfVec3d(1.5, 0.7, 2.0)) * carried *
                  GfMatrix4d().SetTranslate(GfVec3d(3, -2, 5));
        for (const float weight : {0.6f, 0.0f, 1.0f}) {
            chain[1].packet.mushComputationToTarget = carried;
            chain[1].packet.weights = RigExecWeightPacket::Constant(weight);
            Report("delta mush chain in a computation space",
                   Compare(chain, &translation, true, &sheet));
        }
        chain[1].packet.weights = DenseWeights();
        Report("delta mush chain in a computation space, painted",
               Compare(chain, &translation, true, &sheet));
        CHECK(translation.LayoutBuilds() == 3);
        chain[1].packet.mushComputationToTarget.SetIdentity();

        // What the passes do not run is refused, and its chain stays on the
        // CPU: corner frames, a map the kernel refuses, a mush that is not
        // last,
        // constrained steps under vertex frames, a displacement the kernel
        // refuses, more iterations than a layout holds.
        const auto refused = [&](const std::vector<Revision> &revisions) {
            std::vector<RigExecGpuRevisionInput> inputs;
            for (const Revision &r : revisions) {
                RigExecGpuRevisionInput in;
                in.op = r.op;
                in.parameters = &r.packet;
                inputs.push_back(in);
            }
            RigExecGpuDeformTranslation refusing;
            RigExecGpuDeformFrame frame;
            return !refusing.Translate(inputs, kPoints, &frame) &&
                   !frame.layout;
        };
        CHECK(refused(
            {skin, mush(Smoothing::Rest, Transport::Corner, FullStrength())}));
        Revision held =
            mush(Smoothing::Rest, Transport::Vertex, FullStrength());
        held.packet.mushSettings.outwardConstraint = 0.5f;
        CHECK(refused({skin, held}));
        Revision mapped =
            mush(Smoothing::Rest, Transport::Vertex, FullStrength());
        mapped.packet.mushComputationToTarget.SetScale(GfVec3d(1, 0, 1));
        CHECK(refused({skin, mapped}));
        Revision displaced =
            mush(Smoothing::Rest, Transport::Vertex, FullStrength());
        displaced.packet.mushDisplacement = 2.0f;
        CHECK(refused({skin, displaced}));
        Revision endless =
            mush(Smoothing::Rest, Transport::Vertex, FullStrength());
        endless.packet.mushIterations = kRigExecGpuDeltaMushMaxIterations + 1;
        CHECK(refused({skin, endless}));
        CHECK(refused(
            {mush(Smoothing::Rest, Transport::Vertex, FullStrength()), skin}));
        Revision broken =
            mush(Smoothing::Rest, Transport::Vertex, FullStrength());
        broken.packet.topologyIndices.pop_back();
        CHECK(refused({skin, broken}));
    }

    // A sphere weight measured inside the program, with points at its
    // centre, on its edge and just off it, far from the origin as a body's
    // are: one measure feeds the matrices after it, the next replaces it.
    {
        std::vector<float> ramp(257);
        for (size_t i = 0; i < ramp.size(); ++i) {
            const float u = float(i) / float(ramp.size() - 1);
            ramp[i] = 0.5f * u + 1.5f * u * u - u * u * u;
        }
        RigExecGpuSphereWeight sphere;
        sphere.centre = GfVec3d(20.123456789, -33.3, 41.7);
        sphere.falloffMax = 25.0f;
        sphere.falloff = ramp.data();
        sphere.falloffCount = ramp.size();
        std::vector<GfVec3f> cloud = Mesh();
        for (int axis = 0; axis < 3; ++axis)
            for (int k = -1; k <= 1; ++k) {
                GfVec3f at(sphere.centre);
                at[axis] += k ? float(k) * 25.0f : 0.0f;
                cloud[size_t(axis * 9 + (k + 1) * 3)] = at;
                at[axis] += 1e-3f;
                cloud[size_t(axis * 9 + (k + 1) * 3 + 1)] = at;
                at[axis] -= 2e-3f;
                cloud[size_t(axis * 9 + (k + 1) * 3 + 2)] = at;
            }
        RigExecGpuSphereWeight second = sphere;
        second.centre = GfVec3d(-10, 5, -20);
        std::vector<Revision> chain = {
            {RigExecRevisionOp::Matrix,
             MatrixPacket(FullStrength(), false),
             {}},
            {RigExecRevisionOp::Matrix, MatrixPacket(FullStrength(), true), {}},
            {RigExecRevisionOp::Skin,
             SkinPacket("classicLinear", true, 9, 4),
             {}},
            {RigExecRevisionOp::Matrix,
             MatrixPacket(FullStrength(), false),
             {}},
        };
        chain[0].measures = &sphere;
        chain[0].measured = chain[1].measured = chain[3].measured = true;
        chain[3].measures = &second;
        RigExecGpuDeformTranslation translation;
        Report("sphere weight", Compare(chain, &translation, true, &cloud));
        CHECK(translation.MeasureEntry(0) == 0 &&
              translation.MeasureEntry(1) == -1 &&
              translation.MeasureEntry(3) == 4);
        // What moves with the frame: centre, axes, radius, scales, strength.
        GfMatrix4d turned(1.0);
        turned.SetRotate(GfRotation(GfVec3d(1, 2, 3), 70.0));
        sphere.toSphere = turned.ExtractRotationMatrix();
        sphere.centre += GfVec3d(3, 1, -2);
        sphere.positive = GfVec3f(1.5f, 0.5f, 1.0f);
        sphere.negative = GfVec3f(0.75f, 1.0f, 2.0f);
        Report("sphere weight moved",
               Compare(chain, &translation, true, &cloud));
        sphere.falloffMin = 10.0f;
        sphere.falloffMax = 40.0f;
        sphere.invert = 0.25f;
        sphere.strength = 0.6f;
        Report("sphere weight settings",
               Compare(chain, &translation, true, &cloud));
        sphere.falloffMin = sphere.falloffMax = 30.0f;
        Report("sphere weight hard edge",
               Compare(chain, &translation, true, &cloud));
        CHECK(translation.LayoutBuilds() == 1);
        // The falloff's samples are layout.
        sphere.falloff = nullptr;
        sphere.falloffCount = 0;
        sphere.falloffMin = 0.0f;
        Report("sphere weight linear falloff",
               Compare(chain, &translation, true, &cloud));
        CHECK(translation.LayoutBuilds() == 2);
    }

    // A refused packet passes its points through on both paths.
    {
        RigExecMoverParameters p = MatrixPacket(DenseWeights(), false);
        p.weights.values.pop_back(); // wrong cardinality
        RigExecGpuDeformTranslation translation;
        Report("refused matrix", Compare({{RigExecRevisionOp::Matrix, p, {}}},
                                         &translation, false));
    }
    TestEqualSkinListsTakeTheirNewName();

    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
