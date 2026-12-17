#include "rigExecGpuDevice/deviceKernels.h"
#include "rigExecGpuDevice/deviceRunner.h"
#include "rigExecGpuDevice/vulkanDevice.h"
#include "rigExecMath/clothKernel.h"
#include "rigExecMath/envelope.h"
#include "rigExecMath/gpuDeformProgram.h"
#include "rigExecMath/gpuDeltaMushBuild.h"
#include "rigExecMath/realMath.h"
#include "rigExecMath/runtimeMath.h"
#include "rigExecOps/deform/matrixDeformDevice.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace rigExec;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

constexpr int kSkipped = 77;
constexpr uint32_t kPoints = 3001;
constexpr float kDeviceTolerance = 2e-4f;

std::mt19937 g_random(4321);

float
Uniform(float lo, float hi)
{
    return std::uniform_real_distribution<float>(lo, hi)(g_random);
}

bool
SameBits(const float *a, const float *b, size_t count, size_t *first)
{
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first)
                *first = i;
            return false;
        }
    }
    return true;
}

std::unique_ptr<RigExecGpuDevice>
ReferenceFactory(std::string *description, std::string *)
{
    if (description)
        *description = "CPU reference";
    return RigExecCreateCpuReferenceGpuDevice();
}

std::vector<float>
RandomPoints(uint32_t count)
{
    std::vector<float> points(3 * size_t(count));
    for (float &v : points)
        v = Uniform(-50.0f, 50.0f);
    return points;
}

void
RandomAffine(float *m, bool scaled)
{
    float axis[3] = {Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1)};
    const float len =
        std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    for (float &a : axis)
        a /= len;
    const float angle = Uniform(-2.0f, 2.0f);
    const float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
    const float x = axis[0], y = axis[1], z = axis[2];
    const float rows[3][3] = {
        {t * x * x + c, t * x * y + s * z, t * x * z - s * y},
        {t * x * y - s * z, t * y * y + c, t * y * z + s * x},
        {t * x * z + s * y, t * y * z - s * x, t * z * z + c}};
    for (int r = 0; r < 3; ++r) {
        const float k = scaled ? Uniform(0.7f, 1.4f) : 1.0f;
        for (int col = 0; col < 3; ++col)
            m[r * 3 + col] = rows[r][col] * k;
    }
    for (int col = 0; col < 3; ++col)
        m[9 + col] = Uniform(-20.0f, 20.0f);
}

struct LayoutBuilder {
    std::shared_ptr<RigExecGpuDeformLayout> layout =
        std::make_shared<RigExecGpuDeformLayout>();
    std::vector<float> frame;

    int32_t Weights(bool painted)
    {
        if (!painted)
            return -1;
        const int32_t at = int32_t(layout->staticF.size());
        for (uint32_t i = 0; i < layout->pointCount; ++i) {
            const float r = Uniform(0, 1);
            layout->staticF.push_back(r < 0.3f   ? 0.0f
                                      : r < 0.6f ? 1.0f
                                                 : Uniform(0, 1));
        }
        return at;
    }

    void Op(RigExecGpuOpKind kind, int32_t envelope, int32_t a = 0,
            int32_t b = 0, int32_t c = 0, int32_t d = 0)
    {
        const int32_t entry[RigExecGpuOpStride] = {
            int32_t(kind), envelope, int32_t(frame.size()), a, b, c, d, 0};
        layout->ops.insert(layout->ops.end(), entry,
                           entry + RigExecGpuOpStride);
        frame.push_back(1.0f);
    }

    void Matrix(bool painted)
    {
        Op(RigExecGpuOpKind::Matrix, Weights(painted));
        float m[12];
        RandomAffine(m, true);
        frame.insert(frame.end(), m, m + 12);
    }

    void Disabled()
    {
        Op(RigExecGpuOpKind::Matrix, -1);
        frame.back() = 0.0f;
        float m[12];
        RandomAffine(m, false);
        frame.insert(frame.end(), m, m + 12);
    }

    void Radial()
    {
        Op(RigExecGpuOpKind::MatrixRadial, Weights(true));
        float m[12];
        RandomAffine(m, false);
        frame.insert(frame.end(), m, m + 12);
        const float radial[15] = {1.1f, 0.9f, 1.05f, 0.6f,  0.8f,
                                  0.0f, 0.8f, m[9],  m[10], m[11],
                                  2.0f, 3.0f, -4.0f, 5.0f,  0.0f};
        frame.insert(frame.end(), radial, radial + 15);
    }

    // A matrix blended by the weight of a sphere at the point's place.
    void Sphere(int32_t samples)
    {
        const int32_t a = int32_t(layout->staticF.size());
        for (int32_t i = 0; i < samples; ++i) {
            const float u = float(i) / float(samples - 1);
            layout->staticF.push_back(u * u * (3.0f - 2.0f * u));
        }
        Op(RigExecGpuOpKind::SphereWeight, -1, a, 0, samples);
        float m[12];
        RandomAffine(m, false);
        const float centre[6] = {5.3f, -2.7f, 9.1f, 1e-7f, -2e-7f, 3e-7f};
        const float shape[10] = {1.0f, 0.8f,  1.2f, 0.9f, 1.1f,
                                 1.0f, 10.0f, 30.f, 0.1f, 0.9f};
        frame.insert(frame.end(), centre, centre + 6);
        frame.insert(frame.end(), m, m + 9);
        frame.insert(frame.end(), shape, shape + 10);
        Op(RigExecGpuOpKind::Matrix, kRigExecGpuMeasuredEnvelope);
        RandomAffine(m, true);
        frame.insert(frame.end(), m, m + 12);
    }

    void Skin(bool dualQuat, int32_t influences, int32_t k)
    {
        const int32_t a = int32_t(layout->staticI.size());
        const int32_t b = int32_t(layout->staticF.size());
        for (uint32_t i = 0; i < layout->pointCount; ++i) {
            float total = 0.0f;
            for (int32_t s = 0; s < k; ++s) {
                layout->staticI.push_back(
                    int32_t((i * 7 + uint32_t(s) * 13) % uint32_t(influences)));
                float w = s == k - 1
                              ? std::max(0.0f, (i % 5 ? 1.0f : 0.8f) - total)
                              : Uniform(0, 1.0f - total) * 0.6f;
                if (s == 1 && i % 4 == 0)
                    w = 0.0f;
                layout->staticF.push_back(w);
                total += w;
            }
        }
        Op(dualQuat ? RigExecGpuOpKind::SkinDualQuat
                    : RigExecGpuOpKind::SkinLinear,
           Weights(true), a, b, k, influences);
        for (int32_t t = 0; t < influences; ++t) {
            if (!dualQuat) {
                float m[12];
                RandomAffine(m, t % 3 == 0);
                frame.insert(frame.end(), m, m + 12);
                continue;
            }
            const float half = Uniform(-1.0f, 1.0f);
            float axis[3] = {Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1)};
            const float len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] +
                                        axis[2] * axis[2]);
            const float s = std::sin(half) / len;
            const float real[4] = {std::cos(half), axis[0] * s, axis[1] * s,
                                   axis[2] * s};
            const float tr[3] = {Uniform(-10, 10), Uniform(-10, 10),
                                 Uniform(-10, 10)};
            const float dual[4] = {
                -0.5f * (tr[0] * real[1] + tr[1] * real[2] + tr[2] * real[3]),
                0.5f * (tr[0] * real[0] + tr[1] * real[3] - tr[2] * real[2]),
                0.5f * (-tr[0] * real[3] + tr[1] * real[0] + tr[2] * real[1]),
                0.5f * (tr[0] * real[2] - tr[1] * real[1] + tr[2] * real[0])};
            frame.insert(frame.end(), real, real + 4);
            frame.insert(frame.end(), dual, dual + 4);
            const bool rigid = t % 4 != 0;
            const float k3 = rigid ? 1.0f : Uniform(0.8f, 1.2f);
            const float stretch[9] = {k3, 0, 0, 0, 1, 0, 0, 0, 1};
            frame.insert(frame.end(), stretch, stretch + 9);
            frame.push_back(rigid ? 1.0f : 0.0f);
        }
        if (dualQuat) {
            const float identity[18] = {1, 0, 0, 0, 0, 0, 0, 0, 1,
                                        0, 0, 0, 1, 0, 0, 0, 1, 1};
            frame.insert(frame.end(), identity, identity + 18);
        }
    }

    void Sparse(bool wire, int32_t samples)
    {
        const int32_t a = int32_t(layout->staticI.size());
        layout->staticI.resize(layout->staticI.size() + layout->pointCount + 1);
        const int32_t b = int32_t(layout->staticI.size());
        const int32_t c = int32_t(layout->staticF.size());
        int32_t entries = 0;
        for (uint32_t i = 0; i < layout->pointCount; ++i) {
            layout->staticI[size_t(a) + i] = entries;
            const int32_t count = int32_t(i % 4);
            for (int32_t e = 0; e < count; ++e) {
                layout->staticI.push_back(
                    int32_t((i + uint32_t(e) * 5) % uint32_t(samples)));
                if (wire) {
                    layout->staticF.push_back(Uniform(0, 1));
                } else {
                    layout->staticF.push_back(Uniform(-2, 2));
                    layout->staticF.push_back(Uniform(-2, 2));
                    layout->staticF.push_back(Uniform(-2, 2));
                }
                ++entries;
            }
        }
        layout->staticI[size_t(a) + layout->pointCount] = entries;
        Op(wire ? RigExecGpuOpKind::Wire : RigExecGpuOpKind::Blend,
           Weights(true), a, b, c);
        for (int32_t s = 0; s < samples; ++s) {
            if (wire) {
                frame.push_back(Uniform(-3, 3));
                frame.push_back(Uniform(-3, 3));
                frame.push_back(Uniform(-3, 3));
            } else {
                frame.push_back(Uniform(0.1f, 1.3f));
            }
        }
    }

    RigExecGpuDeformFrame Finish(uint64_t serial)
    {
        layout->frameFloats = uint32_t(frame.size());
        layout->serial = serial;
        RigExecGpuDeformFrame f;
        f.layout = layout;
        f.frame = frame;
        return f;
    }
};

LayoutBuilder
Builder(uint32_t points)
{
    LayoutBuilder b;
    b.layout->pointCount = points;
    return b;
}

std::vector<float>
Judge(const RigExecGpuDeformFrame &frame, const std::vector<float> &base,
      bool *ok)
{
    std::vector<float> out = base;
    *ok = RigExecRunGpuDeformProgram(frame, out.data(), 0,
                                     frame.layout->pointCount);
    return out;
}

bool
RunChain(RigExecGpuDeviceRunner &runner, uint64_t chain,
         const RigExecGpuDeformFrame &frame, const std::vector<float> &base,
         uint64_t baseVersion, std::vector<float> *out, bool *ok)
{
    out->assign(base.size(), -1.0f);
    std::vector<RigExecGpuDeformJob> jobs(1);
    jobs[0].chain = chain;
    jobs[0].frame = &frame;
    jobs[0].base = base.data();
    jobs[0].baseVersion = baseVersion;
    jobs[0].out = out->data();
    const bool ran = runner.Run(&jobs);
    *ok = jobs[0].ok;
    return ran;
}

void
TestExactChain(RigExecGpuDeviceRunner &runner, const char *name)
{
    LayoutBuilder b = Builder(kPoints);
    b.Matrix(true);
    b.Skin(false, 9, 4);
    b.Disabled();
    b.Sparse(false, 6);
    b.Matrix(false);
    b.Sparse(true, 5);
    const RigExecGpuDeformFrame frame = b.Finish(1);
    const std::vector<float> base = RandomPoints(kPoints);
    bool judgeOk = false;
    const std::vector<float> judge = Judge(frame, base, &judgeOk);
    CHECK(judgeOk);
    std::vector<float> out;
    bool ok = false;
    CHECK(RunChain(runner, 1, frame, base, 1, &out, &ok));
    CHECK(ok);
    size_t first = 0;
    const bool same = SameBits(judge.data(), out.data(), judge.size(), &first);
    std::printf("%s: matrix, linear skin, blend, wire chain of %u points %s "
                "the float judge\n",
                name, kPoints, same ? "bit-identical to" : "DIFFERS from");
    if (!same)
        std::printf("  first difference at float %zu: %.9g vs %.9g\n", first,
                    judge[first], out[first]);
    CHECK(same);

    RigExecGpuDeformFrame next = frame;
    for (float &v : next.frame)
        if (v != 0.0f && v != 1.0f)
            v *= 0.97f;
    const std::vector<float> nextJudge = Judge(next, base, &judgeOk);
    CHECK(RunChain(runner, 1, next, base, 1, &out, &ok));
    CHECK(ok);
    CHECK(SameBits(nextJudge.data(), out.data(), out.size(), nullptr));

    std::vector<float> moved = base;
    for (float &v : moved)
        v += 0.5f;
    const std::vector<float> movedJudge = Judge(next, moved, &judgeOk);
    CHECK(RunChain(runner, 1, next, moved, 2, &out, &ok));
    CHECK(ok);
    CHECK(SameBits(movedJudge.data(), out.data(), out.size(), nullptr));
}

void
TestRoundedChain(RigExecGpuDeviceRunner &runner, const char *name, bool exact)
{
    LayoutBuilder b = Builder(kPoints);
    b.Radial();
    b.Sphere(257);
    b.Skin(true, 7, 3);
    b.Matrix(true);
    b.Sphere(0);
    const RigExecGpuDeformFrame frame = b.Finish(2);
    const std::vector<float> base = RandomPoints(kPoints);
    bool judgeOk = false;
    const std::vector<float> judge = Judge(frame, base, &judgeOk);
    CHECK(judgeOk);
    std::vector<float> out;
    bool ok = false;
    CHECK(RunChain(runner, 2, frame, base, 1, &out, &ok));
    CHECK(ok);
    float worst = 0.0f;
    for (size_t i = 0; i < out.size(); ++i)
        worst = std::max(worst, std::fabs(out[i] - judge[i]));
    std::printf("%s: radial, sphere weight, dual quaternion chain vs the "
                "float judge %.3g\n",
                name, worst);
    if (exact)
        CHECK(SameBits(judge.data(), out.data(), out.size(), nullptr));
    else
        CHECK(worst <= kDeviceTolerance);
}

void
TestDegenerate(RigExecGpuDeviceRunner &runner)
{
    LayoutBuilder b = Builder(64);
    const int32_t a = int32_t(b.layout->staticI.size());
    const int32_t w = int32_t(b.layout->staticF.size());
    for (uint32_t i = 0; i < 64; ++i) {
        b.layout->staticI.push_back(0);
        b.layout->staticI.push_back(1);
        b.layout->staticF.push_back(i == 17 ? 0.5f : 1.0f);
        b.layout->staticF.push_back(i == 17 ? 0.5f : 0.0f);
    }
    b.Op(RigExecGpuOpKind::SkinDualQuat, -1, a, w, 2, 2);
    const float q0[18] = {1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1};
    const float q1[18] = {
        std::nanf(""), 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1};
    b.frame.insert(b.frame.end(), q0, q0 + 18);
    b.frame.insert(b.frame.end(), q1, q1 + 18);
    b.frame.insert(b.frame.end(), q0, q0 + 18);
    const RigExecGpuDeformFrame frame = b.Finish(3);
    const std::vector<float> base = RandomPoints(64);
    bool judgeOk = true;
    Judge(frame, base, &judgeOk);
    std::vector<float> out;
    bool ok = true;
    CHECK(RunChain(runner, 3, frame, base, 1, &out, &ok));
    CHECK(!judgeOk);
    CHECK(!ok);
}

void
TestManyChains(RigExecGpuDeviceRunner &runner)
{
    std::vector<RigExecGpuDeformFrame> frames;
    std::vector<std::vector<float>> bases, outs, judges;
    for (uint32_t c = 0; c < 5; ++c) {
        LayoutBuilder b = Builder(100 + 37 * c);
        b.Matrix(c % 2 == 0);
        b.Sparse(false, 3);
        frames.push_back(b.Finish(10 + c));
        bases.push_back(RandomPoints(100 + 37 * c));
        bool ok = false;
        judges.push_back(Judge(frames.back(), bases.back(), &ok));
        outs.emplace_back(bases.back().size(), 0.0f);
    }
    std::vector<RigExecGpuDeformJob> jobs(frames.size());
    for (size_t c = 0; c < jobs.size(); ++c) {
        jobs[c].chain = 100 + c;
        jobs[c].frame = &frames[c];
        jobs[c].base = bases[c].data();
        jobs[c].baseVersion = 1;
        jobs[c].out = outs[c].data();
    }
    CHECK(runner.Run(&jobs));
    for (size_t c = 0; c < jobs.size(); ++c) {
        CHECK(jobs[c].ok);
        CHECK(SameBits(judges[c].data(), outs[c].data(), outs[c].size(),
                       nullptr));
        runner.Release(100 + c);
    }
}

// A bumpy open grid of quads whose last row is cut into triangles, and
// beside it what a delta mush has to survive: a triangle that is sound at
// rest and collapses to a point when posed, a triangle two of whose rest
// vertices coincide, and a vertex no face names.
struct MushMesh {
    std::vector<RrVec3f> rest, posed;
    std::vector<int> counts, indices;
    size_t loose = 0;
};

MushMesh
MushGrid(int side)
{
    MushMesh mesh;
    for (int r = 0; r < side; ++r)
        for (int c = 0; c < side; ++c)
            mesh.rest.push_back(RrVec3f(float(c) + Uniform(-0.2f, 0.2f),
                                        float(r) + Uniform(-0.2f, 0.2f),
                                        1.5f * std::sin(0.7f * float(c)) *
                                                std::cos(0.5f * float(r)) +
                                            Uniform(-0.25f, 0.25f)));
    for (int r = 0; r + 1 < side; ++r)
        for (int c = 0; c + 1 < side; ++c) {
            const int a = r * side + c, b = a + 1, d = a + side, e = d + 1;
            if (r + 2 < side) {
                mesh.counts.push_back(4);
                mesh.indices.insert(mesh.indices.end(), {a, b, e, d});
            } else {
                mesh.counts.insert(mesh.counts.end(), {3, 3});
                mesh.indices.insert(mesh.indices.end(), {a, b, e, a, e, d});
            }
        }
    const auto triangle = [&mesh](const RrVec3f &a, const RrVec3f &b,
                                  const RrVec3f &c) {
        const int first = int(mesh.rest.size());
        mesh.rest.insert(mesh.rest.end(), {a, b, c});
        mesh.counts.push_back(3);
        mesh.indices.insert(mesh.indices.end(), {first, first + 1, first + 2});
        return size_t(first);
    };
    const float far = float(side) + 4.0f;
    const size_t collapsed = triangle(
        RrVec3f(far, 0, 0), RrVec3f(far + 1, 0, 0.3f), RrVec3f(far, 1, 0.1f));
    triangle(RrVec3f(far, 4, 0), RrVec3f(far + 1, 4, 0.2f),
             RrVec3f(far + 1, 4, 0.2f));
    mesh.loose = mesh.rest.size();
    mesh.rest.push_back(RrVec3f(far, 8, 1));
    // The pose: the grid rolled about x and pushed, with noise on top.
    for (const RrVec3f &p : mesh.rest) {
        const float angle = 0.12f * p[1];
        const float c = std::cos(angle), s = std::sin(angle);
        mesh.posed.push_back(
            RrVec3f(p[0] + 0.3f * p[1] + Uniform(-0.05f, 0.05f),
                    p[1] * c - p[2] * s + Uniform(-0.05f, 0.05f),
                    p[1] * s + p[2] * c + 2.0f + Uniform(-0.05f, 0.05f)));
    }
    for (size_t k = 1; k < 3; ++k)
        mesh.posed[collapsed + k] = mesh.posed[collapsed];
    return mesh;
}

struct MushCase {
    const char *name;
    RigExecDeltaMushSmoothing smoothing;
    RigExecDeltaMushFrameTransport transport;
    int iterations;
    float step;
    bool pinBorders;
    float distanceWeight;
    float displacement;
    bool paintedSmooth;
    bool paintedEnvelope;
    bool onlySmooth;
    // Vulkan agrees with the judge to the bit: no pass takes a square root
    // or a divide.
    bool exact;
    float inwardConstraint = 0.0f;
    float outwardConstraint = 0.0f;
};

std::vector<float>
PaintedWeights(size_t count)
{
    std::vector<float> weights(count);
    for (float &w : weights) {
        const float r = Uniform(0, 1);
        w = r < 0.25f ? 0.0f : r < 0.5f ? 1.0f : Uniform(0, 1);
    }
    return weights;
}

std::vector<float>
FlatPoints(const std::vector<RrVec3f> &points)
{
    std::vector<float> flat;
    flat.reserve(3 * points.size());
    for (const RrVec3f &p : points)
        flat.insert(flat.end(), {p[0], p[1], p[2]});
    return flat;
}

// A chain of one linear skin that ends in \p mush, at \p displacement.
RigExecGpuDeformFrame
MushChain(uint32_t points, RigExecGpuDeltaMushLayout mush, float displacement,
          uint64_t serial)
{
    LayoutBuilder b = Builder(points);
    b.Skin(false, 5, 3);
    b.layout->mush =
        std::make_shared<const RigExecGpuDeltaMushLayout>(std::move(mush));
    b.layout->mushFrame = int32_t(b.frame.size());
    b.frame.insert(b.frame.end(), {1.0f, displacement, 1.0f});
    b.frame.resize(size_t(b.layout->mushFrame) + kRigExecGpuDeformMushFloats);
    return b.Finish(serial);
}

// The CPU kernel, the float judge and a device on one delta mush: the
// judge against the kernel to a tolerance, the device against the judge.
// Returns how many points the kernel kept at their entering positions.
size_t
TestMush(RigExecGpuDeviceRunner &runner, const char *name, bool vulkan,
         const MushMesh &mesh, const MushCase &c, uint64_t serial)
{
    const size_t n = mesh.rest.size();
    RigExecDeltaMushSettings settings;
    settings.smoothing = c.smoothing;
    settings.frameTransport = c.transport;
    settings.onlySmooth = c.onlySmooth;
    settings.inwardConstraint = c.inwardConstraint;
    settings.outwardConstraint = c.outwardConstraint;
    if (c.paintedSmooth)
        settings.smoothWeights = PaintedWeights(n);
    const std::vector<float> envelope =
        c.paintedEnvelope ? PaintedWeights(n) : std::vector<float>();
    RigExecDeltaMushRestData<RrVec3f, RrVec3r> rest;
    CHECK((RigExecBuildDeltaMushRestData<RrVec3f, RrVec3r>(
        mesh.rest, mesh.counts, mesh.indices, c.iterations, c.step,
        c.pinBorders, c.distanceWeight, settings, &rest)));
    std::vector<RrVec3f> cpu = mesh.posed;
    std::vector<char> kept;
    CHECK(RigExecApplyDeltaMushWithRestData(&cpu, rest, c.displacement, &kept));
    for (size_t i = 0; i < n && !envelope.empty(); ++i)
        cpu[i] = RigExecBlendEnvelope(mesh.posed[i], cpu[i], envelope[i]);

    RigExecGpuDeltaMushLayout mush;
    const char *why = "";
    CHECK(RigExecBuildGpuDeltaMushLayout(
        rest, envelope.empty() ? nullptr : envelope.data(), &mush, &why));
    const std::vector<float> entering = FlatPoints(mesh.posed);
    std::vector<float> judge = entering;
    RigExecRunGpuDeltaMush(mush, judge.data(), float(c.displacement));
    const std::vector<float> expected = FlatPoints(cpu);
    float worst = 0.0f;
    for (size_t k = 0; k < judge.size(); ++k)
        worst = std::max(worst, std::fabs(judge[k] - expected[k]));
    // A point the kernel kept is one the judge keeps, to the bit.
    size_t keptCount = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!kept[i])
            continue;
        ++keptCount;
        CHECK(SameBits(&judge[3 * i], &entering[3 * i], 3, nullptr));
    }
    CHECK(SameBits(&judge[3 * mesh.loose], &entering[3 * mesh.loose], 3,
                   nullptr));
    CHECK(worst <= kDeviceTolerance);

    // On a device: the chain's program, then the passes.
    const RigExecGpuDeformFrame frame =
        MushChain(uint32_t(n), mush, float(c.displacement), serial);
    const std::vector<float> base = FlatPoints(mesh.rest);
    std::vector<float> chainJudge = base;
    CHECK(RigExecRunGpuDeformChain(frame, chainJudge.data()));
    std::vector<float> out;
    bool ok = false;
    CHECK(RunChain(runner, serial, frame, base, 1, &out, &ok));
    CHECK(ok);
    float device = 0.0f;
    for (size_t k = 0; k < out.size(); ++k)
        device = std::max(device, std::fabs(out[k] - chainJudge[k]));
    const bool same =
        SameBits(chainJudge.data(), out.data(), out.size(), nullptr);
    std::printf("%s: delta mush %s, %zu points, %zu kept: judge vs CPU "
                "kernel %.3g, device vs judge %.3g%s\n",
                name, c.name, n, keptCount, worst, device,
                same ? " (bit-identical)" : "");
    if (!vulkan || c.exact)
        CHECK(same);
    else
        CHECK(device <= kDeviceTolerance);

    // Passed through for a frame: the program's output is the chain's.
    RigExecGpuDeformFrame passed = frame;
    passed.frame[size_t(frame.layout->mushFrame)] = 0.0f;
    std::vector<float> program = base;
    CHECK(RigExecRunGpuDeformProgram(passed, program.data(), 0, n));
    CHECK(RunChain(runner, serial, passed, base, 1, &out, &ok));
    CHECK(ok);
    CHECK(SameBits(program.data(), out.data(), out.size(), nullptr));
    runner.Release(serial);
    return keptCount;
}

void
TestMushes(RigExecGpuDeviceRunner &runner, const char *name, bool vulkan)
{
    using Smoothing = RigExecDeltaMushSmoothing;
    using Transport = RigExecDeltaMushFrameTransport;
    const MushMesh mesh = MushGrid(24);
    const MushCase cases[] = {
        {"rest, vertex frames, pinned borders", Smoothing::Rest,
         Transport::Vertex, 12, 0.5f, true, 0.0f, 1.0f, false, false, false,
         false},
        {"rest by distance, triangle frames, painted", Smoothing::Rest,
         Transport::Triangle, 30, 0.45f, true, 1.0f, 1.0f, true, true, false,
         false},
        {"simple, triangle frames, free borders", Smoothing::Simple,
         Transport::Triangle, 9, 0.8f, false, 0.0f, 0.6f, false, true, false,
         false},
        {"length weighted, vertex frames", Smoothing::LengthWeighted,
         Transport::Vertex, 7, 0.7f, true, 0.0f, 1.3f, true, false, false,
         false},
        {"rest, only smooth, painted", Smoothing::Rest, Transport::Vertex, 20,
         0.5f, true, 0.5f, 1.0f, true, true, true, true},
        {"simple, only smooth", Smoothing::Simple, Transport::Corner, 5, 1.0f,
         false, 0.0f, 1.0f, false, false, true, true},
        {"no detail to restore", Smoothing::Rest, Transport::Triangle, 6, 0.5f,
         true, 0.0f, 0.0f, false, true, false, true},
        {"no iterations", Smoothing::Rest, Transport::Triangle, 0, 0.5f, true,
         0.0f, 1.0f, false, true, false, true},
        {"rest, constrained, painted", Smoothing::Rest, Transport::Triangle, 12,
         0.45f, true, 0.0f, 1.0f, true, true, false, false, 0.5f, 0.25f},
        {"simple, held inward, free borders", Smoothing::Simple,
         Transport::Triangle, 9, 0.8f, false, 0.0f, 0.6f, false, false, false,
         false, 1.0f, 0.0f},
        {"rest, only smooth, held outward", Smoothing::Rest,
         Transport::Triangle, 20, 0.5f, true, 0.0f, 1.0f, false, true, true,
         false, 0.0f, 1.0f},
    };
    uint64_t serial = 500;
    for (const MushCase &c : cases) {
        const size_t kept = TestMush(runner, name, vulkan, mesh, c, ++serial);
        // With free borders the two degenerate triangles smooth, so their
        // details are not zero and their frames fail: one has no rest
        // normal, the other no posed one.
        if (!c.pinBorders && !c.onlySmooth)
            CHECK(kept >= 6);
    }

    // The corner frame transport has no vertex frame: the layout is
    // refused, and its chain stays on the CPU.
    RigExecDeltaMushSettings corner;
    corner.frameTransport = Transport::Corner;
    RigExecDeltaMushRestData<RrVec3f, RrVec3r> rest;
    CHECK((RigExecBuildDeltaMushRestData<RrVec3f, RrVec3r>(
        mesh.rest, mesh.counts, mesh.indices, 5, 0.5, true, 0.0, corner,
        &rest)));
    RigExecGpuDeltaMushLayout mush;
    CHECK(!RigExecBuildGpuDeltaMushLayout(rest, nullptr, &mush));
}

struct Columns {
    RigExecGpuBuffer x, y, z, w, ox, oy, oz;
};

RigExecGpuBuffer
Make(RigExecGpuDevice &device, uint64_t bytes, uint32_t usage)
{
    RigExecGpuBufferDesc desc;
    desc.bytes = bytes;
    desc.usage = usage;
    std::string error;
    RigExecGpuBuffer b = device.CreateBuffer(desc, &error);
    CHECK(b.IsValid());
    return b;
}

void
MatrixOnDevice(RigExecGpuDevice &device, RigExecGpuKernel kernel,
               const std::vector<float> &points,
               const std::vector<float> &weights, float weight, bool weighted,
               const RrMat4r &transform, std::vector<float> *out)
{
    const uint32_t n = uint32_t(points.size() / 3);
    const uint64_t bytes = uint64_t(n) * sizeof(float);
    constexpr uint32_t in =
        RigExecGpuBufferStorage | RigExecGpuBufferUploadTarget;
    constexpr uint32_t back =
        RigExecGpuBufferStorage | RigExecGpuBufferDownloadSource;
    Columns c{Make(device, bytes, in),   Make(device, bytes, in),
              Make(device, bytes, in),   Make(device, bytes, in),
              Make(device, bytes, back), Make(device, bytes, back),
              Make(device, bytes, back)};
    std::vector<float> x(n), y(n), z(n);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = points[3 * i];
        y[i] = points[3 * i + 1];
        z[i] = points[3 * i + 2];
    }
    std::vector<float> rx(n), ry(n), rz(n);
    RigExecGpuCommandList list;
    list.Upload(c.x, 0, x.data(), bytes);
    list.Upload(c.y, 0, y.data(), bytes);
    list.Upload(c.z, 0, z.data(), bytes);
    if (weighted)
        list.Upload(c.w, 0, weights.data(), bytes);
    const RigExecGpuBinding bindings[rigExecOps::kMatrixDeviceBindingCount] = {
        {c.x, 0, bytes},  {c.y, 0, bytes},
        {c.z, 0, bytes},  {c.w, 0, weighted ? bytes : 0},
        {c.ox, 0, bytes}, {c.oy, 0, bytes},
        {c.oz, 0, bytes}};
    const rigExecOps::MatrixDeformDeviceUniforms u =
        rigExecOps::MatrixDeformDeviceUniformsOf(transform, weight, weighted);
    list.Dispatch(kernel, bindings, rigExecOps::kMatrixDeviceBindingCount, &u,
                  sizeof u, n);
    list.Download(c.ox, 0, rx.data(), bytes);
    list.Download(c.oy, 0, ry.data(), bytes);
    list.Download(c.oz, 0, rz.data(), bytes);
    std::string error;
    const RigExecGpuFence fence = device.Submit(list, &error);
    CHECK(fence.value != 0);
    if (!fence.value)
        std::printf("  submit refused: %s\n", error.c_str());
    for (RigExecGpuBuffer b : {c.x, c.y, c.z, c.w, c.ox, c.oy, c.oz})
        device.DestroyBuffer(b);
    CHECK(device.Wait(fence, &error));
    out->resize(points.size());
    for (uint32_t i = 0; i < n; ++i) {
        (*out)[3 * i] = rx[i];
        (*out)[3 * i + 1] = ry[i];
        (*out)[3 * i + 2] = rz[i];
    }
}

void
TestMatrixKernel(RigExecGpuDevice &vulkan)
{
    std::string error;
    auto reference = RigExecCreateCpuReferenceGpuDevice();
    const RigExecGpuKernel host =
        reference->RegisterKernel(RigExecGpuMatrixDeformKernel(), &error);
    const RigExecGpuKernel device =
        vulkan.RegisterKernel(RigExecGpuMatrixDeformKernel(), &error);
    CHECK(host.IsValid());
    if (!device.IsValid()) {
        std::printf("MatrixDeform: not registered on the device: %s\n",
                    error.c_str());
        CHECK(device.IsValid());
        return;
    }
    const std::vector<float> points = RandomPoints(kPoints);
    std::vector<float> weights(kPoints);
    for (uint32_t i = 0; i < kPoints; ++i) {
        const float r = Uniform(0, 1);
        weights[i] = r < 0.2f   ? 0.0f
                     : r < 0.4f ? 1.0f
                     : r < 0.5f ? Uniform(-0.5f, 0.0f)
                     : r < 0.6f ? Uniform(1.0f, 1.5f)
                                : Uniform(0, 1);
    }
    float m[12];
    RandomAffine(m, true);
    const RrMat4r transform(
        m[0], m[1], m[2], RigExecReal(0.0), m[3], m[4], m[5], RigExecReal(0.0),
        m[6], m[7], m[8], RigExecReal(0.0),
        RigExecReal(m[9]) + RigExecReal(0.1), m[10], m[11], RigExecReal(1.0));
    struct Case {
        const char *name;
        float weight;
        bool weighted;
    };
    const Case cases[] = {{"painted", 1.0f, true},
                          {"uniform 0.37", 0.37f, false},
                          {"uniform 1", 1.0f, false},
                          {"uniform 0", 0.0f, false}};
    for (const Case &c : cases) {
        std::vector<float> a, b;
        MatrixOnDevice(*reference, host, points, weights, c.weight, c.weighted,
                       transform, &a);
        MatrixOnDevice(vulkan, device, points, weights, c.weight, c.weighted,
                       transform, &b);
        size_t first = 0;
        const bool same = SameBits(a.data(), b.data(), a.size(), &first);
        std::printf("MatrixDeform %s: Vulkan %s the reference device\n", c.name,
                    same ? "bit-identical to" : "DIFFERS from");
        if (!same)
            std::printf("  first difference at float %zu: %.9g vs %.9g\n",
                        first, a[first], b[first]);
        CHECK(same);
    }
}

void
TestContract(RigExecGpuDevice &device)
{
    const RigExecGpuCapabilities caps = device.Capabilities();
    CHECK(caps.backend == RigExecGpuBackend::Vulkan);
    CHECK(caps.bindingOffsetAlignment > 0 &&
          caps.bindingOffsetAlignment <= 256);
    CHECK(caps.maxBindings >= rigExecOps::kMatrixDeviceBindingCount);
    CHECK(caps.maxUniformBytes >= sizeof(RigExecGpuXpbdUniforms));
    CHECK(!caps.hostExact);
    std::string error;
    const RigExecGpuKernel kernel =
        device.RegisterKernel(RigExecGpuMatrixDeformKernel(), &error);
    RigExecGpuKernelDesc hostOnly = RigExecGpuMatrixDeformKernel();
    hostOnly.code = nullptr;
    hostOnly.codeCount = 0;
    CHECK(!device.RegisterKernel(hostOnly, &error).IsValid());
    CHECK(!error.empty());
    std::thread([&device] {
        std::string offError;
        CHECK(!device.RegisterKernel(RigExecGpuMatrixDeformKernel(), &offError)
                   .IsValid());
        CHECK(!offError.empty());
    }).join();
    if (!kernel.IsValid())
        return;
    constexpr uint32_t all = RigExecGpuBufferStorage |
                             RigExecGpuBufferUploadTarget |
                             RigExecGpuBufferDownloadSource;
    const uint64_t bytes = 4096;
    const RigExecGpuBuffer a = Make(device, bytes, all);
    const RigExecGpuBuffer b = Make(device, bytes, all);
    std::vector<float> ones(bytes / 4, 1.0f), back(bytes / 4, -1.0f);
    {
        RigExecGpuCommandList list;
        list.Download(a, 0, back.data(), bytes);
        const RigExecGpuFence f = device.Submit(list, &error);
        CHECK(f.value && device.Wait(f, &error));
        CHECK(device.IsComplete(f));
        CHECK(std::all_of(back.begin(), back.end(),
                          [](float v) { return v == 0.0f; }));
    }
    const rigExecOps::MatrixDeformDeviceUniforms u =
        rigExecOps::MatrixDeformDeviceUniformsOf(RrMat4r(1.0), 1.0f, false);
    const auto refused = [&](const RigExecGpuBinding *bindings,
                             uint32_t count) {
        RigExecGpuCommandList list;
        list.Upload(a, 0, ones.data(), bytes);
        list.Dispatch(kernel, bindings, count, &u, sizeof u, 16);
        std::string why;
        const RigExecGpuFence f = device.Submit(list, &why);
        return f.value == 0 && !why.empty();
    };
    const RigExecGpuBinding good[7] = {{a, 0, 64},  {a, 0, 64}, {a, 0, 64},
                                       {a, 0, 0},   {b, 0, 64}, {b, 256, 64},
                                       {b, 512, 64}};
    CHECK(refused(good, 6));
    RigExecGpuBinding unaligned[7];
    std::copy(good, good + 7, unaligned);
    unaligned[4].offset = 2;
    CHECK(refused(unaligned, 7));
    RigExecGpuBinding overlap[7];
    std::copy(good, good + 7, overlap);
    overlap[5].offset = 0;
    CHECK(refused(overlap, 7));
    RigExecGpuBinding outside[7];
    std::copy(good, good + 7, outside);
    outside[6].offset = bytes;
    CHECK(refused(outside, 7));
    {
        RigExecGpuCommandList list;
        list.Download(a, 0, back.data(), bytes);
        const RigExecGpuFence f = device.Submit(list, &error);
        CHECK(f.value && device.Wait(f, &error));
        CHECK(std::all_of(back.begin(), back.end(),
                          [](float v) { return v == 0.0f; }));
    }
    const RigExecGpuBuffer stale = Make(device, bytes, all);
    device.DestroyBuffer(stale);
    {
        RigExecGpuCommandList list;
        list.Upload(stale, 0, ones.data(), bytes);
        CHECK(device.Submit(list, &error).value == 0);
    }
    {
        RigExecGpuCommandList list;
        list.Upload(a, 0, ones.data(), bytes);
        list.Dispatch(kernel, good, 7, &u, sizeof u, 16);
        list.Download(b, 0, back.data(), 64);
        const RigExecGpuFence f = device.Submit(list, &error);
        CHECK(f.value != 0);
        device.DestroyBuffer(a);
        device.DestroyBuffer(b);
        CHECK(device.Wait(f, &error));
        CHECK(std::all_of(back.begin(), back.begin() + 16,
                          [](float v) { return v == 1.0f; }));
    }
    RigExecGpuFence never;
    never.value = 1u << 30;
    CHECK(!device.Wait(never, &error));
}

struct Mesh {
    std::vector<float> points;
    std::vector<int> counts, indices;
    size_t Size() const
    {
        return points.size() / 3;
    }
};

Mesh
Curtain(int n, float size, float top)
{
    Mesh m;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            m.points.insert(m.points.end(),
                            {-size / 2 + size * float(c) / float(n - 1),
                             top - size * float(r) / float(n - 1), 0.0f});
    for (int r = 0; r + 1 < n; ++r)
        for (int c = 0; c + 1 < n; ++c) {
            const int a = r * n + c;
            m.counts.push_back(4);
            m.indices.insert(m.indices.end(), {a, a + 1, a + n + 1, a + n});
        }
    return m;
}

Mesh
Sphere(float radius, int rings, int segments)
{
    Mesh m;
    m.points.insert(m.points.end(), {0.0f, radius, 0.0f});
    for (int r = 1; r < rings; ++r) {
        const float phi = 3.14159265f * float(r) / float(rings);
        for (int s = 0; s < segments; ++s) {
            const float theta = 6.2831853f * float(s) / float(segments);
            m.points.insert(m.points.end(),
                            {radius * std::sin(phi) * std::cos(theta),
                             radius * std::cos(phi),
                             radius * std::sin(phi) * std::sin(theta)});
        }
    }
    m.points.insert(m.points.end(), {0.0f, -radius, 0.0f});
    const int south = int(m.Size()) - 1;
    const auto ring = [segments](int r, int s) {
        return 1 + (r - 1) * segments + (s % segments);
    };
    for (int s = 0; s < segments; ++s) {
        m.counts.push_back(3);
        m.indices.insert(m.indices.end(), {0, ring(1, s + 1), ring(1, s)});
    }
    for (int r = 1; r + 1 < rings; ++r)
        for (int s = 0; s < segments; ++s) {
            m.counts.push_back(4);
            m.indices.insert(m.indices.end(),
                             {ring(r, s), ring(r, s + 1), ring(r + 1, s + 1),
                              ring(r + 1, s)});
        }
    for (int s = 0; s < segments; ++s) {
        m.counts.push_back(3);
        m.indices.insert(m.indices.end(),
                         {south, ring(rings - 1, s), ring(rings - 1, s + 1)});
    }
    return m;
}

void
SolveFree(RigExecGpuDeviceRunner &runner, int ticks, int substeps, int n)
{
    const Mesh curtain = Curtain(n, 20.0f, 40.0f);
    std::vector<float> pins(curtain.Size(), 0.0f);
    for (int c = 0; c < n; ++c)
        pins[size_t(c)] = 1.0f;
    RigExecClothSettings settings;
    settings.substeps = substeps;
    RigExecClothMesh mesh;
    std::string why;
    CHECK(RigExecBuildClothMesh(
        curtain.Size(), curtain.counts.data(), curtain.counts.size(),
        curtain.indices.data(), curtain.indices.size(), false,
        curtain.points.data(), pins.data(), settings, &mesh, &why));
    RigExecClothColliders colliders;
    std::vector<std::vector<float>> entering(size_t(ticks), curtain.points);
    std::vector<RigExecClothTick> window(static_cast<size_t>(ticks));
    for (int k = 0; k < ticks; ++k) {
        for (size_t i = 0; i < curtain.Size(); ++i)
            entering[size_t(k)][3 * i] += 2.0f * float(k);
        window[size_t(k)].entering = entering[size_t(k)].data();
    }
    std::vector<float> cpu(3 * mesh.pointCount), gpu(3 * mesh.pointCount);
    RigExecClothWorkspace ws;
    CHECK(RigExecSolveCloth(mesh, colliders, settings, window.data(),
                            window.size(), 1.0 / 24.0, &ws, cpu.data(), &why));
    std::vector<RigExecGpuSolveJob> jobs(1);
    jobs[0].key =
        1000 + uint64_t(ticks * 100 + substeps) + uint64_t(n) * 100000;
    jobs[0].compiledRigSerial = 1;
    jobs[0].mesh = &mesh;
    jobs[0].colliders = &colliders;
    jobs[0].settings = settings;
    jobs[0].ticks = window.data();
    jobs[0].tickCount = window.size();
    jobs[0].out = gpu.data();
    CHECK(runner.RunSolve(&jobs) && jobs[0].ok);
    float worst = 0.0f;
    for (size_t i = 0; i < cpu.size(); ++i)
        worst = std::max(worst, std::fabs(cpu[i] - gpu[i]));
    std::printf(
        "xpbd solve: free curtain %d x %d, %d ticks x %d substeps: Vulkan "
        "vs CPU %.3g\n",
        n, n, ticks, substeps, worst);
    CHECK(worst < 1e-3f);
}

void
SolveSweep(RigExecGpuDeviceRunner &runner, int n, float radius, int rings)
{
    const float size = 60.0f;
    const Mesh curtain = Curtain(n, size, 40.0f);
    std::vector<float> pins(curtain.Size(), 0.0f);
    for (int c = 0; c < n; ++c)
        pins[size_t(c)] = 1.0f;
    RigExecClothSettings settings;
    RigExecClothMesh mesh;
    std::string why;
    CHECK(RigExecBuildClothMesh(
        curtain.Size(), curtain.counts.data(), curtain.counts.size(),
        curtain.indices.data(), curtain.indices.size(), false,
        curtain.points.data(), pins.data(), settings, &mesh, &why));
    const Mesh sphere = Sphere(radius, rings, 2 * rings);
    RigExecClothColliders colliders;
    CHECK(RigExecAppendClothCollider(
        sphere.Size(), sphere.counts.data(), sphere.counts.size(),
        sphere.indices.data(), sphere.indices.size(), false, &colliders));
    const size_t ticks = size_t(settings.windowFrames) + 1;
    std::vector<std::vector<float>> spheres(ticks);
    std::vector<RigExecClothTick> window(ticks);
    const float centerY = 20.0f;
    for (size_t k = 0; k < ticks; ++k) {
        const float z = -30.0f + 45.0f * float(k) / float(ticks - 1);
        spheres[k] = sphere.points;
        for (size_t i = 0; i < sphere.Size(); ++i) {
            spheres[k][3 * i + 1] += centerY;
            spheres[k][3 * i + 2] += z;
        }
        window[k].entering = curtain.points.data();
        window[k].colliders = spheres[k].data();
        window[k].parameters.damping = 0.1f;
    }
    std::vector<float> cpu(3 * mesh.pointCount), gpu(3 * mesh.pointCount);
    RigExecClothWorkspace ws;
    CHECK(RigExecSolveCloth(mesh, colliders, settings, window.data(),
                            window.size(), 1.0 / 24.0, &ws, cpu.data(), &why));
    std::vector<RigExecGpuSolveJob> jobs(1);
    RigExecGpuSolveJob &job = jobs[0];
    job.key = uint64_t(n);
    job.compiledRigSerial = 1;
    job.mesh = &mesh;
    job.colliders = &colliders;
    job.settings = settings;
    job.frameSeconds = 1.0 / 24.0;
    job.ticks = window.data();
    job.tickCount = window.size();
    job.out = gpu.data();
    CHECK(runner.RunSolve(&jobs));
    CHECK(job.ok);
    CHECK(runner.RunSolve(&jobs));
    CHECK(job.ok);
    float worst = 0.0f, inside = 0.0f;
    RigExecReal mean = 0.0;
    const float cz = -30.0f + 45.0f;
    for (size_t i = 0; i < mesh.pointCount; ++i) {
        float d2 = 0.0f;
        for (int a = 0; a < 3; ++a) {
            const float d = gpu[3 * i + size_t(a)] - cpu[3 * i + size_t(a)];
            d2 += d * d;
        }
        worst = std::max(worst, std::sqrt(d2));
        mean += std::sqrt(RigExecReal(d2)) / RigExecReal(mesh.pointCount);
        const float dx = gpu[3 * i], dy = gpu[3 * i + 1] - centerY,
                    dz = gpu[3 * i + 2] - cz;
        inside =
            std::max(inside, radius - std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    std::printf(
        "xpbd solve: sweep %d x %d, sphere %zu triangles: Vulkan vs CPU "
        "%.3g (mean %.3g), deepest inside %.3g\n",
        n, n, colliders.triangles.size() / 3, worst, mean, inside);
    const float spacing = size / float(n - 1);
    CHECK(mean < 0.02 * spacing);
    CHECK(worst < 0.5f * spacing);
    CHECK(inside < 0.2f * radius);
}

} // namespace

int
main()
{
    std::string error;
    {
        auto reference =
            RigExecGpuDeviceRunner::Create(&ReferenceFactory, &error);
        CHECK(reference != nullptr);
        if (reference) {
            TestExactChain(*reference, "reference device");
            TestRoundedChain(*reference, "reference device", true);
            TestDegenerate(*reference);
            TestManyChains(*reference);
            TestMushes(*reference, "reference device", false);
            CHECK(reference->HasMush() && !reference->HasSolve());
        }
    }
    std::string description;
    std::unique_ptr<RigExecGpuDevice> vulkan =
        RigExecCreateVulkanGpuDevice(&description, &error);
    if (!vulkan) {
        std::printf("no Vulkan device (%s): Vulkan checks skipped\n",
                    error.c_str());
        if (g_failures) {
            std::printf("%d failure(s)\n", g_failures);
            return 1;
        }
        return kSkipped;
    }
    std::printf("Vulkan device: %s\n", description.c_str());
    TestContract(*vulkan);
    TestMatrixKernel(*vulkan);
    vulkan.reset();
    auto runner =
        RigExecGpuDeviceRunner::Create(&RigExecCreateVulkanGpuDevice, &error);
    CHECK(runner != nullptr);
    if (runner) {
        TestExactChain(*runner, "Vulkan");
        TestRoundedChain(*runner, "Vulkan", false);
        TestDegenerate(*runner);
        TestManyChains(*runner);
        TestMushes(*runner, "Vulkan", true);
        CHECK(runner->HasMush());
        CHECK(runner->HasSolve());
        if (runner->HasSolve()) {
            SolveFree(*runner, 3, 2, 6);
            SolveFree(*runner, 6, 4, 9);
            SolveSweep(*runner, 24, 12.0f, 12);
            CHECK(runner->SolveCount() == 4);
        }
    }
    if (g_failures) {
        std::printf("%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
