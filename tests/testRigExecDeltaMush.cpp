#include "rigExecGfGeometry.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/internal/parallel.h"
#include "rigExecAuthoring/rigBuilder.h"
#include "rigExecBake/bake.h"
#include "rigExecRuntime/runtime.h"
#include <cstring>
#include <cstdio>
#include "pxr/base/plug/registry.h"
#include "pxr/base/gf/rotation.h"
#include "pxr/usd/usdGeom/mesh.h"
#include <cmath>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <atomic>
#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE2__)
#include <xmmintrin.h>
#endif
using namespace rigExec;
PXR_NAMESPACE_USING_DIRECTIVE
#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x))                                                              \
            throw std::runtime_error(#x);                                      \
    } while (false)
#include "rigExecRuntimeDrive.h"
#include "deltaMushReferenceFixtures.h"
#include "deltaMushConstraintFixtures.h"
#include "rigExecFrameRead.h"

using rigExecTest::ReadFrame;
static bool
Near(const std::vector<GfVec3f> &a, const std::vector<GfVec3f> &b,
     double e = 1e-5)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if ((a[i] - b[i]).GetLength() > e)
            return false;
    return true;
}
static void
CheckReferenceFixtures()
{
    for (const auto &fixture : DeltaMushReferenceFixtures()) {
        RigExecDeltaMushSettings settings;
        settings.smoothing = fixture.lengthWeighted
                                 ? RigExecDeltaMushSmoothing::LengthWeighted
                                 : RigExecDeltaMushSmoothing::Simple;
        settings.frameTransport = RigExecDeltaMushFrameTransport::Corner;
        settings.smoothWeights = fixture.weights;
        settings.edges = fixture.edges;
        settings.onlySmooth = fixture.onlySmooth;
        auto actual = fixture.input;
        CHECK(RigExecApplyDeltaMush(&actual, fixture.rest, fixture.counts,
                                    fixture.indices, 4, fixture.step,
                                    fixture.pin, 0, fixture.detail, settings));
        CHECK(Near(actual, fixture.expected, 2e-6));
        // A nonuniform affine owner map must preserve local smoothing behavior.
        GfMatrix4d computationToTarget(1);
        computationToTarget.SetScale(GfVec3d(1.4, 0.73, 1.15));
        GfMatrix4d rotate(1);
        rotate.SetRotate(GfRotation(GfVec3d(1, 2, 3), 28));
        computationToTarget *= rotate;
        computationToTarget.SetTranslateOnly(GfVec3d(0.3, -0.2, 0.4));
        auto transformedInput = fixture.input,
             transformedExpected = fixture.expected;
        for (auto &p : transformedInput)
            p = GfVec3f(computationToTarget.Transform(GfVec3d(p)));
        for (auto &p : transformedExpected)
            p = GfVec3f(computationToTarget.Transform(GfVec3d(p)));
        actual = transformedInput;
        CHECK(RigExecApplyDeltaMush(&actual, fixture.rest, fixture.counts,
                                    fixture.indices, 4, fixture.step,
                                    fixture.pin, 0, fixture.detail, settings,
                                    computationToTarget));
        CHECK(Near(actual, transformedExpected, 3e-6));
        auto stage = UsdStage::CreateInMemory();
        auto rig = RigExecRigBuilder::Create(stage, SdfPath("/Rig"));
        auto mesh = UsdGeomMesh::Define(stage, SdfPath("/Rig/Body"));
        mesh.CreatePointsAttr().Set(
            VtVec3fArray(transformedInput.begin(), transformedInput.end()));
        mesh.CreateFaceVertexCountsAttr().Set(
            VtIntArray(fixture.counts.begin(), fixture.counts.end()));
        mesh.CreateFaceVertexIndicesAttr().Set(
            VtIntArray(fixture.indices.begin(), fixture.indices.end()));
        auto mush = rig.NewMoverChain("deform", mesh.GetPointsAttr().GetPath())
                        .AddDeltaMushMover("mush");
        mush.SetRestPoints(fixture.rest);
        mush.SetIterations(4);
        mush.SetStep(fixture.step);
        mush.SetPinBorders(fixture.pin);
        auto prim = mush.GetPrim();
        CHECK(prim.GetAttribute(TfToken("inputs:smoothing"))
                  .Set(TfToken(fixture.lengthWeighted ? "lengthWeighted"
                                                      : "simple")));
        CHECK(prim.GetAttribute(TfToken("inputs:frameTransport"))
                  .Set(TfToken("corner")));
        CHECK(prim.GetAttribute(TfToken("inputs:displacement"))
                  .Set(fixture.detail));
        CHECK(prim.GetAttribute(TfToken("inputs:smoothWeights"))
                  .Set(VtFloatArray(fixture.weights.begin(),
                                    fixture.weights.end())));
        CHECK(prim.GetAttribute(TfToken("inputs:edges"))
                  .Set(VtIntArray(fixture.edges.begin(), fixture.edges.end())));
        CHECK(prim.GetAttribute(TfToken("inputs:onlySmooth"))
                  .Set(fixture.onlySmooth));
        CHECK(prim.GetAttribute(TfToken("inputs:computationToTarget"))
                  .Set(computationToTarget));
        RigExecRigEvaluator evaluator(stage, SdfPath("/Rig"));
        // The independent scalar reference judges every evaluation.
        evaluator.cpuReference = true;
        std::vector<std::string> diagnostics;
        CHECK(evaluator.Compile(&diagnostics));
        std::string before;
        stage->GetRootLayer()->ExportToString(&before);
        auto pose = evaluator.Evaluate(UsdTimeCode(1));
        CHECK(pose.valid);
        CHECK(pose.referenceMismatches == 0);
        CHECK(pose.referenceAgreements > 0);
        auto value = ReadFrame(pose)
                         .movedProperties.at(mesh.GetPointsAttr().GetPath())
                         .Get<VtVec3fArray>();
        CHECK(Near({value.begin(), value.end()}, transformedExpected, 3e-6));
        RigExecBakeOpts options;
        options.time = 1;
        RigExecBakeResult result;
        std::string error;
        CHECK(RigExecBakeToBinary(evaluator, options, &result, &error));
        auto reader = RigExecRuntimeReader::Open(result.bytes.data(),
                                                 result.bytes.size(), &error);
        CHECK(reader);
        CHECK(reader->Execute(&error));
        bool found = false;
        for (const auto &points : reader->GetPoints()) {
            if (points.path != mesh.GetPointsAttr().GetPath().GetString())
                continue;
            found = true;
            CHECK(points.points.size() == value.size());
            for (size_t i = 0; i < value.size(); ++i)
                CHECK(std::memcmp(points.points[i].data(), value[i].data(),
                                  3 * sizeof(float)) == 0);
        }
        CHECK(found);
        std::string after;
        stage->GetRootLayer()->ExportToString(&after);
        CHECK(before == after);
        // Live frame folding must use the evaluated provider, including binary
        // avar edits after an export containing only its identity pose.
        auto owner = rig.AddControl("Owner", GfMatrix4d(1));
        CHECK(prim.GetRelationship(TfToken("rigExec:frame"))
                  .SetTargets({owner.GetPath()}));
        mush.SetReadPhase(TfToken("rigExec:frame"), "final");
        CHECK(RigExecBakeToBinary(evaluator, options, &result, &error));
        reader = RigExecRuntimeReader::Open(result.bytes.data(),
                                            result.bytes.size(), &error);
        CHECK(reader);
        for (double scale : {1.0, 0.74, 1.31, 1.0}) {
            owner.SetAvarScale(1, scale, 1);
            CHECK(reader->SetInput(
                owner.GetPath().AppendProperty(TfToken("avars:sy")).GetString(),
                scale, &error));
            pose = evaluator.Evaluate(UsdTimeCode(1));
            CHECK(pose.valid);
            CHECK(pose.referenceMismatches == 0);
            CHECK(pose.referenceAgreements > 0);
            CHECK(reader->Execute(&error));
            value = ReadFrame(pose)
                        .movedProperties.at(mesh.GetPointsAttr().GetPath())
                        .Get<VtVec3fArray>();
            GfMatrix4d scaling(1);
            scaling.SetScale(GfVec3d(1, scale, 1));
            actual = transformedInput;
            CHECK(RigExecApplyDeltaMush(
                &actual, fixture.rest, fixture.counts, fixture.indices, 4,
                fixture.step, fixture.pin, 0, fixture.detail, settings,
                computationToTarget * scaling));
            CHECK(Near({value.begin(), value.end()}, actual, 3e-6));
            found = false;
            for (const auto &points : reader->GetPoints()) {
                if (points.path != mesh.GetPointsAttr().GetPath().GetString())
                    continue;
                found = true;
                CHECK(points.points.size() == value.size());
                for (size_t i = 0; i < value.size(); ++i)
                    CHECK(std::memcmp(points.points[i].data(), value[i].data(),
                                      3 * sizeof(float)) == 0);
            }
            CHECK(found);
        }
        mush.SetReadPhase(TfToken("rigExec:frame"), "/Rig/Movers");
        RigExecRigEvaluator invalidPhase(stage, SdfPath("/Rig"));
        diagnostics.clear();
        CHECK(invalidPhase.Compile(&diagnostics));
        CHECK(std::any_of(
            diagnostics.begin(), diagnostics.end(), [](const std::string &d) {
                return d.find("frame read phase must be base or final") !=
                       std::string::npos;
            }));
    }
}
// The envelope-support kernel must equal the full kernel bit for bit on every
// active vertex and leave every other point as it entered, for every
// smoothing mode, frame transport, border pin, distance weight and per-vertex
// smoothing weight. The mesh mixes quads and triangles so quad diagonals (two
// edge rings apart, but one face apart) are exercised.
// Splits every loop it is given into slices of 7 elements dealt round-robin
// to four threads, ignoring the grain, so a kernel whose slices are not
// independent shows up as a mismatch against its serial run.
static const RigExecRangeRunner kInterleavedRanges =
    [](size_t count, size_t, const RigExecRangeBody &body) {
        constexpr size_t slice = 7, threads = 4;
        std::vector<std::thread> pool;
        for (size_t t = 0; t < threads; ++t)
            pool.emplace_back([&body, count, t] {
                for (size_t b = t * slice; b < count; b += threads * slice)
                    body(b, std::min(count, b + slice));
            });
        for (std::thread &thread : pool)
            thread.join();
    };

static bool
SameBytes(const std::vector<GfVec3f> &a, const std::vector<GfVec3f> &b)
{
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(GfVec3f)) == 0;
}

// The floating-point environment (codex review, round 4). A host may run with
// flush-to-zero, denormals-are-zero or another rounding mode. Split loops
// must then still round as the calling thread does, and the radial matrix
// kernel's zero-weight shortcut must still return what the identity
// transform returns on that thread.
static bool SameBytes(const std::vector<GfVec3f> &a,
                      const std::vector<GfVec3f> &b);

static void
CheckFloatEnvironment()
{
#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE2__)
    const unsigned saved = _mm_getcsr();
    CHECK(RigExecFloatEnvironmentIsDefault());
    const unsigned environments[] = {
        saved,
        saved | 0x8040u,              // flush-to-zero + denormals-are-zero
        saved | 0x8000u,              // flush-to-zero only
        (saved & ~0x6000u) | 0x2000u, // round toward negative
    };
    for (unsigned csr : environments) {
        _mm_setcsr(csr);
        CHECK(RigExecFloatEnvironmentIsDefault() == (csr == saved));
        // Every slice of a split loop runs in the caller's environment.
        std::atomic<bool> same(true);
        // Control bits only; the low six are sticky status flags.
        RigExecParallelForInCallerEnvironment(
            1 << 16, 256, [&](size_t, size_t) {
                if ((_mm_getcsr() & ~0x3Fu) != (csr & ~0x3Fu))
                    same = false;
            });
        CHECK(same.load());
        CHECK((_mm_getcsr() & ~0x3Fu) == (csr & ~0x3Fu));
    }
    _mm_setcsr(saved);
    CHECK(RigExecFloatEnvironmentIsDefault());
    // The masked delta mush memo remembers the control state with its result
    // (codex review, round 5): a result cached under the default environment
    // is not handed back under FTZ/DAZ, where the same inputs flush.
    {
        const std::vector<GfVec3f> restTwo{{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                                           {3, 0, 0}, {4, 0, 0}, {3, 1, 0}};
        const std::vector<int> countsTwo{3, 3}, indicesTwo{0, 1, 2, 3, 4, 5};
        RigExecDeltaMushSettings settings;
        settings.smoothing = RigExecDeltaMushSmoothing::Simple;
        settings.onlySmooth = true;
        RigExecDeltaMushRestData<GfVec3f, GfVec3d> data;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            restTwo, countsTwo, indicesTwo, 1, 0.5, false, 0, settings,
            &data)));
        std::vector<GfVec3f> tiny = restTwo;
        for (GfVec3f &p : tiny)
            p[0] = 1e-40f;
        std::vector<char> mask(6, 0);
        mask[0] = 1;
        RigExecDeltaMushMaskMemo<GfVec3f> memo;
        auto first = tiny;
        CHECK(RigExecApplyDeltaMushWithRestDataMasked(&first, data, 1.0, mask,
                                                      nullptr, &memo));
        _mm_setcsr(saved | 0x8040u);
        auto cached = tiny, fresh = tiny;
        const bool cachedOk = RigExecApplyDeltaMushWithRestDataMasked(
            &cached, data, 1.0, mask, nullptr, &memo);
        const bool freshOk =
            RigExecApplyDeltaMushWithRestDataMasked(&fresh, data, 1.0, mask);
        _mm_setcsr(saved);
        CHECK(cachedOk && freshOk);
        CHECK(SameBytes(cached, fresh));
        CHECK(!SameBytes(first,
                         fresh)); // the environment really changes the answer
        auto again = tiny;
        CHECK(RigExecApplyDeltaMushWithRestDataMasked(&again, data, 1.0, mask,
                                                      nullptr, &memo));
        CHECK(SameBytes(again, first));
    }
#endif
}

static void
CheckMaskedMatchesFull()
{
    const int W = 24, H = 18;
    std::vector<GfVec3f> rest;
    for (int y = 0; y <= H; ++y)
        for (int x = 0; x <= W; ++x)
            rest.emplace_back(0.1f * x, 0.1f * y,
                              0.05f * std::sin(0.4f * x) * std::cos(0.3f * y));
    std::vector<int> counts, indices;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int a = y * (W + 1) + x, b = a + 1, c = a + W + 2,
                      d = a + W + 1;
            if ((x + y) % 3 == 0) {
                counts.insert(counts.end(), {3, 3});
                indices.insert(indices.end(), {a, b, c, a, c, d});
            } else {
                counts.push_back(4);
                indices.insert(indices.end(), {a, b, c, d});
            }
        }
    std::vector<GfVec3f> posed = rest;
    for (size_t i = 0; i < posed.size(); ++i)
        posed[i] += GfVec3f(0.03f * std::sin(1.7f * float(i)),
                            0.02f * std::cos(0.9f * float(i)),
                            0.08f * std::sin(0.11f * float(i)));
    std::vector<char> active(rest.size(), 0);
    for (size_t i = 0; i < rest.size(); ++i) {
        const GfVec3f d = rest[i] - GfVec3f(1.1f, 0.9f, 0);
        active[i] = d[0] * d[0] + d[1] * d[1] < 0.16f; // a disc of ~50 vertices
    }
    active[0] = 1; // and a border corner
    std::vector<float> smoothWeights(rest.size());
    for (size_t i = 0; i < rest.size(); ++i)
        smoothWeights[i] = float((i * 7) % 10) / 9.0f;
    size_t cases = 0;
    for (auto smoothing :
         {RigExecDeltaMushSmoothing::Rest, RigExecDeltaMushSmoothing::Simple,
          RigExecDeltaMushSmoothing::LengthWeighted})
        for (auto transport : {RigExecDeltaMushFrameTransport::Corner,
                               RigExecDeltaMushFrameTransport::Vertex,
                               RigExecDeltaMushFrameTransport::Triangle})
            for (bool onlySmooth : {false, true})
                for (bool pin : {true, false})
                    for (bool weighted : {false, true})
                        for (double distanceWeight : {0.0, 0.5}) {
                            RigExecDeltaMushSettings settings;
                            settings.smoothing = smoothing;
                            settings.frameTransport = transport;
                            settings.onlySmooth = onlySmooth;
                            if (weighted)
                                settings.smoothWeights = smoothWeights;
                            RigExecDeltaMushRestData<GfVec3f, GfVec3d> restData;
                            if (!RigExecBuildDeltaMushRestData<GfVec3f,
                                                               GfVec3d>(
                                    rest, counts, indices, 5, 0.5, pin,
                                    distanceWeight, settings, &restData))
                                continue;
                            auto full = posed, masked = posed;
                            CHECK(RigExecApplyDeltaMushWithRestData(
                                &full, restData, 0.8));
                            CHECK(RigExecApplyDeltaMushWithRestDataMasked(
                                &masked, restData, 0.8, active));
                            for (size_t i = 0; i < rest.size(); ++i) {
                                const GfVec3f &want =
                                    active[i] ? full[i] : posed[i];
                                CHECK(std::memcmp(&masked[i], &want,
                                                  sizeof(GfVec3f)) == 0);
                            }
                            // Split across threads: the same bytes, and the same verdict.
                            auto threaded = posed;
                            CHECK(RigExecApplyDeltaMushWithRestDataMasked(
                                &threaded, restData, 0.8, active,
                                &kInterleavedRanges));
                            CHECK(SameBytes(threaded, masked));
                            CHECK(
                                RigExecDeltaMushMaskPreservesVerdict(
                                    posed, restData, 0.8) ==
                                RigExecDeltaMushMaskPreservesVerdict(
                                    posed, restData, 0.8, &kInterleavedRanges));
                            // The memo answers every call exactly as a fresh call does: a
                            // repeat, an edit no active result reads, an edit one does, a new
                            // displacement, a new mask, and the original again.
                            {
                                RigExecDeltaMushMaskMemo<GfVec3f> memo;
                                const auto viaMemo = [&](std::vector<GfVec3f>
                                                             in,
                                                         double displacement,
                                                         const std::vector<char>
                                                             &mask) {
                                    CHECK(
                                        RigExecApplyDeltaMushWithRestDataMasked(
                                            &in, restData, displacement, mask,
                                            &kInterleavedRanges, &memo));
                                    return in;
                                };
                                const auto fresh = [&](std::vector<GfVec3f> in,
                                                       double displacement,
                                                       const std::vector<char>
                                                           &mask) {
                                    CHECK(
                                        RigExecApplyDeltaMushWithRestDataMasked(
                                            &in, restData, displacement, mask));
                                    return in;
                                };
                                auto outside = posed, inside = posed;
                                outside.back() += GfVec3f(
                                    0.01f, -0.02f,
                                    0.03f); // the corner opposite the disc
                                for (size_t i = 0; i < inside.size(); ++i)
                                    if (active[i] && i != 0) {
                                        inside[i] += GfVec3f(0.005f, 0, 0);
                                        break;
                                    }
                                std::vector<char> smaller = active;
                                smaller[0] = 0;
                                CHECK(SameBytes(viaMemo(posed, 0.8, active),
                                                masked));
                                CHECK(SameBytes(viaMemo(posed, 0.8, active),
                                                masked));
                                CHECK(SameBytes(viaMemo(outside, 0.8, active),
                                                fresh(outside, 0.8, active)));
                                CHECK(SameBytes(viaMemo(inside, 0.8, active),
                                                fresh(inside, 0.8, active)));
                                CHECK(SameBytes(viaMemo(inside, 0.5, active),
                                                fresh(inside, 0.5, active)));
                                CHECK(SameBytes(viaMemo(inside, 0.5, smaller),
                                                fresh(inside, 0.5, smaller)));
                                CHECK(SameBytes(viaMemo(posed, 0.8, active),
                                                masked));
                                // Copy on write: a copy of the memo (what a program clone holds)
                                // shares the published plan and result, and a call through the
                                // copy replaces the copy's pointers without touching what the
                                // original points at.
                                {
                                    using Memo =
                                        RigExecDeltaMushMaskMemo<GfVec3f>;
                                    Memo clone = memo;
                                    CHECK(clone.plan == memo.plan &&
                                          clone.result == memo.result);
                                    const auto plan0 = memo.plan;
                                    const auto result0 = memo.result;
                                    const std::vector<GfVec3f> held =
                                        result0 ? result0->activeResult
                                                : std::vector<GfVec3f>();
                                    auto viaClone = inside;
                                    CHECK(
                                        RigExecApplyDeltaMushWithRestDataMasked(
                                            &viaClone, restData, 0.5, smaller,
                                            &kInterleavedRanges, &clone));
                                    CHECK(SameBytes(
                                        viaClone, fresh(inside, 0.5, smaller)));
                                    CHECK(memo.plan == plan0 &&
                                          memo.result == result0);
                                    CHECK(
                                        !result0 ||
                                        SameBytes(result0->activeResult, held));
                                    CHECK(clone.plan != plan0);
                                }
                                // The memo is really consulted: a poisoned result comes back for
                                // an input it may reuse, and a recompute replaces it otherwise.
                                // Where the control word cannot be read, nothing is ever reused.
                                {
                                    using Memo =
                                        RigExecDeltaMushMaskMemo<GfVec3f>;
                                    auto poisoned =
                                        std::make_shared<Memo::Result>(
                                            *memo.result);
                                    for (auto &p : poisoned->activeResult)
                                        p = GfVec3f(7);
                                    memo.result = poisoned;
                                }
                                const auto reused =
                                    viaMemo(outside, 0.8, active);
                                if (RigExecFloatControlWord() !=
                                    kRigExecUnknownFloatControl)
                                    CHECK(
                                        memo.result &&
                                        reused[memo.plan->activeList.front()] ==
                                            GfVec3f(7));
                                else
                                    CHECK(SameBytes(
                                        reused, fresh(outside, 0.8, active)));
                                CHECK(SameBytes(viaMemo(inside, 0.8, active),
                                                fresh(inside, 0.8, active)));
                            }
                            ++cases;
                        }
    CHECK(cases >= 40);
    // No active vertex is a pass-through; a full mask is the full kernel.
    RigExecDeltaMushRestData<GfVec3f, GfVec3d> restData;
    CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
        rest, counts, indices, 5, 0.5, true, 0, RigExecDeltaMushSettings(),
        &restData)));
    auto none = posed;
    CHECK(RigExecApplyDeltaMushWithRestDataMasked(
        &none, restData, 1.0, std::vector<char>(rest.size(), 0)));
    CHECK(std::memcmp(none.data(), posed.data(),
                      posed.size() * sizeof(GfVec3f)) == 0);
    auto all = posed, reference = posed;
    CHECK(RigExecApplyDeltaMushWithRestDataMasked(
        &all, restData, 1.0, std::vector<char>(rest.size(), 1)));
    CHECK(RigExecApplyDeltaMushWithRestData(&reference, restData, 1.0));
    CHECK(std::memcmp(all.data(), reference.data(),
                      posed.size() * sizeof(GfVec3f)) == 0);
    // A mask of the wrong size is refused and leaves the points alone.
    auto refused = posed;
    CHECK(!RigExecApplyDeltaMushWithRestDataMasked(&refused, restData, 1.0,
                                                   std::vector<char>(3, 1)));
    CHECK(refused == posed);
    // Every point fails alone, so the masked kernel may always stand in.
    CHECK(RigExecDeltaMushMaskPreservesVerdict(posed, restData, 1.0));

    // Two disconnected triangles, only vertex 0 active, the second triangle
    // collapsed to a point. The collapsed vertices' frames are degenerate:
    // under any transport they keep their entering positions and every
    // other point applies, and the masked result at vertex 0 is the full one.
    const std::vector<GfVec3f> twoRest{{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                                       {3, 0, 0}, {4, 0, 0}, {3, 1, 0}};
    const std::vector<int> twoCounts{3, 3}, twoIndices{0, 1, 2, 3, 4, 5};
    auto twoPosed = twoRest;
    for (int i = 0; i < 3; ++i)
        twoPosed[i] *= 2.0f;
    for (int i = 3; i < 6; ++i)
        twoPosed[i] = GfVec3f(3, 0, 0);
    std::vector<char> first(6, 0);
    first[0] = 1;
    for (auto transport : {RigExecDeltaMushFrameTransport::Vertex,
                           RigExecDeltaMushFrameTransport::Corner,
                           RigExecDeltaMushFrameTransport::Triangle}) {
        RigExecDeltaMushSettings settings;
        settings.frameTransport = transport;
        RigExecDeltaMushRestData<GfVec3f, GfVec3d> twoData;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            twoRest, twoCounts, twoIndices, 1, 0.5, false, 0, settings,
            &twoData)));
        auto full = twoPosed, masked = twoPosed;
        std::vector<char> kept;
        CHECK(RigExecApplyDeltaMushWithRestData(&full, twoData, 1.0, &kept));
        CHECK(RigExecApplyDeltaMushWithRestDataMasked(&masked, twoData, 1.0,
                                                      first));
        CHECK(std::memcmp(&full[0], &masked[0], sizeof(GfVec3f)) == 0);
        CHECK(kept.size() == 6 && !kept[0]);
        for (int i = 0; i < 6; ++i)
            if (kept[size_t(i)])
                CHECK(std::memcmp(&full[size_t(i)], &twoPosed[size_t(i)],
                                  sizeof(GfVec3f)) == 0);
        if (transport != RigExecDeltaMushFrameTransport::Corner)
            CHECK(kept[3] && kept[4] && kept[5]);
        CHECK(RigExecDeltaMushMaskPreservesVerdict(twoPosed, twoData, 1.0));
    }

    // Overflow fails only the overflowing points: vertex 3 (an extrapolating
    // simple step drives it past float max) keeps its entering position while
    // vertex 0 computes, in the masked and the full kernel alike.
    {
        RigExecDeltaMushSettings settings;
        settings.smoothing = RigExecDeltaMushSmoothing::Simple;
        settings.frameTransport = RigExecDeltaMushFrameTransport::Corner;
        RigExecDeltaMushRestData<GfVec3f, GfVec3d> data;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            twoRest, twoCounts, twoIndices, 1, 3.0, false, 0, settings,
            &data)));
        auto entering = twoRest;
        entering[3] = GfVec3f(1e38f, 0, 0);
        entering[4] = GfVec3f(-1e38f, 0, 0);
        entering[5] = GfVec3f(-1e38f, 1, 0);
        std::vector<char> both(6, 0);
        both[0] = both[3] = 1;
        auto attempt = entering, full = entering;
        CHECK(
            RigExecApplyDeltaMushWithRestDataMasked(&attempt, data, 1.0, both));
        CHECK(RigExecApplyDeltaMushWithRestData(&full, data, 1.0));
        CHECK(std::memcmp(&attempt[0], &full[0], sizeof(GfVec3f)) == 0);
        CHECK(std::memcmp(&attempt[3], &entering[3], sizeof(GfVec3f)) == 0);
        CHECK(std::memcmp(&full[3], &entering[3], sizeof(GfVec3f)) == 0);
    }

    // Rest data whose smoothing divides 0 by 0 (underflowing inverse-distance
    // weights), or whose detail overflows: the affected points keep their
    // entering positions, and the masked result is the full one.
    {
        RigExecDeltaMushSettings onlySmooth;
        onlySmooth.onlySmooth = true;
        std::vector<GfVec3f> farRest = twoRest;
        for (int i = 3; i < 6; ++i)
            farRest[i] = twoRest[i] * 5e37f; // finite; edges ~5e37
        RigExecDeltaMushSettings corner;
        corner.smoothing = RigExecDeltaMushSmoothing::Simple;
        corner.frameTransport = RigExecDeltaMushFrameTransport::Corner;
        std::vector<GfVec3f> wideRest = twoRest;
        wideRest[3] = GfVec3f(3e38f, 0, 0);
        wideRest[4] = GfVec3f(-3e38f, 1, 0);
        wideRest[5] = GfVec3f(-3e38f, 0, 1);
        struct Case {
            const std::vector<GfVec3f> *rest;
            double step, distance, displacement;
            const RigExecDeltaMushSettings *settings;
        };
        for (const Case &c : {Case{&farRest, 0.5, 10, 1.0, &onlySmooth},
                              Case{&wideRest, 1.0, 0, 0.0, &corner},
                              Case{&twoRest, 0.5, 1, 1.0, &corner}}) {
            RigExecDeltaMushRestData<GfVec3f, GfVec3d> data;
            CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
                *c.rest, twoCounts, twoIndices, 1, c.step, false, c.distance,
                *c.settings, &data)));
            auto full = twoRest, masked = twoRest;
            std::vector<char> all(6, 1);
            CHECK(
                RigExecApplyDeltaMushWithRestData(&full, data, c.displacement));
            CHECK(RigExecApplyDeltaMushWithRestDataMasked(&masked, data,
                                                          c.displacement, all));
            CHECK(SameBytes(full, masked));
            CHECK(RigExecDeltaMushMaskPreservesVerdict(twoRest, data,
                                                       c.displacement));
        }
    }

    // A non-finite entering point keeps its position, and so does every
    // point its smoothing reaches; points beyond its reach are the clean
    // mesh's results.
    {
        RigExecDeltaMushRestData<GfVec3f, GfVec3d> data;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            rest, counts, indices, 3, 0.5, true, 0, RigExecDeltaMushSettings(),
            &data)));
        auto clean = posed, dirty = posed;
        dirty[0] = GfVec3f(std::numeric_limits<float>::quiet_NaN(), 0, 0);
        std::vector<char> kept;
        CHECK(RigExecApplyDeltaMushWithRestData(&clean, data, 1.0));
        CHECK(RigExecApplyDeltaMushWithRestData(&dirty, data, 1.0, &kept));
        CHECK(kept[0] && std::isnan(dirty[0][0]));
        size_t keptCount = 0;
        for (size_t i = 0; i < rest.size(); ++i) {
            if (kept[i]) {
                ++keptCount;
                if (i)
                    CHECK(std::memcmp(&dirty[i], &posed[i], sizeof(GfVec3f)) ==
                          0);
            }
        }
        CHECK(keptCount > 1 && keptCount < rest.size() / 4);
        CHECK(std::memcmp(&dirty.back(), &clean.back(), sizeof(GfVec3f)) == 0);
    }
}
// Triangle transport. The rest pose and a rigid motion of it come back as
// they entered. A quad with one nearly straight corner, beside a triangle:
// that corner's own triangle is a sliver, so its normal term is the larger
// triangle on the quad's diagonal, chosen on the reference points whatever
// surface carries the frames, and the vertex takes its edge from the
// triangle's corner, the first whose triangle still starts at its next
// vertex. The masked kernel gives the full one's bytes there too.
static void
CheckTriangleTransport()
{
    RigExecDeltaMushSettings settings;
    settings.frameTransport = RigExecDeltaMushFrameTransport::Triangle;
    const std::vector<GfVec3f> rest{{1, 0, 0},  {0, 1.2f, 0}, {-1, 0, 0},
                                    {0, -1, 0}, {0, 0, 1},    {0, 0, -1}};
    const std::vector<int> counts(8, 3),
        indices{0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4,
                1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3, 5};
    auto saved = rest;
    CHECK(RigExecApplyDeltaMush(&saved, rest, counts, indices, 3, 0.5, true, 0,
                                1, settings));
    CHECK(Near(saved, rest));
    GfMatrix4d matrix(1);
    matrix.SetRotate(GfRotation(GfVec3d(1, 2, 3), 37));
    matrix.SetTranslateOnly(GfVec3d(4, 2, -3));
    auto rigid = rest;
    for (auto &p : rigid)
        p = GfVec3f(matrix.Transform(GfVec3d(p)));
    const auto expected = rigid;
    CHECK(RigExecApplyDeltaMush(&rigid, rest, counts, indices, 3, 0.5, true, 0,
                                1, settings));
    CHECK(Near(rigid, expected));
    auto posed = rest;
    posed[4] += GfVec3f(0.7f, 0, 0.2f);
    auto vertex = posed, triangle = posed;
    CHECK(RigExecApplyDeltaMush(&vertex, rest, counts, indices, 3));
    CHECK(RigExecApplyDeltaMush(&triangle, rest, counts, indices, 3, 0.5, true,
                                0, 1, settings));
    CHECK(!Near(triangle, posed, 0.01));
    CHECK(!Near(triangle, vertex));

    const std::vector<GfVec3f> flat{
        {0, 0, 0}, {1, -0.1f, 0}, {2, 0, 0}, {1.2f, 2, 0}, {1, -1, 0}};
    const std::vector<int> flatCounts{4, 3}, flatIndices{0, 1, 2, 3, 1, 0, 4};
    auto bumpy = flat;
    for (size_t i = 0; i < bumpy.size(); ++i)
        bumpy[i][2] = 0.2f * std::sin(1.3f * float(i));
    RigExecTransportRestData<GfVec3f, GfVec3d> transport;
    CHECK((RigExecBuildTriangleTransportRestData<GfVec3f, GfVec3d>(
        flat, bumpy, flatCounts, flatIndices, &transport)));
    const std::vector<std::array<int, 2>> triangles{
        {1, 3}, {3, 0}, {3, 1}, {0, 2}, {0, 4}, {4, 1}, {1, 0}};
    CHECK(transport.cornerTriangles == triangles);
    CHECK(transport.neighbor == std::vector<int>({1, 0, 3, 0, 1}));
    CHECK(transport.Covers(flat.size(), flatIndices.size()));
    CHECK(!transport.Covers(flat.size(), flatIndices.size() + 1));
    const GfVec3d corner(bumpy[1]);
    const GfVec3d normal =
        GfCross(GfVec3d(bumpy[3]) - corner, GfVec3d(bumpy[0]) - corner) +
        GfCross(GfVec3d(bumpy[0]) - corner, GfVec3d(bumpy[4]) - corner);
    CHECK((transport.restNormals[1] - normal).GetLength() < 1e-6);
    for (size_t i = 0; i < flat.size(); ++i)
        CHECK(transport.restOk[i]);
    CHECK(!(RigExecBuildTriangleTransportRestData<GfVec3f, GfVec3d>(
        rest, bumpy, flatCounts, flatIndices, &transport)));

    RigExecDeltaMushRestData<GfVec3f, GfVec3d> restData;
    CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
        bumpy, flatCounts, flatIndices, 2, 0.5, false, 0, settings,
        &restData)));
    CHECK(restData.transport.cornerTriangles == triangles);
    auto full = bumpy;
    for (size_t i = 0; i < full.size(); ++i)
        full[i] += GfVec3f(0.05f * float(i), 0, 0.1f * std::cos(float(i)));
    auto masked = full;
    CHECK(RigExecApplyDeltaMushWithRestData(&full, restData, 1.0));
    CHECK(RigExecApplyDeltaMushWithRestDataMasked(
        &masked, restData, 1.0, std::vector<char>(bumpy.size(), 1)));
    CHECK(SameBytes(full, masked));
}

// Inward and outward constraints. Maya's recorded results come back on a
// skewed grid whose sliver corners take the diagonal triangle. On it, one
// smoothing step under full constraints leaves every vertex in the tangent
// plane of the points it read, half constraints keep half the free step's
// height, and each constraint holds only the steps on its side of the
// surface. A leftHanded twin, the same mesh mirrored, gives the mirrored
// points; taken for rightHanded, its inward share would hold what rises. The
// masked kernel gives the full one's bytes, with and without its memo, and
// a vertex group reads every point. The steps are held the same under every
// frame transport and with none, so a mush that only smooths gives the same
// points whatever its transport. Constraints outside [0, 1], or nonzero
// under a smoothing they are not defined for, are refused.
static void
CheckConstraints()
{
    const DeltaMushConstraintReference reference =
        DeltaMushConstraintFixtures();
    RigExecDeltaMushSettings settings;
    settings.frameTransport = RigExecDeltaMushFrameTransport::Triangle;
    auto unheld = reference.input;
    CHECK(RigExecApplyDeltaMush(&unheld, reference.rest, reference.counts,
                                reference.indices, 10, 0.45, true, 0, 1,
                                settings));
    for (const auto &c : reference.cases) {
        settings.inwardConstraint = c.inward;
        settings.outwardConstraint = c.outward;
        auto points = reference.input;
        CHECK(RigExecApplyDeltaMush(&points, reference.rest, reference.counts,
                                    reference.indices, 10, 0.45, true, 0, 1,
                                    settings));
        CHECK(Near(points, c.expected, 2e-5));
        CHECK(!Near(points, unheld, 0.01));
    }

    settings.inwardConstraint = 0.5f;
    settings.outwardConstraint = 0.25f;
    RigExecDeltaMushRestData<GfVec3f, GfVec3d> data;
    CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
        reference.rest, reference.counts, reference.indices, 3, 0.45, false, 0,
        settings, &data)));
    CHECK(data.constraintTriangles.empty());
    CHECK(data.ConstraintTriangles().size() == reference.indices.size());
    const std::vector<GfVec3f> &posed = reference.input;
    std::vector<GfVec3d> normals(posed.size(), GfVec3d(0));
    for (size_t c = 0; c < reference.indices.size(); ++c) {
        const GfVec3d origin(posed[reference.indices[c]]);
        normals[reference.indices[c]] +=
            GfCross(GfVec3d(posed[data.ConstraintTriangles()[c][0]]) - origin,
                    GfVec3d(posed[data.ConstraintTriangles()[c][1]]) - origin);
    }
    const auto step = [&](float inward, float outward) {
        RigExecDeltaMushSettings s = settings;
        s.onlySmooth = true;
        s.inwardConstraint = inward;
        s.outwardConstraint = outward;
        auto points = posed;
        CHECK((RigExecApplyDeltaMushKernel<GfVec3f, GfVec3d>(
            &points, reference.rest, reference.counts, reference.indices, 1,
            0.45, false, 0, 1, s)));
        return points;
    };
    const auto free = step(0, 0), held = step(1, 1), half = step(0.5f, 0.5f),
               inward = step(1, 0), outward = step(0, 1);
    bool below = false, above = false;
    for (size_t i = 0; i < posed.size(); ++i) {
        const GfVec3d normal = normals[i].GetNormalized();
        const auto height = [&](const std::vector<GfVec3f> &points) {
            return GfDot(GfVec3d(points[i]) - GfVec3d(posed[i]), normal);
        };
        const double h = height(free);
        below = below || h < -0.01;
        above = above || h > 0.01;
        CHECK(std::abs(height(held)) < 1e-5);
        CHECK(std::abs(height(half) - 0.5 * h) < 1e-5);
        CHECK((GfVec3d(held[i]) - (GfVec3d(free[i]) - h * normal)).GetLength() <
              1e-5);
        CHECK((inward[i] - (h < 0 ? held : free)[i]).GetLength() < 1e-5);
        CHECK((outward[i] - (h < 0 ? free : held)[i]).GetLength() < 1e-5);
    }
    CHECK(below && above);

    const auto mirrored = [](std::vector<GfVec3f> points) {
        for (GfVec3f &p : points)
            p[0] = -p[0];
        return points;
    };
    const auto mushed = [&](std::vector<GfVec3f> points,
                            const std::vector<GfVec3f> &rest, bool leftHanded) {
        RigExecDeltaMushSettings s = settings;
        s.leftHanded = leftHanded;
        CHECK((RigExecApplyDeltaMushKernel<GfVec3f, GfVec3d>(
            &points, rest, reference.counts, reference.indices, 10, 0.45, true,
            0, 1, s)));
        return points;
    };
    const auto right = mushed(reference.input, reference.rest, false);
    CHECK(SameBytes(mirrored(mushed(mirrored(reference.input),
                                    mirrored(reference.rest), true)),
                    right));
    CHECK(!Near(mirrored(mushed(mirrored(reference.input),
                                mirrored(reference.rest), false)),
                right, 0.01));

    auto full = reference.input, masked = full, again = full;
    std::vector<char> active(full.size(), 0);
    active[40] = active[3] = 1;
    RigExecDeltaMushMaskMemo<GfVec3f> memo;
    CHECK(RigExecApplyDeltaMushWithRestData(&full, data, 1.0));
    CHECK(RigExecApplyDeltaMushWithRestDataMasked(&masked, data, 1.0, active,
                                                  nullptr, &memo));
    CHECK(RigExecApplyDeltaMushWithRestDataMasked(&again, data, 1.0, active,
                                                  nullptr, &memo));
    for (size_t i = 0; i < full.size(); ++i) {
        const GfVec3f &expected = active[i] ? full[i] : reference.input[i];
        CHECK(std::memcmp(&masked[i], &expected, sizeof(GfVec3f)) == 0);
        CHECK(std::memcmp(&again[i], &expected, sizeof(GfVec3f)) == 0);
    }
    std::vector<int> reads;
    CHECK(RigExecDeltaMushGroupReads(data, 40, 41, &reads));
    CHECK(reads.size() == full.size());

    const auto builds = [&](RigExecDeltaMushSettings s, double distance = 0) {
        RigExecDeltaMushRestData<GfVec3f, GfVec3d> built;
        return RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            reference.rest, reference.counts, reference.indices, 3, 0.45, true,
            RigExecToReal(distance), s, &built);
    };
    CHECK(builds(settings));
    CHECK(!builds(settings, 1));
    auto refused = settings;
    refused.smoothing = RigExecDeltaMushSmoothing::Simple;
    CHECK(builds(refused, 1));
    refused.smoothing = RigExecDeltaMushSmoothing::LengthWeighted;
    CHECK(!builds(refused));
    const auto triangles = data.ConstraintTriangles();
    auto smoothed = reference.input;
    settings.onlySmooth = true;
    CHECK((RigExecApplyDeltaMushKernel<GfVec3f, GfVec3d>(
        &smoothed, reference.rest, reference.counts, reference.indices, 3, 0.45,
        false, 0, 1, settings)));
    for (auto transport : {RigExecDeltaMushFrameTransport::Vertex,
                           RigExecDeltaMushFrameTransport::Corner}) {
        auto other = settings;
        other.frameTransport = transport;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            reference.rest, reference.counts, reference.indices, 3, 0.45, false,
            0, other, &data)));
        CHECK(data.constraintTriangles == triangles);
        auto points = reference.input;
        CHECK(RigExecApplyDeltaMushWithRestData(&points, data, 1.0));
        CHECK(SameBytes(points, smoothed));
        other.onlySmooth = false;
        auto free = other;
        free.inwardConstraint = free.outwardConstraint = 0;
        auto held = reference.input, loose = held, part = held;
        CHECK((RigExecBuildDeltaMushRestData<GfVec3f, GfVec3d>(
            reference.rest, reference.counts, reference.indices, 3, 0.45, false,
            0, other, &data)));
        CHECK(data.transport.cornerTriangles.empty());
        CHECK(RigExecApplyDeltaMushWithRestData(&held, data, 1.0));
        CHECK(RigExecApplyDeltaMush(&loose, reference.rest, reference.counts,
                                    reference.indices, 3, 0.45, false, 0, 1,
                                    free));
        CHECK(!Near(held, loose, 0.01));
        CHECK(
            RigExecApplyDeltaMushWithRestDataMasked(&part, data, 1.0, active));
        for (size_t i = 0; i < held.size(); ++i) {
            const GfVec3f &expected = active[i] ? held[i] : reference.input[i];
            CHECK(std::memcmp(&part[i], &expected, sizeof(GfVec3f)) == 0);
        }
    }
    settings.onlySmooth = false;
    for (float value : {-0.25f, 1.5f, std::nanf("")}) {
        refused = settings;
        refused.outwardConstraint = value;
        CHECK(!builds(refused));
    }
}

int
main(int argc, char **argv)
{
    try {
        CHECK(argc == 2);
        PlugRegistry::GetInstance().RegisterPlugins(argv[1]);
        CheckReferenceFixtures();
        CheckMaskedMatchesFull();
        CheckTriangleTransport();
        CheckConstraints();
        CheckFloatEnvironment();
        std::vector<GfVec3f> rest{{1, 0, 0},  {0, 1.2f, 0}, {-1, 0, 0},
                                  {0, -1, 0}, {0, 0, 1},    {0, 0, -1}};
        std::vector<int> counts(8, 3),
            indices{0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4,
                    1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3, 5};
        auto saved = rest;
        CHECK(RigExecApplyDeltaMush(&saved, rest, counts, indices));
        CHECK(Near(saved, rest));
        GfMatrix4d matrix(1);
        matrix.SetRotate(GfRotation(GfVec3d(0, 0, 1), 37));
        matrix.SetTranslateOnly(GfVec3d(4, 2, -3));
        auto rigid = rest;
        for (auto &p : rigid)
            p = GfVec3f(matrix.Transform(GfVec3d(p)));
        auto expected = rigid;
        CHECK(RigExecApplyDeltaMush(&rigid, rest, counts, indices, 3));
        CHECK(Near(rigid, expected));
        auto posed = rest;
        posed[4] += GfVec3f(0.7f, 0, 0.2f);
        auto full = posed;
        CHECK(RigExecApplyDeltaMush(&full, rest, counts, indices, 3));
        CHECK(!Near(full, posed, 0.01));
        auto zero = posed;
        CHECK(RigExecApplyDeltaMush(&zero, rest, counts, indices, 0));
        CHECK(zero == posed);
        auto invalid = posed;
        auto bad = indices;
        bad.back() = 100;
        CHECK(!RigExecApplyDeltaMush(&invalid, rest, counts, bad));
        CHECK(invalid == posed);
        CHECK(!RigExecApplyDeltaMush(&invalid, rest, counts, indices, -1));
        CHECK(invalid == posed);
        CHECK(!RigExecApplyDeltaMush(&invalid, {}, counts, indices));
        CHECK(invalid == posed);
        // An open quad has only border vertices, all of which must remain exact.
        std::vector<GfVec3f> quad{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
            bent = quad;
        bent[2][2] = 1;
        auto pinned = bent;
        CHECK(RigExecApplyDeltaMush(&pinned, quad, {4}, {0, 1, 2, 3}));
        CHECK(pinned == bent);
        // Author a native operator and exercise runtime edits and serialization.
        auto stage = UsdStage::CreateInMemory();
        auto rig = RigExecRigBuilder::Create(stage, SdfPath("/Rig"));
        auto mesh = UsdGeomMesh::Define(stage, SdfPath("/Rig/Body"));
        mesh.CreatePointsAttr().Set(VtVec3fArray(posed.begin(), posed.end()));
        mesh.CreateFaceVertexCountsAttr().Set(
            VtIntArray(counts.begin(), counts.end()));
        mesh.CreateFaceVertexIndicesAttr().Set(
            VtIntArray(indices.begin(), indices.end()));
        auto mush = rig.NewMoverChain("deform", mesh.GetPointsAttr().GetPath())
                        .AddDeltaMushMover("mush");
        mush.SetRestPoints(rest);
        mush.SetIterations(3);
        RigExecRigEvaluator evaluator(stage, SdfPath("/Rig"));
        std::vector<std::string> diagnostics;
        CHECK(evaluator.Compile(&diagnostics));
        if (!evaluator.IsBakeable(&diagnostics)) {
            for (const auto &d : diagnostics)
                std::cerr << d << '\n';
            CHECK(false);
        }
        auto evaluate = [&]() {
            auto p = evaluator.Evaluate(UsdTimeCode::Default());
            CHECK(p.valid);
            CHECK(p.comparisonMismatches == 0);
            CHECK(p.referenceMismatches == 0);
            CHECK(evaluator.GetBakedProgram() != nullptr);
            auto v = ReadFrame(p)
                         .movedProperties.at(mesh.GetPointsAttr().GetPath())
                         .Get<VtVec3fArray>();
            return std::vector<GfVec3f>(v.begin(), v.end());
        };
        CHECK(Near(evaluate(), full));
        mush.SetDefaultWeight(0.5f);
        auto halfway = posed;
        for (size_t i = 0; i < posed.size(); ++i)
            halfway[i] = (posed[i] + full[i]) * 0.5f;
        CHECK(Near(evaluate(), halfway));
        mush.SetDefaultWeight(0);
        CHECK(Near(evaluate(), posed));
        mush.SetDefaultWeight(1);
        mush.SetIterations(0);
        CHECK(Near(evaluate(), posed));
        mush.SetIterations(3);
        CHECK(Near(evaluate(), full));
        auto weight = rig.AddStaticWeight(
            "mask", mesh.GetPointsAttr().GetPath(), {0, 1, 0.5f, 1, 0, 1});
        mush.SetWeightObject(weight.GetPath());
        auto masked = posed;
        const float mask[6] = {0, 1, 0.5f, 1, 0, 1};
        for (size_t i = 0; i < posed.size(); ++i)
            masked[i] = posed[i] + mask[i] * (full[i] - posed[i]);
        CHECK(Near(evaluate(), masked));
        mush.GetPrim()
            .GetRelationship(TfToken("rigExec:weightObject"))
            .ClearTargets(true);
        mush.SetDistanceWeight(1);
        auto weighted = posed;
        CHECK(RigExecApplyDeltaMush(&weighted, rest, counts, indices, 3, 0.5,
                                    true, 1));
        CHECK(Near(evaluate(), weighted));
        CHECK(!Near(weighted, full));
        mush.SetDistanceWeight(0);
        mush.SetDisplacement(0);
        auto smooth = posed;
        CHECK(RigExecApplyDeltaMush(&smooth, rest, counts, indices, 3, 0.5,
                                    true, 0, 0));
        CHECK(Near(evaluate(), smooth));
        std::string text;
        stage->GetRootLayer()->ExportToString(&text);
        auto layer = SdfLayer::CreateAnonymous("roundtrip.usda");
        CHECK(layer->ImportFromString(text));
        auto reopened = UsdStage::Open(layer);
        RigExecRigEvaluator e2(reopened, SdfPath("/Rig"));
        e2.cpuReference = true;
        CHECK(e2.Compile(&diagnostics));
        auto p = e2.Evaluate(UsdTimeCode::Default());
        CHECK(p.valid);
        CHECK(p.referenceMismatches == 0);
        CHECK(p.referenceAgreements == 1);
        auto value = ReadFrame(p)
                         .movedProperties.at(mesh.GetPointsAttr().GetPath())
                         .Get<VtVec3fArray>();
        CHECK(Near({value.begin(), value.end()}, smooth));
        // Binary playback must run the shared kernel, take every parameter from
        // its inputs and publish bitwise-identical points, including revisiting
        // earlier frames: baked at the first frame, played through its inputs.
        auto binaryParity = [&](const std::vector<double> &frames) {
            RigExecBakeOpts options;
            options.time = frames.front();
            RigExecBakeResult result;
            std::string error;
            CHECK(RigExecBakeToBinary(evaluator, options, &result, &error));
            CHECK(!result.bytes.empty());
            RigExecTestPlayer reader;
            if (!reader.Open(result.bytes, stage, &error))
                throw std::runtime_error(error);
            auto playback = frames;
            playback.insert(playback.end(), frames.rbegin(), frames.rend());
            for (double frame : playback) {
                auto expectedPose = evaluator.Evaluate(UsdTimeCode(frame));
                CHECK(expectedPose.valid);
                CHECK(expectedPose.comparisonMismatches == 0);
                if (!reader.Play(frame, &error))
                    throw std::runtime_error(error);
                bool found = false;
                for (const auto &actual : reader->GetPoints()) {
                    if (actual.path !=
                        mesh.GetPointsAttr().GetPath().GetString())
                        continue;
                    found = true;
                    auto expected =
                        ReadFrame(expectedPose)
                            .movedProperties.at(mesh.GetPointsAttr().GetPath())
                            .Get<VtVec3fArray>();
                    CHECK(actual.points.size() == expected.size());
                    for (size_t i = 0; i < expected.size(); ++i)
                        CHECK(std::memcmp(actual.points[i].data(),
                                          expected[i].data(),
                                          3 * sizeof(float)) == 0);
                }
                CHECK(found);
            }
        };
        const auto prim = mush.GetPrim();
        auto sample = [&](const char *name, auto value, int frame) {
            CHECK(prim.GetAttribute(TfToken(name))
                      .Set(value, UsdTimeCode(frame)));
        };
        // Every setting differs from its fallback in at least one frame.
        sample("inputs:iterations", 3, 1);
        sample("inputs:iterations", 0, 2);
        sample("inputs:iterations", 4, 3);
        sample("inputs:step", 0.3f, 1);
        sample("inputs:step", 0.7f, 3);
        sample("inputs:distanceWeight", 1.0f, 1);
        sample("inputs:distanceWeight", 2.0f, 3);
        sample("inputs:displacement", 0.7f, 1);
        sample("inputs:displacement", 0.0f, 3);
        sample("inputs:defaultWeight", 0.35f, 1);
        sample("inputs:defaultWeight", 1.0f, 3);
        sample("inputs:enabled", true, 1);
        sample("inputs:enabled", false, 4);
        sample("inputs:enabled", true, 5);
        binaryParity({1, 2, 3, 4, 5});
        auto driver =
            stage->GetPrimAtPath(SdfPath("/Rig"))
                .CreateAttribute(TfToken("mushStep"), SdfValueTypeNames->Float);
        driver.Set(0.2f, UsdTimeCode(1));
        driver.Set(0.7f, UsdTimeCode(3));
        prim.GetAttribute(TfToken("inputs:step"))
            .SetConnections({driver.GetPath()});
        mush.SetWeightObject(weight.GetPath());
        binaryParity({1, 2, 3, 4, 5});
        // Open border pinning and changing topology use the same serialized reads.
        mesh.GetPointsAttr().Set(VtVec3fArray(bent.begin(), bent.end()));
        mesh.GetFaceVertexCountsAttr().Set(VtIntArray{4});
        mesh.GetFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        mush.SetRestPoints(quad);
        prim.GetRelationship(TfToken("rigExec:weightObject"))
            .ClearTargets(true);
        sample("inputs:pinBorders", true, 1);
        sample("inputs:pinBorders", false, 3);
        binaryParity({1, 2, 3, 4, 5});
        // Empty rest array exercises the authored-base fallback in both hosts.
        mush.SetRestPoints({});
        binaryParity({1, 3});
        // An invalid parameter stops its frame in both hosts, which recover
        // at the next valid frame.
        sample("inputs:iterations", -1, 6);
        {
            RigExecBakeOpts options;
            options.time = 5;
            RigExecBakeResult result;
            std::string error;
            CHECK(RigExecBakeToBinary(evaluator, options, &result, &error));
            RigExecTestPlayer reader;
            if (!reader.Open(result.bytes, stage, &error))
                throw std::runtime_error(error);
            CHECK(!evaluator.Evaluate(UsdTimeCode(6)).valid);
            CHECK(!reader.Play(6, &error) && !error.empty());
            CHECK(evaluator.Evaluate(UsdTimeCode(5)).valid);
            CHECK(reader.Play(5, &error));
        }
        {
            // A baked input frame contains only the rest pose. Avar inputs set
            // on the binary must rerun skin -> deltaMush, not replay captured
            // deformed points.
            auto liveStage = UsdStage::CreateInMemory();
            auto builder =
                RigExecRigBuilder::Create(liveStage, SdfPath("/Rig"));
            auto body = UsdGeomMesh::Define(liveStage, SdfPath("/Rig/Body"));
            body.CreatePointsAttr().Set(VtVec3fArray(rest.begin(), rest.end()));
            body.CreateFaceVertexCountsAttr().Set(
                VtIntArray(counts.begin(), counts.end()));
            body.CreateFaceVertexIndicesAttr().Set(
                VtIntArray(indices.begin(), indices.end()));
            auto anchor = builder.AddControl("Anchor", GfMatrix4d(1));
            auto tip = builder.AddControl("Tip", GfMatrix4d(1));
            auto chain =
                builder.NewMoverChain("Deform", body.GetPointsAttr().GetPath());
            auto detail = chain.AddDeltaMushMover("Detail");
            detail.SetRestPoints(rest);
            detail.SetIterations(3);
            auto skin =
                chain.AddSkinMover("Skin", {anchor.GetPath(), tip.GetPath()});
            skin.SetJointInfluences({0, 0, 0, 0, 1, 0}, {1, 1, 1, 1, 1, 1}, 1);
            RigExecRigEvaluator live(liveStage, SdfPath("/Rig"));
            RigExecBakeOpts options;
            options.time = 1;
            RigExecBakeResult result;
            std::string error;
            CHECK(RigExecBakeToBinary(live, options, &result, &error));
            auto reader = RigExecRuntimeReader::Open(
                result.bytes.data(), result.bytes.size(), &error);
            if (!reader)
                throw std::runtime_error(error);
            for (double translation : {0.0, 0.7, -0.4, 0.0}) {
                tip.SetAvarTranslation(translation, 0, 0);
                CHECK(reader->SetInput(tip.GetPath()
                                           .AppendProperty(TfToken("avars:tx"))
                                           .GetString(),
                                       translation, &error));
                auto pose = live.Evaluate(UsdTimeCode(1));
                CHECK(pose.valid);
                CHECK(pose.comparisonMismatches == 0);
                if (!reader->Execute(&error))
                    throw std::runtime_error(error);
                auto points =
                    ReadFrame(pose)
                        .movedProperties.at(body.GetPointsAttr().GetPath())
                        .Get<VtVec3fArray>();
                auto input = rest;
                input[4][0] += float(translation);
                auto corrected = input;
                CHECK(RigExecApplyDeltaMush(&corrected, rest, counts, indices,
                                            3));
                CHECK(Near({points.begin(), points.end()}, corrected));
                if (translation != 0)
                    CHECK(!Near(corrected, input));
                bool found = false;
                for (const auto &actual : reader->GetPoints()) {
                    if (actual.path != "/Rig/Body.points")
                        continue;
                    found = true;
                    CHECK(actual.points.size() == points.size());
                    for (size_t i = 0; i < points.size(); ++i)
                        CHECK(std::memcmp(actual.points[i].data(),
                                          points[i].data(),
                                          3 * sizeof(float)) == 0);
                }
                CHECK(found);
            }
        }
        std::cout
            << "DeltaMush: shared kernel, USD and binary parity, animated "
               "parameters, masks, borders, invalid inputs and reload passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
