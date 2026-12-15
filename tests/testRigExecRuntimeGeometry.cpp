// rigExecRuntime geometry outputs: native program vs runtime
// over every baking fixture, comparing published chain points bit for
// bit. Each stage is baked at one time and the binary is played through
// its inputs: the input sampler hands it the stage's animated inputs at
// each frame, and a drag is an input set to an authored value, held to the
// evaluator with the same value authored in the session layer.
#include "rigExecExampleSample.h"
#include "rigExecBake/bake.h"
#include "rigExecBake/staticReport.h"
#include "rigExec/api/bakedProgram.h"
#include "rigExec/api/frozenContext.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExecBinary/format.h"
#include "rigExecRuntime/runtime.h"
#include "rigExecRuntime/store.h"
#include "rigExecRuntime/stageArrayInputs.h"
#include "rigExecSampler/inputSampler.h"
#include "rigExecExampleFixtures.h"
#include "rigExecFrozenParity.h"

#include "pxr/base/gf/math.h"
#include "pxr/base/gf/quatf.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/gf/vec3i.h"
#include "pxr/base/plug/registry.h"
#include "pxr/base/tf/getenv.h"
#include "pxr/base/tf/setenv.h"
#include "pxr/base/work/dispatcher.h"
#include "pxr/base/work/withScopedParallelism.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/primRange.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usdGeom/xform.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <set>

using namespace rigExec;
PXR_NAMESPACE_USING_DIRECTIVE

static int failures = 0;
static int comparedFixtures = 0;
static int comparedFrames = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

#include "rigExecFileEdit.h"
#include "rigExecRuntimeDrive.h"
#include "rigExecFrameRead.h"

using rigExecTest::ReadFrame;
#include "fixtures/lattice/latticeReferenceCases.h"
#include "fixtures/surfaceSnap/nearestReferenceCases.h"

// The C runtime's environment, defined below: the runtime reads its knobs
// with std::getenv, which TfSetenv does not reach on Windows.
static std::string _GetEnv(const char *name);
static void _SetEnv(const char *name, const std::string &value);

static SdfPath
_FindRig(const UsdStageRefPtr &stage)
{
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == TfToken("RigExecRoot")) {
            return prim.GetPath();
        }
    }
    return SdfPath();
}

static std::vector<double>
_ParseFrames(const std::string &text)
{
    std::vector<double> frames;
    size_t begin = 0;
    while (begin <= text.size()) {
        const size_t end = text.find(",", begin);
        const std::string piece = text.substr(
            begin, end == std::string::npos ? std::string::npos : end - begin);
        if (!piece.empty()) {
            frames.push_back(std::stod(piece));
        }
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return frames;
}

// One geometry revision step of a run: whether it is the join or fuse,
// its mover and its part (a group or chunk; 0 for a fuse).
using _RevisionStep = std::tuple<bool, std::string, int>;

// The revision steps the native program's last run ran.
static std::set<_RevisionStep>
_NativeRevisionSteps(const RigExecRigEvaluator &evaluator)
{
    std::set<_RevisionStep> steps;
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    if (!program) {
        return steps;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    for (size_t c = 0;
         c < B.opGraph->ops.size() && c < B.opExecution.ran.size(); ++c) {
        if (!B.opExecution.ran[c]) {
            continue;
        }
        const RigExecBakedStep &step = B.steps[B.opGraph->ops[c].originalIndex];
        if (step.kind == RigExecBakedStepKind::OpChainRange) {
            // Every group an op range step stores, by its revision.
            for (const RigExecBakedSlotRange &write : step.writes) {
                if (write.domain != RigExecBakedSlotDomain::RevisionOut)
                    continue;
                for (int slot = write.begin; slot < write.end; ++slot)
                    for (size_t r = 0; r < B.revisionChunkBase.size(); ++r) {
                        const int base = B.revisionChunkBase[r];
                        if (base >= 0 && slot >= base &&
                            slot - base < B.revisionChunkCount[r]) {
                            const auto &at = B.revisionIndex[r];
                            steps.emplace(false,
                                          B.chains[size_t(at.first)]
                                              .revisions[size_t(at.second)]
                                              .moverPath.GetString(),
                                          slot - base);
                        }
                    }
            }
        }
    }
    return steps;
}

// A revision's group step: the op range step that stores the group; false
// for any other step.
static bool
_GroupStep(const fb::RigExecWireFile &file, const fb::RigExecWireStep &step,
           int32_t *revision, int *part)
{
    const fb::RigExecWireDomainGeometry &geometry = *file.geometry;
    if (step.kind != fb::StepKind::OpChainRange)
        return false;
    for (const fb::SlotRange &write : step.writes) {
        if (write.domain() != fb::SlotDomain::RevisionOut ||
            write.end() != write.begin() + 1)
            continue;
        for (size_t r = 0; r < geometry.revisionChunkBase.size(); ++r) {
            const int32_t base = geometry.revisionChunkBase[r];
            if (base >= 0 && write.begin() >= uint32_t(base) &&
                write.begin() - uint32_t(base) <
                    uint32_t(geometry.revisionChunkCount[r])) {
                *revision = int32_t(r);
                *part = int(write.begin() - uint32_t(base));
                return true;
            }
        }
    }
    return false;
}

// Every (revision, group) \p step computes: its RevisionChunk's, or each
// group an op range step stores.
static std::vector<std::pair<int32_t, int>>
_GroupStepsOf(const fb::RigExecWireFile &file, const fb::RigExecWireStep &step)
{
    std::vector<std::pair<int32_t, int>> out;
    const fb::RigExecWireDomainGeometry &geometry = *file.geometry;
    if (step.kind != fb::StepKind::OpChainRange) {
        int32_t revision = 0;
        int part = 0;
        if (_GroupStep(file, step, &revision, &part))
            out.emplace_back(revision, part);
        return out;
    }
    for (const fb::SlotRange &write : step.writes) {
        if (write.domain() != fb::SlotDomain::RevisionOut)
            continue;
        for (uint32_t slot = write.begin(); slot < write.end(); ++slot)
            for (size_t r = 0; r < geometry.revisionChunkBase.size(); ++r) {
                const int32_t base = geometry.revisionChunkBase[r];
                if (base >= 0 && slot >= uint32_t(base) &&
                    slot - uint32_t(base) <
                        uint32_t(geometry.revisionChunkCount[r]))
                    out.emplace_back(int32_t(r), int(slot - uint32_t(base)));
            }
    }
    return out;
}

// The revision steps the runtime's last Execute ran.
static std::set<_RevisionStep>
_RuntimeRevisionSteps(const fb::RigExecWireFile &file,
                      const RigExecRuntimeReader &reader)
{
    std::set<_RevisionStep> steps;
    if (!file.geometry) {
        return steps;
    }
    const fb::RigExecWireDomainGeometry &geometry = *file.geometry;
    for (size_t s = 0; s < file.steps.size(); ++s) {
        const fb::RigExecWireStep &step = file.steps[s];
        if (step.kind == fb::StepKind::OpChainRange) {
            if (!reader.GetStepRanForTesting(s))
                continue;
            for (const fb::SlotRange &write : step.writes) {
                if (write.domain() != fb::SlotDomain::RevisionOut)
                    continue;
                for (uint32_t slot = write.begin(); slot < write.end(); ++slot)
                    for (size_t r = 0; r < geometry.revisionChunkBase.size();
                         ++r) {
                        const int32_t base = geometry.revisionChunkBase[r];
                        if (base < 0 || slot < uint32_t(base) ||
                            slot - uint32_t(base) >=
                                uint32_t(geometry.revisionChunkCount[r]))
                            continue;
                        const auto &at = geometry.revisionIndex[r];
                        steps.emplace(
                            false,
                            RigExecFormatPathText(
                                file, geometry.chains[size_t(at.first)]
                                          .revisions[size_t(at.second)]
                                          .moverPath),
                            int(slot - uint32_t(base)));
                    }
            }
            continue;
        }
        int32_t revision = step.object;
        int part = 0;
        if (!_GroupStep(file, step, &revision, &part) || revision < 0 ||
            size_t(revision) >= geometry.revisionIndex.size() ||
            !reader.GetStepRanForTesting(s)) {
            continue;
        }
        const auto &at = geometry.revisionIndex[size_t(revision)];
        steps.emplace(
            false,
            RigExecFormatPathText(file, geometry.chains[size_t(at.first)]
                                            .revisions[size_t(at.second)]
                                            .moverPath),
            part);
    }
    return steps;
}

// Bakes \p stage at the first of \p frames and plays the file through the
// input sampler beside a fresh baked evaluator, frame by frame: the moved
// points, ordered diagnostics and actual operation counts,
// bit for bit. A `static` stage holds an animated source in static data
// at the bake time, so it plays that time alone. \p played, when given,
// receives each frame's points. With \p exportRoles the evaluator builds
// in the bake's role mode, so its program is the one the file holds, and
// after the first frame each frame's geometry revision steps (group steps,
// chunks, joins and fuses) are the runtime's.
static void
_TestStage(const std::string &name, const UsdStageRefPtr &stage,
           const std::vector<double> &frames,
           std::vector<std::vector<RigExecRuntimePoints>> *played = nullptr,
           bool staticClass = false, bool exportRoles = false,
           const std::vector<double> &stops = {})
{
    const SdfPath rigPath = _FindRig(stage);
    CHECK(!rigPath.IsEmpty() && !frames.empty());
    if (rigPath.IsEmpty() || frames.empty()) {
        std::printf("%s: FAILED (no rig or no frames)\n", name.c_str());
        return;
    }
    const std::vector<double> times =
        staticClass ? std::vector<double>{frames.front()} : frames;
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator baker(stage, rigPath);
        if (!RigExecTestBakeAt(baker, frames.front(), &bytes, &error)) {
            std::printf("%s: FAILED (bake: %s)\n", name.c_str(), error.c_str());
            CHECK(false);
            return;
        }
    }
    RigExecTestPlayer player;
    if (!player.Open(bytes, stage, &error)) {
        std::printf("%s: FAILED (open: %s)\n", name.c_str(), error.c_str());
        CHECK(false);
        return;
    }
    // A fresh evaluator beside a fresh reader: both start at the bake
    // time's generation, the compile notices in it, with the same history.
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::unique_ptr<fb::RigExecWireFile> file;
    if (exportRoles) {
        evaluator.SetBakedRoleMode(RigExecBakedRoleMode::Export);
        file = RigExecTestUnpack(bytes);
        CHECK(file != nullptr);
    }

    bool failed = false;
    int compared = 0;
    for (double frame : times) {
        const RigExecRigPose pose = evaluator.Evaluate(frame);
        // A frame an op fails stops native and runtime with the same error.
        if (std::find(stops.begin(), stops.end(), frame) != stops.end()) {
            const bool played = player.Play(frame, &error);
            const bool same = !pose.valid && !played &&
                              !pose.diagnostics.empty() &&
                              pose.diagnostics.front() == error;
            if (!same) {
                std::printf("%s frame %g: expected one error, native %s, "
                            "runtime %s\n",
                            name.c_str(), frame,
                            pose.diagnostics.empty()
                                ? "none"
                                : pose.diagnostics.front().c_str(),
                            played ? "played" : error.c_str());
            }
            CHECK(same);
            failed = failed || !same;
            continue;
        }
        if (!pose.valid) {
            CHECK(false);
            failed = true;
            break;
        }
        if (!player.Play(frame, &error)) {
            std::printf("execute diagnostic at %s frame %.17g: %s\n",
                        name.c_str(), frame, error.c_str());
            CHECK(false);
            failed = true;
            break;
        }
        const RigExecRuntimeReader *reader = &player.Reader();

        // Points: path plus bitwise points per moved property, both sides
        // in path order.
        const std::vector<RigExecRuntimePoints> &readerPoints =
            reader->GetPoints();
        std::vector<const RigExecRuntimePoints *> points;
        points.reserve(readerPoints.size());
        for (const RigExecRuntimePoints &moved : readerPoints) {
            points.push_back(&moved);
        }
        std::sort(
            points.begin(), points.end(),
            [](const RigExecRuntimePoints *a, const RigExecRuntimePoints *b) {
                return a->path < b->path;
            });
        std::vector<std::pair<std::string, VtValue>> wantPoints;
        wantPoints.reserve(ReadFrame(pose).movedProperties.size());
        for (const auto &entry : ReadFrame(pose).movedProperties) {
            if (!entry.second.IsHolding<VtVec3fArray>()) {
                continue;
            }
            wantPoints.push_back({entry.first.GetString(), entry.second});
        }
        std::sort(wantPoints.begin(), wantPoints.end(),
                  [](const std::pair<std::string, VtValue> &a,
                     const std::pair<std::string, VtValue> &b) {
                      return a.first < b.first;
                  });
        if (points.size() != wantPoints.size()) {
            std::printf("%s frame %.17g: %zu moved properties vs %zu\n",
                        name.c_str(), frame, points.size(), wantPoints.size());
            for (const auto *moved : points) {
                std::printf("  got:  %s (%zu points)\n", moved->path.c_str(),
                            moved->points.size());
            }
            for (const auto &entry : wantPoints) {
                std::printf("  want: %s\n", entry.first.c_str());
            }
            CHECK(false);
            failed = true;
            continue;
        }
        for (size_t at = 0; at < wantPoints.size(); ++at) {
            const std::string &path = wantPoints[at].first;
            if (points[at]->path != path) {
                std::printf("%s frame %.17g: moved property %zu is %s, "
                            "expected %s\n",
                            name.c_str(), frame, at, points[at]->path.c_str(),
                            path.c_str());
                CHECK(false);
                failed = true;
                break;
            }
            const VtVec3fArray &want =
                wantPoints[at].second.UncheckedGet<VtVec3fArray>();
            const std::vector<RrVec3f> &got = points[at]->points.Vector();
            if (got.size() != want.size() ||
                (want.size() > 0 &&
                 std::memcmp(got.data(), want.cdata(),
                             want.size() * sizeof(GfVec3f)) != 0)) {
                size_t firstDiff = 0;
                while (firstDiff < got.size() && firstDiff < want.size() &&
                       std::memcmp(&got[firstDiff], &want[firstDiff],
                                   sizeof(GfVec3f)) == 0) {
                    ++firstDiff;
                }
                std::printf("%s frame %.17g: %s points differ "
                            "(%zu vs %zu, first at %zu)\n",
                            name.c_str(), frame, path.c_str(), got.size(),
                            want.size(), firstDiff);
                if (firstDiff < got.size() && firstDiff < want.size()) {
                    std::printf("  got:  %.9g %.9g %.9g\n  want: %.9g "
                                "%.9g %.9g\n",
                                got[firstDiff][0], got[firstDiff][1],
                                got[firstDiff][2], want[firstDiff][0],
                                want[firstDiff][1], want[firstDiff][2]);
                }
                CHECK(false);
                failed = true;
                break;
            }
        }

        // Ordered semantic diagnostics remain part of the native/runtime check.
        const auto &diagnostics = reader->GetDiagnostics();
        const auto &wantDiags = pose.diagnostics;
        if (diagnostics != wantDiags) {
            std::printf("%s frame %.17g: diagnostics differ "
                        "(%zu vs %zu)\n",
                        name.c_str(), frame, diagnostics.size(),
                        wantDiags.size());
            const size_t common =
                std::min(diagnostics.size(), wantDiags.size());
            for (size_t i = 0; i < common; ++i) {
                if (diagnostics[i] != wantDiags[i]) {
                    std::printf("  got:  %s\n  want: %s\n",
                                diagnostics[i].c_str(), wantDiags[i].c_str());
                    break;
                }
            }
            if (diagnostics.size() > common) {
                std::printf("  extra got:  %s\n", diagnostics[common].c_str());
            }
            if (wantDiags.size() > common) {
                std::printf("  extra want: %s\n", wantDiags[common].c_str());
            }
            CHECK(false);
            failed = true;
        }

        if (file && compared > 0) {
            const std::set<_RevisionStep> native =
                _NativeRevisionSteps(evaluator);
            const std::set<_RevisionStep> runtime =
                _RuntimeRevisionSteps(*file, *reader);
            if (native != runtime) {
                std::printf("%s frame %.17g: %zu native revision step(s) "
                            "ran vs %zu in the runtime\n",
                            name.c_str(), frame, native.size(), runtime.size());
                CHECK(false);
                failed = true;
            }
        }

        // Accounting names actual shared operations and completion trace.
        const auto trace = reader->GetLastRunTraceForTesting();
        CHECK(reader->GetCounters().executedOpCount == trace.size());
        const std::set<int32_t> unique(trace.begin(), trace.end());
        CHECK(unique.size() == trace.size());
        if (played) {
            played->push_back(readerPoints);
        }
        ++compared;
    }

    if (failed) {
        std::printf("%s: FAILED\n", name.c_str());
    } else {
        ++comparedFixtures;
        comparedFrames += compared;
        std::printf("%s: compared %d frame(s) of a bake at %.17g%s (%zu "
                    "input(s), %zu sampled per frame)\n",
                    name.c_str(), compared, frames.front(),
                    staticClass ? ", static" : "", player->GetInputCount(),
                    player.Sampler().GetAnimatedCount());
    }
}

static void
_TestFixture(const std::string &name, const std::string &stagePath,
             const std::vector<double> &frames, bool staticClass = false)
{
    const UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        std::printf("%s: FAILED (no stage)\n", name.c_str());
        return;
    }
    _TestStage(name, stage, frames, nullptr, staticClass);
}

// A geometry-domain constraint whose sphere weight reads `preceding`: the
// revision's current-phase field is measured against the points entering
// it, with the sphere's height keyed so the field moves
// (testRigExecBinary's current-phase bake).
static UsdStageRefPtr
_CurrentPhaseStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim mesh =
        stage->DefinePrim(SdfPath("/Asset/Geom/M"), TfToken("Points"));
    mesh.CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(
            VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(0, 4, 0), GfVec3f(0, 8, 0)});
    const UsdGeomXform source =
        UsdGeomXform::Define(stage, SdfPath("/Asset/PullTo"));
    source.MakeMatrixXform().Set(
        GfMatrix4d(1.0).SetTranslate(GfVec3d(6, 0, 0)));
    const UsdPrim sphere = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Sphere"), TfToken("RigExecSphereWeight"));
    sphere.CreateAttribute(TfToken("avars:tx"), SdfValueTypeNames->Double)
        .Set(0.0);
    const UsdAttribute height =
        sphere.CreateAttribute(TfToken("avars:ty"), SdfValueTypeNames->Double);
    height.Set(0.0, UsdTimeCode(1.0));
    height.Set(8.0, UsdTimeCode(2.0));
    sphere.CreateAttribute(TfToken("avars:tz"), SdfValueTypeNames->Double)
        .Set(0.0);
    sphere.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({SdfPath("/Asset/Geom/M.points")});
    sphere
        .CreateAttribute(TfToken("inputs:falloffMin"), SdfValueTypeNames->Float)
        .Set(0.0f);
    sphere
        .CreateAttribute(TfToken("inputs:falloffMax"), SdfValueTypeNames->Float)
        .Set(8.0f);
    sphere
        .CreateAttribute(TfToken("rigExec:falloffProfile"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("linear"));
    sphere.GetRelationship(TfToken("rigExec:weightTarget"))
        .SetMetadata(TfToken("rigExecReadPhase"), std::string("preceding"));
    const UsdPrim constraint =
        stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Sweep/Pull"),
                          TfToken("RigExecPositionConstraint"));
    constraint.ApplyAPI(TfToken("RigExecMoverAPI"));
    constraint.CreateRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/M.points")});
    constraint.CreateRelationship(TfToken("rigExec:sources"))
        .SetTargets({source.GetPath()});
    constraint.CreateRelationship(TfToken("rigExec:weightObject"))
        .SetTargets({sphere.GetPath()});
    return stage;
}

static bool
_SamePoints(const std::vector<std::vector<RigExecRuntimePoints>> &a,
            const std::vector<std::vector<RigExecRuntimePoints>> &b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t f = 0; f < a.size(); ++f) {
        if (a[f].size() != b[f].size()) {
            return false;
        }
        for (size_t p = 0; p < a[f].size(); ++p) {
            if (a[f][p].path != b[f][p].path ||
                a[f][p].points.size() != b[f][p].points.size() ||
                (!a[f][p].points.empty() &&
                 std::memcmp(a[f][p].points.data(), b[f][p].points.data(),
                             a[f][p].points.size() * sizeof(RrVec3f)) != 0)) {
                return false;
            }
        }
    }
    return true;
}

// The file plays points computed from its inputs, not ones it holds: the
// first and the last frame's points differ, while it holds the bake time's
// static data alone.
static void
_CheckFramesDiffer(const std::string &name,
                   const std::vector<std::vector<RigExecRuntimePoints>> &rows)
{
    const bool differ =
        rows.size() > 1 && !_SamePoints({rows.front()}, {rows.back()});
    CHECK(differ);
    if (!differ) {
        std::printf("%s: the first and last frames play the same points\n",
                    name.c_str());
    }
}

// Current-phase weight packets are computed, not replayed: a file baked at
// the first frame plays every frame bit for bit with the baked program, and
// the field moves the points between the first and last frame.
static void
TestComputedCurrentPhase()
{
    const char *const name = "computed current phase";
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, _CurrentPhaseStage(), {1.0, 2.0}, &rows);
    _CheckFramesDiffer(name, rows);
}

// The assemblers' connection-following scalar reads of every type
// (tests/fixtures/computed_path_reads.usda): the file's read rows are
// exactly those sites, each reading its head when its walk yields nothing,
// including the two floats whose connection ends on a double with no
// value, which read their own authored value. The fixture's mesh points
// are keyed and held as a chain base, static data the file holds at the
// bake time: the binary plays that time (rigExecPose --verify-binary drags
// its inputs there). The same stage with the points held by a stronger
// default (tests/rigExecPathReadsHeldPoints.usda) reads every animated
// source as an input, so its binary plays every frame, the keyed double3,
// matrix4d and float reads computed at each.
static void
TestPathReadsFixture()
{
    const char *const name = "path reads fixture";
    const std::string fixture = std::string(RIGEXEC_EXAMPLES_DIR) +
                                "/../tests/fixtures/computed_path_reads.usda";
    const std::vector<double> frames = {1.0, 4.0, 7.0, 10.0};
    const UsdStageRefPtr stage = UsdStage::Open(fixture);
    CHECK(stage);
    if (!stage) {
        return;
    }
    _TestStage(name, stage, frames, nullptr, true);
    {
        const std::string heldName = std::string(name) + ", points held";
        const UsdStageRefPtr held =
            UsdStage::Open(std::string(RIGEXEC_EXAMPLES_DIR) +
                           "/../tests/rigExecPathReadsHeldPoints.usda");
        CHECK(held);
        if (held) {
            std::vector<std::vector<RigExecRuntimePoints>> rows;
            _TestStage(heldName, held, frames, &rows);
            _CheckFramesDiffer(heldName, rows);
        }
    }

    RigExecRigEvaluator evaluator(stage, _FindRig(stage));
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(RigExecTestBakeAt(evaluator, frames.front(), &bytes, &error));
    const std::unique_ptr<fb::RigExecWireFile> file = RigExecTestUnpack(bytes);
    if (!file) {
        return;
    }
    const std::string step = "/PathReadAsset/Rig/Movers/Mush.inputs:step";
    const std::string held = "/PathReadAsset/Rig/Dials.held";
    // The scalar read rows are exactly those sites, each reading its head
    // when its walk yields nothing; the two that end on the valueless
    // double walk two hops, and their head holds the float the site reads.
    // The delta mush's time-read extended settings (format 21) are two of
    // them. (The array read rows read the input slots of the arrays.)
    const std::string onlySmooth =
        "/PathReadAsset/Rig/Movers/Mush.inputs:onlySmooth";
    const std::string computationToTarget =
        "/PathReadAsset/Rig/Movers/Mush.inputs:computationToTarget";
    size_t rows = 0;
    size_t twoHops = 0;
    size_t extended = 0;
    for (const fb::RigExecWirePathRead &row : file->geometry->pathReads) {
        if (!row.read || RigExecFormatIsArrayTag(row.read->tag)) {
            continue;
        }
        ++rows;
        CHECK(row.headFallback && !row.rest);
        const std::string text = RigExecFormatPathText(*file, row.path);
        extended += text == onlySmooth || text == computationToTarget;
        if (text != step && text != held) {
            continue;
        }
        const fb::RigExecWireInput &read = *row.read;
        CHECK(read.walk.size() == 2);
        CHECK(read.tag == fb::InputTag::Float);
        if (read.walk.size() != 2) {
            continue;
        }
        // The head's own float, and a double hop with no value.
        const fb::InputSlot &head = file->inputs[read.walk[0]];
        const fb::InputSlot &hop = file->inputs[read.walk[1]];
        CHECK(head.type() == fb::InputTag::Float &&
              (head.flags() & uint8_t(fb::InputSlotFlags::HasValue)) != 0);
        CHECK(hop.type() == fb::InputTag::Double &&
              (hop.flags() & uint8_t(fb::InputSlotFlags::HasValue)) == 0);
        const uint32_t bits = uint32_t(file->values[head.value()].bits);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        CHECK(value == (text == step ? 0.3f : 0.6f));
        ++twoHops;
    }
    CHECK(rows == 17);
    CHECK(extended == 2);
    CHECK(twoHops == 2);
}

// A blend channel whose inputs:weight is connected to a pose
// interpolator's output (testRigExecPoseInterpolator's rig, the driver
// keyed through the poses). With \p published a float math mover also
// revises the weight itself, so the assembly reads that result instead of
// the pose weight.
static UsdStageRefPtr
_PoseDrivenBlendStage(bool published)
{
    const SdfPath driver("/Asset/Rig/Controls/Shoulder/Driver");
    const SdfPath interpolator("/Asset/Rig/PoseInterpolators/Swing");
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Controls"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Controls/Shoulder"),
                      TfToken("RigExecControl"));
    const UsdPrim control =
        stage->DefinePrim(driver, TfToken("RigExecControl"));
    const UsdAttribute rz = control.GetAttribute(TfToken("avars:rz"));
    rz.Set(0.0, UsdTimeCode(1.0));
    rz.Set(30.0, UsdTimeCode(2.0));
    rz.Set(45.0, UsdTimeCode(3.0));
    const VtVec3fArray base{GfVec3f(0.0f, 0.0f, 0.0f),
                            GfVec3f(1.0f, 0.0f, 0.0f)};
    stage->DefinePrim(SdfPath("/Asset/Geom/Mesh"), TfToken("Mesh"))
        .GetAttribute(TfToken("points"))
        .Set(base);
    VtVec3fArray full = base;
    for (GfVec3f &p : full) {
        p[2] += 10.0f;
    }
    stage->DefinePrim(SdfPath("/Asset/Targets/Full"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(full);
    stage->DefinePrim(SdfPath("/Asset/Rig/PoseInterpolators"),
                      TfToken("Scope"));
    const UsdPrim swing =
        stage->DefinePrim(interpolator, TfToken("RigExecPoseInterpolator"));
    swing.CreateRelationship(TfToken("rigExec:driver")).SetTargets({driver});
    swing.GetAttribute(TfToken("rigExec:kernel")).Set(TfToken("gaussian"));
    swing.GetAttribute(TfToken("rigExec:twistAxis")).Set(TfToken("Z"));
    const auto addPose = [&](const char *poseName, double degrees) {
        const UsdPrim pose =
            stage->DefinePrim(interpolator.AppendChild(TfToken(poseName)),
                              TfToken("RigExecPose"));
        const double half = GfDegreesToRadians(degrees) * 0.5;
        pose.GetAttribute(TfToken("rigExec:poseType")).Set(TfToken("whole"));
        pose.GetAttribute(TfToken("rigExec:rotation"))
            .Set(GfQuatf(float(std::cos(half)),
                         GfVec3f(0.0f, 0.0f, float(std::sin(half)))));
        pose.GetAttribute(TfToken("rigExec:rotationRadius"))
            .Set(float(GfDegreesToRadians(45.0)));
        return pose;
    };
    addPose("neutral", 0.0);
    const UsdPrim forward = addPose("Forward", 45.0);
    addPose("Back", -45.0);
    const UsdPrim input =
        stage->DefinePrim(SdfPath("/Asset/Rig/BlendInputs/Corrective"),
                          TfToken("RigExecBlendInput"));
    const UsdAttribute weight = input.GetAttribute(TfToken("inputs:weight"));
    weight.Set(0.0f);
    weight.AddConnection(
        forward.GetPath().AppendProperty(TfToken("outputs:weight")));
    const UsdPrim sample =
        stage->DefinePrim(SdfPath("/Asset/Rig/BlendInputs/Corrective/Full"),
                          TfToken("RigExecBlendSample"));
    sample.GetAttribute(TfToken("rigExec:activation")).Set(1.0f);
    sample.CreateRelationship(TfToken("rigExec:targetPoints"))
        .SetTargets({SdfPath("/Asset/Targets/Full.points")});
    input.CreateRelationship(TfToken("rigExec:samples"))
        .SetTargets({sample.GetPath()});
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim blend = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Blend"),
                                            TfToken("RigExecBlendShapeMover"));
    blend.ApplyAPI(TfToken("RigExecMoverAPI"));
    blend.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Mesh.points")});
    blend.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    blend.CreateRelationship(TfToken("rigExec:blendInputs"))
        .SetTargets({input.GetPath()});
    if (published) {
        const UsdPrim offset =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Offset"),
                              TfToken("RigExecFloatMathMover"));
        CHECK(offset.ApplyAPI(TfToken("RigExecMoverAPI")));
        offset
            .CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("add"));
        offset
            .CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float)
            .Set(0.25f);
        offset.CreateRelationship(TfToken("rigExec:moves"))
            .SetTargets({weight.GetPath()});
    }
    return stage;
}

// A pose-driven blend channel's weight is the pose weight slot, played
// through the inputs at every frame, so the points move between the first
// and the last frame; with a value published at the weight itself it is
// that value (the authored 0 offset by 0.25, the same at every frame).
static void
TestPoseDrivenBlendWeights()
{
    const std::vector<double> frames = {1.0, 2.0, 3.0};
    for (const bool published : {false, true}) {
        const std::string name =
            published ? "pose-driven blend channel, published weight"
                      : "pose-driven blend channel";
        std::vector<std::vector<RigExecRuntimePoints>> rows;
        _TestStage(name, _PoseDrivenBlendStage(published), frames, &rows);
        if (!published) {
            _CheckFramesDiffer(name, rows);
        }
    }
}

// A blend channel of two dense samples: Half's rigExec:activation is
// connected to a control's keyed avars:tx, Full's is authored 1. Dragged
// to 1.5, the avar carries Half's activation past Full's, which reorders
// the channel's samples. Half's shape is off the line from the base to
// Full's, so at each baked frame the drag moves the points.
static UsdStageRefPtr
_ActivationDragStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetStartTimeCode(1.0);
    stage->SetEndTimeCode(3.0);
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Controls"), TfToken("Scope"));
    const UsdPrim control = stage->DefinePrim(
        SdfPath("/Asset/Rig/Controls/Shape"), TfToken("RigExecControl"));
    control.CreateAttribute(TfToken("rest:space"), SdfValueTypeNames->Matrix4d)
        .Set(GfMatrix4d(1.0));
    const UsdAttribute tx =
        control.CreateAttribute(TfToken("avars:tx"), SdfValueTypeNames->Double);
    tx.Set(0.25, UsdTimeCode(1.0));
    tx.Set(0.75, UsdTimeCode(3.0));
    const VtVec3fArray base{GfVec3f(0.0f, 0.0f, 0.0f),
                            GfVec3f(1.0f, 0.0f, 0.0f)};
    stage->DefinePrim(SdfPath("/Asset/Geom/Mesh"), TfToken("Mesh"))
        .GetAttribute(TfToken("points"))
        .Set(base);
    const auto target = [&](const char *path, float dz) {
        VtVec3fArray points = base;
        for (GfVec3f &p : points) {
            p[2] += dz;
        }
        stage->DefinePrim(SdfPath(path), TfToken("Points"))
            .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
            .Set(points);
    };
    target("/Asset/Targets/Half", 4.0f);
    target("/Asset/Targets/Full", 10.0f);
    const UsdPrim input = stage->DefinePrim(
        SdfPath("/Asset/Rig/BlendInputs/Smile"), TfToken("RigExecBlendInput"));
    input.GetAttribute(TfToken("inputs:weight")).Set(0.6f);
    const auto sample = [&](const char *name, const char *targetPath) {
        const UsdPrim prim =
            stage->DefinePrim(input.GetPath().AppendChild(TfToken(name)),
                              TfToken("RigExecBlendSample"));
        prim.CreateRelationship(TfToken("rigExec:targetPoints"))
            .SetTargets({SdfPath(targetPath)});
        return prim;
    };
    const UsdPrim half = sample("Half", "/Asset/Targets/Half.points");
    half.GetAttribute(TfToken("rigExec:activation"))
        .SetConnections({tx.GetPath()});
    const UsdPrim full = sample("Full", "/Asset/Targets/Full.points");
    full.GetAttribute(TfToken("rigExec:activation")).Set(1.0f);
    input.CreateRelationship(TfToken("rigExec:samples"))
        .SetTargets({half.GetPath(), full.GetPath()});
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim blend = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Blend"),
                                            TfToken("RigExecBlendShapeMover"));
    blend.ApplyAPI(TfToken("RigExecMoverAPI"));
    blend.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Mesh.points")});
    blend.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    blend.CreateRelationship(TfToken("rigExec:blendInputs"))
        .SetTargets({input.GetPath()});
    return stage;
}

// Whether the runtime's moved points equal \p pose's bit for bit, path for
// path.
static bool
_SameMovedPoints(const RigExecRigPose &pose,
                 const std::vector<RigExecRuntimePoints> &got)
{
    size_t want = 0;
    for (const auto &[path, value] : ReadFrame(pose).movedProperties) {
        if (!value.IsHolding<VtVec3fArray>()) {
            continue;
        }
        ++want;
        const VtVec3fArray &points = value.UncheckedGet<VtVec3fArray>();
        const auto found = std::find_if(
            got.begin(), got.end(), [&](const RigExecRuntimePoints &moved) {
                return moved.path == path.GetString();
            });
        if (found == got.end() || found->points.size() != points.size() ||
            (!points.empty() &&
             std::memcmp(found->points.data(), points.cdata(),
                         points.size() * sizeof(GfVec3f)) != 0)) {
            return false;
        }
    }
    return want == got.size();
}

// An input set on the avar a blend sample's activation reads through its
// connection. The runtime reads each activation over the input slots as
// the baked gather reads it through the resolved inputs, so with the avar
// set to 1.5 and held over the frames (set again after the stage's keys
// at each frame) its points equal, bit for bit, the baked program's with
// 1.5 authored on the avar in the session layer (and the baked program
// agrees with the native evaluator): before, while and after the set, and
// reset at the frame it stood on.
static void
TestBlendActivationDrag()
{
    const char *const name = "blend activation drag";
    const std::vector<double> frames = {1.0, 2.0, 3.0};
    const UsdStageRefPtr stage = _ActivationDragStage();
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, stage, frames, &rows);
    _CheckFramesDiffer(name, rows);

    const SdfPath rigPath("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(RigExecTestBakeAt(evaluator, frames.front(), &bytes, &error));
    RigExecTestPlayer player;
    if (!player.Open(bytes, stage, &error)) {
        std::printf("%s: open: %s\n", name, error.c_str());
        CHECK(false);
        return;
    }
    const std::string txPath = "/Asset/Rig/Controls/Shape.avars:tx";
    // The references: a fresh evaluator with nothing authored, and one with
    // 1.5 authored on the avar.
    const auto references = [&](const std::vector<RigExecTestEdit> &edits) {
        std::vector<RigExecRigPose> poses;
        const bool ok = RigExecTestEditedPoses(stage, rigPath, edits, frames,
                                               &poses, &error);
        CHECK(ok);
        if (!ok) {
            std::printf("%s: reference: %s\n", name, error.c_str());
        }
        return poses;
    };
    const std::vector<RigExecRigPose> unset = references({});
    const std::vector<RigExecRigPose> set =
        references({{SdfPath(txPath), VtValue(1.5)}});
    if (unset.size() != frames.size() || set.size() != frames.size()) {
        CHECK(false);
        return;
    }
    // One frame against \p pose.
    const auto run =
        [&](const char *what, size_t f, const RigExecRigPose &pose,
            std::vector<std::vector<RigExecRuntimePoints>> *played) {
            if (!player.Play(frames[f], &error)) {
                std::printf("%s, %s frame %.17g: %s\n", name, what, frames[f],
                            error.c_str());
                CHECK(false);
                return false;
            }
            played->push_back(player->GetPoints());
            if (!_SameMovedPoints(pose, played->back())) {
                std::printf("%s, %s frame %.17g: the runtime's points differ "
                            "from the baked program's\n",
                            name, what, frames[f]);
                return false;
            }
            return true;
        };
    const auto pass =
        [&](const char *what, const std::vector<RigExecRigPose> &poses,
            std::vector<std::vector<RigExecRuntimePoints>> *played) {
            bool same = true;
            for (size_t f = 0; f < frames.size(); ++f) {
                same = run(what, f, poses[f], played) && same;
            }
            return same;
        };
    std::vector<std::vector<RigExecRuntimePoints>> undragged, dragged, released,
        releasedHere;
    CHECK(pass("undragged", unset, &undragged));
    CHECK(player.Hold(txPath, 1.5, &error));
    CHECK(pass("dragged", set, &dragged));
    CHECK(dragged.size() == frames.size() && undragged.size() == frames.size());
    for (size_t f = 0; f < dragged.size() && f < undragged.size(); ++f) {
        CHECK(!_SamePoints({dragged[f]}, {undragged[f]}));
    }
    // Reset at the frame the set stood on, then over every frame.
    player.ReleaseAll();
    CHECK(run("released in place", frames.size() - 1, unset.back(),
              &releasedHere));
    CHECK(!releasedHere.empty() && !undragged.empty() &&
          _SamePoints({releasedHere.back()}, {undragged.back()}));
    CHECK(pass("released", unset, &released));
    CHECK(_SamePoints(released, undragged));
    std::printf("%s: checked\n", name);
}

// A blend shape mover whose two channels read UsdSkelBlendShape prims: one
// dense (an offset per point, no pointIndices, the schema's own form) and
// one sparse. Each channel's weight is keyed from 0 to 1.
static UsdStageRefPtr
_BlendShapeLayoutStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetStartTimeCode(1.0);
    stage->SetEndTimeCode(3.0);
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const VtVec3fArray base{
        GfVec3f(0.0f, 0.0f, 0.0f), GfVec3f(1.0f, 0.0f, 0.0f),
        GfVec3f(1.0f, 1.0f, 0.0f), GfVec3f(0.0f, 1.0f, 0.0f)};
    stage->DefinePrim(SdfPath("/Asset/Geom/Mesh"), TfToken("Mesh"))
        .GetAttribute(TfToken("points"))
        .Set(base);
    const auto shape = [&](const char *path, const VtVec3fArray &offsets,
                           const VtIntArray *indices) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(path), TfToken("BlendShape"));
        prim.CreateAttribute(TfToken("offsets"),
                             SdfValueTypeNames->Vector3fArray, false,
                             SdfVariabilityUniform)
            .Set(offsets);
        if (indices) {
            prim.CreateAttribute(TfToken("pointIndices"),
                                 SdfValueTypeNames->IntArray, false,
                                 SdfVariabilityUniform)
                .Set(*indices);
        }
    };
    shape("/Asset/Targets/Dense",
          {GfVec3f(0.0f, 0.0f, 1.0f), GfVec3f(0.0f, 0.0f, 2.0f),
           GfVec3f(0.0f, 0.5f, 0.0f), GfVec3f(0.25f, 0.0f, 0.0f)},
          nullptr);
    const VtIntArray sparse{1, 3};
    shape("/Asset/Targets/Sparse",
          {GfVec3f(0.0f, 0.0f, -1.0f), GfVec3f(0.5f, 0.0f, 0.0f)}, &sparse);
    SdfPathVector inputs;
    for (const char *name : {"Dense", "Sparse"}) {
        const UsdPrim input = stage->DefinePrim(
            SdfPath("/Asset/Rig/BlendInputs").AppendChild(TfToken(name)),
            TfToken("RigExecBlendInput"));
        const UsdAttribute weight =
            input.GetAttribute(TfToken("inputs:weight"));
        weight.Set(0.0f, UsdTimeCode(1.0));
        weight.Set(1.0f, UsdTimeCode(3.0));
        const UsdPrim sample =
            stage->DefinePrim(input.GetPath().AppendChild(TfToken("Full")),
                              TfToken("RigExecBlendSample"));
        sample.GetAttribute(TfToken("rigExec:activation")).Set(1.0f);
        sample.CreateRelationship(TfToken("rigExec:blendShape"))
            .SetTargets({SdfPath("/Asset/Targets").AppendChild(TfToken(name))});
        input.CreateRelationship(TfToken("rigExec:samples"))
            .SetTargets({sample.GetPath()});
        inputs.push_back(input.GetPath());
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim blend = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Blend"),
                                            TfToken("RigExecBlendShapeMover"));
    blend.ApplyAPI(TfToken("RigExecMoverAPI"));
    blend.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Mesh.points")});
    blend.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    blend.CreateRelationship(TfToken("rigExec:blendInputs")).SetTargets(inputs);
    return stage;
}

// Both UsdSkelBlendShape forms bake, and the file plays them bit for bit
// with the baked program: the dense layout's offsets run over every point.
static void
TestBlendShapeLayouts()
{
    const char *const name = "blend shape layouts";
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, _BlendShapeLayoutStage(), {1.0, 2.0, 3.0}, &rows);
    _CheckFramesDiffer(name, rows);
}

static const RigExecRuntimeWeightField *
_FindWeightField(const RigExecRuntimeReader &reader, const char *path)
{
    for (const RigExecRuntimeWeightField &field : reader.GetWeightFields()) {
        if (field.path == path) {
            return &field;
        }
    }
    return nullptr;
}

static const RigExecRuntimePoints *
_FindPoints(const RigExecRuntimeReader &reader, const char *path)
{
    for (const RigExecRuntimePoints &moved : reader.GetPoints()) {
        if (moved.path == path) {
            return &moved;
        }
    }
    return nullptr;
}

// Plays \p stage's bake at the first frame through its inputs beside an
// native evaluator. At every frame the runtime's published field for
// \p weightObject -- the current-phase field its oracle measured against
// the points entering the revision -- must equal the native evaluator's
// weightFields entry bit for bit, and so must the points at \p pointsPath.
// \p fields receives the native fields, one per frame. False on any
// difference.
static bool
_FieldsMatchNative(const std::string &name, const UsdStageRefPtr &stage,
                   const std::vector<double> &frames, const char *weightObject,
                   const char *pointsPath,
                   std::vector<std::vector<float>> *fields)
{
    const SdfPath rigPath = _FindRig(stage);
    RigExecRigEvaluator baked(stage, rigPath);
    std::vector<uint8_t> bytes;
    std::string error;
    if (!RigExecTestBakeAt(baked, frames.front(), &bytes, &error)) {
        std::printf("%s: bake failed: %s\n", name.c_str(), error.c_str());
        return false;
    }
    RigExecTestPlayer player;
    if (!player.Open(bytes, stage, &error)) {
        std::printf("%s: open failed: %s\n", name.c_str(), error.c_str());
        return false;
    }
    RigExecRigEvaluator native(stage, rigPath);

    bool same = true;
    for (double frame : frames) {
        const RigExecRigPose want = native.Evaluate(UsdTimeCode(frame));
        if (!want.valid) {
            std::printf("%s frame %g: native pose invalid\n", name.c_str(),
                        frame);
            return false;
        }
        if (!player.Play(frame, &error)) {
            std::printf("%s frame %g: %s\n", name.c_str(), frame,
                        error.c_str());
            return false;
        }
        const auto wantField =
            ReadFrame(want).weightFields.find(SdfPath(weightObject));
        const RigExecRuntimeWeightField *gotField =
            _FindWeightField(player.Reader(), weightObject);
        if (wantField == ReadFrame(want).weightFields.end() || !gotField) {
            std::printf("%s frame %g: no field for %s (native %d, runtime "
                        "%d)\n",
                        name.c_str(), frame, weightObject,
                        int(wantField != ReadFrame(want).weightFields.end()),
                        int(gotField != nullptr));
            return false;
        }
        const auto &w = wantField->second.weights;
        if (gotField->weights.size() != w.size() ||
            (!w.empty() && std::memcmp(gotField->weights.data(), w.data(),
                                       w.size() * sizeof(float)) != 0)) {
            std::printf("%s frame %g: the runtime's field for %s differs "
                        "from the native evaluator's\n",
                        name.c_str(), frame, weightObject);
            for (size_t i = 0; i < gotField->weights.size() || i < w.size();
                 ++i) {
                std::printf("  [%zu] runtime %.9g, native %.9g\n", i,
                            i < gotField->weights.size()
                                ? double(gotField->weights[i])
                                : -1.0,
                            i < w.size() ? double(w[i]) : -1.0);
            }
            same = false;
        }
        fields->emplace_back(w.begin(), w.end());
        const auto wantPoints =
            ReadFrame(want).movedProperties.find(SdfPath(pointsPath));
        const RigExecRuntimePoints *gotPoints =
            _FindPoints(player.Reader(), pointsPath);
        if (wantPoints == ReadFrame(want).movedProperties.end() || !gotPoints ||
            !wantPoints->second.IsHolding<VtVec3fArray>()) {
            std::printf("%s frame %g: %s did not move on both sides\n",
                        name.c_str(), frame, pointsPath);
            same = false;
            continue;
        }
        const VtVec3fArray &p = wantPoints->second.UncheckedGet<VtVec3fArray>();
        if (gotPoints->points.size() != p.size() ||
            (!p.empty() && std::memcmp(gotPoints->points.data(), p.cdata(),
                                       p.size() * sizeof(GfVec3f)) != 0)) {
            std::printf("%s frame %g: %s differs from the dynamic "
                        "evaluator's\n",
                        name.c_str(), frame, pointsPath);
            same = false;
        }
    }
    return same;
}

// testRigExecBakedMode's geometry-domain arm (MakeAConstrainedVolumeRig)
// without the constraint that moves the volume, the one part of that rig
// the program refuses: the sphere follows the Lift control through a
// connection on its own avars:ty instead. The geometry constraint's weight
// object is then a `preceding` sphere the oracle measures at every frame.
// Lift's avars:ty is keyed 0, 8 and 2 at frames 1, 3 and 5; the sphere's
// inputs:falloffMax is keyed 8, 8 and 6 there, so a step-backed scalar read
// changes between frames too. With \p narrowFalloff a float math mover
// halves inputs:falloffMax, and the oracle reads the chain's result
// through the overlay.
static UsdStageRefPtr
_GeometryDomainArmStage(bool narrowFalloff = false)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Geom"), TfToken("Scope"));
    const UsdPrim slab =
        stage->DefinePrim(SdfPath("/Asset/Geom/Slab"), TfToken("Points"));
    slab.CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(
            VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(0, 4, 0), GfVec3f(0, 8, 0)});

    const UsdPrim lift = stage->DefinePrim(SdfPath("/Asset/Rig/Controls/Lift"),
                                           TfToken("RigExecControl"));
    const UsdAttribute liftTy =
        lift.CreateAttribute(TfToken("avars:ty"), SdfValueTypeNames->Double);
    liftTy.Set(0.0, UsdTimeCode(1.0));
    liftTy.Set(8.0, UsdTimeCode(3.0));
    liftTy.Set(2.0, UsdTimeCode(5.0));

    const UsdPrim sphere = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Sphere"), TfToken("RigExecSphereWeight"));
    sphere.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({SdfPath("/Asset/Geom/Slab.points")});
    sphere
        .CreateAttribute(TfToken("inputs:falloffMin"), SdfValueTypeNames->Float)
        .Set(0.0f);
    const UsdAttribute falloffMax = sphere.CreateAttribute(
        TfToken("inputs:falloffMax"), SdfValueTypeNames->Float);
    falloffMax.Set(8.0f, UsdTimeCode(1.0));
    falloffMax.Set(8.0f, UsdTimeCode(3.0));
    falloffMax.Set(6.0f, UsdTimeCode(5.0));
    sphere
        .CreateAttribute(TfToken("rigExec:falloffProfile"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("linear"));
    sphere.GetRelationship(TfToken("rigExec:weightTarget"))
        .SetMetadata(TfToken("rigExecReadPhase"), std::string("preceding"));
    sphere.CreateAttribute(TfToken("avars:ty"), SdfValueTypeNames->Double)
        .AddConnection(liftTy.GetPath());
    if (narrowFalloff) {
        const UsdPrim narrow =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Narrow"),
                              TfToken("RigExecFloatMathMover"));
        CHECK(narrow.ApplyAPI(TfToken("RigExecMoverAPI")));
        narrow
            .CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("multiply"));
        narrow
            .CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float)
            .Set(0.5f);
        narrow.CreateRelationship(TfToken("rigExec:moves"))
            .SetTargets({falloffMax.GetPath()});
    }

    const UsdGeomXform pull =
        UsdGeomXform::Define(stage, SdfPath("/Asset/PullTo"));
    pull.MakeMatrixXform().Set(GfMatrix4d(1.0).SetTranslate(GfVec3d(6, 0, 0)));
    const UsdPrim constraint =
        stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Sweep/Pull"),
                          TfToken("RigExecPositionConstraint"));
    constraint.ApplyAPI(TfToken("RigExecMoverAPI"));
    constraint.CreateRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Slab.points")});
    constraint.CreateRelationship(TfToken("rigExec:sources"))
        .SetTargets({pull.GetPath()});
    constraint.CreateRelationship(TfToken("rigExec:weightObject"))
        .SetTargets({sphere.GetPath()});
    return stage;
}

// The current-phase field's scalars are inputs: on a file baked at frame
// 3, the sphere's inputs:falloffMax (keyed, 8 there) set to 4 narrows the
// field (the point 4 from the sphere drops from 0.5 to 0), and that is
// what a fresh evaluator in the dynamic and the baked mode publishes at
// frame 3 with 4 authored on the attribute in the session layer, every
// output bit for bit.
static void
_TestFalloffInputMatchesSessionEdit()
{
    const char *const name = "geometry-domain arm, input set";
    const char *const sphere = "/Asset/Rig/Weights/Sphere";
    const std::string falloffMax = std::string(sphere) + ".inputs:falloffMax";
    const double bakeTime = 3.0;
    const UsdStageRefPtr stage = _GeometryDomainArmStage();
    const SdfPath rigPath("/Asset/Rig");
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator evaluator(stage, rigPath);
        CHECK(RigExecTestBakeAt(evaluator, bakeTime, &bytes, &error));
    }
    RigExecTestPlayer player;
    if (!player.Open(bytes, stage, &error)) {
        std::printf("%s: open: %s\n", name, error.c_str());
        CHECK(false);
        return;
    }
    CHECK(player.Play(bakeTime, &error));
    const RigExecRuntimeWeightField *field =
        _FindWeightField(player.Reader(), sphere);
    CHECK(field &&
          field->weights.Vector() == (std::vector<float>{0.0f, 0.5f, 1.0f}));
    CHECK(player->SetInput(falloffMax, 4.0, &error));
    CHECK(player.Play(bakeTime, &error));
    field = _FindWeightField(player.Reader(), sphere);
    CHECK(field &&
          field->weights.Vector() == (std::vector<float>{0.0f, 0.0f, 1.0f}));
    {
        std::vector<RigExecRigPose> poses;
        CHECK(RigExecTestEditedPoses(stage, rigPath,
                                     {{SdfPath(falloffMax), VtValue(4.0f)}},
                                     {bakeTime}, &poses, &error));
        std::vector<std::string> diffs;
        const bool same =
            poses.size() == 1 &&
            RigExecCompareRuntimeOutputs(poses[0], player.Reader(), &diffs);
        CHECK(same);
        std::printf("%s, %s: %s\n", name, "native",
                    same ? "binary == session edit" : "MISMATCH");
        for (const std::string &line : diffs) {
            std::printf("    %s\n", line.c_str());
        }
    }
}

// Three matrix movers on one points attribute: M0 on a control that moves at
// frames 1 to 3, M1 and M2 on one that stands still. \p firstWeight is M0's
// inputs:defaultWeight (zero leaves the points it moves where they
// entered); \p failMiddle puts M1's weight out of range at frame 2 only, so
// M1 passes through there and applies again at frame 3.
static UsdStageRefPtr
_StackedChainStage(float firstWeight, bool failMiddle)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim moving = stage->DefinePrim(SdfPath("/Asset/Rig/Moving"),
                                             TfToken("RigExecControl"));
    for (int frame = 1; frame <= 3; ++frame) {
        moving.GetAttribute(TfToken("avars:tx"))
            .Set(double(frame), UsdTimeCode(frame));
    }
    const UsdPrim still = stage->DefinePrim(SdfPath("/Asset/Rig/Still"),
                                            TfToken("RigExecControl"));
    still.GetAttribute(TfToken("avars:ty")).Set(1.0);
    const SdfPath target("/Asset/Shape.points");
    const UsdPrim shape =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Points"));
    shape.GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0), GfVec3f(0, 2, 0)});
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    for (int i = 0; i < 3; ++i) {
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers/M" + std::to_string(i)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({i == 0 ? moving.GetPath() : still.GetPath()});
        UsdAttribute weight =
            mover.GetAttribute(TfToken("inputs:defaultWeight"));
        if (i == 0) {
            weight.Set(firstWeight);
        } else if (i == 1 && failMiddle) {
            weight.Set(1.0f, UsdTimeCode(1.0));
            weight.Set(2.0f, UsdTimeCode(2.0));
            weight.Set(1.0f, UsdTimeCode(3.0));
        } else {
            weight.Set(1.0f);
        }
    }
    return stage;
}

// The fuse flips its buffers rather than copying, and the chain's points key
// by content version: played against the native program -- points,
// diagnostics and operation counts bit for bit -- with
// RIGEXEC_VERIFY_CHAIN_VERSIONS on, read at Open, which fails any run whose
// versions and points' bytes disagree on a change. A revision that passes
// through and recovers, and an edit that leaves points where they were.
// RIGEXEC_VERIFY_EPILOGUE_LISTS fails a run whose epilogue, published from
// the steps holding lines, differs from a sweep of every step.
static void
TestChainPointVersions()
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    TfSetenv("RIGEXEC_VERIFY_EPILOGUE_LISTS", "1");
    _TestStage("chain revision stops and recovers",
               _StackedChainStage(1.0f, true), {1, 2, 3, 2, 1, 3}, nullptr,
               false, false, {2.0});
    _TestStage("chain revision keeps its unmoved points",
               _StackedChainStage(0.0f, false), {1, 2, 3, 3, 1});
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    TfSetenv("RIGEXEC_VERIFY_EPILOGUE_LISTS", "0");
}

// One matrix mover on a control that moves every frame, weighted by a
// sparse RigExecDynamicWeight (clamp) over a sparse static base naming all
// three points with weight 1 and defaulting to 0.25. inputs:driver is 2 at
// frames 1 and 2, 3 at frame 3 and 0.5 at frame 4: the weight packet stands
// at frame 2, moves only its default at frame 3 (no point reads it, every
// value clamps to 1) and moves its values at frame 4. With \p unnamedLast
// the base and the weight name only points 0 and 1, so point 2 reads the
// default: at frame 3 the values and indices stay byte-equal ({1, 1}) while
// the field's last entry goes 0.5 -> 0.75.
static UsdStageRefPtr
_WeightOverlayStage(bool unnamedLast = false)
{
    const VtIntArray named =
        unnamedLast ? VtIntArray{0, 1} : VtIntArray{0, 1, 2};
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim moving = stage->DefinePrim(SdfPath("/Asset/Rig/Moving"),
                                             TfToken("RigExecControl"));
    for (int frame = 1; frame <= 4; ++frame) {
        moving.GetAttribute(TfToken("avars:tx"))
            .Set(double(frame), UsdTimeCode(frame));
    }
    const SdfPath target("/Asset/Shape.points");
    const UsdPrim shape =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Points"));
    shape.GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0), GfVec3f(0, 2, 0)});
    const UsdPrim base = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Base"),
                                           TfToken("RigExecStaticWeight"));
    base.CreateRelationship(TfToken("rigExec:weightTarget"), false)
        .SetTargets({target});
    base.CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("sparse"));
    base.CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray, false)
        .Set(named);
    base.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray, false)
        .Set(VtFloatArray(named.size(), 1.0f));
    base.CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float, false)
        .Set(0.25f);
    const UsdPrim weight = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/W"),
                                             TfToken("RigExecDynamicWeight"));
    weight.CreateRelationship(TfToken("rigExec:weightTarget"), false)
        .SetTargets({target});
    weight.CreateRelationship(TfToken("rigExec:baseWeight"), false)
        .SetTargets({base.GetPath()});
    weight
        .CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("sparse"));
    weight
        .CreateAttribute(TfToken("rigExec:rangePolicy"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("clamp"));
    weight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray, false)
        .Set(named);
    UsdAttribute driver = weight.CreateAttribute(
        TfToken("inputs:driver"), SdfValueTypeNames->Float, false);
    driver.Set(2.0f, UsdTimeCode(1.0));
    driver.Set(2.0f, UsdTimeCode(2.0));
    driver.Set(3.0f, UsdTimeCode(3.0));
    driver.Set(0.5f, UsdTimeCode(4.0));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim mover = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/M0"),
                                            TfToken("RigExecMatrixMover"));
    mover.ApplyAPI(TfToken("RigExecMoverAPI"));
    mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
    mover.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({moving.GetPath()});
    mover.CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({weight.GetPath()});
    return stage;
}

// RevisionStatic reuses its weight field while the packet it was resolved
// from stands, and keys it and the envelope by content version: played
// against the native program, points, fields, diagnostics and operation
// counts bit for bit, with RIGEXEC_VERIFY_PACKET_VERSIONS on, read at Open,
// which fails any run whose versions and arrays' bytes disagree on a change.
static void
TestPacketArrayVersions()
{
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
    const char *const name = "weight field reused while its packet stands";
    const std::vector<double> frames = {1, 2, 3, 4, 1, 3};
    _TestStage(name, _WeightOverlayStage(), frames);
    std::vector<std::vector<float>> fields;
    CHECK(_FieldsMatchNative(name, _WeightOverlayStage(), frames,
                             "/Asset/Rig/Weights/W", "/Asset/Shape.points",
                             &fields));
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
    CHECK(fields.size() == frames.size());
    if (fields.size() == frames.size()) {
        const std::vector<float> full(3, 1.0f), half(3, 0.5f);
        CHECK(fields[0] == full && fields[1] == full && fields[2] == full);
        CHECK(fields[3] == half && fields[4] == full && fields[5] == full);
    }

    // Only the default moves at frame 3, and point 2 reads it: the arrays
    // the reuse is keyed by stay byte-equal, so a reuse that ignored the
    // rest of the packet would hold 0.5 where the field reads 0.75.
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
    const char *const defaultName = "weight field follows its packet's default";
    _TestStage(defaultName, _WeightOverlayStage(true), frames);
    std::vector<std::vector<float>> defaultFields;
    CHECK(_FieldsMatchNative(defaultName, _WeightOverlayStage(true), frames,
                             "/Asset/Rig/Weights/W", "/Asset/Shape.points",
                             &defaultFields));
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
    CHECK(defaultFields.size() == frames.size());
    if (defaultFields.size() == frames.size()) {
        const std::vector<float> two{1.0f, 1.0f, 0.5f},
            three{1.0f, 1.0f, 0.75f}, half{0.5f, 0.5f, 0.125f};
        CHECK(defaultFields[0] == two && defaultFields[1] == two &&
              defaultFields[2] == three);
        CHECK(defaultFields[3] == half && defaultFields[4] == two &&
              defaultFields[5] == three);
    }
}

static void
TestGeometryDomainArm()
{
    const char *const name = "geometry-domain arm";
    const std::vector<double> frames = {1, 2, 3, 4, 5};
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, _GeometryDomainArmStage(), frames, &rows);
    _CheckFramesDiffer(name, rows);
    std::vector<std::vector<float>> fields;
    CHECK(_FieldsMatchNative(name, _GeometryDomainArmStage(), frames,
                             "/Asset/Rig/Weights/Sphere",
                             "/Asset/Geom/Slab.points", &fields));
    // The field follows the sphere: 1 - d/8 about y = 0 at frame 1 and
    // about y = 8 at frame 3.
    CHECK(fields.size() == frames.size());
    if (fields.size() == frames.size()) {
        CHECK(fields[0] == (std::vector<float>{1.0f, 0.5f, 0.0f}));
        CHECK(fields[2] == (std::vector<float>{0.0f, 0.5f, 1.0f}));
    }
    _TestFalloffInputMatchesSessionEdit();
    std::printf("%s: %zu field(s) equal the native evaluator's\n", name,
                fields.size());

    // The same arm with inputs:falloffMax halved by a float math mover: the
    // step-backed read's walk crosses the chain's target, so the oracle
    // reads 4 where 8 is authored (3 where 6 is).
    const char *const chained = "geometry-domain arm through a chain";
    rows.clear();
    _TestStage(chained, _GeometryDomainArmStage(true), frames, &rows);
    _CheckFramesDiffer(chained, rows);
    std::vector<std::vector<float>> narrowed;
    CHECK(_FieldsMatchNative(chained, _GeometryDomainArmStage(true), frames,
                             "/Asset/Rig/Weights/Sphere",
                             "/Asset/Geom/Slab.points", &narrowed));
    CHECK(narrowed.size() == frames.size());
    if (narrowed.size() == frames.size()) {
        CHECK(narrowed[0] == (std::vector<float>{1.0f, 0.0f, 0.0f}));
        CHECK(narrowed[2] == (std::vector<float>{0.0f, 0.0f, 1.0f}));
    }
    std::printf("%s: %zu field(s) equal the native evaluator's\n", chained,
                narrowed.size());
}

// testRigExecVolumeWeights' TestCurrentPhaseThroughCombine with the lift
// animated. A matrix mover binds a combine around a `preceding` sphere at
// the origin reaching 3, and a nested mover lifts every point first, by
// avars:ty keyed 5 at frame 1 down to 0 at frame 4. The sphere measures
// the lifted points, so the field differs from the rest-pose field until
// the lift is gone: nothing at frames 1 and 2, the rest-pose field at 4.
// \p strength, when not 1, is authored as the combine's inputs:strength.
static UsdStageRefPtr
_CurrentPhaseThroughCombineStage(float strength = 1.0f)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const SdfPath target("/Asset/Geom/M.points");
    const UsdPrim mesh =
        stage->DefinePrim(SdfPath("/Asset/Geom/M"), TfToken("Points"));
    mesh.CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(0.5f, 0, 0),
                          GfVec3f(1, 0, 0), GfVec3f(2, 0, 0)});
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    // Placed through the translate avars, as the volume-weight suite does.
    const auto place = [](const UsdPrim &prim, double tx, double ty,
                          double tz) {
        const char *const names[3] = {"avars:tx", "avars:ty", "avars:tz"};
        const double at[3] = {tx, ty, tz};
        for (int k = 0; k < 3; ++k) {
            prim.CreateAttribute(TfToken(names[k]), SdfValueTypeNames->Double)
                .Set(at[k]);
        }
    };
    const UsdPrim joint = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/J"),
                                            TfToken("RigExecJoint"));
    place(joint, 0, 2, 0);
    const UsdPrim lift = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/Lift"),
                                           TfToken("RigExecJoint"));
    place(lift, 0, 0, 0);
    const UsdAttribute liftTy = lift.GetAttribute(TfToken("avars:ty"));
    liftTy.Clear();
    liftTy.Set(5.0, UsdTimeCode(1.0));
    liftTy.Set(0.0, UsdTimeCode(4.0));

    const UsdPrim full = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Full"),
                                           TfToken("RigExecStaticWeight"));
    full.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    full.CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("dense"));
    full.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray{1.0f, 1.0f, 1.0f, 1.0f});
    full.CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float)
        .Set(0.0f);

    const UsdPrim sphere = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Sphere"), TfToken("RigExecSphereWeight"));
    place(sphere, 0, 0, 0);
    sphere.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    sphere
        .CreateAttribute(TfToken("inputs:falloffMin"), SdfValueTypeNames->Float)
        .Set(0.0f);
    sphere
        .CreateAttribute(TfToken("inputs:falloffMax"), SdfValueTypeNames->Float)
        .Set(3.0f);
    sphere
        .CreateAttribute(TfToken("rigExec:falloffProfile"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("linear"));
    sphere.GetRelationship(TfToken("rigExec:weightTarget"))
        .SetMetadata(TfToken("rigExecReadPhase"), std::string("preceding"));

    // The mover binds the combine, not the sphere.
    const UsdPrim combine = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Wrapped"), TfToken("RigExecCombineWeight"));
    combine.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    combine.CreateRelationship(TfToken("rigExec:inputWeights"))
        .SetTargets({sphere.GetPath()});
    if (strength != 1.0f) {
        combine
            .CreateAttribute(TfToken("inputs:strength"),
                             SdfValueTypeNames->Float)
            .Set(strength);
    }

    const auto mover = [&](const char *path, const UsdPrim &transform,
                           const UsdPrim &weight) {
        const UsdPrim m =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecMatrixMover"));
        CHECK(m.ApplyAPI(TfToken("RigExecMoverAPI")));
        m.CreateRelationship(TfToken("rigExec:moves")).SetTargets({target});
        m.CreateRelationship(TfToken("rigExec:transform"))
            .SetTargets({transform.GetPath()});
        m.CreateRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({weight.GetPath()});
    };
    // Composed post-order: the nested First runs before Second.
    mover("/Asset/Rig/Movers/Second", joint, combine);
    mover("/Asset/Rig/Movers/Second/First", lift, full);
    return stage;
}

static void
TestCurrentPhaseThroughCombine()
{
    const char *const name = "current phase through a combine";
    const std::vector<double> frames = {1, 2, 3, 4};
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, _CurrentPhaseThroughCombineStage(), frames, &rows);
    _CheckFramesDiffer(name, rows);
    std::vector<std::vector<float>> fields;
    CHECK(_FieldsMatchNative(name, _CurrentPhaseThroughCombineStage(), frames,
                             "/Asset/Rig/Weights/Wrapped",
                             "/Asset/Geom/M.points", &fields));
    CHECK(fields.size() == frames.size());
    if (fields.size() == frames.size()) {
        // Lifted 5 and 10/3: every point is beyond the sphere's reach.
        CHECK(fields[0] == std::vector<float>(4, 0.0f));
        CHECK(fields[1] == std::vector<float>(4, 0.0f));
        // Lifted 5/3: inside, and nearer zero than the rest-pose field.
        for (size_t i = 0; i < fields[2].size(); ++i) {
            CHECK(fields[2][i] > 0.0f && fields[2][i] < fields[3][i]);
        }
        // Unlifted: the rest-pose field 1 - d/3 at d = 0, 0.5, 1, 2.
        CHECK(fields[3].size() == 4 && fields[3][0] == 1.0f);
    }
    std::printf("%s: %zu field(s) equal the native evaluator's\n", name,
                fields.size());
}

// Bakes \p stage at the first of \p frames and plays the file through its
// inputs, collecting each frame's diagnostics; false with the first bake,
// open or Execute error.
static bool
_RunDiagnostics(const UsdStageRefPtr &stage, const std::vector<double> &frames,
                std::vector<std::vector<std::string>> *diagnostics,
                std::string *error, std::vector<std::string> *errors = nullptr)
{
    std::vector<uint8_t> bytes;
    {
        RigExecRigEvaluator evaluator(stage, _FindRig(stage));
        if (!RigExecTestBakeAt(evaluator, frames.front(), &bytes, error)) {
            return false;
        }
    }
    RigExecTestPlayer player;
    if (!player.Open(bytes, stage, error)) {
        return false;
    }
    for (double frame : frames) {
        std::string why;
        if (!player.Play(frame, &why)) {
            if (!errors) {
                *error = why;
                return false;
            }
            diagnostics->emplace_back();
            errors->push_back(why);
            continue;
        }
        diagnostics->push_back(player->GetDiagnostics());
        if (errors)
            errors->emplace_back();
    }
    return true;
}

static bool
_HasLine(const std::vector<std::string> &lines, const std::string &line)
{
    return std::find(lines.begin(), lines.end(), line) != lines.end();
}

struct _RangeChainOptions {
    // The base samples differ only in points [0, 100), and Moving stands
    // still.
    bool baseMovesInRangeZero = false;
    // M0 is weighted by a sparse static weight over points [0, 100).
    bool sparseFirst = false;
    // M1's inputs:defaultWeight leaves [0, 1] at frame 2 only.
    bool failMiddle = false;
    // The lattice's cage moves at frames 1 to 3.
    bool cageMoves = true;
    // The wires' curve moves at frames 1 to 3.
    bool curveMoves = true;
};

// A range-pipelined chain: matrix movers M0 (on Moving), M1 and M2 (on
// Still), a lattice blended in at 0.6, Half (a matrix mover on Still at a
// uniform 0.5: the dense envelope), WireDense (a wire at 0.5 with a dropoff:
// rest evaluations and the separate blend) and WireSparse (a wire under a
// sparse static weight naming points in the first two ranges only: the
// basis) move the \p count points of /Asset/Shape.points, a box inside the
// 2 x 2 x 3 cage; above the default 1024 points a vertex group
// (RIGEXEC_BAKED_GROUP_VERTS) all seven are cut into groups, ten for 10000
// points. A matrix mover on the three points of /Asset/Small.points runs as
// an op chain of one vertex group. The points hold a default, which Build counts, and samples at
// frames 1 to 3 that equal it unless \p options.baseMovesInRangeZero.
static UsdStageRefPtr
_RangeChainStage(size_t count, const _RangeChainOptions &options)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim moving = stage->DefinePrim(SdfPath("/Asset/Rig/Moving"),
                                             TfToken("RigExecControl"));
    for (int frame = 1; frame <= 3; ++frame) {
        moving.GetAttribute(TfToken("avars:tx"))
            .Set(options.baseMovesInRangeZero ? 1.0 : double(frame),
                 UsdTimeCode(frame));
    }
    const UsdPrim still = stage->DefinePrim(SdfPath("/Asset/Rig/Still"),
                                            TfToken("RigExecControl"));
    still.GetAttribute(TfToken("avars:ty")).Set(1.0);

    const SdfPath target("/Asset/Shape.points");
    VtVec3fArray points(count);
    for (size_t i = 0; i < count; ++i) {
        points[i] = GfVec3f(-0.9f + 0.075f * float(i % 25),
                            -0.9f + 0.09f * float((i / 25) % 20),
                            0.1f + 0.2f * float((i / 500) % 20));
    }
    UsdAttribute shapePoints =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Points"))
            .GetAttribute(TfToken("points"));
    shapePoints.Set(points);
    for (int frame = 1; frame <= 3; ++frame) {
        VtVec3fArray sample = points;
        if (options.baseMovesInRangeZero) {
            for (size_t i = 0; i < 100 && i < count; ++i) {
                sample[i][2] += 0.125f * float(frame);
            }
        }
        shapePoints.Set(sample, UsdTimeCode(frame));
    }

    // The cage at rest is its default; its middle layer widens per frame.
    const VtVec3fArray rest = {
        GfVec3f(-1, -1, 0), GfVec3f(1, -1, 0),  GfVec3f(-1, 1, 0),
        GfVec3f(1, 1, 0),   GfVec3f(-1, -1, 2), GfVec3f(1, -1, 2),
        GfVec3f(-1, 1, 2),  GfVec3f(1, 1, 2),   GfVec3f(-1, -1, 4),
        GfVec3f(1, -1, 4),  GfVec3f(-1, 1, 4),  GfVec3f(1, 1, 4)};
    const UsdPrim cage =
        stage->DefinePrim(SdfPath("/Asset/Cage"), TfToken("Points"));
    UsdAttribute cagePoints = cage.GetAttribute(TfToken("points"));
    cagePoints.Set(rest);
    for (int frame = 1; frame <= 3; ++frame) {
        VtVec3fArray posed = rest;
        if (options.cageMoves) {
            for (size_t k = 4; k < 8; ++k) {
                posed[k][0] *= 1.0f + 0.25f * float(frame);
                posed[k][1] *= 1.0f + 0.25f * float(frame);
            }
        }
        cagePoints.Set(posed, UsdTimeCode(frame));
    }

    const SdfPath small("/Asset/Small.points");
    stage->DefinePrim(small.GetPrimPath(), TfToken("Points"))
        .GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0), GfVec3f(0, 2, 0)});

    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto matrixMover = [&](const std::string &name, const SdfPath &moves,
                                 const UsdPrim &control) {
        const UsdPrim mover =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/" + name),
                              TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({moves});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({control.GetPath()});
        return mover;
    };
    const UsdPrim m0 = matrixMover("M0", target, moving);
    if (options.sparseFirst) {
        const UsdPrim weight = stage->DefinePrim(
            SdfPath("/Asset/Rig/Weights/Face"), TfToken("RigExecStaticWeight"));
        weight.CreateRelationship(TfToken("rigExec:weightTarget"), false)
            .SetTargets({target});
        weight
            .CreateAttribute(TfToken("rigExec:representation"),
                             SdfValueTypeNames->Token, false)
            .Set(TfToken("sparse"));
        VtIntArray indices(100);
        VtFloatArray values(100);
        for (int i = 0; i < 100; ++i) {
            indices[i] = i;
            values[i] = 0.25f + 0.0075f * float(i);
        }
        weight
            .CreateAttribute(TfToken("rigExec:indices"),
                             SdfValueTypeNames->IntArray, false)
            .Set(indices);
        weight
            .CreateAttribute(TfToken("rigExec:values"),
                             SdfValueTypeNames->FloatArray, false)
            .Set(values);
        weight
            .CreateAttribute(TfToken("rigExec:defaultWeight"),
                             SdfValueTypeNames->Float, false)
            .Set(0.0f);
        m0.CreateRelationship(TfToken("rigExec:weightObject"), false)
            .SetTargets({weight.GetPath()});
    } else {
        m0.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    }
    UsdAttribute m1Weight = matrixMover("M1", target, still)
                                .GetAttribute(TfToken("inputs:defaultWeight"));
    if (options.failMiddle) {
        m1Weight.Set(1.0f, UsdTimeCode(1.0));
        m1Weight.Set(2.0f, UsdTimeCode(2.0));
        m1Weight.Set(1.0f, UsdTimeCode(3.0));
    } else {
        m1Weight.Set(1.0f);
    }
    matrixMover("M2", target, still)
        .GetAttribute(TfToken("inputs:defaultWeight"))
        .Set(1.0f);
    matrixMover("Small", small, still)
        .GetAttribute(TfToken("inputs:defaultWeight"))
        .Set(1.0f);

    const UsdPrim lattice = stage->DefinePrim(
        SdfPath("/Asset/Rig/Movers/Lattice"), TfToken("RigExecLatticeMover"));
    lattice.ApplyAPI(TfToken("RigExecMoverAPI"));
    lattice.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
    lattice.GetRelationship(TfToken("rigExec:cage"))
        .SetTargets({cage.GetPath()});
    lattice.GetAttribute(TfToken("rigExec:basis")).Set(TfToken("bernstein"));
    lattice.GetAttribute(TfToken("rigExec:divisions")).Set(GfVec3i(2, 2, 3));
    lattice.GetAttribute(TfToken("inputs:defaultWeight")).Set(0.6f);

    matrixMover("Half", target, still)
        .GetAttribute(TfToken("inputs:defaultWeight"))
        .Set(0.5f);

    // The wires' curve: its second control point rises per frame.
    const UsdPrim curve =
        stage->DefinePrim(SdfPath("/Asset/Curve"), TfToken("NurbsCurves"));
    curve.GetAttribute(TfToken("curveVertexCounts")).Set(VtIntArray{2});
    curve.GetAttribute(TfToken("order")).Set(VtIntArray{2});
    curve.GetAttribute(TfToken("knots")).Set(VtDoubleArray{0, 0, 1, 1});
    UsdAttribute curvePoints = curve.GetAttribute(TfToken("points"));
    curvePoints.Set(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, 0, 0)});
    for (int frame = 1; frame <= 3; ++frame) {
        const float rise = options.curveMoves ? 0.25f * float(frame) : 0.0f;
        curvePoints.Set(
            VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, rise, 0.5f * rise)},
            UsdTimeCode(frame));
    }
    const UsdPrim bind =
        stage->DefinePrim(SdfPath("/Asset/Bind"), TfToken("Scope"));
    VtVec2fArray dense(count);
    for (size_t i = 0; i < count; ++i) {
        dense[i] = GfVec2f(float(i % 100) / 99.0f, 0.02f * float(i % 60));
    }
    bind.CreateAttribute(TfToken("dense"), SdfValueTypeNames->Float2Array)
        .Set(dense);
    // The sparse weight's points, every 97th from 0: ranges 0 and 1 only.
    VtIntArray named(40);
    VtFloatArray strengths(40);
    VtVec2fArray sparse(40);
    for (int i = 0; i < 40; ++i) {
        named[size_t(i)] = 97 * i;
        strengths[size_t(i)] = 0.5f + 0.0125f * float(i);
        sparse[size_t(i)] = GfVec2f(float(i) / 39.0f, 0.0f);
    }
    bind.CreateAttribute(TfToken("sparse"), SdfValueTypeNames->Float2Array)
        .Set(sparse);
    const UsdPrim wireWeight = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Wire"), TfToken("RigExecStaticWeight"));
    wireWeight.CreateRelationship(TfToken("rigExec:weightTarget"), false)
        .SetTargets({target});
    wireWeight
        .CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("sparse"));
    wireWeight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray, false)
        .Set(named);
    wireWeight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray, false)
        .Set(strengths);
    wireWeight
        .CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float, false)
        .Set(0.0f);
    const auto wireMover = [&](const std::string &name, const char *table) {
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers/" + name), TfToken("RigExecCurveMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetAttribute(TfToken("rigExec:mode")).Set(TfToken("wire"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:driverCurve"))
            .SetTargets({curve.GetPath()});
        mover.GetRelationship(TfToken("rigExec:bindCoordinates"))
            .SetTargets({bind.GetPath().AppendProperty(TfToken(table))});
        return mover;
    };
    const UsdPrim wireDense = wireMover("WireDense", "dense");
    wireDense.GetAttribute(TfToken("inputs:defaultWeight")).Set(0.5f);
    wireDense.GetAttribute(TfToken("inputs:dropoffDistance")).Set(1.0f);
    wireMover("WireSparse", "sparse")
        .CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({wireWeight.GetPath()});
    return stage;
}

// Range-pipelined chains play as the native program runs them -- points,
// ordered diagnostics and operation counts bit for bit -- with
// RIGEXEC_VERIFY_CHAIN_VERSIONS on, read at Open, which fails any run whose
// range or join versions and their points' bytes disagree on a change: a
// revision whose default weight stops frame 2 with an error in both, then
// recovers; base points that move in range 0 alone; and a sparse first
// mover whose other ranges pass through.
static void
TestRangeChainPlays()
{
    const std::string verifyCrt = _GetEnv("RIGEXEC_VERIFY_CHAIN_VERSIONS");
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    _SetEnv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    _RangeChainOptions failing;
    failing.failMiddle = true;
    const std::vector<double> frames = {1, 2, 3, 2, 1, 3};
    _TestStage("range chain stops and recovers",
               _RangeChainStage(10000, failing), frames, nullptr, false, false,
               {2.0});
    _RangeChainOptions base;
    base.baseMovesInRangeZero = true;
    _TestStage("range chain base moves in range 0",
               _RangeChainStage(10000, base), {1, 2, 3, 2, 1});
    _RangeChainOptions sparse;
    sparse.sparseFirst = true;
    _TestStage("range chain sparse first mover",
               _RangeChainStage(10000, sparse), {1, 2, 3, 1});
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    _SetEnv("RIGEXEC_VERIFY_CHAIN_VERSIONS", verifyCrt);

    // M1's default weight stops frame 2 with its error and nothing else;
    // every other mover, the wires and the dense matrix among them, applies.
    std::vector<std::vector<std::string>> diagnostics;
    std::vector<std::string> errors;
    std::string error;
    CHECK(_RunDiagnostics(_RangeChainStage(10000, failing), frames,
                          &diagnostics, &error, &errors));
    if (!error.empty()) {
        std::printf("range chain diagnostics: %s\n", error.c_str());
    }
    const std::string stop = "/Asset/Rig/Movers/M1: ";
    const std::string why =
        "MatrixDeform: a default weight is not finite or outside [0, 1]";
    CHECK(diagnostics.size() == frames.size() &&
          errors.size() == frames.size());
    for (size_t i = 0;
         i < diagnostics.size() && i < errors.size() && i < frames.size();
         ++i) {
        const bool stopped = errors[i].rfind(stop, 0) == 0 &&
                             errors[i].find(why) != std::string::npos;
        CHECK(stopped == (frames[i] == 2.0));
        CHECK(errors[i].empty() == (frames[i] != 2.0));
        for (const std::string &line : diagnostics[i]) {
            const bool other =
                line.rfind("MoverFailed ", 0) == 0 &&
                line.rfind("MoverFailed /Asset/Rig/Movers/M1:", 0) != 0;
            CHECK(!other);
            if (other) {
                std::printf("range chain frame %g: %s\n", frames[i],
                            line.c_str());
            }
        }
    }
}

// Open sets the Range role on exactly the file's Range revisions (unchunked,
// range_role, the chunks the chain's vertex groups: ten for 10000 points at
// the default 1024 per group, one for Small's three), each its own point
// source; and the groups cut off
// apart. M0's static sparse weight names points in group 0 alone, so M0 is
// gated to that group's one step, and WireSparse's (points 0 to 3783) to
// groups 0 to 3. At frame 2 M0's step runs and every revision after it in
// the chain runs its group 0 alone, while nothing before it runs.
static void
TestRangeChainRolesAndCutoff()
{
    const char *const name = "range chain roles and cutoff";
    _RangeChainOptions options;
    options.sparseFirst = true;
    options.cageMoves = false;
    options.curveMoves = false;
    const UsdStageRefPtr stage = _RangeChainStage(10000, options);
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator baker(stage, SdfPath("/Asset/Rig"));
        CHECK(RigExecTestBakeAt(baker, 1.0, &bytes, &error));
    }
    const std::unique_ptr<fb::RigExecWireFile> file = RigExecTestUnpack(bytes);
    RigExecTestPlayer player;
    const bool opened =
        file && file->geometry && player.Open(bytes, stage, &error);
    CHECK(opened);
    if (!opened) {
        std::printf("%s: FAILED (%s)\n", name, error.c_str());
        return;
    }
    const fb::RigExecWireDomainGeometry &geometry = *file->geometry;
    // Each cut revision's mover, by its position in its chain.
    std::map<std::string, size_t> position;
    size_t ranges = 0, wholes = 0, oneGroup = 0;
    for (const fb::RigExecWireChain &chain : geometry.chains) {
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const fb::RigExecWireRevision &revision = chain.revisions[r];
            const std::string mover =
                RigExecFormatPathText(*file, revision.moverPath);
            const bool expected = RigExecFormatIsRangeRevision(revision);
            bool role = !expected, own = !expected;
            CHECK(player->GetRangeRoleForTesting(mover, &role, &own));
            CHECK(role == expected && own == expected);
            if (expected && revision.chunks.size() == 1) {
                ++oneGroup;
            } else if (expected) {
                ++ranges;
                CHECK(revision.chunks.size() == 10);
                position[mover] = r;
            } else {
                ++wholes;
            }
        }
    }
    // M0, M1, M2, the lattice, Half and the two wires are cut; Small's
    // matrix runs as an op chain over one group.
    CHECK(ranges == 7 && wholes == 0 && oneGroup == 1);
    // The group steps each cut revision has: one per written group.
    std::map<std::string, std::set<int>> parts;
    for (size_t s = 0; s < file->steps.size(); ++s) {
        const fb::RigExecWireStep &step = file->steps[s];
        for (const auto &[revision, part] : _GroupStepsOf(*file, step)) {
            const auto &at = geometry.revisionIndex[size_t(revision)];
            parts[RigExecFormatPathText(*file, geometry.chains[size_t(at.first)]
                                                   .revisions[size_t(at.second)]
                                                   .moverPath)]
                .insert(part);
        }
    }
    CHECK(parts["/Asset/Rig/Movers/M0"] == std::set<int>({0}));
    CHECK(parts["/Asset/Rig/Movers/WireSparse"] == std::set<int>({0, 1, 2, 3}));
    for (const char *ungated : {"M1", "M2", "Half"}) {
        CHECK(parts[std::string("/Asset/Rig/Movers/") + ungated].size() == 10);
    }
    // The lattice and the wires run in M2's range steps: one segment of
    // their op chain, storing each member's groups.
    CHECK(parts["/Asset/Rig/Movers/Lattice"] == parts["/Asset/Rig/Movers/M2"]);
    CHECK(parts["/Asset/Rig/Movers/WireDense"].size() == 10);
    const auto first = position.find("/Asset/Rig/Movers/M0");
    CHECK(first != position.end());
    if (ranges != 7 || first == position.end()) {
        std::printf("%s: FAILED (%zu cut revision(s))\n", name, ranges);
        return;
    }

    CHECK(player.Play(1.0, &error));
    CHECK(player.Play(2.0, &error));
    size_t checked = 0;
    for (size_t s = 0; s < file->steps.size(); ++s) {
        const fb::RigExecWireStep &step = file->steps[s];
        int32_t revision = 0;
        int part = 0;
        if (!_GroupStep(*file, step, &revision, &part)) {
            continue;
        }
        const auto &at = geometry.revisionIndex[size_t(revision)];
        const std::string mover =
            RigExecFormatPathText(*file, geometry.chains[size_t(at.first)]
                                             .revisions[size_t(at.second)]
                                             .moverPath);
        const auto found = position.find(mover);
        if (found == position.end()) {
            continue;
        }
        const bool want = found->second == first->second ||
                          (found->second > first->second && part == 0);
        const bool ran = player->GetStepRanForTesting(s);
        CHECK(ran == want);
        if (ran != want) {
            std::printf("%s: %s range %d %s at frame 2\n", name, mover.c_str(),
                        part, ran ? "ran" : "did not run");
        }
        ++checked;
    }
    // 1 + 4 gated steps, 6 of the dense wire and 10 for each of the other
    // three.
    CHECK(checked == 41);
    std::printf("%s: %zu group step(s) checked\n", name, checked);
}

// Holds an environment knob for a scope, restoring it on exit, in both
// environments: Build reads the baked program's knobs through TfGetenv, the
// runtime's Open through std::getenv, so a bake and a playback inside the
// scope both see it.
struct _ScopedEnv {
    _ScopedEnv(const char *name, const char *value)
        : _name(name), _old(TfGetenv(name)), _oldCrt(_GetEnv(name))
    {
        TfSetenv(_name, value);
        _SetEnv(name, value);
    }
    ~_ScopedEnv()
    {
        if (_old.empty()) {
            TfUnsetenv(_name);
        } else {
            TfSetenv(_name, _old);
        }
        _SetEnv(_name.c_str(), _oldCrt);
    }
    _ScopedEnv(const _ScopedEnv &) = delete;
    _ScopedEnv &operator=(const _ScopedEnv &) = delete;
    std::string _name;
    std::string _old;
    std::string _oldCrt;
};

struct _GroupChainOptions {
    // Every control but J3 stands still; J3 moves at every frame.
    bool onlyJ3 = false;
    // Middle's inputs:defaultWeight leaves [0, 1] at frame 2 only.
    bool failMiddle = false;
};

// A chain of 64 points that, under RIGEXEC_BAKED_GROUP_VERTS=8, is cut into eight vertex groups of eight
// points: Blend, a target-space blend shape (Range); Linear, a classicLinear
// skin whose point i follows joint J(i / 8) alone, so that group g's key is
// {g} (a Range skin); Gated, a matrix mover under a static sparse weight
// with a zero default over points 1 to 5, all in group 0 (Range, gated to
// group 0); Middle, a full-strength matrix mover (Range); and Dual, a
// dualQuaternion skin on Root (Whole: eight keyed speculative chunks).
// J3 moves at frames 1 to 3; the other animated controls and the blend
// weight move too unless \p options.onlyJ3.
static UsdStageRefPtr
_GroupChainStage(const _GroupChainOptions &options)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetStartTimeCode(1.0);
    stage->SetEndTimeCode(3.0);
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Controls"), TfToken("Scope"));
    const bool all = !options.onlyJ3;
    // A control whose avar takes \p values at frames 1 to 3 when
    // \p animated, else holds \p values[0] as its default.
    const auto control = [&](const std::string &name, const char *avar,
                             const std::array<double, 3> &values,
                             bool animated) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Controls/" + name), TfToken("RigExecControl"));
        const UsdAttribute attribute =
            prim.CreateAttribute(TfToken(avar), SdfValueTypeNames->Double);
        if (!animated) {
            attribute.Set(values[0]);
            return prim;
        }
        for (size_t f = 0; f < values.size(); ++f) {
            attribute.Set(values[f], UsdTimeCode(double(f + 1)));
        }
        return prim;
    };
    const UsdPrim root = control("Root", "avars:tx", {0.5, 1.0, 1.5}, all);
    const UsdPrim gate = control("Gate", "avars:tz", {0.25, 0.75, -0.5}, all);
    const UsdPrim still = control("Still", "avars:ty", {1.0, 1.0, 1.0}, false);
    SdfPathVector joints;
    for (int j = 0; j < 8; ++j) {
        const double ty = 0.25 * double(j);
        joints.push_back(control("J" + std::to_string(j), "avars:ty",
                                 {ty, ty + 0.5, ty - 0.5}, j == 3)
                             .GetPath());
    }

    const SdfPath target("/Asset/Geom/Body.points");
    VtVec3fArray points(64), lifted(64);
    for (size_t i = 0; i < points.size(); ++i) {
        points[i] = GfVec3f(0.125f * float(i % 8), 0.25f * float(i / 8),
                            0.0625f * float(i % 5));
        lifted[i] =
            points[i] + GfVec3f(0.0f, 0.0f, 0.5f + 0.03125f * float(i % 4));
    }
    stage->DefinePrim(target.GetPrimPath(), TfToken("Points"))
        .GetAttribute(TfToken("points"))
        .Set(points);
    stage->DefinePrim(SdfPath("/Asset/Targets/Lifted"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(lifted);

    const UsdPrim input = stage->DefinePrim(
        SdfPath("/Asset/Rig/BlendInputs/Lift"), TfToken("RigExecBlendInput"));
    const UsdAttribute weight = input.GetAttribute(TfToken("inputs:weight"));
    if (all) {
        weight.Set(0.25f, UsdTimeCode(1.0));
        weight.Set(0.5f, UsdTimeCode(2.0));
        weight.Set(0.75f, UsdTimeCode(3.0));
    } else {
        weight.Set(0.5f);
    }
    const UsdPrim sample =
        stage->DefinePrim(input.GetPath().AppendChild(TfToken("Full")),
                          TfToken("RigExecBlendSample"));
    sample.CreateRelationship(TfToken("rigExec:targetPoints"))
        .SetTargets({SdfPath("/Asset/Targets/Lifted.points")});
    sample.GetAttribute(TfToken("rigExec:activation")).Set(1.0f);
    input.CreateRelationship(TfToken("rigExec:samples"))
        .SetTargets({sample.GetPath()});

    const UsdPrim face = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Face"),
                                           TfToken("RigExecStaticWeight"));
    face.CreateRelationship(TfToken("rigExec:weightTarget"), false)
        .SetTargets({target});
    face.CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("sparse"));
    face.CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray, false)
        .Set(VtIntArray{1, 2, 3, 4, 5});
    face.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray, false)
        .Set(VtFloatArray{0.25f, 0.5f, 0.75f, 1.0f, 0.5f});
    face.CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float, false)
        .Set(0.0f);

    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto mover = [&](const char *name, const char *type) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken(type));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    // A skin of every point on \p influences, point i on influence
    // \p indexOf(i) at full weight.
    const auto skin = [&](const char *name, const char *method,
                          const SdfPathVector &influences,
                          const std::function<int(size_t)> &indexOf) {
        const UsdPrim prim = mover(name, "RigExecSkinMover");
        prim.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        prim.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets(influences);
        prim.CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(1);
        prim.CreateAttribute(TfToken("rigExec:skinningMethod"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(method));
        VtIntArray indices(points.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            indices[i] = indexOf(i);
        }
        prim.CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        prim.CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(VtFloatArray(points.size(), 1.0f));
    };

    const UsdPrim blend = mover("Blend", "RigExecBlendShapeMover");
    blend.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    blend.CreateRelationship(TfToken("rigExec:blendInputs"))
        .SetTargets({input.GetPath()});
    skin("Linear", "classicLinear", joints,
         [](size_t i) { return int(i / 8); });
    const UsdPrim gated = mover("Gated", "RigExecMatrixMover");
    gated.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({gate.GetPath()});
    gated.CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({face.GetPath()});
    const UsdPrim middle = mover("Middle", "RigExecMatrixMover");
    middle.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({still.GetPath()});
    UsdAttribute middleWeight =
        middle.GetAttribute(TfToken("inputs:defaultWeight"));
    if (options.failMiddle) {
        middleWeight.Set(1.0f, UsdTimeCode(1.0));
        middleWeight.Set(2.0f, UsdTimeCode(2.0));
        middleWeight.Set(1.0f, UsdTimeCode(3.0));
    } else {
        middleWeight.Set(1.0f);
    }
    skin("Dual", "dualQuaternion", {root.GetPath()}, [](size_t) { return 0; });
    // Keep the mixed-role fixture's DQ method changeable.
    const auto method = stage->GetAttributeAtPath(
        SdfPath("/Asset/Rig/Movers/Dual.rigExec:skinningMethod"));
    method.Set(TfToken("dualQuaternion"), UsdTimeCode(1));
    method.Set(TfToken("dualQuaternion"), UsdTimeCode(3));
    return stage;
}

// A chain with vertex groups plays as the native program runs it -- points
// and ordered diagnostics bit for bit -- under RIGEXEC_VERIFY_CHAIN_VERSIONS,
// which fails any run whose group, join or fuse versions and their bytes
// disagree on a change: Middle passes through at frame 2 and recovers, and
// the Range skin, the target blend, the gated mover and the Whole skin move
// around it; and with J3 alone moving.
static void
TestGroupChainPlays()
{
    const _ScopedEnv groups("RIGEXEC_BAKED_GROUP_VERTS", "8");
    const _ScopedEnv verify("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    _GroupChainOptions failing;
    failing.failMiddle = true;
    _TestStage("group chain stops and recovers", _GroupChainStage(failing),
               {1, 2, 3, 2, 1, 3}, nullptr,
               /*staticClass=*/false, /*exportRoles=*/true, {2.0});
    _GroupChainOptions one;
    one.onlyJ3 = true;
    _TestStage("group chain moves one joint", _GroupChainStage(one),
               {1, 2, 3, 1}, nullptr, /*staticClass=*/false,
               /*exportRoles=*/true);
}

// A 12 x 12 grid of quads under Gated (a matrix mover on Moving, tx 1, 2, 3
// at frames 1-3, weighted to row 0 alone), a Smooth mover, a second Smooth
// or, with \p mush, a delta mush of three iterations, and After (a matrix
// mover on Still), in that order. With \p afterFails, After's default
// weight is 2 at frame 2.
static UsdStageRefPtr
_SmoothChainStage(bool mush = false, bool afterFails = false)
{
    constexpr int kFrames = 3, kSide = 12;
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim moving = stage->DefinePrim(SdfPath("/Asset/Rig/Moving"),
                                             TfToken("RigExecControl"));
    const UsdPrim still = stage->DefinePrim(SdfPath("/Asset/Rig/Still"),
                                            TfToken("RigExecControl"));
    still.GetAttribute(TfToken("avars:ty")).Set(1.0);
    for (int frame = 1; frame <= kFrames; ++frame) {
        moving.GetAttribute(TfToken("avars:tx"))
            .Set(double(frame), UsdTimeCode(frame));
    }
    const SdfPath target("/Asset/Shape.points");
    VtVec3fArray points(size_t(kSide * kSide));
    VtIntArray counts, indices;
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            points[size_t(y * kSide + x)] =
                GfVec3f(0.25f * float(x), 0.125f * float(y),
                        0.1f * float((x * 7 + y * 3) % 11));
            if (x + 1 < kSide && y + 1 < kSide) {
                const int a = y * kSide + x;
                counts.push_back(4);
                for (const int v : {a, a + 1, a + kSide + 1, a + kSide}) {
                    indices.push_back(v);
                }
            }
        }
    }
    const UsdPrim mesh =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Mesh"));
    mesh.GetAttribute(TfToken("points")).Set(points);
    mesh.GetAttribute(TfToken("faceVertexCounts")).Set(counts);
    mesh.GetAttribute(TfToken("faceVertexIndices")).Set(indices);
    VtIntArray named(static_cast<size_t>(kSide));
    for (int i = 0; i < kSide; ++i) {
        named[size_t(i)] = i;
    }
    const UsdPrim weight = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/RowZero"), TfToken("RigExecStaticWeight"));
    weight.CreateRelationship(TfToken("rigExec:weightTarget"), false)
        .SetTargets({target});
    weight
        .CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token, false)
        .Set(TfToken("sparse"));
    weight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray, false)
        .Set(named);
    weight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray, false)
        .Set(VtFloatArray(named.size(), 1.0f));
    weight
        .CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float, false)
        .Set(0.0f);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto mover = [&](const char *name, const char *type) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken(type));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    // Authored last to first: discovery runs siblings bottom to top.
    const UsdPrim after = mover("After", "RigExecMatrixMover");
    after.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({still.GetPath()});
    after.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    if (afterFails) {
        for (int frame = 1; frame <= kFrames; ++frame) {
            after.GetAttribute(TfToken("inputs:defaultWeight"))
                .Set(frame == 2 ? 2.0f : 1.0f, UsdTimeCode(frame));
        }
    }
    if (mush) {
        mover("Mush", "RigExecDeltaMushMover")
            .CreateAttribute(TfToken("inputs:iterations"),
                             SdfValueTypeNames->Int)
            .Set(3);
    } else {
        mover("SmoothTwice", "RigExecSmoothMover");
    }
    mover("SmoothOnce", "RigExecSmoothMover");
    const UsdPrim gated = mover("Gated", "RigExecMatrixMover");
    gated.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({moving.GetPath()});
    gated.CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({weight.GetPath()});
    return stage;
}

// The smooth chain's Range smooths, each group reading its halo groups
// (the second's written by the first), play bit for bit with the native
// program under RIGEXEC_VERIFY_CHAIN_VERSIONS, with groups of eight points
// that every grid row crosses.
static void
TestSmoothChainPlays()
{
    const _ScopedEnv groups("RIGEXEC_BAKED_GROUP_VERTS", "8");
    const _ScopedEnv verify("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    _TestStage("smooth chain reads its halo", _SmoothChainStage(),
               {1, 2, 3, 2, 1, 3}, nullptr, /*staticClass=*/false,
               /*exportRoles=*/true);
    _TestStage("delta mush chain reads its region", _SmoothChainStage(true),
               {1, 2, 3, 2, 1, 3}, nullptr, /*staticClass=*/false,
               /*exportRoles=*/true);
}

// After shares the range chain segment of the Smooth or the delta mush
// before it, which it reads point by point: its op error at frame 2 names
// After, not the segment's first mover, in native, frozen and runtime
// evaluation alike, and the next frame recovers.
static void
TestSharedSegmentErrorNamesItsMover()
{
    const _ScopedEnv groups("RIGEXEC_BAKED_GROUP_VERTS", "8");
    for (const bool mush : {false, true}) {
        const UsdStageRefPtr stage = _SmoothChainStage(mush, true);
        const std::string name =
            mush ? "delta mush segment error" : "smooth segment error";
        _TestStage(name, stage, {1, 2, 3}, nullptr, /*staticClass=*/false,
                   /*exportRoles=*/true, {2.0});
        RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
        evaluator.SetBakedRoleMode(RigExecBakedRoleMode::Export);
        CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
        const RigExecRigPose failed = evaluator.Evaluate(UsdTimeCode(2));
        const std::string first =
            failed.diagnostics.empty() ? "" : failed.diagnostics.front();
        const bool named = !failed.valid &&
                           first.rfind("/Asset/Rig/Movers/After: ", 0) == 0 &&
                           first.find("default weight") != std::string::npos;
        if (!named)
            std::printf("%s: native said '%s'\n", name.c_str(), first.c_str());
        CHECK(named);
        std::string why;
        CHECK(RigExecFrozenFailsAsLive(&evaluator, UsdTimeCode(2), &why));
        if (!why.empty())
            std::printf("%s: frozen %s\n", name.c_str(), why.c_str());
        CHECK(evaluator.Evaluate(UsdTimeCode(3)).valid);
    }
}

// The file's format-20 roles as Open reads them, and the per-group cutoff.
// Blend, Linear, Gated and Middle are Range (unchunked, the eight groups),
// Linear's chunk g keyed {g}; Gated has its group 0 step alone; Dual, which
// reads its layout per frame, is a whole skin op member. J3 moves
// group 3's points alone, so at frame 2 Linear runs its group 3 step and
// every revision after it in the chain its group 3 step (Gated has none),
// and nothing before Linear runs.
static void
TestGroupChainRolesAndCutoff()
{
    const char *const name = "group chain roles and cutoff";
    const _ScopedEnv groups("RIGEXEC_BAKED_GROUP_VERTS", "8");
    _GroupChainOptions options;
    options.onlyJ3 = true;
    const UsdStageRefPtr stage = _GroupChainStage(options);
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator baker(stage, SdfPath("/Asset/Rig"));
        CHECK(RigExecTestBakeAt(baker, 1.0, &bytes, &error));
    }
    const std::unique_ptr<fb::RigExecWireFile> file = RigExecTestUnpack(bytes);
    RigExecTestPlayer player;
    const bool opened =
        file && file->geometry && player.Open(bytes, stage, &error);
    CHECK(opened);
    if (!opened) {
        std::printf("%s: FAILED (%s)\n", name, error.c_str());
        return;
    }
    const fb::RigExecWireDomainGeometry &geometry = *file->geometry;
    const std::string movers = "/Asset/Rig/Movers/";
    // Each mover's chain position, revision and revision id.
    std::map<std::string, size_t> position;
    std::map<std::string, const fb::RigExecWireRevision *> revisionOf;
    size_t body = 0;
    for (size_t id = 0; id < geometry.revisionIndex.size(); ++id) {
        const auto &at = geometry.revisionIndex[id];
        const fb::RigExecWireRevision &revision =
            geometry.chains[size_t(at.first)].revisions[size_t(at.second)];
        const std::string mover =
            RigExecFormatPathText(*file, revision.moverPath);
        if (mover.rfind(movers, 0) != 0) {
            continue;
        }
        position[mover] = size_t(at.second);
        revisionOf[mover] = &revision;
        body = size_t(at.first);
    }
    CHECK(position.size() == 5);
    if (position.size() != 5) {
        std::printf("%s: FAILED (%zu mover(s))\n", name, position.size());
        return;
    }
    CHECK(RigExecFormatChainGroups(*file, body) == 8);
    for (const char *range : {"Blend", "Linear", "Gated", "Middle"}) {
        const std::string mover = movers + range;
        const fb::RigExecWireRevision &revision = *revisionOf[mover];
        CHECK(RigExecFormatIsRangeRevision(revision) &&
              revision.chunks.size() == 8);
        bool role = false, own = false;
        CHECK(player->GetRangeRoleForTesting(mover, &role, &own) && role &&
              own);
    }
    const fb::RigExecWireRevision &linear = *revisionOf[movers + "Linear"];
    CHECK(RigExecFormatIsKeyedRevision(linear));
    for (size_t g = 0; g < linear.chunks.size(); ++g) {
        CHECK(linear.chunks[g].key == std::vector<int32_t>{int32_t(g)});
    }
    // Dual reads its layout per frame: a whole skin op member.
    const fb::RigExecWireRevision &dual = *revisionOf[movers + "Dual"];
    CHECK(RigExecFormatIsRangeRevision(dual) && dual.wholeRole &&
          dual.chunks.size() == 8);
    {
        bool role = false, own = false;
        CHECK(player->GetRangeRoleForTesting(movers + "Dual", &role, &own) &&
              role && own);
    }
    // One step per written group: Gated has group 0's alone.
    std::map<std::string, std::set<int>> parts;
    for (const fb::RigExecWireStep &step : file->steps) {
        for (const auto &[revision, part] : _GroupStepsOf(*file, step)) {
            const auto &at = geometry.revisionIndex[size_t(revision)];
            parts[RigExecFormatPathText(*file, geometry.chains[size_t(at.first)]
                                                   .revisions[size_t(at.second)]
                                                   .moverPath)]
                .insert(part);
        }
    }
    CHECK(parts[movers + "Gated"] == std::set<int>({0}));
    for (const char *every : {"Blend", "Linear", "Middle"}) {
        CHECK(parts[movers + every].size() == 8);
    }

    CHECK(player.Play(1.0, &error));
    CHECK(player.Play(2.0, &error));
    {
        // The native program in the bake's role mode runs the same revision
        // steps at frame 2.
        RigExecRigEvaluator native(stage, SdfPath("/Asset/Rig"));
        native.SetBakedRoleMode(RigExecBakedRoleMode::Export);
        CHECK(native.Evaluate(1.0).valid && native.Evaluate(2.0).valid);
        CHECK(_NativeRevisionSteps(native) ==
              _RuntimeRevisionSteps(*file, player.Reader()));
    }
    const size_t linearAt = position[movers + "Linear"];
    size_t checked = 0;
    for (size_t s = 0; s < file->steps.size(); ++s) {
        const fb::RigExecWireStep &step = file->steps[s];
        std::vector<std::pair<int32_t, int>> pairs = _GroupStepsOf(*file, step);
        const bool group = !pairs.empty();
        if (!group)
            pairs.emplace_back(step.object, 0);
        for (const auto &[revision, part] : pairs) {
            if (!group || revision < 0 ||
                size_t(revision) >= geometry.revisionIndex.size()) {
                continue;
            }
            const auto &at = geometry.revisionIndex[size_t(revision)];
            const std::string mover =
                RigExecFormatPathText(*file, geometry.chains[size_t(at.first)]
                                                 .revisions[size_t(at.second)]
                                                 .moverPath);
            const auto found = position.find(mover);
            if (found == position.end()) {
                continue;
            }
            if (mover == movers + "Dual")
                continue;
            const bool want = found->second >= linearAt && part == 3;
            const bool ran = player->GetStepRanForTesting(s);
            CHECK(ran == want);
            if (ran != want) {
                std::printf("%s: %s %s %d %s at frame 2\n", name, mover.c_str(),
                            "group", part, ran ? "ran" : "did not run");
            }
            ++checked;
        }
    }
    // 8 + 8 + 1 + 8 group steps.
    CHECK(checked == 25);
    std::printf("%s: %zu step(s) checked\n", name, checked);
}

// The epilogue shares each published array with its producer: the weight
// field and the moved points maps hold handles, so publishing copies no
// values (the reader API copies once).
static void
TestEpilogueSharesPublications()
{
    static_assert(std::is_same<decltype(RrWeightFieldPublish::weights),
                               RrRetainedArray<float>>::value,
                  "a published weight field shares its producer's array");
    static_assert(std::is_same<decltype(RrStore::movedProperties)::mapped_type,
                               RrRetainedArray<RrVec3f>>::value,
                  "published points share their producer's array");
    RrRetainedArray<float> field;
    field.Write().assign(4, 0.5f);
    RrWeightFieldPublish published;
    published.weights = field;
    CHECK(published.weights.data() == field.data());
    RrRetainedArray<RrVec3f> result;
    std::vector<RrVec3f> spare(3, RrVec3f(1, 2, 3));
    result.swap(spare);
    std::map<uint32_t, RrRetainedArray<RrVec3f>> moved;
    moved[7] = result;
    CHECK(moved[7].data() == result.data());
    // The producer's next swap leaves the publication its own bytes.
    std::vector<RrVec3f> next(3, RrVec3f(4, 5, 6));
    result.swap(next);
    CHECK(moved[7].Read()[0] == RrVec3f(1, 2, 3));
    CHECK(result.Read()[0] == RrVec3f(4, 5, 6));
}

// The combine's strength 2 lifts its packet past 1 under its strict range
// policy: the packet is a declared input of the current-phase revision, so
// every frame stops with the packet's error and the rig does not bake. The
// sphere's placement is a pose frame, so Build cannot fold the packet.
static void
TestCurrentPhaseFailure()
{
    const char *const name = "current phase, failed resolve";
    const UsdStageRefPtr stage = _CurrentPhaseThroughCombineStage(2.0f);
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    for (const double frame : {1.0, 4.0}) {
        const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(!pose.valid);
        CHECK(std::any_of(
            pose.diagnostics.begin(), pose.diagnostics.end(),
            [](const std::string &line) {
                return line.rfind("/Asset/Rig/Weights/Wrapped: node ", 0) ==
                           0 &&
                       line.find("CombineWeights: a weight is "
                                 "not finite or outside [0, 1]") !=
                           std::string::npos;
            }));
    }
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(!RigExecTestBakeAt(evaluator, 1, &bytes, &error));
    std::printf("%s: checked\n", name);
}

// The combine over the painted Full weight (1 everywhere) instead of the
// sphere: every input is an authored constant, so strength 2 is refused at
// Build in every evaluator. Keyed or dragged to 2 it fails at run time.
static void
TestConstantCombineFailure()
{
    const char *const name = "constant combine, strength 2";
    const auto stageWith = [](float strength) {
        const UsdStageRefPtr stage = _CurrentPhaseThroughCombineStage(strength);
        stage->GetPrimAtPath(SdfPath("/Asset/Rig/Weights/Wrapped"))
            .GetRelationship(TfToken("rigExec:inputWeights"))
            .SetTargets({SdfPath("/Asset/Rig/Weights/Full")});
        return stage;
    };
    const std::string refused = "/Asset/Rig/Weights/Wrapped: a weight is not "
                                "finite or outside [0, 1] at every frame";
    const auto names = [&](const std::vector<std::string> &lines) {
        return std::any_of(lines.begin(), lines.end(),
                           [&](const std::string &line) {
                               return line.find(refused) != std::string::npos;
                           });
    };
    const auto ranFailed = [](const RigExecRigPose &pose) {
        return !pose.valid &&
               std::any_of(pose.diagnostics.begin(), pose.diagnostics.end(),
                           [](const std::string &line) {
                               return line.rfind("/Asset/Rig/Weights/Wrapped: "
                                                 "node ",
                                                 0) == 0;
                           });
    };
    {
        const UsdStageRefPtr stage = stageWith(2.0f);
        RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
        for (const double frame : {1.0, 4.0}) {
            const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(frame));
            CHECK(!pose.valid && names(pose.diagnostics) && !ranFailed(pose));
            if (!names(pose.diagnostics)) {
                for (const std::string &line : pose.diagnostics)
                    std::printf("%s: frame %g: %s\n", name, frame,
                                line.c_str());
            }
        }
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(!RigExecFreezeProgram(evaluator, &frozen, &error));
        std::vector<uint8_t> bytes;
        CHECK(!RigExecTestBakeAt(evaluator, 1, &bytes, &error));
    }
    {
        // Keyed: frame 1 runs, frame 4 fails when it runs.
        const UsdStageRefPtr stage = stageWith(1.0f);
        const UsdAttribute strength =
            stage->GetPrimAtPath(SdfPath("/Asset/Rig/Weights/Wrapped"))
                .CreateAttribute(TfToken("inputs:strength"),
                                 SdfValueTypeNames->Float);
        strength.Set(1.0f, UsdTimeCode(1.0));
        strength.Set(2.0f, UsdTimeCode(4.0));
        RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        CHECK(ranFailed(evaluator.Evaluate(UsdTimeCode(4.0))));
        CHECK(evaluator.IsBakeable(nullptr));
    }
    {
        // Dragged from the authored 1 to 2: that frame fails when it runs.
        const UsdStageRefPtr stage = stageWith(1.0f);
        const UsdPrim wrapped =
            stage->GetPrimAtPath(SdfPath("/Asset/Rig/Weights/Wrapped"));
        wrapped
            .CreateAttribute(TfToken("inputs:strength"),
                             SdfValueTypeNames->Float)
            .Set(1.0f);
        RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        RigExecValueOverride drag;
        drag.prim = wrapped.GetPath();
        drag.attribute = TfToken("inputs:strength");
        drag.value = VtValue(2.0f);
        evaluator.SetInteractiveOverrides({drag});
        CHECK(ranFailed(evaluator.Evaluate(UsdTimeCode(1.0))));
        evaluator.SetInteractiveOverrides({});
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    }
    std::printf("%s: checked\n", name);
}

// The same combine with inputs:strength keyed 1 through frame 3 and 2 at
// frame 4: frames 1 to 3 run and match the .rigexec bit for bit, frame 4
// alone stops with the packet's error in both, and frame 3 recovers.
static void
TestCurrentPhaseFailureBoundary()
{
    const char *const name = "current phase, keyed strength";
    const UsdStageRefPtr stage = _CurrentPhaseThroughCombineStage();
    const UsdAttribute strength =
        stage->GetPrimAtPath(SdfPath("/Asset/Rig/Weights/Wrapped"))
            .CreateAttribute(TfToken("inputs:strength"),
                             SdfValueTypeNames->Float);
    strength.Set(1.0f, UsdTimeCode(1.0));
    strength.Set(1.0f, UsdTimeCode(3.0));
    strength.Set(2.0f, UsdTimeCode(4.0));
    _TestStage(name, stage, {1.0, 2.0, 3.0});
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(RigExecTestBakeAt(evaluator, 1, &bytes, &error));
    RigExecTestPlayer player;
    CHECK(player.Open(bytes, stage, &error));
    size_t failed = 0;
    for (const double frame : {1.0, 2.0, 3.0, 4.0, 3.0}) {
        const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(frame));
        std::string played;
        const bool ran = player.Play(frame, &played);
        if (frame == 4.0) {
            ++failed;
            CHECK(!pose.valid && !ran);
            CHECK(pose.diagnostics.size() == 2 &&
                  pose.diagnostics[0] == played &&
                  pose.diagnostics[1] ==
                      "native program did not complete generation");
            CHECK(played.rfind("/Asset/Rig/Weights/Wrapped: node ", 0) == 0 &&
                  played.find(" (rig:CombineWeights) failed: CombineWeights: "
                              "a weight is not finite or outside [0, 1]") !=
                      std::string::npos);
            continue;
        }
        CHECK(pose.valid && ran && pose.diagnostics.empty());
        const auto want = ReadFrame(pose).movedProperties.find(
            SdfPath("/Asset/Geom/M.points"));
        const auto &moved = player.Reader().GetPoints();
        const auto got = std::find_if(
            moved.begin(), moved.end(), [](const RigExecRuntimePoints &p) {
                return p.path == "/Asset/Geom/M.points";
            });
        CHECK(want != ReadFrame(pose).movedProperties.end() &&
              got != moved.end());
        if (want == ReadFrame(pose).movedProperties.end() || got == moved.end())
            continue;
        const VtVec3fArray &points = want->second.Get<VtVec3fArray>();
        const std::vector<RrVec3f> &read = got->points.Vector();
        CHECK(read.size() == points.size() &&
              std::memcmp(read.data(), points.cdata(),
                          points.size() * sizeof(GfVec3f)) == 0);
    }
    CHECK(failed == 1);
    std::printf("%s: frame 4 fails alone, in both\n", name);
}

// A current-phase combine over the three volume kinds, each read where the
// oracle reads it: a `preceding` sphere with per-axis and signed scales
// (in-flight samples), a plane that samples the authored mesh (the static
// sample points), and a `preceding` curve weight (the static curve
// points). The lift moves the points in flight from 1.5 at frame 1 to 0 at
// frame 4.
struct _MixOptions {
    const char *mode = "max";
    const char *bounds = "unbounded";
    const char *axis = "x";
    /// The plane samples a separate Points prim whose points are keyed.
    bool animatedSampler = false;
    /// The plane's rigExec:sampleSource names that Points prim itself, not
    /// its points attribute.
    bool samplerPrim = false;
    /// The curve's points are keyed.
    bool animatedCurve = false;
};

static UsdStageRefPtr
_VolumeMixStage(const _MixOptions &options)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const SdfPath target("/Asset/Geom/M.points");
    const VtVec3fArray rest{
        GfVec3f(0, 0, 0),          GfVec3f(0.5f, 0.25f, 0),
        GfVec3f(-1, -0.5f, 0.25f), GfVec3f(2, 0, -0.5f),
        GfVec3f(0.25f, 1, 0.5f),   GfVec3f(-0.5f, 0.5f, -1)};
    stage->DefinePrim(SdfPath("/Asset/Geom/M"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(rest);
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto place = [](const UsdPrim &prim, double tx, double ty,
                          double tz) {
        const char *const names[3] = {"avars:tx", "avars:ty", "avars:tz"};
        const double at[3] = {tx, ty, tz};
        for (int k = 0; k < 3; ++k) {
            prim.CreateAttribute(TfToken(names[k]), SdfValueTypeNames->Double)
                .Set(at[k]);
        }
    };
    const auto setFloat = [](const UsdPrim &prim, const char *name, float v) {
        prim.CreateAttribute(TfToken(name), SdfValueTypeNames->Float).Set(v);
    };
    const auto setToken = [](const UsdPrim &prim, const char *name,
                             const char *v) {
        prim.CreateAttribute(TfToken(name), SdfValueTypeNames->Token)
            .Set(TfToken(v));
    };
    const auto preceding = [&](const UsdPrim &prim) {
        prim.CreateRelationship(TfToken("rigExec:weightTarget"))
            .SetTargets({target});
        prim.GetRelationship(TfToken("rigExec:weightTarget"))
            .SetMetadata(TfToken("rigExecReadPhase"), std::string("preceding"));
    };
    const UsdPrim joint = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/J"),
                                            TfToken("RigExecJoint"));
    place(joint, 0, 2, 0);
    const UsdPrim lift = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/Lift"),
                                           TfToken("RigExecJoint"));
    place(lift, 0, 0, 0);
    const UsdAttribute liftTy = lift.GetAttribute(TfToken("avars:ty"));
    liftTy.Clear();
    liftTy.Set(1.5, UsdTimeCode(1.0));
    liftTy.Set(0.0, UsdTimeCode(4.0));

    const UsdPrim full = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Full"),
                                           TfToken("RigExecStaticWeight"));
    full.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    setToken(full, "rigExec:representation", "dense");
    full.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray(rest.size(), 1.0f));
    setFloat(full, "rigExec:defaultWeight", 0.0f);

    const UsdPrim sphere = stage->DefinePrim(
        SdfPath("/Asset/Rig/Weights/Sphere"), TfToken("RigExecSphereWeight"));
    place(sphere, 0, 0, 0);
    preceding(sphere);
    setFloat(sphere, "inputs:falloffMin", 0.0f);
    setFloat(sphere, "inputs:falloffMax", 2.5f);
    setToken(sphere, "rigExec:falloffProfile", "linear");
    setFloat(sphere, "inputs:scaleX", 1.5f);
    setFloat(sphere, "inputs:scaleY", 0.75f);
    setFloat(sphere, "inputs:scaleZ", 1.25f);
    setFloat(sphere, "inputs:scaleXNeg", 0.5f);
    setFloat(sphere, "inputs:scaleYPos", 2.0f);
    setFloat(sphere, "inputs:scaleZNeg", 1.5f);

    // The plane samples the authored points, never the ones in flight.
    const UsdPrim plane = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Plane"),
                                            TfToken("RigExecPlaneWeight"));
    place(plane, -0.5, 0, 0);
    plane.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    if (options.animatedSampler) {
        const UsdAttribute sampler =
            stage->DefinePrim(SdfPath("/Asset/Geom/Sampler"), TfToken("Points"))
                .CreateAttribute(TfToken("points"),
                                 SdfValueTypeNames->Point3fArray);
        VtVec3fArray moved = rest;
        for (GfVec3f &p : moved) {
            p[0] += 1.0f;
        }
        sampler.Set(rest, UsdTimeCode(1.0));
        sampler.Set(moved, UsdTimeCode(4.0));
        plane.CreateRelationship(TfToken("rigExec:sampleSource"))
            .SetTargets({options.samplerPrim ? sampler.GetPrimPath()
                                             : sampler.GetPath()});
    }
    setFloat(plane, "inputs:falloffMin", 0.0f);
    setFloat(plane, "inputs:falloffMax", 2.0f);
    setToken(plane, "rigExec:falloffProfile", "linear");
    setToken(plane, "rigExec:planeAxis", options.axis);
    setToken(plane, "rigExec:planeBounds", options.bounds);
    setFloat(plane, "inputs:extentU", 1.0f);
    setFloat(plane, "inputs:extentV", 0.6f);

    const UsdAttribute curvePoints =
        stage
            ->DefinePrim(SdfPath("/Asset/Geom/CurveSource"),
                         TfToken("BasisCurves"))
            .CreateAttribute(TfToken("points"),
                             SdfValueTypeNames->Point3fArray);
    const VtVec3fArray along{GfVec3f(-1, 0.5f, 0), GfVec3f(1, 0.5f, 0)};
    if (options.animatedCurve) {
        curvePoints.Set(along, UsdTimeCode(1.0));
        curvePoints.Set(VtVec3fArray{GfVec3f(-1, 0, 0), GfVec3f(1, 0, 0)},
                        UsdTimeCode(4.0));
    } else {
        curvePoints.Set(along);
    }
    const UsdPrim curve = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Curve"),
                                            TfToken("RigExecCurveWeight"));
    place(curve, 0, 0, 0);
    preceding(curve);
    curve.CreateRelationship(TfToken("rigExec:curve"))
        .SetTargets({curvePoints.GetPath()});
    setFloat(curve, "inputs:falloffMin", 0.0f);
    setFloat(curve, "inputs:falloffMax", 1.5f);
    setToken(curve, "rigExec:falloffProfile", "linear");

    const UsdPrim combine = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Mix"),
                                              TfToken("RigExecCombineWeight"));
    combine.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({target});
    combine.CreateRelationship(TfToken("rigExec:inputWeights"))
        .SetTargets({sphere.GetPath(), plane.GetPath(), curve.GetPath()});
    setToken(combine, "rigExec:combineMode", options.mode);
    setToken(combine, "rigExec:rangePolicy", "clamp");

    const auto mover = [&](const char *path, const UsdPrim &transform,
                           const UsdPrim &weight) {
        const UsdPrim m =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecMatrixMover"));
        CHECK(m.ApplyAPI(TfToken("RigExecMoverAPI")));
        m.CreateRelationship(TfToken("rigExec:moves")).SetTargets({target});
        m.CreateRelationship(TfToken("rigExec:transform"))
            .SetTargets({transform.GetPath()});
        m.CreateRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({weight.GetPath()});
    };
    mover("/Asset/Rig/Movers/Second", joint, combine);
    mover("/Asset/Rig/Movers/Second/First", lift, full);
    return stage;
}

// The oracle's plane, curve, per-axis and signed sphere scales, and the
// combine modes no other stage folds several fields with, each against the
// baked program and the native evaluator bit for bit.
static void
TestVolumeMixCurrentPhase()
{
    const std::vector<double> frames = {1, 2, 3, 4};
    const std::pair<const char *, const char *> cases[] = {
        {"subtract", "bounded"},
        {"min", "unbounded"},
        {"average", "bounded"},
        {"overlay", "unbounded"},
    };
    for (const auto &[mode, bounds] : cases) {
        _MixOptions options;
        options.mode = mode;
        options.bounds = bounds;
        const std::string name =
            std::string("volume mix, ") + mode + ", " + bounds + " plane";
        std::vector<std::vector<RigExecRuntimePoints>> rows;
        _TestStage(name, _VolumeMixStage(options), frames, &rows);
        _CheckFramesDiffer(name, rows);
        std::vector<std::vector<float>> fields;
        CHECK(_FieldsMatchNative(name, _VolumeMixStage(options), frames,
                                 "/Asset/Rig/Weights/Mix",
                                 "/Asset/Geom/M.points", &fields));
        // Not vacuous: some point lies strictly inside the field.
        size_t inside = 0;
        for (const std::vector<float> &field : fields) {
            for (float w : field) {
                inside += w > 0.0f && w < 1.0f;
            }
        }
        CHECK(inside > 0);
        std::printf("%s: %zu field(s) equal the native evaluator's, %zu "
                    "weight(s) strictly inside\n",
                    name.c_str(), fields.size(), inside);
    }
}

// An authored empty rigExec:planeAxis is an unknown axis: every frame
// stops with the error, so nothing bakes.
static void
TestEmptyPlaneAxis()
{
    const char *const name = "volume mix, empty planeAxis";
    _MixOptions options;
    options.axis = "";
    const UsdStageRefPtr stage = _VolumeMixStage(options);
    const SdfPath rigPath = _FindRig(stage);
    const std::string failed =
        "/Asset/Rig/Weights/Plane: unknown rigExec:planeAxis ";
    RigExecRigEvaluator evaluator(stage, rigPath);
    for (const double frame : {1., 2., 3., 4.}) {
        const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(!pose.valid);
        CHECK(std::any_of(pose.diagnostics.begin(), pose.diagnostics.end(),
                          [&](const std::string &line) {
                              return line.find(failed) != std::string::npos;
                          }));
    }
    RigExecRigEvaluator baker(stage, rigPath);
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(!RigExecTestBakeAt(baker, 1.0, &bytes, &error));
    std::printf("%s: checked\n", name);
}

// Animated oracle/gather arrays are omitted from static reporting only
// when original-file stage transport actually reaches their private slots.
static void
TestAnimatedStaticPointsReported()
{
    const auto report = [&](const _MixOptions &options,
                            const std::string &sampledPath) {
        const auto stage = _VolumeMixStage(options);
        RigExecRigEvaluator evaluator(stage, _FindRig(stage));
        RigExecBakeOpts opts;
        opts.time = 1.0;
        RigExecBakeResult result;
        std::string error;
        CHECK(RigExecBakeToBinary(evaluator, opts, &result, &error));
        if (!sampledPath.empty()) {
            const auto file = RigExecTestUnpack(result.bytes);
            auto reader = RigExecRuntimeReader::Open(
                result.bytes.data(), result.bytes.size(), &error);
            CHECK(file && reader);
            if (file && reader) {
                const int64_t slot = RigExecTestSlotOf(*file, sampledPath);
                CHECK(slot >= int64_t(file->listedInputs) &&
                      slot < int64_t(file->inputs.size()));
                size_t publicIndex = 0;
                CHECK(!reader->FindInput(sampledPath, &publicIndex));
                const auto inputs =
                    RigExecRuntimeStageArrayInputs::Enumerate(*reader);
                CHECK(std::count_if(
                          inputs.begin(), inputs.end(), [&](const auto &info) {
                              return info.name == sampledPath &&
                                     info.slot == size_t(slot) &&
                                     info.tag == RrInputTag::Vec3fArray;
                          }) == 1);
            }
        }
        std::vector<RigExecBakeStaticEntry> entries;
        CHECK(RigExecBakeStaticReport(evaluator, &entries, &error));
        for (const auto &entry : entries) {
            std::printf("  static %s: %s\n", entry.field.c_str(),
                        entry.source.c_str());
        }
        CHECK(entries.empty());
    };
    report(_MixOptions(), "");
    _MixOptions sampler;
    sampler.animatedSampler = true;
    report(sampler, "/Asset/Geom/Sampler.points");
    _MixOptions curve;
    curve.animatedCurve = true;
    report(curve, "/Asset/Geom/CurveSource.points");
    std::printf(
        "animated private sample source and curve: transported, not static\n");
}

// Open refuses an envelope index on a geometry-domain constraint (whose
// weight resolves per point on its revision), and a main revision without
// its inputs:defaultWeight read, each refused by the format's validator
// naming the field.
static void
TestComputedOpenRefusals()
{
    const UsdStageRefPtr stage = _CurrentPhaseStage();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    RigExecBakeOpts opts;
    opts.time = 1.0;
    RigExecBakeResult result;
    std::string error;
    CHECK(RigExecBakeToBinary(evaluator, opts, &result, &error));
    const auto openError = [](const std::vector<uint8_t> &bytes) {
        std::string why;
        const std::unique_ptr<RigExecRuntimeReader> reader =
            RigExecRuntimeReader::Open(bytes.data(), bytes.size(), &why);
        return reader ? std::string() : why;
    };
    CHECK(openError(result.bytes).empty());
    const std::unique_ptr<fb::RigExecWireFile> file =
        RigExecTestUnpack(result.bytes);
    if (!file) {
        return;
    }
    const std::vector<fb::RigExecWireConstraint> &constraints =
        file->pose->constraints;
    CHECK(constraints.size() == 1 && constraints[0].weightObjectIndex == -1);
    CHECK(!file->geometry->weightObjects.empty());
    if (constraints.size() != 1 || file->geometry->weightObjects.empty()) {
        return;
    }
    std::string got = openError(
        RigExecTestEdited(result.bytes, [](fb::RigExecWireFile *edited) {
            edited->pose->constraints[0].weightObjectIndex = 0;
        }));
    CHECK(got == "invalid .rigexec: pose.constraints[0]: "
                 "weight_object_index does not name the envelope of its "
                 "weight object");
    std::printf("envelope index on a geometry constraint: %s\n", got.c_str());
    CHECK(!file->geometry->chains.empty() &&
          !file->geometry->chains[0].revisions.empty());
    if (file->geometry->chains.empty() ||
        file->geometry->chains[0].revisions.empty()) {
        return;
    }
    got = openError(
        RigExecTestEdited(result.bytes, [](fb::RigExecWireFile *edited) {
            edited->geometry->chains[0].revisions[0].defaultWeight.reset();
        }));
    CHECK(got == "invalid .rigexec: geometry.chains[0].revisions[0]."
                 "default_weight: present on a derived revision or missing "
                 "on a main one");
    std::printf("main revision without its default weight: %s\n", got.c_str());
}

// A skin whose per-point layout holds, inside its rows, index-0 entries of
// weight +0 and -0, a trailing (0, -0) and a trailing (0, +0), a zero
// weight on another index, and in one variant a negative weight, under
// classicLinear and dualQuaternion: the file's sparse form keeps each row
// up to its trailing (0, +0) run, so it expands to the authored arrays bit
// for bit, and plays every frame bit for bit with the baked program.
static UsdStageRefPtr
_SparseSkinStage(const char *method, bool negative)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetStartTimeCode(1.0);
    stage->SetEndTimeCode(3.0);
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto control = [&](const char *path, const char *avar,
                             const std::array<double, 3> &values) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecControl"));
        const UsdAttribute attribute =
            prim.CreateAttribute(TfToken(avar), SdfValueTypeNames->Double);
        for (size_t f = 0; f < values.size(); ++f) {
            attribute.Set(values[f], UsdTimeCode(double(f + 1)));
        }
        return prim;
    };
    const UsdPrim a = control("/Asset/Rig/A", "avars:rz", {0.0, 35.0, -60.0});
    const UsdPrim b = control("/Asset/Rig/B", "avars:tx", {0.0, 2.5, -4.0});
    const UsdPrim c = control("/Asset/Rig/C", "avars:ry", {10.0, -25.0, 80.0});
    const UsdPrim mesh =
        stage->DefinePrim(SdfPath("/Asset/Geom/Mesh"), TfToken("Mesh"));
    mesh.GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(1, 0, 0), GfVec3f(0, 2, 0.5f),
                          GfVec3f(-1, 1, 2), GfVec3f(3, -1, 1)});
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Mesh.points")});
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({a.GetPath(), b.GetPath(), c.GetPath()});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(4);
    skin.CreateAttribute(TfToken("rigExec:skinningMethod"),
                         SdfValueTypeNames->Token)
        .Set(TfToken(method));
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 1, 0, 2, //
                        2, 1, 0, 0, //
                        1, 0, 2, 0, //
                        0, 0, 1, 2});
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray{0.0f, 0.5f, -0.0f, 0.5f,                      //
                          0.0f, 1.0f, 0.0f, -0.0f,                      //
                          negative ? -0.25f : 0.25f, 0.75f, 0.0f, 0.0f, //
                          -0.0f, 0.0f, 0.6f, 0.4f});
    return stage;
}

static UsdStageRefPtr _TwoKeySkinStage();

// A reader of \p bytes that ran once, at its defaults.
static std::unique_ptr<RigExecRuntimeReader>
_ArrayReader(const char *name, const std::vector<uint8_t> &bytes)
{
    std::string error;
    std::unique_ptr<RigExecRuntimeReader> reader =
        RigExecRuntimeReader::Open(bytes.data(), bytes.size(), &error);
    if (!reader || !reader->Execute(&error)) {
        std::printf("FAILED: %s: %s\n", name, error.c_str());
        ++failures;
        return nullptr;
    }
    return reader;
}

// \p reader, after its first run, takes \p sets and runs again: equal to
// the dynamic and the baked evaluator at the bake time with the sets
// authored in the session layer (RigExecTestArrayReference), outputs,
// property values and diagnostics.
static bool
_ArraySetsMatch(const char *name, const std::string &leg,
                const UsdStageRefPtr &stage, const SdfPath &rigPath,
                RigExecRuntimeReader *reader,
                const std::vector<RigExecTestArraySet> &sets)
{
    std::string error;
    if (!RigExecTestApplyArraySets(reader, sets, &error) ||
        !reader->Execute(&error)) {
        std::printf("FAILED: %s, %s: %s\n", name, leg.c_str(), error.c_str());
        ++failures;
        return false;
    }
    bool same = true;
    {
        RigExecRigPose pose;
        if (!RigExecTestArrayReference(
                stage, rigPath, sets,
                RigExecTicksToTimeCode(reader->GetBakeTime()), &pose, &error)) {
            std::printf("FAILED: %s, %s: %s\n", name, leg.c_str(),
                        error.c_str());
            ++failures;
            return false;
        }
        std::vector<std::string> diffs;
        if (!RigExecCompareRuntimeRun(pose, *reader, &diffs)) {
            same = false;
            std::printf("FAILED: %s, %s, %s mode:\n", name, leg.c_str(),
                        "native");
            for (const std::string &diff : diffs) {
                std::printf("    %s\n", diff.c_str());
            }
        }
    }
    CHECK(same);
    return same;
}

// Exec's per-element weight inputs are excluded from upstream admission.
// Assert the real file's private storage and public refusal before crafting
// a public slot for the independent runtime setter/diagnostic tests.
static std::unique_ptr<RigExecRuntimeReader>
_PrivateOracleSetterReader(const char *name, const UsdStageRefPtr &stage,
                           const SdfPath &rigPath,
                           const std::vector<uint8_t> &bytes,
                           const std::string &path, const VtVec3fArray &points,
                           RigExecRuntimeReader *original)
{
    const auto file = RigExecTestUnpack(bytes);
    if (!file) {
        return nullptr;
    }
    const int64_t slot = RigExecTestSlotOf(*file, path);
    CHECK(slot >= 0 && slot >= int64_t(file->listedInputs) &&
          slot < int64_t(file->inputs.size()));
    if (slot < 0 || slot < int64_t(file->listedInputs) ||
        slot >= int64_t(file->inputs.size())) {
        return nullptr;
    }
    size_t index = 0;
    CHECK(!original->FindInput(path, &index));
    VtVec3fArray changed = points;
    if (!changed.empty()) {
        changed[0][0] += 1.0f;
    }
    const RigExecRuntimeArray value{RrInputTag::Vec3fArray, changed.cdata(),
                                    changed.size()};
    std::string error;
    CHECK(!original->SetInputArray(path, value, &error));
    CHECK(!original->SetInputArrayAt(size_t(slot), value, &error));
    CHECK(!original->SetSampledInputArrayAt(size_t(slot), value, &error));
    RigExecRuntimeArray privateView;
    CHECK(!original->GetInputArrayAt(size_t(slot), &privateView));
    CHECK(!original->ResetInput(path, &error));
    CHECK(original->Execute(&error));
    {
        RigExecRigPose pose;
        CHECK(
            RigExecTestArrayReference(stage, rigPath, {}, 2.0, &pose, &error));
        std::vector<std::string> diffs;
        CHECK(RigExecCompareRuntimeRun(pose, *original, &diffs));
        for (const auto &diff : diffs) {
            std::printf("  %s, refused private set: %s\n", name, diff.c_str());
        }
    }
    return _ArrayReader(name, RigExecTestListPrivateArraySlots(bytes));
}

// The oracle's sample points as an input: the volume mix's plane samples
// a keyed Points prim through rigExec:sampleSource. Private storage is kept
// at the attribute the oracle resolves the relationship to, with its packet
// gather bound to the same slot. A crafted authored set of its count reaches the
// current-phase field; a sampled one of another count fails it with the
// oracle's words, as live fails it.
static void
TestOraclePointsSet()
{
    const char *const name = "oracle sample points";
    _MixOptions options;
    options.animatedSampler = true;
    const UsdStageRefPtr stage = _VolumeMixStage(options);
    const SdfPath rigPath("/Asset/Rig");
    const std::string sampler = "/Asset/Geom/Sampler.points";
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator evaluator(stage, rigPath);
        CHECK(RigExecTestBakeAt(evaluator, 2.0, &bytes, &error));
    }
    // The plane's oracle and packet gather share private array storage.
    {
        const std::unique_ptr<fb::RigExecWireFile> file =
            RigExecTestUnpack(bytes);
        if (!file) {
            return;
        }
        const int64_t slot = RigExecTestSlotOf(*file, sampler);
        int listed = 0;
        for (const fb::RigExecWireWeightObject &object :
             file->geometry->weightObjects) {
            if (RigExecFormatPathText(*file, object.path) ==
                "/Asset/Rig/Weights/Plane") {
                listed += object.fieldSamplesSlot == slot ? 1 : 0;
            }
        }
        const fb::RigExecWirePathRead *row =
            RigExecTestPathReadRow(file.get(), sampler, false);
        CHECK(slot >= 0 && slot >= int64_t(file->listedInputs) &&
              slot < int64_t(file->inputs.size()) && listed == 1 && row &&
              row->read &&
              (file->inputs[size_t(slot)].flags() &
               uint8_t(fb::InputSlotFlags::Listed)) == 0 &&
              !row->value &&
              row->read->walk == std::vector<uint32_t>{uint32_t(slot)});
    }
    // At its defaults the file plays as live does.
    std::unique_ptr<RigExecRuntimeReader> reader = _ArrayReader(name, bytes);
    if (!reader) {
        return;
    }
    {
        RigExecRigPose pose;
        CHECK(
            RigExecTestArrayReference(stage, rigPath, {}, 2.0, &pose, &error));
        std::vector<std::string> diffs;
        CHECK(RigExecCompareRuntimeRun(pose, *reader, &diffs));
        for (const std::string &diff : diffs) {
            std::printf("  %s, defaults: %s\n", name, diff.c_str());
        }
    }
    VtVec3fArray points;
    CHECK(stage->GetAttributeAtPath(SdfPath(sampler))
              .Get(&points, UsdTimeCode(2.0)));
    reader = _PrivateOracleSetterReader(name, stage, rigPath, bytes, sampler,
                                        points, reader.get());
    if (!reader) {
        return;
    }
    VtVec3fArray moved = points;
    for (GfVec3f &p : moved) {
        p[0] -= 0.75f;
        p[1] += 0.25f;
    }
    const auto defaults = reader->GetPoints();
    int matched = 0;
    matched += _ArraySetsMatch(name, "authored", stage, rigPath, reader.get(),
                               {{sampler, VtValue(moved), false}});
    CHECK(!_SamePoints({defaults}, {reader->GetPoints()}));
    std::unique_ptr<RigExecRuntimeReader> fewer =
        _ArrayReader(name, RigExecTestListPrivateArraySlots(bytes));
    if (fewer) {
        // One point fewer stops the frame with the volume's error.
        VtVec3fArray shorter(points.begin(), points.end() - 1);
        std::string error;
        CHECK(RigExecTestApplyArraySets(
            fewer.get(), {{sampler, VtValue(shorter), true}}, &error));
        CHECK(!fewer->Execute(&error));
        CHECK(error.rfind("/Asset/Rig/Weights/Plane: node ", 0) == 0 &&
              error.find("VolumeWeights: sampled point count does not match "
                         "the target") != std::string::npos);
    }
    std::printf("%s: %d of 1 set == session edit\n", name, matched);
    CHECK(matched == 1);
}

// The oracle's sample points are the attribute the oracle resolves its
// relationship to: a plane whose rigExec:sampleSource names a Points prim
// samples that prim's points, a private slot beside the packet's
// gathered weight target, which names its attribute. The packet gathers
// no sample points through a prim, so the samples have no row. An
// authored set in a crafted public file reaches the current-phase field as the
// session edit does.
static void
TestOracleSlotIsCanonical()
{
    const char *const name = "canonical oracle points";
    _MixOptions options;
    options.animatedSampler = true;
    options.samplerPrim = true;
    const UsdStageRefPtr stage = _VolumeMixStage(options);
    const SdfPath rigPath("/Asset/Rig");
    const std::string sampler = "/Asset/Geom/Sampler.points";
    const std::string target = "/Asset/Geom/M.points";
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator evaluator(stage, rigPath);
        CHECK(RigExecTestBakeAt(evaluator, 2.0, &bytes, &error));
    }
    bool canonical = false;
    if (const std::unique_ptr<fb::RigExecWireFile> file =
            RigExecTestUnpack(bytes)) {
        const int64_t samples = RigExecTestSlotOf(*file, sampler);
        const int64_t gathered = RigExecTestSlotOf(*file, target);
        for (const fb::RigExecWireWeightObject &object :
             file->geometry->weightObjects) {
            if (RigExecFormatPathText(*file, object.path) !=
                "/Asset/Rig/Weights/Plane") {
                continue;
            }
            const fb::RigExecWirePathRead *row =
                RigExecTestPathReadRow(file.get(), target, false);
            canonical =
                samples >= 0 && samples >= int64_t(file->listedInputs) &&
                samples < int64_t(file->inputs.size()) && gathered >= 0 &&
                (file->inputs[size_t(samples)].flags() &
                 uint8_t(fb::InputSlotFlags::Listed)) == 0 &&
                samples != gathered && object.fieldSamplesSlot == samples &&
                object.samplePoints.empty() &&
                !RigExecTestPathReadRow(file.get(), sampler, false) && row &&
                row->read &&
                row->read->walk == std::vector<uint32_t>{uint32_t(gathered)};
        }
    }
    CHECK(canonical);
    std::unique_ptr<RigExecRuntimeReader> reader = _ArrayReader(name, bytes);
    if (!canonical || !reader) {
        return;
    }
    {
        RigExecRigPose pose;
        CHECK(
            RigExecTestArrayReference(stage, rigPath, {}, 2.0, &pose, &error));
        std::vector<std::string> diffs;
        CHECK(RigExecCompareRuntimeRun(pose, *reader, &diffs));
        for (const std::string &diff : diffs) {
            std::printf("  %s, defaults: %s\n", name, diff.c_str());
        }
    }
    VtVec3fArray points;
    CHECK(stage->GetAttributeAtPath(SdfPath(sampler))
              .Get(&points, UsdTimeCode(2.0)));
    reader = _PrivateOracleSetterReader(name, stage, rigPath, bytes, sampler,
                                        points, reader.get());
    if (!reader) {
        return;
    }
    for (GfVec3f &p : points) {
        p[0] -= 0.5f;
    }
    const auto defaults = reader->GetPoints();
    const bool matched =
        _ArraySetsMatch(name, "authored", stage, rigPath, reader.get(),
                        {{sampler, VtValue(points), false}});
    CHECK(!_SamePoints({defaults}, {reader->GetPoints()}));
    std::printf("%s: private %s apart from gathered %s; crafted set %s\n", name,
                sampler.c_str(), target.c_str(),
                matched ? "== session edit" : "differs");
}

// Real stage sampling uses the original private oracle slot, not a
// crafted public file. Empty arrays and failed reads differ in the oracle's
// diagnostics and raw target fallback; later valid samples recover. A private
// curve has no sampleSource fallback and preserves genuine failed-Get coverage.
static void
TestStageArrayOracleAndChain()
{
    for (const int kind : {0, 1, 2, 3}) {
        const bool privateOracle = kind != 1;
        const bool curveOracle = kind == 2;
        const bool blockedAtBake = kind == 3;
        const char *name =
            blockedAtBake   ? "stage blocked-at-bake chain raw fallback"
            : curveOracle   ? "stage private curve missing/recovery"
            : privateOracle ? "stage private oracle samples"
                            : "stage unweighted chain missing/empty base";
        _MixOptions options;
        options.animatedSampler = true;
        options.samplerPrim = true;
        options.animatedCurve = curveOracle;
        if (curveOracle)
            options.mode = "average";
        auto stage = _VolumeMixStage(options);
        const SdfPath rigPath("/Asset/Rig");
        const SdfPath path(curveOracle     ? "/Asset/Geom/CurveSource.points"
                           : privateOracle ? "/Asset/Geom/Sampler.points"
                                           : "/Asset/Geom/M.points");
        if (!privateOracle) {
            // Changing weighted-domain cardinality is a compiled rig refusal.
            // This clean unweighted chain exercises legal sampled base changes.
            stage = UsdStage::CreateInMemory();
            stage->DefinePrim(rigPath, TfToken("RigExecRoot"));
            const auto mesh =
                stage->DefinePrim(path.GetPrimPath(), TfToken("Points"));
            mesh.CreateAttribute(TfToken("points"),
                                 SdfValueTypeNames->Point3fArray)
                .Set(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, 0, 0),
                                  GfVec3f(0, 1, 0)});
            const auto joint = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/J"),
                                                 TfToken("RigExecJoint"));
            joint
                .CreateAttribute(TfToken("avars:ty"), SdfValueTypeNames->Double)
                .Set(2.0);
            const auto mover =
                stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Move"),
                                  TfToken("RigExecMatrixMover"));
            CHECK(mover.ApplyAPI(TfToken("RigExecMoverAPI")));
            mover.CreateRelationship(TfToken("rigExec:moves"))
                .SetTargets({path});
            mover.CreateRelationship(TfToken("rigExec:transform"))
                .SetTargets({joint.GetPath()});
        }
        const auto attribute = stage->GetAttributeAtPath(path);
        VtVec3fArray initial;
        CHECK(attribute.Get(&initial, UsdTimeCode(1)) && !initial.empty());
        if (initial.empty())
            continue;
        VtVec3fArray changed = initial;
        for (auto &point : changed) {
            point[0] -= 0.75f;
            point[1] += 0.25f;
        }
        CHECK(attribute.Clear());
        CHECK(attribute.Set(initial));
        CHECK(attribute.Set(initial, UsdTimeCode(1)));
        CHECK(attribute.Set(changed, UsdTimeCode(2)));
        CHECK(attribute.Set(VtVec3fArray(initial.begin(), initial.end() - 1),
                            UsdTimeCode(3)));
        CHECK(attribute.Set(VtVec3fArray(), UsdTimeCode(4)));
        CHECK(attribute.Set(SdfValueBlock(), UsdTimeCode(5)));
        CHECK(attribute.Set(changed, UsdTimeCode(6)));
        const SdfPath fallbackPath("/Asset/Geom/M.points");
        if (blockedAtBake) {
            CHECK(attribute.Set(SdfValueBlock(), UsdTimeCode(1)));
            VtVec3fArray raw;
            CHECK(stage->GetAttributeAtPath(fallbackPath).Get(&raw) &&
                  raw == initial);
            double precedingLift = 0.0;
            CHECK(stage
                      ->GetAttributeAtPath(
                          SdfPath("/Asset/Rig/Joints/Lift.avars:ty"))
                      .Get(&precedingLift, UsdTimeCode(1)) &&
                  precedingLift != 0.0);
        }
        std::vector<uint8_t> bytes;
        std::string error;
        {
            RigExecRigEvaluator evaluator(stage, rigPath);
            CHECK(RigExecTestBakeAt(evaluator, 1, &bytes, &error));
        }
        const auto file = RigExecTestUnpack(bytes);
        CHECK(file);
        if (!file)
            continue;
        const int64_t slot = RigExecTestSlotOf(*file, path.GetString());
        CHECK(slot >= 0 && slot < int64_t(file->inputs.size()));
        if (slot < 0 || slot >= int64_t(file->inputs.size()))
            continue;
        auto reader = _ArrayReader(name, bytes);
        if (!reader)
            continue;
        const size_t publicCount = reader->GetInputCount();
        if (privateOracle) {
            CHECK(slot >= int64_t(file->listedInputs));
            size_t publicIndex = 0;
            CHECK(!reader->FindInput(path.GetString(), &publicIndex));
            RigExecRuntimeArray view;
            CHECK(!reader->GetInputArrayAt(size_t(slot), &view));
            const RigExecRuntimeArray value{RrInputTag::Vec3fArray,
                                            changed.cdata(), changed.size()};
            CHECK(!reader->SetInputArray(path.GetString(), value, &error));
            CHECK(!reader->SetInputArrayAt(size_t(slot), value, &error));
            CHECK(!reader->SetSampledInputArrayAt(size_t(slot), value, &error));
            CHECK(!reader->ResetInput(path.GetString(), &error));
            int bound = 0;
            for (const auto &object : file->geometry->weightObjects) {
                if (RigExecFormatPathText(*file, object.path) ==
                    (curveOracle ? "/Asset/Rig/Weights/Curve"
                                 : "/Asset/Rig/Weights/Plane")) {
                    bound += (curveOracle ? object.fieldCurveSlot
                                          : object.fieldSamplesSlot) == slot
                                 ? 1
                                 : 0;
                }
            }
            CHECK(bound == 1);
            if (blockedAtBake) {
                CHECK((file->inputs[size_t(slot)].flags() &
                       uint8_t(fb::InputSlotFlags::HasValue)) == 0);
                const int64_t fallbackSlot =
                    RigExecTestSlotOf(*file, fallbackPath.GetString());
                CHECK(fallbackSlot >= 0 &&
                      fallbackSlot < int64_t(file->inputs.size()));
                if (fallbackSlot >= 0 &&
                    fallbackSlot < int64_t(file->inputs.size())) {
                    CHECK(file->inputs[size_t(fallbackSlot)].type() ==
                          fb::InputTag::Vec3fArray);
                    size_t publicIndex = 0;
                    const bool listed =
                        fallbackSlot < int64_t(file->listedInputs);
                    CHECK(reader->FindInput(fallbackPath.GetString(),
                                            &publicIndex) == listed);
                    if (listed)
                        CHECK(publicIndex == size_t(fallbackSlot));
                }
                CHECK(std::any_of(
                    file->geometry->chains.begin(),
                    file->geometry->chains.end(), [&](const auto &chain) {
                        return RigExecFormatPathText(*file, chain.target) ==
                                   fallbackPath.GetString() &&
                               std::any_of(
                                   chain.revisions.begin(),
                                   chain.revisions.end(),
                                   [](const auto &revision) {
                                       return revision.weightCurrentPhase;
                                   });
                    }));
                for (const auto &object : file->geometry->weightObjects) {
                    if (RigExecFormatPathText(*file, object.path) ==
                        "/Asset/Rig/Weights/Plane") {
                        CHECK(object.targetPoints.size() == 1 &&
                              RigExecFormatPathText(*file,
                                                    object.targetPoints[0]) ==
                                  fallbackPath.GetString() &&
                              object.targetValid == std::vector<uint8_t>{1});
                    }
                }
            }
        }
        const auto transported =
            RigExecRuntimeStageArrayInputs::Enumerate(*reader);
        CHECK(std::count_if(transported.begin(), transported.end(),
                            [&](const auto &info) {
                                return info.slot == size_t(slot) &&
                                       info.name == path.GetString() &&
                                       info.tag == RrInputTag::Vec3fArray;
                            }) == 1);
        RigExecInputSampler sampler;
        CHECK(sampler.Bind(stage, *reader, &error));
        CHECK(sampler.GetWarnings().empty());
        const std::string countFailure =
            "/Asset/Rig/Weights/Plane: sampled point count does not match "
            "the target";
        const std::string missingFailure =
            "current-phase weight failed: /Asset/Rig/Weights/Plane: "
            "could not read the points to sample";
        for (const double time : {1., 2., 3., 4., 5., 6., 2.}) {
            bool sampled = false;
            CHECK(sampler.Apply(UsdTimeCode(time), reader.get(), &error,
                                &sampled));
            std::string failure;
            const bool ran = reader->Execute(&failure);
            CHECK(reader->GetInputCount() == publicCount);
            {
                // An invalid volume input stops the frame in both evaluators
                // with the same error.
                RigExecRigPose pose;
                const bool referenced = RigExecTestArrayReference(
                    stage, rigPath, {}, time, &pose, &error);
                if (!ran) {
                    CHECK(!referenced && !pose.valid &&
                          _HasLine(pose.diagnostics, failure));
                } else {
                    CHECK(referenced);
                    std::vector<std::string> diffs;
                    CHECK(RigExecCompareRuntimeRun(pose, *reader, &diffs));
                    for (const auto &diff : diffs)
                        std::printf("  %s at %.0f: %s\n", name, time,
                                    diff.c_str());
                }
            }
            if (privateOracle) {
                if (curveOracle) {
                    CHECK(ran == !(time == 4 || time == 5));
                    if (!ran)
                        CHECK(failure.rfind("/Asset/Rig/Weights/Curve: node ",
                                            0) == 0);
                } else {
                    const auto &lines = reader->GetDiagnostics();
                    CHECK(ran == !(time == 3 || time == 4));
                    if (!ran)
                        CHECK(failure.find(countFailure) != std::string::npos);
                    // A blocked primary sampleSource falls back to raw
                    // weightTarget points. A successful empty primary does not.
                    CHECK(_HasLine(lines, missingFailure) == false);
                }
                size_t publicIndex = 0;
                CHECK(!reader->FindInput(path.GetString(), &publicIndex));
            }
            if (time == 2) {
                RigExecRigPose held;
                CHECK(RigExecTestArrayReference(
                    stage, rigPath,
                    {{path.GetString(), VtValue(initial), true}}, time, &held,
                    &error));
                std::vector<std::string> diffs;
                CHECK(!RigExecCompareRuntimeOutputs(held, *reader, &diffs));
            }
            // A repeated frame performs no new stage sampling, including
            // after failed reads. The reader still retains that read kind.
            sampled = true;
            CHECK(sampler.Apply(UsdTimeCode(time), reader.get(), &error,
                                &sampled));
            CHECK(!sampled);
        }
        std::printf(
            "%s: original slot, 7 frames incl short/empty/missing/recovery\n",
            name);
    }
}

// A volume weight whose weightTarget names a prim, not points, weighs no
// points: compile refuses the rig, so nothing evaluates or bakes.
static void
TestVolumeTargetWithoutPointsRefused()
{
    _MixOptions options;
    options.animatedSampler = true;
    options.samplerPrim = true;
    const UsdStageRefPtr stage = _VolumeMixStage(options);
    const SdfPath rigPath("/Asset/Rig");
    CHECK(stage->GetPrimAtPath(SdfPath("/Asset/Rig/Weights/Plane"))
              .GetRelationship(TfToken("rigExec:weightTarget"))
              .SetTargets({SdfPath("/Asset/Geom/M")}));
    const std::string refusal =
        "/Asset/Rig/Weights/Plane: the volume weighs no target points";
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::vector<std::string> errors;
    evaluator.Compile(&errors);
    CHECK(!evaluator.GetBakedProgram());
    const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(1.0));
    CHECK(!pose.valid);
    CHECK(std::any_of(pose.diagnostics.begin(), pose.diagnostics.end(),
                      [&](const std::string &line) {
                          return line.find(refusal) != std::string::npos;
                      }));
    std::vector<uint8_t> bytes;
    std::string error;
    CHECK(!RigExecTestBakeAt(evaluator, 1, &bytes, &error));
    std::printf("volume target without points: refused\n");
}

// A current-phase combine of a `preceding` sphere and a sparse dynamic
// weight that paints its own support, [0, 1], its sparse base's.
static UsdStageRefPtr
_DynamicSupportStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const SdfPath target("/Asset/Geom/M.points");
    const VtVec3fArray rest{
        GfVec3f(0, 0, 0),          GfVec3f(0.5f, 0.25f, 0),
        GfVec3f(-1, -0.5f, 0.25f), GfVec3f(2, 0, -0.5f),
        GfVec3f(0.25f, 1, 0.5f),   GfVec3f(-0.5f, 0.5f, -1)};
    stage->DefinePrim(SdfPath("/Asset/Geom/M"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(rest);
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto place = [](const UsdPrim &prim, double tx, double ty,
                          double tz) {
        const char *const names[3] = {"avars:tx", "avars:ty", "avars:tz"};
        const double at[3] = {tx, ty, tz};
        for (int k = 0; k < 3; ++k) {
            prim.CreateAttribute(TfToken(names[k]), SdfValueTypeNames->Double)
                .Set(at[k]);
        }
    };
    const auto setFloat = [](const UsdPrim &prim, const char *name, float v) {
        prim.CreateAttribute(TfToken(name), SdfValueTypeNames->Float).Set(v);
    };
    const auto setToken = [](const UsdPrim &prim, const char *name,
                             const char *v) {
        prim.CreateAttribute(TfToken(name), SdfValueTypeNames->Token)
            .Set(TfToken(v));
    };
    const auto weight = [&](const char *path, const char *type) {
        const UsdPrim prim = stage->DefinePrim(SdfPath(path), TfToken(type));
        prim.CreateRelationship(TfToken("rigExec:weightTarget"))
            .SetTargets({target});
        return prim;
    };
    const UsdPrim joint = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/J"),
                                            TfToken("RigExecJoint"));
    place(joint, 0, 2, 0);
    const UsdPrim lift = stage->DefinePrim(SdfPath("/Asset/Rig/Joints/Lift"),
                                           TfToken("RigExecJoint"));
    place(lift, 0, 0, 0);
    const UsdAttribute liftTy = lift.GetAttribute(TfToken("avars:ty"));
    liftTy.Clear();
    liftTy.Set(1.5, UsdTimeCode(1.0));
    liftTy.Set(0.0, UsdTimeCode(4.0));

    const UsdPrim full =
        weight("/Asset/Rig/Weights/Full", "RigExecStaticWeight");
    setToken(full, "rigExec:representation", "dense");
    full.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray(rest.size(), 1.0f));
    setFloat(full, "rigExec:defaultWeight", 0.0f);

    const UsdPrim sphere =
        weight("/Asset/Rig/Weights/Sphere", "RigExecSphereWeight");
    sphere.GetRelationship(TfToken("rigExec:weightTarget"))
        .SetMetadata(TfToken("rigExecReadPhase"), std::string("preceding"));
    place(sphere, 0, 0, 0);
    setFloat(sphere, "inputs:falloffMin", 0.0f);
    setFloat(sphere, "inputs:falloffMax", 2.5f);
    setToken(sphere, "rigExec:falloffProfile", "linear");

    const UsdPrim base =
        weight("/Asset/Rig/Weights/Base", "RigExecStaticWeight");
    setToken(base, "rigExec:representation", "sparse");
    setFloat(base, "rigExec:defaultWeight", 0.0f);
    base.CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 1});
    base.CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray{0.5f, 0.25f});
    const UsdPrim dynamic =
        weight("/Asset/Rig/Weights/Dyn", "RigExecDynamicWeight");
    setToken(dynamic, "rigExec:representation", "sparse");
    dynamic.CreateRelationship(TfToken("rigExec:baseWeight"))
        .SetTargets({base.GetPath()});
    dynamic
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 1});

    const UsdPrim combine =
        weight("/Asset/Rig/Weights/Mix", "RigExecCombineWeight");
    combine.CreateRelationship(TfToken("rigExec:inputWeights"))
        .SetTargets({sphere.GetPath(), dynamic.GetPath()});
    setToken(combine, "rigExec:combineMode", "max");
    setToken(combine, "rigExec:rangePolicy", "clamp");

    const auto mover = [&](const char *path, const UsdPrim &transform,
                           const UsdPrim &envelope) {
        const UsdPrim m =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecMatrixMover"));
        CHECK(m.ApplyAPI(TfToken("RigExecMoverAPI")));
        m.CreateRelationship(TfToken("rigExec:moves")).SetTargets({target});
        m.CreateRelationship(TfToken("rigExec:transform"))
            .SetTargets({transform.GetPath()});
        m.CreateRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({envelope.GetPath()});
    };
    mover("/Asset/Rig/Movers/Second", joint, combine);
    mover("/Asset/Rig/Movers/Second/First", lift, full);
    return stage;
}

// The dynamic support check over the painted indices, which the export
// lists as inputs: an indices set off the base's support stops the run
// with an error, where the evaluators' compile refuses the authored edit;
// a set of the base's support in another order passes, as the session
// edit does.
static void
TestDynamicSupportFromSlots()
{
    const char *const name = "dynamic sparse support";
    const UsdStageRefPtr stage = _DynamicSupportStage();
    const SdfPath rigPath("/Asset/Rig");
    const std::string dynamic = "/Asset/Rig/Weights/Dyn";
    const std::string indices = dynamic + ".rigExec:indices";
    const std::string failed =
        "current-phase weight failed: dynamic/base sparse support mismatch "
        "on " +
        dynamic;
    std::vector<uint8_t> bytes;
    std::string error;
    {
        RigExecRigEvaluator evaluator(stage, rigPath);
        CHECK(RigExecTestBakeAt(evaluator, 2.0, &bytes, &error));
    }
    // Each weight's indices are its input.
    int listed = 0;
    if (const std::unique_ptr<fb::RigExecWireFile> file =
            RigExecTestUnpack(bytes)) {
        for (const fb::RigExecWireWeightObject &object :
             file->geometry->weightObjects) {
            const std::string path = RigExecFormatPathText(*file, object.path);
            if ((path == dynamic || path == "/Asset/Rig/Weights/Base") &&
                object.indicesSlot >= 0 &&
                object.indicesSlot ==
                    RigExecTestSlotOf(*file, path + ".rigExec:indices")) {
                ++listed;
            }
        }
    }
    CHECK(listed == 2);
    const auto hasLine = [&](const RigExecRuntimeReader &reader) {
        const std::vector<std::string> &lines = reader.GetDiagnostics();
        return std::find(lines.begin(), lines.end(), failed) != lines.end();
    };
    std::unique_ptr<RigExecRuntimeReader> reader =
        listed == 2 ? _ArrayReader(name, bytes) : nullptr;
    if (!reader) {
        return;
    }
    // At its defaults the support matches: live's run.
    {
        RigExecRigPose pose;
        CHECK(
            RigExecTestArrayReference(stage, rigPath, {}, 2.0, &pose, &error));
        std::vector<std::string> diffs;
        CHECK(RigExecCompareRuntimeRun(pose, *reader, &diffs));
        for (const std::string &diff : diffs) {
            std::printf("  %s, defaults: %s\n", name, diff.c_str());
        }
        CHECK(!hasLine(*reader));
    }
    size_t publicIndex = 0;
    CHECK(!reader->FindInput(indices, &publicIndex));
    // A crafted file exercises dynamic support validation on a runtime
    // array set; real painted storage remains inaccessible to callers.
    reader = _ArrayReader(name, RigExecTestListPrivateArraySlots(bytes));
    CHECK(reader);
    if (!reader) {
        return;
    }
    // Off the base's support.
    const std::vector<RigExecTestArraySet> off = {
        {indices, VtValue(VtIntArray{0, 2}), false}};
    CHECK(RigExecTestApplyArraySets(reader.get(), off, &error));
    std::string failure;
    CHECK(!reader->Execute(&failure));
    CHECK(failure.find("dynamic/base sparse support mismatch") !=
          std::string::npos);
    // The failing field node is the dynamic weight's, as native names it,
    // not its base's.
    CHECK(failure.rfind(dynamic + ": ", 0) == 0);
    if (failure.find("dynamic/base sparse support mismatch") ==
            std::string::npos ||
        failure.rfind(dynamic + ": ", 0) != 0)
        std::printf("  %s, off the support: %s\n", name, failure.c_str());
    // The base's support in another order passes, as live passes it.
    CHECK(_ArraySetsMatch(name, "the base's support", stage, rigPath,
                          reader.get(),
                          {{indices, VtValue(VtIntArray{1, 0}), false}}));
    CHECK(!hasLine(*reader));
    std::printf("%s: checked\n", name);
}

// A skin's layout as inputs on a chain with vertex groups (the two-key
// skin's four points, RIGEXEC_BAKED_GROUP_VERTS at 2: two groups). The classicLinear skin is a Range skin there: its
// element size and joint indices are constants of the file (private slots,
// not inputs), so setting the indices by name is refused, while a
// weights-only set keeps the partition and plays as the session edit does.
// A dualQuaternion skin is Whole (a full-strength matrix mover gives its
// chain the groups) and keeps its layout inputs: a repaint of its indices
// runs it whole and plays as the session edit does with J1 moved, and a
// reset returns the Open layout and the partition.
static void
TestLayoutSetOnChunkedRevision()
{
    const char *const name = "group chain layout inputs";
    const _ScopedEnv groups("RIGEXEC_BAKED_GROUP_VERTS", "2");
    const std::string skin = "/Asset/Rig/Movers/Skin";
    const std::string indices = skin + ".rigExec:jointIndices";
    const std::string weights = skin + ".rigExec:jointWeights";
    const std::string j1 = "/Asset/Rig/J1.avars:ty";
    const SdfPath rigPath("/Asset/Rig");
    // The skin's revision in \p bytes: whether it is a Range skin, or a
    // Whole keyed skin whose published groups follow its two chunks, and
    // whether its layout slots are listed inputs.
    struct Layout {
        bool found = false, range = false, whole = false;
        bool indicesListed = false, weightsListed = false;
    };
    const auto layoutOf = [&](const std::vector<uint8_t> &bytes) {
        Layout layout;
        const std::unique_ptr<fb::RigExecWireFile> file =
            RigExecTestUnpack(bytes);
        if (!file || !file->geometry) {
            return layout;
        }
        const auto &geometry = *file->geometry;
        for (size_t id = 0; id < geometry.revisionIndex.size(); ++id) {
            const auto &at = geometry.revisionIndex[id];
            const fb::RigExecWireRevision &revision =
                geometry.chains[size_t(at.first)].revisions[size_t(at.second)];
            if (RigExecFormatPathText(*file, revision.moverPath) != skin) {
                continue;
            }
            layout.found = true;
            layout.range = RigExecFormatIsRangeRevision(revision) &&
                           RigExecFormatIsKeyedRevision(revision) &&
                           revision.chunks.size() == 2;
            layout.whole = RigExecFormatIsRangeRevision(revision) &&
                           revision.wholeRole && revision.chunks.size() == 2;
        }
        const int64_t i = RigExecTestSlotOf(*file, indices);
        const int64_t w = RigExecTestSlotOf(*file, weights);
        layout.indicesListed =
            i >= 0 && uint64_t(i) < uint64_t(file->listedInputs);
        layout.weightsListed =
            w >= 0 && uint64_t(w) < uint64_t(file->listedInputs);
        return layout;
    };
    std::string error;

    // classicLinear: a Range skin with constant indices.
    {
        const UsdStageRefPtr stage = _TwoKeySkinStage();
        std::vector<uint8_t> bytes;
        {
            RigExecRigEvaluator evaluator(stage, rigPath);
            CHECK(RigExecTestBakeAt(evaluator, 1.0, &bytes, &error));
        }
        const Layout layout = layoutOf(bytes);
        CHECK(layout.found && layout.range && !layout.whole);
        // Its layout is a Build fact: neither array is an input.
        CHECK(!layout.indicesListed && !layout.weightsListed);
        std::unique_ptr<RigExecRuntimeReader> reader =
            layout.range ? _ArrayReader(name, bytes) : nullptr;
        if (reader) {
            size_t at = 0;
            CHECK(!reader->FindInput(indices, &at));
            CHECK(!reader->FindInput(weights, &at));
        }
    }

    // A changeable DQ method: a whole skin op member reading its layout.
    {
        const UsdStageRefPtr stage = _TwoKeySkinStage();
        stage->GetPrimAtPath(SdfPath(skin))
            .CreateAttribute(TfToken("rigExec:skinningMethod"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("dualQuaternion"));
        const auto method = stage->GetAttributeAtPath(
            SdfPath(skin + ".rigExec:skinningMethod"));
        method.Set(TfToken("dualQuaternion"), UsdTimeCode(1));
        method.Set(TfToken("dualQuaternion"), UsdTimeCode(2));
        const UsdPrim lift = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers/Lift"), TfToken("RigExecMatrixMover"));
        lift.ApplyAPI(TfToken("RigExecMoverAPI"));
        lift.GetRelationship(TfToken("rigExec:moves"))
            .SetTargets({SdfPath("/Asset/Geom/Mesh.points")});
        lift.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({SdfPath("/Asset/Rig/J0")});
        lift.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        std::vector<uint8_t> bytes;
        {
            RigExecRigEvaluator evaluator(stage, rigPath);
            CHECK(RigExecTestBakeAt(evaluator, 1.0, &bytes, &error));
        }
        const Layout layout = layoutOf(bytes);
        CHECK(layout.found && layout.whole && !layout.range);
        CHECK(layout.indicesListed && layout.weightsListed);
        std::unique_ptr<RigExecRuntimeReader> reader =
            layout.whole ? _ArrayReader(name, bytes) : nullptr;
        if (reader) {
            // A repaint: only J1 moves the points.
            CHECK(_ArraySetsMatch(
                name, "dual, repainted, J1 moved", stage, rigPath, reader.get(),
                {{indices, VtValue(VtIntArray{1, 1, 1, 1}), false},
                 {j1, VtValue(25.0), false}}));
            CHECK(reader->ResetInput(indices, &error) &&
                  reader->Execute(&error));
        }
    }
    std::printf("%s: checked\n", name);
}

// The C runtime's environment, the one std::getenv reads (TfSetenv on
// Windows writes the process block only). Empty clears \p name.
static std::string
_GetEnv(const char *name)
{
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char *value = std::getenv(name);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return value ? value : "";
}

static void
_SetEnv(const char *name, const std::string &value)
{
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) {
        unsetenv(name);
    } else {
        setenv(name, value.c_str(), 1);
    }
#endif
}

// Three point sets over two controls: Shift translates by whole numbers,
// Turn rotates. Lift is a matrix mover by Shift at weights 0 and 1 alone;
// Bend one by Turn at interior weights too; Skin a classicLinear skin over
// both, three of its rows on Shift alone.
static UsdStageRefPtr
_SimdSettingStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Controls"), TfToken("Scope"));
    const auto control =
        [&](const char *path,
            const std::vector<std::pair<const char *, double>> &avars) {
            const UsdPrim prim =
                stage->DefinePrim(SdfPath(path), TfToken("RigExecControl"));
            prim.CreateAttribute(TfToken("rest:space"),
                                 SdfValueTypeNames->Matrix4d)
                .Set(GfMatrix4d(1.0));
            for (const auto &[avar, value] : avars) {
                prim.CreateAttribute(TfToken(avar), SdfValueTypeNames->Double)
                    .Set(value);
            }
            return prim.GetPath();
        };
    const SdfPath shift =
        control("/Asset/Rig/Controls/Shift",
                {{"avars:tx", 3.0}, {"avars:ty", -2.0}, {"avars:tz", 5.0}});
    const SdfPath turn =
        control("/Asset/Rig/Controls/Turn",
                {{"avars:rz", 33.0}, {"avars:tx", 1.5}, {"avars:ty", -0.5}});

    // Dyadic coordinates, so a whole-number translation is exact in float
    // and lands on no zero.
    const VtVec3fArray rest = {
        GfVec3f(1.5f, 2.25f, -3.5f),  GfVec3f(-2.5f, 0.75f, 4.25f),
        GfVec3f(3.25f, -1.5f, 0.5f),  GfVec3f(-0.25f, 5.5f, -2.75f),
        GfVec3f(4.5f, -3.25f, 1.25f), GfVec3f(-5.75f, 1.5f, 2.5f),
        GfVec3f(0.5f, -4.5f, -1.75f), GfVec3f(2.75f, 3.5f, -0.25f)};
    stage->DefinePrim(SdfPath("/Asset/Geom"), TfToken("Scope"));
    const auto points = [&](const char *path) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(path), TfToken("Points"));
        prim.CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
            .Set(rest);
        return prim.GetPath().AppendProperty(TfToken("points"));
    };
    const SdfPath lift = points("/Asset/Geom/Lift");
    const SdfPath bend = points("/Asset/Geom/Bend");
    const SdfPath skinned = points("/Asset/Geom/Skin");

    stage->DefinePrim(SdfPath("/Asset/Rig/Weights"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto matrixMover = [&](const char *name, const SdfPath &target,
                                 const SdfPath &transform,
                                 const VtFloatArray &values) {
        const SdfPath weightPath =
            SdfPath("/Asset/Rig/Weights").AppendChild(TfToken(name));
        const UsdPrim weight =
            stage->DefinePrim(weightPath, TfToken("RigExecStaticWeight"));
        weight.CreateRelationship(TfToken("rigExec:weightTarget"))
            .SetTargets({target});
        weight
            .CreateAttribute(TfToken("rigExec:representation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("dense"));
        weight
            .CreateAttribute(TfToken("rigExec:values"),
                             SdfValueTypeNames->FloatArray)
            .Set(values);
        weight
            .CreateAttribute(TfToken("rigExec:defaultWeight"),
                             SdfValueTypeNames->Float)
            .Set(0.0f);
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.CreateRelationship(TfToken("rigExec:transform"))
            .SetTargets({transform});
        mover.CreateRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({weightPath});
    };
    matrixMover("Lift", lift, shift,
                {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f});
    matrixMover("Bend", bend, turn,
                {0.0f, 1.0f, 0.3f, 0.5f, 1.0f, 0.0f, 0.7f, 0.15f});

    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves")).SetTargets({skinned});
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({shift, turn});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(2);
    skin.CreateAttribute(TfToken("rigExec:skinningMethod"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("classicLinear"));
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1});
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray{1.0f, 0.0f, 0.5f, 0.5f,   //
                          1.0f, 0.0f, 0.25f, 0.75f, //
                          0.0f, 1.0f, 1.0f, 0.0f,   //
                          0.6f, 0.4f, 0.9f, 0.1f});
    return stage;
}

// A skin whose four points take one influence each, J0 for the first two
// and J1 for the last two: under RIGEXEC_BAKED_GROUP_VERTS=2 its Build keys
// are {j0} and {j1}. J0 moves its points along x and J1 along y.
static UsdStageRefPtr
_TwoKeySkinStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim j0 =
        stage->DefinePrim(SdfPath("/Asset/Rig/J0"), TfToken("RigExecControl"));
    j0.GetAttribute(TfToken("avars:tx")).Set(10.0);
    const UsdPrim j1 =
        stage->DefinePrim(SdfPath("/Asset/Rig/J1"), TfToken("RigExecControl"));
    j1.GetAttribute(TfToken("avars:ty")).Set(20.0);
    const SdfPath target("/Asset/Geom/Mesh.points");
    const UsdPrim mesh =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Mesh"));
    VtVec3fArray points(4);
    for (size_t i = 0; i < points.size(); ++i) {
        points[i] = GfVec3f(float(i), float(i) * 2.0f, float(i) * 3.0f);
    }
    mesh.GetAttribute(TfToken("points")).Set(points);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
    skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({j0.GetPath(), j1.GetPath()});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(1);
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 0, 1, 1});
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray{1.0f, 1.0f, 1.0f, 1.0f});
    return stage;
}

// RIGEXEC_ENABLE_SIMD is read at Open, once per reader: two readers of one
// file, opened with the switch off and then on, keep their own setting
// whatever the environment says when they run. The SSE2 kernels match the
// scalar ones within 1e-6 x extent and exactly where the arithmetic is: a
// weight-0 point passes through, and a weight-1 point under a whole-number
// translation lands on the same float.
static void
TestSimdSettingPerReader()
{
    const char *const name = "SIMD setting per reader";
    const char *const variable = "RIGEXEC_ENABLE_SIMD";
    const UsdStageRefPtr stage = _SimdSettingStage();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    std::vector<uint8_t> bytes;
    std::string error;
    // Baked before the switch moves, so the evaluator's own reading of it
    // is the suite's.
    const bool baked = RigExecTestBakeAt(evaluator, 0.0, &bytes, &error);
    CHECK(baked);
    if (!baked) {
        std::printf("%s: bake: %s\n", name, error.c_str());
        return;
    }
    const std::string original = _GetEnv(variable);
    _SetEnv(variable, "0");
    const std::unique_ptr<RigExecRuntimeReader> scalar =
        RigExecRuntimeReader::Open(bytes.data(), bytes.size(), &error);
    _SetEnv(variable, "1");
    const std::unique_ptr<RigExecRuntimeReader> simd =
        RigExecRuntimeReader::Open(bytes.data(), bytes.size(), &error);
    CHECK(scalar && simd);
    if (!scalar || !simd) {
        _SetEnv(variable, original);
        std::printf("%s: open: %s\n", name, error.c_str());
        return;
    }

    // Lift: rows exact at every point. Bend: rows exact where the weight
    // is 0. Skin: rows exact where Shift alone weighs.
    struct Target {
        const char *path;
        std::vector<bool> exact;
    };
    const std::vector<Target> targets = {
        {"/Asset/Geom/Lift.points", std::vector<bool>(8, true)},
        {"/Asset/Geom/Bend.points",
         {true, false, false, false, false, true, false, false}},
        {"/Asset/Geom/Skin.points",
         {true, false, true, false, false, true, false, false}}};
    size_t differing = 0;
    const auto compare = [&](const char *what, const char *environment) {
        _SetEnv(variable, environment);
        CHECK(!scalar->GetSimdEnabledForTesting());
        CHECK(simd->GetSimdEnabledForTesting());
        const bool ranScalar = scalar->Execute(&error);
        CHECK(ranScalar);
        const bool ranSimd = simd->Execute(&error);
        CHECK(ranSimd);
        if (!ranScalar || !ranSimd) {
            std::printf("%s, %s: execute: %s\n", name, what, error.c_str());
            return;
        }
        for (const Target &target : targets) {
            const RigExecRuntimePoints *a = _FindPoints(*scalar, target.path);
            const RigExecRuntimePoints *b = _FindPoints(*simd, target.path);
            CHECK(a && b && a->points.size() == target.exact.size() &&
                  b->points.size() == target.exact.size());
            if (!a || !b || a->points.size() != target.exact.size() ||
                b->points.size() != target.exact.size()) {
                continue;
            }
            double extent = 1.0;
            for (const RrVec3f &p : b->points) {
                for (int k = 0; k < 3; ++k) {
                    extent = std::max(extent, std::abs(double(p[k])));
                }
            }
            for (size_t i = 0; i < target.exact.size(); ++i) {
                const RrVec3f &x = a->points[i];
                const RrVec3f &y = b->points[i];
                const bool same = std::memcmp(&x, &y, sizeof(RrVec3f)) == 0;
                differing += same ? 0 : 1;
                double distance = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double d = double(x[k]) - double(y[k]);
                    distance += d * d;
                }
                const bool close = std::sqrt(distance) <= 1e-6 * extent;
                if ((target.exact[i] && !same) || !close) {
                    ++failures;
                    std::printf("FAIL %s, %s: %s point %zu is (%.9g %.9g "
                                "%.9g) scalar, (%.9g %.9g %.9g) SIMD\n",
                                name, what, target.path, i, x[0], x[1], x[2],
                                y[0], y[1], y[2]);
                }
            }
        }
    };
    // The switch flipped against each reader before every run.
    compare("defaults", "1");
    const std::vector<std::pair<const char *, double>> drags = {
        {"/Asset/Rig/Controls/Shift.avars:tx", -6.0},
        {"/Asset/Rig/Controls/Shift.avars:ty", 7.0},
        {"/Asset/Rig/Controls/Shift.avars:tz", -1.0},
        {"/Asset/Rig/Controls/Turn.avars:rz", -57.0},
        {"/Asset/Rig/Controls/Turn.avars:tx", 2.0}};
    for (const auto &[input, value] : drags) {
        CHECK(scalar->SetInput(input, value, &error));
        CHECK(simd->SetInput(input, value, &error));
    }
    compare("dragged", "0");
    _SetEnv(variable, original);
    std::printf("%s: checked (%zu point(s) differ within the tolerance)\n",
                name, differing);
}

// A blend shape and a dense wire op member at partial and full weights,
// beside a whole skin op member with animated joint weights.
static UsdStageRefPtr
_AnimatedMembersStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const bool imported =
        stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 4
)
def Scope "Asset"
{
    def RigExecRoot "Rig"
    {
        def RigExecControl "Shift"
        {
            double avars:tx.timeSamples = {1: 1, 2: 2, 3: 3, 4: 4}
        }
        def RigExecControl "A"
        {
            double avars:rz.timeSamples = {1: 0, 2: 35, 3: -60, 4: 20}
        }
        def RigExecControl "B"
        {
            double avars:tx.timeSamples = {1: 0, 2: 2.5, 3: -4, 4: 1}
        }
        def Scope "BlendInputs"
        {
            def RigExecBlendInput "Raise"
            {
                float inputs:weight = 1
                rel rigExec:samples = </Asset/Rig/BlendInputs/Raise/Full>

                def RigExecBlendSample "Full"
                {
                    float rigExec:activation = 1
                    rel rigExec:targetPoints = </Asset/Targets/Raised.points>
                }
            }
        }
        def Scope "Movers"
        {
            def RigExecMatrixMover "Lift" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                rel rigExec:moves = </Asset/Geom/Lift.points>
                rel rigExec:transform = </Asset/Rig/Shift>
                float inputs:defaultWeight.timeSamples = {1: 0.5, 2: 0.75, 3: 1, 4: 0.25}
            }
            def RigExecBlendShapeMover "Blend" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                rel rigExec:moves = </Asset/Geom/Blend.points>
                rel rigExec:blendInputs = </Asset/Rig/BlendInputs/Raise>
                float inputs:defaultWeight.timeSamples = {1: 0.5, 2: 0.75, 3: 1, 4: 0.25}
            }
            def RigExecCurveMover "Wire" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                uniform token rigExec:mode = "wire"
                rel rigExec:moves = </Asset/Geom/Wire.points>
                rel rigExec:driverCurve = </Asset/Curve>
                rel rigExec:bindCoordinates = </Asset/Bind.st>
                float inputs:defaultWeight.timeSamples = {1: 0.5, 2: 0.75, 3: 1, 4: 0.25}
            }
            def RigExecSkinMover "Skin" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                rel rigExec:moves = </Asset/Geom/Skin.points>
                rel rigExec:influences = [</Asset/Rig/A>, </Asset/Rig/B>]
                uniform int rigExec:elementSize = 2
                uniform token rigExec:skinningMethod = "classicLinear"
                int[] rigExec:jointIndices = [0, 1, 0, 1, 0, 1, 0, 1]
                # Compile checks the layout against the default value.
                float[] rigExec:jointWeights = [1, 0, 0.5, 0.5, 0.25, 0.75, 0, 1]
                float[] rigExec:jointWeights.timeSamples = {
                    1: [1, 0, 0.5, 0.5, 0.25, 0.75, 0, 1],
                    2: [1, 0, 0.5, 0.5, 0.5, 0.75, 0, 1],
                    3: [1, 0, 0.5, 0.5, 0.25, 0.75, 0, 1],
                    4: [0.5, 0.5, 0.5, 0.5, 0.25, 0.75, 0, 1],
                }
            }
        }
    }
    def Scope "Geom"
    {
        def Mesh "Lift"
        {
            point3f[] points = [(1, 0, 0), (0, 2, 0.5), (-1, 1, 2), (3, -1, 1)]
        }
        def Mesh "Blend"
        {
            point3f[] points = [(1, 0, 0), (0, 2, 0.5), (-1, 1, 2), (3, -1, 1)]
        }
        def Mesh "Wire"
        {
            point3f[] points = [(0.25, 0, 0), (0.5, 0.1, 0), (0.75, 0, 0), (1, 0.2, 0)]
        }
        def Mesh "Skin"
        {
            point3f[] points = [(1, 0, 0), (0, 2, 0.5), (-1, 1, 2), (3, -1, 1)]
        }
    }
    def Scope "Targets"
    {
        def Points "Raised"
        {
            point3f[] points = [(1, 0, 2), (0, 2, 2.5), (-1, 1, 4), (3, -1, 3)]
        }
    }
    def Scope "Bind"
    {
        float2[] st = [(0.25, 0), (0.5, 0.1), (0.75, 0), (1, 0.2)]
    }
    def NurbsCurves "Curve"
    {
        int[] curveVertexCounts = [2]
        int[] order = [2]
        double[] knots = [0, 0, 1, 1]
        point3f[] points = [(0, 0, 0), (1, 0, 0)]
        point3f[] points.timeSamples = {
            1: [(0, 0, 0), (1, 0.5, 0)],
            4: [(0, 0, 0), (1, 2, 0)],
        }
    }
}
)USD");
    CHECK(imported);
    return imported ? stage : UsdStageRefPtr();
}

// Native and the file play every frame of the animated op members bit for
// bit (_TestStage).
static void
TestAnimatedOpMembersPlay()
{
    const char *const name = "animated op members";
    const std::vector<double> frames = {1.0, 2.0, 3.0, 4.0};
    const UsdStageRefPtr stage = _AnimatedMembersStage();
    if (!stage) {
        std::printf("%s: FAILED (no stage)\n", name);
        return;
    }
    std::vector<std::vector<RigExecRuntimePoints>> rows;
    _TestStage(name, stage, frames, &rows);
    _CheckFramesDiffer(name, rows);
}

static void
TestRetainedResultOwnership()
{
    RrRetainedArray<RrVec3f> producer;
    std::vector<RrVec3f> spare(1, RrVec3f(1, 2, 3));
    producer.swap(spare);
    const auto retained = producer;
    CHECK(retained.data() == producer.data());
    spare.assign(1, RrVec3f(4, 5, 6));
    producer.swap(spare);
    CHECK(retained.Read()[0] == RrVec3f(1, 2, 3));
    CHECK(producer.Read()[0] == RrVec3f(4, 5, 6));
    producer.clear();
    CHECK(producer.empty());
    CHECK(retained.size() == 1);
    RrRetainedArray<float> weights;
    weights.Write().assign(1, 0.25f);
    const auto retainedWeights = weights;
    weights.Write()[0] = 0.75f;
    CHECK(retainedWeights.Read()[0] == 0.25f);
    CHECK(weights.Read()[0] == 0.75f);
}

// A reader and the input sampler bound to it. Bind's warnings are the
// same for every reader of one file, so they are not failures here.
struct _DispatchPlayer {
    std::unique_ptr<RigExecRuntimeReader> reader;
    RigExecInputSampler sampler;
    bool Open(const std::vector<uint8_t> &bytes, const UsdStageRefPtr &stage,
              std::string *error)
    {
        reader = RigExecRuntimeReader::Open(bytes.data(), bytes.size(), error);
        return reader && sampler.Bind(stage, *reader, error);
    }
    bool Play(double time, std::string *error)
    {
        return RigExecTestDrive(reader.get(), &sampler, time, error);
    }
};

// Plays \p player at \p frame with Execute's clusters on a WorkDispatcher
// in its own arena, as imaging playback does; the reader forgets the
// dispatcher after. \p tasks counts the clusters dispatched.
static bool
_PlayDispatched(_DispatchPlayer *player, double frame,
                std::atomic<size_t> *tasks, std::string *error)
{
    bool played = false;
    WorkWithScopedParallelism([&] {
        WorkDispatcher dispatcher;
        player->reader->SetTaskDispatch(
            [&dispatcher, tasks](std::function<void()> task) {
                tasks->fetch_add(1, std::memory_order_relaxed);
                dispatcher.Run(std::move(task));
            },
            [&dispatcher] { dispatcher.Wait(); });
        played = player->Play(frame, error);
        player->reader->SetTaskDispatch(nullptr, nullptr);
    });
    return played;
}

// Whether \p got's last run published \p want's points, joint matrices,
// diagnostics, executed-op count and closed-cluster count, bit for bit,
// and ran the same steps (the traces as sets); prints the first
// difference under \p what.
static bool
_SameRun(const std::string &what, const RigExecRuntimeReader &want,
         const RigExecRuntimeReader &got)
{
    const auto &wantPoints = want.GetPoints();
    const auto &gotPoints = got.GetPoints();
    bool same = wantPoints.size() == gotPoints.size();
    for (size_t k = 0; same && k < wantPoints.size(); ++k) {
        const std::vector<RrVec3f> &a = wantPoints[k].points.Vector();
        const std::vector<RrVec3f> &b = gotPoints[k].points.Vector();
        same =
            wantPoints[k].path == gotPoints[k].path && a.size() == b.size() &&
            (a.empty() ||
             std::memcmp(a.data(), b.data(), a.size() * sizeof(RrVec3f)) == 0);
    }
    if (!same) {
        std::printf("%s: points differ\n", what.c_str());
        return false;
    }
    const auto &wantJoints = want.GetJointMatrices();
    const auto &gotJoints = got.GetJointMatrices();
    same = wantJoints.size() == gotJoints.size();
    for (size_t k = 0; same && k < wantJoints.size(); ++k) {
        same = wantJoints[k].path == gotJoints[k].path &&
               std::memcmp(&wantJoints[k].matrix, &gotJoints[k].matrix,
                           sizeof(wantJoints[k].matrix)) == 0;
    }
    if (!same) {
        std::printf("%s: joint matrices differ\n", what.c_str());
        return false;
    }
    if (want.GetDiagnostics() != got.GetDiagnostics()) {
        std::printf("%s: diagnostics differ (%zu vs %zu)\n", what.c_str(),
                    want.GetDiagnostics().size(), got.GetDiagnostics().size());
        return false;
    }
    if (want.GetCounters().executedOpCount !=
            got.GetCounters().executedOpCount ||
        want.GetClosedClusterCountForTesting() !=
            got.GetClosedClusterCountForTesting()) {
        std::printf("%s: counts differ (ops %zu vs %zu, clusters %zu vs "
                    "%zu)\n",
                    what.c_str(), size_t(want.GetCounters().executedOpCount),
                    size_t(got.GetCounters().executedOpCount),
                    want.GetClosedClusterCountForTesting(),
                    got.GetClosedClusterCountForTesting());
        return false;
    }
    std::vector<int32_t> wantTrace = want.GetLastRunTraceForTesting();
    std::vector<int32_t> gotTrace = got.GetLastRunTraceForTesting();
    std::sort(wantTrace.begin(), wantTrace.end());
    std::sort(gotTrace.begin(), gotTrace.end());
    if (wantTrace != gotTrace) {
        std::printf("%s: the run traces list different steps\n", what.c_str());
        return false;
    }
    return true;
}

static void
TestDispatchedExecuteMatchesSerial(const std::string &examplesDir)
{
    struct Case {
        const char *stage;
        std::vector<double> frames;
        int repetitions;
    };
    const std::vector<Case> cases = {
        {"06_LatticeBulge.usda", {1001, 1012, 1024, 1012, 1001}, 20},
        {"04_BlendShapeFace.usda", {1001, 1016, 1024, 1016, 1001}, 20},
        {"2d/bust_dd_b/bust_dd_b_anim.usda", {20, 50, 20}, 10},
        {"biped/Biped_anim.usda", {1, 2, 1}, 10},
        {"../tests/fixtures/phased_blend_samples.usda", {1, 3, 7, 3}, 10},
        {"../tests/fixtures/preceding_own_chain.usda", {1, 5, 9, 5}, 10},
        {"../tests/fixtures/volume_placements.usda", {1, 5, 10, 5}, 10},
        {"../tests/fixtures/oneloop_cross_domain.usda", {1, 6, 12, 6}, 10},
    };
    for (const Case &entry : cases) {
        const std::string name = std::string("dispatch ") + entry.stage;
        const UsdStageRefPtr stage =
            UsdStage::Open(examplesDir + "/" + entry.stage);
        CHECK(stage);
        if (!stage) {
            continue;
        }
        const SdfPath rigPath = _FindRig(stage);
        CHECK(!rigPath.IsEmpty());
        if (rigPath.IsEmpty()) {
            continue;
        }
        std::vector<uint8_t> bytes;
        std::string error;
        {
            RigExecRigEvaluator baker(stage, rigPath);
            if (!RigExecTestBakeAt(baker, entry.frames.front(), &bytes,
                                   &error)) {
                std::printf("%s: FAILED (bake: %s)\n", name.c_str(),
                            error.c_str());
                CHECK(false);
                continue;
            }
        }
        _DispatchPlayer plain, cleared, dispatched, judged;
        bool opened = plain.Open(bytes, stage, &error) &&
                      cleared.Open(bytes, stage, &error) &&
                      dispatched.Open(bytes, stage, &error);
        {
            _ScopedEnv judge("RIGEXEC_VERIFY_EXECUTION_RESET", "1");
            opened = opened && judged.Open(bytes, stage, &error);
        }
        if (!opened) {
            std::printf("%s: FAILED (open: %s)\n", name.c_str(), error.c_str());
            CHECK(false);
            continue;
        }
        // Given a dispatcher, then none: serial before its first run.
        cleared.reader->SetTaskDispatch(
            [](std::function<void()> task) { task(); }, [] {});
        cleared.reader->SetTaskDispatch(nullptr, nullptr);
        std::atomic<size_t> tasks{0}, judgedTasks{0};
        bool ok = true;
        for (int rep = 0; ok && rep < entry.repetitions; ++rep) {
            for (const double frame : entry.frames) {
                const bool played =
                    plain.Play(frame, &error) && cleared.Play(frame, &error) &&
                    _PlayDispatched(&dispatched, frame, &tasks, &error) &&
                    (rep > 0 ||
                     _PlayDispatched(&judged, frame, &judgedTasks, &error));
                if (!played) {
                    std::printf("%s frame %.17g repetition %d: FAILED (%s)\n",
                                name.c_str(), frame, rep, error.c_str());
                    CHECK(false);
                    ok = false;
                    break;
                }
                const std::string at = name + " frame " +
                                       std::to_string(frame) + " repetition " +
                                       std::to_string(rep);
                if (!_SameRun(at + " (dispatched)", *plain.reader,
                              *dispatched.reader) ||
                    !_SameRun(at + " (cleared)", *plain.reader,
                              *cleared.reader) ||
                    (rep == 0 && !_SameRun(at + " (reset judge)", *plain.reader,
                                           *judged.reader))) {
                    CHECK(false);
                    ok = false;
                    break;
                }
                // Serial is serial: the same order, not only the same steps.
                if (plain.reader->GetLastRunTraceForTesting() !=
                    cleared.reader->GetLastRunTraceForTesting()) {
                    std::printf("%s: a serial trace changed order\n",
                                at.c_str());
                    CHECK(false);
                    ok = false;
                    break;
                }
            }
        }
        CHECK(tasks.load() > 0);
        CHECK(judgedTasks.load() > 0);
        if (ok) {
            std::printf("%s: %d repetition(s) of %zu frame(s) matched serial "
                        "(%zu cluster(s) dispatched)\n",
                        name.c_str(), entry.repetitions, entry.frames.size(),
                        tasks.load());
        }
    }
}

// A Delta Mush with every format-21 setting authored: length-weighted
// smoothing, corner transport, per-vertex smoothing weights and a
// nonuniform affine computation space.
static const char *const _kExtendedMushStage = R"USD(#usda 1.0
def RigExecRoot "Rig" {
 def Mesh "Body" {
  point3f[] points = [(0, 0, 0), (1, 0, 0.3), (2, 0, 0), (0, 1, 0.1), (1, 1, 0.5), (2, 1, 0)]
  int[] faceVertexCounts = [4, 4]
  int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
 }
 def RigExecDeltaMushMover "Mush" (prepend apiSchemas = ["RigExecMoverAPI"]) {
  rel rigExec:moves = </Rig/Body.points>
  point3f[] inputs:restPoints = [(0, 0, 0), (1, 0, 0.1), (2, 0, 0), (0, 1, 0.05), (1, 1, 0.2), (2, 1, 0)]
  int inputs:iterations = 4
  float inputs:step = 0.5
  bool inputs:pinBorders = 0
  uniform token inputs:smoothing = "lengthWeighted"
  uniform token inputs:frameTransport = "corner"
  float[] inputs:smoothWeights = [1, 0.5, 1, 0.25, 1, 0.75]
  matrix4d inputs:computationToTarget = ((1.2, 0, 0, 0), (0, 0.9, 0.1, 0), (0, 0, 1.1, 0), (0.2, -0.1, 0.3, 1))
 }
}
)USD";

// The same Delta Mush with no format-21 setting authored: the legacy
// deformer.
static const char *const _kLegacyMushStage = R"USD(#usda 1.0
def RigExecRoot "Rig" {
 def Mesh "Body" {
  point3f[] points = [(0, 0, 0), (1, 0, 0.3), (2, 0, 0), (0, 1, 0.1), (1, 1, 0.5), (2, 1, 0)]
  int[] faceVertexCounts = [4, 4]
  int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
 }
 def RigExecDeltaMushMover "Mush" (prepend apiSchemas = ["RigExecMoverAPI"]) {
  rel rigExec:moves = </Rig/Body.points>
  point3f[] inputs:restPoints = [(0, 0, 0), (1, 0, 0.1), (2, 0, 0), (0, 1, 0.05), (1, 1, 0.2), (2, 1, 0)]
  int inputs:iterations = 4
  float inputs:step = 0.5
  bool inputs:pinBorders = 0
 }
}
)USD";

/// An in-memory stage of \p text; null when it does not parse.
static UsdStageRefPtr
_StageFromText(const std::string &text)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    if (!stage->GetRootLayer()->ImportFromString(text)) {
        return nullptr;
    }
    return stage;
}

// The format-21 deformer settings play bit for bit beside the evaluator:
// every independent reference rig (regular-grid lattices with each
// interpolation family, surface snaps under each policy), a lattice whose
// strength is animated and whose cage frame provider moves, and a Delta
// Mush with every setting, under corner and triangle transport. Its
// constraints are read at the time: keyed, they move the points between two
// frames of one bake. A legacy Delta Mush's format-20 file, its settings
// taken out, plays the same points as its format-21 file.
static void
TestExtendedDeformerSettingsPlay()
{
    const auto play = [](const std::string &name, const std::string &text,
                         const std::vector<double> &frames) {
        const UsdStageRefPtr stage = _StageFromText(text);
        CHECK(stage);
        if (stage) {
            _TestStage(name, stage, frames);
        }
    };
    for (size_t i = 0; i < latticeReferenceCases.size(); ++i) {
        play("reference lattice " + std::to_string(i),
             latticeReferenceCases[i].stage, {1});
    }
    for (size_t i = 0; i < surfaceReferenceCases.size(); ++i) {
        play("reference surface snap " + std::to_string(i),
             surfaceReferenceCases[i].stage, {1});
    }
    play("extended delta mush", _kExtendedMushStage, {1});
    std::string triangleMush = _kExtendedMushStage;
    triangleMush.replace(triangleMush.find("\"corner\""), 8, "\"triangle\"");
    play("triangle delta mush", triangleMush, {1});
    std::string heldMush = triangleMush;
    heldMush.replace(heldMush.find("\"lengthWeighted\""), 16, "\"simple\"");
    const std::string transport = "\"triangle\"\n";
    heldMush.insert(heldMush.find(transport) + transport.size(),
                    "  float inputs:inwardConstraint.timeSamples = {1: 0, 2: 1}"
                    "\n  float inputs:outwardConstraint = 0.5\n");
    if (const UsdStageRefPtr stage = _StageFromText(heldMush)) {
        std::vector<std::vector<RigExecRuntimePoints>> rows;
        _TestStage("constrained delta mush", stage, {1, 2}, &rows);
        _CheckFramesDiffer("constrained delta mush", rows);
    } else {
        CHECK(false);
    }

    if (const UsdStageRefPtr stage =
            _StageFromText(latticeReferenceCases[0].stage)) {
        stage->DefinePrim(SdfPath("/Rig/CageFrame"), TfToken("RigExecControl"));
        stage->DefinePrim(SdfPath("/Rig/TargetFrame"),
                          TfToken("RigExecControl"));
        const UsdAttribute tx = stage->GetPrimAtPath(SdfPath("/Rig/CageFrame"))
                                    .GetAttribute(TfToken("avars:tx"));
        CHECK(tx && tx.Set(0.15, UsdTimeCode(1)) &&
              tx.Set(0.3, UsdTimeCode(2)));
        const UsdPrim lattice = stage->GetPrimAtPath(SdfPath("/Rig/Lattice"));
        CHECK(lattice.GetRelationship(TfToken("rigExec:frames"))
                  .SetTargets({SdfPath("/Rig/CageFrame"),
                               SdfPath("/Rig/TargetFrame")}));
        const UsdAttribute strength =
            lattice.GetAttribute(TfToken("rigExec:strength"));
        CHECK(strength && strength.Set(0.82f, UsdTimeCode(1)) &&
              strength.Set(0.4f, UsdTimeCode(2)));
        _TestStage("framed lattice, animated", stage, {1, 2, 1, 2});
    }

    if (const UsdStageRefPtr stage = _StageFromText(_kLegacyMushStage))
        _TestStage("legacy delta mush", stage, {1});
    std::printf("extended deformer settings: %zu lattice and %zu surface "
                "references played\n",
                latticeReferenceCases.size(), surfaceReferenceCases.size());
}

// Recomputed normals keep the authored layout: faceVarying normals on a
// leftHanded sheet, one per corner and negated, beside the same sheet with
// vertex normals; primvars:normals winning over a stale constant normals.
// \p cardInterpolation and \p indexed restate the card's primvar.
static std::string
_NormalsLayoutText(const char *cardInterpolation = "vertex",
                   bool indexed = false)
{
    std::string text = R"USD(#usda 1.0
def RigExecRoot "Rig" {
 def RigExecControl "Turn" {
  double avars:rx.timeSamples = {1: 0, 2: 30, 3: 75}
  double avars:tz.timeSamples = {1: 0, 2: 0.5, 3: 1}
 }
 def Mesh "Sheet" {
  uniform token orientation = "leftHanded"
  point3f[] points = [(0,0,0),(1,0,0),(2,0,0.5),(0,1,0),(1,1,0.25),(2,1,0)]
  int[] faceVertexCounts = [4, 4]
  int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]
  normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1)] (interpolation = "faceVarying")
 }
 def Mesh "SheetVertex" {
  point3f[] points = [(0,0,0),(1,0,0),(2,0,0.5),(0,1,0),(1,1,0.25),(2,1,0)]
  int[] faceVertexCounts = [4, 4]
  int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]
  normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1)] (interpolation = "vertex")
 }
 def Mesh "Card" {
  point3f[] points = [(0,0,0),(1,0,0),(0,1,0),(1,1,0.5)]
  int[] faceVertexCounts = [4]
  int[] faceVertexIndices = [0,1,3,2]
  normal3f[] normals = [(0,0,1)] (interpolation = "constant")
  normal3f[] primvars:normals = [(0,0,1),(0,0,1),(0,0,1),(0,0,1)] (interpolation = "CARD")
)USD";
    if (indexed)
        text += "  int[] primvars:normals:indices = [0,1,2,3]\n";
    text += R"USD( }
 def Scope "Movers" {
  def RigExecMatrixMover "TurnSheet" (prepend apiSchemas = ["RigExecMoverAPI"]) {
   rel rigExec:moves = </Rig/Sheet.points>
   rel rigExec:transform = </Rig/Turn>
  }
  def RigExecMatrixMover "TurnSheetVertex" (prepend apiSchemas = ["RigExecMoverAPI"]) {
   rel rigExec:moves = </Rig/SheetVertex.points>
   rel rigExec:transform = </Rig/Turn>
  }
  def RigExecMatrixMover "TurnCard" (prepend apiSchemas = ["RigExecMoverAPI"]) {
   rel rigExec:moves = </Rig/Card.points>
   rel rigExec:transform = </Rig/Turn>
  }
 }
}
)USD";
    text.replace(text.find("CARD"), 4, cardInterpolation);
    return text;
}

static void
TestNormalsLayout()
{
    const auto open = [](const std::string &text) {
        const UsdStageRefPtr stage = UsdStage::CreateInMemory();
        CHECK(stage->GetRootLayer()->ImportFromString(text));
        return stage;
    };
    const UsdStageRefPtr stage = open(_NormalsLayoutText());
    _TestStage("normals layout", stage, {1, 2, 3, 2, 1});

    RigExecRigEvaluator evaluator(stage, SdfPath("/Rig"));
    const SdfPath sheet("/Rig/Sheet.normals"),
        vertex("/Rig/SheetVertex.normals"), card("/Rig/Card.primvars:normals");
    const int indices[] = {0, 1, 4, 3, 1, 2, 5, 4};
    for (const double frame : {2.0, 3.0}) {
        const RigExecRigPose pose = evaluator.Evaluate(frame);
        CHECK(pose.valid && pose.diagnostics.empty());
        const auto find = [&](const SdfPath &path) {
            const auto it = ReadFrame(pose).movedProperties.find(path);
            return it == ReadFrame(pose).movedProperties.end() ||
                           !it->second.IsHolding<VtVec3fArray>()
                       ? VtVec3fArray()
                       : it->second.UncheckedGet<VtVec3fArray>();
        };
        const VtVec3fArray corners = find(sheet), points = find(vertex);
        CHECK(corners.size() == 8 && points.size() == 6);
        for (size_t c = 0; c < corners.size() && points.size() == 6; ++c) {
            const GfVec3f want = -points[size_t(indices[c])];
            CHECK(std::memcmp(&corners[c], &want, sizeof(GfVec3f)) == 0);
        }
        CHECK(points.size() == 6 && points[0] != GfVec3f(0, 0, 1));
        CHECK(find(card).size() == 4);
        CHECK(ReadFrame(pose).movedProperties.count(
                  SdfPath("/Rig/Card.normals")) == 0);
    }
    // A static topology carries its compiled vertex-normal walk.
    size_t walks = 0;
    for (const auto &chain : rigExec::RigExecBakedProgramAccess::StepGraph(
                                 *evaluator.GetBakedProgram())
                                 .chains)
        for (const auto &derived : chain.derived)
            walks +=
                derived.revision.op == RigExecRevisionOp::RecomputeNormals &&
                derived.revision.binding.normalsTopology;
    CHECK(walks == 3);

    for (const auto &[text, why] :
         std::vector<std::pair<std::string, std::string>>{
             {_NormalsLayoutText("uniform"), "uniform interpolation"},
             {_NormalsLayoutText("vertex", true), "indexed normals"}}) {
        RigExecRigEvaluator refused(open(text), SdfPath("/Rig"));
        std::vector<std::string> errors;
        CHECK(!refused.Compile(&errors));
        bool named = false;
        for (const std::string &error : errors)
            named = named || error.find(why) != std::string::npos;
        if (!named)
            std::printf("normals layout: no '%s' refusal\n", why.c_str());
        CHECK(named);
    }
}

int
main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    PlugRegistry::GetInstance().RegisterPlugins(RIGEXEC_SCHEMA_RESOURCE_DIR);
    TestComputedCurrentPhase();
    TestChainPointVersions();
    TestRangeChainPlays();
    TestRangeChainRolesAndCutoff();
    TestGroupChainPlays();
    TestSmoothChainPlays();
    TestSharedSegmentErrorNamesItsMover();
    TestGroupChainRolesAndCutoff();
    TestEpilogueSharesPublications();
    TestPacketArrayVersions();
    TestGeometryDomainArm();
    TestCurrentPhaseThroughCombine();
    TestCurrentPhaseFailure();
    TestCurrentPhaseFailureBoundary();
    TestConstantCombineFailure();
    TestVolumeMixCurrentPhase();
    TestOraclePointsSet();
    TestOracleSlotIsCanonical();
    TestStageArrayOracleAndChain();
    TestVolumeTargetWithoutPointsRefused();
    TestDynamicSupportFromSlots();
    TestEmptyPlaneAxis();
    TestAnimatedStaticPointsReported();
    TestComputedOpenRefusals();
    TestPathReadsFixture();
    TestPoseDrivenBlendWeights();
    TestBlendActivationDrag();
    TestBlendShapeLayouts();
    TestExtendedDeformerSettingsPlay();
    TestAnimatedOpMembersPlay();
    TestNormalsLayout();

    std::string examplesDir = RIGEXEC_EXAMPLES_DIR;
    if (argc > 1) {
        examplesDir = argv[1];
    }
    const std::string only = argc > 2 ? argv[2] : "";
    bool sawBaking = false;
    for (const RigExecExampleFixture &fixture : kRigExecExampleFixtures) {
        if (!fixture.bakesToday) {
            continue;
        }
        if (RigExecSampledOut(fixture.stage)) {
            continue;
        }
        if (!only.empty() &&
            std::string(fixture.stage).find(only) == std::string::npos) {
            continue;
        }
        sawBaking = true;
        const std::string stagePath = examplesDir + "/" + fixture.stage;
        const std::vector<double> frames = _ParseFrames(fixture.frames);
        CHECK(!frames.empty());
        if (frames.empty()) {
            continue;
        }
        // A `static` row holds an animated source in static data at the
        // bake time: it plays that time alone.
        _TestFixture(fixture.stage, stagePath, frames,
                     std::string(fixture.animation) == "static");
    }
    CHECK(sawBaking);
    TestRetainedResultOwnership();
    TestLayoutSetOnChunkedRevision();
    TestDispatchedExecuteMatchesSerial(examplesDir);
    // Last: it moves RIGEXEC_ENABLE_SIMD, which the evaluator reads once.
    TestSimdSettingPerReader();

    if (failures == 0) {
        std::printf("testRigExecRuntimeGeometry: all tests passed "
                    "(%d stage(s) compared over %d frame(s))\n",
                    comparedFixtures, comparedFrames);
        return 0;
    }
    std::printf("testRigExecRuntimeGeometry: %d failures "
                "(%d stage(s) compared over %d frame(s))\n",
                failures, comparedFixtures, comparedFrames);
    return 1;
}
