#include "rigExecSchema/schemaTokens.h"
// RigExec sparse cross-frame reuse, Stream D: the output-affected index, the
// task-list cache, retained-frame planning, candidate lookup, capture-index
// compiled rig invalidation, and executed-cluster counts.
// Style follows testRigExecFrameCache.cpp: plain C++ with main + CHECK over
// synthetic programs and in-memory stages. The synthetic programs below are
// hand-built clusterings closed by the REAL RigExecBakedBuildCones -- the
// closures under test are never hand-drawn -- and the capture-index test
// builds a REAL baked program over a REAL in-memory rig and routes REAL
// stage notices through it.
#include "rigExec/internal/frameCacheSparsity.h"
#include "rigExec/internal/bakedSchedule.h"
#include "rigExec/api/frozenContext.h"
#include "rigExec/api/poseFrameReader.h"
#include "rigExec/internal/frozenProgram.h"

#include "pxr/base/plug/registry.h"
#include "pxr/base/tf/notice.h"
#include "pxr/base/tf/stringUtils.h"
#include "pxr/base/tf/weakBase.h"
#include "pxr/base/tf/weakPtr.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/notice.h"
#include "pxr/usd/usd/relationship.h"
#include "rigExecFrameRead.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace rigExec;

PXR_NAMESPACE_USING_DIRECTIVE

static int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

namespace {

// A pose whose bytes do not move with the tag, as in testRigExecFrameCache.
rigExecTest::HandPose
MakePose(double tag, size_t joints)
{
    rigExecTest::HandPose pose;
    pose.valid = true;
    for (size_t i = 0; i < joints; ++i) {
        RigExecPointFrame frame;
        frame.points[0] = GfVec3d(tag, double(i), 0.0);
        pose.jointFramesFinal[SdfPath("/Joint" + std::to_string(i))] = frame;
    }
    return pose;
}

RigExecFrameInputs
MakeInputs(UsdTimeCode time,
           std::initializer_list<std::pair<const char *, double>> samples)
{
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(time);
    for (const auto &s : samples) {
        inputs.Add(SdfPath(s.first), VtValue(s.second));
    }
    return inputs;
}

// Diamond plus tail plus isolate, closed by the real BuildCones:
//   0 -> 1 -> 3 -> 4
//   0 -> 2 -> 3
//   5 (no edges)
// cone[0]={0,1,2,3,4} cone[1]={1,3,4} cone[2]={2,3,4} cone[3]={3,4}
// cone[4]={4} cone[5]={5}
RigExecBakedProgramImpl
MakeDiamond(bool varyingTail)
{
    RigExecBakedProgramImpl program{};
    program.clustering.clusters.resize(6);
    const auto edge = [&program](int from, int to) {
        program.clustering.clusters[size_t(from)].succs.push_back(to);
        program.clustering.clusters[size_t(to)].preds.push_back(from);
    };
    edge(0, 1);
    edge(0, 2);
    edge(1, 3);
    edge(2, 3);
    edge(3, 4);
    RigExecBakedBuildCones(&program);
    if (varyingTail) {
        program.clustering.clusterOf = {4};
        program.cones.varyingSteps = {0};
    }
    return program;
}

bool
SetIs(const RigExecBakedClusterSet &set, std::initializer_list<int> members)
{
    // Membership, not words: an empty index answers a wordless set, which
    // is still the empty set.
    if (set.Count() != members.size()) {
        return false;
    }
    for (int c : members) {
        if (!set.Test(c)) {
            return false;
        }
    }
    return true;
}

RigExecRetainedFrameState
MakeRetained(uint64_t compiledRig, size_t clusters, UsdTimeCode time,
             std::initializer_list<std::pair<const char *, double>> samples)
{
    RigExecRetainedFrameState state;
    state.inputs = MakeInputs(time, samples);
    state.compiledRigSignature = compiledRig;
    state.clusterCount = clusters;
    return state;
}

} // namespace

void
TestSparseCones()
{
    RigExecBakedProgramImpl program{};
    constexpr size_t count = 10000;
    program.clustering.clusters.resize(count);
    for (size_t c = 0; c < count; ++c) {
        if (c % 4 == 3)
            continue;
        program.clustering.clusters[c].succs.push_back(int(c + 1));
        program.clustering.clusters[c + 1].preds.push_back(int(c));
    }
    RigExecBakedBuildCones(&program);
    const auto &cones = program.cones.Cone();
    CHECK(cones.size() == count);
    CHECK(cones[0].words.empty());
    CHECK(cones[0].WordCount() == (count + 63) / 64);
    CHECK(SetIs(cones[0], {0, 1, 2, 3}));
    CHECK(SetIs(cones[9998], {9998, 9999}));
    RigExecOutputAffectedIndex index;
    index.Build(program, 1);
    CHECK(SetIs(index.AffectedClusters(std::vector<int>{0, 9998}),
                {0, 1, 2, 3, 9998, 9999}));
    CHECK(SetIs(index.AffectedClusters(cones[9998]), {9998, 9999}));
    RigExecBakedClusterSet sparse = cones[0], dense;
    dense.Resize(count + 64);
    dense.Set(10001);
    CHECK(sparse.Union(dense));
    CHECK(SetIs(sparse, {0, 1, 2, 3, 10001}));
    CHECK(!sparse.Union(sparse));
    CHECK(dense.Union(sparse));
    CHECK(SetIs(dense, {0, 1, 2, 3, 10001}));
    CHECK(SetIs(RigExecIntersectClusterSets(sparse, cones[0]), {0, 1, 2, 3}));
    sparse.Clear();
    CHECK(!sparse.Any());
    CHECK(sparse.Count() == 0);
    // Dense fallback preserves every bit, including the last partial word.
    dense.SetAll(count + 65);
    CHECK(sparse.Union(dense));
    CHECK(sparse.words == dense.words);
    CHECK(sparse.Count() == count + 65);
}

// The D2 decision answers from the Stream 0 numbers: GO at ~80 full biped
// frames under the default cap, no-go when the cap cannot hold a useful
// neighborhood, and never GO without a measurement.
void
TestGoNoGo()
{
    const RigExecSparsityDecision stream0 = RigExecStream0SparsityDecision();
    CHECK(stream0.go);
    CHECK(stream0.fullFramesAtCap >= 80);
    CHECK(!stream0.memo.empty());

    // The 9mesh numbers go too, with room to spare.
    const RigExecSparsityDecision mesh9 =
        RigExecDecideSparsity(kRigExecSparsityStream0Mesh9ArenaBytes,
                              kRigExecSparsityStream0Mesh9PoseBytes,
                              kRigExecFrameCacheDefaultByteCap);
    CHECK(mesh9.go);
    CHECK(mesh9.fullFramesAtCap >= 100);

    // A cap that cannot hold the neighborhood is whole-pose memo only.
    const RigExecSparsityDecision small = RigExecDecideSparsity(
        kRigExecSparsityStream0BipedArenaBytes,
        kRigExecSparsityStream0BipedPoseBytes, 1024 * 1024);
    CHECK(!small.go);
    CHECK(small.fullFramesAtCap == 0);
    CHECK(!small.memo.empty());

    // No measurement, no GO.
    CHECK(!RigExecDecideSparsity(0, 0, 1024).go);
    CHECK(!RigExecDecideSparsity(100, 100, 0).go);
}

// The index closes over the baked cones without re-deriving them: the
// closures it answers are the ones BuildCones computed.
void
TestOutputAffectedIndex()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    CHECK(index.Empty());
    index.Build(program, 7);
    CHECK(!index.Empty());
    CHECK(index.ClusterCount() == 6);
    CHECK(index.CompiledRigSignature() == 7);
    CHECK(SetIs(index.ConeOf(0), {0, 1, 2, 3, 4}));
    CHECK(SetIs(index.ConeOf(1), {1, 3, 4}));
    CHECK(SetIs(index.ConeOf(2), {2, 3, 4}));
    CHECK(SetIs(index.ConeOf(3), {3, 4}));
    CHECK(SetIs(index.ConeOf(4), {4}));
    CHECK(SetIs(index.ConeOf(5), {5}));
    CHECK(index.ConeOf(6).Count() == 0);
    CHECK(index.Varying().Count() == 0);
    CHECK(index.AllClusters().Count() == 6);

    index.MapControl("/Ctl/A", {1});
    index.MapControl("/Ctl/B", {2});
    CHECK(index.SeedsForControl("/Ctl/A") == std::vector<int>{1});
    CHECK(index.SeedsForControl("/Ctl/Nope").empty());

    const size_t walks = index.Walks();
    CHECK(SetIs(index.AffectedByControls({"/Ctl/A"}), {1, 3, 4}));
    CHECK(SetIs(index.AffectedByControls({"/Ctl/A", "/Ctl/B"}), {1, 2, 3, 4}));
    // An unknown control reaches everything: the conservative answer.
    CHECK(SetIs(index.AffectedByControls({"/Ctl/Nope"}), {0, 1, 2, 3, 4, 5}));
    CHECK(SetIs(index.AffectedByControls({}), {}));
    CHECK(index.Walks() == walks + 4);

    CHECK(SetIs(index.AffectedClusters(std::vector<int>{3}), {3, 4}));
    // Out-of-range seeds are skipped, not trusted.
    CHECK(SetIs(index.AffectedClusters(std::vector<int>{4, 600}), {4}));

    RigExecBakedClusterSet seeds;
    seeds.Resize(6);
    seeds.Set(2);
    CHECK(SetIs(index.AffectedClusters(seeds), {2, 3, 4}));
    // A shorter set reads its missing words as zero.
    RigExecBakedClusterSet shortSeeds;
    CHECK(SetIs(index.AffectedClusters(shortSeeds), {}));

    // dirty ∩ affecting(requested), as bit arrays.
    RigExecBakedClusterSet dirty, affecting;
    dirty.Resize(6);
    affecting.Resize(6);
    dirty.Set(1);
    dirty.Set(3);
    dirty.Set(4);
    affecting.Set(3);
    affecting.Set(4);
    affecting.Set(5);
    CHECK(SetIs(RigExecIntersectClusterSets(dirty, affecting), {3, 4}));
    CHECK(!RigExecIntersectClusterSets(dirty, shortSeeds).Any());

    // Out-of-range mappings are dropped; Build clears explicit ones.
    index.MapControl("/Ctl/A", {1, 99, -2});
    CHECK(index.SeedsForControl("/Ctl/A") == std::vector<int>{1});
    index.Build(program, 9);
    CHECK(index.CompiledRigSignature() == 9);
    CHECK(index.SeedsForControl("/Ctl/A").empty());
    CHECK(index.Walks() == 0);
    index.Clear();
    CHECK(index.Empty());
    CHECK(SetIs(index.AffectedByControls({"/Ctl/A"}), {}));

    // A program whose cones never built is refused, not trusted empty.
    RigExecBakedProgramImpl unconed{};
    unconed.clustering.clusters.resize(3);
    RigExecOutputAffectedIndex refused;
    refused.Build(unconed, 7);
    CHECK(refused.Empty());
}

// The index shares the program's cone table, the one BuildCones published,
// rather than copying it; a table that does not cover the clustering, or
// none, is still refused.
void
TestTheAffectedIndexSharesTheCones()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    CHECK(program.cones.cone != nullptr);
    CHECK(program.cones.Cone().size() == 6);
    RigExecOutputAffectedIndex index;
    CHECK(index.ConeTableForTesting() == nullptr);
    index.Build(program, 7);
    CHECK(!index.Empty());
    CHECK(index.ConeTableForTesting() == program.cones.cone.get());
    CHECK(SetIs(index.ConeOf(1), {1, 3, 4}));
    CHECK(SetIs(index.AffectedClusters(std::vector<int>{2}), {2, 3, 4}));
    // A second index over the same program holds the same table, which
    // outlives the first index's Clear.
    RigExecOutputAffectedIndex second;
    second.Build(program, 8);
    CHECK(second.ConeTableForTesting() == index.ConeTableForTesting());
    index.Clear();
    CHECK(index.ConeTableForTesting() == nullptr);
    CHECK(second.ConeTableForTesting() == program.cones.cone.get());
    CHECK(SetIs(second.ConeOf(0), {0, 1, 2, 3, 4}));

    // Cones built for six clusters do not cover seven.
    RigExecBakedProgramImpl grown = MakeDiamond(false);
    grown.clustering.clusters.resize(7);
    RigExecOutputAffectedIndex misSized;
    misSized.Build(grown, 7);
    CHECK(misSized.Empty());
    CHECK(misSized.ConeTableForTesting() == nullptr);

    RigExecBakedProgramImpl unconed{};
    unconed.clustering.clusters.resize(3);
    CHECK(unconed.cones.cone == nullptr);
    CHECK(unconed.cones.Cone().empty());
    RigExecOutputAffectedIndex refused;
    refused.Build(unconed, 7);
    CHECK(refused.Empty());
    CHECK(refused.ConeTableForTesting() == nullptr);
    CHECK(refused.ConeOf(0).Count() == 0);
}

void
TestLadderLeafUsesUnifiedCone()
{
    auto program = MakeDiamond(false);
    const SdfPath path("/Ctl.rest:tx");
    program.overridden.resize(1);
    program.overridableInputs[path] = {0};
    program.ladderOverrides = {0};
    program.leafOfOverride = {0};
    program.leafRefs.resize(1);
    RigExecBakedStep reader;
    reader.cluster = 1;
    reader.bindingLeaves = {0};
    program.steps.push_back(std::move(reader));
    program.cones.editRoute = {kEditRouteHead};
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    // Includes the source operation and its joined downstream branch, but
    // neither the other branch nor the disconnected operation.
    CHECK(SetIs(index.AffectedByControls({path.GetString()}), {1, 3, 4}));
    CHECK(index.SeedsForControl(path.GetString()) == std::vector<int>{1});
}

// The task list memoizes one closed set per (control, compiled rig): repeats hit,
// compiled rig versions are isolated, and invalidation drops exactly one compiled rig.
void
TestTaskListCache()
{
    RigExecTaskListCache memo;
    RigExecBakedClusterSet set;
    set.Resize(6);
    set.Set(1);
    set.Set(3);

    RigExecBakedClusterSet out;
    CHECK(!memo.Lookup(7, "/Ctl/A", &out));
    CHECK(!memo.Lookup(7, "/Ctl/A", nullptr));
    memo.Store(7, "/Ctl/A", set);
    CHECK(memo.Lookup(7, "/Ctl/A", &out));
    CHECK(SetIs(out, {1, 3}));
    // Another compiled rig is another table.
    CHECK(!memo.Lookup(8, "/Ctl/A", &out));
    memo.Store(8, "/Ctl/A", set);
    CHECK(memo.Size() == 2);

    RigExecTaskListStats stats = memo.Stats();
    CHECK(stats.hits == 1);
    CHECK(stats.misses == 3);
    CHECK(stats.stores == 2);
    CHECK(stats.entries == 2);

    CHECK(memo.InvalidateCompiledRig(7) == 1);
    CHECK(memo.Size() == 1);
    CHECK(!memo.Lookup(7, "/Ctl/A", &out));
    CHECK(memo.Lookup(8, "/Ctl/A", &out));
    CHECK(memo.InvalidateCompiledRig(7) == 0);
    memo.Clear();
    CHECK(memo.Size() == 0);
    stats = memo.Stats();
    CHECK(stats.hits == 0 && stats.misses == 0 && stats.stores == 0);
}

// Changed controls are a by-value diff: moves, adds, drops, hasValue flips,
// and override changes all name their control; identical inputs name none.
void
TestChangedControls()
{
    const RigExecRetainedFrameState cached = MakeRetained(
        7, 6, RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}, {"/Ctl/B", 2.0}});

    const std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecChangedControls(cached, cached.inputs, noOverrides).empty());

    CHECK(RigExecChangedControls(cached,
                                 MakeInputs(RigExecTicksOfTimeCodes(1),
                                            {{"/Ctl/A", 1.5}, {"/Ctl/B", 2.0}}),
                                 noOverrides) ==
          std::vector<RigExecControlId>{"/Ctl/A"});
    // Time is not a control: the plan reads it separately.
    CHECK(RigExecChangedControls(cached,
                                 MakeInputs(RigExecTicksOfTimeCodes(2),
                                            {{"/Ctl/A", 1.0}, {"/Ctl/B", 2.0}}),
                                 noOverrides)
              .empty());
    // Added and dropped paths are changes.
    CHECK(RigExecChangedControls(
              cached, MakeInputs(RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}}),
              noOverrides) == std::vector<RigExecControlId>{"/Ctl/B"});
    CHECK(RigExecChangedControls(
              cached,
              MakeInputs(RigExecTicksOfTimeCodes(1),
                         {{"/Ctl/A", 1.0}, {"/Ctl/B", 2.0}, {"/Ctl/C", 3.0}}),
              noOverrides) == std::vector<RigExecControlId>{"/Ctl/C"});

    // A value that stopped reading is a change; two valueless samples agree.
    RigExecFrameInputs dropped = MakeInputs(RigExecTicksOfTimeCodes(1), {});
    dropped.Add(SdfPath("/Ctl/A"), VtValue(), false);
    dropped.Add(SdfPath("/Ctl/B"), VtValue(2.0));
    CHECK(RigExecChangedControls(cached, dropped, noOverrides) ==
          std::vector<RigExecControlId>{"/Ctl/A"});

    // Source equality preserves floating bits, including signed zero.
    CHECK(RigExecChangedControls(cached,
                                 MakeInputs(RigExecTicksOfTimeCodes(1),
                                            {{"/Ctl/A", 1.0}, {"/Ctl/B", 2.0}}),
                                 noOverrides)
              .empty());
    RigExecFrameInputs negZero = MakeInputs(RigExecTicksOfTimeCodes(1), {});
    negZero.Add(SdfPath("/Zero"), VtValue(0.0));
    RigExecRetainedFrameState cachedZero =
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1), {});
    cachedZero.inputs = negZero;
    RigExecFrameInputs negZeroReq = MakeInputs(RigExecTicksOfTimeCodes(1), {});
    negZeroReq.Add(SdfPath("/Zero"), VtValue(-0.0));
    CHECK(RigExecChangedControls(cachedZero, negZeroReq, noOverrides) ==
          std::vector<RigExecControlId>{"/Zero"});

    // A changed NaN payload is a change; the same payload is retained.
    RigExecFrameInputs nanReq = MakeInputs(RigExecTicksOfTimeCodes(1), {});
    nanReq.Add(SdfPath("/Ctl/A"),
               VtValue(std::numeric_limits<double>::quiet_NaN()));
    nanReq.Add(SdfPath("/Ctl/B"), VtValue(2.0));
    CHECK(RigExecChangedControls(cached, nanReq, noOverrides) ==
          std::vector<RigExecControlId>{"/Ctl/A"});

    RigExecRetainedFrameState cachedNaN = cached;
    cachedNaN.inputs = nanReq;
    CHECK(RigExecChangedControls(cachedNaN, nanReq, noOverrides).empty());

    // Overrides key by (prim, computation, attribute): a changed value, an
    // added override, and a lifted one each name their control.
    RigExecValueOverride before, moved, added;
    before.prim = SdfPath("/Ctl/A");
    before.computation = SchemaComputation::computePointFrame;
    before.value = VtValue(1.0);
    moved = before;
    moved.value = VtValue(9.0);
    added.prim = SdfPath("/Ctl/Z");
    added.computation = SchemaComputation::computePointFrame;
    added.value = VtValue(0.0);
    RigExecRetainedFrameState cachedOvr = cached;
    cachedOvr.overrides = {before};
    CHECK(RigExecChangedControls(cachedOvr, cached.inputs, {before}).empty());
    const std::string movedId = "/Ctl/A|computePointFrame|";
    CHECK(RigExecChangedControls(cachedOvr, cached.inputs, {moved}) ==
          std::vector<RigExecControlId>{movedId});
    CHECK(RigExecChangedControls(cachedOvr, cached.inputs, {before, added}) ==
          std::vector<RigExecControlId>{"/Ctl/Z|computePointFrame|"});
    CHECK(RigExecChangedControls(cachedOvr, cached.inputs, {}) ==
          std::vector<RigExecControlId>{movedId});
}

// Planning: an empty cone is a hit with zero work, one moved control
// re-runs a strict subset, repeats reuse the memoized selection without
// rewalking, and compiled rig or topology drift is a miss.
void
TestPlanSparseReuse()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    index.MapControl("/Ctl/A", {1});
    index.MapControl("/Ctl/B", {2});
    const auto cached = MakeRetained(7, 6, RigExecTicksOfTimeCodes(1),
                                     {{"/Ctl/A", 1.0}, {"/Ctl/B", 2.0}});
    CHECK(RigExecCanReuseRetainedPose(index, cached, 7, cached.inputs, {}));
    const auto moved = MakeInputs(RigExecTicksOfTimeCodes(1),
                                  {{"/Ctl/A", 1.5}, {"/Ctl/B", 2.0}});
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, moved, {}));
    CHECK(SetIs(
        index.AffectedByControls(RigExecChangedControls(cached, moved, {})),
        {1, 3, 4}));
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 8, cached.inputs, {}));
    auto otherCompiledRig = cached;
    otherCompiledRig.compiledRigSignature = 8;
    CHECK(!RigExecCanReuseRetainedPose(index, otherCompiledRig, 7,
                                       cached.inputs, {}));
    auto otherShape = cached;
    ++otherShape.clusterCount;
    CHECK(
        !RigExecCanReuseRetainedPose(index, otherShape, 7, cached.inputs, {}));
    RigExecOutputAffectedIndex empty;
    CHECK(!RigExecCanReuseRetainedPose(empty, cached, 7, cached.inputs, {}));
    auto unknown = cached.inputs;
    unknown.Add(SdfPath("/Ctl/Unknown"), VtValue(0.0));
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, unknown, {}));
}

// A frame retained under other upstream values is never reused: no control
// id names them, so the plan misses before it compares controls, even
// where every sampled source agrees. The retained bytes count the values.
void
TestUpstreamMissesSparseReuse()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    index.MapControl("/Ctl/A", {1});
    const std::vector<RigExecValueOverride> noOverrides;
    const auto up = [](double value) {
        return RigExecUpstreamValue{SdfPath("/Ctl/U.avars:rz"), VtValue(value),
                                    0};
    };

    RigExecRetainedFrameState cached =
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}});
    cached.inputs.upstream = {up(30.0)};

    // The same table: as before, a hit.
    RigExecFrameInputs same = cached.inputs;
    CHECK(RigExecCanReuseRetainedPose(index, cached, 7, same, noOverrides));
    // Another value, or none, with every sampled source equal: a miss.
    RigExecFrameInputs moved = cached.inputs;
    moved.upstream = {up(31.0)};
    CHECK(RigExecChangedControls(cached, moved, noOverrides).empty());
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, moved, noOverrides));
    RigExecFrameInputs lifted = cached.inputs;
    lifted.upstream.clear();
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, lifted, noOverrides));
    RigExecRetainedFrameState authored = cached;
    authored.inputs.upstream.clear();
    CHECK(!RigExecCanReuseRetainedPose(index, authored, 7, same, noOverrides));
    // A moved control under the same table still plans its cone.
    RigExecFrameInputs movedA = cached.inputs;
    movedA.values.clear();
    movedA.Add(SdfPath("/Ctl/A"), VtValue(1.5));
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, movedA, noOverrides));
    CHECK(SetIs(
        index.AffectedByControls(RigExecChangedControls(cached, movedA, {})),
        {1, 3, 4}));

    CHECK(RigExecSameUpstream(cached.inputs.upstream, same.upstream));
    CHECK(!RigExecSameUpstream(cached.inputs.upstream, moved.upstream));
    CHECK(!RigExecSameUpstream(cached.inputs.upstream, lifted.upstream));
    std::vector<RigExecUpstreamValue> hashed = cached.inputs.upstream;
    hashed[0].foldHash = 5;
    CHECK(!RigExecSameUpstream(cached.inputs.upstream, hashed));

    // An array table: the fold hash decides first (equal arrays share it),
    // and a differing hash misses even over equal bytes.
    const VtFloatArray painted(10, 0.5f);
    const auto upArray = [](const VtFloatArray &value) {
        return RigExecUpstreamValue{SdfPath("/Ctl/S.rigExec:jointWeights"),
                                    VtValue(value),
                                    RigExecUpstreamFoldHash(VtValue(value))};
    };
    RigExecRetainedFrameState arrayCached = cached;
    arrayCached.inputs.upstream = {upArray(painted)};
    RigExecFrameInputs arraySame = arrayCached.inputs;
    arraySame.upstream = {upArray(VtFloatArray(10, 0.5f))};
    CHECK(RigExecCanReuseRetainedPose(index, arrayCached, 7, arraySame,
                                      noOverrides));
    RigExecFrameInputs arrayMoved = arrayCached.inputs;
    VtFloatArray repainted = painted;
    repainted[3] = 0.75f;
    arrayMoved.upstream = {upArray(repainted)};
    CHECK(!RigExecCanReuseRetainedPose(index, arrayCached, 7, arrayMoved,
                                       noOverrides));
    RigExecFrameInputs arrayRehashed = arrayCached.inputs;
    arrayRehashed.upstream[0].foldHash += 1;
    CHECK(!RigExecSameUpstream(arrayCached.inputs.upstream,
                               arrayRehashed.upstream));

    // Retained bytes: path bytes plus the payload per value.
    RigExecRetainedFrameState arrays = authored;
    const size_t without = RigExecRetainedSourcesBytes(arrays);
    VtFloatArray weights(10, 0.5f);
    arrays.inputs.upstream = {RigExecUpstreamValue{
        SdfPath("/Ctl/U.rigExec:values"), VtValue(weights), 0}};
    CHECK(RigExecRetainedSourcesBytes(arrays) ==
          without + std::string("/Ctl/U.rigExec:values").size() +
              10 * sizeof(float));
    CHECK(arrays.RetainedBytes() > authored.RetainedBytes());
}

// A sample copied from the vector's static table shares its payload with
// every frame sampled under that table, which the frame keeps alive, so
// only its entry is the frame's own. A marked sample the table does not
// hold is counted in full.
void
TestRetainedBytesShareTheStaticTable()
{
    const SdfPath points("/Rig/Geo.points");
    const SdfPath fresh("/Rig/Other.points");
    const VtVec3fArray mesh(1000, GfVec3f(1.0f));
    auto table = std::make_shared<RigExecFrozenStaticSamples>();
    RigExecSampledInput entry;
    entry.path = points;
    entry.value = VtValue(mesh);
    entry.hasValue = true;
    entry.staticSample = 0;
    table->samples.push_back(entry);
    table->level1.push_back(RigExecSampleDigest(entry));
    table->digestible.push_back(1);

    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(3.0));
    inputs.staticSamples = table;
    inputs.values.push_back(entry);
    inputs.Add(fresh, VtValue(mesh));
    const size_t bytes =
        RigExecCaptureRetainedState(inputs, {}, 7, 3, 0).RetainedBytes();
    const size_t expected = sizeof(RigExecRetainedFrameState) +
                            2 * sizeof(RigExecSampledInput) +
                            1000 * sizeof(GfVec3f);
    CHECK(bytes == expected);

    RigExecFrameInputs stray = inputs;
    stray.values[0].staticSample = 1;
    CHECK(RigExecCaptureRetainedState(stray, {}, 7, 3, 0).RetainedBytes() ==
          expected + 1000 * sizeof(GfVec3f));
    RigExecFrameInputs untabled = inputs;
    untabled.staticSamples.reset();
    CHECK(RigExecCaptureRetainedState(untabled, {}, 7, 3, 0).RetainedBytes() ==
          expected + 1000 * sizeof(GfVec3f));
}

// A retained frame drops what only a worker reads and is charged for the
// rest. The buffers that frames share (a sparse layout, an external input's
// array, a window's packet) are charged once between them, and reuse still
// compares each.
void
TestRetainedFrameKeepsWhatReuseCompares()
{
    const auto program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    const VtVec3fArray layout(500, GfVec3f(1.0f));
    const VtFloatArray external(300, 0.5f);
    auto packet = std::make_shared<RigExecWindowPacket>();
    packet->points.assign(900, 1.0f);

    RigExecFrameInputs inputs =
        MakeInputs(RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}});
    inputs.layoutLeaves = {{VtValue(layout)}};
    inputs.layoutSourcePaths = {{SdfPath("/Rig/Geo.offsets")}};
    inputs.revisionLeaves = {{VtValue(VtVec3fArray(4000, GfVec3f(2.0f)))},
                             {VtValue(1.0f), VtValue(external)}};
    inputs.varyingRevisionLeaves = {{1u, 1u}};
    inputs.derivedLeaves = {{VtValue(VtVec3fArray(4000, GfVec3f(3.0f)))}};
    inputs.stageSeeds.xformBase.assign(100, GfMatrix4d(1.0));
    inputs.windowRings = {{packet, nullptr}};

    auto retained = std::make_shared<RigExecRetainedFrameState>(
        RigExecCaptureRetainedState(inputs, {}, 7, index.ClusterCount(), 0));
    CHECK(retained->inputs.derivedLeaves.empty());
    CHECK(retained->RetainedBytes() > 100 * sizeof(GfMatrix4d));
    CHECK(retained->inputs.revisionLeaves.size() == 2 &&
          retained->inputs.revisionLeaves[0].empty() &&
          retained->inputs.revisionLeaves[1][0].IsEmpty());

    const size_t sharedBytes = 500 * sizeof(GfVec3f) + 300 * sizeof(float) +
                               sizeof(RigExecWindowPacket) +
                               900 * sizeof(float);
    const RigExecSharedFrame pose =
        rigExecTest::ShareHandPose(MakePose(1.0, 4));
    const size_t frameBytes =
        RigExecFrameBytes(*pose) + retained->RetainedBytes();
    RigExecFrameCache cache;
    for (const uint64_t digest : {1, 2}) {
        CHECK(cache.Publish({7, digest}, RigExecTicksOfTimeCodes(1), pose,
                            retained->RetainedCost(), retained));
        CHECK(cache.Stats().sharedBytes == sharedBytes);
        CHECK(cache.Stats().bytes == digest * frameBytes + sharedBytes);
    }

    CHECK(RigExecCanReuseRetainedPose(index, *retained, 7, inputs, {}));
    RigExecFrameInputs moved = inputs;
    moved.revisionLeaves[1][1] = VtValue(VtFloatArray(300, 0.75f));
    CHECK(!RigExecCanReuseRetainedPose(index, *retained, 7, moved, {}));
    moved = inputs;
    moved.layoutLeaves[0][0] = VtValue(VtVec3fArray(500, GfVec3f(4.0f)));
    CHECK(RigExecChangedControls(*retained, moved, {}) ==
          std::vector<RigExecControlId>{"/Rig/Geo.offsets"});
    moved = inputs;
    moved.windowRings[0][0] = nullptr;
    CHECK(!RigExecCanReuseRetainedPose(index, *retained, 7, moved, {}));
    // A prim outside the rig that a constraint reads was moved: no control
    // changed, and the pose did.
    moved = inputs;
    moved.stageSeeds.xformBase[3].SetTranslate(GfVec3d(1, 0, 0));
    CHECK(RigExecChangedControls(*retained, moved, {}).empty());
    CHECK(!RigExecCanReuseRetainedPose(index, *retained, 7, moved, {}));
}

// A buffer one frame lists many times counts once against the cap, as it is
// charged once.
void
TestOneBufferListedTwiceFitsOnce()
{
    const VtVec3fArray layout(1000, GfVec3f(1.0f));
    const size_t layoutBytes = 1000 * sizeof(GfVec3f);
    RigExecFrameInputs inputs;
    inputs.layoutLeaves = {{VtValue(layout), VtValue(layout), VtValue(layout)}};
    auto retained = std::make_shared<RigExecRetainedFrameState>(
        RigExecCaptureRetainedState(std::move(inputs), {}, 7, 3, 0));
    const RigExecSharedFrame pose =
        rigExecTest::ShareHandPose(MakePose(1.0, 4));
    const size_t needed =
        RigExecFrameBytes(*pose) + retained->RetainedBytes() + layoutBytes;
    for (const size_t cap : {needed, needed - 1}) {
        RigExecFrameCache cache;
        cache.SetByteCap(cap);
        CHECK(cache.Publish({7, 1}, RigExecTicksOfTimeCodes(1), pose,
                            retained->RetainedCost(),
                            retained) == (cap == needed));
    }
}

// A frame whose vector lists its static marks keeps and is charged for its
// own samples alone, and still compares every sample it was captured with: a
// constant edited, overridden, keyed, gone or added since is a changed
// control. A list that no longer answers the vector shares nothing.
void
TestRetainedFrameSharesItsConstants()
{
    const auto tableOf = [](double held) {
        auto table = std::make_shared<RigExecFrozenStaticSamples>();
        for (const auto &[path, value] :
             {std::pair<const char *, double>{"/Rig/A.rest:tx", held},
              {"/Rig/B.rest:tx", 2.0}}) {
            RigExecSampledInput entry;
            entry.path = SdfPath(path);
            entry.value = VtValue(value);
            entry.hasValue = true;
            entry.staticSample = int32_t(table->samples.size());
            table->level1.push_back(RigExecSampleDigest(entry));
            table->digestible.push_back(1);
            table->samples.push_back(entry);
        }
        return table;
    };
    const auto vectorOf =
        [](const std::shared_ptr<const RigExecFrozenStaticSamples> &table,
           double own) {
            RigExecFrameInputs inputs;
            inputs.ticks = RigExecTicksOf(UsdTimeCode(3.0));
            inputs.staticSamples = table;
            inputs.values.push_back(table->samples[0]);
            inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(own));
            inputs.values.push_back(table->samples[1]);
            inputs.staticEntries = std::make_shared<const std::vector<int32_t>>(
                std::vector<int32_t>{0, -1, 1});
            return inputs;
        };
    const auto table = tableOf(1.0);
    const RigExecFrameInputs inputs = vectorOf(table, 0.5);
    const RigExecRetainedFrameState kept =
        RigExecCaptureRetainedState(inputs, {}, 7, 3, 0);
    CHECK(kept.sharesStatics && kept.inputs.values.size() == 1);
    CHECK(kept.RetainedBytes() == sizeof(RigExecRetainedFrameState) +
                                      sizeof(RigExecSampledInput) +
                                      sizeof(VtValue));

    using Controls = std::vector<RigExecControlId>;
    const Controls constant{"/Rig/A.rest:tx"};
    CHECK(RigExecChangedControls(kept, inputs, {}).empty());
    CHECK(RigExecChangedControls(kept, vectorOf(table, 0.75), {}) ==
          Controls{"/Rig/Ctl.avars:tx"});
    CHECK(RigExecChangedControls(kept, vectorOf(tableOf(1.5), 0.5), {}) ==
          constant);
    CHECK(
        RigExecChangedControls(kept, vectorOf(tableOf(1.0), 0.5), {}).empty());
    // Read for the frame: an override's value, or a key's.
    RigExecFrameInputs read = inputs;
    read.values[0].staticSample = -1;
    CHECK(RigExecChangedControls(kept, read, {}).empty());
    read.values[0].value = VtValue(4.0);
    CHECK(RigExecChangedControls(kept, read, {}) == constant);
    // Its list now answers another vector, so it is kept whole.
    const RigExecRetainedFrameState whole =
        RigExecCaptureRetainedState(read, {}, 7, 3, 0);
    CHECK(!whole.sharesStatics && whole.inputs.values.size() == 3);
    CHECK(RigExecChangedControls(whole, inputs, {}) == constant);
    RigExecFrameInputs fewer = inputs;
    fewer.values.erase(fewer.values.begin());
    CHECK(RigExecChangedControls(kept, fewer, {}) == constant);
    const RigExecRetainedFrameState less =
        RigExecCaptureRetainedState(fewer, {}, 7, 3, 0);
    CHECK(!less.sharesStatics);
    CHECK(RigExecChangedControls(less, inputs, {}) == constant);
}

// Retained bytes are a sample's entry and its payload, a repeated path
// twice, with or without the vector's recorded digest order: the order and
// the paths' text are shared by the frames, so a long path costs a frame no
// more than a short one.
void
TestRetainedBytesUnchangedByTheOrder()
{
    const std::string points = "/Rig/Geo.points";
    const std::string tx = "/Rig/Ctl.avars:tx";
    const std::string ty = "/Rig/Ctl.avars:ty";
    const std::string rz = "/Rig/Ctl.avars:rz";
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(3.0));
    inputs.Add(SdfPath(points), VtValue(VtVec3fArray(5, GfVec3f(1.0f))));
    inputs.Add(SdfPath(tx), VtValue(1.5));
    inputs.Add(SdfPath(ty), VtValue(), /*hasValue=*/false);
    inputs.Add(SdfPath(tx), VtValue(2.5));
    inputs.digestOrder = RigExecRecordFrameDigestOrder(inputs.values);
    const RigExecFrameDigestOrder *order = inputs.digestOrder.get();
    CHECK(RigExecFrameDigestOrderMatches(order, inputs.values));

    // HasPath answers the order's first-win paths and nothing else.
    CHECK(RigExecFrameDigestOrderHasPath(order, SdfPath(points)));
    CHECK(RigExecFrameDigestOrderHasPath(order, SdfPath(tx)));
    CHECK(RigExecFrameDigestOrderHasPath(order, SdfPath(ty)));
    CHECK(!RigExecFrameDigestOrderHasPath(order, SdfPath(rz)));
    CHECK(!RigExecFrameDigestOrderHasPath(order, SdfPath("/Rig/Ctl")));
    CHECK(!RigExecFrameDigestOrderHasPath(order, SdfPath()));
    CHECK(!RigExecFrameDigestOrderHasPath(nullptr, SdfPath(tx)));

    // The per-sample sum: an entry per sample, an array's elements, a
    // scalar's VtValue, nothing more for a valueless sample.
    const auto reference = [](const RigExecFrameInputs &sampled) {
        size_t total = sizeof(RigExecRetainedFrameState);
        for (const RigExecSampledInput &sample : sampled.values) {
            total += sizeof(RigExecSampledInput);
            if (!sample.hasValue) {
                continue;
            }
            total += sample.value.IsHolding<VtVec3fArray>()
                         ? sample.value.UncheckedGet<VtVec3fArray>().size() *
                               sizeof(GfVec3f)
                         : sizeof(VtValue);
        }
        return total;
    };
    const size_t expected = sizeof(RigExecRetainedFrameState) +
                            4 * sizeof(RigExecSampledInput) +
                            5 * sizeof(GfVec3f) + 2 * sizeof(VtValue);
    CHECK(reference(inputs) == expected);
    const auto bytes = [](const RigExecFrameInputs &sampled) {
        return RigExecCaptureRetainedState(sampled, {}, 7, 3, 0)
            .RetainedBytes();
    };
    CHECK(RigExecCaptureRetainedState(inputs, {}, 7, 3, 0).inputs.digestOrder ==
          inputs.digestOrder);
    CHECK(bytes(inputs) == expected);
    RigExecFrameInputs plain = inputs;
    plain.digestOrder.reset();
    CHECK(bytes(plain) == expected);

    // Without the repeat, both routes drop one entry and its value.
    RigExecFrameInputs single = inputs;
    single.values.pop_back();
    single.digestOrder = RigExecRecordFrameDigestOrder(single.values);
    const size_t singleExpected =
        expected - sizeof(RigExecSampledInput) - sizeof(VtValue);
    CHECK(reference(single) == singleExpected);
    CHECK(bytes(single) == singleExpected);
    single.digestOrder.reset();
    CHECK(bytes(single) == singleExpected);

    // A grown vector keeps the shorter sequence's order, which no longer
    // matches, and counts the same.
    RigExecFrameInputs grown = inputs;
    grown.Add(SdfPath(rz), VtValue(4.0));
    CHECK(
        !RigExecFrameDigestOrderMatches(grown.digestOrder.get(), grown.values));
    CHECK(bytes(grown) == reference(grown));
    CHECK(bytes(grown) ==
          expected + sizeof(RigExecSampledInput) + sizeof(VtValue));
    RigExecFrameInputs renamed = inputs;
    renamed.values[1].path =
        SdfPath("/Rig/A/Much/Longer/Path/To/The/Same/Control.avars:tx");
    CHECK(bytes(renamed) == expected);
}

// A frame retained under other values of a listed external input
// (varyingRevisionLeaves, which the control digest folds) is never reused:
// no control id names them, so at a standing time with every sampled
// source equal the plan still misses. Unlisted leaves stay transport only.
void
TestVaryingRevisionLeavesMissSparseReuse()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    index.MapControl("/Ctl/A", {1});
    const std::vector<RigExecValueOverride> noOverrides;
    RigExecRetainedFrameState cached =
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}});
    cached.inputs.revisionLeaves = {{VtValue(), VtValue(0.5f)}};
    cached.inputs.varyingRevisionLeaves = {{0u, 1u}};

    RigExecFrameInputs same = cached.inputs;
    CHECK(RigExecCanReuseRetainedPose(index, cached, 7, same, noOverrides));
    RigExecFrameInputs moved = cached.inputs;
    moved.revisionLeaves[0][1] = VtValue(1.0f);
    CHECK(RigExecChangedControls(cached, moved, noOverrides).empty());
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, moved, noOverrides));
    // Listed on one side only, or listed past the leaves: a miss.
    RigExecFrameInputs unlisted = cached.inputs;
    unlisted.varyingRevisionLeaves.clear();
    CHECK(
        !RigExecCanReuseRetainedPose(index, cached, 7, unlisted, noOverrides));
    RigExecRetainedFrameState absent = cached;
    absent.inputs.varyingRevisionLeaves = {{0u, 2u}};
    RigExecFrameInputs absentSame = absent.inputs;
    CHECK(!RigExecCanReuseRetainedPose(index, absent, 7, absentSame,
                                       noOverrides));
    // An unlisted leaf that moved is not compared.
    RigExecRetainedFrameState transport = cached;
    transport.inputs.varyingRevisionLeaves.clear();
    RigExecFrameInputs transportMoved = transport.inputs;
    transportMoved.revisionLeaves[0][1] = VtValue(1.0f);
    CHECK(RigExecCanReuseRetainedPose(index, transport, 7, transportMoved,
                                      noOverrides));
}

void
TestPlanTimeRule()
{
    const auto program = MakeDiamond(true);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    CHECK(SetIs(index.Varying(), {4}));
    const auto cached =
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}});
    CHECK(RigExecCanReuseRetainedPose(index, cached, 7, cached.inputs, {}));
    const auto later =
        MakeInputs(RigExecTicksOfTimeCodes(2), {{"/Ctl/A", 1.0}});
    CHECK(!RigExecCanReuseRetainedPose(index, cached, 7, later, {}));
}

// Execution runs the plan's clusters in the program's topological order and
// counts them: hits run zero, partials run their strict subset, misses run
// nothing, and a runner that hands the generation back stops the run.

// Cluster ids number level-packing bins, not dependencies: a cluster can
// have a higher-numbered predecessor. Here 3 -> 0 -> 1 and 2 -> 1, so a walk
// in increasing id would run 0 before 3 and 1 before 2 -- each against a
// predecessor's slots from the retained frame, not this one. The plan runs
// in the stored topological order instead, and the runner checks that every
// planned predecessor of a cluster ran before it.
//   3 -> 0 -> 1
//        2 -> 1
//   4 (no edges)

// The cache's sparsity hooks: retained handles publish and serve beside the
// pose with accounted bytes, pose-only entries serve a null handle, and
// EvictCompiledRig drops exactly one compiled rig.
void
TestRetainedPublishAndCompiledRigEviction()
{
    RigExecFrameCache cache;
    const RigExecSharedFrame pose =
        rigExecTest::ShareHandPose(MakePose(1.0, 4));
    const size_t poseBytes = RigExecFrameBytes(*pose);
    CHECK(poseBytes > 0);

    auto retained = std::make_shared<RigExecRetainedFrameState>(
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1), {{"/Ctl/A", 1.0}}));
    const size_t retainedBytes = retained->RetainedBytes();
    CHECK(retainedBytes > 0);

    const RigExecFrameCacheKey key{7, 11};
    CHECK(cache.Publish(key, RigExecTicksOfTimeCodes(1), pose, retainedBytes,
                        retained));
    CHECK(cache.Stats().bytes == poseBytes + retainedBytes);

    RigExecSharedFrame served;
    std::shared_ptr<const void> handle;
    CHECK(cache.Lookup(key, &served, &handle));
    CHECK(served == pose);
    CHECK(handle == retained);

    // The plain Lookup still serves the pose alone.
    RigExecSharedFrame plain;
    CHECK(cache.Lookup(key, &plain));
    CHECK(plain == pose);

    // A pose-only entry serves a null handle.
    const RigExecFrameCacheKey poseOnly{7, 12};
    CHECK(cache.Publish(poseOnly, RigExecTicksOfTimeCodes(1), pose));
    std::shared_ptr<const void> noHandle = std::make_shared<int>(1);
    CHECK(cache.Lookup(poseOnly, &served, &noHandle));
    CHECK(!noHandle);

    // Bytes without a handle are declined, like an invalid pose.
    CHECK(
        !cache.Publish({7, 13}, RigExecTicksOfTimeCodes(1), pose, 64, nullptr));
    CHECK(!cache.Publish({7, 13}, RigExecTicksOfTimeCodes(1),
                         RigExecShareFrame(RigExecRigPose()), 64, retained));
    // Oversized retained entries are dropped, never partially stored.
    CHECK(!cache.Publish({7, 13}, RigExecTicksOfTimeCodes(1), pose,
                         cache.GetByteCap(), retained));

    // Retained bytes count toward the cap: one full entry fits, two evict.
    cache.Clear();
    CHECK(cache.Publish(key, RigExecTicksOfTimeCodes(1), pose, retainedBytes,
                        retained));
    cache.SetByteCap(poseBytes + retainedBytes);
    CHECK(cache.Stats().entryCount == 1);
    CHECK(cache.Publish(poseOnly, RigExecTicksOfTimeCodes(2), pose));
    CHECK(cache.Stats().entryCount == 1);
    CHECK(!cache.Lookup(key, &served, &handle));

    // EvictCompiledRig drops exactly the named compiled rig.
    cache.Clear();
    cache.SetByteCap(kRigExecFrameCacheDefaultByteCap);
    CHECK(cache.Publish({7, 1}, RigExecTicksOfTimeCodes(1), pose));
    CHECK(cache.Publish({7, 2}, RigExecTicksOfTimeCodes(2), pose, retainedBytes,
                        retained));
    CHECK(cache.Publish({8, 1}, RigExecTicksOfTimeCodes(1), pose));
    CHECK(cache.EvictCompiledRig(7) == 2);
    CHECK(!cache.Lookup({7, 1}, &served));
    CHECK(!cache.Lookup({7, 2}, &served, &handle));
    CHECK(cache.Lookup({8, 1}, &served));
    CHECK(cache.EvictCompiledRig(7) == 0);
    CHECK(cache.Stats().entryCount == 1);
}

// A table the frames share is charged once, with the array buffers it holds,
// while any stored frame names it. The table built after an edit shares the
// buffers the edit left alone, so it adds its own entries alone; and however
// many edits follow, the tables the cache keeps alive stay under its cap.
void
TestSharedTablesChargeOnceWhileHeld()
{
    const VtVec3fArray mesh(1000, GfVec3f(1.0f));
    const size_t meshBytes = 1000 * sizeof(GfVec3f);
    const auto tableOf = [&mesh](double constant) {
        auto table = std::make_shared<RigExecFrozenStaticSamples>();
        for (const auto &[path, value] :
             {std::pair<const char *, VtValue>{"/Rig/Geo.points",
                                               VtValue(mesh)},
              {"/Rig/A.rest:tx", VtValue(constant)}}) {
            RigExecSampledInput entry;
            entry.path = SdfPath(path);
            entry.value = value;
            entry.hasValue = true;
            entry.staticSample = int32_t(table->samples.size());
            table->level1.push_back(RigExecSampleDigest(entry));
            table->digestible.push_back(1);
            RigExecNoteSharedArray(entry.value, &table->arrays);
            table->samples.push_back(entry);
        }
        return table;
    };
    const RigExecSharedFrame pose =
        rigExecTest::ShareHandPose(MakePose(1.0, 4));
    const auto publish =
        [&pose](
            RigExecFrameCache *cache, uint64_t digest,
            const std::shared_ptr<const RigExecFrozenStaticSamples> &table) {
            RigExecFrameInputs inputs;
            inputs.staticSamples = table;
            auto retained = std::make_shared<RigExecRetainedFrameState>(
                RigExecCaptureRetainedState(std::move(inputs), {}, 7, 3, 0));
            return cache->Publish({7, digest}, RigExecTicksOfTimeCodes(1), pose,
                                  retained->RetainedCost(), retained);
        };
    const size_t frameBytes =
        RigExecFrameBytes(*pose) + sizeof(RigExecRetainedFrameState);

    RigExecFrameCache cache;
    auto first = tableOf(1.0);
    CHECK(first->arrays.size() == 1 && first->arrays[0].bytes == meshBytes);
    CHECK(publish(&cache, 1, first));
    const size_t tableBytes = cache.Stats().sharedBytes - meshBytes;
    CHECK(cache.Stats().sharedBytes > meshBytes);
    CHECK(cache.Stats().bytes == frameBytes + tableBytes + meshBytes);
    CHECK(publish(&cache, 2, first));
    CHECK(publish(&cache, 2, first));
    CHECK(cache.Stats().bytes == 2 * frameBytes + tableBytes + meshBytes);

    const auto second = tableOf(2.0);
    CHECK(publish(&cache, 3, second));
    CHECK(cache.Stats().bytes == 3 * frameBytes + 2 * tableBytes + meshBytes);
    CHECK(cache.Evict({7, 1}));
    CHECK(cache.Stats().sharedBytes == 2 * tableBytes + meshBytes);
    // The last frame of a table: replaced under its key, then evicted.
    CHECK(publish(&cache, 2, second));
    CHECK(cache.Stats().bytes == 2 * frameBytes + tableBytes + meshBytes);
    CHECK(cache.EvictCompiledRig(7) == 2);
    CHECK(cache.Stats().bytes == 0 && cache.Stats().sharedBytes == 0);
    CHECK(publish(&cache, 1, first));
    cache.Clear();
    CHECK(cache.Stats().bytes == 0 && cache.Stats().sharedBytes == 0);

    // A frame that fits only without its tables is declined.
    cache.SetByteCap(frameBytes + tableBytes + meshBytes - 1);
    CHECK(!publish(&cache, 1, first));
    CHECK(cache.Stats().bytes == 0);

    // One frame per edit, with room for four edits beside the mesh.
    const size_t cap = 4 * (frameBytes + tableBytes) + meshBytes;
    cache.SetByteCap(cap);
    std::vector<std::weak_ptr<const RigExecFrozenStaticSamples>> tables;
    for (uint64_t edit = 0; edit < 200; ++edit) {
        const auto table = tableOf(double(edit));
        tables.push_back(table);
        CHECK(publish(&cache, 100 + edit, table));
        CHECK(cache.Stats().bytes <= cap);
    }
    size_t alive = 0;
    for (const auto &table : tables) {
        alive += table.expired() ? 0 : 1;
    }
    CHECK(alive == 4 && cache.Stats().entryCount == 4);
    CHECK(cache.Stats().sharedBytes == 4 * tableBytes + meshBytes);
}

// The candidate sidecar maps (compiled rig, time) to the key a re-warm reuses.
void
TestCandidateIndex()
{
    RigExecSparseCandidateIndex candidates;
    CHECK(candidates.Size() == 0);
    const RigExecFrameCacheKey key{7, 11};
    candidates.NotePublished(7, RigExecTicksOfTimeCodes(1), key);
    candidates.NotePublished(7, RigExecTicksOfTimeCodes(2), {7, 12});
    CHECK(candidates.Size() == 2);

    RigExecFrameCacheKey found{0, 0};
    CHECK(candidates.Find(7, RigExecTicksOfTimeCodes(1), &found));
    CHECK(found == key);
    CHECK(!candidates.Find(7, RigExecTicksOfTimeCodes(3), &found));
    CHECK(!candidates.Find(8, RigExecTicksOfTimeCodes(1), &found));
    CHECK(!candidates.Find(7, RigExecTicksOfTimeCodes(1), nullptr));

    CHECK(candidates.Drop(7, RigExecTicksOfTimeCodes(1)));
    CHECK(!candidates.Drop(7, RigExecTicksOfTimeCodes(1)));
    CHECK(candidates.Size() == 1);
    candidates.Clear();
    CHECK(candidates.Size() == 0);
}

namespace {

// One skinned mesh over two shared controls, after testRigExecChainLevels'
// MakeMultiMeshRig: small (8 points), valid envelope, no time samples -- so
// the controls' avars are captured constants and a value edit on one hits
// the bake's capture index.
UsdStageRefPtr
MakeSingleMeshRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim alongX = stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"),
                                             TfToken("RigExecControl"));
    alongX.GetAttribute(TfToken("avars:tx")).Set(10.0);
    const UsdPrim alongY = stage->DefinePrim(SdfPath("/Asset/Rig/AlongY"),
                                             TfToken("RigExecControl"));
    alongY.GetAttribute(TfToken("avars:ty")).Set(20.0);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));

    constexpr size_t points = 8;
    const UsdPrim prim =
        stage->DefinePrim(SdfPath("/Asset/Geom/Mesh_0"), TfToken("Mesh"));
    VtVec3fArray base(points);
    for (size_t i = 0; i < points; ++i) {
        base[i] =
            GfVec3f(float(i) * 0.5f, float(i) * -0.25f, -float(i) * 0.125f);
    }
    prim.GetAttribute(TfToken("points")).Set(base);

    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin_0"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Geom/Mesh_0.points")});
    skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({alongX.GetPath(), alongY.GetPath()});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(2);
    VtIntArray indices(points * 2);
    for (size_t i = 0; i < points; ++i) {
        indices[i * 2] = 0;
        indices[i * 2 + 1] = 1;
    }
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    VtFloatArray weights(points * 2);
    for (size_t i = 0; i < points; ++i) {
        weights[i * 2] = 0.1f;
        weights[i * 2 + 1] = 0.9f;
    }
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(weights);
    return stage;
}

// Routes each notice through the capture index inside the callback, where
// the notice object is alive: no copy of it is ever needed.
struct CaptureListener : public TfWeakBase {
    RigExecFrameCache *cache = nullptr;
    RigExecTaskListCache *memo = nullptr;
    uint64_t compiledRig = 0;
    const RigExecBakedProgram *program = nullptr;
    // Per edit under test: what the oracle said and what the routing did.
    bool oracleHit = false;
    bool routedHit = false;
    size_t notices = 0;

    void Handle(const UsdNotice::ObjectsChanged &notice)
    {
        ++notices;
        oracleHit = program->IsInvalidatedBy(notice);
        routedHit = RigExecNoteCaptureIndex(*cache, *memo, compiledRig,
                                            *program, notice);
    }
};

} // namespace

// Union tolerates mismatched widths: a narrower other reads as zero past
// its end, a wider one grows the set, and `grew` still answers whether any
// member was added (the fixpoint test). Reachable from planning when a
// memoized set is narrower than the dirty set.
void
TestUnionToleratesMismatchedWidths()
{
    // Wide union narrow: members kept, nothing spurious, growth honest.
    RigExecBakedClusterSet wide;
    wide.Resize(130);
    wide.Set(0);
    wide.Set(129);
    RigExecBakedClusterSet narrow;
    narrow.Resize(64);
    narrow.Set(1);
    CHECK(wide.Union(narrow));
    CHECK(wide.Test(0) && wide.Test(1) && wide.Test(129));
    CHECK(wide.Count() == 3);
    CHECK(!wide.Union(narrow));

    // Narrow union wide: grows to the wider width with every member.
    RigExecBakedClusterSet grown;
    grown.Resize(64);
    grown.Set(1);
    CHECK(grown.Union(wide));
    CHECK(grown.words.size() == wide.words.size());
    CHECK(grown.Test(0) && grown.Test(1) && grown.Test(129));
    CHECK(grown.Count() == 3);

    // Equal widths behave exactly as before.
    RigExecBakedClusterSet a;
    a.Resize(70);
    a.Set(3);
    RigExecBakedClusterSet b;
    b.Resize(70);
    b.Set(69);
    CHECK(a.Union(b));
    CHECK(a.Test(3) && a.Test(69));
    CHECK(a.Count() == 2);
    CHECK(!a.Union(b));

    // An empty other adds nothing and reports no growth, whatever the width.
    RigExecBakedClusterSet empty;
    empty.Resize(200);
    CHECK(!a.Union(empty));
    CHECK(a.Count() == 2);
    RigExecBakedClusterSet emptyNarrow;
    CHECK(!a.Union(emptyNarrow));
    CHECK(a.Count() == 2);
}

// Capture-index compiled rig invalidation, end to end on a real baked program: a
// value edit on a captured constant hits the index and drops the compiled rig's
// frames and memo; an edit the bake never read misses and leaves every
// cached frame standing.
void
TestCaptureIndexCompiledRigInvalidation()
{
    UsdStageRefPtr stage = MakeSingleMeshRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    std::vector<std::string> errors;
    if (!evaluator.Compile(&errors)) {
        for (const std::string &error : errors) {
            std::printf("  compile: %s\n", error.c_str());
        }
        CHECK(false);
        return;
    }
    std::vector<std::string> reasons;
    std::unique_ptr<RigExecBakedProgram> program =
        RigExecBakedProgram::Build(&evaluator, &reasons);
    if (!program) {
        for (const std::string &reason : reasons) {
            std::printf("  bake refused: %s\n", reason.c_str());
        }
        CHECK(false);
        return;
    }
    const uint64_t compiledRig = uint64_t(evaluator.GetCompiledRigSignature());

    RigExecFrameCache cache;
    RigExecTaskListCache memo;
    const RigExecSharedFrame pose =
        rigExecTest::ShareHandPose(MakePose(3.0, 2));
    CHECK(cache.Publish({compiledRig, 1}, RigExecTicksOfTimeCodes(1), pose));
    CHECK(cache.Publish({compiledRig, 2}, RigExecTicksOfTimeCodes(2), pose));
    CHECK(
        cache.Publish({compiledRig + 1, 1}, RigExecTicksOfTimeCodes(1), pose));
    RigExecBakedClusterSet selected;
    selected.Resize(6);
    selected.Set(1);
    memo.Store(compiledRig, "/Ctl/A", selected);
    memo.Store(compiledRig + 1, "/Ctl/A", selected);

    CaptureListener listener;
    listener.cache = &cache;
    listener.memo = &memo;
    listener.compiledRig = compiledRig;
    listener.program = program.get();
    TfNotice::Key key = TfNotice::Register(TfCreateWeakPtr(&listener),
                                           &CaptureListener::Handle);

    // An edit the bake never read: prims and properties under a path the
    // index does not name. Misses, and keeps every entry.
    listener.notices = 0;
    stage->DefinePrim(SdfPath("/Asset/Unrelated"), TfToken("Scope"));
    stage->GetPrimAtPath(SdfPath("/Asset/Unrelated"))
        .CreateAttribute(TfToken("note"), SdfValueTypeNames->String)
        .Set(std::string("unrelated"));
    CHECK(listener.notices > 0);
    CHECK(!listener.oracleHit);
    CHECK(!listener.routedHit);
    RigExecSharedFrame served;
    CHECK(cache.Lookup({compiledRig, 1}, &served));
    CHECK(cache.Lookup({compiledRig, 2}, &served));
    CHECK(cache.Stats().entryCount == 3);
    CHECK(memo.Size() == 2);

    // A value edit on a captured constant: the control's default avar has
    // no samples and no connections, so the bake captured it and the edit
    // hits the rebuild index. Drops the compiled rig, keeps the other.
    listener.notices = 0;
    stage->GetPrimAtPath(SdfPath("/Asset/Rig/AlongX"))
        .GetAttribute(TfToken("avars:tx"))
        .Set(11.0);
    CHECK(listener.notices > 0);
    CHECK(listener.oracleHit);
    CHECK(listener.routedHit);
    CHECK(!cache.Lookup({compiledRig, 1}, &served));
    CHECK(!cache.Lookup({compiledRig, 2}, &served));
    CHECK(cache.Lookup({compiledRig + 1, 1}, &served));
    CHECK(cache.Stats().entryCount == 1);
    CHECK(memo.Size() == 1);
    RigExecBakedClusterSet out;
    CHECK(!memo.Lookup(compiledRig, "/Ctl/A", &out));
    CHECK(memo.Lookup(compiledRig + 1, "/Ctl/A", &out));

    TfNotice::Revoke(key);
}

// Known-empty is distinct from unknown: a universe member with no seeds
// retires nothing (and plans a zero-work Hit when it alone moved), while
// a foreign ID retires everything. The three-way branch, plus the
// universe that backs it.
void
TestKnownEmptyVsUnknown()
{
    const RigExecBakedProgramImpl program = MakeDiamond(false);
    RigExecOutputAffectedIndex index;
    index.Build(program, 7);
    index.MapControl("/Ctl/A", {1});
    index.MapControl("/Ctl/Empty", {});
    CHECK(index.IsKnownControl("/Ctl/A"));
    CHECK(index.IsKnownControl("/Ctl/Empty"));
    CHECK(!index.IsKnownControl("/Ctl/Nope"));
    CHECK(!index.IsKnownControl(""));
    const std::vector<RigExecControlId> universe = index.ControlUniverse();
    const auto has = [&](const char *id) {
        return std::find(universe.begin(), universe.end(),
                         RigExecControlId(id)) != universe.end();
    };
    CHECK(has("/Ctl/A"));
    CHECK(has("/Ctl/Empty"));
    CHECK(!has("/Ctl/Nope"));

    CHECK(index.SeedsForControl("/Ctl/Empty").empty());
    CHECK(SetIs(index.AffectedByControls({"/Ctl/Empty"}), {}));
    CHECK(SetIs(index.AffectedByControls({"/Ctl/Nope"}), {0, 1, 2, 3, 4, 5}));
    // A known-empty member contributes nothing to a union.
    CHECK(SetIs(index.AffectedByControls({"/Ctl/Empty", "/Ctl/A"}), {1, 3, 4}));
    // But it does not dilute a foreign member's conservatism.
    CHECK(SetIs(index.AffectedByControls({"/Ctl/Empty", "/Ctl/Nope"}),
                {0, 1, 2, 3, 4, 5}));

    // Planning: a moved known-empty control is a Hit with zero work.
    const RigExecRetainedFrameState cached =
        MakeRetained(7, 6, RigExecTicksOfTimeCodes(1),
                     {{"/Ctl/Empty", 1.0}, {"/Ctl/A", 1.0}});
    const std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecCanReuseRetainedPose(
        index, cached, 7,
        MakeInputs(RigExecTicksOfTimeCodes(1),
                   {{"/Ctl/Empty", 2.0}, {"/Ctl/A", 1.0}}),
        noOverrides));
}

// The notice adapter over explicit path lists: property paths contribute
// both granularities, shadowed info-only ancestor prims contribute
// nothing, and everything else stays conservative.
void
TestNoticeAdapterPaths()
{
    const std::vector<SdfPath> none;
    using Ids = std::vector<RigExecControlId>;
    // A property contributes itself plus its prim; the ancestors it
    // shadows contribute nothing.
    CHECK(RigExecNoticeControlIdsFromPaths(
              none, {SdfPath("/A/B.attr"), SdfPath("/A/B"), SdfPath("/A")},
              none) == Ids({"/A/B", "/A/B.attr"}));
    // A lone prim path is an unspecified change under it: kept.
    CHECK(RigExecNoticeControlIdsFromPaths(none, {SdfPath("/X")}, none) ==
          Ids({"/X"}));
    // Twins never shadow each other into silence.
    CHECK(RigExecNoticeControlIdsFromPaths(none, {SdfPath("/P"), SdfPath("/P")},
                                           none) == Ids({"/P"}));
    // Empty paths normalize to nothing.
    CHECK(RigExecNoticeControlIdsFromPaths(none, {SdfPath::EmptyPath()}, none)
              .empty());
    // Resynced paths are never filtered, even with info beneath them.
    CHECK(RigExecNoticeControlIdsFromPaths({SdfPath("/R")}, {SdfPath("/R.a")},
                                           none) == Ids({"/R", "/R.a"}));
    // A resync at the prim names the change its info twin only echoes.
    CHECK(RigExecNoticeControlIdsFromPaths({SdfPath("/R")}, {SdfPath("/R")},
                                           none) == Ids({"/R"}));
    // Resolved-asset resyncs contribute like any resync.
    CHECK(RigExecNoticeControlIdsFromPaths(
              none, none, {SdfPath("/Ext/File")}) == Ids({"/Ext/File"}));
}

// The adapter against a real notice: a value edit's packaging carries
// ancestor prims, and the adapter keeps the property plus its prim while
// the ancestors shadow out.
void
TestNoticeAdapterRealNotice()
{
    UsdStageRefPtr stage = MakeSingleMeshRig();
    struct AdapterListener : public TfWeakBase {
        std::vector<RigExecControlId> lastIds;
        size_t notices = 0;
        void Handle(const UsdNotice::ObjectsChanged &notice)
        {
            ++notices;
            lastIds = RigExecNoticeControlIds(notice);
        }
    };
    AdapterListener listener;
    TfNotice::Key key = TfNotice::Register(TfCreateWeakPtr(&listener),
                                           &AdapterListener::Handle);
    stage->GetPrimAtPath(SdfPath("/Asset/Rig/AlongX"))
        .GetAttribute(TfToken("avars:tx"))
        .Set(11.0);
    CHECK(listener.notices > 0);
    const auto has = [&](const char *id) {
        return std::find(listener.lastIds.begin(), listener.lastIds.end(),
                         RigExecControlId(id)) != listener.lastIds.end();
    };
    CHECK(has("/Asset/Rig/AlongX.avars:tx"));
    CHECK(has("/Asset/Rig/AlongX"));
    CHECK(!has("/Asset/Rig"));
    CHECK(!has("/Asset"));
    TfNotice::Revoke(key);
}

// Override seeds: the attribute override on prim-plus-attribute reaches
// its inputs' clusters, and anything unplaceable (computation, unknown,
// folded, or merely routed) reaches nothing -- left foreign, never
// admitted seedless.
void
TestOverrideSeeds()
{
    RigExecBakedProgramImpl program{};
    program.clustering.clusters.resize(3);
    program.steps.resize(3);
    program.steps[0].overrideInputs = {0};
    program.steps[0].cluster = 0;
    program.steps[1].overrideInputs = {1};
    program.steps[1].cluster = 1;
    program.steps[2].cluster = 2;
    program.overridableInputs[SdfPath("/P.a")] = {0, 1};
    program.folded.insert(SdfPath("/F.b"));
    program.overridableInputs[SdfPath("/F.b")] = {2};
    program.resolvedRoutedPrims.insert(SdfPath("/R"));

    RigExecValueOverride place;
    place.prim = SdfPath("/P");
    place.attribute = TfToken("a");
    CHECK(RigExecOverrideSeeds(program, place) == std::vector<int>({0, 1}));

    RigExecValueOverride computation;
    computation.prim = SdfPath("/P");
    computation.computation = TfToken("computeX");
    CHECK(RigExecOverrideSeeds(program, computation).empty());

    RigExecValueOverride unknown;
    unknown.prim = SdfPath("/Q");
    unknown.attribute = TfToken("z");
    CHECK(RigExecOverrideSeeds(program, unknown).empty());

    RigExecValueOverride folded;
    folded.prim = SdfPath("/F");
    folded.attribute = TfToken("b");
    CHECK(RigExecOverrideSeeds(program, folded).empty());

    RigExecValueOverride routed;
    routed.prim = SdfPath("/R");
    routed.attribute = TfToken("anything");
    CHECK(RigExecOverrideSeeds(program, routed).empty());

    // The avar half: an override on a bound avar reaches its provider's
    // compose cluster through the value comparison, even though no step
    // carries its index.
    RigExecBakedProgramImpl avars{};
    avars.clustering.clusters.resize(2);
    avars.cones.avarCluster = {0, 1};
    avars.overridableInputs[SdfPath("/A.v")] = {5};
    RigExecBakedProgramImpl::AvarBinding bound;
    bound.slot = 11;
    bound.input.overrideIndex = 5;
    avars.avarBindings.push_back(bound);
    RigExecValueOverride avar;
    avar.prim = SdfPath("/A");
    avar.attribute = TfToken("v");
    CHECK(RigExecOverrideSeeds(avars, avar) == std::vector<int>({1}));
}

// Planner/executor parity (plan 2.1): at a moved time the plan re-runs
// the always-dirty set plus the varying closure (not just Always), and
// standing overrides dirty the override closure even when no value moved.

namespace {

// The nested space-switch rig of testRigExecFrozenContext: S sits under P
// and is switched into [Other, world]; P is switched into [C, world] with C
// under S. S resolves first and recomposes P's pre-switch frame from P's
// avars, so S's compose step reads P's avars outside its own group.
UsdStageRefPtr
MakeNestedSpaceSwitchRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto control = [&stage](const char *path, double x) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecControl"));
        GfMatrix4d rest(1.0);
        rest.SetTranslateOnly(GfVec3d(x, 100.0, 0.0));
        prim.GetAttribute(TfToken("rest:space")).Set(rest);
        return prim;
    };
    const UsdPrim other = control("/Asset/Rig/Other", 50.0);
    const UsdPrim p = control("/Asset/Rig/P", 0.0);
    const UsdPrim s = control("/Asset/Rig/P/S", 10.0);
    const UsdPrim c = control("/Asset/Rig/P/S/C", 15.0);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const double pActive[4] = {0.0, 1.0, 0.5, 0.0};
    const double sActive[4] = {0.5, 0.0, 1.0, 0.5};
    const auto spaces = [&stage](const char *name, const UsdPrim &target,
                                 const UsdPrim &source,
                                 const double(&keys)[4]) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecSpaceSwitch"));
        prim.CreateRelationship(TfToken("rigExec:target"))
            .SetTargets({target.GetPath()});
        prim.CreateRelationship(TfToken("rigExec:sources"))
            .SetTargets({source.GetPath(), SdfPath("/Asset/Rig")});
        UsdAttribute active = prim.CreateAttribute(
            TfToken("inputs:activeSpace"), SdfValueTypeNames->Double);
        for (int t = 0; t < 4; ++t) {
            active.Set(keys[t], UsdTimeCode(double(t + 1)));
        }
    };
    spaces("sSpaces", s, other, sActive);
    spaces("pSpaces", p, c, pActive);
    UsdAttribute tx = other.GetAttribute(TfToken("avars:tx"));
    UsdAttribute rz = p.GetAttribute(TfToken("avars:rz"));
    for (int t = 1; t <= 4; ++t) {
        tx.Set(10.0 * double(t), UsdTimeCode(double(t)));
        rz.Set(7.5 * double(t) - 12.0, UsdTimeCode(double(t)));
    }
    return stage;
}

} // namespace

// Warm frozen jobs use the same value-cutoff engine as live evaluation,
// including provider versions read by nested space switches.
void
TestRecomposedVersionSeedsSparseReuse()
{
    UsdStageRefPtr stage = MakeNestedSpaceSwitchRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const UsdTimeCode time(1.0);
    CHECK(evaluator.Evaluate(time).valid);
    std::string error;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace != nullptr);
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature =
        uint64_t(evaluator.GetCompiledRigSignature());
    context.slotCount = frozen->program->paths.size();
    const auto run = [&](const std::vector<RigExecValueOverride> &overrides) {
        evaluator.SetInteractiveOverrides(overrides);
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, time, overrides, &inputs,
                                       &error));
        context.varyingInputCount = inputs.values.size();
        const RigExecRigPose live = evaluator.Evaluate(time);
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        CHECK(live.valid && pose.valid && report.ran);
        RigExecRigPose diff;
        RigExecComparePoses(live, pose, &diff);
        CHECK(diff.comparisonMismatches == 0);
        CHECK(pose.executedOpCount == report.region.size());
        return pose.executedOpCount;
    };
    run({});
    CHECK(run({}) == 0);
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/P");
    drag.attribute = TfToken("avars:rz");
    drag.value = VtValue(40.0);
    CHECK(run({drag}) > 0);
    CHECK(run({drag}) == 0);
    CHECK(run({}) > 0);
    CHECK(run({}) == 0);
    // A workspace cannot be silently reused for a different source compiled rig.
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(evaluator, time, {}, &inputs, &error));
    context.varyingInputCount = inputs.values.size();
    ++context.compiledRigSignature;
    CHECK(!RigExecEvaluateFrozen(context, inputs,
                                 RigExecMakeProductionStepRunner())
               .valid);
    --context.compiledRigSignature;
    CHECK(run({}) == 0);
}

int
main()
{
    // The codeless schema has to be loadable before a RigExecControl means
    // anything to exec; ctest runs this with no plugin path set. The define
    // comes from CMake's test registration, as in testRigExecChainLevels.
    PlugRegistry::GetInstance().RegisterPlugins(RIGEXEC_SCHEMA_RESOURCE_DIR);

    TestGoNoGo();
    TestSparseCones();
    TestOutputAffectedIndex();
    TestLadderLeafUsesUnifiedCone();
    TestTaskListCache();
    TestChangedControls();
    TestPlanSparseReuse();
    TestPlanTimeRule();
    TestUpstreamMissesSparseReuse();
    TestVaryingRevisionLeavesMissSparseReuse();
    TestRetainedPublishAndCompiledRigEviction();
    TestCandidateIndex();
    TestUnionToleratesMismatchedWidths();
    TestCaptureIndexCompiledRigInvalidation();
    TestKnownEmptyVsUnknown();
    TestNoticeAdapterPaths();
    TestNoticeAdapterRealNotice();
    TestOverrideSeeds();
    TestRecomposedVersionSeedsSparseReuse();
    TestRetainedBytesUnchangedByTheOrder();
    TestRetainedBytesShareTheStaticTable();
    TestRetainedFrameKeepsWhatReuseCompares();
    TestOneBufferListedTwiceFitsOnce();
    TestRetainedFrameSharesItsConstants();
    TestSharedTablesChargeOnceWhileHeld();
    // The shared cone table.
    TestTheAffectedIndexSharesTheCones();
    if (failures == 0) {
        std::printf("PASS testRigExecFrameCacheSparsity\n");
    } else {
        std::printf("FAIL testRigExecFrameCacheSparsity: %d failure(s)\n",
                    failures);
    }
    return failures == 0 ? 0 : 1;
}
