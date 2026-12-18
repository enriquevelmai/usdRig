// The baked program's step graph must describe the straight line it replaced.
// Every other suite asserts on what a frame PUBLISHES, which the serial
// executor gets right by running the steps in program order whatever the
// edges say. That is exactly why the edges need a test of their own: they are
// the part of this design nothing else exercises yet, and the first thing the
// parallel executor will trust. So this suite asks the questions whose
// wrong answer makes a parallel run wrong while leaving a serial run
// perfect (and the one whose wrong answer makes a CONE wrong while leaving
// both executors perfect):
//   * every edge points FORWARD in program order, so running the steps in
//     index order is always a topological order;
//   * every declared read either has a writer earlier in the program or names
//     a domain the prologue fills, so nothing reads a slot the graph never
//     produced;
//   * two steps that declare overlapping WRITES are ordered with respect to
//     each other, so no schedule can run them at once;
//   * a step that read-modify-writes a slot declares the READ as well, so no
//     cone can skip it in a generation that moved the slot;
//   * the report is deterministic, so a schedule can be diffed between two
//     builds of the same stage and a change in it is a change someone made;
//   * the validator Build refuses programs with accepts every rig here and
//     rejects, by name, each malformed graph the edge sweep cannot see.
// The geometry section below asks the two questions the vertex partition
// adds: that the chunks of a skin revision cover every vertex exactly once
// and that no chunk is missing an influence one of its own vertices names --
// a chunk that skins a vertex against an identity it never noticed is a
// silently wrong deformation, not a crash -- and that a revision whose packet
// the frame rejects passes its preceding points through exactly as the
// dynamic path does, which is the fuse's decision.
// argv[1] = path to the examples directory (containing biped/Biped.usda).
#include "rigExec/api/bakedProgram.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExecExampleSample.h"
#include "rigExecBakedOriginStep.h"
#include "rigExec/internal/weightField.h"
#include "rigExec/internal/bakedSchedule.h"
#include "rigExec/internal/bakedOpGraph.h"
#include "rigExec/internal/bakedOpValues.h"
#include "rigExec/api/frozenContext.h"
#include "rigExec/internal/frozenProgram.h"
#include "rigExec/internal/frameCacheSparsity.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/gfDualQuat.h"
#include "rigExecMath/pointRanges.h"
#include "rigExecMath/simdKernels.h"
#include "rigExec/api/gfSolvers.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/internal/valueAddress.h"

#include "pxr/base/gf/vec3f.h"
#include "pxr/base/plug/registry.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/tf/errorMark.h"
#include "pxr/base/tf/getenv.h"
#include "pxr/base/tf/setenv.h"
#include "pxr/base/tf/pathUtils.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/base/work/threadLimits.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/primRange.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/stage.h"

#include "rigExecPoseCompare.h"
#include "rigExecFrameRead.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace rigExec;
using rigExecTest::ReadFrame;

PXR_NAMESPACE_USING_DIRECTIVE

static int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

static SdfPath
FindRig(const UsdStageRefPtr &stage)
{
    for (const UsdPrim &prim : stage->Traverse()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            return prim.GetPath();
        }
    }
    return SdfPath();
}

namespace {

/// One compiled, baked rig, kept alive together with the stage and evaluator
/// the program points into.
struct BuiltProgram {
    UsdStageRefPtr stage;
    std::unique_ptr<RigExecRigEvaluator> evaluator;
    std::unique_ptr<RigExecBakedProgram> program;
};

BuiltProgram
BuildStage(const UsdStageRefPtr &stage)
{
    BuiltProgram built;
    built.stage = stage;
    if (!built.stage) {
        return built;
    }
    const SdfPath rigPath = FindRig(built.stage);
    if (rigPath.IsEmpty()) {
        return built;
    }
    built.evaluator =
        std::make_unique<RigExecRigEvaluator>(built.stage, rigPath);
    std::vector<std::string> errors;
    if (!built.evaluator->Compile(&errors)) {
        return built;
    }
    std::vector<std::string> reasons;
    built.program = RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
    if (!built.program) {
        for (const std::string &reason : reasons) {
            std::printf("    not bakeable: %s\n", reason.c_str());
        }
    }
    return built;
}

BuiltProgram
Build(const std::string &stagePath)
{
    return BuildStage(UsdStage::Open(stagePath));
}

/// Defines matrix mover \p path moving \p target on \p driver.
UsdPrim
DefineChainMover(const UsdStageRefPtr &stage, const SdfPath &path,
                 const SdfPath &target, const SdfPath &driver)
{
    const UsdPrim mover =
        stage->DefinePrim(path, TfToken("RigExecMatrixMover"));
    mover.ApplyAPI(TfToken("RigExecMoverAPI"));
    mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
    mover.GetRelationship(TfToken("rigExec:transform")).SetTargets({driver});
    return mover;
}

/// A rig whose chain carries THREE revisions, which none of the example
/// stages does: the biped's two chains hold one revision each, so the rules
/// about reading a chain's running value are vacuous on them.
///
/// Three matrix movers on one points attribute is the shape
/// tests/testRigExecInteractive drives, and it is the shape that found the
/// missing RevisionDone declaration under the parallel executor. Built here
/// so the declaration is checked by a test rather than by remembering to run
/// one environment.
UsdStageRefPtr
MakeStackedChainStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim driver = stage->DefinePrim(SdfPath("/Asset/Rig/Driver"),
                                             TfToken("RigExecControl"));
    driver.GetAttribute(TfToken("avars:tx")).Set(1.0);
    const SdfPath target("/Asset/Shape.points");
    const UsdPrim shape =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Points"));
    shape.GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0)});
    shape.GetAttribute(TfToken("extent"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0)});
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    for (int i = 0; i < 3; ++i) {
        DefineChainMover(stage,
                         SdfPath("/Asset/Rig/Movers/M" + std::to_string(i)),
                         target, driver.GetPath())
            .GetAttribute(TfToken("inputs:defaultWeight"))
            .Set(1.0f);
    }
    return stage;
}

/// MakeStackedChainStage's three matrix movers, with M0 on a driver of its
/// own that moves at frames 1, 2 and 3, and M1 and M2 on one that stands
/// still. \p firstWeight is M0's inputs:defaultWeight; zero makes its points
/// the ones it entered with however its driver moves. \p failMiddle gives M1
/// an out-of-range weight at frame 2 only, which stops that frame.
UsdStageRefPtr
MakeAnimatedChainStage(float firstWeight, bool failMiddle)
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
        const UsdPrim mover = DefineChainMover(
            stage, SdfPath("/Asset/Rig/Movers/M" + std::to_string(i)), target,
            i == 0 ? moving.GetPath() : still.GetPath());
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

/// A rig whose JOINT slots carry two solver commits each, which no example
/// stage has: every shipped multi-solver rig resolves to one writer per joint
/// through the rest-reference relaxation, so "two writes of one pose slot" is
/// only ever a solver followed by a constraint there.
///
/// rigExec:joints is an ordered write, so an FK chain and a two-bone IK may
/// both name the same three joints. That is two SolverCommit steps declaring
/// one slot, which is the shape the SSA ladder was built for and the shape
/// the storage rules below would be vacuous about otherwise.
UsdStageRefPtr
MakeStackedSolversStage()
{
    const auto rest = [](double x, double y, double z) {
        GfMatrix4d m(1.0);
        m.SetTranslateOnly(GfVec3d(x, y, z));
        return m;
    };
    const auto define = [](const UsdStageRefPtr &stage, const char *path,
                           const char *type) {
        return stage->DefinePrim(SdfPath(path), TfToken(type));
    };
    const auto targets = [](const UsdPrim &prim, const char *name,
                            const SdfPathVector &paths) {
        UsdRelationship rel = prim.GetRelationship(TfToken(name));
        if (!rel)
            rel = prim.CreateRelationship(TfToken(name));
        rel.SetTargets(paths);
    };

    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    define(stage, "/Asset", "Xform");
    define(stage, "/Asset/Rig", "RigExecRoot");

    const UsdPrim hipRoot =
        define(stage, "/Asset/Rig/Controls/HipRoot", "RigExecControl");
    hipRoot.GetAttribute(TfToken("rest:space")).Set(rest(0, 8, 0));
    const UsdPrim footIk =
        define(stage, "/Asset/Rig/Controls/FootIK", "RigExecControl");
    footIk.GetAttribute(TfToken("avars:ty")).Set(0.8);
    const UsdPrim kneePole =
        define(stage, "/Asset/Rig/Controls/KneePole", "RigExecControl");
    kneePole.GetAttribute(TfToken("rest:space")).Set(rest(0, 4, 3));

    const UsdPrim fkHip =
        define(stage, "/Asset/Rig/Controls/FkHip", "RigExecControl");
    fkHip.GetAttribute(TfToken("rest:space")).Set(rest(0, 8, 0));
    fkHip.GetAttribute(TfToken("avars:rz")).Set(20.0);
    const UsdPrim fkKnee =
        define(stage, "/Asset/Rig/Controls/FkHip/FkKnee", "RigExecControl");
    fkKnee.GetAttribute(TfToken("rest:space")).Set(rest(4, 0, 0));
    const UsdPrim fkAnkle = define(
        stage, "/Asset/Rig/Controls/FkHip/FkKnee/FkAnkle", "RigExecControl");
    fkAnkle.GetAttribute(TfToken("rest:space")).Set(rest(4, 0, 0));

    const UsdPrim hip = define(stage, "/Asset/Rig/Joints/Hip", "RigExecJoint");
    hip.GetAttribute(TfToken("rest:space")).Set(rest(0, 8, 0));
    const UsdPrim knee =
        define(stage, "/Asset/Rig/Joints/Hip/Knee", "RigExecJoint");
    knee.GetAttribute(TfToken("rest:space")).Set(rest(4, 0, 0));
    const UsdPrim ankle =
        define(stage, "/Asset/Rig/Joints/Hip/Knee/Ankle", "RigExecJoint");
    ankle.GetAttribute(TfToken("rest:space")).Set(rest(4, 0, 0));
    const SdfPathVector chain{hip.GetPath(), knee.GetPath(), ankle.GetPath()};

    const UsdPrim ik =
        define(stage, "/Asset/Rig/Solvers/LegIK", "RigExecTwoBoneIk");
    targets(ik, "rigExec:rootControl", {hipRoot.GetPath()});
    targets(ik, "rigExec:effectorControl", {footIk.GetPath()});
    targets(ik, "rigExec:poleControl", {kneePole.GetPath()});
    targets(ik, "rigExec:joints", chain);

    const UsdPrim fk =
        define(stage, "/Asset/Rig/Solvers/LegFK", "RigExecFkChain");
    targets(fk, "rigExec:controls",
            {fkHip.GetPath(), fkKnee.GetPath(), fkAnkle.GetPath()});
    targets(fk, "rigExec:joints", chain);
    return stage;
}

/// A dense bitset over steps, for the reachability the write-conflict check
/// needs: two steps that write the same slot must be ordered, and the edge
/// that orders them is often two hops away because a third step wrote
/// between them.
class Reachability {
public:
    explicit Reachability(const std::vector<RigExecBakedStep> &steps)
        : _words((steps.size() + 63) / 64), _bits(steps.size() * _words, 0)
    {
        // Program order is a topological order, so one forward pass closes
        // the relation: a step reaches whatever its predecessors reached,
        // plus the predecessors themselves.
        for (size_t index = 0; index < steps.size(); ++index) {
            uint64_t *row = &_bits[index * _words];
            for (const int pred : steps[index].preds) {
                row[size_t(pred) / 64] |= uint64_t(1) << (size_t(pred) % 64);
                const uint64_t *predecessor = &_bits[size_t(pred) * _words];
                for (size_t w = 0; w < _words; ++w) {
                    row[w] |= predecessor[w];
                }
            }
        }
    }

    bool Ordered(size_t earlier, size_t later) const
    {
        return (_bits[later * _words + earlier / 64] >> (earlier % 64)) &
               uint64_t(1);
    }

    size_t WordCount() const
    {
        return _words;
    }
    const uint64_t *Row(size_t later) const
    {
        return &_bits[later * _words];
    }

private:
    size_t _words;
    std::vector<uint64_t> _bits;
};

// Index exact typed slots, retaining each range site once per query. Overlap
// of several slots is still one range-pair conflict, as in the exhaustive test.
class WriteSiteIndex {
public:
    using Site = std::pair<size_t, size_t>;
    explicit WriteSiteIndex(const std::vector<RigExecBakedStep> &steps)
    {
        for (size_t step = 0; step < steps.size(); ++step)
            for (size_t range = 0; range < steps[step].writes.size(); ++range) {
                const auto &write = steps[step].writes[range];
                _all[write.domain].push_back({{step, range}, write});
                if (!CanIndex(write))
                    _unindexed[write.domain].push_back({{step, range}, write});
                else
                    for (uint32_t slot = write.begin; slot < write.end; ++slot)
                        _sites[{write.domain, slot}].push_back({step, range});
            }
    }
    std::vector<Site> Overlapping(const RigExecBakedSlotRange &range) const
    {
        std::vector<Site> result;
        if (CanIndex(range))
            for (uint32_t slot = range.begin; slot < range.end; ++slot) {
                const auto found = _sites.find({range.domain, slot});
                if (found != _sites.end())
                    result.insert(result.end(), found->second.begin(),
                                  found->second.end());
            }
        // Large and malformed ranges use bounded interval queries. Empty
        // intervals may still satisfy Overlaps' original inequalities.
        const auto &fallback = CanIndex(range) ? _unindexed : _all;
        const auto found = fallback.find(range.domain);
        if (found != fallback.end())
            for (const auto &site : found->second)
                if (site.second.Overlaps(range))
                    result.push_back(site.first);
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

private:
    static bool CanIndex(const RigExecBakedSlotRange &range)
    {
        return !range.IsEmpty() && uint64_t(range.end) - range.begin <= 4096;
    }
    std::map<std::pair<RigExecBakedSlotDomain, uint32_t>, std::vector<Site>>
        _sites;
    std::map<RigExecBakedSlotDomain,
             std::vector<std::pair<Site, RigExecBakedSlotRange>>>
        _all, _unindexed;
};

// The four exhaustive quantified conditions, with candidates restricted only
// by exact domain/slot overlap. Witnesses retain range multiplicity and order.
using AccessWitness = std::array<size_t, 5>;
template <class Report>
void
IndexedAccessViolations(const std::vector<RigExecBakedStep> &steps,
                        const Reachability &reachable, Report report)
{
    const WriteSiteIndex writes(steps);
    for (size_t step = 0; step < steps.size(); ++step) {
        for (size_t r = 0; r < steps[step].reads.size(); ++r) {
            const auto &read = steps[step].reads[r];
            const auto candidates = writes.Overlapping(read);
            if (!RigExecBakedIsSourceDomain(read.domain) && !read.IsEmpty()) {
                bool earlier = false;
                for (const auto &site : candidates)
                    earlier = earlier || site.first < step;
                if (!earlier)
                    report(AccessWitness{0, step, r, 0, 0});
            }
            for (const auto &site : candidates) {
                if (site.first < step && !reachable.Ordered(site.first, step))
                    report(AccessWitness{2, site.first, site.second, step, r});
                else if (site.first > step &&
                         !RigExecBakedIsVersionedDomain(read.domain) &&
                         !reachable.Ordered(step, site.first))
                    report(AccessWitness{3, step, r, site.first, site.second});
            }
        }
        for (size_t r = 0; r < steps[step].writes.size(); ++r)
            for (const auto &site : writes.Overlapping(steps[step].writes[r]))
                if (site.first < step && !reachable.Ordered(site.first, step))
                    report(AccessWitness{1, site.first, site.second, step, r});
    }
}

void
TestTheGraphDescribesTheProgram(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    CHECK(!B.steps.empty());

    // (1) Every edge points forward, and the identity permutation is
    // therefore a topological order -- which is what "the serial executor
    // runs the steps in program order" is allowed to mean.
    size_t edges = 0;
    for (size_t index = 0; index < B.steps.size(); ++index) {
        for (const int pred : B.steps[index].preds) {
            ++edges;
            if (pred < 0 || size_t(pred) >= index) {
                ++failures;
                std::printf("FAIL %s: step %zu (%s) depends on step %d, "
                            "which is not earlier in program order\n",
                            name, index, B.steps[index].label.c_str(), pred);
            }
        }
        // preds and succs describe the same relation.
        for (const int succ : B.steps[index].succs) {
            if (succ < 0 || size_t(succ) <= index) {
                ++failures;
                std::printf("FAIL %s: step %zu names successor %d\n", name,
                            index, succ);
            }
        }
    }
    CHECK(edges > 0);

    // (2--4) Producer existence and unordered write/write or read/write
    // conflicts, queried by the exact typed values each range names.
    const Reachability reachable(B.steps);
    size_t conflicts = 0, races = 0;
    IndexedAccessViolations(B.steps, reachable, [&](const AccessWitness &w) {
        const auto &earlier = B.steps[w[1]];
        if (w[0] == 0) {
            const auto &read = earlier.reads[w[2]];
            ++failures;
            std::printf("FAIL %s: step %zu (%s) reads %s[%u,%u) which no "
                        "earlier step writes\n",
                        name, w[1], earlier.label.c_str(),
                        RigExecBakedSlotDomainName(read.domain), read.begin,
                        read.end);
            return;
        }
        const auto &later = B.steps[w[3]];
        if (w[0] == 1) {
            const auto &write = later.writes[w[4]];
            if (++conflicts <= 4)
                std::printf("FAIL %s: steps %zu (%s) and %zu (%s) both write "
                            "%s[%u,%u) with no edge between them\n",
                            name, w[1], earlier.label.c_str(), w[3],
                            later.label.c_str(),
                            RigExecBakedSlotDomainName(write.domain),
                            write.begin, write.end);
        } else {
            const auto &range =
                w[0] == 2 ? earlier.writes[w[2]] : earlier.reads[w[2]];
            if (++races <= 4)
                std::printf("FAIL %s: step %zu (%s) %s %s[%u,%u) that "
                            "unordered step %zu (%s) %s\n",
                            name, w[1], earlier.label.c_str(),
                            w[0] == 2 ? "writes" : "reads",
                            RigExecBakedSlotDomainName(range.domain),
                            range.begin, range.end, w[3], later.label.c_str(),
                            w[0] == 2 ? "reads" : "writes");
        }
    });
    failures += int(conflicts);
    if (races) {
        ++failures;
        std::printf("FAIL %s: %zu unordered read/write slot overlap(s)\n", name,
                    races);
    }
    // (6) An unsplit commit declares a READ of every candidate slot it
    // measures its delta against, and every commit declares the versions its
    // write-back carries. ComputeCommitDeltas takes B.fin[slot] as
    // it stood BEFORE the commit and the write-back then overwrites that
    // slot, so the read is not implied by the write: a cone that sees only
    // the write is free to skip the commit in a generation that moved the
    // slot, and the delta -- and so every descendant the commit propagates
    // to -- is then measured against the commit's own last answer. It is
    // asserted here because the symptom is invisible in a serial run, and invisible
    // in every published value of a commit that has no descendants: what
    // caught it was the cone verifier at one cluster per step.
    // The same rule covers what the write-back CARRIES, on whichever step
    // performs it: FinishCommit copies the version it found into its own
    // storage wherever it declines to write, so a solver commit reads the
    // PoseBase version of every candidate and every descendant, and the
    // split arrangement's APPLY step reads the PoseFin version of every
    // candidate -- none of which the write implies either. Neither can race
    // (the same step writes those slots, so check (3) has already ordered it
    // against every other writer), which is exactly why nothing caught the
    // omission: what is at stake is a graph that says what its steps touch.
    const auto declaresRead = [](const RigExecBakedStep &step,
                                 RigExecBakedSlotDomain domain, int slot) {
        for (const RigExecBakedSlotRange &read : step.reads) {
            if (read.domain == domain && read.begin <= uint32_t(slot) &&
                uint32_t(slot) < read.end) {
                return true;
            }
        }
        return false;
    };
    for (size_t index = 0; index < B.steps.size(); ++index) {
        const RigExecBakedStep &step = B.steps[index];
        const RigExecBakedStepIdentity id = RigExecBakedIdentityOf(B, step);
        const bool head = step.kind == RigExecBakedStepKind::OpNode &&
                          (id.kind == RigExecBakedOpOriginKind::SolverCommit ||
                           id.kind == RigExecBakedOpOriginKind::CommitApply);
        if (!head || id.object < 0 || size_t(id.object) >= B.commits.size()) {
            continue;
        }
        const RigExecBakedCommit &commit = B.commits[size_t(id.object)];
        const auto require = [&](RigExecBakedSlotDomain domain, int slot,
                                 const char *what) {
            if (declaresRead(step, domain, slot)) {
                return;
            }
            ++failures;
            std::printf("FAIL %s: step %zu (%s) %s %s[%d] without "
                        "declaring the read\n",
                        name, index, step.label.c_str(), what,
                        RigExecBakedSlotDomainName(domain), slot);
        };
        for (size_t pos = 0; pos < commit.slots.size(); ++pos) {
            if (head)
                require(RigExecBakedSlotDomain::PoseFin, commit.slotReads[pos],
                        "measures a delta against");
            require(RigExecBakedSlotDomain::PoseFin, commit.slotCarry[pos],
                    "carries");
            if (commit.solverOutput)
                require(RigExecBakedSlotDomain::PoseBase,
                        commit.slotBaseCarry[pos], "carries");
        }
        for (size_t k = 0; k < commit.propagate.size(); ++k) {
            const auto carry = [&](RigExecBakedSlotDomain domain,
                                   uint32_t value,
                                   const auto &candidateWrites) {
                bool earlierCandidate = false;
                for (size_t pos = 0;
                     pos < commit.slots.size() && pos < candidateWrites.size();
                     ++pos)
                    if (commit.slots[pos] == commit.propagate[k].first &&
                        candidateWrites[pos] == value)
                        earlierCandidate = true;
                if (!earlierCandidate)
                    require(domain, value, "carries");
            };
            carry(RigExecBakedSlotDomain::PoseFin, commit.descendantCarry[k],
                  commit.slotWrites);
            if (commit.solverOutput)
                carry(RigExecBakedSlotDomain::PoseBase,
                      commit.descendantBaseCarry[k], commit.slotBaseWrites);
        }
    }

    std::printf("  %s: %zu step(s), %zu edge(s)\n", name, B.steps.size(),
                edges);
}

/// The clustering is a partition of the steps, and the graph it induces is
/// acyclic -- at every grain, because a grain is a performance knob and a
/// knob that could change an answer is not one.
///
/// Three grains: 0, which puts every step in its own cluster and exposes
/// every edge the graph has; the one Build chose; and 200 microseconds,
/// which on any of these rigs packs most of the program into a handful of
/// clusters. The acceptance matrix runs the rigs under all three, so what
/// this suite adds is the structural claim the dumps cannot see.
void
TestTheClusteringIsSound(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program)
        return;
    const auto &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    std::string error;
    CHECK(RigExecValidateOpClusters(*B.opGraph, &error));
    size_t batches = 0, batched = 0;
    for (const RigExecOpCluster &cluster : B.opGraph->clusters) {
        if (!cluster.batch)
            continue;
        ++batches;
        batched += cluster.members.size();
        CHECK(B.opProgram != nullptr);
        if (!B.opProgram)
            break;
        const auto &layout = B.opProgram->layout;
        const RigExecBakedStep &first =
            B.steps[B.opGraph->ops[cluster.members.front()].originalIndex];
        const uint32_t batch = layout.batchOf[size_t(first.object)];
        CHECK(layout.batchSizes[batch] == cluster.members.size());
        for (const uint32_t c : cluster.members) {
            const RigExecBakedStep &step =
                B.steps[B.opGraph->ops[c].originalIndex];
            CHECK(step.kind == RigExecBakedStepKind::OpNode);
            CHECK(layout.batchOf[size_t(step.object)] == batch);
            CHECK(step.level == first.level);
            CHECK(layout.nodes[size_t(step.object)].op ==
                  layout.nodes[size_t(first.object)].op);
        }
    }
    std::printf("  %s: %zu batch cluster(s) of %zu op step(s)\n", name, batches,
                batched);
    std::vector<double> costs;
    for (const auto &op : B.opGraph->ops)
        costs.push_back(B.steps[op.originalIndex].cost);
    for (double grain : {0.0, B.clustering.grainUs, 200.0}) {
        RigExecCompiledGraph graph = *B.opGraph;
        CHECK(RigExecTranslateOpClusters(&graph, costs, grain, &error));
        CHECK(RigExecValidateOpClusters(graph, &error));
        CHECK(graph.opClusters.size() == graph.ops.size());
        std::vector<size_t> seen(graph.ops.size());
        for (size_t c = 0; c < graph.clusters.size(); ++c) {
            const auto &cluster = graph.clusters[c];
            CHECK(!cluster.members.empty() && cluster.members.size() <= 64);
            if (grain == 0)
                CHECK(cluster.members.size() == 1);
            for (uint32_t member : cluster.members) {
                CHECK(member < seen.size());
                if (member >= seen.size())
                    continue;
                ++seen[member];
                CHECK(graph.opClusters[member] == c);
            }
            for (size_t i = 1; i < cluster.members.size(); ++i) {
                const auto before = cluster.members[i - 1],
                           after = cluster.members[i];
                CHECK(graph.ops[before].successors ==
                      std::vector<uint32_t>{after});
                CHECK(graph.ops[after].predecessors ==
                      std::vector<uint32_t>{before});
            }
            for (uint32_t predecessor : cluster.predecessors)
                CHECK(predecessor < c);
        }
        for (size_t count : seen)
            CHECK(count == 1);
        std::printf("  %s grain %g: %zu common cluster(s)\n", name, grain,
                    graph.clusters.size());
    }
}

/// Two builds of one stage produce the same schedule, character for
/// character. Without this the report is a debugging aid nobody can diff;
/// with it, a schedule change shows up in a review.
void
TestTheReportIsDeterministic(const std::string &stagePath)
{
    const BuiltProgram first = Build(stagePath);
    const BuiltProgram second = Build(stagePath);
    CHECK(first.program != nullptr);
    CHECK(second.program != nullptr);
    if (!first.program || !second.program) {
        return;
    }
    const std::string a = RigExecBakedScheduleReport(
        rigExec::RigExecBakedProgramAccess::StepGraph(*first.program));
    const std::string b = RigExecBakedScheduleReport(
        rigExec::RigExecBakedProgramAccess::StepGraph(*second.program));
    CHECK(!a.empty());
    if (a == b) {
        return;
    }
    ++failures;
    std::printf("FAIL: the schedule report is not deterministic\n");
    size_t line = 0, offset = 0;
    while (offset < a.size() && offset < b.size() && a[offset] == b[offset]) {
        if (a[offset] == '\n')
            ++line;
        ++offset;
    }
    std::printf("    first difference at line %zu\n", line);
}

/// The mode the whole parity argument rests on: anything but an explicit
/// RIGEXEC_BAKED_SCHEDULE=parallel is the reference order, and asking for
/// parallel with rigExec's own threading switched off is too. The suite runs
/// under all three of those environments (verify_sched.sh), so the assertion
/// is on the MAPPING rather than on one answer.
void
TestTheModeIsTheOneTheEnvironmentAsked()
{
    const bool asked =
        TfGetenv("RIGEXEC_BAKED_SCHEDULE", "parallel") == "parallel";
    const RigExecBakedScheduleMode expected =
        asked && RigExecParallelEvaluationEnabled()
            ? RigExecBakedScheduleMode::Parallel
            : RigExecBakedScheduleMode::Serial;
    CHECK(RigExecBakedScheduleModeFromEnvironment() == expected);
}

/// A synthetic skin packet: \p influences joints, \p points vertices,
/// elementSize slots per vertex, weights and indices that vary per vertex.
RigExecMoverParameters
SyntheticSkinPacket(size_t influences, size_t points, size_t elementSize,
                    const TfToken &method)
{
    RigExecMoverParameters packet;
    packet.kind = TfToken("skin");
    packet.enabled = true;
    packet.valid = true;
    packet.skinningMethod = method;
    packet.weights = RigExecWeightPacket::Constant(1.0f);
    packet.skinElementSize = int(elementSize);
    for (size_t t = 0; t < influences; ++t) {
        GfMatrix4d matrix(1.0);
        matrix.SetTranslate(
            GfVec3d(double(t) * 0.25, double(t) * -0.125, double(t) * 0.5));
        matrix[0][0] = 1.0 + 0.01 * double(t);
        matrix[1][2] = 0.02 * double(t);
        packet.skinTransforms.push_back(matrix);
    }
    for (size_t i = 0; i < points; ++i) {
        float total = 0.0f;
        for (size_t k = 0; k < elementSize; ++k) {
            packet.skinIndices.push_back(int((i * 7 + k * 3) % influences));
            const float weight = float((i + k + 1) % 5) / 10.0f;
            packet.skinWeights.push_back(weight);
            total += weight;
        }
        // A shortfall on some vertices and a full set on others, so the
        // complement rule is exercised on both sides.
        if (total > 0.9f) {
            packet.skinWeights[i * elementSize] += std::max(0.0f, 1.0f - total);
        }
    }
    return packet;
}

/// The skin mover of \p stage, or an empty path.
SdfPath
FindSkinMover(const UsdStageRefPtr &stage)
{
    for (const UsdPrim &prim : stage->Traverse()) {
        if (prim.GetTypeName() == "RigExecSkinMover") {
            return prim.GetPath();
        }
    }
    return SdfPath();
}

/// Every skin revision's partition covers its vertices exactly once, stays
/// under the cap, and gives each chunk a key that contains every influence
/// its own vertices name.
///
/// The last one is the invariant the whole design rests on: a chunk fills the
/// entries of its key and leaves the rest of the table identity, so an
/// influence missing from a key is a vertex quietly skinned against the
/// identity. Checked against the authored arrays rather than against the
/// partition's own bookkeeping, so the check cannot agree with a bug by
/// reading it back.
void
TestTheVertexPartitionCoversEveryVertexOnce(const std::string &stagePath,
                                            const char *name, bool report)
{
    const BuiltProgram built = Build(stagePath);
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    // One frame, so the partition can be asked whether it SURVIVED contact
    // with the layout the packet carries: a stale one is correct -- the fuse
    // runs the revision whole -- and would make every assertion below true
    // of chunks nothing ran.
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode::Default(), &pose));
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    const size_t cap = B.groupCap;
    size_t skinRevisions = 0;
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            if (revision.op != RigExecRevisionOp::Skin) {
                continue;
            }
            ++skinRevisions;
            CHECK(!revision.chunks.empty());
            CHECK(revision.chunks.size() <= cap);
            if (!revision.chunked) {
                continue;
            }
            for (size_t g = 0; g < revision.chunks.size(); ++g) {
                CHECK(revision.groups[g].ok);
            }
            // (1) The ranges are contiguous, ascending and cover exactly
            // [0, pointCount).
            int expected = 0;
            for (const RigExecBakedProgramImpl::GeomChunk &chunk :
                 revision.chunks) {
                CHECK(chunk.begin == expected);
                CHECK(chunk.end >= chunk.begin);
                expected = chunk.end;
            }
            CHECK(size_t(expected) == revision.partitionPointCount);

            // (2) Every vertex's influences are in its chunk's key, read
            // back out of the authored layout.
            const UsdPrim mover =
                built.stage->GetPrimAtPath(revision.moverPath);
            VtIntArray indices;
            int elementSize = 0;
            if (const UsdAttribute a =
                    mover.GetAttribute(TfToken("rigExec:jointIndices"))) {
                a.Get(&indices, UsdTimeCode::Default());
            }
            if (const UsdAttribute a =
                    mover.GetAttribute(TfToken("rigExec:elementSize"))) {
                a.Get(&elementSize, UsdTimeCode::Default());
            }
            CHECK(elementSize >= 1);
            CHECK(indices.size() ==
                  revision.partitionPointCount * size_t(elementSize));
            if (elementSize < 1) {
                continue;
            }
            size_t missing = 0;
            for (const RigExecBakedProgramImpl::GeomChunk &chunk :
                 revision.chunks) {
                const std::set<int> key(chunk.key.begin(), chunk.key.end());
                CHECK(key.size() == chunk.key.size()); // sorted, unique
                for (size_t point = size_t(chunk.begin);
                     point < size_t(chunk.end); ++point) {
                    for (size_t slot = 0; slot < size_t(elementSize); ++slot) {
                        const int index =
                            indices[point * size_t(elementSize) + slot];
                        if (index < 0 ||
                            size_t(index) >= revision.influenceSlots.size()) {
                            continue; // the packet will reject the layout
                        }
                        if (!key.count(index)) {
                            ++missing;
                        }
                    }
                }
            }
            if (missing) {
                ++failures;
                std::printf("FAIL %s: %s has %zu vertex influence(s) outside "
                            "their chunk's key\n",
                            name, revision.moverPath.GetString().c_str(),
                            missing);
            }
        }
    }
    std::printf("  %s: %zu skin revision(s)\n", name, skinRevisions);
    if (report) {
        std::printf("%s", RigExecBakedGeometryReport(B).c_str());
    }
}

/// Chunk selection depends on distinct declared typed producer read sets.
/// Grain and vertex caps affect grouping without introducing scheduling bands.
void
TestThePartitionIsCutOnlyWhereItPays(const BuiltProgram &built,
                                     const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    size_t skins = 0, cut = 0;
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            if (revision.op != RigExecRevisionOp::Skin) {
                continue;
            }
            ++skins;
            auto sets = revision.partitionProducerSets;
            for (const auto &reads : sets) {
                CHECK(std::is_sorted(reads.begin(), reads.end()));
                CHECK(std::adjacent_find(reads.begin(), reads.end()) ==
                      reads.end());
            }
            std::sort(sets.begin(), sets.end());
            sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
            CHECK(revision.partitionDistinctReads == sets.size());
            size_t minCount = 0, maxCount = 0;
            if (!sets.empty()) {
                minCount = sets.front().size();
                for (const auto &reads : sets) {
                    minCount = std::min(minCount, reads.size());
                    maxCount = std::max(maxCount, reads.size());
                }
            }
            CHECK(revision.partitionProducerMin == minCount);
            CHECK(revision.partitionProducerMax == maxCount);
            const bool expected =
                revision.partitionCandidates > 1 && sets.size() > 1;
            CHECK(revision.chunked == expected);
            cut += revision.chunked ? 1 : 0;
            // An uncut revision is the degenerate partition, not a partition
            // with its keys quietly dropped: one range, and the fuse's
            // whole-array path is what runs it.
            if (!revision.chunked) {
                CHECK(revision.chunks.size() == 1);
                CHECK(revision.chunks[0].key.empty());
            }
        }
    }
    std::printf("  %s: %zu of %zu skin revision(s) cut\n", name, cut, skins);
}

/// A derived revision keeps its 26k-point input by HANDLE, and that
/// comparison is the elementwise one with the identity case taken first.
///
/// The derived maintenance step is the frame's serial tail -- one bounding
/// box over the whole mesh. auxPoints IS the chain's final buffer and
/// VtArray is copy-on-write, so identity decides the value.
///
/// That substitution is only sound if two things hold, and both are asserted
/// here rather than assumed: the run really does remember the buffer rather
/// than a copy of it, and VtArray's own equality falls THROUGH a
/// non-identical pair to the values -- otherwise a chain that recomputed the
/// same points (a forced pass, a drag returned to its value) would count as
/// having moved, and `revisionsExecuted` is counter-parity-bearing.
void
TestTheDerivedCompareAgreesWithTheElementwiseOne(const std::string &stagePath)
{
    const BuiltProgram built = Build(stagePath);
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecRigPose first, repeated;
    CHECK(built.program->Run(UsdTimeCode::Default(), &first));
    CHECK(built.program->Run(UsdTimeCode::Default(), &repeated));
    // The identity arm, end to end: nothing moved, so nothing re-executed.
    CHECK(repeated.executedOpCount == 0);
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    size_t derivedRevisions = 0;
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        for (const RigExecBakedProgramImpl::GeomChain::Derived &derived :
             chain.derived) {
            const RigExecBakedProgramImpl::GeomRevision &revision =
                derived.revision;
            if (!revision.ran) {
                continue;
            }
            ++derivedRevisions;
            // The remembered packet carries no points at all ...
            CHECK(revision.lastParameters.auxPoints.empty());
            // ... and what stands in for them is the chain's published
            // points. Equal by VALUE and not necessarily by buffer: the
            // chain publishes into a double buffer, so a generation in which
            // the status sweep ran has swapped the array since.
            CHECK(revision.lastAuxPoints == chain.result);

            // Remembering them costs a refcount and not 315KB: assigning the
            // handle shares the buffer, which is the whole reason the packet
            // may keep them at all.
            const VtVec3fArray shared = chain.result;
            CHECK(shared.IsIdentical(chain.result));

            // A DEEP copy is a different buffer that still compares equal:
            // the fall-through the handle test relies on, and the arm that
            // runs on every generation where the status sweep republished.
            VtVec3fArray copy;
            copy.assign(chain.result.begin(), chain.result.end());
            CHECK(!copy.IsIdentical(chain.result));
            CHECK(copy == chain.result);
            CHECK(!(copy != chain.result));
            // And values that moved are still not equal, however the buffer
            // got there.
            if (!copy.empty()) {
                copy[0] += GfVec3f(1.0f, 0.0f, 0.0f);
                CHECK(copy != chain.result);
            }
        }
    }
    std::printf("  derived compare: %zu derived revision(s) keep their "
                "points by handle\n",
                derivedRevisions);
}

/// A rebuilt program inherits everything a revision's `ran` promises a
/// comparison against, and not just the packet.
///
/// AdoptGeometryStateFrom is what stops a rebuild from re-running every
/// per-point kernel the edit did not touch: it hands one revision's run
/// state across to the node that replaced it. A derived revision's run state
/// now lives in TWO fields rather than one -- the packet with its points
/// emptied, and the chain's buffer held by handle beside it -- and a carry
/// that takes only the packet leaves the node saying "compare against what I
/// last saw" with an empty array to compare against. Every derived revision
/// of the rig then re-executes on the first generation after any edit, which
/// is a `revisionsExecuted` and a diagnostic the dynamic path does not
/// report, because its own graphs stood through the same edit.
///
/// Two arms, because neither alone is the contract. The first asks the
/// adopted node what it carries, which is the invariant and is rig
/// independent. The second recompiles a parity-checked rig for real and
/// evaluates it, which is the shape no other fixture has: every suite here
/// runs generations of ONE program, so nothing else evaluates after an
/// adopt at all.
void
TestARebuiltProgramKeepsItsRunState(const std::string &stagePath,
                                    const char *name)
{
    const BuiltProgram built = Build(stagePath);
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecRigPose first, repeated;
    CHECK(built.program->Run(UsdTimeCode::Default(), &first));
    CHECK(built.program->Run(UsdTimeCode::Default(), &repeated));

    // What the outgoing program remembers, read BEFORE the adopt moves it
    // out from under us.
    std::map<SdfPath, VtVec3fArray> remembered;
    std::map<SdfPath, std::vector<GfMatrix4d>> folded;
    for (const RigExecBakedProgramImpl::GeomChain &chain :
         rigExec::RigExecBakedProgramAccess::StepGraph(*built.program).chains) {
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            if (revision.ran && !revision.influences.empty()) {
                folded.emplace(revision.moverPath, revision.influences);
            }
        }
        for (const RigExecBakedProgramImpl::GeomChain::Derived &derived :
             chain.derived) {
            if (derived.revision.ran) {
                remembered.emplace(derived.target,
                                   derived.revision.lastAuxPoints);
            }
        }
    }

    std::vector<std::string> reasons;
    std::unique_ptr<RigExecBakedProgram> rebuilt =
        RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
    CHECK(rebuilt != nullptr);
    if (!rebuilt) {
        return;
    }
    rebuilt->AdoptGeometryStateFrom(*built.program);

    size_t carried = 0, tables = 0;
    for (const RigExecBakedProgramImpl::GeomChain &chain :
         rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt).chains) {
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            const auto found = folded.find(revision.moverPath);
            if (found == folded.end()) {
                continue;
            }
            // An adopted node that lost this table reports every matrix
            // moved and runs.
            // The binding did not change here, so the shapes agree and the
            // whole table comes across.
            CHECK(revision.influences == found->second);
            ++tables;
        }
        for (const RigExecBakedProgramImpl::GeomChain::Derived &derived :
             chain.derived) {
            const auto found = remembered.find(derived.target);
            if (found == remembered.end()) {
                continue;
            }
            // A node that kept its `ran` kept everything that `ran` promises
            // a comparison against -- the packet AND the points, which are
            // one remembered input split across two fields.
            CHECK(derived.revision.ran);
            CHECK(derived.revision.lastAuxPoints == found->second);
            // And the points are really there: the failure this guards is an
            // empty array that compares unequal to every non-empty mesh.
            CHECK(derived.revision.lastAuxPoints.empty() ==
                  found->second.empty());
            ++carried;
        }
    }
    std::printf("  %s: %zu derived revision(s) carried their points and %zu "
                "influence table(s) came across a rebuild\n",
                name, carried, tables);
}

/// A rebuilt program's work after a real recompile, through the parity check.
///
/// Compile() retires the program and rebuilds it, and the replacement adopts
/// the geometry state of the one it replaced -- so the generation after a
/// recompile is the one generation in which the two paths can disagree about
/// how much work there was to do. `revisionsExecuted` is a compared counter,
/// so RigExecComparePoses is the judge here as everywhere else.
void
TestARecompiledRigStillAgreesWithTheDynamicPath(const std::string &stagePath,
                                                const char *name)
{
    const UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage != nullptr);
    if (!stage) {
        return;
    }
    const SdfPath rigPath = FindRig(stage);
    CHECK(!rigPath.IsEmpty());
    if (rigPath.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    evaluator.cpuReference = true;
    const RigExecRigPose warm = evaluator.Evaluate(UsdTimeCode::Default());
    CHECK(warm.valid);
    CHECK(warm.comparisonMismatches == 0);

    // A recompile of the same stage: a new compiled rig, the same shape, and an
    // outgoing program for the replacement to adopt.
    CHECK(evaluator.Compile(&errors));
    const RigExecRigPose after = evaluator.Evaluate(UsdTimeCode::Default());
    CHECK(after.valid);
    if (after.comparisonMismatches != 0) {
        ++failures;
        std::printf("FAIL %s: %zu mismatch(es) after a recompile\n", name,
                    after.comparisonMismatches);
        for (const std::string &diagnostic : after.diagnostics) {
            std::printf("    %s\n", diagnostic.c_str());
        }
        return;
    }
    std::printf("  %s: a recompiled rig agrees, %zu revision(s) executed\n",
                name, after.executedOpCount);
}

/// A skin revision the frame rejects publishes what the dynamic path
/// publishes: the preceding points, and the MoverFailed line.
///
/// The fuse makes the decision, out of a packet without the influence
/// matrices and a fold that checks them separately. So the fixture drives
/// a rejection through an interactive override -- the route a manipulator
/// uses, and the one that
/// reaches the packet without rebuilding the program -- and asks the parity
/// mode, which runs both paths in one generation and compares every
/// published map, whether they agreed.
void
TestARejectedSkinPacketPassesThroughLikeTheDynamicPath(
    const std::string &stagePath, const char *what, const TfToken &attribute,
    const VtValue &value, bool stops = false)
{
    const UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage != nullptr);
    if (!stage) {
        return;
    }
    const SdfPath rigPath = FindRig(stage);
    const SdfPath moverPath = FindSkinMover(stage);
    CHECK(!rigPath.IsEmpty());
    CHECK(!moverPath.IsEmpty());
    if (rigPath.IsEmpty() || moverPath.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    evaluator.cpuReference = true;

    const RigExecRigPose clean = evaluator.Evaluate(UsdTimeCode::Default());
    CHECK(clean.valid);
    CHECK(clean.comparisonMismatches == 0);

    RigExecValueOverride override;
    override.prim = moverPath;
    override.attribute = attribute;
    override.value = value;
    evaluator.SetInteractiveOverrides({override});
    const RigExecRigPose rejected = evaluator.Evaluate(UsdTimeCode::Default());
    evaluator.ClearInteractiveOverrides();

    if (stops) {
        // A Range skin runs as an op node: an invalid weight stops the
        // frame.
        CHECK(!rejected.valid);
        const RigExecRigPose recovered =
            evaluator.Evaluate(UsdTimeCode::Default());
        CHECK(recovered.valid);
        if (!recovered.valid) {
            for (const std::string &diagnostic : recovered.diagnostics)
                std::printf("    %s\n", diagnostic.c_str());
        }
        std::printf("  %s: stops the frame, then recovers\n", what);
        return;
    }
    CHECK(rejected.valid);
    if (rejected.comparisonMismatches != 0) {
        ++failures;
        std::printf("FAIL %s: %zu baked/dynamic mismatch(es)\n", what,
                    rejected.comparisonMismatches);
        for (const std::string &diagnostic : rejected.diagnostics) {
            std::printf("    %s\n", diagnostic.c_str());
        }
        return;
    }
    // And the fixture really did reject the revision, rather than agree
    // about a generation in which nothing happened.
    bool failed = false;
    for (const std::string &diagnostic : rejected.diagnostics) {
        failed =
            failed || diagnostic.find("MoverFailed " + moverPath.GetString()) !=
                          std::string::npos;
    }
    if (!failed) {
        ++failures;
        std::printf("FAIL %s: the revision was not rejected at all\n", what);
        return;
    }
    // Rejected means the preceding points pass through, so the mesh is no
    // longer where the skin put it.
    size_t moved = 0;
    for (const auto &[target, points] : ReadFrame(clean).movedProperties) {
        const auto found = ReadFrame(rejected).movedProperties.find(target);
        if (found != ReadFrame(rejected).movedProperties.end() &&
            found->second != points) {
            ++moved;
        }
    }
    if (!moved) {
        ++failures;
        std::printf("FAIL %s: the rejected revision published the same "
                    "points as the applied one\n",
                    what);
    }
    std::printf("  %s: passed through, %zu published target(s) moved\n", what,
                moved);
}

/// A chunked revision skinned with dual quaternions publishes what the
/// dynamic path publishes.
///
/// The chunked dual-quaternion path -- where each chunk splits its OWN
/// palette out of a table that is identity outside its key, rather than
/// reading the revision's -- and the chunked linear path each need a fixture
/// of the other's shape. An interactive override on rigExec:skinningMethod
/// gives them one: the same rig, the same partition, the OTHER method from
/// whichever the rig authored, and the parity mode running both paths in one
/// generation to compare every published map. The biped has shipped
/// dual-quaternion since the port, so on it the override is the linear side.
void
TestADualQuaternionSkinChunksLikeTheDynamicPath(const std::string &stagePath)
{
    const UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage != nullptr);
    if (!stage) {
        return;
    }
    const SdfPath rigPath = FindRig(stage);
    const SdfPath moverPath = FindSkinMover(stage);
    CHECK(!rigPath.IsEmpty());
    CHECK(!moverPath.IsEmpty());
    if (rigPath.IsEmpty() || moverPath.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rigPath);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    evaluator.cpuReference = true;
    const RigExecRigPose linear = evaluator.Evaluate(UsdTimeCode::Default());
    CHECK(linear.valid);
    CHECK(linear.comparisonMismatches == 0);

    // Whichever method the rig did NOT author, so the override changes the
    // kernel rather than restating it.
    TfToken authored("classicLinear");
    if (const UsdAttribute method =
            stage->GetPrimAtPath(moverPath).GetAttribute(
                TfToken("rigExec:skinningMethod"))) {
        method.Get(&authored);
    }
    RigExecValueOverride override;
    override.prim = moverPath;
    override.attribute = TfToken("rigExec:skinningMethod");
    override.value = VtValue(TfToken(authored == TfToken("dualQuaternion")
                                         ? "classicLinear"
                                         : "dualQuaternion"));
    evaluator.SetInteractiveOverrides({override});
    const RigExecRigPose dual = evaluator.Evaluate(UsdTimeCode::Default());
    evaluator.ClearInteractiveOverrides();
    CHECK(dual.valid);
    if (!dual.valid)
        for (const std::string &diagnostic : dual.diagnostics)
            std::printf("FAIL dual-quaternion chunks: %s\n",
                        diagnostic.c_str());
    if (dual.comparisonMismatches != 0) {
        ++failures;
        std::printf("FAIL dual-quaternion chunks: %zu baked/dynamic "
                    "mismatch(es)\n",
                    dual.comparisonMismatches);
        return;
    }
    for (const std::string &diagnostic : dual.diagnostics) {
        if (diagnostic.find("MoverFailed " + moverPath.GetString()) !=
            std::string::npos) {
            ++failures;
            std::printf("FAIL dual-quaternion chunks: the revision was "
                        "rejected: %s\n",
                        diagnostic.c_str());
            return;
        }
    }
    // And it really did skin the other way, rather than agree about points
    // the override never reached.
    size_t moved = 0;
    for (const auto &[target, pointsLinear] :
         ReadFrame(linear).movedProperties) {
        const auto found = ReadFrame(dual).movedProperties.find(target);
        if (found != ReadFrame(dual).movedProperties.end() &&
            found->second != pointsLinear) {
            ++moved;
        }
    }
    if (!moved) {
        ++failures;
        std::printf("FAIL dual-quaternion chunks: the override changed no "
                    "published points\n");
        return;
    }
    std::printf("  dual-quaternion chunks: parity held, %zu published "
                "target(s) moved\n",
                moved);
}

/// A skin with two Build keys, {j0} and {j1}: four points of one influence
/// each, cut two to a group under RIGEXEC_BAKED_GROUP_VERTS=2. J0 moves its
/// points along x and J1 along y.
UsdStageRefPtr
MakeTwoKeySkinStage()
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

/// The predicate the fold hands the fuse, on the one input the pose walk
/// cannot produce.
///
/// A provider matrix is always finite -- RigExecPointsToMatrix leaves the
/// identity where it cannot solve -- so no rig fixture can put a non-finite
/// matrix in front of the fold. The check is still the one the dynamic path's
/// assembler makes over the same table, and a fold that stopped making it
/// would hand a NaN to the kernel, so it is asserted directly.
void
TestTheInfluenceValidityCheckRejectsWhatTheAssemblerRejects()
{
    std::vector<GfMatrix4d> table(3, GfMatrix4d(1.0));
    CHECK(RigExecSkinTransformsAreUsable(table.data(), table.size()));
    table[1][2][0] = std::nan("");
    CHECK(!RigExecSkinTransformsAreUsable(table.data(), table.size()));
    table[1][2][0] = 0.0;
    table[1][1][3] = 0.5; // not affine
    CHECK(!RigExecSkinTransformsAreUsable(table.data(), table.size()));
    // An empty table is what a skin mover with no influences assembles, and
    // the assembler rejects that too.
    CHECK(!RigExecSkinTransformsAreUsable(table.data(), 0));
}

// Cone re-execution (§7).
// The one part of the program whose correctness a published pose cannot
// show: a frame that re-ran everything publishes exactly what a frame that
// skipped the right half publishes, so every assertion below is in two
// halves -- the values are the values the dynamic path produces, AND the run
// actually skipped something. Either alone passes over the defect the other
// one catches.

/// Exact forward reachability: on a finite DAG, each cone equals its own
/// cluster plus the union of its direct successors' cones. This equation
/// detects both missing and extraneous members without all-pairs scans.
size_t
ConeRecurrenceViolations(const RigExecBakedClustering &graph,
                         const std::vector<RigExecBakedClusterSet> &cones,
                         size_t *edges, size_t *wordChecks)
{
    const size_t count = graph.clusters.size(), words = (count + 63) / 64;
    size_t broken = 0;
    std::vector<uint64_t> expected(words, 0);
    for (size_t c = 0; c < count; ++c) {
        std::fill(expected.begin(), expected.end(), uint64_t(0));
        expected[c / 64] |= uint64_t(1) << (c % 64);
        for (int next : graph.clusters[c].succs) {
            ++*edges;
            for (size_t w = 0; w < words; ++w) {
                expected[w] |= cones[size_t(next)].Word(w);
                ++*wordChecks;
            }
        }
        for (size_t w = 0; w < words; ++w) {
            ++*wordChecks;
            if (expected[w] != cones[c].Word(w))
                ++broken;
        }
    }
    return broken;
}

void
TestTheConeClosuresAreSound(const BuiltProgram &built, const char *name)
{
    if (!built.program) {
        ++failures;
        std::printf("FAIL %s: no program to check cones of\n", name);
        return;
    }
    const auto &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    const size_t clusters = B.clustering.clusters.size();
    const size_t words = (clusters + 63) / 64;
    CHECK(B.cones.Cone().size() == clusters);
    if (B.cones.Cone().size() != clusters)
        return;
    for (const auto &cluster : B.clustering.clusters) {
        for (int next : cluster.succs) {
            CHECK(next >= 0 && size_t(next) < clusters);
            if (next < 0 || size_t(next) >= clusters)
                return;
        }
        for (int previous : cluster.preds) {
            CHECK(previous >= 0 && size_t(previous) < clusters);
            if (previous < 0 || size_t(previous) >= clusters)
                return;
        }
    }
    const auto order = RigExecBakedClusterTopologicalOrder(B.clustering);
    CHECK(order.size() == clusters);
    if (order.size() != clusters)
        return;
    std::vector<int> rank(clusters, -1);
    for (size_t i = 0; i < order.size(); ++i) {
        const int c = order[i];
        CHECK(c >= 0 && size_t(c) < clusters);
        if (c < 0 || size_t(c) >= clusters)
            return;
        CHECK(rank[size_t(c)] < 0);
        if (rank[size_t(c)] >= 0)
            return;
        rank[size_t(c)] = int(i);
    }
    for (size_t c = 0; c < clusters; ++c) {
        CHECK(B.cones.Cone()[c].WordCount() == words);
        if (B.cones.Cone()[c].WordCount() != words)
            return;
        for (int next : B.clustering.clusters[c].succs) {
            CHECK(next >= 0 && size_t(next) < clusters);
            if (next < 0 || size_t(next) >= clusters)
                return;
            CHECK(rank[c] < rank[size_t(next)]);
            if (rank[c] >= rank[size_t(next)])
                return;
        }
        if (clusters % 64) {
            const uint64_t mask = (uint64_t(1) << (clusters % 64)) - 1;
            CHECK((B.cones.Cone()[c].Word(words - 1) & ~mask) == 0);
        }
    }
    size_t edges = 0, wordChecks = 0;
    const size_t broken = ConeRecurrenceViolations(B.clustering, B.cones.Cone(),
                                                   &edges, &wordChecks);
    if (broken) {
        ++failures;
        std::printf("FAIL %s: %zu cone recurrence word violation(s)\n", name,
                    broken);
    }
    size_t reach = 0;
    for (const auto &cone : B.cones.Cone())
        reach += cone.Count();
    std::printf("  %s: %zu cluster(s), %.1f cluster(s) in the average cone; "
                "%zu edges, %zu word checks\n",
                name, clusters,
                clusters ? double(reach) / double(clusters) : 0.0, edges,
                wordChecks);
}

/// Every pose write has storage of its own, and every read names a version
/// some writer produced (§3.1).
///
/// The property the versioned storage has by construction. Three things
/// make it true, and all three are checked here against the program's own
/// tables rather than against a
/// number: no two write sites share an entry (that is what SSA IS), every
/// read and every carry names an entry that exists and is not a later
/// version than the reader's own point, and the last-version table really
/// does name the last write of each slot.
void
TestEveryPoseWriteHasItsOwnStorage(const BuiltProgram &built, const char *name)
{
    if (!built.program) {
        ++failures;
        std::printf("FAIL %s: no program to check versions of\n", name);
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    const size_t slots = B.paths.size();
    CHECK(B.finLast.size() == slots);
    CHECK(B.baseLast.size() == slots);
    // The layout: entry i is slot i's first version (the compose writes it),
    // entry n + i is its LAST -- dense, because that is what the matrices
    // and the publication read -- and everything past 2n is a version in
    // between. So a write site's entry is never below n, an entry in
    // [n, 2n) belongs to the slot it is named after, and every entry past
    // 2n belongs to exactly one site.
    std::vector<int> finWriter(B.fin.size(), -1), baseWriter(B.base.size(), -1);
    std::vector<uint32_t> liveFin(slots), liveBase(slots);
    for (size_t i = 0; i < slots; ++i) {
        liveFin[i] = uint32_t(i);
        liveBase[i] = uint32_t(i);
    }
    size_t broken = 0, writes = 0;
    const auto claim = [&broken, &writes](std::vector<int> *writer,
                                          uint32_t entry, size_t slots,
                                          size_t slot, int commit) {
        ++writes;
        if (entry >= writer->size() || entry < slots ||
            (entry < 2 * slots && entry != slots + slot)) {
            ++broken;
            return;
        }
        if ((*writer)[entry] >= 0) {
            ++broken; // two commits writing one entry: not SSA
        }
        (*writer)[entry] = commit;
    };
    const auto names = [&broken](const std::vector<RrPointFrame> &table,
                                 uint32_t entry) {
        if (entry >= table.size()) {
            ++broken;
        }
    };
    for (size_t w = 0; w < B.commits.size(); ++w) {
        const RigExecBakedCommit &commit = B.commits[w];
        CHECK(commit.slotReads.size() == commit.slots.size());
        CHECK(commit.descendantReads.size() == commit.propagate.size());
        for (size_t pos = 0; pos < commit.slots.size(); ++pos) {
            const size_t slot = size_t(commit.slots[pos]);
            // The read is the version live where the commit runs, and the
            // carry is the version live where the write-back reaches this
            // site -- the same thing for a candidate, which is written
            // before any descendant is.
            if (commit.slotReads[pos] != liveFin[slot] ||
                commit.slotCarry[pos] != liveFin[slot]) {
                ++broken;
            }
            claim(&finWriter, commit.slotWrites[pos], slots, slot, int(w));
            liveFin[slot] = commit.slotWrites[pos];
            if (commit.solverOutput) {
                if (commit.slotBaseCarry[pos] != liveBase[slot])
                    ++broken;
                claim(&baseWriter, commit.slotBaseWrites[pos], slots, slot,
                      int(w));
                liveBase[slot] = commit.slotBaseWrites[pos];
            }
        }
        for (size_t k = 0; k < commit.propagate.size(); ++k) {
            const size_t slot = size_t(commit.propagate[k].first);
            names(B.fin, commit.descendantReads[k]);
            names(B.fin, commit.closestReads[k]);
            if (commit.descendantCarry[k] != liveFin[slot]) {
                ++broken;
            }
            claim(&finWriter, commit.descendantWrites[k], slots, slot, int(w));
            liveFin[slot] = commit.descendantWrites[k];
            if (commit.solverOutput) {
                if (commit.descendantBaseCarry[k] != liveBase[slot])
                    ++broken;
                claim(&baseWriter, commit.descendantBaseWrites[k], slots, slot,
                      int(w));
                liveBase[slot] = commit.descendantBaseWrites[k];
            }
        }
    }
    for (size_t i = 0; i < slots; ++i) {
        if (B.finLast[i] != liveFin[i] || B.baseLast[i] != liveBase[i]) {
            ++broken;
        }
    }
    // Every arena entry belongs to exactly one write site: the table holds
    // no storage nothing writes. (A dense last-version entry of a slot no
    // commit ever writes is the one exception, and it is the table's shape
    // rather than a hole in it.)
    for (size_t e = 2 * slots; e < B.fin.size(); ++e) {
        if (finWriter[e] < 0)
            ++broken;
    }
    for (size_t e = 2 * slots; e < B.base.size(); ++e) {
        if (baseWriter[e] < 0)
            ++broken;
    }
    if (broken) {
        ++failures;
        std::printf("FAIL %s: %zu version table violation(s)\n", name, broken);
        return;
    }
    std::printf("  %s: %zu slot(s), %zu pose write(s) with storage of their "
                "own (%zu fin + %zu base entries, %zu KB)\n",
                name, slots, writes, B.fin.size(), B.base.size(),
                (B.fin.size() + B.base.size()) * sizeof(RigExecPointFrame) /
                    1024);
}

/// One rig, compiled and evaluating through the program.
struct LiveRig {
    UsdStageRefPtr stage;
    std::unique_ptr<RigExecRigEvaluator> evaluator;
};

LiveRig
OpenRig(const std::string &stagePath, bool referenceChecks = false)
{
    LiveRig rig;
    rig.stage = UsdStage::Open(stagePath);
    if (!rig.stage) {
        return rig;
    }
    const SdfPath rigPath = FindRig(rig.stage);
    if (rigPath.IsEmpty()) {
        return rig;
    }
    rig.evaluator = std::make_unique<RigExecRigEvaluator>(rig.stage, rigPath);
    rig.evaluator->SetSolverGuidesEnabled(true);
    rig.evaluator->cpuReference = referenceChecks;
    std::vector<std::string> errors;
    if (!rig.evaluator->Compile(&errors)) {
        rig.evaluator.reset();
    }
    return rig;
}

/// The double an attribute holds at \p time, as a VtValue of its own type.
bool
AvarValue(const UsdAttribute &attribute, UsdTimeCode time, double bump,
          VtValue *out)
{
    if (!attribute) {
        return false;
    }
    if (attribute.GetTypeName() == SdfValueTypeNames->Double) {
        double value = 0;
        if (!attribute.Get(&value, time))
            return false;
        *out = VtValue(value + bump);
        return true;
    }
    if (attribute.GetTypeName() == SdfValueTypeNames->Float) {
        float value = 0;
        if (!attribute.Get(&value, time))
            return false;
        *out = VtValue(float(value + bump));
        return true;
    }
    return false;
}

/// A rig evaluated twice at one time re-executes nothing the second time.
///
/// The baked meaning of "nothing changed": the sources -- the avar table,
/// the chain's base points, the static packet -- compare equal, so the
/// closure is empty but for the steps that read outside the graph, and the
/// generation publishes last frame's values without recomputing one of them.
void
TestARepeatedTimeReExecutesNothing(const std::string &stagePath,
                                   const char *name)
{
    const LiveRig rig = OpenRig(stagePath);
    if (!rig.evaluator) {
        ++failures;
        std::printf("FAIL %s: does not compile\n", name);
        return;
    }
    RigExecRigEvaluator &E = *rig.evaluator;
    const RigExecRigPose first = E.Evaluate(UsdTimeCode(1));
    const RigExecRigPose second = E.Evaluate(UsdTimeCode(1));
    CHECK(first.valid && second.valid);
    if (E.GetBakedGenerationCount() != 2) {
        ++failures;
        std::printf("FAIL %s: %zu of 2 generation(s) came from the program\n",
                    name, E.GetBakedGenerationCount());
        return;
    }
    // Nothing moved, so nothing was deformed again.
    CHECK(second.executedOpCount == 0);
    // ... and the run knew it: a frame that re-ran every cluster would
    // satisfy the counter above by accident, because the fuse's executed
    // decision is a value comparison of its own.
    const size_t clusters = E.GetBakedClusterCount();
    const size_t ran = E.GetBakedClustersRunLastGeneration();
    CHECK(clusters > 0 && ran < clusters);
    rigExecTest::CompareEveryMap(
        &failures, std::string(name) + " repeated time", first, second);
    std::printf("  %s: a repeated time ran %zu of %zu cluster(s)\n", name, ran,
                clusters);
}

/// A control dragged and returned to its exact original value executes
/// nothing [S25].
///
/// The predicate a scheduler is tempted to use is "an override stands", and
/// it is wrong: an animator who drags a control and puts it back has changed
/// nothing, and the VdfNetwork the program replaced would not re-execute a
/// node for it. What decides here is the avar table compared by value, so
/// the generation under a standing override is bit-identical to the one
/// without it.
void
TestADragReturnedToItsValueExecutesNothing(const std::string &stagePath,
                                           const SdfPath &control,
                                           const TfToken &avar)
{
    const LiveRig rig = OpenRig(stagePath);
    if (!rig.evaluator) {
        ++failures;
        std::printf("FAIL drag-return: does not compile\n");
        return;
    }
    RigExecRigEvaluator &E = *rig.evaluator;
    const UsdPrim prim = rig.stage->GetPrimAtPath(control);
    VtValue original, dragged;
    if (!prim ||
        !AvarValue(prim.GetAttribute(avar), UsdTimeCode(1), 0.0, &original) ||
        !AvarValue(prim.GetAttribute(avar), UsdTimeCode(1), 1.5, &dragged)) {
        ++failures;
        std::printf("FAIL drag-return: no double or float %s on %s\n",
                    avar.GetText(), control.GetText());
        return;
    }
    E.Evaluate(UsdTimeCode(1));
    const RigExecRigPose settled = E.Evaluate(UsdTimeCode(1));

    E.SetInteractiveOverrides(
        {RigExecValueOverride{control, TfToken(), avar, dragged}});
    const RigExecRigPose moved = E.Evaluate(UsdTimeCode(1));
    CHECK(moved.executedOpCount > 0);

    // Back to where it started, and HELD there. The first generation after
    // the value moves back executes -- it moved -- and the one after it must
    // not, although the override is still standing.
    E.SetInteractiveOverrides(
        {RigExecValueOverride{control, TfToken(), avar, original}});
    const RigExecRigPose back = E.Evaluate(UsdTimeCode(1));
    CHECK(back.executedOpCount > 0);
    const RigExecRigPose held = E.Evaluate(UsdTimeCode(1));
    CHECK(held.executedOpCount == 0);
    CHECK(E.GetBakedClustersRunLastGeneration() < E.GetBakedClusterCount());
    if (E.GetBakedGenerationCount() != 5) {
        ++failures;
        std::printf("FAIL drag-return: %zu of 5 generation(s) came from the "
                    "program; the drag was not placed\n",
                    E.GetBakedGenerationCount());
        return;
    }
    // The pose under the standing override is the pose without it, to the
    // bit: the override put the control back where the stage has it.
    rigExecTest::CompareEveryMap(&failures, "drag returned to its value",
                                 settled, held);
    std::printf("  drag returned to its value: held ran %zu of %zu "
                "cluster(s), 0 revision(s) executed\n",
                E.GetBakedClustersRunLastGeneration(),
                E.GetBakedClusterCount());
}

size_t
ConeBound(const RigExecBakedProgramImpl &B, const std::vector<int> &dirty)
{
    const size_t clusters = B.clustering.clusters.size();
    RigExecBakedClusterSet closed;
    closed.Resize(clusters);
    RigExecBakedClusterSet seeds;
    seeds.Resize(clusters);
    for (const int cluster : dirty) {
        if (cluster >= 0) {
            seeds.Set(cluster);
        }
    }
    // A step whose own baked input the standing override names is dirty
    // too, and on a rig where a drag lands on one -- a constraint weight, an
    // IK offset -- that widens what the drag may reach. A control avar is
    // not one of those, so on this fixture the test is asked after the run
    // and the set comes back empty; it is here so that the bound stays a
    // bound on a rig where it does not.
    for (const int index : B.cones.overrideSteps) {
        const RigExecBakedStep &step = B.steps[size_t(index)];
        for (const int input : step.overrideInputs) {
            if (size_t(input) < B.overridden.size() &&
                B.overridden[size_t(input)]) {
                seeds.Set(step.cluster);
                break;
            }
        }
    }
    for (size_t c = 0; c < clusters; ++c) {
        if (seeds.Test(int(c))) {
            closed.Union(B.cones.Cone()[c]);
        }
    }
    return closed.Count();
}

RigExecBakedClusterSet
StepConeBound(const RigExecBakedProgramImpl &B, const std::vector<int> &dirty)
{
    const size_t steps = B.steps.size();
    RigExecBakedClusterSet seeds;
    seeds.Resize(steps);
    for (const int index : dirty) {
        seeds.Set(index);
    }
    for (const int index : B.cones.overrideSteps) {
        const RigExecBakedStep &step = B.steps[size_t(index)];
        for (const int input : step.overrideInputs) {
            if (size_t(input) < B.overridden.size() &&
                B.overridden[size_t(input)]) {
                seeds.Set(index);
                break;
            }
        }
    }
    RigExecBakedClusterSet closed;
    closed.Resize(steps);
    // Traverse the execution artifact; result bits retain physical step IDs.
    std::vector<uint32_t> pending;
    std::vector<char> seen(B.opGraph->ops.size(), 0);
    for (uint32_t c = 0; c < B.opGraph->ops.size(); ++c) {
        const uint32_t physical = B.opGraph->ops[c].originalIndex;
        if (physical < steps && seeds.Test(int(physical))) {
            seen[c] = 1;
            pending.push_back(c);
        }
    }
    for (size_t at = 0; at < pending.size(); ++at) {
        const auto &op = B.opGraph->ops[pending[at]];
        closed.Set(int(op.originalIndex));
        for (uint32_t next : op.successors)
            if (!seen[next]) {
                seen[next] = 1;
                pending.push_back(next);
            }
    }
    return closed;
}

/// A constraint dirtied while its target's compose is clean re-runs its own
/// cone and nothing else (§3.1).
///
/// An override on a constraint's own input moves nothing upstream of it: the
/// controls are where they were, so the compose that produced its target's
/// frame is clean. The constraint reads the version its program point names,
/// that version is still in the entry the compose wrote it to, and the run
/// is the constraint's own cone.
///
/// Both halves are asserted. The pose must equal a path that never skipped
/// anything -- which is what a missing version would break -- and the run
/// must be strictly smaller than the program.
void
TestAConstraintDragRunsOnlyItsCone(const std::string &stagePath,
                                   const SdfPath &mover, const TfToken &input)
{
    const UsdStageRefPtr probe = UsdStage::Open(stagePath);
    CHECK(probe);
    if (!probe) {
        return;
    }
    const UsdPrim prim = probe->GetPrimAtPath(mover);
    VtValue dragged;
    if (!prim ||
        !AvarValue(prim.GetAttribute(input), UsdTimeCode(1), -0.25, &dragged)) {
        ++failures;
        std::printf("FAIL constraint-drag: no double or float %s on %s\n",
                    input.GetText(), mover.GetText());
        return;
    }
    const std::vector<RigExecValueOverride> overrides = {
        RigExecValueOverride{mover, TfToken(), input, dragged}};

    // The path that skips: warmed up first, so its next generation has last
    // frame's values to keep.
    const LiveRig baked = OpenRig(stagePath);
    // The path that never skips, and never baked: one evaluator, one
    // generation, the whole exec walk.
    const LiveRig reference = OpenRig(stagePath, true);
    if (!baked.evaluator || !reference.evaluator) {
        ++failures;
        std::printf("FAIL constraint-drag: does not compile\n");
        return;
    }
    baked.evaluator->Evaluate(UsdTimeCode(1));
    baked.evaluator->Evaluate(UsdTimeCode(1));
    baked.evaluator->SetInteractiveOverrides(overrides);
    const RigExecRigPose constrained =
        baked.evaluator->Evaluate(UsdTimeCode(1));
    if (baked.evaluator->GetBakedGenerationCount() != 3) {
        ++failures;
        std::printf("FAIL constraint-drag: %zu of 3 generation(s) came from "
                    "the program\n",
                    baked.evaluator->GetBakedGenerationCount());
        return;
    }
    const size_t ran = baked.evaluator->GetBakedClustersRunLastGeneration();
    const size_t clusters = baked.evaluator->GetBakedClusterCount();
    CHECK(ran > 0);
    CHECK(clusters > 0 && ran < clusters);

    reference.evaluator->SetInteractiveOverrides(overrides);
    const RigExecRigPose expected =
        reference.evaluator->Evaluate(UsdTimeCode(1));
    CHECK(expected.valid && constrained.valid);
    rigExecTest::CompareEveryMap(&failures, "constraint input drag", expected,
                                 constrained);
    std::printf("  constraint input drag: ran %zu of %zu cluster(s) and "
                "published the dynamic path's pose\n",
                ran, clusters);
}

/// A leaf control drags its own cone: its compose subtree, the pose steps
/// that read it, their matrices, and the skin chunks whose key holds one of
/// their joints.
///
/// The interactive case the whole graph exists for, and the one a number
/// cannot state: which clusters those are is a property of the rig, so the
/// bound is computed from the program's own cones -- the forward closure of
/// the compose cluster the control's avars feed, plus what is dirty every
/// run whatever happened. A run inside that bound touched nothing the drag
/// could not reach; a run outside it is a cone that leaks.
void
TestALeafControlDragRunsOnlyItsCone(const std::string &stagePath,
                                    const SdfPath &control, const TfToken &avar)
{
    const UsdStageRefPtr probe = UsdStage::Open(stagePath);
    CHECK(probe);
    if (!probe) {
        return;
    }
    const UsdPrim prim = probe->GetPrimAtPath(control);
    VtValue dragged;
    if (!prim ||
        !AvarValue(prim.GetAttribute(avar), UsdTimeCode(1), 3.0, &dragged)) {
        ++failures;
        std::printf("FAIL leaf-drag: no double or float %s on %s\n",
                    avar.GetText(), control.GetText());
        return;
    }
    const std::vector<RigExecValueOverride> overrides = {
        RigExecValueOverride{control, TfToken(), avar, dragged}};

    const LiveRig baked = OpenRig(stagePath);
    const LiveRig reference = OpenRig(stagePath, true);
    if (!baked.evaluator || !reference.evaluator) {
        ++failures;
        std::printf("FAIL leaf-drag: does not compile\n");
        return;
    }
    baked.evaluator->Evaluate(UsdTimeCode(1));
    baked.evaluator->Evaluate(UsdTimeCode(1));
    const RigExecBakedProgram *program = baked.evaluator->GetBakedProgram();
    if (!program) {
        ++failures;
        std::printf("FAIL leaf-drag: the rig did not bake\n");
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    const auto slot = B.index.find(control);
    if (slot == B.index.end()) {
        ++failures;
        std::printf("FAIL leaf-drag: %s is not a provider slot\n",
                    control.GetText());
        return;
    }

    baked.evaluator->SetInteractiveOverrides(overrides);
    const RigExecRigPose moved = baked.evaluator->Evaluate(UsdTimeCode(1));
    if (baked.evaluator->GetBakedGenerationCount() != 3) {
        ++failures;
        std::printf("FAIL leaf-drag: %zu of 3 generation(s) came from the "
                    "program\n",
                    baked.evaluator->GetBakedGenerationCount());
        return;
    }
    const size_t ran = baked.evaluator->GetBakedClustersRunLastGeneration();
    const size_t clusters = baked.evaluator->GetBakedClusterCount();
    // Exactly what the drag moves: the eleven avars of one provider, which
    // reach the graph through the compose step that reads them.
    const size_t bound =
        ConeBound(B, {B.cones.avarCluster[size_t(slot->second)]});
    CHECK(ran > 0);
    // The bound is a property of the rig. On the skinned biped a wrist
    // avar's compose cone is the whole clustered graph (Linux CI: 38 of 38),
    // so requiring a proper subset is asking for a skip the cone does not
    // have. A leak is ran > bound; ran == clusters is fine when bound is
    // also the whole graph.
    if (bound < clusters) {
        CHECK(ran < clusters);
    }
    if (ran > bound) {
        ++failures;
        std::printf("FAIL leaf-drag: ran %zu cluster(s), and the drag's cone "
                    "is %zu\n",
                    ran, bound);
    }
    // The drag really moved the rig, rather than the cone being small
    // because nothing happened.
    CHECK(moved.executedOpCount > 0);

    // And per STEP, which is the grain the run closed at: the steps it ran
    // are the drag's step cone and no more, and a clean step packed into a
    // cluster the run dispatched was skipped rather than run beside its
    // dirty cluster-mate. The count survives the cone verifier's forced
    // second pass (RigExecBakedRunStatistics puts it back); the sets do not,
    // so they are read only when that pass did not run.
    std::vector<int> sourceSeeds{B.cones.avarStep[size_t(slot->second)]};
    const SdfPath source = control.AppendProperty(avar);
    for (size_t k = 0; k < B.GetProviderProgram().sampled.size(); ++k) {
        if (B.GetProviderProgram().sampled[k].attribute != source)
            continue;
        for (size_t s = 0; s < B.steps.size(); ++s) {
            const RigExecBakedStepIdentity id =
                RigExecBakedIdentityOf(B, B.steps[s]);
            if (id.kind == RigExecBakedOpOriginKind::SpaceExpression &&
                id.part == 2 && id.object == int(k))
                sourceSeeds.push_back(int(s));
        }
    }
    const RigExecBakedClusterSet stepBound = StepConeBound(B, sourceSeeds);
    const size_t stepsRan = B.opExecution.executed;
    CHECK(stepsRan > 0);
    if (stepsRan > stepBound.Count()) {
        ++failures;
        std::printf("FAIL leaf-drag: closed %zu step(s), and the drag's "
                    "step cone is %zu\n",
                    stepsRan, stepBound.Count());
    }
    if (!RigExecBakedVerifyConesRequested()) {
        size_t packed = 0;
        for (size_t s = 0; s < B.steps.size(); ++s) {
            const bool stepClosed = B.opExecution.ran[s] != 0;
            if (stepClosed && !stepBound.Test(int(s)))
                std::printf("FAIL leaf-drag: selected step %zu (%s), kind %u "
                            "part %d, outside exact input cone\n",
                            s, B.steps[s].label.c_str(),
                            unsigned(B.steps[s].kind), B.steps[s].part);
            CHECK(!stepClosed || stepBound.Test(int(s)));
            CHECK(!stepClosed || B.closed.Test(B.steps[s].cluster));
            packed += B.closed.Test(B.steps[s].cluster) ? 1 : 0;
        }
        // Every dispatched cluster holds a closed step.
        for (size_t c = 0; c < B.clustering.clusters.size(); ++c) {
            if (!B.closed.Test(int(c))) {
                continue;
            }
            bool holds = false;
            for (const int member : B.clustering.clusters[c].members) {
                holds = holds || B.opExecution.ran[size_t(member)] != 0;
            }
            CHECK(holds);
        }
        std::printf("  leaf control drag: closed %zu of %zu step(s) "
                    "(step cone %zu); the clusters holding them pack %zu\n",
                    stepsRan, B.steps.size(), stepBound.Count(), packed);
    }

    reference.evaluator->SetInteractiveOverrides(overrides);
    const RigExecRigPose expected =
        reference.evaluator->Evaluate(UsdTimeCode(1));
    CHECK(expected.valid && moved.valid);
    rigExecTest::CompareEveryMap(&failures, "leaf control drag", expected,
                                 moved);
    std::printf("  leaf control drag: ran %zu of %zu cluster(s), cone bound "
                "%zu, and published the dynamic path's pose\n",
                ran, clusters, bound);
}

/// An acceptance check that repeats Build's own: Build already refuses a
/// program the validator rejects, so a rig that baked passes this by
/// construction, and a rejected one arrives here as "did not bake" with the
/// reason in BuildStage's "not bakeable" line.
void
TestTheValidatorAcceptsTheProgram(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        std::printf("FAIL %s: did not bake\n", name);
        return;
    }
    std::string error;
    const bool valid = RigExecBakedValidateStepGraph(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program), &error);
    CHECK(valid);
    if (!valid) {
        std::printf("FAIL %s: %s\n", name, error.c_str());
    }
}

/// An op node step with no origin that reads or writes \p ranges, so a
/// program of them needs nothing but its steps.
RigExecBakedStep
HandStep(std::vector<RigExecBakedSlotRange> reads,
         std::vector<RigExecBakedSlotRange> writes)
{
    RigExecBakedStep step;
    step.object = -1;
    step.reads = std::move(reads);
    step.writes = std::move(writes);
    return step;
}

/// Edges, levels and a one-step-per-cluster schedule for a hand-built
/// program, the way Build derives them.
bool
ScheduleByHand(RigExecBakedProgramImpl *B, std::string *compileError = nullptr)
{
    for (size_t i = 0; i < B->steps.size(); ++i) {
        auto &step = B->steps[i];
        if (step.label.empty()) {
            const RigExecBakedStepIdentity id =
                RigExecBakedIdentityOf(*B, step);
            std::string subject = "every volume weight";
            if (id.kind == RigExecBakedOpOriginKind::VolumePlacements &&
                id.part != 0 && id.object >= 0 &&
                size_t(id.object) < B->paths.size())
                subject = B->paths[size_t(id.object)].GetString();
            step.label = std::string(RigExecBakedOpOriginKindName(id.kind)) +
                         " " + subject;
        }
        step.descriptorKey = step.label + "/hand:" + std::to_string(i);
    }
    std::string error;
    if (!RigExecBakedCompileOpGraph(B, &error)) {
        if (compileError)
            *compileError = error;
        return false;
    }
    std::vector<double> costs(B->steps.size(), 1.0);
    CHECK(
        RigExecTranslateOpClusters(&B->opGraph.Mutable(), costs, 0.0, &error));
    CHECK(RigExecValidateOpClusters(*B->opGraph, &error));
    auto &view = B->clustering;
    view = {};
    view.clusterOf.assign(B->opGraph->opClusters.begin(),
                          B->opGraph->opClusters.end());
    view.clusters.resize(B->opGraph->clusters.size());
    for (size_t c = 0; c < view.clusters.size(); ++c) {
        const auto &compiled = B->opGraph->clusters[c];
        auto &cluster = view.clusters[c];
        cluster.members.assign(compiled.members.begin(),
                               compiled.members.end());
        cluster.preds.assign(compiled.predecessors.begin(),
                             compiled.predecessors.end());
        cluster.succs.assign(compiled.successors.begin(),
                             compiled.successors.end());
        for (uint32_t member : compiled.members) {
            B->steps[member].cluster = int(c);
        }
        view.topologicalOrder.push_back(int(c));
    }
    B->closed.Resize(B->opGraph->clusters.size());
    B->closedSteps.Resize(B->opGraph->ops.size());
    return true;
}

/// Whether the validator rejects \p B with an error holding every one of
/// \p expected.
void
ExpectRejected(const RigExecBakedProgramImpl &B, const char *what,
               const std::vector<std::string> &expected)
{
    std::string error;
    const bool valid = RigExecBakedValidateStepGraph(B, &error);
    if (valid) {
        ++failures;
        std::printf("FAIL %s: the validator accepted it\n", what);
        return;
    }
    for (const std::string &text : expected) {
        if (error.find(text) == std::string::npos) {
            ++failures;
            std::printf("FAIL %s: \"%s\" is not in \"%s\"\n", what,
                        text.c_str(), error.c_str());
        }
    }
    std::printf("  %s: %s\n", what, error.c_str());
}

// A hand-built head tier: two chains of two revisions, the second revision
// of chain 1 reading chain 0's target through its inputs:value.
void
HandBuiltHeadTier(RigExecBakedProgramImpl *B)
{
    for (int c = 0; c < 2; ++c) {
        RigExecBakedPropertyChain chain;
        chain.target = SdfPath("/Rig/C" + std::to_string(c) + ".rigExec:x");
        chain.targetExists = true;
        for (int r = 0; r < 2; ++r) {
            RigExecBakedPropertyChain::Revision revision;
            revision.mover =
                SdfPath("/Rig/M" + std::to_string(c) + "_" + std::to_string(r));
            revision.moverExists = true;
            chain.revisions.push_back(revision);
        }
        B->propertyChains.push_back(chain);
    }
    RigExecBakedWalkHop hop;
    hop.path = B->propertyChains[0].target;
    hop.chain = 0;
    RigExecBakedWalk &walk = B->propertyChains[1].revisions[1].value;
    walk.flavour = RigExecBakedWalk::Flavour::Pinned;
    walk.hops.push_back(hop);
    RigExecBakedBuildPropertySteps(B);
    std::string error;
    CHECK(ScheduleByHand(B));
}

// The head step of chain \p chain, part \p part (1 to its revision count).
uint32_t
HeadStepOf(const RigExecBakedProgramImpl &B, size_t chain, size_t part)
{
    for (uint32_t i : RigExecBakedHeadIndices(B)) {
        size_t c = 0, p = 0;
        if (RigExecBakedPropertyPartOf(B, B.steps[i], &c, &p) && c == chain &&
            p == part) {
            return i;
        }
    }
    CHECK(false);
    return 0;
}

void
ExpectHeadRejected(const RigExecBakedProgramImpl &B, const char *what,
                   const std::string &expected)
{
    std::string error;
    if (RigExecBakedValidateHeadTier(B, &error)) {
        ++failures;
        std::printf("FAIL %s: the head validator accepted it\n", what);
        return;
    }
    if (error.find(expected) == std::string::npos) {
        ++failures;
        std::printf("FAIL %s: \"%s\" is not in \"%s\"\n", what,
                    expected.c_str(), error.c_str());
    }
    std::printf("  %s: %s\n", what, error.c_str());
}

/// The head tier's validator: it accepts a built program's and a
/// hand-built tier, and refuses a part ordered before the part it reads, a
/// property step that reads a region domain, and a walk through another
/// chain's target that does not declare that chain's final version.
void
TestTheHeadValidatorRejectsAMalformedTier(const BuiltProgram &built)
{
    std::string error;
    CHECK(built.program &&
          RigExecBakedValidateHeadTier(
              rigExec::RigExecBakedProgramAccess::StepGraph(*built.program),
              &error));
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        CHECK(RigExecBakedValidateHeadTier(B, &error));
        // The sort keeps the chain order where the reads allow it.
        std::vector<uint32_t> identity(RigExecBakedHeadIndices(B).size());
        for (uint32_t i = 0; i < identity.size(); ++i) {
            identity[i] = i;
        }
        CHECK(RigExecBakedHeadIndices(B) == identity);
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        const uint32_t one = HeadStepOf(B, 0, 1);
        const uint32_t two = HeadStepOf(B, 0, 2);
        std::swap(B.steps[one], B.steps[two]);
        CHECK(ScheduleByHand(&B));
        CHECK(HeadStepOf(B, 0, 1) < HeadStepOf(B, 0, 2));
        CHECK(RigExecBakedValidateHeadTier(B, &error));
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        B.steps[HeadStepOf(B, 0, 1)].writes.push_back(
            RigExecBakedOne(RigExecBakedSlotDomain::PoseFin, 0));
        ExpectHeadRejected(B, "a property step writing PoseFin",
                           "writes a non-property domain");
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        RigExecBakedStep &step = B.steps[HeadStepOf(B, 1, 2)];
        const uint32_t final0 = B.propertyChains[0].versionBase + 2;
        step.reads.erase(
            std::remove_if(step.reads.begin(), step.reads.end(),
                           [final0](const RigExecBakedSlotRange &range) {
                               return range.begin <= final0 &&
                                      final0 < range.end;
                           }),
            step.reads.end());
        ExpectHeadRejected(B, "an undeclared walk through a target",
                           "walk /Rig/C0.rigExec:x meets chain target "
                           "without declaring it");
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        B.steps[HeadStepOf(B, 0, 1)].isHead = false;
        ExpectHeadRejected(B, "a property descriptor with a wrong kind flag",
                           "inconsistent head kind");
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        auto &step = B.steps[HeadStepOf(B, 0, 2)];
        step.reads.clear();
        ExpectHeadRejected(B, "a missing predecessor version",
                           "omits its predecessor property version");
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        auto &step = B.steps[HeadStepOf(B, 0, 1)];
        step.writes.clear();
        ExpectHeadRejected(
            B, "a missing revision writer",
            "does not write exactly its version and owned records");
    }
    {
        RigExecBakedProgramImpl B;
        HandBuiltHeadTier(&B);
        auto &step = B.steps[HeadStepOf(B, 0, 2)];
        step.writes.push_back(B.steps[HeadStepOf(B, 0, 1)].writes.front());
        ExpectHeadRejected(B, "duplicate version producer",
                           "has more than one head producer");
    }
}

static void
TestVerifierComparesExactSkinTopologyContent()
{
    RigExecBakedProgramImpl B;
    B.chains.resize(1);
    B.chains[0].target = SdfPath("/Verifier/Mesh.points");
    B.chains[0].revisions.resize(1);
    auto &revision = B.chains[0].revisions[0];
    revision.moverPath = SdfPath("/Verifier/Skin");
    auto topology = std::make_shared<RigExecSkinTopology>();
    topology->indices = {0, 1};
    topology->weights = {1.0f, -0.0f};
    topology->elementSize = 2;
    topology->pointCount = 1;
    topology->influenceCount = 2;
    topology->validated = true;
    const auto bind = [&](const std::shared_ptr<RigExecSkinTopology> &value) {
        revision.parameters.skinTopology = value;
        revision.lastParameters.skinTopology = value;
    };
    bind(topology);
    RigExecBakedRunShadow expected;
    expected.Capture(B);
    auto copy = std::make_shared<RigExecSkinTopology>(*topology);
    CHECK(copy != topology);
    bind(copy);
    std::vector<std::string> differences;
    CHECK(expected.Compare(B, &differences) == 0);
    const auto reject = [&](const auto &edit) {
        auto changed = std::make_shared<RigExecSkinTopology>(*topology);
        edit(changed.get());
        bind(changed);
        differences.clear();
        CHECK(expected.Compare(B, &differences) > 0);
        CHECK(!differences.empty());
    };
    reject([](auto *v) { v->weights[1] = 0.0f; });
    reject([](auto *v) { v->weights.push_back(0.0f); });
    reject([](auto *v) { v->indices[1] = 0; });
    reject([](auto *v) { ++v->elementSize; });
    reject([](auto *v) { ++v->pointCount; });
    reject([](auto *v) { ++v->influenceCount; });
    reject([](auto *v) { v->validated = false; });
    bind(nullptr);
    differences.clear();
    CHECK(expected.Compare(B, &differences) > 0);

    // Invalid raw layouts still retain exact non-finite payload bits.
    topology->validated = false;
    const uint32_t firstNaN = 0x7fc00011u;
    std::memcpy(&topology->weights[0], &firstNaN, sizeof(firstNaN));
    bind(topology);
    expected.Capture(B);
    bind(std::make_shared<RigExecSkinTopology>(*topology));
    differences.clear();
    CHECK(expected.Compare(B, &differences) == 0);
    reject([](auto *v) {
        const uint32_t nextNaN = 0x7fc00012u;
        std::memcpy(&v->weights[0], &nextNaN, sizeof(nextNaN));
    });
}

void
TestFrozenSparseRawLayoutDigest()
{
    RigExecFrameInputs inputs;
    inputs.layoutSourcePaths.push_back(
        {SdfPath("/Shape.offsets"), SdfPath("/Shape.pointIndices")});
    inputs.layoutLeaves.push_back(
        {VtValue(VtVec3fArray{GfVec3f(1, -0.0f, 0)}), VtValue(VtIntArray{0})});
    bool exact = false;
    const auto initial = RigExecFrozenControlDigest(inputs, &exact);
    CHECK(exact);
    const auto held = inputs;
    RigExecRetainedFrameState retained;
    retained.inputs = held;
    CHECK(RigExecFrozenControlDigest(held, &exact) == initial && exact);
    CHECK(RigExecChangedControls(retained, held, {}).empty());
    inputs.layoutLeaves[0][0] = VtValue(VtVec3fArray{GfVec3f(1, 0.0f, 0)});
    CHECK(RigExecFrozenControlDigest(inputs, &exact) != initial && exact);
    CHECK(RigExecChangedControls(retained, inputs, {}) ==
          std::vector<RigExecControlId>{
              RigExecControlIdForPath(SdfPath("/Shape.offsets"))});
    inputs = held;
    inputs.layoutLeaves[0][1] = VtValue(VtIntArray{1});
    CHECK(RigExecFrozenControlDigest(inputs, &exact) != initial && exact);
    CHECK(RigExecChangedControls(retained, inputs, {}) ==
          std::vector<RigExecControlId>{
              RigExecControlIdForPath(SdfPath("/Shape.pointIndices"))});
    inputs = held;
    inputs.layoutLeaves[0][0] = VtValue(VtVec3fArray());
    CHECK(RigExecFrozenControlDigest(inputs, &exact) != initial && exact);
    inputs = held;
    inputs.layoutSourcePaths[0].pop_back();
    RigExecFrozenControlDigest(inputs, &exact);
    CHECK(!exact);
}

void
TestVerifierRestoresAdoptedLayoutsAndBlendCaches()
{
    RigExecBakedProgramImpl B;
    B.chains.resize(1);
    B.chains[0].revisions.resize(1);
    auto &revision = B.chains[0].revisions[0];
    auto topology = std::make_shared<RigExecSkinTopology>();
    topology->indices = {0};
    topology->weights = {1.0f};
    topology->elementSize = 1;
    topology->pointCount = 1;
    topology->influenceCount = 1;
    topology->validated = true;
    revision.topology = revision.partitionTopology = topology;
    revision.topologyResolved = true;
    revision.blendChannels.resize(1);
    revision.blendChannels[0].samples.resize(1);
    auto &sample = revision.blendChannels[0].samples[0];
    auto layout = std::make_shared<RigExecBlendSampleLayout>();
    layout->offsets = {GfVec3f(1, -0.0f, 0)};
    layout->indices = {0};
    layout->pointCount = 1;
    layout->valid = true;
    sample.layout = layout;
    sample.lastPoints = {GfVec3f(2, 0, 0)};
    sample.layoutRefused = true;
    revision.deltasVersion = 7;
    RigExecBakedRunShadow shadow;
    shadow.Capture(B);

    // Independent allocations retain semantic equality; replay restoration
    // must restore all owned aliases and the sample cache, not only packets.
    revision.topology = std::make_shared<RigExecSkinTopology>(*topology);
    revision.partitionTopology = revision.topology;
    sample.layout = std::make_shared<RigExecBlendSampleLayout>(*layout);
    std::vector<std::string> differences;
    CHECK(shadow.Compare(B, &differences) == 0);
    revision.topologyResolved = false;
    sample.lastPoints[0] = GfVec3f(9, 0, 0);
    sample.layoutRefused = false;
    ++revision.deltasVersion;
    CHECK(shadow.Compare(B, &differences) > 0);
    shadow.Restore(&B);
    CHECK(revision.topology == topology);
    CHECK(revision.partitionTopology == topology);
    CHECK(revision.topologyResolved);
    CHECK(sample.layout == layout);
    CHECK(sample.lastPoints == std::vector<GfVec3f>{GfVec3f(2, 0, 0)});
    CHECK(sample.layoutRefused);
    CHECK(revision.deltasVersion == 7);
    differences.clear();
    CHECK(shadow.Compare(B, &differences) == 0);
    auto changed = std::make_shared<RigExecBlendSampleLayout>(*layout);
    changed->offsets[0][1] = 0.0f;
    sample.layout = changed;
    CHECK(shadow.Compare(B, &differences) > 0);
}

void
TestVerifierRestoresInputsAndChecksSelectedWork()
{
    RigExecBakedProgramImpl B;
    RigExecResolvedInputs inputs;
    B.resolvedInputs = &inputs;
    const SdfPath input("/Rig/Channels.value");
    inputs.SetProperty(input, VtValue(.25f));
    B.propertyResults[input] = VtValue(.25f);
    B.posedD = {RrMat4r(2)};
    B.parentSpaceM = {RrMat4r(3)};
    B.parentSpaceAuthored = {1};
    B.rotationSign = {5};
    B.lastPosedD = {RrMat4r(4)};
    B.lastParentSpaceM = {RrMat4r(5)};
    B.lastParentSpaceAuthored = {1};
    B.lastRotationSign = {3};
    B.headOverrides = {VtValue(.4f)};
    B.lastHeadOverrides = {VtValue(.2f)};
    B.headOverrideMoved = {1};
    B.readerWalkMoved = {1};
    B.readerWalkChanged = {1};
    B.chains.resize(1);
    B.chains[0].revisions.resize(1);
    B.chains[0].scheduleDirty = true;
    B.chains[0].revisions[0].created = true;
    RigExecBakedRunShadow before;
    before.Capture(B);
    B.posedD[0] = RrMat4r(9);
    B.parentSpaceM[0] = RrMat4r(9);
    B.parentSpaceAuthored[0] = 0;
    B.rotationSign[0] = 0;
    B.lastPosedD[0] = RrMat4r(9);
    B.lastParentSpaceM[0] = RrMat4r(9);
    B.lastParentSpaceAuthored[0] = 0;
    B.lastRotationSign[0] = 0;
    B.headOverrides.clear();
    B.lastHeadOverrides.clear();
    B.headOverrideMoved[0] = B.readerWalkMoved[0] = B.readerWalkChanged[0] = 0;
    inputs.SetProperty(input, VtValue(.75f));
    B.propertyResults.clear();
    B.chains[0].scheduleDirty = B.chains[0].revisions[0].created = false;
    before.Restore(&B);
    CHECK(B.posedD[0] == RrMat4r(2));
    CHECK(B.parentSpaceM[0] == RrMat4r(3));
    CHECK(B.parentSpaceAuthored[0] == 1 && B.rotationSign[0] == 5);
    CHECK(B.lastPosedD[0] == RrMat4r(4));
    CHECK(B.lastParentSpaceM[0] == RrMat4r(5));
    CHECK(B.lastParentSpaceAuthored[0] == 1 && B.lastRotationSign[0] == 3);
    CHECK(B.headOverrides[0].UncheckedGet<float>() == .4f);
    CHECK(B.lastHeadOverrides[0].UncheckedGet<float>() == .2f);
    CHECK(B.headOverrideMoved[0] && B.readerWalkMoved[0] &&
          B.readerWalkChanged[0]);
    CHECK(inputs.Find(input) &&
          inputs.Find(input)->UncheckedGet<float>() == .25f);
    CHECK(B.propertyResults.at(input).UncheckedGet<float>() == .25f);
    CHECK(B.chains[0].scheduleDirty && B.chains[0].revisions[0].created);

    B.steps.resize(2);
    B.steps[0].kind = RigExecBakedStepKind::OpChainHead;
    B.steps[1].kind = RigExecBakedStepKind::OpChainTail;
    for (auto &step : B.steps) {
        step.object = 0;
        step.label = "verifier fixture";
    }
    B.revisionIndex.emplace_back(0, 0);
    B.opGraph.Mutable().ops.resize(2);
    B.opGraph.Mutable().ops[0].originalIndex = 0;
    B.opGraph.Mutable().ops[1].originalIndex = 1;
    B.opExecution.ran = {0, 0};
    auto &revision = B.chains[0].revisions[0];
    revision.executed = false;
    revision.output = {GfVec3f(1, 2, 3)};
    revision.envelope = {.25f};
    B.providerProgram.valueKeys = {"raw:/Rig/Channels.value"};
    B.providerValues.values.resize(1);
    B.providerValues.PublishSource(0, VtValue(.25f), false, true);
    B.steps[0].counters.revisionsBuilt = 1;
    B.steps[1].counters.chainsBuilt = 1;
    RigExecBakedRunShadow cone;
    cone.Capture(B);
    // Identical values from a forced run with different, truthful work facts.
    B.opExecution.ran = {1, 1};
    revision.executed = true;
    B.steps[1].counters.revisionsExecuted = 1;
    std::vector<std::string> differences;
    CHECK(cone.Compare(B, &differences) == 0);
    revision.envelope[0] = .5f;
    CHECK(cone.Compare(B, &differences) != 0);
    revision.envelope[0] = .25f;
    revision.output[0][0] = 9;
    CHECK(cone.Compare(B, &differences) != 0);
    revision.output[0][0] = 1;
    B.providerValues.PublishSource(0, VtValue(.5f), false, true);
    CHECK(cone.Compare(B, &differences) != 0);
    B.providerValues.PublishSource(0, VtValue(.25f), false, false);
    CHECK(cone.Compare(B, &differences) != 0);
    B.providerValues.PublishSource(0, VtValue(.25f), false, true);
    CHECK(cone.Compare(B, &differences) == 0);
    // A skipped body cannot claim executed work, even with identical values.
    cone.Restore(&B);
    B.steps[1].counters.revisionsExecuted = 1;
    RigExecBakedRunShadow incorrectCone;
    incorrectCone.Capture(B);
    revision.executed = true;
    CHECK(incorrectCone.Compare(B, &differences) != 0);
    cone.Restore(&B);
    CHECK(!revision.executed);
    CHECK(B.steps[1].counters.revisionsExecuted == 0);
    CHECK(B.opExecution.ran == std::vector<char>({0, 0}));
    B.closed.Resize(2);
    B.closed.Set(0);
    B.closedSteps.Resize(2);
    B.closedSteps.Set(0);
    B.closureFull = false;
    const RigExecBakedRunStatistics statistics(B);
    B.closed.Set(1);
    B.closedSteps.Set(1);
    B.closureFull = true;
    statistics.Restore(&B);
    CHECK(B.closed.Test(0) && !B.closed.Test(1));
    CHECK(B.closedSteps.Test(0) && !B.closedSteps.Test(1));
    CHECK(!B.closureFull);
}

/// The shapes the edge sweep cannot see, each of which the validator must
/// refuse by name: a read whose producer is later, missing or the reader
/// itself; a phased-read prefix that reaches past its reader; edges that
/// point backward or disagree; and a cluster order that is incomplete or
/// out of order.
void
TestTheValidatorRejectsAMalformedGraph()
{
    using D = RigExecBakedSlotDomain;
    {
        // The well-formed control: step 1 reads what step 0 wrote.
        RigExecBakedProgramImpl B;
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::WeightPacket, 0)}));
        B.steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 0)},
                                   {RigExecBakedOne(D::WeightPacket, 1)}));
        CHECK(ScheduleByHand(&B));
        std::string error;
        CHECK(RigExecBakedValidateStepGraph(B, &error));
        CHECK(error.empty());
        CHECK(B.steps[1].preds == std::vector<int>{0});
    }
    {
        // Declaration order does not constrain execution: the exact producer
        // emitted second must precede its consumer in the canonical graph.
        RigExecBakedProgramImpl B;
        B.steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 1)},
                                   {RigExecBakedOne(D::WeightPacket, 0)}));
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::WeightPacket, 1)}));
        CHECK(ScheduleByHand(&B));
        CHECK(B.steps[0].writes.front() == RigExecBakedOne(D::WeightPacket, 1));
        CHECK(B.steps[1].preds == std::vector<int>{0});
        std::string error;
        CHECK(RigExecBakedValidateStepGraph(B, &error));
    }
    {
        // Aggregate inputs bind their exact producer in either declaration
        // order; execution never depends on a cached prior-generation value.
        RigExecBakedProgramImpl B;
        B.steps.push_back(HandStep({RigExecBakedOne(D::Aggregate, 1)},
                                   {RigExecBakedOne(D::Aggregate, 0)}));
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::Aggregate, 1)}));
        CHECK(ScheduleByHand(&B));
        CHECK(B.steps[0].writes.front() == RigExecBakedOne(D::Aggregate, 1));
        CHECK(B.steps[1].preds == std::vector<int>{0});
        std::string canonicalError;
        CHECK(RigExecBakedValidateStepGraph(B, &canonicalError));
        RigExecBakedProgramImpl ordered;
        ordered.steps.push_back(
            HandStep({}, {RigExecBakedOne(D::Aggregate, 1)}));
        ordered.steps.push_back(HandStep({RigExecBakedOne(D::Aggregate, 1)},
                                         {RigExecBakedOne(D::Aggregate, 0)}));
        CHECK(ScheduleByHand(&ordered));
        std::string error;
        CHECK(RigExecBakedValidateStepGraph(ordered, &error));
        CHECK(error.empty());
    }
    {
        RigExecBakedProgramImpl B;
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::CommitTable, 0)}));
        B.steps.push_back(
            HandStep({RigExecBakedRange(D::CommitTable, 0, 4)}, {}));
        std::string error;
        CHECK(!ScheduleByHand(&B, &error));
        CHECK(error.find("read has no producer or declared sampled source") !=
              std::string::npos);
        CHECK(error.find("domain " + std::to_string(uint32_t(D::CommitTable)) +
                         " slot 1") != std::string::npos);
    }
    {
        // A self-read is a real SCC. SetAside excludes its body and resets
        // its retained output every generation, including held visits.
        RigExecBakedProgramImpl B;
        B.weightPackets.resize(1);
        B.steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 0)},
                                   {RigExecBakedOne(D::WeightPacket, 0)}));
        CHECK(ScheduleByHand(&B));
        CHECK(B.opGraph->cycles.size() == 1 && B.excludedSteps.size() == 1);
        CHECK(B.steps.empty());
        for (int visit = 0; visit < 2; ++visit) {
            B.weightPackets[0].valid = true;
            B.weightPackets[0].values = {0.75f};
            CHECK(RigExecBakedExecuteOpGraph(&B, UsdTimeCode(1), false));
            CHECK(!B.weightPackets[0].valid &&
                  B.weightPackets[0].values.empty());
        }
    }
    {
        // SCC placement outputs must lose stale validity on every visit.
        RigExecBakedProgramImpl B;
        B.volumePlacement.resize(1, RrMat4r(1));
        B.volumePlacementBase.resize(1, RrMat4r(1));
        B.placedVolumes = {1};
        for (auto domain : {D::WeightFrames, D::WeightFramesBase})
            B.steps.push_back(HandStep({RigExecBakedOne(domain, 0)},
                                       {RigExecBakedOne(domain, 0)}));
        CHECK(ScheduleByHand(&B));
        CHECK(B.steps.empty() && B.opAdapter.excludedValues.size() == 2);
        for (int visit = 0; visit < 2; ++visit) {
            B.volumePlacement[0] = B.volumePlacementBase[0] = RrMat4r(1);
            CHECK(RigExecBakedExecuteOpGraph(&B, UsdTimeCode(1), false));
            CHECK(std::isnan(B.volumePlacement[0][3][0]));
            CHECK(std::isnan(B.volumePlacementBase[0][3][0]));
            CHECK(B.placedVolumes[0] == 1);
        }
    }
    {
        // A source domain needs no producer.
        RigExecBakedProgramImpl B;
        B.solvers.resize(1);
        B.chains.resize(1);
        B.steps.push_back(HandStep({RigExecBakedOne(D::SolverPoints, 0),
                                    RigExecBakedOne(D::ChainInput, 0)},
                                   {RigExecBakedOne(D::WeightPacket, 0)}));
        B.steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 0)}, {}));
        CHECK(ScheduleByHand(&B));
        std::string error;
        CHECK(RigExecBakedValidateStepGraph(B, &error));
        CHECK(error.empty());
    }
    {
        RigExecBakedProgramImpl B;
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::WeightPacket, 0)}));
        B.steps.push_back(HandStep({}, {RigExecBakedOne(D::WeightPacket, 0)}));
        std::string error;
        B.steps[0].descriptorKey = "first";
        B.steps[1].descriptorKey = "duplicate";
        CHECK(!RigExecBakedCompileOpGraph(&B, &error));
        CHECK(error.find("multiple typed producers") != std::string::npos);
        CHECK(error.find("first") != std::string::npos);
        CHECK(error.find("duplicate") != std::string::npos);
    }
    // A three-step chain, valid as built; each case below breaks one thing.
    const auto chain = [](RigExecBakedProgramImpl *B) {
        B->steps.push_back(HandStep({}, {RigExecBakedOne(D::WeightPacket, 0)}));
        B->steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 0)},
                                    {RigExecBakedOne(D::WeightPacket, 1)}));
        B->steps.push_back(HandStep({RigExecBakedOne(D::WeightPacket, 1)}, {}));
        CHECK(ScheduleByHand(B));
    };
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        B.steps[0].preds = {1};
        B.steps[1].succs = {0, 2};
        ExpectRejected(B, "a backward predecessor",
                       {"step 0 (OpNode every volume weight) "
                        "depends on step 1",
                        "not earlier in program order"});
    }
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        B.steps[0].succs.clear();
        ExpectRejected(
            B, "a predecessor that does not know its successor",
            {"step 1", "depends on step 0", "does not list it as a successor"});
    }
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        RigExecCompiledGraph graph = *B.opGraph;
        CHECK(graph.clusters.size() == 3);
        std::reverse(graph.clusters.begin(), graph.clusters.end());
        std::string error;
        CHECK(!RigExecValidateOpClusters(graph, &error));
        CHECK(error.find("invalid operation cluster member") !=
              std::string::npos);
    }
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        RigExecCompiledGraph graph = *B.opGraph;
        graph.clusters.pop_back();
        std::string error;
        CHECK(!RigExecValidateOpClusters(graph, &error));
        CHECK(error.find("operation missing from cluster translation") !=
              std::string::npos);
    }
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        RigExecCompiledGraph graph = *B.opGraph;
        graph.clusters[2].predecessors.clear();
        graph.clusters[1].successors.clear();
        std::string error;
        CHECK(!RigExecValidateOpClusters(graph, &error));
        CHECK(error.find("cluster edges differ from operation dependencies") !=
              std::string::npos);
    }
    {
        RigExecBakedProgramImpl B;
        chain(&B);
        RigExecCompiledGraph graph = *B.opGraph;
        std::swap(graph.clusters[0].members, graph.clusters[1].members);
        std::string error;
        CHECK(!RigExecValidateOpClusters(graph, &error));
        CHECK(error.find("invalid operation cluster member") !=
              std::string::npos);
    }
}

/// Placement values feed a current-phase field, whose assembly consumer
/// reads the produced field rather than measuring the points a second time.
void
TestAPlacementReadNeedsItsVolumesStep()
{
    using D = RigExecBakedSlotDomain;
    const auto build = [](RigExecBakedProgramImpl *B,
                          std::vector<RigExecBakedSlotRange> placementReads,
                          std::string *compileError = nullptr) {
        B->paths = {SdfPath("/Rig/Joint"), SdfPath("/Rig/Joint/SphereA"),
                    SdfPath("/Rig/SphereB")};
        B->pathTexts = RigExecBakedSpellPathTexts(B->paths);
        B->xformSlots = {1, 2};
        B->slotKind.assign(3, RigExecBakedSlotKind::XformDerived);
        B->base.resize(3);
        B->fin.resize(3);
        B->baseLast = B->finLast = {0, 1, 2};
        B->chains.resize(1);
        B->chains[0].revisions.resize(1);
        auto &revision = B->chains[0].revisions[0];
        revision.moverPath = SdfPath("/Rig/Movers/Smooth");
        revision.op = RigExecRevisionOp::Smooth;
        revision.weightCurrentPhase = true;
        revision.weightObject = revision.weightField = 0;
        B->revisionIndex = {{0, 0}};
        B->revisionFuseStep = {-1};
        B->revisionChunkBase = {0};
        B->revisionChunkCount = {0};
        B->chainRevisionBegin = {0};
        B->chainRevisionEnd = {1};
        B->weightObjects.resize(1);
        B->weightObjects[0].path = SdfPath("/Rig/Weights/Field");
        B->weightFields.resize(1);
        auto &field = B->weightFields[0];
        field.object = field.consumer = 0;
        field.form = RigExecBakedProgramImpl::WeightField::Form::Revision;
        field.nodeObjects = {0};
        RigExecBakedOpOrigin origin;
        origin.family = RigExecBakedOpFamily::WeightField;
        origin.object = 0;
        origin.part = 0;
        B->opNodeOrigins = {origin};
        field.placementPhase =
            RigExecBakedProgramImpl::WeightField::PlacementPhase::Final;
        for (const auto &range : placementReads)
            for (uint32_t slot = range.begin; slot < range.end; ++slot)
                field.volumes.push_back(int(slot));
        B->steps.push_back(HandStep({RigExecBakedOne(D::ChainInput, 0)},
                                    {RigExecBakedOne(D::ChainBase, 0)}));
        RigExecBakedStep packet =
            rigExecTest::OriginStep(*B, RigExecBakedOpFamily::WeightPacket,
                                    RigExecBakedOpOriginKind::WeightPacket, 0);
        packet.writes = {RigExecBakedOne(D::WeightPacket, 0)};
        B->steps.push_back(packet);
        for (int slot : {1, 2}) {
            RigExecBakedStep step = rigExecTest::OriginStep(
                *B, RigExecBakedOpFamily::VolumePlacement,
                RigExecBakedOpOriginKind::VolumePlacements, slot, 1);
            step.reads = {RigExecBakedOne(D::PoseFin, slot)};
            step.writes = {RigExecBakedOne(D::WeightFrames, slot)};
            B->steps.push_back(step);
        }
        RigExecBakedStep measure;
        measure.kind = RigExecBakedStepKind::OpNode;
        measure.object = 0;
        measure.reads = std::move(placementReads);
        measure.reads.push_back(RigExecBakedOne(D::ChainBase, 0));
        measure.writes = {RigExecBakedOne(D::WeightField, 0)};
        B->steps.push_back(measure);
        B->steps.push_back(HandStep({RigExecBakedOne(D::ChainBase, 0),
                                     RigExecBakedOne(D::WeightPacket, 0),
                                     RigExecBakedOne(D::WeightField, 0)},
                                    {}));
        RigExecBakedStep tail;
        tail.kind = RigExecBakedStepKind::OpChainTail;
        tail.object = 0;
        tail.reads = {RigExecBakedOne(D::ChainBase, 0)};
        tail.writes = {RigExecBakedOne(D::RevisionDone, 0),
                       RigExecBakedOne(D::ChainDirty, 0),
                       RigExecBakedOne(D::ChainPoints, 0)};
        B->revisionFuseStep = {int(B->steps.size())};
        B->steps.push_back(tail);
        return ScheduleByHand(B, compileError);
    };
    const auto index = [](const RigExecBakedProgramImpl &B,
                          RigExecBakedOpOriginKind kind, int object) {
        for (size_t s = 0; s < B.steps.size(); ++s) {
            const RigExecBakedStepIdentity id =
                RigExecBakedIdentityOf(B, B.steps[s]);
            if (id.kind == kind && id.object == object)
                return int(s);
        }
        return -1;
    };
    for (const std::vector<int> volumes :
         {std::vector<int>{2}, std::vector<int>{1, 2}}) {
        RigExecBakedProgramImpl B;
        std::vector<RigExecBakedSlotRange> reads;
        for (int slot : volumes)
            reads.push_back(RigExecBakedOne(D::WeightFrames, slot));
        std::string error;
        CHECK(build(&B, reads, &error));
        CHECK(RigExecBakedValidateStepGraph(B, &error));
        if (!error.empty())
            std::printf("FAIL placement field: %s\n", error.c_str());
        CHECK(error.empty());
        const int a = index(B, RigExecBakedOpOriginKind::VolumePlacements, 1);
        const int b = index(B, RigExecBakedOpOriginKind::VolumePlacements, 2);
        const int measured = index(B, RigExecBakedOpOriginKind::OpNode, 0);
        int assembled = -1;
        for (size_t s = 0; s < B.steps.size(); ++s)
            for (const auto &read : B.steps[s].reads)
                if (read.domain == D::WeightField)
                    assembled = int(s);
        CHECK(a >= 0 && b >= 0 && measured >= 0 && assembled >= 0);
        if (a < 0 || b < 0 || measured < 0 || assembled < 0)
            continue;
        CHECK(B.steps[size_t(a)].label ==
              "VolumePlacements /Rig/Joint/SphereA");
        CHECK(B.steps[size_t(b)].label == "VolumePlacements /Rig/SphereB");
        std::vector<int> expected{
            index(B, RigExecBakedOpOriginKind::OpNode, -1)};
        for (int slot : volumes)
            expected.push_back(
                index(B, RigExecBakedOpOriginKind::VolumePlacements, slot));
        std::sort(expected.begin(), expected.end());
        CHECK(B.steps[size_t(measured)].preds == expected);
        CHECK(std::binary_search(B.steps[size_t(assembled)].preds.begin(),
                                 B.steps[size_t(assembled)].preds.end(),
                                 measured));
        auto &producer = B.steps[size_t(measured)];
        const auto savedFieldReads = producer.reads;
        producer.reads.erase(
            std::remove_if(
                producer.reads.begin(), producer.reads.end(),
                [](const auto &read) { return read.domain == D::ChainBase; }),
            producer.reads.end());
        CHECK(!RigExecBakedValidateStepGraph(B, &error));
        CHECK(error.find("omits its entering base") != std::string::npos);
        producer.reads = savedFieldReads;
    }
    RigExecBakedProgramImpl B;
    std::string error;
    CHECK(!build(&B,
                 {RigExecBakedOne(D::WeightFrames, 1),
                  RigExecBakedOne(D::WeightFrames, 3)},
                 &error));
    CHECK(!B.opAdapter.compiled);
    CHECK(error.find("read has no producer or declared sampled source") !=
          std::string::npos);
    CHECK(error.find("domain " + std::to_string(uint32_t(D::WeightFrames)) +
                     " slot 3") != std::string::npos);
}

std::string
CanonicalLabel(const RigExecBakedProgramImpl &B, RigExecBakedOpOriginKind kind,
               int object)
{
    for (const auto &step : B.steps) {
        const RigExecBakedStepIdentity id = RigExecBakedIdentityOf(B, step);
        if (id.kind == kind && id.object == object)
            return "(" + step.label + ")";
    }
    CHECK(false);
    return "(missing operation)";
}

/// Pose bindings on stacked_solvers (FK solve, its commit, IK solve, its
/// commit, then the matrices), each edited to name a version that is written
/// later, twice or never. Every pose slot's first writer is its compose, so
/// the slot check passes all of these; only the version binding catches
/// them. Each case restores what it broke, and the restored program must
/// pass again.
void
TestTheValidatorRejectsALaterPoseVersion()
{
    BuiltProgram built = BuildStage(MakeStackedSolversStage());
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    // The program is this test's own, so it may be edited in place.
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    CHECK(B.commits.size() >= 2);
    if (B.commits.size() < 2 || B.commits.front().slotReads.empty() ||
        B.commits.front().slotCarry.empty() ||
        B.commits.front().slotWrites.empty() ||
        B.commits.back().slotWrites.empty()) {
        ++failures;
        std::printf("FAIL stacked_solvers: no two commits to bind across\n");
        return;
    }
    std::string error;
    CHECK(RigExecBakedValidateStepGraph(B, &error));
    RigExecBakedCommit &first = B.commits.front();
    const uint32_t later = B.commits.back().slotWrites.front();
    const auto passes = [&](const char *what) {
        std::string restored;
        if (!RigExecBakedValidateStepGraph(B, &restored)) {
            ++failures;
            std::printf("FAIL %s: rejected after the restore: %s\n", what,
                        restored.c_str());
        }
    };

    {
        const uint32_t bound = first.slotReads.front();
        first.slotReads.front() = later;
        ExpectRejected(
            B, "a commit read of a later commit's version",
            {CanonicalLabel(B, RigExecBakedOpOriginKind::SolverCommit, 0) +
                 " is bound to PoseFin version",
             "/Asset/Rig/Joints/", "writes at or after it"});
        first.slotReads.front() = bound;
        passes("a commit read of a later commit's version");
    }
    {
        // Both solves precede the last commit, so either one's control read
        // bound to its write-back is a read of the future.
        RigExecBakedProgramImpl::Solver *solver = nullptr;
        for (RigExecBakedProgramImpl::Solver &candidate : B.solvers) {
            if (!candidate.controlReads.empty()) {
                solver = &candidate;
                break;
            }
        }
        CHECK(solver != nullptr);
        if (solver) {
            const uint32_t bound = solver->controlReads.front();
            solver->controlReads.front() = later;
            ExpectRejected(B, "a solver control read of a later version",
                           {"(" + solver->path.GetString() + ")",
                            "is bound to PoseFin version",
                            "writes at or after it"});
            solver->controlReads.front() = bound;
            passes("a solver control read of a later version");
            const size_t solverIndex = size_t(solver - B.solvers.data());
            auto solve = std::find_if(
                B.steps.begin(), B.steps.end(), [&](const auto &step) {
                    const RigExecBakedStepIdentity id =
                        RigExecBakedIdentityOf(B, step);
                    return id.kind == RigExecBakedOpOriginKind::Solve &&
                           id.object == int(solverIndex);
                });
            CHECK(solve != B.steps.end());
            if (solve != B.steps.end()) {
                const auto reads = solve->reads;
                solve->reads.erase(
                    std::remove_if(
                        solve->reads.begin(), solve->reads.end(),
                        [&](const auto &read) {
                            return read.domain ==
                                       RigExecBakedSlotDomain::PoseFin &&
                                   read.begin <= bound && bound < read.end;
                        }),
                    solve->reads.end());
                CHECK(solve->reads.size() < reads.size());
                ExpectRejected(
                    B, "a solver body binding without its declared input",
                    {"(" + solver->path.GetString() +
                         ") is bound to PoseFin version " +
                         std::to_string(bound),
                     "without declaring it"});
                solve->reads = reads;
                passes("a solver body binding without its declared input");
            }
        }
    }
    {
        // A candidate carry reads the entering version. Neither a later
        // writer nor its own still-unwritten output is a valid fallback.
        const uint32_t carried = first.slotCarry.front();
        first.slotCarry.front() = later;
        ExpectRejected(
            B, "a carry of another commit's later version",
            {CanonicalLabel(B, RigExecBakedOpOriginKind::SolverCommit, 0) +
                 " is bound to PoseFin version",
             "writes at or after it"});
        first.slotCarry.front() = first.slotWrites.front();
        // A missing candidate executes carry before its own output exists.
        // Naming that output would retain the prior run's frame.
        ExpectRejected(
            B, "a candidate carrying its own unreadable output",
            {CanonicalLabel(B, RigExecBakedOpOriginKind::SolverCommit, 0) +
                 " is bound to PoseFin version " +
                 std::to_string(first.slotWrites.front()),
             "writes at or after it"});
        first.slotCarry.front() = carried;
        passes("a carry of another commit's later version");
    }
    {
        // Candidate outcomes (produced or carried) are written before the
        // descendant loop. A descendant of the same provider may carry that
        // earlier output, with the same slot identity and a distinct SSA ID.
        const auto original = first;
        const size_t finSize = B.fin.size(), baseSize = B.base.size();
        auto apply =
            std::find_if(B.steps.begin(), B.steps.end(), [&](const auto &step) {
                const RigExecBakedStepIdentity id =
                    RigExecBakedIdentityOf(B, step);
                return id.kind == RigExecBakedOpOriginKind::SolverCommit &&
                       id.object == 0;
            });
        CHECK(apply != B.steps.end() && !first.split && first.solverOutput);
        if (apply != B.steps.end() && !first.split && first.solverOutput) {
            const auto writes = apply->writes;
            first.propagate.emplace_back(first.slots.front(),
                                         first.slots.front());
            first.descendantReads.push_back(first.slotReads.front());
            first.closestReads.push_back(first.slotReads.front());
            first.descendantCarry.push_back(first.slotWrites.front());
            first.descendantBaseCarry.push_back(first.slotBaseWrites.front());
            first.descendantWrites.push_back(uint32_t(B.fin.size()));
            first.descendantBaseWrites.push_back(uint32_t(B.base.size()));
            B.fin.emplace_back();
            B.base.emplace_back();
            apply->writes.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::PoseFin,
                                first.descendantWrites.back()));
            apply->writes.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::PoseBase,
                                first.descendantBaseWrites.back()));
            std::string internal;
            CHECK(RigExecBakedValidateStepGraph(B, &internal));
            if (!internal.empty())
                std::printf("FAIL valid earlier-candidate carry: %s\n",
                            internal.c_str());
            first = original;
            B.fin.resize(finSize);
            B.base.resize(baseSize);
            apply->writes = writes;
            passes("an earlier candidate carried by its descendant");
        }
    }
    {
        // Every matrix runs after the whole walk, so no version here is
        // later than one; a last-version entry nothing writes is the same
        // stale read.
        int matrix = -1;
        uint32_t slot = 0;
        for (size_t index = 0; index < B.steps.size() && matrix < 0; ++index) {
            const RigExecBakedStepIdentity id =
                RigExecBakedIdentityOf(B, B.steps[index]);
            if (id.kind != RigExecBakedOpOriginKind::ProviderMatrix) {
                continue;
            }
            for (const RigExecBakedSlotRange &read : B.steps[index].reads) {
                if (read.domain == RigExecBakedSlotDomain::PoseFin &&
                    !read.IsEmpty()) {
                    matrix = int(index);
                    slot = uint32_t(id.object);
                    break;
                }
            }
        }
        CHECK(matrix >= 0 && slot < B.finLast.size());
        if (matrix >= 0 && slot < B.finLast.size()) {
            const uint32_t last = B.finLast[slot];
            const uint32_t unwritten = uint32_t(B.fin.size());
            B.finLast[slot] = unwritten;
            ExpectRejected(
                B, "a last-version read of an unwritten version",
                {"step " + std::to_string(matrix) + " " +
                     CanonicalLabel(B, RigExecBakedOpOriginKind::ProviderMatrix,
                                    int(slot)),
                 "is bound to PoseFin version " + std::to_string(unwritten),
                 "which no step writes"});
            B.finLast[slot] = last;
            passes("a last-version read of an unwritten version");
        }
    }
    {
        // BindPoseVersions hands each entry to one writer; a second hides
        // the first's write from every reader bound to it.
        const uint32_t own = first.slotWrites.front();
        first.slotWrites.front() = later;
        ExpectRejected(
            B, "two commits writing one version",
            {CanonicalLabel(B, RigExecBakedOpOriginKind::SolverCommit,
                            int(B.commits.size() - 1)) +
                 " writes PoseFin version " + std::to_string(later),
             CanonicalLabel(B, RigExecBakedOpOriginKind::SolverCommit, 0) +
                 " writes too"});
        first.slotWrites.front() = own;
        passes("two commits writing one version");
    }
    {
        const uint32_t last = B.finLast.back();
        B.finLast.pop_back();
        ExpectRejected(B, "a last-version table one slot short",
                       {"the last-version table holds " +
                        std::to_string(B.finLast.size()) + " PoseFin and " +
                        std::to_string(B.baseLast.size()) +
                        " PoseBase entries for " +
                        std::to_string(B.paths.size()) + " pose slots"});
        B.finLast.push_back(last);
        passes("a last-version table one slot short");
    }
}

/// Frame records on frame_record_fallbacks (three constraints on one joint,
/// AtPrim matrix-mover readers), each edited to break one rule the validator
/// owns: a record bound to a later commit's version of its provider, a fold
/// reading a record no step evaluates, a record with no FrameMatrix
/// step, and a FrameMatrix step naming a negative record. Each case restores what it broke, and the restored program must
/// pass again.
void
TestTheValidatorRejectsABadFrameRecord(const std::string &fixtures)
{
    BuiltProgram built = Build(fixtures + "/frame_record_fallbacks.usda");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    TestTheValidatorAcceptsTheProgram(built, "frame_record_fallbacks");
    const auto passes = [&](const char *what) {
        std::string restored;
        if (!RigExecBakedValidateStepGraph(B, &restored)) {
            ++failures;
            std::printf("FAIL %s: rejected after the restore: %s\n", what,
                        restored.c_str());
        }
    };
    // The records in walk order: C1, C2, C3.
    CHECK(B.frameRecords.size() == 3);
    if (B.frameRecords.size() != 3) {
        return;
    }
    {
        // C1's record bound to the version C3's commit writes.
        RigExecBakedFrameRecord &first = B.frameRecords.front();
        const RigExecBakedFrameRecord &last = B.frameRecords.back();
        const uint32_t bound = first.version;
        first.version = last.version;
        ExpectRejected(
            B, "a frame record bound to a later commit's version",
            {CanonicalLabel(B, RigExecBakedOpOriginKind::FrameMatrix, 0) +
                 " is bound to PoseFin version " +
                 std::to_string(last.version) + " of /RecordAsset/Rig/Joints/X",
             "(/RecordAsset/Rig/Movers/Constrain/C3) writes at or after it"});
        first.version = bound;
        passes("a frame record bound to a later commit's version");
    }
    {
        // A fold (a matrix revision's MoverTransform op node) reading one
        // record past the table.
        RigExecBakedStep *fold = nullptr;
        for (RigExecBakedStep &step : B.steps) {
            if (step.kind == RigExecBakedStepKind::OpNode &&
                RigExecBakedRevisionOfOpStep(B, step) >= 0) {
                for (const RigExecBakedSlotRange &read : step.reads) {
                    if (read.domain == RigExecBakedSlotDomain::FrameMatrix) {
                        fold = &step;
                    }
                }
            }
        }
        CHECK(fold != nullptr);
        if (fold) {
            const int unwritten = int(B.frameRecords.size());
            fold->reads.push_back(RigExecBakedOne(
                RigExecBakedSlotDomain::FrameMatrix, unwritten));
            ExpectRejected(B, "a fold reading a record no step evaluates",
                           {"(" + fold->label + ")",
                            "reads FrameMatrix[" + std::to_string(unwritten),
                            "which no step writes"});
            fold->reads.pop_back();
            passes("a fold reading a record no step evaluates");
        }
    }
    {
        // A record no FrameMatrix step evaluates.
        B.frameRecords.push_back(B.frameRecords.front());
        ExpectRejected(B, "a frame record with no step",
                       {"frame record 3 of /RecordAsset/Rig/Joints/X after "
                        "/RecordAsset/Rig/Movers/Constrain/Group/C1 has no "
                        "FrameMatrix step"});
        B.frameRecords.pop_back();
        passes("a frame record with no step");
    }
    {
        // A FrameMatrix step naming a negative record.
        RigExecBakedStep *first = nullptr;
        for (RigExecBakedStep &step : B.steps) {
            const RigExecBakedStepIdentity id = RigExecBakedIdentityOf(B, step);
            if (id.kind == RigExecBakedOpOriginKind::FrameMatrix &&
                id.object == 0) {
                first = &step;
            }
        }
        CHECK(first != nullptr);
        if (first) {
            RigExecBakedOpOrigin &origin =
                B.opNodeOrigins[size_t(first->object)];
            origin.object = -1;
            ExpectRejected(
                B, "a FrameMatrix step naming record -1",
                {"(" + first->label + ") names frame record -1 of 3"});
            origin.object = 0;
            passes("a FrameMatrix step naming record -1");
        }
    }
}

/// A solver's frame record on solver_checkpoint (LegFK's knee) edited to
/// read the wrong entry of its commit's `present` table: a negative
/// position, then the position of another slot LegFK writes. The validator
/// must refuse both, and pass again once the position is restored.
void
TestTheValidatorRejectsABadSolverRecord(const std::string &fixtures)
{
    BuiltProgram built = Build(fixtures + "/solver_checkpoint.usda");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    TestTheValidatorAcceptsTheProgram(built, "solver_checkpoint");
    const SdfPath legFk("/CheckpointAsset/Rig/Stack/LegFK");
    RigExecBakedFrameRecord *record = nullptr;
    for (RigExecBakedFrameRecord &candidate : B.frameRecords) {
        if (candidate.mover == legFk) {
            record = &candidate;
        }
    }
    CHECK(record != nullptr);
    if (!record) {
        return;
    }
    const RigExecBakedCommit &commit = B.commits[size_t(record->commit)];
    CHECK(commit.solverOutput);
    int other = -1;
    for (size_t k = 0; k < commit.slots.size(); ++k) {
        if (commit.slots[k] != record->slot) {
            other = int(k);
        }
    }
    CHECK(other >= 0);
    const std::string step = "(" + record->mover.GetString() + ")";
    const auto passes = [&](const char *what) {
        std::string restored;
        if (!RigExecBakedValidateStepGraph(B, &restored)) {
            ++failures;
            std::printf("FAIL %s: rejected after the restore: %s\n", what,
                        restored.c_str());
        }
    };
    const int position = record->position;
    for (const int wrong : {-1, other}) {
        if (wrong == -1 || other >= 0) {
            record->position = wrong;
            ExpectRejected(B, "a solver record reading the wrong position",
                           {step + " reads position " + std::to_string(wrong) +
                            " of commit " + std::to_string(record->commit) +
                            ", which is not the provider it records"});
            record->position = position;
            passes("a solver record reading the wrong position");
        }
    }
}

/// Provider emission retains authored slot order. The shared compiler binds
/// switched sources to exact producers, orders one-way reads, and sets aside
/// both members of a switch SCC rather than retaining last-run matrices.
void
TestASwitchCycleIsDetectedNotEmitted()
{
    using D = RigExecBakedSlotDomain;
    const auto program = [](RigExecBakedProgramImpl *B, bool both) {
        B->posedM.assign(2, RrMat4r(3));
        B->steps.push_back(HandStep({RigExecBakedOne(D::PosedM, 1)},
                                    {RigExecBakedOne(D::PosedM, 0)}));
        B->steps.push_back(
            HandStep(both ? std::vector<RigExecBakedSlotRange>{RigExecBakedOne(
                                D::PosedM, 0)}
                          : std::vector<RigExecBakedSlotRange>{},
                     {RigExecBakedOne(D::PosedM, 1)}));
        CHECK(ScheduleByHand(B));
    };
    {
        RigExecBakedProgramImpl B;
        program(&B, false);
        CHECK(B.opGraph->cycles.empty());
        CHECK(B.steps.size() == 2);
        CHECK(B.steps[0].writes.front() == RigExecBakedOne(D::PosedM, 1));
        CHECK(B.steps[1].preds == std::vector<int>{0});
    }
    {
        RigExecBakedProgramImpl B;
        program(&B, true);
        CHECK(B.opGraph->cycles.size() == 1);
        CHECK(B.excludedSteps.size() == 2 && B.steps.empty());
        CHECK(B.opAdapter.excludedValues.size() == 2);
        for (int visit = 0; visit < 2; ++visit) {
            B.posedM.assign(2, RrMat4r(3));
            CHECK(RigExecBakedExecuteOpGraph(&B, UsdTimeCode(1), false));
            CHECK(std::isnan(B.posedM[0][3][0]) &&
                  std::isnan(B.posedM[1][3][0]));
        }
    }
}

/// Every revision's join is its chain's OpChainTail, and a weight field
/// over a revision reads the version entering it: the base it samples or
/// reads for the chain's first revision, else the entering version's groups.
void
TestEachChainReaderBindsOneVersion(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    const size_t revisions = B.revisionIndex.size();
    CHECK(B.revisionFuseStep.size() == revisions);
    if (B.revisionFuseStep.size() != revisions) {
        return;
    }
    for (size_t id = 0; id < revisions; ++id) {
        const int fuse = B.revisionFuseStep[id];
        CHECK(fuse >= 0 && size_t(fuse) < B.steps.size() &&
              B.steps[size_t(fuse)].kind == RigExecBakedStepKind::OpChainTail &&
              B.steps[size_t(fuse)].object == B.revisionIndex[id].first);
    }
    size_t checked = 0;
    for (const RigExecBakedStep &step : B.steps) {
        const int field = RigExecBakedWeightFieldOf(B, step);
        if (field < 0 ||
            B.weightFields[size_t(field)].form !=
                RigExecBakedProgramImpl::WeightField::Form::Revision)
            continue;
        const int id = B.weightFields[size_t(field)].consumer;
        const auto &[c, r] = B.revisionIndex[size_t(id)];
        ++checked;
        if (r == 0) {
            // The first revision's field samples the base it reads.
            const RigExecBakedSlotRange base =
                RigExecBakedOne(RigExecBakedSlotDomain::ChainBase, c);
            CHECK(std::find(step.writes.begin(), step.writes.end(), base) !=
                      step.writes.end() ||
                  std::find(step.reads.begin(), step.reads.end(), base) !=
                      step.reads.end());
            continue;
        }
        std::vector<RigExecBakedSlotRange> groups;
        for (size_t g = 0; g + 1 < B.chains[size_t(c)].groupBounds.size(); ++g)
            RigExecBakedDeclareGroupRead(B, c, size_t(r), g, &groups);
        for (const RigExecBakedSlotRange &read : groups)
            CHECK(std::find(step.reads.begin(), step.reads.end(), read) !=
                  step.reads.end());
    }
    std::printf("  %s: %zu weight field chain readers\n", name, checked);
}

/// Independently rebuild dense typed producer dependencies from declarations.
/// Reads bind their unique producer regardless of descriptor emission order;
/// two reads alone and writes to distinct SSA values add no causal edge.
std::vector<uint64_t>
ConflictClosure(const std::vector<std::vector<RigExecBakedSlotRange>> &reads,
                const std::vector<std::vector<RigExecBakedSlotRange>> &writes,
                size_t *words)
{
    const size_t count = reads.size();
    *words = (count + 63) / 64;
    std::vector<uint64_t> bits(count * *words, 0);
    std::vector<RigExecBakedStep> sites(count);
    for (size_t step = 0; step < count; ++step)
        sites[step].writes = writes[step];
    const WriteSiteIndex producers(sites);
    for (size_t step = 0; step < count; ++step)
        for (const auto &range : writes[step]) {
            if (range.IsEmpty())
                continue;
            for (const auto &site : producers.Overlapping(range))
                if (!writes[site.first][site.second].IsEmpty())
                    CHECK(site.first == step);
        }
    std::vector<std::vector<size_t>> direct(count);
    for (size_t step = 0; step < count; ++step)
        for (const auto &range : reads[step]) {
            if (range.IsEmpty())
                continue;
            for (const auto &site : producers.Overlapping(range)) {
                if (site.first == step ||
                    writes[site.first][site.second].IsEmpty())
                    continue;
                CHECK(site.first < step);
                if (site.first < step)
                    direct[step].push_back(site.first);
            }
        }
    // Each predecessor's already closed row includes all its ancestors.
    for (size_t step = 0; step < count; ++step) {
        auto &preds = direct[step];
        std::sort(preds.begin(), preds.end());
        preds.erase(std::unique(preds.begin(), preds.end()), preds.end());
        uint64_t *row = &bits[step * *words];
        for (size_t pred : preds) {
            row[pred / 64] |= uint64_t(1) << (pred % 64);
            const uint64_t *closed = &bits[pred * *words];
            for (size_t w = 0; w < *words; ++w)
                row[w] |= closed[w];
        }
    }
    return bits;
}

void
TestIndexedQueriesMatchExhaustiveWitnesses()
{
    using D = RigExecBakedSlotDomain;
    const auto exhaustive = [](const std::vector<RigExecBakedStep> &steps,
                               const Reachability &reach) {
        std::vector<AccessWitness> witnesses;
        for (size_t i = 0; i < steps.size(); ++i)
            for (size_t r = 0; r < steps[i].reads.size(); ++r) {
                const auto &read = steps[i].reads[r];
                if (RigExecBakedIsSourceDomain(read.domain) || read.IsEmpty())
                    continue;
                bool found = false;
                for (size_t e = 0; e < i; ++e)
                    for (const auto &write : steps[e].writes)
                        found = found || write.Overlaps(read);
                if (!found)
                    witnesses.push_back({0, i, r, 0, 0});
            }
        for (size_t e = 0; e < steps.size(); ++e)
            for (size_t l = e + 1; l < steps.size(); ++l) {
                if (reach.Ordered(e, l))
                    continue;
                for (size_t a = 0; a < steps[e].writes.size(); ++a) {
                    for (size_t b = 0; b < steps[l].writes.size(); ++b)
                        if (steps[e].writes[a].Overlaps(steps[l].writes[b]))
                            witnesses.push_back({1, e, a, l, b});
                    for (size_t b = 0; b < steps[l].reads.size(); ++b)
                        if (steps[e].writes[a].Overlaps(steps[l].reads[b]))
                            witnesses.push_back({2, e, a, l, b});
                }
                for (size_t a = 0; a < steps[e].reads.size(); ++a)
                    for (size_t b = 0; b < steps[l].writes.size(); ++b)
                        if (!RigExecBakedIsVersionedDomain(
                                steps[l].writes[b].domain) &&
                            steps[e].reads[a].Overlaps(steps[l].writes[b]))
                            witnesses.push_back({3, e, a, l, b});
            }
        std::sort(witnesses.begin(), witnesses.end());
        return witnesses;
    };
    std::array<bool, 4> witnessed{};
    for (unsigned variant = 0; variant < 9; ++variant) {
        std::vector<RigExecBakedStep> steps(5);
        steps[0].writes = {RigExecBakedRange(D::ChainDirty, 0, 3),
                           RigExecBakedOne(D::ChainDirty, 1)};
        steps[1].reads = {RigExecBakedRange(D::ChainDirty, 0, 2),
                          RigExecBakedOne(D::ChainDirty, 7)};
        steps[1].writes = {RigExecBakedOne(D::PoseFin, 0)};
        steps[2].reads = {RigExecBakedOne(D::PoseFin, 0)};
        steps[2].writes = {RigExecBakedRange(D::ChainDirty, 2, 4)};
        steps[3].reads = {RigExecBakedRange(D::ChainDirty, 2, 4),
                          RigExecBakedRange(D::ChainDirty, 1, 1)};
        steps[3].writes = {RigExecBakedOne(D::PoseFin, 0)};
        steps[4].reads = {RigExecBakedOne(D::ChainDirty, 9),
                          RigExecBakedOne(D::SpaceLeaf, 7),
                          RigExecBakedRange(D::WeightPacket, 0, 0)};
        steps[4].writes = {RigExecBakedOne(D::ChainDirty, 7),
                           RigExecBakedRange(D::ChainDirty, 1, 1)};
        if (variant == 8) {
            const uint32_t limit = std::numeric_limits<uint32_t>::max();
            steps[0].writes.push_back(
                RigExecBakedRange(D::WeightPacket, 0, limit));
            steps[1].reads.push_back(
                RigExecBakedRange(D::WeightPacket, limit - 2, limit));
            steps[2].reads.push_back(
                RigExecBakedRange(D::WeightPacket, 0, limit));
            steps[3].writes.push_back(
                RigExecBakedRange(D::WeightPacket, limit - 1, limit));
            steps[4].reads.push_back(
                RigExecBakedRange(D::WeightPacket, limit, 1));
        }
        for (size_t i = 1; i < 4; ++i)
            if (!(variant & (1u << (i - 1))))
                steps[i].preds = {int(i - 1)};
        const Reachability reach(steps);
        const auto expected = exhaustive(steps, reach);
        std::vector<AccessWitness> actual;
        IndexedAccessViolations(
            steps, reach, [&](const AccessWitness &w) { actual.push_back(w); });
        std::sort(actual.begin(), actual.end());
        CHECK(actual == expected);
        for (const auto &w : actual)
            witnessed[w[0]] = true;
    }
    for (bool seen : witnessed)
        CHECK(seen);

    // Independently reproduce the former closure scan on a small producer
    // graph, including removed and unrelated added reads and a duplicate route.
    for (unsigned variant = 0; variant < 4; ++variant) {
        const size_t count = 70, words = (count + 63) / 64;
        std::vector<std::vector<RigExecBakedSlotRange>> reads(count),
            writes(count);
        for (size_t i = 0; i < count; ++i) {
            writes[i] = {RigExecBakedOne(D::PoseFin, int(i))};
            if (i > 0)
                reads[i] = {RigExecBakedOne(D::PoseFin, int(i - 1))};
        }
        if (variant == 1)
            reads[35].clear();
        if (variant == 2)
            reads[35].push_back(RigExecBakedOne(D::PoseFin, 7));
        if (variant == 3)
            reads[35].push_back(reads[35].front());
        std::vector<uint64_t> old(count * words, 0);
        for (size_t l = 0; l < count; ++l)
            for (size_t e = 0; e < l; ++e)
                for (const auto &read : reads[l])
                    for (const auto &write : writes[e])
                        if (read.Overlaps(write))
                            old[l * words + e / 64] |= uint64_t(1) << (e % 64);
        for (size_t l = 0; l < count; ++l)
            for (size_t e = 0; e < l; ++e)
                if ((old[l * words + e / 64] >> (e % 64)) & uint64_t(1))
                    for (size_t w = 0; w < words; ++w)
                        old[l * words + w] |= old[e * words + w];
        size_t actualWords = 0;
        const auto actual = ConflictClosure(reads, writes, &actualWords);
        CHECK(actualWords == words && actual == old);
        std::vector<uint64_t> changed = actual;
        changed[69 * words] ^= uint64_t(1)
                               << 7; // missing or spurious reachability
        changed[69 * words + 1] ^= uint64_t(1) << 1;
        size_t scalar = 0, packed = 0;
        for (size_t l = 0; l < count; ++l) {
            for (size_t e = 0; e < l; ++e)
                scalar += ((actual[l * words + e / 64] ^
                            changed[l * words + e / 64]) >>
                           (e % 64)) &
                          uint64_t(1);
            for (size_t w = 0; w < (l + 63) / 64; ++w) {
                uint64_t difference =
                    actual[l * words + w] ^ changed[l * words + w];
                if (w == l / 64 && l % 64)
                    difference &= (uint64_t(1) << (l % 64)) - 1;
                packed += _RigExecPopcount64(difference);
            }
        }
        CHECK(scalar == 2 && packed == scalar);
    }

    {
        const uint32_t limit = std::numeric_limits<uint32_t>::max();
        std::vector<std::vector<RigExecBakedSlotRange>> reads(3), writes(3);
        writes[0] = {RigExecBakedRange(D::ChainDirty, 0, limit)};
        writes[1] = {RigExecBakedOne(D::PoseFin, 0)};
        reads[1] = {RigExecBakedRange(D::ChainDirty, 0, limit)};
        reads[2] = {RigExecBakedRange(D::ChainDirty, limit - 2, limit),
                    RigExecBakedOne(D::PoseFin, 0)};
        size_t words = 0;
        const auto closure = ConflictClosure(reads, writes, &words);
        CHECK(words == 1 && closure == std::vector<uint64_t>({0, 1, 3}));
    }

    RigExecBakedClustering graph;
    graph.clusters.resize(4);
    graph.clusters[0].succs = {1};
    graph.clusters[1].preds = {0};
    graph.clusters[1].succs = {2};
    graph.clusters[2].preds = {1};
    std::vector<RigExecBakedClusterSet> cones(4);
    for (auto &cone : cones)
        cone.Resize(4);
    for (int c = 0; c < 4; ++c)
        cones[size_t(c)].Set(c);
    cones[0].Set(1);
    cones[0].Set(2);
    cones[1].Set(2);
    const auto oldClosed = [&](const auto &candidate) {
        bool ok = true;
        for (int c = 0; c < 4; ++c) {
            ok = ok && candidate[size_t(c)].Test(c);
            for (int next : graph.clusters[size_t(c)].succs)
                ok = ok && candidate[size_t(c)].Test(next);
            for (int d = 0; d < 4; ++d)
                if (candidate[size_t(c)].Test(d))
                    for (int e = 0; e < 4; ++e)
                        if (candidate[size_t(d)].Test(e))
                            ok = ok && candidate[size_t(c)].Test(e);
        }
        return ok;
    };
    const auto exact = [&](const auto &candidate) {
        size_t edges = 0, checks = 0;
        return ConeRecurrenceViolations(graph, candidate, &edges, &checks) == 0;
    };
    CHECK(oldClosed(cones) && exact(cones));
    auto missing = cones;
    missing[0].words[0] &= ~(uint64_t(1) << 2);
    CHECK(!oldClosed(missing) && !exact(missing));
    auto extra = cones;
    extra[0].Set(3);
    CHECK(oldClosed(extra) &&
          !exact(extra)); // exactness strengthens the old superset check
    auto tail = cones;
    tail[0].words[0] |= uint64_t(1) << 63;
    CHECK(!exact(tail));
    auto unrelatedMissing = extra;
    unrelatedMissing[3].words[0] = 0;
    CHECK(!oldClosed(unrelatedMissing) && !exact(unrelatedMissing));
}

/// The transitive closure of the program's `preds` equals the closure of the
/// conflict relation over the current declarations.
void
TestThePointVersionsKeepTheOrder(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    const size_t count = B.steps.size();
    const Reachability actual(B.steps);
    std::vector<std::vector<RigExecBakedSlotRange>> reads(count), writes(count);
    for (size_t index = 0; index < count; ++index) {
        reads[index] = B.steps[index].reads;
        writes[index] = B.steps[index].writes;
    }
    const auto compare = [&](const char *what) {
        size_t words = 0;
        const std::vector<uint64_t> bits =
            ConflictClosure(reads, writes, &words);
        size_t differ = 0, reported = 0;
        CHECK(words == actual.WordCount());
        for (size_t later = 0; later < count; ++later) {
            const uint64_t *row = actual.Row(later);
            for (size_t w = 0; w < (later + 63) / 64; ++w) {
                uint64_t difference = bits[later * words + w] ^ row[w];
                if (w == later / 64 && later % 64)
                    difference &= (uint64_t(1) << (later % 64)) - 1;
                if (!difference)
                    continue;
                if (reported < 5)
                    for (unsigned bit = 0; bit < 64 && reported < 5; ++bit) {
                        if (!(difference & (uint64_t(1) << bit)))
                            continue;
                        const size_t earlier = w * 64 + bit;
                        const bool expected =
                            (bits[later * words + w] >> bit) & uint64_t(1);
                        std::printf("FAIL %s (%s): step %zu (%s) -> step %zu "
                                    "(%s) is %s\n",
                                    name, what, earlier,
                                    B.steps[earlier].label.c_str(), later,
                                    B.steps[later].label.c_str(),
                                    expected ? "missing" : "new");
                        ++reported;
                    }
                differ += _RigExecPopcount64(difference);
            }
        }
        CHECK(differ == 0);
    };
    compare("current declarations");
    size_t edges = 0;
    for (const RigExecBakedStep &step : B.steps) {
        edges += step.preds.size();
    }
    std::printf("  %s: %zu steps, %zu edges\n", name, count, edges);
}

/// Whether two point arrays hold the same bytes.
template <class A, class B>
bool
SameBits(const A &a, const B &b)
{
    return a.size() == b.size() &&
           (a.size() == 0 ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(GfVec3f)) == 0);
}

/// Whether the step of \p kind for \p object ran in the program's last run.
bool
RanLast(const RigExecBakedProgramImpl &B, RigExecBakedStepKind kind, int object)
{
    for (size_t c = 0; c < B.opGraph->ops.size(); ++c) {
        const RigExecBakedStep &step = B.steps[B.opGraph->ops[c].originalIndex];
        if (step.kind == kind && step.object == object) {
            return c < B.opExecution.ran.size() && B.opExecution.ran[c];
        }
    }
    return false;
}

/// The verifier compares a revision's done version and its chain's result
/// and base versions like every other value.
void
TestTheVerifierComparesTheVersions()
{
    RigExecBakedProgramImpl B;
    B.chains.resize(1);
    B.chains[0].revisions.resize(1);
    RigExecBakedProgramImpl::GeomRevision &revision = B.chains[0].revisions[0];
    revision.output = {GfVec3f(1, 2, 3)};
    RigExecBakedRunShadow cone;
    cone.Capture(B);
    std::vector<std::string> differences;
    CHECK(cone.Compare(B, &differences) == 0);
    ++revision.doneVersion;
    CHECK(cone.Compare(B, &differences) != 0);
    --revision.doneVersion;
    ++B.chains[0].resultVersion;
    CHECK(cone.Compare(B, &differences) != 0);
    --B.chains[0].resultVersion;
    ++B.chains[0].baseVersion;
    CHECK(cone.Compare(B, &differences) != 0);
    --B.chains[0].baseVersion;
    CHECK(cone.Compare(B, &differences) == 0);
}

/// The shadow puts back the chain input's content version and the base it
/// last published, as it does the other versions, so the forced pass
/// decides that version from where the cone run started.
void
TestTheVerifierRestoresTheChainInputVersion()
{
    RigExecBakedProgramImpl B;
    B.chains.resize(1);
    RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    const VtVec3fArray published{GfVec3f(1, 2, 3)};
    chain.sampledBase = published;
    chain.publishedInput = published;
    chain.inputVersion = 4;
    RigExecBakedRunShadow before;
    before.Capture(B);
    // What a publication of a moved base does.
    chain.sampledBase = VtVec3fArray{GfVec3f(4, 5, 6)};
    chain.publishedInput = chain.sampledBase;
    ++chain.inputVersion;
    before.Restore(&B);
    CHECK(chain.inputVersion == 4);
    CHECK(chain.publishedInput == published);
}

/// An edit that leaves a revision's points byte for byte where they were
/// keeps their content version, so nothing that reads them runs again: M0
/// has a zero weight, so its driver moves its transform and never its points.
void
TestUnmovedPointsKeepTheirVersion()
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram built = BuildStage(MakeAnimatedChainStage(0.0f, false));
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    CHECK(B.chains.size() == 1 && B.chains[0].revisions.size() == 3);
    if (B.chains.size() != 1 || B.chains[0].revisions.size() != 3) {
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    // The chain places the three movers itself, so M0 is found by its path.
    int m0 = -1;
    for (size_t o = 0; o < B.revisionIndex.size(); ++o) {
        const auto &[c, r] = B.revisionIndex[o];
        if (c == 0 && chain.revisions[size_t(r)].moverPath ==
                          SdfPath("/Asset/Rig/Movers/M0")) {
            m0 = int(o);
        }
    }
    CHECK(m0 >= 0);
    if (m0 < 0) {
        return;
    }
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    const uint64_t points = chain.resultVersion;
    const VtVec3fArray result = chain.result;
    CHECK(built.program->Run(UsdTimeCode(2.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    // The transform moved, so M0's MoverTransform node ran, and its points
    // did not.
    bool folded = false;
    for (size_t c = 0; c < B.opGraph->ops.size(); ++c) {
        const RigExecBakedStep &step = B.steps[B.opGraph->ops[c].originalIndex];
        if (step.kind == RigExecBakedStepKind::OpNode &&
            RigExecBakedRevisionOfOpStep(B, step) == m0) {
            folded = c < B.opExecution.ran.size() && B.opExecution.ran[c];
        }
    }
    CHECK(folded);
    CHECK(chain.resultVersion == points && SameBits(chain.result, result));
    CHECK(B.chainVersionMismatches == 0);
}

/// The lines of \p diagnostics that report a failed mover, in order.
std::vector<std::string>
MoverFailedLines(const std::vector<std::string> &diagnostics)
{
    std::vector<std::string> lines;
    for (const std::string &line : diagnostics) {
        if (line.rfind("MoverFailed ", 0) == 0) {
            lines.push_back(line);
        }
    }
    return lines;
}

/// Whether the first of \p lines is the error of the mover \p prefix
/// ("path: ") that stopped the frame, holding \p why.
bool
StoppedAt(const std::vector<std::string> &lines, const char *prefix,
          const char *why)
{
    return !lines.empty() && lines[0].rfind(prefix, 0) == 0 &&
           lines[0].find(why) != std::string::npos;
}

/// Whether some line of \p lines names the mover \p prefix ("path:").
bool
NamesMover(const std::vector<std::string> &lines, const char *prefix)
{
    for (const std::string &line : lines) {
        if (line.find(prefix) != std::string::npos) {
            return true;
        }
    }
    return false;
}

/// The epilogue's held set names exactly the steps holding diagnostics or
/// lines, once each and in step order (a publication has tidied it).
bool
HeldStepsAreExact(const RigExecBakedProgramImpl &B)
{
    const RigExecHeldSteps &held = B.epilogue.held;
    if (held.holding.size() != B.steps.size()) {
        return false;
    }
    std::vector<uint32_t> holding;
    for (uint32_t i = 0; i < B.steps.size(); ++i) {
        const bool holds =
            !B.steps[i].diagnostics.empty() || !B.steps[i].lines.empty();
        if ((held.holding[i] != 0) != holds) {
            return false;
        }
        if (holds) {
            holding.push_back(i);
        }
    }
    return held.ascending && held.held == holding;
}

/// MakeAnimatedChainStage's three matrix movers over \p points points, which
/// the default group target (1024) cuts into ceil(points / 1024) vertex
/// groups, so every revision is range-pipelined. M0 rides a driver that moves at frames
/// 1-3, M1 and M2 one that stands still; \p failMiddle gives M1 an
/// out-of-range weight at frame 2 only. With \p moveOnlyRangeZero M0 is
/// weighted by a sparse static weight naming points [0, 100) only, so frames
/// 1-3 differ only there: a base move would rerun every range, which reads
/// ChainBase. The points are time samples at frames 1-3 holding one array,
/// and a default value too unless \p samplesOnly, which leaves Build's count
/// to the earliest sample.
UsdStageRefPtr
MakeRangeChainStage(size_t points, bool moveOnlyRangeZero, bool failMiddle,
                    bool samplesOnly = false)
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
    VtVec3fArray base(points);
    for (size_t i = 0; i < points; ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    UsdAttribute authored = shape.GetAttribute(TfToken("points"));
    if (!samplesOnly) {
        authored.Set(base);
    }
    for (int frame = 1; frame <= 3; ++frame) {
        authored.Set(base, UsdTimeCode(frame));
    }
    UsdPrim weight;
    if (moveOnlyRangeZero) {
        VtIntArray named(100);
        for (int i = 0; i < 100; ++i) {
            named[size_t(i)] = i;
        }
        weight = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/RangeZero"),
                                   TfToken("RigExecStaticWeight"));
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
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    for (int i = 0; i < 3; ++i) {
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers/M" + std::to_string(i)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({i == 0 ? moving.GetPath() : still.GetPath()});
        UsdAttribute scalar =
            mover.GetAttribute(TfToken("inputs:defaultWeight"));
        if (i == 0 && weight) {
            mover.CreateRelationship(TfToken("rigExec:weightObject"), false)
                .SetTargets({weight.GetPath()});
        } else if (i == 1 && failMiddle) {
            scalar.Set(1.0f, UsdTimeCode(1.0));
            scalar.Set(2.0f, UsdTimeCode(2.0));
            scalar.Set(1.0f, UsdTimeCode(3.0));
        } else {
            scalar.Set(1.0f);
        }
    }
    return stage;
}

/// Whether \p ranges declare slot \p slot of \p domain.
bool
DeclaresSlot(const std::vector<RigExecBakedSlotRange> &ranges,
             RigExecBakedSlotDomain domain, int slot)
{
    for (const RigExecBakedSlotRange &range : ranges) {
        if (range.domain == domain && slot >= 0 &&
            range.begin <= uint32_t(slot) && uint32_t(slot) < range.end) {
            return true;
        }
    }
    return false;
}

/// How many slots of \p domain \p ranges declare.
size_t
DeclaredSlots(const std::vector<RigExecBakedSlotRange> &ranges,
              RigExecBakedSlotDomain domain)
{
    size_t count = 0;
    for (const RigExecBakedSlotRange &range : ranges) {
        if (range.domain == domain && range.end > range.begin) {
            count += size_t(range.end - range.begin);
        }
    }
    return count;
}

/// Whether the op step of \p kind that revision \p object names ran last
/// run: its head (\p part -1), or the range step storing its group \p part.
bool
RanLastPart(const RigExecBakedProgramImpl &B, RigExecBakedStepKind kind,
            int object, int part)
{
    const int slot = kind == RigExecBakedStepKind::OpChainRange
                         ? RigExecBakedGroupSlot(B, object, size_t(part))
                         : -1;
    for (size_t c = 0; c < B.opGraph->ops.size(); ++c) {
        const RigExecBakedStep &original =
            B.steps[B.opGraph->ops[c].originalIndex];
        if (original.kind != kind)
            continue;
        int group = -1;
        bool match =
            RigExecBakedRevisionOfOpStep(B, original, &group) == object &&
            group == part;
        if (kind == RigExecBakedStepKind::OpChainHead) {
            std::vector<int> members;
            RigExecBakedOpStepRevisions(B, original, &members);
            match = std::find(members.begin(), members.end(), object) !=
                    members.end();
        }
        if (slot >= 0)
            match = match ||
                    DeclaresSlot(original.writes,
                                 RigExecBakedSlotDomain::RevisionOut, slot);
        if (match && c < B.opExecution.ran.size() && B.opExecution.ran[c])
            return true;
    }
    return false;
}

/// The op value of \p domain slot \p slot, or null.
const RigExecOpValueState *
OpValueAt(const RigExecBakedProgramImpl &B, RigExecBakedSlotDomain domain,
          int slot)
{
    for (const RigExecOpValueState &value : B.opAdapter.values) {
        if (value.domain == uint32_t(domain) && int(value.slot) == slot) {
            return &value;
        }
    }
    return nullptr;
}

/// The chain position of the revision of mover \p path in \p B's only
/// chain, or -1: the chain orders its movers itself, so they are found by
/// path.
int
RangeChainPosition(const RigExecBakedProgramImpl &B, const char *path)
{
    if (B.chains.size() != 1) {
        return -1;
    }
    for (size_t r = 0; r < B.chains[0].revisions.size(); ++r) {
        if (B.chains[0].revisions[r].moverPath == SdfPath(path)) {
            return int(r);
        }
    }
    return -1;
}

/// The range chain's layout: three full-strength Matrix revisions, each
/// Range over the chain's G vertex groups (10 at the default group target of
/// 1024, bounds RigExecPointRangeBound(10000, 10, g)), with two owned
/// buffers per group and nothing published yet; one group step per group
/// reading group g of its predecessor's slot (ChainBase for the first) and
/// no version, and a join reading its own groups and, as a fuse does, the
/// version entering the revision, writing no RevisionOut.
void
TestARangeChainIsCutIntoRanges(const BuiltProgram &built, const char *name)
{
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    using D = RigExecBakedSlotDomain;
    using K = RigExecBakedStepKind;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    CHECK(B.groupVertexTarget == 1024 && B.groupCap == 32 && B.groupGates);
    CHECK(B.roleMode == RigExecBakedRoleMode::Live);
    CHECK(B.exportPinnedPaths.empty());
    CHECK(B.chains.size() == 1 && B.chains[0].revisions.size() == 3);
    if (B.chains.size() != 1 || B.chains[0].revisions.size() != 3) {
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    const size_t points = 10000;
    const size_t groups =
        RigExecPointRangeCount(points, B.groupVertexTarget, B.groupCap);
    CHECK(groups == 10);
    CHECK(chain.groupPointCount == points);
    CHECK(chain.groupBounds.size() == groups + 1);
    CHECK(chain.baseGroups.size() == groups);
    if (chain.groupBounds.size() != groups + 1) {
        return;
    }
    for (size_t g = 0; g <= groups; ++g) {
        CHECK(chain.groupBounds[g] ==
              int(RigExecPointRangeBound(points, groups, g)));
    }
    const int first = B.chainRevisionBegin[0];
    CHECK(B.chunkRevision.size() == size_t(B.chainChunkEnd[0]));
    for (size_t r = 0; r < chain.revisions.size(); ++r) {
        const RigExecBakedProgramImpl::GeomRevision &revision =
            chain.revisions[r];
        const int id = first + int(r);
        CHECK(revision.op == RigExecRevisionOp::Matrix);
        CHECK(!revision.chunked);
        // A Matrix revision's role rests on nothing a run can flip; its
        // blend arm pins rigExec:weightBlend, so an authored edit rebuilds.
        CHECK(revision.pins.size() == 1);
        CHECK(revision.chunks.size() == groups &&
              revision.groups.size() == groups &&
              revision.groupIds.size() == groups &&
              revision.groupWritten.size() == groups &&
              revision.enteringWriter.size() == groups);
        CHECK(B.revisionChunkCount[size_t(id)] == int(groups));
        if (revision.chunks.size() != groups ||
            revision.groups.size() != groups ||
            revision.groupWritten.size() != groups ||
            revision.enteringWriter.size() != groups ||
            B.revisionChunkCount[size_t(id)] != int(groups)) {
            continue;
        }
        const int base = B.revisionChunkBase[size_t(id)];
        for (size_t g = 0; g < groups; ++g) {
            const auto &chunk = revision.chunks[g];
            CHECK(chunk.begin == chain.groupBounds[g] &&
                  chunk.end == chain.groupBounds[g + 1]);
            CHECK(chunk.key.empty());
            CHECK(size_t(base) + g < B.chunkRevision.size() &&
                  B.chunkRevision[size_t(base) + g] == id);
            CHECK(revision.groupWritten[g] == 1);
            CHECK(revision.enteringWriter[g] == int(r) - 1);
            CHECK(RigExecBakedGroupSlot(B, id, g) == base + int(g));
            const RigExecGroupState<GfVec3f> &state = revision.groups[g];
            const size_t size = size_t(chunk.end - chunk.begin);
            CHECK(state.own[0] && state.own[1] && state.own[0] != state.own[1]);
            CHECK(state.own[0] && state.own[0]->size() == size &&
                  state.own[1] && state.own[1]->size() == size);
            CHECK(!state.published.owner && state.published.data == nullptr &&
                  state.version == 0 && state.ownPublished == -1);
            CHECK(revision.groupIds[g] == RigExecGroupSource());
        }
        const int previous = r > 0 ? B.revisionChunkBase[size_t(id) - 1] : -1;
        size_t steps = 0, heads = 0, joins = 0;
        for (size_t index = 0; index < B.steps.size(); ++index) {
            const RigExecBakedStep &step = B.steps[index];
            int part = -1;
            const int named = RigExecBakedRevisionOfOpStep(B, step, &part);
            if (step.kind == K::OpChainTail) {
                // The chain's tail joins every revision of it.
                if (int(index) != B.revisionFuseStep[size_t(id)])
                    continue;
                ++joins;
                for (int g = 0; g < int(groups); ++g) {
                    CHECK(DeclaresSlot(step.reads, D::RevisionOut, base + g));
                }
                CHECK(DeclaredSlots(step.reads, D::RevisionDone) == 0 &&
                      DeclaredSlots(step.reads, D::ChainDirty) == 0);
                CHECK(DeclaresSlot(step.writes, D::RevisionDone, id) &&
                      DeclaresSlot(step.writes, D::ChainDirty, id));
                CHECK(DeclaredSlots(step.writes, D::RevisionOut) == 0);
                continue;
            }
            if (named != id) {
                continue;
            }
            if (step.kind == K::OpChainHead) {
                ++heads;
                CHECK(DeclaresSlot(step.writes, D::RevisionPacket, id));
            } else if (step.kind == K::OpChainRange) {
                ++steps;
                CHECK(DeclaresSlot(step.writes, D::RevisionOut, base + part));
                CHECK(DeclaredSlots(step.writes, D::RevisionOut) == 1);
                CHECK(DeclaresSlot(step.reads, D::ChainBase, 0) == (r == 0));
                CHECK(DeclaredSlots(step.reads, D::RevisionOut) ==
                      (r > 0 ? 1u : 0u));
                CHECK(DeclaredSlots(step.reads, D::RevisionDone) == 0 &&
                      DeclaredSlots(step.reads, D::ChainDirty) == 0);
                if (r > 0) {
                    CHECK(DeclaresSlot(step.reads, D::RevisionOut,
                                       previous + part));
                }
            }
        }
        CHECK(steps == groups && heads == 1 && joins == 1);
    }
    std::printf("  %s: 3 revisions of %zu groups each\n", name, groups);
}

/// The validator holds a range chain to its reads by name: a group step
/// without its group, a group step waiting for a point version, a group step
/// reading RevisionDone instead of its group slot, a join without the
/// version entering it, and a join missing one of its groups. Each case
/// restores what it broke.
void
TestTheValidatorRejectsABrokenRangeChain()
{
    BuiltProgram built = BuildStage(MakeRangeChainStage(10000, false, false));
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    using D = RigExecBakedSlotDomain;
    using K = RigExecBakedStepKind;
    // The program is this test's own, so it may be edited in place.
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    CHECK(B.chains.size() == 1 && B.chains[0].revisions.size() == 3 &&
          B.chains[0].groupBounds.size() == 11);
    if (B.chains.size() != 1 || B.chains[0].revisions.size() != 3 ||
        B.chains[0].groupBounds.size() != 11) {
        return;
    }
    // The chain's second revision, its group 1 step and its join.
    const int id = B.chainRevisionBegin[0] + 1;
    int group = -1;
    for (size_t index = 0; index < B.steps.size(); ++index) {
        int part = -1;
        if (B.steps[index].kind == K::OpChainRange &&
            RigExecBakedRevisionOfOpStep(B, B.steps[index], &part) == id &&
            part == 1) {
            group = int(index);
        }
    }
    const int join = B.revisionFuseStep[size_t(id)];
    CHECK(group >= 0 && join >= 0);
    if (group < 0 || join < 0) {
        return;
    }
    const auto passes = [&](const char *what) {
        std::string restored;
        if (!RigExecBakedValidateStepGraph(B, &restored)) {
            ++failures;
            std::printf("FAIL %s: rejected after the restore: %s\n", what,
                        restored.c_str());
        }
    };
    std::string error;
    CHECK(RigExecBakedValidateStepGraph(B, &error));
    const RigExecBakedSlotRange entering = RigExecBakedOne(
        D::RevisionOut, B.revisionChunkBase[size_t(id) - 1] + 1);
    // Adds a read of point version 1 with its producer's edge, so only the
    // group rules can object; returns false when the predecessor's join is
    // not before the group step in program order.
    const auto addVersionRead = [&](RigExecBakedStep *reader) {
        const int producer = B.revisionFuseStep[size_t(id) - 1];
        if (producer < 0 || producer > group) {
            return false;
        }
        std::vector<int> &succs = B.steps[size_t(producer)].succs;
        reader->reads.push_back(RigExecBakedOne(D::RevisionDone, id - 1));
        reader->reads.push_back(RigExecBakedOne(D::ChainDirty, id - 1));
        if (!std::binary_search(reader->preds.begin(), reader->preds.end(),
                                producer)) {
            reader->preds.insert(std::lower_bound(reader->preds.begin(),
                                                  reader->preds.end(),
                                                  producer),
                                 producer);
            succs.insert(std::lower_bound(succs.begin(), succs.end(), group),
                         group);
        }
        return true;
    };
    {
        RigExecBakedStep &reader = B.steps[size_t(group)];
        const std::vector<RigExecBakedSlotRange> reads = reader.reads;
        reader.reads.erase(
            std::remove(reader.reads.begin(), reader.reads.end(), entering),
            reader.reads.end());
        CHECK(reader.reads.size() + 1 == reads.size());
        ExpectRejected(B, "a group step without its group",
                       {"(" + reader.label + ")",
                        "reads group 1 of point version 1 of chain 0 without "
                        "declaring its writer's slot"});
        reader.reads = reads;
        passes("a group step without its group");
    }
    for (const bool replaced : {false, true}) {
        // The version read beside the group read, then in place of it.
        const char *what = replaced
                               ? "a group step reading RevisionDone instead "
                                 "of its group"
                               : "a group step waiting for a point version";
        RigExecBakedStep &reader = B.steps[size_t(group)];
        const std::vector<RigExecBakedSlotRange> reads = reader.reads;
        const std::vector<int> preds = reader.preds;
        const int producer = B.revisionFuseStep[size_t(id) - 1];
        const std::vector<int> producerSuccs =
            producer >= 0 ? B.steps[size_t(producer)].succs
                          : std::vector<int>();
        if (replaced) {
            reader.reads.erase(
                std::remove(reader.reads.begin(), reader.reads.end(), entering),
                reader.reads.end());
        }
        if (!addVersionRead(&reader)) {
            std::printf("  %s: skipped, the predecessor's join is ordered "
                        "after it\n",
                        what);
            reader.reads = reads;
            continue;
        }
        ExpectRejected(
            B, what,
            {"(" + reader.label + ")",
             replaced ? std::string("reads group 1 of point version 1 of "
                                    "chain 0 without declaring its writer's "
                                    "slot")
                      : std::string("reads point version 1 of chain 0, which "
                                    "a group step must not wait for")});
        reader.reads = reads;
        reader.preds = preds;
        B.steps[size_t(producer)].succs = producerSuccs;
        passes(what);
    }
    {
        // Summary operations have no dependency on the preceding summary.
        RigExecBakedStep &reader = B.steps[size_t(join)];
        const std::vector<RigExecBakedSlotRange> reads = reader.reads;
        std::vector<RigExecBakedSlotRange> kept;
        for (const RigExecBakedSlotRange &read : reader.reads) {
            if (read.domain != D::RevisionDone) {
                kept.push_back(read);
            }
        }
        CHECK(kept.size() == reads.size());
        reader.reads = kept;
        passes("a join without the version entering it");
    }
    {
        RigExecBakedStep &reader = B.steps[size_t(join)];
        const std::vector<RigExecBakedSlotRange> reads = reader.reads;
        const int base = B.revisionChunkBase[size_t(id)];
        for (RigExecBakedSlotRange &read : reader.reads) {
            if (read.domain == D::RevisionOut && read.begin == uint32_t(base)) {
                read.end = uint32_t(base + 9);
            }
        }
        ExpectRejected(
            B, "a join missing one of its groups",
            {"(" + reader.label + ")", "joins revision " + std::to_string(id) +
                                           " without declaring RevisionOut[" +
                                           std::to_string(base + 9) + "]"});
        reader.reads = reads;
        passes("a join missing one of its groups");
    }
}

/// 10,000 points under a static base (G = 10 groups of 1,000) and three
/// matrix movers authored Last, Middle, Gated, so the chain runs Gated,
/// Middle, Last (mover discovery runs siblings bottom to top). Gated rides a
/// control that moves at frames 1-3 and is weighted by a static sparse
/// weight naming points [0, 100) with a zero default, so it writes group 0
/// alone; Middle and Last ride one that stands still at full strength.
UsdStageRefPtr
MakeGatedChainStage()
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
    VtVec3fArray base(10000);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    stage->DefinePrim(target.GetPrimPath(), TfToken("Points"))
        .GetAttribute(TfToken("points"))
        .Set(base);
    VtIntArray named(100);
    for (int i = 0; i < 100; ++i) {
        named[size_t(i)] = i;
    }
    const UsdPrim weight =
        stage->DefinePrim(SdfPath("/Asset/Rig/Weights/GroupZero"),
                          TfToken("RigExecStaticWeight"));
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
    for (const char *name : {"Last", "Middle", "Gated"}) {
        const bool gated = std::string(name) == "Gated";
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({gated ? moving.GetPath() : still.GetPath()});
        if (gated) {
            mover.CreateRelationship(TfToken("rigExec:weightObject"), false)
                .SetTargets({weight.GetPath()});
        } else {
            mover.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        }
    }
    return stage;
}

/// The content versions of every group of every revision of \p B's only
/// chain, revision by revision.
std::vector<std::vector<uint64_t>>
GroupVersions(const RigExecBakedProgramImpl &B)
{
    std::vector<std::vector<uint64_t>> versions;
    for (const auto &revision : B.chains[0].revisions) {
        versions.emplace_back();
        for (const auto &group : revision.groups) {
            versions.back().push_back(group.version);
        }
    }
    return versions;
}

/// Group cutoff: the gated mover writes group 0 alone (no step for groups
/// 1-9, which alias the entering groups by reference), so between frames 1
/// and 2 only the group-0 step of every revision runs, every join runs, and
/// only group 0's content version and RevisionOut value move in each
/// revision.
void
TestARangeChainCutsOffUnmovedRanges()
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram built = BuildStage(MakeGatedChainStage());
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    using D = RigExecBakedSlotDomain;
    using K = RigExecBakedStepKind;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    CHECK(B.chains.size() == 1 && B.chains[0].revisions.size() == 3);
    if (B.chains.size() != 1 || B.chains[0].revisions.size() != 3) {
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    const int gated = RangeChainPosition(B, "/Asset/Rig/Movers/Gated");
    CHECK(gated == 0 &&
          RangeChainPosition(B, "/Asset/Rig/Movers/Middle") == 1 &&
          RangeChainPosition(B, "/Asset/Rig/Movers/Last") == 2);
    constexpr size_t groups = 10;
    CHECK(chain.groupBounds.size() == groups + 1);
    if (gated != 0 || chain.groupBounds.size() != groups + 1) {
        return;
    }
    const int first = B.chainRevisionBegin[0];
    for (size_t r = 0; r < 3; ++r) {
        const auto &revision = chain.revisions[r];
        CHECK(revision.groups.size() == groups &&
              revision.groupWritten.size() == groups);
        if (revision.groupWritten.size() != groups) {
            return;
        }
        for (size_t g = 0; g < groups; ++g) {
            CHECK((revision.groupWritten[g] != 0) == (r != 0 || g == 0));
        }
        // A group the gated revision aliases has no step.
        size_t steps = 0;
        for (const RigExecBakedStep &step : B.steps) {
            if (step.kind == K::OpChainRange &&
                RigExecBakedRevisionOfOpStep(B, step) == first + int(r)) {
                ++steps;
            }
        }
        CHECK(steps == (r == 0 ? 1u : groups));
    }
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    // An aliased group is its entering group: the same points, not a copy.
    for (size_t g = 1; g < groups; ++g) {
        CHECK(RigExecBakedGroupAt(chain, 1, g).data ==
              RigExecBakedGroupAt(chain, 0, g).data);
    }
    std::vector<uint64_t> before(3 * groups, 0);
    for (size_t r = 0; r < 3; ++r) {
        for (size_t g = 0; g < groups; ++g) {
            const RigExecOpValueState *value =
                OpValueAt(B, D::RevisionOut,
                          B.revisionChunkBase[size_t(first) + r] + int(g));
            before[r * groups + g] = value ? value->revision : 0;
        }
    }
    const std::vector<std::vector<uint64_t>> versions = GroupVersions(B);
    const VtVec3fArray frameOne = chain.result;
    CHECK(built.program->Run(UsdTimeCode(2.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    // Only points [0, 100) moved.
    const VtVec3fArray &frameTwo = chain.result;
    CHECK(frameTwo.size() == frameOne.size() && frameTwo.size() == 10000);
    if (frameTwo.size() == 10000 && frameOne.size() == 10000) {
        CHECK(!SameBits(
            std::vector<GfVec3f>(frameOne.cbegin(), frameOne.cbegin() + 100),
            std::vector<GfVec3f>(frameTwo.cbegin(), frameTwo.cbegin() + 100)));
        CHECK(std::memcmp(frameOne.cdata() + 100, frameTwo.cdata() + 100,
                          9900 * sizeof(GfVec3f)) == 0);
    }
    const std::vector<std::vector<uint64_t>> after = GroupVersions(B);
    for (size_t r = 0; r < 3; ++r) {
        const int id = first + int(r);
        for (size_t g = 0; g < groups; ++g) {
            const bool ran = RanLastPart(B, K::OpChainRange, id, int(g));
            if (ran != (g == 0)) {
                ++failures;
                std::printf("FAIL group cutoff: revision %zu group %zu %s\n", r,
                            g, ran ? "ran" : "did not run");
            }
            if (!chain.revisions[r].groupWritten[g]) {
                continue;
            }
            const RigExecOpValueState *value = OpValueAt(
                B, D::RevisionOut, B.revisionChunkBase[size_t(id)] + int(g));
            CHECK(value != nullptr);
            const bool republished =
                value && value->revision != before[r * groups + g];
            CHECK(republished == (g == 0));
            CHECK((after[r][g] != versions[r][g]) == (g == 0));
        }
    }
    CHECK(RanLast(B, K::OpChainTail, 0));
    CHECK(B.chainVersionMismatches == 0);
}

/// Three matrix movers over 10,000 points authored Alpha, Middle, Zeta;
/// mover discovery runs siblings bottom to top, so the chain runs Zeta,
/// Middle, Alpha while their paths sort the other way.
/// Zeta's and Alpha's inputs:defaultWeight leave [0, 1] at frame 2, so both
/// joins emit a line there.
UsdStageRefPtr
MakeReversedLinesStage()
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
    const SdfPath target("/Asset/Shape.points");
    VtVec3fArray base(10000);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    stage->DefinePrim(target.GetPrimPath(), TfToken("Points"))
        .GetAttribute(TfToken("points"))
        .Set(base);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    for (const char *name : {"Alpha", "Middle", "Zeta"}) {
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({moving.GetPath()});
        UsdAttribute scalar =
            mover.GetAttribute(TfToken("inputs:defaultWeight"));
        if (std::string(name) == "Middle") {
            scalar.Set(1.0f);
        } else {
            scalar.Set(1.0f, UsdTimeCode(1.0));
            scalar.Set(2.0f, UsdTimeCode(2.0));
            scalar.Set(1.0f, UsdTimeCode(3.0));
        }
    }
    return stage;
}

/// Two movers whose chain order is the reverse of their paths' order both
/// take a default weight outside [0, 1] at frame 2: the ranged chain stops
/// the frame with one error, the lowest failed op node's, Alpha's, whatever
/// order the ranges ran in, and no line of Zeta's.
void
TestRangeJoinsKeepTheLineOrder()
{
    const BuiltProgram ranged = BuildStage(MakeReversedLinesStage());
    CHECK(ranged.program != nullptr);
    if (!ranged.program) {
        return;
    }
    const RigExecBakedProgramImpl &R =
        rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
    const int zeta = RangeChainPosition(R, "/Asset/Rig/Movers/Zeta");
    const int alpha = RangeChainPosition(R, "/Asset/Rig/Movers/Alpha");
    CHECK(zeta >= 0 && alpha > zeta);
    if (zeta < 0 || alpha <= zeta) {
        return;
    }
    CHECK(!R.chains[0].groupBounds.empty());
    const std::string zetaLine = "MoverFailed /Asset/Rig/Movers/Zeta: "
                                 "inputs:defaultWeight must be finite";
    const std::string alphaLine = "MoverFailed /Asset/Rig/Movers/Alpha: "
                                  "inputs:defaultWeight must be finite";
    const auto at = [](const std::vector<std::string> &lines,
                       const std::string &prefix) {
        for (size_t i = 0; i < lines.size(); ++i) {
            if (lines[i].rfind(prefix, 0) == 0) {
                return int(i);
            }
        }
        return -1;
    };
    for (const double frame : {1.0, 2.0, 3.0, 2.0}) {
        RigExecRigPose rangedPose;
        const bool rangedRan =
            ranged.program->Run(UsdTimeCode(frame), &rangedPose);
        if (frame == 2.0) {
            CHECK(!rangedRan && !rangedPose.valid);
            CHECK(StoppedAt(rangedPose.diagnostics, "/Asset/Rig/Movers/Alpha: ",
                            "MatrixDeform: a default weight is not finite or "
                            "outside [0, 1]"));
            CHECK(
                !NamesMover(rangedPose.diagnostics, "/Asset/Rig/Movers/Zeta"));
            continue;
        }
        CHECK(rangedRan);
        CHECK(at(rangedPose.diagnostics, zetaLine) < 0 &&
              at(rangedPose.diagnostics, alphaLine) < 0);
    }
}

/// 10,000 points (G = 10 groups of 1,000) under six revisions, authored in
/// reverse so the chain runs Gated, Linear, Blend, Middle, Dual, Last:
///  * Gated: a matrix mover on Moving (tx 1, 2, 3 at frames 1-3) weighted by
///    a static sparse weight naming points [0, 100) with a zero default;
///  * Linear, Dual: classicLinear and dualQuaternion skins over J0 and J3,
///    each point of group 3 ([3000, 4000)) bound to J3 alone, every other
///    point to J0 alone; J3's tx moves from frame 4 to frame 5;
///  * Blend: a target-space blend with one dense sample that differs from
///    the base in group 2 alone; its channel weight is 0.25, 0.5, 0.75 at
///    frames 1-3, 0.75 through frame 5 and 0.9 from frame 6;
///  * Middle: a matrix mover on Still whose inputs:defaultWeight leaves
///    [0, 1] at frame 2 alone (MoverFailed there);
///  * Last: a matrix mover on Still at full strength.
/// The base moves in group 0 alone from frame 7 to frame 8. Every animated
/// value has a sample at every integer frame 1-9, so no frame interpolates.
UsdStageRefPtr
MakeGroupChainStage()
{
    constexpr int kFrames = 9;
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto control = [&](const char *path) {
        return stage->DefinePrim(SdfPath(path), TfToken("RigExecControl"));
    };
    const UsdPrim moving = control("/Asset/Rig/Moving");
    const UsdPrim still = control("/Asset/Rig/Still");
    const UsdPrim j0 = control("/Asset/Rig/J0");
    const UsdPrim j3 = control("/Asset/Rig/J3");
    still.GetAttribute(TfToken("avars:ty")).Set(1.0);
    j0.GetAttribute(TfToken("avars:tx")).Set(0.5);
    for (int frame = 1; frame <= kFrames; ++frame) {
        moving.GetAttribute(TfToken("avars:tx"))
            .Set(double(std::min(frame, 3)), UsdTimeCode(frame));
        j3.GetAttribute(TfToken("avars:tx"))
            .Set(frame <= 4 ? 1.0 : 2.0, UsdTimeCode(frame));
    }
    const SdfPath target("/Asset/Shape.points");
    constexpr size_t kPoints = 10000;
    VtVec3fArray base(kPoints);
    for (size_t i = 0; i < kPoints; ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    VtVec3fArray moved = base;
    for (size_t i = 0; i < 1000; ++i) {
        moved[i][1] += 0.5f;
    }
    UsdAttribute points =
        stage->DefinePrim(target.GetPrimPath(), TfToken("Points"))
            .GetAttribute(TfToken("points"));
    points.Set(base);
    for (int frame = 1; frame <= kFrames; ++frame) {
        points.Set(frame < 8 ? base : moved, UsdTimeCode(frame));
    }
    // The gate's weight.
    VtIntArray named(100);
    for (int i = 0; i < 100; ++i) {
        named[size_t(i)] = i;
    }
    const UsdPrim weight =
        stage->DefinePrim(SdfPath("/Asset/Rig/Weights/GroupZero"),
                          TfToken("RigExecStaticWeight"));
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
    // The blend's channel and its dense sample.
    VtVec3fArray shape = base;
    for (size_t i = 2000; i < 3000; ++i) {
        shape[i][2] += 1.0f;
    }
    stage->DefinePrim(SdfPath("/Asset/Targets/Raise"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(shape);
    const UsdPrim input = stage->DefinePrim(
        SdfPath("/Asset/Rig/BlendInputs/Raise"), TfToken("RigExecBlendInput"));
    for (int frame = 1; frame <= kFrames; ++frame) {
        const float w = frame == 1   ? 0.25f
                        : frame == 2 ? 0.5f
                        : frame < 6  ? 0.75f
                                     : 0.9f;
        input.GetAttribute(TfToken("inputs:weight")).Set(w, UsdTimeCode(frame));
    }
    const UsdPrim sample =
        stage->DefinePrim(input.GetPath().AppendChild(TfToken("Full")),
                          TfToken("RigExecBlendSample"));
    sample.CreateRelationship(TfToken("rigExec:targetPoints"))
        .SetTargets({SdfPath("/Asset/Targets/Raise.points")});
    sample.GetAttribute(TfToken("rigExec:activation")).Set(1.0f);
    input.CreateRelationship(TfToken("rigExec:samples"))
        .SetTargets({sample.GetPath()});
    // The skins' layout: group 3 on J3 (influence 1), the rest on J0.
    VtIntArray indices(kPoints);
    for (size_t i = 0; i < kPoints; ++i) {
        indices[i] = i >= 3000 && i < 4000 ? 1 : 0;
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto mover = [&](const char *name, const char *type) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken(type));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    const auto matrix = [&](const char *name, const UsdPrim &driver) {
        const UsdPrim prim = mover(name, "RigExecMatrixMover");
        prim.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({driver.GetPath()});
        return prim;
    };
    const auto skin = [&](const char *name, const char *method) {
        const UsdPrim prim = mover(name, "RigExecSkinMover");
        prim.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        prim.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets({j0.GetPath(), j3.GetPath()});
        prim.CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(1);
        prim.CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        prim.CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(VtFloatArray(kPoints, 1.0f));
        if (method) {
            prim.GetAttribute(TfToken("rigExec:skinningMethod"))
                .Set(TfToken(method));
        }
        return prim;
    };
    // Authored last to first: discovery runs siblings bottom to top.
    matrix("Last", still)
        .GetAttribute(TfToken("inputs:defaultWeight"))
        .Set(1.0f);
    const auto dualMethod =
        skin("Dual", "dualQuaternion")
            .GetAttribute(TfToken("rigExec:skinningMethod"));
    // Keep a Whole skin in this mixed-role fixture.
    dualMethod.Set(TfToken("dualQuaternion"), UsdTimeCode(1));
    dualMethod.Set(TfToken("dualQuaternion"), UsdTimeCode(kFrames));
    UsdAttribute middleWeight =
        matrix("Middle", still).GetAttribute(TfToken("inputs:defaultWeight"));
    for (int frame = 1; frame <= kFrames; ++frame) {
        middleWeight.Set(frame == 2 ? 2.0f : 1.0f, UsdTimeCode(frame));
    }
    const UsdPrim blend = mover("Blend", "RigExecBlendShapeMover");
    blend.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    blend.CreateRelationship(TfToken("rigExec:blendInputs"))
        .SetTargets({input.GetPath()});
    skin("Linear", nullptr);
    matrix("Gated", moving)
        .CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({weight.GetPath()});
    return stage;
}

/// The group chain's movers in chain order.
const char *const kGroupChainMovers[] = {
    "/Asset/Rig/Movers/Gated", "/Asset/Rig/Movers/Linear",
    "/Asset/Rig/Movers/Blend", "/Asset/Rig/Movers/Middle",
    "/Asset/Rig/Movers/Dual",  "/Asset/Rig/Movers/Last"};

/// \p stage's program built from its own evaluator in \p mode.
BuiltProgram
BuildStageInMode(const UsdStageRefPtr &stage, RigExecBakedRoleMode mode)
{
    BuiltProgram built;
    built.stage = stage;
    built.evaluator =
        std::make_unique<RigExecRigEvaluator>(stage, FindRig(stage));
    std::vector<std::string> errors;
    if (!built.evaluator->Compile(&errors)) {
        return built;
    }
    built.evaluator->SetBakedRoleMode(mode);
    std::vector<std::string> reasons;
    built.program = RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
    for (const std::string &reason : reasons) {
        std::printf("    not bakeable: %s\n", reason.c_str());
    }
    return built;
}

/// A live program is translated for this machine's work limit and an export
/// program for the reference concurrency, each by the
/// grain formula over its own serial cost.
void
TestTheLiveGrainFollowsTheMachine(const std::string &stagePath)
{
    if (!TfGetenv("RIGEXEC_BAKED_GRAIN_US", "").empty()) {
        std::printf("live grain: skipped, RIGEXEC_BAKED_GRAIN_US is set\n");
        return;
    }
    const size_t machine = std::max<size_t>(WorkGetConcurrencyLimit(), 1);
    const LiveRig rig = OpenRig(stagePath);
    CHECK(rig.evaluator != nullptr);
    if (!rig.evaluator) {
        return;
    }
    CHECK(rig.evaluator->Evaluate(UsdTimeCode(1)).valid);
    const RigExecBakedProgram *program = rig.evaluator->GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &live =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    CHECK(live.roleMode == RigExecBakedRoleMode::Live);
    CHECK(RigExecBakedTranslationConcurrency(live) == machine);
    CHECK(live.clustering.grainUs ==
          RigExecBakedScheduleGrainUs(live.clustering.serialCost, machine));
    // Copied out: the rebuild below drops the live program.
    const double liveGrain = live.clustering.grainUs;
    // The same evaluator in Export mode rebuilds at its next Evaluate.
    rig.evaluator->SetBakedRoleMode(RigExecBakedRoleMode::Export);
    CHECK(rig.evaluator->Evaluate(UsdTimeCode(1)).valid);
    const RigExecBakedProgram *rebuilt = rig.evaluator->GetBakedProgram();
    CHECK(rebuilt != nullptr);
    if (!rebuilt) {
        return;
    }
    const RigExecBakedProgramImpl &exported =
        rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt);
    CHECK(exported.roleMode == RigExecBakedRoleMode::Export);
    CHECK(RigExecBakedTranslationConcurrency(exported) ==
          kRigExecBakedReferenceConcurrency);
    CHECK(exported.clustering.grainUs ==
          RigExecBakedScheduleGrainUs(exported.clustering.serialCost,
                                      kRigExecBakedReferenceConcurrency));
    std::printf("live grain: %zu worker(s) %.2f us, export %.2f us (serial "
                "cost %.2f us)\n",
                machine, liveGrain, exported.clustering.grainUs,
                exported.clustering.serialCost);
}

/// Whether the group chain was cut as the fixture intends: the chain order,
/// ten groups, the gated revision writing group 0 alone when \p gates, the
/// skins and the blend Range, the dual quaternion skin a whole op member.
bool
GroupChainHasItsRoles(const RigExecBakedProgramImpl &B, bool gates,
                      const char *what)
{
    const int before = failures;
    CHECK(B.chains.size() == 1 && B.chains[0].revisions.size() == 6);
    if (B.chains.size() != 1 || B.chains[0].revisions.size() != 6) {
        return false;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    CHECK(chain.groupBounds.size() == 11 && chain.groupPointCount == 10000);
    for (size_t r = 0; r < 6; ++r) {
        CHECK(RangeChainPosition(B, kGroupChainMovers[r]) == int(r));
        const auto &revision = chain.revisions[r];
        const bool dual = r == 4;
        CHECK(revision.groups.size() == 10 &&
              revision.groupWritten.size() == 10);
        if (dual) {
            CHECK(revision.opSkin && revision.opWhole && !revision.chunked &&
                  revision.chunks.size() == 10);
        }
        for (size_t g = 0; g < revision.groupWritten.size(); ++g) {
            CHECK((revision.groupWritten[g] != 0) ==
                  (r != 0 || !gates || g == 0));
        }
    }
    if (failures != before) {
        std::printf("FAIL group chain (%s): not cut as the fixture intends\n",
                    what);
        return false;
    }
    return true;
}

/// Version \p version of \p chain as one array.
std::vector<GfVec3f>
GatheredVersion(const RigExecBakedProgramImpl::GeomChain &chain, size_t version)
{
    std::vector<GfVec3f> scratch;
    const GfVec3f *points = nullptr;
    size_t count = 0;
    RigExecBakedVersionPoints(chain, version, &scratch, &points, &count);
    return std::vector<GfVec3f>(points, points + count);
}

/// The group chain against itself built with RIGEXEC_BAKED_GROUP_CAP=1
/// over frames {1,2,3,2,1,3,4,5,6,7,8,9,8}, in live and export role modes,
/// with and without RIGEXEC_BAKED_GROUP_GATES: every version, the chain's
/// points and every diagnostic agree bit for bit, and the content-version,
/// packet-version judges find nothing. At frame 2 Middle's default weight leaves [0, 1]: its
/// MatrixDeform stops both frames with the same error.
void
TestGroupChainsMatchTheWholeChain()
{
    TfSetenv("RIGEXEC_BAKED_GROUP_CAP", "1");
    const BuiltProgram whole = BuildStage(MakeGroupChainStage());
    TfUnsetenv("RIGEXEC_BAKED_GROUP_CAP");
    CHECK(whole.program != nullptr);
    if (!whole.program) {
        return;
    }
    const RigExecBakedProgramImpl &W =
        rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program);
    CHECK(W.chains.size() == 1 && W.chains[0].revisions.size() == 6);
    if (W.chains.size() != 1 || W.chains[0].revisions.size() != 6) {
        return;
    }
    for (const bool gates : {true, false}) {
        for (const RigExecBakedRoleMode mode :
             {RigExecBakedRoleMode::Live, RigExecBakedRoleMode::Export}) {
            const std::string what =
                std::string(mode == RigExecBakedRoleMode::Live ? "live"
                                                               : "export") +
                (gates ? ", gated" : ", ungated");
            TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
            TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
            if (!gates) {
                TfSetenv("RIGEXEC_BAKED_GROUP_GATES", "0");
            }
            const BuiltProgram ranged =
                BuildStageInMode(MakeGroupChainStage(), mode);
            TfUnsetenv("RIGEXEC_BAKED_GROUP_GATES");
            TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
            TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
            CHECK(ranged.program != nullptr);
            if (!ranged.program) {
                continue;
            }
            const RigExecBakedProgramImpl &R =
                rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
            CHECK(R.verifyChainVersions);
            if (!GroupChainHasItsRoles(R, gates, what.c_str())) {
                continue;
            }
            for (const double frame : {1.0, 2.0, 3.0, 2.0, 1.0, 3.0, 4.0, 5.0,
                                       6.0, 7.0, 8.0, 9.0, 8.0}) {
                RigExecRigPose rangedPose, wholePose;
                const bool rangedRan =
                    ranged.program->Run(UsdTimeCode(frame), &rangedPose);
                const bool wholeRan =
                    whole.program->Run(UsdTimeCode(frame), &wholePose);
                if (frame == 2.0) {
                    CHECK(!rangedRan && !rangedPose.valid && !wholeRan);
                    CHECK(StoppedAt(rangedPose.diagnostics,
                                    "/Asset/Rig/Movers/Middle: ",
                                    "MatrixDeform: a default weight is not "
                                    "finite or outside [0, 1]"));
                    // Op node numbers differ between the two builds.
                    CHECK(StoppedAt(wholePose.diagnostics,
                                    "/Asset/Rig/Movers/Middle: ",
                                    "MatrixDeform: a default weight is not "
                                    "finite or outside [0, 1]"));
                    continue;
                }
                CHECK(wholeRan);
                CHECK(rangedRan);
                CHECK(rangedPose.comparisonMismatches == 0);
                const auto &rangedChain = R.chains[0];
                const auto &wholeChain = W.chains[0];
                CHECK(rangedChain.result.size() == 10000);
                CHECK(SameBits(rangedChain.result, wholeChain.result));
                for (size_t r = 0; r < 6; ++r) {
                    if (!SameBits(GatheredVersion(rangedChain, r + 1),
                                  GatheredVersion(wholeChain, r + 1))) {
                        ++failures;
                        std::printf("FAIL group chain (%s) frame %g: version "
                                    "%zu differs from the whole chain's\n",
                                    what.c_str(), frame, r + 1);
                    }
                    CHECK(rangedChain.revisions[r].resultStatus ==
                          wholeChain.revisions[r].resultStatus);
                    CHECK(rangedChain.revisions[r].rangeRefusals == 0);
                }
                CHECK(rangedPose.diagnostics == wholePose.diagnostics);
                CHECK(MoverFailedLines(rangedPose.diagnostics).empty());
            }
            CHECK(R.chainVersionMismatches == 0);
            CHECK(R.packetVersionMismatches == 0);
            std::printf("  group chain (%s): matches the whole chain\n",
                        what.c_str());
        }
    }
}

/// A 100 x 100 grid of quads (10,000 points, G = 10 groups of ten rows) under
/// Gated (a matrix mover on Moving, tx 1, 2, 3 at frames 1-3, weighted to row
/// 0 alone), Smooth (a \p middle mover) and After (a matrix mover on Still,
/// full strength), in that order.
UsdStageRefPtr
MakeSmoothChainStage(const char *middle = "RigExecSmoothMover")
{
    constexpr int kFrames = 3, kSide = 100;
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
    mover("Smooth", middle);
    const UsdPrim gated = mover("Gated", "RigExecMatrixMover");
    gated.GetRelationship(TfToken("rigExec:transform"))
        .SetTargets({moving.GetPath()});
    gated.CreateRelationship(TfToken("rigExec:weightObject"), false)
        .SetTargets({weight.GetPath()});
    return stage;
}

/// The smooth chain against itself built with RIGEXEC_BAKED_GROUP_CAP=1
/// over frames {1, 2, 3, 2, 1}, live and export: the smooth takes the Range
/// role and runs as op range steps, each declaring its own group and its
/// halo groups of the entering version (the rows beside its own), and
/// every version and diagnostic agrees bit for bit, under the content and
/// packet judges. From frame 1 to 2 only row 0 moves, so of
/// the smooth's groups only group 0's bytes move: group 1 reads row 9 of
/// group 0, which held.
void
TestASmoothGroupReadsItsHalo()
{
    TfSetenv("RIGEXEC_BAKED_GROUP_CAP", "1");
    const BuiltProgram whole = BuildStage(MakeSmoothChainStage());
    TfUnsetenv("RIGEXEC_BAKED_GROUP_CAP");
    CHECK(whole.program != nullptr);
    if (!whole.program) {
        return;
    }
    const RigExecBakedProgramImpl &W =
        rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program);
    CHECK(W.chains.size() == 1 && W.chains[0].revisions.size() == 3);
    if (W.chains.size() != 1 || W.chains[0].revisions.size() != 3) {
        return;
    }
    for (const RigExecBakedRoleMode mode :
         {RigExecBakedRoleMode::Live, RigExecBakedRoleMode::Export}) {
        const char *what =
            mode == RigExecBakedRoleMode::Live ? "live" : "export";
        TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
        TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
        const BuiltProgram ranged =
            BuildStageInMode(MakeSmoothChainStage(), mode);
        TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
        TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
        CHECK(ranged.program != nullptr);
        if (!ranged.program) {
            continue;
        }
        const RigExecBakedProgramImpl &R =
            rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
        const RigExecBakedProgramImpl::GeomChain &chain = R.chains[0];
        CHECK(chain.revisions.size() == 3 && chain.groupBounds.size() == 11);
        if (chain.revisions.size() != 3 || chain.groupBounds.size() != 11) {
            continue;
        }
        const RigExecBakedProgramImpl::GeomRevision &smooth =
            chain.revisions[1];
        CHECK(smooth.op == RigExecRevisionOp::Smooth);
        CHECK(smooth.haloGroups.size() == 10);
        for (size_t g = 0; g < smooth.haloGroups.size(); ++g) {
            std::vector<int> want;
            if (g > 0)
                want.push_back(int(g) - 1);
            if (g + 1 < 10)
                want.push_back(int(g) + 1);
            CHECK(smooth.haloGroups[g] == want);
        }
        // Each group step reads the RevisionOut slots of its own group and
        // of its halo groups that a revision wrote (the rest enter from the
        // base, which every group step reads).
        const int id = R.chainRevisionBegin[0] + 1;
        size_t groupSteps = 0;
        for (const RigExecBakedStep &step : R.steps) {
            int part = -1;
            if (step.kind != RigExecBakedStepKind::OpChainRange ||
                rigExec::RigExecBakedRevisionOfOpStep(R, step, &part) != id ||
                part < 0) {
                continue;
            }
            const size_t g = size_t(part);
            size_t slotted = smooth.enteringWriter[g] >= 0 ? 1 : 0;
            for (const int h : smooth.haloGroups[g]) {
                slotted += smooth.enteringWriter[size_t(h)] >= 0 ? 1 : 0;
            }
            CHECK(DeclaredSlots(step.reads,
                                RigExecBakedSlotDomain::RevisionOut) ==
                  slotted);
            ++groupSteps;
        }
        CHECK(groupSteps == 10);
        std::vector<uint64_t> versions;
        for (const double frame : {1.0, 2.0, 3.0, 2.0, 1.0}) {
            RigExecRigPose rangedPose, wholePose;
            CHECK(ranged.program->Run(UsdTimeCode(frame), &rangedPose));
            CHECK(whole.program->Run(UsdTimeCode(frame), &wholePose));
            CHECK(rangedPose.comparisonMismatches == 0);
            CHECK(SameBits(chain.result, W.chains[0].result));
            for (size_t r = 0; r < 3; ++r) {
                if (!SameBits(GatheredVersion(chain, r + 1),
                              GatheredVersion(W.chains[0], r + 1))) {
                    ++failures;
                    std::printf("FAIL smooth chain (%s) frame %g: version "
                                "%zu differs from the whole chain's\n",
                                what, frame, r + 1);
                }
                CHECK(chain.revisions[r].rangeRefusals == 0);
            }
            CHECK(rangedPose.diagnostics == wholePose.diagnostics);
            std::vector<uint64_t> now;
            for (const auto &state : smooth.groups) {
                now.push_back(state.version);
            }
            if (frame == 2.0 && versions.size() == 10) {
                for (size_t g = 0; g < 10; ++g) {
                    CHECK((now[g] != versions[g]) == (g == 0));
                }
            }
            versions = now;
        }
        CHECK(R.chainVersionMismatches == 0);
        CHECK(R.packetVersionMismatches == 0);
        std::printf("  smooth chain (%s): its halo matches the whole chain\n",
                    what);
    }
}

/// The smooth chain with a delta mush in the smooth's place (ten iterations,
/// the vertex transport), live and export: the delta mush takes the Range
/// role and runs as op range steps, its halo covers the rows its smoothing
/// reaches (the groups beside its own, and none past the second), and the
/// judges find nothing. From frame 1 to 2 only row 0 moves, which ten
/// iterations carry no further than group 1. With a constraint, whose step
/// reads every point from each group, the delta mush runs whole instead, and
/// so it does when its iterations carry every group over most of the mesh,
/// with the points of the chain that has one group; not when its weight
/// leaves one group to write.
void
TestADeltaMushGroupReadsItsRegion()
{
    for (const RigExecBakedRoleMode mode :
         {RigExecBakedRoleMode::Live, RigExecBakedRoleMode::Export}) {
        const char *what =
            mode == RigExecBakedRoleMode::Live ? "live" : "export";
        TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
        TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
        const BuiltProgram ranged = BuildStageInMode(
            MakeSmoothChainStage("RigExecDeltaMushMover"), mode);
        TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
        TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
        CHECK(ranged.program != nullptr);
        if (!ranged.program) {
            continue;
        }
        const RigExecBakedProgramImpl &R =
            rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
        const RigExecBakedProgramImpl::GeomChain &chain = R.chains[0];
        CHECK(chain.revisions.size() == 3 && chain.groupBounds.size() == 11);
        if (chain.revisions.size() != 3 || chain.groupBounds.size() != 11) {
            continue;
        }
        const RigExecBakedProgramImpl::GeomRevision &mush = chain.revisions[1];
        CHECK(mush.op == RigExecRevisionOp::DeltaMush);
        CHECK(mush.haloGroups.size() == 10);
        for (size_t g = 0; g < mush.haloGroups.size(); ++g) {
            const std::vector<int> &halo = mush.haloGroups[g];
            for (const int h : {int(g) - 1, int(g) + 1}) {
                if (h >= 0 && h < 10) {
                    CHECK(std::count(halo.begin(), halo.end(), h) == 1);
                }
            }
            for (const int h : halo) {
                CHECK(std::abs(h - int(g)) <= 2 && h != int(g));
            }
        }
        const int id = R.chainRevisionBegin[0] + 1;
        size_t groupSteps = 0;
        for (const RigExecBakedStep &step : R.steps) {
            int part = -1;
            if (step.kind != RigExecBakedStepKind::OpChainRange ||
                rigExec::RigExecBakedRevisionOfOpStep(R, step, &part) != id ||
                part < 0) {
                continue;
            }
            const size_t g = size_t(part);
            size_t slotted = mush.enteringWriter[g] >= 0 ? 1 : 0;
            for (const int h : mush.haloGroups[g]) {
                slotted += mush.enteringWriter[size_t(h)] >= 0 ? 1 : 0;
            }
            CHECK(DeclaredSlots(step.reads,
                                RigExecBakedSlotDomain::RevisionOut) ==
                  slotted);
            ++groupSteps;
        }
        CHECK(groupSteps == 10);
        std::vector<uint64_t> versions;
        for (const double frame : {1.0, 2.0, 3.0, 2.0, 1.0}) {
            RigExecRigPose rangedPose;
            CHECK(ranged.program->Run(UsdTimeCode(frame), &rangedPose));
            CHECK(rangedPose.comparisonMismatches == 0);
            for (size_t r = 0; r < 3; ++r) {
                CHECK(chain.revisions[r].rangeRefusals == 0);
            }
            std::vector<uint64_t> now;
            for (const auto &state : mush.groups) {
                now.push_back(state.version);
            }
            if (frame == 2.0 && versions.size() == 10) {
                CHECK(now[0] != versions[0]);
                for (size_t g = 2; g < 10; ++g) {
                    CHECK(now[g] == versions[g]);
                }
            }
            versions = now;
        }
        CHECK(R.chainVersionMismatches == 0);
        CHECK(R.packetVersionMismatches == 0);
        std::printf("  delta mush chain (%s): its region holds\n", what);

        const UsdStageRefPtr stage =
            MakeSmoothChainStage("RigExecDeltaMushMover");
        const UsdPrim held =
            stage->GetPrimAtPath(SdfPath("/Asset/Rig/Movers/Smooth"));
        CHECK(held.GetAttribute(TfToken("inputs:frameTransport"))
                  .Set(TfToken("triangle")) &&
              held.GetAttribute(TfToken("inputs:outwardConstraint")).Set(0.5f));
        const BuiltProgram whole = BuildStageInMode(stage, mode);
        CHECK(whole.program != nullptr);
        if (!whole.program) {
            continue;
        }
        const RigExecBakedProgramImpl::GeomChain &wholeChain =
            rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program)
                .chains[0];
        CHECK(wholeChain.revisions.size() == 3 &&
              wholeChain.revisions[1].opWhole);
        RigExecRigPose wholePose;
        CHECK(whole.program->Run(UsdTimeCode(2.0), &wholePose));
        CHECK(wholeChain.revisions[1].rangeRefusals == 0);

        // The rule itself, at its edge: eight times the mesh is whole.
        static_assert(!RigExecBakedMushRunsWhole(7999, 1000) &&
                      RigExecBakedMushRunsWhole(8000, 1000) &&
                      !RigExecBakedMushRunsWhole(8000, 0));
        const struct {
            int iterations;
            bool sparse, opWhole;
        } cases[] = {
            {33, false, false}, {100, false, true}, {100, true, false}};
        for (const auto &one : cases) {
            const auto build = [&](const char *cap) {
                const UsdStageRefPtr many =
                    MakeSmoothChainStage("RigExecDeltaMushMover");
                const UsdPrim prim =
                    many->GetPrimAtPath(SdfPath("/Asset/Rig/Movers/Smooth"));
                CHECK(prim.GetAttribute(TfToken("inputs:iterations"))
                          .Set(one.iterations));
                if (one.sparse) {
                    prim.CreateRelationship(TfToken("rigExec:weightObject"),
                                            false)
                        .SetTargets({SdfPath("/Asset/Rig/Weights/RowZero")});
                }
                if (cap) {
                    TfSetenv("RIGEXEC_BAKED_GROUP_CAP", cap);
                }
                BuiltProgram built = BuildStageInMode(many, mode);
                TfUnsetenv("RIGEXEC_BAKED_GROUP_CAP");
                return built;
            };
            const BuiltProgram cut = build(nullptr), single = build("1");
            CHECK(cut.program != nullptr && single.program != nullptr);
            if (!cut.program || !single.program) {
                continue;
            }
            const RigExecBakedProgramImpl::GeomChain &cutChain =
                rigExec::RigExecBakedProgramAccess::StepGraph(*cut.program)
                    .chains[0];
            const RigExecBakedProgramImpl::GeomChain &singleChain =
                rigExec::RigExecBakedProgramAccess::StepGraph(*single.program)
                    .chains[0];
            CHECK(cutChain.groupBounds.size() == 11 &&
                  cutChain.revisions.size() == 3 &&
                  cutChain.revisions[1].opWhole == one.opWhole);
            for (const double frame : {1.0, 2.0, 3.0, 1.0}) {
                RigExecRigPose cutPose, singlePose;
                CHECK(cut.program->Run(UsdTimeCode(frame), &cutPose));
                CHECK(single.program->Run(UsdTimeCode(frame), &singlePose));
                CHECK(!cutChain.result.empty() &&
                      SameBits(cutChain.result, singleChain.result));
                CHECK(cutPose.diagnostics == singlePose.diagnostics);
                CHECK(cutChain.revisions[1].rangeRefusals == 0);
            }
        }
    }
}

/// Per-group dependence on the group chain (gates on, live), frame by frame
/// in order:
///  * 4 -> 5, J3 alone moves: the linear skin runs its group-3 step alone,
///    the whole dual-quaternion skin every group, every later Range
///    revision its group-3 step; only group 3's versions move;
///  * 5 -> 6, the blend channel alone moves: every blend group step runs
///    (one packet) and only group 2's version moves there and after it;
///  * 7 -> 8, the base moves in group 0 alone: every group step reruns (each
///    reads the chain base) but only group 0's versions move.
/// Frames 7 and 9 move nothing and run no group step. After the groups
/// ChainStatus reruns exactly when a group of the last version moved,
/// bumps its content version once and keeps every unmoved group's bytes; a
/// frame that moves nothing reruns neither it nor any reader of the chain's
/// points, and the published result keeps its identity.
void
TestGroupStepsRunOnlyMovedGroups()
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram built = BuildStage(MakeGroupChainStage());
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    using K = RigExecBakedStepKind;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    if (!GroupChainHasItsRoles(B, /*gates=*/true, "dependence")) {
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    const int first = B.chainRevisionBegin[0];
    constexpr size_t kGated = 0, kLinear = 1, kBlend = 2, kMiddle = 3,
                     kDual = 4, kLast = 5;
    // Runs \p frame and checks, revision by revision, which group steps ran
    // and which written groups moved their version: \p ran(r, g) and
    // \p moved(r, g).
    const auto step = [&](double frame, const char *what, const auto &ran,
                          const auto &moved) {
        const std::vector<std::vector<uint64_t>> before = GroupVersions(B);
        const VtVec3fArray resultBefore = chain.result;
        const uint64_t resultVersionBefore = chain.resultVersion;
        RigExecRigPose pose;
        CHECK(built.program->Run(UsdTimeCode(frame), &pose));
        CHECK(pose.comparisonMismatches == 0);
        const std::vector<std::vector<uint64_t>> after = GroupVersions(B);
        // Which groups of the chain's last version moved.
        const size_t groups = chain.groupBounds.size() - 1;
        std::vector<char> lastMoved(groups, 0);
        bool anyMoved = false;
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            for (size_t g = 0; g < groups; ++g) {
                if (chain.revisions[r].groupWritten[g] && moved(r, g)) {
                    lastMoved[g] = 1;
                    anyMoved = true;
                }
            }
        }
        // An all-op chain publishes its result from its OpChainTail.
        const bool statusRan = RanLast(B, K::OpChainTail, 0);
        if (statusRan != anyMoved) {
            ++failures;
            std::printf("FAIL %s: ChainStatus %s\n", what,
                        statusRan ? "ran" : "did not run");
        }
        if (!anyMoved) {
            CHECK(chain.result.IsIdentical(resultBefore));
            CHECK(chain.resultVersion == resultVersionBefore);
            // Nothing that reads the chain's points reran.
            for (size_t c = 0;
                 c < B.opGraph->ops.size() && c < B.opExecution.ran.size();
                 ++c) {
                if (!B.opExecution.ran[c]) {
                    continue;
                }
                for (const RigExecBakedSlotRange &read :
                     B.steps[B.opGraph->ops[c].originalIndex].reads) {
                    if (read.domain == RigExecBakedSlotDomain::ChainPoints) {
                        ++failures;
                        std::printf("FAIL %s: a reader of the chain's "
                                    "points reran\n",
                                    what);
                    }
                }
            }
        } else {
            CHECK(chain.resultVersion == resultVersionBefore + 1);
            CHECK(chain.result.size() == resultBefore.size());
            for (size_t g = 0;
                 g < groups && chain.result.size() == resultBefore.size();
                 ++g) {
                const size_t begin = size_t(chain.groupBounds[g]);
                const size_t end = size_t(chain.groupBounds[g + 1]);
                const bool same =
                    std::memcmp(chain.result.cdata() + begin,
                                resultBefore.cdata() + begin,
                                (end - begin) * sizeof(GfVec3f)) == 0;
                if (!lastMoved[g] && !same) {
                    ++failures;
                    std::printf("FAIL %s: unmoved group %zu of the chain's "
                                "points changed\n",
                                what, g);
                }
            }
        }
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const auto &revision = chain.revisions[r];
            for (size_t g = 0; g < revision.groups.size(); ++g) {
                if (!revision.groupWritten[g]) {
                    continue;
                }
                const bool stepRan =
                    RanLastPart(B, K::OpChainRange, first + int(r), int(g));
                if (stepRan != bool(ran(r, g))) {
                    ++failures;
                    std::printf("FAIL %s: revision %zu group %zu %s\n", what, r,
                                g, stepRan ? "ran" : "did not run");
                }
                if ((after[r][g] != before[r][g]) != bool(moved(r, g))) {
                    ++failures;
                    std::printf("FAIL %s: revision %zu group %zu's version "
                                "%s\n",
                                what, r, g,
                                after[r][g] != before[r][g] ? "moved"
                                                            : "stood");
                }
            }
        }
    };
    // Middle's default weight stops frame 2 with an error.
    for (const double frame : {1.0, 2.0, 3.0, 4.0}) {
        RigExecRigPose pose;
        CHECK(built.program->Run(UsdTimeCode(frame), &pose) == (frame != 2.0));
    }
    // Dual is a whole op member: a J3 move reruns it over every group; the
    // others read J3's skin joint node in group 3 alone.
    step(
        5.0, "J3 drag",
        [&](size_t r, size_t g) {
            return r != kGated && (g == 3 || r == kDual);
        },
        [&](size_t r, size_t g) { return r != kGated && g == 3; });
    step(
        6.0, "a blend channel move",
        // The members before the blend share its op range steps.
        [&](size_t r, size_t g) { return r <= kBlend || g == 2 || r == kDual; },
        [&](size_t r, size_t g) { return r >= kBlend && g == 2; });
    step(
        7.0, "a frame that moves nothing", [](size_t, size_t) { return false; },
        [](size_t, size_t) { return false; });
    // The skins and the blend read the base whole; the matrices' op range
    // steps read only the group that moved.
    step(
        8.0, "a base move in group 0",
        [&](size_t r, size_t g) {
            return g == 0 || (r != kMiddle && r != kLast);
        },
        [](size_t, size_t g) { return g == 0; });
    step(
        9.0, "a frame that moves nothing", [](size_t, size_t) { return false; },
        [](size_t, size_t) { return false; });
    CHECK(B.chainVersionMismatches == 0);
}

/// A program rebuilt after a published run adopts the outgoing program's
/// state (RigExecBakedAdoptSkinOpState names every op value, a Whole skin's
/// published groups included) and its next runs match a fresh program's.
void
TestARebuildAdoptsAGroupChain()
{
    const BuiltProgram outgoing = BuildStage(MakeGroupChainStage());
    const BuiltProgram fresh = BuildStage(MakeGroupChainStage());
    CHECK(outgoing.program != nullptr && fresh.program != nullptr);
    if (!outgoing.program || !fresh.program) {
        return;
    }
    for (const double frame : {1.0, 2.0, 3.0}) {
        RigExecRigPose pose;
        CHECK(outgoing.program->Run(UsdTimeCode(frame), &pose) ==
              (frame != 2.0));
    }
    std::vector<std::string> reasons;
    std::unique_ptr<RigExecBakedProgram> rebuilt =
        RigExecBakedProgram::Build(outgoing.evaluator.get(), &reasons);
    CHECK(rebuilt != nullptr);
    if (!rebuilt) {
        return;
    }
    rebuilt->AdoptGeometryStateFrom(*outgoing.program);
    for (const double frame : {3.0, 4.0, 5.0, 6.0, 8.0}) {
        RigExecRigPose adoptedPose, freshPose;
        CHECK(rebuilt->Run(UsdTimeCode(frame), &adoptedPose));
        CHECK(fresh.program->Run(UsdTimeCode(frame), &freshPose));
        const auto &adopted =
            rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt).chains;
        const auto &reference =
            rigExec::RigExecBakedProgramAccess::StepGraph(*fresh.program)
                .chains;
        CHECK(adopted.size() == 1 && reference.size() == 1 &&
              SameBits(adopted[0].result, reference[0].result));
        CHECK(adoptedPose.diagnostics == freshPose.diagnostics);
    }
}

/// One matrix mover on a control that moves every frame, weighted by a
/// sparse RigExecDynamicWeight (clamp) over a sparse static base that names
/// all three points with weight 1 and defaults to 0.25. inputs:driver is 2
/// at frames 1 and 2, 3 at frame 3 and 0.5 at frame 4: the packet stands at
/// frame 2, moves only its default at frame 3 (every value clamps to 1, and
/// no point reads the default), and moves its values at frame 4.
///
/// With \p unnamedLast the base and the weight name only points 0 and 1, so
/// point 2 reads the default: at frame 3 the values and indices stay
/// byte-equal ({1, 1}) while the field's last entry goes 0.5 -> 0.75.
UsdStageRefPtr
MakeWeightOverlayStage(bool unnamedLast = false)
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

/// The weight overlay stage's mover revision, found by path, never by
/// position; \p object receives its revisionIndex entry.
const RigExecBakedProgramImpl::GeomRevision *
WeightOverlayRevision(const RigExecBakedProgramImpl &B, int *object)
{
    const RigExecBakedProgramImpl::GeomRevision *found = nullptr;
    for (size_t o = 0; o < B.revisionIndex.size(); ++o) {
        const auto &[c, r] = B.revisionIndex[o];
        const auto &candidate = B.chains[size_t(c)].revisions[size_t(r)];
        if (candidate.moverPath == SdfPath("/Asset/Rig/Movers/M0")) {
            *object = int(o);
            found = &candidate;
        }
    }
    return found;
}

/// A revision (here an op chain's, whose head has RevisionStatic's identity)
/// reuses its published weight field while the WeightPacket
/// op value it was resolved from keeps its revision and the count stands,
/// and keys the field by a content version that moves exactly when the
/// bytes do. Under RIGEXEC_VERIFY_PACKET_VERSIONS every published packet is
/// also keyed over the bytes and both must tell the same change.
void
TestTheWeightOverlayIsReusedByVersion()
{
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
    const BuiltProgram built = BuildStage(MakeWeightOverlayStage());
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    CHECK(B.verifyPacketVersions);
    int object = -1;
    const RigExecBakedProgramImpl::GeomRevision *found =
        WeightOverlayRevision(B, &object);
    CHECK(found != nullptr);
    if (!found) {
        return;
    }
    const RigExecBakedProgramImpl::GeomRevision &revision = *found;
    CHECK(revision.weightObject >= 0 && !revision.weightCurrentPhase);
    CHECK(revision.weightPacketValue >= 0 &&
          size_t(revision.weightPacketValue) < B.opAdapter.values.size());
    if (revision.weightPacketValue < 0 ||
        size_t(revision.weightPacketValue) >= B.opAdapter.values.size()) {
        return;
    }
    const RigExecOpValueState &packet =
        B.opAdapter.values[size_t(revision.weightPacketValue)];
    CHECK(packet.domain == uint32_t(RigExecBakedSlotDomain::WeightPacket) &&
          int(packet.slot) == revision.weightObject);
    const auto field = [&](float w) {
        return revision.weightFieldPublished &&
               revision.publishedWeightValues == VtFloatArray(3, w);
    };
    using K = RigExecBakedStepKind;
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(1.0f) && revision.weightValuesHeld);
    CHECK(revision.weightValuesPacketRevision == packet.revision);
    const uint64_t version = revision.weightValuesVersion;
    const uint64_t standing = packet.revision;

    // The control moved, so the packet was reassembled; the weight packet
    // did not, so the field is the held one and keeps its version.
    CHECK(built.program->Run(UsdTimeCode(2.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(RanLastPart(B, K::OpChainHead, object, -1));
    CHECK(packet.revision == standing);
    CHECK(field(1.0f) && revision.weightValuesVersion == version);

    // A new packet whose field resolves to the same bytes: resolved again
    // (the claim follows the new revision), and the version stands.
    CHECK(built.program->Run(UsdTimeCode(3.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(RanLastPart(B, K::OpChainHead, object, -1));
    CHECK(packet.revision != standing);
    CHECK(revision.weightValuesPacketRevision == packet.revision);
    CHECK(field(1.0f) && revision.weightValuesVersion == version);

    // Real changes bump it, back to bytes it held before included.
    CHECK(built.program->Run(UsdTimeCode(4.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(0.5f) && revision.weightValuesVersion == version + 1);
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(1.0f) && revision.weightValuesVersion == version + 2);
    const auto published =
        ReadFrame(pose).weightFields.find(SdfPath("/Asset/Rig/Weights/W"));
    CHECK(published != ReadFrame(pose).weightFields.end() &&
          published->second.weights.size() == 3);
    CHECK(B.packetVersionMismatches == 0);
}

/// Only the packet's default moves at frame 3, and point 2 reads it: the
/// values and indices the field resolves from stay byte-equal while the
/// field moves, so the reuse must follow the whole packet (its revision),
/// never its arrays alone.
void
TestADefaultOnlyMoveResolvesTheWeightField()
{
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "1");
    const BuiltProgram built = BuildStage(MakeWeightOverlayStage(true));
    TfSetenv("RIGEXEC_VERIFY_PACKET_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    int object = -1;
    const RigExecBakedProgramImpl::GeomRevision *found =
        WeightOverlayRevision(B, &object);
    CHECK(found != nullptr);
    if (!found) {
        return;
    }
    const RigExecBakedProgramImpl::GeomRevision &revision = *found;
    CHECK(revision.weightObject >= 0 && !revision.weightCurrentPhase);
    const auto field = [&](float last) {
        return revision.weightFieldPublished &&
               revision.publishedWeightValues == VtFloatArray{1.0f, 1.0f, last};
    };
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(0.5f));
    const uint64_t version = revision.weightValuesVersion;
    CHECK(built.program->Run(UsdTimeCode(2.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(0.5f) && revision.weightValuesVersion == version);
    // The default alone moved: the field follows it and its version moves.
    CHECK(built.program->Run(UsdTimeCode(3.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(RanLastPart(B, RigExecBakedStepKind::OpChainHead, object, -1));
    if (!field(0.75f)) {
        std::printf("FAIL default-only move: the field did not follow the "
                    "packet's default\n");
    }
    CHECK(field(0.75f) && revision.weightValuesVersion == version + 1);
    const auto published =
        ReadFrame(pose).weightFields.find(SdfPath("/Asset/Rig/Weights/W"));
    CHECK(published != ReadFrame(pose).weightFields.end() &&
          std::vector<float>(published->second.weights.cbegin(),
                             published->second.weights.cend()) ==
              std::vector<float>({1.0f, 1.0f, 0.75f}));
    // And back: the held bytes of frame 1, under a new version.
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(field(0.5f) && revision.weightValuesVersion == version + 2);
    CHECK(B.packetVersionMismatches == 0);
}

/// A rebuilt program's retained skin ops compare the keys the outgoing
/// program published with this one's: every point-carrying value the
/// adoption copied is republished unchanged at the same time, which holds
/// only if each content version crossed with the bytes it describes.
/// Returns how many such values were checked.
size_t
TestARebuildKeepsItsPointVersions(const std::string &stagePath,
                                  const char *name)
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram built = Build(stagePath);
    CHECK(built.program != nullptr);
    if (!built.program) {
        TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
        return 0;
    }
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    std::vector<std::string> reasons;
    std::unique_ptr<RigExecBakedProgram> rebuilt =
        RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(rebuilt != nullptr);
    if (!rebuilt) {
        return 0;
    }
    rebuilt->AdoptGeometryStateFrom(*built.program);
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt);
    using D = RigExecBakedSlotDomain;
    std::vector<std::pair<size_t, uint64_t>> copied;
    for (size_t i = 0; i < B.opAdapter.values.size(); ++i) {
        const auto &value = B.opAdapter.values[i];
        const D domain = D(value.domain);
        if (value.initialized &&
            (domain == D::RevisionDone || domain == D::ChainDirty ||
             domain == D::ChainBase || domain == D::ChainPoints ||
             domain == D::ChainInput || domain == D::DerivedOut)) {
            copied.emplace_back(i, value.revision);
        }
    }
    CHECK(rebuilt->Run(UsdTimeCode(1.0), &pose));
    // Retained ops skipped this run: the held set still names exactly
    // the steps holding lines.
    CHECK(HeldStepsAreExact(B));
    for (const auto &[id, revision] : copied) {
        const auto &value = B.opAdapter.values[id];
        if (value.changed || value.revision != revision) {
            ++failures;
            std::printf("FAIL %s: copied value %zu (domain %u slot %u) moved "
                        "across the rebuild\n",
                        name, id, value.domain, value.slot);
        }
    }
    CHECK(B.chainVersionMismatches == 0);
    std::printf("  %s: %zu point value(s) kept their keys across a "
                "rebuild\n",
                name, copied.size());
    return copied.size();
}

/// Every point version of \p ranged's only chain, read as one array through
/// RigExecBakedVersionPoints, holds the bytes \p whole's does.
bool
EveryVersionAgrees(const RigExecBakedProgramImpl &ranged,
                   const RigExecBakedProgramImpl &whole)
{
    if (ranged.chains.size() != 1 || whole.chains.size() != 1 ||
        ranged.chains[0].revisions.size() != whole.chains[0].revisions.size()) {
        return false;
    }
    std::vector<GfVec3f> rangedScratch, wholeScratch;
    for (size_t v = 0; v <= ranged.chains[0].revisions.size(); ++v) {
        const GfVec3f *a = nullptr;
        const GfVec3f *b = nullptr;
        size_t na = 0, nb = 0;
        RigExecBakedVersionPoints(ranged.chains[0], v, &rangedScratch, &a, &na);
        RigExecBakedVersionPoints(whole.chains[0], v, &wholeScratch, &b, &nb);
        if (na == 0 || !RigExecBakedSamePoints(a, na, b, nb)) {
            std::printf("FAIL version %zu of the range chain differs from "
                        "the chain built whole\n",
                        v);
            return false;
        }
    }
    return true;
}

/// ChainStatus of a chain cut into groups gathers only when a group id of
/// its final version moved. Run again by hand with nothing moved, it keeps
/// `result`: the same array and the same version. A frame that moves only
/// M0's gated group 0 gathers once, into the other buffer, and bumps the
/// version once.
void
TestTheChainStatusKeepsAnUnmovedResult()
{
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram built =
        BuildStage(MakeRangeChainStage(10000, true, false));
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    CHECK(B.chains.size() == 1);
    if (B.chains.size() != 1 || B.chains[0].revisions.empty()) {
        return;
    }
    RigExecBakedProgramImpl::GeomChain &chain = B.chains[0];
    CHECK(chain.groupBounds.size() >= 3);
    RigExecBakedStep *status = nullptr;
    for (RigExecBakedStep &step : B.steps) {
        if (step.kind == RigExecBakedStepKind::OpChainTail &&
            step.object == 0) {
            status = &step;
        }
    }
    CHECK(status != nullptr);
    if (!status || chain.groupBounds.size() < 3) {
        return;
    }
    RigExecRigPose pose;
    CHECK(built.program->Run(UsdTimeCode(1.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(chain.resultIds == chain.revisions.back().groupIds);

    // Nothing moved since: the status step keeps the array it published.
    const VtVec3fArray held = chain.result;
    const uint64_t version = chain.resultVersion;
    RigExecBakedRunOpChainTail(&B, status);
    CHECK(chain.haveResult);
    CHECK(chain.result.IsIdentical(held));
    CHECK(chain.resultVersion == version);

    // Only group 0 moved: one gather, one bump, the held array untouched.
    const VtVec3fArray before(held.cbegin(), held.cend());
    CHECK(built.program->Run(UsdTimeCode(2.0), &pose));
    CHECK(pose.comparisonMismatches == 0);
    CHECK(RanLast(B, status->kind, 0));
    CHECK(chain.resultVersion == version + 1);
    CHECK(!chain.result.IsIdentical(held));
    CHECK(SameBits(held, before));
    CHECK(chain.resultIds == chain.revisions.back().groupIds);
    for (const double frame : {3.0, 2.0, 1.0, 3.0}) {
        CHECK(built.program->Run(UsdTimeCode(frame), &pose));
        CHECK(pose.comparisonMismatches == 0);
    }
    CHECK(B.chainVersionMismatches == 0);
}

/// The epilogue publishes a revision's weight field by sharing the array
/// RevisionStatic holds, never a copy: a frame whose packet stood, and a
/// frame where nothing moved, publish the very array frame 1 did; a frame
/// that moves the field publishes its new array, and the one published
/// before keeps its values.
void
TestTheWeightFieldIsSharedNotCopied()
{
    const BuiltProgram built = BuildStage(MakeWeightOverlayStage());
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    int object = -1;
    const RigExecBakedProgramImpl::GeomRevision *revision =
        WeightOverlayRevision(B, &object);
    CHECK(revision != nullptr);
    if (!revision) {
        return;
    }
    const SdfPath weight("/Asset/Rig/Weights/W");
    const auto published = [&](const RigExecRigPose &pose) {
        const auto found = ReadFrame(pose).weightFields.find(weight);
        return found == ReadFrame(pose).weightFields.end()
                   ? VtFloatArray()
                   : found->second.weights;
    };
    RigExecRigPose one, two, again, four;
    CHECK(built.program->Run(UsdTimeCode(1.0), &one));
    CHECK(built.program->Run(UsdTimeCode(2.0), &two));
    CHECK(built.program->Run(UsdTimeCode(2.0), &again));
    CHECK(one.comparisonMismatches == 0 && two.comparisonMismatches == 0 &&
          again.comparisonMismatches == 0);
    const VtFloatArray first = published(one);
    CHECK(first == VtFloatArray(3, 1.0f));
    CHECK(first.IsIdentical(revision->publishedWeightValues));
    CHECK(published(two).IsIdentical(first));
    CHECK(published(again).IsIdentical(first));
    CHECK(built.program->Run(UsdTimeCode(4.0), &four));
    CHECK(four.comparisonMismatches == 0);
    const VtFloatArray moved = published(four);
    CHECK(moved == VtFloatArray(3, 0.5f));
    CHECK(moved.IsIdentical(revision->publishedWeightValues));
    CHECK(!moved.IsIdentical(first));
    CHECK(first == VtFloatArray(3, 1.0f));
}

/// MakeRangeChainStage(10000, true, false) beside a second chain on a
/// four-point target that sorts first ("/Asset/Earlier.points"), moved by
/// E0 and, with \p inserted, also by E1: inserting E1 shifts every revision
/// id and group slot of the range chain without touching its revisions.
UsdStageRefPtr
MakeTwoChainStage(bool inserted)
{
    const UsdStageRefPtr stage = MakeRangeChainStage(10000, true, false);
    const SdfPath earlier("/Asset/Earlier.points");
    stage->DefinePrim(earlier.GetPrimPath(), TfToken("Points"))
        .GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{GfVec3f(0), GfVec3f(1, 0, 0), GfVec3f(0, 1, 0),
                          GfVec3f(0, 0, 1)});
    for (const char *name : {"E0", "E1"}) {
        if (!inserted && std::string(name) == "E1") {
            continue;
        }
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({earlier});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({SdfPath("/Asset/Rig/Moving")});
        mover.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    }
    return stage;
}

/// The chain of \p B whose target is \p target, or -1.
int
ChainOf(const RigExecBakedProgramImpl &B, const SdfPath &target)
{
    for (size_t c = 0; c < B.chains.size(); ++c) {
        if (B.chains[c].target == target) {
            return int(c);
        }
    }
    return -1;
}

/// Adoption across a rebuild that renumbers a range chain (a revision
/// inserted in an earlier chain): its groups, versions and group ids are
/// carried, each id remapped to this program's slot of the same writer, so
/// right after the adoption every revision's ids are exactly the content
/// ids its version resolves to here. Run on, it matches a program built
/// fresh bit for bit, and RIGEXEC_VERIFY_CHAIN_VERSIONS finds nothing.
void
TestAnAdoptedRangeChainRemapsItsGroupIds()
{
    const SdfPath shape("/Asset/Shape.points");
    const SdfPath earlier("/Asset/Earlier.points");
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "1");
    const BuiltProgram outgoing = BuildStage(MakeTwoChainStage(false));
    const BuiltProgram rebuilt = BuildStage(MakeTwoChainStage(true));
    const BuiltProgram fresh = BuildStage(MakeTwoChainStage(true));
    TfSetenv("RIGEXEC_VERIFY_CHAIN_VERSIONS", "0");
    CHECK(outgoing.program && rebuilt.program && fresh.program);
    if (!outgoing.program || !rebuilt.program || !fresh.program) {
        return;
    }
    const RigExecBakedProgramImpl &O =
        rigExec::RigExecBakedProgramAccess::StepGraph(*outgoing.program);
    const RigExecBakedProgramImpl &R =
        rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt.program);
    const RigExecBakedProgramImpl &F =
        rigExec::RigExecBakedProgramAccess::StepGraph(*fresh.program);
    const int oc = ChainOf(O, shape), rc = ChainOf(R, shape);
    const int fc = ChainOf(F, shape), re = ChainOf(R, earlier);
    CHECK(oc >= 0 && rc >= 0 && fc >= 0 && re >= 0);
    if (oc < 0 || rc < 0 || fc < 0 || re < 0) {
        return;
    }
    // The inserted revision comes first, so the range chain is renumbered.
    CHECK(R.chainRevisionBegin[size_t(re)] < R.chainRevisionBegin[size_t(rc)]);
    CHECK(R.chainRevisionBegin[size_t(rc)] ==
          O.chainRevisionBegin[size_t(oc)] + 1);
    const auto &chain = R.chains[size_t(rc)];
    CHECK(chain.groupBounds.size() >= 3 &&
          chain.groupBounds == O.chains[size_t(oc)].groupBounds);
    RigExecRigPose pose;
    for (const double frame : {1.0, 2.0}) {
        CHECK(outgoing.program->Run(UsdTimeCode(frame), &pose));
        CHECK(pose.comparisonMismatches == 0);
    }
    rebuilt.program->AdoptGeometryStateFrom(*outgoing.program);
    // Every carried id names this program's writer of the group.
    size_t ids = 0;
    for (size_t r = 0; r < chain.revisions.size(); ++r) {
        const auto &revision = chain.revisions[r];
        CHECK(revision.groupIds.size() + 1 == chain.groupBounds.size());
        for (size_t g = 0; g < revision.groupIds.size(); ++g) {
            ++ids;
            if (revision.groupIds[g] !=
                RigExecBakedGroupSourceAt(R, rc, r + 1, g)) {
                ++failures;
                std::printf("FAIL adopted range chain: revision %zu group %zu "
                            "names another writer's slot\n",
                            r, g);
            }
        }
    }
    CHECK(ids > 0);
    RigExecRigPose freshPose;
    for (const double frame : {2.0, 3.0, 1.0, 2.0}) {
        CHECK(rebuilt.program->Run(UsdTimeCode(frame), &pose));
        CHECK(fresh.program->Run(UsdTimeCode(frame), &freshPose));
        CHECK(pose.comparisonMismatches == 0);
        CHECK(SameBits(chain.result, F.chains[size_t(fc)].result));
        CHECK(SameBits(R.chains[size_t(re)].result,
                       F.chains[size_t(ChainOf(F, earlier))].result));
    }
    CHECK(R.chainVersionMismatches == 0);
}

/// Eight points under one classicLinear skin of two joints, J0 (moving at
/// frames 1-3) owning points 0-3 and J1 points 4-7, at half strength: with
/// RIGEXEC_BAKED_GROUP_VERTS=2 the chain is
/// cut into four groups and the skin takes the Range role.
UsdStageRefPtr
MakeRangeSkinStage()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim j0 =
        stage->DefinePrim(SdfPath("/Asset/Rig/J0"), TfToken("RigExecControl"));
    for (int frame = 1; frame <= 3; ++frame) {
        j0.GetAttribute(TfToken("avars:tx"))
            .Set(double(frame) * 10.0, UsdTimeCode(frame));
    }
    const UsdPrim j1 =
        stage->DefinePrim(SdfPath("/Asset/Rig/J1"), TfToken("RigExecControl"));
    j1.GetAttribute(TfToken("avars:ty")).Set(20.0);
    const SdfPath target("/Asset/Geom/Mesh.points");
    VtVec3fArray points(8);
    for (size_t i = 0; i < points.size(); ++i) {
        points[i] = GfVec3f(float(i), float(i) * 2.0f, float(i) * 3.0f);
    }
    stage->DefinePrim(target.GetPrimPath(), TfToken("Mesh"))
        .GetAttribute(TfToken("points"))
        .Set(points);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
    skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(0.5f);
    skin.GetAttribute(TfToken("rigExec:skinningMethod"))
        .Set(TfToken("classicLinear"));
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({j0.GetPath(), j1.GetPath()});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(1);
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(VtIntArray{0, 0, 0, 0, 1, 1, 1, 1});
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(VtFloatArray(8, 1.0f));
    return stage;
}

/// A Range skin, an op chain member: bits equal to the skin built as one
/// vertex group over the visits.
void
TestARangeSkinAgreesWithTheJudge()
{
    const std::string groupVerts = TfGetenv("RIGEXEC_BAKED_GROUP_VERTS");
    TfSetenv("RIGEXEC_BAKED_GROUP_VERTS", "2");
    const BuiltProgram ranged = BuildStage(MakeRangeSkinStage());
    TfSetenv("RIGEXEC_BAKED_GROUP_CAP", "1");
    const BuiltProgram whole = BuildStage(MakeRangeSkinStage());
    TfUnsetenv("RIGEXEC_BAKED_GROUP_CAP");
    const auto restore = [](const char *knob, const std::string &value) {
        if (value.empty()) {
            TfUnsetenv(knob);
        } else {
            TfSetenv(knob, value);
        }
    };
    restore("RIGEXEC_BAKED_GROUP_VERTS", groupVerts);
    CHECK(ranged.program != nullptr && whole.program != nullptr);
    if (!ranged.program || !whole.program) {
        return;
    }
    RigExecBakedProgramImpl &R = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program));
    const RigExecBakedProgramImpl &W =
        rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program);
    CHECK(R.chains.size() == 1 && W.chains.size() == 1);
    if (R.chains.size() != 1 || W.chains.size() != 1 ||
        R.chains[0].revisions.size() != 1) {
        return;
    }
    auto &skin = R.chains[0].revisions[0];
    CHECK(skin.op == RigExecRevisionOp::Skin);
    CHECK(R.chains[0].groupBounds.size() == 5);
    for (const double frame : {1.0, 2.0, 3.0, 2.0, 1.0, 3.0}) {
        RigExecRigPose pose, wholePose;
        CHECK(ranged.program->Run(UsdTimeCode(frame), &pose));
        CHECK(whole.program->Run(UsdTimeCode(frame), &wholePose));
        CHECK(pose.comparisonMismatches == 0);
        CHECK(R.chains[0].result.size() == 8);
        CHECK(SameBits(R.chains[0].result, W.chains[0].result));
        CHECK(EveryVersionAgrees(R, W));
        CHECK(pose.diagnostics == wholePose.diagnostics);
    }
}

std::string
SchemaResourceDir(const std::string &examplesDir)
{
#ifdef RIGEXEC_SCHEMA_RESOURCE_DIR
    (void)examplesDir;
    return TfAbsPath(RIGEXEC_SCHEMA_RESOURCE_DIR);
#else
    return TfAbsPath(examplesDir + "/../plugin/rigExecSchema/resources");
#endif
}

// Build: vertex groups, roles, gates and pins of a range chain.

/// What MakeGroupBuildStage authors besides its default movers.
struct GroupStageOptions {
    /// L1's rigExec:skinningMethod holds two (equal) time samples.
    bool animatedMethod = false;
    /// A surface-frame blend shape runs last.
    bool surfaceFrameBlend = false;
    /// The chain holds the linear skin L1 alone.
    bool skinOnly = false;
};

/// 10,000 points on /Asset/Shape.points, cut into G = 10 groups of 1,000 at
/// the default group target. Mover discovery runs siblings bottom to top, so
/// the movers are authored in reverse and the chain runs F, a full-strength
/// Matrix mover; G0, a Matrix mover weighted by a static sparse weight with
/// a zero default naming points [0, 100) only; G1, full strength; L1, a
/// classicLinear skin whose vertex i reads joint i / 1000 alone, so group
/// g's key is {g}; L2, a classicLinear skin whose every vertex reads joints
/// {0, 1}, so every key is {0, 1}; D, a dualQuaternion skin laid out as L1;
/// BT, a target-space blend shape; and, with `surfaceFrameBlend`, BS, a
/// surface-frame blend shape.
UsdStageRefPtr
MakeGroupBuildStage(const GroupStageOptions &options)
{
    const size_t points = 10000;
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    std::vector<SdfPath> joints;
    for (int j = 0; j < 10; ++j) {
        const UsdPrim joint =
            stage->DefinePrim(SdfPath("/Asset/Rig/J" + std::to_string(j)),
                              TfToken("RigExecControl"));
        joint.GetAttribute(TfToken("avars:tx")).Set(double(j) * 0.5);
        joints.push_back(joint.GetPath());
    }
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
    // A surface-frame blend moves a mesh only (the blend shape mover's
    // validation): then the shape is a quad grid over the points' rows.
    const UsdPrim shape = stage->DefinePrim(
        target.GetPrimPath(),
        TfToken(options.surfaceFrameBlend ? "Mesh" : "Points"));
    VtVec3fArray base(points);
    for (size_t i = 0; i < points; ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    shape.GetAttribute(TfToken("points")).Set(base);
    if (options.surfaceFrameBlend) {
        VtIntArray counts, corners;
        for (int row = 0; row + 1 < int(points / 101); ++row) {
            for (int col = 0; col + 1 < 101; ++col) {
                const int at = row * 101 + col;
                counts.push_back(4);
                for (const int corner : {at, at + 1, at + 102, at + 101}) {
                    corners.push_back(corner);
                }
            }
        }
        shape.GetAttribute(TfToken("faceVertexCounts")).Set(counts);
        shape.GetAttribute(TfToken("faceVertexIndices")).Set(corners);
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const auto skin = [&](const char *name, const char *method, bool pairs) {
        const UsdPrim mover =
            stage->DefinePrim(SdfPath(std::string("/Asset/Rig/Movers/") + name),
                              TfToken("RigExecSkinMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        mover.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets(joints);
        const int elementSize = pairs ? 2 : 1;
        VtIntArray indices(points * size_t(elementSize));
        VtFloatArray weights(indices.size());
        for (size_t i = 0; i < points; ++i) {
            if (pairs) {
                indices[2 * i] = 0;
                indices[2 * i + 1] = 1;
                weights[2 * i] = 0.5f;
                weights[2 * i + 1] = 0.5f;
            } else {
                indices[i] = int(i / 1000);
                weights[i] = 1.0f;
            }
        }
        mover
            .CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(elementSize);
        mover
            .CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        mover
            .CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(weights);
        const UsdAttribute attribute = mover.CreateAttribute(
            TfToken("rigExec:skinningMethod"), SdfValueTypeNames->Token);
        if (options.animatedMethod && std::string(name) == "L1") {
            attribute.Set(TfToken(method), UsdTimeCode(1.0));
            attribute.Set(TfToken(method), UsdTimeCode(2.0));
        } else {
            attribute.Set(TfToken(method));
        }
    };
    const auto matrix = [&](const char *name, const UsdPrim &driver,
                            const UsdPrim &weight) {
        const UsdPrim mover =
            stage->DefinePrim(SdfPath(std::string("/Asset/Rig/Movers/") + name),
                              TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.GetRelationship(TfToken("rigExec:transform"))
            .SetTargets({driver.GetPath()});
        mover.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        if (weight) {
            mover.CreateRelationship(TfToken("rigExec:weightObject"), false)
                .SetTargets({weight.GetPath()});
        }
    };
    if (options.skinOnly) {
        skin("L1", "classicLinear", false);
        return stage;
    }
    // The blend shapes' one channel, full on.
    VtVec3fArray raised = base;
    for (GfVec3f &point : raised) {
        point[2] += 1.0f;
    }
    stage->DefinePrim(SdfPath("/Asset/Raised"), TfToken("Points"))
        .CreateAttribute(TfToken("points"), SdfValueTypeNames->Point3fArray)
        .Set(raised);
    const UsdPrim input = stage->DefinePrim(
        SdfPath("/Asset/Rig/BlendInputs/Raise"), TfToken("RigExecBlendInput"));
    input.CreateAttribute(TfToken("inputs:weight"), SdfValueTypeNames->Float)
        .Set(1.0f);
    const UsdPrim sample =
        stage->DefinePrim(SdfPath("/Asset/Rig/BlendInputs/Raise/Full"),
                          TfToken("RigExecBlendSample"));
    sample
        .CreateAttribute(TfToken("rigExec:activation"),
                         SdfValueTypeNames->Float)
        .Set(1.0f);
    sample.CreateRelationship(TfToken("rigExec:targetPoints"))
        .SetTargets({SdfPath("/Asset/Raised.points")});
    input.CreateRelationship(TfToken("rigExec:samples"))
        .SetTargets({sample.GetPath()});
    const auto blend = [&](const char *name, const char *space) {
        const UsdPrim mover =
            stage->DefinePrim(SdfPath(std::string("/Asset/Rig/Movers/") + name),
                              TfToken("RigExecBlendShapeMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.CreateRelationship(TfToken("rigExec:moves")).SetTargets({target});
        mover.CreateRelationship(TfToken("rigExec:blendInputs"))
            .SetTargets({input.GetPath()});
        mover
            .CreateAttribute(TfToken("inputs:defaultWeight"),
                             SdfValueTypeNames->Float)
            .Set(1.0f);
        mover
            .CreateAttribute(TfToken("rigExec:deltaSpace"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(space));
    };
    // The gate's weight: points [0, 100), all in group 0.
    VtIntArray named(100);
    for (int i = 0; i < 100; ++i) {
        named[size_t(i)] = i;
    }
    const UsdPrim weight = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/Gate"),
                                             TfToken("RigExecStaticWeight"));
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
    // Authored last to first.
    if (options.surfaceFrameBlend) {
        blend("BS", "surfaceFrame");
    }
    blend("BT", "target");
    skin("D", "dualQuaternion", false);
    skin("L2", "classicLinear", true);
    skin("L1", "classicLinear", false);
    matrix("G1", still, UsdPrim());
    matrix("G0", moving, weight);
    matrix("F", still, UsdPrim());
    return stage;
}

/// MakeGroupBuildStage's program, built in \p mode with \p keep after
/// \p overrides were made the evaluator's standing interactive overrides.
BuiltProgram
BuildGroupStage(const GroupStageOptions &options,
                const std::vector<RigExecValueOverride> &overrides = {},
                RigExecBakedRoleMode mode = RigExecBakedRoleMode::Live,
                const std::set<SdfPath> &keep = {})
{
    BuiltProgram built;
    built.stage = MakeGroupBuildStage(options);
    built.evaluator = std::make_unique<RigExecRigEvaluator>(
        built.stage, SdfPath("/Asset/Rig"));
    std::vector<std::string> errors;
    CHECK(built.evaluator->Compile(&errors));
    built.evaluator->SetBakedRoleMode(mode, keep);
    if (!overrides.empty()) {
        built.evaluator->SetInteractiveOverrides(overrides);
    }
    std::vector<std::string> reasons;
    built.program = RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
    for (const std::string &reason : reasons) {
        std::printf("    not bakeable: %s\n", reason.c_str());
    }
    return built;
}

/// An attribute override on \p prim.
RigExecValueOverride
GroupOverride(const char *prim, const char *attribute, VtValue value)
{
    RigExecValueOverride o;
    o.prim = SdfPath(prim);
    o.attribute = TfToken(attribute);
    o.value = std::move(value);
    return o;
}

/// The chain of /Asset/Shape.points in \p B, or null.
const RigExecBakedProgramImpl::GeomChain *
GroupChain(const RigExecBakedProgramImpl &B, int *index = nullptr)
{
    for (size_t c = 0; c < B.chains.size(); ++c) {
        if (B.chains[c].target == SdfPath("/Asset/Shape.points")) {
            if (index) {
                *index = int(c);
            }
            return &B.chains[c];
        }
    }
    return nullptr;
}

/// The chain position of mover /Asset/Rig/Movers/\p name, or -1.
int
GroupPosition(const RigExecBakedProgramImpl::GeomChain &chain, const char *name)
{
    const SdfPath path(std::string("/Asset/Rig/Movers/") + name);
    for (size_t r = 0; r < chain.revisions.size(); ++r) {
        if (chain.revisions[r].moverPath == path) {
            return int(r);
        }
    }
    return -1;
}

/// Whether \p revision holds a pin of \p kind (and, for LeafToken, on its
/// skinning method or delta space holding \p token).
bool
HasPin(const RigExecBakedProgramImpl::GeomRevision &revision,
       RigExecBakedRolePin::Kind kind, const char *token = nullptr)
{
    for (const RigExecBakedRolePin &pin : revision.pins) {
        if (pin.kind == kind && (!token || pin.token == TfToken(token))) {
            return true;
        }
    }
    return false;
}

/// The vertex groups of the range steps revision \p id names, ascending.
std::vector<int>
GroupStepParts(const RigExecBakedProgramImpl &B, int id)
{
    std::vector<int> parts;
    for (const RigExecBakedStep &step : B.steps) {
        int part = -1;
        if (step.kind == RigExecBakedStepKind::OpChainRange &&
            RigExecBakedRevisionOfOpStep(B, step, &part) == id) {
            parts.push_back(part);
        }
    }
    std::sort(parts.begin(), parts.end());
    return parts;
}

/// The Live roles, gates, keys and steps of MakeGroupBuildStage: every
/// Matrix revision, all skins and the target blend are Range;
/// G0 writes group 0 alone and so has one group
/// step, and G1's group 5 reads the slot of F, the revision before G0; each
/// linear skin's key g is the union of its group's joint indices, cut at
/// the group bounds with no merge or geometry publication by a fuse.
/// The pins are the ones each role rests on, the methods and the
/// space are compiled rig keys, and the validator accepts the program.
void
TestARangeChainGetsItsRolesAndGates()
{
    using D = RigExecBakedSlotDomain;
    using K = RigExecBakedStepKind;
    using Pin = RigExecBakedRolePin::Kind;
    const BuiltProgram built = BuildGroupStage(GroupStageOptions());
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program);
    int c = -1;
    const RigExecBakedProgramImpl::GeomChain *chain = GroupChain(B, &c);
    CHECK(chain && chain->revisions.size() == 7 &&
          chain->groupBounds.size() == 11 && chain->groupPointCount == 10000);
    if (!chain || chain->revisions.size() != 7 ||
        chain->groupBounds.size() != 11) {
        return;
    }
    const int first = B.chainRevisionBegin[size_t(c)];
    const auto at = [&](const char *name) {
        return GroupPosition(*chain, name);
    };
    const int f = at("F"), g0 = at("G0"), g1 = at("G1"), l1 = at("L1"),
              l2 = at("L2"), dq = at("D"), bt = at("BT");
    CHECK(f >= 0 && g0 >= 0 && g1 >= 0 && l1 >= 0 && l2 >= 0 && dq >= 0 &&
          bt >= 0);
    if (f < 0 || g0 < 0 || g1 < 0 || l1 < 0 || l2 < 0 || dq < 0 || bt < 0) {
        return;
    }
    const auto &revisions = chain->revisions;
    for (const int r : {f, g0, g1, l1, l2, dq, bt}) {
        CHECK(B.revisionChunkCount[size_t(first + r)] == 10);
    }
    const std::vector<int> all = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    // The gate: group 0 alone, one group step, a join reading that group.
    const auto &gated = revisions[size_t(g0)];
    CHECK(gated.groupWritten ==
          std::vector<char>({1, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
    CHECK(GroupStepParts(B, first + g0) == std::vector<int>({0}));
    // Its gate rests on the weight's zero default; its blend arm pins
    // rigExec:weightBlend.
    CHECK(HasPin(gated, Pin::WeightDefaultZero) &&
          HasPin(gated, Pin::LeafToken) && gated.pins.size() == 2);
    for (const auto &pin : gated.pins) {
        CHECK(pin.kind != Pin::WeightDefaultZero ||
              pin.weightObject == gated.weightObject);
    }
    CHECK(RigExecBakedGroupSlot(B, first + g0, 0) ==
              B.revisionChunkBase[size_t(first + g0)] &&
          RigExecBakedGroupSlot(B, first + g0, 5) == -1);
    CHECK(gated.groups[0].own[0] && gated.groups[0].own[1] &&
          !gated.groups[5].own[0] && !gated.groups[5].own[1]);
    {
        const RigExecBakedStep &join =
            B.steps[size_t(B.revisionFuseStep[size_t(first + g0)])];
        // A chain's tail joins every revision: it reads more than these.
        CHECK((join.kind == RigExecBakedStepKind::OpChainTail ||
               DeclaredSlots(join.reads, D::RevisionOut) == 10) &&
              DeclaresSlot(join.reads, D::RevisionOut,
                           B.revisionChunkBase[size_t(first + g0)]));
    }
    // Every other Range revision writes every group; a skin runs as an op
    // chain member.
    for (const int r : {l1, l2, dq})
        CHECK(revisions[size_t(r)].opSkin);
    for (const int r : {f, g1, l1, l2, bt}) {
        if (!revisions[size_t(r)].OpNodes())
            CHECK(GroupStepParts(B, first + r) == all);
        CHECK(std::count(revisions[size_t(r)].groupWritten.begin(),
                         revisions[size_t(r)].groupWritten.end(),
                         char(1)) == 10);
    }
    for (const int r : {f, g1}) {
        CHECK(revisions[size_t(r)].pins.size() == 1 &&
              revisions[size_t(r)].pins[0].kind == Pin::LeafToken);
    }
    // G1 right after G0: its group 5 is F's (the version entering G0 passes
    // it through), its group 0 G0's.
    if (g1 == g0 + 1 && f == g0 - 1) {
        const auto &next = revisions[size_t(g1)];
        CHECK(next.enteringWriter[5] == f && next.enteringWriter[0] == g0);
        for (const RigExecBakedStep &step : B.steps) {
            int part = -1;
            if (step.kind != K::OpChainRange ||
                RigExecBakedRevisionOfOpStep(B, step, &part) != first + g1) {
                continue;
            }
            const int writer = part == 0 ? g0 : f;
            const int slot =
                RigExecBakedGroupSlot(B, first + writer, size_t(part));
            CHECK(slot >= 0 && DeclaresSlot(step.reads, D::RevisionOut, slot) &&
                  DeclaredSlots(step.reads, D::RevisionOut) == 1);
            CHECK(DeclaredSlots(step.reads, D::RevisionDone) == 0);
        }
        CHECK(RigExecBakedGroupSourceAt(B, c, size_t(g1), 5).slot ==
              RigExecBakedGroupSlot(B, first + f, 5));
    } else {
        ++failures;
        std::printf("FAIL group roles: the chain runs F %d, G0 %d, G1 %d\n", f,
                    g0, g1);
    }

    // The linear skins: Range, keyed by group, no merge, no fallback.
    for (const int r : {l1, l2}) {
        const auto &skin = revisions[size_t(r)];
        CHECK(skin.chunked && skin.chunks.size() == 10);
        CHECK(skin.partitionIndices.size() == (r == l1 ? 10000u : 20000u));
        CHECK(HasPin(skin, Pin::LeafToken, "classicLinear"));
        CHECK(std::count_if(skin.pins.begin(), skin.pins.end(),
                            [](const RigExecBakedRolePin &pin) {
                                return pin.kind == Pin::NoLayoutOverride;
                            }) == 3);
        if (skin.chunks.size() != 10) {
            continue;
        }
        for (size_t g = 0; g < 10; ++g) {
            const auto &chunk = skin.chunks[g];
            CHECK(chunk.begin == chain->groupBounds[g] &&
                  chunk.end == chain->groupBounds[g + 1]);
            CHECK(chunk.key == (r == l1 ? std::vector<int>({int(g)})
                                        : std::vector<int>({0, 1})));
        }
    }
    // The DQ summary reads group results and publishes no geometry.
    {
        const auto &skin = revisions[size_t(dq)];
        const int id = first + dq;
        const int base = B.revisionChunkBase[size_t(id)];
        CHECK(skin.chunked && skin.chunks.size() == 10);
        CHECK(B.revisionChunkCount[size_t(id)] == 10);
        CHECK(HasPin(skin, Pin::LeafToken, "dualQuaternion") &&
              skin.pins.size() == 4);
        for (size_t g = 0; g < 10 && skin.chunks.size() == 10; ++g) {
            CHECK(skin.chunks[g].key == std::vector<int>({int(g)}));
            CHECK(RigExecBakedGroupSlot(B, id, g) == base + int(g));
        }
        const RigExecBakedStep &fuse =
            B.steps[size_t(B.revisionFuseStep[size_t(id)])];
        for (int g = 0; g < 10 && skin.enteringWriter.size() == 10; ++g) {
            CHECK(DeclaresSlot(fuse.reads, D::RevisionOut, base + g));
        }
        CHECK(DeclaredSlots(fuse.writes, D::RevisionOut) == 0);
        CHECK(DeclaredSlots(fuse.reads, D::RevisionDone) == 0);
    }
    CHECK(HasPin(revisions[size_t(bt)], Pin::LeafToken, "target") &&
          !revisions[size_t(bt)].chunked);
    // The methods and the space are compiled rig keys.
    for (const char *path : {"/Asset/Rig/Movers/L1.rigExec:skinningMethod",
                             "/Asset/Rig/Movers/L2.rigExec:skinningMethod",
                             "/Asset/Rig/Movers/D.rigExec:skinningMethod",
                             "/Asset/Rig/Movers/BT.rigExec:deltaSpace"}) {
        CHECK(B.rebuild.count(SdfPath(path)) == 1);
    }
    CHECK(B.exportPinnedPaths.empty() &&
          built.program->GetExportPinnedPaths().empty());
    std::string error;
    CHECK(RigExecBakedValidateStepGraph(B, &error));
    if (!error.empty()) {
        std::printf("    %s\n", error.c_str());
    }
    std::printf("  group roles: %zu revisions, gate writes group 0 only\n",
                revisions.size());
}

/// A role a usable leaf chose by value follows the value Build reads: a
/// surface-frame blend is Whole with one chunk; an animated method makes
/// the skin Whole with no pin; an override standing on the method at Build
/// classifies by the override and pins it; one standing on the joint
/// indices makes the skin Whole; and an admitted upstream value on the
/// method is pinned to the value Build reads in Live mode.
void
TestARoleFollowsTheValueBuildReads()
{
    using Pin = RigExecBakedRolePin::Kind;
    const auto revision =
        [](const BuiltProgram &built,
           const char *name) -> const RigExecBakedProgramImpl::GeomRevision * {
        if (!built.program) {
            return nullptr;
        }
        const RigExecBakedProgramImpl::GeomChain *chain = GroupChain(
            rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
        const int r = chain ? GroupPosition(*chain, name) : -1;
        return r < 0 ? nullptr : &chain->revisions[size_t(r)];
    };
    {
        GroupStageOptions options;
        options.surfaceFrameBlend = true;
        const BuiltProgram built = BuildGroupStage(options);
        const auto *blend = revision(built, "BS");
        // A whole op member carrying its deltas on the surface frames.
        CHECK(blend && blend->opWhole && blend->opBlendSurfaceFrame &&
              blend->blendChunked &&
              HasPin(*blend, Pin::LeafToken, "surfaceFrame"));
    }
    {
        GroupStageOptions options;
        options.animatedMethod = true;
        const BuiltProgram built = BuildGroupStage(options);
        const auto *skin = revision(built, "L1");
        CHECK(skin && skin->opWhole && skin->pins.empty());
    }
    const char *l1 = "/Asset/Rig/Movers/L1";
    {
        const BuiltProgram built = BuildGroupStage(
            GroupStageOptions(),
            {GroupOverride(l1, "rigExec:skinningMethod",
                           VtValue(TfToken("dualQuaternion")))});
        const auto *skin = revision(built, "L1");
        CHECK(skin && HasPin(*skin, Pin::LeafToken, "dualQuaternion") &&
              HasPin(*skin, Pin::NoLayoutOverride));
        // The other linear skin is untouched.
        const auto *other = revision(built, "L2");
        CHECK(other);
    }
    {
        VtIntArray repainted(10000, 0);
        const BuiltProgram built = BuildGroupStage(
            GroupStageOptions(),
            {GroupOverride(l1, "rigExec:jointIndices", VtValue(repainted))});
        const auto *skin = revision(built, "L1");
        CHECK(skin && skin->opWhole);
    }
    {
        // Admitted by an Evaluate, then read by the next Build.
        BuiltProgram built = BuildGroupStage(GroupStageOptions());
        CHECK(built.evaluator != nullptr);
        if (!built.evaluator) {
            return;
        }
        built.evaluator->SetUpstreamInputs({GroupOverride(
            l1, "rigExec:skinningMethod", VtValue(TfToken("dualQuaternion")))});
        built.evaluator->Evaluate(UsdTimeCode(1.0));
        std::vector<std::string> reasons;
        built.program =
            RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
        const auto *skin = revision(built, "L1");
        CHECK(skin && HasPin(*skin, Pin::LeafToken, "dualQuaternion"));
        CHECK(built.program &&
              rigExec::RigExecBakedProgramAccess::StepGraph(*built.program)
                      .upstream.count(SdfPath(
                          "/Asset/Rig/Movers/L1.rigExec:skinningMethod")) == 1);
    }
    std::printf("  group roles by value: blend space, animated method, "
                "overrides and upstream\n");
}

/// An override naming a method no skin knows fails the compile.
void
TestALegacyChainPinsItsWholeSkin()
{
    GroupStageOptions options;
    options.skinOnly = true;
    const RigExecValueOverride unknown =
        GroupOverride("/Asset/Rig/Movers/L1", "rigExec:skinningMethod",
                      VtValue(TfToken("unsupported")));
    const BuiltProgram built = BuildGroupStage(options, {unknown});
    CHECK(built.program == nullptr);
}

/// RigExecBakedRolesStand after a run's own sample: true as built; false
/// while an override flips a Range skin's method, or one moves the gate's
/// default off 0; true again once they are lifted; false for a base of
/// another count than the groups were cut from.
void
TestTheRolesStandWhileTheirPinsHold()
{
    BuiltProgram built = BuildGroupStage(GroupStageOptions());
    CHECK(built.program != nullptr);
    if (!built.program) {
        return;
    }
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    const auto run = [&](const std::vector<RigExecValueOverride> &overrides) {
        if (overrides.empty()) {
            built.evaluator->ClearInteractiveOverrides();
        } else {
            built.evaluator->SetInteractiveOverrides(overrides);
        }
        CHECK(built.program->SetOverrides(overrides));
        RigExecRigPose pose;
        built.program->Run(UsdTimeCode(1.0), &pose);
        return RigExecBakedRolesStand(B);
    };
    CHECK(run({}));
    CHECK(!run({GroupOverride("/Asset/Rig/Movers/L1", "rigExec:skinningMethod",
                              VtValue(TfToken("dualQuaternion")))}));
    CHECK(run({}));
    CHECK(!run({GroupOverride("/Asset/Rig/Weights/Gate",
                              "rigExec:defaultWeight", VtValue(0.5f))}));
    CHECK(run({}));
    RigExecBakedProgramImpl::GeomChain *chain =
        const_cast<RigExecBakedProgramImpl::GeomChain *>(GroupChain(B));
    CHECK(chain && chain->haveBase && chain->sampledHaveBase);
    if (chain) {
        const size_t count = chain->groupPointCount;
        chain->groupPointCount = count + 1;
        CHECK(!RigExecBakedRolesStand(B));
        chain->groupPointCount = count;
        CHECK(RigExecBakedRolesStand(B));
    }
    std::printf("  roles stand: method, gate default and point count pins\n");
}

/// Export mode: the same groups, roles and gates as Live where every read
/// they rest on is a bakeable constant, and GetExportPinnedPaths holds
/// exactly those reads (each Range skin's method, element size and joint
/// indices, the gate weight's default), none of them admissible upstream.
/// A method in the keep-set leaves its skin Whole and unpinned; a gate
/// default in the keep-set leaves the gate off in Export and on in Live.
void
TestExportModeBakesOnlyConstants()
{
    const BuiltProgram live = BuildGroupStage(GroupStageOptions());
    const BuiltProgram exported =
        BuildGroupStage(GroupStageOptions(), {}, RigExecBakedRoleMode::Export);
    CHECK(live.program && exported.program);
    if (!live.program || !exported.program) {
        return;
    }
    const RigExecBakedProgramImpl &L =
        rigExec::RigExecBakedProgramAccess::StepGraph(*live.program);
    const RigExecBakedProgramImpl &E =
        rigExec::RigExecBakedProgramAccess::StepGraph(*exported.program);
    CHECK(E.roleMode == RigExecBakedRoleMode::Export);
    const auto *liveChain = GroupChain(L);
    const auto *exportChain = GroupChain(E);
    CHECK(liveChain && exportChain &&
          liveChain->groupBounds == exportChain->groupBounds &&
          liveChain->revisions.size() == exportChain->revisions.size());
    if (!liveChain || !exportChain ||
        liveChain->revisions.size() != exportChain->revisions.size()) {
        return;
    }
    for (size_t r = 0; r < liveChain->revisions.size(); ++r) {
        CHECK(liveChain->revisions[r].moverPath ==
              exportChain->revisions[r].moverPath);
        CHECK(liveChain->revisions[r].groupWritten ==
              exportChain->revisions[r].groupWritten);
    }
    const std::string movers = "/Asset/Rig/Movers/";
    std::set<SdfPath> expected;
    for (const char *skin : {"L1", "L2", "D"}) {
        for (const char *read :
             {"rigExec:skinningMethod", "rigExec:elementSize",
              "rigExec:jointIndices", "rigExec:jointWeights"}) {
            expected.insert(
                SdfPath(movers + skin).AppendProperty(TfToken(read)));
        }
    }
    expected.insert(SdfPath("/Asset/Rig/Weights/Gate.rigExec:defaultWeight"));
    for (const char *matrix : {"G1", "G0", "F"}) {
        expected.insert(SdfPath(movers + matrix)
                            .AppendProperty(TfToken("rigExec:weightBlend")));
    }
    // The blend op holds its dense target and activation as Build read them.
    expected.insert(SdfPath("/Asset/Raised.points"));
    expected.insert(
        SdfPath("/Asset/Rig/BlendInputs/Raise/Full.rigExec:activation"));
    CHECK(exported.program->GetExportPinnedPaths() == expected);
    if (exported.program->GetExportPinnedPaths() != expected) {
        for (const SdfPath &path : exported.program->GetExportPinnedPaths()) {
            std::printf("    pinned %s\n", path.GetText());
        }
    }
    const std::map<SdfPath, TfType> &admissible =
        exported.program->GetUpstreamAdmissible();
    for (const SdfPath &path : expected) {
        CHECK(admissible.count(path) == 0);
    }
    CHECK(live.program->GetExportPinnedPaths().empty());

    // The method kept listed: L1 is a whole op member with no pin, L2 stays
    // Range.
    const SdfPath method(movers + "L1.rigExec:skinningMethod");
    const BuiltProgram kept = BuildGroupStage(
        GroupStageOptions(), {}, RigExecBakedRoleMode::Export, {method});
    CHECK(kept.program != nullptr);
    if (kept.program) {
        const auto *chain = GroupChain(
            rigExec::RigExecBakedProgramAccess::StepGraph(*kept.program));
        const int l1 = chain ? GroupPosition(*chain, "L1") : -1;
        const int l2 = chain ? GroupPosition(*chain, "L2") : -1;
        CHECK(l1 >= 0 && l2 >= 0);
        if (l1 >= 0 && l2 >= 0) {
            CHECK(chain->revisions[size_t(l1)].opWhole &&
                  chain->revisions[size_t(l1)].pins.empty());
            CHECK(!chain->revisions[size_t(l2)].opWhole);
        }
        const std::set<SdfPath> &pinned = kept.program->GetExportPinnedPaths();
        CHECK(pinned.count(method) == 0 &&
              pinned.count(SdfPath(movers + "L1.rigExec:jointIndices")) == 0 &&
              pinned.count(SdfPath(movers + "L2.rigExec:skinningMethod")) == 1);
    }

    // A default the keep-set names (an admitted upstream or presentation
    // input): gated Live, ungated Export. A static weight's default cannot
    // be connected or animated, so the keep-set is what leaves it listed.
    const SdfPath gateDefault("/Asset/Rig/Weights/Gate.rigExec:defaultWeight");
    const BuiltProgram connectedLive = BuildGroupStage(GroupStageOptions());
    const BuiltProgram connectedExport = BuildGroupStage(
        GroupStageOptions(), {}, RigExecBakedRoleMode::Export, {gateDefault});
    CHECK(connectedLive.program && connectedExport.program);
    if (connectedLive.program && connectedExport.program) {
        const auto *a =
            GroupChain(rigExec::RigExecBakedProgramAccess::StepGraph(
                *connectedLive.program));
        const auto *b =
            GroupChain(rigExec::RigExecBakedProgramAccess::StepGraph(
                *connectedExport.program));
        const int ga = a ? GroupPosition(*a, "G0") : -1;
        const int gb = b ? GroupPosition(*b, "G0") : -1;
        CHECK(ga >= 0 && gb >= 0);
        if (ga >= 0 && gb >= 0) {
            CHECK(std::count(a->revisions[size_t(ga)].groupWritten.begin(),
                             a->revisions[size_t(ga)].groupWritten.end(),
                             char(1)) == 1);
            CHECK(std::count(b->revisions[size_t(gb)].groupWritten.begin(),
                             b->revisions[size_t(gb)].groupWritten.end(),
                             char(1)) == 10 &&
                  b->revisions[size_t(gb)].pins.size() == 1 &&
                  b->revisions[size_t(gb)].pins[0].kind ==
                      RigExecBakedRolePin::Kind::LeafToken);
        }
        CHECK(connectedExport.program->GetExportPinnedPaths().count(
                  gateDefault) == 0);
    }
    std::printf("  export roles: %zu pinned reads\n", expected.size());
}

/// A program's first run checks its pins against the sample its prologue
/// just took: an override placed after Build and before the first Run that
/// moves the gate's default off 0, or flips a Range skin's method, bails
/// that run (RoleFlip) before any step; one restating the built method runs.
void
TestAFreshProgramChecksItsPins()
{
    const RigExecValueOverride gate = GroupOverride(
        "/Asset/Rig/Weights/Gate", "rigExec:defaultWeight", VtValue(0.5f));
    const RigExecValueOverride dual =
        GroupOverride("/Asset/Rig/Movers/L1", "rigExec:skinningMethod",
                      VtValue(TfToken("dualQuaternion")));
    const RigExecValueOverride linear =
        GroupOverride("/Asset/Rig/Movers/L1", "rigExec:skinningMethod",
                      VtValue(TfToken("classicLinear")));
    const std::pair<RigExecValueOverride, bool> cases[] = {
        {gate, true}, {dual, true}, {linear, false}};
    for (const auto &[placed, flips] : cases) {
        const BuiltProgram built = BuildGroupStage(GroupStageOptions());
        CHECK(built.program != nullptr);
        if (!built.program) {
            continue;
        }
        built.evaluator->SetInteractiveOverrides({placed});
        CHECK(built.program->SetOverrides({placed}));
        RigExecRigPose pose;
        const bool ran = built.program->Run(UsdTimeCode(1.0), &pose);
        CHECK(ran == !flips);
        CHECK((built.program->GetLastBail() == RigExecBakedBail::RoleFlip) ==
              flips);
        // A bailed run ran no step: ChainInputs never took the base.
        const RigExecBakedProgramImpl::GeomChain *chain = GroupChain(
            rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
        CHECK(chain && chain->haveBase == !flips);
    }
    std::printf("  a fresh program checks its pins on its first run\n");
}

/// \p text as an in-memory stage.
UsdStageRefPtr
StageFromText(const char *text)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const bool imported = stage->GetRootLayer()->ImportFromString(text);
    CHECK(imported);
    return imported ? stage : UsdStageRefPtr();
}

/// \p stage's program built with RIGEXEC_BAKED_GROUP_VERTS at 2, so 8
/// points are cut into 4 groups, and with RIGEXEC_BAKED_GROUP_CAP at 1 when
/// \p whole; RIGEXEC_VERIFY_CHAIN_VERSIONS on otherwise.
BuiltProgram
BuildFourGroupStage(const UsdStageRefPtr &stage, bool whole)
{
    TfSetenv("RIGEXEC_BAKED_GROUP_VERTS", "2");
    TfSetenv(whole ? "RIGEXEC_BAKED_GROUP_CAP"
                   : "RIGEXEC_VERIFY_CHAIN_VERSIONS",
             "1");
    BuiltProgram built;
    built.stage = stage;
    if (stage) {
        built.evaluator =
            std::make_unique<RigExecRigEvaluator>(stage, FindRig(stage));
        std::vector<std::string> errors;
        std::vector<std::string> reasons;
        if (!built.evaluator->Compile(&errors)) {
            for (const std::string &error : errors) {
                std::printf("    compile: %s\n", error.c_str());
            }
        } else {
            built.program =
                RigExecBakedProgram::Build(built.evaluator.get(), &reasons);
        }
        for (const std::string &reason : reasons) {
            std::printf("    not bakeable: %s\n", reason.c_str());
        }
    }
    TfUnsetenv(whole ? "RIGEXEC_BAKED_GROUP_CAP"
                     : "RIGEXEC_VERIFY_CHAIN_VERSIONS");
    TfUnsetenv("RIGEXEC_BAKED_GROUP_VERTS");
    return built;
}

/// The chain index of \p mover in \p B's only chain, or -1.
int
ChainPositionOf(const RigExecBakedProgramImpl &B, const char *mover)
{
    if (B.chains.size() != 1) {
        return -1;
    }
    for (size_t r = 0; r < B.chains[0].revisions.size(); ++r) {
        if (B.chains[0].revisions[r].moverPath == SdfPath(mover)) {
            return int(r);
        }
    }
    return -1;
}

/// Shift, a full-strength matrix mover, then Blend, whose one sample reads
/// the chain's points as of Blend itself through a phase: a cycle through
/// the op chain head that looks that sample up, which the cycle handling
/// sets aside. The 8 base points move at frames 2 and 3.
const char *const kSetAsideChain = R"USDA(#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 3
)

def Scope "Asset"
{
    def RigExecRoot "Rig"
    {
        def RigExecControl "Still"
        {
            double avars:ty = 1
        }

        def Scope "BlendInputs"
        {
            def RigExecBlendInput "Self"
            {
                float inputs:weight = 0.5
                rel rigExec:samples = </Asset/Rig/BlendInputs/Self/Own>

                def RigExecBlendSample "Own"
                {
                    float rigExec:activation = 1
                    rel rigExec:targetPoints = </Asset/Geom/Body.points> (
                        rigExecReadPhase = "/Asset/Rig/Movers/Blend"
                    )
                }
            }
        }

        def Scope "Movers"
        {
            def RigExecBlendShapeMover "Blend" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float inputs:defaultWeight = 1
                rel rigExec:blendInputs = </Asset/Rig/BlendInputs/Self>
                rel rigExec:moves = </Asset/Geom/Body.points>
            }

            def RigExecMatrixMover "Shift" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float inputs:defaultWeight = 1
                rel rigExec:moves = </Asset/Geom/Body.points>
                rel rigExec:transform = </Asset/Rig/Still>
            }
        }
    }

    def Scope "Geom"
    {
        def Points "Body"
        {
            point3f[] points.timeSamples = {
                1: [(0, 0, 0), (1, 0, 0), (2, 0, 1), (3, 0, 2), (4, 1, 0), (5, 1, 1), (6, 1, 2), (7, 1, 0)],
                2: [(0, 0.5, 0), (1, 0.5, 0), (2, 0.5, 1), (3, 0.5, 2), (4, 1.5, 0), (5, 1.5, 1), (6, 1.5, 2), (7, 1.5, 0)],
                3: [(0, 1, 0), (1, 1, 0), (2, 1, 1), (3, 1, 2), (4, 2, 0), (5, 2, 1), (6, 2, 2), (7, 2, 0)],
            }
        }
    }
}
)USDA";

/// An op chain holding a member a cycle sets aside: over visits where the
/// base stands for one run and then moves ({1,2,2,3,3,1}), the chain's
/// points, every version, the diagnostics and the content-version judge
/// agree with the chain built whole.
void
TestASetAsideJoinFollowsTheBase()
{
    const BuiltProgram ranged =
        BuildFourGroupStage(StageFromText(kSetAsideChain), false);
    const BuiltProgram whole =
        BuildFourGroupStage(StageFromText(kSetAsideChain), true);
    CHECK(ranged.program != nullptr && whole.program != nullptr);
    if (!ranged.program || !whole.program) {
        return;
    }
    const RigExecBakedProgramImpl &R =
        rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
    const RigExecBakedProgramImpl &W =
        rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program);
    const int blend = ChainPositionOf(R, "/Asset/Rig/Movers/Blend");
    const int shift = ChainPositionOf(R, "/Asset/Rig/Movers/Shift");
    CHECK(shift == 0 && blend == 1);
    if (shift != 0 || blend != 1 || W.chains.size() != 1) {
        std::printf("FAIL set-aside chain: not built as the fixture "
                    "intends\n");
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = R.chains[0];
    CHECK(chain.groupBounds.size() == 5);
    // The set-aside blend is an op chain member.
    CHECK(chain.revisions[size_t(blend)].OpNodes());
    for (const double frame : {1.0, 2.0, 2.0, 3.0, 3.0, 1.0}) {
        RigExecRigPose rangedPose, wholePose;
        CHECK(ranged.program->Run(UsdTimeCode(frame), &rangedPose));
        CHECK(whole.program->Run(UsdTimeCode(frame), &wholePose));
        if (!SameBits(chain.result, W.chains[0].result)) {
            ++failures;
            std::printf("FAIL set-aside chain frame %g: the chain's points "
                        "differ from the chain built whole\n",
                        frame);
        }
        CHECK(EveryVersionAgrees(R, W));
        CHECK(rangedPose.diagnostics == wholePose.diagnostics);
    }
    CHECK(R.chainVersionMismatches == 0);
    std::printf(
        "  set-aside member: the op chain agrees with the chain built whole\n");
}

/// Shift, a full-strength matrix mover on an animated control; Pull, a
/// matrix mover weighted by a sphere measured against the points entering
/// it (a current-phase weight field); Raise, a target-space blend shape
/// whose dense sample is the chain's own points as of Shift (a phased
/// sample read); and Picked, a property mover reading point 5 of the chain
/// as of Pull (a cross-domain points read). Every read version is held in
/// Range group buffers, so each reader gathers.
const char *const kWholeReaderChain = R"USDA(#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 3
)

def Scope "Asset"
{
    def RigExecRoot "Rig"
    {
        def RigExecControl "Move"
        {
            double avars:tx.timeSamples = {
                1: 0.5,
                2: 1,
                3: 1.5,
            }
        }

        def RigExecControl "Lift"
        {
            double avars:ty = 0.25
        }

        def Scope "Channels"
        {
            custom float3 picked = (0, 0, 0)
        }

        def Scope "Weights"
        {
            def RigExecSphereWeight "Near"
            {
                float inputs:falloffMax = 3
                float inputs:falloffMin = 0
                uniform token rigExec:falloffProfile = "linear"
                rel rigExec:weightTarget = </Asset/Geom/Body.points> (
                    rigExecReadPhase = "preceding"
                )
            }
        }

        def Scope "BlendInputs"
        {
            def RigExecBlendInput "Raise"
            {
                float inputs:weight = 0.5
                rel rigExec:samples = </Asset/Rig/BlendInputs/Raise/Shifted>

                def RigExecBlendSample "Shifted"
                {
                    float rigExec:activation = 1
                    rel rigExec:targetPoints = </Asset/Geom/Body.points> (
                        rigExecReadPhase = "/Asset/Rig/Movers/Shift"
                    )
                }
            }
        }

        def Scope "Movers"
        {
            def RigExecVec3fMathMover "Picked" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float3 inputs:value = (99, 99, 99) (
                    rigExecInputElement = 5
                    rigExecReadPhase = "/Asset/Rig/Movers/Pull"
                )
                float3 inputs:value.connect = </Asset/Geom/Body.points>
                rel rigExec:moves = </Asset/Rig/Channels.picked>
                uniform token rigExec:operation = "add"
            }

            def RigExecBlendShapeMover "Raise" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float inputs:defaultWeight = 1
                rel rigExec:blendInputs = </Asset/Rig/BlendInputs/Raise>
                rel rigExec:moves = </Asset/Geom/Body.points>
            }

            def RigExecMatrixMover "Pull" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float inputs:defaultWeight = 1
                rel rigExec:moves = </Asset/Geom/Body.points>
                rel rigExec:transform = </Asset/Rig/Lift>
                rel rigExec:weightObject = </Asset/Rig/Weights/Near>
            }

            def RigExecMatrixMover "Shift" (
                prepend apiSchemas = ["RigExecMoverAPI"]
            )
            {
                float inputs:defaultWeight = 1
                rel rigExec:moves = </Asset/Geom/Body.points>
                rel rigExec:transform = </Asset/Rig/Move>
            }
        }
    }

    def Scope "Geom"
    {
        def Points "Body"
        {
            point3f[] points = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0.5), (1.5, 0, 1), (2, 0.5, 0), (2.5, 0.5, 0.5), (3, 0.5, 1), (3.5, 0.5, 0)]
        }
    }
}
)USDA";

/// Names each published property the two poses disagree on, with the bits
/// of the first differing float.
void
ReportMovedPropertyDifferences(double frame, const RigExecRigPose &ranged,
                               const RigExecRigPose &whole)
{
    const auto floatsOf = [](const VtValue &value) {
        std::vector<float> floats;
        if (value.IsHolding<VtArray<GfVec3f>>()) {
            for (const GfVec3f &v : value.UncheckedGet<VtArray<GfVec3f>>()) {
                floats.insert(floats.end(), {v[0], v[1], v[2]});
            }
        } else if (value.IsHolding<GfVec3f>()) {
            const GfVec3f &v = value.UncheckedGet<GfVec3f>();
            floats.assign({v[0], v[1], v[2]});
        } else if (value.IsHolding<VtArray<float>>()) {
            const VtArray<float> &a = value.UncheckedGet<VtArray<float>>();
            floats.assign(a.cbegin(), a.cend());
        } else if (value.IsHolding<float>()) {
            floats.assign({value.UncheckedGet<float>()});
        }
        return floats;
    };
    for (const auto &entry : ReadFrame(ranged).movedProperties) {
        const auto found = ReadFrame(whole).movedProperties.find(entry.first);
        if (found == ReadFrame(whole).movedProperties.end()) {
            std::printf("FAIL   frame %g: %s is published by the ranged "
                        "build only\n",
                        frame, entry.first.GetText());
            continue;
        }
        if (entry.second == found->second) {
            continue;
        }
        const std::vector<float> a = floatsOf(entry.second);
        const std::vector<float> b = floatsOf(found->second);
        std::printf("FAIL   frame %g: %s differs (%s, %zu and %zu floats)\n",
                    frame, entry.first.GetText(),
                    entry.second.GetTypeName().c_str(), a.size(), b.size());
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            uint32_t x = 0, y = 0;
            std::memcpy(&x, &a[i], sizeof(x));
            std::memcpy(&y, &b[i], sizeof(y));
            if (x != y) {
                std::printf("FAIL     float %zu: ranged %.9g (%08x) whole "
                            "%.9g (%08x)\n",
                            i, double(a[i]), unsigned(x), double(b[i]),
                            unsigned(y));
                break;
            }
        }
    }
    for (const auto &entry : ReadFrame(whole).movedProperties) {
        if (!ReadFrame(ranged).movedProperties.count(entry.first)) {
            std::printf("FAIL   frame %g: %s is published by the whole "
                        "build only\n",
                        frame, entry.first.GetText());
        }
    }
}

/// Whole readers after Range revisions: a current-phase weight field
/// gathers the version entering its mover into the field's own scratch, a
/// phased dense blend sample into its binding's, and a cross-domain points
/// read into a local binding's. Over {1,2,3,2,1,3} the chain's points,
/// every version, the published values (the picked point among them) and
/// the lines agree with the chain built whole. Bindings poison their gather
/// as they go, so a read that outlives its binding fails on every platform.
void
TestWholeReadersGatherAfterRangeRevisions()
{
    const BuiltProgram ranged =
        BuildFourGroupStage(StageFromText(kWholeReaderChain), false);
    const BuiltProgram whole =
        BuildFourGroupStage(StageFromText(kWholeReaderChain), true);
    CHECK(ranged.program != nullptr && whole.program != nullptr);
    if (!ranged.program || !whole.program) {
        return;
    }
    const RigExecBakedProgramImpl &R =
        rigExec::RigExecBakedProgramAccess::StepGraph(*ranged.program);
    const RigExecBakedProgramImpl &W =
        rigExec::RigExecBakedProgramAccess::StepGraph(*whole.program);
    const char *const movers[] = {"/Asset/Rig/Movers/Shift",
                                  "/Asset/Rig/Movers/Pull",
                                  "/Asset/Rig/Movers/Raise"};
    bool shaped = R.chains.size() == 1 && W.chains.size() == 1 &&
                  R.chains[0].groupBounds.size() == 5;
    // Raise reads its target through a phase, which its op member looks
    // up at the head.
    for (size_t r = 0; shaped && r < 3; ++r) {
        shaped = ChainPositionOf(R, movers[r]) == int(r);
    }
    CHECK(shaped);
    if (!shaped) {
        std::printf("FAIL whole readers: the chain is not built as the "
                    "fixture intends\n");
        return;
    }
    const RigExecBakedProgramImpl::GeomChain &chain = R.chains[0];
    const SdfPath picked("/Asset/Rig/Channels.picked");
    RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    for (const double frame : {1.0, 2.0, 3.0, 2.0, 1.0, 3.0}) {
        RigExecRigPose rangedPose, wholePose;
        CHECK(ranged.program->Run(UsdTimeCode(frame), &rangedPose));
        CHECK(whole.program->Run(UsdTimeCode(frame), &wholePose));
        // Shift's groups are buffers of their own: no version past the
        // base is one buffer, so every reader above gathered.
        const auto &groups = chain.revisions[0].groups;
        CHECK(groups.size() == 4 && groups[0].published.owner &&
              groups[0].published.owner != groups[1].published.owner);
        if (!SameBits(chain.result, W.chains[0].result)) {
            ++failures;
            std::printf("FAIL whole readers frame %g: the chain's points "
                        "differ from the chain built whole\n",
                        frame);
        }
        CHECK(EveryVersionAgrees(R, W));
        CHECK(ReadFrame(rangedPose).movedProperties.count(picked) == 1);
        CHECK(ReadFrame(rangedPose).movedProperties ==
              ReadFrame(wholePose).movedProperties);
        if (ReadFrame(rangedPose).movedProperties !=
            ReadFrame(wholePose).movedProperties) {
            ReportMovedPropertyDifferences(frame, rangedPose, wholePose);
        }
        CHECK(rangedPose.diagnostics == wholePose.diagnostics);
    }
    RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
    CHECK(R.chainVersionMismatches == 0);
    std::printf("  whole readers gather after Range revisions\n");
}

/// The cone table is built once and immutable after: BuildCones publishes a
/// new table rather than writing the one a frozen snapshot or an affected
/// index may share, and cones that never built answer an empty table.
void
TestTheConeTableIsPublishedOnce()
{
    const BuiltProgram built = BuildStage(MakeStackedChainStage());
    if (!built.program) {
        ++failures;
        std::printf("FAIL cone table: the stacked chain did not build\n");
        return;
    }
    // Build allocates the program non-const, and nothing else holds it.
    RigExecBakedProgramImpl &B = const_cast<RigExecBakedProgramImpl &>(
        rigExec::RigExecBakedProgramAccess::StepGraph(*built.program));
    const size_t clusters = B.clustering.clusters.size();
    CHECK(clusters > 0);
    CHECK(B.cones.cone != nullptr);
    CHECK(B.cones.Cone().size() == clusters);
    if (!B.cones.cone || B.cones.Cone().size() != clusters) {
        return;
    }
    // A holder of the table, as a snapshot or the bridge's index is.
    const std::shared_ptr<const std::vector<RigExecBakedClusterSet>> held =
        B.cones.cone;
    std::vector<std::vector<uint64_t>> words;
    for (const RigExecBakedClusterSet &cone : *held) {
        words.push_back(cone.words);
    }
    RigExecBakedBuildCones(&B);
    CHECK(B.cones.cone != nullptr);
    CHECK(B.cones.cone != held);
    // The holder's table is untouched, and the same program closes to the
    // same cones.
    CHECK(held->size() == clusters);
    CHECK(B.cones.Cone().size() == clusters);
    size_t differ = 0;
    for (size_t c = 0;
         c < clusters && c < held->size() && c < B.cones.Cone().size(); ++c) {
        differ += (*held)[c].words != words[c] ? 1 : 0;
        differ += B.cones.Cone()[c].words != words[c] ? 1 : 0;
    }
    CHECK(differ == 0);
    const RigExecBakedCones none{};
    CHECK(none.cone == nullptr);
    CHECK(none.Cone().empty());
    CHECK(&none.Cone() == &kRigExecBakedNoCones);
    std::printf("  the cone table of %zu cluster(s) is published once\n",
                clusters);
}

/// RIGEXEC_PROVIDER_PRUNE and RIGEXEC_VERIFY_PROVIDER_PRUNE set to \p on for
/// the scope's lifetime, then restored. Build reads both, so a program built
/// inside the scope is pruned (and judged) as asked.
struct PruneKnobs {
    explicit PruneKnobs(bool on)
        : prune(TfGetenv("RIGEXEC_PROVIDER_PRUNE")),
          verify(TfGetenv("RIGEXEC_VERIFY_PROVIDER_PRUNE"))
    {
        TfSetenv("RIGEXEC_PROVIDER_PRUNE", on ? "1" : "0");
        TfSetenv("RIGEXEC_VERIFY_PROVIDER_PRUNE", on ? "1" : "0");
    }
    ~PruneKnobs()
    {
        Restore("RIGEXEC_PROVIDER_PRUNE", prune);
        Restore("RIGEXEC_VERIFY_PROVIDER_PRUNE", verify);
    }
    static void Restore(const std::string &name, const std::string &saved)
    {
        if (saved.empty()) {
            TfUnsetenv(name);
        } else {
            TfSetenv(name, saved);
        }
    }
    std::string prune, verify;
};

/// Build prunes the provider steps no reader reaches and
/// no value moves: Biped_anim built with RIGEXEC_PROVIDER_PRUNE off and on
/// publishes the same generations, bit for bit, diagnostics included, over
/// frames 1, 2, 3, 2 and a three-step drag of M_Body's rz. The pruned
/// program lost exactly the steps it counts, its judge
/// (RIGEXEC_VERIFY_PROVIDER_PRUNE) found nothing, it kept no diagnostic root
/// besides the routed inputs, and each SpaceExpression step it kept writes a
/// value some step, ladder, cross-domain read or refresh reads. The contexts
/// that read one frame version share it and what they compute from it: no
/// two ops are one op on the same inputs, as some are without the pruning.
void
TestPruningKeepsEveryValue(const std::string &examplesDir)
{
    if (RigExecSampledOut("biped/Biped_anim.usda",
                          "TestPruningKeepsEveryValue")) {
        return;
    }
    const std::string path = examplesDir + "/biped/Biped_anim.usda";
    const SdfPath body("/Biped/Rig/Main/Shot/Aux/Controls/M_Body");
    struct PruneRun {
        UsdStageRefPtr stage;
        std::unique_ptr<RigExecRigEvaluator> evaluator;
        std::vector<RigExecRigPose> poses;
    };
    const auto run = [&](bool prune, PruneRun *out) {
        const PruneKnobs knobs(prune);
        out->stage = UsdStage::Open(path);
        CHECK(out->stage);
        if (!out->stage) {
            return;
        }
        out->evaluator = std::make_unique<RigExecRigEvaluator>(
            out->stage, FindRig(out->stage));
        std::vector<std::string> errors;
        CHECK(out->evaluator->Compile(&errors));
        for (const double frame : {1.0, 2.0, 3.0, 2.0}) {
            out->poses.push_back(out->evaluator->Evaluate(UsdTimeCode(frame)));
        }
        for (const double rz : {15.0, 30.0, 45.0}) {
            out->evaluator->SetInteractiveOverrides({RigExecValueOverride{
                body, TfToken(), TfToken("avars:rz"), VtValue(rz)}});
            out->poses.push_back(out->evaluator->Evaluate(UsdTimeCode(2.0)));
        }
        out->evaluator->ClearInteractiveOverrides();
        out->poses.push_back(out->evaluator->Evaluate(UsdTimeCode(2.0)));
    };
    PruneRun off, on;
    run(false, &off);
    run(true, &on);
    const bool built = off.evaluator && on.evaluator &&
                       off.evaluator->GetBakedProgram() &&
                       on.evaluator->GetBakedProgram();
    CHECK(built);
    if (!built) {
        return;
    }
    CHECK(off.poses.size() == on.poses.size());
    for (size_t i = 0; i < off.poses.size() && i < on.poses.size(); ++i) {
        CHECK(off.poses[i].valid && on.poses[i].valid);
        rigExecTest::ComparePose(
            &failures, "Biped_anim pruned, generation " + std::to_string(i),
            off.poses[i], on.poses[i]);
    }
    // Both answered from the program, so the comparison is the program's.
    CHECK(on.evaluator->GetBakedGenerationCount() > 0);
    CHECK(on.evaluator->GetBakedGenerationCount() ==
          off.evaluator->GetBakedGenerationCount());
    const RigExecBakedProgramImpl &U =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *off.evaluator->GetBakedProgram());
    const RigExecBakedProgramImpl &P =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *on.evaluator->GetBakedProgram());
    CHECK(U.providerStepsPruned == 0);
    CHECK(P.providerStepsPruned > 0);
    CHECK(P.providerPruneViolations == 0);
    CHECK(P.providerPruneRoots == 0);
    CHECK(P.steps.size() < U.steps.size());
    CHECK(P.steps.size() + P.providerStepsPruned == U.steps.size());
    CHECK(P.GetProviderProgram().routedInputs.size() ==
          U.GetProviderProgram().routedInputs.size());
    CHECK(P.opGraph->cycles == U.opGraph->cycles);
    const auto repeated = [](const RigExecBakedProgramImpl &B) {
        std::set<std::tuple<int, bool, uint32_t>> frames;
        for (const auto &input : B.providerFrameInputs) {
            frames.insert({input.slot, input.base, input.version});
        }
        size_t count = B.providerFrameInputs.size() - frames.size();
        std::set<std::tuple<int, SdfPath, bool, uint32_t, uint32_t,
                            std::vector<rigExec::RigExecValueId>>>
            seen;
        for (const auto &op : B.GetProviderProgram().ops) {
            if (op.xforms.empty() &&
                !seen.insert({int(op.kind), op.owner, op.scaleAvars,
                              op.affineKind, op.affineTargets, op.inputs})
                     .second) {
                ++count;
            }
        }
        return count;
    };
    CHECK(repeated(U) > 0);
    CHECK(repeated(P) == 0);
    // Every written SpaceValue of a kept step has a reader or is a root.
    std::vector<char> read(P.GetProviderProgram().valueKeys.size(), 0);
    const auto mark = [&read](int64_t id) {
        if (id >= 0 && uint64_t(id) < read.size()) {
            read[size_t(id)] = 1;
        }
    };
    for (const RigExecBakedStep &step : P.steps) {
        for (const RigExecBakedSlotRange &range : step.reads) {
            if (range.domain == RigExecBakedSlotDomain::SpaceValue) {
                for (uint32_t id = range.begin; id < range.end; ++id) {
                    mark(int64_t(id));
                }
            }
        }
    }
    for (const auto &ladder : P.ladders) {
        for (const int id : ladder.spaceValues) {
            mark(id);
        }
    }
    for (const auto &crossRead : P.crossDomainReads) {
        mark(crossRead.spaceValue);
    }
    for (const auto &refresh : P.providerRefreshes) {
        mark(int64_t(refresh.baseValue));
        mark(int64_t(refresh.currentValue));
    }
    size_t kept = 0, unread = 0;
    for (const RigExecBakedStep &step : P.steps) {
        // A routed input is a root: its body may publish a diagnostic.
        const RigExecBakedStepIdentity identity =
            RigExecBakedIdentityOf(P, step);
        if (identity.kind != RigExecBakedOpOriginKind::SpaceExpression ||
            identity.part == 3) {
            continue;
        }
        ++kept;
        for (const RigExecBakedSlotRange &range : step.writes) {
            if (range.domain != RigExecBakedSlotDomain::SpaceValue) {
                continue;
            }
            for (uint32_t id = range.begin; id < range.end; ++id) {
                if (id >= read.size() || !read[id]) {
                    ++unread;
                    std::printf("FAIL pruned step %s writes an unread "
                                "value\n",
                                step.label.c_str());
                }
            }
        }
    }
    CHECK(kept > 0);
    CHECK(unread == 0);
    std::printf("  provider pruning on Biped_anim: %zu of %zu steps "
                "pruned, %zu routed inputs, %zu other roots\n",
                P.providerStepsPruned, U.steps.size(),
                P.GetProviderProgram().routedInputs.size(),
                P.providerPruneRoots);
}

/// A connection authored on an attribute whose provider leaf the program
/// pruned rebuilds the program as it does with pruning off: Build keeps the
/// pruned attribute among the paths whose non-value edits invalidate it.
/// The driver's rest:tx has a spec before the compile, so the edit changes
/// only its connection list.
void
TestAnEditOnAPrunedAttributeStillRebuilds()
{
    const SdfPath driver("/Asset/Rig/Driver");
    const SdfPath restTx = driver.AppendProperty(TfToken("rest:tx"));
    struct Outcome {
        bool sampled = false, compiled = false;
        size_t builds = 0;
        bool digestMoved = false;
        RigExecRigPose pose;
    };
    const auto run = [&](bool prune) {
        Outcome out;
        const PruneKnobs knobs(prune);
        const UsdStageRefPtr stage = MakeStackedChainStage();
        const UsdPrim prim = stage->GetPrimAtPath(driver);
        const UsdAttribute rest = prim.GetAttribute(TfToken("rest:tx"));
        CHECK(rest && rest.Set(0.0));
        const UsdAttribute source = prim.CreateAttribute(
            TfToken("inputs:restDriver"), SdfValueTypeNames->Double);
        CHECK(source.Set(0.5));
        RigExecRigEvaluator rig(stage, SdfPath("/Asset/Rig"));
        std::vector<std::string> errors;
        out.compiled = rig.Compile(&errors);
        CHECK(out.compiled);
        CHECK(rig.Evaluate(UsdTimeCode(1.0)).valid);
        const RigExecBakedProgram *program = rig.GetBakedProgram();
        CHECK(program != nullptr);
        if (!program) {
            return out;
        }
        for (const auto &leaf :
             rigExec::RigExecBakedProgramAccess::StepGraph(*program)
                 .GetProviderProgram()
                 .sampled) {
            out.sampled = out.sampled || leaf.attribute == restTx;
        }
        const size_t builds = rig.GetBakedProgramBuildCount();
        const size_t digest = rig.GetCompiledRigSignature();
        CHECK(rest.SetConnections({source.GetPath()}));
        out.pose = rig.Evaluate(UsdTimeCode(1.0));
        CHECK(out.pose.valid);
        out.builds = rig.GetBakedProgramBuildCount() - builds;
        out.digestMoved = rig.GetCompiledRigSignature() != digest;
        return out;
    };
    const Outcome off = run(false);
    const Outcome on = run(true);
    // The leaf exists unpruned and is gone pruned: the edit lands on a
    // pruned attribute.
    CHECK(off.sampled);
    CHECK(!on.sampled);
    CHECK(off.builds > 0);
    CHECK(on.builds == off.builds);
    CHECK(on.digestMoved == off.digestMoved);
    if (off.compiled && on.compiled) {
        rigExecTest::ComparePose(&failures, "a connection on a pruned rest:tx",
                                 off.pose, on.pose);
    }
    std::printf("  a connection on a pruned rest:tx rebuilt %zu time(s); "
                "binding digest %s\n",
                on.builds, on.digestMoved ? "moved" : "held");
}

} // namespace

int
main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0); // DEBUG-UNBUFFERED
    if (argc < 2) {
        std::printf("usage: testRigExecBakedSchedule <examplesDir>\n");
        return 2;
    }
    const std::string examplesDir = argv[1];
    const std::string resources = SchemaResourceDir(examplesDir);
    if (PlugRegistry::GetInstance().RegisterPlugins(resources).empty()) {
        std::printf("FATAL: no schema plugin found at %s\n", resources.c_str());
        return 2;
    }
    TestTheModeIsTheOneTheEnvironmentAsked();
    TestIndexedQueriesMatchExhaustiveWitnesses();
    // The example sample skips the biped stages; see rigExecExampleSample.h.
    const bool bipeds =
        !RigExecSampledOut("biped/Biped.usda", "the biped cases");
    const BuiltProgram biped =
        bipeds ? Build(examplesDir + "/biped/Biped.usda") : BuiltProgram();
    const BuiltProgram animated =
        bipeds ? Build(examplesDir + "/biped/Biped_anim.usda") : BuiltProgram();
    const BuiltProgram spider =
        Build(examplesDir + "/spider_legs_assembly_ref.usda");
    // Three revisions on one chain, which no example stage has and which
    // every rule about reading a chain's running value needs.
    const BuiltProgram stacked = BuildStage(MakeStackedChainStage());
    // Two SOLVER commits on one pose slot, which no example stage has and
    // which the storage rules below are otherwise vacuous about.
    const BuiltProgram stackedSolvers = BuildStage(MakeStackedSolversStage());
    if (bipeds)
        TestTheGraphDescribesTheProgram(biped, "Biped");
    if (bipeds)
        TestTheGraphDescribesTheProgram(animated, "Biped_anim");
    TestTheGraphDescribesTheProgram(spider, "spider_legs");
    TestTheGraphDescribesTheProgram(stacked, "stacked_revisions");
    TestTheGraphDescribesTheProgram(stackedSolvers, "stacked_solvers");
    if (bipeds)
        TestTheValidatorAcceptsTheProgram(biped, "Biped");
    if (bipeds)
        TestTheValidatorAcceptsTheProgram(animated, "Biped_anim");
    TestTheValidatorAcceptsTheProgram(spider, "spider_legs");
    TestTheValidatorAcceptsTheProgram(stacked, "stacked_revisions");
    TestTheValidatorAcceptsTheProgram(stackedSolvers, "stacked_solvers");
    TestTheValidatorAcceptsTheProgram(
        Build(examplesDir + "/04_BlendShapeFace.usda"), "04_BlendShapeFace");
    TestTheValidatorAcceptsTheProgram(
        Build(examplesDir + "/../tests/fixtures/oneloop_cross_domain.usda"),
        "oneloop_cross_domain");
    {
        // Rigs with blends, whose input aggregates are produced in the graph.
        const std::pair<std::string, const char *> blends[] = {
            {examplesDir + "/03_IkFkBlendClamp.usda", "03_IkFkBlendClamp"},
            {examplesDir + "/ArmRig.usda", "ArmRig"},
            {examplesDir + "/../tests/fixtures/oneloop_cross_domain.usda",
             "oneloop_cross_domain"},
        };
        for (const auto &[path, name] : blends) {
            const BuiltProgram built = Build(path);
            TestTheGraphDescribesTheProgram(built, name);
            TestTheValidatorAcceptsTheProgram(built, name);
        }
    }
    TestVerifierComparesExactSkinTopologyContent();
    TestFrozenSparseRawLayoutDigest();
    TestVerifierRestoresAdoptedLayoutsAndBlendCaches();
    TestVerifierRestoresInputsAndChecksSelectedWork();
    TestTheValidatorRejectsAMalformedGraph();
    if (bipeds)
        TestTheHeadValidatorRejectsAMalformedTier(biped);
    TestAPlacementReadNeedsItsVolumesStep();
    TestTheValidatorRejectsALaterPoseVersion();
    TestTheValidatorRejectsABadFrameRecord(examplesDir + "/../tests/fixtures");
    TestTheValidatorRejectsABadSolverRecord(examplesDir + "/../tests/fixtures");
    {
        // The chain fixtures: one revision per chain (Biped, spider_legs),
        // three on one chain (stacked_revisions), many stacked chains
        // (Biped_stack), current-phase weights over a skinned chain
        // (oneloop_cross_domain, computed_weights), and blend shapes
        // (04_BlendShapeFace).
        const std::string fixtures = examplesDir + "/../tests/fixtures";
        const BuiltProgram bipedStack =
            bipeds ? Build(examplesDir + "/biped/Biped_stack.usda")
                   : BuiltProgram();
        const BuiltProgram face =
            Build(examplesDir + "/04_BlendShapeFace.usda");
        const BuiltProgram crossDomain =
            Build(fixtures + "/oneloop_cross_domain.usda");
        const BuiltProgram computedWeights =
            Build(fixtures + "/computed_weights.usda");
        const std::pair<const BuiltProgram *, const char *> chains[] = {
            {&biped, "Biped"},
            {&spider, "spider_legs"},
            {&stacked, "stacked_revisions"},
            {&bipedStack, "Biped_stack"},
            {&face, "04_BlendShapeFace"},
            {&crossDomain, "oneloop_cross_domain"},
            {&computedWeights, "computed_weights"},
        };
        for (const auto &[built, name] : chains) {
            if (!bipeds && (built == &biped || built == &bipedStack)) {
                continue;
            }
            TestEachChainReaderBindsOneVersion(*built, name);
            TestThePointVersionsKeepTheOrder(*built, name);
        }
    }
    TestASwitchCycleIsDetectedNotEmitted();
    if (bipeds)
        TestTheClusteringIsSound(biped, "Biped");
    TestTheClusteringIsSound(spider, "spider_legs");
    TestTheClusteringIsSound(stacked, "stacked_revisions");
    TestTheClusteringIsSound(stackedSolvers, "stacked_solvers");
    if (bipeds)
        TestTheConeClosuresAreSound(biped, "Biped");
    TestTheConeClosuresAreSound(spider, "spider_legs");
    TestTheConeClosuresAreSound(stacked, "stacked_revisions");
    TestTheConeClosuresAreSound(stackedSolvers, "stacked_solvers");
    if (bipeds)
        TestEveryPoseWriteHasItsOwnStorage(biped, "Biped");
    TestEveryPoseWriteHasItsOwnStorage(spider, "spider_legs");
    TestEveryPoseWriteHasItsOwnStorage(stacked, "stacked_revisions");
    TestEveryPoseWriteHasItsOwnStorage(stackedSolvers, "stacked_solvers");
    if (bipeds)
        TestTheReportIsDeterministic(examplesDir + "/biped/Biped.usda");
    TestTheInfluenceValidityCheckRejectsWhatTheAssemblerRejects();
    if (bipeds)
        TestThePartitionIsCutOnlyWhereItPays(biped, "Biped");
    TestThePartitionIsCutOnlyWhereItPays(spider, "spider_legs");
    if (bipeds) {
        TestTheVertexPartitionCoversEveryVertexOnce(
            examplesDir + "/biped/Biped.usda", "Biped", /*report=*/true);
    }
    TestTheVertexPartitionCoversEveryVertexOnce(
        examplesDir + "/spider_legs_assembly_ref.usda", "spider_legs",
        /*report=*/false);
    if (bipeds) {
        TestARejectedSkinPacketPassesThroughLikeTheDynamicPath(
            examplesDir + "/biped/Biped.usda", "a non-finite defaultWeight",
            TfToken("inputs:defaultWeight"), VtValue(std::nanf("")), true);
    }
    if (bipeds) {
        TestARejectedSkinPacketPassesThroughLikeTheDynamicPath(
            examplesDir + "/biped/Biped.usda", "a non-finite jointWeight",
            TfToken("rigExec:jointWeights"), VtValue(VtFloatArray()), true);
    }
    if (bipeds) {
        TestADualQuaternionSkinChunksLikeTheDynamicPath(examplesDir +
                                                        "/biped/Biped.usda");
    }
    {
        // Chunked revisions: a fuse reads several chunks of its own, and in
        // oneloop_cross_domain the smooth reads the version a chunked skin's
        // fuse left.
        if (bipeds) {
            const BuiltProgram chunked =
                Build(examplesDir + "/biped/Biped.usda");
            TestEachChainReaderBindsOneVersion(chunked, "Biped (chunked)");
            TestThePointVersionsKeepTheOrder(chunked, "Biped (chunked)");
        }
        const BuiltProgram crossDomain =
            Build(examplesDir + "/../tests/fixtures/oneloop_cross_domain.usda");
        TestEachChainReaderBindsOneVersion(crossDomain,
                                           "oneloop_cross_domain (chunked)");
        TestThePointVersionsKeepTheOrder(crossDomain,
                                         "oneloop_cross_domain (chunked)");
        // The one shape where speculative chunks read version r > 0 and a
        // fuse's own RevisionOut read spans several buffers.
        if (bipeds) {
            const BuiltProgram bipedStack =
                Build(examplesDir + "/biped/Biped_stack.usda");
            TestEachChainReaderBindsOneVersion(bipedStack,
                                               "Biped_stack (chunked)");
            TestThePointVersionsKeepTheOrder(bipedStack,
                                             "Biped_stack (chunked)");
        }
    }
    {
        // Range-pipelined point chains: a chain above the vertex target cut
        // into ranges, its Matrix revisions run as one step per range and a
        // join. The count comes from the default value, or from the earliest
        // sample when there is none.
        const BuiltProgram ranged =
            BuildStage(MakeRangeChainStage(10000, false, false));
        const BuiltProgram sampled =
            BuildStage(MakeRangeChainStage(10000, false, false, true));
        TestARangeChainIsCutIntoRanges(ranged, "range_chain");
        TestARangeChainIsCutIntoRanges(sampled, "range_chain (samples only)");
        TestTheGraphDescribesTheProgram(ranged, "range_chain");
        TestTheValidatorAcceptsTheProgram(ranged, "range_chain");
        TestEachChainReaderBindsOneVersion(ranged, "range_chain");
        TestThePointVersionsKeepTheOrder(ranged, "range_chain");
        TestTheClusteringIsSound(ranged, "range_chain");
        TestTheConeClosuresAreSound(ranged, "range_chain");
        TestTheValidatorRejectsABrokenRangeChain();
        TestARangeChainCutsOffUnmovedRanges();
        TestRangeJoinsKeepTheLineOrder();
    }
    {
        // Per-group range chains: group steps, Whole fuses, joins and their
        // keys against the chain built whole, and the groups each move
        // reruns.
        TestGroupChainsMatchTheWholeChain();
        TestASmoothGroupReadsItsHalo();
        TestADeltaMushGroupReadsItsRegion();
        TestGroupStepsRunOnlyMovedGroups();
        TestARebuildAdoptsAGroupChain();
    }
    {
        // Build: vertex groups, roles, gates and pins of a range
        // chain, and the step graph they declare.
        const BuiltProgram grouped = BuildGroupStage(GroupStageOptions());
        TestTheGraphDescribesTheProgram(grouped, "group_chain");
        TestTheValidatorAcceptsTheProgram(grouped, "group_chain");
        TestEachChainReaderBindsOneVersion(grouped, "group_chain");
        TestThePointVersionsKeepTheOrder(grouped, "group_chain");
        TestARangeChainGetsItsRolesAndGates();
        TestARoleFollowsTheValueBuildReads();
        TestALegacyChainPinsItsWholeSkin();
        TestTheRolesStandWhileTheirPinsHold();
        TestAFreshProgramChecksItsPins();
        TestExportModeBakesOnlyConstants();
    }
    // Chain buffers flip rather than copy, and point values key by content
    // version: buffer selection across a failure, a version an unmoved edit
    // keeps, and versions carried across a rebuild.
    TestTheVerifierComparesTheVersions();
    TestTheVerifierRestoresTheChainInputVersion();
    TestUnmovedPointsKeepTheirVersion();
    // RevisionStatic's weight field reused by its packet's revision and
    // keyed, with the envelope, by content version.
    TestTheWeightOverlayIsReusedByVersion();
    TestADefaultOnlyMoveResolvesTheWeightField();
    {
        const std::string fixtures = examplesDir + "/../tests/fixtures";
        size_t kept = 0;
        for (const char *stage : {"oneloop_two_limbs.usda"}) {
            kept += TestARebuildKeepsItsPointVersions(fixtures + "/" + stage,
                                                      stage);
        }
        (void)kept;
    }
    if (bipeds) {
        TestTheDerivedCompareAgreesWithTheElementwiseOne(examplesDir +
                                                         "/biped/Biped.usda");
    }
    if (bipeds) {
        TestARebuiltProgramKeepsItsRunState(examplesDir + "/biped/Biped.usda",
                                            "Biped");
    }
    TestARebuiltProgramKeepsItsRunState(examplesDir + "/04_BlendShapeFace.usda",
                                        "04_BlendShapeFace");
    if (bipeds) {
        TestARecompiledRigStillAgreesWithTheDynamicPath(
            examplesDir + "/biped/Biped.usda", "Biped");
    }
    TestARecompiledRigStillAgreesWithTheDynamicPath(
        examplesDir + "/04_BlendShapeFace.usda", "04_BlendShapeFace");
    if (bipeds) {
        TestARepeatedTimeReExecutesNothing(examplesDir + "/biped/Biped.usda",
                                           "Biped");
    }
    TestARepeatedTimeReExecutesNothing(
        examplesDir + "/spider_legs_assembly_ref.usda", "spider_legs");
    if (bipeds) {
        TestADragReturnedToItsValueExecutesNothing(
            examplesDir + "/biped/Biped.usda",
            SdfPath("/Biped/Rig/Main/Shot/Aux/Controls/M_Body"),
            TfToken("avars:ty"));
    }
    if (bipeds) {
        TestAConstraintDragRunsOnlyItsCone(
            examplesDir + "/biped/Biped.usda",
            SdfPath("/Biped/Rig/Movers/twist_aims/elbowTwist_l_def_aim"),
            TfToken("inputs:defaultWeight"));
    }
    if (bipeds) {
        TestALeafControlDragRunsOnlyItsCone(
            examplesDir + "/biped/Biped.usda",
            SdfPath("/Biped/Rig/Main/Shot/Aux/Controls/M_Body/M_Torso/"
                    "M_Chest/M_ChestTop/L_Shldr/L_UpArmSwing/L_UpArm/"
                    "L_LoArm/L_Hand"),
            TfToken("avars:rz"));
    }
    {
        // Chains cut into vertex groups: the status step's gather, whole
        // readers, weight-field sharing, adoption across a renumbering, and
        // the Range-skin judge.
        TestTheChainStatusKeepsAnUnmovedResult();
        TestTheWeightFieldIsSharedNotCopied();
        TestAnAdoptedRangeChainRemapsItsGroupIds();
        TestARangeSkinAgreesWithTheJudge();
        TestASetAsideJoinFollowsTheBase();
        TestWholeReadersGatherAfterRangeRevisions();
    }
    if (bipeds)
        TestTheLiveGrainFollowsTheMachine(examplesDir + "/biped/Biped.usda");
    // The shared cone table.
    TestTheConeTableIsPublishedOnce();
    {
        // Provider steps no reader reaches are pruned at Build, and no
        // value, diagnostic or rebuild moves with them.
        TestPruningKeepsEveryValue(examplesDir);
        TestAnEditOnAPrunedAttributeStillRebuilds();
    }
    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("testRigExecBakedSchedule: all tests passed\n");
    return 0;
}
