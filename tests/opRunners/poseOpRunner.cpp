#include "poseOpRunner.h"

#include "rigExec/api/compile.h"
#include "rigExec/api/types.h"
#include "rigExec/internal/solverKernels.h"
#include "rigExecMath/ribbonFramesKernel.h"
#include "rigExecMath/solvers.h"

namespace rigExec {

namespace {

bool
Fail(std::string *error, const std::string &message)
{
    if (error)
        *error = message;
    return false;
}

/// Writes into the built nodes; builds first when there are none, and
/// rebuilds once when the write refused settings that moved.
template <class Add, class Write>
bool
Ready(RigExecPoseOpRunner &runner, bool built, const Add &add,
      const Write &write, std::string *error)
{
    std::string moved;
    if (built && write(&moved))
        return true;
    runner.evaluator.reset();
    RigExecRigDescBuilder builder;
    if (!add(builder))
        return false;
    const auto desc = builder.Build(error);
    const auto program =
        desc ? RigExecCompile(*desc, runner.compile, error) : nullptr;
    runner.evaluator =
        program ? RigExecEvaluator::Create(program, runner.evaluate, error)
                : nullptr;
    return runner.evaluator && write(error);
}

using RealRest = std::array<RrVec3r, 4>;

void
RebaseLiveReal(const RigExecSolverRecord &s, std::vector<RrPointFrame> *frames,
               std::vector<RealRest> *rests)
{
    std::vector<RealRest> jointRests;
    for (const RigExecSolverRest &rest : s.jointRests)
        jointRests.push_back(rest);
    RigExecRebaseFramesKernel<RrVec3f, RrVec3r>(
        [&](size_t k) -> const RealRest * {
            return k < jointRests.size() && k < s.restIsLive.size() &&
                           s.restIsLive[k]
                       ? &jointRests[k]
                       : nullptr;
        },
        frames, rests);
}

void
PublishReal(const std::vector<RrPointFrame> &frames,
            const std::vector<RealRest> &rests, RigExecPointFrameArray *output)
{
    for (const RrPointFrame &frame : frames)
        output->frames.push_back(RigExecToGf(frame));
    for (const RealRest &rest : rests)
        output->rests.push_back(RigExecLandmarksToGf(rest));
}

} // namespace

bool
RigExecReferenceSolve(const RigExecSolverRecord &s,
                      const RigExecSolverInputs &input,
                      RigExecSolverWorkspace *workspace,
                      RigExecPointFrameArray *output, std::string *error)
{
    const bool ik = s.kind == RigExecSolverKind::TwoBoneIk;
    const bool twist = s.kind == RigExecSolverKind::TwistDistribution;
    const bool ribbon = s.kind == RigExecSolverKind::Ribbon;
    const bool spline = s.kind == RigExecSolverKind::SplineIk;
    output->frames.clear();
    output->rests.clear();
    if (s.degenerate)
        return true;
    if (twist) {
        const std::vector<RigExecReal> weights(s.twistWeights.begin(),
                                               s.twistWeights.end());
        std::vector<RrPointFrame> frames = RigExecDistributeTwist(
            RigExecToRr(input.root), RigExecToRr(input.end), s.twistStartRest,
            s.twistEndRest, weights, RigExecToReal(input.twistTurns));
        std::vector<RealRest> rests(frames.size(), s.twistStartRest);
        RebaseLiveReal(s, &frames, &rests);
        PublishReal(frames, rests, output);
        return true;
    }
    if (ribbon) {
        const std::vector<RrVec3f> posed = RigExecRrPoints(input.ribbonPoints);
        const std::vector<RrVec3f> rest = RigExecRrPoints(s.ribbonRestPoints);
        std::vector<RrPointFrame> frames;
        std::vector<RealRest> rests;
        RigExecSampleRibbonFramesKernel<RrVec3f, RrVec3r>(
            posed.data(), posed.size(), rest.data(), rest.size(),
            s.ribbonSamples, &frames, &rests);
        RebaseLiveReal(s, &frames, &rests);
        PublishReal(frames, rests, output);
        return true;
    }
    if (s.kind == RigExecSolverKind::Skeleton2d) {
        // Rests and outputs in rigExec:joints order; the kernel runs in solve
        // order, in the start frame's plane. A failed solve publishes every
        // bone's setup frame (no deformation) and says why.
        const size_t n = s.bone2dOrder.size();
        if (s.jointRests.size() != n || s.bone2dSetup.size() != n ||
            input.bone2dChannels.size() != n ||
            input.controls.size() != s.controlRests.size()) {
            if (error)
                *error = kRigExecSkeleton2dCountsDiffer;
            return false;
        }
        const RigExecSkeleton2dStatic extra = RigExecSkeleton2dStaticOf(
            s.bone2dSpaceSources, s.bone2dTargetCandidates, s.jointGroups,
            s.jointGroupMembers);
        std::vector<RealRest> posed, externalRests, rests;
        for (const RigExecPointFrame &control : input.controls)
            posed.push_back(RigExecLandmarksToRr(control.points));
        for (const RigExecSolverRest &rest : s.controlRests)
            externalRests.push_back(rest);
        for (const RigExecSolverRest &rest : s.jointRests)
            rests.push_back(rest);
        const RealRest startRest = s.startRest;
        const RealRest startPose = RigExecLandmarksToRr(input.start.points);
        RigExecSkeleton2dLandmarkInputs<RealRest> frames;
        if (s.hasStart) {
            frames.startRest = &startRest;
            frames.startPose = &startPose;
        }
        frames.externalRests = externalRests.data();
        frames.externalPoses = posed.data();
        frames.externalCount = posed.size();
        const std::vector<RigExecReal> selectors(input.bone2dSelectors.begin(),
                                                 input.bone2dSelectors.end());
        const std::vector<RigExecReal> groupSelectors(
            input.jointGroupSelectors.begin(), input.jointGroupSelectors.end());
        frames.selectors = selectors.data();
        frames.selectorCount = selectors.size();
        frames.groupSelectors = groupSelectors.data();
        frames.groupSelectorCount = groupSelectors.size();
        std::vector<RrPointFrame> solved;
        const RigExecSkeleton2dResult result = RigExecSolveSkeleton2dJoints(
            s.bone2dOrder, rests, s.bone2dSetup, extra, frames,
            [&](size_t j, RigExecBone2dChannels *channels) {
                *channels = input.bone2dChannels[j];
            },
            RigExecPointFrameValid, &workspace->bone2d, &solved);
        if (result == RigExecSkeleton2dResult::Malformed) {
            if (error)
                *error = kRigExecSkeleton2dMalformed;
            return false;
        }
        PublishReal(solved, rests, output);
        if (result == RigExecSkeleton2dResult::NotFinite) {
            if (error)
                *error = kRigExecSkeleton2dNotFinite;
            return false;
        }
        return true;
    }
    if (s.kind == RigExecSolverKind::BlendPointFrames) {
        const auto *a = input.blendA, *b = input.blendB;
        if (!a) {
            if (b)
                *output = *b;
            return true;
        }
        if (!b) {
            *output = *a;
            return true;
        }
        if (s.blendRotationRejected)
            return true;
        const size_t n = a->GetSize();
        const double weight = std::min(std::max(input.blendWeight, 0.0), 1.0);
        if (n == b->GetSize() && a->rests.size() == n) {
            output->frames.reserve(n);
            output->rests.reserve(n);
            for (size_t k = 0; k < n; ++k) {
                const bool live = k < s.restIsLive.size() && s.restIsLive[k] &&
                                  k < s.jointRests.size();
                const std::array<GfVec3d, 4> outRest =
                    live ? RigExecLandmarksToGf(s.jointRests[k]) : a->rests[k];
                output->frames.push_back(RigExecBlendFrames(
                    a->frames[k], b->frames[k], a->rests[k], weight,
                    RigExecRotationBlend::ShortestArc, s.scaleMode,
                    live ? &outRest : nullptr));
                output->rests.push_back(outRest);
            }
        }
        return true;
    }
    if (spline) {
        auto params = RigExecSolverSplineParams(s, input);
        const auto *rest = &s.splineRest;
        if (input.hasSpace) {
            RrMat4r spaceDelta(1);
            const bool mapped = RigExecPointsToMatrix(
                input.spaceRest, RigExecToRr(input.space).points, &spaceDelta);
            const GfMatrix4d delta = RigExecToGf(spaceDelta);
            if (mapped && delta != GfMatrix4d(1.0)) {
                auto &spaced = workspace->spacedFrames;
                spaced.clear();
                spaced.reserve(s.splineRestFrames.size());
                for (const auto &frame : s.splineRestFrames)
                    spaced.push_back(RigExecTransformFrame(frame, delta));
                workspace->spacedRest = RigExecSplineIkMakeRest(
                    spaced, RigExecTransformFrame(s.splineRootRest, delta),
                    RigExecTransformFrame(s.splineMidRest, delta),
                    RigExecTransformFrame(s.splineEndRest, delta),
                    s.splineRestWeights, s.splineRestMode);
                rest = &workspace->spacedRest;
            }
        }
        RigExecSplineIkControls controls;
        controls.root = RigExecToRr(input.root);
        controls.mid = RigExecToRr(input.mid);
        controls.end = RigExecToRr(input.end);
        RigExecSolveSplineIk(*rest, controls, params, &workspace->splineResult);
        if (workspace->splineResult.joints.size() == s.splineCount) {
            output->frames.reserve(s.splineCount);
            for (const auto &joint : workspace->splineResult.joints)
                output->frames.push_back(RigExecToGf(joint.frame));
            for (const RigExecSolverRest &rest : s.splineJointRests)
                output->rests.push_back(RigExecLandmarksToGf(rest));
        }
        return true;
    }
    if (ik) {
        auto params = s.ikParams;
        auto space = input.ikSpace;
        bool spaceMoved = false;
        if (input.hasSpace) {
            RrMat4r delta(1);
            if (RigExecPointsToMatrix(
                    input.spaceRest, RigExecToRr(input.space).points, &delta)) {
                space = RigExecToGf(delta) * space;
                spaceMoved = true;
            }
        }
        const std::array<std::array<GfVec3d, 4>, 3> ikRests = {
            RigExecLandmarksToGf(s.ikRests[0]),
            RigExecLandmarksToGf(s.ikRests[1]),
            RigExecLandmarksToGf(s.ikRests[2])};
        if (input.refreshIkParams || spaceMoved) {
            params.preferredBendRadians = input.bend;
            params.stretch = input.stretch;
            params.softness = input.softness;
            params.space = space;
            RigExecTwoBoneIkLengths(ikRests, space, input.upperOffset,
                                    input.lowerOffset, &params.upperLength,
                                    &params.lowerLength);
        }
        if (input.refreshIkParams || spaceMoved)
            RigExecSetTwoBoneLimbParams(
                ikRests, space, input.stretch, input.pin, input.upperScale,
                input.lowerScale, input.softDistance, input.limbTwist, &params);
        const auto frames = RigExecSolveTwoBoneIk(input.root, input.end,
                                                  input.pole, ikRests, params);
        output->frames.assign(frames.begin(), frames.end());
        for (const RigExecSolverRest &rest : s.ikRests)
            output->rests.push_back(RigExecLandmarksToGf(rest));
        return true;
    }
    if (s.kind == RigExecSolverKind::SpringIk) {
        if (s.jointRests.size() < 4) {
            if (error)
                *error = "spring IK needs four joint rests or more";
            return false;
        }
        std::vector<std::array<GfVec3d, 4>> rests(s.jointRests.size());
        for (size_t k = 0; k < rests.size(); ++k)
            rests[k] = RigExecLandmarksToGf(s.jointRests[k]);
        auto space = input.ikSpace;
        if (input.hasSpace) {
            RrMat4r delta(1);
            if (RigExecPointsToMatrix(input.spaceRest,
                                      RigExecToRr(input.space).points, &delta))
                space = RigExecToGf(delta) * space;
        }
        const auto frames =
            RigExecSolveSpringIk(input.root, input.end, &input.pole, rests,
                                 space, s.springBendWeights, input.springBias,
                                 input.springMaxReach, input.limbTwist);
        output->frames.assign(frames.begin(), frames.end());
        output->rests.assign(rests.begin(), rests.end());
        return true;
    }
    if (input.controls.size() != s.controlRests.size()) {
        if (error)
            *error = "FK control/rest cardinality mismatch";
        return false;
    }
    const bool jointBasis = s.jointRests.size() == input.controls.size();
    for (const RigExecSolverRest &rest : s.controlRests)
        output->rests.push_back(RigExecLandmarksToGf(rest));
    const std::array<GfVec3d, 4> startRest = RigExecLandmarksToGf(s.startRest);
    const int base = s.hasStart ? 1 : 0;
    auto &elements = workspace->fkElements;
    elements.resize(input.controls.size() + size_t(base));
    if (base) {
        elements[0].restPoints = startRest;
        elements[0].posePoints = input.start.points;
        elements[0].hasOutRest = false;
        elements[0].parentIndex = -1;
    }
    for (size_t k = 0; k < input.controls.size(); ++k) {
        auto &element = elements[k + size_t(base)];
        element.restPoints = RigExecLandmarksToGf(s.controlRests[k]);
        element.posePoints = input.controls[k].points;
        const bool live =
            jointBasis && k < s.restIsLive.size() && s.restIsLive[k];
        element.hasOutRest = live;
        if (live) {
            element.outRestPoints = RigExecLandmarksToGf(s.jointRests[k]);
            output->rests[k] = element.outRestPoints;
        }
        element.parentIndex = s.parentRelative ? base - 1 : int(k) + base - 1;
    }
    output->frames = RigExecSolveFkChain(elements);
    if (s.scaleSegments)
        RigExecScaleFkSegments(elements, &output->frames);
    if (base && !output->frames.empty())
        output->frames.erase(output->frames.begin());
    if (!s.jointGroups.empty()) {
        if (input.jointGroupSelectors.size() != s.jointGroups.size()) {
            if (error)
                *error = "FK joint group/selector cardinality mismatch";
            return false;
        }
        RigExecApplyFkJointGroups(
            elements, size_t(base), s.jointGroupParents, s.jointGroups,
            s.jointGroupMembers, input.jointGroupSelectors,
            base ? &startRest : nullptr, base ? &input.start.points : nullptr,
            &workspace->jointGroupSlots, &workspace->jointGroupActive,
            &output->frames);
    }
    return true;
}

bool
RigExecRunSolverOp(const RigExecSolverRecord &record,
                   const RigExecSolverInputs &input,
                   RigExecPoseOpRunner &runner, RigExecPointFrameArray *output,
                   std::string *error)
{
    if (!output)
        return Fail(error, "null solver workspace/output");
    switch (RigExecAnswerSolverOp(record, input, output, error)) {
    case RigExecSolverOpAnswer::Done:
        return true;
    case RigExecSolverOpAnswer::Failed:
        return false;
    case RigExecSolverOpAnswer::Run:
        break;
    }
    const bool built = runner.evaluator &&
                       runner.built == RigExecPoseOpRunner::Built::Solver &&
                       runner.solver.kind == record.kind;
    const bool ready = Ready(
        runner, built,
        [&](RigExecRigDescBuilder &builder) {
            runner.built = RigExecPoseOpRunner::Built::Solver;
            return RigExecAddSolverOp(record, input, &builder, &runner.solver,
                                      error);
        },
        [&](std::string *why) {
            return RigExecWriteSolverOpInputs(record, input, runner.solver,
                                              &runner.scratch,
                                              runner.evaluator.get(), why);
        },
        error);
    if (!ready)
        return false;
    if (!runner.evaluator->Evaluate(error))
        return false;
    if (!RigExecReadSolverOpOutput(record, input, runner.solver,
                                   *runner.evaluator, output))
        return Fail(error, "solver op has no output");
    return true;
}

bool
RigExecRunConstraintOp(const RigExecConstraintRecord &record,
                       const RigExecConstraintInputs &input,
                       RigExecPoseOpRunner &runner,
                       RigExecConstraintResult *result, std::string *error)
{
    if (!result)
        return Fail(error, "null constraint output");
    result->chain.clear();
    result->frame = input.incoming;
    const bool built = runner.evaluator &&
                       runner.built == RigExecPoseOpRunner::Built::Constraint &&
                       runner.constraint.kind == record.kind;
    const bool ready = Ready(
        runner, built,
        [&](RigExecRigDescBuilder &builder) {
            runner.built = RigExecPoseOpRunner::Built::Constraint;
            return RigExecAddConstraintOp(record, input, &builder,
                                          &runner.constraint, error);
        },
        [&](std::string *why) {
            return RigExecWriteConstraintOpInputs(
                record, input, runner.constraint, &runner.scratch,
                runner.evaluator.get(), why);
        },
        error);
    if (!ready || !runner.evaluator->Evaluate(error))
        return false;
    if (!RigExecReadConstraintOpOutput(record, input, runner.constraint,
                                       *runner.evaluator, result))
        return Fail(error, "constraint op has no output");
    return true;
}

bool
RigExecRunAutoClavicleOp(const RigExecAutoClavicleConstants &constants,
                         const RigExecAutoClavicleOpInputs &input,
                         RigExecPoseOpRunner &runner, double delta[3],
                         GfMatrix4d *shifted, std::string *error)
{
    const bool built = runner.evaluator &&
                       runner.built == RigExecPoseOpRunner::Built::AutoClavicle;
    const bool ready = Ready(
        runner, built,
        [&](RigExecRigDescBuilder &builder) {
            runner.built = RigExecPoseOpRunner::Built::AutoClavicle;
            return RigExecAddAutoClavicleOp(constants, input, &builder,
                                            &runner.clavicle, error);
        },
        [&](std::string *why) {
            return RigExecWriteAutoClavicleOpInputs(
                constants, input, runner.clavicle, &runner.scratch,
                runner.evaluator.get(), why);
        },
        error);
    if (!ready || !runner.evaluator->Evaluate(error))
        return false;
    if (!RigExecReadAutoClavicleOpOutput(runner.clavicle, *runner.evaluator,
                                         delta, shifted))
        return Fail(error, "auto clavicle op has no output");
    return true;
}

bool
RigExecRunHarmonicsOp(const RigExecHarmonicsOpConstants &constants,
                      const RigExecHarmonicsOpInputs &input,
                      const RigExecWindowRing *ring, bool captureOnly,
                      RigExecPoseOpRunner &runner,
                      RigExecWindowPacketPtr *capture, RigExecPointFrame *frame,
                      std::string *error)
{
    if (!capture || !frame)
        return Fail(error, "null harmonics output");
    capture->reset();
    *frame = input.incoming;
    const bool built = runner.evaluator &&
                       runner.built == RigExecPoseOpRunner::Built::Harmonics;
    const bool ready = Ready(
        runner, built,
        [&](RigExecRigDescBuilder &builder) {
            runner.built = RigExecPoseOpRunner::Built::Harmonics;
            return RigExecAddHarmonicsOp(constants, input, &builder,
                                         &runner.harmonics, error);
        },
        [&](std::string *why) {
            return RigExecWriteHarmonicsOpInputs(constants, input,
                                                 runner.harmonics,
                                                 runner.evaluator.get(), why);
        },
        error);
    if (!ready)
        return false;
    runner.rings.resize(1);
    if (ring)
        runner.rings[0] = *ring;
    else
        runner.rings[0].clear();
    if (!runner.evaluator->SetWindowRings(runner.rings, error))
        return false;
    if (captureOnly) {
        if (!runner.evaluator->EvaluateHistory(error))
            return false;
        const RigExecWindowRing &pushed = runner.evaluator->GetWindowRings()[0];
        if (!pushed.empty())
            *capture = pushed.back();
        return true;
    }
    if (!runner.evaluator->Evaluate(error))
        return false;
    *capture = runner.evaluator->GetWindowCaptures()[0];
    if (!RigExecReadHarmonicsOpOutput(runner.harmonics, *runner.evaluator,
                                      frame))
        return Fail(error, "harmonics op has no output");
    return true;
}

bool
RigExecRunIkFkMatchOp(const RigExecIkFkMatchOpConstants &constants,
                      const RigExecIkFkMatchOpInputs &input,
                      RigExecPoseOpRunner &runner,
                      RigExecIkFkMatchOpOutputs *output, std::string *error)
{
    if (!output)
        return Fail(error, "null IK/FK match output");
    const bool built = runner.evaluator &&
                       runner.built == RigExecPoseOpRunner::Built::IkFkMatch;
    const bool ready = Ready(
        runner, built,
        [&](RigExecRigDescBuilder &builder) {
            runner.built = RigExecPoseOpRunner::Built::IkFkMatch;
            return RigExecAddIkFkMatchOp(constants, &builder, &runner.match,
                                         error);
        },
        [&](std::string *why) {
            return RigExecWriteIkFkMatchOpInputs(constants, input, runner.match,
                                                 &runner.scratch,
                                                 runner.evaluator.get(), why);
        },
        error);
    if (!ready || !runner.evaluator->Evaluate(error))
        return false;
    if (!RigExecReadIkFkMatchOpOutput(runner.match, *runner.evaluator, output))
        return Fail(error, "IK/FK match op has no output");
    return true;
}

} // namespace rigExec
