#ifndef RIGEXEC_GRAPH_SOLVER_PROGRAM_H
#define RIGEXEC_GRAPH_SOLVER_PROGRAM_H
#include "rigExecSchema/schemaNames.h"
#include "rigExec/api/gfSolvers.h"
#include "rigExec/api/gfSplineIk.h"
#include "rigExecMath/realConvert.h"
#include "rigExecMath/skeleton2dKernel.h"
#include "rigExecMath/jointGroupKernel.h"
#include "rigExec/api/gfMath.h"
#include "pxr/base/gf/math.h"
namespace rigExec {
// Defined in rigExec/api/types.h; held and passed by pointer here.
struct RigExecPointFrameArray;
enum class RigExecSolverKind {
    FkChain,
    TwoBoneIk,
    BlendPointFrames,
    TwistDistribution,
    Ribbon,
    SplineIk,
    Skeleton2d,
    SpringIk
};
/// Schema relationships that declare solver input prerequisites. A target
/// solver remains a structural dependency even when its numerical frame/curve
/// type is unavailable; scheduling comes only from the common op compiler.
inline std::vector<std::string>
RigExecSolverRelationshipPorts(RigExecSolverKind kind)
{
    switch (kind) {
    case RigExecSolverKind::FkChain:
        return {SchemaAttrText::rigExecControls,
                SchemaAttrText::rigExecStartFrame};
    case RigExecSolverKind::TwoBoneIk:
        return {SchemaAttrText::rigExecRootControl,
                SchemaAttrText::rigExecEffectorControl,
                SchemaAttrText::rigExecPoleControl,
                SchemaAttrText::rigExecSpace};
    case RigExecSolverKind::BlendPointFrames:
        return {SchemaAttrText::rigExecInputA, SchemaAttrText::rigExecInputB};
    case RigExecSolverKind::TwistDistribution:
        return {SchemaAttrText::rigExecStart, SchemaAttrText::rigExecEnd};
    case RigExecSolverKind::Ribbon:
        return {SchemaAttrText::rigExecDriverCurve,
                SchemaAttrText::rigExecStartFrame,
                SchemaAttrText::rigExecEndFrame,
                SchemaAttrText::rigExecTwistFrames};
    case RigExecSolverKind::SplineIk:
        return {SchemaAttrText::rigExecRootControl,
                SchemaAttrText::rigExecMidControl,
                SchemaAttrText::rigExecEndControl,
                SchemaAttrText::rigExecSpace};
    case RigExecSolverKind::Skeleton2d:
        // Its avars are per-bone typed reads; the start frame is its only
        // solver-input relationship.
        return {SchemaAttrText::rigExecStartFrame};
    case RigExecSolverKind::SpringIk:
        return {SchemaAttrText::rigExecRootControl,
                SchemaAttrText::rigExecEffectorControl,
                SchemaAttrText::rigExecPoleControl,
                SchemaAttrText::rigExecSpace};
    }
    return {};
}
using RigExecSolverRest = std::array<RrVec3r, 4>;
/// Detached structural/refresh data. Source bindings belong to the compiler,
/// never this record. All rest data is in rig-common row-vector space.
struct RigExecSolverRecord {
    RigExecSolverKind kind = RigExecSolverKind::FkChain;
    bool degenerate = false, parentRelative = false, hasStart = false,
         scaleSegments = false;
    std::vector<RigExecSolverRest> controlRests, jointRests;
    std::vector<bool> restIsLive;
    RigExecSolverRest startRest{};
    std::array<RigExecSolverRest, 3> ikRests{};
    RigExecTwoBoneIkParams ikParams;
    RigExecScaleBlend scaleMode = RigExecScaleBlend::Log;
    bool blendRotationRejected = false;
    RigExecSolverRest twistStartRest{}, twistEndRest{};
    std::vector<double> twistWeights;
    /// SpringIk: inputs:bendWeights as authored, read once. One per inner
    /// joint shares the bend; any other count leaves it to inputs:bias on
    /// a three-bone chain and to equal shares on a longer one.
    std::vector<double> springBendWeights;
    std::vector<GfVec3f> ribbonRestPoints;
    RigExecSplineIkRest splineRest;
    RigExecSplineIkParams splineParams;
    std::vector<RigExecPointFrame> splineRestFrames;
    RigExecPointFrame splineRootRest, splineMidRest, splineEndRest;
    std::vector<double> splineRestWeights;
    RigExecSplineIkRestLength splineRestMode = RigExecSplineIkRestLength::Curve;
    std::vector<RigExecSolverRest> splineJointRests;
    size_t splineCount = 0;
    /// Skeleton2d: rigExec:joints index per solve entry (parents first) and
    /// the structural setup in that order. Rests are jointRests (rigExec:joints
    /// order), refreshed by the solver rest route; the start frame rides on
    /// hasStart/startRest and the outside parent spaces on controlRests, as
    /// for an FK chain. The space and candidate arrays below are
    /// concatenated in the setup's ranges.
    std::vector<uint32_t> bone2dOrder;
    std::vector<RigExecBone2dSetup> bone2dSetup;
    std::vector<int32_t> bone2dSpaceSources, bone2dTargetCandidates;
    /// FkChain and Skeleton2d: joint groups in rigExec:jointGroups order and
    /// their concatenated members (a joint's rigExec:joints index; a 2D
    /// bone's solve-order index). An FkChain with groups also holds, per
    /// joint, its nearest namespace ancestor among its joints (-1: none).
    std::vector<RigExecJointGroup> jointGroups;
    std::vector<int32_t> jointGroupMembers, jointGroupParents;
    /// Ribbon: rigExec:sampleCount, read once at Build. A value that differs
    /// from it at a run (a drag, an upstream input) rebuilds the program.
    int ribbonSamples = 0;
    /// The frames the aggregate holds, fixed at Build. A frame blend's is
    /// its inputs' count, which they must agree on.
    size_t frameCount = 0;
};
/// The frames a solver publishes, from its record alone; 0 for a frame
/// blend, whose count is its inputs'.
inline size_t
RigExecSolverOwnFrameCount(const RigExecSolverRecord &s)
{
    switch (s.kind) {
    case RigExecSolverKind::FkChain:
        return s.controlRests.size();
    case RigExecSolverKind::TwoBoneIk:
        return 3;
    case RigExecSolverKind::TwistDistribution:
        return s.twistWeights.size();
    case RigExecSolverKind::Ribbon:
        return s.ribbonSamples >= 2 ? size_t(s.ribbonSamples) : 0;
    case RigExecSolverKind::SplineIk:
        return s.splineCount;
    case RigExecSolverKind::Skeleton2d:
        return s.bone2dOrder.size();
    case RigExecSolverKind::SpringIk:
        return s.jointRests.size();
    case RigExecSolverKind::BlendPointFrames:
        return 0;
    }
    return 0;
}
/// Current graph values, delivered after typed read-phase resolution. Null
/// aggregate pointers preserve BlendPointFrames unwired-input pass-through.
struct RigExecSolverInputs {
    std::vector<RigExecPointFrame> controls;
    RigExecPointFrame start, root, mid, end, pole;
    const RigExecPointFrameArray *blendA = nullptr, *blendB = nullptr;
    double blendWeight = 0, twistTurns = 0;
    std::vector<GfVec3f> ribbonPoints;
    bool refreshIkParams = false;
    double bend = 0, upperOffset = 0, lowerOffset = 0;
    float stretch = 1, softness = 0, pin = 0, softDistance = 0, limbTwist = 0;
    double upperScale = 1, lowerScale = 1;
    /// SpringIk: inputs:bias and inputs:maxReach. Its root, effector and
    /// pole are `root`, `end` and `pole`, its space `ikSpace` and its twist
    /// `limbTwist`.
    float springBias = 0.5f, springMaxReach = 1;
    GfMatrix4d ikSpace = GfMatrix4d(1.0);
    bool hasSpace = false;
    RigExecSolverRest spaceRest{};
    RigExecPointFrame space;
    bool refreshSplineParams = false;
    double preserveVolume = 0, midFollowWeight = 0, rollDegrees = 0,
           twistDegrees = 0, minLengthRatio = 0;
    /// Skeleton2d: each bone's channels, rigExec:joints order, and each
    /// space switch's active index. Its start frame is `start` and its
    /// outside parent spaces are `controls`.
    std::vector<RigExecBone2dChannels> bone2dChannels;
    std::vector<double> bone2dSelectors;
    /// Each joint group's rigExec:activeMember (FkChain, Skeleton2d).
    std::vector<double> jointGroupSelectors;
};

/// The spline IK settings a solve uses: \p input's when the scene refreshed
/// them (refreshSplineParams), otherwise the constants \p s holds.
inline RigExecSplineIkParams
RigExecSolverSplineParams(const RigExecSolverRecord &s,
                          const RigExecSolverInputs &input)
{
    RigExecSplineIkParams params = s.splineParams;
    if (input.refreshSplineParams) {
        params.preserveVolume = rigExec::RigExecToReal(input.preserveVolume);
        params.midFollowWeight = rigExec::RigExecToReal(input.midFollowWeight);
        params.roll =
            rigExec::RigExecToReal(GfDegreesToRadians(input.rollDegrees));
        params.twist =
            rigExec::RigExecToReal(GfDegreesToRadians(input.twistDegrees));
        params.minLengthRatio = rigExec::RigExecToReal(input.minLengthRatio);
    }
    return params;
}
struct RigExecSolverWorkspace {
    std::vector<RigExecFkChainElement> fkElements;
    std::vector<RigExecPointFrame> spacedFrames;
    RigExecSplineIkRest spacedRest;
    RigExecSplineIkResult splineResult;
    RigExecSkeleton2dScratch bone2d;
    /// Skeleton2d: the outside parent spaces' posed landmarks this solve.
    std::vector<RigExecSolverRest> bone2dExternalPoses;
    /// FkChain joint groups: each group's active member and each joint's
    /// activity this solve.
    std::vector<int32_t> jointGroupSlots;
    std::vector<uint8_t> jointGroupActive;
};
/// The 2D skeleton refusals its op bridge and reference solve give.
inline constexpr const char *kRigExecSkeleton2dCountsDiffer =
    "2D skeleton bone, rest, channel and parent-space counts differ";
inline constexpr const char *kRigExecSkeleton2dMalformed =
    "2D skeleton solve order is malformed";
inline constexpr const char *kRigExecSkeleton2dNotFinite =
    "2D skeleton solve failed (a non-finite channel); publishing setup frames";
} // namespace rigExec
#endif
