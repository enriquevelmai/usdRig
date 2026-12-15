// RigExec solver kernels.
#ifndef RIGEXEC_MATH_SOLVERS_H
#define RIGEXEC_MATH_SOLVERS_H

#include "rigExecMath/dualQuatMath.h"
#include "rigExecMath/realMath.h"
#include "rigExecMath/runtimeMath.h"
#include "jointGroupKernel.h"
#include "limbStretchKernel.h"
#include "pointFrame.h"
#include "solverTypes.h"

#include <optional>
#include <string>
#include <vector>

namespace rigExec {

std::vector<RrPointFrame>
RigExecSolveFkChain(const std::vector<RrFkChainElement> &elements);

void RigExecScaleFkSegments(const std::vector<RrFkChainElement> &elements,
                            std::vector<RrPointFrame> *frames);

void RigExecApplyFkJointGroups(const std::vector<RrFkChainElement> &elements,
                               size_t base, const std::vector<int32_t> &parents,
                               const std::vector<RigExecJointGroup> &groups,
                               const std::vector<int32_t> &members,
                               const std::vector<RigExecReal> &selectors,
                               const std::array<RrVec3r, 4> *startRest,
                               const std::array<RrVec3r, 4> *startPose,
                               std::vector<int32_t> *slots,
                               std::vector<uint8_t> *active,
                               std::vector<RrPointFrame> *frames);

void
RigExecTwoBoneIkLengths(const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
                        const RrMat4r &space, RigExecReal upperOffset,
                        RigExecReal lowerOffset, RigExecReal *upperLength,
                        RigExecReal *lowerLength);

RigExecReal RigExecTwoBoneIkSpaceFactor(
    const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
    const RrMat4r &space);

void RigExecSetTwoBoneLimbParams(
    const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
    const RrMat4r &space, RigExecReal stretch, RigExecReal pin,
    RigExecReal upperScale, RigExecReal lowerScale, RigExecReal softDistance,
    RigExecReal twistDegrees, RrTwoBoneIkParams *params);

std::array<RrPointFrame, 3>
RigExecSolveTwoBoneIk(const RrPointFrame &rootFrame,
                      const RrPointFrame &effectorFrame,
                      const RrPointFrame &poleFrame,
                      const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
                      const RrTwoBoneIkParams &params);

std::array<RrPointFrame, 4> RigExecSolveSpringIk(
    const RrPointFrame &rootFrame, const RrPointFrame &effectorFrame,
    const RrPointFrame &poleFrame,
    const std::array<std::array<RrVec3r, 4>, 4> &restPoints,
    const RrMat4r &space, RigExecReal bias, RigExecReal maxReach);

/// The spring IK of any chain of three bones or more: one of \p bendWeights
/// per inner joint, and \p poleFrame null for a chain with no pole.
std::vector<RrPointFrame> RigExecSolveSpringIk(
    const RrPointFrame &rootFrame, const RrPointFrame &effectorFrame,
    const RrPointFrame *poleFrame,
    const std::vector<std::array<RrVec3r, 4>> &restPoints, const RrMat4r &space,
    const std::vector<float> &bendWeights, RigExecReal maxReach);

/// The spring IK as RigExecSpringIk solves it: \p bendWeights when they are
/// one per inner joint, else \p bias on a three-bone chain and equal shares
/// on a longer one, the plane turned by \p twistDegrees.
std::vector<RrPointFrame> RigExecSolveSpringIk(
    const RrPointFrame &rootFrame, const RrPointFrame &effectorFrame,
    const RrPointFrame *poleFrame,
    const std::vector<std::array<RrVec3r, 4>> &restPoints, const RrMat4r &space,
    const std::vector<double> &bendWeights, RigExecReal bias,
    RigExecReal maxReach, RigExecReal twistDegrees);

enum class RigExecRotationBlend {
    ShortestArc,
};

enum class RigExecScaleBlend {
    Log,
    Linear,
};

RrPointFrame RigExecBlendFrames(
    const RrPointFrame &a, const RrPointFrame &b,
    const std::array<RrVec3r, 4> &restPoints, RigExecReal weight,
    RigExecRotationBlend rotationBlend = RigExecRotationBlend::ShortestArc,
    RigExecScaleBlend scaleBlend = RigExecScaleBlend::Log,
    const std::array<RrVec3r, 4> *outRestPoints = nullptr);

std::vector<RrPointFrame>
RigExecDistributeTwist(const RrPointFrame &start, const RrPointFrame &end,
                       const std::array<RrVec3r, 4> &startRest,
                       const std::array<RrVec3r, 4> &endRest,
                       const std::vector<RigExecReal> &weights,
                       RigExecReal twistTurns = 0.0);

RrVec3r RigExecApplyWeightedMatrix(const RrVec3r &point,
                                   const RrMat4r &transform,
                                   RigExecReal weight);

RrVec3r RigExecApplyLinearBlendSkin(const RrVec3r &point,
                                    const RrSkinLayout &layout, size_t i);

void RigExecApplyLinearBlendSkin(const RrVec3f *in, RrVec3f *out,
                                 const RrSkinLayout &layout);

bool RigExecApplyDualQuatSkin(const RrVec3f *in, RrVec3f *out,
                              const RrSkinLayout &layout);

std::vector<RrScaledDualQuat>
RigExecSkinDualQuatPalette(const RrSkinLayout &layout);

bool RigExecApplyDualQuatSkin(const RrVec3f *in, RrVec3f *out,
                              const RrSkinLayout &layout,
                              const RrScaledDualQuat *palette,
                              size_t paletteSize);

bool RigExecApplyDualQuatSkin(const RrVec3r &point,
                              const RrScaledDualQuat *palette,
                              size_t paletteSize, const RrSkinLayout &layout,
                              size_t i, RrVec3r *out);

RrPointFrame
RigExecApplyPositionConstraint(const RrPointFrame &input,
                               const std::vector<RrConstraintSource> &sources,
                               const RrPositionConstraintParams &params);

RrPointFrame
RigExecApplyRotationConstraint(const RrPointFrame &input,
                               const std::vector<RrConstraintSource> &sources,
                               const RrRotationConstraintParams &params);

RrPointFrame
RigExecApplyScaleConstraint(const RrPointFrame &input,
                            const std::vector<RrConstraintSource> &sources,
                            const RrScaleConstraintParams &params);

RrPointFrame
RigExecApplyParentConstraint(const RrPointFrame &input,
                             const std::vector<RrConstraintSource> &sources,
                             const RrParentConstraintParams &params);

RrPointFrame RigExecApplyAimConstraint(const RrPointFrame &input,
                                       const RrVec3r &targetPoint,
                                       const RrAimConstraintParams &params);

RrPointFrame RigExecApplyAimConstraint(const RrPointFrame &input,
                                       const RrVec3r &targetOrigin,
                                       RigExecReal weight,
                                       int aimLandmarkIndex);

} // namespace rigExec

#endif
