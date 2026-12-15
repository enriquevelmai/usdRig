// RigExec solver kernels.
#include "rigExecMath/realMath.h"
#include "solvers.h"
#include "chainSolverKernel.h"
#include "constraintKernel.h"
#include "frameBlendKernel.h"
#include "dualQuatMath.h"
#include "matrixKernel.h"
#include "skinKernel.h"
#include "envelope.h"
#include "rigExecMath/epsilons.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace rigExec {

std::vector<RrPointFrame>
RigExecSolveFkChain(const std::vector<RrFkChainElement> &elements)
{
    return RigExecSolveFkChainKernel<RrVec3f, RrVec3r, RrPointFrame>(elements);
}

void
RigExecScaleFkSegments(const std::vector<RrFkChainElement> &elements,
                       std::vector<RrPointFrame> *frames)
{
    if (frames && frames->size() == elements.size())
        RigExecScaleFkSegmentsKernel<RrVec3r>(elements, frames);
}

void
RigExecApplyFkJointGroups(const std::vector<RrFkChainElement> &elements,
                          size_t base, const std::vector<int32_t> &parents,
                          const std::vector<RigExecJointGroup> &groups,
                          const std::vector<int32_t> &members,
                          const std::vector<RigExecReal> &selectors,
                          const std::array<RrVec3r, 4> *startRest,
                          const std::array<RrVec3r, 4> *startPose,
                          std::vector<int32_t> *slots,
                          std::vector<uint8_t> *active,
                          std::vector<RrPointFrame> *frames)
{
    slots->resize(groups.size());
    active->resize(parents.size());
    RigExecApplyFkJointGroupsKernel<RrVec3f, RrVec3r>(
        parents.size(), [&](size_t i) { return parents[i]; }, groups.data(),
        groups.size(), members.data(), selectors.data(), startRest, startPose,
        [&](size_t k) {
            const RrFkChainElement &e = elements[k + base];
            return e.hasOutRest ? e.outRestPoints : e.restPoints;
        },
        slots->data(), active->data(), frames->data(), frames->size());
}

namespace {

const RigExecReal kPi = RigExecScratchAcos(-RigExecReal(1));

}

void
RigExecTwoBoneIkLengths(const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
                        const RrMat4r &space, RigExecReal upperOffset,
                        RigExecReal lowerOffset, RigExecReal *upperLength,
                        RigExecReal *lowerLength)
{
    RigExecTwoBoneIkLengthsKernel(restPoints, space, upperOffset, lowerOffset,
                                  upperLength, lowerLength);
}

RigExecReal
RigExecTwoBoneIkSpaceFactor(
    const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
    const RrMat4r &space)
{
    return RigExecTwoBoneIkSpaceFactorKernel(restPoints, space);
}

void
RigExecSetTwoBoneLimbParams(
    const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
    const RrMat4r &space, RigExecReal stretch, RigExecReal pin,
    RigExecReal upperScale, RigExecReal lowerScale, RigExecReal softDistance,
    RigExecReal twistDegrees, RrTwoBoneIkParams *params)
{
    if (!params) {
        return;
    }
    params->limb.stretch = stretch;
    params->limb.pin = pin;
    params->limb.upperScale = upperScale;
    params->limb.lowerScale = lowerScale;
    params->limb.softDistance =
        softDistance * RigExecTwoBoneIkSpaceFactor(restPoints, space);
    params->twistRadians = twistDegrees * kPi / RigExecReal(180.0);
}

std::array<RrPointFrame, 3>
RigExecSolveTwoBoneIk(const RrPointFrame &rootFrame,
                      const RrPointFrame &effectorFrame,
                      const RrPointFrame &poleFrame,
                      const std::array<std::array<RrVec3r, 4>, 3> &restPoints,
                      const RrTwoBoneIkParams &params)
{
    return RigExecSolveTwoBoneIkKernel<RrVec3f, RrVec3r>(
        rootFrame, effectorFrame, poleFrame, restPoints, params);
}

std::array<RrPointFrame, 4>
RigExecSolveSpringIk(const RrPointFrame &rootFrame,
                     const RrPointFrame &effectorFrame,
                     const RrPointFrame &poleFrame,
                     const std::array<std::array<RrVec3r, 4>, 4> &restPoints,
                     const RrMat4r &space, RigExecReal bias,
                     RigExecReal maxReach)
{
    return RigExecSolveSpringIkKernel(rootFrame, effectorFrame, poleFrame,
                                      restPoints, space, bias, maxReach);
}

std::vector<RrPointFrame>
RigExecSolveSpringIk(const RrPointFrame &rootFrame,
                     const RrPointFrame &effectorFrame,
                     const RrPointFrame *poleFrame,
                     const std::vector<std::array<RrVec3r, 4>> &restPoints,
                     const RrMat4r &space,
                     const std::vector<float> &bendWeights,
                     RigExecReal maxReach)
{
    std::vector<RrPointFrame> frames(restPoints.size());
    RigExecSolveSpringIkKernel(rootFrame, effectorFrame, poleFrame,
                               restPoints.data(), restPoints.size(), space,
                               bendWeights.data(), bendWeights.size(), maxReach,
                               frames.data());
    return frames;
}

std::vector<RrPointFrame>
RigExecSolveSpringIk(const RrPointFrame &rootFrame,
                     const RrPointFrame &effectorFrame,
                     const RrPointFrame *poleFrame,
                     const std::vector<std::array<RrVec3r, 4>> &restPoints,
                     const RrMat4r &space,
                     const std::vector<double> &bendWeights, RigExecReal bias,
                     RigExecReal maxReach, RigExecReal twistDegrees)
{
    std::vector<RrPointFrame> frames(restPoints.size());
    RigExecSolveSpringIkKernel(
        rootFrame, effectorFrame, poleFrame, restPoints.data(),
        restPoints.size(), space, bendWeights.data(), bendWeights.size(), bias,
        maxReach,
        twistDegrees * RigExecScratchAcos(-RigExecReal(1.0)) /
            RigExecReal(180.0),
        frames.data());
    return frames;
}

RrPointFrame
RigExecBlendFrames(const RrPointFrame &a, const RrPointFrame &b,
                   const std::array<RrVec3r, 4> &restPoints, RigExecReal weight,
                   RigExecRotationBlend rotationBlend,
                   RigExecScaleBlend scaleBlend,
                   const std::array<RrVec3r, 4> *outRestPoints)
{
    (void)rotationBlend;
    return RigExecBlendFramesKernel<RrVec3f, RrVec3r>(
        a, b, restPoints, weight, scaleBlend == RigExecScaleBlend::Log,
        outRestPoints);
}

std::vector<RrPointFrame>
RigExecDistributeTwist(const RrPointFrame &start, const RrPointFrame &end,
                       const std::array<RrVec3r, 4> &startRest,
                       const std::array<RrVec3r, 4> &endRest,
                       const std::vector<RigExecReal> &weights,
                       RigExecReal twistTurns)
{
    return RigExecDistributeTwistKernel<RrVec3f, RrVec3r>(
        start, end, startRest, endRest, weights, twistTurns);
}

RrVec3r
RigExecApplyWeightedMatrix(const RrVec3r &point, const RrMat4r &transform,
                           RigExecReal weight)
{
    return RigExecWeightedMatrixPoint(point, transform, weight);
}

RrVec3r
RigExecApplyLinearBlendSkin(const RrVec3r &point, const RrSkinLayout &layout,
                            size_t i)
{
    return RigExecLinearBlendSkinPointKernel(point, layout, i);
}

void
RigExecApplyLinearBlendSkin(const RrVec3f *in, RrVec3f *out,
                            const RrSkinLayout &layout)
{
    RigExecApplyLinearBlendSkinKernel<RrVec3f, RrVec3r>(in, out, layout);
}

std::vector<RrScaledDualQuat>
RigExecSkinDualQuatPalette(const RrSkinLayout &layout)
{
    return RigExecSkinDualQuatPaletteKernel<RrVec3f, RrVec3r>(
        layout.transforms, layout.transformCount);
}

bool
RigExecApplyDualQuatSkin(const RrVec3r &point, const RrScaledDualQuat *palette,
                         size_t paletteSize, const RrSkinLayout &layout,
                         size_t i, RrVec3r *out)
{
    return RigExecApplyDualQuatSkinPointKernel<RrVec3f, RrVec3r>(
        point, layout, i, palette, paletteSize, out);
}

bool
RigExecApplyDualQuatSkin(const RrVec3f *in, RrVec3f *out,
                         const RrSkinLayout &layout,
                         const RrScaledDualQuat *palette, size_t paletteSize)
{
    return RigExecApplyDualQuatSkinKernel<RrVec3f, RrVec3r>(
        in, out, layout, palette, paletteSize);
}

bool
RigExecApplyDualQuatSkin(const RrVec3f *in, RrVec3f *out,
                         const RrSkinLayout &layout)
{
    const std::vector<RrScaledDualQuat> palette =
        RigExecSkinDualQuatPalette(layout);
    return RigExecApplyDualQuatSkin(in, out, layout, palette.data(),
                                    palette.size());
}

RrPointFrame
RigExecApplyPositionConstraint(const RrPointFrame &input,
                               const std::vector<RrConstraintSource> &sources,
                               const RrPositionConstraintParams &params)
{
    return RigExecApplyPositionConstraintKernel<RrVec3f, RrVec3r>(
        input, sources, params);
}

RrPointFrame
RigExecApplyRotationConstraint(const RrPointFrame &input,
                               const std::vector<RrConstraintSource> &sources,
                               const RrRotationConstraintParams &params)
{
    return RigExecApplyRotationConstraintKernel<RrVec3f, RrVec3r>(
        input, sources, params);
}

RrPointFrame
RigExecApplyScaleConstraint(const RrPointFrame &input,
                            const std::vector<RrConstraintSource> &sources,
                            const RrScaleConstraintParams &params)
{
    return RigExecApplyScaleConstraintKernel<RrVec3f, RrVec3r>(input, sources,
                                                               params);
}

RrPointFrame
RigExecApplyParentConstraint(const RrPointFrame &input,
                             const std::vector<RrConstraintSource> &sources,
                             const RrParentConstraintParams &params)
{
    return RigExecApplyParentConstraintKernel<RrVec3f, RrVec3r>(input, sources,
                                                                params);
}

RrPointFrame
RigExecApplyAimConstraint(const RrPointFrame &input, const RrVec3r &targetPoint,
                          const RrAimConstraintParams &params)
{
    return RigExecApplyAimConstraintKernel<RrVec3f, RrVec3r>(input, targetPoint,
                                                             params);
}

RrPointFrame
RigExecApplyAimConstraint(const RrPointFrame &input,
                          const RrVec3r &targetOrigin, RigExecReal weight,
                          int aimLandmarkIndex)
{
    if (!std::isfinite(weight)) {
        RrPointFrame flagged = input;
        flagged.flags |= RigExecPointFrameDegenerate;
        return flagged;
    }
    weight = std::min(std::max(weight, RigExecReal(0.0)), RigExecReal(1.0));

    const int aimIdx = std::min(std::max(aimLandmarkIndex, 1), 3);
    const int upIdx = (aimIdx % 3) + 1;
    const int sideIdx = (upIdx % 3) + 1;

    const RrVec3r origin = input.Origin();
    const RrVec3r currentAim = input.points[aimIdx];
    const RigExecReal aimLen = currentAim.GetLength();
    const RrVec3r toTarget = targetOrigin - origin;
    if (aimLen < kRigExecLengthEpsilon ||
        toTarget.GetLength() < kRigExecLengthEpsilon || weight <= 0.0) {
        return input;
    }
    const RrVec3r a0 = currentAim / aimLen;
    const RrVec3r a1 = toTarget.GetNormalized();

    const RrVec3r inUp = input.points[upIdx];
    const RrVec3r inSide = input.points[sideIdx];
    const RigExecReal handedness = RrDot(RrCross(currentAim, inUp), inSide) < 0
                                       ? -RigExecReal(1.0)
                                       : RigExecReal(1.0);

    const RrRotationr full = RrScratchRotateInto(a0, a1);
    const RrRotationr partial(full.GetAxis(), full.GetAngle() * weight);
    const RrVec3r newAim =
        weight >= RigExecReal(1.0)
            ? a1
            : RrScratchTransformDir(partial, a0).GetNormalized();

    const RigExecReal upLen = inUp.GetLength();
    const RigExecReal sideLen = inSide.GetLength();
    RrVec3r up = inUp;
    up -= newAim * RrDot(newAim, up);
    if (up.GetLength() < kRigExecLengthEpsilon) {
        up = weight >= 1.0 ? RrScratchTransformDir(full, inUp)
                           : RrScratchTransformDir(partial, inUp);
        up -= newAim * RrDot(newAim, up);
    }
    if (up.GetLength() < kRigExecLengthEpsilon) {
        RrPointFrame flagged = input;
        flagged.flags |= RigExecPointFrameDegenerate;
        return flagged;
    }
    up.Normalize();
    const RrVec3r side = handedness * RrCross(newAim, up).GetNormalized();

    RrPointFrame out = input;
    out.points[aimIdx] = newAim * aimLen;
    out.points[upIdx] = up * upLen;
    out.points[sideIdx] = side * sideLen;
    return out;
}

} // namespace rigExec
