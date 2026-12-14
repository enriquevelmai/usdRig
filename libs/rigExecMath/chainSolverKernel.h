// The FK chain, the analytic two-bone IK and the spring IK over four-point
// frames, shared by the native (Gf) path, the runtime (Rr) and the solver
// ops. Header-only.
//
// Host types come from RigExecDualQuatMath<Point, Double>. Frames, chain
// elements and IK parameters are duck-typed: a frame has `points` (four
// Double) and `flags`; an element has restPoints, posePoints,
// outRestPoints, hasOutRest and parentIndex; the IK parameters carry the
// RigExecTwoBoneIkParams fields.
#ifndef RIGEXEC_MATH_CHAIN_SOLVER_KERNEL_H
#define RIGEXEC_MATH_CHAIN_SOLVER_KERNEL_H

#include "jointGroupKernel.h"
#include "limbStretchKernel.h"
#include "rigExecMath/epsilons.h"
#include "rigExecMath/real.h"
#include "rigExecMath/realConvert.h"
#include "rigExecMath/runtimeMath.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace rigExec {

template <class Point, class Double> struct RigExecDualQuatMath;

namespace chainSolverDetail {

constexpr uint32_t kFrameValid = 1u << 0;
constexpr uint32_t kFrameDegenerate = 1u << 1;
constexpr uint32_t kFrameReflected = 1u << 2;

/// The spring IK tries its fraction at this many even steps to bracket the
/// first one that reaches, then halves the bracket this many times, which
/// settles the fraction to the last bit.
constexpr int kSpringIkSamples = 32;
constexpr int kSpringIkHalvings = 60;
/// Two fractions whose reaches differ by less than this are as near a goal
/// neither reaches; the solve is in RigExecScratch, so this is its rounding
/// and not kRigExecLengthEpsilon.
constexpr RigExecScratch kSpringIkReachEpsilon = 1e-12;

template <class Double>
RigExecReal
FrameEpsilon(const std::array<Double, 4> &rest)
{
    const RigExecReal lx = rest[1].GetLength();
    const RigExecReal ly = rest[2].GetLength();
    const RigExecReal lz = rest[3].GetLength();
    return kRigExecFrameEpsilonScale * std::max({RigExecReal(1.0), lx, ly, lz});
}

template <class Point, class Double, class F, class M>
F
MatrixToFrame(const std::array<Double, 4> &rest, const M &matrix)
{
    using Mat3 = typename RigExecDualQuatMath<Point, Double>::Mat3;
    F frame;
    frame.points[0] = matrix.TransformAffine(rest[0]);
    for (size_t i = 1; i < 4; ++i)
        frame.points[i] = matrix.TransformDir(rest[i]);
    frame.flags = kFrameValid;
    const auto &p = frame.points;
    const Mat3 posed(p[1][0], p[1][1], p[1][2], p[2][0], p[2][1], p[2][2],
                     p[3][0], p[3][1], p[3][2]);
    const RigExecReal det = rigExec::RigExecToReal(posed.GetDeterminant());
    if (det < 0)
        frame.flags |= kFrameReflected;
    const RigExecReal eps = FrameEpsilon(rest);
    if (std::abs(det) <= eps * eps * eps)
        frame.flags |= kFrameDegenerate;
    return frame;
}

using ScratchVec = RrVec3T<RigExecScratch>;
using ScratchPoints = std::array<ScratchVec, 4>;

template <class V>
ScratchVec
Widen(const V &v)
{
    return ScratchVec(RigExecScratch(v[0]), RigExecScratch(v[1]),
                      RigExecScratch(v[2]));
}

template <class V>
V
Narrow(const ScratchVec &v)
{
    return V(RigExecReal(v[0]), RigExecReal(v[1]), RigExecReal(v[2]));
}

inline RigExecScratch
TriangleAngle(RigExecScratch a, RigExecScratch b, RigExecScratch c)
{
    if (a < b)
        std::swap(a, b);
    const RigExecScratch mu = b >= c ? c - (a - b) : b - (a - c);
    const RigExecScratch numerator = ((a - b) + c) * mu;
    const RigExecScratch denominator = (a + (b + c)) * ((a - c) + b);
    if (!(numerator > 0))
        return 0;
    if (!(denominator > 0))
        return std::acos(-RigExecScratch(1.0));
    return 2 * std::atan(std::sqrt(numerator / denominator));
}

inline ScratchVec
Rotate(const ScratchVec &v, const ScratchVec &axis, RigExecScratch angle)
{
    const RigExecScratch c = std::cos(angle);
    const RigExecScratch s = std::sin(angle);
    return v * c + RrCross(axis, v) * s + axis * (RrDot(axis, v) * (1 - c));
}

template <class Double>
ScratchPoints
FrameFromAxes(const std::array<Double, 4> &rest, const ScratchVec &origin,
              const ScratchVec &ex, const ScratchVec &eyCandidate)
{
    ScratchVec ey = eyCandidate - ex * RrDot(ex, eyCandidate);
    if (ey.GetLength() < kRigExecLengthEpsilon) {
        const ScratchVec axes[3] = {ScratchVec(0.0, 1.0, 0.0),
                                    ScratchVec(0.0, 0.0, 1.0),
                                    ScratchVec(1.0, 0.0, 0.0)};
        for (const ScratchVec &axis : axes) {
            ey = axis - ex * RrDot(ex, axis);
            if (ey.GetLength() >= kRigExecLengthEpsilon)
                break;
        }
    }
    ey.Normalize();
    ScratchVec ez = RrCross(ex, ey);
    ez.Normalize();
    return {origin, ex * Widen(rest[1]).GetLength(),
            ey * Widen(rest[2]).GetLength(), ez * Widen(rest[3]).GetLength()};
}

inline void
ScaleAlong(ScratchPoints *points, const ScratchVec &dir, RigExecScratch factor)
{
    if (!std::isfinite(factor) ||
        std::abs(factor - 1.0) < kRigExecUnitScaleTolerance)
        return;
    const RigExecScratch dl = dir.GetLength();
    if (dl < kRigExecLengthEpsilon)
        return;
    const ScratchVec u = dir / dl;
    for (size_t a = 1; a < 4; ++a)
        (*points)[a] += u * ((factor - 1.0) * RrDot((*points)[a], u));
}

template <class F, class Double>
F
NarrowFrame(const ScratchPoints &points)
{
    F f;
    for (size_t i = 0; i < 4; ++i)
        f.points[i] = Narrow<Double>(points[i]);
    f.flags = kFrameValid;
    return f;
}

/// The unit part of \p candidate across the unit \p along; of the world
/// axis least along it when \p candidate has none.
inline ScratchVec
UnitAcross(const ScratchVec &along, const ScratchVec &candidate)
{
    ScratchVec across = candidate - along * RrDot(along, candidate);
    if (across.GetLength() < kRigExecLengthEpsilon) {
        const ScratchVec axes[3] = {ScratchVec(1.0, 0.0, 0.0),
                                    ScratchVec(0.0, 1.0, 0.0),
                                    ScratchVec(0.0, 0.0, 1.0)};
        RigExecScratch best = 2.0;
        for (const ScratchVec &axis : axes) {
            const RigExecScratch align = std::abs(RrDot(axis, along));
            if (align < best) {
                best = align;
                across = axis - along * RrDot(along, axis);
            }
        }
    }
    return across.GetNormalized();
}

} // namespace chainSolverDetail

/// Each control's rest-to-pose map composed with its parent's accumulated
/// one (row convention: own * parent), applied to the element's output
/// rest. Elements are topologically ordered. \p accumulated and \p result
/// hold \p n entries each.
template <class Point, class Double, class F, class E>
void
RigExecSolveFkChainKernel(
    const E *elements, size_t n,
    typename RigExecDualQuatMath<Point, Double>::Mat4 *accumulated, F *result)
{
    using Math = RigExecDualQuatMath<Point, Double>;
    using Mat4 = typename Math::Mat4;
    for (size_t k = 0; k < n; ++k) {
        const E &e = elements[k];
        Mat4 own(1.0);
        Math::PointsToMatrix(e.restPoints, e.posePoints, &own);
        Mat4 w = own;
        if (e.parentIndex >= 0 && size_t(e.parentIndex) < k)
            w = own * accumulated[size_t(e.parentIndex)];
        accumulated[k] = w;
        result[k] = chainSolverDetail::MatrixToFrame<Point, Double, F>(
            e.hasOutRest ? e.outRestPoints : e.restPoints, w);
    }
}

template <class Point, class Double, class F, class E>
std::vector<F>
RigExecSolveFkChainKernel(const std::vector<E> &elements)
{
    std::vector<F> result(elements.size());
    std::vector<typename RigExecDualQuatMath<Point, Double>::Mat4> accumulated(
        elements.size());
    RigExecSolveFkChainKernel<Point, Double>(elements.data(), elements.size(),
                                             accumulated.data(), result.data());
    return result;
}

/// segmentScale "toChild": each frame scales along the bone to the next by
/// posed over rest length, the rest measured under its own frame.
template <class Double, class F, class E>
void
RigExecScaleFkSegmentsKernel(const E *elements, size_t n, F *frames,
                             size_t frameCount)
{
    for (size_t k = 0; k + 1 < n && k + 1 < frameCount; ++k) {
        const E &a = elements[k];
        const E &b = elements[k + 1];
        const auto &ra = a.hasOutRest ? a.outRestPoints : a.restPoints;
        const auto &rb = b.hasOutRest ? b.outRestPoints : b.restPoints;
        const RigExecReal rest = RigExecBoneLengthUnderFrame(
            ra.data(), frames[k].points.data(), Double(rb[0] - ra[0]));
        const Double bone = frames[k + 1].points[0] - frames[k].points[0];
        const RigExecReal posed = bone.GetLength();
        if (rest > kRigExecLengthEpsilon && posed > kRigExecLengthEpsilon)
            RigExecScaleFrameAlong(frames[k].points.data(), bone, posed / rest);
    }
}

template <class Double, class F, class E>
void
RigExecScaleFkSegmentsKernel(const std::vector<E> &elements,
                             std::vector<F> *frames)
{
    RigExecScaleFkSegmentsKernel<Double>(elements.data(), elements.size(),
                                         frames->data(), frames->size());
}

/// RigExecFkChain's joint groups: each of the first \p joints frames whose
/// joint RigExecResolveJointGroups marks inactive is replaced by its rest
/// \p basis(k) carried by the start frame's rest-to-pose map, the identity
/// without a start. \p slots holds one value per group, \p active one per
/// joint.
template <class Point, class Double, class F, class ParentOf, class Basis>
void
RigExecApplyFkJointGroupsKernel(size_t joints, ParentOf &&parentOf,
                                const RigExecJointGroup *groups,
                                size_t groupCount, const int32_t *members,
                                const RigExecReal *selectors,
                                const std::array<Double, 4> *startRest,
                                const std::array<Double, 4> *startPose,
                                Basis &&basis, int32_t *slots, uint8_t *active,
                                F *frames, size_t frameCount)
{
    using Math = RigExecDualQuatMath<Point, Double>;
    RigExecResolveJointGroups(joints, parentOf, groups, groupCount, members,
                              selectors, slots, active);
    typename Math::Mat4 start(1.0);
    if (startRest && startPose)
        Math::PointsToMatrix(*startRest, *startPose, &start);
    for (size_t k = 0; k < joints && k < frameCount; ++k)
        if (!active[k])
            frames[k] = chainSolverDetail::MatrixToFrame<Point, Double, F>(
                basis(k), start);
}

/// The chain's bone lengths measured in \p space, each offset riding its
/// own bone's factor.
template <class Double, class M>
void
RigExecTwoBoneIkLengthsKernel(
    const std::array<std::array<Double, 4>, 3> &restPoints, const M &space,
    RigExecReal upperOffset, RigExecReal lowerOffset, RigExecReal *upperLength,
    RigExecReal *lowerLength)
{
    const RigExecReal rawUpper =
        (restPoints[1][0] - restPoints[0][0]).GetLength();
    const RigExecReal rawLower =
        (restPoints[2][0] - restPoints[1][0]).GetLength();
    const Double s0 = space.Transform(restPoints[0][0]);
    const Double s1 = space.Transform(restPoints[1][0]);
    const Double s2 = space.Transform(restPoints[2][0]);
    const RigExecReal spacedUpper = (s1 - s0).GetLength();
    const RigExecReal spacedLower = (s2 - s1).GetLength();
    if (upperLength) {
        const RigExecReal f = rawUpper > kRigExecLengthEpsilon
                                  ? spacedUpper / rawUpper
                                  : RigExecReal(1.0);
        *upperLength = spacedUpper + upperOffset * f;
    }
    if (lowerLength) {
        const RigExecReal f = rawLower > kRigExecLengthEpsilon
                                  ? spacedLower / rawLower
                                  : RigExecReal(1.0);
        *lowerLength = spacedLower + lowerOffset * f;
    }
}

/// How much \p space lengthens the rest chain; 1 for identity.
template <class Double, class M>
RigExecReal
RigExecTwoBoneIkSpaceFactorKernel(
    const std::array<std::array<Double, 4>, 3> &restPoints, const M &space)
{
    RigExecReal rawUpper = 0.0, rawLower = 0.0, upper = 0.0, lower = 0.0;
    RigExecTwoBoneIkLengthsKernel(restPoints, M(1.0), 0.0, 0.0, &rawUpper,
                                  &rawLower);
    RigExecTwoBoneIkLengthsKernel(restPoints, space, 0.0, 0.0, &upper, &lower);
    const RigExecReal raw = rawUpper + rawLower;
    return raw > kRigExecLengthEpsilon ? (upper + lower) / raw
                                       : RigExecReal(1.0);
}

/// Analytic two-bone IK with a pole: root, mid and end frames. The end
/// copies the effector at the solved end position. A coincident goal with
/// a degenerate root aim returns the inputs flagged degenerate.
template <class Point, class Double, class F, class P>
std::array<F, 3>
RigExecSolveTwoBoneIkKernel(const F &rootFrame, const F &effectorFrame,
                            const F &poleFrame,
                            const std::array<std::array<Double, 4>, 3> &rest,
                            const P &params)
{
    using S = RigExecScratch;
    using V = chainSolverDetail::ScratchVec;
    using chainSolverDetail::Rotate;
    using chainSolverDetail::Widen;
    const S pi = std::acos(-S(1.0));
    const V root = Widen(rootFrame.points[0]);
    const V goal = Widen(effectorFrame.points[0]);
    const V pole = Widen(poleFrame.points[0]);
    const S l1 = std::max(S(params.upperLength), S(kRigExecMinLength));
    const S l2 = std::max(S(params.lowerLength), S(kRigExecMinLength));
    const S chain = l1 + l2;

    const V toGoal = goal - root;
    const S dist = toGoal.GetLength();
    V aim;
    if (dist > kRigExecLengthEpsilon) {
        aim = toGoal / dist;
    } else {
        const V rootAim = Widen(rootFrame.points[1]);
        if (rootAim.GetLength() < kRigExecLengthEpsilon) {
            std::array<F, 3> failed = {rootFrame, rootFrame, effectorFrame};
            for (F &f : failed)
                f.flags |= chainSolverDetail::kFrameDegenerate;
            return failed;
        }
        aim = rootAim.GetNormalized();
    }

    S reach = dist;
    S s1 = l1, s2 = l2;
    if (params.softDistancePolicy) {
        RigExecLimbSegmentLengthsT<S>(
            l1, l2, dist, (pole - root).GetLength(), (goal - pole).GetLength(),
            RigExecLimbStretchAs<S>(params.limb), &s1, &s2);
        s1 = std::max(s1, S(kRigExecMinLength));
        s2 = std::max(s2, S(kRigExecMinLength));
        reach = std::min(dist, s1 + s2);
    } else {
        const S soft = std::max(S(params.softness), S(0.0)) * chain;
        if (soft > kRigExecLengthEpsilon && dist > chain - soft)
            reach = chain - soft * std::exp(-(dist - (chain - soft)) / soft);
        else if (dist > chain)
            reach = chain;
        if (dist > reach && params.stretch > 0.0) {
            const S factor =
                S(1.0) +
                (dist / chain - S(1.0)) *
                    std::min(std::max(S(params.stretch), S(0.0)), S(1.0));
            if (factor > 1.0) {
                s1 = l1 * factor;
                s2 = l2 * factor;
                reach = std::min(dist, s1 + s2);
            }
        }
    }
    reach = std::min(reach, s1 + s2);
    reach = std::max(reach, std::abs(s1 - s2) + S(kRigExecLengthEpsilon));

    V poleDir = pole - root;
    poleDir -= aim * RrDot(aim, poleDir);
    V bendUp;
    if (poleDir.GetLength() > kRigExecLengthEpsilon) {
        bendUp = poleDir.GetNormalized();
    } else {
        bendUp = Rotate(chainSolverDetail::UnitAcross(aim, Widen(rest[0][2])),
                        aim, S(params.preferredBendRadians));
    }
    if (params.twistRadians != 0.0 && std::isfinite(params.twistRadians))
        bendUp = Rotate(bendUp, aim, S(params.twistRadians));
    V bendAxis = RrCross(aim, bendUp);
    if (bendAxis.GetLength() < kRigExecLengthEpsilon)
        bendAxis = RrCross(aim, Rotate(bendUp, aim, S(0.5) * pi));
    bendAxis.Normalize();

    const S alpha = chainSolverDetail::TriangleAngle(s1, reach, s2);
    const V upperDir = Rotate(aim, bendAxis, alpha);
    const V mid = root + upperDir * s1;
    const V endPos = root + aim * reach;
    const V lowerDir = (endPos - mid).GetNormalized();

    chainSolverDetail::ScratchPoints upper =
        chainSolverDetail::FrameFromAxes(rest[0], root, upperDir, bendUp);
    chainSolverDetail::ScratchPoints lower =
        chainSolverDetail::FrameFromAxes(rest[1], mid, lowerDir, bendUp);
    if (params.scaleSegments) {
        chainSolverDetail::ScaleAlong(&upper, upperDir, s1 / l1);
        chainSolverDetail::ScaleAlong(&lower, lowerDir,
                                      (endPos - mid).GetLength() / l2);
    }

    std::array<F, 3> out;
    out[0] = chainSolverDetail::NarrowFrame<F, Double>(upper);
    out[1] = chainSolverDetail::NarrowFrame<F, Double>(lower);
    if (params.space != decltype(params.space)(1.0)) {
        for (size_t f = 0; f < 2; ++f) {
            for (size_t a = 1; a < 4; ++a) {
                const Double handle = out[f].points[a];
                const RigExecReal length = handle.GetLength();
                if (length < kRigExecLengthEpsilon)
                    continue;
                const Double direction = handle / length;
                const RigExecReal factor =
                    params.space.TransformDir(direction).GetLength();
                out[f].points[a] = direction * (length * factor);
            }
        }
    }

    F end = effectorFrame;
    end.points[0] = chainSolverDetail::Narrow<Double>(endPos);
    out[2] = end;
    return out;
}

/// The spring IK's rest lengths measured in \p space, as
/// RigExecTwoBoneIkLengthsKernel measures a two-bone chain's: each bone's
/// length there over its own.
template <class Double, class M>
std::array<RigExecReal, 3>
RigExecSpringIkSpaceFactorsKernel(
    const std::array<std::array<Double, 4>, 4> &restPoints, const M &space)
{
    std::array<RigExecReal, 3> factors;
    for (size_t i = 0; i < 3; ++i) {
        const RigExecReal raw =
            (restPoints[i + 1][0] - restPoints[i][0]).GetLength();
        const RigExecReal spaced = (space.Transform(restPoints[i + 1][0]) -
                                    space.Transform(restPoints[i][0]))
                                       .GetLength();
        factors[i] =
            raw > kRigExecLengthEpsilon ? spaced / raw : RigExecReal(1.0);
    }
    return factors;
}

/// Spring IK: a planar three-bone chain with a pole, as root, two inner and
/// end frames. The chain keeps the plane it has at rest, carried onto the
/// plane of the root, the goal and the pole, and each joint keeps its rest
/// orientation, turned about that plane's normal. The two inner joints'
/// bends (the angle between the bones a joint joins, to the side it has at
/// rest) move together from their rest values r towards a limit, straight
/// when the goal is farther from the root than the rest end and folded when
/// it is nearer:
///     bend = r + f * w * (limit - r),  w = (1 + bias, 2 - bias),
/// held in [0, pi], at the first f in [0, 1] that puts the end at the goal's
/// distance. The end's distance need not move one way with f, so a goal no
/// f reaches takes the f that comes nearest. The goal's distance is held
/// within \p maxReach times the summed bone lengths, which are measured in
/// \p space. \p bias and \p maxReach are held in [0, 1]. A joint straight
/// at rest bends the first inner joint towards the pole and the second
/// against the first. The end copies the effector at the solved end
/// position. A coincident goal with a degenerate root aim, or a rest chain
/// without length, returns the inputs flagged degenerate.
template <class Double, class F, class M>
std::array<F, 4>
RigExecSolveSpringIkKernel(const F &rootFrame, const F &effectorFrame,
                           const F &poleFrame,
                           const std::array<std::array<Double, 4>, 4> &rest,
                           const M &space, RigExecReal bias,
                           RigExecReal maxReach)
{
    using S = RigExecScratch;
    using V = chainSolverDetail::ScratchVec;
    using chainSolverDetail::Rotate;
    using chainSolverDetail::UnitAcross;
    using chainSolverDetail::Widen;
    const S pi = std::acos(-S(1.0));
    const V root = Widen(rootFrame.points[0]);
    const V goal = Widen(effectorFrame.points[0]);
    const V pole = Widen(poleFrame.points[0]);
    const auto failed = [&] {
        std::array<F, 4> frames = {rootFrame, rootFrame, rootFrame,
                                   effectorFrame};
        for (F &f : frames)
            f.flags |= chainSolverDetail::kFrameDegenerate;
        return frames;
    };

    // The rest chain: its line, the side its first inner joint is on, and
    // each bone's angle from that line. A chain along its own line takes
    // its side from the root rest's own axis, as the two-bone IK does.
    V bones[3];
    for (size_t i = 0; i < 3; ++i)
        bones[i] = Widen(rest[i + 1][0]) - Widen(rest[i][0]);
    V restAim = Widen(rest[3][0]) - Widen(rest[0][0]);
    if (restAim.GetLength() < kRigExecLengthEpsilon)
        restAim = bones[0];
    if (restAim.GetLength() < kRigExecLengthEpsilon)
        return failed();
    restAim.Normalize();
    V restSide = bones[0];
    for (const V &candidate : {bones[0] + bones[1], Widen(rest[0][2])}) {
        if ((restSide - restAim * RrDot(restAim, restSide)).GetLength() >=
            kRigExecLengthEpsilon)
            break;
        restSide = candidate;
    }
    const V restUp = UnitAcross(restAim, restSide);
    const V restNormal = RrCross(restAim, restUp);
    // The solve is in the rest plane, so a bone's length is its length
    // there: what a rest chain leaves the plane by rides along unsolved.
    const std::array<RigExecReal, 3> factors =
        RigExecSpringIkSpaceFactorsKernel(rest, space);
    S restAngles[3], lengths[3];
    for (size_t i = 0; i < 3; ++i) {
        const S along = RrDot(bones[i], restAim);
        const S up = RrDot(bones[i], restUp);
        restAngles[i] = std::atan2(up, along);
        lengths[i] = std::max(std::hypot(along, up) * S(factors[i]),
                              S(kRigExecMinLength));
    }
    S restBends[2], sides[2];
    for (size_t j = 0; j < 2; ++j) {
        const S turn = restAngles[j + 1] - restAngles[j];
        const S wrapped = std::atan2(std::sin(turn), std::cos(turn));
        restBends[j] = std::abs(wrapped);
        sides[j] = wrapped > 0 ? S(1.0) : wrapped < 0 ? S(-1.0) : S(0.0);
    }
    if (sides[0] == 0)
        sides[0] = S(-1.0);
    if (sides[1] == 0)
        sides[1] = -sides[0];

    // The end of the chain, from its first bone, for a pair of bends.
    const auto chainEnd = [&](const S *bends, S *x, S *y) {
        const S a1 = sides[0] * bends[0];
        const S a2 = a1 + sides[1] * bends[1];
        *x = lengths[0] + lengths[1] * std::cos(a1) + lengths[2] * std::cos(a2);
        *y = lengths[1] * std::sin(a1) + lengths[2] * std::sin(a2);
    };
    const auto chainReach = [&](const S *bends) {
        S x = 0, y = 0;
        chainEnd(bends, &x, &y);
        return std::sqrt(x * x + y * y);
    };

    const V toGoal = goal - root;
    const S dist = toGoal.GetLength();
    V aim;
    if (dist > kRigExecLengthEpsilon) {
        aim = toGoal / dist;
    } else {
        const V rootAim = Widen(rootFrame.points[1]);
        if (rootAim.GetLength() < kRigExecLengthEpsilon)
            return failed();
        aim = rootAim.GetNormalized();
    }
    const auto unit = [](RigExecReal value, S fallback) {
        const S v = S(value);
        return std::isfinite(v) ? std::min(std::max(v, S(0.0)), S(1.0))
                                : fallback;
    };
    const S chain = lengths[0] + lengths[1] + lengths[2];
    const S reach = std::min(dist, unit(maxReach, S(1.0)) * chain);
    const S share = unit(bias, S(0.5));
    const S weights[2] = {S(1.0) + share, S(2.0) - share};
    const bool straighten = reach > chainReach(restBends);
    const S limit = straighten ? S(0.0) : pi;
    const auto bendsAt = [&](S f, S *bends) {
        for (size_t j = 0; j < 2; ++j)
            bends[j] = std::min(
                std::max(restBends[j] + f * weights[j] * (limit - restBends[j]),
                         S(0.0)),
                pi);
    };
    const auto reachAt = [&](S f) {
        S bends[2];
        bendsAt(f, bends);
        return chainReach(bends);
    };
    // The chain's reach need not move one way with f (a joint can pass its
    // limit and the end come back), so halving [0, 1] could settle on a
    // later crossing or on none. Even steps of f, and the two f a joint
    // comes to its limit at, bracket the first crossing instead.
    constexpr int steps = chainSolverDetail::kSpringIkSamples;
    S samples[steps + 3];
    for (int k = 0; k <= steps; ++k)
        samples[k] = S(k) / S(steps);
    samples[steps + 1] = S(1.0) / weights[0];
    samples[steps + 2] = S(1.0) / weights[1];
    std::sort(samples, samples + steps + 3);
    const auto before = [&](S f) { return (reachAt(f) < reach) == straighten; };
    S low = 0.0, high = 0.0;
    size_t nearest = 0;
    S least = std::abs(reachAt(samples[0]) - reach);
    bool crossed = false;
    for (size_t k = 1; k < size_t(steps) + 3 && !crossed; ++k) {
        const S sampled = reachAt(samples[k]);
        if ((sampled < reach) == straighten) {
            const S miss = std::abs(sampled - reach);
            if (miss + chainSolverDetail::kSpringIkReachEpsilon < least) {
                // A later sample has to be nearer by more than rounding.
                least = miss;
                nearest = k;
            }
            continue;
        }
        low = samples[k - 1];
        high = samples[k];
        crossed = true;
    }
    if (crossed) {
        for (int step = 0; step < chainSolverDetail::kSpringIkHalvings;
             ++step) {
            const S mid = S(0.5) * (low + high);
            if (before(mid))
                low = mid;
            else
                high = mid;
        }
    } else {
        // No f reaches: the nearest one, so the chain comes to rest where
        // its last reachable goal left it. That is the nearest sample, the
        // first where several are as near, unless an f between the samples
        // either side of it is nearer still.
        const auto miss = [&](S f) { return std::abs(reachAt(f) - reach); };
        const S tie = chainSolverDetail::kSpringIkReachEpsilon;
        low = samples[nearest > 0 ? nearest - 1 : 0];
        high = samples[std::min(nearest + 1, size_t(steps) + 2)];
        for (int step = 0; step < chainSolverDetail::kSpringIkHalvings;
             ++step) {
            const S third = (high - low) / S(3.0);
            if (miss(high - third) + tie < miss(low + third))
                low += third;
            else
                high -= third;
        }
        if (!(miss(low) + tie < miss(samples[nearest])))
            low = samples[nearest];
    }
    S bends[2];
    bendsAt(low, bends);
    S endX = 0, endY = 0;
    chainEnd(bends, &endX, &endY);
    const S lean = std::atan2(endY, endX);
    const S angles[3] = {-lean, sides[0] * bends[0] - lean,
                         sides[0] * bends[0] + sides[1] * bends[1] - lean};

    // The rest plane carried onto the root, goal and pole, then each bone
    // turned in it from its rest angle to its solved one. A pole on the
    // root's line to the goal leaves the plane to the root rest's own axis.
    V poleSide = pole - root;
    if ((poleSide - aim * RrDot(aim, poleSide)).GetLength() <
        kRigExecLengthEpsilon)
        poleSide = Widen(rest[0][2]);
    const V up = UnitAcross(aim, poleSide);
    const V normal = RrCross(aim, up);
    const auto carried = [&](const V &v, S turn) {
        return Rotate(aim * RrDot(v, restAim) + up * RrDot(v, restUp) +
                          normal * RrDot(v, restNormal),
                      normal, turn);
    };
    std::array<F, 4> out;
    V origin = root;
    for (size_t i = 0; i < 3; ++i) {
        const S turn = angles[i] - restAngles[i];
        chainSolverDetail::ScratchPoints points;
        points[0] = origin;
        for (size_t a = 1; a < 4; ++a)
            points[a] = carried(Widen(rest[i][a]), turn);
        out[i] = chainSolverDetail::NarrowFrame<F, Double>(points);
        if (RrDot(RrCross(points[1], points[2]), points[3]) < 0)
            out[i].flags |= chainSolverDetail::kFrameReflected;
        origin += carried(bones[i], turn) * S(factors[i]);
    }
    if (space != M(1.0)) {
        for (size_t f = 0; f < 3; ++f) {
            for (size_t a = 1; a < 4; ++a) {
                const Double handle = out[f].points[a];
                const RigExecReal length = handle.GetLength();
                if (length < kRigExecLengthEpsilon)
                    continue;
                const Double direction = handle / length;
                const RigExecReal factor =
                    space.TransformDir(direction).GetLength();
                out[f].points[a] = direction * (length * factor);
            }
        }
    }
    F end = effectorFrame;
    end.points[0] = chainSolverDetail::Narrow<Double>(origin);
    out[3] = end;
    return out;
}

} // namespace rigExec

#endif
