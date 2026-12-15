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
/// first one that reaches, then halves the bracket until it holds no other
/// fraction.
constexpr int kSpringIkSamples = 32;
/// A spring IK chain of up to this many bones is solved without the heap.
constexpr size_t kSpringIkHeldBones = 8;

/// \p count values of a solve's working state: in place up to \p Inline of
/// them and on the heap past that.
template <class T, size_t Inline> class Held {
public:
    explicit Held(size_t count, const T &value = T()) : _size(count)
    {
        if (count > Inline) {
            _more.assign(count, value);
            _data = _more.data();
        } else {
            _held.fill(value);
            _data = _held.data();
        }
    }
    Held(const Held &) = delete;
    Held &operator=(const Held &) = delete;

    T &operator[](size_t i)
    {
        return _data[i];
    }
    const T &operator[](size_t i) const
    {
        return _data[i];
    }
    T *begin()
    {
        return _data;
    }
    T *end()
    {
        return _data + _size;
    }
    T *data()
    {
        return _data;
    }
    const T *data() const
    {
        return _data;
    }
    size_t size() const
    {
        return _size;
    }

private:
    std::array<T, Inline> _held;
    std::vector<T> _more;
    T *_data;
    size_t _size;
};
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

/// The handles of \p count solved \p frames measured in \p space, which
/// the chain's lengths were taken in: each keeps its direction and takes
/// the length \p space gives it.
template <class F, class M>
void
SpaceHandles(const M &space, F *frames, size_t count)
{
    for (size_t f = 0; space != M(1.0) && f < count; ++f) {
        for (size_t a = 1; a < 4; ++a) {
            const auto handle = frames[f].points[a];
            const RigExecReal length = handle.GetLength();
            if (length < kRigExecLengthEpsilon)
                continue;
            const auto direction = handle / length;
            const RigExecReal factor =
                space.TransformDir(direction).GetLength();
            frames[f].points[a] = direction * (length * factor);
        }
    }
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
    chainSolverDetail::SpaceHandles(params.space, out.data(), 2);

    F end = effectorFrame;
    end.points[0] = chainSolverDetail::Narrow<Double>(endPos);
    out[2] = end;
    return out;
}

/// The spring IK's rest lengths measured in \p space, as
/// RigExecTwoBoneIkLengthsKernel measures a two-bone chain's: each bone's
/// length there over its own, into \p factors for the \p jointCount - 1
/// bones of \p restPoints.
template <class Double, class M>
void
RigExecSpringIkSpaceFactorsKernel(const std::array<Double, 4> *restPoints,
                                  size_t jointCount, const M &space,
                                  RigExecReal *factors)
{
    for (size_t i = 0; i + 1 < jointCount; ++i) {
        const RigExecReal raw =
            (restPoints[i + 1][0] - restPoints[i][0]).GetLength();
        const RigExecReal spaced = (space.Transform(restPoints[i + 1][0]) -
                                    space.Transform(restPoints[i][0]))
                                       .GetLength();
        factors[i] =
            raw > kRigExecLengthEpsilon ? spaced / raw : RigExecReal(1.0);
    }
}

/// Spring IK: a planar chain of three bones or more, as its root, inner and
/// end frames into \p out (\p jointCount of them, the rests in \p rest). The chain
/// keeps the plane it has at rest, carried onto the plane of the root, the
/// goal and the pole, and each joint keeps its rest orientation, turned
/// about that plane's normal. With no \p poleFrame, or one on the root's
/// line to the goal, the plane is the root rest's own.
///
/// The inner joints' bends (the angle between the bones a joint joins, to
/// the side it has at rest) move together from their rest values r towards
/// a limit, straight when the goal is farther from the root than the rest
/// end and folded when it is nearer:
///     bend_j = r_j + f * w_j * (limit - r_j),
/// held in [0, pi], at the first f that puts the end at the goal's
/// distance. \p weights holds one w per inner joint, in chain order; a
/// negative or non-finite one is 0, which holds its joint at rest, and
/// fewer than the inner joints share the bend evenly. f runs from 0 until
/// every weighted joint is at its limit, so only the weights' ratios count.
/// The limit changes side at the rest reach: the bends are continuous
/// there and their rate against the goal's distance is not, as measured on
/// Maya's ikSpringSolver.
///
/// The end's distance need not move one way with f, so a goal no f reaches
/// takes the f that comes nearest. The goal's distance is held within
/// \p maxReach (in [0, 1]) times the summed bone lengths, which are
/// measured in \p space. A joint straight at rest bends against the joint
/// before it, the first inner one towards the pole. \p twistRadians turns
/// the plane about the root's line to the goal, as the two-bone IK's
/// twist. The end copies the effector at the solved end position. Fewer than four joints, a
/// coincident goal with a degenerate root aim, or a rest chain without
/// length, return the inputs flagged degenerate.
template <class Double, class F, class M, class W>
void
RigExecSolveSpringIkKernel(const F &rootFrame, const F &effectorFrame,
                           const F *poleFrame,
                           const std::array<Double, 4> *rest, size_t jointCount,
                           const M &space, const W *weights, size_t weightCount,
                           RigExecReal maxReach, F *out,
                           RigExecReal twistRadians = RigExecReal(0.0))
{
    using S = RigExecScratch;
    using V = chainSolverDetail::ScratchVec;
    using chainSolverDetail::Rotate;
    using chainSolverDetail::UnitAcross;
    using chainSolverDetail::Widen;
    const S pi = std::acos(-S(1.0));
    const V root = Widen(rootFrame.points[0]);
    const V goal = Widen(effectorFrame.points[0]);
    const auto failed = [&] {
        for (size_t i = 0; i < jointCount; ++i) {
            out[i] = i + 1 < jointCount ? rootFrame : effectorFrame;
            out[i].flags |= chainSolverDetail::kFrameDegenerate;
        }
    };
    if (jointCount < 4)
        return failed();
    const size_t boneCount = jointCount - 1, innerCount = jointCount - 2;
    constexpr size_t inPlace = chainSolverDetail::kSpringIkHeldBones;
    using Scalars = chainSolverDetail::Held<S, inPlace>;

    // The rest chain: its line, the side its first inner joint is on, and
    // each bone's angle from that line. A chain along its own line takes
    // its side from the root rest's own axis, as the two-bone IK does.
    chainSolverDetail::Held<V, inPlace> bones(boneCount);
    for (size_t i = 0; i < boneCount; ++i)
        bones[i] = Widen(rest[i + 1][0]) - Widen(rest[i][0]);
    V restAim = Widen(rest[boneCount][0]) - Widen(rest[0][0]);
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
    chainSolverDetail::Held<RigExecReal, inPlace> factors(boneCount);
    RigExecSpringIkSpaceFactorsKernel(rest, jointCount, space, factors.data());
    Scalars restAngles(boneCount), lengths(boneCount);
    S chain = 0.0;
    for (size_t i = 0; i < boneCount; ++i) {
        const S along = RrDot(bones[i], restAim);
        const S up = RrDot(bones[i], restUp);
        restAngles[i] = std::atan2(up, along);
        lengths[i] = std::max(std::hypot(along, up) * S(factors[i]),
                              S(kRigExecMinLength));
        chain += lengths[i];
    }
    Scalars restBends(innerCount), sides(innerCount);
    for (size_t j = 0; j < innerCount; ++j) {
        const S turn = restAngles[j + 1] - restAngles[j];
        const S wrapped = std::atan2(std::sin(turn), std::cos(turn));
        restBends[j] = std::abs(wrapped);
        sides[j] = wrapped > 0 ? S(1.0) : wrapped < 0 ? S(-1.0) : S(0.0);
        if (sides[j] == 0)
            sides[j] = j ? -sides[j - 1] : S(-1.0);
    }

    // The end of the chain, from its first bone, for its inner bends.
    const auto chainEnd = [&](const Scalars &bends, S *x, S *y) {
        S angle = 0.0;
        *x = lengths[0];
        *y = 0.0;
        for (size_t j = 0; j < innerCount; ++j) {
            angle += sides[j] * bends[j];
            *x += lengths[j + 1] * std::cos(angle);
            *y += lengths[j + 1] * std::sin(angle);
        }
    };
    const auto chainReach = [&](const Scalars &bends) {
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
    const S held = S(maxReach);
    const S reach = std::min(
        dist, (std::isfinite(held) ? std::min(std::max(held, S(0.0)), S(1.0))
                                   : S(1.0)) *
                  chain);
    // f ends where the last weighted joint comes to its limit, and at 1
    // when they all have by then.
    Scalars shares(innerCount, S(1.0));
    S last = 1.0;
    for (size_t j = 0; j < innerCount && weightCount >= innerCount; ++j) {
        const S w = S(weights[j]);
        shares[j] = std::isfinite(w) && w > 0 ? w : S(0.0);
        if (shares[j] > 0)
            last = std::max(last, S(1.0) / shares[j]);
    }
    const bool straighten = reach > chainReach(restBends);
    const S limit = straighten ? S(0.0) : pi;
    Scalars bends(innerCount);
    const auto reachAt = [&](S f) {
        for (size_t j = 0; j < innerCount; ++j)
            bends[j] = std::min(
                std::max(restBends[j] + f * shares[j] * (limit - restBends[j]),
                         S(0.0)),
                pi);
        return chainReach(bends);
    };
    // The chain's reach need not move one way with f (a joint can pass its
    // limit and the end come back), so halving the whole of it could settle
    // on a later crossing or on none. Even steps of f, and each f a joint
    // comes to its limit at, bracket the first crossing instead.
    constexpr int steps = chainSolverDetail::kSpringIkSamples;
    chainSolverDetail::Held<S, size_t(steps) + 1 + inPlace> samples(
        size_t(steps) + 1 + innerCount, last);
    for (int k = 0; k < steps; ++k)
        samples[size_t(k)] = last * S(k) / S(steps);
    for (size_t j = 0; j < innerCount; ++j)
        if (shares[j] > 0)
            samples[size_t(steps) + 1 + j] = S(1.0) / shares[j];
    std::sort(samples.begin(), samples.end());
    const auto before = [&](S f) { return (reachAt(f) < reach) == straighten; };
    S low = 0.0, high = 0.0;
    size_t nearest = 0;
    S least = std::abs(reachAt(samples[0]) - reach);
    bool crossed = false;
    for (size_t k = 1; k < samples.size() && !crossed; ++k) {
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
        for (;;) {
            const S mid = S(0.5) * (low + high);
            if (mid == low || mid == high)
                break;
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
        high = samples[std::min(nearest + 1, samples.size() - 1)];
        for (;;) {
            const S third = (high - low) / S(3.0);
            if (!(low + third > low && high - third < high))
                break;
            if (miss(high - third) + tie < miss(low + third))
                low += third;
            else
                high -= third;
        }
        if (!(miss(low) + tie < miss(samples[nearest])))
            low = samples[nearest];
    }
    reachAt(low);
    S endX = 0, endY = 0;
    chainEnd(bends, &endX, &endY);
    const S lean = std::atan2(endY, endX);

    // The rest plane carried onto the root, goal and pole, then each bone
    // turned in it from its rest angle to its solved one.
    V poleSide = poleFrame ? Widen(poleFrame->points[0]) - root : V(0.0);
    if ((poleSide - aim * RrDot(aim, poleSide)).GetLength() <
        kRigExecLengthEpsilon)
        poleSide = Widen(rest[0][2]);
    V up = UnitAcross(aim, poleSide);
    if (twistRadians != 0.0 && std::isfinite(twistRadians))
        up = Rotate(up, aim, S(twistRadians));
    const V normal = RrCross(aim, up);
    const auto carried = [&](const V &v, S turn) {
        return Rotate(aim * RrDot(v, restAim) + up * RrDot(v, restUp) +
                          normal * RrDot(v, restNormal),
                      normal, turn);
    };
    V origin = root;
    S bent = 0.0;
    for (size_t i = 0; i < boneCount; ++i) {
        if (i)
            bent += sides[i - 1] * bends[i - 1];
        const S turn = bent - lean - restAngles[i];
        chainSolverDetail::ScratchPoints points;
        points[0] = origin;
        for (size_t a = 1; a < 4; ++a)
            points[a] = carried(Widen(rest[i][a]), turn);
        out[i] = chainSolverDetail::NarrowFrame<F, Double>(points);
        if (RrDot(RrCross(points[1], points[2]), points[3]) < 0)
            out[i].flags |= chainSolverDetail::kFrameReflected;
        origin += carried(bones[i], turn) * S(factors[i]);
    }
    chainSolverDetail::SpaceHandles(space, out, boneCount);
    out[boneCount] = effectorFrame;
    out[boneCount].points[0] = chainSolverDetail::Narrow<Double>(origin);
}

/// The spring IK of a three-bone chain whose two inner joints share the
/// bend by \p bias in [0, 1]: weights 1 + bias and 2 - bias.
template <class Double, class F, class M>
std::array<F, 4>
RigExecSolveSpringIkKernel(const F &rootFrame, const F &effectorFrame,
                           const F &poleFrame,
                           const std::array<std::array<Double, 4>, 4> &rest,
                           const M &space, RigExecReal bias,
                           RigExecReal maxReach)
{
    const RigExecScratch b = RigExecScratch(bias);
    const RigExecScratch share =
        std::isfinite(b) ? std::min(std::max(b, 0.0), 1.0) : 0.5;
    const RigExecScratch weights[2] = {1.0 + share, 2.0 - share};
    std::array<F, 4> solved;
    RigExecSolveSpringIkKernel(rootFrame, effectorFrame, &poleFrame,
                               rest.data(), rest.size(), space, weights,
                               size_t(2), maxReach, solved.data());
    return solved;
}

/// The spring IK as its node shares the bend: by \p weights when they are
/// one per inner joint, else by \p bias on a three-bone chain and evenly
/// on a longer one.
template <class Double, class F, class M, class W>
void
RigExecSolveSpringIkKernel(const F &rootFrame, const F &effectorFrame,
                           const F *poleFrame,
                           const std::array<Double, 4> *rest, size_t jointCount,
                           const M &space, const W *weights, size_t weightCount,
                           RigExecReal bias, RigExecReal maxReach,
                           RigExecReal twistRadians, F *out)
{
    if (jointCount >= 4 && weightCount == jointCount - 2)
        return RigExecSolveSpringIkKernel(rootFrame, effectorFrame, poleFrame,
                                          rest, jointCount, space, weights,
                                          weightCount, maxReach, out,
                                          twistRadians);
    const RigExecScratch b = RigExecScratch(bias);
    const RigExecScratch share =
        std::isfinite(b) ? std::min(std::max(b, 0.0), 1.0) : 0.5;
    const RigExecScratch shared[2] = {1.0 + share, 2.0 - share};
    RigExecSolveSpringIkKernel(rootFrame, effectorFrame, poleFrame, rest,
                               jointCount, space, shared,
                               size_t(jointCount == 4 ? 2 : 0), maxReach, out,
                               twistRadians);
}

} // namespace rigExec

#endif
