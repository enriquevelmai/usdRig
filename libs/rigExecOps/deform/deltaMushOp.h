#ifndef RIGEXEC_OPS_DEFORM_DELTA_MUSH_OP_H
#define RIGEXEC_OPS_DEFORM_DELTA_MUSH_OP_H

/// Delta mush: smooths the points, then restores the rest pose's detail in
/// frames transported from the smoothed rest. The kernel is
/// rigExecMath/deltaMushKernel.h.

#include "rigExecMath/deltaMushSettings.h"
#include "rigExecMath/real.h"
#include "rigExecOps/library.h"
#include "rigExecStdTypes/stdTypes.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace rigExecOps {

/// What a delta mush is configured with at compile.
struct DeltaMushPayload {
    int iterations = 10;
    rigExec::RigExecReal step = 0.5;
    bool pinBorders = true;
    rigExec::RigExecReal distanceWeight = 0.0;
    rigExec::RigExecReal displacement = 1.0;
    rigExec::RigExecDeltaMushSettings settings;
    /// Runs once over every point instead of group by group: what cuts its
    /// groups' reach can move per frame.
    bool whole = false;

    bool operator==(const DeltaMushPayload &o) const
    {
        return iterations == o.iterations && step == o.step &&
               pinBorders == o.pinBorders &&
               distanceWeight == o.distanceWeight &&
               displacement == o.displacement && settings == o.settings &&
               whole == o.whole;
    }
};

const rigExec::RigExecOpHandle &DeltaMush();

// Points and Rest (Vec3fArray), Counts and Indices (IntArray), optional
// ComputationToTarget (Mat4d, unfed identity; the rest is already in
// computation space) and Envelope (FloatArray, as the point ops), Out.
// An unusable computation map or topology is an error.
//
// A mover's own inputs come as Enabled (Bool; false passes the points
// through), DefaultWeight (Float; finite and in [0, 1] or an error) and a
// weight object's packet as Packet (PointWeights; an error when it does not
// resolve), at most one of Envelope, DefaultWeight and Packet fed; Written
// (IntArray, ascending [begin, end) pairs) the points the revision writes,
// an error when the packet's weights reach past them. Step, DistanceWeight
// and Displacement (Float), PinBorders and OnlySmooth (Bool), Smoothing and
// FrameTransport (Int, the settings' enum values) and SmoothWeights
// (FloatArray), Iterations (Int), Edges (IntArray) and InwardConstraint and
// OutwardConstraint (Float) override the payload's settings when fed.
// Constraints outside [0, 1], or nonzero under a smoothing they are not
// defined for, are an error. Frame (Mat4d)
// composes after ComputationToTarget. Base (Vec3fArray) is the rest when
// Rest is empty, which a map other than the identity or a Frame refuses
// unless the mover only smooths.
const rigExec::RigExecPortHandle &DeltaMushPoints();
const rigExec::RigExecPortHandle &DeltaMushRest();
const rigExec::RigExecPortHandle &DeltaMushCounts();
const rigExec::RigExecPortHandle &DeltaMushIndices();
const rigExec::RigExecPortHandle &DeltaMushComputationToTarget();
const rigExec::RigExecPortHandle &DeltaMushEnvelope();
const rigExec::RigExecPortHandle &DeltaMushOut();
const rigExec::RigExecPortHandle &DeltaMushEnabled();
const rigExec::RigExecPortHandle &DeltaMushDefaultWeight();
const rigExec::RigExecPortHandle &DeltaMushPacket();
const rigExec::RigExecPortHandle &DeltaMushWritten();
const rigExec::RigExecPortHandle &DeltaMushStep();
const rigExec::RigExecPortHandle &DeltaMushPinBorders();
const rigExec::RigExecPortHandle &DeltaMushDistanceWeight();
const rigExec::RigExecPortHandle &DeltaMushDisplacement();
const rigExec::RigExecPortHandle &DeltaMushSmoothing();
const rigExec::RigExecPortHandle &DeltaMushFrameTransport();
const rigExec::RigExecPortHandle &DeltaMushSmoothWeights();
const rigExec::RigExecPortHandle &DeltaMushOnlySmooth();
const rigExec::RigExecPortHandle &DeltaMushFrame();
const rigExec::RigExecPortHandle &DeltaMushBase();
const rigExec::RigExecPortHandle &DeltaMushIterations();
const rigExec::RigExecPortHandle &DeltaMushEdges();
const rigExec::RigExecPortHandle &DeltaMushInwardConstraint();
const rigExec::RigExecPortHandle &DeltaMushOutwardConstraint();

/// A delta mush node's settings as it runs with them: \p p enters as its
/// payload, and each settings input \p fed gives (the port's value, or null
/// where nothing feeds it) takes its field's place, a list copied only when
/// it differs from the one \p p holds. False, with \p why, for a value the
/// op refuses.
template <class Fed>
bool
ResolveDeltaMush(const Fed &fed, DeltaMushPayload *p, const char **why)
{
    using rigExec::RigExecDeltaMushFrameTransport;
    using rigExec::RigExecDeltaMushSmoothing;
    const auto fail = [why](const char *text) {
        *why = text;
        return false;
    };
    const auto scalar = [&fed](const rigExec::RigExecPortHandle &port,
                               auto *field) {
        using Value = std::remove_pointer_t<decltype(field)>;
        using Wire = std::conditional_t<
            std::is_same_v<Value, bool>, uint8_t,
            std::conditional_t<std::is_integral_v<Value>, int32_t, float>>;
        if (const void *value = fed(port))
            *field = Value(*static_cast<const Wire *>(value));
    };
    const auto list = [&fed](const rigExec::RigExecPortHandle &port,
                             auto *field) {
        using Item =
            typename std::remove_pointer_t<decltype(field)>::value_type;
        const auto *value =
            static_cast<const rigExecStd::RigExecArray<Item> *>(fed(port));
        if (value && (field->size() != value->Size() ||
                      !std::equal(field->begin(), field->end(), value->Data())))
            field->assign(value->Data(), value->Data() + value->Size());
    };
    scalar(DeltaMushIterations(), &p->iterations);
    scalar(DeltaMushStep(), &p->step);
    scalar(DeltaMushPinBorders(), &p->pinBorders);
    scalar(DeltaMushDistanceWeight(), &p->distanceWeight);
    scalar(DeltaMushDisplacement(), &p->displacement);
    rigExec::RigExecDeltaMushSettings &s = p->settings;
    int32_t smoothing = int32_t(s.smoothing),
            transport = int32_t(s.frameTransport);
    scalar(DeltaMushSmoothing(), &smoothing);
    scalar(DeltaMushFrameTransport(), &transport);
    if (smoothing < 0 ||
        smoothing > int32_t(RigExecDeltaMushSmoothing::LengthWeighted))
        return fail("inputs:smoothing names no smoothing");
    if (transport < 0 ||
        transport > int32_t(RigExecDeltaMushFrameTransport::Triangle))
        return fail("inputs:frameTransport names no frame transport");
    s.smoothing = RigExecDeltaMushSmoothing(smoothing);
    s.frameTransport = RigExecDeltaMushFrameTransport(transport);
    list(DeltaMushSmoothWeights(), &s.smoothWeights);
    list(DeltaMushEdges(), &s.edges);
    scalar(DeltaMushOnlySmooth(), &s.onlySmooth);
    scalar(DeltaMushInwardConstraint(), &s.inwardConstraint);
    scalar(DeltaMushOutwardConstraint(), &s.outwardConstraint);
    if (!rigExec::deltaMushDetail::ConstraintsInRange(s))
        return fail("inputs:inwardConstraint or inputs:outwardConstraint is "
                    "not finite or outside [0, 1]");
    if (!rigExec::deltaMushDetail::ConstraintsValid(s, p->distanceWeight))
        return fail("inputs:inwardConstraint and inputs:outwardConstraint are "
                    "not held by lengthWeighted smoothing and are unverified "
                    "with a distanceWeight: use simple smoothing, or rest "
                    "smoothing with no distanceWeight");
    return true;
}

} // namespace rigExecOps

#endif
