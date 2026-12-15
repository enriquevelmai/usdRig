// RigExec authoring API.
// A programmatic, fluent way to create and wire the prims a RigExec rig is
// made of -- controls, joints, solvers, constraints, weight objects, and
// mover chains -- directly on a UsdStage. The engine itself authors nothing;
// this library is the authoring side of that contract: it writes exactly the
// typed prims, attributes, and relationships the RigExecRigEvaluator
// discovers (type-name based, codeless schema), and nothing else.
// Conventions mirrored from the examples/ assets:
//   <rig>/Controls/<name>    RigExecControl prims (flat)
//   <rig>/Joints/<name>      RigExecJoint prims (nestable; rest:space is an
//                            asset-space bind transform when solver-posed)
//   <rig>/Solvers/<name>     aggregate solvers (FK, IK, blend, twist, ribbon)
//   <rig>/Weights/<name>     weight objects
//   <rig>/Movers/<chain>     mover chains; top-level operations are siblings
//                            and may themselves own child movers. The evaluator
//                            executes them in REVERSE composed child order
//                            (bottom-to-top stack walk) -- so ADD ORDER IS
//                            REVERSE APPLICATION ORDER: the last added runs
//                            first. Add outermost passes first.
#ifndef RIGEXEC_AUTHORING_BUILDER_H
#define RIGEXEC_AUTHORING_BUILDER_H

#include "rigExecSchema/schemaNames.h"
#include "pxr/pxr.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/quatf.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/usd/sdf/path.h"
#include "pxr/base/tf/token.h"
#include "pxr/base/vt/value.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/stage.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace rigExec {

/// Base of every handle the builder returns. A handle is a cheap value: it
/// keeps the stage alive and names one schema-typed prim. All setters author
/// into the stage's current edit target immediately (no deferred commit).
class RigExecHandleBase {
public:
    RigExecHandleBase() = default;
    RigExecHandleBase(UsdStageRefPtr stage, SdfPath path)
        : _stage(std::move(stage)), _path(std::move(path))
    {
        const UsdPrim prim = _stage && !_path.IsEmpty()
                                 ? _stage->GetPrimAtPath(_path)
                                 : UsdPrim();
        if (prim) {
            _schemaType = prim.GetTypeName();
        }
    }

    bool IsValid() const
    {
        if (!_stage || _path.IsEmpty() || _schemaType.IsEmpty()) {
            return false;
        }
        const UsdPrim prim = _stage->GetPrimAtPath(_path);
        return prim && prim.GetTypeName() == _schemaType;
    }
    UsdPrim GetPrim() const
    {
        return IsValid() ? _stage->GetPrimAtPath(_path) : UsdPrim();
    }
    UsdStageRefPtr GetStage() const
    {
        return _stage;
    }
    const SdfPath &GetPath() const
    {
        return _path;
    }
    const TfToken &GetSchemaTypeName() const
    {
        return _schemaType;
    }
    std::string GetName() const
    {
        return _path.GetName();
    }

    /// Set a schema-declared attribute, retaining the explicit Sdf type-name
    /// argument for source compatibility. The requested type must exactly
    /// equal the active composed prim definition; undeclared/custom
    /// attributes are rejected before any property spec is authored.
    void SetAttr(const char *name, const TfToken &typeName, VtValue value);

protected:
    /// Author an ordered relationship target list (order is semantic for
    /// rigExec:sources / controls / joints / inputWeights / samples).
    void SetRel(const char *name, const std::vector<SdfPath> &targets);
    /// Apply a registered single-apply API schema identifier. This is strict:
    /// unavailable/inapplicable schemas and failed application throw.
    void ApplyApi(const TfToken &apiSchemaName);

    UsdStageRefPtr _stage;
    SdfPath _path;
    TfToken _schemaType;
};

/// Common authored contract of every operation carrying RigExecMoverAPI.
class RigExecMoverHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Shape-preserving enable/disable (inputs:enabled).
    void SetEnabled(bool enabled);
    /// Common normalized envelope. Zero passes the preceding value through;
    /// one applies the mover in full. Used whenever no weight object is bound.
    void SetDefaultWeight(float weight);
    /// Optional target-compatible weight field. A bound object supersedes
    /// inputs:defaultWeight; an empty path clears the binding.
    void SetWeightObject(const SdfPath &path);
    /// Replace the exact authored write set (rigExec:moves).
    void SetMoves(const std::vector<SdfPath> &targets);
    /// Author canonical rigExecReadPhase metadata on a declared input
    /// relationship or attribute of this mover.
    void SetReadPhase(const TfToken &propertyName, const std::string &phase);
};

/// A RigExecControl: animator-facing xformable (spec section 4.1).
class RigExecControlHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Local-to-world bind transform (rest:space, orthonormalized by the
    /// engine).
    void SetRestSpace(const GfMatrix4d &m);
    /// Author avars:tx/ty/tz (local translation, applied after rest).
    void SetAvarTranslation(double tx, double ty, double tz);
    /// Author avars:rx/ry/rz in degrees plus avars:rotationOrder.
    void SetAvarRotation(double rx, double ry, double rz,
                         const TfToken &order = TfToken(SchemaValueText::xyz));
    /// Author finite avars:sx/sy/sz (local scale; identity is 1,1,1).
    /// Magnitudes below 1e-4 are raised to that floor with sign preserved.
    void SetAvarScale(double sx, double sy, double sz);
    void SetAvarSpin(double degrees);
    /// Author avars:rotationSign: per axis +1, or -1 to declare that this
    /// control is its twin's mirror, so the same rotation value turns the
    /// two limbs into each other. Identity at rest. Anything but +1/-1
    /// throws.
    void SetRotationSign(double sx, double sy, double sz);
    /// RigExecControlAPI rigExec:channelRole (pose | switch | tweak).
    void SetChannelRole(const TfToken &role);
};

/// A RigExecJoint: a solver-posed output xformable. When posed by a solver
/// its rest:space is the asset-space bind transform; an unposed joint follows
/// its namespace parent's posed space with local rest offsets and avars.
class RigExecJointHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    void SetRestSpace(const GfMatrix4d &m);
    void SetAvarTranslation(double tx, double ty, double tz);
    void SetAvarRotation(double rx, double ry, double rz,
                         const TfToken &order = TfToken(SchemaValueText::xyz));
    /// Same signed 1e-4 local-scale floor as RigExecControlHandle.
    void SetAvarScale(double sx, double sy, double sz);
    void SetAvarSpin(double degrees);
    /// As RigExecControlHandle::SetRotationSign.
    void SetRotationSign(double sx, double sy, double sz);
};

/// One aggregate solver's handle. Solvers publish computePointFrameArray and
/// pose the ordered joints named on rigExec:joints (list position is the
/// element index).
class RigExecSolverHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Ordered output joints posed by this solver.
    void SetJoints(const std::vector<RigExecJointHandle> &joints);
    void SetJoints(const std::vector<SdfPath> &paths);

protected:
    void _SetSingleRel(const char *name, const SdfPath &target);
};

/// RigExecFkChain: composes ordered controls down the hierarchy.
class RigExecFkChainHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    /// Ordered driving controls (rigExec:controls).
    void SetControls(const std::vector<RigExecControlHandle> &controls);
    void SetControls(const std::vector<SdfPath> &paths);
    /// world | parentRelative (rigExec:controlSpace): whether each control's
    /// posed frame already carries the motion of the control before it.
    /// Use parentRelative for controls nested one under the next (AddControl
    /// with a parent) so they travel with their parent, FK style,
    /// without the solver applying that motion twice. The joints pose the
    /// same either way. Any other token is rejected.
    void SetControlSpace(const TfToken &space);
    /// Optional base frame (rigExec:startFrame): the joint or control the
    /// chain hangs from. The solver composes every element onto that
    /// provider's rest-to-pose delta, so the chain rides it. Unauthored
    /// (or an empty path, which clears it) leaves the absolute behaviour
    /// untouched. Use it when the chain's joints are namespace
    /// children of something ANOTHER solver poses -- the fingers under a
    /// wrist driven by the arm's IK/FK blend -- where nesting the first
    /// control cannot work: a solver-posed joint is an absolute override
    /// and namespace pose does not propagate through it.
    void SetStartFrame(const SdfPath &path);
    /// none | parent (rigExec:startFramePolicy): who names the start
    /// provider when rigExec:startFrame has no authored targets. `parent`
    /// has the compiler derive it from the joint hierarchy -- the
    /// nearest namespace ancestor of the chain's joints that is a joint
    /// or control -- instead of authoring the relationship by hand.
    /// Authored targets always win; anything else is rejected.
    void SetStartFramePolicy(const TfToken &policy);
};

/// RigExecTwoBoneIk.
class RigExecTwoBoneIkHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetRootControl(const SdfPath &path);
    void SetEffectorControl(const SdfPath &path);
    void SetPoleControl(const SdfPath &path);
    /// Deltas added to the measured bone lengths. Bone lengths themselves
    /// are computed from the bound joints' rest positions and cannot be
    /// authored, so these offsets are the only length controls.
    void SetUpperLengthOffset(double offset);
    void SetLowerLengthOffset(double offset);
    void SetPreferredBendRadians(double radians);
    void SetStretch(float stretch);
    void SetSoftness(float softness);
    /// uniformSegments | ... (schema allowedTokens).
    void SetStretchPolicy(const TfToken &policy);
    void SetUnreachablePolicy(const TfToken &policy);
};

/// RigExecSpringIk: planar IK over the ordered rigExec:joints, four or
/// more, whose inner joints share the bend.
class RigExecSpringIkHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetRootControl(const SdfPath &path);
    void SetEffectorControl(const SdfPath &path);
    void SetPoleControl(const SdfPath &path);
    /// Share of the bend each inner joint of a three-bone chain takes,
    /// 0..1: 0 favours the second, 1 the first, 0.5 splits it evenly
    /// (inputs:bias).
    void SetBias(float bias);
    /// One weight per inner joint, in chain order, in place of the bias
    /// (inputs:bendWeights). Zero holds its joint at rest.
    void SetBendWeights(const std::vector<float> &weights);
    /// Degrees the chain's plane turns about the root's line to the goal
    /// (inputs:twist).
    void SetTwist(float degrees);
    /// Longest root-to-effector distance solved for, as a fraction of the
    /// chain length, 0..1 (inputs:maxReach).
    void SetMaxReach(float maxReach);
};

/// RigExecBlendPointFrames: blends two aggregate providers; weight 0 = A, 1 = B.
class RigExecBlendPointFramesHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetInputA(const SdfPath &path);
    void SetInputB(const SdfPath &path);
    void SetWeight(float weight);
    void SetRotationBlend(const TfToken &mode); // shortestArc
    void SetScaleBlend(const TfToken &mode);    // log | linear
};

/// RigExecTwistDistribution: distributes twist over N frames between two providers.
class RigExecTwistDistributionHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetStart(const SdfPath &path);
    void SetEnd(const SdfPath &path);
    void SetCount(int count);
    /// Optional per-frame weights (parallel to the distributed frames).
    void SetWeights(const std::vector<float> &weights);
    /// Additional signed revolutions around the aim axis, including fractions.
    void SetTwistTurns(double turns);
    void SetDistribution(const TfToken &mode); // minimumEnergy
    /// Optional element index per rigExec:joints entry.
    void SetJointElements(const std::vector<int> &elements);
};

/// RigExecRibbon: samples a driver curve into transported frames.
class RigExecRibbonHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetDriverCurve(const SdfPath &path);
    void SetStartFrame(const SdfPath &path);
    void SetEndFrame(const SdfPath &path);
    void SetTwistFrames(const std::vector<SdfPath> &paths);
    void SetSampleCount(int count);
    void SetParameterization(const TfToken &mode); // arcLength | parametric
    void SetJointElements(const std::vector<int> &elements);
};

/// RigExecSplineIk: control-driven spline IK (root/mid/end controls shape a
/// degree-2 B-spline; the ordered rigExec:joints chain is laid along it).
class RigExecSplineIkHandle : public RigExecSolverHandle {
public:
    using RigExecSolverHandle::RigExecSolverHandle;

    void SetRootControl(const SdfPath &path);
    void SetMidControl(const SdfPath &path);
    void SetEndControl(const SdfPath &path);
    /// Per-joint squash/stretch weights, parallel to rigExec:joints (in
    /// chain-slot order). Empty means no thinning.
    void SetVolumeWeights(const std::vector<float> &weights);
    /// curve | chain: what the stretch ratio is measured against.
    void SetRestLength(const TfToken &mode);
    /// Strength of the linear volume preservation, 0..1.
    void SetPreserveVolume(double amount);
    /// Mid control follow point: 0 follows the root, 1 the end.
    void SetMidFollowWeight(double weight);
    /// Additional roll / twist in degrees about the chain.
    void SetRoll(double degrees);
    void SetTwist(double degrees);
    /// Length floor as a fraction of the rest root->end chord, 0 = off
    /// (inputs:minLengthRatio).
    void SetMinLengthRatio(double ratio);
    /// rigid | aim: how the root tangent CV is posed (rigExec:rootTangent).
    void SetRootTangent(const TfToken &mode);
    /// Optional chain slot per rigExec:joints entry (a permutation).
    void SetJointElements(const std::vector<int> &elements);
};

/// Common contract of the FBX-style pose constraints (spec section 4.1). A
/// constraint that revises a transform is ALSO a mover: it carries
/// RigExecMoverAPI and its exact target on rigExec:moves, so it participates
/// in composed post-order application like any other operation.
class RigExecConstraintHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    /// The exact prim or property the constraint revises (rigExec:moves).
    void SetTarget(const SdfPath &target);
    /// Durable authoring lock metadata; it does not disable evaluation.
    void SetLocked(bool locked);

protected:
    void _SetSingleRel(const char *name, const SdfPath &target);
};

/// Base for constraints that blend an ordered set of transform sources.
class RigExecSourceConstraintHandle : public RigExecConstraintHandle {
public:
    using RigExecConstraintHandle::RigExecConstraintHandle;

    /// Ordered sources (rigExec:sources). Order is semantic and identifies
    /// entries in the parallel source weights.
    void SetSources(const std::vector<SdfPath> &paths);
    void SetSources(const std::vector<SdfPath> &paths,
                    const std::vector<float> &weights);
    /// Replace only the parallel weight array. An empty array restores equal
    /// full weights; otherwise the current source count must match exactly.
    void SetSourceWeights(const std::vector<float> &weights);
};

/// RigExecHarmonicsConstraint: secondary motion -- overshoot, lag and jiggle
/// -- of one joint or control from the frames before the current one.
class RigExecHarmonicsConstraintHandle : public RigExecConstraintHandle {
public:
    using RigExecConstraintHandle::RigExecConstraintHandle;

    /// The control or joint the motion is measured in (rigExec:space); an
    /// empty path measures in the rig root.
    void SetSpace(const SdfPath &space);
    /// Oscillations per impulse, frames per oscillation, and phase frames
    /// one frame advances: each finite and above zero.
    void SetWaves(double waves);
    void SetWaveLength(double frames);
    void SetFrequency(double frequency);
    void SetIgnoreFirstFrame(bool ignore);
    void SetMatchVelocity(bool match);
    void SetAmplitude(double amplitude);
    void SetAxisAmplitude(double x, double y, double z);
    /// How fast a ring dies away, finite and >= 0.
    void SetDecay(double decay);
    /// The fraction of the amplitude a ring ends at, in [0,1).
    void SetTermination(double termination);
};

/// RigExecAimConstraint: rotates the target so its aim vector points at the
/// weighted source position.
class RigExecAimConstraintHandle : public RigExecSourceConstraintHandle {
public:
    using RigExecSourceConstraintHandle::RigExecSourceConstraintHandle;

    void SetAffectRotation(bool x, bool y, bool z);
    void SetRotationOffset(double x, double y, double z);
    void SetRotationOrder(const TfToken &order);
    void SetAimVector(double x, double y, double z);     // local space
    void SetUpVector(double x, double y, double z);      // local space
    void SetWorldUpVector(double x, double y, double z); // world space
    /// Legacy single-source spelling (rigExec:aimTarget).
    void SetAimTarget(const SdfPath &path);
    void SetWorldUpObject(const SdfPath &path);
    void SetWorldUpType(const TfToken &type); // none | ...
};

/// RigExecPositionConstraint.
class RigExecPositionConstraintHandle : public RigExecSourceConstraintHandle {
public:
    using RigExecSourceConstraintHandle::RigExecSourceConstraintHandle;

    void SetAffectTranslation(bool x, bool y, bool z);
    void SetTranslationOffset(double x, double y, double z);
};

/// RigExecRotationConstraint.
class RigExecRotationConstraintHandle : public RigExecSourceConstraintHandle {
public:
    using RigExecSourceConstraintHandle::RigExecSourceConstraintHandle;

    void SetAffectRotation(bool x, bool y, bool z);
    void SetRotationOffset(double x, double y, double z);
    void SetRotationOrder(const TfToken &order);
};

/// RigExecScaleConstraint.
class RigExecScaleConstraintHandle : public RigExecSourceConstraintHandle {
public:
    using RigExecSourceConstraintHandle::RigExecSourceConstraintHandle;

    void SetAffectScale(bool x, bool y, bool z);
    void SetScaleOffset(double x, double y, double z);
};

/// RigExecParentConstraint (FBX parent: scale off by default).
class RigExecParentConstraintHandle : public RigExecSourceConstraintHandle {
public:
    using RigExecSourceConstraintHandle::RigExecSourceConstraintHandle;

    void SetAffectTranslation(bool x, bool y, bool z);
    void SetAffectRotation(bool x, bool y, bool z);
    void SetAffectScale(bool x, bool y, bool z);
    void SetRotationOrder(const TfToken &order);
    /// Per-source additive offsets, parallel to rigExec:sources. The parent
    /// constraint is the one operator that reads these double3[] arrays
    /// (inputs:translationOffsets / rotationOffsets [degrees]).
    void SetTranslationOffsets(const std::vector<GfVec3d> &offsets);
    void SetRotationOffsets(const std::vector<GfVec3d> &degrees);
};

/// RigExecSingleChainIkConstraint: solves an inferred namespace chain.
class RigExecSingleChainIkConstraintHandle : public RigExecConstraintHandle {
public:
    using RigExecConstraintHandle::RigExecConstraintHandle;

    void SetFirstJoint(const SdfPath &path);
    void SetEndJoint(const SdfPath &path);
    void SetEffector(const SdfPath &path);
    /// Complete firstJoint-to-endJoint joint chain on rigExec:moves. The
    /// evaluator requires this relationship to equal the inferred namespace
    /// chain, so every joint in order is required for a valid constraint;
    /// the inherited single-target SetTarget cannot express it.
    void SetMoves(const std::vector<SdfPath> &paths);
    void SetPoleVectorObjects(const std::vector<SdfPath> &paths);
    void SetPoleVectorWeights(const std::vector<float> &weights);
    void SetPoleVector(double x, double y, double z);
    void SetTwistDegrees(double degrees);
    void SetSolverMode(const TfToken &mode);     // rotatePlane | ...
    void SetPoleVectorMode(const TfToken &mode); // vector | ...
    void
    SetEvaluationMode(const TfToken &mode); // neverTS | autoDetect | alwaysTS
    void SetOrientationMode(const TfToken &mode); // aimX | preserve
};

/// Common contract of weight objects: a total scalar field over the logical
/// elements of one exact target (spec section 4.1).
class RigExecWeightHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Canonical prim or exact property carrying the weighted domain.
    void SetTarget(const SdfPath &target);
    /// constant | dense | sparse (authored objects).
    void SetRepresentation(const TfToken &rep);
    /// strict | clamp.
    void SetRangePolicy(const TfToken &policy);
};

/// RigExecStaticWeight: time-invariant authored field.
class RigExecStaticWeightHandle : public RigExecWeightHandle {
public:
    using RigExecWeightHandle::RigExecWeightHandle;

    /// Dense values (one per element) or sparse values paired with indices.
    void SetValues(const std::vector<float> &values);
    /// Sparse element indices, parallel to a sparse value list.
    void SetIndices(const std::vector<int> &indices);
    /// Atomically validate and replace a sparse value/index pair.
    void SetSparseValues(const std::vector<float> &values,
                         const std::vector<int> &indices);
    /// Value for elements no entry covers.
    void SetDefaultWeight(float weight);
};

/// RigExecDynamicWeight: recomputed from static inputs, optionally modulating
/// a base weight object: r_i = (b_i * driver) * scale + bias.
class RigExecDynamicWeightHandle : public RigExecWeightHandle {
public:
    using RigExecWeightHandle::RigExecWeightHandle;

    void SetBaseWeight(const SdfPath &path);
    void SetDriver(float driver);
    void SetScale(float scale);
    void SetBias(float bias);
};

/// Common contract of placed volumetric weight objects (sphere, plane,
/// curve): a distance function generates the field. The volume is an
/// xformable -- place it with rest:space/avars like any control or joint;
/// shape comes from the falloff band and scale inputs, not the transform.
class RigExecVolumeWeightHandle : public RigExecWeightHandle {
public:
    using RigExecWeightHandle::RigExecWeightHandle;

    /// Placement (asset-space bind transform of the volume's local frame).
    void SetRestSpace(const GfMatrix4d &m);
    void SetAvarTranslation(double tx, double ty, double tz);
    void SetAvarRotation(double rx, double ry, double rz,
                         const TfToken &order = TfToken(SchemaValueText::xyz));
    void SetAvarSpin(double degrees);

    /// Distance at which the field is fully ON / OFF (local units).
    void SetFalloff(float falloffMin, float falloffMax);
    /// 0..1 lerp between the two ramps.
    void SetInvert(float invert);
    /// Final multiplier on the remapped weight.
    void SetStrength(float strength);
    /// linear | smooth | easeIn | easeOut | constant | curve.
    void SetFalloffProfile(const TfToken &profile);
    /// Ts spline over x in [0,1], read when the profile is `curve`. The
    /// schema declares rigExec:falloffCurve as a float; the engine reads it
    /// with UsdAttribute::GetSpline(), so the curve IS its time samples --
    /// each (x, y) knot lands at time x. Knots are clamped to [0,1].
    void SetFalloffCurve(const std::vector<std::pair<double, double>> &knots);
    /// base (the static source points, the default) | preceding (the
    /// in-flight points at the consuming operator's position), as
    /// rigExecReadPhase metadata on rigExec:weightTarget.
    void SetReadPhase(const TfToken &phase);
    /// Optional explicit static sampling source.
    void SetSampleSource(const SdfPath &path);
};

/// RigExecSphereWeight: radial falloff about the placed origin; per-axis
/// scales make the iso-surfaces ellipsoidal.
class RigExecSphereWeightHandle : public RigExecVolumeWeightHandle {
public:
    using RigExecVolumeWeightHandle::RigExecVolumeWeightHandle;

    void SetScales(float sx, float sy, float sz);
    void SetDirectionalScales(float px, float py, float pz, float nx, float ny,
                              float nz);
};

/// RigExecPlaneWeight: signed gradient across a plane.
class RigExecPlaneWeightHandle : public RigExecVolumeWeightHandle {
public:
    using RigExecVolumeWeightHandle::RigExecVolumeWeightHandle;

    void SetAxis(const TfToken &axis); // x | y | z
    /// unbounded (half-space) | bounded (clipped to extentU x extentV).
    void SetBounds(const TfToken &bounds);
    void SetExtents(float extentU, float extentV);
};

/// RigExecCurveWeight: tubular falloff about a curve's control polygon.
class RigExecCurveWeightHandle : public RigExecVolumeWeightHandle {
public:
    using RigExecVolumeWeightHandle::RigExecVolumeWeightHandle;

    /// Exactly one native points source (BasisCurves prim or point3f[] property).
    void SetCurve(const SdfPath &path);
    void SetScales(float sx, float sy, float sz);
};

/// RigExecCombineWeight: folds an ordered list of weight objects into one.
class RigExecCombineWeightHandle : public RigExecWeightHandle {
public:
    using RigExecWeightHandle::RigExecWeightHandle;

    /// Ordered inputs (rigExec:inputWeights). All must resolve to the same
    /// element count as this combine's own target.
    void SetInputWeights(const std::vector<SdfPath> &paths);
    /// multiply | add | subtract | max | min | average | overlay.
    void SetCombineMode(const TfToken &mode);
    void SetStrength(float strength);
    void SetInvert(float invert);
};

/// A RigExecBlendInput: one independently composable blend channel.
class RigExecBlendSampleHandle; // fwd (AddSample return)

class RigExecBlendInputHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Channel weight (inputs:weight).
    void SetWeight(float weight);
    /// Drive inputs:weight from a RigExecPose's outputs:weight instead of an
    /// authored number. The connection is authored on the CONSUMER, which is
    /// what lets a layer retarget one corrective's channel without touching
    /// the interpolator that drives it. An empty path removes it.
    void ConnectWeight(const SdfPath &output);
    /// Add a sample to this input's ordered rigExec:samples.
    RigExecBlendSampleHandle AddSample(const std::string &name,
                                       float activation = 1.f);
};

/// A RigExecBlendSample: one target or in-between points property.
class RigExecBlendSampleHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// Activation of this sample within its input (rigExec:activation).
    void SetActivation(float activation);
    /// Exact native points property of the target shape.
    void SetTargetPoints(const SdfPath &path);
    /// A UsdSkelBlendShape carrying the same shape as sparse offsets, as the
    /// alternative to SetTargetPoints. Mutually exclusive with it: a dense
    /// sample's full points array is read per sample per frame regardless of
    /// its channel weight, even with the rig standing at rest.
    void SetBlendShape(const SdfPath &path);
    /// base | preceding | final, as rigExecReadPhase metadata on
    /// rigExec:targetPoints.
    void SetReadPhase(const TfToken &phase);
};

/// A RigExecPose: one authored pose of an interpolator, and the weight it
/// publishes.
class RigExecPoseHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// swing | twist | whole -- which PART of the driver's rotation this
    /// pose is measured against. poseType, and a property of the POSE
    /// rather than of the interpolator: one driver carries both at once and a
    /// neck that has twisted has not bent.
    void SetPoseType(const TfToken &poseType);
    /// Where the driver stands, as its local rotation relative to its own
    /// rest -- REBASED, with the neutral pose taken out
    ///.
    void SetRotation(const GfQuatf &rotation);
    /// The driver's translation in this pose, in CENTIMETRES, in the driver's
    /// own frame. Read only when the interpolator enables translation.
    void SetTranslation(const GfVec3f &translation);
    /// The pose's own falloff widths: radians and centimetres. Zero means
    /// "measure one from the poses" -- see RigExecRbfFitWidth for why these
    /// are fitted rather than read from the data.
    void SetRadii(float rotationRadius, float translationRadius = 0.f);
    /// The pose falloff: the share painted on top of the
    /// fitted width, 0.3 being the default. The radii already carry it.
    void SetFalloff(float falloff);
    /// The exact control PROPERTIES that put the rig into this pose and their
    /// values, in OUR units and from OUR zero (degrees, centimetres). The two
    /// vectors must be the same length; authoring data only.
    void SetPoseControls(const std::vector<SdfPath> &properties,
                         const std::vector<double> &values);
    /// A RigLogic solve with several drivers: one rotation per driver, in
    /// rigExec:driver order, measured as SetRotation's is.
    void SetRotations(const std::vector<GfQuatf> &rotations);
    /// A RigLogic solve's pose scale, applied after normalization.
    void SetScale(float scale);
    void SetEnabled(bool enabled);
    /// The `outputs:weight` property path, which is what a blend input's
    /// inputs:weight connects to. Valid whether or not anything reads it yet.
    SdfPath GetWeightOutput() const;
};

/// A RigExecPoseInterpolator: one driver in and one weight per pose out.
class RigExecPoseInterpolatorHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// The joint whose LOCAL rotation every pose is measured against.
    void SetDriver(const SdfPath &path);
    /// Several frame drivers, for a RigLogic solve.
    void SetDrivers(const std::vector<SdfPath> &paths);
    /// Numeric drivers: one to three float or double properties.
    void SetDriverAttributes(const std::vector<SdfPath> &properties);
    /// gaussian | linear | exponential | cubic | quintic.
    void SetKernel(const TfToken &kernel);
    /// pose | additive | interpolative.
    void SetSolver(const TfToken &solver);
    /// euclidean | quaternion | swingAngle | twistAngle (RigLogic solves).
    void SetDistanceMethod(const TfToken &method);
    /// onlyAboveOne | always (RigLogic solves).
    void SetNormalizeMethod(const TfToken &method);
    /// A RigLogic solve's kernel width, or the mean pose spacing when
    /// `automatic` is on.
    void SetRadius(float radius, bool automatic = false);
    /// A RigLogic solve's cutoff after normalization and scale.
    void SetWeightThreshold(float threshold);
    /// enableRotation / enableTranslation. Honoured rather than
    /// assumed: read as a rotation, a translation interpolator's poses are
    /// all identity and it solves degenerate.
    void SetChannels(bool enableRotation, bool enableTranslation);
    void SetAllowNegativeWeights(bool allow);
    void SetNormalize(bool normalize);
    void SetRegularization(float regularization);
    /// X | Y | Z, the twist axis in the driver's own frame.
    void SetTwistAxis(const TfToken &axis);
    void SetEnabled(bool enabled);
    /// Add a pose as a child of this interpolator. Poses are prims rather
    /// than array entries so each composes independently.
    RigExecPoseHandle AddPose(const std::string &name);
};

/// A RigExecAnimatedMaps node: RigLogic's conditional tables over input
/// properties, one value per map (clamped to [0, 1] unless the map's
/// rigExec:clampOutput is false), also published as mesh primvars.
class RigExecAnimatedMapsHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;

    /// The input properties a row's input index names, in order.
    void SetInputs(const std::vector<SdfPath> &properties);
    /// Meshes that receive each map as a constant float primvar.
    void SetMeshes(const std::vector<SdfPath> &meshes);
    void SetEnabled(bool enabled);
    /// A map, as a RigExecAnimatedMap child: its rows (parallel arrays),
    /// its primvar name (empty: the map's name) and whether its sum clamps
    /// to [0, 1] (rigExec:clampOutput, authored only when false). Its
    /// outputs:value path.
    SdfPath AddMap(const std::string &name, const std::vector<int> &inputs,
                   const std::vector<float> &from, const std::vector<float> &to,
                   const std::vector<float> &slope,
                   const std::vector<float> &cut,
                   const std::string &primvarName = std::string(),
                   bool clampOutput = true);
};

// Mover handles (point-domain and property-domain operations)

/// RigExecMatrixMover: p' = q + w (T q - q). Moves points through one
/// provider's matrix, blended by a per-point weight field.
class RigExecMatrixMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    /// The GfMatrix4d provider (computeMatrix) -- joint, control, or xform.
    void SetTransformProvider(const SdfPath &path);
    /// base | final, as rigExecReadPhase metadata on rigExec:transform.
    void SetReadPhase(const TfToken &phase);
};

/// RigExecSkinMover: multi-influence skinning in one pass, UsdSkel's
/// jointIndices / jointWeights layout over an ordered influence list.
/// classicLinear: p' = (1 - sum w) p + sum_i w_i (T_i p).
class RigExecSkinMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    /// Ordered GfMatrix4d providers (joints or controls). The order is
    /// semantic: jointIndices index this list.
    void SetInfluences(const std::vector<SdfPath> &providers);
    /// Per-point layout: elementSize slots per point in point order, each an
    /// index into the influence list with a parallel weight. Lengths must
    /// agree and be a multiple of elementSize; indices non-negative; weights
    /// finite and non-negative. The point count is checked at compile.
    void SetJointInfluences(const std::vector<int> &indices,
                            const std::vector<float> &weights, int elementSize);
    /// classicLinear | dualQuaternion (scale-aware dual-quaternion
    /// skinning: rotation blended on the shortest arc, joint scale and
    /// shear blended linearly in the pre-rotation frame).
    void SetSkinningMethod(const TfToken &method);
    /// base | final for every influence, as rigExecReadPhase metadata on
    /// rigExec:influences.
    void SetReadPhase(const TfToken &phase);
};

/// RigExecLatticeMover: tensor-product lattice deformation through a cage.
class RigExecLatticeMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    /// Native mesh/points prim supplying the cage control points.
    void SetCage(const SdfPath &path);
    /// bspline | bernstein.
    void SetBasis(const TfToken &basis);
    void SetDivisions(int x, int y, int z);
    /// base | preceding | final, as rigExecReadPhase metadata on
    /// rigExec:cage.
    void SetReadPhase(const TfToken &phase);
};

/// RigExecBlendShapeMover: applies independently composed blend inputs to a
/// points property.
class RigExecBlendShapeMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    /// Add a blend channel (rigExec:blendInputs entry) under this mover.
    RigExecBlendInputHandle AddBlendInput(const std::string &name,
                                          float weight = 0.f);
    /// Replace the complete relationship to independently authored inputs.
    void SetBlendInputs(const std::vector<SdfPath> &paths);
};

/// RigExecMlMover: a network over the rig's pose, one weight per output,
/// applied as sparse morph targets through its own blend inputs.
class RigExecMlMoverHandle : public RigExecBlendShapeMoverHandle {
public:
    using RigExecBlendShapeMoverHandle::RigExecBlendShapeMoverHandle;

    /// Frame drivers, four inputs each, in input order.
    void SetDrivers(const std::vector<SdfPath> &paths);
    /// Numeric drivers, one input each, after the frame drivers.
    void SetDriverAttributes(const std::vector<SdfPath> &properties);
    /// The layers: output widths, activations (linear | relu | leakyRelu
    /// | tanh | sigmoid), leakyRelu alphas (empty or one per layer), and
    /// every layer's row-major weights then every layer's biases.
    void SetNetwork(const std::vector<int> &layerSizes,
                    const std::vector<TfToken> &activations,
                    const std::vector<float> &alphas,
                    const std::vector<float> &weights,
                    const std::vector<float> &biases);
    /// (x - mean) * scale per input before the first layer; both empty or
    /// one per input.
    void SetInputNormalization(const std::vector<float> &mean,
                               const std::vector<float> &scale);
    /// The outputs while the mask is exactly zero.
    void SetOutputDefaults(const std::vector<float> &defaults);
    void SetMask(float mask);
    /// The next output, as a RigExecMlOutput child; its outputs:weight path.
    SdfPath AddOutput(const std::string &name);
    /// An output and the morph it drives: a blend input named
    /// `<name>Morph` whose weight connects to the output and whose one
    /// sample names \p blendShape (a UsdSkelBlendShape). The output path.
    SdfPath AddMorph(const std::string &name, const SdfPath &blendShape);
};

/// RigExecCurveMover: curve-driven movement (wire / spline-IK / ribbon).
class RigExecCurveMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    void SetDriverCurve(const SdfPath &path);
    void SetDriverFrames(const std::vector<SdfPath> &paths);
    void SetBindCoordinates(const SdfPath &path);
    /// ribbon | emitGuidePoints.
    void SetMode(const TfToken &mode);
    /// base | preceding | final, as rigExecReadPhase metadata on
    /// rigExec:driverCurve.
    void SetReadPhase(const TfToken &phase);
};

/// RigExecSurfaceMover: surface attachment / projection.
class RigExecSurfaceMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    /// Native mesh prim supplying the driver surface.
    void SetSurface(const SdfPath &path);
    /// attach | project.
    void SetMode(const TfToken &mode);
    /// base | preceding | final, as rigExecReadPhase metadata on
    /// rigExec:surface.
    void SetReadPhase(const TfToken &phase);
};

/// RigExecPatchMover: NURBS patch surface evaluation from phased UV points.
class RigExecPatchMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    using RigExecMoverHandle::SetReadPhase;

    /// Native UsdGeomNurbsPatch prim supplying the surface.
    void SetPatch(const SdfPath &path);
    /// Native UsdGeomPointBased prim or points property supplying normalized UV coordinates.
    void SetUvPoints(const SdfPath &path);
    /// base | preceding | final, as rigExecReadPhase metadata on rigExec:patch.
    void SetReadPhase(const TfToken &phase);
    /// base | preceding | final, as rigExecReadPhase metadata on rigExec:patch.
    void SetPatchReadPhase(const TfToken &phase);
    /// base | preceding | final, as rigExecReadPhase metadata on rigExec:uvPoints.
    void SetUvPointsReadPhase(const TfToken &phase);
    /// The ordered UV shapes (rigExec:uvShapes) mixed into the UV points.
    void SetUvShapes(const std::vector<SdfPath> &paths);
    /// base | preceding | final, as rigExecReadPhase metadata on rigExec:uvShapes.
    void SetUvShapesReadPhase(const TfToken &phase);
    /// Authored shape weights (inputs:uvWeights), one per UV shape.
    void SetUvWeights(const std::vector<float> &weights);
    /// Connect inputs:uvWeights to one float or double source per UV shape,
    /// in shape order (avars, typically). An empty list removes them.
    void ConnectUvWeights(const std::vector<SdfPath> &sources);
    /// Contact pairs (rigExec:uvContactLower/Upper): UV point lower[k] never
    /// rises above UV point upper[k] in v. Throws when the lists differ in
    /// length or hold a negative index.
    void SetUvContacts(const std::vector<int> &lower,
                       const std::vector<int> &upper);
};

/// Native delta mush: rest-detail transport after iterative smoothing.
class RigExecDeltaMushMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    void SetRestPoints(const std::vector<GfVec3f> &points);
    void SetIterations(int iterations);
    void SetStep(float step);
    void SetPinBorders(bool pin);
    void SetDistanceWeight(float weight);
    void SetDisplacement(float amount);
};

/// Quasistatic rest-distance relaxation with attachment bounds and pins.
class RigExecWrinkleMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;
    void SetRestPoints(const std::vector<GfVec3f> &points);
    void SetIterations(int iterations);
    void SetTopology(const TfToken &topology);
    void SetNeighborDistance(int distance);
    void SetRestLengthScale(float scale);
    void SetStretchStiffness(float stiffness);
    void SetCompressionStiffness(float stiffness);
    void SetBendStiffness(float stiffness);
    void SetMaxDisplacement(float radius);
    void SetPinBorders(bool pin);
    void SetPinPoints(const std::vector<int> &indices);
    void SetTangentPlaneCollisions(bool enabled);
    void SetTangentPlaneInset(float inset);
    void SetWrinkleScale(float scale);
    void SetSmoothingIterations(int iterations);
};

class RigExecClothBindingHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;
    void SetVertices(const std::vector<int> &indices);
    void SetBarycentric(const std::vector<int> &triangles,
                        const std::vector<GfVec3f> &weights);
    void SetUV(const std::vector<GfVec3f> &coordinates,
               const std::vector<int> &triangles = {});
    void SetUvSet(const SdfPath &path);
};

class RigExecClothMapHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;
    void SetValues(const std::vector<float> &values);
    void SetValuesSource(const SdfPath &path);
    void SetBinding(const SdfPath &path);
    void SetSourceMesh(const SdfPath &path);
};

class RigExecClothConstraintHandle : public RigExecHandleBase {
public:
    using RigExecHandleBase::RigExecHandleBase;
    void SetMode(const TfToken &mode);
    void SetStrength(float minimum, float maximum);
    void SetCompliance(float compliance);
    void SetMaterialDirections(float warp, float weft, float normal = 1);
    void SetForceCurve(const std::vector<GfVec2f> &keys);
    void SetSourceBinding(const SdfPath &path);
    void SetTargetBinding(const SdfPath &path);
    void SetTargetMesh(const SdfPath &path);
    void SetMap(const TfToken &channel, const SdfPath &path);
    void SetRestLength(float length);
    void SetContact(float thickness, float friction);
};

/// RigExecClothMover: cloth on one mesh, simulated over a window of the
/// frames before the current one, colliding with other meshes.
class RigExecClothMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    void SetRestShape(const SdfPath &path);
    void SetUvSet(const SdfPath &path);
    void SetConstraints(const std::vector<SdfPath> &paths);
    RigExecClothConstraintHandle
    AddConstraint(const std::string &name, const TfToken &kind,
                  const TfToken &mode = TfToken("soft"));
    RigExecClothBindingHandle AddBinding(const std::string &name);
    RigExecClothMapHandle AddMap(const std::string &name);

    /// Meshes the cloth collides with (rigExec:colliders).
    void SetColliders(const std::vector<SdfPath> &meshes);
    /// base | preceding | final, as rigExecReadPhase metadata on
    /// rigExec:colliders: final collides with the posed body.
    void SetCollidersReadPhase(const TfToken &phase);
    /// One weight per cloth point in [0,1]; 1 follows the input. Empty pins
    /// nothing.
    void SetPinWeights(const std::vector<float> &weights);
    /// Earlier frames the solve starts from, in [1,1024].
    void SetWindowFrames(int frames);
    /// The most earlier frames a solve reaches back to when the cloth starts
    /// cut by a collider, in [1,1024]; at most the window frames turns it off.
    void SetMaxWindowFrames(int frames);
    /// Solver steps per frame, in [1,256].
    void SetSubsteps(int substeps);
    /// Constraint passes per step, in [1,64].
    void SetIterations(int iterations);
    void SetTethers(bool tethers);
    /// Fraction past the rest distance a tether allows, finite and >= 0.
    void SetTetherSlack(float slack);
    /// Frames per second the window is simulated at; 0 uses the stage's.
    void SetFrameRate(double framesPerSecond);
    void SetStretchCompliance(float compliance);
    void SetBendCompliance(float compliance);
    /// Acceleration in the cloth mesh's local space.
    void SetGravity(float x, float y, float z);
    /// Velocity decay rate per second, finite and >= 0.
    void SetDamping(float damping);
    void SetAttract(float attract);
    void SetThickness(float thickness);
    void SetCollisionDepth(float depth);
    void SetFriction(float friction);
};

/// RigExecSmoothMover: uniform-weight Laplacian smoothing.
class RigExecSmoothMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    /// Source-compatible alias for SetDefaultWeight.
    void SetStrength(float strength);
};

/// RigExecVolumeCorrectMover: centroid scaling toward the rest bound volume.
class RigExecVolumeCorrectMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    /// Source-compatible alias for SetDefaultWeight.
    void SetStrength(float strength);
};

/// RigExecFloatMathMover: add | multiply | clamp | remap | blend over an
/// exact float property. The common MoverAPI envelope mixes the candidate
/// result back over the incoming value.
class RigExecFloatMathMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    void
    SetOperation(const TfToken &op); // add | multiply | clamp | remap | blend
    void SetValue(float value);
    /// Bounds for clamp / remap.
    void SetBounds(float min, float max);
    /// Source-compatible alias for SetDefaultWeight.
    void SetWeight(float weight);
};

/// RigExecVec3fMathMover: component-wise operations over a float3 property.
class RigExecVec3fMathMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    void SetOperation(const TfToken &op);
    void SetValue(GfVec3f value);
    void SetBounds(GfVec3f min, GfVec3f max);
    /// Source-compatible alias for SetDefaultWeight.
    void SetWeight(float weight);
};

/// RigExecMatrixMathMover: multiply | blend over an exact matrix4d property.
class RigExecMatrixMathMoverHandle : public RigExecMoverHandle {
public:
    using RigExecMoverHandle::RigExecMoverHandle;

    /// multiply (post-multiply, row-vector convention) | blend (replace).
    void SetOperation(const TfToken &op);
    void SetValue(GfMatrix4d value);
    /// Source-compatible alias for SetDefaultWeight.
    void SetWeight(float weight);
};

// Mover chains

/// One mover chain: a scope at <rig>/Movers/<name> whose children are the
/// chain's operations as SIBLINGS. The evaluator executes Movers in
/// reverse-sibling post-order (spec section 4.2): descendants run before
/// their mover parent, and sibling branches run in REVERSE composed child
/// order -- so ADD ORDER IS REVERSE APPLICATION ORDER: the last operation
/// added runs first, each earlier one wraps its result. Sibling chains
/// apply in reverse creation order as well. Add outermost passes first.
///
/// (Hand-authored assets may instead nest movers -- deepest applies first --
/// which is the same contract read from the other end of the tree.)
class RigExecMoverChain {
public:
    /// Every Add* method takes the exact target property (or prim) the
    /// operation writes; pass an empty path to reuse the chain's default
    /// target set at construction.

    /// Moves points through a provider's matrix. weightObject is optional;
    /// without one, the MoverAPI defaultWeight envelope is used.
    RigExecMatrixMoverHandle
    AddMatrixMover(const std::string &name, const SdfPath &transformProvider,
                   const SdfPath &weightObject = {}, const SdfPath &target = {},
                   const TfToken &readPhase = TfToken("base"));

    /// Multi-influence skinning over an ordered influence list. The
    /// per-point layout is authored on the handle (SetJointInfluences).
    /// weightObject is optional; without one, the MoverAPI defaultWeight
    /// envelope is used.
    RigExecSkinMoverHandle
    AddSkinMover(const std::string &name,
                 const std::vector<SdfPath> &influences,
                 const SdfPath &weightObject = {}, const SdfPath &target = {},
                 const TfToken &readPhase = TfToken("base"));

    /// Tensor-product lattice deformation through a native cage prim.
    RigExecLatticeMoverHandle AddLatticeMover(
        const std::string &name, const SdfPath &cagePrim, int divX, int divY,
        int divZ, const TfToken &basis = TfToken("bspline"),
        const SdfPath &target = {}, const TfToken &readPhase = TfToken("base"));

    /// Blend-shape application over independently composed inputs.
    RigExecBlendShapeMoverHandle
    AddBlendShapeMover(const std::string &name,
                       const SdfPath &weightObject = {},
                       const SdfPath &target = {});

    /// A neural morph deformer (RigExecMlMover).
    RigExecMlMoverHandle AddMlMover(const std::string &name,
                                    const SdfPath &target = {});

    /// Curve-driven movement (wire / spline-IK / ribbon modes).
    RigExecCurveMoverHandle
    AddCurveMover(const std::string &name, const SdfPath &driverCurve,
                  const std::vector<SdfPath> &driverFrames,
                  const SdfPath &bindCoordinates /* may be empty */,
                  const TfToken &mode = TfToken("ribbon"),
                  const SdfPath &target = {},
                  const TfToken &readPhase = TfToken("base"));
    /// Source-compatible spelling for zero or one driver-frame provider.
    RigExecCurveMoverHandle
    AddCurveMover(const std::string &name, const SdfPath &driverCurve,
                  const SdfPath &driverFrame /* may be empty */,
                  const SdfPath &bindCoordinates /* may be empty */,
                  const TfToken &mode = TfToken("ribbon"),
                  const SdfPath &target = {},
                  const TfToken &readPhase = TfToken("base"));

    /// Surface attachment / projection.
    RigExecSurfaceMoverHandle
    AddSurfaceMover(const std::string &name, const SdfPath &surfacePrim,
                    const TfToken &mode = TfToken("attach"),
                    const SdfPath &target = {},
                    const TfToken &readPhase = TfToken("base"));

    /// NURBS patch surface attachment from phased UV points.
    RigExecPatchMoverHandle
    AddPatchMover(const std::string &name, const SdfPath &patchPrim,
                  const SdfPath &uvPoints, const SdfPath &target = {},
                  const TfToken &patchReadPhase = TfToken("base"),
                  const TfToken &uvPointsReadPhase = TfToken("base"));

    /// Uniform-weight Laplacian smoothing with the common mover envelope.
    RigExecDeltaMushMoverHandle
    AddDeltaMushMover(const std::string &name, float defaultWeight = 1.0f,
                      const SdfPath &target = SdfPath());
    /// Quasistatic geometric wrinkles with the common mover envelope.
    RigExecWrinkleMoverHandle
    AddWrinkleMover(const std::string &name, float defaultWeight = 1.0f,
                    const SdfPath &target = SdfPath());
    /// Windowed cloth with the common mover envelope.
    RigExecClothMoverHandle AddClothMover(const std::string &name,
                                          float defaultWeight = 1.0f,
                                          const SdfPath &target = SdfPath());
    RigExecSmoothMoverHandle AddSmoothMover(const std::string &name,
                                            float defaultWeight = 1.0f,
                                            const SdfPath &target = {});

    /// Centroid scaling toward the authored rest bound volume.
    RigExecVolumeCorrectMoverHandle
    AddVolumeCorrectMover(const std::string &name, float defaultWeight = 1.0f,
                          const SdfPath &target = {});

    /// add | multiply | clamp | remap | blend over an exact float property.
    RigExecFloatMathMoverHandle AddFloatMathMover(const std::string &name,
                                                  const TfToken &operation,
                                                  float value,
                                                  const SdfPath &target = {},
                                                  float defaultWeight = 1.f);

    /// Component-wise add | multiply | clamp | remap | blend over a float3 property.
    RigExecVec3fMathMoverHandle AddVec3fMathMover(const std::string &name,
                                                  const TfToken &operation,
                                                  GfVec3f value,
                                                  const SdfPath &target = {},
                                                  float defaultWeight = 1.f);

    /// multiply | blend over an exact matrix4d property.
    RigExecMatrixMathMoverHandle AddMatrixMathMover(const std::string &name,
                                                    const TfToken &operation,
                                                    GfMatrix4d value,
                                                    const SdfPath &target = {},
                                                    float defaultWeight = 1.f);

    /// Secondary motion of one joint or control.
    RigExecHarmonicsConstraintHandle
    AddHarmonicsConstraint(const std::string &name, const SdfPath &target = {});
    RigExecAimConstraintHandle AddAimConstraint(const std::string &name,
                                                const SdfPath &target = {});
    RigExecPositionConstraintHandle
    AddPositionConstraint(const std::string &name, const SdfPath &target = {});
    RigExecRotationConstraintHandle
    AddRotationConstraint(const std::string &name, const SdfPath &target = {});
    RigExecScaleConstraintHandle AddScaleConstraint(const std::string &name,
                                                    const SdfPath &target = {});
    RigExecParentConstraintHandle
    AddParentConstraint(const std::string &name, const SdfPath &target = {});
    /// Infer and author the complete inclusive namespace chain. Every prim
    /// from endJoint through firstJoint must already be a RigExecJoint.
    RigExecSingleChainIkConstraintHandle AddSingleChainIkConstraint(
        const std::string &name, const SdfPath &firstJoint,
        const SdfPath &endJoint, const SdfPath &effector,
        const std::vector<SdfPath> &poleVectorObjects = {});
    /// Explicit form: the ordered moves list must exactly equal the inferred
    /// first-to-end namespace chain.
    RigExecSingleChainIkConstraintHandle AddSingleChainIkConstraint(
        const std::string &name, const std::vector<SdfPath> &moves,
        const SdfPath &firstJoint, const SdfPath &endJoint,
        const SdfPath &effector,
        const std::vector<SdfPath> &poleVectorObjects = {});

    /// Return a child chain whose next movers are authored directly beneath
    /// an existing mover. Descendants execute before their mover parent. An
    /// empty override inherits this chain's default target.
    RigExecMoverChain Under(const RigExecHandleBase &mover,
                            const SdfPath &defaultTarget = {}) const;

    /// The chain anchor: a Scope for a top-level chain or a mover for Under().
    const SdfPath &GetScopePath() const
    {
        return _scope;
    }
    UsdStageRefPtr GetStage() const
    {
        return _stage;
    }

private:
    friend class RigExecRigBuilder;
    RigExecMoverChain(UsdStageRefPtr stage, SdfPath scope,
                      SdfPath defaultTarget)
        : _stage(std::move(stage)), _scope(std::move(scope)),
          _defaultTarget(std::move(defaultTarget))
    {
    }

    /// Define a typed mover prim as the next child under the chain anchor,
    /// apply RigExecMoverAPI, and set its target when given (an empty target
    /// falls back to the chain's default target; no effective target throws).
    /// Siblings execute in reverse
    /// composed child order -- so appending makes the new mover run FIRST.
    SdfPath _AddMoverPrim(const std::string &typeName, const std::string &name,
                          const SdfPath &target);

    UsdStageRefPtr _stage;
    SdfPath _scope;
    /// Target reused by operations added without an explicit one.
    SdfPath _defaultTarget;
};

// Top-level builder

/// The top-level builder: one per (stage, rig root).
class RigExecRigBuilder {
public:
    /// Open or create the rig. If \p rigRoot does not exist it is defined as
    /// a RigExecRoot prim; if it exists with another type this throws
    /// std::invalid_argument. An existing RigExecRoot is reused (idempotent).
    static RigExecRigBuilder Create(UsdStageRefPtr stage,
                                    const SdfPath &rigRoot = SdfPath("/Rig"),
                                    const TfToken &partition = TfToken());

    UsdStageRefPtr GetStage() const
    {
        return _stage;
    }
    const SdfPath &GetRootPath() const
    {
        return _root;
    }

    /// Create <rig>/Controls/<name> (or nested under \p parentControl, any
    /// RigExecControl under the rig root) as a RigExecControl. restSpace is asset space for a top-level control and
    /// relative to the parent control's rest when nested: a nested
    /// control's rest and posed frames compose through its namespace
    /// ancestor, so it travels with the parent (an FK chain in
    /// parentRelative controlSpace is built this way).
    RigExecControlHandle
    AddControl(const std::string &name,
               const GfMatrix4d &restSpace = GfMatrix4d(),
               const RigExecControlHandle *parentControl = nullptr);

    /// Create <rig>/Joints/<name> (or nested under \p parentJoint, any
    /// RigExecJoint under the rig root) as a RigExecJoint. restSpace is the asset-space bind transform for
    /// solver-posed joints.
    RigExecJointHandle
    AddJoint(const std::string &name,
             const GfMatrix4d &restSpace = GfMatrix4d(),
             const RigExecJointHandle *parentJoint = nullptr);

    RigExecFkChainHandle AddFkChain(const std::string &name);
    RigExecTwoBoneIkHandle
    AddTwoBoneIk(const std::string &name, const SdfPath &rootControl,
                 const SdfPath &effectorControl,
                 const SdfPath &poleControl /* may be empty */);
    RigExecSpringIkHandle AddSpringIk(const std::string &name,
                                      const SdfPath &rootControl,
                                      const SdfPath &effectorControl,
                                      const SdfPath &poleControl);
    RigExecBlendPointFramesHandle AddBlendPointFrames(const std::string &name,
                                                      const SdfPath &inputA,
                                                      const SdfPath &inputB,
                                                      float weight = 0.f);
    RigExecTwistDistributionHandle AddTwistDistribution(const std::string &name,
                                                        const SdfPath &start,
                                                        const SdfPath &end,
                                                        int count = 1);
    RigExecRibbonHandle AddRibbon(const std::string &name,
                                  const SdfPath &driverCurve,
                                  int sampleCount = 5);
    RigExecSplineIkHandle AddSplineIk(const std::string &name,
                                      const SdfPath &rootControl,
                                      const SdfPath &midControl,
                                      const SdfPath &endControl);

    /// Dense or sparse authored field over \p target.
    RigExecStaticWeightHandle
    AddStaticWeight(const std::string &name, const SdfPath &target,
                    const std::vector<float> &values = {},
                    const std::vector<int> &indices = {},
                    float defaultWeight = 0.f);

    /// Driven modulation of an optional base weight object.
    RigExecDynamicWeightHandle
    AddDynamicWeight(const std::string &name, const SdfPath &target,
                     const SdfPath &baseWeight /* may be empty */);

    /// Placed sphere / plane / curve volumes generating a field over \p target.
    RigExecSphereWeightHandle AddSphereWeight(const std::string &name,
                                              const SdfPath &target,
                                              float falloffMin = 0.f,
                                              float falloffMax = 1.f);
    RigExecPlaneWeightHandle AddPlaneWeight(const std::string &name,
                                            const SdfPath &target,
                                            float falloffMin = 0.f,
                                            float falloffMax = 1.f);
    RigExecCurveWeightHandle AddCurveWeight(const std::string &name,
                                            const SdfPath &target,
                                            const SdfPath &curve,
                                            float falloffMin = 0.f,
                                            float falloffMax = 1.f);

    /// Define a placed volume at an explicit prim path beneath this rig. The
    /// parent must already exist; unlike Add* these do not impose /Weights.
    RigExecSphereWeightHandle DefineSphereWeight(const SdfPath &path,
                                                 const SdfPath &target,
                                                 float falloffMin = 0.f,
                                                 float falloffMax = 1.f);
    RigExecPlaneWeightHandle DefinePlaneWeight(const SdfPath &path,
                                               const SdfPath &target,
                                               float falloffMin = 0.f,
                                               float falloffMax = 1.f);
    RigExecCurveWeightHandle DefineCurveWeight(const SdfPath &path,
                                               const SdfPath &target,
                                               const SdfPath &curve,
                                               float falloffMin = 0.f,
                                               float falloffMax = 1.f);

    /// Ordered fold of weight objects (multiply | add | max | min | ...).
    RigExecCombineWeightHandle
    AddCombineWeight(const std::string &name, const SdfPath &target,
                     const std::vector<SdfPath> &inputWeights,
                     const TfToken &mode = TfToken(SchemaValueText::multiply));

    /// Create <rig>/BlendInputs/<name>. Link it to any blend-shape mover with
    /// RigExecBlendShapeMoverHandle::SetBlendInputs.
    RigExecBlendInputHandle AddBlendInput(const std::string &name,
                                          float weight = 0.f);

    /// Create <rig>/PoseInterpolators/<name> reading \p driver.
    ///
    /// Its own scope and not /Movers: an interpolator writes no transform and
    /// no points, so it has no place in an order that exists to say which
    /// write lands on top of which. It publishes a float per pose and the
    /// blend inputs connect to those.
    /// <rig>/AnimatedMaps/<name>: RigLogic's animated maps.
    RigExecAnimatedMapsHandle AddAnimatedMaps(const std::string &name);

    RigExecPoseInterpolatorHandle AddPoseInterpolator(const std::string &name,
                                                      const SdfPath &driver);

    /// Start a new chain at <rig>/Movers/<chainName>. Operations added to the
    /// returned chain apply in REVERSE add order (last added runs first);
    /// chains themselves also apply in reverse creation order. Add outermost
    /// passes first so the pipeline applies deepest-first.
    RigExecMoverChain NewMoverChain(const std::string &name,
                                    const SdfPath &defaultTarget = {});

private:
    RigExecRigBuilder(UsdStageRefPtr stage, SdfPath root)
        : _stage(std::move(stage)), _root(std::move(root))
    {
    }

    /// Ensure a (Scope-typed) child namespace exists under the rig and return
    /// its path.
    SdfPath _EnsureScope(const char *scopeName);
    /// Define a new typed prim at \p parent/<name>, rejecting every existing
    /// prim and applying the standard authoring APIs transactionally.
    UsdPrim _DefineTyped(const SdfPath &parent, const std::string &typeName,
                         const std::string &name);
    /// Strict typed definition at an explicit path beneath this rig.
    UsdPrim _DefineTypedAt(const SdfPath &path, const std::string &typeName);

    UsdStageRefPtr _stage;
    SdfPath _root;
};

} // namespace rigExec

#endif // RIGEXEC_AUTHORING_BUILDER_H
