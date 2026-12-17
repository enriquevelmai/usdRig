#include "rigExecSchema/schemaNames.h"
#include "rigExecMath/blendLayoutKernel.h"
#include "rigExecMath/moverTransformKernel.h"
// Compiled revision bindings, typed leaves and pure revision kernels.
#ifndef RIGEXEC_MOVER_GRAPH_H
#define RIGEXEC_MOVER_GRAPH_H

#include "rigExec/internal/bodyPurity.h"
#include "rigExec/internal/moverGraphCaches.h"
#include "rigExec/internal/moverGraphTypes.h"
#include "rigExec/internal/moverPacket.h"
#include "rigExec/api/types.h"

#include "rigExecMath/simdKernels.h"
#include "rigExecMath/smoothKernel.h"
#include "rigExec/api/gfSolvers.h"
#include "rigExecMath/surfaceKernelCache.h"
#include "rigExecMath/wireKernelCache.h"

#include "pxr/base/tf/span.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/usd/sdf/path.h"
#include "pxr/usd/usd/object.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/timeCode.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace rigExec {

template <class Point> struct RigExecSparseWalkMemo;

/// The read phase declared for \p property: its rigExecReadPhase metadata,
/// or Base when none is authored.
///
/// Metadata is the only way to declare one; no schema attribute stands in
/// for it. Returns false and fills \p error on an unparseable authored
/// value; an absent declaration is Base and true.
bool RigExecResolveReadPhase(const UsdObject &property, RigExecReadPhase *phase,
                             std::string *error);

/// Whether none of \p moverPrim's rigExec:jointIndices and
/// rigExec:elementSize might vary with time or has an authored connection.
/// Their authored edits rebuild the program, so a program asks it once, at
/// Build. Owning thread only.
bool RigExecSkinLayoutTopologyIsFixed(const UsdPrim &moverPrim);

/// Fills \p topology from a skin layout's arrays and element size against an
/// influence table of \p influenceCount entries: the copies, then the shape,
/// index range and weight checks of RigExecSkinLayout::Validate, which set
/// `pointCount` and `validated` only as far as they pass. The influence
/// matrices are the caller's to check per frame. Pure: no stage, no lock.
void RigExecBuildSkinTopology(TfSpan<const int> indices,
                              TfSpan<const float> weights, int elementSize,
                              size_t influenceCount,
                              RigExecSkinTopology *topology);

/// Resolves a mover's side-input bindings from the authored stage.
///
/// \p frameChainHeads maps a transform provider to its final frame-chain head,
/// which is what a "final" read phase selects; an empty map resolves every
/// phase to the authored provider. Pure resolution: reads the stage, authors
/// nothing.
RigExecRevisionBinding RigExecResolveRevisionBinding(
    const UsdPrim &moverPrim, const SdfPath &target,
    const std::map<SdfPath, SdfPath> &frameChainHeads);

/// The revision op a mover's schema type performs, or nullopt when the type is
/// not a point-chain mover.
std::optional<RigExecRevisionOp>
RigExecRevisionOpForSchema(const TfToken &schemaType, const TfToken &curveMode);

/// The kind token a packet carries for op.
const TfToken &RigExecRevisionKindToken(RigExecRevisionOp op);

/// Derives a mover's status from its packet: disabled and failed
/// movers both pass their preceding revision through, and a failure records the
/// first bad canonical address.
RigExecMoverStatus
RigExecStatusForParameters(const RigExecMoverParameters &parameters,
                           const SdfPath &moverPath);
/// The same, with the mover's path already spelled: a step body passes the
/// text Build captured rather than asking SdfPath for it.
RigExecMoverStatus
RigExecStatusForParameters(const RigExecMoverParameters &parameters,
                           const std::string &moverText);

inline GfVec3d
RigExecFrameScale(const GfMatrix4d &frame)
{
    return RigExecFrameScaleT<GfVec3d>(frame);
}

inline GfMatrix4d
RigExecMeasureInSpace(const GfMatrix4d &transform, const GfMatrix4d &space)
{
    return RigExecMeasureInSpaceT(transform, space);
}

inline GfMatrix4d
RigExecMeasureFromReference(const GfMatrix4d &transform,
                            const GfMatrix4d &reference)
{
    return RigExecMeasureFromReferenceT(transform, reference);
}

/// The offset a cluster applies in the frame its points are in
/// (RigExecClusterInPointFrameT).
inline GfMatrix4d
RigExecClusterInPointFrame(const GfMatrix4d &m, const GfMatrix4d &space,
                           bool posedPoints, const GfMatrix4d *carry = nullptr)
{
    return RigExecClusterInPointFrameT<GfVec3d>(m, space, posedPoints, carry);
}

/// How a transform-driven wire measures its drivers.
///
/// \p posedPoints is rigExec:pointFrame == "posed" (the wire runs after a
/// skin on its target), \p posedDelta is rigExec:driverDeltaFrame ==
/// "posed" (the offset is applied in the space's current frame), and
/// \p carry is rigExec:space's computeMatrix, or null when none is named.
///
/// Carrying a local offset moves both control polygons by \p carry, so the
/// displacement turns and scales with the points a skin already carried (the
/// translation cancels, and the bind table stays valid because both curves
/// move equally); the space's scale is not applied beside it. A posed offset
/// is measured where the rig already is: only the rest polygon is carried,
/// and the space's scale goes back on as on an uncarried wire.
struct RigExecWireDriverFrame {
    bool posedPoints = false;
    bool posedDelta = false;
    const GfMatrix4d *carry = nullptr;
};

/// How far one driver moves \p point, a control point of the rest curve.
///
/// "local" applies the driver's offset from its space (RigExecMeasureInSpace)
/// to the point where it is authored. "posed" compares where the driver and
/// its space each take the point: both are rest -> pose maps, so this is the
/// offset about the driver's posed pivot, read where the space carries the
/// curve. Without a \p space the driver's own map moves the point.
/// When either frame option is posed and the space carries a scale, both
/// matrices are unscaled first so the offset is measured in the asset's own
/// units; \p spaceScale receives that scale for the posed-point correction.
/// The runtime twin is PoseDrivers in wireOp.cpp.
inline GfVec3d
RigExecWireDriverOffset(const GfMatrix4d &transform, const GfMatrix4d *space,
                        const RigExecWireDriverFrame &frame,
                        const GfVec3d &point, GfVec3d *spaceScale)
{
    if (!space) {
        return transform.TransformAffine(point) - point;
    }
    const GfVec3d k = RigExecFrameScale(*space);
    if (spaceScale) {
        *spaceScale = k;
    }
    GfMatrix4d driver = transform, at = *space;
    if ((frame.posedPoints || frame.posedDelta) &&
        k != GfVec3d(1.0, 1.0, 1.0)) {
        GfMatrix4d unscale(1.0);
        unscale.SetScale(GfVec3d(1.0 / k[0], 1.0 / k[1], 1.0 / k[2]));
        driver = driver * unscale;
        at = at * unscale;
    }
    return frame.posedDelta
               ? driver.TransformAffine(point) - at.TransformAffine(point)
               : RigExecMeasureInSpace(driver, at).TransformAffine(point) -
                     point;
}

/// RIGEXEC_ENABLE_SIMD (default true), read once when the library loads.
/// The kernels below take the choice as \p useSimd, so a step body passes
/// its program's copy and reads neither the environment nor a static; every
/// caller starts from this answer, so all paths make the same choice.
bool RigExecSimdEnabled();

/// Constructs this file's token tables on the calling thread. Build calls it
/// so that their lazy construction, which builds tokens from text, never runs
/// first on a worker.
void RigExecRevisionKernelTouchTokens();

/// The half of a skin packet's whole-array validation that does NOT
/// depend on the influence matrices: the element shape, the index range and
/// the weights, against \p pointCount points.
///
/// Split out because the two halves are decided in different places once a
/// revision is chunked -- the layout is static for the frame and the matrices
/// are the last thing the pose walk produces -- and because ANDing the two
/// gives exactly the boolean the unsplit check gives.
bool RigExecSkinLayoutIsUsable(const RigExecMoverParameters &p,
                               size_t pointCount);

/// The other half: every influence matrix finite and affine.
bool RigExecSkinTransformsAreUsable(const GfMatrix4d *transforms, size_t count);

/// Sets \p binding's recomputed-normals layout from the winning normals
/// attribute \p target (primvars:normals over normals on a mesh): one value
/// per corner for faceVarying, negated for a leftHanded \p orientation. False
/// with the refusal in \p why for indexed normals or an interpolation other
/// than vertex, varying or faceVarying. Every compiler calls this one rule.
bool RigExecResolveNormalsLayout(const SdfPath &target,
                                 const TfToken &interpolation, bool indexed,
                                 const TfToken &orientation,
                                 RigExecRevisionBinding *binding,
                                 std::string *why);

/// Attaches the vertex-normal walk of a static topology to \p binding. Call
/// only when the topology cannot change without a recompile: the kernel
/// trusts it and checks only its sizes.
void RigExecAttachNormalsTopology(RigExecRevisionBinding *binding,
                                  size_t pointCount, const VtIntArray &counts,
                                  const VtIntArray &indices);

/// Whether \p envelope makes the "apply once" blend the identity, so the
/// copy of the preceding revision, the resolved envelope array and the blend
/// loop are all dead work.
///
/// RigExecBlendEnvelope's `weight >= 1` branch returns the candidate itself,
/// with no arithmetic, and RigExecWeightPacket::ResolveAll can only answer 1
/// for every element of a constant packet carrying no values, no indices and
/// a range policy it accepts. This is the packet EVERY unweighted mover gets,
/// because it is what inputs:defaultWeight synthesizes.
///
/// ONE definition, called by the mover-graph revision node and by the baked
/// geometry loop: two hand-copied predicates could disagree about when the
/// skip is safe, and the only rigs that would show it are the ones no
/// fixture happened to have (a partial constant envelope on a skin mover).
bool RigExecEnvelopeIsFullStrength(const RigExecWeightPacket &envelope);

/// The skinning arithmetic \p p names. Unknown fails the application; a dual-quaternion blend can
/// still fail at a vertex, a linear blend cannot.
enum class RigExecSkinMethod : uint8_t {
    Unknown,
    ClassicLinear,
    DualQuaternion,
};
RigExecSkinMethod RigExecSkinMethodOf(const RigExecMoverParameters &p);

/// Whether \p p's packet keeps every point whose resolved envelope weight is
/// <= 0 at its entering bytes: a valid sparse envelope with a zero default
/// on Matrix, Wire, Lattice, a classicLinear
/// Skin or a target-space BlendShape. The kernel half of a group gate.
bool RigExecRevisionGateHolds(RigExecRevisionOp op,
                              const RigExecMoverParameters &p);

/// A provider's asset frame from its rest landmarks and a rest->pose map:
/// row-vector frame = rest * M. Identity rest landmarks give M itself.
GfMatrix4d RigExecWorldFromRest(const std::array<GfVec3d, 4> &restPoints,
                                const GfMatrix4d &restToPose);
RrMat4r RigExecWorldFromRest(const std::array<RrVec3r, 4> &restPoints,
                             const RrMat4r &restToPose);

/// Reads (and records, for the bake) what \p op needs off the stage,
/// through the generation's resolved inputs where the live assemblers do.
void RigExecReadProjectorTarget(const UsdPrim &projectorPrim,
                                RigExecRevisionOp op,
                                const RigExecRevisionBinding &binding,
                                const RigExecResolvedInputs *resolved,
                                UsdTimeCode time, RigExecProjectorReads *reads);

/// Sums blend channels into dense per-point deltas against \p base:
/// deltas derive against the authored base, never the preceding
/// revision, and each channel's weight is clamped to [0, lastActivation] then
/// interpolated between the bracketing samples.
///
/// Returns false on a structural error -- a channel with no samples, a
/// non-finite, non-positive or repeated activation, or a sample whose
/// point count disagrees with \p base -- which fails the mover atomically
/// rather than applying a partial blend. Nonfinite channel weights contribute zero.
bool RigExecSumBlendChannels(const std::vector<RigExecBlendChannel> &channels,
                             const std::vector<GfVec3f> &base,
                             std::vector<GfVec3f> *deltas);
bool RigExecSumBlendChannels(const std::vector<RigExecBlendChannel> &channels,
                             const GfVec3f *base, size_t baseCount,
                             std::vector<GfVec3f> *deltas);

/// Whether \p role reads topology, which is compiled rig state: a skin's
/// jointIndices and elementSize, a mesh's face counts and indices, a
/// lattice's divisions, a wire curve's order and knots, a delta mush's
/// explicit edges and a surface snap's explicit triangles. An authored edit to
/// such a path rebuilds the program, so inside one program its read moves
/// only with the time (an attribute that varies), an interactive override
/// on one of its hops, or a rebind.
bool RigExecRevisionLeafRoleIsTopology(RigExecRevisionLeafRole role);

/// Whether the baked program runs \p op in a point chain, or with
/// \p derived in a derived chain (RigExecBakedProgram::IsBakeable).
bool RigExecRevisionOpBakes(RigExecRevisionOp op, bool derived);

/// Declares every read a packet of \p op can make on the
/// mover at \p moverPath -- a superset of what one call reads, whichever
/// branch its values take -- with the read site's flavour, time policy and
/// fallback. Declares nothing when \p op is not covered. Stage-free.
void RigExecDeclareRevisionLeaves(RigExecRevisionOp op,
                                  const SdfPath &moverPath,
                                  const RigExecRevisionBinding &binding,
                                  RigExecRevisionLeafDecl *decl);

/// Declares the three reads of the skin mover at \p moverPath's layout:
/// rigExec:jointIndices and
/// rigExec:jointWeights through the overlay at their exact paths then raw,
/// and rigExec:elementSize resolved then raw, over 1 (roles JointIndices,
/// JointWeights and ElementSize). `assembles` stays false. Stage-free.
void RigExecDeclareSkinLayoutLeaves(const SdfPath &moverPath,
                                    RigExecRevisionLeafDecl *decl);

/// The value \p key's read site answers at \p time (Default for an
/// AtDefault key) through \p resolved, or the key's fallback when it finds
/// nothing. \p attribute is the attribute at the key's path, invalid when
/// none stands there. A non-empty \p upstream is the upstream layer: every
/// stage read a connection-following flavour (and its head fallback) makes
/// answers from it first (GetAttributeOverStageLayer); Raw and
/// OverlayThenRaw reads never consult it. Reads the stage: owning thread
/// only.
VtValue RigExecSampleRevisionLeaf(
    const RigExecRevisionLeafKey &key, const UsdAttribute &attribute,
    const RigExecResolvedInputs *resolved, UsdTimeCode time,
    const std::map<SdfPath, VtValue> *upstream = nullptr);

/// The attributes \p key's read can reach from \p attribute: the attribute
/// itself, and for a connection-following flavour every hop of the
/// single-connection walk RigExecResolvedInputs::GetAttribute takes. Sets
/// \p varying when the read is at the time and some hop's value might vary
/// with it. Reads the stage: owning thread only.
void RigExecRevisionLeafHops(const RigExecRevisionLeafKey &key,
                             const UsdAttribute &attribute,
                             std::vector<SdfPath> *hops, bool *varying);

/// RigExecReadProjectorTarget over sampled leaves: the same reads, each
/// answered by its leaf. The caller holds a valid projector prim (the
/// program refuses a missing one at Build). Reads no stage.
void RigExecReadProjectorTargetFromLeaves(RigExecRevisionOp op,
                                          const RigExecRevisionBinding &binding,
                                          const RigExecRevisionLeafView &leaves,
                                          RigExecProjectorReads *reads);

} // namespace rigExec

#endif // RIGEXEC_MOVER_GRAPH_H
