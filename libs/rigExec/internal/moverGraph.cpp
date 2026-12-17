// RigExec compiled mover graph. See moverGraph.h.
#include "rigExecSchema/schemaNames.h"
#include "rigExecGraph/windowHistory.h"
#include "rigExecMath/blendRangeKernel.h"
#include "rigExecMath/blendShapeKernel.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/internal/pathText.h"
#include "rigExec/internal/frameExtraction.h"
#include "rigExec/api/moverRegistry.h"
#include "moverGraph.h"
#include "rigExecEvalCore/gate.h"
#include "rigExecEvalCore/skin.h"
#include "parallel.h"
#include "pathText.h"
#include "frameExtraction.h"

#include "rigExecMath/geometryKernels.h"
#include "rigExecMath/envelope.h"
#include "rigExecMath/latticeKernel.h"
#include "rigExecMath/normalsLayoutKernel.h"
#include "rigExecMath/ribbonKernel.h"
#include "rigExecMath/pointBlocks.h"
#include "rigExec/api/gfMath.h"
#include "rigExecMath/simdKernels.h"
#include "rigExec/api/gfSolvers.h"

#include "pxr/base/tf/getenv.h"
#include "pxr/base/tf/hash.h"
#include "pxr/base/work/loops.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usdGeom/mesh.h"
#include "pxr/base/tf/staticTokens.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

// The packet kind token of each operation (RigExecRevisionKindToken).
TF_DEFINE_PRIVATE_TOKENS(
    _kindTokens,
    ((matrix, "matrix"))
    ((skin, "skin"))
    ((blendShape, "blendShape"))
    ((volumeCorrect, "volumeCorrect"))
    ((smooth, "smooth"))
    ((deltaMush, "deltaMush"))
    ((wrinkle, "wrinkle"))
    ((lattice, "lattice"))
    ((surfaceProject, "surfaceProject"))
    ((ribbon, "ribbon"))
    ((wire, rigExec::SchemaValueText::wire))
    ((emitGuidePoints, "emitGuidePoints"))
    ((external, "external"))
    ((recomputeNormals, "recomputeNormals"))
    ((recomputeExtent, "recomputeExtent"))
    ((surfaceProjector, "surfaceProjector"))
    ((shaderDials, "shaderDials"))
);

// The attribute and value names the PER-FRAME assemblers read. Hoisted out of
// their bodies because TfToken(const char *) takes the token registry's spin
// lock on every construction -- on the hit path as much as on the miss path --
// and an assembler runs once per revision per frame, inside a baked step that
// is not allowed to take a lock at all (libs/rigExec/internal/bodyPurity.h). The
// bind-time readers below keep their inline tokens: they run once per
// generation, off any step.
TF_DEFINE_PRIVATE_TOKENS(
    _attrTokens,
    ((weightObjectRel, rigExec::SchemaAttrText::rigExecWeightObject))
    ((enabled, rigExec::SchemaAttrText::inputsEnabled))
    ((defaultWeight, rigExec::SchemaAttrText::inputsDefaultWeight))
    ((jointIndices, rigExec::SchemaAttrText::rigExecJointIndices))
    ((jointWeights, rigExec::SchemaAttrText::rigExecJointWeights))
    ((elementSize, rigExec::SchemaAttrText::rigExecElementSize))
    ((skinningMethod, rigExec::SchemaAttrText::rigExecSkinningMethod))
    ((deltaSpace, rigExec::SchemaAttrText::rigExecDeltaSpace))
    ((divisions, rigExec::SchemaAttrText::rigExecDivisions))
    ((restPoints, rigExec::SchemaAttrText::inputsRestPoints))
    ((iterations, rigExec::SchemaAttrText::inputsIterations))
    ((topology, rigExec::SchemaAttrText::inputsTopology))
    ((neighborDistance, rigExec::SchemaAttrText::inputsNeighborDistance))
    ((restLengthScale, rigExec::SchemaAttrText::inputsRestLengthScale))
    ((stretchStiffness, rigExec::SchemaAttrText::inputsStretchStiffness))
    ((compressionStiffness, rigExec::SchemaAttrText::inputsCompressionStiffness))
    ((bendStiffness, rigExec::SchemaAttrText::inputsBendStiffness))
    ((maxDisplacement, rigExec::SchemaAttrText::inputsMaxDisplacement))
    ((pinBorders, rigExec::SchemaAttrText::inputsPinBorders))
    ((pinPoints, rigExec::SchemaAttrText::inputsPinPoints))
    ((tangentPlaneCollisions, rigExec::SchemaAttrText::inputsTangentPlaneCollisions))
    ((tangentPlaneInset, rigExec::SchemaAttrText::inputsTangentPlaneInset))
    ((wrinkleScale, rigExec::SchemaAttrText::inputsWrinkleScale))
    ((smoothingIterations, rigExec::SchemaAttrText::inputsSmoothingIterations))
    ((weightBlend, rigExec::SchemaAttrText::rigExecWeightBlend))
    ((pointFrame, rigExec::SchemaAttrText::rigExecPointFrame))
    ((step, rigExec::SchemaAttrText::inputsStep))
    ((distanceWeight, rigExec::SchemaAttrText::inputsDistanceWeight))
    ((displacement, rigExec::SchemaAttrText::inputsDisplacement))
    ((inwardConstraint, rigExec::SchemaAttrText::inputsInwardConstraint))
    ((outwardConstraint, rigExec::SchemaAttrText::inputsOutwardConstraint))
    ((driverWeights, rigExec::SchemaAttrText::inputsDriverWeights))
    ((driverBaseWeights, rigExec::SchemaAttrText::inputsDriverBaseWeights))
    ((driverDeltaFrame, rigExec::SchemaAttrText::rigExecDriverDeltaFrame))
    ((dropoffDistance, rigExec::SchemaAttrText::inputsDropoffDistance))
    ((rayOrigin, rigExec::SchemaAttrText::rigExecRayOrigin))
    ((rayDirection, rigExec::SchemaAttrText::rigExecRayDirection))
    ((rayUp, rigExec::SchemaAttrText::rigExecRayUp))
    ((shaderOffset, rigExec::SchemaAttrText::rigExecShaderOffset))
    ((projectionMode, rigExec::SchemaAttrText::rigExecProjectionMode))
    ((smoothing, rigExec::SchemaAttrText::inputsSmoothing))
    ((frameTransport, rigExec::SchemaAttrText::inputsFrameTransport))
    ((smoothWeights, rigExec::SchemaAttrText::inputsSmoothWeights))
    ((edges, rigExec::SchemaAttrText::inputsEdges))
    ((onlySmooth, rigExec::SchemaAttrText::inputsOnlySmooth))
    ((computationToTarget, rigExec::SchemaAttrText::inputsComputationToTarget))
    ((evaluation, rigExec::SchemaAttrText::rigExecEvaluation))
    ((interpolationU, rigExec::SchemaAttrText::rigExecInterpolationU))
    ((interpolationV, rigExec::SchemaAttrText::rigExecInterpolationV))
    ((interpolationW, rigExec::SchemaAttrText::rigExecInterpolationW))
    ((origin, rigExec::SchemaAttrText::rigExecOrigin))
    ((spacing, rigExec::SchemaAttrText::rigExecSpacing))
    ((strength, rigExec::SchemaAttrText::rigExecStrength))
    ((mask, rigExec::SchemaAttrText::rigExecMask))
    ((pointSpace, rigExec::SchemaAttrText::rigExecPointSpace))
    ((cageMatrix, rigExec::SchemaAttrText::rigExecCageMatrix))
    ((surfaceMatrix, rigExec::SchemaAttrText::rigExecSurfaceMatrix))
    ((targetMatrix, rigExec::SchemaAttrText::rigExecTargetMatrix))
    ((snapMode, rigExec::SchemaAttrText::rigExecSnapMode))
    ((offset, rigExec::SchemaAttrText::rigExecOffset))
    ((triangles, rigExec::SchemaAttrText::rigExecTriangles))
);

// The values those reads fall back to, and the three states a revision's
// status reports. Same reason.
TF_DEFINE_PRIVATE_TOKENS(
    _valueTokens,
    ((classicLinear, "classicLinear"))
    ((target, "target"))
    ((disabled, "disabled"))
    ((ok, "ok"))
    ((moverFailed, "moverFailed"))
    ((cloth, "cloth"))
    ((rest, "rest"))
    ((local, "local"))
    ((material, "material"))
    ((vertex, "vertex"))
    ((legacy, "legacy"))
    ((bspline, "bspline"))
    ((onSurface, "onSurface"))
);

namespace rigExec {

namespace {

const TfToken _noKindToken;
const TfToken &
_RevisionKindToken(RigExecRevisionOp op)
{
    switch (op) {
    case RigExecRevisionOp::Matrix:
        return _kindTokens->matrix;
    case RigExecRevisionOp::Skin:
        return _kindTokens->skin;
    case RigExecRevisionOp::BlendShape:
        return _kindTokens->blendShape;
    case RigExecRevisionOp::VolumeCorrect:
        return _kindTokens->volumeCorrect;
    case RigExecRevisionOp::Smooth:
        return _kindTokens->smooth;
    case RigExecRevisionOp::DeltaMush:
        return _kindTokens->deltaMush;
    case RigExecRevisionOp::Wrinkle:
        return _kindTokens->wrinkle;
    case RigExecRevisionOp::Lattice:
        return _kindTokens->lattice;
    case RigExecRevisionOp::SurfaceProject:
        return _kindTokens->surfaceProject;
    case RigExecRevisionOp::Ribbon:
        return _kindTokens->ribbon;
    case RigExecRevisionOp::Wire:
        return _kindTokens->wire;
    case RigExecRevisionOp::EmitGuidePoints:
        return _kindTokens->emitGuidePoints;
    case RigExecRevisionOp::External:
        return _kindTokens->external;
    case RigExecRevisionOp::RecomputeNormals:
        return _kindTokens->recomputeNormals;
    case RigExecRevisionOp::RecomputeExtent:
        return _kindTokens->recomputeExtent;
    case RigExecRevisionOp::SurfaceProjector:
        return _kindTokens->surfaceProjector;
    case RigExecRevisionOp::ShaderDials:
        return _kindTokens->shaderDials;
    }
    // No runtime dispatch beyond the frozen operation set: an unhandled op is
    // a build error, not a silently mismatched packet.
    return _noKindToken;
}

// RIGEXEC_ENABLE_SIMD, read once while the library loads: a namespace-scope
// constant, so a kernel on a worker reads it with no guard and no lock.
const bool _simdEnabled = TfGetenvBool("RIGEXEC_ENABLE_SIMD", true);

} // namespace

bool
RigExecSimdEnabled()
{
    return _simdEnabled;
}

void
RigExecRevisionKernelTouchTokens()
{
    (void)_kindTokens.Get();
    (void)_attrTokens.Get();
    (void)_valueTokens.Get();
}

// Public alias of the table above: the frozen assembler stamps the same
// kind tokens onto worker-assembled packets.
const TfToken &
RigExecRevisionKindToken(RigExecRevisionOp op)
{
    return _RevisionKindToken(op);
}

namespace {

// The Gf matrix type of eval::SkinTransformsAreUsable.
struct _SkinMath {
    using Mat4 = GfMatrix4d;
};

// The packet as EvalCore's EnvelopePacketView: representation and range
// policy classified to its integer codes, the arrays borrowed.
eval::EnvelopePacketView
_EnvelopeView(const RigExecWeightPacket &w)
{
    eval::EnvelopePacketView v;
    v.valid = w.valid;
    v.defaultWeight = w.defaultWeight;
    v.values = w.values.data();
    v.valueCount = w.values.size();
    v.indices = w.indices.data();
    v.indexCount = w.indices.size();
    v.rangePolicyEmpty = w.rangePolicy.IsEmpty();
    v.representation = w.representation == SchemaValueText::constant
                           ? eval::kWeightConstant
                           : (w.representation == SchemaValueText::sparse
                                  ? eval::kWeightSparse
                                  : (w.representation == SchemaValueText::dense
                                         ? eval::kWeightDense
                                         : eval::kWeightRepresentationUnknown));
    v.rangePolicy = w.rangePolicy == SchemaValueText::strict
                        ? eval::kWeightPolicyStrict
                        : (w.rangePolicy == SchemaValueText::clamp
                               ? eval::kWeightPolicyClamp
                               : eval::kWeightPolicyUnknown);
    return v;
}

// The packet as EvalCore's SkinPacketView: the method classified by
// RigExecSkinMethodOf, the layout arrays borrowed from the handle or the
// packet.
eval::SkinPacketView
_SkinPacket(const RigExecMoverParameters &p)
{
    eval::SkinPacketView v;
    const RigExecSkinMethod method = RigExecSkinMethodOf(p);
    v.method = method == RigExecSkinMethod::ClassicLinear
                   ? eval::kSkinMethodClassicLinear
                   : (method == RigExecSkinMethod::DualQuaternion
                          ? eval::kSkinMethodDualQuaternion
                          : eval::kSkinMethodUnknown);
    if (const RigExecSkinTopology *const topology = p.skinTopology.get()) {
        v.hasTopology = true;
        v.topologyValidated = topology->validated;
        v.topologyInfluenceCount = topology->influenceCount;
        v.topologyIndices = topology->indices.data();
        v.topologyWeights = topology->weights.data();
        v.topologyIndexCount = topology->indices.size();
        v.topologyElementSize = topology->elementSize;
    }
    v.indices = p.skinIndices.data();
    v.weights = p.skinWeights.data();
    v.indexCount = p.skinIndices.size();
    v.weightCount = p.skinWeights.size();
    v.elementSize = p.skinElementSize;
    return v;
}

} // namespace

bool
RigExecEnvelopeIsFullStrength(const RigExecWeightPacket &envelope)
{
    return eval::EnvelopeIsFullStrength(_EnvelopeView(envelope));
}

RigExecSkinMethod
RigExecSkinMethodOf(const RigExecMoverParameters &p)
{
    if (p.skinningMethod == "classicLinear") {
        return RigExecSkinMethod::ClassicLinear;
    }
    if (p.skinningMethod == "dualQuaternion") {
        return RigExecSkinMethod::DualQuaternion;
    }
    return RigExecSkinMethod::Unknown;
}

bool
RigExecSkinLayoutIsUsable(const RigExecMoverParameters &p, size_t pointCount)
{
    return eval::SkinLayoutIsUsable(_SkinPacket(p), pointCount,
                                    p.skinTransforms.size());
}

bool
RigExecSkinTransformsAreUsable(const GfMatrix4d *transforms, size_t count)
{
    return eval::SkinTransformsAreUsable<_SkinMath>(transforms, count);
}

bool
RigExecResolveNormalsLayout(const SdfPath &target, const TfToken &interpolation,
                            bool indexed, const TfToken &orientation,
                            RigExecRevisionBinding *binding, std::string *why)
{
    const auto refuse = [&](const std::string &reason) {
        if (why)
            *why = reason;
        return false;
    };
    if (indexed)
        return refuse("indexed normals " + target.GetString() +
                      " cannot be maintained on a moved mesh; author them "
                      "unindexed");
    const TfToken &layout =
        interpolation.IsEmpty() ? UsdGeomTokens->vertex : interpolation;
    if (layout != UsdGeomTokens->vertex && layout != UsdGeomTokens->varying &&
        layout != UsdGeomTokens->faceVarying)
        return refuse("normals " + target.GetString() + " with " +
                      layout.GetString() +
                      " interpolation cannot be maintained on a moved mesh; "
                      "author vertex, varying or faceVarying normals");
    binding->normalsPerCorner = layout == UsdGeomTokens->faceVarying;
    binding->normalsLeftHanded = orientation == UsdGeomTokens->leftHanded;
    return true;
}

void
RigExecAttachNormalsTopology(RigExecRevisionBinding *binding, size_t pointCount,
                             const VtIntArray &counts,
                             const VtIntArray &indices)
{
    binding->normalsTopology =
        std::make_shared<const RigExecVertexNormalsTopology>(
            RigExecBuildVertexNormalsTopology(pointCount, counts.cdata(),
                                              counts.size(), indices.cdata(),
                                              indices.size()));
}

bool
RigExecRevisionGateHolds(RigExecRevisionOp op, const RigExecMoverParameters &p)
{
    // The kernel half of a group gate (gate.h): the packet facts alone,
    // with no written-group proof. The enable half stays with the caller.
    eval::GroupGateFacts facts;
    facts.enabled = true;
    facts.op = int(op);
    facts.envelope = _EnvelopeView(p.weights);
    facts.skinMethod = _SkinPacket(p).method;
    facts.blendSurfaceFrame = p.blendSurfaceFrame;
    facts.regularGrid = p.latticeSettings.regularGrid;
    return eval::GroupGateHolds(facts);
}

bool
RigExecRevisionBinding::operator==(const RigExecRevisionBinding &o) const
{
    return moverPath == o.moverPath && target == o.target &&
           transform == o.transform && transformSpace == o.transformSpace &&
           carrySpace == o.carrySpace && influences == o.influences &&
           weightObject == o.weightObject && base == o.base &&
           topologyCounts == o.topologyCounts &&
           topologyIndices == o.topologyIndices && cagePoints == o.cagePoints &&
           surfacePoints == o.surfacePoints && bindCoords == o.bindCoords &&
           driverFrames == o.driverFrames &&
           driverCurvePoints == o.driverCurvePoints &&
           driverCurveOrder == o.driverCurveOrder &&
           driverCurveKnots == o.driverCurveKnots &&
           driverTransformCount == o.driverTransformCount &&
           driverSpaceCount == o.driverSpaceCount &&
           driverBaseTransformCount == o.driverBaseTransformCount &&
           widths == o.widths && normalsPerCorner == o.normalsPerCorner &&
           normalsLeftHanded == o.normalsLeftHanded &&
           shaderDials == o.shaderDials &&
           meshWorldInverse == o.meshWorldInverse &&
           blendInputs == o.blendInputs && blendSamples == o.blendSamples &&
           phases == o.phases && transformPhase == o.transformPhase &&
           externalSchema == o.externalSchema &&
           externalCompileData == o.externalCompileData &&
           externalStructure == o.externalStructure &&
           externalCompileSources == o.externalCompileSources &&
           externalInputs == o.externalInputs;
}

std::optional<RigExecRevisionOp>
RigExecRevisionOpForSchema(const TfToken &schemaType, const TfToken &curveMode)
{
    // Resolved by the mover's own TU (see movers/): most movers name a
    // fixed op, the curve mover resolves its authored mode, and anything
    // without a row revises no point chain.
    const RigExecMoverHandler *handler = RigExecFindMoverHandler(schemaType);
    if (!handler) {
        return std::nullopt;
    }
    return handler->resolveOp(curveMode);
}

std::string
RigExecReadPhase::GetAsString() const
{
    switch (kind) {
    case RigExecReadPhaseKind::Base:
        return "base";
    case RigExecReadPhaseKind::Preceding:
        return "preceding";
    case RigExecReadPhaseKind::Final:
        return "final";
    case RigExecReadPhaseKind::AtPrim: {
        std::string text;
        if (!RigExecSpellPathText(prim, &text)) {
            text = prim.GetString();
        }
        return text;
    }
    }
    return "base";
}

bool
RigExecParseReadPhase(const std::string &authored, RigExecReadPhase *phase,
                      std::string *error)
{
    if (!phase) {
        return false;
    }
    if (authored.empty() || authored == "base") {
        *phase = RigExecReadPhase{RigExecReadPhaseKind::Base, SdfPath()};
        return true;
    }
    if (authored == "preceding") {
        *phase = RigExecReadPhase{RigExecReadPhaseKind::Preceding, SdfPath()};
        return true;
    }
    if (authored == "final") {
        *phase = RigExecReadPhase{RigExecReadPhaseKind::Final, SdfPath()};
        return true;
    }
    // Anything else must be an absolute prim path. A relative path would have
    // to be resolved against something, and there are two equally plausible
    // somethings here (the mover, the target), so it is rejected rather than
    // guessed.
    if (!SdfPath::IsValidPathString(authored)) {
        if (error) {
            *error = "'" + authored +
                     "' is not base, preceding, final, or a valid prim path";
        }
        return false;
    }
    const SdfPath path(authored);
    if (!path.IsAbsolutePath() || !path.IsPrimPath()) {
        if (error) {
            *error = "'" + authored +
                     "' must be an ABSOLUTE prim path (or base, preceding, "
                     "final)";
        }
        return false;
    }
    *phase = RigExecReadPhase{RigExecReadPhaseKind::AtPrim, path};
    return true;
}

namespace {

// Interned once, at load: some readers resolve a phase every frame, and
// interning a name takes the token registry's lock.
const TfToken _readPhaseField(RigExecReadPhaseMetadataName);

} // namespace

bool
RigExecResolveReadPhase(const UsdObject &property, RigExecReadPhase *phase,
                        std::string *error)
{
    if (!phase) {
        return false;
    }
    *phase = RigExecReadPhase();
    if (!property.IsValid()) {
        return true;
    }
    std::string authored;
    if (!property.GetMetadata(_readPhaseField, &authored) || authored.empty()) {
        return true;
    }
    std::string why;
    if (!RigExecParseReadPhase(authored, phase, &why)) {
        if (error) {
            *error = property.GetPath().GetString() + ": " +
                     RigExecReadPhaseMetadataName + " " + why;
        }
        return false;
    }
    return true;
}

namespace {

// Every scalar mover input consults the generation's resolved property set
// before the authored stage. This is what lets a property-domain mover drive
// another mover's common envelope without a second evaluation model.
template <class T>
T
_Read(const UsdPrim &prim, const TfToken &attr, T fallback, UsdTimeCode time,
      const RigExecResolvedInputs *resolved)
{
    T value = fallback;
    if (const UsdAttribute a = prim.GetAttribute(attr)) {
        if (resolved && resolved->GetAttribute(a, time, &value)) {
            return value;
        }
        a.Get(&value, time);
    }
    return value;
}

// A scalar mover input read through its connections; a .rigexec runtime
// evaluates it over the file's input slots as a path read row.
template <class T>
T
_RecordedInput(const UsdPrim &prim, const TfToken &name, T fallback,
               UsdTimeCode time, const RigExecResolvedInputs *resolved)
{
    return _Read<T>(prim, name, fallback, time, resolved);
}

// A structural token on the mover (rigExec:weightBlend, rigExec:pointFrame,
// rigExec:driverDeltaFrame), read off the authored stage. The runtime and
// the frozen replay have no stage to ask; they replay this read (the file
// holds it as a path read), and a read nobody holds replays as the
// fallback. Guarded on the prim because the frozen replay calls the
// assemblers with none.
TfToken
_RecordedToken(const UsdPrim &prim, const TfToken &name,
               const TfToken &fallback, UsdTimeCode time)
{
    TfToken value = fallback;
    if (!prim) {
        return value;
    }
    if (const UsdAttribute a = prim.GetAttribute(name)) {
        a.Get(&value, time);
    }
    return value;
}

} // namespace

RigExecRevisionBinding
RigExecResolveRevisionBinding(const UsdPrim &moverPrim, const SdfPath &target,
                              const std::map<SdfPath, SdfPath> &frameChainHeads)
{
    RigExecRevisionBinding binding;
    if (!moverPrim) {
        return binding;
    }
    binding.moverPath = moverPrim.GetPath();
    binding.target = target;

    // Per-mover inputs, bound by the mover's own TU (see movers/). A
    // type with no row, or a row with no binder, binds nothing here.
    if (const RigExecMoverHandler *handler =
            RigExecFindMoverHandler(moverPrim.GetTypeName())) {
        binding.handler = handler;
        binding.externalSchema = moverPrim.GetTypeName();
        if (handler->bind) {
            const SdfPath ownerPath = target.GetPrimPath();
            const RigExecMoverBindContext ctx{moverPrim, target, ownerPath,
                                              frameChainHeads, &binding};
            handler->bind(ctx);
        }
        if (handler->declareExternalInputs) {
            const RigExecMoverBindContext ctx{moverPrim, target,
                                              target.GetPrimPath(),
                                              frameChainHeads, &binding};
            handler->declareExternalInputs(ctx, &binding.externalInputs);
        }
    }

    // Every point-chain mover may narrow its application with a weight object.
    const SdfPathVector weights =
        RigExecRelationshipTargets(moverPrim, _attrTokens->weightObjectRel);
    if (!weights.empty()) {
        binding.weightObject = weights[0];
    }

    return binding;
}

RigExecMoverStatus
RigExecStatusForParameters(const RigExecMoverParameters &parameters,
                           const std::string &moverText)
{
    RigExecMoverStatus status;
    if (!parameters.enabled) {
        status.state = _valueTokens->disabled;
    } else if (parameters.valid) {
        status.state = _valueTokens->ok;
    } else {
        status.state = _valueTokens->moverFailed;
        // First bad canonical public address: reports the failed mover's
        // own path.
        status.firstBadAddress = moverText;
    }
    return status;
}

RigExecMoverStatus
RigExecStatusForParameters(const RigExecMoverParameters &parameters,
                           const SdfPath &moverPath)
{
    // Spelled only on the failure arm.
    if (parameters.enabled && !parameters.valid) {
        return RigExecStatusForParameters(parameters, moverPath.GetString());
    }
    return RigExecStatusForParameters(parameters, std::string());
}

namespace {

// An upstream array at \p path: authored-level, so it answers a read that
// bypasses the resolved inputs (rest data read at Default).
template <typename A>
bool
_StageUpstreamArray(const std::map<SdfPath, VtValue> *upstream,
                    const SdfPath &path, A *value)
{
    if (!upstream || path.IsEmpty()) {
        return false;
    }
    const auto it = upstream->find(path);
    if (it == upstream->end() || !it->second.IsHolding<A>()) {
        return false;
    }
    *value = it->second.UncheckedGet<A>();
    return true;
}

// Reads a typed array from an exact property path on the mover's stage.
// \p resolved is null for BIND-TIME reads and only for those. A rest cage, a
// rest geometry, a bind-time topology: those are the authored neutral pose the
// deformation is measured against, so a read phase has nothing to say about
// them -- and serving one the same phased value as the live read makes the two
// operands equal and the whole deformation an identity. \p upstream, when
// given, answers before the stage at any time.
template <typename T>
std::vector<T>
_Array(const UsdPrim &moverPrim, const SdfPath &path, UsdTimeCode time,
       const RigExecResolvedInputs *resolved = nullptr,
       const std::map<SdfPath, VtValue> *upstream = nullptr)
{
    std::vector<T> out;
    if (path.IsEmpty() || !moverPrim) {
        return out;
    }
    VtArray<T> value;
    if ((resolved && resolved->Get(path, &value)) ||
        _StageUpstreamArray(upstream, path, &value)) {
        out.assign(value.begin(), value.end());
        return out;
    }
    if (const UsdAttribute a = moverPrim.GetStage()->GetAttributeAtPath(path)) {
        a.Get(&value, time);
    }
    out.assign(value.begin(), value.end());
    return out;
}

} // namespace

namespace {

// Whether none of \p names on \p moverPrim might vary with time or has an
// authored connection; false for an invalid prim.
bool
_SkinLayoutAttributesAreFixed(const UsdPrim &moverPrim,
                              std::initializer_list<TfToken> names)
{
    if (!moverPrim) {
        return false;
    }
    for (const TfToken &name : names) {
        const UsdAttribute a = moverPrim.GetAttribute(name);
        if (a && (a.ValueMightBeTimeVarying() || a.HasAuthoredConnections())) {
            return false;
        }
    }
    return true;
}

} // namespace

bool
RigExecSkinLayoutTopologyIsFixed(const UsdPrim &moverPrim)
{
    return _SkinLayoutAttributesAreFixed(
        moverPrim, {_attrTokens->jointIndices, _attrTokens->elementSize});
}

void
RigExecBuildSkinTopology(TfSpan<const int> indices, TfSpan<const float> weights,
                         int elementSize, size_t influenceCount,
                         RigExecSkinTopology *topology)
{
    topology->indices.assign(indices.begin(), indices.end());
    topology->weights.assign(weights.begin(), weights.end());
    topology->elementSize = elementSize;
    topology->influenceCount = influenceCount;
    if (topology->elementSize < 1 ||
        topology->weights.size() != topology->indices.size() ||
        topology->indices.size() % size_t(topology->elementSize) != 0) {
        return;
    }
    topology->pointCount =
        topology->indices.size() / size_t(topology->elementSize);
    // Exactly RigExecSkinLayout::Validate's shape, range and weight rules,
    // against a table whose SIZE is compiled rig state. The matrices themselves are
    // checked every frame by the caller.
    if (topology->influenceCount == 0) {
        return;
    }
    for (size_t i = 0; i < topology->indices.size(); ++i) {
        const int index = topology->indices[i];
        if (index < 0 || size_t(index) >= topology->influenceCount) {
            return;
        }
        const float weight = topology->weights[i];
        if (!std::isfinite(weight) || weight < 0.0f) {
            return;
        }
    }
    topology->validated = true;
}

namespace {

// The native view of a blend sample for blendShapeKernel.h.
struct _BlendSampleTraits {
    static float Activation(const RigExecBlendSampleData &s)
    {
        return s.activation;
    }
    static const RigExecBlendSampleLayout *
    Layout(const RigExecBlendSampleData &s)
    {
        return s.layout.get();
    }
    static const GfVec3f *DensePoints(const RigExecBlendSampleData &s)
    {
        return s.PointData();
    }
    static size_t DenseCount(const RigExecBlendSampleData &s)
    {
        return s.PointCount();
    }
};

} // namespace

bool
RigExecSumBlendChannels(const std::vector<RigExecBlendChannel> &channels,
                        const GfVec3f *base, size_t baseCount,
                        std::vector<GfVec3f> *deltas)
{
    // The frozen assembler calls this too, and a frozen frame runs on its
    // own thread alone.
    const auto forRange = [](size_t n, const auto &fn) {
        if (RigExecParallelEvaluationEnabled() &&
            !RigExecFrozenSerialActive() &&
            n >= RigExecGeometryParallelThreshold)
            WorkParallelForN(n, fn, RigExecGeometryGrainSize);
        else
            fn(0, n);
    };
    return RigExecSumBlendChannelsKernel<_BlendSampleTraits>(
        channels, [](const RigExecBlendChannel &c) { return c.weight; }, base,
        baseCount, deltas, forRange);
}

bool
RigExecSumBlendChannels(const std::vector<RigExecBlendChannel> &channels,
                        const std::vector<GfVec3f> &base,
                        std::vector<GfVec3f> *deltas)
{
    return RigExecSumBlendChannels(channels, base.data(), base.size(), deltas);
}

namespace {

// The iterative deformers' scalar inputs, in the stage assembler's order,
// each with its fallback and the packet field it fills.
template <class Fn>
void
_IterativeScalars(RigExecRevisionOp op, RigExecMoverParameters &params, Fn &&fn)
{
    if (op == RigExecRevisionOp::DeltaMush) {
        fn(_attrTokens->iterations, 10, params.mushIterations);
        fn(_attrTokens->step, 0.5f, params.mushStep);
        fn(_attrTokens->pinBorders, true, params.mushPinBorders);
        fn(_attrTokens->distanceWeight, 0.0f, params.mushDistanceWeight);
        fn(_attrTokens->displacement, 1.0f, params.mushDisplacement);
        fn(_attrTokens->inwardConstraint, 0.0f,
           params.mushSettings.inwardConstraint);
        fn(_attrTokens->outwardConstraint, 0.0f,
           params.mushSettings.outwardConstraint);
    } else if (op == RigExecRevisionOp::Wrinkle) {
        RigExecWrinkleSettings &s = params.wrinkleSettings;
        fn(_attrTokens->iterations, 80, s.iterations);
        fn(_attrTokens->neighborDistance, 2, s.neighborDistance);
        fn(_attrTokens->restLengthScale, 1.0f, s.restLengthScale);
        fn(_attrTokens->stretchStiffness, 1.0f, s.stretchStiffness);
        fn(_attrTokens->compressionStiffness, 1.0f, s.compressionStiffness);
        fn(_attrTokens->bendStiffness, 0.1f, s.bendStiffness);
        fn(_attrTokens->maxDisplacement, 0.2f, s.maxDisplacement);
        fn(_attrTokens->pinBorders, true, s.pinBorders);
        fn(_attrTokens->tangentPlaneCollisions, true, s.tangentPlaneCollisions);
        fn(_attrTokens->tangentPlaneInset, 0.0f, s.tangentPlaneInset);
        fn(_attrTokens->wrinkleScale, 1.0f, s.wrinkleScale);
        fn(_attrTokens->smoothingIterations, 0, s.smoothingIterations);
    }
}

template <class T>
constexpr RigExecRevisionLeafType
_ScalarLeafType()
{
    if constexpr (std::is_same_v<T, bool>) {
        return RigExecRevisionLeafType::Bool;
    } else if constexpr (std::is_same_v<T, int>) {
        return RigExecRevisionLeafType::Int;
    } else {
        static_assert(std::is_same_v<T, float>, "an iterative scalar type");
        return RigExecRevisionLeafType::Float;
    }
}

} // namespace

bool
RigExecRevisionLeafRoleIsTopology(RigExecRevisionLeafRole role)
{
    switch (role) {
    case RigExecRevisionLeafRole::ElementSize:
    case RigExecRevisionLeafRole::JointIndices:
    case RigExecRevisionLeafRole::TopologyCounts:
    case RigExecRevisionLeafRole::TopologyIndices:
    case RigExecRevisionLeafRole::Divisions:
    case RigExecRevisionLeafRole::CurveOrder:
    case RigExecRevisionLeafRole::CurveKnots:
    case RigExecRevisionLeafRole::MushEdges:
    case RigExecRevisionLeafRole::SnapTriangles:
        return true;
    default:
        return false;
    }
}

void
RigExecDeclareRevisionLeaves(RigExecRevisionOp op, const SdfPath &moverPath,
                             const RigExecRevisionBinding &binding,
                             RigExecRevisionLeafDecl *decl)
{
    using Role = RigExecRevisionLeafRole;
    using Type = RigExecRevisionLeafType;
    using Time = RigExecRevisionLeafTime;
    using Flavour = RigExecRevisionLeafFlavour;
    decl->assembles = true;
    const auto add = [decl](Role role, const SdfPath &path, Type type,
                            Time time, Flavour flavour, VtValue fallback) {
        if (path.IsEmpty()) {
            return; // _Array's empty path: the read answers an empty array
        }
        decl->roles[size_t(role)] =
            decl->Add({path, type, time, flavour, std::move(fallback)});
    };
    const auto mover = [&moverPath](const TfToken &name) {
        return moverPath.AppendProperty(name);
    };
    // Every arm's reads in its own order. A read only some branch takes is
    // declared regardless: the sample is a superset, the assembly reads the
    // leaf exactly where the stage assembler reads the stage.
    const auto envelope = [&]() {
        add(Role::Enabled, mover(_attrTokens->enabled), Type::Bool,
            Time::AtTime, Flavour::Resolved, VtValue(true));
        add(Role::DefaultWeight, mover(_attrTokens->defaultWeight), Type::Float,
            Time::AtTime, Flavour::Resolved, VtValue(1.0f));
    };
    const auto array = [&](Role role, const SdfPath &path, Type type,
                           VtValue empty) {
        add(role, path, type, Time::AtTime, Flavour::OverlayThenRaw,
            std::move(empty));
    };
    const auto topology = [&]() {
        array(Role::TopologyCounts, binding.topologyCounts, Type::IntArray,
              VtValue(VtIntArray()));
        array(Role::TopologyIndices, binding.topologyIndices, Type::IntArray,
              VtValue(VtIntArray()));
    };
    switch (op) {
    case RigExecRevisionOp::Matrix:
        // rigExec:pointFrame is read and discarded, as the stage assembler
        // reads it: the runtime's fold replays the read.
        add(Role::WeightBlend, mover(_attrTokens->weightBlend), Type::Token,
            Time::AtTime, Flavour::Raw, VtValue(TfToken()));
        add(Role::PointFrame, mover(_attrTokens->pointFrame), Type::Token,
            Time::AtTime, Flavour::Raw, VtValue(TfToken()));
        envelope();
        break;
    case RigExecRevisionOp::Skin:
        envelope();
        add(Role::SkinningMethod, mover(_attrTokens->skinningMethod),
            Type::Token, Time::AtTime, Flavour::Resolved,
            VtValue(_valueTokens->classicLinear));
        array(Role::JointIndices, mover(_attrTokens->jointIndices),
              Type::IntArray, VtValue(VtIntArray()));
        array(Role::JointWeights, mover(_attrTokens->jointWeights),
              Type::FloatArray, VtValue(VtFloatArray()));
        add(Role::ElementSize, mover(_attrTokens->elementSize), Type::Int,
            Time::AtTime, Flavour::Resolved, VtValue(1));
        break;
    case RigExecRevisionOp::RecomputeNormals:
    case RigExecRevisionOp::RecomputeExtent:
        // Synthesized maintenance: no enable and no envelope read.
        topology();
        if (op == RigExecRevisionOp::RecomputeExtent) {
            array(Role::Widths, binding.widths, Type::FloatArray,
                  VtValue(VtFloatArray()));
        }
        break;
    case RigExecRevisionOp::BlendShape:
        envelope();
        add(Role::DeltaSpace, mover(_attrTokens->deltaSpace), Type::Token,
            Time::AtDefault, Flavour::Raw, VtValue(_valueTokens->target));
        topology();
        break;
    case RigExecRevisionOp::Smooth:
        envelope();
        topology();
        break;
    case RigExecRevisionOp::SurfaceProject:
        envelope();
        array(Role::SurfacePoints, binding.surfacePoints, Type::Vec3fArray,
              VtValue(VtVec3fArray()));
        topology();
        // The snap settings, each read through the resolved inputs.
        add(Role::SnapMode, mover(_attrTokens->snapMode), Type::Token,
            Time::AtTime, Flavour::Resolved, VtValue(_valueTokens->onSurface));
        add(Role::SnapOffset, mover(_attrTokens->offset), Type::Float,
            Time::AtTime, Flavour::Resolved, VtValue(0.0f));
        add(Role::Mask, mover(_attrTokens->mask), Type::FloatArray,
            Time::AtTime, Flavour::Resolved, VtValue(VtFloatArray()));
        add(Role::SnapTriangles, mover(_attrTokens->triangles), Type::IntArray,
            Time::AtTime, Flavour::Resolved, VtValue(VtIntArray()));
        add(Role::SourceMatrix, mover(_attrTokens->surfaceMatrix),
            Type::Matrix4d, Time::AtTime, Flavour::Resolved,
            VtValue(GfMatrix4d(1.0)));
        add(Role::TargetMatrix, mover(_attrTokens->targetMatrix),
            Type::Matrix4d, Time::AtTime, Flavour::Resolved,
            VtValue(GfMatrix4d(1.0)));
        add(Role::PointSpace, mover(_attrTokens->pointSpace), Type::Token,
            Time::AtTime, Flavour::Resolved, VtValue(_valueTokens->local));
        break;
    case RigExecRevisionOp::Ribbon:
        envelope();
        array(Role::BindCoords, binding.bindCoords, Type::Vec2fArray,
              VtValue(VtArray<GfVec2f>()));
        break;
    case RigExecRevisionOp::VolumeCorrect:
    case RigExecRevisionOp::EmitGuidePoints:
        envelope();
        break;
    case RigExecRevisionOp::External:
        envelope();
        decl->externalBegin = int(decl->keys.size());
        for (const auto &key : binding.externalInputs)
            decl->Add(key);
        break;
    case RigExecRevisionOp::DeltaMush:
    case RigExecRevisionOp::Wrinkle: {
        envelope();
        add(Role::RestPoints, mover(_attrTokens->restPoints), Type::Vec3fArray,
            Time::AtDefault, Flavour::OverlayThenRaw, VtValue(VtVec3fArray()));
        topology();
        if (op == RigExecRevisionOp::Wrinkle) {
            add(Role::WrinkleTopology, mover(_attrTokens->topology),
                Type::Token, Time::AtDefault, Flavour::Resolved,
                VtValue(_valueTokens->cloth));
            add(Role::PinPoints, mover(_attrTokens->pinPoints), Type::IntArray,
                Time::AtDefault, Flavour::OverlayThenRaw,
                VtValue(VtIntArray()));
        } else {
            // deltaMush's extended settings, ahead of its scalars.
            add(Role::MushSmoothing, mover(_attrTokens->smoothing), Type::Token,
                Time::AtDefault, Flavour::Resolved,
                VtValue(_valueTokens->rest));
            add(Role::MushFrameTransport, mover(_attrTokens->frameTransport),
                Type::Token, Time::AtDefault, Flavour::Resolved,
                VtValue(_valueTokens->vertex));
            array(Role::SmoothWeights, mover(_attrTokens->smoothWeights),
                  Type::FloatArray, VtValue(VtFloatArray()));
            add(Role::MushEdges, mover(_attrTokens->edges), Type::IntArray,
                Time::AtDefault, Flavour::OverlayThenRaw,
                VtValue(VtIntArray()));
            add(Role::OnlySmooth, mover(_attrTokens->onlySmooth), Type::Bool,
                Time::AtTime, Flavour::Resolved, VtValue(false));
            add(Role::ComputationToTarget,
                mover(_attrTokens->computationToTarget), Type::Matrix4d,
                Time::AtTime, Flavour::Resolved, VtValue(GfMatrix4d(1.0)));
        }
        decl->scalarBegin = int(decl->keys.size());
        RigExecMoverParameters fields;
        _IterativeScalars(
            op, fields, [&](const TfToken &name, auto fallback, auto &) {
                using T = decltype(fallback);
                decl->Add({mover(name), _ScalarLeafType<T>(), Time::AtTime,
                           Flavour::Resolved, VtValue(fallback)});
            });
        break;
    }
    case RigExecRevisionOp::Lattice:
        envelope();
        // The bind-time cage reads past the resolved inputs (and the phase
        // overlay); the live cage through them.
        add(Role::RestCage, binding.cagePoints, Type::Vec3fArray,
            Time::AtDefault, Flavour::Raw, VtValue(VtVec3fArray()));
        array(Role::LiveCage, binding.cagePoints, Type::Vec3fArray,
              VtValue(VtVec3fArray()));
        add(Role::Divisions, mover(_attrTokens->divisions), Type::Vec3i,
            Time::AtTime, Flavour::Raw,
            VtValue(RigExecMoverParameters().divisions));
        // The evaluation and the regular grid's settings, each read through
        // the resolved inputs. A Bernstein lattice (evaluation "legacy") reads
        // only the evaluation.
        add(Role::LatticeEvaluation, mover(_attrTokens->evaluation),
            Type::Token, Time::AtTime, Flavour::Resolved,
            VtValue(_valueTokens->legacy));
        add(Role::InterpolationU, mover(_attrTokens->interpolationU),
            Type::Token, Time::AtTime, Flavour::Resolved,
            VtValue(_valueTokens->bspline));
        add(Role::InterpolationV, mover(_attrTokens->interpolationV),
            Type::Token, Time::AtTime, Flavour::Resolved,
            VtValue(_valueTokens->bspline));
        add(Role::InterpolationW, mover(_attrTokens->interpolationW),
            Type::Token, Time::AtTime, Flavour::Resolved,
            VtValue(_valueTokens->bspline));
        add(Role::GridOrigin, mover(_attrTokens->origin), Type::Vec3f,
            Time::AtTime, Flavour::Resolved, VtValue(GfVec3f(-0.5f)));
        add(Role::GridSpacing, mover(_attrTokens->spacing), Type::Vec3f,
            Time::AtTime, Flavour::Resolved, VtValue(GfVec3f(1.0f)));
        add(Role::GridStrength, mover(_attrTokens->strength), Type::Float,
            Time::AtTime, Flavour::Resolved, VtValue(1.0f));
        add(Role::Mask, mover(_attrTokens->mask), Type::FloatArray,
            Time::AtTime, Flavour::Resolved, VtValue(VtFloatArray()));
        add(Role::SourceMatrix, mover(_attrTokens->cageMatrix), Type::Matrix4d,
            Time::AtTime, Flavour::Resolved, VtValue(GfMatrix4d(1.0)));
        add(Role::TargetMatrix, mover(_attrTokens->targetMatrix),
            Type::Matrix4d, Time::AtTime, Flavour::Resolved,
            VtValue(GfMatrix4d(1.0)));
        add(Role::PointSpace, mover(_attrTokens->pointSpace), Type::Token,
            Time::AtTime, Flavour::Resolved, VtValue(_valueTokens->local));
        break;
    case RigExecRevisionOp::Wire:
        envelope();
        add(Role::CurveRest, binding.driverCurvePoints, Type::Vec3fArray,
            Time::AtDefault, Flavour::Raw, VtValue(VtVec3fArray()));
        add(Role::DriverWeights, mover(_attrTokens->driverWeights),
            Type::FloatArray, Time::AtTime, Flavour::Resolved,
            VtValue(VtFloatArray()));
        add(Role::DriverBaseWeights, mover(_attrTokens->driverBaseWeights),
            Type::FloatArray, Time::AtTime, Flavour::Resolved,
            VtValue(VtFloatArray()));
        add(Role::PointFrame, mover(_attrTokens->pointFrame), Type::Token,
            Time::AtTime, Flavour::Raw, VtValue(_valueTokens->rest));
        add(Role::DeltaFrame, mover(_attrTokens->driverDeltaFrame), Type::Token,
            Time::AtTime, Flavour::Raw, VtValue(_valueTokens->local));
        array(Role::CurveLive, binding.driverCurvePoints, Type::Vec3fArray,
              VtValue(VtVec3fArray()));
        add(Role::CurveOrder, binding.driverCurveOrder, Type::IntArray,
            Time::AtDefault, Flavour::Raw, VtValue(VtIntArray()));
        add(Role::CurveKnots, binding.driverCurveKnots, Type::DoubleArray,
            Time::AtDefault, Flavour::Raw, VtValue(VtDoubleArray()));
        // Read only where the attribute stands: an empty fallback.
        add(Role::Dropoff, mover(_attrTokens->dropoffDistance), Type::Float,
            Time::AtTime, Flavour::Raw, VtValue());
        array(Role::BindCoords, binding.bindCoords, Type::Vec2fArray,
              VtValue(VtArray<GfVec2f>()));
        break;
    case RigExecRevisionOp::SurfaceProjector:
        // RigExecReadProjectorTarget's reads, through the generation's
        // resolved inputs alone (a projector declares no phase).
        add(Role::RayOrigin, mover(_attrTokens->rayOrigin), Type::Vec3d,
            Time::AtTime, Flavour::Resolved, VtValue(GfVec3d(0.0, 0.0, 0.0)));
        add(Role::RayDirection, mover(_attrTokens->rayDirection), Type::Vec3d,
            Time::AtTime, Flavour::Resolved, VtValue(GfVec3d(0.0, 0.0, 1.0)));
        add(Role::RayUp, mover(_attrTokens->rayUp), Type::Vec3d, Time::AtTime,
            Flavour::Resolved, VtValue(GfVec3d(0.0, 1.0, 0.0)));
        add(Role::ShaderOffset, mover(_attrTokens->shaderOffset),
            Type::Matrix4d, Time::AtTime, Flavour::Resolved,
            VtValue(GfMatrix4d(1.0)));
        add(Role::ProjectionMode, mover(_attrTokens->projectionMode),
            Type::Token, Time::AtTime, Flavour::Raw,
            VtValue(_valueTokens->material));
        topology();
        break;
    case RigExecRevisionOp::ShaderDials:
        // One dial per source, in order (compile admits property paths
        // only; a missing attribute answers 0).
        decl->dialBegin = int(decl->keys.size());
        for (const SdfPath &dial : binding.shaderDials) {
            decl->Add({dial, Type::Dial, Time::AtTime, Flavour::Resolved,
                       VtValue(0.0)});
        }
        break;
    }
}

void
RigExecDeclareSkinLayoutLeaves(const SdfPath &moverPath,
                               RigExecRevisionLeafDecl *decl)
{
    using Role = RigExecRevisionLeafRole;
    using Type = RigExecRevisionLeafType;
    using Time = RigExecRevisionLeafTime;
    using Flavour = RigExecRevisionLeafFlavour;
    decl->roles[size_t(Role::JointIndices)] = decl->Add(
        {moverPath.AppendProperty(_attrTokens->jointIndices), Type::IntArray,
         Time::AtTime, Flavour::OverlayThenRaw, VtValue(VtIntArray())});
    decl->roles[size_t(Role::JointWeights)] = decl->Add(
        {moverPath.AppendProperty(_attrTokens->jointWeights), Type::FloatArray,
         Time::AtTime, Flavour::OverlayThenRaw, VtValue(VtFloatArray())});
    decl->roles[size_t(Role::ElementSize)] =
        decl->Add({moverPath.AppendProperty(_attrTokens->elementSize),
                   Type::Int, Time::AtTime, Flavour::Resolved, VtValue(1)});
}

namespace {

template <class T> struct _IsVtArray : std::false_type {};
template <class E> struct _IsVtArray<VtArray<E>> : std::true_type {};

// An upstream array at \p path in \p layer: authored-level, so it answers a
// raw read at any time, Default included, as a stage holding it would.
template <class T>
bool
_UpstreamArray(const std::map<SdfPath, VtValue> *layer, const SdfPath &path,
               T *value)
{
    if constexpr (_IsVtArray<T>::value) {
        if (layer && !layer->empty()) {
            const auto it = layer->find(path);
            if (it != layer->end() && it->second.IsHolding<T>()) {
                *value = it->second.UncheckedGet<T>();
                return true;
            }
        }
    }
    return false;
}

// One typed read, site for site: \p flavour over \p fallback. An array read
// of any flavour answers from the upstream \p layer before the stage.
template <class T>
T
_LeafRead(RigExecRevisionLeafFlavour flavour, const SdfPath &path,
          const UsdAttribute &a, const RigExecResolvedInputs *resolved,
          const std::map<SdfPath, VtValue> *layer, UsdTimeCode time, T value)
{
    switch (flavour) {
    case RigExecRevisionLeafFlavour::Raw:
        if (_UpstreamArray(layer, path, &value)) {
            return value;
        }
        if (a) {
            a.Get(&value, time);
        }
        return value;
    case RigExecRevisionLeafFlavour::Resolved:
        if (a) {
            if (resolved &&
                resolved->GetAttributeOverStageLayer(a, time, layer, &value)) {
                return value;
            }
            a.Get(&value, time);
        }
        return value;
    case RigExecRevisionLeafFlavour::ResolvedOnly:
        if (resolved) {
            resolved->GetAttributeOverStageLayer(a, time, layer, &value);
        }
        return value;
    case RigExecRevisionLeafFlavour::OverlayThenRaw:
        if (resolved && resolved->Get(path, &value)) {
            return value;
        }
        if (_UpstreamArray(layer, path, &value)) {
            return value;
        }
        if (a) {
            a.Get(&value, time);
        }
        return value;
    case RigExecRevisionLeafFlavour::Present:
        break;
    }
    return value;
}

template <class T>
VtValue
_LeafSample(const RigExecRevisionLeafKey &key, const UsdAttribute &a,
            const RigExecResolvedInputs *resolved,
            const std::map<SdfPath, VtValue> *layer, UsdTimeCode time)
{
    if (key.flavour == RigExecRevisionLeafFlavour::Raw &&
        key.fallback.IsEmpty()) {
        T value;
        if (_UpstreamArray(layer, key.path, &value) ||
            (a && a.Get(&value, time)))
            return VtValue(value); // A successful empty array is still present.
        return VtValue(); // Failed Get must not synthesize T{} presence.
    }
    const T fallback =
        key.fallback.IsHolding<T>() ? key.fallback.UncheckedGet<T>() : T();
    return VtValue(_LeafRead<T>(key.flavour, key.path, a, resolved, layer, time,
                                fallback));
}

} // namespace

VtValue
RigExecSampleRevisionLeaf(const RigExecRevisionLeafKey &key,
                          const UsdAttribute &attribute,
                          const RigExecResolvedInputs *resolved,
                          UsdTimeCode time,
                          const std::map<SdfPath, VtValue> *upstream)
{
    if (key.flavour == RigExecRevisionLeafFlavour::Present) {
        return VtValue(resolved && resolved->Find(key.path) != nullptr);
    }
    const UsdTimeCode at = key.time == RigExecRevisionLeafTime::AtDefault
                               ? UsdTimeCode::Default()
                               : time;
    // A site that reads only an attribute that exists: nothing stands.
    if (key.flavour == RigExecRevisionLeafFlavour::Raw &&
        key.fallback.IsEmpty() && !attribute) {
        return VtValue();
    }
    switch (key.type) {
    case RigExecRevisionLeafType::Double:
        return _LeafSample<double>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Vec3f:
        return _LeafSample<GfVec3f>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Bool:
        return _LeafSample<bool>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Int:
        return _LeafSample<int>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Float:
        return _LeafSample<float>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Token:
        return _LeafSample<TfToken>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::IntArray:
        return _LeafSample<VtIntArray>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::FloatArray:
        return _LeafSample<VtFloatArray>(key, attribute, resolved, upstream,
                                         at);
    case RigExecRevisionLeafType::Vec2fArray:
        return _LeafSample<VtArray<GfVec2f>>(key, attribute, resolved, upstream,
                                             at);
    case RigExecRevisionLeafType::Vec3fArray:
        return _LeafSample<VtVec3fArray>(key, attribute, resolved, upstream,
                                         at);
    case RigExecRevisionLeafType::Vec3i:
        return _LeafSample<GfVec3i>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Vec3d:
        return _LeafSample<GfVec3d>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::Matrix4d:
        return _LeafSample<GfMatrix4d>(key, attribute, resolved, upstream, at);
    case RigExecRevisionLeafType::DoubleArray:
        return _LeafSample<VtDoubleArray>(key, attribute, resolved, upstream,
                                          at);
    case RigExecRevisionLeafType::Dial: {
        // RigExecReadProjectorTarget's dial read, through \p resolved.
        double value = 0.0;
        const UsdAttribute &a = attribute;
        if (a && a.GetTypeName() == SdfValueTypeNames->Float) {
            float asFloat = 0.0f;
            if (!(resolved && resolved->GetAttributeOverStageLayer(
                                  a, at, upstream, &asFloat))) {
                a.Get(&asFloat, at);
            }
            value = double(asFloat);
        } else if (a) {
            if (!(resolved && resolved->GetAttributeOverStageLayer(
                                  a, at, upstream, &value))) {
                a.Get(&value, at);
            }
        }
        return VtValue(value);
    }
    }
    return key.fallback;
}

void
RigExecRevisionLeafHops(const RigExecRevisionLeafKey &key,
                        const UsdAttribute &attribute,
                        std::vector<SdfPath> *hops, bool *varying)
{
    hops->clear();
    *varying = false;
    hops->push_back(key.path);
    const bool atTime = key.time == RigExecRevisionLeafTime::AtTime;
    if (key.flavour == RigExecRevisionLeafFlavour::Present || !attribute) {
        return;
    }
    *varying = atTime && attribute.ValueMightBeTimeVarying();
    if (key.flavour != RigExecRevisionLeafFlavour::Resolved &&
        key.flavour != RigExecRevisionLeafFlavour::ResolvedOnly) {
        return;
    }
    // GetAttribute's walk: single authored connections, followed until a hop
    // has none or more than one, or the walk meets itself. The float read of
    // a double hop recurses from that hop over the same walk.
    std::set<SdfPath> visiting{attribute.GetPath()};
    UsdAttribute a = attribute;
    while (a) {
        SdfPathVector connections;
        if (a.HasAuthoredConnections()) {
            a.GetConnections(&connections);
        }
        if (connections.size() != 1) {
            break;
        }
        a = a.GetPrim().GetStage()->GetAttributeAtPath(connections[0]);
        if (!a) {
            // A target with no attribute yet ends the walk, and is still
            // where the read can reach: authoring it changes the answer.
            hops->push_back(connections[0]);
            break;
        }
        if (!visiting.insert(a.GetPath()).second) {
            break;
        }
        hops->push_back(a.GetPath());
        *varying = *varying || (atTime && a.ValueMightBeTimeVarying());
    }
}

namespace {

// The leaves of one covered operation, read where the stage assembler reads
// the stage.
struct _Leaves {
    const RigExecRevisionLeafView &view;

    const VtValue *At(RigExecRevisionLeafRole role) const
    {
        const int k = view.decl ? view.decl->Role(role) : -1;
        if (k < 0 || !view.values || size_t(k) >= view.values->size()) {
            return nullptr;
        }
        return &(*view.values)[size_t(k)];
    }

    // A scalar the operation always reads: an undeclared one is reported
    // (when asked) and answers the site's fallback.
    template <class T>
    T Scalar(RigExecRevisionLeafRole role, const T &fallback,
             const char *name) const
    {
        const VtValue *v = At(role);
        if (!v) {
            if (view.missing) {
                view.missing->push_back(name);
            }
            return fallback;
        }
        return v->IsHolding<T>() ? v->UncheckedGet<T>() : fallback;
    }

    // _Array: the leaf's array copied out, empty when undeclared. A points
    // read through the resolved inputs takes the phase overlay first; a raw
    // one (the lattice's bind-time cage, the wire's rest curve) never does.
    template <class T> std::vector<T> Array(RigExecRevisionLeafRole role) const
    {
        std::vector<T> out;
        const VtValue *v = At(role);
        if (!v) {
            return out;
        }
        if constexpr (std::is_same_v<T, GfVec3f>) {
            const RigExecRevisionLeafKey &key =
                view.decl->keys[size_t(view.decl->Role(role))];
            VtVec3fArray phased;
            if (view.phased &&
                key.flavour == RigExecRevisionLeafFlavour::OverlayThenRaw &&
                view.phased->Get(key.path, &phased)) {
                out.assign(phased.begin(), phased.end());
                return out;
            }
        }
        if (v->IsHolding<VtArray<T>>()) {
            const VtArray<T> &held = v->UncheckedGet<VtArray<T>>();
            out.assign(held.begin(), held.end());
        }
        return out;
    }
    // Key \p k of the declaration as \p T, or \p fallback.
    template <class T> T Key(int k, const T &fallback) const
    {
        if (k < 0 || !view.values || size_t(k) >= view.values->size()) {
            return fallback;
        }
        const VtValue &v = (*view.values)[size_t(k)];
        return v.IsHolding<T>() ? v.UncheckedGet<T>() : fallback;
    }
};

} // namespace

void
RigExecReadProjectorTargetFromLeaves(RigExecRevisionOp op,
                                     const RigExecRevisionBinding &binding,
                                     const RigExecRevisionLeafView &leaves,
                                     RigExecProjectorReads *reads)
{
    using Role = RigExecRevisionLeafRole;
    const _Leaves L{leaves};
    if (op == RigExecRevisionOp::ShaderDials) {
        reads->dials.clear();
        const int begin = leaves.decl ? leaves.decl->dialBegin : -1;
        for (size_t i = 0; i < binding.shaderDials.size(); ++i) {
            reads->dials.push_back(
                begin < 0 ? 0.0 : L.Key<double>(begin + int(i), 0.0));
        }
        return;
    }
    reads->rayOrigin =
        L.Scalar<GfVec3d>(Role::RayOrigin, GfVec3d(0.0, 0.0, 0.0),
                          SchemaAttrText::rigExecRayOrigin);
    reads->rayDirection =
        L.Scalar<GfVec3d>(Role::RayDirection, GfVec3d(0.0, 0.0, 1.0),
                          SchemaAttrText::rigExecRayDirection);
    reads->rayUp = L.Scalar<GfVec3d>(Role::RayUp, GfVec3d(0.0, 1.0, 0.0),
                                     SchemaAttrText::rigExecRayUp);
    reads->shaderOffset =
        L.Scalar<GfMatrix4d>(Role::ShaderOffset, GfMatrix4d(1.0),
                             SchemaAttrText::rigExecShaderOffset);
    reads->reproject =
        L.Scalar<TfToken>(Role::ProjectionMode, _valueTokens->material,
                          SchemaAttrText::rigExecProjectionMode) == "reproject";
    reads->faceVertexCounts = L.Array<int>(Role::TopologyCounts);
    reads->faceVertexIndices = L.Array<int>(Role::TopologyIndices);
}

// Source adapter and pure projector arithmetic survive executor retirement.
GfMatrix4d
RigExecWorldFromRest(const std::array<GfVec3d, 4> &restPoints,
                     const GfMatrix4d &restToPose)
{
    GfMatrix4d rest(1.0);
    RigExecPointsToMatrix(RigExecIdentityLandmarks(), restPoints, &rest);
    return rest * restToPose;
}

RrMat4r
RigExecWorldFromRest(const std::array<RrVec3r, 4> &restPoints,
                     const RrMat4r &restToPose)
{
    RrMat4r rest(1);
    RigExecPointsToMatrix(RigExecIdentityLandmarksT<RrVec3r>(), restPoints,
                          &rest);
    return rest * restToPose;
}

void
RigExecReadProjectorTarget(const UsdPrim &projectorPrim, RigExecRevisionOp op,
                           const RigExecRevisionBinding &binding,
                           const RigExecResolvedInputs *resolved,
                           UsdTimeCode time, RigExecProjectorReads *reads)
{
    if (!projectorPrim) {
        return;
    }
    if (op == RigExecRevisionOp::ShaderDials) {
        // The dials, each read through the generation's resolved inputs so
        // a property chain revising one is what the shader sees.
        const UsdStageRefPtr stage = projectorPrim.GetStage();
        reads->dials.clear();
        for (const SdfPath &dial : binding.shaderDials) {
            const UsdAttribute a = stage->GetAttributeAtPath(dial);
            double value = 0.0;
            if (a && a.GetTypeName() == SdfValueTypeNames->Float) {
                float asFloat = 0.0f;
                if (!(resolved && resolved->GetAttribute(a, time, &asFloat))) {
                    a.Get(&asFloat, time);
                }
                value = double(asFloat);
            } else if (a) {
                if (!(resolved && resolved->GetAttribute(a, time, &value))) {
                    a.Get(&value, time);
                }
            }
            reads->dials.push_back(value);
        }
        return;
    }
    reads->rayOrigin =
        _RecordedInput<GfVec3d>(projectorPrim, _attrTokens->rayOrigin,
                                GfVec3d(0.0, 0.0, 0.0), time, resolved);
    reads->rayDirection =
        _RecordedInput<GfVec3d>(projectorPrim, _attrTokens->rayDirection,
                                GfVec3d(0.0, 0.0, 1.0), time, resolved);
    reads->rayUp =
        _RecordedInput<GfVec3d>(projectorPrim, _attrTokens->rayUp,
                                GfVec3d(0.0, 1.0, 0.0), time, resolved);
    reads->shaderOffset =
        _RecordedInput<GfMatrix4d>(projectorPrim, _attrTokens->shaderOffset,
                                   GfMatrix4d(1.0), time, resolved);
    reads->reproject =
        _RecordedToken(projectorPrim, _attrTokens->projectionMode,
                       _valueTokens->material, time) == "reproject";
    reads->faceVertexCounts =
        _Array<int>(projectorPrim, binding.topologyCounts, time, resolved);
    reads->faceVertexIndices =
        _Array<int>(projectorPrim, binding.topologyIndices, time, resolved);
}

} // namespace rigExec
