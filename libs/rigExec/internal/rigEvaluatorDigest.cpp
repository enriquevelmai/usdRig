// Structural fingerprints and digest settlement.

#include "rigExecSchema/schemaNames.h"
#include "rigExec/internal/rigEvaluatorInternal.h"
#include "rigExec/internal/rigEvaluatorDependencies.h"
#include "rigExec/internal/rigEvaluatorConstraints.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/internal/pathText.h"
#include "rigExec/internal/crossDomainInputs.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/moverRegistry.h"

#include "pxr/base/work/dispatcher.h"
#include "pxr/base/work/withScopedParallelism.h"
#include "pxr/base/work/threadLimits.h"
#include "pxr/base/tf/diagnostic.h"
#include "pxr/base/tf/getenv.h"
#include "pxr/base/tf/staticTokens.h"
#include "pxr/base/tf/stringUtils.h"
#include "pxr/base/vt/dictionary.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/primRange.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usdGeom/tokens.h"
#include "pxr/usd/usdGeom/xformable.h"

#include <algorithm>
#include <array>
#include <functional>
#include <set>
#include <unordered_map>

// The Skeleton2d digest's names, interned once when the library loads.
TF_DEFINE_PRIVATE_TOKENS(_bone2dDigestRels,
    ((targetCandidates, rigExec::SchemaAttrText::bone2dTargetCandidates))
    ((angleControl, rigExec::SchemaAttrText::bone2dAngleControl))
    ((posControl, rigExec::SchemaAttrText::bone2dPosControl))
    ((scaleControl, rigExec::SchemaAttrText::bone2dScaleControl)));
TF_DEFINE_PRIVATE_TOKENS(_bone2dDigestSettings,
    ((angleLimits, rigExec::SchemaAttrText::bone2dAngleLimits))
    ((minAngle, rigExec::SchemaAttrText::bone2dMinAngle))
    ((maxAngle, rigExec::SchemaAttrText::bone2dMaxAngle))
    ((independentAngle, rigExec::SchemaAttrText::bone2dIndependentAngle))
    ((scalingMode, rigExec::SchemaAttrText::bone2dScalingMode))
    ((squashFactor, rigExec::SchemaAttrText::bone2dSquashFactor))
    ((ignoredByIk, rigExec::SchemaAttrText::bone2dIgnoredByIk))
    ((maxStretch, rigExec::SchemaAttrText::bone2dMaxStretch))
    ((angleControlFactor, rigExec::SchemaAttrText::bone2dAngleControlFactor))
    ((posControlFactorX, rigExec::SchemaAttrText::bone2dPosControlFactorX))
    ((posControlFactorY, rigExec::SchemaAttrText::bone2dPosControlFactorY))
    ((scaleControlFactor, rigExec::SchemaAttrText::bone2dScaleControlFactor)));
TF_DEFINE_PRIVATE_TOKENS(_bone2dDigestRests,
    ((tx, rigExec::SchemaAttrText::restTx))
    ((ty, rigExec::SchemaAttrText::restTy))
    ((tz, rigExec::SchemaAttrText::restTz))
    ((rx, rigExec::SchemaAttrText::restRx))
    ((ry, rigExec::SchemaAttrText::restRy))
    ((rz, rigExec::SchemaAttrText::restRz))
    ((space, rigExec::SchemaAttrText::restSpace)));
TF_DEFINE_PRIVATE_TOKENS(_bone2dDigestMisc,
    ((bone2dApi, rigExec::SchemaTypeName::RigExecBone2dAPI))
    ((jointGroups, rigExec::SchemaAttrText::rigExecJointGroups))
    ((groupApi, rigExec::SchemaTypeName::RigExecJointGroupAPI))
    ((includes, rigExec::CollectionMemberText::includes))
    ((excludes, rigExec::CollectionMemberText::excludes))
    ((expansionRule, rigExec::CollectionMemberText::expansionRule))
    ((membershipExpression, rigExec::CollectionMemberText::membershipExpression))
    ((enabled, rigExec::SchemaAttrText::rigExecEnabled))
    ((joint, rigExec::SchemaTypeName::RigExecJoint))
    ((startFramePolicy, rigExec::SchemaAttrText::rigExecStartFramePolicy)));

namespace rigExec {

TF_DEFINE_PRIVATE_TOKENS(
    _tokens,
    ((rigExecReadPhase, RigExecReadPhaseMetadataName))
    ((rigExecInputElement, RigExecInputElementMetadataName))
    ((rigExecJoint, SchemaTypeName::RigExecJoint))
    ((rigExecControl, SchemaTypeName::RigExecControl))
    ((rigExecPoseInterpolator, SchemaTypeName::RigExecPoseInterpolator))
    ((rigExecSpaceSwitch, SchemaTypeName::RigExecSpaceSwitch))
    ((rigExecAutoClavicle, SchemaTypeName::RigExecAutoClavicle))
    ((rigExecFkChain, SchemaTypeName::RigExecFkChain))
    ((rigExecTwistDistribution, SchemaTypeName::RigExecTwistDistribution))
    ((rigExecRibbon, SchemaTypeName::RigExecRibbon))
    ((rigExecBlendPointFrames, SchemaTypeName::RigExecBlendPointFrames))
    ((rigExecSplineIk, SchemaTypeName::RigExecSplineIk))
    ((parentSpace, SchemaAttrText::parentSpace))
    ((parentDefaultSpace, SchemaAttrText::parentDefaultSpace))
    ((defaultSpace, SchemaAttrText::defaultSpace))
    (points)
    (normals)
    (extent)
    (widths)
    ((primvarsNormals, "primvars:normals"))
    ((primvarsNormalsIndices, "primvars:normals:indices"))
    (faceVertexCounts)
    (faceVertexIndices)
    ((rigExecActivation, SchemaAttrText::rigExecActivation))
    ((rigExecActiveSpaceAttribute, SchemaAttrText::rigExecActiveSpaceAttribute))
    ((rigExecAimAxis, SchemaAttrText::rigExecAimAxis))
    ((rigExecAimTarget, SchemaAttrText::rigExecAimTarget))
    ((rigExecAmountAttribute, SchemaAttrText::rigExecAmountAttribute))
    ((rigExecAnchor, SchemaAttrText::rigExecAnchor))
    ((rigExecBaseWeight, SchemaAttrText::rigExecBaseWeight))
    ((rigExecBindCoordinates, SchemaAttrText::rigExecBindCoordinates))
    ((rigExecBlendInputs, SchemaAttrText::rigExecBlendInputs))
    ((rigExecBlendShape, SchemaAttrText::rigExecBlendShape))
    ((rigExecCage, SchemaAttrText::rigExecCage))
    ((rigExecCombineMode, SchemaAttrText::rigExecCombineMode))
    ((rigExecControls, SchemaAttrText::rigExecControls))
    ((rigExecCount, SchemaAttrText::rigExecCount))
    ((rigExecCurve, SchemaAttrText::rigExecCurve))
    ((rigExecDeltaSpace, SchemaAttrText::rigExecDeltaSpace))
    ((rigExecDriver, SchemaAttrText::rigExecDriver))
    ((rigExecDriverAttributes, SchemaAttrText::rigExecDriverAttributes))
    ((rigExecDriverBaseTransformSpaces, SchemaAttrText::rigExecDriverBaseTransformSpaces))
    ((rigExecDriverBaseTransforms, SchemaAttrText::rigExecDriverBaseTransforms))
    ((rigExecDriverCurve, SchemaAttrText::rigExecDriverCurve))
    ((rigExecDriverFrames, SchemaAttrText::rigExecDriverFrames))
    ((rigExecDriverTransformSpaces, SchemaAttrText::rigExecDriverTransformSpaces))
    ((rigExecDriverTransforms, SchemaAttrText::rigExecDriverTransforms))
    ((rigExecEffector, SchemaAttrText::rigExecEffector))
    ((rigExecEndJoint, SchemaAttrText::rigExecEndJoint))
    ((rigExecEvaluationMode, SchemaAttrText::rigExecEvaluationMode))
    ((rigExecFalloffProfile, SchemaAttrText::rigExecFalloffProfile))
    ((rigExecFirstJoint, SchemaAttrText::rigExecFirstJoint))
    ((rigExecFkControls, SchemaAttrText::rigExecFkControls))
    ((rigExecIkBlendAttribute, SchemaAttrText::rigExecIkBlendAttribute))
    ((rigExecIkTarget, SchemaAttrText::rigExecIkTarget))
    ((rigExecIndices, SchemaAttrText::rigExecIndices))
    ((rigExecInfluences, SchemaAttrText::rigExecInfluences))
    ((rigExecInputA, SchemaAttrText::rigExecInputA))
    ((rigExecInputB, SchemaAttrText::rigExecInputB))
    ((rigExecInputWeights, SchemaAttrText::rigExecInputWeights))
    ((rigExecJointElements, SchemaAttrText::rigExecJointElements))
    ((rigExecJoints, SchemaAttrText::rigExecJoints))
    ((rigExecMeshes, SchemaAttrText::rigExecMeshes))
    ((rigExecMode, SchemaAttrText::rigExecMode))
    ((rigExecMoves, SchemaAttrText::rigExecMoves))
    ((rigExecOperation, SchemaAttrText::rigExecOperation))
    ((rigExecOrientationMode, SchemaAttrText::rigExecOrientationMode))
    ((rigExecPath, SchemaAttrText::rigExecPath))
    ((rigExecPathComponent, SchemaAttrText::rigExecPathComponent))
    ((rigExecPathMeasure, SchemaAttrText::rigExecPathMeasure))
    ((rigExecPivot, SchemaAttrText::rigExecPivot))
    ((rigExecPlaneAxis, SchemaAttrText::rigExecPlaneAxis))
    ((rigExecPlaneBounds, SchemaAttrText::rigExecPlaneBounds))
    ((rigExecPointFrame, SchemaAttrText::rigExecPointFrame))
    ((rigExecPoleControl, SchemaAttrText::rigExecPoleControl))
    ((rigExecPoleVectorMode, SchemaAttrText::rigExecPoleVectorMode))
    ((rigExecPoleVectorObjects, SchemaAttrText::rigExecPoleVectorObjects))
    ((rigExecPoseInputs, SchemaAttrText::rigExecPoseInputs))
    ((rigExecRangePolicy, SchemaAttrText::rigExecRangePolicy))
    ((rigExecReferenceTransform, SchemaAttrText::rigExecReferenceTransform))
    ((rigExecReferenceTransformSpace, SchemaAttrText::rigExecReferenceTransformSpace))
    ((rigExecRepresentation, SchemaAttrText::rigExecRepresentation))
    ((rigExecRotationOrder, SchemaAttrText::rigExecRotationOrder))
    ((rigExecSampleCount, SchemaAttrText::rigExecSampleCount))
    ((rigExecSampleSource, SchemaAttrText::rigExecSampleSource))
    ((rigExecSamples, SchemaAttrText::rigExecSamples))
    ((rigExecSkinningMethod, SchemaAttrText::rigExecSkinningMethod))
    ((rigExecSolverMode, SchemaAttrText::rigExecSolverMode))
    ((rigExecSources, SchemaAttrText::rigExecSources))
    ((rigExecSpace, SchemaAttrText::rigExecSpace))
    ((rigExecStartFramePolicy, SchemaAttrText::rigExecStartFramePolicy))
    ((rigExecSurface, SchemaAttrText::rigExecSurface))
    ((rigExecTarget, SchemaAttrText::rigExecTarget))
    ((rigExecTargetPoints, SchemaAttrText::rigExecTargetPoints))
    ((rigExecTransform, SchemaAttrText::rigExecTransform))
    ((rigExecTransformSpace, SchemaAttrText::rigExecTransformSpace))
    ((rigExecUpPolicy, SchemaAttrText::rigExecUpPolicy))
    ((rigExecValues, SchemaAttrText::rigExecValues))
    ((rigExecVolumeWeights, SchemaAttrText::rigExecVolumeWeights))
    ((inputsBendWeights, SchemaAttrText::inputsBendWeights))
    ((rigExecWeightObject, SchemaAttrText::rigExecWeightObject))
    ((rigExecWeightTarget, SchemaAttrText::rigExecWeightTarget))
    ((rigExecWorldUpObject, SchemaAttrText::rigExecWorldUpObject))
    ((rigExecWorldUpType, SchemaAttrText::rigExecWorldUpType))
);

TF_DEFINE_PRIVATE_TOKENS(
    _scalarTokens,
    ((inputsEnabled, SchemaAttrText::inputsEnabled))
    ((inputsAffectTranslationX, SchemaAttrText::inputsAffectTranslationX))
    ((inputsAffectTranslationY, SchemaAttrText::inputsAffectTranslationY))
    ((inputsAffectTranslationZ, SchemaAttrText::inputsAffectTranslationZ))
    ((inputsAffectRotationX, SchemaAttrText::inputsAffectRotationX))
    ((inputsAffectRotationY, SchemaAttrText::inputsAffectRotationY))
    ((inputsAffectRotationZ, SchemaAttrText::inputsAffectRotationZ))
    ((inputsAffectScaleX, SchemaAttrText::inputsAffectScaleX))
    ((inputsAffectScaleY, SchemaAttrText::inputsAffectScaleY))
    ((inputsAffectScaleZ, SchemaAttrText::inputsAffectScaleZ))
    ((inputsSourceWeights, SchemaAttrText::inputsSourceWeights))
    ((inputsGain, SchemaAttrText::inputsGain))
    ((rigExecAllowNegativeWeights, SchemaAttrText::rigExecAllowNegativeWeights))
    ((rigExecAutomaticRadius, SchemaAttrText::rigExecAutomaticRadius))
    ((rigExecBasis, SchemaAttrText::rigExecBasis))
    ((rigExecBiases, SchemaAttrText::rigExecBiases))
    ((rigExecBlendShear, SchemaAttrText::rigExecBlendShear))
    ((rigExecClampOutput, SchemaAttrText::rigExecClampOutput))
    ((rigExecDistanceMethod, SchemaAttrText::rigExecDistanceMethod))
    ((rigExecEnableRotation, SchemaAttrText::rigExecEnableRotation))
    ((rigExecEnableTranslation, SchemaAttrText::rigExecEnableTranslation))
    ((rigExecIkValue, SchemaAttrText::rigExecIkValue))
    ((rigExecInputMean, SchemaAttrText::rigExecInputMean))
    ((rigExecInputScale, SchemaAttrText::rigExecInputScale))
    ((rigExecKernel, SchemaAttrText::rigExecKernel))
    ((rigExecLayerActivations, SchemaAttrText::rigExecLayerActivations))
    ((rigExecLayerAlphas, SchemaAttrText::rigExecLayerAlphas))
    ((rigExecLayerSizes, SchemaAttrText::rigExecLayerSizes))
    ((rigExecNormalize, SchemaAttrText::rigExecNormalize))
    ((rigExecNormalizeMethod, SchemaAttrText::rigExecNormalizeMethod))
    ((rigExecOutputDefaults, SchemaAttrText::rigExecOutputDefaults))
    ((rigExecPoseFalloffs, SchemaAttrText::rigExecPoseFalloffs))
    ((rigExecPoseGains, SchemaAttrText::rigExecPoseGains))
    ((rigExecPoseRotations, SchemaAttrText::rigExecPoseRotations))
    ((rigExecPoseType, SchemaAttrText::rigExecPoseType))
    ((rigExecPrimvarName, SchemaAttrText::rigExecPrimvarName))
    ((rigExecRadius, SchemaAttrText::rigExecRadius))
    ((rigExecRegularization, SchemaAttrText::rigExecRegularization))
    ((rigExecRotation, SchemaAttrText::rigExecRotation))
    ((rigExecRotationFilters, SchemaAttrText::rigExecRotationFilters))
    ((rigExecRotationRadius, SchemaAttrText::rigExecRotationRadius))
    ((rigExecRotations, SchemaAttrText::rigExecRotations))
    ((rigExecRowCut, SchemaAttrText::rigExecRowCut))
    ((rigExecRowFrom, SchemaAttrText::rigExecRowFrom))
    ((rigExecRowInputs, SchemaAttrText::rigExecRowInputs))
    ((rigExecRowSlope, SchemaAttrText::rigExecRowSlope))
    ((rigExecRowTo, SchemaAttrText::rigExecRowTo))
    ((rigExecScale, SchemaAttrText::rigExecScale))
    ((rigExecSolver, SchemaAttrText::rigExecSolver))
    ((rigExecSpaceLabels, SchemaAttrText::rigExecSpaceLabels))
    ((rigExecTranslation, SchemaAttrText::rigExecTranslation))
    ((rigExecTranslationRadius, SchemaAttrText::rigExecTranslationRadius))
    ((rigExecTwistAxis, SchemaAttrText::rigExecTwistAxis))
    ((rigExecWeightThreshold, SchemaAttrText::rigExecWeightThreshold))
    ((rigExecWeights, SchemaAttrText::rigExecWeights))
    ((rigExecWorldUpRotationOnly, SchemaAttrText::rigExecWorldUpRotationOnly))
);

using namespace evaluatorDetail;

namespace {

// Every path the structure digest writes is spelled through one of these
// (see pathText.h).
using _PathText = RigExecPathText;

template <size_t N>
std::array<TfToken, N>
_FieldTokens(const char *const (&names)[N])
{
    std::array<TfToken, N> tokens;
    for (size_t i = 0; i < N; ++i) {
        tokens[i] = TfToken(names[i], TfToken::Immortal);
    }
    return tokens;
}

const auto _kDigestMoverInputTokens = _FieldTokens(kDigestMoverInputs);
const auto _kDigestWeightObjectFieldTokens =
    _FieldTokens(kDigestWeightObjectFields);
const auto _kDigestBlendInputFieldTokens =
    _FieldTokens(kDigestBlendInputFields);

const std::string _kRootChainToken;

// The Solvers digest's prefetch (see _ComputeStructureDigest) runs on more
// than one lane only with at least this many prims to read, and gives every
// lane at least this many. One prim is a few tens of microseconds of reads,
// so below the floor the fork and join cost more than the reads they spread.
constexpr size_t _kDigestPrefetchParallelMin = 16;

constexpr size_t _kDigestPrefetchPerLane = 4;

// Its width beside compile (_DigestBesideCompile). DiscoverValidate on the
// compiling thread stays flat up to 4 lanes and slows with the whole pool,
// and the prefetch itself stops scaling near 4: USD reads beside compile's
// own share something that serializes them.
constexpr size_t _kDigestPrefetchLanesBesideCompile = 4;

// RIGEXEC_VERIFY_DIGEST_MEMO=1: every join also recomputes the Solvers
// segment with its read memo off and fails fatally unless the two texts are
// equal.
const bool _kVerifyDigestMemo =
    TfGetenvBool("RIGEXEC_VERIFY_DIGEST_MEMO", false);

// The index of the first byte at which two digest texts differ.
static size_t
_FirstDigestDifference(const std::string &a, const std::string &b)
{
    size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) {
        ++at;
    }
    return at;
}

} // namespace

namespace evaluatorDetail {

// RIGEXEC_VERIFY_DIGEST_SPLIT=1: every join of the three digest segments
// also computes the whole digest serially and fails fatally unless the two
// texts are equal.
const bool _kVerifyDigestSplit =
    TfGetenvBool("RIGEXEC_VERIFY_DIGEST_SPLIT", false);

bool
_DigestSplitVerifyRequested()
{
    return _kVerifyDigestSplit;
}

} // namespace evaluatorDetail

std::string
RigExecRigEvaluator::_ComputeStructureDigest(unsigned segments,
                                             _DigestFootprint *footprint) const
{
    // Compiled rig identity: canonical mover paths, schema
    // types, targets, mover execution ordinals, and the structural dependency
    // wiring each operation declares — relationship identities, read
    // phases, weight-descriptor shape, and blend membership/activations.
    // Structural edits change it; numeric values and
    // shape-preserving enables do not.
    // Returned as TEXT, of only the segments \p segments selects, so the
    // three can be computed on three tasks and hashed once at the join
    // (_JoinStructureDigest). Everything a segment appends is local to this
    // call -- the string, the weight-object visiting set (empty again after
    // every top-level walk), the solver closure caches, the profile region
    // -- so a segment emits the same bytes whether it runs alone or beside
    // the other two in one call.
    std::string digest;
    // Every path this call writes is spelled through here (see _PathText).
    _PathText pathText;
    const TfToken &phaseField = _tokens->rigExecReadPhase;

    const bool profileDigest = _profiler.IsEnabled();
    uint64_t digestRegionStart = profileDigest ? RigExecProfiler::NowUs() : 0;
    auto stampDigestRegion = [&](const char *name) {
        if (!profileDigest) {
            return;
        }
        const uint64_t now = RigExecProfiler::NowUs();
        _profiler.Record(name, "compile", digestRegionStart, now);
        digestRegionStart = now;
    };

    // THE FOOTPRINT: the prims outside the rig this call reads, which is
    // what the notice gate asks an edit about (_NoticeIsDigestSuspect).
    // Recorded where a walk REACHES a prim -- a relationship or connection
    // target, missing or not, and the ancestors a chain walks -- rather than
    // at every read of it: everything read afterwards is read off a prim
    // already recorded. Prims in the rig are not recorded, because every
    // notice there is suspect anyway.
    const SdfPath &rigPath = _rigPath;
    const auto noteRead = [footprint, &rigPath](const SdfPath &path) {
        if (!footprint || path.IsEmpty()) {
            return;
        }
        SdfPath prim = path.GetPrimPath();
        if (!prim.IsAbsoluteRootPath() && !prim.HasPrefix(rigPath)) {
            footprint->read.insert(std::move(prim));
        }
    };
    const auto noteAncestor = [footprint, &rigPath](const SdfPath &prim) {
        if (footprint && !prim.IsEmpty() && !prim.IsAbsoluteRootPath() &&
            !prim.HasPrefix(rigPath)) {
            footprint->ancestors.insert(prim);
        }
    };
    // An attribute whose value or sample count the digest writes, by path,
    // whether or not it exists (_NoticeIsDigestValueNeutral).
    const auto noteValue = [footprint](const SdfPath &path) {
        if (footprint && path.IsPropertyPath()) {
            footprint->certain.valueReads.insert(path);
        }
    };
    const auto noteValueNamed = [&noteValue](const UsdPrim &prim,
                                             const TfToken &name) {
        if (prim) {
            noteValue(prim.GetPath().AppendProperty(name));
        }
    };
    // An attribute a connection walk writes the type and sample count of.
    const auto noteSamples = [footprint](const SdfPath &path,
                                         const TfToken &type) {
        if (footprint && path.IsPropertyPath()) {
            footprint->certain.sampleCountReads.insert_or_assign(path, type);
        }
    };
    // THE CERTAIN FOOTPRINT: what this call wrote that an edit can be seen
    // to change without recomputing it (_EditIsCertainlyStructural). A
    // relationship is recorded wherever its targets are written, with the
    // targets as composed, and stays "sorted" only while every place that
    // wrote it sorted them; a prim is recorded where its path is written
    // because of its type.
    // Only relationships that exist. The digest also writes an empty list
    // for each one a prim's type could carry and does not -- most of the
    // mover segment's names, on any one mover -- and recording those too
    // would add cost to the Movers task for no answer. A relationship
    // authored for the first time is left to the digest.
    const auto noteTargets = [footprint](
                                 const UsdPrim &prim, const TfToken &name,
                                 const SdfPathVector &targets, bool sorted) {
        if (!footprint || !prim) {
            return;
        }
        const auto [entry, inserted] = footprint->certain.targets.try_emplace(
            _CertainFootprint::PropertyKey{prim.GetPath(), name});
        if (inserted) {
            entry->second.targets = targets;
        }
        entry->second.sorted = entry->second.sorted && sorted;
    };
    const auto notePrim = [footprint, &rigPath](const SdfPath &path,
                                                const TfToken &type) {
        if (footprint && path != rigPath && path.HasPrefix(rigPath)) {
            footprint->certain.prims.emplace(path, type);
        }
    };

    auto appendRelTargets = [this, &digest, &noteRead, &noteTargets,
                             &pathText](const UsdPrim &prim,
                                        const TfToken &nameToken, bool sorted) {
        SdfPathVector targets;
        if (UsdRelationship rel = prim.GetRelationship(nameToken)) {
            rel.GetTargets(&targets);
            noteTargets(prim, nameToken, targets, sorted);
        }
        for (const SdfPath &target : targets) {
            noteRead(target);
        }
        if (sorted) {
            std::sort(targets.begin(), targets.end());
        }
        digest += nameToken.GetString();
        digest += '=';
        for (const SdfPath &t : targets) {
            digest += pathText(t);
            digest += ',';
        }
        digest += '|';
        return targets;
    };
    // A read phase decides WHICH revision of an input a mover consumes, which
    // is compiled wiring, not a value -- so editing one has to recompile
    // exactly the way retargeting the relationship does. Authored on the
    // property, so it is hashed alongside that property's targets rather than
    // as another prim-level token.
    auto appendPhase = [&digest, &phaseField](const UsdPrim &prim,
                                              const TfToken &name) {
        std::string authored;
        if (const UsdRelationship rel = prim.GetRelationship(name)) {
            rel.GetMetadata(phaseField, &authored);
        } else if (const UsdAttribute a = prim.GetAttribute(name)) {
            a.GetMetadata(phaseField, &authored);
        }
        digest += name.GetString();
        digest += "@phase=";
        digest += authored;
        digest += '|';
    };
    auto appendToken = [&digest, &noteValueNamed](const UsdPrim &prim,
                                                  const TfToken &name) {
        noteValueNamed(prim, name);
        TfToken value;
        if (UsdAttribute a = prim.GetAttribute(name)) {
            a.Get(&value);
            digest += name.GetString();
            digest += "#samples=";
            digest += std::to_string(a.GetNumTimeSamples());
            digest += '|';
        }
        digest += name.GetString();
        digest += '=';
        digest += value.GetString();
        digest += '|';
    };
    // Any scalar attribute as text. VtValue's stream operator rather than a
    // type switch: what the digest needs is that two different authored
    // values produce two different strings, not that the string is pretty.
    auto appendScalar = [&digest, &noteValueNamed](const UsdPrim &prim,
                                                   const TfToken &name) {
        noteValueNamed(prim, name);
        digest += name.GetString();
        digest += '=';
        VtValue value;
        if (const UsdAttribute a = prim.GetAttribute(name)) {
            a.Get(&value);
        }
        digest += TfStringify(value);
        digest += '|';
    };
    auto appendAttributeBinding = [this, &digest, &noteRead, &noteSamples,
                                   &pathText, &appendRelTargets,
                                   &phaseField](const UsdPrim &prim,
                                                const TfToken &name) {
        const UsdAttribute attr = prim.GetAttribute(name);
        if (!attr && prim) {
            noteSamples(prim.GetPath().AppendProperty(name), TfToken());
        }
        digest += name.GetString();
        digest += "@sources=";
        std::set<SdfPath> visiting;
        std::function<void(const UsdAttribute &)> append =
            [&](const UsdAttribute &a) {
                if (!a || !visiting.insert(a.GetPath()).second) {
                    if (a) {
                        digest += "cycle:";
                        digest += pathText(a.GetPath());
                    } else {
                        digest += "missing";
                    }
                    digest += ',';
                    return;
                }
                digest += pathText(a.GetPath());
                // Its type and sample count are written below.
                noteSamples(a.GetPath(), a.GetTypeName().GetAsToken());
                const auto frameInputs = appendRelTargets(
                    a.GetPrim(), _tokens->rigExecPoseInputs, false);
                for (const SdfPath &input : frameInputs)
                    noteRead(input);
                digest += ":" + a.GetTypeName().GetAsToken().GetString() +
                          ":samples:" + std::to_string(a.GetNumTimeSamples()) +
                          "->";
                const SdfPathVector sources = _AuthoredConnections(a);
                for (const SdfPath &source : sources) {
                    noteRead(source);
                    const UsdAttribute sourceAttr =
                        _stage->GetAttributeAtPath(source);
                    if (!sourceAttr) {
                        noteSamples(source, TfToken());
                        digest += "missing:";
                        digest += pathText(source);
                        digest += ',';
                    } else {
                        append(sourceAttr);
                    }
                }
                visiting.erase(a.GetPath());
            };
        append(attr);
        // The read phase a connected input declares selects which revision
        // of a property chain its connection reads, which Compile resolves.
        // An unconnected input has nothing to choose, so it is not read.
        if (attr && attr.HasAuthoredConnections()) {
            std::string phase;
            attr.GetMetadata(phaseField, &phase);
            digest += "@phase=";
            digest += phase;
        }
        digest += '|';
    };
    auto appendFrameBindingIdentity = [this, &digest, &noteRead, &noteTargets,
                                       &pathText](const UsdPrim &prim,
                                                  const TfToken &nameToken) {
        SdfPathVector targets;
        if (const UsdRelationship rel = prim.GetRelationship(nameToken)) {
            rel.GetTargets(&targets);
            noteTargets(prim, nameToken, targets, false);
        }
        digest += nameToken.GetString();
        digest += "@bindings=";
        for (const SdfPath &target : targets) {
            noteRead(target);
            const UsdPrim provider =
                _stage->GetPrimAtPath(target.GetPrimPath());
            const TfToken type = provider ? provider.GetTypeName() : TfToken();
            digest += pathText(target);
            digest += ':';
            digest += type.GetString();
            digest += ':';
            if (type == _tokens->rigExecControl ||
                type == _tokens->rigExecJoint) {
                digest += "frameTap";
            } else if (provider && UsdGeomXformable(provider)) {
                digest += "nativeXform";
            } else {
                digest += "invalid";
            }
            digest += ',';
        }
        digest += '|';
    };

    // Weight-object descriptor shape is compiled rig identity:
    // target, representation, policy, and canonical sparse support.
    // Recursive, because a combine's field shape is its inputs' shapes:
    // an edit inside a composed input has to recompile the combine that
    // folds it, or the baked falloff tables replay stale.
    // Cycle-TRACKED rather than depth-limited. A depth cap terminates,
    // but it terminates by silently dropping everything below it, so a
    // legitimately deep composition stops contributing to the compiled rig
    // identity and edits down there stop triggering a recompile. Marking
    // the path being walked costs the same and is exact; a genuine cycle
    // is caught and reported by the compile-time walk instead.
    std::set<SdfPath> digestVisiting;
    std::function<void(const SdfPath &)> appendWeightObject = [&](const SdfPath &
                                                                      weightPath) {
        noteRead(weightPath);
        const UsdPrim w = _stage->GetPrimAtPath(weightPath);
        if (!w || !digestVisiting.insert(weightPath).second) {
            return;
        }
        struct Pop {
            std::set<SdfPath> &s;
            const SdfPath &p;
            ~Pop()
            {
                s.erase(p);
            }
        } pop{digestVisiting, weightPath};
        digest += w.GetTypeName().GetString();
        digest += '|';
        appendRelTargets(w, _tokens->rigExecWeightTarget, true);
        appendRelTargets(w, _tokens->rigExecBaseWeight, true);
        appendToken(w, _tokens->rigExecRepresentation);
        appendToken(w, _tokens->rigExecRangePolicy);
        appendToken(w, _tokens->rigExecOperation);
        VtIntArray indices;
        noteValueNamed(w, _tokens->rigExecIndices);
        noteValueNamed(w, _tokens->rigExecValues);
        if (UsdAttribute a = w.GetAttribute(_tokens->rigExecIndices)) {
            a.Get(&indices);
        }
        std::vector<int> support(indices.begin(), indices.end());
        std::sort(support.begin(), support.end());
        for (int i : support) {
            digest += std::to_string(i);
            digest += ',';
        }
        digest += '|';
        VtFloatArray values;
        if (UsdAttribute a = w.GetAttribute(_tokens->rigExecValues)) {
            a.Get(&values);
        }
        digest += "rigExec:values#size=" + std::to_string(values.size()) + '|';

        // Attribute connection identity is compiled Exec wiring. A rewire
        // must rebuild the prepared request even when the two sources happen
        // to carry the same value at the current time. Static fields include
        // these markers too so adding an illegal source re-enters Compile and
        // is rejected instead of replaying the old request.
        for (const TfToken &field : _kDigestWeightObjectFieldTokens) {
            appendAttributeBinding(w, field);
        }

        // Volumetric extension. Only STRUCTURAL properties belong here:
        // the shape family, which axis it measures, where it samples,
        // and the baked remap. inputs:falloffMin/Max, invert, strength,
        // scaleX/Y/Z and extentU/V are absent: per-frame exec values are not
        // hashed. rigExec:planeBounds IS here
        // because it selects which field function runs, exactly as
        // rigExec:planeAxis selects which coordinate it measures.
        appendToken(w, _tokens->rigExecFalloffProfile);
        appendPhase(w, _tokens->rigExecWeightTarget);
        appendToken(w, _tokens->rigExecPlaneAxis);
        appendToken(w, _tokens->rigExecPlaneBounds);
        appendToken(w, _tokens->rigExecCombineMode);
        const SdfPathVector curveTargets =
            appendRelTargets(w, _tokens->rigExecCurve, true);
        // A CurveWeight's relationship alone is not the complete structural
        // binding: the target must still resolve to a point3f[] attribute.
        // Hash that resolution so removing/retyping the source, or repairing
        // it in place without changing the relationship path, re-enters
        // Compile validation.
        for (const SdfPath &target : curveTargets) {
            const SdfPath pointsPath =
                target.IsPropertyPath()
                    ? target
                    : target.AppendProperty(_tokens->points);
            const UsdAttribute points = _stage->GetAttributeAtPath(pointsPath);
            digest += "rigExec:curveSource=";
            digest += pathText(pointsPath);
            digest += ':';
            digest += points ? points.GetTypeName().GetAsToken().GetString()
                             : std::string("missing");
            digest += '|';
        }
        appendRelTargets(w, _tokens->rigExecSampleSource, true);
        // The falloff curve is structural: it is resampled to a table
        // once per rig compilation, so an edit to it has to begin a new one.
        // What gets hashed is the BAKED TABLE, not the knots. Hashing
        // knot times and values misses everything else that changes the
        // curve's shape -- interpolation mode, tangent slopes and widths,
        // dual values, extrapolation, loops -- so flipping a knot from
        // curve to held left the digest unchanged, the compiled rig unrebuilt,
        // and exec replaying a stale LUT while the CPU oracle rebaked the
        // live spline. Hashing the table is exact by construction: it is
        // precisely the bytes exec consumes, so anything that changes
        // them recompiles and nothing that does not, does.
        // This also folds in rigExec:falloffProfile, which is why that
        // token is not hashed separately.
        if (_IsVolumeWeightType(w.GetTypeName())) {
            noteValueNamed(w, _falloffCurveAttr);
            const std::vector<float> lut = _BakeFalloffLut(w);
            digest += "lut=";
            digest.append(reinterpret_cast<const char *>(lut.data()),
                          lut.size() * sizeof(float));
            digest += '|';
        }

        // Composition order is semantic for subtract and overlay, so the
        // input list is hashed UNSORTED -- unlike every other
        // relationship here, whose permutation is explicitly not.
        const TfToken &kInputWeights = _tokens->rigExecInputWeights;
        SdfPathVector inputs;
        if (UsdRelationship rel = w.GetRelationship(kInputWeights)) {
            rel.GetTargets(&inputs);
            noteTargets(w, kInputWeights, inputs, false);
        }
        digest += "rigExec:inputWeights=";
        for (const SdfPath &t : inputs) {
            noteRead(t);
            digest += pathText(t);
            digest += ',';
        }
        digest += '|';
        for (const SdfPath &t : inputs) {
            appendWeightObject(t);
        }
        // A dynamic weight's base is composed the same way.
        SdfPathVector bases;
        if (UsdRelationship rel =
                w.GetRelationship(_tokens->rigExecBaseWeight)) {
            rel.GetTargets(&bases);
        }
        for (const SdfPath &t : bases) {
            appendWeightObject(t);
        }
    };

    if (segments & _DigestOutputSets) {
        // Rig output set. Discovered rather than authored, so the digest hashes the
        // discovered paths -- adding, removing, or renaming a joint prim changes
        // the compiled rig.
        const TfToken &kJointType = _tokens->rigExecJoint;
        const TfToken &kControlType = _tokens->rigExecControl;
        const TfToken &kInterpolatorType = _tokens->rigExecPoseInterpolator;
        for (const SdfPath &jointPath :
             _DiscoverJointOutputs(_stage, _rigPath)) {
            notePrim(jointPath, kJointType);
            digest += pathText(jointPath);
            digest += ',';
        }
        digest += '|';

        // The discovered control set, for the same reason: it decides which
        // computePointFrame taps the compiled rig's prepared request carries. A control
        // that no solver reads is otherwise invisible to this digest -- adding
        // one purely to draw a guide would leave the compiled tap set behind and
        // the guide would never appear.
        for (const SdfPath &controlPath : _DiscoverControls(_stage, _rigPath)) {
            notePrim(controlPath, kControlType);
            digest += pathText(controlPath);
            digest += ',';
        }
        digest += '|';

        // Standalone volume guides carry placement taps and baked falloff state
        // even when no mover consumes their field. Their discovered paths and
        // structural properties therefore belong to the compiled rig just as standalone
        // controls do; otherwise adding or repairing one would replay a tap set
        // that can never publish it.
        for (const SdfPath &volumePath :
             _DiscoverVolumeWeights(_stage, _rigPath)) {
            if (footprint) {
                notePrim(volumePath,
                         _stage->GetPrimAtPath(volumePath).GetTypeName());
            }
            digest += pathText(volumePath);
            digest += '|';
            appendWeightObject(volumePath);
        }
        digest += '|';

        // Pose interpolators. The RBF solve is a compile-time CONSTANT -- the
        // inverted matrix of every pose's kernel value at every other pose -- so
        // everything that constant is a function of is compiled rig identity: the
        // driver, every pose's rotation, translation, type and radii, the kernel,
        // the twist axis, the regularization and which channels are enabled.
        // Numeric though most of those are, an edit to one has to reach a solve
        // that has already happened, and nothing else in this digest hashes an
        // interpolator.
        // inputs:enabled on a POSE is hashed and inputs:enabled on the
        // INTERPOLATOR is not, which is the same distinction the schema draws: a
        // disabled pose is left out of the solve entirely (leaving it in would
        // keep it in every other pose's matrix row, so switching one off would
        // quietly change all the others), while a disabled interpolator just
        // publishes zeros and needs no recompile to do it.
        for (const SdfPath &interpolatorPath :
             _DiscoverPoseInterpolators(_stage, _rigPath)) {
            const UsdPrim interpolator =
                _stage->GetPrimAtPath(interpolatorPath);
            notePrim(interpolatorPath, interpolator ? interpolator.GetTypeName()
                                                    : kInterpolatorType);
            digest += pathText(interpolatorPath);
            digest += '|';
            appendRelTargets(interpolator, _tokens->rigExecDriver, false);
            appendRelTargets(interpolator, _tokens->rigExecDriverAttributes,
                             false);
            for (const TfToken &name :
                 {_scalarTokens->rigExecKernel,
                  _scalarTokens->rigExecTwistAxis,
                  _scalarTokens->rigExecRegularization,
                  _scalarTokens->rigExecNormalize,
                  _scalarTokens->rigExecEnableRotation,
                  _scalarTokens->rigExecEnableTranslation,
                  _scalarTokens->rigExecAllowNegativeWeights,
                  _scalarTokens->rigExecSolver,
                  _scalarTokens->rigExecDistanceMethod,
                  _scalarTokens->rigExecNormalizeMethod,
                  _scalarTokens->rigExecAutomaticRadius,
                  _scalarTokens->rigExecRadius,
                  _scalarTokens->rigExecWeightThreshold,
                  _scalarTokens->rigExecLayerSizes,
                  _scalarTokens->rigExecLayerActivations,
                  _scalarTokens->rigExecLayerAlphas,
                  _scalarTokens->rigExecWeights,
                  _scalarTokens->rigExecBiases,
                  _scalarTokens->rigExecInputMean,
                  _scalarTokens->rigExecInputScale,
                  _scalarTokens->rigExecOutputDefaults}) {
                appendScalar(interpolator, name);
            }
            appendRelTargets(interpolator, _tokens->rigExecMeshes, false);
            for (const UsdPrim &pose : interpolator.GetChildren()) {
                digest += pose.GetName().GetString();
                digest += '=';
                // An ML mover's outputs are its children of that type.
                digest += pose.GetTypeName().GetString();
                digest += '/';
                for (const TfToken &name :
                     {_scalarTokens->rigExecPoseType,
                      _scalarTokens->rigExecRotation,
                      _scalarTokens->rigExecTranslation,
                      _scalarTokens->rigExecRotationRadius,
                      _scalarTokens->rigExecTranslationRadius,
                      _scalarTokens->rigExecRotations,
                      _scalarTokens->rigExecScale,
                      _scalarTokens->rigExecRowInputs,
                      _scalarTokens->rigExecRowFrom,
                      _scalarTokens->rigExecRowTo,
                      _scalarTokens->rigExecRowSlope,
                      _scalarTokens->rigExecRowCut,
                      _scalarTokens->rigExecPrimvarName,
                      // An animated map's clamp: a flip
                      // changes the compiled table.
                      _scalarTokens->rigExecClampOutput,
                      _scalarTokens->inputsEnabled}) {
                    appendScalar(pose, name);
                }
                digest += ';';
            }
            digest += '|';
        }
        digest += '|';

        // Space switches. Everything the compile resolves once is compiled rig
        // identity: which prim is switched, the ordered source list, the labels
        // parallel to it, where the active index is read from, and the masks --
        // all of which decide the shape of the taps and the dependency order
        // between switches. inputs:activeSpace is per-frame; not hashed.
        for (const UsdPrim &prim :
             UsdPrimRange(_stage->GetPrimAtPath(_rigPath))) {
            if (prim.GetTypeName() != _tokens->rigExecSpaceSwitch)
                continue;
            digest += pathText(prim.GetPath());
            digest += '|';
            appendRelTargets(prim, _tokens->rigExecTarget, false);
            appendRelTargets(prim, _tokens->rigExecSources, false);
            appendRelTargets(prim, _tokens->rigExecActiveSpaceAttribute, false);
            // The space decides a tap pair and the dependency order between
            // switches, so it is compiled rig identity like the sources it joins.
            appendRelTargets(prim, _tokens->rigExecSpace, false);
            for (const TfToken &name : {_scalarTokens->rigExecSpaceLabels,
                                        _scalarTokens->rigExecRotationFilters,
                                        _scalarTokens->rigExecTwistAxis,
                                        _scalarTokens->inputsAffectTranslationX,
                                        _scalarTokens->inputsAffectTranslationY,
                                        _scalarTokens->inputsAffectTranslationZ,
                                        _scalarTokens->inputsAffectRotationX,
                                        _scalarTokens->inputsAffectRotationY,
                                        _scalarTokens->inputsAffectRotationZ,
                                        _scalarTokens->inputsAffectScaleX,
                                        _scalarTokens->inputsAffectScaleY,
                                        _scalarTokens->inputsAffectScaleZ,
                                        _scalarTokens->inputsSourceWeights}) {
                appendScalar(prim, name);
            }
            digest += '|';
        }
        digest += '|';
        // RigExecAutoClavicle: its prims and constants decide taps and solved
        // pose tables. The blend and amount PROPERTIES it reads are per-frame
        // channels and stay out, as a switch's active index does.
        for (const UsdPrim &prim :
             UsdPrimRange(_stage->GetPrimAtPath(_rigPath))) {
            if (prim.GetTypeName() != _tokens->rigExecAutoClavicle)
                continue;
            digest += pathText(prim.GetPath());
            digest += '|';
            for (const TfToken &rel :
                 {_tokens->rigExecTarget, _tokens->rigExecPivot,
                  _tokens->rigExecAnchor, _tokens->rigExecFkControls,
                  _tokens->rigExecIkTarget, _tokens->rigExecPoleControl,
                  _tokens->rigExecIkBlendAttribute,
                  _tokens->rigExecAmountAttribute}) {
                appendRelTargets(prim, rel, false);
            }
            for (const TfToken &name :
                 {_scalarTokens->rigExecIkValue, _scalarTokens->inputsGain,
                  _scalarTokens->rigExecBasis,
                  _scalarTokens->rigExecPoseRotations,
                  _scalarTokens->rigExecPoseFalloffs,
                  _scalarTokens->rigExecPoseGains, _scalarTokens->rigExecKernel,
                  _scalarTokens->rigExecRegularization}) {
                appendScalar(prim, name);
            }
            digest += '|';
        }
        digest += '|';

        // Read phases on connections: every connected operator input, the set
        // Compile resolves (_ForEachConnectedInput). Its record is a function of
        // its type, its authored phase (absent, or the text), and the
        // single-source walk up to the first property-chain target -- the
        // chain targets themselves are the movers segment's -- so the walk is
        // written to its end, hop by hop with each hop's type, and editing a
        // phase or rewiring any hop recompiles the rig.
        _ForEachConnectedInput(
            _stage->GetPrimAtPath(_rigPath),
            [&](const UsdAttribute &input) {
                digest += pathText(input.GetPath());
                digest += ':';
                digest += input.GetTypeName().GetAsToken().GetString();
                VtValue element;
                if (input.GetMetadata(_tokens->rigExecInputElement, &element)) {
                    digest += "@element=";
                    digest += TfStringify(element);
                }
                if (input.HasAuthoredMetadata(phaseField)) {
                    VtValue phase;
                    input.GetMetadata(phaseField, &phase);
                    digest += "@phase=";
                    digest += TfStringify(phase);
                }
                SdfPathVector walked{input.GetPath()};
                SdfPathVector sources = _AuthoredConnections(input);
                for (;;) {
                    digest += "->";
                    for (const SdfPath &source : sources) {
                        noteRead(source);
                        digest += pathText(source);
                        digest += ',';
                    }
                    if (sources.size() != 1 ||
                        std::find(walked.begin(), walked.end(), sources[0]) !=
                            walked.end()) {
                        break;
                    }
                    const UsdAttribute next =
                        _stage->GetAttributeAtPath(sources[0]);
                    if (!next) {
                        digest += "missing";
                        break;
                    }
                    digest += ':';
                    digest += next.GetTypeName().GetAsToken().GetString();
                    walked.push_back(sources[0]);
                    sources = _AuthoredConnections(next);
                }
                digest += '|';
            },
            [&noteRead](const SdfPath &prim) { noteRead(prim); });
        digest += '|';

        stampDigestRegion("Digest.OutputSets");
        stampDigestRegion("Digest.OutputSets");
    }
    // Solver->joint wiring is compiled rig identity (view-free extraction): each
    // solver's ORDERED rigExec:joints list decides which joint
    // self-extracts which aggregate element, so adding, removing, or
    // reordering joints changes what compile's
    // DiscoverValidate.SolverJointBinding block synthesizes. Order is
    // semantic (position = element index), so this list is never sorted.
    // The block a prim contributes is a pure function of (prim, composed
    // stage) -- it reads connections and namespace-frame providers and
    // nothing else -- and the stage cannot change underneath a const digest
    // computation, so memoizing it for the duration of THIS digest emits
    // exactly the bytes the uncached walk emits.
    // Uncached, this emission runs once per ancestor, per relationship
    // target, per relationship, per aggregate solver, and each run re-walks
    // the same pose-input closure: O(n^2) in solver count. One digest is
    // computed on every evaluate that follows any stage edit, so the memo
    // keeps it to one closure per prim.
    // The caches are function-local: nothing survives the call, so a stage
    // edit between two digests is still seen. The digest must not rely on
    // incremental invalidation.
    std::unordered_map<SdfPath, std::string, SdfPath::Hash> solverInputTokens;
    // One attribute can sit in many blocks (every joint's parent:space chain
    // republishes its ancestors' attributes), so resolve each path's
    // "path:type->sources|" text once too.
    std::unordered_map<SdfPath, std::string, SdfPath::Hash> connectionText;
    // Each provider's transitive pose-input closure, as one token, shared by
    // every closure that reaches it.
    std::unordered_map<SdfPath, std::string, SdfPath::Hash>
        providerClosureTokens;
    struct _DigestHop {
        std::vector<SdfPath> own;  // this prim's input seeds, sorted
        std::set<SdfPath> depends; // prims this one reads
        std::set<SdfPath> sources; // exact sources, including missing ones
        /// Set by the prefetch below and nowhere else: the attributeText of
        /// every path in \c own, concatenated in \c own's order, and whether
        /// any of them has a connection source.
        bool prefetched = false;
        bool anyConnected = false;
        std::string ownText;
    };
    std::unordered_map<SdfPath, _DigestHop, SdfPath::Hash> digestHops;
    // THE READ MEMO: what this segment knows about one attribute path.
    // Every attribute the walks below touch is read for the same three
    // facts -- whether it exists, its type name, its authored connection
    // sources -- and most are read by three walks: hopFor lists them,
    // attributeText writes them out, and a prim's own connection-input
    // closure follows them. Each fact is a pure function of the composed
    // stage, so the first read of a path answers every later one. hopFor
    // fills the memo from the attributes GetAttributes hands it, which is
    // where nearly every path is first seen; a path first reached through a
    // connection (a source on another prim, or a missing one) is read with
    // GetAttributeAtPath on first use. Function-local for the same reason as
    // the caches above.
    // _DigestUnmemoizedReads turns the memo off -- every read goes back to
    // the stage -- which is what
    // RIGEXEC_VERIFY_DIGEST_MEMO compares this segment's bytes against.
    struct _DigestAttribute {
        bool exists = false;
        TfToken typeName;
        SdfPathVector sources;
        /// A connected attribute's declared read phase, which selects the
        /// revision of a property chain its connection reads.
        std::string phase;
    };
    const bool memoizeReads = !(segments & _DigestUnmemoizedReads);
    std::unordered_map<SdfPath, _DigestAttribute, SdfPath::Hash>
        digestAttributes;
    // The three facts of one attribute, and the text an attribute is written
    // out as. One definition of each, shared by the walk and by the prefetch
    // below, so the two cannot spell an attribute differently.
    const auto readOf = [&phaseField](const UsdAttribute &attribute) {
        _DigestAttribute read;
        read.exists = static_cast<bool>(attribute);
        if (read.exists) {
            read.typeName = attribute.GetTypeName().GetAsToken();
        }
        read.sources = _AuthoredConnections(attribute);
        if (!read.sources.empty()) {
            attribute.GetMetadata(phaseField, &read.phase);
        }
        return read;
    };
    const auto entryOf = [](_PathText &text, const SdfPath &path,
                            const _DigestAttribute &attribute) {
        std::string entry = text(path);
        entry += ':';
        entry += attribute.exists ? attribute.typeName.GetString()
                                  : std::string("missing");
        entry += "->";
        for (const SdfPath &source : attribute.sources) {
            entry += text(source);
            entry += ',';
        }
        if (!attribute.phase.empty()) {
            entry += "@phase=";
            entry += attribute.phase;
        }
        entry += '|';
        return entry;
    };
    // THE PREFETCH: one hop's worth of reads for each prim of the rig and
    // each of its ancestors, made in parallel before the walk starts and
    // adopted by hopFor the first time the walk asks for that prim. See the
    // prefetch itself, above the solver loop.
    struct _DigestPrefetched {
        _DigestHop hop;
        /// Parallel to hop.own.
        std::vector<_DigestAttribute> reads;
        std::vector<std::string> texts;
        bool isProvider = false;
        SdfPath frameParent;
    };
    std::vector<_DigestPrefetched> prefetched;
    std::unordered_map<SdfPath, size_t, SdfPath::Hash> prefetchedIndex;
    const auto rememberAttribute =
        [memoizeReads, &digestAttributes, footprint,
         &readOf](SdfPath path,
                  const UsdAttribute &attribute) -> const _DigestAttribute & {
        if (memoizeReads) {
            const auto found = digestAttributes.find(path);
            if (found != digestAttributes.end()) {
                return found->second;
            }
        }
        _DigestAttribute read = readOf(attribute);
        // Every attribute read here is written out with its sources, so a
        // connected one goes into the certain footprint as it stands.
        if (footprint) {
            footprint->certain.closureAttributes.insert_or_assign(
                path, read.typeName);
            if (!read.sources.empty()) {
                footprint->certain.closureConnections.insert_or_assign(
                    path, read.sources);
            }
        }
        return digestAttributes
            .insert_or_assign(std::move(path), std::move(read))
            .first->second;
    };
    const auto readAttribute =
        [this, memoizeReads, &digestAttributes,
         &rememberAttribute](const SdfPath &path) -> const _DigestAttribute & {
        if (memoizeReads) {
            const auto found = digestAttributes.find(path);
            if (found != digestAttributes.end()) {
                return found->second;
            }
        }
        return rememberAttribute(path, _stage->GetAttributeAtPath(path));
    };
    const auto appendSolverInputConnections = [this, &digest,
                                               &solverInputTokens,
                                               &connectionText,
                                               &providerClosureTokens,
                                               &digestHops, memoizeReads,
                                               &rememberAttribute,
                                               &readAttribute, footprint,
                                               &noteRead, &noteAncestor,
                                               &pathText, &entryOf, &prefetched,
                                               &prefetchedIndex,
                                               &digestAttributes](
                                                  const UsdPrim &prim) {
        const SdfPath primPath = prim ? prim.GetPath() : SdfPath();
        const auto cached = solverInputTokens.find(primPath);
        if (cached != solverInputTokens.end()) {
            digest += cached->second;
            return;
        }
        // THE TRANSITIVE POSE-INPUT CLOSURE, AS A MERKLE TOKEN.
        // Flattening a prim's whole provider closure into one set of
        // attribute paths and hashing their text is CUBIC on a nested chain:
        // a prim at depth d reads d providers, so its block is O(d) entries
        // of O(d)-long paths, and no two prims' sets can share work.
        // Instead each provider's closure is a token computed once: the text of
        // its OWN attributes plus the tokens of the providers it reads, in
        // path order. A provider is shared by every closure that reaches
        // it, so the work is linear in providers. Identity is at least as
        // strong as the flattened set: any change to any input, type or
        // connection anywhere in a closure changes that provider's token
        // and therefore every token that folds it in -- and it also
        // distinguishes WHICH provider an attribute arrived through.
        // Iterative post-order, not recursion: closures run hundreds deep.
        // A cycle cannot be closed over, so the edge that closes one
        // contributes a marker naming the path instead; Compile reports the
        // cycle itself, and the marker still makes introducing or removing
        // one change the digest.
        const auto attributeText =
            [&connectionText, &readAttribute, &pathText,
             &entryOf](const SdfPath &path) -> const std::string & {
            auto text = connectionText.find(path);
            if (text == connectionText.end()) {
                text = connectionText
                           .emplace(path, entryOf(pathText, path,
                                                  readAttribute(path)))
                           .first;
            }
            return text->second;
        };
        // ONE HOP of a prim's pose inputs: its own input seeds, and the
        // prims those attributes lead to. The same rules as
        // _CollectPoseInputInfo -- connections, parent:space to the
        // namespace frame provider, the default-space fallback -- but it
        // stops at the first foreign prim instead of following it, because
        // that prim's own token already covers everything past it.
        // _CollectPoseInputInfo follows the default-space fallback to the
        // root, so a prim at depth d returns ~13 attributes per ancestor in
        // a std::set whose SdfPath comparisons also walk depth. Built for
        // every prim, that stayed super-quadratic after the token work
        // above (10.4 s of 11 at 400 joints). The pose schedule still uses
        // it, unchanged; only the digest reads this instead.
        const auto hopFor =
            [&digestHops, &rememberAttribute, footprint, &noteRead,
             &noteAncestor, &prefetched, &prefetchedIndex, &digestAttributes,
             &connectionText](const UsdPrim &provider) -> const _DigestHop & {
            const SdfPath key = provider.GetPath();
            auto found = digestHops.find(key);
            if (found != digestHops.end()) {
                return found->second;
            }
            _DigestHop hop;
            if (footprint) {
                footprint->certain.closurePrims.insert(key);
            }
            bool isProvider = false;
            SdfPath frameParent;
            const auto ready = prefetchedIndex.find(key);
            if (ready != prefetchedIndex.end()) {
                // Adopted rather than read: the facts and texts the branch
                // below and attributeText would have made, already made. A
                // path the walk reached earlier through a connection keeps
                // the entry it has, which is the same one; a path it had not
                // goes into the certain footprint here, as rememberAttribute
                // would have put it there on its first read.
                _DigestPrefetched &made = prefetched[ready->second];
                for (size_t i = 0; i < made.hop.own.size(); ++i) {
                    const SdfPath &path = made.hop.own[i];
                    const auto [read, inserted] = digestAttributes.try_emplace(
                        path, std::move(made.reads[i]));
                    if (inserted && footprint &&
                        !read->second.sources.empty()) {
                        footprint->certain.closureConnections.insert_or_assign(
                            path, read->second.sources);
                    }
                    connectionText.try_emplace(path, std::move(made.texts[i]));
                }
                hop = std::move(made.hop);
                isProvider = made.isProvider;
                frameParent = made.frameParent;
            } else {
                const TfToken type = provider.GetTypeName();
                isProvider = _IsFrameProviderType(type);
                if (isProvider) {
                    if (const UsdPrim above =
                            _NamespaceFrameProvider(provider)) {
                        frameParent = above.GetPath();
                    }
                }
                for (const UsdAttribute &attribute : provider.GetAttributes()) {
                    if (!_IsPoseInputSeed(attribute))
                        continue;
                    hop.own.push_back(attribute.GetPath());
                    const _DigestAttribute &read =
                        rememberAttribute(hop.own.back(), attribute);
                    for (const SdfPath &source : read.sources) {
                        hop.sources.insert(source);
                        if (source.GetPrimPath() != key) {
                            hop.depends.insert(source.GetPrimPath());
                        }
                    }
                    if (!isProvider || frameParent.IsEmpty()) {
                        continue;
                    }
                    // The fallback rules that leave this prim: each of them
                    // reads the namespace frame provider, whose token
                    // carries its own continuation of the chain.
                    const TfToken &name = attribute.GetName();
                    if (name == _tokens->parentSpace ||
                        name == _tokens->parentDefaultSpace ||
                        name == _tokens->defaultSpace) {
                        hop.depends.insert(frameParent);
                    }
                }
                std::sort(hop.own.begin(), hop.own.end());
            }
            // Footprint: every prim this hop leads to, and the ancestors the
            // namespace frame search walked through to find the provider it
            // falls back to (all of them, to the root, when it found none).
            if (footprint) {
                for (const SdfPath &input : hop.depends) {
                    noteRead(input);
                }
                if (isProvider) {
                    for (SdfPath above = key.GetParentPath();
                         !above.IsEmpty() && above != frameParent &&
                         !above.IsAbsoluteRootPath();
                         above = above.GetParentPath()) {
                        noteAncestor(above);
                    }
                }
            }
            if (footprint) {
                for (const SdfPath &path : hop.own) {
                    const auto read = digestAttributes.find(path);
                    footprint->certain.closureAttributes.insert_or_assign(
                        path,
                        read != digestAttributes.end() && read->second.exists
                            ? read->second.typeName
                            : TfToken());
                }
            }
            return digestHops.emplace(key, std::move(hop)).first->second;
        };
        const auto tokenOf = [](const std::string &kind,
                                const std::string &text) {
            return kind + "#" + std::to_string(std::hash<std::string>{}(text)) +
                   ":" + std::to_string(text.size()) + "|";
        };

        std::string providerToken;
        if (prim) {
            // 1 = on the walk, 2 = token ready (in providerClosureTokens).
            std::unordered_map<SdfPath, int, SdfPath::Hash> state;
            std::vector<std::pair<SdfPath, bool>> walk{{prim.GetPath(), false}};
            while (!walk.empty()) {
                const auto [path, expanded] = walk.back();
                walk.pop_back();
                if (providerClosureTokens.count(path)) {
                    continue;
                }
                const UsdPrim provider = _stage->GetPrimAtPath(path);
                if (!provider) {
                    providerClosureTokens.emplace(
                        path, "missingProvider:" + pathText(path) + "|");
                    continue;
                }
                const _DigestHop &hop = hopFor(provider);
                // Own input seeds, the sources they name, and providers one
                // hop away; a non-seed or missing source still hashes presence.
                const std::set<SdfPath> &depends = hop.depends;
                if (!expanded) {
                    if (state[path] == 1) {
                        continue; // already scheduled on this walk
                    }
                    state[path] = 1;
                    walk.push_back({path, true});
                    for (const SdfPath &input : depends) {
                        if (!providerClosureTokens.count(input) &&
                            state[input] != 1) {
                            walk.push_back({input, false});
                        }
                    }
                    continue;
                }
                // std::sets: already in path order and unique, which is
                // what makes the token independent of the order anything
                // was discovered in.
                std::string text = pathText(path);
                text += '{';
                if (hop.prefetched) {
                    // The same entries attributeText hands back for these
                    // paths, concatenated in the same order, once.
                    text += hop.ownText;
                } else {
                    for (const SdfPath &attribute : hop.own) {
                        text += attributeText(attribute);
                    }
                }
                // An explicitly named source is structural even when it is
                // not an own seed of its provider, or does not exist yet.
                for (const SdfPath &source : hop.sources) {
                    text += attributeText(source);
                }
                for (const SdfPath &input : depends) {
                    const auto ready = providerClosureTokens.find(input);
                    if (ready != providerClosureTokens.end()) {
                        text += ready->second;
                    } else {
                        // Still on the walk: this edge closes a cycle.
                        text += "cycle@";
                        text += pathText(input);
                        text += '|';
                    }
                }
                text += '}';
                state[path] = 2;
                providerClosureTokens.emplace(path, tokenOf("provider", text));
            }
            providerToken = providerClosureTokens[prim.GetPath()];
        }

        // The prim's own authored connection inputs sit beside its provider
        // closure. The same
        // iterative closure as _CollectAttributeConnectionInputs -- the
        // prim's input seeds, then every source reached from one,
        // missing sources and cycles included -- but read through the memo,
        // which by now already holds the prim's own attributes (the walk
        // above ran hopFor on it) and most of what they connect to. The
        // solver cache reads the stage directly.
        std::string block;
        std::set<SdfPath> connectionInputs;
        const _DigestHop *ownHop =
            prim && memoizeReads ? &hopFor(prim) : nullptr;
        if (ownHop && ownHop->prefetched && !ownHop->anyConnected) {
            // No attribute of the prim has a source, so the closure below
            // would be exactly its own attributes, in the order the set
            // keeps them -- which is the order hop.own is sorted in, and so
            // the order its concatenated text is already in.
            block = ownHop->ownText;
        } else if (prim) {
            std::vector<SdfPath> pending;
            if (memoizeReads) {
                pending = hopFor(prim).own;
            } else {
                for (const UsdAttribute &attribute : prim.GetAttributes()) {
                    if (!_IsPoseInputSeed(attribute))
                        continue;
                    pending.push_back(attribute.GetPath());
                }
            }
            while (!pending.empty()) {
                const SdfPath path = pending.back();
                pending.pop_back();
                if (!connectionInputs.insert(path).second) {
                    continue;
                }
                const SdfPathVector &sources = readAttribute(path).sources;
                for (const SdfPath &source : sources) {
                    noteRead(source);
                }
                pending.insert(pending.end(), sources.begin(), sources.end());
            }
        }
        for (const SdfPath &path : connectionInputs) {
            block += attributeText(path);
        }
        block += providerToken;
        // What lands in the digest is a TOKEN for this prim's closure, not
        // the closure text. The same prim's block is emitted once per
        // ancestor per target per relationship per solver, so appending the
        // text leaves the digest STRING quadratic in rig size even with the
        // walking cached away -- tens of MB of std::string concatenation per
        // evaluate. The digest as a whole is already collapsed to one size_t
        // by std::hash<std::string> on the way out, so folding a fixed-size
        // hash of the block in here keeps the same kind of identity:
        // different closures give different tokens, and the surrounding
        // structure (which prim, which relationship, which ancestor) stays in
        // plain text around it. The length goes in beside the hash, so two
        // blocks have to collide in both to be confused.
        std::string token = "closure#" +
                            std::to_string(std::hash<std::string>{}(block)) +
                            ":" + std::to_string(block.size()) + "|";
        digest += token;
        solverInputTokens.emplace(primPath, std::move(token));
    };
    // THE ANCESTOR CHAIN OF A RELATIONSHIP TARGET, AS ONE TOKEN PER PATH.
    // Every aggregate-solver target contributes its whole ancestor chain --
    // each ancestor's path, type and input closure -- because a rewire
    // anywhere above a joint changes the frame it resolves against. Emitted
    // inline -- per target, walk every ancestor and append its full path
    // string -- a nested chain costs N targets x N ancestors x a path N
    // components long: cubic in chain depth.
    // Siblings share every ancestor above them, and a chain's joints share
    // all of theirs, so each path's chain is computed once and folds in its
    // parent's token. The identity is the same kind the closure tokens above
    // already use: a hash of the exact text plus its length, so any change
    // to any ancestor's path, type or closure still changes every token
    // below it. Function-local for the same reason as the caches above.
    // Iterative, not recursive: a chain can be hundreds of joints deep.
    std::unordered_map<SdfPath, std::string, SdfPath::Hash> ancestorChainTokens;
    const auto ancestorChainToken =
        [this, &digest, &ancestorChainTokens, &appendSolverInputConnections,
         &noteAncestor,
         &pathText](const SdfPath &start) -> const std::string & {
        // Walk up to the first path already known (or the root), noting the
        // ones that are not; then build them top-down so each finds its
        // parent's token ready.
        std::vector<SdfPath> missing;
        for (SdfPath path = start;
             !path.IsEmpty() && path != SdfPath::AbsoluteRootPath();
             path = path.GetParentPath()) {
            if (ancestorChainTokens.count(path)) {
                break;
            }
            missing.push_back(path);
        }
        for (auto it = missing.rbegin(); it != missing.rend(); ++it) {
            const SdfPath &path = *it;
            noteAncestor(path);
            const UsdPrim ancestor = _stage->GetPrimAtPath(path);
            std::string block = pathText(path);
            block += ':';
            block += ancestor ? ancestor.GetTypeName().GetString()
                              : std::string("missing");
            block += ',';
            // The input closure's token, captured rather than appended: the
            // helper writes into the digest, and here it belongs inside this
            // path's block instead.
            const size_t mark = digest.size();
            appendSolverInputConnections(ancestor);
            block.append(digest, mark, std::string::npos);
            digest.resize(mark);
            const SdfPath parent = path.GetParentPath();
            const auto above = ancestorChainTokens.find(parent);
            if (above != ancestorChainTokens.end()) {
                block += above->second;
            }
            ancestorChainTokens.emplace(
                path, "chain#" +
                          std::to_string(std::hash<std::string>{}(block)) +
                          ":" + std::to_string(block.size()) + "|");
        }
        const auto found = ancestorChainTokens.find(start);
        return found != ancestorChainTokens.end() ? found->second
                                                  : _kRootChainToken;
    };
    const UsdPrim rig = (segments & _DigestSolvers)
                            ? _stage->GetPrimAtPath(_rigPath)
                            : UsdPrim();
    // THE PREFETCH, which is how this segment is split. The walk below stays
    // one serial walk, and must: a cycle marker names the prim the walk was
    // on when it closed the cycle, so the bytes depend on its order. What it
    // spends its time on is not ordered, though. Most of the segment is one
    // hop's worth of reads per prim -- its attributes, their type names and
    // connection sources, its namespace frame provider -- and the text those
    // attributes are written out as, and every piece of that is a pure
    // function of one prim and the composed stage.
    // So it is all made here, up front, in parallel, for exactly the prims
    // the walk will ask hopFor about. The walk runs a pose-input closure from
    // every aggregate solver and from every ancestor of every target of one
    // of its relationships (ancestorChainToken), and a closure goes wherever
    // a hop's depends lead. So the prefetch seeds with those, then follows
    // depends a level at a time: each level is read in parallel, and what
    // its hops depend on and nobody has read yet is the next level. A prim
    // the walk never reaches is never read -- which matters on a rig like
    // the biped, whose walk reaches 227 of its 611 prims. Each result sits in
    // its own slot until hopFor adopts it, in walk order; a path that names
    // no prim is left to the walk, which writes it as a missing provider.
    // Off with the read memo: the unmemoized walk exists to check the memo
    // against, and a prefetch is a memo.
    if (rig && memoizeReads) {
        // Recorded by hand, nested inside the Digest.Solvers region: this
        // is a const method, and the scope macro wants a mutable profiler.
        const uint64_t prefetchStart =
            profileDigest ? RigExecProfiler::NowUs() : 0;
        std::vector<UsdPrim> prims;
        std::vector<UsdPrim> level;
        const auto enqueue = [&prefetchedIndex, &prims,
                              &level](const UsdPrim &prim) {
            if (prim &&
                prefetchedIndex
                    .emplace(prim.GetPath(), prims.size() + level.size())
                    .second) {
                level.push_back(prim);
            }
        };
        // The seeds, in the walk's own traversal: the same predicate, the
        // same relationships, the same composed targets.
        for (const UsdPrim &solver : UsdPrimRange(rig)) {
            if (!_IsAggregateSolverType(solver.GetTypeName())) {
                continue;
            }
            enqueue(solver);
            for (const UsdRelationship &rel : solver.GetRelationships()) {
                SdfPathVector targets;
                rel.GetTargets(&targets);
                for (const SdfPath &target : targets) {
                    for (SdfPath path = target.GetPrimPath();
                         !path.IsEmpty() && !path.IsAbsoluteRootPath();
                         path = path.GetParentPath()) {
                        if (!prefetchedIndex.count(path)) {
                            enqueue(_stage->GetPrimAtPath(path));
                        }
                    }
                }
            }
        }
        const auto prefetch = [&prims, &prefetched, &readOf, &entryOf](
                                  size_t begin, size_t lane, size_t lanes) {
            // A memo per lane: _PathText is never shared between threads.
            _PathText laneText;
            std::vector<std::pair<SdfPath, _DigestAttribute>> reads;
            for (size_t i = begin + lane; i < prims.size(); i += lanes) {
                const UsdPrim &provider = prims[i];
                const SdfPath &key = provider.GetPath();
                _DigestPrefetched &made = prefetched[i];
                const TfToken type = provider.GetTypeName();
                made.isProvider = _IsFrameProviderType(type);
                if (made.isProvider) {
                    if (const UsdPrim above =
                            _NamespaceFrameProvider(provider)) {
                        made.frameParent = above.GetPath();
                    }
                }
                reads.clear();
                for (const UsdAttribute &attribute : provider.GetAttributes()) {
                    if (!_IsPoseInputSeed(attribute))
                        continue;
                    _DigestAttribute read = readOf(attribute);
                    for (const SdfPath &source : read.sources) {
                        made.hop.sources.insert(source);
                        if (source.GetPrimPath() != key) {
                            made.hop.depends.insert(source.GetPrimPath());
                        }
                    }
                    if (made.isProvider && !made.frameParent.IsEmpty()) {
                        const TfToken &name = attribute.GetName();
                        if (name == _tokens->parentSpace ||
                            name == _tokens->parentDefaultSpace ||
                            name == _tokens->defaultSpace) {
                            made.hop.depends.insert(made.frameParent);
                        }
                    }
                    reads.emplace_back(attribute.GetPath(), std::move(read));
                }
                std::sort(reads.begin(), reads.end(),
                          [](const auto &a, const auto &b) {
                              return a.first < b.first;
                          });
                made.hop.own.reserve(reads.size());
                made.reads.reserve(reads.size());
                made.texts.reserve(reads.size());
                for (auto &[path, read] : reads) {
                    std::string entry = entryOf(laneText, path, read);
                    made.hop.ownText += entry;
                    made.hop.anyConnected =
                        made.hop.anyConnected || !read.sources.empty();
                    made.hop.own.push_back(path);
                    made.reads.push_back(std::move(read));
                    made.texts.push_back(std::move(entry));
                }
                made.hop.prefetched = true;
            }
        };
        // How wide. Beside compile, a few lanes: compile's own thread is
        // reading the same prims at the same time, and USD reads slow each
        // other down -- the whole pool shortens the prefetch but slows
        // DiscoverValidate on the compiling thread, which is on compile's
        // critical path where the digest is not. Alone, as the settle path runs it, it is the whole
        // wait, so the whole pool. Strided rather than blocked, because the
        // heavy prims (joints and controls, with their dozens of attributes)
        // sit together in the traversal.
        const size_t widest = !RigExecParallelEvaluationEnabled() ? 1
                              : (segments & _DigestBesideCompile)
                                  ? _kDigestPrefetchLanesBesideCompile
                                  : WorkGetConcurrencyLimit();
        while (!level.empty()) {
            const size_t begin = prims.size();
            prims.insert(prims.end(), level.begin(), level.end());
            level.clear();
            prefetched.resize(prims.size());
            const size_t count = prims.size() - begin;
            const size_t lanes =
                count < _kDigestPrefetchParallelMin
                    ? 1
                    : std::max<size_t>(
                          1, std::min(widest, count / _kDigestPrefetchPerLane));
            if (lanes > 1) {
                WorkDispatcher dispatcher;
                for (size_t lane = 1; lane < lanes; ++lane) {
                    dispatcher.Run([&prefetch, begin, lane, lanes]() {
                        prefetch(begin, lane, lanes);
                    });
                }
                prefetch(begin, 0, lanes);
                dispatcher.Wait();
            } else {
                prefetch(begin, 0, 1);
            }
            // The next level: whatever this one depends on that nothing has
            // read yet, in the order its hops name them.
            for (size_t i = begin; i < prims.size(); ++i) {
                for (const SdfPath &input : prefetched[i].hop.depends) {
                    if (!prefetchedIndex.count(input)) {
                        enqueue(_stage->GetPrimAtPath(input));
                    }
                }
            }
        }
        if (profileDigest) {
            _profiler.Record("Digest.Solvers.Prefetch", "compile",
                             prefetchStart, RigExecProfiler::NowUs());
        }
    }
    if (rig) {
        // Recursive over the composed rig subtree (not GetChildren):
        // solvers live wherever the author put them, so every scope's
        // wiring must contribute to compiled rig identity
        // (consistent with _DiscoverMovers and compile's
        // DiscoverValidate.SolverJointBinding block).
        // Visit order is evaluation semantics, not only identity:
        // the solver stack ordinal is the reverse of exactly this composed
        // pre-order, so two solvers writing one joint commit in the order
        // this loop visits them, reversed. Each segment leads with the
        // solver's full path, so a sibling reorder (or a layer-strength
        // change that composes a different order) changes the concatenation
        // and starts a new compiled rig -- which is the only reason a reordered
        // stack cannot keep a stale schedule. Visit order is semantic: never
        // sort or key by path.
        const TfToken &kJointsRel = _tokens->rigExecJoints;
        const TfToken &kJointElements = _tokens->rigExecJointElements;
        const TfToken &kCount = _tokens->rigExecCount;
        const TfToken &kWeights = _scalarTokens->rigExecWeights;
        const TfToken &kSampleCount = _tokens->rigExecSampleCount;
        const TfToken &kVolumeWeights = _tokens->rigExecVolumeWeights;
        const TfToken &kBendWeights = _tokens->inputsBendWeights;
        for (const UsdPrim &solver : UsdPrimRange(rig)) {
            SdfPathVector joints;
            if (const UsdRelationship rel =
                    solver.GetRelationship(kJointsRel)) {
                rel.GetTargets(&joints);
            }
            // The joint discovery of the OutputSets segment reads these same
            // targets, so they are its footprint too.
            for (const SdfPath &joint : joints) {
                noteRead(joint);
            }
            // Emit for joint-bearing prims (their bindings) AND for every
            // aggregate solver even without joints: its cardinality feeds
            // Phase A element checks, possibly indirectly through a Blend
            // input, so a cardinality edit must begin a new compiled rig.
            const bool isAggregate =
                _IsAggregateSolverType(solver.GetTypeName());
            if (joints.empty() && !isAggregate) {
                continue;
            }
            if (isAggregate) {
                notePrim(solver.GetPath(), solver.GetTypeName());
            }
            if (!joints.empty()) {
                noteTargets(solver, kJointsRel, joints, false);
            }
            digest += pathText(solver.GetPath());
            digest += '|';
            digest += solver.GetTypeName().GetString();
            digest += '|';
            // The compiled solver DAG depends on input wiring as well as
            // output bindings. A Twist endpoint or IK control rewire must
            // replace the schedule even when cardinality is unchanged.
            if (isAggregate) {
                appendSolverInputConnections(solver);
                for (const UsdRelationship &rel : solver.GetRelationships()) {
                    const TfToken &name = rel.GetName();
                    const SdfPathVector targets =
                        appendRelTargets(solver, name, false);
                    appendFrameBindingIdentity(solver, name);
                    // A read phase on a solver input orders it against the
                    // constraints above it, so it is schedule identity.
                    appendPhase(solver, name);
                    for (const SdfPath &target : targets) {
                        digest += ancestorChainToken(target.GetPrimPath());
                    }
                }
            }
            for (const SdfPath &j : joints) {
                digest += pathText(j);
                digest += ',';
            }
            // Element remap is structural: it changes which frame each
            // joint self-extracts. Parallel to joints, so not sorted.
            digest += '|';
            const UsdAttribute jeAttr = solver.GetAttribute(kJointElements);
            noteValueNamed(solver, kJointElements);
            VtIntArray jointElements;
            if (jeAttr) {
                jeAttr.Get(&jointElements);
            }
            for (int e : jointElements) {
                digest += std::to_string(e);
                digest += ',';
            }
            if (footprint) {
                footprint->certain.jointElements.insert_or_assign(
                    solver.GetPath(),
                    _CertainFootprint::JointElements{
                        jointElements,
                        jeAttr ? jeAttr.GetNumTimeSamples() : 0});
            }
            // jointElements is a static input; record its time-sample count
            // so adding a sample post-compile re-runs Compile()'s rejection
            // rather than silently keeping the captured default.
            digest +=
                "s" + std::to_string(jeAttr ? jeAttr.GetNumTimeSamples() : 0);
            // Cardinality-determining inputs: an edit that changes how many
            // frames the solver produces must recompile so Phase A
            // re-validates every element binding. Value-only
            // edits that don't change frame count stay value-only.
            digest += "|card=";
            const TfToken stype = solver.GetTypeName();
            // Value hashes are in-process only.
            const auto appendValueNamed = [&](const UsdPrim &prim,
                                              const TfToken &name) {
                noteValueNamed(prim, name);
                VtValue value;
                const UsdAttribute a = prim.GetAttribute(name);
                if (a) {
                    a.Get(&value);
                }
                digest.append(name.GetText(), name.size());
                digest += '=';
                digest += std::to_string(value.GetHash());
                digest += '|';
                return a;
            };
            const auto appendSamples = [&](const UsdAttribute &a) {
                digest += a ? std::to_string(a.GetNumTimeSamples()) +
                                  (a.HasSpline() ? "s" : "")
                            : "-";
                digest += ',';
            };
            // Joint groups: order, API, membership and enabled flags
            // compile; the active member is a per-frame read.
            const auto appendJointGroups = [&]() {
                const std::vector<SdfPath> groupPaths = appendRelTargets(
                    solver, _bone2dDigestMisc->jointGroups, false);
                for (const SdfPath &groupPath : groupPaths) {
                    const UsdPrim group = _stage->GetPrimAtPath(groupPath);
                    if (!group) {
                        continue;
                    }
                    bool hasGroupApi = false;
                    for (const TfToken &api : group.GetAppliedSchemas()) {
                        hasGroupApi =
                            hasGroupApi || api == _bone2dDigestMisc->groupApi;
                    }
                    digest += hasGroupApi ? "api|" : "noapi|";
                    digest += group.IsActive() ? "active|" : "inactive|";
                    appendRelTargets(group, _bone2dDigestMisc->includes, false);
                    appendRelTargets(group, _bone2dDigestMisc->excludes, true);
                    appendSamples(appendValueNamed(
                        group, _bone2dDigestMisc->expansionRule));
                    appendSamples(appendValueNamed(
                        group, _bone2dDigestMisc->membershipExpression));
                    appendSamples(
                        appendValueNamed(group, _bone2dDigestMisc->enabled));
                }
            };
            if (stype == _tokens->rigExecFkChain) {
                appendRelTargets(solver, _tokens->rigExecControls, false);
                // The start-frame inference switch. Flipping it changes
                // which provider the compile derives; the rule's other
                // inputs (authored targets, joints, their ancestor
                // chains) are hashed by the relationship loop above.
                appendToken(solver, _tokens->rigExecStartFramePolicy);
                appendJointGroups();
            } else if (stype == _tokens->rigExecTwistDistribution) {
                const UsdAttribute ca = solver.GetAttribute(kCount);
                const UsdAttribute wa = solver.GetAttribute(kWeights);
                noteValueNamed(solver, kCount);
                noteValueNamed(solver, kWeights);
                int cnt = 1;
                if (ca) {
                    ca.Get(&cnt);
                }
                VtFloatArray w;
                if (wa) {
                    wa.Get(&w);
                }
                // Effective cardinality (weights wins, so an ignored count
                // value does not churn the compiled rig) plus the
                // time-sample presence of BOTH attrs so that ADDING a
                // sample without changing the default still changes the
                // digest, forcing the recompile that re-runs the pre-pass
                // sample rejection.
                const size_t effective =
                    !w.empty() ? w.size()
                               : static_cast<size_t>(std::max(cnt, 1));
                digest += std::to_string(effective) + "/" +
                          std::to_string(ca ? ca.GetNumTimeSamples() : 0) +
                          "/" +
                          std::to_string(wa ? wa.GetNumTimeSamples() : 0) + ",";
            } else if (stype == _tokens->rigExecRibbon) {
                const UsdAttribute a = solver.GetAttribute(kSampleCount);
                noteValueNamed(solver, kSampleCount);
                int sc = 5;
                if (a) {
                    a.Get(&sc);
                }
                digest += std::to_string(sc) + "/" +
                          std::to_string(a ? a.GetNumTimeSamples() : 0) + ",";
                // The driver curve lowers (compile's
                // DiscoverValidate.AggregateProviders block) to generated
                // resolvedDriverPoints + a bind-time restDriverPoints
                // capture, so rewiring it (or a layer-mute/variant switch
                // that retargets it) is structural.
                appendRelTargets(solver, _tokens->rigExecDriverCurve, false);
            } else if (stype == _tokens->rigExecBlendPointFrames) {
                appendRelTargets(solver, _tokens->rigExecInputA, false);
                appendRelTargets(solver, _tokens->rigExecInputB, false);
            } else if (stype == _tokens->rigExecSplineIk) {
                // Cardinality is the joints list, hashed above. The
                // per-joint volume weights are a static parallel array
                // whose length Compile() validates; hash the length and
                // the sample presence so an edit that breaks the parallel
                // shape (or samples the attribute) re-runs that check.
                const UsdAttribute wa = solver.GetAttribute(kVolumeWeights);
                noteValueNamed(solver, kVolumeWeights);
                VtFloatArray w;
                if (wa) {
                    wa.Get(&w);
                }
                digest += std::to_string(w.size()) + "/" +
                          std::to_string(wa ? wa.GetNumTimeSamples() : 0) + ",";
            } else if (stype == SchemaTypeName::RigExecSpringIk) {
                // A static array like the Spline IK's: a sample added to it
                // re-runs the check that refuses one.
                noteValueNamed(solver, kBendWeights);
                const UsdAttribute wa = solver.GetAttribute(kBendWeights);
                digest += std::to_string(wa ? wa.GetNumTimeSamples() : 0) + ",";
            } else if (stype == SchemaTypeName::RigExecSkeleton2d) {
                // Bone hierarchy, tips and uniform RigExecBone2dAPI settings
                // compile into the record.
                appendSamples(appendValueNamed(
                    solver, _bone2dDigestMisc->startFramePolicy));
                const std::set<SdfPath> boneSet(joints.begin(), joints.end());
                for (const SdfPath &j : joints) {
                    const UsdPrim bone = _stage->GetPrimAtPath(j);
                    if (!bone) {
                        continue;
                    }
                    // The nearest RigExecJoint ancestor decides the parent.
                    for (UsdPrim up = bone.GetParent();
                         up && up.GetPath() != _rigPath; up = up.GetParent()) {
                        if (up.GetTypeName() == _bone2dDigestMisc->joint) {
                            digest += pathText(up.GetPath());
                            break;
                        }
                    }
                    digest += '>';
                    // The tip; a non-bone tip's rest is compiled.
                    for (const UsdPrim &child : bone.GetChildren()) {
                        if (child.GetTypeName() != _bone2dDigestMisc->joint) {
                            continue;
                        }
                        digest += pathText(child.GetPath());
                        if (!boneSet.count(child.GetPath())) {
                            for (const TfToken &name :
                                 _bone2dDigestRests->allTokens) {
                                appendSamples(appendValueNamed(child, name));
                            }
                        }
                        break;
                    }
                    digest += '|';
                    bool hasApi = false;
                    for (const TfToken &api : bone.GetAppliedSchemas()) {
                        hasApi = hasApi || api == _bone2dDigestMisc->bone2dApi;
                    }
                    digest += hasApi ? "api|" : "noapi|";
                    for (const TfToken &name : _bone2dDigestRels->allTokens) {
                        appendRelTargets(bone, name, false);
                    }
                    for (const TfToken &name :
                         _bone2dDigestSettings->allTokens) {
                        appendSamples(appendValueNamed(bone, name));
                    }
                    for (const TfToken &name : _bone2dDigestRests->allTokens) {
                        noteValueNamed(bone, name);
                        const UsdAttribute a = bone.GetAttribute(name);
                        digest += a && a.HasAuthoredValue() ? "a" : "-";
                        digest += a ? std::to_string(a.GetNumTimeSamples()) +
                                          (a.HasSpline() ? "s" : "")
                                    : "";
                        digest += ',';
                    }
                }
                appendJointGroups();
            }
            digest += ';';
        }
    }

    if (segments & _DigestSolvers) {
        // Native expression schemas can read posed frames via Exec
        // relationships. Retargeting those reads changes the pose schedule.
        if (rig)
            for (const UsdPrim &expression : UsdPrimRange(rig)) {
                if (!expression.GetRelationship(_tokens->rigExecPoseInputs))
                    continue;
                digest += pathText(expression.GetPath());
                const auto inputs = appendRelTargets(
                    expression, _tokens->rigExecPoseInputs, false);
                appendSolverInputConnections(expression);
                for (const SdfPath &input : inputs) {
                    digest += ancestorChainToken(input);
                }
            }
        stampDigestRegion("Digest.Solvers");
    }
    // The whole rig, the same walk Compile's mover discovery takes: a mover
    // is found by carrying rigExec:moves, wherever it sits. (Its own
    // handle rather than the solver segment's `rig`, which is only set when
    // that segment is being computed.)
    const UsdPrim moverRig = (segments & _DigestMovers)
                                 ? _stage->GetPrimAtPath(_rigPath)
                                 : UsdPrim();
    if (moverRig) {
        for (const UsdPrim &prim : _GetMoverExecutionOrder(moverRig)) {
            const UsdRelationship moves = prim.GetRelationship(_movesRel);
            if (!moves) {
                continue;
            }
            digest += pathText(prim.GetPath());
            digest += '|';
            digest += prim.GetTypeName().GetString();
            digest += '|';
            SdfPathVector targets;
            moves.GetTargets(&targets);
            noteTargets(prim, _movesRel, targets, true);
            // Target-list order is non-semantic: sort before
            // hashing so a permutation does not change the compiled rig.
            std::sort(targets.begin(), targets.end());
            for (const SdfPath &t : targets) {
                noteRead(t);
                const SdfPath canonical = t;
                digest += pathText(canonical);
                digest += ',';
                // Derived synthesis identity: whether
                // a written points target's gprim authors the derived
                // properties decides what the compiler synthesizes, so
                // authoring or removing them is a structural edit.
                if (canonical.IsPropertyPath() &&
                    canonical.GetNameToken() == _tokens->points) {
                    const SdfPath owner = canonical.GetPrimPath();
                    // Point-domain cardinality is frozen descriptor shape.
                    // Hash every authored cardinality (not the point values)
                    // so a 3 -> 2 target edit rebuilds the compiled rig and lets the
                    // compile validator reject a now-mismatched dense field.
                    // A set avoids recompiling merely because another sample
                    // with the same frozen cardinality was authored.
                    std::set<size_t> cardinalities;
                    noteValue(canonical);
                    if (const UsdAttribute points =
                            _stage->GetAttributeAtPath(canonical)) {
                        VtVec3fArray value;
                        bool resolved = false;
                        if (points.GetResolveInfo(UsdTimeCode::Default())
                                    .GetSource() ==
                                UsdResolveInfoSourceDefault &&
                            points.Get(&value, UsdTimeCode::Default())) {
                            cardinalities.insert(value.size());
                            resolved = true;
                        }
                        std::vector<double> times;
                        points.GetTimeSamples(&times);
                        for (double sampleTime : times) {
                            if (points.Get(&value, UsdTimeCode(sampleTime))) {
                                cardinalities.insert(value.size());
                                resolved = true;
                            }
                        }
                        if (!resolved &&
                            points.Get(&value, UsdTimeCode::Default())) {
                            cardinalities.insert(value.size());
                        }
                    }
                    digest += "pointCardinalities=";
                    for (size_t cardinality : cardinalities) {
                        digest += std::to_string(cardinality);
                        digest += ',';
                    }
                    digest += '|';
                    auto authored = [this, &owner](const TfToken &name) {
                        const UsdAttribute a = _stage->GetAttributeAtPath(
                            owner.AppendProperty(name));
                        return a && a.HasAuthoredValue();
                    };
                    digest += "derived=";
                    // Owner schema type gates mesh-only normal synthesis.
                    if (const UsdPrim ownerPrim =
                            _stage->GetPrimAtPath(owner)) {
                        digest += ownerPrim.GetTypeName().GetString();
                    }
                    digest += authored(_tokens->normals) ? 'n' : '-';
                    digest += authored(_tokens->extent) ? 'e' : '-';
                    digest += authored(_tokens->widths) ? 'w' : '-';
                    // The maintained normals' source, layout and
                    // orientation are compiled.
                    digest += authored(_tokens->primvarsNormals) ? 'p' : '-';
                    digest +=
                        authored(_tokens->primvarsNormalsIndices) ? 'i' : '-';
                    const TfToken *const layoutFacts[] = {
                        &_tokens->normals, &_tokens->primvarsNormals,
                        &UsdGeomTokens->orientation};
                    for (const TfToken *name : layoutFacts) {
                        const SdfPath path = owner.AppendProperty(*name);
                        noteValue(path);
                        const UsdAttribute a = _stage->GetAttributeAtPath(path);
                        TfToken fact;
                        if (a && name != &UsdGeomTokens->orientation)
                            a.GetMetadata(UsdGeomTokens->interpolation, &fact);
                        else if (a)
                            a.Get(&fact);
                        digest += ':';
                        if (!fact.IsEmpty())
                            digest += fact.GetString();
                    }
                    // A static mesh topology is compiled into the
                    // vertex-normal walk: editing it recompiles.
                    if (authored(_tokens->normals) ||
                        authored(_tokens->primvarsNormals)) {
                        for (const TfToken *name :
                             {&_tokens->faceVertexCounts,
                              &_tokens->faceVertexIndices}) {
                            const SdfPath path = owner.AppendProperty(*name);
                            noteValue(path);
                            const UsdAttribute a =
                                _stage->GetAttributeAtPath(path);
                            VtValue value;
                            const bool varying =
                                a && (a.ValueMightBeTimeVarying() ||
                                      a.HasAuthoredConnections());
                            if (a && !varying)
                                a.Get(&value);
                            digest += varying ? ":v" : ":";
                            digest += std::to_string(value.GetHash());
                        }
                    }
                    digest += ',';
                }
            }
            if (const auto *handler =
                    RigExecFindMoverHandler(prim.GetTypeName())) {
                if (handler->declareExternalInputs)
                    for (const auto &target : targets) {
                        const auto binding =
                            RigExecResolveRevisionBinding(prim, target, {});
                        digest += "externalStructure=";
                        for (const auto &path : binding.externalStructure) {
                            noteRead(path);
                            digest += pathText(path);
                            digest += ':';
                            if (path.IsPropertyPath()) {
                                const auto owner =
                                    _stage->GetPrimAtPath(path.GetPrimPath());
                                const auto attribute =
                                    _stage->GetAttributeAtPath(path);
                                const auto relationship =
                                    owner ? owner.GetRelationship(
                                                path.GetNameToken())
                                          : UsdRelationship();
                                digest += attribute      ? "attribute:"
                                          : relationship ? "relationship:"
                                                         : "missing:";
                                if (attribute) {
                                    digest += attribute.GetTypeName()
                                                  .GetAsToken()
                                                  .GetString();
                                    digest += attribute.HasAuthoredValue()
                                                  ? ":authored"
                                                  : ":fallback";
                                    digest +=
                                        attribute
                                                .GetResolveInfo(
                                                    UsdTimeCode::Default())
                                                .ValueIsBlocked()
                                            ? ":blocked"
                                            : ":readable";
                                    digest += ":variability=" +
                                              std::to_string(int(
                                                  attribute.GetVariability()));
                                    digest +=
                                        ":samples=" +
                                        std::to_string(
                                            attribute.GetNumTimeSamples());
                                    noteSamples(
                                        path,
                                        attribute.GetTypeName().GetAsToken());
                                    // A uniform structure attribute is compiled
                                    // layout, so its Default value is rig identity.
                                    if (attribute.GetVariability() ==
                                        SdfVariabilityUniform) {
                                        noteValue(path);
                                        VtValue value;
                                        attribute.Get(&value,
                                                      UsdTimeCode::Default());
                                        digest +=
                                            ":value=" +
                                            std::to_string(value.GetHash());
                                    }
                                    for (const auto &source :
                                         _AuthoredConnections(attribute)) {
                                        noteRead(source);
                                        digest += "->" + pathText(source);
                                    }
                                } else if (relationship) {
                                    SdfPathVector sources;
                                    relationship.GetForwardedTargets(&sources);
                                    noteTargets(owner, path.GetNameToken(),
                                                sources, false);
                                    for (const auto &source : sources)
                                        digest += "->" + pathText(source);
                                }
                            } else {
                                const auto structuralPrim =
                                    _stage->GetPrimAtPath(path);
                                if (!structuralPrim)
                                    digest += "missing";
                                else
                                    for (const auto &descendant : UsdPrimRange(
                                             structuralPrim,
                                             UsdPrimAllPrimsPredicate)) {
                                        noteRead(descendant.GetPath());
                                        digest +=
                                            pathText(descendant.GetPath()) +
                                            ":" +
                                            descendant.GetTypeName()
                                                .GetString();
                                        digest += descendant.IsActive()
                                                      ? "active"
                                                      : "inactive";
                                        for (const auto &child :
                                             descendant.GetAllChildren())
                                            digest +=
                                                ">" + pathText(child.GetPath());
                                        digest += ',';
                                    }
                            }
                            digest += '|';
                        }
                        // Attributes the compiled data resolves at Default: an
                        // edit of one is a structure edit even when it is varying.
                        digest += "compileSources=";
                        for (const auto &path :
                             binding.externalCompileSources) {
                            noteRead(path);
                            noteValue(path);
                            digest += pathText(path);
                            if (const auto attribute =
                                    _stage->GetAttributeAtPath(path)) {
                                VtValue value;
                                attribute.Get(&value, UsdTimeCode::Default());
                                digest +=
                                    ":value=" + std::to_string(value.GetHash());
                            }
                            digest += ',';
                        }
                        digest += '|';
                        // A dictionary hashes by value; another payload type
                        // contributes its type only.
                        digest += "compiledData=";
                        if (binding.externalCompileData
                                .IsHolding<VtDictionary>())
                            digest += std::to_string(
                                binding.externalCompileData.GetHash());
                        else if (!binding.externalCompileData.IsEmpty())
                            digest +=
                                binding.externalCompileData.GetTypeid().name();
                        digest += '|';
                    }
            }
            digest += ';';

            // Declared dependency wiring and read phases.
            appendRelTargets(prim, _tokens->rigExecTransform, true);
            appendRelTargets(prim, _tokens->rigExecTransformSpace, true);
            // The carry decides a tap and a slot, so it is compiled rig
            // identity exactly as the measuring space is.
            appendRelTargets(prim, _tokens->rigExecSpace, true);
            appendRelTargets(prim, _tokens->rigExecReferenceTransform, true);
            appendRelTargets(prim, _tokens->rigExecReferenceTransformSpace,
                             true);
            appendRelTargets(prim, _tokens->rigExecDriverTransforms, false);
            appendRelTargets(prim, _tokens->rigExecDriverTransformSpaces,
                             false);
            appendRelTargets(prim, _tokens->rigExecDriverBaseTransforms, false);
            appendRelTargets(prim, _tokens->rigExecDriverBaseTransformSpaces,
                             false);
            // Influence order is semantic: jointIndices index into it.
            appendRelTargets(prim, _tokens->rigExecInfluences, false);
            appendToken(prim, _tokens->rigExecSkinningMethod);
            appendToken(prim, _tokens->rigExecOperation);
            appendToken(prim, _tokens->rigExecMode);
            appendToken(prim, _tokens->rigExecDeltaSpace);
            // Compiled into the revision: it selects the cluster's
            // point-frame correction in the fold.
            appendToken(prim, _tokens->rigExecPointFrame);
            for (const TfToken &input : _kDigestMoverInputTokens) {
                appendAttributeBinding(prim, input);
            }
            // Pose-constraint wiring. Source order is semantic because every
            // source has a parallel weight (and Parent has parallel offsets),
            // so it must never be sorted. aimTarget: single-source spelling;
            // hashed.
            appendRelTargets(prim, _tokens->rigExecAimTarget, false);
            appendRelTargets(prim, _tokens->rigExecSources, false);
            appendRelTargets(prim, _tokens->rigExecWorldUpObject, false);
            appendRelTargets(prim, _tokens->rigExecFirstJoint, false);
            appendRelTargets(prim, _tokens->rigExecEndJoint, false);
            appendRelTargets(prim, _tokens->rigExecEffector, false);
            appendRelTargets(prim, _tokens->rigExecPoleVectorObjects, false);
            if (_IsFrameConstraintType(prim.GetTypeName())) {
                appendFrameBindingIdentity(prim, _tokens->rigExecMoves);
                appendFrameBindingIdentity(prim, _tokens->rigExecAimTarget);
                appendFrameBindingIdentity(prim, _tokens->rigExecSources);
                appendFrameBindingIdentity(prim, _tokens->rigExecWorldUpObject);
                appendFrameBindingIdentity(prim, _tokens->rigExecFirstJoint);
                appendFrameBindingIdentity(prim, _tokens->rigExecEndJoint);
                appendFrameBindingIdentity(prim, _tokens->rigExecEffector);
                appendFrameBindingIdentity(prim,
                                           _tokens->rigExecPoleVectorObjects);
                appendToken(prim, _tokens->rigExecRotationOrder);
                appendToken(prim, _tokens->rigExecWorldUpType);
                appendToken(prim, _tokens->rigExecAimAxis);
                appendToken(prim, _tokens->rigExecUpPolicy);
                appendToken(prim, _tokens->rigExecSolverMode);
                appendToken(prim, _tokens->rigExecPoleVectorMode);
                appendToken(prim, _tokens->rigExecEvaluationMode);
                appendToken(prim, _tokens->rigExecOrientationMode);
                // Uniform opt-ins compiled into the constraint record.
                appendScalar(prim, _scalarTokens->rigExecBlendShear);
                appendScalar(prim, _scalarTokens->rigExecWorldUpRotationOnly);
            }
            // Static-input relationships captured at compile into generated
            // resolved*/rest* wiring (lattice cage, surface, curve bind/
            // driver): retargeting any of these must recompile so the
            // captured bind-time values are refreshed. Hashed in AUTHORED
            // order (sorted=false) because the compiler consumes targets[0], so
            // a reorder that changes the selected input must change the
            // digest. An absent rel appends a constant
            // empty marker (harmless, invariant per mover type).
            appendRelTargets(prim, _tokens->rigExecCage, false);
            appendRelTargets(prim, _tokens->rigExecSurface, false);
            appendRelTargets(prim, _tokens->rigExecBindCoordinates, false);
            for (const TfToken &phased :
                 {_tokens->rigExecTransform, _tokens->rigExecInfluences,
                  _tokens->rigExecDriverTransforms, _tokens->rigExecCage,
                  _tokens->rigExecSurface, _tokens->rigExecBindCoordinates,
                  _tokens->rigExecDriverCurve}) {
                appendPhase(prim, phased);
            }
            appendRelTargets(prim, _tokens->rigExecDriverFrames, false);
            appendRelTargets(prim, _tokens->rigExecDriverCurve, false);
            // A path operation's curve is validated at compile.
            appendRelTargets(prim, _tokens->rigExecPath, false);
            appendToken(prim, _tokens->rigExecPathComponent);
            appendToken(prim, _tokens->rigExecPathMeasure);
            if (const RigExecMoverHandler *handler =
                    RigExecFindMoverHandler(prim.GetTypeName());
                handler && handler->declareExternalInputs) {
                // Plugin bindings may use relationships unknown to core.
                // Their target order and read phases are compiled wiring.
                for (const UsdRelationship &rel : prim.GetRelationships()) {
                    if (rel.GetName() == _movesRel)
                        continue;
                    appendRelTargets(prim, rel.GetName(), false);
                    appendPhase(prim, rel.GetName());
                }
            }
            for (const SdfPath &w :
                 appendRelTargets(prim, _tokens->rigExecWeightObject, true)) {
                appendWeightObject(w);
            }
            for (const SdfPath &inputPath :
                 appendRelTargets(prim, _tokens->rigExecBlendInputs, true)) {
                const UsdPrim input = _stage->GetPrimAtPath(inputPath);
                if (!input) {
                    continue;
                }
                for (const TfToken &field : _kDigestBlendInputFieldTokens) {
                    appendAttributeBinding(input, field);
                }
                for (const SdfPath &samplePath :
                     appendRelTargets(input, _tokens->rigExecSamples, true)) {
                    const UsdPrim sample =
                        _stage->GetPrimAtPath(samplePath.GetPrimPath());
                    if (!sample) {
                        continue;
                    }
                    appendRelTargets(sample, _tokens->rigExecTargetPoints,
                                     true);
                    appendPhase(sample, _tokens->rigExecTargetPoints);
                    // WHICH blend shape a sparse sample names is structure,
                    // so it belongs in the compiled rig signature. Shape
                    // contents not hashed; blend sample cache catches edits.
                    appendRelTargets(sample, _tokens->rigExecBlendShape, true);
                    float activation = 1;
                    noteValueNamed(sample, _tokens->rigExecActivation);
                    if (UsdAttribute a =
                            sample.GetAttribute(_tokens->rigExecActivation)) {
                        a.Get(&activation);
                    }
                    // Activation edits are structural.
                    digest += std::to_string(activation);
                    digest += '|';
                }
            }
            digest += ';';
        }
    }
    if (segments & _DigestMovers) {
        stampDigestRegion("Digest.Movers");
    }
    return digest;
}

size_t
RigExecRigEvaluator::_JoinStructureDigest(
    const std::string (&parts)[_DigestSegmentCount]) const
{
    // Segment order is the order one serial walk emits them in, so the
    // concatenation is that walk's text and hashes to the digest it did.
    std::string digest;
    digest.reserve(parts[0].size() + parts[1].size() + parts[2].size());
    for (const std::string &part : parts) {
        digest += part;
    }
    if (_kVerifyDigestMemo && _stage) {
        const std::string unmemoized =
            _ComputeStructureDigest(_DigestSolvers | _DigestUnmemoizedReads);
        if (unmemoized != parts[1]) {
            TF_FATAL_ERROR(
                "RIGEXEC_VERIFY_DIGEST_MEMO: the memoized Solvers digest "
                "segment of <%s> differs from the unmemoized one at byte %zu "
                "(memoized %zu bytes, unmemoized %zu)",
                _rigPath.GetText(),
                _FirstDigestDifference(unmemoized, parts[1]), parts[1].size(),
                unmemoized.size());
        }
    }
    if (_DigestSplitVerifyRequested() && _stage) {
        const std::string whole = _ComputeStructureDigest(_DigestAllSegments);
        if (whole != digest) {
            const size_t at = _FirstDigestDifference(whole, digest);
            TF_FATAL_ERROR(
                "RIGEXEC_VERIFY_DIGEST_SPLIT: the split structure digest of "
                "<%s> differs from the whole one at byte %zu (whole %zu "
                "bytes; segments %zu + %zu + %zu)",
                _rigPath.GetText(), at, whole.size(), parts[0].size(),
                parts[1].size(), parts[2].size());
        }
    }
    return std::hash<std::string>{}(digest);
}

size_t
RigExecRigEvaluator::_SettleStructureDigest(_DigestGate *gate) const
{
    // Called on the thread that evaluates, which can be a Python caller
    // holding the GIL or a worker inside someone else's parallel region:
    // the scoped dispatcher drops the GIL and isolates the wait, so this
    // thread helps with its own three tasks and with nothing else.
    std::string parts[_DigestSegmentCount];
    _DigestFootprint footprints[_DigestSegmentCount];
    const auto computePart = [this, &parts, &footprints, gate](size_t i) {
        parts[i] =
            _ComputeStructureDigest(1u << i, gate ? &footprints[i] : nullptr);
    };
    if (RigExecParallelEvaluationEnabled()) {
        WorkWithScopedDispatcher([&computePart](WorkDispatcher &dispatcher) {
            // Solvers first: it is the long one.
            for (const size_t i : {size_t(1), size_t(2), size_t(0)}) {
                dispatcher.Run([&computePart, i]() { computePart(i); });
            }
        });
    } else {
        for (size_t i = 0; i < _DigestSegmentCount; ++i) {
            computePart(i);
        }
    }
    if (gate) {
        *gate = _MakeDigestGate(footprints);
    }
    return _JoinStructureDigest(parts);
}

} // namespace rigExec
