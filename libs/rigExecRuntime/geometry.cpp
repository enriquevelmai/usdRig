#include "rigExecMath/realConvert.h"
#include "rigExecSchema/schemaNames.h"
#include "rigExecEvalCore/chain.h"
// rigExecRuntime geometry family: the host side of the point chains' op
// steps -- the op chain head's prologue and tail, the revision and derived
// lookups, the group stores and the geometry op value keys -- as
// libs/rigExec/bakedGeometry.cpp is for the native program. Scalars and
// arrays are read over the input slots; the remaining stage reads replay
// from the bake's captured path reads (RrStatic).

#include "rigExecRuntime/affineMath.h"
#include "rigExecRuntime/labels.h"
#include "rigExecRuntime/store.h"
#include "rigExecRigTypes/rigTypes.h"
#include "rigExecStdTypes/stdTypes.h"
#include "rigExecMath/deltaMushSettings.h"
#include "rigExecMath/latticeKernel.h"
#include "rigExecMath/pointBlocks.h"
#include "rigExecMath/realMath.h"
#include "rigExecMath/surfaceKernelCache.h"
#include "rigExecMath/surfaceProjectorKernel.h"
#include "rigExecRigTypes/rigTypes.h"
#include "poseInternal.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rigExec {
namespace {

// Operation ordinals, in RigExecRevisionOp order. The wire stores the
// ordinal; unknown operation values fail the step naming them.
enum RrGeoOp {
    RrGeoOpMatrix = 0,
    RrGeoOpSkin = 1,
    RrGeoOpBlendShape = 2,
    RrGeoOpVolumeCorrect = 3,
    RrGeoOpSmooth = 4,
    RrGeoOpLattice = 5,
    RrGeoOpSurfaceProject = 6,
    RrGeoOpRibbon = 7,
    RrGeoOpWire = 8,
    RrGeoOpEmitGuidePoints = 9,
    RrGeoOpRecomputeNormals = 12,
    RrGeoOpRecomputeExtent = 13,
    RrGeoOpDeltaMush = 14,
    RrGeoOpWrinkle = 15,
    RrGeoOpExternal = 16,
    RrGeoOpSurfaceProjector = 17,
    RrGeoOpShaderDials = 18,
};

const char *
RrGeoOpName(int op)
{
    switch (op) {
    case RrGeoOpMatrix:
        return "Matrix";
    case RrGeoOpSkin:
        return "Skin";
    case RrGeoOpBlendShape:
        return "BlendShape";
    case RrGeoOpVolumeCorrect:
        return "VolumeCorrect";
    case RrGeoOpSmooth:
        return "Smooth";
    case RrGeoOpDeltaMush:
        return "DeltaMush";
    case RrGeoOpWrinkle:
        return "Wrinkle";
    case RrGeoOpLattice:
        return "Lattice";
    case RrGeoOpSurfaceProject:
        return "SurfaceProject";
    case RrGeoOpRibbon:
        return "Ribbon";
    case RrGeoOpWire:
        return "Wire";
    case RrGeoOpEmitGuidePoints:
        return "EmitGuidePoints";
    case RrGeoOpRecomputeNormals:
        return "RecomputeNormals";
    case RrGeoOpRecomputeExtent:
        return "RecomputeExtent";
    case RrGeoOpExternal:
        return "External";
    case RrGeoOpSurfaceProjector:
        return "SurfaceProjector";
    case RrGeoOpShaderDials:
        return "ShaderDials";
    default:
        return nullptr;
    }
}

// The mover-relative attributes the assemblers read, each a property of
// the revision's mover prim, named as the bake's path-read enumeration
// spells them. Open resolves every revision's to its property node and
// path-read rows.
enum RrGeoAttr : int {
    RrGeoAttrEnabled = 0,
    RrGeoAttrWeightBlend,
    RrGeoAttrPointFrame,
    RrGeoAttrDriverDeltaFrame,
    RrGeoAttrJointIndices,
    RrGeoAttrJointWeights,
    RrGeoAttrElementSize,
    RrGeoAttrSkinningMethod,
    RrGeoAttrDivisions,
    RrGeoAttrRestPoints,
    RrGeoAttrIterations,
    RrGeoAttrStep,
    RrGeoAttrPinBorders,
    RrGeoAttrDistanceWeight,
    RrGeoAttrDisplacement,
    RrGeoAttrInwardConstraint,
    RrGeoAttrOutwardConstraint,
    RrGeoAttrTopology,
    RrGeoAttrPinPoints,
    RrGeoAttrNeighborDistance,
    RrGeoAttrRestLengthScale,
    RrGeoAttrStretchStiffness,
    RrGeoAttrCompressionStiffness,
    RrGeoAttrBendStiffness,
    RrGeoAttrMaxDisplacement,
    RrGeoAttrTangentPlaneCollisions,
    RrGeoAttrTangentPlaneInset,
    RrGeoAttrWrinkleScale,
    RrGeoAttrSmoothingIterations,
    RrGeoAttrDriverWeights,
    RrGeoAttrDriverBaseWeights,
    RrGeoAttrDropoffDistance,
    RrGeoAttrRayOrigin,
    RrGeoAttrRayDirection,
    RrGeoAttrRayUp,
    RrGeoAttrShaderOffset,
    RrGeoAttrProjectionMode,
    // The extended deformer settings (format 21).
    RrGeoAttrSmoothing,
    RrGeoAttrFrameTransport,
    RrGeoAttrSmoothWeights,
    RrGeoAttrEdges,
    RrGeoAttrOnlySmooth,
    RrGeoAttrComputationToTarget,
    RrGeoAttrEvaluation,
    RrGeoAttrInterpolationU,
    RrGeoAttrInterpolationV,
    RrGeoAttrInterpolationW,
    RrGeoAttrOrigin,
    RrGeoAttrSpacing,
    RrGeoAttrStrength,
    RrGeoAttrMask,
    RrGeoAttrCageMatrix,
    RrGeoAttrTargetMatrix,
    RrGeoAttrPointSpace,
    RrGeoAttrSnapMode,
    RrGeoAttrOffset,
    RrGeoAttrTriangles,
    RrGeoAttrSurfaceMatrix,
    RrGeoAttrCount,
};

// Property names, in RrGeoAttr order.
constexpr const char *RrGeoAttrNames[RrGeoAttrCount] = {
    SchemaAttrText::inputsEnabled,
    SchemaAttrText::rigExecWeightBlend,
    SchemaAttrText::rigExecPointFrame,
    SchemaAttrText::rigExecDriverDeltaFrame,
    SchemaAttrText::rigExecJointIndices,
    SchemaAttrText::rigExecJointWeights,
    SchemaAttrText::rigExecElementSize,
    SchemaAttrText::rigExecSkinningMethod,
    SchemaAttrText::rigExecDivisions,
    SchemaAttrText::inputsRestPoints,
    SchemaAttrText::inputsIterations,
    SchemaAttrText::inputsStep,
    SchemaAttrText::inputsPinBorders,
    SchemaAttrText::inputsDistanceWeight,
    SchemaAttrText::inputsDisplacement,
    SchemaAttrText::inputsInwardConstraint,
    SchemaAttrText::inputsOutwardConstraint,
    SchemaAttrText::inputsTopology,
    SchemaAttrText::inputsPinPoints,
    SchemaAttrText::inputsNeighborDistance,
    SchemaAttrText::inputsRestLengthScale,
    SchemaAttrText::inputsStretchStiffness,
    SchemaAttrText::inputsCompressionStiffness,
    SchemaAttrText::inputsBendStiffness,
    SchemaAttrText::inputsMaxDisplacement,
    SchemaAttrText::inputsTangentPlaneCollisions,
    SchemaAttrText::inputsTangentPlaneInset,
    SchemaAttrText::inputsWrinkleScale,
    SchemaAttrText::inputsSmoothingIterations,
    SchemaAttrText::inputsDriverWeights,
    SchemaAttrText::inputsDriverBaseWeights,
    SchemaAttrText::inputsDropoffDistance,
    SchemaAttrText::rigExecRayOrigin,
    SchemaAttrText::rigExecRayDirection,
    SchemaAttrText::rigExecRayUp,
    SchemaAttrText::rigExecShaderOffset,
    SchemaAttrText::rigExecProjectionMode,
    SchemaAttrText::inputsSmoothing,
    SchemaAttrText::inputsFrameTransport,
    SchemaAttrText::inputsSmoothWeights,
    SchemaAttrText::inputsEdges,
    SchemaAttrText::inputsOnlySmooth,
    SchemaAttrText::inputsComputationToTarget,
    SchemaAttrText::rigExecEvaluation,
    SchemaAttrText::rigExecInterpolationU,
    SchemaAttrText::rigExecInterpolationV,
    SchemaAttrText::rigExecInterpolationW,
    SchemaAttrText::rigExecOrigin,
    SchemaAttrText::rigExecSpacing,
    SchemaAttrText::rigExecStrength,
    SchemaAttrText::rigExecMask,
    SchemaAttrText::rigExecCageMatrix,
    SchemaAttrText::rigExecTargetMatrix,
    SchemaAttrText::rigExecPointSpace,
    SchemaAttrText::rigExecSnapMode,
    SchemaAttrText::rigExecOffset,
    SchemaAttrText::rigExecTriangles,
    SchemaAttrText::rigExecSurfaceMatrix,
};

// The stage handles of a revision's binding the assemblers read.
enum RrGeoBinding : int {
    RrGeoBindTopologyCounts = 0,
    RrGeoBindTopologyIndices,
    RrGeoBindCagePoints,
    RrGeoBindSurfacePoints,
    RrGeoBindBindCoords,
    RrGeoBindDriverCurvePoints,
    RrGeoBindDriverCurveOrder,
    RrGeoBindDriverCurveKnots,
    RrGeoBindWidths,
    RrGeoBindCount,
};

// Packet mirrors: the per-mover parameter packet and its shared layouts,
// compared exactly the way RigExecMoverParameters::operator== compares
// (layouts and bindings by pointer, everything else by value).

struct RrGeoWeightPacket {
    std::string representation;
    std::string rangePolicy;
    std::vector<float> values;
    std::vector<int> indices;
    struct Arrays {
        std::vector<float> values;
        std::vector<int> indices;
    };
    std::shared_ptr<const Arrays> arrays;
    const std::vector<float> &Values() const
    {
        return arrays ? arrays->values : values;
    }
    const std::vector<int> &Indices() const
    {
        return arrays ? arrays->indices : indices;
    }
    float defaultWeight = 0.0f;
    bool valid = false;

    bool operator==(const RrGeoWeightPacket &o) const
    {
        return representation == o.representation &&
               rangePolicy == o.rangePolicy && Values() == o.Values() &&
               Indices() == o.Indices() && defaultWeight == o.defaultWeight &&
               valid == o.valid;
    }
    bool operator!=(const RrGeoWeightPacket &o) const
    {
        return !(*this == o);
    }

    float Resolve(size_t i, size_t count) const
    {
        const auto &values = Values();
        const auto &indices = Indices();
        if (representation == SchemaValueText::dense) {
            if (values.size() != count || i >= count) {
                return -1.0f;
            }
            return values[i];
        }
        if (representation == SchemaValueText::sparse) {
            if (indices.size() != values.size()) {
                return -1.0f;
            }
            const auto it = std::lower_bound(indices.begin(), indices.end(),
                                             static_cast<int>(i));
            if (it != indices.end() && *it == static_cast<int>(i)) {
                return values[it - indices.begin()];
            }
            return defaultWeight;
        }
        // constant
        return defaultWeight;
    }

    // ResolveAll's validation, which it runs before it writes, so a decision
    // made ahead of the resolve cannot disagree with it.
    bool ResolvesAll(size_t count) const
    {
        const auto &values = Values();
        const auto &indices = Indices();
        if (!valid) {
            return false;
        }
        if (!rangePolicy.empty() && rangePolicy != SchemaValueText::strict &&
            rangePolicy != SchemaValueText::clamp) {
            return false;
        }
        if (representation == SchemaValueText::constant) {
            if (!values.empty() || !indices.empty()) {
                return false;
            }
        } else if (representation == SchemaValueText::dense) {
            if (!indices.empty() || values.size() != count) {
                return false;
            }
        } else if (representation == SchemaValueText::sparse) {
            if (indices.size() != values.size()) {
                return false;
            }
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] < 0 ||
                    static_cast<size_t>(indices[i]) >= count ||
                    (i > 0 && indices[i] <= indices[i - 1])) {
                    return false;
                }
            }
        } else {
            return false;
        }
        const auto usable = [](float v) {
            return std::isfinite(v) && v >= 0.0f && v <= 1.0f;
        };
        if (representation == SchemaValueText::constant) {
            return usable(defaultWeight);
        }
        if (representation == SchemaValueText::dense) {
            for (size_t i = 0; i < count; ++i) {
                if (!usable(values[i])) {
                    return false;
                }
            }
            return true;
        }
        // Sparse: the default is only checked when some point can actually
        // read it.
        if (indices.size() < count && !usable(defaultWeight)) {
            return false;
        }
        for (const float value : values) {
            if (!usable(value)) {
                return false;
            }
        }
        return true;
    }

    bool ResolveAll(size_t count, std::vector<float> *resolved) const
    {
        const auto &values = Values();
        const auto &indices = Indices();
        if (!resolved || !ResolvesAll(count)) {
            return false;
        }

        if (representation == SchemaValueText::constant) {
            resolved->assign(count, defaultWeight);
            return true;
        }

        if (representation == SchemaValueText::dense) {
            resolved->assign(values.begin(), values.begin() + count);
            return true;
        }

        // Sparse: the default everywhere, then the authored entries
        // scattered over it.
        std::vector<float> valuesOut(count, defaultWeight);
        for (size_t i = 0; i < indices.size(); ++i) {
            valuesOut[static_cast<size_t>(indices[i])] = values[i];
        }
        resolved->swap(valuesOut);
        return true;
    }
};

struct RrGeoMoverParameters {
    bool enabled = true;
    bool valid = false;
};

struct RrGeoMoverStatus {
    std::string state;
    std::string firstBadAddress;

    bool operator==(const RrGeoMoverStatus &o) const
    {
        return state == o.state && firstBadAddress == o.firstBadAddress;
    }
    bool operator!=(const RrGeoMoverStatus &o) const
    {
        return !(*this == o);
    }

    bool AllowsApply() const
    {
        return state == "ok";
    }
};

// Envelope (rigExecEvalCore/envelope.h): the eligibility predicates, the
// resolve, the blend, and the matrix dispatch are the shared definitions;
// what is here is this front end's view of the packet and its call sites.

// Skin tables (simdKernels.*, dualQuat.*, solvers.cpp, pointFrame.cpp).

// The chain bodies' point type (rigExecEvalCore/chain.h).
struct RrGeoChainMath {
    using Vec3f = RrVec3f;
};

bool
RrGeoPointBitsEqual(const std::vector<RrVec3f> &a,
                    const std::vector<RrVec3f> &b)
{
    return eval::PointsBitsEqualBody(a.data(), a.size(), b.data(), b.size());
}
RrGeoMoverStatus
RrGeoStatusForParameters(const RrGeoMoverParameters &parameters,
                         const std::string &moverPath)
{
    RrGeoMoverStatus status;
    if (!parameters.enabled) {
        status.state = "disabled";
    } else if (parameters.valid) {
        status.state = "ok";
    } else {
        status.state = "moverFailed";
        status.firstBadAddress = moverPath;
    }
    return status;
}

} // namespace

struct RrGeometryScratch {
    struct Chunk {
        int begin = 0;
        int end = 0;
        std::vector<int32_t> key;
        bool ok = false;
    };
    struct Revision {
        // A Range blend shape's op: per channel, the vertex groups its
        // samples reach, from the file's chunk keys.
        std::vector<std::vector<uint32_t>> blendChannelGroups;
        std::map<std::tuple<uint32_t, bool, uint8_t>,
                 const RigExecWireExternalDeclaredInput *>
            leafSites;
        mutable RigExecSurfaceKernelCache<RrVec3f, RrVec3r> surfaceCache;
        RrGeoMoverParameters parameters;
        RrGeoWeightPacket nativePacketCache;
        std::shared_ptr<const RrGeoWeightPacket::Arrays> currentPhaseArrays;
        RrGeoMoverStatus status;
        bool ran = false;
        bool created = true;
        bool executed = false;
        std::vector<RrVec3f> output;
        int currentSource = -1;
        // The copy of the points a pass-through publication carried, and the
        // content version RevisionDone and ChainDirty key the points by.
        std::vector<RrVec3f> passedPoints;
        uint64_t doneVersion = 0;
        bool influencesValid = false;
        std::vector<Chunk> chunks;
        // The chunks carry influence keys (RigExecFormatIsKeyedRevision): a
        // Range skin.
        bool chunked = false;
        // The revision's op (RrGeoOp), Open state.
        int op = -1;
        // Open state: the chain has vertex groups, which its op chain members
        // write, group g per range step. Every file revision is Range
        // (RigExecFormatIsRangeRevision); only a chain without groups has
        // none to write.
        bool rangeRole = false;
        // Open state (RigExecFormatGroupWriters), per chain group: whether
        // this revision publishes it, and the chain index of the last earlier
        // revision that does, -1 for the base.
        std::vector<char> groupWritten;
        std::vector<int> enteringWriter;
        // The RevisionOut slot of group 0: chunk_base.
        int64_t groupSlotBase = 0;
        // The rest points and smoothing weights its op's lookups last lent.
        std::vector<RrVec3f> lookedUpRest;
        // The rest and live cages its lattice op's lookups last lent.
        std::array<std::vector<RrVec3f>, 2> lookedUpCages;
        std::vector<float> lookedUpSmoothWeights;
        // A whole member's per-frame settings: topology counts, indices,
        // mush edges, lattice divisions and interpolations; grid origin,
        // spacing and mask.
        std::array<std::vector<int>, 5> lookedUpInts;
        std::array<std::vector<float>, 3> lookedUpFloats;
        // A wrinkle's settings and pin points its op's lookups last lent.
        std::vector<RigExecReal> lookedUpSettings;
        std::vector<int> lookedUpPins;
        // A wire op's rest and live curves, order, knots, bind coordinates
        // and driver and base weights.
        std::array<std::vector<RrVec3f>, 2> lookedUpCurves;
        std::vector<int> lookedUpOrder;
        std::vector<RigExecReal> lookedUpKnots;
        std::vector<std::vector<float>> lookedUpNarrowed;
        std::vector<RrVec2f> lookedUpBinds;
        std::array<std::vector<float>, 2> lookedUpWireWeights;
        // A surface projection's surface and mask.
        std::vector<RrVec3f> lookedUpSurface;
        std::vector<float> lookedUpMask;
        // A ribbon's bind coordinates.
        std::vector<RrVec2f> lookedUpBind;
        // Per chain group (pointBlocks.h): its publication. Only written
        // groups are ever published; each owns two buffers sized at Open.
        std::vector<RigExecGroupState<RrVec3f>> groups;
        // The join's or fuse's last publication: the content id of each
        // group of the version this revision leaves.
        std::vector<RigExecGroupSource> groupIds;
        mutable std::vector<std::vector<RrVec3f>> bindingGathers;
        mutable std::vector<std::vector<RrVec3f>> sampleGathers;
        mutable std::vector<std::vector<RrVec3f>> leafGathers;
        const RigExecWireExternalDeclaredInput *leafSiteBase = nullptr;
        // The written groups whose kernel refused after an Applies
        // acceptance this run (an invariant violation; they passed
        // through). Written by the join.
        uint32_t rangeRefusals = 0;
        // A cycle set aside one of its group slots or its join or fuse (the
        // program's excluded set, applied before each run): every reader of
        // a version past it reads the base groups, `currentSource` -1, and
        // its join or fuse publishes the base (native rangeSetAside).
        bool rangeSetAside = false;
        eval::RevisionAcceptance acceptance = eval::RevisionAcceptance::Refuses;
        float defaultWeight = 0.0f;
        size_t precedingCount = 0;
        RrGeoWeightPacket currentPhasePacket;
        RrRetainedArray<float> weightField;
        bool weightFieldPublished = false;
        // As GeomRevision's: the content version the RevisionPacket key
        // carries for `weightField`, bumped exactly when its bytes move;
        // and the packet arrays `weightField` was last resolved from at
        // `weightFieldCount` points, held so that an equal handle out of
        // RrGeoStorePacket is an equal packet (it allocates new arrays
        // whenever the packet differs from its cache).
        uint64_t weightFieldVersion = 0;
        std::shared_ptr<const RrGeoWeightPacket::Arrays> weightFieldArrays;
        size_t weightFieldCount = 0;
        std::vector<float> resolveScratch;
        std::string resultStatus;
        // Per entry of the wire revision's point_bindings, the chain
        // version its assembly read: null where the binding answered
        // nothing and the site reads its resolved input. Sized at Open,
        // filled by each assembly before any site reads it.
        std::vector<const std::vector<RrVec3f> *> phasedPoints;
        // The stage reads the assembly makes, resolved at Open. Per
        // mover-relative attribute, its property node (0: none); per
        // binding handle, its path. Per time (0 live, 1 rest) and read,
        // its path-read row (-1: none, the site reads its fallback); and
        // each shader dial's live row.
        std::array<uint32_t, RrGeoAttrCount> attrPath{};
        std::array<std::array<int32_t, RrGeoAttrCount>, 2> attrRead;
        std::array<uint32_t, RrGeoBindCount> bindingPath{};
        std::array<std::array<int32_t, RrGeoBindCount>, 2> bindingRead;
        std::vector<int32_t> dialRead;
        Revision()
        {
            for (std::array<int32_t, RrGeoAttrCount> &rows : attrRead) {
                rows.fill(-1);
            }
            for (std::array<int32_t, RrGeoBindCount> &rows : bindingRead) {
                rows.fill(-1);
            }
        }
    };
    struct Chain {
        // The base points: the target's points input when the file lists
        // one (baseSlot), else the ones the bake captured, converted at
        // Open (staticBase). haveBase is false when the file holds none.
        int32_t baseSlot = -1;
        std::vector<RrVec3f> sampleMissingBase;
        std::vector<RrVec3f> staticBase;
        bool haveBase = false;
        bool sampleHaveBase = false;
        std::vector<RrVec3f> sampledBase;
        std::vector<RrVec3f> lastBase;
        bool haveResult = false;
        RrRetainedArray<RrVec3f> result;
        std::string resultStatus;
        std::vector<RrVec3f> spare;
        // ChainInput, ChainBase and ChainPoints content versions, each
        // bumped exactly when its array's bytes move. ChainInput's moves at
        // publication, against `publishedInput`, the sampled base it last
        // published; `sampledMoved` says a prologue wrote `sampledBase`
        // since (RrGeometryPublishChainInputs).
        uint64_t inputVersion = 0, baseVersion = 0, resultVersion = 0;
        std::vector<RrVec3f> publishedInput;
        bool sampledMoved = false;
        bool scheduleDirty = true;
        // A chain with vertex groups (Open state): G + 1 group bounds, the
        // last the chain's count at the bake; empty for a chain without.
        std::vector<int> groupBounds;
        // The base as groups (ChainInputs, the one writer): refs into
        // `baseOwner`, each version bumped exactly when its bytes move.
        std::shared_ptr<const std::vector<RrVec3f>> baseOwner;
        std::vector<RigExecGroupState<RrVec3f>> baseGroups;
        std::vector<RigExecGroupSource> resultIds;
        std::vector<RrVec3f> finalGather;
        std::vector<Revision> revisions;
        uint32_t createdCount = 0;
        uint32_t scheduleCount = 0;
    };
    struct Derived {
        std::vector<RrVec3f> base;
        bool haveBase = false;
        bool sampleHaveBase = false;
        std::vector<RrVec3f> sampledBase;
        std::vector<RrVec3f> lastBase;
        Revision revision;
        RrRetainedArray<RrVec3f> result;
        std::vector<RrVec3f> spare;
        // DerivedOut's content version of `result`.
        uint64_t resultVersion = 0;
        bool haveResult = false;
        bool baseDirty = false;
        uint32_t createdCount = 0;
        uint32_t scheduleCount = 0;
        // A derived node's widths, topology or dials, read this run.
        std::vector<float> widths;
        std::vector<int> counts, indices;
        std::vector<double> dials;
    };

    // The program's path-read table (RrProgram::pathReads), whose read rows
    // the prologue evaluates and whose rows the resolved reads index.
    const RrProgram *program = nullptr;
    const std::vector<RrPathRead> *pathReads = nullptr;
    // Per chain, per revision (blendSources) or derived target
    // (derivedBlendSources), per binding channel, per sample: a sparse
    // sample's offsets and point indices reads at Default (path and rest
    // row, resolved at Open) and the input slots they walk.
    struct SparseSource {
        uint32_t offsetsPath = 0;
        int32_t offsetsRow = -1;
        uint32_t indicesPath = 0;
        int32_t indicesRow = -1;
        std::vector<uint32_t> slots;
    };
    using SampleSources = std::vector<std::vector<SparseSource>>;
    std::vector<std::vector<SampleSources>> blendSources;
    std::vector<std::vector<SampleSources>> derivedBlendSources;
    // The same shape for the dense points each sample consumed at the bake
    // time, converted at Open, one vector per pool entry: noPoints for a
    // sparse sample or one the file holds no points for.
    using SamplePoints = std::vector<std::vector<const std::vector<RrVec3f> *>>;
    std::vector<std::vector<SamplePoints>> blendPoints;
    std::vector<std::vector<SamplePoints>> derivedBlendPoints;
    std::map<uint32_t, std::vector<RrVec3f>> blendPointPool;
    std::vector<RrVec3f> noPoints;
    std::vector<Chain> chains;
    std::vector<Derived> derived;
    // Per RevisionOut slot (chunk id), the chain and revision owning it, as
    // the file's chunk bases lay them out; Open state. {-1, -1}: none.
    std::vector<std::pair<int32_t, int32_t>> chunkOwner;

    // The sample point tables point into noPoints and blendPointPool, so
    // the scratch never moves or copies.
    RrGeometryScratch() = default;
    RrGeometryScratch(const RrGeometryScratch &) = delete;
    RrGeometryScratch &operator=(const RrGeometryScratch &) = delete;
};

namespace {

RrGeometryScratch *
RrGeoScratch(RrProgram *program)
{
    return static_cast<RrGeometryScratch *>(program->geo.get());
}

// The chain, revision and chunk index owning RevisionOut slot \p slot, from
// the Open table; false for a slot no revision owns.
bool
RrGeoChunkOwner(const RrProgram *program, const RrGeometryScratch &scratch,
                uint32_t slot, size_t *chain, size_t *revision, size_t *part)
{
    if (slot >= scratch.chunkOwner.size() ||
        scratch.chunkOwner[slot].first < 0) {
        return false;
    }
    *chain = size_t(scratch.chunkOwner[slot].first);
    *revision = size_t(scratch.chunkOwner[slot].second);
    *part =
        size_t(slot) -
        size_t(
            program->geometry->chains[*chain].revisions[*revision].chunkBase);
    return true;
}

// What RrGeoGroupAt answers for a group the chain does not have.
// Constant-initialized, so no reader meets an initialization guard.
const RigExecPointsRef<RrVec3f> kRrNoGroup{};

RigExecGroupSource
RrGeoSource(int64_t slot, uint64_t version)
{
    RigExecGroupSource source;
    source.slot = slot;
    source.version = version;
    return source;
}

// Group \p g of version \p version of \p chain (0 the base; v what revision
// v - 1 left; RigExecBakedGroupAt): the ref the last revision before
// \p version that writes g published, and its content id in \p id when
// given; the base group when none does, or when a revision set aside lies
// between that writer and \p version.
const RigExecPointsRef<RrVec3f> &
RrGeoGroupAt(const RrGeometryScratch::Chain &chain, size_t version, size_t g,
             RigExecGroupSource *id)
{
    // EvalCore's one writer resolution (rigExecEvalCore/chain.h); the
    // enteringWriter table Open recorded agrees with it by construction.
    return eval::ChainGroupAt<RrVec3f>(
        chain.revisions.size(), version, g,
        [&chain](size_t revision, size_t group) {
            return group < chain.revisions[revision].groupWritten.size() &&
                   chain.revisions[revision].groupWritten[group] != 0;
        },
        [&chain](size_t revision) {
            return chain.revisions[revision].rangeSetAside;
        },
        [&chain](size_t group, const RigExecPointsRef<RrVec3f> &none)
            -> const RigExecPointsRef<RrVec3f> & {
            return group < chain.baseGroups.size()
                       ? chain.baseGroups[group].published
                       : none;
        },
        [&chain](size_t writer, size_t group,
                 const RigExecPointsRef<RrVec3f> &none)
            -> const RigExecPointsRef<RrVec3f> & {
            const auto &groups = chain.revisions[writer].groups;
            return group < groups.size() ? groups[group].published : none;
        },
        [&chain](size_t group) {
            return RrGeoSource(-1 - int64_t(group),
                               group < chain.baseGroups.size()
                                   ? chain.baseGroups[group].version
                                   : 0);
        },
        [&chain](size_t writer, size_t group) {
            const auto &rev = chain.revisions[writer];
            return RrGeoSource(
                rev.groupSlotBase + int64_t(group),
                group < rev.groups.size() ? rev.groups[group].version : 0);
        },
        id, kRrNoGroup);
}

// ChainInputs, the base groups' one writer: refs into one shared copy of
// `lastBase`, each version bumped exactly when its group's bytes move (or on
// its first publication since a reset).
void
RrGeoPublishBaseGroups(RrGeometryScratch::Chain *chain)
{
    // EvalCore's one publication body (rigExecEvalCore/chain.h); the
    // owner copy and its reads stay in this adapter's types. Playback
    // binds the recorded bounds and never recomputes them.
    eval::PublishBaseGroupsBody<RrVec3f>(
        chain->groupBounds, true, chain->baseGroups, chain->baseOwner,
        [chain] {
            return std::make_shared<const std::vector<RrVec3f>>(
                chain->lastBase);
        },
        [](const std::shared_ptr<const std::vector<RrVec3f>> &owner) {
            return owner->data();
        },
        [](const std::shared_ptr<const std::vector<RrVec3f>> &owner) {
            return owner->size();
        });
}

// Base group \p g passed through into \p state: what a set-aside group slot
// publishes, the version every reader past it resolves to.
void
RrGeoPassBaseGroup(const RrGeometryScratch::Chain &chain, size_t g,
                   RigExecGroupState<RrVec3f> *state)
{
    const RigExecGroupState<RrVec3f> &base = chain.baseGroups[g];
    RigExecPublishPassedGroup(state, base.published,
                              RrGeoSource(-1 - int64_t(g), base.version));
}

const std::vector<RrVec3f> *
RrGeoGatherVersion(const RrGeometryScratch::Chain &chain, size_t version,
                   std::vector<RrVec3f> &gather)
{
    const size_t groups = chain.groupBounds.size() - 1;
    bool base = true;
    for (size_t g = 0; g < groups && base; ++g) {
        RigExecGroupSource id;
        RrGeoGroupAt(chain, version, g, &id);
        base = id.slot < 0;
    }
    if (base) {
        return &chain.lastBase;
    }
    gather.clear();
    for (size_t g = 0; g < groups; ++g) {
        RigExecGroupSource id;
        const RigExecPointsRef<RrVec3f> &ref =
            RrGeoGroupAt(chain, version, g, &id);
        if (ref.count > 0 && ref.data) {
            gather.insert(gather.end(), ref.data, ref.data + ref.count);
        }
    }
    return &gather;
}

// One stage read an assembler makes, resolved at Open: the attribute's path
// id (0 when the file names none), its path-read row at the site's time
// (-1: none, so the site reads its fallback), and whether that time is the
// rest (Default) one.
struct RrGeoRead {
    uint32_t path = 0;
    int32_t row = -1;
    bool rest = false;
    const RrGeometryScratch::Revision *owner = nullptr;
};

// Mover-relative attribute \p attr of revision \p rev, read at the rest
// time when \p rest, else live.
RrGeoRead
RrGeoAttrRead(const RrGeometryScratch::Revision &rev, RrGeoAttr attr,
              bool rest = false)
{
    RrGeoRead read;
    read.path = rev.attrPath[size_t(attr)];
    read.row = rev.attrRead[rest ? 1 : 0][size_t(attr)];
    read.rest = rest;
    read.owner = &rev;
    return read;
}

// Binding handle \p which of revision \p rev.
RrGeoRead
RrGeoBindingRead(const RrGeometryScratch::Revision &rev, RrGeoBinding which,
                 bool rest = false)
{
    RrGeoRead read;
    read.path = rev.bindingPath[size_t(which)];
    read.row = rev.bindingRead[rest ? 1 : 0][size_t(which)];
    read.rest = rest;
    read.owner = &rev;
    return read;
}

std::optional<RrPathValue>
RrGeoPathRead(const RrGeometryScratch *scratch, const RrGeoRead &read,
              int expected = -1)
{
    const auto *row =
        read.row < 0 ? nullptr : &(*scratch->pathReads)[size_t(read.row)];
    RrPathValue value = row ? row->value : RrPathValue();
    if (expected < 0 && row && row->read && row->read->read)
        expected = int(row->read->read->tag);
    if (read.owner) {
        auto site = read.owner->leafSites.find(
            {read.path, read.rest, uint8_t(expected)});
        if (site == read.owner->leafSites.end() &&
            expected == int(RigExecWireInputTag::Double)) {
            const auto floatSite = read.owner->leafSites.find(
                {read.path, read.rest, uint8_t(RigExecWireInputTag::Float)});
            if (floatSite != read.owner->leafSites.end() &&
                floatSite->second->allowFloatToDouble)
                site = floatSite;
        }
        if (site != read.owner->leafSites.end() &&
            !RigExecFormatIsArrayTag(site->second->read->tag)) {
            if (read.rest && row && !row->read &&
                site->second->flavour == fb::ExternalInputFlavour::Raw) {
                const auto &walk = site->second->read->walk;
                const bool authored =
                    !walk.empty() &&
                    scratch->program->inputState.slotAuthored[walk.front()] !=
                        0;
                if (!authored)
                    return value;
            }
            RrWireValue current;
            if (!RrReadExternalScalar(scratch->program, *site->second,
                                      &current))
                return std::nullopt;
            RrPathValueFromWire(site->second->read->tag, current, &value);
            return value;
        }
    }
    if (!row)
        return std::nullopt;
    if (row->read && row->read->read &&
        !RigExecFormatIsArrayTag(row->read->read->tag))
        RrPathValueFromRead(
            *row->read, RrReadPathScalar(scratch->program, *row->read), &value);
    return value;
}

RrGeoWeightPacket
RrGeoStorePacket(const RrProgram *program, const RrWeightPacket &packet,
                 RrGeoWeightPacket *cache = nullptr)
{
    RrGeoWeightPacket out;
    out.representation = program->TextOrEmpty(packet.representation);
    out.rangePolicy = program->TextOrEmpty(packet.rangePolicy);
    if (cache && cache->representation == out.representation &&
        cache->rangePolicy == out.rangePolicy &&
        std::memcmp(&cache->defaultWeight, &packet.defaultWeight,
                    sizeof(float)) == 0 &&
        cache->valid == packet.valid &&
        cache->Values().size() == packet.values.size() &&
        cache->Indices().size() == packet.indices.size() &&
        (packet.values.empty() ||
         std::memcmp(cache->Values().data(), packet.values.data(),
                     packet.values.size() * sizeof(float)) == 0) &&
        std::equal(cache->Indices().begin(), cache->Indices().end(),
                   packet.indices.begin()))
        return *cache;
    auto arrays = std::make_shared<RrGeoWeightPacket::Arrays>();
    arrays->values = packet.values;
    arrays->indices.assign(packet.indices.begin(), packet.indices.end());
    out.arrays = std::move(arrays);
    out.defaultWeight = packet.defaultWeight;
    out.valid = packet.valid;
    if (cache)
        *cache = out;
    return out;
}

// A typed stage read: the resolved-inputs overlay first (RrInputsOverlay:
// a standing override or a property-chain result, exact type, as
// RigExecResolvedInputs::GetAttribute checks it), then this run's stage
// value (a connection-following scalar evaluated over the input slots, else
// the recorded one), else the fallback. Array sites take the phase
// overlay's points instead of the property results, which carry no arrays.
bool
RrGeoReadBool(const RrGeometryScratch *scratch, const RrGeoRead &at,
              bool fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Bool));
    if (read && read->tag == RrPathValue::Tag::Bool) {
        return read->boolean;
    }
    return fallback;
}

float
RrGeoReadFloat(const RrProgram *program, const RrGeometryScratch *scratch,
               const RrGeoRead &at, float fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Float));
    if (read && read->tag == RrPathValue::Tag::Float) {
        return read->f32;
    }
    return fallback;
}

double
RrGeoReadDouble(const RrProgram *program, const RrGeometryScratch *scratch,
                const RrGeoRead &at, double fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Double));
    if (read && read->tag == RrPathValue::Tag::Double) {
        return read->f64;
    }
    if (read && read->tag == RrPathValue::Tag::Float) {
        return double(read->f32);
    }
    return fallback;
}

std::string
RrGeoReadToken(const RrProgram *program, const RrGeometryScratch *scratch,
               const RrGeoRead &at, const std::string &fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Token));
    if (read && read->tag == RrPathValue::Tag::Token) {
        return program->TextOrEmpty(read->token);
    }
    return fallback;
}

// The storage an array site's read of row \p at answers this run
// (RrPathArray: a static value, or the elements its input slots answer at
// the site's time); null when the row holds no array of the site's type.
template <class T>
const std::vector<T> *
RrGeoArraySource(const RrProgram *program, const RrGeometryScratch *scratch,
                 const RrGeoRead &at)
{
    if (at.owner) {
        const auto site = at.owner->leafSites.find(
            {at.path, at.rest, uint8_t(RrArrayTag<T>::value)});
        if (site != at.owner->leafSites.end()) {
            if (site->second->read->tag != RrArrayTag<T>::value)
                return nullptr;
            // The same sampled slot can serve current and Default reads. Its
            // bake-time default is not the raw Default property's snapshot.
            // The retained path row applies authored-vs-sampled selection exactly.
            if (at.rest &&
                site->second->flavour == fb::ExternalInputFlavour::Raw &&
                at.row >= 0)
                return RrPathArray<T>(program,
                                      (*scratch->pathReads)[size_t(at.row)]);
            return static_cast<const std::vector<T> *>(RrReadExternalArray(
                program, *site->second,
                at.owner->leafGathers[size_t(site->second -
                                             at.owner->leafSiteBase)]));
        }
    }
    return at.row < 0
               ? nullptr
               : RrPathArray<T>(program, (*scratch->pathReads)[size_t(at.row)]);
}

// RrGeoArraySource's elements copied into \p out; empty when it answers none.
template <class T>
void
RrGeoReadArray(const RrProgram *program, const RrGeometryScratch *scratch,
               const RrGeoRead &at, std::vector<T> *out)
{
    if (const std::vector<T> *read =
            RrGeoArraySource<T>(program, scratch, at)) {
        out->assign(read->begin(), read->end());
        return;
    }
    out->clear();
}

void
RrGeoReadVec3fArray(const RrProgram *program, const RrGeometryScratch *scratch,
                    const RrGeoRead &at, const std::vector<RrVec3f> *overlay,
                    std::vector<RrVec3f> *out)
{
    if (overlay) {
        *out = *overlay;
        return;
    }
    RrGeoReadArray(program, scratch, at, out);
}

void
RrGeoReadIntArray(const RrProgram *program, const RrGeometryScratch *scratch,
                  const RrGeoRead &at, std::vector<int> *out)
{
    RrGeoReadArray(program, scratch, at, out);
}

void
RrGeoReadFloatArray(const RrProgram *program, const RrGeometryScratch *scratch,
                    const RrGeoRead &at, std::vector<float> *out)
{
    RrGeoReadArray(program, scratch, at, out);
}

void
RrGeoReadVec2fArray(const RrProgram *program, const RrGeometryScratch *scratch,
                    const RrGeoRead &at, std::vector<RrVec2f> *out)
{
    RrGeoReadArray(program, scratch, at, out);
}

void
RrGeoReadDoubleArray(const RrProgram *program, const RrGeometryScratch *scratch,
                     const RrGeoRead &at, std::vector<RigExecReal> *out)
{
    out->clear();
    if (const std::vector<double> *read =
            RrGeoArraySource<double>(program, scratch, at))
        for (const double v : *read)
            out->push_back(RigExecToReal(v));
}

RrVec3i
RrGeoReadVec3i(const RrGeometryScratch *scratch, const RrGeoRead &at,
               const RrVec3i &fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Vec3i));
    if (read && read->tag == RrPathValue::Tag::Vec3i) {
        return RrVec3i(read->vec3i[0], read->vec3i[1], read->vec3i[2]);
    }
    return fallback;
}

// A float3 site: the value read through a Vec3f leaf, or a static value
// the bake stored widened, narrowed back exactly.
RrVec3f
RrGeoReadVec3f(const RrGeometryScratch *scratch, const RrGeoRead &at,
               const RrVec3f &fallback)
{
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Vec3f));
    if (read && read->tag == RrPathValue::Tag::Vec3d) {
        return RrVec3f(float(read->vec[0]), float(read->vec[1]),
                       float(read->vec[2]));
    }
    return fallback;
}

// A matrix4d site, falling back to the identity.
RrMat4r
RrGeoReadMatrix(const RrGeometryScratch *scratch, const RrGeoRead &at)
{
    RrMat4r m(1.0);
    const auto read =
        RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Matrix4d));
    if (read && read->tag == RrPathValue::Tag::Matrix4d) {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                m[size_t(i)][j] =
                    rigExec::RigExecToReal(read->matrix[size_t(i * 4 + j)]);
            }
        }
    }
    return m;
}

int
RrGeoReadInt(const RrGeometryScratch *scratch, const RrGeoRead &at,
             int fallback)
{
    const auto read = RrGeoPathRead(scratch, at, int(RigExecWireInputTag::Int));
    if (read && read->tag == RrPathValue::Tag::Int) {
        return int(read->i32);
    }
    return fallback;
}

// Resolves revision \p wire's stage reads into \p rev at Open. A
// mover-relative attribute is the property node of that name under the
// revision's mover prim (none without a mover prim); every read is its
// path's row at the site's time, none for path 0.
void
RrGeoResolveReads(
    const std::vector<RrPathRead> &table,
    const std::map<std::pair<uint32_t, int>, uint32_t> &properties,
    const RigExecWireRevision &wire, RrGeometryScratch::Revision *rev)
{
    rev->leafSiteBase = wire.leafSites.data();
    rev->leafGathers.assign(wire.leafSites.size(), {});
    rev->bindingGathers.assign(wire.pointBindings.size(), {});
    size_t samples = 0;
    for (const RigExecWireBlendChannel &channel : wire.blendChannels)
        samples += channel.samples.size();
    rev->sampleGathers.assign(samples, {});
    rev->leafSites.clear();
    for (const auto &site : wire.leafSites)
        rev->leafSites.emplace(
            std::make_tuple(site.path,
                            site.time == fb::ExternalInputTime::AtDefault,
                            uint8_t(site.read->tag)),
            &site);
    const auto row = [&](uint32_t path, bool rest) {
        return path == 0 ? int32_t(-1) : RrFindPathReadRow(table, path, rest);
    };
    for (int a = 0; a < RrGeoAttrCount; ++a) {
        uint32_t path = 0;
        if (wire.moverPrim != 0) {
            const auto found =
                properties.find(std::make_pair(wire.moverPrim, a));
            if (found != properties.end()) {
                path = found->second;
            }
        }
        rev->attrPath[size_t(a)] = path;
        rev->attrRead[0][size_t(a)] = row(path, false);
        rev->attrRead[1][size_t(a)] = row(path, true);
    }
    const RigExecWireRevisionBinding &binding = *wire.binding;
    const uint32_t handles[RrGeoBindCount] = {
        binding.topologyCounts,   binding.topologyIndices,
        binding.cagePoints,       binding.surfacePoints,
        binding.bindCoords,       binding.driverCurvePoints,
        binding.driverCurveOrder, binding.driverCurveKnots,
        binding.widths,
    };
    for (int b = 0; b < RrGeoBindCount; ++b) {
        rev->bindingPath[size_t(b)] = handles[b];
        rev->bindingRead[0][size_t(b)] = row(handles[b], false);
        rev->bindingRead[1][size_t(b)] = row(handles[b], true);
    }
    rev->dialRead.clear();
    for (const uint32_t dial : wire.shaderDials) {
        rev->dialRead.push_back(row(dial, false));
    }
}

// Adds to \p slots, once each, the input slots an array read of \p rev
// walks: path-read row \p row's, and every leaf site's at \p path.
void
RrGeoArrayReadSlots(const std::vector<RrPathRead> &table,
                    const RrGeometryScratch::Revision &rev, uint32_t path,
                    int32_t row, std::vector<uint32_t> *slots)
{
    const auto add = [slots](const RigExecWireInput *read) {
        if (!read || !RigExecFormatIsArrayTag(read->tag)) {
            return;
        }
        for (const uint32_t slot : read->walk) {
            if (std::find(slots->begin(), slots->end(), slot) == slots->end()) {
                slots->push_back(slot);
            }
        }
    };
    if (row >= 0 && size_t(row) < table.size()) {
        const RrPathRead &entry = table[size_t(row)];
        add(entry.read ? entry.read->read.get() : nullptr);
    }
    if (path == 0) {
        return;
    }
    for (const auto &[identity, site] : rev.leafSites) {
        if (std::get<0>(identity) == path) {
            add(site->read.get());
        }
    }
}

// Marks the input slots revision \p rev's topology reads walk
// (RrInputsMarkTopology): its skin's joint indices, its mesh's face counts
// and indices, and its driver curve's order and knots, live and at rest.
void
RrGeoMarkTopologySlots(RrProgram *program,
                       const RrGeometryScratch::Revision &rev)
{
    std::vector<uint32_t> slots;
    const auto read = [&](uint32_t path) {
        if (path == 0) {
            return;
        }
        for (const bool rest : {false, true}) {
            RrGeoArrayReadSlots(
                program->pathReads, rev, path,
                RrFindPathReadRow(program->pathReads, path, rest), &slots);
        }
    };
    read(rev.attrPath[size_t(RrGeoAttrJointIndices)]);
    for (const RrGeoBinding binding :
         {RrGeoBindTopologyCounts, RrGeoBindTopologyIndices,
          RrGeoBindDriverCurveOrder, RrGeoBindDriverCurveKnots}) {
        read(rev.bindingPath[size_t(binding)]);
    }
    for (const uint32_t slot : slots) {
        RrInputsMarkTopology(program, slot);
    }
}

// The Raw leaf site at Default that \p rev declares for \p attribute
// (".offsets" or ".pointIndices") of blend shape \p shape, the read the
// sparse assembly makes: its path and rest row, or path 0 and row -1 when
// \p rev declares none. Spells paths, so Open alone calls it.
std::pair<uint32_t, int32_t>
RrGeoSparseSourceRead(const RigExecWireFile &file,
                      const std::vector<RrPathRead> &table,
                      const RrGeometryScratch::Revision &rev,
                      const std::string &shape, const char *attribute,
                      uint8_t tag)
{
    const std::string path = shape + attribute;
    for (const auto &[identity, site] : rev.leafSites) {
        if (!std::get<1>(identity) || std::get<2>(identity) != tag ||
            site->flavour != fb::ExternalInputFlavour::Raw) {
            continue;
        }
        if (RigExecFormatPathText(file, site->path) != path) {
            continue;
        }
        return {site->path, RrFindPathReadRow(table, site->path, true)};
    }
    return {0, -1};
}

} // namespace

const void *
RrGeoGroupPointsAt(const RrProgram *program, size_t chain, size_t version,
                   size_t g)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || chain >= scratch->chains.size() ||
        version > scratch->chains[chain].revisions.size())
        return nullptr;
    return RrGeoGroupAt(scratch->chains[chain], version, g, nullptr).data;
}

bool
RrGeoAdoptOpStored(RrProgram *program, uint32_t revision, std::string *error)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    if (!scratch || !program->geometry ||
        revision >= program->geometry->revisionIndex.size()) {
        if (error)
            *error = "op nodes: revision " + std::to_string(revision) +
                     " is not in the program";
        return false;
    }
    const auto &index = program->geometry->revisionIndex[revision];
    RrGeometryScratch::Revision &rev =
        scratch->chains[size_t(index.first)].revisions[size_t(index.second)];
    rev.parameters.enabled = true;
    rev.parameters.valid = true;
    rev.influencesValid = true;
    rev.status = RrGeoStatusForParameters(rev.parameters, std::string());
    rev.acceptance = eval::RevisionAcceptance::Applies;
    return true;
}

bool
RrStoreChainGroup(RrProgram *program, const eval::OpHostOutput &output,
                  uint32_t g, const void *elements, size_t count,
                  std::string *error)
{
    const auto fail = [&](const std::string &why) {
        if (error)
            *error = "revision " + std::to_string(output.object) + why;
        return false;
    };
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    const auto &geo = *program->geometry;
    if (!scratch || output.object >= geo.revisionIndex.size())
        return fail(" is not in the program");
    const auto &entry = geo.revisionIndex[output.object];
    RrGeometryScratch::Chain &chain = scratch->chains[size_t(entry.first)];
    const size_t r = size_t(entry.second);
    auto &revision = chain.revisions[r];
    if (g >= revision.groups.size() || g >= revision.groupWritten.size() ||
        !revision.groupWritten[g] || g + 1 >= chain.groupBounds.size())
        return fail(" writes no group " + std::to_string(g));
    if (count != size_t(chain.groupBounds[g + 1] - chain.groupBounds[g]))
        return fail(" is given " + std::to_string(count) +
                    " points for group " + std::to_string(g));
    const auto *points = static_cast<const RrVec3f *>(elements);
    RigExecGroupState<RrVec3f> &state = revision.groups[g];
    state.ok = true;
    RigExecGroupSource from;
    const RigExecPointsRef<RrVec3f> &entering =
        RrGeoGroupAt(chain, r, g, &from);
    if (RigExecPointsBitsEqual(entering.data, entering.count, points, count)) {
        RigExecPublishPassedGroup(&state, entering, from);
        return true;
    }
    const int k = RigExecGroupScratch(&state, count);
    std::copy(points, points + count, state.own[size_t(k)]->begin());
    RigExecPublishOwnGroup(&state, k);
    return true;
}

bool
RrGeoRevisionChainHasBase(const RrProgram *program, size_t revision)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || !program->geometry ||
        revision >= program->geometry->revisionIndex.size())
        return false;
    const size_t chain =
        size_t(program->geometry->revisionIndex[revision].first);
    return chain < scratch->chains.size() &&
           scratch->chains[chain].sampleHaveBase;
}

const void *
RrGeoFinalGroupPoints(const RrProgram *program, size_t chain, size_t g)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || chain >= scratch->chains.size())
        return nullptr;
    const RrGeometryScratch::Chain &c = scratch->chains[chain];
    return RrGeoGroupAt(c, c.revisions.size(), g, nullptr).data;
}

bool
RrGeometryRangeRoleForTesting(const RrProgram *program,
                              const std::string &moverPath, bool *rangeRole,
                              bool *ownSource)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || !rangeRole || !ownSource) {
        return false;
    }
    const RigExecWireDomainGeometry &geo = *program->geometry;
    for (size_t c = 0; c < geo.chains.size() && c < scratch->chains.size();
         ++c) {
        const auto &revisions = geo.chains[c].revisions;
        for (size_t r = 0;
             r < revisions.size() && r < scratch->chains[c].revisions.size();
             ++r) {
            if (program->TextOrEmpty(revisions[r].moverPath) != moverPath) {
                continue;
            }
            const auto &rev = scratch->chains[c].revisions[r];
            *rangeRole = rev.rangeRole;
            *ownSource = rev.currentSource == int(r);
            return true;
        }
    }
    return false;
}

bool
RrGeometrySizeScratch(RrProgram *program, std::string *error)
{
    auto scratch = std::make_shared<RrGeometryScratch>();
    const RigExecWireDomainGeometry &geo = *program->geometry;
    RrStore &store = program->store;
    const RrStatic &statics = program->statics;
    if (!statics.file) {
        if (error) {
            *error = "geometry sizing needs the opened file";
        }
        return false;
    }
    const RigExecWireFile &file = *statics.file;

    // The property node of each mover-relative attribute, by (prim,
    // attribute). The validator holds every property under a prim and one
    // node per (parent, name, kind).
    std::map<std::pair<uint32_t, int>, uint32_t> properties;
    {
        std::map<std::string, int> wanted;
        for (int a = 0; a < RrGeoAttrCount; ++a) {
            wanted.emplace(RrGeoAttrNames[a], a);
        }
        std::vector<int> attrOfName(file.names.size(), -1);
        for (size_t n = 0; n < file.names.size(); ++n) {
            const auto found = wanted.find(file.names[n]);
            if (found != wanted.end()) {
                attrOfName[n] = found->second;
            }
        }
        for (size_t i = 1; i < file.paths.size(); ++i) {
            const RigExecWirePathNode &node = file.paths[i];
            if (node.kind() != RigExecWirePathKind::Property ||
                node.name() >= attrOfName.size() ||
                attrOfName[node.name()] < 0) {
                continue;
            }
            properties.emplace(
                std::make_pair(node.parent(), attrOfName[node.name()]),
                uint32_t(i));
        }
    }

    scratch->chains.resize(geo.chains.size());
    for (size_t c = 0; c < geo.chains.size(); ++c) {
        const RigExecWireChain &chain = geo.chains[c];
        RrGeometryScratch::Chain &out = scratch->chains[c];
        out.revisions.resize(chain.revisions.size());
        const size_t groups = RigExecFormatChainGroups(file, c);
        std::vector<std::vector<char>> written;
        std::vector<std::vector<int>> entering;
        if (groups > 0) {
            RigExecFormatGroupWriters(file, c, &written, &entering);
            for (const RigExecWireRevision &wire : chain.revisions) {
                if (RigExecFormatIsRangeRevision(wire) &&
                    wire.chunks.size() == groups) {
                    for (const RigExecWireChunk &chunk : wire.chunks) {
                        out.groupBounds.push_back(chunk.begin);
                    }
                    out.groupBounds.push_back(wire.chunks.back().end);
                    break;
                }
            }
            if (out.groupBounds.size() != groups + 1 ||
                written.size() != chain.revisions.size() ||
                entering.size() != chain.revisions.size()) {
                if (error) {
                    *error = "geometry chain's vertex groups do not match "
                             "its revisions";
                }
                return false;
            }
            out.baseGroups.resize(groups);
        }
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            const RigExecWireRevision &wire = chain.revisions[r];
            if (!RrGeoOpName(wire.op)) {
                if (error) {
                    *error = "geometry references unknown revision op " +
                             std::to_string(wire.op);
                }
                return false;
            }
            RrGeometryScratch::Revision &rev = out.revisions[r];
            const size_t id = size_t(geo.chainRevisionBegin[c] + int(r));
            if (id >= store.revisionPublish.size()) {
                if (error) {
                    *error = "geometry revision index out of range";
                }
                return false;
            }
            // Every revision runs as op chain members, which Build gives the
            // Range role; the chain tail's join knows no other.
            if (!RigExecFormatIsRangeRevision(wire)) {
                if (error) {
                    *error = "geometry revision runs as no op chain";
                }
                return false;
            }
            rev.chunked = RigExecFormatIsKeyedRevision(wire);
            rev.op = int(wire.op);
            rev.chunks.resize(wire.chunks.size());
            for (size_t k = 0; k < wire.chunks.size(); ++k) {
                RrGeometryScratch::Chunk &chunk = rev.chunks[k];
                chunk.begin = wire.chunks[k].begin;
                chunk.end = wire.chunks[k].end;
                chunk.key = wire.chunks[k].key;
            }
            // The first revision naming a slot owns it, as a scan in chain
            // and revision order would find it.
            for (size_t k = 0; wire.chunkBase >= 0 && k < wire.chunks.size();
                 ++k) {
                const size_t slot = size_t(wire.chunkBase) + k;
                if (slot >= scratch->chunkOwner.size()) {
                    scratch->chunkOwner.resize(slot + 1, {-1, -1});
                }
                if (scratch->chunkOwner[slot].first < 0) {
                    scratch->chunkOwner[slot] = {int32_t(c), int32_t(r)};
                }
            }
            // In a chain with groups every revision is its own point source
            // from Open on: its groups hold its version. Each written group
            // owns two buffers of its size.
            if (groups > 0) {
                rev.groupWritten = written[r];
                rev.enteringWriter = entering[r];
                if (rev.groupWritten.size() != groups ||
                    rev.enteringWriter.size() != groups) {
                    if (error) {
                        *error = "geometry revision's vertex groups do not "
                                 "match its chain";
                    }
                    return false;
                }
                rev.groupSlotBase = int64_t(wire.chunkBase);
                rev.groups.resize(groups);
                rev.groupIds.assign(groups, RigExecGroupSource());
                for (size_t g = 0; g < groups; ++g) {
                    if (!rev.groupWritten[g]) {
                        continue;
                    }
                    const size_t size = size_t(std::max(
                        0, out.groupBounds[g + 1] - out.groupBounds[g]));
                    for (std::shared_ptr<std::vector<RrVec3f>> &own :
                         rev.groups[g].own) {
                        own = std::make_shared<std::vector<RrVec3f>>(size);
                    }
                }
                rev.currentSource = int(r);
            }
            rev.rangeRole = groups > 0;
            // Export takes a Range smooth's or delta mush's topology only as
            // file constants.
            rev.surfaceCache.PinTopology(
                rev.rangeRole && (wire.op == uint8_t(RrGeoOpSmooth) ||
                                  wire.op == uint8_t(RrGeoOpDeltaMush)));
            rev.blendChannelGroups.clear();
            if (RigExecFormatIsChunkBlend(wire)) {
                rev.blendChannelGroups.resize(wire.blendChannels.size());
                for (size_t k = 0; k < wire.chunks.size(); ++k)
                    for (const int32_t channel : wire.chunks[k].key)
                        if (channel >= 0 &&
                            size_t(channel) < wire.blendChannels.size())
                            rev.blendChannelGroups[size_t(channel)].push_back(
                                uint32_t(k));
            }
            store.revisionPublish[id].weightFieldTarget =
                wire.weightFieldTarget;
            rev.phasedPoints.assign(wire.pointBindings.size(), nullptr);
            RrGeoResolveReads(program->pathReads, properties, wire, &rev);
            RrGeoMarkTopologySlots(program, rev);
        }
    }
    scratch->derived.resize(geo.derivedIndex.size());
    for (size_t d = 0; d < geo.derivedIndex.size(); ++d) {
        const RigExecWireRevision &wire =
            *geo.chains[size_t(geo.derivedIndex[d].first)]
                 .derived[size_t(geo.derivedIndex[d].second)]
                 .revision;
        if (!RrGeoOpName(wire.op)) {
            if (error) {
                *error = "geometry references unknown revision op " +
                         std::to_string(wire.op);
            }
            return false;
        }
        scratch->derived[d].revision.phasedPoints.assign(
            wire.pointBindings.size(), nullptr);
        RrGeoResolveReads(program->pathReads, properties, wire,
                          &scratch->derived[d].revision);
        auto &revision = scratch->derived[d].revision;
        RrGeoMarkTopologySlots(program, revision);
    }

    // The chains' and derived targets' base points, converted once: the
    // file holds the ones the bake captured, the same every run.
    const auto convert = [](const std::vector<RigExecWireVec3f> &points,
                            std::vector<RrVec3f> *out) {
        out->reserve(points.size());
        for (const RigExecWireVec3f &p : points) {
            out->push_back(RrVec3f(p[0], p[1], p[2]));
        }
    };
    // A chain with a base slot reads it every run instead.
    for (size_t c = 0; c < geo.chains.size(); ++c) {
        RrGeometryScratch::Chain &chain = scratch->chains[c];
        const std::vector<RigExecWireVec3f> *base = statics.ChainBase(c);
        chain.haveBase = base != nullptr;
        chain.baseSlot = geo.chains[c].baseSlot;
        if (base && chain.baseSlot < 0) {
            convert(*base, &chain.staticBase);
        }
    }
    for (size_t d = 0; d < geo.derivedIndex.size(); ++d) {
        RrGeometryScratch::Derived &derived = scratch->derived[d];
        const std::vector<RigExecWireVec3f> *base = statics.DerivedBase(d);
        derived.haveBase = base != nullptr;
        if (base) {
            convert(*base, &derived.base);
        }
    }

    // Each sparse sample's two source reads, resolved once against the
    // revision that assembles it; the slots they walk are topology.
    const auto sourcesOf = [&](const RigExecWireRevision &wire,
                               const RrGeometryScratch::Revision *rev) {
        RrGeometryScratch::SampleSources out(wire.blendChannels.size());
        for (size_t c = 0; c < wire.blendChannels.size(); ++c) {
            const RigExecWireBlendChannel &bound = wire.blendChannels[c];
            out[c].resize(bound.samples.size());
            for (size_t s = 0; rev && s < bound.samples.size(); ++s) {
                if (!bound.samples[s].blendShape) {
                    continue;
                }
                RrGeometryScratch::SparseSource &source = out[c][s];
                const std::string shape = RigExecFormatPathText(
                    *program->file, bound.samples[s].blendShape);
                std::tie(source.offsetsPath, source.offsetsRow) =
                    RrGeoSparseSourceRead(
                        *program->file, program->pathReads, *rev, shape,
                        ".offsets", uint8_t(RigExecWireInputTag::Vec3fArray));
                std::tie(source.indicesPath, source.indicesRow) =
                    RrGeoSparseSourceRead(
                        *program->file, program->pathReads, *rev, shape,
                        ".pointIndices",
                        uint8_t(RigExecWireInputTag::IntArray));
                RrGeoArrayReadSlots(program->pathReads, *rev,
                                    source.offsetsPath, source.offsetsRow,
                                    &source.slots);
                RrGeoArrayReadSlots(program->pathReads, *rev,
                                    source.indicesPath, source.indicesRow,
                                    &source.slots);
                for (const uint32_t slot : source.slots) {
                    RrInputsMarkTopology(program, slot);
                }
            }
        }
        return out;
    };
    // A derived target's revision is the one its derivedIndex entry names.
    std::map<std::pair<size_t, size_t>, size_t> derivedAt;
    for (size_t d = 0; d < geo.derivedIndex.size(); ++d) {
        derivedAt.emplace(std::make_pair(size_t(geo.derivedIndex[d].first),
                                         size_t(geo.derivedIndex[d].second)),
                          d);
    }
    scratch->blendSources.resize(geo.chains.size());
    scratch->derivedBlendSources.resize(geo.chains.size());
    for (size_t c = 0; c < geo.chains.size(); ++c) {
        const RigExecWireChain &chain = geo.chains[c];
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            scratch->blendSources[c].push_back(sourcesOf(
                chain.revisions[r], &scratch->chains[c].revisions[r]));
        }
        for (size_t d = 0; d < chain.derived.size(); ++d) {
            const auto at = derivedAt.find(std::make_pair(c, d));
            scratch->derivedBlendSources[c].push_back(
                sourcesOf(*chain.derived[d].revision,
                          at == derivedAt.end()
                              ? nullptr
                              : &scratch->derived[at->second].revision));
        }
    }
    // Each dense sample's points, converted once per pool entry.
    RrGeometryScratch &tables = *scratch;
    const auto pointsOf = [&](const RigExecWireRevision &wire) {
        RrGeometryScratch::SamplePoints out(wire.blendChannels.size());
        for (size_t c = 0; c < wire.blendChannels.size(); ++c) {
            const RigExecWireBlendChannel &bound = wire.blendChannels[c];
            out[c].assign(bound.samples.size(), &tables.noPoints);
            for (size_t s = 0; s < bound.samples.size(); ++s) {
                const RigExecWireBlendSample &sample = bound.samples[s];
                if (sample.blendShape) {
                    continue;
                }
                auto found = tables.blendPointPool.find(sample.pointsValue);
                if (found == tables.blendPointPool.end()) {
                    found =
                        tables.blendPointPool
                            .emplace(sample.pointsValue, std::vector<RrVec3f>())
                            .first;
                    convert(file.vec3fArrays[sample.pointsValue].v,
                            &found->second);
                }
                out[c][s] = &found->second;
            }
        }
        return out;
    };
    scratch->blendPoints.resize(geo.chains.size());
    scratch->derivedBlendPoints.resize(geo.chains.size());
    for (size_t c = 0; c < geo.chains.size(); ++c) {
        const RigExecWireChain &chain = geo.chains[c];
        for (const RigExecWireRevision &wire : chain.revisions) {
            scratch->blendPoints[c].push_back(pointsOf(wire));
        }
        for (const RigExecWireDerived &derived : chain.derived) {
            scratch->derivedBlendPoints[c].push_back(
                pointsOf(*derived.revision));
        }
    }
    scratch->program = program;
    scratch->pathReads = &program->pathReads;
    program->geo = std::move(scratch);
    return true;
}

namespace {

// Step plumbing: step labels.

std::string
RrGeoStepLabel(const RrProgram *program, size_t step)
{
    return "step " +
           (program ? RrStepLabel(*program, step) : std::to_string(step));
}

// The points of version \p version of \p chain (the program's PointsAt):
// 0 is the authored base, v > 0 what revision v - 1's fuse left, which is
// the output of the revision its currentSource names, or the base when it
// names none. Null for a version past the chain's revisions, which Open's
// validation refuses.
const std::vector<RrVec3f> *
RrGeoPointsVersion(const RrGeometryScratch::Chain &chain, size_t version,
                   std::vector<RrVec3f> &gather)
{
    if (version > chain.revisions.size()) {
        return nullptr;
    }
    if (version > 0 && !chain.groupBounds.empty()) {
        return RrGeoGatherVersion(chain, version, gather);
    }
    const int source =
        version == 0 ? -1 : chain.revisions[version - 1].currentSource;
    if (source < 0) {
        return &chain.lastBase;
    }
    if (size_t(source) >= chain.revisions.size()) {
        return nullptr;
    }
    return &chain.revisions[size_t(source)].output;
}

void
RrGeoPointsAt(const RrGeometryScratch::Chain &chain, size_t version,
              std::vector<RrVec3f> &gather, const RrVec3f **points,
              size_t *count)
{
    const std::vector<RrVec3f> *at = RrGeoPointsVersion(chain, version, gather);
    *points = at && !at->empty() ? at->data() : nullptr;
    *count = at ? at->size() : 0;
}

std::string
RrGeoPhaseName(const RrProgram *program, const RigExecWireReadPhase &phase)
{
    switch (phase.kind) {
    case 0:
        return "base";
    case 1:
        return "preceding";
    case 2:
        return "final";
    case 3:
        return program->TextOrEmpty(phase.prim);
    default:
        return "base";
    }
}

const std::vector<RrVec3f> *
RrGeoResolvePoints(const RrGeometryScratch &scratch,
                   const RigExecWirePointsBinding &binding,
                   std::vector<RrVec3f> &gather)
{
    const void *raw = nullptr;
    size_t count = 0;
    const std::vector<RrVec3f> *answer = nullptr;
    const bool answered = eval::ResolvePointsBody(
        binding.candidates, binding.finalRead,
        [](const RigExecWirePointVersion &candidate) {
            return int64_t(candidate.chain());
        },
        [](const RigExecWirePointVersion &candidate) {
            return int64_t(candidate.version());
        },
        [&scratch](size_t chain, bool) {
            return chain < scratch.chains.size() &&
                   scratch.chains[chain].haveBase;
        },
        [&scratch, &answer](size_t chain, const void **out, size_t *outCount) {
            const auto &c = scratch.chains[chain];
            if (!c.haveResult) {
                return false;
            }
            answer = &c.result.Read();
            *out = answer->data();
            *outCount = answer->size();
            return true;
        },
        [&scratch, &answer, &gather](size_t chain, size_t version,
                                     const void **out, size_t *outCount) {
            answer = RrGeoPointsVersion(scratch.chains[chain], version, gather);
            if (!answer) {
                return false;
            }
            *out = answer->data();
            *outCount = answer->size();
            return true;
        },
        &raw, &count);
    (void)raw;
    (void)count;
    return answered ? answer : nullptr;
}

// Assembly: one revision's packet out of the static data, the path reads
// and the compiled rig tables. A port of AssembleRevision plus the RigExecAssemble*
// per-operation bodies it ends in.

struct RrGeoAssembleInputs {
    RrProgram *program = nullptr;
    RrGeometryScratch *scratch = nullptr;
    const RigExecWireRevision *wire = nullptr;
    RrGeometryScratch::Revision *rev = nullptr;
    const RrVec3f *basePoints = nullptr;
    size_t basePointCount = 0;
    size_t chain = 0;
    size_t revision = 0;
    bool derived = false;
    std::vector<std::string> *diagnostics = nullptr;
};

void
RrGeoResetRevision(RrGeometryScratch::Revision *rev)
{
    rev->created = true;
    rev->ran = false;
    rev->output.clear();
    rev->passedPoints.clear();
    rev->currentSource = -1;
    // A revision's groups and join publish anew, their versions never
    // translated; its caller restores it as its own source.
    for (RigExecGroupState<RrVec3f> &state : rev->groups) {
        RigExecResetGroup(&state);
    }
    std::fill(rev->groupIds.begin(), rev->groupIds.end(), RigExecGroupSource());
}

// \p chain's base points this run: its base slot's elements, else the ones
// the bake captured.
const std::vector<RrVec3f> &
RrGeoChainBase(const RrProgram *program, const RrGeometryScratch::Chain &chain)
{
    if (chain.baseSlot >= 0) {
        if (const std::vector<RrVec3f> *held =
                RrInputArray<RrVec3f>(program, uint32_t(chain.baseSlot))) {
            return *held;
        }
        return chain.sampleMissingBase;
    }
    return chain.staticBase;
}

} // namespace

void
RrShareLatticeBinds(RrProgram *program)
{
    if (!program || !program->geo) {
        return;
    }
    RrGeometryScratch *scratch = RrGeoScratch(program);
    RigExecLatticeBindSharing<RrVec3f> binds;
    for (RrGeometryScratch::Chain &chain : scratch->chains) {
        for (RrGeometryScratch::Revision &rev : chain.revisions) {
            binds.Offer(&rev.surfaceCache);
        }
    }
    for (RrGeometryScratch::Derived &derived : scratch->derived) {
        binds.Offer(&derived.revision.surfaceCache);
    }
}

bool
RrPrologueGeometry(RrProgram *program,
                   std::vector<std::string> *poseDiagnostics,
                   std::string *error)
{
    (void)poseDiagnostics;
    if (!program || !program->geometry || !program->geo) {
        if (error) {
            *error = "geometry prologue has no program";
        }
        return false;
    }
    RrGeometryScratch *scratch = RrGeoScratch(program);
    RrStore &store = program->store;
    const RigExecWireDomainGeometry &geo = *program->geometry;
    if (scratch->chains.size() != geo.chains.size() ||
        scratch->derived.size() != geo.derivedIndex.size()) {
        if (error) {
            *error = "geometry scratch does not match its chains";
        }
        return false;
    }
    // No step runs yet: revisions with equal lattice binds share one, as
    // RigExecBakedShareLatticeBinds does.
    RrShareLatticeBinds(program);

    if (!program->requiredStageFramesAdmission.admitted)
        return true;

    // Sample transport only. Adoption/reset belongs to the graph consumer.
    for (size_t c = 0; c < geo.chains.size(); ++c) {
        auto &chain = scratch->chains[c];
        chain.sampleHaveBase =
            chain.baseSlot >= 0
                ? RrInputHasValue(program, uint32_t(chain.baseSlot))
                : geo.chains[c].haveBase;
        // ChainInput's content version moves at publication, against the
        // base it last published (RrGeometryPublishChainInputs).
        const std::vector<RrVec3f> &base = RrGeoChainBase(program, chain);
        if (!RrGeoPointBitsEqual(base, chain.sampledBase)) {
            chain.sampledBase = base;
            chain.sampledMoved = true;
        }
        chain.createdCount = 0;
        chain.scheduleCount = 0;
    }
    for (size_t d = 0; d < scratch->derived.size(); ++d) {
        auto &derived = scratch->derived[d];
        const auto &index = geo.derivedIndex[d];
        const auto &wire =
            geo.chains[size_t(index.first)].derived[size_t(index.second)];
        derived.sampleHaveBase =
            wire.baseSlot >= 0
                ? RrInputHasValue(program, uint32_t(wire.baseSlot))
                : wire.haveBase;
        if (wire.baseSlot >= 0) {
            const auto *points =
                RrInputArray<RrVec3f>(program, uint32_t(wire.baseSlot));
            derived.sampledBase = points ? *points : std::vector<RrVec3f>();
        } else
            derived.sampledBase = derived.base;
        derived.createdCount = 0;
        derived.scheduleCount = 0;
    }
    return true;
}

namespace {

// The fuse's two lines about a packet its weight failed: an out-of-range
// inputs:defaultWeight, or an invalid envelope from the bound weight object.
// A range-pipelined revision's join emits them as the fuse does.
void
RrGeoFuseWeightDiagnostics(const RrProgram *program,
                           const RigExecWireRevision &wire,
                           const RrGeometryScratch::Revision &rev,
                           bool packetValid,
                           std::vector<std::string> *diagnostics)
{
    const RrStore &store = program->store;
    if (rev.parameters.enabled && !packetValid && wire.weightObject < 0) {
        const float scalar = rev.defaultWeight;
        if (!std::isfinite(scalar) || scalar < 0.0f || scalar > 1.0f) {
            diagnostics->push_back(
                "MoverFailed " + program->TextOrEmpty(wire.moverPath) +
                ": inputs:defaultWeight must be finite and in [0, 1]; "
                "revision passed through");
        }
    } else if (rev.parameters.enabled && !packetValid &&
               wire.weightObject >= 0) {
        bool boundValid = false;
        if (wire.weightCurrentPhase) {
            boundValid = rev.currentPhasePacket.valid;
        } else if (size_t(wire.weightObject) < store.weightPackets.size()) {
            boundValid = store.weightPackets[size_t(wire.weightObject)].valid;
        }
        if (!boundValid) {
            diagnostics->push_back(
                "MoverFailed " + program->TextOrEmpty(wire.moverPath) +
                ": rigExec:weightObject produced an invalid common "
                "envelope; revision passed through");
        }
    }
}

} // namespace

bool
RrRevisionWeightFieldCount(const RrProgram *program, size_t fieldIndex,
                           size_t *count)
{
    const auto &field = program->geometry->weightFields[fieldIndex];
    const auto &entry =
        program->geometry->revisionIndex[size_t(field.consumer)];
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    const auto &chain = scratch->chains[size_t(entry.first)];
    *count = chain.haveBase ? chain.lastBase.size() : 0;
    return chain.haveBase;
}

bool
RrLookUpChainVersion(const RrProgram *program, const eval::OpLookup &lookup,
                     std::vector<RrVec3f> *gather, const RigExecTypeDesc &type,
                     void *out, std::string *error)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    const auto fail = [&](const std::string &why) {
        if (error)
            *error = "point chain " + std::to_string(lookup.object) + why;
        return false;
    };
    if (!scratch || lookup.object >= scratch->chains.size() ||
        lookup.part < 0 ||
        size_t(lookup.part) >
            program->geometry->chains[lookup.object].revisions.size())
        return fail(" has no version " + std::to_string(lookup.part));
    const auto &chain = scratch->chains[lookup.object];
    if (!chain.haveBase)
        return fail(" has no points this frame");
    if (!type.borrow)
        return fail(" is looked up as no point array");
    const RrVec3f *points = nullptr;
    size_t count = 0;
    RrGeoPointsAt(chain, size_t(lookup.part), *gather, &points, &count);
    type.borrow(out, points, count);
    return true;
}

// EvalCore chain host (rigExecEvalCore/chain.h) over the runtime's
// decoded storage: the chain bodies own the decisions, this adapter
// binds its chains, revisions and step outputs. Decoded static wire
// references were resolved once at Open; nothing here re-decodes per
// vertex.
struct RrChainInputs {
    RrProgram *program = nullptr;
    RrGeometryScratch *scratch = nullptr;
    bool chainIndexForObject(int32_t object, size_t *chain) const
    {
        if (object < 0 || size_t(object) >= scratch->chains.size()) {
            return false;
        }
        *chain = size_t(object);
        return true;
    }
    bool revisionIndexForObject(int32_t object, size_t *chain,
                                size_t *revision) const
    {
        const auto &geo = *program->geometry;
        if (object < 0 || size_t(object) >= geo.revisionIndex.size()) {
            return false;
        }
        const auto &index = geo.revisionIndex[size_t(object)];
        *chain = size_t(index.first);
        *revision = size_t(index.second);
        return *chain < scratch->chains.size() && *chain < geo.chains.size() &&
               *revision < scratch->chains[*chain].revisions.size() &&
               *revision < geo.chains[*chain].revisions.size();
    }
    int32_t revisionObject(size_t chain, size_t revision) const
    {
        return program->geometry->chainRevisionBegin[chain] + int32_t(revision);
    }
    bool chainHasBase(size_t chain) const
    {
        return chain < program->store.chainHaveBase.size() &&
               program->store.chainHaveBase[chain] != 0;
    }
    int opCode(size_t chain, size_t revision) const
    {
        return int((*program->geometry).chains[chain].revisions[revision].op);
    }
    bool useSimd() const
    {
        return program->geoSettings.useSimd;
    }
};

struct RrChainState {
    RrProgram *program = nullptr;
    RrGeometryScratch *scratch = nullptr;
    size_t step = 0;
    std::string *error = nullptr;
    using Chain = RrGeometryScratch::Chain;
    using Revision = RrGeometryScratch::Revision;
    Chain &chainAt(size_t chain)
    {
        return scratch->chains[chain];
    }
    Revision &revisionAt(size_t chain, size_t revision)
    {
        return scratch->chains[chain].revisions[revision];
    }
    const RigExecWireRevision &wireAt(size_t chain, size_t revision)
    {
        return (*program->geometry).chains[chain].revisions[revision];
    }
    eval::ChainInputsAccessT<RrVec3f, std::vector<RrVec3f>,
                             RrRetainedArray<RrVec3f>>
    chainInputs(size_t chain)
    {
        Chain &c = chainAt(chain);
        eval::ChainInputsAccessT<RrVec3f, std::vector<RrVec3f>,
                                 RrRetainedArray<RrVec3f>>
            access;
        access.sampledHave = c.sampleHaveBase;
        access.sampled = &c.sampledBase;
        access.last = &c.lastBase;
        access.haveBase = &c.haveBase;
        access.haveResult = &c.haveResult;
        access.result = &c.result;
        access.resultVersion = &c.resultVersion;
        access.baseVersion = &c.baseVersion;
        access.scheduleDirty = &c.scheduleDirty;
        access.revisionCount = c.revisions.size();
        if (!c.groupBounds.empty()) {
            access.compiledPointCount = size_t(c.groupBounds.back());
        }
        return access;
    }
    void resetChainRevision(size_t chain, size_t revision)
    {
        RrGeoResetRevision(&revisionAt(chain, revision));
    }
    bool revisionRangeNotAside(size_t chain, size_t revision)
    {
        const Revision &rev = revisionAt(chain, revision);
        return rev.rangeRole && !rev.rangeSetAside;
    }
    void setRevisionSource(size_t chain, size_t revision, int source)
    {
        revisionAt(chain, revision).currentSource = source;
    }
    void resetBaseGroups(size_t chain)
    {
        for (auto &state : chainAt(chain).baseGroups) {
            RigExecResetGroup(&state);
        }
    }
    void clearChainResultIds(size_t chain)
    {
        chainAt(chain).resultIds.clear();
    }
    void countChainCreated(size_t chain)
    {
        Chain &c = chainAt(chain);
        for (auto &rev : c.revisions) {
            if (rev.created) {
                ++c.createdCount;
                rev.created = false;
            }
        }
    }
    void noteChainSchedules(size_t chain)
    {
        ++chainAt(chain).scheduleCount;
    }
    void noteChainBaseDirty(size_t chain, bool dirty)
    {
        auto &store = program->store;
        if (chain < store.chainBaseDirty.size()) {
            store.chainBaseDirty[chain] = dirty ? 1 : 0;
        }
        if (chain < store.chainHaveBase.size()) {
            store.chainHaveBase[chain] = chainAt(chain).haveBase ? 1 : 0;
        }
        if (!chainAt(chain).haveBase) {
            const auto &geo = *program->geometry;
            for (size_t d = 0; d < geo.derivedIndex.size(); ++d) {
                if (geo.derivedIndex[d].first == int(chain) &&
                    d < store.derivedHaveBase.size()) {
                    store.derivedHaveBase[d] = 0;
                }
            }
        }
    }
    void publishChainBaseGroups(size_t chain, bool moved)
    {
        Chain &c = chainAt(chain);
        if (!c.groupBounds.empty() && (moved || !c.baseOwner)) {
            RrGeoPublishBaseGroups(&c);
        }
    }
    bool chainPointsEqual(size_t, const std::vector<RrVec3f> &a,
                          const std::vector<RrVec3f> &b)
    {
        return RrGeoPointBitsEqual(a, b);
    }
    bool chainBaseValueEqual(size_t, const std::vector<RrVec3f> &a,
                             const std::vector<RrVec3f> &b)
    {
        return RrGeoPointBitsEqual(a, b);
    }
    eval::FuseRevisionAccessT<RrVec3f> fuseRevision(size_t chain,
                                                    size_t revision)
    {
        Revision &rev = revisionAt(chain, revision);
        eval::FuseRevisionAccessT<RrVec3f> access;
        access.ran = &rev.ran;
        access.doneVersion = &rev.doneVersion;
        access.groups = &rev.groups;
        access.groupIds = &rev.groupIds;
        access.groupWritten = &rev.groupWritten;
        access.rangeRefusals = &rev.rangeRefusals;
        return access;
    }
    bool revisionRangeSetAside(size_t chain, size_t revision)
    {
        return revisionAt(chain, revision).rangeSetAside;
    }
    void passSetAsideFuse(size_t chain, size_t revision)
    {
        Chain &c = chainAt(chain);
        Revision &rev = revisionAt(chain, revision);
        rev.ran = false;
        rev.executed = false;
        rev.resultStatus = "operation cycle";
        if (!c.groupBounds.empty()) {
            const size_t groups = c.groupBounds.size() - 1;
            bool moved = rev.groupIds.size() != groups;
            rev.groupIds.resize(groups);
            for (size_t g = 0; g < groups; ++g) {
                if (g < rev.groupWritten.size() && rev.groupWritten[g]) {
                    RrGeoPassBaseGroup(c, g, &rev.groups[g]);
                }
                const RigExecGroupSource base =
                    RrGeoSource(-1 - int64_t(g), c.baseGroups[g].version);
                if (rev.groupIds[g] != base) {
                    rev.groupIds[g] = base;
                    moved = true;
                }
            }
            if (moved) {
                ++rev.doneVersion;
            }
        } else if (!eval::PointsBitsEqualBody(
                       c.lastBase.data(), c.lastBase.size(),
                       rev.passedPoints.data(), rev.passedPoints.size())) {
            ++rev.doneVersion;
            rev.passedPoints = c.lastBase;
        }
    }
    bool fusePacketValid(size_t chain, size_t revision)
    {
        Revision &rev = revisionAt(chain, revision);
        const bool skin = rev.op == RrGeoOpSkin;
        return rev.parameters.valid && (!skin || rev.influencesValid);
    }
    void emitFuseDiagnostic(size_t chain, size_t revision, bool packetValid)
    {
        RrGeoFuseWeightDiagnostics(
            program, wireAt(chain, revision), revisionAt(chain, revision),
            packetValid, &program->store.stepOutputs[step].diagnostics);
    }
    bool revisionStatusAllows(size_t chain, size_t revision)
    {
        return revisionAt(chain, revision).status.AllowsApply();
    }
    eval::RevisionAcceptance revisionAcceptance(size_t chain, size_t revision)
    {
        return revisionAt(chain, revision).acceptance;
    }
    void setRevisionExecuted(size_t chain, size_t revision, bool value)
    {
        revisionAt(chain, revision).executed = value;
    }
    void noteFuseExecuted(size_t, size_t)
    {
        ++program->store.stepOutputs[step].counters.revisionsExecuted;
    }
    void setFuseResultFromStatus(size_t chain, size_t revision)
    {
        Revision &rev = revisionAt(chain, revision);
        rev.resultStatus = rev.status.state;
    }
    void setFuseResultFailed(size_t chain, size_t revision)
    {
        revisionAt(chain, revision).resultStatus = "moverFailed";
    }
    void saveFuseLastStatus(size_t, size_t)
    {
    }
    void publishFuseState(size_t chain, size_t revision, int32_t object)
    {
        auto &store = program->store;
        Revision &rev = revisionAt(chain, revision);
        if (object >= 0 && size_t(object) < store.revisionRan.size()) {
            store.revisionRan[size_t(object)] = rev.ran ? 1 : 0;
        }
        if (object >= 0 && size_t(object) < store.revisionPublish.size()) {
            store.revisionPublish[size_t(object)].resultStatus =
                rev.resultStatus;
        }
    }
    RigExecGroupSource fuseVersionSource(size_t chain, size_t version, size_t g)
    {
        RigExecGroupSource source;
        RrGeoGroupAt(chainAt(chain), version, g, &source);
        return source;
    }
    eval::ChainStatusAccessT<RrVec3f> chainStatus(size_t chain)
    {
        Chain &c = chainAt(chain);
        eval::ChainStatusAccessT<RrVec3f> access;
        access.haveResult = &c.haveResult;
        access.resultVersion = &c.resultVersion;
        access.resultIds = &c.resultIds;
        return access;
    }
    void clearChainStatusPublish(size_t chain)
    {
        if (chain < program->store.chainPublish.size()) {
            program->store.chainPublish[chain].haveBase = false;
        }
    }
    void emitChainStatusDiagnostics(size_t chain)
    {
        Chain &c = chainAt(chain);
        auto &output = program->store.stepOutputs[step];
        const auto &geo = *program->geometry;
        for (size_t r = 0; r < c.revisions.size(); ++r) {
            if (c.revisions[r].resultStatus == "moverFailed") {
                output.diagnostics.push_back(
                    "MoverFailed " +
                    program->TextOrEmpty(
                        geo.chains[chain].revisions[r].moverPath) +
                    ": execution rejected its inputs; revision passed "
                    "through");
            }
        }
    }
    void noteChainBuilt(size_t chain)
    {
        auto &output = program->store.stepOutputs[step];
        output.counters.chainsBuilt = 1;
        output.counters.revisionsCreated += chainAt(chain).createdCount;
        output.counters.schedulesBuilt += chainAt(chain).scheduleCount;
    }
    bool chainIsGpu(size_t)
    {
        return false;
    }
    void noteChainGpuPending(size_t)
    {
    }
    bool chainHasGroups(size_t chain)
    {
        return !chainAt(chain).groupBounds.empty();
    }
    size_t chainRevisionCount(size_t chain)
    {
        return chainAt(chain).revisions.size();
    }
    size_t chainGroupCount(size_t chain)
    {
        Chain &c = chainAt(chain);
        return c.groupBounds.empty() ? 0 : c.groupBounds.size() - 1;
    }
    RigExecGroupSource chainStatusSource(size_t chain, size_t version, size_t g)
    {
        RigExecGroupSource id;
        RrGeoGroupAt(chainAt(chain), version, g, &id);
        return id;
    }
    const RigExecPointsRef<RrVec3f> &chainStatusGroup(size_t chain,
                                                      size_t version, size_t g)
    {
        return RrGeoGroupAt(chainAt(chain), version, g, nullptr);
    }
    void publishChainGroups(size_t chain, const std::vector<RrVec3f> &gathered,
                            const std::vector<RigExecGroupSource> &ids)
    {
        Chain &c = chainAt(chain);
        auto &store = program->store;
        c.spare = gathered;
        if (!eval::PointsBitsEqualBody(c.spare.data(), c.spare.size(),
                                       c.result.data(), c.result.size())) {
            ++c.resultVersion;
        }
        if (chain < store.chainPublish.size()) {
            store.chainPublish[chain].result.clear();
        }
        c.result.swap(c.spare);
        c.resultIds = ids;
        c.haveResult = true;
        if (chain < store.chainPublish.size()) {
            store.chainPublish[chain].haveBase = true;
            store.chainPublish[chain].result = c.result;
        }
    }
    void chainFinalPoints(size_t chain, size_t version, const RrVec3f **points,
                          size_t *count)
    {
        Chain &c = chainAt(chain);
        if (c.revisions.empty()) {
            *points = c.lastBase.empty() ? nullptr : c.lastBase.data();
            *count = c.lastBase.size();
            return;
        }
        RrGeoPointsAt(c, c.revisions.size(), c.finalGather, points, count);
        (void)version;
    }
    void publishChainFinal(size_t chain, const std::vector<RrVec3f> &gathered)
    {
        Chain &c = chainAt(chain);
        auto &store = program->store;
        RrRetainedPrepare(&c.spare, gathered.size());
        std::copy(gathered.begin(), gathered.end(), c.spare.data());
        if (!eval::PointsBitsEqualBody(c.spare.data(), c.spare.size(),
                                       c.result.data(), c.result.size())) {
            ++c.resultVersion;
        }
        if (chain < store.chainPublish.size()) {
            store.chainPublish[chain].result.clear();
        }
        c.result.swap(c.spare);
        c.haveResult = true;
        if (chain < store.chainPublish.size()) {
            store.chainPublish[chain].haveBase = true;
            store.chainPublish[chain].result = c.result;
        }
    }
    void skipChainInputs(size_t chain)
    {
        if (chain < program->store.chainBaseDirty.size()) {
            program->store.chainBaseDirty[chain] = 0;
        }
    }
    void skipRevisionFuse(size_t chain, size_t revision)
    {
        revisionAt(chain, revision).executed = false;
    }
};

struct RrChainHost {
    using Math = RrGeoChainMath;
    using Inputs = RrChainInputs;
    using State = RrChainState;
    using ChainPoints = std::vector<RrVec3f>;
    RrChainHost(Inputs inputs, State state) : _inputs(inputs), _state(state)
    {
    }
    const Inputs &inputs() const
    {
        return _inputs;
    }
    State &state()
    {
        return _state;
    }
    const RigExecRangeRunner *ranges() const
    {
        return nullptr;
    }
    Inputs _inputs;
    State _state;
};

bool
RrRunChainStep(RrProgram *program, size_t step, std::string *error)
{
    if (!program || !program->steps || !program->geometry || !program->geo ||
        step >= program->steps->size() ||
        step >= program->store.stepOutputs.size()) {
        if (error) {
            *error = "chain step names no step";
        }
        return false;
    }
    RrGeometryScratch *scratch = RrGeoScratch(program);
    const RigExecWireStep &wireStep = (*program->steps)[step];
    const RigExecWireDomainGeometry &geo = *program->geometry;
    const RigExecWireStepKind kind = wireStep.kind;
    const int object = wireStep.object;
    if (kind != RigExecWireStepKind::OpChainTail || object < 0 ||
        size_t(object) >= scratch->chains.size() ||
        size_t(object) >= geo.chains.size()) {
        if (error) {
            *error = RrGeoStepLabel(program, step) + " names no chain";
        }
        return false;
    }
    // A chain no revision moves has no head: its tail samples the base.
    if (!RrRunOpChainPrologue(program, step, false, error))
        return false;
    RrChainHost host(RrChainInputs{program, scratch},
                     RrChainState{program, scratch, step, error});
    const eval::StepRef ref{uint32_t(kind), object, wireStep.part, step};
    const eval::StepResult result = eval::RunOpChainTailStep(host, ref);
    if (result.outcome != eval::Outcome::Invalid)
        return true;
    if (error && result.detail == eval::kChainDetailPointCount) {
        const RrGeometryScratch::Chain &c = scratch->chains[size_t(object)];
        *error = program->TextOrEmpty(geo.chains[size_t(object)].target) +
                 ": " +
                 eval::ChainPointCountText(c.sampledBase.size(),
                                           size_t(c.groupBounds.back()));
    } else if (error && error->empty()) {
        *error = RrGeoStepLabel(program, step) + " names no chain";
    }
    return false;
}

bool
RrRunOpChainPrologue(RrProgram *program, size_t step, bool skip,
                     std::string *error)
{
    if (!program || !program->steps || !program->geometry || !program->geo ||
        step >= program->steps->size())
        return true;
    RrGeometryScratch *scratch = RrGeoScratch(program);
    const RigExecWireStep &wireStep = (*program->steps)[step];
    const RigExecWireDomainGeometry &geo = *program->geometry;
    for (const auto &write : wireStep.writes) {
        if (write.domain() != RigExecWireSlotDomain::ChainBase)
            continue;
        for (uint32_t c = write.begin();
             c < write.end() && c < scratch->chains.size(); ++c) {
            // EvalCore's one chain-inputs body (rigExecEvalCore/chain.h)
            // over this adapter's host.
            RrChainHost host(RrChainInputs{program, scratch},
                             RrChainState{program, scratch, step, error});
            if (skip) {
                host.state().skipChainInputs(c);
                continue;
            }
            const eval::StepRef ref{uint32_t(wireStep.kind), int32_t(c), -1,
                                    step};
            const eval::StepResult result = eval::RunChainInputsStep(host, ref);
            if (result.outcome != eval::Outcome::Invalid)
                continue;
            if (error && result.detail == eval::kChainDetailPointCount)
                *error = program->TextOrEmpty(geo.chains[c].target) + ": " +
                         eval::ChainPointCountText(
                             scratch->chains[c].sampledBase.size(),
                             size_t(scratch->chains[c].groupBounds.back()));
            return false;
        }
    }
    return true;
}

void
RrSkipChainStep(RrProgram *program, size_t step)
{
    if (!program || !program->steps || !program->geometry || !program->geo ||
        step >= program->steps->size()) {
        return;
    }
    RrGeometryScratch *scratch = RrGeoScratch(program);
    const RigExecWireStep &wireStep = (*program->steps)[step];
    // EvalCore's one skip switch (rigExecEvalCore/chain.h) over this
    // adapter's host.
    RrChainHost host(RrChainInputs{program, scratch},
                     RrChainState{program, scratch, step, nullptr});
    eval::RunSkipGeometryStep(host, eval::StepRef{uint32_t(wireStep.kind),
                                                  wireStep.object,
                                                  wireStep.part, step});
}

namespace {
template <class T>
void
RrOpBytes(std::string *key, const T &v)
{
    key->append(reinterpret_cast<const char *>(&v), sizeof(v));
}
void
RrOpBytes(std::string *key, const std::string &v)
{
    RrOpBytes(key, v.size());
    key->append(v);
}
template <class T>
void
RrOpBytes(std::string *key, const std::vector<T> &v)
{
    RrOpBytes(key, v.size());
    if constexpr (RigExecOpKeyBulkElement<T>::value &&
                  RigExecOpKeyContiguous<std::vector<T>>::value)
        RigExecOpKeyAppendRun(key, v.data(), v.size());
    else
        for (const auto &x : v)
            RrOpBytes(key, x);
}
// With \p content, a skin layout keys by its bytes; else by its handle's
// identity, which moves exactly when a layout of other bytes is adopted.
// The RevisionPacket key: with \p content, the envelope's and the field's
// bytes in place of their content versions.
void
RrOpPacketKey(std::string *key, const RrGeometryScratch::Revision &rev,
              bool content)
{
    RrOpBytes(key, rev.parameters.enabled);
    RrOpBytes(key, rev.parameters.valid);
    RrOpBytes(key, rev.status.state);
    RrOpBytes(key, rev.status.firstBadAddress);
    RrOpBytes(key, rev.weightFieldPublished);
    if (content)
        RrOpBytes(key, rev.weightField.Read());
    else
        RrOpBytes(key, rev.weightFieldVersion);
    RrOpBytes(key, uint8_t(rev.acceptance));
}
} // namespace

bool
RrGeometryPacketContentKey(const RrProgram *program, uint32_t slot,
                           std::string *key)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    key->clear();
    if (!scratch || slot >= program->geometry->revisionIndex.size())
        return false;
    const auto &id = program->geometry->revisionIndex[slot];
    RrOpPacketKey(
        key, scratch->chains[size_t(id.first)].revisions[size_t(id.second)],
        true);
    return true;
}

bool
RrGeometryChainContentKey(const RrProgram *program,
                          RigExecWireSlotDomain domain, uint32_t slot,
                          std::string *key)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    key->clear();
    if (!scratch)
        return false;
    using D = RigExecWireSlotDomain;
    if (domain == D::ChainInput) {
        const auto &chain = scratch->chains[slot];
        RrOpBytes(key, chain.sampleHaveBase);
        RrOpBytes(key, chain.sampledBase);
        return true;
    }
    if (domain == D::ChainBase || domain == D::ChainPoints) {
        const auto &c = scratch->chains[slot];
        RrOpBytes(key, domain == D::ChainBase ? c.haveBase : c.haveResult);
        RrOpBytes(key, domain == D::ChainBase ? c.lastBase : c.result.Read());
        return true;
    }
    if (domain == D::DerivedOut) {
        const auto &d = scratch->derived[slot];
        RrOpBytes(key, d.haveResult);
        RrOpBytes(key, d.result.Read());
        const auto &published = program->store.derivedPublish[slot];
        RrOpBytes(key, published.haveMatrix);
        RrOpBytes(key, published.matrix);
        return true;
    }
    if ((domain == D::RevisionDone || domain == D::ChainDirty) &&
        slot < program->geometry->revisionIndex.size()) {
        const auto &index = program->geometry->revisionIndex[slot];
        const auto &chain = scratch->chains[size_t(index.first)];
        const auto &rev = chain.revisions[size_t(index.second)];
        RrOpBytes(key, rev.currentSource);
        RrOpBytes(key, rev.resultStatus);
        RrOpBytes(key, rev.status.state);
        RrOpBytes(key, rev.status.firstBadAddress);
        if (!chain.groupBounds.empty()) {
            // The groups' bytes as published, read afresh: never the
            // readers' gather, which trusts the ids this judges.
            const size_t version = size_t(index.second) + 1;
            for (size_t g = 0; g + 1 < chain.groupBounds.size(); ++g) {
                const auto &ref = RrGeoGroupAt(chain, version, g, nullptr);
                RrOpBytes(key, ref.count);
                if (ref.count > 0 && ref.data)
                    RigExecOpKeyAppendRun(key, ref.data, ref.count);
            }
        } else if (rev.currentSource < 0)
            RrOpBytes(key, chain.lastBase);
        else if (size_t(rev.currentSource) < chain.revisions.size())
            RrOpBytes(key, chain.revisions[size_t(rev.currentSource)].output);
        return true;
    }
    // A group slot: the key its content version stands for, over the bytes
    // published.
    size_t c = 0, r = 0, k = 0;
    if (domain == D::RevisionOut &&
        RrGeoChunkOwner(program, *scratch, slot, &c, &r, &k)) {
        const auto &rev = scratch->chains[c].revisions[r];
        if (!rev.rangeRole || k >= rev.groups.size())
            return false;
        const auto &state = rev.groups[k];
        const RrVec3f *data = state.published.data;
        const size_t n = state.published.count;
        RrOpBytes(key, state.ok);
        RrOpBytes(key, n);
        if (n > 0 && data)
            RigExecOpKeyAppendRun(key, data, n);
        return true;
    }
    return false;
}

void
RrGeometryPublishChainInputs(RrProgram *program)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    if (!scratch)
        return;
    // The version moves exactly when the sampled bytes differ from the ones
    // last published. A base no prologue wrote since is the one last
    // published.
    for (auto &chain : scratch->chains) {
        if (!chain.sampledMoved)
            continue;
        chain.sampledMoved = false;
        if (!RrGeoPointBitsEqual(chain.sampledBase, chain.publishedInput)) {
            ++chain.inputVersion;
            chain.publishedInput = chain.sampledBase;
        }
    }
}

void
RrGeometryOpValueKey(const RrProgram *program, RigExecWireSlotDomain domain,
                     uint32_t slot, std::string *key)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch)
        return;
    // The six point-carrying domains key their points by a content version
    // its writer bumps exactly when the bytes move; RrGeometryChainContentKey
    // is the same key over the bytes.
    if (domain == RigExecWireSlotDomain::ChainInput) {
        const auto &chain = scratch->chains[slot];
        RrOpBytes(key, chain.sampleHaveBase);
        RrOpBytes(key, chain.inputVersion);
        return;
    }
    if (domain == RigExecWireSlotDomain::DerivedBase) {
        const auto &derived = scratch->derived[slot];
        RrOpBytes(key, derived.sampleHaveBase);
        RrOpBytes(key, derived.sampledBase);
        return;
    }
    if (domain == RigExecWireSlotDomain::ChainBase ||
        domain == RigExecWireSlotDomain::ChainPoints) {
        const auto &c = scratch->chains[slot];
        RrOpBytes(key, domain == RigExecWireSlotDomain::ChainBase
                           ? c.haveBase
                           : c.haveResult);
        RrOpBytes(key, domain == RigExecWireSlotDomain::ChainBase
                           ? c.baseVersion
                           : c.resultVersion);
        return;
    }
    if (domain == RigExecWireSlotDomain::DerivedOut) {
        const auto &d = scratch->derived[slot];
        RrOpBytes(key, d.haveResult);
        RrOpBytes(key, d.resultVersion);
        const auto &published = program->store.derivedPublish[slot];
        RrOpBytes(key, published.haveMatrix);
        RrOpBytes(key, published.matrix);
        return;
    }
    if (domain == RigExecWireSlotDomain::RevisionOut) {
        size_t c = 0, r = 0, k = 0;
        if (!RrGeoChunkOwner(program, *scratch, slot, &c, &r, &k))
            return;
        const auto &rev = scratch->chains[c].revisions[r];
        // O(1) for a group: its content version, which only its writer
        // moves (ok, count, version).
        if (!rev.rangeRole || k >= rev.groups.size())
            return;
        const auto &state = rev.groups[k];
        RrOpBytes(key, state.ok);
        RrOpBytes(key, state.published.count);
        RrOpBytes(key, state.version);
        return;
    }
    const RrGeometryScratch::Revision *rev = nullptr;
    if (slot < program->geometry->revisionIndex.size()) {
        const auto &id = program->geometry->revisionIndex[slot];
        rev = &scratch->chains[size_t(id.first)].revisions[size_t(id.second)];
    }
    if (!rev)
        return;
    switch (domain) {
    // Its weight field keys by its content version;
    // RrGeometryPacketContentKey is the same key over the bytes.
    case RigExecWireSlotDomain::RevisionPacket:
        RrOpPacketKey(key, *rev, false);
        break;
    case RigExecWireSlotDomain::RevisionTransforms:
        RrOpBytes(key, rev->influencesValid);
        break;
    case RigExecWireSlotDomain::RevisionDone:
    case RigExecWireSlotDomain::ChainDirty:
        RrOpBytes(key, rev->currentSource);
        RrOpBytes(key, rev->resultStatus);
        RrOpBytes(key, rev->status.state);
        RrOpBytes(key, rev->status.firstBadAddress);
        RrOpBytes(key, rev->doneVersion);
        break;
    default:
        break;
    }
}

void
RrResetExcludedGeometryValue(RrProgram *program, RigExecWireSlotDomain domain,
                             uint32_t slot)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    if (!scratch)
        return;
    // An excluded writer never runs, so clearing is the only way its points
    // move: the content version moves with them.
    if (domain == RigExecWireSlotDomain::ChainBase) {
        auto &chain = scratch->chains[slot];
        if (!chain.lastBase.empty())
            ++chain.baseVersion;
        chain.haveBase = false;
        chain.lastBase.clear();
        RrGeoPublishBaseGroups(&chain);
        return;
    }
    if (domain == RigExecWireSlotDomain::ChainPoints) {
        auto &chain = scratch->chains[slot];
        if (!chain.result.empty())
            ++chain.resultVersion;
        chain.haveResult = false;
        chain.result.clear();
        chain.resultStatus.clear();
        return;
    }
    if (domain == RigExecWireSlotDomain::DerivedOut) {
        auto &derived = scratch->derived[slot];
        if (!derived.result.empty())
            ++derived.resultVersion;
        derived.haveResult = false;
        derived.result.clear();
        derived.revision.output.clear();
        derived.revision.ran = false;
        program->store.derivedPublish[slot].haveMatrix = false;
        return;
    }
    if (domain == RigExecWireSlotDomain::RevisionOut) {
        size_t c = 0, r = 0, k = 0;
        if (!RrGeoChunkOwner(program, *scratch, slot, &c, &r, &k))
            return;
        auto &chain = scratch->chains[c];
        auto &revision = chain.revisions[r];
        if (!revision.rangeRole)
            return;
        // A set-aside group slot makes the revision pass the base through,
        // as an excluded join does: its successors and every reader of its
        // version read the live base groups, never this slot; its join
        // publishes that version (native RigExecBakedResetRevisionOut).
        if (k < revision.groups.size()) {
            revision.groups[k].ok = false;
            RrGeoPassBaseGroup(chain, k, &revision.groups[k]);
        }
        revision.rangeSetAside = true;
        revision.currentSource = -1;
        return;
    }
    RrGeometryScratch::Revision *revision = nullptr;
    const RrGeometryScratch::Chain *owner = nullptr;
    if (slot < program->geometry->revisionIndex.size()) {
        const auto &index = program->geometry->revisionIndex[slot];
        owner = &scratch->chains[size_t(index.first)];
        revision = &scratch->chains[size_t(index.first)]
                        .revisions[size_t(index.second)];
    }
    if (!revision)
        return;
    switch (domain) {
    case RigExecWireSlotDomain::RevisionPacket:
        revision->parameters.valid = false;
        revision->acceptance = eval::RevisionAcceptance::Refuses;
        break;
    case RigExecWireSlotDomain::RevisionTransforms:
        revision->influencesValid = false;
        break;
    case RigExecWireSlotDomain::RevisionDone:
    case RigExecWireSlotDomain::ChainDirty:
        if (revision->rangeRole)
            revision->rangeSetAside = true;
        revision->currentSource = -1;
        revision->resultStatus = "operation cycle";
        revision->ran = false;
        revision->executed = false;
        // An excluded fuse never runs: the version follows the base it
        // passes through, against the base it last carried -- in a chain
        // with groups, the base groups' ids.
        if (owner && !owner->groupBounds.empty()) {
            const size_t groups = owner->groupBounds.size() - 1;
            bool moved = revision->groupIds.size() != groups;
            revision->groupIds.resize(groups);
            for (size_t g = 0; g < groups; ++g) {
                if (revision->groupWritten[g])
                    RrGeoPassBaseGroup(*owner, g, &revision->groups[g]);
                const RigExecGroupSource id =
                    RrGeoSource(-1 - int64_t(g), owner->baseGroups[g].version);
                if (revision->groupIds[g] != id) {
                    revision->groupIds[g] = id;
                    moved = true;
                }
            }
            if (moved)
                ++revision->doneVersion;
        } else if (owner && !RrGeoPointBitsEqual(owner->lastBase,
                                                 revision->passedPoints)) {
            ++revision->doneVersion;
            revision->passedPoints = owner->lastBase;
        }
        break;
    default:
        break;
    }
}

const std::vector<RrVec3f> *
RrReadCrossDomainPoints(const RrProgram *program,
                        const fb::RigExecWireCrossDomainRead &read,
                        std::vector<RrVec3f> &gather)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    for (const auto &candidate : read.points) {
        const auto &chain = scratch->chains[size_t(candidate.first)];
        if (read.finalPoints ? !chain.haveResult : !chain.haveBase)
            continue;
        const auto *points =
            read.finalPoints
                ? &chain.result.Read()
                : RrGeoPointsVersion(chain, size_t(candidate.second), gather);
        if (points)
            return points;
    }
    if (read.points.empty() && read.rawSlot >= 0 &&
        program->inputState.slotHasValue[size_t(read.rawSlot)])
        return RrInputArray<RrVec3f>(program, uint32_t(read.rawSlot));
    return nullptr;
}

bool
RrReadCrossDomainPoint(const RrProgram *program,
                       const fb::RigExecWireCrossDomainRead &read, RrVec3f *out)
{
    std::vector<RrVec3f> gather;
    const auto *points = RrReadCrossDomainPoints(program, read, gather);
    if (!points || read.element < 0 || size_t(read.element) >= points->size())
        return false;
    *out = (*points)[size_t(read.element)];
    return true;
}

const std::vector<RrVec3f> *
RrResolveDeclaredPoints(const RrProgram *program,
                        const RigExecWirePointsBinding &binding,
                        std::vector<RrVec3f> &gather)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    return scratch ? RrGeoResolvePoints(*scratch, binding, gather) : nullptr;
}

bool
RrGeoRevisionLeaf(const RrProgram *program, uint32_t revision, bool *enabled,
                  float *weight, bool *radial, std::string *error)
{
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || !program->geometry ||
        revision >= program->geometry->revisionIndex.size()) {
        if (error)
            *error = "op nodes: revision " + std::to_string(revision) +
                     " is not in the program";
        return false;
    }
    const auto &[chain, r] = program->geometry->revisionIndex[revision];
    const RrGeometryScratch::Revision &rev =
        scratch->chains[size_t(chain)].revisions[size_t(r)];
    *enabled =
        program->geometry->chains[size_t(chain)]
                .revisions[size_t(r)]
                .moverPrim == 0 ||
        RrGeoReadBool(scratch, RrGeoAttrRead(rev, RrGeoAttrEnabled), true);
    *weight = RrReadDefaultWeight(program, size_t(chain), size_t(r));
    *radial = RrGeoReadToken(program, scratch,
                             RrGeoAttrRead(rev, RrGeoAttrWeightBlend),
                             "linear") == "radial";
    return true;
}

bool
RrGeoLookUpRevision(RrProgram *program, const eval::OpLookup &lookup,
                    const RigExecTypeDesc &type, void *value,
                    std::vector<std::string> *lines, std::string *error)
{
    using Read = eval::OpRevisionRead;
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    const auto fail = [&]() {
        if (error)
            *error = "op nodes: revision " + std::to_string(lookup.object) +
                     " has no input " + std::to_string(lookup.read) + "/" +
                     std::to_string(lookup.part) + " of the looked-up type " +
                     type.name;
        return false;
    };
    if (!scratch || !program->geometry ||
        lookup.object >= program->geometry->revisionIndex.size())
        return fail();
    const auto &[chain, r] = program->geometry->revisionIndex[lookup.object];
    RrGeometryScratch::Chain &c = scratch->chains[size_t(chain)];
    RrGeometryScratch::Revision &rev = c.revisions[size_t(r)];
    const auto put = [&](const auto &v) {
        if (!type.triviallyCopyable || type.size != sizeof(v))
            return fail();
        std::memcpy(value, &v, sizeof(v));
        return true;
    };
    const auto lend = [&](const void *data, size_t count) {
        if (!type.borrow)
            return fail();
        type.borrow(value, data, count);
        return true;
    };
    const auto attr = [&](RrGeoAttr name, bool rest = false) {
        return RrGeoAttrRead(rev, name, rest);
    };
    if (lookup.source == uint8_t(eval::OpLookupSource::ExternalInput)) {
        const RigExecWireRevision &wire =
            program->geometry->chains[size_t(chain)].revisions[size_t(r)];
        if (lookup.part < 0 || size_t(lookup.part) >= wire.leafSites.size())
            return fail();
        const RigExecWireExternalDeclaredInput &site =
            wire.leafSites[size_t(lookup.part)];
        const RigExecWireInputTag tag = site.read->tag;
        using K = eval::OpExternalKind;
        const K kind = eval::OpExternalKindOf(type);
        if (RigExecFormatIsArrayTag(tag)) {
            const void *raw = RrReadExternalArray(
                program, site, rev.leafGathers[size_t(lookup.part)]);
            const auto array = [&](RigExecWireInputTag want, auto *none) {
                using V = std::remove_pointer_t<decltype(none)>;
                if (tag != want)
                    return fail();
                const auto *a = static_cast<const V *>(raw);
                return a ? lend(a->data(), a->size()) : lend(nullptr, 0);
            };
            using Tag = RigExecWireInputTag;
            switch (kind) {
            case K::IntArray:
                return array(Tag::IntArray,
                             static_cast<std::vector<int32_t> *>(nullptr));
            case K::FloatArray: {
                if (tag != Tag::DoubleArray)
                    return array(Tag::FloatArray,
                                 static_cast<std::vector<float> *>(nullptr));
                if (rev.lookedUpNarrowed.size() <= size_t(lookup.part))
                    rev.lookedUpNarrowed.resize(size_t(lookup.part) + 1);
                std::vector<float> &narrowed =
                    rev.lookedUpNarrowed[size_t(lookup.part)];
                narrowed.clear();
                if (const auto *a =
                        static_cast<const std::vector<double> *>(raw))
                    for (const double v : *a)
                        narrowed.push_back(float(v));
                return lend(narrowed.data(), narrowed.size());
            }
            case K::DoubleArray:
                return array(Tag::DoubleArray,
                             static_cast<std::vector<double> *>(nullptr));
            case K::Vec2fArray:
                return array(Tag::Vec2fArray,
                             static_cast<std::vector<RrVec2f> *>(nullptr));
            case K::Vec3fArray:
                if (site.time == fb::ExternalInputTime::AtTime &&
                    (site.flavour == fb::ExternalInputFlavour::Resolved ||
                     site.flavour == fb::ExternalInputFlavour::ResolvedOnly ||
                     site.flavour == fb::ExternalInputFlavour::OverlayThenRaw))
                    for (const RigExecWirePointsBinding &binding :
                         wire.pointBindings) {
                        if (binding.inputPath != site.path)
                            continue;
                        if (const std::vector<RrVec3f> *answer =
                                RrGeoResolvePoints(
                                    *scratch, binding,
                                    rev.bindingGathers[size_t(
                                        &binding - wire.pointBindings.data())]))
                            return lend(answer->data(), answer->size());
                        if (binding.diagnoseMiss && lines)
                            lines->push_back(
                                "diag " + program->TextOrEmpty(wire.moverPath) +
                                ": read phase '" +
                                RrGeoPhaseName(program, binding.phase) +
                                "' for " +
                                program->TextOrEmpty(binding.inputPath) +
                                " resolved to nothing; read the authored "
                                "base");
                        break;
                    }
                return array(Tag::Vec3fArray,
                             static_cast<std::vector<RrVec3f> *>(nullptr));
            default:
                return fail();
            }
        }
        RrWireValue scalar;
        if (!RrReadExternalScalar(program, site, &scalar))
            return fail();
        using Tag = RigExecWireInputTag;
        switch (kind) {
        case K::Bool:
            return tag == Tag::Bool ? put(uint8_t(scalar.bits ? 1 : 0))
                                    : fail();
        case K::Int:
            return tag == Tag::Int ? put(int32_t(uint32_t(scalar.bits)))
                                   : fail();
        case K::Float: {
            if (tag == Tag::Double) {
                double d = 0.0;
                std::memcpy(&d, &scalar.bits, sizeof(d));
                return put(float(d));
            }
            if (tag != Tag::Float)
                return fail();
            const uint32_t bits = uint32_t(scalar.bits);
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            return put(v);
        }
        case K::Double: {
            // A dial reading a float widens it.
            if (tag == Tag::Float) {
                const uint32_t bits = uint32_t(scalar.bits);
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                return put(double(f));
            }
            if (tag != Tag::Double)
                return fail();
            double v = 0.0;
            std::memcpy(&v, &scalar.bits, sizeof(v));
            return put(v);
        }
        case K::Vec3f:
            return tag == Tag::Vec3f ? put(scalar.vec3f) : fail();
        case K::Mat4d:
            return tag == Tag::Matrix4d ? put(scalar.matrix) : fail();
        default:
            return fail();
        }
    }
    switch (Read(lookup.read)) {
    case Read::RestPoints:
        RrGeoReadVec3fArray(program, scratch, attr(RrGeoAttrRestPoints, true),
                            nullptr, &rev.lookedUpRest);
        return lend(rev.lookedUpRest.data(), rev.lookedUpRest.size());
    case Read::MushSmoothWeights:
        RrGeoReadFloatArray(program, scratch, attr(RrGeoAttrSmoothWeights),
                            &rev.lookedUpSmoothWeights);
        return lend(rev.lookedUpSmoothWeights.data(),
                    rev.lookedUpSmoothWeights.size());
    case Read::ChainBase:
        return lend(c.lastBase.data(), c.lastBase.size());
    case Read::BlendChannelWeight:
        if (lookup.part < 0 ||
            size_t(lookup.part) >= rev.blendChannelGroups.size())
            return fail();
        return put(RrReadBlendWeight(program, size_t(chain), size_t(r), false,
                                     size_t(lookup.part)));
    case Read::BlendSampleActivation:
    case Read::BlendSamplePoints:
    case Read::BlendSampleOffsets:
    case Read::BlendSampleIndices: {
        const RigExecWireRevision &wire =
            program->geometry->chains[size_t(chain)].revisions[size_t(r)];
        size_t ch = 0;
        int s = lookup.part;
        while (ch < wire.blendChannels.size() && s >= 0 &&
               size_t(s) >= wire.blendChannels[ch].samples.size())
            s -= int(wire.blendChannels[ch++].samples.size());
        if (s < 0 || ch >= wire.blendChannels.size())
            return fail();
        const RigExecWireBlendSample &sample =
            wire.blendChannels[ch].samples[size_t(s)];
        switch (Read(lookup.read)) {
        case Read::BlendSampleActivation:
            return put(RrReadBlendActivation(program, size_t(chain), size_t(r),
                                             false, ch, size_t(s)));
        case Read::BlendSamplePoints: {
            const std::vector<RrVec3f> *phased =
                sample.pointBinding
                    ? RrGeoResolvePoints(*scratch, *sample.pointBinding,
                                         rev.sampleGathers[size_t(lookup.part)])
                    : nullptr;
            if (phased)
                return lend(phased->data(), phased->size());
            const std::vector<RrVec3f> *points =
                sample.pointsRead
                    ? RrArrayRead<RrVec3f>(program, *sample.pointsRead)
                    : scratch->blendPoints[size_t(chain)][size_t(r)][ch]
                                          [size_t(s)];
            if (!points)
                points = &scratch->noPoints;
            return lend(points->data(), points->size());
        }
        default:
            break;
        }
        if (size_t(chain) >= scratch->blendSources.size() ||
            size_t(r) >= scratch->blendSources[size_t(chain)].size() ||
            ch >= scratch->blendSources[size_t(chain)][size_t(r)].size() ||
            size_t(s) >=
                scratch->blendSources[size_t(chain)][size_t(r)][ch].size())
            return fail();
        const RrGeometryScratch::SparseSource &source =
            scratch->blendSources[size_t(chain)][size_t(r)][ch][size_t(s)];
        RrGeoRead at;
        at.rest = true;
        at.owner = &rev;
        if (Read(lookup.read) == Read::BlendSampleOffsets) {
            at.path = source.offsetsPath;
            at.row = source.offsetsRow;
            const std::vector<RrVec3f> *offsets =
                RrGeoArraySource<RrVec3f>(program, scratch, at);
            return offsets ? lend(offsets->data(), offsets->size())
                           : lend(nullptr, 0);
        }
        at.path = source.indicesPath;
        at.row = source.indicesRow;
        const std::vector<int> *indices =
            RrGeoArraySource<int>(program, scratch, at);
        return indices ? lend(indices->data(), indices->size())
                       : lend(nullptr, 0);
    }
    case Read::SkinWeights:
        RrGeoReadFloatArray(program, scratch, attr(RrGeoAttrJointWeights),
                            &rev.lookedUpSmoothWeights);
        return lend(rev.lookedUpSmoothWeights.data(),
                    rev.lookedUpSmoothWeights.size());
    case Read::SkinIndices: {
        const std::vector<int> *indices = RrGeoArraySource<int>(
            program, scratch, attr(RrGeoAttrJointIndices));
        return indices ? lend(indices->data(), indices->size())
                       : lend(nullptr, 0);
    }
    case Read::SkinElementSize:
        return put(
            int32_t(RrGeoReadInt(scratch, attr(RrGeoAttrElementSize), 1)));
    case Read::SkinMethod: {
        const auto read = RrGeoPathRead(scratch, attr(RrGeoAttrSkinningMethod),
                                        int(RigExecWireInputTag::Token));
        const std::string text = read && read->tag == RrPathValue::Tag::Token
                                     ? program->TextOrEmpty(read->token)
                                     : std::string("classicLinear");
        return put(int32_t(text == "classicLinear"    ? 0
                           : text == "dualQuaternion" ? 1
                                                      : -1));
    }
    case Read::LatticeRestCage:
    case Read::LatticeLiveCage: {
        const bool rest = Read(lookup.read) == Read::LatticeRestCage;
        const RrGeoRead at = RrGeoBindingRead(rev, RrGeoBindCagePoints, rest);
        if (!rest) {
            const RigExecWireRevision &wire =
                program->geometry->chains[size_t(chain)].revisions[size_t(r)];
            for (const RigExecWirePointsBinding &binding : wire.pointBindings) {
                if (binding.inputPath != at.path)
                    continue;
                if (const std::vector<RrVec3f> *answer = RrGeoResolvePoints(
                        *scratch, binding,
                        rev.bindingGathers[size_t(&binding -
                                                  wire.pointBindings.data())]))
                    return lend(answer->data(), answer->size());
                if (binding.diagnoseMiss && lines)
                    lines->push_back(
                        "diag " + program->TextOrEmpty(wire.moverPath) +
                        ": read phase '" +
                        RrGeoPhaseName(program, binding.phase) + "' for " +
                        program->TextOrEmpty(binding.inputPath) +
                        " resolved to nothing; read the authored base");
                break;
            }
        }
        std::vector<RrVec3f> &cage = rev.lookedUpCages[rest ? 0 : 1];
        RrGeoReadVec3fArray(program, scratch, at, nullptr, &cage);
        return lend(cage.data(), cage.size());
    }
    case Read::WireRestCurve:
    case Read::WireLiveCurve: {
        const bool rest = Read(lookup.read) == Read::WireRestCurve;
        const RrGeoRead at =
            RrGeoBindingRead(rev, RrGeoBindDriverCurvePoints, rest);
        if (!rest) {
            const RigExecWireRevision &wire =
                program->geometry->chains[size_t(chain)].revisions[size_t(r)];
            for (const RigExecWirePointsBinding &binding : wire.pointBindings) {
                if (binding.inputPath != at.path)
                    continue;
                if (const std::vector<RrVec3f> *answer = RrGeoResolvePoints(
                        *scratch, binding,
                        rev.bindingGathers[size_t(&binding -
                                                  wire.pointBindings.data())]))
                    return lend(answer->data(), answer->size());
                if (binding.diagnoseMiss && lines)
                    lines->push_back(
                        "diag " + program->TextOrEmpty(wire.moverPath) +
                        ": read phase '" +
                        RrGeoPhaseName(program, binding.phase) + "' for " +
                        program->TextOrEmpty(binding.inputPath) +
                        " resolved to nothing; read the authored base");
                break;
            }
        }
        std::vector<RrVec3f> &curve = rev.lookedUpCurves[rest ? 0 : 1];
        RrGeoReadVec3fArray(program, scratch, at, nullptr, &curve);
        return lend(curve.data(), curve.size());
    }
    case Read::WireOrder:
        RrGeoReadIntArray(
            program, scratch,
            RrGeoBindingRead(rev, RrGeoBindDriverCurveOrder, true),
            &rev.lookedUpOrder);
        return put(
            int32_t(rev.lookedUpOrder.empty() ? 0 : rev.lookedUpOrder[0]));
    case Read::WireKnots:
        RrGeoReadDoubleArray(
            program, scratch,
            RrGeoBindingRead(rev, RrGeoBindDriverCurveKnots, true),
            &rev.lookedUpKnots);
        return lend(rev.lookedUpKnots.data(), rev.lookedUpKnots.size());
    case Read::WireDropoff:
        return put(RigExecReal(RrGeoReadFloat(
            program, scratch, attr(RrGeoAttrDropoffDistance), 0.0f)));
    case Read::WireBindCoords: {
        rev.lookedUpBinds.clear();
        if (program->geometry->chains[size_t(chain)]
                .revisions[size_t(r)]
                .binding->bindCoords != 0)
            RrGeoReadVec2fArray(program, scratch,
                                RrGeoBindingRead(rev, RrGeoBindBindCoords),
                                &rev.lookedUpBinds);
        return lend(rev.lookedUpBinds.data(), rev.lookedUpBinds.size());
    }
    case Read::WireDriverWeights:
    case Read::WireBaseWeights: {
        const bool base = Read(lookup.read) == Read::WireBaseWeights;
        std::vector<float> &held = rev.lookedUpWireWeights[base ? 1 : 0];
        RrGeoReadFloatArray(
            program, scratch,
            attr(base ? RrGeoAttrDriverBaseWeights : RrGeoAttrDriverWeights),
            &held);
        return lend(held.data(), held.size());
    }
    case Read::WirePosedPoints:
        return put(
            uint8_t(RrGeoReadToken(program, scratch, attr(RrGeoAttrPointFrame),
                                   "rest") == "posed"
                        ? 1
                        : 0));
    case Read::WirePosedDelta:
        return put(uint8_t(RrGeoReadToken(program, scratch,
                                          attr(RrGeoAttrDriverDeltaFrame),
                                          "local") == "posed"
                               ? 1
                               : 0));
    case Read::TopologyCounts:
    case Read::TopologyIndices:
    case Read::MushEdges: {
        const Read read = Read(lookup.read);
        std::vector<int> &held =
            rev.lookedUpInts[read == Read::TopologyCounts    ? 0
                             : read == Read::TopologyIndices ? 1
                                                             : 2];
        RrGeoReadIntArray(program, scratch,
                          read == Read::TopologyCounts
                              ? RrGeoBindingRead(rev, RrGeoBindTopologyCounts)
                          : read == Read::TopologyIndices
                              ? RrGeoBindingRead(rev, RrGeoBindTopologyIndices)
                              : attr(RrGeoAttrEdges, true),
                          &held);
        return lend(held.data(), held.size());
    }
    case Read::MushIterations:
        return put(
            int32_t(RrGeoReadInt(scratch, attr(RrGeoAttrIterations), 10)));
    case Read::LatticeDivisions: {
        const RrVec3i d =
            RrGeoReadVec3i(scratch, attr(RrGeoAttrDivisions), RrVec3i(0, 0, 0));
        std::vector<int> &held = rev.lookedUpInts[3];
        held = {d[0], d[1], d[2]};
        return lend(held.data(), held.size());
    }
    case Read::LatticeEvaluation: {
        const std::string evaluation = RrGeoReadToken(
            program, scratch, attr(RrGeoAttrEvaluation), "legacy");
        return put(int32_t(evaluation == "legacy"        ? 0
                           : evaluation == "regularGrid" ? 1
                                                         : -1));
    }
    case Read::LatticeInterpolation: {
        std::vector<int> &held = rev.lookedUpInts[4];
        held.assign(3, -1);
        const RrGeoAttr axes[3] = {RrGeoAttrInterpolationU,
                                   RrGeoAttrInterpolationV,
                                   RrGeoAttrInterpolationW};
        for (size_t a = 0; a < 3; ++a) {
            RigExecLatticeInterpolation mode;
            if (RigExecLatticeInterpolationFromString(
                    RrGeoReadToken(program, scratch, attr(axes[a]), "bspline"),
                    &mode))
                held[a] = int(mode);
        }
        return lend(held.data(), held.size());
    }
    case Read::LatticeOrigin:
    case Read::LatticeSpacing: {
        const bool origin = Read(lookup.read) == Read::LatticeOrigin;
        const RrVec3f axes = RrGeoReadVec3f(
            scratch, attr(origin ? RrGeoAttrOrigin : RrGeoAttrSpacing),
            origin ? RrVec3f(-0.5f, -0.5f, -0.5f) : RrVec3f(1.0f, 1.0f, 1.0f));
        std::vector<float> &held = rev.lookedUpFloats[origin ? 0 : 1];
        held = {axes[0], axes[1], axes[2]};
        return lend(held.data(), held.size());
    }
    case Read::LatticeStrength:
        return put(
            RrGeoReadFloat(program, scratch, attr(RrGeoAttrStrength), 1.0f));
    case Read::LatticeMask: {
        std::vector<float> &held = rev.lookedUpFloats[2];
        RrGeoReadFloatArray(program, scratch, attr(RrGeoAttrMask), &held);
        return lend(held.data(), held.size());
    }
    case Read::LatticeCageMatrix:
    case Read::LatticeTargetMatrix: {
        const RrMat4r m = RrGeoReadMatrix(
            scratch, attr(Read(lookup.read) == Read::LatticeCageMatrix
                              ? RrGeoAttrCageMatrix
                              : RrGeoAttrTargetMatrix));
        if (!type.triviallyCopyable || type.size != sizeof(m))
            return fail();
        std::memcpy(value, &m, sizeof(m));
        return true;
    }
    case Read::LatticePointSpace: {
        const std::string space = RrGeoReadToken(
            program, scratch, attr(RrGeoAttrPointSpace), "local");
        return put(int32_t(space == "local" ? 0 : space == "common" ? 1 : -1));
    }
    case Read::WrinkleSettings: {
        const auto real = [&](RrGeoAttr name, float fallback) {
            return RigExecReal(
                RrGeoReadFloat(program, scratch, attr(name), fallback));
        };
        const auto flag = [&](RrGeoAttr name) {
            return RrGeoReadBool(scratch, attr(name), true) ? RigExecReal(1.0)
                                                            : RigExecReal(0.0);
        };
        rev.lookedUpSettings = {
            RigExecReal(RrGeoReadInt(scratch, attr(RrGeoAttrIterations), 80)),
            RigExecReal(
                RrGeoReadInt(scratch, attr(RrGeoAttrNeighborDistance), 2)),
            real(RrGeoAttrRestLengthScale, 1.0f),
            real(RrGeoAttrStretchStiffness, 1.0f),
            real(RrGeoAttrCompressionStiffness, 1.0f),
            real(RrGeoAttrBendStiffness, 0.1f),
            real(RrGeoAttrMaxDisplacement, 0.2f),
            flag(RrGeoAttrPinBorders),
            flag(RrGeoAttrTangentPlaneCollisions),
            real(RrGeoAttrTangentPlaneInset, 0.0f),
            real(RrGeoAttrWrinkleScale, 1.0f),
            RigExecReal(
                RrGeoReadInt(scratch, attr(RrGeoAttrSmoothingIterations), 0))};
        return lend(rev.lookedUpSettings.data(), rev.lookedUpSettings.size());
    }
    case Read::WrinkleTopology: {
        const std::string topology =
            RrGeoReadToken(program, scratch, attr(RrGeoAttrTopology, true),
                           SchemaValueText::cloth);
        return put(int32_t(topology == SchemaValueText::cloth           ? 0
                           : topology == SchemaValueText::surfaceStruts ? 1
                                                                        : -1));
    }
    case Read::WrinklePinPoints:
        RrGeoReadIntArray(program, scratch, attr(RrGeoAttrPinPoints, true),
                          &rev.lookedUpPins);
        return lend(rev.lookedUpPins.data(), rev.lookedUpPins.size());
    case Read::DriverFrames: {
        const int64_t solver = program->geometry->chains[size_t(chain)]
                                   .revisions[size_t(r)]
                                   .driverFramesSolver;
        if (solver < 0 || size_t(solver) >= program->store.aggregates.size() ||
            type.element || type.size != sizeof(rigExecRig::PointFrameArray))
            return fail();
        const RrPointFrameArray &from =
            program->store.aggregates[size_t(solver)];
        auto &out = *static_cast<rigExecRig::PointFrameArray *>(value);
        const auto landmarks = [](const std::array<RrVec3r, 4> &in,
                                  rigExecRig::PointLandmarks *to) {
            for (size_t i = 0; i < 4; ++i)
                (*to)[i] = RigExecConvertVec3<rigExecStd::Vec3r>(in[i]);
        };
        out.frames.Resize(from.frames.size());
        out.rests.Resize(from.rests.size());
        for (size_t k = 0; k < from.frames.size(); ++k) {
            landmarks(from.frames[k].points, &out.frames[k].points);
            out.frames[k].flags = from.frames[k].flags;
        }
        for (size_t k = 0; k < from.rests.size(); ++k)
            landmarks(from.rests[k], &out.rests[k]);
        return true;
    }
    case Read::MushStep:
        return put(RrGeoReadFloat(program, scratch, attr(RrGeoAttrStep), 0.5f));
    case Read::MushPinBorders:
        return put(uint8_t(
            RrGeoReadBool(scratch, attr(RrGeoAttrPinBorders), true) ? 1 : 0));
    case Read::MushDistanceWeight:
        return put(RrGeoReadFloat(program, scratch,
                                  attr(RrGeoAttrDistanceWeight), 0.0f));
    case Read::MushDisplacement:
        return put(RrGeoReadFloat(program, scratch, attr(RrGeoAttrDisplacement),
                                  1.0f));
    case Read::MushInwardConstraint:
        return put(RrGeoReadFloat(program, scratch,
                                  attr(RrGeoAttrInwardConstraint), 0.0f));
    case Read::MushOutwardConstraint:
        return put(RrGeoReadFloat(program, scratch,
                                  attr(RrGeoAttrOutwardConstraint), 0.0f));
    case Read::MushSmoothing: {
        RigExecDeltaMushSmoothing smoothing;
        return put(
            int32_t(RigExecParseDeltaMushSmoothing(
                        RrGeoReadToken(program, scratch,
                                       attr(RrGeoAttrSmoothing, true), "rest"),
                        &smoothing)
                        ? int32_t(smoothing)
                        : -1));
    }
    case Read::MushFrameTransport: {
        RigExecDeltaMushFrameTransport transport;
        return put(int32_t(
            RigExecParseDeltaMushFrameTransport(
                RrGeoReadToken(program, scratch,
                               attr(RrGeoAttrFrameTransport, true), "vertex"),
                &transport)
                ? int32_t(transport)
                : -1));
    }
    case Read::MushOnlySmooth:
        return put(uint8_t(
            RrGeoReadBool(scratch, attr(RrGeoAttrOnlySmooth), false) ? 1 : 0));
    case Read::MushComputationToTarget: {
        const RrMat4r m =
            RrGeoReadMatrix(scratch, attr(RrGeoAttrComputationToTarget));
        if (!type.triviallyCopyable || type.size != sizeof(m))
            return fail();
        std::memcpy(value, &m, sizeof(m));
        return true;
    }
    case Read::SurfacePoints: {
        const RrGeoRead at = RrGeoBindingRead(rev, RrGeoBindSurfacePoints);
        const RigExecWireRevision &wire =
            program->geometry->chains[size_t(chain)].revisions[size_t(r)];
        for (const RigExecWirePointsBinding &binding : wire.pointBindings) {
            if (binding.inputPath != at.path)
                continue;
            if (const std::vector<RrVec3f> *answer = RrGeoResolvePoints(
                    *scratch, binding,
                    rev.bindingGathers[size_t(&binding -
                                              wire.pointBindings.data())]))
                return lend(answer->data(), answer->size());
            if (binding.diagnoseMiss && lines)
                lines->push_back(
                    "diag " + program->TextOrEmpty(wire.moverPath) +
                    ": read phase '" + RrGeoPhaseName(program, binding.phase) +
                    "' for " + program->TextOrEmpty(binding.inputPath) +
                    " resolved to nothing; read the authored base");
            break;
        }
        RrGeoReadVec3fArray(program, scratch, at, nullptr,
                            &rev.lookedUpSurface);
        return lend(rev.lookedUpSurface.data(), rev.lookedUpSurface.size());
    }
    case Read::SnapMode: {
        const std::string mode = RrGeoReadToken(
            program, scratch, attr(RrGeoAttrSnapMode), "onSurface");
        return put(int32_t(mode == "onSurface"        ? 0
                           : mode == "inside"         ? 1
                           : mode == "outside"        ? 2
                           : mode == "outsideSurface" ? 3
                                                      : -1));
    }
    case Read::SnapOffset:
        return put(
            RrGeoReadFloat(program, scratch, attr(RrGeoAttrOffset), 0.0f));
    case Read::SnapMask:
        RrGeoReadFloatArray(program, scratch, attr(RrGeoAttrMask),
                            &rev.lookedUpMask);
        return lend(rev.lookedUpMask.data(), rev.lookedUpMask.size());
    case Read::SurfaceMatrix:
    case Read::SurfaceTargetMatrix: {
        const RrMat4r m = RrGeoReadMatrix(
            scratch, attr(Read(lookup.read) == Read::SurfaceMatrix
                              ? RrGeoAttrSurfaceMatrix
                              : RrGeoAttrTargetMatrix));
        if (!type.triviallyCopyable || type.size != sizeof(m))
            return fail();
        std::memcpy(value, &m, sizeof(m));
        return true;
    }
    case Read::SurfacePointSpace: {
        const std::string space = RrGeoReadToken(
            program, scratch, attr(RrGeoAttrPointSpace), "local");
        return put(int32_t(space == "local" ? 0 : space == "common" ? 1 : -1));
    }
    case Read::RibbonBindCoords:
        RrGeoReadVec2fArray(program, scratch,
                            RrGeoBindingRead(rev, RrGeoBindBindCoords),
                            &rev.lookedUpBind);
        return lend(rev.lookedUpBind.data(), rev.lookedUpBind.size());
    default:
        return fail();
    }
}

void
RrGeoLookupGroups(const RrProgram *program, const eval::OpLookup &lookup,
                  const uint32_t **groups, size_t *count)
{
    *groups = nullptr;
    *count = 0;
    const auto *scratch =
        static_cast<const RrGeometryScratch *>(program->geo.get());
    if (!scratch || !program->geometry || lookup.part < 0 ||
        lookup.object >= program->geometry->revisionIndex.size())
        return;
    const auto &[chain, r] = program->geometry->revisionIndex[lookup.object];
    const RrGeometryScratch::Revision &rev =
        scratch->chains[size_t(chain)].revisions[size_t(r)];
    const auto &reached = rev.blendChannelGroups;
    if (size_t(lookup.part) >= reached.size())
        return;
    *groups = reached[size_t(lookup.part)].data();
    *count = reached[size_t(lookup.part)].size();
}

bool
RrGeoBuildCurrentPhasePacket(RrProgram *program, size_t chain, size_t revision,
                             bool *missing)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    RrGeometryScratch::Revision &rev =
        scratch->chains[chain].revisions[revision];
    const RigExecWireRevision &wire =
        (*program->geometry).chains[chain].revisions[revision];
    auto &store = program->store;
    *missing = false;
    if (wire.weightCurrentPhase && wire.weightObject >= 0) {
        const size_t object = size_t(wire.weightObject);
        if (object >= store.weightPackets.size()) {
            *missing = true;
            return false;
        }
        const auto &field = store.weightFieldResults[size_t(wire.weightField)];
        if (!field.ok)
            return false;
        RrGeoWeightPacket packet;
        packet.representation = SchemaValueText::dense;
        packet.rangePolicy = program->TextOrEmpty(
            program->geometry->weightObjects[object].rangePolicy);
        const bool same =
            rev.currentPhaseArrays &&
            rev.currentPhaseArrays->values.size() == field.values.size() &&
            (field.values.empty() ||
             std::memcmp(rev.currentPhaseArrays->values.data(),
                         field.values.data(),
                         field.values.size() * sizeof(float)) == 0);
        if (!same) {
            auto arrays = std::make_shared<RrGeoWeightPacket::Arrays>();
            arrays->values = field.values;
            rev.currentPhaseArrays = std::move(arrays);
        }
        packet.arrays = rev.currentPhaseArrays;
        packet.defaultWeight = 0.0f;
        packet.valid = true;
        rev.currentPhasePacket = std::move(packet);
    }
    return true;
}

void
RrGeoPublishRevisionWeights(RrProgram *program, size_t chain, size_t revision,
                            int id, size_t count)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    RrGeometryScratch::Revision &rev =
        scratch->chains[chain].revisions[revision];
    const RigExecWireRevision &wire =
        (*program->geometry).chains[chain].revisions[revision];
    auto &store = program->store;
    rev.weightFieldPublished = false;
    if (wire.weightObject >= 0 &&
        size_t(wire.weightObject) < store.weightPackets.size()) {
        const RrGeoWeightPacket packet =
            wire.weightCurrentPhase
                ? rev.currentPhasePacket
                : RrGeoStorePacket(
                      program, store.weightPackets[size_t(wire.weightObject)],
                      &rev.nativePacketCache);
        if (packet.valid) {
            const size_t logicalCount =
                wire.weightOperationDomain ? size_t(1) : count;
            const bool shared =
                !wire.weightCurrentPhase && packet.arrays != nullptr;
            if (!shared || packet.arrays != rev.weightFieldArrays ||
                rev.weightFieldCount != logicalCount) {
                std::vector<float> &resolved = rev.resolveScratch;
                RrRetainedPrepare(&resolved, logicalCount);
                if (!packet.ResolveAll(logicalCount, &resolved)) {
                    resolved.assign(logicalCount, 0.0f);
                    for (size_t i = 0; i < logicalCount; ++i) {
                        const float w = packet.Resolve(i, logicalCount);
                        resolved[i] = w < 0.0f ? 0.0f : w;
                    }
                }
                const std::vector<float> &held = rev.weightField.Read();
                if (held.size() != resolved.size() ||
                    (!held.empty() &&
                     std::memcmp(held.data(), resolved.data(),
                                 held.size() * sizeof(float)) != 0)) {
                    if (id >= 0 && size_t(id) < store.revisionPublish.size()) {
                        store.revisionPublish[size_t(id)].weightField.clear();
                    }
                    rev.weightField.swap(resolved);
                    ++rev.weightFieldVersion;
                }
                rev.weightFieldArrays = shared ? packet.arrays : nullptr;
                rev.weightFieldCount = logicalCount;
            }
            rev.weightFieldPublished = true;
        }
    }
    if (id >= 0 && size_t(id) < store.revisionPublish.size()) {
        store.revisionPublish[size_t(id)].weightFieldPublished =
            rev.weightFieldPublished;
        store.revisionPublish[size_t(id)].weightField = rev.weightField;
    }
}

bool
RrGeoStoreRevisionEnabled(RrProgram *program, uint32_t revision, bool enabled,
                          std::string *error)
{
    auto *scratch = static_cast<RrGeometryScratch *>(program->geo.get());
    if (!scratch || !program->geometry ||
        revision >= program->geometry->revisionIndex.size()) {
        if (error)
            *error = "op nodes: revision " + std::to_string(revision) +
                     " is not in the program";
        return false;
    }
    const auto &[chain, r] = program->geometry->revisionIndex[revision];
    RrGeometryScratch::Chain &c = scratch->chains[size_t(chain)];
    RrGeometryScratch::Revision &rev = c.revisions[size_t(r)];
    rev.parameters.enabled = enabled;
    rev.status = RrGeoStatusForParameters(rev.parameters, std::string());
    bool missing = false;
    if (!RrGeoBuildCurrentPhasePacket(program, size_t(chain), size_t(r),
                                      &missing) ||
        c.groupBounds.empty()) {
        rev.weightFieldPublished = false;
        program->store.revisionPublish[revision].weightFieldPublished = false;
        return true;
    }
    RrGeoPublishRevisionWeights(program, size_t(chain), size_t(r),
                                int(revision), size_t(c.groupBounds.back()));
    return true;
}

bool
RrGeoPrepareDerived(RrProgram *program, size_t id)
{
    RrGeometryScratch *scratch = RrGeoScratch(program);
    const RigExecWireDomainGeometry &geo = *program->geometry;
    RrGeometryScratch::Derived &d = scratch->derived[id];
    RrStore &store = program->store;
    d.haveBase = d.sampleHaveBase;
    store.derivedHaveBase[id] = d.haveBase ? 1 : 0;
    store.derivedPublish[id].haveBase = false;
    bool reset = false;
    if (d.haveBase) {
        if (d.haveResult && d.sampledBase.size() != d.lastBase.size()) {
            reset = !d.result.empty();
            d.haveResult = false;
            d.result.clear();
            RrGeoResetRevision(&d.revision);
        }
        if (d.revision.created) {
            ++d.createdCount;
            ++d.scheduleCount;
            d.revision.created = false;
        }
        d.baseDirty =
            !d.haveResult || !eval::PointsBitsEqualBody(
                                 d.sampledBase.data(), d.sampledBase.size(),
                                 d.lastBase.data(), d.lastBase.size());
        if (d.baseDirty)
            d.lastBase = d.sampledBase;
    }
    const size_t chain = size_t(geo.derivedIndex[id].first);
    if (d.haveBase && chain < store.chainHaveBase.size() &&
        store.chainHaveBase[chain])
        return true;
    if (reset)
        ++d.resultVersion;
    return false;
}

bool
RrGeoLookUpDerived(RrProgram *program, const eval::OpLookup &lookup,
                   const RigExecTypeDesc &type, void *value, std::string *error)
{
    RrGeometryScratch *scratch = RrGeoScratch(program);
    const auto fail = [&]() {
        if (error)
            *error = "op nodes: derived target " +
                     std::to_string(lookup.object) + " has no input " +
                     std::to_string(lookup.read) + " of the looked-up type";
        return false;
    };
    if (!scratch || lookup.object >= scratch->derived.size())
        return fail();
    const auto put = [&](const auto &v) {
        if (!type.triviallyCopyable || type.size != sizeof(v))
            return fail();
        std::memcpy(value, &v, sizeof(v));
        return true;
    };
    const auto lend = [&](const void *data, size_t count) {
        if (!type.borrow)
            return fail();
        type.borrow(value, data, count);
        return true;
    };
    using Read = eval::OpDerivedRead;
    const auto &entry = program->geometry->derivedIndex[lookup.object];
    const size_t chain = size_t(entry.first);
    const RigExecWireRevision &wire = *program->geometry->chains[chain]
                                           .derived[size_t(entry.second)]
                                           .revision;
    RrGeometryScratch::Derived &d = scratch->derived[lookup.object];
    const RrGeometryScratch::Revision &rev = d.revision;
    const auto vec = [&](RrGeoAttr attr, const RrVec3r &fallback) {
        const auto read = RrGeoPathRead(scratch, RrGeoAttrRead(rev, attr));
        if (read && read->tag == RrPathValue::Tag::Vec3d)
            return RrVec3r(RigExecToReal(read->vec[0]),
                           RigExecToReal(read->vec[1]),
                           RigExecToReal(read->vec[2]));
        return fallback;
    };
    const Read read = Read(lookup.read);
    switch (read) {
    case Read::Points: {
        const std::vector<RrVec3f> &points =
            scratch->chains[chain].result.Read();
        return lend(points.data(), points.size());
    }
    case Read::BasePoints: {
        const std::vector<RrVec3f> &base =
            RrGeoChainBase(program, scratch->chains[chain]);
        return lend(base.data(), base.size());
    }
    case Read::Widths:
        RrGeoReadFloatArray(program, scratch,
                            RrGeoBindingRead(rev, RrGeoBindWidths), &d.widths);
        return lend(d.widths.data(), d.widths.size());
    case Read::Counts:
    case Read::Indices: {
        const bool counts = read == Read::Counts;
        std::vector<int> &ints = counts ? d.counts : d.indices;
        RrGeoReadIntArray(program, scratch,
                          RrGeoBindingRead(rev, counts
                                                    ? RrGeoBindTopologyCounts
                                                    : RrGeoBindTopologyIndices),
                          &ints);
        return lend(ints.data(), ints.size());
    }
    case Read::Dials: {
        d.dials.clear();
        for (size_t k = 0; k < wire.shaderDials.size(); ++k) {
            RrGeoRead dial;
            dial.owner = &rev;
            dial.path = wire.shaderDials[k];
            dial.row = k < rev.dialRead.size() ? rev.dialRead[k] : -1;
            d.dials.push_back(RrGeoReadDouble(program, scratch, dial, 0.0));
        }
        return lend(d.dials.data(), d.dials.size());
    }
    case Read::WorldToMesh:
        return put(RrWireAffineToMat4(wire.meshWorldInverse));
    case Read::FrameBase:
    case Read::FrameFinal:
    case Read::FrameMask: {
        // Each a world frame as rest * computeMatrix at base or at final.
        const RrPoseScratch *pose = runtimePoseDetail::_RrScratch(program);
        const RrStore &store = program->store;
        const int32_t slots[3] = {wire.transformSlot, wire.transformSpaceSlot,
                                  wire.carrySpaceSlot};
        const auto resolved = [&](size_t k) {
            const int32_t slot = slots[k];
            return slot >= 0 && pose &&
                   size_t(slot) < pose->restFrames.size() &&
                   size_t(slot) < store.baseMatrix.size() &&
                   size_t(slot) < store.finalMatrix.size() &&
                   pose->restFrames[size_t(slot)].IsValid();
        };
        if (read == Read::FrameMask) {
            uint32_t mask = 0;
            for (size_t k = 0; k < 3; ++k)
                mask |= resolved(k) ? uint32_t(1) << k : 0u;
            return put(mask);
        }
        if (lookup.part < 0 || lookup.part > 2)
            return fail();
        const size_t k = size_t(lookup.part);
        RrMat4r frame;
        frame.SetIdentity();
        if (resolved(k)) {
            const size_t slot = size_t(slots[k]);
            RrMat4r rest;
            rest.SetIdentity();
            RrPointsToMatrix(RrIdentityLandmarks(),
                             pose->restFrames[slot].points, &rest);
            frame = rest * (read == Read::FrameBase ? store.baseMatrix[slot]
                                                    : store.finalMatrix[slot]);
        }
        return put(frame);
    }
    case Read::RayOrigin:
        return put(vec(RrGeoAttrRayOrigin, RrVec3r(0.0, 0.0, 0.0)));
    case Read::RayDirection:
        return put(vec(RrGeoAttrRayDirection, RrVec3r(0.0, 0.0, 1.0)));
    case Read::RayUp:
        return put(vec(RrGeoAttrRayUp, RrVec3r(0.0, 1.0, 0.0)));
    case Read::ShaderOffset: {
        RrMat4d offset;
        offset.SetIdentity();
        if (const auto held = RrGeoPathRead(
                scratch, RrGeoAttrRead(rev, RrGeoAttrShaderOffset))) {
            if (held->tag == RrPathValue::Tag::Matrix4d)
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        offset[i][j] = held->matrix[size_t(i * 4 + j)];
        }
        return put(offset);
    }
    case Read::Reproject: {
        const uint8_t reproject =
            RrGeoReadToken(program, scratch,
                           RrGeoAttrRead(rev, RrGeoAttrProjectionMode),
                           "material") == "reproject"
                ? 1
                : 0;
        return put(reproject);
    }
    }
    return fail();
}

bool
RrGeoStoreDerived(RrProgram *program, size_t step,
                  const eval::OpHostOutput &output, const void *value,
                  std::string *error)
{
    RrGeometryScratch *scratch = RrGeoScratch(program);
    RrStore &store = program->store;
    const size_t id = output.object;
    if (!scratch || id >= scratch->derived.size()) {
        if (error)
            *error = "op nodes: no derived target " + std::to_string(id);
        return false;
    }
    RrGeometryScratch::Derived &d = scratch->derived[id];
    const auto &entry = program->geometry->derivedIndex[id];
    const uint8_t op = program->geometry->chains[size_t(entry.first)]
                           .derived[size_t(entry.second)]
                           .revision->op;
    if (op == RrGeoOpSurfaceProjector || op == RrGeoOpShaderDials) {
        RrDerivedPublish &publish = store.derivedPublish[id];
        static_assert(sizeof(rigExecStd::Mat4d) == sizeof(publish.matrix),
                      "a derived matrix copies as one");
        std::memcpy(&publish.matrix, value, sizeof(publish.matrix));
        publish.matrixTarget = true;
        publish.haveMatrix = true;
        publish.haveBase = true;
        d.haveResult = true;
        if (step < store.stepOutputs.size()) {
            RrStepCounters &counters = store.stepOutputs[step].counters;
            counters.revisionsBuilt = 1;
            counters.chainsBuilt = 1;
        }
        return true;
    }
    const auto &in =
        *static_cast<const rigExecStd::RigExecArray<rigExecStd::Vec3f> *>(
            value);
    static_assert(sizeof(rigExecStd::Vec3f) == sizeof(RrVec3f),
                  "derived values copy as points");
    const auto *points = reinterpret_cast<const RrVec3f *>(in.Data());
    if (in.Size() != d.lastBase.size()) {
        if (error)
            *error = "op nodes: " + std::to_string(in.Size()) +
                     " values recomputed for an authored value of " +
                     std::to_string(d.lastBase.size());
        return false;
    }
    if (step < store.stepOutputs.size()) {
        RrStepCounters &counters = store.stepOutputs[step].counters;
        counters.revisionsBuilt = 1;
        counters.revisionsExecuted = 1;
        counters.chainsBuilt = 1;
        counters.revisionsCreated += d.createdCount;
        counters.schedulesBuilt += d.scheduleCount;
    }
    d.haveResult = true;
    RrDerivedPublish &publish = store.derivedPublish[id];
    publish.haveBase = true;
    const std::vector<RrVec3f> &held = d.result.Read();
    if (!eval::PointsBitsEqualBody(points, in.Size(), held.data(),
                                   held.size())) {
        publish.result.clear();
        RrRetainedPrepare(&d.spare, in.Size());
        std::copy(points, points + in.Size(), d.spare.data());
        d.result.swap(d.spare);
        ++d.resultVersion;
    }
    publish.result = d.result;
    return true;
}

} // namespace rigExec
