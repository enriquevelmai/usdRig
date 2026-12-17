// RigExec Hydra snapshot store.
// Evaluation always completes before Hydra pulls: the evaluator publishes
// complete immutable generations here, and the results scene index's
// GetPrim() only ever reads the current atomic snapshot. It never
// computes, waits, changes time, or locks the authoring stage.
#ifndef RIGEXEC_IMAGING_SNAPSHOT_STORE_H
#define RIGEXEC_IMAGING_SNAPSHOT_STORE_H

#include "rigExec/internal/gpuDeformTranslation.h"

#include "pxr/pxr.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/vec3d.h"
#include "pxr/base/tf/token.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/types.h"
#include "pxr/base/work/loops.h"
#include "pxr/usd/sdf/path.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usd/timeCode.h"

#include <atomic>
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace rigExec {

/// One drawn iso-surface of one placed influence volume.
///
/// Self-describing geometry rather than an index into a shared unit-shape
/// table (the way the control guides reference _ControlGuideShape): a
/// curve weight's guide is built from the AUTHORED curve, so its points
/// differ per prim and per generation and there is no fixed table entry to
/// point at. Carrying the shape here keeps sphere, plane, and curve on one
/// code path in the scene index, which is the only way the three cannot
/// drift apart in how they are announced and dirtied.
struct RigExecVolumeGuideElement {
    /// ASSET-space placement, including whatever dimensional scale the
    /// shape carries in its transform rather than in its points -- a
    /// sphere's iso-surface is the UNIT wire sphere scaled by the radius,
    /// so the radius appears exactly once and the implicit and wire draw
    /// modes are sized by the same factor. Shapes with no implicit form
    /// (the plane square, the curve tube) instead bake their dimensions
    /// into `points`, in the volume's own local space.
    GfMatrix4d xform{1.0};
    /// basisCurves | mesh | sphere. Per ELEMENT rather than per prim: a
    /// volume publishes its falloffMin and falloffMax surfaces as two
    /// elements, and the drawMode that picks the type is shared, but
    /// keeping it per element is what lets the announcement machinery
    /// treat a type change as the structural event it is.
    TfToken primType;
    VtVec3fArray points; ///< empty for the implicits
    VtIntArray counts;   ///< curveVertexCounts, or faceVertexCounts
    VtIntArray indices;  ///< faceVertexIndices; empty for curves
    /// Optional mesh normals. `normalsInterpolation` is empty when normals
    /// are absent; curve tubes use faceVarying normals so their closed end
    /// caps can stay flat without splitting the manifold's ring vertices.
    VtVec3fArray normals;
    TfToken normalsInterpolation;
    /// Open plane surfaces need both faces; closed curve tubes do not.
    bool doubleSided = false;
    /// Wire width in the element's own LOCAL (pre-xform) units. Zero or
    /// negative publishes no widths at all -- the hairline fallback, and
    /// what the non-wire draw modes always want.
    double wireWidth = 0.0;
    /// Display opacity for this element. Negative inherits the prim's
    /// guide:displayOpacity. The sphere weight's max-weight interior fill
    /// sets 0.5 so that surface is half translucent while its rings keep
    /// the authored guide opacity.
    float opacity = -1.0f;

    bool operator==(const RigExecVolumeGuideElement &other) const
    {
        return xform == other.xform && primType == other.primType &&
               points == other.points && counts == other.counts &&
               indices == other.indices && normals == other.normals &&
               normalsInterpolation == other.normalsInterpolation &&
               doubleSided == other.doubleSided &&
               wireWidth == other.wireWidth && opacity == other.opacity;
    }
    bool operator!=(const RigExecVolumeGuideElement &other) const
    {
        return !(*this == other);
    }
};

enum class RigExecWeightDisplay { Tint, Heatmap, Bands };

/// The published results for one Hydra prim in one generation. Only
/// standard data crosses this boundary: local xforms,
/// points/normals as flat primvars, and the two-element extent.
struct RigExecPublishedPrim {
    /// Asset-space anchor for guide frames on this prim.  Stored per prim so
    /// one atomic stage generation can contain multiple character rigs with
    /// different asset roots.
    SdfPath assetRoot;

    /// The revised LOCAL transform, and the local transform it revised.
    ///
    /// Both are needed because the RigExec scene index is installed
    /// downstream of Hydra's flattening (the only HdFlatteningSceneIndex in
    /// the chain lives inside UsdImagingNiPrototypePropagatingSceneIndex,
    /// which UsdImagingCreateSceneIndices builds before it appends plugin
    /// scene indices). Transforms arriving there are already world-space, so
    /// the revised local matrix cannot be published as-is; the consumer
    /// rebuilds it as a world-space delta from the pair.
    bool hasXform = false;
    GfMatrix4d xform{1.0};
    GfMatrix4d xformBase{1.0};

    /// Constant matrix primvars the rig computed for this prim's shader.
    /// Matrix-valued `primvars:<name>` the rig moved on this prim, by
    /// name: a shader's only per-evaluation channel into Storm.
    std::map<TfToken, GfMatrix4d> shaderMatrices;
    /// Spatial SurfaceProjector outputs, kept target-local in the pose.
    /// Only these matrices compose with the target's imaging transform;
    /// packed ShaderDials and ordinary matrix properties remain unchanged.
    std::set<TfToken> targetLocalShaderMatrices;
    /// Constant float primvars the rig computed for this prim's shader:
    /// animated maps' values (RigExecAnimatedMaps), by primvar name.
    std::map<TfToken, float> shaderFloats;

    /// The rig's say on this prim's visibility (rigExec:visible, zero
    /// hides): false hides it, true leaves the upstream visibility standing.
    bool hasVisible = false;
    bool visible = true;

    bool hasPoints = false;
    VtVec3fArray points;

    /// A chain published as its program (RigExecGpuDeformMode::Shader) in
    /// place of `points`: the renderer deforms the base itself, through the
    /// two ExtComputation children the results scene index adds. `static`
    /// is the program's tables as Hydra arrays, shared by every generation
    /// of one layout; `frame` this generation's values and `previousFrame`
    /// the last frame's (velocities are their points' difference times
    /// `velocityScale`, zero when there is no adjacent frame).
    struct GpuDeformStatic {
        uint64_t serial = 0;
        VtIntArray ops;
        VtFloatArray staticF;
        VtIntArray staticI;
        int opCount = 0;
        size_t pointCount = 0;
    };
    std::shared_ptr<const RigExecGpuDeformPublication> gpuDeform;
    std::shared_ptr<const GpuDeformStatic> gpuDeformStatic;
    VtFloatArray gpuDeformFrame;
    VtFloatArray gpuDeformPreviousFrame;
    float gpuDeformVelocityScale = 0.0f;

    bool hasNormals = false;
    VtVec3fArray normals;

    bool hasExtent = false;
    GfVec3d extentMin{0};
    GfVec3d extentMax{0};

    /// Explicit frame-relative shutter samples under this generation fence.
    /// Empty arrays mean single-sample publication; scalar values retain the
    /// offset-nearest-zero sample. Every populated array matches sampleOffsets.
    std::vector<float> sampleOffsets;
    std::vector<VtVec3fArray> pointsSamples;
    std::vector<VtVec3fArray> normalsSamples;
    std::vector<GfMatrix4d> xformSamples;
    std::vector<GfMatrix4d> xformBaseSamples;
    std::vector<GfVec3d> extentMinSamples;
    std::vector<GfVec3d> extentMaxSamples;

    /// Guide drawing payload (joints and aggregate solvers draw as guide
    /// geometry like OpenExec's IrJointScope): one rig-space frame matrix,
    /// derived cone length, primitive radius, and topology mask per guide
    /// element, plus constant styling from the authored guide attributes.
    bool hasGuides = false;
    std::vector<GfMatrix4d> guideFrames;
    std::vector<double> guideLengths;
    /// Radius of both the sphere and the cone, per element. Parallel to
    /// guideFrames, so a lookup valid for one is valid for all three.
    std::vector<double> guideRadii;
    /// Whether each element owns an origin sphere. Solvers set this for
    /// every frame. A joint sets it only on its first outgoing child link,
    /// so a branching joint still draws exactly one sphere; a leaf publishes
    /// one sphere-only element. Missing entries retain the historical
    /// sphere-per-frame behavior for manually constructed snapshots.
    std::vector<bool> guideDrawSpheres;
    GfVec3f guideColor{1.0f, 0.3f, 0.3f};
    float guideOpacity = 0.5f;
    /// The prim's RESOLVED UsdGeomImageable purpose, stamped onto whatever
    /// guide it draws. Shared by both payloads because it comes from the
    /// prim, not from the drawing: UsdGeomBBoxCache classifies the prim's
    /// extent by this exact attribute, so publishing anything else here
    /// would let a guide draw in one bucket and bound in another.
    TfToken guidePurpose;

    /// Control guide payload: a control draws ONE
    /// synthesized shape at its posed frame, chosen and sized by the
    /// authored guide attributes.
    ///
    /// Separate from the guideFrames vector above rather than folded into
    /// it, because the two are different drawings: the joint payload is one
    /// sphere plus zero-or-more child-link cones whose only authored
    /// dimension is a radius, while this is a single shape whose prim type
    /// depends on the authored shape/drawMode pair. Sharing the array would
    /// make "which element is which kind" a thing every consumer had to
    /// decide.
    ///
    /// guideColor/guideOpacity above are shared: both payloads read the
    /// same guide:displayColor / guide:displayOpacity attributes, and a
    /// prim never carries both payloads (a control is not a joint).
    bool hasControlGuide = false;
    /// The guide's opacity is an unconnected zero: the payload is published
    /// and its child synthesized only while a viewer shows the control
    /// (RigExecResultsSceneIndex::SetShownGuides).
    bool controlGuideHidden = false;
    /// The evaluated control or final joint matrix for manipulators and pose
    /// readers, before guide rigidization/scaling, even when guides are hidden.
    bool hasControlFrame = false;
    GfMatrix4d controlFrame{1.0};
    /// Rigidized, ASSET-space, like guideFrames.
    GfMatrix4d controlGuideFrame{1.0};
    /// sphere|circle|box|cube|diamond|pyramid.
    TfToken controlGuideShape;
    VtVec3fArray controlGuidePoints;
    VtIntArray controlGuideCounts;
    /// wire|geometry.
    TfToken controlGuideDrawMode;
    /// X|Y|Z: which LOCAL axis the planar guides' normal points along.
    /// Y reproduces the historical XZ-plane drawing exactly.
    TfToken controlGuidePlaneNormal;
    /// Effective per-axis draw scale: positive evaluated frame-axis
    /// magnitudes times guide:scaleX/Y/Z. The guide multipliers are authored
    /// as three separate doubles (deliberately not a vec3, per direction);
    /// the product is stored as one vector because nothing downstream has a
    /// reason to take the axes apart again.
    GfVec3d controlGuideScale{1.0, 1.0, 1.0};
    /// Width for the wire draw mode, in the guide's LOCAL pre-scale units.
    /// Zero or negative publishes no widths at all (hairline fallback);
    /// the geometry draw mode ignores it.
    double controlGuideWireWidth = 0.05;

    /// Influence overlay (the "Voodoo" visualisation): the resolved
    /// weight field of ONE selected weight object, one value per logical
    /// element of THIS prim's points, painted onto the geometry as a
    /// grey-to-red vertex gradient.
    ///
    /// Keyed onto the WEIGHTED GEOMETRY rather than onto the weight
    /// object, because that is the prim Hydra draws. The selection lives
    /// in the registry (one overlay at a time, by design: two overlapping
    /// gradients on one mesh are unreadable), so this is already the
    /// resolved answer -- a consumer never has to know which volume it
    /// came from.
    ///
    /// Off by default and absent from the published container when off,
    /// so an ordinary render is byte-for-byte what it was.
    bool hasWeightOverlay = false;
    VtFloatArray weightOverlay;
    RigExecWeightDisplay weightDisplay = RigExecWeightDisplay::Tint;

    /// Volume weight guide payload: the falloffMin and falloffMax
    /// iso-surfaces one placed influence volume draws.
    ///
    /// A third payload rather than a reuse of either existing one, for
    /// the reason the control payload is separate from the joint payload:
    /// these are N shapes whose PRIM TYPE varies per element, while the
    /// joint payload is a sphere plus zero-or-more uniform cone links and
    /// the control payload is exactly one shape. Folding them together would
    /// make "which element is which kind" a question every consumer had to
    /// answer.
    ///
    /// guideColor/guideOpacity/guidePurpose above are shared, as they are
    /// between the other two payloads: a prim is a volume weight or a
    /// joint or a control, never two of them.
    bool hasVolumeGuides = false;
    std::vector<RigExecVolumeGuideElement> volumeGuides;
    /// The rigid ASSET-space placement the volume guide elements are drawn
    /// in, for the weight editor's viewport dragging. Live-only, like the
    /// elements themselves: playback publishes no guide synthesis, so this
    /// never participates in live/playback parity the way provider
    /// controlFrames do. Read through
    /// RigExecImaging_GetControlFrameAssetSpace, which falls back to it
    /// when a prim carries no provider frame.
    bool hasVolumeGuideFrame = false;
    GfMatrix4d volumeGuideFrame{1.0};
};

class RigExecFrameTable;

/// One complete immutable generation (consumers see complete generations
/// only).
struct RigExecImagingSnapshot {
    uint64_t generation = 0;
    std::map<SdfPath, RigExecPublishedPrim> prims;

    /// Scalar properties this generation published, keyed by PROPERTY path.
    ///
    /// `movedProperties` carries two unrelated kinds of result: geometry,
    /// which becomes Hydra data below, and the property-domain values a
    /// rig computes for its own consumption -- a float dial, a blend
    /// weight, a pose-interpolator output. The second kind has no Hydra
    /// representation and is deliberately dropped on the way into
    /// `prims`; see the comment at the filter in bridge.cpp.
    ///
    /// But a TOOL wants them. The Shape Editor exists to show which
    /// pose-space correctives are firing, and without this it has to run
    /// a SECOND evaluation of the whole rig to recover numbers this
    /// generation already computed. So they are carried here: read-only,
    /// alongside the generation that produced them, and never touched by
    /// the scene index.
    std::map<SdfPath, float> movedFloats;

    /// Double arrays this generation published, keyed by PROPERTY path: an
    /// IK/FK match's outputs:ikValues and outputs:fkValues, which a switch
    /// authors. Kept at full precision; same reasoning as movedFloats.
    std::map<SdfPath, VtDoubleArray> movedArrays;

    /// True when any prim in this generation carries a driven transform.
    ///
    /// Resolving a driven transform means walking a prim's ancestors, and
    /// that has to happen for every prim on every pull -- including scenes
    /// where the rig deforms points and drives no transform at all. This
    /// lets that overwhelmingly common case cost one bool test.
    ///
    /// Do not set this by hand: RigExecSnapshotStore::Publish derives it from
    /// the prims. Setting it wrong loses transforms silently.
    bool hasDrivenXforms = false;
    /// Authored reset boundaries beneath driven transforms, captured before
    /// Hydra flattening erases that information. Stage-less publishers must
    /// supply their own boundaries; an empty set means ordinary inheritance.
    std::set<SdfPath> xformResetPaths;

    /// The rig's asset root (the rig prim's parent) for a single-rig
    /// generation.  Empty for a merged multi-root generation; guide consumers
    /// use RigExecPublishedPrim::assetRoot.
    ///
    /// Guide frames are ASSET-space, so placing them needs the asset root's
    /// transform -- NOT the guide parent's. A joint may sit under an
    /// intervening UsdGeomXform inside the asset, whose transform is already
    /// baked into the rig's own frames; composing the parent's flattened
    /// matrix would apply it twice.
    SdfPath assetRoot;

    /// WHICH STAGE, and WHICH TIME, this generation describes.
    ///
    /// Without these a consumer that looks a prim up by path
    /// alone gets an answer from whatever rig happened to publish last: open
    /// a second stage whose rig
    /// uses the same paths and the first stage's poses are served for it,
    /// silently and plausibly. Time has the same shape of problem in one
    /// stage -- a query at frame 12 answered from the generation published
    /// for frame 30 is wrong in a way nothing downstream can detect.
    ///
    /// This matters for the compute-extent callback specifically, because
    /// that is the one consumer USD may call with a stage and a time of its
    /// own choosing, rather than being handed values by the bridge. It
    /// compares both and falls back to the rest pose on any mismatch, which
    /// is what makes the callback a pure function of (stage, time).
    ///
    /// Identity is the STAGE OBJECT, not its root layer's identifier: two
    /// stages routinely share a root layer and differ only in their session
    /// layer, and a string comparison hands one of them the other's poses.
    /// Weak on purpose -- a published generation must not keep a stage
    /// alive, and a stage that has gone away can no longer be queried.
    UsdStageWeakPtr stage;
    /// The evaluated sample time. Default() is its own value, not 0.
    bool sampleTimeIsDefault = true;
    double sampleTime = 0.0;

    /// Frames on demand (frameTable.h, docs/specs/frames-on-demand.md):
    /// the context's table of other frames. The results scene index
    /// answers a rig output sampled at a time offset from it, recording a
    /// miss as demand. Null for snapshots published outside a registry
    /// (tests, a bare bridge): offsets then answer the explicit motion
    /// samples or the displayed value.
    std::shared_ptr<RigExecFrameTable> frameTable;

    /// True when this generation describes \p queryStage at \p time.
    bool Describes(const UsdStageWeakPtr &queryStage,
                   const UsdTimeCode &time) const
    {
        if (!stage || stage != queryStage) {
            return false;
        }
        if (time.IsDefault() || sampleTimeIsDefault) {
            return time.IsDefault() && sampleTimeIsDefault;
        }
        return time.GetValue() == sampleTime;
    }
};

using RigExecImagingSnapshotConstPtr =
    std::shared_ptr<const RigExecImagingSnapshot>;

/// Which published leaves changed for one prim between the previous and
/// the newly published generation (value changes start from
/// the narrowest logical leaves; structural/output-set changes use
/// universal dirtiness).
enum RigExecPublishedChange : uint16_t {
    RigExecChangeNone = 0,
    RigExecChangeXform = 1 << 0,
    RigExecChangePoints = 1 << 1,
    RigExecChangeNormals = 1 << 2,
    RigExecChangeExtent = 1 << 3,
    /// The prim entered or left the published set, or the owned leaf set
    /// (representation) changed: universal/resync dirtiness.
    RigExecChangeStructural = 1 << 4,
    /// The prim's guide payload changed (frames/lengths/styling with an
    /// unchanged element count; count changes are structural).
    RigExecChangeGuides = 1 << 5,
    /// The influence overlay's VALUES changed with the overlay staying on
    /// for this prim. Turning it on or off changes the owned leaf set --
    /// the displayColor primvar appears or disappears -- and reports
    /// structural instead, exactly as points ownership does.
    RigExecChangeWeightOverlay = 1 << 6,

    /// A rig-computed shader matrix changed value. Its own flag because
    /// it is the one primvar whose value can move while the geometry it
    /// rides is perfectly still: the eye's projector turns with a
    /// look-at while the eyeball does not deform at all, and a prim that
    /// reports no change is never dirtied, so the shader would keep
    /// reading the first frame's matrix forever.
    RigExecChangeShaderMatrix = 1 << 7,

    /// A control's evaluated frame or guide pose/scale changed without
    /// changing the synthesized shape, points, styling or local extent.
    /// Its guide needs only a transform refresh, not the full guide
    /// payload invalidation represented by RigExecChangeGuides.
    RigExecChangeControlGuideXform = 1 << 8,

    /// A joint or solver guide's frames changed and nothing else in its
    /// payload did: same radii, spheres, purpose and styling, and lengths
    /// unchanged unless RigExecChangeGuideLengths says so. The sphere and
    /// cone children need only a transform refresh -- each child's xform
    /// carries its frame and the cone's half-length offset.
    RigExecChangeGuideXform = 1 << 9,

    /// A program publication's frame moved (same layout and base): the
    /// kernel computation's per-frame inputs and the computed points.
    RigExecChangeGpuDeform = 1 << 10,
    /// Its layout or base moved: the static inputs as well.
    RigExecChangeGpuDeformStatic = 1 << 11,

    /// A joint or solver guide's lengths changed with every cone kept
    /// (no length crossed zero) and its radii, spheres, purpose and styling
    /// unchanged. Always reported with RigExecChangeGuideXform: a cone
    /// needs its height and transform refreshed, a sphere its transform.
    RigExecChangeGuideLengths = 1 << 12,

    /// The rig showed or hid the prim (RigExecPublishedPrim::visible).
    RigExecChangeVisibility = 1 << 13,
};

struct RigExecPublishedDirty {
    SdfPath path;
    uint16_t changes = RigExecChangeNone;
};

using RigExecPublishedDirtyVector = std::vector<RigExecPublishedDirty>;

/// Atomic published-generation store: the publisher swaps complete
/// generations; readers (Hydra GetPrim) take a shared reference without
/// blocking the publisher.
class RigExecSnapshotStore {
public:
    /// Atomically publishes a complete generation, returning per-prim
    /// changed-leaf sets diffed against the previous generation (the
    /// authoritative input for precise dirtying). Prims whose
    /// published values are identical produce no entry.
    RigExecPublishedDirtyVector
    Publish(std::shared_ptr<RigExecImagingSnapshot> snapshot)
    {
        std::lock_guard<std::mutex> lock(_writeMutex);
        RigExecImagingSnapshotConstPtr previous = std::atomic_load(&_current);
        RigExecPublishedDirtyVector dirtied;
        if (snapshot) {
            // DERIVE the fast-path flag here rather than trusting whoever
            // built the snapshot. Consumers skip driven-transform resolution
            // entirely when it is false, so a builder that forgets to set it
            // does not get a slow path -- it gets silently missing
            // transforms. Publication is the one place every generation
            // passes through, so it is the only place the invariant holds.
            snapshot->hasDrivenXforms = false;
            for (const auto &[path, prim] : snapshot->prims) {
                if (prim.hasXform) {
                    snapshot->hasDrivenXforms = true;
                    break;
                }
            }
        }
        // Both generations are ordered by path: one walk pairs every prim
        // with its predecessor, at one path comparison a step instead of a
        // search per prim; the pairs are then compared side by side. New
        // and changed prims come in this generation's order, then the
        // removed ones in the previous generation's.
        RigExecPublishedDirtyVector removed;
        {
            using Prims = std::map<SdfPath, RigExecPublishedPrim>;
            static const Prims none;
            const Prims &after = snapshot ? snapshot->prims : none;
            const Prims &before = previous ? previous->prims : none;
            std::vector<
                std::pair<Prims::const_iterator, const RigExecPublishedPrim *>>
                pairs;
            pairs.reserve(after.size());
            auto a = after.begin();
            auto b = before.begin();
            while (a != after.end() || b != before.end()) {
                if (b == before.end() ||
                    (a != after.end() && a->first < b->first)) {
                    pairs.emplace_back(a++, nullptr);
                } else if (a == after.end() || b->first < a->first) {
                    removed.push_back({b->first, RigExecChangeStructural});
                    ++b;
                } else {
                    pairs.emplace_back(a++, &(b++)->second);
                }
            }
            std::vector<uint16_t> changes(pairs.size());
            const auto diff = [&pairs, &changes](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i)
                    changes[i] = _Diff(pairs[i].second, pairs[i].first->second);
            };
            if (pairs.size() > 256) {
                WorkParallelForN(pairs.size(), diff, 64);
            } else {
                diff(0, pairs.size());
            }
            for (size_t i = 0; i < pairs.size(); ++i) {
                if (changes[i] != RigExecChangeNone) {
                    dirtied.push_back({pairs[i].first->first, changes[i]});
                }
            }
        }
        dirtied.insert(dirtied.end(), removed.begin(), removed.end());
        std::set<SdfPath> resetChanges;
        if (previous) {
            for (const auto &path : previous->xformResetPaths)
                if (!snapshot || !snapshot->xformResetPaths.count(path))
                    resetChanges.insert(path);
        }
        if (snapshot) {
            for (const auto &path : snapshot->xformResetPaths)
                if (!previous || !previous->xformResetPaths.count(path))
                    resetChanges.insert(path);
        }
        for (const auto &path : resetChanges) {
            auto entry = std::find_if(
                dirtied.begin(), dirtied.end(),
                [&path](const auto &dirty) { return dirty.path == path; });
            if (entry == dirtied.end())
                dirtied.push_back({path, RigExecChangeXform});
            else
                entry->changes |= RigExecChangeXform;
        }
        std::atomic_store(&_current,
                          RigExecImagingSnapshotConstPtr(std::move(snapshot)));
        _Stamp();
        return dirtied;
    }

    /// Publish without the diff, for a publisher whose caller never reads
    /// the changed-leaf sets: the swap and the fast-path flag only.
    void Replace(std::shared_ptr<RigExecImagingSnapshot> snapshot)
    {
        std::lock_guard<std::mutex> lock(_writeMutex);
        if (snapshot) {
            snapshot->hasDrivenXforms = false;
            for (const auto &[path, prim] : snapshot->prims) {
                if (prim.hasXform) {
                    snapshot->hasDrivenXforms = true;
                    break;
                }
            }
        }
        std::atomic_store(&_current,
                          RigExecImagingSnapshotConstPtr(std::move(snapshot)));
        _Stamp();
    }

    /// Lock-free read of the current complete generation (may be null
    /// before the first publication). A thread re-reading an unchanged
    /// generation skips the shared_ptr atomic load, whose libc++ and
    /// libstdc++ implementations take a global spinlock pool.
    RigExecImagingSnapshotConstPtr Get() const
    {
        struct Cache {
            const RigExecSnapshotStore *store = nullptr;
            uint64_t stamp = 0;
            std::weak_ptr<const RigExecImagingSnapshot> snapshot;
        };
        thread_local Cache cache;
        const uint64_t stamp = _stamp.load(std::memory_order_acquire);
        if (cache.store == this && cache.stamp == stamp) {
            if (RigExecImagingSnapshotConstPtr hit = cache.snapshot.lock()) {
                return hit;
            }
        }
        // Loaded after the stamp, so never older than the stamp names.
        RigExecImagingSnapshotConstPtr current = std::atomic_load(&_current);
        cache.store = this;
        cache.stamp = stamp;
        cache.snapshot = current;
        return current;
    }

private:
    /// Leaf-exact diff of one prim's published values. A prim absent from
    /// the previous generation, or whose owned leaf set changed
    /// (ownership begins/ends: the derivative blocks appear/disappear
    /// with points ownership), is structural.
    static uint16_t _Diff(const RigExecPublishedPrim *before,
                          const RigExecPublishedPrim &after)
    {
        if (!before) {
            return RigExecChangeStructural;
        }
        if (before->hasXform != after.hasXform ||
            before->hasPoints != after.hasPoints ||
            bool(before->gpuDeform) != bool(after.gpuDeform) ||
            before->hasNormals != after.hasNormals ||
            before->hasExtent != after.hasExtent ||
            before->hasGuides != after.hasGuides ||
            before->guideFrames.size() != after.guideFrames.size() ||
            before->hasControlGuide != after.hasControlGuide ||
            before->controlGuideHidden != after.controlGuideHidden ||
            before->hasControlFrame != after.hasControlFrame ||
            before->hasVolumeGuideFrame != after.hasVolumeGuideFrame ||
            // The overlay begins or ends owning a displayColor primvar,
            // which is a change to the owned leaf set and not to a value
            // in it -- the same rule points ownership follows above. It
            // is also what makes RigExecImaging_SetWeightOverlay redraw
            // immediately: universal dirtiness re-pulls the container and
            // the new primvar is simply there.
            before->shaderMatrices.size() != after.shaderMatrices.size() ||
            before->targetLocalShaderMatrices !=
                after.targetLocalShaderMatrices ||
            before->shaderFloats.size() != after.shaderFloats.size() ||
            before->hasVisible != after.hasVisible ||
            before->hasWeightOverlay != after.hasWeightOverlay ||
            before->hasVolumeGuides != after.hasVolumeGuides ||
            before->volumeGuides.size() != after.volumeGuides.size()) {
            return RigExecChangeStructural;
        }
        // A volume guide element's prim type decides what KIND of prim the
        // synthesized child is (a wire iso-surface is a basisCurves, a
        // solid one a mesh or an implicit sphere), so editing
        // guide:drawMode is structural for the same reason editing a
        // control's guide:shape is.
        if (after.hasVolumeGuides) {
            for (size_t i = 0; i < after.volumeGuides.size(); ++i) {
                if (before->volumeGuides[i].primType !=
                    after.volumeGuides[i].primType) {
                    return RigExecChangeStructural;
                }
            }
        }
        // Every guide payload is placed in ASSET space, so re-anchoring the
        // prim to a different asset root moves the synthesized children even
        // though no guide value changed.
        if ((after.hasGuides || after.hasControlGuide ||
             after.hasVolumeGuides) &&
            before->assetRoot != after.assetRoot) {
            return RigExecChangeStructural;
        }
        // Shape and draw mode decide the synthesized child's PRIM TYPE, so
        // editing either is structural for exactly the reason a guide count
        // change is: the consumer has to be told the prim it cached is a
        // different prim now, not that one of its values moved.
        if (after.hasControlGuide &&
            (before->controlGuideShape != after.controlGuideShape ||
             before->controlGuideDrawMode != after.controlGuideDrawMode ||
             before->controlGuideCounts != after.controlGuideCounts ||
             before->controlGuidePlaneNormal !=
                 after.controlGuidePlaneNormal)) {
            return RigExecChangeStructural;
        }
        uint16_t changes = RigExecChangeNone;
        // Animated maps move under a still mesh exactly as a projector's
        // matrix does, and dirty the same primvars container.
        if (before->shaderMatrices != after.shaderMatrices ||
            before->shaderFloats != after.shaderFloats) {
            changes |= RigExecChangeShaderMatrix;
        }
        if (before->visible != after.visible) {
            changes |= RigExecChangeVisibility;
        }
        if (after.hasControlFrame &&
            before->controlFrame != after.controlFrame) {
            changes |= RigExecChangeControlGuideXform;
        }
        // Styling is shared by both guide payloads (one prim never carries
        // both), so it is compared once here and folded into whichever one
        // this prim publishes.
        const bool styleChanged = before->guideColor != after.guideColor ||
                                  before->guideOpacity != after.guideOpacity;
        // Both halves matter: the consumer publishes a delta built from the
        // pair, so a moving base with a static revision still moves the prim.
        if (after.hasXform &&
            (before->xform != after.xform ||
             before->xformBase != after.xformBase ||
             before->sampleOffsets != after.sampleOffsets ||
             before->xformSamples != after.xformSamples ||
             before->xformBaseSamples != after.xformBaseSamples)) {
            changes |= RigExecChangeXform;
        }
        if (after.hasPoints && (before->points != after.points ||
                                before->sampleOffsets != after.sampleOffsets ||
                                before->pointsSamples != after.pointsSamples)) {
            changes |= RigExecChangePoints;
        }
        if (after.gpuDeform) {
            if (before->gpuDeformStatic != after.gpuDeformStatic ||
                before->gpuDeform->baseVersion !=
                    after.gpuDeform->baseVersion) {
                changes |=
                    RigExecChangeGpuDeformStatic | RigExecChangeGpuDeform;
            } else if (*before->gpuDeform != *after.gpuDeform ||
                       before->gpuDeformVelocityScale !=
                           after.gpuDeformVelocityScale) {
                changes |= RigExecChangeGpuDeform;
            }
        }
        if (after.hasNormals &&
            (before->normals != after.normals ||
             before->sampleOffsets != after.sampleOffsets ||
             before->normalsSamples != after.normalsSamples)) {
            changes |= RigExecChangeNormals;
        }
        if (after.hasExtent &&
            (before->extentMin != after.extentMin ||
             before->extentMax != after.extentMax ||
             before->sampleOffsets != after.sampleOffsets ||
             before->extentMinSamples != after.extentMinSamples ||
             before->extentMaxSamples != after.extentMaxSamples)) {
            changes |= RigExecChangeExtent;
        }
        if (after.hasGuides) {
            // Which elements own a cone: a length crossing zero adds or
            // drops one, which the full guide reconcile handles.
            const auto conesKept = [&before, &after]() {
                if (before->guideLengths.size() != after.guideLengths.size())
                    return false;
                for (size_t i = 0; i < after.guideLengths.size(); ++i) {
                    const double a = before->guideLengths[i];
                    const double b = after.guideLengths[i];
                    if ((std::isfinite(a) && a > 0.0) !=
                        (std::isfinite(b) && b > 0.0))
                        return false;
                }
                return true;
            };
            const bool lengths = before->guideLengths != after.guideLengths;
            if (before->guideRadii != after.guideRadii ||
                before->guideDrawSpheres != after.guideDrawSpheres ||
                before->guidePurpose != after.guidePurpose || styleChanged ||
                (lengths && !conesKept())) {
                changes |= RigExecChangeGuides;
            } else if (lengths) {
                changes |= RigExecChangeGuideXform | RigExecChangeGuideLengths;
            } else if (before->guideFrames != after.guideFrames) {
                changes |= RigExecChangeGuideXform;
            }
        }
        // A control's unit shape points and LOCAL extent do not change
        // when its pose or effective draw scale changes: both are carried
        // by the synthesized child's xform. Invalidating the full guide
        // would make a renderer rebuild unchanged curve geometry on every
        // drag sample.
        if (after.hasControlGuide &&
            (before->controlGuideFrame != after.controlGuideFrame ||
             before->controlGuideScale != after.controlGuideScale)) {
            changes |= RigExecChangeControlGuideXform;
        }
        // Width rides the value arm rather than the structural one even
        // though crossing zero adds or drops the widths primvar outright:
        // RigExecChangeGuides dirties the synthesized child with the
        // universal locator set, so the consumer re-pulls the whole
        // container and sees the primvar appear or disappear either way.
        if (after.hasControlGuide &&
            (before->controlGuideWireWidth != after.controlGuideWireWidth ||
             before->controlGuidePoints != after.controlGuidePoints ||
             before->guidePurpose != after.guidePurpose || styleChanged)) {
            changes |= RigExecChangeGuides;
        }
        // Volume guides ride the SAME change bit as the other two guide
        // payloads. They are announced and dirtied by the same machinery
        // in the results scene index, which re-pulls the whole synthesized
        // child either way, so a separate bit would only be a second name
        // for the identical consequence.
        if (after.hasVolumeGuides &&
            (before->volumeGuides != after.volumeGuides ||
             before->guidePurpose != after.guidePurpose || styleChanged)) {
            changes |= RigExecChangeGuides;
        }
        if (after.hasVolumeGuideFrame &&
            before->volumeGuideFrame != after.volumeGuideFrame) {
            changes |= RigExecChangeGuides;
        }
        if (after.hasWeightOverlay &&
            (before->weightOverlay != after.weightOverlay ||
             before->weightDisplay != after.weightDisplay)) {
            changes |= RigExecChangeWeightOverlay;
        }
        return changes;
    }

    /// Under _writeMutex, after the swap: a process-unique stamp, so a
    /// reader cache keyed by (store, stamp) never matches a store that
    /// later reuses this address.
    void _Stamp()
    {
        _stamp.store(_nextStamp.fetch_add(1, std::memory_order_relaxed) + 1,
                     std::memory_order_release);
    }

    RigExecImagingSnapshotConstPtr _current;
    std::atomic<uint64_t> _stamp{0};
    std::mutex _writeMutex;
    static inline std::atomic<uint64_t> _nextStamp{0};
};

} // namespace rigExec

#endif // RIGEXEC_IMAGING_SNAPSHOT_STORE_H
