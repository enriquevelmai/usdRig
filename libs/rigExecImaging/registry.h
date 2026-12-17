// RigExec imaging registry: the rendezvous between the UsdImaging
// scene-index plugin (which builds filter chains when engines construct)
// and the application activation (which owns the stage, evaluator, and time
// source). Order-independent: chains read their context's snapshot store
// atomically, so activation may happen before or after chain construction.
// PER-STAGE CONTEXTS (docs/multistage-imaging.md). One
// RigExecImagingRegistry object is one IMAGING CONTEXT: everything the
// context holds -- the snapshot store, the bound chains, the
// rig sessions and their stage, noted roots, generated scopes, asset and
// read roots, the last time, preview slots and deltas, the weight overlay,
// the generation and published compiled rig, the warming scheduler, warm index
// and budgets, and the stage-notice key -- belongs to exactly one UsdStage.
// Several usdview sessions in one process therefore evaluate their own
// rigs side by side, including two stages opened from the same file
// (identical prim paths).
// THE DIRECTORY maps a stage to its context (ForStage / ForStageCacheId /
// ForKey). It is keyed by stage IDENTITY -- the UsdStage object, validated
// through a UsdStageWeakPtr, so an expired stage never aliases a new one
// allocated at the same address -- and every context carries a
// monotonically increasing KEY (never the raw pointer) that is what
// anything outliving the stage holds. A context whose stage has expired is
// dropped from the directory on the next directory call; an active context
// holds its stage, so only inactive contexts ever expire. An AUTOMATIC
// activation (the rig adapter's EnsureActivated) is released by the library
// itself once the last chain bound to its context goes away (engine
// destroyed, or the stage replaced under it); an explicit activation lasts
// until its host deactivates it.
// CHAIN -> CONTEXT BINDING (the sanctioned transport; there is no stage at
// AppendSceneIndex time). The scene-index plugin registers every new chain
// with the directory UNBOUND (RegisterUnboundChain): an unbound chain reads
// an empty store and receives nothing stage-specific. The keyless rig
// adapter (rigAdapter.cpp) contributes a `rigExec/stageKey` leaf -- a
// HdRetainedTypedSampledDataSource<uint64_t> holding
// ForStage(prim.GetStage())->GetKey() -- on TOP-LEVEL prims only, merged
// into the same `rigExec` container that carries the `rigExec/time`
// trigger when a top-level prim is also a rig root. The results scene
// index pulls that leaf from its input on each _PrimsAdded batch that holds
// a top-level prim and, when the key differs from the one it is bound to
// (first population, or a stage replaced under the same engine), asks the
// directory to (re)bind it (BindChain): the chain then reads the context's
// store, pruned scopes, preview deltas and compiled rig, and only that
// context's publications reach it. Same mechanism as the time trigger: a
// data-source leaf the stage scene index already builds, no side channel.
// LOCK ORDER (never inverted):
//   scheduler fence mutex (ClearFrameCache/SetWeightOverlay only)
//     -> context _mutex
//       -> context _notedMutex
//       -> scheduler state / warm index / frame cache shards
//       -> DIRECTORY mutex
// The directory mutex is a LEAF: it is taken under a context's _mutex
// (chain snapshots for broadcasts and preview deltas) and alone, and
// nothing is ever called into a context -- and no context is destroyed --
// while it is held. Contexts released by the directory are destroyed after
// it unlocks.
#ifndef RIGEXEC_IMAGING_REGISTRY_H
#define RIGEXEC_IMAGING_REGISTRY_H

#include "frameTable.h"
#include "onionSkinSceneIndex.h"
#include "bridge.h"
#include "playback.h"
#include "sceneIndices.h"
#include "snapshotStore.h"
#include "warmIndex.h"

#include "rigExec/api/frameReader.h"
#include "rigExec/api/frozenContext.h"

#include "pxr/base/tf/notice.h"
#include "pxr/base/tf/weakBase.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/usd/notice.h"
#include "pxr/usd/usdGeom/xformCache.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace rigExec {

class RigExecImagingDirectory;
struct RigExecWarmWorkspacePool;

/// The span an upstream pull reconstructs (RigExecImagingRegistry::
/// GetUpstreamPullWindow).
struct RigExecUpstreamPullWindow {
    double lo = 0.0;
    double hi = 0.0;
    /// The stage reconstructs held, not linear (UsdInterpolationTypeHeld).
    bool held = false;
    /// The context's current time, when numeric: a pull's T0 before its
    /// chain has read any trigger.
    bool haveTime = false;
    double time = 0.0;
};

/// How the tool behind a declared preview edit means to author it. The proof
/// helper reasons about a pending value only for a default: a key or a
/// connection has no default for a candidate time to be independent of.
enum class RigExecPreviewEditPolicy {
    AttributeDefault = 0,
    AttributeTimeSample = 1,
    Connection = 2,
};

/// Identity of the preview standing on this context. \p session numbers the
/// session, \p revision counts the accepted UpdatePreview samples inside it.
/// Both move monotonically: BeginPreview opens a session, and every
/// retirement (EndPreview, EndPreviewWithoutPublish, a stage notice editing
/// a declared path, a recompile, a weight-overlay change, deactivation) moves
/// the session forward and resets the revision, so an identity taken before a
/// retirement can never match a later one.
struct RigExecPreviewIdentity {
    uint64_t session = 0;
    uint64_t revision = 0;
    bool active = false;
};

/// The edit description declared for the preview in progress: the attribute
/// paths the tool says it will author, the pending values it names for each,
/// and the policy kind. Never written to the stage.
struct RigExecPreviewEditStats {
    RigExecPreviewIdentity identity;
    size_t editCount = 0;
    size_t valueCount = 0;
    RigExecPreviewEditPolicy policy =
        RigExecPreviewEditPolicy::AttributeDefault;
};

/// Where a warm request is headed. Later tasks thread this through the warm
/// path; here only AdmitWarmRoute consults it.
enum class RigExecWarmRoute {
    /// The frame has a destination: the committed cache and its index.
    Committed = 0,
    /// The frame is built ahead of a destination that does not exist yet.
    CommittedSpeculative = 1,
    /// The frame's value is still a pending preview: no committed consumer
    /// can reach it, so AdmitWarmRoute refuses it.
    PendingPreview = 2,
};

struct RigExecWarmRouteDescriptor {
    RigExecWarmRoute route = RigExecWarmRoute::Committed;
    /// The preview identity the request was captured under; zero for a
    /// committed request.
    uint64_t previewSession = 0;
    uint64_t previewRevision = 0;
    SdfPath rigPath;
    UsdTimeCode time = UsdTimeCode::Default();
};

class RigExecImagingRegistry : public TfWeakBase {
public:
    using Ptr = std::shared_ptr<RigExecImagingRegistry>;

    // -- the directory (process level) --------------------------------------

    /// \p stage's context, created on demand when \p create is set. Null for
    /// a null stage, or when the stage has none and \p create is false.
    static Ptr ForStage(const UsdStageRefPtr &stage, bool create = true);

    /// The context of the stage UsdUtilsStageCache::Get() holds under \p id.
    static Ptr ForStageCacheId(long long id, bool create);

    /// The context with \p key, or null when there is none or its stage has
    /// expired (key 0 never names a context).
    static Ptr ForKey(uint64_t key);

    /// Contexts in the directory whose stage is still alive.
    static size_t ContextCount();

    /// Called by the scene-index plugin for each constructed chain: the
    /// chain starts UNBOUND (an empty store, no scopes, no deltas) and
    /// binds on its first population (see the file comment).
    static void RegisterUnboundChain(
        const RigExecInternalPrimPruningSceneIndexRefPtr &pruning,
        const RigExecBindingResolvingSceneIndexRefPtr &binding,
        const RigExecResultsSceneIndexRefPtr &results,
        const RigExecXformOverrideSceneIndexRefPtr &xforms = nullptr,
        const RigExecOnionSkinSceneIndexRefPtr &onion = nullptr);

    /// (Re)binds the registered chain whose results index is \p results to
    /// the context with \p key (0 unbinds). A no-op for a chain the
    /// directory does not know (a hand-built chain) or one already bound to
    /// \p key. Called by the results index from _PrimsAdded, never while a
    /// context lock is held.
    static void BindChain(const RigExecResultsSceneIndex *results,
                          uint64_t key);

    /// Forgets the chain whose results index is \p results. Called by that
    /// index's destructor, never while a context lock is held. When it was
    /// the last chain bound to a context whose rig was activated
    /// AUTOMATICALLY (EnsureActivated), that context is deactivated: the
    /// engine that imaged the stage is gone, so nothing would ever release
    /// its stage and worker threads otherwise. The release does not count as
    /// a host deactivation, so a later engine on the same stage activates it
    /// again. Explicit activations are never touched. A no-op for a chain
    /// the directory does not know.
    static void ReleaseChain(const RigExecResultsSceneIndex *results);

    /// This context's directory key.
    uint64_t GetKey() const
    {
        return _key;
    }

    /// The stage this context belongs to, or null (a stage that has gone
    /// away).
    UsdStageRefPtr GetBoundStage() const;

    // -- the context --------------------------------------------------------

    /// The store every results scene index bound to this context reads
    /// from. Never reassigned: it stays valid while the context lives.
    const std::shared_ptr<RigExecSnapshotStore> &GetStore() const;

    /// Registers a chain BOUND to this context, seeding it with this
    /// context's store, scopes, deltas and compiled rig. The scene-index
    /// plugin uses RegisterUnboundChain instead.
    void
    RegisterChain(const RigExecInternalPrimPruningSceneIndexRefPtr &pruning,
                  const RigExecBindingResolvingSceneIndexRefPtr &binding,
                  const RigExecResultsSceneIndexRefPtr &results,
                  const RigExecXformOverrideSceneIndexRefPtr &xforms = nullptr,
                  const RigExecOnionSkinSceneIndexRefPtr &onion = nullptr);

    /// Activates evaluation for one rig, or every RigExecRoot when rigPath is
    /// empty.  Compilation and the first evaluation complete off to the side;
    /// the active stage and Hydra generation change only after every rig has
    /// succeeded.
    ///
    /// A context only ever evaluates its own stage: called with another
    /// stage, the call is forwarded to that stage's context (created when
    /// the stage has none). An initial failure keeps authored rest guides
    /// visible while returning false and staying inactive.
    bool Activate(const UsdStageRefPtr &stage, const SdfPath &rigPath,
                  UsdTimeCode initialTime, std::vector<std::string> *errors);

    /// Serialized evaluate-then-publish, broadcast to every chain.
    bool SetTime(UsdTimeCode time);

    /// Number of actual evaluator pulls for one active session, for profiling.
    /// Cache hits are not pulls and are not counted.
    size_t GetSessionEvaluationCount(const SdfPath &rigPath);

    /// Re-reads RIGEXEC_FRAME_CACHE and RIGEXEC_FRAME_CACHE_VERIFY into
    /// every live session's bridge. Bridges read them once when built; a
    /// host or test that changes either mid-session calls this. Owner
    /// thread only.
    void RefreshFrameCacheSettings();

    /// Read the existing live evaluator on the stage owner thread. Never
    /// evaluates, compiles, changes time, or constructs a second evaluator.
    std::string LiveDebugJson(const SdfPath &rig, const std::string &knownGraph,
                              const std::string &knownGeneration);
    bool SetLiveOpTiming(const SdfPath &rig, bool enabled);

    /// The primary warming trigger: call on drag release / value commit, on
    /// the UI thread. Enqueues the scrub neighbors (+-1..N of the playhead)
    /// plus the nearest-frame-first sweep of the surrounding range for every
    /// active non-playback rig, sampling each job's input vector on this
    /// thread. The playhead itself is never enqueued (the playhead always
    /// evaluates live). Returns how many jobs were enqueued across rigs.
    ///
    /// \p runner is the frozen serial step the workers execute; the default
    /// (null) builds the production runner via RigExecMakeProductionStepRunner,
    /// which is what the C-API triggers run under. Tests inject a kernel.
    size_t
    OnEditCommitted(RigExecFrozenStepRunner runner = RigExecFrozenStepRunner());

    /// The secondary warming trigger: call from the frame loop when the UI
    /// is idle. Enqueues the sweep only (neighbors belong to the commit
    /// trigger) with the same runner, gate, and generation rules. Once
    /// workers drain, production fills at most one missing explicit-range
    /// frame on this thread without changing the published viewport.
    size_t OnIdle(RigExecFrozenStepRunner runner = RigExecFrozenStepRunner());

    /// The warming trigger of a playing host: call after SetTime for each
    /// frame played. Per rig, enqueues the missing frames of the explicit warm
    /// range ahead of the playhead, from the nearest one the workers can have
    /// ready by the time it is played (farther ahead once they were late),
    /// sampling under half the idle budget and keeping at most two jobs per
    /// worker in flight. Nothing is evaluated on this thread and no frame
    /// waits for a worker: one played before its job is done evaluates live.
    /// Returns how many jobs were enqueued.
    size_t OnPlaybackAdvanced(
        RigExecFrozenStepRunner runner = RigExecFrozenStepRunner());

    /// Frames on demand (frameTable.h, docs/specs/frames-on-demand.md).
    /// Turns the frames Hydra readers asked for at a time offset into
    /// frame-table entries, at most \p maxFrames per call, nearest the
    /// playhead first. NEVER evaluates a live rig: a frame the frame cache
    /// holds becomes an entry; any other one is queued for the background
    /// workers (the rewarm lane the idle sweep visits first) and stays
    /// pending. A .rigexec playback plays its binary at the frame. Waits
    /// while an interactive preview stands. Sends PrimsDirtied for the
    /// rig's outputs when entries were added or a stale table was dropped.
    /// With \p allowFallback (OnIdle passes it; playback never does), a
    /// frame still pending after kFrameDemandFallbackAge calls -- a rig
    /// that cannot warm in the background, or a frame outside the warm
    /// window -- is evaluated on this thread, at most one per call, so
    /// every asked-for frame is eventually answered.
    /// Returns the entries added. Owner thread; OnIdle calls it first.
    size_t ServiceFrameDemand(size_t maxFrames = 8, bool allowFallback = false);
    static constexpr int kFrameDemandFallbackAge = 40;

    /// True while readers' demand or pending frames wait.
    bool HasFrameDemand();

    RigExecImagingSnapshotConstPtr FrameForReader(double time,
                                                  bool *stale = nullptr) const;

    /// The context's frame table, for tests.
    RigExecFrameTablePtr GetFrameTableForTesting() const
    {
        return _frameTable;
    }

    /// Factory calls plus calling-thread fill attempts. Idle drivers use
    /// this to distinguish advancing past failed frames from no work.
    size_t GetWarmingProgressCount();

    /// Builds one frame's background work for \p rig at \p time under \p
    /// generation, sampling the input vector on the calling (UI) thread.
    /// A null \p runner builds the production runner (see OnEditCommitted).
    /// Empty work when no faithful job exists: unknown or playback rig,
    /// default or non-finite time, stale generation, refusal rig (no
    /// baked program: no background job, ever), unsampleable inputs, a vector carrying a stale
    /// sample (no job is ever built from stale values), or an undigestible
    /// held type. A built job also records its time's
    /// freshness proof, so a completion is servable without a live visit.
    /// The scheduler triggers build their factories from this; tests drive
    /// it directly for deterministic fence coverage.
    ///
    /// Skips carry reasons: D7Exempt (no baked program), FreezeRefused (no
    /// snapshot; the detail is the session's freeze error), or Unsampleable
    /// (the detail names the sampler gate). Trigger-shape skips (unknown
    /// rig, stale generation, bad time) carry none.
    ///
    /// \p burst, when usable and prepared for this rig's program, takes
    /// the cached route: no per-frame snapshot refresh, pin
    /// re-verification, or compiled rig constant table walks, and static reads
    /// and digests served from the burst maps. Anything else falls back
    /// to the plain per-frame route, which re-derives everything,
    /// including a null cache, which is what the direct test drivers
    /// pass.
    /// Instance-only testing observer of an actual valid default-worker
    /// publication. Copied when building work; called after all publication
    /// locks are released. Install/remove on the owner thread with no factory
    /// construction in progress and all background work drained.
    using WarmPublishObserver = std::function<void(
        const SdfPath &, UsdTimeCode, const RigExecFrameCacheKey &,
        RigExecFrameGeneration, const RigExecSharedFrame &,
        const std::shared_ptr<RigExecFrameCache> &)>;
    void SetWarmPublishObserverForTesting(WarmPublishObserver observer);

    RigExecWarmFactoryResult
    BuildWarmWork(const SdfPath &rig, UsdTimeCode time,
                  RigExecFrameGeneration generation,
                  RigExecFrozenStepRunner runner,
                  RigExecBurstSampleCache *burst = nullptr);

    /// The rig's current warming generation (0 when inactive or unknown).
    RigExecFrameGeneration CurrentFrameGeneration(const SdfPath &rig);

    /// The rig's current per-time fence token for \p time (0 when inactive,
    /// unknown, or never purged): the token the scheduler stamps on jobs
    /// enqueued now, and the one the publish fence requires. For tests
    /// pinning the scoped-cancel protocol; production never reads it.
    RigExecWarmFenceToken CurrentFenceToken(const SdfPath &rig,
                                            UsdTimeCode time);

    /// Bumps the rig's warming generation and purges its queued jobs. Every
    /// rig-affecting edit already calls this internally through the stage
    /// notice; hosts call it directly only for edits the notice cannot see.
    void CancelFrameGeneration(const SdfPath &rig);

    /// Warming counters over the context's lifetime (completions, drops...)
    /// plus the running scheduler's gauges (queue depth, running). The
    /// counters survive Deactivate and re-activation: each stopped
    /// scheduler's totals, as of its deactivation, are retained and summed
    /// with the running one's. Per CONTEXT -- another stage's warming never
    /// counts here. Gauges are zero while no rig is active.
    RigExecBackgroundSchedulerStats GetBackgroundStats();

    /// Blocks until no warming job is queued or running.
    void WaitUntilBackgroundIdle();

    /// Lifetime frame-cache counters for one rig (zeros when the rig is
    /// unknown, a playback session, or simply cold).
    RigExecFrameCacheStats GetFrameCacheStats(const SdfPath &rig);

    /// The warming scheduler's profiler (per-sweep-time factory costs land
    /// here), for benches and tests; null when the scheduler is off (no
    /// active rig). Per ACTIVATION: a re-activation starts a new scheduler
    /// with an empty profiler.
    RigExecProfiler *MutableSchedulerProfiler();

    /// One rig's bridge profiler (memoize and burst-prep scopes land here),
    /// or null when the rig is unknown or a playback session. Valid while
    /// the session stays activated.
    RigExecProfiler *MutableBridgeProfiler(const SdfPath &rig);

    /// Whether the rig's standing warm burst is usable (false when the rig
    /// is unknown, a playback session, shape-declined, or overrun). The
    /// flag the over-slice test asserts: an aborted prep parks false and
    /// the tick takes the plain route.
    bool GetWarmBurstUsable(const SdfPath &rig);

    /// Millisecond slice for one standing-burst rebuild; a rebuild past
    /// it parks the burst unusable (overrun) instead of serving a stale
    /// one. Default 50 ms, well above a steady rebuild, so the slice only
    /// bites on pathology (or a test's negative).
    /// A negative slice overruns deterministically: a build always costs
    /// >= 0 ms, while a 0 slice races the clock on rigs that build in
    /// under a microsecond. Setting the
    /// slice unlatches overruns: the next trigger retries the build under
    /// the new slice. A usable burst and a shape decline stand.
    void SetWarmBurstPrepSliceMs(double ms);
    double GetWarmBurstPrepSliceMs();

    /// The rig's last reasoned factory skip (None when the rig is unknown
    /// or no reasoned skip has landed) and its detail: the freeze cause
    /// for FreezeRefused, the sampler gate for Unsampleable, the
    /// no-baked-program note for D7Exempt. Burst prep records the session-level verdict on its
    /// null-factory paths, so a factory-less trigger names its cause.
    /// Unreasoned skips and successful builds leave it standing.
    RigExecWarmSkipReason GetLastWarmSkipReason(const SdfPath &rig);
    std::string GetLastWarmSkipDetail(const SdfPath &rig);

    /// Per-trigger sampling budget shared by the triggers (per rig;
    /// OnPlaybackAdvanced takes half the milliseconds): max
    /// factory invocations (default 16 -- one neighbor band: a commit warms
    /// neighbors now, the sweep follows on idle ticks) and a millisecond
    /// stop measured after burst prep (default 8 ms -- cached-route
    /// sampling is cheap enough that the count binds; the stop binds the
    /// plain route). Prep (frozen refresh + rebuild) runs outside this
    /// budget under its own slice: measuring the stop from the tick's start
    /// would let a slow prep starve sampling forever.
    /// Pass (max, infinity) for unlimited.
    void SetWarmSamplingBudget(size_t maxFactoryInvocations, double maxMs);
    size_t GetWarmSamplingMaxInvocations();
    double GetWarmSamplingMaxMs();

    /// Sets the rig's persistent warm range (sorted and de-duplicated on
    /// the way in; an empty list warms nothing): the full-range cursor
    /// visits these frames closest-first from the playhead across idle
    /// triggers instead of the default playhead-relative sweep. Returns
    /// false for an unknown or playback rig.
    bool SetWarmRange(const SdfPath &rig, const std::vector<double> &frames);

    /// Fenced cancel-THEN-clear plus 1.4 index reset, in that order (plan
    /// 3.3): bumps the rig's warming generation and purges its queued jobs,
    /// then drops its cached frames and freshness proofs, then resets its
    /// warm-frame index. The whole sequence holds the scheduler's fence
    /// mutex, so a running job can never insert a late completion into the
    /// cleared cache; the cancel runs in its own scope before locking for
    /// the clear (the registry mutex is non-recursive). The C binding, the
    /// overlay path, and every caller route through here.
    void ClearFrameCache(const SdfPath &rig);

    /// Per-frame warming states over \p frames, in order -- one call per
    /// strip repaint, no sampling on the query path. Empty when the rig is
    /// unknown, a playback session, or simply unqueried (no frames), or
    /// when the list exceeds 100k frames.
    std::vector<RigExecWarmFrameState>
    GetFrameStates(const SdfPath &rig, const std::vector<double> &frames);

    /// One rig's session bridge, or null when the rig is unknown or a
    /// playback session. For tests driving plan-2.x scenarios (provenance
    /// surgery, proof inspection, evaluator queries): production hosts
    /// never need it. Valid while the session stays activated, and only
    /// under the caller's own serialization with triggers.
    RigExecImagingBridge *GetBridge(const SdfPath &rig);

    /// One rig's playback session, or null when the rig is unknown or
    /// evaluates live. For tests, under the same terms as GetBridge.
    RigExecBakedPlayback *GetPlayback(const SdfPath &rig);

    /// Every (time, key) completion the warm index holds for the rig, in
    /// index order. For tests pinning the 2.2 re-resolve lanes (which key
    /// each frame completed under, before and after a carry). Empty when
    /// the rig is unknown or holds no completions.
    std::vector<std::pair<UsdTimeCode, RigExecFrameCacheKey>>
    GetCompletedKeys(const SdfPath &rig);

    /// Selects the weight object painted as the influence overlay, and
    /// republishes at the current time so the viewport updates without
    /// waiting for a frame change. An empty string turns the overlay off.
    ///
    /// The selection is remembered even with no bridge activated, so a
    /// host that sets it before opening a rig gets the overlay on the
    /// first generation rather than none at all.
    bool SetWeightOverlay(const std::string &weightPrimPath);

    /// The controls drawn opaque whatever their published opacity (the
    /// host's selection; newline-separated prim paths, empty for none),
    /// sent to this context's chains and to every chain bound later.
    /// False when a path is malformed; nothing changes then.
    bool SetShownGuides(const std::string &packedControlPaths);
    /// The set last given to SetShownGuides. Takes a lock nothing else is
    /// taken under, so the extent callback may ask from any thread.
    SdfPathSet GetShownGuides() const;

    void SetOnionSkin(const RigExecOnionSkinSettings &settings);

    /// Declares what one manipulation is going to change, and returns how
    /// many doubles UpdatePreview will expect (-1 when the declaration is
    /// rejected). \p packedAttributePaths is newline-separated lines, each
    /// an absolute attribute path, optionally followed by a TAB and a
    /// decimal element count. The count is required for, and only accepted
    /// on, an array slot (at most 1,048,576 elements): a float2[] attribute
    /// takes 2 doubles per element, and an attribute whose value type is
    /// VtVec3fArray (point3f[], float3[], vector3f[], normal3f[], ...) takes
    /// 3. Other array types are refused.
    ///
    /// Declared once per drag so the per-sample call can be nothing but
    /// numbers. Resolving a path to a rig session, reading its value type, and
    /// deciding which lane it previews through are all done HERE, once,
    /// because the interactive cost of a manipulation is the cost of the thing
    /// that runs per mouse sample.
    ///
    /// Two lanes, chosen per attribute and invisible to the caller:
    ///
    ///   * an attribute under an active rig previews through the evaluator,
    ///     because moving a control has to re-run the rig
    ///     (RigExecRigEvaluator::SetInteractiveOverrides);
    ///   * an xformOp on a prim no rig drives previews through
    ///     RigExecXformOverrideSceneIndex, which is the same prim's transform
    ///     and nothing else. An array slot never takes this lane.
    int BeginPreview(const std::string &packedAttributePaths);

    /// One mouse sample: the declared slots' values, flattened in declaration
    /// order -- 1 double for a scalar, 3 for a vector, 16 for a matrix,
    /// (x, y) per element for a float2[] slot and (x, y, z) per element for
    /// a VtVec3fArray slot. A count other than the declared total fails.
    /// Evaluates and republishes. Authors nothing.
    bool UpdatePreview(const double *values, size_t count);

    /// Other frames of the standing manipulation, for readers of other
    /// frames such as onion skin ghosts. \p values holds one sample per time,
    /// each laid out as UpdatePreview's; a NaN first element leaves that slot
    /// at its authored value. Each frame is evaluated on this thread with
    /// those overrides and replaces the frame table's entry; EndPreview
    /// retires them. Returns the frames added.
    size_t UpdatePreviewFrames(const double *times, size_t timeCount,
                               const double *values, size_t count);

    /// Writes every active rig's recorded profile totals to \p path and
    /// clears them. See RigExecImaging_WriteProfileSummaryForStage.
    bool WriteProfileSummary(const std::string &path);

    /// Ends the manipulation: drops every override and delta and republishes
    /// the authored rig. The application authors the committed values itself,
    /// before or after this call -- the two are independent, which is why an
    /// aborted drag is this call alone.
    ///
    /// With \p publish false the overrides are dropped and every session is
    /// marked dirty, but nothing is evaluated: for a COMMIT that authors
    /// right after, whose own stage notice evaluates and publishes the
    /// committed rig. Ending first and publishing would flash the pre-drag
    /// pose; ending after the commit would evaluate the rig twice -- once
    /// from the notice with the overrides still standing, once here.
    bool EndPreview(bool publish = true);

    /// Whether a manipulation stands on this context: true from BeginPreview
    /// until EndPreview or a deactivation. A retirement (a recompile, a
    /// weight-overlay change, a stage notice on a declared path) moves the
    /// preview identity without ending the manipulation, so this is not
    /// GetPreviewIdentity().active.
    bool IsPreviewActive() const;

    /// The identity of the manipulation standing on this context: which
    /// session this preview is, and how many accepted UpdatePreview samples
    /// it has taken. Both move monotonically -- BeginPreview opens a session
    /// and every retirement (EndPreview, EndPreviewWithoutPublish, a stage
    /// notice touching a declared path or resyncing one of its ancestors, a
    /// recompile, a weight-overlay change, deactivation) opens the next one
    /// and resets the revision -- so an identity captured before a retirement
    /// can never match a later one.
    /// A zero session means no preview has ever stood here.
    RigExecPreviewIdentity GetPreviewIdentity() const;

    /// Records what the tool behind a manipulation says it will author:
    /// the same newline-packed attribute paths BeginPreview takes, the values
    /// it holds pending for each in that flattened order, and the policy
    /// kind. Additive -- the preview lanes are unchanged, and nothing is
    /// authored. Returns false when a path is malformed, unknown, or the
    /// pending count does not fill the declared slots.
    bool DeclarePreviewEdit(const std::string &packedAttributePaths,
                            RigExecPreviewEditPolicy policy,
                            const double *values, size_t count);

    /// The declared edit description with its identity: how many attribute
    /// paths are named, how many doubles are pending, and the policy kind.
    RigExecPreviewEditStats GetPreviewEditStats() const;

    /// Owner-thread proof for one candidate time and one declared attribute
    /// path: true when the effective composed value at \p time is provably
    /// independent of the pending default the description names -- an authored
    /// time sample in the edit target layer, or an authored opinion in a layer
    /// above it. Everything unproven is refused: a static default only, a
    /// connected attribute, an attribute a compiled property chain revises, a
    /// path the description does not declare, a mapped or non-local edit
    /// target (which authors a different spec path, or one whose strength in
    /// this stage's layer stack is unknown), no stage. The reason goes to
    /// \p reason when it is not null. Authors nothing.
    ///
    /// Every rule but the default-time check reads the stage and its edit
    /// target, never a time, so the verdict is derived once per declared path
    /// and served to every candidate frame -- the warm trigger asks once per
    /// frame under _mutex. It is held only while a stage notice can retire
    /// the declaration it belongs to; elsewhere the rules re-run per frame.
    bool PreviewValueIsIndependent(const std::string &attributePathText,
                                   UsdTimeCode time, std::string *reason) const;

    /// Whether a warm request described by \p route may run. Committed work
    /// is admitted. CommittedSpeculative work is admitted only when its
    /// candidate time is provably independent of the pending edit it waits on
    /// (PreviewValueIsIndependent): a frame built ahead of its destination is
    /// only worth building if a later edit cannot change it. PendingPreview is
    /// refused outright -- a preview authors nothing, so its values have no
    /// committed consumer to reach. The reason goes to \p reason.
    bool AdmitWarmRoute(const RigExecWarmRouteDescriptor &route,
                        std::string *reason) const;

    /// Run \p probe with _mutex released inside an independence proof's read
    /// window, so a regression can land a retirement or a re-declaration
    /// between the scene reads and the revalidation instead of racing for one.
    /// The probe runs on the calling thread; it must not re-enter the proof.
    /// Null in every host that is not running that regression.
    void SetProofWindowProbe(std::function<void()> probe);

    /// Drops the bridge and stops the warming scheduler (a context without
    /// an active rig owns no threads); bound chains remain and read the
    /// (cleared) store. Other contexts are untouched. A HOST deactivation:
    /// the
    /// automatic path never revives the context afterwards (see
    /// EnsureActivated).
    void Deactivate();

    /// Whether the active rig was activated automatically (EnsureActivated)
    /// rather than by an explicit Activate. False while inactive.
    bool IsAutoActivated() const;

    bool IsActive() const;

    /// Activates the stage's rigs unless they are already active
    /// (adapter-driven discovery).
    ///
    /// The stage scene index's rig adapter calls this -- on
    /// ForStage(prim.GetStage()) -- the first time a RigExecRoot prim's data
    /// is built, so a host with no explicit activation (usdrecord) still
    /// evaluates. A no-op when this context is already active -- hosts that
    /// activate explicitly (the usdview plugin) are unaffected -- and
    /// otherwise exactly Activate with an empty rig path: every RigExecRoot
    /// on the stage, compiled and published at \p time.
    ///
    /// NOT a substitute for Activate: a rig authored into an already-active
    /// stage still needs an explicit re-activation, which is what the
    /// usdview plugin's root-set tracking does.
    ///
    /// Never refuses on account of another stage: each stage has its own
    /// context, so there is nothing to steal, and a second stage's rigs
    /// evaluate independently.
    ///
    /// Never revives a context its host explicitly Deactivate()d either --
    /// only an explicit Activate does. Otherwise any stray pull of a rig
    /// root (UsdImaging traverses the old stage while a stage scene index
    /// announces a SetStage) would re-activate a closed stage, and its
    /// context would then hold that stage alive for the life of the
    /// process.
    ///
    /// An activation made HERE is automatic, and the library owns its
    /// lifetime: when the last chain bound to this context goes away (its
    /// engine is destroyed, or a SetStage rebinds it to another stage) the
    /// context deactivates itself and lets go of its stage and threads (see
    /// ReleaseChain). That release is not a host deactivation, so a later
    /// engine on the same stage activates it again. An explicit Activate on
    /// an automatically active context takes the lifetime over: from then
    /// on only the host deactivates it.
    bool EnsureActivated(const UsdStageRefPtr &stage, UsdTimeCode time);

    /// Whether \p path is an active rig root.
    bool IsActiveRigRoot(const SdfPath &path);

    /// A root whose evaluated or authored guides receive time updates.
    bool IsDisplayedRigRoot(const SdfPath &path);

    /// Records a RigExecRoot sighting for eager activation. The rig adapter
    /// calls this from GetImagingSubprims, which the stage scene index runs
    /// for every prim during populate -- long before any data pull -- so the
    /// results index's _PrimsAdded can force the rig's data (and its
    /// time-varying flag, and its activation) into existence on the populate
    /// thread instead of whichever render worker pulls first.
    ///
    /// Always records, even while active: GetImagingSubprims runs inside
    /// GetChildPrimPaths walks the xform-override index makes WHILE HOLDING
    /// _mutex (a preview's _DirtyXformSubtree), so this must never take it.
    /// The set only holds distinct rig paths, so recording while active is
    /// bounded and harmless -- the activation it forces resolves to a no-op
    /// inside EnsureActivated. A rig authored into an already-active stage
    /// is still the usdview plugin's re-activation to make: the forced pull
    /// builds its data but EnsureActivated leaves a live activation alone.
    /// Cleared by Activate and Deactivate; a note that outlives a failed
    /// activation retries on the next resync, like the plugin's own retry.
    ///
    /// Paths only: the context IS the stage (the adapter notes on
    /// ForStage(prim.GetStage())), and the chains that match notes are the
    /// ones bound to this context, so a path collision across two stages
    /// never crosses between them.
    void NoteRigRoot(const SdfPath &rigPath);

    /// Whether \p path was noted by NoteRigRoot and is still pending.
    bool IsNotedRigRoot(const SdfPath &path);

    // -- upstream inputs (upstreamTable.h) ------------------------------------
    //
    // A chain's results index pulls its `rigExecInputs` sources with no lock
    // held and hands the table here. The chain that delivered the last
    // table (a trigger's, or a source change's) supplies every session's
    // values; a key two chains publish differently is reported. Each live
    // session keeps its share of that table (keys at or under its asset or
    // read roots) and an upstream serial that moves when the sources, the
    // window or a frame value change -- not when only T0 moves. A serial
    // move cancels the rig's warming generation, so a completed warm row
    // always postdates the last source change (the fast path serves rows
    // with no digest compare). Before a live evaluation the bridge receives
    // the table's values at the evaluated time; warming reads the job
    // time's values from the table alone. A playback session takes the same
    // hand-off and applies the values to its binary's inputs.

    /// The window a pull reconstructs: the union of the sessions' warm
    /// ranges, or the stage's start and end time codes when no session set
    /// one. Takes the lock briefly; the caller pulls after it returns.
    RigExecUpstreamPullWindow GetUpstreamPullWindow();

    /// Stores \p table as \p chain's pulled sources (an empty table lifts
    /// them), makes \p chain the one that supplies the values, and updates
    /// every session's share. Call with no lock held.
    void SetUpstreamTable(const RigExecResultsSceneIndex *chain,
                          std::shared_ptr<const RigExecUpstreamTable> table);

    /// Forgets \p chain's table (the chain is going away or rebinding).
    void DropUpstreamTable(const RigExecResultsSceneIndex *chain);

    /// Re-evaluates and republishes at the current time with the values the
    /// tables now give (after a source change). False when inactive.
    bool RefreshUpstreamInputs();

    /// The rig's share of the supplying chain's table (null when none) and
    /// its upstream serial. For tests.
    std::shared_ptr<const RigExecUpstreamTable>
    GetUpstreamTable(const SdfPath &rig);
    uint64_t GetUpstreamSerial(const SdfPath &rig);

    ~RigExecImagingRegistry();

private:
    friend class RigExecImagingDirectory;

    /// Passkey for the directory factory: not an aggregate, so a braced
    /// empty list cannot build it, and only this class or a friend can
    /// name the type.
    struct _FactoryTag {
        explicit _FactoryTag(int)
        {
        }
    };

public:
    /// A context for \p stage under \p key (the directory creates these).
    RigExecImagingRegistry(_FactoryTag, uint64_t key,
                           const UsdStageRefPtr &stage);

private:
    RigExecImagingRegistry(const RigExecImagingRegistry &) = delete;
    RigExecImagingRegistry &operator=(const RigExecImagingRegistry &) = delete;

    // Weak references: chains are owned by their scene index graphs and
    // die with their engines; the directory prunes expired entries.
    struct Chain {
        TfWeakPtr<RigExecInternalPrimPruningSceneIndex> pruning;
        TfWeakPtr<RigExecBindingResolvingSceneIndex> binding;
        TfWeakPtr<RigExecResultsSceneIndex> results;
        TfWeakPtr<RigExecXformOverrideSceneIndex> xforms;
        TfWeakPtr<RigExecOnionSkinSceneIndex> onion;
    };

    /// Activate, recording whether the activation is \p automatic
    /// (EnsureActivated) or explicit. An automatic call re-checks under
    /// _mutex and is a no-op (true) when the context became active meanwhile
    /// and refused (false) when its host deactivated it.
    bool _Activate(const UsdStageRefPtr &stage, const SdfPath &rigPath,
                   UsdTimeCode initialTime, std::vector<std::string> *errors,
                   bool automatic);

    /// Deactivate. \p byHost marks a host deactivation (Deactivate): the
    /// automatic path never revives it. Otherwise it is the library's
    /// release of an automatic activation (ReleaseChain / BindChain), which
    /// only proceeds -- re-checked under _mutex -- while the activation is
    /// still automatic and no chain is bound to this context.
    void _Deactivate(bool byHost, bool force = false);

    /// The context with \p key releases its automatic activation if no
    /// chain is bound to it any more (see _Deactivate). Call with no lock
    /// held.
    static void _ReleaseIfUnbound(uint64_t key);

    /// The chains bound to this context, live ones only (a snapshot taken
    /// under the directory's leaf lock).
    std::vector<Chain> _BoundChains() const;

    /// Seeds a chain that just bound to this context with its store,
    /// scopes, preview deltas and compiled rig. Takes _mutex briefly; the sends
    /// run unlocked (they re-enter through the results index's trigger).
    void _AdoptChain(const Chain &chain);

    /// Seeds a chain that bound to no live context: fresh, not-
    /// stage-specific state, with every handle null-checked.
    static void _UpdateChainUnbound(const Chain &chain, uint64_t key);

    /// The stage a preview resolves attributes on: the active stage, else
    /// the bound one (a stage with no rig still previews its Xforms).
    UsdStageRefPtr _PreviewStageLocked() const;

    struct RigSession {
        SdfPath rigPath;
        SdfPath assetRoot;
        std::shared_ptr<RigExecSnapshotStore> store;
        std::unique_ptr<RigExecImagingBridge> bridge;
        /// Set when the rig plays a .rigexec instead of evaluating:
        /// exactly one of bridge/playback is ever set (see Activate).
        std::unique_ptr<RigExecBakedPlayback> playback;
        SdfPath assetProperty;
        std::string playbackAsset;
        RigExecBindingResolvingSceneIndex::CompiledRigBindingConstPtr
            compiledRig;
        std::set<SdfPath> readRoots;
        bool readRootsDirty = true;
        bool dirty = true;
        size_t evaluationCount = 0;
        const RigExecBakedProgram *debugProgram = nullptr;
        uint64_t debugCompiledRig = 0;
        size_t debugBuildCount = 0;
        std::string debugGraphKey;
        // The session's single-entry frozen snapshot cache, keyed by the
        // program object, the compiled rig, and the patchable avar
        // region's digest. Refreshed once per warming burst, in
        // _PrepareWarmBurst (the live state it pins is the last evaluated
        // frame's, so the pinned history is the frame's), and bound per
        // job in BuildWarmWork, which keeps a shared_ptr alive past
        // whatever the session does next. Null with frozenValid set means
        // validly empty: no baked program, or a rig the freeze refuses --
        // production jobs decline and live serves.
        const RigExecBakedProgram *frozenProgram = nullptr;
        uint64_t frozenCompiledRig = 0;
        uint64_t frozenAvarDigest = 0;
        bool frozenValid = false;
        /// The stage-edit serial the standing snapshot was verified under.
        /// A still serial means no notice landed since, so the refresh
        /// skips its chain-currency walk and avar-region digest --
        /// bindings and avars move only under notices, and the program,
        /// compiled rig, and override pins are compared cheaply regardless.
        /// Impossible until the first refresh verifies one.
        uint64_t frozenSerial = ~uint64_t(0);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::shared_ptr<const RigExecFrozenAvarPatch> frozenPatch;
        std::shared_ptr<RigExecWarmWorkspacePool> warmWorkspaces;
        /// The named cause of the standing snapshot's freeze refusal, empty
        /// when the last refresh froze (or had no program to freeze): a
        /// refusal parks a validly empty entry AND says why, so the
        /// factory's freeze-refused skips report the cause instead of
        /// swallowing it.
        std::string frozenError;
        /// The session's standing warm burst: rebuilt when its pins move --
        /// the program object, the cache-compiled rig signature (compiled rig +
        /// build count + avar region), the stage-edit serial, and the
        /// interactive overrides it
        /// was built under -- and served across ticks while current, so a
        /// second consecutive trigger pays no rebuild. A pins-determined
        /// unusable outcome latches the same way: overrun (or a shape
        /// decline) under the current pins is re-served, not rebuilt --
        /// the build is pure in the pins, so a rebuild would be a doomed
        /// repeat. usable=false with overrun set means the last rebuild
        /// exceeded the prep slice: the tick takes the plain per-frame
        /// route. usable=false with declined set is a shape decline:
        /// the tick takes no factory at all. usable=false with neither
        /// is a transient (bindings refresh failed): the next trigger
        /// retries.
        RigExecBurstSampleCache standingBurst;
        const RigExecBakedProgram *burstProgram = nullptr;
        uint64_t burstCompiledRigSignature = 0;
        uint64_t burstSerial = ~uint64_t(0);
        std::vector<RigExecValueOverride> burstOverrides;
        bool burstOverrun = false;
        bool burstDeclined = false;
        /// The session's last reasoned factory skip and its detail (the
        /// freeze cause or the sampler gate), for tests and the strip.
        /// Prep records the session-level verdict on its null-factory
        /// paths (no baked program / chain-bind / burst-declined). Unreasoned skips
        /// and successful builds leave it standing.
        RigExecWarmSkipReason lastWarmSkip = RigExecWarmSkipReason::None;
        std::string lastWarmSkipDetail;
        /// The persistent full-range cursor: an explicit frame list
        /// (sorted, de-duplicated) visited closest-first from the playhead
        /// across triggers, skipping visited and un-warmable frames
        /// without sampling. Unset rigs warm the default
        /// playhead-relative sweep instead.
        std::vector<double> warmRange;
        bool warmRangeActive = false;
        // Failed calling-thread fills retry after an edit or range request.
        // Frozen-worker declines do not suppress this generic fallback.
        uint64_t fallbackSerial = ~uint64_t(0);
        std::set<double> fallbackDeclined;
        size_t fallbackAttempts = 0;
        // How many frames ahead of a playing playhead jobs are handed over:
        // grows while the playhead overtakes them, and starts again when it
        // jumps back or warming idles (_PlaybackTimes). With it, the playhead
        // it was last counted at and the first frame handed over since it
        // started.
        size_t playbackLead = 0;
        UsdTimeCode playbackPlayhead = UsdTimeCode::EarliestTime();
        double playbackFirst = 0.0;
        // The session's compiled rig chain bindings, refreshed with the
        // snapshot and verified per burst (a constant edited mid-compiled rig
        // moves no digest, so the pins are re-read, not trusted -- once,
        // at prepare, since no notice can interleave a burst's frames).
        // UI thread only: the pins hold live stage handles.
        RigExecChainSampleBindings chainBindings;
        bool chainBindingsValid = false;
        /// The bridge's binding generation chainBindings was copied at
        /// (RigExecImagingBridge::AcquireChainBindings): the copy refreshes
        /// when it moves, and the standing burst rebuilds with it.
        uint64_t chainBindingsGeneration = 0;
        /// The overrides EndPreview(publish=false) withdrew while the
        /// published generation still showed them, for a commit about to
        /// author them. A notice whose every edit is one of these
        /// attributes, after which the stage holds every one of these
        /// values, leaves the published pose exact: the session stays
        /// clean instead of evaluating it again. Dropped by any
        /// evaluation and by any notice that does not settle it.
        std::vector<RigExecValueOverride> settleOverrides;
        uint64_t burstChainGeneration = 0;
        /// Frames a scoped retirement dirtied, awaiting
        /// re-warm: the next commit/idle trigger enqueues these FIRST, so
        /// the affected-time set replaces the fixed sweep for the edit.
        /// A trigger drops the cached ones and keeps the rest (warming
        /// ones unprepended, so a budget cut never loses a frame); capped,
        /// past which the cursor sweep covers the overflow (dirtied
        /// frames stay visitable). Times only: the trigger skips the
        /// playhead.
        std::vector<double> pendingRewarm;
        /// The session's share of the supplying chain's upstream table
        /// (null when no key is its), and the serial that moves with its
        /// sources, window or frame values (see "upstream inputs" above).
        std::shared_ptr<const RigExecUpstreamTable> upstream;
        uint64_t upstreamSerial = 0;
        /// The burst's upstream pins: the uniform values it was built
        /// under and the serial they came from. While a source varies no
        /// burst is built (burstUpstreamVaries): those frames take the
        /// plain per-frame route, which reads each job time's values.
        std::vector<RigExecUpstreamValue> burstUpstream;
        uint64_t burstUpstreamSerial = ~uint64_t(0);
        bool burstUpstreamVaries = false;
    };

    using RigSessions = std::vector<RigSession>;

    /// Recomputes \p session's share of the supplying chain's table; moves
    /// its serial, and cancels its warming generation, when the sources
    /// differ from the share it held. _mutex held.
    void _UpdateSessionUpstreamLocked(RigSession &session);

    /// Hands \p session's bridge the values at \p time when they differ
    /// from the ones it holds, and marks the session dirty. A varying key
    /// with no value at \p time (outside the window) is left out.
    void _HandOffUpstream(RigSession &session, UsdTimeCode time);

    bool _EvaluateSessions(
        RigSessions &sessions, const UsdStageRefPtr &stage, UsdTimeCode time,
        std::shared_ptr<RigExecImagingSnapshot> &snapshot,
        RigExecBindingResolvingSceneIndex::CompiledRigBindingConstPtr
            &compiledRig,
        std::vector<std::string> *errors);

    /// Brings one session's frozen snapshot cache current: re-freezes when
    /// the program object or compiled rig moved, copy-on-write patches the avar
    /// region when only constants drifted, rebinds the chain pins when only
    /// they did, and leaves a current entry alone. A freeze refusal (or no
    /// program) parks a validly empty entry: production jobs decline and
    /// live serves. UI thread, _mutex held.
    void _RefreshFrozenSnapshot(RigSession *session);

    /// Returns the session's standing warm burst, rebuilding it when its
    /// pins moved (program, cache-compiled rig signature, overrides) and serving it
    /// across ticks while current. A rebuild past the prep slice parks the
    /// burst unusable and marks the overrun, so the tick takes the plain
    /// per-frame route; a shape decline parks it unusable without the mark,
    /// so the tick takes no factory. Null only when there is no session,
    /// bridge, or playback to prepare for. The pointer names session
    /// storage: the trigger's factory captures it for synchronous,
    /// same-thread use inside the trigger only. UI thread, _mutex held.
    /// Cancels the rig's warming generation AND pushes the new token to
    /// the warm-frame index, so memoize stamps and dirty checks read the
    /// bump. Every cancel flows through here; a direct scheduler cancel
    /// would leave the index's generation behind. Call with _mutex held.
    void _CancelGenerationLocked(const SdfPath &rig);

    /// Scoped cancellation for patch/stamp-bump edits: purges
    /// the rig's queued jobs for its completed/queued times and assigns
    /// fresh per-time fence tokens, WITHOUT bumping the generation, and
    /// marks those completions path-scoped dirty in the warm index. Call
    /// with _mutex held.
    void _CancelGenerationTimesLocked(const SdfPath &rig);

    /// Path-scoped retirement for one session's patch/stamp-bump edit: maps
    /// the notice to dirty clusters through the session's compiled rig index,
    /// partitions completions by entry provenance (clean entries stand or
    /// carry, dirty ones retire, and those an earlier edit retired stay
    /// retired), purges ONLY the affected/carried/queued times, retires
    /// intersecting proofs, and records lane-c frames for the next trigger. \p
    /// patchedPaths is the evaluator's exact patched set (Patched only; empty
    /// otherwise). Falls back to _CancelGenerationTimesLocked when the session
    /// has no program or no usable index. Call with _mutex held.
    void _RetireAllTimesLocked(RigSession &session,
                               const UsdNotice::ObjectsChanged &notice,
                               const std::vector<UsdTimeCode> &inFlight);

    void _RetireAffectedTimesLocked(RigSession &session,
                                    const UsdNotice::ObjectsChanged &notice,
                                    RigExecNoticeDisposition disposition,
                                    const std::vector<SdfPath> &patchedPaths);

    /// Records \p times (time values) for first-priority re-warm on the
    /// next trigger, de-duplicated and capped. Past the cap the overflow
    /// is dropped: dirtied frames stay visitable, so the cursor sweep
    /// covers them. Call with _mutex held.
    void _NotePendingRewarm(RigSession &session,
                            const std::vector<double> &times);

    /// Moves the session's pending re-warm times that still need work
    /// to the FRONT of \p sweepTimes (closest-first among themselves).
    /// Cached times drop out of the list (re-warmed); warming times stay
    /// listed but are not prepended (a job is already coming -- prepending
    /// would double-enqueue past the popped running job); dirty and
    /// uncached times prepend and stay listed until a later trigger sees
    /// them cached, so a budget cut never loses a frame. The playhead is
    /// never queued, however it arises. Call with _mutex held.
    void _PrependPendingRewarm(RigSession *session, UsdTimeCode playhead,
                               std::vector<UsdTimeCode> *sweepTimes);

    /// The frames of the session's warm range that may be warmed:
    /// closest-first from the playhead, as many as the cache has room for
    /// at the size of the frames it holds. Call with _mutex held.
    std::vector<double> _WarmWindow(const RigSession &session,
                                    UsdTimeCode playhead) const;

    /// Ordered sweep candidates for the session: its warm window (visited
    /// and un-warmable frames skipped without sampling) when a range is
    /// set, else the default playhead-relative sweep. Call with _mutex
    /// held.
    std::vector<UsdTimeCode> _CursorSweepTimes(const RigSession &session,
                                               UsdTimeCode playhead);

    /// The frames OnPlaybackAdvanced hands over, in playing order; updates
    /// the session's lead. Call with _mutex held.
    std::vector<UsdTimeCode> _PlaybackTimes(RigSession *session,
                                            UsdTimeCode playhead) const;

    /// What a sweep trigger works on, read once under _mutex: it samples
    /// with the mutex released.
    struct _WarmTrigger {
        // Held across the trigger: a Deactivate in between stops the
        // context's pool, and the last holder is what destroys it.
        std::shared_ptr<RigExecBackgroundScheduler> scheduler;
        std::vector<SdfPath> rigs;
        UsdTimeCode playhead;
    };
    /// False with nothing to warm: no rig, or no numeric playhead.
    bool _BeginWarmTrigger(_WarmTrigger *trigger);
    /// Enqueues every rig's sweep: the frames ahead of the playhead while
    /// \p playing, else those around it. Returns the jobs enqueued.
    size_t _EnqueueSweeps(const _WarmTrigger &trigger,
                          const RigExecFrozenStepRunner &runner, bool playing);

    RigExecBurstSampleCache *_PrepareWarmBurst(RigSession *session);
    /// The session's chain pins, taken from its bridge -- the bindings the
    /// live sampler uses, kept current by the bridge's notice tracking --
    /// and copied only when the bridge has rebound since. False, pins
    /// marked invalid, when the rig's chains cannot be bound.
    bool _AdoptBridgeChainBindings(RigSession *session);
    /// Whether \p notice only authors \p session's settleOverrides and
    /// leaves the stage holding every one of them at _lastTime. _mutex held.
    bool _NoticeSettlesPreview(const RigSession &session,
                               const UsdNotice::ObjectsChanged &notice) const;

    /// The independence verdict for one declared edit, plus the inputs it
    /// was derived under. Every rule that produces it reads the stage, its
    /// layers, its compiled chains and the edit target -- none reads a time
    /// code -- so the verdict belongs to the declaration, not to a candidate
    /// frame. It is held only where a stage notice retires the declaration
    /// along with it; see _PreviewNoticeCoversLocked.
    struct PreviewProof {
        UsdStageWeakPtr stage;
        /// The preview session the verdict was derived under. A retirement
        /// clears the description with it, so a held verdict is only ever read
        /// back while the session that produced it still stands.
        uint64_t session = 0;
        /// The declaration tick this path was declared under, so a
        /// re-declaration of the same path cannot reuse an older verdict.
        uint64_t declaration = 0;
        SdfLayerHandle targetLayer;
        /// The declared path as the standing edit target's map function sees
        /// it, and whether that map is the identity.
        SdfPath mappedSpecPath;
        bool identityMap = false;
        bool derived = false;
        bool independent = false;
        std::string reason;
    };

    /// One attribute the manipulation in progress says it will author, with
    /// the values held pending for it.
    struct PreviewEdit {
        SdfPath attributePath;
        RigExecPreviewEditPolicy policy =
            RigExecPreviewEditPolicy::AttributeDefault;
        std::vector<double> pending;
        /// This path's cached verdict, reset by a re-declaration and by the
        /// retirement that drops the description, and never held where no
        /// stage notice reaches this context.
        PreviewProof proof;
    };

    /// Opens the next preview session: bumps the session, resets the
    /// revision, drops the edit description. _mutex held.
    void _RetirePreviewIdentityLocked();

    /// The proof behind PreviewValueIsIndependent. Call with _mutex held;
    /// \p lock is the held lock, released for the scene reads the verdict
    /// needs and retaken before the verdict is stored. The verdict carries the
    /// preview session and declaration tick it was derived under, and is
    /// returned or stored only while both still stand.
    bool
    _PreviewValueIsIndependentLocked(const SdfPath &attributePath,
                                     UsdTimeCode time, std::string *reason,
                                     std::unique_lock<std::mutex> &lock) const;

    /// The rules behind a verdict: the authored opinions in the layer stack,
    /// the connections and compiled property chains on the path, and where
    /// the standing edit target would author the value. None of them reads a
    /// time code. Runs with _mutex released: every call here is an OpenUSD
    /// read that takes composition locks, and the stage-notice handler takes
    /// _mutex.
    bool _DerivePreviewIndependence(const UsdStageRefPtr &stage,
                                    const SdfPath &attributePath,
                                    const SdfLayerHandle &targetLayer,
                                    bool identityMap,
                                    const SdfPath &mappedSpecPath,
                                    bool chainRevised, std::string *why) const;

    /// Whether an edit of \p stage reaches this context through UsdStage's
    /// ObjectsChanged. Only there does an edit of a declared path retire the
    /// description, and with it any verdict held on it: the stage-notice
    /// listener stands with activation alone, so a bound context that never
    /// activated hears nothing. _mutex held.
    bool _PreviewNoticeCoversLocked(const UsdStageRefPtr &stage) const;

    /// The route check behind AdmitWarmRoute. Call with _mutex held; \p lock
    /// is that lock, which an independence proof may release and retake.
    bool _AdmitWarmRouteLocked(const RigExecWarmRouteDescriptor &route,
                               std::string *reason,
                               std::unique_lock<std::mutex> &lock) const;

    /// Whether a stage notice touches a path the preview description
    /// declares -- an undo, a redo, or any other edit of a declared
    /// attribute -- which is why the identity retires with it. _mutex held.
    void _RetirePreviewIdentityForNoticeLocked(
        const UsdNotice::ObjectsChanged &notice);

    // Fills at most one missing range frame without publishing to Hydra.
    // Only the idle trigger calls this, on the stage-owning thread.
    bool _WarmOneFallbackFrame(RigSession *session, UsdTimeCode playhead);

    RigExecImagingBridge::PublishResult
    _Publish(std::shared_ptr<RigExecImagingSnapshot> snapshot,
             const RigExecBindingResolvingSceneIndex::CompiledRigBindingConstPtr
                 &compiledRig);

    /// SetTime processors, split by the state that drives the stage. The
    /// authored-guides and clear paths unlock and broadcast internally.
    bool _SetTimeAuthoredGuidesLocked(std::unique_lock<std::mutex> &lock,
                                      UsdTimeCode time);
    bool _SetTimeIsRedundantLocked(UsdTimeCode time);
    bool _ClearDrivenResultsLocked(std::unique_lock<std::mutex> &lock,
                                   UsdTimeCode time);

    /// Broadcasts a publication to every chain. Call WITHOUT _mutex held:
    /// the sends re-enter this registry (the results index's time trigger),
    /// so _Broadcast snapshots the chain list under a short lock and sends
    /// outside it.
    void _Broadcast(const RigExecImagingBridge::PublishResult &result);
    void _RefreshReadRoots();

    /// Edit-driven re-evaluation: any authored change touching the rig's
    /// asset or transitive external read dependencies re-evaluates at the
    /// last-set time and republishes, so
    /// property edits redraw exactly like timeline changes.
    void _OnObjectsChanged(const UsdNotice::ObjectsChanged &notice,
                           const UsdStageWeakPtr &sender);

    /// Guide-only mode: edits under \p guideRoots refresh the authored
    /// guides; edits that can complete the rig retry the activation of
    /// \p request. Unrelated edits do nothing. Called unlocked.
    void _OnGuideOnlyObjectsChanged(const UsdNotice::ObjectsChanged &notice,
                                    const UsdStageWeakPtr &sender,
                                    const std::set<SdfPath> &guideRoots,
                                    const SdfPath &request,
                                    UsdTimeCode guideTime, bool automatic,
                                    bool retryOnValues);

    /// One declared value of a manipulation in progress; see BeginPreview.
    struct PreviewSlot {
        SdfPath primPath;
        TfToken attributeName;
        /// The rig this attribute previews through, or empty for the xform
        /// lane. Resolved once, at declaration: a drag does not change which
        /// rig a prim belongs to.
        SdfPath rigPath;
        /// double | float | vec3d | vec3f | matrix4d | float2[] | vec3f[] --
        /// how to turn this slot's doubles back into the attribute's own
        /// type.
        TfToken valueKind;
        size_t arity = 1;
    };

    /// Turns one sample's doubles into the per-rig override vectors and the
    /// per-prim xform deltas. Stage reads happen here, off the Hydra thread.
    bool _ResolvePreviewSample(
        const double *values, size_t count,
        std::map<SdfPath, std::vector<RigExecValueOverride>> *byRig,
        std::map<SdfPath, GfMatrix4d> *xformDeltas) const;

    /// The composed world delta for \p primPath given its overridden ops.
    bool _ComposeXformDelta(const UsdPrim &prim,
                            const std::map<TfToken, VtValue> &opValues,
                            UsdGeomXformCache *cache, GfMatrix4d *delta) const;

    void _SetChainXformDeltas(const std::map<SdfPath, GfMatrix4d> &deltas);

    /// The scheduler under _mutex, shared so a trigger or a fenced clear
    /// can keep using it after unlocking while a Deactivate stops it: the
    /// last holder destroys it (which joins its workers) outside any lock.
    std::shared_ptr<RigExecBackgroundScheduler> _SchedulerLocked() const
    {
        return _scheduler;
    }

    /// The directory key and the stage this context belongs to (weak: a
    /// context never keeps its stage alive unless it is active, see _stage).
    const uint64_t _key = 0;
    const UsdStageWeakPtr _boundStage;

    /// Mirrors !_sessions.empty(), readable without _mutex (IsActive).
    std::atomic<bool> _active{false};

    /// Set by an explicit Deactivate, cleared by the next successful
    /// Activate: the automatic path (EnsureActivated) never revives a stage
    /// its host turned off. _mutex held.
    bool _deactivatedByHost = false;

    /// Set by a successful automatic activation (EnsureActivated), cleared
    /// by an explicit Activate and by every deactivation: the library, not
    /// the host, releases an automatic activation once its last bound chain
    /// is gone. _mutex held.
    bool _autoActivated = false;

    /// The totals of the schedulers this context stopped, as of their
    /// deactivation (GetBackgroundStats adds the running one's). Gauges
    /// (queue depth, running) stay zero here. _mutex held.
    RigExecBackgroundSchedulerStats _retiredStats;

    mutable std::mutex _mutex;

    // Frames on demand: every combined snapshot this context publishes
    // carries this table; frames still waiting for the frame cache.
    RigExecFrameTablePtr _frameTable = std::make_shared<RigExecFrameTable>();
    std::vector<double> _pendingFrameDemand;
    std::map<RigExecTicks, int> _pendingFrameAge;
    uint64_t _FrameTableStamp() const;
    bool _CachedFrame(double time,
                      std::shared_ptr<RigExecImagingSnapshot> *frame,
                      bool evaluate = false,
                      const std::map<SdfPath, std::vector<RigExecValueOverride>>
                          *overrides = nullptr);
    bool _previewFramesInTable = false;
    void _BroadcastFramesChanged();

    /// Millisecond slice for one standing-burst rebuild; see
    /// SetWarmBurstPrepSliceMs. UI thread, _mutex held.
    double _warmBurstPrepSliceMs = 50.0;
    /// Never reassigned after construction: GetStore() reads it unlocked
    /// (the compute-extent callback runs on arbitrary threads).
    const std::shared_ptr<RigExecSnapshotStore> _store;
    RigSessions _sessions;
    /// Display-only builders retained after an initial activation failure.
    /// They never evaluate or schedule work; IsActive remains false.
    std::map<SdfPath, std::unique_ptr<RigExecImagingBridge>> _authoredGuides;
    bool _authoredGuidesDirty = false;
    /// The rig path the failed activation asked for (empty: every root).
    /// The edit-driven retry activates exactly that request again.
    SdfPath _authoredGuidesRequest;
    /// True when the failure came from evaluation rather than compile, so
    /// a value edit may complete the rig and is worth a retry.
    bool _authoredGuidesRetryOnValues = false;
    std::shared_ptr<RigExecImagingSnapshot>
    _BuildAuthoredGuides(const UsdStageRefPtr &stage,
                         const std::vector<SdfPath> &rigPaths,
                         UsdTimeCode time);
    uint64_t _nextDebugGraph = 0;
    /// The active stage (strong while active, reset by Deactivate).
    UsdStageRefPtr _stage;
    /// The stage a preview in progress resolves on (see BeginPreview).
    /// Weak: the directory holds this context until its stage dies, so a
    /// preview abandoned mid-drag must not keep that stage alive.
    UsdStageWeakPtr _previewStage;
    /// Rig roots sighted by the rig adapter (see NoteRigRoot).
    ///
    /// Its own mutex, SEPARATE from _mutex on purpose: the adapter notes
    /// roots from inside scene index traversals that run while _mutex is
    /// held, and taking _mutex there is a self-deadlock (MSVC throws
    /// device_or_resource_busy). Lock order is _mutex THEN _notedMutex --
    /// Activate and Deactivate clear the set while holding _mutex -- and
    /// nothing ever takes _mutex while holding _notedMutex.
    std::mutex _notedMutex;
    std::set<SdfPath> _notedRigRoots;
    std::set<SdfPath> _generatedScopes;
    std::set<SdfPath> _assetRoots;
    std::set<SdfPath> _readRoots;
    bool _readRootsDirty = false;
    UsdTimeCode _lastTime = UsdTimeCode::Default();
    /// A manipulation in progress: the declared slots, and the xform-lane
    /// deltas currently standing (kept here as well as on the chains so a
    /// chain built mid-drag starts in step -- see RegisterChain).
    std::vector<PreviewSlot> _previewSlots;
    std::map<SdfPath, GfMatrix4d> _previewXformDeltas;
    RigExecOnionSkinSettings _onionSkin;
    bool _previewActive = false;
    /// The monotonic identity of the manipulation in progress, and the edit
    /// description declared for it. _mutex held. The vector is mutable only
    /// for each entry's cached verdict: the proof reads through it.
    RigExecPreviewIdentity _previewIdentity;
    mutable std::vector<PreviewEdit> _previewEdits;
    /// Ticks of the edit description itself: a retirement or a declaration of
    /// a path advances it, while a pending-value update does not. A verdict is
    /// held only for the description that produced it, so a re-declaration of
    /// a held path can never inherit a verdict read under the old one.
    uint64_t _previewDeclaration = 0;
    /// The proof-window seam (see SetProofWindowProbe); empty in production.
    std::function<void()> _proofWindowProbe;
    /// The influence-overlay selection, held HERE rather than only on the
    /// bridge because it outlives one: a host may select before
    /// activation, and Deactivate/Activate must not silently drop it.
    SdfPath _weightOverlay;
    /// SetShownGuides, kept for seeding a chain that binds later and for
    /// the bounds of a shown control. Under its own leaf mutex.
    mutable std::mutex _shownGuidesMutex;
    SdfPathSet _shownGuides;
    uint64_t _generation = 0;
    uint64_t _publishedCompiledRigId = 0;
    /// The compiled rig last announced to the bound chains, for seeding
    /// a chain that binds later (_AdoptChain).
    RigExecBindingResolvingSceneIndex::CompiledRigBindingConstPtr
        _publishedCompiledRig;
    /// The frame-warming pool: below-normal workers draining neighbor and
    /// sweep jobs sampled on the UI thread. Its mutex is a LEAF: triggers
    /// take _mutex first and scheduler state second, and workers never take
    /// _mutex at all, so no path inverts the order. Created when the
    /// context first activates and stopped by Deactivate: a context without
    /// an active rig owns no threads. Jobs are keyed by rig path WITHIN the
    /// context's own scheduler, so equal paths on two stages never meet.
    std::shared_ptr<RigExecBackgroundScheduler> _scheduler;
    /// The shared warm-frame index: completions (worker closures,
    /// memoized publishes), evictions (cache callbacks), and queue
    /// transitions (scheduler hook) record here; the strip queries it.
    /// A leaf under both _mutex and the scheduler mutex.
    std::shared_ptr<RigExecWarmFrameIndex> _warmIndex;
    /// Owner-thread state; workers receive a copy during factory construction.
    WarmPublishObserver _warmPublishObserver;
    /// The triggers' sampling budget (see SetWarmSamplingBudget).
    size_t _warmSamplingMaxInvocations = 16;
    double _warmSamplingMaxMs = 8.0;
    TfNotice::Key _changeKey;
    /// Each bound chain's last pulled table, and the chain whose table
    /// supplies the sessions (the last to hand one over). Keys are
    /// identities only: a chain drops its entry before it goes. _mutex held.
    std::map<const RigExecResultsSceneIndex *,
             std::shared_ptr<const RigExecUpstreamTable>>
        _upstreamTables;
    const RigExecResultsSceneIndex *_upstreamChain = nullptr;
};

} // namespace rigExec

// Visibility for the C surface below. Windows needs dllexport while building
// rigExecImaging and dllimport when a consumer includes this header -- the
// build defines RIGEXEC_IMAGING_EXPORTS to tell the two apart. Elsewhere the
// ELF/Mach-O equivalent is default visibility, which also keeps the symbols
// alive if the tree is ever built with -fvisibility=hidden.
#if defined(_WIN32)
#if defined(RIGEXEC_IMAGING_EXPORTS)
#define RIGEXEC_IMAGING_C_API __declspec(dllexport)
#else
#define RIGEXEC_IMAGING_C_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define RIGEXEC_IMAGING_C_API __attribute__((visibility("default")))
#else
#define RIGEXEC_IMAGING_C_API
#endif

// C surface for language-neutral hosts (e.g. the usdview Python plugin via
// ctypes + UsdUtilsStageCache ids). Every entry point names its stage: the
// UsdUtilsStageCache id comes FIRST. Returns 0 on success.
extern "C" {

/// Reads an evaluated control, final joint, or rigid volume placement matrix from the exact
/// published stage/time. Authored guide placements never supply this value.
/// Returns 1 on success, 0 without changing output otherwise. isDefault selects
/// UsdTimeCode::Default; ordinary frames must be finite. Does not evaluate.
RIGEXEC_IMAGING_C_API int
RigExecImaging_GetControlFrameAssetSpace(long long stageCacheId,
                                         const char *primPath, double frame,
                                         int isDefault, double outMatrix[16]);

RIGEXEC_IMAGING_C_API int RigExecImaging_GetControlFramesForStage(
    long long stageCacheId, const char *primPaths, const double *times,
    int timeCount, double *outMatrices, int *found);

// The stage-scoped surface (docs/multistage-imaging.md). Every entry point
// takes the stage's UsdUtilsStageCache id FIRST and acts on THAT stage's
// context only -- several stages evaluate side by side in one process. An
// unknown id, or a stage with no context, answers exactly as an inactive
// registry would. SetWeightOverlayForStage and BeginPreviewForStage create
// the stage's context when it has none (a selection is remembered before
// activation; a stage with no rig still previews its Xforms); the others
// never create one.

/// Activates evaluation for one rig, or every RigExecRoot when \p rigPath is
/// empty, on THAT stage's context (created when it has none). An explicit
/// activation: it lasts until RigExecImaging_DeactivateForStage. Returns 0 on
/// success, 1 with no stage for \p stageCacheId, 2 for a malformed rig path,
/// 3 for a failed activation.
RIGEXEC_IMAGING_C_API int
RigExecImaging_ActivateForStage(long long stageCacheId, const char *rigPath,
                                double initialFrame);

RIGEXEC_IMAGING_C_API int RigExecImaging_SetTimeForStage(long long stageCacheId,
                                                         double frame);
/// The primary warming trigger for language-neutral hosts (see
/// RigExecImagingRegistry::OnEditCommitted): call on drag release / value
/// commit. Returns 0 on success, non-zero when nothing is active.
RIGEXEC_IMAGING_C_API int
RigExecImaging_OnEditCommittedForStage(long long stageCacheId);
/// Frames on demand (RigExecImagingRegistry::ServiceFrameDemand): returns
/// the frame-table entries added, or -1 when nothing is active. Owner
/// thread. HasFrameDemand: 1 while demand waits, 0 when none, -1 inactive.
RIGEXEC_IMAGING_C_API int
RigExecImaging_ServiceFrameDemandForStage(long long stageCacheId);
RIGEXEC_IMAGING_C_API int
RigExecImaging_HasFrameDemandForStage(long long stageCacheId);
RIGEXEC_IMAGING_C_API int RigExecImaging_SetOnionSkinForStage(
    long long stageCacheId, int enabled, int framesBefore, int framesAfter,
    int frameStep, float opacity, const float *beforeColor,
    const float *afterColor);
/// The secondary warming trigger (see RigExecImagingRegistry::OnIdle):
/// call from the frame loop when the UI is idle. Returns 0 on success,
/// non-zero when nothing is active.
RIGEXEC_IMAGING_C_API int RigExecImaging_OnIdleForStage(long long stageCacheId);
/// The warming trigger of a playing host (see
/// RigExecImagingRegistry::OnPlaybackAdvanced): call after SetTime for each
/// frame played. Returns 0 on success, non-zero when nothing is active.
RIGEXEC_IMAGING_C_API int
RigExecImaging_OnPlaybackAdvancedForStage(long long stageCacheId);
/// Per-phase viewport profile totals to a text file, then cleared. Needs
/// RIGEXEC_IMAGING_PROFILE set when the rig was activated.
RIGEXEC_IMAGING_C_API int
RigExecImaging_WriteProfileSummaryForStage(long long stageCacheId,
                                           const char *path);
/// A HOST deactivation: the automatic path (EnsureActivated) never revives
/// the context afterwards.
RIGEXEC_IMAGING_C_API void
RigExecImaging_DeactivateForStage(long long stageCacheId);
/// What the displayed generation publishes for one prim (frames on demand
/// serves other frames through Hydra; these read only what the last SetTime
/// published, for tools and tests without a Hydra chain). Never evaluate.
/// Points: the count (xyz written when it fits \p capacity points), -1 when
/// the prim publishes no points, -2 with no context. Scalar: 1 with the
/// compiled scalar primvar \p primvarName (no "primvars:" prefix), 0 when
/// not published, -2 with no context. Revision: 1 with revised * base^-1
/// (the asset-space map the rig applies to the prim's world), 0 when the
/// rig drives no transform there, -2 with no context.
RIGEXEC_IMAGING_C_API int RigExecImaging_GetPublishedPointsForStage(
    long long stageCacheId, const char *primPath, float *xyz, int capacity);
RIGEXEC_IMAGING_C_API int RigExecImaging_GetPublishedScalarPrimvarForStage(
    long long stageCacheId, const char *primPath, const char *primvarName,
    float *out);
RIGEXEC_IMAGING_C_API int RigExecImaging_GetPublishedXformRevisionForStage(
    long long stageCacheId, const char *primPath, double *out16);
/// The context's current published snapshot generation (0 before its first
/// publication, and with no context).
RIGEXEC_IMAGING_C_API long long
RigExecImaging_GetGenerationForStage(long long stageCacheId);
/// Reads scalar properties this generation published, by property path.
///
/// \p packedPaths is newline-separated absolute property paths, the same
/// convention BeginPreviewForStage uses; \p out receives one float each and
/// must hold \p count of them. Returns how many were FOUND; a path the rig
/// did not publish leaves its slot at 0 and is not counted, so a caller can
/// tell "everything is zero" from "nothing was published".
///
/// This exists so a tool (the Shape Editor, for pose-interpolator weights)
/// does not have to evaluate the rig a second time to see numbers the
/// viewport already computed.
RIGEXEC_IMAGING_C_API int RigExecImaging_GetMovedFloatsForStage(
    long long stageCacheId, const char *packedPaths, float *out, int count);
/// The double array a rig published at \p propertyPath
/// (RigExecImagingSnapshot::movedArrays), up to \p capacity values into
/// \p out, from a generation that describes the stage as it stands at
/// \p frame (or Default with \p isDefault). Returns the array's size, or
/// -1 when nothing current is published there.
RIGEXEC_IMAGING_C_API int RigExecImaging_GetMovedDoublesForStage(
    long long stageCacheId, const char *propertyPath, double frame,
    int isDefault, double *out, int capacity);
/// ASSET-SPACE axis-aligned bounds of everything the current generation
/// draws for \p primPath, as min xyz then max xyz in \p outMinMax.
/// Returns 1 when the prim draws something, 0 otherwise (\p outMinMax is
/// then untouched).
///
/// This exists because a rig draws nothing a bounding box can be computed
/// from the ordinary way. Guides are synthesized inside the imaging chain
/// and never authored, and the RigExec prim types are not UsdGeomImageable,
/// so UsdGeomBBoxCache -- which is what usdview's frame-selection goes
/// through -- correctly reports an empty box for every joint, control, and
/// solver on the stage. The snapshot is the only place the drawn extent
/// exists, so the answer has to come from here.
///
/// Asset space, not world: guide frames carry no stage placement (see
/// RigExecImagingSnapshot::assetRoot), so the caller composes the asset
/// root's own world transform. No Hydra dependency -- snapshot data only.
RIGEXEC_IMAGING_C_API int RigExecImaging_GetGuideBoundsAssetSpaceForStage(
    long long stageCacheId, const char *primPath, double outMinMax[6]);
/// The union of RigExecImaging_GetGuideBoundsAssetSpaceForStage over every
/// prim in the current generation, so framing one rig frames its whole guide
/// set. Returns 0 when guides belong to multiple asset roots because their
/// asset-space ranges cannot be combined before applying distinct root
/// transforms. Returns 1 when anything at all draws, 0 otherwise.
RIGEXEC_IMAGING_C_API int
RigExecImaging_GetAllGuideBoundsAssetSpaceForStage(long long stageCacheId,
                                                   double outMinMax[6]);
/// Paints \p weightPrimPath's resolved weight field onto the geometry it
/// weights, as a grey-to-red vertex gradient in the viewport (the R&H
/// "Voodoo" influence display). Null or empty turns the overlay off.
/// Returns 0 on success, non-zero on failure. The selection belongs to this
/// context and is remembered even with no rig activated, so a host that sets
/// it before opening a rig gets the overlay on the first generation rather
/// than none at all.
///
/// This exists because a weight volume is invisible and its effect is only
/// legible after the fact: a rigger placing one is otherwise reading a
/// deformation and inferring the region that caused it. The overlay shows
/// the region directly, and shows the field a mover ACTUALLY consumed
/// rather than a re-derivation of it.
///
/// Republishes at the current time before returning, so the viewport
/// updates immediately rather than at the next frame change.
RIGEXEC_IMAGING_C_API int
RigExecImaging_SetWeightOverlayForStage(long long stageCacheId,
                                        const char *weightPrimPath);
/// Draws the control guides of \p packedControlPaths (newline-separated
/// prim paths; null or empty for none) opaque whatever opacity the rig
/// publishes for them, replacing the previous set. A host passes its
/// selection, so a control that a dial has faded out -- the IK set of a limb
/// in FK, a visibility tier -- is drawn and picked while it is selected.
/// Nothing is evaluated or republished: only those guides are dirtied.
/// Returns 0 on success, non-zero on failure.
RIGEXEC_IMAGING_C_API int
RigExecImaging_SetShownGuidesForStage(long long stageCacheId,
                                      const char *packedControlPaths);
/// Per-frame warming states over an explicit frame list, for the cache
/// strip: one call per repaint, no sampling on the query path. \p frames
/// holds \p count frame numbers; \p statesOut receives one state each
/// (0 uncached, 1 warming, 2 cached, 3 dirty) and must hold \p count
/// ints. Returns how many states were written; -1 on bad arguments or an
/// unknown/inactive rig, and with no context.
RIGEXEC_IMAGING_C_API int
RigExecImaging_GetFrameStatesForStage(long long stageCacheId,
                                      const char *rigPath, const double *frames,
                                      int *statesOut, int count);
/// Drops one rig's cached frames, freshness proofs, and warm-frame index
/// (the strip's clear action; test isolation). Unknown rigs answer 0:
/// nothing to drop is still dropped. Returns 0 on success.
RIGEXEC_IMAGING_C_API int
RigExecImaging_ClearFrameCacheForStage(long long stageCacheId,
                                       const char *rigPath);
/// Sets the rig's persistent warm range (see SetWarmRange): the full-range
/// cursor visits these frames closest-first from the playhead across idle
/// triggers instead of the default playhead-relative sweep. An empty list
/// warms nothing. Returns 0 on success; -1 on bad arguments or an
/// unknown rig.
RIGEXEC_IMAGING_C_API int
RigExecImaging_WarmRangeForStage(long long stageCacheId, const char *rigPath,
                                 const double *frames, int count);
/// Warming completions ("ran", see
/// RigExecBackgroundSchedulerStats::completed) over THIS stage's context's
/// lifetime -- they survive RigExecImaging_DeactivateForStage and
/// re-activation -- the cache strip's repaint gate. A poll whose counter is
/// still, with unchanged states and playhead, skips the repaint. Never
/// negative; 0 before the context's first activation, and with no context.
RIGEXEC_IMAGING_C_API long long
RigExecImaging_GetWarmingCompletedCountForStage(long long stageCacheId);
/// Factory calls plus calling-thread fill attempts for this stage's context
/// (see RigExecImagingRegistry::GetWarmingProgressCount); 0 with no context.
RIGEXEC_IMAGING_C_API long long
RigExecImaging_GetWarmingProgressCountForStage(long long stageCacheId);
/// Manipulation preview (see RigExecImagingRegistry::BeginPreview /
/// UpdatePreview / EndPreview). A declaration line is `<attribute path>`,
/// or `<attribute path>\t<elementCount>` for an array slot (float2[], or a
/// VtVec3fArray type such as point3f[]). BeginPreviewForStage returns the
/// double count UpdatePreviewForStage expects, or -1; the other two return 0
/// on success.
RIGEXEC_IMAGING_C_API int
RigExecImaging_BeginPreviewForStage(long long stageCacheId,
                                    const char *packedAttributePaths);
RIGEXEC_IMAGING_C_API int
RigExecImaging_UpdatePreviewForStage(long long stageCacheId,
                                     const double *values, int count);
RIGEXEC_IMAGING_C_API int
RigExecImaging_UpdatePreviewFramesForStage(long long stageCacheId,
                                           const double *times, int timeCount,
                                           const double *values, int count);
RIGEXEC_IMAGING_C_API int
RigExecImaging_EndPreviewForStage(long long stageCacheId);
/// EndPreviewForStage without the republish, for a commit that authors next
/// (see RigExecImagingRegistry::EndPreview).
RIGEXEC_IMAGING_C_API int
RigExecImaging_EndPreviewWithoutPublishForStage(long long stageCacheId);
/// The preview session/revision the host keys snapshots against (see
/// RigExecImagingRegistry::GetPreviewIdentity): a session is minted by
/// BeginPreviewForStage, its revision bumps on every UpdatePreviewForStage,
/// and the session advances -- it never returns to an older value -- when
/// the preview retires, with the revision back to zero. Returns 0 on
/// success, 1 with no context or a null out pointer. `active` is 1 while a
/// session stands: a retirement inside a standing manipulation (a recompile,
/// a weight-overlay change, a stage notice on a declared path) clears it
/// until the next BeginPreviewForStage, while the preview itself continues
/// (see RigExecImagingRegistry::IsPreviewActive).
RIGEXEC_IMAGING_C_API int RigExecImaging_GetPreviewIdentityForStage(
    long long stageCacheId, unsigned long long *session,
    unsigned long long *revision, int *active);
/// The additive edit description a preview declares (see
/// RigExecImagingRegistry::DeclarePreviewEdit and ::GetPreviewEditStats).
/// DeclarePreviewEditForStage returns 0 when every packed path resolves, 1
/// otherwise (nothing is declared when any path fails). Policy is 0 default
/// value, 1 time sample, 2 connection. Stats return 0 on success, 1 with no
/// context or a null out pointer.
RIGEXEC_IMAGING_C_API int RigExecImaging_DeclarePreviewEditForStage(
    long long stageCacheId, const char *packedAttributePaths, int policy,
    const double *values, int count);
RIGEXEC_IMAGING_C_API int RigExecImaging_GetPreviewEditStatsForStage(
    long long stageCacheId, unsigned long long *session,
    unsigned long long *revision, int *editCount, int *valueCount, int *policy);
/// 1 when the effective composed value at \p time provably does not come
/// from the pending default of a declared edit, 0 when it cannot be proven;
/// the refusal reason is copied into \p reasonOut when a buffer is given.
/// See RigExecImagingRegistry::PreviewValueIsIndependent.
RIGEXEC_IMAGING_C_API int RigExecImaging_PreviewValueIsIndependentForStage(
    long long stageCacheId, const char *attributePath, double time,
    char *reasonOut, int reasonCapacity);
/// 1 when a warm request for \p route (0 committed, 1 committed-speculative,
/// 2 pending-preview) can reach a consumer, 0 when it is refused; the reason
/// is copied into \p reasonOut when a buffer is given. See
/// RigExecImagingRegistry::AdmitWarmRoute.
RIGEXEC_IMAGING_C_API int RigExecImaging_AdmitWarmRouteForStage(
    long long stageCacheId, int route, const char *rigPath, double time,
    unsigned long long previewSession, char *reasonOut, int reasonCapacity);

/// 1 when the stage's context has an active rig, 0 otherwise (including an
/// unknown id).
RIGEXEC_IMAGING_C_API int
RigExecImaging_IsActiveForStage(long long stageCacheId);

/// How many imaging contexts the process holds for live stages (tests and
/// diagnostics).
RIGEXEC_IMAGING_C_API int RigExecImaging_ContextCount();
}

#endif // RIGEXEC_IMAGING_REGISTRY_H
