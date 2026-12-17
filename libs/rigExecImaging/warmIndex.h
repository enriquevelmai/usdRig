// RigExec warm-frame index: the shared-owned completed-per-frame store
// behind the per-frame query API.
// One index serves every rig in the registry. It records, per (rig, time):
//   * the publish completion (key + generation), fed by publish-confirmed
//     completions recording into shared state -- the worker closure on its
//     Published outcome, the UI thread on a memoized publish -- and retired
//     by eviction through the cache's affected-key reporting (a drained OLD
//     key for a republished time retires nothing) and by Clear;
//   * the queue visibility (queued/running), fed by the scheduler's
//     per-frame transition hooks.
// A completion under an older generation or compiled rig than the query's is
// dirty, which is computed, and so is one an edit retired by its time, which is
// stored (NoteDirtied).
// Proofs are NOT consulted here -- no per-frame sampling on the query path,
// and no callbacks into bridges, which sessions may destroy under live jobs.
// Locking: the index mutex is a leaf, taken under the registry mutex (query,
// memoize, reset), under the scheduler mutex (transition hooks), and alone
// (worker completions, eviction callbacks, which run outside every cache
// lock). It never takes another lock and never calls out.
#ifndef RIGEXEC_IMAGING_WARM_INDEX_H
#define RIGEXEC_IMAGING_WARM_INDEX_H

#include "rigExecPlayback/backgroundScheduler.h"
#include "rigExec/api/frameCache.h"
#include "rigExec/api/usdTicks.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace rigExec {

/// One frame's warming state, for the strip and the C API's ints (in order).
enum class RigExecWarmFrameState {
    /// No completion, nothing in flight.
    Uncached = 0,
    /// Queued or running under the live queue.
    Warming = 1,
    /// A completion under the query's generation and compiled rig.
    Cached = 2,
    /// A completion under an older generation or compiled rig: re-warm to serve.
    Dirty = 3,
};

/// Consecutive non-publish signals (declined-invalid finishes, reasoned
/// factory skips) after which a frame counts un-warmable: the cursor skips
/// it without sampling. Revisited on edit (generation push), on eviction
/// (retired frames re-pend), and on publish (which resets the streak).
constexpr size_t kRigExecWarmUnwarmableAfter = 3;

/// Shared-owned per-frame warming index with two explicit ownership domains.
/// Completion/cache methods are thread-safe under the legacy index mutex.
/// RequestPublicationFor and the request/progress methods below require
/// registry-owner serialization; this is not a blanket thread-safe API.
/// workers receive RequestPublication cells, never the request maps.
/// NoteGeneration (including generation-map writes), NoteDirtied and ResetRig
/// must share that owner serialization whenever requests are active.
/// Worker completion,
/// transition and eviction methods retain their original leaf protection.
/// See the file header for the legacy lock discipline.
class RigExecWarmFrameIndex {
    struct _Progress;

public:
    /// Immutable lifetime/scope captured on the registry owner, before enqueue.
    /// A worker may only Publish: one nonspinning claim, then release-ready.
    /// Cancellation replaces owner cells; it never resets a captured cell.
    class RequestPublication {
    public:
        bool Publish(const RigExecFrameCacheKey &key,
                     RigExecFrameGeneration generation) const;
        explicit operator bool() const
        {
            return bool(_progress);
        }

    private:
        friend class RigExecWarmFrameIndex;
        std::shared_ptr<_Progress> _progress;
    };
    RequestPublication RequestPublicationFor(const SdfPath &rig,
                                             double timeValue,
                                             RigExecFrameGeneration generation,
                                             uint64_t compiledRigSignature);

    /// Records the rig's current warming generation (the registry pushes on
    /// every cancel; 0 for a rig never pushed). Also clears the rig's
    /// non-publish streaks: the edit may have fixed warmability.
    void NoteGeneration(const SdfPath &rig, RigExecFrameGeneration generation);
    /// Records a reasoned factory skip for the time (a non-publish signal).
    void NoteSkipped(const SdfPath &rig, double timeValue);

    /// Whether the time's non-publish streak reached
    /// kRigExecWarmUnwarmableAfter.
    bool IsUnwarmable(const SdfPath &rig, double timeValue) const;

    /// Whether the cursor should visit the time under the query's
    /// generation and compiled rig: not un-warmable, and no current completion.
    /// One call (one lock) per candidate per trigger.
    bool IsVisitable(const SdfPath &rig, double timeValue,
                     RigExecFrameGeneration generation,
                     uint64_t compiledRigSignature) const;
    RigExecFrameGeneration CurrentGeneration(const SdfPath &rig) const;

    /// OWNER ONLY: called under existing registry ownership, not on workers.
    /// Bounded progress for one explicit range request. This is never cache
    /// residency: FindCachedKey/State and foreground requests are unchanged.
    void SetRequest(const SdfPath &rig, const std::vector<double> &times,
                    RigExecFrameGeneration generation,
                    uint64_t compiledRigSignature);
    uint64_t RequestToken(const SdfPath &rig) const;
    void InvalidateRequest(const SdfPath &rig);
    void NoteRequestPublished(const SdfPath &rig, double timeValue,
                              const RigExecFrameCacheKey &key,
                              RigExecFrameGeneration generation,
                              uint64_t requestToken);
    bool HasRequestPublished(const SdfPath &rig, double timeValue,
                             RigExecFrameGeneration generation,
                             uint64_t compiledRigSignature) const;
    bool IsCursorVisitable(const SdfPath &rig, double timeValue,
                           RigExecFrameGeneration generation,
                           uint64_t compiledRigSignature) const;

    /// Records a publish completion: \p timeValue now holds \p key under \p
    /// generation. Overwrites any earlier record for the time -- a republish
    /// under a new key retires the old by replacement -- and clears the
    /// path-scoped dirty flag.
    void NoteCompleted(const SdfPath &rig, double timeValue,
                       const RigExecFrameCacheKey &key,
                       RigExecFrameGeneration generation);

    /// Marks the time's completion path-scoped dirty: a
    /// patch/stamp-bump edit retired it without bumping the generation.
    /// Records nothing when the time holds no completion (nothing cached
    /// reads uncached, never dirty). Cleared by the next completion,
    /// eviction, or reset.
    void NoteDirtied(const SdfPath &rig, double timeValue);

    /// Whether the time holds a completion that NoteDirtied retired and
    /// nothing has replaced yet.
    bool IsDirtied(const SdfPath &rig, double timeValue) const;

    /// Every time value holding a completion for the rig, in index order.
    /// The scoped-cancel path uses these (plus the scheduler's queued
    /// times) as the affected set.
    std::vector<UsdTimeCode> CompletedTimes(const SdfPath &rig) const;

    /// Every (time, key) completion for the rig, in index order. The 2.2
    /// re-resolve lanes read the recorded key per time and partition by
    /// entry provenance: clean entries carry under a new key, dirty ones
    /// retire. A completion evicted concurrently reads under its drained
    /// key and degrades to the retire lane, never to a wrong base.
    std::vector<std::pair<UsdTimeCode, RigExecFrameCacheKey>>
    CompletedKeys(const SdfPath &rig) const;

    /// Answers the recorded completion key for (\p rig, \p timeValue), or
    /// false when the time holds no completion. The sparse-serve path's
    /// same-time base lookup: one call (one lock) per lookup miss.
    bool FindKey(const SdfPath &rig, double timeValue,
                 RigExecFrameCacheKey *key) const;

    /// Answers the recorded completion key when the time's completion is
    /// servable under (\p generation, \p compiledRigSignature): recorded, clean,
    /// and under both tags. Queued/running transitions do NOT block: an
    /// in-flight re-warm leaves the standing completion servable until
    /// its publish replaces the row. One call (one lock) per lookup; the
    /// serve path falls through to sampling on false AND on a store miss
    /// under the answered key (a concurrently evicted entry).
    bool FindCachedKey(const SdfPath &rig, double timeValue,
                       RigExecFrameGeneration generation,
                       uint64_t compiledRigSignature,
                       RigExecFrameCacheKey *key) const;

    /// Retires the time's completion when \p key is the recorded one; a
    /// drained old key for a republished time retires nothing.
    void NoteEvicted(const SdfPath &rig, const RigExecFrameCacheKey &key,
                     double timeValue);

    /// Records one scheduler queue transition for the time.
    void NoteTransition(const RigExecWarmTransition &transition);

    /// Drops every record for the rig (Clear).
    void ResetRig(const SdfPath &rig);
    void NotePartialDeclined(const SdfPath &rig, double timeValue);
    bool TakePartialFallback(const SdfPath &rig, double timeValue);

    /// One frame's state under the caller's current (\p generation, \p
    /// compiledRigSignature): warming while queued or running; cached when the
    /// recorded completion is under both; dirty when a completion stands
    /// under an older generation or compiled rig; uncached otherwise.
    RigExecWarmFrameState State(const SdfPath &rig, double timeValue,
                                RigExecFrameGeneration generation,
                                uint64_t compiledRigSignature) const;

    /// Batched states for \p timeValues, in order -- one call per strip
    /// repaint, no sampling on the query path.
    std::vector<RigExecWarmFrameState>
    States(const SdfPath &rig, const std::vector<double> &timeValues,
           RigExecFrameGeneration generation, uint64_t compiledRigSignature,
           std::vector<bool> *currentCompletions = nullptr) const;

private:
    struct _Frame {
        bool hasCompletion = false;
        RigExecFrameCacheKey key{0, 0};
        RigExecFrameGeneration completedGeneration = 0;
        /// Path-scoped dirtiness: set by NoteDirtied, cleared by
        /// NoteCompleted, NoteEvicted, and ResetRig. Read only beside a
        /// completion -- see _StateFor.
        bool dirty = false;
        bool queued = false;
        size_t running = 0;
        size_t streak = 0;
    };

    struct _Progress {
        _Progress(RigExecFrameGeneration g, uint64_t e, bool ready = false)
            : generation(g), compiledRigSignature(e), state(ready ? 2 : 0)
        {
        }
        const RigExecFrameGeneration generation;
        const uint64_t compiledRigSignature;
        // 0 unclaimed, 1 claimed, 2 ready. Never reset while captured.
        std::atomic<uint8_t> state;
    };
    struct _Request {
        uint64_t token = 0;
        std::map<RigExecTicks, std::shared_ptr<_Progress>> frames;
    };
    // Registry-owner-only maps; no worker accesses them. Shared cells hold
    // immutable scope and a lock-free ready handoff, not a replacement lock.
    // Only explicitly requested times live here; eviction does not erase a
    // successful publication, but edits/cancel/range replacement invalidate it.
    std::map<SdfPath, _Request> _requests;
    uint64_t _nextRequest = 0;

    // The state rule over a found-or-absent record. Call with _mutex held.
    static RigExecWarmFrameState _StateFor(const _Frame *frame,
                                           RigExecFrameGeneration generation,
                                           uint64_t compiledRigSignature);

    mutable std::mutex _mutex;
    std::map<std::pair<SdfPath, RigExecTicks>, _Frame> _frames;
    std::map<SdfPath, RigExecFrameGeneration> _generations;
    std::set<std::pair<SdfPath, RigExecTicks>> _partialFallback;
};

} // namespace rigExec

#endif // RIGEXEC_IMAGING_WARM_INDEX_H
