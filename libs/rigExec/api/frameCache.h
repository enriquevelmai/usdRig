// RigExec per-frame cache: evaluated poses keyed by what they are a function
// of, not by when they were asked for.
// A cached pose is a pure function of its sampled inputs, so the key is the
// pair (compiledRigSignature, controlStateDigest): the compiled rig the program was
// built for, and a hash over every source value the frame actually read,
// including interactive overrides (which never reach the stage). Time is
// carried on the entry as a warming hint and for stats, never as part of the
// key -- a scrub between identical control states hits across times, and a
// control edit changes the digest at every affected frame by construction,
// so stale entries become unreachable and LRU reclaims them without any
// frame-level invalidation bookkeeping.
// Memory is bounded by a per-rig byte cap with LRU eviction. Corrupt or
// undersized entries are evicted, never partially served: an unevaluated
// result is recoverable, a plausible wrong one is not.
// Threading: the store is sharded -- sixteen key partitions behind sixteen
// locks, plus lock-free counters -- so Lookup runs concurrently with
// background Publish without touching the registry mutex. Every lock is held
// only for a pointer swap or a map edit, never across evaluation, payload
// allocation, pose copying, or digest computation: Lookup copies a shared
// handle under the shard lock, and Publish builds the entry (bytes,
// digest) before taking the lock, so a below-normal worker can never stall
// a UI-thread lookup. A stored generation is immutable and shared: Lookup
// hands out the stored frame reader itself, and a re-key or carry stores the
// same one.
#ifndef RIGEXEC_FRAME_CACHE_H
#define RIGEXEC_FRAME_CACHE_H

#include "rigExec/api/frameReader.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/api/ticks.h"

#include "pxr/usd/usd/timeCode.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace rigExec {

struct RigExecFrameInputs;
struct RigExecSampledInput;
struct RigExecBurstSampleCache;
struct RigExecUpstreamValue;

/// Default per-rig byte cap for published poses and retained source snapshots.
constexpr size_t kRigExecFrameCacheDefaultByteCap = size_t(1280) * 1024 * 1024;

/// What a cached pose is a function of. Time is not part of the key.
struct RigExecFrameCacheKey {
    uint64_t compiledRigSignature = 0;
    uint64_t controlDigest = 0;

    bool operator==(const RigExecFrameCacheKey &other) const
    {
        return compiledRigSignature == other.compiledRigSignature &&
               controlDigest == other.controlDigest;
    }

    bool operator!=(const RigExecFrameCacheKey &other) const
    {
        return !(*this == other);
    }

    bool operator<(const RigExecFrameCacheKey &other) const
    {
        if (compiledRigSignature != other.compiledRigSignature) {
            return compiledRigSignature < other.compiledRigSignature;
        }
        return controlDigest < other.controlDigest;
    }
};

/// Hash for keyed containers. Equal keys hash equal; the value is stable
/// within a process and is not persisted.
struct RigExecFrameCacheKeyHash {
    size_t operator()(const RigExecFrameCacheKey &key) const noexcept
    {
        // 64-bit FNV-1a over the two digests.
        uint64_t hash = 1469598103934665603ull;
        hash ^= key.compiledRigSignature;
        hash *= 1099511628211ull;
        hash ^= key.controlDigest;
        hash *= 1099511628211ull;
        return size_t(hash);
    }
};

/// One allocation that retained frames share: the cache charges it once
/// while any stored entry names it.
struct RigExecSharedBytes {
    const void *data = nullptr;
    size_t bytes = 0;
};

/// A table that retained frames share. `own` is the table itself; `arrays`,
/// null for a table without any, are the value buffers it holds, which the
/// table built after an edit may share in turn, so each is charged once too.
struct RigExecSharedTable {
    RigExecSharedBytes own;
    const std::vector<RigExecSharedBytes> *arrays = nullptr;
};

/// What a retained handle adds to its frame's bytes: its own, and the tables
/// it shares, which the handle must keep alive.
struct RigExecRetainedCost {
    RigExecRetainedCost(size_t ownBytes = 0) : bytes(ownBytes)
    {
    }

    size_t bytes = 0;
    std::vector<RigExecSharedTable> tables;
};

/// Lifetime counters. Every counter only moves forward except across Clear.
struct RigExecFrameCacheStats {
    size_t hits = 0;
    size_t misses = 0;
    size_t published = 0;
    size_t evictions = 0;
    size_t entryCount = 0;
    /// Payload bytes currently held. Each Publish links its entry and then
    /// evicts back under the cap, so a burst of concurrent publishers can
    /// overshoot by that burst transiently; an entry larger than the cap by
    /// itself is dropped rather than stored.
    size_t bytes = 0;
    /// The part of `bytes` that is tables the entries share
    /// (RigExecRetainedCost::tables), each counted once.
    size_t sharedBytes = 0;
};

/// The fold hash of an upstream array \p value
/// (RigExecUpstreamValue::foldHash): its type and bytes, as the control
/// digest folds a value, and never 0 (0 marks a scalar). 0 for a value
/// that is not an array.
uint64_t RigExecUpstreamFoldHash(const VtValue &value);

/// The control half of the cache key: a hash over the frame's source values
/// actually read -- the sampled input vector the UI thread built at enqueue
/// time, plus the evaluator's interactive overrides, which never reach the
/// stage and so must be folded in explicitly. A scrub between identical
/// control states digests equal across times (time is not folded in) and a
/// drag over a control digests different at every affected frame.
///
/// Order-independent (sources sort by path, overrides by prim/computation/
/// attribute) and first-wins per path, matching what the worker reads. A
/// source that held no value digests distinctly from every valued source.
/// Floating point folds bitwise -- including +0.0 versus -0.0, which TfHash
/// conflates but the evaluator need not -- so two inputs digest equal only
/// when they hold equal types and equal bits. The stage seeds fold after
/// the values, in program order: they are fresh stage reads, so a moved
/// constraint target moves the digest.
///
/// Before the seeds, as a tagged block ("vary"), the transport values no
/// sample covers that can move with the time
/// (RigExecFrameInputs::varyingRevisionLeaves): an external mover's varying
/// input. Each folds its row and key and its values bitwise, with no type
/// name. An empty list folds nothing, so a rig without such inputs keys as
/// the identity.
///
/// Upstream values fold after the seeds, as a tagged block ("ups"), sorted
/// by path: each entry's path and type, then the value
/// (RigExecUpstreamValue): a scalar through its bits, an array through its
/// `foldHash` (RigExecUpstreamFoldHash), so a key folds O(1) per array. An
/// empty list folds nothing. The forms without \p upstream fold
/// `inputs.upstream`, the values the vector was sampled under.
///
/// Within-process only, like the key hash: never persisted.
uint64_t RigExecControlStateDigest(const RigExecFrameInputs &inputs);
uint64_t
RigExecControlStateDigest(const RigExecFrameInputs &inputs,
                          const std::vector<RigExecValueOverride> &overrides);
uint64_t
RigExecControlStateDigest(const RigExecFrameInputs &inputs,
                          const std::vector<RigExecValueOverride> &overrides,
                          const std::vector<RigExecUpstreamValue> &upstream);

/// Level-1 digest of one sampled input: its path, its valuelessness, and
/// its value folded exactly as the control digest folds one sample. The
/// control digest chains one level-1 per first-win path; the burst build
/// memoizes the level-1s of time-invariant samples and folds only the
/// rest per frame. Within-process only, like the key hash.
uint64_t RigExecSampleDigest(const RigExecSampledInput &sample);

/// Whether the control digest folds \p sample exactly: valueless, or a
/// value of a type it folds bitwise or VtValue hashes.
bool RigExecSampleDigestible(const RigExecSampledInput &sample);

/// The fold order of one sample path sequence (defined in frameCache.cpp):
/// per first-win path in sorted order, its index in the sequence and the
/// level-1 state after the path (the "src" tag and the path's text, as
/// RigExecSampleDigest folds them). Recorded on the owning thread and
/// immutable after; a digest takes it only while the vector repeats the
/// recorded path sequence elementwise.
struct RigExecFrameDigestOrder;

/// Records the fold order of \p values' path sequence. With \p previous,
/// an order recorded from a nearby sequence, its sorted paths and their
/// level-1 states are reused and only the paths it lacks are sorted in:
/// the result is the same order either way.
std::shared_ptr<const RigExecFrameDigestOrder> RigExecRecordFrameDigestOrder(
    const std::vector<RigExecSampledInput> &values,
    const RigExecFrameDigestOrder *previous = nullptr);

/// The bytes \p order holds.
size_t RigExecFrameDigestOrderBytes(const RigExecFrameDigestOrder &order);

/// Whether \p order was recorded from \p values' path sequence; false for a
/// null order.
bool
RigExecFrameDigestOrderMatches(const RigExecFrameDigestOrder *order,
                               const std::vector<RigExecSampledInput> &values);

/// Whether \p path is one of \p order's first-win paths (binary search over
/// the recorded sorted order). False for null.
bool RigExecFrameDigestOrderHasPath(const RigExecFrameDigestOrder *order,
                                    const SdfPath &path);

/// Folds a compiled rig constant digest (RigExecCompiledRigConstantDigest, the
/// value-sensitive avar-constant region the compiled rig signature does not cover)
/// into a control digest, under its own domain tag. The fold is
/// unconditional -- every production control digest for a baked program
/// passes through it, so a constant patch opens a new key namespace while
/// the compiled rig half stays standing. Within-process only, like the key hash.
uint64_t RigExecFoldConstantDigest(uint64_t controlDigest,
                                   uint64_t constantDigest);

/// The control half of the cache key with compiled rig constant coverage: the
/// plain control digest folded with \p constantDigest. Lookup, memoization,
/// proofs, and warming keys all derive through this for a baked program;
/// the refusal path (no program, no constants) does not. Two
/// constant-states never share a key, so a patch aliases nothing.
uint64_t RigExecControlStateDigestWithConstants(
    const RigExecFrameInputs &inputs,
    const std::vector<RigExecValueOverride> &overrides,
    uint64_t constantDigest);
uint64_t RigExecControlStateDigestWithConstants(
    const RigExecFrameInputs &inputs,
    const std::vector<RigExecValueOverride> &overrides,
    const std::vector<RigExecUpstreamValue> &upstream, uint64_t constantDigest);

/// The control-state digest of a burst-cached vector: identical to
/// RigExecControlStateDigest for the same inputs, but level-1s served
/// from the burst's static maps fold from the memo instead of the bytes,
/// and the sort order recorded from the burst's first frame replaces the
/// per-frame sort. Falls back to the plain digest (same answer, full
/// cost) whenever the cache cannot serve the call: a foreign override
/// list, or a vector whose shape differs from the recorded order's.
/// \p cache is updated (memo fills, order records) and so is non-const.
uint64_t RigExecControlStateDigestWithBurstCache(
    const RigExecFrameInputs &inputs,
    const std::vector<RigExecValueOverride> &overrides,
    RigExecBurstSampleCache *cache);
uint64_t RigExecControlStateDigestWithBurstCache(
    const RigExecFrameInputs &inputs,
    const std::vector<RigExecValueOverride> &overrides,
    const std::vector<RigExecUpstreamValue> &upstream,
    RigExecBurstSampleCache *cache);

/// Whether every value in \p inputs (its upstream values and the varying
/// transport values included) and \p overrides can be digested exactly; a
/// varying transport row or key the vector does not hold answers false.
/// An unhashable held type (one VtValue cannot hash and the digest has no
/// bitwise fold for) answers false, and the frame must bypass the cache --
/// the digest still folds the type name so it stays defined, but two
/// different values of that type would digest equal, which is a plausible
/// wrong pose rather than a miss.
bool RigExecControlStateDigestible(const RigExecFrameInputs &inputs);
bool RigExecControlStateDigestible(
    const RigExecFrameInputs &inputs,
    const std::vector<RigExecValueOverride> &overrides);

/// The control half of the cache key for a rig with no baked program (a
/// bake refusal, or an explicitly dynamic rig), which cannot sample a
/// RigExecFrameInputs: a hash over the requested time, the evaluator's
/// stage-edit serial, and the standing overrides, which never reach the
/// stage and so must be folded explicitly.
///
/// The serial is what makes a time key correct: it advances on every stage
/// notice, so an edit moves the digest at every frame by construction and
/// stale entries become unreachable (reclaimed by LRU) -- the reachability
/// rule, with the serial standing in for re-sampling. No clearing is needed on any
/// path, registry-managed or bare bridge. The domain tag keeps a refusal
/// digest from ever equaling a sampled digest under the same compiled rig (a mode
/// toggle crosses the two without moving the compiled rig). Overrides fold exactly
/// as in RigExecControlStateDigest, so a drag always digests apart from the
/// authored frame it started from, and so do \p upstream values, which the
/// dynamic walk reads authored-level.
///
/// Within-process only, like the key hash: never persisted.
uint64_t
RigExecRefusalControlDigest(RigExecTicks time, uint64_t stageEditSerial,
                            const std::vector<RigExecValueOverride> &overrides);
uint64_t
RigExecRefusalControlDigest(RigExecTicks time, uint64_t stageEditSerial,
                            const std::vector<RigExecValueOverride> &overrides,
                            const std::vector<RigExecUpstreamValue> &upstream);

/// Whether every override in \p overrides (and upstream value in
/// \p upstream) can be digested exactly (time always folds). False bypasses
/// the cache, as in RigExecControlStateDigestible.
bool RigExecRefusalControlDigestible(
    const std::vector<RigExecValueOverride> &overrides);
bool RigExecRefusalControlDigestible(
    const std::vector<RigExecValueOverride> &overrides,
    const std::vector<RigExecUpstreamValue> &upstream);

/// One entry the cache dropped: its key and the time it was published for.
/// Reported so the per-frame index retires the time without scanning the
/// store; the key disambiguates (a time republished under a new key must
/// not retire when the old entry drains).
struct RigExecFrameCacheEviction {
    RigExecFrameCacheKey key{0, 0};
    RigExecTicks time = kRigExecDefaultTicks;
};

/// Eviction reporting for the per-frame index. Invoked outside every shard
/// lock with the entries one call dropped (Publish's cap pass, Evict,
/// EvictCompiledRig, SetByteCap, Clear, and Lookup's corrupt drop) -- never empty,
/// never under a cache lock, so the callback may take its own (leaf) locks.
/// Null by default. Set before warming starts; synchronized, so late sets
/// are safe but may miss drops that raced them.
using RigExecFrameCacheEvictionCallback =
    std::function<void(const std::vector<RigExecFrameCacheEviction> &)>;

/// Per-entry provenance: what an entry's computation depended
/// on, recorded at publish so a later edit retires and re-runs only the
/// entries that touched what moved. A full evaluation depends on every
/// cluster, every weight object, and every constant region of its program
/// (see RigExecFullEvalProvenance). Aliases name every
/// frame served under the key, starting with the publishing time.
struct RigExecEntryProvenance {
    /// Clusters whose computation produced the entry, sorted and unique.
    std::vector<int> clusters;
    /// Weight objects and packets the computation read, as object path
    /// strings, sorted and unique. Weight packet op nodes resolve through
    /// their object, outside the avar-only affected index, so this set is
    /// what maps a weight-prim edit to its entries.
    std::vector<std::string> weightReads;
    /// Constant regions the computation read (region ids from
    /// RigExecConstantRegionForBinding), sorted and unique. Carry-over
    /// across a constant-namespace change is sound only for entries that
    /// read no patched region.
    std::vector<uint64_t> constantRegions;
    /// Time values served under the key, in record order starting with the
    /// publishing time: one digest may serve many frames. Bounded (past
    /// the cap aliases stop recording; retirement iterates the 1.4
    /// completed-time set, never this list, so the cap costs nothing).
    std::vector<RigExecTicks> aliasTimes;
    /// The entry's control digest BEFORE the compiled rig constant fold
    /// (RigExecControlStateDigest over the sampled vector and overrides).
    /// A constant patch moves the folded key but not the sampled values,
    /// so the 2.2 carry-over lane re-keys a clean entry as
    /// FoldConstantDigest(unfoldedControlDigest, newConstants) with zero
    /// re-sampling. Zero when the publisher did not record one (pose-only
    /// entries, refusal keys): such entries never carry, they re-warm.
    uint64_t unfoldedControlDigest = 0;
};

/// Cap on RigExecEntryProvenance::aliasTimes per entry.
constexpr size_t kRigExecProvenanceAliasCap = 1024;

/// Accounted payload bytes of one generation: a fixed shell plus every keyed
/// domain entry (SdfPath keys at sizeof(SdfPath), path strings interned and
/// excluded, container overhead excluded) and the diagnostics' text. Publish
/// counts this per entry; sparse reuse adds the retained source snapshot
/// beside it.
size_t RigExecFrameBytes(const RigExecFrameReader &frame);

/// The (compiledRigSignature, controlDigest) store. See the file header for the key
/// contract and the lock rule.
class RigExecFrameCache {
public:
    RigExecFrameCache();
    ~RigExecFrameCache();

    RigExecFrameCache(const RigExecFrameCache &) = delete;
    RigExecFrameCache &operator=(const RigExecFrameCache &) = delete;

    /// Answers the cached generation for \p key, or false having touched
    /// nothing but the miss counter. \p frame must be non-null; a null
    /// out-param misses rather than faults. A hit shares the stored, immutable
    /// generation (its time is the frame it was evaluated at) and refreshes the
    /// entry's LRU position. With \p retainedOut, also the retained handle
    /// Publish stored (null for a pose-only entry); with \p bytesOut, the
    /// entry's accounted payload bytes, without the tables it shares.
    bool Lookup(const RigExecFrameCacheKey &key, RigExecSharedFrame *frame,
                std::shared_ptr<const void> *retainedOut = nullptr,
                size_t *bytesOut = nullptr) const;

    /// Stores \p frame -- evaluated at \p time -- under \p key, evicting
    /// least-recently-used entries down to the byte cap as needed. Returns
    /// false when the entry was not stored and the caller falls back to live
    /// evaluation: the frame is null or invalid, or its bytes, with the tables
    /// it shares, exceed the whole cap. Publishing under a held key replaces
    /// the frame and refreshes its LRU position; counts one publish either way.
    /// \p provenance, when given, is recorded as the entry's dependency
    /// record; a null records an empty one.
    bool Publish(const RigExecFrameCacheKey &key, RigExecTicks time,
                 RigExecSharedFrame frame,
                 const RigExecEntryProvenance *provenance = nullptr);
    /// The sparse-reuse Publish: stores \p frame plus the retained
    /// source snapshot, accounted at \p cost beside the frame's own
    /// bytes: a table it shares is charged when the first entry naming it is
    /// stored and released with the last. \p retained is opaque here (a
    /// RigExecRetainedFrameState to frameCacheSparsity.h); a null handle
    /// with a cost is declined, like an invalid frame. Otherwise the
    /// contract is Publish's: replace-on-held-key, LRU refresh, eviction
    /// down to the cap, drop-when-oversized.
    /// \p provenance is recorded as in Publish.
    bool Publish(const RigExecFrameCacheKey &key, RigExecTicks time,
                 RigExecSharedFrame frame, RigExecRetainedCost cost,
                 std::shared_ptr<const void> retained,
                 const RigExecEntryProvenance *provenance = nullptr);

    /// Answers the provenance Publish recorded under \p key, or false when
    /// no entry (or no provenance) is held. A null out-param misses rather
    /// than faults. Does not refresh the entry's LRU position: retirement
    /// scans must not pin what they inspect.
    bool LookupProvenance(const RigExecFrameCacheKey &key,
                          RigExecEntryProvenance *provenance) const;

    /// Records \p time as served under \p key: the alias list of a digest
    /// that serves many frames. No-op when no entry is held, when the time
    /// is already listed, or past the alias cap. Called on the serving
    /// path (a cache hit); under the shard lock, never across evaluation.
    void NoteProvenanceAlias(const RigExecFrameCacheKey &key,
                             RigExecTicks time);

    /// Drops the entry under \p key, if any. Returns whether one was held.
    bool Evict(const RigExecFrameCacheKey &key);

    /// Drops every entry of \p compiledRigSignature -- the baked capture index hit
    /// the compiled rig -- returning how many were held. Locks one shard at a
    /// time, like eviction; entries of every other compiled rig are untouched.
    size_t EvictCompiledRig(uint64_t compiledRigSignature);

    /// Drops every entry and zeroes the counters. The byte cap is unchanged.
    void Clear();

    /// Installs the eviction callback (null uninstalls); see
    /// RigExecFrameCacheEvictionCallback for the delivery contract.
    void SetEvictionCallback(RigExecFrameCacheEvictionCallback callback);

    /// The per-rig byte cap. Publish evicts down to it; an entry larger than
    /// the whole cap is dropped rather than stored. Reducing the cap evicts
    /// down to it immediately.
    void SetByteCap(size_t bytes);
    size_t GetByteCap() const;

    RigExecFrameCacheStats Stats() const;

private:
    // One stored generation behind a shared handle: Lookup copies the handle
    // under the shard lock, which keeps allocation out of the critical
    // section. The frame is immutable once stored.
    struct _Entry {
        RigExecTicks time = kRigExecDefaultTicks;
        RigExecSharedFrame frame;
        size_t bytes = 0;
        // The sparse-reuse retained handle (a RigExecRetainedFrameState),
        // null for a pose-only entry. Accounted inside `bytes`, which is
        // the frame's bytes plus the retained bytes; the tables it shares are
        // charged apart (_ChargeTables).
        std::shared_ptr<const void> retained;
        std::vector<RigExecSharedTable> tables;
        // The entry's dependency record, empty when Publish
        // recorded none. Copied out under the shard lock by
        // LookupProvenance; appended to (aliases only) by
        // NoteProvenanceAlias.
        RigExecEntryProvenance provenance;
        // LRU clock tick of the last Lookup or Publish touching this entry.
        // Relaxed: a race only evicts early (a miss, never a wrong pose).
        mutable std::atomic<uint64_t> lastUse{0};
    };
    struct _Shard {
        mutable std::mutex mutex;
        // Mutable: Lookup edits through a const handle -- refreshing the
        // LRU position and dropping corrupt entries -- the same way it
        // counts hits and misses through one.
        mutable std::unordered_map<RigExecFrameCacheKey,
                                   std::shared_ptr<_Entry>,
                                   RigExecFrameCacheKeyHash>
            map;
    };
    static constexpr size_t _kShardCount = 16;

    _Shard &_GetShard(const RigExecFrameCacheKey &key)
    {
        return _shards[RigExecFrameCacheKeyHash{}(key) % _kShardCount];
    }
    const _Shard &_GetShard(const RigExecFrameCacheKey &key) const
    {
        return _shards[RigExecFrameCacheKeyHash{}(key) % _kShardCount];
    }

    // Evicts least-recently-used entries until the held bytes fit the cap,
    // locking one shard at a time: a scan pass finds the globally-oldest
    // entry, a second pass drops it if it is still that old. A racing touch
    // rescans rather than evicting a live entry.
    void _EvictUntilUnderCap();

    // Charges the tables of an entry about to be stored, or releases those
    // of one no longer stored, whose handle must still be held. Called
    // outside every shard lock.
    void _ChargeTables(const _Entry &entry);
    void _ReleaseTables(const _Entry &entry) const;

    // Reports dropped entries outside every shard lock. \p evicted is
    // moved-from; an empty vector reports nothing. Const so Lookup's
    // corrupt drop (itself const) reports through the same path.
    void _ReportEvictions(std::vector<RigExecFrameCacheEviction> evicted) const;

    mutable std::array<_Shard, _kShardCount> _shards;
    mutable std::atomic<uint64_t> _clock{1};
    mutable std::atomic<size_t> _byteCap{kRigExecFrameCacheDefaultByteCap};
    mutable std::atomic<size_t> _hits{0};
    mutable std::atomic<size_t> _misses{0};
    mutable std::atomic<size_t> _published{0};
    mutable std::atomic<size_t> _evictions{0};
    mutable std::atomic<size_t> _entryCount{0};
    mutable std::atomic<size_t> _bytes{0};
    // Per allocation the stored entries share: how many of them, or of the
    // charged tables, hold it, and the bytes it was charged at.
    struct _SharedHold {
        size_t holders = 0;
        size_t bytes = 0;
    };
    mutable std::mutex _sharedMutex;
    mutable std::unordered_map<const void *, _SharedHold> _sharedHolds;
    mutable std::atomic<size_t> _sharedBytes{0};
    mutable std::mutex _callbackMutex;
    RigExecFrameCacheEvictionCallback _evictionCallback;
};

} // namespace rigExec

#endif // RIGEXEC_FRAME_CACHE_H
