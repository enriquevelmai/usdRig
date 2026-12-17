// RigExec Hydra 2.0 filtering scene indices:
//   upstream (UsdImaging chain)
//     -> RigExecInternalPrimPruningSceneIndex   (owned generated paths only)
//     -> RigExecBindingResolvingSceneIndex      (immutable compiled rig)
//     -> RigExecResultsSceneIndex               (cached snapshot overlays)
//     -> downstream (merging scene index / renderer)
// The public boundary contains only standard Hydra data:
// HdXformSchema matrices, flat HdPrimvarsSchema entries for points and
// normals, HdExtentSchema min/max, and HdBlockDataSource masks for the
// derivative entries of owned points. Renderers never call RigExec.
#ifndef RIGEXEC_IMAGING_SCENE_INDICES_H
#define RIGEXEC_IMAGING_SCENE_INDICES_H

#include "snapshotStore.h"
#include "upstreamTable.h"

#include "pxr/base/tf/token.h"

#include "pxr/imaging/hd/filteringSceneIndex.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace rigExec {

class RigExecInternalPrimPruningSceneIndex;
using RigExecInternalPrimPruningSceneIndexRefPtr =
    TfRefPtr<RigExecInternalPrimPruningSceneIndex>;
class RigExecBindingResolvingSceneIndex;
using RigExecBindingResolvingSceneIndexRefPtr =
    TfRefPtr<RigExecBindingResolvingSceneIndex>;
class RigExecResultsSceneIndex;
using RigExecResultsSceneIndexRefPtr = TfRefPtr<RigExecResultsSceneIndex>;
class RigExecXformOverrideSceneIndex;
using RigExecXformOverrideSceneIndexRefPtr =
    TfRefPtr<RigExecXformOverrideSceneIndex>;

/// Whether a control guide with this shape/drawMode pair is DRAWN at all.
///
/// The single predicate behind both the synthesized prim and the computed
/// extent. allowedTokens is documentation rather than enforcement, so an
/// unrecognized pair has to mean something definite -- it means nothing is
/// drawn, and the extent has to agree or a host frames empty space around a
/// guide that does not exist.
bool RigExecControlGuideIsDrawn(const TfToken &shape, const TfToken &drawMode);

/// The checked inverse the results scene index composes driven transforms
/// with: false for a non-finite, ill-conditioned or singular \p m, and
/// \p inverse is then unspecified. The published-revision reader
/// (RigExecImaging_GetPublishedXformRevisionForStage) uses the same test.
bool RigExecTryInvertXform(const GfMatrix4d &m, GfMatrix4d *inverse);

/// The Hydra container and leaf naming the rig adapter's time-varying
/// trigger (rigAdapter.cpp): UsdImagingStageSceneIndex::SetTime dirties
/// rigExec/time on every RigExecRoot prim, and
/// RigExecResultsSceneIndex::_PrimsDirtied pulls the frame out of it and
/// evaluates -- the path that lets a host with no RigExec timeline glue
/// (usdrecord) record a live evaluation.
const TfToken &RigExecTriggerContainerToken();
const TfToken &RigExecTriggerLeafToken();

/// The leaf, in the same `rigExec` container, naming the imaging context a
/// TOP-LEVEL prim's stage belongs to: `rigExec/stageKey`, a
/// HdRetainedTypedSampledDataSource<uint64_t> the rig adapter contributes
/// (rigAdapter.cpp). It is how a chain built with no stage learns which
/// per-stage context to bind to -- see registry.h, "Chain -> context
/// binding" -- and the TouchPose highlight index binds through it too.
const TfToken &RigExecStageKeyLeafToken();

/// The container an upstream scene index publishes on the prim that owns an
/// attribute, `rigExecInputs`: one HdSampledDataSource child per attribute,
/// named by attribute name (upstreamTable.h).
const TfToken &RigExecUpstreamInputsToken();

/// The stage key carried by the first top-level prim of \p entries that
/// has one, read from \p input; 0 when no top-level prim in the batch
/// carries it (a batch of descendants, or a chain over a scene that is not
/// a UsdImaging stage scene index).
uint64_t RigExecStageKeyFromAddedEntries(
    const HdSceneIndexBaseRefPtr &input,
    const HdSceneIndexObserver::AddedPrimEntries &entries);

/// Removes only the derived __RigExecGenerated application paths owned by
/// the current system. The predicate is deliberately narrow:
/// exactly the reserved scopes registered by the compiler; unrelated
/// authored prims, computations, and notices pass through unchanged.
class RigExecInternalPrimPruningSceneIndex final
    : public HdSingleInputFilteringSceneIndexBase {
public:
    static RigExecInternalPrimPruningSceneIndexRefPtr
    New(const HdSceneIndexBaseRefPtr &inputSceneIndex)
    {
        return TfCreateRefPtr(
            std::make_unique<RigExecInternalPrimPruningSceneIndex>(
                _FactoryTag{0}, inputSceneIndex)
                .release());
    }

    /// Registers/replaces the owned generated scopes (one per rig).
    void SetOwnedScopes(const std::set<SdfPath> &scopes);

    HdSceneIndexPrim GetPrim(const SdfPath &primPath) const override;
    SdfPathVector GetChildPrimPaths(const SdfPath &primPath) const override;

protected:
    void
    _PrimsAdded(const HdSceneIndexBase &sender,
                const HdSceneIndexObserver::AddedPrimEntries &entries) override;
    void _PrimsRemoved(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::RemovedPrimEntries &entries) override;
    void _PrimsDirtied(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::DirtiedPrimEntries &entries) override;

private:
    /// Passkey for New(): not an aggregate, so a braced empty list cannot
    /// build it, and only this class can name the type.
    struct _FactoryTag {
        explicit _FactoryTag(int)
        {
        }
    };

public:
    RigExecInternalPrimPruningSceneIndex(
        _FactoryTag, const HdSceneIndexBaseRefPtr &inputSceneIndex);

private:
    bool _IsOwned(const SdfPath &path) const;

    /// Empty when no entry is owned, so the caller forwards the input as is.
    template <class Entries>
    std::optional<Entries> _FilterOwned(const Entries &entries) const
    {
        if (_ownedScopes.empty()) {
            return std::nullopt;
        }
        auto owned = std::find_if(
            entries.begin(), entries.end(),
            [this](const auto &entry) { return _IsOwned(entry.primPath); });
        if (owned == entries.end()) {
            return std::nullopt;
        }
        Entries filtered(entries.begin(), owned);
        for (++owned; owned != entries.end(); ++owned) {
            if (!_IsOwned(owned->primPath)) {
                filtered.push_back(*owned);
            }
        }
        return filtered;
    }

    std::set<SdfPath> _ownedScopes;
};

/// In-memory transform previews for prims the rig does not drive.
///
/// This is the manipulation preview for a plain Xformable. A rig prim's
/// preview goes through the evaluator, because moving a control has to re-run
/// the rig; a prim with no rig behind it has nothing to re-run, so its preview
/// is its transform, held here and overlaid on the way past.
///
/// WHAT IS STORED IS A WORLD-SPACE DELTA, post-multiplied:
///
///     xform'(X) = xform(X) . delta     for X at or under the previewed prim
///
/// and not the prim's new local matrix, because by the time a prim reaches
/// this filter its transform is already FLATTENED -- the same reason the
/// results index marks its own driven matrices resetXformStack=true
/// (see _ComputeDrivenXform). Overriding a flattened matrix with a local one
/// would drop every ancestor, and overriding only the previewed prim would
/// leave its children behind at the parent's old place.
///
/// A post-multiplied delta answers both: applied to the prim it is the move,
/// and applied to a descendant it is the same move around the same pivot,
/// which is what inheriting a parent's transform means. One multiply per
/// prim, no ancestor lookups, and it is the quantity a manipulator already
/// computes -- a world translation of d is a delta of Translate(d).
///
/// Deltas are replaced as a SET rather than one at a time. A manipulation
/// changes the same handful of prims on every mouse sample, and computing the
/// dirty set as the union of what was previewed and what now is makes one
/// call enough to add, change, and drop in any combination.
///
/// Nothing here is ever authored. On release the application authors the
/// committed values to the stage and drops the deltas in one step, and the
/// prim's own authored transform is what is drawn from then on.
class RigExecXformOverrideSceneIndex final
    : public HdSingleInputFilteringSceneIndexBase {
public:
    static RigExecXformOverrideSceneIndexRefPtr
    New(const HdSceneIndexBaseRefPtr &inputSceneIndex)
    {
        return TfCreateRefPtr(std::make_unique<RigExecXformOverrideSceneIndex>(
                                  _FactoryTag{0}, inputSceneIndex)
                                  .release());
    }

    /// Replaces every preview delta and dirties the xform locator across the
    /// subtree of each path that entered, left, or changed.
    void SetWorldDeltas(const std::map<SdfPath, GfMatrix4d> &deltas);

    /// Equivalent to SetWorldDeltas({}), named for the call site that means it.
    void ClearWorldDeltas()
    {
        SetWorldDeltas({});
    }

    bool HasWorldDeltas() const;

    HdSceneIndexPrim GetPrim(const SdfPath &primPath) const override;

    SdfPathVector GetChildPrimPaths(const SdfPath &primPath) const override
    {
        return _GetInputSceneIndex()->GetChildPrimPaths(primPath);
    }

protected:
    void
    _PrimsAdded(const HdSceneIndexBase &sender,
                const HdSceneIndexObserver::AddedPrimEntries &entries) override;
    void _PrimsRemoved(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::RemovedPrimEntries &entries) override;
    void _PrimsDirtied(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::DirtiedPrimEntries &entries) override;

private:
    /// Passkey for New(): not an aggregate, so a braced empty list cannot
    /// build it, and only this class can name the type.
    struct _FactoryTag {
        explicit _FactoryTag(int)
        {
        }
    };

public:
    RigExecXformOverrideSceneIndex(
        _FactoryTag, const HdSceneIndexBaseRefPtr &inputSceneIndex);

private:
    /// The delta governing \p path: the nearest previewed ancestor's, or
    /// its own. Null when no preview applies.
    const GfMatrix4d *_FindDelta(const SdfPath &path) const;

    /// Dirties the xform locator on \p path and every descendant upstream.
    void
    _DirtyXformSubtree(const SdfPath &path,
                       HdSceneIndexObserver::DirtiedPrimEntries *entries) const;

    /// Hydra pulls on its own thread while the application sets deltas on its
    /// own; the map is small and the critical sections are tiny.
    mutable std::mutex _mutex;
    std::map<SdfPath, GfMatrix4d> _deltas;
    /// Written under _mutex; lets a pull with no preview skip the lock.
    std::atomic<bool> _hasDeltas{false};
};

/// Atomically receives the compiler-produced immutable compiled rig and
/// carries the reverse output map. With the USD backend the
/// compiled output addresses are stage paths, so prim shells pass through
/// unchanged; a compiled rig replacement resyncs the previously and newly
/// published outputs. The scene index never inspects Hydra to reconstruct
/// rig semantics.
class RigExecBindingResolvingSceneIndex final
    : public HdSingleInputFilteringSceneIndexBase {
public:
    /// The immutable compiled rig payload: which Hydra prims receive published
    /// results in this generation.
    struct CompiledRigBinding {
        uint64_t id = 0;
        std::set<SdfPath> publishedPrims;
    };
    using CompiledRigBindingConstPtr =
        std::shared_ptr<const CompiledRigBinding>;

    static RigExecBindingResolvingSceneIndexRefPtr
    New(const HdSceneIndexBaseRefPtr &inputSceneIndex)
    {
        return TfCreateRefPtr(
            std::make_unique<RigExecBindingResolvingSceneIndex>(_FactoryTag{0},
                                                                inputSceneIndex)
                .release());
    }

    /// Atomically swaps the compiled rig and dirties the affected outputs
    /// (universal locator for output-set changes).
    void SetCompiledRigBinding(CompiledRigBindingConstPtr compiledRig);

    CompiledRigBindingConstPtr GetCompiledRigBinding() const
    {
        return std::atomic_load(&_compiledRig);
    }

    HdSceneIndexPrim GetPrim(const SdfPath &primPath) const override;
    SdfPathVector GetChildPrimPaths(const SdfPath &primPath) const override;

protected:
    void
    _PrimsAdded(const HdSceneIndexBase &sender,
                const HdSceneIndexObserver::AddedPrimEntries &entries) override;
    void _PrimsRemoved(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::RemovedPrimEntries &entries) override;
    void _PrimsDirtied(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::DirtiedPrimEntries &entries) override;

private:
    /// Passkey for New(): not an aggregate, so a braced empty list cannot
    /// build it, and only this class can name the type.
    struct _FactoryTag {
        explicit _FactoryTag(int)
        {
        }
    };

public:
    RigExecBindingResolvingSceneIndex(
        _FactoryTag, const HdSceneIndexBaseRefPtr &inputSceneIndex);

private:
    CompiledRigBindingConstPtr _compiledRig;
};

/// Overlays cached xform, primvar, and extent leaves from the snapshot
/// store. GetPrim() only reads the atomic immutable snapshot
/// and constructs/returns cached data-source overlays; it never computes,
/// waits, changes time, or locks the authoring stage.
/// Snapshot-only publishers must populate xformResetPaths for authored
/// reset boundaries; the USD bridge captures these before Hydra flattening.
class RigExecResultsSceneIndex final
    : public HdSingleInputFilteringSceneIndexBase {
public:
    static RigExecResultsSceneIndexRefPtr
    New(const HdSceneIndexBaseRefPtr &inputSceneIndex,
        std::shared_ptr<RigExecSnapshotStore> store)
    {
        return TfCreateRefPtr(
            std::make_unique<RigExecResultsSceneIndex>(
                _FactoryTag{0}, inputSceneIndex, std::move(store))
                .release());
    }

    /// Tells the directory this chain is gone (RigExecImagingRegistry::
    /// ReleaseChain): the last chain of an automatically activated context
    /// releases that activation, its stage and its worker threads.
    ~RigExecResultsSceneIndex() override;

    /// Called by the publisher after a complete generation swap: sends
    /// coalesced dirtied notices from the per-prim changed-leaf sets.
    /// Value changes start from the narrowest logical
    /// leaves and are expanded with
    /// HdContainerDataSourceEditor::ComputeDirtyLocators() because v0.1
    /// rebuilds the retained container handles per generation;
    /// structural entries use universal dirtiness.
    /// Resolves \p primPath's world transform against every constraint-driven
    /// ancestor (or itself). False when none applies.
    HdSceneIndexPrim _GetPrim(const SdfPath &primPath, bool staleFrames) const;

    bool _ComputeDrivenXform(const SdfPath &primPath,
                             const HdContainerDataSourceHandle &inputDataSource,
                             const RigExecImagingSnapshot &snapshot,
                             GfMatrix4d *result,
                             float shutterOffset = 0.0f) const;

    /// Dirties \p locators on every descendant present upstream, plus the
    /// synthesized guide children present only here.
    void _DirtySubtree(const SdfPath &path,
                       const HdDataSourceLocatorSet &locators,
                       HdSceneIndexObserver::DirtiedPrimEntries *entries) const;
    void _DirtySubtree(const SdfPath &path,
                       const HdDataSourceLocatorSet &locators,
                       const RigExecImagingSnapshot *snapshot,
                       HdSceneIndexObserver::DirtiedPrimEntries *entries) const;

    /// _DirtySubtree over each of \p roots once; a root inside another
    /// root's subtree is already covered and skipped.
    void
    _DirtySubtrees(std::vector<SdfPath> roots,
                   const HdDataSourceLocatorSet &locators,
                   HdSceneIndexObserver::DirtiedPrimEntries *entries) const;

    /// Dirties \p locators on the synthesized guide children announced
    /// under \p path. Their matrices bake the asset root's world transform,
    /// so no ancestor's dirtiness reaches them.
    void _DirtyAnnouncedGuideChildren(
        const SdfPath &path, const HdDataSourceLocatorSet &locators,
        HdSceneIndexObserver::DirtiedPrimEntries *entries) const;

    /// Does the current generation drive this prim's transform?
    bool _IsDrivenXform(const SdfPath &path) const;

    /// The asset root's world transform as THIS index reports it, so a
    /// driven asset root carries its guides with it.
    GfMatrix4d
    _ResolveAssetRootWorld(const SdfPath &assetRoot,
                           const RigExecImagingSnapshot &snapshot) const;

    /// Brings _announcedDrivenXforms for \p path in line with the current
    /// generation. Runs whether or not this index is observed.
    void _RefreshDrivenXform(const SdfPath &path);

    /// Guide elements this prim should have in the current generation.
    /// One byte per payload element: bit 0 is its sphere and bit 1 its cone.
    std::vector<uint8_t> _DesiredGuideTopology(const SdfPath &path) const;

    /// Records the guide topology without emitting. Runs whether or not this
    /// index is observed.
    void _RefreshAnnouncedGuides(const SdfPath &path);

    /// The Hydra prim type this prim's synthesized control guide should
    /// have in the current generation, or an empty token when it should
    /// have none. The type IS the desired-state
    /// answer here: a control draws exactly one guide child, but changing
    /// guide:shape or guide:drawMode changes what kind of prim it is.
    TfToken _DesiredControlGuideType(const SdfPath &path) const;

    /// Records the control-guide announcement without emitting. Runs
    /// whether or not this index is observed, for the same reason
    /// _RefreshAnnouncedGuides does.
    void _RefreshAnnouncedControlGuide(const SdfPath &path);

    /// The Hydra prim types this prim's synthesized volume weight guide
    /// children should have in the current generation, in index order;
    /// empty for none.
    ///
    /// Both a count and a set of types, unlike its two siblings, because
    /// a volume guide varies in both: the number of drawn iso-surfaces
    /// depends on the falloff band, and guide:drawMode decides what kind
    /// of prim each surface is.
    std::vector<TfToken> _DesiredVolumeGuideTypes(const SdfPath &path) const;

    /// Records the volume-guide announcement without emitting. Runs
    /// whether or not this index is observed, for the same reason
    /// _RefreshAnnouncedGuides does.
    void _RefreshAnnouncedVolumeGuides(const SdfPath &path);

    void NotifyGenerationPublished(const RigExecPublishedDirtyVector &dirtied);

    /// Frames on demand: the frame table gained or lost frames. Dirties the
    /// value leaves every published prim answers at a time offset
    /// (primvars, extent) and the transform of every driven subtree, so a
    /// reader that got "not yet" (an empty value) reads again. Main thread;
    /// no registry lock held.
    void NotifyFramesChanged();

    bool AnswersOtherFrames(const SdfPath &primPath) const;
    bool Drives(const SdfPath &primPath) const;

    /// GetPrim whose offset reads fall back to the frame a reset superseded
    /// (RigExecFrameTable::FindStale) while the fresh one is demanded.
    HdSceneIndexPrim GetPrimWithStaleFrames(const SdfPath &primPath) const;

    /// The store this index reads (atomically swappable, see SetStore).
    std::shared_ptr<RigExecSnapshotStore> GetStore() const
    {
        return std::atomic_load(&_store);
    }

    /// Rebinds this index to another store -- its chain bound to a new
    /// imaging context -- and announces the swap exactly as a generation
    /// swap is announced: every prim published before or after is
    /// structural, so values, driven subtrees, guide children and overlays
    /// all reconcile. Hydra pulls on other threads see either store, never
    /// a torn one.
    void SetStore(std::shared_ptr<RigExecSnapshotStore> store);

    /// The controls whose rigGuideCtrl child draws opaque whatever opacity
    /// the rig publishes for it: the host's selection, so a control a dial
    /// has faded to nothing shows while it is selected and hides again
    /// when it is not. A viewer state, never part of a generation: cached
    /// frames are untouched. Dirties the guides entering and leaving, and
    /// adds or removes the child of one whose opacity is an unconnected
    /// zero, which has none otherwise.
    void SetShownGuides(const SdfPathSet &controls);

    /// The imaging context this index's chain is bound to (0 = unbound).
    /// Written by the registry directory when it (re)binds the chain; the
    /// time trigger and eager activation resolve their context through it.
    uint64_t GetContextKey() const
    {
        return _contextKey.load();
    }
    void SetContextKey(uint64_t key)
    {
        _contextKey.store(key);
    }

    /// Pulls this chain's upstream inputs again over the context's current
    /// window (RigExecImagingRegistry::SetWarmRange calls it after a window
    /// change) and hands the table to the context. Call with no context
    /// lock held, since the pull calls into upstream data sources, and on
    /// the thread that delivers this index's notices, which owns the noted
    /// prims.
    void PullUpstreamInputs();

    /// The table this chain last handed to its context (null before any
    /// pull, or while no prim carries `rigExecInputs`). For tests.
    std::shared_ptr<const RigExecUpstreamTable> GetUpstreamTable() const
    {
        return std::atomic_load(&_upstreamTable);
    }

    HdSceneIndexPrim GetPrim(const SdfPath &primPath) const override;
    SdfPathVector GetChildPrimPaths(const SdfPath &primPath) const override;

protected:
    void
    _PrimsAdded(const HdSceneIndexBase &sender,
                const HdSceneIndexObserver::AddedPrimEntries &entries) override;
    void _PrimsRemoved(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::RemovedPrimEntries &entries) override;
    void _PrimsDirtied(
        const HdSceneIndexBase &sender,
        const HdSceneIndexObserver::DirtiedPrimEntries &entries) override;

private:
    /// Passkey for New(): not an aggregate, so a braced empty list cannot
    /// build it, and only this class can name the type.
    struct _FactoryTag {
        explicit _FactoryTag(int)
        {
        }
    };

public:
    RigExecResultsSceneIndex(_FactoryTag,
                             const HdSceneIndexBaseRefPtr &inputSceneIndex,
                             std::shared_ptr<RigExecSnapshotStore> store);

private:
    /// The current generation of the bound store (null when none).
    RigExecImagingSnapshotConstPtr _CurrentSnapshot() const
    {
        const std::shared_ptr<RigExecSnapshotStore> store = GetStore();
        return store ? store->Get() : nullptr;
    }

    /// Pulls the batch's rigExec/stageKey and asks the directory to
    /// (re)bind this chain when it names another context than the bound
    /// one. Runs whether or not this index is observed.
    void
    _BindToStageContext(const HdSceneIndexObserver::AddedPrimEntries &entries);

    /// Whether \p entry dirties the rigExec/time trigger of an active rig
    /// root of this chain's context.
    bool _IsTimeTriggerDirty(
        const HdSceneIndexObserver::DirtiedPrimEntries::value_type &entry)
        const;

    /// Why an upstream pull runs: a trigger at a new T0 (the caller
    /// evaluates next), a source added, removed or dirtied (the context
    /// re-evaluates at its time), or a new window (nothing to re-evaluate:
    /// the values at T0 stand).
    enum class _UpstreamPull { Trigger, Sources, Window };

    /// Notes the added prims whose data carries `rigExecInputs`; true when
    /// a noted prim was added.
    bool
    _NoteUpstreamAdded(const HdSceneIndexObserver::AddedPrimEntries &entries);

    /// Notes the prims whose dirty intersects `rigExecInputs` (a universal
    /// dirty only on a prim already noted); true when any.
    bool _NoteUpstreamDirtied(
        const HdSceneIndexObserver::DirtiedPrimEntries &entries);

    /// Forgets the noted prims at or under the removed paths; true when
    /// any went.
    bool _NoteUpstreamRemoved(
        const HdSceneIndexObserver::RemovedPrimEntries &entries);

    /// One pull, plus at most one more for a notice that arrived while it
    /// ran (a source may send one from GetValue); a further notice during
    /// that second pull is dropped with a diagnostic.
    void _RequestUpstreamPull(_UpstreamPull why);

    /// Reads every noted prim's sources with no lock held, builds the
    /// table and hands it to the context (upstreamTable.h). A trigger whose
    /// T0 lies inside the stored window, with no source change since,
    /// re-derives only the values at T0 and calls no data source.
    void _PullUpstreamOnce(_UpstreamPull why);

    /// Reconciles the announced synthesized guide children of one
    /// published prim against the current snapshot, emitting exact
    /// PrimsAdded/PrimsRemoved entries (joints and aggregate solvers
    /// draw as guide geometry like OpenExec's IrJointScope).
    void _SyncGuideChildren(const SdfPath &path,
                            HdSceneIndexObserver::AddedPrimEntries *added,
                            HdSceneIndexObserver::RemovedPrimEntries *removed);

    /// The same reconciliation for the single synthesized control-guide
    /// child, whose desired state is a prim type rather than a count.
    void
    _SyncControlGuideChild(const SdfPath &path,
                           HdSceneIndexObserver::AddedPrimEntries *added,
                           HdSceneIndexObserver::RemovedPrimEntries *removed);

    /// The same reconciliation for the volume weight iso-surface
    /// children, whose desired state is a per-index list of prim types.
    void
    _SyncVolumeGuideChildren(const SdfPath &path,
                             HdSceneIndexObserver::AddedPrimEntries *added,
                             HdSceneIndexObserver::RemovedPrimEntries *removed);

    /// Swapped atomically by SetStore (chain rebinding); every read goes
    /// through GetStore().
    std::shared_ptr<RigExecSnapshotStore> _store;
    std::atomic<uint64_t> _contextKey{0};

    /// Upstream inputs (upstreamTable.h), on the notice thread: the prims
    /// known to carry `rigExecInputs`, whether a source changed since the
    /// last pull, the last trigger time (T0), and the last table, swapped
    /// atomically for GetUpstreamTable.
    std::set<SdfPath> _upstreamPrims;
    bool _upstreamSourcesDirty = false;
    bool _haveUpstreamT0 = false;
    double _upstreamT0 = 0.0;
    std::shared_ptr<const RigExecUpstreamTable> _upstreamTable;
    std::atomic<bool> _upstreamPulling{false};
    std::atomic<bool> _upstreamRepull{false};
    std::atomic<bool> _upstreamInRepull{false};
    /// Guide topology already announced per published prim: one sphere/cone
    /// bit mask per payload element (mutated only on the serialized
    /// publication path).
    std::map<SdfPath, std::vector<uint8_t>> _announcedGuides;
    /// Control prims whose rigGuideCtrl child has been announced, and the
    /// prim type it was announced with.
    ///
    /// The type is kept, not just the fact of the announcement: an author
    /// switching guide:drawMode from wire to geometry leaves the child
    /// present but turns it from a basisCurves into a mesh, and a consumer
    /// only learns that from a fresh PrimsAdded carrying the new type.
    std::map<SdfPath, TfToken> _announcedControlGuides;

    /// Volume weight prims whose rigGuideVol_N children have been
    /// announced, and the prim type each was announced with.
    ///
    /// Types and not just a count, for both reasons at once: a
    /// guide:drawMode edit changes what kind of prim an existing child is,
    /// and the count itself moves when the falloff band changes. One
    /// vector answers both, so the announcement can never be half right.
    std::map<SdfPath, std::vector<TfToken>> _announcedVolumeGuides;

    /// Prims whose transform we published a driven override for, as of the
    /// last announcement. Needed to invalidate a subtree when a driven
    /// transform is REMOVED: by then the snapshot no longer mentions the
    /// prim, so nothing else records that its descendants carry a stale
    /// delta.
    std::set<SdfPath> _announcedDrivenXforms;

    /// Prims we have announced an influence-overlay displayColor on.
    ///
    /// Needed because a primvar APPEARING is not a dirty, it is a resync.
    /// HdSceneIndexAdapterSceneDelegate caches each rprim's primvar
    /// DESCRIPTORS and rebuilds them on PrimsAdded, not on a dirty --
    /// even a universal one. So turning the overlay on while the mesh is
    /// already synced leaves Storm drawing the mesh grey forever: the
    /// value is right there in the scene index, and nothing ever asks for
    /// it.
    ///
    /// Kept as our own record for the same reason _announcedDrivenXforms
    /// is: by the time the overlay is turned OFF the snapshot no longer
    /// says the prim ever had one.
    std::set<SdfPath> _announcedWeightOverlays;
    /// Meshes whose two deform computation children (shader mode) were
    /// announced, kept like the others so a later publication can remove
    /// them and re-announce the mesh with its own points again.
    std::set<SdfPath> _announcedGpuDeforms;
    /// SetShownGuides; read by Hydra pulls on other threads.
    mutable std::mutex _shownGuidesMutex;
    SdfPathSet _shownGuides;
    bool _GuideShown(const SdfPath &control) const;
    bool _DesiredGpuDeform(const SdfPath &path) const;
    void _RefreshAnnouncedGpuDeform(const SdfPath &path);
};

} // namespace rigExec

#endif // RIGEXEC_IMAGING_SCENE_INDICES_H
