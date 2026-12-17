// rigExecRuntime program state and pipeline contracts (M2 framework).
// RrProgram owns the opened file and the tables Open derives from it;
// RrStore owns every framework-visible slot domain: the avar table, the
// SSA fin/base version pools, matrices, aggregates, commit scratch, the
// prologue's retained arrays and their lasts, the frame records and volume
// placements the steps keep across runs, step outputs and the override
// flags. Every input a step reads is evaluated over the
// input slots (inputs.h); every other stage value it reads is static data
// the bake captured into the file, read through RrStatic. Family .cpps own
// their private scratch (solver live rests, revision packets, weight
// fields) behind the extension points on RrProgram, and implement the
// pipeline functions declared here. The framework implements
// Open/closure/walk/publish.
#ifndef RIGEXEC_RUNTIME_STORE_H
#define RIGEXEC_RUNTIME_STORE_H

#include "rigExecBinary/format.h"
#include "rigExecMath/realMath.h"
#include "rigExecRuntime/inputs.h"
#include "rigExecRuntime/opNodes.h"
#include "rigExecRuntime/values.h"
#include "rigExecGraph/opValues.h"
#include "rigExecGraph/providerInputs.h"
#include "rigExecGraph/providerRecords.h"
#include "rigExecGraph/windowHistory.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <unordered_map>

namespace rigExec {

// Runtime vectors and matrices are bare scalar arrays, so their key bytes
// are their object bytes and contiguous runs of them key with one append.
static_assert(sizeof(RrVec2f) == 2 * sizeof(float) &&
                  sizeof(RrVec3f) == 3 * sizeof(float) &&
                  sizeof(RrVec3r) == 3 * sizeof(RigExecReal) &&
                  sizeof(RrMat4r) == 16 * sizeof(RigExecReal) &&
                  std::is_trivially_copyable<RrVec2f>::value &&
                  std::is_trivially_copyable<RrVec3f>::value &&
                  std::is_trivially_copyable<RrVec3r>::value &&
                  std::is_trivially_copyable<RrMat4r>::value,
              "key runs need padding-free, trivially copyable elements");
template <> struct RigExecOpKeyBulkElement<RrVec2f> : std::true_type {};
template <> struct RigExecOpKeyBulkElement<RrVec3f> : std::true_type {};
template <> struct RigExecOpKeyBulkElement<RrVec3d> : std::true_type {};
template <> struct RigExecOpKeyBulkElement<RrMat4d> : std::true_type {};
template <> struct RigExecOpKeyBulkElement<RrMat4f> : std::true_type {};

// The runtime's field numbers of each table's inputs, in the tables'
// field order. A registered read (RrRegisteredRead) names the table field
// it binds by them.
enum RrLadderField : int {
    RrLadderRestSpace = 0,
    RrLadderDefaultSpace = 1,
    RrLadderPosedSpace = 2,
    RrLadderRestAvar0 = 3,
    // RrLadderRestAvar0 + k, k in 0..5.
    RrLadderDefaultAvar0 = 9,
    // RrLadderDefaultAvar0 + k, k in 0..5.
    RrLadderRotationOrder = 15,
    RrLadderParentSpace = 16,
    RrLadderParentDefaultSpace = 17,
    RrLadderAvarDefaultSpace = 18,
    RrLadderPosedDefaultSpace = 19,
    RrLadderRotationSign = 20,
    RrLadderFieldCount = 21,
};

enum RrSolverField : int {
    RrSolverBend = 0,
    RrSolverUpperOffset = 1,
    RrSolverLowerOffset = 2,
    RrSolverStretch = 3,
    RrSolverSoftness = 4,
    RrSolverBlendWeight = 5,
    RrSolverPreserveVolume = 6,
    RrSolverMidFollowWeight = 7,
    RrSolverRoll = 8,
    RrSolverTwist = 9,
    RrSolverMinLengthRatio = 10,
    RrSolverTwistTurns = 11,
    RrSolverRibbonSampleCount = 12,
    RrSolverIkSpace = 13,
    RrSolverPin = 14,
    RrSolverUpperScale = 15,
    RrSolverLowerScale = 16,
    RrSolverSoftDistance = 17,
    RrSolverLimbTwist = 18,
    RrSolverSpringBias = 19,
    RrSolverSpringMaxReach = 20,
    RrSolverFieldCount = 21,
};
static_assert(
    size_t(RrSolverFieldCount) == RigExecWireSolverFixedFieldCount,
    "solver fixed fields: format.h, serialize.cpp, computedCapture.cpp");

enum RrConstraintField : int {
    RrConstraintEnabled = 0,
    RrConstraintDefaultWeight = 1,
    RrConstraintOffset = 2,
    RrConstraintAffectX = 3,
    RrConstraintAffectY = 4,
    RrConstraintAffectZ = 5,
    RrConstraintTX = 6,
    RrConstraintTY = 7,
    RrConstraintTZ = 8,
    RrConstraintRX = 9,
    RrConstraintRY = 10,
    RrConstraintRZ = 11,
    RrConstraintSX = 12,
    RrConstraintSY = 13,
    RrConstraintSZ = 14,
    RrConstraintAimVector = 15,
    RrConstraintUpVector = 16,
    RrConstraintRotationOffset = 17,
    RrConstraintWorldUpVector = 18,
    RrConstraintPoleVector = 19,
    RrConstraintTwistDegrees = 20,
    RrConstraintStretch = 21,
    // An IK/FK match's scalars: switch, stretch, softDistance, upperScale,
    // lowerScale, pin, twist. Absent on every other constraint.
    RrConstraintMatchFirst = 22,
    // A harmonics constraint's scalars, at the same fields: amplitude,
    // decay, termination.
    RrConstraintHarmonicsFirst = 22,
    RrConstraintHarmonicsCount = 3,
    RrConstraintFieldCount = 29,
};

enum RrWeightField : int {
    RrWeightDefaultWeight = 0,
    RrWeightDriver = 1,
    RrWeightScale = 2,
    RrWeightBias = 3,
    RrWeightStrength = 4,
    RrWeightInvert = 5,
    RrWeightFalloffMin = 6,
    RrWeightFalloffMax = 7,
    RrWeightScaleXPos = 8,
    RrWeightScaleYPos = 9,
    RrWeightScaleZPos = 10,
    RrWeightScaleXNeg = 11,
    RrWeightScaleYNeg = 12,
    RrWeightScaleZNeg = 13,
    RrWeightScaleX = 14,
    RrWeightScaleY = 15,
    RrWeightScaleZ = 16,
    RrWeightExtentU = 17,
    RrWeightExtentV = 18,
    RrWeightFieldCount = 19,
};

// One slot's live ladder values, recomputed by the pose prologue when
// the ladders vary and seeded from the constants otherwise.
struct RrLadderLive {
    RrMat4r restSpace;
    RrMat4r defaultSpace;
    RrMat4r posedSpace;
    RigExecReal restAvars[6] = {0, 0, 0, 0, 0, 0};
    RigExecReal defaultAvars[6] = {0, 0, 0, 0, 0, 0};
    uint32_t rotationOrder = 0;
};

// One revision's publish row, filled by the geometry steps for the
// epilogue's weight-field and moved-property publication.
// Completed arrays are immutable snapshots. A writable spare becomes the next
// snapshot; an unshared old buffer may be recycled, while retained publications
// keep their old payload intact across later executions and workspace clones.
template <class T> class RrRetainedArray {
    std::shared_ptr<std::vector<T>> _data;

public:
    const std::vector<T> &Read() const
    {
        return _data ? *_data : Empty();
    }
    static const std::vector<T> &Empty();
    bool empty() const
    {
        return Read().empty();
    }
    size_t size() const
    {
        return Read().size();
    }
    const T *data() const
    {
        return Read().data();
    }
    void clear()
    {
        _data.reset();
    }
    std::vector<T> &Write()
    {
        if (!_data)
            _data = std::make_shared<std::vector<T>>();
        else if (!_data.unique())
            _data = std::make_shared<std::vector<T>>(*_data);
        return *_data;
    }
    void swap(std::vector<T> &spare)
    {
        if (_data && _data.unique()) {
            _data->swap(spare);
            return;
        }
        auto next = std::make_shared<std::vector<T>>();
        next->swap(spare);
        if (_data && _data.unique())
            spare.swap(*_data);
        _data = std::move(next);
    }
    // Another retainer of the current buffer, not a copy of its elements.
    // An empty slot shares one immutable empty vector. Write and swap leave
    // every outstanding share unchanged.
    std::shared_ptr<const std::vector<T>> Share() const;
};
// Namespace-owned empty storage avoids worker-local static initialization.
inline const std::vector<RrVec3f> RrEmptyRetainedPoints;
template <>
inline const std::vector<RrVec3f> &
RrRetainedArray<RrVec3f>::Empty()
{
    return RrEmptyRetainedPoints;
}

inline const std::vector<float> RrEmptyRetainedWeights;
template <>
inline const std::vector<float> &
RrRetainedArray<float>::Empty()
{
    return RrEmptyRetainedWeights;
}

inline const std::shared_ptr<const std::vector<RrVec3f>> RrEmptySharedPoints =
    std::make_shared<const std::vector<RrVec3f>>();
inline const std::shared_ptr<const std::vector<float>> RrEmptySharedWeights =
    std::make_shared<const std::vector<float>>();

template <class T>
std::shared_ptr<const std::vector<T>> RrRetainedEmptyShared();

template <>
inline std::shared_ptr<const std::vector<RrVec3f>>
RrRetainedEmptyShared<RrVec3f>()
{
    return RrEmptySharedPoints;
}

template <>
inline std::shared_ptr<const std::vector<float>>
RrRetainedEmptyShared<float>()
{
    return RrEmptySharedWeights;
}

template <class T>
inline std::shared_ptr<const std::vector<T>>
RrRetainedArray<T>::Share() const
{
    return _data ? std::shared_ptr<const std::vector<T>>(_data)
                 : RrRetainedEmptyShared<T>();
}

// Spare buffers a caller is no longer holding. The next fill of the same
// size reuses one instead of allocating. Thread-local: two readers on two
// threads do not share a pool. A share that is still held is not recycled,
// so its bytes stay immutable.
template <class T>
inline std::vector<std::vector<T>> &
RrRetainedPool()
{
    thread_local std::vector<std::vector<T>> pool;
    return pool;
}

// Gives \p spare \p count elements. A pooled buffer of that size is swapped
// in; otherwise resize allocates.
template <class T>
inline void
RrRetainedPrepare(std::vector<T> *spare, size_t count)
{
    if (spare->size() == count)
        return;
    if (spare->capacity() >= count) {
        spare->resize(count);
        return;
    }
    auto &pool = RrRetainedPool<T>();
    for (size_t i = 0; i < pool.size(); ++i) {
        if (pool[i].size() == count) {
            spare->swap(pool[i]);
            pool[i].swap(pool.back());
            pool.pop_back();
            return;
        }
    }
    spare->resize(count);
}

// Moves \p share's storage into the pool when \p share is its only owner.
// The vector was allocated non-const; the const pointer is the public view.
template <class T>
inline void
RrRetainedRecycle(std::shared_ptr<const std::vector<T>> share)
{
    if (!share || share.use_count() != 1 || share->capacity() == 0)
        return;
    auto &pool = RrRetainedPool<T>();
    if (pool.size() >= 32)
        return;
    pool.emplace_back();
    pool.back().swap(*const_cast<std::vector<T> *>(share.get()));
}

struct RrRevisionPublish {
    bool weightFieldPublished = false;
    uint32_t weightFieldTarget = 0;
    RrRetainedArray<float> weightField;
    std::string resultStatus;
    uint32_t target = 0;
};

// One chain's publish row: the deformed points the chain's OpChainTail
// left, or nothing when the chain has no base this run.
struct RrChainPublish {
    bool haveBase = false;
    uint32_t target = 0;
    RrRetainedArray<RrVec3f> result;
};

// One resolved weight field publication.
// Per-consumer pure weight field result, preserved when its producer skips.
struct RrWeightScalarReadContext {
    std::map<uint32_t, std::vector<int32_t>> versionsBySlot;
    std::map<std::pair<int32_t, int32_t>, size_t> scalarReadIndices;
    std::map<std::pair<int32_t, int32_t>, size_t> pointReadIndices;
};

struct RrWeightFieldResult {
    size_t count = 0;
    std::vector<float> values;
    bool ok = false;
    std::string error;
};

// The epilogue's share of a revision's resolved field (never a copy); the
// reader API copies it once (exec.cpp).
struct RrWeightFieldPublish {
    uint32_t target = 0;
    RrRetainedArray<float> weights;
};

// One derived target's publish row.
struct RrDerivedPublish {
    bool haveBase = false;
    uint32_t target = 0;
    RrRetainedArray<RrVec3f> result;
    /// A surface projector target publishes a matrix primvar instead,
    /// when this run measured one or its ray missed.
    bool matrixTarget = false;
    bool haveMatrix = false;
    RrMat4d matrix;
};

// Family-private scratch, defined in the family's own .cpp.
struct RrPoseScratch;
struct RrGeometryScratch;
struct RrWeightScratch;

// The frame's working state. Sized once at Open from the decoded tables;
// a run mutates values, never sizes.
struct RrStore {
    RigExecOpWorkspace opWorkspace;
    RigExecOpExecution opExecution;
    RigExecOpAdapterState opAdapter;
    std::vector<RigExecReal> avars, lastAvars;
    std::vector<RrPointFrame> base, fin;
    std::vector<uint32_t> finLast, baseLast;
    std::vector<RrMat4r> posedM, finalMatrix, baseMatrix;
    std::vector<RrPointFrameArray> aggregates;
    std::vector<RrLadderLive> ladders;
    std::vector<std::vector<RrPointFrame>> solverOutFrames;
    std::vector<std::vector<char>> solverOutPresent;
    // Per solver, the ribbon driver points the solve samples: the points
    // the bake read, set at Open.
    std::vector<std::vector<RrVec3f>> ribbonConstant;
    std::vector<RrCommitScratch> commits;
    std::vector<RrConstraintArraysLive> arrays;
    // The property chains' results this run (properties.cpp), keyed by the
    // attribute path id they are published at: chain targets and phased
    // consumers. Every read of such an attribute sees them.
    std::map<uint32_t, RrPropertyValue> propertyResults;
    // The same results by publish entry (one per attribute a chain or a
    // phased consumer publishes at), with whether this run published it;
    // an unpublished entry holds a zero value. These are current
    // publication values, separate from indexed version change tracking.
    std::vector<RrPropertyValue> propertyValues;
    std::vector<RrPropertyValue> propertyVersions;
    std::vector<char> propertyVersionValid, propertyVersionChanged;
    std::vector<char> propertyChainValid, propertyRecordStoodAside;
    std::vector<int32_t> propertyPublishedVersions;
    std::unordered_map<uint32_t, uint32_t> propertyPathSlots;
    std::vector<char> headOutputChanged, headRan;
    std::vector<char> restChanged, ladderChanged, topologyChanged;
    std::vector<std::vector<std::string>> headLines;
    std::vector<std::string> headMemoKeys;
    std::vector<std::string> opInputScratch;
    /// verifyLeafVersions: each step's source memo over array contents.
    std::vector<std::string> headContentKeys;
    /// verifyChainVersions: per value id, the last published key of a
    /// point-carrying value over its points' bytes.
    std::vector<std::string> chainContentKeys;
    /// verifyPacketVersions: per value id, the last published RevisionPacket
    /// key over its float arrays' bytes.
    std::vector<std::string> packetContentKeys;
    std::vector<RigExecProviderPlainState> providerValues;
    /// Per provider op: the authority and the unavailable input its op node
    /// stored, read when it publishes its result in the same step.
    std::vector<std::pair<uint8_t, int32_t>> providerOpPending;
    /// Per provider value producer (eval::spaces::ProviderProducers order):
    /// the authority and blocked flag its ProviderSelect node stored, read
    /// when it publishes its answer in the same step.
    std::vector<std::pair<uint8_t, uint8_t>> providerAnswerPending;
    std::vector<char> propertyPublished;
    std::vector<char> chainHaveBase, chainBaseDirty, lastHaveBase;
    std::vector<char> derivedHaveBase;
    std::vector<RrMat4r> switchFrames;
    std::vector<RrMat4r> deltaValues;
    std::vector<char> deltaPresent;
    std::vector<char> revisionRan;
    std::vector<RrRevisionPublish> revisionPublish;
    std::vector<RrChainPublish> chainPublish;
    std::vector<RrDerivedPublish> derivedPublish;
    std::vector<RrWeightPacket> weightPackets;
    // Per provider slot, what that volume's VolumePlacement op node last
    // stored (the program's slot-indexed volumePlacement) and whether it has
    // run. Sized at Open and never cleared, so a node the closure skipped
    // keeps its placement. The weight field and the published weight frames
    // read them.
    std::vector<RrMat4r> volumePlacement;
    std::vector<char> volumePlaced;
    // Per pose.frame_records entry, what its FrameMatrix step last wrote:
    // the provider matrix as the record's writer left it, and whether the
    // writer recorded it (identity and 0 where it did not). Sized at Open
    // and never cleared, so a step the closure skipped keeps its record.
    // An AtPrim transform phase reads them in the fold.
    std::vector<RrMat4r> frameMatrix;
    std::vector<char> frameMatrixValid;
    std::vector<float> poseWeights;
    // One flag per override number (RigExecBakedProgramImpl::overridden),
    // set while an input on the read's walk that is not Animated holds
    // other than its default, so the read walks the slots.
    std::vector<char> overridden;
    bool anyOverridden = false;
    // One flag per override number, set when an input on the read's walk
    // that is not Animated took a value (bits or HasValue) other than the
    // one the last run read. The closure re-runs the number's readers once
    // from it, and clears it.
    std::vector<char> changedSinceRun;
    bool anyChangedSinceRun = false;
    std::vector<char> xformMatrixPublished;
    /// The epilogue's shares of the chains' and derived targets' results,
    /// released once the reader API has copied them.
    std::map<uint32_t, RrRetainedArray<RrVec3f>> movedProperties;
    /// Matrix primvars a surface projector published, by property.
    std::map<uint32_t, RrMat4d> movedMatrices;
    std::map<uint32_t, RrWeightFieldPublish> weightFields;
    std::vector<RrWeightFieldResult> weightFieldResults;
    std::vector<char> weightFieldChanged;
    std::vector<RrWeightScalarReadContext> weightFieldContexts;
    std::vector<RrMat4r> volumePlacementBase;
    std::vector<char> volumePlacedBase;
    std::vector<char> jointMatrixPublished;
    std::vector<RrStepOutput> stepOutputs;
    std::vector<uint64_t> closedWords, closedSteps;
    // The steps the last Execute ran, by index, in completion order (a
    // serial run's body order). Rebuilt after the join; reserved at Open
    // to the step count.
    std::vector<int32_t> runTrace;
    // RigExecRuntimeReader::SetTaskDispatch: both set, Execute hands ready
    // clusters to dispatch and joins with wait; both empty, it runs serially.
    std::function<void(std::function<void()>)> dispatch;
    std::function<void()> wait;
    // &dispatch while Execute's op graph runs on it, else null: the one
    // window in which a body may hand extra tasks to the host (a point
    // range split). Set and cleared on the owner thread around the graph,
    // read-only to bodies in between; the graph's wait joins those tasks.
    const std::function<void(std::function<void()>)> *rangeDispatch = nullptr;
    // Per op (canonical index), sized at compile: the failure its body
    // reported this run. Written only by that op's body; read and cleared
    // on the owner thread after the join.
    std::vector<std::string> opErrors;
    std::vector<char> opFailed;
    // The last failed run's failure: its lowest failed op's.
    std::vector<std::string> failureLines;
    // Windowed operations (rigExecGraph/windowHistory.h), per windowed op:
    // the packet its body captured at the last run (written only by that
    // body), the earlier ticks' packets (oldest first, at most its frames),
    // whether the ring may have moved since its body last read it, and the
    // ring that body last read, which the next run compares by packet.
    // historyTick marks a history run, which only the reader's history
    // program makes (RigExecRuntimeReader::ExecuteHistory).
    std::vector<RigExecWindowPacketPtr> windowCaptures;
    std::vector<RigExecWindowRing> windowRings;
    std::vector<char> windowRingChanged;
    std::vector<RigExecWindowRing> windowRingRead;
    // Per windowed op, advanced whenever its ring moved: the values its op
    // publishes key by it, so a solve over a new history publishes a change
    // even when the frame's inputs hold still.
    std::vector<uint64_t> windowRingSerial;
    bool historyTick = false;
    bool everRan = false;
    // An Animated input was set, or the caller said time moved
    // (RigExecRuntimeReader::TouchAnimatedInputs): the next closure dirties
    // what a change of time dirties in the program, then clears it.
    bool animatedTouched = false;
    size_t lastClosedClusters = 0;
    // The slot-keyed leaves (RrProgram::slotKeyedLeaves) a run re-keys:
    // scratch, and how many the last run re-keyed.
    std::vector<RigExecValueId> leafQueue;
    size_t slotLeafKeys = 0;
    // Per op, this run: a slot its source memo reads was written
    // (RrProgram::slotSourceOps), so the memo is rebuilt. And how many kept
    // memos RIGEXEC_VERIFY_SOURCE_KEYS found moved.
    std::vector<char> sourceDirty;
    // The ops a sparse run visits for their memos: the ones that run on
    // every Execute (from Open) and, this run, the written ones; the other
    // visits would keep their memos and seed nothing.
    std::vector<uint32_t> sourceAlways, sourceSparse;
    size_t sourceKeyMismatches = 0;
    // How many memos of steps that read inputs the last run built.
    size_t sourceKeysBuilt = 0;
};

// The static data the steps read besides the tables and the input slots:
// stage values the bake captured once, at the bake time, into the file's
// tables (xform bases, native sources, constraint arrays, chain and
// derived bases, plugin movers' frame bytes). Every read of them goes
// through these accessors; the validator checked the sizes of the tables
// they index blindly. The geometry family converts the chain and derived
// bases and the dense blend sample points once, at Open.
struct RrStatic {
    const RigExecWireFile *file = nullptr;

    /// Constraint array \p k's authored tables.
    const std::vector<float> &ArrayWeights(size_t k) const
    {
        return file->pose->constraintArrays[k].weights;
    }
    const std::vector<RigExecWireVec3f> &ArrayTranslationOffsets(size_t k) const
    {
        return file->pose->constraintArrays[k].translationOffsets;
    }
    const std::vector<RigExecWireVec3f> &ArrayRotationOffsets(size_t k) const
    {
        return file->pose->constraintArrays[k].rotationOffsets;
    }
    bool ArrayOk(size_t k) const
    {
        return file->pose->constraintArrays[k].ok;
    }
    const std::vector<float> &ArrayPoleWeights(size_t k) const
    {
        return file->pose->constraintArrays[k].poleWeights;
    }
    bool ArrayPoleOk(size_t k) const
    {
        return file->pose->constraintArrays[k].poleOk;
    }
    /// The lines constraint array \p k's source and pole table reads
    /// reported, which the constraint step replays.
    const std::vector<std::string> &ArrayDiagnostics(size_t k) const
    {
        return file->pose->constraintArrays[k].diagnostics;
    }
    const std::vector<std::string> &ArrayPoleDiagnostics(size_t k) const
    {
        return file->pose->constraintArrays[k].poleDiagnostics;
    }
    /// Geometry chain \p chain's base points as the bake captured them, or
    /// null when it has none. A chain with a base slot reads that slot
    /// instead (RrGeoChainBase, the weight gathers).
    const std::vector<RigExecWireVec3f> *ChainBase(size_t chain) const
    {
        const RigExecWireChain &wire = file->geometry->chains[chain];
        return wire.haveBase ? &file->vec3fArrays[wire.base].v : nullptr;
    }
    /// Derived target \p id's base points, or null when it has none.
    const std::vector<RigExecWireVec3f> *DerivedBase(size_t id) const
    {
        const auto &entry = file->geometry->derivedIndex[id];
        const RigExecWireDerived &wire =
            file->geometry->chains[size_t(entry.first)]
                .derived[size_t(entry.second)];
        return wire.haveBase ? &file->vec3fArrays[wire.base].v : nullptr;
    }
};

// The tables a registered read belongs to, in the order the frozen
// context's patchable-input walk visits them.
enum class RrReadFamily : uint8_t {
    AvarBinding = 0,
    AvarConstantBinding = 1,
    Ladder = 2,
    SpaceSwitch = 3,
    Interpolator = 4,
    Solver = 5,
    Constraint = 6,
    WeightObject = 7,
    AutoClavicle = 8,
};

// One program-registered read (a RigExecBakedInput the program holds),
// Baked mode, bound in place: the Input of table field `field` of row
// `object` of its family's table (an interpolator's enable is field 0 and
// its dial k is 1 + k; an avar binding's is 0). `avar` is an avar
// binding's flat avar index (slot * 11 + channel), -1 for every other
// family.
struct RrRegisteredRead {
    const RigExecWireInput *read = nullptr;
    RrReadFamily family = RrReadFamily::Ladder;
    uint32_t object = 0;
    uint32_t field = 0;
    int32_t avar = -1;
};

// The geometry kernels' environment settings. Open reads them once, so no
// run reads the environment; a program a test assembles by hand keeps
// these defaults.
struct RrGeoSettings {
    /// RIGEXEC_ENABLE_SIMD: the skin and matrix kernels take the SSE2 path.
    bool useSimd = true;
};

// The opened program plus its working state. The table pointers borrow
// from `file`; the store is sized at Open.
struct RrProgram {
    // Explicit captured source state; no runtime Stage lookup or inferred frame validity.
    fb::RigExecWireRequiredStageFramesAdmission requiredStageFramesAdmission;
    bool requiredStageFramesFullOwed = false;
    std::vector<RrMat4d> transformValues;
    std::vector<char> transformHas;
    bool transformsMoved = true;
    bool stageInputsWritten = false;
    RigExecCompiledGraph opGraph;
    /// File.op_graph's nodes, compiled at Open; null without them.
    std::unique_ptr<RrOpNodes> opNodes;
    /// The windowed operations, settled from the common graph at compile
    /// (RigExecSettleWindowLayout), and the canonical-op mask of a history
    /// tick.
    struct WindowedOp {
        int32_t step = -1;
        uint32_t frames = 0;
        uint32_t op = UINT32_MAX;
        std::vector<uint32_t> inner;
        bool feedsWindow = false;
    };
    std::vector<WindowedOp> windowedOps;
    std::vector<char> historyMask;
    /// Per step: the windowed op whose body it is, or -1.
    std::vector<int32_t> windowOfStep;
    RigExecProviderPlainProgram providerProgram;
    /// Per op node: the provider value producer its ProviderSelect node
    /// answers, the provider op it runs and the provider refresh it runs,
    /// or -1.
    std::vector<int64_t> providerAnswerOfNode, providerOpOfNode, refreshOfNode;
    /// Per op node: the solver whose frames it stores, or -1.
    std::vector<int64_t> solverOfNode;
    /// What Open decoded. A program a test assembles by hand leaves it
    /// null and points the tables below at its own.
    std::unique_ptr<RigExecWireFile> file;

    const std::vector<RigExecWireStep> *steps = nullptr;
    const RigExecWireClustering *clustering = nullptr;
    const RigExecWireCones *cones = nullptr;
    const RigExecWireSlotMeta *slotMeta = nullptr;
    const RigExecWireConstants *constants = nullptr;
    const RigExecWireDomainPose *poses = nullptr;
    const RigExecWireDomainGeometry *geometry = nullptr;
    /// The weight objects weight packet op steps build: the leading entries of
    /// geometry->weightObjects, before the envelope-only ones.
    size_t stepWeightObjects = 0;
    /// Each path node's text, by id: one pass, a parent before its child.
    std::vector<std::string> nodeText;
    /// The static data every run reads, plugin movers' bytes included.
    RrStatic statics;
    /// The assemblers' stage reads (RrPathRead), sorted by (path, rest),
    /// built at Open; and the indices of its read rows, which every
    /// geometry prologue evaluates. The families resolve the rows their
    /// sites read at Open and index the table by them.
    std::vector<RrPathRead> pathReads;
    std::vector<uint32_t> pathReadRows;
    /// Read from the environment at Open; the geometry steps pass them to
    /// the kernels.
    RrGeoSettings geoSettings;
    /// RIGEXEC_VERIFY_CONSTANT_KEYS, read at Open: every run rebuilds the
    /// constant source memos the closure skips and fails if one moved.
    bool verifyConstantSources = false;
    /// RIGEXEC_VERIFY_LEAF_VERSIONS, read at Open: every run also builds
    /// each source memo over array contents and fails if the two disagree
    /// on a change.
    bool verifyLeafVersions = false;
    /// RIGEXEC_VERIFY_SPARSE_LEAVES, read at Open: every run re-keys the
    /// slot-keyed leaves it skips and fails if one moved.
    bool verifySparseLeaves = false;
    /// RIGEXEC_VERIFY_CHAIN_VERSIONS, read at Open: every run also keys each
    /// published point content version over the points' bytes and fails if
    /// the two disagree on a change.
    bool verifyChainVersions = false;
    /// What the epilogue visits instead of every step: indexed with the op
    /// graph (RrIndexEpilogue) and folded after each run (RrFoldHeldSteps).
    struct EpilogueIndex {
        /// Per solver, 1 where a Solve step publishes it.
        std::vector<char> aliveSolver;
        /// The OpChainTail, Derived and packet-writing head
        /// steps, ascending.
        std::vector<uint32_t> geometrySteps;
        /// The steps holding diagnostics or head lines now.
        RigExecHeldSteps held;
        /// RIGEXEC_VERIFY_EPILOGUE_LISTS, read at Open: every block is
        /// also swept from all steps, and a run whose blocks differ fails.
        bool verify = false;
        size_t mismatches = 0;
    } epilogue;
    /// RIGEXEC_VERIFY_PACKET_VERSIONS, read at Open: the same check for the
    /// RevisionPacket's envelope and weight-field versions.
    bool verifyPacketVersions = false;
    /// The leaves whose keys read input slots alone (provider leaves and
    /// constraint input arrays), by the slots they read:
    /// slotLeaves[slotLeafBegin[s], slotLeafBegin[s + 1]). slotKeyedLeaves
    /// lists them and otherLeaves every other leaf, each in id order. Built
    /// with the op graph; an empty slotLeafBegin re-keys every leaf per run.
    std::vector<uint32_t> slotLeafBegin;
    std::vector<RigExecValueId> slotLeaves, slotKeyedLeaves, otherLeaves;
    /// The ops whose source memo reads input slot s, ascending:
    /// slotSourceOps[slotSourceBegin[s], slotSourceBegin[s + 1]). Built with
    /// the op graph; empty rebuilds every keyed memo per run.
    std::vector<uint32_t> slotSourceBegin, slotSourceOps;
    /// RIGEXEC_VERIFY_SOURCE_KEYS, read at Open: every run rebuilds the
    /// source memos it keeps and fails if one moved.
    bool verifySourceKeys = false;

    RrStore store;

    /// Every registered read, bound in place, in family order;
    /// RrInputsBindReads fills it and the tables below.
    std::vector<RrRegisteredRead> registeredReads;
    // The registered read (an index into registeredReads) each table field
    // binds, by row and field number.
    std::vector<std::array<int32_t, RrLadderFieldCount>> ladderRead;
    std::vector<int32_t> spaceSwitchRead;
    std::vector<std::vector<int32_t>> autoClavicleRead;
    std::vector<int32_t> interpRead;
    // Per interpolator, one read per numeric dial: at most three for an
    // interpolator, any number for an ML mover.
    std::vector<std::vector<int32_t>> interpValueRead;
    // Per interpolator, an ML mover's inputs:mask read, or -1.
    std::vector<int32_t> interpMaskRead;
    // Per provider slot: its space switch's index, or -1. Built once at
    // Open so the compose pays one array lookup per slot and a rig with
    // no switch pays nothing at all. Empty when the binary carries none.
    std::vector<int32_t> spaceSwitchBySlot;
    // Exact native declaration-derived seed steps, independent of clustering.
    std::vector<std::vector<int32_t>> avarReaderSteps, chainBaseSteps,
        revisionSteps;
    std::vector<int32_t> revisionStaticStep;
    std::vector<std::array<int32_t, RrSolverFieldCount>> solverRead;
    // Per solver, a RigExecSkeleton2d's channel reads (thirteen per bone,
    // Skeleton2d.channels order) and switch selector reads
    // (Skeleton2d.selector_channels order); empty for every other solver.
    std::vector<std::vector<int32_t>> solverBone2dRead;
    std::vector<std::vector<int32_t>> solverBone2dSelectorRead;
    // Per solver, each joint group's active-member read
    // (Solver.joint_group_selectors order).
    std::vector<std::vector<int32_t>> solverJointGroupRead;
    std::vector<std::array<int32_t, RrConstraintFieldCount>> constraintRead;
    std::vector<std::array<int32_t, RrWeightFieldCount>> weightRead;

    // Joint path id -> row in the jointBinding* tables.
    std::map<uint32_t, size_t> jointBindingIndex;

    // Type-erased: each family defines its struct in its own .cpp
    // and casts. shared_ptr's deleter is captured where the type is
    // complete, so no TU needs all three definitions.
    std::shared_ptr<void> pose;
    std::shared_ptr<void> geo;
    std::shared_ptr<void> weights;
    std::shared_ptr<void> properties;

    // Test-only family mask: bit 0 pose, 1 weights, 2 geometry. All set
    // outside tests; a masked family's steps are skipped.

    // The file's compile notices, replayed ahead of the program lines on
    // the first Execute, then drained.
    std::vector<std::string> compileDiagnostics;

    // The input slots and their values this run (inputs.h).
    RrInputState inputState;

    // A path node's text, or token text an input set interned
    // (inputState.extraTokenBase and up).
    bool GetText(uint32_t id, std::string *out) const
    {
        if (id < nodeText.size()) {
            *out = nodeText[id];
            return true;
        }
        if (id < inputState.extraTokenBase) {
            return false;
        }
        const size_t k = size_t(id - inputState.extraTokenBase);
        if (k >= inputState.extraTokens.size()) {
            return false;
        }
        *out = inputState.extraTokens[k];
        return true;
    }

    std::string TextOrEmpty(uint32_t id) const
    {
        std::string out;
        GetText(id, &out);
        return out;
    }

    bool TokenEquals(uint32_t id, const char *literal) const
    {
        return TextOrEmpty(id) == literal;
    }

    // Whether text \p id spells \p text, without copying it.
    bool TextEquals(uint32_t id, std::string_view text) const
    {
        if (id < nodeText.size()) {
            return nodeText[id] == text;
        }
        if (id < inputState.extraTokenBase) {
            return false;
        }
        const size_t k = size_t(id - inputState.extraTokenBase);
        return k < inputState.extraTokens.size() &&
               inputState.extraTokens[k] == text;
    }

    // Registered read \p read, bound in place.
    const RigExecWireInput &RegisteredInput(int32_t read) const
    {
        return *registeredReads[size_t(read)].read;
    }
    // The runtime form of RigExecBakedRead: the registered read evaluated
    // over this run's slots.
    RrInputValue ReadRegistered(int32_t read) const
    {
        return RrValueFromWire(RrReadInput(this, RegisteredInput(read)));
    }
    // The read's folded constant (RigExecBakedInput::constant).
    RrInputValue RegisteredConstant(int32_t read) const
    {
        return RrValueFromWire(
            inputState.values[RegisteredInput(read).constant]);
    }

    RrInputValue ReadLadder(size_t slot, int field) const
    {
        const auto &ladder = poses->ladders[slot];
        const int channel = field <= 2                            ? field
                            : field == RrLadderParentSpace        ? 3
                            : field == RrLadderParentDefaultSpace ? 4
                            : field == RrLadderAvarDefaultSpace   ? 5
                            : field == RrLadderPosedDefaultSpace  ? 6
                                                                  : -1;
        if (channel >= 0 && size_t(channel) < ladder.spaceValues.size()) {
            const int id = ladder.spaceValues[size_t(channel)];
            if (id >= 0 && size_t(id) < store.providerValues.size()) {
                const auto &state = store.providerValues[size_t(id)];
                const auto *matrix =
                    std::get_if<std::array<double, 16>>(&state.value);
                if (state.initialized && !state.blocked && matrix) {
                    RrInputValue value;
                    value.tag = RrInputTag::Matrix4d;
                    std::memcpy(value.matrix._mtx, matrix->data(),
                                sizeof(double) * 16);
                    return value;
                }
            }
        }
        return ReadRegistered(ladderRead[slot][size_t(field)]);
    }
    RrInputValue ReadSolver(size_t solver, int field) const
    {
        return ReadRegistered(solverRead[solver][size_t(field)]);
    }
    RrInputValue ReadConstraint(size_t constraint, int field) const
    {
        return ReadRegistered(constraintRead[constraint][size_t(field)]);
    }
    RrInputValue ReadWeight(size_t object, int field) const
    {
        return ReadRegistered(weightRead[object][size_t(field)]);
    }
    RrInputValue ReadInterp(size_t interp) const
    {
        return ReadRegistered(interpRead[interp]);
    }
    RrInputValue ReadInterpValue(size_t interp, size_t axis) const
    {
        return ReadRegistered(interpValueRead[interp][axis]);
    }
    RrInputValue ReadInterpMask(size_t interp) const
    {
        return ReadRegistered(interpMaskRead[interp]);
    }
    RrInputValue ReadSpaceSwitch(size_t index) const
    {
        return ReadRegistered(spaceSwitchRead[index]);
    }
};

// The framework (closure.cpp, publish.cpp, runtime.cpp) implements the
// executor and the epilogue; each family .cpp implements its own
// prologue, steps and scratch sizing. A step body reports a bail
// through its RrStepOutput; false with `error` is a fatal that names
// the step.

// Family scratch sizing at Open.
bool RrPoseSizeScratch(RrProgram *program, std::string *error);
bool RrGeometrySizeScratch(RrProgram *program, std::string *error);
/// Test-only: whether mover \p moverPath's chain revision is range-pipelined
/// (its ranges and join run it) and whether it is its own point source.
/// False when no chain revision moves for it.
bool RrGeometryRangeRoleForTesting(const RrProgram *program,
                                   const std::string &moverPath,
                                   bool *rangeRole, bool *ownSource);
bool RrWeightSizeScratch(RrProgram *program, std::string *error);
/// Classifies the file's property chains and sizes the publish entries.
/// Runs after the reads are bound.
bool RrPropertySizeScratch(RrProgram *program, std::string *error);

/// Resolves property lookup \p lookup (OpLookupSource::Property)
/// into \p out, a value of its op input's \p type. False with the error
/// that stops the evaluation: a missing or non-finite base, a failed
/// weight field.
bool RrLookUpProperty(const RrProgram *program, const eval::OpLookup &lookup,
                      const RigExecTypeDesc &type, void *out,
                      std::string *error);
/// RigExecBakedPropertyInputLines: the unavailable-input lines of part
/// \p part (1-based) of property chain \p chain, in walk order.
void RrPropertyInputLines(const RrProgram *program, size_t chain, size_t part,
                          std::vector<std::string> *lines);
/// Stores a property op node's value in version \p version and in the
/// phased records that read it; the base's store marks its chain valid.
bool RrStorePropertyVersion(RrProgram *program, uint32_t version,
                            const void *value, std::string *error);
/// Resolves pose version lookup \p lookup (OpLookupSource::PoseVersion):
/// the frame at fin (part 0) or base (part 1) version \p lookup.object.
bool RrLookUpPoseVersion(const RrProgram *program, const eval::OpLookup &lookup,
                         const RigExecTypeDesc &type, void *out,
                         std::string *error);
/// Stores a VolumePlacement op node's placement of slot output.object.
bool RrStoreVolumePlacement(RrProgram *program,
                            const eval::OpHostOutput &output, const void *value,
                            std::string *error);
/// The provider refresh op step \p step runs, or -1 for any other step.
int64_t RrRefreshOf(const RrProgram *program, const RigExecWireStep &step);
/// The provider op op step \p step runs, or -1 for any other step.
int64_t RrProviderOpOf(const RrProgram *program, const RigExecWireStep &step);
/// Fills a ProviderInputs lookup: one typed input list of a provider op.
bool RrFillProviderInputs(const RrProgram *program,
                          const eval::OpLookup &lookup,
                          const RigExecTypeDesc &type, void *out,
                          std::string *error);
/// Stores a provider op's authority, unavailable input or result.
bool RrStoreProviderValue(RrProgram *program, const eval::OpHostOutput &output,
                          const void *value, std::string *error);
/// The provider program's producer counts, as ProviderCandidates lookups
/// and ProviderAnswer outputs number producers.
eval::spaces::ProviderProducers RrProviderProducers(const RrProgram *program);
/// The provider value producer op step \p step answers, or -1 for any other
/// step.
int64_t RrProviderAnswerOf(const RrProgram *program,
                           const RigExecWireStep &step);
/// Fills a ProviderCandidates lookup: one flag per candidate of a producer.
bool RrProviderCandidates(const RrProgram *program,
                          const eval::OpLookup &lookup,
                          const RigExecTypeDesc &type, void *out,
                          std::string *error);
/// Stores a provider value's answer: its authority, its blocked flag, then
/// the candidate whose value it publishes. An unavailable routed read
/// reports its line on step \p step.
bool RrStoreProviderAnswer(RrProgram *program, size_t step,
                           const eval::OpHostOutput &output, const void *value,
                           std::string *error);
/// Resolves a RestFrame, CommitRecordGate, ProviderFrame, ProviderParentRaw,
/// ProviderInputs or ProviderCandidates lookup.
bool RrLookUpSpace(const RrProgram *program, const eval::OpLookup &lookup,
                   const RigExecTypeDesc &type, void *out, std::string *error);
/// Stores a provider's final or base matrix, a frame record's matrix or
/// validity, a refresh's frames, a provider op's result or a provider
/// value's answer.
bool RrStoreSpace(RrProgram *program, size_t step,
                  const eval::OpHostOutput &output, const void *value,
                  std::string *error);
bool RrLookUpCompose(const RrProgram *program, const eval::OpLookup &lookup,
                     const RigExecTypeDesc &type, void *value,
                     std::string *error);
const void *RrComposeAddress(const RrProgram *program,
                             const eval::OpLookup &lookup,
                             const RigExecTypeDesc &type);
/// Stores a compose family output (eval::OpComposeOutputTarget).
/// A pose interpolator's status gives step \p step its line.
bool RrStoreCompose(RrProgram *program, size_t step,
                    const eval::OpHostOutput &output, const void *value,
                    std::string *error);
/// Resolves a CommitVersions lookup.
bool RrLookUpCommit(const RrProgram *program, const eval::OpLookup &lookup,
                    const RigExecTypeDesc &type, void *value,
                    std::string *error);
/// Stores a PoseCommit node's frames in the versions its commit writes, or
/// which of its candidates are present.
bool RrStoreCommit(RrProgram *program, const eval::OpHostOutput &output,
                   const void *value, std::string *error);
/// The failure \p error of commit \p commit's PoseCommit node, as its mover
/// reports it.
std::string RrCommitFailure(const RrProgram *program, uint32_t commit,
                            const std::string &error);
namespace eval {
struct ConstraintStepCache;
}
/// Resolves a constraint lookup (eval::OpConstraintLookupSource) through
/// the calling step's \p cache.
bool RrLookUpConstraint(RrProgram *program, eval::ConstraintStepCache &cache,
                        const eval::OpLookup &lookup,
                        const RigExecTypeDesc &type, void *value,
                        std::string *error);
/// Stores a constraint node's solved frame or measured delta from step
/// \p step, which takes its diagnostic lines.
bool RrStoreConstraint(RrProgram *program, size_t step,
                       eval::ConstraintStepCache &cache,
                       const eval::OpHostOutput &output, const void *value,
                       std::string *error);
/// The failure \p error of a node of constraint commit \p commit, as its
/// mover reports it.
std::string RrConstraintFailure(const RrProgram *program, uint32_t commit,
                                const std::string &error);
/// The solver a solver op node stores the frames of, or -1 for any other
/// step.
int64_t RrSolveOf(const RrProgram *program, const RigExecWireStep &step);
/// The derived target a Derived step or a derived op node step computes,
/// or -1.
int64_t RrDerivedOf(const RrProgram *program, const RigExecWireStep &step);
/// Resolves a SolverInput lookup.
bool RrLookUpSolver(const RrProgram *program, const eval::OpLookup &lookup,
                    const RigExecTypeDesc &type, void *value,
                    std::string *error);
/// Stores a solver node's frames as the solver's aggregate and the outputs
/// its commit reads; a 2D skeleton's planar flag gives step \p step its line.
bool RrStoreSolver(RrProgram *program, size_t step,
                   const eval::OpHostOutput &output, const void *value,
                   std::string *error);
/// The failure \p error of an op node of solver \p solver.
std::string RrSolverFailure(const RrProgram *program, uint32_t solver,
                            const std::string &error);
/// Resolves WeightArrays lookup \p lookup: input \p lookup.read of weight
/// object \p lookup.object, an array lent in place.
bool RrLookUpWeight(const RrProgram *program, const eval::OpLookup &lookup,
                    const RigExecTypeDesc &type, void *out, std::string *error);
bool RrStoreWeightPacket(RrProgram *program, const eval::OpHostOutput &output,
                         const void *value, std::string *error);
/// "diag <mover>" of revision \p part (from 1) of \p chain.
std::string RrPropertyRevisionLabel(const RrProgram *program, size_t chain,
                                    size_t part);
/// The chain and part (0 the base) version \p version belongs to.
bool RrPropertyPartOfVersion(const RrProgram *program, uint32_t version,
                             size_t *chain, size_t *part);
/// The property chain and part (1 to its revision count) op step \p step
/// runs: revision part, and for part 1 also the chain's base. False for
/// any other step.
bool RrPropertyPartOf(const RrProgram *program, const RigExecWireStep &step,
                      size_t *chain, size_t *part);
void RrPropertyBegin(RrProgram *program);
void RrPropertyPublish(RrProgram *program);
void RrPropertyPublishFinished(RrProgram *program,
                               const std::vector<char> &finished);
bool RrRunPropertyChains(RrProgram *program,
                         std::vector<std::string> *poseDiagnostics);

// Prologues, over this run's slots and RrProgram::statics.
// Seeds captured xform, delta-base, and native-source frames. Always
// completes: a refused stage-frame admission seeds only the admitted prefix.
bool RrProloguePose(RrProgram *program);
bool RrPrologueGeometry(RrProgram *program,
                        std::vector<std::string> *poseDiagnostics,
                        std::string *error);
// Hands revisions with equal retained lattice binds one shared bind, as
// RigExecBakedShareLatticeBinds does. Owner thread, while no step runs: the
// geometry prologue and after the steps join.
void RrShareLatticeBinds(RrProgram *program);

// Step bodies by family.
bool RrRunChainStep(RrProgram *program, size_t step, std::string *error);
// Whether the chain of revision \p revision sampled a base this run.
bool RrGeoRevisionChainHasBase(const RrProgram *program, size_t revision);
// Group \p g of point chain \p chain's final points; null when the chain has
// none this run.
const void *RrGeoFinalGroupPoints(const RrProgram *program, size_t chain,
                                  size_t g);
// Group \p g of version \p version of point chain \p chain (0 the base);
// null when the chain has no such version or group this run.
const void *RrGeoGroupPointsAt(const RrProgram *program, size_t chain,
                               size_t version, size_t g);
// RigExecBakedStoreChainGroup over the runtime's revision groups.
bool RrStoreChainGroup(RrProgram *program, const eval::OpHostOutput &output,
                       uint32_t g, const void *elements, size_t count,
                       std::string *error);
/// The point count of weight field \p field's revision-form target; false
/// when its chain has no points this frame.
bool RrRevisionWeightFieldCount(const RrProgram *program, size_t field,
                                size_t *count);
// Revision \p revision, whose groups an op range chain stores, as one that
// always applies: its packet valid, its status ok, its acceptance Applies.
bool RrGeoAdoptOpStored(RrProgram *program, uint32_t revision,
                        std::string *error);
// Revision \p revision's inputs:enabled, inputs:defaultWeight and whether
// its rigExec:weightBlend is radial this run.
bool RrGeoRevisionLeaf(const RrProgram *program, uint32_t revision,
                       bool *enabled, float *weight, bool *radial,
                       std::string *error);
// Revision lookup.object's input lookup.read (eval::OpRevisionRead, past
// Radial) as its assembler reads it this run; an array is lent from the
// revision's own storage or its chain's base.
bool RrGeoLookUpRevision(RrProgram *program, const eval::OpLookup &lookup,
                         const RigExecTypeDesc &type, void *value,
                         std::vector<std::string> *lines, std::string *error);
// The vertex groups the channel a BlendChannelWeight \p lookup reads reaches,
// from its revision's chunk keys.
void RrGeoLookupGroups(const RrProgram *program, const eval::OpLookup &lookup,
                       const uint32_t **groups, size_t *count);
// Revision \p revision of \p chain when its weight object is measured
// against the points entering it: its weight field's weights as its dense
// packet. False when the field holds none, \p missing when the program
// holds no such weight object.
bool RrGeoBuildCurrentPhasePacket(RrProgram *program, size_t chain,
                                  size_t revision, bool *missing);
// Revision \p revision of \p chain's weight display, published for
// revision id \p id: its valid packet resolved over the \p count points it
// weighs.
void RrGeoPublishRevisionWeights(RrProgram *program, size_t chain,
                                 size_t revision, int id, size_t count);
// Revision \p revision, which op nodes compute, enabled or not this frame:
// its status, and its weight display from the packet its op reads.
bool RrGeoStoreRevisionEnabled(RrProgram *program, uint32_t revision,
                               bool enabled, std::string *error);
// Derived target \p id's authored value this run, before its op node: false,
// leaving its result as it was, when it or its chain has none.
bool RrGeoPrepareDerived(RrProgram *program, size_t id);
// A DerivedInput lookup (eval::OpDerivedRead): the chain's published points
// or the target's widths or topology, lent in place.
bool RrGeoLookUpDerived(RrProgram *program, const eval::OpLookup &lookup,
                        const RigExecTypeDesc &type, void *value,
                        std::string *error);
// Stores derived target output.object's recomputed value and its publish
// row; an authored value of another count fails the evaluation.
bool RrGeoStoreDerived(RrProgram *program, size_t step,
                       const eval::OpHostOutput &output, const void *value,
                       std::string *error);
/// Resolves ChainVersion lookup \p lookup: the points entering revision
/// \p lookup.part of point chain \p lookup.object, lent in place or from
/// \p gather, the lookup's own buffer.
bool RrLookUpChainVersion(const RrProgram *program,
                          const eval::OpLookup &lookup,
                          std::vector<RrVec3f> *gather,
                          const RigExecTypeDesc &type, void *out,
                          std::string *error);
/// Resolves WeightFieldInputs lookup \p lookup: input \p lookup.read of
/// weight object \p lookup.part as weight field \p lookup.object reads it.
bool RrLookUpWeightField(const RrProgram *program, const eval::OpLookup &lookup,
                         const RigExecTypeDesc &type, void *out,
                         std::string *error);
bool RrStoreWeightField(RrProgram *program, const eval::OpHostOutput &output,
                        const void *value, std::string *error);
void RrSkipChainStep(RrProgram *program, size_t step);
/// The prologue of op step \p step (a head, or the tail of a chain with no
/// revision): the chain-inputs body of each chain whose ChainBase it
/// writes, run (\p skip false) or skipped.
bool RrRunOpChainPrologue(RrProgram *program, size_t step, bool skip,
                          std::string *error);

// Executor and epilogue (framework). The closure dirties what the inputs
// set since the last run reach; RrStore::animatedTouched stands for a
// change of time.
bool RrRunSteps(RrProgram *program, bool force, std::string *error);
/// Builds RrProgram::epilogue from the steps and their output as they
/// stand, keeping `verify` and `mismatches`.
void RrIndexEpilogue(RrProgram *program);
/// Notes the output of every op the last run ran; after the executor,
/// failed run or not.
void RrFoldHeldSteps(RrProgram *program);
bool RrPublishPose(RrProgram *program,
                   std::vector<std::string> *poseDiagnostics,
                   std::string *error);
void RrPublishGeometry(RrProgram *program,
                       std::vector<std::string> *poseDiagnostics);

// Bit-identical ports of the point-frame kernels every family reads:
// FrameFromMatrix, PointsToMatrix, MatrixToPoints, FrameRotation,
// ElementOutSpace, ExtractElementFrame, RoundTrip.

RrPointFrame RrFrameFromMatrix(const RrMat4r &m);
bool RrPointsToMatrix(const std::array<RrVec3r, 4> &restPoints,
                      const std::array<RrVec3r, 4> &posePoints,
                      RrMat4r *matrix);
bool RrPointsToMatrix(const std::array<RrVec3r, 4> &restPoints,
                      const RrPointFrame &frame, RrMat4r *matrix);
RrPointFrame RrMatrixToPoints(const std::array<RrVec3r, 4> &restPoints,
                              const RrMat4r &matrix);
RrMat4r RrElementOutSpace(const RrPointFrameArray *source, size_t index);
RrPointFrame RrExtractElementFrame(const RrPointFrameArray *source,
                                   size_t index);

} // namespace rigExec

#endif // RIGEXEC_RUNTIME_STORE_H
