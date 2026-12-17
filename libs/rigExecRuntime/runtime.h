// rigExecRuntime: .rigexec playback.
// Opens a baked .rigexec file (one FlatBuffer, rigExecBinary/format.h),
// replays its cluster DAG over the inputs the caller sets, and publishes
// joint matrices and deformed points -- no USD headers, no USD library. The
// opened program is private to the library (store.h); the math is
// runtimeMath.h (a bit-identical Gf mirror); the step bodies are ports of
// the baked program's, one family per .cpp.
// Fidelity rule: for the same input values, floating-point results must be
// bit-identical to the baked path with those values authored. rigExecPose
// --verify-binary gates every family on dynamic==baked==binary over the
// shipped examples.
// Threading: Execute is serial over clusters unless the consumer
// hands it a dispatcher (SetTaskDispatch), which then runs the clusters the
// DAG allows in parallel (the OpenUSD side passes a WorkDispatcher, Godot
// its WorkerThreadPool). A classicLinear or dualQuaternion skin of at least
// 4,096 points then splits at a grain of 512: the skin's task drains the
// ranges itself and hands the dispatcher helper tasks that claim from the
// same atomic counter. It never waits on the dispatcher, only on ranges
// already claimed, and the helpers join with Execute's wait. Successful
// points match the serial loop, including NaN payloads.
// The reader holds no locks: one reader per thread, or external
// synchronization.
#ifndef RIGEXEC_RUNTIME_H
#define RIGEXEC_RUNTIME_H

#include "rigExec/api/hostInputs.h"
#include "rigExec/api/registry.h"
#include "rigExecMath/realMath.h"
#include "rigExecMath/runtimeMath.h"
#include "rigExecRuntime/values.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rigExec {

// The opened program and its working state (store.h).
struct RrProgram;

// A joint-matrix output: the joint's path (as baked) plus its final
// asset-space matrix, row-major.
struct RigExecRuntimeJointMatrix {
    std::string path;
    RrMat4r matrix;
};

// What a change to one input alone can move, at most (GetInputReach).
struct RigExecRuntimeInputReach {
    // GetPoints paths.
    std::vector<std::string> points;
    // GetMatrixPrimvars paths.
    std::vector<std::string> matrixPrimvars;
    // GetProviderFinalFrame slots.
    std::vector<uint32_t> frameSlots;
};

// One provider's current Base/Final SSA frames and stable path metadata.
struct RigExecRuntimeProviderFrames {
    std::string path;
    uint8_t kind = 0;
    // Exact publication membership: Other=0, Joint=1, Control=2, Both=3.
    uint8_t publicationRole = 0;
    uint32_t baseVersion = 0, finalVersion = 0;
    RrPointFrame base, final;
};

struct RigExecRuntimeSolverFrames {
    std::string path;
    uint32_t aggregate = 0;
    std::vector<RrPointFrame> frames;
};

// Immutable view of an array Execute published. Copying the view copies the
// pointer, not the elements. size, empty, operator[], data, begin and end
// read the elements. Vector() is the underlying vector, for a memcmp or an
// address a caller already holds as const vector*. Share() keeps this
// snapshot alive after the next Execute. operator== is vector equality:
// a NaN compares unequal and +0 equals -0. Bit-exact checks memcmp data().
// usdRig_godot reads these from GetPoints and GetWeightFields. Keep the
// RigExecRuntimePoints or RigExecRuntimeWeightField (or Share()) for the
// frame being drawn and read Vector() there. Assigning Vector() into a
// std::vector is the owned copy, when a host still wants one. Do not
// memcpy this object. See docs/specs/runtime-execute-buffers.md.
template <class T> class RigExecSharedArray {
public:
    RigExecSharedArray() : _data(Empty())
    {
    }
    explicit RigExecSharedArray(std::shared_ptr<const std::vector<T>> data)
        : _data(data ? std::move(data) : Empty())
    {
    }

    size_t size() const
    {
        return _data->size();
    }
    bool empty() const
    {
        return _data->empty();
    }
    const T &operator[](size_t index) const
    {
        return (*_data)[index];
    }
    const T *data() const
    {
        return _data->data();
    }
    const T *begin() const
    {
        return data();
    }
    const T *end() const
    {
        return data() + size();
    }
    const std::vector<T> &Vector() const
    {
        return *_data;
    }
    std::shared_ptr<const std::vector<T>> Share() const
    {
        return _data;
    }
    // Drops this view's retainer and returns it. Execute does this when it
    // replaces a frame the caller did not keep, so the storage can be reused.
    std::shared_ptr<const std::vector<T>> Release()
    {
        std::shared_ptr<const std::vector<T>> out = std::move(_data);
        _data = Empty();
        return out;
    }

    bool operator==(const RigExecSharedArray &other) const
    {
        return *_data == *other._data;
    }
    bool operator!=(const RigExecSharedArray &other) const
    {
        return !(*this == other);
    }

private:
    static std::shared_ptr<const std::vector<T>> Empty();

    std::shared_ptr<const std::vector<T>> _data;
};

// The one empty vector every empty view of element type T shares. Namespace
// scope, initialized at load: no function-local static guard on a worker.
template <class T>
inline const std::shared_ptr<const std::vector<T>> RigExecSharedArrayEmpty =
    std::make_shared<const std::vector<T>>();

template <class T>
inline std::shared_ptr<const std::vector<T>>
RigExecSharedArray<T>::Empty()
{
    return RigExecSharedArrayEmpty<T>;
}

// A deformed-points output: the moved property's path plus its points.
// points shares the buffer the chain published.
struct RigExecRuntimePoints {
    std::string path;
    RigExecSharedArray<RrVec3f> points;
};

// A matrix-primvar output: the `<prim>.primvars:<name>` property a surface
// projector publishes plus its value, row-major.
struct RigExecRuntimeMatrixPrimvar {
    std::string path;
    RrMat4d matrix;
};

// A scalar-primvar output: a property chain's float or double
// `<prim>.primvars:<name>` result, which playback publishes as a constant
// float primvar on its prim, or a `<prim>.rigExec:visible` result, which it
// publishes as the prim's visibility (zero hides it).
struct RigExecRuntimeScalarPrimvar {
    std::string path;
    float value = 0.0f;
};

// A weight-frame output: the volume weight's path plus its placement.
struct RigExecRuntimeWeightFrame {
    std::string path;
    RrMat4r matrix;
};

// A resolved weight-field output: the weight object's path, its target
// path, and the resolved per-element weights. weights shares the buffer
// the revision published.
struct RigExecRuntimeWeightField {
    std::string path;
    std::string target;
    RigExecSharedArray<float> weights;
};

// A constraint-driven transform output: the provider prim's path plus the
// revised asset-space matrix and the asset-space base it revised. Both or
// neither, like the baked pose's providerXforms/providerBaseXforms pair:
// the imaging chain turns the pair into a world-space delta.
struct RigExecRuntimeProviderXform {
    std::string path;
    RrMat4r matrix;
    RrMat4r base;
};

// A property chain's published value: the target's or a phased consumer's
// attribute path plus the value.
struct RigExecRuntimePropertyValue {
    std::string path;
    RrPropertyValue value;
};

// An op node output the file publishes by name (File.op_graph): its value
// as the last Execute computed it, of registered type `type` (an index into
// RigExecRegistry), or null before the first Execute and after one that
// failed. The pointer stays valid until the next Execute.
struct RigExecRuntimeOpOutput {
    std::string name;
    uint32_t type = kRigExecInvalidIndex;
    const void *value = nullptr;
};

// The generation's actual kernel invocations in the shared executor.
struct RigExecRuntimeCounters {
    uint64_t executedOpCount = 0;
};

// Plays a .rigexec file: a static graph whose inputs are the attributes the
// rig reads. Open decodes the file, and the inputs start at their
// bake-time defaults; each input set takes effect as an authored value at
// the next Execute; Execute runs the serialized common producer graph over the inputs; the
// getters publish its outputs. A fresh reader executes its defaults, which
// reproduce the rig at the bake time. Any failure returns false with a
// reason; the reader keeps its last good state.
class RigExecRuntimeReader : public RigExecHostInputs {
public:
    ~RigExecRuntimeReader() override;

    RigExecRuntimeReader(const RigExecRuntimeReader &) = delete;
    RigExecRuntimeReader &operator=(const RigExecRuntimeReader &) = delete;

    // Opens a .rigexec image. False with the reason on a file
    // RigExecFormatOpen refuses (another format, a malformed buffer, or a
    // rule of the format broken, the step graph's among them), or on
    // tables whose cross-references do not close (versions, input reads,
    // cone sizes).
    static std::unique_ptr<RigExecRuntimeReader>
    Open(const uint8_t *bytes, size_t size, std::string *error);

    // A file with op nodes runs them through the op registry,
    // which holds the type and op libraries the host built in. This Open
    // registers \p opLibraries when the process has no registry yet;
    // otherwise each of them must already be registered. Without a
    // registry, Open refuses a file with op nodes.
    static std::unique_ptr<RigExecRuntimeReader>
    Open(const uint8_t *bytes, size_t size,
         const RigExecRegistryInit &opLibraries, std::string *error);

    // The op node outputs the file publishes, in file order.
    size_t GetOpOutputCount() const;
    // Output \p index; false past the count.
    bool GetOpOutput(size_t index, RigExecRuntimeOpOutput *out) const;
    // The index of the output published as \p name.
    bool FindOpOutput(const std::string &name, size_t *index) const;

    // The inputs: every attribute a read of the rig walks, sorted by path.
    size_t GetInputCount() const;
    // Input \p index's name, type, animation flag and bake-time default
    // (an array input's element count); an empty info past the count.
    const RigExecRuntimeInputInfo &GetInputInfo(size_t index) const;
    // The index of the input at attribute path \p name.
    bool FindInput(const std::string &name, size_t *index) const;
    // Input \p index's value: its default, or the value last set; a
    // Double zero past the count.
    const RrInputValue &GetInputValue(size_t index) const;
    // The authored value of attribute \p name becomes \p value: Execute
    // then evaluates as the rig would with that value authored. On a
    // property chain's target it is the chain's base, which the chain's
    // movers revise; on an attribute connected upstream it takes effect
    // only where the connection walk falls back to it. False with the
    // reason, and nothing changes, for an unknown name, a value of another
    // type (a Double sets a Float input through static_cast<float>), a
    // non-finite component, or a Token id that names no text.
    // A plugin mover applies the payload its bake assembled, so an input
    // it reads does not reach that mover's output.
    bool SetInput(const std::string &name, const RrInputValue &value,
                  std::string *error);
    // A Double input, or a Float input through static_cast<float>.
    bool SetInput(const std::string &name, double value, std::string *error);
    // A Token input: text the file holds sets its id; other text is
    // interned on the reader (GetTokenText resolves it).
    bool SetInputToken(const std::string &name, const std::string &text,
                       std::string *error);
    // SetInput by index.
    bool SetInputAt(size_t index, const RrInputValue &value,
                    std::string *error);
    // The stage's own value of input \p index at a sampled time, for a
    // stage sampler: SetInputAt, except that a non-finite component is
    // taken as the stage holds it (a bake-time default can hold one too);
    // the steps that read it report it as the evaluators do.
    bool SetSampledInputAt(size_t index, const RrInputValue &value,
                           std::string *error);
    // Array inputs (an int[], float[], double[], float2[] or float3[]
    // attribute). The authored value of array attribute \p name becomes a
    // copy of \p value's elements, which every read of it then takes, the
    // Default-time ones included. It keeps the default's element count
    // (GetInputInfo's defaultCount). False with the reason, and nothing
    // changes, for an unknown name, a scalar input, another element type,
    // elements without data, or another count. A scalar's SetInput refuses
    // an array input.
    bool SetInputArray(const std::string &name,
                       const RigExecRuntimeArray &value, std::string *error);
    // SetInputArray by index.
    bool SetInputArrayAt(size_t index, const RigExecRuntimeArray &value,
                         std::string *error);
    // The stage's own value of array input \p index at a sampled time, of
    // any count: the reads at the evaluation time take it, the Default-time
    // ones keep theirs, and each reader judges the count as the evaluators
    // judge the stage's. Topology (a skin's joint indices, a mesh's face
    // counts and indices, a curve's order and knots, a sparse blend shape's
    // offsets and point indices) is fixed for the reader: a set of another
    // count than the default's is refused with the reason.
    bool SetSampledInputArrayAt(size_t index, const RigExecRuntimeArray &value,
                                std::string *error);
    // Array input \p index's elements: its default, or the value last set.
    // The view stays valid until the next set or reset of that input; a
    // default view points into the reader's own storage. False past the
    // count or for a scalar input.
    bool GetInputArrayAt(size_t index, RigExecRuntimeArray *out) const;
    // Input \p name holds no value, as an attribute whose typed read fails
    // (a blocked sample, or Default on an attribute keyed alone): every
    // read falls back as it does over such an attribute. False with the
    // reason for an unknown name or an array input, which ResetInput
    // restores.
    bool ClearInput(const std::string &name, std::string *error);
    // ClearInput by index.
    bool ClearInputAt(size_t index, std::string *error);
    // Input \p name returns to its bake-time default (an array input's
    // set, authored or sampled, ends).
    bool ResetInput(const std::string &name, std::string *error);
    void ResetInputs();
    // Says time moved: the next Execute recomputes what a time change
    // recomputes even where no Animated input took a new value. A stage
    // sampler calls it on every change of time.
    void TouchAnimatedInputs();
    RigExecTicks GetBakeTime() const;
    std::string GetRigPath() const;
    // The text of Token value \p token: a token the file holds, or text
    // SetInputToken interned; empty for an unknown id.
    std::string GetTokenText(uint32_t token) const;

    // Host inputs (rigExec/api/hostInputs.h): the listed inputs, at their
    // GetInputInfo index, then the file's other inputs a stage source feeds
    // (sampled arrays, tokens and provider values). A set is the stage's
    // value at the sampled time (SetSampledInputAt for a scalar, a sample of
    // any count for a sampled array); an array input no stage sample feeds
    // takes an authored set (SetInputArrayAt). The values hold at the bake
    // time until a push; CommitHostInputs with the time moved is
    // TouchAnimatedInputs.
    size_t GetHostInputCount() const override;
    const RigExecHostInputInfo &GetHostInputInfo(size_t input) const override;
    bool FindHostInput(std::string_view name, size_t *input) const override;
    bool GetHostInputsTime(RigExecTicks *time) const override;
    bool SetHostInput(size_t input, const RigExecHostValue &value,
                      std::string *error) override;
    bool ClearHostInput(size_t input, bool blocked,
                        std::string *error) override;
    bool ResetHostInput(size_t input, std::string *error) override;
    void CommitHostInputs(bool timeMoved) override;

    // Replays the cluster DAG over the inputs. False naming the first
    // failing step; until the next Execute that succeeds, every output
    // getter answers nothing and GetDiagnostics holds this run's failure.
    bool Execute(std::string *error);
    // False after an Execute that failed, until one succeeds.
    bool IsValid() const
    {
        return !_failed;
    }

    // Windowed operations (secondary motion, cloth) solve from the inputs
    // they captured at earlier ticks as well as the current one
    // (docs/concepts/secondary-motion.md). The reader keeps those ticks:
    // a game loop calls PushHistory after each Execute that advanced a
    // frame; a stage sampler that jumps in time calls ClearHistory and
    // ExecuteHistory at each of the GetHistoryDepth frames before the new
    // one, oldest first, with that frame's inputs set. Fed the same
    // frames, the reader matches the USD evaluators bit for bit. A drag
    // is an Execute with no push: the history stays the frames before.
    //
    // How many windowed operations the file holds (0 for most rigs).
    size_t GetWindowedOperationCount() const;
    // How many earlier ticks a complete history reaches back.
    size_t GetHistoryDepth() const;
    // The last Execute's captures become the newest history tick.
    void PushHistory();
    // Runs a history tick at the inputs as set now: only the windowed
    // operations and what they depend on, publishing nothing; its captures
    // become the newest history tick. False naming the failing step.
    bool ExecuteHistory(std::string *error);
    // Forgets every history tick: the next Execute starts from rest.
    void ClearHistory();
    /// Runs Execute's ready clusters through \p dispatch and joins with
    /// \p wait -- RigExecOpCallbacks' shape; both or neither, empty restores
    /// serial. A successful run's results, diagnostics and counts are
    /// bit-identical to serial; the run trace lists the same steps in
    /// completion order. A failing run reports the failure of the op first
    /// in canonical order. Execute returns only after \p wait does. The
    /// reader still takes no lock; the caller owns the pool. Ignored for a
    /// program whose Open found state that is not per op (serial then).
    void SetTaskDispatch(std::function<void(std::function<void()>)> dispatch,
                         std::function<void()> wait);

    // Test-only family mask (bit 0 pose, 1 weights, 2 geometry, all set
    // by default). A masked family's steps are skipped.

    // Test-only: the label error text names step \p step by, as the baked
    // program spells it; the step's number past the steps.
    std::string GetStepLabelForTesting(size_t step) const;

    // Test-only: how many clusters the last Execute's closure ran; the
    // source steps run outside it.
    size_t GetClosedClusterCountForTesting() const;

    // Test-only: how many leaves keyed from input slots alone (provider
    // leaves, constraint input arrays) the last Execute re-keyed; a run
    // after no input write re-keys none.
    size_t GetSlotLeafKeysForTesting() const;
    // Test-only: how many slot-keyed leaves read input \p slot.
    size_t GetSlotLeafCountForTesting(size_t slot) const;

    // Test-only: how many source memos of steps that read inputs the last
    // Execute built; a run after no input write builds none.
    size_t GetSourceKeysBuiltForTesting() const;

    // Test-only: whether the skin and matrix kernels take the SIMD path,
    // as RIGEXEC_ENABLE_SIMD said when this reader opened.
    bool GetSimdEnabledForTesting() const;

    // Test-only: whether mover \p moverPath's chain revision is
    // range-pipelined, as Open read it from the file, and whether it is its
    // own point source. False when no chain revision moves for it.
    bool GetRangeRoleForTesting(const std::string &moverPath, bool *rangeRole,
                                bool *ownSource) const;

    // Test-only: whether the last Execute ran step \p step: a source step
    // always; ordinary steps report exact closure selection. Heads report
    // actual current trace membership. False past the steps and before the
    // first Execute; ordinary selection remains independent of test masks.
    bool GetStepRanForTesting(size_t step) const;

    // Test-only: the steps the last Execute ran, by index, in completion
    // order (a serial run's body order): the source steps, then the
    // closure's. A step a test mask skips is not listed; empty before the
    // first Execute.
    std::vector<int32_t> GetLastRunTraceForTesting() const;

    // Test-only: the geometry prologue alone, which samples the inputs as
    // set now and publishes nothing, as a run stopped between its prologue
    // and its leaf publication would. False naming the failure.
    bool SampleGeometryForTesting(std::string *error);

    // Test-only: the providers whose rest (\p ladder false) or default-space
    // ladder (\p ladder true) the last Execute's compose steps found moved,
    // by path, in slot order. A solver refreshes its rest description from
    // the moved rests it measures.
    std::vector<std::string> GetComposeMovesForTesting(bool ladder) const;

    // The property chains' published values (chain targets and phased
    // consumers) as the last Execute computed them, in path order.
    std::vector<RigExecRuntimePropertyValue> GetPropertyValues() const;

    // Every IK/FK match's values as the last Execute computed them, in path
    // order. A match that could not compute this run is not listed.
    std::vector<RigExecRuntimeIkFkMatch> GetIkFkMatches() const;

    // Every space switch's match as the last Execute computed it, in path
    // order. A switch that could not compute this run is not listed.
    std::vector<RigExecRuntimeSpaceMatch> GetSpaceMatches() const;

    // Final asset-space skinning deltas (rest -> posed), in path order.
    const std::vector<RigExecRuntimeJointMatrix> &GetJointMatrices() const
    {
        return _jointMatrices;
    }

    // GetJointMatrices preserves the skinning delta (rest -> posed) API.
    // Skeleton consumers need the asset-space rest and posed frames. The
    // rest frames are the live ones: an input that recomposes the ladder
    // moves them.
    std::vector<RigExecRuntimeJointMatrix> GetJointRestMatrices() const;
    std::vector<RigExecRuntimeJointMatrix> GetJointPoseMatrices() const;

    // Deformed points per moved property, in path order. The arrays share
    // the buffers this Execute published. A copy of the returned vector
    // keeps those bytes after the next Execute.
    const std::vector<RigExecRuntimePoints> &GetPoints() const
    {
        return _points;
    }

    // Matrix primvars a surface projector published, in path order.
    const std::vector<RigExecRuntimeMatrixPrimvar> &GetMatrixPrimvars() const
    {
        return _matrixPrimvars;
    }

    // The file's compiled scalar primvars (File.scalar_primvar_chains, the
    // evaluator's GetScalarPrimvarTargets) as the last Execute computed
    // them, in path order; a double result as a float. A chain that did not
    // publish this run is not listed.
    std::vector<RigExecRuntimeScalarPrimvar> GetScalarPrimvars() const;

    // Volume weight placements, in path order.
    const std::vector<RigExecRuntimeWeightFrame> &GetWeightFrames() const
    {
        return _weightFrames;
    }

    // Resolved weight fields, in path order. The arrays share the buffers
    // this Execute published.
    const std::vector<RigExecRuntimeWeightField> &GetWeightFields() const
    {
        return _weightFields;
    }

    // Constraint-driven provider transforms, in path order.
    const std::vector<RigExecRuntimeProviderXform> &GetProviderXforms() const
    {
        return _providerXforms;
    }

    // The generation's diagnostics, in publication order.
    const std::vector<std::string> &GetDiagnostics() const
    {
        return _diagnostics;
    }

    RigExecRuntimeCounters GetCounters() const
    {
        return _counters;
    }

    // Family outputs for the parity tests: the SSA version pools, the
    // rest -> pose matrices, and the weight packets.
    const std::vector<RrPointFrame> &GetFinFrames() const;
    const std::vector<RrPointFrame> &GetBaseFrames() const;
    std::vector<RigExecRuntimeProviderFrames>
    GetProviderFramePublications() const;
    // One slot of that list without building it: the publication role and
    // the final frame it reports. Slots are fixed per file; false when
    // \p slot is out of range.
    // What a change to input \p index alone can move, whatever its value:
    // the published points, matrix primvars and provider frames of every
    // step the input can reach. A host can redraw only these, and
    // GetAlwaysReach's, when just this input changes. False past the
    // inputs, or before the first Execute.
    bool GetInputReach(size_t index, RigExecRuntimeInputReach *reach) const;
    // The same for the steps that run on every Execute whatever changed:
    // what may move on any run.
    bool GetAlwaysReach(RigExecRuntimeInputReach *reach) const;
    bool GetProviderFinalFrame(size_t slot, uint8_t *publicationRole,
                               RrPointFrame *final) const;
    // Empty when solver guides were disabled in the captured export context.
    std::vector<RigExecRuntimeSolverFrames> GetSolverFramePublications() const;
    const std::vector<RrMat4r> &GetFinalMatrices() const;
    const std::vector<RrMat4r> &GetBaseMatrices() const;
    const std::vector<RrWeightPacket> &GetWeightPackets() const;

private:
    // Non-aggregate: brace-initialisation cannot build it, so only a member
    // can pass one to the tagged constructor.
    struct _OpenTag {
        explicit _OpenTag(int)
        {
        }
    };

public:
    // Open() is the only caller. The tag is the gate; the constructor stays
    // public so std::make_unique can reach it.
    explicit RigExecRuntimeReader(_OpenTag);

private:
    friend class RigExecRuntimeStageArrayInputs;
    RigExecRuntimeReader();
    // GetInputReach, or GetAlwaysReach for index size_t(-1).
    bool _Reach(size_t index, RigExecRuntimeInputReach *reach) const;

    // The host inputs, built at the first host call: each one's info and
    // the file input slot it sets.
    struct _HostInputs {
        std::vector<RigExecHostInputInfo> infos;
        std::vector<size_t> slots;
    };
    const _HostInputs &_GetHostInputs() const;
    mutable std::unique_ptr<_HostInputs> _hostInputs;
    RigExecHostInputInfo _noHostInput;

    std::unique_ptr<RrProgram> _program;

    // History ticks run on a second program opened from the same bytes,
    // never on this one, so a run here sees only what changed against the
    // last run here -- as the USD evaluators' history leaves their live
    // program. Each tick copies the inputs as set here and this reader's
    // history into it, and its captures come back as the newest tick. The
    // bytes are kept only for a file with windowed operations; the program
    // opens at the first ExecuteHistory.
    std::shared_ptr<const std::vector<uint8_t>> _historyBytes;
    std::unique_ptr<RigExecRuntimeReader> _history;
    bool _RunHistoryTick(std::string *error);
    bool _Execute(std::string *error);
    void _Invalidate(const std::string &error);
    void _ServedProviderFrames(size_t slot, uint8_t role, RrPointFrame *base,
                               RrPointFrame *final) const;

    // What the input getters answer past the count: a Double +0.0, every
    // other member zero.
    RigExecRuntimeInputInfo _noInput;
    RrInputValue _noValue;

    std::vector<RigExecRuntimeJointMatrix> _jointMatrices;
    std::vector<RigExecRuntimePoints> _points;
    std::vector<RigExecRuntimeMatrixPrimvar> _matrixPrimvars;
    std::vector<RigExecRuntimeWeightFrame> _weightFrames;
    std::vector<RigExecRuntimeWeightField> _weightFields;
    std::vector<RigExecRuntimeProviderXform> _providerXforms;
    struct PublicationOrder {
        std::vector<uint32_t> keys, nextKeys;
        std::vector<size_t> positions;
    };
    PublicationOrder _jointOrder, _pointOrder, _matrixOrder, _weightFrameOrder,
        _weightOrder, _providerOrder;
    std::vector<std::string> _diagnostics;
    RigExecRuntimeCounters _counters;
    bool _failed = false;
};

} // namespace rigExec

#endif // RIGEXEC_RUNTIME_H
