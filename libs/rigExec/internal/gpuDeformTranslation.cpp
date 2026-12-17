#include "rigExec/internal/gpuDeformTranslation.h"
#include "rigExecMath/blendRangeKernel.h"

#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/gfDualQuat.h"
#include "rigExecMath/geometryKernels.h"
#include "rigExecMath/gpuDeltaMushBuild.h"
#include "rigExecMath/real.h"
#include "rigExecMath/realConvert.h"
#include "rigExecSchema/schemaNames.h"

#include "pxr/base/gf/math.h"
#include "pxr/base/tf/getenv.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

namespace rigExec {

namespace {

std::atomic<uint64_t> _layoutSerial{0};

bool
_Fail(std::string *why, const char *text)
{
    if (why)
        *why = text;
    return false;
}

void
_PutAffine(const GfMatrix4d &m, float *out)
{
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = float(m[r][c]);
}

void
_PutDualQuat(const RigExecScaledDualQuat &q, float *out)
{
    const GfQuatd &real = q.rigid.real;
    const GfQuatd &dual = q.rigid.dual;
    out[0] = float(real.GetReal());
    out[1] = float(real.GetImaginary()[0]);
    out[2] = float(real.GetImaginary()[1]);
    out[3] = float(real.GetImaginary()[2]);
    out[4] = float(dual.GetReal());
    out[5] = float(dual.GetImaginary()[0]);
    out[6] = float(dual.GetImaginary()[1]);
    out[7] = float(dual.GetImaginary()[2]);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[8 + r * 3 + c] = float(q.stretch[r][c]);
    out[17] = q.isRigid ? 1.0f : 0.0f;
}

/// The blend sum's per-sample scales (RigExecSumBlendChannels' lo/hi pick
/// and lerp, and its structural checks). False where that sum fails.
bool
_BlendScales(const std::vector<RigExecBlendChannel> &channels,
             size_t pointCount, float *scales)
{
    size_t id = 0;
    for (const RigExecBlendChannel &channel : channels) {
        if (channel.samples.empty()) {
            return false;
        }
        for (size_t k = 0; k < channel.samples.size(); ++k) {
            const RigExecBlendSampleData &sample = channel.samples[k];
            const bool shapeOk = sample.layout && sample.layout->valid &&
                                 sample.layout->pointCount == pointCount &&
                                 sample.PointCount() == 0;
            if (!std::isfinite(sample.activation) || sample.activation <= 0 ||
                !shapeOk ||
                (k > 0 &&
                 sample.activation == channel.samples[k - 1].activation)) {
                return false;
            }
            scales[id + k] = 0.0f;
        }
        const float w =
            std::min(std::max(RigExecBlendInputWeight(channel.weight), 0.0f),
                     channel.samples.back().activation);
        if (w != 0.0f) {
            size_t hi = 0;
            while (hi < channel.samples.size() &&
                   channel.samples[hi].activation < w) {
                ++hi;
            }
            if (hi >= channel.samples.size())
                hi = channel.samples.size() - 1;
            const float aHi = channel.samples[hi].activation;
            const float aLo =
                hi > 0 ? channel.samples[hi - 1].activation : 0.0f;
            const float t = aHi > aLo ? (w - aLo) / (aHi - aLo) : 1.0f;
            if (hi > 0)
                scales[id + hi - 1] = 1.0f - t;
            scales[id + hi] = t;
        }
        id += channel.samples.size();
    }
    return true;
}

// The frame floats of a sphere weight, after its enable flag.
void
_PutSphere(const RigExecGpuSphereWeight &s, float *out)
{
    for (int k = 0; k < 3; ++k) {
        out[k] = float(s.centre[k]);
        out[3 + k] = float(s.centre[k] - double(out[k]));
        for (int c = 0; c < 3; ++c)
            out[6 + 3 * k + c] = float(s.toSphere[k][c]);
        out[15 + k] = s.positive[k];
        out[18 + k] = s.negative[k];
    }
    const float span = s.falloffMax - s.falloffMin;
    out[21] = s.falloffMin;
    out[22] = std::abs(span) <= std::numeric_limits<float>::min() ? 0.0f : span;
    out[23] = s.invert;
    out[24] = s.strength;
}

size_t
_SampleCount(const std::vector<RigExecBlendChannel> &channels)
{
    size_t n = 0;
    for (const RigExecBlendChannel &c : channels)
        n += c.samples.size();
    return n;
}

} // namespace

/// What one op's layout entry was built from. Equal keys build equal
/// entries, so a frame whose keys all hold reuses the layout.
struct RigExecGpuDeformTranslation::_Key {
    RigExecRevisionOp op = RigExecRevisionOp::Matrix;
    RigExecGpuOpKind kind = RigExecGpuOpKind::Matrix;
    RigExecWeightPacket weights;
    int weightsObject = -1;
    uint64_t weightsRevision = 0;
    /// The static half of the entry was buildable: a packet whose envelope,
    /// layout or basis the CPU kernel refuses fails every frame alike.
    bool staticOk = true;
    // Skin.
    std::vector<int> skinIndices;
    std::vector<float> skinWeights;
    uint64_t skinRevision = 0;
    int elementSize = 0;
    size_t influenceCount = 0;
    bool fromBase = false;
    // Blend.
    std::vector<std::shared_ptr<const RigExecBlendSampleLayout>> layouts;
    std::vector<size_t> channelSizes;
    // Wire.
    VtArray<GfVec2f> bindCoords;
    std::vector<double> knots;
    int order = 0;
    size_t controlCount = 0;
    double dropoff = 0.0;
    // The sphere weight measured before the revision, and whether the
    // revision blends by a measured one.
    bool measures = false;
    bool measured = false;
    std::vector<float> falloff;
    /// The revision's program entry, behind that of the weight it measures.
    size_t entry = 0;
    // Delta mush: everything its rest data and its tables are built from.
    // `kind` says nothing for it; it is the passes after the program. Its
    // displacement is each frame's, and so is the weight of an envelope
    // that is one weight everywhere, which `weights` then holds at 1.
    std::vector<GfVec3f> mushRest;
    std::vector<int> mushCounts, mushIndices;
    int mushIterations = 0;
    float mushStep = 0.0f, mushDistanceWeight = 0.0f;
    bool mushPinBorders = false;
    RigExecDeltaMushSettings mushSettings;

    bool MushHolds(int iterations, float step, float distanceWeight,
                   bool pinBorders, const RigExecDeltaMushSettings &settings,
                   const std::vector<GfVec3f> &rest,
                   const std::vector<int> &counts,
                   const std::vector<int> &indices) const
    {
        return mushIterations == iterations &&
               std::memcmp(&mushStep, &step, sizeof(float)) == 0 &&
               std::memcmp(&mushDistanceWeight, &distanceWeight,
                           sizeof(float)) == 0 &&
               mushPinBorders == pinBorders && mushSettings == settings &&
               mushRest == rest && mushCounts == counts &&
               mushIndices == indices;
    }
    bool MushHolds(const RigExecMoverParameters &p) const
    {
        return MushHolds(p.mushIterations, p.mushStep, p.mushDistanceWeight,
                         p.mushPinBorders, p.mushSettings, p.restPoints,
                         p.topologyCounts, p.topologyIndices);
    }

    bool MeasureHolds(const RigExecGpuRevisionInput &in) const
    {
        const RigExecGpuSphereWeight *s = in.measures;
        return measured == in.measured && measures == (s != nullptr) &&
               (!s || (falloff.size() == s->falloffCount &&
                       std::equal(falloff.begin(), falloff.end(), s->falloff)));
    }

    bool operator==(const _Key &o) const
    {
        return op == o.op && kind == o.kind && weights == o.weights &&
               measures == o.measures && measured == o.measured &&
               falloff == o.falloff && skinIndices == o.skinIndices &&
               skinWeights == o.skinWeights && elementSize == o.elementSize &&
               influenceCount == o.influenceCount && fromBase == o.fromBase &&
               layouts == o.layouts && channelSizes == o.channelSizes &&
               bindCoords == o.bindCoords && knots == o.knots &&
               order == o.order && controlCount == o.controlCount &&
               std::memcmp(&dropoff, &o.dropoff, sizeof(double)) == 0 &&
               MushHolds(o.mushIterations, o.mushStep, o.mushDistanceWeight,
                         o.mushPinBorders, o.mushSettings, o.mushRest,
                         o.mushCounts, o.mushIndices);
    }
};

namespace {

// Whether \p envelope is one weight everywhere, a frame float of a delta
// mush's passes and no table of theirs.
bool
_IsOneWeight(const RigExecWeightPacket &envelope)
{
    return envelope.valid &&
           envelope.representation == rigExec::SchemaValueText::constant &&
           envelope.values.empty() && envelope.indices.empty() &&
           envelope.defaultWeight >= 0.0f && envelope.defaultWeight <= 1.0f;
}

} // namespace

bool
RigExecGpuDeformSupports(RigExecRevisionOp op, const RigExecMoverParameters &p,
                         const std::vector<RigExecBlendChannel> *channels,
                         std::string *why)
{
    switch (op) {
    case RigExecRevisionOp::Matrix:
        return true;
    case RigExecRevisionOp::Skin:
        if (p.skinningMethod != "classicLinear" &&
            p.skinningMethod != "dualQuaternion") {
            return _Fail(why, "skin method");
        }
        return true;
    case RigExecRevisionOp::BlendShape:
        if (p.blendSurfaceFrame)
            return _Fail(why, "surface-frame blend");
        if (!channels)
            return _Fail(why, "blend channels not captured");
        for (const RigExecBlendChannel &c : *channels)
            for (const RigExecBlendSampleData &s : c.samples)
                if (!s.layout)
                    return _Fail(why, "dense blend sample");
        return true;
    case RigExecRevisionOp::Wire:
        return true;
    case RigExecRevisionOp::DeltaMush:
        // A map the kernel refuses is the CPU op's to report.
        if (!deltaMushDetail::ComputationMapValid(p.mushComputationToTarget))
            return _Fail(why, "delta mush computation map");
        if (!p.mushSettings.onlySmooth &&
            p.mushSettings.frameTransport ==
                RigExecDeltaMushFrameTransport::Corner)
            return _Fail(why, "corner frame transport");
        if (!p.mushSettings.onlySmooth && p.mushSettings.Constrains() &&
            p.mushSettings.frameTransport ==
                RigExecDeltaMushFrameTransport::Vertex)
            return _Fail(why, "constrained vertex frame transport");
        if (p.mushIterations > kRigExecGpuDeltaMushMaxIterations)
            return _Fail(why, "delta mush iteration count");
        // What the kernel refuses is the CPU op's to report.
        if (!std::isfinite(p.mushDisplacement) ||
            (p.mushSettings.smoothing == RigExecDeltaMushSmoothing::Rest &&
             (p.mushDisplacement < 0.0f || p.mushDisplacement > 1.0f)))
            return _Fail(why, "delta mush displacement");
        return true;
    default:
        return _Fail(why, "op has no GPU program entry");
    }
}

RigExecGpuDeformMode
RigExecGpuDeformModeFromEnv()
{
    const std::string mode = TfGetenv("RIGEXEC_GPU_DEFORM");
    if (mode == "readback" || mode == "gpu")
        return RigExecGpuDeformMode::Readback;
    if (mode == "shader")
        return RigExecGpuDeformMode::Shader;
    return RigExecGpuDeformMode::Off;
}

namespace {
std::atomic<RigExecGpuDeformRunner> _runner{nullptr};
std::atomic<RigExecGpuDeformMushProbe> _mushProbe{nullptr};
} // namespace

void
RigExecSetGpuDeformRunner(RigExecGpuDeformRunner runner)
{
    _runner.store(runner);
}

RigExecGpuDeformRunner
RigExecGetGpuDeformRunner()
{
    return _runner.load();
}

void
RigExecSetGpuDeformMushProbe(RigExecGpuDeformMushProbe probe)
{
    _mushProbe.store(probe);
}

bool
RigExecGpuDeformRunsMush(std::string *why)
{
    const RigExecGpuDeformMushProbe probe = _mushProbe.load();
    return !probe || probe(why);
}

namespace {
// Constant-initialized: no guard stands between a key and these.
std::atomic<uint64_t> _deviceKeys{0};
std::atomic<RigExecGpuDeviceReleaser> _releaser{nullptr};
} // namespace

void
RigExecSetGpuDeviceReleaser(RigExecGpuDeviceReleaser releaser)
{
    _releaser.store(releaser, std::memory_order_release);
}

RigExecGpuDeviceKey::RigExecGpuDeviceKey()
    : _key(_deviceKeys.fetch_add(1, std::memory_order_relaxed) + 1)
{
}

RigExecGpuDeviceKey::RigExecGpuDeviceKey(const RigExecGpuDeviceKey &)
    : RigExecGpuDeviceKey()
{
}

RigExecGpuDeviceKey::RigExecGpuDeviceKey(RigExecGpuDeviceKey &&other) noexcept
    : _key(other._key), _used(other._used.load(std::memory_order_relaxed))
{
    // The moved-from object keeps a key of its own, never one in use.
    other._key = _deviceKeys.fetch_add(1, std::memory_order_relaxed) + 1;
    other._used.store(false, std::memory_order_relaxed);
}

RigExecGpuDeviceKey &
RigExecGpuDeviceKey::operator=(const RigExecGpuDeviceKey &other)
{
    if (this != &other) {
        _Release();
        _key = _deviceKeys.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    return *this;
}

RigExecGpuDeviceKey &
RigExecGpuDeviceKey::operator=(RigExecGpuDeviceKey &&other) noexcept
{
    if (this != &other) {
        _Release();
        _key = other._key;
        _used.store(other._used.load(std::memory_order_relaxed),
                    std::memory_order_relaxed);
        other._key = _deviceKeys.fetch_add(1, std::memory_order_relaxed) + 1;
        other._used.store(false, std::memory_order_relaxed);
    }
    return *this;
}

RigExecGpuDeviceKey::~RigExecGpuDeviceKey()
{
    _Release();
}

uint64_t
RigExecGpuDeviceKey::Use() const
{
    if (!_used.load(std::memory_order_relaxed))
        _used.store(true, std::memory_order_relaxed);
    return _key;
}

void
RigExecGpuDeviceKey::_Release() noexcept
{
    if (!_used.load(std::memory_order_relaxed))
        return;
    _used.store(false, std::memory_order_relaxed);
    if (const RigExecGpuDeviceReleaser release =
            _releaser.load(std::memory_order_acquire))
        release(_key);
}

bool
RigExecBlendChannelsAreUsable(const std::vector<RigExecBlendChannel> &channels,
                              size_t pointCount)
{
    std::vector<float> scales(_SampleCount(channels));
    return _BlendScales(channels, pointCount, scales.data());
}

std::vector<int32_t>
RigExecGpuDeformExtentSample(const RigExecGpuDeformLayout &layout,
                             const GfVec3f *base, size_t count)
{
    std::vector<int32_t> sample;
    if (!base || count != layout.pointCount || !count)
        return sample;
    // A small mesh is measured whole: its few points cost less than a
    // sample that misses the one a cluster pushed out.
    if (count <= 4096) {
        sample.resize(count);
        for (size_t i = 0; i < count; ++i)
            sample[i] = int32_t(i);
        return sample;
    }
    // The region of each point: its heaviest influence in the last skin op.
    std::vector<int32_t> region(count, 0);
    int32_t regions = 1;
    for (size_t o = layout.OpCount(); o-- > 0;) {
        const int32_t *op = layout.ops.data() + o * RigExecGpuOpStride;
        const RigExecGpuOpKind kind =
            RigExecGpuOpKind(op[RigExecGpuOpKindField]);
        if (kind != RigExecGpuOpKind::SkinLinear &&
            kind != RigExecGpuOpKind::SkinDualQuat)
            continue;
        const int32_t a = op[RigExecGpuOpAField], b = op[RigExecGpuOpBField];
        const int32_t k = op[RigExecGpuOpCField];
        if (k < 1)
            break;
        regions = op[RigExecGpuOpDField] + 1;
        for (size_t i = 0; i < count; ++i) {
            float best = -1.0f;
            for (int32_t slot = 0; slot < k; ++slot) {
                const float w =
                    layout.staticF[size_t(b) + i * size_t(k) + size_t(slot)];
                if (w > best) {
                    best = w;
                    region[i] = 1 + layout.staticI[size_t(a) + i * size_t(k) +
                                                   size_t(slot)];
                }
            }
        }
        break;
    }
    // Six extremes per region.
    std::vector<int32_t> extreme(size_t(regions) * 6, -1);
    for (size_t i = 0; i < count; ++i) {
        const int32_t r = region[i] >= 0 && region[i] < regions ? region[i] : 0;
        for (int axis = 0; axis < 3; ++axis) {
            int32_t &lo = extreme[size_t(r) * 6 + size_t(axis) * 2];
            int32_t &hi = extreme[size_t(r) * 6 + size_t(axis) * 2 + 1];
            if (lo < 0 || base[i][axis] < base[size_t(lo)][axis])
                lo = int32_t(i);
            if (hi < 0 || base[i][axis] > base[size_t(hi)][axis])
                hi = int32_t(i);
        }
    }
    for (const int32_t index : extreme)
        if (index >= 0)
            sample.push_back(index);
    for (size_t i = 0; i < count; i += 64)
        sample.push_back(int32_t(i));
    std::sort(sample.begin(), sample.end());
    sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
    return sample;
}

bool
RigExecGpuDeformSampleBounds(const RigExecGpuDeformFrame &frame,
                             const GfVec3f *base,
                             const std::vector<int32_t> &sample, size_t begin,
                             size_t end, GfVec3f *min, GfVec3f *max)
{
    if (!frame.layout || !base || !min || !max)
        return false;
    end = std::min(end, sample.size());
    for (size_t k = begin; k < end; ++k) {
        const int32_t index = sample[k];
        float xyz[3] = {base[index][0], base[index][1], base[index][2]};
        if (!RigExecRunGpuDeformPoint(frame, size_t(index), xyz))
            return false;
        for (int axis = 0; axis < 3; ++axis) {
            (*min)[axis] = std::min((*min)[axis], xyz[axis]);
            (*max)[axis] = std::max((*max)[axis], xyz[axis]);
        }
    }
    return true;
}

void
RigExecGpuDeformPadExtent(GfVec3f *min, GfVec3f *max)
{
    const float pad = 0.02f * (*max - *min).GetLength();
    *min -= GfVec3f(pad);
    *max += GfVec3f(pad);
}

RigExecGpuDeformTranslation::RigExecGpuDeformTranslation() = default;
RigExecGpuDeformTranslation::~RigExecGpuDeformTranslation() = default;
RigExecGpuDeformTranslation::RigExecGpuDeformTranslation(
    const RigExecGpuDeformTranslation &) = default;
RigExecGpuDeformTranslation &RigExecGpuDeformTranslation::operator=(
    const RigExecGpuDeformTranslation &) = default;

bool
RigExecGpuDeformTranslation::Translate(
    const std::vector<RigExecGpuRevisionInput> &revisions, size_t pointCount,
    RigExecGpuDeformFrame *frame, std::string *why)
{
    if (!frame)
        return false;
    // A delta mush is the passes that follow the program, so only the
    // chain's last revision can be one.
    for (size_t r = 0; r + 1 < revisions.size(); ++r)
        if (revisions[r].op == RigExecRevisionOp::DeltaMush)
            return _Fail(why, "delta mush before the chain's end");
    for (const RigExecGpuRevisionInput &in : revisions)
        if (in.measured && in.op != RigExecRevisionOp::Matrix)
            return _Fail(why, "a measured weight on no matrix");
    // The steady state: every stored key still holds, compared in place
    // so a frame copies no packet.
    bool holds = _layout && pointCount == _pointCount &&
                 _keys.size() == revisions.size();
    for (size_t r = 0; holds && r < revisions.size(); ++r) {
        const RigExecGpuRevisionInput &in = revisions[r];
        if (!in.parameters ||
            !RigExecGpuDeformSupports(in.op, *in.parameters, in.channels, why))
            return false;
        holds = _KeyHolds(_keys[r], in);
    }
    if (holds) {
        if (!_mushOk)
            return _Fail(why, "delta mush rest data");
        _FillFrame(revisions, frame);
        return true;
    }
    // Keys first: a changed key anywhere rebuilds the whole layout, since
    // every later op's offsets move with it.
    std::vector<_Key> keys(revisions.size());
    size_t entries = 0;
    for (size_t r = 0; r < revisions.size(); ++r) {
        const RigExecGpuRevisionInput &in = revisions[r];
        if (!in.parameters)
            return _Fail(why, "revision without a packet");
        const RigExecMoverParameters &p = *in.parameters;
        if (!RigExecGpuDeformSupports(in.op, p, in.channels, why))
            return false;
        _Key &key = keys[r];
        key.op = in.op;
        key.weights = p.weights;
        if (in.op == RigExecRevisionOp::DeltaMush && _IsOneWeight(p.weights))
            key.weights.defaultWeight = 1.0f;
        key.weightsObject = in.weightsObject;
        key.weightsRevision = in.weightsRevision;
        key.measured = in.measured;
        if (const RigExecGpuSphereWeight *s = in.measures) {
            key.measures = true;
            key.falloff.assign(s->falloff, s->falloff + s->falloffCount);
            ++entries;
        }
        key.entry = entries;
        if (in.op != RigExecRevisionOp::DeltaMush)
            ++entries;
        switch (in.op) {
        case RigExecRevisionOp::Matrix:
            key.kind = p.radialWeight ? RigExecGpuOpKind::MatrixRadial
                                      : RigExecGpuOpKind::Matrix;
            break;
        case RigExecRevisionOp::Skin:
            key.kind = p.skinningMethod == "dualQuaternion"
                           ? RigExecGpuOpKind::SkinDualQuat
                           : RigExecGpuOpKind::SkinLinear;
            key.skinIndices = p.skinIndices;
            key.skinWeights = p.skinWeights;
            key.skinRevision = in.skinRevision;
            key.elementSize = p.skinElementSize;
            key.influenceCount = p.skinTransforms.size();
            key.fromBase = in.fromBase;
            break;
        case RigExecRevisionOp::BlendShape:
            key.kind = RigExecGpuOpKind::Blend;
            for (const RigExecBlendChannel &c : *in.channels) {
                key.channelSizes.push_back(c.samples.size());
                for (const RigExecBlendSampleData &s : c.samples)
                    key.layouts.push_back(s.layout);
            }
            break;
        case RigExecRevisionOp::Wire:
            key.kind = RigExecGpuOpKind::Wire;
            key.bindCoords = p.wireBindCoords;
            key.knots = p.curveKnots;
            key.order = p.curveOrder;
            key.controlCount = p.restPoints.size();
            key.dropoff = p.dropoffDistance;
            break;
        case RigExecRevisionOp::DeltaMush:
            key.mushRest = p.restPoints;
            key.mushCounts = p.topologyCounts;
            key.mushIndices = p.topologyIndices;
            key.mushIterations = p.mushIterations;
            key.mushStep = p.mushStep;
            key.mushDistanceWeight = p.mushDistanceWeight;
            key.mushPinBorders = p.mushPinBorders;
            key.mushSettings = p.mushSettings;
            break;
        default:
            return _Fail(why, "op has no GPU program entry");
        }
    }

    if (!_layout || pointCount != _pointCount || keys != _keys) {
        auto layout = std::make_shared<RigExecGpuDeformLayout>();
        layout->pointCount = uint32_t(pointCount);
        const bool mushes = !revisions.empty() &&
                            revisions.back().op == RigExecRevisionOp::DeltaMush;
        layout->ops.assign(entries * RigExecGpuOpStride, 0);
        uint32_t frameFloats = 0;
        bool mushOk = true;
        if (mushes) {
            // The rest half the CPU kernel would build, in the op's own
            // types, and the passes over it.
            const RigExecMoverParameters &p = *revisions.back().parameters;
            const _Key &key = keys.back();
            std::vector<RrVec3f> rest(key.mushRest.size());
            for (size_t i = 0; i < rest.size(); ++i)
                rest[i] = RrVec3f(key.mushRest[i][0], key.mushRest[i][1],
                                  key.mushRest[i][2]);
            std::vector<float> envelope;
            RigExecDeltaMushRest restData;
            RigExecGpuDeltaMushLayout mush;
            mushOk =
                rest.size() == pointCount &&
                (_IsOneWeight(p.weights) ||
                 p.weights.ResolveAll(pointCount, &envelope)) &&
                RigExecBuildDeltaMushRestData<RrVec3f, RrVec3r>(
                    rest, key.mushCounts, key.mushIndices, key.mushIterations,
                    RigExecToReal(key.mushStep), key.mushPinBorders,
                    RigExecToReal(key.mushDistanceWeight), key.mushSettings,
                    &restData) &&
                RigExecBuildGpuDeltaMushLayout(
                    restData, envelope.empty() ? nullptr : envelope.data(),
                    &mush);
            if (mushOk)
                layout->mush =
                    std::make_shared<const RigExecGpuDeltaMushLayout>(
                        std::move(mush));
        }
        for (size_t r = 0; r < revisions.size(); ++r) {
            const RigExecGpuRevisionInput &in = revisions[r];
            const RigExecMoverParameters &p = *in.parameters;
            _Key &key = keys[r];
            int32_t *op = layout->ops.data() + key.entry * RigExecGpuOpStride;
            if (key.measures) {
                int32_t *measure = op - RigExecGpuOpStride;
                measure[RigExecGpuOpKindField] =
                    int32_t(RigExecGpuOpKind::SphereWeight);
                measure[RigExecGpuOpEnvelopeField] = -1;
                measure[RigExecGpuOpFrameField] = int32_t(frameFloats);
                measure[RigExecGpuOpAField] = int32_t(layout->staticF.size());
                measure[RigExecGpuOpCField] = int32_t(key.falloff.size());
                layout->staticF.insert(layout->staticF.end(),
                                       key.falloff.begin(), key.falloff.end());
                frameFloats += 1 + RigExecGpuSphereFloats;
            }
            if (key.op == RigExecRevisionOp::DeltaMush)
                continue;
            op[RigExecGpuOpKindField] = int32_t(key.kind);
            op[RigExecGpuOpFrameField] = int32_t(frameFloats);
            // The envelope, resolved once: -1 at constant full strength.
            std::vector<float> envelope;
            op[RigExecGpuOpEnvelopeField] =
                key.measured ? kRigExecGpuMeasuredEnvelope : -1;
            if (!key.measured && !RigExecEnvelopeIsFullStrength(p.weights)) {
                if (p.weights.ResolveAll(pointCount, &envelope)) {
                    op[RigExecGpuOpEnvelopeField] =
                        int32_t(layout->staticF.size());
                    layout->staticF.insert(layout->staticF.end(),
                                           envelope.begin(), envelope.end());
                } else {
                    key.staticOk = false;
                }
            }
            uint32_t blockFloats = 1;
            switch (key.kind) {
            case RigExecGpuOpKind::Matrix:
                blockFloats += RigExecGpuAffineFloats;
                break;
            case RigExecGpuOpKind::MatrixRadial:
                blockFloats += RigExecGpuRadialFloats;
                break;
            case RigExecGpuOpKind::SkinLinear:
            case RigExecGpuOpKind::SkinDualQuat: {
                const std::vector<int> &indices = key.skinIndices;
                const std::vector<float> &weights = key.skinWeights;
                const int k = key.elementSize;
                const bool usable = k >= 1 &&
                                    indices.size() == pointCount * size_t(k) &&
                                    weights.size() == indices.size() &&
                                    RigExecSkinLayoutIsUsable(p, pointCount);
                if (!usable)
                    key.staticOk = false;
                op[RigExecGpuOpAField] = int32_t(layout->staticI.size());
                op[RigExecGpuOpBField] = int32_t(layout->staticF.size());
                op[RigExecGpuOpCField] = usable ? k : 0;
                op[RigExecGpuOpDField] = int32_t(key.influenceCount);
                op[RigExecGpuOpFromBaseField] = key.fromBase;
                if (usable) {
                    layout->staticI.insert(layout->staticI.end(),
                                           indices.begin(), indices.end());
                    layout->staticF.insert(layout->staticF.end(),
                                           weights.begin(), weights.end());
                }
                const int per = key.kind == RigExecGpuOpKind::SkinLinear
                                    ? RigExecGpuAffineFloats
                                    : RigExecGpuDualQuatFloats;
                // The dual quaternion block ends with the identity entry
                // the weight complement blends against.
                blockFloats +=
                    uint32_t(per) *
                    uint32_t(key.influenceCount +
                             (key.kind == RigExecGpuOpKind::SkinDualQuat));
                break;
            }
            case RigExecGpuOpKind::Blend: {
                // Per point, the entries of every sample in channel order,
                // samples in activation order: the order the CPU sum adds
                // them in at that point.
                std::vector<int32_t> counts(pointCount + 1, 0);
                for (const auto &layoutPtr : key.layouts) {
                    const RigExecBlendSampleLayout &sl = *layoutPtr;
                    if (sl.indices.empty()) {
                        for (size_t i = 0; i < pointCount; ++i)
                            ++counts[i + 1];
                    } else {
                        for (int idx : sl.indices)
                            if (idx >= 0 && size_t(idx) < pointCount)
                                ++counts[size_t(idx) + 1];
                    }
                }
                for (size_t i = 0; i < pointCount; ++i)
                    counts[i + 1] += counts[i];
                const int32_t entries = counts[pointCount];
                const int32_t rows = int32_t(layout->staticI.size());
                const int32_t ids = rows + int32_t(pointCount) + 1;
                const int32_t offs = int32_t(layout->staticF.size());
                // Row starts are absolute entry indices into the id table.
                layout->staticI.resize(size_t(ids) + size_t(entries));
                layout->staticF.resize(size_t(offs) + 3 * size_t(entries));
                for (size_t i = 0; i <= pointCount; ++i)
                    layout->staticI[size_t(rows) + i] = ids + counts[i];
                std::vector<int32_t> fill(counts.begin(), counts.end() - 1);
                const auto put = [&](size_t point, int32_t sample,
                                     const GfVec3f &offset) {
                    const int32_t e = fill[point]++;
                    layout->staticI[size_t(ids + e)] = sample;
                    float *o = layout->staticF.data() + offs + 3 * e;
                    o[0] = offset[0];
                    o[1] = offset[1];
                    o[2] = offset[2];
                };
                int32_t sample = 0;
                for (const auto &layoutPtr : key.layouts) {
                    const RigExecBlendSampleLayout &sl = *layoutPtr;
                    if (sl.indices.empty()) {
                        for (size_t i = 0;
                             i < pointCount && i < sl.offsets.size(); ++i)
                            put(i, sample, sl.offsets[i]);
                    } else {
                        for (size_t k = 0; k < sl.indices.size(); ++k) {
                            const int idx = sl.indices[k];
                            if (idx >= 0 && size_t(idx) < pointCount)
                                put(size_t(idx), sample, sl.offsets[k]);
                        }
                    }
                    ++sample;
                }
                // The entry stores ids relative to the id table's start, so
                // the kernel reads staticI[b + e] with e absolute.
                op[RigExecGpuOpAField] = rows;
                op[RigExecGpuOpBField] = 0;
                op[RigExecGpuOpCField] = offs - ids * 3;
                blockFloats += uint32_t(key.layouts.size());
                break;
            }
            case RigExecGpuOpKind::Wire: {
                // The weighted points: every point at full strength or a
                // dense field, the field's non-zero points otherwise.
                // A sparse bind table is parallel to the field's indices.
                std::vector<int> indices;
                if (key.bindCoords.size() != pointCount &&
                    key.bindCoords.size() == p.weights.indices.size()) {
                    indices = p.weights.indices;
                } else {
                    indices.reserve(pointCount);
                    for (size_t i = 0; i < pointCount; ++i)
                        if (envelope.empty() || envelope[i] > 0.0f)
                            indices.push_back(int(i));
                }
                RigExecWireBasis basis;
                std::vector<RigExecReal> knotScratch;
                const bool built =
                    key.staticOk &&
                    RigExecBuildWireBasis(
                        RigExecAsRr(key.bindCoords.cdata()),
                        key.bindCoords.size(), pointCount, indices, key.order,
                        RigExecVectorAs(key.knots, &knotScratch),
                        key.controlCount, RigExecToReal(key.dropoff), &basis);
                if (!built)
                    key.staticOk = false;
                std::vector<int32_t> counts(pointCount + 1, 0);
                if (built) {
                    for (const auto &column : basis.byControlPoint)
                        for (const auto &[k, coeff] : column)
                            ++counts[size_t(indices[k]) + 1];
                }
                for (size_t i = 0; i < pointCount; ++i)
                    counts[i + 1] += counts[i];
                const int32_t entries = counts[pointCount];
                const int32_t rows = int32_t(layout->staticI.size());
                const int32_t ids = rows + int32_t(pointCount) + 1;
                const int32_t coeffs = int32_t(layout->staticF.size());
                layout->staticI.resize(size_t(ids) + size_t(entries));
                layout->staticF.resize(size_t(coeffs) + size_t(entries));
                for (size_t i = 0; i <= pointCount; ++i)
                    layout->staticI[size_t(rows) + i] = ids + counts[i];
                std::vector<int32_t> fill(counts.begin(), counts.end() - 1);
                // Control points ascending per point: the order the basis
                // applies them in.
                for (size_t j = 0; built && j < basis.byControlPoint.size();
                     ++j) {
                    for (const auto &[k, coeff] : basis.byControlPoint[j]) {
                        const size_t point = size_t(indices[k]);
                        const int32_t e = fill[point]++;
                        layout->staticI[size_t(ids + e)] = int32_t(j);
                        layout->staticF[size_t(coeffs + e)] = coeff;
                    }
                }
                op[RigExecGpuOpAField] = rows;
                op[RigExecGpuOpBField] = 0;
                op[RigExecGpuOpCField] = coeffs - ids;
                blockFloats += 3 * uint32_t(key.controlCount);
                break;
            }
            case RigExecGpuOpKind::SphereWeight:
                break;
            }
            frameFloats += blockFloats;
        }
        if (mushes) {
            layout->mushFrame = int32_t(frameFloats);
            frameFloats += kRigExecGpuDeformMushFloats;
        }
        layout->frameFloats = frameFloats;
        layout->serial = ++_layoutSerial;
        _layout = std::move(layout);
        _keys = std::move(keys);
        _pointCount = pointCount;
        _mushOk = mushOk;
        ++_layoutBuilds;
    }

    // Kept with its keys, so the frames that follow refuse without
    // building the rest data again.
    if (!_mushOk)
        return _Fail(why, "delta mush rest data");
    _FillFrame(revisions, frame);
    return true;
}

int
RigExecGpuDeformTranslation::MeasureEntry(size_t r) const
{
    return r < _keys.size() && _keys[r].measures ? int(_keys[r].entry) - 1 : -1;
}

bool
RigExecGpuDeformTranslation::_KeyHolds(_Key &key,
                                       const RigExecGpuRevisionInput &in)
{
    const RigExecMoverParameters &p = *in.parameters;
    if (!key.MeasureHolds(in))
        return false;
    const bool samePacket = in.weightsObject >= 0 &&
                            key.weightsObject == in.weightsObject &&
                            key.weightsRevision == in.weightsRevision;
    if (in.op == RigExecRevisionOp::DeltaMush && _IsOneWeight(p.weights))
        return key.op == in.op && _IsOneWeight(key.weights) &&
               key.weights.rangePolicy == p.weights.rangePolicy &&
               key.MushHolds(p);
    if (key.op != in.op || !(samePacket || key.weights == p.weights))
        return false;
    switch (in.op) {
    case RigExecRevisionOp::Matrix:
        return key.kind == (p.radialWeight ? RigExecGpuOpKind::MatrixRadial
                                           : RigExecGpuOpKind::Matrix);
    case RigExecRevisionOp::Skin:
        if (key.kind != (p.skinningMethod == "dualQuaternion"
                             ? RigExecGpuOpKind::SkinDualQuat
                             : RigExecGpuOpKind::SkinLinear) ||
            key.influenceCount != p.skinTransforms.size() ||
            key.fromBase != in.fromBase) {
            return false;
        }
        if (key.elementSize != p.skinElementSize)
            return false;
        if (in.skinRevision != 0 && key.skinRevision == in.skinRevision)
            return true;
        if (key.skinIndices != p.skinIndices ||
            key.skinWeights != p.skinWeights)
            return false;
        key.skinRevision = in.skinRevision;
        return true;
    case RigExecRevisionOp::BlendShape: {
        if (key.channelSizes.size() != in.channels->size())
            return false;
        size_t s = 0;
        for (size_t c = 0; c < in.channels->size(); ++c) {
            const RigExecBlendChannel &channel = (*in.channels)[c];
            if (key.channelSizes[c] != channel.samples.size())
                return false;
            for (const RigExecBlendSampleData &sample : channel.samples)
                if (s >= key.layouts.size() ||
                    key.layouts[s++] != sample.layout)
                    return false;
        }
        return s == key.layouts.size();
    }
    case RigExecRevisionOp::Wire:
        return key.bindCoords == p.wireBindCoords &&
               key.knots == p.curveKnots && key.order == p.curveOrder &&
               key.controlCount == p.restPoints.size() &&
               std::memcmp(&key.dropoff, &p.dropoffDistance, sizeof(double)) ==
                   0;
    case RigExecRevisionOp::DeltaMush:
        return key.MushHolds(p);
    default:
        return false;
    }
}

void
RigExecGpuDeformTranslation::_FillFrame(
    const std::vector<RigExecGpuRevisionInput> &revisions,
    RigExecGpuDeformFrame *frame) const
{
    // The frame: what moves.
    const RigExecGpuDeformLayout &L = *_layout;
    frame->layout = _layout;
    frame->frame.assign(L.frameFloats, 0.0f);
    for (size_t r = 0; r < revisions.size(); ++r) {
        const RigExecGpuRevisionInput &in = revisions[r];
        // A disabled member leaves its block zero, which is off: the frame of
        // a chain switched off then stands still, and the device is not run.
        if (!in.applies)
            continue;
        const RigExecMoverParameters &p = *in.parameters;
        const _Key &key = _keys[r];
        if (key.op == RigExecRevisionOp::DeltaMush) {
            float *mush = frame->frame.data() + L.mushFrame;
            mush[0] = in.applies ? 1.0f : 0.0f;
            mush[1] = p.mushDisplacement;
            mush[2] = _IsOneWeight(p.weights) ? p.weights.defaultWeight : 1.0f;
            if (!(p.mushComputationToTarget == GfMatrix4d(1))) {
                // deltaMushDetail::ApplyInComputationSpace's two affines.
                GfMatrix4d affine = p.mushComputationToTarget;
                affine.SetColumn(3, GfVec4d(0, 0, 0, 1));
                GfMatrix4d targetToComputation = affine.GetInverse();
                targetToComputation.SetColumn(3, GfVec4d(0, 0, 0, 1));
                mush[3] = 1.0f;
                _PutAffine(targetToComputation, mush + 4);
                _PutAffine(affine, mush + 4 + RigExecGpuAffineFloats);
            }
            continue;
        }
        const int32_t *op = L.ops.data() + key.entry * RigExecGpuOpStride;
        float *block = frame->frame.data() + op[RigExecGpuOpFrameField];
        bool applies = key.staticOk;
        switch (key.kind) {
        case RigExecGpuOpKind::Matrix:
            _PutAffine(p.transform, block + 1);
            break;
        case RigExecGpuOpKind::MatrixRadial: {
            _PutAffine(p.transform, block + 1);
            const RigExecPartialDecomposition d =
                RigExecDecomposePartialTransform(RigExecToRr(p.transform));
            float *r = block + 1 + RigExecGpuAffineFloats;
            for (int k = 0; k < 3; ++k) {
                r[k] = float(d.scale[k]);
                r[3 + k] = float(d.axis[k]);
                r[7 + k] = float(d.translation[k]);
                r[11 + k] = float(d.pivot[k]);
            }
            r[6] = float(GfDegreesToRadians(d.angle));
            r[10] = float(d.along);
            r[14] = d.smallAngle ? 1.0f : 0.0f;
            break;
        }
        case RigExecGpuOpKind::SkinLinear: {
            const std::vector<GfMatrix4d> &table =
                in.parameters->skinTransforms;
            if (table.size() != key.influenceCount) {
                applies = false;
                break;
            }
            for (size_t t = 0; t < table.size(); ++t)
                _PutAffine(table[t], block + 1 + t * RigExecGpuAffineFloats);
            break;
        }
        case RigExecGpuOpKind::SkinDualQuat: {
            const std::vector<GfMatrix4d> &table =
                in.parameters->skinTransforms;
            if (table.size() != key.influenceCount) {
                applies = false;
                break;
            }
            for (size_t t = 0; t < table.size(); ++t)
                _PutDualQuat(RigExecScaledDualQuatFromMatrix(table[t]),
                             block + 1 + t * RigExecGpuDualQuatFloats);
            _PutDualQuat(RigExecScaledDualQuat(),
                         block + 1 + table.size() * RigExecGpuDualQuatFloats);
            break;
        }
        case RigExecGpuOpKind::Blend:
            if (_SampleCount(*in.channels) != key.layouts.size() ||
                !_BlendScales(*in.channels, L.pointCount, block + 1)) {
                applies = false;
            }
            break;
        case RigExecGpuOpKind::Wire:
            if (p.restPoints.size() != key.controlCount ||
                p.auxPoints.size() != key.controlCount) {
                applies = false;
                break;
            }
            for (size_t j = 0; j < key.controlCount; ++j) {
                const GfVec3f delta = p.auxPoints[j] - p.restPoints[j];
                block[1 + 3 * j] = delta[0];
                block[2 + 3 * j] = delta[1];
                block[3 + 3 * j] = delta[2];
            }
            break;
        case RigExecGpuOpKind::SphereWeight:
            break;
        }
        block[0] = applies ? 1.0f : 0.0f;
    }
    for (size_t r = 0; r < revisions.size(); ++r) {
        const int entry = MeasureEntry(r);
        if (entry < 0 || !revisions[r].measures->applies)
            continue;
        const int32_t *op = L.ops.data() + size_t(entry) * RigExecGpuOpStride;
        float *block = frame->frame.data() + op[RigExecGpuOpFrameField];
        block[0] = 1.0f;
        _PutSphere(*revisions[r].measures, block + 1);
    }
}

} // namespace rigExec
