// Translates one point chain's revision packets to a RigExecGpuDeformFrame:
// the per-vertex program a GPU kernel runs in place of the chain's CPU
// kernels (rigExecMath/gpuDeformProgram.h).
//
// The packets are the ones the op graph assembled for the CPU kernels; the
// translation adds no reads of its own. What a compiled rig fixes is translated once
// into a shared layout and reused while every op's static key holds; each
// frame then copies only matrices, palettes, sample scales and control-point
// deltas. A delta mush that ends the chain is translated to the passes that
// follow the program (rigExecMath/gpuDeltaMushProgram.h), whose displacement,
// constant envelope and computation space are frame floats.
#ifndef RIGEXEC_GPU_DEFORM_TRANSLATION_H
#define RIGEXEC_GPU_DEFORM_TRANSLATION_H

#include "rigExec/internal/moverGraphTypes.h"
#include "rigExec/api/types.h"
#include "rigExecMath/gpuDeformProgram.h"

#include "pxr/base/gf/matrix3d.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/vec3d.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/vt/array.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rigExec {

struct RigExecMoverParameters;

/// A sphere weight the program measures on the points that reach it, under
/// the clamp range policy. Its falloff samples are layout, the rest moves
/// with the frame.
struct RigExecGpuSphereWeight {
    /// False when no revision it feeds applies this run.
    bool applies = true;
    /// The sphere's centre, and the row-vector map from there to its axes.
    GfVec3d centre{0.0};
    GfMatrix3d toSphere{1.0};
    GfVec3f positive{1.0f}, negative{1.0f};
    float falloffMin = 0.0f, falloffMax = 1.0f;
    float invert = 0.0f, strength = 1.0f;
    const float *falloff = nullptr;
    size_t falloffCount = 0;
};

/// One revision of a chain, as the translation reads it.
struct RigExecGpuRevisionInput {
    RigExecRevisionOp op = RigExecRevisionOp::Matrix;
    const RigExecMoverParameters *parameters = nullptr;
    /// Blend: the channels unsummed. Null for every other op.
    const std::vector<RigExecBlendChannel> *channels = nullptr;
    /// The status and influence checks passed: the revision applies this
    /// run. False passes its points through, as the fuse does.
    bool applies = true;
    /// A skin of the points that entered the chain, blended by its envelope
    /// into the points that reach it (a layered skin's useBaseInput).
    bool fromBase = false;
    /// The shared weight packet the parameters carry, by object and op
    /// value revision: equal pairs hold equal packets, so the steady state
    /// skips comparing the weights by value. -1 when not known.
    int weightsObject = -1;
    uint64_t weightsRevision = 0;
    /// Which influence lists a skin's parameters carry: equal values other
    /// than 0 hold equal lists, so the steady state compares neither.
    uint64_t skinRevision = 0;
    /// A sphere weight measured on the points entering this revision, for
    /// the revisions from here on that are `measured`, or null.
    const RigExecGpuSphereWeight *measures = nullptr;
    /// A matrix blended by the last weight measured, not by its packet's.
    bool measured = false;
};

/// Whether \p op with packet \p p has a GPU program op at all, or is a
/// delta mush the device's passes run: one whose frames are per vertex. A
/// chain is translated only when every revision answers true; anything
/// else stays on the CPU kernels.
bool RigExecGpuDeformSupports(RigExecRevisionOp op,
                              const RigExecMoverParameters &p,
                              const std::vector<RigExecBlendChannel> *channels,
                              std::string *why = nullptr);

/// Where a chain's points are deformed.
enum class RigExecGpuDeformMode {
    /// The CPU revision kernels, as always.
    Off,
    /// The program runs on the GPU and the points are read back at
    /// publication; everything downstream sees ordinary points.
    Readback,
    /// The program is published for a renderer to run (a Storm
    /// ExtComputation); the points stay on the GPU. A chain with passes
    /// after its program (a delta mush) is read back.
    Shader,
};

/// The mode RIGEXEC_GPU_DEFORM names ("readback", "shader"; anything else
/// is Off).
RigExecGpuDeformMode RigExecGpuDeformModeFromEnv();

/// Runs device jobs synchronously. False when the device failed; each job's
/// `ok` says how its chain fared.
using RigExecGpuDeformRunner = bool (*)(std::vector<RigExecGpuDeformJob> *jobs);

/// The runner a GPU library registers (rigExecGpu's
/// RigExecGpuRegisterDeformRunner). rigExec links no GPU library itself;
/// with no runner, Readback chains run their CPU kernels at publication.
void RigExecSetGpuDeformRunner(RigExecGpuDeformRunner runner);
RigExecGpuDeformRunner RigExecGetGpuDeformRunner();

/// Whether a runner's device runs the passes of a delta mush after a
/// program; false with \p why when it holds no kernel for them.
using RigExecGpuDeformMushProbe = bool (*)(std::string *why);

/// The probe the GPU library registers beside its runner. With none, a
/// chain that ends in a delta mush is selected as any other: whatever
/// runner there is refuses its jobs, and it runs its CPU kernels.
void RigExecSetGpuDeformMushProbe(RigExecGpuDeformMushProbe probe);
bool RigExecGpuDeformRunsMush(std::string *why);

/// Names one owner's device buffers (a chain's, a cloth compiled rig's) in
/// device jobs. Keys are distinct for the process's life, so a runner never
/// takes a new owner at a reused address for an old one. A copy takes a
/// fresh key; destroying or assigning over a key that reached a device
/// hands it to the registered releaser, which frees its buffers.
class RigExecGpuDeviceKey {
public:
    RigExecGpuDeviceKey();
    RigExecGpuDeviceKey(const RigExecGpuDeviceKey &);
    RigExecGpuDeviceKey(RigExecGpuDeviceKey &&other) noexcept;
    RigExecGpuDeviceKey &operator=(const RigExecGpuDeviceKey &other);
    RigExecGpuDeviceKey &operator=(RigExecGpuDeviceKey &&other) noexcept;
    ~RigExecGpuDeviceKey();

    /// The key, marked as one a device may hold buffers for.
    uint64_t Use() const;

private:
    void _Release() noexcept;
    uint64_t _key;
    mutable std::atomic<bool> _used{false};
};

/// Frees the device buffers \p key named. Must not wait on the device.
using RigExecGpuDeviceReleaser = void (*)(uint64_t key);

/// The releaser a GPU library registers with its runners.
void RigExecSetGpuDeviceReleaser(RigExecGpuDeviceReleaser releaser);

/// Whether the blend sum would accept \p channels over \p pointCount
/// points (RigExecSumBlendChannels' structural checks), without summing.
bool
RigExecBlendChannelsAreUsable(const std::vector<RigExecBlendChannel> &channels,
                              size_t pointCount);

/// A chain published as its program (RigExecGpuDeformMode::Shader): what a
/// renderer needs to deform the entering points itself. Held in a pose's
/// moved properties in place of the points; copies share everything.
struct RigExecGpuDeformPublication {
    std::shared_ptr<const RigExecGpuDeformLayout> layout;
    std::shared_ptr<const std::vector<float>> frame;
    /// The entering points and the version that moves with their bytes.
    VtVec3fArray base;
    uint64_t baseVersion = 0;
    /// Moves whenever the frame's floats do.
    uint64_t frameVersion = 0;

    /// Equal programs over equal points: the versions are per program (a
    /// frozen clone counts its own), so they only short-cut the compare.
    bool operator==(const RigExecGpuDeformPublication &o) const
    {
        const bool sameLayout =
            layout == o.layout ||
            (layout && o.layout && layout->pointCount == o.layout->pointCount &&
             layout->frameFloats == o.layout->frameFloats &&
             layout->ops == o.layout->ops &&
             layout->staticF == o.layout->staticF &&
             layout->staticI == o.layout->staticI);
        const bool sameFrame =
            frame == o.frame || (frame && o.frame && *frame == *o.frame);
        return sameLayout && sameFrame && base == o.base;
    }
    bool operator!=(const RigExecGpuDeformPublication &o) const
    {
        return !(*this == o);
    }
};

/// The points whose deformed positions stand in for the whole mesh when a
/// shader-mode chain's extent is measured without its points: per region
/// -- the points a skin op's dominant influence owns, or the whole mesh
/// with no skin -- the six base points extreme along x, y and z, plus every
/// 64th point. A mesh of 4096 points or fewer is sampled whole.
std::vector<int32_t>
RigExecGpuDeformExtentSample(const RigExecGpuDeformLayout &layout,
                             const GfVec3f *base, size_t count);

/// Samples [\p begin, \p end) run through \p frame on the CPU judge,
/// grown into \p min and \p max. False where a blend is degenerate.
/// Disjoint ranges of one sample may be measured side by side.
bool RigExecGpuDeformSampleBounds(const RigExecGpuDeformFrame &frame,
                                  const GfVec3f *base,
                                  const std::vector<int32_t> &sample,
                                  size_t begin, size_t end, GfVec3f *min,
                                  GfVec3f *max);

/// The sampled box grown by 2% of its diagonal: an approximation of the
/// deformed extent, not the extent. Points the sample misses can lie
/// outside it by less than the padding in practice.
void RigExecGpuDeformPadExtent(GfVec3f *min, GfVec3f *max);

/// Per-chain translation state: the layout last built and the static keys it
/// was built from. Owned by the one body that translates the chain.
class RigExecGpuDeformTranslation {
public:
    RigExecGpuDeformTranslation();
    ~RigExecGpuDeformTranslation();
    RigExecGpuDeformTranslation(const RigExecGpuDeformTranslation &);
    RigExecGpuDeformTranslation &operator=(const RigExecGpuDeformTranslation &);

    /// Fills \p frame for \p revisions over \p pointCount points, rebuilding
    /// the layout only when a static key moved. Returns false, leaving
    /// \p frame untouched, when a revision is unsupported, a delta mush is
    /// not the last one or its rest data is what the CPU kernel refuses.
    bool Translate(const std::vector<RigExecGpuRevisionInput> &revisions,
                   size_t pointCount, RigExecGpuDeformFrame *frame,
                   std::string *why = nullptr);

    /// How many layouts this state has built, for tests.
    size_t LayoutBuilds() const
    {
        return _layoutBuilds;
    }

    /// The program entry of the weight revision \p r measures, or -1.
    int MeasureEntry(size_t r) const;

private:
    struct _Key;
    static bool _KeyHolds(_Key &key, const RigExecGpuRevisionInput &in);
    void _FillFrame(const std::vector<RigExecGpuRevisionInput> &revisions,
                    RigExecGpuDeformFrame *frame) const;
    std::vector<_Key> _keys;
    std::shared_ptr<const RigExecGpuDeformLayout> _layout;
    size_t _pointCount = 0;
    size_t _layoutBuilds = 0;
    /// The layout's delta mush, when the keys name one, was buildable.
    bool _mushOk = true;
};

} // namespace rigExec

#endif // RIGEXEC_GPU_DEFORM_TRANSLATION_H
