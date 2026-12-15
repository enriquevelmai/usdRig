// A delta mush as the passes a device runs after a chain's per-vertex
// program (gpuDeformProgram.h): the layout a GPU kernel and the CPU judge
// below both interpret, pass by pass.
//
// A delta mush reads its neighbours and iterates, so it is no program entry:
// it is an ordered list of passes, each reading the points the pass before
// it wrote and the points that entered the mush. Today that list is one
// smoothing pass per iteration, then one reconstruct pass that builds every
// vertex's posed frame, restores the rest detail in it and blends against
// the entering points; the list is data, so another pass or another
// algorithm's passes take their place in it. Every pass writes one point per
// thread and reads only what the pass before it wrote, so the passes are
// Jacobi steps: a vertex's normal is gathered from its own corner terms,
// never scattered into its neighbours.
// The layout holds what a compiled rig fixes (the smoothing table, the corner
// terms, the rest detail already projected on the rest frames, the envelope)
// and is uploaded once; nothing of it moves per frame.
//
// Header-only and USD-free, float arithmetic throughout, like the program it
// follows. The smoothing of the rest and simple modes is adds, subtracts and
// multiplies alone, so a device that rounds those correctly agrees with the
// judge bit for bit; the length-weighted smoothing, a constrained smoothing,
// which normalizes the vertex's normal, and the reconstruct pass take a
// square root and a divide, so they agree to a tolerance. The CPU
// kernel (deltaMushKernel.h) divides where this multiplies by a reciprocal
// stored in the layout, so the judge agrees with it to a tolerance too.
#ifndef RIGEXEC_MATH_GPU_DELTA_MUSH_PROGRAM_H
#define RIGEXEC_MATH_GPU_DELTA_MUSH_PROGRAM_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rigExec {

/// The pass a delta mush dispatch runs. Values are part of the GLSL
/// contract (shaders/deltaMush.comp): append, never renumber.
enum RigExecGpuDeltaMushPass : int32_t {
    kRigExecGpuDeltaMushSmooth = 0,
    kRigExecGpuDeltaMushReconstruct = 1,
    /// A frame whose mush runs in a computation space: the points entering
    /// it carried there, before the layout's passes, which then read them
    /// as the entering points.
    kRigExecGpuDeltaMushCarry = 2,
    /// And their result carried back, after them. A point the mush keeps
    /// (no weight, no rest frame, a result that does not carry back
    /// finite) keeps its entering bytes.
    kRigExecGpuDeltaMushCarryBack = 3
};

/// How a smoothing pass weighs a vertex's neighbours. Values are part of
/// the GLSL contract.
enum RigExecGpuDeltaMushSmoothing : int32_t {
    /// The table's weights, their sum's reciprocal stored per vertex: the
    /// rest mode's edge weights, or ones for the simple mode.
    kRigExecGpuDeltaMushTableWeights = 0,
    /// The current edge lengths, measured in the pass.
    kRigExecGpuDeltaMushLengthWeights = 1
};

/// What the reconstruct pass does at a vertex. Values are part of the GLSL
/// contract.
enum RigExecGpuDeltaMushVertex : int32_t {
    /// The detail goes through the vertex's posed frame.
    kRigExecGpuDeltaMushFrame = 0,
    /// No detail to restore (a zero detail needs no frame, and a mush that
    /// only smooths has none): the smoothed point is the result.
    kRigExecGpuDeltaMushSmoothed = 1,
    /// No rest frame: the vertex keeps its entering position.
    kRigExecGpuDeltaMushKept = 2
};

/// Where the tables of a delta mush lie in its two arrays, and what its
/// passes read beside them. It is the kernel's uniform block as it stands,
/// `pass` aside, which each dispatch sets.
///
/// In `ints`: `rows` holds pointCount + 1 starts into `neighbors`, a pinned
/// or neighbourless vertex an empty row; `termRows` pointCount + 1 starts
/// into `terms`, three vertex ids (o, a, b) per term, a vertex's posed normal
/// the sum of cross(p[a] - p[o], p[b] - p[o]) over its row; `frameNeighbors`
/// the vertex whose edge gives the tangent; `vertices` a
/// RigExecGpuDeltaMushVertex each. In `floats`: `weights` one per neighbour
/// entry; `factors` the step times the vertex's smooth influence (twice
/// that for length weights); `reciprocals` one over the row's weight sum;
/// `details` the rest detail as (tangent, bitangent, normal) coordinates in
/// the rest frame, before the displacement; `envelope` one weight per
/// point, or -1 for one weight everywhere. `displacement` scales each
/// detail and `strength` each weight; a frame sets the two as it sets
/// `pass`, so neither moves the tables. `inwardConstraint` and `outwardConstraint`
/// are the share a smoothing step loses of its component along the vertex's
/// normal, the same sum over its row of terms on the points the pass reads,
/// when it moves against that normal and along it (the builder trades them
/// on a leftHanded mesh): both zero for free steps, and otherwise every
/// vertex that smooths has its terms. `map` is the row-vector affine a
/// carry pass takes its points through, rows of three: a frame sets it
/// with that pass.
struct RigExecGpuDeltaMushUniforms {
    int32_t pointCount = 0;
    int32_t pass = kRigExecGpuDeltaMushSmooth;
    int32_t smoothing = kRigExecGpuDeltaMushTableWeights;
    int32_t rows = 0;
    int32_t neighbors = 0;
    int32_t termRows = 0;
    int32_t terms = 0;
    int32_t frameNeighbors = 0;
    int32_t vertices = 0;
    int32_t weights = 0;
    int32_t factors = 0;
    int32_t reciprocals = 0;
    int32_t details = 0;
    int32_t envelope = -1;
    /// kRigExecCollapsedEdgeRatioSq, which the kernel's tangent guard reads.
    float collapsedEdgeRatioSq = 0.0f;
    float inwardConstraint = 0.0f;
    float outwardConstraint = 0.0f;
    float displacement = 1.0f;
    float strength = 1.0f;
    float map[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
};

/// The most iterations a layout holds. Each is a dispatch of every point in
/// the frame's one submission, which a device does not give up: past this
/// the CPU kernel runs the mush. Rigs smooth in tens of iterations.
constexpr int kRigExecGpuDeltaMushMaxIterations = 1000;

/// What a compiled rig fixes for one chain's delta mush.
struct RigExecGpuDeltaMushLayout {
    /// The passes in order, a RigExecGpuDeltaMushPass each: the first reads
    /// the entering points, each other one what the pass before it wrote,
    /// and the last writes the chain's points. Empty for a mush that leaves
    /// its points as they entered (no iterations, a zero step, no points).
    std::vector<int32_t> passes;
    RigExecGpuDeltaMushUniforms tables;
    std::vector<int32_t> ints;
    std::vector<float> floats;
};

/// A delta mush's tables by pointer, wherever they are held.
struct RigExecGpuDeltaMushView {
    RigExecGpuDeltaMushUniforms tables;
    const int32_t *ints = nullptr;
    const float *floats = nullptr;
};

inline RigExecGpuDeltaMushView
RigExecGpuDeltaMushViewOf(const RigExecGpuDeltaMushLayout &layout)
{
    RigExecGpuDeltaMushView view;
    view.tables = layout.tables;
    view.ints = layout.ints.data();
    view.floats = layout.floats.data();
    return view;
}

namespace gpuDeltaMushDetail {

struct Vec3 {
    float x, y, z;
};

inline Vec3
At(const float *points, int32_t i)
{
    return {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
}
inline void
Put(float *points, size_t i, Vec3 p)
{
    points[3 * i] = p.x;
    points[3 * i + 1] = p.y;
    points[3 * i + 2] = p.z;
}
inline Vec3
Add(Vec3 a, Vec3 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3
Sub(Vec3 a, Vec3 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3
Mul(Vec3 a, float s)
{
    return {a.x * s, a.y * s, a.z * s};
}
inline float
Dot(Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3
Cross(Vec3 a, Vec3 b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

/// By the bits, as the kernel tests it: a device compiler may assume no
/// NaN reaches an isnan.
inline bool
Finite(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & 0x7f800000u) != 0x7f800000u;
}
inline bool
Finite(Vec3 p)
{
    return Finite(p.x) && Finite(p.y) && Finite(p.z);
}

/// deltaMushDetail::Normalize.
inline bool
Normalize(Vec3 *v)
{
    const float length = std::sqrt(Dot(*v, *v));
    if (!(length > 0.0f) || !Finite(length))
        return false;
    *v = Mul(*v, 1.0f / length);
    return true;
}

/// Vertex \p i's normal on \p points, not normalized: the sum over its row
/// of terms.
inline Vec3
TermNormal(const RigExecGpuDeltaMushView &view, const float *points, size_t i)
{
    const RigExecGpuDeltaMushUniforms &t = view.tables;
    const int32_t *I = view.ints;
    Vec3 normal{0, 0, 0};
    for (int32_t e = I[t.termRows + i]; e < I[t.termRows + i + 1]; ++e) {
        const int32_t *term = I + t.terms + 3 * e;
        const Vec3 origin = At(points, term[0]);
        normal = Add(normal, Cross(Sub(At(points, term[1]), origin),
                                   Sub(At(points, term[2]), origin)));
    }
    return normal;
}

} // namespace gpuDeltaMushDetail

/// One smoothing pass over points [begin, end): deltaMushDetail::
/// SmoothWithNeighbors' relaxation of one iteration, \p next written from
/// \p current (pointCount xyz triples each, never the same array). A pinned
/// or neighbourless vertex is copied. A constrained step is held along the
/// vertex's normal on \p current, as the kernel holds it.
inline void
RigExecRunGpuDeltaMushSmooth(const RigExecGpuDeltaMushView &view,
                             const float *current, float *next, size_t begin,
                             size_t end)
{
    using namespace gpuDeltaMushDetail;
    const RigExecGpuDeltaMushUniforms &t = view.tables;
    const int32_t *I = view.ints;
    const float *F = view.floats;
    for (size_t i = begin; i < end; ++i) {
        const int32_t first = I[t.rows + i], last = I[t.rows + i + 1];
        const Vec3 p = At(current, int32_t(i));
        if (first == last) {
            Put(next, i, p);
            continue;
        }
        const float factor = F[t.factors + i];
        Vec3 sum{0, 0, 0};
        if (t.smoothing == kRigExecGpuDeltaMushLengthWeights) {
            float total = 0.0f;
            for (int32_t e = first; e < last; ++e) {
                const Vec3 edge = Sub(At(current, I[t.neighbors + e]), p);
                const float length = std::sqrt(Dot(edge, edge));
                sum = Add(sum, Mul(edge, length));
                total += length;
            }
            const float divisor = total * float(last - first);
            Vec3 moved = p;
            if (divisor > std::numeric_limits<float>::epsilon() * 10)
                moved = Add(p, Mul(sum, factor / divisor));
            Put(next, i, moved);
            continue;
        }
        for (int32_t e = first; e < last; ++e)
            sum = Add(sum,
                      Mul(At(current, I[t.neighbors + e]), F[t.weights + e]));
        Vec3 move = Mul(Sub(Mul(sum, F[t.reciprocals + i]), p), factor);
        if (t.inwardConstraint != 0.0f || t.outwardConstraint != 0.0f) {
            Vec3 normal = TermNormal(view, current, i);
            if (Normalize(&normal)) {
                const float height = Dot(move, normal);
                move = Sub(move,
                           Mul(normal, (height < 0.0f ? t.inwardConstraint
                                                      : t.outwardConstraint) *
                                           height));
            }
        }
        Put(next, i, Add(p, move));
    }
}

/// The reconstruct pass over points [begin, end): the frame half of
/// RigExecApplyTransportWithRestData and the add and keep rules of
/// RigExecApplyDeltaMushWithRestData on the \p smoothed points, then the
/// envelope blend against the \p entering ones, written to \p out. A vertex
/// whose frame is degenerate or whose result is not finite keeps its
/// entering position.
inline void
RigExecRunGpuDeltaMushReconstruct(const RigExecGpuDeltaMushView &view,
                                  const float *entering, const float *smoothed,
                                  float *out, size_t begin, size_t end)
{
    using namespace gpuDeltaMushDetail;
    const RigExecGpuDeltaMushUniforms &t = view.tables;
    const int32_t *I = view.ints;
    const float *F = view.floats;
    for (size_t i = begin; i < end; ++i) {
        const Vec3 kept = At(entering, int32_t(i));
        const Vec3 smooth = At(smoothed, int32_t(i));
        // No displacement leaves no detail to restore, as a zero detail.
        const int32_t vertex = t.displacement == 0.0f
                                   ? int32_t(kRigExecGpuDeltaMushSmoothed)
                                   : I[t.vertices + i];
        Vec3 full = kept;
        if (vertex == kRigExecGpuDeltaMushSmoothed) {
            full = smooth;
        } else if (vertex == kRigExecGpuDeltaMushFrame) {
            Vec3 normal = TermNormal(view, smoothed, i);
            const Vec3 edge =
                Sub(At(smoothed, I[t.frameNeighbors + i]), smooth);
            bool framed = Normalize(&normal);
            Vec3 tangent = Sub(edge, Mul(normal, Dot(edge, normal)));
            framed = framed &&
                     !(Dot(tangent, tangent) <=
                       Dot(edge, edge) * t.collapsedEdgeRatioSq) &&
                     Normalize(&tangent);
            if (framed) {
                const Vec3 bitangent = Cross(normal, tangent);
                const float *detail = F + t.details + 3 * i;
                const Vec3 rotated = Mul(
                    Add(Add(Mul(tangent, detail[0]), Mul(bitangent, detail[1])),
                        Mul(normal, detail[2])),
                    t.displacement);
                if (Finite(rotated))
                    full = Add(smooth, rotated);
            }
        }
        if (!Finite(full))
            full = kept;
        // RigExecBlendEnvelope: the endpoints exactly.
        const float w =
            (t.envelope < 0 ? 1.0f : F[t.envelope + i]) * t.strength;
        Vec3 result = full;
        if (w <= 0.0f)
            result = kept;
        else if (!(w >= 1.0f))
            result = Add(kept, Mul(Sub(full, kept), w));
        Put(out, i, result);
    }
}

/// A carry pass over points [begin, end): each \p source point through the
/// view's map, written to \p target. Carrying back, a point the mush keeps
/// takes its bytes from \p entering, the points as they were before the
/// frame carried them.
inline void
RigExecRunGpuDeltaMushCarry(const RigExecGpuDeltaMushView &view, bool back,
                            const float *entering, const float *source,
                            float *target, size_t begin, size_t end)
{
    using namespace gpuDeltaMushDetail;
    const RigExecGpuDeltaMushUniforms &t = view.tables;
    const float *m = t.map;
    for (size_t i = begin; i < end; ++i) {
        const Vec3 p = At(source, int32_t(i));
        Vec3 carried{p.x * m[0] + p.y * m[3] + p.z * m[6] + m[9],
                     p.x * m[1] + p.y * m[4] + p.z * m[7] + m[10],
                     p.x * m[2] + p.y * m[5] + p.z * m[8] + m[11]};
        if (back) {
            const float w =
                (t.envelope < 0 ? 1.0f : view.floats[t.envelope + i]) *
                t.strength;
            const bool kept = w <= 0.0f || (t.displacement != 0.0f &&
                                            view.ints[t.vertices + i] ==
                                                kRigExecGpuDeltaMushKept);
            if (kept || !Finite(carried))
                carried = At(entering, int32_t(i));
        }
        Put(target, i, carried);
    }
}

/// Pass \p pass over points [begin, end): \p target written from \p source,
/// what the pass before it wrote, and the \p entering points.
inline void
RigExecRunGpuDeltaMushPass(const RigExecGpuDeltaMushView &view, int32_t pass,
                           const float *entering, const float *source,
                           float *target, size_t begin, size_t end)
{
    if (pass == kRigExecGpuDeltaMushSmooth)
        RigExecRunGpuDeltaMushSmooth(view, source, target, begin, end);
    else if (pass == kRigExecGpuDeltaMushReconstruct)
        RigExecRunGpuDeltaMushReconstruct(view, entering, source, target, begin,
                                          end);
    else
        RigExecRunGpuDeltaMushCarry(view, pass == kRigExecGpuDeltaMushCarryBack,
                                    entering, source, target, begin, end);
}

/// The delta mush of \p layout over \p points (pointCount xyz triples, in
/// place) at a frame's \p displacement and envelope \p strength, pass by
/// pass as a device runs it. \p maps, when the frame's mush runs in a
/// computation space, is the affine that carries the points there and the
/// one that carries them back, twelve floats each.
inline void
RigExecRunGpuDeltaMush(const RigExecGpuDeltaMushLayout &layout, float *points,
                       float displacement = 1.0f, float strength = 1.0f,
                       const float *maps = nullptr)
{
    if (layout.passes.empty())
        return;
    RigExecGpuDeltaMushView view = RigExecGpuDeltaMushViewOf(layout);
    view.tables.displacement = displacement;
    view.tables.strength = strength;
    const size_t n = size_t(layout.tables.pointCount);
    std::vector<float> entering(points, points + 3 * n), next(3 * n);
    if (maps) {
        std::memcpy(view.tables.map, maps, sizeof view.tables.map);
        RigExecRunGpuDeltaMushPass(view, kRigExecGpuDeltaMushCarry, points,
                                   points, entering.data(), 0, n);
    }
    std::vector<float> current = entering;
    for (const int32_t pass : layout.passes) {
        RigExecRunGpuDeltaMushPass(view, pass, entering.data(), current.data(),
                                   next.data(), 0, n);
        current.swap(next);
    }
    if (maps) {
        std::memcpy(view.tables.map, maps + 12, sizeof view.tables.map);
        RigExecRunGpuDeltaMushPass(view, kRigExecGpuDeltaMushCarryBack, points,
                                   current.data(), next.data(), 0, n);
        current.swap(next);
    }
    std::memcpy(points, current.data(), 3 * n * sizeof(float));
}

} // namespace rigExec

#endif // RIGEXEC_MATH_GPU_DELTA_MUSH_PROGRAM_H
