// Method reference: Mancewicz et al. (2014), https://doi.org/10.1145/2614106.2614144
// Shared, USD-free geometry math. Both USD and binary adapters instantiate
// these kernels; Point/Wide only supply float/double vector storage and arithmetic.
#ifndef RIGEXEC_MATH_DELTA_MUSH_KERNEL_H
#define RIGEXEC_MATH_DELTA_MUSH_KERNEL_H
#include "deltaMushSettings.h"
#include "meshConnectivity.h"
#include "floatControl.h"
#include "rangeRunner.h"
#include "rigExecMath/real.h"
#include "rigExecMath/realConvert.h"
#include "smoothKernel.h"
#include "rigExecMath/epsilons.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace rigExec {
namespace deltaMushDetail {
template <class To, class From>
To
Convert(const From &p)
{
    using S = typename To::ScalarType;
    return To(static_cast<S>(p[0]), static_cast<S>(p[1]), static_cast<S>(p[2]));
}
template <class V>
RigExecReal
Dot(const V &a, const V &b)
{
    return RigExecToReal(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}
template <class V>
V
Cross(const V &a, const V &b)
{
    return V(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0]);
}
template <class Wide>
bool
Normalize(Wide *value)
{
    const RigExecReal length = RigExecToReal(value->GetLength());
    if (!(length > 0) || !std::isfinite(length))
        return false;
    *value /= length;
    return true;
}
// One definition, shared with the smooth kernel.
inline std::vector<std::vector<int>>
BuildAdjacency(size_t pointCount, const std::vector<int> &faceVertexCounts,
               const std::vector<int> &faceVertexIndices)
{
    RigExecMeshAdjacency built;
    if (!RigExecBuildMeshAdjacency(pointCount, faceVertexCounts,
                                   faceVertexIndices, &built)) {
        return {};
    }
    return built.neighbors;
}

// The two face vertices (a, b) whose triangle with face corner \p corner's
// vertex gives its normal term, cross(a - v, b - v): the next and previous
// ones, unless the face is a quad and that triangle has less than half the
// area of the larger triangle the quad's diagonal makes at the corner, which
// then takes its place.
template <class Point, class Wide>
std::array<int, 2>
CornerTriangle(const std::vector<Point> &reference,
               const std::vector<int> &faceIndices, size_t offset, int count,
               int corner)
{
    const int index = faceIndices[offset + corner];
    int a = faceIndices[offset + (corner + 1) % count];
    int b = faceIndices[offset + (corner + count - 1) % count];
    if (count == 4) {
        const int opposite = faceIndices[offset + (corner + 2) % 4];
        const Wide origin = Convert<Wide>(reference[index]);
        const Wide toNext = Convert<Wide>(reference[a]) - origin;
        const Wide toOpposite = Convert<Wide>(reference[opposite]) - origin;
        const Wide toPrevious = Convert<Wide>(reference[b]) - origin;
        const RigExecReal own =
            RigExecToReal(Cross(toNext, toPrevious).GetLength());
        const RigExecReal leading =
            RigExecToReal(Cross(toNext, toOpposite).GetLength());
        const RigExecReal trailing =
            RigExecToReal(Cross(toOpposite, toPrevious).GetLength());
        if (own < RigExecReal(0.5) * std::max(leading, trailing)) {
            if (leading >= trailing)
                b = opposite;
            else
                a = opposite;
        }
    }
    return {a, b};
}

// Vertex \p v's normal term at one of its face corners on \p points: the
// cross product of its edges to the corner triangle's two other vertices.
template <class Wide, class Points, class Index>
Wide
CornerNormal(const Points &points, Index v, Index a, Index b)
{
    const Wide origin = Convert<Wide>(points[v]);
    return Cross(Convert<Wide>(points[a]) - origin,
                 Convert<Wide>(points[b]) - origin);
}

// Whether \p counts and \p indices describe faces of three or more corners
// over \p pointCount points.
inline bool
TopologyValid(size_t pointCount, const std::vector<int> &counts,
              const std::vector<int> &indices)
{
    size_t offset = 0;
    for (int count : counts) {
        if (count < 3 || static_cast<size_t>(count) > indices.size() - offset)
            return false;
        for (int corner = 0; corner < count; ++corner) {
            const int index = indices[offset + corner];
            if (index < 0 || static_cast<size_t>(index) >= pointCount)
                return false;
        }
        offset += static_cast<size_t>(count);
    }
    return offset == indices.size();
}

// Every face corner's CornerTriangle on \p reference, over a valid topology.
template <class Point, class Wide>
std::vector<std::array<int, 2>>
CornerTriangles(const std::vector<Point> &reference,
                const std::vector<int> &counts, const std::vector<int> &indices)
{
    std::vector<std::array<int, 2>> triangles;
    triangles.reserve(indices.size());
    size_t offset = 0;
    for (int count : counts) {
        for (int corner = 0; corner < count; ++corner)
            triangles.push_back(CornerTriangle<Point, Wide>(
                reference, indices, offset, count, corner));
        offset += size_t(count);
    }
    return triangles;
}

} // namespace deltaMushDetail

/// The rest half of a surface-offset transport: everything the kernel
/// derives from (rest, faceCounts, faceIndices) rather than from the posed
/// surface or the offsets. Built once for rest state shared across frames
/// or nodes; the posed half reads it, it never re-derives it.
template <class Point, class Wide> struct RigExecTransportRestData {
    size_t pointCount = 0;
    /// Unnormalized area sums over the rest surface: Newell's per face, or
    /// the corner triangles' when cornerTriangles is set.
    std::vector<Wide> restNormals;
    /// Per face corner, the two face vertices (a, b) whose triangle with the
    /// corner's vertex gives its normal term, cross(a - v, b - v). Empty for
    /// Newell face normals.
    std::vector<std::array<int, 2>> cornerTriangles;
    std::vector<std::vector<int>> adjacency;
    /// Per-vertex longest projected rest edge (see the kernel contract)
    /// and the rest frame it spans. Meaningful only where restOk holds.
    std::vector<int> neighbor;
    std::vector<Wide> nr;
    std::vector<Wide> tr;
    std::vector<Wide> br;
    /// Per-vertex rest-frame validity. A zero offset never consults it --
    /// "a zero offset needs no valid frame" -- so recording a failure here
    /// instead of returning one preserves the kernel's skip-then-fail
    /// behavior exactly.
    std::vector<bool> restOk;
    /// Whether every member covers \p n vertices and the corner triangles,
    /// when set, \p corners face corners, so the apply half fails closed on
    /// a hand-built entry instead of indexing past an end.
    bool Covers(size_t n, size_t corners) const
    {
        return pointCount == n && restNormals.size() == n &&
               adjacency.size() == n && neighbor.size() == n &&
               nr.size() == n && tr.size() == n && br.size() == n &&
               restOk.size() == n &&
               (cornerTriangles.empty() || cornerTriangles.size() == corners);
    }
};

/// Build the rest half of a transport: validate, accumulate rest normals,
/// build adjacency, and choose every vertex's rest frame. False leaves
/// \p data untouched. Per-vertex frame failures are RECORDED, not returned
/// (see RigExecTransportRestData::restOk).
template <class Point, class Wide>
bool
RigExecBuildTransportRestData(const std::vector<Point> &rest,
                              const std::vector<int> &faceCounts,
                              const std::vector<int> &faceIndices,
                              RigExecTransportRestData<Point, Wide> *data)
{
    if (!data)
        return false;
    RigExecTransportRestData<Point, Wide> built;
    built.pointCount = rest.size();
    for (size_t i = 0; i < rest.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(rest[i][axis]))
                return false;
        }
    }
    size_t offset = 0;
    built.restNormals.assign(rest.size(), Wide(0));
    for (int count : faceCounts) {
        if (count < 3 ||
            static_cast<size_t>(count) > faceIndices.size() - offset)
            return false;
        for (int corner = 0; corner < count; ++corner) {
            const int index = faceIndices[offset + corner];
            if (index < 0 || static_cast<size_t>(index) >= rest.size())
                return false;
        }
        // Newell's area vector, evaluated relative to the first corner to
        // avoid subtracting products of large translated coordinates.
        const int origin = faceIndices[offset];
        Wide restArea(0);
        for (int corner = 1; corner + 1 < count; ++corner) {
            const int a = faceIndices[offset + corner];
            const int b = faceIndices[offset + corner + 1];
            restArea += deltaMushDetail::Cross(
                deltaMushDetail::Convert<Wide>(rest[a]) -
                    deltaMushDetail::Convert<Wide>(rest[origin]),
                deltaMushDetail::Convert<Wide>(rest[b]) -
                    deltaMushDetail::Convert<Wide>(rest[origin]));
        }
        for (int corner = 0; corner < count; ++corner) {
            const int index = faceIndices[offset + corner];
            built.restNormals[index] += restArea;
        }
        offset += static_cast<size_t>(count);
    }
    if (offset != faceIndices.size())
        return false;
    built.adjacency =
        deltaMushDetail::BuildAdjacency(rest.size(), faceCounts, faceIndices);
    built.neighbor.assign(rest.size(), -1);
    built.nr.assign(rest.size(), Wide(0));
    built.tr.assign(rest.size(), Wide(0));
    built.br.assign(rest.size(), Wide(0));
    built.restOk.assign(rest.size(), false);
    for (size_t i = 0; i < rest.size(); ++i) {
        Wide nr = built.restNormals[i];
        if (!deltaMushDetail::Normalize(&nr))
            continue;
        int neighbor = -1;
        RigExecReal longest = 0;
        Wide tr(0);
        // deltaMushDetail::BuildAdjacency orders neighbors by index, making equal-length
        // choices independent of face order and corner traversal direction.
        for (int candidate : built.adjacency[i]) {
            const Wide edge = deltaMushDetail::Convert<Wide>(rest[candidate]) -
                              deltaMushDetail::Convert<Wide>(rest[i]);
            const Wide projected = edge - deltaMushDetail::Dot(edge, nr) * nr;
            const RigExecReal length2 = RigExecToReal(projected.GetLengthSq());
            if (length2 > longest) {
                neighbor = candidate;
                longest = length2;
                tr = projected;
            }
        }
        if (neighbor < 0 || !deltaMushDetail::Normalize(&tr))
            continue;
        built.neighbor[i] = neighbor;
        built.nr[i] = nr;
        built.tr[i] = tr;
        built.br[i] = deltaMushDetail::Cross(nr, tr);
        built.restOk[i] = true;
    }
    *data = std::move(built);
    return true;
}

/// RigExecBuildTransportRestData with corner-triangle normals over the
/// corner \p triangles given: a vertex's normal sums, over its face corners,
/// the cross product of the corner triangle's two edges, and its tangent is
/// the edge to the next vertex of its first corner in face order, or of the
/// first corner whose triangle still starts at that next vertex. The data
/// keeps the triangles.
template <class Point, class Wide>
bool
RigExecBuildTriangleTransportRestData(
    std::vector<std::array<int, 2>> triangles, const std::vector<Point> &rest,
    const std::vector<int> &faceCounts, const std::vector<int> &faceIndices,
    RigExecTransportRestData<Point, Wide> *data)
{
    if (!data || triangles.size() != faceIndices.size() ||
        !deltaMushDetail::TopologyValid(rest.size(), faceCounts, faceIndices))
        return false;
    RigExecTransportRestData<Point, Wide> built;
    built.pointCount = rest.size();
    for (size_t i = 0; i < rest.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(rest[i][axis]))
                return false;
        }
    }
    size_t offset = 0;
    built.restNormals.assign(rest.size(), Wide(0));
    built.neighbor.assign(rest.size(), -1);
    std::vector<bool> startsAtNext(rest.size(), false);
    for (int count : faceCounts) {
        for (int corner = 0; corner < count; ++corner) {
            const int index = faceIndices[offset + corner];
            const int next = faceIndices[offset + (corner + 1) % count];
            const int a = triangles[offset + corner][0],
                      b = triangles[offset + corner][1];
            if (a < 0 || b < 0 || static_cast<size_t>(a) >= rest.size() ||
                static_cast<size_t>(b) >= rest.size())
                return false;
            built.restNormals[index] +=
                deltaMushDetail::CornerNormal<Wide>(rest, index, a, b);
            if (built.neighbor[index] < 0 ||
                (!startsAtNext[index] && a == next)) {
                built.neighbor[index] = next;
                startsAtNext[index] = a == next;
            }
        }
        offset += static_cast<size_t>(count);
    }
    built.cornerTriangles = std::move(triangles);
    built.adjacency =
        deltaMushDetail::BuildAdjacency(rest.size(), faceCounts, faceIndices);
    built.nr.assign(rest.size(), Wide(0));
    built.tr.assign(rest.size(), Wide(0));
    built.br.assign(rest.size(), Wide(0));
    built.restOk.assign(rest.size(), false);
    for (size_t i = 0; i < rest.size(); ++i) {
        Wide nr = built.restNormals[i];
        const int neighbor = built.neighbor[i];
        if (neighbor < 0 || !deltaMushDetail::Normalize(&nr))
            continue;
        const Wide edge = deltaMushDetail::Convert<Wide>(rest[neighbor]) -
                          deltaMushDetail::Convert<Wide>(rest[i]);
        Wide tr = edge - deltaMushDetail::Dot(edge, nr) * nr;
        if (!deltaMushDetail::Normalize(&tr))
            continue;
        built.nr[i] = nr;
        built.tr[i] = tr;
        built.br[i] = deltaMushDetail::Cross(nr, tr);
        built.restOk[i] = true;
    }
    *data = std::move(built);
    return true;
}

/// The triangle transport's rest half with its corner triangles chosen here:
/// a quad corner whose own triangle has less than half the area of the larger
/// triangle the quad's diagonal makes at it takes that triangle instead
/// (deltaMushDetail::CornerTriangle). The triangles are chosen once on
/// \p reference, the surface before smoothing; the frames are taken on
/// \p rest.
template <class Point, class Wide>
bool
RigExecBuildTriangleTransportRestData(
    const std::vector<Point> &reference, const std::vector<Point> &rest,
    const std::vector<int> &faceCounts, const std::vector<int> &faceIndices,
    RigExecTransportRestData<Point, Wide> *data)
{
    if (reference.size() != rest.size() ||
        !deltaMushDetail::TopologyValid(rest.size(), faceCounts, faceIndices))
        return false;
    for (size_t i = 0; i < reference.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(reference[i][axis]))
                return false;
        }
    }
    return RigExecBuildTriangleTransportRestData(
        deltaMushDetail::CornerTriangles<Point, Wide>(reference, faceCounts,
                                                      faceIndices),
        rest, faceCounts, faceIndices, data);
}

/// Apply a transport to \p posed with prebuilt rest state: accumulate
/// posed normals, then rotate each nonzero offset through its rest/posed
/// frame pair. The same arithmetic the single-call kernel performs, with
/// the same failure conditions; invalid input fails atomically, leaving
/// \p out unchanged. With \p failed, a vertex whose own data fails (a
/// non-finite point or offset, a degenerate frame, a non-finite result) is
/// flagged there instead, its offset 0; only the topology fails the call.
template <class Point, class Wide>
bool
RigExecApplyTransportWithRestData(
    const std::vector<Point> &posed, const std::vector<int> &faceCounts,
    const std::vector<int> &faceIndices, const std::vector<Point> &deltas,
    const RigExecTransportRestData<Point, Wide> &restData,
    std::vector<Point> *out, std::vector<char> *failed = nullptr)
{
    if (!out || !restData.Covers(posed.size(), faceIndices.size()) ||
        posed.size() != deltas.size())
        return false;
    if (failed)
        failed->assign(posed.size(), 0);
    // True when vertex i's failure fails the call.
    const auto refuse = [failed](size_t i) {
        if (!failed)
            return true;
        (*failed)[i] = 1;
        return false;
    };
    for (size_t i = 0; i < posed.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(posed[i][axis]) ||
                !std::isfinite(deltas[i][axis])) {
                if (refuse(i))
                    return false;
                break;
            }
        }
    }
    size_t offset = 0;
    std::vector<Wide> posedNormals(posed.size(), Wide(0));
    for (int count : faceCounts) {
        if (count < 3 ||
            static_cast<size_t>(count) > faceIndices.size() - offset)
            return false;
        for (int corner = 0; corner < count; ++corner) {
            const int index = faceIndices[offset + corner];
            if (index < 0 || static_cast<size_t>(index) >= posed.size())
                return false;
        }
        if (!restData.cornerTriangles.empty()) {
            for (int corner = 0; corner < count; ++corner) {
                const int index = faceIndices[offset + corner];
                const int a = restData.cornerTriangles[offset + corner][0];
                const int b = restData.cornerTriangles[offset + corner][1];
                if (a < 0 || b < 0 || static_cast<size_t>(a) >= posed.size() ||
                    static_cast<size_t>(b) >= posed.size())
                    return false;
                posedNormals[index] +=
                    deltaMushDetail::CornerNormal<Wide>(posed, index, a, b);
            }
            offset += static_cast<size_t>(count);
            continue;
        }
        const int origin = faceIndices[offset];
        Wide posedArea(0);
        for (int corner = 1; corner + 1 < count; ++corner) {
            const int a = faceIndices[offset + corner];
            const int b = faceIndices[offset + corner + 1];
            posedArea += deltaMushDetail::Cross(
                deltaMushDetail::Convert<Wide>(posed[a]) -
                    deltaMushDetail::Convert<Wide>(posed[origin]),
                deltaMushDetail::Convert<Wide>(posed[b]) -
                    deltaMushDetail::Convert<Wide>(posed[origin]));
        }
        for (int corner = 0; corner < count; ++corner) {
            const int index = faceIndices[offset + corner];
            posedNormals[index] += posedArea;
        }
        offset += static_cast<size_t>(count);
    }
    if (offset != faceIndices.size())
        return false;
    std::vector<Point> result = deltas;
    for (size_t i = 0; i < posed.size(); ++i) {
        if (failed && (*failed)[i]) {
            result[i] = Point(0);
            continue;
        }
        if (deltas[i] == Point(0))
            continue;
        Wide np = posedNormals[i];
        const int neighbor = restData.neighbor[i];
        if (!restData.restOk[i] || !deltaMushDetail::Normalize(&np) ||
            neighbor < 0 || static_cast<size_t>(neighbor) >= posed.size()) {
            if (refuse(i))
                return false;
            result[i] = Point(0);
            continue;
        }
        const Wide edge = deltaMushDetail::Convert<Wide>(posed[neighbor]) -
                          deltaMushDetail::Convert<Wide>(posed[i]);
        Wide tp = edge - deltaMushDetail::Dot(edge, np) * np;
        if (tp.GetLengthSq() <=
                edge.GetLengthSq() * kRigExecCollapsedEdgeRatioSq ||
            !deltaMushDetail::Normalize(&tp)) {
            if (refuse(i))
                return false;
            result[i] = Point(0);
            continue;
        }
        const Wide bp = deltaMushDetail::Cross(np, tp);
        const Wide delta = deltaMushDetail::Convert<Wide>(deltas[i]);
        const Wide rotated = deltaMushDetail::Dot(delta, restData.tr[i]) * tp +
                             deltaMushDetail::Dot(delta, restData.br[i]) * bp +
                             deltaMushDetail::Dot(delta, restData.nr[i]) * np;
        result[i] = deltaMushDetail::Convert<Point>(rotated);
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(result[i][axis])) {
                if (refuse(i))
                    return false;
                result[i] = Point(0);
                break;
            }
        }
    }
    *out = std::move(result);
    return true;
}

template <class Point, class Wide>
bool
RigExecTransportSurfaceOffsetsKernel(const std::vector<Point> &rest,
                                     const std::vector<Point> &posed,
                                     const std::vector<int> &faceCounts,
                                     const std::vector<int> &faceIndices,
                                     const std::vector<Point> &deltas,
                                     std::vector<Point> *out)
{
    RigExecTransportRestData<Point, Wide> restData;
    if (!RigExecBuildTransportRestData(rest, faceCounts, faceIndices,
                                       &restData)) {
        return false;
    }
    return RigExecApplyTransportWithRestData(posed, faceCounts, faceIndices,
                                             deltas, restData, out);
}

// Corner tangent transport: each face corner's frame has x along the
// bisector of its two edges and z along their cross product, weighted by the
// corner angle; offsets move from the rest frames to the posed frames. See
// docs/references.md (Delta Mush).
// With \p failed, a vertex whose result is not finite is flagged there
// instead, its offset 0; only the topology fails the call.
template <class Point, class Wide>
bool
RigExecTransportCornerOffsetsKernel(const std::vector<Point> &rest,
                                    const std::vector<Point> &posed,
                                    const std::vector<int> &counts,
                                    const std::vector<int> &indices,
                                    const std::vector<Point> &deltas,
                                    std::vector<Point> *out,
                                    std::vector<char> *failed = nullptr)
{
    if (!out || rest.size() != posed.size() || rest.size() != deltas.size())
        return false;
    if (failed)
        failed->assign(rest.size(), 0);
    struct Basis {
        Wide x{0}, y{0}, z{0};
        RigExecReal weight = 0;
    };
    const auto basis = [](const std::vector<Point> &points, int previous,
                          int vertex, int next) {
        const auto normalized = [](Wide v) {
            const RigExecReal length = RigExecToReal(v.GetLength());
            return length > 0 ? v / length : Wide(0);
        };
        const Wide before =
            normalized(deltaMushDetail::Convert<Wide>(points[previous]) -
                       deltaMushDetail::Convert<Wide>(points[vertex]));
        const Wide after =
            normalized(deltaMushDetail::Convert<Wide>(points[vertex]) -
                       deltaMushDetail::Convert<Wide>(points[next]));
        Basis result;
        bool equal = true;
        for (int a = 0; a < 3; ++a)
            equal = equal && std::abs(before[a] - after[a]) <=
                                 std::numeric_limits<float>::epsilon() * 10;
        if (equal) {
            result.x = Wide(1, 0, 0);
            result.y = Wide(0, 1, 0);
            result.z = Wide(0, 0, 1);
            return result;
        }
        result.z = normalized(deltaMushDetail::Cross(before, after));
        result.x = normalized(before + after);
        result.y = deltaMushDetail::Cross(result.z, result.x);
        result.weight = std::acos(std::max(
            -RigExecReal(1.0),
            std::min(RigExecReal(1.0), deltaMushDetail::Dot(before, after))));
        return result;
    };
    std::vector<Basis> restBasis, posedBasis;
    std::vector<RigExecReal> sums(rest.size(), 0);
    size_t offset = 0;
    for (int count : counts) {
        if (count < 3 || size_t(count) > indices.size() - offset)
            return false;
        for (int c = 0; c < count; ++c) {
            const int previous = indices[offset + (c + count - 1) % count];
            const int vertex = indices[offset + c],
                      next = indices[offset + (c + 1) % count];
            if (previous < 0 || vertex < 0 || next < 0 ||
                size_t(previous) >= rest.size() ||
                size_t(vertex) >= rest.size() || size_t(next) >= rest.size())
                return false;
            restBasis.push_back(basis(rest, previous, vertex, next));
            posedBasis.push_back(basis(posed, previous, vertex, next));
            sums[vertex] += posedBasis.back().weight;
        }
        offset += count;
    }
    if (offset != indices.size())
        return false;
    std::vector<Wide> result(rest.size(), Wide(0));
    for (size_t corner = 0; corner < indices.size(); ++corner) {
        const int vertex = indices[corner];
        const auto &r = restBasis[corner], &p = posedBasis[corner];
        if (!(sums[vertex] > 0) || !(p.weight > 0))
            continue;
        const Wide delta = deltaMushDetail::Convert<Wide>(deltas[vertex]);
        result[vertex] += (deltaMushDetail::Dot(delta, r.x) * p.x +
                           deltaMushDetail::Dot(delta, r.y) * p.y +
                           deltaMushDetail::Dot(delta, r.z) * p.z) *
                          (p.weight / sums[vertex]);
    }
    std::vector<Point> converted;
    converted.reserve(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        const Wide &p = result[i];
        bool finite = true;
        for (int a = 0; a < 3; ++a)
            finite = finite && std::isfinite(p[a]);
        if (!finite) {
            if (!failed)
                return false;
            (*failed)[i] = 1;
            converted.push_back(Point(0));
            continue;
        }
        converted.push_back(deltaMushDetail::Convert<Point>(p));
    }
    *out = std::move(converted);
    return true;
}

/// The rest half of a delta-mush deformation: the smoothing table, the
/// border pins, the smoothed rest surface, and the frame transport rest
/// state over it. The inputs the derived state was built from are echoed so
/// a cache can compare candidates by value (see RigExecSkinTopology): the
/// derived state is a pure function of exactly the echo. The smoothing
/// settings are part of it: the posed half smooths with the same mode and
/// per-vertex influence the rest half used.
template <class Point, class Wide, class Settings>
struct RigExecDeltaMushRestData {
    std::vector<Point> rest;
    std::vector<int> counts;
    std::vector<int> indices;
    int iterations = 0;
    RigExecReal step = 0.0;
    bool pinBorders = false;
    RigExecReal distanceWeight = 0.0;
    Settings settings;
    /// Per-vertex (neighbor, edge-distance weight) table.
    std::vector<std::vector<std::pair<int, RigExecReal>>> neighbors;
    std::vector<bool> pinned;
    /// Empty when the settings only smooth.
    std::vector<Point> smoothRest;
    /// Built for the vertex and triangle frame transports only.
    RigExecTransportRestData<Point, Wide> transport;
    /// Per face corner, the triangle a constrained smoothing step sums its
    /// vertex normal over, chosen on the rest points. Empty when the settings
    /// constrain nothing, and when the triangle transport holds the same
    /// table: read it through ConstraintTriangles.
    std::vector<std::array<int, 2>> constraintTriangles;
    const std::vector<std::array<int, 2>> &ConstraintTriangles() const
    {
        return transport.cornerTriangles.empty() ? constraintTriangles
                                                 : transport.cornerTriangles;
    }
    /// The rest-side validation passed; only the posed points and the
    /// displacement are still frame business.
    bool validated = false;
    bool operator==(const RigExecDeltaMushRestData &o) const
    {
        return validated == o.validated && iterations == o.iterations &&
               step == o.step && pinBorders == o.pinBorders &&
               distanceWeight == o.distanceWeight && settings == o.settings &&
               rest == o.rest && counts == o.counts && indices == o.indices;
    }
    bool operator!=(const RigExecDeltaMushRestData &o) const
    {
        return !(*this == o);
    }
};

namespace deltaMushDetail {
// Laplacian relaxation, shared by the rest build and the posed apply:
// smoothing the same input twice must smooth it the same way, which is only
// guaranteed in one definition. A unit influence multiplies the step
// exactly, so the legacy rest-weighted relaxation keeps its bits.
//
// Constrained settings hold each step along the vertex normal of the
// iterate it reads: the unit sum, over the vertex's corners in \p indices,
// of the cross products \p triangles names, as the triangle frame transport
// sums it. The step loses inwardConstraint of its component along that
// normal when it points below the surface and outwardConstraint when above;
// a vertex with no normal moves freely. On a leftHanded mesh that normal
// points below the surface, so the two shares trade places. Unconstrained
// settings read neither list.
template <class Point, class Wide, class Settings>
std::vector<Point>
SmoothWithNeighbors(
    const std::vector<Point> &input,
    const std::vector<std::vector<std::pair<int, RigExecReal>>> &neighbors,
    const std::vector<bool> &pinned, int iterations, RigExecReal step,
    const Settings &settings, const std::vector<int> &indices,
    const std::vector<std::array<int, 2>> &triangles)
{
    std::vector<Wide> current;
    current.reserve(input.size());
    for (const auto &p : input)
        current.push_back(Convert<Wide>(p));
    auto next = current;
    const bool weighted = !settings.smoothWeights.empty();
    const bool constrained = settings.Constrains();
    const RigExecReal against = settings.leftHanded ? settings.outwardConstraint
                                                    : settings.inwardConstraint,
                      along = settings.leftHanded ? settings.inwardConstraint
                                                  : settings.outwardConstraint;
    std::vector<Wide> normals;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        if (constrained) {
            normals.assign(current.size(), Wide(0));
            for (size_t corner = 0; corner < indices.size(); ++corner) {
                normals[indices[corner]] += CornerNormal<Wide>(
                    current, indices[corner], triangles[corner][0],
                    triangles[corner][1]);
            }
        }
        for (size_t i = 0; i < current.size(); ++i) {
            if (pinned[i] || neighbors[i].empty())
                continue;
            const RigExecReal influence =
                weighted ? RigExecReal(settings.smoothWeights[i])
                         : RigExecReal(1.0);
            Wide sum(0);
            RigExecReal total = 0;
            if (settings.smoothing ==
                RigExecDeltaMushSmoothing::LengthWeighted) {
                for (const auto &n : neighbors[i]) {
                    const Wide edge = current[n.first] - current[i];
                    const RigExecReal length = RigExecToReal(edge.GetLength());
                    sum += edge * length;
                    total += length;
                }
                const RigExecReal divisor = total * neighbors[i].size();
                next[i] = current[i];
                if (divisor > std::numeric_limits<float>::epsilon() * 10)
                    next[i] += sum * (2 * step * influence / divisor);
            } else {
                for (const auto &n : neighbors[i]) {
                    const RigExecReal w =
                        settings.smoothing == RigExecDeltaMushSmoothing::Simple
                            ? 1
                            : n.second;
                    sum += current[n.first] * w;
                    total += w;
                }
                if (!constrained) {
                    next[i] = current[i] +
                              step * influence * (sum / total - current[i]);
                    continue;
                }
                Wide move = step * influence * (sum / total - current[i]);
                Wide normal = normals[i];
                if (Normalize(&normal)) {
                    const RigExecReal height = Dot(move, normal);
                    move -= (height < 0 ? against : along) * height * normal;
                }
                next[i] = current[i] + move;
            }
        }
        current.swap(next);
    }
    std::vector<Point> result;
    result.reserve(current.size());
    for (const auto &p : current)
        result.push_back(Convert<Point>(p));
    return result;
}

// The settings' own validation, independent of any mesh.
template <class Settings>
bool
SettingsValid(const Settings &settings, size_t pointCount)
{
    if ((settings.smoothing != RigExecDeltaMushSmoothing::Rest &&
         settings.smoothing != RigExecDeltaMushSmoothing::Simple &&
         settings.smoothing != RigExecDeltaMushSmoothing::LengthWeighted) ||
        (settings.frameTransport != RigExecDeltaMushFrameTransport::Vertex &&
         settings.frameTransport != RigExecDeltaMushFrameTransport::Corner &&
         settings.frameTransport != RigExecDeltaMushFrameTransport::Triangle) ||
        (!settings.smoothWeights.empty() &&
         settings.smoothWeights.size() != pointCount) ||
        settings.edges.size() % 2) {
        return false;
    }
    for (float w : settings.smoothWeights) {
        if (!std::isfinite(w) || w < 0 || w > 1)
            return false;
    }
    return true;
}
} // namespace deltaMushDetail

/// Build the rest half of a delta-mush deformation: validate the
/// rest-side inputs, derive the smoothing table (from the polygon edges,
/// or from the explicit edge pairs, which must include every polygon edge),
/// smooth the rest surface, and build the frame transport rest state over
/// it. The input echo is filled whatever the outcome, so a cache can keep a
/// rejected build as its candidate; the derived state is meaningful only on
/// true. A step outside [0, 1] is refused only for rest-weighted smoothing.
/// Constraints outside [0, 1] are refused, and so are nonzero ones under
/// length-weighted smoothing or under rest-weighted smoothing with a distance
/// weight.
template <class Point, class Wide, class Settings>
bool
RigExecBuildDeltaMushRestData(
    const std::vector<Point> &rest, const std::vector<int> &counts,
    const std::vector<int> &indices, int iterations, RigExecReal step,
    bool pinBorders, RigExecReal distanceWeight, const Settings &settings,
    RigExecDeltaMushRestData<Point, Wide, Settings> *data)
{
    if (!data)
        return false;
    RigExecDeltaMushRestData<Point, Wide, Settings> built;
    built.rest = rest;
    built.counts = counts;
    built.indices = indices;
    built.iterations = iterations;
    built.step = step;
    built.pinBorders = pinBorders;
    built.distanceWeight = distanceWeight;
    built.settings = settings;
    const bool restWeighted =
        settings.smoothing == RigExecDeltaMushSmoothing::Rest;
    if (iterations < 0 || iterations > 1000 || !std::isfinite(step) ||
        (restWeighted && (step < 0 || step > 1)) ||
        !std::isfinite(distanceWeight) || distanceWeight < 0 ||
        distanceWeight > 10 ||
        !deltaMushDetail::SettingsValid(settings, rest.size()) ||
        !deltaMushDetail::ConstraintsValid(settings, distanceWeight)) {
        *data = std::move(built);
        return false;
    }
    for (size_t i = 0; i < rest.size(); ++i) {
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(rest[i][a])) {
                *data = std::move(built);
                return false;
            }
        }
    }
    // Sorted polygon edges with run counts: the same lexicographic order
    // the neighbor pushes below run in. A run of one is a border edge.
    // Connectivity only -- the distance weights stay rest-derived.
    std::vector<std::pair<int, int>> edges;
    size_t offset = 0;
    for (int count : counts) {
        if (count < 3 || size_t(count) > indices.size() - offset) {
            *data = std::move(built);
            return false;
        }
        for (int c = 0; c < count; ++c) {
            int a = indices[offset + c], b = indices[offset + (c + 1) % count];
            if (a < 0 || b < 0 || size_t(a) >= rest.size() ||
                size_t(b) >= rest.size() || a == b) {
                *data = std::move(built);
                return false;
            }
            edges.emplace_back(std::minmax(a, b));
        }
        offset += count;
    }
    std::sort(edges.begin(), edges.end());
    if (offset != indices.size() || (counts.empty() && !rest.empty())) {
        *data = std::move(built);
        return false;
    }
    // Explicit edge pairs replace the polygon edges as the smoothing
    // connectivity; polygon incidence still decides the border pins.
    std::vector<std::pair<int, int>> explicitEdges;
    if (!settings.edges.empty()) {
        explicitEdges.reserve(settings.edges.size() / 2);
        for (size_t i = 0; i < settings.edges.size(); i += 2) {
            const int a = settings.edges[i], b = settings.edges[i + 1];
            if (a < 0 || b < 0 || size_t(a) >= rest.size() ||
                size_t(b) >= rest.size() || a == b) {
                *data = std::move(built);
                return false;
            }
            explicitEdges.emplace_back(std::minmax(a, b));
        }
        std::sort(explicitEdges.begin(), explicitEdges.end());
        if (std::adjacent_find(explicitEdges.begin(), explicitEdges.end()) !=
            explicitEdges.end()) {
            *data = std::move(built);
            return false;
        }
        for (const auto &edge : edges) {
            if (!std::binary_search(explicitEdges.begin(), explicitEdges.end(),
                                    edge)) {
                *data = std::move(built);
                return false;
            }
        }
    }
    if (!iterations || step == 0 || rest.empty()) {
        built.validated = true;
        *data = std::move(built);
        return true;
    }
    built.neighbors.assign(rest.size(), {});
    built.pinned.assign(rest.size(), false);
    const auto connect = [&](int a, int b, size_t polygonUses) {
        if (polygonUses == 1 && pinBorders)
            built.pinned[a] = built.pinned[b] = true;
        RigExecReal length =
            RigExecToReal((deltaMushDetail::Convert<Wide>(rest[a]) -
                           deltaMushDetail::Convert<Wide>(rest[b]))
                              .GetLength());
        RigExecReal w = distanceWeight == 0
                            ? 1
                            : std::pow(std::max(length, kRigExecLengthEpsilon),
                                       -distanceWeight);
        if (!std::isfinite(w))
            return false;
        built.neighbors[a].emplace_back(b, w);
        built.neighbors[b].emplace_back(a, w);
        return true;
    };
    if (explicitEdges.empty()) {
        for (size_t i = 0; i < edges.size();) {
            size_t j = i + 1;
            while (j < edges.size() && edges[j] == edges[i])
                ++j;
            if (!connect(edges[i].first, edges[i].second, j - i)) {
                *data = std::move(built);
                return false;
            }
            i = j;
        }
    } else {
        for (const auto &edge : explicitEdges) {
            const auto uses =
                std::equal_range(edges.begin(), edges.end(), edge);
            if (!connect(edge.first, edge.second,
                         size_t(uses.second - uses.first))) {
                *data = std::move(built);
                return false;
            }
        }
    }
    // One table for both the constrained steps and the triangle transport,
    // which takes it over.
    const bool triangleFrames =
        !settings.onlySmooth &&
        settings.frameTransport == RigExecDeltaMushFrameTransport::Triangle;
    if (settings.Constrains() || triangleFrames)
        built.constraintTriangles =
            deltaMushDetail::CornerTriangles<Point, Wide>(rest, counts,
                                                          indices);
    if (settings.onlySmooth) {
        built.validated = true;
        *data = std::move(built);
        return true;
    }
    built.smoothRest = deltaMushDetail::SmoothWithNeighbors<Point, Wide>(
        rest, built.neighbors, built.pinned, iterations, step, settings,
        indices, built.constraintTriangles);
    if (settings.frameTransport == RigExecDeltaMushFrameTransport::Vertex &&
        !RigExecBuildTransportRestData(built.smoothRest, counts, indices,
                                       &built.transport)) {
        *data = std::move(built);
        return false;
    }
    if (triangleFrames &&
        !RigExecBuildTriangleTransportRestData(
            std::move(built.constraintTriangles), built.smoothRest, counts,
            indices, &built.transport)) {
        *data = std::move(built);
        return false;
    }
    if (triangleFrames)
        built.constraintTriangles.clear();
    built.validated = true;
    *data = std::move(built);
    return true;
}

/// The legacy-settings build.
template <class Point, class Wide>
bool
RigExecBuildDeltaMushRestData(const std::vector<Point> &rest,
                              const std::vector<int> &counts,
                              const std::vector<int> &indices, int iterations,
                              RigExecReal step, bool pinBorders,
                              RigExecReal distanceWeight,
                              RigExecDeltaMushRestData<Point, Wide> *data)
{
    return RigExecBuildDeltaMushRestData<Point, Wide>(
        rest, counts, indices, iterations, step, pinBorders, distanceWeight,
        RigExecDeltaMushSettings(), data);
}

/// Apply a delta-mush deformation with prebuilt rest state: smooth the
/// posed points, transport the rest detail onto them, and add it. The
/// same arithmetic the single-call kernel performs. Invalid rest data, a
/// displacement out of range or a point count other than the rest's fail
/// the call, leaving \p points unchanged. A point whose own result fails (it
/// is not finite, or its frame is degenerate) keeps its entering position
/// and is flagged in \p kept when given; a non-finite entering point fails
/// itself and every point its smoothing reaches. The displacement is limited
/// to [0, 1] only for rest-weighted smoothing.
template <class Point, class Wide, class Settings>
bool
RigExecApplyDeltaMushWithRestData(
    std::vector<Point> *points,
    const RigExecDeltaMushRestData<Point, Wide, Settings> &restData,
    RigExecReal displacement, std::vector<char> *kept = nullptr)
{
    if (!points || !restData.validated)
        return false;
    if (points->size() != restData.rest.size())
        return false;
    const Settings &settings = restData.settings;
    if (!std::isfinite(displacement) ||
        (settings.smoothing == RigExecDeltaMushSmoothing::Rest &&
         (displacement < 0 || displacement > 1)))
        return false;
    const size_t n = points->size();
    if (kept)
        kept->assign(n, 0);
    if (!restData.iterations || restData.step == 0 || restData.rest.empty())
        return true;
    if (restData.neighbors.size() != n || restData.pinned.size() != n ||
        (settings.Constrains() &&
         restData.ConstraintTriangles().size() != restData.indices.size()))
        return false;
    const auto finite = [](const Point &p) {
        return std::isfinite(p[0]) && std::isfinite(p[1]) &&
               std::isfinite(p[2]);
    };
    std::vector<Point> smoothPosed =
        deltaMushDetail::SmoothWithNeighbors<Point, Wide>(
            *points, restData.neighbors, restData.pinned, restData.iterations,
            restData.step, settings, restData.indices,
            restData.ConstraintTriangles());
    if (settings.onlySmooth) {
        for (size_t i = 0; i < n; ++i) {
            if (finite(smoothPosed[i]))
                (*points)[i] = smoothPosed[i];
            else if (kept)
                (*kept)[i] = 1;
        }
        return true;
    }
    if (restData.smoothRest.size() != n)
        return false;
    std::vector<Point> detail(n), rotated;
    for (size_t i = 0; i < n; ++i)
        detail[i] =
            (restData.rest[i] - restData.smoothRest[i]) * float(displacement);
    std::vector<char> failed;
    if (settings.frameTransport == RigExecDeltaMushFrameTransport::Corner) {
        if (!RigExecTransportCornerOffsetsKernel<Point, Wide>(
                restData.smoothRest, smoothPosed, restData.counts,
                restData.indices, detail, &rotated, &failed))
            return false;
    } else {
        if (!restData.transport.Covers(n, restData.indices.size()))
            return false;
        if (!RigExecApplyTransportWithRestData(
                smoothPosed, restData.counts, restData.indices, detail,
                restData.transport, &rotated, &failed))
            return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!failed[i]) {
            smoothPosed[i] += rotated[i];
            if (finite(smoothPosed[i])) {
                (*points)[i] = smoothPosed[i];
                continue;
            }
        }
        if (kept)
            (*kept)[i] = 1;
    }
    return true;
}

/// What RigExecApplyDeltaMushWithRestDataMasked can keep between calls for one
/// mover: the region plan of an active mask, and the result of the last call
/// that succeeded on it. Owned by the caller next to the rest data it was
/// built for (RigExecSurfaceKernelCache resets it with that rest data); a
/// call checks the plan's `rest` and `active` before trusting any of it.
///
/// Copy on write, like the rest of that cache: a call publishes a new Plan or
/// Result by replacing a pointer and never edits one it already published.
/// A program clone's memberwise copy therefore shares both with the original
/// for free, and either side's next call replaces only its own pointers.
template <class Point> struct RigExecDeltaMushMaskMemo {
    /// The region plan: valid for `rest` and exactly this `active` mask,
    /// published once a call with them passed the topology checks.
    struct Plan {
        const void *rest = nullptr;
        std::vector<char> active;
        /// F dilated by one smoothing ring per iteration, ascending.
        std::vector<int> members;
        /// The active vertices' corners (previous, vertex, next) in face
        /// order; built for the corner frame transport only.
        std::vector<std::array<int, 3>> corners;
        /// The active vertices, ascending.
        std::vector<int> activeList;
        /// Every point an active result reads: the members and their
        /// smoothing neighbors, ascending.
        std::vector<int> reads;
    };
    /// The last successful call on `plan`: its displacement, the calling
    /// thread's floating-point control word (the same inputs round and flush
    /// differently under another one), the entering points at the plan's
    /// `reads`, and its results at the plan's `activeList`.
    struct Result {
        RigExecReal displacement = 0;
        uint64_t floatControl = kRigExecUnknownFloatControl;
        std::vector<Point> readPoints;
        std::vector<Point> activeResult;
    };
    std::shared_ptr<const Plan> plan;
    /// Describes `plan`; dropped whenever `plan` is replaced.
    std::shared_ptr<const Result> result;
};

namespace deltaMushDetail {
// Jacobi relaxation of \p points over \p members only, written to their
// entries of \p smoothPosed: the same per-vertex arithmetic as
// SmoothWithNeighbors, frozen elsewhere. A member's next value reads only
// the previous iteration, so each iteration may be split across the members.
// Unconstrained settings only.
template <class Point, class Wide>
void
RelaxMembers(const std::vector<Point> &points,
             const RigExecDeltaMushRestData<Point, Wide> &restData,
             const std::vector<int> &members, const RigExecRangeRunner *ranges,
             std::vector<Point> *smoothPosed)
{
    const size_t n = points.size();
    const RigExecDeltaMushSettings &settings = restData.settings;
    std::vector<Wide> current(n), nextValues;
    for (size_t i = 0; i < n; ++i)
        current[i] = Convert<Wide>(points[i]);
    nextValues = current;
    const bool weighted = !settings.smoothWeights.empty();
    for (int iteration = 0; iteration < restData.iterations; ++iteration) {
        RigExecRunRanges(
            ranges, members.size(), 256, [&](size_t begin, size_t end) {
                for (size_t m = begin; m < end; ++m) {
                    const size_t i = size_t(members[m]);
                    if (restData.pinned[i] || restData.neighbors[i].empty())
                        continue;
                    const RigExecReal influence =
                        weighted ? RigExecReal(settings.smoothWeights[i])
                                 : RigExecReal(1.0);
                    Wide sum(0);
                    RigExecReal total = 0;
                    if (settings.smoothing ==
                        RigExecDeltaMushSmoothing::LengthWeighted) {
                        for (const auto &nb : restData.neighbors[i]) {
                            const Wide edge = current[nb.first] - current[i];
                            const RigExecReal length =
                                RigExecToReal(edge.GetLength());
                            sum += edge * length;
                            total += length;
                        }
                        const RigExecReal divisor =
                            total * restData.neighbors[i].size();
                        nextValues[i] = current[i];
                        if (divisor >
                            std::numeric_limits<float>::epsilon() * 10)
                            nextValues[i] +=
                                sum * (2 * restData.step * influence / divisor);
                    } else {
                        for (const auto &nb : restData.neighbors[i]) {
                            const RigExecReal w =
                                settings.smoothing ==
                                        RigExecDeltaMushSmoothing::Simple
                                    ? 1
                                    : nb.second;
                            sum += current[nb.first] * w;
                            total += w;
                        }
                        nextValues[i] =
                            current[i] + restData.step * influence *
                                             (sum / total - current[i]);
                    }
                }
            });
        current.swap(nextValues);
    }
    for (int vi : members)
        (*smoothPosed)[size_t(vi)] = Convert<Point>(current[size_t(vi)]);
}
} // namespace deltaMushDetail

/// RigExecApplyDeltaMushWithRestData restricted to the vertices flagged in
/// \p active: bit for bit the same result at every active vertex, while every
/// other point is left exactly as it entered. Callers pass the support of the
/// mover envelope, which returns the entering point wherever the weight is
/// zero, so the skipped vertices could never reach the output anyway.
///
/// Why the restriction is exact. An active vertex's result reads its incident
/// faces (corner frames, posed normals, transport neighbor) and the smoothed
/// points of those faces' vertices. Smoothing is a Jacobi relaxation: after k
/// iterations a vertex depends only on vertices within k rings. So smoothing
/// runs on F = every vertex of a face touching an active vertex, dilated by
/// `iterations` rings of the smoothing graph; points outside that region stay
/// frozen, and the error a frozen point introduces travels one ring per
/// iteration, never reaching F. Per-vertex arithmetic is unchanged, and the
/// face and corner accumulations visit the same faces in the same order, so
/// active results match the full kernel exactly. The bitwise equivalence is
/// pinned by testRigExecMath.
///
/// \p ranges may split the per-vertex and per-corner loops across threads;
/// every sum into a vertex still runs in face and corner order, so the result
/// is bitwise the same. \p memo, when given, keeps the region plan of the last
/// mask and the last result: the active results depend only on the rest data,
/// the mask, the displacement, the calling thread's floating-point control
/// state and the entering points the members and their neighbors read, so a
/// call that matches all of them bit for bit returns the remembered results.
/// An eyelid finish reruns for nothing on a mouth edit.
///
/// A point fails alone, as in the full kernel, so an active point's result,
/// kept or not, is the full kernel's.
///
/// A constrained step also reads its vertex's corner triangles, which in a
/// quad reach the vertex opposite, past the smoothing ring: constrained
/// settings smooth every point, through the full kernel's relaxation, and
/// only the transport is restricted.
template <class Point, class Wide>
bool
RigExecApplyDeltaMushWithRestDataMasked(
    std::vector<Point> *points,
    const RigExecDeltaMushRestData<Point, Wide> &restData,
    RigExecReal displacement, const std::vector<char> &active,
    const RigExecRangeRunner *ranges = nullptr,
    RigExecDeltaMushMaskMemo<Point> *memo = nullptr)
{
    if (!points || !restData.validated)
        return false;
    const size_t n = restData.rest.size();
    if (points->size() != n || active.size() != n)
        return false;
    const RigExecDeltaMushSettings &settings = restData.settings;
    if (!std::isfinite(displacement) ||
        (settings.smoothing == RigExecDeltaMushSmoothing::Rest &&
         (displacement < 0 || displacement > 1)))
        return false;
    if (!restData.iterations || restData.step == 0 || restData.rest.empty())
        return true;
    const bool constrained = settings.Constrains();
    if (restData.neighbors.size() != n || restData.pinned.size() != n ||
        (constrained &&
         restData.ConstraintTriangles().size() != restData.indices.size()))
        return false;
    const std::vector<int> &counts = restData.counts;
    const std::vector<int> &indices = restData.indices;
    const bool cornerFrames =
        !settings.onlySmooth &&
        settings.frameTransport == RigExecDeltaMushFrameTransport::Corner;

    using Memo = RigExecDeltaMushMaskMemo<Point>;
    std::shared_ptr<const typename Memo::Plan> planHandle;
    if (memo && memo->plan && memo->plan->rest == &restData &&
        memo->plan->active == active) {
        planHandle = memo->plan;
    } else {
        if (memo) {
            memo->plan.reset();
            memo->result.reset();
        }
        auto built = std::make_shared<typename Memo::Plan>();
        typename Memo::Plan &plan = *built;
        // F: every vertex of a face that touches an active vertex. The rest
        // data's topology is fixed, so a plan that passed these checks once
        // passes them again.
        std::vector<char> region(n, 0);
        std::vector<int> frontier;
        {
            size_t offset = 0;
            for (int count : counts) {
                if (count < 3 || size_t(count) > indices.size() - offset)
                    return false;
                bool touches = false;
                for (int c = 0; c < count; ++c) {
                    const int v = indices[offset + c];
                    if (v < 0 || size_t(v) >= n)
                        return false;
                    touches = touches || active[size_t(v)];
                }
                if (touches) {
                    for (int c = 0; c < count; ++c) {
                        const int v = indices[offset + c];
                        if (!region[size_t(v)]) {
                            region[size_t(v)] = 1;
                            frontier.push_back(v);
                        }
                    }
                }
                offset += size_t(count);
            }
            if (offset != indices.size())
                return false;
        }
        for (size_t i = 0; i < n; ++i)
            if (active[i] && !region[i]) {
                region[i] = 1;
                frontier.push_back(int(i));
            }
        // Constrained, the full relaxation runs: no members, and every point
        // is read.
        if (constrained) {
            frontier.clear();
            region.assign(n, 1);
        }
        // Dilate F by one smoothing ring per iteration.
        plan.members = frontier;
        for (int ring = 0; ring < restData.iterations && !frontier.empty();
             ++ring) {
            std::vector<int> next;
            for (int v : frontier)
                for (const auto &nb : restData.neighbors[size_t(v)])
                    if (!region[size_t(nb.first)]) {
                        region[size_t(nb.first)] = 1;
                        next.push_back(nb.first);
                        plan.members.push_back(nb.first);
                    }
            frontier.swap(next);
        }
        std::sort(plan.members.begin(), plan.members.end());
        if (cornerFrames) {
            size_t offset = 0;
            for (int count : counts) {
                for (int c = 0; c < count; ++c) {
                    const int vertex = indices[offset + c];
                    if (!active[size_t(vertex)])
                        continue;
                    plan.corners.push_back(
                        {indices[offset + (c + count - 1) % count], vertex,
                         indices[offset + (c + 1) % count]});
                }
                offset += size_t(count);
            }
        }
        for (size_t i = 0; i < n; ++i)
            if (active[i])
                plan.activeList.push_back(int(i));
        plan.rest = &restData;
        if (memo) {
            // What the members' smoothing reads: themselves and their
            // neighbors.
            std::vector<char> read(region);
            for (int v : plan.members)
                for (const auto &nb : restData.neighbors[size_t(v)])
                    read[size_t(nb.first)] = 1;
            for (size_t i = 0; i < n; ++i)
                if (read[i])
                    plan.reads.push_back(int(i));
            plan.active = active;
            memo->plan = built;
        }
        planHandle = std::move(built);
    }
    const typename Memo::Plan &plan = *planHandle;
    const std::vector<int> &members = plan.members;
    const uint64_t floatControl = RigExecFloatControlWord();
    if (memo && memo->result && floatControl != kRigExecUnknownFloatControl &&
        memo->result->floatControl == floatControl &&
        !std::memcmp(&memo->result->displacement, &displacement,
                     sizeof(RigExecReal))) {
        const typename Memo::Result &last = *memo->result;
        bool same = last.readPoints.size() == plan.reads.size();
        for (size_t k = 0; same && k < plan.reads.size(); ++k)
            same = !std::memcmp(&(*points)[size_t(plan.reads[k])],
                                &last.readPoints[k], sizeof(Point));
        if (same) {
            for (size_t k = 0; k < plan.activeList.size(); ++k)
                (*points)[size_t(plan.activeList[k])] = last.activeResult[k];
            return true;
        }
    }
    if (memo)
        memo->result.reset();
    // Every successful exit below publishes its inputs and results first, as
    // a new Result.
    const auto remember = [&](const std::vector<Point> &result) {
        if (!memo)
            return;
        auto kept = std::make_shared<typename Memo::Result>();
        kept->readPoints.resize(plan.reads.size());
        for (size_t k = 0; k < plan.reads.size(); ++k)
            kept->readPoints[k] = (*points)[size_t(plan.reads[k])];
        kept->activeResult.resize(plan.activeList.size());
        for (size_t k = 0; k < plan.activeList.size(); ++k)
            kept->activeResult[k] = result[size_t(plan.activeList[k])];
        kept->displacement = displacement;
        kept->floatControl = floatControl;
        memo->result = std::move(kept);
    };

    std::vector<Point> smoothPosed;
    if (constrained) {
        smoothPosed = deltaMushDetail::SmoothWithNeighbors<Point, Wide>(
            *points, restData.neighbors, restData.pinned, restData.iterations,
            restData.step, settings, indices, restData.ConstraintTriangles());
    } else {
        smoothPosed = *points;
        deltaMushDetail::RelaxMembers(*points, restData, members, ranges,
                                      &smoothPosed);
    }
    const auto finitePoint = [](const Point &p) {
        return std::isfinite(p[0]) && std::isfinite(p[1]) &&
               std::isfinite(p[2]);
    };

    if (settings.onlySmooth) {
        // A point whose result is not finite keeps its entering position.
        for (size_t i = 0; i < n; ++i)
            if (active[i] && !finitePoint(smoothPosed[i]))
                smoothPosed[i] = (*points)[i];
        remember(smoothPosed);
        for (size_t i = 0; i < n; ++i)
            if (active[i])
                (*points)[i] = smoothPosed[i];
        return true;
    }
    std::vector<char> failed(n, 0);
    if (restData.smoothRest.size() != n)
        return false;
    const auto detailAt = [&](size_t i) {
        return (restData.rest[i] - restData.smoothRest[i]) *
               float(displacement);
    };
    std::vector<Point> rotated(n, Point(0));
    if (settings.frameTransport == RigExecDeltaMushFrameTransport::Corner) {
        // RigExecTransportCornerOffsetsKernel over the active vertices'
        // corners, in its corner order.
        struct Basis {
            Wide x{0}, y{0}, z{0};
            RigExecReal weight = 0;
        };
        const auto basis = [](const std::vector<Point> &pts, int previous,
                              int vertex, int nextIndex) {
            const auto normalized = [](Wide v) {
                const RigExecReal length = RigExecToReal(v.GetLength());
                return length > 0 ? v / length : Wide(0);
            };
            const Wide before =
                normalized(deltaMushDetail::Convert<Wide>(pts[previous]) -
                           deltaMushDetail::Convert<Wide>(pts[vertex]));
            const Wide after =
                normalized(deltaMushDetail::Convert<Wide>(pts[vertex]) -
                           deltaMushDetail::Convert<Wide>(pts[nextIndex]));
            Basis result;
            bool equal = true;
            for (int a = 0; a < 3; ++a)
                equal = equal && std::abs(before[a] - after[a]) <=
                                     std::numeric_limits<float>::epsilon() * 10;
            if (equal) {
                result.x = Wide(1, 0, 0);
                result.y = Wide(0, 1, 0);
                result.z = Wide(0, 0, 1);
                return result;
            }
            result.z = normalized(deltaMushDetail::Cross(before, after));
            result.x = normalized(before + after);
            result.y = deltaMushDetail::Cross(result.z, result.x);
            result.weight = std::acos(
                std::max(RigExecReal(-1.0),
                         std::min(RigExecReal(1.0),
                                  deltaMushDetail::Dot(before, after))));
            return result;
        };
        // Each corner's two bases depend on that corner alone, so they are
        // built in parallel; every sum into a vertex then runs in the plan's
        // corner order (face order), which keeps its bits.
        const std::vector<std::array<int, 3>> &corners = plan.corners;
        std::vector<Basis> restBasis(corners.size()),
            posedBasis(corners.size());
        RigExecRunRanges(
            ranges, corners.size(), 256, [&](size_t begin, size_t end) {
                for (size_t corner = begin; corner < end; ++corner) {
                    const auto &k = corners[corner];
                    restBasis[corner] =
                        basis(restData.smoothRest, k[0], k[1], k[2]);
                    posedBasis[corner] = basis(smoothPosed, k[0], k[1], k[2]);
                }
            });
        std::vector<RigExecReal> sums(n, 0);
        for (size_t corner = 0; corner < corners.size(); ++corner)
            sums[size_t(corners[corner][1])] += posedBasis[corner].weight;
        // Each corner's rotated detail, weighted by its share of the vertex.
        std::vector<Wide> terms(corners.size(), Wide(0));
        std::vector<char> contributes(corners.size(), 0);
        RigExecRunRanges(
            ranges, corners.size(), 256, [&](size_t begin, size_t end) {
                for (size_t corner = begin; corner < end; ++corner) {
                    const size_t vertex = size_t(corners[corner][1]);
                    const Basis &r = restBasis[corner], &p = posedBasis[corner];
                    if (!(sums[vertex] > 0) || !(p.weight > 0))
                        continue;
                    const Wide delta =
                        deltaMushDetail::Convert<Wide>(detailAt(vertex));
                    terms[corner] = (deltaMushDetail::Dot(delta, r.x) * p.x +
                                     deltaMushDetail::Dot(delta, r.y) * p.y +
                                     deltaMushDetail::Dot(delta, r.z) * p.z) *
                                    (p.weight / sums[vertex]);
                    contributes[corner] = 1;
                }
            });
        std::vector<Wide> result(n, Wide(0));
        for (size_t corner = 0; corner < corners.size(); ++corner)
            if (contributes[corner])
                result[size_t(corners[corner][1])] += terms[corner];
        for (size_t i = 0; i < n; ++i) {
            if (!active[i])
                continue;
            bool finite = true;
            for (int a = 0; a < 3; ++a)
                finite = finite && std::isfinite(result[i][a]);
            if (finite)
                rotated[i] = deltaMushDetail::Convert<Point>(result[i]);
            else
                failed[i] = 1;
        }
    } else {
        // RigExecApplyTransportWithRestData over the active vertices: posed
        // normals from the faces that touch them, in face and corner order.
        const RigExecTransportRestData<Point, Wide> &transport =
            restData.transport;
        if (!transport.Covers(n, indices.size()))
            return false;
        std::vector<Wide> posedNormals(n, Wide(0));
        size_t offset = 0;
        for (int count : counts) {
            bool touches = false;
            for (int c = 0; c < count; ++c)
                touches = touches || active[size_t(indices[offset + c])];
            if (touches && !transport.cornerTriangles.empty()) {
                for (int c = 0; c < count; ++c) {
                    const int v = indices[offset + c];
                    const int a = transport.cornerTriangles[offset + c][0],
                              b = transport.cornerTriangles[offset + c][1];
                    posedNormals[size_t(v)] +=
                        deltaMushDetail::CornerNormal<Wide>(smoothPosed, v, a,
                                                            b);
                }
            } else if (touches) {
                const int origin = indices[offset];
                Wide posedArea(0);
                for (int c = 1; c + 1 < count; ++c) {
                    const int a = indices[offset + c],
                              b = indices[offset + c + 1];
                    posedArea += deltaMushDetail::Cross(
                        deltaMushDetail::Convert<Wide>(smoothPosed[a]) -
                            deltaMushDetail::Convert<Wide>(smoothPosed[origin]),
                        deltaMushDetail::Convert<Wide>(smoothPosed[b]) -
                            deltaMushDetail::Convert<Wide>(
                                smoothPosed[origin]));
                }
                for (int c = 0; c < count; ++c)
                    posedNormals[size_t(indices[offset + c])] += posedArea;
            }
            offset += size_t(count);
        }
        for (size_t i = 0; i < n; ++i) {
            if (!active[i])
                continue;
            const Point delta = detailAt(i);
            if (!finitePoint(smoothPosed[i]) || !finitePoint(delta)) {
                failed[i] = 1;
                continue;
            }
            rotated[i] = delta;
            if (delta == Point(0))
                continue;
            Wide np = posedNormals[i];
            const int neighbor = transport.neighbor[i];
            if (!transport.restOk[i] || !deltaMushDetail::Normalize(&np) ||
                neighbor < 0 || size_t(neighbor) >= n) {
                failed[i] = 1;
                continue;
            }
            const Wide edge =
                deltaMushDetail::Convert<Wide>(smoothPosed[neighbor]) -
                deltaMushDetail::Convert<Wide>(smoothPosed[i]);
            Wide tp = edge - deltaMushDetail::Dot(edge, np) * np;
            if (tp.GetLengthSq() <=
                    edge.GetLengthSq() * kRigExecCollapsedEdgeRatioSq ||
                !deltaMushDetail::Normalize(&tp)) {
                failed[i] = 1;
                continue;
            }
            const Wide bp = deltaMushDetail::Cross(np, tp);
            const Wide d = deltaMushDetail::Convert<Wide>(delta);
            rotated[i] = deltaMushDetail::Convert<Point>(
                deltaMushDetail::Dot(d, transport.tr[i]) * tp +
                deltaMushDetail::Dot(d, transport.br[i]) * bp +
                deltaMushDetail::Dot(d, transport.nr[i]) * np);
            if (!finitePoint(rotated[i]))
                failed[i] = 1;
        }
    }
    // A point whose result fails keeps its entering position, as in the full
    // kernel.
    for (size_t i = 0; i < n; ++i) {
        if (!active[i])
            continue;
        if (!failed[i]) {
            smoothPosed[i] += rotated[i];
            if (finitePoint(smoothPosed[i]))
                continue;
        }
        smoothPosed[i] = (*points)[i];
    }
    remember(smoothPosed);
    for (size_t i = 0; i < n; ++i)
        if (active[i])
            (*points)[i] = smoothPosed[i];
    return true;
}

/// Whether a host may substitute RigExecApplyDeltaMushWithRestDataMasked for
/// the full kernel: every point fails alone (it keeps its entering
/// position), so the masked result at an active vertex is the full kernel's
/// whenever the rest data is valid.
template <class Point, class Wide>
bool
RigExecDeltaMushMaskPreservesVerdict(
    const std::vector<Point> &points,
    const RigExecDeltaMushRestData<Point, Wide> &restData,
    RigExecReal displacement, const RigExecRangeRunner *ranges = nullptr)
{
    (void)points;
    (void)displacement;
    (void)ranges;
    return restData.validated;
}

template <class Point, class Wide, class Settings = RigExecDeltaMushSettings>
bool
RigExecApplyDeltaMushKernel(
    std::vector<Point> *points, const std::vector<Point> &rest,
    const std::vector<int> &counts, const std::vector<int> &indices,
    int iterations, RigExecReal step, bool pinBorders,
    RigExecReal distanceWeight, RigExecReal displacement,
    const Settings &settings = Settings(), std::vector<char> *kept = nullptr)
{
    if (!points || points->size() != rest.size())
        return false;
    RigExecDeltaMushRestData<Point, Wide, Settings> restData;
    if (!RigExecBuildDeltaMushRestData(rest, counts, indices, iterations, step,
                                       pinBorders, distanceWeight, settings,
                                       &restData)) {
        return false;
    }
    return RigExecApplyDeltaMushWithRestData(points, restData, displacement,
                                             kept);
}

namespace deltaMushDetail {
// The computation-to-target map's own validation: finite, affine up to
// computed roundoff, and invertible.
template <class Matrix>
bool
ComputationMapValid(const Matrix &computationToTarget)
{
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            if (!std::isfinite(computationToTarget[row][col]))
                return false;
    return !(
        std::abs(computationToTarget[0][3]) > kRigExecAffineColumnTolerance ||
        std::abs(computationToTarget[1][3]) > kRigExecAffineColumnTolerance ||
        std::abs(computationToTarget[2][3]) > kRigExecAffineColumnTolerance ||
        std::abs(computationToTarget[3][3] - 1) >
            kRigExecAffineColumnTolerance ||
        std::abs(computationToTarget.GetDeterminant()) <
            kRigExecSingularMatrixDeterminant);
}

// Runs \p apply(local, kept) on \p points carried into computation space by
// the inverse of the canonicalized row-vector affine map, then carries the
// result back. A point the kernel kept, or whose result does not carry back
// finite, keeps its entering bytes.
template <class Point, class Wide, class Matrix, class Apply>
bool
ApplyInComputationSpace(std::vector<Point> *points,
                        const Matrix &computationToTarget, Apply &&apply)
{
    Matrix affine = computationToTarget;
    affine[0][3] = affine[1][3] = affine[2][3] = 0;
    affine[3][3] = 1;
    Matrix targetToComputation = affine.GetInverse();
    targetToComputation[0][3] = targetToComputation[1][3] =
        targetToComputation[2][3] = 0;
    targetToComputation[3][3] = 1;
    auto local = *points;
    for (auto &p : local)
        p = Convert<Point>(
            targetToComputation.TransformAffine(Convert<Wide>(p)));
    std::vector<char> kept;
    if (!apply(&local, &kept))
        return false;
    for (size_t i = 0; i < local.size(); ++i) {
        if (i < kept.size() && kept[i])
            continue;
        const Point back =
            Convert<Point>(affine.TransformAffine(Convert<Wide>(local[i])));
        if (std::isfinite(back[0]) && std::isfinite(back[1]) &&
            std::isfinite(back[2]))
            (*points)[i] = back;
    }
    return true;
}
} // namespace deltaMushDetail

/// Row-vector affine adapter. Reference points are already in computation
/// space; the identity map runs the plain kernel, bit for bit.
template <class Point, class Wide, class Matrix, class Settings>
bool
RigExecApplyDeltaMushInSpaceKernel(
    std::vector<Point> *points, const std::vector<Point> &rest,
    const std::vector<int> &counts, const std::vector<int> &indices,
    int iterations, RigExecReal step, bool pinBorders,
    RigExecReal distanceWeight, RigExecReal displacement,
    const Settings &settings, const Matrix &computationToTarget)
{
    if (!points || !deltaMushDetail::ComputationMapValid(computationToTarget))
        return false;
    if (computationToTarget == Matrix(1))
        return RigExecApplyDeltaMushKernel<Point, Wide>(
            points, rest, counts, indices, iterations, step, pinBorders,
            distanceWeight, displacement, settings);
    return deltaMushDetail::ApplyInComputationSpace<Point, Wide>(
        points, computationToTarget,
        [&](std::vector<Point> *local, std::vector<char> *kept) {
            return RigExecApplyDeltaMushKernel<Point, Wide>(
                local, rest, counts, indices, iterations, step, pinBorders,
                distanceWeight, displacement, settings, kept);
        });
}

/// RigExecApplyDeltaMushInSpaceKernel over prebuilt rest state: the same
/// arithmetic and failure conditions.
template <class Point, class Wide, class Matrix>
bool
RigExecApplyDeltaMushInSpaceWithRestData(
    std::vector<Point> *points,
    const RigExecDeltaMushRestData<Point, Wide> &restData,
    RigExecReal displacement, const Matrix &computationToTarget)
{
    if (!points || !deltaMushDetail::ComputationMapValid(computationToTarget))
        return false;
    if (computationToTarget == Matrix(1))
        return RigExecApplyDeltaMushWithRestData(points, restData,
                                                 displacement);
    return deltaMushDetail::ApplyInComputationSpace<Point, Wide>(
        points, computationToTarget,
        [&](std::vector<Point> *local, std::vector<char> *kept) {
            return RigExecApplyDeltaMushWithRestData(local, restData,
                                                     displacement, kept);
        });
}

/// The region RigExecApplyDeltaMushWithRestDataMasked reads for one vertex
/// group [begin, end) as its active set, compiled to local indices: `reads`
/// lists, ascending, every point the group's results read (the members and
/// their smoothing neighbors); every other table indexes into it.
template <class Point> struct RigExecDeltaMushGroupPlan {
    size_t begin = 0, end = 0;
    std::vector<int> reads;
    /// The members (F dilated by `iterations` smoothing rings), ascending.
    std::vector<int> members;
    /// A point the smoothing moves: its local index and its neighbors,
    /// ringIndex and ringWeight [ringBegin, ringEnd) in order.
    struct Smoothed {
        int point = 0, ringBegin = 0, ringEnd = 0;
        RigExecReal influence = 1;
        /// One over the sum of the ring's weights. Multiplying by it gives the
        /// bits dividing by the sum did, because dividing a vector by a
        /// number multiplies by that same reciprocal (RrVec3T and GfVec3d both).
        /// Were that to become a true division, this must divide as well.
        double inverseTotal = 1;
    };
    /// The members that are not pinned and have neighbors, ascending.
    std::vector<Smoothed> smoothed;
    /// The neighbors' local indices and smoothing weights.
    std::vector<int> ringIndex;
    std::vector<RigExecReal> ringWeight;
    /// Per group point, its local index.
    std::vector<int> active;
    /// Vertex and triangle transport: the faces touching the group in face
    /// order, their corners local, and per group point its transport
    /// neighbor (-1 when it lies outside the table).
    std::vector<int> faceCounts, faceCorners, transportNeighbor;
    /// Triangle transport: per entry of faceCorners, its corner triangle,
    /// local.
    std::vector<std::array<int, 2>> faceTriangles;
    /// Corner transport: the group points' corners (previous, vertex, next)
    /// in face order, local and global.
    std::vector<std::array<int, 3>> corners, cornerGlobals;
};

/// The points vertex group [begin, end) of a delta mush over \p restData
/// reads, ascending (the masked kernel's region for the group and the
/// smoothing neighbors of its members), and in \p members the members;
/// false for a topology the rest data's builder would refuse. Under
/// constrained settings that is every point, whatever the group.
template <class Point, class Wide>
bool
RigExecDeltaMushGroupReads(
    const RigExecDeltaMushRestData<Point, Wide> &restData, size_t begin,
    size_t end, std::vector<int> *reads, std::vector<int> *members = nullptr)
{
    const size_t n = restData.rest.size();
    const std::vector<int> &counts = restData.counts;
    const std::vector<int> &indices = restData.indices;
    reads->clear();
    if (begin > end || end > n)
        return false;
    std::vector<char> region(n, 0);
    std::vector<int> frontier;
    size_t offset = 0;
    for (int count : counts) {
        if (count < 3 || size_t(count) > indices.size() - offset)
            return false;
        bool touches = false;
        for (int c = 0; c < count; ++c) {
            const int v = indices[offset + c];
            if (v < 0 || size_t(v) >= n)
                return false;
            touches = touches || (size_t(v) >= begin && size_t(v) < end);
        }
        if (touches)
            for (int c = 0; c < count; ++c) {
                const int v = indices[offset + c];
                if (!region[size_t(v)]) {
                    region[size_t(v)] = 1;
                    frontier.push_back(v);
                }
            }
        offset += size_t(count);
    }
    if (offset != indices.size())
        return false;
    const bool whole = restData.settings.Constrains();
    for (size_t i = whole ? 0 : begin; i < (whole ? n : end); ++i)
        if (!region[i]) {
            region[i] = 1;
            frontier.push_back(int(i));
        }
    std::vector<int> grown = frontier;
    const bool smooths = restData.iterations && restData.step != 0 &&
                         restData.neighbors.size() == n;
    for (int ring = 0;
         smooths && ring < restData.iterations && !frontier.empty(); ++ring) {
        std::vector<int> next;
        for (int v : frontier)
            for (const auto &nb : restData.neighbors[size_t(v)])
                if (!region[size_t(nb.first)]) {
                    region[size_t(nb.first)] = 1;
                    next.push_back(nb.first);
                    grown.push_back(nb.first);
                }
        frontier.swap(next);
    }
    std::sort(grown.begin(), grown.end());
    std::vector<char> read(region);
    if (smooths)
        for (int v : grown)
            for (const auto &nb : restData.neighbors[size_t(v)])
                read[size_t(nb.first)] = 1;
    for (size_t i = 0; i < n; ++i)
        if (read[i])
            reads->push_back(int(i));
    if (members)
        *members = std::move(grown);
    return true;
}

/// Compiles \p plan for vertex group [begin, end) of \p restData; false (an
/// empty plan) for a topology the rest data's builder would refuse.
template <class Point, class Wide>
bool
RigExecBuildDeltaMushGroupPlan(
    const RigExecDeltaMushRestData<Point, Wide> &restData, size_t begin,
    size_t end, RigExecDeltaMushGroupPlan<Point> *plan)
{
    *plan = RigExecDeltaMushGroupPlan<Point>();
    std::vector<int> members;
    if (!RigExecDeltaMushGroupReads(restData, begin, end, &plan->reads,
                                    &members))
        return false;
    const auto local = [&](int global) {
        const auto it =
            std::lower_bound(plan->reads.begin(), plan->reads.end(), global);
        return it != plan->reads.end() && *it == global
                   ? int(it - plan->reads.begin())
                   : -1;
    };
    const bool smooths = restData.iterations && restData.step != 0 &&
                         restData.neighbors.size() == restData.rest.size() &&
                         restData.pinned.size() == restData.rest.size();
    const bool simple =
        restData.settings.smoothing == RigExecDeltaMushSmoothing::Simple;
    const std::vector<float> &smoothWeights = restData.settings.smoothWeights;
    for (int v : members) {
        plan->members.push_back(local(v));
        if (!smooths || restData.pinned[size_t(v)] ||
            restData.neighbors[size_t(v)].empty())
            continue;
        typename RigExecDeltaMushGroupPlan<Point>::Smoothed point;
        point.point = plan->members.back();
        point.ringBegin = int(plan->ringIndex.size());
        if (!smoothWeights.empty())
            point.influence = RigExecReal(smoothWeights[size_t(v)]);
        RigExecReal total = 0;
        for (const auto &nb : restData.neighbors[size_t(v)]) {
            const RigExecReal weight = simple ? RigExecReal(1) : nb.second;
            plan->ringIndex.push_back(local(nb.first));
            plan->ringWeight.push_back(weight);
            total += weight;
        }
        point.inverseTotal = 1.0 / total;
        point.ringEnd = int(plan->ringIndex.size());
        plan->smoothed.push_back(point);
    }
    for (size_t i = begin; i < end; ++i)
        plan->active.push_back(local(int(i)));
    const std::vector<int> &counts = restData.counts;
    const std::vector<int> &indices = restData.indices;
    const RigExecDeltaMushSettings &settings = restData.settings;
    if (!settings.onlySmooth &&
        settings.frameTransport == RigExecDeltaMushFrameTransport::Corner) {
        size_t offset = 0;
        for (int count : counts) {
            for (int c = 0; c < count; ++c) {
                const int vertex = indices[offset + c];
                if (size_t(vertex) < begin || size_t(vertex) >= end)
                    continue;
                const int previous = indices[offset + (c + count - 1) % count];
                const int next = indices[offset + (c + 1) % count];
                plan->cornerGlobals.push_back({previous, vertex, next});
                plan->corners.push_back(
                    {local(previous), local(vertex), local(next)});
            }
            offset += size_t(count);
        }
    } else if (!settings.onlySmooth) {
        const RigExecTransportRestData<Point, Wide> &transport =
            restData.transport;
        const bool triangles =
            transport.cornerTriangles.size() == indices.size() &&
            !indices.empty();
        size_t offset = 0;
        for (int count : counts) {
            bool touches = false;
            for (int c = 0; c < count; ++c) {
                const size_t v = size_t(indices[offset + c]);
                touches = touches || (v >= begin && v < end);
            }
            if (touches) {
                plan->faceCounts.push_back(count);
                for (int c = 0; c < count; ++c) {
                    plan->faceCorners.push_back(local(indices[offset + c]));
                    if (triangles)
                        plan->faceTriangles.push_back(
                            {local(transport.cornerTriangles[offset + c][0]),
                             local(transport.cornerTriangles[offset + c][1])});
                }
            }
            offset += size_t(count);
        }
        for (size_t i = begin; i < end; ++i) {
            const int neighbor =
                i < transport.neighbor.size() ? transport.neighbor[i] : -1;
            plan->transportNeighbor.push_back(
                neighbor < 0 || size_t(neighbor) >= restData.rest.size()
                    ? -1
                    : local(neighbor));
        }
    }
    plan->begin = begin;
    plan->end = end;
    return true;
}

/// What one vertex group's delta mush steps reuse between runs: its plan, the
/// rest data it was built for (held, so a rebuilt rest data never matches a
/// stale plan by address) and the scratch its run fills. Only that group's
/// step touches it.
template <class Point, class Wide> struct RigExecDeltaMushGroupState {
    std::shared_ptr<const RigExecDeltaMushRestData<Point, Wide>> rest;
    std::shared_ptr<const RigExecDeltaMushGroupPlan<Point>> plan;
    std::vector<Point> in, smoothPosed;
    std::vector<Wide> current, next, posedNormals;
};

namespace deltaMushDetail {
// RelaxMembers over a group plan's local tables: \p in holds the points the
// plan reads.
template <class Point, class Wide>
void
RelaxGroupMembers(const std::vector<Point> &in,
                  const RigExecDeltaMushRestData<Point, Wide> &restData,
                  const RigExecDeltaMushGroupPlan<Point> &plan,
                  RigExecDeltaMushGroupState<Point, Wide> *state,
                  std::vector<Point> *smoothPosed)
{
    const size_t m = in.size();
    const RigExecDeltaMushSettings &settings = restData.settings;
    std::vector<Wide> &current = state->current, &nextValues = state->next;
    current.resize(m);
    for (size_t l = 0; l < m; ++l)
        current[l] = Convert<Wide>(in[l]);
    nextValues = current;
    using Scalar = typename Wide::ScalarType;
    const int *ringIndex = plan.ringIndex.data();
    const RigExecReal *ringWeight = plan.ringWeight.data();
    const bool lengthWeighted =
        settings.smoothing == RigExecDeltaMushSmoothing::LengthWeighted;
    for (int iteration = 0; iteration < restData.iterations; ++iteration) {
        const Wide *from = current.data();
        Wide *to = nextValues.data();
        if (lengthWeighted) {
            for (const auto &point : plan.smoothed) {
                const Wide entering = from[point.point];
                Wide sum(0);
                RigExecReal total = 0;
                for (int nb = point.ringBegin; nb < point.ringEnd; ++nb) {
                    const Wide edge = from[ringIndex[nb]] - entering;
                    const RigExecReal length = RigExecToReal(edge.GetLength());
                    sum += edge * length;
                    total += length;
                }
                const RigExecReal divisor =
                    total * size_t(point.ringEnd - point.ringBegin);
                to[point.point] = entering;
                if (divisor > std::numeric_limits<float>::epsilon() * 10)
                    to[point.point] +=
                        sum * (2 * restData.step * point.influence / divisor);
            }
        } else {
            for (const auto &point : plan.smoothed) {
                // By component: a vector times a weight goes through double,
                // which rounds to these same products.
                Scalar x = 0, y = 0, z = 0;
                for (int nb = point.ringBegin; nb < point.ringEnd; ++nb) {
                    const Wide &p = from[ringIndex[nb]];
                    const Scalar w = Scalar(ringWeight[nb]);
                    x += p[0] * w;
                    y += p[1] * w;
                    z += p[2] * w;
                }
                const Wide sum(x, y, z);
                const Wide entering = from[point.point];
                to[point.point] =
                    entering + restData.step * point.influence *
                                   (sum * point.inverseTotal - entering);
            }
        }
        current.swap(nextValues);
    }
    for (int l : plan.members)
        (*smoothPosed)[size_t(l)] = Convert<Point>(current[size_t(l)]);
}
} // namespace deltaMushDetail

/// Vertex group [begin, end) of RigExecApplyDeltaMushInSpaceWithRestData's
/// result over the points \p groups holds, bit for bit, written to
/// out[i - begin]: the masked kernel's region arithmetic over the group's
/// plan (built into \p state when it is not this rest data's). A point whose
/// result fails keeps its entering position. False, \p out unspecified, for
/// what fails the whole kernel (invalid rest data, a displacement out of
/// range, a computation map that is not valid) or a point of the region in
/// a group \p groups does not hold.
template <class Point, class Wide, class Matrix>
bool
RigExecApplyDeltaMushGroup(
    const std::shared_ptr<const RigExecDeltaMushRestData<Point, Wide>>
        &restHandle,
    RigExecReal displacement, const Matrix &computationToTarget,
    const RigExecGroupPoints<Point> &groups, size_t begin, size_t end,
    Point *out, RigExecDeltaMushGroupState<Point, Wide> *state)
{
    if (!restHandle || !state)
        return false;
    const RigExecDeltaMushRestData<Point, Wide> &restData = *restHandle;
    if (!restData.validated || begin > end || end > restData.rest.size())
        return false;
    const RigExecDeltaMushSettings &settings = restData.settings;
    if (!std::isfinite(displacement) ||
        (settings.smoothing == RigExecDeltaMushSmoothing::Rest &&
         (displacement < 0 || displacement > 1)))
        return false;
    const bool mapped = !(computationToTarget == Matrix(1));
    if (mapped && !deltaMushDetail::ComputationMapValid(computationToTarget))
        return false;
    const size_t n = end - begin;
    for (size_t k = 0; k < n; ++k) {
        const Point *p = groups.At(begin + k);
        if (!p)
            return false;
        out[k] = *p;
    }
    const bool smooths =
        restData.iterations && restData.step != 0 && !restData.rest.empty();
    const bool constrained = settings.Constrains();
    if (smooths &&
        (restData.neighbors.size() != restData.rest.size() ||
         restData.pinned.size() != restData.rest.size() ||
         (constrained &&
          restData.ConstraintTriangles().size() != restData.indices.size()) ||
         (!settings.onlySmooth &&
          restData.smoothRest.size() != restData.rest.size()) ||
         (!settings.onlySmooth &&
          settings.frameTransport != RigExecDeltaMushFrameTransport::Corner &&
          !restData.transport.Covers(restData.rest.size(),
                                     restData.indices.size())))) {
        return false;
    }
    if (!smooths && !mapped)
        return true;
    if (!state->plan || state->rest != restHandle ||
        state->plan->begin != begin || state->plan->end != end) {
        state->plan.reset();
        state->rest.reset();
        auto built = std::make_shared<RigExecDeltaMushGroupPlan<Point>>();
        if (!RigExecBuildDeltaMushGroupPlan(restData, begin, end, built.get()))
            return false;
        state->plan = std::move(built);
        state->rest = restHandle;
    }
    const RigExecDeltaMushGroupPlan<Point> &plan = *state->plan;
    const size_t m = plan.reads.size();
    // The region's entering points, carried into computation space as
    // ApplyInComputationSpace carries them.
    Matrix affine = computationToTarget, targetToComputation(1);
    if (mapped) {
        affine[0][3] = affine[1][3] = affine[2][3] = 0;
        affine[3][3] = 1;
        targetToComputation = affine.GetInverse();
        targetToComputation[0][3] = targetToComputation[1][3] =
            targetToComputation[2][3] = 0;
        targetToComputation[3][3] = 1;
    }
    std::vector<Point> &in = state->in;
    in.resize(m);
    for (size_t l = 0; l < m; ++l) {
        const Point *p = groups.At(size_t(plan.reads[l]));
        if (!p)
            return false;
        in[l] = mapped ? deltaMushDetail::Convert<Point>(
                             targetToComputation.TransformAffine(
                                 deltaMushDetail::Convert<Wide>(*p)))
                       : *p;
    }
    const auto finitePoint = [](const Point &p) {
        return std::isfinite(p[0]) && std::isfinite(p[1]) &&
               std::isfinite(p[2]);
    };
    // Carries group point k's computation-space result back; one that does
    // not carry back finite keeps its entering bytes (out[k] already).
    const auto publish = [&](size_t k, const Point &result) {
        if (!mapped) {
            out[k] = result;
            return;
        }
        const Point back = deltaMushDetail::Convert<Point>(
            affine.TransformAffine(deltaMushDetail::Convert<Wide>(result)));
        if (finitePoint(back))
            out[k] = back;
    };
    if (!smooths) {
        for (size_t k = 0; k < n; ++k)
            publish(k, in[size_t(plan.active[k])]);
        return true;
    }
    // Constrained, the plan reads every point and the full kernel's
    // relaxation runs over them.
    std::vector<Point> &smoothPosed = state->smoothPosed;
    if (constrained) {
        smoothPosed = deltaMushDetail::SmoothWithNeighbors<Point, Wide>(
            in, restData.neighbors, restData.pinned, restData.iterations,
            restData.step, settings, restData.indices,
            restData.ConstraintTriangles());
    } else {
        smoothPosed = in;
        deltaMushDetail::RelaxGroupMembers(in, restData, plan, state,
                                           &smoothPosed);
    }
    if (settings.onlySmooth) {
        for (size_t k = 0; k < n; ++k) {
            const Point &p = smoothPosed[size_t(plan.active[k])];
            if (finitePoint(p))
                publish(k, p);
        }
        return true;
    }
    const auto detailAt = [&](size_t i) {
        return (restData.rest[i] - restData.smoothRest[i]) *
               float(displacement);
    };
    if (settings.frameTransport == RigExecDeltaMushFrameTransport::Corner) {
        struct Basis {
            Wide x{0}, y{0}, z{0};
            RigExecReal weight = 0;
        };
        const auto basis = [](const Point &previous, const Point &vertex,
                              const Point &following) {
            const auto normalized = [](Wide v) {
                const RigExecReal length = RigExecToReal(v.GetLength());
                return length > 0 ? v / length : Wide(0);
            };
            const Wide before =
                normalized(deltaMushDetail::Convert<Wide>(previous) -
                           deltaMushDetail::Convert<Wide>(vertex));
            const Wide after =
                normalized(deltaMushDetail::Convert<Wide>(vertex) -
                           deltaMushDetail::Convert<Wide>(following));
            Basis result;
            bool equal = true;
            for (int a = 0; a < 3; ++a)
                equal = equal && std::abs(before[a] - after[a]) <=
                                     std::numeric_limits<float>::epsilon() * 10;
            if (equal) {
                result.x = Wide(1, 0, 0);
                result.y = Wide(0, 1, 0);
                result.z = Wide(0, 0, 1);
                return result;
            }
            result.z = normalized(deltaMushDetail::Cross(before, after));
            result.x = normalized(before + after);
            result.y = deltaMushDetail::Cross(result.z, result.x);
            result.weight = std::acos(
                std::max(-RigExecReal(1.0),
                         std::min(RigExecReal(1.0),
                                  deltaMushDetail::Dot(before, after))));
            return result;
        };
        std::vector<RigExecReal> sums(n, 0);
        std::vector<Basis> restBasis(plan.corners.size()),
            posedBasis(plan.corners.size());
        for (size_t corner = 0; corner < plan.corners.size(); ++corner) {
            const auto &g = plan.cornerGlobals[corner];
            const auto &k = plan.corners[corner];
            restBasis[corner] = basis(restData.smoothRest[size_t(g[0])],
                                      restData.smoothRest[size_t(g[1])],
                                      restData.smoothRest[size_t(g[2])]);
            posedBasis[corner] =
                basis(smoothPosed[size_t(k[0])], smoothPosed[size_t(k[1])],
                      smoothPosed[size_t(k[2])]);
            sums[size_t(g[1]) - begin] += posedBasis[corner].weight;
        }
        std::vector<Wide> result(n, Wide(0));
        for (size_t corner = 0; corner < plan.corners.size(); ++corner) {
            const size_t vertex = size_t(plan.cornerGlobals[corner][1]);
            const size_t k = vertex - begin;
            const Basis &r = restBasis[corner], &p = posedBasis[corner];
            if (!(sums[k] > 0) || !(p.weight > 0))
                continue;
            const Wide delta = deltaMushDetail::Convert<Wide>(detailAt(vertex));
            result[k] += (deltaMushDetail::Dot(delta, r.x) * p.x +
                          deltaMushDetail::Dot(delta, r.y) * p.y +
                          deltaMushDetail::Dot(delta, r.z) * p.z) *
                         (p.weight / sums[k]);
        }
        for (size_t k = 0; k < n; ++k) {
            const Wide &r = result[k];
            if (!(std::isfinite(r[0]) && std::isfinite(r[1]) &&
                  std::isfinite(r[2])))
                continue;
            Point p = smoothPosed[size_t(plan.active[k])];
            p += deltaMushDetail::Convert<Point>(r);
            if (finitePoint(p))
                publish(k, p);
        }
        return true;
    }
    // Vertex and triangle transport: posed normals from the faces touching
    // the group.
    const RigExecTransportRestData<Point, Wide> &transport = restData.transport;
    std::vector<Wide> &posedNormals = state->posedNormals;
    posedNormals.assign(m, Wide(0));
    size_t offset = 0;
    for (int count : plan.faceCounts) {
        if (!plan.faceTriangles.empty()) {
            for (int c = 0; c < count; ++c) {
                const size_t v = size_t(plan.faceCorners[offset + c]);
                const size_t a = size_t(plan.faceTriangles[offset + c][0]),
                             b = size_t(plan.faceTriangles[offset + c][1]);
                posedNormals[v] +=
                    deltaMushDetail::CornerNormal<Wide>(smoothPosed, v, a, b);
            }
            offset += size_t(count);
            continue;
        }
        const int origin = plan.faceCorners[offset];
        Wide posedArea(0);
        for (int c = 1; c + 1 < count; ++c) {
            const int a = plan.faceCorners[offset + c],
                      b = plan.faceCorners[offset + c + 1];
            posedArea += deltaMushDetail::Cross(
                deltaMushDetail::Convert<Wide>(smoothPosed[size_t(a)]) -
                    deltaMushDetail::Convert<Wide>(smoothPosed[size_t(origin)]),
                deltaMushDetail::Convert<Wide>(smoothPosed[size_t(b)]) -
                    deltaMushDetail::Convert<Wide>(
                        smoothPosed[size_t(origin)]));
        }
        for (int c = 0; c < count; ++c)
            posedNormals[size_t(plan.faceCorners[offset + c])] += posedArea;
        offset += size_t(count);
    }
    for (size_t k = 0; k < n; ++k) {
        const size_t i = begin + k;
        const size_t l = size_t(plan.active[k]);
        const Point delta = detailAt(i);
        if (!finitePoint(smoothPosed[l]) || !finitePoint(delta))
            continue;
        Point rotated = delta;
        if (!(delta == Point(0))) {
            Wide np = posedNormals[l];
            const int neighbor = plan.transportNeighbor[k];
            if (!transport.restOk[i] || !deltaMushDetail::Normalize(&np) ||
                neighbor < 0)
                continue;
            const Wide edge =
                deltaMushDetail::Convert<Wide>(smoothPosed[size_t(neighbor)]) -
                deltaMushDetail::Convert<Wide>(smoothPosed[l]);
            Wide tp = edge - deltaMushDetail::Dot(edge, np) * np;
            if (tp.GetLengthSq() <=
                    edge.GetLengthSq() * kRigExecCollapsedEdgeRatioSq ||
                !deltaMushDetail::Normalize(&tp))
                continue;
            const Wide bp = deltaMushDetail::Cross(np, tp);
            const Wide d = deltaMushDetail::Convert<Wide>(delta);
            rotated = deltaMushDetail::Convert<Point>(
                deltaMushDetail::Dot(d, transport.tr[i]) * tp +
                deltaMushDetail::Dot(d, transport.br[i]) * bp +
                deltaMushDetail::Dot(d, transport.nr[i]) * np);
            if (!finitePoint(rotated))
                continue;
        }
        Point p = smoothPosed[l];
        p += rotated;
        if (finitePoint(p))
            publish(k, p);
    }
    return true;
}

} // namespace rigExec
#endif
