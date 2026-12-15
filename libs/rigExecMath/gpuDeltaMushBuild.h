// Builds a delta mush's device layout (gpuDeltaMushProgram.h) from the rest
// half the CPU kernel builds (deltaMushKernel.h): the tables hold that rest
// data's own smoothing table, pins, constraints and transport frames, so the
// passes smooth and transport exactly what the kernel does. Apart from the program header
// because it reads the kernel's types, which the device kernels do not.
#ifndef RIGEXEC_MATH_GPU_DELTA_MUSH_BUILD_H
#define RIGEXEC_MATH_GPU_DELTA_MUSH_BUILD_H

#include "rigExecMath/deltaMushKernel.h"
#include "rigExecMath/epsilons.h"
#include "rigExecMath/gpuDeltaMushProgram.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace rigExec {

/// Fills \p layout with the passes of RigExecApplyDeltaMushWithRestData over
/// \p restData at \p displacement, blended by \p envelope (one weight per
/// point, or null at full strength). False, with \p why, for what the passes
/// do not run: rest data or a displacement the kernel refuses, which fail the
/// CPU op and are its to report, the corner frame transport, whose
/// per-corner angle weights no vertex frame holds, and constrained steps
/// under the vertex frame transport, whose Newell normal is not the one the
/// steps are held along: a vertex has one row of terms.
template <class Point, class Wide>
bool
RigExecBuildGpuDeltaMushLayout(
    const RigExecDeltaMushRestData<Point, Wide> &restData,
    RigExecReal displacement, const float *envelope,
    RigExecGpuDeltaMushLayout *layout, const char **why = nullptr)
{
    const auto fail = [why](const char *text) {
        if (why)
            *why = text;
        return false;
    };
    const RigExecDeltaMushSettings &settings = restData.settings;
    const size_t n = restData.rest.size();
    if (!layout || !restData.validated || !std::isfinite(displacement) ||
        (settings.smoothing == RigExecDeltaMushSmoothing::Rest &&
         (displacement < 0 || displacement > 1)))
        return fail("delta mush rest data");
    if (n > size_t(std::numeric_limits<int32_t>::max()) / 3)
        return fail("delta mush point count");
    RigExecGpuDeltaMushLayout built;
    RigExecGpuDeltaMushUniforms &t = built.tables;
    t.pointCount = int32_t(n);
    t.collapsedEdgeRatioSq = float(kRigExecCollapsedEdgeRatioSq);
    // The kernel returns its points untouched here, whatever else is set.
    if (!restData.iterations || restData.step == 0 || n == 0) {
        *layout = std::move(built);
        return true;
    }
    const bool restores = !settings.onlySmooth;
    if (restores &&
        settings.frameTransport == RigExecDeltaMushFrameTransport::Corner)
        return fail("corner frame transport");
    if (restData.neighbors.size() != n || restData.pinned.size() != n ||
        (restores && (restData.smoothRest.size() != n ||
                      !restData.transport.Covers(n, restData.indices.size()))))
        return fail("delta mush rest data");
    const bool constrained = settings.Constrains();
    if (constrained &&
        restData.ConstraintTriangles().size() != restData.indices.size())
        return fail("delta mush rest data");
    if (constrained && restores && restData.transport.cornerTriangles.empty())
        return fail("constrained vertex frame transport");
    // The passes hold a step by the side of the terms' normal it moves to,
    // which on a leftHanded mesh is the other side of the surface.
    t.inwardConstraint = settings.leftHanded ? settings.outwardConstraint
                                             : settings.inwardConstraint;
    t.outwardConstraint = settings.leftHanded ? settings.inwardConstraint
                                              : settings.outwardConstraint;
    built.passes.assign(size_t(restData.iterations),
                        kRigExecGpuDeltaMushSmooth);
    built.passes.push_back(kRigExecGpuDeltaMushReconstruct);
    const bool lengthWeights =
        settings.smoothing == RigExecDeltaMushSmoothing::LengthWeighted;
    const bool simple = settings.smoothing == RigExecDeltaMushSmoothing::Simple;
    t.smoothing = lengthWeights ? kRigExecGpuDeltaMushLengthWeights
                                : kRigExecGpuDeltaMushTableWeights;
    std::vector<int32_t> &ints = built.ints;
    std::vector<float> &floats = built.floats;

    // The smoothing table. A pinned vertex gets an empty row, as one with
    // no neighbours has: the kernel skips both, and a pass copies them.
    t.rows = 0;
    ints.assign(n + 1, 0);
    for (size_t i = 0; i < n; ++i)
        ints[i + 1] =
            ints[i] +
            (restData.pinned[i] ? 0 : int32_t(restData.neighbors[i].size()));
    const size_t entries = size_t(ints[n]);
    t.neighbors = int32_t(ints.size());
    ints.reserve(ints.size() + entries);
    t.weights = 0;
    floats.reserve(entries + 5 * n);
    t.factors = int32_t(entries);
    t.reciprocals = int32_t(entries + n);
    floats.resize(entries + 2 * n, 0.0f);
    const bool weighted = !settings.smoothWeights.empty();
    size_t entry = 0;
    for (size_t i = 0; i < n; ++i) {
        const RigExecReal influence =
            weighted ? RigExecReal(settings.smoothWeights[i])
                     : RigExecReal(1.0);
        floats[size_t(t.factors) + i] =
            lengthWeights ? float(2 * restData.step * influence)
                          : float(restData.step * influence);
        if (restData.pinned[i])
            continue;
        RigExecReal total = 0;
        for (const auto &neighbor : restData.neighbors[i]) {
            const RigExecReal w =
                simple || lengthWeights ? RigExecReal(1) : neighbor.second;
            ints.push_back(int32_t(neighbor.first));
            floats[entry++] = float(w);
            total += w;
        }
        if (!restData.neighbors[i].empty())
            floats[size_t(t.reciprocals) + i] = float(RigExecReal(1) / total);
    }

    // What the reconstruct pass does at each vertex, its detail in the rest
    // frame and the terms of its posed normal.
    t.vertices = int32_t(ints.size());
    ints.resize(ints.size() + n, kRigExecGpuDeltaMushSmoothed);
    t.frameNeighbors = int32_t(ints.size());
    ints.resize(ints.size() + n, 0);
    t.details = int32_t(floats.size());
    floats.resize(floats.size() + 3 * n, 0.0f);
    std::vector<int32_t> termCounts(n + 1, 0);
    const RigExecTransportRestData<Point, Wide> &transport = restData.transport;
    if (restores) {
        for (size_t i = 0; i < n; ++i) {
            // The kernel's own detail, a float product.
            const Point detail = (restData.rest[i] - restData.smoothRest[i]) *
                                 float(displacement);
            if (detail == Point(0))
                continue;
            int32_t &vertex = ints[size_t(t.vertices) + i];
            const int neighbor = transport.neighbor[i];
            if (!transport.restOk[i] || neighbor < 0 || size_t(neighbor) >= n ||
                !std::isfinite(detail[0]) || !std::isfinite(detail[1]) ||
                !std::isfinite(detail[2])) {
                vertex = kRigExecGpuDeltaMushKept;
                continue;
            }
            vertex = kRigExecGpuDeltaMushFrame;
            ints[size_t(t.frameNeighbors) + i] = int32_t(neighbor);
            const Wide wide = deltaMushDetail::Convert<Wide>(detail);
            float *projected = floats.data() + t.details + 3 * i;
            projected[0] = float(deltaMushDetail::Dot(wide, transport.tr[i]));
            projected[1] = float(deltaMushDetail::Dot(wide, transport.br[i]));
            projected[2] = float(deltaMushDetail::Dot(wide, transport.nr[i]));
        }
    }
    // A framed vertex's terms, in the order the kernel adds them: its
    // corners' triangles in face order, or with Newell normals the fan of
    // every face it is a corner of. Constrained, every vertex has its
    // terms, the triangles its smoothing steps and its frame both sum.
    const auto eachTerm = [&](const auto &put) {
        const std::vector<std::array<int, 2>> &triangles =
            constrained ? restData.ConstraintTriangles()
                        : transport.cornerTriangles;
        const bool corners = !triangles.empty();
        size_t offset = 0;
        for (const int count : restData.counts) {
            const int *face = restData.indices.data() + offset;
            for (int corner = 0; (restores || constrained) && corner < count;
                 ++corner) {
                const int vertex = face[corner];
                if (!constrained && ints[size_t(t.vertices) + size_t(vertex)] !=
                                        kRigExecGpuDeltaMushFrame)
                    continue;
                if (corners) {
                    const auto &triangle = triangles[offset + size_t(corner)];
                    put(vertex, vertex, triangle[0], triangle[1]);
                    continue;
                }
                for (int fan = 1; fan + 1 < count; ++fan)
                    put(vertex, face[0], face[fan], face[fan + 1]);
            }
            offset += size_t(count);
        }
    };
    bool inRange = true;
    eachTerm([&](int vertex, int o, int a, int b) {
        inRange = inRange && o >= 0 && a >= 0 && b >= 0 && size_t(o) < n &&
                  size_t(a) < n && size_t(b) < n;
        ++termCounts[size_t(vertex) + 1];
    });
    if (!inRange)
        return fail("delta mush rest data");
    for (size_t i = 0; i < n; ++i)
        termCounts[i + 1] += termCounts[i];
    t.termRows = int32_t(ints.size());
    ints.insert(ints.end(), termCounts.begin(), termCounts.end());
    t.terms = int32_t(ints.size());
    ints.resize(ints.size() + 3 * size_t(termCounts[n]), 0);
    std::vector<int32_t> fill(termCounts.begin(), termCounts.end() - 1);
    eachTerm([&](int vertex, int o, int a, int b) {
        int32_t *term = ints.data() + t.terms + 3 * fill[size_t(vertex)]++;
        term[0] = int32_t(o);
        term[1] = int32_t(a);
        term[2] = int32_t(b);
    });
    if (envelope) {
        t.envelope = int32_t(floats.size());
        floats.insert(floats.end(), envelope, envelope + n);
    }
    *layout = std::move(built);
    return true;
}

} // namespace rigExec

#endif // RIGEXEC_MATH_GPU_DELTA_MUSH_BUILD_H
