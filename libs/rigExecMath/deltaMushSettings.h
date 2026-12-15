#ifndef RIGEXEC_MATH_DELTA_MUSH_SETTINGS_H
#define RIGEXEC_MATH_DELTA_MUSH_SETTINGS_H

#include "borrowedSpan.h"

#include <string_view>
#include <vector>

namespace rigExec {

enum class RigExecDeltaMushSmoothing {
    Rest = 0,
    Simple = 1,
    LengthWeighted = 2
};
enum class RigExecDeltaMushFrameTransport {
    Vertex = 0,
    Corner = 1,
    Triangle = 2
};

// Text parsers take a view so token text, strings and literals parse
// without building a temporary or touching a token registry.
inline bool
RigExecParseDeltaMushSmoothing(std::string_view token,
                               RigExecDeltaMushSmoothing *out)
{
    if (token == "rest")
        *out = RigExecDeltaMushSmoothing::Rest;
    else if (token == "simple")
        *out = RigExecDeltaMushSmoothing::Simple;
    else if (token == "lengthWeighted")
        *out = RigExecDeltaMushSmoothing::LengthWeighted;
    else
        return false;
    return true;
}
inline bool
RigExecParseDeltaMushFrameTransport(std::string_view token,
                                    RigExecDeltaMushFrameTransport *out)
{
    if (token == "vertex")
        *out = RigExecDeltaMushFrameTransport::Vertex;
    else if (token == "corner")
        *out = RigExecDeltaMushFrameTransport::Corner;
    else if (token == "triangle")
        *out = RigExecDeltaMushFrameTransport::Triangle;
    else
        return false;
    return true;
}

/// Iterative smoothing controls, distinct from the final mover envelope.
/// The defaults are the legacy deformation: rest-length weights, vertex
/// frames, uniform influence, polygon edges, free smoothing steps.
struct RigExecDeltaMushSettings {
    RigExecDeltaMushSmoothing smoothing = RigExecDeltaMushSmoothing::Rest;
    RigExecDeltaMushFrameTransport frameTransport =
        RigExecDeltaMushFrameTransport::Vertex;
    std::vector<float> smoothWeights;
    /// Optional flattened edge pairs; empty derives unique polygon edges.
    std::vector<int> edges;
    bool onlySmooth = false;
    /// The share, in [0, 1], each smoothing step loses of its component
    /// along the vertex normal: inward below the surface, outward above it.
    float inwardConstraint = 0.0f;
    float outwardConstraint = 0.0f;
    /// The mesh's orientation is leftHanded: its faces wind clockwise seen
    /// from outside, so the normal the steps are held along points inward.
    bool leftHanded = false;

    bool operator==(const RigExecDeltaMushSettings &o) const
    {
        return smoothing == o.smoothing && frameTransport == o.frameTransport &&
               smoothWeights == o.smoothWeights && edges == o.edges &&
               onlySmooth == o.onlySmooth &&
               inwardConstraint == o.inwardConstraint &&
               outwardConstraint == o.outwardConstraint &&
               leftHanded == o.leftHanded;
    }
    bool operator!=(const RigExecDeltaMushSettings &o) const
    {
        return !(*this == o);
    }
    /// Whether these are the legacy defaults.
    bool IsLegacy() const
    {
        return smoothing == RigExecDeltaMushSmoothing::Rest &&
               frameTransport == RigExecDeltaMushFrameTransport::Vertex &&
               smoothWeights.empty() && edges.empty() && !onlySmooth &&
               !Constrains();
    }
    /// Whether a smoothing step is held along the vertex normal.
    bool Constrains() const
    {
        return inwardConstraint != 0 || outwardConstraint != 0;
    }
};

/// The rest half of a delta-mush deformation (deltaMushKernel.h), here so
/// its settings default is declared once.
template <class Point, class Wide, class Settings = RigExecDeltaMushSettings>
struct RigExecDeltaMushRestData;

/// RigExecDeltaMushSettings with its lists borrowed instead of owned.
struct RigExecDeltaMushSettingsView {
    RigExecDeltaMushSmoothing smoothing = RigExecDeltaMushSmoothing::Rest;
    RigExecDeltaMushFrameTransport frameTransport =
        RigExecDeltaMushFrameTransport::Vertex;
    RigExecBorrowedSpan<float> smoothWeights;
    RigExecBorrowedSpan<int> edges;
    bool onlySmooth = false;
    float inwardConstraint = 0.0f;
    float outwardConstraint = 0.0f;
    bool leftHanded = false;

    bool Constrains() const
    {
        return inwardConstraint != 0 || outwardConstraint != 0;
    }
};

} // namespace rigExec
#endif
