# ![Delta Mush Mover](../../icons/concept.png) Delta Mush Mover

*Smooths deformation and restores transported rest detail.*

| | |
|---|---|
| **Node type** | `RigExecDeltaMushMover` |
| **Example** | [delta_mush_mover.usda](../examples/delta_mush_mover.usda) |

On this page:

- [Overview](#overview)
- [How it works](#how-it-works)
- [Wiring](#wiring)
- [Parameters](#parameters)
- [Example](#example)
- [Tips](#tips)
- [See also](#see-also)

## Overview

Smooths rest and incoming mesh points, then transports rest detail
into the smoothed deformed surface. Method reference: Mancewicz, Derksen,
and Wilson (2014), [Delta Mush](https://doi.org/10.1145/2614106.2614144).

Native detail-preserving smoothing. Smooth reference and incoming points, then transport reference detail in surface frames. Smoothing masks apply within every iteration; the common mover envelope blends the candidate once. The target must be a Mesh. inputs:restPoints, inputs:smoothing, inputs:frameTransport and inputs:edges must be static and unconnected; empty restPoints use the target's base points.

## How it works

The shared kernel builds edge adjacency from mesh topology and applies
the same smoothing settings to rest and incoming points. It transports the
rest-to-smoothed offset into the deformed local surface frame. Native,
frozen and binary evaluation share `libs/rigExecMath/deltaMushKernel.h`.
A point whose result is not finite, or whose transport frame is degenerate,
keeps its incoming position while the rest of the mesh deforms. Invalid rest
data, a displacement out of range or an invalid `computationToTarget` passes
the whole mesh through. With fixed topology, `edges` and `iterations`, each
vertex group runs on its own and reads only the groups its smoothing reaches;
a constrained mush runs whole, and so does one with so many iterations that the
groups together would smooth the mesh eight times over or more. The bake decides
it, so a `.rigexec` keeps what it has until it is exported again.

The defaults are rest-weighted smoothing (`smoothing = rest`) and
vertex-frame transport (`frameTransport = vertex`). Choose `smoothing = simple` or `lengthWeighted` with
`frameTransport = corner` for deformation-dependent smoothing and corner-frame
detail restoration. `frameTransport = triangle` keeps the vertex frame but sums
its normal over the triangle at each face corner, which in a quad leaves out
the opposite vertex, and takes its edge from the vertex's first corner in
face order: the same mesh with its faces listed in another order restores
its detail on other tangents, so a mesh matched against another application
keeps the face order it was exported with.
`smoothWeights` participates inside every smoothing iteration, separate from
the final envelope. Explicit `edges` preserve loose edges, `onlySmooth`
disables detail restoration, and `displacement` scales restored detail.
`restPoints` stores the actual reference or saved bind coordinates.

`inwardConstraint` and `outwardConstraint` keep the contour while smoothing.
Every iteration takes each vertex's normal on the points it reads, the
triangle transport's normal under any `frameTransport`, and the step loses
that share of its component along it: `inwardConstraint` of a step below the
surface, `outwardConstraint` of one above it, so at 1 a vertex does not sink
or rise at all. Below and above follow the mesh's `orientation`. The
reference is smoothed under the same constraints; the detail is restored
unconstrained. Nonzero values need a uniform average, `smoothing = simple`
or `rest` with `distanceWeight = 0`: `lengthWeighted` steps are not held, and
a `distanceWeight` is unverified, so under either the mover fails.

Other delta mush deformers scale their smoothing step by 0.9. To match one,
author `smoothing = rest` with `frameTransport = triangle`, and `inputs:step`
at 0.9 times its step: 0.5 there is `inputs:step = 0.45`. Inward and outward
constraints carry over as they are.

`computationToTarget`, optionally followed by the `rigExec:frame` provider,
keeps smoothing in the original object's coordinate space under nonuniform
scale. Saved rest points stay in that computation space.

`.rigexec` exports carry these settings and the mesh's handedness.

With `RIGEXEC_GPU_DEFORM=readback`, a mush that ends a chain of skins,
layered skins, blend shapes and soft modifications runs on the GPU device
after them, as float smoothing passes and one pass that restores the detail
(`docs/specs/gpu-device.md`). With `shader` the same chain runs there too
and its points are read back, since Storm draws one pass per point.
Animating `displacement` or the mover's envelope weight rebuilds nothing
there. A mush with `frameTransport = corner`, constraints under
`frameTransport = vertex` or more than 1000 iterations stays on the CPU.

## Wiring

| Relationship | Points to | Required |
|---|---|---|
| `rigExec:moves` | Mesh points property to deform. | yes |

## Parameters

### Common mover envelope

#### `rigExec:moves`

*Relationship.*

Reserved write-set relationship: exact prim/property targets.

#### `inputs:enabled`

*Type:* `bool`. *Default:* `true`.

Shape-preserving enable. Disabled movers pass their preceding
revision through unchanged (value-only edit). May be connected to a
bool, or to a double such as a control's avar, which enables the
mover while it is not zero.

#### `inputs:defaultWeight`

*Type:* `float`. *Default:* `1`.

Normalized common mover envelope in [0, 1]. With no bound
rigExec:weightObject it broadcasts over every logical element: zero
passes the incoming value through bit-for-bit and one applies the
mover's full-strength result. A non-finite value or one outside
[0, 1] passes the incoming value through with a diagnostic.

#### `rigExec:weightObject`

*Relationship.*

Optional compatible total weight field, at most one target.
When bound, the weight object's values (including its own sparse or
constant fallback) supply the common envelope instead of
inputs:defaultWeight. Target, domain, and cardinality must match each
mover application; an incompatible binding is a compile error. A
multi-target mover may bind only a constant operation envelope whose
weightTarget is the mover prim itself; that one value broadcasts to
every application of the atomic mover.

### Node parameters

#### `inputs:restPoints`

*Type:* `point3f[]`.

#### `inputs:iterations`

*Type:* `int`. *Default:* `10`.

#### `inputs:step`

*Type:* `float`. *Default:* `0.5`.

#### `inputs:pinBorders`

*Type:* `bool`. *Default:* `true`.

#### `inputs:distanceWeight`

*Type:* `float`. *Default:* `0`.

#### `inputs:displacement`

*Type:* `float`. *Default:* `1`.

#### `inputs:smoothing`

*Type:* `uniform token`. *Default:* `"rest"`.

Valid values: `rest`, `simple`, `lengthWeighted`.

Rest uses fixed reference edge weights, each edge's reference length to the power -distanceWeight (uniform at the default 0), and needs step and displacement in [0,1]. Simple averages incident edge displacements. LengthWeighted recomputes current edge lengths per iteration and divides by length sum times edge valence, using twice the step. The latter modes permit any finite step and detail scale.

#### `inputs:frameTransport`

*Type:* `uniform token`. *Default:* `"vertex"`.

Valid values: `vertex`, `corner`, `triangle`.

Vertex uses an averaged surface normal and reference edge. Corner transports detail in each directed face-corner frame and combines posed corner-angle weights. Degenerate corners contribute zero weight. Triangle is a vertex frame whose normal sums the triangle at each face corner and whose edge is the first corner's; a quad corner under half the area of a triangle on its diagonal, on the reference points, uses that triangle.

#### `inputs:smoothWeights`

*Type:* `float[]`. *Default:* `[]`.

Empty means one at every vertex; otherwise one finite value in [0,1] per vertex, multiplying the smoothing step in both reference and incoming iterations. Distinct from the common final envelope.

#### `inputs:edges`

*Type:* `uniform int[]`. *Default:* `[]`.

Optional flattened unique undirected edge pairs, including all polygon edges and any loose edges. Empty derives polygon edges. Border pinning uses polygon incidence.

#### `inputs:onlySmooth`

*Type:* `bool`. *Default:* `false`.

Return the smoothed incoming shape without restoring detail.

#### `inputs:inwardConstraint`

*Type:* `float`. *Default:* `0`.

The share, in [0,1], every smoothing step loses of its motion below the surface, along the vertex normal of the iteration it reads, in both reference and incoming iterations. That normal sums the triangle at each face corner, as the triangle frame transport's does, under any frameTransport. Nonzero needs simple smoothing or rest smoothing with no distanceWeight.

#### `inputs:outwardConstraint`

*Type:* `float`. *Default:* `0`.

The share, in [0,1], every smoothing step loses of its motion above the surface; otherwise as inwardConstraint.

#### `inputs:computationToTarget`

*Type:* `matrix4d`. *Default:* `((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1))`.

Nonsingular affine row-vector map from the reference/smoothing coordinate space into the target points space. Reference points remain in computation space; incoming points transform back before smoothing. Explicit restPoints are required for a nonidentity map or frame provider, except in onlySmooth mode.

#### `rigExec:frame`

*Relationship.*

Optional single rest-to-pose frame provider composed after computationToTarget, read at its base or final phase; a checkpoint is a compile error.

## Example

The animated mesh demonstrates smoothing with rest-detail restoration.

Open it live with:

```bat
bin\launch_usdview.bat docs\examples\delta_mush_mover.usda
```

## Tips

- Place after the deformation to smooth.
- Use compatible rest geometry and topology.

## See also

- [Smooth Mover](smooth_mover.md)
- [Skin Mover](skin_mover.md)

---

[UsdRig](../index.md)
