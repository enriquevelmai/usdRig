---
title: Soft modification
summary: A handle that moves, turns and scales a round patch of a surface about its own pivot, as Maya's softMod does, from a sphere weight and three matrix movers.
order: 37
---

A soft modification takes a handle's translation, rotation and scale and gives
each point of a surface a fraction of them: all of it at the falloff's centre,
none from the falloff's radius on. It is the deformer an eye rig uses to push a
pupil's bulge along a lid, or a face rig to pull a brow.

It needs no node of its own. A sphere weight measures the fraction once per
point, and three matrix movers apply the handle's channels one set each, in
the order scale, rotation, translation. With `w` the weight of a point `q`,
`c` the handle's pivot, and `S`, `R`, `t` the handle's scale, rotation and
translation, the point lands at

```
q' = c + w t + (q - c) S_w R_w        S_w = 1 + w (S - 1)
```

where `R_w` turns by the fraction `w` of the handle's angle about its axis.
This is Maya's softMod: over recorded cases with every channel, a moved base,
another radius and other centres, the nodes below agree with it to a
thousandth of a unit on points that move up to 86 units.

## Why three movers

One matrix mover reads one transform, and a transform does not say where its
pivot is. `rigExec:weightBlend = "radial"` therefore turns about the axis the
whole motion turns about, its screw axis, which is the handle's pivot only
when the handle does nothing but rotate. A handle that moves and turns, or
turns and scales, would carry its patch along another path. `linear` is exact
for a translation and for a scale about the pivot, and takes the chord of a
rotation instead of its arc. So each channel set goes to the blend that is
exact for it:

| Mover | Handle channels | `rigExec:weightBlend` |
|---|---|---|
| Scale, first | `avars:sx`, `avars:sy`, `avars:sz` | `linear` |
| Rotate | `avars:rx`, `avars:ry`, `avars:rz` | `radial` |
| Translate, last | `avars:tx`, `avars:ty`, `avars:tz` | `linear` |

A handle that only translates, or only turns, needs its one mover.

## Building it

1. **The base.** A control at the point the effect sits on. Everything else is
   under it, so moving the base carries the soft modification with it and the
   handle's channels stay zero at rest.
2. **The handle.** A control under the base, resting at the pivot. An animator
   uses this one.
3. **Three frames.** A control under the base for each mover, resting where the
   handle rests, its channels connected to the handle's. They have no guide.
4. **The falloff.** A sphere weight under the base, at its centre.
   `inputs:falloffMin` is 0 and `inputs:falloffMax` is the radius.
   `rigExec:falloffProfile` is `curve` and `rigExec:falloffCurve` holds two
   knots, 0 at 0 and 1 at 1, each with a slope of one half, which is
   `0.5 t + 1.5 t^2 - t^3`, the ramp Maya's softMod starts with. The profile
   is baked to a table of 257 samples; `inputs:falloffSamples` takes a longer
   one. `inputs:strength` is the envelope.
5. **The movers.** Three matrix movers with the same weight object, each
   reading its frame in `rigExec:transform` at the `final` read phase and
   measured in the base by `rigExec:transformSpace`. After a skin, set
   `rigExec:pointFrame` to `posed` and name the base in `rigExec:space`.

## After a skin

Maya measures the falloff on the points the soft modification is given. After a
skin those are the skinned points, so `rigExec:weightTarget` names the skin
mover as its `rigExecReadPhase`:

```usda
rel rigExec:weightTarget = </SoftModAsset/Geom/Board.points> (
    rigExecReadPhase = "/SoftModAsset/Rig/Movers/Skin"
)
```

The field is then measured once, on what the skin leaves, and the three movers
weigh each point alike. `preceding` would measure it again before each mover,
on points the mover before it has already moved. Without a skin, the default
phase measures the authored points and is enough.

With the deformers on the GPU, a soft modification measured this way runs
there with the rest of its chain, with its base, handle and radius free to
move ([GPU device](../specs/gpu-device.md)). One measured on the authored
points keeps its chain on the CPU.

[soft_modification.usda](../examples/soft_modification.usda) is the whole
setup: a board tilted by a skin, and a patch of it pulled up, turned and
swollen by the handle.

```bat
bin\launch_usdview.bat docs\examples\soft_modification.usda
```

## What it does not cover

- A softMod's surface falloff mode, its falloff around a selection, and its
  per-axis falloff switches, which also keep the axes they turn off from
  moving.
- A softMod whose `bindPreMatrix` is not the inverse of the handle's parent
  matrix. Maya takes a point to the base with the one and back with the other,
  so a mismatch shifts every point inside the radius and leaves a step at its
  edge.

## See also

- [Matrix Mover](../nodes/matrix_mover.md)
- [Sphere Weight](../nodes/sphere_weight.md)
- [Skin Mover](../nodes/skin_mover.md)
