# ![Spring IK](../../icons/spring_ik.png) Spring IK

*Folds a leg of three segments or more at an effector, its inner joints sharing the bend.*

| | |
|---|---|
| **Node type** | `RigExecSpringIk` |
| **Example** | [spring_ik.usda](../examples/spring_ik.usda) |

On this page:

- [Overview](#overview)
- [How it works](#how-it-works)
- [Wiring](#wiring)
- [Parameters](#parameters)
- [Example](#example)
- [Tips](#tips)
- [See also](#see-also)

## Overview

![Spring IK effect](../gifs/spring_ik.gif)

Planar inverse kinematics for a chain of three bones or more, such as a
quadruped's hind leg. The root stays planted on its control, the end joint
reaches for the effector control, and the pole control picks the plane the
leg folds in. Unlike a [Two-Bone IK](two_bone_ik.md) the chain has a joint
to spare, so the solver decides how the inner joints share the bend: all
move together from their rest angles, and on three bones `inputs:bias` says
which of the two moves more. A longer chain shares the bend evenly, or by
one weight per inner joint in `inputs:bendWeights`. The leg keeps the
zig-zag it has at rest, and every joint keeps its rest orientation, turned
in the plane, which `inputs:twist` turns about the leg as a Two-Bone IK's
does. The bones keep their lengths: this solver has no stretch and no
softness near full reach, which a Two-Bone IK has.

Planar IK with a pole over a chain of three bones or more,
whose inner joints share the bend, each opening or closing from its rest
angle. It does not stretch or soften the chain. Publishes
computePointFrameArray of [root, inner..., end] frames.

## How it works

Each evaluation measures the bones and the inner joints'
rest bends from the frames the joints carry on entry to this solver — their
`rest:space` rests unless a step below it in the pose stack already wrote
them. The bend at a joint is the angle between the two bones it joins. With
the effector farther from the root than the rest end, the bends move
towards 0 (straight); with it nearer, towards 180 degrees (folded):

`bend = rest + f * w * (limit - rest)`

each bend held between 0 and 180 degrees. On three bones
`w = (1 + bias, 2 - bias)` for the first and second inner joint. On any
chain `inputs:bendWeights` gives `w` when it holds one weight per inner
joint, and a longer chain without them takes `w = 1` at every joint. Only
the weights' ratios count, and a joint whose weight is zero keeps its rest
bend. The weights are read once when the rig compiles, so they cannot be
keyed or connected. The solver takes the first `f`, from 0 until every
weighted joint is at its limit, that puts the end joint at the effector's
distance, after holding that distance within
`inputs:maxReach` times the summed bone lengths; an effector nearer than the
folding leg ever comes takes the `f` that comes nearest. The lengths are
measured in `rigExec:space`, as a Two-Bone IK's are, so a leg under a scaled
master scales with it. The rest chain's plane is then carried onto the plane
through the root, the effector and the pole, the side of the rest chain that
faced its first inner joint turned to the pole, and that plane turned by
`inputs:twist` degrees about the line from the root to the effector. The
result is published as
`computePointFrameArray`, one frame per `rigExec:joints` entry; the end
frame takes the effector's orientation.

## Wiring

| Relationship | Points to | Required |
|---|---|---|
| `rigExec:effectorControl` | Control supplying the end-goal position. | yes |
| `rigExec:poleControl` | Control defining the bend plane. | yes |
| `rigExec:rootControl` | Control planting the chain root. | yes |
| `rigExec:joints` | Four joints or more in chain order: root, the inner joints, end — the chain this solver measures and writes. A joint's list position is its element, so `rigExec:jointElements` is not read. It is an ordered write, not an exclusive claim: another step may write the same joints, and the last writer in the stack supplies their base frame. | yes |

## Parameters

### Node parameters

#### `purpose`

*Type:* `uniform token`. *Default:* `"guide"`.

Render purpose, overriding UsdGeomImageable's `default`
fallback: joint and solver guides are DIAGNOSTICS, drawn when a
viewer asks for guides.

This is the stock attribute rather than a RigExec-specific token so
that the bounds and the drawing cannot disagree: UsdGeomBBoxCache
classifies a prim's extent by this exact attribute, and the results
scene index stamps the same resolved value onto the guide it
synthesizes. A control keeps the inherited `default` -- it is the
rig's interaction surface, not a diagnostic -- and authoring
`guide` on one moves both its drawing and its bounds together.

#### `rigExec:rootControl`

*Relationship.*

#### `rigExec:effectorControl`

*Relationship.*

#### `rigExec:poleControl`

*Relationship.*

#### `inputs:bias`

*Type:* `float`. *Default:* `0.5`.

How the two inner joints of a three-bone chain share the
bend, in [0, 1], when inputs:bendWeights does not say. Each
joint's angle goes from its rest angle towards straight (the goal
farther from the root than at rest) or folded (nearer) by its own
weight, 1 + inputs:bias for the first inner joint and 2 - inputs:bias
for the second: zero moves the second twice as fast as the first,
one the first twice as fast as the second. Both go by one fraction
of their weights, the first that puts the end at the goal's
distance; a goal no fraction reaches takes the nearest.

#### `inputs:maxReach`

*Type:* `float`. *Default:* `1`.

The farthest the chain's end goes from its root, as a
fraction of the summed rest bone lengths, in [0, 1]. A goal past it
is solved at that distance along the root-to-goal line. Below the
rest chain's own reach it holds the chain short of its rest pose.

#### `inputs:bendWeights`

*Type:* `float[]`. *Default:* `[]`.

One weight per inner joint, in chain order: how fast each
goes from its rest angle towards straight or folded, as the two
weights inputs:bias stands for. Only their ratios count; zero or a
negative weight holds its joint at its rest angle. One weight per
inner joint wins over inputs:bias. Any other count, the empty
fallback included, leaves a three-bone chain to inputs:bias and
shares a longer chain's bend evenly. Read once when the rig
compiles: it does not animate and takes no connection.

#### `inputs:twist`

*Type:* `float`. *Default:* `0`.

Degrees the chain's plane turns about the root-to-goal
line, from the plane the pole gives it: RigExecTwoBoneIk's
inputs:twist.

#### `rigExec:joints`

*Relationship.*

The joints [root, inner..., end] this solve measures and
poses, four or more, in chain order. Position is the element index;
the bone lengths, the rest angles and the side each inner joint
bends to are measured from their rest frames.

#### `rigExec:space`

*Relationship.*

The prim whose movement away from its rest defines the
space this chain is measured in -- normally a TRS master. A
relationship rather than a connection to `posed:space`, for the
reason RigExecTwoBoneIk's rigExec:space gives.

The space used is rest-inverse-times-posed, so a master sitting
at its rest contributes identity and a rig that names nothing is
unchanged.

#### `rigExec:spaceMatrix`

*Type:* `matrix4d`. *Default:* `( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )`.

The space the chain's rest bone lengths are carried into
before they are compared with the posed goal, as
RigExecTwoBoneIk's rigExec:spaceMatrix: an explicit extra factor,
composed after rigExec:space's rest-to-posed map. inputs:maxReach
is a fraction of the lengths measured there. Identity, the
fallback, measures the rests as authored.

#### `guide:radius`

*Type:* `double`. *Default:* `1.0`.

Radius of the sphere and cone drawn at each aggregate
element: the exact counterpart of RigExecJoint's guide:radius,
including the rule that zero or negative draws no guides at all,
which is how a solver's diagnostics are turned off.

Without it the elements draw at Hydra's fallback radius of 1.0,
which is proportionate on an asset authored at tens of units and
several times the size of the whole character on one authored at
one unit.

#### `guide:displayColor`

*Type:* `color3f`. *Default:* `(0.3, 0.6, 1.0)`.

#### `guide:displayOpacity`

*Type:* `float`. *Default:* `0.5`.

## Example

A three-card hind leg follows its foot effector. The foot lifts and the
leg folds, the stifle taking more of the bend than the hock under a bias of
0.7; then the foot drops past the leg's length and the leg stops at 0.95 of
it, just short of straight. The pole in front of the stifle keeps the fold
in the plane of the cards.

Open it live with:

```bat
bin\launch_usdview.bat docs\examples\spring_ik.usda
```

Re-render the GIF above with:

```bat
python docs/render_media.py --page spring_ik
```

## Tips

- `inputs:bias` 0.5 moves both inner joints alike; 0 moves the second twice as far as the first, and 1 the first twice as far as the second. It is an ordinary input: key it or connect it.
- A chain of four bones or more shares the bend evenly. Give `inputs:bendWeights` one weight per inner joint to say otherwise; with two weights it also replaces the bias of a three-bone chain. It is read once, so it cannot be keyed.
- Keep `inputs:maxReach` a little under 1 so the leg never locks out straight; at 1 the end follows the effector to the full length of the chain.
- With the effector at its rest distance the solver returns the rest pose, whatever the bias, so the rest angles are the leg's neutral shape — unless `inputs:maxReach` times the leg's length is less than that distance, which holds the leg short of its rest.
- Put the pole on the side the first inner joint is on at rest, seen from the line from the root to the end. A leg whose first inner joint sits on that line at rest takes its side from the next bone, and a straight one has none: its first inner joint bends towards the pole and the second against the first.

## See also

- [Two-Bone IK](two_bone_ik.md)
- [Spline IK](spline_ik.md)
- [FK Chain](fk_chain.md)

---

[UsdRig](../index.md)
