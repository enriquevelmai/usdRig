# ![Driven Visibility](../../icons/concept.png) Driven Visibility

*API schema that lets a rig show and hide a Gprim: a property mover writes `rigExec:visible` and zero hides the prim.*

| | |
|---|---|
| **Node type** | `RigExecVisibilityAPI` |
| **Example** | [driven_visibility.usda](../examples/driven_visibility.usda) |

On this page:

- [Overview](#overview)
- [How it works](#how-it-works)
- [Wiring](#wiring)
- [Parameters](#parameters)
- [Example](#example)
- [Tips](#tips)
- [See also](#see-also)

## Overview

Apply `RigExecVisibilityAPI` to a Gprim and target its `rigExec:visible`
with a property mover, usually a few [Float Math Movers](float_math_mover.md)
that turn a control's enum into zero or one. Zero hides the prim in the
viewport; anything else leaves its own visibility standing. Level of detail
switches, costume variants and swapped props are the usual uses.

It is display output, like the primvars a rig computes for a shader: the
stage's `visibility` is neither read nor written. The value is part of the
evaluated pose, so the frame cache, playback of a `.rigexec` file and a plain
evaluator all carry it as the moved property `<prim>.rigExec:visible`.

Lets a rig show and hide a Gprim, applied to that Gprim.

A property mover whose rigExec:moves targets rigExec:visible decides it:
zero hides the prim in Hydra, anything else leaves its own visibility
standing, so a prim hidden on the stage or by an ancestor stays hidden.
It is display output like a computed primvar: the stage's visibility
attribute is neither read by the rig nor written.

Hiding a prim does not by itself stop the movers that deform it, since
another operation may read its points. Connect their inputs:enabled to
rigExec:visible, with rigExecReadPhase = "final", and a hidden prim is
not deformed either.

## How it works

The mover is an ordinary property chain: it reads avars, uncommitted drags
included, and runs before the geometry. The imaging bridge publishes the result
as the prim's Hydra visibility, over the visibility the stage gives it: the rig
can hide a prim and cannot show one the stage or an ancestor hides. A change of
value dirties the visibility alone, so switching costs no resync of the mesh.

Hiding does not stop the movers that deform the prim, because another operation
may read its points: a ribbon's driver curve or a projector's surface is often
hidden. Say it on the movers: connect each one's `inputs:enabled` to the same
`rigExec:visible`, with `rigExecReadPhase = "final"` on the input. The input is
on while the value is not zero, and a chain whose movers are all off passes its
authored points through. `inputs:enabled` may also be connected straight to a
control's avar or to a bool.

## Wiring

| Relationship | Points to | Required |
|---|---|---|

## Parameters

### Node parameters

#### `rigExec:visible`

*Type:* `double`. *Default:* `1`.

Whether the rig shows this prim, as a property mover's
target: zero hides it. The authored value is what the chain starts
from; with no mover on it nothing is published.

## Example

Three densities of one body and a control with `avars:lod`, keyed 0, 1 and 2
with held knots. Three float math movers per mesh, a blend that takes the enum, a
curve that is one around the mesh's number and a clamp to zero and one, write its `rigExec:visible`, and
each mesh's matrix mover follows it.

Open it live with:

```bat
bin\launch_usdview.bat docs\examples\driven_visibility.usda
```

## Tips

- A connection on `rigExec:visible` drives nothing by itself and is warned about when the rig deforms the prim: only a mover's result is published.
- End the chain of a curve with a clamp: a curve goes on past its ends, and any value but zero shows the prim.
- It hides the prim it is applied to, not its descendants.
- `inputs:enabled` reads a bool or a double. A float source skips the mover with a message; route it through a double property.

## See also

- [Float Math Mover](float_math_mover.md)
- [Animated Maps](animated_maps.md)
- [Surface Projector](surface_projector.md)

---

[UsdRig](../index.md)
