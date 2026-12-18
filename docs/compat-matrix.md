---
title: Format and plugin API compatibility matrix
summary: Which .rigexec format versions and plugin ABI versions each repository and sidecar speaks.
order: 90
---

# Format and plugin API compatibility matrix

Two versioned contracts cross repository boundaries:

- the **`.rigexec` binary format**, stamped as `formatVersion` in every baked
  file and verified by the reader at open; and
- the **op plugin ABI**, stamped into each op plugin's metadata and checked
  by op plugin discovery before the library joins the registry.

This page lists the current values, their history, and what each sidecar in
the usdCharacter organization speaks. It documents **current behavior**, not a
stability promise: [layer readiness](../STATUS.md) still marks every layer
prototype or beta, and formats may change without notice. What changed is that
the versions are now a public contract — bump them deliberately, record the
bump here, and update the pinned sidecars.

## Current contract

| Contract | Value | Defined in | Enforced by |
|---|---|---|---|
| `.rigexec` format (writer) | **80** | `RigExecFormatVersion` in `libs/rigExecBinary/format.h` | every bake stamps it |
| `.rigexec` format (reader) | **80** | `RigExecFormatVersion` in `libs/rigExecBinary/format.h` | `libs/rigExecBinary/format.cpp` refuses every other version at open and asks for a rebake; `tests/testRigExecFormat.cpp` and `tests/testRigExecRuntimeLoader.cpp` pin it |
| Op registry ABI | **16** | `kRigExecRegistryAbiVersion` in `libs/rigExec/api/registry.h` | `cmake/rigExecOpPlugin.cmake` reads it into the `abiVersion` of the plugin's `RigExecOpLibrary` metadata; discovery (`libs/rigExecScene/opPlugins.cpp`) refuses a plugin or library entry built with another |
| Op binder ABI | **2** | `kRigExecExternalOpBinderAbiVersion` in `libs/rigExecScene/externalOps.h` | discovery refuses a binder table built with another |

Reader rules: a reader opens only the version its writer writes. A file of any
other version is refused with a message asking for a rebake from the stage.

Rebuild rules for plugins follow [external movers](concepts/external-movers.md):
an op plugin is rebuilt against the SDK of the host that loads it; neither ABI
has been preserved across a bump.

## Release tags

| usdRig tag | Date | `.rigexec` writes | `.rigexec` reads | Plugin API |
|---|---|---|---|---|
| `v0.1.0` | 2026-10-10 | 21 | 20–21 | 5 |
| `v0.2.0` | 2026-11-15 | 32 | 20–32 | 8 |

## .rigexec format version history

The writer version has moved with the record layout almost from the first
bake-capable commit. Dates and versions come from the `format.h` version line
in usdRig history.

| Version | Date | What it carried |
|---|---|---|
| 4 | 2026-10-04 | first FlatBuffer `.rigexec` schema (FlatBuffers 25.12.19 vendored) |
| 5 | 2026-10-05 | one validated FlatBuffer per file; the old container deleted |
| 7 | 2026-10-05 | skin layouts the sparse form cannot hold, stored raw |
| 8 | 2026-10-06 | array inputs |
| 9 | 2026-10-06 | head ops promoted into the shared step graph |
| 10 | 2026-10-06 | retired head classification and cache state removed |
| 17 | 2026-10-07 | unified evaluation: one operation graph in the file (jump from 10; 11–16 never reached `main`) |
| 18 | 2026-10-08 | rebased unified graph work |
| 19 | 2026-10-09 | range-pipelined revisions validated |
| 20 | 2026-10-09 | role-flip rebuild |
| 21 | 2026-10-09 | new movers, affine frames, extended deformer settings (the `rigexec-format-v4` merge); the only version `v0.1.0` wrote |
| 22 | 2026-10-13 | GPU and shader deformers |
| 23 | 2026-10-14 | rigs driven along BasisCurves paths |
| 24 | 2026-10-15 | ML mover and extended RBF driver |
| 25 | 2026-10-20 | harmonic deformation, GPU cloth sim, patchMover changes |
| 26 | 2026-10-21 | cloth mover anisotropic model and constraints |
| 27 | 2026-10-30 | sampled volume falloff inputs |
| 28 | 2026-11-03 | per-vertex-group Smooth and DeltaMush |
| 29 | 2026-11-04 | validation choke points removed |
| 30 | 2026-11-04 | dual-quaternion parallelism |
| 31 | 2026-11-04 | 2D skeletons as nested joints, capsule weights, generated skin rows |
| 32 | 2026-11-13 | authored normals layout, compiled vertex-normal topology |
| 33 | 2026-11-22 | the manifest: stable ids of revision, property and provider ops and value types |
| 34 | 2026-11-22 | single-chain IK joint orientation |
| 35 | 2026-11-23 | op nodes run through the op core |
| 36 | 2026-11-24 | op nodes as steps of the common schedule |
| 37 | 2026-11-25 | property revisions as op nodes reading the rig through lookups |
| 38 | 2026-11-25 | volume placements as op nodes reading pose versions through lookups |
| 39 | 2026-11-25 | weight packets as op nodes reading weight arrays through lookups |
| 40 | 2026-11-25 | weight fields as op nodes reading weight objects through lookups |
| 41 | 2026-11-26 | provider and frame-record matrices as op nodes reading rest frames and commit record gates through lookups |
| 42 | 2026-11-26 | full-strength Range matrices as MoverTransform and MatrixDeform op nodes; op chains carry their members and written groups |
| 43 | 2026-11-26 | pose commits as op nodes reading commit candidates and version lists through lookups |
| 44 | 2026-11-26 | every Range matrix as op nodes, its weight packet read from the packet's node and its enabled state stored by its MatrixDeform |
| 45 | 2026-11-27 | connected provider refreshes and provider arithmetic and affine operations as op nodes reading their inputs through lookups |
| 46 | 2026-11-27 | every Range smooth as a Smooth op node; consecutive op revisions of a point chain share one range chain |
| 47 | 2026-11-27 | Position, Rotation, Scale, Parent and Aim constraints, the MatrixMover and geometry-target deltas as op nodes reading their inputs through constraint lookups |
| 48 | 2026-11-27 | every Range delta mush as a DeltaMush op node reading its inputs through revision lookups |
| 49 | 2026-11-27 | provider values other than operation results answered by ProviderSelect op nodes reading their candidates through lookups; the SpaceExpression step retired |
| 50 | 2026-11-27 | every Range lattice as a Lattice op node reading its cages through revision lookups |
| 51 | 2026-11-27 | harmonics, single-chain IK and IK/FK match constraints as op nodes reading their inputs through constraint lookups |
| 52 | 2026-11-27 | avar bindings, space checkpoints and pose interpolators as AvarInputs, SpaceCheckpoint and PoseInterpolator op nodes reading their inputs through lookups; their steps retired |
| 53 | 2026-11-27 | the Constraint step retired: a constraint with no target has no step |
| 54 | 2026-11-27 | sparse Range blend shapes as BlendShape op nodes reading their channel weights through revision lookups keyed to the vertex groups they reach |
| 55 | 2026-11-27 | every solver kind as op nodes reading their inputs through solver lookups; the Solve step retired and the rest copies only it read deprecated |
| 56 | 2026-11-27 | rests as RestCompose op nodes reading their inputs through lookups; the RestCompose step retired; pose interpolator rows name their solve and no longer store its tables |
| 57 | 2026-11-27 | every Matrix, Smooth, DeltaMush and Lattice revision as op chain members: a chain holding one is a range chain of one vertex group when it is not cut (`Revision.range_role`); a matrix transform falls back to the identity (lookup source 11) |
| 64 | 2026-11-27 | pose commits fed their candidates node to node by the solver, single-chain IK and harmonics op nodes; the commit candidates lookup retired |
| 68 | 2026-11-27 | the remaining step 10 families as op nodes, first default-space ladders as LadderCompose op nodes (the LadderCompose step retired) and a pose interpolator node storing its status |
| 69 | 2026-11-29 | the executor flip's format: the retired solver, pose interpolator and weight object fields are gone |
| 70 | 2026-11-29 | a file holds op steps only, numbered densely: step kinds `OpNode` 0 to `OpChainTail` 3, slot domains 0 to 36 (`CommitDelta`, `CommitStaging`, `Snapshots` and `SkinTopology` gone), op lookup sources 0 to 40, op output targets 0 to 47 and revision reads 0 to 60; `Revision.chunked` and the deprecated step and revision fields gone, and every revision runs as op chain members |
| 71 | 2026-11-29 | a ProviderMatrix op node for every constraint-target Xformable, whose final matrix is the provider transform playback publishes |
| 72 | 2026-11-30 | an IK/FK match's presented controls and the controls riding them as IkFkMatchPresent op nodes whose output playback publishes as their control frames (`OpGraph.control_frames`); op output target 46 (`IkFkMatchShown`) gone |
| 73 | 2026-11-30 | op inputs the host writes through the input writer (`OpNodeInput.host` 5, `OpGraph.written_inputs`): a constraint's delta base, and as inputs fed to no port the frames of the native sources constraints read and the xform-slot seeds; each reads a `File.transform_inputs` entry, a non-rig Xformable's relative-to-asset transform the host sets per frame (`xform_base`, `xform_frames`, `NativeSource.frame`/`ok`, `delta_base_matrix`/`ok` deprecated); the transform between a rig prim's parent and its anchor, an input fed to no port that a `TransformInput` with an `anchor` path supplies (`Ladder.intervening_space`/`intervening_reset` and `ProviderLeaf.intervening_read` removed); op lookup source 26 retired |
| 74 | 2026-12-01 | versions 72 and 73 together: `OpGraph.control_frames` and `OpGraph.written_inputs` in one file |
| 75 | 2026-12-01 | `File.bake_time` is an integer tick count (705,600 ticks per time code, `INT64_MIN` for Default; `rigExec/api/ticks.h`), no longer an `F64`; a bake time off the tick grid is refused |
| 76 | 2026-12-01 | engine results are float32: an `Affine34f` struct (row-vector 3x4 floats, the three linear rows then the translation row) replaces `Matrix4d` in the pose constants and `Revision.mesh_world_inverse`; `Landmarks` and `Frame` hold `Vec3f` points; `ConstraintSource`, `SplineIkParams`, `Constraint.scene_up`, `SpaceSwitch.twist_axis`, `ProviderValue.frame_points`, the constraint-array weights and offsets, `avar_constants`, the 2D skeleton, match, harmonics and auto-clavicle constants, `Solver.scale_calibration` and `AutoClavicle.ik_value`/`gain` are float; host-input and authored values (`Value`, `PathValue`, `File.double_arrays`/`vec3d_arrays`/`matrix4d_arrays`, `TransformInput.value`), the provider plain values' double kinds and the schedule costs stay double |
| 77 | 2026-12-02 | version 76 with version 72's IK/FK match presentation: `OpGraph.control_frames` and the IkFkMatchPresent op nodes in a float32 file |
| 78 | 2026-12-14 | spring IK: `Solver.spring_bias` and `Solver.spring_max_reach`, a RigExecSpringIk's two inputs, read as solver inputs 38 and 39 by its SpringIk op node |
| 79 | 2026-12-15 | delta mush constraints: a DeltaMush op node's payload is version 3 and ends in `inwardConstraint`, `outwardConstraint` and `leftHanded`, its mover's `inputs:inwardConstraint` and `inputs:outwardConstraint` are revision reads 61 and 62, and a DeltaMush revision's binding carries `normals_left_handed`, the side of a leftHanded mesh its constraints hold |
| 80 | 2026-12-15 | driven switches: a Bool input's connected operand may have double candidates (`double_candidates`), and `File.scalar_primvar_chains` may name a prim's `rigExec:visible`; **the only version a reader opens** |

Versions 6 and 11–16 never appeared on `main`. Files written before version 80
are outside every current reader: bake them again.

### Results that changed without a version

A fix that changes what a rig evaluates to, in records the format already
had, does not move the version. The result then follows the library that
plays the file, not the day it was baked: baking again changes nothing, the
same file gives the old result in a build before the fix and the new one
after it, and a point cache made with an older build differs from what the
rig gives now.

| Date | Commit | What changed | Which rigs |
|---|---|---|---|
| 2026-12-17 | `8884ebc8` | a wire curve mover with `rigExec:driverDeltaFrame = "posed"` measures each driver where its space has carried the curve, so a turned or scaled driver keeps its place when the space moves; base drivers are always measured as a local offset, and with `rigExec:space` a posed offset is not carried again ([Curve Mover](nodes/curve_mover.md)) | those with a `wire` curve mover whose drivers have `rigExec:driverTransformSpaces` and the `posed` delta frame |

## Mover plugin API history (retired)

The mover plugin API was removed after API 8: plugin movers now ship as op
plugins (see [external movers](concepts/external-movers.md)). Its history:

| API | Date | What changed |
|---|---|---|
| 1 | 2026-10-02 | initial plugin registration baseline |
| 2 | 2026-10-03 | plugin movers exported to and replayed from `.rigexec` |
| 3 | 2026-10-05 | own-chain `preceding` reads as entering points |
| 4 | 2026-10-07 | unified evaluation; the plain external-input wire type IDs pinned (the "API4 type IDs") |
| 5 | 2026-10-09 | affine frames and the new movers played in `.rigexec`; what `v0.1.0` shipped |
| 6 | 2026-10-20 | handler and playback kernel grew (harmonics, GPU cloth, patchMover) |
| 7 | 2026-10-21 | naming pass over the handler surface |
| 8 | 2026-11-12 | schema type spelled as `std::string_view`; first field's layout changed |

A `.rigexec` holds a plugin mover as op nodes and lookups; playback runs
them through the op libraries the host passes at `Open`. **Bake with the same
usdRig generation the plugin and runtime come from**.

## Sidecar compatibility

Surveyed 2026-11-17 against each repository's default branch. "Tracks the
checkout" means the repository carries no version pin of its own: it builds
against a sibling `usdRig` checkout and is compatible with exactly that
checkout's range, so rebuild it after any usdRig format or API bump.

| Repository | What it consumes | Pin today | `.rigexec` it reads | Plugin API |
|---|---|---|---|---|
| [usdRig_unreal](https://github.com/usdCharacter/usdRig_unreal) | prebuilt `rigExecRuntime`/`rigExecBinary` static libs and headers vendored under `Source/ThirdParty/RigExecLib` | usdRig commit `3159dca` (2026-10-17), per its `SOURCE.txt` | 20–**24** (its runtime refuses 25+; re-bake or re-vendor) | no mover plugins |
| [usdRig_godot](https://github.com/usdCharacter/usdRig_godot) | compiles `rigExecRuntime`, `rigExecBinary` and `rigExecGraph` from the sibling `usdRig` checkout straight into the GDExtension | tracks the checkout | same range as the checkout it was built against | no mover plugins |
| [usdRig_maya](https://github.com/usdCharacter/usdRig_maya) | `rigExecMaya` bakes at load with the sibling usdRig's `rigExecBake --poseable` and plays the bake with the runtime from the same build; the sidecar installs against usdRig's installed SDK | tracks the checkout | bake and playback share one build, so compatible by construction | no mover plugins |
| [usdRig_blender](https://github.com/usdCharacter/usdRig_blender) | links the installed `rigExecRigging`/`rigExec`/`rigExecScene` SDK; translates `.blend` to native USD rigs | tracks the installed SDK (built against usdRig `main`) | none — it sits on the authoring side of the bake, no `.rigexec` involved | n/a; must load the SDK it was compiled against |
| `usdRig_ios` (closed) | usdview for iPad: RigExec evaluator, `rigExecImaging`, and the usdview plugins from a sibling usdRig checkout | tracks the checkout | full evaluator/playback of the checkout | follows the checkout |
| `usdRig_android` (closed) | Android port of the iPad viewer; sibling checkouts as on iOS | tracks the checkout | full evaluator/playback of the checkout | follows the checkout |
| [usdRig_movers](https://github.com/usdCharacter/usdRig_movers) | external mover plugins (Profile Mover, Curvenet Adjuster) built against the retired mover plugin API | **usdRig v0.1.0, API 5** (asserted in its test) | follows the host usdRig it loads into | 5 — **drift**; current hosts no longer load mover plugins, so it must be ported to an op plugin. Tracked in [usdRig_movers#3](https://github.com/usdCharacter/usdRig_movers/issues/3) |

The known drifts as of this survey:

- **usdRig_movers targets the retired mover plugin API** (5) and cannot load
  in a current host until ported to an op plugin — [usdRig_movers#3](https://github.com/usdCharacter/usdRig_movers/issues/3).
- **usdRig_unreal's vendored runtime reads only up to format 24**, so `.rigexec`
  files baked by current usdRig (writer 68) refuse to open there until the
  plugin re-vendors its libraries from a current usdRig commit.
- Godot, Maya, iOS and Android follow their checkouts and have no drift while
  they build against the same usdRig they bake with.

## Bumping a version: maintainer checklist

When a record layout or handler ABI changes:

1. `.rigexec`: raise `RigExecFormatVersion` in `libs/rigExecBinary/format.h`;
   if old files stop opening, raise `RigExecFormatOldestReadable`, its
   `static_assert` in `format.cpp`, and the range tests together.
2. Plugin ABI: raise `kRigExecRegistryAbiVersion` in
   `libs/rigExec/api/registry.h` when the op registry ABI changes, or
   `kRigExecExternalOpBinderAbiVersion` in `libs/rigExecScene/externalOps.h`
   when the binder ABI changes, and update the current-contract table.
3. Add a row to the history tables on this page.
4. Update the pinned consumers: re-vendor the libraries and refresh
   `SOURCE.txt` in usdRig_unreal; rebuild the usdRig_maya, usdRig_godot,
   usdRig_blender and mobile builds against the new usdRig; rebuild
   usdRig_movers.
5. Bake fixtures shipped to sidecars (the Godot demo assets, Unreal example
   content, Maya biped bakes) need re-baking with the same generation.
