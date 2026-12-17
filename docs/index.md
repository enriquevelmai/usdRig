# Node reference

One page per operator: what it does, how to wire it, every
parameter, and a minimal animated example. Each example stage
lives in [examples](examples/) and plays in `usdview` via
`bin\launch_usdview.bat`; the GIF on each page is rendered
live from that stage by `docs/render_media.py`, an offscreen
Storm viewport with the rig guides on.

## Concepts

| | Page | About |
|---|---|---|
| ![How operators fire](../icons/concept.png) | [How operators fire](concepts/how-operators-fire.md) | The mental model and the evaluation order behind every rig in usdRig — who reads what, who writes what, and when. |
| ![Evaluation and independent checks](../icons/concept.png) | [Evaluation and independent checks](concepts/baked-vs-dynamic.md) | One production operation graph for native, frozen and runtime evaluation, with optional independent judges. |
| ![What warming does](../icons/concept.png) | [What warming does](concepts/frame-cache-warming.md) | The per-frame cache in one page: what warms, what you see, what it costs, and the switches. |
| ![Tutorial: a rolling ball rig](../icons/concept.png) | [Tutorial: a rolling ball rig](concepts/tutorial-rolling-ball.md) | Hand-build a rolling ball in usdview and Noodles, with a complete video and a screenshot for every step. |
| ![Compression-driven wrinkles](../icons/concept.png) | [Compression-driven wrinkles](concepts/wrinkle-deformation.md) | How compression and a stable fold guide produce quasistatic wrinkles, with pins, attachment bounds, and local collision planes. |
| ![Secondary motion and cloth](../icons/concept.png) | [Secondary motion and cloth](concepts/secondary-motion.md) | How the harmonics constraint and the cloth mover read the frames before the current one, inside the one evaluation loop, live, in background caches and in .rigexec playback. |
| ![Soft modification](../icons/concept.png) | [Soft modification](concepts/soft-modification.md) | A handle that moves, turns and scales a round patch of a surface about its own pivot, from a sphere weight and three matrix movers. |
| ![RigLogic behaviours](../icons/concept.png) | [RigLogic behaviours](concepts/riglogic.md) | RigLogic's radial-basis solvers, ML morph deformer and animated maps in RigExec, where each one comes from, and the examples that show them. |
| ![Proxy avars](../icons/concept.png) | [Proxy avars](concepts/proxy-avars.md) | One animated value shown on several controls, authored as a single connection, and what a host does when an animator edits it. |
| ![External mover plugins](../icons/concept.png) | [External mover plugins](concepts/external-movers.md) | Build and register point movers from a separate repository as op plugins for native, frozen and .rigexec evaluation. |
| ![Live evaluator inspection](../icons/concept.png) | [Live evaluator inspection](concepts/live-evaluator-inspection.md) | Attach the optional rigExec_viz tool to usdview and read a session's operation graph and per-operation thread timings. |
| ![Paths and walking](../icons/concept.png) | [Paths and walking](concepts/paths.md) | Drive a rig along a BasisCurves path by arc length, author and edit the path, and steer a baked program with a moving window. |
| ![2D skeletons, binding and smart-bone step tables](../icons/concept.png) | [2D skeletons, binding and smart-bone step tables](concepts/skeletons-2d.md) | Flat cut-out rigs: bones, the skeleton solve, binding artwork to bones, and dials whose step tables drive whole action frames. |
| ![Weight display in usdview](../icons/concept.png) | [Weight display in usdview](concepts/weight-display.md) | Choose volume guides and surface color mappings for resolved weight fields. |
| ![Licensing and provenance](../icons/concept.png) | [Licensing and provenance](concepts/licensing.md) | What the project MIT license covers, which files keep upstream terms, and how the legal texts travel to installs and archives. |
| ![usdNoodles graph editor architecture](../icons/concept.png) | [usdNoodles graph editor architecture](concepts/graph-editor-architecture.md) |  |

## Rig

| | Node | Does |
|---|---|---|
| ![Rig Root](../icons/rig_root.png) | [Rig Root](nodes/rig_root.md) | The prim that makes a namespace a rig: partition, discovery root, evaluation unit. |

## Transform providers

| | Node | Does |
|---|---|---|
| ![Control](../icons/control.png) | [Control](nodes/control.md) | The animator's handle: animation is authored on its avars. |
| ![Joint](../icons/joint.png) | [Joint](nodes/joint.md) | A posed output of the rig: solvers write it, movers read it. |
| ![Space Switch](../icons/concept.png) | [Space Switch](nodes/space_switch.md) | Gives a control a labelled list of parent spaces, selected or blended by an index. |
| ![Auto Clavicle](../icons/concept.png) | [Auto Clavicle](nodes/auto_clavicle.md) | Carries the shoulder with the arm's swing in FK or IK. |
| ![Bone Frame](../icons/concept.png) | [Bone Frame](nodes/bone_frame.md) | Evaluates joint channels with explicit scale and location inheritance. |
| ![Copy Frame](../icons/concept.png) | [Copy Frame](nodes/copy_frame.md) | Copies a live frame, optionally retaining incoming translation. |
| ![Mapped Frame](../icons/concept.png) | [Mapped Frame](nodes/mapped_frame.md) | Transfers source rest-to-pose motion onto a target rest frame. |
| ![Skin Influence](../icons/concept.png) | [Skin Influence](nodes/skin_influence.md) | Builds an explicit owner-follow and rest-to-pose skin matrix. |
| ![Armature Parent](../icons/concept.png) | [Armature Parent](nodes/armature_parent.md) | Applies a source rest-to-pose map over an incoming owner frame. |

## Solvers

| | Node | Does |
|---|---|---|
| ![FK Chain](../icons/fk_chain.png) | [FK Chain](nodes/fk_chain.md) | Composes per-control local animation down a joint hierarchy. |
| ![Two-Bone IK](../icons/two_bone_ik.png) | [Two-Bone IK](nodes/two_bone_ik.md) | Aims a two-segment limb at an effector with pole-vector control. |
| ![Spring IK](../icons/spring_ik.png) | [Spring IK](nodes/spring_ik.md) | Folds a leg of three segments or more at an effector, its inner joints sharing the bend. |
| ![Spline IK](../icons/spline_ik.png) | [Spline IK](nodes/spline_ik.md) | Lays a joint chain along a curve built from three controls. |
| ![Blend Point Frames](../icons/blend_point_frames.png) | [Blend Point Frames](nodes/blend_point_frames.md) | Blends two solver poses per joint under one weight. |
| ![Twist Distribution](../icons/twist_distribution.png) | [Twist Distribution](nodes/twist_distribution.md) | Unwinds roll between two frames across N interpolated frames. |
| ![Ribbon](../icons/ribbon.png) | [Ribbon](nodes/ribbon.md) | Samples a driver curve into transported frames for wrap deformers. |
| ![Joint Group](../icons/concept.png) | [Joint Group](nodes/joint_group.md) | API schema that makes a prim (conventionally a Scope) a group of alternative chains among a solver's joints: exactly one member chain is active at a time. |

## 2D skeletons

| | Node | Does |
|---|---|---|
| ![Skeleton 2D](../icons/concept.png) | [Skeleton 2D](nodes/skeleton_2d.md) | Solves a flat cut-out skeleton: bone channels, flips, locks and targets, one frame per bone. |
| ![Bone 2D](../icons/concept.png) | [Bone 2D](nodes/bone_2d.md) | API schema that makes a joint one bone of a 2D skeleton. |

## Constraints

| | Node | Does |
|---|---|---|
| ![Aim Constraint](../icons/aim_constraint.png) | [Aim Constraint](nodes/aim_constraint.md) | Rotates targets so a local axis points at blended sources. |
| ![Position Constraint](../icons/position_constraint.png) | [Position Constraint](nodes/position_constraint.md) | Moves one provider to the weighted average of its sources' origins. |
| ![Rotation Constraint](../icons/rotation_constraint.png) | [Rotation Constraint](nodes/rotation_constraint.md) | Copies orientation from blended sources, leaving position alone. |
| ![Scale Constraint](../icons/scale_constraint.png) | [Scale Constraint](nodes/scale_constraint.md) | Copies blended source scale onto one target, per axis. |
| ![Parent Constraint](../icons/parent_constraint.png) | [Parent Constraint](nodes/parent_constraint.md) | Carries a target with its sources — position and rotation — under a per-source offset; weight attaches and releases. |
| ![Single-Chain IK Constraint](../icons/single_chain_ik_constraint.png) | [Single-Chain IK Constraint](nodes/single_chain_ik_constraint.md) | Re-poses an existing joint chain of any length onto an effector goal. |
| ![IK/FK Match Constraint](../icons/concept.png) | [IK/FK Match Constraint](nodes/ikfk_match_constraint.md) | Keeps a switchable limb's inactive half on its joints and publishes the values a switch authors. |
| ![Harmonics Constraint](../icons/concept.png) | [Harmonics Constraint](nodes/harmonics_constraint.md) | Secondary motion: overshoot, lag and jiggle of one joint or control from the frames before the current one. |
| ![Constraint Frame](../icons/concept.png) | [Constraint Frame](nodes/constraint_frame.md) | Computes ordered affine constraints in explicit owner and target spaces. |

## Geometry movers

| | Node | Does |
|---|---|---|
| ![Matrix Mover](../icons/matrix_mover.png) | [Matrix Mover](nodes/matrix_mover.md) | Carries points by a provider's rigid delta under a weight field. |
| ![Skin Mover](../icons/skin_mover.png) | [Skin Mover](nodes/skin_mover.md) | Blends many influences per point in one pass, UsdSkel-style. |
| ![Layered Skin Mover](../icons/concept.png) | [Layered Skin Mover](nodes/layered_skin_mover.md) | Applies masked linear or dual-quaternion skin over a point revision. |
| ![Blendshape Mover](../icons/blendshape_mover.png) | [Blendshape Mover](nodes/blendshape_mover.md) | Sums sculpted blend channels into one delta pass. |
| ![Curve Mover](../icons/curve_mover.png) | [Curve Mover](nodes/curve_mover.md) | Transports points through a solver's frame array, follows a NURBS wire curve, or emits frame origins. |
| ![Lattice Mover](../icons/lattice_mover.png) | [Lattice Mover](nodes/lattice_mover.md) | Deforms points through a legacy cage or a regular interpolation grid. |
| ![Surface Mover](../icons/surface_mover.png) | [Surface Mover](nodes/surface_mover.md) | Drapes points onto an animated driver surface. |
| ![Surface Binding Mover](../icons/concept.png) | [Surface Binding Mover](nodes/surface_binding_mover.md) | Follows fixed barycentric attachments with vector offsets. |
| ![Patch Mover](../icons/concept.png) | [Patch Mover](nodes/patch_mover.md) | Sticks points onto a NURBS patch at controller-drivable UV coordinates. |
| ![Smooth Mover](../icons/smooth_mover.png) | [Smooth Mover](nodes/smooth_mover.md) | Relaxes points with uniform Laplacian smoothing. |
| ![Delta Mush Mover](../icons/concept.png) | [Delta Mush Mover](nodes/delta_mush_mover.md) | Smooths deformation and restores transported rest detail. |
| ![Wrinkle Mover](../icons/concept.png) | [Wrinkle Mover](nodes/wrinkle_mover.md) | Solves coherent compression-driven folds on an already deformed mesh. |
| ![Cloth Mover](../icons/concept.png) | [Cloth Mover](nodes/cloth_mover.md) | Cloth with painted anisotropic materials, attachments and contact, simulated over the frames before the current one. |
| ![Volume Correct Mover](../icons/volume_correct_mover.png) | [Volume Correct Mover](nodes/volume_correct_mover.md) | Pulls a deformation back toward its rest bound volume. |
| ![ML Mover](../icons/concept.png) | [ML Mover](nodes/ml_mover.md) | A neural morph deformer: a small network maps the pose to morph weights. |
| ![ML Output](../icons/concept.png) | [ML Output](nodes/ml_output.md) | One output of an ML mover's network, and the float it publishes. |

## Blend channels

| | Node | Does |
|---|---|---|
| ![Blend Input](../icons/blend_input.png) | [Blend Input](nodes/blend_input.md) | One weighted channel of sculpted targets inside a blendshape pass. |
| ![Blend Sample](../icons/blend_sample.png) | [Blend Sample](nodes/blend_sample.md) | One sculpted target at a fixed channel activation. |

## Pose space

| | Node | Does |
|---|---|---|
| ![Pose Interpolator](../icons/pose_interpolator.png) | [Pose Interpolator](nodes/pose_interpolator.md) | Turns a driver's rotation into one float per authored pose. |
| ![Pose](../icons/pose.png) | [Pose](nodes/pose.md) | One place the driver can be, and the float it publishes when the driver gets there. |
| ![Animated Maps](../icons/concept.png) | [Animated Maps](nodes/animated_maps.md) | RigLogic's animated maps: [0, 1] mask values from control values, for shaders, or unclamped step tables. |
| ![Animated Map](../icons/concept.png) | [Animated Map](nodes/animated_map.md) | One conditional table of an Animated Maps node, and its value. |

## Weights

| | Node | Does |
|---|---|---|
| ![Static Weight](../icons/static_weight.png) | [Static Weight](nodes/static_weight.md) | A painted, time-invariant weight field over moved points. |
| ![Dynamic Weight](../icons/dynamic_weight.png) | [Dynamic Weight](nodes/dynamic_weight.md) | The joint is frozen; only the painted field is animated. |
| ![Sphere Weight](../icons/sphere_weight.png) | [Sphere Weight](nodes/sphere_weight.md) | A ball of influence: radial falloff generated from a placed volume. |
| ![Plane Weight](../icons/plane_weight.png) | [Plane Weight](nodes/plane_weight.md) | A half-space gradient: everything past the placed plane is weighted in. |
| ![Curve Weight](../icons/curve_weight.png) | [Curve Weight](nodes/curve_weight.md) | A tube of influence around a curve's control polygon. |
| ![Combine Weight](../icons/combine_weight.png) | [Combine Weight](nodes/combine_weight.md) | Folds several weight fields into one under a single mode. |

## Property math

| | Node | Does |
|---|---|---|
| ![Float Math Mover](../icons/float_math_mover.png) | [Float Math Mover](nodes/float_math_mover.md) | Arithmetic on one scalar channel: add, clamp, remap, blend, curve, quantize, path. |
| ![Vec3f Math Mover](../icons/vec3f_math_mover.png) | [Vec3f Math Mover](nodes/vec3f_math_mover.md) | Component-wise arithmetic on one vector-valued property. |
| ![Matrix Math Mover](../icons/matrix_math_mover.png) | [Matrix Math Mover](nodes/matrix_math_mover.md) | Multiplies or blends one matrix channel. |

## Shading

| | Node | Does |
|---|---|---|
| ![Surface Projector](../icons/concept.png) | [Surface Projector](nodes/surface_projector.md) | Publishes a frame riding a deforming surface to its shader, as a matrix primvar. |
| ![Driven Visibility](../icons/concept.png) | [Driven Visibility](nodes/driven_visibility.md) | API schema that lets a rig show and hide a Gprim: a property mover writes `rigExec:visible` and zero hides the prim. |

## Interface

| | Node | Does |
|---|---|---|
| ![Picker](../icons/picker.png) | [Picker](nodes/picker.md) | A character's control picker panel, shipped as scene data. |
| ![Picker Panel](../icons/picker_panel.png) | [Picker Panel](nodes/picker_panel.md) | One sub-tab of a picker: a 2D canvas of buttons. |
| ![Picker Button](../icons/picker_button.png) | [Picker Button](nodes/picker_button.md) | One clickable shape: selects controls, flips a switch, or decorates. |
| ![Touch Regions](../icons/touch_regions.png) | [Touch Regions](nodes/touch_regions.md) | Named face sets that turn the model itself into the control picker. |
| ![Touch Region](../icons/touch_region.png) | [Touch Region](nodes/touch_region.md) | A named set of mesh faces that selects the control posing them. |

Implementation and design notes live in [specs](specs/).
