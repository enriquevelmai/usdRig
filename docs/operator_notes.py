"""Hand-written prose for the UsdRig node pages (see build_pages.py).

Each entry supplies the user-facing description, wiring table, example
story, tips, and cross-links for one operator. Parameter reference comes
straight from libs/rigExecSchema/schema.usda at generation time.

Three optional keys steer the media: "example_key" points a page at another
operator's stage in docs/examples/ instead of its own, "no_gif" marks
a page that renders no GIF of its own, such as one that documents an
annotation rather than a motion (such a page still links a stage if it sets
"example_key"),
and "extra_gifs" lists (GIF name, repo-relative stage, caption) for more
GIFs shown in the page's Example section.
"""

CATEGORIES = [
    ("Rig", ["rig_root"]),
    ("Transform providers", ["control", "joint", "space_switch", "auto_clavicle",
                             "bone_frame", "copy_frame", "mapped_frame",
                             "skin_influence", "armature_parent"]),
    ("Solvers", ["fk_chain", "two_bone_ik", "spring_ik", "spline_ik",
                 "blend_point_frames", "twist_distribution", "ribbon",
                 "joint_group"]),
    ("2D skeletons", ["skeleton_2d", "bone_2d"]),
    ("Constraints", ["aim_constraint", "position_constraint",
                     "rotation_constraint", "scale_constraint",
                     "parent_constraint", "single_chain_ik_constraint",
                     "ikfk_match_constraint", "harmonics_constraint",
                     "constraint_frame"]),
    ("Geometry movers", ["matrix_mover", "skin_mover", "layered_skin_mover", "blendshape_mover",
                         "curve_mover", "lattice_mover", "surface_mover", "surface_binding_mover", "patch_mover",
                         "smooth_mover", "delta_mush_mover", "wrinkle_mover", "cloth_mover",
                         "volume_correct_mover",
                         "ml_mover", "ml_output"]),
    ("Blend channels", ["blend_input", "blend_sample"]),
    ("Pose space", ["pose_interpolator", "pose", "animated_maps", "animated_map"]),
    ("Weights", ["static_weight", "dynamic_weight", "sphere_weight",
                 "plane_weight", "curve_weight", "combine_weight"]),
    ("Property math", ["float_math_mover", "vec3f_math_mover",
                       "matrix_math_mover"]),
    ("Shading", ["surface_projector", "driven_visibility"]),
    ("Interface", ["picker", "picker_panel", "picker_button",
                   "touch_regions", "touch_region"]),
]

OPERATORS = {
    "rig_root": {
        "title": "Rig Root",
        "schema": "RigExecRoot",
        "no_gif": True,
        "example_key": "two_bone_ik",
        "summary": "The prim that makes a namespace a rig: partition, discovery root, evaluation unit.",
        "description": """Every rig is one `RigExecRoot` prim and everything composed
beneath it. The root declares no membership lists: a `RigExecControl` under it
is a control, a `RigExecJoint` is a joint output, a placed volume prim is a
weight field, and a prim carrying `rigExec:moves` anywhere beneath
the root is a mover. It is what a host activates — one rig, or every
`RigExecRoot` on the stage — and it is the unit that compiles, publishes a
generation, and carries the pose diagnostics. It is Imageable but deliberately
not Xformable, so guide bounds propagate up to the enclosing asset for camera
framing while the rig itself never adds a transform.""",
        "how_it_works": """Nothing on the root evaluates per frame; it is read during the
evaluator's compile phase, in the discover-and-validate pass. Compile walks the
composed namespace beneath the root and collects controls, joints, pose
interpolators, placed volume weights, and aggregate solvers by prim type
anywhere under it, then walks the WHOLE RIG in reverse-sibling post-order —
descendants before their parent, and the *bottom* sibling branch in usdview
first — to number ONE pose stack of joint-writing solvers and frame
constraints, of which the mover order is a restriction; the walk uses the standard
`UsdPrimRange` predicate, so a deactivated or unloaded branch is simply not
part of the rig and changing that is a structural (rig-recompiling) edit
rather than a value edit. A rig that finds no controls, joints, volume weights,
and no movers at all is a compile error ("Rig publishes no outputs"), and every
mover target is checked against the root's *parent* prim, which is the rig
asset and the boundary of what the rig may write. The evaluator compiles one
production operation graph. Scene sampling, detached frozen jobs, and binary
playback execute typed declarations through that graph; reference checks are
optional judges and do not choose an evaluation path.""",
        "wiring": [
            # Type-based discovery over the whole subtree:
            # rigEvaluatorDependencies.cpp:208 (_DiscoverControls), :136
            # (_DiscoverJointOutputs), :189 (pose interpolators), :221 (volume
            # weights), :247 (aggregate solvers). Each is a UsdPrimRange(rig)
            # type-name walk (joints also take the RigExecJoints that operators
            # name on rigExec:joints); no manifest and no relationship on the
            # root itself.
            ("(namespace)", "Everything composed beneath the root is the rig; controls, "
             "joints, solvers, and weight volumes are discovered by prim type.", "-"),
            # No child NAME is looked up: _DiscoverMovers walks the whole rig
            # in reverse-sibling post-order and carrying rigExec:moves is what
            # makes a prim a mover (rigEvaluatorValidation.cpp _DiscoverMovers,
            # rigEvaluatorInputs.cpp _GetMoverExecutionOrder; covered by
            # tests/python/test_mover_discovery.py). A Movers scope is
            # conventional grouping, and an absent one is legal.
            ("`Movers` child", "The conventional scope for movers: discovery is by "
             "`rigExec:moves` anywhere beneath the root; the scope only groups "
             "them in the walk order.", "no"),
            # assetRoot = _rigPath.GetParentPath() (rigEvaluatorValidation.cpp:508)
            # and the HasPrefix check that rejects anything outside it (:520).
            ("(parent prim)", "The rig root's parent is the asset: movers may only target "
             "prims under it, and geometry lives there too.", "-"),
        ],
        "param_groups": [],
        "example": """Every shipped example is one of these: `two_bone_ik.usda` puts a
`RigExecRoot` named `Rig` inside the `IkAsset` Xform, with `Controls`,
`Solvers`, `Joints`, `Weights`, and `Movers` scopes beneath it and the deformed
cards in a sibling `Geom` scope. The scope names are all convention — the
compiler discovers by prim type — and the geometry sits
under `IkAsset` because that parent is what bounds the rig's write set.""",
        "tips": [
            "Keep the deformed geometry inside the same asset prim as the rig: "
            "compile sets aside a mover whose target is outside the rig root's "
            "parent, with \"targets outside the rig asset\", and that mover "
            "writes nothing.",
            "Order two movers that write the same target — or a solver against a "
            "constraint, or two solvers against each other, which are all steps "
            "of ONE pose stack — by arranging them in namespace: nesting, or "
            "`reorder nameChildren` on their parent. The bottom composed sibling "
            "executes first, the compiler reads the final composed order and "
            "nothing about how it arose, and nothing else breaks a tie. Put "
            "`Solvers` at the bottom of the rig root for the classic \"solve, "
            "then revise\" shape.",

        ],
        "see_also": [
            ("control", "Control"),
            ("joint", "Joint"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "control": {
        "title": "Control",
        "schema": "RigExecControl",
        "summary": "The animator's handle: animation is authored on its avars.",
        "description": """A control is the rig's interaction surface. An animator keys its
translation, rotation, scale, and spin avars, and solvers and movers read
the resulting posed frame. Controls draw a viewport guide at the posed
origin — `sphere`, `circle`, `box`, `cube`, `diamond` or `pyramid`, drawn
as curves (`wire`) or as solids (`geometry`), or `custom` wire polylines
from `guide:points` — so the handle can be picked
directly; unlike joints and solvers, a control is not a diagnostic, so it
keeps the default render purpose.""",
        "how_it_works": """A control is an input: no solver writes it, and its base frame
comes from `rest:space` plus the avars each frame: translations and Euler
rotations compose over the rest offset inside the selected parent and
default spaces (`avars * posed:defaultSpace *
inverse(parent:defaultSpace) * parent:space`), and scale avars apply
before rotation and translation. A pose constraint that names the control
on `rigExec:moves`, such as a harmonics jiggle, revises it in the pose
phase, and a consumer that reads `final` sees the revision. Anything
downstream — an FK chain listing the control, a constraint naming it as a
source, a matrix mover reading its frame — follows the animated result
with no further wiring.""",
        "wiring": [
            # A control declares no evaluation input relationships of its own (it
            # adds avars:s*, guide:*, rigExec:channelSpaces and
            # rigExec:translationEnabled to RigExecXformable,
            # schema.usda:141-309; guide:source is read only by imaging and
            # rigExec:channelSpaces only by the usdview manipulator); consumers
            # name it. FK chain: rigExec:controls is required. Matrix mover frames:
            # libs/rigExec/internal/movers/matrixMover.cpp:223-226 rejects a matrix mover
            # whose rigExec:transform does not have exactly one target, and
            # _BindMatrixMover (matrixMover.cpp:100-118) binds that provider, or
            # its frame-chain head for `final`, into the compiled revision.
            ("(none)", "Controls are read by solvers, constraints, and movers; "
             "they take no input relationships.", "-"),
        ],
        "param_groups": [
            ("Control channel", "RigExecControlAPI"),
            ("Transform provider", "RigExecXformable"),
        ],
        "example": """Twelve controls in a 6x2 grid draw every built-in `guide:shape` in
every `guide:drawMode`. Left to right in both rows: sphere, circle, box, cube,
diamond, pyramid — `box` is the planar square lying flat in XZ, `cube` the
solid six-sided one. The top row is `wire` (the guide is drawn as curves),
the bottom row `geometry` (the same shape drawn as a solid). All twelve
carry the same animation — `avars:ry` 0 → 90°, `avars:rz` 0 → 22° and
`avars:ty` 0 → 0.25 by 1012, back to 0 by 1024 — and all twelve do real work: each
feeds an FK chain that poses a joint resting at the control, and a matrix
mover carries the grey card a unit below it. Watch either row against the
blue rest outline the cards leave behind: `ry` spins the card about the
handle's own origin, `rz` tips it out of the ground plane, and `ty` lifts
it clear of the outline. The rotation is what the round shapes could not
show on their own — a sphere or a circle turned about its symmetry axis
looks identical — so the card is where the frame's motion becomes
visible.""",
        "tips": [
            "Keep `rest:space` at the handle's bind pose and animate only the "
            "avars; rest edits re-proportion every downstream solve.",
            "To show one avar on a second control, connect the second control's "
            "avar to it: a [proxy avar](../concepts/proxy-avars.md). Animation "
            "stays on the avar the connection points at, and a host edits that "
            "one.",
            # No guide:* token is read anywhere in libs/rigExec (the evaluator);
            # only the imaging plugin consumes them, and an unrecognized pair
            # resolves to no guide at all in _FindControlGuideShape
            # (libs/rigExecImaging/sceneIndices.cpp:1216).
            "`guide:shape` and `guide:drawMode` change the pickable viewport "
            "guide without touching evaluation; a pair the build does not draw "
            "synthesizes no guide at all rather than falling back to one.",
            # guide:wireWidth is only consulted on the basisCurves path
            # (libs/rigExecImaging/sceneIndices.cpp:1320-1323), and it is authored in
            # the unit shape's pre-scale units, so guide:scaleX/Y/Z multiply it.
            "`guide:wireWidth` is in the unit shape's local units — the drawn "
            "width is scaled by `guide:scaleX/Y/Z` along with the shape — and "
            "`geometry` draw mode ignores it entirely.",
        ],
        "see_also": [
            ("joint", "Joint"),
            ("fk_chain", "FK Chain"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "joint": {
        "title": "Joint",
        "schema": "RigExecJoint",
        "summary": "A posed output of the rig: solvers write it, movers read it.",
        "description": """A joint is where solved posing becomes readable data.
`rigExec:joints` is an ordered write and not an exclusive claim: any number of
aggregate solvers may name one joint, and any number of pose constraints may
name it on `rigExec:moves`. All of them are steps of one kind in ONE
hierarchical stack, ordered by the composed namespace of the whole rig — the
bottom sibling first — and by nothing else. A constraint that sits BELOW a
solver runs before it and feeds it: the frame it leaves becomes that solver's
rest reference. A constraint ABOVE it revises the solver's output, which is the
classic shape and the one you get by putting `Solvers` at the bottom of the
rig. Joints nest in the namespace to form the hierarchy, and
usdview draws each joint as a guide sphere with a cone to every nested
child.""",
        "how_it_works": """The compiler builds one chain per joint out of every step that
writes it — the solvers that name it and the constraints that move it — in the
rig's hierarchical order, and the pose phase runs that chain. Steps
of different chains are ordered only where one reads a frame the other
writes, so unrelated joints may be posed in parallel. A solver
extracts the joint's element from its frame array and REPLACES whatever stood
there, measuring the joint from the frame the preceding steps left; a
constraint reads that same incoming frame and writes a revised one over it. A
joint no solver names is still evaluated — it follows its namespace parent's
posed space with its own rest offset and avars — and a joint with no step
before a solver hands that solver its authored `rest:space` rest, which is why
constraints that all sit above a rig's solvers never change what those
solvers measure. A mover reads the `base` frame — the joint after the LAST SOLVER in the
chain — unless it asks for `final`, which is the top of the chain, or names a
prim, which is the joint as of when the walk finished with it.""",
        "wiring": [
            # rigEvaluatorCompile.cpp records every solver that names a joint
            # (newJointBinding, :1111) and orders each joint's writers by the
            # pose stack ordinal alone (:3080-3162); a joint no solver names at
            # all is legal (every RigExecJoint under the rig is discovered by
            # type and publishes a frame regardless,
            # rigEvaluatorDependencies.cpp:136), which is why this is "-".
            ("(posed by)", "Any number of solvers' `rigExec:joints` name this joint; "
             "the writes stack in hierarchical order and the last one supplies "
             "its base frame.", "-"),
            # rigEvaluatorCompile.cpp:1998-2000 pushes each constraint onto a
            # per-target LIST, so the count is unbounded; in
            # examples/biped/Biped.usda 27 of the 262 joints carry more than one
            # (22 with two, 5 with three).
            # Ordering is the pose stack ordinal (_GetPoseStackOrder): the
            # per-joint writer chain orders a joint's writers, and a frame
            # read orders a reader against the writers of that frame;
            # nothing else orders two constraints
            # (rigEvaluatorCompile.cpp, SolverSchedule.ConstraintDeps).
            ("(revised by)", "Any number of pose constraints name this joint on "
             "`rigExec:moves`. They occupy the SAME hierarchical stack as the "
             "solvers: one above a solver revises its output, one below feeds "
             "it.", "-"),
        ],
        "param_groups": [
            ("Transform provider", "RigExecXformable"),
        ],
        "example": """A three-joint arm whose wrist is written twice. The FK chain poses
shoulder, elbow, and wrist from three controls as the elbow control curls 70
degrees, then an aim constraint re-aims the wrist at a fixed anchor above and
beyond the hand in the pose phase. Each panel is skinned rigidly to its own
joint (Upper to Shoulder, Fore to Elbow, Hand to Wrist) and reads the `final`
phase, so the long hand panel keeps pointing at the anchor while the forearm
swings out from under it. In the GIF the pale spheres at the shoulder, elbow
and wrist are the joints themselves and the tapered wire between each pair is
the bone that the namespace nesting creates; the dashed line from the wrist to
`Anchor` is the pose-phase aim revision, not a control link. `ShoulderCtl` is
deliberately left unanimated, so the Upper panel sits on its own rest ghost
for the whole loop and the only motion in frame comes from the one driver.""",
        "tips": [
            # Hierarchy is namespace nesting and the guide cones follow it:
            # schema.usda RigExecJoint doc (libs/rigExecSchema/schema.usda:458-465).
            # rest:space is "relative to the namespace frame provider's rest
            # frame" (libs/rigExecSchema/schema.usda:364).
            "Nest joints (Elbow inside Shoulder) so hierarchy, guides, and FK "
            "composition all agree — and remember `rest:space` is measured from "
            "the parent joint's rest, not from the world.",
            # The solver stack: the pose stack ordinal alone orders a joint's
            # writers (rigEvaluatorCompile.cpp:3080-3162). Unlimited constraints
            # per joint: rigEvaluatorCompile.cpp:1998-2000.
            "Several solvers may pose one joint, and pose constraints are steps "
            "of the same kind in the same stack: the order is the composed "
            "namespace of the whole rig and nothing else, bottom sibling first. "
            "Put `Solvers` at the bottom of the rig to get the classic \"solve, "
            "then revise\" shape; a constraint that ends up BELOW a solver feeds "
            "it instead — every solver kind composes over the frame the steps "
            "below it left, so nothing is discarded either way.",
            # The consumed-solver relaxation: rigEvaluatorCompile.cpp:837-890 and
            # :1085-1093, which is how examples/biped/Biped.usda lets
            # leg_l_twoBoneIk, leg_l_fkChain and leg_l_ikfk all list ankle_l_def.
            "A solver whose output another solver reads is naming joints for "
            "their rests, not claiming them, so an IK and an FK chain can both "
            "list the chain that their IK/FK blend actually poses.",
            # skeleton2dTranslation.cpp: the parent is the nearest RigExecJoint
            # ancestor, the tip the first RigExecJoint child.
            "The bones of a [2D skeleton](skeleton_2d.md) are plain nested "
            "joints too: their namespace is their hierarchy, and a bone runs "
            "to its first child joint, an `End` joint for a leaf.",
        ],
        "see_also": [
            ("fk_chain", "FK Chain"),
            ("aim_constraint", "Aim Constraint"),
            ("matrix_mover", "Matrix Mover"),
            ("skeleton_2d", "Skeleton 2D"),
        ],
    },
    "auto_clavicle": {
        "title": "Auto Clavicle",
        "schema": "RigExecAutoClavicle",
        "summary": "Carries the shoulder with the arm's swing in FK or IK.",
        "no_gif": True,
        "description": """Auto Clavicle translates the limb's root control according
to its swing. The controls and joints below that root follow the translation.
The authored swing poses determine how far the shoulder carries the arm.""",
        "how_it_works": """Frame and scalar reads declare dependencies in the existing
evaluation graph. The target's compose operation applies the shared numerical
kernel; there is no separate clavicle evaluation pass. Descendants of the
target are measured against its entering pose, preventing feedback from the
translation being calculated. Independent providers retain their producer
dependencies. Native, frozen and binary playback use the same swing kernel.""",
        "wiring": [
            ("`rigExec:target`", "The one transform provider to translate.", "yes"),
            ("`rigExec:pivot`, `rigExec:anchor`", "Providers defining the pivot and reference axes.", "yes"),
            ("`rigExec:fkControls`", "Three controls in upper, lower and terminal order.", "yes"),
            ("`rigExec:ikTarget`, `rigExec:poleControl`", "IK effector and bend-plane control.", "no"),
            ("`rigExec:ikBlendAttribute`, `rigExec:amountAttribute`", "Float or double controls for blending and strength.", "no"),
        ],
        "example": """The biped's `Biped_autoclav.usda` layer carries the shoulder
when its arm rises. Setting the shoulder's `avars:autoClav` to zero disables
that translation; intermediate values reduce it.""",
        "tips": [
            "Use one Auto Clavicle per target provider.",
            "The native graph currently rejects an independently space-switched descendant used as an entering-pose input.",
            "Use explicit input read phases when a scalar depends on a property mover.",
        ],
        "see_also": [("two_bone_ik", "Two Bone IK"), ("fk_chain", "FK Chain"), ("space_switch", "Space Switch")],
    },

    "space_switch": {
        "title": "Space Switch",
        "schema": "RigExecSpaceSwitch",
        "summary": "Gives a control a labelled list of parent spaces, selected or blended by an index.",
        "description": """A space switch replaces one control's PARENT SPACE with
one of an ordered list of sources — world, the chest, the head — chosen by
a live index. It does not write the control's pose: the control keeps
composing from its own avars, so it still drags, still carries its
namespace children, and its avars read as offsets in whichever space is
selected. A whole-number index selects a space exactly; a fractional one
blends the two it lies between, so a switch can be eased instead of
stepped.""",
        "how_it_works": """The switch is read at compile time and changes how its target
composes. In row-vector convention the target's world matrix is
`avars * default:space * inverse(source default:space) * source posed:space`:
the ordinary transform ladder with the namespace parent's pair of spaces
swapped for the selected source's pair. Both halves come from the same
source, so at rest they cancel and every space gives the same answer —
adding a switch never moves a rig at rest. A source that is not a frame
provider (the `RigExecRoot` itself is the idiomatic one) contributes
identity, which is how "world" is spelled. The inherited per-axis masks
act on the delta the space contributes, expressed in the target's own
default frame, and `rigExec:rotationFilters` can pass only the twist of a
source's rotation about `rigExec:twistAxis`, or only the swing, by an
exact swing-twist decomposition, or take only its rotation (`orient`).
The index is an ordinary per-frame input:
the native program, frozen jobs, the frame cache and a `.rigexec`
binary all re-read it every frame, and keying it re-runs only the compose
of the switched control's subtree.""",
        "wiring": [
            ("`rigExec:target`", "The one control (or other transform provider) "
             "whose parent space is switched. Zero or several is a compile error.", "yes"),
            ("`rigExec:sources`", "The spaces, in index order. The rig root (or any "
             "prim that is not a frame provider) means world.", "yes"),
            ("`rigExec:activeSpaceAttribute`", "A float or double property supplying "
             "the index, normally an avar on the control itself; when authored it "
             "wins over `inputs:activeSpace`.", "no"),
            ("`rigExec:space`", "The master whose rest-to-posed motion carries the "
             "whole rig, so a rotation filter does not discard it.", "no"),
        ],
        "param_groups": [
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """A cart slides along a track and a hand control floats above
it. The hand is the cart's sibling, not its child, so in namespace it lives
in world space; the `HandSpaces` switch lists world (the rig root) and the
cart, and reads its index from the hand's own `avars:space`. For the first
eleven frames the index is 0 and the cart drives away beneath a hand that
stays put. Over the next twelve the index eases from 0 to 1 and the hand
glides across onto the cart — halfway at the midpoint, because a fractional
index blends the two spaces. From then on the hand rides the cart out and
home again, and with the cart back at rest both spaces agree, so the loop
closes where it began.""",
        "tips": [
            "Switching mid-pose moves the control: the same avars now mean an "
            "offset in a different space. Matching the pose across a switch is "
            "a tool's job (key the avars at the switch frame), not the "
            "evaluator's.",
            "Put the index on the control the animator already selects, through "
            "`rigExec:activeSpaceAttribute` — an `avars:space` channel keys, "
            "shows in the avar editor and undoes like any other avar.",
            "`inputs:sourceWeights` has no meaning here — the index is the "
            "selector — and authoring it is a compile error rather than a "
            "silent no-op.",
            "A pole vector that should follow a hand's twist but not its swing "
            "takes `rigExec:rotationFilters = [\"all\", \"twist\"]` with "
            "`rigExec:twistAxis` along the forearm.",
            "A source or `rigExec:space` under the switch's own target, with "
            "no other switched control in between, moves with the answer it "
            "feeds: that is a cycle and refuses to compile, as do two "
            "switches that each need the other composed first. A source "
            "under another switched control is fine, even one nested inside "
            "this switch's target: the nested switch resolves first.",
            # skeleton2dTranslation.cpp reads the switch; the compile skips it
            # as a pose step (rigEvaluatorCompile.cpp, PrepareRequests.SpaceSwitches).
            "A switch whose target is a bone of a [Skeleton 2D](skeleton_2d.md) "
            "is read by that skeleton inside its solve, not run as a step of its "
            "own; its sources may then be bones of the skeleton, and the rig "
            "root stands for the skeleton's start frame.",
        ],
        "see_also": [
            ("control", "Control"),
            ("parent_constraint", "Parent Constraint"),
            ("two_bone_ik", "Two-Bone IK"),
            ("skeleton_2d", "Skeleton 2D"),
        ],
    },
    "fk_chain": {
        "title": "FK Chain",
        "schema": "RigExecFkChain",
        "summary": "Composes per-control local animation down a joint hierarchy.",
        "description": """Forward kinematics in its simplest form: one control per joint, each
authoring a local rotation (or translation), composed down the chain so
every joint inherits its ancestors' motion. Use it for tails, spines,
fingers — anywhere the animator wants direct control of every link. The
controls are normally nested one under the next so each handle rides the
one above it, which is what `rigExec:controlSpace = "parentRelative"`
declares.""",
        "how_it_works": """The solver runs in the pose phase: it reads each targeted control's
`computePointFrame` and `computeRestFrame`, forms that control's
rest-to-pose delta, and publishes one aggregate `computePointFrameArray`
whose element N is written to `rigExec:joints`[N] — the two lists are
parallel, so control N poses joint N and joint N inherits the composed
frames above it. `rigExec:controlSpace` decides how the deltas compose:
`world` chains them (W_i = W_(i-1) . A_i) for sibling controls, while
`parentRelative` takes each delta as-is because a nested control's frame
already travels with its parent. The chain MEASURES its deltas from its
*controls'* rests and composes them onto those same rests, except on a
joint that a step below the chain wrote: there the basis is the frame that
step left
([How operators fire](../concepts/how-operators-fire.md#the-order-you-can-predict)).
So a constraint below the chain moves the joint and the chain carries that
displacement through its solve instead of replacing it. Rest offsets between
joints set the bone lengths and pivots — nothing is measured in absolute
numbers — but the solve itself is absolute: unless `rigExec:startFrame`
names the provider the chain hangs from, or `rigExec:startFramePolicy =
"parent"` derives it from the joint hierarchy, the chain ignores whatever
its joints sit under.
A [Joint Group](joint_group.md) listed on `rigExec:jointGroups` picks one of
several alternative chains among the joints: a joint under an inactive member
publishes the frame the chain gives it at rest, carried by the start frame.
Skinning movers then read the posed joints at the `final` phase.""",
        "wiring": [
            # The controls are required; the compiler enforces it from the
            # joint end: a bound joint's element index is checked
            # against the control count
            # (libs/rigExec/internal/rigEvaluatorCompile.cpp:951-957 takes knownCount =
            # rigExec:controls size; 1028-1033 rejects an element >= it).
            # Measured: with this relationship deleted, compile sets the chain
            # aside with "element 0 for .../Seg1 is out of range (solver
            # produces 0 frames)" and every joint stays at its rest.
            ("`rigExec:controls`", "Ordered animator controls, one per joint.", "yes"),
            # NOT enforced: an FkChain with no joints compiles and evaluates
            # (empty targets are skipped at
            # libs/rigExec/internal/rigEvaluatorCompile.cpp:907-909), but nothing then
            # extracts its elements and no joint moves (measured on this stage
            # with the relationship deleted: Seg2 stays at its rest x = 2 at
            # frame 1006 instead of x = 1.88). The ordered list IS the
            # solver->joint binding: libs/rigExec/internal/rigEvaluatorCompile.cpp:1019-1022
            # and :1111, schema.usda:641-645.
            ("`rigExec:joints`", "Ordered nested joints the chain poses; with "
             "none, the solver publishes frames nothing reads.", "no"),
            # Optional attribute, default "world" (schema.usda:549). It must be
            # "parentRelative" whenever the controls are nested, or the parent's
            # motion is composed in twice.
            ("`rigExec:controlSpace`", "`parentRelative` when the controls are "
             "nested under each other; `world` for sibling controls.", "no"),
            ("`rigExec:jointGroups`", "Ordered joint groups (prims with "
             "`RigExecJointGroupAPI`) whose members are joints of this chain; "
             "empty keeps every joint active.", "no"),
        ],
        "param_groups": [],
        # The strip is 10 quads at 0.5 units (x = 0 .. 5, 22 points) and the
        # three RigExecStaticWeight fields are linear ramps, not step columns:
        #   x:     0     0.5   1     1.5   2     2.5   3     3.5   4    4.5  5
        #   Seg1:  1     1     1     0.75  0.5   0.25  0     0     0    0    0
        #   Seg2:  0     0     0     0.25  0.5   0.5   0.5   0.25  0    0    0
        #   Seg3:  0     0     0     0     0     0.25  0.5   0.75  1    1    1
        # Every column sums to 1; the Seg2 column (x = 2) is 0.5/0.5 with Seg1,
        # the midline between Seg2 and Seg3 (x = 3) is 0.5/0.5, and from the
        # Seg3 column (x = 4) on the strip is Seg3's alone. That is what makes
        # both bends
        # draw as arcs of the same kind in the GIF instead of one hard crease
        # at Seg1-Seg2 and one two-facet blend at Seg2-Seg3.
        "example": """Three controls curl a ten-quad strip. C2 is a namespace child of C1
and C3 of C2, each with the same local rest offset as its joint (2 units),
so the rings sit on Seg1/Seg2/Seg3 at x = 0, 2, 4 and each one rides the
one above it — the chain reads them with `rigExec:controlSpace =
"parentRelative"`. One matrix mover per joint skins the strip through a
linear weight ramp, so each joint hands its influence to the next across a
two-unit span: the column on Seg2 is split 0.5 with Seg1, the midline
between Seg2 and Seg3 is split 0.5 to each, and from the column on Seg3 to
the strip's end at x = 5 the strip is Seg3's alone. Both bends therefore
draw as arcs rather than creases.""",
        "tips": [
            "Nesting the controls only works with `rigExec:controlSpace = "
            "\"parentRelative\"`: a nested control's frame already carries its "
            "parent's motion, so the default `world` composes it in a second "
            "time. On this stage, dropping the token sends Seg3 to x = -0.45 at "
            "frame 1006 instead of x = 3.03.",
            "Point `rigExec:startFrame` at the joint the chain hangs from when "
            "that joint is posed by another solver, or set "
            "`rigExec:startFramePolicy = \"parent\"` to derive it from the joint "
            "hierarchy; without either the chain is an absolute solve and the "
            "limb detaches from its parent.",
            "FK pairs well with IK: blend the two aggregates through a Blend "
            "Point Frames node, or stack both solvers on the same joints — "
            "`rigExec:joints` is an ordered write, so the later writer simply "
            "replaces the frames the earlier one committed.",
        ],
        "see_also": [
            ("two_bone_ik", "Two-Bone IK"),
            ("blend_point_frames", "Blend Point Frames"),
            ("joint", "Joint"),
            ("joint_group", "Joint Group"),
        ],
    },
    "two_bone_ik": {
        "title": "Two-Bone IK",
        "schema": "RigExecTwoBoneIk",
        "summary": "Aims a two-segment limb at an effector with pole-vector control.",
        "description": """Analytic two-bone inverse kinematics for arms and legs. The root
stays planted on its control, the end joint reaches for the effector
control, and the pole control picks which way the middle joint bends.
Bone lengths are measured from the bound joints' rests on every
evaluation — there is nothing absolute to author or keep in sync.""",
        "how_it_works": """Each evaluation measures root-to-mid and mid-to-end from the
frames the joints carry on entry to this solver — their `rest:space` rests
unless a step below it in the pose stack already wrote them — plus the length
offsets, then solves the two-bone chain in the plane through the pole. `inputs:stretch` lets the chain elongate toward
out-of-reach goals under `rigExec:stretchPolicy`, and
`rigExec:unreachablePolicy` with `inputs:softness` shapes the lock-up as
the goal leaves reach.""",
        "wiring": [
            ("`rigExec:effectorControl`", "Control supplying the end-goal position.", "yes"),
            ("`rigExec:poleControl`", "Control defining the bend plane.", "yes"),
            ("`rigExec:rootControl`", "Control planting the chain root.", "yes"),
            ("`rigExec:joints`", "Three nested joints: root, mid, end — the chain "
             "this solver measures and writes. It is an ordered write, not an "
             "exclusive claim: another step may write the same joints, and the "
             "last writer in the stack supplies their base frame. The solver "
             "measures the two bones from the frames the joints carry ON ENTRY, "
             "so a step BELOW it that moves one of them re-proportions the limb "
             "rather than only re-orienting it.", "yes"),
        ],
        "example": """A two-card arm bends as its hand effector swings in and lifts. The
effector rests just inside full reach so the arm holds a slight natural
bend; the pole above the elbow keeps the bend plane facing the camera.""",
        "tips": [
            "Keep the pole on the side you want the joint to favor; the "
            "solver builds a right-handed bend basis, so pole-above bends "
            "keep +Z-facing cards front-facing.",
            "Rest the effector just inside full reach: exactly straight is a "
            "singularity where the bend plane is undefined.",
            "Move a joint rest and the limb re-proportions itself — IK never "
            "caches bone lengths.",
        ],
        "see_also": [
            ("fk_chain", "FK Chain"),
            ("blend_point_frames", "Blend Point Frames"),
            ("aim_constraint", "Aim Constraint"),
        ],
    },
    "spring_ik": {
        "title": "Spring IK",
        "schema": "RigExecSpringIk",
        "summary": "Folds a leg of three segments or more at an effector, its inner joints sharing the bend.",
        "description": """Planar inverse kinematics for a chain of three bones or more, such as a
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
softness near full reach, which a Two-Bone IK has.""",
        "how_it_works": """Each evaluation measures the bones and the inner joints'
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
frame takes the effector's orientation.""",
        "wiring": [
            ("`rigExec:effectorControl`", "Control supplying the end-goal position.", "yes"),
            ("`rigExec:poleControl`", "Control defining the bend plane.", "yes"),
            ("`rigExec:rootControl`", "Control planting the chain root.", "yes"),
            ("`rigExec:joints`", "Four joints or more in chain order: root, the "
             "inner joints, end — the chain this solver measures and writes. A joint's "
             "list position is its element, so `rigExec:jointElements` is not "
             "read. It is an ordered write, not an exclusive claim: another "
             "step may write the same joints, and the last writer in the stack "
             "supplies their base frame.", "yes"),
        ],
        "example": """A three-card hind leg follows its foot effector. The foot lifts and the
leg folds, the stifle taking more of the bend than the hock under a bias of
0.7; then the foot drops past the leg's length and the leg stops at 0.95 of
it, just short of straight. The pole in front of the stifle keeps the fold
in the plane of the cards.""",
        "tips": [
            "`inputs:bias` 0.5 moves both inner joints alike; 0 moves the "
            "second twice as far as the first, and 1 the first twice as far as "
            "the second. It is an ordinary input: key it or connect it.",
            "A chain of four bones or more shares the bend evenly. Give "
            "`inputs:bendWeights` one weight per inner joint to say otherwise; "
            "with two weights it also replaces the bias of a three-bone "
            "chain. It is read once, so it cannot be keyed.",
            "Keep `inputs:maxReach` a little under 1 so the leg never locks "
            "out straight; at 1 the end follows the effector to the full "
            "length of the chain.",
            "With the effector at its rest distance the solver returns the "
            "rest pose, whatever the bias, so the rest angles are the leg's "
            "neutral shape — unless `inputs:maxReach` times the leg's length "
            "is less than that distance, which holds the leg short of its "
            "rest.",
            "Put the pole on the side the first inner joint is on at rest, "
            "seen from the line from the root to the end. A leg whose first "
            "inner joint sits on that line at rest takes its side from the "
            "next bone, and a straight one has none: its first inner joint "
            "bends towards the pole and the second against the first.",
        ],
        "see_also": [
            ("two_bone_ik", "Two-Bone IK"),
            ("spline_ik", "Spline IK"),
            ("fk_chain", "FK Chain"),
        ],
    },
    "spline_ik": {
        "title": "Spline IK",
        "schema": "RigExecSplineIk",
        "summary": "Lays a joint chain along a curve built from three controls.",
        "description": """The spine and neck solver: three controls shape an open degree-2
four-CV B-spline, and the ordered `rigExec:joints` chain is laid along it
by arc length. The curve is built from the posed control frames rather
than read from the stage, so unlike a Ribbon it needs no native driver
curve and a control-driven pose reaches it directly. Each joint aims +X
at its successor, a twist linear in arc position is added, and
`rigExec:volumeWeights` thins the off-axis handles as the curve
stretches.""",
        "how_it_works": """Everything happens in the pose phase. Each evaluation reads the posed
and rest frames of the three controls and the rest frames of every joint
on `rigExec:joints`, rebuilds the rest curve from the rest origins of
joints [0], [1], [N-2], [N-1], then carries cv0/cv1 by the root control's
rest→pose map and cv2/cv3 by the end control's, adding the mid control's
translation offset from its follow point to cv1 and cv2. Joint *i* is
placed at arc distance `ratio * (rest spacing before i)` with `ratio =
posed arc length / rest arc length` (`rigExec:restLength` picks whether
that reference length is the rest curve or the rest chain), gets
`roll + twist * t_i` about its aim axis, and carries scale `s_y = s_z =
1 - w_i * preserveVolume * (ratio - 1)` on its Y/Z handles. The result is
published as `computePointFrameArray`, one frame per `rigExec:joints`
entry, which the bound joints extract view-free.""",
        "wiring": [
            # required computePointFrame input
            ("`rigExec:rootControl`", "Provider carrying cv0 and cv1 and the root roll.", "yes"),
            # required; translation only, schema.usda:1057-1060
            ("`rigExec:midControl`", "Provider whose translation offset bends cv1 and cv2.", "yes"),
            # required
            ("`rigExec:endControl`", "Provider carrying cv2 and cv3 and the end twist.", "yes"),
            # an empty list produces no frames
            # (compile simply skips a solver with no joints, rigEvaluatorCompile.cpp:907)
            ("`rigExec:joints`", "Ordered chain, root to tip: the solve's cardinality "
             "and its rest CVs. Naming a joint another step also writes stacks the "
             "two, and the last writer in that stack supplies the joint's base "
             "frame. The rest CVs and rest spacing come from the frames the joints "
             "carry ON ENTRY, so a step below this one that moves a joint changes "
             "the rest curve it solves against.", "yes"),
        ],
        # RigExecSplineIk inherits Boundable directly (schema.usda:1008-1009): no
        # RigExecXformable, RigExecConstraint or RigExecMoverAPI attributes apply,
        # and its guide:* knobs are declared on the class itself.
        "param_groups": [],
        "example": """A six-joint chain rests straight along a 6-unit tube with controls at
its root, middle and tip. The mid control lifts 2.4 units and comes back:
the curve arches, the chain stretches from 1.2 to 1.6 units per segment
to keep pace with the longer arc, and the volume weights pinch the tube
by about 26 percent at the crown against the straight rest cage beneath
it. Nothing but that one control is keyed.""",
        "tips": [
            "The mid control contributes translation only — its rotation and "
            "scale are ignored. It offsets from a follow point that "
            "`inputs:midFollowWeight` blends between its rest origin carried by "
            "the root control (0) and by the end control (1), so an unkeyed mid "
            "still rides between the two ends.",
            "`rigExec:restLength` = `curve` makes the stretch ratio exactly 1 at "
            "rest; `chain` makes the chain span the curve exactly. The two only "
            "differ when the rest chain is not itself the rest curve — a "
            "straight rest chain (like the docs example) gives identical "
            "results, a curved rest spine does not.",
            "`inputs:minLengthRatio` floors the chain: below that fraction of "
            "the rest root→end chord the end CVs are held that far ahead of cv0 "
            "along the root's posed chain axis, so an end control driven down "
            "onto its root cannot fold the curve back through it. The biped "
            "spine and neck both run at 0.5; the default 0 switches it off.",
        ],
        "see_also": [
            ("ribbon", "Ribbon"),
            ("two_bone_ik", "Two-Bone IK"),
            ("twist_distribution", "Twist Distribution"),
        ],
    },
    "blend_point_frames": {
        "title": "Blend Point Frames",
        "schema": "RigExecBlendPointFrames",
        "summary": "Blends two solver poses per joint under one weight.",
        "description": """The IK/FK switch and everything like it: two solvers describe the same
skeleton, and the blend mixes their aggregates element by element under
`inputs:weight`. At 0 the A pose wins, at 1 the B pose wins, and between
them rotations take the shortest arc while scales blend logarithmically.
The two inputs only have to agree on element count — what each of them
poses, its own joints or nothing at all, is its own business. Blending is how
to *mix* two solvers on one skeleton; stacking them — naming the same joints
on both `rigExec:joints` lists — is how to have the later writer replace the
earlier one's frames outright.""",
        "how_it_works": """The blend runs in the pose phase, in a batch after both inputs (an
`inputA`/`inputB` solver is a dependency, so the compiler's levels put it
in an earlier batch), and writes one blended frame per joint listed in
`rigExec:joints`; matrix movers then read those joints normally at the
`final` phase. Each element is blended as a rest-to-pose transform measured
against the A aggregate's rest landmarks — translation lerps, rotation
slerps shortest-arc, scale follows `rigExec:scaleBlend` — so a mid-weight
pose is the interpolation of the two transforms, not the midpoint of the
two skeletons' joints, and an intermediate chain can sit a little off the
average of the poses it is between. The blend still MEASURES both inputs
against the rests carried inside the A aggregate, but it APPLIES the blended
map to the joint's own rest reference — the frame a pose step below the blend
left there ([How operators fire](../concepts/how-operators-fire.md#the-order-you-can-predict))
— so a constrained joint carries its
displacement through the blend rather than losing it.""",
        "wiring": [
            # Nothing enforces either input: a stage with inputB deleted, and one with BOTH
            # deleted, compiles and evaluates (rigExecPose reports the pose
            # valid). A missing target returns the OTHER input by value
            # (libs/rigExecScene/solverProgram.cpp:70-72); with neither wired the
            # blend publishes nothing and its joints fall back to their rest
            # chain (libs/rigExec/internal/bakedPose.cpp:4835-4838, 5775-5784).
            ("`rigExec:inputA`", "Aggregate solver selected at weight 0; "
             "unwired, inputB's pose passes through at every weight.", "no"),
            ("`rigExec:inputB`", "Aggregate solver selected at weight 1; "
             "unwired, inputA's pose passes through at every weight.", "no"),
            # Not enforced: a guide-only blend with no joints is a supported
            # shape (libs/rigExec/internal/bakedProgram.cpp:3645-3661) and compiles --
            # the stage with this relationship deleted still verifies. List
            # position is the element index
            # (libs/rigExecSchema/schema.usda:853-857).
            ("`rigExec:joints`", "Ordered joints the blend poses, one per "
             "aggregate element; omit only for a guide-only blend another "
             "solver reads.", "no"),
        ],
        # RigExecBlendPointFrames inherits Boundable directly
        # (libs/rigExecSchema/schema.usda:817-818), so there is no RigExec base
        # class carrying parameters: every knob is on the node itself.
        "param_groups": [],
        "example": """Two FK chains hold very different poses of one three-joint arm, four
units apart so neither hides the other. `FkUp` — the `UpCtl` rings in the
near lane, posing `PoseUp1/2/3` — is input **A**, a tight upward curl;
`FkDown` — the `DownCtl` rings in the far lane, posing `PoseDown1/2/3` —
is input **B**, a long low hook. `PoseBlend` writes the mix into
`Arm1/Arm2/Arm3`, and three matrix movers skin a 21×3 strip to those
three joints, so the strip is the only thing in frame that shows what the
blend produced. The weight sweeps 0 → 1 and back: at 0 the strip lies on
the A chain, at 1 on the B chain, and every value between is the
interpolation of the two *transforms* — a shape neither input has, and
not the average of the two skeletons' joint positions.""",
        "tips": [
            "The two inputs must publish the same number of elements: a "
            "cardinality mismatch warns and publishes nothing, and the joints "
            "then fall back to their rest chain rather than to either pose.",
            "An unwired `rigExec:inputA` or `rigExec:inputB` is not an error — "
            "the other input passes through unchanged at every weight, so a "
            "half-wired switch looks like a rig that simply ignores its "
            "weight.",
            "The kernel clamps `inputs:weight` to [0, 1], but shape it with a "
            "Float Math mover (as in `float_math_mover.usda`) when you want "
            "the extremes to dwell instead of relying on that bound.",
        ],
        "see_also": [
            ("fk_chain", "FK Chain"),
            ("two_bone_ik", "Two-Bone IK"),
            ("float_math_mover", "Float Math Mover"),
        ],
    },
    "twist_distribution": {
        "title": "Twist Distribution",
        "schema": "RigExecTwistDistribution",
        "summary": "Unwinds roll between two frames across N interpolated frames.",
        "description": """Takes the twist between a start and an end provider and spreads it
over a graduated run of frames — the standard forearm/spine setup where
the middle of a limb should turn half as far as the end. Output joints
can index any single frame of the run without listing all of them.""",
        "how_it_works": """The solver unwraps the endpoint twist, distributes it with minimum
energy over `rigExec:count` frames weighted by `rigExec:weights`, and
optionally adds `inputs:twistTurns` of extra aim-axis winding (integers
preserve the endpoints; fractions animate). Each claimed joint rides the
frame picked by its `rigExec:jointElements` entry.""",
        "wiring": [
            ("`rigExec:start`", "Provider holding the zero-twist end.", "yes"),
            ("`rigExec:end`", "Provider holding the full-twist end.", "yes"),
            ("`rigExec:joints`", "Joints posed by picked distributed frames.", "no"),
        ],
        "example": """The chest spins 90 degrees about the spine axis while the root stays
put. A mid-spine joint rides the middle of three distributed frames and
turns half as far, swinging the fin card it skins.""",
        "tips": [
            "Drive the end with `avars:rspin` (roll about the bone axis), not "
            "a tilt: only axial roll becomes distributed twist.",
            "Naming this solver on a Ribbon's `rigExec:twistFrames` orders "
            "the ribbon after it but adds no twist: the ribbon's frames come "
            "from its driver curve alone.",
        ],
        "see_also": [
            ("ribbon", "Ribbon"),
            ("joint", "Joint"),
            ("fk_chain", "FK Chain"),
        ],
    },
    "ribbon": {
        "title": "Ribbon",
        "schema": "RigExecRibbon",
        "summary": "Samples a driver curve into transported frames for wrap deformers.",
        "description": """Turns a native B-spline driver into a run of evenly spaced,
rotation-minimizing frames. A curve mover then rides geometry along those
frames, so a strip keeps its length and cross-section while the driver
bends — the classic spine/tentacle rig. The mover reads the frame array
off this prim directly; naming a joint per sample on `rigExec:joints` is
optional, and buys a posed chain that constraints and matrix movers can
read like any other joint.""",
        "how_it_works": """All of it is pose phase: the solve is one solver operation
(`libs/rigExecScene/solverProgram.cpp:113`), and `RigExecRibbon` is one of
the solver types the bake compiles (`_IsBakedSolverType`,
`libs/rigExec/internal/bakedProgram.cpp:210`). The compiler resolves
`rigExec:driverCurve` to the target's native `points` attribute
(`libs/rigExec/internal/rigEvaluatorCompile.cpp:678-689`), and the solve reads two
values of it — the live one, whose producer is bound at the read phase
declared on `rigExec:driverCurve`
(`libs/rigExec/internal/crossDomainInputs.cpp:322-326`), and the bind-time
(default-time) one (`libs/rigExec/internal/bakedPose.cpp:684-686`).
The SampleRibbonFrames op (`libs/rigExecOps/solver/ribbonFramesOps.cpp`) samples
both curves at equal arc length and transports a rotation-minimizing frame
along each (`libs/rigExecMath/geometryKernels.cpp:833`), publishing the
posed frames paired with their rests as one `computePointFrameArray`. Each
`rigExec:joints` entry takes one element of that array as its whole posed
frame through the compiled solver-to-joint binding. What a wrap measures
against is the bind-time curve.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:670-691 resolves the target to its `.points`;
            # with no target nothing is resolved and ribbonFramesOps.cpp:63
            # returns an empty array, so the mover downstream passes points
            # through untouched. NOT enforced: no compile error names this
            # relationship (grep rigEvaluator*.cpp for driverCurve -- every hit
            # is a digest, a resolve or a read-phase check). "yes" here means
            # the node does nothing without it, the way surface_mover's
            # rigExec:surface is written up.
            ("`rigExec:driverCurve`", "Native BasisCurves supplying the spine path; "
             "without it the solver publishes no frames rather than erroring.", "yes"),
            # bakedPose.cpp:723-728: "rigExec:parameterization, frameTransport,
            # startFrame, endFrame and twistFrames are
            # deliberately NOT read: the computation does not read them
            # either". The solve's inputs are sampleCount, the joints' rest
            # frames and the two point packets. The frame relationships declare
            # authoring intent without adding inputs to the solve; a
            # solver they name is still a scheduling prerequisite
            # (RigExecSolverRelationshipPorts,
            # libs/rigExecScene/solverProgram.h:25).
            ("`rigExec:startFrame`", "Joint provider naming the run's base; declared "
             "for authoring intent, read by no computation.", "no"),
            ("`rigExec:endFrame`", "Joint provider naming the run's tip; the same.", "no"),
            ("`rigExec:twistFrames`", "Twist solver named as the run's unwind; the "
             "same.", "no"),
            # rigEvaluatorCompile.cpp:1084-1093: cardinality is sampleCount (zero
            # below two, so no element binds), and jointElements defaults to
            # list position (schema.usda:998-1000). A solver with an empty
            # joints list is simply skipped by the claim pass
            # (rigEvaluatorCompile.cpp:1011-1013).
            ("`rigExec:joints`", "Ordered joints posed along the run, one per sample.", "no"),
        ],
        # RigExecRibbon inherits Boundable directly (schema.usda:947-948): it
        # is not a RigExecXformable and applies no RigExec API schema, so every
        # knob it has is already on its own page.
        "param_groups": [],
        "example": """A 24-quad strip stands seven units tall beside an invisible
four-CV B-spline driver — offset a half-width along the bind binormal, so
the driver run and the nine joint guides on it sit clear of the mesh
instead of inside it — and the driver's control points swing on a
staggered cycle. The strip curls up one side until its tip has travelled
2.2 units across, dropped 2.2 and swung 1.0 toward camera around frame
1006; it sweeps back through upright near frame 1012, at its deepest
point toward camera (2.8 units, frame 1013); then it whips 4.0 units out
the other way by frame 1018 and recovers, closing the loop exactly at
frame 1024. The out-of-plane half of that swing is the part worth
watching: it is authored a quarter cycle out of phase with the sideways
sweep, so the driver is never planar and the rotation-minimizing frames
visibly roll as the strip travels — a planar driver would bend without
ever twisting. Only the two upper control points carry that Z, and the
upper one carries nearly all of it: the first tangent is set by CV0 and
CV2, and the seed normal is the world axis least parallel to it, so a Z
component there large enough to beat the X component would pick a
different axis and roll the whole wrap 90 degrees.
`rigExec:sampleCount` is nine, a curve mover in `ribbon` mode rides the
strip along the run through its `primvars:st` bind coordinates, and a
nine-joint chain named on `rigExec:joints` takes the same nine samples so
the run reads as a dense spine running up the edge of the bending
ribbon.""",
        "tips": [
            "Never bind the driver perfectly straight. The seed normal is the "
            "world axis least parallel to the first tangent, picked once per "
            "curve, and a tie is broken by declaration order X, Y, Z "
            "(`libs/rigExecMath/geometryKernels.cpp:912-929`), so a straight "
            "bind against bent poses picks a different axis for the rest than "
            "for the pose and rolls the whole wrap 90 degrees. Rest it at a "
            "lean and keep the leaning component of the first tangent larger "
            "than the other one all the way through the animation.",
            "`rigExec:startFrame`, `rigExec:endFrame` and `rigExec:twistFrames` "
            "are declared but never read: the solve's only inputs are the "
            "driver points, `rigExec:sampleCount` and the rests of the joints "
            "on `rigExec:joints` "
            "(`libs/rigExec/internal/bakedPose.cpp:723-728`). A solver one of them names is "
            "still scheduled before the ribbon. What actually pins the run is "
            "the bind-time driver curve.",
            "`rigExec:sampleCount` is the run's cardinality. Below two the "
            "solver publishes no frames at all "
            "(`libs/rigExecOps/solver/ribbonFramesOps.cpp:63`) and no joint element can "
            "bind, and time-sampling it is rejected at compile "
            "(`libs/rigExec/internal/rigEvaluatorCompile.cpp:917-927`).",
        ],
        "see_also": [
            ("curve_mover", "Curve Mover"),
            ("twist_distribution", "Twist Distribution"),
            ("joint", "Joint"),
        ],
    },
    "aim_constraint": {
        "title": "Aim Constraint",
        "schema": "RigExecAimConstraint",
        "summary": "Rotates targets so a local axis points at blended sources.",
        "description": """FBX-style aim: the transform named by `rigExec:moves` rotates so its
aim vector points at the weighted source position, stabilized by the
world-up policy. The everyday use is eyes tracking a look-at control,
but the same node aims turrets, spotlights, and driven props.""",
        "how_it_works": """In the pose phase the constraint blends the ordered `rigExec:sources`
into one goal position, builds the aim rotation from `inputs:aimVector`,
`inputs:upVector`, and the world-up mode, then mixes the result over the
incoming pose through the common mover envelope. Axis masks and the
rotation offset shape the result per channel, and only rotation is
written. New assets use `sources`; `aimTarget`/`aimAxis`/`upPolicy`/
`preserve` are the legacy contract kept for existing stages.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1649-1653 -- empty sources is a compile error
            # ("has no constraint sources"), but for this schema type alone an
            # authored rigExec:aimTarget stands in for empty sources as the
            # legacy spelling (rigEvaluatorCompile.cpp:1642-1648).
            ("`rigExec:sources`", "Ordered transform sources to track.", "yes"),
            # rigEvaluatorValidation.cpp:566-572 -- a source constraint "must move exactly
            # one transform-provider prim"; that target must be a UsdGeomXformable
            # (rigEvaluatorValidation.cpp:603-614).
            ("`rigExec:moves`", "Exactly one joint or provider to re-aim (pose phase).", "yes"),
            # rigEvaluatorCompile.cpp:1714-1730 -- at most one target, and only bound at
            # all for RigExecAimConstraint; an empty binding is legal and the
            # object world-up modes fall back at bakedPose.cpp:5416-5442.
            ("`rigExec:worldUpObject`", "Provider for object world-up modes.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """Two eye joints track a look-at control that sweeps across the front of
the face. The control carries its own solid sphere guide, so the thing
being aimed at is a visible orange ball rather than an implied point: it
slides side to side and rises and falls, and each eye swings through
about 70 degrees horizontally and another 20 vertically following it.
Each eye is a small sphere with a bright iris cone on its front, both
skinned rigidly to the aimed joint, so the iris points wherever the eye
is aimed at every angle. Both eyes converge on the same target, so the
closer the ball comes the more their lines of sight cross.""",
        "tips": [
            "Put pose-phase constraints in a scope ordered below Geometry "
            "(bottom executes first) so skinning reads their final output.",
            "`rigExec:worldUpType = \"vector\"` with `inputs:worldUpVector` +Y "
            "keeps eyes level while they swing; `none` applies no roll "
            "correction at all (FBX minimum swing) -- but only once "
            "`rigExec:sources` is authored, because the legacy "
            "`rigExec:aimTarget` spelling still preserves the input up.",
            "Make the look-at handle visible: it is an ordinary control, so on "
            "the RigExecControl prim `guide:shape = \"sphere\"` with "
            "`guide:drawMode = \"geometry\"` draws a solid ball at its posed "
            "origin instead of the default wire circle, sized by "
            "`guide:scaleX/Y/Z` times the evaluated frame scale. Seeing the "
            "target is what makes an aim rig readable -- an eye pointing at "
            "nothing is just a rotating eye.",
        ],
        "see_also": [
            ("matrix_mover", "Matrix Mover"),
            ("control", "Control"),
            ("joint", "Joint"),
        ],
    },
    "position_constraint": {
        "title": "Position Constraint",
        "schema": "RigExecPositionConstraint",
        "summary": "Moves one provider to the weighted average of its sources' origins.",
        "description": """FBX-style position: the constraint takes the origins of the ordered
`rigExec:sources`, averages them by `inputs:sourceWeights`, adds
`inputs:translationOffset`, and writes that point onto the single provider
named by `rigExec:moves`. Rotation and scale are untouched — this operator
owns the translation channel only. It is how a prop is pinned between two
hands, how a hip rides between two feet, and — with an animated weight
array — how either of those hands off to the other.""",
        "how_it_works": """Every source-blending constraint runs in the pose phase at its place
in the rig's pose stack, so it revises a provider that the solvers and
constraints below it have already posed. Constraints are ordered only by
the frames they read and write — the stack decides which version a read
sees — so constraints on unrelated providers may run in parallel. Each
evaluation it resolves the current frame of every `rigExec:sources`
target, reads `inputs:sourceWeights` raw off the attribute at that
frame's time, and accumulates `sum(origin * weight) / sum(weight)` — the
weights are normalized, so they are ratios, not percentages.
`inputs:translationOffset`
is added to that blended point, the `inputs:affectTranslation*` mask selects
which axes are claimed, and the common `RigExecMoverAPI` envelope
(`inputs:defaultWeight`, or a bound `rigExec:weightObject`) lerps the result
over the incoming origin. Only the origin changes; the frame's other
landmarks are carried along with it.""",
        "wiring": [
            # libs/rigExec/internal/rigEvaluatorCompile.cpp:1649-1653 -- empty sources is
            # reported and the compile fails.
            ("`rigExec:sources`", "Ordered transform providers whose origins are "
             "blended; the order pairs with `inputs:sourceWeights`.", "yes"),
            # libs/rigExec/internal/rigEvaluatorValidation.cpp:438-445 -- a constraint with no
            # rigExec:moves at all is an error; rigEvaluatorValidation.cpp:566-572 --
            # a source constraint must move exactly one, and :574-597 accepts
            # <mesh>.points on a UsdGeomPointBased prim as the geometry domain.
            ("`rigExec:moves`", "Exactly one provider to reposition, or one "
             "`<mesh>.points` property for the geometry domain.", "yes"),
            # libs/rigExec/internal/bakedPose.cpp:4598-4608 -- empty is legal (all sources
            # weight 1.0 at bakedPose.cpp:4606); any other length than the source
            # count returns false at 4602-4605 and bakedPose.cpp:5238-5266 passes
            # the constraint through with a diagnostic.
            ("`inputs:sourceWeights`", "One float per source. Empty means every "
             "source at equal, full weight.", "no"),
            # libs/rigExec/internal/bakedPose.cpp:4997-5010 -- resolved to one scalar in the
            # transform domain; bakedPose.cpp:5271-5276 -- per point in the
            # geometry domain, where the solve runs unweighted.
            ("`rigExec:weightObject`", "Optional envelope field; replaces "
             "`inputs:defaultWeight` when bound.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """Two posts stand at different heights and a plate hangs between them.
The joint's rest sits exactly at the posts' midpoint, so an even blend lands
on it before the offset, and every bit of motion you see is the blend:
`inputs:sourceWeights`
starts even at (1, 1) — the blue ghost is that even-blend frame, the plate
parked over the midpoint — then swings to (1, 0), to (0, 1), and back to even,
so the plate departs from its rest in both directions with nothing else in the
rig animated. The pale line between the two post tops is the segment the source
origins define; `inputs:translationOffset` of (0, 0.9, 0) is the visible gap
between that line and the joint, which is the whole of "maintain offset" here
— there is no such switch.""",
        "tips": [
            # libs/rigExecMath/solvers.cpp:1011-1017 -- target accumulates origin*w,
            # then divides by the running total before the offset is added.
            "Weights are ratios, not percentages: the blend divides by their "
            "total, so (1, 0) and (5, 0) give the same answer. Only their "
            "relative size matters, and nothing needs to sum to one.",
            # libs/rigExecMath/solvers.cpp:1014-1015 -- totalWeight == 0 returns the
            # input unchanged; solvers.cpp:950-955, checked at 1002-1003 -- a negative
            # or non-finite source weight fails the solve atomically rather than
            # being clamped.
            "All-zero weights are an exact pass-through, not a collapse to the "
            "origin — but a negative weight invalidates the solve instead of "
            "being clamped, so keep animated weights at or above zero.",
            # libs/rigExec/internal/rigEvaluatorValidation.cpp:983-1002 (masks and offsets)
            # and 1004-1010 (rotation order) -- authoring a channel property the
            # operator does not honor is reported and the compile fails; the table
            # row at rigEvaluatorPose.cpp:50-52 gives Position translation only, no
            # rotation order.
            "There is no maintain-offset switch: author "
            "`inputs:translationOffset`, which is added after the blend. "
            "`inputs:rotationOffset`, the `affectRotation*`/`affectScale*` masks "
            "and `rigExec:rotationOrder` are compile errors here, not silent "
            "no-ops — this operator writes translation only.",
        ],
        "see_also": [
            ("aim_constraint", "Aim Constraint"),
            ("parent_constraint", "Parent Constraint"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "rotation_constraint": {
        "title": "Rotation Constraint",
        "schema": "RigExecRotationConstraint",
        "summary": "Copies orientation from blended sources, leaving position alone.",
        "description": """FBX-style rotation copy: the prim named by `rigExec:moves` takes its
orientation from the blended `rigExec:sources`, while its translation,
scale, and shear pass through untouched. That split is the whole point —
a panel bolted to a post can turn with a distant handle without drifting
off the post. Per-axis masks and a degrees offset shape which part of the
source orientation is actually copied.""",
        "how_it_works": """It runs in the pose phase at its place in the pose stack, once the
constrained provider's incoming frame is known. The kernel decomposes
that incoming frame, converts each source's orientation to Euler degrees
in `rigExec:rotationOrder`, and accumulates weighted *shortest* per-axis
deltas against the first positive-weight source, so the fully constrained
result depends only on the sources. `inputs:rotationOffset` is added in
degrees, the `inputs:affectRotation*` mask picks which axes are written,
and the common mover envelope (`inputs:defaultWeight`, or a bound
`rigExec:weightObject`) blends per axis between the incoming Euler and the
target one. Only the rotation of the decomposed frame is replaced before
the frame is rebuilt, which is why the origin and scale survive.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1649-1653 -- empty sources is a hard compile error
            ("`rigExec:sources`", "Ordered transform providers whose orientations are blended.", "yes"),
            # rigEvaluatorValidation.cpp:566-572 -- source constraints must move exactly one prim
            ("`rigExec:moves`", "Exactly one transform-provider prim to re-orient.", "yes"),
            # bakedPose.cpp:4598-4608 -- empty array is legal (weights assign 1.0 per
            # source); a wrong-length one fails the read, and bakedPose.cpp:5238-5266
            # turns that into a per-frame diagnostic and pass-through, not a compile error
            ("`inputs:sourceWeights`", "Per-source weights parallel to `rigExec:sources`; empty means every source at full weight.", "no"),
            # bakedPose.cpp:4997-5021 -- optional; when bound it replaces inputs:defaultWeight
            ("`rigExec:weightObject`", "Weight field supplying the envelope instead of `inputs:defaultWeight`.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """A Swing control rolls about Z and, at the same time, slides up and to
the right; a rotation constraint copies its orientation onto the Panel
joint, and a matrix mover skins a twelve-quad card (`PanelCard`) to that
joint. `inputs:rotationOffset` stays at zero and the
`inputs:affectRotationX/Y/Z` masks stay at their all-on defaults here, so
what you see is the unshaped copy — the source orientation and nothing
else. Watch the handle slide up and to the right while the card's base
never leaves the post — only the roll crosses the constraint.""",
        "tips": [
            "Rotation is the only channel this operator writes: authoring "
            "`inputs:affectTranslation*`, `inputs:affectScale*`, "
            "`inputs:translationOffset`, or `inputs:scaleOffset` on it is a "
            "compile error rather than a silent no-op.",
            "A zero envelope is an exact pass-through — `inputs:enabled = false` "
            "or `inputs:defaultWeight = 0` leaves the incoming pose bit-for-bit, "
            "and the sources are not even resolved.",
            "Blending two sources works per Euler component against the first "
            "positive-weight source, so keep `rigExec:rotationOrder` matched to "
            "how the sources are keyed and their per-axis values within half a "
            "turn of each other.",
        ],
        "see_also": [
            ("aim_constraint", "Aim Constraint"),
            ("position_constraint", "Position Constraint"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "scale_constraint": {
        "title": "Scale Constraint",
        "schema": "RigExecScaleConstraint",
        "summary": "Copies blended source scale onto one target, per axis.",
        "description": """FBX-style scale: the transform named by `rigExec:moves` takes its
scale from the weighted average of the ordered `rigExec:sources`, and
nothing else about it changes. It is how a prop inherits a character's
size, and -- one constraint per moved transform, every one of them naming
the same source -- how a single master "size" handle scales several parts
of a rig in lock-step.
Because only the scale channel is written, the target swells and shrinks
about its own pivot instead of drifting.""",
        "how_it_works": """The constraint runs in the pose phase, on the transform provider
named by `rigExec:moves`. Each evaluation decomposes every source frame,
accumulates its scale weighted by the parallel `inputs:sourceWeights`
(an empty array weights every source fully), divides by the total weight,
adds the ADDITIVE `inputs:scaleOffset`, and writes that value into the
decomposed scale of the incoming frame — one axis at a time, only where
`inputs:affectScaleX/Y/Z` is on. The common mover envelope
(`inputs:defaultWeight`, or a bound `rigExec:weightObject`) then mixes the
candidate over the incoming scale, so a zero envelope is an exact
pass-through. Translation and rotation of the moved frame are carried
through untouched, and so is its shear unless `rigExec:blendShear` is on
with all three scale axes governed; downstream skinning reading the joint
at `final` picks the new scale up automatically.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1642-1653 -- empty rigExec:sources (no aimTarget
            # fallback outside Aim) is "has no constraint sources", compile fails.
            ("`rigExec:sources`", "Ordered transform providers whose scales are "
             "blended into the goal.", "yes"),
            # rigEvaluatorValidation.cpp:566-572 -- a source-frame constraint whose
            # rigExec:moves is not exactly one target is rejected:
            # "must move exactly one transform-provider prim".
            ("`rigExec:moves`", "Exactly one transform provider to rescale "
             "(pose phase).", "yes"),
            # bakedPose.cpp:4598-4608 -- an empty (or absent) array is legal
            # and means every source at 1.0; a non-empty array of the wrong
            # length is a diagnostic and the constraint is passed through
            # unapplied (bakedPose.cpp:5238-5266).
            ("`inputs:sourceWeights`", "Per-source weights parallel to "
             "`rigExec:sources`; empty means all-equal.", "no"),
            # rigEvaluatorValidation.cpp:744-749 -- at most one target, validated
            # in phase A; schema.usda:82-91 -- when bound it replaces
            # inputs:defaultWeight rather than multiplying into it.
            ("`rigExec:weightObject`", "Weight field supplying the envelope "
             "instead of `inputs:defaultWeight`.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """A 6x4 quad card is skinned rigidly to one joint sitting at its
centre, and a Sizer control off to the left animates only `avars:sx` and
`avars:sy`. The scale constraint copies that scale onto the joint with
`affectScaleZ` off, so the card stretches to 1.8x wide and 1.3x tall,
collapses to about half size, and returns — growing and shrinking in
place while its centre never moves.""",
        "tips": [
            "`inputs:scaleOffset` is ADDITIVE: its identity is (0, 0, 0), not "
            "(1, 1, 1), because the kernel computes blended scale + offset "
            "(`RigExecApplyScaleConstraint`, libs/rigExecMath/solvers.cpp:1187).",
            "Only the scale channel is honored — authoring "
            "`inputs:translationOffset`, `inputs:rotationOffset`, any "
            "`inputs:affectTranslation*`/`inputs:affectRotation*`, or "
            "`rigExec:rotationOrder` on a scale constraint is a compile error, "
            "never a silent no-op.",
            "Several sources average, they do not multiply: two equally weighted "
            "sources at scale 2 and 1 land the target at 1.5. Use "
            "`inputs:sourceWeights` to bias between them.",
        ],
        "see_also": [
            ("aim_constraint", "Aim Constraint"),
            ("control", "Control"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "parent_constraint": {
        "title": "Parent Constraint",
        "schema": "RigExecParentConstraint",
        "summary": "Carries a target with its sources — position and rotation — under a per-source offset; weight attaches and releases.",
        "description": """FBX-style parenting expressed as a constraint rather than as namespace
nesting: the prim named by `rigExec:moves` is carried by the blended
`rigExec:sources`, keeping the offset authored for each source. It is the
one constraint that writes all three channel groups, and the one whose
scale group is **off** by default, matching the FBX runtime — a parented
prop inherits where its parent is and which way it faces, not how big it
is. Because it is an ordinary mover, `inputs:defaultWeight` is the
attach/release channel: key it down and the prop settles back into its own
space.""",
        "how_it_works": """In the pose phase the constraint resolves each entry of the ordered
`rigExec:sources` to that source's current revision, composes the matching
`inputs:translationOffsets[i]` / `inputs:rotationOffsets[i]` entry *before*
the source transform (`targetMatrix = offset * source`), and accumulates a
weighted average of the resulting translations and scales plus a
shortest-arc Euler average of the rotations, anchored on the first
contributing source and read in `rigExec:rotationOrder`. That candidate is
then written per axis through the three `inputs:affect*` mask triples and
blended over the target's incoming frame by the common mover envelope, so
the single `rigExec:moves` target is revised in place and anything that reads
that provider afterwards -- a skinning mover whose input carries
`rigExecReadPhase = "final"`, for instance -- sees the parented
result. A zero envelope is an exact pass-through: the target keeps whatever
posed it before the constraint ran.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1642-1653 -- empty sources is a compile error
            # ("... has no constraint sources"); the aimTarget fallback there is
            # Aim-only.
            ("`rigExec:sources`", "Ordered transform providers that carry the target; "
             "order is shared with every parallel array.", "yes"),
            # rigEvaluatorValidation.cpp:566-572 -- a source constraint "must move
            # exactly one transform-provider prim"; the target must be a
            # UsdGeomXformable (rigEvaluatorValidation.cpp:598-614).
            ("`rigExec:moves`", "The one transform provider this constraint revises "
             "(pose phase).", "yes"),
            # rigEvaluatorValidation.cpp:744-749 -- more than one target is an error;
            # empty is fine and inputs:defaultWeight supplies the envelope instead
            # (bakedPose.cpp:5011-5012).
            ("`rigExec:weightObject`", "Optional weight field supplying the "
             "attach envelope instead of `inputs:defaultWeight`.", "no"),
            # bakedPose.cpp:4610-4620 -- an empty array is the neutral value and
            # a non-empty one must have exactly one entry per source; read for this
            # schema type only (bakedPose.cpp:787-788, 4622-4624).
            ("`inputs:translationOffsets`", "Per-source translation offsets, parallel "
             "to `rigExec:sources` (empty = zero).", "no"),
            # bakedPose.cpp:4610-4620, same rule.
            ("`inputs:rotationOffsets`", "Per-source Euler offsets in degrees, parallel "
             "to `rigExec:sources` (empty = zero).", "no"),
            # bakedPose.cpp:4598-4608 -- empty means every source at full weight;
            # non-empty must be exactly one entry per source.
            ("`inputs:sourceWeights`", "Per-source blend weights (empty = every source "
             "at full weight).", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
            ("Ordered sources", "RigExecSourceConstraint"),
        ],
        "example": """A Prop joint is parented to the Hand control with a
`(1.6, 0, 0)` translation offset and a 25-degree Z rotation offset, and a flat
card is skinned rigidly to that joint, so the card rides out and rotates with
the hand while holding that exact distance and tilt.
Mid-shot `inputs:defaultWeight` fades 1 → 0 and the card slides back to its
own rest space while the hand stays out; the weight returns to 1 and the
card re-attaches at the same offset it left with, then the hand carries it
home.""",
        "tips": [
            "Scale is off on every axis by default — this is the only constraint "
            "that overrides the base class's all-on default, to match the FBX "
            "runtime — so a parented prop keeps its own scale until you author "
            "`inputs:affectScale*`.",
            "The offsets are per-source arrays. Authoring the scalar "
            "`inputs:translationOffset` / `inputs:rotationOffset` / "
            "`inputs:scaleOffset` inherited from the constraint base is a compile "
            "error here, because this operator composes the arrays instead.",
            "`inputs:defaultWeight` is re-read every frame, so keying it is the "
            "attach/release channel; at 0 the constraint is a bit-for-bit "
            "pass-through and the target falls back to whatever posed it earlier.",
        ],
        "see_also": [
            ("aim_constraint", "Aim Constraint"),
            ("control", "Control"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "ikfk_match_constraint": {
        "title": "IK/FK Match Constraint",
        "schema": "RigExecIkFkMatchConstraint",
        "summary": "Keeps a switchable limb's inactive half on its joints and publishes the values a switch authors.",
        "no_gif": True,
        "description": """A limb that switches between an FK chain and a two-bone IK
has two sets of controls, and only one of them drives the joints. This
constraint keeps the other set on the limb: while the switch is on FK, the IK
control and the pole are drawn where the joints are; while it is on IK, the
three FK controls are. Every frame it also publishes `outputs:ikValues` and
`outputs:fkValues`, the channel values each half needs to drive the joints
exactly where they are. A switch authors one of those sets together with the
switch value, so the limb does not move and nothing is solved at the click.""",
        "how_it_works": """The constraint reads the limb's joints where it stands in the
pose stack, the IK solve's root and effector, its five controls and their
channels, and the IK solve's stretch, pin and twist channels. From them a
shared kernel (`ikFkMatchKernel.h`) computes both halves' values in one pass:
the IK control from the end joint and the effector's offset from the control,
the pole on the bend plane (turned back by the twist; on the middle joint when
the solve pins), the stretch scales by Newton's method on the limb lengths, and
the FK controls from their joints with each parent carried by the control above
it. The pole's parent after the switch is its own space switch re-run with the
IK control moved. The revision of the inactive controls is presentation only:
an IkFkMatchPresent op node reads the controls' final frames and writes the
frames published for them, and every control under a presented one rides with
it. No solver, constraint or mover reads it, so the rig evaluates exactly as it
would without the constraint.
Between the two switch values neither half is presented. Native, frozen and
binary playback run the same kernel.""",
        "wiring": [
            ("`rigExec:ikControl`, `rigExec:poleControl`", "The IK control and the IK solve's pole.", "yes"),
            ("`rigExec:fkControls`", "The FK chain's three controls, root to end.", "yes"),
            ("`rigExec:limbJoints`", "The three joints the limb's blend writes.", "yes"),
            ("`rigExec:rootControl`, `rigExec:effector`", "The IK solve's root and the frame it reaches for.", "yes"),
            ("`rigExec:moves`", "The IK control, pole and three FK controls, restated.", "yes"),
            ("`rigExec:space`", "The IK solve's space, which carries its rest lengths.", "no"),
            ("`inputs:switch`", "Connected to the limb's switch channel.", "yes"),
            ("`inputs:stretch`, `inputs:softDistance`, `inputs:upperScale`, `inputs:lowerScale`, `inputs:twist`",
             "Connected to the same channels as the IK solve's inputs.", "no"),
            ("`inputs:pin`", "Connected to the animator's pin channel, not to a pin the switch scales.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
        ],
        "example": """The biped's `Biped_ikfk_match.usda` layer adds one match per
limb. The arms' matches run just above the solvers; each leg's runs inside its
ankle aim's scope, after the foot-roll revisions the leg's IK reads and before
the aim revises the ankle. The picker's IK/FK buttons and the right-click
"Switch to IK / FK" author the published values.""",
        "tips": [
            "Place the match after the limb's blend and before any constraint that revises its joints.",
            "A switch to FK also sets the pin and twist channels to zero; both belong to the IK solve.",
            "The FK chain must lengthen by the stretch scales in proportion, as the biped's limbs do.",
        ],
        "see_also": [("blend_point_frames", "Blend Point Frames"), ("two_bone_ik", "Two Bone IK"),
                     ("fk_chain", "FK Chain")],
    },

    "harmonics_constraint": {
        "title": "Harmonics Constraint",
        "schema": "RigExecHarmonicsConstraint",
        "example_key": "harmonics_constraint",
        "extra_gifs": [
            ("harmonics_chain", "examples/19_HarmonicsChain.usda",
             "examples/19_HarmonicsChain.usda: rung aim targets bend the stalk behind each dash and whip it past the stop"),
        ],
        "summary": "Secondary motion: overshoot, lag and jiggle of one joint or control from the frames before the current one.",
        "description": """Adds follow-through to one joint or control. Each change
in the target's velocity over the last few frames rings as a damped sine, and
the rings still sounding are added to the target's translation. A tail tip
overshoots when the body stops, an antenna bobs after a hop, a belly jiggles
after a step. The result depends only on the frames in a fixed window before
the current one, so scrubbing, playback, a background cache and a `.rigexec`
reader all agree. While a control is dragged, the earlier frames are the
authored animation and the current frame is the drag, so the target is held
back against the drag; the ring plays when time moves.
See [Secondary motion and cloth](../concepts/secondary-motion.md) for how the
window is evaluated, and [algorithm references](../references.md) for the
method's source.""",
        "how_it_works": """The constraint reads its target's incoming position, measured
in `rigExec:space` (the rig root when none is named), at the current frame and
at each of the `rigExec:waves * rigExec:waveLength / rigExec:frequency` frames
before it. Those earlier frames are generations of the same compiled graph at
those times, run only as far as the target's inputs reach, and they read the
authored stage. From the positions the kernel (`harmonicsKernel.h`) takes each
frame's acceleration and adds its ring: a sine of `waveLength / frequency`
frames per period under an exponential envelope set by `inputs:decay`, ending
at `inputs:termination` of the amplitude. `rigExec:matchVelocity` scales the
ring so an impulse rings with the velocity change that caused it;
`inputs:amplitude` and `inputs:axisAmplitude` scale it, per axis of the space.
The sum is added to the target's translation and blended by the common mover
envelope. Motion of the space itself does not ring, so a jiggle measured in
the hips follows a walk and answers only the motion relative to them. A
`.rigexec` reader keeps the same window of its own frames: a host pushes each
frame it plays, or replays the frames before a jump.""",
        "wiring": [
            ("`rigExec:moves`", "The one joint or control whose translation rings.", "yes"),
            ("`rigExec:space`", "A control or joint the motion is measured in.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
        ],
        "example": """`harmonics_constraint.usda` puts a bob above a base that dashes
left and right. The `Tip` control rides the `Root` control; the constraint
rings `Tip` with four waves of six frames each, so the bob swings past the base
at every stop and settles within a second. Dragging `Root` in usdview holds
the bob back against the drag, further the further it goes, since the earlier
frames stay the authored ones; the ring itself plays when time moves.

`examples/19_HarmonicsChain.usda` turns rings into rotation down a chain: each
segment of a four-joint stalk aims at a target control one segment higher,
and a harmonics constraint rings each target, larger and slower up the stalk.
The jiggles sit below the aim constraints in the stack, and the aims run from
the base up, so the stalk leans behind each dash, whips past the stop and
settles with its segment lengths unchanged.""",
        "tips": [
            "Window length is waves times waveLength over frequency: longer rings read more earlier frames.",
            "To ring a chain's rotation, ring aim targets and aim each joint at the next one up; keep the jiggles below the aims in the stack.",
            "Measure a jiggle in the part it hangs from (rigExec:space) so that part's own motion is not repeated.",
            "Use inputs:axisAmplitude to keep a ring in one plane, for a pendulum or a door.",
            "The first frames of a .rigexec reader have less history; rigExec:ignoreFirstFrame drops the jolt of starting from rest.",
        ],
        "see_also": [("cloth_mover", "Cloth Mover"), ("aim_constraint", "Aim Constraint"),
                     ("control", "Control")],
    },

    "single_chain_ik_constraint": {
        "title": "Single-Chain IK Constraint",
        "schema": "RigExecSingleChainIkConstraint",
        "summary": "Re-poses an existing joint chain of any length onto an effector goal.",
        "description": """FBX-style single-chain IK, and the only IK in RigExec that is a
**constraint** rather than a solver: it does not publish a frame array that
joints extract from, it revises the joint frames that are already there —
whatever the steps below it in each joint's stack left.
Name the two endpoints — `rigExec:firstJoint` and `rigExec:endJoint` — and the
chain between them is inferred from namespace nesting, so the same node drives
a two-joint chain or a ten-joint one. The first joint's origin stays planted,
segments keep their lengths by default, and the end joint lands on the effector
whenever the goal is in reach.""",
        "how_it_works": """The constraint runs in the pose phase at its place in the
rig's pose stack, and the skin movers read the solved chain at their
`final` transform read phase, the top of each joint's stack. At compile
time it walks `endJoint`'s ancestors up to
`firstJoint` to infer the ordered chain, and `rigExec:moves` must restate that
complete set. Each evaluation it reads the chain's current frames and the
effector's frame, solves the positions with deterministic FABRIK inside the
plane chosen by `rigExec:solverMode` (`rotatePlane` uses the pole point and
`inputs:twistDegrees`; `singleChain` takes the plane from the effector's own
orientation and ignores both), then rebuilds each non-end frame with its X axis
aimed at the next solved joint (`rigExec:orientationMode = "preserve"` keeps
each input frame's orientation relative to its bone instead) and writes the
whole chain back atomically — a
failed solve passes every joint through untouched rather than half-posing the
limb. `rigExec:evaluationMode` decides whether the segment lengths come from
the joints' rests (`neverTS`, the default) or from their animated translation
and scale. `inputs:stretch` blends uniform extension from zero (rigid lengths)
to one (full extension to a goal beyond the chain's reach). It never shortens
the chain, and the common mover envelope also blends that extension.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1846-1859 -- exactly one prim target, or compile fails.
            ("`rigExec:firstJoint`", "Joint that anchors the chain; its origin never moves.", "yes"),
            # rigEvaluatorCompile.cpp:1860-1882 -- must be a namespace descendant of firstJoint,
            # and every prim between them must be a RigExecJoint.
            ("`rigExec:endJoint`", "Final joint of the chain, nested under the first.", "yes"),
            # rigEvaluatorCompile.cpp:1846-1859 (exactly one) and 1901-1907 (bound as a frame source).
            ("`rigExec:effector`", "Single transform provider supplying the IK goal.", "yes"),
            # rigEvaluatorCompile.cpp:1890-1899 -- moves must EQUAL the inferred chain,
            # no more, no less; rigEvaluatorValidation.cpp:616-628 additionally
            # requires >= 2 prim targets.
            ("`rigExec:moves`", "Every joint of the inferred chain, restated exactly.", "yes"),
            # rigEvaluatorCompile.cpp:1908-1930 -- bound only in rotatePlane mode, and
            # never required at compile time; bakedPose.cpp:5114-5123 downgrades an
            # empty list in object pole mode to a pass-through diagnostic.
            ("`rigExec:poleVectorObjects`", "Providers blended into the pole point when "
             "`poleVectorMode` is `object`; unused by `singleChain`.", "no"),
            # schema.usda:82-91 -- optional on every mover; when bound it replaces
            # inputs:defaultWeight as the envelope. rigEvaluatorValidation.cpp:750-759
            # and 322-328: this operator is always multi-target, so the only legal
            # binding is a CONSTANT one-element field whose rigExec:weightTarget is
            # the constraint prim itself.
            ("`rigExec:weightObject`", "Constant one-element weight field targeting the "
             "constraint prim, supplying the envelope instead of "
             "`inputs:defaultWeight`.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
            ("Constraint base", "RigExecConstraint"),
        ],
        "example": """A box arm — three joints, two segments — lies along +X; the diamond
effector control swings up and back over the frame range and the wrist tracks
it exactly, folding the arm at the elbow. The pyramid control above the elbow
is the pole-vector object, and it swings through z: the bend plane follows it,
so the elbow leaves the XY plane and comes back. Two matrix movers skin the one
mesh from the two bones through dense static weights that partition the points
at the elbow ring.""",
        "tips": [
            "`solverMode = \"singleChain\"` ignores the pole and `inputs:twistDegrees` "
            "entirely — the effector's orientation picks the bend plane — and the "
            "pole relationships are not even bound in that mode, so leftover pole "
            "wiring cannot break the compile.",
            "`inputs:stretch` defaults to zero: a goal past full reach returns "
            "the chain straightened down the root-to-goal ray at its original "
            "length. Set it within [0, 1] to blend uniform extension. Connected "
            "float inputs and interactive property overrides are supported.",
            "The chain, the effector and the pole are named by their own "
            "relationships: this operator does not read the generic "
            "`rigExec:sources` list at all.",
            "Do not author the inherited `inputs:affect*` masks or the "
            "`inputs:translationOffset`/`rotationOffset`/`scaleOffset` values here, "
            "and do not author `rigExec:rotationOrder`: this operator honors no "
            "channel group, and any authored opinion — even one equal to the "
            "default — is a compile error.",
        ],
        "see_also": [
            ("two_bone_ik", "Two-Bone IK"),
            ("aim_constraint", "Aim Constraint"),
            ("joint", "Joint"),
        ],
    },
    "matrix_mover": {
        "title": "Matrix Mover",
        "schema": "RigExecMatrixMover",
        "summary": "Carries points by a provider's rigid delta under a weight field.",
        "description": """The workhorse deformer: it reads one transform provider's
rest-relative delta and applies it to the moved points, scaled per point
by a weight object. One mover at constant weight is a rigid attachment;
several stacked on one target are applied in sequence, each from the
preceding revision, which is exact wherever a point has a single
influence and is not linear blend skinning where weights overlap — that
is the Skin Mover's job. Naming a bare prim — a joint, a control or an
Xformable — instead of a `points` property moves that prim's FRAME the
same way, as a step of the pose stack.""",
        "how_it_works": """The provider publishes `computeMatrix`, the rest-to-posed map of its
own frame, and the mover blends it over the
incoming points as `p' = q + w (T q - q)` (schema.usda:2552-2553), where
`w` is the bound weight field or, with none bound,
`inputs:defaultWeight`. `rigExecReadPhase` metadata on
`rigExec:transform` chooses which revision of the provider is read: the default `base` binds the provider
itself, `final` binds the head of its frame chain
(matrixMover.cpp:105-118). The result is passed down the point chain,
and the compiler synthesizes the recompute revisions that keep authored
`normals` and `extent` on that gprim current. On a mesh, `primvars:normals`
wins over `normals`; vertex, varying and faceVarying normals keep their
layout, a leftHanded mesh's normals are negated, and indexed or other
interpolations refuse the compile.""",
        "wiring": [
            # movers/matrixMover.cpp:223-226 rejects anything but exactly one
            # target, and :273-279 rejects a target that is not a
            # RigExecControl or RigExecJoint ("not a catalogued matrix provider").
            ("`rigExec:transform`", "Exactly one control or joint to follow.", "yes"),
            # rigEvaluatorValidation.cpp:744-749: more than one binding is an error, none
            # is fine -- the envelope then comes from inputs:defaultWeight.
            ("`rigExec:weightObject`", "Weight field scaling the follow (optional; "
             "overrides the envelope when bound).", "no"),
            # movers/matrixMover.cpp:167-216: one native point3f[] `points`
            # property on a stock PointBased prim, or one bare Xformable, control
            # or joint for the transform domain. (No rigExec:moves is not an
            # error: without RigExecMoverAPI the prim is then not a mover at
            # all -- skipped as a grouping scope,
            # rigEvaluatorValidation.cpp:437-449 -- and with the API's empty
            # fallback, or an authored but empty one, it is reported inert,
            # :473-489.)
            ("`rigExec:moves`", "Exact points property to deform, or a bare joint, "
             "control or Xformable whose frame to move.", "yes"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A solid box control sits on a flat card, and the mover's
`rigExec:transform` points straight at that control — no joint in between —
so the card is rigidly bolted to the handle. The box slides 2.2 units along
X and yaws 24 degrees and back, and the card goes with it corner for corner,
which is what "rigid delta" means. No weight object is bound and the envelope
stays at 1, so the follow is full strength over every point of the card.""",
        "tips": [
            "The provider may be a control as readily as a joint: those are the "
            "only two types `rigExec:transform` accepts "
            "(matrixMover.cpp:273-279).",
            "`final` binds the provider's frame-chain head, so every pose step "
            "above it is included; the default `base` is the joint after the LAST "
            "SOLVER wrote it, which is not the same as \"before every "
            "constraint\" — a constraint that sits below the last solver is "
            "folded into `base` through that solver. Name a prim if you want a "
            "specific moment: the `Solvers` scope means \"after the last "
            "solver\", the `Movers` scope \"after the last constraint\" "
            "(matrixMover.cpp:105-118).",
            "Same-target movers are an ordinary stack ordered by the composed "
            "namespace: reverse-sibling post-order, so descendants run before "
            "their parent and the bottom sibling before the top (spec section "
            "4.2). Stacking is how you layer rigid follows, not how you blend "
            "influences on one point — use the Skin Mover for that "
            "(schema.usda:2685-2690).",
            "`rigExec:weightBlend = \"radial\"` blends a fraction of the "
            "rotation instead of the chord, so a partly weighted point keeps "
            "its distance from the driver's pivot; the default `linear` is the "
            "classic cluster. A frame mover blends its landmark points the same "
            "way (examples/15_TransformMatrixMover.usda).",
        ],
        "see_also": [
            ("skin_mover", "Skin Mover"),
            ("static_weight", "Static Weight"),
            ("joint", "Joint"),
        ],
    },
    "skin_mover": {
        "title": "Skin Mover",
        "schema": "RigExecSkinMover",
        "summary": "Blends many influences per point in one pass, UsdSkel-style.",
        "description": """Character skinning in a single node: `rigExec:influences` lists the
joints, and the UsdSkel-shaped `rigExec:jointIndices` /
`rigExec:jointWeights` arrays say which of them move each point and by
how much. A stack of matrix movers applies one influence at a time over
the preceding revision, which matches a skinCluster only where a point
has exactly one influence; the skin mover gathers every influence of a
point and blends them together, so shared points bend smoothly instead
of hinging. `rigExec:skinningMethod` picks the blend: `classicLinear`
for linear blend skinning, `dualQuaternion` for the volume-preserving
one.

Flat cut-out artwork binds to a [2D skeleton](skeleton_2d.md) the same
way: the skeleton's bones are the influences and the weights are
authored arrays like any other skin's. A [sphere weight](sphere_weight.md)
placed inside each bone, at the midpoint of its segment and stretched along
it with `inputs:scaleX`, describes the region it owns, and
`rigexec.binding.generate_skin_weights(stage, skin_mover)` writes the
arrays from those spheres, or from any other volume weight placed inside an
influence: per point, each influence's volume field at the setup pose,
normalised over `rigExec:influences`. The rows are
authored data, generated once rather than evaluated per frame, so
re-place the spheres and regenerate the rows after moving a rest or
changing a bone's strength; an optional `point_indices` list regenerates
only those rows.""",
        "how_it_works": """The mover is one revision in its target's point chain, so it runs in
the mover-application walk after solving: it reads
every influence's `computeMatrix` (the rest-to-posed map) at the
`rigExecReadPhase` declared on `rigExec:influences`, gathers `rigExec:elementSize` index/weight
slots per point in point order, and accumulates them — `classicLinear`
sums `w_k T_k p` and leaves the weight shortfall `1 - sum w_k` on the
rest point, while `dualQuaternion` splits each influence once per
time its matrix moves into a pre-rotation stretch and a unit dual
quaternion, blends along the shortest arc with one normalisation, and
enters the same shortfall as an identity influence. Each influence is a
node of its own in the evaluation graph, and each vertex group of the
target reads only the influences its points name, so moving one joint
reruns only the groups that joint weights. The resulting points are then
mixed against the incoming revision by the common mover envelope —
`inputs:defaultWeight`, or a bound `rigExec:weightObject` — so the
envelope fades the whole skin, not one influence. The layout's element
shape, index range and non-negative finite weights are checked at
compile and again whenever the cached layout is resolved, and the
influence matrices a group reads are checked whenever it runs (finite,
affine); a mismatch
fails the application rather than skinning a truncated array.""",
        "wiring": [
            # movers/skinMover.cpp:109-113 -- empty rigExec:influences is refused at compile.
            # movers/skinMover.cpp:114-126 -- each target must be a RigExecControl or RigExecJoint.
            ("`rigExec:influences`", "Ordered joints or controls the indices "
             "address; at least one, and each must be a catalogued provider.", "yes"),
            # movers/skinMover.cpp:80-102 -- exactly one exact point3f[] points
            # property on a stock PointBased prim.
            ("`rigExec:moves`", "The one exact `points` property to skin.", "yes"),
            # movers/skinMover.cpp:160-175 -- lengths must match each other and, for a
            # non-empty target mesh, points * elementSize.
            ("`rigExec:jointIndices` / `rigExec:jointWeights`",
             "Parallel per-point arrays, `elementSize` slots per point in point "
             "order.", "yes"),
            # moverGraph.cpp:2792-2795 -- no weight object means inputs:defaultWeight
            # broadcasts as the envelope; a bound packet supplies it per point.
            ("`rigExec:weightObject`", "Optional field supplying the envelope "
             "instead of `inputs:defaultWeight`; fades the whole skin.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """Two identical 24-quad ribbons lie flat in the floor on either side of
one three-joint chain, and each is skinned by ONE skin mover. Both
movers name the same `rigExec:influences` and carry the same
`rigExec:jointIndices` / `rigExec:jointWeights` — two influence slots
per point, ramping 1 → 0 linearly across each span, so the bend draws as
a curve rather than a crease at the joints. The only difference between
them is `rigExec:skinningMethod`: the bright ribbon is
`dualQuaternion`, the dim one `classicLinear`. Where the wrist rolls 45°
the linear ribbon's cross-section pinches from its rest width of 1.500
to 1.386 and its tip falls short of the arc; the dual-quaternion ribbon
holds 1.500 at every column.""",
        "tips": [
            "`rigExec:elementSize` is the same for every point: pad a point that "
            "needs fewer influences with a zero weight. Weights are never "
            "renormalized, and a sum below one holds the point toward its rest "
            "position in proportion rather than dragging it to the origin.",
            "Influences must be RigExec provider prims (controls or joints), not "
            "arbitrary matrix attributes, and the read phase accepts only `base` "
            "or `final`; read `final` so constraints that revise a joint are "
            "included.",
            "`classicLinear` has the SIMD path and is the cheaper blend; "
            "`dualQuaternion` is scalar but keeps volume through twists, which is "
            "what a candy-wrapped wrist or the pinch at a bent elbow is missing.",
        ],
        "see_also": [
            ("matrix_mover", "Matrix Mover"),
            ("fk_chain", "FK Chain"),
            ("joint", "Joint"),
            ("skeleton_2d", "Skeleton 2D"),
            ("sphere_weight", "Sphere Weight"),
        ],
    },
    "blendshape_mover": {
        "title": "Blendshape Mover",
        "schema": "RigExecBlendShapeMover",
        "summary": "Sums sculpted blend channels into one delta pass.",
        "description": """Applies facial-style blend shapes: each bound blend input contributes
its weighted channel delta, the mover sums them all, scales the total by
its weight object, and adds it to the moved points. Channels compose
independently, so a smile and a brow raise layer without interfering.""",
        "how_it_works": """Every `rigExec:blendInputs` channel evaluates its samples against
its weight (interpolating in-betweens by activation), producing one
delta array. The mover sums the channel deltas, multiplies by the common
envelope (the bound mask field, or `inputs:defaultWeight` when none is
bound), and revises the points. Target
topology must match the moved mesh point for point.""",
        "wiring": [
            ("`rigExec:blendInputs`", "Blend channels to sum.", "yes"),
            ("`rigExec:weightObject`", "Mask scaling the summed delta.", "no"),
            ("`rigExec:moves`", "Exact points property to deform.", "yes"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A face card plays two channels in sequence: Smile sweeps through an
in-between (corners widen, then lift) and BrowRaise pulses the top row
up, all under a constant mask.""",
        "tips": [
            "Keep targets as invisible Points prims beside the geometry so the "
            "stage stays self-contained.",
            "A painted mask lets one mover shape the whole face while "
            "protecting the ears, neck seam, or scalp.",
        ],
        "see_also": [
            ("blend_input", "Blend Input"),
            ("blend_sample", "Blend Sample"),
            ("static_weight", "Static Weight"),
        ],
    },
    "curve_mover": {
        "title": "Curve Mover",
        "schema": "RigExecCurveMover",
        "summary": "Transports points through a solver's frame array, follows a NURBS wire curve, or emits frame origins.",
        "description": """Frame transport for geometry. In `ribbon` mode each moved point
carries a bind parameter that picks a spot in the driver frame array, and
the point is mapped by the rest-relative rigid transform read there — so a
dense mesh spread across the parameter bends, while a prop whose every
vertex shares one parameter rides rigidly. In `emitGuidePoints` mode the
mover skips the bind and writes the frame origins straight out as points.
Neither mode samples a curve: the frames are the input, and any solver that
publishes a frame array — a ribbon, an FK chain, spline IK, a twist
distribution — can supply them. `wire` mode does read a curve: each point
moves by the displacement of the `UsdGeomNurbsCurves` named by
`rigExec:driverCurve` at the parameter it was bound to.""",
        "how_it_works": """The mover runs as one revision on its `rigExec:moves` target's point
chain, reading the driver solver's frames after the pose phase has solved
them. It builds one rigid map per element from that element's rest
landmarks to its posed landmarks, then places each point by clamping its
bind u to [0, 1], scaling it across the array, and blending the two
neighbouring maps' results — so the array's cardinality, not a curve, sets
the resolution of the transport. Guide emission needs no bind at all: it
copies frame origin `i` to point `i`, and fails the revision if the counts
differ. In `wire` mode the mover instead reads the driver curve's posed
control points at the `rigExecReadPhase` declared on `rigExec:driverCurve`,
or poses them from `rigExec:driverTransforms`, and adds each point the
curve's displacement from its authored shape at the point's bind u, faded
over its bind distance by `inputs:dropoffDistance`. The compiler maintains
the moved mesh's normals and extent afterwards.""",
        "wiring": [
            ("`rigExec:driverFrames`", "Any solver publishing a frame array "
             "(ribbon, FK chain, spline IK, twist distribution).",
             "ribbon and emitGuidePoints modes"),
            # libs/rigExec/internal/movers/curveMover.cpp:100-106 and
            # moverGraph.cpp:3375-3381: `params.valid =
            # !params.bindCoords.empty()` in ribbon mode; emitGuidePoints sets
            # valid unconditionally. The wire reads (u, d) per point
            # (moverGraph.cpp:3459-3469; geometryKernels.h:329-346).
            ("`rigExec:bindCoordinates`", "Per-point `primvars:st`; u picks the "
             "spot in the frame array, or in `wire` mode (u, d) is the rest "
             "curve's parameter and the point's distance from it.",
             "ribbon and wire modes"),
            # libs/rigExec/internal/movers/moverRegistry.cpp:373-394
            # (RigExecValidateMoverTargets): a typed points mover's target must
            # be a point3f[] `points` property on a UsdGeomPointBased prim, or
            # compile refuses the mover.
            ("`rigExec:moves`", "Exact native points property to write.", "yes"),
            # libs/rigExec/internal/movers/curveMover.cpp:134-151 binds the curve's
            # points (at this relationship's read phase), order and knots for
            # the wire; ribbon and emitGuidePoints read only driverFrames.
            ("`rigExec:driverCurve`", "`wire` mode: the `UsdGeomNurbsCurves` "
             "whose displacement the points follow. Unread in the other modes, "
             "where the frames already carry the curve's shape.", "wire mode"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """Three controls stacked up Y are the only animation, and an FK chain
that claims no joints turns them into a three-element frame array. One
curve mover spreads a 45-point streamer -- five columns across, nine rows
up -- over the whole u range so it curls and twists between the frames, a
second pins all four corners of each card to a single u so the cards ride
rigidly at 0.15, 0.5 and 0.85, and a third in `emitGuidePoints` mode
writes the same three frame origins out as a gold guide curve. The
streamer sits wholly at negative x and the cards at positive x, so the
gold line up the middle is the third mover's output on its own -- the
frame origins themselves, one point per element. There is no ribbon, no
joint and no driver curve in the file.""",
        "tips": [
            "Any frame-publishing solver drives this mover — an FK chain that "
            "claims no joints is a legal frame source, and the array's element "
            "count is the transport resolution.",
            "`emitGuidePoints` writes one point per frame: give the target "
            "exactly as many points as the solver has elements or the revision "
            "fails and passes through unchanged.",
            "Bind u is clamped and scaled across the array, so equal u on every "
            "vertex of a prop rides one spot rigidly and a spread of u bends; "
            "u = 0 rides the first element's map exactly, u = 1 the last.",
        ],
        "see_also": [
            ("ribbon", "Ribbon"),
            ("fk_chain", "FK Chain"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "lattice_mover": {
        "title": "Lattice Mover",
        "schema": "RigExecLatticeMover",
        "summary": "Deforms points through a legacy cage or a regular interpolation grid.",
        "description": """Free-form deformation: a native Points or mesh cage surrounds the
geometry, and posing the cage (default time is the bind, timeSamples are
the posed cage) carries the moved points through tensor-product basis
evaluation. Fewer cage points than mesh vertices drive broad, smooth
shaping — bulges, bends, squash and stretch.""",
        "how_it_works": """The default `rigExec:evaluation = legacy` is the tensor-product
Bernstein cage evaluator. `regularGrid` interpolates cage displacement from
canonical `origin` and `spacing`, with separate linear, cardinal, B-spline or
Catmull-Rom interpolation on each axis. `divisions` uses x-fastest ordering;
single-point axes are supported. Outside coordinates retain their extrapolated
basis weights while individual cage indices clamp at the boundary.

`strength` and per-point `mask` scale the displacement before the common mover
envelope. `cageMatrix` and `targetMatrix`, optionally followed by the two
`frames` providers, define the coordinate spaces. `pointSpace = common` is for
points already in a shared asset space; `local` is for object-local points.
These settings and `frames` belong to `regularGrid`; authoring them with
`legacy` fails the mover's compile check. The cage points are read at the
`rigExecReadPhase` declared on `rigExec:cage`; `frames` providers take
`base` or `final`.

`.rigexec` exports carry these settings from format revision 21. A revision
20 file has none of them and plays the legacy cage evaluator.""",
        "wiring": [
            ("`rigExec:cage`", "Native Points/mesh prim supplying cage points.", "yes"),
            ("`rigExec:moves`", "Exact points property to deform.", "yes"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A 2×3×2 Bernstein cage bulges its middle layer outward and back,
widening the middle of a vertical strip. Bind and posed cage share the
same point ordering.""",
        "tips": [
            "Hide the cage (`visibility = invisible`): it is scaffolding, not "
            "geometry.",
            "Follow a bulge with a Smooth mover to settle the lattice falloff "
            "or a Volume Correct mover to hold girth.",
        ],
        "see_also": [
            ("smooth_mover", "Smooth Mover"),
            ("volume_correct_mover", "Volume Correct Mover"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "surface_binding_mover": {
        "title": "Surface Binding Mover",
        "schema": "RigExecSurfaceBindingMover",
        "summary": "Follows fixed barycentric attachments with vector offsets.",
        "description": """Each affected point blends one or more persistent surface bindings.
The mover stores the binding indices, generalized barycentric weights and
three-component offsets as attributes. It reads the driver's selected point
revision and never searches again for a nearest point. Offsets rotate in a
local tangent, bitangent, normal frame.""",
        "how_it_works": """`vertexOffsets` groups bindings by affected vertex;
`polygonOffsets` groups `pointIndices` and `barycentricWeights` by binding.
`bindingWeights` combines their positions. Polygon mode uses a Newell normal
and the first nonzero polygon edge as its tangent. Smooth normal mode uses
area-weighted vertex normals interpolated by the binding weights, with the
tangent projected into that normal's plane. Degenerate frames contribute
zero in their collapsed offset directions. `deltaMultiplier` and optional
per-target-point `deltaMultipliers` scale the transported three-component
offset: zero binds directly to the surface, one preserves the saved offset,
and negative finite values are allowed. These are independent of the envelope. Optional masks and strength blend
the resulting position over the incoming point revision.

Limit mode reads authored, factored control-point position and u/v derivative
stencils (`limitOffsets`, `limitIndices`, `limitWeights`, `limitDuWeights`,
`limitDvWeights`). These stencils must come from the chosen subdivision surface
and parameter coordinates; ordinary polygon weights are not limit stencils.
Geometric limit normals come from the derivative cross product. Topology edits
require rebinding and regenerating limit stencils.

With optional `frames`, `surfaceRestMatrix` times the first provider's
rest-to-pose map converts driver points back to surface-local coordinates;
`surfaceToBinding` maps them into binding space. `targetRestMatrix` times the
second provider's map returns bound positions to target point space. Without
frames, the authored matrices alone perform this conversion. Evaluation never
writes to the stage. Native evaluation, frame-cache workers and `.rigexec`
playback apply the same immutable payload; a `.rigexec` plays it through
the mover's external playback kernel.""",
        "wiring": [
            ("`rigExec:surface`", "Driver point-based prim; final phase follows its completed modifier chain.", "yes"),
            ("`rigExec:moves`", "One exact native point3f[] points property.", "yes"),
            ("`rigExec:frames`", "Optional surface and target rest-to-pose providers, in that order.", "no"),
        ],
        "no_gif": True,
        "example": """For one triangle binding, author `vertices = [0]`,
`vertexOffsets = [0, 1]`, `polygonOffsets = [0, 3]`,
`pointIndices = [0, 1, 2]`, `barycentricWeights = [0.2, 0.3, 0.5]`,
`bindingWeights = [1]` and `offsets = [(0.1, 0.2, 0.4)]`.
Wire `rigExec:surface` to the driver mesh, with a `final` read phase when
other movers deform it, and `rigExec:moves` to the driven points property.
Apply `RigExecMoverAPI`.""",
        "tips": ["Use polygon/geometric settings for barycentric bindings on the control mesh.",
                 "Limit mode requires position and derivative stencils; missing arrays are diagnosed.",
                 "Surface binding does not replace modifiers that deform the driver cage."],
        "see_also": [("surface_mover", "Surface Mover"), ("skin_mover", "Skin Mover")],
    },
    "patch_mover": {
        "title": "Patch Mover",
        "schema": "RigExecPatchMover",
        "summary": "Sticks points onto a NURBS patch at controller-drivable UV coordinates.",
        "description": """Evaluates a `UsdGeomNurbsPatch` surface at normalized `(u, v)` coordinates
read from the XY components of a `UsdGeomPointBased` UV input prim and writes
the evaluated surface positions to the target's `points` property. Because
`rigExec:uvPoints` and `rigExec:patch` both honor `rigExecReadPhase` metadata,
controllers can drive the UV input points or deform the NURBS patch through
earlier movers in the stack.

UV shapes mix into the UV points before the patch is evaluated:
`rigExec:uvShapes` lists them and `inputs:uvWeights` holds one weight per
shape, by index -- typically connected, in shape order, to a control's avars
(smile, frown, mouthOpen; upperOpen, upperClosed). Shapes add to the neutral
UV points, so sliders mix, and the mix happens in UV space, so in-between
positions follow the surface rather than cutting through it.

Contact pairs keep two curves on one patch apart. `rigExec:uvContactLower`
and `rigExec:uvContactUpper` pair UV points by index, and after the shapes
mix no lower point stands above its upper partner in v: a pair that would
cross meets at the midpoint of the two. A lower lip that mouthClose lifts
past a closed upper lip, or a lower lid that rises into a closing upper lid,
presses against it instead of passing through. Additive shapes alone cannot
promise that: jawOpen plus mouthClose must close the lips, so mouthClose
alone moves them past each other.""",
        "how_it_works": """The mover reads the NURBS patch's `points`, optional `pointWeights`,
`uVertexCount`, `vVertexCount`, `uOrder`, `vOrder`, `uKnots`, `vKnots`, `uForm`
and `vForm`, together with the `points` array named by `rigExec:uvPoints` at
each relationship's declared `rigExecReadPhase`. The UV shapes, each read at
`rigExec:uvShapes`' phase with as many points as the neutral, then add to it:
`uv = neutral + sum_k w_k (shape_k - neutral)`, accumulated in double, where
`w_k` is the value of the k-th source `inputs:uvWeights` connects to (a float
or a double), or with no connection the k-th authored entry (an empty array
leaves every shape at zero). Weights are not clamped. Each contact pair `k`
then compares the v of point `rigExec:uvContactLower[k]` with the v of point
`rigExec:uvContactUpper[k]`; when the lower one is higher, both take the mean
of the two, and u is left alone. For each target vertex (or
broadcast from a single UV point when `uvPoints` has length 1), normalized
parameters `(u, v) = (uvPoint.x, uvPoint.y)` are clamped to `[0, 1]` for `open`
form or wrapped into `[0, 1)` for `closed`/`periodic` form, mapped into the
active knot spans `[knots[order - 1], knots[vertexCount]]`, and evaluated by
tensor-product Cox-de Boor basis functions (rational when `pointWeights` is
authored). The common `RigExecMoverAPI` envelope blends the candidate surface
positions over the incoming point revision.""",
        "wiring": [
            ("`rigExec:patch`", "Native `UsdGeomNurbsPatch` prim supplying the NURBS surface (`base` or `final` read phase).", "yes"),
            ("`rigExec:uvPoints`", "Native `UsdGeomPointBased` prim or `.points` property whose XY coordinates supply normalized `(u, v)` parameters (`final` when controller-driven); the neutral the UV shapes are measured from.", "yes"),
            ("`rigExec:uvShapes`", "Ordered UV shapes: `UsdGeomPointBased` prims or `.points` properties with as many points as `rigExec:uvPoints`.", "no"),
            ("`inputs:uvWeights`", "One weight per UV shape, by index: connected in shape order to float or double sources (avars), or an authored `float[]`.", "no"),
            ("`rigExec:uvContactLower` / `rigExec:uvContactUpper`", "Index-aligned `int[]` contact pairs: UV point `lower[k]` never rises above UV point `upper[k]` in v.", "no"),
            ("`rigExec:moves`", "Exact native `point3f[]` points property to stick onto the patch.", "yes"),
        ],
        "no_gif": True,
        "example": """Author a `UsdGeomNurbsPatch` prim and a `UsdGeomPoints` UV carrier prim whose
points lie in `[0, 1] x [0, 1]`. Drive the UV carrier's `points` with a
`RigExecMatrixMover` or `RigExecSkinMover` bound to a `RigExecControl`, then
wire `rigExec:patch` to the patch and `rigExec:uvPoints` (with
`rigExecReadPhase = "final"`) to the UV carrier.

`examples/17_PatchCurveShapes.usda` mixes UV shapes instead: the mover's
`rigExec:uvShapes` names four UV sets, and `inputs:uvWeights` connects to a
control's four float avars in the same order.

`examples/18_PatchMouth.usda` puts two curves on one patch: upper and lower
lips in one `BasisCurves`, mixed by the 27 ARKit jaw and mouth blend-shape
avars, with one contact pair per lip column so the lips touch but never
cross.""",
        "tips": [
            "Set `rigExecReadPhase = \"final\"` on `rigExec:uvPoints` when controllers move the UV points through earlier movers.",
            "Set `rigExecReadPhase = \"final\"` on `rigExec:patch` when the NURBS patch control vertices are themselves deformed by the rig.",
            "A single-element `uvPoints` array broadcasts its `(u, v)` coordinate to every target point.",
            "Connection k of `inputs:uvWeights` weights shape k of `rigExec:uvShapes`: keep the two lists in the same order, and as long as each other.",
            "Shapes add to the neutral and are not clamped, so a weight past 1 exaggerates a shape and a negative one reverses it.",
            "Contacts move v only. Give each pair one u in the neutral and in every shape -- the same column of both curves -- and the curves cannot cross between columns either.",
            "A crossing pair meets at its midpoint, so a closing shape that moves both curves equally toward each other (mouthClose) leaves closed lips where they were.",
        ],
        "see_also": [("surface_mover", "Surface Mover"), ("surface_binding_mover", "Surface Binding Mover"), ("curve_mover", "Curve Mover"),
                     ("blendshape_mover", "Blend Shape Mover")],
    },
    "surface_mover": {
        "title": "Surface Mover",
        "schema": "RigExecSurfaceMover",
        "summary": "Drapes points onto an animated driver surface.",
        "description": """Conforms sticker patches to a moving mesh: every moved point is pulled
onto the closest point of the driver's triangulated surface, and the
common envelope blends that contact back over the incoming points. Use it
for decals, clothing patches, and anything that must finish flush against
deforming skin. In v0.1 `rigExec:mode` selects no numeric difference —
`attach` and `project` both project at full strength — so the mover is a
contact pass, not a slide-along-the-surface follow.""",
        "how_it_works": """The mover is one revision in its target's point chain, so it runs in
the mover-application walk after solving and after every earlier revision
on that chain. It reads the driver prim's `points` at
the `rigExecReadPhase` declared on `rigExec:surface` plus its
`faceVertexCounts` /
`faceVertexIndices`, fans every face into a triangle fan, and takes the
closest point over all of them per moved point; the envelope then blends
that candidate over the incoming revision, and the compiler re-synthesizes
authored `normals` and `extent` afterwards. The search carries no
frame-to-frame state, so a point roughly a facet away from the driver
tracks it smoothly while a point far away can flip between near-tied
facets and pop.

`snapMode` supports `onSurface`, `inside`, `outside`, and `outsideSurface`.
`offset` measures distance in surface-local space; `mask` blends each target
point independently. Explicit `triangles` preserve a source application's
tessellation. `surfaceMatrix` and `targetMatrix`, optionally followed by the
two `frames` providers, define local/common point conversion and the nearest
point metric. Directional projection and above-surface normal projection
are not implemented by these nearest-surface settings.

`.rigexec` exports carry these settings from format revision 21. A revision
20 file has none of them and plays the legacy closest-point snap.""",
        "wiring": [
            # movers/surfaceMover.cpp:231 (ValidateSurface) refuses anything
            # but exactly one surface target. Compile sets the mover aside as a
            # skipped operation with a warning and the rest of the rig compiles
            # (verified: with the relationship cleared, the example stage
            # compiles, evaluates, and lists DrapeStickers in
            # skipped_operations).
            ("`rigExec:surface`", "Native mesh prim supplying the driver "
             "surface; without exactly one, compile sets the mover aside with "
             "a warning and the rest of the rig still runs.", "yes"),
            # rigEvaluatorValidation.cpp:437-449: a prim with no rigExec:moves
            # relationship (no RigExecMoverAPI) is passed over as a grouping
            # scope; 473-489: empty targets report a notice and go inert for
            # the generation.
            ("`rigExec:moves`", "Exact points property to drape.", "yes"),
            # Only a non-base phase binds the driver to a moved chain
            # output; an unparseable phase is a compile error.
            ("`rigExec:surface` `rigExecReadPhase`", "Metadata: `base` for "
             "the driver's authored points, `final` when the driver is "
             "itself rigged.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A 6x6 quad sheet hinges up about its camera-right edge and back under
one `avars:rz` control, and two sticker patches sharing one mesh ride it,
floating 1.4 above the sheet at rest. `FollowSheet` carries the patches
roughly along with the same joint through a per-point weight, and
`DrapeStickers` then projects them onto the sheet read at `final`, which
is why the drape stays smooth: every sticker point starts within a facet
of the surface. The 0.75 envelope stops each patch a steady distance
above the sheet rather than landing it coplanar, which is what keeps it
out of a z-fight with the surface it landed on — and what you see moving
is that standoff staying parallel to the sheet as the sheet bends away
underneath it. `FollowSheet` is nested inside `DrapeStickers` and
`BendSheet` is authored last, because movers run in reverse composed
namespace order with descendants ahead of their parent.""",
        "tips": [
            "Keep the moved points close to the driver — roughly a facet or "
            "less. The closest-point search runs per point per frame with no "
            "continuity, so distant points sit on near-ties between facets and "
            "jump when the winner changes; a rough matrix-mover follow ahead of "
            "the drape is the fix.",
            "Read the driver at `final` when the driver mesh is itself moved by "
            "the rig, and at `base` when it carries authored point animation; "
            "`base` on a rigged driver drapes onto the undeformed surface.",
            "`rigExec:mode` is inert in v0.1: the kernel pins the operation to "
            "full-strength projection for both tokens, so `attach` does not yet "
            "transport points along the surface. Shape the result with the "
            "common envelope instead — below 1 it leaves a standoff and stops "
            "the patch z-fighting with the surface it landed on.",
        ],
        "see_also": [
            ("matrix_mover", "Matrix Mover"),
            ("lattice_mover", "Lattice Mover"),
            ("static_weight", "Static Weight"),
        ],
    },
    "smooth_mover": {
        "title": "Smooth Mover",
        "schema": "RigExecSmoothMover",
        "summary": "Relaxes points with uniform Laplacian smoothing.",
        "description": """One full Laplacian step over the mesh's own edge adjacency, blended
through the common envelope. It settles lattice falloff, melts sculpt
pops, and rounds low-poly cages — anywhere high-frequency shape needs
taking down without leaving the mover stack.""",
        "how_it_works": """It runs as one point revision in the mover stack, its place in the
order taken from its position in the composed namespace like every other
mover. Each point moves toward the average of its edge neighbors
(uniform weights, fixed adjacency built from the destination prim's own
`faceVertexCounts` / `faceVertexIndices`); the envelope mixes that full
step over the incoming points. One iteration is a low-pass filter, so
detail at the sampling limit of the cage goes first and broad shape
survives nearly untouched — at envelope 1 a symmetric spike collapses
exactly to its neighbors' centroid, so partial envelopes are the normal
working range. Points with no neighbors are left alone, and invalid
topology passes straight through.""",
        "wiring": [
            # rigEvaluatorValidation.cpp:438 a mover with no rigExec:moves is skipped
            # as a grouping scope (it would silently do nothing),
            # movers/moverRegistry.cpp:384 the target must be a native
            # UsdGeomPointBased point3f[] points property, and :396 a smooth mover
            # (handler.singleTarget) must have exactly one such target in v0.1.
            ("`rigExec:moves`", "Exact points property to relax.", "yes"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A 13×9 sheet is authored crumpled: an egg-crate quilt riding on a
broad swell. The quilt's period is exactly four grid steps in both axes,
which is the one frequency a uniform Laplacian annihilates — its
eigenvalue is (cos π/2 + cos π/2)/2 = 0 — while the swell's is
(cos π/12 + cos π/8)/2 = 0.9449. So as the mover's `inputs:defaultWeight`
spline ramps 0 → 1 → 0 the single step irons the quilt away to
*nothing* and lets it crumple back, while the swell keeps 94.5% of its
height: the sheet's centre goes 0.610 → 0.425, which is 94.5% of the
0.45 swell alone. The frequency split, made exact.
The border ring lifts as it relaxes — its mid-edge point rises 0.16 →
0.04 above the flat and pulls 0.17 inward — because boundary points have
fewer neighbors to average.""",
        "tips": [
            "Chain smooth after lattice or blendshape passes to settle their "
            "high frequencies.",
            "The mover has no parameters of its own: drive strength with the "
            "envelope or a weight object.",
            "Adjacency is the destination's own topology, so open borders drift "
            "inward toward their neighbors; bind a per-point weight object "
            "holding the border at 0 to pass those points through untouched.",
        ],
        "see_also": [
            ("lattice_mover", "Lattice Mover"),
            ("volume_correct_mover", "Volume Correct Mover"),
            ("blendshape_mover", "Blendshape Mover"),
        ],
    },
    "delta_mush_mover": {
        "title": "Delta Mush Mover",
        "no_gif": True,
        "example_key": "delta_mush_mover",
        "schema": "RigExecDeltaMushMover",
        "summary": "Smooths deformation and restores transported rest detail.",
        "description": """Smooths rest and incoming mesh points, then transports rest detail
into the smoothed deformed surface. Method reference: Mancewicz, Derksen,
and Wilson (2014), [Delta Mush](https://doi.org/10.1145/2614106.2614144).""",
        "how_it_works": """The shared kernel builds edge adjacency from mesh topology and applies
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
`frameTransport = vertex` or more than 1000 iterations stays on the CPU.""",
        "wiring": [("`rigExec:moves`", "Mesh points property to deform.", "yes")],
        "param_groups": [("Common mover envelope", "RigExecMoverAPI")],
        "example": "The animated mesh demonstrates smoothing with rest-detail restoration.",
        "tips": ["Place after the deformation to smooth.",
                 "Use compatible rest geometry and topology."],
        "see_also": [("smooth_mover", "Smooth Mover"), ("skin_mover", "Skin Mover")],
    },
    "wrinkle_mover": {
        "title": "Wrinkle Mover",
        "no_gif": True,
        "example_key": "wrinkle_mover",
        "schema": "RigExecWrinkleMover",
        "summary": "Solves coherent compression-driven folds on an already deformed mesh.",
        "description": """Adds fine folds after skinning or other mesh deformation by
comparing the posed mesh with its reference lengths. A deterministic fold guide
keeps the wrinkle pattern consistent as compression changes. Each pose solves
independently, so forward playback, reverse playback, and direct frame seeking
give the same result.
See [Wrinkle deformation](../concepts/wrinkle-deformation.md) for the supported
method and [algorithm references](../references.md) for its sources.""",
        "how_it_works": """The cloth topology builds links from a triangulated
surface and weak bending links across neighboring triangles.
Surface struts retain the structural edges and replace the bending links
with weak links at exactly neighborDistance hops through triangulated adjacency.
Vertex-index phase values are smoothed along less compressed edges to guide
the folds. Compression and the guide define fixed target edge vectors for the
current pose. Iterations adjust points in three dimensions toward those targets
while keeping them within an attachment radius of the incoming shape. Explicit and boundary
pins hold their incoming positions. Optional tangent-plane collisions restrict
inward motion relative to the incoming surface. The solved displacement can be
scaled and smoothed before the attachment bound and common mover envelope are
applied. Displacement averaging does not transport rest detail like Delta Mush.
Topology changes and degenerate surface normals can interrupt fold continuity.
There is no external-object or self-collision solve.""",
        "wiring": [("`rigExec:moves`", "One native mesh points property.", "yes")],
        "param_groups": [("Common mover envelope", "RigExecMoverAPI")],
        "example": """A 33-by-17 quad sheet starts flat. An upstream matrix mover
animates its width from full size to 65% and back. The wrinkle mover responds to
that changing compression with bounded folds while keeping its border pinned.
The authored base sheet supplies rest points and the envelope stays at one.
One displacement-smoothing pass softens the transition to pinned borders.""",
        "tips": [
            "Run after deformation; with the Builder, add the wrinkle mover before "
            "the earlier deformer because sibling application order is reversed.",
            "Mesh resolution, constraint neighborhood, and maximum displacement "
            "set the available fold shapes.",
            "Use cloth for across-triangle bending or surfaceStruts for weak "
            "connections at the selected edge-graph distance.",
            "Rest points, topology, and explicit pins must be static and unconnected. "
            "Empty rest points use the target's authored base points before its mover chain.",
            "The attachment radius also bounds the final result when wrinkleScale exceeds one.",
            "Keep vertex correspondence, topology, and normals consistent through animation.",
        ],
        "see_also": [("skin_mover", "Skin Mover"),
                     ("delta_mush_mover", "Delta Mush Mover"),
                     ("smooth_mover", "Smooth Mover")],
    },
    "cloth_mover": {
        "title": "Cloth Mover",
        "schema": "RigExecClothMover",
        "example_key": "cloth_mover",
        "summary": "Cloth with painted anisotropic materials, attachments and contact, simulated over the frames before the current one.",
        "description": """Makes one mesh behave as cloth: it hangs, swings and folds
under gravity, keeps its edge lengths, and slides over the meshes it collides
with. Pinned points follow the mesh's incoming points -- usually a skinned
garment -- and the rest are simulated. The result at a frame is a simulation
over a fixed window of the frames before it, so scrubbing, playback, a
background cache and a `.rigexec` reader agree. While a control is dragged,
the earlier frames stay the authored ones, so the pinned points follow the
drag and the rest of the cloth trails behind; the swing plays when time
moves. The live evaluator solves the window on the GPU when
the cloth is large enough, uses the legacy scalar material and nothing else
in the rig reads its points. Relationship-linked profiles use the shared CPU
solver in live, frozen and binary playback. Link `rigExec:constraints` to
`RigExecClothConstraintSet` prims for stretch, bend, damping, pins, tethers,
attachments, collision and self-contact. Each supports UV warp/weft response,
painted maps and a force-to-strength curve. See
[cloth materials and bindings](../concepts/secondary-motion.md#cloth-materials-and-bindings)
for authoring and binding conventions. Attachment constraint sets draw guide
rods between their paired source and target samples on the displayed meshes,
including vertex, barycentric and UV bindings. Enable viewport guides to see
them; select a rod to select its constraint set. Style them with the constraint
set's `guide:displayColor`, `guide:displayOpacity` and `guide:wireWidth`.
See [Secondary motion and cloth](../concepts/secondary-motion.md) for the
window, the GPU path and their costs, and
[algorithm references](../references.md) for the methods.""",
        "how_it_works": """At each of the `rigExec:windowFrames` frames before the
current one, and at the current one, the mover captures its inputs: the
points entering it, every collider's points (at the relationship's
`rigExecReadPhase`; `final` collides with the posed body) and its parameters.
The earlier frames are generations of the same compiled graph at those times,
run only as far as the cloth's inputs reach, reading the authored stage. A
collider cutting through the incoming cloth can start the solve with points
inside it, or make successive frames replay different startup transients
into contact. When that happens within a window before or after the first
frame, the window starts earlier, at the latest frame that was clear of every
collider for a whole window on either side (up to the current frame), at most
`rigExec:maxWindowFrames` back. The settling interval before contact keeps
successive frames from replaying different startup transients into it.
The solve (`clothKernel.h`) then starts the cloth on its incoming points
at the window's first frame, moving with them, and steps it to the current
frame:
`rigExec:substeps` small steps per frame of extended position-based dynamics,
each predicting the points under gravity, projecting the stretch and bend
constraints colour by colour (no two constraints of a colour share a point),
limiting each free point to its pin's rest distance (tethers), pulling points
toward their incoming positions by their pin weight and `inputs:attract`, and
pushing points out of the collider triangles they are within reach of, with
friction. A point closes the collision gap along the closest violated
triangle's normal, and a triangle counts only when its closest point is within
`max(thickness, collisionDepth)`. The common mover envelope blends the
result. On the GPU the same passes run as compute dispatches at the
publication boundary, one per pass over the whole cloth.""",
        "wiring": [
            ("`rigExec:moves`", "One native mesh's points property: the cloth.", "yes"),
            ("`rigExec:colliders`", "Meshes the cloth collides with; `rigExecReadPhase = \"final\"` reads their posed points.", "no"),
            ("`rigExec:pinWeights`", "One weight per cloth point; 1 follows the incoming points exactly.", "no"),
            ("`rigExec:constraints`", "Ordered RigExecClothConstraintSet prims; each links its bindings and paint maps.", "no"),
            ("`rigExec:restShape`", "Rest Mesh or point3f[] property, in cloth vertex order and local space.", "no"),
            ("`rigExec:uvSet`", "Float2 UV primvar used for material warp/weft directions; supports indexed vertex and face-varying values.", "no"),
        ],
        "param_groups": [("Common mover envelope", "RigExecMoverAPI")],
        "example": """`cloth_mover.usda` hangs a 17-by-17 curtain from a bar that
sways left and right and stops; the curtain swings and settles. Then a ball
rolls into the middle of the curtain from behind, holds there and rolls back,
and the curtain drapes over it and falls back. The top row is pinned to the
bar, and the ball's own matrix mover places it, so the curtain collides with
the moving ball; the `Bar` and `Ball` controls sit on what they move. Each
frame re-simulates at least the 16 frames before it; while the ball is in the
curtain the window includes a settling interval before it arrived, up to
64 frames of history. Its damping of 8 settles the bar's swing within the
short window. The animation ends at rest, so the loop ends on
its first frame. Dragging `Bar` in usdview carries the top row with it while
the hem stays nearly where the authored frames left it, so the curtain slants
back against the drag; it swings once time moves.""",
        "tips": [
            "Place the cloth above its garment's skin mover: the bottom sibling runs first.",
            "Collider points must be in the cloth mesh's local space, as meshes skinned under one rig usually are.",
            "Window frames and substeps set the cost: each evaluation solves windowFrames x substeps steps, more while a window reaches back past a contact.",
            "The window forgets motion older than itself: keep inputs:damping high enough that a swing settles within rigExec:windowFrames, or the cloth flutters and pops as old motion leaves the window.",
            "A collider passing through the incoming cloth makes the window reach back to before the contact, up to rigExec:maxWindowFrames; set it to rigExec:windowFrames to turn that off.",
            "Large cloths (2048 points and more by default) solve on the GPU in the live viewer; RIGEXEC_GPU_CLOTH=0 keeps them on the CPU.",
            "Topology, rest points and pins are fixed for a compile; editing them recompiles.",
        ],
        "see_also": [("harmonics_constraint", "Harmonics Constraint"), ("wrinkle_mover", "Wrinkle Mover"),
                     ("skin_mover", "Skin Mover")],
    },
    "volume_correct_mover": {
        "title": "Volume Correct Mover",
        "schema": "RigExecVolumeCorrectMover",
        "summary": "Pulls a deformation back toward its rest bound volume.",
        "description": """Volume preservation as a post-pass: after a bulge, stretch, or squash
deforms the points, this mover pulls them back toward the rest bound
volume so bellies don't gain girth they shouldn't. It reacts to whatever
ran before it in the chain — it has no driver of its own.""",
        "how_it_works": """The mover compares the incoming (already deformed) points against
the rest bound volume and revises them toward it, mixed through the
common envelope. Nest it outside the deformer it corrects (deepest runs
first) so the correction sees the full deformation.""",
        "wiring": [
            ("`rigExec:moves`", "Exact points property to correct.", "yes"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """One cage bulges two slabs side by side: the grey slab shows the raw
lattice bulge while the orange slab runs the same bulge through the
corrector, so the pair shows exactly what the correction takes away.""",
        "tips": [
            "Partial envelopes (0.3–0.6) usually look more organic than full "
            "correction.",
            "Order matters: the corrector must run after the deformer it "
            "tames — nest the deformer inside it.",
        ],
        "see_also": [
            ("lattice_mover", "Lattice Mover"),
            ("smooth_mover", "Smooth Mover"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "blend_input": {
        "title": "Blend Input",
        "schema": "RigExecBlendInput",
        "summary": "One weighted channel of sculpted targets inside a blendshape pass.",
        "description": """A single channel — a smile, a brow raise, a phoneme. It carries one
animated `inputs:weight` and a set of target samples, applied in activation
order; the blendshape mover sums every bound channel into the final delta. Channels
are independent, so weights layer without interfering.""",
        "how_it_works": """The channel evaluates its samples against the weight: below the
first activation the delta fades in, between samples it interpolates,
past the last it holds: the weight is clamped to [0, last activation]. A NaN or
infinite weight contributes zero for this channel; other channels still apply.
The result is one delta array the mover adds to its sum.""",
        "wiring": [
            ("`rigExec:samples`", "Target samples for this channel, applied in "
             "activation order whatever the list order.", "yes"),
            ("(bound by)", "A blendshape mover's `rigExec:blendInputs` sums this channel.", "-"),
        ],
        "example": """One channel, one target: the Smirk weight sweeps 0 → 1 → 0 and the
card's right column slides sideways with it — the smallest possible
blend channel.""",
        "tips": [
            "One input per facial action keeps weights directable; combine "
            "them in the mover, not in the sculpts.",
            "Nest samples under their input so the channel reads as one unit "
            "in the graph.",
        ],
        "see_also": [
            ("blendshape_mover", "Blendshape Mover"),
            ("blend_sample", "Blend Sample"),
            ("float_math_mover", "Float Math Mover"),
        ],
    },
    "blend_sample": {
        "title": "Blend Sample",
        "schema": "RigExecBlendSample",
        "summary": "One sculpted target at a fixed channel activation.",
        "description": """A single pose on a channel's travel: full targets at activation 1,
in-betweens anywhere between. In-betweens shape the path — corners that
widen before they lift, lids that lag then catch up — instead of the
straight line one target would give.""",
        "how_it_works": """Each sample names its sculpt through `rigExec:targetPoints`, or as
sparse offsets on a UsdSkelBlendShape through `rigExec:blendShape`, and its
position on the channel through `rigExec:activation`. The channel
interpolates between neighboring samples by weight, so a 0.5 sample is
the pose the channel passes through halfway up.""",
        "wiring": [
            ("`rigExec:targetPoints`", "Native points prim or exact points property "
             "holding the sculpt.", "one of these two"),
            ("`rigExec:blendShape`", "A UsdSkelBlendShape holding the sculpt as sparse "
             "offsets; authoring both is a compile error.", "one of these two"),
            ("(listed by)", "The parent blend input's `rigExec:samples`.", "-"),
        ],
        "example": """One channel with two samples: at activation 0.5 the card shifts
right, at 1.0 it sits right and up, so sweeping the weight draws a
curved path instead of a straight slide.""",
        "tips": [
            "Activations need not be uniform: cluster in-betweens where the "
            "path curves hardest.",
            "Keep every target's point count identical to the moved mesh — "
            "topology must match exactly.",
        ],
        "see_also": [
            ("blend_input", "Blend Input"),
            ("blendshape_mover", "Blendshape Mover"),
            ("static_weight", "Static Weight"),
        ],
    },
    "pose_interpolator": {
        "title": "Pose Interpolator",
        "schema": "RigExecPoseInterpolator",
        "summary": "Turns a driver's rotation into one float per authored pose.",
        "description": """A pose interpolator is pose-space deformation's measuring device: one
driver joint in, one weight per authored `RigExecPose` child out. Each pose
records where the driver stands — a quaternion measured in the driver's own
parent frame, relative to the driver's rest — plus how wide its influence
reaches, and the interpolator publishes each pose's share of wherever the
driver is now. It writes no transform and no points, so it is not a mover
and carries no `rigExec:moves`; what makes it useful is that a
`RigExecBlendInput` connects its `inputs:weight` to a pose's
`outputs:weight`, so a corrective shape can be retargeted or layered without
touching the interpolator that fires it.""",
        "how_it_works": """The maths is a radial basis function (`libs/rigExecMath/rbf.h`). Compile
reads the driver, the kernel, the channel switches and every enabled pose's rotation,
type and radius, and inverts the kernel matrix once — it is a pure function
of the authored poses, so nothing on the prim stores it. Evaluation is one
operation of the shared graph that reads the last version of its driver's
frame and of its nearest joint or control ancestor's, so dependencies place
it after every operation that writes them and before the blend channels
that read its weights (`libs/rigExec/internal/bakedPose.cpp:2627-2635`): it takes
the driver's final and rest frames, forms
`delta = restLocal⁻¹ · (parent⁻¹ · world)`
(`libs/rigExecMath/poseArithmeticKernel.h:305-307`), runs one kernel row
through the inverted matrix, and publishes a `float` on each pose's
`outputs:weight` into both the resolved-input table a consumer reads
through and the rig pose's moved-property map (`bakedPose.cpp:5913-5916`).
A driver with no usable final frame is diagnosed and the interpolator
publishes zeros rather than quietly measuring a rest
(`bakedPose.cpp:5655-5660`).""",
        "wiring": [
            # poseSceneTranslation.cpp:292-295 -- the pose solver needs exactly one
            # frame driver unless numeric drivers replace it; a RigLogic solve
            # takes frame drivers or numeric drivers, not both.
            ("`rigExec:driver`", "One `RigExecJoint` or `RigExecControl` whose "
             "local rotation every pose is measured against; a RigLogic solve "
             "takes several. Omit it when `rigExec:driverAttributes` names "
             "numeric drivers instead.", "unless numeric drivers"),
            # poseSceneTranslation.cpp:387 -- "has no pose children" is a compile
            # error; poseSceneTranslation.cpp:344-346 -- any other active child type
            # is an error too
            ("`RigExecPose` children", "One prim per pose, directly under the "
             "interpolator; any other child type is a compile error.", "yes"),
            # poseSceneTranslation.cpp:347-349 -- an authored connection ON
            # outputs:weight is an error; the consumer side connects INTO it
            # (testRigExecPoseInterpolator.cpp:179-187) and nothing requires that
            # a consumer exist
            ("`<pose>.outputs:weight`", "Read by a consumer — a "
             "`RigExecBlendInput`'s `inputs:weight` connects to it. The pose's own "
             "`outputs:weight` must carry no authored connection.", "-"),
            # schema.usda RigExecPose.rigExec:poseControls -- "nothing in evaluation
            # reads it, and a pose with none is still a valid pose"
            ("`rigExec:poseControls`", "Authoring provenance on each pose: the "
             "control properties that put the rig into it. Never read at "
             "evaluation.", "no"),
        ],
        "param_groups": [
            ("Pose", "RigExecPose"),
        ],
        "example": """An Elbow control closes a skinned 30-quad strip to 40 degrees, holds
there, closes to 80, holds again and opens; two matrix movers skin the strip
to the Upper and Fore joints. The interpolator watches the **Fore joint** —
not the Elbow control the animator keys — and carries three poses, `neutral`
at identity, `half` at 40 degrees and `bent` at 80, each 0.7 radians wide,
which is the spacing between them. Watch the three floats trade: at rest
`neutral` reads 1.000 and `half` and `bent` 0.000; at frame 1004, halfway to
the first hold, they split 0.529 / 0.601 / 0.000; on the first hold `half` reads 1.000 alone; on
the second `bent` reads 1.000 and the others 0.000. Only `bent.outputs:weight`
is connected to the blend channel, so the corrective swells on the outside of
the elbow exactly when that one float does — nothing at the `half` hold, full
at the `bent` hold.

RigLogic's solvers have a stage of their own,
[pose_interpolator_riglogic.usda](../examples/pose_interpolator_riglogic.usda).
A shoulder swings a skinned arm up, forward and down while the elbow folds,
and three interpolators read the same motion: `ShoulderSwing` (additive, swing
distance, cubic kernel), `ArmFold` (interpolative, quaternion distance over
two drivers, with a half-scale pose and a weight threshold) and `ControlKeys`
(additive and euclidean over the controls' own avars, with an automatic
radius). Each pose weight lifts one bar of a meter, so the three solves can be
compared at a glance; open it with
`bin\launch_usdview.bat docs\examples\pose_interpolator_riglogic.usda`.""",
        "tips": [
            "Author a non-zero `rigExec:rotationRadius` on every pose, roughly the "
            "angle between neighbouring poses. A per-pose zero is used literally "
            "rather than fitted (`rbf.cpp:969-978`, `rbf.cpp:399-405`), and an "
            "interpolator whose radii are all zero reads 1 only when the driver "
            "stands exactly on a pose and 0 everywhere else.",
            "Drive from a joint whose parent already carries the motion you do not "
            "want measured: the interpolator measures the driver's rotation "
            "relative to its rest in its nearest joint or control ancestor's "
            "frame, so the "
            "parent subtracts its own share back out. Measuring against anything "
            "other than the immediate namespace parent is reported as a warning.",
            "`rigExec:enableTranslation` also measures the driver's translation "
            "from rest, in its own rest frame, against each pose's "
            "`rigExec:translation` and `rigExec:translationRadius` "
            "(`poseArithmeticKernel.h:337-343`). Disabling a whole interpolator "
            "publishes zeros, while disabling one pose drops it out of the solve "
            "entirely so the other poses' weights change.",
            "A radius wider than the pose spacing makes the Gaussian rows overlap "
            "enough that the inverse pushes a far pose negative between two near "
            "ones. `rigExec:allowNegativeWeights = 0` clamps that lobe; leave it on "
            "only when a consumer wants the extrapolation.",
            "`rigExec:solver` `additive` or `interpolative` switches to Epic Games "
            "RigLogic's radial-basis solvers: several frame drivers (one "
            "quaternion each, with `rigExec:rotations` on each pose), the "
            "euclidean, quaternion, swing and twist distances, RigLogic's five "
            "weight functions, its normalize methods, an automatic radius, a "
            "weight threshold and a per-pose `rigExec:scale`. The default "
            "`pose` solver is unchanged. In a RigLogic solve `gaussian` is "
            "RigLogic's exp(-d/r^2), whose shape depends on the radius's units. "
            "[RigLogic behaviours](../concepts/riglogic.md) covers the solvers, "
            "their example and their provenance (OpenRigLogic, MIT; see "
            "[algorithm references](../references.md)).",
            "An interpolative RigLogic solve inverts the pose-to-pose kernel "
            "matrix, so two poses at the same place under the distance method "
            "(a pure twist about the twist axis has the neutral's swing) make it "
            "singular; compile warns.",
        ],
        "see_also": [
            ("blend_input", "Blend Input"),
            ("blendshape_mover", "Blend Shape Mover"),
            ("joint", "Joint"),
        ],
    },
    "pose": {
        "title": "Pose",
        "schema": "RigExecPose",
        "example_key": "pose_interpolator",
        "summary": "One place the driver can be, and the float it publishes when the driver gets there.",
        "description": """A pose is a single authored sample of its interpolator's pose space:
where the driver stands, how wide that pose's influence reaches, and the
`outputs:weight` a blend channel connects to. Its weight is 1 when the
driver stands exactly on the pose and, after the interpolator's
normalization, a share of the total elsewhere — negative where the solve
says lean *away* from this pose. Poses are prims parented under their
interpolator rather than parallel arrays on it, so a layer can retune one
pose's radius, or switch it off, without restating the other seven.""",
        "how_it_works": """Six of the pose's attributes are read at compile time, when the
interpolator builds and inverts its RBF matrix once: `rigExec:rotation`
(the driver's local rotation relative to its own rest, in the driver's
parent frame), `rigExec:translation`, `rigExec:poseType`, the two radii,
and `inputs:enabled` all feed that solve; a RigLogic solve also reads
`rigExec:rotations` and `rigExec:scale`. Those eight are the
pose's share of the compiled rig signature, so editing any of them recompiles the
interpolator. The other three — `rigExec:falloff`,
`rigExec:poseControls` and `rigExec:poseControlValues` — are provenance
that evaluation never reads, and the translation pair is dropped unless
the interpolator sets `rigExec:enableTranslation` or names numeric drivers.
Evaluation is the interpolator's operation in the shared graph: it reads
the final version of its driver's frame, every constraint included, and
the geometry chains that consume the weights read its outputs, so
dependencies place it between them. There the
interpolator measures its driver's final local rotation against every
pose and publishes one float per pose into both the resolved-input map a
consumer reads through and the rig pose's `movedProperties` map. The metric is
the pose's own: a `swing` or `twist` pose is judged on that half of the
driver's rotation, split about the interpolator's `rigExec:twistAxis`,
while a `whole` pose is judged on the entire rotation.""",
        "wiring": [
            # Poses are reached ONLY as children of an interpolator
            # (rigEvaluatorDependencies.cpp:189-196 discovers interpolators;
            # poseSceneTranslation.cpp:344-345 walks their children), any active
            # non-RigExecPose child is a compile error
            # (poseSceneTranslation.cpp:346), and an interpolator with no pose
            # children is a compile error (poseSceneTranslation.cpp:387).
            ("(child of)", "The `RigExecPoseInterpolator` that solves it. A pose "
             "anywhere else is never read, and a non-`RigExecPose` child of an "
             "interpolator is a compile error.", "yes"),
            # Authored by rigBuilder.cpp:1796-1817 (and the 2D bust example
            # builders); grepping libs/ for poseControls / poseControlValues
            # finds no reader at all, and the
            # schema says so outright (schema.usda rigExec:poseControls).
            ("`rigExec:poseControls`", "The exact control *properties* that put "
             "the rig into this pose, parallel to `rigExec:poseControlValues`. "
             "Authoring data for a shape editor; nothing in evaluation reads it.",
             "no"),
            # Published by the interpolator (bakedPose.cpp:5673-5679, 5913-5916);
            # an authored connection ON it is refused at compile
            # (poseSceneTranslation.cpp:347-349).
            ("`outputs:weight`", "Written by the interpolator every evaluation; a "
             "`RigExecBlendInput`'s `inputs:weight` connects *to* it. An authored "
             "connection on it is a compile error.", "-"),
        ],
        "param_groups": [
            ("Interpolator settings", "RigExecPoseInterpolator"),
        ],
        "example": """The `ElbowSwing` interpolator carries three poses — `neutral` at
identity, `half` at 40 degrees and `bent` at 80, both about Z — and the
bent pose's `outputs:weight` is the only thing wired into the corrective
blend channel. Measured on the stage, the bent pose publishes 0.000 with
the arm straight and through the 40-degree hold, 0.529 at frame 1012
halfway to the second hold, and 1.000 from frame 1015, when the elbow
reaches the pose exactly.""",
        "tips": [
            "Author a non-zero `rigExec:rotationRadius` by hand. The evaluator "
            "hands the per-pose radii straight to the solver, and a width of "
            "zero makes every non-zero distance infinite, so the pose's kernel "
            "is dead: on a two-pose test rig the zero-radius pose published "
            "0.000 at every frame, including the one where the driver reached "
            "it.",
            "`inputs:enabled = false` drops the pose out of the solve entirely "
            "rather than solving it and silencing the result — the remaining "
            "poses re-solve as if it had never been authored — and the disabled "
            "pose publishes a hard zero whatever else the interpolator does.",
            "`rigExec:poseType` defaults to `swing`, which measures the driver's "
            "rotation with its twist about `rigExec:twistAxis` removed. Use "
            "`whole` when one pose should account for the entire rotation. A "
            "swing pose captured from a driver that only twists measures as "
            "identical to neutral, and an interpolator whose poses are all "
            "coincident under its enabled channels is reported degenerate and "
            "pegs every weight at 1/n.",
            "Under a RigLogic solve (`rigExec:solver` additive or interpolative) "
            "the pose's radii, type and translation radius are not read. With "
            "several frame drivers it authors one rotation per driver in "
            "`rigExec:rotations`; with numeric drivers its `rigExec:translation` "
            "holds their values; `rigExec:scale` multiplies its weight. See "
            "[RigLogic behaviours](../concepts/riglogic.md).",
        ],
        "see_also": [
            ("pose_interpolator", "Pose Interpolator"),
            ("blend_input", "Blend Input"),
            ("blendshape_mover", "Blend Shape Mover"),
        ],
    },
    "static_weight": {
        "title": "Static Weight",
        "schema": "RigExecStaticWeight",
        "summary": "A painted, time-invariant weight field over moved points.",
        "description": """The paint layer of rigging: one scalar per moved point, authored once
and held for the shot. Constant representation broadcasts a single value
to a whole target; dense lists every element; sparse lists painted
indices over a default. Bound through a mover's `rigExec:weightObject`,
it scales that mover's effect per point.""",
        "how_it_works": """The field resolves inside the mover walk, in the pass that assembles
the revision consuming it: every target element gets an explicit value
(or the sparse default), and that array is published as the mover's
envelope in place of `inputs:defaultWeight` for that application. The
fields are time-invariant by contract — time samples or connections on
`rigExec:values`, `rigExec:indices`, `rigExec:defaultWeight`,
`rigExec:representation`, or `rigExec:rangePolicy` make compile set aside
the mover that binds the field — and `strict` rejects a value outside
[0, 1] where `clamp` bounds it.""",
        "wiring": [
            # rigEvaluatorValidation.cpp:336 "must have exactly one target"; :344
            # also requires it to resolve to the binding mover's own target.
            ("`rigExec:weightTarget`", "Exact points property this field covers; "
             "must match the target of the mover that binds it.", "yes"),
            ("(bound by)", "A mover's `rigExec:weightObject` applies this field.",
             "-"),
        ],
        "param_groups": [
            ("Weight field", "RigExecWeightObject"),
        ],
        "example": """One joint yaws 0 → −32 → 0 degrees while a dense field over a
24 × 4 strip holds the root columns at 0 and ramps to 1 at the tip, so
the bend grows along the strip and the root never leaves its rest
position — paint, not animation, shaping the deformation. The sweep
stays in the ground plane, so the strip keeps its face to the camera and
the ramp reads the same at the extreme as it does at rest. The docs
renderer tints the strip by the field the mover actually consumed, grey
at weight 0 and red at weight 1, so the fixed ramp is visible while the
pose swings through it.""",
        "tips": [
            "Dense suits small ordered targets; sparse suits hero meshes "
            "where most verts sit at the default.",
            # rigEvaluatorValidation.cpp:202-211 refuses both at compile, which
            # sets the binding mover aside; libs/rigExecScene/weightProgram.cpp
            # :158-159 repeats them when the field is built.
            "A dense field must author exactly one value per target element and "
            "leave `rigExec:defaultWeight` at 0 — the canonical encoding — or "
            "compile sets aside the mover that binds it rather than padding.",
            "A constant field of 1.0 is the rigid-attachment idiom: full "
            "follow, no paint.",
        ],
        "see_also": [
            ("dynamic_weight", "Dynamic Weight"),
            ("matrix_mover", "Matrix Mover"),
            ("blendshape_mover", "Blendshape Mover"),
        ],
    },
    "dynamic_weight": {
        "title": "Dynamic Weight",
        "schema": "RigExecDynamicWeight",
        "summary": "The joint is frozen; only the painted field is animated.",
        "description": """Paint that moves: a dynamic weight takes a static base field and
reshapes it every frame from an animated driver — a muscle that engages
with effort, a corrective that fades with a pose, a knee influence that
breathes with the stride. Same target contract as the field it wraps: it
declares the same `rigExec:weightTarget` and is bound in the mover's
place of the field it modulates.""",
        "how_it_works": """The compiler binds the mover's `rigExec:weightObject` to one
`computeWeightPacket` for the whole compiled rig, and every generation
re-evaluates that packet from `inputs:driver`, `inputs:scale`, and
`inputs:bias` as ordinary dynamic inputs before the mover walk reads it
at the consuming revision. The base field resolves first — the
`rigExec:baseWeight` relationship pulls that object's own packet —
then each element becomes `(b × inputs:driver) × inputs:scale +
inputs:bias` — `inputs:scale` and `inputs:bias` apply *after* the driver
is combined in, not to the driver — and `rigExec:rangePolicy` either
rejects a result outside [0, 1] (`strict`) or clamps it (`clamp`). The
resolved envelope is handed to the mover and, when the influence overlay
is armed, published as the field a rigger is shown; nothing is written
back to the stage.""",
        "wiring": [
            # rigEvaluatorValidation.cpp:256 rejects more than one target; :261
            # makes the relationship mandatory for every non-constant
            # representation ("a DynamicWeight without a base must be
            # constant"), libs/rigExecOracle/weightReference.cpp:431/:439 repeat
            # both in the CPU oracle, and weightPackets.cpp:190-194 is the same
            # rule in the packet kernel the baked path runs
            # (bakedWeights.cpp:286 through
            # libs/rigExecScene/weightProgram.cpp:220).
            ("`rigExec:baseWeight`", "Weight field this one modulates; required "
             "unless the representation is `constant`, and at most one target.",
             "yes"),
            # rigEvaluatorValidation.cpp:336 "must have exactly one target"; :344
            # also requires it to resolve to the binding mover's own target.
            ("`rigExec:weightTarget`", "Exact points property this field covers; "
             "must match the target of the mover that binds it.", "yes"),
            ("(bound by)", "A mover's `rigExec:weightObject` applies this field.",
             "-"),
        ],
        "param_groups": [
            ("Weight field", "RigExecWeightObject"),
        ],
        "example": """A 24 × 6 strip is skinned to one joint that holds a fixed 35-degree
bend, and the only animation in the file is `inputs:driver` sweeping
0.15 → 1 → 0.15. The base paint is a straight ramp from 0 at the
one-sixth mark to 1 at the tip, and with `inputs:scale = 1` the driver
simply scales that whole field at once: every painted point follows the
same fraction of the bend at every moment, so the grey-to-red ramp
brightens and dims — and the strip curls further and relaxes — while the
control and the joint never move. The docs renderer tints the strip by
the field the mover actually consumed — grey at weight 0, red at
weight 1 — so the ramp and the curl that follows it are the same
event.""",
        "tips": [
            "`rangePolicy: clamp` is what lets `inputs:scale` overdrive the "
            "paint: a result outside [0, 1] is clamped instead of invalidating "
            "the field and passing the mover's points through, so a driver can "
            "push part of a painted ramp to fully followed while the rest of it "
            "still fades.",
            "The influence overlay paints the field a mover consumed, so point "
            "it at the dynamic weight, not the base it wraps: an unbound base "
            "has no resolved field of its own to show.",
            # rigEvaluatorValidation.cpp:240-250 validates at most one float
            # connection per input (:49-52, "scalar input must have at most one
            # connection"); and _CompilePropertyChains
            # (rigEvaluatorProperties.cpp) binds each connected input to the
            # chain it reads at its declared read phase, so a
            # RigExecFloatMathMover can move `.inputs:driver` the same way
            # float_math_mover.usda moves a blend input's `.inputs:weight`.
            "Drive the driver from another channel (a float math mover or a "
            "connection) to tie corrective strength to posing; each of driver, "
            "scale, and bias takes at most one float connection. A connection "
            "to a channel that float math movers revise reads its authored "
            "base unless the input declares `rigExecReadPhase = \"final\"`.",
        ],
        "see_also": [
            ("static_weight", "Static Weight"),
            ("matrix_mover", "Matrix Mover"),
            ("float_math_mover", "Float Math Mover"),
        ],
    },
    "sphere_weight": {
        "title": "Sphere Weight",
        "schema": "RigExecSphereWeight",
        "summary": "A ball of influence: radial falloff generated from a placed volume.",
        "description": """The weight nobody paints. A sphere weight is a placed volume that
*generates* a scalar field instead of storing one: every point of the
target gets the weight its distance from the volume's origin earns,
ramped between `inputs:falloffMin` (fully on) and `inputs:falloffMax`
(fully off). Because it is a `RigExecXformable`, it is one selectable,
framable prim positioned by the same avars as a control or joint — so a
sphere authored inside a joint rides that joint with nothing wired, and
the region a mover grabs can be animated by moving the ball. Per-axis
`inputs:scaleX/Y/Z` turn the iso-surfaces into ellipsoids.
`inputs:scaleXPos/YPos/ZPos` and `inputs:scaleXNeg/YNeg/ZNeg` multiply
the matching shared axis scale independently on each local half-axis.
All six default to 1, preserving existing shapes; values must be finite
and positive. The center stays fixed as either side grows or shrinks.""",
        "how_it_works": """The prim publishes a weight packet that the bound mover consumes as
its envelope during the geometry (point-chain) phase. Each evaluation it
takes its own posed frame from `computePointFrame`, strips scale and
shear so the field matches the rigid guide that is drawn, divides local
coordinates by `inputs:scaleX/Y/Z` and the matching positive or negative
local-axis multiplier, then measures `d = |(px/sx, py/sy, pz/sz)|`
using those effective divisors for every element of
`rigExec:weightTarget` — or of `rigExec:sampleSource`, when authored,
which changes *what is measured* without changing what is weighted.
`d` is normalized across the falloff band, exchanged end-for-end by
`inputs:invert`, remapped through the falloff lookup table, multiplied by
`inputs:strength`, and bounded by `rigExec:rangePolicy` (`clamp` by
default, so scrubbing strength saturates instead of invalidating the
rig). The `rigExecReadPhase` metadata on `rigExec:weightTarget` chooses
the points measured: `base` (the default) uses the STATIC authored base
points, so a point keeps the weight its bind pose earned and a mover's
own output cannot feed back into its own weights; `preceding` re-measures
the points as they stand at that position in the mover stack. The band, invert and strength
are live per-frame inputs; `rigExec:falloffProfile` and `rigExec:falloffCurve` are
structural and are baked to one lookup table per compiled rig.""",
        "wiring": [
            # Exactly one target: libs/rigExec/internal/rigEvaluatorValidation.cpp:336; and
            # it must be the same property the bound mover moves: :344.
            ("`rigExec:weightTarget`", "Exact points property this generated field "
             "covers; must be the same target the bound mover moves.", "yes"),
            # Optional: an empty sampleSource simply falls back to the weightTarget
            # points (libs/rigExec/internal/weightPackets.cpp:366,
            # libs/rigExecOracle/weightReference.cpp:224-227), and only its
            # cardinality is checked when it is authored (weightPackets.cpp:364).
            ("`rigExec:sampleSource`", "Static points to measure against instead of "
             "the target — typically an unposed reference copy. The weighted "
             "domain stays the target.", "no"),
            # No relationship places the volume: the packet reads the prim's own
            # posed point frame, so an unwired
            # volume follows its namespace-parent xformable (schema.usda:330).
            ("(placement)", "No wiring: the volume is posed by its own `rest:space` "
             "and avars, or follows its namespace-parent xformable when unwired.", "-"),
            # The packet is only ever consumed through a mover's weightObject;
            # nothing requires a volume weight to be bound at all.
            ("(bound by)", "A mover's `rigExec:weightObject` applies this field.", "-"),
        ],
        "param_groups": [
            ("Volume weight", "RigExecVolumeWeight"),
            ("Transform provider", "RigExecXformable"),
        ],
        "example": """A 24 x 14 quad plank is lifted by one matrix mover whose joint holds a
static one-unit rise — no animation on the deformation at all. The only
spline in the file slides the Probe control along the plank, and the
sphere authored inside the probe joint rides it, so the region the mover
grabs travels and a bump walks back and forth. The plank is wider than
the ball and the travel stops short of both ends, so the field never
runs off an edge: it stays a complete red disc ringed by grey. In the
legacy wire draw, the max-weight interior is geometry at 50% opacity
with dotted great-circle rings on it, and the exterior falloff is the
same dotted wire — the translucent ball is `inputs:falloffMin` 0.6,
where the field is fully on and the plank is lifted the whole unit,
and the outer dotted sphere is `inputs:falloffMax` 1.6, where it is
fully off; `linear` between them so the ramp reads as an even slope
rather than a plateau with an edge.""",
        "tips": [
            "Author the volume *inside* the joint or control it should follow: an "
            "unwired xformable takes its namespace parent's posed space, so a ball "
            "of influence needs no constraint and no wiring.",
            "Size the ball with `inputs:falloffMin`/`inputs:falloffMax` and "
            "`inputs:scaleX/Y/Z`, never with a scale in the transform — the "
            "placement has its scale and shear removed before the field is "
            "built, so a scale inherited from the volume's parent changes "
            "neither the field nor the drawn guide and simply does nothing. A "
            "non-positive or non-finite axis scale invalidates the packet "
            "outright.",
            "`falloffMax` *below* `falloffMin` flips the ramp with no special case — "
            "that is the hole-instead-of-ball idiom. The two exactly equal is the "
            "one degenerate case and means a hard step at that radius.",
        ],
        "see_also": [
            ("static_weight", "Static Weight"),
            ("dynamic_weight", "Dynamic Weight"),
            ("skin_mover", "Skin Mover"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "plane_weight": {
        "title": "Plane Weight",
        "schema": "RigExecPlaneWeight",
        "summary": "A half-space gradient: everything past the placed plane is weighted in.",
        "description": """A generated weight field whose distance is the **signed** local
coordinate along `rigExec:planeAxis`, so a band straddling zero authors a
gradient *across* the plane rather than a band mirrored on both sides of
it — "everything above this height", "everything past this line". The
plane is a `RigExecXformable`, so it is placed by the same avars a control
is and can be driven by one, and the drawn guide is two rectangles, one at
`inputs:falloffMin` and one at `inputs:falloffMax`. It is infinite by
default; `rigExec:planeBounds = "bounded"` clips the field to the
`inputs:extentU` x `inputs:extentV` rectangle, which is the difference
between a half-space and a patch.""",
        "how_it_works": """The packet is built in the geometry (point-chain) phase, as the
envelope of whichever mover binds it through `rigExec:weightObject`: the
volume's posed frame comes in as its `computePointFrame`, gets its scale
and shear removed so the field matches the rigid guide, and is inverted to
carry each sampled point into plane-local space. The weight is then the
shared remap of the signed axis coordinate `d` —
`u = clamp01((d - falloffMin) / (falloffMax - falloffMin))`, lerped by
`inputs:invert`, run through the baked `rigExec:falloffProfile` table as
`1 - u`, and scaled by `inputs:strength` — so the field is fully ON at
`falloffMin` and fully OFF at `falloffMax`. With `bounded`, a point outside
the in-plane rectangle gets exactly zero instead, with no edge ramp. Which
points are measured is the `rigExecReadPhase` metadata on
`rigExec:weightTarget`: `base` (the default) measures the authored base
points, `preceding` the points as they stand at that mover's position in
the stack.""",
        "wiring": [
            # rigEvaluatorValidation.cpp:336 ("rigExec:weightTarget must have
            # exactly one target") and :344 (must equal the bound mover's target).
            ("`rigExec:weightTarget`", "Exact points property this field covers; "
             "must match the target of the mover that binds it.", "yes"),
            # Nothing to author: computePointFrame is a required input of the
            # weight packet, but every RigExecXformable publishes one, and the
            # baked program places every volume weight as a pose provider
            # (bakedWeights.cpp:159-161 refuses one that is not), so an unplaced
            # volume still has a posed frame.
            # libs/rigExecOracle/weightReference.cpp:193-196 is the CPU oracle's
            # "no resolved placement for this volume weight".
            ("(placement)", "No wiring: the volume's own posed frame, from its "
             "avars (optionally connected to a control's, as in the example) or "
             "from an xformable namespace parent it rides.", "-"),
            # libs/rigExecOracle/weightReference.cpp:224-227 - sampleSource is
            # tried first and falls back to weightTarget (weightPackets.cpp:366
            # in the packet kernel), so authoring it is optional.
            ("`rigExec:sampleSource`", "Optional static points to measure against "
             "instead of the weighted domain; ignored when `rigExec:weightTarget` "
             "reads `preceding`.", "no"),
            # rigEvaluatorValidation.cpp:826 - the mover's weightObject binding is what
            # runs _ValidateWeightObjectDomain, so an unbound volume weight is
            # never validated or compiled at all.
            ("(bound by)", "A mover's `rigExec:weightObject` applies this field.",
             "-"),
        ],
        "param_groups": [
            ("Volume weight", "RigExecVolumeWeight"),
            ("Transform provider", "RigExecXformable"),
        ],
        "example": """A 13-column, 5-row strip is moved by one matrix mover reading a
joint at its root, and the
Bend control holds a constant 28 degrees for the whole shot — the only
animation in the file is the PlaneSlide control's `avars:tx`, which the
plane weight's own `avars:tx` is connected to. `rigExec:planeAxis = "x"`
with `falloffMin = 1.5` / `falloffMax = -1.5` hands the joint everything
past the plane, so sliding the handle from x = 3.0 out to 5.4 and back
walks the fold along the strip while the hinge angle never changes. The
two drawn rectangles are the ends of that band: the one at `falloffMin`,
1.5 units *past* the handle, is the fully-ON iso-surface, the one at
`falloffMax`, 1.5 units *before* it, is fully OFF — grey on the strip is
w = 0, red is w = 1, and the ramp between them is the fold.""",
        "tips": [
            "The band and the extents are different directions: "
            "`inputs:falloffMin`/`falloffMax` are distances ALONG "
            "`rigExec:planeAxis`, `inputs:extentU`/`extentV` are half-sizes "
            "ACROSS it (U = axis+1, V = axis+2, so Z and X for the default `y`). "
            "Scrubbing the band slides the two drawn rectangles apart without "
            "resizing them; only the extents resize them.",
            "`bounded` is hard — a point one epsilon outside the rectangle gets "
            "zero, not a ramped-down weight. Soften the border by multiplying the "
            "bounded plane with a sphere in a RigExecCombineWeight; the edge then "
            "inherits that volume's falloff.",
            "`rigExec:planeAxis` and `rigExec:planeBounds` are structural — they "
            "select which field function runs and are hashed into the binding "
            "compiled rig — while `inputs:extentU`/`extentV` are ordinary per-frame "
            "floats you can animate without recompiling.",
        ],
        "see_also": [
            ("sphere_weight", "Sphere Weight"),
            ("combine_weight", "Combine Weight"),
            ("matrix_mover", "Matrix Mover"),
        ],
    },
    "curve_weight": {
        "title": "Curve Weight",
        "schema": "RigExecCurveWeight",
        "summary": "A tube of influence around a curve's control polygon.",
        "description": """A placed volume that generates its field from distance to a curve
instead of storing one: everything within `inputs:falloffMin` of the
curve is fully weighted, everything past `inputs:falloffMax` is not, and
the band between them ramps. The curve is ordinary scene geometry named
through `rigExec:curve` — a weight object never grows its own points —
so a spline an artist already has becomes the shape of an influence.
Distance is measured to the **polyline through the control points**, not
to the evaluated basis, so the field never reaches anywhere the drawn
guide does not.""",
        "how_it_works": """Compile registers the volume's placement tap (`computePointFrame`,
not `computeMatrix`, so an unanimated volume still lands where it is
placed) and bakes the falloff into a lookup table; the structural digest
hashes `rigExec:curve` together with the *type* its target resolves to,
so repairing or retyping the points source re-enters Compile while
merely moving the curve does not. Then, each frame, `computeWeightPacket`
reads the curve's points and the weighted domain's points in the same
space, carries both into rigid volume-local space, divides by
`inputs:scaleX/Y/Z`, and remaps the nearest-segment distance through the
baked profile plus `inputs:invert` and `inputs:strength`. The result is a
dense float per target element, published as the envelope of whichever
mover binds it through `rigExec:weightObject` — a matrix mover then
applies `p' = q + w (T q - q)`.""",
        "wiring": [
            # rigEvaluatorCompile.cpp:1387-1411 - exactly one target, and it must
            # resolve to a point3f[] attribute, or compile fails
            # (rigEvaluatorCompile.cpp:3482-3483).
            ("`rigExec:curve`", "Exactly one native points source — a BasisCurves prim "
             "or an exact `point3f[]` property — whose control polygon the distance "
             "is measured to.", "yes"),
            # rigEvaluatorValidation.cpp:336-349 - "rigExec:weightTarget must have
            # exactly one target", and it must equal the bound mover's target, or
            # compile sets that mover aside; weightPackets.cpp:363 - empty target
            # points invalidates the packet.
            ("`rigExec:weightTarget`", "Exact points property this field covers.", "yes"),
            # rigEvaluatorCompile.cpp:1385 - requireTargets(..., 1, "at most one
            # points source"); weightPackets.cpp:364 - must match the target's
            # cardinality.
            ("`rigExec:sampleSource`", "Optional unposed points to measure *instead of* "
             "the target, at the same element count; the weighted domain stays the "
             "target.", "no"),
            # schema.usda:82-91 (RigExecMoverAPI) - optional, at most one target.
            ("(bound by)", "A mover's `rigExec:weightObject` applies this field.", "-"),
        ],
        "param_groups": [
            ("Falloff band, sampling and guide", "RigExecVolumeWeight"),
            ("Placement", "RigExecXformable"),
        ],
        "example": """A flat 13x13 sheet is weighted by a tube around a shallow
V-shaped curve, and a matrix mover lifts the weighted points 0.8 units.
Nothing in the rig animates — the Lift control holds `avars:ty` for the
whole shot — but the curve's own points sweep across the sheet and back,
so a curved ridge travels with it. What moves is not the transform but
which points the field grabs. Two different things are drawn: the amber
wire tube is the pair of iso-surfaces at `inputs:falloffMin` and
`inputs:falloffMax`, and the red band painted on the sheet is the field
those two distances produce — the tube is the rule, the band is the
result. The curve itself rides at `y = 0.3`, just clear of the sheet, so
the control polygon the distance is measured to stays visible above the
geometry it weights.""",
        "tips": [
            "The field uses the control polygon, not the evaluated basis, so a "
            "cubic curve influences the region around its hull rather than around "
            "the smooth curve you see; add control points where you need the tube "
            "to bend.",
            "`inputs:scaleX/Y/Z` divide the local coordinate before the distance, "
            "turning the tube elliptical — but any axis that is non-positive or "
            "non-finite invalidates the whole packet rather than collapsing the "
            "volume.",
            "Leave `rigExec:weightTarget` at its default `base` read phase and "
            "the tube measures the static bind points, so a point keeps the "
            "weight its rest position earned; `rigExecReadPhase = \"preceding\"` "
            "measures the points as they stand at this mover's place in the "
            "stack, which makes the field order dependent by design.",
        ],
        "see_also": [
            ("sphere_weight", "Sphere Weight"),
            ("matrix_mover", "Matrix Mover"),
            ("static_weight", "Static Weight"),
        ],
    },
    "combine_weight": {
        "title": "Combine Weight",
        "schema": "RigExecCombineWeight",
        "summary": "Folds several weight fields into one under a single mode.",
        "description": """The operator that makes weight objects composable: a painted static
field masked by a sphere volume, two volumes unioned with `max`, a driven
dynamic weight subtracted out. Every input is resolved to a dense field
over the same elements and folded with one `rigExec:combineMode`, so the
result is an ordinary weight object that any mover can bind. One combine
carries one mode; mixed compositions nest combines inside combines rather
than tagging individual targets.""",
        "how_it_works": """The fold runs when the bound mover evaluates, in the geometry
(point-chain) phase, after the pose phase has placed every volumetric input — a volume weight is a
`RigExecXformable`, so the pose walk gives it a provider slot exactly
like a joint's. It resolves each `rigExec:inputWeights` target to a dense
field of the mover's element count (its own `rigExec:weightTarget` is
read only for that count, never for its points), folds them under the
mode — `multiply`, `add`, `subtract`, `max`, `min`, `average`, or
`overlay` — then applies `inputs:invert` and `inputs:strength` as
`w = (w + (1 - 2w) * invert) * strength` and bounds the result under
`rigExec:rangePolicy`. One invalid or differently sized input fails the
whole packet rather than folding a truncated field, and the mover passes
its points through unchanged.""",
        "wiring": [
            # Not enforced: an empty list folds to the mode's identity (0 for
            # add/subtract/max/average/overlay, 1 for multiply/min) and compiles
            # cleanly -- libs/rigExecMath/weightFields.h:252-254 and
            # libs/rigExecMath/weightFields.cpp:310-325. Verified by compiling
            # the example stage with the relationship deleted: it compiles, the
            # pose is valid, and the panel stays flat (max identity 0).
            ("`rigExec:inputWeights`", "Ordered weight objects to fold; every one "
             "must cover the same target as this combine.", "no"),
            # libs/rigExec/internal/rigEvaluatorValidation.cpp:336 (exactly one target) and
            # libs/rigExec/internal/rigEvaluatorValidation.cpp:344 (must equal the mover's
            # target), applied recursively to every input at
            # rigEvaluatorValidation.cpp:351-365. A bare PointBased prim is
            # accepted and canonicalized to .points for a point domain
            # (rigEvaluatorValidation.cpp:341-343).
            ("`rigExec:weightTarget`", "The weighted domain, matching the bound "
             "mover's exact target; read only for its element count.", "yes"),
            # No relationship of its own: the mover names the combine, and the
            # binding is validated from the mover side in
            # libs/rigExec/internal/rigEvaluatorValidation.cpp:739-833.
            ("(bound by)", "A mover's `rigExec:weightObject` applies the folded "
             "field.", "-"),
        ],
        "param_groups": [
            ("Weight field", "RigExecWeightObject"),
        ],
        "example": """Two sphere volumes over one flat 192-quad panel, folded with `max`.
A static joint holds a 1.0-unit lift, so the panel's height is literally
the combined field. The Anchor volume sits still at x = -1.2; the Slider
volume rides an animated control from x = 4.8 — parked clear of the panel,
where it contributes nothing, so the first frame is an honest picture of
the Anchor field alone — in to x = -0.2, holds there, and leaves again.
A second dome arrives, the two stand apart with a flat valley between
them, then merge into one wide ridge. `max` is the union, so neither
volume can ever dim the other; swap it for `min` and only the lens where
both volumes agree is left standing, and `multiply` softens that same
intersection.""",
        "tips": [
            "`multiply`, `add`, `max`, `min`, and `average` are order "
            "independent; `subtract` and `overlay` seed from the first target "
            "and consume the authored order, so reordering the relationship "
            "changes the result for those two alone.",
            "A combine must publish `dense` — it is the schema fallback and the "
            "only value its kernel accepts — but its inputs may be constant, "
            "sparse, dense, or generated; each is resolved to dense before the "
            "fold.",
            "`rigExec:rangePolicy` is inherited unchanged from "
            "`RigExecWeightObject`, so a combine falls back to `strict` -- "
            "unlike the volume weights, which redeclare it as `clamp`. Author "
            "`clamp`, as the example does, or an `add` that overlaps past 1 (or "
            "an overdriven `inputs:strength`) invalidates the packet and the "
            "mover passes its points through with a `MoverFailed` diagnostic.",
        ],
        "see_also": [
            ("sphere_weight", "Sphere Weight"),
            ("static_weight", "Static Weight"),
            ("dynamic_weight", "Dynamic Weight"),
        ],
    },
    "float_math_mover": {
        "title": "Float Math Mover",
        "schema": "RigExecFloatMathMover",
        "summary": "Arithmetic on one scalar channel: add, clamp, remap, blend, curve, quantize, path.",
        "description": """The property domain's calculator: it revises an exact float or double attribute
— a blendshape weight, a blend factor, an envelope — instead of geometry.
The everyday job is unit plumbing. A channel arrives in whatever range the
department upstream authored it in, and `remap` divides it down into the
0 → 1 a weight expects; `clamp`, `add`, `multiply` and `blend` cover the
rest. `remap` deliberately does not bound its result, so a clamp mover
after it is what keeps an overshoot from driving a shape past its target.

Two operations serve walking rigs. `quantize` rounds a distance down to a
stair of step `inputs:value` through `inputs:min`: a gait cycle's start, at
any distance. `path` samples a `UsdGeomBasisCurves` (named by
`rigExec:path`) by arc length at the incoming distance less
`inputs:value`, returning a coordinate, the tangent's heading, or the
curve's end; a local `rigExec:pathOffset` turned by the heading places a
foot's landing beside the path. See
[Paths and walking](../concepts/paths.md).""",
        "how_it_works": """A math mover's inputs live on the mover itself, and the chain's
base is the target attribute's own authored value. The compiled graph
orders the property chain before every operation that reads the revised
attribute, and those operations read the chain's result — which is how a
normalized weight reaches the blendshape mover or solver that reads it
instead of being recomputed inside that kernel. Each revision computes
`r = op(incoming)` and mixes it back through the common envelope
(`incoming + defaultWeight × (r − incoming)`), so zero passes the incoming
value through and one applies the operation outright. Movers sharing one
target revise it in mover-stack order: a reversed namespace walk, each
parent after its children, so the last sibling listed runs first.""",
        "wiring": [
            # movers/moverRegistry.cpp:407 rejects anything but exactly one target
            # ("its parameters are mover-level, so a fan-out would alias them");
            # :419 requires an exact property path, :427-433 type float or double.
            # An authored-but-empty rigExec:moves is not an error -- the mover is
            # inert for that generation and says so (rigEvaluatorValidation.cpp:
            # 473-488) -- so "yes" here means "required for the mover to revise
            # anything".
            ("`rigExec:moves`", "Exact float or double property to revise; exactly one.", "yes"),
            ("`rigExec:path`", "The path operation's curve: one UsdGeomBasisCurves prim holding one linear, bezier, bspline or catmullRom curve, nonperiodic or pinned.", "for path"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A hinged panel curls open from a single blendshape. The incoming
channel ramps straight up and back down, 0 → 4.8 → 0 in its own units, on
the blend input's `inputs:weight`. Two movers sit on that one property:
`Normalize` (remap, min 0 max 4) turns the raw number into a weight, and
`Bound` (clamp, min 0 max 1) catches the overshoot. At the peak the chain
reads **4.80 raw → 1.20 remapped → 1.00 bounded**, and 1.00 is all the
blendshape ever sees.

Watch for the stall. There is no hold anywhere in the animation, yet the
panel stops dead for about half a second near the top: the chip climbs
past 4.00 to 4.80 and back down to 4.00 while the geometry does not move a
pixel. That stall is `Bound` — everything above raw 4.0 remaps past 1.0
and is clamped back to it. The chip shows the raw number going in; the
panel shows what came out. The wire sphere at the origin is the `Hinge`
joint, a landmark on the line the panel curls about: nothing targets it
and it drives nothing, the blendshape does all the work.""",
        "tips": [
            # rigEvaluatorCompile.cpp:2128-2135: "the chain's base is the target
            # attribute's own authored value ... evaluable BEFORE exec runs".
            "Property chains run before the operations that read their "
            "target, so a revised weight reaches solvers and movers in the "
            "same evaluation.",
            # rigEvaluatorInputs.cpp:136-175 (_GetMoverExecutionOrder is
            # _GetPoseStackOrder, which reverses the composed pre-order),
            # confirmed by evaluating the example stage:
            # listing Bound first is what makes Normalize run first.
            "Same-target math movers run in mover-stack order — the reversed "
            "namespace walk — so the LAST sibling listed executes FIRST. "
            "`reorder nameChildren` is how the example puts remap before clamp.",
            # libs/rigExecMath/propertyMathKernel.h:185-188: (base - min) / span,
            # span == 0 -> 0, with no min/max pinning afterwards.
            "`remap` only normalizes: `(v − min) / (max − min)`, with a "
            "zero-width range returning 0 rather than dividing. Chain a `clamp` "
            "after it whenever the incoming channel can overshoot.",
            # rigEvaluatorProperties.cpp, _CompilePropertyChains: the phased
            # connections, published on the reader by
            # RigExecBakedPublishPropertyChains (bakedProperties.cpp).
            "A connection to a property these movers revise reads its base, "
            "the authored value before any of them. Declare "
            "`rigExecReadPhase = \"final\"` on the connected input to read "
            "their result, or a prim path to read it as that prim's movers "
            "left it. The phase is read on every connected attribute under "
            "the rig root, whatever operator it belongs to; see "
            "[Connected inputs](../concepts/how-operators-fire.md#connected-inputs) "
            "and example 16.",
            # bakedProperties.cpp, BindState::Hop: at `final` the revision
            # declares the interpolator's PoseWeight slot, so the graph
            # orders it after the interpolator.
            "A float input connected to a pose interpolator's output (a pose "
            "weight or an animated map's `outputs:value`) reads the output's "
            "authored value when undeclared. Declare `rigExecReadPhase = \"final\"` to read what "
            "the interpolator computed in the same evaluation; the mover then "
            "runs after it, and two interpolators that drive each other's "
            "inputs this way form a cycle, which every evaluator sets aside.",
            # bakedProperties.cpp, Base: a drag on the target is the chain's
            # base, in every evaluator.
            "Dragging the revised property itself edits its base: the movers "
            "revise the dragged value as they would the authored one, so a "
            "channel clamped to [0, 1] and dragged to 1.4 shows 1.0, during "
            "the drag and after it is released.",
            # pathCurveKernel.h: s = incoming - inputs:value, clamped to the
            # curve; heading = atan2(tx, tz) + rigExec:pathHeadingOffset.
            "`path` reads its curve's `points` as an input: a baked program "
            "lists them as a `point3f[]` input of fixed count, so a host can "
            "move the path every frame. `inputs:value` is the distance the "
            "first point stands at; a window of points that slides along a "
            "walk advances it to keep one distance clock. "
            "`rigExec:pathMeasure = \"planar\"` measures ground distance, "
            "so heights in the points' y do not stretch a walk's strides.",
        ],
        "see_also": [
            ("blend_input", "Blend Input"),
            ("blendshape_mover", "Blendshape Mover"),
            ("vec3f_math_mover", "Vec3f Math Mover"),
        ],
    },
    "vec3f_math_mover": {
        "title": "Vec3f Math Mover",
        "schema": "RigExecVec3fMathMover",
        "summary": "Component-wise arithmetic on one vector-valued property.",
        "description": """Float math lifted to three components: add, multiply, clamp, remap,
or blend over an exact vector-valued attribute. The target does not have
to be typed `float3` — every GfVec3f-backed scalar role is accepted
(`float3`, `vector3f`, `point3f`, `normal3f`, `color3f`), because a mover
offsetting a vector and one offsetting a colour are doing the identical
arithmetic. Native transform ops are the natural targets: revising an
Xform's `xformOp:scale` carries its whole subtree without touching a
point. Watch the precision — UsdGeom authors a scale op as `float3` but
a translate op as `double3` by default, and a `double3` target is a
compile error, so a translate this mover drives has to be authored at
float precision.""",
        "how_it_works": """Each evaluation reads the mover's authored inputs, computes
`r = op(incoming)` per component, and mixes the result back over the
incoming value through the common envelope,
`incoming + defaultWeight × (r − incoming)`, one component at a time — so
a zero envelope is an exact pass-through and one applies the operation
outright. `add` and `multiply` use `inputs:value`, `blend` replaces the
incoming value with it, and `clamp`/`remap` use the `inputs:min` and
`inputs:max` bounds, which are `float3` precisely so the three components
can be bounded differently. `remap` normalizes `[min, max]` to `[0, 1]`
without clamping (a degenerate `min == max` yields 0).

Inputs may be CONNECTED rather than authored locally: the read follows
the connection chain and resolves the source at the evaluated time, which
is what lets an animator channel published on a control drive the mover.
The chain runs before every operation that reads the revised attribute,
and they read its result as the attribute's value; a chain whose input is
produced by another property chain is ordered after its producer. That
input reads the producer's base, its authored value, unless it declares `rigExecReadPhase = "final"` or a checkpoint (see
[Connected inputs](../concepts/how-operators-fire.md#connected-inputs)).""",
        "wiring": [
            # movers/moverRegistry.cpp:405-423 -- a property mover's parameters are
            # mover-level, so a fan-out would alias them across targets: exactly
            # one exact property path, never a prim path (which canonicalizes to
            # .points).
            ("`rigExec:moves`", "Exactly one exact vector-valued property to "
             "revise (`float3`, `vector3f`, `point3f`, `normal3f`, `color3f`).",
             "yes"),
            # bakedProperties.cpp:719-754 (RigExecBakedResolveWalk, the Connected
            # arm) -- a connected input follows its connection hops, bound at
            # Build, and reads the source as sampled at the frame time.
            ("`inputs:value.connect`", "Optional connection supplying the "
             "operand from another `float3` attribute — a control's animated "
             "channel, say — instead of an authored constant.", "no"),
            # schema.usda:82-91 -- when bound, the weight object's field is
            # authoritative and inputs:defaultWeight is ignored;
            # bakedProperties.cpp:1980-1990 -- a property revision resolves it as
            # a single-element field.
            ("`rigExec:weightObject`", "Optional one-element weight field "
             "supplying the envelope instead of `inputs:defaultWeight`.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """A Squash control sits on the card as a solid disc guide in the
card's own plane, and publishes one animator channel — a `float3`
`inputs:squash` keyed (1, 1, 1) → (1.45, 0.6, 1) → (0.72, 1.5, 1) → back.
The mover's `inputs:value` is connected to that channel and multiplies it
onto the card Xform's `xformOp:scale`, so the card squashes wide and
stretches tall around the handle while its authored scale stays
(1, 1, 1) and no point is ever touched.""",
        "tips": [
            "Connect `inputs:value` to a channel on a control to make the "
            "handle, not the mover, the thing an animator keys — the read "
            "follows the connection at the evaluated time.",
            "A vector channel carries time SAMPLES, not a spline: USD splines "
            "are scalar-valued, so `.spline` is for the avars and a `float3` "
            "channel is keyed with `.timeSamples`.",
            "Clamp and remap bounds are per component, so one mover can bound "
            "an asymmetric 3D range — and `remap` does not clamp, so compose a "
            "clamp mover after it when you want the result bounded.",
            "`multiply` at full envelope hands the operand through outright "
            "when the incoming value is (1, 1, 1); switch the operation to "
            "`add` and the same channel becomes an offset on a "
            "float-precision translate op (the default `xformOp:translate` is "
            "`double3`, which the mover rejects).",
        ],
        "see_also": [
            ("float_math_mover", "Float Math Mover"),
            ("matrix_math_mover", "Matrix Math Mover"),
            ("control", "Control"),
        ],
    },
    "matrix_math_mover": {
        "title": "Matrix Math Mover",
        "schema": "RigExecMatrixMathMover",
        "summary": "Multiplies or blends one matrix channel.",
        "description": """Matrix arithmetic on an exact matrix4d attribute — composing spaces,
post-multiplying offsets, blending between alternative frames. Distinct
from the point-moving Matrix Mover: this one revises the matrix itself,
and whatever reads that matrix follows. The operand is an ordinary
matrix4d input, so it can be a constant or a connection to another matrix
channel — a control's `posed:space` makes an animator handle the second
matrix in the product.""",
        "how_it_works": """`multiply` post-applies `inputs:value` after the incoming matrix
(row-vector convention: points meet the incoming matrix first, the value
second); `blend` replaces it. The envelope mixes component-wise and is
exact at both endpoints, so a `blend` at weight 1 is a straight
substitution and a partial weight is a crossfade between two frames.
`inputs:value` may be CONNECTED, which is how a control drives the
arithmetic: the mover reads the same `posed:space` matrix the control is
posed and drawn at. Connected to a joint's or control's `posed:space`, it
reads that provider's evaluated frame: after its solvers by default, or
after its constraints when the input declares `rigExecReadPhase = "final"`.""",
        "wiring": [
            ("`rigExec:moves`", "Exact matrix4d property to revise.", "yes"),
            ("`inputs:value.connect`", "Optional matrix4d source for the operand. "
             "Pointed at a control's `posed:space`, the mover follows that "
             "handle; unconnected, it uses the authored constant.", "no"),
        ],
        "param_groups": [
            ("Common mover envelope", "RigExecMoverAPI"),
        ],
        "example": """Two handles and one card, with no solver in between, and each
handle is drawn as one of the two operands. The **diamond** swinging on a
stalk above the card's rest centre is the Spin dial: it is the `blend`
operand, and the `blend` mover takes the card Xform's authored identity
straight to that frame (envelope 1 is a substitution, not a mix). The
**box** riding the card's centre is the Slide handle, the `multiply`
operand, post-applied afterwards. Because the multiply comes *after*, its
translation acts in the spun frame's parent: the card turns about its own
centre through 70° and *then* slides along the grid's X, not along its
own tilted X — which is the whole difference between post- and
pre-multiplication, visible in one picture. The blue wireframe card is
the rest pose the pair departs from.""",
        "tips": [
            "Post-multiplication order matters: the value applies AFTER the "
            "incoming matrix, so it acts in the incoming frame's parent — a "
            "translation runs along the parent axes whatever rotation came "
            "before it, and the incoming transform happens first.",
            "Connect `inputs:value` to a control's `posed:space` to make the "
            "operand animatable. A joint's `posed:space` works the same way: "
            "the connection reads its solved frame, and "
            "`rigExecReadPhase = \"final\"` on the input reads it after its "
            "constraints.",
            "Two movers on one matrix are a stack, and composed children "
            "execute bottom-up — author the `blend` that establishes the frame "
            "BELOW the `multiply` that offsets it.",
        ],
        "see_also": [
            ("matrix_mover", "Matrix Mover"),
            ("control", "Control"),
            ("float_math_mover", "Float Math Mover"),
        ],
    },
    "surface_projector": {
        "title": "Surface Projector",
        "schema": "RigExecSurfaceProjector",
        "no_gif": True,
        "summary": "Publishes a frame riding a deforming surface to its shader, as a matrix primvar.",
        "description": """A surface projector hands a shader a frame that rides a
deforming surface — the canonical case is an iris and pupil projected onto
an eyeball that the lids, the socket and the look all deform. It casts a
ray at the surface's rest points to pick a point on it, follows that point
onto the surface's final points, and publishes the motion as a constant
`matrix4d` primvar on the surface for the material to read. It writes
nothing to the stage and moves no point; the geometry is exactly what the
surface's other movers make it, and the frame reaches only the renderer.""",
        "how_it_works": """The projector is compiled into a derived target of the surface's
point chain, beside the normals and extent the compiler already keeps
current, so it runs after every mover on that surface and again whenever
the chain's final points or one of its source frames change. The ray —
`rigExec:rayOrigin` and `rigExec:rayDirection` in the surface's object
space — is moved by the `rigExec:sources` frame, measured against
`rigExec:sourceSpace` so that motion common to the eye and its socket
cancels. A Möller–Trumbore cast against the base points names a triangle
and a place inside it; the frame there (position, interpolated vertex
normal, `rigExec:rayUp` for roll) is evaluated on the base and the final
points, and `rigExec:projectionMode` chooses whether the posed frame
follows that material point or re-casts at the posed surface. The
published matrix is `rigExec:shaderOffset * look * delta`. Up to sixteen
scalar `rigExec:shaderDialSources` are packed into a second matrix primvar
for the same material. The native program, frozen jobs, the frame
cache and the `.rigexec` runtime all run one header-only kernel.""",
        "wiring": [
            ("`rigExec:moves`", "The surface's `points` property; the primvars are "
             "published on that prim.", "yes"),
            ("`rigExec:sources`", "The frame provider that aims the ray — normally "
             "the eye's bind joint.", "no"),
            ("`rigExec:sourceSpace`", "The sibling space the source is measured in — "
             "normally the socket the bind joint hangs from.", "no"),
            ("`rigExec:space`", "The master whose motion carries the whole rig, "
             "taken back off the rest ray.", "no"),
            ("`rigExec:shaderDialSources`", "Scalar properties (usually control avars) "
             "packed into `rigExec:shaderDialPrimvar`.", "no"),
        ],
        "param_groups": [],
        "example": """The biped's eyes are the worked example
([Biped_eyes.usda](../../examples/biped/Biped_eyes.usda)). Each eye mesh
has one projector whose source is the eye's bind joint (for the right eye,
a mirrored joint beneath it) and whose `rigExec:space` is the rig's master,
so the rest ray still meets the eyeball wherever the master carries the
rig. The material, a glslfx shader in
`examples/biped/shaders`, reads `eyeProjector` to place the iris and
pupil and `eyeDials` for the pupil and iris sizes and offsets, which are
avars on each eye control. Nothing on the eye mesh moves; open the stage
in `usdview` and turn an eye control to watch the iris slide over the
ball while the ball itself stays still.""",
        "tips": [
            "A glslfx material sees a primvar only if its own `attributes` "
            "block names it: Storm filters every other primvar out before the "
            "shader runs.",
            "The projector does not show in a GIF of the plain viewport: its "
            "whole output is a primvar, so it is visible only through a "
            "material that reads it.",
            "Name `rigExec:sourceSpace`. Without it the ray is the source's "
            "world frame mapped through the surface's authored transform. That "
            "transform must be static either way: a projector onto a surface "
            "whose transform is animated fails to compile.",
            "Use `reproject` when a deformer slides the surface along the look "
            "(a socket stretch dragging the eyeball) and the iris should stay "
            "on the line of sight; `material` keeps it on the same skin.",
        ],
        "see_also": [
            ("surface_mover", "Surface Mover"),
            ("aim_constraint", "Aim Constraint"),
            ("control", "Control"),
        ],
    },
    "picker": {
        "title": "Picker",
        "schema": "RigExecPicker",
        "no_gif": True,
        "summary": "A character's control picker panel, shipped as scene data.",
        "description": """The animator's button board: a 2D panel of clickable shapes that
select the rig's controls, flip its switches, and zero its pose. A picker
is not a sidecar file beside the rig — it is `RigExecPicker` prims in the
rig's own layer stack, so it composes, it layers, and an animator can
override one button with an `over` instead of re-authoring anything.
Open it from usdview's **RigExec ▸ Animation Editors ▸ Control Picker** menu, or press P
(**RigExec ▸ Animation Editors ▸ Hover Picker**) to draw its tabs straight
into the viewport: drag a tab's round handle to move it, Shift-drag the
handle to scale it, double-click the handle to collapse it, and
middle-drag its buttons to fade it. The knob at the bottom right fades
every tab at once. The hover layout is saved per user, never on the stage.""",
        "how_it_works": """Nothing here is evaluated and nothing here is rendered by Hydra:
the picker runs in no rig phase, the compiler never reads it, and the
schema classes are not imageable. The usdview panel finds pickers BY TYPE
— `Usd.PrimRange` over the stage, `IsA(RigExecPicker)`, pruning any prim
whose type starts with `RigExec` and is not the root or a picker — and
builds one character tab per picker, sorted on `ui:order`
(`plugin/rigExecUsdview/pickerScene.py:207-248`). Each picker reads its
`RigExecPickerPanel` children as sub-tabs and their `RigExecPickerButton`
grandchildren as items, then resolves every button target against the rig
named by `rigExec:picker:rig` — controls and joints only — to decide which
buttons are live (`pickerScene.py:176-204`, `:345-378`). Clicks drive
usdview's own selection; the stage is only written when a switch button
edits its attribute (with the matched pose channels of an IK/FK or space
switch), when the `zero_ctrls` command clears authored pose avars, or when
the `ctrl_vis` command hides or shows the rig's controls through
session-layer visibility opinions.""",
        "wiring": [
            # pickerScene.py:251-264 reads the relationship, and :370-377 falls
            # back to pickerModel.live_control_paths(stage) when it is absent --
            # nothing errors, the buttons just resolve against the whole stage.
            ("`rigExec:picker:rig`", "The `RigExecRoot` whose controls and joints "
             "the buttons resolve against. Unauthored means the whole stage, "
             "which is right until a shot holds two characters.", "no"),
            # pickerScene.py:179-196: panels are GetChildren() filtered on
            # IsA(RigExecPickerPanel), buttons are the panels' own children. A
            # picker with no panel children simply produces an empty tab.
            ("(child prims)", "`RigExecPickerPanel` children — direct children "
             "only — become the sub-tabs, in `ui:order`.", "no"),
        ],
        "param_groups": [],
        "example": """`picker.usda` is a two-bone arm with an IK/FK blend and the panel that
drives it: one `RigExecPicker` holding a `Body` panel with a backdrop
decoration, select buttons for the shoulder, elbow, wrist, pole and hand,
an `All FK` button that selects three controls at once, an IK/FK switch on
`ArmParams.avars:ikfk`, and a `Zero Ctrls` command. Nothing in the stage
is animated — the picker is interface, not motion — so open it in usdview
and click rather than scrubbing.""",
        "tips": [
            "A picker can be parented anywhere except inside rig graph: "
            "discovery prunes joints, controls, solvers, movers and weights, "
            "but not the `RigExecRoot`, so beside the rig or inside it both "
            "work (`pickerScene.py:229-248`).",
            "Layer the picker rather than editing it: an `over` on one button "
            "moves, recolours, relabels or retargets it, and `active = false` "
            "on a button, a panel or the whole picker removes it — all asserted "
            "in `tests/python/test_picker_scene.py:200-264`.",
            "Two characters on a stage give two tabs with nothing configured, "
            "but name each picker's rig anyway: without it liveness is "
            "computed against every control and joint on the whole stage "
            "(`pickerScene.py:356-378`, `pickerModel.py:358-369`).",
        ],
        "see_also": [
            ("picker_panel", "Picker Panel"),
            ("picker_button", "Picker Button"),
            ("control", "Control"),
        ],
        "example_key": "picker",
    },
    "picker_panel": {
        "title": "Picker Panel",
        "schema": "RigExecPickerPanel",
        "no_gif": True,
        "example_key": "picker",
        "summary": "One sub-tab of a picker: a 2D canvas of buttons.",
        "description": """A picker's sub-tab — Body, Face, Hands — and the coordinate space its
buttons are placed in. The origin is the TOP LEFT with y increasing
downward, matching every picker authoring tool and the Qt widget the panel
is drawn into, so positions copied out of a conventional picker land where
they did there. A panel holds nothing but `RigExecPickerButton` children
and a background colour or image.""",
        "how_it_works": """Read in usdview only, in no rig phase: `pickerScene.read()` takes the
picker's children that are `RigExecPickerPanel`, sorts them on `ui:order`
with namespace order breaking ties, and makes one sub-tab each; its own
children that are `RigExecPickerButton` become that tab's items
(`plugin/rigExecUsdview/pickerScene.py:176-204`). `ui:background` is
converted from the schema's 0-1 colour to 8-bit for Qt, and `ui:label`
falls back to the prim name. `ui:size` is the declared extent, but the
view fits the tab to the BUTTONS' bounding box plus a 12-unit margin when
the panel has any, adds the declared extent to that box when
`ui:backgroundImage` is set, and only falls back to `ui:size` for an empty
panel without an image (`pickerModel.py:372-400`).""",
        "wiring": [
            # pickerScene.py:194-196 -- buttons are the panel's own children,
            # filtered on IsA(RigExecPickerButton); a grandchild is not found.
            # Nothing enforces this: an empty panel is a blank tab, not an error.
            ("(child prims)", "`RigExecPickerButton` children — direct children "
             "only — are this tab's items.", "no"),
            # pickerScene.py:179-182: GetChildren() uses the default predicate,
            # so `active = false` on the panel drops the whole sub-tab
            # (tests/python/test_picker_scene.py:256-259).
            ("(none)", "A panel names nothing else; it is placed by being a "
             "child of its `RigExecPicker`.", "-"),
        ],
        "param_groups": [],
        "example": """`picker.usda` carries a single `Body` panel, 200 by 260 picker units on
a dark grey ground, holding nine buttons: a backdrop, a shoulder select
button, two mode-filtered pairs, a multi-control `All FK` button, an IK/FK
switch and a `Zero Ctrls` command. Its buttons happen to fill the declared `ui:size` exactly, so the
fitted view and the declaration agree.""",
        "tips": [
            "Author button positions as if `ui:size` were the frame, but do not "
            "rely on it: the tab is fitted to the buttons, so a panel split out "
            "of a shared canvas still reads (`pickerModel.py:372-400`).",
            "y grows DOWNWARD in panel units — a button at y=24 is near the top "
            "of the tab, not the bottom (`schema.usda:4307-4310`).",
            "`ui:label` is the tab caption and empty means the prim name, so a "
            "panel named `Body` needs no label at all "
            "(`pickerScene.py:188`).",
        ],
        "see_also": [
            ("picker", "Picker"),
            ("picker_button", "Picker Button"),
        ],
    },
    "picker_button": {
        "title": "Picker Button",
        "schema": "RigExecPickerButton",
        "no_gif": True,
        "example_key": "picker",
        "summary": "One clickable shape: selects controls, flips a switch, or decorates.",
        "description": """A button is one shape in a panel and one of four things, decided by
what it names rather than by a flag: a SELECT button lists prims in
`rigExec:picker:controls`, a SWITCH edits the one attribute in
`rigExec:picker:attribute`, a COMMAND runs the named action in
`rigExec:picker:command`, and a button naming none of them is DECORATION —
a backdrop, a silhouette, a label. Everything else on the class is
appearance and visibility: outline, colours, text, draw order, and
which half of an IK/FK pair a button belongs to.""",
        "how_it_works": """usdview reads buttons when the panel opens and after any change to
the prims; no rig phase touches them. Liveness is the resolve result, not
a flag: `pickerScene` turns the relationships into target paths and the
model marks a selecting or switching button live only when every target —
or, for a switch, the prim owning the attribute — is a `RigExecControl` or
`RigExecJoint` inside the rig named by `rigExec:picker:rig`, or anywhere on
the stage when the picker names none (`pickerModel.py:107-116`,
`pickerScene.py:345-353`, `:356-378`); a command button the panel
implements is live on its own (`pickerModel.py:107-108`). A button that
resolves to nothing is not drawn at all, though `coverage()` still counts
it for the panel's status line (`pickerModel.py:241-242`, `:344-354`,
`pickerUI.py:1072-1085`). A click selects the targets in order, or steps
the switch's attribute to its next label and writes it back as a float,
matching the pose first when the switch drives an IK/FK limb or a space
switch; a switch with more than two labels opens a menu of them instead
(`pickerUI.py:1087-1145`, `:1287-1323`, `:1424-1449`); the hit test is
the button's bounding box rather than its drawn outline, and `ui:size` is
clamped up to 4 units so a fingertip button is still catchable
(`pickerModel.py:23`, `:57-58`, `:288-310`).""",
        "wiring": [
            # pickerScene.py:81-89 reads the targets; pickerModel.py:114-116 makes
            # the button live only if ALL of them resolve. Nothing requires it:
            # a button with no targets and no attribute is a decoration
            # (pickerModel.py:118-122).
            ("`rigExec:picker:controls`", "The `RigExecControl` or `RigExecJoint` "
             "prims this button selects, in order.", "no"),
            # pickerScene.py:91-105 takes the first target only, splitting it into
            # prim path + property name; pickerModel.py:109-111 tests that PRIM for
            # liveness, so the attribute must live on a control or a joint.
            ("`rigExec:picker:attribute`", "The single attribute a switch edits, "
             "as a property path on a control or joint. Mutually exclusive with "
             "`rigExec:picker:controls`; on a plain click the attribute wins.",
             "no"),
            # pickerScene.py:107-111, :164-166: an authored rigExec:picker:mode is
            # DROPPED unless this relationship has a target, because a mode with no
            # dial cannot be tested.
            ("`rigExec:picker:modeDial`", "The attribute `rigExec:picker:mode` is "
             "tested against — the limb's IK/FK dial.",
             "only with `rigExec:picker:mode`"),
        ],
        "param_groups": [],
        "example": """`picker.usda` has one of each kind in a single panel: `b_Shoulder`
selects one control, `b_Arm` selects three at once, `b_ArmIkFk` switches
`ArmParams.avars:ikfk` between the labels `FK` and `IK`, `b_Zero` runs the
`zero_ctrls` command, and `backdrop` names nothing and is decoration. The
elbow/wrist pair carries `rigExec:picker:mode = "fk"` and the pole/hand
pair `"ik"`, both dialled off `ArmParams.avars:ikfk`, so half the limb's
buttons swap out when the switch is clicked.""",
        "tips": [
            "Leave `ui:text` unauthored on a command button. The panel falls "
            "back to the command's own title (`Zero Ctrls`) and then dispatches "
            "on that LABEL, so a friendlier caption makes the button inert "
            "(`pickerScene.py:154-155`, `pickerModel.py:28`, `:94-97`).",
            "Author a switch's attribute on a control or a joint — a custom "
            "`avars:ikfk` on a params control, connected onward to the blend — "
            "because an attribute on a solver prim fails the liveness test and "
            "the button is never drawn (`pickerModel.py:109-111`, `:241-242`).",
            "`rigExec:picker:mode` is ignored without `rigExec:picker:modeDial`, "
            "and a dial resting between 0.001 and 0.999 counts as neither mode, "
            "so both halves stay reachable mid-handover "
            "(`pickerScene.py:164-166`, `pickerUI.py:1224-1230`).",
        ],
        "see_also": [
            ("picker", "Picker"),
            ("picker_panel", "Picker Panel"),
            ("blend_point_frames", "Blend Point Frames"),
        ],
    },
    "touch_regions": {
        "title": "Touch Regions",
        "schema": "RigExecTouchRegions",
        "no_gif": True,
        "summary": "Named face sets that turn the model itself into the control picker.",
        "description": """Touch regions make the skin clickable: a named set of faces on one
mesh carries the control a click inside it should select, so picking the
forearm selects the forearm control instead of hunting for a wire shape in
a crowded viewport. A `RigExecTouchRegions` scope names the mesh it
annotates and holds one `RigExecTouchRegion` child per set, plus the one
colour ramp declared for all of them — `rigExec:touch:palette`, indexed by
the region's own order — and the opacity to draw them at. The scope is
found by type, so it
may be parked beside the geometry it annotates or inside the `RigExecRoot`
for a studio that ships one prim holding the whole rig.

Regions are annotation, not rig: a stage evaluates identically with them,
without them, or with half of them unpainted. They are deliberately *not*
`GeomSubset`s — hdSt collects every face subset under a mesh whatever its
`familyName`, so a touch set would collide with the `materialBind` subset
owning the same face; the sets live in a scope of their own.""",
        "how_it_works": """Touch regions belong to no compile or evaluation phase: `rigExec:touch:*`
appears nowhere under `libs/rigExec`, so they add nothing to the pose walk.
They are read at UI time by the usdview TouchPose plugin, which traverses
the stage for prims typed `RigExecTouchRegions`, keeps the scopes whose
`rigExec:touch:mesh` targets the mesh being touched (a scope naming no
mesh matches whichever mesh is asked for), orders the ones that have
region children by `rigExec:touch:layerOrder`, opens the first (or the one
the editor's layer switch names) as the live layer, and flattens its
regions into a single `face -> region` int array (−1 for unpainted skin).
That table goes to the native mesh in `rigExecImaging`, which keeps a BVH
over the *posed* triangles and refits it whenever the rig publishes a new
pose, so a pick ray hits the deformed skin and resolves to a face, a
region, and the control that region names. Lighting a region creates,
deletes and authors nothing: the imaging plugin publishes a per-face slot
(the region index + 1, `0` for unpainted skin) as a uniform primvar and
the current colours as a constant `vec4[]` table, and swaps the mesh's
surface terminal for a generated shader that runs the original one and
then mixes `table[slot]` into the lit colour — a hover is one
constant-primvar upload, not a resync.""",
        "wiring": [
            # touchPoseModel.py:88-92 -- FindRegionScopes keeps a scope only when
            # its rigExec:touch:mesh targets include the mesh being touched. A
            # scope with NO targets is not filtered out (it then matches whatever
            # mesh is asked for), and nothing under libs/rigExec reads it at all.
            ("`rigExec:touch:mesh`", "The `UsdGeomMesh` whose faces every region "
             "under this scope indexes. Nothing enforces it: a scope with no "
             "target is kept for whichever mesh is asked for, which is only safe "
             "while the stage holds one character.", "no"),
            # touchPoseModel.py:120-130 -- FindLayers keeps only the scopes whose
            # children are typed RigExecTouchRegion (or carry the legacy
            # touchpose:faces attribute), and FromStage (:321-331) reads the
            # first of them or the named layer; a scope with none is skipped.
            ("(children)", "One `RigExecTouchRegion` per named set. A scope with "
             "no region children is passed over.", "yes"),
            # touchPoseModel.py:285 + 343-346 -- FromStage defaults
            # require_control=True and `continue`s past a region that binds
            # nothing: "a region the click cannot act on must not swallow the
            # click that would otherwise reach usdview's own picking".
            ("`rigExec:touch:control`", "Per region: the control a click inside it "
             "selects. Unenforced, but a region without one is dropped by the "
             "reader's default rather than drawn inert.", "no"),
            # touchPoseModel.py:254-261 -- the region's faces are scattered into
            # the face->region table; an absent or empty array leaves the region
            # owning no faces, so it is never hit.
            ("`rigExec:touch:faces`", "Per region: the face indices it owns on the "
             "parent's mesh. Unenforced: a region with none is read, owns no "
             "face, and can never be hit.", "no"),
        ],
        "param_groups": [
            ("Touch region (per child prim)", "RigExecTouchRegion"),
        ],
        "example": """A three-segment strip skinned by an FK chain, its twelve faces divided
into three named regions — `base_touch`, `mid_touch`, `tip_touch`, four
faces each — every one naming the control that poses that segment. The
`TouchPose` scope targets the single `Skin` mesh and carries a three-colour
ramp and the empty, invisible `Overlay` prim the TouchPose exporter ships
beside the regions. Nothing in the file drives the regions: the FK controls
curl the strip and back, and the face sets ride along on the deformed
skin.""",
        "tips": [
            "Keep regions disjoint. The lookup is one flat `face -> region` array "
            "built by scattering each region's faces in namespace order, so a "
            "face claimed twice silently belongs to whichever region is written "
            "last; the painting tools maintain the partition for you.",
            "A region with no `rigExec:touch:control` is skipped by the reader "
            "rather than drawn dead — an unbound set must not swallow the click "
            "that would otherwise reach usdview's own picking.",
            "Face indices are scattered against the mesh's live face count and "
            "anything out of range is dropped without a word, so a region set "
            "exported against different topology fails quietly: re-export the "
            "regions whenever the mesh's face count changes.",
        ],
        "see_also": [
            ("touch_region", "Touch Region"),
            ("control", "Control"),
            ("fk_chain", "FK Chain"),
        ],
        "example_key": "touch_regions",
    },
    "touch_region": {
        "title": "Touch Region",
        "schema": "RigExecTouchRegion",
        "no_gif": True,
        "summary": "A named set of mesh faces that selects the control posing them.",
        "description": """A touch region is the annotation that makes a character
clickable: a named set of face indices on one mesh, plus the control a click
inside that set should select. Touch a shoulder in the viewport and the
shoulder's control is selected, with no picker window and no knowledge of where
the rig parked its controls. Regions are *not* `GeomSubset`s — hdSt collects
every face subset under a mesh whatever its `familyName`, so touch sets living
there would collide with the material-bind sets sharing the same faces
(schema.usda:4503-4507); they sit in their own `RigExecTouchRegions` scope
instead, found by type rather than by position.""",
        "how_it_works": """Nothing about a touch region runs in an evaluation
phase — the rig evaluator never reads a `rigExec:touch:*` token at all (no
match for `rigExec:touch` anywhere under `libs/rigExec/`), so a region adds no
compile record, no step and no cost to a pose. It is read once at *attach* time
by the TouchPose viewport tool, which finds every `RigExecTouchRegions` scope by
type, filters them by the mesh they name, opens one of them as the live
layer, and reads each typed `RigExecTouchRegion` child in namespace order
(touchPoseModel.py:74-130, 321-358). From those it builds a flat
face → region-index array — `-1` for unpainted skin — and hands it to the
native mesh once (touchPoseModel.py:254-278); a pick is then a BVH ray cast to a
face plus one array index, and the first target of `rigExec:touch:control`
becomes the prim the selection is replaced with (touchPoseModel.py:343-344,
touchPoseUI.py:1543-1610). The
region writes nothing to the stage: the highlight is a Storm shader tint fed by
two synthetic primvars, `rigExecTouchRegion` (face → slot) and
`rigExecTouchTable` (slot → colour), added by a scene-index filter
(touchPoseHighlight.h:3-25).""",
        "wiring": [
            # Nothing enforces this: the evaluator never reads it, and an empty
            # face set is simply skipped when the face -> region table is built
            # (plugin/touchPose/touchPoseModel.py:258). A region with no faces
            # can never be picked.
            ("`rigExec:touch:faces`", "Face indices on the mesh named by the parent "
             "scope's `rigExec:touch:mesh`. Indices outside the mesh's face range "
             "are dropped silently.", "no"),
            # schema.usda:4619-4622: unauthored means "drawn but drives nothing".
            # The reader's default drops such a region entirely so the click falls
            # through to usdview's own picking
            # (plugin/touchPose/touchPoseModel.py:285, 343-346).
            ("`rigExec:touch:control`", "The prim a click inside this region "
             "selects. Only the first target is used; unauthored means the region "
             "is skipped by the default reader.", "no"),
            # The parent is what names the mesh and carries the palette; a region
            # is located by walking the children of a RigExecTouchRegions scope
            # (plugin/touchPose/touchPoseModel.py:321-331).
            ("(parent scope)", "A `RigExecTouchRegions` prim, which names the mesh "
             "and holds the shared palette. Regions are only found as its "
             "children.", "yes"),
        ],
        "param_groups": [
            ("Region scope", "RigExecTouchRegions"),
        ],
        "example": """A two-segment limb, twelve quads of skin, painted into two
regions: `Upper` owns the six faces over the first bone and selects the Upper
control, `Fore` owns the six over the second and selects the Fore control. The
FK chain folds the limb and unfolds it over frames 1001-1016, and the regions
follow the deformation for free because they index faces, not points.""",
        "tips": [
            "Regions must not overlap: the face → region table is built by "
            "assignment, so a face claimed twice ends up owned by whichever region "
            "comes LAST in namespace order (touchPoseModel.py:261).",
            "`rigExec:touch:elementType` only allows `face` today, and nothing "
            "reads it yet — the exporter writes it and the reader ignores it. It is "
            "there so a point or edge set does not need a second attribute later.",
            "A region binds by path, not by type: the picker just resolves the "
            "target and selects it, so an unfinished paint can point at a joint, a "
            "solver, anything — but a region with no target is dropped, not drawn "
            "inert, unless the host asks for `require_control=False`.",
        ],
        "see_also": [
            ("touch_regions", "Touch Regions"),
            ("control", "Control"),
            ("matrix_mover", "Matrix Mover"),
        ],
        "example_key": "touch_region",
    },
}


# These value computations are ordinary core schemas. Their USD expressions
# adapt to stage-free affineFrameKernels rather than a converter runtime.
_AFFINE_DEPENDENCIES = """Connect `outputs:matrix` to a joint or control's
`posed:space`. Declare every frame provider the expression reads in
`rigExec:poseInputs`, including object frames, parents and multi-target inputs.
The relationship supplies pose dependency ordering and invalidation; the
specific source/parent relationships supply numerical inputs. Keep the
provider's rest frame separate from its evaluated pose.

These computations are operations in the shared evaluation graph: native
evaluation, frame-cache workers and the `.rigexec` runtime run the same
stage-free kernels from the provider's declared inputs, so editing an input
re-runs the providers that
read it and their dependents."""

OPERATORS.update({
    "ml_mover": {
        "title": "ML Mover",
        "schema": "RigExecMlMover",
        "summary": "A neural morph deformer: a small network maps the pose to morph weights.",
        "description": """The ML mover is a learned corrective. A multilayer perceptron
reads the rig's pose -- each driver joint's local rotation from rest as a
quaternion, then any number of float properties -- and produces one weight per
`RigExecMlOutput` child. Those weights drive sparse morph targets added to the
moved points, so a trained network can supply the folds and bulges a linear
skin cannot. The network is Epic Games RigLogic's machine-learned behavior
(dense layers with linear, relu, leaky relu, tanh or sigmoid activations, and
its region mask), ported from OpenRigLogic (MIT, RigLogic 13.5.0); see
[algorithm references](../references.md) and
[RigLogic behaviours](../concepts/riglogic.md) for what was ported and what
was added.""",
        "how_it_works": """One prim, two halves, both in the shared operation graph. The
network runs in the pose domain beside pose interpolators: it reads each
driver's final and rest frames (and its nearest joint or control ancestor's),
forms `(restLocal^-1 * local)` per driver exactly as an interpolator does,
puts each rotation on the w >= 0 hemisphere as (x, y, z, w), appends the
numeric inputs, normalizes them by `rigExec:inputMean`/`rigExec:inputScale`,
and evaluates the layers (`libs/rigExecMath/mlpKernel.h`). `inputs:mask` at
exactly zero publishes `rigExec:outputDefaults` without running the network;
any other mask multiplies every output. Each output is published as its
child's `outputs:weight`. The mover half is a blend-shape revision of
`rigExec:moves`: its `rigExec:blendInputs` connect to those outputs and name
UsdSkelBlendShape samples, so the morphs are sparse offsets and the common
mover envelope scales their sum. The frame cache and the `.rigexec` runtime
run the same kernel and the same blend revision.""",
        "wiring": [
            ("`rigExec:moves`", "One native mesh points property.", "yes"),
            ("`rigExec:driver`", "Joints or controls, four inputs each, in order.", "no"),
            ("`rigExec:driverAttributes`", "Float or double properties, one input "
             "each, after the joints.", "no"),
            ("`RigExecMlOutput` children", "One per network output, in namespace order.", "yes"),
            ("`rigExec:blendInputs`", "Blend channels whose `inputs:weight` connects "
             "to an output, each with a `RigExecBlendSample` naming a "
             "UsdSkelBlendShape.", "yes"),
        ],
        "param_groups": [("Common mover envelope", "RigExecMoverAPI")],
        "example": """A two-joint arm is skinned to a 30-quad strip, and a Flex slider's
tx stands for muscle tension from 0 to 1. The ML mover `Muscles` is the arm's
corrective: its network reads the Fore joint's local rotation from rest (four
inputs) and `Flex.avars:tx` (a fifth) through a tanh layer of three units
into two sigmoid outputs, `bicep` and `crease`. Each output's
`outputs:weight` is connected to a blend channel whose sample is a sparse
UsdSkelBlendShape. The weights are set by hand so the behaviour reads clearly
(a trained network writes the same arrays): flexing the straight arm lifts
`bicep` to 0.44; closing the elbow to 80 degrees lifts it to 0.73 and fires
`crease` late, at 0.98; flexing while bent takes `bicep` to 0.94. The two
skin movers are nested under the ML mover, so the morphs are added to the
skinned points. `AddMorph` in the builder authors an output, its blend input
and its sample in one call.""",
        "tips": [
            "Layer weights are row-major with one row per output unit, every "
            "layer's weights first and then every layer's biases, as RigLogic "
            "stores them.",
            "The rotation inputs are expressed in each driver's own rest frame. "
            "A network trained on another convention can be folded into its "
            "first layer: a fixed per-driver rotation of the quaternion is linear.",
            "The network, its normalization and its output count are compiled rig "
            "identity: an edit recompiles. The mask and the numeric inputs are "
            "per-frame inputs.",
            "A network whose output count differs from its `RigExecMlOutput` "
            "children is set aside at compile.",
        ],
        "see_also": [("blendshape_mover", "Blend Shape Mover"),
                     ("pose_interpolator", "Pose Interpolator"),
                     ("ml_output", "ML Output")],
    },
    "ml_output": {
        "title": "ML Output",
        "schema": "RigExecMlOutput",
        "no_gif": True,
        "example_key": "ml_mover",
        "summary": "One output of an ML mover's network, and the float it publishes.",
        "description": """Each `RigExecMlOutput` child of a `RigExecMlMover` is one of its
network's outputs, in namespace order. Its `outputs:weight` is the network's
value for the current pose after the mask; a blend input's `inputs:weight`
connects to it, as it would to a pose's weight.""",
        "how_it_works": """Published by the ML mover's network step with every other pose
weight, so any consumer that reads a pose weight reads it the same way.""",
        "wiring": [("`outputs:weight`", "Read by a blend input's `inputs:weight`; "
                    "carries no authored connection itself.", "-")],
        "example": """The ML mover's example has two outputs, `bicep` and `crease`, in
that order; the blend inputs `bicepMorph` and `creaseMorph` connect to them.""",
        "tips": ["Add outputs in the network's output order; the builder's "
                 "`AddMorph` does it with the blend input and sample.",
                 "[RigLogic behaviours](../concepts/riglogic.md) covers the "
                 "network and its provenance."],
        "see_also": [("ml_mover", "ML Mover")],
    },
    "animated_maps": {
        "title": "Animated Maps",
        "schema": "RigExecAnimatedMaps",
        "summary": "RigLogic's animated maps: [0, 1] mask values from control values, for shaders, or unclamped step tables.",
        "description": """Animated maps turn control values into texture-mask intensities --
the wrinkle maps a face shader blends in as a brow raises. Each
`RigExecAnimatedMap` child is a conditional table over the input properties;
its value is published on `outputs:value`, connectable like a pose weight, and
as a constant float primvar on every `rigExec:meshes` target so a shader can
read it. The tables are Epic Games RigLogic's, ported from OpenRigLogic (MIT,
RigLogic 13.5.0); see [algorithm references](../references.md) and
[RigLogic behaviours](../concepts/riglogic.md).""",
        "how_it_works": """The node runs in the pose domain like a pose interpolator. Each
row of a map reads one input x and adds `slope * x + cut` when x lies in its
`[from, to]` interval (a reversed interval is swapped); among consecutive rows
on the same input only the first matching interval contributes, so
neighbouring segments that share an endpoint count it once. The sum is clamped
to [0, 1] (`libs/rigExecMath/conditionalTableKernel.h`), RigLogic's rule,
unless the map's `rigExec:clampOutput` is false: then the sum is published as
is. Each map's value is published on its `outputs:value` and copied to
`<mesh>.primvars:<rigExec:primvarName>`, which imaging hands to Hydra as a
constant float primvar and never writes to the stage. A glslfx shader sees it
only if its attributes block names it.

**Step tables.** A map whose rows all have slope 0 is a step function of its
input: each row is one cell `[from, to]` and its `rowCut` is the cell's value.
With `rigExec:clampOutput` false the value can be anything, so the map can
drive a property mover's `inputs:value` or a blend input with an angle, an
offset or a frame number, not only a [0, 1] weight. Two rules make such a
table exact:

- Ties go by row order. Cells that share a bound both hold it, and within a
  group of consecutive rows on the same input only the first matching row
  counts, so list the row that should win the shared bound first.
- Bounds are floats (`float[]`), while the input is read in its own precision
  (a double stays a double). Round a shared bound that is not a float toward
  the losing cell (up when the winner is the lower cell, down when it is the
  upper one): the winner's row then holds the exact bound, so an input exactly
  at the tie still goes to the winner. Only inputs between the exact bound and
  its float, less than one float step wide, change cell.

Outer cells that run to the float limits (`-FLT_MAX`, `FLT_MAX`) hold the end
values out to those limits; an input beyond them or a NaN matches no row and
reads 0.
Disabling the node publishes 0 on every map, step tables included.""",
        "wiring": [
            ("`rigExec:driverAttributes`", "The float or double input properties rows index.", "yes"),
            ("`rigExec:meshes`", "Meshes that receive every map as a primvar.", "no"),
            ("`RigExecAnimatedMap` children", "One per map.", "yes"),
        ],
        "example": """Two brow controls slide in ty from -1 (lowered) to 1 (raised). The
`Wrinkles` node reads both and publishes three maps. `foreheadL` and
`foreheadR` are one row each, slope 1 over [0, 1] on their own brow. `frown`
has a row per brow over the reversed interval [0, -1] with slope -0.6, so one
lowered brow reads 0.6 and both clamp at 1. Each map's `outputs:value` is
connected to a blend channel on the face card, so the brows lift and knit
with the maps. Every map is also published as a constant float primvar on each
`rigExec:meshes` target; the wrinkle-line cards read theirs through a
`UsdPrimvarReader_float` into `UsdPreviewSurface` opacity, so the lines fade
in wherever scene materials are drawn, and nothing is written to the
stage.""",
        "tips": [
            "Rows on the same input should be consecutive and ordered: only the "
            "first interval that holds the input counts within such a run.",
            "Rows, inputs, `rigExec:clampOutput` and meshes are compiled rig "
            "identity; the inputs' values are per-frame inputs.",
            "Disabling the node publishes zero on every map and primvar.",
            "A step table that carries several values per cell is one map per "
            "value, each with the same rows and its own cuts.",
        ],
        "see_also": [("animated_map", "Animated Map"),
                     ("pose_interpolator", "Pose Interpolator"),
                     ("surface_projector", "Surface Projector")],
    },
    "animated_map": {
        "title": "Animated Map",
        "schema": "RigExecAnimatedMap",
        "no_gif": True,
        "example_key": "animated_maps",
        "summary": "One conditional table of an Animated Maps node, and its value.",
        "description": """One map of its parent `RigExecAnimatedMaps`: parallel arrays of
rows (`rigExec:rowInputs`, `rowFrom`, `rowTo`, `rowSlope`, `rowCut`), the
primvar name its value is published under, and `rigExec:clampOutput`, whether
the sum is clamped to [0, 1] (true, RigLogic's rule) or published as is
(false).""",
        "how_it_works": "Evaluated by its parent; see Animated Maps.",
        "wiring": [("`outputs:value`", "The map's value; connectable like a pose weight.", "-")],
        "example": """In the Animated Maps example `frown` has two rows on different
inputs, so both count and their sum is clamped; `foreheadL` and `foreheadR`
have one row each.""",
        "tips": ["An empty `rigExec:primvarName` publishes under the map's prim name.",
                 "For a step table set `rigExec:clampOutput` false and author "
                 "slope-0 rows: the first matching row of a same-input run wins "
                 "a shared bound, and a shared bound is rounded to float toward "
                 "the losing cell, so the winner's row holds the exact tie "
                 "(see Animated Maps).",
                 "[RigLogic behaviours](../concepts/riglogic.md) covers the "
                 "tables and their provenance."],
        "see_also": [("animated_maps", "Animated Maps")],
    },
    "bone_frame": {
        "title": "Bone Frame", "schema": "RigExecBoneFrame", "no_gif": True,
        "summary": "Evaluates joint channels with explicit scale and location inheritance.",
        "description": "Separate the rotation/scale parent map from the location map when a joint inherits them differently.",
        "how_it_works": """XYZ channel rotations are degrees. `local` and `parentRest`
are saved joint-space transforms; `sourceObject` places the evaluated frame in
target space. Inheritance supports FULL, NONE, AVERAGE, ALIGNED, FIX_SHEAR and
NONE_LEGACY. Connected joints suppress channel translation. `spaceKind`
selects the full pose or the rotation/translation parent map.

""" + _AFFINE_DEPENDENCIES,
        "wiring": [("`rigExec:parent`", "Live parent joint frame.", "no"),
                   ("`rigExec:sourceObject`", "Live object frame.", "no"),
                   ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("joint", "Joint"), ("constraint_frame", "Constraint Frame")],
    },
    "copy_frame": {
        "title": "Copy Frame", "schema": "RigExecCopyFrame", "no_gif": True,
        "summary": "Copies a live frame, optionally retaining incoming translation.",
        "description": "Use a source frame as the output while preserving location independently when required.",
        "how_it_works": "`preserveLocation` copies the incoming translation over the source matrix. " + _AFFINE_DEPENDENCIES,
        "wiring": [("`rigExec:source`", "Live source frame.", "yes"), ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("mapped_frame", "Mapped Frame")],
    },
    "mapped_frame": {
        "title": "Mapped Frame", "schema": "RigExecMappedFrame", "no_gif": True,
        "summary": "Transfers source rest-to-pose motion onto a target rest frame.",
        "description": "A saved source/target rest pair makes the mapping explicit.",
        "how_it_works": "The row-vector result is `targetRest * inverse(sourceRest) * source`. " + _AFFINE_DEPENDENCIES,
        "wiring": [("`rigExec:source`", "Live source frame.", "yes"), ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("copy_frame", "Copy Frame")],
    },
    "skin_influence": {
        "title": "Skin Influence", "schema": "RigExecSkinInfluence", "no_gif": True,
        "summary": "Builds an explicit owner-follow and rest-to-pose skin matrix.",
        "description": "Use a frame proxy when the influence map includes a distinct owner and source object.",
        "how_it_works": """With `fromBind`, the prefix is `inverseMesh * owner`;
otherwise it is identity. The full result is prefix times
`inverse(sourceObject) * inverseBind * source`. `followOnly` returns the
prefix alone.

""" + _AFFINE_DEPENDENCIES,
        "wiring": [("`rigExec:source`", "Live influence frame.", "yes"), ("`rigExec:owner`", "Live target owner frame.", "no"),
                   ("`rigExec:sourceObject`", "Live source object frame.", "no"), ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("skin_mover", "Skin Mover"), ("layered_skin_mover", "Layered Skin Mover")],
    },
    "armature_parent": {
        "title": "Armature Parent", "schema": "RigExecArmatureParent", "no_gif": True,
        "summary": "Applies a source rest-to-pose map over an incoming owner frame.",
        "description": "Retains owner channels while a source influence moves the owner.",
        "how_it_works": """The incoming frame is either `inputs:incoming` or XYZ
channels times `local` times the parent frame. The source map is
`inverse(sourceObject) * inverseBind * source`. `preserveLocation` restores
the incoming translation after applying that map.

""" + _AFFINE_DEPENDENCIES,
        "wiring": [("`rigExec:source`", "Live source frame.", "yes"), ("`rigExec:parent`", "Live parent frame.", "no"),
                   ("`rigExec:sourceObject`", "Live source object frame.", "no"), ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("constraint_frame", "Constraint Frame")],
    },
    "constraint_frame": {
        "title": "Constraint Frame", "schema": "RigExecConstraintFrame", "no_gif": True,
        "summary": "Computes ordered affine constraints in explicit owner and target spaces.",
        "description": "Connect each result to the next incoming matrix to author an ordered constraint stack.",
        "how_it_works": """Operations include COPY_LOCATION, COPY_ROTATION,
COPY_SCALE, COPY_TRANSFORMS, ARMATURE, ARMATURE_BLEND, DAMPED_TRACK,
STRETCH_TO, PRESERVE_ORIGIN, the supported rotation-normalization operation
LIMIT_ROTATION, and TRANSFORM_LOCATION. Copy and mapping operations use WORLD,
POSE, LOCAL, LOCAL_OWNER_ORIENT or CUSTOM spaces as appropriate; local joint
conversion uses the explicit rest and inheritance inputs. Influence blends
in world space after the operation using affine stretch and quaternion
rotation interpolation.

TRANSFORM_LOCATION maps LOCATION, SCALE or XYZ Euler rotation (radians) into
location. Per-axis source ranges clamp unless `mapExtrapolate`; zero-width
ranges contribute zero. `mapAxes` selects normalized source axes for each
output axis. `mapMix` supports ADD or REPLACE. Other rotation orders and
rotation/scale output mappings are not provided by this operation.

""" + _AFFINE_DEPENDENCIES,
        "wiring": [("`inputs:incoming`", "Previous world-space matrix.", "yes"), ("`rigExec:source`", "Live source frame where used.", "no"),
                   ("`rigExec:targets`, `rigExec:targetObjects`", "Frame lists for ARMATURE_BLEND.", "no"),
                   ("`rigExec:poseInputs`", "All consumed frame providers.", "yes")],
        "see_also": [("bone_frame", "Bone Frame"), ("armature_parent", "Armature Parent")],
    },
    "layered_skin_mover": {
        "title": "Layered Skin Mover", "schema": "RigExecLayeredSkinMover", "no_gif": True,
        "summary": "Applies masked linear or dual-quaternion skin over a point revision.",
        "description": "Supports sequential skin revisions with explicit candidate and incoming point spaces.",
        "how_it_works": """The influence palette skins incoming points, or base
points when `useBaseInput`. `transformInput` separately maps incoming points
through `rigExec:transform` before blending the candidate by `inputs:mask`.
The common mover envelope then applies independently. Empty masks mean full
strength; populated masks have one finite [0,1] value per point. Joint index
and weight arrays follow the elementSize skin layout.

The computation and handler live in core. A `.rigexec` export carries it as an
external revision: its playback kernel rebuilds the skin from the declared
inputs and the influence frames playback evaluated, so playback matches native
evaluation. A host that plays the file supplies that kernel; without it the
revision passes its points through.""",
        "wiring": [("`rigExec:moves`", "One exact point3f[] points property.", "yes"),
                   ("`rigExec:influences`", "Native joint/control influence providers.", "yes"),
                   ("`rigExec:transform`", "Incoming point map when transformInput is enabled.", "no")],
        "param_groups": [("Common mover envelope", "RigExecMoverAPI")],
        "see_also": [("skin_mover", "Skin Mover"), ("skin_influence", "Skin Influence")],
    },
})

_AFFINE_EXAMPLES = {
    "bone_frame": "Set local translation to (0,1,0), tx to 2, and sourceObject to an object translated 2 in X. With no parent, the full pose origin is (4,1,0). Connect the output to a joint's posed:space.",
    "copy_frame": "Wire a source at (2,0,0). An incoming matrix at (0,3,0) with preserveLocation enabled keeps origin (0,3,0) while copying the source orientation and scale.",
    "mapped_frame": "An identity sourceRest, a targetRest translated one unit in Y, and a live source translated two units in X produce origin (2,1,0).",
    "skin_influence": "With identity owner/rest matrices and a source translated two units in X, the output translates points two units in X. Connect it through a joint with identity rest to retain that explicit influence map.",
    "armature_parent": "An incoming owner at (0,3,0), identity inverseBind/sourceObject and a source at (2,0,0) produce (2,3,0). Enable useIncoming to bypass the channel composition.",
    "constraint_frame": "TRANSFORM_LOCATION maps source X rotation from 0 to pi/3 radians onto output Z from 0 to 0.02. mapAxes=(0,0,0), mapMix=ADD and no extrapolation give 0.01 Z at 30 degrees and clamp at 0.02 beyond 60 degrees.",
    "layered_skin_mover": "Two points with a single translation influence of two units in X and masks [0.25,0.75] move by 0.5 and 1.5 units. Apply RigExecMoverAPI and bind the exact points property.",
}
for _key, _example in _AFFINE_EXAMPLES.items():
    OPERATORS[_key]["example"] = _example
    OPERATORS[_key]["tips"] = [
        "Keep rest and pose frames distinct; connecting a live matrix to rest:space changes the rest-to-pose map.",
        "List every consumed provider in rigExec:poseInputs when using an affine frame expression."
    ] if _key != "layered_skin_mover" else [
        "The per-point mask and common mover envelope are independent.",
        "A .rigexec player needs this mover's playback kernel; without it the "
        "revision passes its points through."
    ]

OPERATORS.update({
    "skeleton_2d": {
        "title": "Skeleton 2D",
        "schema": "RigExecSkeleton2d",
        "no_gif": True,
        "example_key": "skeleton_2d",
        "summary": "Solves a flat cut-out skeleton: bone channels, flips, locks and targets, one frame per bone.",
        "description": """A 2D skeleton is one `RigExecSkeleton2d` solver claiming an ordered
list of nested `RigExecJoint` bones that carry `RigExecBone2dAPI`. The bones'
namespace is their hierarchy and each bone's `rest:space` is relative to its
parent, as for every joint. The bones lie in the XY plane of the skeleton's
start frame (the rig's asset space without one) and turn about its +Z, in
degrees. The solver composes every bone's animated channels down the hierarchy
over the bones' setup frames and publishes one frame per bone; a
[Skin Mover](skin_mover.md) with authored weights then moves artwork with
those frames.""",
        "how_it_works": """The skeleton hangs from `rigExec:startFrame` the way an
[FK Chain](fk_chain.md) does: the bones' rests and outside parent spaces are
expressed in the start frame's rest frame, the solve stays in its plane, and
the published frames are composed back through its posed frame. Per frame the
solver composes each bone over its parent, applies side and end flips and
independent angles, applies the cross scale, then runs the lock solve (cyclic
coordinate descent over each locked bone's ancestors, within the angle limits)
and the target solve (a bone's tip follows its target bone's base). A bone's
tip is its first child joint. Locks win over targets. Bones under an inactive
member of a [joint group](joint_group.md) publish their rest frames and take
no part. The published frame is the bone's setup-to-pose deformation,
including its cross scale; children compose from the pose frame, so a bone's
cross scale never shears them.

A [Space Switch](space_switch.md) whose target is a bone is read by the
skeleton and never runs as a pose step of its own: its sources are the bone's
parent spaces in order. A source may be a bone of the same skeleton, a frame
provider outside it (read as an input of the solve), or a prim that is not a
frame provider, such as the rig root, which stands for the start frame. The
active index is clamped to the list; a fractional index blends the bone's
frames under the two neighbouring spaces, the origin linearly and the angle
along the shortest arc. A bone whose active space is not one of the bones is a
chain root for locks and targets.

A bone's rest is its composed `rest:space`, or, where a pose step below the
skeleton writes the bone, that step's frame, as for every aggregate solver.
The rest must be a rotation about the plane's +Z plus a translation. A rest
that is not planar is diagnosed, the skeleton passes the rests through for that
frame, and evaluation continues. The same operation graph runs in native,
frozen and `.rigexec` evaluation. The rules without a public source are listed
in [References](../references.md#2d-skeleton-rules-without-a-public-source).""",
        "wiring": [
            ("`rigExec:joints`", "Ordered bones (joints with `RigExecBone2dAPI`); list position is the aggregate element index.", "yes"),
            ("`rigExec:startFrame`", "The joint or control the skeleton hangs from; its XY plane is the skeleton's plane. It may not be a bone or sit under one.", "no"),
            ("`rigExec:jointGroups`", "Ordered joint groups of this skeleton (prims with `RigExecJointGroupAPI`, conventionally Scopes); empty keeps every bone active.", "no"),
        ],
        "example": """A leg nested Hip / Thigh / Shin, with an `End` joint under the shin,
and a pin bone Foot beside it with no joint child. The bones key
`avars:rz`; the thigh also keys `avars:sx`, which stretches it along its
length and carries the shin with it, and the foot keys `avars:tx`. Each
bone holds a sphere weight stretched along its segment to its first joint
child: at the midpoint (`rest:tx` = L/2), `inputs:scaleX` = 1 + L/(2S),
`inputs:falloffMin` = max(S/4, (L/2) S/(L/2 + S)) and `inputs:falloffMax`
= S for a segment of length L and strength S; the foot's is an unscaled
sphere about its origin. One skin mover binds the leg mesh with rows
written by `rigexec.binding.generate_skin_weights` from those spheres; the
small tab quad beside the leg lies outside every sphere, keeps zero rows
and holds still.""",
        "tips": [
            "Angle limits bound the lock solve only; keyed or driven angles are never clamped.",
            "A lock chain is capped at 32 bones, and a bone with `bone2d:ignoredByIk`, or a pin, is not counted among its parent's children; a lock that the descent leaves short retries from the other bend and keeps the closer result.",
            "Reparent a bone by moving it in the namespace (re-expressing its rest); animate a parent with a Space Switch on the bone whose first source is its namespace parent.",
            "The namespace parents and every switch source must be acyclic, an outside source may not sit under a bone of the skeleton, and a switch on a bone may not author `rigExec:space`, `rigExec:rotationFilters` or a cleared axis mask.",
            "Bind artwork with a Skin Mover whose `rigExec:influences` are the skeleton's bones; put a Sphere Weight inside each bone, stretched along its segment, and write `rigExec:jointIndices` / `rigExec:jointWeights` with `rigexec.binding.generate_skin_weights`.",
            "See [2D skeletons, binding and smart-bone step tables](../concepts/skeletons-2d.md) for the whole workflow.",
        ],
        "see_also": [("bone_2d", "Bone 2D"), ("joint_group", "Joint Group"),
                     ("space_switch", "Space Switch"), ("fk_chain", "FK Chain"),
                     ("skin_mover", "Skin Mover"), ("animated_maps", "Animated Maps")],
    },
    "bone_2d": {
        "title": "Bone 2D",
        "schema": "RigExecBone2dAPI",
        "no_gif": True,
        "summary": "API schema that makes a joint one bone of a 2D skeleton.",
        "description": """Apply `RigExecBone2dAPI` to a `RigExecJoint` that a
[Skeleton 2D](skeleton_2d.md) lists in `rigExec:joints`. The joint's
namespace parent is the bone's parent when it is a bone of the same skeleton
(otherwise the bone is a root), and its `rest:space` is relative to that
parent. Composed, the setup frame lies in the skeleton's plane: base at the
origin, the bone along +X, rotation about the plane's +Z only. The bone runs
to its first child joint.""",
        "how_it_works": """The bone's tip is its first `RigExecJoint` child in namespace order: a
child bone, or for a leaf an `End` joint (a plain `RigExecJoint` without this
API that no solver lists). A bone with no joint child is a pin: its tip is its
base. The tip is where a target solve aims and what `avars:sx` stretches. A
child bone's rest is a value, so editing it re-solves without recompiling; an
`End` joint's offset is compiled, so editing it recompiles.

Animation lives on the joint's `avars`: `avars:tx` and `avars:ty` move the
bone in its parent's frame, `avars:rz` turns it (degrees, as a delta from the
setup angle) and `avars:sx` scales it along the bone. A channel that property
movers revise is read as that chain's result. The flip, lock, offset and
target-index channels are animated too; the index channel and the lock
references are held (stepped) between keys. An animated parent is a
[Space Switch](space_switch.md) on the bone, read by the skeleton.

`bone2d:colorTag`, `bone2d:showLabel` and `bone2d:shy` are display hints for
editors (a colour, a name label, membership of the shy set one view toggle
hides). Evaluation never reads them, so editing one neither recompiles nor
re-solves.""",
        "wiring": [
            ("`bone2d:targetCandidates`", "Ordered target bones for a tip-follow target, selected by `bone2d:targetIndex`.", "no"),
            ("`bone2d:angleControl`, `bone2d:posControl`, `bone2d:scaleControl`", "At most one control bone each, in delta form.", "no"),
        ],
        "example": """A forearm bone nests under the upper arm with the rest:space
(1, 0) relative to it and an `End` joint one unit along it. `avars:rz` of 30
turns it 30 degrees from the setup angle. `bone2d:angleControl` pointing at a
dial bone with `bone2d:angleControlFactor` -0.5 makes it counter-move at half
the dial's turn.""",
        "tips": [
            "A pin (no joint child) is always excluded when counting a parent's children for the lock and target chains; a pin with a target and no parent bone is refused when the rig compiles.",
            "Evaluation never clamps keyed or driven angles to `bone2d:minAngle` and `bone2d:maxAngle`; authoring tools clamp the values they write.",
            "Order the children (`reorder nameChildren`) when a bone has several: the first child joint is its tip.",
        ],
        "see_also": [("skeleton_2d", "Skeleton 2D"), ("joint_group", "Joint Group"),
                     ("space_switch", "Space Switch"), ("skin_mover", "Skin Mover")],
    },
    "driven_visibility": {
        "title": "Driven Visibility",
        "schema": "RigExecVisibilityAPI",
        "no_gif": True,
        "example_key": "driven_visibility",
        "summary": "API schema that lets a rig show and hide a Gprim: a property mover writes `rigExec:visible` and zero hides the prim.",
        "description": """Apply `RigExecVisibilityAPI` to a Gprim and target its `rigExec:visible`
with a property mover, usually a few [Float Math Movers](float_math_mover.md)
that turn a control's enum into zero or one. Zero hides the prim in the
viewport; anything else leaves its own visibility standing. Level of detail
switches, costume variants and swapped props are the usual uses.

It is display output, like the primvars a rig computes for a shader: the
stage's `visibility` is neither read nor written. The value is part of the
evaluated pose, so the frame cache, playback of a `.rigexec` file and a plain
evaluator all carry it as the moved property `<prim>.rigExec:visible`.""",
        "how_it_works": """The mover is an ordinary property chain: it reads avars, uncommitted drags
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
control's avar or to a bool.""",
        "wiring": [],
        "example": """Three densities of one body and a control with `avars:lod`, keyed 0, 1 and 2
with held knots. Three float math movers per mesh, a blend that takes the enum, a
curve that is one around the mesh's number and a clamp to zero and one, write its `rigExec:visible`, and
each mesh's matrix mover follows it.""",
        "tips": [
            "A connection on `rigExec:visible` drives nothing by itself and is warned about when the rig deforms the prim: only a mover's result is published.",
            "End the chain of a curve with a clamp: a curve goes on past its ends, and any value but zero shows the prim.",
            "It hides the prim it is applied to, not its descendants.",
            "`inputs:enabled` reads a bool or a double. A float source skips the mover with a message; route it through a double property.",
        ],
        "see_also": [("float_math_mover", "Float Math Mover"), ("animated_maps", "Animated Maps"),
                     ("surface_projector", "Surface Projector")],
    },
    "joint_group": {
        "title": "Joint Group",
        "schema": "RigExecJointGroupAPI",
        "no_gif": True,
        "example_key": "joint_group",
        "summary": "API schema that makes a prim (conventionally a Scope) a group of alternative chains among a solver's joints: exactly one member chain is active at a time.",
        "description": """Apply `RigExecJointGroupAPI` to a prim, conventionally a `Scope`, and list
it on the `rigExec:jointGroups` of an [FK Chain](fk_chain.md) or a
[Skeleton 2D](skeleton_2d.md). The group names the first joint of each
alternative chain among that solver's joints. Exactly one member is active;
the joints under the inactive members (the member and its descendants that
the solver lists) publish their rest frames. Animating `rigExec:activeMember`
swaps the visible chain.

Membership is the schema's built-in `UsdCollectionAPI` instance `members`: the
joints of `collection:members:includes` in list order, less any joint in
`collection:members:excludes`.""",
        "how_it_works": """The group's membership is structural and compiled once. The collection is
explicit-only: its `expansionRule` defaults to `explicitOnly`, and a group that
changes it or authors a `membershipExpression` is refused when the rig compiles,
the same way in every evaluator, as is a member that is not a joint of the
solver and a joint that is a member of two groups. The active index arrives per
evaluation, held between keys so the active member steps at its keys; it rounds
to the nearest member and an out-of-range value clamps. A group with
`rigExec:enabled` false keeps every member active. Where groups nest, a joint
under any active member stays active.

An FK chain publishes an inactive joint's output rest carried by the start
frame's rest-to-pose delta, the frame the chain gives it when no control moves;
the chain still composes later elements from every control. A 2D skeleton
publishes an inactive bone's rest frame, and the bone neither solves nor joins
lock or target chains. The same operation graph runs in native, frozen and
`.rigexec` evaluation.""",
        "wiring": [
            ("`collection:members:includes`", "Ordered first joints of the alternative chains.", "yes"),
            ("`collection:members:excludes`", "Joints dropped from the includes.", "no"),
        ],
        "example": """A wrist carries two alternative fingers, an open one and a curled one with
a tip, posed by one FK chain hanging from the arm. A group lists both fingers,
and `rigExec:activeMember` is keyed 0 then 1 with held knots: the open finger
poses until the key and the curled finger afterward, while the other finger
sits at its rest and moves with the arm. On a 2D skeleton, two hand drawings
switch the same way.""",
        "tips": [
            "List the group on the solver's `rigExec:jointGroups`; a group no solver lists has no effect.",
            "Bind each chain's geometry to its own joints so the inactive drawing is not deformed.",
            "A member's chain is the joints under it: nest each alternative's joints under its member.",
        ],
        "see_also": [("fk_chain", "FK Chain"), ("skeleton_2d", "Skeleton 2D"), ("bone_2d", "Bone 2D")],
    },
})
