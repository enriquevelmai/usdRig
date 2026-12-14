"""Contract tests for RigExec's strict Python authoring layers.

The low-level ``rigexec.schema`` facade mirrors the project's codeless OpenUSD
schemas.  The higher-level ``Builder`` API composes those primitives into a rig
and owns dependency wiring.  These tests deliberately inspect the authored USD
properties as well as the returned handles: a call is only correct when the
stage carries the registered type, applied schemas, property metadata, and
relationship targets promised by the API.

The optional command-line argument is the generated rigExecSchema resources
directory.  CTest supplies it; direct runs discover the normal build/source
locations.  It is removed from ``sys.argv`` before ``unittest.main()`` sees it.
"""

from __future__ import annotations

import math
import os
import pathlib
import platform
import sys
import unittest


_THIS_FILE = pathlib.Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_WORKSPACE = _REPO_ROOT.parent
_DLL_DIR_HANDLES = []
_AVAR_SCALE_FLOOR = 1e-4


def _take_schema_resources_argument():
    """Remove and return the CTest resources argument, when present."""
    for argument in list(sys.argv[1:]):
        candidate = pathlib.Path(argument)
        if (candidate / "plugInfo.json").is_file():
            sys.argv.remove(argument)
            return candidate.resolve()
    return None


def _setup_environment():
    """Select one coherent USD, native-module, and schema-plugin build."""
    explicit_resources = _take_schema_resources_argument()
    usd_install = pathlib.Path(
        os.environ.get("RIGEXEC_USD_INSTALL") or
        (_WORKSPACE / "usd-install"))

    site_candidates = [usd_install / "Lib" / "site-packages"]
    site_candidates.extend(sorted(usd_install.glob("lib/python*/site-packages")))
    for site_packages in reversed(site_candidates):
        if site_packages.is_dir():
            sys.path.insert(0, str(site_packages))

    if explicit_resources is not None:
        build_root = explicit_resources.parents[2]
    else:
        build_root = pathlib.Path(
            os.environ.get("RIGEXEC_BUILD_DIR") or (_REPO_ROOT / "build"))

    python_root = build_root / "python"
    python_candidates = [python_root]
    if python_root.is_dir():
        python_candidates.extend(
            child for child in sorted(python_root.iterdir())
            if child.is_dir())
    for candidate in reversed(python_candidates):
        if candidate.is_dir():
            sys.path.insert(0, str(candidate))

    resources_candidates = [
        explicit_resources,
        pathlib.Path(os.environ["RIGEXEC_SCHEMA_RESOURCE_DIR"])
        if os.environ.get("RIGEXEC_SCHEMA_RESOURCE_DIR") else None,
        build_root / "usd" / "rigExecSchema" / "resources",
        _REPO_ROOT / "plugin" / "rigExecSchema" / "resources",
    ]
    resources = next(
        (candidate for candidate in resources_candidates
         if candidate is not None and
         (candidate / "plugInfo.json").is_file()),
        None)
    if resources is None:
        raise RuntimeError("no rigExecSchema resources directory was found")
    os.environ["RIGEXEC_SCHEMA_RESOURCE_DIR"] = str(resources.resolve())

    usd_plugins = usd_install / "lib" / "usd"
    if usd_plugins.is_dir() and not os.environ.get("PXR_PLUGINPATH_NAME"):
        os.environ["PXR_PLUGINPATH_NAME"] = str(usd_plugins)

    if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
        dll_candidates = [
            usd_install / "lib", usd_install / "bin", build_root,
        ]
        if build_root.is_dir():
            dll_candidates.extend(
                child for child in sorted(build_root.iterdir())
                if child.is_dir())
        for candidate in dll_candidates:
            if not candidate.is_dir():
                continue
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(candidate)))
            except OSError:
                pass

    # Meta-path finders outrank the sys.path order above, so drop the
    # ones that would claim pxr from anywhere but this install.
    sys.path.insert(0, str(_THIS_FILE.parent))
    import rigexec_test_env
    rigexec_test_env.ScrubForeignPxrFinders(usd_install)

    return resources


SCHEMA_RESOURCES = _setup_environment()

from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402
import rigexec  # noqa: E402


# Import intentionally has no plugin-registration side effect. Pin the exact
# generated/source resource selected above before exercising raw SchemaPrim.
rigexec.load_schema_plugin(str(SCHEMA_RESOURCES))


# Keep this independent of rigexec.schema.names(): the facade and registered
# schema are two independently checked sides of the contract.  CustomConstraint
# was intentionally removed; it must not be resurrected by stale Python data.
CONCRETE_SCHEMA_TYPES = (
    "RigExecAimConstraint",
    "RigExecBlendInput",
    "RigExecBlendPointFrames",
    "RigExecBlendSample",
    "RigExecBlendShapeMover",
    "RigExecClothMover",
    "RigExecClothBinding",
    "RigExecClothMap",
    "RigExecClothConstraintSet",
    "RigExecCombineWeight",
    "RigExecControl",
    "RigExecCurveMover",
    "RigExecCurveWeight",
    "RigExecDynamicWeight",
    "RigExecFkChain",
    "RigExecFloatMathMover",
    "RigExecHarmonicsConstraint",
    "RigExecJoint",
    "RigExecLatticeMover",
    "RigExecMatrixMathMover",
    "RigExecMatrixMover",
    "RigExecMlMover",
    "RigExecParentConstraint",
    "RigExecPatchMover",
    "RigExecPlaneWeight",
    "RigExecPositionConstraint",
    "RigExecRibbon",
    "RigExecRoot",
    "RigExecRotationConstraint",
    "RigExecScaleConstraint",
    "RigExecSingleChainIkConstraint",
    "RigExecSkinMover",
    "RigExecSmoothMover",
    "RigExecDeltaMushMover",
    "RigExecWrinkleMover",
    "RigExecSphereWeight",
    "RigExecSplineIk",
    "RigExecSpringIk",
    "RigExecStaticWeight",
    "RigExecSurfaceMover",
    "RigExecTwistDistribution",
    "RigExecTwoBoneIk",
    "RigExecVec3fMathMover",
    "RigExecVolumeCorrectMover",
)

MOVER_SCHEMA_TYPES = frozenset(
    schema_type for schema_type in CONCRETE_SCHEMA_TYPES
    if schema_type.endswith("Mover") or schema_type.endswith("Constraint"))


def _targets(relationship):
    return [str(path) for path in relationship.GetTargets()]


def _applied_schema_names(prim):
    return {str(token) for token in prim.GetAppliedSchemas()}


class _ContractTestCase(unittest.TestCase):
    def require_method(self, value, name):
        self.assertTrue(
            hasattr(value, name),
            "%s.%s is required by the Python authoring contract" %
            (type(value).__name__, name))
        return getattr(value, name)

    def assert_api_property(self, property_value):
        self.assertTrue(property_value)
        self.assertFalse(property_value.IsCustom())


class SchemaFacadeTests(_ContractTestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()

    def test_all_concrete_types_define_and_get(self):
        self.assertEqual(len(CONCRETE_SCHEMA_TYPES), 44)
        self.assertEqual(
            set(rigexec.schema.names()), set(CONCRETE_SCHEMA_TYPES))
        self.assertFalse(hasattr(rigexec.schema, "CustomConstraint"))
        self.assertFalse(hasattr(rigexec.schema, "RigExecCustomConstraint"))

        for schema_type in CONCRETE_SCHEMA_TYPES:
            short_name = schema_type.removeprefix("RigExec")
            path = "/Types/" + short_name
            schema_class = getattr(rigexec.schema, short_name)
            with self.subTest(schema_type=schema_type):
                authored = schema_class.define(self.stage, path)
                self.assertTrue(authored.valid)
                self.assertEqual(authored.path, path)
                self.assertEqual(authored.schema_type, schema_type)

                prim = self.stage.GetPrimAtPath(path)
                self.assertTrue(prim)
                self.assertEqual(str(prim.GetTypeName()), schema_type)

                reopened = schema_class.get(self.stage, path)
                self.assertTrue(reopened.valid)
                self.assertEqual(reopened.path, path)
                self.assertTrue(
                    rigexec.schema.define(self.stage, path, schema_type).valid)

                applied = _applied_schema_names(prim)
                if schema_type == "RigExecControl":
                    self.assertIn("RigExecControlAPI", applied)
                    role = prim.GetAttribute("rigExec:channelRole")
                    self.assert_api_property(role)
                    self.assertEqual(role.GetTypeName(), Sdf.ValueTypeNames.Token)
                    self.assertEqual(role.GetVariability(), Sdf.VariabilityUniform)
                if schema_type in MOVER_SCHEMA_TYPES:
                    self.assertIn("RigExecMoverAPI", applied)
                    self.assert_api_property(
                        prim.GetRelationship("rigExec:moves"))
                    enabled = prim.GetAttribute("inputs:enabled")
                    self.assert_api_property(enabled)
                    self.assertEqual(enabled.GetTypeName(), Sdf.ValueTypeNames.Bool)
                    default_weight = prim.GetAttribute("inputs:defaultWeight")
                    self.assert_api_property(default_weight)
                    self.assertEqual(
                        default_weight.GetTypeName(), Sdf.ValueTypeNames.Float)
                    self.assertEqual(default_weight.Get(), 1.0)
                    self.assert_api_property(
                        prim.GetRelationship("rigExec:weightObject"))
                if schema_type != "RigExecRoot":
                    self.assertIn("NodeGraphNodeAPI", applied)

        with self.assertRaises(ValueError):
            rigexec.schema.Root.get(self.stage, "/Types/Control")

    def test_explicit_api_helpers_apply_and_author_non_custom_properties(self):
        control = rigexec.SchemaPrim.define(
            self.stage, "/Control", "RigExecControl")
        self.assertFalse(control.has_api("RigExecControlAPI"))
        result = rigexec.ControlAPI.apply(control, channel_role="tweak")
        self.assertIs(result, control)
        self.assertTrue(control.has_api("RigExecControlAPI"))
        control_prim = self.stage.GetPrimAtPath("/Control")
        role = control_prim.GetAttribute("rigExec:channelRole")
        self.assert_api_property(role)
        self.assertEqual(str(role.Get()), "tweak")

        mover = rigexec.SchemaPrim.define(
            self.stage, "/Mover", "RigExecMatrixMover")
        result = rigexec.MoverAPI.apply(
            mover, moves=["/Geometry.points"], enabled=False)
        self.assertIs(result, mover)
        self.assertTrue(mover.has_api("RigExecMoverAPI"))
        mover_prim = self.stage.GetPrimAtPath("/Mover")
        moves = mover_prim.GetRelationship("rigExec:moves")
        enabled = mover_prim.GetAttribute("inputs:enabled")
        self.assert_api_property(moves)
        self.assert_api_property(enabled)
        self.assertEqual(_targets(moves), ["/Geometry.points"])
        self.assertIs(enabled.Get(), False)

        joint = rigexec.schema.Joint.define(self.stage, "/Joint")
        with self.assertRaises(TypeError):
            rigexec.ControlAPI.apply(joint)
        with self.assertRaises(TypeError):
            rigexec.MoverAPI.apply(joint, moves=["/Geometry.points"])

        untouched_control = rigexec.SchemaPrim.define(
            self.stage, Sdf.Path("/UntouchedControl"), "RigExecControl")
        with self.assertRaises(TypeError):
            rigexec.ControlAPI.apply(untouched_control, channel_role=12)
        self.assertFalse(untouched_control.has_api("RigExecControlAPI"))

        untouched_mover = rigexec.SchemaPrim.define(
            self.stage, Sdf.Path("/UntouchedMover"), "RigExecMatrixMover")
        with self.assertRaises(TypeError):
            rigexec.MoverAPI.apply(
                untouched_mover, moves=["/Geometry.points"], enabled="yes")
        self.assertFalse(untouched_mover.has_api("RigExecMoverAPI"))

        single_target_mover = rigexec.SchemaPrim.define(
            self.stage, "/SingleTargetMover", "RigExecMatrixMover")
        rigexec.MoverAPI.apply(
            single_target_mover, moves="/Geometry.points")
        self.assertEqual(
            _targets(self.stage.GetPrimAtPath(
                "/SingleTargetMover").GetRelationship("rigExec:moves")),
            ["/Geometry.points"])

        foreign_stage = Usd.Stage.CreateInMemory()
        foreign_control = rigexec.Builder.create(
            foreign_stage, "/ForeignRig").add_control("Control")
        foreign_target_mover = rigexec.SchemaPrim.define(
            self.stage, "/ForeignTargetMover", "RigExecMatrixMover")
        with self.assertRaises(ValueError):
            rigexec.MoverAPI.apply(
                foreign_target_mover, moves=[foreign_control])
        self.assertFalse(foreign_target_mover.has_api("RigExecMoverAPI"))

    def test_undeclared_properties_are_rejected_without_specs(self):
        root = rigexec.schema.Root.define(self.stage, "/Rig")
        prim = self.stage.GetPrimAtPath("/Rig")

        root.set_attribute("rigExec:partition", "Character")
        partition = prim.GetAttribute("rigExec:partition")
        with self.assertRaises((TypeError, ValueError)):
            root.set_attribute(
                "rigExec:partition", "Animated", time=Usd.TimeCode(12))
        self.assertEqual(str(partition.Get()), "Character")
        self.assertEqual(partition.GetTimeSamples(), [])

        with self.assertRaises((KeyError, ValueError)):
            root.set_attribute("rigExec:notDeclared", 3.0)
        self.assertFalse(prim.HasProperty("rigExec:notDeclared"))

        with self.assertRaises(ValueError):
            root.set_relationship("rigExec:notDeclared", ["/Target"])
        self.assertFalse(prim.HasProperty("rigExec:notDeclared"))

        with self.assertRaises(ValueError):
            root.set_relationship("rigExec:partition", ["/Target"])
        self.assertEqual(str(partition.Get()), "Character")

        mover = rigexec.schema.MatrixMover.define(self.stage, "/Mover")
        enabled = self.stage.GetPrimAtPath("/Mover").GetAttribute(
            "inputs:enabled")
        with self.assertRaises(TypeError):
            mover.set_attribute("inputs:enabled", 1)
        self.assertFalse(enabled.HasAuthoredValueOpinion())
        with self.assertRaises((KeyError, ValueError)):
            mover.set_attribute("rigExec:moves", "wrong property kind")
        moves = self.stage.GetPrimAtPath("/Mover").GetRelationship(
            "rigExec:moves")
        self.assertFalse(moves.HasAuthoredTargets())

    def test_values_are_converted_from_schema_types(self):
        aim = rigexec.schema.AimConstraint.define(self.stage, "/Aim")
        with self.assertRaises(TypeError):
            aim.set_attribute("rigExec:preserve", "origin")
        aim.set_attribute("rigExec:preserve", ["origin", "scale"])
        preserve = self.stage.GetPrimAtPath("/Aim").GetAttribute(
            "rigExec:preserve")
        self.assertEqual(preserve.GetTypeName(), Sdf.ValueTypeNames.TokenArray)
        self.assertFalse(preserve.IsCustom())
        self.assertEqual([str(value) for value in preserve.Get()], [
            "origin", "scale"])

        control = rigexec.schema.Control.define(self.stage, "/Control")
        control.set_attribute("guide:displayColor", [0.2, 0.4, 0.8])
        display_color = self.stage.GetPrimAtPath("/Control").GetAttribute(
            "guide:displayColor")
        self.assertEqual(
            display_color.GetTypeName(), Sdf.ValueTypeNames.Color3f)
        self.assertFalse(display_color.IsCustom())
        self.assertEqual(display_color.Get(), Gf.Vec3f(0.2, 0.4, 0.8))

        points = rigexec.SchemaPrim.define(self.stage, "/Points", "Points")
        identifiers = [2**40, -(2**40)]
        points.set_attribute("ids", identifiers)
        ids = self.stage.GetPrimAtPath("/Points").GetAttribute("ids")
        self.assertEqual(ids.GetTypeName(), Sdf.ValueTypeNames.Int64Array)
        self.assertFalse(ids.IsCustom())
        self.assertEqual(list(ids.Get()), identifiers)

    def test_control_and_joint_avar_scale_schema_contract(self):
        for schema_class, path in (
                (rigexec.schema.Control, "/ScaleControl"),
                (rigexec.schema.Joint, "/ScaleJoint")):
            with self.subTest(path=path):
                authored = schema_class.define(self.stage, path)
                prim = self.stage.GetPrimAtPath(path)
                for name in ("avars:sx", "avars:sy", "avars:sz"):
                    attr = prim.GetAttribute(name)
                    self.assertTrue(attr)
                    self.assertFalse(attr.IsCustom())
                    self.assertEqual(
                        attr.GetTypeName(), Sdf.ValueTypeNames.Double)
                    self.assertEqual(attr.Get(), 1.0)
                    self.assertFalse(attr.HasAuthoredValueOpinion())

                authored.set_attribute("avars:sy", 3.0)
                sy = prim.GetAttribute("avars:sy")
                with self.assertRaises((TypeError, ValueError, RuntimeError)):
                    authored.set_attribute("avars:sy", "not a double")
                self.assertEqual(sy.Get(), 3.0)

                authored.set_attribute("avars:sx", 0.0)
                authored.set_attribute("avars:sy", -0.0)
                authored.set_attribute(
                    "avars:sz", -0.5 * _AVAR_SCALE_FLOOR)
                self.assertEqual(
                    tuple(prim.GetAttribute(name).Get() for name in (
                        "avars:sx", "avars:sy", "avars:sz")),
                    (_AVAR_SCALE_FLOOR, -_AVAR_SCALE_FLOOR,
                     -_AVAR_SCALE_FLOOR))

                for non_finite in (math.nan, math.inf, -math.inf):
                    with self.assertRaises(ValueError):
                        authored.set_attribute("avars:sy", non_finite)
                    self.assertEqual(sy.Get(), -_AVAR_SCALE_FLOOR)

    def test_blend_data_types_get_node_graph_api(self):
        for schema_class, path in (
                (rigexec.schema.BlendInput, "/Input"),
                (rigexec.schema.BlendSample, "/Sample")):
            with self.subTest(path=path):
                schema_class.define(self.stage, path)
                prim = self.stage.GetPrimAtPath(path)
                self.assertIn("NodeGraphNodeAPI", _applied_schema_names(prim))

    def test_canonical_read_phase_metadata_on_attribute_and_relationship(self):
        mover = rigexec.schema.MatrixMover.define(self.stage, "/Mover")
        mover.set_read_phase("rigExec:transform", "preceding")
        mover.set_read_phase("rigExec:weightBlend", "/Rig/Movers/Previous")

        prim = self.stage.GetPrimAtPath("/Mover")
        transform = prim.GetRelationship("rigExec:transform")
        attribute = prim.GetAttribute("rigExec:weightBlend")
        self.assertEqual(
            transform.GetMetadata("rigExecReadPhase"), "preceding")
        self.assertEqual(
            attribute.GetMetadata("rigExecReadPhase"),
            "/Rig/Movers/Previous")

        # The read phase is metadata only: no role-named attribute exists.
        with self.assertRaises(ValueError):
            mover.set_read_phase("rigExec:transformReadPhase", "final")
        self.assertFalse(prim.HasProperty("rigExec:transformReadPhase"))

        with self.assertRaises(ValueError):
            mover.set_read_phase("rigExec:notDeclared", "base")
        self.assertFalse(prim.HasProperty("rigExec:notDeclared"))

    def test_define_is_atomic_when_a_standard_api_cannot_be_applied(self):
        schema_class = rigexec.schema.MatrixMover
        original_apis = schema_class.applied_schemas
        schema_class.applied_schemas = (
            *original_apis, "RigExecDefinitelyMissingAPI")
        try:
            with self.assertRaises((ValueError, RuntimeError)):
                schema_class.define(self.stage, "/WouldBePartial")
        finally:
            schema_class.applied_schemas = original_apis

        self.assertFalse(self.stage.GetPrimAtPath("/WouldBePartial"))


class BuilderDependencyTests(_ContractTestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.builder = rigexec.Builder.create(self.stage, "/Rig")
        self.assertIsInstance(self.builder, rigexec.Builder)

    def _make_points(self, path="/Geometry"):
        points = UsdGeom.Points.Define(self.stage, path)
        points.CreatePointsAttr([(0.0, 0.0, 0.0)])
        return points

    def test_control_and_joint_handles_author_avar_scale_atomically(self):
        control = self.builder.add_control("ScaleControl")
        joint = self.builder.add_joint("ScaleJoint")
        for handle, expected in (
                (control, (2.0, 3.0, 4.0)),
                (joint, (0.5, 1.5, 2.5))):
            with self.subTest(handle=handle.path):
                set_avar_scale = self.require_method(
                    handle, "set_avar_scale")
                set_avar_scale(*expected)
                prim = self.stage.GetPrimAtPath(handle.path)
                attrs = tuple(
                    prim.GetAttribute(name)
                    for name in ("avars:sx", "avars:sy", "avars:sz"))
                self.assertEqual(
                    tuple(attr.Get() for attr in attrs), expected)
                for attr in attrs:
                    self.assertFalse(attr.IsCustom())
                    self.assertEqual(
                        attr.GetTypeName(), Sdf.ValueTypeNames.Double)

                # pybind converts the complete call before invoking C++; a
                # bad final component cannot leave sx/sy partially changed.
                with self.assertRaises(TypeError):
                    set_avar_scale(9.0, 8.0, "bad")
                self.assertEqual(
                    tuple(attr.Get() for attr in attrs), expected)

                set_avar_scale(
                    0.0, -0.0, -0.5 * _AVAR_SCALE_FLOOR)
                floored = (
                    _AVAR_SCALE_FLOOR, -_AVAR_SCALE_FLOOR,
                    -_AVAR_SCALE_FLOOR)
                self.assertEqual(
                    tuple(attr.Get() for attr in attrs), floored)

                # All three values are validated before any authored
                # component changes, including valid doubles that are not
                # finite.
                for non_finite in (math.nan, math.inf, -math.inf):
                    with self.assertRaises(ValueError):
                        set_avar_scale(9.0, non_finite, 8.0)
                    self.assertEqual(
                        tuple(attr.Get() for attr in attrs), floored)

    def test_control_handle_exposes_strict_rotation_sign(self):
        control = self.builder.add_control("MirroredControl")
        set_rotation_sign = self.require_method(control, "set_rotation_sign")

        set_rotation_sign(-1.0, 1.0, -1.0)
        prim = self.stage.GetPrimAtPath(control.path)
        sign = prim.GetAttribute("avars:rotationSign")
        self.assertTrue(sign)
        self.assertFalse(sign.IsCustom())
        self.assertEqual(sign.GetTypeName(), Sdf.ValueTypeNames.Double3)
        self.assertEqual(tuple(sign.Get()), (-1.0, 1.0, -1.0))

        # The channel carries a sign and nothing else, so strict authoring
        # takes only the two values that are one -- a magnitude or a zero
        # would be silently reinterpreted by the evaluator, and a rig that
        # meant something by it should hear about it here.
        for bad in ((2.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, -0.5)):
            with self.assertRaises(ValueError):
                set_rotation_sign(*bad)
            self.assertEqual(tuple(sign.Get()), (-1.0, 1.0, -1.0))
        with self.assertRaises(TypeError):
            set_rotation_sign("x", 1.0, 1.0)
        self.assertEqual(tuple(sign.Get()), (-1.0, 1.0, -1.0))

    def test_volume_weight_handle_exposes_strict_avar_spin(self):
        self._make_points()
        sphere = self.builder.add_sphere_weight(
            "SpinWeight", "/Geometry.points")
        set_avar_spin = self.require_method(sphere, "set_avar_spin")

        set_avar_spin(37.5)
        prim = self.stage.GetPrimAtPath(sphere.path)
        spin = prim.GetAttribute("avars:rspin")
        self.assertTrue(spin)
        self.assertFalse(spin.IsCustom())
        self.assertEqual(spin.GetTypeName(), Sdf.ValueTypeNames.Double)
        self.assertEqual(spin.Get(), 37.5)

        # pybind rejects an incompatible payload before the strict C++
        # schema-backed setter runs, preserving the authored value.
        with self.assertRaises(TypeError):
            set_avar_spin("not a double")
        self.assertEqual(spin.Get(), 37.5)

    def test_native_handles_have_no_untyped_property_escape_hatch(self):
        data = self.stage.DefinePrim("/Data")
        data.CreateAttribute("value", Sdf.ValueTypeNames.Float).Set(1.0)
        mover = self.builder.new_mover_chain(
            "Strict", "/Data.value").add_float_math_mover(
                "Math", "add", 2.0)

        self.assertFalse(hasattr(mover, "set_attr"))
        self.assertFalse(hasattr(mover, "set_rel"))
        set_attribute = self.require_method(mover, "set_attribute")
        set_relationship = self.require_method(mover, "set_relationship")

        set_attribute("inputs:value", 3.0)
        set_relationship("rigExec:moves", [Sdf.Path("/Data.value")])
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(prim.GetAttribute("inputs:value").Get(), 3.0)
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:moves")), ["/Data.value"])
        self.assertFalse(prim.GetAttribute("inputs:value").IsCustom())
        self.assertFalse(prim.GetRelationship("rigExec:moves").IsCustom())

        with self.assertRaises((KeyError, ValueError)):
            set_attribute("inputs:notDeclared", 1.0)
        with self.assertRaises(ValueError):
            set_relationship("rigExec:notDeclared", ["/Data.value"])
        self.assertFalse(prim.HasProperty("inputs:notDeclared"))
        self.assertFalse(prim.HasProperty("rigExec:notDeclared"))

    def test_source_weights_are_cleared_by_unweighted_sources(self):
        target = self.builder.add_control("Target")
        source_a = self.builder.add_control("SourceA")
        source_b = self.builder.add_control("SourceB")
        source_c = self.builder.add_control("SourceC")
        source_d = self.builder.add_control("SourceD")
        chain = self.builder.new_mover_chain("Constraints")
        constraint = chain.add_position_constraint("Position", target.path)

        constraint.set_sources(
            [
                source_a,
                self.stage.GetPrimAtPath(source_b.path),
                Sdf.Path(source_c.path),
                source_d.path,
            ],
            [0.125, 0.25, 0.25, 0.375])
        prim = self.stage.GetPrimAtPath(constraint.path)
        weights = prim.GetAttribute("inputs:sourceWeights")
        self.assertTrue(weights.HasAuthoredValueOpinion())
        self.assertEqual(
            list(weights.Get()), [0.125, 0.25, 0.25, 0.375])

        constraint.set_sources([source_b, source_a])
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:sources")),
            [source_b.path, source_a.path])
        self.assertFalse(weights.HasAuthoredValueOpinion())
        self.assertEqual(list(weights.Get()), [])
        with self.assertRaises(TypeError):
            constraint.set_sources(source_a.path)

        set_source_weights = self.require_method(
            constraint, "set_source_weights")
        set_source_weights([0.6, 0.4])
        self.assertTrue(weights.HasAuthoredValueOpinion())
        set_source_weights([])
        self.assertFalse(weights.HasAuthoredValueOpinion())

        parent = chain.add_parent_constraint("Parent", target)
        parent.set_sources([source_a, source_b])
        parent.set_translation_offsets([(1, 2, 3), (4, 5, 6)])
        parent.set_rotation_offsets([(7, 8, 9), (10, 11, 12)])
        parent_prim = self.stage.GetPrimAtPath(parent.path)
        translations = parent_prim.GetAttribute("inputs:translationOffsets")
        rotations = parent_prim.GetAttribute("inputs:rotationOffsets")
        self.assertTrue(translations.HasAuthoredValueOpinion())
        self.assertTrue(rotations.HasAuthoredValueOpinion())

        # Both offset arrays are parallel to rigExec:sources and must not keep
        # stale entries when the source order or count changes.
        parent.set_sources([source_c])
        self.assertFalse(translations.HasAuthoredValueOpinion())
        self.assertFalse(rotations.HasAuthoredValueOpinion())

    def test_coarse_solver_and_explicit_volume_helpers_wire_dependencies(self):
        self._make_points("/Driven")
        root_control = self.builder.add_control("RootControl")
        end_control = self.builder.add_control("EndControl")
        pole_control = self.builder.add_control("PoleControl")
        root_joint = self.builder.add_joint("RootJoint")
        end_joint = self.builder.add_joint(
            "EndJoint", parent_joint=Sdf.Path(root_joint.path))

        with self.assertRaises(ValueError):
            self.builder.add_control("RootControl")
        self.assertEqual(
            str(self.stage.GetPrimAtPath(root_control.path).GetTypeName()),
            "RigExecControl")

        fk = self.builder.add_fk_chain(
            "Fk",
            controls=[
                root_control,
                self.stage.GetPrimAtPath(end_control.path),
            ],
            joints=[root_joint, Sdf.Path(end_joint.path)])
        fk_prim = self.stage.GetPrimAtPath(fk.path)
        self.assertEqual(
            _targets(fk_prim.GetRelationship("rigExec:controls")),
            [root_control.path, end_control.path])
        self.assertEqual(
            _targets(fk_prim.GetRelationship("rigExec:joints")),
            [root_joint.path, end_joint.path])

        ik = self.builder.add_two_bone_ik(
            "Ik", root_control,
            self.stage.GetPrimAtPath(end_control.path),
            Sdf.Path(pole_control.path))
        ik_prim = self.stage.GetPrimAtPath(ik.path)
        self.assertEqual(
            _targets(ik_prim.GetRelationship("rigExec:rootControl")),
            [root_control.path])
        self.assertEqual(
            _targets(ik_prim.GetRelationship("rigExec:effectorControl")),
            [end_control.path])
        self.assertEqual(
            _targets(ik_prim.GetRelationship("rigExec:poleControl")),
            [pole_control.path])

        twist = self.builder.add_twist_distribution(
            "Twist", root_control, end_control, 2)
        twist.set_joints([root_joint, end_joint])
        twist.set_joint_elements([0, 1])
        twist_prim = self.stage.GetPrimAtPath(twist.path)
        elements = twist_prim.GetAttribute("rigExec:jointElements")
        self.assertTrue(elements.HasAuthoredValueOpinion())
        twist.set_joints([end_joint])
        self.assertFalse(elements.HasAuthoredValueOpinion())

        self.stage.DefinePrim("/Rig/PlacedWeights", "Scope")
        define_sphere = self.require_method(
            self.builder, "define_sphere_weight")
        sphere = define_sphere(
            Sdf.Path("/Rig/PlacedWeights/FaceMask"),
            "/Driven.points", 0.1, 0.8)
        self.assertEqual(sphere.path, "/Rig/PlacedWeights/FaceMask")
        sphere_prim = self.stage.GetPrimAtPath(sphere.path)
        self.assertEqual(
            _targets(sphere_prim.GetRelationship("rigExec:weightTarget")),
            ["/Driven.points"])
        self.assertIn("NodeGraphNodeAPI", _applied_schema_names(sphere_prim))

        sparse = self.builder.add_static_weight(
            "Sparse", "/Driven.points", [0.25, 0.75], [0, 2])
        sparse_prim = self.stage.GetPrimAtPath(sparse.path)
        with self.assertRaises(ValueError):
            sparse.set_indices([0])
        self.assertEqual(
            list(sparse_prim.GetAttribute("rigExec:indices").Get()), [0, 2])
        sparse.set_sparse_values([0.5], [1])
        self.assertEqual(
            list(sparse_prim.GetAttribute("rigExec:values").Get()), [0.5])
        self.assertEqual(
            list(sparse_prim.GetAttribute("rigExec:indices").Get()), [1])
        sparse.set_values([0.1, 0.2])
        self.assertFalse(
            sparse_prim.GetAttribute(
                "rigExec:indices").HasAuthoredValueOpinion())
        self.assertEqual(
            str(sparse_prim.GetAttribute("rigExec:representation").Get()),
            "dense")

        foreign_stage = Usd.Stage.CreateInMemory()
        foreign_control = rigexec.Builder.create(
            foreign_stage, "/ForeignRig").add_control("Foreign")
        with self.assertRaises(ValueError):
            fk.set_controls([foreign_control])
        with self.assertRaises(TypeError):
            fk.set_controls([root_joint.path])
        self.assertEqual(
            _targets(fk_prim.GetRelationship("rigExec:controls")),
            [root_control.path, end_control.path])

        with self.assertRaises(TypeError):
            self.builder.add_fk_chain("BadFk", controls=[root_joint.path])
        self.assertFalse(self.stage.GetPrimAtPath("/Rig/Solvers/BadFk"))

        removed = self.builder.add_control("Removed")
        self.stage.RemovePrim(removed.path)
        with self.assertRaises(ValueError):
            fk.set_controls([removed])

    def test_nested_movers_are_direct_children_and_execute_post_order(self):
        data = self.stage.DefinePrim("/Data")
        data.CreateAttribute("value", Sdf.ValueTypeNames.Float).Set(1.0)
        target = "/Data.value"

        chain = self.builder.new_mover_chain("Stack", target)
        parent = chain.add_float_math_mover("Parent", "add", 10.0)
        below = chain.add_float_math_mover("Below", "add", 1.0)
        nested_chain = self.require_method(chain, "under")(
            parent, default_target=target)
        nested = nested_chain.add_float_math_mover("Nested", "multiply", 2.0)

        self.assertEqual(nested.path, parent.path + "/Nested")
        self.assertEqual(
            str(self.stage.GetPrimAtPath(nested.path).GetParent().GetPath()),
            parent.path)

        rig = rigexec.Rig(self.stage, "/Rig")
        rig.compile()
        self.assertEqual(
            [record["path"] for record in rig.mover_order()],
            [below.path, nested.path, parent.path])

    def test_full_strength_mover_builder_defaults(self):
        self._make_points("/Driven")
        chain = self.builder.new_mover_chain(
            "DefaultEnvelopes", "/Driven.points")

        movers = (
            chain.add_smooth_mover("Smooth"),
            chain.add_delta_mush_mover("DeltaMush"),
            chain.add_wrinkle_mover("Wrinkle"),
            chain.add_volume_correct_mover("Volume"),
        )
        for mover in movers:
            with self.subTest(mover=mover.path):
                prim = self.stage.GetPrimAtPath(mover.path)
                self.assertIn(
                    "RigExecMoverAPI", _applied_schema_names(prim))
                default_weight = prim.GetAttribute("inputs:defaultWeight")
                self.assert_api_property(default_weight)
                self.assertEqual(default_weight.Get(), 1.0)

    def test_delta_mush_authoring_and_evaluation(self):
        rest = [(1, 0, 0), (0, 1.2, 0), (-1, 0, 0),
                (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        posed = list(rest)
        posed[4] = (0.7, 0, 1.2)
        mesh = UsdGeom.Mesh.Define(self.stage, "/Body")
        mesh.CreatePointsAttr(posed)
        mesh.CreateFaceVertexCountsAttr([3] * 8)
        mesh.CreateFaceVertexIndicesAttr(
            [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4,
             1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3, 5])
        mover = self.builder.new_mover_chain(
            "Deform", "/Body.points").add_delta_mush_mover("Detail")
        self.assertIsInstance(mover, rigexec.DeltaMushMover)
        mover.set_rest_points(rest)
        mover.set_iterations(3)
        mover.set_step(0.5)
        mover.set_pin_borders(True)
        mover.set_distance_weight(1.0)
        mover.set_displacement(1.0)
        for method, invalid in ((mover.set_iterations, -1),
                                (mover.set_step, 1.1),
                                (mover.set_distance_weight, -1.0),
                                (mover.set_displacement, float("nan"))):
            with self.assertRaises(ValueError):
                method(invalid)
        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        result = rig.evaluate(-1)
        self.assertTrue(result.valid)
        points = result.moved_property("/Body.points")
        self.assertGreater((Gf.Vec3f(*points[4]) - Gf.Vec3f(*posed[4])).GetLength(), 0.01)
        mover.set_default_weight(0)
        result = rig.evaluate(-1)
        self.assertTrue(result.valid)
        for actual, expected in zip(result.moved_property("/Body.points"), posed):
            self.assertLess((Gf.Vec3f(*actual) - Gf.Vec3f(*expected)).GetLength(), 1e-6)

    def test_riglogic_authoring_and_evaluation(self):
        # The three RigLogic behaviours through the Python authoring API:
        # an ML mover's network and morph, animated maps with a mesh
        # primvar, and a pose interpolator's RigLogic solve.
        self.builder.add_control("Dial")
        dial = "/Rig/Controls/Dial"
        self.stage.GetPrimAtPath(dial).GetAttribute("avars:tx").Set(0.5)
        mesh = UsdGeom.Mesh.Define(self.stage, "/Face")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        shape = self.stage.DefinePrim("/FaceShape", "BlendShape")
        shape.CreateAttribute("offsets", Sdf.ValueTypeNames.Vector3fArray).Set(
            [(0, 0, 1)])
        shape.CreateAttribute("pointIndices", Sdf.ValueTypeNames.IntArray).Set([2])

        ml = self.builder.new_mover_chain("Face", "/Face.points").add_ml_mover("Ml")
        self.assertIsInstance(ml, rigexec.MlMover)
        ml.set_driver_attributes([dial + ".avars:tx"])
        ml.set_network([1], ["sigmoid"], [], [2.0], [0.0])
        with self.assertRaises(ValueError):
            ml.set_network([1], ["softplus"], [], [2.0], [0.0])
        output = ml.add_morph("brow", "/FaceShape")

        maps = self.builder.add_animated_maps("Wrinkles")
        maps.set_inputs([dial + ".avars:tx"])
        maps.set_meshes(["/Face"])
        value = maps.add_map("raise", [0], [0.0], [1.0], [1.0], [0.0],
                             primvar_name="wrinkleRaise")
        # A slope-0 step row with cut 7: clamped to 1 by default, published
        # as is with clamp_output=False (rigExec:clampOutput authored false).
        capped = maps.add_map("capped", [0], [-1.0], [1.0], [0.0], [7.0])
        step = maps.add_map("step", [0], [-1.0], [1.0], [0.0], [7.0],
                            clamp_output=False)
        clamp_attr = lambda path: self.stage.GetPrimAtPath(  # noqa: E731
            Sdf.Path(path).GetPrimPath()).GetAttribute("rigExec:clampOutput")
        self.assertFalse(clamp_attr(capped).HasAuthoredValue())
        self.assertTrue(clamp_attr(capped).Get())
        self.assertTrue(clamp_attr(step).HasAuthoredValue())
        self.assertFalse(clamp_attr(step).Get())

        interpolator = self.builder.add_pose_interpolator("Swing", dial)
        interpolator.set_solver("interpolative")
        interpolator.set_distance_method("quaternion")
        interpolator.set_kernel("cubic")
        interpolator.set_radius(1.5)
        with self.assertRaises(ValueError):
            interpolator.set_solver("lattice")
        for name, degrees in (("neutral", 0.0), ("bent", 60.0)):
            half = math.radians(degrees) / 2.0
            interpolator.add_pose(name).set_rotation(
                (math.cos(half), 0.0, 0.0, math.sin(half)))

        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        result = rig.evaluate(-1)
        self.assertTrue(result.valid)
        weight = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(result.moved_property(output), weight, places=6)
        points = result.moved_property("/Face.points")
        self.assertAlmostEqual(points[2][2], weight, places=6)
        self.assertAlmostEqual(result.moved_property(value), 0.5, places=6)
        self.assertAlmostEqual(
            result.moved_property("/Face.primvars:wrinkleRaise"), 0.5, places=6)
        self.assertEqual(result.moved_property(capped), 1.0)
        self.assertEqual(result.moved_property(step), 7.0)
        self.assertEqual(result.moved_property("/Face.primvars:step"), 7.0)
        self.assertAlmostEqual(
            result.moved_property("/Rig/PoseInterpolators/Swing/neutral.outputs:weight"),
            1.0, places=6)

    def test_wrinkle_authoring_and_evaluation(self):
        width = 5
        rest = [(0.25 * x, 0.25 * y, 0.0)
                for y in range(width) for x in range(width)]
        posed = [(0.65 * x, y, z) for x, y, z in rest]
        mesh = UsdGeom.Mesh.Define(self.stage, "/Cloth")
        mesh.CreatePointsAttr(posed)
        mesh.CreateFaceVertexCountsAttr([4] * ((width - 1) ** 2))
        mesh.CreateFaceVertexIndicesAttr([
            index for y in range(width - 1) for x in range(width - 1)
            for index in (y * width + x, y * width + x + 1,
                          (y + 1) * width + x + 1, (y + 1) * width + x)])
        mover = self.builder.new_mover_chain("Wrinkles").add_wrinkle_mover(
            "Detail", default_weight=0.5, target="/Cloth.points")
        self.assertIsInstance(mover, rigexec.WrinkleMover)
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(prim.GetTypeName(), "RigExecWrinkleMover")
        self.assertEqual(_targets(prim.GetRelationship("rigExec:moves")),
                         ["/Cloth.points"])
        defaults = {
            "iterations": 80, "topology": "cloth", "neighborDistance": 2,
            "restLengthScale": 1.0, "stretchStiffness": 1.0,
            "compressionStiffness": 1.0, "bendStiffness": 0.1,
            "maxDisplacement": 0.2, "pinBorders": True,
            "tangentPlaneCollisions": True, "tangentPlaneInset": 0.0,
            "wrinkleScale": 1.0, "smoothingIterations": 0,
        }
        for name, expected in defaults.items():
            attr = prim.GetAttribute("inputs:" + name)
            self.assert_api_property(attr)
            if isinstance(expected, float):
                self.assertAlmostEqual(attr.Get(), expected)
            else:
                self.assertEqual(attr.Get(), expected)
        for name in ("restPoints", "pinPoints"):
            attr = prim.GetAttribute("inputs:" + name)
            self.assert_api_property(attr)
            self.assertEqual(attr.GetVariability(), Sdf.VariabilityUniform)
            self.assertEqual(list(attr.Get()), [])
        self.assertEqual(prim.GetAttribute("inputs:topology").GetVariability(),
                         Sdf.VariabilityUniform)
        mover.set_rest_points(rest)
        mover.set_iterations(80)
        mover.set_topology("surfaceStruts")
        self.assertEqual(prim.GetAttribute("inputs:topology").Get(), "surfaceStruts")
        mover.set_topology("cloth")
        mover.set_neighbor_distance(2)
        mover.set_rest_length_scale(1.0)
        mover.set_stretch_stiffness(1.0)
        mover.set_compression_stiffness(1.0)
        mover.set_bend_stiffness(0.1)
        mover.set_max_displacement(0.2)
        mover.set_pin_borders(True)
        mover.set_pin_points([12])
        mover.set_tangent_plane_collisions(True)
        mover.set_tangent_plane_inset(0.0)
        mover.set_wrinkle_scale(2.0)
        mover.set_smoothing_iterations(1)
        self.assertEqual(list(prim.GetAttribute("inputs:pinPoints").Get()), [12])
        self.assertEqual(prim.GetAttribute("inputs:wrinkleScale").Get(), 2.0)
        self.assertEqual(prim.GetAttribute("inputs:smoothingIterations").Get(), 1)
        original = self.stage.GetRootLayer().ExportToString()
        invalid_values = (
            (mover.set_rest_points, [(float("nan"), 0, 0)]),
            (mover.set_iterations, -1),
            (mover.set_iterations, 1001),
            (mover.set_topology, "unsupported"),
            (mover.set_neighbor_distance, 0),
            (mover.set_neighbor_distance, 9),
            (mover.set_rest_length_scale, 0.0),
            (mover.set_rest_length_scale, float("inf")),
            (mover.set_stretch_stiffness, -0.1),
            (mover.set_stretch_stiffness, float("nan")),
            (mover.set_compression_stiffness, 1.1),
            (mover.set_compression_stiffness, float("inf")),
            (mover.set_bend_stiffness, -0.1),
            (mover.set_bend_stiffness, float("nan")),
            (mover.set_max_displacement, -0.1),
            (mover.set_max_displacement, float("inf")),
            (mover.set_pin_points, [-1]),
            (mover.set_pin_points, [1, 1]),
            (mover.set_tangent_plane_inset, -0.1),
            (mover.set_tangent_plane_inset, float("nan")),
            (mover.set_wrinkle_scale, -0.1),
            (mover.set_wrinkle_scale, float("inf")),
            (mover.set_smoothing_iterations, -1),
            (mover.set_smoothing_iterations, 101),
        )
        for method, invalid in invalid_values:
            with self.subTest(method=method.__name__, value=invalid):
                with self.assertRaises(ValueError):
                    method(invalid)
                self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        result = rig.evaluate(-1)
        self.assertTrue(result.valid)
        points = result.moved_property("/Cloth.points")
        self.assertGreater(max(point[2] for point in points), 1e-5)
        for index, (actual, incoming) in enumerate(zip(points, posed)):
            displacement = (Gf.Vec3f(*actual) - Gf.Vec3f(*incoming)).GetLength()
            self.assertLessEqual(displacement, 0.1 + 1e-6)
            self.assertGreaterEqual(actual[2], -1e-6)
            x, y = index % width, index // width
            if x in (0, width - 1) or y in (0, width - 1) or index == 12:
                self.assertLess(displacement, 1e-6)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        mover.set_default_weight(0.0)
        result = rig.evaluate(-1)
        self.assertTrue(result.valid)
        for actual, expected in zip(result.moved_property("/Cloth.points"), posed):
            self.assertLess((Gf.Vec3f(*actual) - Gf.Vec3f(*expected)).GetLength(), 1e-6)

    def test_cloth_authoring_and_evaluation(self):
        width = 5
        # A horizontal sheet pinned along one edge: the rest swings down.
        rest = [(4.0 * x, 40.0, 4.0 * y)
                for y in range(width) for x in range(width)]
        mesh = UsdGeom.Mesh.Define(self.stage, "/Curtain")
        mesh.CreatePointsAttr(rest)
        mesh.CreateFaceVertexCountsAttr([4] * ((width - 1) ** 2))
        mesh.CreateFaceVertexIndicesAttr([
            index for y in range(width - 1) for x in range(width - 1)
            for index in (y * width + x, y * width + x + 1,
                          (y + 1) * width + x + 1, (y + 1) * width + x)])
        mover = self.builder.new_mover_chain("Cloth").add_cloth_mover(
            "Curtain", target="/Curtain.points")
        self.assertIsInstance(mover, rigexec.ClothMover)
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(prim.GetTypeName(), "RigExecClothMover")
        defaults = {
            "rigExec:windowFrames": 16, "rigExec:maxWindowFrames": 64,
            "rigExec:substeps": 10,
            "rigExec:iterations": 1, "rigExec:tethers": True,
            "rigExec:tetherSlack": 0.05, "rigExec:frameRate": 0.0,
            "inputs:stretchCompliance": 0.0, "inputs:bendCompliance": 0.001,
            "inputs:damping": 2.0, "inputs:attract": 0.0,
            "inputs:thickness": 0.5, "inputs:collisionDepth": 2.0,
            "inputs:friction": 0.3,
        }
        for name, expected in defaults.items():
            attr = prim.GetAttribute(name)
            self.assert_api_property(attr)
            if isinstance(expected, float):
                self.assertAlmostEqual(attr.Get(), expected, places=6)
            else:
                self.assertEqual(attr.Get(), expected)
        for name in ("rigExec:windowFrames", "rigExec:maxWindowFrames", "rigExec:substeps",
                     "rigExec:pinWeights"):
            self.assertEqual(prim.GetAttribute(name).GetVariability(),
                             Sdf.VariabilityUniform)
        mover.set_pin_weights([1.0 if index < width else 0.0
                               for index in range(width * width)])
        mover.set_window_frames(12)
        mover.set_max_window_frames(48)
        mover.set_substeps(8)
        mover.set_iterations(2)
        mover.set_tethers(True)
        mover.set_tether_slack(0.1)
        mover.set_frame_rate(24.0)
        mover.set_stretch_compliance(0.0)
        mover.set_bend_compliance(0.01)
        mover.set_gravity(0.0, -981.0, 0.0)
        mover.set_damping(0.2)
        mover.set_attract(0.0)
        mover.set_thickness(0.5)
        mover.set_collision_depth(1.0)
        mover.set_friction(0.4)
        self.assertEqual(prim.GetAttribute("rigExec:windowFrames").Get(), 12)
        self.assertEqual(prim.GetAttribute("rigExec:maxWindowFrames").Get(), 48)
        self.assertAlmostEqual(prim.GetAttribute("inputs:friction").Get(), 0.4, places=6)
        original = self.stage.GetRootLayer().ExportToString()
        invalid_values = (
            (mover.set_pin_weights, [1.5]),
            (mover.set_pin_weights, [float("nan")]),
            (mover.set_window_frames, 0),
            (mover.set_window_frames, 1025),
            (mover.set_max_window_frames, 0),
            (mover.set_substeps, 0),
            (mover.set_iterations, 65),
            (mover.set_tether_slack, -0.1),
            (mover.set_frame_rate, float("inf")),
            (mover.set_stretch_compliance, -1.0),
            (mover.set_damping, -1.0),
            (mover.set_thickness, float("nan")),
            (mover.set_collision_depth, -1.0),
            (mover.set_friction, -0.1),
        )
        for method, invalid in invalid_values:
            with self.subTest(method=method.__name__, value=invalid):
                with self.assertRaises(ValueError):
                    method(invalid)
                self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        result = rig.evaluate(10.0)
        self.assertTrue(result.valid)
        points = result.moved_property("/Curtain.points")
        # The pinned edge stays; the free edge swings down.
        for index in range(width):
            self.assertLess((Gf.Vec3f(*points[index]) - Gf.Vec3f(*rest[index])).GetLength(), 1e-6)
        self.assertLess(points[-1][1], rest[-1][1] - 5.0)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        mover.set_default_weight(0.0)
        result = rig.evaluate(10.0)
        for actual, expected in zip(result.moved_property("/Curtain.points"), rest):
            self.assertLess((Gf.Vec3f(*actual) - Gf.Vec3f(*expected)).GetLength(), 1e-6)

    def test_cloth_constraint_relationships(self):
        mesh = UsdGeom.Mesh.Define(self.stage, "/Cloth")
        mesh.CreatePointsAttr([(0, 2, 0), (1, 2, 0), (0, 3, 0), (1, 3, 0)])
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 3, 2])
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        uv.Set([(0, 0), (1, 0), (0, 1), (1, 1)])
        mover = self.builder.new_mover_chain("Cloth").add_cloth_mover(
            "Solve", target="/Cloth.points")
        mover.set_rest_shape(mesh.GetPrim())
        mover.set_uv_set(uv.GetAttr())
        mover.set_pin_weights([1, 1, 0, 0])
        a, b = mover.add_binding("A"), mover.add_binding("B")
        a.set_vertices([2])
        b.set_barycentric([1], [(0, 1, 0)])
        b.set_uv([(1, 1)], triangles=[1])
        link = mover.add_constraint("Link", "attachment", "soft")
        link.set_source_binding(a)
        link.set_target_binding(b)
        link.set_strength(0.1, 2.0)
        link.set_force_curve([(0, 1), (100, 0)])
        link.set_compliance(0.001)
        link.set_material_directions(2, 1, 0.5)
        link.set_rest_length(1)
        contact = mover.add_constraint("Contact", "selfCollision", "hard")
        contact.set_contact(0.02, 0.3)
        damping = mover.add_constraint("Damping", "damping")
        damping.set_strength(8, 8)
        paint = mover.add_map("Paint")
        paint.set_values([1, 1, 0.5, 0.5])
        damping.set_map("mask", paint)
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(_targets(prim.GetRelationship("rigExec:constraints")),
                         [link.path, contact.path, damping.path])
        self.assertEqual(_targets(prim.GetRelationship("rigExec:restShape")), ["/Cloth"])
        self.assertEqual(_targets(prim.GetRelationship("rigExec:uvSet")), ["/Cloth.primvars:st"])
        original = self.stage.GetRootLayer().ExportToString()
        for action in (lambda: link.set_strength(2, 1),
                       lambda: link.set_force_curve([(2, 1), (1, 0)]),
                       lambda: link.set_rest_length(-0.5),
                       lambda: paint.set_values([float("nan")]),
                       lambda: a.set_barycentric([0], [(0.5, 0.5, 0.5)]),
                       lambda: link.set_map("unknown", paint)):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        result = rig.evaluate(10)
        self.assertTrue(result.valid)
        self.assertEqual(len(result.moved_property("/Cloth.points")), 4)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)

    def test_harmonics_authoring_and_evaluation(self):
        root = self.builder.add_control("Root")
        tip = self.builder.add_control(
            "Tip", rest_space=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 5, 0, 1],
            parent=root.path)
        tx = self.stage.GetPrimAtPath(root.path).CreateAttribute(
            "avars:tx", Sdf.ValueTypeNames.Double)
        tx.Set(0.0)
        tx.Set(0.0, 1.0)
        tx.Set(10.0, 11.0)
        tx.Set(10.0, 40.0)
        jiggle = self.builder.new_mover_chain("Secondary").add_harmonics_constraint(
            "TipJiggle", target=tip.path)
        self.assertIsInstance(jiggle, rigexec.HarmonicsConstraint)
        prim = self.stage.GetPrimAtPath(jiggle.path)
        self.assertEqual(prim.GetTypeName(), "RigExecHarmonicsConstraint")
        for name, expected in {"rigExec:waves": 5.0, "rigExec:waveLength": 5.0,
                               "rigExec:frequency": 1.0, "inputs:amplitude": 1.0,
                               "inputs:decay": 3.0, "inputs:termination": 0.0}.items():
            self.assertAlmostEqual(prim.GetAttribute(name).Get(), expected)
        jiggle.set_waves(4.0)
        jiggle.set_wave_length(6.0)
        jiggle.set_frequency(1.0)
        jiggle.set_ignore_first_frame(True)
        jiggle.set_match_velocity(True)
        jiggle.set_amplitude(1.5)
        jiggle.set_axis_amplitude(1.0, 0.0, 1.0)
        jiggle.set_decay(2.0)
        jiggle.set_termination(0.1)
        jiggle.set_space(root.path)
        self.assertEqual(_targets(prim.GetRelationship("rigExec:space")), [str(root.path)])
        jiggle.set_space(None)
        self.assertEqual(_targets(prim.GetRelationship("rigExec:space")), [])
        original = self.stage.GetRootLayer().ExportToString()
        for method, invalid in ((jiggle.set_waves, 0.0), (jiggle.set_wave_length, -1.0),
                                (jiggle.set_frequency, float("nan")),
                                (jiggle.set_decay, -1.0), (jiggle.set_termination, 1.0),
                                (jiggle.set_amplitude, float("inf"))):
            with self.subTest(method=method.__name__, value=invalid):
                with self.assertRaises(ValueError):
                    method(invalid)
                self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)
        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        # After the ramp stops at frame 11 the tip overshoots and rings.
        overshoot = 0.0
        for frame in range(12, 30):
            result = rig.evaluate(float(frame))
            self.assertTrue(result.valid)
            origin = result.control_frame(str(tip.path)).origin
            overshoot = max(overshoot, abs(origin[0] - 10.0))
            self.assertAlmostEqual(origin[1], 5.0, places=9)
        self.assertGreater(overshoot, 1e-3)

    def test_single_chain_ik_authors_the_complete_joint_write_set(self):
        root = self.builder.add_joint("Root")
        middle = self.builder.add_joint("Middle", parent_joint=root)
        end = self.builder.add_joint("End", parent_joint=middle)
        effector = self.builder.add_control("Effector")
        pole = self.builder.add_control("Pole")
        move_handles = [root, middle, end]
        move_paths = [root.path, middle.path, end.path]

        chain = self.builder.new_mover_chain("Ik")
        add_ik = self.require_method(
            chain, "add_single_chain_ik_constraint")
        # The coarse form derives the complete inclusive chain from the joint
        # namespace; callers should not have to restate its write set.
        ik = add_ik("Solve", root, end, effector, [pole])

        prim = self.stage.GetPrimAtPath(ik.path)
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:moves")), move_paths)
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:firstJoint")), [root.path])
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:endJoint")), [end.path])
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:effector")), [effector.path])
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:poleVectorObjects")),
            [pole.path])

        # The explicit form remains available for validation-heavy importers.
        explicit = add_ik(
            "SolveExplicit", root, end, effector, moves=move_handles)
        explicit_prim = self.stage.GetPrimAtPath(explicit.path)
        self.assertEqual(
            _targets(explicit_prim.GetRelationship("rigExec:moves")),
            move_paths)

    def test_blend_inputs_are_independent_and_node_graph_backed(self):
        self._make_points("/Base")
        self._make_points("/SmileTarget")
        self._make_points("/FrownTarget")

        add_blend_input = self.require_method(self.builder, "add_blend_input")
        smile = add_blend_input("Smile", 0.25)
        frown = add_blend_input("Frown", 0.75)
        self.assertNotEqual(smile.path, frown.path)

        smile_sample = smile.add_sample("Full", 1.0)
        smile_sample.set_target_points("/SmileTarget.points")
        frown_sample = frown.add_sample("Full", 1.0)
        frown_sample.set_target_points("/FrownTarget.points")

        chain = self.builder.new_mover_chain("Shapes")
        mover = chain.add_blend_shape_mover(
            "Face", target="/Base.points")
        set_blend_inputs = self.require_method(mover, "set_blend_inputs")
        set_blend_inputs([smile, frown])

        mover_prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(
            _targets(mover_prim.GetRelationship("rigExec:blendInputs")),
            [smile.path, frown.path])

        smile_prim = self.stage.GetPrimAtPath(smile.path)
        frown_prim = self.stage.GetPrimAtPath(frown.path)
        self.assertEqual(
            _targets(smile_prim.GetRelationship("rigExec:samples")),
            [smile_sample.path])
        self.assertEqual(
            _targets(frown_prim.GetRelationship("rigExec:samples")),
            [frown_sample.path])

        for path in (
                smile.path, frown.path, smile_sample.path, frown_sample.path):
            with self.subTest(path=path):
                self.assertIn(
                    "NodeGraphNodeAPI",
                    _applied_schema_names(self.stage.GetPrimAtPath(path)))

    def test_curve_mover_accepts_plural_driver_frames_and_metadata_phase(self):
        self._make_points("/Driven")
        driver = UsdGeom.BasisCurves.Define(self.stage, "/Driver")
        driver.CreatePointsAttr([
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (3.0, 0.0, 0.0),
        ])
        driver.CreateCurveVertexCountsAttr([4])
        frame_a = self.builder.add_control("FrameA")
        frame_b = self.builder.add_control("FrameB")

        chain = self.builder.new_mover_chain("Curves")
        add_curve_mover = self.require_method(chain, "add_curve_mover")
        mover = add_curve_mover(
            "Deform",
            "/Driver",
            [frame_a, frame_b],
            target="/Driven.points",
            read_phase="preceding")

        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:moves")),
            ["/Driven.points"])
        self.assertEqual(
            _targets(prim.GetRelationship("rigExec:driverFrames")),
            [frame_a.path, frame_b.path])
        self.assertEqual(
            prim.GetRelationship("rigExec:driverCurve").GetMetadata(
                "rigExecReadPhase"),
            "preceding")
        mover.set_read_phase("final")
        self.assertEqual(
            prim.GetRelationship("rigExec:driverCurve").GetMetadata(
                "rigExecReadPhase"),
            "final")
        self.assertFalse(prim.HasProperty("rigExec:driverCurveReadPhase"))
        mover.set_read_phase("rigExec:driverCurve", "base")
        self.assertEqual(
            prim.GetRelationship("rigExec:driverCurve").GetMetadata(
                "rigExecReadPhase"),
            "base")

        single = add_curve_mover(
            "SingleFrame", driver, frame_a.path,
            target="/Driven.points")
        self.assertEqual(
            _targets(self.stage.GetPrimAtPath(single.path).GetRelationship(
                "rigExec:driverFrames")),
            [frame_a.path])


    def test_patch_mover_authoring_and_evaluation(self):
        patch = UsdGeom.NurbsPatch.Define(self.stage, "/Patch")
        patch.CreateUVertexCountAttr().Set(2)
        patch.CreateVVertexCountAttr().Set(2)
        patch.CreateUOrderAttr().Set(2)
        patch.CreateVOrderAttr().Set(2)
        patch.CreateUKnotsAttr().Set([0.0, 0.0, 1.0, 1.0])
        patch.CreateVKnotsAttr().Set([0.0, 0.0, 1.0, 1.0])
        patch.CreatePointsAttr().Set([
            Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(10.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 20.0, 0.0), Gf.Vec3f(10.0, 20.0, 0.0),
        ])
        uvs = UsdGeom.Points.Define(self.stage, "/UVs")
        uvs.CreatePointsAttr().Set([Gf.Vec3f(0.25, 0.5, 0.0)])
        driven = UsdGeom.Points.Define(self.stage, "/Driven")
        driven.CreatePointsAttr().Set([Gf.Vec3f(0.0, 0.0, 0.0)])

        ctl = self.builder.add_control("UvCtl")
        ctl.set_avar_translation(0.5, 0.25, 0.0)

        target_chain = self.builder.new_mover_chain("TargetChain", "/Driven.points")
        mover = target_chain.add_patch_mover(
            "Stick", "/Patch", "/UVs", "/Driven.points",
            patch_read_phase="base", uv_points_read_phase="final")
        self.assertIsInstance(mover, rigexec.PatchMover)
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual( _targets(prim.GetRelationship("rigExec:patch")), ["/Patch"])
        self.assertEqual( _targets(prim.GetRelationship("rigExec:uvPoints")), ["/UVs"])
        self.assertEqual(
            prim.GetRelationship("rigExec:uvPoints").GetMetadata("rigExecReadPhase"),
            "final")

        uv_chain = self.builder.new_mover_chain("UvChain", "/UVs.points")
        uv_weight = self.builder.add_static_weight("UvW", "/UVs.points", [1.0])
        uv_chain.add_matrix_mover("DriveUv", ctl.path, uv_weight.path, "/UVs.points")

        rig = rigexec.Rig(self.stage, self.builder.root_path)
        rig.compile()
        pose = rig.evaluate(-1)
        self.assertTrue(pose.valid)
        pts = pose.moved_property("/Driven.points")
        self.assertAlmostEqual(pts[0][0], 7.5, places=5)
        self.assertAlmostEqual(pts[0][1], 15.0, places=5)
        self.assertAlmostEqual(pts[0][2], 0.0, places=5)

    def test_patch_mover_uv_shapes(self):
        # The bilinear patch maps (u, v) to (10 u, 20 v).
        patch = UsdGeom.NurbsPatch.Define(self.stage, "/Patch")
        patch.CreateUVertexCountAttr().Set(2)
        patch.CreateVVertexCountAttr().Set(2)
        patch.CreateUOrderAttr().Set(2)
        patch.CreateVOrderAttr().Set(2)
        patch.CreateUKnotsAttr().Set([0.0, 0.0, 1.0, 1.0])
        patch.CreateVKnotsAttr().Set([0.0, 0.0, 1.0, 1.0])
        patch.CreatePointsAttr().Set([
            Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(10.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 20.0, 0.0), Gf.Vec3f(10.0, 20.0, 0.0),
        ])
        UsdGeom.Points.Define(self.stage, "/UVs").CreatePointsAttr().Set(
            [Gf.Vec3f(0.25, 0.5, 0.0)])
        UsdGeom.Points.Define(self.stage, "/SmileUVs").CreatePointsAttr().Set(
            [Gf.Vec3f(0.75, 0.5, 0.0)])
        UsdGeom.Points.Define(self.stage, "/OpenUVs").CreatePointsAttr().Set(
            [Gf.Vec3f(0.25, 0.0, 0.0)])
        UsdGeom.Points.Define(self.stage, "/Driven").CreatePointsAttr().Set(
            [Gf.Vec3f(0.0, 0.0, 0.0)])
        ctl = self.builder.add_control("Mouth")
        control = self.stage.GetPrimAtPath(ctl.path)
        control.CreateAttribute("avars:smile", Sdf.ValueTypeNames.Float).Set(0.5)
        control.CreateAttribute("avars:open", Sdf.ValueTypeNames.Double).Set(1.0)

        chain = self.builder.new_mover_chain("TargetChain", "/Driven.points")
        mover = chain.add_patch_mover(
            "Stick", "/Patch", "/UVs", "/Driven.points")
        mover.set_uv_shapes(["/SmileUVs", "/OpenUVs"])
        sources = [str(ctl.path) + ".avars:smile", str(ctl.path) + ".avars:open"]
        mover.connect_uv_weights(sources)
        prim = self.stage.GetPrimAtPath(mover.path)
        self.assertEqual(_targets(prim.GetRelationship("rigExec:uvShapes")),
                         ["/SmileUVs", "/OpenUVs"])
        self.assertEqual(
            [str(p) for p in prim.GetAttribute("inputs:uvWeights").GetConnections()],
            sources)

        def driven():
            rig = rigexec.Rig(self.stage, self.builder.root_path)
            rig.compile()
            pose = rig.evaluate(-1)
            self.assertTrue(pose.valid)
            return pose.moved_property("/Driven.points")[0]

        # The shapes add: uv = (0.25, 0.5) + 0.5 (0.5, 0) + 1.0 (0, -0.5)
        # = (0.5, 0.0).
        pts = driven()
        self.assertAlmostEqual(pts[0], 5.0, places=5)
        self.assertAlmostEqual(pts[1], 0.0, places=5)

        # Unconnected, the authored array is the weights:
        # uv = (0.25, 0.5) + 1.0 (0.5, 0) + 0.5 (0, -0.5) = (0.75, 0.25).
        mover.connect_uv_weights([])
        mover.set_uv_weights([1.0, 0.5])
        self.assertFalse(prim.GetAttribute("inputs:uvWeights").HasAuthoredConnections())
        pts = driven()
        self.assertAlmostEqual(pts[0], 7.5, places=5)
        self.assertAlmostEqual(pts[1], 5.0, places=5)

    def test_failed_add_removes_the_partially_authored_prim(self):
        self._make_points("/Driven")
        weight = self.builder.add_static_weight(
            "Weight", "/Driven.points", [1.0])
        chain = self.builder.new_mover_chain("Failures")
        expected_path = chain.scope_path + "/Broken"

        with self.assertRaises((ValueError, RuntimeError)):
            chain.add_matrix_mover(
                "Broken", "", weight.path, "/Driven.points")
        self.assertFalse(self.stage.GetPrimAtPath(expected_path))

        invalid_path = chain.scope_path + "/InvalidPath"
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            chain.add_float_math_mover(
                "InvalidPath", "add", 1.0, target="not/a/USD/path?")
        self.assertFalse(self.stage.GetPrimAtPath(invalid_path))

        invalid_smooth_weight = chain.scope_path + "/InvalidSmoothWeight"
        with self.assertRaises(ValueError):
            chain.add_smooth_mover("InvalidSmoothWeight", default_weight=2.0)
        self.assertFalse(self.stage.GetPrimAtPath(invalid_smooth_weight))

        invalid_float_weight = chain.scope_path + "/InvalidFloatWeight"
        with self.assertRaises(ValueError):
            chain.add_float_math_mover(
                "InvalidFloatWeight", "add", 1.0,
                default_weight=float("nan"))
        self.assertFalse(self.stage.GetPrimAtPath(invalid_float_weight))

        removed_control = self.builder.add_control("RemovedProvider")
        removed_prim = self.stage.GetPrimAtPath(removed_control.path)
        self.stage.RemovePrim(removed_control.path)
        removed_path = chain.scope_path + "/RemovedProvider"
        with self.assertRaises(ValueError):
            chain.add_matrix_mover(
                "RemovedProvider", removed_prim, weight,
                target="/Driven.points")
        self.assertFalse(self.stage.GetPrimAtPath(removed_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
