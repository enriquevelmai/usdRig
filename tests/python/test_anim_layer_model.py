#!/usr/bin/env python
"""
Headless test for plugin/rigExecUsdview/animLayerModel.py: a rig's
animation layer stack as RigExecAnimLayer prims and float math movers --
creating it, keys routed to a layer and solved so the blend shows the
keyed value, replace and combine (add and multiply), influence set and
keyed, mute, solo and lock, a full-influence replace layer blocking keys
below it, a replace layer taking in the animation below it, merge down,
undo of keys and of structure, export, and what the usdview readers are
handed.

The blend computed here is the evaluator's (test_anim_layer_engine.py
checks the two against each other). Everything here runs on an in-memory
stage -- no Qt, no usdview, no evaluator.

Usage: test_anim_layer_model.py [schema resources dir]
"""
import os
import shutil
import sys
import tempfile

# Sibling module: this script's own directory is sys.path[0]. It must run
# before the pxr import so pxr resolves from the configured USD install.
import rigexec_test_env

rigexec_test_env.SetupPluginTest()

from pxr import Plug, Sdf, Usd  # noqa: E402

import animLayerMath as alm  # noqa: E402
import animLayerModel as model  # noqa: E402
import animLayerScrub  # noqa: E402
import graphModel as gm  # noqa: E402
import rigExecUndo  # noqa: E402

RIG = Sdf.Path("/Asset/Rig")
CTRL = Sdf.Path("/Asset/Rig/Controls/Ctrl")
TX = CTRL.AppendProperty("avars:tx")
TY = CTRL.AppendProperty("avars:ty")
TZ = CTRL.AppendProperty("avars:tz")
SX = CTRL.AppendProperty("avars:sx")
ORDER = CTRL.AppendProperty("avars:rotationOrder")
WIRED = CTRL.AppendProperty("avars:wired")
OTHER = Sdf.Path("/Asset/Other")


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _Close(a, b, tol=1e-5):
    return a is not None and b is not None and abs(a - b) <= tol


def _Raises(kind, fn, message):
    try:
        fn()
    except kind:
        return
    raise AssertionError(message)


def _Stage():
    """A rig with one control, a second rig, a frame range, and usdview's
    session layer as the edit target. avars:tz is keyed in the file."""
    fileLayer = Sdf.Layer.CreateAnonymous("rig.usda")
    fileLayer.ImportFromString('''#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 10
)
def Xform "Asset"
{
    def RigExecRoot "Rig"
    {
        def Scope "Controls"
        {
            def RigExecControl "Ctrl"
            {
                double avars:tx = 0
                double avars:ty = 0
                double avars:tz = 0
                double avars:tz.timeSamples = {
                    1: 0,
                    10: 9,
                }
                double avars:sx = 1
                double avars:rotationOrder = 0
                double avars:wired = 0
                double avars:wired.connect = </Asset/Rig/Math.outputs:result>
            }
        }
    }
    def RigExecRoot "Other"
    {
    }
}
''')
    stage = Usd.Stage.Open(fileLayer)
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    return stage


def _Attr(stage, path):
    return stage.GetAttributeAtPath(path)


def _Key(stage, path, value, time):
    """Key through the route the avar editor and the gizmo take; returns
    the warning, or None."""
    routed = model.RoutedWrites(_Attr(stage, path), value, Usd.TimeCode(time))
    _Check(routed is not None, "a stack routes the key on %s" % path)
    writes, warning = routed
    # The gizmo and the avar editor run the writes inside one change
    # block, so nothing they do may recompose the stage.
    with Sdf.ChangeBlock():
        for write in writes:
            write()
    return warning()


def _Shown(stack, path, time):
    return stack.Evaluate(path, Usd.TimeCode(time))


def _Mover(stack, key, path):
    return stack.Layer(key).Movers().get(path)


def TestChannelKind():
    names = Sdf.ValueTypeNames
    _Check(model.ChannelKind("avars:tx", names.Double) == alm.KIND_ADD,
           "a translate avar adds")
    _Check(model.ChannelKind("avars:rz", names.Float) == alm.KIND_ADD,
           "an Euler avar adds")
    _Check(model.ChannelKind("avars:sx", names.Double) == alm.KIND_MULTIPLY,
           "a scale avar multiplies")
    _Check(model.ChannelKind("avars:rotationOrder", names.Double) ==
           alm.KIND_STEP, "the rotation order steps")
    _Check(model.ChannelKind("avars:pick", names.Token) == alm.KIND_STEP,
           "a token steps")
    _Check(model.ChannelKind("avars:list", names.DoubleArray) ==
           alm.KIND_STEP, "an array steps")
    _Check(model.Operation(alm.BLEND_REPLACE, alm.KIND_ADD) == "blend",
           "replace blends")
    _Check(model.Operation(alm.BLEND_COMBINE, alm.KIND_ADD) == "add",
           "combine adds")
    _Check(model.Operation(alm.BLEND_COMBINE, alm.KIND_MULTIPLY) ==
           "multiply", "combine multiplies a scale")


def TestLayerable():
    stage = _Stage()
    _Check(model.Layerable(_Attr(stage, TX)), "a control avar is layerable")
    _Check(not model.Layerable(_Attr(stage, ORDER)),
           "the rotation order is not")
    _Check(not model.Layerable(_Attr(stage, WIRED)),
           "a connected avar is not: its movers would fight the wire")
    xform = stage.DefinePrim("/Asset/Loose", "Xform")
    loose = xform.CreateAttribute("avars:tx", Sdf.ValueTypeNames.Double)
    _Check(not model.Layerable(loose), "an avar off a control is not")


def TestNoStackNoRouting():
    stage = _Stage()
    _Check(model.RoutedWrites(_Attr(stage, TX), 1.0, Usd.TimeCode(1))
           is None, "no stack, no routing")
    _Check(model.Find(stage) is None, "no stack found")
    _Check(model.LayeredValue(_Attr(stage, TX), Usd.TimeCode(1)) is None,
           "no stack, nothing layered")


def TestCreate():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    scope = stage.GetPrimAtPath(RIG.AppendChild(model.SCOPE_NAME))
    _Check(scope and scope.GetTypeName() == "Scope", "the scope is made")
    layers = stack.Layers()
    _Check([l.key for l in layers] == [model.BASE_NAME], "one Base layer")
    base = layers[0]
    _Check(base.prim.GetTypeName() == model.LAYER_TYPE,
           "a RigExecAnimLayer")
    _Check(base.blend == alm.BLEND_REPLACE, "Base replaces")
    _Check(_Close(base.influence, 1.0), "at full influence")
    _Check(stack.ActiveKey() == model.BASE_NAME, "Base is active")
    _Check(model.Find(stage, TX).rigPath == RIG,
           "found from an avar of the rig")
    _Check(model.Find(stage, OTHER) is None, "the other rig has no stack")
    _Check(model.Create(stage, RIG).rigPath == RIG, "Create is idempotent")
    _Check(stage.GetSessionLayer().GetPrimAtPath(scope.GetPath()),
           "authored in the edit target")
    _Raises(ValueError, lambda: model.Create(stage, CTRL),
            "only a rig root takes a stack")


def TestKeyReplace():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Check(_Key(stage, TX, 5.0, 3) is None, "keyed")
    mover = _Mover(stack, model.BASE_NAME, TX)
    _Check(mover is not None, "Base has a tx mover")
    _Check(mover.GetTypeName() == model.MOVER_TYPE, "a float math mover")
    _Check(model.MOVER_API in mover.GetAppliedSchemas(), "with MoverAPI")
    _Check(mover.GetAttribute(model.OPERATION).Get() == "blend",
           "replace blends")
    _Check(mover.GetAttribute(model.WEIGHT).GetConnections() ==
           [stack.Layer(model.BASE_NAME).path.AppendProperty(
               model.INFLUENCE)], "its envelope is the layer's influence")
    _Check(mover.GetRelationship(model.MOVES).GetTargets() == [TX],
           "it moves tx")
    _Check(mover.GetName() == "Controls_Ctrl__tx", "named for the channel")
    _Check(_Close(_Shown(stack, TX, 3), 5.0), "the blend shows the key")
    _Check(_Close(_Attr(stage, TX).Get(Usd.TimeCode(3)), 0.0),
           "the avar's own value is untouched: it is the base")
    _Check(_Close(model.LayeredValue(_Attr(stage, TX), Usd.TimeCode(3)),
                  5.0), "the readers are handed the blend")
    _Check(model.LayeredValue(_Attr(stage, TY), Usd.TimeCode(3)) is None,
           "an avar no layer animates reads as itself")
    _Check(model.RoutedWrites(_Attr(stage, TX), 1.0, Usd.TimeCode.Default())
           is None, "a default is not routed")
    _Check(model.RoutedWrites(_Attr(stage, ORDER), 1.0, Usd.TimeCode(1))
           is None, "a step avar is not routed")


def TestReplaceTakesInTheAnimationBelow():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TZ, 20.0, 5)
    valueAttr = _Mover(stack, model.BASE_NAME, TZ).GetAttribute(model.VALUE)
    times = model._Times(valueAttr)
    _Check(times == [1.0, 5.0, 10.0],
           "the shot's keys are taken in around the new one: %s" % times)
    _Check(_Close(_Shown(stack, TZ, 1), 0.0), "frame 1 unchanged")
    _Check(_Close(_Shown(stack, TZ, 10), 9.0), "frame 10 unchanged")
    _Check(_Close(_Shown(stack, TZ, 5), 20.0), "frame 5 keyed")


def TestCombine():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 5.0, 3)
    fix = stack.AddLayer("Fix")
    _Check(stack.ActiveKey() == fix, "a new layer is active")
    _Check(stack.Layer(fix).blend == alm.BLEND_COMBINE, "and combines")
    _Check([l.key for l in stack.Layers()] == [model.BASE_NAME, fix],
           "on top")
    _Check(stage.GetPrimAtPath(stack.scopePath).GetChildrenNames()[0] ==
           fix, "the top layer is the scope's first child")
    _Key(stage, TX, 7.0, 3)
    mover = _Mover(stack, fix, TX)
    _Check(mover.GetAttribute(model.OPERATION).Get() == "add",
           "combine adds")
    _Check(_Close(mover.GetAttribute(model.VALUE).Get(Usd.TimeCode(3)),
                  2.0), "the layer holds the difference")
    _Check(_Close(_Shown(stack, TX, 3), 7.0), "the blend shows the key")
    _Key(stage, SX, 3.0, 3)
    mover = _Mover(stack, fix, SX)
    _Check(mover.GetAttribute(model.OPERATION).Get() == "multiply",
           "combine multiplies a scale")
    _Check(_Close(_Shown(stack, SX, 3), 3.0), "scale keyed")
    stack.SetLayerSettings(fix, blend=alm.BLEND_REPLACE)
    _Check(_Mover(stack, fix, TX).GetAttribute(model.OPERATION).Get() ==
           "blend", "a blend change re-authors the movers")


def TestTrailTangentsThroughLayers():
    from pxr import Gf
    import motionTrailTangents as tangents
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 0.0, 1)
    _Key(stage, TX, 10.0, 9)
    fix = stack.AddLayer("Fix", settings=dict(blend=alm.BLEND_COMBINE))
    stack.SetLayerSettings(fix, influence=0.5)
    _Key(stage, TX, 0.0, 1)
    _Key(stage, TX, 4.0, 5)
    _Key(stage, TX, 0.0, 9)
    curvePath, spline, layered = tangents._Curve(stage, TX)
    _Check(layered and curvePath is not None and
           spline.GetKnot(5.0) is not None,
           "a layered avar's handles edit the active layer's curve")
    gain, offsetIn, offsetOut = tangents._LayerBlend(stage, TX, curvePath,
                                                     spline, 5.0)
    _Check(_Close(gain, 0.5), "a half-influence combine layer: %r" % gain)
    key = tangents.KeyTangents(
        CTRL, 5.0, Gf.Vec3d(0, 0, 0), [(curvePath, spline), (None, None),
                                       (None, None)], Gf.Matrix4d(1.0), 1.0,
        4.0, 4.0, [(gain, offsetIn, offsetOut), (1.0, 0.0, 0.0),
                   (1.0, 0.0, 0.0)])
    step = 1e-3
    shown = (_Shown(stack, TX, 5.0 + step) - _Shown(stack, TX, 5.0)) / step
    _Check(_Close(key.Slopes("out")[0], shown, 1e-3),
           "the handle shows the blended slope: %r vs %r"
           % (key.Slopes("out")[0], shown))
    edited = key.Drag("out", key.Velocity("out"),
                      Gf.Vec3d(3.0 * 4.0 / 3.0, 0, 0))
    tangents.Commit(stage, edited, None, tangents.DRAG_LABEL)
    after = (_Shown(stack, TX, 5.0 + step) - _Shown(stack, TX, 5.0)) / step
    _Check(_Close(after, shown + 3.0, 1e-2),
           "a drag lands the blended slope where the handle went: %r vs %r"
           % (after, shown + 3.0))


def TestPredictKeyMatchesTheKey():
    times = [1, 2, 3, 4, 6, 8, 10]
    for blend in (alm.BLEND_COMBINE, alm.BLEND_REPLACE):
        for first in (True, False):
            stage = _Stage()
            stack = model.Create(stage, RIG)
            _Key(stage, TX, 5.0, 3)
            _Key(stage, TX, 1.0, 8)
            fix = stack.AddLayer("Fix", settings=dict(blend=blend))
            stack.SetInfluence(fix, 0.0, Usd.TimeCode(1))
            stack.SetInfluence(fix, 1.0, Usd.TimeCode(6))
            if not first:
                _Key(stage, TX, 4.0, 8)
            attr = _Attr(stage, TX)
            before = stage.GetSessionLayer().ExportToString()
            predicted = stack.PredictKey(attr, 9.0, 4, times)
            _Check(model.LayerStackFor(attr) is not None,
                   "a layered avar has a stack")
            _Check(stage.GetSessionLayer().ExportToString() == before,
                   "predicting authors nothing")
            _Key(stage, TX, 9.0, 4)
            keyed = [_Shown(stack, TX, t) for t in times]
            _Check(predicted is not None and
                   all(_Close(p, k) for p, k in zip(predicted, keyed)),
                   "%s, first key %s: the prediction is the key: %s vs %s"
                   % (blend, first, predicted, keyed))
    stage = _Stage()
    stack = model.Create(stage, RIG)
    fix = stack.AddLayer("Fix")
    stack.SetInfluence(fix, 0.0)
    _Check(stack.PredictKey(_Attr(stage, TX), 3.0, 2, [1, 2]) is None,
           "a key the stack refuses predicts nothing")


def TestInfluence():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 5.0, 3)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 7.0, 3)
    stack.SetInfluence(fix, 0.5)
    _Check(_Close(_Shown(stack, TX, 3), 6.0), "half the difference")
    stack.SetInfluence(fix, 0.0, Usd.TimeCode(1))
    stack.SetInfluence(fix, 1.0, Usd.TimeCode(10))
    layer = stack.Layer(fix)
    _Check(layer.InfluenceAnimated(), "the influence is keyed")
    _Check(_Close(layer.Influence(1), 0.0) and
           _Close(layer.Influence(10), 1.0), "at its keys")
    _Raises(ValueError, lambda: stack.SetInfluence(fix, 0.3),
            "a keyed influence takes no default")
    warning = _Key(stage, TX, 9.0, 1)
    _Check(warning and "influence" in warning,
           "no key where the layer has no influence: %r" % warning)
    _Key(stage, TX, 9.0, 10)
    _Check(_Close(_Shown(stack, TX, 10), 9.0),
           "a key at full influence shows")
    stack.ClearInfluenceKeys(fix, 10)
    layer = stack.Layer(fix)
    _Check(not layer.InfluenceAnimated(), "keys cleared")
    _Check(_Close(layer.influence, 1.0), "keeping the value at frame 10")


def TestMuteSoloLock():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 5.0, 3)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 7.0, 3)
    stack.SetLayerSettings(fix, mute=True)
    enabled = _Mover(stack, fix, TX).GetAttribute(model.ENABLED)
    _Check(enabled.Get() is False, "a muted layer's movers are disabled")
    _Check(_Close(_Shown(stack, TX, 3), 5.0), "and drop out of the blend")
    warning = _Key(stage, TX, 1.0, 3)
    _Check(warning and "muted" in warning, "no key on a muted layer")
    stack.SetLayerSettings(fix, mute=False, solo=True)
    _Check(not _Mover(stack, model.BASE_NAME, TX)
           .GetAttribute(model.ENABLED).Get(), "a solo silences the rest")
    _Check(_Close(_Shown(stack, TX, 3), 2.0),
           "Fix's difference over the shot's own value")
    stack.SetLayerSettings(fix, solo=False, lock=True)
    warning = _Key(stage, TX, 1.0, 3)
    _Check(warning and "locked" in warning, "no key on a locked layer")
    _Check(_Close(_Shown(stack, TX, 3), 7.0), "nothing changed")


def TestBlockedBelowAFullReplace():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    top = stack.AddLayer("Top", settings=dict(blend=alm.BLEND_REPLACE))
    _Key(stage, TX, 4.0, 3)
    stack.SetActive(model.BASE_NAME)
    warning = _Key(stage, TX, 1.0, 3)
    _Check(warning is not None, "a full replace above blocks the key")
    _Check(_Mover(stack, model.BASE_NAME, TX) is None,
           "and no mover is left behind")
    stack.SetKeyAnimatingLayer(True)
    _Check(_Key(stage, TX, 6.0, 3) is None,
           "keying the animating layer goes to Top")
    _Check(_Close(_Shown(stack, TX, 3), 6.0), "keyed on %s" % top)


def TestUndoOfRoutedKey():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    recorder = rigExecUndo.EditRecorder(stage, [TX])
    recorder.Begin()
    _Key(stage, TX, 6.0, 5)
    edit = recorder.Commit("Key tx")
    _Check(edit is not None, "the routed key is one undoable edit")
    _Check(_Close(_Shown(stack, TX, 5), 6.0), "keyed")
    edit.Undo()
    _Check(_Mover(stack, model.BASE_NAME, TX) is None,
           "undo removes the mover the key made")
    _Check(model.LayeredValue(_Attr(stage, TX), Usd.TimeCode(5)) is None,
           "and the readers see the avar again")
    edit.Redo()
    _Check(_Close(_Shown(stack, TX, 5), 6.0), "redo keys it again")
    recorder = rigExecUndo.EditRecorder(stage, [TX])
    recorder.Begin()
    _Key(stage, TX, 2.0, 5)
    edit = recorder.Commit("Key tx")
    edit.Undo()
    _Check(_Close(_Shown(stack, TX, 5), 6.0), "undo restores the old key")


def TestStructureAndUndo():
    stage = _Stage()
    undo = rigExecUndo.UndoStack()
    with model.Recording(None, undo, "Create", stage=stage, rigPath=RIG):
        stack = model.Create(stage, RIG)
    base = stack.ActiveKey()
    _Key(stage, TX, 3.0, 5)
    with model.Recording(stack, undo, "Duplicate"):
        copy = stack.DuplicateLayer(base)
    _Check(len(stack.Layers()) == 2, "duplicated")
    _Check(stack.Layer(copy).name == "Base copy", "named as a copy")
    _Check(_Mover(stack, copy, TX) is not None, "with its movers")
    _Check(_Close(_Shown(stack, TX, 5), 3.0),
           "a full replace copy of Base shows the same value")
    with model.Recording(stack, undo, "Move"):
        stack.MoveLayer(copy, -1)
    _Check([l.key for l in stack.Layers()] == [copy, base], "moved down")
    undo.Undo()
    _Check([l.key for l in stack.Layers()] == [base, copy], "undo the move")
    undo.Undo()
    _Check([l.key for l in stack.Layers()] == [base],
           "undo the duplicate")
    undo.Undo()
    _Check(model.Find(stage, RIG) is None, "undo the stack")
    undo.Redo()
    _Check(model.Find(stage, RIG) is not None, "redo the stack")
    stack = model.Find(stage, RIG)
    _Raises(ValueError, lambda: stack.RemoveLayer(base),
            "the last layer cannot be removed")
    _Raises(ValueError, lambda: stack.SetLayerSettings(base, blend="over"),
            "an unknown blend mode is refused")
    _Raises(ValueError, lambda: stack.SetLayerSettings(base, color="red"),
            "a colour is #rrggbb")
    try:
        with model.Recording(stack, undo, "Fails"):
            stack.AddLayer("Doomed")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    _Check([l.key for l in stack.Layers()] == [base],
           "a failed edit is put back")


def TestRemove():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 2.0, 3)
    stack.RemoveLayer(fix)
    _Check([l.key for l in stack.Layers()] == [model.BASE_NAME], "removed")
    _Check(stack.ActiveKey() == model.BASE_NAME, "the next layer is active")
    _Check(model.LayeredValue(_Attr(stage, TX), Usd.TimeCode(3)) is None,
           "its channels read as themselves again")


def TestMergeDown():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    base = stack.ActiveKey()
    _Key(stage, TX, 1.0, 1)
    _Key(stage, TX, 4.0, 10)
    over = stack.AddLayer("Offset", settings=dict(influence=0.5))
    _Key(stage, TX, 3.0, 5)
    _Key(stage, SX, 2.0, 5)
    before = [_Shown(stack, TX, t) for t in range(1, 11)]
    beforeScale = [_Shown(stack, SX, t) for t in range(1, 11)]
    merged = stack.MergeDown(over)
    _Check(merged == base, "merged into Base")
    _Check([l.key for l in stack.Layers()] == [base], "Offset is gone")
    layer = stack.Layer(base)
    _Check(layer.blend == alm.BLEND_REPLACE and _Close(layer.influence, 1.0),
           "Base is a full replace layer")
    after = [_Shown(stack, TX, t) for t in range(1, 11)]
    afterScale = [_Shown(stack, SX, t) for t in range(1, 11)]
    _Check(all(_Close(a, b) for a, b in zip(before, after)),
           "merging changes no frame: %s vs %s" % (before, after))
    _Check(all(_Close(a, b) for a, b in zip(beforeScale, afterScale)),
           "nor the scale: %s vs %s" % (beforeScale, afterScale))
    _Raises(ValueError, lambda: stack.MergeDown(base),
            "the bottom layer has nothing to merge into")


def TestExport():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 3.0, 5)
    stack.AddLayer("Polish")
    _Key(stage, TX, 5.0, 5)
    directory = tempfile.mkdtemp()
    try:
        path = stack.Export(os.path.join(directory, "layers.usda"))
        _Check(os.path.exists(path), "the file is written")
        other = Usd.Stage.CreateInMemory()
        other.GetRootLayer().subLayerPaths.append(path)
        other.GetRootLayer().subLayerPaths.append(
            stage.GetRootLayer().identifier)
        found = model.Find(other, RIG)
        _Check(found is not None, "a sublayered export is a stack")
        _Check([l.name for l in found.Layers()] ==
               [model.BASE_NAME, "Polish"], "with its layers")
        _Check(_Close(found.Evaluate(TX, Usd.TimeCode(5)), 5.0),
               "and the same blend")
    finally:
        shutil.rmtree(directory)


def TestPreviewOverrides():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 3.0, 5)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 4.0, 5)
    extra = model.PreviewOverrides({TX: 9.0, TY: 1.0}, stage)
    want = {_Mover(stack, key, TX).GetPath().AppendProperty(model.WEIGHT): 0.0
            for key in (model.BASE_NAME, fix)}
    _Check(extra == want, "a drag holds the dragged avar's movers at zero: "
           "%s" % extra)
    _Check(model.PreviewOverrides({TY: 1.0}, stage) == {},
           "an unlayered avar adds nothing")


def TestInfluencePreview():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 3.0, 5)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 4.0, 5)
    _Key(stage, SX, 2.0, 5)
    want = {_Mover(stack, fix, path).GetPath().AppendProperty(model.WEIGHT):
            0.25 for path in (TX, SX)}
    _Check(model.InfluencePreview(stack, fix, 0.25) == want,
           "an influence preview overrides each of the layer's movers' "
           "weights: %s" % model.InfluencePreview(stack, fix, 0.25))
    _Check(set(model.InfluencePreview(stack, fix, 4.0).values()) == {1.0},
           "clamped to [0, 1]")


class _ScrubHost(object):
    """What the Animation Layers panel hands an InfluenceScrub: a preview
    channel, a timer and an undo stack, recorded."""

    def __init__(self):
        self.pushes = []
        self.ends = []
        self.republished = 0
        self.timers = []
        self.undo = rigExecUndo.UndoStack()
        self.scrub = animLayerScrub.InfluenceScrub(
            push=lambda pending, stage: self.pushes.append(dict(pending))
            or True,
            end=lambda stage, publish: self.ends.append(publish),
            republish=self._Republish,
            schedule=lambda ms, callback: self.timers.append(callback),
            undoStack=self.undo)
        self.undo.AddFlusher(self.scrub.Flush)

    def _Republish(self):
        self.republished += 1

    def FireTimers(self):
        timers, self.timers = self.timers, []
        for callback in timers:
            callback()


def _ScrubStage():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    _Key(stage, TX, 3.0, 5)
    fix = stack.AddLayer("Fix")
    _Key(stage, TX, 4.0, 5)
    return stage, stack, fix


def _Influence(stage, key, time=None):
    layer = model.Find(stage, RIG).Layer(key)
    return layer.Influence(time)


def TestInfluenceScrubCoalesces():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    for value in (0.2, 0.4, 0.6):
        host.scrub.Set(stack, fix, value)
    _Check(_Close(_Influence(stage, fix), 1.0),
           "nothing is authored while the scrub runs")
    _Check(not host.undo.CanUndo(), "and nothing is on the undo stack")
    _Check(len(host.pushes) == 3 and set(host.pushes[-1].values()) == {0.6},
           "every change previews: %s" % host.pushes)
    _Check(host.scrub.Value(stack, fix) == 0.6, "the value being scrubbed")
    host.FireTimers()
    _Check(_Close(_Influence(stage, fix), 0.6),
           "the last value is committed once the changes stop")
    _Check(host.undo.UndoText() == "Set influence" and
           len(host.undo._undo) == 1, "as one undo step")
    _Check(host.ends == [False] and host.republished == 0,
           "the preview ends without a republish; the commit publishes")
    host.FireTimers()
    _Check(len(host.undo._undo) == 1, "a stale timer commits nothing")
    host.undo.Undo()
    _Check(_Close(_Influence(stage, fix), 1.0), "undo takes the scrub back")


def TestInfluenceScrubFlushesBeforeUndo():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.3)
    host.undo.Undo()
    _Check(_Close(_Influence(stage, fix), 1.0) and host.undo.CanRedo(),
           "an undo during a scrub commits it first, then takes it back")
    _Check(not host.scrub.HasPending(), "nothing is left pending")
    host.FireTimers()
    _Check(_Close(_Influence(stage, fix), 1.0), "and the timer adds nothing")


def TestInfluenceScrubSwitchingLayers():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.3)
    host.scrub.Set(stack, model.BASE_NAME, 0.4)
    _Check(_Close(_Influence(stage, fix), 0.3),
           "scrubbing another layer commits the first scrub")
    host.scrub.Flush()
    _Check(_Close(_Influence(stage, model.BASE_NAME), 0.4),
           "then its own")
    _Check(len(host.undo._undo) == 2, "two steps")


def TestInfluenceScrubKeyed():
    stage, stack, fix = _ScrubStage()
    stack.SetInfluence(fix, 0.0, Usd.TimeCode(1))
    stack.SetInfluence(fix, 1.0, Usd.TimeCode(10))
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.9, 5.0)
    host.scrub.Set(stack, fix, 0.8, 5.0)
    host.scrub.Flush()
    _Check(_Close(_Influence(stage, fix, 5.0), 0.8),
           "a keyed influence is keyed at the scrub's frame")
    _Check(_Close(_Influence(stage, fix, 10.0), 1.0), "and nowhere else")


def TestInfluenceScrubNoChange():
    stage, stack, fix = _ScrubStage()
    stack.SetInfluence(fix, 0.7)
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.9)
    host.scrub.Set(stack, fix, 0.7)
    _Check(host.scrub.Flush() is True, "a scrub back to the start commits")
    _Check(not host.undo.CanUndo(), "nothing, so no undo step")
    _Check(host.republished == 1,
           "and the authored rig is put back on screen")


def TestInfluenceScrubFailedCommit():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.5)
    # The influence is keyed under the scrub, so a default no longer
    # takes: the commit is refused.
    stack.SetInfluence(fix, 0.2, Usd.TimeCode(3))
    result = host.scrub.Flush()
    _Check(isinstance(result, str) and "keyed" in result,
           "a refused commit says why: %r" % result)
    _Check(_Close(_Influence(stage, fix, 3.0), 0.2),
           "and leaves the stage as it was")
    _Check(not host.undo.CanUndo(), "with nothing on the undo stack")
    _Check(host.ends == [False] and host.republished == 1,
           "and the authored rig back on screen")


def TestInfluenceScrubLayerGone():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.5)
    stack.RemoveLayer(fix)
    result = host.scrub.Flush()
    _Check(isinstance(result, str), "a scrub on a removed layer is dropped")
    _Check(host.ends == [True], "its preview ends with a republish")


def TestInfluenceScrubYieldsToOtherPreviews():
    stage, stack, fix = _ScrubStage()
    host = _ScrubHost()
    host.scrub.Set(stack, fix, 0.5)
    host.scrub.OnPreview(dict(host.pushes[-1]))
    _Check(host.scrub.HasPending(), "its own preview leaves it pending")
    host.scrub.OnPreview(None)
    _Check(host.scrub.HasPending(), "so does another preview ending")
    host.scrub.OnPreview({TX: 2.0})
    _Check(not host.scrub.HasPending() and
           _Close(_Influence(stage, fix), 0.5),
           "another editor's preview commits it first")


def TestGraphShowsTheActiveLayer():
    stage = _Stage()
    stack = model.Create(stage, RIG)
    base = stack.ActiveKey()
    _Key(stage, TX, 5.0, 3)
    fix = stack.AddLayer("Fix")
    stack.SetActive(fix)
    refs = gm.DiscoverCurves(stage, [TX, TY, WIRED], [])
    _Check([r.attrPath for r in refs] == [TX, TY, WIRED],
           "the editor's own curves: %s" % refs)

    kept, missing = gm.LayerCurves(stage, refs)
    _Check([r.attrPath for r in kept] == [WIRED],
           "a layer that animates nothing has no curves; an avar no layer "
           "can take keeps its own: %s" % kept)
    _Check([r.attrPath for r in missing] == [TX, TY],
           "both avars are missing from Fix")

    _Key(stage, TX, 4.0, 5)
    stack = model.Find(stage, RIG)
    kept, missing = gm.LayerCurves(stage, refs)
    fixValue = _Mover(stack, fix, TX).GetPath().AppendProperty(model.VALUE)
    _Check([r.attrPath for r in kept] == [fixValue, WIRED],
           "Fix's tx curve replaces the avar: %s" % kept)
    _Check(kept[0].Names() == ("Ctrl", "avars:tx (Fix)"),
           "listed by its avar and layer: %s" % (kept[0].Names(),))
    _Check(kept[0].color == refs[0].color, "in the avar's colour")
    _Check([r.attrPath for r in missing] == [TY], "ty is still missing")

    stack.SetActive(base)
    kept, _ = gm.LayerCurves(stage, refs)
    _Check(kept[0].attrPath ==
           _Mover(stack, base, TX).GetPath().AppendProperty(model.VALUE),
           "the curve follows the active layer")

    # Editing the layer's curve edits that layer alone, as one undo step.
    stack.SetActive(fix)
    before = _Shown(stack, TX, 8)
    baseCurve = _Attr(stage, _Mover(stack, base, TX).GetPath()
                      .AppendProperty(model.VALUE)).GetSpline()
    spline = gm.SplineFor(_Attr(stage, fixValue))
    gm.AuthorKnot(spline, 8, 10.0)
    undo = rigExecUndo.UndoStack()
    _Check(gm.ApplySpline(stage, fixValue, spline, undo, "Graph Edit"),
           "the graph edit is written")
    _Check(_Close(_Attr(stage, fixValue).Get(8), 10.0),
           "Fix's own curve takes the key")
    _Check(_Attr(stage, _Mover(stack, base, TX).GetPath().AppendProperty(
        model.VALUE)).GetSpline() == baseCurve, "Base is untouched")
    _Check(not _Close(_Shown(stack, TX, 8), before), "the blend moved")
    undo.Undo()
    _Check(_Close(_Shown(stack, TX, 8), before), "undo puts it back")

    scope = RIG.AppendChild(model.SCOPE_NAME)
    _Check(model.IsStackChange([scope]), "the active layer is a change")
    _Check(model.IsStackChange([fixValue.GetPrimPath()]),
           "a mover made or removed is a change")
    _Check(not model.IsStackChange([fixValue]), "a key on a curve is not")
    _Check(not model.IsStackChange([CTRL]), "a control is not")


def TestTwoRigs():
    stage = _Stage()
    model.Create(stage, RIG)
    otherStack = model.Create(stage, OTHER)
    _Check(model.Find(stage, OTHER).rigPath == OTHER, "each rig its own")
    _Check([l.key for l in otherStack.Layers()] == [model.BASE_NAME],
           "with its own Base")


def main():
    if len(sys.argv) > 1:
        Plug.Registry().RegisterPlugins(sys.argv[1])
    for name, test in sorted(globals().items()):
        if name.startswith("Test") and callable(test):
            test()
            print("  ok: %s" % name)
    print("test_anim_layer_model: ok")


if __name__ == "__main__":
    main()
