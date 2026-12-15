#!/usr/bin/env python
"""
Headless test for plugin/rigExecUsdview/avarEditorModel.py: channel
discovery by prefix (schema channels AND custom ones), the kinds and
units, the fallback values, slider ranges, the two write modes, the
animated-channel promotion that keeps a file's keys when the session
layer edits one frame, reset semantics, and the undo bracket.

Everything here runs on an in-memory stage -- no Qt, no usdview.

Usage: test_avar_editor_model.py [schema resource dir]
"""
import sys

# Sibling module: this script's own directory is sys.path[0]. It must run
# before the pxr import so pxr resolves from the configured USD install.
import rigexec_test_env

rigexec_test_env.SetupPluginTest()

from pxr import Plug, Sdf, Usd, UsdGeom  # noqa: E402

import avarEditorModel as model  # noqa: E402
import rigExecUndo  # noqa: E402


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _RegisterSchema():
    if len(sys.argv) > 1:
        Plug.Registry().RegisterPlugins(sys.argv[1])


def _Stage():
    """
    A centimetre stage with one control carrying a custom ikfk dial that
    is keyed IN THE FILE, and a session layer on top as usdview has.
    """
    fileLayer = Sdf.Layer.CreateAnonymous("rig.usda")
    fileLayer.ImportFromString('''#usda 1.0
(
    metersPerUnit = 0.01
    startTimeCode = 1
    endTimeCode = 48
)
def RigExecRoot "Rig"
{
    def Scope "Controls"
    {
        def RigExecControl "Root"
        {
            custom float avars:ikfk
            float avars:ikfk.timeSamples = {
                1: 0,
                24: 0,
                48: 1,
            }
            custom bool avars:mirror = false
            custom int avars:fingerCount = 2
            custom matrix4d avars:oddMatrix = ( (1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1) )
        }
        def RigExecControl "Static"
        {
            custom float avars:ikfk = 0
        }
    }
}
''')
    stage = Usd.Stage.Open(fileLayer)
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    return stage


def _Names(channels):
    return [c.name for c in channels]


def TestDiscovery(stage):
    prim = stage.GetPrimAtPath("/Rig/Controls/Root")
    _Check(model.HasAvars(prim), "the control has avars")
    channels, hidden = model.DiscoverChannels(prim, stage)
    names = _Names(channels)
    # Schema channels first, in canonical order, then the custom ones.
    _Check(names[:3] == ["avars:tx", "avars:ty", "avars:tz"], names)
    _Check(names[3:7] == ["avars:rx", "avars:ry", "avars:rz", "avars:rspin"],
           names)
    _Check(names[7:10] == ["avars:sx", "avars:sy", "avars:sz"], names)
    customs = [c for c in channels if c.kind == model.KIND_CUSTOM]
    _Check(_Names(customs) == ["avars:fingerCount", "avars:ikfk",
                               "avars:mirror"],
           "custom avars are discovered by prefix, alphabetically: %s"
           % _Names(customs))
    others = [c for c in channels if c.kind == model.KIND_OTHER]
    _Check(_Names(others) == ["avars:rotationOrder",
                              "avars:unitScaleFactor"], _Names(others))
    _Check(hidden == ["avars:defaultSpace", "avars:oddMatrix",
                      "avars:rotationSign"],
           "non-scalar avars are reported, not edited: %s" % hidden)
    # Kinds, units, families.
    by = {c.name: c for c in channels}
    _Check(by["avars:tx"].kind == model.KIND_TRANSLATE
           and by["avars:tx"].unit == "cm", by["avars:tx"].unit)
    _Check(by["avars:rz"].unit == "deg" and by["avars:rspin"].kind ==
           model.KIND_ROTATE, "rotations in degrees")
    _Check(by["avars:sx"].kind == model.KIND_SCALE
           and by["avars:sx"].fallback == 1.0, "scale rests at 1")
    _Check(by["avars:ikfk"].family == model.VALUE_FLOAT
           and by["avars:ikfk"].custom, "ikfk is a custom float")
    _Check(by["avars:mirror"].family == model.VALUE_BOOL, "bool family")
    _Check(by["avars:fingerCount"].family == model.VALUE_INT
           and by["avars:fingerCount"].fallback == 2,
           "a custom int falls back to its authored default")
    _Check(by["avars:rotationOrder"].family == model.VALUE_TOKEN
           and by["avars:rotationOrder"].allowedTokens ==
           ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"],
           by["avars:rotationOrder"].allowedTokens)
    # Slider ranges.
    _Check(by["avars:tx"].SliderRange(stage) == (-100.0, 100.0),
           "one metre of centimetres either way")
    _Check(by["avars:rz"].SliderRange(stage) == (-180.0, 180.0), "degrees")
    _Check(by["avars:sx"].SliderRange(stage) == (0.0, 2.0), "around 1")
    _Check(by["avars:ikfk"].SliderRange(stage) == (0.0, 1.0),
           "a bare float avar is a 0..1 dial")
    _Check(by["avars:ikfk"].SliderRange(stage, 1.5) == (0.0, 1.5),
           "the range widens to hold the value")
    _Check(by["avars:rotationOrder"].SliderRange(stage) is None,
           "no slider for a token")
    # An attribute that states its own range wins over the per-kind guess:
    # a foot roll dial in degrees is not a 0..1 weight.
    # A throwaway dial, removed again so later tests see the fixture as it
    # was built.
    dialAttr = prim.CreateAttribute("avars:limitsProbe",
                                    Sdf.ValueTypeNames.Float)
    dial = model.Channel(prim, dialAttr, stage)
    _Check(dial.SliderRange(stage) == (0.0, 1.0),
           "a bare float with no limits is a 0..1 dial")
    dialAttr.SetCustomDataByKey("limits", {
        "soft": {"minimum": -120.0, "maximum": 120.0},
        "hard": {"minimum": -180.0, "maximum": 180.0}})
    _Check(dial.SliderRange(stage) == (-120.0, 120.0),
           "authored soft limits set the slider: %s"
           % (dial.SliderRange(stage),))
    dialAttr.SetCustomDataByKey("limits", {
        "hard": {"minimum": -90.0, "maximum": 90.0}})
    _Check(dial.SliderRange(stage) == (-90.0, 90.0),
           "hard limits stand in when there are no soft ones")
    _Check(dial.SliderRange(stage, 95.0) == (-90.0, 95.0),
           "and a value past them still widens the slider")
    prim.RemoveProperty("avars:limitsProbe")
    # A unit scale factor changes the translate label.
    prim.GetAttribute("avars:unitScaleFactor").Set(2.5)
    rebuilt, _ = model.DiscoverChannels(prim, stage)
    _Check({c.name: c for c in rebuilt}["avars:tx"].unit == "x2.5 cm",
           {c.name: c for c in rebuilt}["avars:tx"].unit)
    prim.GetAttribute("avars:unitScaleFactor").Clear()
    _Check(not model.HasAvars(stage.GetPrimAtPath("/Rig/Controls")),
           "a scope has no avars")
    _Check(model.UnitLabel(stage) == "cm", model.UnitLabel(stage))


def TestWriteAndReset(stage):
    prim = stage.GetPrimAtPath("/Rig/Controls/Static")
    channels, _ = model.DiscoverChannels(prim, stage)
    by = {c.name: c for c in channels}
    session = stage.GetSessionLayer()
    frame = Usd.TimeCode(5)
    rz = by["avars:rz"]

    # Animation mode on a static channel: a spline knot at the frame.
    _Check(model.WriteValue(rz, 30, frame, model.WRITE_ANIMATION) is None,
           "no warning")
    spec = session.GetAttributeAtPath("/Rig/Controls/Static.avars:rz")
    _Check(spec is not None and spec.HasSpline(), "a spline was authored")
    _Check(abs(rz.attr.Get(frame) - 30.0) < 1e-9, rz.attr.Get(frame))
    _Check(rz.Animated(), "the channel now reads as animated")
    # Reset on an animated channel in Animation mode keys the fallback.
    _Check(model.ResetValue(rz, frame, model.WRITE_ANIMATION) is None,
           "no warning")
    _Check(abs(rz.attr.Get(frame)) < 1e-9, "the rest value is keyed")
    _Check(spec.HasSpline(), "the spline itself survives")
    # Default mode on it warns that the spline outranks the default.
    warning = model.WriteValue(rz, 45, frame, model.WRITE_DEFAULT)
    _Check(warning and "outranked" in warning, warning)
    _Check(abs(rz.attr.Get(frame)) < 1e-9,
           "and the frame still reads the key: %s" % rz.attr.Get(frame))
    # Reset in Default mode clears the default; it says the keys still win.
    warning = model.ResetValue(rz, frame, model.WRITE_DEFAULT)
    _Check(warning and "outrank" in warning, warning)
    _Check(not spec.HasDefaultValue(), "the default opinion is gone")

    # A static channel, Default mode, then reset: Clear() at the target.
    tx = by["avars:tx"]
    _Check(model.WriteValue(tx, 12.5, frame, model.WRITE_DEFAULT) is None,
           "no warning on an unkeyed channel")
    _Check(abs(tx.attr.Get(frame) - 12.5) < 1e-9, tx.attr.Get(frame))
    _Check(model.ResetValue(tx, frame, model.WRITE_DEFAULT) is None, "ok")
    _Check(session.GetAttributeAtPath("/Rig/Controls/Static.avars:tx") is None
           or not session.GetAttributeAtPath(
               "/Rig/Controls/Static.avars:tx").HasDefaultValue(),
           "reset cleared the session opinion")
    _Check(abs(tx.attr.Get(frame)) < 1e-9, "back to the schema rest")

    # Scale is floored the way the evaluator floors it.
    sx = by["avars:sx"]
    model.WriteValue(sx, 0.0, frame, model.WRITE_DEFAULT)
    _Check(abs(sx.attr.Get(frame) - 1e-4) < 1e-12,
           "a zero scale is written as the evaluator's floor: %s"
           % sx.attr.Get(frame))
    model.ResetValue(sx, frame, model.WRITE_DEFAULT)

    # Non-numeric channels are always defaults, whatever the mode.
    order = by["avars:rotationOrder"]
    model.WriteValue(order, "ZYX", frame, model.WRITE_ANIMATION)
    spec = session.GetAttributeAtPath(
        "/Rig/Controls/Static.avars:rotationOrder")
    _Check(spec.HasDefaultValue() and spec.default == "ZYX"
           and not session.ListTimeSamplesForPath(spec.path),
           "the rotation order is a default, not a key")

    # A custom float: the authored default 0 is its rest.
    ikfk = by["avars:ikfk"]
    _Check(ikfk.fallback == 0.0, ikfk.fallback)
    model.WriteValue(ikfk, 1, frame, model.WRITE_ANIMATION)
    _Check(abs(ikfk.attr.Get(frame) - 1.0) < 1e-9, "keyed to 1")
    model.ResetValue(ikfk, frame, model.WRITE_ANIMATION)
    _Check(abs(ikfk.attr.Get(frame)) < 1e-9, "keyed back to 0")

    # A bad value is refused before anything is written.
    raised = False
    try:
        model.WriteValue(tx, "not a number", frame, model.WRITE_DEFAULT)
    except ValueError:
        raised = True
    _Check(raised, "a malformed value raises ValueError")


def TestPromotion(stage):
    """A file-keyed channel edited at one frame keeps its other keys."""
    prim = stage.GetPrimAtPath("/Rig/Controls/Root")
    channels, _ = model.DiscoverChannels(prim, stage)
    ikfk = {c.name: c for c in channels}["avars:ikfk"]
    session = stage.GetSessionLayer()
    path = Sdf.Path("/Rig/Controls/Root.avars:ikfk")
    _Check(ikfk.fallback == 0.0,
           "a custom float with keys and no default rests at 0: %s"
           % ikfk.fallback)
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36)) - 0.5) < 1e-9, "fixture")

    recorder = rigExecUndo.EditRecorder(stage, [path])
    recorder.Begin()
    _Check(model.WriteValue(ikfk, 0.25, Usd.TimeCode(36),
                            model.WRITE_ANIMATION) is None, "no warning")
    edit = recorder.Commit("key")
    values = [ikfk.attr.Get(Usd.TimeCode(t)) for t in (1, 24, 36, 48)]
    _Check(abs(values[2] - 0.25) < 1e-9, values)
    _Check(values[0] == 0.0 and values[1] == 0.0 and values[3] == 1.0,
           "the file's keys survived in the composed result: %s" % values)
    _Check(sorted(session.ListTimeSamplesForPath(path)) ==
           [1.0, 24.0, 36.0, 48.0],
           "the session layer holds the promoted keys and the new one")
    # A second edit does not re-promote (the target owns the keys now).
    model.WriteValue(ikfk, 0.75, Usd.TimeCode(36), model.WRITE_ANIMATION)
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36)) - 0.75) < 1e-9, "re-keyed")
    _Check(len(session.ListTimeSamplesForPath(path)) == 4, "still four")
    # Reset at 36 keys the fallback there and leaves the rest alone.
    model.ResetValue(ikfk, Usd.TimeCode(36), model.WRITE_ANIMATION)
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36))) < 1e-9, "reset keyed 0")
    _Check(ikfk.attr.Get(Usd.TimeCode(48)) == 1.0, "48 untouched")
    # Undo removes the whole session spec, promotion included.
    _Check(edit is not None, "the edit recorded something")
    edit.Undo()
    _Check(session.GetAttributeAtPath(path) is None,
           "undo removed the session spec entirely")
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36)) - 0.5) < 1e-9,
           "and the file's curve reads through again")

    # Default mode on the file-keyed channel never stomps SILENTLY. It
    # does stomp: a session default is a stronger opinion than the
    # file's time samples, so the whole shot now reads 0.9 -- and the
    # warning says exactly that rather than claiming the keys won.
    warning = model.WriteValue(ikfk, 0.9, Usd.TimeCode(36),
                               model.WRITE_DEFAULT)
    _Check(warning and "HIDES" in warning, warning)
    # 1e-6, not 1e-9: ikfk is a 32-bit float and 0.9 is not exact in it.
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36)) - 0.9) < 1e-6
           and abs(ikfk.attr.Get(Usd.TimeCode(48)) - 0.9) < 1e-6,
           "the session default hides the file's keys at every frame: %s"
           % [ikfk.attr.Get(Usd.TimeCode(t)) for t in (36, 48)])
    session.GetPrimAtPath("/Rig/Controls/Root").RemoveProperty(
        session.GetAttributeAtPath(path))
    _Check(abs(ikfk.attr.Get(Usd.TimeCode(36)) - 0.5) < 1e-9,
           "removing it lets the file's curve through again")


def TestEditScope(stage):
    prim = stage.GetPrimAtPath("/Rig/Controls/Static")
    channels, _ = model.DiscoverChannels(prim, stage)
    by = {c.name: c for c in channels}
    stack = rigExecUndo.UndoStack()
    frame = Usd.TimeCode(7)
    with model.EditScope(stage, [by["avars:ty"]], stack, "Drag ty") as scope:
        for value in (1.0, 2.0, 3.0):
            model.WriteValue(by["avars:ty"], value, frame,
                             model.WRITE_ANIMATION)
    _Check(scope.edit is not None and stack.CanUndo()
           and stack.UndoText() == "Drag ty",
           "three samples became one undo entry")
    _Check(abs(by["avars:ty"].attr.Get(frame) - 3.0) < 1e-9, "last wins")
    stack.Undo()
    _Check(abs(by["avars:ty"].attr.Get(frame)) < 1e-9, "undone as one")
    stack.Redo()
    _Check(abs(by["avars:ty"].attr.Get(frame) - 3.0) < 1e-9, "redone")
    # A scope that writes nothing pushes nothing.
    depthBefore = len(stack._undo)
    with model.EditScope(stage, [by["avars:tz"]], stack, "Nothing"):
        pass
    _Check(len(stack._undo) == depthBefore, "no empty entries")
    # An exception inside the scope rolls the layer back.
    try:
        with model.EditScope(stage, [by["avars:tz"]], stack, "Boom"):
            model.WriteValue(by["avars:tz"], 9.0, frame,
                             model.WRITE_ANIMATION)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    _Check(abs(by["avars:tz"].attr.Get(frame)) < 1e-9,
           "an aborted scope restored the channel")


class _FakeApi(object):
    """Just enough usdviewApi for FocusPrim: a selection and a focus."""

    def __init__(self, selectedPrims, prim=None):
        self.selectedPrims = selectedPrims
        self.prim = prim


def TestFocusIsTheLastSelected(stage):
    root = stage.GetPrimAtPath("/Rig/Controls/Root")
    static = stage.GetPrimAtPath("/Rig/Controls/Static")

    # The tail of the selection wins, even when usdview's focus is still
    # on the first prim -- which is what happens on a shift-add, and the
    # case the panel exists to follow.
    prim, others = model.FocusPrim(_FakeApi([root, static], prim=root))
    _Check(prim.GetPath() == static.GetPath(),
           "the LAST selected is shown, got %s" % prim.GetPath())
    _Check(others == 1, "the others are counted, got %d" % others)

    prim, others = model.FocusPrim(_FakeApi([static, root], prim=root))
    _Check(prim.GetPath() == root.GetPath(),
           "reversing the selection order moves the panel")

    # Focus is still the fallback when nothing usable is selected.
    prim, others = model.FocusPrim(_FakeApi([], prim=root))
    _Check(prim is not None and prim.GetPath() == root.GetPath()
           and others == 0,
           "an empty selection falls back to the focus prim")
    prim, others = model.FocusPrim(_FakeApi([], prim=None))
    _Check(prim is None and others == 0, "nothing selected reads as nothing")


def TestPeerChannels(stage):
    root = stage.GetPrimAtPath("/Rig/Controls/Root")
    static = stage.GetPrimAtPath("/Rig/Controls/Static")
    channels = {c.name: c for c in model.DiscoverChannels(root, stage)[0]}

    # A channel BOTH prims carry reaches the other one.
    peers = model.PeerChannels(channels["avars:ikfk"], [root, static])
    _Check([str(c.attr.GetPrim().GetPath()) for c in peers]
           == ["/Rig/Controls/Static"],
           "the shared avar finds its peer, got %s" % peers)

    # A channel only the shown prim carries reaches nobody: selecting a
    # second control must not author an avar it never had.
    peers = model.PeerChannels(channels["avars:mirror"], [root, static])
    _Check(peers == [], "an unshared avar has no peers, got %s" % peers)
    _Check(not static.HasAttribute("avars:mirror"),
           "and nothing was created on the other prim")

    # The channel's own prim is never its own peer.
    peers = model.PeerChannels(channels["avars:ikfk"], [root])
    _Check(peers == [], "a prim is not its own peer")


def TestPendingValue(stage):
    """A drag in flight is what the editor shows; the stage is untouched."""
    import gizmoTargets
    prim = stage.GetPrimAtPath("/Rig/Controls/Static")
    by = {c.name: c for c in model.DiscoverChannels(prim, stage)[0]}
    ikfk = by["avars:ikfk"]
    frame = Usd.TimeCode.Default()
    _Check(ikfk.PendingValue() is None, "nothing in flight to begin with")
    _Check(ikfk.Value(frame) == 0.0, "so Value is the stage's")

    # The gizmo's own collector: Set() records and previews, nothing lands.
    writer = gizmoTargets.Writer(stage, frame, gizmoTargets.WRITE_DEFAULT)
    writer.Set(ikfk.attr, 0.75)
    _Check(ikfk.PendingValue() == 0.75, "the collected value is pending")
    _Check(ikfk.Value(frame) == 0.75, "and Value prefers it")
    _Check(ikfk.attr.Get(frame) == 0.0, "while the stage still says 0")
    _Check(by["avars:tx"].PendingValue() is None,
           "a channel the drag did not touch has nothing pending")

    writer.Clear()
    _Check(ikfk.PendingValue() is None and ikfk.Value(frame) == 0.0,
           "an abort drops it and Value falls back to the stage")


def _ProxyStage():
    """Main owns avars:rz and avars:ikfk; Arm carries both as proxies (one
    connection to Main's avar), Relay a proxy of Arm's proxy, and Driven
    an avar connected to a math output, which is not a proxy."""
    fileLayer = Sdf.Layer.CreateAnonymous("proxy.usda")
    fileLayer.ImportFromString('''#usda 1.0
def RigExecRoot "Rig"
{
    def Scope "Controls"
    {
        def RigExecControl "Main"
        {
            custom double avars:ikfk = 0
            double avars:rz = 0
        }
        def RigExecControl "Arm"
        {
            custom double avars:ikfk.connect = </Rig/Controls/Main.avars:ikfk>
            double avars:rz.connect = </Rig/Controls/Main.avars:rz>
        }
        def RigExecControl "Relay"
        {
            double avars:rz.connect = </Rig/Controls/Arm.avars:rz>
        }
        def RigExecControl "Driven"
        {
            double avars:tx.connect = </Rig/Math.outputs:result>
        }
    }
    def Scope "Math"
    {
        custom double outputs:result = 2
    }
}
''')
    stage = Usd.Stage.Open(fileLayer)
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    return stage


def TestProxyAvars():
    """A proxy row reads, keys, resets and undoes its SOURCE avar, and
    nothing is ever authored on the connected attribute."""
    import timelineKeysModel
    stage = _ProxyStage()
    session = stage.GetSessionLayer()
    main = stage.GetPrimAtPath("/Rig/Controls/Main")
    arm = stage.GetPrimAtPath("/Rig/Controls/Arm")
    source = main.GetAttribute("avars:rz")
    proxyPath = arm.GetAttribute("avars:rz").GetPath()
    by = {c.name: c for c in model.DiscoverChannels(arm, stage)[0]}
    rz = by["avars:rz"]
    _Check(rz.proxyOf == source.GetPath() and rz.attr == source,
           "the proxy channel edits its source, got %s" % rz.proxyOf)
    _Check(rz.prim == arm and rz.shortName == "rz",
           "and is still listed on its own control")
    _Check(by["avars:ikfk"].proxyOf == main.GetAttribute(
        "avars:ikfk").GetPath() and by["avars:ikfk"].custom,
        "a custom proxy avar is one too")
    _Check(by["avars:tx"].proxyOf is None, "an unconnected avar is not")
    relay = stage.GetPrimAtPath("/Rig/Controls/Relay")
    chained = {c.name: c for c in model.DiscoverChannels(relay, stage)[0]}
    _Check(chained["avars:rz"].proxyOf == source.GetPath(),
           "a proxy of a proxy reaches the authoritative avar")
    driven = stage.GetPrimAtPath("/Rig/Controls/Driven")
    other = {c.name: c for c in model.DiscoverChannels(driven, stage)[0]}
    _Check(other["avars:tx"].proxyOf is None
           and other["avars:tx"].attr.GetPrim() == driven,
           "a connection to a math output is not a proxy")

    def _Untouched():
        _Check(session.GetAttributeAtPath(proxyPath) is None
               and not stage.GetAttributeAtPath(proxyPath).HasAuthoredValue(),
               "nothing is authored on the connected attribute")

    frame = Usd.TimeCode(5)
    stack = rigExecUndo.UndoStack()
    with model.EditScope(stage, [rz], stack, "Set rz"):
        model.WriteValue(rz, 30.0, frame, model.WRITE_ANIMATION)
    _Check(abs(source.Get(frame) - 30.0) < 1e-9 and model.IsAnimated(source),
           "the key lands on the source")
    _Check(abs(rz.Value(frame) - 30.0) < 1e-9 and rz.Animated(),
           "and the proxy row shows it")
    _Untouched()
    _Check(timelineKeysModel.KeyedCurves(stage, [], [arm.GetPath()])
           == [source.GetPath()],
           "the timeline shows the source's keys for the proxy's control")
    _Check(source in model.PoseChannels(arm, stage)
           and stage.GetAttributeAtPath(proxyPath)
           not in model.PoseChannels(arm, stage),
           "zeroing the control clears the source")
    _Check(model.PeerChannels(rz, [arm, main]) == [],
           "a proxy and its source selected together are one channel")

    with model.EditScope(stage, [rz], stack, "Reset rz"):
        model.ResetValue(rz, frame, model.WRITE_ANIMATION)
    _Check(abs(source.Get(frame)) < 1e-9, "reset keys the source's rest")
    _Untouched()
    stack.Undo()
    _Check(abs(source.Get(frame) - 30.0) < 1e-9, "undo restores the source")
    stack.Undo()
    _Check(not model.IsAnimated(source) and source.Get(frame) == 0.0,
           "and a second undo removes its key")
    _Untouched()


def TestMatches():
    _Check(model.Matches("avars:rx", ""), "an empty query keeps everything")
    _Check(model.Matches("avars:rx", "   "), "whitespace keeps everything")
    _Check(model.Matches("avars:rx", "rx"), "a substring matches")
    _Check(model.Matches("avars:rx", "RX"), "matching is case-insensitive")
    _Check(not model.Matches("avars:rx", "ry"), "a miss is a miss")
    _Check(model.Matches("avars:rx", "r x"),
           "every word has to match, in any order")
    _Check(not model.Matches("avars:rx", "rx z"),
           "one word missing drops it")


def main():
    _RegisterSchema()
    stage = _Stage()
    _Check(stage.GetPrimAtPath("/Rig/Controls/Root").GetAttribute(
        "avars:tx"), "the RigExec schema is registered (pass its resource "
        "directory as argv[1])")
    TestDiscovery(stage)
    TestWriteAndReset(stage)
    TestPromotion(stage)
    TestEditScope(stage)
    TestFocusIsTheLastSelected(stage)
    TestPeerChannels(stage)
    TestPendingValue(stage)
    TestProxyAvars()
    TestMatches()
    print("test_avar_editor_model OK")


if __name__ == "__main__":
    main()
