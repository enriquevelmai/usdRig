#!/usr/bin/env python
"""
Headless test for plugin/rigExecUsdview/gizmoTargets.py.

Usage: test_gizmo_targets.py [<generated schema resources dir>]

Exercises the targets owner directly: a group transform delta over an
in-memory stage, a time sample authored through the writer.
"""
import sys

# Sibling module: this script's own directory is sys.path[0]. It must run
# before the pxr import so pxr resolves from the configured USD install.
import rigexec_test_env

rigexec_test_env.SetupPluginTest()

from pxr import Gf, Plug, Sdf, Usd, UsdGeom  # noqa: E402

import gizmoFrames  # noqa: E402
import gizmoTargets  # noqa: E402
import ikfkMatch  # noqa: E402
import rigExecUndo  # noqa: E402
import spaceMatch  # noqa: E402


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _Close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def _Rot(axis, deg):
    m = Gf.Matrix4d(1.0)
    m.SetRotate(Gf.Rotation(axis, deg))
    return m


def _RegisterSchema():
    if len(sys.argv) > 1:
        Plug.Registry().RegisterPlugins(sys.argv[1])
    _Check(Usd.SchemaRegistry().IsConcrete("RigExecControl"),
           "RigExecControl schema is not registered")


def _PairStage():
    stage = Usd.Stage.CreateInMemory()
    asset = UsdGeom.Xform.Define(stage, "/Asset")
    asset.AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))
    stage.DefinePrim("/Asset/Rig", "RigExecRoot")
    stage.DefinePrim("/Asset/Rig/Controls", "Scope")
    first = stage.DefinePrim("/Asset/Rig/Controls/First", "RigExecControl")
    space = _Rot(Gf.Vec3d(0, 0, 1), 90.0)
    space.SetTranslateOnly(Gf.Vec3d(0, 5, 0))
    first.GetAttribute("rest:space").Set(space)
    second = stage.DefinePrim("/Asset/Rig/Controls/Second", "RigExecControl")
    sideSpace = _Rot(Gf.Vec3d(0, 1, 0), 40.0)
    sideSpace.SetTranslateOnly(Gf.Vec3d(0, -8, 12))
    second.GetAttribute("rest:space").Set(sideSpace)
    second.GetAttribute("avars:ty").Set(2.0)
    return stage, first, second


def _WorldOrigin(stage, prim, time):
    frames = gizmoFrames.ComputeRigFrames(stage, prim, time)
    return (frames.posed * frames.assetToWorld).ExtractTranslation()




def TestGroupTransformDelta():
    stage, first, second = _PairStage()
    time = Usd.TimeCode.Default()
    writer = gizmoTargets.Writer(stage, time, gizmoTargets.WRITE_DEFAULT)
    group, reason = gizmoTargets.MakeGroupTarget(
        stage, [first, second], gizmoTargets.CHANNELS_POSE, writer)
    _Check(group is not None, "pair refused: %s" % reason)
    before = {p.GetName(): _WorldOrigin(stage, p, time)
              for p in (first, second)}
    delta = Gf.Vec3d(2.5, -3.25, 7.0)
    group.BeginDrag()
    group.ApplyTranslate(delta)
    _Check(writer.HasPending(), "the drag collects before the release")
    writer.CommitToStage()
    group.Refresh()
    for prim in (first, second):
        after = _WorldOrigin(stage, prim, time)
        start = before[prim.GetName()]
        _Check(all(_Close(after[i], start[i] + delta[i], 1e-9)
                   for i in range(3)),
               "%s moved by the group delta: %s vs %s"
               % (prim.GetName(), Gf.Vec3d(after) - Gf.Vec3d(start), delta))
    for prim in (first, second):
        for name in gizmoFrames.AVAR_T:
            _Check(prim.GetAttribute(name).HasAuthoredValue(),
                   "%s authored %s" % (prim.GetName(), name))


def TestGroupTargetSharesOneScope():
    # The group is built inside one MemoScope; its members must match the
    # same controls built alone, and the scope must be closed again before
    # a drag can author.
    stage, first, second = _PairStage()
    time = Usd.TimeCode.Default()
    writer = gizmoTargets.Writer(stage, time, gizmoTargets.WRITE_DEFAULT)
    group, reason = gizmoTargets.MakeGroupTarget(
        stage, [first, second], gizmoTargets.CHANNELS_POSE, writer)
    _Check(group is not None, "pair refused: %s" % reason)
    _Check(not gizmoFrames._openScopes, "the scope is closed on return")
    for member in group.members:
        alone, why = gizmoTargets.MakeTarget(
            stage, member.prim, gizmoTargets.CHANNELS_POSE, writer)
        _Check(alone is not None, "%s refused: %s" % (member.label, why))
        for name in ("GizmoMatrix", "ObjectFrame", "ChannelFrame"):
            got, want = getattr(member, name)(), getattr(alone, name)()
            _Check(all(_Close(got[r][c], want[r][c], 1e-9)
                       for r in range(4) for c in range(4)),
                   "%s %s in the group matches it alone: %s vs %s"
                   % (member.label, name, got, want))


def TestWriterAuthorsTimeSample():
    stage, first, _second = _PairStage()
    frame = Usd.TimeCode(1001.0)
    anim = gizmoTargets.Writer(stage, frame, gizmoTargets.WRITE_ANIMATION)
    box = UsdGeom.Xform.Define(stage, "/Asset/Box")
    op = box.AddTranslateOp()
    anim.Set(op.GetAttr(), Gf.Vec3d(1, 2, 3))
    _Check(op.GetAttr().GetNumTimeSamples() == 0,
           "collecting authors nothing")
    authored = anim.CommitToStage()
    _Check(authored == [op.GetAttr().GetPath()],
           "the commit reports what it authored")
    _Check(op.GetAttr().GetNumTimeSamples() == 1,
           "a vector attribute authors one time sample")
    sample = op.GetAttr().Get(frame)
    _Check(all(_Close(sample[i], want) for i, want in enumerate((1, 2, 3))),
           "sample value: %s" % (sample,))
    # A scalar avar through the same writer lands on a spline knot, not a
    # sample: that is the SetAnimated split the writer implements.
    attr = first.GetAttribute("avars:tx")
    anim.Set(attr, 4.0)
    anim.CommitToStage()
    _Check(attr.HasSpline() and len(attr.GetSpline().GetKnots()) == 1,
           "a scalar avar authors one spline knot")
    _Check(_Close(attr.Get(frame), 4.0), "knot value")


def TestProxyAvars():
    """A handle on a proxy avar writes the avar it is connected to; any
    other connection is still refused."""
    stage, first, second = _PairStage()
    time = Usd.TimeCode.Default()
    source = first.GetAttribute("avars:rz")
    proxy = second.GetAttribute("avars:rz")
    proxy.AddConnection(source.GetPath())
    writer = gizmoTargets.Writer(stage, time, gizmoTargets.WRITE_DEFAULT)
    target, reason = gizmoTargets.MakeTarget(
        stage, second, gizmoTargets.CHANNELS_POSE, writer)
    _Check(target is not None, "a proxy avar is editable: %s" % reason)
    paths = target.AttributePaths()
    _Check(source.GetPath() in paths and proxy.GetPath() not in paths,
           "the undo recorder watches the source")
    target.BeginDrag()
    target.ApplyRotateChannel(2, 20.0)
    _Check(source.GetPath() in writer.Pending()
           and proxy.GetPath() not in writer.Pending(),
           "the drag collects on the source")
    _Check(_Close(gizmoFrames.ScalarAvar(second, "avars:rz", time, 0.0),
                  20.0), "and the proxy reads it while it is pending")
    writer.CommitToStage()
    _Check(_Close(source.Get(time), 20.0), "the release authors the source")
    _Check(not proxy.HasAuthoredValue(),
           "nothing is authored on the connected attribute")

    undo = rigExecUndo.UndoStack()
    plan = {proxy.GetPath(): 35.0, second.GetPath().AppendProperty(
        "avars:rx"): 5.0}
    spaceMatch.Apply(stage, plan, time, gizmoTargets.WRITE_DEFAULT, undo)
    _Check(_Close(source.Get(time), 35.0) and not proxy.HasAuthoredValue()
           and _Close(second.GetAttribute("avars:rx").Get(time), 5.0),
           "a matched switch authors a proxy's source")
    undo.Undo()
    _Check(_Close(source.Get(time), 20.0), "and its undo restores it")

    ry = second.GetAttribute("avars:ry")
    ry.AddConnection(source.GetPath())
    target, reason = gizmoTargets.MakeTarget(
        stage, second, gizmoTargets.CHANNELS_POSE, writer)
    _Check(target is None and "share one source" in reason,
           "two channels of one source are refused, got %r" % reason)
    ry.ClearConnections()

    stage.DefinePrim("/Asset/Rig/Math", "Scope").CreateAttribute(
        "outputs:result", Sdf.ValueTypeNames.Double).Set(2.0)
    joint = stage.DefinePrim("/Asset/Rig/Joint", "RigExecJoint")
    for path in ("/Asset/Rig/Math.outputs:result",
                 joint.GetAttribute("avars:tx").GetPath()):
        attr = first.GetAttribute("avars:tx")
        attr.SetConnections([path])
        target, reason = gizmoTargets.MakeTarget(
            stage, first, gizmoTargets.CHANNELS_POSE, writer)
        _Check(target is None and "avars:tx is connected" in reason,
               "a connection to %s is refused, got %r" % (path, reason))


def TestProxySelections():
    """Two controls of one source are not both dragged, a drag that moves
    an ancestor re-reads the whole frame, and a space dial is found from
    its proxy."""
    stage, first, second = _PairStage()
    time = Usd.TimeCode.Default()
    child = stage.DefinePrim(first.GetPath().AppendChild("Child"),
                             "RigExecControl")
    source = first.GetAttribute("avars:rz")
    for prim in (second, child):
        prim.GetAttribute("avars:rz").AddConnection(source.GetPath())
    writer = gizmoTargets.Writer(stage, time, gizmoTargets.WRITE_DEFAULT)
    group, reason = gizmoTargets.MakeGroupTarget(
        stage, [first, second], gizmoTargets.CHANNELS_POSE, writer)
    _Check(group is not None and len(group.members) == 1
           and group.lead.prim == first
           and "Second: shares an avar" in group.Advisory(),
           "the second control of one source sits out: %s"
           % (group.Advisory() if group else reason))

    target, reason = gizmoTargets.MakeTarget(
        stage, child, gizmoTargets.CHANNELS_POSE, writer)
    _Check(target is not None, "the child is editable: %s" % reason)
    target.BeginDrag()
    target.ApplyRotateChannel(2, 30.0)
    target.RefreshDuringDrag()
    during = Gf.Matrix4d(target.frames.posed)
    target.Refresh()
    _Check(Gf.IsClose(during, target.frames.posed, 1e-9),
           "a drag of an ancestor's avar draws the moved parent frame")
    writer.CommitToStage()

    rz, childRz = source, child.GetAttribute("avars:rz")
    childRz.ClearConnections()
    rz.AddConnection(childRz.GetPath())
    target, reason = gizmoTargets.MakeTarget(
        stage, child, gizmoTargets.CHANNELS_POSE, writer)
    _Check(target is not None, "the source is editable: %s" % reason)
    target.BeginDrag()
    target.ApplyRotateChannel(2, 55.0)
    target.RefreshDuringDrag()
    during = Gf.Matrix4d(target.frames.posed)
    target.Refresh()
    _Check(Gf.IsClose(during, target.frames.posed, 1e-9),
           "and so does a drag of an avar an ancestor reads")
    writer.CommitToStage()

    dial = first.CreateAttribute("avars:space", Sdf.ValueTypeNames.Double)
    offered = second.CreateAttribute("avars:space",
                                     Sdf.ValueTypeNames.Double)
    offered.AddConnection(dial.GetPath())
    switch = stage.DefinePrim("/Asset/Rig/Switch", "RigExecSpaceSwitch")
    switch.CreateRelationship("rigExec:target").SetTargets([child.GetPath()])
    for read in (dial, offered):
        switch.CreateRelationship("rigExec:activeSpaceAttribute").SetTargets(
            [read.GetPath()])
        spaceMatch.Forget()
        for asked in (dial, offered):
            _Check(spaceMatch.SwitchTarget(stage, asked.GetPath())
                   == child.GetPath(),
                   "a switch on %s is found from %s"
                   % (read.GetPath(), asked.GetPath()))

    # Two switches of one value: each is found from its own dial, and a
    # switch keeps both controls where they are.
    other = stage.DefinePrim("/Asset/Rig/Other", "RigExecSpaceSwitch")
    other.CreateRelationship("rigExec:target").SetTargets([second.GetPath()])
    other.CreateRelationship("rigExec:activeSpaceAttribute").SetTargets(
        [dial.GetPath()])
    spaceMatch.Forget()
    published = {
        child.GetPath(): [0.0] * 6 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        second.GetPath(): [0.0] * 6 + [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]}
    for asked, control in ((offered, child), (dial, second)):
        _Check(spaceMatch.SwitchTarget(stage, asked.GetPath())
               == control.GetPath(),
               "%s is the dial of %s" % (asked.GetPath(), control.GetPath()))
        plan = spaceMatch.Plan(
            stage, control.GetPath(), asked.GetPath(), 1.0, time,
            read=lambda path: published.get(path.GetPrimPath()))
        _Check(plan.get(child.GetPath().AppendProperty("avars:tx")) == 1.0
               and plan.get(second.GetPath().AppendProperty("avars:tx"))
               == 7.0,
               "switching %s matches both controls" % asked.GetPath())
    spaceMatch.Forget()

    class Limb(object):
        def __init__(self, switchPath):
            self.switchPath = switchPath

    limbs = [Limb(dial.GetPath()), Limb(offered.GetPath()),
             Limb(second.GetAttribute("avars:rx").GetPath())]
    _Check(ikfkMatch.LimbsOnSwitches(stage, limbs, [offered.GetPath()])
           == [limbs[1], limbs[0]],
           "every limb of one source switches, the asked one first")


def main():
    _RegisterSchema()
    groups = [
        ("group transform delta", TestGroupTransformDelta),
        ("group target shares one scope", TestGroupTargetSharesOneScope),
        ("writer authors a time sample", TestWriterAuthorsTimeSample),
        ("proxy avars", TestProxyAvars),
        ("proxy avars in a selection", TestProxySelections),
    ]
    for name, fn in groups:
        fn()
        print("  ok: %s" % name)
    print("RIGEXEC_GIZMO_TARGETS_OK (%d groups)" % len(groups))
    return 0


if __name__ == "__main__":
    sys.exit(main())
