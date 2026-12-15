#
# PROXY AVARS in the viewer, end to end.
#
# A proxy avar is an avar with one connection to an avar of a control
# (docs/concepts/proxy-avars.md, rigexec.proxy_source). The viewer edits,
# keys, zeroes and displays the SOURCE when the animator acts on the proxy,
# and authors nothing on the connected attribute.
#
# Opened on tests/fixtures/proxy_avars.usda: Main owns avars:rz and
# avars:ikfk; Arm, the first control of a two-joint FK chain, carries both
# as proxies; Driven.avars:tx is connected to a math output, which is the
# rig's own wiring and stays refused. Every edit lands in the session layer.
#
from pxr import Gf, Sdf, Usd

RIG = "/ProxyAsset/Rig"
CONTROLS = RIG + "/Controls/"
MAIN = CONTROLS + "Main"
ARM = CONTROLS + "Arm"
DRIVEN = CONTROLS + "Driven"
SEG2 = RIG + "/Joints/Seg1/Seg2"
FRAME = 5.0


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


class _Evaluator(object):
    """Joint origins from the native evaluator, on a twin stage over
    usdview's own layers (see testUsdviewAvarEditor._Evaluator)."""

    def __init__(self, stage):
        import rigexec
        self.stage = Usd.Stage.Open(stage.GetRootLayer(),
                                    stage.GetSessionLayer())
        self.rig = rigexec.Rig(self.stage, RIG)
        self.rig.compile()

    def Origin(self, path, frame):
        pose = self.rig.evaluate(float(frame))
        return Gf.Vec3d(*pose.joint_frame(path, True).origin)


def _Select(appController, path):
    prim = appController._usdviewApi.stage.GetPrimAtPath(path)
    _Check(prim, "the stage has %s" % path)
    appController._dataModel.selection.setPrim(prim)
    appController._processEvents()
    return prim


def _TypeValue(appController, row, text):
    row.field.setText(text)
    row.field.editingFinished.emit()
    appController._processEvents()


def _Mouse(QtCore, QtGui, view, kind, x, y, buttons):
    pos = QtCore.QPointF(float(x), float(y))
    glob = view.mapToGlobal(QtCore.QPoint(int(x), int(y)))
    return QtGui.QMouseEvent(kind, pos, QtCore.QPointF(glob),
                             QtCore.Qt.LeftButton, buttons,
                             QtCore.Qt.NoModifier)


def _DragRing(appController, controller, name):
    """A quarter of the rotate ring `name`, as the mouse delivers it."""
    from pxr.Usdviewq.qt import QtCore, QtGui, QtWidgets
    import gizmoUI
    view = gizmoUI.StageView(appController._usdviewApi)
    positions = controller.HandleScreenPositions()
    _Check(name in positions, "ring %r is drawn, not just %s"
           % (name, sorted(positions)))
    points = positions[name]
    # Off the ring's first point, where the other two rings cross it.
    start, end = points[2 % len(points)], points[8 % len(points)]

    def Send(kind, point, buttons):
        QtWidgets.QApplication.sendEvent(view, _Mouse(
            QtCore, QtGui, view, kind, point[0], point[1], buttons))
        appController._processEvents()

    Send(QtCore.QEvent.Type.MouseButtonPress, start, QtCore.Qt.LeftButton)
    _Check(controller.IsDragging(), "the press started a drag")
    for i in range(1, 5):
        t = i / 4.0
        Send(QtCore.QEvent.Type.MouseMove,
             (start[0] + (end[0] - start[0]) * t,
              start[1] + (end[1] - start[1]) * t), QtCore.Qt.LeftButton)
    Send(QtCore.QEvent.Type.MouseButtonRelease, end, QtCore.Qt.NoButton)
    _Check(not controller.IsDragging(), "the release ended the drag")


def testUsdviewInputFunction(appController):
    import avarEditorUI
    import gizmoUI
    import markingMenuUI
    import rigExecUsdview
    import rigexec
    import timelineKeysModel

    appController._processEvents()
    api = appController._usdviewApi
    stage = api.stage
    session = stage.GetSessionLayer()
    if stage.GetEditTarget().GetLayer() != session:
        stage.SetEditTarget(Usd.EditTarget(session))
    appController._dataModel.playing = False
    appController._processEvents()
    appController._dataModel.currentFrame = Usd.TimeCode(FRAME)
    appController._processEvents()
    frame = appController._dataModel.currentFrame

    source = stage.GetAttributeAtPath(MAIN + ".avars:rz")
    proxyPath = Sdf.Path(ARM + ".avars:rz")
    _Check(rigexec.proxy_source(stage.GetAttributeAtPath(proxyPath))
           == source, "the fixture's Arm.avars:rz is a proxy of Main's")
    evaluator = _Evaluator(stage)
    rest = evaluator.Origin(SEG2, FRAME)

    def Untouched(what):
        _Check(session.GetAttributeAtPath(proxyPath) is None,
               "%s authored nothing on the connected attribute" % what)

    def Animated():
        return source.HasSpline() or source.GetNumTimeSamples() > 0

    # --- 1. the editor lists the proxy and marks it -----------------------
    arm = _Select(appController, ARM)
    undo = rigExecUsdview._container._UndoStack()
    avarEditorUI.OpenAvarEditorPanel(api, undo)
    appController._processEvents()
    panel = avarEditorUI.AvarEditorPanel._instance
    _Check(panel is not None and panel._header.toolTip() == ARM,
           "the panel opened on the proxy's control")
    rz = panel.Row("rz")
    _Check(rz is not None and rz.channel.proxyOf == source.GetPath(),
           "the rz row is a proxy of Main.avars:rz")
    _Check(rz.label.font().underline() and "proxy" in rz.label.toolTip()
           and str(source.GetPath()) in rz.label.toolTip(),
           "and is marked as one: %r" % rz.label.toolTip())
    _Check("proxy of another control: rz (Main), ikfk (Main)"
           in panel._note.text(), "the note names them: %r"
           % panel._note.text())
    _Check(not panel.Row("rx").label.font().underline(),
           "an avar of its own is not marked")

    # --- 2. a typed value keys the SOURCE, and the rig follows ------------
    _TypeValue(appController, rz, "90")
    _Check(abs(source.Get(frame) - 90.0) < 1e-9 and Animated(),
           "typing 90 keyed Main.avars:rz: %s" % source.Get(frame))
    Untouched("the edit")
    _Check(rz.badge.text() == "key" and float(rz.field.text()) == 90.0,
           "the proxy row shows the key: %r %r"
           % (rz.badge.text(), rz.field.text()))
    moved = evaluator.Origin(SEG2, FRAME)
    _Check((moved - Gf.Vec3d(0.0, 7.0, 0.0)).GetLength() < 1e-6
           and (moved - rest).GetLength() > 1.0,
           "the proxy's chain turned 90 degrees: %s" % moved)
    _Check(undo.UndoText() == "Set rz", "one undo entry: %r"
           % undo.UndoText())

    # --- 3. the timeline shows the source's keys for the proxy's control --
    curves = timelineKeysModel.KeyedCurves(stage, [], [arm.GetPath()])
    _Check(curves == [source.GetPath()]
           and timelineKeysModel.KeyFrames(stage, curves) == [FRAME],
           "the timeline lists Main.avars:rz at frame 5: %s" % curves)

    # --- 4. undo restores the source; redo keys it again ------------------
    undo.Undo()
    appController._processEvents()
    _Check(not Animated() and source.Get(frame) == 0.0,
           "undo removed the key from the source")
    _Check(float(rz.field.text() or 0) == 0.0, "and the row follows")
    undo.Redo()
    appController._processEvents()
    _Check(abs(source.Get(frame) - 90.0) < 1e-9, "redo keyed it again")
    Untouched("undo and redo")

    # --- 5. the source's own row and the proxy's are one value ------------
    _Select(appController, MAIN)
    own = panel.Row("rz")
    _Check(own.channel.proxyOf is None and float(own.field.text()) == 90.0
           and not own.label.font().underline(),
           "Main shows the same value, unmarked")
    _Select(appController, ARM)
    rz = panel.Row("rz")

    # --- 6. reset keys the source's rest value ----------------------------
    rz.resetButton.click()
    appController._processEvents()
    _Check(abs(source.Get(frame)) < 1e-9 and Animated(),
           "reset keyed 0 on the source: %s" % source.Get(frame))
    Untouched("the reset")
    _Check((evaluator.Origin(SEG2, FRAME) - rest).GetLength() < 1e-6,
           "and the chain is back at rest")

    # --- 7. a gizmo handle on the proxy writes the source -----------------
    controller = gizmoUI.GetController()
    _Check(controller is not None, "the gizmo controller is installed")
    controller.SetTool(gizmoUI.TOOL_ROTATE)
    appController._processEvents()
    _Check(controller.Target() is not None,
           "the proxy's control takes a gizmo: %s" % controller.Reason())
    _DragRing(appController, controller, "z")
    dragged = source.Get(frame)
    _Check(abs(dragged) > 1.0, "the ring turned Main.avars:rz: %s" % dragged)
    Untouched("the drag")
    _Check(abs(float(panel.Row("rz").field.text()) - dragged) < 1e-2,
           "the proxy row shows the dragged value")
    controller.Undo()
    appController._processEvents()
    _Check(abs(source.Get(frame)) < 1e-9, "undoing the drag restores it")

    # --- 8. key and zero from the marking menu ----------------------------
    menu = markingMenuUI.GetMenu(api)
    _Check(menu is not None, "the marking menu is installed")
    undo.Undo()                                     # the reset
    undo.Undo()                                     # the typed key
    appController._processEvents()
    _Check(not Animated() and session.GetAttributeAtPath(
        source.GetPath()) is None, "the session is clean again")
    menu._controls = [ARM]
    menu._DoKeySelection(None)
    appController._processEvents()
    _Check(Animated(), "Key Selection keyed the source")
    Untouched("Key Selection")
    menu._DoZeroPose(None)
    appController._processEvents()
    _Check(not Animated() and source.Get(frame) == 0.0,
           "Zero Pose cleared the source and its key")
    Untouched("Zero Pose")

    # --- 9. a connection to anything else keeps the refusal ---------------
    _Select(appController, DRIVEN)
    _Check(controller.Target() is None
           and "avars:tx is connected" in controller.Reason(),
           "an avar wired to a math output is refused: %r"
           % controller.Reason())
    tx = panel.Row("tx")
    _Check(tx.channel.proxyOf is None and not tx.label.font().underline()
           and "proxy" not in panel._note.text(),
           "and the editor does not call it a proxy")

    print("RIGEXEC_PROXY_AVARS_OK editor value, key, reset, undo; timeline; "
          "gizmo ring %.3f; marking menu key and zero; math output refused"
          % dragged)
