#
# THE SELECTION BOUNDING BOX FOLLOWS THE RIG, in a real usdview.
#
# usdview draws the box of the selection from a value it recomputes when the
# selection or the frame changes, and from a BBoxCache nothing clears on an
# edit. A gizmo drag authors nothing until the release, so without the
# container's refresh the box stays where the control was: through the
# drag, after the commit, after an undo and after Zero Pose.
#
# On examples/ArmShotAnim.usda, with HandIK selected: every check compares the box usdview
# would draw with one computed from scratch at that moment.
#
from pxr import Gf, UsdGeom
from pxr.Usdviewq.qt import QtCore, QtGui, QtWidgets

CONTROL = "/Shot/HeroArm/Rig/Controls/HandIK"


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _Send(app, view, kind, point, button, buttons):
    pos = QtCore.QPointF(float(point[0]), float(point[1]))
    glob = view.mapToGlobal(QtCore.QPoint(int(point[0]), int(point[1])))
    QtWidgets.QApplication.sendEvent(view, QtGui.QMouseEvent(
        kind, pos, QtCore.QPointF(float(glob.x()), float(glob.y())),
        button, buttons, QtCore.Qt.NoModifier))
    app._processEvents()


def _Lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def testUsdviewInputFunction(appController):
    import gizmoUI
    import markingMenuUI

    appController._processEvents()
    api = appController._usdviewApi
    dataModel = api.dataModel
    stageView = appController._stageView
    view = gizmoUI.StageView(api)
    controller = gizmoUI.GetController()
    menu = markingMenuUI.GetMenu(api)
    _Check(controller is not None and menu is not None,
           "the viewport tools and the marking menu are installed")
    _Check(dataModel.viewSettings.showBBoxes,
           "usdview draws the selection box by default")
    QtWidgets.QApplication.setActiveWindow(appController._mainWindow)

    prim = api.stage.GetPrimAtPath(CONTROL)
    _Check(prim and prim.IsValid(), "the stage has %s" % CONTROL)
    dataModel.selection.clearPrims()
    dataModel.selection.addPrim(prim)
    appController._processEvents()
    controller.SetTool(gizmoUI.TOOL_TRANSLATE)
    appController._processEvents()
    _Check(controller.Target() is not None, controller.Reason())

    def Drawn():
        return stageView._selectionBBox.ComputeAlignedRange().GetMidpoint()

    def Fresh():
        cache = UsdGeom.BBoxCache(dataModel.currentFrame,
                                  list(dataModel.includedPurposes),
                                  dataModel.useExtentsHint)
        return cache.ComputeWorldBound(prim).ComputeAlignedRange() \
            .GetMidpoint()

    def Follows(when):
        drawn, fresh = Drawn(), Fresh()
        _Check(Gf.IsClose(drawn, fresh, 1e-6),
               "%s the drawn selection box is the control's: drawn %s, "
               "computed %s" % (when, drawn, fresh))

    rest = Fresh()
    Follows("Before any edit")

    # --- a drag: nothing is authored, the box follows the preview -------
    positions = controller.HandleScreenPositions()
    a, b = positions["x"][0], positions["x"][-1]
    start, end = _Lerp(a, b, 0.5), _Lerp(a, b, 0.9)
    left, none = QtCore.Qt.LeftButton, QtCore.Qt.NoButton
    _Send(appController, view, QtCore.QEvent.MouseButtonPress, start,
          left, left)
    _Check(controller.IsDragging(), "the press started a drag")
    for i in (1, 2, 3):
        _Send(appController, view, QtCore.QEvent.MouseMove,
              _Lerp(start, end, i / 3.0), none, left)
        Follows("At drag sample %d" % i)
    dragged = Fresh()
    _Check((dragged - rest).GetLength() > 1e-3,
           "the drag moved the control: %s -> %s" % (rest, dragged))

    # --- the release commits; the box stays with the control ------------
    _Send(appController, view, QtCore.QEvent.MouseButtonRelease, end,
          left, none)
    _Check(not controller.IsDragging(), "the release ended the drag")
    Follows("After the commit")
    _Check(Gf.IsClose(Fresh(), dragged, 1e-6),
           "the commit is where the drag ended")

    # --- undo ------------------------------------------------------------
    controller.Undo()
    appController._processEvents()
    Follows("After undo")
    _Check(Gf.IsClose(Fresh(), rest, 1e-6), "undo is back at rest")

    # --- an aborted drag goes back with the control ----------------------
    _Send(appController, view, QtCore.QEvent.MouseButtonPress, start,
          left, left)
    _Send(appController, view, QtCore.QEvent.MouseMove, end, none, left)
    Follows("Mid-drag, before Escape,")
    try:
        from PySide6 import QtTest
    except ImportError:
        from PySide2 import QtTest
    view.setFocus()
    QtTest.QTest.keyClick(view, QtCore.Qt.Key_Escape)
    appController._processEvents()
    _Check(not controller.IsDragging(), "Escape ended the drag")
    Follows("After an aborted drag")
    _Check(Gf.IsClose(Fresh(), rest, 1e-6), "the abort is back at rest")

    # --- Zero Pose -------------------------------------------------------
    controller.Redo()
    appController._processEvents()
    Follows("After redo")
    _Check(Gf.IsClose(Fresh(), dragged, 1e-6), "redo is the drag again")
    # A flick South, as tests/testUsdviewMarkingMenu.py does it: the menu
    # reads its clock, so a held one makes the gesture a flick.
    clock = [0.0]
    menu.clock = lambda: clock[0]
    spot = next((p for p in ((8.0, view.height() - 8.0), (8.0, 8.0))
                 if not menu.HoveredControls(p)), None)
    _Check(spot is not None, "there is empty viewport to click")
    right = QtCore.Qt.RightButton
    clock[0] += 1000.0
    _Send(appController, view, QtCore.QEvent.MouseButtonPress, spot,
          right, right)
    for i in (1, 2, 3):
        clock[0] += 10.0
        _Send(appController, view, QtCore.QEvent.MouseMove,
              (spot[0], spot[1] + 20.0 * i), none, right)
    clock[0] += 10.0
    _Send(appController, view, QtCore.QEvent.MouseButtonRelease,
          (spot[0], spot[1] + 60.0), right, none)
    _Check(menu.lastCommand == ("ZeroPose", None),
           "South is Zero pose: %r" % (menu.lastCommand,))
    Follows("After Zero Pose")
    _Check(Gf.IsClose(Fresh(), rest, 1e-6), "Zero Pose is back at rest")

    # --- an edit with no box drawn shows once one is ---------------------
    dataModel.viewSettings.showBBoxes = False
    appController._processEvents()
    controller.Undo()
    appController._processEvents()
    _Check(Gf.IsClose(Fresh(), dragged, 1e-6), "undo is the drag again")
    dataModel.viewSettings.showBBoxes = True
    appController._processEvents()
    Follows("With the boxes shown again")
    dataModel.selection.clearPrims()
    appController._processEvents()
    controller.Undo()
    appController._processEvents()
    dataModel.selection.addPrim(prim)
    appController._processEvents()
    Follows("Selected after an edit")

    print("SELECTION_BBOX_OK")
