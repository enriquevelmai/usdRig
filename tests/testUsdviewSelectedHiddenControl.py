#
# A SELECTED CONTROL IS ALWAYS DRAWN, end to end.
#
# A rig hides controls by driving guide:displayOpacity from a dial: the IK
# set while a limb is in FK, a visibility tier. A control picked in the
# outliner, a picker or a selection set must still show, and hide again
# once it is deselected. Like testUsdviewIkFkOpacity.py, every assertion
# is about the DRAWN opacity -- the displayOpacity primvar the terminal
# Hydra scene index carries on the control's rigGuideCtrl child -- and
# the selection is a viewer state: nothing is authored, nothing is
# republished.
#
# Opened on examples/biped/Biped.usda, whose limb controls are wired to
# their IK/FK dials.
#
import ctypes

from pxr import Sdf, Usd, UsdUtils

GUIDE_CHILD = "rigGuideCtrl"
OPACITY = "guide:displayOpacity"
EPS = 1e-6


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _Generation(dll, stage):
    stageId = UsdUtils.StageCache.Get().GetId(stage)
    return dll.RigExecImaging_GetGenerationForStage(
        stageId.ToLongInt() if stageId.IsValid() else -1)


def _LoadDll():
    from rigExecUsdview import ImagingLibraryPath
    dll = ctypes.CDLL(ImagingLibraryPath())
    dll.RigExecImaging_GetGenerationForStage.argtypes = [ctypes.c_longlong]
    dll.RigExecImaging_GetGenerationForStage.restype = ctypes.c_longlong
    return dll


def _Observer():
    """A HydraObserver on the app's own TERMINAL scene index."""
    from pxr.Usdviewq._usdviewq import HydraObserver
    names = HydraObserver.GetRegisteredSceneIndexNames()
    _Check(bool(names), "usdview registered scene indices")
    observer = HydraObserver()
    observer.TargetToNamedSceneIndex(names[-1])
    return observer


def _DrawnOpacity(observer, controlPath):
    """The opacity the control's synthesized guide draws, or None."""
    primType, dataSource = observer.GetPrim(
        Sdf.Path(controlPath).AppendChild(GUIDE_CHILD))
    if not dataSource or "primvars" not in dataSource.GetNames():
        return None
    primvars = dataSource.Get("primvars")
    if not primvars or "displayOpacity" not in primvars.GetNames():
        return None
    value = primvars.Get("displayOpacity").Get("primvarValue")
    return float(value.GetValue(0.0)[0]) if value else None


def _Near(a, b):
    return a is not None and abs(a - b) < EPS


def testUsdviewInputFunction(appController):
    appController._processEvents()
    api = appController._usdviewApi
    stage = api.stage
    dll = _LoadDll()
    _Check(_Generation(dll, stage) >= 1, "RigExec activated on the biped")
    observer = _Observer()
    selection = api.dataModel.selection
    selection.clearPrims()
    appController._processEvents()

    # Two controls a dial has faded: the one to select, and a bystander.
    faded = []
    for prim in stage.Traverse():
        if (prim.GetTypeName() == "RigExecControl"
                and prim.GetAttribute(OPACITY).HasAuthoredConnections()):
            drawn = _DrawnOpacity(observer, prim.GetPath())
            if drawn is not None and drawn < 1.0 - EPS:
                faded.append((prim.GetPath(), drawn))
        if len(faded) == 2:
            break
    _Check(len(faded) == 2,
           "the biped opens with a limb's inactive controls faded: %s"
           % faded)
    (hidden, hiddenDrawn), (other, otherDrawn) = faded

    generation = _Generation(dll, stage)
    selection.setPrimPath(hidden)
    appController._processEvents()
    _Check(_Near(_DrawnOpacity(observer, hidden), 1.0),
           "selected, the faded control %s is fully drawn: %s"
           % (hidden, _DrawnOpacity(observer, hidden)))
    _Check(_Near(_DrawnOpacity(observer, other), otherDrawn),
           "the control beside it is not")
    _Check(_Generation(dll, stage) == generation
           and not stage.GetSessionLayer().GetPrimAtPath(hidden),
           "showing it evaluated nothing and authored nothing")

    selection.setPrimPath(other)
    appController._processEvents()
    _Check(_Near(_DrawnOpacity(observer, hidden), hiddenDrawn)
           and _Near(_DrawnOpacity(observer, other), 1.0),
           "deselected it fades again, and the newly selected one shows")

    selection.clearPrims()
    appController._processEvents()
    _Check(_Near(_DrawnOpacity(observer, other), otherDrawn),
           "with nothing selected every control is back to the rig's fade")

    # A control hidden by an unconnected zero has no guide at all, and no
    # bounds to frame: selected it has both, and loses them again.
    plain = None
    for prim in stage.Traverse():
        if (prim.GetTypeName() == "RigExecControl"
                and not prim.GetChildren()
                and not prim.GetAttribute(OPACITY).HasAuthoredConnections()
                and _DrawnOpacity(observer, prim.GetPath()) is not None):
            plain = prim
            break
    _Check(plain is not None, "the biped has a leaf control no dial fades")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        plain.GetAttribute(OPACITY).Set(0.0)
    appController._processEvents()
    dataModel = api.dataModel
    _Check(_DrawnOpacity(observer, plain.GetPath()) is None
           and dataModel.computeWorldBound(plain).GetRange().IsEmpty(),
           "at an unconnected zero %s draws and bounds nothing"
           % plain.GetPath())
    selection.setPrimPath(plain.GetPath())
    appController._processEvents()
    _Check(_Near(_DrawnOpacity(observer, plain.GetPath()), 1.0)
           and not dataModel.computeWorldBound(plain).GetRange().IsEmpty(),
           "selected it is drawn, and has bounds to frame")
    selection.clearPrims()
    appController._processEvents()
    _Check(_DrawnOpacity(observer, plain.GetPath()) is None,
           "deselected it is gone again")
    print("RIGEXEC_SELECTED_HIDDEN_CONTROL_OK")
