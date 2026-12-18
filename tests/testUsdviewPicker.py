#
# THE CONTROL PICKER, end to end.
#
# The point of the panel is that clicking a button selects the control in
# usdview's OWN data model -- which is what makes the Avar Editor and the
# viewport gizmo follow it without the picker knowing anything about avars.
# So that is what this asserts: a click through the real Qt signal changes
# `dataModel.selection`, and a selection made elsewhere lights the matching
# button.
#
# It also pins the two facts that would silently rot:
#   * the picker is read from SCENE DATA -- RigExecPicker prims in the
#     stage's layer stack, found by type -- with one outer tab per
#     character and the panels nested inside it;
#   * a stage WITHOUT the picker layer has no picker at all -- there is
#     no sidecar file and no fallback to one;
#   * every "live" button's targets really are RigExecControl prims on this
#     stage, so liveness reflects the rig rather than a stale bake.
#
import os

from pxr import Sdf, Usd, UsdGeom

RIG = "/Biped/Rig"


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


from pxr.Usdviewq.qt import QtCore, QtGui, QtWidgets


def _GuideDrawnVisible(controlPath):
    """Whether the terminal Hydra scene index draws `controlPath`'s guide
    visible: True, False, or None when it has no guide or no visibility."""
    from pxr.Usdviewq._usdviewq import HydraObserver
    names = HydraObserver.GetRegisteredSceneIndexNames()
    if not names:
        return None
    observer = HydraObserver()
    observer.TargetToNamedSceneIndex(names[-1])
    _, dataSource = observer.GetPrim(
        Sdf.Path(controlPath).AppendChild("rigGuideCtrl"))
    if not dataSource or "visibility" not in dataSource.GetNames():
        return None
    visibility = dataSource.Get("visibility")
    value = visibility.Get("visibility") if visibility else None
    return bool(value.GetValue(0.0)) if value else None


def _RigExecMenu(appController):
    menus = {}
    for child in appController._mainWindow.menuBar().children():
        if isinstance(child, QtWidgets.QMenu):
            menus[str(child.title()).replace("&", "")] = child
    return menus


def _Submenu(menu, title):
    for action in menu.actions():
        if action.menu() is not None and action.text() == title:
            return action.menu()
    return None


def _Trigger(menu, title):
    for action in menu.actions():
        if action.text() == title:
            action.trigger()
            return True
    return False


def testUsdviewInputFunction(appController):
    import pickerUI
    import pickerModel
    import pickerScene

    appController._processEvents()
    api = appController._usdviewApi
    stage = api.stage

    # --- 1. registered, in the RigExec menu only ------------------------
    reg = appController._plugRegistry
    _Check(reg.getCommandPlugin("RigExecUsdviewContainer.picker") is not None,
           "RigExec -> Control Picker is registered")
    menus = _RigExecMenu(appController)
    _Check("RigExec" in menus, "there is a RigExec menu: %s" % sorted(menus))
    rigMenu = _Submenu(menus["RigExec"], "Animation Editors")
    _Check(rigMenu is not None, "RigExec has an Animation Editors submenu")
    _Check("Control Picker" in [a.text() for a in rigMenu.actions()],
           "RigExec -> Animation Editors carries it")
    window = menus.get("Window")
    if window is not None:
        _Check("Control Picker" not in [a.text() for a in window.actions()],
               "and the Window menu does not")

    # --- 2. the picker is SCENE DATA, found by type ---------------------
    prims = pickerScene.find(stage)
    _Check(prims, "the stage carries at least one RigExecPicker prim")
    for prim in prims:
        _Check(str(prim.GetTypeName()) == "RigExecPicker",
               "%s is a RigExecPicker" % prim.GetPath())

    # NO SIDECAR, and no fallback to one. A stage without the picker
    # layer simply has no picker, which is what makes the layer the
    # single place the picker comes from.
    _Check(not hasattr(pickerModel, "load_for"),
           "the JSON loader is gone from pickerModel")
    other = Usd.Stage.Open(os.path.join(os.path.dirname(
        stage.GetRootLayer().realPath), "Biped.usda"))
    _Check(not pickerScene.find(other),
           "a stage without the picker layer carries no picker")

    _Check(_Trigger(rigMenu, "Control Picker"), "the menu item triggered")
    appController._processEvents()
    panel = pickerUI.PickerPanel.GetInstance(api)
    _Check(panel is not None, "the panel was created")
    picker = panel._picker
    _Check(picker is not None, "the panel loaded a picker")

    live, dead, deco = picker.coverage()
    _Check(live > 20, "a useful number of buttons are live, got %d" % live)
    _Check(dead == 0,
           "no button is drawn that cannot be clicked, got %d" % dead)

    # TABS NEST: one outer tab per character, its panels inside. The
    # Facial panel is skipped while the face rig is unported, so the
    # inner count is "the panels we build views for", not len(panels).
    _Check(panel._tabs.count() == len(panel._pickers),
           "one outer tab per character: %d vs %d"
           % (panel._tabs.count(), len(panel._pickers)))
    inner = panel._tabs.widget(0)
    _Check(isinstance(inner, QtWidgets.QTabWidget),
           "the character tab holds a tab widget, got %r" % type(inner))
    _Check(inner.count() == len(panel._views),
           "one inner tab per built panel: %d vs %d"
           % (inner.count(), len(panel._views)))
    _Check(panel._tabs.tabText(0) == picker.name,
           "the outer tab is named for the character: %r vs %r"
           % (panel._tabs.tabText(0), picker.name))

    # --- 3. every live button really points at a control on this stage --
    for button in picker.buttons:
        if not button.live:
            continue
        for target in button.targets:
            prim = stage.GetPrimAtPath(target)
            _Check(prim and prim.IsValid(),
                   "live button %s targets a real prim: %s"
                   % (button.id, target))
            _Check(str(prim.GetTypeName())
                   in ("RigExecControl", "RigExecJoint"),
                   "%s is drivable (control or joint), got %s"
                   % (target, prim.GetTypeName()))

    # --- 4. a CLICK selects, through usdview's data model ---------------
    body = next((p for p in picker.panels if p.label == "Body"),
                picker.panels[0])
    view = next(v for v in panel._views if v._panel.id == body.id)
    target = next(b for b in picker.visible(body.id)
                  if b.live and len(b.targets) == 1)

    selection = appController._dataModel.selection
    selection.clearPrims()
    appController._processEvents()

    view.picked.emit([target], "replace")
    appController._processEvents()
    chosen = [str(p.GetPath()) for p in selection.getPrims()
              if p and p.IsValid()]
    _Check(chosen == target.targets,
           "the click selected %s, got %s" % (target.targets, chosen))

    # ...and Shift adds rather than replaces.
    second = next(b for b in picker.visible(body.id)
                  if b.live and len(b.targets) == 1
                  and b.targets != target.targets)
    view.picked.emit([second], "toggle")
    appController._processEvents()
    chosen = set(str(p.GetPath()) for p in selection.getPrims()
                 if p and p.IsValid())
    _Check(chosen == set(target.targets) | set(second.targets),
           "shift-click TOGGLED the second one in: expected %s, got %s"
           % (set(target.targets) | set(second.targets), chosen))

    # ...and shift on something already selected takes it back out, which
    # is the half that makes the gesture usable for trimming.
    view.picked.emit([second], "toggle")
    appController._processEvents()
    chosen = set(str(p.GetPath()) for p in selection.getPrims()
                 if p and p.IsValid())
    _Check(chosen == set(target.targets),
           "shift again removed it: expected %s, got %s"
           % (set(target.targets), chosen))

    # Ctrl only ever subtracts.
    view.picked.emit([target], "remove")
    appController._processEvents()
    # `clearPrims` leaves the PSEUDO-ROOT selected, not nothing -- so
    # "empty" here means "no real prim", which is what the animator sees.
    left = [str(p.GetPath()) for p in selection.getPrims()
            if p and p.IsValid() and not p.IsPseudoRoot()]
    _Check(not left, "ctrl-click removed the last one, got %s" % left)
    view.picked.emit([target, second], "replace")
    appController._processEvents()

    # A marquee is the same path: buttons whose box the band touches.
    band = picker.within(body.id, target.x - 1, target.y - 1,
                         target.x + target.w + 1, target.y + target.h + 1)
    _Check(any(b.id == target.id for b in band),
           "the marquee catches a button it overlaps (%d found)" % len(band))

    # --- 5. selecting elsewhere lights the button ----------------------
    selection.clearPrims()
    selection.setPrim(stage.GetPrimAtPath(target.targets[0]))
    appController._processEvents()
    panel._OnSelectionChanged()
    _Check(view._selected == set(target.targets),
           "the view mirrors the selection: %s" % view._selected)
    lit = picker.buttons_for(target.targets)
    _Check(any(b.id == target.id for b in lit),
           "and the matching button is among those lit (%d)" % len(lit))

    selection.clearPrims()
    appController._processEvents()

    # --- 6. the IK/FK buttons actually switch ---------------------------
    # Attribute buttons are not only the limb switches: the space
    # switches are bound the same way (twelve of them, on spaces:active),
    # so the four this section is about are picked out by the channel
    # they drive rather than by being all there is.
    bound = [b for b in picker.buttons if b.attr_target]
    switches = [b for b in bound
                if b.attr_target["attr"] == "avars:ikfk"]
    _Check(len(switches) == 4,
           "all four limb IK/FK switches are bound, got %d of %d attribute "
           "buttons" % (len(switches), len(bound)))
    # avars:space is the eye look-at's weight.
    _Check(all(b.attr_target["attr"] in ("avars:ikfk", "avars:space",
                                         "spaces:active")
               for b in bound),
           "every attribute button drives a channel this test knows: %s"
           % sorted(set(b.attr_target["attr"] for b in bound)))
    switch = switches[0]
    target = switch.attr_target
    prim = stage.GetPrimAtPath(target["path"])
    _Check(prim and prim.IsValid(),
           "the switch points at a real control: %s" % target["path"])
    attr = prim.GetAttribute(target["attr"])
    _Check(attr and attr.IsValid(),
           "%s carries %s" % (target["path"], target["attr"]))

    # Read at the panel's frame: a switch authors through the gizmo's
    # writer, which keys the channel there in animation mode.
    frame = panel._Frame()
    before = float(attr.Get(frame))
    view.picked.emit([switch], "replace")
    appController._processEvents()
    after = float(attr.Get(frame))
    _Check(after != before,
           "clicking the switch changed %s: %g -> %g"
           % (target["attr"], before, after))
    _Check(after in (0.0, 1.0), "and wrote a blend weight, got %g" % after)

    # the conventional enum is "IK,FK" (0 = IK) while ours is the blend weight
    # (0 = FK). If that inversion is wrong the label reads backwards, so
    # assert the label and the number agree.
    _Check((switch.value == "IK") == (after == 1.0),
           "label %r agrees with weight %g" % (switch.value, after))

    view.picked.emit([switch], "replace")
    appController._processEvents()
    _Check(float(attr.Get(frame)) == before,
           "clicking again cycled back to %g" % before)

    # --- 6b. the switch MATCHES ------------------------------------------
    # The half taking over is posed onto the joints first, so a switch
    # moves nothing: pose the left arm in FK, switch it, and the joints
    # stay put while the IK control and pole are written; one undo puts
    # every channel back.
    import gizmoTargets
    import ikfkMatch
    limbs = ikfkMatch.FindLimbs(stage)
    arm = next(b for b in switches
               if b.attr_target["path"].endswith("/L_Arm"))
    limb = ikfkMatch.LimbFor(limbs, Sdf.Path(arm.attr_target["path"]))
    _Check(limb is not None and limb.switchPath ==
           Sdf.Path(arm.attr_target["path"]).AppendProperty(
               arm.attr_target["attr"]),
           "the L_Arm button drives a limb ikfkMatch found")

    def RefreshPickerHandles():
        # Undo can remove session ancestor specs and resync the whole picker.
        # Assert against the current UI records after that rebuild.
        nonlocal picker, body, view, switches, arm
        picker = next(p for p in panel.Pickers() if p.path == picker.path)
        body = next(p for p in picker.panels if p.id == body.id)
        view = next(v for v in panel._views if v._panel.id == body.id)
        switches = [b for b in picker.buttons if b.attr_target and
                    b.attr_target["attr"] == "avars:ikfk"]
        arm = next(b for b in switches if b.id == arm.id and b.parent == arm.parent)

    def CurrentButton(button):
        return next(b for b in picker.buttons
                    if b.id == button.id and b.parent == button.parent)

    pose = {limb.switchPath: limb.fkValue,
            limb.fkControls[0].AppendProperty("avars:rz"): -30.0,
            limb.fkControls[0].AppendProperty("avars:rx"): 20.0,
            limb.fkControls[1].AppendProperty("avars:rz"): -45.0,
            limb.fkControls[2].AppendProperty("avars:ry"): 15.0}
    for path, value in pose.items():
        gizmoTargets.SetAnimated(stage.GetAttributeAtPath(path), value, frame)
    appController._processEvents()
    evaluate = ikfkMatch.Evaluator(stage, limb.rigRoot)
    ikChannels = [limb.ikControl.AppendProperty("avars:" + n)
                  for n in ("tx", "ty", "tz", "rx", "ry", "rz")] +         [limb.pole.AppendProperty("avars:" + n) for n in ("tx", "ty", "tz")]

    def Read(paths):
        return [float(stage.GetAttributeAtPath(p).Get(frame) or 0.0)
                for p in paths]

    channelsBefore = Read(ikChannels)
    jointsBefore = [ikfkMatch.JointFrame(evaluate({}, frame), j)
                    for j in limb.joints]
    switchAttr = stage.GetAttributeAtPath(limb.switchPath)
    view.picked.emit([arm], "replace")
    appController._processEvents()
    _Check(float(switchAttr.Get(frame)) == limb.ikValue,
           "the matched switch put L_Arm in IK, got %g"
           % float(switchAttr.Get(frame)))
    jointsAfter = [ikfkMatch.JointFrame(evaluate({}, frame), j)
                   for j in limb.joints]
    moved = max((a.ExtractTranslation() - b.ExtractTranslation())
                .GetLength() for a, b in zip(jointsBefore, jointsAfter))
    _Check(moved < 1e-5,
           "switching L_Arm to IK moved its joints by %.3g" % moved)
    channelsAfter = Read(ikChannels)
    _Check(channelsAfter != channelsBefore,
           "the IK control and pole were matched: %s" % channelsAfter)
    _Check("matched" in panel._status.text(),
           "the status says it matched: %r" % panel._status.text())
    switchUndo = getattr(panel, "_undo", None)
    _Check(switchUndo is not None and switchUndo.CanUndo(),
           "the matched switch pushed an undo entry")
    if switchUndo is not None and switchUndo.CanUndo():
        switchUndo.Undo()
        appController._processEvents()
        RefreshPickerHandles()
        _Check(float(switchAttr.Get(frame)) == limb.fkValue and
               Read(ikChannels) == channelsBefore,
               "one undo restored the switch and every matched channel")

    # --- 6c. ...and from usdview's right-click menu, per control ---------
    # The prim menu (hierarchy and viewport right-click) offers "Switch
    # R_Arm to IK" on a control of a switchable limb and nothing on any
    # other prim; choosing it switches that limb, matched.
    import rigExecUsdview
    from pxr.Usdviewq.usdviewApi import UsdviewApi
    container = rigExecUsdview.ContainerFor(UsdviewApi(appController))
    _Check(getattr(appController, "_rigExecArcMenuInstalled", False),
           "the prim context menu hook is installed")
    right = next(l for l in limbs if l.switchControl.name == "R_Arm")
    for path, value in {
            right.switchPath: right.fkValue,
            right.fkControls[0].AppendProperty("avars:rz"): -25.0,
            right.fkControls[1].AppendProperty("avars:rz"): -50.0}.items():
        gizmoTargets.SetAnimated(stage.GetAttributeAtPath(path), value, frame)
    appController._processEvents()
    rightJoints = [ikfkMatch.JointFrame(evaluate({}, frame), j)
                   for j in right.joints]
    jaw = next(p for p in stage.Traverse() if p.GetName() == "M_Jaw")
    _Check(container.AppendIkFkItem(QtWidgets.QMenu(), jaw) is None,
           "a face control gets no IK/FK item")
    menu = QtWidgets.QMenu()
    hand = stage.GetPrimAtPath(right.fkControls[2])
    action = container.AppendIkFkItem(menu, hand)
    _Check(action is not None and action.text() == "Switch R_Arm to IK",
           "right-clicking R_Hand offers 'Switch R_Arm to IK', got %r"
           % (action.text() if action is not None else None))
    if action is not None:
        action.trigger()
    appController._processEvents()
    rightSwitch = stage.GetAttributeAtPath(right.switchPath)
    _Check(float(rightSwitch.Get(frame)) == right.ikValue,
           "the right-click switched R_Arm to IK, got %g"
           % float(rightSwitch.Get(frame)))
    movedRight = max(
        (a.ExtractTranslation() - ikfkMatch.JointFrame(
            evaluate({}, frame), j).ExtractTranslation()).GetLength()
        for a, j in zip(rightJoints, right.joints))
    _Check(movedRight < 1e-5,
           "the right-click switch moved R_Arm's joints by %.3g"
           % movedRight)
    if switchUndo is not None and switchUndo.CanUndo():
        switchUndo.Undo()
        appController._processEvents()
        RefreshPickerHandles()
        _Check(float(rightSwitch.Get(frame)) == right.fkValue,
               "undo put R_Arm back in FK")

    # --- 6d. selecting the half the limb is not using switches it ---------
    # In FK the IK control is drawn on the joints (the rig presents it), so
    # selecting it switches L_Arm to IK, matched, before any drag. The
    # picker and the right-click menu follow that switch like any other.
    import gizmoUI
    gizmo = gizmoUI.GetController()
    _Check(gizmo is not None, "the gizmo controller is installed")
    for path, value in pose.items():
        gizmoTargets.SetAnimated(stage.GetAttributeAtPath(path), value, frame)
    appController._processEvents()
    jointsBefore = [ikfkMatch.JointFrame(evaluate({}, frame), j)
                    for j in limb.joints]
    api.ClearPrimSelection()
    appController._processEvents()
    refreshes = []
    refreshTarget = gizmo.RefreshTarget
    gizmo.RefreshTarget = lambda *a, **kw: (refreshes.append(1),
                                            refreshTarget(*a, **kw))[1]
    try:
        api.AddPrimToSelection(stage.GetPrimAtPath(limb.ikControl))
        appController._processEvents()
    finally:
        gizmo.RefreshTarget = refreshTarget
    RefreshPickerHandles()
    _Check(float(switchAttr.Get(frame)) == limb.ikValue,
           "selecting L_ArmIK put L_Arm in IK, got %g"
           % float(switchAttr.Get(frame)))
    _Check(len(refreshes) == 1,
           "the select switch resolved the target once, got %d"
           % len(refreshes))
    moved = max((a.ExtractTranslation() - ikfkMatch.JointFrame(
        evaluate({}, frame), j).ExtractTranslation()).GetLength()
        for a, j in zip(jointsBefore, limb.joints))
    _Check(moved < 1e-5, "the select switch moved L_Arm's joints by %.3g"
           % moved)
    armDial = str(limb.switchPath)
    _Check(view._modes.get(armDial) == "ik" and arm.value == "IK",
           "the picker followed the select switch: mode %r, label %r"
           % (view._modes.get(armDial), arm.value))
    menu = QtWidgets.QMenu()
    action = container.AppendIkFkItem(
        menu, stage.GetPrimAtPath(limb.fkControls[2]))
    _Check(action is not None and action.text() == "Switch L_Arm to FK",
           "the right-click menu followed it: %r"
           % (action.text() if action is not None else None))
    _Check(not gizmo._SwitchPresentedLimbs(),
           "grabbing L_ArmIK, now driving, switches nothing")
    _Check(gizmo.undoStack.Undo(), "the select switch is one undo entry")
    appController._processEvents()
    RefreshPickerHandles()
    _Check(float(switchAttr.Get(frame)) == limb.fkValue and
           view._modes.get(armDial) == "fk" and arm.value == "FK",
           "undo put L_Arm back in FK, in the picker too: %g %r %r"
           % (float(switchAttr.Get(frame)), view._modes.get(armDial),
              arm.value))
    # A grab switches through the same call; _BeginDrag refreshes once
    # after it, so the switch's own notice must refresh nothing.
    refreshes = []
    gizmo.RefreshTarget = lambda *a, **kw: (refreshes.append(1),
                                            refreshTarget(*a, **kw))[1]
    try:
        switched = gizmo._SwitchPresentedLimbs()
    finally:
        gizmo.RefreshTarget = refreshTarget
    _Check(switched and float(switchAttr.Get(frame)) == limb.ikValue,
           "grabbing L_ArmIK in FK switched L_Arm to IK")
    _Check(not refreshes,
           "the grab switch's notice resolved the target %d times"
           % len(refreshes))
    _Check(gizmo.undoStack.Undo(), "the grab switch is one undo entry")
    appController._processEvents()
    RefreshPickerHandles()
    api.ClearPrimSelection()






    drawn = picker.visible(body.id)
    inert = [b for b in drawn if not b.live and not b.decoration]
    _Check(not inert,
           "nothing drawn is unpickable, got %d of %d"
           % (len(inert), len(drawn)))
    _Check(all(b.live or b.decoration for b in drawn),
           "every drawn button is either live or a decoration")

    # And an override that KILLS a control takes its button with it.
    victim = next(b for b in drawn if b.live and not b.decoration)
    session = Usd.EditTarget(stage.GetSessionLayer())
    with Usd.EditContext(stage, session):
        for target in victim.targets:
            stage.OverridePrim(Sdf.Path(target)).SetActive(False)
    again = pickerScene.load_all(stage)[0]
    still = [b for b in again.visible(body.id) if b.id == victim.id]
    _Check(not still,
           "deactivating the control removed its button: %s" % victim.id)
    stage.GetSessionLayer().Clear()
    RefreshPickerHandles()

    modes = panel.Modes()
    _Check(modes, "the panel read the limb dials, got %s" % modes)
    with_modes = picker.visible(body.id, modes=modes)
    _Check(len(with_modes) < len(drawn),
           "applying the modes removes the inactive half: %d vs %d"
           % (len(with_modes), len(drawn)))

    # Flip every arm to IK and the drawn set must change again -- this is
    # the thing the user asked for, so assert the effect not the plumbing.
    flipped = dict(modes)
    for path in flipped:
        # CASE-INSENSITIVE. The dials are on the delivered control names
        # (L_Arm, R_Arm), not the build names (arm_l), so a lowercase
        # "arm" matched nothing and the flip was a no-op comparing a set
        # against itself.
        if "arm" in path.lower():
            flipped[path] = "ik" if flipped[path] == "fk" else "fk"
    after = picker.visible(body.id, modes=flipped)
    _Check(len(after) != len(with_modes),
           "switching the arms changes what is drawn: %d -> %d"
           % (len(with_modes), len(after)))

    # ...and the panel must notice a dial moved from OUTSIDE it -- the
    # Avar Editor, a gizmo on `avars:ikfk`, an undo, a scrub.
    #
    # L_Arm, the DELIVERED name.
    dial = next(p for p in modes if "L_Arm" in p)
    was = modes[dial]
    attr = stage.GetAttributeAtPath(Sdf.Path(dial))
    knob = next(b for b in picker.buttons if b.attr_target
                and dial.startswith(b.attr_target["path"] + "."))
    label = knob.value
    dial_time = panel._Frame()
    requested = 1.0 if was == "fk" else 0.0
    gizmoTargets.SetAnimated(attr, requested, dial_time)
    appController._processEvents()
    RefreshPickerHandles()
    knob = CurrentButton(knob)
    _Check(float(attr.Get(dial_time)) == requested and
           panel.Modes().get(dial) != was and view._modes.get(dial) != was,
           "outside edit to %s at %s: composed %r, panel %r, view %r"
           % (dial, dial_time, attr.Get(dial_time),
              panel.Modes().get(dial), view._modes.get(dial)))
    # The label is BAKED at export, so it has to be read back off the
    # attribute too or the panel contradicts the half it is drawing.
    _Check(knob.value != label,
           "and the switch label followed the rig: %r -> %r"
           % (label, knob.value))
    requested = 0.0 if was == "fk" else 1.0
    gizmoTargets.SetAnimated(attr, requested, dial_time)
    appController._processEvents()
    RefreshPickerHandles()
    knob = CurrentButton(knob)
    _Check(float(attr.Get(dial_time)) == requested and
           panel.Modes().get(dial) == was and
           view._modes.get(dial) == was and knob.value == label,
           "restored outside edit: composed %r, panel %r, view %r, label %r"
           % (attr.Get(dial_time), panel.Modes().get(dial),
              view._modes.get(dial), knob.value))

    # --- 7b. Ctrl Vis: hide and show the rig's controls ----------------
    vis = next((b for b in picker.buttons if b.command == "ctrl_vis"), None)
    _Check(vis is not None, "the picker has a Ctrl Vis button")
    _Check(vis.live and not vis.decoration and vis.checkbox,
           "and it is a live, clickable checkbox")
    controls = panel._ControlPrims(picker)
    _Check(controls and all(p.IsA(pickerScene.CONTROL_TYPE) for p in controls),
           "it collects the rig's actual controls by schema: %d" % len(controls))
    _Check(vis.checked, "ticked while the controls are visible")
    # What Hydra draws, not only what the stage says: hiding the controls
    # changes no rig output, so nothing republishes, and the guides follow
    # their controls' visibility through the scene index alone.
    hand = next(p for p in controls if p.GetName() == "L_Hand")
    _Check(_GuideDrawnVisible(hand.GetPath()) is True,
           "L_Hand's guide is drawn visible before the click, got %r"
           % _GuideDrawnVisible(hand.GetPath()))
    view.picked.emit([vis], "replace")
    appController._processEvents()
    RefreshPickerHandles()
    vis = CurrentButton(vis)
    imageable = UsdGeom.Imageable(hand)
    _Check(all(UsdGeom.Imageable(p).ComputeVisibility(panel._Frame()) == UsdGeom.Tokens.invisible
               for p in controls), "a click hides every control")
    _Check(_GuideDrawnVisible(hand.GetPath()) is False,
           "and Hydra draws L_Hand's guide hidden, got %r"
           % _GuideDrawnVisible(hand.GetPath()))
    _Check(all(stage.GetSessionLayer().GetPropertyAtPath(
               p.GetPath().AppendProperty("visibility")) for p in controls),
           "with opinions on controls in the session layer, not the rig's files")
    _Check(not vis.checked, "and the tick clears")
    view.picked.emit([vis], "replace")
    appController._processEvents()
    RefreshPickerHandles()
    vis = CurrentButton(vis)
    _Check(pickerScene.controls_visible(controls, panel._Frame()),
           "a second click shows them again")
    _Check(_GuideDrawnVisible(hand.GetPath()) is True,
           "and Hydra draws L_Hand's guide again, got %r"
           % _GuideDrawnVisible(hand.GetPath()))
    _Check(vis.checked, "and the tick comes back")
    # Hidden from outside the picker: the tick follows.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    appController._processEvents()
    RefreshPickerHandles()
    vis = CurrentButton(vis)
    _Check(not vis.checked, "the tick follows a hide made elsewhere")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        imageable.GetVisibilityAttr().Clear()
    appController._processEvents()
    RefreshPickerHandles()
    vis = CurrentButton(vis)
    _Check(vis.checked, "and a show made elsewhere")

    # --- 7c. Space buttons switch without moving the control ----------
    import ikfkMatch
    ct = "/Biped/Rig/Main/Shot/Aux/Controls/M_Body/M_Torso/M_Chest"
    swing = ct + "/M_ChestTop/L_Shldr/L_UpArmSwing"
    space_button = next(
        (b for b in picker.buttons if b.attr_target and
         b.attr_target["path"] == swing and
         b.attr_target["attr"] == "avars:space"), None)
    _Check(space_button is not None, "the L shoulder swing has a space button")
    _Check(space_button.attr_target.get("enum") == ["local", "world", "hips"],
           "offering local / world / hips: %s"
           % space_button.attr_target.get("enum"))
    posed = {ct + ".avars:rz": -30.0, swing + ".avars:ry": 15.0,
             swing + ".avars:space": 0.0}
    now = panel._Frame()
    for path, value in posed.items():
        attr = stage.GetAttributeAtPath(path)
        if not attr:
            prim = stage.GetPrimAtPath(Sdf.Path(path).GetPrimPath())
            attr = prim.CreateAttribute(Sdf.Path(path).name,
                                        Sdf.ValueTypeNames.Double)
        gizmoTargets.SetAnimated(attr, value, now)
    appController._processEvents()
    RefreshPickerHandles()
    space_button = CurrentButton(space_button)
    evaluate = ikfkMatch.Evaluator(stage, Sdf.Path("/Biped/Rig"))
    # The panel writes the way a drag does -- keyed at its frame in
    # animation mode -- so everything is read at that frame.
    before = ikfkMatch.ControlFrame(evaluate({}, now), Sdf.Path(swing))
    panel._WriteSwitch(space_button, "world")
    _Check(space_button.value == "world",
           "the button reads world before the commit lands, got %r"
           % space_button.value)
    appController._processEvents()
    RefreshPickerHandles()
    space_button = CurrentButton(space_button)
    _Check(space_button.value == "world",
           "the button still reads world after the commit, got %r"
           % space_button.value)
    after = ikfkMatch.ControlFrame(evaluate({}, now), Sdf.Path(swing))
    off = max(abs(before[i][j] - after[i][j])
              for i in range(4) for j in range(4))
    _Check(stage.GetAttributeAtPath(swing + ".avars:space").Get(now) == 1.0,
           "the button set the swing to world (%s)" % panel._status.text())
    _Check(off < 1e-5, "and the swing did not move (%.3g)" % off)
    _Check(abs(stage.GetAttributeAtPath(swing + ".avars:ry").Get(now) - 15.0)
           > 1e-3, "its rotation channels took up the difference")
    undo = getattr(panel, "_undo", None)
    if undo is not None and undo.CanUndo():
        undo.Undo()
        appController._processEvents()
        RefreshPickerHandles()
        _Check(stage.GetAttributeAtPath(swing + ".avars:space").Get(now) == 0.0
               and abs(stage.GetAttributeAtPath(swing + ".avars:ry").Get(now)
                       - 15.0) < 1e-9,
               "one undo restores the space and the channels")
    for path in posed:
        stage.GetAttributeAtPath(path).Clear()
    appController._processEvents()
    RefreshPickerHandles()

    # --- 8. Zero Ctrls -------------------------------------------------
    zero = next((b for b in picker.buttons if b.command == "zero_ctrls"),
                None)
    _Check(zero is not None, "the picker has a Zero Ctrls button")
    _Check(zero.live and not zero.decoration,
           "and it is live and clickable")

    # Pose two controls, zero ONLY one of them via the selection, and the
    # other must keep its pose -- that is the difference between "zero the
    # selection" and "zero everything".
    # Fresh handles: `target` was rebound to an attr_target dict by the
    # IK/FK section above.
    singles = [b for b in picker.visible(body.id)
               if b.live and len(b.targets) == 1]
    a_path, b_path = singles[0].targets[0], singles[1].targets[0]
    for path in (a_path, b_path):
        prim = stage.GetPrimAtPath(path)
        attr = prim.GetAttribute("avars:tx")
        if not attr or not attr.IsValid():
            attr = prim.CreateAttribute("avars:tx", Sdf.ValueTypeNames.Double)
        attr.Set(4.0)
    appController._processEvents()
    RefreshPickerHandles()
    zero = CurrentButton(zero)

    selection.clearPrims()
    selection.setPrim(stage.GetPrimAtPath(a_path))
    appController._processEvents()
    RefreshPickerHandles()
    zero = CurrentButton(zero)
    view.picked.emit([zero], "replace")
    appController._processEvents()

    a_attr = stage.GetPrimAtPath(a_path).GetAttribute("avars:tx")
    b_attr = stage.GetPrimAtPath(b_path).GetAttribute("avars:tx")
    _Check(not a_attr.HasAuthoredValue(),
           "the selected control was zeroed (opinion cleared)")
    _Check(b_attr.HasAuthoredValue() and float(b_attr.Get()) == 4.0,
           "the unselected one kept its pose, got %s" % b_attr.Get())

    # --- 9. and it is undoable -----------------------------------------
    #
    # An undo scope over an empty path list snapshots nothing: the panel
    # needs the stack and must push the paths it cleared.
    undo = getattr(panel, "_undo", None)
    _Check(undo is not None, "the picker panel was handed the undo stack")
    _Check(undo.CanUndo(), "zeroing pushed an undo entry")
    undo.Undo()
    appController._processEvents()
    a_attr = stage.GetPrimAtPath(a_path).GetAttribute("avars:tx")
    _Check(a_attr.HasAuthoredValue() and float(a_attr.Get()) == 4.0,
           "undo put the zeroed pose back, got %s"
           % (a_attr.Get() if a_attr.HasAuthoredValue() else "nothing"))
    undo.Redo()
    appController._processEvents()
    RefreshPickerHandles()
    zero = next(b for b in picker.buttons if b.command == "zero_ctrls")
    _Check(not stage.GetPrimAtPath(a_path)
           .GetAttribute("avars:tx").HasAuthoredValue(),
           "redo zeroed it again")

    # Nothing selected -> everything.
    selection.clearPrims()
    appController._processEvents()
    RefreshPickerHandles()
    zero = CurrentButton(zero)
    view.picked.emit([zero], "replace")
    appController._processEvents()
    _Check(not b_attr.HasAuthoredValue(),
           "with nothing selected it zeroed the whole rig")

    _Check(undo.CanUndo(), "zeroing the whole rig pushed an undo entry too")
    undo.Undo()
    appController._processEvents()
    RefreshPickerHandles()
    b_attr = stage.GetPrimAtPath(b_path).GetAttribute("avars:tx")
    _Check(b_attr.HasAuthoredValue() and float(b_attr.Get()) == 4.0,
           "the whole-rig zero came back in one step, got %s"
           % (b_attr.Get() if b_attr.HasAuthoredValue() else "nothing"))

    # F FRAMES THE SELECTION FROM THE PICKER, as it does over the
    # viewport. It does not arrive on its own: usdview routes F through
    # one application-wide AppEventFilter that only reaches widgets in
    # the main window, and the picker is a QDialog -- its own top-level
    # window -- so the key landed and nothing framed.
    #
    # The ACTION is what is watched, not the camera. Framing moves the
    # camera by an amount that depends on the selection's bound and the
    # viewport's aspect, so asserting on the camera would be asserting
    # on usdview's framing maths; what this owns is that the picker asks
    # for it.
    actionType = getattr(QtGui, "QAction", None) or QtWidgets.QAction
    frameAction = appController._mainWindow.findChild(
        actionType, "actionFrame_Selected")
    _Check(frameAction is not None,
           "usdview has no actionFrame_Selected to frame through")
    fired = []
    frameAction.triggered.connect(lambda *a: fired.append(1))

    panel._FrameSelection()
    _Check(len(fired) == 1,
           "the picker's frame helper did not trigger Frame Selected")

    panel.keyPressEvent(QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key_F,
        QtCore.Qt.NoModifier))
    appController._processEvents()
    _Check(len(fired) == 2,
           "F in the picker did not frame the selection (fired %d times)"
           % len(fired))

    # A modifier is somebody else's shortcut, so the panel must not claim it.
    panel.keyPressEvent(QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key_F,
        QtCore.Qt.ControlModifier))
    appController._processEvents()
    _Check(len(fired) == 2,
           "Ctrl+F was swallowed by the picker and framed the selection")

    shot = os.getenv("RIGEXEC_PICKER_SHOT")
    if shot:
        panel.grab().save(shot)

    print("RIGEXEC_PICKER_OK %d live / %d dead / %d decoration, %d panels; "
          "click selects, shift adds, reverse highlight ok; %d IK/FK "
          "switches bound and cycling (%s -> %g and back); Body draws %d "
          "with modes applied, %d without"
          % (live, dead, deco, len(picker.panels), len(switches),
             switch.attr_target["attr"], float(attr.Get()),
             len(with_modes), len(drawn)))
