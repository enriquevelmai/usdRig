"""Stage-free checks for the checkout launcher and usdview menus."""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import rigexec_test_env

rigexec_test_env.ScrubForeignPxrFinders(
    os.environ.get("RIGEXEC_USD_INSTALL") or
    str(Path(__file__).resolve().parents[3] / "usd-install"))

from pxr import Plug
from pxr.Usdviewq.plugin import (PluginContainerTfType, PluginRegistry,
                                 PluginUIBuilder)
from pxr.Usdviewq.qt import QtCore, QtWidgets

_ROOT = Path(__file__).resolve().parents[2]
_TYPES = {
    "rigExecUsdview": "rigExecUsdview.RigExecUsdviewContainer",
    "shapeEditor": "shapeEditorUsdview.ShapeEditorContainer",
    "touchPose": "touchPoseUsdview.TouchPoseContainer",
}
_VIEWPORT = ["Viewport Tools", "View Cube", "View Axis", "Onion Skin",
             "Onion Skin Settings..."]
_GENERAL = ["Avar Editor", "Layer Stack", "Layer Opinions", "Execution Stack",
            "Deformer Toggles", "Profiler", "Cache Strip", "AI Assistant"]
_ANIMATION = ["Graph Editor", "Animation Layers", "Shape Editor",
              "Control Picker", "Hover Picker", "TouchPose",
              "Volume Weight Editor"]


class _EmptySelection(QtCore.QObject):
    signalPrimSelectionChanged = QtCore.Signal(object, object)


class _EmptyModel(QtCore.QObject):
    signalStageReplaced = QtCore.Signal()
    currentFrameChanged = QtCore.Signal()
    stage = None

    def __init__(self):
        super().__init__()
        self.selection = _EmptySelection()


def _labels(menu):
    return [action.text() for action in menu.actions()]


def _bash_path(path):
    text = Path(path).as_posix()
    if os.name == "nt" and text[1:2] == ":":
        text = "/" + text[0].lower() + text[2:]
    return text


class CheckoutStartupTest(unittest.TestCase):
    def test_build_selection_at_python_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp).resolve()
            hook = Path("plugin/rigExecUsdview/sitecustomize.py")
            helper = Path("tests/python/rigexec_test_env.py")
            for path in (Path("CMakeLists.txt"), hook, helper):
                (checkout / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(_ROOT / path, checkout / path)
            default, selected = "build", "selected build"
            module = "rigexec_startup_probe.py"
            for tree in (default, selected):
                probe = checkout / tree / "python" / module
                probe.parent.mkdir(parents=True)
                probe.write_text("", encoding="utf-8")

            env = dict(os.environ, RIG=_bash_path(checkout), PY=sys.executable,
                       USD=_bash_path(os.environ["RIGEXEC_USD_INSTALL"]),
                       PYTHONPATH="",
                       PXR_PLUGINPATH_NAME="")
            for setting, expected in ((selected, selected), (None, default),
                                      ("", default)):
                with self.subTest(build_dir=setting):
                    if setting is None:
                        env.pop("RIGEXEC_BUILD_DIR", None)
                    else:
                        env["RIGEXEC_BUILD_DIR"] = setting
                    result = subprocess.run(
                        [shutil.which("bash"), "-ec", 'source "$1"; exec "$PY" -c "$2" "$3"',
                         "checkout-python", str(_ROOT / "bin" / "_env.sh"),
                         "import sys; from pathlib import Path; "
                         "import rigexec_startup_probe; "
                         "print(Path(sys.modules['sitecustomize'].__file__).resolve()); "
                         "print(Path(sys.modules['rigexec_test_env'].__file__).resolve()); "
                         "print(Path(rigexec_startup_probe.__file__).resolve())",
                         str(checkout / default / "test" / "args" / "input.json")],
                        env=env, cwd=checkout.parent, capture_output=True,
                        text=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines(), [
                        str(checkout / hook), str(checkout / helper),
                        str(checkout / expected / "python" / module),
                    ])


class MenuTest(unittest.TestCase):
    def setUp(self):
        self.window = QtWidgets.QMainWindow()
        self.builder = PluginUIBuilder(self.window)
        self.api = SimpleNamespace(qMainWindow=self.window,
                                   dataModel=_EmptyModel())
        self.registry = PluginRegistry(self.api)

    def _command(self, name, label=None, callback=lambda api: None):
        return self.registry.registerCommandPlugin(name, label or name,
                                                   callback)

    def test_orders_and_standalone_discovery(self):
        for selected in [tuple(_TYPES), *((name,) for name in _TYPES)]:
            with self.subTest(selected=selected):
                paths = [str(_ROOT / "plugin" / name) for name in selected]
                env = dict(os.environ, PXR_PLUGINPATH_NAME=os.pathsep.join(paths))
                plugin_root = _ROOT / "plugin"
                inherited = [path for path in env.get("PYTHONPATH", "").split(os.pathsep)
                             if path and Path(path).resolve().parent != plugin_root]
                env["PYTHONPATH"] = os.pathsep.join(
                    paths + [str(plugin_root / "usdRigViewShared")] + inherited)
                probe = subprocess.run([sys.executable, __file__, *selected],
                                       env=env, capture_output=True, text=True)
                self.assertEqual(probe.returncode, 0, probe.stdout + probe.stderr)

    def test_live_membership(self):
        from usdRigViewMenu import AddToRigExecMenu

        calls = []
        command = self._command("first", "Same Label", lambda api: calls.append(api))
        twin = self._command("second", "Same Label")
        add = AddToRigExecMenu
        action = add(self.builder, "Viewport", command, 10)
        menu = action.parent()
        self.assertIs(add(self.builder, "Viewport", command, 99), action)
        self.assertIsNot(add(self.builder, "Viewport", twin, 10), action)
        self.assertIsNot(add(self.builder, None, command, 10), action)
        self.assertIsNot(add(self.builder, "General Editors", command, 10), action)
        other_window = QtWidgets.QMainWindow()
        self.assertIsNot(add(PluginUIBuilder(other_window), "Viewport", command, 10),
                         action)
        menu.removeAction(action)
        new_action = add(self.builder, "Viewport", command, 5)
        self.assertIsNot(new_action, action)
        self.assertEqual(_labels(menu), ["Same Label", "Same Label"])
        self.assertIs(menu.actions()[0], new_action)
        menu.clear()
        rebuilt = add(self.builder, "Viewport", command, 10)
        self.assertEqual(menu.actions(), [rebuilt])
        self.assertIs(add(self.builder, "Viewport", command, 10), rebuilt)
        rebuilt.trigger()
        self.assertEqual(calls, [self.api])

    def test_ranked_and_unranked_neighbors(self):
        from usdRigViewMenu import AddToRigExecMenu

        add = AddToRigExecMenu
        host = self.builder.findOrCreateMenu("RigExec")
        host.findOrCreateSubmenu("Animation Editors").addItem(self._command("Host"))
        host.findOrCreateSubmenu("Unknown")
        host.findOrCreateSubmenu("General Editors")
        action = add(self.builder, "Viewport", self._command("First"), 10)
        menu = action.parent()
        menu.addAction("Raw")
        add(self.builder, "Viewport", self._command("Last"), 20)
        add(self.builder, "Viewport", self._command("Tie"), 10)
        add(self.builder, "Viewport", self._command("Low"), 5)
        add(self.builder, "Animation Editors", self._command("Editor"), 20)
        self.assertEqual(_labels(menu), ["Low", "First", "Raw", "Tie", "Last"])
        top = host._qMenu
        self.assertEqual(_labels(top),
                         ["Viewport", "Unknown", "General Editors", "Animation Editors"])
        animation = next(child for child in top.children()
                         if isinstance(child, QtWidgets.QMenu) and
                         child.title() == "Animation Editors")
        self.assertEqual(_labels(animation), ["Host", "Editor"])


def _check_discovery(selected):
    types = Plug.Registry.GetAllDerivedTypes(PluginContainerTfType)
    found = {entry.typeName: entry for entry in types}
    ours = set(_TYPES.values())
    plugin_root = _ROOT / "plugin"
    for name in set(found) - ours:
        origin = Path(Plug.Registry().GetPluginForType(found[name]).path)
        assert plugin_root not in origin.resolve().parents, (name, origin)
    assert set(found) & ours == {_TYPES[name] for name in selected}, found
    expected = {}
    if "rigExecUsdview" in selected:
        expected.update({"Viewport": _VIEWPORT, "General Editors": _GENERAL})
    expected["Animation Editors"] = [
        label for label in _ANIMATION
        if ({"Shape Editor": "shapeEditor", "TouchPose": "touchPose"}
            .get(label, "rigExecUsdview")) in selected]
    for order in itertools.permutations(selected):
        case = MenuTest()
        case.setUp()
        containers = []
        for name in order:
            entry = found[_TYPES[name]]
            Plug.Registry().GetPluginForType(entry).Load()
            container = entry.pythonClass()
            container.registerPlugins(case.registry, case.api)
            containers.append(container)
        for _ in range(2):
            for container in containers:
                container.configureView(case.registry, case.builder)
            bar = case.window.menuBar()
            case.assertEqual(_labels(bar), ["RigExec"], order)
            top = case.builder.findOrCreateMenu("RigExec")._qMenu
            titles = _labels(top)
            case.assertEqual(titles, list(expected), order)
            children = {child.title(): child for child in top.children()
                        if isinstance(child, QtWidgets.QMenu)}
            for title in titles:
                case.assertEqual(_labels(children[title]), expected[title], order)


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    if len(sys.argv) > 1 and sys.argv[1] in _TYPES:
        _check_discovery(sys.argv[1:])
    else:
        unittest.main()
