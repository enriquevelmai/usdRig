# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""Compiled mover order and solver outputs for the selected rig.

Read phases and dependency edges determine which produced values a consumer
reads. The panel displays compiler diagnostics without inferring extra rules
from operation types or their positions in the list.
"""
from pxr.Usdviewq.qt import QtCore, QtGui, QtWidgets

try:
    import sessionRegistry
except ImportError:                    # loader that did not add our dir
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import sessionRegistry


# Schema-type tokens per filter. A type may appear in several groups -- a
# single-chain IK is legitimately both a constraint and IK -- so the
# filters overlap on purpose.
_GROUPS = {
    "All": None,
    "Deformers": ("SkinMover", "MatrixMover", "CurveMover", "LatticeMover",
                  "SurfaceMover", "PatchMover", "SmoothMover", "DeltaMushMover", "WrinkleMover", "BlendShapeMover",
                  "MlMover", "VolumeCorrectMover"),
    "Constraints": ("Constraint",),
    "Solvers": ("FkChain", "TwoBoneIk", "BlendPointFrames",
                "TwistDistribution", "Ribbon", "SplineIk", "SpringIk"),
    "IK": ("TwoBoneIk", "SingleChainIk", "SplineIk", "SpringIk"),
    "FK": ("FkChain",),
    "Weights": ("Weight",),
    "Movers only": ("Mover",),
}

_SOLVER_TYPES = ("RigExecFkChain", "RigExecTwoBoneIk",
                 "RigExecBlendPointFrames", "RigExecTwistDistribution",
                 "RigExecRibbon", "RigExecSplineIk", "RigExecSpringIk")
def _tail(path, keep=1):
    parts = str(path).split("/")
    return "/".join(parts[-keep:]) if len(parts) > keep else str(path)


class ExecStackPanel(QtWidgets.QDialog):
    """Dockable-ish dialog listing the execution stack of the open stage."""

    # One panel per usdview session, filed under its main window: several
    # sessions can share this module in one process.
    _sessions = sessionRegistry.SessionRegistry("execution stack panels")

    @classmethod
    def GetInstance(cls, usdviewApi):
        panel = cls._sessions.Get(usdviewApi)
        if panel is None:
            panel = cls._sessions.Set(usdviewApi, cls(usdviewApi))
        else:
            panel._api = usdviewApi
        return panel

    def __init__(self, usdviewApi, parent=None):
        super(ExecStackPanel, self).__init__(
            parent or usdviewApi.qMainWindow)
        self._api = usdviewApi
        self.setWindowTitle("Execution Stack")
        self.resize(920, 640)

        layout = QtWidgets.QVBoxLayout(self)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Rig root:"))
        self._rootBox = QtWidgets.QComboBox()
        self._rootBox.setMinimumWidth(220)
        self._rootBox.currentIndexChanged.connect(lambda _i: self.Rebuild())
        controls.addWidget(self._rootBox)

        controls.addWidget(QtWidgets.QLabel("Show:"))
        self._filterBox = QtWidgets.QComboBox()
        for name in ("All", "Deformers", "Constraints", "Solvers", "IK",
                     "FK", "Weights", "Movers only"):
            self._filterBox.addItem(name)
        self._filterBox.currentIndexChanged.connect(
            lambda _i: self._Repopulate())
        controls.addWidget(self._filterBox)

        controls.addWidget(QtWidgets.QLabel("Find:"))
        self._search = QtWidgets.QLineEdit()
        self._search.setPlaceholderText("name, type or target, e.g. elbow")
        self._search.textChanged.connect(lambda _t: self._Repopulate())
        controls.addWidget(self._search, 1)

        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.Rebuild)
        controls.addWidget(refresh)
        layout.addLayout(controls)

        self._tree = QtWidgets.QTreeWidget()
        self._tree.setHeaderLabels(["#", "Type", "Name", "Writes"])
        self._tree.setRootIsDecorated(True)
        self._tree.setAlternatingRowColors(True)
        self._tree.setColumnWidth(0, 44)
        self._tree.setColumnWidth(1, 210)
        self._tree.setColumnWidth(2, 250)
        self._tree.itemSelectionChanged.connect(self._OnSelect)
        layout.addWidget(self._tree, 1)

        self._status = QtWidgets.QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._solvers = []
        self._movers = []

    # -- data ------------------------------------------------------------

    def _Stage(self):
        model = getattr(self._api, "dataModel", None)
        return model.stage if model else None

    def _RigRoots(self, stage):
        return [str(p.GetPath()) for p in stage.Traverse()
                if p.GetTypeName() == "RigExecRoot"] if stage else []

    def Rebuild(self):
        """Recompile the rig and re-read its order. Safe to call often."""
        self._solvers, self._movers = [], []
        self._compileError = None
        self._compileDiagnostics = []
        stage = self._Stage()
        if stage is None:
            self._status.setText("No stage open.")
            self._tree.clear()
            return

        roots = self._RigRoots(stage)
        current = self._rootBox.currentText()
        self._rootBox.blockSignals(True)
        self._rootBox.clear()
        for r in roots:
            self._rootBox.addItem(r)
        if current in roots:
            self._rootBox.setCurrentIndex(roots.index(current))
        self._rootBox.blockSignals(False)

        if not roots:
            self._status.setText(
                "No RigExecRoot on this stage, so there is no execution "
                "stack to show.")
            self._tree.clear()
            return

        root = self._rootBox.currentText() or roots[0]

        # These rows show declared solver outputs, not a separate phase.
        for prim in stage.Traverse():
            t = prim.GetTypeName()
            if t not in _SOLVER_TYPES:
                continue
            if not prim.GetPath().HasPrefix(root):
                continue
            rel = prim.GetRelationship("rigExec:joints")
            claims = [str(x) for x in rel.GetTargets()] if rel else []
            self._solvers.append((t, prim.GetName(),
                                  str(prim.GetPath()), claims))
        self._solvers.sort()

        # The ordered part needs a compile, which can legitimately fail on
        # a rig mid-authoring -- report it rather than throwing into Qt.
        try:
            import rigexec
        except ImportError:
            self._compileError = "The rigexec Python module is not importable."
            self._Repopulate()
            return
        try:
            rig = rigexec.Rig(stage, root)
            rig.compile()
            order = rig.mover_order
            if callable(order):
                order = order()
            self._movers = list(order)
            self._compileDiagnostics = [
                "Skipped %s: %s" % (path, reason)
                for path, reason in sorted(rig.skipped_operations().items())]
            self._compileError = None
        except Exception as exc:  # compile errors are expected while rigging
            self._movers = []
            self._compileError = str(exc).strip() or type(exc).__name__
        self._Repopulate()

    # -- view ------------------------------------------------------------

    def _Keep(self, schemaType, name, targets):
        tokens = _GROUPS.get(self._filterBox.currentText())
        if tokens is not None:
            if not any(tok.lower() in schemaType.lower() for tok in tokens):
                return False
        needle = self._search.text().strip().lower()
        if needle:
            haystack = " ".join([schemaType, name] +
                                [str(t) for t in targets]).lower()
            if needle not in haystack:
                return False
        return True

    def _Repopulate(self):
        self._tree.clear()
        mono = QtGui.QFont("Consolas")
        mono.setStyleHint(QtGui.QFont.Monospace)

        solverRoot = QtWidgets.QTreeWidgetItem(
            ["", "SOLVERS", "declared outputs", "scheduled by dependency"])
        self._tree.addTopLevelItem(solverRoot)
        shown_solvers = 0
        for t, name, path, claims in self._solvers:
            if not self._Keep(t, name, claims):
                continue
            item = QtWidgets.QTreeWidgetItem(
                ["", t.replace("RigExec", ""), name,
                 "writes %d: %s" % (len(claims),
                                    ", ".join(_tail(c) for c in claims[:6]))])
            item.setData(0, QtCore.Qt.UserRole, path)
            solverRoot.addChild(item)
            shown_solvers += 1
        solverRoot.setExpanded(True)

        moverRoot = QtWidgets.QTreeWidgetItem(
            ["", "EXECUTION ORDER", "movers", "compiled dependency order"])
        self._tree.addTopLevelItem(moverRoot)
        shown_movers = 0
        for e in self._movers:
            t = e["type"]
            name = e["path"].rsplit("/", 1)[-1]
            targets = e.get("targets") or []
            if not self._Keep(t, name, targets):
                continue
            item = QtWidgets.QTreeWidgetItem(
                [str(e["ordinal"]), t.replace("RigExec", ""), name,
                 ", ".join(_tail(x) for x in targets[:3])])
            item.setData(0, QtCore.Qt.UserRole, e["path"])
            for col in range(4):
                item.setFont(col, mono)
            moverRoot.addChild(item)
            shown_movers += 1
        moverRoot.setExpanded(True)

        self._status.setText(self._StatusText(shown_solvers, shown_movers))

    def _StatusText(self, shown_solvers, shown_movers):
        if getattr(self, "_compileError", None):
            return ("Rig compile failed, so there is no mover order: %s"
                    % self._compileError)

        bits = ["%d of %d solvers, %d of %d movers shown"
                % (shown_solvers, len(self._solvers), shown_movers,
                   len(self._movers))]

        bits.extend(getattr(self, "_compileDiagnostics", ()))
        return "  ".join(bits)

    def _OnSelect(self):
        """Selecting a row selects the prim, so the usual panels follow."""
        items = self._tree.selectedItems()
        if not items:
            return
        path = items[0].data(0, QtCore.Qt.UserRole)
        stage = self._Stage()
        if not path or stage is None:
            return
        prim = stage.GetPrimAtPath(str(path).split(".")[0])
        if not prim or not prim.IsValid():
            return
        try:
            self._api.dataModel.selection.setPrim(prim)
        except Exception:
            pass


def OpenExecStackPanel(usdviewApi):
    panel = ExecStackPanel.GetInstance(usdviewApi)
    panel.Rebuild()
    panel.show()
    panel.raise_()
    panel.activateWindow()
    return panel
