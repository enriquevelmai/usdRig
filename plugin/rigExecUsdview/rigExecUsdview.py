#
# RigExec usdview plugin: feeds the stage and the timeline into the
# rigExecImaging registry so the RigExec scene indices publish live
# OpenExec-evaluated results into the viewport.
#
# The C++ side is reached through the exported C surface of
# rigExecImaging.dll (ctypes) with the stage handed over in-process via
# UsdUtils.StageCache — no custom Python bindings are required.
#
import array
import atexit
import ctypes
import os
import sys
import time

from pxr import Gf, Tf, Usd, UsdUtils
from pxr.Usdviewq.plugin import PluginContainer

from usdRigViewMenu import AddToRigExecMenu

try:
    import editorExtension
    import imagingHandle
    import sessionRegistry
except ImportError:                    # loader that did not add our dir
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import editorExtension
    import imagingHandle
    import sessionRegistry



def _LibraryFileName():
    # The build directory's library name is the platform's, not Windows':
    # ctypes gets no search-path help here, so the default must name the
    # exact file CMake produced.
    if os.name == "nt":
        return "rigExecImaging.dll"
    if sys.platform == "darwin":
        return "librigExecImaging.dylib"
    return "librigExecImaging.so"


def ImagingLibraryPath():
    """Where rigExecImaging is, for this platform and this layout.

    Public because the testusdview scripts load the same library directly to
    read the generation counter and drive the overlay; sharing this keeps the
    platform naming and the search order in one place instead of letting each
    caller guess at a path.

    RIGEXEC_IMAGING_DLL overrides the search entirely.
    """
    explicit = os.environ.get("RIGEXEC_IMAGING_DLL")
    if explicit:
        return explicit

    moduleDir = os.path.dirname(os.path.abspath(__file__))
    # Installed layout:
    #   <prefix>/lib/python/rigExecUsdview/rigExecUsdview.py
    #   <prefix>/lib/librigExecImaging.*
    # Source/build layout remains a supported developer fallback:
    #   <repo>/plugin/rigExecUsdview/rigExecUsdview.py
    #   <repo>/build/librigExecImaging.*
    candidates = [
        os.path.normpath(os.path.join(
            moduleDir, "..", "..", _LibraryFileName())),
        os.path.normpath(os.path.join(
            moduleDir, "..", "..", "build", _LibraryFileName())),
    ]
    return next((path for path in candidates if os.path.isfile(path)),
                candidates[0])


def _LoadRigExecImaging():
    # Every imaging call names its own stage through an imagingHandle, so
    # the whole ctypes surface is bound through BindLibrary: it signs every
    # scoped symbol the library exports and enforces the required stage-
    # scoped surface. A library predating it raises AttributeError naming
    # the missing symbols -- caught by _EnsureLibrary, which degrades this
    # session to no imaging -- rather than letting the plugin act on
    # whichever stage another session activated last.
    #
    # Optional scoped features (the warming triggers, the frame-cache
    # queries and repaint gate, the manipulation preview, the control-
    # frame gizmo read) are probed for by absence at their call sites.
    with Tf.WindowsImportWrapper():
        lib = ctypes.CDLL(ImagingLibraryPath())
    imagingHandle.BindLibrary(lib)
    try:
        lib.RigExecImaging_GetMovedDoublesForStage.argtypes = [
            ctypes.c_longlong, ctypes.c_char_p, ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        lib.RigExecImaging_GetMovedDoublesForStage.restype = ctypes.c_int
    except AttributeError:
        pass  # Libraries without it publish no IK/FK match values.

    # The influence overlay is optional: binding it here rather than at
    # the call site keeps the whole plugin's load path one try/except, and
    # the panel just disables its checkbox -- with the reason in the log.
    if getattr(lib, "RigExecImaging_SetWeightOverlayForStage",
               None) is None:
        Tf.Warn("rigExecUsdview: rigExecImaging does not export "
                "RigExecImaging_SetWeightOverlayForStage; the volume "
                "weight influence overlay will be unavailable.")
    return lib


# How long a notice burst must be quiet before the pending edit-commit
# warms. The flush samples the whole neighbor+sweep band synchronously on
# the UI thread, so the delay keeps that burst out of a run of edits --
# picker clicks, drags, Avar Editor scrubs a moment apart -- and warms
# the held playhead once the animator pauses. Must stay positive: zero
# puts the burst inside the gesture.
_WARMING_COMMIT_DELAY_MS = 500


# How often the recurring idle driver re-queries the warm range at a held
# playhead. Same 120 ms discipline as the commit burst: each tick is one
# batched state query plus at most one budgeted OnIdle sweep, and the
# driver sleeps as soon as every frame reads cached.
_WARMING_IDLE_TICK_MS = 120
# Frames on demand (docs/specs/frames-on-demand.md): how often the plugin
# turns frames Hydra readers asked for at a time offset (onion skins,
# exports) into answers. One cheap native check per tick while a rig is
# active; the work itself never evaluates on this thread.
_FRAME_DEMAND_TICK_MS = 50

# Native sampling can defer a declined frame before choosing its live
# evaluation fallback. Allow that retry window before parking the driver.
_WARMING_STALL_TICKS = 4


# Every session's container, filed under its main window. usdview's plugin
# loader does not retain container instances that register no commands;
# without a strong reference the container is garbage collected and Qt
# disconnects its signals. The registry is that reference, one per session
# (a host runs several usdview sessions in one process), and it is how the
# other plugin modules find THEIR session's container. It lets go when the
# session's window is destroyed.
def _StopViewportStartup(container):
    container._viewportRetired = True


_containers = sessionRegistry.SessionRegistry("rigExecUsdview containers",
                                              _StopViewportStartup)


def ContainerFor(usdviewApi=None):
    """
    The RigExec container of `usdviewApi`'s session, or None.

    Without an api: the session owning the active window, else the only
    session (see sessionRegistry.SessionRegistry.Current).
    """
    if usdviewApi is None:
        return _containers.Current()
    return _containers.Get(usdviewApi)


def __getattr__(name):
    # `_container` is a view onto the per-session registry, for scripts
    # that read it (the testusdview harness): in a plain usdview it is
    # the one container.
    if name == "_container":
        return _containers.Current()
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


class RigExecUsdviewContainer(PluginContainer):

    def registerPlugins(self, plugRegistry, plugCtx):
        _containers.Set(plugCtx, self)

        self._api = plugCtx
        self._lib = None
        self._imaging = None
        self._active = False
        self._warmingCommitPending = False
        self._warmingFlushArmed = False
        self._warmingTimer = None
        self._warmingIdleTimer = None
        self._cacheDisplayTimer = None
        self._selectionBBoxTimer = None
        self._selectionBBoxStale = False
        self._warmingIdleLastStates = None
        self._warmRangeFrames = []
        self._stripPanel = None
        self._timelineOverlay = None
        self._timeline = None
        self._rigPaths = []
        self._cachedStage = None
        self._shownGuides = set()
        self._stageNoticeKey = None
        self._activating = False
        self._undoStack = None
        self._viewportRetired = False
        self._onionSkin = None
        self._onionSkinPanel = None
        self._onionSkinPlaying = False

        # Release the stage BEFORE the interpreter finalizes.
        #
        # Nothing guarantees signalStageReplaced fires on quit, and a
        # StageCache entry that survives into finalization is released
        # after the GIL is gone -- which surfaces as a fatal
        # PyThreadState_Get during shutdown rather than as anything
        # visible while the app runs. atexit runs while Python is still
        # alive, which is the whole point.
        atexit.register(self._Shutdown)

        # The volumetric weight authoring window. Its module pulls in Qt
        # and is imported lazily inside the callback so that this
        # container stays importable in the headless contexts the C++
        # tests use.
        self._volumeWeights = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.volumeWeights",
            "Volume Weight Editor",
            lambda api: self._OpenVolumeWeightPanel(api))

        # The conventional animation graph editor. Same lazy-import
        # reasoning as the panels above: graphEditorUI pulls in Qt.
        self._graphEditor = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.graphEditor",
            "Graph Editor",
            lambda api: self._OpenGraphEditor(api))

        # The per-layer opinion editor. Same lazy-import reasoning as
        # the panels above: layerOpinionsUI pulls in Qt.
        self._layerOpinions = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.layerOpinions",
            "Layer Opinions",
            lambda api: self._OpenLayerOpinionsPanel(api))

        # The layer stack: the stage's sublayer tree, with a checkbox to
        # mute any layer and switch that branch of the character off.
        # Same lazy-import reasoning as the panels above.
        self._layerStack = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.layerStack",
            "Layer Stack",
            lambda api: self._OpenLayerStackPanel(api))

        # Animation layers: keys land on blended layers (mute, solo,
        # lock, replace or combine, influence) and the viewport shows the
        # mix. Same lazy-import reasoning as the panels above.
        self._animLayers = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.animLayers",
            "Animation Layers",
            lambda api: self._OpenAnimLayersPanel(api))

        # The execution stack: what runs, in what order, and what it
        # writes. Same lazy-import reasoning as the panels above.
        self._execStack = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.execStack",
            "Execution Stack",
            lambda api: self._OpenExecStackPanel(api))

        # Deformer toggles: every mover that writes a mesh, with a
        # checkbox, so "the face breaks when I move the head" can be
        # bisected in the viewport instead of by editing the asset.
        self._deformerToggles = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.deformerToggles",
            "Deformer Toggles",
            lambda api: self._OpenDeformerTogglesPanel(api))

        # The avar editor: the selected control's avar channels as
        # sliders and number fields, writing through the shared undo
        # stack. Same lazy-import reasoning as the panels above.
        self._avarEditor = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.avarEditor",
            "Avar Editor",
            lambda api: self._OpenAvarEditorPanel(api))

        # The control picker: a picker layout baked to JSON beside
        # the rig, driving usdview's selection. Same lazy sibling
        # import as the panels above.
        self._picker = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.picker",
            "Control Picker",
            lambda api: self._OpenPickerPanel(api))

        # The same picker drawn into the viewport, one floating group of
        # buttons per tab. A toggle, like the view cube.
        self._hoverPicker = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.hoverPicker",
            "Hover Picker",
            lambda api: self._ToggleHoverPicker(api))

        # The viewport manipulator toolbar. Same lazy-import reasoning
        # again; the menu item toggles it rather than opening a window,
        # because the toolbar lives inside the viewport frame.
        self._viewportToolsCommand = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.viewportTools",
            "Viewport Tools",
            lambda api: self._ToggleViewportTools())

        # The conventional view cube. Same lazy-import reasoning again;
        # the menu item toggles it rather than opening a window,
        # because the cube lives inside the viewport.
        self._viewCubeCommand = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.viewCube",
            "View Cube",
            lambda api: self._ToggleViewCube())

        # The navigation axis gizmo, bottom-left. Same lazy-import and
        # toggle reasoning as the view cube.
        self._viewAxisCommand = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.viewAxis",
            "View Axis",
            lambda api: self._ToggleViewAxis())

        self._onionSkinCommand = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.onionSkin",
            "Onion Skin",
            lambda api: self._ToggleOnionSkin())
        self._onionSkinSettingsCommand = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.onionSkinSettings",
            "Onion Skin Settings...",
            lambda api: self._OpenOnionSkinPanel(api))

        # The profiler: where the open rig's time goes, how deep its
        # schedule is, and how many threads any of it actually ran on.
        # Same lazy-import reasoning as the panels above.
        self._profiler = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.profiler",
            "Profiler",
            lambda api: self._OpenProfilerPanel(api))

        # The cache strip: per-frame warming states over the stage
        # range, with clear-cache and warm-range actions. Same
        # lazy-import reasoning as the panels above.
        self._cacheStrip = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.cacheStrip",
            "Cache Strip",
            lambda api: self._OpenCacheStripPanel(api))

        self._assistant = plugRegistry.registerCommandPlugin(
            "RigExecUsdviewContainer.assistant",
            "AI Assistant",
            lambda api: self._OpenAssistantPanel(api))

        dataModel = self._api.dataModel
        # Plugins load before the stage opens: bind stage observation on
        # replacement, discover roots added later by authoring, and
        # re-evaluate on every timeline change.
        dataModel.signalStageReplaced.connect(self._OnStageReplaced)
        dataModel.currentFrameChanged.connect(self._OnFrameChanged)
        dataModel.selection.signalPrimSelectionChanged.connect(
            self._ShowSelectedGuides)
        # The stage may already be present when the plugin loads late.
        if dataModel.stage:
            self._OnStageReplaced()

    def configureView(self, plugRegistry, plugUIBuilder):
        AddToRigExecMenu(plugUIBuilder, "Viewport",
                         self._viewportToolsCommand, 10)
        AddToRigExecMenu(plugUIBuilder, "Viewport",
                         self._viewCubeCommand, 20)
        AddToRigExecMenu(plugUIBuilder, "Viewport",
                         self._viewAxisCommand, 30)
        AddToRigExecMenu(plugUIBuilder, "Viewport",
                         self._onionSkinCommand, 40)
        AddToRigExecMenu(plugUIBuilder, "Viewport",
                         self._onionSkinSettingsCommand, 45)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._avarEditor, 10)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._layerStack, 15)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._layerOpinions, 20)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._execStack, 30)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._deformerToggles, 35)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._profiler, 40)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._cacheStrip, 50)
        AddToRigExecMenu(plugUIBuilder, "General Editors",
                         self._assistant, 60)
        AddToRigExecMenu(plugUIBuilder, "Animation Editors",
                         self._graphEditor, 10)
        AddToRigExecMenu(plugUIBuilder, "Animation Editors",
                         self._animLayers, 15)
        AddToRigExecMenu(plugUIBuilder, "Animation Editors",
                         self._picker, 30)
        AddToRigExecMenu(plugUIBuilder, "Animation Editors",
                         self._hoverPicker, 31)
        AddToRigExecMenu(plugUIBuilder, "Animation Editors",
                         self._volumeWeights, 50)
        self._InstallOutlinerArcMenu()
        self._InstallOutlinerReparent()
        self._InstallTimeline()

    def _InstallOutlinerReparent(self):
        try:
            try:
                import outlinerReparentUI
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import outlinerReparentUI
            self._outlinerReparent = outlinerReparentUI.Install(
                self._api, self._UndoStack())
        except Exception as error:
            self._outlinerReparent = None
            Tf.Warn("rigExecUsdview: hierarchy drag unavailable: %s" % error)

    def _InstallTimeline(self):
        """
        Frame range fields and the Playblast button on usdview's timeline.
        Best effort: a usdview whose timeline this cannot find keeps it as
        it was.
        """
        try:
            try:
                import timelineUI
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import timelineUI
            self._timeline = timelineUI.Install(self._api, self._UndoStack)
        except Exception as error:
            self._timeline = None
            Tf.Warn("rigExecUsdview: timeline additions unavailable: %s"
                    % error)

    def _InstallOutlinerArcMenu(self):
        """
        Put "Add Composition Arc" on usdview's own prim menu (hierarchy
        and viewport right-click), on the shared undo stack. Best effort:
        a usdview this cannot hook keeps its menu as it was.
        """
        try:
            try:
                import outlinerArcMenu
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import outlinerArcMenu
            outlinerArcMenu.InstallPrimContextMenuHook(
                self._api, self._UndoStack(),
                extras=(self.AppendIkFkItem,))
        except Exception as error:
            Tf.Warn("rigExecUsdview: prim menu arcs unavailable: %s"
                    % error)

    def _EnsureLibrary(self):
        # The library is loaded on stage replacement, but the authoring
        # panel can be opened on a stage that carries no RigExecRoot yet
        # (that is how a rig gets built), so it must be able to force
        # the load itself. Returns the library or None.
        if self._lib is not None:
            return self._lib
        try:
            self._lib = _LoadRigExecImaging()
        except OSError as error:
            Tf.Warn("rigExecUsdview: failed to load rigExecImaging.dll: %s"
                    % error)
            self._lib = None
        except AttributeError as error:
            # A library predating the stage-scoped surface: there is no
            # way to keep this session's calls on this session's stage,
            # so this session runs with no imaging at all rather than
            # with another session's context.
            Tf.Warn("rigExecUsdview: rigExecImaging is unsupported (%s); "
                    "RigExec imaging is disabled for this session."
                    % error)
            self._lib = None
        return self._lib

    def _Imaging(self):
        """
        This session's handle on rigExecImaging, or None without a library.

        Bound to the stage this container activated (or holds in the
        StageCache), so every call reaches that stage's imaging context and
        no other session's. getattr-tolerant like the rest of this class:
        bare test containers carry only `_lib` (and maybe `_cachedStage`),
        and get a handle over whatever they carry.
        """
        lib = getattr(self, "_lib", None)
        if lib is None:
            return None
        handle = getattr(self, "_imaging", None)
        stage = getattr(self, "_cachedStage", None)
        if (handle is None or handle.lib is not lib or
                handle.stage is not stage):
            handle = imagingHandle.ImagingHandle(lib, stage)
            self._imaging = handle
        return handle

    def ImagingHandle(self):
        """This session's imaging handle, or None before a library loads."""
        return self._Imaging()

    def IsRigActive(self):
        """Whether RigExec evaluates this session's stage right now."""
        return bool(getattr(self, "_active", False))

    def _DeactivateImaging(self):
        """
        Stop evaluating THIS session's stage -- never another session's.

        Deactivation names the stage this container holds in the StageCache
        (activation, shutdown, and layer mutes all go through it). A
        session that cached no stage deactivates nothing.
        """
        try:
            if getattr(self, "_cachedStage", None) is None:
                return
            handle = self._Imaging()
            if handle is not None:
                handle.Deactivate()
        finally:
            self._RestorePlayback()

    def _RestorePlayback(self):
        """Give usdview its playback timer back, never blocking deactivation."""
        playback = getattr(self, "_playbackDriver", None)
        self._playbackDriver = None
        if playback is None:
            return
        try:
            playback.Restore()
        except Exception as error:
            Tf.Warn("rigExecUsdview: playback timer not restored: %s" % error)

    def _HasWeightOverlay(self):
        """True when the library exports the scoped influence overlay."""
        lib = self._EnsureLibrary()
        if lib is None:
            return False
        return self._Imaging().Has("SetWeightOverlay")

    def _SetWeightOverlay(self, primPath):
        """
        Paints the named weight object's influence onto its target
        geometry; the empty string turns the overlay off.
        """
        imaging = self._ImagingForStage()
        if imaging is None:
            return False
        entryPoint = getattr(imaging,
                             "RigExecImaging_SetWeightOverlay", None)
        if entryPoint is None:
            return False
        status = entryPoint(primPath.encode("utf-8"))
        if status != 0:
            Tf.Warn("rigExecUsdview: SetWeightOverlay(%s) failed (%d)"
                    % (primPath, status))
            return False
        self._WakeWarmingDriver()
        return True

    def _OpenVolumeWeightPanel(self, usdviewApi):
        # Imported here rather than at module scope: volumeWeightUI
        # imports Qt, and this file must stay importable without it.
        # The plugin directory is what usdview put on sys.path to find
        # this module, so a plain top-level import resolves the sibling;
        # the fallback covers a loader that used a different mechanism.
        try:
            import volumeWeightUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import volumeWeightUI

        return volumeWeightUI.OpenVolumeWeightPanel(
            usdviewApi,
            setWeightOverlay=self._SetWeightOverlay,
            hasWeightOverlay=self._HasWeightOverlay,
            undoStack=self._UndoStack())

    def _OpenLayerOpinionsPanel(self, usdviewApi):
        # Same lazy sibling import as _OpenVolumeWeightPanel. Shares the
        # undo stack, so Ctrl+Z spans an opinion delete and a gizmo drag.
        try:
            import layerOpinionsUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import layerOpinionsUI

        return layerOpinionsUI.OpenLayerOpinionsPanel(
            usdviewApi or self._api, self._UndoStack())

    def _OpenLayerStackPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenLayerOpinionsPanel.
        try:
            import layerStackUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import layerStackUI

        return layerStackUI.OpenLayerStackPanel(
            usdviewApi or self._api, self.MuteLayers, self._UndoStack())

    def _OpenAnimLayersPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenLayerStackPanel. MuteLayers
        # runs the one sublayer edit the panel makes (inserting the mix),
        # with the rig's evaluation released around the resync.
        try:
            import animLayersUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import animLayersUI

        return animLayersUI.OpenAnimLayersPanel(
            usdviewApi or self._api, self.MuteLayers, self._UndoStack())

    def MuteLayers(self, change):
        """Run `change(stage)`, a layer mute or unmute, with RigExec
        evaluation released around it.

        Muting a layer resyncs the whole stage, and OpenExec's stage
        listener does not take a resync of the pseudo-root: it fails a
        verification and leaves the exec network as it was. So the rig is
        deactivated first, the layers change with no exec system
        listening, and the rig is activated again on the recomposed stage,
        which compiles it fresh. Returns what `change` returned.
        """
        stage = self._api.dataModel.stage
        if not stage:
            return change(stage)
        wasActive = self._active
        self._activating = True
        try:
            if (getattr(self, "_lib", None) is not None
                    and getattr(self, "_cachedStage", None) is not None):
                # Deactivate THIS session's stage by name; the reactivation
                # below compiles the recomposed stage fresh.
                self._Imaging().Deactivate()
            self._active = False
            result = change(stage)
        finally:
            self._activating = False
        if wasActive or self._FindRigPaths(stage):
            self._ActivateCurrentStage()
        return result

    def _OpenProfilerPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenExecStackPanel: profilerUI
        # pulls in Qt, and this container must stay importable headless.
        # profilerModel beside it does not, which is what lets the CLI
        # run the same measurement with no Qt at all.
        try:
            import profilerUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import profilerUI

        return profilerUI.OpenProfilerPanel(usdviewApi or self._api)

    def _OpenAssistantPanel(self, usdviewApi=None):
        try:
            import assistantUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import assistantUI

        return assistantUI.OpenAssistantPanel(usdviewApi or self._api, self)

    def _OpenDeformerTogglesPanel(self, usdviewApi=None):
        # Same lazy sibling import as the other panels: this module pulls
        # in Qt and the container must stay importable headless.
        try:
            import deformerTogglesUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import deformerTogglesUI

        return deformerTogglesUI.OpenDeformerTogglesPanel(
            usdviewApi or self._api)

    def _OpenCacheStripPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenProfilerPanel: cacheStripUI
        # pulls in Qt, and this container must stay importable headless.
        # cacheStripPanel beside it does not, which is what lets the
        # headless tests drive the same poll/skip/action logic.
        try:
            import cacheStripUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import cacheStripUI

        panel = cacheStripUI.OpenCacheStripPanel(
            usdviewApi or self._api, self)
        self._stripPanel = panel
        return panel

    def StripLibrary(self):
        """
        This session's imaging handle, or None before the library loads.

        A handle, not the raw library: it answers to the same
        RigExecImaging_* names (cacheStripModel looks them up by name) and
        routes every one of them to THIS session's stage.
        """
        return self._Imaging()

    def StripRigs(self):
        """Active rig paths as strings, for the strip chooser."""
        return [str(path) for path in self._rigPaths]

    def StripWakeDriver(self):
        """Restart the recurring driver after a strip action."""
        # Older native libraries clear the configured range with the cache.
        self._PushWarmRangeFromStage()
        self._WakeWarmingDriver()

    def _OpenExecStackPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenVolumeWeightPanel: execStackUI
        # pulls in Qt, and this container must stay importable headless.
        try:
            import execStackUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import execStackUI

        return execStackUI.OpenExecStackPanel(usdviewApi or self._api)

    def _OpenAvarEditorPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenVolumeWeightPanel: avarEditorUI
        # pulls in Qt, and this container must stay importable headless.
        # Shares the undo stack, so Ctrl+Z spans a slider drag and a
        # gizmo drag alike.
        try:
            import avarEditorUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import avarEditorUI

        # A slider drag previews through the viewport tools' Hydra channel
        # and authors once on release; that channel is installed with the
        # tools, so make sure they exist even if the toolbar was never shown.
        self._EnsureViewportTools()
        return avarEditorUI.OpenAvarEditorPanel(
            usdviewApi or self._api, self._UndoStack())

    def _OpenPickerPanel(self, usdviewApi=None):
        # Same lazy sibling import as _OpenAvarEditorPanel: pickerUI pulls
        # in Qt and this container must stay importable headless.
        try:
            import pickerUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import pickerUI

        return pickerUI.OpenPickerPanel(
            usdviewApi or self._api, self._UndoStack())

    def _ImportHoverPicker(self):
        # Same lazy sibling import as the panels: Qt stays out of a
        # headless load of this container.
        try:
            import pickerHoverUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import pickerHoverUI
        return pickerHoverUI

    def _ToggleHoverPicker(self, usdviewApi=None):
        """Menu item: show or hide the hover picker."""
        if getattr(self, "_viewportRetired", False):
            return None
        return self._ImportHoverPicker().ToggleHoverPicker(
            usdviewApi or self._api, self._UndoStack())

    def _RestoreHoverPicker(self):
        if getattr(self, "_viewportRetired", False):
            return
        try:
            module = self._ImportHoverPicker()
            undo = self._UndoStack()
            module.InstallHotkey(self._api, undo)
            if (not getattr(self, "_viewportRetired", False) and
                    "--testScript" not in sys.argv and module.WasEnabled()):
                module.InstallHoverPicker(self._api, undo)
        except Exception as error:
            Tf.Warn("rigExecUsdview: hover picker unavailable: %s" % error)

    def _EnsureMarkingMenu(self):
        if getattr(self, "_viewportRetired", False):
            return None
        try:
            import markingMenuUI
            return markingMenuUI.InstallMarkingMenu(
                self._api, self._UndoStack(), switchIkFk=self.SwitchIkFk,
                knownLimbs=self._IkFkLimbs)
        except Exception as error:
            Tf.Warn("rigExecUsdview: marking menu unavailable: %s" % error)
            return None

    def _OpenGraphEditor(self, usdviewApi=None):
        """
        Open the graph editor on the SHARED undo stack, so Ctrl+Z spans
        graph edits and viewport gizmo drags alike.

        Takes no argument from the toolbar button, which has no
        usdviewApi of its own to pass. An editor extension may show its own
        home of the editor instead (editorExtension.ShowEditor).
        """
        api = usdviewApi or self._api
        shown = editorExtension.ShowEditor(api, editorExtension.GRAPH_EDITOR)
        if shown is not None:
            return shown
        # Same lazy sibling import as _OpenVolumeWeightPanel.
        try:
            import graphEditorUI
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import graphEditorUI

        return graphEditorUI.OpenGraphEditor(api, self._UndoStack())

    def _UndoStack(self):
        """
        The undo stack the viewport gizmos push onto, created once.

        Lazy for the same reason the panels are: rigExecUndo is Qt-free,
        but nothing needs a stack until something authors through it,
        and the two existing panels can adopt this one later.

        An editor extension may supply the session's stack
        (editorExtension.UndoStack); it keeps rigExecUndo.UndoStack's
        protocol.
        """
        if self._undoStack is None:
            try:
                import rigExecUndo
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import rigExecUndo
            stack = None
            if getattr(self, "_api", None) is not None:
                stack = editorExtension.UndoStack(self._api)
            self._undoStack = (stack if stack is not None
                               else rigExecUndo.UndoStack())
        return self._undoStack

    def _EnsureViewportTools(self):
        if getattr(self, "_viewportRetired", False):
            return None
        try:
            import gizmoUI
            controller = gizmoUI.InstallViewportTools(
                self._api, self._UndoStack(),
                openGraphEditor=self._OpenGraphEditor)
            if controller is not None:
                self._BindViewportTools(controller)
            return controller
        except Exception as error:
            Tf.Warn("rigExecUsdview: viewport tools unavailable: %s" % error)
            return None

    def _BindViewportTools(self, controller=None):
        if controller is not None:
            self._InstallOnionSkinButton(controller)
            self._InstallMotionTrails(controller)
        if getattr(self, "_viewportBound", False):
            return
        import gizmoFrames
        import gizmoTargets
        import gizmoPreview
        import ikfkMatch

        gizmoFrames.SetPublishedControlFrameReader(
            self._ReadPublishedControlFrame, session=self._api)
        ikfkMatch.SetPublishedValuesReader(self._ReadPublishedValues, session=self._api)
        gizmoPreview.SetSink(self._PreviewSink(), session=self._api)
        gizmoPreview.AddSampleListener(self._OnSelectionBBoxSample)
        gizmoPreview.AddListener(self._OnSelectionBBoxDrag)
        dataModel = self._api.dataModel
        dataModel.selection.signalPrimSelectionChanged.connect(
            self._OnSelectionBBoxShown)
        dataModel.viewSettings.signalSettingChanged.connect(
            self._OnSelectionBBoxShown)
        self._viewportBound = True

    def _PreviewSink(self):
        """
        The manipulation preview's route into rigExecImaging.

        Three thin calls over the C entry points, and only Update runs per
        mouse sample: the attribute paths are marshalled once per drag and
        every sample after that is an array of doubles, which is the shape the
        C side asked for so that dragging costs what dragging costs.

        Every call resolves the library FRESH. The viewport tools are built
        the first time they are shown, which can be before any rig is
        activated and is certainly before the stage is replaced the next time;
        a sink that captured the library at construction would preview against
        whichever one happened to be loaded then, or against none at all.

        The same goes for the stage: every call goes through this session's
        imaging handle, so a preview reaches the chains of the stage this
        window shows and nothing in any other session's viewport.
        """
        container = self

        class _Sink(object):
            def _Entry(self, name):
                lib = container._lib
                if lib is None or not container._active:
                    return None
                return getattr(container._Imaging(), name, None)

            def Begin(self, packedPaths):
                entry = self._Entry("RigExecImaging_BeginPreview")
                if entry is None:
                    return -1
                result = entry(packedPaths.encode("utf-8"))
                if result >= 0:
                    container._previewWarmingPaused = True
                    container._SleepWarmingDriver()
                return result

            def Update(self, values):
                entry = self._Entry("RigExecImaging_UpdatePreview")
                if entry is None:
                    return False
                # Packed through a buffer, not element by element: an
                # array slot can carry thousands of doubles.
                packed = array.array("d", values)
                buffer = (ctypes.c_double * len(packed)).from_buffer(packed)
                return entry(buffer, len(packed)) == 0

            def End(self, publish=True):
                # Without the republish when a commit authors next (see
                # gizmoPreview.End); a library predating that entry point
                # takes the plain end, which is correct and evaluates twice.
                entry = None if publish else self._Entry(
                    "RigExecImaging_EndPreviewWithoutPublish")
                if entry is None:
                    entry = self._Entry("RigExecImaging_EndPreview")
                if entry is None:
                    return False
                ended = entry() == 0
                if ended:
                    container._previewWarmingPaused = False
                    if getattr(container, "_warmingCommitPending", False):
                        container._ScheduleWarmingFlush()
                    else:
                        container._WakeWarmingDriver()
                return ended

        return _Sink()

    def ReadPublishedControlFrame(self, stage, path, time):
        """This session's published asset-space frame of `path` at `time`
        (Gf.Matrix4d), or None; answers for this session's stage only."""
        return self._ReadPublishedControlFrame(stage, path, time)

    def _ReadPublishedControlFrame(self, stage, path, time):
        if not self._active or self._lib is None or stage != self._cachedStage:
            return None
        read = getattr(self._lib, "RigExecImaging_GetControlFrameAssetSpace", None)
        if read is None:
            return None
        values = (ctypes.c_double * 16)()
        cacheId = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        isDefault = time.IsDefault()
        if not read(cacheId, str(path).encode("utf-8"),
                    0.0 if isDefault else time.GetValue(), int(isDefault), values):
            return None
        return Gf.Matrix4d(*[tuple(values[r*4:(r+1)*4]) for r in range(4)])

    def _ReadPublishedValues(self, stage, path, time):
        # The double array this session's rig published at `path` (an IK/FK
        # match's values) for the stage as it stands at `time`; THIS
        # session's stage only, as _ReadPublishedControlFrame. When the last
        # drawn generation is older than the stage, the viewport draws once
        # and the read is asked again.
        if not self._active or self._lib is None or stage != self._cachedStage:
            return None
        read = getattr(self._lib, "RigExecImaging_GetMovedDoublesForStage",
                       None)
        if read is None:
            return None
        cacheId = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        key = str(path).encode("utf-8")
        isDefault = time.IsDefault()
        frame = 0.0 if isDefault else time.GetValue()
        values = (ctypes.c_double * 32)()
        count = read(cacheId, key, frame, int(isDefault), values, 32)
        if count < 0:
            self._DrawNow()
            count = read(cacheId, key, frame, int(isDefault), values, 32)
        if count < 0:
            return None
        if count > 32:
            values = (ctypes.c_double * count)()
            count = read(cacheId, key, frame, int(isDefault), values, count)
        return [values[i] for i in range(count)]

    def _DrawNow(self):
        """Have the viewport draw the stage as it stands, now."""
        try:
            from pxr.Usdviewq.qt import QtWidgets
            self._api.UpdateViewport()
            QtWidgets.QApplication.processEvents()
        except Exception:
            pass

    def _IkFkLimbs(self, stage):
        """The stage's switchable limbs, found once per stage."""
        try:
            import ikfkMatch
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ikfkMatch
        if getattr(self, "_ikfkStage", None) is not stage:
            self._ikfkStage = stage
            self._ikfkLimbs = ikfkMatch.FindLimbs(stage)
        return ikfkMatch, self._ikfkLimbs

    def _IkFkTargets(self, api, prim):
        """The limbs a right-click on `prim` switches: its own, and when it
        is part of the selection, every selected control's."""
        ikfkMatch, limbs = self._IkFkLimbs(api.stage)
        clicked = ikfkMatch.LimbFor(limbs, prim.GetPath())             if prim is not None else None
        if clicked is None:
            return []
        selected = [p.GetPath() for p in api.dataModel.selection.getPrims()]
        chosen = [clicked]
        if prim.GetPath() in selected:
            for path in selected:
                limb = ikfkMatch.LimbFor(limbs, path)
                if limb is not None and limb not in chosen:
                    chosen.append(limb)
        return chosen

    def AppendIkFkItem(self, menu, prim, usdviewApi=None):
        """usdview's right-click menu: on a control of a switchable limb,
        "Switch <limb> to IK / FK". Adds nothing anywhere else."""
        api = usdviewApi or self._api
        stage = getattr(api, "stage", None)
        if stage is None or prim is None or not prim.IsValid():
            return None
        limbs = self._IkFkTargets(api, prim)
        if not limbs:
            return None
        time = self._IkFkTime(api)
        names = ", ".join(
            "%s to %s" % (limb.switchControl.name,
                          "FK" if limb.IsIk(stage, time) else "IK")
            for limb in limbs)
        menu.addSeparator()
        action = menu.addAction("Switch " + names)
        action.triggered.connect(
            lambda *_: self.SwitchIkFk(api, limbs))
        return action

    @staticmethod
    def _IkFkTime(api):
        frame = getattr(api, "frame", None)
        if isinstance(frame, Usd.TimeCode):
            return frame
        return Usd.TimeCode(float(frame)) if frame is not None else             Usd.TimeCode.Default()

    def SwitchIkFk(self, usdviewApi=None, limbs=None):
        """Switch `limbs` (default: every limb a selected control belongs
        to) to their other half, matched, as one undo entry. Returns
        [(limb, toIk, channels)]."""
        api = usdviewApi or self._api
        stage = getattr(api, "stage", None)
        if stage is None:
            return []
        ikfkMatch, known = self._IkFkLimbs(stage)
        import gizmoFrames
        import gizmoTargets
        chosen = list(limbs or [])
        if not chosen:
            for prim in api.dataModel.selection.getPrims():
                limb = ikfkMatch.LimbFor(known, prim.GetPath())
                if limb is not None and limb not in chosen:
                    chosen.append(limb)
        if not chosen:
            return []
        time = self._IkFkTime(api)
        mode = gizmoTargets.WRITE_ANIMATION
        try:
            import gizmoUI
            controller = gizmoUI.GetController(api)
            if controller is not None:
                mode = controller.WriteMode()
        except Exception:
            pass
        try:
            done = ikfkMatch.SwitchLimbs(stage, chosen, time, mode,
                                         self._UndoStack())
        except Exception as error:
            self._ShowStatus(api, "Switch IK / FK failed: %s" % error)
            return []
        self._ShowStatus(api, "Switched " + ", ".join(
            "%s to %s" % (limb.switchControl.name, "IK" if toIk else "FK")
            for limb, toIk, _ in done) + " (matched)")
        return done

    @staticmethod
    def _ShowStatus(api, text):
        window = getattr(api, "qMainWindow", None)
        bar = window.statusBar() if window is not None else None
        if bar is not None:
            bar.showMessage(text, 6000)

    def _ToggleViewportTools(self):
        """Menu item: show or hide the toolbar and its manipulators."""
        controller = self._EnsureViewportTools()
        if controller is None:
            return None
        controller.SetVisible(not controller.IsVisible())
        return controller

    def _EnsureViewCube(self):
        if getattr(self, "_viewportRetired", False):
            return None
        try:
            import viewCubeUI
            return viewCubeUI.InstallViewCube(self._api)
        except Exception as error:
            Tf.Warn("rigExecUsdview: view cube unavailable: %s" % error)
            return None

    def _ToggleViewCube(self):
        """Menu item: show or hide the view cube."""
        controller = self._EnsureViewCube()
        if controller is None:
            return None
        controller.SetVisible(not controller.IsVisible())
        return controller

    def _EnsureViewAxis(self):
        if getattr(self, "_viewportRetired", False):
            return None
        try:
            import viewAxisUI
            return viewAxisUI.InstallViewAxis(self._api)
        except Exception as error:
            Tf.Warn("rigExecUsdview: view axis unavailable: %s" % error)
            return None

    def _ToggleViewAxis(self):
        """Menu item: show or hide the view axis gizmo."""
        controller = self._EnsureViewAxis()
        if controller is None:
            return None
        controller.SetVisible(not controller.IsVisible())
        return controller

    def _OnionSkinSettings(self):
        settings = getattr(self, "_onionSkin", None)
        if settings is None:
            try:
                import onionSkinModel
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import onionSkinModel
            settings = onionSkinModel.OnionSkinSettings()
            settings.AddListener(self._ApplyOnionSkin)
            self._onionSkin = settings
            try:
                import gizmoPreview
                gizmoPreview.AddListener(self._OnOnionSkinDrag)
                gizmoPreview.AddSampleListener(self._OnOnionSkinSample)
            except ImportError:
                pass
        return settings

    def _OnOnionSkinDrag(self, pending):
        if pending is None:
            self._onionSkinDragDirty = False

    def _OnOnionSkinSample(self, sample):
        self._onionSkinDragDirty = True
        self._WakeFrameDemandDriver()
        last = getattr(self, "_onionSkinFollowedAt", 0.0)
        spacing = (_FRAME_DEMAND_TICK_MS
                   if getattr(self, "_onionSkinFollowCost", 0.0) > 8.0
                   else 0.0)
        if (time.monotonic() - last) * 1000.0 < spacing:
            return
        if not (self._active and self._lib):
            return
        try:
            self._FollowDragWithOnionSkin(self._Imaging())
        except Exception as error:
            Tf.Warn("rigExecUsdview: onion skin could not follow the drag: "
                    "%s" % error)

    def _FollowDragWithOnionSkin(self, imaging):
        if not getattr(self, "_onionSkinDragDirty", False):
            return False
        self._onionSkinDragDirty = False
        self._onionSkinFollowedAt = time.monotonic()
        settings = getattr(self, "_onionSkin", None)
        trails = getattr(self, "_motionTrails", None)
        showTrails = trails is not None and trails.Shown()
        if (settings is None or
                not (settings.Shown(self._IsPlaying()) or showTrails) or
                not imaging.Has("UpdatePreviewFrames")):
            return False
        import gizmoPreview
        import onionSkinModel
        sample = gizmoPreview.LastSample(self._api)
        if sample is None or not sample.slots:
            return False
        now = self._api.dataModel.currentFrame
        if now.IsDefault():
            return False
        now = now.GetValue()
        times = set()
        if settings.Shown(self._IsPlaying()):
            times.update(now + offset for offset in settings.Offsets())
        if showTrails:
            times.update(trails.PreviewTimes(now))
        times.discard(now)
        if not times:
            return False
        edit = sample.editTime if sample.editTime is not None else now
        times, values = onionSkinModel.PredictPreviewFrames(
            sample, edit, sorted(times))
        started = time.perf_counter()
        added = imaging.UpdatePreviewFrames(times, values)
        self._onionSkinFollowCost = (time.perf_counter() - started) * 1000.0
        return added > 0

    def _ImagingForStage(self):
        if self._EnsureLibrary() is None:
            return None
        api = getattr(self, "_api", None)
        if getattr(self, "_cachedStage", None) is None and api is not None:
            stage = api.dataModel.stage
            if stage:
                UsdUtils.StageCache.Get().Insert(stage)
                self._cachedStage = stage
        return self._Imaging()

    def _ApplyOnionSkin(self):
        settings = getattr(self, "_onionSkin", None)
        if settings is None:
            return False
        if not getattr(self, "_lib", None) and not settings.enabled:
            return False
        if self._ImagingForStage() is None:
            return False
        import onionSkinModel
        playing = self._IsPlaying()
        self._onionSkinPlaying = playing
        try:
            applied = onionSkinModel.Apply(self._Imaging(), settings, playing)
        except AttributeError:
            return False
        if not applied:
            Tf.Warn("rigExecUsdview: this rigExecImaging has no onion skin")
            return False
        self._WakeFrameDemandDriver()
        try:
            self._api.UpdateViewport()
        except Exception:
            pass
        return True

    def _ToggleOnionSkin(self):
        settings = self._OnionSkinSettings()
        settings.Toggle()
        self._ShowStatus(self._api, "Onion skin %s"
                         % ("on" if settings.enabled else "off"))
        return settings

    def _InstallMotionTrails(self, controller):
        if getattr(self, "_motionTrails", None) is not None:
            return
        try:
            import motionTrailUI
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import motionTrailUI
        container = self

        def ReadFrames(paths, times):
            if not (container._active and container._lib):
                return None
            imaging = container._Imaging()
            if imaging is None:
                return None
            return imaging.GetControlFrames(paths, times)

        try:
            self._motionTrails = motionTrailUI.MotionTrailController(
                self._api, controller, self._OnionSkinSettings(),
                readFrames=ReadFrames, wake=self._WakeFrameDemandDriver,
                parent=controller)
        except Exception as error:
            Tf.Warn("rigExecUsdview: motion trails unavailable: %s" % error)
            self._motionTrails = None

    def _InstallOnionSkinButton(self, controller):
        toolbar = getattr(controller, "toolbar", None)
        if toolbar is None or getattr(toolbar, "onionSkinAction", None):
            return
        from pxr.Usdviewq.qt import QtCore
        import gizmoIcons
        import gizmoWidgets
        settings = self._OnionSkinSettings()
        action = gizmoWidgets.QtActionWidgets.QAction("Onion Skin", toolbar)
        action.setIcon(gizmoIcons.Icon("onionSkin"))
        action.setCheckable(True)
        action.setChecked(settings.enabled)
        action.setToolTip("Onion skin: ghosts of the frames around this one. "
                          "Right-click for its options.")
        action.toggled.connect(
            lambda on: setattr(self._OnionSkinSettings(), "enabled", on))
        toolbar.addAction(action)
        toolbar.onionSkinAction = action
        button = toolbar.widgetForAction(action)
        if button is not None:
            button.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(
                lambda point: self._OpenOnionSkinPanel())

        def Sync():
            if action.isChecked() != settings.enabled:
                action.blockSignals(True)
                action.setChecked(settings.enabled)
                action.blockSignals(False)

        settings.AddListener(Sync)

    def _OpenOnionSkinPanel(self, usdviewApi=None):
        import onionSkinUI
        self._onionSkinPanel = onionSkinUI.OpenOnionSkinPanel(
            usdviewApi or self._api, self._OnionSkinSettings(),
            getattr(self, "_onionSkinPanel", None))
        return self._onionSkinPanel

    def _FrameValue(self, frame=None):
        """
        \\p frame as a plain double, defaulting to the data model's
        current frame.

        The argument exists because the data model's current frame is NOT
        readable from inside its own change signal. RootDataModel's
        setter emits currentFrameChanged(value) and only THEN assigns
        self._currentFrame (rootDataModel.py:158-160), so a handler that
        re-reads the property is delivered the frame the artist just left.
        Every consumer of this frame -- the pose, the guides, and the
        influence overlay -- would then be one scrub behind.
        """
        if frame is None:
            frame = self._api.dataModel.currentFrame
        if isinstance(frame, Usd.TimeCode):
            if frame.IsDefault():
                return 0.0
            return frame.GetValue()
        return float(frame)

    def _Shutdown(self):
        self._viewportRetired = True
        ready = sys.modules.get("stageViewReady")
        api = getattr(self, "_api", None)
        if ready is not None and api is not None:
            ready.Retire(api)
        try:
            self._DeactivateImaging()
        except Exception:
            pass
        try:
            for _name in ("_warmingTimer", "_warmingIdleTimer",
                          "_cacheDisplayTimer", "_selectionBBoxTimer"):
                timer = getattr(self, _name, None)
                if timer is not None:
                    timer.stop()
        except Exception:
            pass
        self._active = False
        try:
            self._ClearTimelineOverlay()
        except Exception:
            pass
        timeline = getattr(self, "_timeline", None)
        if timeline is not None:
            try:
                timeline.Shutdown()
            except Exception:
                pass
        self._RevokeStageNotice()
        try:
            self._ReleaseCachedStage()
        except Exception:
            pass

    def _RevokeStageNotice(self):
        """Stop observing edits on the previously opened stage."""
        key = getattr(self, "_stageNoticeKey", None)
        if key is not None:
            try:
                key.Revoke()
            except Exception:
                pass
        self._stageNoticeKey = None

    def _ObserveStage(self, stage):
        """Observe the stage even when it does not contain a rig yet."""
        self._RevokeStageNotice()
        if stage:
            self._stageNoticeKey = Tf.Notice.Register(
                Usd.Notice.ObjectsChanged,
                self._OnStageObjectsChanged,
                stage)

    @staticmethod
    def _FindRigPaths(stage):
        if not stage:
            return []
        return sorted(
            (prim.GetPath() for prim in stage.Traverse()
             if prim.GetTypeName() == "RigExecRoot"),
            key=lambda path: str(path))

    @staticmethod
    def _RootsHaveActivationCandidates(stage, rigPaths):
        """Whether every live-authored root has something it can publish.

        Defining a root, its grouping scopes, and its first output produces
        separate synchronous USD notices.  Waiting through the first two
        avoids knowingly compiling an empty intermediate rig (and warning the
        artist about the perfectly ordinary act of building it).  This is
        only a readiness hint: native Compile remains the authority and still
        validates the complete composed contract.
        """
        outputTypes = {
            "RigExecControl", "RigExecJoint",
            "RigExecSphereWeight", "RigExecPlaneWeight",
            "RigExecCurveWeight",
        }
        for rigPath in rigPaths:
            root = stage.GetPrimAtPath(rigPath)
            found = False
            for prim in Usd.PrimRange(root):
                if prim.GetTypeName() in outputTypes:
                    found = True
                    break
                # A mover anywhere under the root -- carrying rigExec:moves
                # is what makes it one, as it is to the native compiler.
                if prim.GetRelationship("rigExec:moves"):
                    found = True
                    break
            if not found:
                return False
        return True

    def _OnStageObjectsChanged(self, notice, stage):
        """Activate when a rig is authored into an already-open stage.

        The no-argument launcher opens a rootless blank layer.  A stage-
        replacement-only plugin never sees the RigExecRoot subsequently
        created in that layer, so its joints cannot enter the Hydra chain
        until the file is reopened.

        Retry while roots exist but activation is still down.  Creating the
        root itself is normally one edit and creating its first output is a
        later edit: the first compile is correctly rejected as empty, and the
        second notice is what makes the now-valid rig start drawing.
        """
        if getattr(self, "_activating", False):
            return
        # Any edit re-centers warming: an idle delay after the burst commits
        # (neighbors plus sweep around the playhead) instead of idling, so
        # an edit at a held playhead warms without waiting for a scrub. Set
        # for every notice -- gizmo releases, undo/redo, panel commits --
        # and consumed by the flush (or the next frame tick without Qt), so
        # a burst of notices warms once, not per edit. The delay keeps the
        # synchronous sampling burst off the gesture (see
        # _WARMING_COMMIT_DELAY_MS).
        self._warmingCommitPending = True
        # An already-running idle timer must observe the same debounce as
        # the commit timer; otherwise a drag still samples its changing rig
        # every idle tick before the delayed commit has a chance to fire.
        self._SleepWarmingDriver()
        self._ScheduleWarmingFlush()
        self._ScheduleCacheDisplayRefresh()
        self._ScheduleSelectionBBoxRefresh()
        # A root appears, goes or changes type only by a prim resync; a
        # running rig skips the whole-stage walk on every other edit.
        if self._active and not any(
                p.IsPrimPath() or p.IsAbsoluteRootPath()
                for p in notice.GetResyncedPaths()):
            return
        rigPaths = self._FindRigPaths(stage)
        if not (rigPaths != self._rigPaths or
                (rigPaths and not self._active)):
            return
        if (rigPaths == self._rigPaths and not self._active and
                stage == getattr(self, "_cachedStage", None)):
            # Same roots, failed activation: the native context retries on
            # this edit itself. Re-activating here would compile twice.
            self._ScheduleNativeAdoption()
            return
        if rigPaths and not self._RootsHaveActivationCandidates(
                stage, rigPaths):
            return
        self._ActivateCurrentStage()

    def _ReleaseCachedStage(self, liveStage=None):
        """
        Drops our StageCache reference unless usdview is still using it.

        Insert() takes a reference the cache holds for the life of the
        PROCESS unless someone erases it, and the cache outlives usdview's
        own release of the stage. Leaving it pinned means the stage, its
        layers, and everything Python built inside them are still alive at
        interpreter finalization, where releasing them touches Python
        state after the GIL is gone -- a fatal PyThreadState_Get on exit
        rather than anything visible while the app runs.

        In this OpenUSD Python binding, StageCache.Insert transfers the strong
        stage ownership into the cache and leaves Python holding a weak stage
        wrapper. Erasing the entry while usdview still exposes that wrapper
        turns its current stage into an invalid null stage. Keep the current
        live stage cached through activation failures; an actual stage
        replacement or _Shutdown releases it safely.
        """
        if self._cachedStage is None:
            return
        if self._cachedStage is liveStage:
            return
        try:
            UsdUtils.StageCache.Get().Erase(self._cachedStage)
        except Exception as error:
            Tf.Warn("rigExecUsdview: could not release the cached stage: %s"
                    % error)
        self._cachedStage = None

    def _ShowSelectedGuides(self, *args):
        """
        A selected control is always drawn: one whose guide:displayOpacity
        a dial has driven to zero (an IK control while its limb is in FK,
        a visibility tier) shows while it is selected, whether it was
        picked in the outliner, a picker or a selection set, and hides
        again when it is not.
        """
        imaging = self._ImagingForStage()
        if imaging is None or not imaging.Has("SetShownGuides"):
            return
        dataModel = self._api.dataModel
        # usdview closes a stage by setting None, and its selection still
        # names prims that it would look up there.
        if not dataModel.stage:
            return
        controls = {prim.GetPath() for prim in dataModel.selection.getPrims()
                    if prim and prim.GetTypeName() == "RigExecControl"}
        if controls == self._shownGuides:
            return
        if imaging.SetShownGuides(sorted(controls)) != 0:
            return
        self._shownGuides = controls
        # usdview keeps the bounds it computed while a control was hidden,
        # and frames the selection from them.
        clearCaches = getattr(dataModel, "_clearCaches", None)
        if clearCaches is not None:
            clearCaches()
        # The first stage is replaced before usdview has its viewport.
        controller = getattr(self._api, "_UsdviewApi__appController", None)
        if getattr(controller, "_stageView", None) is not None:
            self._api.UpdateViewport()

    def _OnStageReplaced(self):
        stage = self._api.dataModel.stage
        if stage:
            target = stage.GetEditTarget()
            # usdview selects the session layer with an identity map. Its
            # frame rate can differ from the stage's; retain the composed
            # time mapping so keys are authored at the displayed frame.
            if (target.GetLayer() == stage.GetSessionLayer() and
                    target.GetMapFunction().isIdentity):
                stage.SetEditTarget(stage.GetEditTargetForLocalLayer(
                    stage.GetSessionLayer()))
        self._ObserveStage(stage)
        self._ActivateCurrentStage()
        self._shownGuides = set()
        self._ShowSelectedGuides()
        # After activation, so the first gizmo target is resolved
        # against a stage the evaluator has already published.
        self._EnsureViewportTools()
        self._EnsureViewCube()
        self._EnsureViewAxis()
        self._RestoreHoverPicker()
        # Only once a panel was opened: importing it pulls in Qt.
        assistant = sys.modules.get("assistantUI")
        if assistant is not None:
            assistant.StageReplaced(self._api, self)
        self._EnsureMarkingMenu()
        editorExtension.StageReplaced(getattr(self, "_api", None))

    def ReadPublishedGeneration(self, stage):
        """The imaging generation of this session's published snapshot, or
        None."""
        if not self._active or self._lib is None or stage != self._cachedStage:
            return None
        read = getattr(self._lib, "RigExecImaging_GetGenerationForStage", None)
        if read is None:
            return None
        read.argtypes = [ctypes.c_longlong]
        read.restype = ctypes.c_longlong
        cacheId = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        return int(read(cacheId))

    def _ActivateCurrentStage(self):
        stage = self._api.dataModel.stage
        if getattr(self, "_activating", False):
            return
        self._activating = True
        try:
            self._ResetWarmingDriver()
            self._active = False
            self._rigPaths = []
            # A scene-index store outlives a stage replacement.  Clear the old
            # activation before inspecting or attempting the new stage so a
            # no-rig stage, load failure, or compile failure cannot inherit a
            # previous stage's path-addressed deformation.
            #
            # Deactivate BEFORE erasing: the imaging registry resolves the
            # stage out of the cache, so pulling it first would leave the
            # registry holding a handle to something it can no longer look up.
            #
            # Only THIS session's previous stage: with several sessions in
            # one process, each keeps its own imaging context evaluating.
            self._DeactivateImaging()
            self._ReleaseCachedStage(stage)
            if not stage:
                return
            # An empty path passed to the C surface means every RigExecRoot on
            # the stage. Keep the paths here for diagnostics/UI rather than
            # silently selecting the first character.
            self._rigPaths = self._FindRigPaths(stage)
            if not self._rigPaths:
                self._ApplyOnionSkin()
                return
            if self._EnsureLibrary() is None:
                return

            UsdUtils.StageCache.Get().Insert(stage)
            self._cachedStage = stage
            # Authored joint and weight guides remain drawable when rig
            # activation fails, and still require guide purpose enabled.
            try:
                self._api.dataModel.viewSettings.displayGuide = True
            except Exception:
                pass
            status = self._Imaging().Activate(b"", self._FrameValue())
            if status == 0:
                self._OnActivated(stage)
            else:
                Tf.Warn("rigExecUsdview: activation failed (%d)" % status)
                # The cache is the current stage's strong owner. Retain it so
                # a malformed rig disables RigExec without invalidating
                # usdview's stage; replacement or _Shutdown eventually erases
                # it. The native context keeps drawing authored guides and
                # retries the compile on later edits; _AdoptNativeActivation
                # picks up its success.
        finally:
            self._activating = False
            self._NotifyStripTick(False)

    def _OnActivated(self, stage):
        """Plugin-side setup once the native context is active on `stage`."""
        self._active = True
        if getattr(self._api, "_UsdviewApi__appController", None) is not None:
            from pxr.Usdviewq.qt import QtCore
            # Plugin activation precedes construction of usdview's playback timer.
            QtCore.QTimer.singleShot(0, self._EnsurePlaybackDriver)
        # Activation installs the native evaluator's stage notice.
        # Re-register ours afterwards so root removal/addition reaches
        # this root-set guard before the evaluator tries to recompile
        # a session whose root has just disappeared. Ordinary edits
        # fall through here and are then handled by the native notice.
        self._ObserveStage(stage)
        self._PushWarmRangeFromStage()
        self._EnsureTimelineOverlay()
        self._WakeWarmingDriver()
        self._ApplyOnionSkin()

    def _EnsurePlaybackDriver(self):
        if self._active and getattr(self, "_playbackDriver", None) is None:
            import playbackDriver
            self._playbackDriver = playbackDriver.Install(self._api)

    def _AdoptNativeActivation(self):
        """Finish setup when the native edit-driven retry activated the rig.

        Runs after the notice that triggered the retry has been delivered to
        every listener, since this plugin's listener may run first.
        """
        self._adoptPending = False
        if self._active or getattr(self, "_activating", False):
            return
        stage = self._api.dataModel.stage
        if (not stage or stage != getattr(self, "_cachedStage", None)
                or self._lib is None):
            return
        try:
            active = self._Imaging().IsActive()
        except Exception:
            return
        if active:
            self._OnActivated(stage)

    def _ScheduleNativeAdoption(self):
        if getattr(self, "_adoptPending", False):
            return
        self._adoptPending = True
        try:
            from pxr.Usdviewq.qt import QtCore
            QtCore.QTimer.singleShot(0, self._AdoptNativeActivation)
        except Exception:
            # Without Qt the next frame change adopts it.
            pass

    def _ScheduleWarmingFlush(self):
        # Coalesced like the pending flag, and deferred past the gesture.
        # The timer restarts on every notice, so a burst -- or a sustained
        # notice stream, whose single-shots would otherwise fire mid-stream
        # -- warms once, when it stops. Without Qt (or without usdview's
        # shim) this degrades to the pending flag, which the next frame
        # change consumes.
        timer = getattr(self, "_warmingTimer", None)
        if getattr(self, "_warmingFlushArmed", False):  # bare test containers skip __init__
            if timer is not None:
                try:
                    timer.start(_WARMING_COMMIT_DELAY_MS)
                except Exception:
                    pass
            return
        try:
            from pxr.Usdviewq.qt import QtCore
        except Exception:
            return
        self._warmingFlushArmed = True
        try:
            if timer is None:
                timer = QtCore.QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(self._FlushWarmingCommit)
                self._warmingTimer = timer
            timer.start(_WARMING_COMMIT_DELAY_MS)
        except Exception:
            self._warmingFlushArmed = False

    def _ResetWarmingDriver(self):
        """Discard the previous activation's delayed work and display."""
        self._SleepWarmingDriver()
        timer = getattr(self, "_warmingTimer", None)
        if timer is not None:
            timer.stop()
        displayTimer = getattr(self, "_cacheDisplayTimer", None)
        if displayTimer is not None:
            displayTimer.stop()
        self._warmingCommitPending = False
        self._warmingFlushArmed = False
        self._warmRangeFrames = []
        self._previewWarmingPaused = False
        self._ClearTimelineOverlay()

    def _ScheduleCacheDisplayRefresh(self):
        # The native notice handlers retire entries after this listener.
        # Refresh on the next Qt turn, independently of the warming debounce,
        # so a sustained edit displays dirty frames while warming is paused.
        try:
            from pxr.Usdviewq.qt import QtCore
            timer = getattr(self, "_cacheDisplayTimer", None)
            if timer is None:
                timer = QtCore.QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(self._RefreshCacheDisplay)
                self._cacheDisplayTimer = timer
            if not timer.isActive():
                timer.start(0)
        except Exception:
            pass

    def _OnSelectionBBoxSample(self, sample):
        if sample.stage is None or sample.stage == self._api.stage:
            self._RefreshSelectionBBox()

    def _OnSelectionBBoxDrag(self, pending):
        # The end of a preview: an aborted drag authors nothing, so no
        # notice follows it, and the rig is republished after this call.
        if pending is None:
            self._ScheduleSelectionBBoxRefresh()

    def _OnSelectionBBoxShown(self, *unused):
        # A selection or a view setting changed: usdview has just computed
        # its box, from caches an edit made while none was drawn left behind.
        if self._selectionBBoxStale:
            self._RefreshSelectionBBox()

    def _ScheduleSelectionBBoxRefresh(self):
        # On the next Qt turn, like the cache display: the native notice
        # handlers run after this listener, and a burst refreshes once.
        try:
            from pxr.Usdviewq.qt import QtCore
            timer = getattr(self, "_selectionBBoxTimer", None)
            if timer is None:
                timer = QtCore.QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(self._RefreshSelectionBBox)
                self._selectionBBoxTimer = timer
            if not timer.isActive():
                timer.start(0)
        except Exception:
            pass

    def _RefreshSelectionBBox(self):
        """Recompute the box usdview draws around the selection.

        usdview keeps it (StageView._selectionBBox) from the last selection
        or frame change and computes it through caches nothing clears on an
        edit, so the box stays behind through a drag, which authors nothing
        until the release, and after a commit, an undo or Zero Pose. Only
        the selection is recomputed: the bound of the whole stage, which
        StageView.recomputeBBox also takes, is the expensive part and is
        not drawn while something is selected. With no box to draw the
        caches are left as they are, stale, until one is shown.
        """
        try:
            controller = getattr(self._api, "_UsdviewApi__appController", None)
            view = getattr(controller, "_stageView", None)
            dataModel = self._api.dataModel
            if view is None or not dataModel.stage:
                return
            settings = dataModel.viewSettings
            prims = dataModel.selection.getLCDPrims()
            drawn = (settings.showBBoxes and
                     (settings.showAABBox or settings.showOBBox) and
                     bool(prims) and
                     not (len(prims) == 1 and prims[0].IsPseudoRoot()))
            self._selectionBBoxStale = not drawn
            if not drawn:
                return
            dataModel._clearCaches()
            view._selectionBBox = view.getSelectionBBox()
            view._selectionBrange = view._selectionBBox.ComputeAlignedRange()
            view.update()
        except Exception:
            pass

    def _RefreshCacheDisplay(self):
        # Display only: sampling and warming wait for _FlushWarmingCommit.
        if not (self._active and self._lib):
            return
        panel = getattr(self, "_stripPanel", None)
        if panel is not None:
            try:
                panel.PollAfterEdit()
            except Exception:
                self._stripPanel = None
        frames = self._WarmRangeFrames(getattr(self, "_cachedStage", None))
        if frames != getattr(self, "_warmRangeFrames", None):
            # The delayed commit will push a changed range to native warming.
            # Until then, old frame positions must not retain green cells.
            self._ClearTimelineOverlay()
            return
        model = self._CacheStripModel()
        states = []
        for rigPath in self._rigPaths:
            one = model.FetchFrameStates(self._Imaging(), str(rigPath), frames)
            if one is None:
                self._ClearTimelineOverlay()
                return
            states.extend(one)
        self._UpdateTimelineOverlay(states)

    def _FlushWarmingCommit(self):
        # The release path: consume a pending edit-commit at the held
        # playhead. Fires from the idle timer, so the synchronous sampling
        # burst runs after the gesture, not inside it. AttributeError-
        # tolerant like _OnFrameChanged: older shims may name the trigger
        # differently.
        self._warmingFlushArmed = False
        if not self._warmingCommitPending:
            return
        if not (self._active and self._lib):
            return
        if getattr(self, "_previewWarmingPaused", False):
            return
        if self._IsNavigating():
            self._ScheduleWarmingFlush()
            return
        self._warmingCommitPending = False
        try:
            self._Imaging().OnEditCommitted()
        except AttributeError:
            pass
        self._WakeWarmingDriver()

    @staticmethod
    def _CacheStripModel():
        # Lazy sibling import like the panels: cacheStripModel is Qt-free
        # and pxr-free, but the plugin directory reaches sys.path only
        # through the loader that found this module.
        try:
            import cacheStripModel
        except ImportError:
            sys.path.insert(
                0, os.path.dirname(os.path.abspath(__file__)))
            import cacheStripModel
        return cacheStripModel

    def _HasFrameStates(self):
        # The recurring driver needs the per-frame state query: without
        # it there is nothing to sleep on, so an older library stays on
        # frame-change-only warming rather than spinning a blind timer.
        if self._lib is None:
            return False
        return getattr(self._Imaging(), "RigExecImaging_GetFrameStates",
                        None) is not None

    def _WarmRangeFrames(self, stage):
        try:
            model = self._CacheStripModel()
        except Exception:
            return []
        try:
            start = stage.GetStartTimeCode()
            end = stage.GetEndTimeCode()
        except Exception:
            return []
        return model.FrameListForRange(start, end)

    def _PushWarmRangeFromStage(self):
        # SetWarmRange from the stage range on activation, so the
        # full-range cursor visits the timeline instead of the default
        # playhead-relative sweep. Empty ranges must also be pushed to
        # replace any range left over from earlier stage metadata.
        stage = self._cachedStage
        if stage is None or self._lib is None:
            return
        frames = self._WarmRangeFrames(stage)
        self._warmRangeFrames = frames
        try:
            model = self._CacheStripModel()
        except Exception:
            return
        for rigPath in self._rigPaths:
            model.PushWarmRange(self._Imaging(), str(rigPath), frames)

    def _RepushWarmRangeIfChanged(self):
        # A stage-range edit leaves the pushed warm range stale: the
        # full-range cursor would sweep the old timeline while new
        # frames stay uncached. Every driver wake re-pushes when the
        # stage range drifted, so activation, edit-commit, frame-change,
        # and strip-action wakes all pick up range changes. Runs before
        # the Qt/timer checks below on purpose: without Qt there is no
        # recurring tick, but the wake still refreshes the native range
        # for the synchronous frame-change sweeps. getattr-tolerant:
        # bare test containers skip __init__ and carry no stage at all.
        stage = getattr(self, "_cachedStage", None)
        if stage is None or getattr(self, "_lib", None) is None:
            return
        try:
            start = stage.GetStartTimeCode()
            end = stage.GetEndTimeCode()
            model = self._CacheStripModel()
            drifted = model.WarmRangeDrifted(
                getattr(self, "_warmRangeFrames", None), start, end)
        except Exception:
            return
        if drifted:
            self._PushWarmRangeFromStage()

    def _WakeFrameDemandDriver(self):
        # Frames on demand: a recurring tick while a rig is active. Readers
        # that sample a rig output at a time offset get "not yet" until the
        # frame is cached; the tick turns cached frames into answers (and
        # Hydra dirties), and outside playback hands the rest to the idle
        # sweep, which warms them on the background workers first. An
        # older library without the entry points never starts it.
        if not (self._active and self._lib):
            return
        if not self._Imaging().Has("HasFrameDemand"):
            return
        try:
            from pxr.Usdviewq.qt import QtCore
        except Exception:
            return
        try:
            timer = getattr(self, "_frameDemandTimer", None)
            if timer is None:
                timer = QtCore.QTimer()
                timer.setSingleShot(False)
                timer.timeout.connect(self._TickFrameDemand)
                self._frameDemandTimer = timer
            if not timer.isActive():
                timer.start(_FRAME_DEMAND_TICK_MS)
        except Exception:
            pass

    def _TickFrameDemand(self):
        if not (self._active and self._lib):
            try:
                self._frameDemandTimer.stop()
            except Exception:
                pass
            return
        imaging = self._Imaging()
        onionSkin = getattr(self, "_onionSkin", None)
        if (onionSkin is not None and onionSkin.enabled and
                self._IsPlaying() != getattr(self, "_onionSkinPlaying",
                                             False)):
            self._ApplyOnionSkin()
        try:
            if self._FollowDragWithOnionSkin(imaging):
                self._api.UpdateViewport()
        except Exception as error:
            Tf.Warn("rigExecUsdview: onion skin could not follow the drag: "
                    "%s" % error)
        try:
            if imaging.HasFrameDemand() != 1:
                return
            if self._IsPlaying() or self._IsNavigating():
                # Cached frames only: warming sweeps wait for idle.
                imaging.ServiceFrameDemand()
            else:
                # OnIdle services the demand first, then enqueues the
                # frames still missing ahead of its regular sweep.
                imaging.OnIdle()
        except AttributeError:
            return
        if onionSkin is not None and onionSkin.Shown(self._IsPlaying()):
            try:
                self._api.UpdateViewport()
            except Exception:
                pass

    def _WakeWarmingDriver(self):
        # Start (or keep) the recurring idle driver: it ticks OnIdle
        # while unwarm frames remain in range and sleeps otherwise.
        # Wakes on SetTime, edit commit, and range change; the range
        # re-push runs first so a stale timeline never starts the tick.
        # Without Qt there is no recurring tick at all -- frame changes
        # warm synchronously as before.
        if not (self._active and self._lib):
            return
        self._WakeFrameDemandDriver()
        self._RepushWarmRangeIfChanged()
        if (getattr(self, "_warmingCommitPending", False)
                or getattr(self, "_previewWarmingPaused", False)):
            return
        if not self._HasFrameStates():
            return
        try:
            from pxr.Usdviewq.qt import QtCore
        except Exception:
            return
        try:
            timer = getattr(self, "_warmingIdleTimer", None)
            if timer is None:
                timer = QtCore.QTimer()
                timer.setSingleShot(False)
                timer.timeout.connect(self._TickWarmingDriver)
                self._warmingIdleTimer = timer
            self._warmingIdleLastStates = None
            self._warmingIdleLastProgress = None
            self._warmingIdleStallTicks = 0
            if not timer.isActive():
                timer.start(_WARMING_IDLE_TICK_MS)
        except Exception:
            pass

    def _SleepWarmingDriver(self):
        try:
            timer = getattr(self, "_warmingIdleTimer", None)
            if timer is not None:
                timer.stop()
        except Exception:
            pass
        self._warmingIdleLastStates = None
        self._warmingIdleLastProgress = None
        self._warmingIdleStallTicks = 0

    def _NotifyStripTick(self, mayHaveEnqueued, states=None):
        # Forward one recurring tick to the open strip panel, with
        # the tick's own enqueue knowledge: sleep paths pass False
        # (no sweep ran, so no enqueue could have flipped states
        # behind the completions counter), sweeps pass True. A dead
        # panel detaches rather than breaking the driver tick. Ticks
        # that queried states also paint the timeline overlay with
        # them -- no second C call.
        panel = getattr(self, "_stripPanel", None)
        if panel is not None:
            try:
                panel.PollTick(mayHaveEnqueued)
            except Exception:
                self._stripPanel = None
        if states is not None:
            self._UpdateTimelineOverlay(states)

    def _EnsureTimelineOverlay(self):
        # The timeline overlay, installed once per window over
        # usdview's own slider. Headless-safe: without Qt, without a
        # main window (as in bare test containers), or without a
        # findable slider, there is no overlay and every update below
        # is a no-op.
        if getattr(self, "_timelineOverlay", None) is not None:
            return
        try:
            try:
                import cacheTimelineOverlay
            except ImportError:
                sys.path.insert(
                    0, os.path.dirname(os.path.abspath(__file__)))
                import cacheTimelineOverlay
            self._timelineOverlay =                 cacheTimelineOverlay.InstallTimelineOverlay(
                    self._api.qMainWindow)
        except Exception:
            self._timelineOverlay = None

    def _UpdateTimelineOverlay(self, states):
        # Paints one driver tick's states over the timeline slider.
        # The band shows the first rig's frames; multi-rig sessions
        # still sleep and wake on every rig, only the overlay is
        # single-rig. A dead widget detaches like the strip panel.
        widget = getattr(self, "_timelineOverlay", None)
        if widget is None:
            return
        frames = getattr(self, "_warmRangeFrames", None) or []
        rigStates = list(states)
        if len(rigStates) > len(frames):
            rigStates = rigStates[:len(frames)]
        try:
            widget.Update(rigStates, frames)
        except Exception:
            self._timelineOverlay = None

    def _ClearTimelineOverlay(self):
        widget = getattr(self, "_timelineOverlay", None)
        if widget is None:
            return
        try:
            widget.Clear()
        except Exception:
            self._timelineOverlay = None

    def _TickWarmingDriver(self):
        # One recurring tick at a held playhead: query every rig's
        # states over the warm range and idle-sweep while any frame
        # is unwarm, else sleep until the next wake. Several unchanged
        # ticks with nothing in flight allow native sampling retries and
        # its live fallback before parking uncacheable work.
        if not (self._active and self._lib):
            self._SleepWarmingDriver()
            self._ClearTimelineOverlay()
            self._NotifyStripTick(False)
            return
        if (getattr(self, "_warmingCommitPending", False)
                or getattr(self, "_previewWarmingPaused", False)):
            self._SleepWarmingDriver()
            return
        if self._IsPlaying() or self._IsNavigating():
            # Keep the timer armed: RootDataModel has no playingChanged
            # signal, so the next idle tick resumes after playback or navigation.
            return
        # A range edit that lands mid-warm re-centers the sweep from
        # here, so the tick below queries the timeline the stage has,
        # not the one activation pushed.
        self._RepushWarmRangeIfChanged()
        try:
            model = self._CacheStripModel()
        except Exception:
            self._SleepWarmingDriver()
            self._NotifyStripTick(False)
            return
        frames = getattr(self, "_warmRangeFrames", None) or []
        if not frames:
            self._SleepWarmingDriver()
            self._NotifyStripTick(False)
            return
        states = []
        for rigPath in self._rigPaths:
            one = model.FetchFrameStates(self._Imaging(), str(rigPath),
                                       frames)
            if one is None:
                self._SleepWarmingDriver()
                self._NotifyStripTick(False)
                return
            states.extend(one)
        if not model.AnyUnwarm(states):
            self._SleepWarmingDriver()
            self._NotifyStripTick(False, states)
            return
        last = getattr(self, "_warmingIdleLastStates", None)
        progressEntry = getattr(self._Imaging(),
                               "RigExecImaging_GetWarmingProgressCount", None)
        progress = int(progressEntry()) if progressEntry is not None else None
        lastProgress = getattr(self, "_warmingIdleLastProgress", None)
        if (last == states and lastProgress == progress
                and not model.AnyWarming(states)):
            self._warmingIdleStallTicks = (
                getattr(self, "_warmingIdleStallTicks", 0) + 1)
            if self._warmingIdleStallTicks >= _WARMING_STALL_TICKS:
                self._SleepWarmingDriver()
                self._NotifyStripTick(False, states)
                return
        else:
            self._warmingIdleStallTicks = 0
        self._warmingIdleLastStates = states
        self._warmingIdleLastProgress = progress
        try:
            self._Imaging().OnIdle()
        except AttributeError:
            self._SleepWarmingDriver()
            self._NotifyStripTick(False)
            return
        self._NotifyStripTick(True, states)

    def _WarmingDriverTicking(self):
        # Whether the recurring driver timer is armed right now. While
        # it ticks, frame changes skip their synchronous idle sweep
        # below: the tick sweeps the same budgeted band within 120 ms,
        # so a second sweep on the frame would serialize its sampling
        # into the scrub for jobs already about to enqueue. Bare
        # containers (no timer attribute at all) answer False --
        # without a driver the synchronous sweep is the whole story.
        try:
            timer = getattr(self, "_warmingIdleTimer", None)
            return timer is not None and bool(timer.isActive())
        except Exception:
            return False

    def _IsPlaying(self):
        api = getattr(self, "_api", None)
        return bool(getattr(getattr(api, "dataModel", None),
                            "playing", False))

    def _IsNavigating(self):
        # Warming samples inputs on the owner thread before worker
        # evaluation, and the idle fill may evaluate one whole pose there.
        # A timer tick must yield to viewport navigation.
        api = getattr(self, "_api", None)
        controller = getattr(api, "_UsdviewApi__appController", None)
        view = getattr(controller, "_stageView", None)
        return bool(getattr(view, "_dragActive", False))

    def _CheckOnionPlayback(self):
        onionSkin = getattr(self, "_onionSkin", None)
        playing = self._IsPlaying()
        if (onionSkin is not None and onionSkin.enabled and
                playing != getattr(self, "_onionSkinPlaying", False)):
            self._ApplyOnionSkin()
        timer = getattr(self, "_onionPlaybackTimer", None)
        if timer is not None and not playing:
            timer.stop()

    def _WatchOnionPlayback(self):
        onionSkin = getattr(self, "_onionSkin", None)
        if self._active or onionSkin is None or not onionSkin.enabled:
            return
        self._CheckOnionPlayback()
        if not self._IsPlaying():
            return
        try:
            from pxr.Usdviewq.qt import QtCore
            timer = getattr(self, "_onionPlaybackTimer", None)
            if timer is None:
                timer = QtCore.QTimer()
                timer.timeout.connect(self._CheckOnionPlayback)
                self._onionPlaybackTimer = timer
            if not timer.isActive():
                timer.start(_FRAME_DEMAND_TICK_MS)
        except Exception:
            pass

    def _OnFrameChanged(self, frame):
        # The SIGNAL's frame, never dataModel.currentFrame -- see
        # _FrameValue: the property can lag the frame being edited.
        self._WatchOnionPlayback()
        if not self._active and getattr(self, "_adoptPending", False):
            self._AdoptNativeActivation()
        if not (self._active and self._lib):
            return
        imaging = self._Imaging()
        imaging.SetTime(self._FrameValue(frame))
        if getattr(self, "_previewWarmingPaused", False):
            return
        # Warming, from the frame loop: an edit since the last tick commits
        # (neighbors plus sweep re-center on the playhead), a played frame
        # hands over the frames about to be played, and otherwise the
        # tick is an idle sweep -- unless the recurring driver is already
        # ticking, in which case the frame yields to it instead of
        # serializing a second budgeted sweep into the scrub. Commits
        # never yield: they re-center warming on the playhead the artist
        # just chose. Optional in an older library; a drag release with
        # no following frame change normally warms on the notice flush
        # already, and this tick is its fallback without Qt.
        try:
            if self._warmingCommitPending:
                self._warmingCommitPending = False
                imaging.OnEditCommitted()
            elif self._IsPlaying():
                imaging.OnPlaybackAdvanced()
            elif not self._WarmingDriverTicking():
                imaging.OnIdle()
        except AttributeError:
            pass
        # The recurring driver continues at the held playhead from here:
        # it re-ticks OnIdle while unwarm frames remain and sleeps once
        # the range reads cached. Without Qt (or an older library) this
        # is a no-op and the synchronous tick above is the whole story.
        self._WakeWarmingDriver()


Tf.Type.Define(RigExecUsdviewContainer)
