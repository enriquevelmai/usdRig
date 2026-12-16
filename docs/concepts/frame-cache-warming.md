---
title: What warming does
summary: The per-frame cache in one page: what warms, what you see, what it costs, and the switches.
order: 25
---

Scrubbing and playback read cached frames; the frame under your cursor
always evaluates live. That sentence is the whole contract. Warming is the
background work that keeps the cache full around the playhead, so a scrub
back over a range you already visited is instant instead of a
re-evaluation.

## What you see

- **First scrub over a cold range** computes each frame live, exactly as
  today, and keeps the poses it computed.
- **Scrub back** over a warmed range serves frames from the cache with no
  re-evaluation.
- **Drag a control** and the frame under the cursor evaluates live on every
  tick, as today; warming never serves a neighboring frame's pose in place
  of the requested one, and it never makes a drag laggier. When you release
  (edit-commit), the neighbors re-warm in the background.
- **Edit a mover parameter** and the strip shows affected frames as dirty
  while the edit is in progress. Once the edit settles, warming samples
  the changed inputs and refills those frames automatically.
- **During playback** warming runs ahead of the playhead: with every frame
  played, usdview hands the workers the next missing frames they can have
  ready in time. The sweep of the rest of the range pauses, and its jobs the
  playhead already passed are dropped. The first pass over a range plays from
  the cache after its first frames, when the workers keep up with it.

The usdview integration paces playback with a Qt timer rather than sleeping on
the UI thread. This leaves time for each requested frame to paint while keeping
the stage's playback rate and frame step. Deactivation restores usdview's timer.

## What warming never does

- **Never shows the wrong frame.** A cached pose is bit-identical to a live
  evaluation of the same inputs, or it is not served at all — an unevaluated
  result is recoverable, a plausible wrong one is not. A new edit cancels
  in-flight warming for that rig, and stale results are dropped, never
  published.
- **Background workers run frozen programs.** Every operation, including
  affine frame providers and external movers, warms from captured inputs on
  the workers; no worker opens or evaluates a stage. A rig whose inputs
  cannot all be frozen still caches each frame you visit, and once the
  workers drain the idle tick fills at most one missing frame of the
  requested range through the same compiled graph on the owning thread.
  That fill pauses during edits, drags and playback, and does not change
  the displayed frame.
- **Never serves the playhead from the pool.** A miss at the requested frame
  evaluates live on the calling thread and is never slower than with the
  cache off.

## What it costs

- **Memory, bounded per rig:** 1280 MiB by default, with least-recently-used
  eviction past the cap. The cap counts each frame's pose and the samples that
  are its own, and once each table of constants the frames share. An edit
  starts a new table, which goes with the last frame sampled under it, so a
  long session of edits stays under the cap too.
  A range longer than the cap holds warms the frames nearest the playhead
  and no farther; `RIGEXEC_FRAME_CACHE_MB` moves the cap.
- **CPU:** background workers at below-normal priority: two, or four on a
  machine with 16 or more hardware threads. They run hot while the UI is idle
  and during a first pass of playback, and yield while the UI is busy.
- **Memory, per worker:** each worker that has run a job for a rig keeps its
  own copy of the rig's evaluated state, outside the cache's cap: about 1 GB
  on the heaviest character measured.
- **One short burst per edit:** sampling the ±8 neighborhood's inputs at
  enqueue costs about 1.2 ms on the heaviest measured rig, then the pool
  drains it in about 25 ms.

## Viewport evaluation

usdview evaluates the compiled operation graph and can sample detached inputs
for background workers to fill the animation range. Every job executes frozen
state without querying the stage. Source edits invalidate incompatible entries
and discard saved static samples, including edits that retain the same program
and bindings. Visited-frame caching uses the same published pose values.

A rig that cannot compile or provide a complete frozen input vector reports the
reason. It does not select a different evaluator.

## Switches

| variable | default | what it does |
|---|---|---|
| `RIGEXEC_FRAME_CACHE` | `on` | `on`, `off`, or `warm-off` (serve cached frames, but fill nothing in the background). `off` restores exact current behavior — the rollback is one variable. |
| `RIGEXEC_ENABLE_PARALLEL_EVAL=0` | unset | Cache reads are still served; background fill is disabled. |
| `RIGEXEC_FRAME_CACHE_MB` | `1280` | The memory bound of each rig's cache, in MiB. Raise it when a shot's range is longer than the frames the cache holds: frames past the bound are evaluated every time they play. |
| `RIGEXEC_FRAME_CACHE_VERIFY=1` | off | Shadow mode: every cache hit is also live-evaluated and compared, and mismatches are reported as diagnostics. For debugging, not for production. |

Each rig reads `RIGEXEC_FRAME_CACHE` and `RIGEXEC_FRAME_CACHE_VERIFY` when it
activates. To apply a change to rigs that are already active, call
`RigExecImagingRegistry::RefreshFrameCacheSettings()`. `RIGEXEC_FRAME_CACHE_MB`
is read when a rig activates and stands until it deactivates.

## Limits worth knowing

- **Incomplete frozen inputs** prevent worker-thread warming; the host can
  still evaluate a valid rig on its owning thread. An owning-thread
  fill that fails is retried only after a stage edit, a new range request or
  a cache clear. Compilation failures remain invalid poses with diagnostics.
- **`.rigexec` playback sessions** are unchanged and never consult the
  frame cache.
- The cache is **in memory only** — there is no on-disk persistence, so
  restarting the session starts cold.

## Warming ahead of playback

A host calls `OnPlaybackAdvanced` after `SetTime` for each frame it plays. For
each rig the call keeps at most two jobs per worker in flight, and samples
their inputs for half the idle sweep's time (4 ms). It leaves alone the frames nearest the
playhead: a job started for one of them would still run when it is played, and
the frame would be evaluated twice. That lead is two frames per worker, and
grows by one for each frame a job is late by, so a rig the workers take long to
evaluate gets its frames farther ahead. It starts again when the playhead jumps
back. A frame that is not ready evaluates live, as without warming.

## Implementation

See [architecture](../specs/spec.md), `libs/rigExec/internal/frameCache.cpp`, and
`libs/rigExecPlayback/backgroundScheduler.cpp` for cache ownership and scheduling.
The owning thread samples a job's inputs before dispatch; the job runs on a
worker-owned arena and publishes only while its generation and time fence are
current. Value edits retire the affected times, structural edits retire every
time, and stage replacement or deactivation cancels the rig's outstanding
work.

## Verification

`bin/test/run_testusdview_framecache.bat` (or `.sh`) opens the animated arm in
usdview, waits for automatic range warming, and replays the range in both
directions. Pass another animated stage as its first argument. The native
`testRigExecImagingFrameCacheDefault` suite checks default-mode cache hits,
zero evaluator pulls on warmed frames, edit invalidation, and mode overrides.
`bin/test/run_testusdview_wrinkle_framecache.bat` (or `.sh`) checks Wrinkle
parameter edits, immediate dirty display, automatic rebuilding, and cached
geometry against a fresh evaluation in usdview.
