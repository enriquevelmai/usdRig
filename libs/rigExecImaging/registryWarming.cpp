// RigExec imaging warming: the background-warming triggers and their
// budgets. OnEditCommitted and OnIdle resolve each session's standing burst
// route, build the sweep (retired frames prepended ahead of the cursor
// sweep) and enqueue through the scheduler with the sampling stop;
// OnPlaybackAdvanced hands over the frames a playing playhead is about to
// reach; OnIdle serves frames on demand first and falls back to one
// live-evaluator fill once the workers have drained. The rewarm queue, the
// per-frame fallback, the cursor sweep and the skip/budget accessors live
// here.
#include "registry.h"

#include "rigExecPlayback/backgroundScheduler.h"
#include "rigExec/api/frameCache.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/api/profiler.h"

#include "pxr/usd/usd/timeCode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace rigExec {

namespace {

// The nearest-frame-first sweep around \p playhead: closest-first, skipping
// the neighbor band the commit trigger already covers (+-1..N) and the
// playhead itself. 64 frames: one full commit burst (16 neighbors + 64
// sweep) fits the default per-rig in-flight cap with room to spare.
std::vector<UsdTimeCode>
_SweepTimes(UsdTimeCode playhead)
{
    std::vector<UsdTimeCode> times;
    if (playhead.IsDefault() || !std::isfinite(playhead.GetValue())) {
        return times;
    }
    const double center = playhead.GetValue();
    for (int i = kRigExecFrameCacheDefaultNeighborRadius + 1;
         i <= kRigExecFrameCacheDefaultNeighborRadius + 32; ++i) {
        times.push_back(UsdTimeCode(center - double(i)));
        times.push_back(UsdTimeCode(center + double(i)));
    }
    return times;
}

} // namespace

bool
RigExecImagingRegistry::GetWarmBurstUsable(const SdfPath &rig)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const RigSession &session : _sessions) {
        if (session.rigPath == rig) {
            return session.standingBurst.usable;
        }
    }
    return false;
}

void
RigExecImagingRegistry::SetWarmBurstPrepSliceMs(double ms)
{
    std::lock_guard<std::mutex> lock(_mutex);
    _warmBurstPrepSliceMs = ms;
    // A new slice re-times every verdict: an overrun latched under the
    // old slice unlatches (the next trigger retries the build), while a
    // usable burst stands -- the slice guards rebuild cost, not standing
    // bursts -- and a shape decline, which no slice forgives, stays.
    for (RigSession &session : _sessions) {
        session.burstOverrun = false;
    }
}

double
RigExecImagingRegistry::GetWarmBurstPrepSliceMs()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _warmBurstPrepSliceMs;
}

RigExecWarmSkipReason
RigExecImagingRegistry::GetLastWarmSkipReason(const SdfPath &rig)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const RigSession &session : _sessions) {
        if (session.rigPath == rig) {
            return session.lastWarmSkip;
        }
    }
    return RigExecWarmSkipReason::None;
}

std::string
RigExecImagingRegistry::GetLastWarmSkipDetail(const SdfPath &rig)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const RigSession &session : _sessions) {
        if (session.rigPath == rig) {
            return session.lastWarmSkipDetail;
        }
    }
    return std::string();
}

void
RigExecImagingRegistry::SetWarmSamplingBudget(size_t maxFactoryInvocations,
                                              double maxMs)
{
    std::lock_guard<std::mutex> lock(_mutex);
    _warmSamplingMaxInvocations = maxFactoryInvocations;
    _warmSamplingMaxMs = maxMs;
}

size_t
RigExecImagingRegistry::GetWarmSamplingMaxInvocations()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _warmSamplingMaxInvocations;
}

double
RigExecImagingRegistry::GetWarmSamplingMaxMs()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _warmSamplingMaxMs;
}

bool
RigExecImagingRegistry::AdmitWarmRoute(const RigExecWarmRouteDescriptor &route,
                                       std::string *reason) const
{
    std::unique_lock<std::mutex> lock(_mutex);
    return _AdmitWarmRouteLocked(route, reason, lock);
}

bool
RigExecImagingRegistry::_AdmitWarmRouteLocked(
    const RigExecWarmRouteDescriptor &route, std::string *reason,
    std::unique_lock<std::mutex> &lock) const
{
    const auto refuse = [reason](const std::string &why) {
        if (reason) {
            *reason = why;
        }
        return false;
    };
    const auto accept = [reason](const std::string &why) {
        if (reason) {
            *reason = why;
        }
        return true;
    };
    switch (route.route) {
    case RigExecWarmRoute::Committed:
        return accept("the frame has its destination: the committed cache "
                      "and its index");
    case RigExecWarmRoute::PendingPreview:
        // A preview authors nothing, so the pose this frame would carry
        // has no committed consumer to read it: the work is refused here
        // rather than run and thrown away.
        return refuse("the frame's value is still a pending preview: no "
                      "committed consumer can reach it");
    case RigExecWarmRoute::CommittedSpeculative:
        break;
    }
    // Speculative work is built before its destination exists. It is worth
    // building only when a later edit cannot change it.
    if (route.previewSession &&
        route.previewSession != _previewIdentity.session) {
        return refuse("the request was captured under preview session " +
                      std::to_string(route.previewSession) +
                      ", which has retired");
    }
    if (_previewEdits.empty()) {
        return accept("no edit is declared against this candidate, so nothing "
                      "pending can change it");
    }
    // The provenance this request is admitted under: the proofs below
    // release _mutex for their stage reads, and a retirement or a
    // re-declaration can land in that window.
    const uint64_t admittedSession = _previewIdentity.session;
    const uint64_t admittedDeclaration = _previewDeclaration;
    // Each proof releases _mutex for its stage reads, and a notice in that
    // window can clear the description, so the declared paths are copied
    // before the proofs run.
    std::vector<SdfPath> declaredPaths;
    declaredPaths.reserve(_previewEdits.size());
    for (const PreviewEdit &edit : _previewEdits) {
        declaredPaths.push_back(edit.attributePath);
    }
    for (const SdfPath &editPath : declaredPaths) {
        std::string why;
        if (!_PreviewValueIsIndependentLocked(editPath, route.time,
                                              reason ? &why : nullptr, lock)) {
            if (reason) {
                *reason = "the candidate time is not provably independent of "
                          "the declared edit " +
                          editPath.GetAsString() + ": " + why;
            }
            return false;
        }
    }
    if (_previewIdentity.session != admittedSession) {
        return refuse("the edit description retired while the candidate frame "
                      "was being proved; the request is stale");
    }
    if (_previewDeclaration != admittedDeclaration) {
        return refuse("the edit description was re-declared while the "
                      "candidate frame was being proved; the request is "
                      "stale");
    }
    return accept("every declared edit is provably independent of this "
                  "candidate time");
}

std::vector<double>
RigExecImagingRegistry::_WarmWindow(const RigSession &session,
                                    UsdTimeCode playhead) const
{
    const double center = playhead.GetValue();
    std::vector<std::pair<double, double>> scored;
    scored.reserve(session.warmRange.size());
    for (const double time : session.warmRange) {
        scored.emplace_back(std::abs(time - center), time);
    }
    // Closest first; ties prefer the future (playback warms ahead).
    std::sort(scored.begin(), scored.end(),
              [](const std::pair<double, double> &a,
                 const std::pair<double, double> &b) {
                  if (a.first != b.first) {
                      return a.first < b.first;
                  }
                  return a.second > b.second;
              });
    // A range longer than the cache holds is warmed only as far as fits:
    // a frame warmed past that would evict one nearer the playhead.
    const RigExecFrameCacheStats held = session.bridge->GetFrameCacheStats();
    const size_t own = held.bytes - std::min(held.bytes, held.sharedBytes);
    if (held.entryCount > 0 && own >= held.entryCount) {
        // The frames held and those the free room takes at what a frame adds;
        // where tables only older frames share fill the cap, which eviction
        // frees with them, the frames it holds at their average.
        const size_t cap = session.bridge->GetFrameCache()->GetByteCap();
        const size_t room = cap - std::min(cap, held.bytes);
        const size_t fit =
            std::max(held.entryCount + room / (own / held.entryCount),
                     cap / (held.bytes / held.entryCount));
        scored.resize(std::min(scored.size(), fit));
    }
    std::vector<double> times;
    times.reserve(scored.size());
    for (const std::pair<double, double> &entry : scored) {
        times.push_back(entry.second);
    }
    return times;
}

std::vector<UsdTimeCode>
RigExecImagingRegistry::_CursorSweepTimes(const RigSession &session,
                                          UsdTimeCode playhead)
{
    if (!session.warmRangeActive || !session.bridge || !_scheduler ||
        !_warmIndex) {
        return _SweepTimes(playhead);
    }
    const RigExecFrameGeneration generation =
        _scheduler->CurrentGeneration(session.rigPath);
    const uint64_t compiledRig =
        RigExecFrameCacheCompiledRigSignature(session.bridge->GetEvaluator());
    std::vector<UsdTimeCode> times;
    for (const double time : _WarmWindow(session, playhead)) {
        // The playhead is never queued, however it arises (the scheduler
        // enforces this too; skipping here keeps the vector honest).
        if (time == playhead.GetValue() ||
            !_warmIndex->IsCursorVisitable(session.rigPath, time, generation,
                                           compiledRig)) {
            continue;
        }
        times.emplace_back(time);
    }
    return times;
}

std::vector<UsdTimeCode>
RigExecImagingRegistry::_PlaybackTimes(RigSession *session,
                                       UsdTimeCode playhead) const
{
    std::vector<UsdTimeCode> times;
    if (!session->warmRangeActive || !session->bridge || !_scheduler ||
        !_warmIndex) {
        return times;
    }
    // A running job and the next one for every worker. While the pool keeps
    // up with playback a job is done within as many frames as there are
    // workers, so a lead of as many frames as jobs leaves room for a slow one.
    constexpr size_t kJobsPerWorker = 2;
    const size_t jobs = kJobsPerWorker * size_t(_scheduler->GetWorkerCount());
    if (session->playbackLead == 0 || playhead < session->playbackPlayhead) {
        session->playbackLead = jobs;
        session->playbackFirst = std::numeric_limits<double>::infinity();
    }
    session->playbackPlayhead = playhead;
    // A frame nearer than the lead could still be warming when the playhead
    // gets there, which evaluates it a second time. Every frame a job handed
    // over here is late by says the pool needs one more; one behind the first
    // of them is an edit's or an idle sweep's.
    const std::vector<UsdTimeCode> inFlight =
        _scheduler->InFlightTimes(session->rigPath);
    const auto handedOver = std::lower_bound(
        inFlight.begin(), inFlight.end(), UsdTimeCode(session->playbackFirst));
    if (handedOver != inFlight.end() && *handedOver <= playhead) {
        ++session->playbackLead;
    }
    if (inFlight.size() >= jobs) {
        return times;
    }
    std::vector<double> ahead;
    for (const double time : _WarmWindow(*session, playhead)) {
        if (time > playhead.GetValue()) {
            ahead.push_back(time);
        }
    }
    if (ahead.size() <= session->playbackLead) {
        return times;
    }
    ahead.erase(ahead.begin(),
                ahead.begin() + std::ptrdiff_t(session->playbackLead));
    const std::vector<RigExecWarmFrameState> states = _warmIndex->States(
        session->rigPath, ahead,
        _scheduler->CurrentGeneration(session->rigPath),
        RigExecFrameCacheCompiledRigSignature(session->bridge->GetEvaluator()));
    const size_t room = jobs - inFlight.size();
    for (size_t i = 0; i < ahead.size() && times.size() < room; ++i) {
        if (states[i] != RigExecWarmFrameState::Cached &&
            states[i] != RigExecWarmFrameState::Warming &&
            !_warmIndex->IsUnwarmable(session->rigPath, ahead[i])) {
            times.emplace_back(ahead[i]);
        }
    }
    if (!times.empty()) {
        session->playbackFirst =
            std::min(session->playbackFirst, times.front().GetValue());
    }
    return times;
}

bool
RigExecImagingRegistry::_BeginWarmTrigger(_WarmTrigger *trigger)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (_sessions.empty() || !_scheduler) {
        return false;
    }
    trigger->scheduler = _scheduler;
    for (const RigSession &session : _sessions) {
        if (!session.playback) {
            trigger->rigs.push_back(session.rigPath);
        }
    }
    trigger->playhead = _lastTime;
    return !trigger->rigs.empty() && trigger->playhead.IsNumeric() &&
           std::isfinite(trigger->playhead.GetValue());
}

size_t
RigExecImagingRegistry::OnEditCommitted(RigExecFrozenStepRunner runner)
{
    // Snapshot the rigs and the playhead under a short lock; the triggers
    // below sample outside it (their factories re-resolve each session, so
    // a Deactivate mid-trigger only skips frames, never dangles).
    _WarmTrigger trigger;
    if (!_BeginWarmTrigger(&trigger)) {
        return 0;
    }
    RigExecBackgroundScheduler *const scheduler = trigger.scheduler.get();
    const UsdTimeCode playhead = trigger.playhead;
    // The runner passes through unresolved: BuildWarmWork reads
    // production-ness off the null before resolving it to the production
    // runner itself.
    size_t enqueued = 0;
    for (const SdfPath &rig : trigger.rigs) {
        const RigExecFrameGeneration generation =
            scheduler->CurrentGeneration(rig);
        // The session's standing burst: rebuilt when its pins moved,
        // served across ticks while current. Usable takes the cached
        // route; overrun takes the plain per-frame route (null burst),
        // since frames can still sample; shape-declined takes no
        // factory -- no frame could sample. The pointer names session
        // storage, captured for synchronous same-thread use inside the
        // trigger only (no session can activate or deactivate under it).
        RigExecBurstSampleCache *burst = nullptr;
        bool useCachedRoute = false;
        bool allowPlainRoute = false;
        std::vector<UsdTimeCode> sweepTimes;
        RigExecWarmSamplingBudget budget;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            for (RigSession &session : _sessions) {
                if (session.rigPath == rig && !session.playback &&
                    session.bridge) {
                    burst = _PrepareWarmBurst(&session);
                    useCachedRoute = burst && burst->usable;
                    allowPlainRoute =
                        burst && !burst->usable &&
                        (session.burstOverrun || session.burstUpstreamVaries ||
                         (session.burstDeclined && session.upstream));
                    sweepTimes = _CursorSweepTimes(session, playhead);
                    // Retired frames re-warm FIRST: the
                    // affected-time set replaces the fixed sweep for the
                    // edit, so a release re-warms what it retired before
                    // the cursor wanders on.
                    _PrependPendingRewarm(&session, playhead, &sweepTimes);
                    budget.maxFactoryInvocations = _warmSamplingMaxInvocations;
                    budget.maxMs = _warmSamplingMaxMs;
                    // Stamped after prep: the stop bounds factory sampling,
                    // not the burst prep above (frozen refresh + rebuild),
                    // which runs outside the factory budget under its own
                    // slice. Measured from the tick's start, a prep slower
                    // than the stop would trip it before the first sample on
                    // every tick, and the rig would never warm.
                    budget.startUs = RigExecProfiler::NowUs();
                    break;
                }
            }
        }
        RigExecWarmJobFactory factory;
        if (useCachedRoute || allowPlainRoute) {
            RigExecBurstSampleCache *route = useCachedRoute ? burst : nullptr;
            factory = [this, rig, generation, runner, route](UsdTimeCode time) {
                return BuildWarmWork(rig, time, generation, runner, route);
            };
        }
        enqueued += scheduler->OnEditCommitted(
            rig, playhead, generation, std::move(sweepTimes),
            std::move(factory), kRigExecFrameCacheDefaultNeighborRadius,
            budget);
    }
    return enqueued;
}

bool
RigExecImagingRegistry::_WarmOneFallbackFrame(RigSession *session,
                                              UsdTimeCode playhead)
{
    if (!session || !session->warmRangeActive || session->warmRange.empty() ||
        !session->bridge || session->playback || !_warmIndex || !_scheduler ||
        !session->bridge->GetInteractiveOverrides().empty()) {
        return false;
    }
    // The live evaluator holds this time's upstream values, not the
    // candidate's: a varying source warms through jobs only.
    if (session->upstream && session->upstream->AnyVaries()) {
        return false;
    }
    const uint64_t serial =
        session->bridge->GetEvaluator().GetStageEditSerial();
    if (session->fallbackSerial != serial) {
        session->fallbackSerial = serial;
        session->fallbackDeclined.clear();
    }
    const auto states = _warmIndex->States(
        session->rigPath, session->warmRange,
        _scheduler->CurrentGeneration(session->rigPath),
        RigExecFrameCacheCompiledRigSignature(session->bridge->GetEvaluator()));
    std::vector<double> window = _WarmWindow(*session, playhead);
    std::sort(window.begin(), window.end());
    double nearest = std::numeric_limits<double>::infinity();
    double candidate = 0.0;
    bool found = false;
    for (size_t i = 0; i < session->warmRange.size(); ++i) {
        const double time = session->warmRange[i];
        if (!std::binary_search(window.begin(), window.end(), time)) {
            continue;
        }
        if (_warmIndex->HasRequestPublished(
                session->rigPath, time,
                _scheduler->CurrentGeneration(session->rigPath),
                RigExecFrameCacheCompiledRigSignature(
                    session->bridge->GetEvaluator())))
            continue;
        if (states[i] == RigExecWarmFrameState::Cached ||
            states[i] == RigExecWarmFrameState::Warming ||
            session->fallbackDeclined.count(time)) {
            continue;
        }
        const double distance = std::abs(time - playhead.GetValue());
        if (!found || distance < nearest) {
            candidate = time;
            nearest = distance;
            found = true;
        }
    }
    if (!found) {
        return false;
    }
    ++session->fallbackAttempts;
    ++session->evaluationCount;
    const uint64_t token = _warmIndex->RequestToken(session->rigPath);
    if (!session->bridge->WarmFrameOnCallingThread(UsdTimeCode(candidate))) {
        session->fallbackDeclined.insert(candidate);
    } else {
        RigExecFrameCacheKey key;
        const auto generation = _scheduler->CurrentGeneration(session->rigPath);
        const uint64_t compiledRig = RigExecFrameCacheCompiledRigSignature(
            session->bridge->GetEvaluator());
        if (_warmIndex->FindCachedKey(session->rigPath, candidate, generation,
                                      compiledRig, &key))
            _warmIndex->NoteRequestPublished(session->rigPath, candidate, key,
                                             generation, token);
    }
    return true;
}

size_t
RigExecImagingRegistry::_EnqueueSweeps(const _WarmTrigger &trigger,
                                       const RigExecFrozenStepRunner &runner,
                                       bool playing)
{
    RigExecBackgroundScheduler *const scheduler = trigger.scheduler.get();
    const UsdTimeCode playhead = trigger.playhead;
    // The runner passes through unresolved: BuildWarmWork reads
    // production-ness off the null before resolving it to the production
    // runner itself.
    size_t enqueued = 0;
    for (const SdfPath &rig : trigger.rigs) {
        const RigExecFrameGeneration generation =
            scheduler->CurrentGeneration(rig);
        // The standing burst, as in OnEditCommitted: cached route when
        // usable, plain per-frame route on overrun, no factory on a
        // shape decline.
        RigExecBurstSampleCache *burst = nullptr;
        bool useCachedRoute = false;
        bool allowPlainRoute = false;
        std::vector<UsdTimeCode> sweepTimes;
        RigExecWarmSamplingBudget budget;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            for (RigSession &session : _sessions) {
                if (session.rigPath == rig && !session.playback &&
                    session.bridge) {
                    if (playing) {
                        sweepTimes = _PlaybackTimes(&session, playhead);
                        if (sweepTimes.empty()) {
                            break;
                        }
                    }
                    burst = _PrepareWarmBurst(&session);
                    useCachedRoute = burst && burst->usable;
                    allowPlainRoute =
                        burst && !burst->usable &&
                        (session.burstOverrun || session.burstUpstreamVaries ||
                         (session.burstDeclined && session.upstream));
                    if (!playing) {
                        session.playbackLead = 0;
                        sweepTimes = _CursorSweepTimes(session, playhead);
                        // Retired frames first here too: without-Qt the idle
                        // tick is the only recurring driver.
                        _PrependPendingRewarm(&session, playhead, &sweepTimes);
                    }
                    budget.maxFactoryInvocations = _warmSamplingMaxInvocations;
                    // A played frame has its own drawing to do as well.
                    budget.maxMs = _warmSamplingMaxMs * (playing ? 0.5 : 1.0);
                    // Stamped after prep: the stop bounds factory sampling,
                    // not the burst prep above (frozen refresh + rebuild),
                    // which runs outside the factory budget under its own
                    // slice. Measured from the tick's start, a prep slower
                    // than the stop would trip it before the first sample on
                    // every tick, and the rig would never warm.
                    budget.startUs = RigExecProfiler::NowUs();
                    break;
                }
            }
        }
        RigExecWarmJobFactory factory;
        if (useCachedRoute || allowPlainRoute) {
            RigExecBurstSampleCache *route = useCachedRoute ? burst : nullptr;
            factory = [this, rig, generation, runner, route](UsdTimeCode time) {
                return BuildWarmWork(rig, time, generation, runner, route);
            };
        }
        enqueued +=
            scheduler->OnIdle(rig, playhead, generation, std::move(sweepTimes),
                              std::move(factory), budget);
    }
    return enqueued;
}

size_t
RigExecImagingRegistry::OnIdle(RigExecFrozenStepRunner runner)
{
    // Frames on demand first: cached frames become entries, the rest join
    // the rewarm lane the sweep below enqueues before anything else.
    ServiceFrameDemand(8, /* allowFallback = */ true);
    _WarmTrigger trigger;
    if (!_BeginWarmTrigger(&trigger)) {
        return 0;
    }
    const size_t enqueued =
        _EnqueueSweeps(trigger, runner, /* playing = */ false);
    // Workers remain the preferred route. If they made no progress and
    // have drained, fill one outstanding frame through the live evaluator.
    // This covers dynamic rigs and operations whose inputs cannot freeze,
    // without maintaining another operation allowlist. Never run during a
    // preview, when warming is disabled, or for an injected test runner.
    const auto background = trigger.scheduler->Stats();
    if (!runner && enqueued == 0 && background.queuedDepth == 0 &&
        background.running == 0 && RigExecParallelEvaluationEnabled()) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (!_previewActive && _warmSamplingMaxInvocations > 0 &&
            _warmSamplingMaxMs > 0.0) {
            for (RigSession &session : _sessions) {
                // The bridge's stored switch, not the environment.
                if (!session.bridge ||
                    !RigExecBackgroundWarmingEnabled(
                        session.bridge->GetFrameCacheMode(), true)) {
                    continue;
                }
                if (_WarmOneFallbackFrame(&session, trigger.playhead)) {
                    break;
                }
            }
        }
    }
    return enqueued;
}

size_t
RigExecImagingRegistry::OnPlaybackAdvanced(RigExecFrozenStepRunner runner)
{
    _WarmTrigger trigger;
    if (!RigExecBackgroundWarmingEnabled() || !_BeginWarmTrigger(&trigger)) {
        return 0;
    }
    return _EnqueueSweeps(trigger, runner, /* playing = */ true);
}

size_t
RigExecImagingRegistry::GetWarmingProgressCount()
{
    std::lock_guard<std::mutex> lock(_mutex);
    size_t progress = _scheduler ? _scheduler->Stats().factoryInvocations : 0;
    for (const RigSession &session : _sessions) {
        progress += session.fallbackAttempts;
    }
    return progress;
}

void
RigExecImagingRegistry::_NotePendingRewarm(RigSession &session,
                                           const std::vector<double> &times)
{
    // De-duplicated against the standing list; capped past which the
    // overflow is dropped (dirtied frames stay visitable, so the cursor
    // sweep covers them when a range is set, and every frame still
    // evaluates live on visit when none is).
    static constexpr size_t kPendingRewarmCap = 4096;
    for (const double time : times) {
        if (!std::isfinite(time)) {
            continue;
        }
        if (session.pendingRewarm.size() >= kPendingRewarmCap) {
            break;
        }
        if (std::find(session.pendingRewarm.begin(),
                      session.pendingRewarm.end(),
                      time) == session.pendingRewarm.end()) {
            session.pendingRewarm.push_back(time);
        }
    }
}

void
RigExecImagingRegistry::_PrependPendingRewarm(
    RigSession *session, UsdTimeCode playhead,
    std::vector<UsdTimeCode> *sweepTimes)
{
    if (!session || !sweepTimes || session->pendingRewarm.empty() ||
        !session->bridge || !_scheduler || !_warmIndex) {
        return;
    }
    const double center = playhead.IsNumeric() ? playhead.GetValue() : 0.0;
    // One batched read, no sampling on the query path.
    const RigExecFrameGeneration generation =
        _scheduler->CurrentGeneration(session->rigPath);
    const uint64_t compiledRig =
        RigExecFrameCacheCompiledRigSignature(session->bridge->GetEvaluator());
    const std::vector<RigExecWarmFrameState> states = _warmIndex->States(
        session->rigPath, session->pendingRewarm, generation, compiledRig);
    std::vector<std::pair<double, double>> scored;
    std::vector<double> keep;
    for (size_t i = 0; i < session->pendingRewarm.size(); ++i) {
        const double time = session->pendingRewarm[i];
        const RigExecWarmFrameState state =
            i < states.size() ? states[i] : RigExecWarmFrameState::Uncached;
        if (state == RigExecWarmFrameState::Cached) {
            continue;
        }
        keep.push_back(time);
        if (state == RigExecWarmFrameState::Warming) {
            continue;
        }
        scored.emplace_back(std::abs(time - center), time);
    }
    session->pendingRewarm.swap(keep);
    std::sort(scored.begin(), scored.end(),
              [](const std::pair<double, double> &a,
                 const std::pair<double, double> &b) {
                  if (a.first != b.first) {
                      return a.first < b.first;
                  }
                  return a.second > b.second;
              });
    std::vector<UsdTimeCode> first;
    first.reserve(scored.size());
    for (const auto &entry : scored) {
        // The playhead is never queued, however it arises (the scheduler
        // enforces this too; skipping here keeps the vector honest).
        if (playhead.IsNumeric() && entry.second == center) {
            continue;
        }
        first.emplace_back(entry.second);
    }
    sweepTimes->insert(sweepTimes->begin(), first.begin(), first.end());
}

} // namespace rigExec
