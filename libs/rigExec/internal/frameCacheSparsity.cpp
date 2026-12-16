// RigExec sparse cross-frame reuse. See frameCacheSparsity.h.
#include "rigExec/internal/frameCacheSparsity.h"
#include "rigExec/internal/bakedOpValues.h"
#include "rigExec/internal/bakedProgramImpl.h"

#include "pxr/base/tf/getenv.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <tuple>
#include <utility>

namespace rigExec {

RigExecSparsityDecision
RigExecDecideSparsity(size_t arenaBytes, size_t poseBytes, size_t byteCap,
                      size_t minFrames)
{
    RigExecSparsityDecision decision;
    const size_t fullBytes = arenaBytes + poseBytes;
    if (fullBytes == 0 || byteCap == 0) {
        char memo[256];
        std::snprintf(memo, sizeof(memo),
                      "sparsity no-go: no measurement to decide from "
                      "(arena %zu, pose %zu, cap %zu).",
                      arenaBytes, poseBytes, byteCap);
        decision.memo = memo;
        return decision;
    }
    decision.fullFramesAtCap = byteCap / fullBytes;
    decision.go = decision.fullFramesAtCap >= minFrames && minFrames > 0;
    char memo[256];
    std::snprintf(memo, sizeof(memo),
                  "sparsity %s: full frame %zu B (arena %zu + pose %zu) "
                  "holds %zu at cap %zu, needs %zu.",
                  decision.go ? "GO" : "no-go", fullBytes, arenaBytes,
                  poseBytes, decision.fullFramesAtCap, byteCap, minFrames);
    decision.memo = memo;
    return decision;
}

RigExecSparsityDecision
RigExecStream0SparsityDecision()
{
    return RigExecDecideSparsity(kRigExecSparsityStream0BipedArenaBytes,
                                 kRigExecSparsityStream0BipedPoseBytes,
                                 kRigExecFrameCacheDefaultByteCap);
}

size_t
RigExecRetainedFrameState::RetainedBytes() const
{
    return RigExecRetainedSourcesBytes(*this);
}

RigExecRetainedCost
RigExecRetainedFrameState::RetainedCost() const
{
    RigExecRetainedCost cost(RetainedBytes());
    if (const RigExecFrozenStaticSamples *table = inputs.staticSamples.get()) {
        const size_t bytes =
            sizeof(*table) +
            table->samples.size() * sizeof(RigExecSampledInput) +
            table->level1.size() * sizeof(uint64_t) + table->digestible.size();
        cost.tables.push_back({{table, bytes}, &table->arrays});
    }
    if (const RigExecHeadLeafConstants *table =
            inputs.headLeafConstants.get()) {
        const size_t bytes =
            sizeof(*table) +
            table->keys.size() * (sizeof(SdfPath) + sizeof(VtValue) +
                                  sizeof(uint64_t) + 2 * sizeof(char));
        cost.tables.push_back({{table, bytes}, &table->arrays});
    }
    if (const RigExecFrameDigestOrder *order = inputs.digestOrder.get()) {
        cost.tables.push_back(
            {{order, RigExecFrameDigestOrderBytes(*order)}, nullptr});
    }
    if (const std::vector<int32_t> *entries = inputs.staticEntries.get()) {
        cost.tables.push_back(
            {{entries, sizeof(*entries) + entries->size() * sizeof(int32_t)},
             nullptr});
    }
    // Buffers the frames usually share with each other and not through a
    // table: the sparse layouts, the external inputs' arrays and the windowed
    // operations' packets, each of which rides the window of several frames.
    std::vector<RigExecSharedBytes> buffers;
    for (const auto *rows : {&inputs.layoutLeaves, &inputs.revisionLeaves}) {
        for (const std::vector<VtValue> &row : *rows) {
            for (const VtValue &value : row) {
                RigExecNoteSharedArray(value, &buffers);
            }
        }
    }
    for (const RigExecWindowRing &ring : inputs.windowRings) {
        for (const RigExecWindowPacketPtr &packet : ring) {
            if (packet) {
                buffers.push_back(
                    {packet.get(),
                     sizeof(*packet) +
                         packet->scalars.size() * sizeof(RigExecReal) +
                         packet->points.size() * sizeof(float)});
            }
        }
    }
    for (const RigExecSharedBytes &buffer : buffers) {
        cost.tables.push_back({buffer, nullptr});
    }
    return cost;
}

namespace {

size_t
_ArrayBytes(const VtValue &value)
{
    // Array payloads for the array types rig inputs actually hold;
    // anything else counts its shell. Scalars are small
    // and uniform beside the arrays that dominate the snapshot.
    if (value.IsHolding<VtVec3fArray>()) {
        return value.UncheckedGet<VtVec3fArray>().size() * sizeof(GfVec3f);
    }
    if (value.IsHolding<VtVec3dArray>()) {
        return value.UncheckedGet<VtVec3dArray>().size() * sizeof(GfVec3d);
    }
    if (value.IsHolding<VtVec2fArray>()) {
        return value.UncheckedGet<VtVec2fArray>().size() * sizeof(GfVec2f);
    }
    if (value.IsHolding<VtVec4fArray>()) {
        return value.UncheckedGet<VtVec4fArray>().size() * sizeof(GfVec4f);
    }
    if (value.IsHolding<VtFloatArray>()) {
        return value.UncheckedGet<VtFloatArray>().size() * sizeof(float);
    }
    if (value.IsHolding<VtDoubleArray>()) {
        return value.UncheckedGet<VtDoubleArray>().size() * sizeof(double);
    }
    if (value.IsHolding<VtIntArray>()) {
        return value.UncheckedGet<VtIntArray>().size() * sizeof(int);
    }
    if (value.IsHolding<VtBoolArray>()) {
        return value.UncheckedGet<VtBoolArray>().size() * sizeof(bool);
    }
    if (value.IsHolding<VtStringArray>()) {
        size_t total = 0;
        for (const std::string &s : value.UncheckedGet<VtStringArray>()) {
            total += s.size();
        }
        return total;
    }
    if (value.IsHolding<std::string>()) {
        return value.UncheckedGet<std::string>().size();
    }
    return sizeof(VtValue);
}

template <class Array>
bool
_NoteArray(const VtValue &value, std::vector<RigExecSharedBytes> *arrays)
{
    if (!value.IsHolding<Array>()) {
        return false;
    }
    const Array &array = value.UncheckedGet<Array>();
    if (!array.empty()) {
        arrays->push_back(
            {array.cdata(), array.size() * sizeof(typename Array::value_type)});
    }
    return true;
}

// Whether \p sample is the entry of \p inputs' static table it is marked as.
bool
_CopiesStaticEntry(const RigExecFrameInputs &inputs,
                   const RigExecSampledInput &sample)
{
    const RigExecFrozenStaticSamples *table = inputs.staticSamples.get();
    return table && sample.staticSample >= 0 &&
           size_t(sample.staticSample) < table->samples.size() &&
           table->samples[size_t(sample.staticSample)].path == sample.path;
}

// Every sample \p state was captured with, in the vector's order.
template <class Visit>
void
_ForEachRetainedSample(const RigExecRetainedFrameState &state, Visit &&visit)
{
    const RigExecFrameInputs &inputs = state.inputs;
    if (!state.sharesStatics) {
        for (const RigExecSampledInput &sample : inputs.values) {
            visit(sample);
        }
        return;
    }
    size_t own = 0;
    for (const int32_t entry : *inputs.staticEntries) {
        visit(entry >= 0 ? inputs.staticSamples->samples[size_t(entry)]
                         : inputs.values[own++]);
    }
}

} // namespace

void
RigExecNoteSharedArray(const VtValue &value,
                       std::vector<RigExecSharedBytes> *arrays)
{
    if (!value.IsArrayValued()) {
        return;
    }
    (void)(_NoteArray<VtVec3fArray>(value, arrays) ||
           _NoteArray<VtFloatArray>(value, arrays) ||
           _NoteArray<VtIntArray>(value, arrays) ||
           _NoteArray<VtVec3dArray>(value, arrays) ||
           _NoteArray<VtVec2fArray>(value, arrays) ||
           _NoteArray<VtVec4fArray>(value, arrays) ||
           _NoteArray<VtDoubleArray>(value, arrays) ||
           _NoteArray<VtBoolArray>(value, arrays) ||
           _NoteArray<VtStringArray>(value, arrays));
}

size_t
RigExecRetainedSourcesBytes(const RigExecRetainedFrameState &state)
{
    // The constant head leaves, the static samples (staticSamples), the
    // digest order and the list of the static entries are tables every frame
    // sampled under one program state shares, so no frame counts them: the
    // cache charges each once (RetainedCost).
    size_t total = sizeof(RigExecRetainedFrameState);
    for (const RigExecSampledInput &sampled : state.inputs.values) {
        // The frame's own part of a sample is its entry: a path's text is
        // kept once by Sdf, however many frames name it.
        total += sizeof(RigExecSampledInput);
        // A copy of a static table entry shares the table's payload.
        if (sampled.hasValue && !_CopiesStaticEntry(state.inputs, sampled)) {
            total += _ArrayBytes(sampled.value);
        }
    }
    for (const RigExecValueOverride &o : state.overrides) {
        total += o.prim.GetString().size() + o.computation.GetString().size() +
                 o.attribute.GetString().size() + _ArrayBytes(o.value);
    }
    // Upstream values as the samples: path bytes plus the payload, shared
    // buffers counted per frame (an over-count, on the cap's safe side).
    for (const RigExecUpstreamValue &value : state.inputs.upstream) {
        total += value.path.GetString().size() + _ArrayBytes(value.value);
    }
    // The leaves' and the rings' entries; their buffers are RetainedCost's.
    const auto rowBytes = [&total](const auto &rows) {
        for (const auto &row : rows) {
            total += sizeof(row) + row.size() * sizeof(row[0]);
        }
    };
    rowBytes(state.inputs.layoutLeaves);
    rowBytes(state.inputs.layoutSourcePaths);
    rowBytes(state.inputs.revisionLeaves);
    rowBytes(state.inputs.windowRings);
    const RigExecStageFrameSeeds &seeds = state.inputs.stageSeeds;
    for (const auto *frames : {&seeds.xformBase, &seeds.nativeBase,
                               &seeds.deltaBase, &seeds.intervening}) {
        total += frames->size() * sizeof(GfMatrix4d);
    }
    total += seeds.nativeOk.size() + seeds.deltaOk.size();
    return total;
}

bool
RigExecSameSourceValue(const VtValue &a, bool aHas, const VtValue &b, bool bHas)
{
    if (aHas != bHas) {
        return false;
    }
    if (!aHas) {
        return true;
    }
    return RigExecExactSourceValueEqual(a, b);
}

bool
RigExecSameUpstream(const std::vector<RigExecUpstreamValue> &a,
                    const std::vector<RigExecUpstreamValue> &b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].path != b[i].path || a[i].foldHash != b[i].foldHash ||
            !RigExecSameSourceValue(a[i].value, true, b[i].value, true)) {
            return false;
        }
    }
    return true;
}

std::vector<RigExecControlId>
RigExecChangedControls(
    const RigExecRetainedFrameState &cached,
    const RigExecFrameInputs &requested,
    const std::vector<RigExecValueOverride> &requestedOverrides)
{
    // First sample per path wins on both sides, matching FrameInputs::Find.
    std::map<SdfPath, const RigExecSampledInput *> before, after;
    _ForEachRetainedSample(cached, [&](const RigExecSampledInput &sampled) {
        before.emplace(sampled.path, &sampled);
    });
    for (const RigExecSampledInput &sampled : requested.values) {
        after.emplace(sampled.path, &sampled);
    }
    std::vector<RigExecControlId> changed;
    for (const auto &kv : before) {
        const auto found = after.find(kv.first);
        if (found == after.end()) {
            changed.push_back(RigExecControlIdForPath(kv.first));
        } else if (kv.second->valueBlocked != found->second->valueBlocked ||
                   !RigExecSameSourceValue(
                       kv.second->value, kv.second->hasValue,
                       found->second->value, found->second->hasValue)) {
            changed.push_back(RigExecControlIdForPath(kv.first));
        }
    }
    for (const auto &kv : after) {
        if (!before.count(kv.first)) {
            changed.push_back(RigExecControlIdForPath(kv.first));
        }
    }
    // Layout sources have their own row/key routes: a same-path resolved
    // ordinary sample must not shadow a raw layout read.
    const auto &oldRows = cached.inputs.layoutLeaves;
    const auto &newRows = requested.layoutLeaves;
    const auto &oldPaths = cached.inputs.layoutSourcePaths;
    const auto &newPaths = requested.layoutSourcePaths;
    const size_t rowCount = std::max(oldRows.size(), newRows.size());
    for (size_t row = 0; row < rowCount; ++row) {
        const size_t oldCount = row < oldRows.size() ? oldRows[row].size() : 0;
        const size_t newCount = row < newRows.size() ? newRows[row].size() : 0;
        const size_t oldPathCount =
            row < oldPaths.size() ? oldPaths[row].size() : 0;
        const size_t newPathCount =
            row < newPaths.size() ? newPaths[row].size() : 0;
        const size_t count = std::max(std::max(oldCount, newCount),
                                      std::max(oldPathCount, newPathCount));
        for (size_t key = 0; key < count; ++key) {
            const bool haveOld = key < oldCount && key < oldPathCount;
            const bool haveNew = key < newCount && key < newPathCount;
            const bool same = haveOld && haveNew &&
                              oldPaths[row][key] == newPaths[row][key] &&
                              RigExecExactSourceValueEqual(oldRows[row][key],
                                                           newRows[row][key]);
            if (!same) {
                if (key < oldPathCount)
                    changed.push_back(
                        RigExecControlIdForPath(oldPaths[row][key]));
                if (key < newPathCount)
                    changed.push_back(
                        RigExecControlIdForPath(newPaths[row][key]));
            }
        }
    }
    // The constant head leaves, by key: one shared table is no change.
    if (cached.inputs.headLeafConstants != requested.headLeafConstants) {
        const auto constantsOf = [](const RigExecFrameInputs &inputs) {
            std::map<SdfPath, const VtValue *> out;
            if (const RigExecHeadLeafConstants *table =
                    inputs.headLeafConstants.get()) {
                for (size_t j = 0; j < table->keys.size(); ++j) {
                    if (!table->varying[j]) {
                        out.emplace(table->keys[j], &table->values[j]);
                    }
                }
            }
            return out;
        };
        const std::map<SdfPath, const VtValue *> was =
            constantsOf(cached.inputs);
        const std::map<SdfPath, const VtValue *> is = constantsOf(requested);
        for (const auto &kv : was) {
            const auto found = is.find(kv.first);
            if (found == is.end() ||
                !RigExecSameSourceValue(*kv.second, !kv.second->IsEmpty(),
                                        *found->second,
                                        !found->second->IsEmpty())) {
                changed.push_back(RigExecControlIdForPath(kv.first));
            }
        }
        for (const auto &kv : is) {
            if (!was.count(kv.first)) {
                changed.push_back(RigExecControlIdForPath(kv.first));
            }
        }
    }

    // Overrides key by (prim, computation, attribute) last-wins, matching
    // the digest and the evaluator's replace rule.
    using _Key = std::tuple<std::string, std::string, std::string>;
    std::map<_Key, const RigExecValueOverride *> oldOvr, newOvr;
    for (const RigExecValueOverride &o : cached.overrides) {
        oldOvr[_Key(o.prim.GetString(), o.computation.GetString(),
                    o.attribute.GetString())] = &o;
    }
    for (const RigExecValueOverride &o : requestedOverrides) {
        newOvr[_Key(o.prim.GetString(), o.computation.GetString(),
                    o.attribute.GetString())] = &o;
    }
    for (const auto &kv : oldOvr) {
        const auto found = newOvr.find(kv.first);
        if (found == newOvr.end() || found->second->value != kv.second->value) {
            changed.push_back(RigExecControlIdForOverride(*kv.second));
        }
    }
    for (const auto &kv : newOvr) {
        if (!oldOvr.count(kv.first)) {
            changed.push_back(RigExecControlIdForOverride(*kv.second));
        }
    }
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    return changed;
}

namespace {

// Whether two samples list the same external inputs the control digest
// folds (RigExecFrameInputs::varyingRevisionLeaves) with the same values.
bool
_SameVaryingRevisionLeaves(const RigExecFrameInputs &a,
                           const RigExecFrameInputs &b)
{
    if (a.varyingRevisionLeaves != b.varyingRevisionLeaves) {
        return false;
    }
    const auto leaf = [](const RigExecFrameInputs &inputs, uint32_t row,
                         uint32_t key) -> const VtValue * {
        return row < inputs.revisionLeaves.size() &&
                       key < inputs.revisionLeaves[row].size()
                   ? &inputs.revisionLeaves[row][key]
                   : nullptr;
    };
    for (const auto &[row, key] : a.varyingRevisionLeaves) {
        const VtValue *was = leaf(a, row, key);
        const VtValue *is = leaf(b, row, key);
        if (!was || !is ||
            !RigExecSameSourceValue(*was, !was->IsEmpty(), *is,
                                    !is->IsEmpty())) {
            return false;
        }
    }
    return true;
}

} // namespace

bool
RigExecCanReuseRetainedPose(const RigExecOutputAffectedIndex &index,
                            const RigExecRetainedFrameState &cached,
                            uint64_t requestCompiledRig,
                            const RigExecFrameInputs &requested,
                            const std::vector<RigExecValueOverride> &overrides)
{
    // The external inputs and the stage frames the control digest folds have
    // no control id the index routes, so any difference among them misses.
    if (index.Empty() || index.CompiledRigSignature() != requestCompiledRig ||
        cached.compiledRigSignature != requestCompiledRig ||
        cached.clusterCount != index.ClusterCount() ||
        !RigExecSameUpstream(cached.inputs.upstream, requested.upstream) ||
        cached.inputs.stageSeeds != requested.stageSeeds ||
        !_SameVaryingRevisionLeaves(cached.inputs, requested)) {
        return false;
    }
    // A windowed operation's history has no control id either: another
    // history is another frame.
    if (cached.inputs.windowRings.size() != requested.windowRings.size()) {
        return false;
    }
    for (size_t w = 0; w < requested.windowRings.size(); ++w) {
        if (!RigExecWindowRingsEqual(cached.inputs.windowRings[w],
                                     requested.windowRings[w])) {
            return false;
        }
    }
    const auto completeLayouts = [](const RigExecFrameInputs &inputs) {
        if (inputs.layoutLeaves.size() != inputs.layoutSourcePaths.size())
            return false;
        for (size_t row = 0; row < inputs.layoutLeaves.size(); ++row) {
            if (inputs.layoutLeaves[row].size() !=
                inputs.layoutSourcePaths[row].size())
                return false;
            for (const auto &path : inputs.layoutSourcePaths[row])
                if (path.IsEmpty())
                    return false;
        }
        return true;
    };
    if (!completeLayouts(cached.inputs) || !completeLayouts(requested))
        return false;
    auto dirty = index.AffectedByControls(
        RigExecChangedControls(cached, requested, overrides));
    if (requested.ticks != cached.inputs.ticks) {
        dirty.Union(index.Varying());
    }
    if (!overrides.empty())
        dirty.Union(index.Override());
    return !dirty.Any();
}

RigExecEntryProvenance
RigExecFullEvalProvenance(const RigExecBakedProgramImpl &program,
                          RigExecTicks time)
{
    RigExecEntryProvenance provenance;
    const size_t clusters = program.clustering.clusters.size();
    provenance.clusters.reserve(clusters);
    for (size_t c = 0; c < clusters; ++c) {
        provenance.clusters.push_back(int(c));
    }
    for (const auto &object : program.weightObjects) {
        if (!object.path.IsEmpty()) {
            provenance.weightReads.push_back(object.path.GetString());
        }
    }
    std::sort(provenance.weightReads.begin(), provenance.weightReads.end());
    provenance.weightReads.erase(std::unique(provenance.weightReads.begin(),
                                             provenance.weightReads.end()),
                                 provenance.weightReads.end());
    for (size_t b = 0; b < program.avarConstantBindings.size(); ++b) {
        const uint64_t region = RigExecConstantRegionForBinding(b);
        if (provenance.constantRegions.empty() ||
            provenance.constantRegions.back() != region) {
            provenance.constantRegions.push_back(region);
        }
    }
    provenance.aliasTimes.push_back(time);
    return provenance;
}

RigExecRetainedFrameState
RigExecCaptureRetainedState(RigExecFrameInputs inputs,
                            const std::vector<RigExecValueOverride> &overrides,
                            uint64_t compiledRigSignature, size_t clusterCount,
                            uint64_t constantDigest)
{
    RigExecRetainedFrameState state;
    state.inputs = std::move(inputs);
    std::vector<RigExecSampledInput> &values = state.inputs.values;
    const std::vector<int32_t> *entries = state.inputs.staticEntries.get();
    bool shares = entries && entries->size() == values.size();
    size_t own = 0;
    for (size_t i = 0; shares && i < values.size(); ++i) {
        const bool copy = _CopiesStaticEntry(state.inputs, values[i]);
        shares =
            copy ? (*entries)[i] == values[i].staticSample : (*entries)[i] < 0;
        own += copy ? 0 : 1;
    }
    if (shares) {
        std::vector<RigExecSampledInput> kept;
        kept.reserve(own);
        for (size_t i = 0; i < values.size(); ++i) {
            if ((*entries)[i] < 0) {
                kept.push_back(std::move(values[i]));
            }
        }
        values = std::move(kept);
        state.sharesStatics = true;
    }
    // What only the worker reads: reuse compares the samples, the layouts,
    // the rings, the stage frames and the external inputs the digest folds.
    state.inputs.derivedLeaves = {};
    state.inputs.overrides = {};
    state.inputs.overridePaths = {};
    std::vector<std::vector<VtValue>> compared;
    for (const auto &[row, key] : state.inputs.varyingRevisionLeaves) {
        std::vector<std::vector<VtValue>> &rows = state.inputs.revisionLeaves;
        if (row >= rows.size() || key >= rows[row].size()) {
            continue;
        }
        compared.resize(std::max(compared.size(), size_t(row) + 1));
        compared[row].resize(std::max(compared[row].size(), size_t(key) + 1));
        compared[row][key] = std::move(rows[row][key]);
    }
    state.inputs.revisionLeaves = std::move(compared);
    state.overrides = overrides;
    state.compiledRigSignature = compiledRigSignature;
    state.clusterCount = clusterCount;
    state.constantDigest = constantDigest;
    return state;
}

void
RigExecSparseCandidateIndex::NotePublished(uint64_t compiledRig,
                                           RigExecTicks time,
                                           const RigExecFrameCacheKey &key)
{
    std::lock_guard<std::mutex> lock(_mutex);
    _map[std::make_pair(compiledRig, time)] = key;
}

bool
RigExecSparseCandidateIndex::Find(uint64_t compiledRig, RigExecTicks time,
                                  RigExecFrameCacheKey *key) const
{
    if (!key) {
        return false;
    }
    std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _map.find(std::make_pair(compiledRig, time));
    if (found == _map.end()) {
        return false;
    }
    *key = found->second;
    return true;
}

bool
RigExecSparseCandidateIndex::Drop(uint64_t compiledRig, RigExecTicks time)
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _map.erase(std::make_pair(compiledRig, time)) > 0;
}

void
RigExecSparseCandidateIndex::Clear()
{
    std::lock_guard<std::mutex> lock(_mutex);
    _map.clear();
}

size_t
RigExecSparseCandidateIndex::Size() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _map.size();
}

size_t
RigExecInvalidateCompiledRig(RigExecFrameCache &cache,
                             RigExecTaskListCache &memo,
                             uint64_t compiledRigSignature)
{
    memo.InvalidateCompiledRig(compiledRigSignature);
    return cache.EvictCompiledRig(compiledRigSignature);
}

bool
RigExecNoteCaptureIndex(RigExecFrameCache &cache, RigExecTaskListCache &memo,
                        uint64_t compiledRigSignature,
                        const RigExecBakedProgram &program,
                        const UsdNotice::ObjectsChanged &notice)
{
    if (!program.IsInvalidatedBy(notice)) {
        return false;
    }
    RigExecInvalidateCompiledRig(cache, memo, compiledRigSignature);
    return true;
}

size_t
RigExecFrameCacheByteCapRequested()
{
    const int mebibytes = TfGetenvInt("RIGEXEC_FRAME_CACHE_MB", 0);
    return mebibytes > 0 ? size_t(mebibytes) * 1024 * 1024
                         : kRigExecFrameCacheDefaultByteCap;
}

bool
RigExecFrameCacheVerifyRequested()
{
    return TfGetenvBool("RIGEXEC_FRAME_CACHE_VERIFY", false);
}

RigExecShadowVerdict
RigExecVerifyHitWithLive(RigExecSharedFrame cached, RigExecLiveRunner live)
{
    RigExecShadowVerdict verdict;
    verdict.frameToServe = std::move(cached);
    if (!live) {
        verdict.report = "frame cache verify: no live runner, unverified";
        return verdict;
    }
    RigExecSharedFrame run = live();
    if (!run || !run->IsValid()) {
        verdict.report = "frame cache verify: live eval failed, unverified";
        return verdict;
    }
    std::vector<std::string> lines;
    verdict.mismatches =
        RigExecCompareFrames(*run, *verdict.frameToServe, &lines);
    verdict.match = verdict.mismatches == 0;
    if (verdict.match) {
        return verdict;
    }
    verdict.frameToServe = std::move(run);
    for (const std::string &line : lines) {
        verdict.report += line;
        verdict.report += "\n";
    }
    return verdict;
}

RigExecEntryProvenance
RigExecFullEvalProvenance(const RigExecProgramView &program, RigExecTicks time)
{
    if (!program)
        return {};
    return RigExecFullEvalProvenance(
        RigExecBakedProgramAccess::StepGraph(*program.Program()), time);
}

} // namespace rigExec
