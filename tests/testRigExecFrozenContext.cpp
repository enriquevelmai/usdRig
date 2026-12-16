#include "rigExecExampleSample.h"
#include "rigExecSchema/schemaTokens.h"
// RigExec frozen contexts, Stream B: the sampled input vector, the
// compiled rig context, the UI-thread sampler, and the fail-closed frozen
// worker entry.
// FrameInputs is the type the UI thread samples at enqueue time and the
// worker reads from, so its container semantics are asserted here: values
// are found by path, a missing path is null rather than a default, an
// explicitly valueless source is still a recorded source, and Clear empties
// the vector and resets the time.
// The sampler (RigExecSampleFrameInputs) walks the baked program's varying
// bindings through the same route the frame path reads, so its fidelity is
// asserted against two independent oracles: the authored time samples the
// test set itself, and direct stage reads at the sampled time. The digest
// (RigExecFrozenControlDigest) must move with every control edit and stand
// still across re-samples, because the frame cache keys on it.
// The frozen worker entry (RigExecEvaluateFrozen with a runner) is asserted
// through an injected serial kernel: bit-identical across runs, equivalent
// to the same kernel run directly, refusing every inconsistent request
// (wrong compiled rig, truncated vector, stale generation, refusal flag), and safe
// under concurrent runs. What the runner CAN be is bounded too: the
// context's "no live pointers" rule is held structurally -- the type is
// trivially copyable, which a member holding a stage, an evaluator, or a
// USD handle cannot be -- and the purity audit names every unit the frozen
// path was checked against.
#include "rigExec/api/frozenContext.h"
#include "rigExec/internal/frozenContextInternal.h"
#include "rigExec/api/cancellation.h"
#include "rigExec/api/bakedProgram.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/api/frameCache.h"
#include "rigExec/internal/frameCacheSparsity.h"
#include "rigExec/internal/generation.h"
#include "rigExec/internal/parallel.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExecAuthoring/rigBuilder.h"
#include "rigExecBake/bake.h"
#include "rigExecRuntime/runtime.h"
#include "rigExecSampler/inputSampler.h"
#include "rigExecFrozenParity.h"
#include "rigExecFrameRead.h"

#include "pxr/base/tf/errorMark.h"
#include "pxr/base/tf/getenv.h"
#include "pxr/base/tf/setenv.h"
#include "pxr/base/tf/staticTokens.h"
#include "pxr/base/tf/stringUtils.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/editTarget.h"
#include "pxr/usd/usd/primRange.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/resolveInfo.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usdGeom/points.h"
#include "pxr/usd/usdGeom/tokens.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace rigExec;
using rigExecTest::ReadFrame;

static int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

namespace {

// Values are found by path, and a path never sampled finds nothing -- not a
// default, not a neighbor's value.
void
TestValuesAreFoundByPath()
{
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(4.0));
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(1.5));
    inputs.Add(SdfPath("/Rig/Ctl.avars:ty"), VtValue(2.5));

    const VtValue *tx = inputs.Find(SdfPath("/Rig/Ctl.avars:tx"));
    CHECK(tx != nullptr);
    CHECK(tx->IsHolding<double>());
    CHECK(tx->Get<double>() == 1.5);
    CHECK(inputs.Find(SdfPath("/Rig/Ctl.avars:tz")) == nullptr);
    CHECK(inputs.Contains(SdfPath("/Rig/Ctl.avars:ty")));
    CHECK(!inputs.Contains(SdfPath("/Rig/Ctl.avars:tz")));
}

// A source that held no value at the sampled time is recorded as valueless,
// which the worker must reproduce exactly: Find answers the (empty) slot,
// and Contains still sees the path.
void
TestAValuelessSourceIsStillRecorded()
{
    RigExecFrameInputs inputs;
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(), /*hasValue=*/false);
    CHECK(inputs.Contains(SdfPath("/Rig/Ctl.avars:tx")));
    const VtValue *found = inputs.Find(SdfPath("/Rig/Ctl.avars:tx"));
    CHECK(found != nullptr);
    CHECK(found->IsEmpty());
}

// The first sample at a path wins: a resampled path keeps its enqueue-time
// value, never a later one.
void
TestTheFirstSampleAtAPathWins()
{
    RigExecFrameInputs inputs;
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(1.0));
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(9.0));
    const VtValue *found = inputs.Find(SdfPath("/Rig/Ctl.avars:tx"));
    CHECK(found != nullptr);
    CHECK(found->Get<double>() == 1.0);
}

// Clear empties the vector and resets the time, so a reused struct cannot
// serve one frame's inputs at another frame's time.
void
TestClearEmptiesTheVectorAndResetsTime()
{
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(6.0));
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(1.0));
    inputs.stageSeeds.xformBase.push_back(GfMatrix4d(1.0));
    inputs.stageSeeds.nativeOk.push_back(1);
    inputs.stageSeeds.deltaBase.push_back(GfMatrix4d(1.0));
    inputs.Clear();
    CHECK(inputs.ticks == RigExecTicksOf(UsdTimeCode::Default()));
    CHECK(inputs.values.empty());
    CHECK(inputs.Find(SdfPath("/Rig/Ctl.avars:tx")) == nullptr);
    CHECK(inputs.stageSeeds.xformBase.empty());
    CHECK(inputs.stageSeeds.nativeOk.empty());
    CHECK(inputs.stageSeeds.nativeBase.empty());
    CHECK(inputs.stageSeeds.deltaOk.empty());
    CHECK(inputs.stageSeeds.deltaBase.empty());
}

// The context pins a compiled rig and a generation and sizes an arena, and nothing
// else: trivially copyable, so no member can hold the stage, the evaluator,
// or a USD handle.
void
TestTheContextPinsACompiledRigAndSizesAnArena()
{
    static_assert(std::is_trivially_copyable<RigExecFrozenEvalContext>::value,
                  "a frozen context must be plain digests and counts");
    RigExecFrozenEvalContext context;
    CHECK(context.compiledRigSignature == 0);
    CHECK(context.generation == 0);
    CHECK(context.slotCount == 0);
    CHECK(context.programDigest == 0);
    CHECK(context.varyingInputCount == 0);
    CHECK(context.flags == 0);
    context.compiledRigSignature = 0x1234;
    context.generation = 7;
    context.slotCount = 128;
    context.programDigest = 0xabcd;
    context.varyingInputCount = 11;
    context.flags = kRigExecFrozenPublishWeightFields;
    const RigExecFrozenEvalContext copy = context;
    CHECK(copy.compiledRigSignature == 0x1234);
    CHECK(copy.generation == 7);
    CHECK(copy.slotCount == 128);
    CHECK(copy.programDigest == 0xabcd);
    CHECK(copy.varyingInputCount == 11);
    CHECK(copy.flags == kRigExecFrozenPublishWeightFields);
}

// The stub evaluator: every request answers invalid -- the fail-closed
// answer, which sends the caller down the live path -- while still carrying
// the requested time for the fallback's own logging.
void
TestTheStubEvaluatorAnswersInvalidAtTheRequestedTime()
{
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = 42;
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(9.0));
    inputs.Add(SdfPath("/Rig/Ctl.avars:tx"), VtValue(1.0));
    const RigExecRigPose pose = RigExecEvaluateFrozen(context, inputs);
    CHECK(!pose.valid);
    CHECK(pose.ticks == RigExecTicksOf(UsdTimeCode(9.0)));
}

// Stream B: the sampler and its oracles.

constexpr size_t kTinyPointCount = 8;

double
TinyTx(double t)
{
    return 10.0 + 0.1 * t;
}

double
TinyTy(double t)
{
    return 20.0 - 0.05 * t;
}

// One skinned mesh over two animated controls: the bench's
// MakeAnimatedMultiMeshRig at one mesh and eight points. The two control
// avars carry time samples at 1..4, so consecutive frames genuinely differ
// instead of hashing alike. Everything else is compiled rig constant, so the
// sampled vector is exactly the two varying avars plus the one chain base.
struct _TinyRigOptions {
    // With a static tx, the avar binds as a patchable constant instead of
    // a varying input: the copy-on-write test's edit target.
    bool staticTx = false;
};

UsdStageRefPtr
MakeTinyRigWith(const _TinyRigOptions &options)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim alongX = stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"),
                                             TfToken("RigExecControl"));
    const UsdPrim alongY = stage->DefinePrim(SdfPath("/Asset/Rig/AlongY"),
                                             TfToken("RigExecControl"));
    UsdAttribute tx = alongX.GetAttribute(TfToken("avars:tx"));
    UsdAttribute ty = alongY.GetAttribute(TfToken("avars:ty"));
    if (options.staticTx) {
        tx.Set(TinyTx(2.0));
    } else {
        for (int t = 1; t <= 4; ++t) {
            tx.Set(TinyTx(double(t)), UsdTimeCode(double(t)));
        }
    }
    for (int t = 1; t <= 4; ++t) {
        ty.Set(TinyTy(double(t)), UsdTimeCode(double(t)));
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));

    const SdfPath meshPath("/Asset/Geom/Mesh_0");
    const UsdPrim prim = stage->DefinePrim(meshPath, TfToken("Mesh"));
    VtVec3fArray points(kTinyPointCount);
    for (size_t i = 0; i < kTinyPointCount; ++i) {
        points[i] =
            GfVec3f(float(i) * 0.5f, float(i) * -0.25f, -float(i) * 0.125f);
    }
    prim.GetAttribute(TfToken("points")).Set(points);

    const UsdPrim skin = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin_0"),
                                           TfToken("RigExecSkinMover"));
    skin.ApplyAPI(TfToken("RigExecMoverAPI"));
    skin.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({meshPath.AppendProperty(TfToken("points"))});
    skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
    skin.CreateRelationship(TfToken("rigExec:influences"))
        .SetTargets({alongX.GetPath(), alongY.GetPath()});
    skin.CreateAttribute(TfToken("rigExec:elementSize"), SdfValueTypeNames->Int)
        .Set(2);
    VtIntArray indices(kTinyPointCount * 2);
    for (size_t i = 0; i < kTinyPointCount; ++i) {
        indices[i * 2] = 0;
        indices[i * 2 + 1] = 1;
    }
    skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    VtFloatArray weights(kTinyPointCount * 2);
    for (size_t i = 0; i < kTinyPointCount; ++i) {
        weights[i * 2] = 0.1f;
        weights[i * 2 + 1] = 0.9f;
    }
    skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                         SdfValueTypeNames->FloatArray)
        .Set(weights);
    return stage;
}

UsdStageRefPtr
MakeTinyRig()
{
    return MakeTinyRigWith(_TinyRigOptions());
}

// The sampler reproduces what the frame path reads: each sampled avar equals
// both the authored time sample and a direct stage read at the sampled
// time. The exact vector also carries the chain base, packet source reads,
// registered fixed numeric rest arguments, and private raw provider rows.
void
TestSamplerMatchesLiveReads()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(1.0));
    CHECK(live.valid);
    CHECK(evaluator.GetBakedProgram() != nullptr);
    CHECK(evaluator.GetBakedGenerationCount() == 1);

    RigExecFrameInputs inputs;
    std::string error;
    std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), noOverrides,
                                   &inputs, &error));
    CHECK(error.empty());
    CHECK(inputs.ticks == RigExecTicksOf(UsdTimeCode(1.0)));
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<SdfPath> expectedKeys{
        SdfPath("/Asset/Rig/AlongX.avars:tx"),
        SdfPath("/Asset/Rig/AlongY.avars:ty"),
        SdfPath("/Asset/Geom/Mesh_0.points"),
        SdfPath("/Asset/Rig/Movers/Skin_0.inputs:enabled"),
        SdfPath("/Asset/Rig/Movers/Skin_0.inputs:defaultWeight"),
        SdfPath("/Asset/Rig/Movers/Skin_0.rigExec:skinningMethod")};
    // Fixed source-backed rest arguments still travel as current source facts.
    // This fixture has exactly these two providers and no constraint offsets.
    const char *restMembers[]{"rest:tx", "rest:ty", "rest:tz",
                              "rest:rx", "rest:ry", "rest:rz"};
    std::set<SdfPath> expectedFixedSources;
    for (const SdfPath &owner :
         {SdfPath("/Asset/Rig/AlongX"), SdfPath("/Asset/Rig/AlongY")}) {
        const auto slot = B.index.find(owner);
        CHECK(slot != B.index.end());
        if (slot == B.index.end())
            continue;
        for (size_t member = 0; member < 6; ++member) {
            const SdfPath path =
                owner.AppendProperty(TfToken(restMembers[member]));
            CHECK(expectedFixedSources.insert(path).second);
            CHECK(expectedKeys.insert(path).second);
            const auto &input =
                B.ladders[size_t(slot->second)].restAvars[member];
            CHECK(input.sourceBacked && !input.varying && input.walk < 0);
            CHECK(input.sourceFallback == 0.0);
            CHECK(input.head.GetPath() == path);
            CHECK(input.query.IsValid());
            if (input.query.IsValid())
                CHECK(input.query.GetAttribute().GetPath() == path);
            const auto attribute = stage->GetAttributeAtPath(path);
            CHECK(attribute);
            if (!attribute)
                continue;
            CHECK(attribute.GetTypeName() == SdfValueTypeNames->Double);
            CHECK(attribute.GetNumTimeSamples() == 0 && !attribute.HasSpline());
            const auto sample =
                std::find_if(inputs.values.begin(), inputs.values.end(),
                             [&](const RigExecSampledInput &value) {
                                 return value.path == path;
                             });
            CHECK(sample != inputs.values.end());
            if (sample == inputs.values.end())
                continue;
            VtValue raw;
            const bool present =
                attribute.Get(&raw, RigExecTimeCodeOf(inputs.ticks));
            CHECK(sample->hasValue == present);
            CHECK(sample->valueBlocked ==
                  attribute.GetResolveInfo(RigExecTimeCodeOf(inputs.ticks))
                      .ValueIsBlocked());
            CHECK(!sample->viaChain);
            CHECK(raw.IsHolding<double>() && sample->value.IsHolding<double>());
            CHECK(RigExecBakedHeadValueSame(sample->value, raw));
            if (raw.IsHolding<double>())
                CHECK(raw.UncheckedGet<double>() == 0.0);
        }
    }
    for (const SdfPath &owner :
         {SdfPath("/Asset/Rig/AlongX"), SdfPath("/Asset/Rig/AlongY")}) {
        const SdfPath path =
            owner.AppendProperty(TfToken("avars:rotationSign"));
        CHECK(expectedFixedSources.insert(path).second);
        CHECK(expectedKeys.insert(path).second);
        const auto slot = B.index.find(owner);
        CHECK(slot != B.index.end());
        if (slot == B.index.end())
            continue;
        const auto &input = B.ladders[size_t(slot->second)].rotationSign;
        CHECK(input.sourceBacked && !input.varying && input.walk < 0);
        CHECK(input.sourceFallback == GfVec3d(1));
        CHECK(input.head.GetPath() == path && input.query.IsValid());
        const auto attribute = stage->GetAttributeAtPath(path);
        CHECK(attribute);
        if (!attribute)
            continue;
        CHECK(attribute.GetTypeName() == SdfValueTypeNames->Double3);
        const auto sample =
            std::find_if(inputs.values.begin(), inputs.values.end(),
                         [&](const RigExecSampledInput &value) {
                             return value.path == path;
                         });
        CHECK(sample != inputs.values.end());
        if (sample == inputs.values.end())
            continue;
        VtValue raw;
        const bool present =
            attribute.Get(&raw, RigExecTimeCodeOf(inputs.ticks));
        CHECK(sample->hasValue == present);
        CHECK(sample->valueBlocked ==
              attribute.GetResolveInfo(RigExecTimeCodeOf(inputs.ticks))
                  .ValueIsBlocked());
        CHECK(!sample->viaChain);
        CHECK(raw.IsHolding<GfVec3d>() && sample->value.IsHolding<GfVec3d>());
        CHECK(RigExecBakedHeadValueSame(sample->value, raw));
        if (raw.IsHolding<GfVec3d>())
            CHECK(raw.UncheckedGet<GfVec3d>() == GfVec3d(1));
    }
    CHECK(B.sourceBackedPaths == expectedFixedSources);
    CHECK(B.providerFrozenKeys.size() == B.providerLeaves.attributes.size());
    for (size_t k = 0; k < B.providerFrozenKeys.size(); ++k) {
        const auto &key = B.providerFrozenKeys[k];
        CHECK(expectedKeys.insert(key).second);
        if (k >= B.providerLeaves.attributes.size())
            continue;
        const auto &attribute = B.providerLeaves.attributes[k];
        CHECK(attribute);
        if (!attribute)
            continue;
        CHECK(key ==
              attribute.GetPrimPath().AppendProperty(TfToken(
                  "rigExec:providerRaw:" + attribute.GetName().GetString())));
        const auto sample = std::find_if(
            inputs.values.begin(), inputs.values.end(),
            [&](const RigExecSampledInput &v) { return v.path == key; });
        CHECK(sample != inputs.values.end());
        if (sample == inputs.values.end())
            continue;
        VtValue raw;
        const bool hasValue =
            attribute.Get(&raw, RigExecTimeCodeOf(inputs.ticks));
        CHECK(sample->hasValue == hasValue);
        CHECK(sample->valueBlocked ==
              attribute.GetResolveInfo(RigExecTimeCodeOf(inputs.ticks))
                  .ValueIsBlocked());
        CHECK(!sample->viaChain);
        CHECK(RigExecBakedHeadValueSame(sample->value, raw));
    }
    std::set<SdfPath> actualKeys;
    for (const auto &sample : inputs.values)
        CHECK(actualKeys.insert(sample.path).second);
    CHECK(actualKeys == expectedKeys);

    const SdfPath txPath("/Asset/Rig/AlongX.avars:tx");
    const SdfPath tyPath("/Asset/Rig/AlongY.avars:ty");
    const VtValue *tx = inputs.Find(txPath);
    const VtValue *ty = inputs.Find(tyPath);
    CHECK(tx != nullptr);
    CHECK(ty != nullptr);
    CHECK(tx->IsHolding<double>());
    CHECK(ty->IsHolding<double>());
    // Oracle one: the authored time samples.
    CHECK(tx->Get<double>() == TinyTx(1.0));
    CHECK(ty->Get<double>() == TinyTy(1.0));
    // Oracle two: direct stage reads at the sampled time.
    double stageTx = 0.0, stageTy = 0.0;
    CHECK(stage->GetAttributeAtPath(txPath).Get(&stageTx, UsdTimeCode(1.0)));
    CHECK(stage->GetAttributeAtPath(tyPath).Get(&stageTy, UsdTimeCode(1.0)));
    CHECK(tx->Get<double>() == stageTx);
    CHECK(ty->Get<double>() == stageTy);
    // The chain base travels with the vector: the worker cannot read it.
    CHECK(inputs.Contains(SdfPath("/Asset/Geom/Mesh_0.points")));
    // So do the mover's per-frame scalars (the packet assembly reads them
    // per frame): the authored defaultWeight plus the schema fallbacks for
    // the unauthored enabled and skinningMethod, each matching a direct
    // stage read the way the avars do above.
    const VtValue *moverWeight =
        inputs.Find(SdfPath("/Asset/Rig/Movers/Skin_0.inputs:defaultWeight"));
    const VtValue *moverEnabled =
        inputs.Find(SdfPath("/Asset/Rig/Movers/Skin_0.inputs:enabled"));
    const VtValue *moverMethod =
        inputs.Find(SdfPath("/Asset/Rig/Movers/Skin_0.rigExec:skinningMethod"));
    CHECK(moverWeight != nullptr);
    CHECK(moverEnabled != nullptr);
    CHECK(moverMethod != nullptr);
    CHECK(moverWeight->IsHolding<float>());
    CHECK(moverEnabled->IsHolding<bool>());
    CHECK(moverMethod->IsHolding<TfToken>());
    CHECK(moverWeight->Get<float>() == 1.0f);
    float stageWeight = 0.0f;
    bool stageEnabled = false;
    TfToken stageMethod;
    CHECK(stage
              ->GetAttributeAtPath(
                  SdfPath("/Asset/Rig/Movers/Skin_0.inputs:defaultWeight"))
              .Get(&stageWeight, UsdTimeCode(1.0)));
    CHECK(stage
              ->GetAttributeAtPath(
                  SdfPath("/Asset/Rig/Movers/Skin_0.inputs:enabled"))
              .Get(&stageEnabled, UsdTimeCode(1.0)));
    CHECK(stage
              ->GetAttributeAtPath(
                  SdfPath("/Asset/Rig/Movers/Skin_0.rigExec:skinningMethod"))
              .Get(&stageMethod, UsdTimeCode(1.0)));
    CHECK(moverWeight->Get<float>() == stageWeight);
    CHECK(moverEnabled->Get<bool>() == stageEnabled);
    CHECK(moverMethod->Get<TfToken>() == stageMethod);
    CHECK(inputs.layoutLeaves.empty());
    CHECK(inputs.revisionLeaves.size() == 1);
    CHECK(!inputs.revisionLeaves[0].empty());
    CHECK(inputs.overrides.empty());
}

// The digest moves with every control edit and stands still across
// re-samples: a scrub between identical states hits, a drag never serves a
// pre-drag pose, and the standing overrides hash with the authored values.
void
TestDigestMovesWithControls()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at1, at1Again, at2;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), noOverrides,
                                   &at1));
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), noOverrides,
                                   &at1Again));
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &at2));
    bool exact = false;
    const uint64_t digest1 = RigExecFrozenControlDigest(at1, &exact);
    CHECK(exact);
    const uint64_t digest1Again = RigExecFrozenControlDigest(at1Again, &exact);
    CHECK(exact);
    const uint64_t digest2 = RigExecFrozenControlDigest(at2, &exact);
    CHECK(exact);
    CHECK(digest1 == digest1Again);
    CHECK(digest1 != digest2);

    // A held drag changes the digest at the same frame: the override is
    // sampled from the caller's list because it never reaches the stage.
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    RigExecFrameInputs dragged;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), {drag},
                                   &dragged));
    const uint64_t digestDragged = RigExecFrozenControlDigest(dragged);
    CHECK(digestDragged != digest1);
    CHECK(dragged.values.size() == at1.values.size() + 1);

    // A valueless source hashes apart from an unrecorded one.
    RigExecFrameInputs withGap = at1;
    withGap.Add(SdfPath("/Asset/Rig/AlongX.avars:tz"), VtValue(),
                /*hasValue=*/false);
    CHECK(RigExecFrozenControlDigest(withGap) != digest1);
}

// Chained rigs. The tiny rig plus one float math mover revising the tx avar
// by a time-varying factor -- the biped's foot chains in miniature (compare
// examples/09_PropertyMathMovers.usda): the chain's output at the sampled
// time exists nowhere until the worker's declared property operations runs, so a job that read
// the standing state would warm frame 3 with frame 2's chain values.

UsdStageRefPtr
MakeChainedRig()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const UsdPrim gain = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/TxGain"),
                                           TfToken("RigExecFloatMathMover"));
    gain.ApplyAPI(TfToken("RigExecMoverAPI"));
    gain.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({SdfPath("/Asset/Rig/AlongX.avars:tx")});
    gain.CreateAttribute(TfToken("rigExec:operation"), SdfValueTypeNames->Token)
        .Set(TfToken("multiply"));
    gain.CreateAttribute(TfToken("inputs:defaultWeight"),
                         SdfValueTypeNames->Float)
        .Set(1.0f);
    UsdAttribute value =
        gain.CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float);
    for (int t = 1; t <= 4; ++t) {
        value.Set(0.5f * float(t), UsdTimeCode(double(t)));
    }
    return stage;
}

// The production frozen executor: a warming job evaluates bit-identically
// to live evaluation of the same inputs.

// Runs one warming job through the real worker entry point: freeze, sample,
// evaluate under the production runner with a live generation fence.
static RigExecRigPose
RunWarmingJob(RigExecRigEvaluator *evaluator, const SdfPath &rig,
              const std::shared_ptr<const RigExecFrozenProgram> &frozen,
              const RigExecFrameInputs &inputs,
              RigExecCancellationSource *cancellation, bool *ran,
              RigExecFrozenRunnerVerdict *verdict = nullptr)
{
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = evaluator->GetCompiledRigSignature();
    context.generation = cancellation->Serial();
    context.slotCount = evaluator->GetBakedProgram()->GetProviderCount();
    // programDigest is unchecked by the runner (it has no standing program
    // to compare against); the generation fence is what retires a job whose
    // compiled rig moved under it.
    context.programDigest = 0;
    context.varyingInputCount = inputs.values.size();
    context.flags = 0;
    if (evaluator->GetPublishWeightFields()) {
        context.flags |= kRigExecFrozenPublishWeightFields;
    }
    if (evaluator->GetSolverGuidesEnabled()) {
        context.flags |= kRigExecFrozenSolverGuidesEnabled;
    }
    context.frozen = frozen.get();
    RigExecRigPose pose =
        RigExecEvaluateFrozen(context, inputs,
                              verdict ? RigExecRecordingStepRunner(verdict)
                                      : RigExecMakeProductionStepRunner(),
                              cancellation->Token(context.generation));
    if (ran) {
        *ran = pose.valid;
    }
    return pose;
}

static void
CheckPosesBitIdentical(const char *what, const RigExecRigPose &live,
                       const RigExecRigPose &warmed)
{
    CHECK(warmed.valid);
    CHECK(warmed.ticks == live.ticks);
    RigExecRigPose diff;
    RigExecComparePoses(live, warmed, &diff);
    if (diff.comparisonMismatches != 0) {
        std::printf("FAIL %s: %zu parity mismatch(es):\n", what,
                    diff.comparisonMismatches);
        for (const std::string &diagnostic : diff.diagnostics) {
            std::printf("    %s\n", diagnostic.c_str());
        }
    }
    CHECK(diff.comparisonMismatches == 0);
    CHECK(diff.diagnostics.empty());
}

// The job was accepted, not served by a live fallback: no sample came from
// standing chain outputs, and the worker returned a pose.
static void
CheckJobAccepted(const char *what, const RigExecFrameInputs &inputs,
                 const RigExecRigPose &warmed)
{
    bool viaChain = false;
    for (const RigExecSampledInput &sample : inputs.values) {
        viaChain = viaChain || sample.viaChain;
    }
    if (viaChain || !warmed.valid) {
        std::printf("FAIL %s: the job was declined\n", what);
    }
    CHECK(!viaChain);
    CHECK(warmed.valid);
}

// Whether every reader of \p a reads what it reads in \p b: each moved
// property (a float or double by its bits), control frame and joint frame,
// and the diagnostics. Unlike CheckPosesBitIdentical it leaves the work
// counters out, which differ between a held drag and its release.
static void
CheckSameReadings(const char *what, const RigExecRigPose &a,
                  const RigExecRigPose &b)
{
    const auto sameValue = [](const VtValue &x, const VtValue &y) {
        if (x.IsHolding<float>() && y.IsHolding<float>()) {
            const float p = x.UncheckedGet<float>();
            const float q = y.UncheckedGet<float>();
            return std::memcmp(&p, &q, sizeof(p)) == 0;
        }
        if (x.IsHolding<double>() && y.IsHolding<double>()) {
            const double p = x.UncheckedGet<double>();
            const double q = y.UncheckedGet<double>();
            return std::memcmp(&p, &q, sizeof(p)) == 0;
        }
        return x == y;
    };
    std::string why;
    if (!a.valid || !b.valid) {
        why = "an invalid pose";
    } else if (ReadFrame(a).movedProperties.size() !=
               ReadFrame(b).movedProperties.size()) {
        why = "moved property count";
    } else if (ReadFrame(a).controlFrames != ReadFrame(b).controlFrames) {
        why = "control frames";
    } else if (ReadFrame(a).jointFramesFinal != ReadFrame(b).jointFramesFinal) {
        why = "joint frames";
    } else {
        // Less the mover graph's work line, a work counter too.
        const auto lines = [](const RigExecRigPose &pose) {
            std::vector<std::string> out;
            for (const std::string &line : pose.diagnostics) {
                if (line.rfind("mover graph: ", 0) != 0) {
                    out.push_back(line);
                }
            }
            return out;
        };
        if (lines(a) != lines(b)) {
            why = "diagnostics";
        }
    }
    for (auto i = ReadFrame(a).movedProperties.begin(),
              j = ReadFrame(b).movedProperties.begin();
         why.empty() && i != ReadFrame(a).movedProperties.end(); ++i, ++j) {
        if (i->first != j->first || !sameValue(i->second, j->second)) {
            why = "moved property " + i->first.GetString();
        }
    }
    if (!why.empty()) {
        std::printf("FAIL %s: the readings differ (%s)\n", what, why.c_str());
    }
    CHECK(why.empty());
}

// Space switches nested under switched controls: S (in Other's space) sits
// under P, and P is switched into C's space with C under S, so S resolves
// first and reads P BEFORE P's switch. The baked program binds that read to
// P's pre-switch version; a warming job runs the same steps from the frozen
// snapshot, so it must match live baked and the independent scalar reference bit for bit --
// at an unrun frame, and under a drag of an index.
UsdStageRefPtr
MakeNestedSpaceSwitchRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const auto control = [&stage](const char *path, double x) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(path), TfToken("RigExecControl"));
        GfMatrix4d rest(1.0);
        rest.SetTranslateOnly(GfVec3d(x, 100.0, 0.0));
        prim.GetAttribute(TfToken("rest:space")).Set(rest);
        return prim;
    };
    const UsdPrim other = control("/Asset/Rig/Other", 50.0);
    const UsdPrim p = control("/Asset/Rig/P", 0.0);
    const UsdPrim s = control("/Asset/Rig/P/S", 10.0);
    const UsdPrim c = control("/Asset/Rig/P/S/C", 15.0);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const double pActive[4] = {0.0, 1.0, 0.5, 0.0};
    const double sActive[4] = {0.5, 0.0, 1.0, 0.5};
    const auto spaces = [&stage](const char *name, const UsdPrim &target,
                                 const UsdPrim &source,
                                 const double(&keys)[4]) {
        const UsdPrim prim = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers").AppendChild(TfToken(name)),
            TfToken("RigExecSpaceSwitch"));
        prim.CreateRelationship(TfToken("rigExec:target"))
            .SetTargets({target.GetPath()});
        // The rig root is not a provider: it is spelled "world".
        prim.CreateRelationship(TfToken("rigExec:sources"))
            .SetTargets({source.GetPath(), SdfPath("/Asset/Rig")});
        UsdAttribute active = prim.CreateAttribute(
            TfToken("inputs:activeSpace"), SdfValueTypeNames->Double);
        for (int t = 0; t < 4; ++t) {
            active.Set(keys[t], UsdTimeCode(double(t + 1)));
        }
    };
    spaces("sSpaces", s, other, sActive);
    spaces("pSpaces", p, c, pActive);
    UsdAttribute tx = other.GetAttribute(TfToken("avars:tx"));
    UsdAttribute rz = p.GetAttribute(TfToken("avars:rz"));
    for (int t = 1; t <= 4; ++t) {
        tx.Set(10.0 * double(t), UsdTimeCode(double(t)));
        rz.Set(7.5 * double(t) - 12.0, UsdTimeCode(double(t)));
    }
    return stage;
}

void
TestNestedSpaceSwitchesWarmBitIdentical()
{
    UsdStageRefPtr stage = MakeNestedSpaceSwitchRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    CHECK(evaluator.GetBakedProgram() != nullptr);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("nested space switches freeze refused: %s\n",
                    error.c_str());
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    bool ran = false;
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, &ran);
    CHECK(ran);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("nested switches warmed frame 3", live3, warmed3);
    CheckPosesBitIdentical("nested switches walk frame 3",
                           walk.Evaluate(UsdTimeCode(3.0)), warmed3);

    // A held drag of P's index: the warmed pose, live baked and the walk
    // agree under it.
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/Movers/pSpaces");
    drag.attribute = TfToken("inputs:activeSpace");
    drag.value = VtValue(0.25);
    evaluator.SetInteractiveOverrides({drag});
    walk.SetInteractiveOverrides({drag});
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs dragged;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), {drag},
                                   &dragged, &error));
    const RigExecRigPose warmedDragged =
        RunWarmingJob(&evaluator, rig, frozen, dragged, &cancellation, &ran);
    CHECK(ran);
    const RigExecRigPose liveDragged = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(liveDragged.valid);
    CheckPosesBitIdentical("nested switches warmed under a drag", liveDragged,
                           warmedDragged);
    CheckPosesBitIdentical("nested switches walk under a drag",
                           walk.Evaluate(UsdTimeCode(4.0)), warmedDragged);
    evaluator.SetInteractiveOverrides({});
    walk.SetInteractiveOverrides({});
}

// A job at live's last time under a different drag value than live's last
// run: the clone carries live's time and both override flags, so nothing in
// them says the value moved, and the worker re-samples every leaf anyway.
// The warmed pose is the job's drag's, as the walk and live baked pose it.
void
TestAHeldFrameJobServesItsOwnDrag()
{
    UsdStageRefPtr stage = MakeNestedSpaceSwitchRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    const auto dragTo = [](double value) {
        RigExecValueOverride drag;
        drag.prim = SdfPath("/Asset/Rig/Movers/pSpaces");
        drag.attribute = TfToken("inputs:activeSpace");
        drag.value = VtValue(value);
        return drag;
    };
    const UsdTimeCode held(3.0);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    evaluator.SetInteractiveOverrides({dragTo(0.25)});
    CHECK(evaluator.Evaluate(held).valid);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("held-frame drag freeze refused: %s\n", error.c_str());
        return;
    }
    const RigExecValueOverride other = dragTo(0.75);
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(evaluator, held, {other}, &inputs, &error));
    RigExecCancellationSource cancellation;
    bool ran = false;
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
    CHECK(ran);
    walk.SetInteractiveOverrides({other});
    CheckPosesBitIdentical("held-frame job against the walk",
                           walk.Evaluate(held), warmed);
    evaluator.SetInteractiveOverrides({other});
    const RigExecRigPose live = evaluator.Evaluate(held);
    CheckPosesBitIdentical("held-frame job against live", live, warmed);
    // Not vacuous: the two drag values pose the rig differently.
    walk.SetInteractiveOverrides({dragTo(0.25)});
    const RigExecRigPose first = walk.Evaluate(held);
    CHECK(ReadFrame(first).controlFrames != ReadFrame(live).controlFrames);
    evaluator.SetInteractiveOverrides({});
    walk.SetInteractiveOverrides({});
}

// A warming job's pose is bit-identical to live evaluation of the same
// inputs: freeze after frame 2, warm frame 3 (an unrun time, with genuinely
// different inputs), and diff against live at 3 from the same history. Then
// again at frame 4, and again at 3 with a held drag standing.
void
TestProductionRunnerIsBitIdenticalToLive()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    CHECK(!at3.HasChainResolvedInputs());
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("warmed frame 3", live3, warmed3);

    // Frame 4 from live's frame-3 history: re-freeze (the snapshot pins its
    // history) and warm again.
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs at4;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), noOverrides,
                                   &at4, &error));
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(live4.valid);
    CheckPosesBitIdentical("warmed frame 4", live4, warmed4);

    // A held drag: the override is sampled from the list, the job's flags
    // place it, and the warmed pose matches live under the same drag.
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    evaluator.SetInteractiveOverrides({drag});
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs dragged3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                   &dragged3, &error));
    const RigExecRigPose warmedDragged = RunWarmingJob(
        &evaluator, rig, frozen, dragged3, &cancellation, nullptr);
    const RigExecRigPose liveDragged = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(liveDragged.valid);
    CheckPosesBitIdentical("warmed frame 3 under a drag", liveDragged,
                           warmedDragged);
    evaluator.SetInteractiveOverrides({});
}

// The chained rig warms bit-identically: the worker recomputes the chain
// for the job's time from its head-leaf samples (never the evaluator's
// last-run outputs) and resolves the tx binding through its reader walk,
// no sample is marked stale, and the warmed poses match live with zero
// parity mismatches -- including under a drag on the chain's target (the
// chain's base) and on the mover's own factor input (a pre-chain read).
void
TestChainedRigWarmsBitIdentical()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    RigExecChainSampleBindings bound;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound, &error));
    CHECK(bound.chains.size() == 1);
    CHECK(bound.chains[0].targetPath == SdfPath("/Asset/Rig/AlongX.avars:tx"));
    CHECK(RigExecChainSampleBindingsStillCurrent(bound, evaluator));

    // A chained rig freezes: the worker runs the chains for the job's time
    // and resolves the bindings that read them.
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    // Frame 3, which live has not run: the job's head leaves, not frame 2's
    // state.
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    CHECK(!at3.HasChainResolvedInputs());
    const SdfPath txPath("/Asset/Rig/AlongX.avars:tx");
    double authored = 0.0;
    CHECK(stage->GetAttributeAtPath(txPath).Get(&authored, UsdTimeCode(3.0)));
    // The tx binding reads the chain's result, so it samples nothing: the
    // worker resolves its reader walk. The chain's own inputs travel as
    // head leaves under their own keys: the target's authored value, which
    // moves from frame 2, and the gain's factor at frame 3.
    {
        RigExecFrameInputs at2;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                       &at2, &error));
        CHECK(at3.Find(txPath) == nullptr);
        const SdfPath ownKey("/Asset/Rig/AlongX.frozenChainOwn:avars:tx");
        const VtValue *own2 = at2.Find(ownKey);
        CHECK(own2 != nullptr && own2->IsHolding<double>() &&
              own2->Get<double>() != authored);
        const VtValue *own =
            at3.Find(SdfPath("/Asset/Rig/AlongX.frozenChainOwn:avars:tx"));
        CHECK(own != nullptr && own->IsHolding<double>() &&
              own->Get<double>() == authored);
        const VtValue *factor = at3.Find(
            SdfPath("/Asset/Rig/Movers/TxGain.frozenChainHop:inputs:value"));
        CHECK(factor != nullptr && factor->IsHolding<float>() &&
              factor->Get<float>() == 1.5f);
    }
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("warmed chained frame 3", live3, warmed3);
    CheckJobAccepted("warmed chained frame 3", at3, warmed3);
    {
        const auto published = ReadFrame(live3).movedProperties.find(txPath);
        const auto computed = ReadFrame(warmed3).movedProperties.find(txPath);
        CHECK(published != ReadFrame(live3).movedProperties.end());
        CHECK(computed != ReadFrame(warmed3).movedProperties.end());
        CHECK(published != ReadFrame(live3).movedProperties.end() &&
              computed != ReadFrame(warmed3).movedProperties.end() &&
              computed->second == published->second &&
              computed->second != VtValue(authored));
    }

    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs at4;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), noOverrides,
                                   &at4, &error));
    CHECK(!at4.HasChainResolvedInputs());
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(live4.valid);
    CheckPosesBitIdentical("warmed chained frame 4", live4, warmed4);
    CheckJobAccepted("warmed chained frame 4", at4, warmed4);

    // A drag on the chain's target is the chain's base; a drag on the
    // mover's factor input is read pre-chain. Both warm bit-identical.
    for (int arm = 0; arm < 2; ++arm) {
        RigExecValueOverride drag;
        if (arm == 0) {
            drag.prim = SdfPath("/Asset/Rig/AlongX");
            drag.attribute = TfToken("avars:tx");
            drag.value = VtValue(3.25);
        } else {
            drag.prim = SdfPath("/Asset/Rig/Movers/TxGain");
            drag.attribute = TfToken("inputs:value");
            drag.value = VtValue(7.0f);
        }
        evaluator.SetInteractiveOverrides({drag});
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        RigExecFrameInputs dragged;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                       &dragged, &error));
        CHECK(!dragged.HasChainResolvedInputs());
        const RigExecRigPose warmedDragged = RunWarmingJob(
            &evaluator, rig, frozen, dragged, &cancellation, nullptr);
        const RigExecRigPose liveDragged = evaluator.Evaluate(UsdTimeCode(3.0));
        CHECK(liveDragged.valid);
        CheckPosesBitIdentical(arm == 0 ? "chained drag on the target"
                                        : "chained drag on the factor",
                               liveDragged, warmedDragged);
        CheckJobAccepted("chained drag", dragged, warmedDragged);
        evaluator.SetInteractiveOverrides({});
    }
}

// The read phase of a connection, warmed: the chained rig plus readout
// movers that add what they read of the revised tx avar to float channels
// of their own -- undeclared (the base: tx as authored), `final` (no record:
// tx's published value answers it), `base` on a hop, `final` through that
// hop (a record of every revision) and a checkpoint at the last revision.
// The worker publishes each record on its reader as live does, the warmed
// poses match live bit for bit, and so they do under each drag rule: on a
// reader's own input, on the hop, and on the target, whose drag is the
// chain's base -- the base readers read it, the checkpoint and the final
// readers the chain revised from it -- and reads, warmed and live, what
// the drag authored at that frame reads.
UsdStageRefPtr
MakePhasedChainedRig()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const UsdPrim channels = stage->DefinePrim(
        SdfPath("/Asset/Rig/Channels/Readouts"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Readouts"), TfToken("Scope"));
    const auto readout = [&](const char *name, const SdfPath &source,
                             const char *phase) {
        const UsdAttribute target = channels.CreateAttribute(
            TfToken(std::string("rigExec:") + name), SdfValueTypeNames->Float);
        target.Set(0.0f);
        const UsdPrim mover = stage->DefinePrim(
            SdfPath(std::string("/Asset/Rig/Movers/Readouts/") + name),
            TfToken("RigExecFloatMathMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover
            .CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("add"));
        mover.GetRelationship(TfToken("rigExec:moves"))
            .SetTargets({target.GetPath()});
        const UsdAttribute value = mover.CreateAttribute(
            TfToken("inputs:value"), SdfValueTypeNames->Float);
        value.SetConnections({source});
        if (phase) {
            value.SetMetadata(TfToken("rigExecReadPhase"), std::string(phase));
        }
    };
    const SdfPath tx("/Asset/Rig/AlongX.avars:tx");
    readout("base", tx, nullptr);
    readout("final", tx, "final");
    readout("hop", tx, "base");
    readout("finalViaHop",
            SdfPath("/Asset/Rig/Movers/Readouts/hop.inputs:value"), "final");
    readout("lastCheckpoint", tx, "/Asset/Rig/Movers/TxGain");
    return stage;
}

static float
_ReadoutOf(const RigExecRigPose &pose, const char *name)
{
    const auto it = ReadFrame(pose).movedProperties.find(
        SdfPath(std::string("/Asset/Rig/Channels/Readouts.rigExec:") + name));
    return it != ReadFrame(pose).movedProperties.end() &&
                   it->second.IsHolding<float>()
               ? it->second.UncheckedGet<float>()
               : -1.0f;
}

void
TestPhasedReadsWarmBitIdentical()
{
    UsdStageRefPtr stage = MakePhasedChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    // base, hop, finalViaHop and lastCheckpoint; `final` passes no
    // recorded hop.
    CHECK(evaluator.GetPhasedConnections().size() == 4);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    RigExecCancellationSource cancellation;

    const SdfPath txPath("/Asset/Rig/AlongX.avars:tx");
    double authored = 0.0;
    CHECK(stage->GetAttributeAtPath(txPath).Get(&authored, UsdTimeCode(3.0)));
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &at3,
                                   &error));
    CHECK(!at3.HasChainResolvedInputs());
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("phased reads, frame 3", live3, warmed3);
    CheckJobAccepted("phased reads, frame 3", at3, warmed3);
    CHECK(_ReadoutOf(warmed3, "base") == float(authored));
    const auto revised = ReadFrame(live3).movedProperties.find(txPath);
    CHECK(revised != ReadFrame(live3).movedProperties.end() &&
          revised->second.IsHolding<double>());
    const float final = revised != ReadFrame(live3).movedProperties.end()
                            ? float(revised->second.Get<double>())
                            : 0.0f;
    CHECK(final != float(authored));
    CHECK(_ReadoutOf(live3, "base") == float(authored));
    CHECK(_ReadoutOf(live3, "hop") == float(authored));
    CHECK(_ReadoutOf(live3, "final") == final);
    CHECK(_ReadoutOf(live3, "finalViaHop") == final);
    CHECK(_ReadoutOf(live3, "lastCheckpoint") == final);

    struct Drag {
        const char *what;
        RigExecValueOverride override;
        float base, hop, final, finalViaHop, lastCheckpoint;
    };
    const auto at = [](const char *prim, const char *attribute,
                       const VtValue &value) {
        return RigExecValueOverride{SdfPath(prim), TfToken(),
                                    TfToken(attribute), value};
    };
    // TxGain multiplies by 1.5 at frame 3: 3.25 revises to 4.875 exactly.
    const float draggedFinal = 4.875f;
    const Drag drags[] = {
        {"drag on a reader's input",
         at("/Asset/Rig/Movers/Readouts/base", "inputs:value", VtValue(0.5f)),
         0.5f, float(authored), final, final, final},
        {"drag on the hop",
         at("/Asset/Rig/Movers/Readouts/hop", "inputs:value", VtValue(0.25f)),
         float(authored), 0.25f, final, 0.25f, final},
        {"drag on the target",
         at("/Asset/Rig/AlongX", "avars:tx", VtValue(3.25)), 3.25f, 3.25f,
         draggedFinal, draggedFinal, draggedFinal},
    };
    RigExecRigPose liveOnTarget;
    for (const Drag &drag : drags) {
        evaluator.SetInteractiveOverrides({drag.override});
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        RigExecFrameInputs dragged;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0),
                                       {drag.override}, &dragged, &error));
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, dragged, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(3.0));
        CHECK(live.valid);
        CheckPosesBitIdentical(drag.what, live, warmed);
        CheckJobAccepted(drag.what, dragged, warmed);
        const bool read =
            _ReadoutOf(live, "base") == drag.base &&
            _ReadoutOf(live, "hop") == drag.hop &&
            _ReadoutOf(live, "final") == drag.final &&
            _ReadoutOf(live, "finalViaHop") == drag.finalViaHop &&
            _ReadoutOf(live, "lastCheckpoint") == drag.lastCheckpoint;
        if (!read) {
            std::printf("FAIL %s: read %.9g %.9g %.9g %.9g %.9g\n", drag.what,
                        double(_ReadoutOf(live, "base")),
                        double(_ReadoutOf(live, "hop")),
                        double(_ReadoutOf(live, "final")),
                        double(_ReadoutOf(live, "finalViaHop")),
                        double(_ReadoutOf(live, "lastCheckpoint")));
        }
        CHECK(read);
        if (drag.override.prim == SdfPath("/Asset/Rig/AlongX")) {
            liveOnTarget = live;
        }
        evaluator.SetInteractiveOverrides({});
    }

    // Released: 3.25 authored at frame 3 reads, live and warmed (frozen
    // after frame 2, as above), what the drag on the target read.
    stage->GetAttributeAtPath(txPath).Set(3.25, UsdTimeCode(3.0));
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs released3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &released3,
                                   &error));
    const RigExecRigPose warmedReleased = RunWarmingJob(
        &evaluator, rig, frozen, released3, &cancellation, nullptr);
    const RigExecRigPose liveReleased = evaluator.Evaluate(UsdTimeCode(3.0));
    CheckPosesBitIdentical("released target drag", liveReleased,
                           warmedReleased);
    CheckJobAccepted("released target drag", released3, warmedReleased);
    CheckSameReadings("released target drag against the drag", liveOnTarget,
                      liveReleased);
    stage->GetAttributeAtPath(txPath).Set(authored, UsdTimeCode(3.0));

    // A rewire that keeps every record's consumer, type and position but
    // lengthens a walk -- finalViaHop now reads through a relay outside
    // the rig, which reads nothing at a phase itself, before the hop --
    // leaves bindings that would stand aside by the old hops: no longer
    // current, so the caller rebinds.
    RigExecChainSampleBindings bound;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound, &error));
    CHECK(RigExecChainSampleBindingsStillCurrent(bound, evaluator));
    const SdfPath finalViaHop(
        "/Asset/Rig/Movers/Readouts/finalViaHop.inputs:value");
    const UsdAttribute relay =
        stage->DefinePrim(SdfPath("/Asset/Relay"), TfToken("Scope"))
            .CreateAttribute(TfToken("rigExec:relay"),
                             SdfValueTypeNames->Float);
    relay.SetConnections(
        {SdfPath("/Asset/Rig/Movers/Readouts/hop.inputs:value")});
    stage->GetAttributeAtPath(finalViaHop).SetConnections({relay.GetPath()});
    CHECK(evaluator.Evaluate(UsdTimeCode(3.0)).valid);
    size_t hops = 0;
    for (const RigExecPhasedConnection &connection :
         evaluator.GetPhasedConnections()) {
        if (connection.consumer == finalViaHop) {
            hops = connection.hops.size();
        }
    }
    CHECK(hops == 3);
    CHECK(evaluator.GetPhasedConnections().size() == 4);
    CHECK(!RigExecChainSampleBindingsStillCurrent(bound, evaluator));
}

struct _BlinkRigOptions {
    // The channel authored at 0.2; false leaves it without a value.
    bool authored = true;
    // The lid control reading it.
    bool lid = true;
    // A Gain doubling the channel before the clamp, read at its checkpoint
    // by a third readout chain and, with the lid, by the lid's tz.
    bool gain = false;
};

// The blink on the tiny rig: a float channel authored at 0.2 and clamped to
// [0, 1], read undeclared and at `final` by readout chains and by a lid
// control's avars (tx at the base, ty at `final`).
UsdStageRefPtr
MakeBlinkRig(const _BlinkRigOptions &options = _BlinkRigOptions())
{
    UsdStageRefPtr stage = MakeTinyRig();
    const UsdAttribute blink =
        stage->DefinePrim(SdfPath("/Asset/Rig/Channels/Face"), TfToken("Scope"))
            .CreateAttribute(TfToken("rigExec:blink"),
                             SdfValueTypeNames->Float);
    if (options.authored) {
        blink.Set(0.2f);
    }
    const auto mover = [&](const std::string &path, const char *operation,
                           const SdfPath &target) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/" + path),
                              TfToken("RigExecFloatMathMover"));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(operation));
        prim.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    const UsdPrim clamp = mover("ClampBlink", "clamp", blink.GetPath());
    clamp.CreateAttribute(TfToken("inputs:min"), SdfValueTypeNames->Float)
        .Set(0.0f);
    clamp.CreateAttribute(TfToken("inputs:max"), SdfValueTypeNames->Float)
        .Set(1.0f);
    // A nested mover revises before its parent: Gain, then the clamp.
    const char *const gainPath = "/Asset/Rig/Movers/ClampBlink/Gain";
    if (options.gain) {
        mover("ClampBlink/Gain", "multiply", blink.GetPath())
            .CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float)
            .Set(2.0f);
    }
    const UsdPrim channels = stage->DefinePrim(
        SdfPath("/Asset/Rig/Channels/Readouts"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Readouts"), TfToken("Scope"));
    std::vector<std::pair<const char *, const char *>> readouts = {
        {"blinkBase", nullptr}, {"blinkFinal", "final"}};
    if (options.gain) {
        readouts.emplace_back("blinkCheckpoint", gainPath);
    }
    for (const auto &[name, phase] : readouts) {
        const UsdAttribute target = channels.CreateAttribute(
            TfToken(std::string("rigExec:") + name), SdfValueTypeNames->Float);
        target.Set(0.0f);
        const UsdAttribute value =
            mover(std::string("Readouts/") + name, "add", target.GetPath())
                .CreateAttribute(TfToken("inputs:value"),
                                 SdfValueTypeNames->Float);
        value.SetConnections({blink.GetPath()});
        if (phase) {
            value.SetMetadata(TfToken("rigExecReadPhase"), std::string(phase));
        }
    }
    if (options.lid) {
        const UsdPrim lid = stage->DefinePrim(SdfPath("/Asset/Rig/Lid"),
                                              TfToken("RigExecControl"));
        lid.GetAttribute(TfToken("avars:tx")).SetConnections({blink.GetPath()});
        const UsdAttribute ty = lid.GetAttribute(TfToken("avars:ty"));
        ty.SetConnections({blink.GetPath()});
        ty.SetMetadata(TfToken("rigExecReadPhase"), std::string("final"));
        if (options.gain) {
            const UsdAttribute tz = lid.GetAttribute(TfToken("avars:tz"));
            tz.SetConnections({blink.GetPath()});
            tz.SetMetadata(TfToken("rigExecReadPhase"), std::string(gainPath));
        }
    }
    return stage;
}

// The blink dragged to 1.4 warms bit-identically to live, with the base
// readers on 1.4 and the final readers on 1.0; authored at 1.4 and
// released, it warms bit-identically again and reads, live, exactly what
// the drag read.
void
TestBlinkDragWarmsAsReleased()
{
    UsdStageRefPtr stage = MakeBlinkRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.GetSkippedOperations().empty());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    RigExecCancellationSource cancellation;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;

    const SdfPath blink("/Asset/Rig/Channels/Face.rigExec:blink");
    const RigExecValueOverride drag{blink.GetPrimPath(), TfToken(),
                                    blink.GetNameToken(), VtValue(1.4f)};
    evaluator.SetInteractiveOverrides({drag});
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs dragged3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                   &dragged3, &error));
    CHECK(!dragged3.HasChainResolvedInputs());
    const RigExecRigPose warmed = RunWarmingJob(
        &evaluator, rig, frozen, dragged3, &cancellation, nullptr);
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(3.0));
    CheckPosesBitIdentical("blink drag", live, warmed);
    CheckJobAccepted("blink drag", dragged3, warmed);
    CHECK(_ReadoutOf(live, "blinkBase") == 1.4f);
    CHECK(_ReadoutOf(live, "blinkFinal") == 1.0f);
    const auto lid =
        ReadFrame(live).controlFrames.find(SdfPath("/Asset/Rig/Lid"));
    CHECK(lid != ReadFrame(live).controlFrames.end() &&
          lid->second.points[0] == GfVec3d(double(1.4f), 1.0, 0.0));
    evaluator.SetInteractiveOverrides({});

    // Frozen after frame 2 again, so the warmed and the live frame 3 share
    // a history.
    stage->GetAttributeAtPath(blink).Set(1.4f);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs released3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &released3,
                                   &error));
    const RigExecRigPose warmedReleased = RunWarmingJob(
        &evaluator, rig, frozen, released3, &cancellation, nullptr);
    const RigExecRigPose liveReleased = evaluator.Evaluate(UsdTimeCode(3.0));
    CheckPosesBitIdentical("blink released", liveReleased, warmedReleased);
    CheckJobAccepted("blink released", released3, warmedReleased);
    CheckSameReadings("blink released against the drag", live, liveReleased);
}

// The frozen sampler's own copy of the base rule, at its edges, each warmed
// bit-identically to live at frame 3 (frozen after frame 2): with nothing
// authored a drag of 0.5 is the base, so the chain runs and its result
// travels with the vector (undragged frames fail: no base); a NaN drag
// fails the frame live and declines the job; with a Gain before the clamp,
// a drag of 0.75 reads 0.75 at the base, 1.5 at Gain's checkpoint and 1.0
// at `final`; and a double drag of 1.4 reads what the float 1.4 reads.
void
TestBlinkDragEdgesWarmBitIdentical()
{
    const SdfPath rig("/Asset/Rig");
    const SdfPath blink("/Asset/Rig/Channels/Face.rigExec:blink");
    struct Warmed {
        RigExecRigPose live;
        RigExecRigPose warmed;
        RigExecFrameInputs inputs;
        RigExecFrozenRunnerVerdict verdict;
    };
    const auto warm = [&](const char *what, const _BlinkRigOptions &options,
                          const VtValue &value, bool valid = true) {
        Warmed out;
        UsdStageRefPtr stage = MakeBlinkRig(options);
        RigExecRigEvaluator evaluator(stage, rig);
        std::vector<std::string> errors;
        CHECK(evaluator.Compile(&errors));
        CHECK(evaluator.GetSkippedOperations().empty());
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid == options.authored);
        CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid == options.authored);
        RigExecCancellationSource cancellation;
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        const RigExecValueOverride drag{blink.GetPrimPath(), TfToken(),
                                        blink.GetNameToken(), value};
        evaluator.SetInteractiveOverrides({drag});
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                       &out.inputs, &error));
        CHECK(!out.inputs.HasChainResolvedInputs());
        out.warmed = RunWarmingJob(&evaluator, rig, frozen, out.inputs,
                                   &cancellation, nullptr, &out.verdict);
        out.live = evaluator.Evaluate(UsdTimeCode(3.0));
        if (!valid) {
            CHECK(!out.live.valid);
            CHECK(RigExecFrozenFailedInTheWorker(out.warmed, out.verdict,
                                                 out.live));
            return out;
        }
        CHECK(out.live.valid);
        CheckPosesBitIdentical(what, out.live, out.warmed);
        CheckJobAccepted(what, out.inputs, out.warmed);
        return out;
    };
    const auto lidAt = [](const RigExecRigPose &pose) {
        const auto lid =
            ReadFrame(pose).controlFrames.find(SdfPath("/Asset/Rig/Lid"));
        return lid == ReadFrame(pose).controlFrames.end()
                   ? GfVec3d(-1.0)
                   : GfVec3d(lid->second.points[0]);
    };

    _BlinkRigOptions unauthored;
    unauthored.authored = false;
    const Warmed drawn =
        warm("blink drag, nothing authored", unauthored, VtValue(0.5f));
    CHECK(_ReadoutOf(drawn.live, "blinkBase") == 0.5f);
    CHECK(_ReadoutOf(drawn.live, "blinkFinal") == 0.5f);
    CHECK(lidAt(drawn.live) == GfVec3d(0.5, 0.5, 0.0));
    const auto computed = ReadFrame(drawn.warmed).movedProperties.find(blink);
    CHECK(computed != ReadFrame(drawn.warmed).movedProperties.end() &&
          computed->second == VtValue(0.5f));

    _BlinkRigOptions noLid;
    noLid.lid = false;
    const Warmed failed =
        warm("blink NaN drag", noLid, VtValue(std::nanf("")), false);
    CHECK(failed.live.diagnostics ==
          std::vector<std::string>(
              {"diag /Asset/Rig/Movers/ClampBlink: property chain " +
                   blink.GetString() + ": authored base is not finite",
               "native program did not complete generation"}));

    _BlinkRigOptions gained;
    gained.gain = true;
    const Warmed checkpoint =
        warm("blink drag, Gain then clamp", gained, VtValue(0.75f));
    CHECK(_ReadoutOf(checkpoint.live, "blinkBase") == 0.75f);
    CHECK(_ReadoutOf(checkpoint.live, "blinkCheckpoint") == 1.5f);
    CHECK(_ReadoutOf(checkpoint.live, "blinkFinal") == 1.0f);
    CHECK(lidAt(checkpoint.live) == GfVec3d(0.75, 1.0, 1.5));

    const Warmed asFloat =
        warm("blink float drag", _BlinkRigOptions(), VtValue(1.4f));
    const Warmed asDouble =
        warm("blink double drag", _BlinkRigOptions(), VtValue(1.4));
    CheckSameReadings("blink double drag against the float drag", asFloat.live,
                      asDouble.live);
}

// A bound property envelope is a one-element producer field. A detached
// warming job consumes its sampled inputs and matches the weighted live
// value; removing the binding still recovers the full-strength chain.
void
TestAPropertyEnvelopeFreezes()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const UsdPrim weight = stage->DefinePrim(SdfPath("/Asset/Rig/Weights/W"),
                                             TfToken("RigExecStaticWeight"));
    weight.CreateRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({SdfPath("/Asset/Rig/AlongX.avars:tx")});
    weight
        .CreateAttribute(TfToken("rigExec:representation"),
                         SdfValueTypeNames->Token)
        .Set(TfToken("constant"));
    weight
        .CreateAttribute(TfToken("rigExec:defaultWeight"),
                         SdfValueTypeNames->Float)
        .Set(0.5f);
    stage->GetPrimAtPath(SdfPath("/Asset/Rig/Movers/TxGain"))
        .CreateRelationship(TfToken("rigExec:weightObject"))
        .SetTargets({weight.GetPath()});

    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecChainSampleBindings bound;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound, &error));
    CHECK(bound.chains.size() == 1);
    CHECK(bound.chains[0].revisions.size() == 1);
    CHECK(bound.chains[0].revisions[0].weightObjects.size() == 1);

    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at2;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &at2, &error));
    CHECK(!at2.HasChainResolvedInputs());

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    RigExecCancellationSource cancellation;
    if (frozen) {
        CHECK(frozen->program->weightFields.size() == 1);
        if (frozen->program->weightFields.size() == 1) {
            const auto &field = frozen->program->weightFields.front();
            CHECK(field.form ==
                  RigExecBakedProgramImpl::WeightField::Form::EnvelopeProperty);
            CHECK(field.ok && field.count == 1);
            CHECK(field.values == std::vector<float>{0.5f});
        }
        RigExecFrameInputs at3;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                       &at3, &error));
        CHECK(!at3.HasChainResolvedInputs());
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
        CheckJobAccepted("bound envelope warmed frame 3", at3, warmed);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(3.0));
        CheckPosesBitIdentical("bound envelope frame 3", live, warmed);
        // The FloatMath channel narrows the authored 10.3 double to float:
        // 10.300000190734863 * 1.5 rounds to 15.450000762939453.
        // Blending halfway rounds to exactly 12.875 before widening to double.
        const SdfPath target("/Asset/Rig/AlongX.avars:tx");
        for (const auto *pose : {&live, &warmed}) {
            const auto value = ReadFrame(*pose).movedProperties.find(target);
            CHECK(value != ReadFrame(*pose).movedProperties.end());
            if (value != ReadFrame(*pose).movedProperties.end()) {
                CHECK(value->second.IsHolding<double>());
                if (value->second.IsHolding<double>())
                    CHECK(value->second.UncheckedGet<double>() == 12.875);
            }
        }
    }

    CHECK(stage->GetPrimAtPath(SdfPath("/Asset/Rig/Movers/TxGain"))
              .GetRelationship(TfToken("rigExec:weightObject"))
              .SetTargets({}));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    RigExecFrameInputs unbound;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &unbound, &error));
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, frozen, unbound, &cancellation, nullptr);
    CheckJobAccepted("unbound envelope warmed frame 2", unbound, warmed);
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(2.0));
    CheckPosesBitIdentical("unbound envelope frame 2", live, warmed);
}

// testRigExecArm's phase rig (_PhaseRig there): one dial at 0.45, revised
// by Gain (x2) and then Limit (clamp to 0.6), read by readout movers at
// every phase rule, in kFrozenPhaseReadouts order:
//   Undeclared       no metadata                        0.45
//   Final            `final`                            0.6
//   Hop              `base`                             0.45
//   FinalViaHop      `final`, through Hop's input       0.6
//   FinalHop         `final`                            0.6
//   BaseViaFinalHop  no metadata, through FinalHop's    0.45
//   Checkpoint       Gain's path                        0.9
//   LastCheckpoint   Limit's path, the last revision    0.6
const char *const kFrozenPhaseReadouts[] = {
    "Undeclared", "Final",           "Hop",        "FinalViaHop",
    "FinalHop",   "BaseViaFinalHop", "Checkpoint", "LastCheckpoint"};

UsdStageRefPtr
MakeFrozenPhaseRig()
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Xform"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Readouts"), TfToken("Scope"));
    const UsdAttribute dial =
        stage->DefinePrim(SdfPath("/Asset/Rig/Channels/Dial"), TfToken("Scope"))
            .CreateAttribute(TfToken("rigExec:amount"),
                             SdfValueTypeNames->Float);
    dial.Set(0.45f);
    const auto mover = [&](const std::string &path, const char *operation,
                           const SdfPath &target) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/" + path),
                              TfToken("RigExecFloatMathMover"));
        CHECK(prim.ApplyAPI(TfToken("RigExecMoverAPI")));
        prim.CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(operation));
        prim.CreateRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    const UsdPrim limit = mover("Limit", "clamp", dial.GetPath());
    limit.CreateAttribute(TfToken("inputs:min"), SdfValueTypeNames->Float)
        .Set(0.0f);
    limit.CreateAttribute(TfToken("inputs:max"), SdfValueTypeNames->Float)
        .Set(0.6f);
    mover("Limit/Gain", "multiply", dial.GetPath())
        .CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float)
        .Set(2.0f);
    const UsdPrim readouts = stage->DefinePrim(
        SdfPath("/Asset/Rig/Channels/Readouts"), TfToken("Scope"));
    const auto readout = [&](const char *name, const SdfPath &source,
                             const char *phase) {
        const UsdAttribute channel = readouts.CreateAttribute(
            TfToken(std::string("rigExec:") + name), SdfValueTypeNames->Float);
        channel.Set(0.0f);
        const UsdAttribute value =
            mover(std::string("Readouts/") + name, "add", channel.GetPath())
                .CreateAttribute(TfToken("inputs:value"),
                                 SdfValueTypeNames->Float);
        value.SetConnections({source});
        if (phase) {
            value.SetMetadata(TfToken("rigExecReadPhase"), std::string(phase));
        }
    };
    const SdfPath hop("/Asset/Rig/Movers/Readouts/Hop.inputs:value");
    const SdfPath finalHop("/Asset/Rig/Movers/Readouts/FinalHop.inputs:value");
    readout("Undeclared", dial.GetPath(), nullptr);
    readout("Final", dial.GetPath(), "final");
    readout("Hop", dial.GetPath(), "base");
    readout("FinalViaHop", hop, "final");
    readout("FinalHop", dial.GetPath(), "final");
    readout("BaseViaFinalHop", finalHop, nullptr);
    readout("Checkpoint", dial.GetPath(), "/Asset/Rig/Movers/Limit/Gain");
    readout("LastCheckpoint", dial.GetPath(), "/Asset/Rig/Movers/Limit");
    return stage;
}

bool
FrozenPhaseReadoutsAre(const char *what, const RigExecRigPose &pose,
                       const std::vector<float> &expected)
{
    bool same = pose.valid;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto it = ReadFrame(pose).movedProperties.find(
            SdfPath(std::string("/Asset/Rig/Channels/Readouts.rigExec:") +
                    kFrozenPhaseReadouts[i]));
        const float got = it != ReadFrame(pose).movedProperties.end() &&
                                  it->second.IsHolding<float>()
                              ? it->second.UncheckedGet<float>()
                              : -1.0f;
        if (std::abs(got - expected[i]) > 1e-6f) {
            std::printf("  %s: %s reads %.9g, expected %.9g\n", what,
                        kFrozenPhaseReadouts[i], double(got),
                        double(expected[i]));
            same = false;
        }
    }
    return same;
}

// testRigExecArm's TestPhasedReadDragRules, through the worker: each drag
// rule warms bit-identically to live, the job is accepted (no stale chain
// sample, a pose returned), and the warmed readouts are the rule's. Each
// case is frozen from live's run under the case before it, so the worker's
// property operation values start from another drag's versions and re-runs what moved.
void
TestPhasedReadDragRulesFrozen()
{
    const auto drag = [](const char *prim, const char *attribute, float value) {
        return RigExecValueOverride{SdfPath(prim), TfToken(),
                                    TfToken(attribute), VtValue(value)};
    };
    const std::vector<float> undragged = {0.45f, 0.6f,  0.45f, 0.6f,
                                          0.6f,  0.45f, 0.9f,  0.6f};
    struct Case {
        const char *what;
        std::vector<RigExecValueOverride> overrides;
        std::vector<float> readouts;
    };
    const Case cases[] = {
        {"undragged", {}, undragged},
        // A recorded reader's own input, which FinalViaHop's walk passes.
        {"drag on Hop",
         {drag("/Asset/Rig/Movers/Readouts/Hop", "inputs:value", 0.125f)},
         {0.45f, 0.6f, 0.125f, 0.125f, 0.6f, 0.45f, 0.9f, 0.6f}},
        // An unrecorded hop: the base reader through it stands aside.
        {"drag on FinalHop",
         {drag("/Asset/Rig/Movers/Readouts/FinalHop", "inputs:value", 0.375f)},
         {0.45f, 0.6f, 0.45f, 0.6f, 0.375f, 0.375f, 0.9f, 0.6f}},
        // The target: the drag is the base.
        {"drag on the dial",
         {drag("/Asset/Rig/Channels/Dial", "rigExec:amount", 0.25f)},
         {0.25f, 0.5f, 0.25f, 0.5f, 0.5f, 0.25f, 0.5f, 0.5f}},
        {"lifted", {}, undragged},
    };
    const UsdStageRefPtr stage = MakeFrozenPhaseRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.GetSkippedOperations().empty());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    RigExecCancellationSource cancellation;
    const UsdTimeCode time(2.0);
    for (const Case &c : cases) {
        evaluator.SetInteractiveOverrides(c.overrides);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", c.what, error.c_str());
            continue;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, time, c.overrides, &inputs,
                                       &error));
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, inputs, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(time);
        CHECK(live.valid);
        CheckPosesBitIdentical(c.what, live, warmed);
        CheckJobAccepted(c.what, inputs, warmed);
        CHECK(FrozenPhaseReadoutsAre(c.what, warmed, c.readouts));
    }
    evaluator.SetInteractiveOverrides({});
}

// A control whose tx (authored \p tx, static) a clamp revises to at most
// 0.5 after a gain multiplies it by \p factor, or by 0.5 x t at frames 1-4
// when \p animatedFactor: tx is a chain target and the head of tx's own
// avar binding, which reads the chain's result.
UsdStageRefPtr
MakeClampedChainRig(double tx, bool animatedFactor)
{
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"), TfToken("RigExecControl"))
        .GetAttribute(TfToken("avars:tx"))
        .Set(tx);
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));
    const SdfPath target("/Asset/Rig/AlongX.avars:tx");
    const auto mover = [&](const std::string &path, const char *operation) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath("/Asset/Rig/Movers/" + path),
                              TfToken("RigExecFloatMathMover"));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken(operation));
        prim.GetRelationship(TfToken("rigExec:moves")).SetTargets({target});
        return prim;
    };
    const UsdPrim limit = mover("Limit", "clamp");
    limit.CreateAttribute(TfToken("inputs:min"), SdfValueTypeNames->Float)
        .Set(0.0f);
    limit.CreateAttribute(TfToken("inputs:max"), SdfValueTypeNames->Float)
        .Set(0.5f);
    const UsdAttribute factor =
        mover("Limit/Gain", "multiply")
            .CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float);
    if (animatedFactor) {
        for (int t = 1; t <= 4; ++t) {
            factor.Set(0.5f * float(t), UsdTimeCode(double(t)));
        }
    } else {
        factor.Set(2.0f);
    }
    return stage;
}

// \p inputs less the head-leaf samples and their constant table: the
// vector a sampler without them would produce, whose digest is what the
// frame cache keyed on before.
RigExecFrameInputs
WithoutHeadLeaves(const RigExecFrameInputs &inputs,
                  const SdfPath &rawAlias = SdfPath())
{
    RigExecFrameInputs out = inputs;
    out.headLeafConstants.reset();
    out.values.clear();
    for (const RigExecSampledInput &sample : inputs.values) {
        if (sample.path.GetName().rfind("frozenChain", 0) != 0 &&
            sample.path != rawAlias) {
            out.values.push_back(sample);
        }
    }
    return out;
}

// A chain target's own value samples at its synthetic key, as authored,
// and a reader whose head is that target (tx's avar binding) samples
// nothing: the worker resolves it to the chain's result. Two jobs whose
// targets differ only in the authored value, which the clamp folds to one
// result, have different digests -- the own value moves them -- and each
// serves a pose equal to live. The provider source pool transports the same
// authored target at its raw alias while a provider step reads it (Build
// prunes an avar's provider leaf, which no step reads). Removing both
// source routes leaves equal states because the clamp produces equal poses.
void
TestAChainTargetOwnValueKeyIsDistinct()
{
    const SdfPath rig("/Asset/Rig");
    const SdfPath txPath("/Asset/Rig/AlongX.avars:tx");
    const SdfPath ownKey("/Asset/Rig/AlongX.frozenChainOwn:avars:tx");
    const SdfPath rawOwnKey("/Asset/Rig/AlongX.rigExec:providerRaw:avars:tx");
    struct Job {
        RigExecFrameInputs inputs;
        RigExecRigPose live, warmed;
    };
    const auto warm = [&](double tx) {
        Job job;
        const UsdStageRefPtr stage = MakeClampedChainRig(tx, false);
        RigExecRigEvaluator evaluator(stage, rig);
        std::vector<std::string> errors;
        CHECK(evaluator.Compile(&errors));
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL own-value key: freeze refused: %s\n",
                        error.c_str());
            return job;
        }
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {},
                                       &job.inputs, &error));
        RigExecCancellationSource cancellation;
        job.warmed = RunWarmingJob(&evaluator, rig, frozen, job.inputs,
                                   &cancellation, nullptr);
        job.live = evaluator.Evaluate(UsdTimeCode(3.0));
        CHECK(job.live.valid);
        CheckPosesBitIdentical("own-value key", job.live, job.warmed);
        CheckJobAccepted("own-value key", job.inputs, job.warmed);
        return job;
    };
    const Job three = warm(3.0);
    const Job four = warm(4.0);
    for (const Job *job : {&three, &four}) {
        CHECK(job->inputs.Find(txPath) == nullptr);
        const auto reader = ReadFrame(job->warmed).movedProperties.find(txPath);
        CHECK(reader != ReadFrame(job->warmed).movedProperties.end() &&
              reader->second.IsHolding<double>() &&
              reader->second.UncheckedGet<double>() == 0.5);
    }
    const VtValue *own3 = three.inputs.Find(ownKey);
    const VtValue *own4 = four.inputs.Find(ownKey);
    CHECK(own3 != nullptr && own3->IsHolding<double>() &&
          own3->Get<double>() == 3.0);
    CHECK(own4 != nullptr && own4->IsHolding<double>() &&
          own4->Get<double>() == 4.0);
    const VtValue *raw3 = three.inputs.Find(rawOwnKey);
    const VtValue *raw4 = four.inputs.Find(rawOwnKey);
    CHECK((raw3 == nullptr) == (raw4 == nullptr));
    CHECK(raw3 == nullptr ||
          (raw3->IsHolding<double>() && raw3->Get<double>() == 3.0));
    CHECK(raw4 == nullptr ||
          (raw4->IsHolding<double>() && raw4->Get<double>() == 4.0));
    CHECK(RigExecFrozenControlDigest(three.inputs) !=
          RigExecFrozenControlDigest(four.inputs));
    CHECK(RigExecControlStateDigest(three.inputs, {}) !=
          RigExecControlStateDigest(four.inputs, {}));
    CheckSameReadings("own-value key: equal results", three.live, four.live);
    // Normalize only the head leaves and this controlled target's raw alias.
    CHECK(RigExecControlStateDigest(WithoutHeadLeaves(three.inputs, rawOwnKey),
                                    {}) ==
          RigExecControlStateDigest(WithoutHeadLeaves(four.inputs, rawOwnKey),
                                    {}));
}

// Two frames that differ only in a chain mover's own animated inputs:value,
// whose effect the clamp folds away, have different control digests: the
// factor is a head-leaf sample. Without the head leaves they collide (the
// pre-existing gap, harmless here because the poses are equal), which the
// last check pins so a sampler that dropped the leaves is caught.
void
TestAChainMoverInputMovesTheDigest()
{
    const SdfPath rig("/Asset/Rig");
    const UsdStageRefPtr stage = MakeClampedChainRig(3.0, true);
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("FAIL chain mover input digest: freeze refused: %s\n",
                    error.c_str());
        return;
    }
    RigExecCancellationSource cancellation;
    RigExecFrameInputs at3, at4;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &at3,
                                   &error));
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), {}, &at4,
                                   &error));
    const SdfPath factorKey(
        "/Asset/Rig/Movers/Limit/Gain.frozenChainHop:inputs:value");
    const VtValue *factor3 = at3.Find(factorKey);
    const VtValue *factor4 = at4.Find(factorKey);
    CHECK(factor3 != nullptr && factor3->IsHolding<float>() &&
          factor3->Get<float>() == 1.5f);
    CHECK(factor4 != nullptr && factor4->IsHolding<float>() &&
          factor4->Get<float>() == 2.0f);
    CHECK(RigExecControlStateDigest(at3, {}) !=
          RigExecControlStateDigest(at4, {}));
    CHECK(RigExecFrozenControlDigest(at3) != RigExecFrozenControlDigest(at4));
    CHECK(RigExecControlStateDigest(WithoutHeadLeaves(at3), {}) ==
          RigExecControlStateDigest(WithoutHeadLeaves(at4), {}));
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CheckPosesBitIdentical("chain mover input, frame 3", live3, warmed3);
    CheckJobAccepted("chain mover input, frame 3", at3, warmed3);
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CheckPosesBitIdentical("chain mover input, frame 4", live4, warmed4);
    CheckJobAccepted("chain mover input, frame 4", at4, warmed4);
    CheckSameReadings("chain mover input: equal results", live3, live4);
}

// The session-pinned route samples exactly what a fresh bind samples: same
// values, same stale marks, same transported results and lines, same
// digest -- at an unrun frame and under a drag alike.
void
TestSessionBindingsMatchFreshBind()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));
    CHECK(!pinned.chains.empty());

    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    for (int arm = 0; arm < 2; ++arm) {
        const std::vector<RigExecValueOverride> overrides =
            arm == 0 ? std::vector<RigExecValueOverride>{}
                     : std::vector<RigExecValueOverride>{drag};
        RigExecFrameInputs fresh, session;
        std::string error;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), overrides,
                                       &fresh, &error));
        CHECK(RigExecSampleFrameInputsWithChainBindings(
            evaluator, UsdTimeCode(3.0), overrides, pinned, &session, &error));
        CHECK(fresh.values.size() == session.values.size());
        for (size_t i = 0; i < fresh.values.size(); ++i) {
            CHECK(fresh.values[i].path == session.values[i].path);
            CHECK(fresh.values[i].hasValue == session.values[i].hasValue);
            CHECK(fresh.values[i].viaChain == session.values[i].viaChain);
            CHECK(fresh.values[i].value == session.values[i].value);
        }
        CHECK(RigExecFrozenControlDigest(fresh) ==
              RigExecFrozenControlDigest(session));
    }

    // Stale pins fail the pinned route instead of sampling through them.
    stage
        ->GetAttributeAtPath(
            SdfPath("/Asset/Rig/Movers/TxGain.inputs:defaultWeight"))
        .Set(0.5f);
    CHECK(!RigExecChainSampleBindingsStillCurrent(pinned, evaluator));
    RigExecFrameInputs refused;
    std::string error;
    CHECK(!RigExecSampleFrameInputsWithChainBindings(
        evaluator, UsdTimeCode(3.0), {}, pinned, &refused, &error));
    CHECK(!error.empty());
}

// The burst cache samples elementwise-identical vectors to the plain
// pinned sampler: the same paths in the same order, the same values and
// flags, the same chain results and diagnostics -- plus the route marks
// the cached digest reads. One cache serves a four-frame burst per arm
// (no overrides, a held drag), on a chainless rig (mover and topology
// reads cache through the resolved route) and a chained one (chain bases
// cache through the stage route; refreshed reads stay fresh). Digests
// agree three ways: the frozen oracle, the plain control digest, and the
// cached control digest. A misclassified (varying-as-static) sample would
// serve frame 1's value at frame 3 and fail the elementwise check.
void
TestBurstCacheMatchesPinnedSampling()
{
    for (int rigArm = 0; rigArm < 2; ++rigArm) {
        UsdStageRefPtr stage = rigArm == 0 ? MakeTinyRig() : MakeChainedRig();
        if (rigArm == 0) {
            // A varying resolved read: animate the skin mover's default
            // weight, so the resolved memo path serves (and the
            // misclassification check below guards) genuinely differing
            // values. The other mover scalars and the topology stay
            // static and memoize.
            UsdAttribute weight = stage->GetAttributeAtPath(
                SdfPath("/Asset/Rig/Movers/Skin_0.inputs:defaultWeight"));
            CHECK(weight.IsValid());
            for (int t = 1; t <= 4; ++t) {
                CHECK(
                    weight.Set(0.5f + 0.1f * float(t), UsdTimeCode(double(t))));
            }
        } else {
            // A varying stage read: animate the mesh points the chain
            // base samples, so a varying-as-static misclassification
            // serves frame 1's base at frame 3 and fails below.
            UsdAttribute points =
                stage->GetAttributeAtPath(SdfPath("/Asset/Geom/Mesh_0.points"));
            CHECK(points.IsValid());
            for (int t = 1; t <= 4; ++t) {
                VtVec3fArray animated(kTinyPointCount);
                for (size_t i = 0; i < kTinyPointCount; ++i) {
                    animated[i] =
                        GfVec3f(float(i) * 0.5f + float(t), float(i) * -0.25f,
                                -float(i) * 0.125f);
                }
                CHECK(points.Set(animated, UsdTimeCode(double(t))));
            }
            // A second, static mesh and chain beside it: its base is served
            // from the shared table while the first chain's varies.
            const SdfPath meshPath("/Asset/Geom/Mesh_1");
            const UsdPrim mesh = stage->DefinePrim(meshPath, TfToken("Mesh"));
            VtVec3fArray still(kTinyPointCount);
            for (size_t i = 0; i < kTinyPointCount; ++i) {
                still[i] = GfVec3f(float(i) * 0.5f, float(i) * -0.25f,
                                   -float(i) * 0.125f);
            }
            mesh.GetAttribute(TfToken("points")).Set(still);
            const UsdPrim skin =
                stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Skin_1"),
                                  TfToken("RigExecSkinMover"));
            skin.ApplyAPI(TfToken("RigExecMoverAPI"));
            skin.GetRelationship(TfToken("rigExec:moves"))
                .SetTargets({meshPath.AppendProperty(TfToken("points"))});
            skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
            skin.CreateRelationship(TfToken("rigExec:influences"))
                .SetTargets({SdfPath("/Asset/Rig/AlongX"),
                             SdfPath("/Asset/Rig/AlongY")});
            skin.CreateAttribute(TfToken("rigExec:elementSize"),
                                 SdfValueTypeNames->Int)
                .Set(2);
            VtIntArray indices(kTinyPointCount * 2);
            for (size_t i = 0; i < kTinyPointCount; ++i) {
                indices[i * 2] = 0;
                indices[i * 2 + 1] = 1;
            }
            skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                                 SdfValueTypeNames->IntArray)
                .Set(indices);
            VtFloatArray weights(kTinyPointCount * 2);
            for (size_t i = 0; i < kTinyPointCount; ++i) {
                weights[i * 2] = 0.1f;
                weights[i * 2 + 1] = 0.9f;
            }
            skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                                 SdfValueTypeNames->FloatArray)
                .Set(weights);
        }
        const SdfPath rig("/Asset/Rig");
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile());
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

        RigExecChainSampleBindings pinned;
        CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));

        RigExecValueOverride drag;
        drag.prim = SdfPath("/Asset/Rig/AlongX");
        drag.attribute = TfToken("avars:tx");
        drag.value = VtValue(3.25);
        for (int arm = 0; arm < 2; ++arm) {
            const std::vector<RigExecValueOverride> overrides =
                arm == 0 ? std::vector<RigExecValueOverride>{}
                         : std::vector<RigExecValueOverride>{drag};
            RigExecBurstSampleCache cache;
            std::string error;
            CHECK(RigExecBuildBurstSampleCache(
                *evaluator.GetBakedProgram(), pinned, overrides,
                RigExecFrameCacheCompiledRigSignature(evaluator), &cache,
                &error));
            CHECK(cache.usable);
            for (int frame = 1; frame <= 4; ++frame) {
                const UsdTimeCode time = UsdTimeCode(double(frame));
                RigExecFrameInputs plain, burst;
                CHECK(RigExecSampleFrameInputsWithChainBindings(
                    evaluator, time, overrides, pinned, &plain, &error));
                CHECK(RigExecSampleFrameInputsWithBurstCache(
                    evaluator, time, overrides, &cache, &burst, &error));
                CHECK(plain.values.size() == burst.values.size());
                for (size_t i = 0; i < plain.values.size(); ++i) {
                    CHECK(plain.values[i].path == burst.values[i].path);
                    CHECK(plain.values[i].hasValue == burst.values[i].hasValue);
                    CHECK(plain.values[i].viaChain == burst.values[i].viaChain);
                    CHECK(plain.values[i].value == burst.values[i].value);
                }
                CHECK(RigExecFrozenControlDigest(plain) ==
                      RigExecFrozenControlDigest(burst));
                CHECK(RigExecControlStateDigest(plain, overrides) ==
                      RigExecControlStateDigestWithBurstCache(burst, overrides,
                                                              &cache));
                // A warmed frame keeps no more of its own than a live one:
                // both leave the static samples to the shared table.
                const size_t plainBytes = RigExecRetainedSourcesBytes(
                    RigExecCaptureRetainedState(plain, overrides, 0, 0, 0));
                const size_t burstBytes = RigExecRetainedSourcesBytes(
                    RigExecCaptureRetainedState(burst, overrides, 0, 0, 0));
                CHECK(burstBytes == plainBytes);
            }
            // The routing rules, pinned: the chainless rig caches mover
            // and topology reads through the resolved route; the chained
            // rig never memoizes refreshed reads under chains.
            CHECK(cache.staticResolved.empty() == (rigArm != 0));
        }
    }
}

// The burst route stays elementwise identical to the plain route on a rig
// with several visiting weight objects (examples/11_VolumeWeights.usda):
// per object, bindings then arrays, in table order on both routes. A
// bindings loop followed by an arrays loop emits the same SET in a
// different ORDER, which the tiny rig (one visiting object) cannot see.
void
TestVolumeWeightsBurstMatchesPlain(const std::string &examplesDir)
{
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/11_VolumeWeights.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    CHECK(B.weightObjects.size() >= 2);

    RigExecChainSampleBindings pinned;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
    RigExecBurstSampleCache cache;
    std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, noOverrides,
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    CHECK(cache.usable);
    for (double frame : {1012.0, 1048.0}) {
        const UsdTimeCode time(frame);
        RigExecFrameInputs plain, burst;
        CHECK(RigExecSampleFrameInputs(evaluator, time, noOverrides, &plain,
                                       &error));
        CHECK(RigExecSampleFrameInputsWithBurstCache(
            evaluator, time, noOverrides, &cache, &burst, &error));
        CHECK(plain.values.size() == burst.values.size());
        for (size_t i = 0; i < plain.values.size(); ++i) {
            CHECK(plain.values[i].path == burst.values[i].path);
            CHECK(plain.values[i].hasValue == burst.values[i].hasValue);
            CHECK(plain.values[i].viaChain == burst.values[i].viaChain);
            CHECK(plain.values[i].value == burst.values[i].value);
        }
        CHECK(plain.stageSeeds == burst.stageSeeds);
        CHECK(RigExecFrozenControlDigest(plain) ==
              RigExecFrozenControlDigest(burst));
        CHECK(RigExecControlStateDigest(plain, noOverrides) ==
              RigExecControlStateDigestWithBurstCache(burst, noOverrides,
                                                      &cache));
    }
}

// The paths of every volume slot the walk places (placedVolumes) of \p B.
static std::set<SdfPath>
PlacedVolumeSlots(const RigExecBakedProgramImpl &B)
{
    std::set<SdfPath> paths;
    for (size_t i = 0; i < B.placedVolumes.size() && i < B.paths.size(); ++i) {
        if (B.placedVolumes[i]) {
            paths.insert(B.paths[i]);
        }
    }
    return paths;
}

static std::set<SdfPath>
KeysOf(const rigExecTest::FrameDomain<RigExecFrameDomain::WeightFrame> &frames)
{
    std::set<SdfPath> keys;
    for (const auto &[path, frame] : frames) {
        keys.insert(path);
    }
    return keys;
}

// The clusters of every Base and Final VolumePlacements step, in program order.
static std::vector<int>
VolumePlacementsClusters(const RigExecBakedProgramImpl &B)
{
    std::vector<int> clusters;
    for (const RigExecBakedStep &step : B.steps) {
        if (RigExecBakedIdentityOf(B, step).kind ==
            RigExecBakedOpOriginKind::VolumePlacements) {
            clusters.push_back(step.cluster);
        }
    }
    return clusters;
}

static void
CheckWeightFramesEqual(
    const char *what, const char *path,
    const rigExecTest::FrameDomain<RigExecFrameDomain::WeightFrame> &live,
    const rigExecTest::FrameDomain<RigExecFrameDomain::WeightFrame> &frozen)
{
    if (frozen == live) {
        return;
    }
    std::printf("FAIL %s: %s publishes %zu weight frame(s), live %zu%s\n", what,
                path, frozen.size(), live.size(),
                KeysOf(frozen) == KeysOf(live) ? " (values differ)" : "");
    ++failures;
}

// A fresh workspace computes each typed placement once; its held repeat
// retains the published frames and skips every placement body.
static std::shared_ptr<const RigExecFrozenProgram>
CheckFrozenWeightFramesMatchLive(RigExecRigEvaluator *evaluator,
                                 const SdfPath &rig, UsdTimeCode time,
                                 const char *what)
{
    const auto live = evaluator->Evaluate(time);
    CHECK(live.valid && !ReadFrame(live).weightFrames.empty());
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator->GetBakedProgram());
    CHECK(KeysOf(ReadFrame(live).weightFrames) == PlacedVolumeSlots(B));
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(*evaluator, &frozen, &error));
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(*evaluator, time, {}, &inputs, &error));
    if (!frozen)
        return {};
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = evaluator->GetCompiledRigSignature();
    context.slotCount = evaluator->GetBakedProgram()->GetProviderCount();
    context.varyingInputCount = inputs.values.size();
    context.frozen = frozen.get();
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    context.workspace = workspace.get();
    std::set<size_t> placementSteps;
    for (size_t i = 0; i < B.steps.size(); ++i)
        if (RigExecBakedIdentityOf(B, B.steps[i]).kind ==
            RigExecBakedOpOriginKind::VolumePlacements)
            placementSteps.insert(i);
    CHECK(!placementSteps.empty());
    for (int repeat = 0; repeat < 2; ++repeat) {
        RigExecFrozenRunReport report;
        const auto pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        CHECK(report.ran && pose.valid);
        CheckWeightFramesEqual(what, "a held common-graph job",
                               ReadFrame(live).weightFrames,
                               ReadFrame(pose).weightFrames);
        std::set<size_t> ranPlacements;
        for (const auto &entry : report.region)
            if (entry.kind == "VolumePlacements") {
                CHECK(placementSteps.count(entry.step) == 1);
                CHECK(ranPlacements.insert(entry.step).second);
            }
        // Both jobs branch from a completed same-time snapshot.
        CHECK(ranPlacements.empty());
    }
    return frozen;
}
// Provider and frame-record matrices run as op nodes in the frozen job: a
// cold workspace runs every ProviderMatrix and FrameMatrix node and
// publishes live's pose bit for bit at animated frames.
void
TestFrozenSpaceMatrixOpsMatchLive(const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(
        examplesDir + "/../tests/fixtures/solver_checkpoint.usda");
    CHECK(stage);
    if (!stage)
        return;
    RigExecRigEvaluator evaluator(stage, SdfPath("/CheckpointAsset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<size_t> matrixSteps, recordSteps;
    for (size_t i = 0; i < B.steps.size(); ++i) {
        const RigExecBakedOpOriginKind kind =
            RigExecBakedIdentityOf(B, B.steps[i]).kind;
        if (kind == RigExecBakedOpOriginKind::ProviderMatrix ||
            kind == RigExecBakedOpOriginKind::FrameMatrix) {
            CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
            (kind == RigExecBakedOpOriginKind::ProviderMatrix ? matrixSteps
                                                              : recordSteps)
                .insert(i);
        }
    }
    CHECK(!matrixSteps.empty() && !recordSteps.empty());
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    for (const double frame : {3.0, 6.0}) {
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        if (evaluator.GetSolverGuidesEnabled())
            context.flags |= kRigExecFrozenSolverGuidesEnabled;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        size_t matrices = 0, records = 0;
        for (const auto &entry : report.region) {
            if (entry.kind == "ProviderMatrix") {
                CHECK(matrixSteps.count(entry.step) == 1);
                ++matrices;
            } else if (entry.kind == "FrameMatrix") {
                CHECK(recordSteps.count(entry.step) == 1);
                ++records;
            }
        }
        CHECK(matrices == matrixSteps.size() && records == recordSteps.size());
        CHECK(live.valid && pose.valid);
        CheckPosesBitIdentical("frozen provider and frame-record matrices",
                               live, pose);
    }
}

// Provider arithmetic and affine expressions run as op nodes in the frozen
// job: with a time-sampled default offset, the provider ops it reaches run
// in the frozen region and publish live's pose bit for bit.
void
TestFrozenProviderOpsMatchLive(const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(
        examplesDir + "/../tests/fixtures/solver_checkpoint.usda");
    CHECK(stage);
    if (!stage)
        return;
    const UsdAttribute offset =
        stage
            ->GetPrimAtPath(
                SdfPath("/CheckpointAsset/Rig/Controls/FkHip/FkKnee"))
            .CreateAttribute(TfToken("default:tx"), SdfValueTypeNames->Double);
    CHECK(offset.Set(0.0, UsdTimeCode(1.0)) &&
          offset.Set(2.0, UsdTimeCode(9.0)));
    RigExecRigEvaluator evaluator(stage, SdfPath("/CheckpointAsset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<size_t> opSteps;
    for (size_t i = 0; i < B.steps.size(); ++i)
        if (RigExecBakedProviderOpOf(B, B.steps[i]) >= 0) {
            CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
            CHECK(RigExecBakedIdentityOf(B, B.steps[i]).kind ==
                  RigExecBakedOpOriginKind::SpaceExpression);
            opSteps.insert(i);
        }
    CHECK(!opSteps.empty());
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    for (const double frame : {3.0, 6.0}) {
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        if (evaluator.GetSolverGuidesEnabled())
            context.flags |= kRigExecFrozenSolverGuidesEnabled;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        size_t ran = 0;
        for (const auto &entry : report.region)
            ran += opSteps.count(entry.step);
        CHECK(ran > 0);
        CHECK(live.valid && pose.valid);
        CheckPosesBitIdentical("frozen provider ops", live, pose);
    }
}

// A provider value's answer (an Attribute's authored value or connection,
// a sampled attribute, a bridge) runs as a ProviderSelect op node in the
// frozen job and publishes live's pose bit for bit, at animated frames and
// under a drag of the sampled default offset.
void
TestFrozenProviderAnswersMatchLive(const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(
        examplesDir + "/../tests/fixtures/solver_checkpoint.usda");
    CHECK(stage);
    if (!stage)
        return;
    const SdfPath knee("/CheckpointAsset/Rig/Controls/FkHip/FkKnee");
    const UsdAttribute offset = stage->GetPrimAtPath(knee).CreateAttribute(
        TfToken("default:tx"), SdfValueTypeNames->Double);
    CHECK(offset.Set(0.0, UsdTimeCode(1.0)) &&
          offset.Set(2.0, UsdTimeCode(9.0)));
    RigExecRigEvaluator evaluator(stage, SdfPath("/CheckpointAsset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<size_t> answerSteps;
    for (size_t i = 0; i < B.steps.size(); ++i)
        if (B.steps[i].kind == RigExecBakedStepKind::OpNode &&
            RigExecBakedProviderOpOf(B, B.steps[i]) < 0 &&
            RigExecBakedIdentityOf(B, B.steps[i]).kind ==
                RigExecBakedOpOriginKind::SpaceExpression)
            answerSteps.insert(i);
    CHECK(!answerSteps.empty());
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    const auto run = [&](double frame, const char *what,
                         const std::vector<RigExecValueOverride> &drags) {
        evaluator.SetInteractiveOverrides(drags);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), drags,
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        if (evaluator.GetSolverGuidesEnabled())
            context.flags |= kRigExecFrozenSolverGuidesEnabled;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        evaluator.SetInteractiveOverrides({});
        size_t ran = 0;
        for (const auto &entry : report.region)
            ran += answerSteps.count(entry.step);
        if (ran == 0) {
            std::printf("FAIL %s: the frozen job ran no provider answer\n",
                        what);
            ++failures;
        }
        CHECK(live.valid && pose.valid);
        CheckPosesBitIdentical(what, live, pose);
    };
    for (const double frame : {3.0, 6.0})
        run(frame, "frozen provider answers", {});
    RigExecValueOverride drag;
    drag.prim = knee;
    drag.attribute = TfToken("default:tx");
    drag.value = VtValue(1.5);
    run(6.0, "frozen provider answers under a drag", {drag});
}

// Weight packets run as op nodes in the frozen job: a cold workspace runs
// every packet node and publishes live's pose bit for bit, at animated
// frames and under a drag of a combine's strength; a non-finite strength
// stops the frame with the same error live reports.
void
TestFrozenWeightPacketOpsMatchLive(const std::string &examplesDir)
{
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/11_VolumeWeights.usda");
    CHECK(stage);
    if (!stage)
        return;
    const SdfPath rig("/VolumeAsset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<size_t> packetSteps;
    for (size_t i = 0; i < B.steps.size(); ++i)
        if (RigExecBakedIdentityOf(B, B.steps[i]).kind ==
            RigExecBakedOpOriginKind::WeightPacket) {
            CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
            packetSteps.insert(i);
        }
    CHECK(packetSteps.size() >= 3);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    RigExecValueOverride strength;
    strength.prim = SdfPath("/VolumeAsset/Rig/Weights/MidCombined");
    strength.attribute = TfToken("inputs:strength");
    RigExecFrozenRunnerVerdict verdict;
    const auto run = [&](double frame, const char *what,
                         const std::vector<RigExecValueOverride> &drags,
                         bool runs = true) {
        evaluator.SetInteractiveOverrides(drags);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), drags,
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        verdict = RigExecFrozenRunnerVerdict();
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecRecordingStepRunner(&verdict),
            RigExecCancellationToken(), &report);
        evaluator.SetInteractiveOverrides({});
        size_t ran = 0;
        for (const auto &entry : report.region)
            if (entry.kind == "WeightPacket") {
                CHECK(packetSteps.count(entry.step) == 1);
                ++ran;
            }
        if (runs && ran == 0) {
            std::printf("FAIL %s: the frozen job ran no weight packet\n", what);
            ++failures;
        }
        return std::make_pair(live, pose);
    };
    for (const double frame : {1012.0, 1024.0}) {
        const auto [live, pose] = run(frame, "animated frame", {});
        CHECK(live.valid);
        CheckPosesBitIdentical("frozen weight packets", live, pose);
    }
    strength.value = VtValue(0.5f);
    {
        const auto [live, pose] = run(1012.0, "strength drag", {strength});
        CHECK(live.valid);
        CheckPosesBitIdentical("frozen weight packets under a drag", live,
                               pose);
    }
    strength.value = VtValue(std::numeric_limits<float>::quiet_NaN());
    // The frozen job runs the frame and its combine fails as live's does.
    const auto [live, pose] =
        run(1012.0, "non-finite strength", {strength}, false);
    CHECK(!live.valid);
    CHECK(live.diagnostics.size() == 2 &&
          live.diagnostics[0].rfind("/VolumeAsset/Rig/Weights/MidCombined: "
                                    "node ",
                                    0) == 0 &&
          live.diagnostics[0].find(" (rig:CombineWeights) failed: "
                                   "CombineWeights: a weight is not "
                                   "finite") != std::string::npos &&
          live.diagnostics[1] == "native program did not complete generation");
    CHECK(RigExecFrozenFailedInTheWorker(pose, verdict, live));
}

// Each solver batch's write-back runs as a PoseCommit op node keeping the
// SolverCommit identity; the frozen job runs those nodes and publishes
// live's pose, on animated frames and under a drag of the IK target.
void
TestFrozenPoseCommitOpsMatchLive(const std::string &examplesDir)
{
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/03_IkFkBlendClamp.usda");
    CHECK(stage);
    if (!stage)
        return;
    const SdfPath rig("/BlendArmAsset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    std::set<size_t> commitSteps;
    for (size_t i = 0; i < B.steps.size(); ++i)
        if (RigExecBakedIdentityOf(B, B.steps[i]).kind ==
            RigExecBakedOpOriginKind::SolverCommit) {
            CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
            commitSteps.insert(i);
        }
    CHECK(commitSteps.size() >= 2);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    RigExecValueOverride target;
    target.prim = SdfPath("/BlendArmAsset/Rig/Controls/HandIK");
    target.attribute = TfToken("avars:tx");
    target.value = VtValue(0.75);
    const auto run = [&](double frame, const char *what,
                         const std::vector<RigExecValueOverride> &drags) {
        evaluator.SetInteractiveOverrides(drags);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), drags,
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        if (evaluator.GetSolverGuidesEnabled())
            context.flags |= kRigExecFrozenSolverGuidesEnabled;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        evaluator.SetInteractiveOverrides({});
        size_t ran = 0;
        for (const auto &entry : report.region)
            if (entry.kind == "SolverCommit") {
                CHECK(commitSteps.count(entry.step) == 1);
                ++ran;
            }
        if (ran == 0) {
            std::printf("FAIL %s: the frozen job ran no pose commit\n", what);
            ++failures;
        }
        CHECK(live.valid && pose.valid);
        CheckPosesBitIdentical(what, live, pose);
    };
    run(1020.0, "frozen pose commits", {});
    run(1028.0, "frozen pose commits", {});
    run(1028.0, "frozen pose commits under a drag", {target});
}

// Every transform, geometry and harmonics constraint solves as op nodes
// keeping the Constraint identity; the frozen job runs those nodes and
// publishes live's pose, on animated frames and under a drag of a control.
// A harmonics node reads the history window the frozen job was given.
void
TestFrozenConstraintOpsMatchLive(const std::string &examplesDir)
{
    for (const char *name :
         {"08_AimEyes.usda", "10_AimXformTurret.usda",
          "15_TransformMatrixMover.usda", "aimtest.usda", "aimtest_points.usda",
          "14_VolumeConstrainedSweep.usda", "19_HarmonicsChain.usda",
          "biped/Biped_stack_anim.usda"}) {
        if (RigExecSampledOut(name)) {
            continue;
        }
        UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/" + name);
        CHECK(stage);
        if (!stage)
            continue;
        SdfPath rig;
        RigExecValueOverride drag;
        for (const UsdPrim &prim : stage->Traverse()) {
            if (rig.IsEmpty() && prim.GetTypeName() == "RigExecRoot")
                rig = prim.GetPath();
            const UsdAttribute tx = prim.GetAttribute(TfToken("avars:tx"));
            double value = 0.0;
            if (drag.prim.IsEmpty() && prim.GetTypeName() == "RigExecControl" &&
                tx && tx.Get(&value)) {
                drag.prim = prim.GetPath();
                drag.attribute = TfToken("avars:tx");
                drag.value = VtValue(value + 0.5);
            }
        }
        CHECK(!rig.IsEmpty());
        if (rig.IsEmpty())
            continue;
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile());
        const double start = stage->GetStartTimeCode();
        const double end = std::max(stage->GetEndTimeCode(), start);
        CHECK(evaluator.Evaluate(UsdTimeCode(start)).valid);
        const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
        std::set<size_t> constraintSteps;
        for (size_t i = 0; i < B.steps.size(); ++i)
            if (RigExecBakedIdentityOf(B, B.steps[i]).kind ==
                RigExecBakedOpOriginKind::Constraint) {
                CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
                constraintSteps.insert(i);
            }
        CHECK(!constraintSteps.empty());
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen)
            continue;
        size_t ran = 0;
        const auto run = [&](double frame, const std::string &what,
                             const std::vector<RigExecValueOverride> &drags) {
            evaluator.SetInteractiveOverrides(drags);
            const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
            RigExecFrameInputs inputs;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), drags,
                                           &inputs, &error));
            RigExecFrozenEvalContext context;
            context.compiledRigSignature = evaluator.GetCompiledRigSignature();
            context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
            context.varyingInputCount = inputs.values.size();
            if (evaluator.GetPublishWeightFields())
                context.flags |= kRigExecFrozenPublishWeightFields;
            if (evaluator.GetSolverGuidesEnabled())
                context.flags |= kRigExecFrozenSolverGuidesEnabled;
            context.frozen = frozen.get();
            auto workspace = RigExecCreateFrozenWorkspace(frozen);
            context.workspace = workspace.get();
            RigExecFrozenRunReport report;
            const RigExecRigPose pose = RigExecEvaluateFrozen(
                context, inputs, RigExecMakeProductionStepRunner(),
                RigExecCancellationToken(), &report);
            evaluator.SetInteractiveOverrides({});
            for (const auto &entry : report.region)
                if (entry.kind == "Constraint") {
                    CHECK(constraintSteps.count(entry.step) == 1);
                    ++ran;
                }
            CHECK(live.valid && pose.valid);
            CheckPosesBitIdentical(what.c_str(), live, pose);
        };
        const std::string what = std::string("frozen constraints ") + name;
        // At frame 0 the aimtest targets sit on their aim points: the aims
        // have no solution there and leave their targets as they entered.
        run(0.0, what + " at frame 0", {});
        run(0.5 * (start + end), what, {});
        run(end, what, {});
        if (!drag.prim.IsEmpty())
            run(end, what + " under a drag", {drag});
        // An IK/FK match: its IK control dragged, then its switch flipped.
        const SdfPath arm("/Biped/Rig/Main/Shot/Aux/Controls/L_Arm");
        const SdfPath ik("/Biped/Rig/Main/Shot/Aux/Controls/L_ArmIK");
        double ikfk = 0.0, ikTx = 0.0;
        const UsdAttribute ikfkAttr = stage->GetAttributeAtPath(
            arm.AppendProperty(TfToken("avars:ikfk")));
        const UsdAttribute ikTxAttr =
            stage->GetAttributeAtPath(ik.AppendProperty(TfToken("avars:tx")));
        if (ikfkAttr && ikTxAttr && ikfkAttr.Get(&ikfk, UsdTimeCode(end)) &&
            ikTxAttr.Get(&ikTx, UsdTimeCode(end))) {
            RigExecValueOverride effector;
            effector.prim = ik;
            effector.attribute = TfToken("avars:tx");
            effector.value = VtValue(ikTx + 0.25);
            RigExecValueOverride flip;
            flip.prim = arm;
            flip.attribute = TfToken("avars:ikfk");
            flip.value = VtValue(ikfk > 0.5 ? 0.0 : 1.0);
            run(end, what + " under an IK drag", {effector});
            run(end, what + " with the switch flipped", {flip});
            run(end, what + " under an IK drag, switch flipped",
                {effector, flip});
        }
        if (ran == 0) {
            std::printf("FAIL %s: the frozen jobs ran no constraint\n",
                        what.c_str());
            ++failures;
        }
    }
}

// Every solver kind runs as op nodes keeping the Solve identity; the frozen
// job runs those nodes and publishes live's pose, on animated frames and
// under a drag of a control, with released gathers poisoned.
void
TestFrozenSolverOpsMatchLive(const std::string &examplesDir)
{
    RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    std::set<std::string> kinds;
    for (const char *name :
         {"03_IkFkBlendClamp.usda", "05_TwistRibbonSpine.usda", "ArmRig.usda",
          "../tests/fixtures/skeleton2d/nested_chain.usda",
          "../docs/examples/spring_ik.usda",
          // Kept in the pull-request example sample: the only spline IK.
          "biped/Biped.usda"}) {
        UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/" + name);
        CHECK(stage);
        if (!stage)
            continue;
        SdfPath rig;
        RigExecValueOverride drag;
        for (const UsdPrim &prim : stage->Traverse()) {
            if (rig.IsEmpty() && prim.GetTypeName() == "RigExecRoot")
                rig = prim.GetPath();
            const UsdAttribute tx = prim.GetAttribute(TfToken("avars:tx"));
            double value = 0.0;
            if (drag.prim.IsEmpty() && prim.GetTypeName() == "RigExecControl" &&
                tx && tx.Get(&value)) {
                drag.prim = prim.GetPath();
                drag.attribute = TfToken("avars:tx");
                drag.value = VtValue(value + 0.5);
            }
        }
        CHECK(!rig.IsEmpty());
        if (rig.IsEmpty())
            continue;
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile());
        const double start = stage->GetStartTimeCode();
        const double end = std::max(stage->GetEndTimeCode(), start);
        CHECK(evaluator.Evaluate(UsdTimeCode(start)).valid);
        const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
        std::set<size_t> solverSteps;
        for (size_t i = 0; i < B.steps.size(); ++i) {
            const int solver = RigExecBakedSolverOf(B, B.steps[i]);
            if (solver < 0)
                continue;
            CHECK(B.steps[i].kind == RigExecBakedStepKind::OpNode);
            kinds.insert(B.solvers[size_t(solver)].type.GetString());
            if (RigExecBakedIdentityOf(B, B.steps[i]).kind ==
                RigExecBakedOpOriginKind::Solve)
                solverSteps.insert(i);
        }
        CHECK(!solverSteps.empty());
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen)
            continue;
        size_t ran = 0;
        const auto run = [&](double frame, const std::string &what,
                             const std::vector<RigExecValueOverride> &drags) {
            evaluator.SetInteractiveOverrides(drags);
            const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
            RigExecFrameInputs inputs;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), drags,
                                           &inputs, &error));
            RigExecFrozenEvalContext context;
            context.compiledRigSignature = evaluator.GetCompiledRigSignature();
            context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
            context.varyingInputCount = inputs.values.size();
            if (evaluator.GetPublishWeightFields())
                context.flags |= kRigExecFrozenPublishWeightFields;
            if (evaluator.GetSolverGuidesEnabled())
                context.flags |= kRigExecFrozenSolverGuidesEnabled;
            context.frozen = frozen.get();
            auto workspace = RigExecCreateFrozenWorkspace(frozen);
            context.workspace = workspace.get();
            RigExecFrozenRunReport report;
            const RigExecRigPose pose = RigExecEvaluateFrozen(
                context, inputs, RigExecMakeProductionStepRunner(),
                RigExecCancellationToken(), &report);
            evaluator.SetInteractiveOverrides({});
            for (const auto &entry : report.region)
                if (solverSteps.count(entry.step)) {
                    CHECK(entry.kind == "Solve");
                    ++ran;
                }
            CHECK(live.valid && pose.valid);
            CheckPosesBitIdentical(what.c_str(), live, pose);
        };
        const std::string what = std::string("frozen solvers ") + name;
        run(0.5 * (start + end), what, {});
        run(end, what, {});
        if (!drag.prim.IsEmpty())
            run(end, what + " under a drag", {drag});
        if (ran == 0) {
            std::printf("FAIL %s: the frozen jobs ran no solver node\n",
                        what.c_str());
            ++failures;
        }
    }
    RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
    for (const char *kind :
         {"RigExecFkChain", "RigExecTwoBoneIk", "RigExecBlendPointFrames",
          "RigExecTwistDistribution", "RigExecRibbon", "RigExecSplineIk",
          "RigExecSkeleton2d", "RigExecSpringIk"})
        if (!kinds.count(kind)) {
            std::printf("FAIL frozen solvers: no example ran a %s\n", kind);
            ++failures;
        }
}

// Frozen jobs of pose_interpolator.usda match live bit for bit with released
// gathers poisoned: at rest, under a drag of the interpolator's driver,
// under a drag of the driver's rest, which reruns its RestCompose node, and
// under a drag of its default, which reruns its LadderCompose node.
void
TestFrozenComposeOpsMatchLive(const std::string &examplesDir)
{
    const std::string name =
        examplesDir + "/../docs/examples/pose_interpolator.usda";
    UsdStageRefPtr stage = UsdStage::Open(name);
    CHECK(stage);
    if (!stage)
        return;
    const SdfPath rig("/PsdAsset/Rig");
    const SdfPath elbow("/PsdAsset/Rig/Controls/Elbow");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    const double end =
        std::max(stage->GetEndTimeCode(), stage->GetStartTimeCode());
    CHECK(evaluator.Evaluate(UsdTimeCode(end)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    size_t interpolators = 0, rests = 0, ladders = 0;
    for (const RigExecBakedStep &step : B.steps) {
        const RigExecBakedOpOriginKind kind =
            RigExecBakedIdentityOf(B, step).kind;
        interpolators += kind == RigExecBakedOpOriginKind::PoseInterpolator &&
                         step.kind == RigExecBakedStepKind::OpNode;
        rests += kind == RigExecBakedOpOriginKind::RestCompose &&
                 step.kind == RigExecBakedStepKind::OpNode;
        ladders += kind == RigExecBakedOpOriginKind::LadderCompose &&
                   step.kind == RigExecBakedStepKind::OpNode;
    }
    CHECK(interpolators > 0 && rests > 0 && ladders > 0);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto run = [&](const char *what,
                         const std::vector<RigExecValueOverride> &drags) {
        evaluator.SetInteractiveOverrides(drags);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(end));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(end), drags,
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        if (evaluator.GetPublishWeightFields())
            context.flags |= kRigExecFrozenPublishWeightFields;
        if (evaluator.GetSolverGuidesEnabled())
            context.flags |= kRigExecFrozenSolverGuidesEnabled;
        context.frozen = frozen.get();
        auto workspace = RigExecCreateFrozenWorkspace(frozen);
        context.workspace = workspace.get();
        RigExecFrozenRunReport report;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        evaluator.SetInteractiveOverrides({});
        CHECK(live.valid && pose.valid);
        CheckPosesBitIdentical(what, live, pose);
        return live;
    };
    RigExecValueOverride driver;
    driver.prim = elbow;
    driver.attribute = TfToken("avars:rz");
    driver.value = VtValue(35.0);
    RigExecValueOverride rest;
    rest.prim = elbow;
    rest.attribute = TfToken("rest:tx");
    rest.value = VtValue(0.75);
    const RigExecRigPose still = run("frozen compose ops at rest", {});
    run("frozen compose ops under a driver drag", {driver});
    const RigExecRigPose moved =
        run("frozen compose ops under a rest drag", {rest});
    run("frozen compose ops under both drags", {driver, rest});
    RigExecValueOverride ladder;
    ladder.prim = elbow;
    ladder.attribute = TfToken("default:tx");
    ladder.value = VtValue(0.5);
    const RigExecRigPose shifted =
        run("frozen compose ops under a default drag", {ladder});
    run("frozen compose ops under every drag", {driver, rest, ladder});
    RigExecRigPose diff;
    RigExecComparePoses(still, moved, &diff);
    CHECK(diff.comparisonMismatches != 0);
    RigExecRigPose ladderDiff;
    RigExecComparePoses(still, shifted, &ladderDiff);
    CHECK(ladderDiff.comparisonMismatches != 0);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
}

// Frozen publishes exactly live's weightFrames on every path. On
// 14_VolumeConstrainedSweep with a volume outside the rig that only a
// constraint names, that volume has a slot and a placement step, which the
// frozen cone runs, and neither live nor frozen publishes it.
void
TestFrozenWeightFramesMatchLive(const std::string &examplesDir)
{
    const auto open = [](const std::string &path, SdfPath *rig) {
        UsdStageRefPtr stage = UsdStage::Open(path);
        CHECK(stage);
        if (stage) {
            for (const UsdPrim &prim : stage->TraverseAll()) {
                if (prim.GetTypeName() == "RigExecRoot") {
                    *rig = prim.GetPath();
                    break;
                }
            }
        }
        CHECK(!rig->IsEmpty());
        return stage;
    };
    {
        SdfPath rig;
        UsdStageRefPtr stage =
            open(examplesDir + "/11_VolumeWeights.usda", &rig);
        if (!stage || rig.IsEmpty()) {
            return;
        }
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile());
        CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
        CheckFrozenWeightFramesMatchLive(&evaluator, rig, UsdTimeCode(1012.0),
                                         "11_VolumeWeights");
    }
    SdfPath rig;
    UsdStageRefPtr stage =
        open(examplesDir + "/14_VolumeConstrainedSweep.usda", &rig);
    if (!stage || rig.IsEmpty()) {
        return;
    }
    stage->SetEditTarget(stage->GetSessionLayer());
    const SdfPath outsidePath("/SweepAsset/Outside");
    const UsdPrim outside =
        stage->DefinePrim(outsidePath, TfToken("RigExecSphereWeight"));
    const char *const avars[3] = {"avars:tx", "avars:ty", "avars:tz"};
    const GfVec3d from(0, 5, 0), to(6, 5, 4);
    for (int k = 0; k < 3; ++k) {
        const UsdAttribute avar = outside.CreateAttribute(
            TfToken(avars[k]), SdfValueTypeNames->Double);
        avar.Set(from[k], UsdTimeCode(1001));
        avar.Set(to[k], UsdTimeCode(1048));
    }
    stage->GetPrimAtPath(SdfPath("/SweepAsset/Rig/Movers/Sweep"))
        .GetRelationship(TfToken("rigExec:sources"))
        .SetTargets({outsidePath});
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    const std::shared_ptr<const RigExecFrozenProgram> ranSlots =
        CheckFrozenWeightFramesMatchLive(&evaluator, rig, UsdTimeCode(1024.0),
                                         "untapped volume source");
    // Not vacuous: the untapped volume is a volume slot, and the cone that
    // ran its placement step placed it (ty = 5) without publishing it.
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    const auto slot = B.index.find(outsidePath);
    CHECK(slot != B.index.end());
    if (slot == B.index.end() || !ranSlots) {
        return;
    }
    const size_t i = size_t(slot->second);
    CHECK(i < B.noScaleAvars.size() && B.noScaleAvars[i] == 1);
    CHECK(i < B.placedVolumes.size() && B.placedVolumes[i] == 0);
    CHECK(i < ranSlots->program->volumePlacement.size());
    if (i < ranSlots->program->volumePlacement.size())
        CHECK(ranSlots->program->volumePlacement[i].ExtractTranslation()[1] ==
              5.0);
}

// A cold workspace computes both typed placement producers, replacing
// poisoned snapshot storage. A retained held workspace executes neither;
// changing an unrelated root must also preserve the guide's placement.
void
TestFrozenWholeRunSkippingVolumePlacementsPublishesLive()
{
    const char *label = "whole frozen run skips VolumePlacements";
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const bool imported = stage->GetRootLayer()->ImportFromString(R"(#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 10
)
def Xform "Asset"
{
    def RigExecRoot "Rig"
    {
        def RigExecControl "Root"
        {
            double avars:rz = 0
            double avars:rz.timeSamples = {1: 0, 2: 45}
        }
        def RigExecJoint "Joint"
        {
            matrix4d rest:space = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))
            double avars:rz.connect = </Asset/Rig/Root.avars:rz>
        }
        def RigExecSphereWeight "Guide"
        {
            double avars:ty = 3
            float inputs:falloffMin = 0
            float inputs:falloffMax = 1
        }
    }
}
)");
    CHECK(imported);
    const SdfPath rig("/Asset/Rig"), guide("/Asset/Rig/Guide");
    RigExecRigEvaluator evaluator(stage, rig);
    evaluator.SetProfilingEnabled(true);
    std::vector<std::string> errors;
    if (!evaluator.Compile(&errors)) {
        for (const std::string &e : errors) {
            std::printf("FAIL %s: compile error: %s\n", label, e.c_str());
        }
        ++failures;
        return;
    }
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2)).valid);
    CHECK(evaluator.GetBakedGenerationCount() == 2);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    const std::vector<int> placements = VolumePlacementsClusters(B);
    for (const int placement : placements) {
        CHECK(placement >= 0);
    }
    const auto guideSlot = B.index.find(guide);
    CHECK(guideSlot != B.index.end());
    if (guideSlot == B.index.end()) {
        return;
    }
    std::set<size_t> placementSteps;
    std::set<int> placementParts;
    for (size_t i = 0; i < B.steps.size(); ++i) {
        const auto &step = B.steps[i];
        const RigExecBakedStepIdentity id = RigExecBakedIdentityOf(B, step);
        if (id.kind != RigExecBakedOpOriginKind::VolumePlacements ||
            id.object != guideSlot->second)
            continue;
        CHECK(placementSteps.insert(i).second);
        CHECK(placementParts.insert(id.part).second);
        CHECK(step.writes.size() == 1);
        const auto domain = id.part == 1
                                ? RigExecBakedSlotDomain::WeightFrames
                                : RigExecBakedSlotDomain::WeightFramesBase;
        if (step.writes.size() == 1) {
            CHECK(step.writes[0].domain == domain);
            CHECK(step.writes[0].begin == uint32_t(guideSlot->second));
            CHECK(step.writes[0].end == uint32_t(guideSlot->second + 1));
        }
    }
    CHECK(placementParts == std::set<int>({1, 2}));

    std::shared_ptr<const RigExecFrozenProgram> frozen, poisoned;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(RigExecFreezeProgram(evaluator, &poisoned, &error));
    RigExecFrameInputs held, moved;
    CHECK(
        RigExecSampleFrameInputs(evaluator, UsdTimeCode(3), {}, &held, &error));
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &moved,
                                   &error));
    if (!frozen || !poisoned) {
        std::printf("FAIL %s: no snapshot (%s)\n", label, error.c_str());
        ++failures;
        return;
    }
    // A completed unmodified snapshot carries its owned output payloads and
    // signatures. Its first held job must not become an artificial cold run.
    auto completedWorkspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(completedWorkspace);
    if (completedWorkspace) {
        RigExecFrozenEvalContext completedContext;
        completedContext.frozen = frozen.get();
        completedContext.workspace = completedWorkspace.get();
        completedContext.compiledRigSignature =
            evaluator.GetCompiledRigSignature();
        completedContext.slotCount = program->GetProviderCount();
        completedContext.varyingInputCount = held.values.size();
        RigExecFrozenRunReport completedReport;
        const auto completed = RigExecEvaluateFrozen(
            completedContext, held, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &completedReport);
        CHECK(completedReport.ran && completed.valid);
        CHECK(completedReport.region.empty());
        completedContext.varyingInputCount = moved.values.size();
        RigExecFrozenRunReport independentReport;
        const auto independent = RigExecEvaluateFrozen(
            completedContext, moved, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &independentReport);
        CHECK(independentReport.ran && independent.valid);
        for (const auto &entry : independentReport.region)
            CHECK(!placementSteps.count(entry.step));
        CheckWeightFramesEqual(label, "completed independent input",
                               ReadFrame(completed).weightFrames,
                               ReadFrame(independent).weightFrames);
    }
    // Corrupt a private clone before publishing it as a test snapshot.
    GfMatrix4d poison(1.0);
    poison.SetTranslate(GfVec3d(0, 100, 0));
    auto corruptProgram = std::make_shared<RigExecBakedProgramImpl>();
    frozenDetail::_CloneImpl(*poisoned->program, corruptProgram.get());
    corruptProgram->volumePlacement[size_t(guideSlot->second)] =
        RigExecToRr(poison);
    frozenDetail::_SettleCloneVerdict(corruptProgram.get());
    auto corruptSnapshot = std::make_shared<RigExecFrozenProgram>(*poisoned);
    corruptSnapshot->program = std::move(corruptProgram);
    poisoned = std::move(corruptSnapshot);

    auto workspace = RigExecCreateFrozenWorkspace(poisoned);
    CHECK(workspace);
    if (!workspace)
        return;
    RigExecFrozenEvalContext context;
    context.frozen = poisoned.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = program->GetProviderCount();
    context.varyingInputCount = held.values.size();
    RigExecFrozenRunReport coldReport;
    const auto cold =
        RigExecEvaluateFrozen(context, held, RigExecMakeProductionStepRunner(),
                              RigExecCancellationToken(), &coldReport);
    CHECK(coldReport.ran && cold.valid);
    std::set<size_t> coldPlacements;
    for (const auto &entry : coldReport.region)
        if (placementSteps.count(entry.step))
            CHECK(coldPlacements.insert(entry.step).second);
    CHECK(coldPlacements == placementSteps);
    const auto coldGuide = ReadFrame(cold).weightFrames.find(guide);
    CHECK(coldGuide != ReadFrame(cold).weightFrames.end() &&
          coldGuide->second.ExtractTranslation()[1] == 3.0);
    for (const auto *inputs : {&held, &moved}) {
        context.varyingInputCount = inputs->values.size();
        RigExecFrozenRunReport report;
        const auto retained = RigExecEvaluateFrozen(
            context, *inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        CHECK(report.ran && retained.valid);
        for (const auto &entry : report.region)
            CHECK(!placementSteps.count(entry.step));
        CheckWeightFramesEqual(label, "retained unrelated/held input",
                               ReadFrame(cold).weightFrames,
                               ReadFrame(retained).weightFrames);
    }

    RigExecCancellationSource cancellation;
    bool ran = false;
    const RigExecRigPose poisonedHeld =
        RunWarmingJob(&evaluator, rig, poisoned, held, &cancellation, &ran);
    CHECK(ran);
    const auto poisonAt3 = ReadFrame(poisonedHeld).weightFrames.find(guide);
    CHECK(poisonAt3 != ReadFrame(poisonedHeld).weightFrames.end() &&
          poisonAt3->second.ExtractTranslation()[1] == 3.0);
    ran = false;
    const RigExecRigPose poisonedMoved =
        RunWarmingJob(&evaluator, rig, poisoned, moved, &cancellation, &ran);
    CHECK(ran);
    const auto poisonAt1 = ReadFrame(poisonedMoved).weightFrames.find(guide);
    CHECK(poisonAt1 != ReadFrame(poisonedMoved).weightFrames.end() &&
          poisonAt1->second.ExtractTranslation()[1] == 3.0);

    ran = false;
    const RigExecRigPose skipped =
        RunWarmingJob(&evaluator, rig, frozen, held, &cancellation, &ran);
    CHECK(ran);
    ran = false;
    const RigExecRigPose placed =
        RunWarmingJob(&evaluator, rig, frozen, moved, &cancellation, &ran);
    CHECK(ran);

    evaluator.ClearProfile();
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3));
    CHECK(live3.valid);
    for (const RigExecOpTraceEntry &entry : evaluator.GetLastOpTrace()) {
        CHECK(entry.kind != "VolumePlacements");
    }
    const auto guideLive = ReadFrame(live3).weightFrames.find(guide);
    CHECK(ReadFrame(live3).weightFrames.size() == 1);
    CHECK(guideLive != ReadFrame(live3).weightFrames.end() &&
          guideLive->second.ExtractTranslation()[1] == 3.0);
    CheckWeightFramesEqual(label, "the job at 3", ReadFrame(live3).weightFrames,
                           ReadFrame(skipped).weightFrames);
    const RigExecRigPose live1 = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(live1.valid);
    CheckWeightFramesEqual(label, "the job at 1", ReadFrame(live1).weightFrames,
                           ReadFrame(placed).weightFrames);

    ran = false;
    const auto repeated =
        RunWarmingJob(&evaluator, rig, frozen, held, &cancellation, &ran);
    CHECK(ran);
    CheckWeightFramesEqual(label, "a repeated held common-graph job",
                           ReadFrame(live3).weightFrames,
                           ReadFrame(repeated).weightFrames);
}
// Poses warmed from burst-cached vectors are bit-identical to live: freeze
// after frame 2, warm frames 3 and 4 through one cache, and diff against
// live -- then again at 3 with a held drag standing, through a cache built
// for the drag.
void
TestBurstCacheWarmsBitIdentical()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    RigExecBurstSampleCache cache;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, noOverrides,
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputsWithBurstCache(
        evaluator, UsdTimeCode(3.0), noOverrides, &cache, &at3, &error));
    CHECK(!at3.HasChainResolvedInputs());
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("cached warmed frame 3", live3, warmed3);

    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs at4;
    CHECK(RigExecSampleFrameInputsWithBurstCache(
        evaluator, UsdTimeCode(4.0), noOverrides, &cache, &at4, &error));
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(live4.valid);
    CheckPosesBitIdentical("cached warmed frame 4", live4, warmed4);

    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    evaluator.SetInteractiveOverrides({drag});
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecBurstSampleCache dragged;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, {drag},
        RigExecFrameCacheCompiledRigSignature(evaluator), &dragged, &error));
    RigExecFrameInputs dragged3;
    CHECK(RigExecSampleFrameInputsWithBurstCache(
        evaluator, UsdTimeCode(3.0), {drag}, &dragged, &dragged3, &error));
    const RigExecRigPose warmedDragged = RunWarmingJob(
        &evaluator, rig, frozen, dragged3, &cancellation, nullptr);
    const RigExecRigPose liveDragged = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(liveDragged.valid);
    CheckPosesBitIdentical("cached warmed frame 3 under a drag", liveDragged,
                           warmedDragged);
    evaluator.SetInteractiveOverrides({});
}

// A cache built for another program -- or never built -- fails loud and
// leaves the vector untouched, instead of sampling through prepared state
// that does not describe the call.
void
TestBurstCacheRejectsForeignProgram()
{
    UsdStageRefPtr stageA = MakeTinyRig();
    RigExecRigEvaluator evaluatorA(stageA, SdfPath("/Asset/Rig"));
    CHECK(evaluatorA.Compile());
    CHECK(evaluatorA.Evaluate(UsdTimeCode(1.0)).valid);
    UsdStageRefPtr stageB = MakeChainedRig();
    RigExecRigEvaluator evaluatorB(stageB, SdfPath("/Asset/Rig"));
    CHECK(evaluatorB.Compile());
    CHECK(evaluatorB.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluatorA, &pinned));
    RigExecBurstSampleCache cache;
    std::string error;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluatorA.GetBakedProgram(), pinned, {},
        RigExecFrameCacheCompiledRigSignature(evaluatorA), &cache, &error));
    CHECK(cache.usable);

    RigExecFrameInputs out;
    out.Add(SdfPath("/Marker"), VtValue(1.0), true);
    CHECK(!RigExecSampleFrameInputsWithBurstCache(evaluatorB, UsdTimeCode(1.0),
                                                  {}, &cache, &out, &error));
    CHECK(!error.empty());
    CHECK(out.values.size() == 1);
    CHECK(out.values[0].path == SdfPath("/Marker"));

    RigExecBurstSampleCache unbuilt;
    CHECK(!unbuilt.usable);
    CHECK(!RigExecSampleFrameInputsWithBurstCache(evaluatorA, UsdTimeCode(1.0),
                                                  {}, &unbuilt, &out, &error));
    CHECK(!error.empty());
    CHECK(out.values.size() == 1);
}

// Sampling into no vector declines on both routes and says so.
void
TestSamplerNullOutDeclines()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    std::string error;
    CHECK(!RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), {}, nullptr,
                                    &error));
    CHECK(error.find("no input vector") != std::string::npos);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
    RigExecBurstSampleCache cache;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, {},
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    CHECK(cache.usable);
    CHECK(!RigExecSampleFrameInputsWithBurstCache(evaluator, UsdTimeCode(1.0),
                                                  {}, &cache, nullptr, &error));
    CHECK(error.find("no input vector") != std::string::npos);
}

// Binding into no bindings declines and says so.
void
TestBindIntoNullDeclines()
{
    UsdStageRefPtr stage = MakeChainedRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    std::string error;
    CHECK(!RigExecBindChainSampleInputs(evaluator, nullptr, &error));
    CHECK(error.find("no bindings to bind into") != std::string::npos);
}

// The pinned route trusts nothing: bindings that no longer name the
// evaluator's chains fail the sample, and only a rebind feeds it. An
// empty pin on a chained rig is stale by definition; a fresh bind on the
// same rig samples.
void
TestStaleChainBindingsDeclineSampling()
{
    UsdStageRefPtr stage = MakeChainedRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    RigExecChainSampleBindings empty;
    RigExecFrameInputs inputs;
    std::string error;
    CHECK(!RigExecSampleFrameInputsWithChainBindings(
        evaluator, UsdTimeCode(1.0), {}, empty, &inputs, &error));
    CHECK(error.find("rebind and retry") != std::string::npos);
    CHECK(inputs.values.empty());

    RigExecChainSampleBindings fresh;
    CHECK(RigExecBindChainSampleInputs(evaluator, &fresh, &error));
    CHECK(RigExecSampleFrameInputsWithChainBindings(
        evaluator, UsdTimeCode(1.0), {}, fresh, &inputs, &error));
    CHECK(!inputs.values.empty());
}

// Building into no cache declines and says so.
void
TestBurstBuildIntoNullDeclines()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    RigExecChainSampleBindings pinned;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
    CHECK(!RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, {},
        RigExecFrameCacheCompiledRigSignature(evaluator), nullptr, &error));
    CHECK(error.find("no burst cache") != std::string::npos);
}

// Deleting a required target transports the canonical refusal and successful
// sampling prefix. Failed/later buffers retain the compiled generation; pure
// preparation completes without publishing post-frame geometry or transforms.
void
TestUnavailableTargetSamplesLocalInvalidRoles(const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/aimtest_points.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    RigExecFrameInputs before;
    std::string error;
    std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(25.0), noOverrides,
                                   &before, &error));
    CHECK(!before.stageSeeds.xformBase.empty());

    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    // Sampling time 25 does not mutate the live buffers last evaluated at 1.
    // Refusal retains these buffers, not the independently sampled time-25 pose.
    RigExecStageFrameSeeds retained;
    for (size_t k = 0; k < B.xformSlots.size(); ++k) {
        RrPointFrame seed;
        RrMat4r matrix;
        CHECK(RigExecBakedXformSeed(B, k, &seed, &matrix));
        retained.xformBase.push_back(RigExecToGf(matrix));
    }
    for (size_t k = 0; k < B.deltaBasePaths.size(); ++k) {
        RrMat4r matrix;
        bool ok = false;
        CHECK(RigExecBakedDeltaBase(B, k, &matrix, &ok));
        retained.deltaOk.push_back(ok);
        retained.deltaBase.push_back(RigExecToGf(matrix));
    }
    for (size_t k = 0; k < B.nativeSources.size(); ++k) {
        RrPointFrame frame;
        bool ok = false;
        CHECK(RigExecBakedNativeFrame(B, k, &frame, &ok));
        RrMat4r matrix(1);
        RigExecPointsToMatrix(RigExecIdentityLandmarksT<RrVec3r>(),
                              frame.points, &matrix);
        retained.nativeOk.push_back(ok);
        retained.nativeBase.push_back(ok ? RigExecToGf(matrix)
                                         : GfMatrix4d(1.0));
    }
    const SdfPath target("/World/Geom/Sphere");
    const SdfPath mover("/World/RigRoot/Movers/RigExecAimConstraint1");
    const SdfPath pointsPath = target.AppendProperty(TfToken("points"));
    const auto constraint =
        std::find_if(B.constraints.begin(), B.constraints.end(),
                     [&](const auto &value) { return value.path == mover; });
    CHECK(constraint != B.constraints.end());
    if (constraint == B.constraints.end())
        return;
    CHECK(std::count_if(
              B.constraints.begin(), B.constraints.end(),
              [&](const auto &value) { return value.path == mover; }) == 1);
    CHECK(constraint->pointsTarget == pointsPath);
    CHECK(constraint->deltaBasePath == target);
    const auto slot = B.index.find(target);
    CHECK(slot != B.index.end());
    if (slot == B.index.end())
        return;
    const auto xform =
        std::find(B.xformSlots.begin(), B.xformSlots.end(), slot->second);
    const auto delta =
        std::find(B.deltaBasePaths.begin(), B.deltaBasePaths.end(), target);
    CHECK(xform != B.xformSlots.end());
    CHECK(delta != B.deltaBasePaths.end());
    if (xform == B.xformSlots.end() || delta == B.deltaBasePaths.end())
        return;
    const size_t x = size_t(xform - B.xformSlots.begin());
    const size_t d = size_t(delta - B.deltaBasePaths.begin());
    CHECK(constraint->target == slot->second);
    CHECK(constraint->deltaBase == int(d));
    CHECK(before.stageSeeds.xformBase.size() > x);
    CHECK(before.stageSeeds.deltaOk[d]);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace);
    if (!workspace)
        return;
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
    context.varyingInputCount = before.values.size();
    const auto valid = RigExecEvaluateFrozen(context, before,
                                             RigExecMakeProductionStepRunner());
    CHECK(valid.valid);
    CHECK(ReadFrame(valid).providerXforms.count(target) == 1);
    const auto validPoints = ReadFrame(valid).movedProperties.find(pointsPath);
    CHECK(validPoints != ReadFrame(valid).movedProperties.end() &&
          validPoints->second.IsHolding<VtVec3fArray>() &&
          !validPoints->second.Get<VtVec3fArray>().empty());

    CHECK(stage->RemovePrim(target));
    RigExecStageFrameSeeds seeds;
    error.clear();
    CHECK(evaluator.GetBakedProgram()->SampleStageFrameSeeds(UsdTimeCode(25.0),
                                                             &seeds, &error));
    CHECK(error.empty());
    CHECK(seeds.xformBase.size() == before.stageSeeds.xformBase.size());
    CHECK(seeds.deltaOk.size() == before.stageSeeds.deltaOk.size());
    CHECK(seeds.nativeBase.size() == before.stageSeeds.nativeBase.size());
    CHECK(seeds.nativeOk.size() == before.stageSeeds.nativeOk.size());
    CHECK(!seeds.requiredStageFramesAdmission.admitted);
    CHECK(seeds.requiredStageFramesAdmission.firstBadTarget == int32_t(x));
    CHECK(RigExecBakedHeadValueSame(VtValue(seeds.xformBase[x]),
                                    VtValue(retained.xformBase[x])));
    CHECK(seeds.deltaOk == retained.deltaOk);
    CHECK(seeds.deltaBase.size() == retained.deltaBase.size());
    for (size_t k = 0;
         k < seeds.deltaBase.size() && k < retained.deltaBase.size(); ++k)
        CHECK(RigExecBakedHeadValueSame(VtValue(seeds.deltaBase[k]),
                                        VtValue(retained.deltaBase[k])));
    for (size_t k = 0; k < seeds.xformBase.size(); ++k) {
        const auto &expected = k < x ? before.stageSeeds : retained;
        CHECK(RigExecBakedHeadValueSame(VtValue(seeds.xformBase[k]),
                                        VtValue(expected.xformBase[k])));
    }
    for (size_t k = 0; k < seeds.nativeBase.size(); ++k) {
        CHECK(seeds.nativeOk[k] == retained.nativeOk[k]);
        CHECK(RigExecBakedHeadValueSame(VtValue(seeds.nativeBase[k]),
                                        VtValue(retained.nativeBase[k])));
    }
    RigExecFrameInputs after;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(25.0), noOverrides,
                                   &after, &error));
    CHECK(error.empty());
    CHECK(after.stageSeeds.xformBase.size() == seeds.xformBase.size());
    CHECK(after.stageSeeds == seeds);
    CHECK(!after.stageSeeds.requiredStageFramesAdmission.admitted);
    CHECK(after.stageSeeds.requiredStageFramesAdmission.firstBadTarget ==
          int32_t(x));
    const auto rawPoints = std::find_if(
        after.values.begin(), after.values.end(),
        [&](const auto &sample) { return sample.path == pointsPath; });
    CHECK(rawPoints != after.values.end() && !rawPoints->hasValue);
    context.varyingInputCount = after.values.size();
    // Observe the runner's truthful refusal inside the same serial job.
    // The public wrapper discards unsuccessful output and returns its empty
    // fail-closed pose; these are separate publication boundaries.
    RigExecRigPose refused;
    bool runnerReturned = true;
    const auto production = RigExecMakeProductionStepRunner();
    const auto unavailable = RigExecEvaluateFrozen(
        context, after,
        [&](const RigExecFrozenEvalContext &c, const RigExecFrameInputs &i,
            RigExecFrozenArena &arena, RigExecRigPose *pose) {
            runnerReturned = production(c, i, arena, pose);
            refused = *pose;
            return runnerReturned;
        });
    CHECK(!runnerReturned);
    CHECK(!refused.valid);
    CHECK(unavailable.diagnostics.empty());
    CHECK(!unavailable.valid);
    CHECK(ReadFrame(unavailable).providerXforms.count(target) == 0);
    CHECK(ReadFrame(unavailable).providerBaseXforms.count(target) == 0);
    const auto unavailablePoints =
        ReadFrame(unavailable).movedProperties.find(pointsPath);
    CHECK(unavailablePoints == ReadFrame(unavailable).movedProperties.end());
    CHECK(std::find(refused.diagnostics.begin(), refused.diagnostics.end(),
                    "could not resolve constraint target /World/Geom/Sphere "
                    "relative to the asset root") != refused.diagnostics.end());
    CHECK(!refused.diagnostics.empty());
    CHECK(!refused.diagnostics.empty() &&
          refused.diagnostics.back() ==
              "could not resolve constraint target /World/Geom/Sphere relative "
              "to the asset root");
}

// Overrides select placement, samples, and digest together: sampling
// through a cache built for another list fails loud in both directions.
void
TestBurstCacheRejectsChangedOverrides()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    const uint64_t compiledRig =
        RigExecFrameCacheCompiledRigSignature(evaluator);
    std::string error;

    RigExecBurstSampleCache clean;
    CHECK(RigExecBuildBurstSampleCache(*evaluator.GetBakedProgram(), pinned, {},
                                       compiledRig, &clean, &error));
    RigExecFrameInputs out;
    CHECK(!RigExecSampleFrameInputsWithBurstCache(
        evaluator, UsdTimeCode(3.0), {drag}, &clean, &out, &error));
    CHECK(!error.empty());
    CHECK(out.values.empty());

    RigExecBurstSampleCache dragged;
    CHECK(RigExecBuildBurstSampleCache(*evaluator.GetBakedProgram(), pinned,
                                       {drag}, compiledRig, &dragged, &error));
    CHECK(!RigExecSampleFrameInputsWithBurstCache(evaluator, UsdTimeCode(3.0),
                                                  {}, &dragged, &out, &error));
    CHECK(!error.empty());
    CHECK(out.values.empty());
}

// The cached digest falls back to the plain digest -- same answer, full
// cost -- for a vector shaped unlike the recorded order's and for foreign
// overrides, and the fallback leaves the recorded order intact.
void
TestBurstDigestOrderFallback()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));
    RigExecBurstSampleCache cache;
    std::string error;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, {},
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    RigExecFrameInputs at1;
    CHECK(RigExecSampleFrameInputsWithBurstCache(evaluator, UsdTimeCode(1.0),
                                                 {}, &cache, &at1, &error));
    const uint64_t cached1 =
        RigExecControlStateDigestWithBurstCache(at1, {}, &cache);
    CHECK(cached1 == RigExecControlStateDigest(at1, {}));
    CHECK(!cache.sortedOrder.empty());

    RigExecFrameInputs reshaped = at1;
    reshaped.values.pop_back();
    CHECK(RigExecControlStateDigestWithBurstCache(reshaped, {}, &cache) ==
          RigExecControlStateDigest(reshaped, {}));
    CHECK(RigExecControlStateDigestWithBurstCache(at1, {}, &cache) == cached1);

    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    CHECK(RigExecControlStateDigestWithBurstCache(at1, {drag}, &cache) ==
          RigExecControlStateDigest(at1, {drag}));
}

// Unplaceable overrides decline the build, with an error and an unusable
// cache -- and the plain sampler declines the same overrides, so neither
// route samples what the other refuses.
void
TestBurstBuildDeclinesUnplaceable()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecChainSampleBindings pinned;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned));
    RigExecValueOverride computation;
    computation.prim = SdfPath("/Asset/Rig/AlongX");
    computation.computation = SchemaComputation::computePointFrame;
    computation.value = VtValue(1.0);
    RigExecBurstSampleCache cache;
    std::string error;
    CHECK(!RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, {computation},
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    CHECK(!cache.usable);
    CHECK(!error.empty());
    RigExecFrameInputs out;
    CHECK(!RigExecSampleFrameInputsWithChainBindings(
        evaluator, UsdTimeCode(3.0), {computation}, pinned, &out, &error));
    CHECK(!error.empty());
}

// A constant edited mid-compiled rig moves no compiled rig signature -- the program object
// and compiled rig stand -- but the pins go stale by value and rebind to current,
// and the rebound pins warm bit-identically.
void
TestStillCurrentDetectsConstantEdit()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecChainSampleBindings bound;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound));
    CHECK(RigExecChainSampleBindingsStillCurrent(bound, evaluator));
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    const uint64_t compiledRig = evaluator.GetCompiledRigSignature();

    stage
        ->GetAttributeAtPath(
            SdfPath("/Asset/Rig/Movers/TxGain.inputs:defaultWeight"))
        .Set(0.5f);
    CHECK(evaluator.GetBakedProgram() == program);
    CHECK(evaluator.GetCompiledRigSignature() == compiledRig);
    CHECK(!RigExecChainSampleBindingsStillCurrent(bound, evaluator));
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound));
    CHECK(RigExecChainSampleBindingsStillCurrent(bound, evaluator));

    std::string error;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at2;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &at2, &error));
    CHECK(!at2.HasChainResolvedInputs());
    const RigExecRigPose warmed2 =
        RunWarmingJob(&evaluator, rig, frozen, at2, &cancellation, nullptr);
    const RigExecRigPose live2 = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(live2.valid);
    CheckPosesBitIdentical("warmed frame 2 under edited pins", live2, warmed2);
}

// The head leaves without time samples ride a table every vector sampled
// under one program state shares (RigExecHeadLeafConstants): the vector
// carries only the leaves that vary, two frames share one table, and Find
// still answers a constant. An edit to a constant leaf reads a new table
// whose digest moves, and a job sampled after it warms bit-identically
// even from a snapshot frozen before the edit -- the table carries the
// value the snapshot never saw, and the worker re-runs what it reaches.
void
TestConstantHeadLeavesRideASharedTable()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    std::string error;
    std::shared_ptr<const RigExecFrozenProgram> before;
    CHECK(RigExecFreezeProgram(evaluator, &before, &error));
    CHECK(before != nullptr);
    if (!before) {
        return;
    }

    const SdfPath weightKey(
        "/Asset/Rig/Movers/TxGain.frozenChainHop:inputs:defaultWeight");
    const SdfPath factorKey(
        "/Asset/Rig/Movers/TxGain.frozenChainHop:inputs:value");
    RigExecFrameInputs at2, at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), {}, &at2,
                                   &error));
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &at3,
                                   &error));
    CHECK(at3.headLeafConstants != nullptr);
    if (!at3.headLeafConstants) {
        return;
    }
    CHECK(at2.headLeafConstants == at3.headLeafConstants);
    const RigExecHeadLeafConstants &table = *at3.headLeafConstants;
    CHECK(table.keys.size() == table.varying.size() &&
          table.keys.size() == table.values.size());
    size_t constants = 0, varyingSamples = 0;
    for (size_t j = 0; j < table.keys.size(); ++j) {
        bool sampled = false;
        for (const RigExecSampledInput &sample : at3.values) {
            sampled = sampled || sample.path == table.keys[j];
        }
        // Exactly the varying leaves travel in the vector.
        CHECK(sampled == (table.varying[j] != 0));
        constants += table.varying[j] ? 0 : 1;
        varyingSamples += table.varying[j] ? 1 : 0;
    }
    CHECK(constants > 0);
    CHECK(varyingSamples > 0);
    for (const RigExecSampledInput &sample : at3.values) {
        CHECK(sample.path != weightKey);
    }
    const VtValue *weight = at3.Find(weightKey);
    CHECK(weight != nullptr && weight->IsHolding<float>() &&
          weight->Get<float>() == 1.0f);
    const VtValue *factor = at3.Find(factorKey);
    CHECK(factor != nullptr && factor->IsHolding<float>() &&
          factor->Get<float>() == 1.5f);

    stage
        ->GetAttributeAtPath(
            SdfPath("/Asset/Rig/Movers/TxGain.inputs:defaultWeight"))
        .Set(0.5f);
    RigExecFrameInputs edited3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &edited3,
                                   &error));
    CHECK(edited3.headLeafConstants != nullptr &&
          edited3.headLeafConstants != at3.headLeafConstants);
    const VtValue *editedWeight = edited3.Find(weightKey);
    CHECK(editedWeight != nullptr && editedWeight->IsHolding<float>() &&
          editedWeight->Get<float>() == 0.5f);
    CHECK(RigExecControlStateDigest(edited3, {}) !=
          RigExecControlStateDigest(at3, {}));
    CHECK(RigExecFrozenControlDigest(edited3) !=
          RigExecFrozenControlDigest(at3));

    RigExecCancellationSource cancellation;
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, before, edited3, &cancellation, nullptr);
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live.valid);
    CheckPosesBitIdentical("constant head leaf edited after the freeze", live,
                           warmed);
    CheckJobAccepted("constant head leaf edited after the freeze", edited3,
                     warmed);

    // An edit that leaves every constant as it was keeps the standing
    // table: frames sampled on either side of it share one.
    stage->GetAttributeAtPath(SdfPath("/Asset/Rig/Movers/TxGain.inputs:value"))
        .Set(2.25f, UsdTimeCode(4.0));
    RigExecFrameInputs after3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &after3,
                                   &error));
    CHECK(after3.headLeafConstants != nullptr &&
          after3.headLeafConstants == edited3.headLeafConstants);
}

// The samplers serve every leaf read that cannot move with the time from
// one table per program state (RigExecFrozenStaticSamples) and re-read the
// rest, so a vector still holds what fresh reads answer: frames share the
// table and the recorded fold order, and digest exactly as the plain fold.
// An upstream value, an override, a value edit and added time samples each
// reach the very next sample, through the plain and the burst route alike.
// RIGEXEC_VERIFY_FROZEN_STATIC checks every served read against a fresh one
// besides.
void
TestStaticLeavesFollowEdits()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    TfErrorMark mark;
    {
        // Read at Build, so it stands for this program alone.
        const std::string knob("RIGEXEC_VERIFY_FROZEN_STATIC");
        const std::string saved = TfGetenv(knob);
        TfSetenv(knob, "1");
        CHECK(evaluator.Compile());
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        if (saved.empty()) {
            TfUnsetenv(knob);
        } else {
            TfSetenv(knob, saved);
        }
    }
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    CHECK(B.verifyFrozenStatic);
    CHECK(B.revisionIndex.size() == 1);
    if (B.revisionIndex.size() != 1) {
        return;
    }
    const auto &[chainIndex, revisionIndex] = B.revisionIndex[0];
    const RigExecBakedProgramImpl::GeomRevision &skin =
        B.chains[size_t(chainIndex)].revisions[size_t(revisionIndex)];
    const int weightKey =
        skin.leaves.decl.Role(RigExecRevisionLeafRole::DefaultWeight);
    const int layoutWeights =
        skin.leaves.decl.Role(RigExecRevisionLeafRole::JointWeights);
    // A provider leaf a step reads (the ladder's rest channel): Build prunes
    // the leaves of rest:tz and the other rest avars, which no step reads.
    const SdfPath restTzPath("/Asset/Rig/AlongX.rest:space");
    const auto restAt = [](double z) {
        GfMatrix4d m(1.0);
        m[3][2] = z;
        return m;
    };
    size_t restTz = B.providerFrozenKeys.size();
    for (size_t k = 0; k < B.providerLeaves.decl.keys.size() &&
                       k < B.providerFrozenKeys.size();
         ++k) {
        if (B.providerLeaves.decl.keys[k].path == restTzPath) {
            restTz = k;
        }
    }
    CHECK(weightKey >= 0);
    CHECK(layoutWeights >= 0);
    CHECK(restTz < B.providerFrozenKeys.size());
    if (weightKey < 0 || layoutWeights < 0 ||
        restTz >= B.providerFrozenKeys.size()) {
        return;
    }

    std::string error;
    const auto sample = [&](UsdTimeCode time,
                            const std::vector<RigExecValueOverride> &overrides,
                            const std::vector<RigExecUpstreamValue> &upstream) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, time, overrides, upstream,
                                       &inputs, &error));
        return inputs;
    };
    // The control digest, checked against the plain fold of the same
    // vector: every sample folded from its bytes, through a sorted map.
    const auto digest = [](const RigExecFrameInputs &inputs) {
        RigExecFrameInputs plain = inputs;
        plain.staticSamples.reset();
        plain.digestOrder.reset();
        CHECK(RigExecControlStateDigestible(inputs, inputs.overrides) ==
              RigExecControlStateDigestible(plain, plain.overrides));
        const uint64_t value =
            RigExecControlStateDigest(inputs, inputs.overrides);
        CHECK(value == RigExecControlStateDigest(plain, plain.overrides));
        return value;
    };
    const auto providerSample = [&B](const RigExecFrameInputs &inputs,
                                     size_t k) -> const RigExecSampledInput * {
        for (const RigExecSampledInput &value : inputs.values) {
            if (value.path == B.providerFrozenKeys[k]) {
                return &value;
            }
        }
        return nullptr;
    };
    // Every provider sample is a fresh read at the vector's time.
    const auto checkProviders = [&](const RigExecFrameInputs &inputs) {
        for (size_t k = 0; k < B.providerFrozenKeys.size(); ++k) {
            const UsdAttribute &attribute = B.providerLeaves.attributes[k];
            if (!attribute) {
                continue;
            }
            const RigExecSampledInput *found = providerSample(inputs, k);
            CHECK(found != nullptr);
            if (!found) {
                continue;
            }
            VtValue raw;
            const bool hasValue =
                attribute.Get(&raw, RigExecTimeCodeOf(inputs.ticks));
            CHECK(found->hasValue == hasValue);
            CHECK(found->valueBlocked ==
                  attribute.GetResolveInfo(RigExecTimeCodeOf(inputs.ticks))
                      .ValueIsBlocked());
            CHECK(RigExecBakedHeadValueSame(found->value, raw));
        }
    };
    const auto leafAt = [](const std::vector<std::vector<VtValue>> &rows,
                           int key) {
        return !rows.empty() && size_t(key) < rows[0].size()
                   ? rows[0][size_t(key)]
                   : VtValue();
    };
    const auto restTzAt = [&](const RigExecFrameInputs &inputs) {
        const RigExecSampledInput *found = providerSample(inputs, restTz);
        return found && found->value.IsHolding<GfMatrix4d>()
                   ? found->value.UncheckedGet<GfMatrix4d>()[3][2]
                   : -1.0;
    };

    // Two frames share the table and the recorded order; the animated
    // avars still move the digest.
    const RigExecFrameInputs at1 = sample(UsdTimeCode(1.0), {}, {});
    const RigExecFrameInputs at2 = sample(UsdTimeCode(2.0), {}, {});
    CHECK(at1.staticSamples != nullptr);
    CHECK(at1.staticSamples == at2.staticSamples);
    CHECK(at1.digestOrder != nullptr);
    CHECK(at1.digestOrder == at2.digestOrder);
    const RigExecSampledInput *served = providerSample(at2, restTz);
    CHECK(served != nullptr && served->staticSample >= 0);
    checkProviders(at1);
    checkProviders(at2);
    const uint64_t digest2 = digest(at2);
    CHECK(digest(at1) != digest2);
    const VtValue authoredWeight = leafAt(at2.revisionLeaves, weightKey);
    CHECK(authoredWeight.IsHolding<float>() &&
          authoredWeight.UncheckedGet<float>() == 1.0f);
    const VtValue authoredWeights = leafAt(at2.revisionLeaves, layoutWeights);
    CHECK(authoredWeights.IsHolding<VtFloatArray>());
    if (!authoredWeights.IsHolding<VtFloatArray>()) {
        return;
    }

    // An upstream value on a static revision leaf's read is read through,
    // and the next frame without it reads the stage again.
    RigExecUpstreamValue up;
    up.path = SdfPath("/Asset/Rig/Movers/Skin_0.inputs:defaultWeight");
    up.value = VtValue(0.5f);
    const RigExecFrameInputs upstreamed = sample(UsdTimeCode(2.0), {}, {up});
    CHECK(upstreamed.upstream.size() == 1);
    const VtValue upWeight = leafAt(upstreamed.revisionLeaves, weightKey);
    CHECK(upWeight.IsHolding<float>() &&
          upWeight.UncheckedGet<float>() == 0.5f);
    CHECK(digest(upstreamed) != digest2);
    const RigExecFrameInputs lifted = sample(UsdTimeCode(2.0), {}, {});
    CHECK(RigExecBakedHeadValueSame(leafAt(lifted.revisionLeaves, weightKey),
                                    authoredWeight));
    CHECK(digest(lifted) == digest2);

    // An override on a static layout leaf likewise.
    VtFloatArray painted = authoredWeights.UncheckedGet<VtFloatArray>();
    for (float &w : painted) {
        w = 1.0f - w;
    }
    RigExecValueOverride paint;
    paint.prim = SdfPath("/Asset/Rig/Movers/Skin_0");
    paint.attribute = TfToken("rigExec:jointWeights");
    paint.value = VtValue(painted);
    const RigExecFrameInputs overridden = sample(UsdTimeCode(2.0), {paint}, {});
    CHECK(RigExecBakedHeadValueSame(
        leafAt(overridden.revisionLeaves, layoutWeights), VtValue(painted)));
    CHECK(digest(overridden) != digest2);
    const RigExecFrameInputs released = sample(UsdTimeCode(2.0), {}, {});
    CHECK(RigExecBakedHeadValueSame(
        leafAt(released.revisionLeaves, layoutWeights), authoredWeights));
    CHECK(digest(released) == digest2);

    // A value edit reaches the next sample: a new table, the edited value,
    // a moved digest.
    const UsdAttribute restTzAttr = stage->GetAttributeAtPath(restTzPath);
    CHECK(restTzAttr.Set(restAt(0.75)));
    // The live run consumes mustSample before warming refreshes its table.
    // Persistent invalidation must still retire the old provider sample.
    RigExecBakedSampleSpaces(const_cast<RigExecBakedProgramImpl *>(&B),
                             UsdTimeCode(2.0), true);
    CHECK(!B.providerLeaves.mustSample[restTz]);
    const RigExecFrameInputs edited = sample(UsdTimeCode(2.0), {}, {});
    CHECK(edited.staticSamples != nullptr &&
          edited.staticSamples != at2.staticSamples);
    CHECK(restTzAt(edited) == 0.75);
    checkProviders(edited);
    CHECK(digest(edited) != digest2);
    CHECK(stage
              ->GetAttributeAtPath(
                  SdfPath("/Asset/Rig/Movers/Skin_0.rigExec:jointWeights"))
              .Set(painted));
    const RigExecFrameInputs repainted = sample(UsdTimeCode(2.0), {}, {});
    CHECK(RigExecBakedHeadValueSame(
        leafAt(repainted.revisionLeaves, layoutWeights), VtValue(painted)));

    // One time sample over the default: every numeric time reads it and
    // Default reads the default, so a table stands per Default-ness. A
    // second makes the read vary, and it is read at every sample.
    CHECK(restTzAttr.Set(restAt(1.25), UsdTimeCode(3.0)));
    const RigExecFrameInputs keyed = sample(UsdTimeCode(2.0), {}, {});
    CHECK(restTzAt(keyed) == 1.25);
    checkProviders(keyed);
    digest(keyed);
    const RigExecFrameInputs atDefault = sample(UsdTimeCode::Default(), {}, {});
    CHECK(restTzAt(atDefault) == 0.75);
    checkProviders(atDefault);
    digest(atDefault);
    CHECK(atDefault.staticSamples != nullptr &&
          atDefault.staticSamples != keyed.staticSamples);
    // Alternating the two keeps both tables: each is read once per state.
    const RigExecFrameInputs keyedAgain = sample(UsdTimeCode(2.0), {}, {});
    CHECK(restTzAt(keyedAgain) == 1.25);
    CHECK(keyedAgain.staticSamples != nullptr &&
          keyedAgain.staticSamples == keyed.staticSamples);
    const RigExecFrameInputs defaultAgain =
        sample(UsdTimeCode::Default(), {}, {});
    CHECK(restTzAt(defaultAgain) == 0.75);
    CHECK(defaultAgain.staticSamples == atDefault.staticSamples);
    CHECK(restTzAttr.Set(restAt(2.5), UsdTimeCode(4.0)));
    for (const double t : {3.0, 3.5, 4.0}) {
        const RigExecFrameInputs varying = sample(UsdTimeCode(t), {}, {});
        const RigExecSampledInput *tz = providerSample(varying, restTz);
        CHECK(tz != nullptr && tz->staticSample < 0);
        checkProviders(varying);
        digest(varying);
    }

    // The burst route serves the same table and digests the same.
    RigExecChainSampleBindings bindings;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bindings, &error));
    RigExecBurstSampleCache cache;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), bindings, {},
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    for (const double t : {3.0, 4.0, 3.0}) {
        RigExecFrameInputs burst;
        CHECK(RigExecSampleFrameInputsWithBurstCache(
            evaluator, UsdTimeCode(t), {}, &cache, &burst, &error));
        const RigExecFrameInputs plain = sample(UsdTimeCode(t), {}, {});
        CHECK(burst.staticSamples == plain.staticSamples);
        CHECK(burst.values.size() == plain.values.size());
        for (size_t i = 0; i < burst.values.size() && i < plain.values.size();
             ++i) {
            CHECK(burst.values[i].path == plain.values[i].path);
            // A read the burst serves from its own maps (a chain base)
            // carries no table mark; every other read shares the table.
            if (burst.values[i].burstSampleRoute == RigExecBurstRouteFresh) {
                CHECK(burst.values[i].staticSample ==
                      plain.values[i].staticSample);
            }
            CHECK(RigExecBakedHeadValueSame(burst.values[i].value,
                                            plain.values[i].value));
        }
        CHECK(RigExecControlStateDigestWithBurstCache(burst, {}, &cache) ==
              digest(plain));
    }

    // Only the verifier's messages are counted here; any other error stays
    // posted, and is reported when the mark goes out of scope.
    size_t verifyFailures = 0;
    for (auto it = mark.GetBegin(); it != mark.GetEnd(); ++it) {
        if (it->GetCommentary().find("frozen static") != std::string::npos) {
            std::printf("FAIL %s\n", it->GetCommentary().c_str());
            ++verifyFailures;
        }
    }
    CHECK(verifyFailures == 0);
}

// Compiles \p evaluator and runs \p time with RIGEXEC_VERIFY_FROZEN_STATIC
// set: read at Build, so it stands for this program alone.
void
CompileUnderStaticVerify(RigExecRigEvaluator *evaluator, UsdTimeCode time)
{
    const std::string knob("RIGEXEC_VERIFY_FROZEN_STATIC");
    const std::string saved = TfGetenv(knob);
    TfSetenv(knob, "1");
    CHECK(evaluator->Compile());
    CHECK(evaluator->Evaluate(time).valid);
    if (saved.empty()) {
        TfUnsetenv(knob);
    } else {
        TfSetenv(knob, saved);
    }
}

// The static verifier's failures posted since \p mark. Any other error
// stays posted, and is reported when the mark goes out of scope.
size_t
StaticVerifyFailures(const TfErrorMark &mark)
{
    size_t failed = 0;
    for (auto it = mark.GetBegin(); it != mark.GetEnd(); ++it) {
        if (it->GetCommentary().find("frozen static") != std::string::npos) {
            std::printf("FAIL %s\n", it->GetCommentary().c_str());
            ++failed;
        }
    }
    return failed;
}

// \p inputs' control digest, checked against the plain fold of the same
// vector: every sample folded from its bytes, through a sorted map.
uint64_t
DigestMatchingPlainFold(const RigExecFrameInputs &inputs)
{
    RigExecFrameInputs plain = inputs;
    plain.staticSamples.reset();
    plain.digestOrder.reset();
    const uint64_t value = RigExecControlStateDigest(inputs, inputs.overrides);
    CHECK(value == RigExecControlStateDigest(plain, plain.overrides));
    return value;
}

// The first sample \p inputs holds at \p path (the one Find answers), or
// null.
const RigExecSampledInput *
FirstSampleNamed(const RigExecFrameInputs &inputs, const SdfPath &path)
{
    for (const RigExecSampledInput &value : inputs.values) {
        if (value.path == path) {
            return &value;
        }
    }
    return nullptr;
}

// The samplers serve every source-backed binding (a direct numeric
// argument with no time samples, read through its query) from the sampler
// memo's table: on the biped every sample only such bindings take is a
// table copy at two frames of a trusted-route vector, each checked against
// a fresh read under RIGEXEC_VERIFY_FROZEN_STATIC, and the vectors digest
// as their plain folds.
void
TestTheSamplerServesSourceBackedReads(const std::string &examplesDir)
{
    if (RigExecSampledOut("biped/Biped.usda",
                          "TestTheSamplerServesSourceBackedReads")) {
        return;
    }
    UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/biped/Biped.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath rig("/Biped/Rig");
    CHECK(stage->GetPrimAtPath(rig));
    TfErrorMark mark;
    RigExecRigEvaluator evaluator(stage, rig);
    CompileUnderStaticVerify(&evaluator, UsdTimeCode(1.0));
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    CHECK(B.verifyFrozenStatic);
    CHECK(!B.sourceBackedPaths.empty());
    // The paths no other binding samples under the same key.
    std::set<SdfPath> sourceOnly = B.sourceBackedPaths;
    frozenDetail::_ForEachPatchableInput(B, [&sourceOnly](const auto &input) {
        if (!input.sourceBacked && input.head) {
            sourceOnly.erase(input.head.GetPath());
        }
    });
    CHECK(!sourceOnly.empty());
    RigExecChainSampleBindings bindings;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bindings, &error));
    std::shared_ptr<const RigExecFrozenStaticSamples> table;
    for (const double t : {1.0, 2.0}) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputsWithTrustedChainBindings(
            evaluator, UsdTimeCode(t), {}, bindings, &inputs, &error));
        size_t served = 0, read = 0;
        for (const RigExecSampledInput &value : inputs.values) {
            if (!sourceOnly.count(value.path)) {
                continue;
            }
            if (value.staticSample >= 0) {
                ++served;
            } else {
                ++read;
            }
        }
        std::printf("biped frame %g: %zu source-backed samples served, "
                    "%zu read\n",
                    t, served, read);
        CHECK(served > 0);
        CHECK(read == 0);
        CHECK(inputs.staticSamples != nullptr);
        if (table) {
            CHECK(inputs.staticSamples == table);
        }
        table = inputs.staticSamples;
        DigestMatchingPlainFold(inputs);
    }
    CHECK(StaticVerifyFailures(mark) == 0);
}

// A Default edit of a source-backed rest argument reaches the very next
// vector as a table copy of the new value, and its key. The tiny rig's
// AlongY.rest:tx is authored before the build, so its query reads the
// spec the edit changes.
void
TestASourceBackedEditReachesTheNextVector()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath restTxPath("/Asset/Rig/AlongY.rest:tx");
    const UsdAttribute restTx = stage->GetAttributeAtPath(restTxPath);
    CHECK(restTx);
    if (!restTx) {
        return;
    }
    CHECK(restTx.Set(0.25));
    TfErrorMark mark;
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CompileUnderStaticVerify(&evaluator, UsdTimeCode(1.0));
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    CHECK(rigExec::RigExecBakedProgramAccess::StepGraph(*program)
              .sourceBackedPaths.count(restTxPath) == 1);
    RigExecChainSampleBindings bindings;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bindings, &error));
    const auto sampleAt = [&](double t) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputsWithTrustedChainBindings(
            evaluator, UsdTimeCode(t), {}, bindings, &inputs, &error));
        return inputs;
    };
    // The served value: a table copy, or -1.
    const auto restTxServed = [&restTxPath](const RigExecFrameInputs &inputs) {
        const RigExecSampledInput *found = FirstSampleNamed(inputs, restTxPath);
        return found && found->staticSample >= 0 &&
                       found->value.IsHolding<double>()
                   ? found->value.UncheckedGet<double>()
                   : -1.0;
    };
    const RigExecFrameInputs before = sampleAt(2.0);
    CHECK(restTxServed(before) == 0.25);
    CHECK(restTxServed(sampleAt(3.0)) == 0.25);
    CHECK(restTx.Set(0.5));
    const RigExecFrameInputs after = sampleAt(2.0);
    CHECK(restTxServed(after) == 0.5);
    CHECK(after.staticSamples != nullptr &&
          after.staticSamples != before.staticSamples);
    CHECK(DigestMatchingPlainFold(after) != DigestMatchingPlainFold(before));
    CHECK(StaticVerifyFailures(mark) == 0);
}

// The sampler serves a ladder whose reads the table all holds without
// visiting its bindings. What it serves stays what a program compiled now
// samples, value by value and digest by digest, past an edit, an override
// and its release, and the first keys of an argument that was constant.
void
TestHeldLaddersFollowTheirArguments()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig"), control("/Asset/Rig/AlongY");
    const TfToken name("rest:tx");
    const UsdAttribute restTx =
        stage->GetPrimAtPath(control).GetAttribute(name);
    CHECK(restTx && restTx.Set(0.25));
    TfErrorMark mark;
    RigExecRigEvaluator evaluator(stage, rig);
    CompileUnderStaticVerify(&evaluator, UsdTimeCode(1.0));
    const auto sampleOf = [&](RigExecRigEvaluator *from, double t,
                              const std::vector<RigExecValueOverride> &held) {
        std::string error;
        RigExecFrameInputs inputs;
        CHECK(from->Evaluate(UsdTimeCode(t)).valid);
        CHECK(RigExecSampleFrameInputs(*from, UsdTimeCode(t), held, &inputs,
                                       &error));
        return inputs;
    };
    // The digest of the vector at \p t, which must be a new program's.
    const auto digestAt = [&](double t,
                              const std::vector<RigExecValueOverride> &held) {
        const RigExecFrameInputs inputs = sampleOf(&evaluator, t, held);
        RigExecRigEvaluator now(stage, rig);
        CHECK(now.Compile());
        const RigExecFrameInputs fresh = sampleOf(&now, t, held);
        CHECK(inputs.values.size() == fresh.values.size());
        for (size_t i = 0; i < inputs.values.size() && i < fresh.values.size();
             ++i) {
            CHECK(inputs.values[i].path == fresh.values[i].path);
            CHECK(inputs.values[i].hasValue == fresh.values[i].hasValue);
            CHECK(RigExecBakedHeadValueSame(inputs.values[i].value,
                                            fresh.values[i].value));
        }
        CHECK(DigestMatchingPlainFold(inputs) ==
              DigestMatchingPlainFold(fresh));
        return DigestMatchingPlainFold(inputs);
    };
    // The first vector records what the ladders sample, the rest are served.
    digestAt(1.0, {});
    const uint64_t at2 = digestAt(2.0, {});
    CHECK(digestAt(2.0, {}) == at2);

    RigExecValueOverride drag;
    drag.prim = control;
    drag.attribute = name;
    drag.value = VtValue(4.0);
    const uint64_t dragged = digestAt(2.0, {drag});
    CHECK(dragged != at2);
    drag.value = VtValue(5.0);
    CHECK(digestAt(2.0, {drag}) != dragged);
    CHECK(digestAt(2.0, {}) == at2);

    CHECK(restTx.Set(0.5));
    const uint64_t edited = digestAt(2.0, {});
    CHECK(edited != at2);
    CHECK(digestAt(2.0, {}) == edited);
    CHECK(restTx.Set(0.25));
    CHECK(digestAt(2.0, {}) == at2);

    CHECK(restTx.Set(1.0, UsdTimeCode(2.0)));
    CHECK(restTx.Set(2.0, UsdTimeCode(3.0)));
    const auto keyedAt = [&](double t) {
        const RigExecFrameInputs inputs = sampleOf(&evaluator, t, {});
        const RigExecSampledInput *found =
            FirstSampleNamed(inputs, restTx.GetPath());
        return found && found->value.IsHolding<double>()
                   ? found->value.UncheckedGet<double>()
                   : -1.0;
    };
    CHECK(digestAt(2.0, {}) != at2);
    CHECK(keyedAt(2.0) == 1.0);
    digestAt(3.0, {});
    CHECK(keyedAt(3.0) == 2.0);
    CHECK(StaticVerifyFailures(mark) == 0);
}

// The pinned sampler serves the chain and derived base reads and the blend
// channel reads that cannot move with the time from the sampler memo's
// table (examples/04_BlendShapeFace.usda; session-layer opinions written
// before the build hold the brow weight static and give the base points
// the spec a later edit changes): table copies at two frames, checked
// against fresh reads under RIGEXEC_VERIFY_FROZEN_STATIC, while the
// animated smile weight is read per frame. An override standing on the
// held weight is read fresh and lifts with it; an edit of the base points
// reaches the next vector.
void
TestTheSamplerServesStaticBasesAndBlends(const std::string &examplesDir)
{
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/04_BlendShapeFace.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath basePath("/FaceAsset/Geom/FaceCard.points");
    const SdfPath smileWeight("/FaceAsset/Rig/BlendInputs/Smile.inputs:weight");
    const SdfPath browWeight(
        "/FaceAsset/Rig/BlendInputs/BrowRaise.inputs:weight");
    stage->SetEditTarget(stage->GetSessionLayer());
    const UsdAttribute points = stage->GetAttributeAtPath(basePath);
    VtVec3fArray authored;
    CHECK(points && points.Get(&authored, UsdTimeCode::Default()));
    CHECK(!authored.empty());
    if (authored.empty()) {
        return;
    }
    CHECK(points.Set(authored));
    const UsdAttribute brow = stage->GetAttributeAtPath(browWeight);
    CHECK(brow && brow.Set(0.6f));
    CHECK(!brow.ValueMightBeTimeVarying());
    CHECK(stage->GetAttributeAtPath(smileWeight).ValueMightBeTimeVarying());

    TfErrorMark mark;
    RigExecRigEvaluator evaluator(stage, SdfPath("/FaceAsset/Rig"));
    CompileUnderStaticVerify(&evaluator, UsdTimeCode(1001.0));
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    CHECK(B.verifyFrozenStatic);
    CHECK(B.chains.size() == 1);
    // Every read the memo can hold here: the brow weight, the bases, and
    // each blend sample's activation and dense points.
    std::vector<SdfPath> held{browWeight};
    for (const RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        held.push_back(chain.target);
        for (const RigExecBakedProgramImpl::GeomChain::Derived &derived :
             chain.derived) {
            if (derived.baseQuery.IsValid()) {
                held.push_back(derived.target);
            }
        }
        for (const RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            for (const RigExecBakedProgramImpl::GeomBlendChannel &channel :
                 revision.blendChannels) {
                for (const RigExecBakedProgramImpl::GeomBlendChannel::Sample
                         &blendSample : channel.samples) {
                    held.push_back(blendSample.activation.GetPath());
                    if (blendSample.points.IsValid()) {
                        held.push_back(frozenDetail::_FrozenBlendInputKey(
                            blendSample.samplePath,
                            frozenDetail::_frozenInputKeyTokens->blendPoints));
                    }
                }
            }
        }
    }
    // The brow weight, the base, and three samples' activations and points.
    CHECK(held.size() >= 8);

    std::string error;
    const auto sampleAt =
        [&](double t, const std::vector<RigExecValueOverride> &overrides) {
            RigExecFrameInputs inputs;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(t), overrides,
                                           &inputs, &error));
            return inputs;
        };
    const auto served = [](const RigExecFrameInputs &inputs,
                           const SdfPath &path) {
        const RigExecSampledInput *found = FirstSampleNamed(inputs, path);
        return found != nullptr && found->staticSample >= 0;
    };
    const auto floatAt = [](const RigExecFrameInputs &inputs,
                            const SdfPath &path) {
        const RigExecSampledInput *found = FirstSampleNamed(inputs, path);
        return found && found->value.IsHolding<float>()
                   ? found->value.UncheckedGet<float>()
                   : -1.0f;
    };
    const auto checkHeld = [&](const RigExecFrameInputs &inputs,
                               const SdfPath &except, const char *what) {
        for (const SdfPath &path : held) {
            if (path != except && !served(inputs, path)) {
                std::printf("FAIL %s: <%s> is not a table copy\n", what,
                            path.GetText());
                ++failures;
            }
        }
    };
    std::shared_ptr<const RigExecFrozenStaticSamples> table;
    for (const double t : {1001.0, 1002.0}) {
        const RigExecFrameInputs inputs = sampleAt(t, {});
        checkHeld(inputs, SdfPath(), "a frame");
        const RigExecSampledInput *smile =
            FirstSampleNamed(inputs, smileWeight);
        CHECK(smile != nullptr && smile->staticSample < 0);
        CHECK(floatAt(inputs, browWeight) == 0.6f);
        CHECK(inputs.staticSamples != nullptr);
        if (table) {
            CHECK(inputs.staticSamples == table);
        }
        table = inputs.staticSamples;
        DigestMatchingPlainFold(inputs);
    }

    // An override on the held weight is read through, the rest still
    // served; released, the weight is served again.
    RigExecValueOverride drag;
    drag.prim = SdfPath("/FaceAsset/Rig/BlendInputs/BrowRaise");
    drag.attribute = TfToken("inputs:weight");
    drag.value = VtValue(0.2f);
    const RigExecFrameInputs dragged = sampleAt(1002.0, {drag});
    CHECK(!served(dragged, browWeight));
    CHECK(floatAt(dragged, browWeight) == 0.2f);
    checkHeld(dragged, browWeight, "a held drag");
    const RigExecFrameInputs released = sampleAt(1002.0, {});
    CHECK(served(released, browWeight));
    CHECK(floatAt(released, browWeight) == 0.6f);
    CHECK(DigestMatchingPlainFold(dragged) !=
          DigestMatchingPlainFold(released));

    // An edit of the base points: a new table holding the edited points.
    VtVec3fArray moved = authored;
    moved[0] = GfVec3f(moved[0][0], moved[0][1], 0.5f);
    CHECK(points.Set(moved));
    const RigExecFrameInputs edited = sampleAt(1002.0, {});
    const RigExecSampledInput *base = FirstSampleNamed(edited, basePath);
    CHECK(base != nullptr && base->staticSample >= 0);
    CHECK(base != nullptr && base->value.IsHolding<VtVec3fArray>() &&
          base->value.UncheckedGet<VtVec3fArray>() == moved);
    CHECK(edited.staticSamples != nullptr &&
          edited.staticSamples != released.staticSamples);
    CHECK(StaticVerifyFailures(mark) == 0);
}

// A burst memoizes a read through the resolved inputs only while nothing
// on its walk can move with the time. The smile weight of
// examples/04_BlendShapeFace.usda (a rig with no property chain) holds a
// session-layer default and connects to a keyed float `driver`: its head
// cannot vary, its walk can. The burst re-reads it every frame, as the
// plain sampler does, and still memoizes the static activations.
void
TestABurstRereadsAConnectedAnimatedWeight(const std::string &examplesDir)
{
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/04_BlendShapeFace.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath smilePath("/FaceAsset/Rig/BlendInputs/Smile");
    const SdfPath weightPath =
        smilePath.AppendProperty(TfToken("inputs:weight"));
    const SdfPath driverPath = smilePath.AppendProperty(TfToken("driver"));
    const SdfPath activationPath(
        "/FaceAsset/Rig/BlendInputs/Smile/Half.rigExec:activation");
    stage->SetEditTarget(stage->GetSessionLayer());
    const UsdPrim smile = stage->GetPrimAtPath(smilePath);
    CHECK(smile);
    if (!smile) {
        return;
    }
    const UsdAttribute driver =
        smile.CreateAttribute(TfToken("driver"), SdfValueTypeNames->Float);
    CHECK(driver.Set(0.0f, UsdTimeCode(1.0)));
    CHECK(driver.Set(1.0f, UsdTimeCode(3.0)));
    const UsdAttribute weight = stage->GetAttributeAtPath(weightPath);
    CHECK(weight && weight.Set(0.0f));
    CHECK(weight.SetConnections({driverPath}));
    CHECK(!weight.ValueMightBeTimeVarying());
    CHECK(driver.ValueMightBeTimeVarying());

    RigExecRigEvaluator evaluator(stage, SdfPath("/FaceAsset/Rig"));
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (const std::string &e : errors) {
        std::printf("connected weight compile: %s\n", e.c_str());
    }
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    RigExecChainSampleBindings bindings;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bindings, &error));
    // No chain bound: the burst's resolved route memoizes.
    CHECK(bindings.chains.empty());
    RigExecBurstSampleCache cache;
    CHECK(RigExecBuildBurstSampleCache(
        *program, bindings, {},
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    CHECK(cache.usable);
    const auto weightAt = [&weightPath](const RigExecFrameInputs &inputs) {
        const RigExecSampledInput *found = FirstSampleNamed(inputs, weightPath);
        return found && found->value.IsHolding<float>()
                   ? found->value.UncheckedGet<float>()
                   : -1.0f;
    };
    const float driven[] = {0.0f, 0.5f, 1.0f};
    for (int frame = 1; frame <= 3; ++frame) {
        const UsdTimeCode time{double(frame)};
        RigExecFrameInputs plain, burst;
        CHECK(RigExecSampleFrameInputsWithChainBindings(
            evaluator, time, {}, bindings, &plain, &error));
        CHECK(RigExecSampleFrameInputsWithBurstCache(evaluator, time, {},
                                                     &cache, &burst, &error));
        CHECK(weightAt(plain) == driven[frame - 1]);
        CHECK(weightAt(burst) == weightAt(plain));
        CHECK(RigExecControlStateDigestWithBurstCache(burst, {}, &cache) ==
              RigExecControlStateDigest(plain, {}));
    }
    CHECK(cache.staticResolved.count(weightPath) == 0);
    CHECK(cache.staticResolved.count(activationPath) == 1);
}

// Every path a frozen worker would otherwise build travels with the job or
// the snapshot: each override's property path rides the vector beside it
// (RigExecFrameInputs::overridePaths), and the worker places the drag from
// it. A vector whose two lists disagree declines rather than build one.
void
TestOverridePathsTravelWithTheJob()
{
    UsdStageRefPtr stage = MakeChainedRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    evaluator.SetInteractiveOverrides({drag});
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    std::string error;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs dragged;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                   &dragged, &error));
    CHECK(dragged.overrides.size() == 1);
    CHECK(dragged.overridePaths.size() == 1 &&
          dragged.overridePaths[0] == SdfPath("/Asset/Rig/AlongX.avars:tx"));
    RigExecCancellationSource cancellation;
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, frozen, dragged, &cancellation, nullptr);
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live.valid);
    CheckPosesBitIdentical("drag placed from the job's paths", live, warmed);

    RigExecFrameInputs pathless = dragged;
    pathless.overridePaths.clear();
    bool ran = true;
    RunWarmingJob(&evaluator, rig, frozen, pathless, &cancellation, &ran);
    CHECK(!ran);
    evaluator.SetInteractiveOverrides({});
}

// Increment C at the API level: an avar default edit patches the live
// program in place (same program object, same compiled rig, moved region digest),
// and carrying the region onto a copy of the snapshot warms
// bit-identically -- while the unpatched snapshot provably does not, which
// is what makes the copy load-bearing rather than ceremonial.
void
TestPatchFrozenAvarConstants()
{
    _TinyRigOptions options;
    options.staticTx = true;
    UsdStageRefPtr stage = MakeTinyRigWith(options);
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    const uint64_t regionBefore = RigExecFrozenAvarRegionDigest(*program);
    std::string error;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);

    // The edit: a new tx default, patched in place, not rebuilt.
    stage->GetAttributeAtPath(SdfPath("/Asset/Rig/AlongX.avars:tx"))
        .Set(TinyTx(2.0) + 1.5);
    CHECK(evaluator.GetBakedProgram() == program);
    const RigExecBakedProgram *liveProgram = evaluator.GetBakedProgram();
    CHECK(liveProgram != nullptr);
    CHECK(RigExecFrozenAvarRegionDigest(*liveProgram) != regionBefore);

    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);

    // The stale snapshot warms the old constant: mismatches, as it must.
    {
        const RigExecRigPose stale =
            RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
        CHECK(stale.valid);
        RigExecRigPose diff;
        RigExecComparePoses(live3, stale, &diff);
        CHECK(diff.comparisonMismatches != 0);
    }

    // The patched copy warms bit-identically, and the base is untouched
    // (jobs already holding it run on).
    std::shared_ptr<const RigExecFrozenProgram> patched;
    CHECK(RigExecPatchFrozenAvarConstants(*frozen, *liveProgram, &patched,
                                          &error));
    CHECK(patched != nullptr);
    CHECK(patched.get() != frozen.get());
    CHECK(patched->program == frozen->program);
    CHECK(patched->bindings == frozen->bindings);
    CHECK(patched->avarPatch && patched->avarPatch->basis == patched.get());
    CHECK(!frozen->avarPatch);
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, patched, at3, &cancellation, nullptr);
    CheckPosesBitIdentical("warmed frame 3 under patched constants", live3,
                           warmed3);

    // A queued patch owns its values even if another edit lands before the
    // worker materializes it. The worker receives no live program or stage.
    std::shared_ptr<const RigExecFrozenAvarPatch> captured;
    CHECK(RigExecCaptureFrozenAvarPatch(*frozen, *liveProgram, &captured,
                                        &error));
    stage->GetAttributeAtPath(SdfPath("/Asset/Rig/AlongX.avars:tx"))
        .Set(TinyTx(2.0) + 9.0);
    std::shared_ptr<const RigExecFrozenProgram> detached;
    bool applied = false;
    std::thread worker([&] {
        applied =
            RigExecApplyFrozenAvarPatch(*frozen, *captured, &detached, &error);
    });
    worker.join();
    CHECK(applied && detached);
    if (detached) {
        const auto queued = RunWarmingJob(&evaluator, rig, detached, at3,
                                          &cancellation, nullptr);
        CheckPosesBitIdentical("detached patch preserves queued values", live3,
                               queued);
    }
    CHECK(!RigExecApplyFrozenAvarPatch(*patched, *captured, &detached, &error));
    std::shared_ptr<const RigExecFrozenAvarPatch> newer;
    CHECK(RigExecCaptureFrozenAvarPatch(*frozen, *liveProgram, &newer, &error));
    const auto newerLive = evaluator.Evaluate(UsdTimeCode(3.0));
    std::shared_ptr<const RigExecFrozenProgram> repatched;
    CHECK(RigExecPatchFrozenAvarConstants(*patched, *liveProgram, &repatched,
                                          &error));
    CHECK(repatched && repatched->program == frozen->program);
    CHECK(repatched && repatched->bindings == frozen->bindings);
    if (repatched) {
        CHECK(!RigExecFrozenSnapshotOwesLiveEdits(*repatched, *liveProgram));
        const auto result = RunWarmingJob(&evaluator, rig, repatched, at3,
                                          &cancellation, nullptr);
        CheckPosesBitIdentical("successive snapshot patches", newerLive,
                               result);
        const auto retained = RunWarmingJob(&evaluator, rig, patched, at3,
                                            &cancellation, nullptr);
        CheckPosesBitIdentical("retained patched snapshot", live3, retained);
    }
    const auto original =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = liveProgram->GetProviderCount();
    context.varyingInputCount = at3.values.size();
    if (evaluator.GetSolverGuidesEnabled())
        context.flags |= kRigExecFrozenSolverGuidesEnabled;
    if (evaluator.GetPublishWeightFields())
        context.flags |= kRigExecFrozenPublishWeightFields;
    const auto runPatch = [&](const RigExecFrozenAvarPatch *value,
                              const RigExecRigPose &expected) {
        context.avarPatch = value;
        const auto result = RigExecEvaluateFrozen(
            context, at3, RigExecMakeProductionStepRunner());
        CheckPosesBitIdentical("retained lane places detached edits", expected,
                               result);
    };
    runPatch(captured.get(), live3);
    runPatch(captured.get(), live3);
    runPatch(newer.get(), newerLive);
    runPatch(captured.get(), live3);
    runPatch(nullptr, original);
}

// The runner still declines where it cannot prove bit-identity: no frozen
// program, a refusal flag, a stale chain sample, a mistyped holding, and a
// snapshot/vector mismatch each hand the generation back.
void
TestProductionRunnerDeclinesWithoutProof()
{
    UsdStageRefPtr stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen));
    std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at2;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &at2));
    RigExecCancellationSource cancellation;

    // No program: decline.
    {
        RigExecFrozenEvalContext context;
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.generation = cancellation.Serial();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = at2.values.size();
        context.frozen = nullptr;
        const RigExecRigPose pose = RigExecEvaluateFrozen(
            context, at2, RigExecMakeProductionStepRunner(),
            cancellation.Token(context.generation));
        CHECK(!pose.valid);
    }
    // A stale chain mark: decline.
    {
        RigExecFrameInputs stale = at2;
        CHECK(!stale.values.empty());
        stale.values[0].viaChain = true;
        CHECK(stale.HasChainResolvedInputs());
        bool ran = true;
        const RigExecRigPose pose =
            RunWarmingJob(&evaluator, rig, frozen, stale, &cancellation, &ran);
        CHECK(!pose.valid);
        CHECK(!ran);
    }
    // A mistyped holding: decline.
    {
        RigExecFrameInputs mistyped = at2;
        CHECK(!mistyped.values.empty());
        mistyped.values[0].value = VtValue(TfToken("not-a-number"));
        mistyped.values[0].hasValue = true;
        const RigExecRigPose pose = RunWarmingJob(
            &evaluator, rig, frozen, mistyped, &cancellation, nullptr);
        CHECK(!pose.valid);
    }
}

// Stream B: the frozen worker entry through an injected serial kernel.

// A deterministic serial kernel standing in for the baked serial executor:
// reads every sampled double, works the private arena, and publishes one
// array. Bit-sensitive on purpose (division and square roots), so any
// aliasing, truncation, or cross-run leak changes the bytes.
bool
TestKernel(const RigExecFrozenEvalContext &context,
           const RigExecFrameInputs &inputs, RigExecFrozenArena &arena,
           RigExecRigPose *pose)
{
    if (!pose || arena.Size() < 4) {
        return false;
    }
    double acc = double(context.slotCount);
    for (const RigExecSampledInput &sampled : inputs.values) {
        if (sampled.hasValue && sampled.value.IsHolding<double>()) {
            acc += sampled.value.UncheckedGet<double>();
        }
    }
    arena.Data()[0] = acc;
    for (size_t i = 1; i < 4; ++i) {
        arena.Data()[i] = arena.Data()[i - 1] / 1.25 + 0.5;
    }
    VtDoubleArray published(4);
    for (size_t i = 0; i < 4; ++i) {
        published[i] = arena.Data()[i] * arena.Data()[i] + double(i);
        published[i] = published[i] / (published[i] + 1.0);
    }
    pose->movedProperties[SdfPath("/FrozenTest.out")] = VtValue(published);
    pose->executedOpCount = 1;
    pose->valid = true;
    return true;
}

RigExecFrameInputs
TestInputs()
{
    RigExecFrameInputs inputs;
    inputs.ticks = RigExecTicksOf(UsdTimeCode(3.0));
    inputs.Add(SdfPath("/Rig/A.avars:tx"), VtValue(1.5));
    inputs.Add(SdfPath("/Rig/A.avars:ty"), VtValue(-2.25));
    inputs.Add(SdfPath("/Rig/B.avars:tx"), VtValue(), /*hasValue=*/false);
    return inputs;
}

RigExecFrozenEvalContext
TestContext(const RigExecFrameInputs &inputs)
{
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = 0x1234;
    context.generation = 0;
    context.slotCount = 8;
    context.programDigest = 0xabcd;
    context.varyingInputCount = inputs.values.size();
    return context;
}

const VtDoubleArray *
TestOutput(const RigExecRigPose &pose)
{
    const auto found =
        ReadFrame(pose).movedProperties.find(SdfPath("/FrozenTest.out"));
    if (found == ReadFrame(pose).movedProperties.end() ||
        !found->second.IsHolding<VtDoubleArray>()) {
        return nullptr;
    }
    return &found->second.UncheckedGet<VtDoubleArray>();
}

// The frozen entry is bit-identical across runs and equivalent to the same
// kernel run directly: same bytes, same counts, same time. Mutating the
// input vector after a run moves no published byte (no aliasing).
void
TestFrozenRunIsBitIdentical()
{
    const RigExecFrameInputs inputs = TestInputs();
    const RigExecFrozenEvalContext context = TestContext(inputs);

    const RigExecRigPose first =
        RigExecEvaluateFrozen(context, inputs, TestKernel);
    const RigExecRigPose second =
        RigExecEvaluateFrozen(context, inputs, TestKernel);
    CHECK(first.valid);
    CHECK(second.valid);
    CHECK(first.ticks == RigExecTicksOf(UsdTimeCode(3.0)));
    CHECK(first.executedOpCount == 1);
    const VtDoubleArray *a = TestOutput(first);
    const VtDoubleArray *b = TestOutput(second);
    CHECK(a != nullptr);
    CHECK(b != nullptr);
    CHECK(a->size() == b->size());
    CHECK(std::memcmp(a->cdata(), b->cdata(), a->size() * sizeof(double)) == 0);

    // The same kernel outside the frozen entry publishes the same bytes:
    // the machinery (arena, serial scope, checks) preserves bit-identity.
    RigExecFrozenArena directArena(context.slotCount);
    RigExecRigPose direct;
    direct.ticks = inputs.ticks;
    CHECK(TestKernel(context, inputs, directArena, &direct));
    const VtDoubleArray *c = TestOutput(direct);
    CHECK(c != nullptr);
    CHECK(c->size() == a->size());
    CHECK(std::memcmp(c->cdata(), a->cdata(), c->size() * sizeof(double)) == 0);

    // No aliasing: the pose owns its bytes, not a view of the inputs.
    RigExecFrameInputs mutated = inputs;
    const RigExecRigPose before =
        RigExecEvaluateFrozen(context, mutated, TestKernel);
    const VtDoubleArray beforeBytes = *TestOutput(before);
    mutated.values[0].value = VtValue(999.0);
    const VtDoubleArray *after = TestOutput(before);
    CHECK(after != nullptr);
    CHECK(after->size() == beforeBytes.size());
    CHECK(std::memcmp(after->cdata(), beforeBytes.cdata(),
                      after->size() * sizeof(double)) == 0);
    // ... while a genuinely different input vector publishes genuinely
    // different bytes: the equality above is isolation, not insensitivity.
    RigExecFrozenEvalContext mutatedContext = TestContext(mutated);
    const RigExecRigPose rerun =
        RigExecEvaluateFrozen(mutatedContext, mutated, TestKernel);
    CHECK(rerun.valid);
    const VtDoubleArray *rerunOut = TestOutput(rerun);
    CHECK(rerunOut != nullptr);
    CHECK(std::memcmp(rerunOut->cdata(), beforeBytes.cdata(),
                      rerunOut->size() * sizeof(double)) != 0);
}

// Every inconsistency declines: a wrong compiled rig, a truncated vector, a null
// or refusing runner, and a runner that leaves valid down. All decline at
// the requested time, sending the caller down the live path.
void
TestInconsistentRequestsDecline()
{
    const RigExecFrameInputs inputs = TestInputs();

    RigExecFrozenEvalContext wrongCompiledRig = TestContext(inputs);
    wrongCompiledRig.compiledRigSignature = 0xdead;
    // The compiled rig pin is checked by the caller against the standing compiled rig;
    // here the mismatch is simulated by a runner that refuses it, which
    // must still decline rather than run.
    auto compiledRigChecked = [](const RigExecFrozenEvalContext &context,
                                 const RigExecFrameInputs &in,
                                 RigExecFrozenArena &arena,
                                 RigExecRigPose *pose) {
        if (context.compiledRigSignature != 0x1234) {
            return false;
        }
        return TestKernel(context, in, arena, pose);
    };
    CHECK(!RigExecEvaluateFrozen(wrongCompiledRig, inputs, compiledRigChecked)
               .valid);

    RigExecFrozenEvalContext truncated = TestContext(inputs);
    truncated.varyingInputCount = inputs.values.size() + 1;
    const RigExecRigPose short_ =
        RigExecEvaluateFrozen(truncated, inputs, TestKernel);
    CHECK(!short_.valid);
    CHECK(short_.ticks == RigExecTicksOf(UsdTimeCode(3.0)));

    RigExecFrozenEvalContext context = TestContext(inputs);
    CHECK(!RigExecEvaluateFrozen(context, inputs, RigExecFrozenStepRunner())
               .valid);
    auto refusing = [](const RigExecFrozenEvalContext &,
                       const RigExecFrameInputs &, RigExecFrozenArena &,
                       RigExecRigPose *) { return false; };
    CHECK(!RigExecEvaluateFrozen(context, inputs, refusing).valid);
    auto silent = [](const RigExecFrozenEvalContext &,
                     const RigExecFrameInputs &, RigExecFrozenArena &,
                     RigExecRigPose *) { return true; };
    CHECK(!RigExecEvaluateFrozen(context, inputs, silent).valid);
}

// The generation fence: stale at start never runs, an edit mid-run drops
// the result before publish, and a fresh token under the new generation
// runs. The mid-run edit is deterministic -- the runner itself bumps -- so
// no wall clock and no sleep.
void
TestGenerationFenceDropsStaleJobs()
{
    RigExecCancellationSource cancellation;
    const RigExecFrameInputs inputs = TestInputs();

    RigExecFrozenEvalContext context = TestContext(inputs);
    context.generation = cancellation.Serial();
    CHECK(RigExecEvaluateFrozen(context, inputs, TestKernel,
                                cancellation.Token(context.generation))
              .valid);

    cancellation.Cancel();
    CHECK(!RigExecEvaluateFrozen(context, inputs, TestKernel,
                                 cancellation.Token(context.generation))
               .valid);

    RigExecFrozenEvalContext fresh = TestContext(inputs);
    fresh.generation = cancellation.Serial();
    bool runnerRan = false;
    auto bumping = [&](const RigExecFrozenEvalContext &ctx,
                       const RigExecFrameInputs &in, RigExecFrozenArena &arena,
                       RigExecRigPose *pose) {
        runnerRan = true;
        cancellation.Cancel();
        return TestKernel(ctx, in, arena, pose);
    };
    CHECK(!RigExecEvaluateFrozen(fresh, inputs, bumping,
                                 cancellation.Token(fresh.generation))
               .valid);
    CHECK(runnerRan);

    RigExecFrozenEvalContext newest = TestContext(inputs);
    newest.generation = cancellation.Serial();
    CHECK(RigExecEvaluateFrozen(newest, inputs, TestKernel,
                                cancellation.Token(newest.generation))
              .valid);
}

void
TestAdmittedRigSamplesItsInputs()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.GetBakedProgram() != nullptr);

    RigExecFrameInputs inputs;
    std::string error;
    std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), noOverrides,
                                   &inputs, &error));
    CHECK(error.empty());
    CHECK(inputs.ticks == RigExecTicksOf(UsdTimeCode(1.0)));
    CHECK(inputs.Find(SdfPath("/Asset/Rig/AlongX.avars:tx")) != nullptr);
}

// The serial scope constrains the thread that entered it and no other:
// active inside (including inside the runner), inactive outside, nesting
// correctly, and invisible across threads.
void
TestSerialScopeIsThreadLocal()
{
    CHECK(!RigExecFrozenSerialActive());
    {
        RigExecFrozenSerialScope outer;
        CHECK(RigExecFrozenSerialActive());
        {
            RigExecFrozenSerialScope inner;
            CHECK(RigExecFrozenSerialActive());
        }
        CHECK(RigExecFrozenSerialActive());
    }
    CHECK(!RigExecFrozenSerialActive());

    bool runnerSawSerial = false;
    auto observing = [&](const RigExecFrozenEvalContext &ctx,
                         const RigExecFrameInputs &in,
                         RigExecFrozenArena &arena, RigExecRigPose *pose) {
        runnerSawSerial = RigExecFrozenSerialActive();
        return TestKernel(ctx, in, arena, pose);
    };
    const RigExecFrameInputs inputs = TestInputs();
    CHECK(RigExecEvaluateFrozen(TestContext(inputs), inputs, observing).valid);
    CHECK(runnerSawSerial);
    CHECK(!RigExecFrozenSerialActive());

    RigExecFrozenSerialScope held;
    CHECK(RigExecFrozenSerialActive());
    bool otherThreadSawSerial = true;
    std::thread other([&otherThreadSawSerial]() {
        otherThreadSawSerial = RigExecFrozenSerialActive();
    });
    other.join();
    CHECK(!otherThreadSawSerial);
}

// The arena is one job's private working state: zeroed, distinct per
// instance, movable but never copyable, cleared on demand, and capped
// against a corrupt context.
void
TestArenaIsolation()
{
    static_assert(!std::is_copy_constructible<RigExecFrozenArena>::value,
                  "a shared arena would be shared mutable worker state");
    static_assert(std::is_move_constructible<RigExecFrozenArena>::value,
                  "a job must be able to take its arena with it");

    RigExecFrozenArena a(8), b(8);
    CHECK(a.Size() == 8);
    CHECK(a.Bytes() == 8 * sizeof(double));
    CHECK(a.Data() != b.Data());
    for (size_t i = 0; i < 8; ++i) {
        CHECK(a.Data()[i] == 0.0);
    }
    a.Data()[0] = 1.0;
    CHECK(b.Data()[0] == 0.0);
    a.Clear();
    CHECK(a.Data()[0] == 0.0);

    RigExecFrozenEvalContext context;
    context.slotCount = 16;
    RigExecFrozenArena sized;
    CHECK(sized.ResizeFor(context));
    CHECK(sized.Size() == 16);
    context.slotCount = size_t(1) << 40;
    CHECK(!sized.ResizeFor(context));
    CHECK(sized.Size() == 16);

    RigExecFrozenArena moved(std::move(a));
    CHECK(moved.Size() == 8);
}

// Concurrent frozen runs share the context and the inputs and nothing else:
// each carries its own arena, and every run publishes bytes identical to a
// main-thread reference.
void
TestConcurrentFrozenRunsAgree()
{
    const RigExecFrameInputs inputs = TestInputs();
    const RigExecFrozenEvalContext context = TestContext(inputs);
    const RigExecRigPose reference =
        RigExecEvaluateFrozen(context, inputs, TestKernel);
    CHECK(reference.valid);
    const VtDoubleArray expected = *TestOutput(reference);

    constexpr int kThreads = 4;
    constexpr int kIters = 25;
    std::atomic<int> validCount(0);
    std::atomic<int> mismatchCount(0);
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                const RigExecRigPose pose =
                    RigExecEvaluateFrozen(context, inputs, TestKernel);
                if (!pose.valid) {
                    continue;
                }
                validCount.fetch_add(1);
                const VtDoubleArray *out = TestOutput(pose);
                if (!out || out->size() != expected.size() ||
                    std::memcmp(out->cdata(), expected.cdata(),
                                expected.size() * sizeof(double)) != 0) {
                    mismatchCount.fetch_add(1);
                }
            }
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    CHECK(validCount.load() == kThreads * kIters);
    CHECK(mismatchCount.load() == 0);
}

// The purity audit is data, so its shape is asserted: every row names a
// unit and its note, every verdict class is represented, the live state
// workers never reach is present with non-pure verdicts.
void
TestPurityAuditNamesEveryUnit()
{
    const std::vector<RigExecPurityFinding> &audit = RigExecFrozenPurityAudit();
    CHECK(!audit.empty());
    size_t pure = 0, pinned = 0, liveOnly = 0;
    bool sawStage = false, sawEvaluator = false;
    bool sawSolverKernels = false;
    for (const RigExecPurityFinding &finding : audit) {
        CHECK(finding.unit != nullptr);
        CHECK(finding.note != nullptr);
        CHECK(finding.unit[0] != '\0');
        CHECK(finding.note[0] != '\0');
        switch (finding.verdict) {
        case RigExecFrozenPurity::Pure:
            ++pure;
            break;
        case RigExecFrozenPurity::CompiledRigPinned:
            ++pinned;
            break;
        case RigExecFrozenPurity::LiveOnly:
            ++liveOnly;
            break;
        }
        const bool isLive = finding.verdict == RigExecFrozenPurity::LiveOnly;
        if (std::strstr(finding.unit, "UsdStage")) {
            sawStage = isLive;
        }
        if (std::strstr(finding.unit, "RigExecRigEvaluator")) {
            sawEvaluator = isLive;
        }
        if (std::strstr(finding.unit, "solverKernels")) {
            sawSolverKernels = finding.verdict == RigExecFrozenPurity::Pure;
        }
    }
    CHECK(pure > 0);
    CHECK(pinned > 0);
    CHECK(liveOnly > 0);
    CHECK(sawStage);
    CHECK(sawEvaluator);
    CHECK(sawSolverKernels);
}

} // namespace

// The biped: sixteen float chain-driven inputs over the foot movers, and
// the rig the worker's declared property operations unlocks. Warmed frames match live with zero
// parity mismatches -- the same bar as the fixture, on a production rig.
//
// The counts are the DELIVERED rig's. They are asserted rather than
// printed because a chain that stops binding is a chain the warming job
// silently stops sampling, and the parity check below would then compare
// two runs that agree about the wrong thing.
void
TestBipedWarmsBitIdentical(const std::string &examplesDir,
                           const std::string &stageFile = "Biped_anim.usda",
                           size_t expectChains = 38)
{
    if (RigExecSampledOut("biped/" + stageFile, "TestBipedWarmsBitIdentical")) {
        return;
    }
    const std::string stagePath = examplesDir + "/biped/" + stageFile;
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    RigExecChainSampleBindings bound;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound, &error));
    std::printf("%s chains bound: %zu\n", stageFile.c_str(),
                bound.chains.size());
    CHECK(bound.chains.size() == expectChains);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("%s freeze refused: %s\n", stageFile.c_str(),
                    error.c_str());
    }
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    const std::string what3 = "warmed " + stageFile + " frame 3";
    const std::string what4 = "warmed " + stageFile + " frame 4";

    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    CHECK(!at3.HasChainResolvedInputs());
    // The chains' inputs travel as head leaves, under their own keys: the
    // varying ones as samples, the rest in the shared constant table.
    size_t headSamples = 0;
    for (const RigExecSampledInput &sample : at3.values) {
        headSamples +=
            sample.path.GetName().rfind("frozenChain", 0) == 0 ? 1 : 0;
    }
    if (at3.headLeafConstants) {
        for (const char varying : at3.headLeafConstants->varying) {
            headSamples += varying ? 0 : 1;
        }
    }
    CHECK(headSamples > 0);
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical(what3.c_str(), live3, warmed3);
    CheckJobAccepted(what3.c_str(), at3, warmed3);

    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs at4;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), noOverrides,
                                   &at4, &error));
    CHECK(!at4.HasChainResolvedInputs());
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(live4.valid);
    CheckPosesBitIdentical(what4.c_str(), live4, warmed4);
}

// Per-frame operator inputs that move nothing else: a space switch's index,
// a numeric pose driver's dial, a TwoBoneIk rigExec:spaceMatrix, and the
// controls behind a radial cluster and a posed wire. Each is keyed to differ
// between frames 3 and 4 in the session layer. Live runs with the parity
// check, so a baked step that does not declare one of them (and is skipped
// on the time change) disagrees with the dynamic path; a warm that replays a
// stale constant -- an input the sampler never visits -- disagrees with live.
void
TestKeyedOperatorInputsWarmBitIdentical(const std::string &examplesDir)
{
    if (RigExecSampledOut("biped/Biped_stack.usda",
                          "TestKeyedOperatorInputsWarmBitIdentical")) {
        return;
    }
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/biped/Biped_stack.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    stage->SetEditTarget(stage->GetSessionLayer());
    const auto keyNumber = [](const UsdAttribute &a, double v3, double v4) {
        if (!a)
            return false;
        if (a.GetTypeName() == SdfValueTypeNames->Double) {
            a.Set(v3, UsdTimeCode(3.0));
            a.Set(v4, UsdTimeCode(4.0));
            return true;
        }
        if (a.GetTypeName() == SdfValueTypeNames->Float) {
            a.Set(float(v3), UsdTimeCode(3.0));
            a.Set(float(v4), UsdTimeCode(4.0));
            return true;
        }
        return false;
    };
    const auto keyAvar = [&](const SdfPath &path, const char *avar, double v3,
                             double v4) {
        const UsdPrim prim = stage->GetPrimAtPath(path);
        if (!prim || prim.GetTypeName() != "RigExecControl")
            return false;
        UsdAttribute a = prim.GetAttribute(TfToken(avar));
        if (!a) {
            a = prim.CreateAttribute(TfToken(avar), SdfValueTypeNames->Double);
        }
        return keyNumber(a, v3, v4);
    };
    SdfPath rig;
    bool switchKeyed = false, dialKeyed = false, ikKeyed = false;
    bool radialKeyed = false, wireKeyed = false;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        const TfToken type = prim.GetTypeName();
        SdfPathVector targets;
        if (type == "RigExecRoot" && rig.IsEmpty()) {
            rig = prim.GetPath();
        } else if (type == "RigExecSpaceSwitch" && !switchKeyed) {
            prim.GetRelationship(TfToken("rigExec:activeSpaceAttribute"))
                .GetTargets(&targets);
            switchKeyed =
                keyNumber(targets.empty()
                              ? prim.GetAttribute(TfToken("inputs:activeSpace"))
                              : stage->GetAttributeAtPath(targets[0]),
                          0.0, 1.0);
        } else if (type == "RigExecPoseInterpolator" && !dialKeyed) {
            prim.GetRelationship(TfToken("rigExec:driverAttributes"))
                .GetTargets(&targets);
            dialKeyed =
                !targets.empty() &&
                keyNumber(stage->GetAttributeAtPath(targets[0]), 0.0, 2.0);
        } else if (type == "RigExecTwoBoneIk" && !ikKeyed) {
            GfMatrix4d scaled(1.0);
            scaled.SetScale(1.1);
            UsdAttribute a = prim.GetAttribute(TfToken("rigExec:spaceMatrix"));
            if (a) {
                a.Set(GfMatrix4d(1.0), UsdTimeCode(3.0));
                a.Set(scaled, UsdTimeCode(4.0));
                ikKeyed = true;
            }
        } else if (type == "RigExecMatrixMover" && !radialKeyed) {
            TfToken blend;
            if (UsdAttribute a =
                    prim.GetAttribute(TfToken("rigExec:weightBlend"))) {
                a.Get(&blend);
            }
            prim.GetRelationship(TfToken("rigExec:transform"))
                .GetTargets(&targets);
            radialKeyed = blend == "radial" && !targets.empty() &&
                          keyAvar(targets[0], "avars:rx", 0.0, 20.0);
        } else if (type == "RigExecCurveMover" && !wireKeyed) {
            TfToken delta;
            if (UsdAttribute a =
                    prim.GetAttribute(TfToken("rigExec:driverDeltaFrame"))) {
                a.Get(&delta);
            }
            prim.GetRelationship(TfToken("rigExec:driverTransforms"))
                .GetTargets(&targets);
            wireKeyed = delta == "posed" && !targets.empty() &&
                        keyAvar(targets[0], "avars:ty", 0.0, 1.0);
        }
    }
    CHECK(!rig.IsEmpty());
    CHECK(switchKeyed);
    CHECK(dialKeyed);
    CHECK(ikKeyed);
    CHECK(radialKeyed);
    CHECK(wireKeyed);
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    evaluator.cpuReference = true;
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("keyed operator inputs: freeze refused: %s\n",
                    error.c_str());
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    for (const double frame : {3.0, 4.0}) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, inputs, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        if (live.referenceMismatches != 0) {
            for (const std::string &diagnostic : live.diagnostics) {
                std::printf("keyed operator inputs live frame %g: %s\n", frame,
                            diagnostic.c_str());
            }
        }
        CHECK(live.referenceMismatches == 0);
        const std::string what =
            "keyed operator inputs warmed frame " + std::to_string(frame);
        CheckPosesBitIdentical(what.c_str(), live, warmed);
    }
}

// The stack (examples/biped/Biped_stack_anim.usda) warms bit-identically:
// the layered full-body rig with its pose-interpolator steps, which no
// flat rig builds, warmed from the same two-frame history.
void
TestStackAnimWarmsBitIdentical(const std::string &examplesDir)
{
    TestBipedWarmsBitIdentical(examplesDir, "Biped_stack_anim.usda",
                               /*expectChains=*/335);
}

const SdfPath kSparseFrozenTarget("/Asset/Geom/Face.points");

// A four-point mesh and a blend shape mover with two channels, each with one
// SPARSE sample -- a rigExec:blendShape naming a UsdSkelBlendShape -- so both
// shapes are cached by sample prim.
UsdStageRefPtr
MakeSparseFrozenRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim mesh =
        stage->DefinePrim(kSparseFrozenTarget.GetPrimPath(), TfToken("Mesh"));
    mesh.GetAttribute(TfToken("points"))
        .Set(VtVec3fArray{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}});
    mesh.GetAttribute(TfToken("faceVertexCounts")).Set(VtIntArray{4});
    mesh.GetAttribute(TfToken("faceVertexIndices")).Set(VtIntArray{0, 1, 2, 3});
    const auto shape = [&stage](const char *name, const GfVec3f &offset,
                                int index) {
        const UsdPrim prim =
            stage->DefinePrim(SdfPath(std::string("/Asset/Shapes/") + name),
                              TfToken("BlendShape"));
        prim.CreateAttribute(TfToken("offsets"),
                             SdfValueTypeNames->Vector3fArray)
            .Set(VtVec3fArray{offset});
        prim.CreateAttribute(TfToken("pointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(VtIntArray{index});
        return prim;
    };
    const UsdPrim up = shape("Up", GfVec3f(0, 0, 1), 2);
    const UsdPrim side = shape("Side", GfVec3f(1, 0, 0), 0);
    SdfPathVector channels;
    for (const auto &[name, blendShape] :
         {std::make_pair("Raise", up), std::make_pair("Push", side)}) {
        const SdfPath channelPath =
            SdfPath("/Asset/Rig/Channels").AppendChild(TfToken(name));
        const UsdPrim channel =
            stage->DefinePrim(channelPath, TfToken("RigExecBlendInput"));
        const UsdPrim sample =
            stage->DefinePrim(channelPath.AppendChild(TfToken("Full")),
                              TfToken("RigExecBlendSample"));
        sample
            .CreateAttribute(TfToken("rigExec:activation"),
                             SdfValueTypeNames->Float)
            .Set(1.0f);
        sample.CreateRelationship(TfToken("rigExec:blendShape"))
            .SetTargets({blendShape.GetPath()});
        channel.GetRelationship(TfToken("rigExec:samples"))
            .SetTargets({sample.GetPath()});
        channel.GetAttribute(TfToken("inputs:weight")).Set(1.0f);
        channels.push_back(channelPath);
    }
    const UsdPrim blend = stage->DefinePrim(SdfPath("/Asset/Rig/Movers/Blend"),
                                            TfToken("RigExecBlendShapeMover"));
    blend.ApplyAPI(TfToken("RigExecMoverAPI"));
    blend.GetRelationship(TfToken("rigExec:moves"))
        .SetTargets({kSparseFrozenTarget});
    blend.GetRelationship(TfToken("rigExec:blendInputs")).SetTargets(channels);
    return stage;
}

static void
TestSparseRawDefaultFrozenLifecycle()
{
    auto stage = MakeSparseFrozenRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    const auto offsets =
        stage->GetAttributeAtPath(SdfPath("/Asset/Shapes/Side.offsets"));
    const auto indices =
        stage->GetAttributeAtPath(SdfPath("/Asset/Shapes/Side.pointIndices"));
    const auto points = [&](const RigExecRigPose &pose) {
        auto p = ReadFrame(pose).movedProperties.find(kSparseFrozenTarget);
        CHECK(p != ReadFrame(pose).movedProperties.end());
        return p == ReadFrame(pose).movedProperties.end()
                   ? VtVec3fArray()
                   : p->second.Get<VtVec3fArray>();
    };
    const auto check = [&](const VtVec3fArray &expected) {
        const auto live = evaluator.Evaluate(UsdTimeCode(1));
        CHECK(points(live) == expected);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &inputs,
                                       &error));
        RigExecCancellationSource cancellation;
        const auto warm = RunWarmingJob(&evaluator, rig, frozen, inputs,
                                        &cancellation, nullptr);
        CheckPosesBitIdentical("sparse rawDefault frozen", live, warm);
        CHECK(warm.executedOpCount == 0);
        const auto held = evaluator.Evaluate(UsdTimeCode(1));
        CHECK(held.executedOpCount == 0);
    };
    check(VtVec3fArray{{1, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    std::shared_ptr<const RigExecFrozenProgram> beforeEdit;
    std::string editError;
    CHECK(RigExecFreezeProgram(evaluator, &beforeEdit, &editError));
    RigExecFrameInputs beforeInputs;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &beforeInputs,
                                   &editError));
    CHECK(offsets.Set(VtVec3fArray{{2, 0, 0}}));
    RigExecFrameInputs afterInputs;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &afterInputs,
                                   &editError));
    CHECK(RigExecFrozenControlDigest(beforeInputs) !=
          RigExecFrozenControlDigest(afterInputs));
    RigExecCancellationSource editCancellation;
    const auto editedWarm = RunWarmingJob(
        &evaluator, rig, beforeEdit, afterInputs, &editCancellation, nullptr);
    CHECK(points(editedWarm) ==
          VtVec3fArray({{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}}));
    check(VtVec3fArray{{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    CHECK(offsets.Set(VtVec3fArray{{99, 0, 0}}, UsdTimeCode(1)));
    check(VtVec3fArray{{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    // An index past the points is a run-time error that stops the frame.
    CHECK(indices.Set(VtIntArray{4}));
    CHECK(!evaluator.Evaluate(UsdTimeCode(1)).valid);
    CHECK(indices.Set(VtIntArray{0}));
    check(VtVec3fArray{{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    CHECK(offsets.Set(VtVec3fArray{}));
    CHECK(indices.Set(VtIntArray{}));
    check(VtVec3fArray{{0, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    CHECK(offsets.Set(VtVec3fArray{{2, 0, 0}}));
    CHECK(indices.Set(VtIntArray{0}));
    check(VtVec3fArray{{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    const auto basePoints = stage->GetAttributeAtPath(kSparseFrozenTarget);
    // Upstream arrays require the authored element count, but their values win.
    const VtVec3fArray authoredThree{{10, 0, 0}, {11, 0, 0}, {11, 1, 0}};
    const VtVec3fArray upstreamPoints{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}};
    CHECK(authoredThree != upstreamPoints);
    CHECK(basePoints.Set(authoredThree));
    const auto basePrim = basePoints.GetPrim();
    CHECK(
        basePrim.GetAttribute(TfToken("faceVertexCounts")).Set(VtIntArray{3}));
    CHECK(basePrim.GetAttribute(TfToken("faceVertexIndices"))
              .Set(VtIntArray{0, 1, 2}));
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    std::shared_ptr<const RigExecFrozenProgram> snapshot;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &snapshot, &error));
    RigExecFrameInputs sampled;
    CHECK(RigExecSampleFrameInputs(
        evaluator, UsdTimeCode(1), {},
        std::vector<RigExecUpstreamValue>{
            {kSparseFrozenTarget, VtValue(upstreamPoints), 0}},
        &sampled, &error));
    CHECK(sampled.upstream.size() == 1);
    if (sampled.upstream.size() == 1) {
        CHECK(sampled.upstream[0].path == kSparseFrozenTarget);
        CHECK(sampled.upstream[0].value == VtValue(upstreamPoints));
    }
    RigExecCancellationSource cancellation;
    const auto upstream = RunWarmingJob(&evaluator, rig, snapshot, sampled,
                                        &cancellation, nullptr);
    CHECK(points(upstream) == VtVec3fArray({{2, 0, 0}, {1, 0, 0}, {1, 1, 1}}));
    CHECK(basePoints.Set(
        VtVec3fArray{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}));
    CHECK(
        basePrim.GetAttribute(TfToken("faceVertexCounts")).Set(VtIntArray{4}));
    CHECK(basePrim.GetAttribute(TfToken("faceVertexIndices"))
              .Set(VtIntArray{0, 1, 2, 3}));
    std::string before, after;
    CHECK(stage->GetRootLayer()->ExportToString(&before));
    // Observe the topology rebuild before comparing the settled generation.
    const size_t buildsBeforeRestore = evaluator.GetBakedProgramBuildCount();
    const auto restored = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(restored.valid);
    CHECK(evaluator.GetBakedProgramBuildCount() == buildsBeforeRestore + 1);
    CHECK(points(restored) ==
          VtVec3fArray({{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}}));
    CHECK(restored.diagnostics ==
          std::vector<std::string>{"structural edit: compiled rig rebuilt"});
    check(VtVec3fArray{{2, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 0}});
    CHECK(stage->GetRootLayer()->ExportToString(&after));
    CHECK(before == after);
}
// Three matrix movers on one 10,000-point target, which the default vertex
// targets make a range chain (vertex groups of 1,024 points): M0 rides a
// driver that moves at frames 1-3, M1 and M2 one that stands still.
UsdStageRefPtr
MakeRangeChainRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), UsdGeomTokens->Scope);
    stage->DefinePrim(SdfPath("/Asset/Rig"), SchemaType::RigExecRoot);
    const UsdPrim moving = stage->DefinePrim(SdfPath("/Asset/Rig/Moving"),
                                             SchemaType::RigExecControl);
    for (int frame = 1; frame <= 3; ++frame) {
        moving.GetAttribute(SchemaAttr::avarsTx)
            .Set(double(frame), UsdTimeCode(frame));
    }
    const UsdPrim still = stage->DefinePrim(SdfPath("/Asset/Rig/Still"),
                                            SchemaType::RigExecControl);
    still.GetAttribute(SchemaAttr::avarsTy).Set(1.0);
    const SdfPath target("/Asset/Shape.points");
    const UsdGeomPoints shape =
        UsdGeomPoints::Define(stage, target.GetPrimPath());
    VtVec3fArray base(10000);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = GfVec3f(float(i % 101) * 0.25f, float(i / 101) * 0.125f,
                          1.0f + float(i % 7));
    }
    CHECK(shape.GetPointsAttr().Set(base));
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), UsdGeomTokens->Scope);
    for (int i = 0; i < 3; ++i) {
        const UsdPrim mover = stage->DefinePrim(
            SdfPath("/Asset/Rig/Movers/M" + std::to_string(i)),
            SchemaType::RigExecMatrixMover);
        mover.ApplyAPI(SchemaType::RigExecMoverAPI);
        CHECK(mover.GetRelationship(SchemaAttr::rigExecMoves)
                  .SetTargets({target}));
        CHECK(mover.GetRelationship(SchemaAttr::rigExecTransform)
                  .SetTargets({i == 0 ? moving.GetPath() : still.GetPath()}));
        CHECK(mover.GetAttribute(SchemaAttr::inputsDefaultWeight).Set(1.0f));
    }
    return stage;
}

// A range-pipelined chain freezes: a snapshot taken after live frame 1
// shares every published vertex group with live and holds every group's
// RevisionOut key, so the job at frame 1 runs no op and publishes live's
// points; the job at frame 2, whose groups M0's driver moves, writes its own
// buffers, leaves live's untouched and matches live bit for bit.
static void
TestRangeChainWarmsBitIdentical()
{
    UsdStageRefPtr stage = MakeRangeChainRig();
    const SdfPath rig("/Asset/Rig");
    const SdfPath target("/Asset/Shape.points");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const RigExecRigPose live1 = evaluator.Evaluate(UsdTimeCode(1.0));
    CHECK(live1.valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    size_t ranged = 0;
    for (const auto &chain :
         rigExec::RigExecBakedProgramAccess::StepGraph(*program).chains) {
        for (const auto &revision : chain.revisions) {
            ranged +=
                chain.groupBounds.size() >= 3 &&
                        revision.chunks.size() == chain.groupBounds.size() - 1
                    ? 1
                    : 0;
        }
    }
    CHECK(ranged == 3);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    if (!frozen) {
        std::printf("FAIL range chain: the freeze refused: %s\n",
                    error.c_str());
        return;
    }
    // Right after the freeze every published group, and every base group,
    // is the live one's: shared by refcount, never copied. The live bytes
    // are kept aside to show no frozen job writes into them.
    const RigExecBakedProgramImpl &live =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    struct LiveGroup {
        const GfVec3f *data = nullptr;
        std::vector<GfVec3f> bytes;
    };
    std::vector<LiveGroup> liveGroups;
    size_t sharedGroups = 0;
    const auto collect = [&](const std::vector<RigExecGroupState<GfVec3f>> &a,
                             const std::vector<RigExecGroupState<GfVec3f>> &b) {
        CHECK(a.size() == b.size());
        for (size_t g = 0; g < a.size() && g < b.size(); ++g) {
            if (!a[g].published.data || a[g].published.count == 0) {
                continue;
            }
            sharedGroups += a[g].published.data == b[g].published.data ? 1 : 0;
            liveGroups.push_back(
                {a[g].published.data,
                 std::vector<GfVec3f>(a[g].published.data,
                                      a[g].published.data +
                                          a[g].published.count)});
        }
    };
    CHECK(live.chains.size() == frozen->program->chains.size());
    for (size_t c = 0;
         c < live.chains.size() && c < frozen->program->chains.size(); ++c) {
        const auto &a = live.chains[c];
        const auto &b = frozen->program->chains[c];
        collect(a.baseGroups, b.baseGroups);
        CHECK(a.revisions.size() == b.revisions.size());
        for (size_t r = 0; r < a.revisions.size() && r < b.revisions.size();
             ++r) {
            collect(a.revisions[r].groups, b.revisions[r].groups);
        }
    }
    CHECK(!liveGroups.empty() && sharedGroups == liveGroups.size());
    // The live groups of revisions, by pointer, as they stand now.
    const auto liveUnchanged = [&]() {
        size_t k = 0;
        for (const auto &chain : live.chains) {
            const auto check = [&](const RigExecGroupState<GfVec3f> &state) {
                if (!state.published.data || state.published.count == 0) {
                    return true;
                }
                if (k >= liveGroups.size()) {
                    return false;
                }
                const LiveGroup &held = liveGroups[k++];
                return state.published.data == held.data &&
                       std::memcmp(held.data, held.bytes.data(),
                                   held.bytes.size() * sizeof(GfVec3f)) == 0;
            };
            for (const auto &state : chain.baseGroups) {
                if (!check(state))
                    return false;
            }
            for (const auto &revision : chain.revisions) {
                for (const auto &state : revision.groups) {
                    if (!check(state))
                        return false;
                }
            }
        }
        return k == liveGroups.size();
    };
    RigExecCancellationSource cancellation;
    const std::vector<RigExecValueOverride> noOverrides;
    RigExecFrameInputs at1;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1.0), noOverrides,
                                   &at1, &error));
    const RigExecRigPose warm1 =
        RunWarmingJob(&evaluator, rig, frozen, at1, &cancellation, nullptr);
    CheckPosesBitIdentical("range chain frame 1", live1, warm1);
    CheckJobAccepted("range chain frame 1", at1, warm1);
    CHECK(warm1.executedOpCount == 0);
    RigExecFrameInputs at2;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(2.0), noOverrides,
                                   &at2, &error));
    const RigExecRigPose warm2 =
        RunWarmingJob(&evaluator, rig, frozen, at2, &cancellation, nullptr);
    // The frozen job wrote the groups M0's driver moved into its own
    // buffers: live's published groups are where and what they were.
    CHECK(liveUnchanged());
    const RigExecRigPose live2 = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(live2.valid);
    CheckPosesBitIdentical("range chain frame 2", live2, warm2);
    CheckJobAccepted("range chain frame 2", at2, warm2);
    CHECK(warm2.executedOpCount > 0);
    const auto one = ReadFrame(warm1).movedProperties.find(target);
    const auto two = ReadFrame(warm2).movedProperties.find(target);
    CHECK(one != ReadFrame(warm1).movedProperties.end() &&
          two != ReadFrame(warm2).movedProperties.end() &&
          one->second != two->second);
}

static std::vector<std::byte>
_PublishedPointBytes(const RigExecRigPose &pose, const SdfPath &target)
{
    const auto found = ReadFrame(pose).movedProperties.find(target);
    if (found == ReadFrame(pose).movedProperties.end() ||
        !found->second.IsHolding<VtVec3fArray>()) {
        return {};
    }
    const VtVec3fArray &points = found->second.UncheckedGet<VtVec3fArray>();
    std::vector<std::byte> bytes(points.size() * sizeof(GfVec3f));
    if (!points.empty()) {
        std::memcpy(bytes.data(), points.data(),
                    points.size() * sizeof(GfVec3f));
    }
    return bytes;
}

static std::optional<std::pair<size_t, size_t>>
_FindRevisionFacts(const RigExecCompiledProgram &view, const SdfPath &moverPath,
                   const SdfPath &target)
{
    for (size_t c = 0; c < view.GetChainCount(); ++c) {
        for (size_t r = 0; r < view.GetChainRevisionCount(c); ++r) {
            const RigExecCompiledRevisionFacts &facts =
                view.GetChainRevisionFacts(c, r);
            if (facts.moverPath == moverPath && facts.target == target) {
                return std::make_pair(c, r);
            }
        }
    }
    return std::nullopt;
}

// A detached replay, not a publication: the run reads only the inputs it
// captured at bind time, and opens no frame-cache entry.
struct _DetachedFrozenJob {
    SdfPath rig;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    RigExecFrameInputs inputs;
    uint64_t compiledRigSignature = 0;
    size_t slotCount = 0;
    uint32_t flags = 0;
};

static bool
_BindDetachedFrozenJob(RigExecRigEvaluator &evaluator, const SdfPath &rig,
                       UsdTimeCode time, _DetachedFrozenJob &job)
{
    std::string error;
    job.rig = rig;
    if (!RigExecFreezeProgram(evaluator, &job.frozen, &error) || !job.frozen) {
        std::printf("FAIL detached job at %g: the freeze refused: %s\n",
                    time.GetValue(), error.c_str());
        return false;
    }
    if (!RigExecSampleFrameInputs(evaluator, time, {}, &job.inputs, &error)) {
        std::printf("FAIL detached job at %g: the sample refused: %s\n",
                    time.GetValue(), error.c_str());
        return false;
    }
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    if (!program) {
        std::printf("FAIL detached job at %g: no standing program\n",
                    time.GetValue());
        return false;
    }
    job.compiledRigSignature = uint64_t(evaluator.GetCompiledRigSignature());
    job.slotCount = program->GetProviderCount();
    job.flags = 0;
    if (evaluator.GetPublishWeightFields()) {
        job.flags |= kRigExecFrozenPublishWeightFields;
    }
    if (evaluator.GetSolverGuidesEnabled()) {
        job.flags |= kRigExecFrozenSolverGuidesEnabled;
    }
    return true;
}

static RigExecRigPose
_RunDetachedFrozenJob(const _DetachedFrozenJob &job,
                      RigExecCancellationSource *cancellation)
{
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = job.compiledRigSignature;
    context.generation = cancellation->Serial();
    context.slotCount = job.slotCount;
    context.programDigest = 0;
    context.varyingInputCount = job.inputs.values.size();
    context.flags = job.flags;
    context.frozen = job.frozen.get();
    return RigExecEvaluateFrozen(context, job.inputs,
                                 RigExecMakeProductionStepRunner(),
                                 cancellation->Token(context.generation));
}

// A value edit patches the standing program, so a held view keeps its facts
// and a job bound before the edit keeps its captured sample.
static void
TestAHeldFactsViewAndJobSurviveAValueEdit()
{
    UsdStageRefPtr stage = MakeRangeChainRig();
    const SdfPath rig("/Asset/Rig");
    const SdfPath target("/Asset/Shape.points");
    const SdfPath mover1("/Asset/Rig/Movers/M1");
    const SdfPath driver("/Asset/Rig/Moving.avars:tx");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const std::shared_ptr<const RigExecCompiledProgram> held =
        program->ShareCompiledProgram();
    CHECK(held != nullptr);
    if (!held) {
        return;
    }
    CHECK(held->GetChainCount() > 0);
    const auto found = _FindRevisionFacts(*held, mover1, target);
    CHECK(found.has_value());
    if (!found) {
        return;
    }
    const size_t chainIndex = found->first;
    const size_t revisionIndex = found->second;
    const RigExecCompiledChainFacts &chain = held->GetChainFacts(chainIndex);
    const RigExecCompiledRevisionFacts &revision =
        held->GetChainRevisionFacts(chainIndex, revisionIndex);
    CHECK(chain.target == target);
    CHECK(revision.moverPath == mover1);
    CHECK(revision.target == target);
    CHECK(revision.op == RigExecRevisionOp::Matrix);

    _DetachedFrozenJob preEdit;
    const bool preBound =
        _BindDetachedFrozenJob(evaluator, rig, UsdTimeCode(2.0), preEdit);
    CHECK(preBound);
    if (!preBound) {
        return;
    }
    const VtValue *preDriver = preEdit.inputs.Find(driver);
    CHECK(preDriver != nullptr && preDriver->IsHolding<double>());
    if (preDriver == nullptr || !preDriver->IsHolding<double>()) {
        return;
    }
    const RigExecRigPose liveBefore = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(liveBefore.valid);
    const std::vector<std::byte> expected =
        _PublishedPointBytes(liveBefore, target);
    CHECK(!expected.empty());
    if (expected.empty()) {
        return;
    }

    stage->GetAttributeAtPath(driver).Set(25.0, UsdTimeCode(2.0));
    CHECK(evaluator.GetBakedProgram() == program);
    const std::shared_ptr<const RigExecCompiledProgram> current =
        evaluator.GetBakedProgram()->ShareCompiledProgram();
    CHECK(current.get() == held.get());
    CHECK(current->IsSameVersionAs(*held));
    CHECK(current->GetChainCount() == held->GetChainCount());
    CHECK(current->GetChainRevisionCount(chainIndex) ==
          held->GetChainRevisionCount(chainIndex));
    CHECK(&chain == &current->GetChainFacts(chainIndex));
    CHECK(&revision ==
          &current->GetChainRevisionFacts(chainIndex, revisionIndex));
    CHECK(chain.target == target);
    CHECK(revision.moverPath == mover1 && revision.target == target &&
          revision.op == RigExecRevisionOp::Matrix);

    const RigExecRigPose liveAfter = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(liveAfter.valid);
    const std::vector<std::byte> after =
        _PublishedPointBytes(liveAfter, target);
    CHECK(!after.empty());
    CHECK(after != expected);

    RigExecCancellationSource cancellation;
    _DetachedFrozenJob postEdit;
    const bool postBound =
        _BindDetachedFrozenJob(evaluator, rig, UsdTimeCode(2.0), postEdit);
    CHECK(postBound);
    if (!postBound) {
        return;
    }
    CHECK(postEdit.inputs.values.size() == preEdit.inputs.values.size());
    const VtValue *postDriver = postEdit.inputs.Find(driver);
    CHECK(postDriver != nullptr && postDriver->IsHolding<double>());
    if (postDriver == nullptr || !postDriver->IsHolding<double>()) {
        return;
    }
    // The detached job carries its own driver sample, so its answer cannot
    // come from the patched program.
    CHECK(preDriver->Get<double>() != postDriver->Get<double>());
    const RigExecRigPose warmed =
        _RunDetachedFrozenJob(postEdit, &cancellation);
    CheckPosesBitIdentical("job bound after the value edit", liveAfter, warmed);
    CheckJobAccepted("job bound after the value edit", postEdit.inputs, warmed);
    CHECK(_PublishedPointBytes(warmed, target) == after);

    const RigExecRigPose heldRun =
        _RunDetachedFrozenJob(preEdit, &cancellation);
    CheckJobAccepted("held pre-edit job", preEdit.inputs, heldRun);
    CheckSameReadings("held pre-edit job", liveBefore, heldRun);
    const std::vector<std::byte> heldBytes =
        _PublishedPointBytes(heldRun, target);
    CHECK(heldBytes == expected);
    CHECK(heldBytes != after);
}

// A structural edit opens a new version; the held view keeps the records it
// borrowed, and a job bound before the edit keeps its captured inputs.
static void
TestAHeldFactsViewAndJobSurviveAStructuralRebuild()
{
    UsdStageRefPtr stage = MakeRangeChainRig();
    const SdfPath rig("/Asset/Rig");
    const SdfPath target("/Asset/Shape.points");
    const SdfPath second("/Asset/Shape2.points");
    const SdfPath mover0("/Asset/Rig/Movers/M0");
    const SdfPath mover1("/Asset/Rig/Movers/M1");
    const SdfPath mover2("/Asset/Rig/Movers/M2");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const std::shared_ptr<const RigExecCompiledProgram> held =
        program->ShareCompiledProgram();
    CHECK(held != nullptr);
    if (!held) {
        return;
    }
    CHECK(held->GetChainCount() == 1);
    const auto found = _FindRevisionFacts(*held, mover1, target);
    CHECK(found.has_value());
    if (!found) {
        return;
    }
    const size_t chainIndex = found->first;
    CHECK(held->GetChainRevisionCount(chainIndex) == 3);
    const RigExecCompiledChainFacts &chain = held->GetChainFacts(chainIndex);
    const RigExecCompiledRevisionFacts &revision =
        held->GetChainRevisionFacts(chainIndex, found->second);
    CHECK(chain.target == target);
    CHECK(revision.moverPath == mover1 && revision.target == target &&
          revision.op == RigExecRevisionOp::Matrix);

    _DetachedFrozenJob preEdit;
    const bool preBound =
        _BindDetachedFrozenJob(evaluator, rig, UsdTimeCode(2.0), preEdit);
    CHECK(preBound);
    if (!preBound) {
        return;
    }
    const RigExecRigPose liveBefore = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(liveBefore.valid);
    const std::vector<std::byte> expected =
        _PublishedPointBytes(liveBefore, target);
    CHECK(!expected.empty());
    if (expected.empty()) {
        return;
    }

    // M1 moves to a second target: the old chain loses that revision and a
    // new chain appears.
    const UsdGeomPoints shape2 =
        UsdGeomPoints::Define(stage, second.GetPrimPath());
    VtVec3fArray base2(64);
    for (size_t i = 0; i < base2.size(); ++i) {
        base2[i] = GfVec3f(float(i % 8) * 0.5f, float(i / 8) * -0.25f, 0.0f);
    }
    CHECK(shape2.GetPointsAttr().Set(base2));
    CHECK(stage->GetPrimAtPath(mover1)
              .GetRelationship(SchemaAttr::rigExecMoves)
              .SetTargets({second}));

    // The first evaluation after the edit rebuilds, and that frame's pose
    // carries a live-only rebuild line: the settled pose, which publishes
    // the same points, is the parity reference a detached job is held to.
    const RigExecRigPose rebuilt = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(rebuilt.valid);
    CHECK(evaluator.GetBakedProgram() != program);
    if (!evaluator.GetBakedProgram()) {
        return;
    }
    const RigExecRigPose liveAfter = evaluator.Evaluate(UsdTimeCode(2.0));
    CHECK(liveAfter.valid);
    const std::shared_ptr<const RigExecCompiledProgram> current =
        evaluator.GetBakedProgram()->ShareCompiledProgram();
    CHECK(current.get() != held.get());
    CHECK(!current->IsSameVersionAs(*held));
    CHECK(current->GetChainCount() == held->GetChainCount() + 1);

    const auto moved = _FindRevisionFacts(*current, mover1, second);
    CHECK(moved.has_value());
    if (!moved) {
        return;
    }
    const RigExecCompiledChainFacts &movedTarget =
        current->GetChainFacts(moved->first);
    const RigExecCompiledRevisionFacts &movedRevisionFacts =
        current->GetChainRevisionFacts(moved->first, moved->second);
    CHECK(movedTarget.target == second);
    CHECK(movedRevisionFacts.moverPath == mover1);
    CHECK(movedRevisionFacts.target == second);
    CHECK(movedRevisionFacts.op == RigExecRevisionOp::Matrix);
    CHECK(movedTarget.target != chain.target);
    CHECK(movedRevisionFacts.target != revision.target);

    const auto shape = _FindRevisionFacts(*current, mover0, target);
    CHECK(shape.has_value());
    if (!shape) {
        return;
    }
    CHECK(current->GetChainFacts(shape->first).target == target);
    CHECK(current->GetChainRevisionCount(shape->first) == 2);
    std::vector<SdfPath> remaining;
    for (size_t r = 0; r < current->GetChainRevisionCount(shape->first); ++r) {
        remaining.push_back(
            current->GetChainRevisionFacts(shape->first, r).moverPath);
    }
    // A rebuild orders the surviving revisions its own way; the set is what
    // says the chain changed.
    std::sort(remaining.begin(), remaining.end());
    std::vector<SdfPath> want{mover0, mover2};
    std::sort(want.begin(), want.end());
    CHECK(remaining == want);
    CHECK(!_FindRevisionFacts(*current, mover1, target).has_value());

    CHECK(held->GetChainCount() == 1);
    CHECK(held->GetChainRevisionCount(chainIndex) == 3);
    CHECK(chain.target == target);
    CHECK(revision.moverPath == mover1 && revision.target == target &&
          revision.op == RigExecRevisionOp::Matrix);

    const std::vector<std::byte> after =
        _PublishedPointBytes(liveAfter, target);
    CHECK(!after.empty());
    CHECK(after != expected);
    CHECK(_PublishedPointBytes(rebuilt, target) == after);

    RigExecCancellationSource cancellation;
    _DetachedFrozenJob postEdit;
    const bool postBound =
        _BindDetachedFrozenJob(evaluator, rig, UsdTimeCode(2.0), postEdit);
    CHECK(postBound);
    if (!postBound) {
        return;
    }
    const RigExecRigPose warmed =
        _RunDetachedFrozenJob(postEdit, &cancellation);
    CheckPosesBitIdentical("job bound after the structural edit", liveAfter,
                           warmed);
    CheckJobAccepted("job bound after the structural edit", postEdit.inputs,
                     warmed);
    CHECK(_PublishedPointBytes(warmed, target) == after);
    CHECK(!_PublishedPointBytes(warmed, second).empty());

    const RigExecRigPose heldRun =
        _RunDetachedFrozenJob(preEdit, &cancellation);
    CheckJobAccepted("held pre-edit job across the rebuild", preEdit.inputs,
                     heldRun);
    CheckSameReadings("held pre-edit job across the rebuild", liveBefore,
                      heldRun);
    const std::vector<std::byte> heldBytes =
        _PublishedPointBytes(heldRun, target);
    CHECK(heldBytes == expected);
    CHECK(heldBytes != after);
}

// The blend face (examples/04_BlendShapeFace.usda) warms bit-identically:
// two animated dense channels over a bound weight object, warmed at three
// frames that span the weight spline -- a full-target hit (1024), an
// in-between lerp (1040), and the implicit-zero endpoint (1048). Each
// warmed frame diffs against live from the same history, and the warmed
// frames must differ from each other, or the weights never moved and the
// test proved nothing.
void
TestBlendFaceWarmsBitIdentical(const std::string &examplesDir)
{
    const std::string stagePath = examplesDir + "/04_BlendShapeFace.usda";
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    evaluator.SetPublishWeightFields(true);
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(1016.0)).valid);

    RigExecChainSampleBindings bound;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &bound, &error));
    CHECK(bound.chains.empty());

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("blend face freeze refused: %s\n", error.c_str());
    }
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    const SdfPath faceTarget("/FaceAsset/Geom/FaceCard.points");

    const auto facePoints = [&](const RigExecRigPose &pose) {
        const auto found = ReadFrame(pose).movedProperties.find(faceTarget);
        CHECK(found != ReadFrame(pose).movedProperties.end());
        if (found == ReadFrame(pose).movedProperties.end()) {
            return VtVec3fArray();
        }
        CHECK(found->second.IsHolding<VtVec3fArray>());
        return found->second.UncheckedGet<VtVec3fArray>();
    };

    VtVec3fArray previousPoints;
    for (const double frame : {1024.0, 1040.0, 1048.0}) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        CHECK(!inputs.HasChainResolvedInputs());
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, inputs, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        CheckPosesBitIdentical(
            TfStringPrintf("warmed blend face frame %g", frame).c_str(), live,
            warmed);
        if (!previousPoints.empty()) {
            CHECK(facePoints(warmed) != previousPoints);
        }
        previousPoints = facePoints(warmed);
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        CHECK(frozen != nullptr);
        if (!frozen) {
            return;
        }
    }
}

// Warms the given frames of an example rig and diffs each against live
// from the same history: run the history live, freeze, then per frame
// sample, warm, compare, and re-freeze so the snapshot tracks live. The
// warmed target points must differ across consecutive frames, or the rig
// never moved and the test proved nothing.
static void
CheckExampleWarmsBitIdentical(const std::string &stagePath,
                              const std::vector<double> &history,
                              const std::vector<double> &frames,
                              const SdfPath &target, bool expectMotion = true)
{
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (double frame : history) {
        CHECK(evaluator.Evaluate(UsdTimeCode(frame)).valid);
    }
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("freeze refused for %s: %s\n", stagePath.c_str(),
                    error.c_str());
    }
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    VtVec3fArray previousPoints;
    for (double frame : frames) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        CHECK(!inputs.HasChainResolvedInputs());
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, inputs, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        CheckPosesBitIdentical(
            TfStringPrintf("warmed %s frame %g", stagePath.c_str(), frame)
                .c_str(),
            live, warmed);
        const auto found = ReadFrame(warmed).movedProperties.find(target);
        CHECK(found != ReadFrame(warmed).movedProperties.end());
        if (found != ReadFrame(warmed).movedProperties.end()) {
            CHECK(found->second.IsHolding<VtVec3fArray>());
            const VtVec3fArray points =
                found->second.UncheckedGet<VtVec3fArray>();
            CHECK(!points.empty());
            if (expectMotion && !previousPoints.empty()) {
                CHECK(points != previousPoints);
            }
            previousPoints = points;
        }
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        CHECK(frozen != nullptr);
        if (!frozen) {
            return;
        }
    }
}

void
TestIterativeMoversWarmBitIdentical()
{
    for (int variant : {0, 1, 2, 3}) {
        const bool wrinkle = variant == 1;
        const UsdStageRefPtr stage = UsdStage::CreateInMemory();
        const SdfPath rig("/Rig"), target("/Rig/Mesh.points");
        auto builder = RigExecRigBuilder::Create(stage, rig);
        const UsdPrim mesh =
            stage->DefinePrim(target.GetPrimPath(), TfToken("Mesh"));
        VtVec3fArray rest, posed;
        VtIntArray counts, indices;
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 5; ++x) {
                rest.push_back(GfVec3f(0.25f * x, 0.25f * y, 0.0f));
                posed.push_back(GfVec3f(0.15f * x, 0.25f * y,
                                        (x == 2 && y == 2) ? 0.2f : 0.0f));
            }
        }
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                const int a = y * 5 + x;
                counts.push_back(4);
                for (int index : {a, a + 1, a + 6, a + 5}) {
                    indices.push_back(index);
                }
            }
        }
        CHECK(mesh.CreateAttribute(TfToken("points"),
                                   SdfValueTypeNames->Point3fArray)
                  .Set(posed));
        CHECK(mesh.CreateAttribute(TfToken("faceVertexCounts"),
                                   SdfValueTypeNames->IntArray)
                  .Set(counts));
        CHECK(mesh.CreateAttribute(TfToken("faceVertexIndices"),
                                   SdfValueTypeNames->IntArray)
                  .Set(indices));
        auto chain = builder.NewMoverChain("Deform", target);
        const UsdPrim mover = wrinkle
                                  ? chain.AddWrinkleMover("Mover").GetPrim()
                                  : chain.AddDeltaMushMover("Mover").GetPrim();
        CHECK(mover.GetAttribute(TfToken("inputs:restPoints")).Set(rest));
        CHECK(mover.GetAttribute(TfToken("inputs:pinBorders")).Set(false));
        const UsdAttribute iterations =
            mover.GetAttribute(TfToken("inputs:iterations"));
        CHECK(iterations.Set(4, UsdTimeCode(1.0)));
        CHECK(iterations.Set(12, UsdTimeCode(3.0)));
        const TfToken amplitudeName(wrinkle ? "inputs:wrinkleScale"
                                            : "inputs:displacement");
        const UsdAttribute amplitude = mover.GetAttribute(amplitudeName);
        // A connected scalar exercises the same resolved read as live.
        const UsdAttribute driver = mesh.CreateAttribute(
            TfToken("deformAmount"), SdfValueTypeNames->Float);
        CHECK(driver.Set(0.0f, UsdTimeCode(1.0)));
        CHECK(driver.Set(1.0f, UsdTimeCode(3.0)));
        CHECK(amplitude.SetConnections({driver.GetPath()}));
        if (wrinkle) {
            CHECK(mover.GetAttribute(TfToken("inputs:topology"))
                      .Set(TfToken("surfaceStruts")));
            CHECK(mover.GetAttribute(TfToken("inputs:pinPoints"))
                      .Set(VtIntArray{0, 4}));
        }
        if (variant >= 2) {
            CHECK(
                mover.GetAttribute(TfToken("inputs:smoothing"))
                    .Set(TfToken(variant == 2 ? "simple" : "lengthWeighted")));
            CHECK(mover.GetAttribute(TfToken("inputs:frameTransport"))
                      .Set(TfToken("corner")));
            CHECK(mover.GetAttribute(TfToken("inputs:smoothWeights"))
                      .Set(VtFloatArray(rest.size(), 0.65f)));
            CHECK(mover.GetAttribute(TfToken("inputs:onlySmooth"))
                      .Set(variant == 3));
            GfMatrix4d computationToTarget(1.0);
            computationToTarget.SetScale(GfVec3d(1.3, 0.7, 2.0));
            CHECK(mover.GetAttribute(TfToken("inputs:computationToTarget"))
                      .Set(computationToTarget));
            const UsdPrim frame = stage->DefinePrim(
                SdfPath("/Rig/ComputationFrame"), TfToken("RigExecControl"));
            CHECK(frame.GetAttribute(TfToken("avars:rz"))
                      .Set(15.0, UsdTimeCode(1)));
            CHECK(frame.GetAttribute(TfToken("avars:rz"))
                      .Set(40.0, UsdTimeCode(3)));
            CHECK(mover.GetRelationship(TfToken("rigExec:frame"))
                      .SetTargets({frame.GetPath()}));
            CHECK(mover.GetRelationship(TfToken("rigExec:frame"))
                      .SetMetadata(TfToken("rigExecReadPhase"),
                                   TfToken("final")));
        }
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile());
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        std::string error;
        CHECK(RigExecCanFreezeProgram(evaluator, &error));
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("iterative mover freeze refused: %s\n", error.c_str());
            continue;
        }
        RigExecChainSampleBindings bindings;
        CHECK(RigExecBindChainSampleInputs(evaluator, &bindings, &error));
        RigExecBurstSampleCache cache;
        CHECK(RigExecBuildBurstSampleCache(
            *evaluator.GetBakedProgram(), bindings, {},
            RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
        RigExecCancellationSource cancellation;
        uint64_t previousDigest = 0;
        VtVec3fArray previousPoints;
        for (double frame : {3.0, 2.0, 1.0, 3.0}) {
            RigExecFrameInputs plain, burst;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                           &plain, &error));
            CHECK(RigExecSampleFrameInputsWithBurstCache(
                evaluator, UsdTimeCode(frame), {}, &cache, &burst, &error));
            const uint64_t digest = RigExecControlStateDigest(plain);
            CHECK(digest ==
                  RigExecControlStateDigestWithBurstCache(burst, {}, &cache));
            CHECK(digest != previousDigest);
            previousDigest = digest;
            const auto warmed = RunWarmingJob(&evaluator, rig, frozen, burst,
                                              &cancellation, nullptr);
            const auto live = evaluator.Evaluate(UsdTimeCode(frame));
            CheckPosesBitIdentical(wrinkle ? "wrinkle" : "delta mush", live,
                                   warmed);
            const auto found = ReadFrame(warmed).movedProperties.find(target);
            CHECK(found != ReadFrame(warmed).movedProperties.end());
            if (found != ReadFrame(warmed).movedProperties.end() &&
                found->second.IsHolding<VtVec3fArray>()) {
                const auto &points = found->second.UncheckedGet<VtVec3fArray>();
                CHECK(points != previousPoints);
                previousPoints = points;
            }
            CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        }
        // A standing override at the same time must also change the digest
        // and match a live evaluation of that override.
        RigExecValueOverride override;
        override.prim = mover.GetPath();
        override.attribute = amplitudeName;
        override.value = VtValue(0.25f);
        evaluator.SetInteractiveOverrides({override});
        RigExecFrameInputs overridden;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {override},
                                       &overridden, &error));
        CHECK(RigExecControlStateDigest(overridden) != previousDigest);
        const auto warmed = RunWarmingJob(&evaluator, rig, frozen, overridden,
                                          &cancellation, nullptr);
        const auto live = evaluator.Evaluate(UsdTimeCode(3.0));
        CheckPosesBitIdentical("iterative mover override", live, warmed);
    }
}

// Frozen equals live, bit for bit, on the rigs whose lattices (a phased cage
// among them), wires, deltaMush movers, projector targets and derived
// normals the worker assembles from the job's leaves: each job carries a
// leaf value for every key of those revisions and derived targets, and
// serves live's pose at the stage's first frame and four frames on. (The
// wrinkle, which no example ships, warms in
// TestIterativeMoversWarmBitIdentical.)
void
TestFrozenAssemblesFromLeaves(const std::string &examplesDir)
{
    const std::string fixtures = examplesDir + "/../tests/fixtures/";
    std::set<RigExecRevisionOp> warmed;
    for (const std::string &stagePath :
         {examplesDir + "/06_LatticeBulge.usda",
          examplesDir + "/13_ReadPhases.usda",
          examplesDir + "/2d/bust/bust_anim.usda",
          fixtures + "projector_spaces.usda",
          fixtures + "computed_path_reads.usda",
          // Kept in the pull-request example sample: the only wire.
          examplesDir + "/biped/Biped_stack_anim.usda"}) {
        UsdStageRefPtr stage = UsdStage::Open(stagePath);
        CHECK(stage);
        if (!stage) {
            continue;
        }
        SdfPath rig;
        for (const UsdPrim &prim : stage->TraverseAll()) {
            if (prim.GetTypeName() == "RigExecRoot") {
                rig = prim.GetPath();
                break;
            }
        }
        CHECK(!rig.IsEmpty());
        RigExecRigEvaluator evaluator(stage, rig);
        std::vector<std::string> errors;
        CHECK(evaluator.Compile(&errors));
        const double start = stage->GetStartTimeCode();
        CHECK(evaluator.Evaluate(UsdTimeCode(start)).valid);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        if (!RigExecFreezeProgram(evaluator, &frozen, &error)) {
            std::printf("frozen leaves: %s does not freeze (%s)\n",
                        stagePath.c_str(), error.c_str());
            continue;
        }
        {
            // The keys the worker reads instead of building them: the
            // sampler's own, one per revision and one per weight point leaf.
            const RigExecBakedProgramImpl &B =
                rigExec::RigExecBakedProgramAccess::StepGraph(
                    *evaluator.GetBakedProgram());
            CHECK(frozen->bindings->moverDefaultWeightKeys.size() ==
                  B.revisionIndex.size());
            for (size_t r = 0;
                 r < B.revisionIndex.size() &&
                 r < frozen->bindings->moverDefaultWeightKeys.size();
                 ++r) {
                const auto &[c, i] = B.revisionIndex[r];
                CHECK(frozen->bindings->moverDefaultWeightKeys[r] ==
                      B.chains[size_t(c)]
                          .revisions[size_t(i)]
                          .moverPath.AppendProperty(
                              TfToken("inputs:defaultWeight")));
            }
            for (const auto &object : B.weightObjects)
                CHECK(object.pointFrozenKeys.size() ==
                      object.pointLeaves.decl.keys.size());
        }
        RigExecCancellationSource cancellation;
        for (const double frame : {start, start + 4.0}) {
            RigExecFrameInputs inputs;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                           &inputs, &error));
            if (frame == start) {
                // What one retained frame carries: the constant head leaves
                // ride the shared table, not the frame. For comparison, the
                // same vector with every constant added as a sample.
                size_t constants = 0, varying = 0;
                RigExecFrameInputs allSampled = inputs;
                allSampled.headLeafConstants.reset();
                if (const RigExecHeadLeafConstants *table =
                        inputs.headLeafConstants.get()) {
                    for (size_t j = 0; j < table->keys.size(); ++j) {
                        if (table->varying[j]) {
                            ++varying;
                            continue;
                        }
                        ++constants;
                        allSampled.Add(table->keys[j], table->values[j],
                                       !table->values[j].IsEmpty());
                    }
                }
                std::printf(
                    "frozen leaves: %s samples %zu, head leaves %zu "
                    "constant + %zu varying, retained sources %zu B (%zu B "
                    "with the constants as samples)\n",
                    stagePath.c_str(), inputs.values.size(), constants, varying,
                    RigExecRetainedSourcesBytes(
                        RigExecCaptureRetainedState(inputs, {}, 0, 0, 0)),
                    RigExecRetainedSourcesBytes(
                        RigExecCaptureRetainedState(allSampled, {}, 0, 0, 0)));
            }
            const RigExecBakedProgramImpl &B =
                rigExec::RigExecBakedProgramAccess::StepGraph(
                    *evaluator.GetBakedProgram());
            const auto carried =
                [&](const std::vector<VtValue> &values,
                    const RigExecBakedProgramImpl::GeomRevision &revision) {
                    const bool held =
                        revision.leaves.decl.assembles &&
                        values.size() == revision.leaves.decl.keys.size();
                    if (!held) {
                        std::printf("FAIL frozen leaves %s: %s travels without "
                                    "its leaves\n",
                                    stagePath.c_str(),
                                    revision.moverPath.GetText());
                    }
                    CHECK(held);
                    warmed.insert(revision.op);
                };
            CHECK(inputs.revisionLeaves.size() == B.revisionIndex.size());
            for (size_t r = 0;
                 r < B.revisionIndex.size() && r < inputs.revisionLeaves.size();
                 ++r) {
                const auto &[c, i] = B.revisionIndex[r];
                const auto &revision = B.chains[size_t(c)].revisions[size_t(i)];
                if (revision.op == RigExecRevisionOp::Lattice ||
                    revision.op == RigExecRevisionOp::Wire ||
                    revision.op == RigExecRevisionOp::DeltaMush ||
                    revision.op == RigExecRevisionOp::Wrinkle) {
                    carried(inputs.revisionLeaves[r], revision);
                }
            }
            CHECK(inputs.derivedLeaves.size() == B.derivedIndex.size());
            for (size_t d = 0;
                 d < B.derivedIndex.size() && d < inputs.derivedLeaves.size();
                 ++d) {
                const auto &[c, i] = B.derivedIndex[d];
                carried(inputs.derivedLeaves[d],
                        B.chains[size_t(c)].derived[size_t(i)].revision);
            }
            const RigExecRigPose job = RunWarmingJob(
                &evaluator, rig, frozen, inputs, &cancellation, nullptr);
            const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
            CHECK(live.valid);
            CheckPosesBitIdentical(TfStringPrintf("frozen leaves %s frame %g",
                                                  stagePath.c_str(), frame)
                                       .c_str(),
                                   live, job);
            CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        }
        std::printf("frozen leaves: %s warmed\n", stagePath.c_str());
    }
    for (const RigExecRevisionOp op :
         {RigExecRevisionOp::Lattice, RigExecRevisionOp::Wire,
          RigExecRevisionOp::DeltaMush, RigExecRevisionOp::SurfaceProjector,
          RigExecRevisionOp::ShaderDials,
          RigExecRevisionOp::RecomputeNormals}) {
        if (!warmed.count(op)) {
            std::printf("FAIL frozen leaves: no rig warmed op %d\n", int(op));
        }
        CHECK(warmed.count(op) == 1);
    }
}

// The lattice stack (examples/06_LatticeBulge.usda) warms bit-identically:
// a Lattice cage bulge through a Smooth pass into a VolumeCorrect hold,
// with the cage keyed at 1001/1024/1048.
void
TestLatticeStackWarmsBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(examplesDir + "/06_LatticeBulge.usda",
                                  {1001.0}, {1012.0, 1024.0, 1036.0, 1048.0},
                                  SdfPath("/LatticeAsset/Geom/Slab.points"));
}

// The drape (examples/07_SurfaceDrape.usda) warms bit-identically: two
// SurfaceProject movers over a ground mesh keyed at 1001/1024/1048.
void
TestSurfaceDrapeWarmsBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(
        examplesDir + "/07_SurfaceDrape.usda", {1001.0},
        {1012.0, 1024.0, 1036.0, 1048.0},
        SdfPath("/DrapeAsset/Geom/ProjectSticker.points"));
}

void
TestSurfaceSnapWarmsBitIdentical()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "SourceFrame" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "TargetFrame" {}
  def Mesh "Surface" {
   point3f[] points = [(0,0,0),(1,0,0),(0,1,0)]
   int[] faceVertexCounts = [3]
   int[] faceVertexIndices = [0,1,2]
  }
  def Points "Target" {
   point3f[] points = [(0.2,0.3,0.5)]
  }
  def Scope "Movers" {
   def RigExecMatrixMover "MoveSurface" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Surface.points>
    rel rigExec:transform = </Rig/SourceFrame>
   }
   def RigExecSurfaceMover "Shrink" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:surface = </Rig/Surface> (rigExecReadPhase = "final")
    rel rigExec:frames = [</Rig/SourceFrame>, </Rig/TargetFrame>] (rigExecReadPhase = "final")
    token rigExec:pointSpace = "common"
    token rigExec:snapMode = "inside"
    float rigExec:offset.timeSamples = {1: 0.05, 2: 0.06, 3: 0.07}
    float[] rigExec:mask = [0.5]
    int[] rigExec:triangles = [0,1,2]
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    RigExecCancellationSource cancellation;
    const std::vector<RigExecValueOverride> noOverrides;
    for (double time : {2.0, 3.0, 1.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("surface freeze: %s\n", error.c_str());
            return;
        }
        RigExecChainSampleBindings pinned;
        CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
        RigExecBurstSampleCache cache;
        CHECK(RigExecBuildBurstSampleCache(
            *evaluator.GetBakedProgram(), pinned, noOverrides,
            RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
        RigExecFrameInputs plain, burst;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time),
                                       noOverrides, &plain, &error));
        CHECK(RigExecSampleFrameInputsWithBurstCache(
            evaluator, UsdTimeCode(time), noOverrides, &cache, &burst, &error));
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, plain,
                                          &cancellation, nullptr);
        const auto cached = RunWarmingJob(&evaluator, root, frozen, burst,
                                          &cancellation, nullptr);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("surface snap frozen", live, warmed);
        CheckPosesBitIdentical("surface snap burst", live, cached);
        const auto found = ReadFrame(live).movedProperties.find(target);
        CHECK(found != ReadFrame(live).movedProperties.end());
        if (found != ReadFrame(live).movedProperties.end()) {
            const auto points = found->second.Get<VtVec3fArray>();
            const float z = time == 1 ? .275f : time == 2 ? .37f : .44f;
            CHECK(points.size() == 1 && std::abs(points[0][2] - z) < 1e-6f);
        }
    }
}

void
TestRegularLatticeWarmsBitIdentical()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "CageFrame" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
   double avars:rz.timeSamples = {1: 0, 2: 20, 3: 40}
  }
  def RigExecControl "TargetFrame" {}
  def Points "Cage" {
   point3f[] points = [(-0.5,-0.5,0),(0.5,-0.5,0),(-0.5,0.5,0),(0.5,0.5,0.2)]
  }
  def Points "Target" {
   point3f[] points = [(0.2,0.3,0.5),(-0.9,0.1,0)]
  }
  def Scope "Movers" {
   def RigExecMatrixMover "MoveCage" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Cage.points>
    rel rigExec:transform = </Rig/CageFrame>
   }
   def RigExecLatticeMover "Lattice" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:cage = </Rig/Cage> (rigExecReadPhase = "final")
    rel rigExec:frames = [</Rig/CageFrame>, </Rig/TargetFrame>] (rigExecReadPhase = "final")
    token rigExec:evaluation = "regularGrid"
    token rigExec:pointSpace = "common"
    token rigExec:interpolationU = "cardinal"
    token rigExec:interpolationV = "catmullRom"
    int3 rigExec:divisions = (2,2,1)
    float3 rigExec:origin = (-0.5,-0.5,0)
    float3 rigExec:spacing = (1,1,0)
    float rigExec:strength.timeSamples = {1: 0.5, 2: 0.8, 3: 1}
    float[] rigExec:mask = [0.5,1]
   }
  }
 }
)USD"));
    const SdfPath root("/Rig");
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (const auto &error : errors)
        std::printf("lattice compile: %s\n", error.c_str());
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0, 1.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("lattice freeze: %s\n", error.c_str());
            return;
        }
        RigExecChainSampleBindings pinned;
        CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
        RigExecBurstSampleCache cache;
        CHECK(RigExecBuildBurstSampleCache(
            *evaluator.GetBakedProgram(), pinned, {},
            RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
        RigExecFrameInputs plain, burst;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {}, &plain,
                                       &error));
        CHECK(RigExecSampleFrameInputsWithBurstCache(
            evaluator, UsdTimeCode(time), {}, &cache, &burst, &error));
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, plain,
                                          &cancellation, nullptr);
        const auto cached = RunWarmingJob(&evaluator, root, frozen, burst,
                                          &cancellation, nullptr);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("regular lattice frozen", live, warmed);
        CheckPosesBitIdentical("regular lattice burst", live, cached);
    }
}

// A frozen job over a half-strength matrix run as op nodes, at a frame where
// only the points entering it move (an animated matrix runs before it): its
// own chain head does not rerun in the clone, so its range steps read the
// looked-up enabled and default weight the clone copied, and the warmed pose
// equals live.
void
TestOpMatrixCloneKeepsLookups()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "Frame" {
   double avars:tx = 0.25
   double avars:rz = 30
  }
  def Points "Target" {}
  def Scope "Movers" {
   def RigExecMatrixMover "Move" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    float inputs:defaultWeight = 0.5
   }
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    // Enough points for a range chain of several vertex groups.
    VtVec3fArray points(8192);
    for (size_t i = 0; i < points.size(); ++i)
        points[i] = GfVec3f(0.01f * float(i % 97), 0.02f * float(i % 31),
                            0.001f * float(i));
    UsdGeomPoints(stage->GetPrimAtPath(target.GetPrimPath()))
        .CreatePointsAttr()
        .Set(points);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    CHECK(std::any_of(
        B.steps.begin(), B.steps.end(), [](const RigExecBakedStep &step) {
            return step.kind == RigExecBakedStepKind::OpChainRange;
        }));
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("op matrix freeze: %s\n", error.c_str());
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("op matrix clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
}

// A weighted Range matrix runs as op nodes in a frozen job too: Move reads
// a dense painted packet and Tilt a sparse one from their packet nodes, and
// both read an animated rigExec:weightBlend through a per-frame lookup that
// their range steps read directly. At frames 2 and 3 neither head reruns in
// the job, only their groups behind Raise, so the clone's looked-up blend
// is the one CopyOpLookups carried from the source.
void
TestWeightedOpMatrixClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "Frame" {
   double avars:tx = 0.25
   double avars:rz = 30
  }
  def Points "Target" {}
  def Scope "Weights" {
   def RigExecStaticWeight "Dense" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "dense"
    float rigExec:defaultWeight = 0
   }
   def RigExecStaticWeight "Sparse" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "sparse"
    float rigExec:defaultWeight = 0
   }
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Move" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    rel rigExec:weightObject = </Rig/Weights/Dense>
    token rigExec:weightBlend.timeSamples = {1: "radial", 2: "radial", 3: "radial"}
   }
   def RigExecMatrixMover "Tilt" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    rel rigExec:weightObject = </Rig/Weights/Sparse>
    token rigExec:weightBlend.timeSamples = {1: "radial", 2: "radial", 3: "radial"}
   }
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    VtVec3fArray points(8192);
    VtFloatArray dense(points.size());
    VtFloatArray sparse;
    VtIntArray indices;
    for (size_t i = 0; i < points.size(); ++i) {
        points[i] = GfVec3f(0.01f * float(i % 97), 0.02f * float(i % 31),
                            0.001f * float(i));
        dense[i] = 0.25f * float(i % 5);
        if (i % 7 == 3) {
            indices.push_back(int(i));
            sparse.push_back(0.125f * float(i % 9));
        }
    }
    UsdGeomPoints(stage->GetPrimAtPath(target.GetPrimPath()))
        .CreatePointsAttr()
        .Set(points);
    stage->GetPrimAtPath(SdfPath("/Rig/Weights/Dense"))
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(dense);
    const UsdPrim sparseWeight =
        stage->GetPrimAtPath(SdfPath("/Rig/Weights/Sparse"));
    sparseWeight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(sparse);
    sparseWeight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    for (const std::string &error : errors)
        std::printf("weighted op matrix compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t blends = 0;
    if (B.opProgram)
        for (const auto &lookup : B.opProgram->layout.lookups)
            blends +=
                lookup.source ==
                    uint8_t(rigExec::eval::OpLookupSource::RevisionLeaf) &&
                lookup.read == uint8_t(rigExec::eval::OpRevisionRead::Radial);
    CHECK(blends == 2);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("weighted op matrix freeze: %s\n", error.c_str());
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("weighted op matrix clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    // A disabled op-run revision reports disabled, an enabled one ok.
    stage->GetPrimAtPath(SdfPath("/Rig/Movers/Tilt"))
        .CreateAttribute(TfToken("inputs:enabled"), SdfValueTypeNames->Bool)
        .Set(false);
    CHECK(evaluator.Evaluate(UsdTimeCode(3)).valid);
    const RigExecBakedProgramImpl &after =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t disabled = 0, ok = 0;
    for (const auto &chain : after.chains)
        for (const auto &revision : chain.revisions) {
            disabled += revision.resultStatus == "disabled";
            ok += revision.resultStatus == "ok";
        }
    CHECK(disabled == 1 && ok == 2);
}

// Range smooths run as Smooth op nodes sharing range chains with the
// matrices beside them: a frozen job's clone, with empty range scratch,
// warms bit-identically to the live program, under a weight object's
// packet, a default weight and a sparse matrix walk; a disabled smooth
// reports disabled.
void
TestWeightedOpSmoothClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "Frame" {
   double avars:tx = 0.25
   double avars:rz.timeSamples = {1: 10, 2: 30, 3: 50}
  }
  def Mesh "Target" {}
  def Scope "Weights" {
   def RigExecStaticWeight "Dense" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "dense"
    float rigExec:defaultWeight = 0
   }
   def RigExecStaticWeight "Sparse" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "sparse"
    float rigExec:defaultWeight = 0
   }
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Tilt" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    rel rigExec:weightObject = </Rig/Weights/Sparse>
   }
   def RigExecSmoothMover "Settle" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    float inputs:defaultWeight = 0.5
   }
   def RigExecSmoothMover "Soften" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:weightObject = </Rig/Weights/Dense>
   }
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    constexpr int kSide = 96;
    VtVec3fArray points(size_t(kSide * kSide));
    VtIntArray counts, faces;
    VtFloatArray dense(points.size());
    VtFloatArray sparse;
    VtIntArray indices;
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            const size_t i = size_t(y * kSide + x);
            points[i] = GfVec3f(0.25f * float(x), 0.125f * float(y),
                                0.1f * float((x * 7 + y * 3) % 11));
            dense[i] = 0.25f * float(i % 5);
            if (i % 7 == 3) {
                indices.push_back(int(i));
                sparse.push_back(0.125f * float(i % 9));
            }
            if (x + 1 < kSide && y + 1 < kSide) {
                const int a = y * kSide + x;
                counts.push_back(4);
                for (const int v : {a, a + 1, a + kSide + 1, a + kSide})
                    faces.push_back(v);
            }
        }
    const UsdPrim mesh = stage->GetPrimAtPath(target.GetPrimPath());
    mesh.GetAttribute(TfToken("points")).Set(points);
    mesh.GetAttribute(TfToken("faceVertexCounts")).Set(counts);
    mesh.GetAttribute(TfToken("faceVertexIndices")).Set(faces);
    stage->GetPrimAtPath(SdfPath("/Rig/Weights/Dense"))
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(dense);
    const UsdPrim sparseWeight =
        stage->GetPrimAtPath(SdfPath("/Rig/Weights/Sparse"));
    sparseWeight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(sparse);
    sparseWeight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    for (const std::string &error : errors)
        std::printf("weighted op smooth compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t smooths = 0, revisions = 0;
    for (const auto &chain : B.chains)
        for (const auto &revision : chain.revisions) {
            smooths += revision.opSmooth;
            revisions += revision.OpNodes();
        }
    CHECK(smooths == 2 && revisions == 4);
    CHECK(B.opProgram && B.opProgram->layout.chains.size() < revisions);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("weighted op smooth freeze: %s\n", error.c_str());
            break;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("weighted op smooth clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
    stage->GetPrimAtPath(SdfPath("/Rig/Movers/Soften"))
        .CreateAttribute(TfToken("inputs:enabled"), SdfValueTypeNames->Bool)
        .Set(false);
    CHECK(evaluator.Evaluate(UsdTimeCode(3)).valid);
    const RigExecBakedProgramImpl &after =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t disabled = 0, ok = 0;
    for (const auto &chain : after.chains)
        for (const auto &revision : chain.revisions) {
            disabled += revision.resultStatus == "disabled";
            ok += revision.resultStatus == "ok";
        }
    CHECK(disabled == 1 && ok == 3);
}

// A Range delta mush runs as a DeltaMush op node sharing a range chain with
// the smooth and the matrices beside it: a frozen job's clone, with empty
// range scratch and an animated step looked up per frame, warms
// bit-identically to the live program under a weight object's packet; a
// disabled delta mush reports disabled.
void
TestWeightedOpMushClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "Frame" {
   double avars:tx = 0.25
   double avars:rz.timeSamples = {1: 10, 2: 30, 3: 50}
  }
  def Mesh "Target" {}
  def Scope "Weights" {
   def RigExecStaticWeight "Dense" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "dense"
    float rigExec:defaultWeight = 0
   }
   def RigExecStaticWeight "Sparse" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "sparse"
    float rigExec:defaultWeight = 0
   }
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Tilt" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    rel rigExec:weightObject = </Rig/Weights/Sparse>
   }
   def RigExecSmoothMover "Settle" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    float inputs:defaultWeight = 0.5
   }
   def RigExecDeltaMushMover "Soften" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:weightObject = </Rig/Weights/Dense>
    int inputs:iterations = 3
    float inputs:step.timeSamples = {1: 0.5, 2: 0.4, 3: 0.3}
   }
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    constexpr int kSide = 96;
    VtVec3fArray points(size_t(kSide * kSide));
    VtIntArray counts, faces;
    VtFloatArray dense(points.size());
    VtFloatArray sparse;
    VtIntArray indices;
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            const size_t i = size_t(y * kSide + x);
            points[i] = GfVec3f(0.25f * float(x), 0.125f * float(y),
                                0.1f * float((x * 7 + y * 3) % 11));
            dense[i] = 0.25f * float(i % 5);
            if (i % 7 == 3) {
                indices.push_back(int(i));
                sparse.push_back(0.125f * float(i % 9));
            }
            if (x + 1 < kSide && y + 1 < kSide) {
                const int a = y * kSide + x;
                counts.push_back(4);
                for (const int v : {a, a + 1, a + kSide + 1, a + kSide})
                    faces.push_back(v);
            }
        }
    const UsdPrim mesh = stage->GetPrimAtPath(target.GetPrimPath());
    mesh.GetAttribute(TfToken("points")).Set(points);
    mesh.GetAttribute(TfToken("faceVertexCounts")).Set(counts);
    mesh.GetAttribute(TfToken("faceVertexIndices")).Set(faces);
    stage->GetPrimAtPath(SdfPath("/Rig/Weights/Dense"))
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(dense);
    const UsdPrim sparseWeight =
        stage->GetPrimAtPath(SdfPath("/Rig/Weights/Sparse"));
    sparseWeight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(sparse);
    sparseWeight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    for (const std::string &error : errors)
        std::printf("weighted op mush compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t mushes = 0, revisions = 0;
    for (const auto &chain : B.chains)
        for (const auto &revision : chain.revisions) {
            mushes += revision.opMush;
            revisions += revision.OpNodes();
        }
    CHECK(mushes == 1 && revisions == 4);
    CHECK(B.opProgram && B.opProgram->layout.chains.size() < revisions);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    for (const std::string &line : rest.diagnostics)
        std::printf("weighted op mush: %s\n", line.c_str());
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("weighted op mush freeze: %s\n", error.c_str());
            break;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("weighted op mush clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
    stage->GetPrimAtPath(SdfPath("/Rig/Movers/Soften"))
        .CreateAttribute(TfToken("inputs:enabled"), SdfValueTypeNames->Bool)
        .Set(false);
    CHECK(evaluator.Evaluate(UsdTimeCode(3)).valid);
    const RigExecBakedProgramImpl &after =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t disabled = 0, ok = 0;
    for (const auto &chain : after.chains)
        for (const auto &revision : chain.revisions) {
            disabled += revision.resultStatus == "disabled";
            ok += revision.resultStatus == "ok";
        }
    CHECK(disabled == 1 && ok == 3);
}

// A lattice between two matrices on one 96 x 96 mesh: a sparse Tilt, a
// dense-weighted Bulge over an animated cage and a Raise share op chains,
// and a frozen job over them runs bit-identically with released gathers
// poisoned. Disabling the lattice reports it disabled.
void TestWeightedOpLatticeClone();
void TestOpWireClone();

// A Range blend shape whose dense targets move (one animated, one held) and
// whose channel weight moves runs as a BlendShape op node beside a matrix
// mover; frozen jobs over its shared chain warm bit-identically with released
// gathers poisoned.
void
TestDenseOpBlendClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def Mesh "Target" {}
  def Scope "Channels" {
   def RigExecBlendInput "Smile" {
    float inputs:weight.timeSamples = {1: 0.2, 2: 0.55, 3: 0.9}
    rel rigExec:samples = [</Rig/Channels/Smile/Half>, </Rig/Channels/Smile/Full>]
    def RigExecBlendSample "Half" {
     float rigExec:activation = 0.5
     rel rigExec:targetPoints = </Rig/Shapes/Half.points>
    }
    def RigExecBlendSample "Full" {
     float rigExec:activation = 1
     rel rigExec:targetPoints = </Rig/Shapes/Full.points>
    }
   }
  }
  def Scope "Shapes" {
   def Mesh "Half" {}
   def Mesh "Full" {}
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
   def RigExecBlendShapeMover "Blend" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:blendInputs = </Rig/Channels/Smile>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    constexpr int kSide = 96;
    VtVec3fArray points(size_t(kSide * kSide));
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x)
            points[size_t(y * kSide + x)] =
                GfVec3f(0.25f * float(x), 0.125f * float(y),
                        0.1f * float((x * 7 + y * 3) % 11));
    stage->GetPrimAtPath(target.GetPrimPath())
        .GetAttribute(TfToken("points"))
        .Set(points);
    const auto shifted = [&](float dz) {
        VtVec3fArray moved = points;
        for (size_t i = 0; i < moved.size(); ++i)
            moved[i] += GfVec3f(0.0f, 0.01f * float(i % 7), dz);
        return moved;
    };
    const UsdAttribute half = stage->GetPrimAtPath(SdfPath("/Rig/Shapes/Half"))
                                  .GetAttribute(TfToken("points"));
    for (double time : {1.0, 2.0, 3.0})
        half.Set(shifted(0.2f * float(time)), UsdTimeCode(time));
    stage->GetPrimAtPath(SdfPath("/Rig/Shapes/Full"))
        .GetAttribute(TfToken("points"))
        .Set(shifted(1.0f));
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (const std::string &error : errors)
        std::printf("dense op blend compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t blends = 0, targets = 0;
    for (const auto &chain : B.chains)
        for (const auto &revision : chain.revisions) {
            blends += revision.blendChunked;
            for (const auto &channel : revision.opBlendSamples)
                for (const auto &sample : channel)
                    targets += sample.target >= 0;
        }
    CHECK(blends == 1 && targets == 1);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("dense op blend freeze: %s\n", error.c_str());
            break;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("dense op blend clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
}

// A Range wire whose driver curve moves runs as a Wire op node beside a
// matrix mover; frozen jobs over its shared chain warm bit-identically with
// released gathers poisoned.
void
TestOpWireClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def Mesh "Target" {}
  def Scope "Bind" {}
  def NurbsCurves "Curve" {
   int[] curveVertexCounts = [2]
   int[] order = [2]
   double[] knots = [0, 0, 1, 1]
   point3f[] points = [(0, 0, 0), (24, 0, 0)]
   point3f[] points.timeSamples = {
    1: [(0, 0, 0), (24, 0.5, 0)],
    2: [(0, 0.25, 0), (24, 1.5, 0.5)],
    3: [(0, 0.5, 0.25), (24, 2, 1)],
   }
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
   def RigExecCurveMover "Wire" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    uniform token rigExec:mode = "wire"
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:driverCurve = </Rig/Curve>
    rel rigExec:bindCoordinates = </Rig/Bind.st>
    float inputs:defaultWeight = 0.75
    float inputs:dropoffDistance = 6
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    constexpr int kSide = 96;
    VtVec3fArray points(size_t(kSide * kSide));
    VtVec2fArray binds(points.size());
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            const size_t i = size_t(y * kSide + x);
            points[i] = GfVec3f(0.25f * float(x), 0.125f * float(y),
                                0.1f * float((x * 7 + y * 3) % 11));
            binds[i] = GfVec2f(float(x) / float(kSide - 1), 0.0625f * float(y));
        }
    stage->GetPrimAtPath(target.GetPrimPath())
        .GetAttribute(TfToken("points"))
        .Set(points);
    stage->GetPrimAtPath(SdfPath("/Rig/Bind"))
        .CreateAttribute(TfToken("st"), SdfValueTypeNames->Float2Array)
        .Set(binds);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (const std::string &error : errors)
        std::printf("op wire compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t wires = 0;
    for (const auto &chain : B.chains)
        for (const auto &revision : chain.revisions)
            wires += revision.opWire && !revision.opWhole;
    CHECK(wires == 1);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("op wire freeze: %s\n", error.c_str());
            break;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("op wire clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
}

void
TestWeightedOpLatticeClone()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
 def RigExecRoot "Rig" {
  def RigExecControl "Lift" {
   double avars:tz.timeSamples = {1: 0.1, 2: 0.3, 3: 0.45}
  }
  def RigExecControl "Frame" {
   double avars:tx = 0.25
   double avars:rz.timeSamples = {1: 10, 2: 30, 3: 50}
  }
  def Mesh "Target" {}
  def Mesh "Cage" {
   point3f[] points = [(-1, -1, -1), (25, -1, -1), (-1, 13, -1), (25, 13, -1), (-1, -1, 2), (25, -1, 2), (-1, 13, 2), (25, 13, 2)]
   point3f[] points.timeSamples = {
    1: [(-1, -1, -1), (25, -1, -1), (-1, 13, -1), (25, 13, -1), (-1, -1, 2), (25, -1, 2), (-1, 13, 2), (25, 13, 2)],
    2: [(-1, -1, -1), (25, -1, -1), (-1, 13, -1), (25, 13, -1), (-1, -1, 3), (26, -1, 2), (-1, 14, 2), (25, 13, 2.5)],
    3: [(-1, -1, -1.5), (25, -1, -1), (-1, 13, -1), (25, 13, -1), (-2, -1, 3), (26, -2, 2), (-1, 14, 2), (25, 13, 3)]
   }
  }
  def Scope "Weights" {
   def RigExecStaticWeight "Dense" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "dense"
    float rigExec:defaultWeight = 0
   }
   def RigExecStaticWeight "Sparse" {
    rel rigExec:weightTarget = </Rig/Target.points>
    token rigExec:representation = "sparse"
    float rigExec:defaultWeight = 0
   }
  }
  def Scope "Movers" {
   def RigExecMatrixMover "Tilt" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Frame>
    rel rigExec:weightObject = </Rig/Weights/Sparse>
   }
   def RigExecLatticeMover "Bulge" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:cage = </Rig/Cage>
    int3 rigExec:divisions = (2, 2, 2)
    rel rigExec:weightObject = </Rig/Weights/Dense>
   }
   def RigExecMatrixMover "Raise" (prepend apiSchemas = ["RigExecMoverAPI"]) {
    rel rigExec:moves = </Rig/Target.points>
    rel rigExec:transform = </Rig/Lift>
   }
  }
 }
)USD"));
    const SdfPath root("/Rig"), target("/Rig/Target.points");
    constexpr int kSide = 96;
    VtVec3fArray points(size_t(kSide * kSide));
    VtFloatArray dense(points.size());
    VtFloatArray sparse;
    VtIntArray indices;
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            const size_t i = size_t(y * kSide + x);
            points[i] = GfVec3f(0.25f * float(x), 0.125f * float(y),
                                0.1f * float((x * 7 + y * 3) % 11));
            dense[i] = 0.25f * float(i % 5);
            if (i % 7 == 3) {
                indices.push_back(int(i));
                sparse.push_back(0.125f * float(i % 9));
            }
        }
    stage->GetPrimAtPath(target.GetPrimPath())
        .GetAttribute(TfToken("points"))
        .Set(points);
    stage->GetPrimAtPath(SdfPath("/Rig/Weights/Dense"))
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(dense);
    const UsdPrim sparseWeight =
        stage->GetPrimAtPath(SdfPath("/Rig/Weights/Sparse"));
    sparseWeight
        .CreateAttribute(TfToken("rigExec:values"),
                         SdfValueTypeNames->FloatArray)
        .Set(sparse);
    sparseWeight
        .CreateAttribute(TfToken("rigExec:indices"),
                         SdfValueTypeNames->IntArray)
        .Set(indices);
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(errors.empty());
    for (const std::string &error : errors)
        std::printf("weighted op lattice compile: %s\n", error.c_str());
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram())
        return;
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t lattices = 0, revisions = 0;
    for (const auto &chain : B.chains)
        for (const auto &revision : chain.revisions) {
            lattices += revision.opLattice;
            revisions += revision.OpNodes();
        }
    CHECK(lattices == 1 && revisions == 3);
    CHECK(B.opProgram && B.opProgram->layout.chains.size() < revisions);
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(true);
    const auto rest = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(rest.valid);
    for (const std::string &line : rest.diagnostics)
        std::printf("weighted op lattice: %s\n", line.c_str());
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("weighted op lattice freeze: %s\n", error.c_str());
            break;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        bool ran = false;
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, &ran);
        CHECK(ran);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid);
        CheckPosesBitIdentical("weighted op lattice clone", live, warmed);
        const auto moved = ReadFrame(live).movedProperties.find(target);
        const auto still = ReadFrame(rest).movedProperties.find(target);
        CHECK(moved != ReadFrame(live).movedProperties.end() &&
              still != ReadFrame(rest).movedProperties.end() &&
              moved->second != still->second);
    }
    rigExec::RigExecBakedProgramTesting::SetPoisonReleasedGathers(false);
    stage->GetPrimAtPath(SdfPath("/Rig/Movers/Bulge"))
        .CreateAttribute(TfToken("inputs:enabled"), SdfValueTypeNames->Bool)
        .Set(false);
    CHECK(evaluator.Evaluate(UsdTimeCode(3)).valid);
    const RigExecBakedProgramImpl &after =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    size_t disabled = 0, ok = 0;
    for (const auto &chain : after.chains)
        for (const auto &revision : chain.revisions) {
            disabled += revision.resultStatus == "disabled";
            ok += revision.resultStatus == "ok";
        }
    CHECK(disabled == 1 && ok == 2);
}

// The ribbon spine (examples/05_TwistRibbonSpine.usda) warms
// bit-identically: a Ribbon revision and an EmitGuidePoints revision over
// one solver's driver frames, plus a matrix fin.
void
TestRibbonSpineWarmsBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(
        examplesDir + "/05_TwistRibbonSpine.usda", {1001.0},
        {1012.0, 1024.0, 1036.0, 1048.0},
        SdfPath("/SpineAsset/Geom/SpineStrip.points"));
}

// The arm (examples/ArmRig.usda) warms bit-identically: VolumeCorrect,
// Ribbon and EmitGuidePoints revisions stacked with matrix skins and a
// blendshape in-between over one mesh. A static rig, so consecutive
// frames agree by construction and only parity is asserted.
void
TestArmRigWarmsBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(examplesDir + "/ArmRig.usda", {1001.0},
                                  {1024.0, 1048.0},
                                  SdfPath("/ArmAsset/Geom/ArmBody.points"),
                                  /*expectMotion=*/false);
}

// The read phases (examples/13_ReadPhases.usda) warm bit-identically: a
// lattice reading its cage at `final` through the run's snapshot store,
// over two matrix movers that pose the cage first.

// A retained workspace must retire a previous Final when its current raw
// base is blocked, then recover through the same compiled graph.
void
TestPointFinalAvailabilitySurvivesRetainedJobs(const std::string &examplesDir)
{
    const auto stage = UsdStage::Open(examplesDir + "/13_ReadPhases.usda");
    CHECK(stage);
    if (!stage)
        return;
    stage->SetEditTarget(stage->GetSessionLayer());
    const SdfPath rig("/ReadPhaseAsset/Rig");
    const SdfPath cage("/ReadPhaseAsset/Geom/Cage.points");
    const SdfPath slab("/ReadPhaseAsset/Geom/Slab.points");
    const auto attribute = stage->GetAttributeAtPath(cage);
    VtVec3fArray authored, rawSlab;
    CHECK(attribute.Get(&authored));
    CHECK(stage->GetAttributeAtPath(slab).Get(&rawSlab));
    CHECK(attribute.Set(authored, UsdTimeCode(1001)));
    CHECK(attribute.Set(SdfValueBlock(), UsdTimeCode(1002)));
    CHECK(attribute.Set(authored, UsdTimeCode(1003)));
    std::string rootBefore, sessionBefore;
    CHECK(stage->GetRootLayer()->ExportToString(&rootBefore));
    CHECK(stage->GetSessionLayer()->ExportToString(&sessionBefore));
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1001)).valid);
    const auto compiledRig = evaluator.GetCompiledRigSignature();
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace);
    if (!workspace)
        return;
    const std::string fallback =
        "diag /ReadPhaseAsset/Rig/Movers/Geometry/SlabLattice: read phase "
        "'final' for " +
        cage.GetString() + " resolved to nothing; read the authored base";
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = compiledRig;
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program)
        return;
    context.slotCount = program->GetProviderCount();
    if (evaluator.GetSolverGuidesEnabled())
        context.flags |= kRigExecFrozenSolverGuidesEnabled;
    if (evaluator.GetPublishWeightFields())
        context.flags |= kRigExecFrozenPublishWeightFields;
    VtVec3fArray first, recovered;
    for (double frame : {1001.0, 1002.0, 1003.0}) {
        const bool blocked = frame == 1002.0;
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        CHECK(!inputs.HasChainResolvedInputs());
        size_t sourceRows = 0;
        for (const auto &sample : inputs.values)
            if (sample.path == cage) {
                ++sourceRows;
                CHECK(sample.hasValue != blocked);
                if (!blocked)
                    CHECK(sample.value == VtValue(authored));
            }
        CHECK(sourceRows == 1);
        context.varyingInputCount = inputs.values.size();
        const auto live = evaluator.Evaluate(UsdTimeCode(frame));
        RigExecFrozenRunReport report;
        const auto pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        if (blocked) {
            // The authored base the miss falls to is blocked too: the
            // lattice's cage holds no point per node, an error in both.
            CHECK(!live.valid && !pose.valid);
            for (const auto *run : {&live, &pose})
                CHECK(std::find(run->diagnostics.begin(),
                                run->diagnostics.end(),
                                fallback) != run->diagnostics.end());
            continue;
        }
        CHECK(live.valid && evaluator.GetCompiledRigSignature() == compiledRig);
        CHECK(report.ran && pose.valid);
        CheckSameReadings("retained point Final availability", live, pose);
        CHECK((std::find(pose.diagnostics.begin(), pose.diagnostics.end(),
                         fallback) != pose.diagnostics.end()) == blocked);
        CHECK((std::find(live.diagnostics.begin(), live.diagnostics.end(),
                         fallback) != live.diagnostics.end()) == blocked);
        CHECK((ReadFrame(pose).movedProperties.count(cage) != 0) == !blocked);
        const auto result = ReadFrame(pose).movedProperties.find(slab);
        CHECK(result != ReadFrame(pose).movedProperties.end() &&
              result->second.IsHolding<VtVec3fArray>());
        if (result != ReadFrame(pose).movedProperties.end() &&
            result->second.IsHolding<VtVec3fArray>()) {
            const auto &points = result->second.UncheckedGet<VtVec3fArray>();
            if (blocked)
                CHECK(points == rawSlab);
            else if (frame == 1001.0)
                first = points;
            else
                recovered = points;
        }
        RigExecFrozenRunReport heldReport;
        const auto held = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &heldReport);
        CHECK(heldReport.ran && held.valid && heldReport.region.empty());
        CheckSameReadings("held retained point Final availability", pose, held);
    }
    std::string rootAfter, sessionAfter;
    CHECK(stage->GetRootLayer()->ExportToString(&rootAfter));
    CHECK(stage->GetSessionLayer()->ExportToString(&sessionAfter));
    CHECK(rootAfter == rootBefore && sessionAfter == sessionBefore);
    CHECK(!first.empty() && !recovered.empty() && first != recovered);
}

void
TestReadPhasesWarmBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(examplesDir + "/13_ReadPhases.usda", {1001.0},
                                  {1012.0, 1024.0, 1036.0, 1048.0},
                                  SdfPath("/ReadPhaseAsset/Geom/Slab.points"));
}

// Read phases on connections (examples/16_ConnectionReadPhases.usda) warm
// bit-identically: the frame-cache sampler publishes each phased reader's
// value from its own pass over the dial's chain, as the live path does.
void
TestConnectionReadPhasesWarmBitIdentical(const std::string &examplesDir)
{
    CheckExampleWarmsBitIdentical(
        examplesDir + "/16_ConnectionReadPhases.usda", {1001.0},
        {1012.0, 1024.0, 1036.0, 1048.0},
        SdfPath("/PhaseConnectAsset/Geom/GainCard.points"));
}

// A constraint stage warms bit-identically: freeze after the history,
// sample each probe frame through both routes, and diff the warmed pose
// against live. The program-shape assertions are the vacuity guard -- the
// seeds are only exercised when the program carries the slots -- and the
// motion assertions keep the comparison honest: consecutive frames must
// digest apart and pose apart, and where the target animates the seeds
// themselves must move, which is what proves the worker patches moving
// seeds rather than replaying freeze-time bases.
void
CheckConstraintStageWarmsBitIdentical(const std::string &stagePath,
                                      const std::vector<double> &history,
                                      const std::vector<double> &frames,
                                      size_t expectXform, size_t expectNative,
                                      size_t expectDelta, bool expectSeedMotion)
{
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    for (double frame : history) {
        CHECK(evaluator.Evaluate(UsdTimeCode(frame)).valid);
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    CHECK(B.xformSlots.size() == expectXform);
    CHECK(B.nativeSources.size() == expectNative);
    CHECK(B.deltaBasePaths.size() == expectDelta);

    RigExecChainSampleBindings pinned;
    std::string error;
    CHECK(RigExecBindChainSampleInputs(evaluator, &pinned, &error));
    RigExecBurstSampleCache cache;
    std::vector<RigExecValueOverride> noOverrides;
    CHECK(RigExecBuildBurstSampleCache(
        *evaluator.GetBakedProgram(), pinned, noOverrides,
        RigExecFrameCacheCompiledRigSignature(evaluator), &cache, &error));
    CHECK(cache.usable);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("freeze refused for %s: %s\n", stagePath.c_str(),
                    error.c_str());
    }
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    RigExecStageFrameSeeds previousSeeds;
    RigExecRigPose previousLive;
    bool havePreviousLive = false;
    uint64_t previousDigest = 0;
    for (double frame : frames) {
        RigExecFrameInputs plain, burst;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &plain, &error));
        CHECK(RigExecSampleFrameInputsWithBurstCache(
            evaluator, UsdTimeCode(frame), noOverrides, &cache, &burst,
            &error));
        CHECK(plain.stageSeeds.xformBase.size() == expectXform);
        CHECK(plain.stageSeeds.nativeOk.size() == expectNative);
        CHECK(plain.stageSeeds.deltaOk.size() == expectDelta);
        CHECK(plain.stageSeeds == burst.stageSeeds);
        CHECK(RigExecFrozenControlDigest(plain) ==
              RigExecFrozenControlDigest(burst));
        CHECK(RigExecControlStateDigestWithBurstCache(burst, {}, &cache) ==
              RigExecControlStateDigest(burst, {}));
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, rig, frozen, plain, &cancellation, nullptr);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        CheckPosesBitIdentical(
            TfStringPrintf("warmed %s frame %g", stagePath.c_str(), frame)
                .c_str(),
            live, warmed);
        const uint64_t digest = RigExecControlStateDigest(plain);
        if (havePreviousLive) {
            CHECK(digest != previousDigest);
            RigExecRigPose motion;
            RigExecComparePoses(previousLive, live, &motion);
            CHECK(motion.comparisonMismatches != 0);
            if (expectSeedMotion) {
                CHECK(previousSeeds != plain.stageSeeds);
            }
        }
        previousSeeds = plain.stageSeeds;
        previousLive = live;
        havePreviousLive = true;
        previousDigest = digest;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        CHECK(frozen != nullptr);
        if (!frozen) {
            return;
        }
    }
}

// The turret (examples/10_AimXformTurret.usda) warms bit-identically: one
// xform slot seeding the barrel's revised transform. The target is static,
// so the seeds do not move -- shape plus bit-identity only.
void
TestAimXformTurretWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/10_AimXformTurret.usda", {1001.0},
        {1012.0, 1024.0, 1036.0, 1048.0}, /*expectXform=*/1,
        /*expectNative=*/0, /*expectDelta=*/0, /*expectSeedMotion=*/false);
}

// The aim diagnostic (examples/aimtest.usda) warms bit-identically: one
// xform slot plus one native source, both moving with the pivot.
void
TestAimtestWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/aimtest.usda", {1.0}, {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/1, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The points-domain aim (examples/aimtest_points.usda) warms
// bit-identically: xform slot, native source, and the geometry-delta base
// the aim measures against, with the delta handed to the points revision
// through the shared fold.
void
TestAimtestPointsWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/aimtest_points.usda", {1.0}, {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/1, /*expectDelta=*/1,
        /*expectSeedMotion=*/true);
}

// The rotation diagnostic (examples/rotateConstraint.usda) warms
// bit-identically: one xform slot plus one native source.
void
TestRotateConstraintWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/rotateConstraint.usda", {1.0},
        {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/1, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The flattened aim (examples/rigexec_flat.usda) warms bit-identically:
// one xform slot plus one native source.
void
TestRigexecFlatWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/rigexec_flat.usda", {0.0}, {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/1, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The parent/rotate/aim stack (examples/par_rot_aim.usd) warms
// bit-identically: one xform slot plus three native sources.
void
TestParRotAimWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/par_rot_aim.usd", {0.0}, {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/3, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The reordered stack (examples/par_rot_aim_redorder.usd) warms
// bit-identically: one xform slot plus three native sources.
void
TestParRotAimReorderWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/par_rot_aim_redorder.usd", {0.0},
        {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/3, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The rotation/parent combo (examples/rot_par_combo.usd) warms
// bit-identically: one xform slot plus two native sources.
void
TestRotParComboWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/rot_par_combo.usd", {0.0}, {25.0, 50.0, 75.0, 100.0},
        /*expectXform=*/1, /*expectNative=*/2, /*expectDelta=*/0,
        /*expectSeedMotion=*/true);
}

// The flattened aim/parent combo (examples/aim_par_combo_flattened.usd)
// warms bit-identically: one xform slot plus two native sources.
void
TestAimParComboFlattenedWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/aim_par_combo_flattened.usd", {0.0},
        {25.0, 50.0, 75.0, 100.0}, /*expectXform=*/1, /*expectNative=*/2,
        /*expectDelta=*/0, /*expectSeedMotion=*/true);
}

// The volume-constrained sweep
// (examples/14_VolumeConstrainedSweep.usda) warms bit-identically: xform
// slot, native source, and the geometry-delta base, with the volume
// weight object bound on the geometry-domain constraint -- which never
// resolves through the oracle (weight stays 1.0; the revision packet
// scales per point), so it freezes where a pose-domain weight object
// refuses.
void
TestVolumeConstrainedSweepWarmsBitIdentical(const std::string &examplesDir)
{
    CheckConstraintStageWarmsBitIdentical(
        examplesDir + "/14_VolumeConstrainedSweep.usda", {1001.0},
        {1012.0, 1024.0, 1036.0, 1048.0}, /*expectXform=*/1,
        /*expectNative=*/1, /*expectDelta=*/1, /*expectSeedMotion=*/true);
}

// Release a supported override after editing its authored source, then
// freeze before live consumes that edit. A cold job at the snapshot's held
// time must use the new source and match the subsequent live generation.
void
TestAFrozenRewarmAfterAReleasedOverrideCarriesTheEdit(
    const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/aimtest.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath rig("/World/RigRoot");
    const SdfPath aim("/World/RigRoot/Movers/RigExecAimConstraint1");
    const UsdAttribute weight = stage->GetPrimAtPath(aim).CreateAttribute(
        TfToken("inputs:defaultWeight"), SdfValueTypeNames->Float);
    CHECK(weight.Set(1.0f, UsdTimeCode(1.0)));
    CHECK(weight.Set(0.5f, UsdTimeCode(100.0)));
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const UsdTimeCode held(50.0);
    CHECK(evaluator.Evaluate(held).valid);
    const RigExecRigPose before = evaluator.Evaluate(held);
    CHECK(before.valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    RigExecValueOverride neutral;
    neutral.prim = aim;
    neutral.attribute = TfToken("inputs:defaultWeight");
    CHECK(weight.Get(&neutral.value, held));
    CHECK(neutral.value.IsHolding<float>());
    const size_t generations = evaluator.GetBakedGenerationCount();
    evaluator.SetInteractiveOverrides({neutral});
    const auto overridden = evaluator.Evaluate(held);
    CHECK(overridden.valid);
    CHECK(evaluator.GetBakedGenerationCount() == generations + 1);
    CheckPosesBitIdentical("neutral constraint envelope override", before,
                           overridden);
    CHECK(weight.Set(0.25f, UsdTimeCode(100.0)));
    CHECK(evaluator.GetLastNoticeDisposition() ==
          RigExecNoticeDisposition::Edited);
    evaluator.SetInteractiveOverrides({});
    CHECK(rigExec::RigExecBakedProgramAccess::StepGraph(
              *evaluator.GetBakedProgram())
              .anyEdited);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    if (!frozen) {
        std::printf("freeze refused: %s\n", error.c_str());
        return;
    }
    CHECK(frozen->program->anyEdited);
    CHECK(frozen->program->lastTime == held);
    RigExecFrameInputs at;
    CHECK(RigExecSampleFrameInputs(evaluator, held, {}, &at, &error));
    RigExecCancellationSource cancellation;
    bool ran = false;
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, frozen, at, &cancellation, &ran);
    CHECK(ran);
    const RigExecRigPose live = evaluator.Evaluate(held);
    CHECK(live.valid);
    CheckPosesBitIdentical("rewarm after a source edit and override release",
                           live, warmed);
    // Sensitivity: the edit moved the pose, so a snapshot that skipped the
    // constraint would have been caught above.
    RigExecRigPose moved;
    RigExecComparePoses(before, live, &moved);
    CHECK(moved.comparisonMismatches != 0);
}

// A snapshot frozen BEFORE a routed value edit, which the live program has
// since run and consumed: the snapshot's own history never saw the edit, and
// the live program's pending flags are gone, so only the per-index edit
// counts identify its outstanding edits. Cold jobs evaluate the captured
// source vector: old inputs reproduce the pre-edit pose, and fresh inputs
// reproduce the current pose from either the old or patched snapshot.
void
TestAStandingSnapshotPatchedAfterALiveRunCarriesTheEdit(
    const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/aimtest.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath rig("/World/RigRoot");
    const SdfPath aim("/World/RigRoot/Movers/RigExecAimConstraint1");
    const UsdAttribute weight = stage->GetPrimAtPath(aim).CreateAttribute(
        TfToken("inputs:defaultWeight"), SdfValueTypeNames->Float);
    CHECK(weight.Set(1.0f, UsdTimeCode(1.0)));
    CHECK(weight.Set(0.5f, UsdTimeCode(100.0)));
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const UsdTimeCode held(50.0);
    CHECK(evaluator.Evaluate(held).valid);
    const RigExecRigPose before = evaluator.Evaluate(held);
    CHECK(before.valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    std::shared_ptr<const RigExecFrozenProgram> standing;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &standing, &error));
    if (!standing) {
        std::printf("freeze refused: %s\n", error.c_str());
        return;
    }
    CHECK(!RigExecFrozenSnapshotOwesLiveEdits(*standing, *program));
    const uint64_t avarDigest = RigExecFrozenAvarRegionDigest(*program);
    RigExecFrameInputs preEdit;
    CHECK(RigExecSampleFrameInputs(evaluator, held, {}, &preEdit, &error));

    CHECK(weight.Set(0.25f, UsdTimeCode(100.0)));
    CHECK(evaluator.GetLastNoticeDisposition() ==
          RigExecNoticeDisposition::Edited);
    const RigExecRigPose live = evaluator.Evaluate(held);
    CHECK(live.valid);
    CHECK(!rigExec::RigExecBakedProgramAccess::StepGraph(*program).anyEdited);
    // The edit moved no avar: the digest alone would keep the snapshot.
    CHECK(RigExecFrozenAvarRegionDigest(*program) == avarDigest);
    CHECK(RigExecFrozenSnapshotOwesLiveEdits(*standing, *program));

    RigExecFrameInputs at;
    CHECK(RigExecSampleFrameInputs(evaluator, held, {}, &at, &error));
    RigExecCancellationSource cancellation;
    // The pre-edit source vector remains immutable after the live edit.
    bool ran = false;
    const RigExecRigPose oldInputs =
        RunWarmingJob(&evaluator, rig, standing, preEdit, &cancellation, &ran);
    CHECK(ran);
    CheckPosesBitIdentical("standing snapshot with pre-edit inputs", before,
                           oldInputs);
    RigExecRigPose stale;
    RigExecComparePoses(live, oldInputs, &stale);
    CHECK(stale.comparisonMismatches != 0);
    ran = false;
    const RigExecRigPose unpatched =
        RunWarmingJob(&evaluator, rig, standing, at, &cancellation, &ran);
    CHECK(ran);
    CheckPosesBitIdentical("standing snapshot with fresh inputs", live,
                           unpatched);

    std::shared_ptr<const RigExecFrozenProgram> patched;
    CHECK(
        RigExecPatchFrozenAvarConstants(*standing, *program, &patched, &error));
    CHECK(patched != nullptr);
    if (!patched) {
        return;
    }
    CHECK(patched->avarPatch &&
          patched->avarPatch->valueEditSerial ==
              rigExec::RigExecBakedProgramAccess::StepGraph(*program)
                  .valueEditSerial);
    CHECK(!RigExecFrozenSnapshotOwesLiveEdits(*patched, *program));
    ran = false;
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, patched, at, &cancellation, &ran);
    CHECK(ran);
    CheckPosesBitIdentical("patched standing snapshot after a live run",
                           evaluator.Evaluate(held), warmed);
}

// Freezing into no snapshot refuses and says so.
void
TestFreezeIntoNullSnapshotRefuses()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    std::string error;
    CHECK(!RigExecFreezeProgram(evaluator, nullptr, &error));
    CHECK(error.find("no snapshot") != std::string::npos);
}

// Independent reference input facts are copied into an enabled snapshot.
void
TestCpuReferenceSnapshotPreservesInputs()
{
    UsdStageRefPtr stage = MakeTinyRig();
    RigExecRigEvaluator evaluator(stage, SdfPath("/Asset/Rig"));
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    evaluator.cpuReference = true;
    frozen.reset();
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    CHECK(frozen && frozen->program->oraclePublications.has_value());
}

// A constraint consumes the explicit one-element field in a detached job.
void
TestPoseConstraintWeightFieldFreezes()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    auto builder = RigExecRigBuilder::Create(stage, SdfPath("/Asset/Rig"));
    auto control = builder.AddControl("Ctl");
    auto joint = builder.AddJoint("Jnt");
    auto weight = builder.AddStaticWeight("W", joint.GetPath(), {}, {}, 0.5f);
    auto chain = builder.NewMoverChain("Pose");
    auto aim = chain.AddAimConstraint("Aim", joint.GetPath());
    aim.SetSources({control.GetPath()});
    aim.SetWeightObject(weight.GetPath());
    RigExecRigEvaluator evaluator(stage, builder.GetRootPath());
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    std::vector<std::string> reasons;
    CHECK(evaluator.IsBakeable(&reasons));
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    if (!frozen)
        return;
    CHECK(frozen->program->weightFields.size() == 1);
    if (frozen->program->weightFields.size() == 1) {
        const auto &field = frozen->program->weightFields.front();
        CHECK(field.form ==
              RigExecBakedProgramImpl::WeightField::Form::EnvelopeConstraint);
        CHECK(field.ok && field.count == 1);
        CHECK(field.values == std::vector<float>{0.5f});
    }
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &inputs,
                                   &error));
    RigExecCancellationSource cancellation;
    bool ran = false;
    const auto pose = RunWarmingJob(&evaluator, builder.GetRootPath(), frozen,
                                    inputs, &cancellation, &ran);
    CHECK(ran);
    CheckPosesBitIdentical("constraint field frozen",
                           evaluator.Evaluate(UsdTimeCode(1)), pose);
}

// Optional raw-array keys are absent declarations, never an empty-path
// source. A foreign empty row must not dirty an unchanged constraint.
void
TestUnboundConstraintArrayKeysIgnoreEmptyRows()
{
    const auto stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    auto builder = RigExecRigBuilder::Create(stage, SdfPath("/Asset/Rig"));
    const auto control = builder.AddControl("Ctl");
    const auto joint = builder.AddJoint("Jnt");
    CHECK(stage->GetPrimAtPath(control.GetPath())
              .GetAttribute(TfToken("avars:tx"))
              .Set(5.0));
    auto chain = builder.NewMoverChain("Pose");
    auto mover = chain.AddPositionConstraint("Move", joint.GetPath());
    mover.SetSources({control.GetPath()});
    const SdfPath weights =
        mover.GetPath().AppendProperty(TfToken("inputs:sourceWeights"));
    CHECK(stage->GetPrimAtPath(mover.GetPath())
              .CreateAttribute(TfToken("inputs:sourceWeights"),
                               SdfValueTypeNames->FloatArray)
              .Set(VtFloatArray()));
    RigExecRigEvaluator evaluator(stage, builder.GetRootPath());
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    const auto baseline = evaluator.Evaluate(UsdTimeCode(1));
    CHECK(baseline.valid);
    if (!evaluator.GetBakedProgram())
        return;
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    CHECK(B.constraintArrays.size() == 1);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    CHECK(frozen->bindings->arrayKeys.size() == 4);
    if (frozen->bindings->arrayKeys.size() != 4)
        return;
    CHECK(frozen->bindings->arrayKeys[0] == weights);
    CHECK(frozen->bindings->arrayKeys[1].IsEmpty() &&
          frozen->bindings->arrayKeys[2].IsEmpty() &&
          frozen->bindings->arrayKeys[3].IsEmpty());
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {}, &inputs,
                                   &error));
    inputs.values.insert(inputs.values.begin(),
                         {SdfPath(), VtValue(VtFloatArray{7.0f, 9.0f}), true});
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace);
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
    context.varyingInputCount = inputs.values.size();
    const auto run = [&](const char *label, bool expectConstraint,
                         bool valid = true) {
        RigExecFrozenRunReport report;
        const auto pose = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        CHECK(report.ran && pose.valid == valid);
        const bool executed = std::any_of(
            report.region.begin(), report.region.end(),
            [&](const auto &entry) { return entry.kind == "Constraint"; });
        CHECK(executed == expectConstraint);
        if (!expectConstraint)
            CheckPosesBitIdentical(label, baseline, pose);
        return pose;
    };
    std::string before;
    CHECK(stage->GetRootLayer()->ExportToString(&before));
    run("unbound constraint arrays", false);
    run("unbound constraint arrays held", false);
    auto named = std::find_if(
        inputs.values.begin(), inputs.values.end(),
        [&](const auto &sample) { return sample.path == weights; });
    CHECK(named != inputs.values.end());
    if (named == inputs.values.end())
        return;
    named->hasValue = true;
    named->value = VtValue(VtFloatArray{1.0f, 1.0f});
    const auto malformed = run("declared malformed weights", true, false);
    CHECK(std::any_of(
        malformed.diagnostics.begin(), malformed.diagnostics.end(),
        [](const auto &line) {
            return line.find(
                       "inputs:sourceWeights has 2 entries for 1 sources") !=
                   std::string::npos;
        }));
    named->hasValue = false;
    named->value = VtValue();
    named->valueBlocked = true;
    const auto missing = run("declared blocked weights", true);
    CheckPosesBitIdentical("constraint weights neutral recovery", baseline,
                           missing);
    named->hasValue = true;
    named->value = VtValue(VtFloatArray());
    named->valueBlocked = false;
    const auto restored = run("declared empty weights", true);
    CheckPosesBitIdentical("constraint weights typed-empty recovery", baseline,
                           restored);
    run("constraint weights recovered held", false);
    std::string after;
    CHECK(stage->GetRootLayer()->ExportToString(&after));
    CHECK(before == after);
}

// The Stream 0 9-mesh rig (reports/frame-cache-measurements.md §1): the
// MakeMultiMeshRig construction -- 9 skinned meshes over two shared
// controls -- animated (time samples at 1..40, so consecutive frames
// genuinely re-evaluate instead of cone-skipping a static rig) with valid
// envelopes throughout, so the cost compared is the skin kernels'.
static constexpr size_t k9MeshCount = 9;
static constexpr size_t k9MeshPointCount =
    RigExecGeometryParallelThreshold + 37;

UsdStageRefPtr
MakeAnimated9MeshRig()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(SdfPath("/Asset/Rig"), TfToken("RigExecRoot"));
    const UsdPrim alongX = stage->DefinePrim(SdfPath("/Asset/Rig/AlongX"),
                                             TfToken("RigExecControl"));
    const UsdPrim alongY = stage->DefinePrim(SdfPath("/Asset/Rig/AlongY"),
                                             TfToken("RigExecControl"));
    UsdAttribute tx = alongX.GetAttribute(TfToken("avars:tx"));
    UsdAttribute ty = alongY.GetAttribute(TfToken("avars:ty"));
    for (int t = 1; t <= 40; ++t) {
        tx.Set(10.0 + 0.1 * double(t), UsdTimeCode(double(t)));
        ty.Set(20.0 - 0.05 * double(t), UsdTimeCode(double(t)));
    }
    stage->DefinePrim(SdfPath("/Asset/Rig/Movers"), TfToken("Scope"));

    VtIntArray indices(k9MeshPointCount * 2);
    for (size_t i = 0; i < k9MeshPointCount; ++i) {
        indices[i * 2] = 0;
        indices[i * 2 + 1] = 1;
    }
    for (size_t mesh = 0; mesh < k9MeshCount; ++mesh) {
        const SdfPath meshPath(TfStringPrintf("/Asset/Geom/Mesh_%zu", mesh));
        const UsdPrim prim = stage->DefinePrim(meshPath, TfToken("Mesh"));
        VtVec3fArray points(k9MeshPointCount);
        for (size_t i = 0; i < k9MeshPointCount; ++i) {
            points[i] =
                GfVec3f(float(i) * 0.5f + float(mesh), float(i) * -0.25f,
                        float(mesh) * 3.0f - float(i) * 0.125f);
        }
        prim.GetAttribute(TfToken("points")).Set(points);

        const UsdPrim skin = stage->DefinePrim(
            SdfPath(TfStringPrintf("/Asset/Rig/Movers/Skin_%zu", mesh)),
            TfToken("RigExecSkinMover"));
        skin.ApplyAPI(TfToken("RigExecMoverAPI"));
        skin.GetRelationship(TfToken("rigExec:moves"))
            .SetTargets({meshPath.AppendProperty(TfToken("points"))});
        skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f);
        skin.CreateRelationship(TfToken("rigExec:influences"))
            .SetTargets({alongX.GetPath(), alongY.GetPath()});
        skin.CreateAttribute(TfToken("rigExec:elementSize"),
                             SdfValueTypeNames->Int)
            .Set(2);
        skin.CreateAttribute(TfToken("rigExec:jointIndices"),
                             SdfValueTypeNames->IntArray)
            .Set(indices);
        VtFloatArray weights(k9MeshPointCount * 2);
        const float xWeight = 0.1f + 0.05f * float(mesh);
        const float yWeight = 0.9f - 0.05f * float(mesh);
        for (size_t i = 0; i < k9MeshPointCount; ++i) {
            weights[i * 2] = xWeight;
            weights[i * 2 + 1] = yWeight;
        }
        skin.CreateAttribute(TfToken("rigExec:jointWeights"),
                             SdfValueTypeNames->FloatArray)
            .Set(weights);
    }
    return stage;
}

// Every mesh's moved points are present and full: bit-identity over dropped
// or empty chains would pass while proving nothing.
static void
CheckAll9MeshesPublished(const char *what, const RigExecRigPose &pose)
{
    for (size_t mesh = 0; mesh < k9MeshCount; ++mesh) {
        const SdfPath target(
            TfStringPrintf("/Asset/Geom/Mesh_%zu.points", mesh));
        const auto found = ReadFrame(pose).movedProperties.find(target);
        CHECK(found != ReadFrame(pose).movedProperties.end());
        if (found == ReadFrame(pose).movedProperties.end()) {
            continue;
        }
        CHECK(found->second.IsHolding<VtVec3fArray>());
        if (found->second.IsHolding<VtVec3fArray>()) {
            CHECK(found->second.UncheckedGet<VtVec3fArray>().size() ==
                  k9MeshPointCount);
        }
    }
    if (ReadFrame(pose).movedProperties.size() < k9MeshCount) {
        std::printf("FAIL %s: %zu moved properties, want at least %zu\n", what,
                    ReadFrame(pose).movedProperties.size(), k9MeshCount);
        ++failures;
    }
}

// The 9mesh rig warms bit-identically: freeze after frame 2, warm the unrun
// frames 3 and 4 (plus frame 3 under a held drag), and diff each against
// live from the same history -- the biped bar, on the multi-chain rig.
void
Test9MeshWarmsBitIdentical()
{
    UsdStageRefPtr stage = MakeAnimated9MeshRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    // The rig bakes: a refusal here would make a freeze decline expected
    // and this test vacuous.
    std::vector<std::string> reasons;
    if (!evaluator.IsBakeable(&reasons)) {
        ++failures;
        std::printf("FAIL: the 9mesh rig is not bakeable\n");
        for (const std::string &reason : reasons) {
            std::printf("    %s\n", reason.c_str());
        }
        return;
    }
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("9mesh freeze refused: %s\n", error.c_str());
    }
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), noOverrides,
                                   &at3, &error));
    CHECK(!at3.HasChainResolvedInputs());
    std::printf("9mesh sampled inputs: %zu values\n", at3.values.size());
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckAll9MeshesPublished("warmed 9mesh frame 3", live3);
    CheckPosesBitIdentical("warmed 9mesh frame 3", live3, warmed3);

    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs at4;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(4.0), noOverrides,
                                   &at4, &error));
    CHECK(!at4.HasChainResolvedInputs());
    // Sensitivity: the animated controls move every frame, so frames 3 and
    // 4 must digest apart -- identical digests would compare one frame with
    // itself.
    CHECK(RigExecFrozenControlDigest(at3) != RigExecFrozenControlDigest(at4));
    const RigExecRigPose warmed4 =
        RunWarmingJob(&evaluator, rig, frozen, at4, &cancellation, nullptr);
    const RigExecRigPose live4 = evaluator.Evaluate(UsdTimeCode(4.0));
    CHECK(live4.valid);
    CheckAll9MeshesPublished("warmed 9mesh frame 4", live4);
    CheckPosesBitIdentical("warmed 9mesh frame 4", live4, warmed4);

    // A held drag: the override places across all nine chains, and the
    // warmed pose matches live under the same drag.
    RigExecValueOverride drag;
    drag.prim = SdfPath("/Asset/Rig/AlongX");
    drag.attribute = TfToken("avars:tx");
    drag.value = VtValue(3.25);
    evaluator.SetInteractiveOverrides({drag});
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs dragged3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {drag},
                                   &dragged3, &error));
    CHECK(!dragged3.HasChainResolvedInputs());
    const RigExecRigPose warmedDragged = RunWarmingJob(
        &evaluator, rig, frozen, dragged3, &cancellation, nullptr);
    const RigExecRigPose liveDragged = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(liveDragged.valid);
    CheckAll9MeshesPublished("warmed 9mesh frame 3 under a drag", liveDragged);
    CheckPosesBitIdentical("warmed 9mesh frame 3 under a drag", liveDragged,
                           warmedDragged);
    evaluator.SetInteractiveOverrides({});
}

// Bit-identity at sweep distance: freeze once after frame 2, warm a far
// frame from that freeze, and diff against live from the same history.
// Production sweeps to +-40, and the frozen run branches its cone-skip
// decisions from freeze-time history, so distance is the thing under test.
// Each probe frame gets a fresh evaluator so the live comparison always
// runs from the frozen history -- the existing tests' arrangement, which
// re-freezes for the same reason.
void
Check9MeshWarmsBitIdenticalAt(double frame)
{
    UsdStageRefPtr stage = MakeAnimated9MeshRig();
    const SdfPath rig("/Asset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    std::vector<std::string> reasons;
    if (!evaluator.IsBakeable(&reasons)) {
        ++failures;
        std::printf("FAIL: the 9mesh rig is not bakeable\n");
        return;
    }
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    RigExecFrameInputs probed;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), noOverrides,
                                   &probed, &error));
    CHECK(!probed.HasChainResolvedInputs());
    const RigExecRigPose warmed =
        RunWarmingJob(&evaluator, rig, frozen, probed, &cancellation, nullptr);
    const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
    CHECK(live.valid);
    const std::string what = "warmed 9mesh frame " + std::to_string(int(frame));
    CheckAll9MeshesPublished(what.c_str(), live);
    CheckPosesBitIdentical(what.c_str(), live, warmed);
}

void
Test9MeshWarmsBitIdenticalAtSweepDistance()
{
    Check9MeshWarmsBitIdenticalAt(39.0);
    Check9MeshWarmsBitIdenticalAt(40.0);
}

// The biped at sweep distance: freeze after frame 2, warm 32 frames past
// the authored range's end, as a production sweep from a late playhead
// would -- and diff against live from the same history.
void
TestBipedWarmsBitIdenticalAtSweepDistance(
    const std::string &examplesDir,
    const std::string &stageFile = "Biped_anim.usda")
{
    if (RigExecSampledOut("biped/" + stageFile,
                          "TestBipedWarmsBitIdenticalAtSweepDistance")) {
        return;
    }
    const std::string stagePath = examplesDir + "/biped/" + stageFile;
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    CHECK(frozen != nullptr);
    if (!frozen) {
        return;
    }
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;

    const double sweepFrame = stage->GetEndTimeCode() + 32.0;
    RigExecFrameInputs atSweep;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(sweepFrame),
                                   noOverrides, &atSweep, &error));
    CHECK(!atSweep.HasChainResolvedInputs());
    const RigExecRigPose warmedSweep =
        RunWarmingJob(&evaluator, rig, frozen, atSweep, &cancellation, nullptr);
    const RigExecRigPose liveSweep =
        evaluator.Evaluate(UsdTimeCode(sweepFrame));
    CHECK(liveSweep.valid);
    const std::string what =
        "warmed " + stageFile + " frame " + std::to_string(int(sweepFrame));
    CheckPosesBitIdentical(what.c_str(), liveSweep, warmedSweep);
}

// The stack at sweep distance: one frame past the end of its range,
// warmed against live from the same history.
void
TestStackAnimWarmsBitIdenticalAtSweepDistance(const std::string &examplesDir)
{
    TestBipedWarmsBitIdenticalAtSweepDistance(examplesDir,
                                              "Biped_stack_anim.usda");
}

// Surface projectors whose providers are constrained controls
// (tests/fixtures/projector_spaces.usda). The projector frames are built
// from base and final of rigExec:space, rigExec:sources and
// rigExec:sourceSpace, so the baked program must publish both matrices for
// them although nothing else reads them. The bake must run at every frame,
// live baked and a warming job must match the independent scalar reference exactly, and both
// primvars must move. Both primvars must also differ from a walk with the
// constraints disabled, so a final matrix replaced by its base cannot match.
void
TestProjectorSpacesMatchDynamic(const std::string &examplesDir)
{
    const std::string stagePath =
        examplesDir + "/../tests/fixtures/projector_spaces.usda";
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath rig("/ProjectorAsset/Rig");
    const SdfPath targets[2] = {
        SdfPath("/ProjectorAsset/Geom/Ball.primvars:inSpace"),
        SdfPath("/ProjectorAsset/Geom/Ball.primvars:fromSource")};
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;

    // The same rig with every provider's final equal to its base.
    UsdStageRefPtr unconstrainedStage = UsdStage::Open(stagePath);
    CHECK(unconstrainedStage);
    if (!unconstrainedStage) {
        return;
    }
    unconstrainedStage->SetEditTarget(unconstrainedStage->GetSessionLayer());
    for (const char *name :
         {"SpaceToDriver", "SourceToDriver", "SourceSpaceToDriver"}) {
        const UsdPrim constraint = unconstrainedStage->GetPrimAtPath(
            rig.AppendChild(TfToken("Constraints")).AppendChild(TfToken(name)));
        CHECK(constraint);
        if (!constraint) {
            return;
        }
        CHECK(constraint.GetAttribute(TfToken("inputs:enabled")).Set(false));
    }
    RigExecRigEvaluator unconstrained(unconstrainedStage, rig);
    CHECK(unconstrained.Compile(&errors));
    unconstrained.cpuReference = true;

    GfMatrix4d previous[2];
    // Live baked against the walk; true when the bake ran rather than
    // falling back to the walk it is compared with.
    const auto checkLive = [&](double frame, const RigExecRigPose &warmed) {
        const size_t before = evaluator.GetBakedGenerationCount();
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        const bool ran = evaluator.GetBakedGenerationCount() == before + 1;
        if (!ran) {
            std::printf("FAIL projector spaces frame %g: the bake did not "
                        "run\n",
                        frame);
        }
        CHECK(ran);
        const RigExecRigPose dynamic = walk.Evaluate(UsdTimeCode(frame));
        CHECK(dynamic.valid);
        CheckPosesBitIdentical(
            TfStringPrintf("projector spaces baked frame %g", frame).c_str(),
            dynamic, live);
        if (warmed.valid) {
            CheckPosesBitIdentical(
                TfStringPrintf("projector spaces warmed frame %g", frame)
                    .c_str(),
                dynamic, warmed);
        }
        const RigExecRigPose baseOnly =
            unconstrained.Evaluate(UsdTimeCode(frame));
        CHECK(baseOnly.valid);
        for (int k = 0; k < 2; ++k) {
            const auto found =
                ReadFrame(dynamic).movedProperties.find(targets[k]);
            const auto foundBase =
                ReadFrame(baseOnly).movedProperties.find(targets[k]);
            if (found == ReadFrame(dynamic).movedProperties.end() ||
                !found->second.IsHolding<GfMatrix4d>() ||
                foundBase == ReadFrame(baseOnly).movedProperties.end() ||
                !foundBase->second.IsHolding<GfMatrix4d>()) {
                CHECK(false);
                continue;
            }
            const GfMatrix4d matrix = found->second.UncheckedGet<GfMatrix4d>();
            if (frame > 1.0) {
                CHECK(matrix != previous[k]);
            }
            previous[k] = matrix;
            const bool revised =
                matrix != foundBase->second.UncheckedGet<GfMatrix4d>();
            if (!revised) {
                std::printf("FAIL projector spaces frame %g: %s ignores its "
                            "providers' final matrices\n",
                            frame, targets[k].GetText());
            }
            CHECK(revised);
        }
    };
    checkLive(1.0, RigExecRigPose());
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    std::string error;
    for (double frame : {4.0, 7.0, 10.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL projector spaces freeze refused: %s\n",
                        error.c_str());
            CHECK(false);
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        checkLive(frame, warmed);
    }
}

// A projector ray that misses publishes rigExec:shaderOffset, live and in a
// warming job alike (tests/fixtures/computed_path_reads.usda).
void
TestProjectorMissPublishesOffset(const std::string &examplesDir)
{
    UsdStageRefPtr stage = UsdStage::Open(
        examplesDir + "/../tests/fixtures/computed_path_reads.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    const SdfPath projector("/PathReadAsset/Rig/Movers/Projector");
    const SdfPath target("/PathReadAsset/Geom/Ball.primvars:ballProjector");
    stage->SetEditTarget(stage->GetSessionLayer());
    CHECK(stage->GetPrimAtPath(projector)
              .GetAttribute(TfToken("rigExec:rayOrigin"))
              .Set(GfVec3d(40.0, 40.0, 0.0)));
    const SdfPath rig("/PathReadAsset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    const auto publishesOffset = [&](const char *what,
                                     const RigExecRigPose &pose, double frame) {
        GfMatrix4d offset;
        CHECK(stage->GetPrimAtPath(projector)
                  .GetAttribute(TfToken("rigExec:shaderOffset"))
                  .Get(&offset, UsdTimeCode(frame)));
        const auto found = ReadFrame(pose).movedProperties.find(target);
        const bool same = found != ReadFrame(pose).movedProperties.end() &&
                          found->second.IsHolding<GfMatrix4d>() &&
                          std::memcmp(&found->second.UncheckedGet<GfMatrix4d>(),
                                      &offset, sizeof(offset)) == 0;
        if (!same) {
            std::printf("FAIL projector miss %s frame %g: %s is not "
                        "rigExec:shaderOffset\n",
                        what, frame, target.GetText());
        }
        CHECK(same);
    };
    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    std::string error;
    for (double frame : {1.0, 4.0}) {
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        publishesOffset("live", live, frame);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL projector miss freeze refused: %s\n",
                        error.c_str());
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        publishesOffset("warmed", warmed, frame);
        CheckPosesBitIdentical(
            TfStringPrintf("projector miss warmed frame %g", frame).c_str(),
            live, warmed);
    }
}

// tests/fixtures/frame_record_fallbacks.usda, frozen: AtPrim read phases on
// rigExec:transform resolve through the worker's own FrameMatrix records. A
// warming job at frames 4 (C2 disabled, so its record is X as C1 left it)
// and 8 matches live baked and the independent scalar reference bit for bit, and the frozen
// program carries the live one's records.
void
TestFrameRecordFallbacksFreeze(const std::string &examplesDir)
{
    const char *label = "frame record fallbacks";
    const std::string stagePath =
        examplesDir + "/../tests/fixtures/frame_record_fallbacks.usda";
    const SdfPath rig("/RecordAsset/Rig");
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    std::vector<std::string> errors;
    std::string error;
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(walk.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    for (const double frame : {4.0, 8.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", label, error.c_str());
            ++failures;
            return;
        }
        CHECK(frozen->program->frameRecords.size() == 3);
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        const size_t before = evaluator.GetBakedGenerationCount();
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(evaluator.GetBakedGenerationCount() == before + 1);
        const RigExecRigPose dynamic = walk.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid && dynamic.valid);
        const std::string where = TfStringPrintf("%s frame %g", label, frame);
        CheckPosesBitIdentical((where + " warmed").c_str(), dynamic, warmed);
        CheckPosesBitIdentical((where + " baked").c_str(), dynamic, live);
    }
}

// tests/fixtures/solver_checkpoint.usda, frozen: AtPrim read phases that name
// solver checkpoints resolve through the worker's own FrameMatrix records,
// LegBlend's skipped one included. Warming jobs at frames 5 and 9 match live
// baked and the independent scalar reference bit for bit, and the frozen program carries the
// live one's three records.
void
TestSolverCheckpointFreezes(const std::string &examplesDir)
{
    const char *label = "solver checkpoint";
    const std::string stagePath =
        examplesDir + "/../tests/fixtures/solver_checkpoint.usda";
    const SdfPath rig("/CheckpointAsset/Rig");
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    std::vector<std::string> errors;
    std::string error;
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(walk.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    for (const double frame : {5.0, 9.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", label, error.c_str());
            ++failures;
            return;
        }
        CHECK(frozen->program->frameRecords.size() == 3);
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        const size_t before = evaluator.GetBakedGenerationCount();
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(evaluator.GetBakedGenerationCount() == before + 1);
        const RigExecRigPose dynamic = walk.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid && dynamic.valid);
        const std::string where = TfStringPrintf("%s frame %g", label, frame);
        CheckPosesBitIdentical((where + " warmed").c_str(), dynamic, warmed);
        CheckPosesBitIdentical((where + " baked").c_str(), dynamic, live);
    }
}

// tests/fixtures/preceding_own_chain.usda, frozen: Echo reads its own
// chain at `preceding`, bound to the version entering it (2, after Lift and
// Settle) in the frozen program as in the live one. Warming jobs at frames 5
// and 9 match live baked and the independent scalar reference bit for bit. So does a
// actual graph cone that runs Echo and the box's status sweep but not Settle's
// fuse: frozen with LiftCtl raised, it re-runs Echo for a drag on Echo's
// own weight, reading the version Settle left in the snapshot.
void
TestPrecedingOwnChainFreezes(const std::string &examplesDir)
{
    const char *label = "preceding own chain";
    const std::string stagePath =
        examplesDir + "/../tests/fixtures/preceding_own_chain.usda";
    const SdfPath rig("/PrecedingAsset/Rig");
    const SdfPath box("/PrecedingAsset/Geom/Box.points");
    const SdfPath echo("/PrecedingAsset/Rig/Movers/Echo");
    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    std::vector<std::string> errors;
    std::string error;
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(walk.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    for (const double frame : {5.0, 9.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", label, error.c_str());
            ++failures;
            return;
        }
        int bound = 0;
        for (size_t c = 0; c < frozen->program->chains.size(); ++c) {
            const auto &chain = frozen->program->chains[c];
            if (chain.target != box) {
                continue;
            }
            for (const auto &revision : chain.revisions) {
                if (revision.moverPath != echo) {
                    continue;
                }
                for (const RigExecBakedPointsBinding &binding :
                     revision.pointBindings) {
                    CHECK(binding.input == box);
                    CHECK(binding.candidates.size() == 1);
                    if (binding.candidates.size() == 1) {
                        CHECK(binding.candidates[0].chain == int(c));
                        CHECK(binding.candidates[0].version == 2);
                    }
                    ++bound;
                }
            }
        }
        CHECK(bound == 1);
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        const size_t before = evaluator.GetBakedGenerationCount();
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(evaluator.GetBakedGenerationCount() == before + 1);
        const RigExecRigPose dynamic = walk.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid && dynamic.valid);
        const std::string where = TfStringPrintf("%s frame %g", label, frame);
        CheckPosesBitIdentical((where + " warmed").c_str(), dynamic, warmed);
        CheckPosesBitIdentical((where + " baked").c_str(), dynamic, live);
    }

    // The box's points, compared by their bits.
    const auto sameBox = [&](const char *what, const RigExecRigPose &expected,
                             const RigExecRigPose &got) {
        const auto e = ReadFrame(expected).movedProperties.find(box);
        const auto g = ReadFrame(got).movedProperties.find(box);
        const bool same =
            got.valid && e != ReadFrame(expected).movedProperties.end() &&
            g != ReadFrame(got).movedProperties.end() &&
            e->second.IsHolding<VtVec3fArray>() &&
            g->second.IsHolding<VtVec3fArray>() &&
            e->second.UncheckedGet<VtVec3fArray>().size() ==
                g->second.UncheckedGet<VtVec3fArray>().size() &&
            std::memcmp(e->second.UncheckedGet<VtVec3fArray>().cdata(),
                        g->second.UncheckedGet<VtVec3fArray>().cdata(),
                        e->second.UncheckedGet<VtVec3fArray>().size() *
                            sizeof(GfVec3f)) == 0;
        if (!same) {
            std::printf("FAIL %s: %s publishes another box than live\n", label,
                        what);
            ++failures;
        }
    };
    // Raise the declared LiftCtl source in the session layer. The normal
    // persistent workspace derives its affected operations from value edges.
    const SdfPath settle("/PrecedingAsset/Rig/Movers/Settle");
    UsdStageRefPtr raised = UsdStage::Open(stagePath);
    CHECK(raised);
    if (!raised) {
        return;
    }
    raised->SetEditTarget(raised->GetSessionLayer());
    CHECK(raised
              ->GetAttributeAtPath(
                  SdfPath("/PrecedingAsset/Rig/Controls/LiftCtl.avars:ty"))
              .Set(0.75));
    RigExecRigEvaluator coned(raised, rig);
    CHECK(coned.Compile(&errors));
    RigExecRigEvaluator coneWalk(raised, rig);
    CHECK(coneWalk.Compile(&errors));
    coneWalk.cpuReference = true;
    RigExecValueOverride weight;
    weight.prim = echo;
    weight.attribute = TfToken("inputs:defaultWeight");
    weight.value = VtValue(0.5f);
    const UsdTimeCode at9(9.0);
    const RigExecRigPose lifted = coned.Evaluate(at9);
    CheckPosesBitIdentical("preceding own chain lifted baked",
                           coneWalk.Evaluate(at9), lifted);
    if (!coned.GetBakedProgram()) {
        std::printf("FAIL %s: the raised rig does not bake\n", label);
        ++failures;
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(*coned.GetBakedProgram());
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(coned, &frozen, &error));
    RigExecFrameInputs liftedInputs, weightedInputs;
    CHECK(RigExecSampleFrameInputs(coned, at9, noOverrides, &liftedInputs,
                                   &error));
    CHECK(RigExecSampleFrameInputs(coned, at9, {weight}, &weightedInputs,
                                   &error));
    CHECK(!liftedInputs.HasChainResolvedInputs());
    CHECK(!weightedInputs.HasChainResolvedInputs());
    if (!frozen) {
        std::printf("FAIL %s: no snapshot (%s)\n", label, error.c_str());
        ++failures;
        return;
    }
    RigExecFrozenEvalContext context;
    context.compiledRigSignature = coned.GetCompiledRigSignature();
    context.slotCount = coned.GetBakedProgram()->GetProviderCount();
    context.varyingInputCount = liftedInputs.values.size();
    context.frozen = frozen.get();
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    context.workspace = workspace.get();
    RigExecFrozenRunReport liftedReport;
    const auto full = RigExecEvaluateFrozen(
        context, liftedInputs, RigExecMakeProductionStepRunner(),
        RigExecCancellationToken(), &liftedReport);
    CHECK(liftedReport.ran && full.valid);
    sameBox("a held common-graph job under the lift", lifted, full);
    coned.SetInteractiveOverrides({weight});
    coneWalk.SetInteractiveOverrides({weight});
    const RigExecRigPose weighted = coned.Evaluate(at9);
    CheckPosesBitIdentical("preceding own chain weighted baked",
                           coneWalk.Evaluate(at9), weighted);
    context.varyingInputCount = weightedInputs.values.size();
    RigExecFrozenRunReport weightedReport;
    const auto cone = RigExecEvaluateFrozen(
        context, weightedInputs, RigExecMakeProductionStepRunner(),
        RigExecCancellationToken(), &weightedReport);
    CHECK(weightedReport.ran && cone.valid);
    bool echoRan = false;
    for (const auto &entry : weightedReport.region) {
        echoRan =
            echoRan || entry.label.find(echo.GetString()) != std::string::npos;
        CHECK(entry.label.find(settle.GetString()) == std::string::npos);
    }
    CHECK(echoRan);
    sameBox(
        "the exact common graph cone over Echo", weighted,
        cone); // The weight moved the box, so the cone ran Echo rather than keeping
    CHECK(ReadFrame(weighted).movedProperties.count(box) &&
          ReadFrame(lifted).movedProperties.count(box) &&
          ReadFrame(weighted).movedProperties.at(box) !=
              ReadFrame(lifted).movedProperties.at(box));
}

// Consumer-owned current-phase fields and Base/Final placement producers
// survive frozen source detachment. Both authored phase variants retain exact
// live/frozen poses and independent scalar-reference checks.
void
TestVolumePlacementsFixtureFreezes(const std::string &examplesDir)
{
    const char *label = "volume placements";
    const std::string stagePath =
        examplesDir + "/../tests/fixtures/volume_placements.usda";
    const SdfPath rig("/PlacementAsset/Rig");
    const SdfPath sphereA("/PlacementAsset/Rig/Joints/A/SphereA");
    const SdfPath sphereB("/PlacementAsset/Rig/Joints/B/SphereB");
    std::vector<std::string> errors;
    std::string error;
    {
        UsdStageRefPtr stage = UsdStage::Open(stagePath);
        CHECK(stage);
        if (!stage) {
            return;
        }
        RigExecRigEvaluator evaluator(stage, rig);
        CHECK(evaluator.Compile(&errors));
        CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
        CHECK(evaluator.GetBakedGenerationCount() == 1);
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        CHECK(frozen != nullptr);
        CHECK(frozen && !frozen->program->weightFields.empty());
        if (frozen) {
            RigExecFrameInputs inputs;
            CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(1), {},
                                           &inputs, &error));
            RigExecCancellationSource cancellation;
            bool ran = false;
            const auto pose = RunWarmingJob(&evaluator, rig, frozen, inputs,
                                            &cancellation, &ran);
            CHECK(ran);
            CheckPosesBitIdentical("current-phase field frozen",
                                   evaluator.Evaluate(UsdTimeCode(1)), pose);
        }
    }

    UsdStageRefPtr stage = UsdStage::Open(stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    stage->SetEditTarget(stage->GetSessionLayer());
    const UsdPrim sphere = stage->GetPrimAtPath(sphereA);
    CHECK(sphere);
    if (!sphere) {
        return;
    }
    CHECK(sphere.GetRelationship(TfToken("rigExec:weightTarget"))
              .SetMetadata(TfToken("rigExecReadPhase"), std::string("base")));
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    RigExecRigEvaluator walk(stage, rig);
    CHECK(walk.Compile(&errors));
    walk.cpuReference = true;
    // Both from frame 1, so their work counters compare at 5 and 10.
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(walk.Evaluate(UsdTimeCode(1.0)).valid);

    RigExecCancellationSource cancellation;
    std::vector<RigExecValueOverride> noOverrides;
    for (const double frame : {5.0, 10.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", label, error.c_str());
            ++failures;
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame),
                                       noOverrides, &inputs, &error));
        bool ran = false;
        const RigExecRigPose warmed =
            RunWarmingJob(&evaluator, rig, frozen, inputs, &cancellation, &ran);
        CHECK(ran);
        const size_t before = evaluator.GetBakedGenerationCount();
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(evaluator.GetBakedGenerationCount() == before + 1);
        const RigExecRigPose dynamic = walk.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid && dynamic.valid);
        const std::string where = TfStringPrintf("%s frame %g", label, frame);
        CheckPosesBitIdentical((where + " warmed").c_str(), live, warmed);
        CheckPosesBitIdentical((where + " baked").c_str(), dynamic, live);
        CHECK(ReadFrame(warmed).weightFrames.size() == 2);
        CHECK(ReadFrame(warmed).weightFrames.count(sphereA) == 1);
        CHECK(ReadFrame(warmed).weightFrames.count(sphereB) == 1);
    }
    for (const double frame : {3.0, 7.0}) {
        const std::string where =
            TfStringPrintf("%s, base phase, frame %g", label, frame);
        CheckFrozenWeightFramesMatchLive(&evaluator, rig, UsdTimeCode(frame),
                                         where.c_str());
        // Not vacuous: SphereB publishes its final placement, which is not
        // the placement of its base frame.
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        const RigExecBakedProgramImpl &B =
            rigExec::RigExecBakedProgramAccess::StepGraph(
                *evaluator.GetBakedProgram());
        const auto slot = B.index.find(sphereB);
        const auto published = ReadFrame(live).weightFrames.find(sphereB);
        CHECK(slot != B.index.end() &&
              published != ReadFrame(live).weightFrames.end());
        if (slot == B.index.end() ||
            published == ReadFrame(live).weightFrames.end() ||
            size_t(slot->second) >= B.baseLast.size()) {
            continue;
        }
        const GfMatrix4d basePlacement = RigExecVolumePlacement(
            RigExecToGf(B.base[size_t(B.baseLast[size_t(slot->second)])]));
        CHECK(published->second != basePlacement);
    }
}

// The frozen VolumePlacement op step places through the shared kernel
// (RigExecVolumePlacement): a final frame flagged valid and non-degenerate
// but holding a NaN or infinite point stops the frame with the op's error,
// frozen and live alike, and places nothing. The steps run on clones
// of 11_VolumeWeights' program whose fin entry for one volume is poisoned
// directly, so the step reads exactly a frame flagged valid and
// non-degenerate yet non-finite, independent of what upstream compose and
// commit steps would make of a non-finite authored value.
void
TestFrozenVolumePlacementUsesTheSharedGate(const std::string &examplesDir)
{
    const char *label = "frozen volume placement gate";
    UsdStageRefPtr stage =
        UsdStage::Open(examplesDir + "/11_VolumeWeights.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1001.0)).valid);
    const UsdTimeCode time(1012.0);
    const RigExecRigPose live = evaluator.Evaluate(time);
    CHECK(live.valid);
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());

    // The first published volume and its VolumePlacements step.
    size_t slot = B.placedVolumes.size();
    for (size_t i = 0; i < B.placedVolumes.size(); ++i) {
        if (B.placedVolumes[i]) {
            slot = i;
            break;
        }
    }
    size_t stepIndex = B.steps.size();
    for (size_t k = 0; k < B.steps.size(); ++k) {
        const RigExecBakedStepIdentity id =
            RigExecBakedIdentityOf(B, B.steps[k]);
        if (id.kind == RigExecBakedOpOriginKind::VolumePlacements &&
            id.object == int(slot) && id.part == 1) {
            stepIndex = k;
        }
    }
    CHECK(slot < B.placedVolumes.size() && stepIndex < B.steps.size() &&
          slot < B.finLast.size());
    if (slot >= B.placedVolumes.size() || stepIndex >= B.steps.size() ||
        slot >= B.finLast.size()) {
        return;
    }
    const SdfPath volume = B.paths[slot];
    const size_t finIndex = size_t(B.finLast[slot]);
    CHECK((B.steps[stepIndex].reads ==
           std::vector<RigExecBakedSlotRange>{
               RigExecBakedOne(RigExecBakedSlotDomain::PoseFin, int(finIndex)),
               RigExecBakedOne(
                   RigExecBakedSlotDomain::RequiredStageFramesAdmission, 0)}));
    CHECK(B.steps[stepIndex].writes ==
          std::vector<RigExecBakedSlotRange>{RigExecBakedOne(
              RigExecBakedSlotDomain::WeightFrames, int(slot))});
    const auto published = ReadFrame(live).weightFrames.find(volume);
    CHECK(published != ReadFrame(live).weightFrames.end() &&
          published->second != GfMatrix4d(1.0));

    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    RigExecFrameInputs inputs;
    CHECK(RigExecSampleFrameInputs(evaluator, time, {}, &inputs, &error));
    if (!frozen) {
        std::printf("FAIL %s: freeze refused: %s\n", label, error.c_str());
        ++failures;
        return;
    }

    // One coordinate made non-finite, once as a NaN and once as +inf, so
    // both halves of the finite check are exercised.
    struct Poison {
        double value;
        const char *what;
    };
    const Poison poisons[] = {
        {std::numeric_limits<double>::quiet_NaN(), "a NaN final frame"},
        {std::numeric_limits<double>::infinity(), "an infinite final frame"},
    };
    for (const Poison &poison : poisons) {
        // The frozen worker, as a job clones it, with the poisoned final
        // frame.
        auto worker = std::make_unique<frozenDetail::_FrozenWorker>();
        frozenDetail::_CloneImpl(*frozen->program, &worker->B);
        CHECK(finIndex < worker->B.fin.size() &&
              stepIndex < worker->B.steps.size());
        if (finIndex >= worker->B.fin.size() ||
            stepIndex >= worker->B.steps.size()) {
            return;
        }
        RrPointFrame poisoned = worker->B.fin[finIndex];
        poisoned.points[1][0] = poison.value;
        // The flags pass a validity-only gate, which would place at a
        // non-finite matrix.
        CHECK(poisoned.IsValid() && !poisoned.IsDegenerate());
        worker->B.stage = UsdStageRefPtr();
        // A non-finite landmark of a valid frame stops the frame with the
        // op's error, frozen and live alike, and places nothing.
        const auto fails = [&](RigExecBakedProgramImpl &copy,
                               const RigExecBakedProgramImpl &source) {
            std::string why;
            CHECK(RigExecBakedCloneOpState(source, &copy, &why));
            copy.fin[finIndex] = poisoned;
            const RrMat4r before = copy.volumePlacement[slot];
            RigExecBakedStep &step = copy.steps[stepIndex];
            RigExecBakedRunOpStep(&copy, &step);
            const bool failed =
                step.failed && step.diagnostics.size() == 1 &&
                step.diagnostics[0].find(
                    "VolumePlacement: a landmark of the volume's frame is "
                    "not finite") != std::string::npos;
            if (!failed)
                std::printf("FAIL %s: %s did not stop the frame: %s\n", label,
                            poison.what,
                            step.diagnostics.empty()
                                ? "(no diagnostic)"
                                : step.diagnostics[0].c_str());
            return failed && copy.volumePlacement[slot] == before;
        };
        CHECK(fails(worker->B, *frozen->program));
        auto liveCopy = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(B, liveCopy.get());
        CHECK(fails(*liveCopy, B));
    }
}

// A rig whose provider ladder recomposes, for the frozen ladder cases below:
// the stage, a session-layer edit authored before Compile, the frames its
// rests move over, and a ladder channel to drag at the last of them.
struct _RecomposingLadderCase {
    const char *label = "";
    std::string stagePath;
    SdfPath rig;
    std::function<void(const UsdStageRefPtr &)> edit;
    std::vector<double> frames;
    SdfPath dragPrim;
    TfToken dragAttribute;
    double dragValues[2] = {0.0, 0.0};
    std::vector<SdfPath> varyingSources;
    // Whether the authored rest sources move the watched provider over time.
    bool varying = true;
    // A joint whose final frame the moved rest moves.
    SdfPath watched;
};

// A frozen job over a ladder that recomposes equals live, bit for bit: at
// each frame, frozen from the live run before it (so the job's ladder leaves
// differ from the clone's and its rest and ladder ops re-run), then under
// two values of a drag on a ladder channel at a held frame, and after its
// release. Each job is accepted, not declined.
void
CheckRecomposingLadderFreezes(const _RecomposingLadderCase &c)
{
    UsdStageRefPtr stage = UsdStage::Open(c.stagePath);
    CHECK(stage);
    if (!stage) {
        return;
    }
    if (c.edit) {
        stage->SetEditTarget(UsdEditTarget(stage->GetSessionLayer()));
        c.edit(stage);
    }
    std::vector<std::string> errors;
    std::string error;
    RigExecRigEvaluator evaluator(stage, c.rig);
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.IsBakeable());
    CHECK(evaluator.Evaluate(UsdTimeCode(c.frames.front())).valid);
    CHECK(evaluator.GetBakedProgram() != nullptr);
    if (!evaluator.GetBakedProgram()) {
        return;
    }
    const RigExecBakedProgramImpl &B =
        rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
    CHECK(c.varying == !c.varyingSources.empty());
    for (const auto &path : c.varyingSources) {
        const auto attribute = stage->GetAttributeAtPath(path);
        CHECK(attribute);
        if (!attribute)
            continue;
        CHECK(attribute.ValueMightBeTimeVarying());
        VtValue first, last;
        CHECK(attribute.Get(&first, UsdTimeCode(c.frames.front())));
        CHECK(attribute.Get(&last, UsdTimeCode(c.frames.back())));
        CHECK(!RigExecBakedHeadValueSame(first, last));
    }
    const auto target = B.index.find(c.dragPrim);
    CHECK(target != B.index.end());
    if (target == B.index.end())
        return;
    const uint32_t slot = uint32_t(target->second);
    const auto contains = [](const auto &ranges, RigExecBakedSlotDomain domain,
                             uint32_t value) {
        return std::any_of(ranges.begin(), ranges.end(),
                           [&](const auto &range) {
                               return range.domain == domain &&
                                      range.begin <= value && value < range.end;
                           });
    };
    const auto producer = [&](RigExecBakedOpOriginKind kind,
                              RigExecBakedSlotDomain domain) {
        size_t found = B.steps.size();
        for (size_t i = 0; i < B.steps.size(); ++i) {
            if (RigExecBakedIdentityOf(B, B.steps[i]).kind != kind ||
                !contains(B.steps[i].writes, domain, slot))
                continue;
            CHECK(found == B.steps.size());
            found = i;
        }
        CHECK(found < B.steps.size());
        return found;
    };
    const size_t rest = producer(RigExecBakedOpOriginKind::RestCompose,
                                 RigExecBakedSlotDomain::Rest);
    const size_t ladder = producer(RigExecBakedOpOriginKind::LadderCompose,
                                   RigExecBakedSlotDomain::Ladder);
    if (rest >= B.steps.size() || ladder >= B.steps.size())
        return;
    CHECK(contains(B.steps[ladder].reads, RigExecBakedSlotDomain::Rest, slot));
    const auto &channels = B.ladders[size_t(slot)];
    if (channels.spaceValues[0] >= 0)
        CHECK(contains(B.steps[rest].reads, RigExecBakedSlotDomain::SpaceValue,
                       uint32_t(channels.spaceValues[0])));
    for (const auto &input : channels.restAvars) {
        if (input.leaf < 0)
            continue;
        const uint32_t leaf = B.leaves.Of<double>().id[size_t(input.leaf)];
        CHECK(std::find(B.steps[rest].bindingLeaves.begin(),
                        B.steps[rest].bindingLeaves.end(),
                        leaf) != B.steps[rest].bindingLeaves.end());
    }
    const auto canonical = [&](size_t step) {
        size_t found = B.opGraph->ops.size();
        for (size_t i = 0; i < B.opGraph->ops.size(); ++i)
            if (B.opGraph->ops[i].originalIndex == step) {
                CHECK(found == B.opGraph->ops.size());
                found = i;
            }
        CHECK(found < B.opGraph->ops.size());
        return found;
    };
    const size_t restOp = canonical(rest), ladderOp = canonical(ladder);
    if (restOp >= B.opGraph->ops.size() || ladderOp >= B.opGraph->ops.size())
        return;
    CHECK(RigExecCanFreezeProgram(evaluator, &error));

    RigExecCancellationSource cancellation;
    const auto warm = [&](const std::string &where, double frame,
                          const std::vector<RigExecValueOverride> &overrides)
        -> RigExecRigPose {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("FAIL %s: freeze refused: %s\n", where.c_str(),
                        error.c_str());
            ++failures;
            return RigExecRigPose();
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), overrides,
                                       &inputs, &error));
        const RigExecRigPose warmed = RunWarmingJob(
            &evaluator, c.rig, frozen, inputs, &cancellation, nullptr);
        CheckJobAccepted(where.c_str(), inputs, warmed);
        evaluator.SetInteractiveOverrides(overrides);
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        CheckPosesBitIdentical((where + " warmed").c_str(), live, warmed);
        if (!overrides.empty())
            CHECK(B.opExecution.ran[restOp]);
        const auto held = evaluator.Evaluate(UsdTimeCode(frame));
        CheckPosesBitIdentical((where + " held").c_str(), live, held);
        CHECK(!B.opExecution.ran[restOp]);
        CHECK(!B.opExecution.ran[ladderOp]);
        return warmed;
    };
    const auto watchedFrame = [&c](const RigExecRigPose &pose) {
        const auto found = ReadFrame(pose).jointFramesFinal.find(c.watched);
        CHECK(found != ReadFrame(pose).jointFramesFinal.end());
        return found == ReadFrame(pose).jointFramesFinal.end()
                   ? RigExecPointFrame()
                   : found->second;
    };
    const auto watchedMatrix = [&c](const RigExecRigPose &pose) {
        const auto found = ReadFrame(pose).jointMatricesFinal.find(c.watched);
        CHECK(found != ReadFrame(pose).jointMatricesFinal.end());
        return found == ReadFrame(pose).jointMatricesFinal.end()
                   ? GfMatrix4d(1.0)
                   : found->second;
    };
    const auto moved = [&](const std::string &what, const RigExecRigPose &a,
                           const RigExecRigPose &b) {
        const RigExecPointFrame x = watchedFrame(a), y = watchedFrame(b);
        if (x.flags == y.flags && x.points == y.points &&
            watchedMatrix(a) == watchedMatrix(b)) {
            std::printf("FAIL %s %s: %s did not move\n", c.label, what.c_str(),
                        c.watched.GetText());
            ++failures;
        }
    };

    // Forward over the frames, then back to the first.
    std::vector<double> frames = c.frames;
    frames.push_back(c.frames.front());
    std::vector<RigExecRigPose> warmed;
    for (const double frame : frames) {
        warmed.push_back(
            warm(TfStringPrintf("%s frame %g", c.label, frame), frame, {}));
    }
    if (c.varying) {
        moved("over the frames", warmed.front(), warmed[warmed.size() - 2]);
    }

    // A drag on a ladder channel at the held last frame, moved, released.
    const double held = c.frames.back();
    const auto drag = [&c](double value) {
        return std::vector<RigExecValueOverride>{RigExecValueOverride{
            c.dragPrim, TfToken(), c.dragAttribute, VtValue(value)}};
    };
    const RigExecRigPose settled = warmed[warmed.size() - 2];
    const RigExecRigPose first =
        warm(TfStringPrintf("%s dragged to %g", c.label, c.dragValues[0]), held,
             drag(c.dragValues[0]));
    moved("under the drag", settled, first);
    warm(TfStringPrintf("%s dragged to %g", c.label, c.dragValues[1]), held,
         drag(c.dragValues[1]));
    const RigExecRigPose released =
        warm(TfStringPrintf("%s released", c.label), held, {});
    evaluator.SetInteractiveOverrides({});
    CheckSameReadings(TfStringPrintf("%s released vs settled", c.label).c_str(),
                      settled, released);

    // One snapshot serving every job, as the warmer's does: frozen from the
    // live run at the first frame, and again from the run under the first
    // drag, so a job's leaves and ladder flags differ from the clone's by
    // more than one run. Values only: the work a job does follows from what
    // its snapshot last ran, not from live's history.
    struct _Job {
        std::string what;
        double frame;
        std::vector<RigExecValueOverride> overrides;
    };
    std::vector<_Job> jobs;
    for (const double frame : frames) {
        jobs.push_back({TfStringPrintf("frame %g", frame), frame, {}});
    }
    jobs.push_back({TfStringPrintf("dragged to %g", c.dragValues[1]), held,
                    drag(c.dragValues[1])});
    jobs.push_back({"released", held, {}});
    const auto sameValues = [&c](const std::string &what,
                                 const RigExecRigPose &live,
                                 const RigExecRigPose &warmed) {
        CheckSameReadings(what.c_str(), live, warmed);
        if (ReadFrame(live).jointMatricesFinal !=
                ReadFrame(warmed).jointMatricesFinal ||
            ReadFrame(live).providerXforms !=
                ReadFrame(warmed).providerXforms ||
            ReadFrame(live).providerBaseXforms !=
                ReadFrame(warmed).providerBaseXforms) {
            std::printf("FAIL %s: joint matrices or provider transforms "
                        "differ\n",
                        what.c_str());
            ++failures;
        }
    };
    const auto fromOneSnapshot =
        [&](const std::string &where, double frame,
            const std::vector<RigExecValueOverride> &overrides) {
            evaluator.SetInteractiveOverrides(overrides);
            CHECK(evaluator.Evaluate(UsdTimeCode(frame)).valid);
            std::shared_ptr<const RigExecFrozenProgram> frozen;
            CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
            if (!frozen) {
                return;
            }
            for (const _Job &job : jobs) {
                const std::string what =
                    TfStringPrintf("%s, one snapshot %s: %s", c.label,
                                   where.c_str(), job.what.c_str());
                RigExecFrameInputs inputs;
                CHECK(RigExecSampleFrameInputs(evaluator,
                                               UsdTimeCode(job.frame),
                                               job.overrides, &inputs, &error));
                const RigExecRigPose warmed = RunWarmingJob(
                    &evaluator, c.rig, frozen, inputs, &cancellation, nullptr);
                CheckJobAccepted(what.c_str(), inputs, warmed);
                evaluator.SetInteractiveOverrides(job.overrides);
                const RigExecRigPose live =
                    evaluator.Evaluate(UsdTimeCode(job.frame));
                CHECK(live.valid);
                sameValues(what, live, warmed);
            }
        };
    fromOneSnapshot("at the first frame", c.frames.front(), {});
    fromOneSnapshot("under the drag", held, drag(c.dragValues[0]));
    evaluator.SetInteractiveOverrides({});
}

// The tail (examples/01_FkChainTail.usda) with testRigExecCompiledRigRests'
// animated rests on Seg2 -- a time-sampled rest:tx, a rest:space connected
// to an animated driver, a property chain writing rest:space -- plus the
// unedited tail, whose static ladder recomposes only under the drag. Each
// freezes, and every job equals live.
void
TestRecomposingLaddersFreeze(const std::string &examplesDir)
{
    const SdfPath rig("/TailAsset/Rig");
    const SdfPath joint("/TailAsset/Rig/Joints/Seg1/Seg2");
    const SdfPath child = joint.AppendChild(TfToken("Seg3"));
    const std::vector<double> frames{1001.0, 1005.0, 1009.0};
    const auto translation = [](double x) {
        GfMatrix4d m(1.0);
        m.SetTranslateOnly(GfVec3d(x, 0.0, 0.0));
        return m;
    };
    _RecomposingLadderCase base;
    base.stagePath = examplesDir + "/01_FkChainTail.usda";
    base.rig = rig;
    base.frames = frames;
    base.dragPrim = joint;
    base.dragAttribute = TfToken("rest:tx");
    base.dragValues[0] = 1.5;
    base.dragValues[1] = 4.0;
    base.watched = child;

    _RecomposingLadderCase sampled = base;
    sampled.varyingSources = {joint.AppendProperty(TfToken("rest:tx"))};
    sampled.label = "a time-sampled rest";
    sampled.edit = [&](const UsdStageRefPtr &stage) {
        UsdAttribute restTx = stage->GetPrimAtPath(joint).CreateAttribute(
            TfToken("rest:tx"), SdfValueTypeNames->Double);
        restTx.Set(0.0, UsdTimeCode(frames[0]));
        restTx.Set(3.0, UsdTimeCode(frames[1]));
        restTx.Set(6.0, UsdTimeCode(frames[2]));
    };
    CheckRecomposingLadderFreezes(sampled);

    _RecomposingLadderCase connected = base;
    connected.varyingSources = {
        joint.AppendProperty(TfToken("inputs:restSpaceDriver"))};
    connected.label = "a connected rest space";
    connected.edit = [&](const UsdStageRefPtr &stage) {
        const UsdPrim prim = stage->GetPrimAtPath(joint);
        const UsdAttribute driver = prim.CreateAttribute(
            TfToken("inputs:restSpaceDriver"), SdfValueTypeNames->Matrix4d);
        driver.Set(translation(0.0), UsdTimeCode(frames[0]));
        driver.Set(translation(2.5), UsdTimeCode(frames[1]));
        driver.Set(translation(5.0), UsdTimeCode(frames[2]));
        prim.CreateAttribute(TfToken("rest:space"), SdfValueTypeNames->Matrix4d)
            .SetConnections({driver.GetPath()});
    };
    CheckRecomposingLadderFreezes(connected);

    _RecomposingLadderCase chained = base;
    chained.varyingSources = {
        rig.AppendPath(SdfPath("Movers/RestOffset.inputs:value"))};
    chained.label = "a property chain on a rest";
    chained.edit = [&](const UsdStageRefPtr &stage) {
        const UsdPrim prim =
            stage->DefinePrim(rig.AppendChild(TfToken("Movers"))
                                  .AppendChild(TfToken("RestOffset")),
                              TfToken("RigExecMatrixMathMover"));
        prim.ApplyAPI(TfToken("RigExecMoverAPI"));
        prim.CreateAttribute(TfToken("rigExec:operation"),
                             SdfValueTypeNames->Token)
            .Set(TfToken("multiply"));
        const UsdAttribute value = prim.CreateAttribute(
            TfToken("inputs:value"), SdfValueTypeNames->Matrix4d);
        value.Set(translation(1.0), UsdTimeCode(frames[0]));
        value.Set(translation(2.0), UsdTimeCode(frames[1]));
        value.Set(translation(3.0), UsdTimeCode(frames[2]));
        prim.CreateAttribute(TfToken("inputs:defaultWeight"),
                             SdfValueTypeNames->Float)
            .Set(1.0f);
        prim.CreateRelationship(TfToken("rigExec:moves"))
            .SetTargets({joint.AppendProperty(TfToken("rest:space"))});
    };
    CheckRecomposingLadderFreezes(chained);

    _RecomposingLadderCase still = base;
    still.label = "a static ladder under a drag";
    still.varying = false;
    CheckRecomposingLadderFreezes(still);
}

// tests/fixtures/computed_ik_space.usda with Master's rest keyed (the
// space rest testRigExecSolverBake's TestASpaceRestMoveReachesTheSolve
// moves): the TwoBoneIk arm and the SplineIk tail measure their space from
// Master's rest, so a job whose Solve did not refresh its space rest from
// the rests its own rest ops composed would differ from live at 5 and 10.
void
TestARecomposedSpaceRestFreezes(const std::string &examplesDir)
{
    _RecomposingLadderCase c;
    c.label = "a keyed space rest";
    c.stagePath = examplesDir + "/../tests/fixtures/computed_ik_space.usda";
    c.rig = SdfPath("/IkSpaceAsset/Rig");
    const SdfPath master("/IkSpaceAsset/Rig/Controls/Master");
    c.varyingSources = {master.AppendProperty(TfToken("rest:tx")),
                        master.AppendProperty(TfToken("rest:ry"))};
    c.edit = [&master](const UsdStageRefPtr &stage) {
        const UsdPrim prim = stage->GetPrimAtPath(master);
        const auto key = [&prim](const char *name, double last) {
            UsdAttribute a =
                prim.CreateAttribute(TfToken(name), SdfValueTypeNames->Double);
            a.Set(0.0, UsdTimeCode(1.0));
            a.Set(last, UsdTimeCode(10.0));
        };
        key("rest:ry", 20.0);
        key("rest:tx", 3.0);
    };
    c.frames = {1.0, 5.0, 10.0};
    c.dragPrim = master;
    c.dragAttribute = TfToken("rest:ry");
    c.dragValues[0] = 15.0;
    c.dragValues[1] = 25.0;
    c.watched = SdfPath("/IkSpaceAsset/Rig/Joints/Shoulder/Elbow/Wrist");
    CheckRecomposingLadderFreezes(c);

    // Unkeyed, the ladder recomposes only under the drag, so the Solve
    // refreshes on the drag and once after its release from changed rest slots,
    // including in a job frozen while the drag stood.
    _RecomposingLadderCase still = c;
    still.label = "a static space rest under a drag";
    still.edit = nullptr;
    still.varying = false;
    still.varyingSources.clear();
    CheckRecomposingLadderFreezes(still);
}

// Actual property-result skin assembly and derived extent share the detached
// body. The exporter and sampler use the original admitted program, never
// manufactured runtime flags or a replacement numerical expected program.
static void
TestFrozenPropertySkinLayoutRecovery()
{
    auto stage = MakeTinyRig();
    const SdfPath rig("/Asset/Rig"), mesh("/Asset/Geom/Mesh_0");
    const SdfPath pointsPath = mesh.AppendProperty(TfToken("points"));
    const SdfPath extentPath = mesh.AppendProperty(TfToken("extent"));
    for (const auto &channel :
         {std::make_pair("AlongX", "tx"), std::make_pair("AlongY", "ty")}) {
        const auto path = rig.AppendChild(TfToken(channel.first))
                              .AppendProperty(TfToken(std::string("avars:") +
                                                      channel.second));
        auto attribute = stage->GetAttributeAtPath(path);
        CHECK(attribute.Clear());
        CHECK(
            attribute.Set(channel.first == std::string("AlongX") ? 4.0 : 0.0));
    }
    auto extent = stage->GetPrimAtPath(mesh).CreateAttribute(
        TfToken("extent"), SdfValueTypeNames->Float3Array);
    CHECK(extent.Set(VtVec3fArray{GfVec3f(-9), GfVec3f(9)}));
    const auto skin = stage->GetPrimAtPath(SdfPath("/Asset/Rig/Movers/Skin_0"));
    CHECK(skin.GetAttribute(TfToken("inputs:defaultWeight")).Set(0.5f));
    const auto channels = stage->DefinePrim(
        rig.AppendChild(TfToken("Channels")), TfToken("Scope"));
    const auto envelope =
        channels.CreateAttribute(TfToken("weight"), SdfValueTypeNames->Float);
    CHECK(envelope.Set(0.5f));
    CHECK(skin.GetAttribute(TfToken("inputs:defaultWeight"))
              .SetConnections({envelope.GetPath()}));
    CHECK(skin.GetAttribute(TfToken("inputs:defaultWeight"))
              .SetMetadata(TfToken("rigExecReadPhase"), std::string("final")));
    auto weights = skin.GetAttribute(TfToken("rigExec:jointWeights"));
    const VtFloatArray full(kTinyPointCount * 2, 0.5f);
    CHECK(weights.Set(full));
    for (int frame = 1; frame <= 6; ++frame) {
        if (frame == 3)
            CHECK(weights.Set(VtFloatArray{0.5f}, UsdTimeCode(frame)));
        else if (frame == 4)
            CHECK(weights.Set(VtFloatArray(), UsdTimeCode(frame)));
        else if (frame == 5)
            CHECK(weights.Set(SdfValueBlock(), UsdTimeCode(frame)));
        else
            CHECK(weights.Set(full, UsdTimeCode(frame)));
    }
    auto gain = stage->DefinePrim(rig.AppendPath(SdfPath("Movers/WeightGain")),
                                  TfToken("RigExecFloatMathMover"));
    gain.ApplyAPI(TfToken("RigExecMoverAPI"));
    CHECK(gain.GetRelationship(TfToken("rigExec:moves"))
              .SetTargets({envelope.GetPath()}));
    CHECK(gain.CreateAttribute(TfToken("rigExec:operation"),
                               SdfValueTypeNames->Token)
              .Set(TfToken("multiply")));
    auto factor =
        gain.CreateAttribute(TfToken("inputs:value"), SdfValueTypeNames->Float);
    for (int frame = 1; frame <= 6; ++frame)
        CHECK(factor.Set(frame == 2 ? 0.5f : 1.0f, UsdTimeCode(frame)));
    CHECK(gain.GetAttribute(TfToken("inputs:defaultWeight")).Set(1.0f));
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    if (!evaluator.GetBakedProgram())
        return;
    RigExecBakeOpts options;
    options.time = 1;
    RigExecBakeResult baked;
    std::string error;
    CHECK(RigExecBakeToBinary(evaluator, options, &baked, &error));
    auto reader = RigExecRuntimeReader::Open(baked.bytes.data(),
                                             baked.bytes.size(), &error);
    CHECK(reader);
    if (!reader)
        return;
    RigExecInputSampler sampler;
    CHECK(sampler.Bind(stage, *reader, &error));
    size_t factorSlot = 0;
    CHECK(reader->FindInput(factor.GetPath().GetString(), &factorSlot));
    if (reader->FindInput(factor.GetPath().GetString(), &factorSlot)) {
        const auto before = reader->GetInputValue(factorSlot);
        RrInputValue wrong;
        wrong.tag = RrInputTag::Matrix4d;
        CHECK(!reader->SetInputAt(factorSlot, wrong, &error));
        CHECK(!error.empty());
        const auto after = reader->GetInputValue(factorSlot);
        CHECK(before.tag == after.tag && before.f32 == after.f32);
    }
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
        *evaluator.GetBakedProgram());
    bool walkedSkin = false, derivedExtent = false;
    for (const auto &chain : B.chains) {
        for (const auto &revision : chain.revisions)
            if (revision.op == RigExecRevisionOp::Skin)
                walkedSkin |= std::any_of(revision.leaves.walks.begin(),
                                          revision.leaves.walks.end(),
                                          [](int walk) { return walk >= 0; });
        for (const auto &derived : chain.derived)
            derivedExtent |= derived.target == extentPath;
    }
    CHECK(walkedSkin && derivedExtent);
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace);
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
    const auto checkRuntime = [&](const RigExecRigPose &pose) {
        bool sawPoints = false, sawExtent = false;
        for (const auto &output : reader->GetPoints()) {
            sawPoints |= output.path == pointsPath.GetString();
            sawExtent |= output.path == extentPath.GetString();
            const auto found =
                ReadFrame(pose).movedProperties.find(SdfPath(output.path));
            CHECK(found != ReadFrame(pose).movedProperties.end());
            if (found == ReadFrame(pose).movedProperties.end())
                continue;
            CHECK(found->second.IsHolding<VtVec3fArray>());
            if (!found->second.IsHolding<VtVec3fArray>())
                continue;
            const auto &values = found->second.Get<VtVec3fArray>();
            CHECK(values.size() == output.points.size());
            for (size_t k = 0;
                 k < std::min(values.size(), output.points.size()); ++k)
                for (int axis = 0; axis < 3; ++axis)
                    CHECK(values[k][axis] == output.points[k][axis]);
        }
        CHECK(sawPoints && sawExtent);
        CHECK(reader->GetDiagnostics() == pose.diagnostics);
    };
    const auto raw = stage->GetAttributeAtPath(pointsPath);
    VtVec3fArray original;
    CHECK(raw.Get(&original));
    for (int frame = 1; frame <= 6; ++frame) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        context.varyingInputCount = inputs.values.size();
        RigExecFrozenRunReport report;
        const auto detached = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        const auto live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(sampler.Apply(UsdTimeCode(frame), reader.get(), &error));
        // Weights of another count (3), none (4) or blocked (5) stop the
        // frame in every evaluator; 6 recovers.
        if (frame >= 3 && frame <= 5) {
            CHECK(!detached.valid && !live.valid);
            CHECK(!reader->Execute(&error));
            continue;
        }
        CHECK(report.ran && detached.valid && live.valid);
        CheckPosesBitIdentical("skin property/layout recovery", live, detached);
        CHECK(reader->Execute(&error));
        checkRuntime(live);
        const auto output = ReadFrame(live).movedProperties.find(pointsPath);
        CHECK(output != ReadFrame(live).movedProperties.end());
        if (output == ReadFrame(live).movedProperties.end())
            continue;
        CHECK(output->second.IsHolding<VtVec3fArray>());
        if (!output->second.IsHolding<VtVec3fArray>())
            continue;
        const auto &values = output->second.Get<VtVec3fArray>();
        CHECK(values.size() == original.size());
        const float shift =
            frame == 2 ? 0.5f : (frame >= 3 && frame <= 5 ? 0.0f : 1.0f);
        for (size_t k = 0; k < std::min(values.size(), original.size()); ++k)
            CHECK(values[k] == original[k] + GfVec3f(shift, 0, 0));
        const auto derived = ReadFrame(live).movedProperties.find(extentPath);
        CHECK(derived != ReadFrame(live).movedProperties.end());
        if (derived != ReadFrame(live).movedProperties.end())
            CHECK(derived->second ==
                  VtValue(VtVec3fArray{GfVec3f(shift, -1.75f, -0.875f),
                                       GfVec3f(3.5f + shift, 0, 0)}));
        if (frame >= 3 && frame <= 5)
            CHECK(!live.diagnostics.empty());
        // Same snapshot, source vector, and workspace: no producer may read
        // stale previous-frame property opinions or change a clean result.
        RigExecFrozenRunReport heldReport;
        const auto held = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &heldReport);
        CHECK(heldReport.ran);
        CheckPosesBitIdentical("skin held detached", detached, held);
        CHECK(heldReport.region.empty());
        const auto heldLive = evaluator.Evaluate(UsdTimeCode(frame));
        CheckPosesBitIdentical("skin held live", live, heldLive);
        CHECK(reader->Execute(&error));
        checkRuntime(live);
    }
}

// Frames 2, 4 and 5 fail their property envelope's field, which stops the
// frame live and declines the job; the frames after them recover.
static void
TestFrozenEnvelopeVolumesRecovery(const std::string &examples)
{
    auto stage = UsdStage::Open(
        examples + "/../tests/fixtures/oneloop_s9_envelope_volumes.usda");
    CHECK(stage);
    if (!stage)
        return;
    const SdfPath rig("/EnvelopeAsset/Rig");
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    if (!evaluator.GetBakedProgram())
        return;
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen)
        return;
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    RigExecFrozenEvalContext context;
    context.frozen = frozen.get();
    context.workspace = workspace.get();
    context.compiledRigSignature = evaluator.GetCompiledRigSignature();
    context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
    for (int frame = 1; frame <= 6; ++frame) {
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        context.varyingInputCount = inputs.values.size();
        RigExecFrozenRunReport report;
        RigExecFrozenRunnerVerdict verdict;
        const auto pose = RigExecEvaluateFrozen(
            context, inputs, RigExecRecordingStepRunner(&verdict),
            RigExecCancellationToken(), &report);
        const auto live = evaluator.Evaluate(UsdTimeCode(frame));
        if (frame == 2 || frame == 4 || frame == 5) {
            const auto line = [](const char *weight, const char *why) {
                return std::string("/EnvelopeAsset/Rig/Weights/") + weight +
                       ": /EnvelopeAsset/Rig/Weights/" + weight + ": " + why;
            };
            const char *const why =
                frame == 5 ? "could not read the points to sample"
                           : "sampled point count does not match the target";
            std::set<std::string> failing = {line("PoseBase", why),
                                             line("SphereFinal", why)};
            if (frame == 2)
                failing.insert(line("PoseFinal", why));
            // The frame reports its lowest failed op alone.
            const auto &lines = live.diagnostics;
            const bool listed =
                lines.size() == 2 && failing.count(lines[0]) == 1 &&
                lines[1] == "native program did not complete generation";
            if (!listed) {
                std::printf("FAIL envelope frame %d lines:\n", frame);
                for (const std::string &got : lines)
                    std::printf("    %s\n", got.c_str());
            }
            CHECK(!live.valid && listed);
            CHECK(report.ran);
            CHECK(RigExecFrozenFailedInTheWorker(pose, verdict, live));
            continue;
        }
        CHECK(report.ran && pose.valid && live.valid);
        CheckPosesBitIdentical("envelope volume phase recovery", live, pose);
        const auto scalar = ReadFrame(pose).movedProperties.find(
            SdfPath("/EnvelopeAsset/Rig/Channels.base"));
        CHECK(scalar != ReadFrame(pose).movedProperties.end());
        if (scalar != ReadFrame(pose).movedProperties.end())
            CHECK(scalar->second == VtValue(10.0f));
        RigExecFrozenRunReport heldReport;
        const auto held = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &heldReport);
        CHECK(heldReport.ran);
        CheckPosesBitIdentical("held envelope volume", pose, held);
        CHECK(heldReport.region.empty());
    }
}

// RIGEXEC_VERIFY_CLONE_KEYS set to \p on for one scope (a freeze inside it
// reads it), and put back as it was after.
struct _CloneKeysJudgeScope {
    explicit _CloneKeysJudgeScope(bool on)
        : before(TfGetenv("RIGEXEC_VERIFY_CLONE_KEYS"))
    {
        TfSetenv("RIGEXEC_VERIFY_CLONE_KEYS", on ? "1" : "0");
    }
    ~_CloneKeysJudgeScope()
    {
        if (before.empty()) {
            TfUnsetenv("RIGEXEC_VERIFY_CLONE_KEYS");
        } else {
            TfSetenv("RIGEXEC_VERIFY_CLONE_KEYS", before);
        }
    }
    const std::string before;
};

// A freeze shares the live program's cone table rather than copying it, and
// so does every lane cloned from the snapshot. A rebuild publishes a new
// table; the snapshot and its lane keep the one they share.
void
TestAFreezeSharesTheConeTable(const std::string &examplesDir)
{
    if (RigExecSampledOut("biped/Biped.usda",
                          "TestAFreezeSharesTheConeTable")) {
        return;
    }
    UsdStageRefPtr stage = UsdStage::Open(examplesDir + "/biped/Biped.usda");
    CHECK(stage);
    if (!stage) {
        return;
    }
    SdfPath rig;
    for (const UsdPrim &prim : stage->TraverseAll()) {
        if (prim.GetTypeName() == "RigExecRoot") {
            rig = prim.GetPath();
            break;
        }
    }
    CHECK(!rig.IsEmpty());
    if (rig.IsEmpty()) {
        return;
    }
    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    const RigExecBakedProgram *program = evaluator.GetBakedProgram();
    CHECK(program != nullptr);
    if (!program) {
        return;
    }
    const RigExecBakedProgramImpl &live =
        rigExec::RigExecBakedProgramAccess::StepGraph(*program);
    const size_t clusters = live.clustering.clusters.size();
    CHECK(clusters > 0);
    CHECK(live.cones.cone != nullptr);
    CHECK(live.cones.Cone().size() == clusters);
    const void *const table = live.cones.cone.get();
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::string error;
    CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    if (!frozen) {
        std::printf("FAIL cone sharing: freeze refused: %s\n", error.c_str());
        ++failures;
        return;
    }
    CHECK(frozen->program->cones.cone.get() == table);
    const auto *providers = live.compiledProviderProgram.get();
    CHECK(providers != nullptr);
    CHECK(frozen->program->compiledProviderProgram.get() == providers);
    std::shared_ptr<const RigExecFrozenProgram> unchanged;
    CHECK(
        RigExecPatchFrozenAvarConstants(*frozen, *program, &unchanged, &error));
    CHECK(unchanged && unchanged->program == frozen->program);
    CHECK(unchanged && unchanged->bindings == frozen->bindings);
    auto lane = std::make_unique<RigExecBakedProgramImpl>();
    frozenDetail::_CloneImpl(*frozen->program, lane.get(),
                             frozenDetail::_CloneVerdict::Inherit);
    CHECK(lane->cones.cone.get() == table);
    CHECK(lane->compiledProviderProgram.get() == providers);

    const size_t builds = evaluator.GetBakedProgramBuildCount();
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.GetBakedProgramBuildCount() > builds);
    const RigExecBakedProgram *rebuilt = evaluator.GetBakedProgram();
    CHECK(rebuilt != nullptr);
    if (rebuilt) {
        const RigExecBakedProgramImpl &after =
            rigExec::RigExecBakedProgramAccess::StepGraph(*rebuilt);
        CHECK(after.cones.cone != nullptr);
        CHECK(after.cones.cone.get() != table);
        CHECK(after.compiledProviderProgram.get() != providers);
        CHECK(after.cones.Cone().size() == after.clustering.clusters.size());
    }
    CHECK(frozen->program->cones.cone.get() == table);
    CHECK(frozen->program->cones.Cone().size() == clusters);
    CHECK(&frozen->program->GetProviderProgram() == providers);
    CHECK(lane->cones.cone.get() == table);
}

// A lane inherits its snapshot's settled clone verdict, and the judge
// (RIGEXEC_VERIFY_CLONE_KEYS, read at freeze) agrees with it. Patched jobs
// place their inputs in a private lane and agree with live. A key edited
// after the settle is caught by the judge, which counts
// without deciding, and a settle turns the verdict cold.
void
TestAWorkspaceInheritsTheVerdict()
{
    _TinyRigOptions options;
    options.staticTx = true;
    const SdfPath rig("/Asset/Rig");
    std::string error;
    RigExecCancellationSource cancellation;

    UsdStageRefPtr stage = MakeTinyRigWith(options);
    RigExecRigEvaluator evaluator(stage, rig);
    CHECK(evaluator.Compile());
    CHECK(evaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(evaluator.Evaluate(UsdTimeCode(2.0)).valid);
    std::shared_ptr<const RigExecFrozenProgram> unjudged, frozen;
    {
        const _CloneKeysJudgeScope judge(false);
        CHECK(RigExecFreezeProgram(evaluator, &unjudged, &error));
    }
    {
        const _CloneKeysJudgeScope judge(true);
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
    }
    CHECK(unjudged && frozen);
    if (!unjudged || !frozen) {
        std::printf("FAIL inherited verdict: freeze refused: %s\n",
                    error.c_str());
        ++failures;
        return;
    }
    CHECK(!unjudged->program->verifyCloneKeys);
    CHECK(frozen->program->verifyCloneKeys);
    // A completed run's snapshot: its keys stand.
    CHECK(frozen->program->opAdapter.everRan);
    {
        auto inherited = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*frozen->program, inherited.get(),
                                 frozenDetail::_CloneVerdict::Inherit);
        auto computed = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*frozen->program, computed.get());
        CHECK(inherited->opAdapter.everRan ==
              frozen->program->opAdapter.everRan);
        CHECK(inherited->opAdapter.everRan == computed->opAdapter.everRan);
        CHECK(inherited->opAdapter.retainedFirst ==
              computed->opAdapter.retainedFirst);
        CHECK(inherited->verifyCloneKeys);
        CHECK(inherited->cloneVerdictMismatches == 0);
    }
    RigExecFrameInputs at3;
    CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(3.0), {}, &at3,
                                   &error));
    const RigExecRigPose warmed3 =
        RunWarmingJob(&evaluator, rig, frozen, at3, &cancellation, nullptr);
    auto workspace = RigExecCreateFrozenWorkspace(frozen);
    CHECK(workspace);
    RigExecRigPose laned3;
    if (workspace) {
        RigExecFrozenEvalContext context;
        context.frozen = frozen.get();
        context.workspace = workspace.get();
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = at3.values.size();
        laned3 = RigExecEvaluateFrozen(context, at3,
                                       RigExecMakeProductionStepRunner());
    }
    const RigExecRigPose live3 = evaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(live3.valid);
    CheckPosesBitIdentical("an inherited verdict's job, frame 3", live3,
                           warmed3);
    CheckPosesBitIdentical("an inherited verdict's workspace, frame 3", live3,
                           laned3);

    // A key that no longer describes its bytes, on a copy whose verdict was
    // deferred (the source's, as copied).
    auto poisoned = std::make_unique<RigExecBakedProgramImpl>();
    frozenDetail::_CloneImpl(*frozen->program, poisoned.get(),
                             frozenDetail::_CloneVerdict::Defer);
    CHECK(poisoned->opAdapter.everRan);
    bool edited = false;
    for (const auto &op : poisoned->opGraph->ops) {
        for (const auto id : op.descriptor.writes) {
            if (!edited && id < poisoned->opAdapter.values.size() &&
                poisoned->opAdapter.values[size_t(id)].initialized) {
                poisoned->opAdapter.values[size_t(id)].key.push_back('\x01');
                edited = true;
            }
        }
    }
    CHECK(edited);
    for (const bool judged : {true, false}) {
        poisoned->verifyCloneKeys = judged;
        auto inherited = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*poisoned, inherited.get(),
                                 frozenDetail::_CloneVerdict::Inherit);
        CHECK(inherited->opAdapter.everRan);
        CHECK(inherited->cloneVerdictMismatches == (judged ? 1u : 0u));
    }
    frozenDetail::_SettleCloneVerdict(poisoned.get());
    CHECK(!poisoned->opAdapter.everRan);
    CHECK(poisoned->opAdapter.retainedFirst.empty());
    {
        auto inherited = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*poisoned, inherited.get(),
                                 frozenDetail::_CloneVerdict::Inherit);
        CHECK(!inherited->opAdapter.everRan);
        CHECK(inherited->opAdapter.retainedFirst.empty());
    }

    // A patch shares the completed history. The worker places the changed
    // constant through its normal input path before checking graph keys.
    UsdStageRefPtr patchStage = MakeTinyRigWith(options);
    RigExecRigEvaluator patchEvaluator(patchStage, rig);
    CHECK(patchEvaluator.Compile());
    CHECK(patchEvaluator.Evaluate(UsdTimeCode(1.0)).valid);
    CHECK(patchEvaluator.Evaluate(UsdTimeCode(2.0)).valid);
    std::shared_ptr<const RigExecFrozenProgram> base, patched;
    {
        const _CloneKeysJudgeScope judge(true);
        CHECK(RigExecFreezeProgram(patchEvaluator, &base, &error));
    }
    CHECK(base != nullptr);
    if (!base) {
        return;
    }
    CHECK(base->program->opAdapter.everRan);
    patchStage->GetAttributeAtPath(SdfPath("/Asset/Rig/AlongX.avars:tx"))
        .Set(TinyTx(2.0) + 1.5);
    const RigExecBakedProgram *liveProgram = patchEvaluator.GetBakedProgram();
    CHECK(liveProgram != nullptr);
    if (!liveProgram) {
        return;
    }
    RigExecFrameInputs patchedAt3;
    CHECK(RigExecSampleFrameInputs(patchEvaluator, UsdTimeCode(3.0), {},
                                   &patchedAt3, &error));
    const RigExecRigPose patchedLive3 =
        patchEvaluator.Evaluate(UsdTimeCode(3.0));
    CHECK(patchedLive3.valid);
    CHECK(
        RigExecPatchFrozenAvarConstants(*base, *liveProgram, &patched, &error));
    CHECK(patched != nullptr);
    if (!patched) {
        return;
    }
    CHECK(patched->program->verifyCloneKeys);
    CHECK(patched->program->compiledProviderProgram ==
          base->program->compiledProviderProgram);
    CHECK(patched->program == base->program);
    CHECK(patched->bindings == base->bindings);
    CHECK(patched->avarPatch);
    CHECK(patched->program->opAdapter.everRan);
    {
        auto inherited = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*patched->program, inherited.get(),
                                 frozenDetail::_CloneVerdict::Inherit);
        auto computed = std::make_unique<RigExecBakedProgramImpl>();
        frozenDetail::_CloneImpl(*patched->program, computed.get());
        CHECK(inherited->opAdapter.everRan == computed->opAdapter.everRan);
        CHECK(inherited->cloneVerdictMismatches == 0);
    }
    const RigExecRigPose patchedWarm3 = RunWarmingJob(
        &patchEvaluator, rig, patched, patchedAt3, &cancellation, nullptr);
    CheckPosesBitIdentical("a patched snapshot's job, frame 3", patchedLive3,
                           patchedWarm3);
}

// Recomputed normals warm bit-identically in their authored layout:
// faceVarying normals on a leftHanded mesh, one per corner, and
// primvars:normals over a stale constant normals.
void
TestNormalsLayoutWarmsBitIdentical()
{
    const auto stage = UsdStage::CreateInMemory();
    CHECK(stage->GetRootLayer()->ImportFromString(R"USD(#usda 1.0
def RigExecRoot "Rig" {
 def RigExecControl "Turn" {
  double avars:rx.timeSamples = {1: 0, 2: 30, 3: 75}
 }
 def Mesh "Sheet" {
  uniform token orientation = "leftHanded"
  point3f[] points = [(0,0,0),(1,0,0),(2,0,0.5),(0,1,0),(1,1,0.25),(2,1,0)]
  int[] faceVertexCounts = [4, 4]
  int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]
  normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1),(0,0,1)] (interpolation = "faceVarying")
 }
 def Mesh "Card" {
  point3f[] points = [(0,0,0),(1,0,0),(0,1,0),(1,1,0.5)]
  int[] faceVertexCounts = [4]
  int[] faceVertexIndices = [0,1,3,2]
  normal3f[] normals = [(0,0,1)] (interpolation = "constant")
  normal3f[] primvars:normals = [(0,0,1),(0,0,1),(0,0,1),(0,0,1)] (interpolation = "vertex")
 }
 def RigExecMatrixMover "TurnSheet" (prepend apiSchemas = ["RigExecMoverAPI"]) {
  rel rigExec:moves = </Rig/Sheet.points>
  rel rigExec:transform = </Rig/Turn>
 }
 def RigExecMatrixMover "TurnCard" (prepend apiSchemas = ["RigExecMoverAPI"]) {
  rel rigExec:moves = </Rig/Card.points>
  rel rigExec:transform = </Rig/Turn>
 }
}
)USD"));
    const SdfPath root("/Rig");
    RigExecRigEvaluator evaluator(stage, root);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    CHECK(evaluator.Evaluate(UsdTimeCode(1)).valid);
    RigExecCancellationSource cancellation;
    for (double time : {2.0, 3.0, 1.0}) {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        std::string error;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen) {
            std::printf("normals layout freeze: %s\n", error.c_str());
            return;
        }
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(time), {},
                                       &inputs, &error));
        const auto warmed = RunWarmingJob(&evaluator, root, frozen, inputs,
                                          &cancellation, nullptr);
        const auto live = evaluator.Evaluate(UsdTimeCode(time));
        CHECK(live.valid && live.diagnostics.empty());
        CheckPosesBitIdentical("normals layout frozen", live, warmed);
        const auto size = [&](const char *path) {
            const auto found =
                ReadFrame(warmed).movedProperties.find(SdfPath(path));
            return found == ReadFrame(warmed).movedProperties.end()
                       ? size_t(0)
                       : found->second.Get<VtVec3fArray>().size();
        };
        CHECK(size("/Rig/Sheet.normals") == 8);
        CHECK(size("/Rig/Card.primvars:normals") == 4);
    }
}

// A mesh whose only mover is set aside keeps its derived normals and
// extent: its chain has no revision, so the chain's tail samples the base
// (ChainInput to ChainBase) and the derived targets follow the base through
// a time change and an authored edit, native and frozen alike, and the
// runtime's when the bake takes the rig. The mover reads the frames of a
// Ribbon the cross-domain cycle excludes.
void
TestARevisionLessChainSamplesItsBase(const std::string &examplesDir)
{
    const UsdStageRefPtr stage = UsdStage::Open(
        examplesDir + "/../tests/fixtures/oneloop_cross_cycle.usda");
    CHECK(stage);
    if (!stage)
        return;
    stage->SetEditTarget(stage->GetSessionLayer());
    const SdfPath rig("/S9Asset/Rig");
    const SdfPath sheet("/S9Asset/Geom/Sheet");
    const SdfPath strip = sheet.AppendProperty(TfToken("points"));
    const SdfPath normalsPath = sheet.AppendProperty(TfToken("normals"));
    const SdfPath extentPath = sheet.AppendProperty(TfToken("extent"));
    const VtVec3fArray flat{GfVec3f(0, 0, 0), GfVec3f(1, 0, 0),
                            GfVec3f(0, 1, 0), GfVec3f(1, 1, 0)};
    VtVec3fArray bent = flat;
    bent[2][2] = -0.1f;
    bent[3][2] = 0.3f;
    const UsdPrim mesh = stage->DefinePrim(sheet, TfToken("Mesh"));
    CHECK(mesh.CreateAttribute(TfToken("faceVertexCounts"),
                               SdfValueTypeNames->IntArray)
              .Set(VtIntArray{4}));
    CHECK(mesh.CreateAttribute(TfToken("faceVertexIndices"),
                               SdfValueTypeNames->IntArray)
              .Set(VtIntArray{0, 1, 3, 2}));
    const UsdAttribute points = mesh.CreateAttribute(
        TfToken("points"), SdfValueTypeNames->Point3fArray);
    CHECK(points.Set(flat));
    CHECK(points.Set(flat, UsdTimeCode(1)));
    CHECK(points.Set(bent, UsdTimeCode(3)));
    const UsdAttribute normals = mesh.CreateAttribute(
        TfToken("normals"), SdfValueTypeNames->Normal3fArray);
    CHECK(normals.Set(VtVec3fArray(4, GfVec3f(0, 0, 1))));
    CHECK(normals.SetMetadata(UsdGeomTokens->interpolation,
                              UsdGeomTokens->vertex));
    CHECK(
        mesh.CreateAttribute(TfToken("extent"), SdfValueTypeNames->Float3Array)
            .Set(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, 1, 0)}));
    const UsdAttribute st = mesh.CreateAttribute(
        TfToken("primvars:st"), SdfValueTypeNames->TexCoord2fArray);
    CHECK(st.Set(VtVec2fArray{GfVec2f(0, 0), GfVec2f(0, 1), GfVec2f(1, 0),
                              GfVec2f(1, 1)}));
    CHECK(st.SetMetadata(UsdGeomTokens->interpolation, UsdGeomTokens->vertex));
    const SdfPath wrapPath("/S9Asset/Rig/Geometry/SheetWrap");
    const UsdPrim wrap =
        stage->DefinePrim(wrapPath, TfToken("RigExecCurveMover"));
    CHECK(wrap.AddAppliedSchema(TfToken("RigExecMoverAPI")));
    CHECK(
        wrap.CreateRelationship(TfToken("rigExec:moves")).SetTargets({strip}));
    CHECK(wrap.CreateRelationship(TfToken("rigExec:driverCurve"))
              .SetTargets({SdfPath("/S9Asset/Geom/Curve")}));
    CHECK(wrap.CreateRelationship(TfToken("rigExec:driverFrames"))
              .SetTargets({SdfPath("/S9Asset/Rig/Solvers/Ribbon")}));
    CHECK(wrap.CreateRelationship(TfToken("rigExec:bindCoordinates"))
              .SetTargets({sheet.AppendProperty(TfToken("primvars:st"))}));
    CHECK(wrap.CreateAttribute(TfToken("rigExec:mode"),
                               SdfValueTypeNames->Token, false,
                               SdfVariabilityUniform)
              .Set(TfToken("ribbon")));

    RigExecRigEvaluator evaluator(stage, rig);
    std::vector<std::string> errors;
    CHECK(evaluator.Compile(&errors));
    if (!evaluator.GetBakedProgram())
        return;

    // The tail of the strip's chain and its derived op nodes.
    struct Steps {
        size_t tail = SIZE_MAX;
        std::vector<size_t> derived;
    };
    const auto findSteps = [&]() {
        Steps found;
        const auto &B = rigExec::RigExecBakedProgramAccess::StepGraph(
            *evaluator.GetBakedProgram());
        int chain = -1;
        for (size_t c = 0; c < B.chains.size(); ++c)
            if (B.chains[c].target == strip)
                chain = int(c);
        CHECK(chain >= 0);
        if (chain < 0)
            return found;
        CHECK(B.chains[size_t(chain)].revisions.empty());
        CHECK(B.chains[size_t(chain)].derived.size() == 2);
        for (size_t s = 0; s < B.steps.size(); ++s) {
            const RigExecBakedStep &step = B.steps[s];
            if (step.kind == RigExecBakedStepKind::OpChainTail &&
                step.object == chain) {
                found.tail = s;
                const auto names =
                    [&](const std::vector<RigExecBakedSlotRange> &ranges,
                        RigExecBakedSlotDomain domain) {
                        return std::any_of(
                            ranges.begin(), ranges.end(),
                            [&](const RigExecBakedSlotRange &range) {
                                return range.domain == domain &&
                                       range.begin <= uint32_t(chain) &&
                                       uint32_t(chain) < range.end;
                            });
                    };
                CHECK(names(step.reads, RigExecBakedSlotDomain::ChainInput));
                CHECK(names(step.writes, RigExecBakedSlotDomain::ChainBase));
            }
            const int d = RigExecBakedDerivedOf(B, step);
            if (d >= 0 && size_t(d) < B.derivedIndex.size() &&
                B.derivedIndex[size_t(d)].first == chain)
                found.derived.push_back(s);
        }
        CHECK(found.tail != SIZE_MAX);
        CHECK(found.derived.size() == 2);
        return found;
    };
    const auto ranAll = [](const Steps &steps,
                           const std::vector<RigExecOpTraceEntry> &trace) {
        std::set<size_t> ran;
        for (const RigExecOpTraceEntry &entry : trace)
            ran.insert(entry.step);
        bool all = ran.count(steps.tail) != 0;
        for (const size_t s : steps.derived)
            all = all && ran.count(s) != 0;
        return all;
    };
    const auto value = [](const RigExecRigPose &pose, const SdfPath &path) {
        const auto found = ReadFrame(pose).movedProperties.find(path);
        return found == ReadFrame(pose).movedProperties.end() ||
                       !found->second.IsHolding<VtVec3fArray>()
                   ? VtVec3fArray()
                   : found->second.UncheckedGet<VtVec3fArray>();
    };
    const auto checkExtent = [&](const RigExecRigPose &pose,
                                 const VtVec3fArray &base, const char *what) {
        GfVec3f lo(std::numeric_limits<float>::max()), hi(-lo);
        for (const GfVec3f &p : base)
            for (int axis = 0; axis < 3; ++axis) {
                lo[axis] = std::min(lo[axis], p[axis]);
                hi[axis] = std::max(hi[axis], p[axis]);
            }
        const VtVec3fArray extent = value(pose, extentPath);
        const bool same =
            extent.size() == 2 && extent[0] == lo && extent[1] == hi;
        if (!same)
            std::printf("FAIL revision-less chain %s: extent does not bound "
                        "the base\n",
                        what);
        CHECK(same);
    };

    std::string error;
    std::unique_ptr<RigExecRuntimeReader> reader;
    RigExecInputSampler sampler;
    bool baked = false;
    const auto bake = [&]() {
        baked = true;
        RigExecBakeOpts options;
        options.time = 1;
        RigExecBakeResult result;
        if (RigExecBakeToBinary(evaluator, options, &result, &error))
            reader = RigExecRuntimeReader::Open(result.bytes.data(),
                                                result.bytes.size(), &error);
        if (!reader || !sampler.Bind(stage, *reader, &error)) {
            std::printf("revision-less chain: runtime refused: %s\n",
                        error.c_str());
            reader.reset();
        }
    };
    const auto checkRuntime = [&](double frame, const RigExecRigPose &live) {
        if (!baked)
            bake();
        if (!reader)
            return;
        // The authored edit is at the time the sampler last read.
        sampler.Invalidate();
        CHECK(sampler.Apply(UsdTimeCode(frame), reader.get(), &error));
        CHECK(reader->Execute(&error));
        size_t seen = 0;
        for (const auto &output : reader->GetPoints()) {
            const SdfPath path(output.path);
            if (path != normalsPath && path != extentPath)
                continue;
            ++seen;
            const VtVec3fArray want = value(live, path);
            CHECK(want.size() == output.points.size());
            for (size_t k = 0; k < std::min(want.size(), output.points.size());
                 ++k)
                for (int axis = 0; axis < 3; ++axis)
                    CHECK(want[k][axis] == output.points[k][axis]);
        }
        CHECK(seen == 2);
    };

    const auto freeze = [&]() {
        std::shared_ptr<const RigExecFrozenProgram> frozen;
        CHECK(RigExecFreezeProgram(evaluator, &frozen, &error));
        if (!frozen)
            std::printf("revision-less chain freeze: %s\n", error.c_str());
        return frozen;
    };
    std::shared_ptr<const RigExecFrozenProgram> frozen;
    std::unique_ptr<RigExecFrozenWorkspace> workspace;
    auto frozenSignature = evaluator.GetCompiledRigSignature();
    const auto run = [&](double frame, const VtVec3fArray &base,
                         const char *what) {
        const RigExecRigPose live = evaluator.Evaluate(UsdTimeCode(frame));
        CHECK(live.valid);
        const Steps steps = findSteps();
        const bool nativeRan =
            ranAll(steps, RigExecBakedLastRunTrace(
                              rigExec::RigExecBakedProgramAccess::StepGraph(
                                  *evaluator.GetBakedProgram())));
        // A recompiled rig is frozen again; otherwise the workspace keeps
        // its last job's state.
        const bool fresh =
            !frozen || frozenSignature != evaluator.GetCompiledRigSignature();
        if (fresh) {
            frozenSignature = evaluator.GetCompiledRigSignature();
            frozen = freeze();
            workspace = frozen ? RigExecCreateFrozenWorkspace(frozen) : nullptr;
        }
        CHECK(workspace);
        if (!workspace)
            return live;
        RigExecFrameInputs inputs;
        CHECK(RigExecSampleFrameInputs(evaluator, UsdTimeCode(frame), {},
                                       &inputs, &error));
        RigExecFrozenEvalContext context;
        context.frozen = frozen.get();
        context.workspace = workspace.get();
        context.compiledRigSignature = evaluator.GetCompiledRigSignature();
        context.slotCount = evaluator.GetBakedProgram()->GetProviderCount();
        context.varyingInputCount = inputs.values.size();
        context.flags = evaluator.GetSolverGuidesEnabled()
                            ? kRigExecFrozenSolverGuidesEnabled
                            : 0;
        RigExecFrozenRunReport report;
        const RigExecRigPose warmed = RigExecEvaluateFrozen(
            context, inputs, RigExecMakeProductionStepRunner(),
            RigExecCancellationToken(), &report);
        CHECK(report.ran && warmed.valid);
        // Every output, the set-aside cycle's own included.
        CheckPosesBitIdentical(what, live, warmed);
        for (const SdfPath &path : {normalsPath, extentPath})
            CHECK(!value(warmed, path).empty());
        // A fresh freeze clones the state the live run just left.
        const bool frozenRan = fresh || ranAll(steps, report.region);
        if (!nativeRan || !frozenRan)
            std::printf("FAIL revision-less chain %s: tail and derived ran "
                        "native %d frozen %d\n",
                        what, int(nativeRan), int(frozenRan));
        CHECK(nativeRan && frozenRan);
        checkExtent(live, base, what);
        checkRuntime(frame, live);
        return live;
    };

    const RigExecRigPose atFlat = run(1, flat, "flat base");
    const VtVec3fArray flatNormals = value(atFlat, normalsPath);
    CHECK(flatNormals.size() == flat.size());
    for (const GfVec3f &n : flatNormals)
        CHECK(GfIsClose(n, GfVec3f(0, 0, 1), 1e-6));
    VtVec3fArray halfway;
    CHECK(points.Get(&halfway, UsdTimeCode(2)));
    const RigExecRigPose atHalf = run(2, halfway, "time change");
    CHECK(value(atHalf, normalsPath) != flatNormals);
    const RigExecRigPose atBent = run(3, bent, "bent base");
    CHECK(value(atBent, normalsPath) != value(atHalf, normalsPath));

    // An authored edit of the base at the same time.
    VtVec3fArray edited = bent;
    for (GfVec3f &p : edited)
        p[0] *= 2.0f;
    CHECK(points.Set(edited, UsdTimeCode(3)));
    const RigExecRigPose atEdit = run(3, edited, "authored edit");
    CHECK(value(atEdit, extentPath) != value(atBent, extentPath));
    CHECK(value(atEdit, normalsPath) != value(atBent, normalsPath));
}

int
main(int argc, char **argv)
{
    TestFrozenPropertySkinLayoutRecovery();
    TestNormalsLayoutWarmsBitIdentical();
    if (argc > 1)
        TestFrozenEnvelopeVolumesRecovery(argv[1]);
    TestValuesAreFoundByPath();
    TestAValuelessSourceIsStillRecorded();
    TestTheFirstSampleAtAPathWins();
    TestClearEmptiesTheVectorAndResetsTime();
    TestTheContextPinsACompiledRigAndSizesAnArena();
    TestTheStubEvaluatorAnswersInvalidAtTheRequestedTime();
    TestSamplerMatchesLiveReads();
    TestDigestMovesWithControls();
    TestProductionRunnerIsBitIdenticalToLive();
    TestNestedSpaceSwitchesWarmBitIdentical();
    TestAHeldFrameJobServesItsOwnDrag();
    TestChainedRigWarmsBitIdentical();
    TestRangeChainWarmsBitIdentical();
    TestAHeldFactsViewAndJobSurviveAValueEdit();
    TestAHeldFactsViewAndJobSurviveAStructuralRebuild();
    TestPhasedReadsWarmBitIdentical();
    TestBlinkDragWarmsAsReleased();
    TestBlinkDragEdgesWarmBitIdentical();
    TestAPropertyEnvelopeFreezes();
    TestPhasedReadDragRulesFrozen();
    TestAChainTargetOwnValueKeyIsDistinct();
    TestAChainMoverInputMovesTheDigest();
    TestSessionBindingsMatchFreshBind();
    TestBurstCacheMatchesPinnedSampling();
    TestBurstCacheWarmsBitIdentical();
    TestBurstCacheRejectsForeignProgram();
    TestBurstCacheRejectsChangedOverrides();
    TestBurstDigestOrderFallback();
    TestBurstBuildDeclinesUnplaceable();
    TestStillCurrentDetectsConstantEdit();
    TestConstantHeadLeavesRideASharedTable();
    TestStaticLeavesFollowEdits();
    // Held source-backed, base and blend reads.
    TestASourceBackedEditReachesTheNextVector();
    TestHeldLaddersFollowTheirArguments();
    if (argc > 1) {
        TestTheSamplerServesSourceBackedReads(argv[1]);
        TestTheSamplerServesStaticBasesAndBlends(argv[1]);
        TestABurstRereadsAConnectedAnimatedWeight(argv[1]);
    }
    TestOverridePathsTravelWithTheJob();
    TestPatchFrozenAvarConstants();
    if (argc > 1) {
        TestBipedWarmsBitIdentical(argv[1]);
        TestBipedWarmsBitIdenticalAtSweepDistance(argv[1]);
        TestStackAnimWarmsBitIdentical(argv[1]);
        TestKeyedOperatorInputsWarmBitIdentical(argv[1]);
        TestStackAnimWarmsBitIdenticalAtSweepDistance(argv[1]);
        TestSparseRawDefaultFrozenLifecycle();
        TestBlendFaceWarmsBitIdentical(argv[1]);
        TestLatticeStackWarmsBitIdentical(argv[1]);
        TestFrozenAssemblesFromLeaves(argv[1]);
        TestSurfaceDrapeWarmsBitIdentical(argv[1]);
        TestRibbonSpineWarmsBitIdentical(argv[1]);
        TestARevisionLessChainSamplesItsBase(argv[1]);
        TestArmRigWarmsBitIdentical(argv[1]);
        TestReadPhasesWarmBitIdentical(argv[1]);
        TestPointFinalAvailabilitySurvivesRetainedJobs(argv[1]);
        TestConnectionReadPhasesWarmBitIdentical(argv[1]);
        TestAimXformTurretWarmsBitIdentical(argv[1]);
        TestAimtestWarmsBitIdentical(argv[1]);
        TestAimtestPointsWarmsBitIdentical(argv[1]);
        TestRotateConstraintWarmsBitIdentical(argv[1]);
        TestRigexecFlatWarmsBitIdentical(argv[1]);
        TestParRotAimWarmsBitIdentical(argv[1]);
        TestParRotAimReorderWarmsBitIdentical(argv[1]);
        TestRotParComboWarmsBitIdentical(argv[1]);
        TestAimParComboFlattenedWarmsBitIdentical(argv[1]);
        TestVolumeConstrainedSweepWarmsBitIdentical(argv[1]);
        TestAFrozenRewarmAfterAReleasedOverrideCarriesTheEdit(argv[1]);
        TestAStandingSnapshotPatchedAfterALiveRunCarriesTheEdit(argv[1]);
        TestVolumeWeightsBurstMatchesPlain(argv[1]);
        TestFrozenWeightFramesMatchLive(argv[1]);
        TestFrozenWeightPacketOpsMatchLive(argv[1]);
        TestFrozenSpaceMatrixOpsMatchLive(argv[1]);
        TestFrozenPoseCommitOpsMatchLive(argv[1]);
        TestFrozenSolverOpsMatchLive(argv[1]);
        TestFrozenProviderOpsMatchLive(argv[1]);
        TestFrozenConstraintOpsMatchLive(argv[1]);
        TestFrozenComposeOpsMatchLive(argv[1]);
        TestFrozenProviderAnswersMatchLive(argv[1]);
        TestUnavailableTargetSamplesLocalInvalidRoles(argv[1]);
        TestProjectorSpacesMatchDynamic(argv[1]);
        TestProjectorMissPublishesOffset(argv[1]);
        TestVolumePlacementsFixtureFreezes(argv[1]);
        TestFrozenVolumePlacementUsesTheSharedGate(argv[1]);
        TestFrameRecordFallbacksFreeze(argv[1]);
        TestSolverCheckpointFreezes(argv[1]);
        TestPrecedingOwnChainFreezes(argv[1]);
        TestRecomposingLaddersFreeze(argv[1]);
        TestARecomposedSpaceRestFreezes(argv[1]);
    } else {
        std::printf("skipping the biped (no examples directory given)\n");
    }
    Test9MeshWarmsBitIdentical();
    TestIterativeMoversWarmBitIdentical();
    TestFrozenWholeRunSkippingVolumePlacementsPublishesLive();
    TestSurfaceSnapWarmsBitIdentical();
    TestRegularLatticeWarmsBitIdentical();
    TestOpMatrixCloneKeepsLookups();
    TestWeightedOpMatrixClone();
    TestWeightedOpSmoothClone();
    TestWeightedOpMushClone();
    TestWeightedOpLatticeClone();
    TestDenseOpBlendClone();
    TestOpWireClone();
    Test9MeshWarmsBitIdenticalAtSweepDistance();
    TestProductionRunnerDeclinesWithoutProof();
    TestFrozenRunIsBitIdentical();
    TestInconsistentRequestsDecline();
    TestGenerationFenceDropsStaleJobs();
    TestAdmittedRigSamplesItsInputs();
    TestSerialScopeIsThreadLocal();
    TestArenaIsolation();
    TestConcurrentFrozenRunsAgree();
    TestPurityAuditNamesEveryUnit();
    TestFreezeIntoNullSnapshotRefuses();
    TestCpuReferenceSnapshotPreservesInputs();
    TestPoseConstraintWeightFieldFreezes();
    TestUnboundConstraintArrayKeysIgnoreEmptyRows();
    TestSamplerNullOutDeclines();
    TestBindIntoNullDeclines();
    TestStaleChainBindingsDeclineSampling();
    TestBurstBuildIntoNullDeclines();
    // Clone verdicts, shared cones, blend delta buffers and
    // clone scratch.
    TestAWorkspaceInheritsTheVerdict();
    if (argc > 1) {
        TestAFreezeSharesTheConeTable(argv[1]);
    }

    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("testRigExecFrozenContext: all tests passed\n");
    return 0;
}
