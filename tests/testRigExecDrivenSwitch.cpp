// A rig that switches its own movers and meshes. inputs:enabled follows a
// connection to a bool, to a control's avar and to a math mover's result,
// each enabling the mover while it is not zero; a source of another type
// skips the mover and says so. Three meshes are then switched by one enum
// avar through rigExec:visible: only the shown mesh is deformed, as a rig of
// that mesh alone deforms it, its visibility reaches Hydra, and the stage is
// never written. Live against the frame-cache worker, the .rigexec runtime
// and the device.
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExecBake/bake.h"
#include "rigExecGpu/gpuRunner.h"
#include "rigExecImaging/bridge.h"
#include "rigExecImaging/playback.h"
#include "rigExecImaging/sceneIndices.h"
#include "rigExecImaging/snapshotStore.h"
#include "rigExecRuntime/runtime.h"

#include "pxr/base/plug/registry.h"
#include "pxr/imaging/hd/flattenedDataSourceProviders.h"
#include "pxr/imaging/hd/flatteningSceneIndex.h"
#include "pxr/imaging/hd/visibilitySchema.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usdGeom/imageable.h"
#include "pxr/usdImaging/usdImaging/stageSceneIndex.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace rigExec;
PXR_NAMESPACE_USING_DIRECTIVE

static int failures = 0;
#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            ++failures;                                                        \
            std::printf("FAIL %d: %s\n", __LINE__, #condition);                \
        }                                                                      \
    } while (0)

#include "rigExecFrozenParity.h"
#include "rigExecRuntimeDrive.h"
#include "rigExecFrameRead.h"

using rigExecTest::ReadFrame;

namespace {

const SdfPath kRig("/A/Rig");

void
SetEnv(const char *name, const char *value)
{
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

SdfPath
MeshPath(int mesh)
{
    return SdfPath("/A/Geom/M" + std::to_string(mesh));
}

SdfPath
Points(int mesh)
{
    return MeshPath(mesh).AppendProperty(TfToken("points"));
}

// Mesh \p mesh, a strip of quads wide enough to be cut into vertex groups.
std::string
MeshText(int mesh, int columns = 40)
{
    std::string points, counts, indices;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i <= columns; ++i) {
            char p[96];
            std::snprintf(p, sizeof p, "%s(%g, %g, %g)",
                          points.empty() ? "" : ", ", 0.1 * i, 0.1 * j,
                          0.02 * ((i * 7 + j * 3 + mesh) % 5));
            points += p;
        }
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < columns; ++i) {
            const int a = j * (columns + 1) + i, b = a + columns + 1;
            const std::string sep = counts.empty() ? "" : ", ";
            counts += sep + "4";
            indices += sep + std::to_string(a) + ", " + std::to_string(a + 1) +
                       ", " + std::to_string(b + 1) + ", " + std::to_string(b);
        }
    return "        def Mesh \"M" + std::to_string(mesh) +
           "\" (prepend apiSchemas = [\"RigExecVisibilityAPI\"])\n        {\n"
           "            int[] faceVertexCounts = [" +
           counts +
           "]\n"
           "            int[] faceVertexIndices = [" +
           indices +
           "]\n"
           "            point3f[] points = [" +
           points + "]\n        }\n";
}

// Whether the meshes' skins are followed by a delta mush.
bool g_mush = true;

// Mesh \p mesh's movers: a skin of two influences, then a delta mush.
// \p enabled is authored into each of them.
std::string
MoversText(int mesh, const std::string &enabled, int columns = 40)
{
    const std::string id = std::to_string(mesh);
    std::string indices, weights;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i <= columns; ++i) {
            char w[64];
            const double at = std::min(1.0, double(i) / (20 + 5 * mesh));
            std::snprintf(w, sizeof w, "%s%.9g, %.9g",
                          weights.empty() ? "" : ", ", 1.0 - at, at);
            weights += w;
            indices += (indices.empty() ? "0, 1" : ", 0, 1");
        }
    const std::string moves = enabled +
                              "                rel rigExec:moves = </A/Geom/M" +
                              id + ".points>\n";
    const std::string mush =
        "            def RigExecDeltaMushMover \"Mush" + id +
        "\" (prepend apiSchemas = [\"RigExecMoverAPI\"])\n            {\n" +
        moves + "                int inputs:iterations = 3\n            }\n";
    return (g_mush ? mush : std::string()) +
           "            def RigExecSkinMover \"Skin" + id +
           "\" (prepend apiSchemas = [\"RigExecMoverAPI\"])\n            {\n" +
           moves +
           "                rel rigExec:influences = [</A/Rig/Still>, "
           "</A/Rig/Bend>]\n"
           "                int rigExec:elementSize = 2\n"
           "                int[] rigExec:jointIndices = [" +
           indices +
           "]\n"
           "                float[] rigExec:jointWeights = [" +
           weights + "]\n            }\n";
}

// The result chain of one mesh's rigExec:visible: the enum, then a curve
// that is 1 where the enum is the mesh's number, held to [0, 1] since a curve
// goes on past its ends. Siblings run bottom to top.
std::string
SwitchText(int mesh)
{
    const std::string id = std::to_string(mesh);
    const std::string moves = "                rel rigExec:moves = </A/Geom/M" +
                              id + ".rigExec:visible>\n";
    const std::string api = "\" (prepend apiSchemas = [\"RigExecMoverAPI\"])";
    const auto key = [&](double at, int value) {
        return "(" + std::to_string(mesh + at) + ", " + std::to_string(value) +
               ")";
    };
    return "            def RigExecFloatMathMover \"Hold" + id + api +
           "\n            {\n" + moves +
           "                uniform token rigExec:operation = \"clamp\"\n"
           "                float inputs:min = 0\n"
           "                float inputs:max = 1\n            }\n"
           "            def RigExecFloatMathMover \"Pick" +
           id + api + "\n            {\n" + moves +
           "                uniform token rigExec:operation = \"curve\"\n"
           "                float2[] inputs:keys = [" +
           key(-0.51, 0) + ", " + key(-0.49, 1) + ", " + key(0.49, 1) + ", " +
           key(0.51, 0) +
           "]\n            }\n"
           "            def RigExecFloatMathMover \"Lod" +
           id + api + "\n            {\n" + moves +
           "                uniform token rigExec:operation = \"blend\"\n"
           "                float inputs:value.connect = "
           "</A/Rig/Switch.avars:lod>\n            }\n";
}

// \p meshes of the asset, every mover carrying \p enabled(mesh), with
// \p movers beside them and \p geom after the meshes.
template <class Enabled>
UsdStageRefPtr
MakeStage(const std::vector<int> &meshes, const Enabled &enabled,
          const std::string &movers = std::string())
{
    std::string text = R"(#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 9
)
def Xform "A"
{
    def RigExecRoot "Rig"
    {
        def RigExecControl "Still"
        {
        }
        def RigExecControl "Bend"
        {
            double avars:rz.timeSamples = { 1: 0, 9: 60 }
            double avars:ty.timeSamples = { 1: 0.1, 9: 0.6 }
        }
        def RigExecControl "Switch"
        {
            custom double avars:lod = 0
            double avars:lod.timeSamples = { 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 0, 7: 1, 8: 2, 9: 0 }
            custom bool flag = 1
            bool flag.timeSamples = { 1: 1, 4: 0, 7: 1 }
            custom float number = 1
        }
)";
    text += "        def Scope \"Movers\"\n        {\n";
    for (int mesh : meshes)
        text += MoversText(mesh, enabled(mesh));
    text += movers + "        }\n    }\n    def Scope \"Geom\"\n    {\n";
    for (int mesh : meshes)
        text += MeshText(mesh);
    text += "    }\n}\n";
    const SdfLayerRefPtr layer = SdfLayer::CreateAnonymous(".usda");
    if (!layer->ImportFromString(text)) {
        ++failures;
        std::printf("FAIL the stage text does not parse\n");
        return UsdStageRefPtr();
    }
    return UsdStage::Open(layer);
}

std::string
Connected(const std::string &source, bool final = false)
{
    return std::string("                bool inputs:enabled") +
           (final ? " (rigExecReadPhase = \"final\")" : "") +
           "\n                bool inputs:enabled.connect = <" + source + ">\n";
}

const auto kAlways = [](int) { return std::string(); };

VtVec3fArray
PointsOf(const RigExecRigPose &pose, const SdfPath &path)
{
    const auto found = ReadFrame(pose).movedProperties.find(path);
    if (!pose.valid || found == ReadFrame(pose).movedProperties.end() ||
        !found->second.IsHolding<VtVec3fArray>())
        return VtVec3fArray();
    return found->second.UncheckedGet<VtVec3fArray>();
}

VtVec3fArray
RestOf(const UsdStageRefPtr &stage, int mesh)
{
    VtVec3fArray rest;
    stage->GetAttributeAtPath(Points(mesh)).Get(&rest);
    return rest;
}

float
Farthest(const VtVec3fArray &a, const VtVec3fArray &b)
{
    if (a.empty() || a.size() != b.size())
        return HUGE_VALF;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        for (int axis = 0; axis < 3; ++axis)
            worst = std::max(worst, std::fabs(a[i][axis] - b[i][axis]));
    return worst;
}

bool
Compiled(RigExecRigEvaluator &evaluator, size_t skipped = 0)
{
    std::vector<std::string> notes;
    const bool ok = evaluator.Compile(&notes);
    for (const auto &note : notes)
        if (!ok)
            std::printf("  compile: %s\n", note.c_str());
    CHECK(ok);
    CHECK(evaluator.GetSkippedOperations().size() == skipped);
    if (evaluator.GetSkippedOperations().size() != skipped)
        for (const auto &[path, why] : evaluator.GetSkippedOperations())
            std::printf("  skipped %s: %s\n", path.GetText(), why.c_str());
    return ok;
}

// The frame-cache worker and the .rigexec runtime give live's frames, in an
// order that turns the switch both ways.
void
CheckEvaluators(RigExecRigEvaluator &evaluator, const UsdStageRefPtr &stage,
                const char *label)
{
    for (int f = 1; f <= 9; ++f) {
        std::string why;
        if (!RigExecFrozenMatchesLive(&evaluator, kRig, UsdTimeCode(double(f)),
                                      &why)) {
            ++failures;
            std::printf("FAIL %s frozen frame %d: %s\n", label, f, why.c_str());
        }
    }
    std::vector<uint8_t> bytes;
    std::string error;
    RigExecTestPlayer player;
    if (!RigExecTestBakeAt(evaluator, 1.0, &bytes, &error) ||
        !player.Open(bytes, stage, &error)) {
        ++failures;
        std::printf("FAIL %s runtime: %s\n", label, error.c_str());
        return;
    }
    for (int f : {1, 5, 2, 8, 6, 3, 9, 4, 7, 7}) {
        const RigExecRigPose pose = evaluator.Evaluate(UsdTimeCode(double(f)));
        std::vector<std::string> diffs;
        if (!player.Play(double(f), &error) ||
            !RigExecCompareRuntimeRun(pose, player.Reader(), &diffs)) {
            ++failures;
            std::printf("FAIL %s runtime frame %d: %s\n", label, f,
                        error.c_str());
            for (const auto &d : diffs)
                std::printf("    %s\n", d.c_str());
        }
    }
}

// The mover is on exactly where \p on says, with the values the rig gives
// with the mover always on.
template <class On>
void
CheckEnabled(const char *label, const UsdStageRefPtr &stage, const On &on)
{
    if (!stage)
        return;
    const UsdStageRefPtr plain = MakeStage({0}, kAlways);
    RigExecRigEvaluator evaluator(stage, kRig), always(plain, kRig);
    if (!Compiled(evaluator) || !Compiled(always))
        return;
    const VtVec3fArray rest = RestOf(stage, 0);
    for (int f : {1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 1}) {
        const UsdTimeCode time{double(f)};
        const VtVec3fArray got = PointsOf(evaluator.Evaluate(time), Points(0));
        const VtVec3fArray want =
            on(f) ? PointsOf(always.Evaluate(time), Points(0)) : rest;
        if (got != want) {
            ++failures;
            std::printf("FAIL %s frame %d: %g from the expected points\n",
                        label, f, Farthest(got, want));
        }
        CHECK(on(f) == (got != rest));
    }
    CheckEvaluators(evaluator, stage, label);
}

void
TestEnabledFollowsConnection()
{
    const auto stage = [](const std::string &source, bool final = false,
                          const std::string &movers = std::string()) {
        return MakeStage(
            {0}, [&](int) { return Connected(source, final); }, movers);
    };
    const auto lod = [](int f) {
        return std::vector<int>{0, 1, 1, 2, 2, 0, 1, 2, 0}[size_t(f - 1)];
    };
    CheckEnabled("enabled from a bool", stage("/A/Rig/Switch.flag"),
                 [](int f) { return f < 4 || f > 6; });
    CheckEnabled("enabled from an avar", stage("/A/Rig/Switch.avars:lod"),
                 [&](int f) { return lod(f) != 0; });
    CheckEnabled("enabled from a math mover",
                 stage("/A/Geom/M0.rigExec:visible", true, SwitchText(0)),
                 [&](int f) { return lod(f) == 0; });
}

// An uncommitted value moves the switch as an authored one does, on the avar
// it follows and on the input itself.
void
TestEnabledOverride()
{
    const UsdStageRefPtr stage = MakeStage(
        {0}, [](int) { return Connected("/A/Rig/Switch.avars:lod"); });
    const UsdStageRefPtr plain = MakeStage({0}, kAlways);
    if (!stage || !plain)
        return;
    RigExecRigEvaluator evaluator(stage, kRig), always(plain, kRig);
    if (!Compiled(evaluator) || !Compiled(always))
        return;
    const VtVec3fArray rest = RestOf(stage, 0);
    const UsdTimeCode time(6.0);
    const VtVec3fArray on = PointsOf(always.Evaluate(time), Points(0));
    CHECK(on != rest);
    CHECK(PointsOf(evaluator.Evaluate(time), Points(0)) == rest);
    const SdfPath lever("/A/Rig/Switch");
    for (const double value : {1.0, 0.0, -2.0}) {
        evaluator.SetInteractiveOverrides(
            {{lever, TfToken(), TfToken("avars:lod"), VtValue(value)}});
        CHECK(PointsOf(evaluator.Evaluate(time), Points(0)) ==
              (value != 0.0 ? on : rest));
    }
    evaluator.ClearInteractiveOverrides();
    CHECK(PointsOf(evaluator.Evaluate(time), Points(0)) == rest);

    const TfToken enabled("inputs:enabled");
    always.SetInteractiveOverrides(
        {{SdfPath("/A/Rig/Movers/Mush0"), TfToken(), enabled, VtValue(false)},
         {SdfPath("/A/Rig/Movers/Skin0"), TfToken(), enabled, VtValue(false)}});
    CHECK(PointsOf(always.Evaluate(time), Points(0)) == rest);
    always.ClearInteractiveOverrides();
    CHECK(PointsOf(always.Evaluate(time), Points(0)) == on);
}

// A source the input cannot read is said, not read as off.
void
TestEnabledRefusesOtherTypes()
{
    const UsdStageRefPtr stage =
        MakeStage({0}, [](int) { return Connected("/A/Rig/Switch.number"); });
    if (!stage)
        return;
    RigExecRigEvaluator evaluator(stage, kRig);
    if (!Compiled(evaluator, 2))
        return;
    for (const auto &[path, why] : evaluator.GetSkippedOperations())
        CHECK(why.find("has type float, expected bool or double") !=
              std::string::npos);
}

// Without `final` a connection reads what stands before the math movers, a
// position a bool input has no reading for: said as well.
void
TestEnabledAsksForFinal()
{
    const UsdStageRefPtr stage = MakeStage(
        {0}, [](int) { return Connected("/A/Geom/M0.rigExec:visible"); },
        SwitchText(0));
    if (!stage)
        return;
    RigExecRigEvaluator evaluator(stage, kRig);
    if (!Compiled(evaluator, 2))
        return;
    for (const auto &[path, why] : evaluator.GetSkippedOperations())
        CHECK(why.find("rigExecReadPhase = \"final\"") != std::string::npos);
}

UsdStageRefPtr
MakeSwitchedStage()
{
    return MakeStage(
        {0, 1, 2},
        [](int mesh) {
            return Connected(MeshPath(mesh).GetString() + ".rigExec:visible",
                             true);
        },
        SwitchText(0) + SwitchText(1) + SwitchText(2));
}

// Three meshes on one enum: the shown one holds the points a rig of it alone
// computes, the others their authored ones, in every evaluator and with the
// deformers asked of the device.
void
TestThreeMeshesOnOneSwitch()
{
    const UsdStageRefPtr stage = MakeSwitchedStage();
    if (!stage)
        return;
    const std::vector<int> lod = {0, 1, 1, 2, 2, 0, 1, 2, 0};
    RigExecRigEvaluator evaluator(stage, kRig);
    if (!Compiled(evaluator))
        return;
    CheckEvaluators(evaluator, stage, "three meshes");

    RigExecGpuRegisterDeformRunner();
    // Small groups, so that these meshes are cut into several.
    SetEnv("RIGEXEC_GPU_DEFORM", "readback");
    SetEnv("RIGEXEC_BAKED_GROUP_VERTS", "32");
    RigExecRigEvaluator device(stage, kRig);
    const bool deviceOk = Compiled(device);
    SetEnv("RIGEXEC_BAKED_GROUP_VERTS", nullptr);
    SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
    if (const RigExecBakedProgram *program = device.GetBakedProgram()) {
        size_t chains = 0;
        for (const auto &chain :
             RigExecBakedProgramAccess::StepGraph(*program).chains)
            chains += chain.gpu;
        CHECK(g_mush || chains == 3);
    }
    float worst = 0.0f;
    for (int mesh : {0, 1, 2}) {
        const UsdStageRefPtr plain = MakeStage({mesh}, kAlways);
        RigExecRigEvaluator alone(plain, kRig);
        if (!plain || !Compiled(alone))
            return;
        const VtVec3fArray rest = RestOf(stage, mesh);
        for (int f : {1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 1}) {
            const UsdTimeCode time{double(f)};
            const RigExecRigPose pose = evaluator.Evaluate(time);
            const bool shown = lod[size_t(f - 1)] == mesh;
            const VtVec3fArray want =
                shown ? PointsOf(alone.Evaluate(time), Points(mesh)) : rest;
            CHECK(PointsOf(pose, Points(mesh)) == want);
            const auto &moved = ReadFrame(pose).movedProperties;
            const auto visible = moved.find(
                MeshPath(mesh).AppendProperty(TfToken("rigExec:visible")));
            CHECK(visible != moved.end() &&
                  visible->second.IsHolding<double>() &&
                  (visible->second.UncheckedGet<double>() != 0.0) == shown);
            if (deviceOk)
                worst = std::max(worst, Farthest(PointsOf(device.Evaluate(time),
                                                          Points(mesh)),
                                                 want));
        }
    }
    std::printf("three meshes%s, device vs CPU %.3g\n",
                g_mush ? ", delta mush" : "", worst);
    CHECK(worst <= 1e-5f);
}

// The switch reaches Hydra as the meshes' visibility, from the bridge and
// from .rigexec playback alike, under an ancestor that stays in charge, and
// is never written to the stage.
void
TestVisibilityReachesHydra()
{
    const UsdStageRefPtr stage = MakeSwitchedStage();
    if (!stage)
        return;
    std::string before, after;
    CHECK(stage->GetRootLayer()->ExportToString(&before));
    auto liveStore = std::make_shared<RigExecSnapshotStore>();
    RigExecImagingBridge live(stage, kRig, liveStore);
    std::vector<std::string> errors;
    CHECK(live.Compile(&errors));

    auto stageIndex = UsdImagingStageSceneIndex::New();
    stageIndex->SetStage(stage);
    stageIndex->ApplyPendingUpdates();
    auto flattened = HdFlatteningSceneIndex::New(
        stageIndex, HdFlattenedDataSourceProviders());
    auto results = RigExecResultsSceneIndex::New(flattened, liveStore);

    RigExecRigEvaluator evaluator(stage, kRig);
    std::vector<uint8_t> bytes;
    std::string error;
    if (!Compiled(evaluator))
        return;
    CHECK(RigExecTestBakeAt(evaluator, 1.0, &bytes, &error));
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() /
        ("testRigExecDrivenSwitch-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code made;
    CHECK(std::filesystem::create_directory(scratch, made) && !made);
    if (made || bytes.empty())
        return;
    const std::string binary = (scratch / "switch.rigexec").string();
    {
        std::ofstream stream(binary, std::ios::binary);
        stream.write(reinterpret_cast<const char *>(bytes.data()),
                     std::streamsize(bytes.size()));
    }
    {
        auto playStore = std::make_shared<RigExecSnapshotStore>();
        RigExecBakedPlayback play(stage, kRig, playStore);
        CHECK(play.Open(binary, &error));
        const auto drawn = [&](int mesh) {
            const HdBoolDataSourceHandle visibility =
                HdVisibilitySchema::GetFromParent(
                    results->GetPrim(MeshPath(mesh)).dataSource)
                    .GetVisibility();
            return !visibility || visibility->GetTypedValue(0.0f);
        };
        const std::vector<int> lod = {0, 1, 1, 2, 2, 0, 1, 2, 0};
        for (int f = 1; f <= 9; ++f) {
            const UsdTimeCode time{double(f)};
            const auto liveResult = live.EvaluateAndPublishResult(time);
            CHECK(liveResult.ok);
            results->NotifyGenerationPublished(liveResult.dirtied);
            CHECK(play.EvaluateAndPublishResult(time).ok);
            const auto a = liveStore->Get(), b = playStore->Get();
            CHECK(a && b);
            for (int mesh : {0, 1, 2}) {
                const bool shown = lod[size_t(f - 1)] == mesh;
                CHECK(drawn(mesh) == shown);
                for (const auto &snapshot : {a, b}) {
                    const auto found = snapshot->prims.find(MeshPath(mesh));
                    CHECK(found != snapshot->prims.end() &&
                          found->second.hasVisible &&
                          found->second.visible == shown &&
                          found->second.shaderFloats.empty());
                }
            }
        }
        // Frame 9 shows mesh 0, under an ancestor that is then hidden.
        stage->SetEditTarget(stage->GetSessionLayer());
        UsdGeomImageable(stage->GetPrimAtPath(SdfPath("/A"))).MakeInvisible();
        stageIndex->ApplyPendingUpdates();
        CHECK(!drawn(0));
    }
    CHECK(stage->GetRootLayer()->ExportToString(&after));
    CHECK(before == after);
    std::filesystem::remove_all(scratch, made);
}

} // namespace

int
main()
{
    PlugRegistry::GetInstance().RegisterPlugins(RIGEXEC_SCHEMA_RESOURCE_DIR);
    TestEnabledFollowsConnection();
    TestEnabledOverride();
    TestEnabledRefusesOtherTypes();
    TestEnabledAsksForFinal();
    for (const bool mush : {false, true}) {
        g_mush = mush;
        TestThreeMeshesOnOneSwitch();
    }
    TestVisibilityReachesHydra();
    if (failures) {
        std::printf("%d failures\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
