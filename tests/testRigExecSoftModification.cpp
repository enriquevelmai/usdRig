// A soft modification from a sphere weight and three matrix movers (docs/
// concepts/soft-modification.md): against values recorded from Maya, and the
// same chain after a skin with the GPU deform mode asked for.
#include "rigExec/api/rigEvaluator.h"
#include "rigExecGpu/gpuRunner.h"
#include "opRunners/geometryOpRunner.h"

#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/vec3d.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/plug/registry.h"
#include "pxr/base/ts/spline.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/stage.h"

#include "rigExecFrameRead.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace rigExec;
using rigExecTest::ReadFrame;

PXR_NAMESPACE_USING_DIRECTIVE

#include "softModReferenceFixtures.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,        \
                         __LINE__, #cond);                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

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

const SdfPath kRig("/Asset/Rig");
const SdfPath kPoints("/Asset/Geom/Mesh.points");

VtVec3fArray
PointsOf(const RigExecRigPose &pose, const SdfPath &path)
{
    const auto found = ReadFrame(pose).movedProperties.find(path);
    if (!pose.valid || found == ReadFrame(pose).movedProperties.end() ||
        !found->second.IsHolding<VtVec3fArray>())
        return VtVec3fArray();
    return found->second.UncheckedGet<VtVec3fArray>();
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

void
SetAvars(const UsdPrim &prim, const char *const names[3], const GfVec3d &value)
{
    for (int axis = 0; axis < 3; ++axis)
        prim.GetAttribute(TfToken(std::string("avars:") + names[axis]))
            .Set(value[axis]);
}

constexpr const char *kTranslate[3] = {"tx", "ty", "tz"};
constexpr const char *kRotate[3] = {"rx", "ry", "rz"};
constexpr const char *kScale[3] = {"sx", "sy", "sz"};

// The setup of the concept page, with no skin: the falloff is measured on the
// authored points.
UsdStageRefPtr
MakeSoftModRig(const SoftModReferenceFixture &fixture)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->DefinePrim(SdfPath("/Asset"), TfToken("Scope"));
    stage->DefinePrim(kRig, TfToken("RigExecRoot"));
    const std::vector<GfVec3f> input = SoftModReferenceInput();
    stage->DefinePrim(kPoints.GetPrimPath(), TfToken("Mesh"))
        .GetAttribute(TfToken("points"))
        .Set(VtVec3fArray(input.begin(), input.end()));

    const SdfPath basePath = kRig.AppendChild(TfToken("Base"));
    const UsdPrim base = stage->DefinePrim(basePath, TfToken("RigExecControl"));
    base.GetAttribute(TfToken("rest:space"))
        .Set(GfMatrix4d(SoftModReferenceBase));
    SetAvars(base, kTranslate, fixture.baseTranslate);
    SetAvars(base, kRotate, fixture.baseRotate);
    const GfMatrix4d pivot =
        GfMatrix4d(1.0).SetTranslate(SoftModReferencePivot);
    const auto control = [&](const char *name) {
        const UsdPrim prim = stage->DefinePrim(
            basePath.AppendChild(TfToken(name)), TfToken("RigExecControl"));
        prim.GetAttribute(TfToken("rest:space")).Set(pivot);
        return prim;
    };
    const UsdPrim handle = control("Handle");
    SetAvars(handle, kTranslate, fixture.translate);
    SetAvars(handle, kRotate, fixture.rotate);
    SetAvars(handle, kScale, fixture.scale);

    const SdfPath weightPath = kRig.AppendChild(TfToken("Falloff"));
    const UsdPrim weight =
        stage->DefinePrim(weightPath, TfToken("RigExecSphereWeight"));
    weight.GetAttribute(TfToken("rest:space"))
        .Set(GfMatrix4d(1.0).SetTranslate(GfVec3d(fixture.centre)));
    weight.GetRelationship(TfToken("rigExec:weightTarget"))
        .SetTargets({kPoints});
    weight.GetAttribute(TfToken("inputs:falloffMin")).Set(0.0f);
    weight.GetAttribute(TfToken("inputs:falloffMax")).Set(fixture.radius);
    weight.GetAttribute(TfToken("rigExec:falloffProfile"))
        .Set(TfToken("curve"));
    TsSpline ramp(TfType::Find<float>());
    for (const double at : {0.0, 1.0}) {
        TsKnot knot(TfType::Find<float>());
        knot.SetTime(at);
        knot.SetValue(float(at));
        knot.SetNextInterpolation(TsInterpCurve);
        knot.SetPreTanWidth(1.0 / 3.0);
        knot.SetPostTanWidth(1.0 / 3.0);
        knot.SetPreTanSlope(0.5f);
        knot.SetPostTanSlope(0.5f);
        ramp.SetKnot(knot);
    }
    CHECK(weight.GetAttribute(TfToken("rigExec:falloffCurve")).SetSpline(ramp));

    // Siblings run bottom to top: Scale, Rotate, Translate.
    const bool moved = fixture.baseTranslate != GfVec3d(0.0) ||
                       fixture.baseRotate != GfVec3d(0.0);
    const auto part = [&](const char *name, const char *const channels[3],
                          const char *blend) {
        const UsdPrim frame =
            control((std::string("Handle") + name).c_str());
        for (int axis = 0; axis < 3; ++axis) {
            const TfToken avar(std::string("avars:") + channels[axis]);
            frame.GetAttribute(avar).AddConnection(
                handle.GetPath().AppendProperty(avar));
        }
        const UsdPrim mover =
            stage->DefinePrim(kRig.AppendChild(TfToken(
                                  std::string("SoftMod") + name)),
                              TfToken("RigExecMatrixMover"));
        mover.ApplyAPI(TfToken("RigExecMoverAPI"));
        mover.GetRelationship(TfToken("rigExec:moves")).SetTargets({kPoints});
        const UsdRelationship transform =
            mover.GetRelationship(TfToken("rigExec:transform"));
        transform.SetTargets({frame.GetPath()});
        transform.SetMetadata(TfToken("rigExecReadPhase"),
                              std::string("final"));
        mover.GetRelationship(TfToken("rigExec:transformSpace"))
            .SetTargets({basePath});
        mover.GetRelationship(TfToken("rigExec:weightObject"))
            .SetTargets({weightPath});
        mover.GetAttribute(TfToken("rigExec:weightBlend")).Set(TfToken(blend));
        if (moved) {
            mover.GetAttribute(TfToken("rigExec:pointFrame"))
                .Set(TfToken("posed"));
            mover.GetRelationship(TfToken("rigExec:space"))
                .SetTargets({basePath});
        }
    };
    part("Translate", kTranslate, "linear");
    part("Rotate", kRotate, "radial");
    part("Scale", kScale, "linear");
    return stage;
}

// Every recorded case, to a thousandth of a unit on points that move up to 86
// units, some 180 units from the origin: the profile is a table of 257.
void
TestAgainstRecordedValues()
{
    constexpr float kTolerance = 1e-3f;
    for (const SoftModReferenceFixture &fixture : SoftModReferenceFixtures()) {
        UsdStageRefPtr stage = MakeSoftModRig(fixture);
        RigExecRigEvaluator evaluator(stage, kRig);
        CHECK(evaluator.Compile());
        const VtVec3fArray got =
            PointsOf(evaluator.Evaluate(UsdTimeCode(1.0)), kPoints);
        const VtVec3fArray want(fixture.expected.begin(),
                                fixture.expected.end());
        const float worst = Farthest(got, want);
        std::printf("soft modification, %s: %.3g from the recorded values\n",
                    fixture.name, worst);
        CHECK(worst <= kTolerance);
    }
}

// The example stage, a skin before the soft modification and the field
// measured on what the skin leaves: the chain agrees with itself when the
// device is asked for, wherever it ends up running.
void
TestAfterSkinWithDeviceAsked(const std::string &example)
{
    const SdfPath rig("/SoftModAsset/Rig"), points("/SoftModAsset/Geom/Board.points");
    UsdStageRefPtr stage = UsdStage::Open(example);
    CHECK(stage);
    if (!stage)
        return;
    RigExecRigEvaluator cpu(stage, rig);
    CHECK(cpu.Compile());
    RigExecGpuRegisterDeformRunner();
    SetEnv("RIGEXEC_GPU_DEFORM", "readback");
    RigExecRigEvaluator device(stage, rig);
    CHECK(device.Compile());
    SetEnv("RIGEXEC_GPU_DEFORM", nullptr);
    float worst = 0.0f, moved = 0.0f;
    const VtVec3fArray rest = PointsOf(cpu.Evaluate(UsdTimeCode(1001.0)), points);
    for (const double t : {1001.0, 1006.0, 1012.0, 1020.0}) {
        const VtVec3fArray a = PointsOf(cpu.Evaluate(UsdTimeCode(t)), points);
        const VtVec3fArray b = PointsOf(device.Evaluate(UsdTimeCode(t)), points);
        worst = std::max(worst, Farthest(a, b));
        moved = std::max(moved, Farthest(a, rest));
    }
    std::printf("soft modification after a skin: device asked vs CPU %.3g, "
                "moved %.3g\n",
                worst, moved);
    CHECK(worst <= 1e-5f);
    CHECK(moved > 0.1f);
}

} // namespace

int
main(int argc, char **argv)
{
    std::string error;
    if (argc < 2 || !RigExecLoadGeometryOpCore(&error)) {
        std::fprintf(stderr, "%s\n",
                     argc < 2 ? "usage: testRigExecSoftModification example"
                              : error.c_str());
        return 1;
    }
    PlugRegistry::GetInstance().RegisterPlugins(RIGEXEC_SCHEMA_RESOURCE_DIR);
    TestAgainstRecordedValues();
    TestAfterSkinWithDeviceAsked(argv[1]);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
