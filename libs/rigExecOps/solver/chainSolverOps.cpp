#include "rigExecOps/solver/chainSolverOps.h"

#include "rigExecOps/authoring.h"
#include "rigExecOps/fieldIo.h"
#include "rigExecOps/internalOps.h"
#include "rigExecOps/opIo.h"
#include "rigExecMath/chainSolverKernel.h"
#include "rigExecRigTypes/rigTypes.h"
#include "rigExecMath/dualQuatMath.h"
#include "rigExecMath/real.h"
#include "rigExecSchema/schemaNames.h"

#include <array>
#include <cmath>
#include <iterator>
#include <string>
#include <vector>

namespace rigExecOps {

RIGEXEC_DEFINE_OP_HANDLE(FkChain)
RIGEXEC_DEFINE_OP_HANDLE(TwoBoneIk)

RIGEXEC_DEFINE_PORT_HANDLE(FkChainControls)
RIGEXEC_DEFINE_PORT_HANDLE(FkChainOutRests)
RIGEXEC_DEFINE_PORT_HANDLE(FkChainOut)

RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkRoot)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkEffector)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkPole)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkRests)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkSpace)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkBend)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkUpperOffset)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkLowerOffset)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkStretch)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkSoftness)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkPin)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkUpperScale)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkLowerScale)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkSoftDistance)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkTwist)
RIGEXEC_DEFINE_PORT_HANDLE(TwoBoneIkOut)

RIGEXEC_DEFINE_OP_HANDLE(SpringIk)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkRoot)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkEffector)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkPole)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkRests)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkSpace)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkBias)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkBendWeights)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkTwist)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkMaxReach)
RIGEXEC_DEFINE_PORT_HANDLE(SpringIkOut)

RIGEXEC_DEFINE_OP_HANDLE(FkJointGroups)
RIGEXEC_DEFINE_PORT_HANDLE(FkJointGroupsIn)
RIGEXEC_DEFINE_PORT_HANDLE(FkJointGroupsSelectors)
RIGEXEC_DEFINE_PORT_HANDLE(FkJointGroupsStart)
RIGEXEC_DEFINE_PORT_HANDLE(FkJointGroupsStartRest)
RIGEXEC_DEFINE_PORT_HANDLE(FkJointGroupsOut)

namespace {

using rigExec::RigExecOpBatch;
using rigExec::RigExecOpIo;
using rigExecRig::PointFrame;
using rigExecRig::PointFrameArray;
using rigExecRig::PointLandmarks;
using rigExecStd::Mat4r;
using rigExecStd::RigExecArray;
using rigExecStd::Vec3f;
using rigExecStd::Vec3r;
using Landmarks = RigExecArray<PointLandmarks>;
using namespace opIo;
using namespace fieldIo;

/// FkChain's declared fields, in saved order.
enum FkField : uint32_t { kParentCount, kParents, kScaleSegments };
/// TwoBoneIk's.
enum IkField : uint32_t { kSoftDistancePolicy, kIkScaleSegments, kCalibration };
/// FkJointGroups'.
enum GroupField : uint32_t {
    kJointBegin,
    kParentListCount,
    kParentList,
    kGroupCount,
    kGroupBegins,
    kGroupSizeCount,
    kGroupSizes,
    kGroupFlagCount,
    kGroupEnabled,
    kMemberCount,
    kMembers
};

struct Element {
    PointLandmarks restPoints;
    PointLandmarks posePoints;
    PointLandmarks outRestPoints;
    bool hasOutRest = false;
    int parentIndex = -1;
};

/// FkChain's op state: the kernel's elements and accumulated maps.
struct FkScratch {
    std::vector<Element> elements;
    std::vector<rigExec::RigExecDualQuatMath<Vec3f, Vec3r>::Mat4> accumulated;
};

/// FkJointGroups' op state.
struct GroupScratch {
    std::vector<rigExec::RigExecJointGroup> groups;
    std::vector<int32_t> slots;
    std::vector<uint8_t> active;
};

struct IkParams {
    rigExec::RigExecReal upperLength = 1.0;
    rigExec::RigExecReal lowerLength = 1.0;
    rigExec::RigExecReal stretch = 1.0;
    rigExec::RigExecReal softness = 0.0;
    rigExec::RigExecReal preferredBendRadians = 0.0;
    bool softDistancePolicy = false;
    rigExec::RigExecLimbStretch limb;
    rigExec::RigExecReal twistRadians = 0.0;
    bool scaleSegments = false;
    Mat4r space = Mat4r(1.0);
};

bool
CheckFkChain(const rigExec::RigExecOpCheck &check, std::string *error)
{
    const auto parents = ListAt<int32_t>(check.batch, kParents, check.k);
    const size_t n = parents.Size();
    for (size_t i = 0; i < n; ++i)
        if (parents[i] >= int(i) || parents[i] < -1)
            return Fail(error, "FkChain", "parents must come first");
    if (const PointFrameArray *controls =
            CheckValue<PointFrameArray>(check, FkChainControls()))
        if (controls->frames.Size() != n || controls->rests.Size() != n)
            return Fail(error, "FkChain",
                        "needs one rest and one parent index per control");
    if (Fed(check, FkChainOutRests()) &&
        !SameCount(CheckElements(check, FkChainOutRests()), n))
        return Fail(error, "FkChain", "needs one output rest per control");
    return true;
}

bool
CheckTwoBoneIk(const rigExec::RigExecOpCheck &check, std::string *error)
{
    if (!SameCount(CheckElements(check, TwoBoneIkRests()), 3))
        return Fail(error, "TwoBoneIk", "needs three joint rests");
    return true;
}

bool
FkChainOne(const RigExecOpBatch &batch, size_t k, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    const auto parents = ListAt<int32_t>(batch, kParents, k);
    const PointFrameArray &controls =
        *In<PointFrameArray>(io, FkChainControls());
    const Landmarks *outRests = In<Landmarks>(io, FkChainOutRests());
    const size_t n = controls.frames.Size();
    if (controls.rests.Size() != n || parents.Size() != n)
        return Fail(error, "FkChain",
                    "needs one rest and one parent index per control");
    if (outRests && outRests->Size() != n)
        return Fail(error, "FkChain", "needs one output rest per control");
    auto &scratch =
        *static_cast<FkScratch *>(rigExec::RigExecBatchState(batch, k));
    std::vector<Element> &elements = scratch.elements;
    elements.resize(n);
    scratch.accumulated.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int parent = parents[i];
        if (parent >= int(i) || parent < -1)
            return Fail(error, "FkChain", "parents must come first");
        Element &e = elements[i];
        e.restPoints = controls.rests[i];
        e.posePoints = controls.frames[i].points;
        e.hasOutRest = outRests != nullptr;
        if (outRests)
            e.outRestPoints = (*outRests)[i];
        e.parentIndex = parent;
    }
    PointFrameArray &out = Out<PointFrameArray>(io, FkChainOut());
    out.frames.Resize(n);
    rigExec::RigExecSolveFkChainKernel<Vec3f, Vec3r>(
        elements.data(), n, scratch.accumulated.data(), out.frames.Data());
    if (FlagAt(batch, kScaleSegments, k))
        rigExec::RigExecScaleFkSegmentsKernel<Vec3r>(elements.data(), n,
                                                     out.frames.Data(), n);
    out.rests = outRests ? *outRests : controls.rests;
    return true;
}

bool
RunFkChain(const RigExecOpBatch &batch, size_t *failed, std::string *error)
{
    return EachInstance(batch, failed,
                        [&](size_t k) { return FkChainOne(batch, k, error); });
}

bool
TwoBoneIkOne(const RigExecOpBatch &batch, size_t k, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    TwoBoneIkPayload p;
    p.softDistancePolicy = FlagAt(batch, kSoftDistancePolicy, k);
    p.scaleSegments = FlagAt(batch, kIkScaleSegments, k);
    p.scaleCalibration = ValueAt<rigExec::RigExecReal>(batch, kCalibration, k);
    const Landmarks &restList = *In<Landmarks>(io, TwoBoneIkRests());
    if (restList.Size() != 3)
        return Fail(error, "TwoBoneIk", "needs three joint rests");
    const std::array<PointLandmarks, 3> rests = {restList[0], restList[1],
                                                 restList[2]};
    IkParams params;
    params.space = InOr(io, TwoBoneIkSpace(), Mat4r(1.0));
    params.preferredBendRadians =
        InOr(io, TwoBoneIkBend(), rigExec::RigExecReal(0.0));
    params.stretch = rigExec::RigExecReal(InOr(io, TwoBoneIkStretch(), 1.0f));
    params.softness = rigExec::RigExecReal(InOr(io, TwoBoneIkSoftness(), 0.0f));
    params.softDistancePolicy = p.softDistancePolicy;
    params.scaleSegments = p.scaleSegments;
    rigExec::RigExecTwoBoneIkLengthsKernel(
        rests, params.space,
        InOr(io, TwoBoneIkUpperOffset(), rigExec::RigExecReal(0.0)),
        InOr(io, TwoBoneIkLowerOffset(), rigExec::RigExecReal(0.0)),
        &params.upperLength, &params.lowerLength);
    // RigExecSetTwoBoneLimbParams.
    params.limb.stretch = params.stretch;
    params.limb.pin = rigExec::RigExecReal(InOr(io, TwoBoneIkPin(), 0.0f));
    params.limb.upperScale =
        InOr(io, TwoBoneIkUpperScale(), rigExec::RigExecReal(1.0));
    params.limb.lowerScale =
        InOr(io, TwoBoneIkLowerScale(), rigExec::RigExecReal(1.0));
    params.limb.scaleCalibration = p.scaleCalibration;
    params.limb.softDistance =
        rigExec::RigExecReal(InOr(io, TwoBoneIkSoftDistance(), 0.0f)) *
        rigExec::RigExecTwoBoneIkSpaceFactorKernel(rests, params.space);
    params.twistRadians =
        rigExec::RigExecReal(InOr(io, TwoBoneIkTwist(), 0.0f)) *
        rigExec::RigExecScratchAcos(-rigExec::RigExecReal(1.0)) /
        rigExec::RigExecReal(180.0);
    const auto frames = rigExec::RigExecSolveTwoBoneIkKernel<Vec3f, Vec3r>(
        *In<PointFrame>(io, TwoBoneIkRoot()),
        *In<PointFrame>(io, TwoBoneIkEffector()),
        *In<PointFrame>(io, TwoBoneIkPole()), rests, params);
    PointFrameArray &out = Out<PointFrameArray>(io, TwoBoneIkOut());
    out.frames.Assign(frames.data(), frames.size());
    out.rests = restList;
    return true;
}

bool
RunTwoBoneIk(const RigExecOpBatch &batch, size_t *failed, std::string *error)
{
    return EachInstance(
        batch, failed, [&](size_t k) { return TwoBoneIkOne(batch, k, error); });
}

bool
CheckSpringIk(const rigExec::RigExecOpCheck &check, std::string *error)
{
    if (CheckElements(check, SpringIkRests()) < 4)
        return Fail(error, "SpringIk", "needs four joint rests or more");
    return true;
}

bool
SpringIkOne(const RigExecOpBatch &batch, size_t k, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    const Landmarks &restList = *In<Landmarks>(io, SpringIkRests());
    if (restList.Size() < 4)
        return Fail(error, "SpringIk", "needs four joint rests or more");
    const auto *weights =
        In<RigExecArray<rigExec::RigExecReal>>(io, SpringIkBendWeights());
    std::vector<PointFrame> frames(restList.Size());
    rigExec::RigExecSolveSpringIkKernel(
        *In<PointFrame>(io, SpringIkRoot()),
        *In<PointFrame>(io, SpringIkEffector()),
        In<PointFrame>(io, SpringIkPole()), restList.Data(), restList.Size(),
        InOr(io, SpringIkSpace(), Mat4r(1.0)),
        weights ? weights->Data() : nullptr, weights ? weights->Size() : 0,
        rigExec::RigExecReal(InOr(io, SpringIkBias(), 0.5f)),
        rigExec::RigExecReal(InOr(io, SpringIkMaxReach(), 1.0f)),
        rigExec::RigExecReal(InOr(io, SpringIkTwist(), 0.0f)) *
            rigExec::RigExecScratchAcos(-rigExec::RigExecReal(1.0)) /
            rigExec::RigExecReal(180.0),
        frames.data());
    PointFrameArray &out = Out<PointFrameArray>(io, SpringIkOut());
    out.frames.Assign(frames.data(), frames.size());
    out.rests = restList;
    return true;
}

bool
RunSpringIk(const RigExecOpBatch &batch, size_t *failed, std::string *error)
{
    return EachInstance(batch, failed,
                        [&](size_t k) { return SpringIkOne(batch, k, error); });
}

/// FkJointGroups' groups and members, from the payload columns; false when
/// a group's members are not in the member list.
bool
GroupsAt(const RigExecOpBatch &batch, size_t k,
         std::vector<rigExec::RigExecJointGroup> *groups)
{
    const auto begins = ListAt<uint32_t>(batch, kGroupBegins, k);
    const auto sizes = ListAt<uint32_t>(batch, kGroupSizes, k);
    const auto enabled = ListAt<uint8_t>(batch, kGroupEnabled, k);
    const size_t members = ListAt<int32_t>(batch, kMembers, k).Size();
    if (sizes.Size() != begins.Size() || enabled.Size() != begins.Size())
        return false;
    groups->resize(begins.Size());
    for (size_t g = 0; g < begins.Size(); ++g) {
        if (begins[g] > members || sizes[g] > members - begins[g])
            return false;
        (*groups)[g] = {begins[g], sizes[g], enabled[g] != 0};
    }
    return true;
}

bool
CheckFkJointGroups(const rigExec::RigExecOpCheck &check, std::string *error)
{
    std::vector<rigExec::RigExecJointGroup> groups;
    if (!GroupsAt(check.batch, check.k, &groups))
        return Fail(error, "FkJointGroups",
                    "needs each group's members inside the member list");
    const int begin = ValueAt<int32_t>(check.batch, kJointBegin, check.k);
    const size_t joints =
        ListAt<int32_t>(check.batch, kParentList, check.k).Size();
    if (begin < 0)
        return Fail(error, "FkJointGroups", "needs a joint begin of 0 or more");
    if (!SameCount(CheckElements(check, FkJointGroupsSelectors()),
                   groups.size()))
        return Fail(error, "FkJointGroups", "needs one selector per group");
    if (Fed(check, FkJointGroupsStart()) !=
        Fed(check, FkJointGroupsStartRest()))
        return Fail(error, "FkJointGroups",
                    "needs the start frame and its rest together");
    if (const PointFrameArray *in =
            CheckValue<PointFrameArray>(check, FkJointGroupsIn()))
        if (in->frames.Size() != size_t(begin) + joints ||
            in->rests.Size() != in->frames.Size())
            return Fail(error, "FkJointGroups",
                        "needs one frame and rest per joint after the begin");
    return true;
}

bool
FkJointGroupsOne(const RigExecOpBatch &batch, size_t k, std::string *error)
{
    const RigExecOpIo io = rigExec::RigExecBatchInstance(batch, k);
    auto &scratch =
        *static_cast<GroupScratch *>(rigExec::RigExecBatchState(batch, k));
    std::vector<rigExec::RigExecJointGroup> &groups = scratch.groups;
    if (!GroupsAt(batch, k, &groups))
        return Fail(error, "FkJointGroups",
                    "needs each group's members inside the member list");
    const size_t begin = size_t(ValueAt<int32_t>(batch, kJointBegin, k));
    const auto parents = ListAt<int32_t>(batch, kParentList, k);
    const auto members = ListAt<int32_t>(batch, kMembers, k);
    const PointFrameArray &in = *In<PointFrameArray>(io, FkJointGroupsIn());
    const auto &selectors =
        *In<RigExecArray<rigExec::RigExecReal>>(io, FkJointGroupsSelectors());
    const size_t joints = parents.Size();
    if (in.frames.Size() != begin + joints || in.rests.Size() != begin + joints)
        return Fail(error, "FkJointGroups",
                    "needs one frame and rest per joint after the begin");
    if (selectors.Size() != groups.size())
        return Fail(error, "FkJointGroups", "needs one selector per group");
    const PointFrame *start = In<PointFrame>(io, FkJointGroupsStart());
    const PointLandmarks *startRest =
        In<PointLandmarks>(io, FkJointGroupsStartRest());
    scratch.slots.resize(groups.size());
    scratch.active.resize(joints);
    PointFrameArray &out = Out<PointFrameArray>(io, FkJointGroupsOut());
    out.frames.Assign(in.frames.Data(), in.frames.Size());
    rigExec::RigExecApplyFkJointGroupsKernel<Vec3f, Vec3r>(
        joints, [&](size_t i) { return parents[i]; }, groups.data(),
        groups.size(), members.begin(), selectors.Data(),
        start && startRest ? startRest : nullptr,
        start && startRest ? &start->points : nullptr,
        [&](size_t j) { return in.rests[begin + j]; }, scratch.slots.data(),
        scratch.active.data(), out.frames.Data() + begin, joints);
    out.rests = in.rests;
    return true;
}

bool
RunFkJointGroups(const RigExecOpBatch &batch, size_t *failed,
                 std::string *error)
{
    return EachInstance(batch, failed, [&](size_t k) {
        return FkJointGroupsOne(batch, k, error);
    });
}

} // namespace

namespace {

using rigExec::kRigExecPortInput;
using rigExec::kRigExecPortOptional;
using rigExec::kRigExecPortOutput;
constexpr uint32_t kOptional = kRigExecPortInput | kRigExecPortOptional;

namespace names = rigExec::SchemaAttrText;
namespace types = rigExec::SchemaTypeName;
using authoring::Authored;

constexpr rigExec::RigExecSchemaInfo kFkSchema =
    authoring::HandAuthored(types::RigExecFkChain);
constexpr rigExec::RigExecSchemaInfo kIkSchema =
    authoring::HandAuthored(types::RigExecTwoBoneIk);
constexpr rigExec::RigExecSchemaInfo kSpringSchema =
    authoring::HandAuthored(types::RigExecSpringIk);

const rigExec::RigExecReal kZeroD = 0.0;
const rigExec::RigExecReal kOneD = 1.0;
const float kZeroF = 0.0f;
const float kHalfF = 0.5f;
const float kOneF = 1.0f;
const rigExec::RigExecPropertyInfo kIkSpace =
    authoring::Relationship(names::rigExecSpace);
const rigExec::RigExecPropertyInfo kIkBend = authoring::WithType(
    authoring::Property(names::rigExecPreferredBendRadians, &kZeroD),
    authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kIkUpperOffset = authoring::WithType(
    authoring::Property(names::rigExecUpperLengthOffset, &kZeroD),
    authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kIkLowerOffset = authoring::WithType(
    authoring::Property(names::rigExecLowerLengthOffset, &kZeroD),
    authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kIkStretch =
    authoring::Property(names::inputsStretch, &kOneF);
const rigExec::RigExecPropertyInfo kIkSoftness =
    authoring::Property(names::inputsSoftness, &kZeroF);
const rigExec::RigExecPropertyInfo kIkPin =
    authoring::Property(names::inputsPin, &kZeroF);
const rigExec::RigExecPropertyInfo kIkUpperScale =
    authoring::WithType(authoring::Property(names::inputsUpperScale, &kOneD),
                        authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kIkLowerScale =
    authoring::WithType(authoring::Property(names::inputsLowerScale, &kOneD),
                        authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kIkSoftDistance =
    authoring::Property(names::inputsSoftDistance, &kZeroF);
const rigExec::RigExecPropertyInfo kIkTwist =
    authoring::Property(names::inputsTwist, &kZeroF);
const rigExec::RigExecPropertyInfo kIkCalibration = authoring::WithType(
    authoring::Uniform(names::rigExecScaleCalibration, &kZeroD),
    authoring::kRealAuthored);
const rigExec::RigExecPropertyInfo kSpringBias =
    authoring::Property(names::inputsBias, &kHalfF);
const rigExec::RigExecPropertyInfo kSpringMaxReach =
    authoring::Property(names::inputsMaxReach, &kOneF);

const rigExec::RigExecPortDesc kFkPorts[] = {
    {&FkChainControls(), &rigExecRig::PointFrameArrayType(), kRigExecPortInput,
     "controls"},
    {&FkChainOutRests(), &rigExecRig::PointLandmarksList(), kOptional,
     "outRests"},
    {&FkChainOut(), &rigExecRig::PointFrameArrayType(), kRigExecPortOutput,
     "out", rigExec::RigExecOutputBound::Input, &FkChainControls()},
};

const rigExec::RigExecPortDesc kIkPorts[] = {
    {&TwoBoneIkRoot(), &rigExecRig::PointFrameType(), kRigExecPortInput,
     "root"},
    {&TwoBoneIkEffector(), &rigExecRig::PointFrameType(), kRigExecPortInput,
     "effector"},
    {&TwoBoneIkPole(), &rigExecRig::PointFrameType(), kRigExecPortInput,
     "pole"},
    {&TwoBoneIkRests(), &rigExecRig::PointLandmarksList(), kRigExecPortInput,
     "rests"},
    Authored({&TwoBoneIkSpace(), &rigExecStd::Mat4rType(), kOptional, "space"},
             kIkSpace),
    Authored({&TwoBoneIkBend(), &rigExecStd::RealType(), kOptional,
              "preferredBendRadians"},
             kIkBend),
    Authored({&TwoBoneIkUpperOffset(), &rigExecStd::RealType(), kOptional,
              "upperLengthOffset"},
             kIkUpperOffset),
    Authored({&TwoBoneIkLowerOffset(), &rigExecStd::RealType(), kOptional,
              "lowerLengthOffset"},
             kIkLowerOffset),
    Authored(
        {&TwoBoneIkStretch(), &rigExecStd::FloatType(), kOptional, "stretch"},
        kIkStretch),
    Authored(
        {&TwoBoneIkSoftness(), &rigExecStd::FloatType(), kOptional, "softness"},
        kIkSoftness),
    Authored({&TwoBoneIkPin(), &rigExecStd::FloatType(), kOptional, "pin"},
             kIkPin),
    Authored({&TwoBoneIkUpperScale(), &rigExecStd::RealType(), kOptional,
              "upperScale"},
             kIkUpperScale),
    Authored({&TwoBoneIkLowerScale(), &rigExecStd::RealType(), kOptional,
              "lowerScale"},
             kIkLowerScale),
    Authored({&TwoBoneIkSoftDistance(), &rigExecStd::FloatType(), kOptional,
              "softDistance"},
             kIkSoftDistance),
    Authored({&TwoBoneIkTwist(), &rigExecStd::FloatType(), kOptional, "twist"},
             kIkTwist),
    {&TwoBoneIkOut(), &rigExecRig::PointFrameArrayType(), kRigExecPortOutput,
     "out", rigExec::RigExecOutputBound::Fixed, nullptr, nullptr,
     rigExec::kRigExecInvalidIndex, 3},
};

const rigExec::RigExecPortDesc kSpringPorts[] = {
    {&SpringIkRoot(), &rigExecRig::PointFrameType(), kRigExecPortInput, "root"},
    {&SpringIkEffector(), &rigExecRig::PointFrameType(), kRigExecPortInput,
     "effector"},
    {&SpringIkPole(), &rigExecRig::PointFrameType(), kOptional, "pole"},
    {&SpringIkRests(), &rigExecRig::PointLandmarksList(), kRigExecPortInput,
     "rests"},
    Authored({&SpringIkSpace(), &rigExecStd::Mat4rType(), kOptional, "space"},
             kIkSpace),
    Authored({&SpringIkBias(), &rigExecStd::FloatType(), kOptional, "bias"},
             kSpringBias),
    {&SpringIkBendWeights(), &rigExecStd::RealArray(), kOptional,
     "bendWeights"},
    Authored({&SpringIkTwist(), &rigExecStd::FloatType(), kOptional, "twist"},
             kIkTwist),
    Authored(
        {&SpringIkMaxReach(), &rigExecStd::FloatType(), kOptional, "maxReach"},
        kSpringMaxReach),
    {&SpringIkOut(), &rigExecRig::PointFrameArrayType(), kRigExecPortOutput,
     "out", rigExec::RigExecOutputBound::Input, &SpringIkRests()},
};

const rigExec::RigExecPortDesc kGroupPorts[] = {
    {&FkJointGroupsIn(), &rigExecRig::PointFrameArrayType(), kRigExecPortInput,
     "in"},
    {&FkJointGroupsSelectors(), &rigExecStd::RealArray(), kRigExecPortInput,
     "selectors"},
    {&FkJointGroupsStart(), &rigExecRig::PointFrameType(), kOptional, "start"},
    {&FkJointGroupsStartRest(), &rigExecRig::PointLandmarksType(), kOptional,
     "startRest"},
    {&FkJointGroupsOut(), &rigExecRig::PointFrameArrayType(),
     kRigExecPortOutput, "out", rigExec::RigExecOutputBound::Input,
     &FkJointGroupsIn()},
};

void
GroupValues(const void *payload, RigExecFieldValues &out)
{
    const auto &p = *static_cast<const FkJointGroupsPayload *>(payload);
    std::vector<uint32_t> begins, sizes;
    std::vector<uint8_t> enabled;
    for (const rigExec::RigExecJointGroup &g : p.groups) {
        begins.push_back(g.memberBegin);
        sizes.push_back(g.memberCount);
        enabled.push_back(g.enabled ? 1 : 0);
    }
    out.Set(kJointBegin, int32_t(p.jointBegin));
    SetList(out, kParentListCount, p.parents);
    SetList(out, kGroupCount, begins);
    SetList(out, kGroupSizeCount, sizes);
    SetList(out, kGroupFlagCount, enabled);
    SetList(out, kMemberCount, p.members);
}

const rigExec::RigExecFieldDesc kGroupFields[] = {
    Value("jointBegin", rigExecStd::IntType()),
    Count("parentCount"),
    Items("parents", rigExecStd::IntType(), kParentListCount),
    Count("groupCount"),
    Items("groupBegins", rigExecStd::UIntType(), kGroupCount),
    Count("groupSizeCount"),
    Items("groupSizes", rigExecStd::UIntType(), kGroupSizeCount),
    Count("groupFlagCount"),
    Items("groupEnabled", rigExecStd::BoolType(), kGroupFlagCount),
    Count("memberCount"),
    Items("members", rigExecStd::IntType(), kMemberCount),
};

const rigExec::RigExecOpDesc kGroups = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "FkJointGroups";
    d.schema = &internalOps::kFkJointGroups;
    d.ports = kGroupPorts;
    d.portCount = std::size(kGroupPorts);
    d.runBatch = &RunFkJointGroups;
    d.validate = &CheckFkJointGroups;
    d.state = StateOf<GroupScratch>();
    d.capabilities = rigExec::kRigExecOpBakeable;
    d.payloadFields = kGroupFields;
    d.payloadFieldCount = std::size(kGroupFields);
    d.payloadVersion = 1;
    d.payloadValues = &GroupValues;
    return d;
}();

void
FkValues(const void *payload, RigExecFieldValues &out)
{
    const auto &p = *static_cast<const FkChainPayload *>(payload);
    SetList(out, kParentCount, p.parentIndices);
    SetFlag(out, kScaleSegments, p.scaleSegments);
}

void
IkValues(const void *payload, RigExecFieldValues &out)
{
    const auto &p = *static_cast<const TwoBoneIkPayload *>(payload);
    SetFlag(out, kSoftDistancePolicy, p.softDistancePolicy);
    SetFlag(out, kIkScaleSegments, p.scaleSegments);
    out.Set(kCalibration, p.scaleCalibration);
}

const rigExec::RigExecFieldDesc kFkFields[] = {
    Count("parentCount"),
    Items("parentIndices", rigExecStd::IntType(), kParentCount),
    Flag("scaleSegments"),
};

const rigExec::RigExecFieldDesc kIkFields[] = {
    Flag("softDistancePolicy"),
    Flag("scaleSegments"),
    Authored(Value("scaleCalibration", rigExecStd::RealType()), kIkCalibration),
};

const rigExec::RigExecOpDesc kFk = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "FkChain";
    d.schema = &kFkSchema;
    d.ports = kFkPorts;
    d.portCount = std::size(kFkPorts);
    d.runBatch = &RunFkChain;
    d.validate = &CheckFkChain;
    d.state = StateOf<FkScratch>();
    d.capabilities = rigExec::kRigExecOpBakeable;
    d.payloadFields = kFkFields;
    d.payloadFieldCount = std::size(kFkFields);
    d.payloadVersion = 1;
    d.payloadValues = &FkValues;
    return d;
}();

const rigExec::RigExecOpDesc kIk = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "TwoBoneIk";
    d.schema = &kIkSchema;
    d.ports = kIkPorts;
    d.portCount = std::size(kIkPorts);
    d.runBatch = &RunTwoBoneIk;
    d.validate = &CheckTwoBoneIk;
    d.capabilities = rigExec::kRigExecOpBakeable;
    d.payloadFields = kIkFields;
    d.payloadFieldCount = std::size(kIkFields);
    d.payloadVersion = 1;
    d.payloadValues = &IkValues;
    return d;
}();

const rigExec::RigExecOpDesc kSpring = [] {
    rigExec::RigExecOpDesc d;
    d.nameSpace = "rig";
    d.name = "SpringIk";
    d.schema = &kSpringSchema;
    d.ports = kSpringPorts;
    d.portCount = std::size(kSpringPorts);
    d.runBatch = &RunSpringIk;
    d.validate = &CheckSpringIk;
    d.capabilities = rigExec::kRigExecOpBakeable;
    return d;
}();

} // namespace

void
RegisterChainSolverOps(rigExec::RigExecOpRegistrar &registrar)
{
    registrar.Add(FkChain(), kFk);
    registrar.Add(TwoBoneIk(), kIk);
    registrar.Add(SpringIk(), kSpring);
    registrar.Add(FkJointGroups(), kGroups);
}

} // namespace rigExecOps
