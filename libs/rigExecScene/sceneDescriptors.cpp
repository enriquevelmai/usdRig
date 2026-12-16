#include "sceneDescriptors.h"
#include "usdSceneAccess.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/api/moverRegistry.h"
#include "rigExec/api/parallel.h"
#include "rigExecSchema/schemaTokens.h"
#include "pxr/base/vt/types.h"
#include "pxr/base/work/loops.h"
#include "pxr/usd/usd/schemaRegistry.h"
#include "pxr/usd/usdGeom/pointBased.h"
#include "pxr/usd/usdGeom/xformable.h"
#include <algorithm>
#include <set>
#include "pxr/base/tf/staticTokens.h"

namespace rigExec {
TF_DEFINE_PRIVATE_TOKENS(_tokens,
    ((rigExecJoints, SchemaAttrText::rigExecJoints))
    ((rigExecJointElements, SchemaAttrText::rigExecJointElements))
    ((rigExecPrimvarName, SchemaAttrText::rigExecPrimvarName))
    ((rigExecShaderPrimvar, SchemaAttrText::rigExecShaderPrimvar))
    ((rigExecShaderDialPrimvar, SchemaAttrText::rigExecShaderDialPrimvar))
    (eyeProjector)
);
namespace {
bool
Fail(std::string *error, const std::string &message)
{
    if (error)
        *error = message;
    return false;
}
RigExecSceneDomain
Domain(const TfToken &type)
{
    const std::string name = type.GetString();
    if (const auto *handler = RigExecFindMoverHandler(type))
        if (handler->resolveOp(TfToken()) == RigExecRevisionOp::External &&
            handler->domain == RigExecMoverDomain::Points)
            return RigExecSceneDomain::GeometryMover;
    if (name == SchemaTypeName::RigExecControl ||
        name == SchemaTypeName::RigExecJoint)
        return RigExecSceneDomain::Provider;
    if (name == SchemaTypeName::RigExecFkChain ||
        name == SchemaTypeName::RigExecTwoBoneIk ||
        name == SchemaTypeName::RigExecBlendPointFrames ||
        name == SchemaTypeName::RigExecTwistDistribution ||
        name == SchemaTypeName::RigExecRibbon ||
        name == SchemaTypeName::RigExecSplineIk)
        return RigExecSceneDomain::Solver;
    if (name == SchemaTypeName::RigExecSkeleton2d)
        return RigExecSceneDomain::Solver;
    if (name == SchemaTypeName::RigExecFloatMathMover ||
        name == SchemaTypeName::RigExecVec3fMathMover ||
        name == SchemaTypeName::RigExecMatrixMathMover)
        return RigExecSceneDomain::PropertyMover;
    if (name == SchemaTypeName::RigExecAutoClavicle)
        return RigExecSceneDomain::AutoClavicle;
    if (name == SchemaTypeName::RigExecSpaceSwitch)
        return RigExecSceneDomain::SpaceSwitch;
    if (name == SchemaTypeName::RigExecPoseInterpolator ||
        name == SchemaTypeName::RigExecAnimatedMaps)
        return RigExecSceneDomain::PoseInterpolator;
    if (name == SchemaTypeName::RigExecSurfaceProjector)
        return RigExecSceneDomain::GeometryMover;
    if (name.rfind(SchemaNamePrefix::type, 0) == 0 &&
        UsdSchemaRegistry::GetTypeFromSchemaTypeName(type).IsUnknown()) {
        for (const auto &handler : RigExecMoverHandlers())
            for (const auto &schema : handler.sceneDataSchemas)
                if (name == schema)
                    return RigExecSceneDomain::Data;
        return RigExecSceneDomain::UnknownRigExec;
    }
    if (name.size() >= 10 &&
        name.compare(name.size() - 10, 10, "Constraint") == 0)
        return RigExecSceneDomain::Constraint;
    if (name.size() >= 6 && name.compare(name.size() - 6, 6, "Weight") == 0)
        return RigExecSceneDomain::Weight;
    if (name.size() >= 5 && name.compare(name.size() - 5, 5, "Mover") == 0)
        return RigExecSceneDomain::GeometryMover;
    if (name.rfind(SchemaNamePrefix::type, 0) != 0 ||
        name == SchemaTypeName::RigExecRoot ||
        name == SchemaTypeName::RigExecAnimLayer ||
        name == SchemaTypeName::RigExecBlendInput ||
        name == SchemaTypeName::RigExecBlendSample ||
        name == SchemaTypeName::RigExecPose ||
        name == SchemaTypeName::RigExecMlOutput ||
        name == SchemaTypeName::RigExecAnimatedMap ||
        name.rfind(SchemaTypeName::RigExecPicker, 0) == 0 ||
        name.rfind(SchemaNamePrefix::touchType, 0) == 0)
        return RigExecSceneDomain::Data;
    for (const auto &handler : RigExecMoverHandlers())
        for (const auto &schema : handler.sceneDataSchemas)
            if (name == schema)
                return RigExecSceneDomain::Data;
    return RigExecSceneDomain::UnknownRigExec;
}
bool
Phase(const VtDictionary &metadata, TfToken *phase, std::string *error,
      const SdfPath &path)
{
    *phase = RigExecSceneBasePhase;
    const auto found = metadata.find("rigExecReadPhase");
    if (found == metadata.end() || found->second.IsEmpty())
        return true;
    if (found->second.IsHolding<std::string>()) {
        // An authored string: parsed, then its phase's token chosen.
        const auto &text = found->second.UncheckedGet<std::string>();
        RigExecReadPhase parsed;
        std::string why;
        if (!RigExecParseReadPhase(text, &parsed, &why))
            return Fail(error, "invalid rigExecReadPhase: " + path.GetString() +
                                   ": " + why);
        *phase = text.empty() || parsed.kind == RigExecReadPhaseKind::Base
                     ? RigExecSceneBasePhase
                 : parsed.kind == RigExecReadPhaseKind::Preceding
                     ? RigExecScenePrecedingPhase
                 : parsed.kind == RigExecReadPhaseKind::Final
                     ? RigExecSceneFinalPhase
                     : parsed.prim.GetAsToken();
        return true;
    }
    if (found->second.IsHolding<TfToken>())
        *phase = found->second.UncheckedGet<TfToken>();
    else
        return Fail(error,
                    "invalid rigExecReadPhase type: " + path.GetString());
    RigExecReadPhase parsed;
    std::string why;
    if (!RigExecParseReadPhase(phase->GetString(), &parsed, &why))
        return Fail(error, "invalid rigExecReadPhase: " + path.GetString() +
                               ": " + why);
    if (phase->IsEmpty())
        *phase = RigExecSceneBasePhase;
    return true;
}
bool
Expression(const RigExecSceneDescriptors &scene, const SdfPath &path)
{
    const auto node = scene.nodes.find(path.GetPrimPath());
    if (node == scene.nodes.end())
        return false;
    const auto type = node->second.fact.type;
    if (node->second.domain != RigExecSceneDomain::Provider &&
        type != SchemaType::RigExecSphereWeight &&
        type != SchemaType::RigExecPlaneWeight &&
        type != SchemaType::RigExecCurveWeight)
        return false;
    const auto name = path.GetNameToken();
    return name == SchemaAttr::defaultSpace ||
           name == SchemaAttr::avarsDefaultSpace ||
           name == SchemaAttr::posedDefaultSpace ||
           name == SchemaAttr::parentSpace ||
           name == SchemaAttr::parentDefaultSpace;
}
bool
Forward(const RigExecSceneDescriptors &scene, const SdfPath &path,
        std::set<SdfPath> *visiting, SdfPathVector *targets, std::string *error)
{
    const auto relation = scene.relationships.find(path);
    if (relation == scene.relationships.end()) {
        targets->push_back(path);
        return true;
    }
    if (!visiting->insert(path).second)
        return Fail(error,
                    "relationship forwarding cycle: " + path.GetString());
    for (const auto &target : relation->second.fact.targets)
        if (!Forward(scene, target, visiting, targets, error))
            return false;
    visiting->erase(path);
    return true;
}
RigExecSceneInput
Input(const RigExecSceneDescriptors &scene, const SdfPath &path,
      size_t identity)
{
    RigExecSceneInput result;
    const auto first = scene.attributes.find(path);
    if (first == scene.attributes.end())
        return result;
    result.raw = first->second.inputs[identity].raw;
    result.rawBlocked = first->second.inputs[identity].rawBlocked;
    SdfPath current = path;
    std::set<SdfPath> visited;
    while (visited.insert(current).second) {
        result.hops.push_back(current);
        result.source = current;
        const auto attr = scene.attributes.find(current);
        const auto prim = scene.nodes.find(current.GetPrimPath());
        if (attr == scene.attributes.end() || prim == scene.nodes.end() ||
            !prim->second.fact.active)
            return result;
        if (Expression(scene, current)) {
            result.state = RigExecSceneInputState::Computed;
            return result;
        }
        const auto &connections = attr->second.fact.connections;
        if (connections.size() == 1) {
            const auto input = scene.attributes.find(connections.front());
            const auto provider =
                scene.nodes.find(connections.front().GetPrimPath());
            if (input != scene.attributes.end() &&
                provider != scene.nodes.end() && provider->second.fact.active &&
                input->second.fact.type.GetType() ==
                    attr->second.fact.type.GetType()) {
                current = connections.front();
                continue;
            }
        }
        if (connections.size() > 1 && attr->second.fact.type.IsArray() &&
            prim->second.fact.type.GetString().rfind(SchemaNamePrefix::type,
                                                     0) == 0) {
            result.state = RigExecSceneInputState::Computed;
            return result;
        }
        result.resolved = attr->second.inputs[identity].raw;
        result.resolvedBlocked = attr->second.inputs[identity].rawBlocked;
        result.state = result.resolved.IsEmpty() ? RigExecSceneInputState::Empty
                       : current == path         ? RigExecSceneInputState::Raw
                                         : RigExecSceneInputState::Connected;
        return result;
    }
    result.state = RigExecSceneInputState::Cycle;
    return result;
}
/// One prim's facts as the capture reads them, before they are filed.
struct PrimCapture {
    RigExecSceneNodeDescriptor node;
    /// One per node.attributes and node.relationships entry, in order.
    std::vector<RigExecSceneAttributeDescriptor> attributes;
    std::vector<RigExecSceneRelationshipDescriptor> relationships;
    bool captured = false;
    std::string error;
};
void
CapturePrim(const RigExecSceneAccess &source, const RigExecUsdSceneAccess *usd,
            const SdfPath &path, const std::vector<UsdTimeCode> &identities,
            PrimCapture *capture)
{
    RigExecSceneNodeDescriptor &node = capture->node;
    if (!source.Prim(path, &node.fact)) {
        capture->error = "scene prim unavailable: " + path.GetString();
        return;
    }
    node.domain = Domain(node.fact.type);
    node.attributes = source.Attributes(path);
    node.relationships = source.Relationships(path);
    const auto schemaType =
        UsdSchemaRegistry::GetTypeFromSchemaTypeName(node.fact.type);
    node.transformProvider = node.domain == RigExecSceneDomain::Provider ||
                             schemaType.IsA<UsdGeomXformable>();
    node.pointBased = schemaType.IsA<UsdGeomPointBased>();
    capture->attributes.reserve(node.attributes.size());
    for (const auto &property : node.attributes) {
        RigExecSceneAttributeDescriptor attr;
        const auto attribute =
            usd ? usd->BindAttribute(property) : UsdAttribute();
        const UsdAttributeQuery query =
            attribute ? UsdAttributeQuery(attribute) : UsdAttributeQuery();
        if (!(usd ? usd->Attribute(query, &attr.fact)
                  : source.Attribute(property, &attr.fact)) ||
            !Phase(attr.fact.metadata, &attr.readPhase, &capture->error,
                   property))
            return;
        attr.inputs.reserve(identities.size());
        for (const auto time : identities) {
            RigExecSceneInput input;
            if (node.fact.active &&
                !(usd ? usd->Resolve(query, time, &input.raw)
                      : source.Resolve(property, time, &input.raw))) {
                capture->error = "scene attribute identity unavailable: " +
                                 property.GetString();
                return;
            }
            input.rawBlocked = usd ? usd->ValueBlocked(query, attr.fact, time)
                                   : source.ValueBlocked(property, time);
            attr.inputs.push_back(std::move(input));
        }
        capture->attributes.push_back(std::move(attr));
    }
    capture->relationships.reserve(node.relationships.size());
    for (const auto &property : node.relationships) {
        RigExecSceneRelationshipDescriptor rel;
        if (!source.Relationship(property, &rel.fact) ||
            !Phase(rel.fact.metadata, &rel.readPhase, &capture->error,
                   property))
            return;
        capture->relationships.push_back(std::move(rel));
    }
    capture->captured = true;
}
/// \p body once per index below \p count, spread over the pool when
/// \p parallel. A body writes only what its own index owns.
template <class Body>
void
ForEachIndex(size_t count, bool parallel, const Body &body)
{
    const auto range = [&body](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
            body(i);
    };
    if (parallel && count > 1)
        WorkParallelForN(count, range);
    else
        range(0, count);
}
} // namespace
bool
RigExecCaptureSceneDescriptors(const RigExecSceneAccess &source,
                               const SdfPath &root,
                               const std::vector<UsdTimeCode> &identities,
                               RigExecSceneDescriptors *output,
                               std::string *error)
{
    if (!output || identities.empty())
        return Fail(error,
                    "scene capture needs an output and exact identities");
    RigExecSceneDescriptors scene;
    const auto *usd = dynamic_cast<const RigExecUsdSceneAccess *>(&source);
    scene.rigRoot = root;
    scene.identities = identities;
    scene.timeCodesPerSecond = source.TimeCodesPerSecond();
    scene.framesPerSecond = source.FramesPerSecond();
    scene.interpolation = source.Interpolation();
    scene.upAxis = source.UpAxis();
    for (const auto time : identities)
        if (!source.HasIdentity(time))
            return Fail(error, "scene capture identity unavailable");
    // Prims are in path order and each one's properties sort right after it,
    // so every row is appended where it belongs. Only the prim's own facts
    // are read here, which a USD stage answers on any thread.
    const SdfPathVector prims = source.Prims(SdfPath::AbsoluteRootPath());
    const bool parallel = usd && RigExecParallelEvaluationEnabled();
    std::vector<PrimCapture> captures(prims.size());
    ForEachIndex(prims.size(), parallel, [&](size_t i) {
        CapturePrim(source, usd, prims[i], identities, &captures[i]);
    });
    for (size_t i = 0; i < prims.size(); ++i) {
        PrimCapture &capture = captures[i];
        if (!capture.captured)
            return capture.error.empty() ? false : Fail(error, capture.error);
        for (size_t k = 0; k < capture.attributes.size(); ++k)
            scene.attributes.emplace_hint(scene.attributes.end(),
                                          capture.node.attributes[k],
                                          std::move(capture.attributes[k]));
        for (size_t k = 0; k < capture.relationships.size(); ++k)
            scene.relationships.emplace_hint(
                scene.relationships.end(), capture.node.relationships[k],
                std::move(capture.relationships[k]));
        scene.nodes.emplace_hint(scene.nodes.end(), prims[i],
                                 std::move(capture.node));
    }
    // Primvar names translation publishes to: an animated map's authored
    // rigExec:primvarName or its prim name, a projector's authored shader
    // primvars and the eyeProjector fallback. Interned here, on the owner
    // thread, so translation never builds a token from text.
    const auto intern = [&](const std::string &name) {
        if (name.empty())
            return;
        const std::string primvar = "primvars:" + name;
        if (!scene.primvarNames.count(primvar))
            scene.primvarNames.emplace(primvar, TfToken(primvar));
    };
    intern(_tokens->eyeProjector.GetString());
    for (const auto &[path, node] : scene.nodes)
        if (node.fact.type == SchemaTypeName::RigExecAnimatedMap)
            intern(path.GetName());
    for (const auto &[path, attribute] : scene.attributes) {
        const TfToken &name = path.GetNameToken();
        if (name != _tokens->rigExecPrimvarName &&
            name != _tokens->rigExecShaderPrimvar &&
            name != _tokens->rigExecShaderDialPrimvar)
            continue;
        for (const auto &input : attribute.inputs)
            if (input.raw.IsHolding<TfToken>() &&
                !input.raw.UncheckedGet<TfToken>().IsEmpty())
                intern(input.raw.UncheckedGet<TfToken>().GetString());
    }
    const auto rig = scene.nodes.find(root);
    if (rig == scene.nodes.end() || !rig->second.fact.active ||
        (root != SdfPath::AbsoluteRootPath() &&
         rig->second.fact.type != SchemaTypeName::RigExecRoot))
        return Fail(error, "scene capture needs an active RigExecRoot");
    // Preserve map-order child diagnostics without rescanning the whole
    // detached node inventory for every visited parent.
    std::map<SdfPath, std::vector<SdfPath>> actualChildren;
    for (const auto &[child, unused] : scene.nodes)
        if (child != SdfPath::AbsoluteRootPath())
            actualChildren[child.GetParentPath()].push_back(child);
    int ordinal = 0;
    std::function<bool(const SdfPath &)> walk = [&](const SdfPath &path) {
        auto &node = scene.nodes.at(path);
        std::set<SdfPath> children;
        for (const auto &child : node.fact.children)
            if (!scene.nodes.count(child) || child.GetParentPath() != path ||
                !children.insert(child).second)
                return Fail(error, "invalid composed child order: " +
                                       path.GetString());
        const auto actual = actualChildren.find(path);
        if (actual != actualChildren.end())
            for (const auto &child : actual->second)
                if (!children.count(child))
                    return Fail(error, "missing composed child order: " +
                                           path.GetString());
        for (auto it = node.fact.children.rbegin();
             it != node.fact.children.rend(); ++it)
            if (!walk(*it))
                return false;
        node.stackOrdinal = ordinal++;
        return true;
    };
    if (!walk(root))
        return false;
    for (auto &[path, relation] : scene.relationships) {
        std::set<SdfPath> visiting;
        if (!Forward(scene, path, &visiting, &relation.forwardedTargets, error))
            return false;
        for (const auto &target : relation.forwardedTargets) {
            const auto node = scene.nodes.find(target.GetPrimPath());
            relation.targetExists.push_back(
                node != scene.nodes.end() && node->second.fact.active &&
                (target.IsPrimPath() || scene.attributes.count(target) ||
                 scene.relationships.count(target)));
        }
    }
    // Every input is resolved from the raw rows before any of them is
    // replaced: a resolution reads the rows of the attributes it walks.
    std::vector<std::pair<const SdfPath *, RigExecSceneAttributeDescriptor *>>
        attributes;
    attributes.reserve(scene.attributes.size());
    for (auto &[path, attr] : scene.attributes)
        attributes.emplace_back(&path, &attr);
    std::vector<std::vector<RigExecSceneInput>> resolved(attributes.size());
    ForEachIndex(attributes.size(), parallel, [&](size_t k) {
        resolved[k].reserve(identities.size());
        for (size_t i = 0; i < identities.size(); ++i)
            resolved[k].push_back(Input(scene, *attributes[k].first, i));
    });
    for (size_t k = 0; k < attributes.size(); ++k)
        attributes[k].second->inputs = std::move(resolved[k]);
    for (const auto &[path, node] : scene.nodes) {
        if (node.stackOrdinal < 0 || !node.fact.active)
            continue;
        const auto joints = scene.relationships.find(
            path.AppendProperty(_tokens->rigExecJoints));
        if (node.domain == RigExecSceneDomain::Solver &&
            joints != scene.relationships.end()) {
            VtIntArray elements;
            const auto elementPath =
                path.AppendProperty(_tokens->rigExecJointElements);
            const auto elementFact = scene.attributes.find(elementPath);
            if (elementFact != scene.attributes.end()) {
                if (!elementFact->second.fact.sampleTimes.empty())
                    return Fail(
                        error,
                        "solver jointElements must not carry time samples: " +
                            path.GetString());
                VtValue value;
                if (!source.Resolve(elementPath, UsdTimeCode::Default(),
                                    &value))
                    return Fail(error, "solver output binding requires "
                                       "captured Default identity: " +
                                           path.GetString());
                if (value.IsHolding<VtIntArray>())
                    elements = value.UncheckedGet<VtIntArray>();
            }
            if (!elements.empty() &&
                elements.size() != joints->second.forwardedTargets.size())
                return Fail(
                    error,
                    "solver jointElements/targets cardinality mismatch: " +
                        path.GetString());
            for (size_t i = 0; i < joints->second.forwardedTargets.size();
                 ++i) {
                const int element = elements.empty() ? int(i) : elements[i];
                if (element < 0)
                    return Fail(error, "negative solver output element: " +
                                           path.GetString());
                scene.jointBindings.push_back(
                    {path, joints->second.forwardedTargets[i],
                     size_t(element)});
            }
        }
    }
    *output = std::move(scene);
    return true;
}
bool
RigExecSelectSceneDescriptorIdentities(
    const RigExecSceneDescriptors &source,
    const std::vector<UsdTimeCode> &identities, RigExecSceneDescriptors *output,
    std::string *error)
{
    if (!output || identities.empty())
        return Fail(
            error,
            "scene identity selection needs an output and exact identities");
    std::vector<size_t> selected;
    for (const UsdTimeCode time : identities) {
        const auto found =
            std::find(source.identities.begin(), source.identities.end(), time);
        if (found == source.identities.end())
            return Fail(error, "scene capture identity unavailable");
        selected.push_back(size_t(found - source.identities.begin()));
    }
    for (const auto &[path, attr] : source.attributes)
        if (attr.inputs.size() != source.identities.size())
            return Fail(error, "incomplete captured scene inputs: " +
                                   path.GetString());
    RigExecSceneDescriptors result = source;
    result.identities = identities;
    for (auto &[path, attr] : result.attributes) {
        const auto &inputs = source.attributes.at(path).inputs;
        attr.inputs.clear();
        attr.inputs.reserve(selected.size());
        for (size_t identity : selected)
            attr.inputs.push_back(inputs[identity]);
    }
    *output = std::move(result);
    return true;
}
} // namespace rigExec
