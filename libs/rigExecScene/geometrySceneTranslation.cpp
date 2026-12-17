#include "rigExecSchema/schemaNames.h"
#include "geometrySceneTranslation.h"
#include "providerProgram.h"
#include "rigExec/api/moverRegistry.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExec/internal/pathText.h"
#include "pxr/usd/usdGeom/xformOp.h"
#include "pxr/base/tf/staticTokens.h"
#include <algorithm>
#include <cstring>
namespace rigExec {
namespace {
TF_DEFINE_PRIVATE_TOKENS(_tokens,
    (base)
    (computeBlendChannel)
    (extent)
    (eyeProjector)
    (faceVertexCounts)
    (faceVertexIndices)
    (final)
    (knots)
    (normals)
    ((offsets, BlendShapeText::offsets))
    (orientation)
    (interpolation)
    ((primvarsNormals, "primvars:normals"))
    ((primvarsNormalsIndices, "primvars:normals:indices"))
    (order)
    ((pointIndices, BlendShapeText::pointIndices))
    (points)
    (preceding)
    (widths)
    (xformOpOrder)
    ((inputsWeight, SchemaAttrText::inputsWeight))
    ((rigExecActivation, SchemaAttrText::rigExecActivation))
    ((rigExecBindCoordinates, SchemaAttrText::rigExecBindCoordinates))
    ((rigExecBlendInputs, SchemaAttrText::rigExecBlendInputs))
    ((rigExecBlendShape, SchemaAttrText::rigExecBlendShape))
    ((rigExecCage, SchemaAttrText::rigExecCage))
    ((rigExecDriverBaseTransformSpaces, SchemaAttrText::rigExecDriverBaseTransformSpaces))
    ((rigExecDriverBaseTransforms, SchemaAttrText::rigExecDriverBaseTransforms))
    ((rigExecDriverCurve, SchemaAttrText::rigExecDriverCurve))
    ((rigExecDriverFrames, SchemaAttrText::rigExecDriverFrames))
    ((rigExecDriverTransformSpaces, SchemaAttrText::rigExecDriverTransformSpaces))
    ((rigExecDriverTransforms, SchemaAttrText::rigExecDriverTransforms))
    ((rigExecFrame, SchemaAttrText::rigExecFrame))
    ((rigExecFrames, SchemaAttrText::rigExecFrames))
    ((rigExecInfluences, SchemaAttrText::rigExecInfluences))
    ((rigExecMode, SchemaAttrText::rigExecMode))
    ((rigExecReferenceTransform, SchemaAttrText::rigExecReferenceTransform))
    ((rigExecReferenceTransformSpace, SchemaAttrText::rigExecReferenceTransformSpace))
    ((rigExecSamples, SchemaAttrText::rigExecSamples))
    ((rigExecShaderDialPrimvar, SchemaAttrText::rigExecShaderDialPrimvar))
    ((rigExecShaderDialSources, SchemaAttrText::rigExecShaderDialSources))
    ((rigExecShaderPrimvar, SchemaAttrText::rigExecShaderPrimvar))
    ((rigExecSourceSpace, SchemaAttrText::rigExecSourceSpace))
    ((rigExecSources, SchemaAttrText::rigExecSources))
    ((rigExecSpace, SchemaAttrText::rigExecSpace))
    ((rigExecSurface, SchemaAttrText::rigExecSurface))
    ((rigExecTargetPoints, SchemaAttrText::rigExecTargetPoints))
    ((rigExecTransform, SchemaAttrText::rigExecTransform))
    ((rigExecTransformSpace, SchemaAttrText::rigExecTransformSpace))
    ((rigExecWeightObject, SchemaAttrText::rigExecWeightObject))
);
bool
Fail(std::string *error, const std::string &message)
{
    if (error)
        *error = message;
    return false;
}
std::string
PathText(const SdfPath &path)
{
    std::string text;
    if (!RigExecSpellPathText(path, &text) && !path.IsEmpty())
        text = path.GetAsString();
    return text;
}
TfToken
ReadPhaseToken(const RigExecReadPhase &phase)
{
    switch (phase.kind) {
    case RigExecReadPhaseKind::Base:
        return _tokens->base;
    case RigExecReadPhaseKind::Preceding:
        return _tokens->preceding;
    case RigExecReadPhaseKind::Final:
        return _tokens->final;
    case RigExecReadPhaseKind::AtPrim:
        return phase.prim.GetAsToken();
    }
    return _tokens->base;
}
UsdGeomXformOp::Type
XformOpType(const std::string &name, size_t begin, size_t count)
{
    for (int t = UsdGeomXformOp::TypeInvalid + 1;
         t <= UsdGeomXformOp::TypeTransform; ++t)
        if (!name.compare(
                begin, count,
                UsdGeomXformOp::GetOpTypeToken(UsdGeomXformOp::Type(t))
                    .GetString()))
            return UsdGeomXformOp::Type(t);
    return UsdGeomXformOp::TypeInvalid;
}
} // namespace
bool
RigExecTranslateSceneGeometry(const RigExecSceneDescriptors &scene,
                              const SdfPath &mover, const SdfPath &target,
                              RigExecSceneGeometryDescriptor *out,
                              std::string *error,
                              const RigExecGeometryRecord *normalized)
{
    if (!out)
        return Fail(error, "null geometry descriptor");
    RigExecSceneCompileInputs source(scene);
    const auto *node = source.Node(mover);
    const auto *targetAttribute = source.Attribute(target);
    if (!node)
        return Fail(error, "missing geometry mover: " + mover.GetString());
    RigExecSceneGeometryDescriptor result;
    result.mover = mover;
    result.target = target;
    result.pointsTarget = target;
    result.targetExists = targetAttribute != nullptr;
    if (targetAttribute)
        result.targetType = targetAttribute->fact.type;
    auto targets = [&](const SdfPath &owner, const TfToken &name) {
        return source.Targets(owner.AppendProperty(name));
    };
    auto first = [&](const TfToken &name) {
        auto t = targets(mover, name);
        return t.empty() ? SdfPath() : t.front();
    };
    auto points = [&](SdfPath path) {
        return path.IsPrimPath() ? path.AppendProperty(_tokens->points) : path;
    };
    auto phase = [&](const SdfPath &owner, const TfToken &name,
                     RigExecReadPhase *value) {
        const auto *rel = source.Relationship(owner.AppendProperty(name));
        return !rel ||
               RigExecParseReadPhase(rel->readPhase.GetString(), value, error);
    };
    if (normalized)
        result.record = *normalized;
    else {
        TfToken mode;
        const auto *attribute =
            source.Attribute(mover.AppendProperty(_tokens->rigExecMode));
        if (attribute && !attribute->inputs.empty() &&
            attribute->inputs.front().raw.IsHolding<TfToken>())
            mode = attribute->inputs.front().raw.UncheckedGet<TfToken>();
        auto op = RigExecRevisionOpForSchema(node->fact.type, mode);
        if (!op)
            return Fail(error, "unsupported geometry schema: " +
                                   node->fact.type.GetString());
        result.record.op = *op;
    }
    auto &binding = result.record.binding;
    binding.moverPath = mover;
    binding.target = target;
    if (!normalized) {
        binding.weightObject = first(_tokens->rigExecWeightObject);
        const auto owner = target.GetPrimPath();
        auto meshTopology = [&](const SdfPath &mesh) {
            binding.topologyCounts =
                mesh.AppendProperty(_tokens->faceVertexCounts);
            binding.topologyIndices =
                mesh.AppendProperty(_tokens->faceVertexIndices);
        };
        switch (result.record.op) {
        case RigExecRevisionOp::Matrix:
            binding.transform = first(_tokens->rigExecTransform);
            binding.transformSpace = first(_tokens->rigExecTransformSpace);
            binding.carrySpace = first(_tokens->rigExecSpace);
            if (!phase(mover, _tokens->rigExecTransform,
                       &binding.transformPhase))
                return false;
            for (const auto &name : {_tokens->rigExecReferenceTransform,
                                     _tokens->rigExecReferenceTransformSpace}) {
                const auto t = targets(mover, name);
                if (!t.empty())
                    binding.influences.push_back(t.front());
            }
            break;
        case RigExecRevisionOp::Skin:
            binding.influences = targets(mover, _tokens->rigExecInfluences);
            if (!phase(mover, _tokens->rigExecInfluences,
                       &binding.transformPhase))
                return false;
            break;
        case RigExecRevisionOp::BlendShape:
            binding.base = target;
            if (const auto *mesh = source.Node(owner))
                if (mesh->fact.type == "Mesh")
                    meshTopology(owner);
            binding.blendInputs = targets(mover, _tokens->rigExecBlendInputs);
            std::sort(binding.blendInputs.begin(), binding.blendInputs.end());
            for (const auto &input : binding.blendInputs)
                for (const auto &sample :
                     targets(input, _tokens->rigExecSamples)) {
                    const auto p = targets(sample,
                                           _tokens->rigExecTargetPoints),
                               shape =
                                   targets(sample, _tokens->rigExecBlendShape);
                    if (p.size() + shape.size() != 1)
                        return Fail(error,
                                    "blend sample must name one shape: " +
                                        sample.GetString());
                    RigExecReadPhase readPhase;
                    if (!p.empty() &&
                        !phase(sample, _tokens->rigExecTargetPoints,
                               &readPhase))
                        return false;
                    binding.blendSamples[input].push_back(
                        {sample, p.empty() ? SdfPath() : points(p.front()),
                         readPhase, shape.empty() ? SdfPath() : shape.front()});
                }
            break;
        case RigExecRevisionOp::VolumeCorrect:
            binding.base = target;
            break;
        case RigExecRevisionOp::Smooth:
        case RigExecRevisionOp::Wrinkle:
        case RigExecRevisionOp::RecomputeNormals:
            binding.base = target;
            meshTopology(owner);
            break;
        // The frame providers of the extended settings bind as influences
        // at their relationship's phase, as each mover's Bind binds them.
        case RigExecRevisionOp::DeltaMush:
            binding.base = target;
            meshTopology(owner);
            if (const auto *value = source.Attribute(
                    owner.AppendProperty(_tokens->orientation)))
                binding.normalsLeftHanded =
                    !value->inputs.empty() &&
                    value->inputs.front().raw.IsHolding<TfToken>() &&
                    value->inputs.front().raw.UncheckedGet<TfToken>() ==
                        UsdGeomTokens->leftHanded;
            binding.influences = targets(mover, _tokens->rigExecFrame);
            if (!phase(mover, _tokens->rigExecFrame, &binding.transformPhase))
                return false;
            break;
        case RigExecRevisionOp::Lattice: {
            binding.base = target;
            binding.cagePoints = points(first(_tokens->rigExecCage));
            RigExecReadPhase p;
            if (!phase(mover, _tokens->rigExecCage, &p))
                return false;
            if (!p.IsBase())
                binding.phases[binding.cagePoints] = p;
            binding.influences = targets(mover, _tokens->rigExecFrames);
            if (!phase(mover, _tokens->rigExecFrames, &binding.transformPhase))
                return false;
            break;
        }
        case RigExecRevisionOp::SurfaceProject: {
            const auto surface = first(_tokens->rigExecSurface).GetPrimPath();
            if (!surface.IsEmpty()) {
                binding.surfacePoints = points(surface);
                meshTopology(surface);
            }
            RigExecReadPhase p;
            if (!phase(mover, _tokens->rigExecSurface, &p))
                return false;
            if (!p.IsBase())
                binding.phases[binding.surfacePoints] = p;
            binding.influences = targets(mover, _tokens->rigExecFrames);
            if (!phase(mover, _tokens->rigExecFrames, &binding.transformPhase))
                return false;
            break;
        }
        case RigExecRevisionOp::Ribbon:
        case RigExecRevisionOp::Wire:
        case RigExecRevisionOp::EmitGuidePoints: {
            binding.bindCoords = first(_tokens->rigExecBindCoordinates);
            binding.driverFrames = first(_tokens->rigExecDriverFrames);
            const auto curve = first(_tokens->rigExecDriverCurve).GetPrimPath();
            if (!curve.IsEmpty()) {
                binding.driverCurvePoints = points(curve);
                binding.driverCurveOrder = curve.AppendProperty(_tokens->order);
                binding.driverCurveKnots = curve.AppendProperty(_tokens->knots);
                RigExecReadPhase p;
                if (!phase(mover, _tokens->rigExecDriverCurve, &p))
                    return false;
                if (!p.IsBase())
                    binding.phases[binding.driverCurvePoints] = p;
            }
            const auto transforms =
                targets(mover, _tokens->rigExecDriverTransforms);
            if (!transforms.empty()) {
                if (!phase(mover, _tokens->rigExecDriverTransforms,
                           &binding.transformPhase))
                    return false;
                binding.influences = transforms;
                binding.driverTransformCount = int(transforms.size());
                for (const auto &name :
                     {_tokens->rigExecDriverTransformSpaces,
                      _tokens->rigExecDriverBaseTransforms,
                      _tokens->rigExecDriverBaseTransformSpaces}) {
                    auto list = targets(mover, name);
                    if (name == _tokens->rigExecDriverTransformSpaces)
                        binding.driverSpaceCount = int(list.size());
                    if (name == _tokens->rigExecDriverBaseTransforms)
                        binding.driverBaseTransformCount = int(list.size());
                    binding.influences.insert(binding.influences.end(),
                                              list.begin(), list.end());
                }
                binding.carrySpace = first(_tokens->rigExecSpace);
            }
            RigExecReadPhase p;
            if (!phase(mover, _tokens->rigExecBindCoordinates, &p))
                return false;
            if (!p.IsBase())
                binding.phases[binding.bindCoords] = p;
            break;
        }
        case RigExecRevisionOp::RecomputeExtent:
            binding.widths = owner.AppendProperty(_tokens->widths);
            break;
        case RigExecRevisionOp::SurfaceProjector:
        case RigExecRevisionOp::ShaderDials:
            return Fail(
                error,
                "projector requires normalized static mesh/frame binding");
        case RigExecRevisionOp::External: {
            const auto *handler = RigExecFindMoverHandler(node->fact.type);
            if (!handler || !handler->compileScene)
                return Fail(error,
                            "external geometry has no detached compiler");
            binding.handler = handler;
            binding.externalSchema = node->fact.type;
            if (!handler->compileScene(scene, mover, target, &binding, error))
                return false;
            break;
        }
        }
    }
    RigExecDeclareRevisionLeaves(result.record.op, mover, binding,
                                 &result.record.leaves);
    if (result.record.op == RigExecRevisionOp::Skin) {
        RigExecRevisionLeafDecl layout;
        RigExecDeclareSkinLayoutLeaves(mover, &layout);
        const int first = int(result.record.leaves.keys.size());
        for (const auto &key : layout.keys)
            result.record.leaves.Add(key);
        for (size_t role = 0; role < layout.roles.size(); ++role)
            if (layout.roles[role] >= 0)
                result.record.leaves.roles[role] = first + layout.roles[role];
    }
    using Type = RigExecRevisionLeafType;
    using Time = RigExecRevisionLeafTime;
    using Flavour = RigExecRevisionLeafFlavour;
    for (const auto &input : binding.blendInputs) {
        RigExecSceneGeometryBlendChannel channel;
        channel.weight = result.record.leaves.Add(
            {input.AppendProperty(_tokens->inputsWeight), Type::Float,
             Time::AtTime, Flavour::ResolvedOnly, VtValue(0.0f)});
        const auto found = binding.blendSamples.find(input);
        if (found != binding.blendSamples.end())
            for (const auto &sample : found->second) {
                RigExecSceneGeometryBlendSample item;
                item.path = sample.sample;
                item.activation = result.record.leaves.Add(
                    {sample.sample.AppendProperty(_tokens->rigExecActivation),
                     Type::Float, Time::AtTime, Flavour::ResolvedOnly,
                     VtValue(1.0f)});
                item.sparse = !sample.blendShape.IsEmpty();
                if (item.sparse) {
                    const auto shape = sample.blendShape.GetPrimPath();
                    const auto *node = source.Node(shape);
                    item.shapeExists = node && node->fact.type == "BlendShape";
                    item.offsets = result.record.leaves.Add(
                        {shape.AppendProperty(_tokens->offsets),
                         Type::Vec3fArray, Time::AtDefault, Flavour::Raw,
                         VtValue(VtVec3fArray())});
                    item.indices = result.record.leaves.Add(
                        {shape.AppendProperty(_tokens->pointIndices),
                         Type::IntArray, Time::AtDefault, Flavour::Raw,
                         VtValue(VtIntArray())});
                } else {
                    item.points = result.record.leaves.Add(
                        {sample.points, Type::Vec3fArray, Time::AtTime,
                         Flavour::ResolvedOnly, VtValue(VtVec3fArray())});
                    if (!sample.phase.IsBase())
                        binding.phases[sample.points] = sample.phase;
                }
                channel.samples.push_back(std::move(item));
            }
        result.blendChannels.push_back(std::move(channel));
    }
    result.typedLeaves.resize(result.record.leaves.keys.size());
    result.inputs.resize(result.record.leaves.keys.size());
    result.bound.assign(result.inputs.size(), 0);
    for (size_t k = 0; k < result.inputs.size(); ++k) {
        const auto &key = result.record.leaves.keys[k];
        if (!source.Attribute(key.path))
            continue;
        const auto route =
            key.flavour == RigExecRevisionLeafFlavour::Resolved ||
                    key.flavour == RigExecRevisionLeafFlavour::ResolvedOnly
                ? RigExecSceneReadRoute::ConnectionResolved
                : RigExecSceneReadRoute::Raw;
        if (!source.Bind(key.path, route, &result.inputs[k], error))
            return false;
        if (key.flavour != Flavour::Raw) {
            SdfValueTypeName requested;
            switch (key.type) {
            case Type::Bool:
                requested = SdfValueTypeNames->Bool;
                break;
            case Type::Int:
                requested = SdfValueTypeNames->Int;
                break;
            case Type::Float:
                requested = SdfValueTypeNames->Float;
                break;
            case Type::Double:
            case Type::Dial:
                requested = SdfValueTypeNames->Double;
                break;
            case Type::Token:
                requested = SdfValueTypeNames->Token;
                break;
            case Type::IntArray:
                requested = SdfValueTypeNames->IntArray;
                break;
            case Type::FloatArray:
                requested = SdfValueTypeNames->FloatArray;
                break;
            case Type::DoubleArray:
                requested = SdfValueTypeNames->DoubleArray;
                break;
            case Type::Vec2fArray:
                requested = SdfValueTypeNames->Float2Array;
                break;
            case Type::Vec3fArray:
                requested = SdfValueTypeNames->Float3Array;
                break;
            case Type::Vec3f:
                requested = SdfValueTypeNames->Float3;
                break;
            case Type::Vec3d:
                requested = SdfValueTypeNames->Double3;
                break;
            case Type::Vec3i:
                requested = SdfValueTypeNames->Int3;
                break;
            case Type::Matrix4d:
                requested = SdfValueTypeNames->Matrix4d;
                break;
            }
            if (key.type == Type::Dial &&
                source.Attribute(key.path)->fact.type.GetType() ==
                    SdfValueTypeNames->Float.GetType())
                requested = SdfValueTypeNames->Float;
            if (key.flavour == Flavour::Present)
                requested = source.Attribute(key.path)->fact.type;
            if (!RigExecBindSceneTypedRead(scene, key.path, requested,
                                           &result.typedLeaves[k], error))
                return false;
            const auto phase = binding.phases.find(key.path);
            if (phase != binding.phases.end())
                result.typedLeaves[k].readPhase = ReadPhaseToken(phase->second);
            if (key.flavour == Flavour::Present ||
                key.flavour == Flavour::OverlayThenRaw) {
                result.typedLeaves[k].hops.resize(
                    std::min(size_t(1), result.typedLeaves[k].hops.size()));
                result.typedLeaves[k].doubleHops.clear();
            }
        }
        result.bound[k] = 1;
    }
    *out = std::move(result);
    return true;
}
bool
RigExecGatherSceneGeometryBlendChannels(
    const RigExecSceneGeometryDescriptor &descriptor,
    const std::vector<VtValue> &values, size_t baseCount,
    std::vector<RigExecBlendChannel> *out, std::string *error,
    bool publicChannelOrder)
{
    if (!out)
        return Fail(error, "null geometry blend channels");
    auto value = [&](int index) -> const VtValue * {
        return index >= 0 && size_t(index) < values.size()
                   ? &values[size_t(index)]
                   : nullptr;
    };
    out->resize(descriptor.blendChannels.size());
    for (size_t c = 0; c < out->size(); ++c) {
        const auto &record = descriptor.blendChannels[c];
        auto &channel = (*out)[c];
        const auto *weight = value(record.weight);
        channel.weight = weight && weight->IsHolding<float>()
                             ? weight->UncheckedGet<float>()
                             : 0.0f;
        channel.samples.resize(record.samples.size());
        for (size_t s = 0; s < channel.samples.size(); ++s) {
            const auto &recordSample = record.samples[s];
            auto &sample = channel.samples[s];
            const auto *activation = value(recordSample.activation);
            sample.activation = activation && activation->IsHolding<float>()
                                    ? activation->UncheckedGet<float>()
                                    : 1.0f;
            if (recordSample.sparse) {
                sample.points.clear();
                const auto *offsets = value(recordSample.offsets),
                           *indices = value(recordSample.indices);
                const VtVec3fArray emptyOffsets;
                const VtIntArray emptyIndices;
                const auto &o = offsets && offsets->IsHolding<VtVec3fArray>()
                                    ? offsets->UncheckedGet<VtVec3fArray>()
                                    : emptyOffsets;
                const auto &i = indices && indices->IsHolding<VtIntArray>()
                                    ? indices->UncheckedGet<VtIntArray>()
                                    : emptyIndices;
                bool same = recordSample.shapeExists && sample.layout &&
                            sample.layout->valid &&
                            sample.layout->pointCount == baseCount &&
                            sample.layout->indices.size() == i.size() &&
                            std::equal(i.begin(), i.end(),
                                       sample.layout->indices.begin()) &&
                            sample.layout->offsets.size() == o.size();
                if (same)
                    for (size_t n = 0; n < o.size() && same; ++n)
                        for (int axis = 0; axis < 3; ++axis) {
                            const float a = sample.layout->offsets[n][axis],
                                        b = o[n][axis];
                            if (std::memcmp(&a, &b, sizeof(float))) {
                                same = false;
                                break;
                            }
                        }
                if (same)
                    continue;
                auto layout = std::make_shared<RigExecBlendSampleLayout>();
                if (recordSample.shapeExists)
                    RigExecBuildGeometryBlendLayout(o, i, baseCount,
                                                    layout.get());
                else
                    layout->pointCount = baseCount;
                sample.layout = std::move(layout);
            } else {
                sample.layout.reset();
                const auto *points = value(recordSample.points);
                if (points && points->IsHolding<VtVec3fArray>()) {
                    const auto &p = points->UncheckedGet<VtVec3fArray>();
                    sample.points.assign(p.begin(), p.end());
                } else
                    sample.points.clear();
                for (int index : recordSample.additionalPoints) {
                    const auto *additional = value(index);
                    if (additional && additional->IsHolding<VtVec3fArray>()) {
                        const auto &points =
                            additional->UncheckedGet<VtVec3fArray>();
                        sample.points.insert(sample.points.end(),
                                             points.begin(), points.end());
                    }
                }
            }
        }
        const auto less = [](const auto &a, const auto &b) {
            return a.activation < b.activation;
        };
        if (publicChannelOrder)
            std::sort(channel.samples.begin(), channel.samples.end(), less);
        else
            std::stable_sort(channel.samples.begin(), channel.samples.end(),
                             less);
    }
    return true;
}
bool
RigExecResolveSceneGeometryLeaves(
    const RigExecSceneDescriptors &scene,
    const RigExecSceneGeometryDescriptor &descriptor, UsdTimeCode identity,
    const std::map<SdfPath, VtValue> &delivered, std::vector<VtValue> *out,
    std::string *error)
{
    if (!out)
        return Fail(error, "null geometry sampled inputs");
    const RigExecSceneCompileInputs source(scene);
    out->resize(descriptor.record.leaves.keys.size());
    for (size_t k = 0; k < out->size(); ++k) {
        const auto &key = descriptor.record.leaves.keys[k];
        const auto found = delivered.find(key.path);
        if (key.flavour == RigExecRevisionLeafFlavour::Present) {
            (*out)[k] = VtValue(found != delivered.end());
            continue;
        }
        const bool overlay = key.flavour != RigExecRevisionLeafFlavour::Raw;
        if (overlay && found != delivered.end()) {
            (*out)[k] = found->second;
            continue;
        }
        if (k >= descriptor.bound.size() || !descriptor.bound[k]) {
            (*out)[k] = key.fallback;
            continue;
        }
        VtValue sampled;
        const auto time = key.time == RigExecRevisionLeafTime::AtDefault
                              ? UsdTimeCode::Default()
                              : identity;
        if (!source.Read(descriptor.inputs[k], time, &sampled, nullptr, error))
            return false;
        (*out)[k] = sampled.IsEmpty() ? key.fallback : sampled;
    }
    return true;
}
namespace {
// Whether \p owner authors a transform operation that might vary over time.
bool
AnimatedXform(const RigExecSceneCompileInputs &source,
              const RigExecSceneNodeDescriptor &node, std::string *error)
{
    for (const auto &path : node.attributes)
        if (path.GetName().rfind("xformOp:", 0) == 0 ||
            path.GetName() == "xformOpOrder")
            if (const auto *attribute = source.Attribute(path))
                if (attribute->fact.mightBeTimeVarying)
                    return !Fail(error, "projector requires static surface "
                                        "transform: " +
                                            path.GetString());
    return false;
}
// The local transform of \p owner at Default, as UsdGeomXformCache composes
// it. Below the asset root an animated operation refuses; at and above it an
// operation with no Default value is identity, as the stage reads it.
bool
DefaultLocalXform(const RigExecSceneCompileInputs &source, const SdfPath &owner,
                  bool belowAsset, GfMatrix4d *local, bool *reset,
                  std::string *error)
{
    const auto *node = source.Node(owner);
    if (!node)
        return Fail(error, "uncaptured projector surface ancestry: " +
                               owner.GetString());
    if (belowAsset && AnimatedXform(source, *node, error))
        return false;
    const auto read = [&](const SdfPath &path, VtValue *value) {
        if (!source.Attribute(path))
            return true;
        RigExecSceneBoundInput input;
        return source.Bind(path, RigExecSceneReadRoute::Raw, &input, error) &&
               source.Read(input, UsdTimeCode::Default(), value, nullptr,
                           error);
    };
    VtValue order;
    if (!read(owner.AppendProperty(_tokens->xformOpOrder), &order))
        return false;
    struct Operation {
        TfToken name;
        int type;
        VtValue value;
    };
    std::vector<Operation> operations;
    VtTokenArray tokens;
    if (order.IsHolding<VtTokenArray>())
        tokens = order.UncheckedGet<VtTokenArray>();
    for (const auto &token : tokens) {
        std::string name = token.GetString();
        if (name == "!resetXformStack!")
            continue;
        if (name.rfind("!invert!", 0) == 0)
            name.erase(0, 8);
        if (std::find_if(operations.begin(), operations.end(),
                         [&](const auto &x) {
                             return x.name.GetString() == name;
                         }) != operations.end())
            continue;
        if (name.rfind("xformOp:", 0) != 0)
            return Fail(error, "invalid projector xform operation: " + name);
        const auto end = name.find(':', 8);
        const auto type =
            XformOpType(name, 8, end == std::string::npos ? end : end - 8);
        if (type == UsdGeomXformOp::TypeInvalid)
            return Fail(error, "unknown projector xform operation: " + name);
        TfToken opName = token;
        if (name.size() != token.size()) {
            opName = TfToken();
            for (const auto &path : node->attributes)
                if (path.GetName() == name) {
                    opName = path.GetNameToken();
                    break;
                }
            // An operation with no captured attribute has no value: the
            // composition reports it as an uncaptured operation.
            if (opName.IsEmpty())
                continue;
        }
        VtValue value;
        if (!read(owner.AppendProperty(opName), &value))
            return false;
        operations.push_back({opName, int(type), std::move(value)});
    }
    const auto find = [](void *context, std::string_view name, int *type,
                         const VtValue **value) {
        const auto &all = *static_cast<const std::vector<Operation> *>(context);
        for (const auto &operation : all)
            if (operation.name.GetString() == name) {
                *type = operation.type;
                *value = &operation.value;
                return true;
            }
        return false;
    };
    std::string reason;
    TfToken failedOp;
    if (!RigExecComposeLocalXform(tokens, {&operations, find}, !belowAsset,
                                  local, reset, &reason, &failedOp))
        return Fail(error, reason + ": " + owner.GetString() + ":" +
                               failedOp.GetString());
    return true;
}
// The transform from the asset root's space to \p mesh's, formed as native
// compile forms it: world(asset root) * world(mesh)^-1, each world composed
// as UsdGeomXformCache composes it at Default. Only the transforms between
// the mesh and the asset root must be static; the asset root and its
// ancestors cancel.
bool
StaticAssetToMesh(const RigExecSceneDescriptors &scene, const SdfPath &mesh,
                  GfMatrix4d *assetToMesh, std::string *error)
{
    RigExecSceneCompileInputs source(scene);
    const SdfPath assetRoot = scene.rigRoot.GetParentPath();
    const auto world = [&](const SdfPath &prim, GfMatrix4d *result) {
        std::vector<GfMatrix4d> locals;
        bool composing = true;
        for (SdfPath owner = prim;
             owner != SdfPath::AbsoluteRootPath() && !owner.IsEmpty();
             owner = owner.GetParentPath()) {
            const bool belowAsset =
                owner != assetRoot && owner.HasPrefix(assetRoot);
            if (!composing) {
                if (!belowAsset)
                    break;
                const auto *node = source.Node(owner);
                if (!node)
                    return Fail(error,
                                "uncaptured projector surface ancestry: " +
                                    owner.GetString());
                if (AnimatedXform(source, *node, error))
                    return false;
                continue;
            }
            GfMatrix4d local(1.0);
            bool reset = false;
            if (!DefaultLocalXform(source, owner, belowAsset, &local, &reset,
                                   error))
                return false;
            locals.push_back(local);
            composing = !reset;
        }
        *result = GfMatrix4d(1);
        for (auto i = locals.rbegin(); i != locals.rend(); ++i)
            *result = *i * *result;
        return true;
    };
    GfMatrix4d assetWorld(1.0), meshWorld(1.0);
    if (!world(mesh, &meshWorld) || (assetRoot != SdfPath::AbsoluteRootPath() &&
                                     !world(assetRoot, &assetWorld)))
        return false;
    *assetToMesh = assetWorld * meshWorld.GetInverse();
    return true;
}
} // namespace
bool
RigExecTranslateSceneGeometryVariants(
    const RigExecSceneDescriptors &scene, const SdfPath &mover,
    const SdfPath &pointsTarget,
    std::vector<RigExecSceneGeometryDescriptor> *out, std::string *error)
{
    if (!out)
        return Fail(error, "null geometry variants");
    out->clear();
    RigExecSceneCompileInputs source(scene);
    const auto *node = source.Node(mover);
    if (!node)
        return Fail(error, "missing geometry mover: " + mover.GetString());
    if (node->fact.type != SchemaTypeName::RigExecSurfaceProjector) {
        RigExecSceneGeometryDescriptor descriptor;
        if (!RigExecTranslateSceneGeometry(scene, mover, pointsTarget,
                                           &descriptor, error))
            return false;
        out->push_back(std::move(descriptor));
        return true;
    }
    const auto mesh = pointsTarget.GetPrimPath();
    const auto *surface = source.Node(mesh);
    if (!surface || surface->fact.type != "Mesh")
        return Fail(error, "surface projector must move one mesh's points");
    RigExecGeometryRecord record;
    record.binding.moverPath = mover;
    record.binding.base = pointsTarget;
    record.binding.topologyCounts =
        mesh.AppendProperty(_tokens->faceVertexCounts);
    record.binding.topologyIndices =
        mesh.AppendProperty(_tokens->faceVertexIndices);
    if (!StaticAssetToMesh(scene, mesh, &record.binding.meshWorldInverse,
                           error))
        return false;
    auto provider = [&](const TfToken &name, SdfPath *value) {
        const auto paths = source.Targets(mover.AppendProperty(name));
        if (paths.size() > 1)
            return Fail(error,
                        "projector has more than one " + name.GetString());
        if (paths.empty())
            return true;
        const auto *node = source.Node(paths[0].GetPrimPath());
        if (!node || node->domain != RigExecSceneDomain::Provider)
            return Fail(error, "projector target is not a frame provider: " +
                                   paths[0].GetString());
        *value = paths[0].GetPrimPath();
        return true;
    };
    if (!provider(_tokens->rigExecSources, &record.binding.transform) ||
        !provider(_tokens->rigExecSourceSpace,
                  &record.binding.transformSpace) ||
        !provider(_tokens->rigExecSpace, &record.binding.carrySpace))
        return false;
    auto name = [&](const TfToken &attribute, const TfToken &fallback,
                    TfToken *value) {
        *value = fallback;
        const auto path = mover.AppendProperty(attribute);
        if (!source.Attribute(path))
            return true;
        RigExecSceneBoundInput input;
        VtValue boxed;
        if (!source.Bind(path, RigExecSceneReadRoute::Raw, &input, error) ||
            !source.Read(input, UsdTimeCode::Default(), &boxed, nullptr, error))
            return false;
        if (boxed.IsHolding<TfToken>())
            *value = boxed.UncheckedGet<TfToken>();
        return true;
    };
    for (bool dials : {false, true}) {
        TfToken primvar;
        if (!name(dials ? _tokens->rigExecShaderDialPrimvar
                        : _tokens->rigExecShaderPrimvar,
                  dials ? TfToken() : _tokens->eyeProjector, &primvar))
            return false;
        if (primvar.IsEmpty())
            continue;
        auto variant = record;
        variant.op = dials ? RigExecRevisionOp::ShaderDials
                           : RigExecRevisionOp::SurfaceProjector;
        if (dials) {
            variant.binding.transform = SdfPath();
            variant.binding.transformSpace = SdfPath();
            variant.binding.carrySpace = SdfPath();
            variant.binding.topologyCounts = SdfPath();
            variant.binding.topologyIndices = SdfPath();
            for (const auto &dial : source.Targets(
                     mover.AppendProperty(_tokens->rigExecShaderDialSources))) {
                if (!dial.IsPropertyPath())
                    return Fail(error,
                                "shader dial source must be a property: " +
                                    dial.GetString());
                if (variant.binding.shaderDials.size() == 16)
                    break;
                variant.binding.shaderDials.push_back(dial);
            }
        }
        const TfToken *primvarName = RigExecFindScenePrimvarName(
            scene, "primvars:" + primvar.GetString());
        if (!primvarName)
            return Fail(error, "projector primvar name was not captured: " +
                                   mover.GetString());
        const auto target = mesh.AppendProperty(*primvarName);
        RigExecSceneGeometryDescriptor descriptor;
        if (!RigExecTranslateSceneGeometry(scene, mover, target, &descriptor,
                                           error, &variant))
            return false;
        descriptor.pointsTarget = pointsTarget;
        descriptor.derived = true;
        descriptor.matrixOutput = true;
        descriptor.targetType = SdfValueTypeNames->Matrix4d;
        out->push_back(std::move(descriptor));
    }
    return true;
}
bool
RigExecTranslateSceneDerivedGeometry(
    const RigExecSceneDescriptors &scene, const SdfPath &pointsTarget,
    std::vector<RigExecSceneGeometryDescriptor> *out, std::string *error)
{
    if (!out)
        return Fail(error, "null derived geometry variants");
    out->clear();
    RigExecSceneCompileInputs source(scene);
    const auto owner = pointsTarget.GetPrimPath();
    const auto *node = source.Node(owner);
    if (!node)
        return Fail(error, "missing derived geometry owner");
    const auto authored = [&](const SdfPath &path) {
        const auto *attribute = source.Attribute(path);
        return attribute && attribute->fact.hasAuthoredValue ? attribute
                                                             : nullptr;
    };
    const bool mesh = node->fact.type == "Mesh";
    for (bool normals : {true, false}) {
        auto target =
            owner.AppendProperty(normals ? _tokens->normals : _tokens->extent);
        // On a mesh, primvars:normals, when authored, wins over normals.
        if (normals && mesh) {
            const auto primvar = owner.AppendProperty(_tokens->primvarsNormals);
            if (authored(primvar))
                target = primvar;
        }
        const auto *attribute = authored(target);
        if (!attribute)
            continue;
        if (normals && !mesh)
            return Fail(error, "authored normals on non-mesh points target");
        RigExecGeometryRecord record;
        record.op = normals ? RigExecRevisionOp::RecomputeNormals
                            : RigExecRevisionOp::RecomputeExtent;
        record.binding.moverPath = owner;
        record.binding.target = target;
        record.binding.topologyCounts =
            owner.AppendProperty(_tokens->faceVertexCounts);
        record.binding.topologyIndices =
            owner.AppendProperty(_tokens->faceVertexIndices);
        const auto widths = owner.AppendProperty(_tokens->widths);
        if (!normals)
            if (const auto *value = source.Attribute(widths))
                if (value->fact.hasAuthoredValue)
                    record.binding.widths = widths;
        if (normals) {
            TfToken interpolation, orientation;
            const auto found = attribute->fact.metadata.find(
                _tokens->interpolation.GetString());
            if (found != attribute->fact.metadata.end() &&
                found->second.IsHolding<TfToken>())
                interpolation = found->second.UncheckedGet<TfToken>();
            if (const auto *value = source.Attribute(
                    owner.AppendProperty(_tokens->orientation)))
                if (!value->inputs.empty() &&
                    value->inputs.front().raw.IsHolding<TfToken>())
                    orientation =
                        value->inputs.front().raw.UncheckedGet<TfToken>();
            const bool indexed =
                target.GetNameToken() == _tokens->primvarsNormals &&
                authored(owner.AppendProperty(_tokens->primvarsNormalsIndices));
            std::string why;
            if (!RigExecResolveNormalsLayout(target, interpolation, indexed,
                                             orientation, &record.binding,
                                             &why))
                return Fail(error, why);
        }
        RigExecSceneGeometryDescriptor descriptor;
        if (!RigExecTranslateSceneGeometry(scene, owner, target, &descriptor,
                                           error, &record))
            return false;
        descriptor.pointsTarget = pointsTarget;
        descriptor.derived = true;
        out->push_back(std::move(descriptor));
    }
    return true;
}

} // namespace rigExec
