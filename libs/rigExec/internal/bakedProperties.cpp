// Property revisions: immutable compile bindings, sampled typed inputs,
// graph bindings and publication.
#include "rigExecSchema/schemaNames.h"
#include "rigExecScene/propertyProgram.h"
#include "rigExec/api/bakedProgram.h"
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/bakedSlotDomains.h"
#include "rigExec/internal/bodyPurity.h"
#include "rigExec/internal/frozenContextInternal.h"
#include "rigExec/api/moverRegistry.h"
#include "rigExec/internal/movers/pathOperation.h"
#include "rigExec/internal/pathText.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/internal/rigEvaluatorPropertyBindings.h"
#include "bakedProgramImpl.h"
#include "bodyPurity.h"
#include "frozenContextInternal.h"
#include "movers/pathOperation.h"
#include "pathText.h"
#include "rigEvaluatorPropertyBindings.h"

#include "rigExecEvalCore/opSteps.h"
#include "rigExecEvalCore/propertyLookups.h"
#include "rigExecOps/property/mathOps.h"
#include "rigExec/api/gfPropertyMath.h"

#include "pxr/base/gf/half.h"
#include "pxr/base/gf/matrix2d.h"
#include "pxr/base/gf/matrix2f.h"
#include "pxr/base/gf/matrix3d.h"
#include "pxr/base/gf/matrix3f.h"
#include "pxr/base/gf/matrix4f.h"
#include "pxr/base/gf/quatd.h"
#include "pxr/base/gf/quatf.h"
#include "pxr/base/gf/quath.h"
#include "pxr/base/gf/vec2d.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec2h.h"
#include "pxr/base/gf/vec3d.h"
#include "pxr/base/gf/vec3h.h"
#include "pxr/base/gf/vec3i.h"
#include "pxr/base/gf/vec4d.h"
#include "pxr/base/gf/vec4f.h"
#include "pxr/base/gf/vec4h.h"
#include "pxr/base/tf/type.h"
#include "pxr/base/vt/array.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/base/vt/types.h"
#include "pxr/usd/usd/relationship.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace rigExec {

namespace {

// Interned at load; read at Build on the owning thread.
const TfToken kEnabled(SchemaAttrText::inputsEnabled);
const TfToken kDefaultWeight(SchemaAttrText::inputsDefaultWeight);
const TfToken kOperation(SchemaAttrText::rigExecOperation);
const TfToken kValue(SchemaAttrText::inputsValue);
const TfToken kMin(SchemaAttrText::inputsMin);
const TfToken kMax(SchemaAttrText::inputsMax);
const TfToken kKeys(SchemaAttrText::inputsKeys);
const TfToken kTangents(SchemaAttrText::inputsTangents);
const TfToken kWeightObject(SchemaAttrText::rigExecWeightObject);
const TfToken kInputElement(RigExecInputElementMetadataName);
const TfToken kFrozenWeightHopName("frozenWeightHop");
const SdfPath kFrozenWeightHop =
    SdfPath::AbsoluteRootPath().AppendChild(kFrozenWeightHopName);

using HeadType = RigExecBakedHeadValueType;
using Chain = RigExecBakedPropertyChain;

template <class T>
bool
BitSame(const T &a, const T &b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// The Gf payloads compared by their bytes hold their components and nothing
// else, so equal bytes are equal values.
static_assert(sizeof(GfVec2f) == 2 * sizeof(float) &&
                  sizeof(GfVec3f) == 3 * sizeof(float) &&
                  sizeof(GfVec4f) == 4 * sizeof(float) &&
                  sizeof(GfVec2d) == 2 * sizeof(double) &&
                  sizeof(GfVec3d) == 3 * sizeof(double) &&
                  sizeof(GfVec4d) == 4 * sizeof(double) &&
                  sizeof(GfVec2h) == 2 * sizeof(GfHalf) &&
                  sizeof(GfVec3h) == 3 * sizeof(GfHalf) &&
                  sizeof(GfVec4h) == 4 * sizeof(GfHalf) &&
                  sizeof(GfQuatf) == 4 * sizeof(float) &&
                  sizeof(GfQuatd) == 4 * sizeof(double) &&
                  sizeof(GfQuath) == 4 * sizeof(GfHalf) &&
                  sizeof(GfMatrix2f) == 4 * sizeof(float) &&
                  sizeof(GfMatrix3f) == 9 * sizeof(float) &&
                  sizeof(GfMatrix4f) == 16 * sizeof(float) &&
                  sizeof(GfMatrix2d) == 4 * sizeof(double) &&
                  sizeof(GfMatrix3d) == 9 * sizeof(double) &&
                  sizeof(GfMatrix4d) == 16 * sizeof(double) &&
                  sizeof(GfVec3i) == 3 * sizeof(int),
              "a bytes compare needs padding-free payloads");

/// One shared buffer, or one memcmp. Callers pass padding-free scalar and
/// Gf vector, quaternion or matrix elements.
template <class T>
bool
BitSameArray(const VtArray<T> &a, const VtArray<T> &b)
{
    static_assert(std::is_trivially_copyable_v<T>,
                  "a bytes compare needs plain elements");
    return a.IsIdentical(b) ||
           (a.size() == b.size() &&
            (a.empty() ||
             std::memcmp(a.cdata(), b.cdata(), a.size() * sizeof(T)) == 0));
}

// The TfType a head value type reads as.
TfType
TypeOf(HeadType type)
{
    switch (type) {
    case HeadType::Bool:
        return SdfValueTypeNames->Bool.GetType();
    case HeadType::Float:
        return SdfValueTypeNames->Float.GetType();
    case HeadType::Double:
        return SdfValueTypeNames->Double.GetType();
    case HeadType::Vec3f:
        return SdfValueTypeNames->Float3.GetType();
    case HeadType::Matrix4d:
        return SdfValueTypeNames->Matrix4d.GetType();
    case HeadType::Vec2fArray:
        return SdfValueTypeNames->Float2Array.GetType();
    case HeadType::Int:
        return SdfValueTypeNames->Int.GetType();
    case HeadType::Token:
        return SdfValueTypeNames->Token.GetType();
    case HeadType::Vec3d:
        return SdfValueTypeNames->Double3.GetType();
    case HeadType::Vec3fArray:
        return SdfValueTypeNames->Float3Array.GetType();
    }
    return TfType();
}

// The attribute's own value at \p time as \p type: the typed Get the read
// it restates makes, empty when that Get answers nothing.
template <class T>
VtValue
TypedGet(const UsdAttribute &attribute, UsdTimeCode time)
{
    T value;
    if (attribute.Get(&value, time)) {
        return VtValue(std::move(value));
    }
    return VtValue();
}

VtValue
SampleHead(const RigExecBakedHeadLeaf &leaf, UsdTimeCode time)
{
    if (!leaf.attribute || !leaf.typeMatches) {
        return VtValue();
    }
    switch (leaf.type) {
    case HeadType::Bool:
        return TypedGet<bool>(leaf.attribute, time);
    case HeadType::Float:
        return TypedGet<float>(leaf.attribute, time);
    case HeadType::Double:
        return TypedGet<double>(leaf.attribute, time);
    case HeadType::Vec3f:
        return TypedGet<GfVec3f>(leaf.attribute, time);
    case HeadType::Matrix4d:
        return TypedGet<GfMatrix4d>(leaf.attribute, time);
    case HeadType::Vec2fArray:
        return TypedGet<VtArray<GfVec2f>>(leaf.attribute, time);
    case HeadType::Int:
        return TypedGet<int>(leaf.attribute, time);
    case HeadType::Token:
        return TypedGet<TfToken>(leaf.attribute, time);
    case HeadType::Vec3d:
        return TypedGet<GfVec3d>(leaf.attribute, time);
    case HeadType::Vec3fArray:
        return TypedGet<VtVec3fArray>(leaf.attribute, time);
    }
    return VtValue();
}

bool
Varies(const UsdAttribute &attribute)
{
    // The predicate RigExecBakedClassifyInput applies: neither half
    // implies the other (a single time sample; a Ts spline).
    return attribute && (attribute.ValueMightBeTimeVarying() ||
                         attribute.GetNumTimeSamples() > 0);
}

HeadType
ArmType(Chain::Arm arm)
{
    switch (arm) {
    case Chain::Arm::Float:
        return HeadType::Float;
    case Chain::Arm::Double:
        return HeadType::Double;
    case Chain::Arm::Matrix4d:
        return HeadType::Matrix4d;
    case Chain::Arm::Vec3f:
        return HeadType::Vec3f;
    }
    return HeadType::Float;
}

// What Build binds a program's chains with.
struct BindState {
    RigExecBakedProgramImpl *program = nullptr;
    UsdAttribute consumer;
    HeadType consumerType = HeadType::Float;
    RigExecReadPhase consumerPhase;
    int consumerElement = -1;
    std::map<std::pair<SdfPath, int>, uint32_t> leafOf;
    std::unordered_map<SdfPath, int, SdfPath::Hash> chainOfTarget;
    std::unordered_map<SdfPath, int, SdfPath::Hash> recordOfConsumer;
    /// When set, receives each override slot this state creates.
    std::vector<SdfPath> *newSlots = nullptr;
    RigExecPathText pathText;

    int Slot(const SdfPath &path)
    {
        RigExecBakedProgramImpl &B = *program;
        const auto [it, inserted] = B.headOverrideSlots.emplace(
            path, uint32_t(B.headOverrideSlots.size()));
        if (inserted && newSlots) {
            newSlots->push_back(path);
        }
        return int(it->second);
    }

    // One leaf per (attribute, type), shared by every walk that reads it.
    int Leaf(const UsdAttribute &attribute, HeadType type)
    {
        RigExecBakedProgramImpl &B = *program;
        const auto key = std::make_pair(attribute.GetPath(), int(type));
        const auto found = leafOf.find(key);
        if (found != leafOf.end()) {
            return int(found->second);
        }
        RigExecBakedHeadLeaf leaf;
        leaf.path = attribute.GetPath();
        leaf.attribute = attribute;
        leaf.type = type;
        leaf.typeMatches =
            attribute && attribute.GetTypeName().GetType() == TypeOf(type);
        leaf.varying = Varies(attribute);
        const uint32_t index = uint32_t(B.headLeaves.size());
        B.headLeaves.push_back(std::move(leaf));
        leafOf.emplace(key, index);
        return int(index);
    }

    // Discovery indices identify producers; they never decide availability.
    // An unconnected input revised by its own chain retains its entering/raw
    // binding. Connected sources retain their exact phase producer identities.
    RigExecBakedWalkHop Hop(const UsdAttribute &attribute, int reader)
    {
        RigExecBakedWalkHop hop;
        hop.path = attribute.GetPath();
        hop.overrideSlot = Slot(hop.path);
        RigExecBakedProgramImpl &B = *program;
        if (consumer && hop.path != consumer.GetPath()) {
            RigExecCrossDomainRead read;
            read.consumer = consumer.GetPath();
            read.source = hop.path;
            read.reader = consumer.GetPrim().GetPath();
            read.phase = consumerPhase;
            bool cross = false;
            if (consumerType == HeadType::Vec3f && consumerElement >= 0 &&
                attribute.GetTypeName().GetType() ==
                    SdfValueTypeNames->Float3Array.GetType()) {
                read.kind = RigExecCrossDomainRead::Kind::PointElement;
                read.element = consumerElement;
                // A source with no mover chain is an ordinary sampled array.
                bool chain = false;
                for (const auto &candidate : B.chains)
                    chain = chain || candidate.target == hop.path;
                if (!chain)
                    read.rawLeaf = Leaf(attribute, HeadType::Vec3fArray);
                cross = true;
            } else if (consumerType == HeadType::Vec3fArray &&
                       attribute.GetTypeName().GetType() ==
                           SdfValueTypeNames->Float3Array.GetType()) {
                cross = RigExecBakedBindConnectionValue(
                    B, consumer.GetPath(), hop.path, consumerPhase, &read);
            } else if (consumerType == HeadType::Matrix4d &&
                       attribute.GetTypeName() == SdfValueTypeNames->Matrix4d &&
                       !chainOfTarget.count(hop.path)) {
                const auto provider = B.index.find(hop.path.GetPrimPath());
                if (provider != B.index.end() &&
                    hop.path.GetName() == SchemaAttrText::posedSpace) {
                    read.kind = RigExecCrossDomainRead::Kind::PoseFrame;
                    read.provider = provider->second;
                    cross = true;
                } else {
                    const auto space =
                        B.GetProviderProgram().attributeValues.find(hop.path);
                    if (space != B.GetProviderProgram().attributeValues.end()) {
                        read.kind = RigExecCrossDomainRead::Kind::SpaceValue;
                        read.spaceValue = int(space->second);
                        cross = true;
                    }
                }
            }
            if (cross) {
                read.unavailable =
                    "diag " + pathText(read.consumer) +
                    ": cross-domain input " + pathText(read.source) +
                    (read.element >= 0
                         ? " element " + std::to_string(read.element)
                         : std::string()) +
                    " is unavailable; using the typed fallback";
                hop.crossDomain = int(B.crossDomainReads.size());
                B.crossDomainReads.push_back(std::move(read));
            }
        }
        const auto chain = chainOfTarget.find(hop.path);
        const bool ownEnteringHead = chain != chainOfTarget.end() &&
                                     chain->second == reader && consumer &&
                                     hop.path == consumer.GetPath() &&
                                     !consumer.HasAuthoredConnections();
        if (chain != chainOfTarget.end() && !ownEnteringHead) {
            hop.chain = chain->second;
        }
        const auto record = recordOfConsumer.find(hop.path);
        if (record != recordOfConsumer.end()) {
            hop.record = record->second;
        }
        // A property revision's Float input connected to a pose
        // interpolator's publication (a pose weight; an AnimatedMaps
        // column, such as a step table's channel value, weight or active
        // flag) at a declared `final` phase reads that same-generation
        // value; undeclared, it reads the authored base like any other
        // connection. The revision step declares the PoseWeight read
        // (RigExecBakedBuildPropertySteps), so the shared graph orders it
        // after the interpolator, and a two-way wiring is a cycle there.
        if (consumer && hop.path != consumer.GetPath() &&
            consumerType == HeadType::Float && hop.crossDomain < 0 &&
            consumerPhase.kind == RigExecReadPhaseKind::Final &&
            reader != std::numeric_limits<int>::max()) {
            const auto pose = B.poseWeightIndex.find(hop.path);
            if (pose != B.poseWeightIndex.end()) {
                hop.poseWeight = pose->second;
            }
        }
        return hop;
    }

    // A typed phased record owns the source phase for this read. A later
    // target hop cannot replace Base/AtPrim with that target's Final. Keep
    // raw and override hops, and preserve mismatched double-tail records.
    std::set<uint32_t>
    SelectPhasedSources(std::vector<RigExecBakedWalkHop> *hops, HeadType readAs,
                        int reader, std::set<uint32_t> selected = {})
    {
        // Ordinary readers retain conditional Final fallbacks and typed shadows.
        // Only a property revision owns an entering phase for its source walk.
        if (reader == std::numeric_limits<int>::max())
            return selected;
        const RigExecBakedProgramImpl &B = *program;
        for (auto &hop : *hops) {
            if (hop.chain >= 0 && selected.count(uint32_t(hop.chain)))
                hop.chain = -1;
            if (hop.record >= 0) {
                const auto &record = B.propertyRecords[size_t(hop.record)];
                if (record.consumerType.GetType() == TypeOf(readAs))
                    selected.insert(record.chain);
            }
        }
        return selected;
    }

    // GetAttribute<double>'s walk from \p from, with its own cycle guard.
    void DoubleTail(const UsdAttribute &from, int reader,
                    std::vector<RigExecBakedWalkHop> *out,
                    std::set<uint32_t> selected = {})
    {
        std::set<SdfPath> visiting;
        UsdAttribute a = from;
        while (a && visiting.insert(a.GetPath()).second) {
            RigExecBakedWalkHop hop = Hop(a, reader);
            hop.leaf = Leaf(a, HeadType::Double);
            out->push_back(std::move(hop));
            SdfPathVector connections;
            if (a.HasAuthoredConnections()) {
                a.GetConnections(&connections);
            }
            if (connections.size() != 1) {
                break;
            }
            a = a.GetPrim().GetStage()->GetAttributeAtPath(connections[0]);
        }
        SelectPhasedSources(out, HeadType::Double, reader, std::move(selected));
    }

    // _PinnedRead's arms as a walk: no attribute, an unconnected one (the
    // overlay at its own path, else its own value), or a connected one
    // (RigExecResolvedInputs::GetAttribute, hop for hop). \p pinned false
    // takes GetAttribute's walk for an unconnected attribute too, whose
    // float read of a double is the double read, cast.
    RigExecBakedWalk Walk(const UsdAttribute &attribute, HeadType type,
                          int reader, bool pinned = true)
    {
        consumer = attribute;
        consumerType = type;
        consumerPhase = RigExecReadPhase();
        consumerElement = -1;
        if (attribute) {
            std::string error;
            if (!RigExecResolveReadPhase(attribute, &consumerPhase, &error))
                program->crossDomainErrors.push_back(error);
            if (attribute.HasAuthoredMetadata(kInputElement)) {
                VtValue element;
                attribute.GetMetadata(kInputElement, &element);
                if (type != HeadType::Vec3f || !element.IsHolding<int>() ||
                    element.UncheckedGet<int>() < 0)
                    program->crossDomainErrors.push_back(
                        attribute.GetPath().GetString() +
                        ": rigExecInputElement requires a nonnegative int on a "
                        "Vec3f input");
                else
                    consumerElement = element.UncheckedGet<int>();
            }
        }
        RigExecBakedWalk walk;
        walk.type = type;
        if (!attribute) {
            return walk;
        }
        if (pinned && !attribute.HasAuthoredConnections()) {
            walk.flavour = RigExecBakedWalk::Flavour::Pinned;
            RigExecBakedWalkHop hop = Hop(attribute, reader);
            // A record's consumer is connected by definition.
            hop.record = -1;
            hop.leaf = Leaf(attribute, type);
            walk.hops.push_back(std::move(hop));
            return walk;
        }
        walk.flavour = RigExecBakedWalk::Flavour::Connected;
        const bool readsDouble =
            type == HeadType::Float || type == HeadType::Bool;
        // A float or bool read of a double attribute is GetAttribute<double>
        // from it, cast: no overlay of its own type is consulted at its head.
        if (readsDouble &&
            attribute.GetTypeName() == SdfValueTypeNames->Double) {
            DoubleTail(attribute, reader, &walk.doubleHops);
            return walk;
        }
        std::set<SdfPath> visiting;
        std::vector<UsdAttribute> attributes;
        UsdAttribute a = attribute;
        while (a && visiting.insert(a.GetPath()).second) {
            walk.hops.push_back(Hop(a, reader));
            attributes.push_back(a);
            if (readsDouble && a.GetTypeName() == SdfValueTypeNames->Double) {
                auto selected = SelectPhasedSources(&walk.hops, type, reader);
                DoubleTail(a, reader, &walk.doubleHops, std::move(selected));
                // The fallback over these hops is never reached.
                return walk;
            }
            SdfPathVector connections;
            if (a.HasAuthoredConnections()) {
                a.GetConnections(&connections);
            }
            if (connections.size() != 1) {
                break;
            }
            a = a.GetPrim().GetStage()->GetAttributeAtPath(connections[0]);
        }
        for (size_t i = 0; i < walk.hops.size(); ++i) {
            walk.hops[i].leaf = Leaf(attributes[i], type);
        }
        SelectPhasedSources(&walk.hops, type, reader);
        return walk;
    }

    // A read after the head tier: GetAttribute's walk from \p attribute,
    // on which every chain and record counts. -1 when no hop is a chain
    // target or a record consumer, so the published overlay can hold
    // nothing there but overrides.
    int ReaderWalk(const UsdAttribute &attribute, HeadType type,
                   bool rawFallback)
    {
        if (!attribute) {
            return -1;
        }
        RigExecBakedProgramImpl &B = *program;
        // Walk() files leaves and slots as it goes; a walk that meets
        // nothing takes them back, so only walks a chain can answer add
        // head leaves (and frozen samples).
        const size_t leafCount = B.headLeaves.size();
        const size_t slotCount = B.headOverrideSlots.size();
        // The slots this walk creates, so taking them back touches only them.
        std::vector<SdfPath> walkSlots;
        std::vector<SdfPath> *const outerSlots = newSlots;
        newSlots = &walkSlots;
        RigExecBakedReaderWalk reader;
        reader.walk = Walk(attribute, type, std::numeric_limits<int>::max(),
                           /*pinned=*/false);
        newSlots = outerSlots;
        bool meets = false;
        std::set<uint32_t> leaves, slots;
        for (const std::vector<RigExecBakedWalkHop> *hops :
             {&reader.walk.hops, &reader.walk.doubleHops}) {
            for (const RigExecBakedWalkHop &hop : *hops) {
                meets = meets || hop.chain >= 0 || hop.record >= 0 ||
                        hop.crossDomain >= 0;
                if (hop.leaf >= 0) {
                    leaves.insert(uint32_t(hop.leaf));
                }
                if (hop.overrideSlot >= 0) {
                    slots.insert(uint32_t(hop.overrideSlot));
                }
            }
        }
        if (!meets) {
            // Leaf() appended this walk's leaves, each under a new key.
            for (size_t i = leafCount; i < B.headLeaves.size(); ++i) {
                const auto found = leafOf.find(std::make_pair(
                    B.headLeaves[i].path, int(B.headLeaves[i].type)));
                if (found != leafOf.end() && found->second >= leafCount) {
                    leafOf.erase(found);
                }
            }
            B.headLeaves.resize(leafCount);
            for (const SdfPath &path : walkSlots) {
                const auto found = B.headOverrideSlots.find(path);
                if (found != B.headOverrideSlots.end() &&
                    found->second >= slotCount) {
                    B.headOverrideSlots.erase(found);
                }
            }
            return -1;
        }
        if (outerSlots) {
            outerSlots->insert(outerSlots->end(), walkSlots.begin(),
                               walkSlots.end());
        }
        reader.head = attribute.GetPath();
        if (rawFallback) {
            reader.rawLeaf = Leaf(attribute, type);
            leaves.insert(uint32_t(reader.rawLeaf));
        }
        reader.leaves.assign(leaves.begin(), leaves.end());
        reader.slots.assign(slots.begin(), slots.end());
        B.readerWalks.push_back(std::move(reader));
        return int(B.readerWalks.size()) - 1;
    }
};

template <class T> HeadType HeadTypeOf();
template <>
HeadType
HeadTypeOf<double>()
{
    return HeadType::Double;
}
template <>
HeadType
HeadTypeOf<float>()
{
    return HeadType::Float;
}
template <>
HeadType
HeadTypeOf<int>()
{
    return HeadType::Int;
}
template <>
HeadType
HeadTypeOf<bool>()
{
    return HeadType::Bool;
}
template <>
HeadType
HeadTypeOf<TfToken>()
{
    return HeadType::Token;
}
template <>
HeadType
HeadTypeOf<GfMatrix4d>()
{
    return HeadType::Matrix4d;
}
template <>
HeadType
HeadTypeOf<GfVec3d>()
{
    return HeadType::Vec3d;
}
template <>
HeadType
HeadTypeOf<GfVec3f>()
{
    return HeadType::Vec3f;
}

// The head type a path-leaf key reads through the resolved inputs as, or
// false for a read no compiled producer can answer, or one at
// Default (head leaves hold the run's time).
bool
PathLeafHeadType(const RigExecRevisionLeafKey &key,
                 const UsdAttribute &attribute, HeadType *type)
{
    using Flavour = RigExecRevisionLeafFlavour;
    using Type = RigExecRevisionLeafType;
    if ((key.flavour != Flavour::Resolved &&
         key.flavour != Flavour::ResolvedOnly) ||
        key.time != RigExecRevisionLeafTime::AtTime) {
        return false;
    }
    switch (key.type) {
    case Type::Bool:
        *type = HeadType::Bool;
        return true;
    case Type::Int:
        *type = HeadType::Int;
        return true;
    case Type::Float:
        *type = HeadType::Float;
        return true;
    case Type::Double:
        *type = HeadType::Double;
        return true;
    case Type::Vec3f:
        *type = HeadType::Vec3f;
        return true;
    case Type::Vec3fArray:
        *type = HeadType::Vec3fArray;
        return true;
    case Type::Token:
        *type = HeadType::Token;
        return true;
    case Type::Vec3d:
        *type = HeadType::Vec3d;
        return true;
    case Type::Matrix4d:
        *type = HeadType::Matrix4d;
        return true;
    case Type::Dial:
        // RigExecReadProjectorTarget reads a float dial as a float.
        *type = attribute && attribute.GetTypeName() == SdfValueTypeNames->Float
                    ? HeadType::Float
                    : HeadType::Double;
        return true;
    default:
        return false;
    }
}

// What stands in the generation's resolved inputs at \p hop while a head op
// runs: the overlay _EvaluatePropertyChains reads at that point, which holds
// the interactive overrides and every earlier chain's publication.
const VtValue *
Overlay(const RigExecBakedProgramImpl &B, const RigExecBakedWalkHop &hop)
{
    const VtValue *standing =
        hop.overrideSlot >= 0 &&
                !B.headOverrides[size_t(hop.overrideSlot)].IsEmpty()
            ? &B.headOverrides[size_t(hop.overrideSlot)]
            : nullptr;
    if (hop.chain >= 0) {
        // publishTarget replaces the override with the result.
        const Chain &chain = B.propertyChains[size_t(hop.chain)];
        const uint32_t final =
            chain.versionBase + uint32_t(chain.revisions.size());
        return B.propertyVersionValid[final] ? &B.chainFinal[size_t(hop.chain)]
                                             : standing;
    }
    if (hop.record >= 0) {
        // An override on any hop of the record stands the reader aside.
        if (standing) {
            return standing;
        }
        const RigExecBakedPropertyRecord &record =
            B.propertyRecords[size_t(hop.record)];
        const Chain &chain = B.propertyChains[record.chain];
        const uint32_t source =
            chain.versionBase +
            uint32_t(std::min(record.applied, chain.revisions.size()));
        if (B.recordStoodAside[size_t(hop.record)] ||
            !B.propertyVersionValid[source]) {
            return nullptr;
        }
        return &B.recordValues[size_t(hop.record)];
    }
    return standing;
}

const VtValue *
LeafValue(const RigExecBakedProgramImpl &B, const RigExecBakedWalkHop &hop)
{
    return hop.leaf >= 0 ? &B.headLeaves[size_t(hop.leaf)].value : nullptr;
}

// GetAttribute<double>'s recursion over a float or bool walk's double tail,
// cast.
template <class T>
bool
ResolveDouble(const RigExecBakedProgramImpl &B, const RigExecBakedWalk &walk,
              T *out)
{
    for (const RigExecBakedWalkHop &hop : walk.doubleHops) {
        const VtValue *v = Overlay(B, hop);
        if (v && v->IsHolding<double>()) {
            *out = static_cast<T>(v->UncheckedGet<double>());
            return true;
        }
    }
    for (auto it = walk.doubleHops.rbegin(); it != walk.doubleHops.rend();
         ++it) {
        const VtValue *v = LeafValue(B, *it);
        if (v && v->IsHolding<double>()) {
            *out = static_cast<T>(v->UncheckedGet<double>());
            return true;
        }
    }
    return false;
}

} // namespace

/// \p walk's value as the read it restates answers it, or false where that
/// read answers nothing (and its caller keeps its fallback). Pure: no stage,
/// no path work, no lock.
template <class T>
bool
RigExecBakedResolveWalk(const RigExecBakedProgramImpl &B,
                        const RigExecBakedWalk &walk, T *out)
{
    using Flavour = RigExecBakedWalk::Flavour;
    switch (walk.flavour) {
    case Flavour::Absent:
        return false;
    case Flavour::Pinned: {
        const RigExecBakedWalkHop &hop = walk.hops.front();
        const VtValue *v = Overlay(B, hop);
        if (v && v->IsHolding<T>()) {
            *out = v->UncheckedGet<T>();
            return true;
        }
        VtValue cross;
        if (RigExecBakedReadCrossDomain(B, hop.crossDomain, &cross) &&
            cross.IsHolding<T>()) {
            *out = cross.UncheckedGet<T>();
            return true;
        }
        v = LeafValue(B, hop);
        if (v && v->IsHolding<T>()) {
            *out = v->UncheckedGet<T>();
            return true;
        }
        return false;
    }
    case Flavour::Connected:
        for (const RigExecBakedWalkHop &hop : walk.hops) {
            // An interpolator publication stands where it is met, as in
            // RigExecBakedReadWeightScalar.
            if constexpr (std::is_same_v<T, float>) {
                if (hop.poseWeight >= 0 &&
                    size_t(hop.poseWeight) < B.poseWeights.size()) {
                    *out = B.poseWeights[size_t(hop.poseWeight)];
                    return true;
                }
            }
            const VtValue *v = Overlay(B, hop);
            if (v && v->IsHolding<T>()) {
                *out = v->UncheckedGet<T>();
                return true;
            }
        }
        for (const RigExecBakedWalkHop &hop : walk.hops) {
            VtValue cross;
            if (RigExecBakedReadCrossDomain(B, hop.crossDomain, &cross) &&
                cross.IsHolding<T>()) {
                *out = cross.UncheckedGet<T>();
                return true;
            }
        }
        if (!walk.doubleHops.empty()) {
            if constexpr (RigExecReadsDouble<T>) {
                return ResolveDouble(B, walk, out);
            } else {
                return false;
            }
        }
        // The nearest readable upstream value, deepest first.
        for (auto it = walk.hops.rbegin(); it != walk.hops.rend(); ++it) {
            if constexpr (std::is_same_v<T, VtVec3fArray>) {
                if (it->crossDomain >= 0 &&
                    size_t(it->crossDomain) < B.crossDomainReads.size() &&
                    B.crossDomainReads[size_t(it->crossDomain)].kind ==
                        RigExecCrossDomainRead::Kind::Points)
                    continue; // a missing selected producer cannot become its authored source
            }
            const VtValue *v = LeafValue(B, *it);
            if (v && v->IsHolding<T>()) {
                *out = v->UncheckedGet<T>();
                return true;
            }
        }
        return false;
    }
    return false;
}

bool
RigExecBakedHeadValueSame(const VtValue &a, const VtValue &b)
{
    if (a.IsEmpty() || b.IsEmpty()) {
        return a.IsEmpty() && b.IsEmpty();
    }
    // By typeid: TfType lookups take the type registry's lock.
    if (a.GetTypeid() != b.GetTypeid()) {
        return false;
    }
    if (a.IsHolding<bool>()) {
        return a.UncheckedGet<bool>() == b.UncheckedGet<bool>();
    }
    if (a.IsHolding<int>()) {
        return a.UncheckedGet<int>() == b.UncheckedGet<int>();
    }
    // Every floating-point scalar, vector, quaternion and matrix, alone or
    // in an array, by its bytes, as the operation keys box it: a signed zero
    // or a NaN payload that moved is a change, and an equal NaN is not.
    // Integral, text and path values fall through to operator==, which is
    // already exact for them.
#define RIGEXEC_HEAD_BITS(T)                                                   \
    if (a.IsHolding<T>()) {                                                    \
        return BitSame(a.UncheckedGet<T>(), b.UncheckedGet<T>());              \
    }                                                                          \
    if (a.IsHolding<VtArray<T>>()) {                                           \
        return BitSameArray(a.UncheckedGet<VtArray<T>>(),                      \
                            b.UncheckedGet<VtArray<T>>());                     \
    }
    RIGEXEC_HEAD_BITS(float)
    RIGEXEC_HEAD_BITS(double)
    RIGEXEC_HEAD_BITS(GfVec3f)
    RIGEXEC_HEAD_BITS(GfVec3d)
    RIGEXEC_HEAD_BITS(GfMatrix4d)
    RIGEXEC_HEAD_BITS(GfVec2f)
    RIGEXEC_HEAD_BITS(GfVec2d)
    RIGEXEC_HEAD_BITS(GfVec4f)
    RIGEXEC_HEAD_BITS(GfVec4d)
    RIGEXEC_HEAD_BITS(GfQuatf)
    RIGEXEC_HEAD_BITS(GfQuatd)
    RIGEXEC_HEAD_BITS(GfMatrix2d)
    RIGEXEC_HEAD_BITS(GfMatrix3d)
    RIGEXEC_HEAD_BITS(GfMatrix2f)
    RIGEXEC_HEAD_BITS(GfMatrix3f)
    RIGEXEC_HEAD_BITS(GfMatrix4f)
    RIGEXEC_HEAD_BITS(GfHalf)
    RIGEXEC_HEAD_BITS(GfVec2h)
    RIGEXEC_HEAD_BITS(GfVec3h)
    RIGEXEC_HEAD_BITS(GfVec4h)
    RIGEXEC_HEAD_BITS(GfQuath)
#undef RIGEXEC_HEAD_BITS
    if (a.IsHolding<VtIntArray>()) {
        return BitSameArray(a.UncheckedGet<VtIntArray>(),
                            b.UncheckedGet<VtIntArray>());
    }
    if (a.IsHolding<VtVec3iArray>()) {
        return BitSameArray(a.UncheckedGet<VtVec3iArray>(),
                            b.UncheckedGet<VtVec3iArray>());
    }
    return a == b;
}

// Reads after the head tier.

namespace {

template <class T>
bool
ResolveReader(const RigExecBakedProgramImpl &B, int walk, T *out)
{
    return walk >= 0 && size_t(walk) < B.readerWalks.size() &&
           RigExecBakedResolveWalk(B, B.readerWalks[size_t(walk)].walk, out);
}

} // namespace

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              double *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              float *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              int *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              bool *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              TfToken *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              GfMatrix4d *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              GfVec3d *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              GfVec3f *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              VtVec3fArray *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveReaderWalk(const RigExecBakedProgramImpl &B, int walk,
                              VtArray<GfVec2f> *out)
{
    return ResolveReader(B, walk, out);
}

bool
RigExecBakedResolveWalkValue(const RigExecBakedProgramImpl &B,
                             const RigExecBakedWalk &walk, VtValue *out)
{
    if (!out)
        return false;
    *out = VtValue();
    const auto resolve = [&](auto value) {
        if (!RigExecBakedResolveWalk(B, walk, &value))
            return false;
        *out = VtValue(value);
        return true;
    };
    switch (walk.type) {
    case RigExecBakedHeadValueType::Bool:
        return resolve(false);
    case RigExecBakedHeadValueType::Float:
        return resolve(float(0));
    case RigExecBakedHeadValueType::Double:
        return resolve(double(0));
    case RigExecBakedHeadValueType::Int:
        return resolve(int(0));
    case RigExecBakedHeadValueType::Token:
        return resolve(TfToken());
    case RigExecBakedHeadValueType::Matrix4d:
        return resolve(GfMatrix4d(1));
    case RigExecBakedHeadValueType::Vec3d:
        return resolve(GfVec3d(0));
    case RigExecBakedHeadValueType::Vec3f:
        return resolve(GfVec3f(0));
    case RigExecBakedHeadValueType::Vec3fArray:
        return resolve(VtVec3fArray());
    case RigExecBakedHeadValueType::Vec2fArray:
        return resolve(VtArray<GfVec2f>());
    }
    return false;
}

bool
RigExecBakedReadIsShadowed(
    const RigExecBakedProgramImpl &B,
    const std::vector<std::pair<uint32_t, uint32_t>> &shadowed, uint32_t id)
{
    bool found = false;
    for (const auto &[version, record] : shadowed) {
        if (version != id) {
            continue;
        }
        if (B.recordStoodAside[record]) {
            return false;
        }
        found = true;
    }
    return found;
}

void
RigExecBakedNoteReaderWalks(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    for (size_t w = 0; w < B.readerWalks.size(); ++w) {
        const RigExecBakedReaderWalk &reader = B.readerWalks[w];
        bool moved = false;
        for (const uint32_t leaf : reader.leaves) {
            moved = moved || B.headLeaves[leaf].changed;
        }
        for (const uint32_t slot : reader.slots) {
            moved = moved || B.headOverrideMoved[slot];
        }
        for (const uint32_t id : reader.versions) {
            moved =
                moved || (B.propertyChanged[id] &&
                          !RigExecBakedReadIsShadowed(B, reader.shadowed, id));
        }
        B.readerWalkMoved[w] = moved ? 1 : 0;
        B.readerWalkChanged[w] = 0;
    }
}

namespace {

// _LeafRead's Resolved (the walk, else the head's own value) and
// ResolvedOnly (the walk) arms over \p fallback.
template <class T>
T
WalkedPathRead(const RigExecBakedProgramImpl &B, int walk, bool raw, T value)
{
    if (RigExecBakedResolveReaderWalk(B, walk, &value) || !raw) {
        return value;
    }
    const int leaf = B.readerWalks[size_t(walk)].rawLeaf;
    if (leaf >= 0 && B.headLeaves[size_t(leaf)].value.IsHolding<T>()) {
        value = B.headLeaves[size_t(leaf)].value.UncheckedGet<T>();
    }
    return value;
}

template <class T>
VtValue
WalkedPathSample(const RigExecBakedProgramImpl &B,
                 const RigExecRevisionLeafKey &key, int walk)
{
    const T fallback =
        key.fallback.IsHolding<T>() ? key.fallback.UncheckedGet<T>() : T();
    return VtValue(WalkedPathRead<T>(
        B, walk, key.flavour == RigExecRevisionLeafFlavour::Resolved,
        fallback));
}

} // namespace

VtValue
RigExecBakedSampleWalkedPathLeaf(const RigExecBakedProgramImpl &B,
                                 const RigExecRevisionLeafKey &key, int walk)
{
    using Type = RigExecRevisionLeafType;
    switch (key.type) {
    case Type::Bool:
        return WalkedPathSample<bool>(B, key, walk);
    case Type::Int:
        return WalkedPathSample<int>(B, key, walk);
    case Type::Float:
        return WalkedPathSample<float>(B, key, walk);
    case Type::Double:
        return WalkedPathSample<double>(B, key, walk);
    case Type::Vec3f:
        return WalkedPathSample<GfVec3f>(B, key, walk);
    case Type::Vec3fArray: {
        VtVec3fArray value;
        if (RigExecBakedResolveReaderWalk(B, walk, &value))
            return VtValue(value);
        if (key.flavour == RigExecRevisionLeafFlavour::Resolved) {
            const int leaf = B.readerWalks[size_t(walk)].rawLeaf;
            if (leaf >= 0 &&
                B.headLeaves[size_t(leaf)].value.IsHolding<VtVec3fArray>())
                return B.headLeaves[size_t(leaf)].value;
        }
        return key.fallback;
    }
    case Type::Token:
        return WalkedPathSample<TfToken>(B, key, walk);
    case Type::Vec3d:
        return WalkedPathSample<GfVec3d>(B, key, walk);
    case Type::Matrix4d:
        return WalkedPathSample<GfMatrix4d>(B, key, walk);
    case Type::Dial:
        // A float dial reads as a float and widens; any other as a double.
        if (B.readerWalks[size_t(walk)].walk.type == HeadType::Float) {
            return VtValue(double(WalkedPathRead<float>(B, walk, true, 0.0f)));
        }
        return VtValue(WalkedPathRead<double>(B, walk, true, 0.0));
    default:
        break;
    }
    return key.fallback;
}

RigExecBakedReaderWalk
RigExecBakedBuildWeightScalarRead(RigExecBakedProgramImpl *program,
                                  const UsdAttribute &attribute,
                                  const std::vector<int> &available,
                                  RigExecBakedWeightScalarReadIndex *index)
{
    RigExecBakedWeightScalarReadIndex fresh;
    RigExecBakedWeightScalarReadIndex &I = index ? *index : fresh;
    RigExecBakedProgramImpl &B = *program;
    // The index is only valid while the program grows under it.
    if (I.leavesIndexed > B.headLeaves.size() ||
        I.leavesFrozen > B.headLeaves.size() ||
        I.slotsNamed > B.headOverrideSlots.size() ||
        (I.versionsBuilt && (I.versionChains != B.propertyChains.size() ||
                             I.versionRecords != B.propertyRecords.size()))) {
        I = RigExecBakedWeightScalarReadIndex();
    }
    // First leaf wins per (path, type), in leaf order.
    for (size_t i = I.leavesIndexed; i < B.headLeaves.size(); ++i) {
        const auto &leaf = B.headLeaves[i];
        I.leafOf.emplace(std::make_pair(leaf.path, int(leaf.type)),
                         uint32_t(i));
    }
    if (!I.versionsBuilt) {
        for (size_t c = 0; c < B.propertyChains.size(); ++c) {
            const auto &chain = B.propertyChains[c];
            I.versions[chain.target].emplace_back(
                int(c), chain.versionBase + uint32_t(chain.revisions.size()));
            for (uint32_t r : chain.records)
                I.versions[B.propertyRecords[r].consumer].emplace_back(
                    int(c), B.propertyRecords[r].id);
        }
        I.versionChains = B.propertyChains.size();
        I.versionRecords = B.propertyRecords.size();
        I.versionsBuilt = true;
    }
    // Slots that existed before this read and are not yet named.
    std::vector<SdfPath> newSlots;
    if (I.slotsNamed != B.headOverrideSlots.size()) {
        for (const auto &[path, slot] : B.headOverrideSlots)
            newSlots.push_back(path);
    }

    BindState state;
    state.program = program;
    state.leafOf = std::move(I.leafOf);
    state.newSlots = &newSlots;
    RigExecBakedReaderWalk read;
    read.head = attribute ? attribute.GetPath() : SdfPath();
    read.walk = state.Walk(attribute, HeadType::Float,
                           std::numeric_limits<int>::max(), false);
    // The walk's own leaves entered leafOf as it made them.
    I.leafOf = std::move(state.leafOf);
    for (size_t i = I.leavesIndexed; i < B.headLeaves.size(); ++i) {
        const auto &leaf = B.headLeaves[i];
        I.leafOf.emplace(std::make_pair(leaf.path, int(leaf.type)),
                         uint32_t(i));
    }
    I.leavesIndexed = B.headLeaves.size();

    std::vector<char> isAvailable(B.propertyChains.size(), 0);
    for (int c : available)
        isAvailable[size_t(c)] = 1;
    std::set<uint32_t> leaves, slots, versions;
    for (const auto *hops : {&read.walk.hops, &read.walk.doubleHops}) {
        for (const auto &hop : *hops) {
            if (hop.leaf >= 0)
                leaves.insert(uint32_t(hop.leaf));
            if (hop.overrideSlot >= 0)
                slots.insert(uint32_t(hop.overrideSlot));
            const auto found = I.versions.find(hop.path);
            if (found == I.versions.end())
                continue;
            for (const auto &[chain, version] : found->second)
                if (isAvailable[size_t(chain)])
                    versions.insert(version);
        }
    }
    read.leaves.assign(leaves.begin(), leaves.end());
    read.slots.assign(slots.begin(), slots.end());
    read.versions.assign(versions.begin(), versions.end());
    for (size_t i = I.leavesFrozen; i < B.headLeaves.size(); ++i) {
        auto &leaf = B.headLeaves[i];
        if (leaf.typeMatches && leaf.frozenKey.IsEmpty() &&
            leaf.path.IsPropertyPath())
            leaf.frozenKey = leaf.path.AppendTarget(kFrozenWeightHop);
    }
    I.leavesFrozen = B.headLeaves.size();
    for (const SdfPath &path : newSlots) {
        if (path.IsPrimPropertyPath())
            B.headOverrideSlotsByName.emplace(
                std::make_pair(path.GetParentPath(), path.GetNameToken()),
                B.headOverrideSlots.at(path));
    }
    I.slotsNamed = B.headOverrideSlots.size();
    return read;
}

float
RigExecBakedReadWeightScalar(const RigExecBakedProgramImpl &B,
                             const RigExecBakedReaderWalk &read,
                             const std::vector<int> &available, float fallback)
{
    const auto overlay =
        [&](const RigExecBakedWalkHop &hop) -> const VtValue * {
        const VtValue *value =
            hop.overrideSlot >= 0 &&
                    size_t(hop.overrideSlot) < B.headOverrides.size() &&
                    !B.headOverrides[size_t(hop.overrideSlot)].IsEmpty()
                ? &B.headOverrides[size_t(hop.overrideSlot)]
                : nullptr;
        // Publication is target then records, chain by chain. Later writers
        // replace earlier ones even when an input path also names a target.
        for (int c : available) {
            const auto &chain = B.propertyChains[size_t(c)];
            bool relevant = chain.target == hop.path;
            if (!relevant)
                for (uint32_t r : chain.records)
                    if (B.propertyRecords[r].consumer == hop.path) {
                        relevant = true;
                        break;
                    }
            if (!relevant)
                continue;
            const uint32_t final =
                chain.versionBase + uint32_t(chain.revisions.size());
            if (chain.target == hop.path && B.propertyVersionValid[final])
                value = &B.chainFinal[size_t(c)];
            for (uint32_t r : chain.records) {
                const auto &record = B.propertyRecords[r];
                const uint32_t source =
                    chain.versionBase +
                    uint32_t(std::min(record.applied, chain.revisions.size()));
                if (record.consumer == hop.path && !B.recordStoodAside[r] &&
                    B.propertyVersionValid[source])
                    value = &B.recordValues[r];
            }
        }
        return value;
    };
    const auto resolve = [&](const std::vector<RigExecBakedWalkHop> &hops,
                             bool asDouble, double *out) {
        const auto convert = [&](const VtValue *v) {
            if (!v)
                return false;
            if (asDouble && v->IsHolding<double>()) {
                *out = v->UncheckedGet<double>();
                return true;
            }
            if (!asDouble && v->IsHolding<float>()) {
                *out = v->UncheckedGet<float>();
                return true;
            }
            return false;
        };
        for (const auto &hop : hops) {
            // Interpolator publications are Float values; a fresh Double
            // traversal keeps its typed policy and does not widen them.
            if (!asDouble && hop.poseWeight >= 0) {
                *out = B.poseWeights[size_t(hop.poseWeight)];
                return true;
            }
            if (convert(overlay(hop)))
                return true;
        }
        for (auto h = hops.rbegin(); h != hops.rend(); ++h)
            if (h->leaf >= 0 && convert(&B.headLeaves[size_t(h->leaf)].value))
                return true;
        return false;
    };
    double value = fallback;
    // Float overlays precede a fresh Double traversal; raw float fallbacks
    // are unreachable once GetAttribute recurses to Double.
    if (!read.walk.doubleHops.empty()) {
        for (const auto &hop : read.walk.hops) {
            if (hop.poseWeight >= 0)
                return B.poseWeights[size_t(hop.poseWeight)];
            const VtValue *v = overlay(hop);
            if (v && v->IsHolding<float>())
                return v->UncheckedGet<float>();
        }
        return resolve(read.walk.doubleHops, true, &value) ? float(value)
                                                           : fallback;
    }
    return resolve(read.walk.hops, false, &value) ? float(value) : fallback;
}
// Build.

void
RigExecBakedProgram::_BindPropertyChains(const RigExecRigEvaluator &E,
                                         RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    B.propertyChains.clear();
    B.propertyRecords.clear();
    B.crossDomainReads.clear();
    RigExecBakedCaptureCrossDomainOrder(&B);
    B.headLeaves.clear();
    B.headOverrideSlots.clear();
    B.headOverrideSlotsByName.clear();
    BindState state;
    state.program = &B;

    // The chains, in _propertyChainOrder, which is the order the evaluator
    // binds and runs them in.
    std::vector<const std::vector<RigExecRigEvaluator::_PropertyRevision> *>
        revisionsOf;
    for (const SdfPath &target : E._propertyChainOrder) {
        const auto found = E._propertyChains.find(target);
        if (found == E._propertyChains.end()) {
            continue;
        }
        state.chainOfTarget.emplace(target, int(B.propertyChains.size()));
        Chain chain;
        chain.target = target;
        chain.linePrefix = "property chain " + state.pathText(target);
        B.propertyChains.push_back(std::move(chain));
        revisionsOf.push_back(&found->second);
    }
    // Their phased records, chain by chain in _phasedConnections order.
    for (size_t c = 0; c < B.propertyChains.size(); ++c) {
        Chain &chain = B.propertyChains[c];
        for (const RigExecPhasedConnection &connection : E._phasedConnections) {
            if (connection.target != chain.target) {
                continue;
            }
            RigExecBakedPropertyRecord record;
            record.chain = uint32_t(c);
            record.consumer = connection.consumer;
            record.consumerType = connection.consumerType;
            record.applied = connection.applied;
            for (const SdfPath &hop : connection.hops) {
                record.hopSlots.push_back(state.Slot(hop));
            }
            state.recordOfConsumer.emplace(connection.consumer,
                                           int(B.propertyRecords.size()));
            chain.records.push_back(uint32_t(B.propertyRecords.size()));
            B.propertyRecords.push_back(std::move(record));
        }
    }
    const UsdStageRefPtr &stage = B.stage;
    for (size_t c = 0; c < B.propertyChains.size(); ++c) {
        Chain &chain = B.propertyChains[c];
        const int reader = int(c);
        const UsdAttribute target = stage->GetAttributeAtPath(chain.target);
        chain.targetExists = bool(target);
        chain.targetSlot = state.Slot(chain.target);
        if (target) {
            chain.valueType = target.GetTypeName();
        }
        // runChain's arm: every type the compiler admits beyond these three
        // is GfVec3f-backed.
        chain.arm =
            chain.valueType == SdfValueTypeNames->Float    ? Chain::Arm::Float
            : chain.valueType == SdfValueTypeNames->Double ? Chain::Arm::Double
            : chain.valueType == SdfValueTypeNames->Matrix4d
                ? Chain::Arm::Matrix4d
                : Chain::Arm::Vec3f;
        if (target) {
            chain.ownLeaf = state.Leaf(target, ArmType(chain.arm));
        }
        const bool floatArm =
            chain.arm == Chain::Arm::Float || chain.arm == Chain::Arm::Double;
        for (const RigExecRigEvaluator::_PropertyRevision &revision :
             *revisionsOf[c]) {
            Chain::Revision r;
            r.mover = revision.moverPath;
            r.linePrefix = "diag " + state.pathText(r.mover);
            const UsdPrim mover = stage->GetPrimAtPath(r.mover);
            r.moverExists = bool(mover);
            // Structural: the operation is folded and the weight object
            // decides whether the op is volatile.
            B.rebuild.insert(r.mover.AppendProperty(kOperation));
            B.rebuild.insert(r.mover.AppendProperty(kWeightObject));
            if (!mover) {
                chain.revisions.push_back(std::move(r));
                continue;
            }
            if (const UsdRelationship rel =
                    mover.GetRelationship(kWeightObject)) {
                SdfPathVector targets;
                rel.GetTargets(&targets);
                if (!targets.empty()) {
                    r.weightObject = targets[0];
                }
            }
            r.enabled = state.Walk(mover.GetAttribute(kEnabled), HeadType::Bool,
                                   reader);
            r.defaultWeight = state.Walk(mover.GetAttribute(kDefaultWeight),
                                         HeadType::Float, reader);
            // rigExec:operation at Default, off the attribute, as
            // _ReadOperation reads it.
            TfToken operation;
            if (const UsdAttribute a = mover.GetAttribute(kOperation)) {
                a.Get(&operation, UsdTimeCode::Default());
            }
            r.opValid = RigExecParsePropertyOp(operation, &r.op);
            const UsdAttribute value = mover.GetAttribute(kValue);
            switch (chain.arm) {
            case Chain::Arm::Float:
            case Chain::Arm::Double:
                r.value = state.Walk(value, HeadType::Float, reader);
                r.minimum = state.Walk(mover.GetAttribute(kMin),
                                       HeadType::Float, reader);
                r.maximum = state.Walk(mover.GetAttribute(kMax),
                                       HeadType::Float, reader);
                break;
            case Chain::Arm::Vec3f:
                r.value = state.Walk(value, HeadType::Vec3f, reader);
                r.minimum = state.Walk(mover.GetAttribute(kMin),
                                       HeadType::Vec3f, reader);
                r.maximum = state.Walk(mover.GetAttribute(kMax),
                                       HeadType::Vec3f, reader);
                break;
            case Chain::Arm::Matrix4d:
                r.value = state.Walk(value, HeadType::Matrix4d, reader);
                break;
            }
            // Keys and tangents are read only by a curve, which only the
            // float arm applies.
            if (floatArm && r.opValid && r.op == RigExecPropertyOp::Curve) {
                const UsdAttribute tangents = mover.GetAttribute(kTangents);
                r.keys = state.Walk(mover.GetAttribute(kKeys),
                                    HeadType::Vec2fArray, reader);
                r.tangents = state.Walk(tangents, HeadType::Vec2fArray, reader);
                r.hasTangents = bool(tangents);
            }
            // A path reads its curve's points; what the settings came from
            // is structural. An invalid binding passes the value through.
            if (floatArm && r.opValid && r.op == RigExecPropertyOp::Path) {
                RigExecPathBinding binding;
                RigExecBindPathOperation(mover, &binding);
                r.path = binding.settings;
                for (const SdfPath &path : binding.structural) {
                    B.rebuild.insert(path);
                }
                if (binding.points) {
                    r.pathPoints = state.Walk(binding.points,
                                              HeadType::Vec3fArray, reader);
                }
            }
            chain.revisions.push_back(std::move(r));
        }
    }
    // The reads after the head tier that a chain or record can answer: the
    // chain-routed bindings, and the path leaves read through the resolved
    // inputs. The rest read nothing but overrides through the overlay.
    B.readerWalks.clear();
    frozenDetail::_ForEachPatchableInput(B, [&](auto &input) {
        using T = std::decay_t<decltype(input.constant)>;
        input.walk = input.resolvedAttr
                         ? state.ReaderWalk(input.resolvedAttr, HeadTypeOf<T>(),
                                            /*rawFallback=*/false)
                         : -1;
    });
    const auto bindPathLeaves = [&](RigExecBakedPathLeaves *leaves) {
        const size_t n = leaves->decl.keys.size();
        leaves->walks.assign(n, -1);
        for (size_t k = 0; k < n && k < leaves->attributes.size(); ++k) {
            const RigExecRevisionLeafKey &key = leaves->decl.keys[k];
            HeadType type;
            if (PathLeafHeadType(key, leaves->attributes[k], &type)) {
                leaves->walks[k] = state.ReaderWalk(
                    leaves->attributes[k], type,
                    key.flavour == RigExecRevisionLeafFlavour::Resolved);
            }
        }
    };
    for (RigExecBakedProgramImpl::GeomChain &chain : B.chains) {
        for (RigExecBakedProgramImpl::GeomRevision &revision :
             chain.revisions) {
            bindPathLeaves(&revision.leaves);
        }
        for (RigExecBakedProgramImpl::GeomChain::Derived &derived :
             chain.derived) {
            bindPathLeaves(&derived.revision.leaves);
        }
    }
    // The frozen sample keys. One leaf per attribute can match its type, so
    // the keys are distinct, and none is an attribute's own path.
    std::vector<char> own(B.headLeaves.size(), 0);
    for (const Chain &chain : B.propertyChains) {
        if (chain.ownLeaf >= 0) {
            own[size_t(chain.ownLeaf)] = 1;
        }
    }
    for (size_t i = 0; i < B.headLeaves.size(); ++i) {
        RigExecBakedHeadLeaf &leaf = B.headLeaves[i];
        if (!leaf.typeMatches || !leaf.path.IsPropertyPath()) {
            continue;
        }
        leaf.frozenKey = leaf.path.GetPrimPath().AppendProperty(
            TfToken((own[i] ? "frozenChainOwn:" : "frozenChainHop:") +
                    leaf.path.GetName()));
    }
    for (const auto &[path, slot] : B.headOverrideSlots) {
        if (path.IsPrimPropertyPath()) {
            B.headOverrideSlotsByName.emplace(
                std::make_pair(path.GetParentPath(), path.GetNameToken()),
                slot);
        }
    }
}

namespace {

// Ascending ids as head ranges, one per run of consecutive ids.
std::vector<RigExecBakedSlotRange>
Ranges(const std::set<uint32_t> &ids)
{
    std::vector<RigExecBakedSlotRange> out;
    for (const uint32_t id : ids) {
        if (!out.empty() && out.back().end == id) {
            ++out.back().end;
        } else {
            out.push_back(
                RigExecBakedOne(RigExecBakedSlotDomain::PropertyResult, id));
        }
    }
    return out;
}

// Whether record \p record answers a walk that reads its consumer hop as
// \p type. The overlay answers a read only in its exact type, so a walk
// passes a record of another type by and can still reach the target's
// final version behind it.
bool
RecordAnswers(const RigExecBakedProgramImpl &B, int record, HeadType type)
{
    return B.propertyRecords[size_t(record)].consumerType.GetType() ==
           TypeOf(type);
}

template <class Fn>
void
ForEachWalk(const Chain::Revision &r, Fn &&fn)
{
    for (const RigExecBakedWalk *walk :
         {&r.enabled, &r.defaultWeight, &r.value, &r.minimum, &r.maximum,
          &r.keys, &r.tangents, &r.pathPoints}) {
        fn(*walk);
    }
}

} // namespace

void
RigExecBakedDeclareHeadReads(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    const auto pathWalks = [](const RigExecBakedPathLeaves &leaves,
                              std::vector<int> *out) {
        for (const int walk : leaves.walks) {
            if (walk >= 0) {
                out->push_back(walk);
            }
        }
    };
    std::vector<int> members;
    for (RigExecBakedStep &step : B.steps) {
        if (step.isHead)
            continue;
        if (const int derived = RigExecBakedDerivedOf(B, step); derived >= 0) {
            const auto &[c, d] = B.derivedIndex[size_t(derived)];
            pathWalks(B.chains[size_t(c)].derived[size_t(d)].revision.leaves,
                      &step.readerWalks);
        } else if (step.kind == RigExecBakedStepKind::OpChainHead) {
            // The head looks up every member revision's inputs.
            RigExecBakedOpStepRevisions(B, step, &members);
            for (const int id : members) {
                const auto &[c, r] = B.revisionIndex[size_t(id)];
                pathWalks(B.chains[size_t(c)].revisions[size_t(r)].leaves,
                          &step.readerWalks);
            }
        }
        std::sort(step.readerWalks.begin(), step.readerWalks.end());
        step.readerWalks.erase(
            std::unique(step.readerWalks.begin(), step.readerWalks.end()),
            step.readerWalks.end());
        std::set<uint32_t> versions, unshadowed;
        std::set<std::pair<uint32_t, uint32_t>> shadowed;
        for (const int walk : step.readerWalks) {
            const RigExecBakedReaderWalk &reader = B.readerWalks[size_t(walk)];
            versions.insert(reader.versions.begin(), reader.versions.end());
            for (const uint32_t id : reader.versions) {
                bool byRecord = false;
                for (const auto &pair : reader.shadowed) {
                    if (pair.first == id) {
                        shadowed.insert(pair);
                        byRecord = true;
                    }
                }
                if (!byRecord) {
                    unshadowed.insert(id);
                }
            }
        }
        const auto ranges = Ranges(versions);
        step.reads.insert(step.reads.end(), ranges.begin(), ranges.end());
        step.shadowedReads.clear();
        for (const auto &[id, record] : shadowed) {
            if (!unshadowed.count(id)) {
                step.shadowedReads.emplace_back(id, record);
            }
        }
    }
    B.avarHeadReads.assign(B.paths.size(), {});
    for (const RigExecBakedProgramImpl::AvarBinding &binding : B.avarBindings) {
        if (binding.input.walk >= 0 && binding.slot / 11 < B.paths.size()) {
            const RigExecBakedReaderWalk &reader =
                B.readerWalks[size_t(binding.input.walk)];
            std::vector<uint32_t> &reads = B.avarHeadReads[binding.slot / 11];
            reads.insert(reads.end(), reader.versions.begin(),
                         reader.versions.end());
            std::sort(reads.begin(), reads.end());
            reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
        }
    }
}

void
RigExecBakedBuildPropertySteps(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    RigExecPathText pathText;
    uint32_t id = 0;
    for (Chain &chain : B.propertyChains) {
        chain.versionBase = id;
        id += uint32_t(chain.revisions.size()) + 1;
    }
    for (RigExecBakedPropertyRecord &record : B.propertyRecords) {
        record.id = id++;
    }
    B.propertyVersionCount = id;
    B.propertyRecordById.assign(id, -1);
    for (size_t r = 0; r < B.propertyRecords.size(); ++r)
        B.propertyRecordById[B.propertyRecords[r].id] = int(r);
    B.steps.clear();
    B.opNodeOrigins.clear();
    for (size_t c = 0; c < B.propertyChains.size(); ++c) {
        Chain &chain = B.propertyChains[c];
        chain.firstNode = uint32_t(B.opNodeOrigins.size());
        for (size_t k = 1; k <= chain.revisions.size(); ++k) {
            RigExecBakedOpOrigin origin;
            origin.family = RigExecBakedOpFamily::Property;
            origin.object = int32_t(c);
            origin.part = int32_t(k);
            B.opNodeOrigins.push_back(origin);
        }
    }
    for (size_t c = 0; c < B.propertyChains.size(); ++c) {
        const Chain &chain = B.propertyChains[c];
        const size_t n = chain.revisions.size();
        for (size_t k = 1; k <= n; ++k) {
            RigExecBakedStep step;
            step.isHead = true;
            step.kind = RigExecBakedStepKind::OpNode;
            step.object = int(chain.firstNode + k - 1);
            step.part = -1;
            step.maxDiagnostics = 1;
            std::set<uint32_t> reads, writes, leaves, slots, poseWeights;
            std::set<std::pair<uint32_t, uint32_t>> shadowed;
            std::set<uint32_t> unshadowed;
            if (k == 1) {
                if (chain.ownLeaf >= 0) {
                    leaves.insert(uint32_t(chain.ownLeaf));
                }
                if (chain.targetSlot >= 0) {
                    slots.insert(uint32_t(chain.targetSlot));
                }
            }
            {
                const Chain::Revision &r = chain.revisions[k - 1];
                if (k > 1)
                    reads.insert(chain.versionBase + uint32_t(k) - 1);
                ForEachWalk(r, [&](const RigExecBakedWalk &walk) {
                    // The record that answered the walk last, per chain.
                    std::map<int, uint32_t> metRecord;
                    for (const std::vector<RigExecBakedWalkHop> *list :
                         {&walk.hops, &walk.doubleHops}) {
                        const HeadType readAs = list == &walk.doubleHops
                                                    ? HeadType::Double
                                                    : walk.type;
                        for (const RigExecBakedWalkHop &hop : *list) {
                            if (hop.overrideSlot >= 0) {
                                slots.insert(uint32_t(hop.overrideSlot));
                            }
                            if (hop.leaf >= 0) {
                                leaves.insert(uint32_t(hop.leaf));
                            }
                            if (hop.poseWeight >= 0) {
                                poseWeights.insert(uint32_t(hop.poseWeight));
                            }
                            if (hop.chain >= 0) {
                                const Chain &other =
                                    B.propertyChains[size_t(hop.chain)];
                                const uint32_t last =
                                    other.versionBase +
                                    uint32_t(other.revisions.size());
                                reads.insert(last);
                                const auto met = metRecord.find(hop.chain);
                                if (met != metRecord.end()) {
                                    shadowed.emplace(last, met->second);
                                } else {
                                    unshadowed.insert(last);
                                }
                            }
                            if (hop.record >= 0) {
                                const RigExecBakedPropertyRecord &record =
                                    B.propertyRecords[size_t(hop.record)];
                                reads.insert(record.id);
                                if (RecordAnswers(B, hop.record, readAs)) {
                                    metRecord[int(record.chain)] =
                                        uint32_t(hop.record);
                                }
                            }
                        }
                    }
                });
                step.alwaysRuns = !r.weightObject.IsEmpty();
                step.label = "PropertyRevision " + pathText(r.mover);
            }
            if (k == 1)
                writes.insert(chain.versionBase);
            writes.insert(chain.versionBase + uint32_t(k));
            for (const uint32_t record : chain.records) {
                const RigExecBakedPropertyRecord &rec =
                    B.propertyRecords[record];
                const size_t applied = std::min(rec.applied, n);
                if (applied == k || (k == 1 && applied == 0)) {
                    writes.insert(rec.id);
                }
            }
            // The first step stores the base and its records before it looks
            // up an operand, so a read of them is its own.
            if (k == 1) {
                reads.erase(chain.versionBase);
                for (const uint32_t record : chain.records)
                    if (B.propertyRecords[record].applied == 0)
                        reads.erase(B.propertyRecords[record].id);
            }
            step.reads = Ranges(reads);
            for (const uint32_t slot : poseWeights) {
                step.reads.push_back(
                    RigExecBakedOne(RigExecBakedSlotDomain::PoseWeight, slot));
            }
            step.writes = Ranges(writes);
            for (const auto &[id, record] : shadowed) {
                if (!unshadowed.count(id)) {
                    step.shadowedReads.emplace_back(id, record);
                }
            }
            step.leaves.assign(leaves.begin(), leaves.end());
            step.overrideSlots.assign(slots.begin(), slots.end());
            B.steps.push_back(std::move(step));
        }
    }
    // Run state, sized once.
    B.propertyValues.assign(B.propertyVersionCount,
                            RigExecBakedPropertyValue());
    B.propertyVersionValid.assign(B.propertyVersionCount, 0);
    B.propertyChanged.assign(B.propertyVersionCount, 0);
    B.chainValid.assign(B.propertyChains.size(), 0);
    B.chainFinal.assign(B.propertyChains.size(), VtValue());
    B.recordValues.assign(B.propertyRecords.size(), VtValue());
    B.recordStoodAside.assign(B.propertyRecords.size(), 0);
    B.headOverrides.assign(B.headOverrideSlots.size(), VtValue());
    B.lastHeadOverrides.assign(B.headOverrideSlots.size(), VtValue());
    B.headOverrideMoved.assign(B.headOverrideSlots.size(), 0);
    B.headLeavesSampled = false;
    B.headEverRan = false;
    // What each reader walk declares: the final version of every chain
    // whose target it meets and every record whose consumer it meets.
    for (RigExecBakedReaderWalk &reader : B.readerWalks) {
        std::set<uint32_t> versions, unshadowed;
        std::set<std::pair<uint32_t, uint32_t>> shadowed;
        // The record that answered the walk last, per chain.
        std::map<uint32_t, uint32_t> metRecord;
        for (const std::vector<RigExecBakedWalkHop> *hops :
             {&reader.walk.hops, &reader.walk.doubleHops}) {
            const HeadType readAs = hops == &reader.walk.doubleHops
                                        ? HeadType::Double
                                        : reader.walk.type;
            for (const RigExecBakedWalkHop &hop : *hops) {
                if (hop.chain >= 0) {
                    const Chain &chain = B.propertyChains[size_t(hop.chain)];
                    const uint32_t last =
                        chain.versionBase + uint32_t(chain.revisions.size());
                    versions.insert(last);
                    const auto met = metRecord.find(uint32_t(hop.chain));
                    if (met != metRecord.end()) {
                        shadowed.emplace(last, met->second);
                    } else {
                        unshadowed.insert(last);
                    }
                }
                if (hop.record >= 0) {
                    const RigExecBakedPropertyRecord &record =
                        B.propertyRecords[size_t(hop.record)];
                    versions.insert(record.id);
                    if (RecordAnswers(B, hop.record, readAs)) {
                        metRecord[record.chain] = uint32_t(hop.record);
                    }
                }
            }
        }
        reader.versions.assign(versions.begin(), versions.end());
        reader.shadowed.clear();
        for (const auto &[id, record] : shadowed) {
            if (!unshadowed.count(id)) {
                reader.shadowed.emplace_back(id, record);
            }
        }
    }
    B.readerWalkMoved.assign(B.readerWalks.size(), 0);
    B.readerWalkChanged.assign(B.readerWalks.size(), 0);
}

// The prologue.

void
RigExecBakedSampleHeadLeaves(RigExecBakedProgramImpl *program, UsdTimeCode time,
                             bool all)
{
    RigExecBakedProgramImpl &B = *program;
    all = all || !B.headLeavesSampled || B.headLeafStamp != B.programStamp;
    const bool timeMoved = !B.headLeavesSampled || time != B.headLeafTime;
    // Default and a numeric time read different opinions of an attribute
    // that holds both, whatever its variance.
    const bool defaultMoved =
        timeMoved && (time.IsDefault() || B.headLeafTime.IsDefault());
    for (RigExecBakedHeadLeaf &leaf : B.headLeaves) {
        leaf.changed = 0;
        const bool rebind = all || leaf.mustSample;
        if (!rebind && !(timeMoved && (leaf.varying || defaultMoved))) {
            continue;
        }
        if (rebind) {
            // An edit can author time samples where there were none.
            leaf.varying = Varies(leaf.attribute);
        }
        leaf.mustSample = 0;
        ++B.headLeafSamples;
        // The upstream layer stands where the stage value stood (rule 8
        // marks the leaf when a value there is placed, moved or lifted).
        const auto upstream =
            B.upstream.empty() ? B.upstream.end() : B.upstream.find(leaf.path);
        VtValue value =
            upstream != B.upstream.end() && leaf.typeMatches &&
                    RigExecBakedHeadLeafHolds(leaf, upstream->second)
                ? upstream->second
                : SampleHead(leaf, time);
        leaf.changed = RigExecBakedHeadValueSame(value, leaf.value) ? 0 : 1;
        leaf.value = std::move(value);
    }
    B.headLeavesSampled = true;
    B.headLeafTime = time;
    B.headLeafStamp = B.programStamp;
}

VtValue
RigExecBakedReadHeadLeaf(const RigExecBakedHeadLeaf &leaf, UsdTimeCode time)
{
    return SampleHead(leaf, time);
}

bool
RigExecBakedHeadLeafVaries(const RigExecBakedHeadLeaf &leaf)
{
    return Varies(leaf.attribute);
}

bool
RigExecBakedHeadLeafHolds(const RigExecBakedHeadLeaf &leaf,
                          const VtValue &value)
{
    switch (leaf.type) {
    case HeadType::Bool:
        return value.IsHolding<bool>();
    case HeadType::Float:
        return value.IsHolding<float>();
    case HeadType::Double:
        return value.IsHolding<double>();
    case HeadType::Vec3f:
        return value.IsHolding<GfVec3f>();
    case HeadType::Matrix4d:
        return value.IsHolding<GfMatrix4d>();
    case HeadType::Vec2fArray:
        return value.IsHolding<VtArray<GfVec2f>>();
    case HeadType::Int:
        return value.IsHolding<int>();
    case HeadType::Token:
        return value.IsHolding<TfToken>();
    case HeadType::Vec3d:
        return value.IsHolding<GfVec3d>();
    case HeadType::Vec3fArray:
        return value.IsHolding<VtVec3fArray>();
    }
    return false;
}

void
RigExecBakedPlaceHeadOverrides(RigExecBakedProgramImpl *program)
{
    RigExecBakedProgramImpl &B = *program;
    const size_t slots = B.headOverrideSlots.size();
    B.headOverrides.assign(slots, VtValue());
    if (slots && B.interactiveOverrides) {
        // As _ApplyInteractiveOverrides places them: an attribute override
        // at its property, the last of several winning.
        for (const RigExecValueOverride &o : *B.interactiveOverrides) {
            if (o.attribute.IsEmpty()) {
                continue;
            }
            const auto found = B.headOverrideSlotsByName.find(
                std::make_pair(o.prim, o.attribute));
            if (found != B.headOverrideSlotsByName.end()) {
                B.headOverrides[found->second] = o.value;
            }
        }
    }
    for (size_t s = 0; s < slots; ++s) {
        B.headOverrideMoved[s] = RigExecBakedHeadValueSame(
                                     B.headOverrides[s], B.lastHeadOverrides[s])
                                     ? 0
                                     : 1;
    }
    std::fill(B.propertyChanged.begin(), B.propertyChanged.end(), char(0));
    for (auto &field : B.weightFields)
        field.changed = false;
    for (size_t r = 0; r < B.propertyRecords.size(); ++r) {
        const RigExecBakedPropertyRecord &record = B.propertyRecords[r];
        bool standing = false, moved = false;
        for (const int slot : record.hopSlots) {
            standing = standing || !B.headOverrides[size_t(slot)].IsEmpty();
            moved = moved || B.headOverrideMoved[size_t(slot)];
        }
        B.recordStoodAside[r] = standing ? 1 : 0;
        B.propertyChanged[record.id] = moved ? 1 : 0;
    }
}

namespace {

template <class T> T &Member(RigExecBakedPropertyValue &v);
template <>
float &
Member<float>(RigExecBakedPropertyValue &v)
{
    return v.f;
}
template <>
double &
Member<double>(RigExecBakedPropertyValue &v)
{
    return v.d;
}
template <>
GfVec3f &
Member<GfVec3f>(RigExecBakedPropertyValue &v)
{
    return v.v;
}
template <>
GfMatrix4d &
Member<GfMatrix4d>(RigExecBakedPropertyValue &v)
{
    return v.m;
}

// The version as a published value, in the chain's own type.
VtValue
VersionValue(const RigExecBakedProgramImpl &B, const Chain &chain, uint32_t id)
{
    const RigExecBakedPropertyValue &v = B.propertyValues[id];
    switch (chain.arm) {
    case Chain::Arm::Float:
        return VtValue(v.f);
    case Chain::Arm::Double:
        return VtValue(v.d);
    case Chain::Arm::Matrix4d:
        return VtValue(v.m);
    case Chain::Arm::Vec3f:
        return VtValue(v.v);
    }
    return VtValue();
}

// runChain's base: a drag on the target converted to the chain's type,
// else the target's own value.
template <class ValueT>
bool
ReadBase(const RigExecBakedProgramImpl &B, const Chain &chain, ValueT *value)
{
    bool haveBase = false;
    const VtValue *drag = chain.targetSlot >= 0
                              ? &B.headOverrides[size_t(chain.targetSlot)]
                              : nullptr;
    if (drag && !drag->IsEmpty()) {
        const VtValue held = RigExecPhasedConsumerValue(*drag, chain.valueType);
        if (held.IsHolding<ValueT>()) {
            *value = held.UncheckedGet<ValueT>();
            haveBase = true;
        }
    }
    if (!haveBase) {
        const VtValue *own = chain.ownLeaf >= 0
                                 ? &B.headLeaves[size_t(chain.ownLeaf)].value
                                 : nullptr;
        if (!own || !own->IsHolding<ValueT>())
            return false;
        *value = own->UncheckedGet<ValueT>();
    }
    return true;
}

template <class T>
T
Read(const RigExecBakedProgramImpl &B, const RigExecBakedWalk &walk, T fallback)
{
    T value;
    return RigExecBakedResolveWalk(B, walk, &value) ? value : fallback;
}

using eval::PropertyRead;

bool
PropertyFail(std::string *error, const std::string &why)
{
    if (error)
        *error = why;
    return false;
}

/// \p value as a port value of \p type, which holds exactly its bytes.
template <class T>
bool
PutPort(const T &value, const RigExecTypeDesc &type, void *out)
{
    if (type.size != sizeof(T) || !type.triviallyCopyable)
        return false;
    std::memcpy(out, &value, sizeof(T));
    return true;
}

/// \p array's elements lent to an array port value of \p type; \p hold
/// keeps them alive until the next lookup.
template <class T>
bool
BorrowPort(const VtArray<T> &array, const RigExecTypeDesc &type, void *out,
           VtArray<T> *hold)
{
    if (!type.borrow)
        return false;
    *hold = array;
    type.borrow(out, hold->cdata(), hold->size());
    return true;
}

bool
BaseFinite(float value)
{
    return eval::PropertyFinite(value);
}
bool
BaseFinite(double value)
{
    return eval::PropertyFinite(value);
}
bool
BaseFinite(const GfVec3f &value)
{
    return eval::PropertyFinite(value.data(), 3);
}
bool
BaseFinite(const GfMatrix4d &value)
{
    return eval::PropertyFinite(value.data(), 16);
}

template <class T>
bool
LookUpBase(const RigExecBakedProgramImpl &B, const Chain &chain,
           const RigExecTypeDesc &type, void *out, std::string *error)
{
    T value;
    if (!ReadBase(B, chain, &value))
        return PropertyFail(error, chain.linePrefix +
                                       ": target has no authored value");
    if (!BaseFinite(value))
        return PropertyFail(error,
                            chain.linePrefix + ": authored base is not finite");
    return PutPort(value, type, out) ||
           PropertyFail(error, chain.linePrefix +
                                   ": the base does not fit its op input");
}

/// The revision's operand \p walk in its chain's operand type: float for
/// float and double chains.
bool
LookUpOperand(const RigExecBakedProgramImpl &B, const Chain &chain,
              const RigExecBakedWalk &walk, const RigExecTypeDesc &type,
              void *out)
{
    switch (chain.arm) {
    case Chain::Arm::Matrix4d:
        return PutPort(Read(B, walk, GfMatrix4d(1.0)), type, out);
    case Chain::Arm::Vec3f:
        return PutPort(Read(B, walk, GfVec3f(0.0f)), type, out);
    default:
        return PutPort(Read(B, walk, 0.0f), type, out);
    }
}

bool
Enabled(const RigExecBakedProgramImpl &B, const Chain::Revision &revision)
{
    return revision.moverExists && Read(B, revision.enabled, true);
}

template <class T>
void
StoreVersion(RigExecBakedProgramImpl &B, uint32_t id, const void *value)
{
    T next;
    std::memcpy(&next, value, sizeof(T));
    T &stored = Member<T>(B.propertyValues[id]);
    B.propertyChanged[id] =
        !B.propertyVersionValid[id] || !BitSame(next, stored);
    stored = next;
    B.propertyVersionValid[id] = 1;
}

/// What a chain's op nodes take and give: the op, and its In, Out,
/// Enabled, Weight and operand ports (null where it has none).
struct ChainPorts {
    const RigExecOpHandle *op;
    const RigExecPortHandle *in, *out, *enabled, *weight, *value, *min, *max,
        *keys, *tangents, *pathPoints;
};

ChainPorts
PortsOf(Chain::Arm arm)
{
    using namespace rigExecOps;
    switch (arm) {
    case Chain::Arm::Float:
        return {&FloatMath(),     &FloatIn(),        &FloatOut(),
                &FloatEnabled(),  &FloatWeight(),    &FloatValue(),
                &FloatMin(),      &FloatMax(),       &FloatKeys(),
                &FloatTangents(), &FloatPathPoints()};
    case Chain::Arm::Double:
        return {&DoubleMath(),     &DoubleIn(),        &DoubleOut(),
                &DoubleEnabled(),  &DoubleWeight(),    &DoubleValue(),
                &DoubleMin(),      &DoubleMax(),       &DoubleKeys(),
                &DoubleTangents(), &DoublePathPoints()};
    case Chain::Arm::Vec3f:
        return {&Vec3fMath(),   &Vec3fIn(),    &Vec3fOut(), &Vec3fEnabled(),
                &Vec3fWeight(), &Vec3fValue(), &Vec3fMin(), &Vec3fMax(),
                nullptr,        nullptr,       nullptr};
    case Chain::Arm::Matrix4d:
        break;
    }
    return {&MatrixMath(),   &MatrixIn(),    &MatrixOut(), &MatrixEnabled(),
            &MatrixWeight(), &MatrixValue(), nullptr,      nullptr,
            nullptr,         nullptr,        nullptr};
}

} // namespace

bool
RigExecBakedPropertyPartOf(const RigExecBakedProgramImpl &B,
                           const RigExecBakedStep &step, size_t *chain,
                           size_t *part)
{
    const RigExecBakedOpOrigin *origin = RigExecBakedOriginOf(B, step);
    if (!origin || origin->family != RigExecBakedOpFamily::Property)
        return false;
    if (chain)
        *chain = size_t(origin->object);
    if (part)
        *part = size_t(origin->part);
    return true;
}

bool
RigExecBakedAddPropertyOps(const RigExecBakedProgramImpl &B,
                           RigExecRigDescBuilder *builder,
                           eval::OpStepLayout *layout, std::string *error)
{
    const auto lookup = [&](RigExecNodeId node, const RigExecPortHandle &port,
                            uint32_t chain, int32_t revision,
                            PropertyRead read) {
        builder->BindInput(node, port);
        layout->hostInputs.push_back({node, port.Index(),
                                      eval::OpHostSource::Lookup,
                                      uint32_t(layout->lookups.size())});
        layout->lookups.push_back({uint8_t(eval::OpLookupSource::Property),
                                   chain, revision, uint8_t(read)});
    };
    const auto store = [&](RigExecNodeId node, const RigExecPortHandle &port,
                           uint32_t version) {
        layout->hostOutputs.push_back(
            {node, port.Index(), uint8_t(eval::OpOutputTarget::PropertyVersion),
             version});
    };
    for (uint32_t c = 0; c < B.propertyChains.size(); ++c) {
        const Chain &chain = B.propertyChains[c];
        if (!chain.targetExists)
            return PropertyFail(error, chain.linePrefix +
                                           ": target attribute disappeared");
        if (chain.revisions.empty())
            return PropertyFail(error, chain.linePrefix + ": no revisions");
        const ChainPorts ports = PortsOf(chain.arm);
        RigExecNodeId previous = 0;
        for (uint32_t r = 0; r < chain.revisions.size(); ++r) {
            const Chain::Revision &revision = chain.revisions[r];
            if (revision.moverExists && !revision.opValid)
                return PropertyFail(error, revision.linePrefix +
                                               ": names no valid operation");
            rigExecOps::MathPayload payload;
            if (revision.moverExists) {
                payload.op = revision.op;
                if (revision.op == RigExecPropertyOp::Path)
                    payload.path = revision.path;
            }
            const RigExecNodeId node = builder->AddOp(*ports.op, &payload);
            if (node != chain.firstNode + r)
                return PropertyFail(error, revision.linePrefix +
                                               ": op node numbered out of "
                                               "order");
            if (r == 0) {
                lookup(node, *ports.in, c, -1, PropertyRead::Base);
                store(node, *ports.in, chain.versionBase);
            } else {
                builder->Connect(previous, *ports.out, node, *ports.in);
            }
            builder->BindOutput(node, *ports.out);
            store(node, *ports.out, chain.versionBase + r + 1);
            lookup(node, *ports.enabled, c, int32_t(r), PropertyRead::Enabled);
            lookup(node, *ports.weight, c, int32_t(r), PropertyRead::Weight);
            lookup(node, *ports.value, c, int32_t(r), PropertyRead::Value);
            if (ports.min) {
                lookup(node, *ports.min, c, int32_t(r), PropertyRead::Minimum);
                lookup(node, *ports.max, c, int32_t(r), PropertyRead::Maximum);
            }
            if (ports.keys && payload.op == RigExecPropertyOp::Curve) {
                lookup(node, *ports.keys, c, int32_t(r), PropertyRead::Keys);
                lookup(node, *ports.tangents, c, int32_t(r),
                       PropertyRead::Tangents);
            }
            if (ports.pathPoints && payload.op == RigExecPropertyOp::Path)
                lookup(node, *ports.pathPoints, c, int32_t(r),
                       PropertyRead::PathPoints);
            previous = node;
        }
    }
    return true;
}

bool
RigExecBakedLookUpProperty(RigExecBakedProgramImpl &B,
                           const eval::OpLookup &lookup, size_t index,
                           const RigExecTypeDesc &type, void *out,
                           std::string *error)
{
    if (lookup.object >= B.propertyChains.size())
        return PropertyFail(error, "op nodes: no property chain " +
                                       std::to_string(lookup.object));
    const Chain &chain = B.propertyChains[lookup.object];
    const PropertyRead read = PropertyRead(lookup.read);
    if (read == PropertyRead::Base) {
        switch (chain.arm) {
        case Chain::Arm::Float:
            return LookUpBase<float>(B, chain, type, out, error);
        case Chain::Arm::Double:
            return LookUpBase<double>(B, chain, type, out, error);
        case Chain::Arm::Vec3f:
            return LookUpBase<GfVec3f>(B, chain, type, out, error);
        case Chain::Arm::Matrix4d:
            return LookUpBase<GfMatrix4d>(B, chain, type, out, error);
        }
    }
    if (lookup.part < 0 || size_t(lookup.part) >= chain.revisions.size())
        return PropertyFail(error, chain.linePrefix + " has no revision " +
                                       std::to_string(lookup.part));
    const Chain::Revision &revision = chain.revisions[size_t(lookup.part)];
    if (index >= B.propertyKeyHold.size() ||
        index >= B.propertyPointHold.size())
        return PropertyFail(error,
                            "op nodes: no lookup " + std::to_string(index));
    bool put = false;
    switch (read) {
    case PropertyRead::Base:
        break;
    case PropertyRead::Enabled:
        put = PutPort(uint8_t(Enabled(B, revision) ? 1 : 0), type, out);
        break;
    case PropertyRead::Weight: {
        float weight = 1.0f;
        if (!Enabled(B, revision)) {
        } else if (!revision.weightObject.IsEmpty()) {
            const auto &field = B.weightFields[size_t(revision.weightField)];
            if (!field.ok)
                return PropertyFail(error, field.error);
            if (field.values.size() != 1)
                return PropertyFail(error,
                                    "the weight object holds " +
                                        std::to_string(field.values.size()) +
                                        " weights, not one");
            weight = field.values[0];
        } else {
            weight = Read(B, revision.defaultWeight, 1.0f);
        }
        put = PutPort(weight, type, out);
        break;
    }
    case PropertyRead::Value:
        put = LookUpOperand(B, chain, revision.value, type, out);
        break;
    case PropertyRead::Minimum:
        put = LookUpOperand(B, chain, revision.minimum, type, out);
        break;
    case PropertyRead::Maximum:
        put = LookUpOperand(B, chain, revision.maximum, type, out);
        break;
    case PropertyRead::Keys:
        put = BorrowPort(Read(B, revision.keys, VtArray<GfVec2f>()), type, out,
                         &B.propertyKeyHold[index]);
        break;
    case PropertyRead::Tangents:
        put = BorrowPort(revision.hasTangents
                             ? Read(B, revision.tangents, VtArray<GfVec2f>())
                             : VtArray<GfVec2f>(),
                         type, out, &B.propertyKeyHold[index]);
        break;
    case PropertyRead::PathPoints:
        put = BorrowPort(Read(B, revision.pathPoints, VtVec3fArray()), type,
                         out, &B.propertyPointHold[index]);
        break;
    }
    return put || PropertyFail(error, "a read does not fit its op input");
}

bool
RigExecBakedStorePropertyVersion(RigExecBakedProgramImpl &B,
                                 const eval::OpHostOutput &output,
                                 const void *value, std::string *error)
{
    if (output.node >= B.opNodeOrigins.size() ||
        B.opNodeOrigins[output.node].family != RigExecBakedOpFamily::Property ||
        output.object >= B.propertyVersionCount)
        return PropertyFail(error, "op nodes: node " +
                                       std::to_string(output.node) +
                                       " stores no property version");
    const size_t c = size_t(B.opNodeOrigins[output.node].object);
    const Chain &chain = B.propertyChains[c];
    switch (chain.arm) {
    case Chain::Arm::Float:
        StoreVersion<float>(B, output.object, value);
        break;
    case Chain::Arm::Double:
        StoreVersion<double>(B, output.object, value);
        break;
    case Chain::Arm::Vec3f:
        StoreVersion<GfVec3f>(B, output.object, value);
        break;
    case Chain::Arm::Matrix4d:
        StoreVersion<GfMatrix4d>(B, output.object, value);
        break;
    }
    if (output.object == chain.versionBase) {
        B.chainValid[c] = 1;
        RigExecBakedFinishPropertyStep(&B, c, 0);
    }
    return true;
}

void
RigExecBakedPropertyInputLines(const RigExecBakedProgramImpl &B, size_t chain,
                               size_t part, std::vector<std::string> *lines)
{
    const Chain::Revision &revision =
        B.propertyChains[chain].revisions[part - 1];
    ForEachWalk(revision, [&](const RigExecBakedWalk &walk) {
        for (const auto *hops : {&walk.hops, &walk.doubleHops})
            for (const auto &hop : *hops)
                if (hop.crossDomain >= 0) {
                    std::string diagnostic;
                    if (!RigExecBakedCrossDomainAvailable(B, hop.crossDomain,
                                                          &diagnostic) &&
                        !diagnostic.empty())
                        lines->push_back(std::move(diagnostic));
                }
    });
}

void
RigExecBakedFinishPropertyStep(RigExecBakedProgramImpl *program,
                               size_t chainIndex, size_t part)
{
    RigExecBakedProgramImpl &B = *program;
    const Chain &chain = B.propertyChains[chainIndex];
    const size_t n = chain.revisions.size();
    const uint32_t id = chain.versionBase + uint32_t(part);
    if (B.propertyChanged[id]) {
        // What the version feeds, refreshed only when it moved: the records
        // reading it and, for the last part, the chain's final value.
        for (const uint32_t r : chain.records) {
            RigExecBakedPropertyRecord &record = B.propertyRecords[r];
            if (std::min(record.applied, n) != part) {
                continue;
            }
            B.propertyChanged[record.id] = 1;
            if (B.propertyVersionValid[id]) {
                B.recordValues[r] = RigExecPhasedConsumerValue(
                    VersionValue(B, chain, id), record.consumerType);
            }
        }
        if (part == n && B.propertyVersionValid[id]) {
            B.chainFinal[chainIndex] = VersionValue(B, chain, id);
        }
    }
    if (part == n && B.oraclePublications) {
        RigExecOraclePublicationContext::Writes writes;
        if (B.propertyVersionValid[id]) {
            writes.emplace_back(chain.target, VersionValue(B, chain, id));
            for (const uint32_t record : chain.records)
                if (!B.recordStoodAside[record]) {
                    writes.emplace_back(B.propertyRecords[record].consumer,
                                        B.recordValues[record]);
                }
        }
        B.oraclePublications->Finish(chainIndex, writes);
    }
}

void
RigExecBakedPublishPropertyChains(RigExecBakedProgramImpl *program,
                                  size_t begin, size_t end, bool results)
{
    RigExecBakedProgramImpl &B = *program;
    end = std::min(end, B.propertyChains.size());
    for (size_t c = begin; c < end; ++c) {
        const Chain &chain = B.propertyChains[c];
        const uint32_t final =
            chain.versionBase + uint32_t(chain.revisions.size());
        if (B.propertyVersionValid[final]) {
            const VtValue &result = B.chainFinal[c];
            if (results)
                B.propertyResults[chain.target] = result;
            B.resolvedInputs->SetProperty(chain.target, result);
        }
        for (const uint32_t r : chain.records) {
            const RigExecBakedPropertyRecord &record = B.propertyRecords[r];
            const uint32_t source =
                chain.versionBase +
                uint32_t(std::min(record.applied, chain.revisions.size()));
            if (B.recordStoodAside[r] || !B.propertyVersionValid[source])
                continue;
            if (results)
                B.propertyResults[record.consumer] = B.recordValues[r];
            B.resolvedInputs->SetProperty(record.consumer, B.recordValues[r]);
        }
    }
}

} // namespace rigExec

namespace rigExec {

void
RigExecBakedResetPropertyResult(RigExecBakedProgramImpl &B, uint32_t slot)
{
    B.propertyVersionValid[slot] = 0;
    B.propertyValues[slot] = {};
    if (slot < B.propertyRecordById.size() && B.propertyRecordById[slot] >= 0) {
        const size_t record = size_t(B.propertyRecordById[slot]);
        B.recordValues[record] = VtValue();
        B.recordStoodAside[record] = 1;
    }
}

} // namespace rigExec
