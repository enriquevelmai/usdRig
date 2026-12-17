// testRigExecBinary comparison: a baked .rigexec file, opened as its object
// form, against the live program it was baked from, field by field, and its
// static data against what the program's run at the bake time left behind.
// Included by tests/testRigExecBinary.cpp AFTER its CHECK macro: every
// comparison below reports through it. Numbers compare bit for bit: the bake
// copies values and the file preserves bits, with no arithmetic between.
#include "rigExec/internal/bakedProgramImpl.h"
#include "rigExec/internal/weightField.h"
#include "rigExec/internal/frozenContextInternal.h"
#include "rigExec/api/rigEvaluator.h"
#include "rigExec/api/usdTicks.h"
#include "rigExec/internal/rigEvaluatorInternal.h"
#include "rigExec/internal/moverGraph.h"
#include "rigExecBake/revisionReads.h"
#include "rigExecBinary/format.h"
#include "rigExecRuntime/stageArrayInputs.h"

#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3i.h"
#include "pxr/base/tf/type.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/types.h"
#include "pxr/usd/sdf/valueTypeName.h"
#include "pxr/usd/sdf/path.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/timeCode.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using _BinaryFile = rigExec::fb::RigExecWireFile;
using _BinaryRead = rigExec::fb::RigExecWireInput;

std::string
_BinaryText(const _BinaryFile &file, uint32_t id)
{
    return rigExec::RigExecFormatPathText(file, id);
}

template <class T>
bool
_BinarySame(const T &a, const T &b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

inline bool
_BinaryEq(double a, double b)
{
    return _BinarySame(a, b);
}

inline bool
_BinaryEq(float a, float b)
{
    return _BinarySame(a, b);
}

inline bool
_BinaryEq(double a, float b)
{
    return _BinarySame(float(a), b);
}

template <class A, class B>
bool
_BinaryEq(const A &a, const B &b)
{
    return a == static_cast<A>(b) && static_cast<B>(a) == b;
}

template <class A, class B>
void
_BinaryCheckEqual(const std::vector<A> &a, const std::vector<B> &b)
{
    CHECK(a.size() == b.size());
    const size_t count = std::min(a.size(), b.size());
    for (size_t i = 0; i < count; ++i) {
        CHECK(_BinaryEq(a[i], b[i]));
    }
}

template <class Mat4>
void
_BinaryCheckMatrix(const Mat4 &m, const rigExec::RigExecWireMatrix4d &w)
{
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            CHECK(_BinaryEq(m[r][c], w[size_t(r * 4 + c)]));
        }
    }
}

template <class M>
void
_BinaryCheckAffine(const M &m, const rigExec::RigExecWireAffine34f &w)
{
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) {
            CHECK(_BinaryEq(float(m[r][c]), w[size_t(r * 3 + c)]));
        }
    }
}

template <class Vec3>
void
_BinaryCheckVec(const Vec3 &v, const rigExec::RigExecWireVec3d &w)
{
    CHECK(_BinaryEq(v[0], w[0]) && _BinaryEq(v[1], w[1]) &&
          _BinaryEq(v[2], w[2]));
}

template <class V>
void
_BinaryCheckVec(const V &v, const rigExec::RigExecWireVec3f &w)
{
    CHECK(_BinaryEq(float(v[0]), w[0]) && _BinaryEq(float(v[1]), w[1]) &&
          _BinaryEq(float(v[2]), w[2]));
}

template <class Frame>
void
_BinaryCheckFrame(const Frame &f, const rigExec::RigExecWireFrame &w)
{
    for (size_t i = 0; i < 4; ++i) {
        _BinaryCheckVec(f.points[i], w.points[i]);
    }
    CHECK(f.flags == w.flags);
}

template <class Vec3>
void
_BinaryCompareLandmarkSet(const std::array<Vec3, 4> &live,
                          const rigExec::RigExecWireLandmarks &wire)
{
    for (size_t i = 0; i < 4; ++i) {
        _BinaryCheckVec(live[i], wire[i]);
    }
}

/// \p live points against \p wire, bit for bit.
template <class Points>
bool
_BinarySamePoints(const Points &live,
                  const std::vector<rigExec::RigExecWireVec3f> &wire)
{
    if (size_t(live.size()) != wire.size()) {
        return false;
    }
    size_t i = 0;
    for (const GfVec3f &p : live) {
        if (!_BinaryEq(p[0], wire[i][0]) || !_BinaryEq(p[1], wire[i][1]) ||
            !_BinaryEq(p[2], wire[i][2])) {
            return false;
        }
        ++i;
    }
    return true;
}

/// The points of vec3f pool entry \p id, or null when out of range.
const std::vector<rigExec::RigExecWireVec3f> *
_BinaryPoolPoints(const _BinaryFile &file, uint32_t id)
{
    return id < file.vec3fArrays.size() ? &file.vec3fArrays[id].v : nullptr;
}

/// The name of slot \p slot, or "" out of range.
std::string
_BinarySlotName(const _BinaryFile &file, uint32_t slot)
{
    return slot < file.inputs.size()
               ? _BinaryText(file, file.inputs[slot].name())
               : std::string();
}

/// The elements array value \p value names, as bytes: a pool entry's, or
/// the expansion of the stored layout of the revision it names. False when
/// it names none.
bool
_BinaryArrayBytes(const _BinaryFile &file,
                  const rigExec::fb::RigExecWireValue &value,
                  std::string *bytes)
{
    using Tag = rigExec::fb::InputTag;
    bytes->clear();
    const auto take = [bytes](const void *data, size_t size) {
        if (size > 0) {
            bytes->assign(static_cast<const char *>(data), size);
        }
        return true;
    };
    const uint32_t id = value.array;
    switch (value.tag) {
    case Tag::IntArray:
        return id < file.intArrays.size() &&
               take(file.intArrays[id].v.data(),
                    file.intArrays[id].v.size() * sizeof(int32_t));
    case Tag::FloatArray:
        return id < file.floatArrays.size() &&
               take(file.floatArrays[id].v.data(),
                    file.floatArrays[id].v.size() * sizeof(float));
    case Tag::DoubleArray:
        return id < file.doubleArrays.size() &&
               take(file.doubleArrays[id].v.data(),
                    file.doubleArrays[id].v.size() * sizeof(double));
    case Tag::Vec2fArray:
        return id < file.vec2fArrays.size() &&
               take(file.vec2fArrays[id].v.data(),
                    file.vec2fArrays[id].v.size() *
                        sizeof(rigExec::RigExecWireVec2f));
    case Tag::Vec3fArray:
        return id < file.vec3fArrays.size() &&
               take(file.vec3fArrays[id].v.data(),
                    file.vec3fArrays[id].v.size() *
                        sizeof(rigExec::RigExecWireVec3f));
    case Tag::Vec3dArray:
        return id < file.vec3dArrays.size() &&
               take(file.vec3dArrays[id].v.data(),
                    file.vec3dArrays[id].v.size() *
                        sizeof(rigExec::RigExecWireVec3d));
    case Tag::Matrix4dArray:
        return id < file.matrix4dArrays.size() &&
               take(file.matrix4dArrays[id].v.data(),
                    file.matrix4dArrays[id].v.size() *
                        sizeof(rigExec::RigExecWireMatrix4d));
    case Tag::TokenArray:
        if (id >= file.tokenArrays.size())
            return false;
        for (const auto &token : file.tokenArrays[id].v) {
            const uint64_t size = token.size();
            bytes->append(reinterpret_cast<const char *>(&size), sizeof(size));
            bytes->append(token);
        }
        return true;
    case Tag::BoolArray:
        return id < file.boolArrays.size() &&
               take(file.boolArrays[id].v.data(), file.boolArrays[id].v.size());
    default:
        return false;
    }
}

/// The elements of input slot \p slot's default, as bytes.
bool
_BinarySlotBytes(const _BinaryFile &file, int64_t slot, std::string *bytes)
{
    return slot >= 0 && size_t(slot) < file.inputs.size() &&
           _BinaryArrayBytes(
               file, file.values[file.inputs[size_t(slot)].value()], bytes);
}

/// Whether \p a holds an array of array input tag \p tag's element type.
bool
_BinaryHoldsArray(const UsdAttribute &a, rigExec::fb::InputTag tag)
{
    using Tag = rigExec::fb::InputTag;
    if (!a || !a.GetTypeName().IsArray()) {
        return false;
    }
    const TfType type = a.GetTypeName().GetType();
    switch (tag) {
    case Tag::IntArray:
        return type == TfType::Find<VtIntArray>();
    case Tag::FloatArray:
        return type == TfType::Find<VtFloatArray>();
    case Tag::DoubleArray:
        return type == TfType::Find<VtDoubleArray>();
    case Tag::Vec2fArray:
        return type == TfType::Find<VtVec2fArray>();
    case Tag::Vec3fArray:
        return type == TfType::Find<VtVec3fArray>();
    case Tag::Vec3dArray:
        return type == TfType::Find<VtVec3dArray>();
    case Tag::Matrix4dArray:
        return type == TfType::Find<VtMatrix4dArray>();
    case Tag::TokenArray:
        return type == TfType::Find<VtTokenArray>();
    case Tag::BoolArray:
        return type == TfType::Find<VtBoolArray>();
    default:
        return false;
    }
}

/// \p a's array of \p tag at \p time, as bytes; false (and empty) when the
/// typed Get fails.
bool
_BinaryStageArray(const UsdAttribute &a, rigExec::fb::InputTag tag,
                  UsdTimeCode time, std::string *bytes)
{
    using Tag = rigExec::fb::InputTag;
    bytes->clear();
    const auto read = [&](auto *array) {
        if (!a || !a.Get(array, time)) {
            return false;
        }
        if (!array->empty()) {
            bytes->assign(reinterpret_cast<const char *>(array->cdata()),
                          array->size() * sizeof((*array)[0]));
        }
        return true;
    };
    switch (tag) {
    case Tag::IntArray: {
        VtIntArray v;
        return read(&v);
    }
    case Tag::FloatArray: {
        VtFloatArray v;
        return read(&v);
    }
    case Tag::DoubleArray: {
        VtDoubleArray v;
        return read(&v);
    }
    case Tag::Vec2fArray: {
        VtVec2fArray v;
        return read(&v);
    }
    case Tag::Vec3fArray: {
        VtVec3fArray v;
        return read(&v);
    }
    case Tag::Vec3dArray: {
        VtVec3dArray v;
        if (!a || !a.Get(&v, time))
            return false;
        for (const auto &point : v)
            for (int axis = 0; axis < 3; ++axis)
                bytes->append(reinterpret_cast<const char *>(&point[axis]),
                              sizeof(double));
        return true;
    }
    case Tag::Matrix4dArray: {
        VtMatrix4dArray v;
        if (!a || !a.Get(&v, time))
            return false;
        for (const auto &matrix : v)
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    bytes->append(reinterpret_cast<const char *>(&matrix[r][c]),
                                  sizeof(double));
        return true;
    }
    case Tag::TokenArray: {
        VtTokenArray v;
        if (!a || !a.Get(&v, time))
            return false;
        for (const auto &token : v) {
            const auto &text = token.GetString();
            const uint64_t size = text.size();
            bytes->append(reinterpret_cast<const char *>(&size), sizeof(size));
            bytes->append(text);
        }
        return true;
    }
    case Tag::BoolArray: {
        VtBoolArray v;
        if (!a || !a.Get(&v, time))
            return false;
        for (bool bit : v)
            bytes->push_back(bit ? char(1) : char(0));
        return true;
    }
    default:
        return false;
    }
}

/// \p live's elements, as bytes.
template <class Elements>
std::string
_BinaryBytesOf(const Elements &live)
{
    return live.empty()
               ? std::string()
               : std::string(reinterpret_cast<const char *>(live.data()),
                             live.size() * sizeof(live[0]));
}

/// What one comparison counted, for the per-fixture summary line.
struct _BinaryCompareStats {
    size_t reads = 0;
    size_t topologies = 0;
    /// Of the topologies, those stored raw.
    size_t rawTopologies = 0;
    size_t droppedEntries = 0;
    size_t samples = 0;
    size_t bases = 0;
    size_t readRows = 0;
    size_t valueRows = 0;
    size_t enumeratedKeys = 0;
    size_t defaults = 0;
    size_t overrideNumbers = 0;
    size_t propertyChains = 0;
    size_t fieldFacts = 0;
    size_t frameRecords = 0;
    size_t recordLists = 0;
    size_t pointBindings = 0;
    size_t sampleBindings = 0;
    /// Sample bindings that answered at the bake time, whose pool entry
    /// holds the resolved input rather than the points the run consumed.
    size_t answeredSamples = 0;
    /// The array inputs, and the sites that read them: live and rest
    /// path-read rows, blend samples, layout pairs, chain bases, painted
    /// arrays and the oracle's points.
    size_t arrayInputs = 0;
    size_t arrayRows = 0;
    size_t arrayRestRows = 0;
    size_t arrayBlendSamples = 0;
    size_t arrayBases = 0;
    size_t arrayPainted = 0;
    size_t arrayOracle = 0;
};

_BinaryCompareStats *_binaryStats = nullptr;
const rigExec::RigExecBakedProgramImpl *_binaryProgram = nullptr;

void
_BinaryCompareBoundWalk(const rigExec::RigExecBakedWalk &live, int rawLeaf,
                        const _BinaryRead &wire, const _BinaryFile &file)
{
    CHECK(_binaryProgram);
    if (!_binaryProgram)
        return;
    const auto &program = *_binaryProgram;
    const auto compare = [&](const auto &hops, const auto &candidates) {
        CHECK(hops.size() == candidates.size());
        for (size_t i = 0; i < hops.size() && i < candidates.size(); ++i) {
            const auto &hop = hops[i];
            const auto &candidate = candidates[i];
            CHECK(_BinarySlotName(file, candidate.slot) ==
                  hop.path.GetString());
            int32_t version = -1;
            uint8_t kind = 0;
            if (hop.chain >= 0) {
                const auto &chain = program.propertyChains[size_t(hop.chain)];
                kind = 1;
                version = int32_t(chain.versionBase + chain.revisions.size());
            } else if (hop.record >= 0) {
                kind = 2;
                version =
                    int32_t(program.propertyRecords[size_t(hop.record)].id);
            }
            CHECK(candidate.kind == kind);
            CHECK(candidate.version == version);
            CHECK(candidate.raw == (hop.leaf >= 0));
            CHECK(candidate.crossDomain == hop.crossDomain);
        }
    };
    compare(live.hops, wire.propertyCandidates);
    compare(live.doubleHops, wire.doubleCandidates);
    if (rawLeaf >= 0) {
        CHECK(wire.rawFallbackSlot >= 0);
        if (wire.rawFallbackSlot >= 0) {
            CHECK(_BinarySlotName(file, uint32_t(wire.rawFallbackSlot)) ==
                  program.headLeaves[size_t(rawLeaf)].path.GetString());
        }
    } else {
        CHECK(wire.rawFallbackSlot == -1);
    }
}

void
_BinaryCompareResolvedBinding(const UsdAttribute &head, const _BinaryRead &wire,
                              const _BinaryFile &file)
{
    if (!_binaryProgram)
        return;
    if (wire.mode == rigExec::fb::ReadMode::Raw ||
        rigExec::RigExecFormatIsArrayTag(wire.tag)) {
        CHECK(wire.propertyCandidates.empty());
        CHECK(wire.doubleCandidates.empty());
        CHECK(wire.rawFallbackSlot == -1);
        return;
    }
    const auto &program = *_binaryProgram;
    const auto attributes = [&](UsdAttribute first) {
        std::vector<UsdAttribute> result;
        std::set<SdfPath> visited;
        while (first && visited.insert(first.GetPath()).second) {
            result.push_back(first);
            SdfPathVector sources;
            first.GetConnections(&sources);
            first = sources.size() == 1
                        ? program.stage->GetAttributeAtPath(sources.front())
                        : UsdAttribute();
        }
        return result;
    };
    auto normal = attributes(head);
    std::vector<UsdAttribute> doubles;
    if (wire.tag == rigExec::fb::InputTag::Float ||
        wire.tag == rigExec::fb::InputTag::Bool) {
        const auto wide = std::find_if(
            normal.begin(), normal.end(), [](const UsdAttribute &a) {
                return a.GetTypeName() == SdfValueTypeNames->Double;
            });
        if (wide != normal.end()) {
            doubles = attributes(*wide);
            normal.erase(wide + (wide == normal.begin() ? 0 : 1), normal.end());
        }
    }
    const auto compare = [&](const auto &live, const auto &candidates,
                             bool raw) {
        CHECK(live.size() == candidates.size());
        for (size_t i = 0; i < live.size() && i < candidates.size(); ++i) {
            const auto path = live[i].GetPath();
            const auto &candidate = candidates[i];
            CHECK(_BinarySlotName(file, candidate.slot) == path.GetString());
            int32_t version = -1;
            uint8_t kind = 0;
            for (const auto &chain : program.propertyChains) {
                if (chain.target != path)
                    continue;
                kind = 1;
                version = int32_t(chain.versionBase + chain.revisions.size());
                break;
            }
            if (version < 0) {
                for (const auto &record : program.propertyRecords) {
                    if (record.consumer != path)
                        continue;
                    kind = 2;
                    version = int32_t(record.id);
                    break;
                }
            }
            CHECK(candidate.kind == kind);
            CHECK(candidate.version == version);
            CHECK(candidate.raw == raw);
        }
    };
    compare(normal, wire.propertyCandidates, doubles.empty());
    compare(doubles, wire.doubleCandidates, true);
    CHECK(wire.rawFallbackSlot == -1);
}

// -- Reads -----------------------------------------------------------------

/// A registered program read against its file read: Baked mode, the
/// override number, Varying and LongWay as the program routes it, ViaChain
/// exactly when the walk crosses a chain target, the walk headed by the
/// input's head, and the hop a pinned query reads selected.
template <class T>
void
_BinaryCompareRoute(const rigExec::RigExecBakedInput<T> &live,
                    const _BinaryRead &wire, const _BinaryFile &file)
{
    using Flags = rigExec::fb::InputReadFlags;
    CHECK(wire.mode == rigExec::fb::ReadMode::Baked);
    CHECK(wire.overrideIndex == live.overrideIndex);
    const bool varying = (wire.flags & uint8_t(Flags::Varying)) != 0;
    const bool longWay = (wire.flags & uint8_t(Flags::LongWay)) != 0;
    const bool viaChain = (wire.flags & uint8_t(Flags::ViaChain)) != 0;
    const bool sourceBacked = (wire.flags & uint8_t(Flags::SourceBacked)) != 0;
    CHECK(varying == live.varying);
    CHECK(longWay == bool(live.resolvedAttr));
    CHECK(sourceBacked == live.sourceBacked);
    if (sourceBacked) {
        CHECK(!varying && !longWay && !viaChain && live.walk < 0);
        CHECK(wire.walk.size() == 1 && wire.sampleTime == 0);
        CHECK(wire.propertyCandidates.empty() && wire.doubleCandidates.empty());
        CHECK(wire.rawFallbackSlot == -1);
        if (wire.walk.size() == 1 && wire.walk[0] < file.inputs.size())
            CHECK(file.inputs[wire.walk[0]].type() == wire.tag);
    }
    if (live.head) {
        CHECK(!wire.walk.empty() && _BinarySlotName(file, wire.walk[0]) ==
                                        live.head.GetPath().GetString());
    } else {
        CHECK(wire.walk.empty());
    }
    bool crosses = false;
    for (const uint32_t slot : wire.walk) {
        crosses = crosses ||
                  (slot < file.inputs.size() && file.inputs[slot].chain() >= 0);
    }
    CHECK(viaChain == crosses);
    int selected = sourceBacked ? 0 : -1;
    if (live.varying && !live.resolvedAttr && live.query.IsValid()) {
        const std::string pinned =
            live.query.GetAttribute().GetPath().GetString();
        for (size_t k = 0; k < wire.walk.size(); ++k) {
            if (_BinarySlotName(file, wire.walk[k]) == pinned) {
                selected = int(k);
                break;
            }
        }
        CHECK(selected >= 0);
    }
    CHECK(int(wire.selected) == selected);
    if (_binaryProgram && live.walk >= 0) {
        const auto &reader = _binaryProgram->readerWalks[size_t(live.walk)];
        _BinaryCompareBoundWalk(reader.walk, reader.rawLeaf, wire, file);
    } else {
        CHECK(wire.propertyCandidates.empty());
        CHECK(wire.doubleCandidates.empty());
        CHECK(wire.rawFallbackSlot == -1);
    }
}

/// The constant of \p wire, checked to be of \p tag; null when it is not.
const rigExec::fb::RigExecWireValue *
_BinaryConstant(const _BinaryFile &file, const _BinaryRead &wire,
                rigExec::fb::InputTag tag)
{
    CHECK(wire.tag == tag);
    CHECK(wire.constant < file.values.size());
    if (wire.tag != tag || wire.constant >= file.values.size()) {
        return nullptr;
    }
    const rigExec::fb::RigExecWireValue &value = file.values[wire.constant];
    CHECK(value.tag == tag);
    return value.tag == tag ? &value : nullptr;
}

uint64_t
_BinaryBits(double d)
{
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(d));
    return bits;
}

uint64_t
_BinaryBits(float f)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(f));
    return bits;
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, double live,
                  const _BinaryFile &)
{
    return c.bits == _BinaryBits(live);
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, float live,
                  const _BinaryFile &)
{
    return c.bits == _BinaryBits(live);
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, bool live,
                  const _BinaryFile &)
{
    return c.bits == (live ? 1u : 0u);
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, int live,
                  const _BinaryFile &)
{
    return c.bits == uint64_t(uint32_t(live));
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c,
                  const GfMatrix4d &live, const _BinaryFile &)
{
    if (!c.matrix) {
        return false;
    }
    for (int r = 0; r < 4; ++r) {
        for (int col = 0; col < 4; ++col) {
            if (!_BinaryEq(live[r][col], (*c.matrix)[size_t(r * 4 + col)])) {
                return false;
            }
        }
    }
    return true;
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, const TfToken &live,
                  const _BinaryFile &file)
{
    return c.bits <= 0xffffffffull &&
           _BinaryText(file, uint32_t(c.bits)) == live.GetString();
}

bool
_BinaryConstantIs(const rigExec::fb::RigExecWireValue &c, const GfVec3d &live,
                  const _BinaryFile &)
{
    return c.vec3d && _BinaryEq(live[0], (*c.vec3d)[0]) &&
           _BinaryEq(live[1], (*c.vec3d)[1]) &&
           _BinaryEq(live[2], (*c.vec3d)[2]);
}

template <class T>
constexpr rigExec::fb::InputTag
_BinaryTagOf()
{
    using Tag = rigExec::fb::InputTag;
    if constexpr (std::is_same_v<T, double>) {
        return Tag::Double;
    } else if constexpr (std::is_same_v<T, float>) {
        return Tag::Float;
    } else if constexpr (std::is_same_v<T, bool>) {
        return Tag::Bool;
    } else if constexpr (std::is_same_v<T, int>) {
        return Tag::Int;
    } else if constexpr (std::is_same_v<T, GfMatrix4d>) {
        return Tag::Matrix4d;
    } else if constexpr (std::is_same_v<T, TfToken>) {
        return Tag::Token;
    } else {
        static_assert(std::is_same_v<T, GfVec3d>, "no input tag");
        return Tag::Vec3d;
    }
}

template <class T>
void
_BinaryCompareInput(const rigExec::RigExecBakedInput<T> &live,
                    const _BinaryRead *wire, const _BinaryFile &file)
{
    CHECK(wire);
    if (!wire) {
        return;
    }
    if (_binaryStats) {
        ++_binaryStats->reads;
    }
    const rigExec::fb::RigExecWireValue *constant =
        _BinaryConstant(file, *wire, _BinaryTagOf<T>());
    if (constant) {
        CHECK(_BinaryConstantIs(
            *constant, live.sourceBacked ? live.sourceFallback : live.constant,
            file));
    }
    _BinaryCompareRoute(live, *wire, file);
}

template <class T>
void
_BinaryCompareInput(const rigExec::RigExecBakedInput<T> &live,
                    const std::unique_ptr<_BinaryRead> &wire,
                    const _BinaryFile &file)
{
    _BinaryCompareInput(live, wire.get(), file);
}

template <class T>
void
_BinaryCompareInput(const rigExec::RigExecBakedInput<T> &live,
                    const _BinaryRead &wire, const _BinaryFile &file)
{
    _BinaryCompareInput(live, &wire, file);
}

/// A geometry read through RigExecResolvedInputs: Resolved, a Float with
/// \p fallback as its constant, its walk headed by \p head (empty without
/// one).
void
_BinaryCompareResolvedFloat(const UsdAttribute &head, float fallback,
                            const _BinaryRead *wire, const _BinaryFile &file)
{
    CHECK(wire);
    if (!wire) {
        return;
    }
    if (_binaryStats) {
        ++_binaryStats->reads;
    }
    CHECK(wire->mode == rigExec::fb::ReadMode::Resolved);
    CHECK(wire->overrideIndex == -1 && wire->selected == -1);
    const rigExec::fb::RigExecWireValue *constant =
        _BinaryConstant(file, *wire, rigExec::fb::InputTag::Float);
    if (constant) {
        CHECK(constant->bits == _BinaryBits(fallback));
    }
    if (head) {
        CHECK(!wire->walk.empty() && _BinarySlotName(file, wire->walk[0]) ==
                                         head.GetPath().GetString());
    } else {
        CHECK(wire->walk.empty());
    }
    _BinaryCompareResolvedBinding(head, *wire, file);
}

// -- Slot inventory, constants, steps, clusters, cones ---------------------

void
_BinaryCompareSlotMeta(const rigExec::RigExecBakedProgramImpl &program,
                       const rigExec::fb::RigExecWireSlotMeta &meta,
                       const _BinaryFile &file)
{
    CHECK(program.paths.size() == meta.paths.size());
    for (size_t i = 0; i < meta.paths.size() && i < program.paths.size(); ++i) {
        CHECK(program.paths[i].GetString() == _BinaryText(file, meta.paths[i]));
    }
    CHECK(program.slotKind.size() == meta.slotKind.size());
    for (size_t i = 0; i < meta.slotKind.size() && i < program.slotKind.size();
         ++i) {
        CHECK(uint8_t(program.slotKind[i]) == uint8_t(meta.slotKind[i]));
    }
    CHECK(program.providerActive.size() == program.paths.size());
    CHECK(meta.providerActive.size() == program.providerActive.size());
    for (size_t i = 0;
         i < meta.providerActive.size() && i < program.providerActive.size();
         ++i) {
        CHECK(meta.providerActive[i] ==
              (program.providerActive[i] ? uint8_t(1) : uint8_t(0)));
    }
    _BinaryCheckEqual(program.parent, meta.parent);
    _BinaryCheckEqual(program.propParent, meta.propParent);
    _BinaryCheckEqual(program.xformSlots, meta.xformSlots);
    CHECK(program.xformPrimsBySlot.size() == meta.xformPaths.size());
    for (size_t i = 0;
         i < meta.xformPaths.size() && i < program.xformPrimsBySlot.size();
         ++i) {
        CHECK(program.xformPrimsBySlot[i].GetPath().GetString() ==
              _BinaryText(file, meta.xformPaths[i]));
    }
    _BinaryCheckEqual(program.jointSlots, meta.jointSlots);
    CHECK(program.jointPaths.size() == meta.jointPaths.size());
    for (size_t i = 0;
         i < meta.jointPaths.size() && i < program.jointPaths.size(); ++i) {
        CHECK(program.jointPaths[i].GetString() ==
              _BinaryText(file, meta.jointPaths[i]));
    }
    _BinaryCheckEqual(program.controlSlots, meta.controlSlots);
    CHECK(program.controlPaths.size() == meta.controlPaths.size());
    for (size_t i = 0;
         i < meta.controlPaths.size() && i < program.controlPaths.size(); ++i) {
        CHECK(program.controlPaths[i].GetString() ==
              _BinaryText(file, meta.controlPaths[i]));
    }
    CHECK(program.solverArrays.size() == meta.solverArrayPaths.size());
    CHECK(program.solverArrays.size() == meta.solverArrayElements.size());
    for (size_t i = 0;
         i < meta.solverArrayPaths.size() &&
         i < meta.solverArrayElements.size() && i < program.solverArrays.size();
         ++i) {
        CHECK(program.solverArrays[i].first.GetString() ==
              _BinaryText(file, meta.solverArrayPaths[i]));
        CHECK(int64_t(program.solverArrays[i].second) ==
              int64_t(meta.solverArrayElements[i]));
    }
    _BinaryCheckEqual(program.jointPublishOrder, meta.jointPublishOrder);
    _BinaryCheckEqual(program.controlPublishOrder, meta.controlPublishOrder);
    _BinaryCheckEqual(program.solverPublishOrder, meta.solverPublishOrder);
    CHECK(program.jointPathsAscending == meta.jointPathsAscending);
    CHECK(program.controlPathsAscending == meta.controlPathsAscending);
    CHECK(program.solverArraysAscending == meta.solverArraysAscending);
    CHECK(program.needFinal.size() == meta.needFinal.size());
    for (size_t i = 0;
         i < meta.needFinal.size() && i < program.needFinal.size(); ++i) {
        CHECK((program.needFinal[i] != 0) == (meta.needFinal[i] != 0));
    }
    CHECK(program.needBase.size() == meta.needBase.size());
    for (size_t i = 0; i < meta.needBase.size() && i < program.needBase.size();
         ++i) {
        CHECK((program.needBase[i] != 0) == (meta.needBase[i] != 0));
    }
}

template <class M>
void
_BinaryCompareMatrices(const std::vector<M> &live,
                       const std::vector<rigExec::RigExecWireAffine34f> &wire)
{
    CHECK(live.size() == wire.size());
    for (size_t i = 0; i < live.size() && i < wire.size(); ++i) {
        _BinaryCheckAffine(live[i], wire[i]);
    }
}

template <class Flags, class Bytes>
void
_BinaryCompareFlags(const Flags &live, const Bytes &wire)
{
    CHECK(live.size() == wire.size());
    for (size_t i = 0; i < live.size() && i < wire.size(); ++i) {
        CHECK((live[i] != 0) == (wire[i] != 0));
    }
}

void
_BinaryCompareConstants(const rigExec::RigExecBakedProgramImpl &program,
                        const rigExec::fb::RigExecWireConstants &constants,
                        const _BinaryFile &file)
{
    _BinaryCompareMatrices(program.restM, constants.restM);
    CHECK(program.restPts.size() == constants.restPts.size());
    for (size_t i = 0;
         i < constants.restPts.size() && i < program.restPts.size(); ++i) {
        _BinaryCompareLandmarkSet(program.restPts[i], constants.restPts[i]);
    }
    CHECK(program.restFrames.size() == constants.restFrames.size());
    for (size_t i = 0;
         i < constants.restFrames.size() && i < program.restFrames.size();
         ++i) {
        _BinaryCheckFrame(program.restFrames[i], constants.restFrames[i]);
    }
    _BinaryCompareMatrices(program.selfD, constants.selfD);
    _BinaryCompareMatrices(program.parentDinv, constants.parentDinv);
    CHECK(program.rotOrder.size() == constants.rotOrder.size());
    for (size_t i = 0;
         i < constants.rotOrder.size() && i < program.rotOrder.size(); ++i) {
        CHECK(program.rotOrder[i].GetString() ==
              _BinaryText(file, constants.rotOrder[i]));
    }
    _BinaryCompareMatrices(program.restRoundTrip, constants.restRoundTrip);
    _BinaryCompareMatrices(program.defaultRoundTrip,
                           constants.defaultRoundTrip);
    _BinaryCompareFlags(program.posedAuthored, constants.posedAuthored);
    _BinaryCompareMatrices(program.posedAuthoredM, constants.posedAuthoredM);
    _BinaryCompareFlags(program.noScaleAvars, constants.noScaleAvars);
    CHECK(program.rotationSign.size() == constants.rotationSign.size());
    for (size_t i = 0;
         i < constants.rotationSign.size() && i < program.rotationSign.size();
         ++i) {
        CHECK(uint8_t(program.rotationSign[i]) == constants.rotationSign[i]);
    }
    _BinaryCheckEqual(program.avarConstants, constants.avarConstants);
}

void
_BinaryCompareRanges(const std::vector<rigExec::RigExecBakedSlotRange> &live,
                     const std::vector<rigExec::fb::SlotRange> &wire)
{
    CHECK(live.size() == wire.size());
    for (size_t r = 0; r < live.size() && r < wire.size(); ++r) {
        CHECK(uint8_t(live[r].domain) == uint8_t(wire[r].domain()));
        CHECK(int64_t(live[r].begin) == int64_t(wire[r].begin()));
        CHECK(int64_t(live[r].end) == int64_t(wire[r].end()));
    }
}

rigExec::fb::InputTag
_BinaryLeafTag(const rigExec::RigExecRevisionLeafKey &key,
               const rigExec::RigExecBakedProgramImpl &program)
{
    using Type = rigExec::RigExecRevisionLeafType;
    using Tag = rigExec::fb::InputTag;
    switch (key.type) {
    case Type::Bool:
        return Tag::Bool;
    case Type::Int:
        return Tag::Int;
    case Type::Float:
        return Tag::Float;
    case Type::Double:
        return Tag::Double;
    case Type::Dial: {
        const auto a = program.stage->GetAttributeAtPath(key.path);
        return a && a.GetTypeName().GetType() == TfType::Find<float>()
                   ? Tag::Float
                   : Tag::Double;
    }
    case Type::Token:
        return Tag::Token;
    case Type::Matrix4d:
        return Tag::Matrix4d;
    case Type::Vec3d:
        return Tag::Vec3d;
    case Type::Vec3f:
        return Tag::Vec3f;
    case Type::Vec3i:
        return Tag::Vec3i;
    case Type::IntArray:
        return Tag::IntArray;
    case Type::FloatArray:
        return Tag::FloatArray;
    case Type::DoubleArray:
        return Tag::DoubleArray;
    case Type::Vec2fArray:
        return Tag::Vec2fArray;
    case Type::Vec3fArray:
        return Tag::Vec3fArray;
    }
    CHECK(
        false); // An unknown native declaration must not disappear from the judge.
    return Tag::Float;
}

// Compare the declared fallback independently of the consuming run. A raw
// static int3 declaration is an explicit compile literal, rather than a slot.
void
_BinaryCompareKeyRead(const rigExec::RigExecRevisionLeafKey &key,
                      const _BinaryRead &read, const _BinaryFile &file)
{
    CHECK(_binaryProgram);
    if (!_binaryProgram)
        return;
    const auto &program = *_binaryProgram;
    const auto tag = _BinaryLeafTag(key, program);
    const auto *value = _BinaryConstant(file, read, tag);
    CHECK(read.sampleTime == uint8_t(key.time));
    CHECK(read.overrideIndex == -1 && read.selected == -1);
    if (!value)
        return;
    VtValue fallback = key.fallback;
    if (key.type == rigExec::RigExecRevisionLeafType::Vec3i &&
        key.flavour == rigExec::RigExecRevisionLeafFlavour::Raw &&
        read.mode == rigExec::fb::ReadMode::Pinned) {
        GfVec3i literal;
        const auto a = program.stage->GetAttributeAtPath(key.path);
        if (a && a.Get(&literal,
                       key.time == rigExec::RigExecRevisionLeafTime::AtDefault
                           ? UsdTimeCode::Default()
                           : RigExecTimeCodeOf(file.bakeTime)))
            fallback = VtValue(literal);
    }
    using Tag = rigExec::fb::InputTag;
    switch (tag) {
    case Tag::Bool:
        CHECK(_BinaryConstantIs(
            *value,
            fallback.IsHolding<bool>() ? fallback.UncheckedGet<bool>() : false,
            file));
        break;
    case Tag::Int:
        CHECK(_BinaryConstantIs(
            *value,
            fallback.IsHolding<int>() ? fallback.UncheckedGet<int>() : 0,
            file));
        break;
    case Tag::Float:
        CHECK(_BinaryConstantIs(*value,
                                fallback.IsHolding<float>()
                                    ? fallback.UncheckedGet<float>()
                                : fallback.IsHolding<double>()
                                    ? float(fallback.UncheckedGet<double>())
                                    : 0.0f,
                                file));
        break;
    case Tag::Double:
        CHECK(_BinaryConstantIs(*value,
                                fallback.IsHolding<double>()
                                    ? fallback.UncheckedGet<double>()
                                    : 0.0,
                                file));
        break;
    case Tag::Token:
        CHECK(_BinaryConstantIs(*value,
                                fallback.IsHolding<TfToken>()
                                    ? fallback.UncheckedGet<TfToken>()
                                    : TfToken(),
                                file));
        break;
    case Tag::Matrix4d:
        CHECK(_BinaryConstantIs(*value,
                                fallback.IsHolding<GfMatrix4d>()
                                    ? fallback.UncheckedGet<GfMatrix4d>()
                                    : GfMatrix4d(0.0),
                                file));
        break;
    case Tag::Vec3d:
        CHECK(_BinaryConstantIs(*value,
                                fallback.IsHolding<GfVec3d>()
                                    ? fallback.UncheckedGet<GfVec3d>()
                                    : GfVec3d(0.0),
                                file));
        break;
    case Tag::Vec3f: {
        const auto v = fallback.IsHolding<GfVec3f>()
                           ? fallback.UncheckedGet<GfVec3f>()
                           : GfVec3f(0.0f);
        CHECK(value->vec3f && _BinaryEq(v[0], (*value->vec3f)[0]) &&
              _BinaryEq(v[1], (*value->vec3f)[1]) &&
              _BinaryEq(v[2], (*value->vec3f)[2]));
        break;
    }
    case Tag::Vec3i: {
        const auto v = fallback.IsHolding<GfVec3i>()
                           ? fallback.UncheckedGet<GfVec3i>()
                           : GfVec3i(0);
        CHECK(value->vec3i && v[0] == (*value->vec3i)[0] &&
              v[1] == (*value->vec3i)[1] && v[2] == (*value->vec3i)[2]);
        break;
    }
    default: {
        std::string bytes;
        CHECK(_BinaryArrayBytes(file, *value, &bytes));
        // All supported declaration array fallbacks are empty. A future
        // nonempty fallback needs a typed comparison, never a silent skip.
        CHECK(fallback.IsEmpty() ||
              (fallback.IsHolding<VtIntArray>() &&
               fallback.UncheckedGet<VtIntArray>().empty()) ||
              (fallback.IsHolding<VtFloatArray>() &&
               fallback.UncheckedGet<VtFloatArray>().empty()) ||
              (fallback.IsHolding<VtDoubleArray>() &&
               fallback.UncheckedGet<VtDoubleArray>().empty()) ||
              (fallback.IsHolding<VtVec2fArray>() &&
               fallback.UncheckedGet<VtVec2fArray>().empty()) ||
              (fallback.IsHolding<VtVec3fArray>() &&
               fallback.UncheckedGet<VtVec3fArray>().empty()));
        CHECK(bytes.empty());
        break;
    }
    }
    if (!read.walk.empty())
        CHECK(_BinarySlotName(file, read.walk.front()) == key.path.GetString());
    const bool raw =
        key.flavour == rigExec::RigExecRevisionLeafFlavour::Raw ||
        key.flavour == rigExec::RigExecRevisionLeafFlavour::OverlayThenRaw ||
        key.flavour == rigExec::RigExecRevisionLeafFlavour::Present;
    if (raw && !read.walk.empty()) {
        CHECK(read.mode == rigExec::fb::ReadMode::Raw);
        CHECK(read.walk.size() == 1);
    }
}

void
_BinaryCompareLeafSites(
    const rigExec::RigExecBakedPathLeaves &leaves,
    const std::vector<rigExec::fb::RigExecWireExternalDeclaredInput> &sites,
    const _BinaryFile &file)
{
    CHECK(sites.size() == leaves.decl.keys.size());
    for (size_t k = 0; k < sites.size() && k < leaves.decl.keys.size(); ++k) {
        const auto &key = leaves.decl.keys[k];
        const auto &site = sites[k];
        CHECK(_BinaryText(file, site.path) == key.path.GetString());
        CHECK(uint8_t(site.time) == uint8_t(key.time));
        CHECK(uint8_t(site.flavour) == uint8_t(key.flavour));
        CHECK(site.read);
        if (!site.read)
            continue;
        _BinaryCompareKeyRead(key, *site.read, file);
        const bool literal =
            key.type == rigExec::RigExecRevisionLeafType::Vec3i &&
            key.flavour == rigExec::RigExecRevisionLeafFlavour::Raw &&
            site.read->mode == rigExec::fb::ReadMode::Pinned;
        if (literal) {
            GfVec3i held;
            const auto a = _binaryProgram->stage->GetAttributeAtPath(key.path);
            const bool has =
                a &&
                a.Get(&held,
                      key.time == rigExec::RigExecRevisionLeafTime::AtDefault
                          ? UsdTimeCode::Default()
                          : RigExecTimeCodeOf(file.bakeTime));
            CHECK(site.fallbackHasValue == (has || !key.fallback.IsEmpty()));
        } else
            CHECK(site.fallbackHasValue == !key.fallback.IsEmpty());
        CHECK(site.allowFloatToDouble ==
              (key.type == rigExec::RigExecRevisionLeafType::Dial &&
               site.read->tag == rigExec::fb::InputTag::Double));
        CHECK(site.exactVersion ==
              (k < leaves.exactVersions.size() ? leaves.exactVersions[k] : -1));
        CHECK(site.exactRecord == (k < leaves.exactRecordIndices.size()
                                       ? leaves.exactRecordIndices[k]
                                       : -1));
        CHECK(site.exactValueType == (k < leaves.exactValueTypes.size()
                                          ? leaves.exactValueTypes[k]
                                          : -1));
        for (const auto *segment :
             {&site.read->propertyCandidates, &site.read->doubleCandidates})
            for (const auto &hop : *segment)
                CHECK(hop.kind == 0 && hop.version == -1 &&
                      hop.crossDomain == -1 && hop.poseWeight == -1);
        const bool body =
            (site.exactVersion < 0 ||
             key.type == rigExec::RigExecRevisionLeafType::Double) &&
            k < leaves.walks.size() && leaves.walks[k] >= 0;
        CHECK(bool(site.bodyWalk) == body);
        if (body && site.bodyWalk) {
            _BinaryCompareKeyRead(key, *site.bodyWalk, file);
            const auto &reader =
                _binaryProgram->readerWalks[size_t(leaves.walks[k])];
            _BinaryCompareBoundWalk(reader.walk, reader.rawLeaf, *site.bodyWalk,
                                    file);
        }
    }
}

struct _BinaryMemoInventory {
    std::map<uint32_t, std::function<void(const _BinaryRead &)>> bindings;
    std::map<uint32_t, std::vector<SdfPath>> overridePaths;
};

// Native visitation order chooses the same first binding for each typed
// leaf as the per-step scan. Keep every path alias of an override ID.
static _BinaryMemoInventory
_BinaryBuildMemoInventory(const rigExec::RigExecBakedProgramImpl &program,
                          const _BinaryFile &file)
{
    _BinaryMemoInventory inventory;
    rigExec::frozenDetail::_ForEachPatchableInput(
        program, [&](const auto &input) {
            using T = std::decay_t<decltype(input.constant)>;
            if (input.leaf < 0)
                return;
            const uint32_t leaf = program.leaves.Of<T>().id[size_t(input.leaf)];
            inventory.bindings.emplace(
                leaf, [&file, input](const _BinaryRead &read) {
                    const auto *constant =
                        _BinaryConstant(file, read, _BinaryTagOf<T>());
                    if (constant)
                        CHECK(_BinaryConstantIs(*constant,
                                                input.sourceBacked
                                                    ? input.sourceFallback
                                                    : input.constant,
                                                file));
                    _BinaryCompareRoute(input, read, file);
                });
        });
    for (const auto &[path, id] : program.headOverrideSlots) {
        inventory.overridePaths[id].push_back(path);
    }
    return inventory;
}

void
_BinaryCompareHeadMemo(const rigExec::RigExecBakedProgramImpl &program,
                       const rigExec::RigExecBakedStep &live,
                       const rigExec::fb::RigExecWireStep &wire,
                       const _BinaryFile &file,
                       const _BinaryMemoInventory &inventory)
{
    CHECK(wire.headAlwaysRuns == live.alwaysRuns);
    CHECK(wire.headVaryingLeaves == live.varyingLeaves);
    std::set<std::string> expected;
    const auto painted = [&](int object) {
        CHECK(object >= 0 && size_t(object) < program.weightObjects.size());
        if (object < 0 || size_t(object) >= program.weightObjects.size())
            return;
        const auto &path = program.weightObjects[size_t(object)].path;
        for (const auto &entry :
             {std::make_pair("rigExec:values",
                             rigExec::fb::InputTag::FloatArray),
              std::make_pair("rigExec:indices",
                             rigExec::fb::InputTag::IntArray)}) {
            const auto p = path.AppendProperty(TfToken(entry.first));
            if (_BinaryHoldsArray(program.stage->GetAttributeAtPath(p),
                                  entry.second))
                expected.insert(p.GetString());
        }
    };
    const rigExec::RigExecBakedStepIdentity identity =
        rigExec::RigExecBakedIdentityOf(program, live);
    if (identity.kind == rigExec::RigExecBakedOpOriginKind::WeightPacket)
        painted(identity.object);
    if (const int field = rigExec::RigExecBakedWeightFieldOf(program, live);
        field >= 0) {
        CHECK(size_t(field) < program.weightFields.size());
        if (size_t(field) < program.weightFields.size())
            for (int object : program.weightFields[size_t(field)].objects)
                painted(object);
    }
    for (uint32_t id : live.leaves) {
        const auto &leaf = program.headLeaves[id];
        if (leaf.typeMatches &&
            leaf.type != rigExec::RigExecBakedHeadValueType::Vec2fArray) {
            expected.insert(leaf.path.GetString());
        }
    }
    for (uint32_t id : live.overrideSlots) {
        const auto paths = inventory.overridePaths.find(id);
        if (paths == inventory.overridePaths.end())
            continue;
        for (const auto &path : paths->second) {
            const auto attribute = program.stage->GetAttributeAtPath(path);
            if (attribute && !attribute.GetTypeName().IsArray()) {
                expected.insert(path.GetString());
            }
        }
    }
    size_t at = 0;
    for (uint32_t id : live.bindingLeaves) {
        if (id >= program.leafRefs.size()) {
            const size_t index = size_t(id) - program.leafRefs.size();
            CHECK(index < program.pathLeafRefs.size());
            if (index >= program.pathLeafRefs.size())
                continue;
            const auto &ref = program.pathLeafRefs[index];
            const auto *leaves =
                rigExec::RigExecBakedPathLeavesOf(program, ref);
            CHECK(leaves && ref.key < leaves->decl.keys.size());
            if (!leaves || ref.key >= leaves->decl.keys.size())
                continue;
            const auto &key = leaves->decl.keys[ref.key];
            if (ref.owner == rigExec::RigExecBakedPathLeafOwner::WeightField) {
                const auto a = program.stage->GetAttributeAtPath(key.path);
                if (a)
                    expected.insert(key.path.GetString());
                continue;
            }
            CHECK(at < wire.headInputReads.size());
            if (at >= wire.headInputReads.size())
                continue;
            const auto &read = wire.headInputReads[at++];
            _BinaryCompareKeyRead(key, read, file);
            if (ref.key < leaves->walks.size() && leaves->walks[ref.key] >= 0) {
                const auto &reader =
                    program.readerWalks[size_t(leaves->walks[ref.key])];
                _BinaryCompareBoundWalk(reader.walk, reader.rawLeaf, read,
                                        file);
            } else {
                for (const auto *segment :
                     {&read.propertyCandidates, &read.doubleCandidates})
                    for (const auto &hop : *segment)
                        CHECK(hop.kind == 0 && hop.version == -1 &&
                              hop.crossDomain == -1 && hop.poseWeight == -1);
            }
            continue;
        }
        const auto binding = inventory.bindings.find(id);
        CHECK(binding != inventory.bindings.end());
        CHECK(at < wire.headInputReads.size());
        if (at < wire.headInputReads.size()) {
            if (binding != inventory.bindings.end())
                binding->second(wire.headInputReads[at]);
            ++at;
        }
    }
    CHECK(at == wire.headInputReads.size());
    std::set<std::string> actual;
    CHECK(
        std::is_sorted(wire.headInputSlots.begin(), wire.headInputSlots.end()));
    for (uint32_t slot : wire.headInputSlots)
        CHECK(actual.insert(_BinarySlotName(file, slot)).second);
    CHECK(actual == expected);
}

/// Labels are not stored: the runtime rebuilds them from these tables, and
/// testRigExecRuntimeLoader holds every rebuilt label to the program's.
void
_BinaryCompareSteps(const rigExec::RigExecBakedProgramImpl &program,
                    const _BinaryFile &file)
{
    const auto inventory = _BinaryBuildMemoInventory(program, file);
    const auto &steps = file.steps;
    CHECK(program.steps.size() == steps.size());
    for (size_t i = 0; i < steps.size() && i < program.steps.size(); ++i) {
        const rigExec::RigExecBakedStep &live = program.steps[i];
        const rigExec::fb::RigExecWireStep &wire = steps[i];
        CHECK(uint8_t(live.kind) == uint8_t(wire.kind));
        CHECK(live.descriptorKey == wire.descriptorKey);
        CHECK(live.semanticPredecessorKeys == wire.semanticPredecessorKeys);
        CHECK(int64_t(live.object) == int64_t(wire.object));
        CHECK(int64_t(live.part) == int64_t(wire.part));
        _BinaryCompareRanges(live.reads, wire.reads);
        _BinaryCompareRanges(live.writes, wire.writes);
        _BinaryCheckEqual(live.preds, wire.preds);
        _BinaryCheckEqual(live.succs, wire.succs);
        CHECK(live.isHead == wire.isHead);
        _BinaryCompareHeadMemo(program, live, wire, file, inventory);
        CHECK(live.shadowedReads.size() == wire.shadowedReads.size());
        for (size_t k = 0;
             k < live.shadowedReads.size() && k < wire.shadowedReads.size();
             ++k) {
            CHECK(int64_t(live.shadowedReads[k].first) ==
                  int64_t(wire.shadowedReads[k].first));
            CHECK(int64_t(live.shadowedReads[k].second) ==
                  int64_t(wire.shadowedReads[k].second));
        }
        CHECK(live.varyingInputs == wire.varyingInputs);
        _BinaryCheckEqual(live.overrideInputs, wire.overrideInputs);
        CHECK(int64_t(live.cluster) == int64_t(wire.cluster));
        CHECK(int64_t(live.level) == int64_t(wire.level));
        CHECK(_BinaryEq(live.sizeUnits, wire.sizeUnits));
        CHECK(_BinaryEq(live.cost, wire.cost));
        CHECK(live.maxDiagnostics == size_t(wire.maxDiagnostics));
    }
}

void
_BinaryCompareClustering(const rigExec::RigExecBakedProgramImpl &program,
                         const rigExec::fb::RigExecWireClustering &clustering)
{
    const auto &live = program.clustering;
    CHECK(program.opGraph->ops.size() == program.steps.size());
    std::string artifactError;
    CHECK(rigExec::RigExecValidateOpClusters(*program.opGraph, &artifactError));
    CHECK(program.opGraph->clusters.size() == clustering.clusters.size());
    _BinaryCheckEqual(program.opGraph->opClusters, clustering.clusterOf);
    CHECK(live.clusters.size() == clustering.clusters.size());
    for (size_t i = 0;
         i < clustering.clusters.size() && i < live.clusters.size(); ++i) {
        _BinaryCheckEqual(live.clusters[i].members,
                          clustering.clusters[i].members);
        _BinaryCheckEqual(live.clusters[i].preds, clustering.clusters[i].preds);
        _BinaryCheckEqual(live.clusters[i].succs, clustering.clusters[i].succs);
        if (i < program.opGraph->clusters.size()) {
            _BinaryCheckEqual(program.opGraph->clusters[i].members,
                              clustering.clusters[i].members);
            _BinaryCheckEqual(program.opGraph->clusters[i].predecessors,
                              clustering.clusters[i].preds);
            _BinaryCheckEqual(program.opGraph->clusters[i].successors,
                              clustering.clusters[i].succs);
        }
        CHECK(_BinaryEq(live.clusters[i].cost, clustering.clusters[i].cost));
        CHECK(int64_t(live.clusters[i].level) ==
              int64_t(clustering.clusters[i].level));
    }
    _BinaryCheckEqual(live.clusterOf, clustering.clusterOf);
    CHECK(_BinaryEq(live.grainUs, clustering.grainUs));
    CHECK(_BinaryEq(live.serialCost, clustering.serialCost));
    CHECK(_BinaryEq(live.criticalPathCost, clustering.criticalPathCost));
}

void
_BinaryCompareClusterSet(const rigExec::RigExecBakedClusterSet &live,
                         const rigExec::fb::RigExecWireClusterSet *wire,
                         size_t clusters)
{
    CHECK(wire);
    if (!wire) {
        return;
    }
    CHECK(size_t(wire->clusters) == clusters);
    CHECK(live.words == wire->words);
}

template <class Rows>
void
_BinaryCompareLists(const Rows &live,
                    const std::vector<rigExec::fb::RigExecWireIntList> &wire)
{
    CHECK(live.size() == wire.size());
    for (size_t i = 0; i < live.size() && i < wire.size(); ++i) {
        _BinaryCheckEqual(live[i], wire[i].v);
    }
}

/// The source lookup lists retained beside the common graph. Dense native
/// cone closures are query state, not serialized execution state.
void
_BinaryCompareCones(const rigExec::RigExecBakedProgramImpl &program,
                    const rigExec::fb::RigExecWireCones &cones)
{
    const size_t clusters = program.clustering.clusters.size();
    _BinaryCompareClusterSet(program.cones.poseClusters,
                             cones.poseClusters.get(), clusters);
    _BinaryCheckEqual(program.cones.avarCluster, cones.avarCluster);
    _BinaryCompareLists(program.cones.chainBaseClusters,
                        cones.chainBaseClusters);
    _BinaryCompareLists(program.cones.revisionClusters, cones.revisionClusters);
    _BinaryCheckEqual(program.cones.revisionStaticCluster,
                      cones.revisionStaticCluster);
    _BinaryCheckEqual(program.cones.varyingSteps, cones.varyingSteps);
    _BinaryCheckEqual(program.cones.overrideSteps, cones.overrideSteps);
}

// -- The pose tables -------------------------------------------------------

/// A pose interpolator row's solve kind against the program, and the
/// frame drivers after the first, the ML mask and the animated maps'
/// primvar slots it carries.
void
_BinaryCompareRigLogic(
    const rigExec::RigExecBakedProgramImpl::PoseInterpolator &live,
    const rigExec::fb::RigExecWirePoseInterpolator &wire,
    const _BinaryFile &file)
{
    const uint8_t solve = live.mapsSolve && live.maps    ? 3
                          : live.mlSolve && live.network ? 2
                          : live.rigLogicSolve           ? 1
                                                         : 0;
    CHECK(wire.solve == solve);
    if (solve == 1 || solve == 2) {
        _BinaryCheckEqual(live.extraDriverSlots, wire.extraDriverSlots);
        _BinaryCheckEqual(live.extraParentSlots, wire.extraParentSlots);
    }
    if (solve == 3) {
        _BinaryCheckEqual(live.primvarSlots, wire.primvarSlots);
        _BinaryCheckEqual(live.primvarSources, wire.primvarSources);
    }
    CHECK((solve == 2) == bool(wire.mask));
    if (solve == 2 && wire.mask) {
        _BinaryCompareInput(live.mask, wire.mask, file);
    }
}

void
_BinaryCompareSolver(const rigExec::RigExecBakedProgramImpl::Solver &live,
                     const rigExec::fb::RigExecWireSolver &wire,
                     const _BinaryFile &file)
{
    CHECK(live.path.GetString() == _BinaryText(file, wire.path));
    CHECK(live.type.GetString() == _BinaryText(file, wire.type));
    _BinaryCheckEqual(live.restSlots, wire.restSlots);
    CHECK(live.restRefs.size() == wire.restRefs.size());
    for (size_t i = 0; i < wire.restRefs.size() && i < live.restRefs.size();
         ++i) {
        CHECK(int64_t(live.restRefs[i].first) ==
              int64_t(wire.restRefs[i].first));
        CHECK(int64_t(live.restRefs[i].second) ==
              int64_t(wire.restRefs[i].second));
    }
    CHECK(live.restIsLive.size() == wire.restIsLive.size());
    for (size_t i = 0; i < wire.restIsLive.size() && i < live.restIsLive.size();
         ++i) {
        CHECK(bool(live.restIsLive[i]) == (wire.restIsLive[i] != 0));
    }
    _BinaryCheckEqual(live.restReads, wire.restReads);
    CHECK(live.hasLiveRest == wire.hasLiveRest);
    CHECK(live.jointRests.size() == wire.jointRests.size());
    for (size_t i = 0; i < wire.jointRests.size() && i < live.jointRests.size();
         ++i) {
        _BinaryCompareLandmarkSet(live.jointRests[i], wire.jointRests[i]);
    }
    CHECK(live.restsVary == wire.restsVary);
    _BinaryCheckEqual(live.restOverrides, wire.restOverrides);
    CHECK(live.degenerate == wire.degenerate);
    _BinaryCheckEqual(live.controls, wire.controls);
    CHECK(live.parentRelative == wire.parentRelative);
    CHECK(int64_t(live.start) == int64_t(wire.start));
    CHECK(live.startRead == wire.startRead);
    CHECK(int64_t(live.root) == int64_t(wire.root));
    CHECK(int64_t(live.mid) == int64_t(wire.mid));
    CHECK(int64_t(live.end) == int64_t(wire.end));
    CHECK(int64_t(live.pole) == int64_t(wire.pole));
    CHECK(wire.ikRests.size() == 3);
    for (size_t k = 0; k < 3 && k < wire.ikRests.size(); ++k) {
        _BinaryCompareLandmarkSet(live.ikRests[k], wire.ikRests[k]);
    }
    _BinaryCompareInput(live.bend, wire.bend, file);
    _BinaryCompareInput(live.upperOffset, wire.upperOffset, file);
    _BinaryCompareInput(live.lowerOffset, wire.lowerOffset, file);
    _BinaryCompareInput(live.stretch, wire.stretch, file);
    _BinaryCompareInput(live.softness, wire.softness, file);
    _BinaryCompareInput(live.ikSpace, wire.ikSpace, file);
    CHECK(int64_t(live.spaceSlot) == int64_t(wire.spaceSlot));
    CHECK(wire.spaceRead == uint32_t(std::max(live.spaceRead, 0)));
    CHECK(int64_t(live.inA) == int64_t(wire.inA));
    CHECK(int64_t(live.inB) == int64_t(wire.inB));
    CHECK(live.solveDescriptorKey == wire.solveDescriptorKey);
    CHECK(live.relationshipRequirements.size() ==
          wire.relationshipRequirements.size());
    for (size_t i = 0; i < live.relationshipRequirements.size() &&
                       i < wire.relationshipRequirements.size();
         ++i) {
        CHECK(live.relationshipRequirements[i].first ==
              wire.relationshipRequirements[i].port);
        CHECK(int64_t(live.relationshipRequirements[i].second) ==
              int64_t(wire.relationshipRequirements[i].solver));
    }
    _BinaryCompareInput(live.blendWeight, wire.blendWeight, file);
    CHECK(uint8_t(live.scaleMode) == wire.scaleMode);
    CHECK(live.blendRotationRejected == wire.blendRotationRejected);
    CHECK(_BinaryEq(live.splineParams.preserveVolume,
                    wire.splineParams.preserveVolume));
    CHECK(_BinaryEq(live.splineParams.midFollowWeight,
                    wire.splineParams.midFollowWeight));
    CHECK(_BinaryEq(live.splineParams.roll, wire.splineParams.roll));
    CHECK(_BinaryEq(live.splineParams.twist, wire.splineParams.twist));
    CHECK(_BinaryEq(live.splineParams.minLengthRatio,
                    wire.splineParams.minLengthRatio));
    CHECK(live.splineParams.aimRootTangent == wire.splineParams.aimRootTangent);
    CHECK(live.splineJointRests.size() == wire.splineJointRests.size());
    for (size_t i = 0;
         i < wire.splineJointRests.size() && i < live.splineJointRests.size();
         ++i) {
        _BinaryCompareLandmarkSet(live.splineJointRests[i],
                                  wire.splineJointRests[i]);
    }
    CHECK(uint64_t(live.splineCount) == wire.splineCount);
    _BinaryCompareInput(live.preserveVolume, wire.preserveVolume, file);
    _BinaryCompareInput(live.midFollowWeight, wire.midFollowWeight, file);
    _BinaryCompareInput(live.roll, wire.roll, file);
    _BinaryCompareInput(live.twist, wire.twist, file);
    _BinaryCompareInput(live.minLengthRatio, wire.minLengthRatio, file);
    CHECK(live.splineParamsVary == wire.splineParamsVary);
    _BinaryCompareInput(live.twistTurns, wire.twistTurns, file);
    CHECK(live.ribbonPointsPath.GetString() ==
          _BinaryText(file, wire.ribbonPointsPath));
    // Static at the bake time: a varying driver's points as the run read
    // them, else the compiled rig constant.
    CHECK(_BinarySamePoints(live.ribbonPointsVarying
                                ? live.ribbonPoints
                                : live.ribbonConstantPoints,
                            wire.ribbonConstantPoints));
    _BinaryCompareInput(live.ribbonSampleCount, wire.ribbonSampleCount, file);
    CHECK(live.outputs.size() == wire.outputs.size());
    for (size_t i = 0; i < wire.outputs.size() && i < live.outputs.size();
         ++i) {
        CHECK(int64_t(live.outputs[i].first) == int64_t(wire.outputs[i].first));
        CHECK(int64_t(live.outputs[i].second) ==
              int64_t(wire.outputs[i].second));
    }
    _BinaryCheckEqual(live.outPosition, wire.outPosition);
    _BinaryCheckEqual(live.controlReads, wire.controlReads);
    CHECK(live.rootRead == wire.rootRead);
    CHECK(live.midRead == wire.midRead);
    CHECK(live.endRead == wire.endRead);
    CHECK(live.poleRead == wire.poleRead);
}

void
_BinaryCompareConstraint(
    const rigExec::RigExecBakedProgramImpl::Constraint &live,
    const rigExec::fb::RigExecWireConstraint &wire, const _BinaryFile &file)
{
    CHECK(live.path.GetString() == _BinaryText(file, wire.path));
    CHECK(live.type.GetString() == _BinaryText(file, wire.type));
    CHECK(live.weightObject.GetString() ==
          _BinaryText(file, wire.weightObject));
    // The envelope arm: a weight object and no points target, naming the
    // entry of that object.
    const bool envelope =
        !live.weightObject.IsEmpty() && live.pointsTarget.IsEmpty();
    CHECK(envelope == (wire.weightObjectIndex >= 0));
    if (wire.weightObjectIndex >= 0 && file.geometry &&
        size_t(wire.weightObjectIndex) < file.geometry->weightObjects.size()) {
        CHECK(_BinaryText(
                  file,
                  file.geometry->weightObjects[size_t(wire.weightObjectIndex)]
                      .path) == live.weightObject.GetString());
    }
    CHECK(int64_t(live.target) == int64_t(wire.target));
    _BinaryCheckEqual(live.targetSlots, wire.targetSlots);
    _BinaryCheckEqual(live.sources, wire.sources);
    _BinaryCheckEqual(live.sourceNatives, wire.sourceNatives);
    CHECK(live.sourcePaths.size() == wire.sourcePaths.size());
    for (size_t i = 0;
         i < wire.sourcePaths.size() && i < live.sourcePaths.size(); ++i) {
        CHECK(live.sourcePaths[i].GetString() ==
              _BinaryText(file, wire.sourcePaths[i]));
    }
    CHECK(int64_t(live.arrays) == int64_t(wire.arrays));
    _BinaryCompareInput(live.enabled, wire.enabled, file);
    _BinaryCompareInput(live.defaultWeight, wire.defaultWeight, file);
    _BinaryCompareInput(live.offset, wire.offset, file);
    _BinaryCompareInput(live.affectX, wire.affectX, file);
    _BinaryCompareInput(live.affectY, wire.affectY, file);
    _BinaryCompareInput(live.affectZ, wire.affectZ, file);
    _BinaryCompareInput(live.tX, wire.tX, file);
    _BinaryCompareInput(live.tY, wire.tY, file);
    _BinaryCompareInput(live.tZ, wire.tZ, file);
    _BinaryCompareInput(live.rX, wire.rX, file);
    _BinaryCompareInput(live.rY, wire.rY, file);
    _BinaryCompareInput(live.rZ, wire.rZ, file);
    _BinaryCompareInput(live.sX, wire.sX, file);
    _BinaryCompareInput(live.sY, wire.sY, file);
    _BinaryCompareInput(live.sZ, wire.sZ, file);
    CHECK(uint8_t(live.order) == wire.order);
    _BinaryCompareInput(live.aimVector, wire.aimVector, file);
    _BinaryCompareInput(live.upVector, wire.upVector, file);
    _BinaryCompareInput(live.rotationOffset, wire.rotationOffset, file);
    _BinaryCompareInput(live.worldUpVector, wire.worldUpVector, file);
    CHECK(live.preserveInputUp == wire.preserveInputUp);
    CHECK(live.worldUpType.GetString() == _BinaryText(file, wire.worldUpType));
    _BinaryCheckVec(live.sceneUp, wire.sceneUp);
    CHECK(live.pointsTarget.GetString() ==
          _BinaryText(file, wire.pointsTarget));
    CHECK(live.deltaBasePath.GetString() ==
          _BinaryText(file, wire.deltaBasePath));
    CHECK(int64_t(live.deltaBase) == int64_t(wire.deltaBase));
    CHECK(int64_t(live.worldUpObject) == int64_t(wire.worldUpObject));
    CHECK(int64_t(live.worldUpNative) == int64_t(wire.worldUpNative));
    CHECK(live.worldUpPath.GetString() == _BinaryText(file, wire.worldUpPath));
    CHECK(live.worldUpObjectNamed == wire.worldUpObjectNamed);
    CHECK(int64_t(live.spaceSlot) == int64_t(wire.spaceSlot));
    using Flags = rigExec::fb::ConstraintFlags;
    CHECK(live.blendShear == ((wire.flags & uint8_t(Flags::BlendShear)) != 0));
    CHECK(live.worldUpRotationOnly ==
          ((wire.flags & uint8_t(Flags::WorldUpRotationOnly)) != 0));
    CHECK(live.radialBlend ==
          ((wire.flags & uint8_t(Flags::RadialBlend)) != 0));
    CHECK(live.singleChainIk == wire.singleChainIk);
    CHECK(uint8_t(live.ikMode) == wire.ikMode);
    CHECK(live.poleModeObject == wire.poleModeObject);
    CHECK(live.useAnimatedTs == wire.useAnimatedTs);
    _BinaryCompareFlags(live.ikRestLive, wire.ikRestLive);
    CHECK(int64_t(live.effector) == int64_t(wire.effector));
    CHECK(int64_t(live.effectorNative) == int64_t(wire.effectorNative));
    CHECK(live.effectorPath.GetString() ==
          _BinaryText(file, wire.effectorPath));
    _BinaryCheckEqual(live.poleObjects, wire.poleObjects);
    _BinaryCheckEqual(live.poleObjectNatives, wire.poleObjectNatives);
    _BinaryCompareInput(live.poleVector, wire.poleVector, file);
    _BinaryCompareInput(live.twistDegrees, wire.twistDegrees, file);
    CHECK(live.harmonics == wire.harmonics);
    CHECK(int64_t(live.window) == int64_t(wire.window));
    if (live.harmonics) {
        CHECK(wire.harmonicsScalars.size() == live.harmonicsScalars.size());
        for (size_t k = 0; k < live.harmonicsScalars.size() &&
                           k < wire.harmonicsScalars.size();
             ++k) {
            const auto &scalar = live.harmonicsScalars[k];
            if (scalar.isFloat) {
                _BinaryCompareInput(scalar.narrow, wire.harmonicsScalars[k],
                                    file);
            } else {
                _BinaryCompareInput(scalar.wide, wire.harmonicsScalars[k],
                                    file);
            }
        }
        CHECK(wire.harmonicsConstants ==
              std::vector<float>({float(live.harmonicsSettings.waves),
                                  float(live.harmonicsSettings.waveLength),
                                  float(live.harmonicsSettings.frequency)}));
        CHECK(live.harmonicsSettings.ignoreFirstFrame ==
              wire.harmonicsIgnoreFirstFrame);
        CHECK(live.harmonicsMatchVelocity == wire.harmonicsMatchVelocity);
    }
    CHECK(live.ikFkMatch == wire.ikFkMatch);
    if (live.ikFkMatch) {
        CHECK(wire.matchScalars.size() == live.matchScalars.size());
        for (size_t k = 0;
             k < live.matchScalars.size() && k < wire.matchScalars.size();
             ++k) {
            const auto &scalar = live.matchScalars[k];
            if (scalar.isFloat) {
                _BinaryCompareInput(scalar.narrow, wire.matchScalars[k], file);
            } else {
                _BinaryCompareInput(scalar.wide, wire.matchScalars[k], file);
            }
        }
        CHECK(wire.matchConstants ==
              std::vector<float>({float(live.matchIkValue),
                                  float(live.matchScaleCalibration),
                                  float(live.matchUpperOffset),
                                  float(live.matchLowerOffset)}));
        CHECK(live.matchStretchLimb == wire.matchStretchLimb);
        CHECK(int64_t(live.matchPoleSwitch) == int64_t(wire.matchPoleSwitch));
        _BinaryCompareFlags(live.matchPoleSourceRides,
                            wire.matchPoleSourceRides);
        CHECK(live.matchPoleParentRides == wire.matchPoleParentRides);
    }
}

void
_BinaryCompareAncestorRead(
    const rigExec::RigExecBakedCommit::AncestorRead &live,
    const rigExec::RigExecWireAncestorRead &wire)
{
    CHECK(int64_t(live.slot) == int64_t(wire.slot));
    CHECK(live.fin == wire.fin);
    CHECK(live.base == wire.base);
}

void
_BinaryCompareAncestorLists(
    const std::vector<std::vector<rigExec::RigExecBakedCommit::AncestorRead>>
        &live,
    const std::vector<rigExec::fb::RigExecWireAncestorReadList> &wire)
{
    CHECK(live.size() == wire.size());
    for (size_t i = 0; i < live.size() && i < wire.size(); ++i) {
        CHECK(live[i].size() == wire[i].v.size());
        for (size_t k = 0; k < live[i].size() && k < wire[i].v.size(); ++k) {
            _BinaryCompareAncestorRead(live[i][k], wire[i].v[k]);
        }
    }
}

void
_BinaryCompareCommit(const rigExec::RigExecBakedCommit &live,
                     const rigExec::fb::RigExecWireCommit &wire,
                     const _BinaryFile &file)
{
    CHECK(live.moverPath.GetString() == _BinaryText(file, wire.moverPath));
    CHECK(live.solverOutput == wire.solverOutput);
    _BinaryCheckEqual(live.slots, wire.slots);
    CHECK(live.propagate.size() == wire.propagate.size());
    for (size_t i = 0; i < wire.propagate.size() && i < live.propagate.size();
         ++i) {
        CHECK(int64_t(live.propagate[i].first) ==
              int64_t(wire.propagate[i].first));
        CHECK(int64_t(live.propagate[i].second) ==
              int64_t(wire.propagate[i].second));
    }
    _BinaryCheckEqual(live.closestPos, wire.closestPos);
    CHECK(live.sources.size() == wire.sources.size());
    for (size_t i = 0; i < wire.sources.size() && i < live.sources.size();
         ++i) {
        _BinaryCheckFrame(live.sources[i].frame, wire.sources[i].frame);
        CHECK(_BinaryEq(float(live.sources[i].normalizedWeight),
                        wire.sources[i].normalizedWeight));
        _BinaryCheckVec(live.sources[i].translationOffset,
                        wire.sources[i].translationOffset);
        _BinaryCheckVec(live.sources[i].rotationOffsetDegrees,
                        wire.sources[i].rotationOffsetDegrees);
    }
    _BinaryCheckEqual(live.slotReads, wire.slotReads);
    _BinaryCheckEqual(live.slotWrites, wire.slotWrites);
    _BinaryCheckEqual(live.slotBaseWrites, wire.slotBaseWrites);
    _BinaryCheckEqual(live.descendantReads, wire.descendantReads);
    _BinaryCheckEqual(live.closestReads, wire.closestReads);
    _BinaryCheckEqual(live.descendantWrites, wire.descendantWrites);
    _BinaryCheckEqual(live.descendantBaseWrites, wire.descendantBaseWrites);
    _BinaryCheckEqual(live.slotCarry, wire.slotCarry);
    _BinaryCheckEqual(live.slotBaseCarry, wire.slotBaseCarry);
    _BinaryCheckEqual(live.descendantCarry, wire.descendantCarry);
    _BinaryCheckEqual(live.descendantBaseCarry, wire.descendantBaseCarry);
    _BinaryCheckEqual(live.sourceReads, wire.sourceReads);
    CHECK(live.worldUpRead == wire.worldUpRead);
    CHECK(live.targetRead == wire.targetRead);
    _BinaryCheckEqual(live.targetReads, wire.targetReads);
    CHECK(live.effectorRead == wire.effectorRead);
    CHECK(live.effectorAncestors.size() == wire.effectorAncestors.size());
    for (size_t i = 0;
         i < wire.effectorAncestors.size() && i < live.effectorAncestors.size();
         ++i) {
        _BinaryCompareAncestorRead(live.effectorAncestors[i],
                                   wire.effectorAncestors[i]);
    }
    _BinaryCheckEqual(live.poleReads, wire.poleReads);
    _BinaryCompareAncestorLists(live.poleAncestors, wire.poleAncestors);
    CHECK(live.recordAfter == wire.recordAfter);
    CHECK(live.recordEveryTarget == wire.recordEveryTarget);
    _BinaryCompareAncestorLists(live.sourceAncestors, wire.sourceAncestors);
    CHECK(live.worldUpAncestors.size() == wire.worldUpAncestors.size());
    for (size_t i = 0;
         i < wire.worldUpAncestors.size() && i < live.worldUpAncestors.size();
         ++i) {
        _BinaryCompareAncestorRead(live.worldUpAncestors[i],
                                   wire.worldUpAncestors[i]);
    }
}

/// The switches: slots, sources, filters, space, every read version
/// exactly as Build bound it, the active read and the axis masks.
void
_BinaryCompareSpaceSwitches(
    const rigExec::RigExecBakedProgramImpl &program,
    const std::vector<rigExec::fb::RigExecWireSpaceSwitch> &switches,
    const _BinaryFile &file)
{
    using Version = rigExec::RigExecBakedProgramImpl::SpaceSwitch::FrameVersion;
    const auto same = [](const Version &live,
                         const rigExec::fb::RigExecWireFrameVersion *wire) {
        CHECK(wire);
        if (wire) {
            CHECK(int64_t(live.anchor) == int64_t(wire->anchor));
            _BinaryCheckEqual(live.recompose, wire->recompose);
        }
    };
    CHECK(switches.size() == program.spaceSwitches.size());
    for (size_t i = 0; i < switches.size() && i < program.spaceSwitches.size();
         ++i) {
        const rigExec::RigExecBakedProgramImpl::SpaceSwitch &live =
            program.spaceSwitches[i];
        const rigExec::fb::RigExecWireSpaceSwitch &wire = switches[i];
        CHECK(int64_t(live.slot) == int64_t(wire.slot));
        _BinaryCheckEqual(live.sourceSlots, wire.sourceSlots);
        CHECK(live.filters.size() == wire.filters.size());
        for (size_t k = 0; k < live.filters.size() && k < wire.filters.size();
             ++k) {
            CHECK(uint8_t(live.filters[k]) == wire.filters[k]);
        }
        _BinaryCheckVec(live.twistAxis, wire.twistAxis);
        CHECK(int64_t(live.spaceSlot) == int64_t(wire.spaceSlot));
        same(live.parentRead, wire.parentRead.get());
        same(live.spaceRead, wire.spaceRead.get());
        CHECK(live.sourceReads.size() == wire.sourceReads.size());
        for (size_t k = 0;
             k < live.sourceReads.size() && k < wire.sourceReads.size(); ++k) {
            same(live.sourceReads[k], &wire.sourceReads[k]);
        }
        CHECK(live.tokenIndex == wire.tokenIndex);
        CHECK(live.labels.size() == wire.labels.size());
        for (size_t k = 0; k < live.labels.size() && k < wire.labels.size();
             ++k)
            CHECK(live.labels[k].GetString() == wire.labels[k]);
        if (live.tokenIndex)
            _BinaryCompareInput(live.activeTokenInput, wire.active, file);
        else
            _BinaryCompareInput(live.activeInput, wire.active, file);
        for (size_t axis = 0; axis < 3; ++axis) {
            CHECK(live.affectTranslation[axis] == wire.affectTranslation[axis]);
            CHECK(live.affectRotation[axis] == wire.affectRotation[axis]);
            CHECK(live.affectScale[axis] == wire.affectScale[axis]);
        }
    }
}

/// The frame records, in the program's order, field by field; the writer
/// by its path's text.
void
_BinaryCompareFrameRecords(const rigExec::RigExecBakedProgramImpl &program,
                           const rigExec::fb::RigExecWireDomainPose &pose,
                           const _BinaryFile &file)
{
    CHECK(program.frameRecords.size() == pose.frameRecords.size());
    for (size_t i = 0;
         i < pose.frameRecords.size() && i < program.frameRecords.size(); ++i) {
        const rigExec::RigExecBakedFrameRecord &live = program.frameRecords[i];
        const rigExec::fb::FrameRecord &wire = pose.frameRecords[i];
        CHECK(int64_t(live.slot) == int64_t(wire.slot()));
        CHECK(int64_t(live.commit) == int64_t(wire.commit()));
        CHECK(int64_t(live.target) == int64_t(wire.target()));
        CHECK(int64_t(live.position) == int64_t(wire.position()));
        CHECK(live.version == wire.version());
        CHECK(live.mover.GetString() == _BinaryText(file, wire.moverLabel()));
    }
    if (_binaryStats) {
        _binaryStats->frameRecords += pose.frameRecords.size();
    }
}

void
_BinaryCompareDomainPose(const rigExec::RigExecBakedProgramImpl &program,
                         const rigExec::fb::RigExecWireDomainPose &pose,
                         const _BinaryFile &file)
{
    CHECK(program.ladders.size() == pose.ladders.size());
    for (size_t i = 0; i < pose.ladders.size() && i < program.ladders.size();
         ++i) {
        const auto &live = program.ladders[i];
        const rigExec::fb::RigExecWireLadder &wire = pose.ladders[i];
        _BinaryCompareInput(live.restSpace, wire.restSpace, file);
        _BinaryCompareInput(live.defaultSpace, wire.defaultSpace, file);
        _BinaryCompareInput(live.posedSpace, wire.posedSpace, file);
        _BinaryCompareInput(live.parentSpace, wire.parentSpace, file);
        _BinaryCompareInput(live.parentDefaultSpace, wire.parentDefaultSpace,
                            file);
        _BinaryCompareInput(live.avarDefaultSpace, wire.avarDefaultSpace, file);
        _BinaryCompareInput(live.posedDefaultSpace, wire.posedDefaultSpace,
                            file);
        _BinaryCompareInput(live.rotationSign, wire.rotationSign, file);
        CHECK(live.posedSpaceConnected == wire.posedSpaceConnected);
        CHECK(live.defaultSpaceConnected == wire.defaultSpaceConnected);
        CHECK(live.parentSpaceConnected == wire.parentSpaceConnected);
        CHECK(live.parentDefaultSpaceConnected ==
              wire.parentDefaultSpaceConnected);
        CHECK(live.avarDefaultSpaceConnected == wire.avarDefaultSpaceConnected);
        CHECK(live.posedDefaultSpaceConnected ==
              wire.posedDefaultSpaceConnected);
        CHECK(live.spaceValues.size() == wire.spaceValues.size());
        for (size_t k = 0;
             k < live.spaceValues.size() && k < wire.spaceValues.size(); ++k)
            CHECK(live.spaceValues[k] == wire.spaceValues[k]);
        CHECK(wire.restAvars.size() == 6 && wire.defaultAvars.size() == 6);
        for (size_t a = 0;
             a < 6 && a < wire.restAvars.size() && a < wire.defaultAvars.size();
             ++a) {
            _BinaryCompareInput(live.restAvars[a], wire.restAvars[a], file);
            _BinaryCompareInput(live.defaultAvars[a], wire.defaultAvars[a],
                                file);
        }
        _BinaryCompareInput(live.rotationOrder, wire.rotationOrder, file);
    }
    CHECK(program.ladderVarying == pose.ladderVarying);
    CHECK(program.providerFrameInputs.size() ==
          pose.providerFrameInputs.size());
    for (size_t i = 0; i < program.providerFrameInputs.size() &&
                       i < pose.providerFrameInputs.size();
         ++i) {
        const auto &live = program.providerFrameInputs[i];
        const auto &wire = pose.providerFrameInputs[i];
        CHECK(live.value == wire.value && live.slot == wire.slot &&
              live.base == wire.base && live.version == wire.version);
        CHECK(live.reader.GetString() == _BinaryText(file, wire.reader));
    }
    CHECK(program.providerRefreshes.size() == pose.providerRefreshes.size());
    for (size_t i = 0; i < program.providerRefreshes.size() &&
                       i < pose.providerRefreshes.size();
         ++i) {
        const auto &live = program.providerRefreshes[i];
        const auto &wire = pose.providerRefreshes[i];
        CHECK(live.key == wire.key &&
              live.reader.GetString() == _BinaryText(file, wire.reader));
        CHECK(live.slot == wire.slot && live.checkpoint == wire.checkpoint);
        CHECK(live.baseValue == wire.baseValue &&
              live.currentValue == wire.currentValue);
        CHECK(live.baseRead == wire.baseRead && live.finRead == wire.finRead &&
              live.baseWrite == wire.baseWrite &&
              live.finWrite == wire.finWrite);
        CHECK(live.carries.size() == wire.carries.size());
        for (size_t k = 0; k < live.carries.size() && k < wire.carries.size();
             ++k) {
            const auto &a = live.carries[k];
            const auto &b = wire.carries[k];
            CHECK(a.slot == b.slot && a.baseRead == b.baseRead &&
                  a.finRead == b.finRead && a.baseWrite == b.baseWrite &&
                  a.finWrite == b.finWrite);
            _BinaryCheckEqual(a.blockingSlots, b.blockingSlots);
        }
        CHECK(live.priorConstraints.size() == wire.priorConstraints.size());
        for (size_t k = 0; k < live.priorConstraints.size() &&
                           k < wire.priorConstraints.size();
             ++k)
            CHECK(live.priorConstraints[k].first ==
                      wire.priorConstraints[k].first &&
                  live.priorConstraints[k].second ==
                      wire.priorConstraints[k].second);
    }
    _BinaryCheckEqual(program.ladderOverrides, pose.ladderOverrides);
    _BinaryCompareFlags(program.restChainVaries, pose.restChainVaries);
    CHECK(program.poseInterpolators.size() == pose.poseInterpolators.size());
    for (size_t i = 0; i < pose.poseInterpolators.size() &&
                       i < program.poseInterpolators.size();
         ++i) {
        const auto &live = program.poseInterpolators[i];
        const rigExec::fb::RigExecWirePoseInterpolator &wire =
            pose.poseInterpolators[i];
        CHECK(live.path.GetString() == _BinaryText(file, wire.path));
        CHECK(int64_t(live.driverSlot) == int64_t(wire.driverSlot));
        CHECK(int64_t(live.parentSlot) == int64_t(wire.parentSlot));
        CHECK(live.allowNegativeWeights == wire.allowNegativeWeights);
        _BinaryCompareInput(live.enabled, wire.enabled, file);
        CHECK(int64_t(live.weightBegin) == int64_t(wire.weightBegin));
        CHECK(int64_t(live.weightEnd) == int64_t(wire.weightEnd));
        _BinaryCheckEqual(live.poseSlots, wire.poseSlots);
        _BinaryCheckEqual(live.disabledSlots, wire.disabledSlots);
        CHECK(live.enableTranslation == wire.enableTranslation);
        CHECK(live.valueInputs.size() == wire.valueInputs.size());
        for (size_t k = 0;
             k < live.valueInputs.size() && k < wire.valueInputs.size(); ++k) {
            // A float property is bound, and stored, as a float.
            if (k < live.valueIsFloat.size() && live.valueIsFloat[k]) {
                _BinaryCompareInput(live.floatValueInputs[k],
                                    wire.valueInputs[k], file);
            } else {
                _BinaryCompareInput(live.valueInputs[k], wire.valueInputs[k],
                                    file);
            }
        }
        _BinaryCompareRigLogic(live, wire, file);
    }
    CHECK(program.poseWeightPaths.size() == pose.poseWeightPaths.size());
    for (size_t i = 0;
         i < pose.poseWeightPaths.size() && i < program.poseWeightPaths.size();
         ++i) {
        CHECK(program.poseWeightPaths[i].GetString() ==
              _BinaryText(file, pose.poseWeightPaths[i]));
    }
    CHECK(program.solvers.size() == pose.solvers.size());
    for (size_t i = 0; i < pose.solvers.size() && i < program.solvers.size();
         ++i) {
        _BinaryCompareSolver(program.solvers[i], pose.solvers[i], file);
    }
    _BinaryCheckEqual(program.guideSolvers, pose.guideSolvers);
    CHECK(program.constraints.size() == pose.constraints.size());
    for (size_t i = 0;
         i < pose.constraints.size() && i < program.constraints.size(); ++i) {
        _BinaryCompareConstraint(program.constraints[i], pose.constraints[i],
                                 file);
    }
    // The constraint arrays: their shape, and the values and lines the
    // run's prologue read at the bake time.
    CHECK(program.constraintArrays.size() == pose.constraintArrays.size());
    for (size_t i = 0; i < pose.constraintArrays.size() &&
                       i < program.constraintArrays.size();
         ++i) {
        const auto &live = program.constraintArrays[i];
        const rigExec::fb::RigExecWireConstraintArrays &wire =
            pose.constraintArrays[i];
        CHECK((live.prim ? live.prim.GetPath().GetString() : std::string()) ==
              _BinaryText(file, wire.prim));
        CHECK(uint64_t(live.sourceCount) == wire.sourceCount);
        CHECK(live.parentOffsets == wire.parentOffsets);
        CHECK(live.readPole == wire.readPole);
        CHECK(uint64_t(live.poleCount) == wire.poleCount);
        _BinaryCheckEqual(live.weights, wire.weights);
        CHECK(live.translationOffsets.size() == wire.translationOffsets.size());
        for (size_t k = 0; k < live.translationOffsets.size() &&
                           k < wire.translationOffsets.size();
             ++k) {
            _BinaryCheckVec(live.translationOffsets[k],
                            wire.translationOffsets[k]);
        }
        CHECK(live.rotationOffsets.size() == wire.rotationOffsets.size());
        for (size_t k = 0;
             k < live.rotationOffsets.size() && k < wire.rotationOffsets.size();
             ++k) {
            _BinaryCheckVec(live.rotationOffsets[k], wire.rotationOffsets[k]);
        }
        CHECK(live.ok == wire.ok);
        _BinaryCheckEqual(live.poleWeights, wire.poleWeights);
        CHECK(live.poleOk == wire.poleOk);
        CHECK(live.diagnostics == wire.diagnostics);
        CHECK(live.poleDiagnostics == wire.poleDiagnostics);
        CHECK(wire.rawSlots.size() == 4);
        const char *names[] = {
            "inputs:sourceWeights", "inputs:translationOffsets",
            "inputs:rotationOffsets", "inputs:poleVectorWeights"};
        for (size_t k = 0; k < 4 && k < wire.rawSlots.size(); ++k) {
            const auto a = live.prim ? live.prim.GetAttribute(TfToken(names[k]))
                                     : UsdAttribute();
            CHECK((wire.rawSlots[k] >= 0) == bool(a));
            if (wire.rawSlots[k] >= 0 && a)
                CHECK(_BinarySlotName(file, uint32_t(wire.rawSlots[k])) ==
                      a.GetPath().GetString());
        }
    }
    // The native sources, and the frame the run's prologue read for each.
    CHECK(program.nativeSources.size() == pose.nativeSources.size());
    for (size_t i = 0;
         i < pose.nativeSources.size() && i < program.nativeSources.size();
         ++i) {
        CHECK(program.nativeSources[i].path.GetString() ==
              _BinaryText(file, pose.nativeSources[i].path));
        _BinaryCheckEqual(program.nativeSources[i].ancestorSlots,
                          pose.nativeSources[i].ancestorSlots);
    }
    CHECK(program.walkSteps.size() == pose.walkSteps.size());
    for (size_t i = 0;
         i < pose.walkSteps.size() && i < program.walkSteps.size(); ++i) {
        const auto &live = program.walkSteps[i];
        const rigExec::fb::RigExecWireWalkStep &wire = pose.walkSteps[i];
        CHECK(live.solverBatch == wire.solverBatch);
        CHECK(uint64_t(live.level) == wire.level);
        CHECK(int64_t(live.index) == int64_t(wire.index));
        _BinaryCheckEqual(live.batchSolvers, wire.batchSolvers);
        CHECK(live.propagate.size() == wire.propagate.size());
        for (size_t k = 0;
             k < wire.propagate.size() && k < live.propagate.size(); ++k) {
            CHECK(int64_t(live.propagate[k].first) ==
                  int64_t(wire.propagate[k].first));
            CHECK(int64_t(live.propagate[k].second) ==
                  int64_t(wire.propagate[k].second));
        }
    }
    CHECK(program.composeGroups.size() == pose.composeGroups.size());
    for (size_t i = 0;
         i < pose.composeGroups.size() && i < program.composeGroups.size();
         ++i) {
        CHECK(int64_t(program.composeGroups[i].begin) ==
              int64_t(pose.composeGroups[i].begin));
        CHECK(int64_t(program.composeGroups[i].end) ==
              int64_t(pose.composeGroups[i].end));
        _BinaryCheckEqual(program.composeGroups[i].parentSlots,
                          pose.composeGroups[i].parentSlots);
    }
    CHECK(program.commits.size() == pose.commits.size());
    for (size_t i = 0; i < pose.commits.size() && i < program.commits.size();
         ++i) {
        _BinaryCompareCommit(program.commits[i], pose.commits[i], file);
    }
    if (program.jointSolverBinding) {
        CHECK(program.jointSolverBinding->size() ==
              pose.jointBindingJoints.size());
        CHECK(
            pose.jointBindingSolvers.size() == pose.jointBindingJoints.size() &&
            pose.jointBindingElements.size() == pose.jointBindingJoints.size());
        size_t i = 0;
        for (const auto &entry : *program.jointSolverBinding) {
            if (i >= pose.jointBindingJoints.size() ||
                i >= pose.jointBindingSolvers.size() ||
                i >= pose.jointBindingElements.size()) {
                break;
            }
            CHECK(entry.first.GetString() ==
                  _BinaryText(file, pose.jointBindingJoints[i]));
            const auto &solvers = pose.jointBindingSolvers[i].v;
            const auto &elements = pose.jointBindingElements[i].v;
            CHECK(entry.second.size() == solvers.size());
            CHECK(entry.second.size() == elements.size());
            for (size_t k = 0; k < entry.second.size() && k < solvers.size() &&
                               k < elements.size();
                 ++k) {
                CHECK(entry.second[k].first.GetString() ==
                      _BinaryText(file, solvers[k]));
                CHECK(int64_t(entry.second[k].second) == int64_t(elements[k]));
            }
            ++i;
        }
    } else {
        CHECK(pose.jointBindingJoints.empty());
    }
    CHECK(program.hasPropertyChains == pose.hasPropertyChains);
    CHECK(program.publishWeightFields == pose.publishWeightFields);
    _BinaryCompareSpaceSwitches(program, pose.spaceSwitches, file);
    // The varying avar bindings, then the constant ones.
    CHECK(pose.avarBindings.size() ==
          program.avarBindings.size() + program.avarConstantBindings.size());
    size_t at = 0;
    for (const auto *bindings :
         {&program.avarBindings, &program.avarConstantBindings}) {
        for (const auto &binding : *bindings) {
            if (at >= pose.avarBindings.size()) {
                break;
            }
            CHECK(uint64_t(binding.slot) == pose.avarBindings[at].flat);
            _BinaryCompareInput(binding.input, pose.avarBindings[at].read,
                                file);
            ++at;
        }
    }
    for (size_t k = 0; k < program.xformSlots.size(); ++k) {
        RrPointFrame seed;
        RrMat4r matrix;
        CHECK(RigExecBakedXformSeed(program, k, &seed, &matrix));
        const std::string path =
            program.paths[size_t(program.xformSlots[k])].GetString();
        bool found = false;
        for (const auto &transform : file.transformInputs) {
            if (_BinaryText(file, transform->prim) != path)
                continue;
            found = true;
            _BinaryCheckMatrix(matrix, *transform->value);
        }
        CHECK(found);
    }
    CHECK(pose.overrideCount == program.overridden.size());
    _BinaryCompareFrameRecords(program, pose, file);
}

// -- The geometry tables ---------------------------------------------------

void
_BinaryComparePhase(const rigExec::RigExecReadPhase &live,
                    const rigExec::RigExecWireReadPhase &wire,
                    const _BinaryFile &file)
{
    CHECK(uint8_t(live.kind) == wire.kind);
    CHECK(live.prim.GetString() == _BinaryText(file, wire.prim));
}

/// A point binding against the program's: the input by text, the phase,
/// the candidates in order and both flags. The program's id stays behind.
void
_BinaryComparePointsBinding(const rigExec::RigExecBakedPointsBinding &live,
                            const rigExec::RigExecWirePointsBinding &wire,
                            const _BinaryFile &file)
{
    CHECK(live.input.GetString() == _BinaryText(file, wire.inputPath));
    _BinaryComparePhase(live.phase, wire.phase, file);
    CHECK(live.candidates.size() == wire.candidates.size());
    for (size_t k = 0; k < live.candidates.size() && k < wire.candidates.size();
         ++k) {
        CHECK(int64_t(live.candidates[k].chain) ==
              int64_t(wire.candidates[k].chain()));
        CHECK(int64_t(live.candidates[k].version) ==
              int64_t(wire.candidates[k].version()));
    }
    CHECK(live.finalRead == wire.finalRead);
    CHECK(live.diagnoseMiss == wire.diagnoseMiss);
}

void
_BinaryCompareBinding(const rigExec::RigExecRevisionBinding &live,
                      const rigExec::fb::RigExecWireRevisionBinding *bound,
                      const _BinaryFile &file)
{
    CHECK(bound);
    if (!bound) {
        return;
    }
    const rigExec::fb::RigExecWireRevisionBinding &wire = *bound;
    const auto path = [&](const SdfPath &p, uint32_t id) {
        CHECK(p.GetString() == _BinaryText(file, id));
    };
    path(live.moverPath, wire.moverPath);
    path(live.target, wire.target);
    path(live.transform, wire.transform);
    path(live.transformSpace, wire.transformSpace);
    CHECK(live.influences.size() == wire.influences.size());
    for (size_t i = 0; i < wire.influences.size() && i < live.influences.size();
         ++i) {
        path(live.influences[i], wire.influences[i]);
    }
    path(live.weightObject, wire.weightObject);
    path(live.base, wire.base);
    path(live.topologyCounts, wire.topologyCounts);
    path(live.topologyIndices, wire.topologyIndices);
    path(live.cagePoints, wire.cagePoints);
    path(live.surfacePoints, wire.surfacePoints);
    path(live.bindCoords, wire.bindCoords);
    path(live.driverCurvePoints, wire.driverCurvePoints);
    path(live.driverCurveOrder, wire.driverCurveOrder);
    path(live.driverCurveKnots, wire.driverCurveKnots);
    CHECK(int64_t(live.driverTransformCount) ==
          int64_t(wire.driverTransformCount));
    CHECK(int64_t(live.driverSpaceCount) == int64_t(wire.driverSpaceCount));
    CHECK(int64_t(live.driverBaseTransformCount) ==
          int64_t(wire.driverBaseTransformCount));
    path(live.driverFrames, wire.driverFrames);
    path(live.widths, wire.widths);
    CHECK(live.blendInputs.size() == wire.blendInputs.size());
    for (size_t i = 0;
         i < wire.blendInputs.size() && i < live.blendInputs.size(); ++i) {
        path(live.blendInputs[i], wire.blendInputs[i]);
    }
    CHECK(live.blendSamples.size() == wire.blendSampleInputs.size());
    CHECK(live.blendSamples.size() == wire.blendSamples.size());
    size_t row = 0;
    for (const auto &entry : live.blendSamples) {
        if (row >= wire.blendSampleInputs.size() ||
            row >= wire.blendSamples.size()) {
            break;
        }
        path(entry.first, wire.blendSampleInputs[row]);
        const auto &samples = wire.blendSamples[row].v;
        CHECK(entry.second.size() == samples.size());
        for (size_t s = 0; s < samples.size() && s < entry.second.size(); ++s) {
            path(entry.second[s].sample, samples[s].sample);
            path(entry.second[s].points, samples[s].points);
            _BinaryComparePhase(entry.second[s].phase, samples[s].phase, file);
            path(entry.second[s].blendShape, samples[s].blendShape);
        }
        ++row;
    }
    CHECK(live.phases.size() == wire.phaseInputs.size());
    CHECK(live.phases.size() == wire.phases.size());
    row = 0;
    for (const auto &entry : live.phases) {
        if (row >= wire.phaseInputs.size() || row >= wire.phases.size()) {
            break;
        }
        path(entry.first, wire.phaseInputs[row]);
        _BinaryComparePhase(entry.second, wire.phases[row], file);
        ++row;
    }
    _BinaryComparePhase(live.transformPhase, wire.transformPhase, file);
}

void
_BinaryCompareAttribute(const UsdAttribute &live, uint32_t path, bool valid,
                        const _BinaryFile &file)
{
    CHECK(bool(live) == valid);
    CHECK((live ? live.GetPath().GetString() : std::string()) ==
          _BinaryText(file, path));
}

void
_BinaryCompareRevision(
    const rigExec::RigExecBakedProgramImpl &program,
    const rigExec::RigExecBakedProgramImpl::GeomRevision &live,
    const rigExec::fb::RigExecWireRevision &wire, bool derived,
    const _BinaryFile &file)
{
    CHECK(live.moverPath.GetString() == _BinaryText(file, wire.moverPath));
    CHECK(live.target.GetString() == _BinaryText(file, wire.target));
    CHECK((live.moverPrim
               ? live.moverPrim.GetPath().GetString()
               : std::string()) == _BinaryText(file, wire.moverPrim));
    CHECK(uint8_t(live.op) == wire.op);
    _BinaryCompareBinding(live.binding, wire.binding.get(), file);
    CHECK(live.weightField == wire.weightField);
    _BinaryCompareLeafSites(live.leaves, wire.leafSites, file);
    CHECK(wire.layoutLeafSites.empty());
    CHECK(live.blendChannels.size() == wire.blendChannels.size());
    for (size_t i = 0;
         i < wire.blendChannels.size() && i < live.blendChannels.size(); ++i) {
        const auto &channel = live.blendChannels[i];
        const rigExec::fb::RigExecWireBlendChannel &wireChannel =
            wire.blendChannels[i];
        _BinaryCompareAttribute(channel.weight, wireChannel.weight,
                                wireChannel.weightValid, file);
        CHECK(channel.weightPath.GetString() ==
              _BinaryText(file, wireChannel.weightPath));
        CHECK(int64_t(channel.poseWeight) == int64_t(wireChannel.poseWeight));
        _BinaryCompareResolvedFloat(channel.weight, 0.0f,
                                    wireChannel.weightRead.get(), file);
        CHECK(channel.samples.size() == wireChannel.samples.size());
        for (size_t s = 0;
             s < wireChannel.samples.size() && s < channel.samples.size();
             ++s) {
            const auto &sample = channel.samples[s];
            const rigExec::fb::RigExecWireBlendSample &wireSample =
                wireChannel.samples[s];
            if (_binaryStats) {
                ++_binaryStats->samples;
            }
            CHECK(sample.samplePath.GetString() ==
                  _BinaryText(file, wireSample.samplePath));
            _BinaryCompareAttribute(sample.activation, wireSample.activation,
                                    wireSample.activationValid, file);
            _BinaryCompareAttribute(sample.points, wireSample.points,
                                    wireSample.pointsValid, file);
            CHECK(sample.pointsPath.GetString() ==
                  _BinaryText(file, wireSample.pointsPath));
            _BinaryComparePhase(sample.phase, wireSample.phase, file);
            CHECK(sample.blendShape.GetString() ==
                  _BinaryText(file, wireSample.blendShape));
            CHECK(sample.shapeValid == wireSample.shapeValid);
            // The layout the body normalized, including a refused layout.
            CHECK(bool(sample.layout) == wireSample.hasLayout);
            if (sample.layout) {
                CHECK(_BinarySamePoints(sample.layout->offsets,
                                        wireSample.offsets));
                _BinaryCheckEqual(sample.layout->indices, wireSample.indices);
                CHECK(uint64_t(sample.layout->pointCount) ==
                      wireSample.pointCount);
                CHECK(sample.layout->valid == wireSample.layoutValid);
            }
            // The sample's resolved points input at the bake time. With no
            // binding, or one that answered nothing, that is what the run's
            // assembly consumed. A binding that answered made the run
            // consume the version it resolves to, which playback computes
            // from the same binding; the pool holds the input beside it.
            const auto *points =
                _BinaryPoolPoints(file, wireSample.pointsValue);
            const GfVec3f *resolved = nullptr;
            size_t resolvedCount = 0;
            const bool answered =
                sample.pointBinding.id >= 0 &&
                rigExec::RigExecBakedResolvePoints(program, sample.pointBinding,
                                                   &resolved, &resolvedCount);
            if (!answered) {
                CHECK(points && _BinarySamePoints(sample.lastPoints, *points));
            } else {
                CHECK(program.resolvedInputs);
                VtVec3fArray tail;
                if (program.resolvedInputs) {
                    program.resolvedInputs->GetAttribute(
                        sample.points, RigExecTimeCodeOf(file.bakeTime), &tail);
                }
                CHECK(points && _BinarySamePoints(tail, *points));
                // The run consumed exactly what the binding resolves to.
                CHECK(sample.lastPoints.size() == resolvedCount &&
                      (resolvedCount == 0 ||
                       std::memcmp(sample.lastPoints.data(), resolved,
                                   resolvedCount * sizeof(GfVec3f)) == 0));
                if (_binaryStats) {
                    ++_binaryStats->answeredSamples;
                }
            }
            _BinaryCompareResolvedFloat(sample.activation, 1.0f,
                                        wireSample.activationRead.get(), file);
            // A dense sample reads its points through the slots, headed by
            // its points attribute; a sparse one reads none.
            if (wireSample.pointsRead) {
                const _BinaryRead &read = *wireSample.pointsRead;
                CHECK(sample.blendShape.IsEmpty() &&
                      read.tag == rigExec::fb::InputTag::Vec3fArray &&
                      !read.walk.empty() &&
                      _BinarySlotName(file, read.walk[0]) ==
                          sample.pointsPath.GetString());
                if (_binaryStats) {
                    ++_binaryStats->arrayBlendSamples;
                }
            } else {
                CHECK(!sample.blendShape.IsEmpty() ||
                      !_BinaryHoldsArray(sample.points,
                                         rigExec::fb::InputTag::Vec3fArray));
            }
            // The versions a dense sample with a non-base phase is bound
            // to; every other sample carries none.
            const bool bound = sample.pointBinding.id >= 0;
            CHECK(bound == bool(wireSample.pointBinding));
            if (bound && wireSample.pointBinding) {
                _BinaryComparePointsBinding(sample.pointBinding,
                                            *wireSample.pointBinding, file);
                if (_binaryStats) {
                    ++_binaryStats->sampleBindings;
                }
            }
        }
    }
    _BinaryCheckEqual(live.influenceSlots, wire.influenceSlots);
    CHECK(int64_t(live.transformSlot) == int64_t(wire.transformSlot));
    CHECK(int64_t(live.transformSpaceSlot) == int64_t(wire.transformSpaceSlot));
    CHECK(int64_t(live.carrySpaceSlot) == int64_t(wire.carrySpaceSlot));
    CHECK(live.binding.shaderDials.size() == wire.shaderDials.size());
    for (size_t i = 0;
         i < wire.shaderDials.size() && i < live.binding.shaderDials.size();
         ++i) {
        CHECK(live.binding.shaderDials[i].GetString() ==
              _BinaryText(file, wire.shaderDials[i]));
    }
    _BinaryCheckAffine(live.binding.meshWorldInverse, wire.meshWorldInverse);
    CHECK(int64_t(live.constraintDelta) == int64_t(wire.constraintDelta));
    CHECK(int64_t(live.driverFramesSolver) == int64_t(wire.driverFramesSolver));
    CHECK(live.finalPhase == wire.finalPhase);
    // The frame records an AtPrim transform phase folds, and the versions
    // each phased input is bound to, in binding.phases order.
    _BinaryCheckEqual(live.transformRecords, wire.transformRecords);
    CHECK(live.influenceRecords.size() == wire.influenceRecords.size());
    for (size_t i = 0;
         i < live.influenceRecords.size() && i < wire.influenceRecords.size();
         ++i) {
        _BinaryCheckEqual(live.influenceRecords[i], wire.influenceRecords[i].v);
    }
    CHECK(live.pointBindings.size() == wire.pointBindings.size());
    for (size_t i = 0;
         i < live.pointBindings.size() && i < wire.pointBindings.size(); ++i) {
        _BinaryComparePointsBinding(live.pointBindings[i],
                                    wire.pointBindings[i], file);
    }
    if (_binaryStats) {
        _binaryStats->recordLists += (live.transformRecords.empty() ? 0 : 1) +
                                     live.influenceRecords.size();
        _binaryStats->pointBindings += wire.pointBindings.size();
    }
    CHECK(live.chunks.size() == wire.chunks.size());
    for (size_t i = 0; i < wire.chunks.size() && i < live.chunks.size(); ++i) {
        CHECK(int64_t(live.chunks[i].begin) == int64_t(wire.chunks[i].begin));
        CHECK(int64_t(live.chunks[i].end) == int64_t(wire.chunks[i].end));
        _BinaryCheckEqual(live.chunks[i].key, wire.chunks[i].key);
    }
    CHECK(int64_t(live.chunkBase) == int64_t(wire.chunkBase));
    CHECK(int64_t(live.weightObject) == int64_t(wire.weightObject));
    CHECK(live.weightOperationDomain == wire.weightOperationDomain);
    CHECK(live.weightFieldTarget.GetString() ==
          _BinaryText(file, wire.weightFieldTarget));
    CHECK(live.weightCurrentPhase == wire.weightCurrentPhase);
    // A main revision reads its inputs:defaultWeight; a derived one holds
    // none.
    if (derived) {
        CHECK(!wire.defaultWeight);
    } else {
        const UsdAttribute head =
            live.moverPrim
                ? live.moverPrim.GetAttribute(TfToken("inputs:defaultWeight"))
                : UsdAttribute();
        _BinaryCompareResolvedFloat(head, 1.0f, wire.defaultWeight.get(), file);
    }
}

/// Painted array \p name of a weight object: its input, whose default
/// holds \p live, the array Build folded; none for an empty one.
template <class T>
void
_BinaryComparePainted(const _BinaryFile &file, int32_t slot,
                      const std::string &name, const std::vector<T> &live)
{
    if (slot < 0) {
        CHECK(live.empty());
        return;
    }
    CHECK(_BinarySlotName(file, uint32_t(slot)) == name);
    std::string bytes;
    CHECK(_BinarySlotBytes(file, slot, &bytes) &&
          bytes == _BinaryBytesOf(live));
}

/// A step-backed weight object against the program's, and the oracle
/// facts of every entry against the oracle's own description at the bake
/// time.
void
_BinaryCompareWeightObject(
    const rigExec::RigExecBakedProgramImpl::WeightObject &live,
    const rigExec::fb::RigExecWireWeightObject &wire, const _BinaryFile &file,
    const UsdStageRefPtr &stage)
{
    CHECK(!wire.envelopeOnly);
    CHECK(live.path.GetString() == _BinaryText(file, wire.path));
    CHECK(live.type.GetString() == _BinaryText(file, wire.type));
    CHECK(live.representation.GetString() ==
          _BinaryText(file, wire.representation));
    CHECK(live.rangePolicy.GetString() == _BinaryText(file, wire.rangePolicy));
    _BinaryComparePainted(file, wire.valuesSlot,
                          live.path.GetString() + ".rigExec:values",
                          live.values);
    _BinaryComparePainted(file, wire.indicesSlot,
                          live.path.GetString() + ".rigExec:indices",
                          live.indices);
    _BinaryCompareInput(live.defaultWeight, wire.defaultWeight, file);
    CHECK(int64_t(live.base) == int64_t(wire.base));
    _BinaryCheckEqual(live.inputs, wire.inputs);
    _BinaryCompareInput(live.driver, wire.driver, file);
    _BinaryCompareInput(live.scale, wire.scale, file);
    _BinaryCompareInput(live.bias, wire.bias, file);
    CHECK(live.combineMode.GetString() == _BinaryText(file, wire.combineMode));
    _BinaryCompareInput(live.strength, wire.strength, file);
    _BinaryCompareInput(live.invert, wire.invert, file);
    const auto attributes = [&](const std::vector<UsdAttribute> &attrs,
                                const std::vector<uint32_t> &paths,
                                const std::vector<uint8_t> &valid) {
        CHECK(attrs.size() == paths.size() && attrs.size() == valid.size());
        for (size_t i = 0;
             i < attrs.size() && i < paths.size() && i < valid.size(); ++i) {
            _BinaryCompareAttribute(attrs[i], paths[i], valid[i] != 0, file);
        }
    };
    attributes(live.combineTargetPoints, wire.combineTargetPoints,
               wire.combineTargetValid);
    CHECK(uint64_t(live.costElements) == wire.costElements);
    CHECK(int64_t(live.providerSlot) == int64_t(wire.providerSlot));
    _BinaryCompareInput(live.falloffMin, wire.falloffMin, file);
    _BinaryCompareInput(live.falloffMax, wire.falloffMax, file);
    _BinaryCompareInput(live.scaleXPos, wire.scaleXPos, file);
    _BinaryCompareInput(live.scaleYPos, wire.scaleYPos, file);
    _BinaryCompareInput(live.scaleZPos, wire.scaleZPos, file);
    _BinaryCompareInput(live.scaleXNeg, wire.scaleXNeg, file);
    _BinaryCompareInput(live.scaleYNeg, wire.scaleYNeg, file);
    _BinaryCompareInput(live.scaleZNeg, wire.scaleZNeg, file);
    _BinaryCompareInput(live.scaleX, wire.scaleX, file);
    _BinaryCompareInput(live.scaleY, wire.scaleY, file);
    _BinaryCompareInput(live.scaleZ, wire.scaleZ, file);
    _BinaryCompareInput(live.extentU, wire.extentU, file);
    _BinaryCompareInput(live.extentV, wire.extentV, file);
    CHECK(live.planeAxis.GetString() == _BinaryText(file, wire.planeAxis));
    CHECK(live.planeBounds.GetString() == _BinaryText(file, wire.planeBounds));
    if (wire.fieldSamplesSlot >= 0) {
        SdfPathVector targets;
        const auto prim = stage->GetPrimAtPath(live.path);
        if (const auto rel =
                prim.GetRelationship(TfToken("rigExec:weightTarget")))
            rel.GetTargets(&targets);
        CHECK(targets.size() == wire.targetPoints.size());
        CHECK(targets.size() == wire.targetValid.size());
        std::vector<uint32_t> packetPaths;
        std::vector<uint8_t> packetValid;
        for (size_t i = 0; i < targets.size() && i < wire.targetPoints.size() &&
                           i < wire.targetValid.size();
             ++i) {
            if (targets[i].IsPropertyPath()) {
                if (stage->GetAttributeAtPath(targets[i])) {
                    CHECK(wire.targetValid[i] == 1);
                    CHECK(_BinaryText(file, wire.targetPoints[i]) ==
                          targets[i].GetString());
                    packetPaths.push_back(wire.targetPoints[i]);
                    packetValid.push_back(wire.targetValid[i]);
                } else {
                    CHECK(wire.targetPoints[i] == 0 &&
                          wire.targetValid[i] == 0);
                }
            } else {
                CHECK(wire.targetValid[i] == 0);
                CHECK(_BinaryText(file, wire.targetPoints[i]) ==
                      rigExec::evaluatorDetail::_ResolveGeometryInput(
                          stage, targets[i])
                          .GetString());
            }
        }
        // Exact packet order, preserving native omission of missing attributes.
        attributes(live.targetPoints, packetPaths, packetValid);
    } else {
        attributes(live.targetPoints, wire.targetPoints, wire.targetValid);
    }
    attributes(live.samplePoints, wire.samplePoints, wire.sampleValid);
    attributes(live.curvePoints, wire.curvePoints, wire.curveValid);
    _BinaryCheckEqual(live.falloffCurve, wire.falloffCurve);
}

/// Which weight objects of \p file the runtime's oracle resolves: a
/// constraint's envelope, a property revision's envelope, a current-phase
/// revision's field, and every base and input of one it resolves.
std::vector<char>
_BinaryWeightFieldResolved(const _BinaryFile &file)
{
    const size_t n = file.geometry ? file.geometry->weightObjects.size() : 0;
    std::vector<char> resolved(n, 0);
    const auto mark = [&](int64_t index) {
        if (index >= 0 && size_t(index) < n) {
            resolved[size_t(index)] = 1;
        }
    };
    if (file.pose) {
        for (const auto &constraint : file.pose->constraints) {
            mark(constraint.weightObjectIndex);
        }
    }
    for (const auto &chain : file.propertyChains) {
        for (const auto &revision : chain.revisions) {
            mark(revision.envelope);
        }
    }
    if (file.geometry) {
        for (const auto &chain : file.geometry->chains) {
            for (const auto &revision : chain.revisions) {
                if (revision.weightCurrentPhase) {
                    mark(revision.weightObject);
                }
            }
        }
    }
    // An object composes only entries before it.
    for (size_t i = n; i-- > 0;) {
        if (!resolved[i]) {
            continue;
        }
        const auto &object = file.geometry->weightObjects[i];
        mark(object.base);
        for (const int32_t input : object.inputs) {
            mark(input);
        }
    }
    return resolved;
}

void
_BinaryCompareWeightFieldFacts(const rigExec::RigExecRigEvaluator &evaluator,
                               const rigExec::fb::RigExecWireWeightObject &wire,
                               double t, bool resolved, const _BinaryFile &file)
{
    const SdfPath path(_BinaryText(file, wire.path));
    rigExec::RigExecWeightFieldFacts facts;
    rigExec::RigExecBakedDescribeWeightFieldFacts(evaluator, path,
                                                  UsdTimeCode(t), &facts);
    CHECK(facts.samplesInFlight == wire.samplesInFlight);
    // The points the oracle samples, and a curve weight's curve, are
    // inputs holding the facts' points. An entry the runtime's oracle
    // resolves past its read phases names its samples exactly where it
    // samples points it reads, and its curve wherever it reads a non-empty
    // one; any other entry names neither.
    const bool reached = resolved && facts.phaseError.empty();
    CHECK(wire.fieldSamplesSlot < 0 || (reached && !facts.samplesInFlight));
    const auto present = [&](int32_t slot) {
        return slot >= 0 && size_t(slot) < file.inputs.size() &&
               (file.inputs[size_t(slot)].flags() &
                uint8_t(rigExec::fb::InputSlotFlags::HasValue)) != 0;
    };
    int32_t samplesSlot = wire.fieldSamplesSlot;
    if (!present(samplesSlot)) {
        const auto fallback =
            rigExec::RigExecStageWeightFieldFallbackSlots(file);
        const size_t object =
            size_t(&wire - file.geometry->weightObjects.data());
        if (object < fallback.size())
            samplesSlot = fallback[object];
    }
    CHECK((reached && !facts.samplesInFlight && facts.haveSamples) ==
          present(samplesSlot));
    CHECK(wire.fieldCurveSlot < 0 ||
          (reached && _BinaryText(file, wire.type) == "RigExecCurveWeight"));
    CHECK(!(reached && facts.haveCurve) || wire.fieldCurveSlot >= 0);
    std::string bytes;
    if (present(samplesSlot)) {
        CHECK(_BinarySlotBytes(file, samplesSlot, &bytes) &&
              bytes == _BinaryBytesOf(facts.samples));
    }
    if (wire.fieldCurveSlot >= 0) {
        CHECK(_BinarySlotBytes(file, wire.fieldCurveSlot, &bytes) &&
              bytes == (facts.haveCurve ? _BinaryBytesOf(facts.curve)
                                        : std::string()));
    }
    if (_binaryStats) {
        _binaryStats->arrayOracle += (wire.fieldSamplesSlot >= 0 ? 1 : 0) +
                                     (wire.fieldCurveSlot >= 0 ? 1 : 0);
    }
    if (_BinaryText(file, wire.type) == "RigExecPlaneWeight") {
        CHECK(facts.planeAxis.GetString() ==
              _BinaryText(file, wire.fieldPlaneAxis));
        CHECK(facts.planeBounds.GetString() ==
              _BinaryText(file, wire.fieldPlaneBounds));
    } else {
        CHECK(wire.fieldPlaneAxis == 0 && wire.fieldPlaneBounds == 0);
    }
    CHECK(facts.phaseError == wire.fieldPhaseError);
    CHECK(facts.staticError == wire.fieldStaticError);
    if (_binaryStats) {
        ++_binaryStats->fieldFacts;
    }
}

void
_BinaryCompareDomainGeometry(
    const rigExec::RigExecRigEvaluator &evaluator,
    const rigExec::RigExecBakedProgramImpl &program,
    const rigExec::fb::RigExecWireDomainGeometry &geometry,
    const _BinaryFile &file)
{
    // The chains, with the bases the run's prologue read.
    const auto base = [&](bool have, const VtVec3fArray &points, bool fileHave,
                          uint32_t fileBase) {
        if (_binaryStats) {
            ++_binaryStats->bases;
        }
        CHECK(have == fileHave);
        if (!have) {
            CHECK(fileBase == 0);
            return;
        }
        const auto *pooled = _BinaryPoolPoints(file, fileBase);
        CHECK(pooled && _BinarySamePoints(points, *pooled));
    };
    CHECK(program.chains.size() == geometry.chains.size());
    for (size_t i = 0; i < geometry.chains.size() && i < program.chains.size();
         ++i) {
        const auto &chain = program.chains[i];
        const rigExec::fb::RigExecWireChain &wire = geometry.chains[i];
        CHECK(chain.target.GetString() == _BinaryText(file, wire.target));
        base(chain.haveBase, chain.lastBase, wire.haveBase, wire.base);
        // A chain whose base reads names its target's points input, whose
        // default is the base entry itself.
        if (wire.baseSlot >= 0) {
            const rigExec::fb::RigExecWireValue &value =
                file.values[file.inputs[size_t(wire.baseSlot)].value()];
            CHECK(chain.haveBase &&
                  _BinarySlotName(file, uint32_t(wire.baseSlot)) ==
                      chain.target.GetString() &&
                  value.array == wire.base);
            if (_binaryStats) {
                ++_binaryStats->arrayBases;
            }
        } else {
            CHECK(!chain.haveBase ||
                  !_BinaryHoldsArray(
                      program.stage->GetAttributeAtPath(chain.target),
                      rigExec::fb::InputTag::Vec3fArray));
        }
        CHECK(chain.revisions.size() == wire.revisions.size());
        for (size_t r = 0;
             r < wire.revisions.size() && r < chain.revisions.size(); ++r) {
            _BinaryCompareRevision(program, chain.revisions[r],
                                   wire.revisions[r], false, file);
        }
        CHECK(chain.derived.size() == wire.derived.size());
        for (size_t d = 0; d < wire.derived.size() && d < chain.derived.size();
             ++d) {
            const auto &derived = chain.derived[d];
            CHECK(derived.target.GetString() ==
                  _BinaryText(file, wire.derived[d].target));
            base(derived.haveBase, derived.lastBase, wire.derived[d].haveBase,
                 wire.derived[d].base);
            const auto a = derived.baseQuery.IsValid()
                               ? derived.baseQuery.GetAttribute()
                               : UsdAttribute();
            const bool rawBase =
                !derived.matrixTarget &&
                _BinaryHoldsArray(a, rigExec::fb::InputTag::Vec3fArray);
            CHECK((wire.derived[d].baseSlot >= 0) == rawBase);
            if (wire.derived[d].baseSlot >= 0 && a)
                CHECK(
                    _BinarySlotName(file, uint32_t(wire.derived[d].baseSlot)) ==
                    a.GetPath().GetString());
            CHECK(wire.derived[d].revision);
            if (wire.derived[d].revision) {
                _BinaryCompareRevision(program, derived.revision,
                                       *wire.derived[d].revision, true, file);
            }
        }
    }
    CHECK(program.revisionIndex.size() == geometry.revisionIndex.size());
    for (size_t i = 0;
         i < geometry.revisionIndex.size() && i < program.revisionIndex.size();
         ++i) {
        CHECK(int64_t(program.revisionIndex[i].first) ==
              int64_t(geometry.revisionIndex[i].first));
        CHECK(int64_t(program.revisionIndex[i].second) ==
              int64_t(geometry.revisionIndex[i].second));
    }
    CHECK(program.derivedIndex.size() == geometry.derivedIndex.size());
    for (size_t i = 0;
         i < geometry.derivedIndex.size() && i < program.derivedIndex.size();
         ++i) {
        CHECK(int64_t(program.derivedIndex[i].first) ==
              int64_t(geometry.derivedIndex[i].first));
        CHECK(int64_t(program.derivedIndex[i].second) ==
              int64_t(geometry.derivedIndex[i].second));
    }
    _BinaryCheckEqual(program.chainRevisionBegin, geometry.chainRevisionBegin);
    _BinaryCheckEqual(program.chainRevisionEnd, geometry.chainRevisionEnd);
    _BinaryCheckEqual(program.revisionChunkBase, geometry.revisionChunkBase);
    _BinaryCheckEqual(program.revisionChunkCount, geometry.revisionChunkCount);
    _BinaryCheckEqual(program.chainChunkBegin, geometry.chainChunkBegin);
    _BinaryCheckEqual(program.chainChunkEnd, geometry.chainChunkEnd);
    // Every admitted object has one real packet producer, including roots
    // used only by scalar/frame envelopes. Each consuming field has its own
    // oracle-origin reads and immutable publication context.
    CHECK(geometry.weightObjects.size() == program.weightObjects.size());
    const std::vector<char> resolved = _BinaryWeightFieldResolved(file);
    for (size_t i = 0; i < geometry.weightObjects.size(); ++i) {
        const rigExec::fb::RigExecWireWeightObject &wire =
            geometry.weightObjects[i];
        CHECK(i < program.weightObjects.size());
        if (i >= program.weightObjects.size())
            continue;
        _BinaryCompareWeightObject(program.weightObjects[i], wire, file,
                                   program.stage);
        if (_binaryStats) {
            _binaryStats->arrayPainted += (wire.valuesSlot >= 0 ? 1 : 0) +
                                          (wire.indicesSlot >= 0 ? 1 : 0);
        }
        _BinaryCompareWeightFieldFacts(
            evaluator, wire, RigExecTicksToTimeCode(file.bakeTime),
            i < resolved.size() && resolved[i] != 0, file);
    }
    CHECK(geometry.weightFields.size() == program.weightFields.size());
    for (size_t f = 0;
         f < geometry.weightFields.size() && f < program.weightFields.size();
         ++f) {
        const auto &live = program.weightFields[f];
        const auto &wire = geometry.weightFields[f];
        CHECK(uint8_t(live.form) == uint8_t(wire.form));
        CHECK(live.object == wire.object && live.consumer == wire.consumer &&
              live.part == wire.part);
        CHECK(uint8_t(live.placementPhase) == uint8_t(wire.placementPhase));
        _BinaryCheckEqual(live.volumes, wire.volumes);
        _BinaryCheckEqual(live.availableChains, wire.availableChains);
        _BinaryCheckEqual(live.scalarObjects, wire.scalarObjects);
        CHECK(live.scalarMembers.size() == wire.scalarMembers.size());
        for (size_t k = 0;
             k < live.scalarMembers.size() && k < wire.scalarMembers.size();
             ++k)
            CHECK(live.scalarMembers[k] == int(wire.scalarMembers[k]));
        CHECK(live.scalarReads.size() == wire.scalarReads.size());
        for (size_t r = 0;
             r < live.scalarReads.size() && r < wire.scalarReads.size(); ++r) {
            const auto &reader = live.scalarReads[r];
            const auto &read = wire.scalarReads[r];
            CHECK(read.tag == rigExec::fb::InputTag::Float &&
                  read.mode == rigExec::fb::ReadMode::Resolved);
            CHECK(read.overrideIndex == -1 && read.selected == -1 &&
                  read.flags == 0 && read.sampleTime == 0);
            CHECK(r < live.scalarMembers.size());
            const int member =
                r < live.scalarMembers.size() ? live.scalarMembers[r] : -1;
            // The independent weight oracle's authored fallback contract.
            const float fallback =
                member == 0 || member == 3 || member == 5 || member == 6 ? 0.0f
                                                                         : 1.0f;
            const auto *constant =
                _BinaryConstant(file, read, rigExec::fb::InputTag::Float);
            if (constant)
                CHECK(_BinaryConstantIs(*constant, fallback, file));
            std::vector<std::string> walked;
            const auto segment = [&](const auto &hops, const auto &candidates) {
                CHECK(hops.size() == candidates.size());
                for (size_t h = 0; h < hops.size() && h < candidates.size();
                     ++h) {
                    const auto &hop = hops[h];
                    const auto &candidate = candidates[h];
                    const std::string path = hop.path.GetString();
                    if (std::find(walked.begin(), walked.end(), path) ==
                        walked.end())
                        walked.push_back(path);
                    CHECK(_BinarySlotName(file, candidate.slot) == path);
                    int kind = 0, version = -1;
                    // The last eligible writer owns the published opinion.
                    // Excluded own/later chains stay raw, not chain-final.
                    for (int c : live.availableChains) {
                        CHECK(c >= 0 &&
                              size_t(c) < program.propertyChains.size());
                        if (c < 0 || size_t(c) >= program.propertyChains.size())
                            continue;
                        const auto &chain = program.propertyChains[size_t(c)];
                        if (chain.target == hop.path) {
                            kind = 1;
                            version =
                                int(chain.versionBase + chain.revisions.size());
                        }
                        for (uint32_t record : chain.records) {
                            CHECK(record < program.propertyRecords.size());
                            if (record < program.propertyRecords.size() &&
                                program.propertyRecords[record].consumer ==
                                    hop.path) {
                                kind = 2;
                                version =
                                    int(program.propertyRecords[record].id);
                            }
                        }
                    }
                    CHECK(candidate.kind == kind &&
                          candidate.version == version);
                    CHECK(candidate.raw == (hop.leaf >= 0));
                    CHECK(candidate.poseWeight == hop.poseWeight &&
                          candidate.crossDomain == -1);
                }
            };
            segment(reader.walk.hops, read.propertyCandidates);
            segment(reader.walk.doubleHops, read.doubleCandidates);
            CHECK(walked.size() == read.walk.size());
            for (size_t h = 0; h < walked.size() && h < read.walk.size(); ++h)
                CHECK(walked[h] == _BinarySlotName(file, read.walk[h]));
            if (reader.rawLeaf >= 0) {
                CHECK(read.rawFallbackSlot >= 0);
                if (read.rawFallbackSlot >= 0)
                    CHECK(
                        _BinarySlotName(file, uint32_t(read.rawFallbackSlot)) ==
                        program.headLeaves[size_t(reader.rawLeaf)]
                            .path.GetString());
            } else
                CHECK(read.rawFallbackSlot == -1);
        }
        CHECK(live.pointReads.size() == wire.pointReads.size());
        for (size_t p = 0;
             p < live.pointReads.size() && p < wire.pointReads.size(); ++p) {
            CHECK(live.pointReads[p].object == wire.pointReads[p].object &&
                  live.pointReads[p].leaf == wire.pointReads[p].leaf);
            CHECK(wire.pointReads[p].binding);
            if (wire.pointReads[p].binding)
                _BinaryComparePointsBinding(live.pointReads[p].binding,
                                            *wire.pointReads[p].binding, file);
        }
    }
    CHECK(program.falloffLuts.size() == geometry.falloffPaths.size());
    CHECK(program.falloffLuts.size() == geometry.falloffLuts.size());
    size_t lut = 0;
    for (const auto &entry : program.falloffLuts) {
        if (lut >= geometry.falloffPaths.size() ||
            lut >= geometry.falloffLuts.size()) {
            break;
        }
        CHECK(entry.first.GetString() ==
              _BinaryText(file, geometry.falloffPaths[lut]));
        _BinaryCheckEqual(entry.second, geometry.falloffLuts[lut].v);
        ++lut;
    }
    CHECK(program.currentPhaseWeights.size() ==
          geometry.currentPhaseWeights.size());
    lut = 0;
    for (const SdfPath &path : program.currentPhaseWeights) {
        if (lut >= geometry.currentPhaseWeights.size()) {
            break;
        }
        CHECK(path.GetString() ==
              _BinaryText(file, geometry.currentPhaseWeights[lut]));
        ++lut;
    }
    CHECK(program.deltaBasePaths.size() == geometry.deltaBasePaths.size());
    for (size_t i = 0; i < geometry.deltaBasePaths.size() &&
                       i < program.deltaBasePaths.size();
         ++i) {
        CHECK(program.deltaBasePaths[i].GetString() ==
              _BinaryText(file, geometry.deltaBasePaths[i]));
    }
}

// -- Path reads ------------------------------------------------------------

/// \p held, a value an enumerated site consumes, against a value row.
bool
_BinarySamePathValue(const VtValue &held,
                     const rigExec::fb::RigExecWirePathValue &value,
                     const _BinaryFile &file)
{
    using Tag = rigExec::fb::PathTag;
    const auto pool = [](uint32_t id, const auto &arrays) {
        return id < arrays.size() ? &arrays[id].v : nullptr;
    };
    if (held.IsEmpty()) {
        return value.tag == Tag::Absent;
    }
    if (held.IsHolding<bool>()) {
        return value.tag == Tag::Bool &&
               value.bits == (held.UncheckedGet<bool>() ? 1u : 0u);
    }
    if (held.IsHolding<int>()) {
        return value.tag == Tag::Int &&
               value.bits == uint64_t(uint32_t(held.UncheckedGet<int>()));
    }
    if (held.IsHolding<float>()) {
        return value.tag == Tag::Float &&
               value.bits == _BinaryBits(held.UncheckedGet<float>());
    }
    if (held.IsHolding<double>()) {
        return value.tag == Tag::Double &&
               value.bits == _BinaryBits(held.UncheckedGet<double>());
    }
    if (held.IsHolding<TfToken>()) {
        return value.tag == Tag::Token && value.bits <= 0xffffffffull &&
               _BinaryText(file, uint32_t(value.bits)) ==
                   held.UncheckedGet<TfToken>().GetString();
    }
    if (held.IsHolding<GfMatrix4d>()) {
        rigExec::fb::RigExecWireValue probe;
        probe.matrix =
            value.matrix
                ? std::make_unique<rigExec::RigExecWireMatrix4d>(*value.matrix)
                : nullptr;
        return value.tag == Tag::Matrix4d &&
               _BinaryConstantIs(probe, held.UncheckedGet<GfMatrix4d>(), file);
    }
    if (held.IsHolding<GfVec3d>()) {
        const GfVec3d &v = held.UncheckedGet<GfVec3d>();
        return value.tag == Tag::Vec3d && value.vec3d &&
               _BinaryEq(v[0], (*value.vec3d)[0]) &&
               _BinaryEq(v[1], (*value.vec3d)[1]) &&
               _BinaryEq(v[2], (*value.vec3d)[2]);
    }
    if (held.IsHolding<GfVec3i>()) {
        const GfVec3i &v = held.UncheckedGet<GfVec3i>();
        return value.tag == Tag::Vec3i && value.vec3i &&
               v[0] == (*value.vec3i)[0] && v[1] == (*value.vec3i)[1] &&
               v[2] == (*value.vec3i)[2];
    }
    if (held.IsHolding<VtIntArray>()) {
        const VtIntArray &a = held.UncheckedGet<VtIntArray>();
        const auto *p = pool(value.array, file.intArrays);
        return value.tag == Tag::IntArray && p &&
               std::vector<int32_t>(a.begin(), a.end()) == *p;
    }
    if (held.IsHolding<VtFloatArray>()) {
        const VtFloatArray &a = held.UncheckedGet<VtFloatArray>();
        const auto *p = pool(value.array, file.floatArrays);
        return value.tag == Tag::FloatArray && p && p->size() == a.size() &&
               (a.empty() || std::memcmp(a.cdata(), p->data(),
                                         a.size() * sizeof(float)) == 0);
    }
    if (held.IsHolding<VtDoubleArray>()) {
        const VtDoubleArray &a = held.UncheckedGet<VtDoubleArray>();
        const auto *p = pool(value.array, file.doubleArrays);
        return value.tag == Tag::DoubleArray && p && p->size() == a.size() &&
               (a.empty() || std::memcmp(a.cdata(), p->data(),
                                         a.size() * sizeof(double)) == 0);
    }
    if (held.IsHolding<VtArray<GfVec2f>>()) {
        const VtArray<GfVec2f> &a = held.UncheckedGet<VtArray<GfVec2f>>();
        const auto *p = pool(value.array, file.vec2fArrays);
        if (value.tag != Tag::Vec2fArray || !p || p->size() != a.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!_BinaryEq(a[i][0], (*p)[i][0]) ||
                !_BinaryEq(a[i][1], (*p)[i][1])) {
                return false;
            }
        }
        return true;
    }
    if (held.IsHolding<VtVec3fArray>()) {
        const auto *p = pool(value.array, file.vec3fArrays);
        return value.tag == Tag::Vec3fArray && p &&
               _BinarySamePoints(held.UncheckedGet<VtVec3fArray>(), *p);
    }
    return false;
}

/// The path reads against an enumeration of the program after its run:
/// every key no overlay stands on is a row; a value row holds the value
/// its first such site consumes; a read row is a connection-following site
/// the enumeration lists, read the way RigExecResolvedInputs reads it, from
/// its own attribute.
void
_BinaryComparePathReads(const rigExec::RigExecBakedProgramImpl &program,
                        const _BinaryFile &file, const std::string &fixture)
{
    std::vector<rigExec::RigExecBakeRevisionRead> enumerated;
    rigExec::RigExecBakeEnumerateProgramReads(
        program, RigExecTicksToTimeCode(file.bakeTime), &enumerated);
    using Key = std::pair<std::string, bool>;
    std::map<Key, const rigExec::RigExecBakeRevisionRead *> first;
    std::set<Key> resolved;
    std::set<Key> allArraySites;
    for (const rigExec::RigExecBakeRevisionRead &candidate : enumerated) {
        const Key key(candidate.path.GetString(), candidate.rest);
        if (candidate.resolved) {
            resolved.insert(key);
        }
        // A phase overlay can answer this run while a bound raw array
        // fallback remains necessary on a later execution. Its provenance
        // is still an independently enumerated typed array read site.
        if (candidate.value.IsHolding<PXR_NS::VtIntArray>() ||
            candidate.value.IsHolding<PXR_NS::VtFloatArray>() ||
            candidate.value.IsHolding<PXR_NS::VtDoubleArray>() ||
            candidate.value.IsHolding<PXR_NS::VtVec2fArray>() ||
            candidate.value.IsHolding<PXR_NS::VtVec3fArray>()) {
            allArraySites.insert(key);
        }
        if (!candidate.overlaid) {
            first.emplace(key, &candidate);
        }
    }
    // Fixed resolved skin layouts are deliberately omitted by ordinary
    // path-read enumeration. Independently declare their typed leaf roles:
    // the file retains a bound fallback even while its stored layout wins.
    std::map<Key, rigExec::fb::InputTag> skinArraySites;
    const auto declareSkin = [&](const auto &revision) {
        if (revision.op != rigExec::RigExecRevisionOp::Skin) {
            return;
        }
        rigExec::RigExecRevisionLeafDecl decl;
        rigExec::RigExecDeclareRevisionLeaves(revision.op, revision.moverPath,
                                              revision.binding, &decl);
        const auto role = [&](rigExec::RigExecRevisionLeafRole r,
                              rigExec::RigExecRevisionLeafType type,
                              rigExec::fb::InputTag tag) {
            const int index = decl.Role(r);
            CHECK(index >= 0 && size_t(index) < decl.keys.size());
            if (index < 0 || size_t(index) >= decl.keys.size()) {
                return;
            }
            const auto &leaf = decl.keys[size_t(index)];
            CHECK(leaf.type == type);
            if (leaf.type == type) {
                skinArraySites.emplace(
                    Key(leaf.path.GetString(),
                        leaf.time ==
                            rigExec::RigExecRevisionLeafTime::AtDefault),
                    tag);
            }
        };
        role(rigExec::RigExecRevisionLeafRole::JointIndices,
             rigExec::RigExecRevisionLeafType::IntArray,
             rigExec::fb::InputTag::IntArray);
        role(rigExec::RigExecRevisionLeafRole::JointWeights,
             rigExec::RigExecRevisionLeafType::FloatArray,
             rigExec::fb::InputTag::FloatArray);
    };
    for (const auto &chain : program.chains) {
        for (const auto &revision : chain.revisions) {
            declareSkin(revision);
        }
        for (const auto &derived : chain.derived) {
            declareSkin(derived.revision);
        }
    }
    CHECK(file.geometry);
    if (!file.geometry) {
        return;
    }
    // A weight object's gathers, which key only the reads that answered.
    std::set<std::string> gathers;
    for (const auto &object : program.weightObjects) {
        for (const auto &key : object.pointLeaves.decl.keys) {
            gathers.insert(key.path.GetString());
        }
    }
    std::set<Key> rows;
    size_t readRows = 0, valueRows = 0;
    for (const rigExec::fb::RigExecWirePathRead &row :
         file.geometry->pathReads) {
        const Key key(_BinaryText(file, row.path), row.rest);
        CHECK(rows.insert(key).second);
        // An array read bound to the slots: headed by its own attribute, at
        // rest beside the enumerated Default-time value, live keyed by the
        // enumeration or a gather's.
        if (row.read && rigExec::RigExecFormatIsArrayTag(row.read->tag)) {
            const _BinaryRead &read = *row.read;
            _BinaryCompareResolvedBinding(
                program.stage->GetAttributeAtPath(SdfPath(key.first)), read,
                file);
            CHECK(!row.headFallback && bool(row.value) == row.rest &&
                  !read.walk.empty() &&
                  _BinarySlotName(file, read.walk[0]) == key.first);
            const auto found = first.find(key);
            if (row.rest) {
                CHECK(found != first.end() && row.value &&
                      _BinarySamePathValue(found->second->value, *row.value,
                                           file));
            } else {
                const auto skin = skinArraySites.find(key);
                const bool skinProvenance =
                    skin != skinArraySites.end() && skin->second == read.tag;
                const bool provenance = allArraySites.count(key) != 0 ||
                                        gathers.count(key.first) != 0 ||
                                        skinProvenance;
                if (!provenance) {
                    std::printf(
                        "  %s: array fallback %s has no independently "
                        "enumerated array site, typed skin role or gather\n",
                        fixture.c_str(), key.first.c_str());
                }
                CHECK(provenance);
            }
            if (_binaryStats) {
                ++(row.rest ? _binaryStats->arrayRestRows
                            : _binaryStats->arrayRows);
            }
            continue;
        }
        CHECK(bool(row.value) != bool(row.read));
        if (row.read) {
            ++readRows;
            const _BinaryRead &read = *row.read;
            _BinaryCompareResolvedBinding(
                program.stage->GetAttributeAtPath(SdfPath(key.first)), read,
                file);
            CHECK(!row.rest && row.headFallback);
            CHECK(read.mode == rigExec::fb::ReadMode::Resolved);
            CHECK(read.overrideIndex == -1 && read.selected == -1);
            CHECK(!read.walk.empty() &&
                  _BinarySlotName(file, read.walk[0]) == key.first);
            const bool listed = resolved.count(key) != 0;
            if (!listed) {
                std::printf("  %s: read row %s is no connection-following "
                            "site of the enumeration\n",
                            fixture.c_str(), key.first.c_str());
            }
            CHECK(listed);
            continue;
        }
        if (!row.value) {
            continue;
        }
        ++valueRows;
        const auto found = first.find(key);
        CHECK(found != first.end());
        if (found == first.end()) {
            std::printf("  %s: value row %s (%s) is not enumerated\n",
                        fixture.c_str(), key.first.c_str(),
                        key.second ? "rest" : "live");
            continue;
        }
        const bool same =
            _BinarySamePathValue(found->second->value, *row.value, file);
        if (!same) {
            std::printf("  %s: value row %s (%s) holds another value than "
                        "its site consumes\n",
                        fixture.c_str(), key.first.c_str(),
                        key.second ? "rest" : "live");
        }
        CHECK(same);
    }
    size_t missing = 0;
    for (const auto &entry : first) {
        if (!rows.count(entry.first) && missing++ == 0) {
            std::printf("  %s: enumerated %s (%s) is not a row\n",
                        fixture.c_str(), entry.first.first.c_str(),
                        entry.first.second ? "rest" : "live");
        }
    }
    CHECK(missing == 0);
    if (_binaryStats) {
        _binaryStats->readRows += readRows;
        _binaryStats->valueRows += valueRows;
        _binaryStats->enumeratedKeys += first.size();
    }
}

// -- Property chains -------------------------------------------------------

/// A property-mover read as _PinnedRead resolves it: Resolved through a
/// connection, else Pinned over the attribute alone, else an empty walk.
void
_BinaryComparePropertyRead(const UsdAttribute &head, const _BinaryRead *wire,
                           const _BinaryFile &file,
                           const rigExec::RigExecBakedWalk &bound)
{
    CHECK(wire);
    if (!wire) {
        return;
    }
    if (_binaryStats) {
        ++_binaryStats->reads;
    }
    _BinaryCompareBoundWalk(bound, -1, *wire, file);
    CHECK(wire->overrideIndex == -1 && wire->selected == -1);
    if (!head) {
        CHECK(wire->mode == rigExec::fb::ReadMode::Pinned);
        CHECK(wire->walk.empty());
        return;
    }
    CHECK(wire->mode == (head.HasAuthoredConnections()
                             ? rigExec::fb::ReadMode::Resolved
                             : rigExec::fb::ReadMode::Pinned));
    CHECK(!wire->walk.empty() &&
          _BinarySlotName(file, wire->walk[0]) == head.GetPath().GetString());
}

/// The chains and phased consumers against the evaluator's own statement
/// of its property chains.
void
_BinaryComparePropertyChains(const rigExec::RigExecRigEvaluator &evaluator,
                             const rigExec::RigExecBakedProgramImpl &program,
                             const _BinaryFile &file)
{
    std::vector<rigExec::RigExecBakedPropertyChainDesc> descs;
    std::string error;
    CHECK(
        rigExec::RigExecBakedDescribePropertyChains(evaluator, &descs, &error));
    CHECK(descs.size() == file.propertyChains.size());
    CHECK(program.propertyChains.size() == file.propertyChains.size());
    CHECK(program.propertyRecords.size() == file.phasedConsumers.size());
    CHECK(program.hasPropertyChains == !file.propertyChains.empty());
    std::set<std::string> targets, programTargets;
    for (const SdfPath &path : program.chainTargets) {
        programTargets.insert(path.GetString());
    }
    using Op = rigExec::fb::PropertyOp;
    const auto opOf =
        [](const rigExec::RigExecBakedPropertyChainDesc::Revision &r) {
            if (!r.opValid) {
                return Op::Invalid;
            }
            switch (r.op) {
            case RigExecPropertyOp::Add:
                return Op::Add;
            case RigExecPropertyOp::Multiply:
                return Op::Multiply;
            case RigExecPropertyOp::Clamp:
                return Op::Clamp;
            case RigExecPropertyOp::Remap:
                return Op::Remap;
            case RigExecPropertyOp::Blend:
                return Op::Blend;
            case RigExecPropertyOp::Curve:
                return Op::Curve;
            }
            return Op::Invalid;
        };
    const auto sameKeys =
        [](const std::vector<GfVec2f> &live,
           const std::vector<rigExec::RigExecWireVec2f> &wire) {
            if (live.size() != wire.size()) {
                return false;
            }
            for (size_t i = 0; i < live.size(); ++i) {
                if (!_BinaryEq(live[i][0], wire[i][0]) ||
                    !_BinaryEq(live[i][1], wire[i][1])) {
                    return false;
                }
            }
            return true;
        };
    size_t phased = 0;
    for (size_t c = 0; c < descs.size() && c < file.propertyChains.size();
         ++c) {
        const rigExec::RigExecBakedPropertyChainDesc &desc = descs[c];
        const rigExec::fb::RigExecWirePropertyChain &chain =
            file.propertyChains[c];
        CHECK(c < program.propertyChains.size());
        if (c >= program.propertyChains.size())
            continue;
        const auto &boundChain = program.propertyChains[c];
        CHECK(chain.versionBase == boundChain.versionBase);
        if (_binaryStats) {
            ++_binaryStats->propertyChains;
        }
        const std::string target = _BinarySlotName(file, chain.target);
        targets.insert(target);
        CHECK(target == desc.target.GetString());
        CHECK(target == boundChain.target.GetString());
        CHECK(chain.target < file.inputs.size() &&
              file.inputs[chain.target].chain() == int32_t(c));
        CHECK(uint8_t(chain.valueType) == uint8_t(desc.valueType));
        const bool matrix =
            desc.valueType ==
            rigExec::RigExecBakedPropertyChainDesc::ValueType::Matrix4d;
        CHECK(chain.revisions.size() == desc.revisions.size());
        CHECK(chain.revisions.size() == boundChain.revisions.size());
        for (size_t r = 0;
             r < chain.revisions.size() && r < desc.revisions.size(); ++r) {
            const auto &live = desc.revisions[r];
            const rigExec::fb::RigExecWirePropertyRevision &wire =
                chain.revisions[r];
            CHECK(r < boundChain.revisions.size());
            if (r >= boundChain.revisions.size())
                continue;
            const auto &bound = boundChain.revisions[r];
            CHECK(live.mover.GetString() == _BinaryText(file, wire.mover));
            CHECK(wire.op == opOf(live));
            _BinaryComparePropertyRead(live.enabled, wire.enabled.get(), file,
                                       bound.enabled);
            _BinaryComparePropertyRead(live.defaultWeight,
                                       wire.defaultWeight.get(), file,
                                       bound.defaultWeight);
            _BinaryComparePropertyRead(live.value, wire.value.get(), file,
                                       bound.value);
            _BinaryComparePropertyRead(matrix ? UsdAttribute() : live.minimum,
                                       wire.min.get(), file, bound.minimum);
            _BinaryComparePropertyRead(matrix ? UsdAttribute() : live.maximum,
                                       wire.max.get(), file, bound.maximum);
            if (live.weightObject.IsEmpty()) {
                CHECK(wire.envelope == -1);
            } else {
                CHECK(wire.envelope >= 0 && file.geometry &&
                      size_t(wire.envelope) <
                          file.geometry->weightObjects.size() &&
                      _BinaryText(
                          file,
                          file.geometry->weightObjects[size_t(wire.envelope)]
                              .path) == live.weightObject.GetString());
            }
            CHECK(sameKeys(live.keys, wire.keys));
            CHECK(live.hasTangentsAttr == wire.hasTangentsAttr);
            CHECK(sameKeys(live.tangents, wire.tangents));
        }
        for (const auto &p : desc.phased) {
            CHECK(phased < file.phasedConsumers.size());
            if (phased >= file.phasedConsumers.size()) {
                break;
            }
            const rigExec::fb::RigExecWirePhasedConsumer &wire =
                file.phasedConsumers[phased];
            CHECK(phased < program.propertyRecords.size());
            if (phased < program.propertyRecords.size()) {
                const auto &record = program.propertyRecords[phased];
                CHECK(wire.version == record.id);
                CHECK(wire.chain == record.chain);
                CHECK(wire.applied == record.applied);
                CHECK(_BinarySlotName(file, wire.consumer) ==
                      record.consumer.GetString());
            }
            CHECK(wire.chain == c);
            CHECK(_BinarySlotName(file, wire.consumer) ==
                  p.consumer.GetString());
            CHECK(wire.consumer < file.inputs.size() &&
                  file.inputs[wire.consumer].phased() == int32_t(phased));
            CHECK(uint8_t(wire.consumerType) == uint8_t(p.consumerType));
            CHECK(uint64_t(wire.applied) == uint64_t(p.applied));
            CHECK(wire.hops.size() == p.hops.size());
            for (size_t h = 0; h < wire.hops.size() && h < p.hops.size(); ++h) {
                CHECK(_BinarySlotName(file, wire.hops[h]) ==
                      p.hops[h].GetString());
            }
            ++phased;
        }
    }
    CHECK(phased == file.phasedConsumers.size());
    CHECK(targets == programTargets);
}

// -- The input list --------------------------------------------------------

/// Calls \p visit with every read the file holds, wherever it sits.
void
_BinaryForEachRead(const _BinaryFile &file,
                   const std::function<void(const _BinaryRead &)> &visit,
                   bool includeHeadMemo = true)
{
    const auto one = [&](const std::unique_ptr<_BinaryRead> &read) {
        if (read) {
            visit(*read);
        }
    };
    if (includeHeadMemo) {
        for (const auto &step : file.steps) {
            for (const auto &read : step.headInputReads)
                visit(read);
        }
    }
    if (file.pose) {
        const rigExec::fb::RigExecWireDomainPose &pose = *file.pose;
        for (const auto &ladder : pose.ladders) {
            one(ladder.restSpace);
            one(ladder.defaultSpace);
            one(ladder.posedSpace);
            one(ladder.parentSpace);
            one(ladder.parentDefaultSpace);
            one(ladder.avarDefaultSpace);
            one(ladder.posedDefaultSpace);
            one(ladder.rotationSign);
            for (const auto &read : ladder.restAvars) {
                visit(read);
            }
            for (const auto &read : ladder.defaultAvars) {
                visit(read);
            }
            one(ladder.rotationOrder);
        }
        for (const auto &interp : pose.poseInterpolators) {
            one(interp.enabled);
            for (const auto &read : interp.valueInputs) {
                visit(read);
            }
            one(interp.mask);
        }
        for (const auto &s : pose.solvers) {
            for (const auto *read : {&s.bend,
                                     &s.upperOffset,
                                     &s.lowerOffset,
                                     &s.stretch,
                                     &s.softness,
                                     &s.blendWeight,
                                     &s.preserveVolume,
                                     &s.midFollowWeight,
                                     &s.roll,
                                     &s.twist,
                                     &s.minLengthRatio,
                                     &s.twistTurns,
                                     &s.ribbonSampleCount,
                                     &s.ikSpace,
                                     &s.pin,
                                     &s.upperScale,
                                     &s.lowerScale,
                                     &s.softDistance,
                                     &s.limbTwist,
                                     &s.springBias,
                                     &s.springMaxReach}) {
                one(*read);
            }
            if (s.skeleton2d) {
                for (const auto &read : s.skeleton2d->channels)
                    visit(read);
                for (const auto &read : s.skeleton2d->selectorChannels)
                    visit(read);
            }
            for (const auto &read : s.jointGroupSelectors)
                visit(read);
        }
        for (const auto &c : pose.constraints) {
            for (const auto *read : {&c.enabled,
                                     &c.defaultWeight,
                                     &c.offset,
                                     &c.affectX,
                                     &c.affectY,
                                     &c.affectZ,
                                     &c.tX,
                                     &c.tY,
                                     &c.tZ,
                                     &c.rX,
                                     &c.rY,
                                     &c.rZ,
                                     &c.sX,
                                     &c.sY,
                                     &c.sZ,
                                     &c.aimVector,
                                     &c.upVector,
                                     &c.rotationOffset,
                                     &c.worldUpVector,
                                     &c.poleVector,
                                     &c.twistDegrees,
                                     &c.stretch}) {
                one(*read);
            }
            for (const auto &read : c.matchScalars)
                one(read);
            for (const auto &read : c.harmonicsScalars)
                one(read);
        }
        for (const auto &ac : pose.autoClavicles)
            for (const auto &read : ac.scalars)
                visit(read);
        for (const auto &sw : pose.spaceSwitches) {
            one(sw.active);
        }
        for (const auto &binding : pose.avarBindings) {
            one(binding.read);
        }
    }
    if (file.geometry) {
        const auto revision = [&](const rigExec::fb::RigExecWireRevision &r) {
            one(r.defaultWeight);
            if (includeHeadMemo)
                for (const auto *sites : {&r.leafSites, &r.layoutLeafSites})
                    for (const auto &site : *sites) {
                        one(site.read);
                        one(site.bodyWalk);
                    }
            for (const auto &channel : r.blendChannels) {
                one(channel.weightRead);
                for (const auto &sample : channel.samples) {
                    one(sample.activationRead);
                    one(sample.pointsRead);
                }
            }
        };
        for (const auto &chain : file.geometry->chains) {
            for (const auto &r : chain.revisions) {
                revision(r);
            }
            for (const auto &d : chain.derived) {
                if (d.revision) {
                    revision(*d.revision);
                }
            }
        }
        for (const auto &w : file.geometry->weightObjects) {
            for (const auto *read :
                 {&w.defaultWeight, &w.driver, &w.scale, &w.bias, &w.strength,
                  &w.invert, &w.falloffMin, &w.falloffMax, &w.scaleXPos,
                  &w.scaleYPos, &w.scaleZPos, &w.scaleXNeg, &w.scaleYNeg,
                  &w.scaleZNeg, &w.scaleX, &w.scaleY, &w.scaleZ, &w.extentU,
                  &w.extentV}) {
                one(*read);
            }
        }
        for (const auto &row : file.geometry->pathReads) {
            one(row.read);
        }
        for (const auto &field : file.geometry->weightFields)
            for (const auto &read : field.scalarReads)
                visit(read);
    }
    for (const auto &chain : file.propertyChains) {
        for (const auto &r : chain.revisions) {
            for (const auto *read :
                 {&r.enabled, &r.defaultWeight, &r.value, &r.min, &r.max}) {
                one(*read);
            }
        }
    }
}

bool
_BinarySameRead(const _BinaryRead &a, const _BinaryRead &b)
{
    return a.tag == b.tag && a.mode == b.mode && a.flags == b.flags &&
           a.overrideIndex == b.overrideIndex && a.constant == b.constant &&
           a.walk == b.walk && a.selected == b.selected &&
           a.propertyCandidates == b.propertyCandidates &&
           a.doubleCandidates == b.doubleCandidates &&
           a.rawFallbackSlot == b.rawFallbackSlot &&
           a.sampleTime == b.sampleTime;
}

/// Every override number the program registered lies on exactly one Baked
/// read, whose walk holds every property the program lists for it; no
/// other read carries one.
void
_BinaryCheckOverrides(const rigExec::RigExecBakedProgramImpl &program,
                      const _BinaryFile &file)
{
    const size_t count = program.overridden.size();
    CHECK(file.pose && file.pose->overrideCount == count);
    std::vector<const _BinaryRead *> holder(count, nullptr);
    std::vector<size_t> held(count, 0);
    size_t stray = 0;
    _BinaryForEachRead(
        file,
        [&](const _BinaryRead &read) {
            if (read.overrideIndex < 0) {
                return;
            }
            if (read.mode != rigExec::fb::ReadMode::Baked ||
                size_t(read.overrideIndex) >= count) {
                ++stray;
                return;
            }
            ++held[size_t(read.overrideIndex)];
            holder[size_t(read.overrideIndex)] = &read;
        },
        false);
    CHECK(stray == 0);
    size_t once = 0;
    for (size_t n = 0; n < count; ++n) {
        once += held[n] == 1 ? 1 : 0;
    }
    CHECK(once == count);
    // Memo copies retain the complete owning route. They are not additional
    // registrations and cannot substitute another version or time policy.
    _BinaryForEachRead(file, [&](const _BinaryRead &read) {
        if (read.overrideIndex < 0)
            return;
        CHECK(size_t(read.overrideIndex) < count);
        if (size_t(read.overrideIndex) < count &&
            holder[size_t(read.overrideIndex)])
            CHECK(_BinarySameRead(read, *holder[size_t(read.overrideIndex)]));
    });
    for (const auto &entry : program.overridableInputs) {
        const std::string path = entry.first.GetString();
        for (const int number : entry.second) {
            CHECK(number >= 0 && size_t(number) < count &&
                  holder[size_t(number)]);
            if (number < 0 || size_t(number) >= count ||
                !holder[size_t(number)]) {
                continue;
            }
            bool onWalk = false;
            for (const uint32_t slot : holder[size_t(number)]->walk) {
                onWalk = onWalk || _BinarySlotName(file, slot) == path;
            }
            CHECK(onWalk);
        }
    }
    if (_binaryStats) {
        _binaryStats->overrideNumbers += count;
    }
}

struct _BinaryArrayOwner {
    rigExec::fb::InputTag tag = rigExec::fb::InputTag::FloatArray;
    bool atTime = false;
    std::set<std::string> owners;
};

// Build this inventory from the native compiled rig and source attributes, never
// from the serialized array/live table being judged. Multiple sites may
// share storage; a current reader wins over Default readers. Public upstream
// admission then supplies the evaluator's explicit physical-slot policy.
std::map<std::string, _BinaryArrayOwner>
_BinaryArrayOwners(const rigExec::RigExecRigEvaluator &evaluator,
                   const rigExec::RigExecBakedProgramImpl &program,
                   const _BinaryFile &file)
{
    using Tag = rigExec::fb::InputTag;
    std::map<std::string, _BinaryArrayOwner> owners;
    std::map<std::string, uint32_t> slots;
    for (size_t s = 0; s < file.inputs.size(); ++s) {
        CHECK(slots.emplace(_BinarySlotName(file, uint32_t(s)), uint32_t(s))
                  .second);
    }
    const auto add = [&](const SdfPath &path, bool atTime,
                         const std::string &owner, bool required = true) {
        const auto attribute = program.stage->GetAttributeAtPath(path);
        if (!attribute || !attribute.GetTypeName().IsArray())
            return;
        bool known = false;
        Tag tag = Tag::FloatArray;
        for (Tag candidate :
             {Tag::IntArray, Tag::FloatArray, Tag::DoubleArray, Tag::Vec2fArray,
              Tag::Vec3fArray, Tag::Vec3dArray, Tag::Matrix4dArray,
              Tag::TokenArray, Tag::BoolArray}) {
            if (_BinaryHoldsArray(attribute, candidate)) {
                tag = candidate;
                known = true;
                break;
            }
        }
        CHECK(known);
        if (!known)
            return;
        auto [it, inserted] =
            owners.emplace(path.GetString(), _BinaryArrayOwner{});
        if (!inserted)
            CHECK(it->second.tag == tag);
        it->second.tag = tag;
        it->second.atTime = it->second.atTime || atTime;
        it->second.owners.insert(owner);
        const auto found = slots.find(path.GetString());
        if (required)
            CHECK(found != slots.end());
        if (found != slots.end())
            CHECK(file.inputs[found->second].type() == tag);
    };
    const auto keys = [&](const rigExec::RigExecBakedPathLeaves &leaves,
                          const std::string &owner) {
        for (const auto &key : leaves.decl.keys) {
            if (!rigExec::RigExecFormatIsArrayTag(_BinaryLeafTag(key, program)))
                continue;
            std::set<SdfPath> visited;
            auto a = program.stage->GetAttributeAtPath(key.path);
            while (a && visited.insert(a.GetPath()).second) {
                add(a.GetPath(),
                    key.time == rigExec::RigExecRevisionLeafTime::AtTime,
                    owner);
                if (key.flavour !=
                        rigExec::RigExecRevisionLeafFlavour::Resolved &&
                    key.flavour !=
                        rigExec::RigExecRevisionLeafFlavour::ResolvedOnly)
                    break;
                SdfPathVector targets;
                a.GetConnections(&targets);
                a = targets.size() == 1
                        ? program.stage->GetAttributeAtPath(targets.front())
                        : UsdAttribute();
            }
        }
    };
    for (size_t c = 0; c < program.chains.size(); ++c) {
        const auto &chain = program.chains[c];
        VtVec3fArray points;
        if (chain.baseQuery.IsValid() &&
            chain.baseQuery.Get(&points, RigExecTimeCodeOf(file.bakeTime)))
            add(chain.baseQuery.GetAttribute().GetPath(), true, "chain base");
        for (const auto &revision : chain.revisions)
            keys(revision.leaves, "revision " + revision.moverPath.GetString());
        for (const auto &derived : chain.derived) {
            keys(derived.revision.leaves,
                 "derived " + derived.target.GetString());
            if (!derived.matrixTarget && derived.baseQuery.IsValid())
                add(derived.baseQuery.GetAttribute().GetPath(), true,
                    "derived base");
        }
    }
    std::set<uint32_t> fieldRefs;
    for (const auto &step : program.steps)
        for (uint32_t id : step.bindingLeaves) {
            if (id < program.leafRefs.size())
                continue;
            const size_t index = size_t(id) - program.leafRefs.size();
            CHECK(index < program.pathLeafRefs.size());
            if (index < program.pathLeafRefs.size() &&
                program.pathLeafRefs[index].owner ==
                    rigExec::RigExecBakedPathLeafOwner::WeightField)
                fieldRefs.insert(uint32_t(index));
        }
    for (uint32_t index : fieldRefs) {
        const auto &ref = program.pathLeafRefs[index];
        const auto *leaves = rigExec::RigExecBakedPathLeavesOf(program, ref);
        CHECK(leaves && ref.key < leaves->decl.keys.size());
        if (leaves && ref.key < leaves->decl.keys.size()) {
            const auto &key = leaves->decl.keys[ref.key];
            add(key.path, key.time == rigExec::RigExecRevisionLeafTime::AtTime,
                "oracle raw declaration");
        }
    }
    std::set<int> fieldObjects;
    for (const auto &field : program.weightFields)
        fieldObjects.insert(field.objects.begin(), field.objects.end());
    for (size_t index = 0; index < program.weightObjects.size(); ++index) {
        const auto &object = program.weightObjects[index];
        keys(object.pointLeaves, "packet points " + object.path.GetString());
        for (const char *name : {"rigExec:values", "rigExec:indices"})
            add(object.path.AppendProperty(TfToken(name)), false,
                "painted " + object.path.GetString());
        // The reference oracle canonicalizes singleton prim targets to .points.
        const auto &facts = object.fieldFacts;
        const auto prim = program.stage->GetPrimAtPath(object.path);
        if (fieldObjects.count(int(index)) && facts.phaseError.empty() &&
            (object.type == "RigExecSphereWeight" ||
             object.type == "RigExecPlaneWeight" ||
             object.type == "RigExecCurveWeight")) {
            for (const char *name : {"rigExec:sampleSource",
                                     "rigExec:weightTarget", "rigExec:curve"}) {
                if (std::string(name) == "rigExec:curve" &&
                    object.type != "RigExecCurveWeight")
                    continue;
                if (std::string(name) != "rigExec:curve" &&
                    facts.samplesInFlight)
                    continue;
                SdfPathVector targets;
                if (prim) {
                    const auto relation = prim.GetRelationship(TfToken(name));
                    if (relation)
                        relation.GetTargets(&targets);
                }
                if (targets.size() == 1) {
                    const auto p =
                        rigExec::evaluatorDetail::_ResolveGeometryInput(
                            program.stage, targets.front());
                    if (_BinaryHoldsArray(program.stage->GetAttributeAtPath(p),
                                          Tag::Vec3fArray))
                        add(p, true,
                            "oracle relationship " + object.path.GetString());
                }
            }
        }
    }
    for (const auto &arrays : program.constraintArrays) {
        if (!arrays.prim)
            continue;
        for (const char *name :
             {"inputs:sourceWeights", "inputs:translationOffsets",
              "inputs:rotationOffsets", "inputs:poleVectorWeights"})
            add(arrays.prim.GetPath().AppendProperty(TfToken(name)), true,
                "constraint raw arrays");
    }
    for (const auto &leaf : program.GetProviderProgram().sampled)
        add(leaf.attribute, true, "provider raw leaf");
    for (const auto &read : program.crossDomainReads) {
        if (read.rawLeaf >= 0)
            add(program.headLeaves[size_t(read.rawLeaf)].path, true,
                "cross-domain raw fallback");
    }
    for (const auto &step : program.steps) {
        for (uint32_t id : step.leaves) {
            CHECK(id < program.headLeaves.size());
            if (id >= program.headLeaves.size())
                continue;
            const auto &leaf = program.headLeaves[id];
            if (leaf.typeMatches &&
                leaf.type != rigExec::RigExecBakedHeadValueType::Vec2fArray)
                add(leaf.path, true, "raw op memo");
        }
    }
    for (const auto &row :
         rigExec::RigExecBakedUpstreamAdmissibleArrays(evaluator)) {
        add(row.path,
            row.time != rigExec::RigExecUpstreamArrayRow::Time::AtDefault,
            "public upstream array");
        const auto found = owners.find(row.path.GetString());
        if (found != owners.end())
            found->second.atTime =
                row.time != rigExec::RigExecUpstreamArrayRow::Time::AtDefault;
    }
    return owners;
}

/// Every slot is listed, typed as its attribute, flagged as its attribute
/// reads at the bake time, and holds that typed Get's value bit for bit
/// (a token by text), or the type's zero when the Get fails. An array slot
/// holds its attribute's array at the bake time where a site reads it at
/// the time, else at Default, an empty one where the Get fails.
void
_BinaryCheckDefaults(const rigExec::RigExecRigEvaluator &evaluator,
                     const rigExec::RigExecBakedProgramImpl &program,
                     const _BinaryFile &file)
{
    using Tag = rigExec::fb::InputTag;
    using Flags = rigExec::fb::InputSlotFlags;
    const UsdTimeCode time = RigExecTimeCodeOf(file.bakeTime);
    CHECK(file.listedInputs <= file.inputs.size());
    const auto owners = _BinaryArrayOwners(evaluator, program, file);
    const auto &stage = program.stage;
    for (size_t s = 0; s < file.inputs.size(); ++s) {
        const rigExec::fb::InputSlot &slot = file.inputs[s];
        const std::string name = _BinaryText(file, slot.name());
        const UsdAttribute a = stage->GetAttributeAtPath(SdfPath(name));
        CHECK(a);
        CHECK(slot.value() < file.values.size());
        if (!a || slot.value() >= file.values.size()) {
            continue;
        }
        const rigExec::fb::RigExecWireValue &value = file.values[slot.value()];
        CHECK(value.tag == slot.type());
        CHECK(((slot.flags() & uint8_t(Flags::Listed)) != 0) ==
              (s < file.listedInputs));
        const bool animated =
            a.ValueMightBeTimeVarying() || a.GetNumTimeSamples() > 0;
        CHECK(animated == ((slot.flags() & uint8_t(Flags::Animated)) != 0));
        const TfType type = a.GetTypeName().GetType();
        bool has = false, same = false;
        if (rigExec::RigExecFormatIsArrayTag(slot.type())) {
            CHECK(_BinaryHoldsArray(a, slot.type()));
            const auto owner = owners.find(name);
            if (owner == owners.end())
                std::printf("  array input has no native owner: %s\n",
                            name.c_str());
            CHECK(owner != owners.end());
            if (owner != owners.end())
                CHECK(owner->second.tag == slot.type() &&
                      !owner->second.owners.empty());
            std::string want, got;
            has =
                _BinaryStageArray(a, slot.type(),
                                  owner != owners.end() && owner->second.atTime
                                      ? time
                                      : UsdTimeCode::Default(),
                                  &want);
            same = _BinaryArrayBytes(file, value, &got) && got == want;
            if (_binaryStats) {
                ++_binaryStats->arrayInputs;
            }
        }
        switch (slot.type()) {
        case Tag::Double: {
            double v = 0.0;
            CHECK(type == TfType::Find<double>());
            has = a.Get(&v, time);
            same = value.bits == (has ? _BinaryBits(v) : 0);
            break;
        }
        case Tag::Float: {
            float v = 0.0f;
            CHECK(type == TfType::Find<float>());
            has = a.Get(&v, time);
            same = value.bits == (has ? _BinaryBits(v) : 0);
            break;
        }
        case Tag::Bool: {
            bool v = false;
            CHECK(type == TfType::Find<bool>());
            has = a.Get(&v, time);
            same = value.bits == (has && v ? 1u : 0u);
            break;
        }
        case Tag::Int: {
            int v = 0;
            CHECK(type == TfType::Find<int>());
            has = a.Get(&v, time);
            same = value.bits == (has ? uint64_t(uint32_t(v)) : 0);
            break;
        }
        case Tag::Token: {
            TfToken v;
            CHECK(type == TfType::Find<TfToken>());
            has = a.Get(&v, time);
            same = has ? value.bits <= 0xffffffffull &&
                             _BinaryText(file, uint32_t(value.bits)) ==
                                 v.GetString()
                       : value.bits == 0;
            break;
        }
        case Tag::Matrix4d: {
            GfMatrix4d v(1.0);
            CHECK(type == TfType::Find<GfMatrix4d>());
            has = a.Get(&v, time);
            if (has) {
                same = _BinaryConstantIs(value, v, file);
            } else {
                same = value.matrix &&
                       *value.matrix == rigExec::RigExecWireMatrix4d{};
            }
            break;
        }
        case Tag::Vec3d: {
            GfVec3d v(0.0);
            CHECK(type == TfType::Find<GfVec3d>());
            has = a.Get(&v, time);
            same = value.vec3d &&
                   (has ? _BinaryConstantIs(value, v, file)
                        : *value.vec3d == rigExec::RigExecWireVec3d{});
            break;
        }
        case Tag::Vec3f: {
            GfVec3f v(0.0f);
            CHECK(type == TfType::Find<GfVec3f>());
            has = a.Get(&v, time);
            same = value.vec3f &&
                   (has ? _BinaryEq(v[0], (*value.vec3f)[0]) &&
                              _BinaryEq(v[1], (*value.vec3f)[1]) &&
                              _BinaryEq(v[2], (*value.vec3f)[2])
                        : *value.vec3f == rigExec::RigExecWireVec3f{});
            break;
        }
        case Tag::Vec3i: {
            GfVec3i v(0);
            CHECK(type == TfType::Find<GfVec3i>());
            has = a.Get(&v, time);
            same =
                value.vec3i &&
                (has ? v[0] == (*value.vec3i)[0] && v[1] == (*value.vec3i)[1] &&
                           v[2] == (*value.vec3i)[2]
                     : *value.vec3i == rigExec::RigExecWireVec3i{});
            break;
        }
        default:
            break;
        }
        CHECK(has == ((slot.flags() & uint8_t(Flags::HasValue)) != 0));
        if (!same) {
            std::printf("  default of %s differs from its value at %g\n",
                        name.c_str(), RigExecTicksToTimeCode(file.bakeTime));
        }
        CHECK(same);
        if (_binaryStats) {
            ++_binaryStats->defaults;
        }
    }
}

/// Opens \p bytes and compares the file with the live program of
/// \p evaluator -- the program the bake ran, still holding that run -- for
/// every table, the static data, the path reads, the property chains and
/// the input list. Returns the opened file, null when it does not open.
std::unique_ptr<_BinaryFile>
_BinaryCompareProgram(rigExec::RigExecRigEvaluator &evaluator,
                      const std::vector<uint8_t> &bytes,
                      const std::string &fixture,
                      _BinaryCompareStats *stats = nullptr)
{
    const rigExec::RigExecBakedProgram *baked = evaluator.GetBakedProgram();
    CHECK(baked);
    if (!baked) {
        return nullptr;
    }
    const rigExec::RigExecBakedProgramImpl &program =
        rigExec::RigExecBakedProgramAccess::StepGraph(*baked);
    std::unique_ptr<_BinaryFile> opened;
    std::string error;
    CHECK(rigExec::RigExecFormatOpen(bytes.data(), bytes.size(), &opened,
                                     &error));
    if (!opened) {
        std::printf("  %s does not open: %s\n", fixture.c_str(), error.c_str());
        return nullptr;
    }
    const _BinaryFile &file = *opened;
    _BinaryCompareStats local;
    _binaryStats = stats ? stats : &local;
    _binaryProgram = &program;
    CHECK(file.formatVersion == rigExec::RigExecFormatVersion);
    CHECK(_BinaryText(file, file.rig) == evaluator.GetRigPath().GetString());
    CHECK(file.slotMeta && file.constants && file.clustering && file.cones &&
          file.pose && file.geometry);
    if (file.slotMeta) {
        _BinaryCompareSlotMeta(program, *file.slotMeta, file);
    }
    if (file.constants) {
        _BinaryCompareConstants(program, *file.constants, file);
    }
    _BinaryCompareSteps(program, file);
    if (file.clustering) {
        _BinaryCompareClustering(program, *file.clustering);
    }
    if (file.cones) {
        _BinaryCompareCones(program, *file.cones);
    }
    if (file.pose) {
        _BinaryCompareDomainPose(program, *file.pose, file);
    }
    if (file.geometry) {
        _BinaryCompareDomainGeometry(evaluator, program, *file.geometry, file);
    }
    CHECK(file.providerProgram);
    if (file.providerProgram) {
        CHECK(program.GetProviderProgram().sampled.size() ==
              file.providerProgram->sampled.size());
        for (size_t i = 0; i < program.GetProviderProgram().sampled.size() &&
                           i < file.providerProgram->sampled.size();
             ++i) {
            const auto &live = program.GetProviderProgram().sampled[i];
            const auto &wire = file.providerProgram->sampled[i];
            CHECK(live.attribute.GetString() == wire.path &&
                  wire.computation.empty() && live.value == wire.value);
            const auto a = program.stage->GetAttributeAtPath(live.attribute);
            CHECK((wire.inputSlot >= 0) == bool(a));
            if (wire.inputSlot >= 0 && a)
                CHECK(_BinarySlotName(file, uint32_t(wire.inputSlot)) ==
                      a.GetPath().GetString());
        }
    }
    CHECK(program.crossDomainReads.size() == file.crossDomainReads.size());
    for (size_t i = 0; i < program.crossDomainReads.size() &&
                       i < file.crossDomainReads.size();
         ++i) {
        const auto &live = program.crossDomainReads[i];
        const auto &wire = file.crossDomainReads[i];
        CHECK(uint8_t(live.kind) == uint8_t(wire.kind));
        CHECK(live.consumer.GetString() == _BinaryText(file, wire.consumer));
        CHECK(live.source.GetString() == _BinaryText(file, wire.source));
        CHECK(live.reader.GetString() == _BinaryText(file, wire.reader));
        _BinaryComparePhase(live.phase, wire.phase, file);
        CHECK(live.element == wire.element && live.provider == wire.provider &&
              live.spaceValue == wire.spaceValue);
        CHECK(live.propertyChain == wire.propertyChain &&
              live.propertyVersion == wire.propertyVersion);
        CHECK(live.baseFrame == wire.baseFrame &&
              live.finalPoints == wire.finalPoints &&
              live.unavailable == wire.unavailable);
        _BinaryCheckEqual(live.frames, wire.frames);
        CHECK(live.points.size() == wire.points.size());
        for (size_t p = 0; p < live.points.size() && p < wire.points.size();
             ++p)
            CHECK(live.points[p].chain == wire.points[p].first &&
                  live.points[p].version == wire.points[p].second);
        CHECK((wire.rawSlot >= 0) == (live.rawLeaf >= 0));
        if (live.rawLeaf >= 0 && wire.rawSlot >= 0)
            CHECK(_BinarySlotName(file, uint32_t(wire.rawSlot)) ==
                  program.headLeaves[size_t(live.rawLeaf)].path.GetString());
    }
    _BinaryComparePathReads(program, file, fixture);
    _BinaryComparePropertyChains(evaluator, program, file);
    _BinaryCheckOverrides(program, file);
    _BinaryCheckDefaults(evaluator, program, file);
    _binaryStats = nullptr;
    _binaryProgram = nullptr;
    return opened;
}

} // namespace
