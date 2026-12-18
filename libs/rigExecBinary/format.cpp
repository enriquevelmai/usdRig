#include "rigExecBinary/transport.h"
// The .rigexec FlatBuffer: Open refuses, bounds, verifies, unpacks and
// validates; Write validates and packs; the validator holds every rule a
// file must satisfy that the file alone can decide.
#include "rigExecBinary/format.h"
#include "rigExecBinary/manifest.h"

#include "rigExecBinary/stepGraph.h"
#include "rigExecGraph/providerInputs.h"
#include "rigExecGraph/providerRecords.h"
#include "rigExecMath/affineFrameKernel.h"
#include "rigExecMath/conditionalTableKernel.h"
#include "rigExecMath/harmonicsKernel.h"
#include "rigExecMath/mlpKernel.h"
#include "rigExecMath/realConvert.h"
#include "rigExecMath/skeleton2dKernel.h"
#include "rigExecSchema/schemaNames.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <new>
#include <map>
#include <set>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rigExec {
namespace {

using fb::InputTag;
using fb::PathKind;
using fb::ReadMode;
using fb::RigExecWireFile;
using fb::RigExecWireInput;

/// The buffer Open verifies from: 16-byte aligned whatever the caller's
/// bytes were, so the verifier's alignment checks and the nested buffers'
/// force_align hold.
struct alignas(16) _AlignedBlock {
    uint8_t bytes[16];
};

/// Table nesting the verifier and the bounding walk admit.
constexpr unsigned _MaxDepth = 64;

/// The verifier limits for a buffer of \p size bytes. A large rig holds a
/// few hundred thousand tables (one per read); an unshared table costs at
/// least 8 bytes (its vtable offset and the offset naming it), so a table
/// count past size / 8 means shared tables. The nested presentation is
/// verified by the validator, after the bounding walk.
flatbuffers::Verifier::Options
_VerifierOptions(size_t size)
{
    flatbuffers::Verifier::Options options;
    options.max_depth = _MaxDepth;
    options.max_tables =
        flatbuffers::uoffset_t(std::min<size_t>(size / 8 + 1, size_t(1) << 26));
    options.check_alignment = true;
    options.check_nested_flatbuffers = false;
    options.max_size = FLATBUFFERS_MAX_BUFFER_SIZE;
    return options;
}

/// Bounds the work the verifier and the object API do on a buffer before
/// either reads it. Every table, vector and string a field reaches is
/// charged its bytes (a table its vtable's object size, at least 4), once
/// per reference, and the charges may not exceed the buffer: Write never
/// shares or overlaps objects, so its buffers always fit, while offsets
/// that share or overlap objects would make UnPack copy them once per
/// reference, without bound. Field types come from the generated type
/// tables; every read is bounds-checked first, so the walk is safe on
/// unverified bytes and stops after at most size / 4 objects.
class _Budget {
public:
    _Budget(const uint8_t *buffer, size_t size)
        : _buffer(buffer), _size(size), _left(size)
    {
    }

    /// Walks the root table of type \p type.
    bool Root(const flatbuffers::TypeTable *type)
    {
        size_t root = 0;
        return _Target(0, &root) && _Table(root, type, 1);
    }

private:
    template <class T> bool _Load(size_t at, T *value) const
    {
        if (at > _size || _size - at < sizeof(T)) {
            return false;
        }
        std::memcpy(value, _buffer + at, sizeof(T));
        *value = flatbuffers::EndianScalar(*value);
        return true;
    }

    bool _Charge(size_t bytes)
    {
        if (bytes > _left) {
            return false;
        }
        _left -= bytes;
        return true;
    }

    /// The object the offset stored at \p at names, under the verifier's
    /// offset rules (non-zero, below 2^31, inside the buffer).
    bool _Target(size_t at, size_t *target) const
    {
        uint32_t offset = 0;
        if (!_Load(at, &offset) || offset == 0 || offset > 0x7fffffffu) {
            return false;
        }
        *target = at + offset;
        return *target < _size;
    }

    bool _String(size_t at)
    {
        uint32_t length = 0;
        if (!_Load(at, &length) || length >= _size - at - 4) {
            return false;
        }
        return _Charge(4 + size_t(length) + 1);
    }

    bool _Vector(size_t at, size_t elementSize, uint32_t *count)
    {
        if (!_Load(at, count) || *count > (_size - at - 4) / elementSize) {
            return false;
        }
        return _Charge(4 + size_t(*count) * elementSize);
    }

    static size_t _ElementSize(flatbuffers::ElementaryType type,
                               const flatbuffers::TypeTable *ref)
    {
        switch (type) {
        case flatbuffers::ET_SHORT:
        case flatbuffers::ET_USHORT:
            return 2;
        case flatbuffers::ET_INT:
        case flatbuffers::ET_UINT:
        case flatbuffers::ET_FLOAT:
        case flatbuffers::ET_STRING:
            return 4;
        case flatbuffers::ET_LONG:
        case flatbuffers::ET_ULONG:
        case flatbuffers::ET_DOUBLE:
            return 8;
        case flatbuffers::ET_SEQUENCE:
            // A struct's type table ends its offsets with its size; tables
            // are stored by offset.
            return ref->st == flatbuffers::ST_STRUCT
                       ? size_t(ref->values[ref->num_elems])
                       : 4;
        default:
            return 1;
        }
    }

    bool _Table(size_t at, const flatbuffers::TypeTable *type, unsigned depth)
    {
        int32_t back = 0;
        uint16_t vtableSize = 0, objectSize = 0;
        if (depth > _MaxDepth || !_Load(at, &back)) {
            return false;
        }
        const int64_t vtable = int64_t(at) - int64_t(back);
        if (vtable < 0 || !_Load(size_t(vtable), &vtableSize) ||
            !_Load(size_t(vtable) + 2, &objectSize) ||
            !_Charge(std::max<size_t>(objectSize, 4))) {
            return false;
        }
        for (size_t i = 0; i < type->num_elems; ++i) {
            const flatbuffers::TypeCode code = type->type_codes[i];
            const auto base = flatbuffers::ElementaryType(code.base_type);
            const flatbuffers::TypeTable *ref =
                code.sequence_ref >= 0 ? type->type_refs[code.sequence_ref]()
                                       : nullptr;
            const bool isString = base == flatbuffers::ET_STRING;
            const bool isTable = base == flatbuffers::ET_SEQUENCE &&
                                 ref->st == flatbuffers::ST_TABLE;
            if (base == flatbuffers::ET_SEQUENCE &&
                ref->st == flatbuffers::ST_UNION) {
                return false; // the schema has none
            }
            if (!code.is_repeating && !isString && !isTable) {
                continue; // an inline scalar or struct
            }
            // The field's vtable entry; past the vtable or 0 means absent.
            const size_t entry = 4 + 2 * i;
            uint16_t field = 0;
            if (entry + 2 > vtableSize) {
                continue;
            }
            if (!_Load(size_t(vtable) + entry, &field)) {
                return false;
            }
            if (field == 0) {
                continue;
            }
            size_t target = 0;
            if (!_Target(at + field, &target)) {
                return false;
            }
            if (!code.is_repeating) {
                if (isString ? !_String(target)
                             : !_Table(target, ref, depth + 1)) {
                    return false;
                }
                continue;
            }
            uint32_t count = 0;
            if (!_Vector(target, _ElementSize(base, ref), &count)) {
                return false;
            }
            if (!isString && !isTable) {
                continue;
            }
            for (uint32_t k = 0; k < count; ++k) {
                size_t element = 0;
                if (!_Target(target + 4 + 4 * size_t(k), &element) ||
                    (isString ? !_String(element)
                              : !_Table(element, ref, depth + 1))) {
                    return false;
                }
            }
        }
        return true;
    }

    const uint8_t *_buffer;
    size_t _size;
    size_t _left;
};

bool
_Fail(std::string *error, std::string what)
{
    if (error) {
        *error = std::move(what);
    }
    return false;
}

std::string
_N(size_t value)
{
    return std::to_string(value);
}

std::string
_At(const std::string &row, const char *field, long index = -1)
{
    std::string out = row;
    if (field && *field) {
        out += '.';
        out += field;
    }
    if (index >= 0) {
        out += '[' + std::to_string(index) + ']';
    }
    return out;
}

// Path-id roles: which kinds of node a field may name.
constexpr unsigned _Zero = 1u << 0; // 0, "none"
constexpr unsigned _Prim = 1u << 1;
constexpr unsigned _Property = 1u << 2;
constexpr unsigned _Token = 1u << 3;
constexpr unsigned _AnyPath = _Zero | _Prim | _Property | _Token;
constexpr unsigned _TokenOrZero = _Zero | _Token;
constexpr unsigned _PrimOrZero = _Zero | _Prim;

// Read modes a site admits.
constexpr unsigned _Baked = 1u << unsigned(ReadMode::Baked);
constexpr unsigned _Resolved = 1u << unsigned(ReadMode::Resolved);
constexpr unsigned _Pinned = 1u << unsigned(ReadMode::Pinned);
constexpr unsigned _Raw = 1u << unsigned(ReadMode::Raw);
constexpr unsigned _AnyMode = 0xfu;

/// Any scalar tag, for a read whose type the site does not fix.
constexpr int _AnyTag = -1;
/// Any array tag, for an array read whose element type the site does not
/// fix.
constexpr int _AnyArrayTag = -2;

uint8_t
_Flags(fb::InputReadFlags flag)
{
    return uint8_t(flag);
}

/// The tag of a property chain revision's value, min and max reads: a
/// double chain is computed in float.
InputTag
_ChainReadTag(fb::PropertyValueType type)
{
    switch (type) {
    case fb::PropertyValueType::Matrix4d:
        return InputTag::Matrix4d;
    case fb::PropertyValueType::Vec3f:
        return InputTag::Vec3f;
    default:
        return InputTag::Float;
    }
}

/// The tag of a property chain's target slot: the value type itself.
InputTag
_ChainTargetTag(fb::PropertyValueType type)
{
    switch (type) {
    case fb::PropertyValueType::Double:
        return InputTag::Double;
    case fb::PropertyValueType::Matrix4d:
        return InputTag::Matrix4d;
    case fb::PropertyValueType::Vec3f:
        return InputTag::Vec3f;
    default:
        return InputTag::Float;
    }
}

bool
_IsScalar(fb::PropertyValueType type)
{
    return type == fb::PropertyValueType::Float ||
           type == fb::PropertyValueType::Double;
}

/// An input tag's name in the refusals: the scalar's type, or the array's
/// element type and "[]".
const char *
_TagName(fb::InputTag tag)
{
    switch (tag) {
    case fb::InputTag::Double:
        return "double";
    case fb::InputTag::Float:
        return "float";
    case fb::InputTag::Bool:
        return "bool";
    case fb::InputTag::Int:
        return "int";
    case fb::InputTag::Matrix4d:
        return "matrix4d";
    case fb::InputTag::Token:
        return "token";
    case fb::InputTag::Vec3d:
        return "vec3d";
    case fb::InputTag::Vec3f:
        return "vec3f";
    case fb::InputTag::IntArray:
        return "int[]";
    case fb::InputTag::FloatArray:
        return "float[]";
    case fb::InputTag::DoubleArray:
        return "double[]";
    case fb::InputTag::Vec2fArray:
        return "float2[]";
    case fb::InputTag::Vec3fArray:
        return "float3[]";
    }
    return "unknown";
}

/// The PathValue tag of a static value of array input tag \p tag.
fb::PathTag
_PathArrayTag(fb::InputTag tag)
{
    switch (tag) {
    case fb::InputTag::IntArray:
        return fb::PathTag::IntArray;
    case fb::InputTag::FloatArray:
        return fb::PathTag::FloatArray;
    case fb::InputTag::DoubleArray:
        return fb::PathTag::DoubleArray;
    case fb::InputTag::Vec2fArray:
        return fb::PathTag::Vec2fArray;
    case fb::InputTag::Vec3fArray:
        return fb::PathTag::Vec3fArray;
    default:
        return fb::PathTag::Absent;
    }
}

/// Whether \p index names an entry of \p table.
template <class Table>
bool
_Has(const Table &table, int64_t index)
{
    return index >= 0 && uint64_t(index) < uint64_t(table.size());
}

// The category a solver's descriptor key names: RigExecBakedOpOriginKind::
// Solve, the identity its op nodes keep.
constexpr int _kSolveCategory = 1;
// The step rules, the step labels and the step graph's domain names cover
// every kind and domain up to these; an appended one needs its own.
static_assert(fb::StepKind::MAX == fb::StepKind::OpChainTail &&
                  fb::SlotDomain::MAX == fb::SlotDomain::OpGroupValue,
              "a step kind or slot domain was appended: give it its rules");
// The array tags and sources are frozen; the runtime mirrors the numbers.
static_assert(uint8_t(fb::InputTag::IntArray) == 8 &&
                  uint8_t(fb::InputTag::FloatArray) == 9 &&
                  uint8_t(fb::InputTag::DoubleArray) == 10 &&
                  uint8_t(fb::InputTag::Vec2fArray) == 11 &&
                  uint8_t(fb::InputTag::Vec3fArray) == 12 &&
                  fb::InputTag::MAX == fb::InputTag::Vec3i,
              "the array input tags are frozen");

/// Per op node: the property chain and part (1 to its revision count) it
/// runs, found from the chain version above the base its value is stored
/// in, or SIZE_MAX for a node that runs no property revision.
struct _PropertyNodeParts {
    std::vector<size_t> chain, part;

    explicit _PropertyNodeParts(const RigExecWireFile &file)
    {
        const size_t nodes = file.opGraph ? file.opGraph->nodes.size() : 0;
        chain.assign(nodes, SIZE_MAX);
        part.assign(nodes, SIZE_MAX);
        if (!nodes)
            return;
        std::vector<std::pair<uint64_t, size_t>> firstVersion;
        for (size_t c = 0; c < file.propertyChains.size(); ++c)
            firstVersion.emplace_back(
                uint64_t(file.propertyChains[c].versionBase) + 1, c);
        std::sort(firstVersion.begin(), firstVersion.end());
        for (const auto &output : file.opGraph->hostOutputs) {
            if (!output || output->node >= nodes || output->target != 0)
                continue;
            auto at = std::upper_bound(
                firstVersion.begin(), firstVersion.end(),
                std::make_pair(uint64_t(output->object), SIZE_MAX));
            if (at == firstVersion.begin())
                continue;
            --at;
            const size_t c = at->second;
            const uint64_t k = uint64_t(output->object) - at->first + 1;
            if (k > file.propertyChains[c].revisions.size() ||
                chain[output->node] != SIZE_MAX)
                continue;
            chain[output->node] = c;
            part[output->node] = size_t(k);
        }
    }

    bool Of(int64_t node, size_t *c, size_t *k) const
    {
        if (node < 0 || size_t(node) >= chain.size() ||
            chain[size_t(node)] == SIZE_MAX)
            return false;
        if (c)
            *c = chain[size_t(node)];
        if (k)
            *k = part[size_t(node)];
        return true;
    }
};

class _Validator {
public:
    explicit _Validator(const RigExecWireFile &file) : _f(file)
    {
        _PropertyNodeParts parts(file);
        _propertyChainOf = std::move(parts.chain);
        _propertyPartOf = std::move(parts.part);
        const size_t nodes = file.opGraph ? file.opGraph->nodes.size() : 0;
        _placementSlot.assign(nodes, -1);
        _placementBase.assign(nodes, 0);
        _placementLookup.assign(nodes, -1);
        _packetObject.assign(nodes, -1);
        _fieldNode.assign(nodes, -1);
        _fieldStored.assign(nodes, -1);
        _frameRecordOf.assign(nodes, -1);
        _providerSlotOf.assign(nodes, -1);
        _commitNode.assign(nodes, -1);
        _avarNode.assign(nodes, -1);
        _checkpointNode.assign(nodes, -1);
        _interpolatorNode.assign(nodes, -1);
        _solveNode.assign(nodes, -1);
        _solverOf.assign(nodes, -1);
        _derivedNode.assign(nodes, -1);
        _restNode.assign(nodes, -1);
        _ladderNode.assign(nodes, -1);
        _composeNode.assign(nodes, -1);
        _refreshOf.assign(nodes, -1);
        _providerOpOf.assign(nodes, -1);
        _constraintNode.assign(nodes, -1);
        _constraintSolve.assign(nodes, -1);
        _answerOf.assign(nodes, -1);
        if (!nodes)
            return;
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 37 &&
                _answerOf[output->node] < 0)
                _answerOf[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes &&
                (output->target == 15 || output->target == 16) &&
                _providerOpOf[output->node] < 0)
                _providerOpOf[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 11 &&
                _refreshOf[output->node] < 0)
                _refreshOf[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes &&
                (output->target == 7 || output->target == 8) &&
                _providerSlotOf[output->node] < 0)
                _providerSlotOf[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 9 &&
                _frameRecordOf[output->node] < 0)
                _frameRecordOf[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 17 &&
                _commitNode[output->node] < 0)
                _commitNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes &&
                _ConstraintTarget(output->target) &&
                _constraintNode[output->node] < 0) {
                _constraintNode[output->node] = int64_t(output->object);
                if (output->target == 22 || output->target == 42)
                    _constraintSolve[output->node] = int64_t(output->object);
            }
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 25 &&
                _avarNode[output->node] < 0)
                _avarNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 26 &&
                _checkpointNode[output->node] < 0)
                _checkpointNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 27 &&
                _interpolatorNode[output->node] < 0)
                _interpolatorNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 40 &&
                _solveNode[output->node] < 0)
                _solveNode[output->node] = _solverOf[output->node] =
                    int64_t(output->object);
        for (size_t n = 0; n < nodes; ++n)
            if (_solveNode[n] >= 0 && file.opGraph->nodes[n])
                for (const auto &input : file.opGraph->nodes[n]->inputs)
                    if (input && input->node >= 0 &&
                        size_t(input->node) < nodes &&
                        _solverOf[size_t(input->node)] < 0)
                        _solverOf[size_t(input->node)] = _solveNode[n];
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 47 &&
                _derivedNode[output->node] < 0)
                _derivedNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 28 &&
                _restNode[output->node] < 0)
                _restNode[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 29 &&
                _ladderNode[output->node] < 0)
                _ladderNode[output->node] = int64_t(output->object);
        if (file.pose && file.slotMeta) {
            std::vector<int64_t> groupOf(file.slotMeta->parent.size(), -1);
            for (size_t g = 0; g < file.pose->composeGroups.size(); ++g) {
                const int32_t begin = file.pose->composeGroups[g].begin;
                if (begin >= 0 && size_t(begin) < groupOf.size())
                    groupOf[size_t(begin)] = int64_t(g);
            }
            for (const auto &output : file.opGraph->hostOutputs)
                if (output && output->node < nodes && output->target == 31 &&
                    output->object < groupOf.size())
                    _composeNode[output->node] = groupOf[output->object];
        }
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 5 &&
                _fieldStored[output->node] < 0)
                _fieldStored[output->node] = int64_t(output->object);
        for (size_t n = 0; n < nodes; ++n)
            if (file.opGraph->nodes[n])
                for (const auto &input : file.opGraph->nodes[n]->inputs)
                    if (input && input->host == 4 &&
                        input->object < file.opGraph->lookups.size() &&
                        file.opGraph->lookups[input->object] &&
                        file.opGraph->lookups[input->object]->source == 4)
                        _fieldNode[n] = int64_t(
                            file.opGraph->lookups[input->object]->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes && output->target == 3 &&
                _packetObject[output->node] < 0)
                _packetObject[output->node] = int64_t(output->object);
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node < nodes &&
                (output->target == 1 || output->target == 2) &&
                _placementSlot[output->node] < 0) {
                _placementSlot[output->node] = int64_t(output->object);
                _placementBase[output->node] = output->target == 2;
            }
        for (size_t n = 0; n < nodes; ++n)
            if (file.opGraph->nodes[n])
                for (const auto &input : file.opGraph->nodes[n]->inputs)
                    if (input && input->host == 4 &&
                        input->object < file.opGraph->lookups.size() &&
                        file.opGraph->lookups[input->object] &&
                        file.opGraph->lookups[input->object]->source == 1)
                        _placementLookup[n] = int64_t(input->object);
    }

    bool Run(std::string *error)
    {
        if (!_Run()) {
            return _Fail(error, _error);
        }
        return true;
    }

private:
    static constexpr size_t kNoProperty = SIZE_MAX;
    /// The most vertex groups a range chain runs in: a neighbourhood input
    /// binds one table of every group per group.
    static constexpr size_t kMaxOpChainGroups = 1024;
    std::unordered_map<std::string, std::vector<uint32_t>> _slotsByText;
    const std::vector<uint32_t> _noSlots;

    /// The property chain and part (1 to its revision count) op step
    /// \p step runs; false for any other step.
    bool _PropertyPart(const RigExecWireStep &step, size_t *chain,
                       size_t *part) const
    {
        if (step.kind != fb::StepKind::OpNode || step.object < 0 ||
            size_t(step.object) >= _propertyChainOf.size() ||
            _propertyChainOf[size_t(step.object)] == kNoProperty)
            return false;
        if (chain)
            *chain = _propertyChainOf[size_t(step.object)];
        if (part)
            *part = _propertyPartOf[size_t(step.object)];
        return true;
    }

    /// Every revision of every property chain runs as exactly one op node,
    /// whose step is a head; the first stores the base as well.
    bool _PropertyNodes()
    {
        size_t versions = 0;
        for (size_t c = 0; c < _f.propertyChains.size(); ++c) {
            if (_f.propertyChains[c].versionBase != versions)
                return _Bad("PropertyRevision chain " + _N(c) +
                            ": noncanonical version_base");
            versions += _f.propertyChains[c].revisions.size() + 1;
        }
        std::vector<std::vector<size_t>> nodes(_f.propertyChains.size());
        for (size_t c = 0; c < nodes.size(); ++c)
            nodes[c].assign(_f.propertyChains[c].revisions.size(), kNoProperty);
        for (size_t n = 0; n < _propertyChainOf.size(); ++n) {
            if (_propertyChainOf[n] == kNoProperty)
                continue;
            size_t &at = nodes[_propertyChainOf[n]][_propertyPartOf[n] - 1];
            if (at != kNoProperty)
                return _Bad("op node " + _N(n) +
                            ": a property revision runs twice");
            at = n;
        }
        for (size_t c = 0; c < nodes.size(); ++c)
            for (size_t r = 0; r < nodes[c].size(); ++r)
                if (nodes[c][r] == kNoProperty)
                    return _Bad("property chain " + _N(c) + " revision " +
                                _N(r + 1) + ": runs as no op node");
        if (!_f.opGraph)
            return true;
        std::vector<uint8_t> stored, packets, fields, groupsStored,
            enabledStored;
        std::set<std::pair<uint64_t, uint8_t>> providerStored, answerStored;
        std::set<uint64_t> avarsStored, checkpointsStored, weightsStored,
            solversStored, planarStored, derivedStored;
        std::set<std::pair<uint64_t, uint32_t>> restsStored;
        std::set<uint64_t> statusStored;
        std::set<std::pair<uint8_t, uint64_t>> composeStored;
        std::set<std::pair<uint64_t, uint32_t>> laddersStored;
        std::vector<uint8_t> spaceStored(
            4 * std::max<size_t>(_slots, _f.pose->frameRecords.size()), 0);
        for (const auto &output : _f.opGraph->hostOutputs) {
            if (!output)
                return _Bad("op_graph.host_outputs: an entry is missing");
            const bool commit = output->target >= 17 && output->target <= 21;
            const bool constraint = _ConstraintTarget(output->target);
            if (output->target > 47 || output->target == 46)
                return _Bad("op_graph.host_outputs: unknown target " +
                            _N(output->target));
            if (output->node >= _f.opGraph->nodes.size())
                return _Bad("op_graph.host_outputs: no node " +
                            _N(output->node));
            const size_t node = size_t(output->node);
            if (constraint) {
                if (!_ConstraintCommit(int64_t(output->object)) ||
                    _constraintNode[node] != int64_t(output->object) ||
                    ((output->target == 23 || output->target == 24) &&
                     _ConstraintAt(int64_t(output->object)).deltaBase < 0) ||
                    (output->target == 42 &&
                     !_ConstraintAt(int64_t(output->object)).harmonics &&
                     !_ConstraintAt(int64_t(output->object)).singleChainIk &&
                     !_ConstraintAt(int64_t(output->object)).ikFkMatch) ||
                    (output->target == 43 &&
                     !_ConstraintAt(int64_t(output->object)).singleChainIk) ||
                    (output->target >= 44 && output->target <= 45 &&
                     !_ConstraintAt(int64_t(output->object)).ikFkMatch))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores into constraint " +
                                _N(output->object) +
                                ", which it does not solve");
                continue;
            }
            if (output->target == 26) {
                bool reads = false;
                if (_f.opGraph->nodes[node])
                    for (const auto &input : _f.opGraph->nodes[node]->inputs)
                        reads =
                            reads ||
                            (input && input->host == 4 &&
                             input->object < _f.opGraph->lookups.size() &&
                             _f.opGraph->lookups[input->object] &&
                             _f.opGraph->lookups[input->object]->source == 28 &&
                             _f.opGraph->lookups[input->object]->object ==
                                 output->object);
                if (!_f.pose ||
                    output->object >= _f.pose->spaceCheckpoints.size() ||
                    !reads || _checkpointNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the switch frame of checkpoint " +
                                _N(output->object) +
                                ", whose inputs it does not read");
                if (!checkpointsStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: the switch frame of "
                                "checkpoint " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target == 28) {
                bool reads = false;
                if (_f.opGraph->nodes[node])
                    for (const auto &input : _f.opGraph->nodes[node]->inputs)
                        reads =
                            reads ||
                            (input && input->host == 4 &&
                             input->object < _f.opGraph->lookups.size() &&
                             _f.opGraph->lookups[input->object] &&
                             _f.opGraph->lookups[input->object]->source == 30 &&
                             _f.opGraph->lookups[input->object]->object ==
                                 output->object);
                if (!_f.pose ||
                    output->object >= _f.pose->composeGroups.size() ||
                    output->port < 4 || output->port > 6 || !reads ||
                    _restNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the rest of compose group " +
                                _N(output->object) +
                                ", whose inputs it does not read");
                if (!restsStored.emplace(output->object, output->port).second)
                    return _Bad("op_graph.host_outputs: rest port " +
                                _N(output->port) + " of compose group " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target == 29) {
                bool reads = false;
                if (_f.opGraph->nodes[node])
                    for (const auto &input : _f.opGraph->nodes[node]->inputs)
                        reads =
                            reads ||
                            (input && input->host == 4 &&
                             input->object < _f.opGraph->lookups.size() &&
                             _f.opGraph->lookups[input->object] &&
                             _f.opGraph->lookups[input->object]->source == 31 &&
                             _f.opGraph->lookups[input->object]->object ==
                                 output->object);
                if (!_f.pose ||
                    output->object >= _f.pose->composeGroups.size() ||
                    output->port < 8 || output->port > 16 || !reads ||
                    _ladderNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the ladder of compose group " +
                                _N(output->object) +
                                ", whose inputs it does not read");
                if (!laddersStored.emplace(output->object, output->port).second)
                    return _Bad("op_graph.host_outputs: ladder port " +
                                _N(output->port) + " of compose group " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target >= 31 && output->target <= 34) {
                const bool match = output->target >= 33;
                if (!_f.pose ||
                    output->object >= (match ? _f.pose->spaceSwitches.size()
                                             : _f.slotMeta->parent.size()))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores a first pose of no slot or switch " +
                                _N(output->object));
                if (!composeStored.emplace(output->target, output->object)
                         .second)
                    return _Bad("op_graph.host_outputs: target " +
                                _N(output->target) + " of " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target == 30) {
                if (!_f.pose ||
                    output->object >= _f.pose->poseInterpolators.size() ||
                    _interpolatorNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the status of pose interpolator " +
                                _N(output->object) +
                                ", whose weights it does not store");
                if (!statusStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: the status of pose "
                                "interpolator " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target == 27) {
                bool reads = false;
                if (_f.opGraph->nodes[node])
                    for (const auto &input : _f.opGraph->nodes[node]->inputs)
                        reads =
                            reads ||
                            (input && input->host == 4 &&
                             input->object < _f.opGraph->lookups.size() &&
                             _f.opGraph->lookups[input->object] &&
                             _f.opGraph->lookups[input->object]->source == 29 &&
                             _f.opGraph->lookups[input->object]->object ==
                                 output->object);
                if (!_f.pose ||
                    output->object >= _f.pose->poseInterpolators.size() ||
                    !reads ||
                    _interpolatorNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the weights of pose interpolator " +
                                _N(output->object) +
                                ", whose inputs it does not read");
                if (!weightsStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: the weights of pose "
                                "interpolator " +
                                _N(output->object) + " are stored twice");
                continue;
            }
            if (output->target == 25) {
                bool reads = false;
                if (_f.opGraph->nodes[node])
                    for (const auto &input : _f.opGraph->nodes[node]->inputs)
                        reads =
                            reads ||
                            (input && input->host == 4 &&
                             input->object < _f.opGraph->lookups.size() &&
                             _f.opGraph->lookups[input->object] &&
                             _f.opGraph->lookups[input->object]->source == 27 &&
                             _f.opGraph->lookups[input->object]->object ==
                                 output->object);
                if (output->object >= _slots || !reads ||
                    _avarNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the avars of slot " +
                                _N(output->object) +
                                ", whose bindings it does not read");
                if (!avarsStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: the avars of slot " +
                                _N(output->object) + " are stored twice");
                continue;
            }
            if (output->target == 40) {
                if (!_f.pose ||
                    !_Has(_f.pose->solvers, int64_t(output->object)) ||
                    _solveNode[node] != int64_t(output->object) ||
                    !solversStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the frames of solver " +
                                _N(output->object) +
                                ", which it does not solve or another node "
                                "stores");
                continue;
            }
            if (output->target == 41) {
                if (!_f.pose ||
                    !_Has(_f.pose->solvers, int64_t(output->object)) ||
                    !_f.pose->solvers[size_t(output->object)].skeleton2d ||
                    _solveNode[node] != int64_t(output->object) ||
                    !planarStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores whether solver " + _N(output->object) +
                                " solved in its plane, which is no 2D "
                                "skeleton it solves or another node stores");
                continue;
            }
            if (output->target == 47) {
                if (!_f.geometry ||
                    !_Has(_f.geometry->derivedIndex, int64_t(output->object)) ||
                    _derivedNode[node] != int64_t(output->object) ||
                    !derivedStored.insert(output->object).second)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores derived target " + _N(output->object) +
                                ", which is none or another node stores");
                continue;
            }
            if (commit) {
                if (!_f.pose ||
                    !_Has(_f.pose->commits, int64_t(output->object)) ||
                    _commitNode[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores into commit " + _N(output->object) +
                                ", which it does not write back");
                continue;
            }
            if (output->target >= 37) {
                if (!_f.providerProgram ||
                    output->object >= _Producers().Count() ||
                    _answerOf[node] != int64_t(output->object) ||
                    _providerOpOf[node] >= 0 ||
                    _propertyChainOf[node] != kNoProperty ||
                    _placementSlot[node] >= 0 || _packetObject[node] >= 0 ||
                    _fieldStored[node] >= 0 || _refreshOf[node] >= 0 ||
                    _frameRecordOf[node] >= 0 || _commitNode[node] >= 0 ||
                    _constraintNode[node] >= 0)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the answer of no provider value it "
                                "answers");
                if (!answerStored
                         .emplace(output->object, uint8_t(output->target))
                         .second)
                    return _Bad("op_graph.host_outputs: target " +
                                _N(output->target) +
                                " of provider value "
                                "producer " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target >= 15) {
                if (!_f.providerProgram ||
                    !_Has(_f.providerProgram->ops, output->object) ||
                    _f.providerProgram->ops[output->object].kind ==
                        uint32_t(RigExecProviderOpKind::Attribute) ||
                    _providerOpOf[node] != int64_t(output->object) ||
                    _propertyChainOf[node] != kNoProperty ||
                    _placementSlot[node] >= 0 || _packetObject[node] >= 0 ||
                    _fieldStored[node] >= 0 || _refreshOf[node] >= 0 ||
                    _frameRecordOf[node] >= 0 || _commitNode[node] >= 0)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the result of no provider operation "
                                "it runs");
                if (!providerStored
                         .emplace(output->object, uint8_t(output->target))
                         .second)
                    return _Bad("op_graph.host_outputs: target " +
                                _N(output->target) + " of provider operation " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target >= 11) {
                if (!_f.pose ||
                    !_Has(_f.pose->providerRefreshes, output->object) ||
                    _refreshOf[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores frames of no provider refresh it "
                                "runs");
                continue;
            }
            if (output->target >= 7) {
                const bool record = output->target >= 9;
                if (record ? !_Has(_f.pose->frameRecords, output->object)
                           : output->object >= _slots)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores a matrix of no " +
                                (record ? "frame record " : "slot ") +
                                _N(output->object));
                if (_propertyChainOf[node] != kNoProperty ||
                    _placementSlot[node] >= 0 || _packetObject[node] >= 0 ||
                    _fieldStored[node] >= 0 ||
                    (record && _frameRecordOf[node] != int64_t(output->object)))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores a matrix beside another value");
                uint8_t &seen = spaceStored[4 * size_t(output->object) +
                                            size_t(output->target - 7)];
                if (seen++)
                    return _Bad("op_graph.host_outputs: target " +
                                _N(output->target) + " of " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target == 6) {
                bool stores = false;
                for (const auto &other : _f.opGraph->hostOutputs)
                    stores = stores || (other && other->target == 4 &&
                                        other->node == output->node &&
                                        other->object == output->object);
                if (!stores)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores whether revision " +
                                _N(output->object) +
                                " is enabled, but not its groups");
                if (enabledStored.size() <= output->object)
                    enabledStored.resize(size_t(output->object) + 1, 0);
                if (enabledStored[size_t(output->object)]++)
                    return _Bad("op_graph.host_outputs: whether revision " +
                                _N(output->object) +
                                " is enabled is stored twice");
                continue;
            }
            if (output->target == 4) {
                bool member = false;
                for (const auto &chain : _f.opGraph->chains)
                    member =
                        member ||
                        (chain &&
                         std::find(chain->members.begin(), chain->members.end(),
                                   output->node) != chain->members.end());
                if (!member || !_f.geometry ||
                    output->object >= _f.geometry->revisionIndex.size())
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the groups of revision " +
                                _N(output->object) + " outside a range chain");
                if (groupsStored.size() <= output->object)
                    groupsStored.resize(size_t(output->object) + 1, 0);
                if (groupsStored[size_t(output->object)]++)
                    return _Bad(
                        "op_graph.host_outputs: the groups of revision " +
                        _N(output->object) + " are stored twice");
                continue;
            }
            if (output->target == 5) {
                if (!_f.geometry ||
                    !_Has(_f.geometry->weightFields, int64_t(output->object)) ||
                    _fieldNode[node] != int64_t(output->object) ||
                    _fieldStored[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the weights of a field it does not "
                                "weigh");
                if (fields.size() <= output->object)
                    fields.resize(size_t(output->object) + 1, 0);
                if (fields[size_t(output->object)]++)
                    return _Bad("op_graph.host_outputs: the weights of field " +
                                _N(output->object) + " are stored twice");
                continue;
            }
            if (output->target == 3) {
                if (_propertyChainOf[node] != kNoProperty ||
                    _placementSlot[node] >= 0 ||
                    _packetObject[node] != int64_t(output->object))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores more than one weight packet");
                if (output->object >= _stepBacked)
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " stores the packet of weight object " +
                                _N(output->object) + ", which no step builds");
                if (packets.size() <= output->object)
                    packets.resize(size_t(output->object) + 1, 0);
                if (packets[size_t(output->object)]++)
                    return _Bad("op_graph.host_outputs: the packet of weight "
                                "object " +
                                _N(output->object) + " is stored twice");
                continue;
            }
            if (output->target != 0) {
                const std::vector<uint8_t> &volumes =
                    _f.constants->noScaleAvars;
                if (_propertyChainOf[node] != kNoProperty ||
                    _placementSlot[node] != int64_t(output->object) ||
                    _placementBase[node] != (output->target == 2))
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " places more than one volume");
                if (!_Has(volumes, output->object) || !volumes[output->object])
                    return _Bad("op_graph.host_outputs: node " + _N(node) +
                                " places slot " + _N(output->object) +
                                ", which is no volume slot");
                continue;
            }
            if (_propertyChainOf[node] == kNoProperty)
                return _Bad("op_graph.host_outputs: node " + _N(node) +
                            " stores no property version");
            const auto &chain = _f.propertyChains[_propertyChainOf[node]];
            const size_t part = _propertyPartOf[node];
            if (output->object != chain.versionBase + part &&
                !(part == 1 && output->object == chain.versionBase))
                return _Bad("op_graph.host_outputs: node " + _N(node) +
                            " stores version " + _N(output->object) +
                            ", which is no property version it writes");
            const size_t v = output->object;
            if (stored.size() <= v)
                stored.resize(v + 1, 0);
            if (stored[v]++)
                return _Bad("op_graph.host_outputs: version " + _N(v) +
                            " is stored twice");
        }
        for (const auto &chain : _f.propertyChains)
            for (size_t v = chain.versionBase;
                 v <= chain.versionBase + chain.revisions.size(); ++v)
                if (v >= stored.size() || !stored[v])
                    return _Bad("op_graph.host_outputs: property version " +
                                _N(v) + " is never stored");
        for (size_t t = 0; t < _f.transformInputs.size(); ++t) {
            const auto &transform = _f.transformInputs[t];
            if (!transform || !transform->value)
                return _Bad("transform_inputs[" + _N(t) + "] is missing");
            if (!_PathId(transform->prim, _AnyPath,
                         "transform_inputs[" + _N(t) + "]", "prim") ||
                (transform->anchor >= 0 &&
                 !_PathId(uint32_t(transform->anchor), _AnyPath,
                          "transform_inputs[" + _N(t) + "]", "anchor")))
                return false;
        }
        for (size_t w = 0; w < _f.opGraph->writtenInputs.size(); ++w) {
            const auto &written = _f.opGraph->writtenInputs[w];
            if (written &&
                (written->transform < 0 ||
                 size_t(written->transform) >= _f.transformInputs.size()))
                return _Bad("op_graph.written_inputs[" + _N(w) +
                            "] names no transform input");
            const size_t count =
                !written ? 0
                : written->kind == 0 && _f.geometry
                    ? _f.geometry->deltaBasePaths.size()
                : written->kind == 1 && _f.pose ? _f.pose->nativeSources.size()
                : written->kind == 2            ? _f.slotMeta->xformSlots.size()
                : written->kind == 3            ? _f.slotMeta->paths.size()
                                                : 0;
            if (!written || written->read > (written->kind == 3 ? 0 : 1) ||
                written->object >= count)
                return _Bad("op_graph.written_inputs[" + _N(w) +
                            "] names no delta base, native source, xform "
                            "slot or intervening slot");
            if (written->kind != 0) {
                const auto &types = _f.manifest->coreTypes;
                const bool matrix = written->kind == 3 || written->read;
                const char *name = !matrix              ? "PointFrame"
                                   : written->kind == 1 ? "Bool"
                                   : std::is_same_v<RigExecReal, float>
                                       ? "Mat4f"
                                       : "Mat4d";
                const char *space = matrix ? "std" : "rig";
                if (written->type >= types.size() || !types[written->type] ||
                    types[written->type]->name != name ||
                    types[written->type]->nameSpace != space)
                    return _Bad("op_graph.written_inputs[" + _N(w) +
                                "] is not of its kind's type");
            }
        }
        for (const auto &lookup : _f.opGraph->lookups) {
            if (lookup && _ConstraintLookup(lookup->source)) {
                const uint8_t s = lookup->source;
                const int32_t part = lookup->part;
                const uint8_t read = lookup->read;
                const bool shaped =
                    s == 25
                        ? part == -1 && read <= 5 &&
                              _ConstraintCommit(int64_t(lookup->object)) &&
                              _ConstraintAt(int64_t(lookup->object)).harmonics
                    : s == 36
                        ? part == -1 && read <= 5 &&
                              _ConstraintCommit(int64_t(lookup->object)) &&
                              _ConstraintAt(int64_t(lookup->object))
                                  .singleChainIk
                    : s == 37
                        ? part == -1 && read <= 24 &&
                              _ConstraintCommit(int64_t(lookup->object)) &&
                              _ConstraintAt(int64_t(lookup->object)).ikFkMatch
                    : s == 19 ? (part < 0 ? read == 0 : read <= 1)
                    : s == 20 ? part == -1 && read >= 20 && read <= 22
                    : s == 21 ? part == -1 && read <= 16
                    : s == 22 ? part == -1 && read >= 30 && read <= 32
                    : s == 23 ? part == -1 && read == 0
                              : part >= 1 && part <= 4 && read == 0;
                if (!_ConstraintCommit(int64_t(lookup->object)) || !shaped)
                    return _Bad("op_graph.lookups: a constraint lookup reads "
                                "nothing constraint " +
                                _N(lookup->object) + " holds");
                continue;
            }
            if (lookup && lookup->source == 35) {
                if (!_f.pose ||
                    !_Has(_f.pose->solvers, int64_t(lookup->object)) ||
                    lookup->part < 0 || lookup->part > 39 || lookup->read)
                    return _Bad("op_graph.lookups: a solver lookup reads "
                                "nothing solver " +
                                _N(lookup->object) + " holds");
                continue;
            }
            if (lookup && lookup->source == 18) {
                if (!_f.pose ||
                    !_Has(_f.pose->commits, int64_t(lookup->object)) ||
                    lookup->part < 0 || lookup->part > 6 || lookup->read)
                    return _Bad("op_graph.lookups: a commit lookup reads "
                                "nothing commit " +
                                _N(lookup->object) + " holds");
                continue;
            }
            if (lookup && lookup->source >= 32 && lookup->source <= 34) {
                const size_t count =
                    !_f.pose               ? 0
                    : lookup->source == 32 ? _f.slotMeta->parent.size()
                    : lookup->source == 33 ? _f.pose->spaceSwitches.size()
                                           : _f.pose->autoClavicles.size();
                const uint8_t last = lookup->source == 32   ? 10
                                     : lookup->source == 33 ? 8
                                                            : 23;
                if (lookup->object >= count || lookup->part != -1 ||
                    lookup->read > last)
                    return _Bad("op_graph.lookups: a compose lookup reads "
                                "nothing slot, switch or clavicle " +
                                _N(lookup->object) + " holds");
                continue;
            }
            if (lookup && lookup->source == 31) {
                if (!_f.pose ||
                    lookup->object >= _f.pose->composeGroups.size() ||
                    lookup->part != -1 || lookup->read > 7 ||
                    !_Has(_f.slotMeta->parent,
                          int64_t(
                              _f.pose->composeGroups[lookup->object].begin)) ||
                    (lookup->read >= 6 &&
                     _f.slotMeta->parent[size_t(
                         _f.pose->composeGroups[lookup->object].begin)] < 0))
                    return _Bad("op_graph.lookups: a ladder inputs lookup "
                                "reads no ladder input of a compose group");
                continue;
            }
            if (lookup && lookup->source == 40) {
                if (!_f.geometry ||
                    lookup->object >= _f.geometry->derivedIndex.size() ||
                    lookup->read > 14 ||
                    (lookup->read >= 6 && lookup->read <= 7
                         ? lookup->part < 0 || lookup->part > 2
                         : lookup->part != -1))
                    return _Bad("op_graph.lookups: a derived input lookup "
                                "reads no input of a derived target");
                continue;
            }
            if (lookup && lookup->source == 30) {
                if (!_f.pose ||
                    lookup->object >= _f.pose->composeGroups.size() ||
                    lookup->part != -1 || lookup->read > 3 ||
                    !_Has(_f.slotMeta->parent,
                          int64_t(
                              _f.pose->composeGroups[lookup->object].begin)) ||
                    (lookup->read == 3 &&
                     _f.slotMeta->parent[size_t(
                         _f.pose->composeGroups[lookup->object].begin)] < 0))
                    return _Bad("op_graph.lookups: a rest inputs lookup "
                                "reads no rest input of a compose group");
                continue;
            }
            if (lookup && lookup->source == 29) {
                if (!_f.pose ||
                    lookup->object >= _f.pose->poseInterpolators.size() ||
                    lookup->part != -1 || lookup->read > 10)
                    return _Bad("op_graph.lookups: an interpolator inputs "
                                "lookup reads no input of a pose interpolator");
                continue;
            }
            if (lookup && lookup->source == 28) {
                if (!_f.pose ||
                    lookup->object >= _f.pose->spaceCheckpoints.size() ||
                    lookup->part != -1 || lookup->read > 9 ||
                    (lookup->read == 9 &&
                     _f.pose->spaceCheckpoints[lookup->object].anchor < 0))
                    return _Bad("op_graph.lookups: a checkpoint inputs lookup "
                                "reads no input of a space checkpoint");
                continue;
            }
            if (lookup && lookup->source == 27) {
                if (lookup->object >= _slots || lookup->part != -1 ||
                    lookup->read)
                    return _Bad("op_graph.lookups: an avar bindings lookup "
                                "reads no slot");
                continue;
            }
            if (lookup && lookup->source == 1) {
                if ((lookup->part != 0 && lookup->part != 1) || lookup->read)
                    return _Bad("op_graph.lookups: a pose version lookup "
                                "reads neither a fin nor a base frame");
                continue;
            }
            if (lookup && lookup->source == 2) {
                if (lookup->object >= _stepBacked || lookup->part != -1 ||
                    lookup->read > 19)
                    return _Bad("op_graph.lookups: a weight lookup reads no "
                                "input of a weight object a step builds");
                continue;
            }
            if (lookup && lookup->source == 3) {
                if (!_f.geometry ||
                    !_Has(_f.geometry->chains, lookup->object) ||
                    lookup->part < 0 ||
                    size_t(lookup->part) >
                        _f.geometry->chains[lookup->object].revisions.size() ||
                    lookup->read)
                    return _Bad("op_graph.lookups: a chain version lookup "
                                "reads no version of a point chain");
                continue;
            }
            if (lookup && lookup->source == 4) {
                if (!_f.geometry ||
                    !_Has(_f.geometry->weightFields, lookup->object) ||
                    !_Has(_f.geometry->weightObjects, lookup->part) ||
                    lookup->read > 30)
                    return _Bad("op_graph.lookups: a weight field lookup "
                                "reads no input of a field's weight object");
                continue;
            }
            if (lookup && lookup->source == 12) {
                if (lookup->object >= _slots || lookup->part != -1 ||
                    lookup->read)
                    return _Bad("op_graph.lookups: a rest frame lookup reads "
                                "no slot");
                continue;
            }
            if (lookup && lookup->source == 13) {
                if (!_Has(_f.pose->commits, lookup->object) ||
                    (lookup->read == 3
                         ? !_Has(_f.pose->commits[lookup->object].slots,
                                 lookup->part)
                         : lookup->part != -1 || lookup->read > 2))
                    return _Bad("op_graph.lookups: a record gate lookup "
                                "reads no gate of a commit");
                continue;
            }
            if (lookup && lookup->source == 14) {
                if (!_Has(_f.pose->providerRefreshes, lookup->object) ||
                    lookup->part != -1 || lookup->read > 1)
                    return _Bad("op_graph.lookups: a provider frame lookup "
                                "reads no provider refresh");
                continue;
            }
            if (lookup && lookup->source == 17) {
                if (!_f.providerProgram ||
                    lookup->object >= _Producers().Count() ||
                    lookup->part != -1 || lookup->read > 2)
                    return _Bad("op_graph.lookups: a provider candidates "
                                "lookup reads no flag of a provider value "
                                "producer");
                continue;
            }
            if (lookup && lookup->source == 16) {
                if (!_f.providerProgram ||
                    !_Has(_f.providerProgram->ops, lookup->object) ||
                    lookup->part != -1 || lookup->read > 19)
                    return _Bad("op_graph.lookups: a provider inputs lookup "
                                "reads no list of a provider operation");
                continue;
            }
            if (lookup && lookup->source == 15) {
                if (lookup->object >= _slots || lookup->part != -1 ||
                    lookup->read)
                    return _Bad("op_graph.lookups: a parent space lookup "
                                "reads no slot");
                continue;
            }
            if (lookup && lookup->source == 10) {
                if (!_f.geometry ||
                    lookup->object >= _f.geometry->revisionIndex.size() ||
                    lookup->read > 62)
                    return _Bad("op_graph.lookups: a revision lookup reads no "
                                "input of a revision");
                const auto &at = _f.geometry->revisionIndex[lookup->object];
                const uint8_t op =
                    _Has(_f.geometry->chains, at.first) &&
                            _Has(
                                _f.geometry->chains[size_t(at.first)].revisions,
                                at.second)
                        ? _f.geometry->chains[size_t(at.first)]
                              .revisions[size_t(at.second)]
                              .op
                        : uint8_t(0xff);
                const bool mush = op == uint8_t(fb::RevisionOp::DeltaMush);
                const bool lattice = op == uint8_t(fb::RevisionOp::Lattice);
                const bool external = op == uint8_t(fb::RevisionOp::External);
                const bool smooth = op == uint8_t(fb::RevisionOp::Smooth);
                const bool volume =
                    op == uint8_t(fb::RevisionOp::VolumeCorrect);
                const bool wrinkle = op == uint8_t(fb::RevisionOp::Wrinkle);
                const bool guides =
                    op == uint8_t(fb::RevisionOp::EmitGuidePoints);
                const bool wire = op == uint8_t(fb::RevisionOp::Wire);
                const bool chunkBlend =
                    op == uint8_t(fb::RevisionOp::BlendShape) &&
                    RigExecFormatIsChunkBlend(
                        _f.geometry->chains[size_t(at.first)]
                            .revisions[size_t(at.second)]);
                size_t samples = 0;
                if (chunkBlend)
                    for (const auto &channel :
                         _f.geometry->chains[size_t(at.first)]
                             .revisions[size_t(at.second)]
                             .blendChannels)
                        samples += channel.samples.size();
                const bool blend =
                    chunkBlend && _Has(_f.geometry->chains[size_t(at.first)]
                                           .revisions[size_t(at.second)]
                                           .blendChannels,
                                       lookup->part);
                const bool sample = chunkBlend && lookup->part >= 0 &&
                                    size_t(lookup->part) < samples;
                const bool surface =
                    op == uint8_t(fb::RevisionOp::SurfaceProject);
                const bool ribbon = op == uint8_t(fb::RevisionOp::Ribbon);
                if ((lookup->read > 2 && lookup->read < 13 && !mush &&
                     !(lookup->read == 3 && wrinkle)) ||
                    (lookup->read == 13 && !mush && !lattice && !external &&
                     !chunkBlend && !volume && !wrinkle) ||
                    (lookup->read > 13 && lookup->read < 16 && !lattice) ||
                    (lookup->read == 16 && !blend) ||
                    ((lookup->read == 17 || lookup->read == 18) && !mush &&
                     !smooth && !wrinkle && !chunkBlend) ||
                    ((lookup->read == 19 || lookup->read == 20) && !mush) ||
                    (lookup->read > 20 && lookup->read <= 30 && !lattice) ||
                    (lookup->read > 30 && lookup->read <= 34 && !sample) ||
                    (lookup->read > 34 && lookup->read <= 44 && !wire) ||
                    (lookup->read >= 45 && lookup->read <= 51 && !surface) ||
                    (lookup->read == 52 && !ribbon) ||
                    (lookup->read >= 53 && lookup->read <= 55 && !wrinkle) ||
                    (lookup->read == 56 && !guides && !ribbon) ||
                    (lookup->read > 56 && lookup->read <= 60 &&
                     op != uint8_t(fb::RevisionOp::Skin)) ||
                    (lookup->read > 60 && !mush))
                    return _Bad("op_graph.lookups: a revision input lookup "
                                "reads a revision of another operation");
                continue;
            }
            if (lookup && lookup->source == 38) {
                const auto &geometry = _f.geometry;
                bool holds = false;
                if (geometry && _Has(geometry->revisionIndex, lookup->object)) {
                    const auto &at = geometry->revisionIndex[lookup->object];
                    if (_Has(geometry->chains, at.first) &&
                        _Has(geometry->chains[size_t(at.first)].revisions,
                             at.second)) {
                        const auto &revision =
                            geometry->chains[size_t(at.first)]
                                .revisions[size_t(at.second)];
                        holds =
                            revision.op == uint8_t(fb::RevisionOp::External) &&
                            revision.rangeRole && !lookup->read &&
                            _Has(revision.leafSites, lookup->part);
                    }
                }
                if (!holds)
                    return _Bad("op_graph.lookups: an external input lookup "
                                "reads no declared input of a plugin "
                                "revision");
                continue;
            }
            if (lookup && lookup->source == 11)
                continue;
            if (lookup && lookup->source == 39) {
                if (lookup->part < 0 ||
                    uint64_t(lookup->object) + uint64_t(lookup->part) >
                        _f.opGraph->lookups.size())
                    return _Bad("op_graph.lookups: a joined lookup reads "
                                "nothing the file holds");
                continue;
            }
            if (lookup && lookup->source >= 5 && lookup->source <= 9) {
                using D = fb::SlotDomain;
                const auto &lookups = _f.opGraph->lookups;
                const bool listed = lookup->source == 5 || lookup->source == 9;
                bool holds =
                    listed ? lookup->part >= (lookup->source == 5 ? 0 : 1) &&
                                 uint64_t(lookup->object) +
                                         uint64_t(lookup->part) <=
                                     lookups.size()
                    : lookup->source == 6
                        ? (lookup->part == 0 || lookup->part == 1) &&
                              _GraphValueSlot(uint32_t(D::FinalMatrix),
                                              lookup->object)
                        : _GraphValueSlot(uint32_t(lookup->source == 7
                                                       ? D::FrameMatrix
                                                       : D::ConstraintDelta),
                                          lookup->object);
                for (int32_t e = 0;
                     holds && lookup->source == 9 && e < lookup->part; ++e) {
                    const auto &candidate = lookups[lookup->object + size_t(e)];
                    holds =
                        candidate &&
                        ((candidate->source >= 6 && candidate->source <= 8) ||
                         candidate->source == 11);
                }
                if (!holds)
                    return _Bad("op_graph.lookups: a matrix or list lookup "
                                "reads nothing the file holds");
                continue;
            }
            if (!lookup || lookup->source != 0 ||
                !_Has(_f.propertyChains, lookup->object) || lookup->read > 8 ||
                (lookup->read != 0 &&
                 !_Has(_f.propertyChains[lookup->object].revisions,
                       lookup->part)))
                return _Bad("op_graph.lookups: a lookup reads nothing the "
                            "file holds");
        }
        return true;
    }

    bool _Run()
    {
        return _Root() && _Paths() && _Values() && _Pools() && _Slots() &&
               _SlotMeta() && _Constants() && _PropertyNodes() && _Steps() &&
               _Cones() && _Pose() && _Geometry() && _PhaseBindings() &&
               _PropertyChains() && _CrossDomainTables() &&
               _ConsumerLeafSites() && _WeightFieldTables() &&
               _ProviderTables() && _PoseBodyDeclarations() && _HeadChecks() &&
               _StepGraph() && _SolverSemanticRequirements() &&
               _RequiredStageFrames() && _External() && _Overrides() &&
               _Presentation() && _OpGraph();
    }

    /// File.op_graph: every index in range, each node input fed by exactly
    /// one source (a node, a constant, or a rig value whose chain or joint
    /// exists), outputs named once, the nodes acyclic, each
    /// chain's bounds a cut of its point chain into groups, and op steps
    /// only with op nodes. What only the op registry knows (ports, types,
    /// payloads, the chains' membership) the runtime checks at Open.
    bool _OpGraph()
    {
        const fb::RigExecWireOpGraph *graph = _f.opGraph.get();
        const fb::RigExecWireManifest *manifest = _f.manifest.get();
        const size_t coreOps = manifest ? manifest->coreOps.size() : 0;
        const size_t coreTypes = manifest ? manifest->coreTypes.size() : 0;
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const fb::StepKind kind = _f.steps[i].kind;
            const bool op = kind == fb::StepKind::OpNode ||
                            kind == fb::StepKind::OpChainHead ||
                            kind == fb::StepKind::OpChainRange;
            if (op && !graph)
                return _Bad(_StepName(i) + ": an op step without op_graph");
            if (!op)
                continue;
            if (_f.steps[i].object < 0)
                return _Bad(_StepName(i) + ": an op step names no object");
            const size_t object = size_t(_f.steps[i].object);
            if (kind == fb::StepKind::OpNode ? object >= graph->nodes.size()
                                             : object >= graph->chains.size())
                return _Bad(_StepName(i) + ": object " + _N(object) +
                            " out of range");
        }
        if (!graph) {
            if (coreOps || coreTypes)
                return _Bad("manifest core_ops or core_types without op_graph");
            return true;
        }
        const size_t nodes = graph->nodes.size();
        if (!nodes)
            return _Bad("op_graph holds no nodes");
        std::vector<uint8_t> presented(_slots, 0);
        for (size_t i = 0; i < graph->controlFrames.size(); ++i) {
            const std::string row = "op_graph.control_frames[" + _N(i) + "]";
            const auto &frames = graph->controlFrames[i];
            if (!frames)
                return _Bad(row + " is missing");
            if (frames->node >= nodes)
                return _Bad(row + ": no node " + _N(frames->node));
            for (const int32_t slot : frames->slots) {
                if (slot < 0 || size_t(slot) >= _slots)
                    return _Bad(row + ": slot " + _N(slot) + " out of range");
                if (presented[size_t(slot)]++)
                    return _Bad(row + ": slot " + _N(slot) +
                                " is published twice");
                if (size_t(slot) < _bodyFinLast.size())
                    _presentedFin.insert(_bodyFinLast[size_t(slot)]);
            }
        }
        std::vector<std::vector<uint32_t>> after(nodes);
        for (size_t n = 0; n < nodes; ++n) {
            const std::string row = "op_graph.nodes[" + _N(n) + "]";
            if (!graph->nodes[n])
                return _Bad(row + " is missing");
            const fb::RigExecWireOpNode &node = *graph->nodes[n];
            if (node.op >= coreOps)
                return _Bad(row + ": op " + _N(node.op) +
                            " is past manifest core_ops");
            for (size_t k = 0; k < node.inputs.size(); ++k) {
                const std::string at = row + ".inputs[" + _N(k) + "]";
                if (!node.inputs[k])
                    return _Bad(at + " is missing");
                const fb::RigExecWireOpNodeInput &input = *node.inputs[k];
                if ((input.node >= 0) == (input.host >= 0))
                    return _Bad(at + ": names other than one of a node and "
                                     "a rig value or constant");
                if (input.host != 3 && !input.constant.empty())
                    return _Bad(at + ": holds a constant it does not read");
                if (input.node >= 0) {
                    if (size_t(input.node) >= nodes)
                        return _Bad(at + ": node " + _N(size_t(input.node)) +
                                    " out of range");
                    after[size_t(input.node)].push_back(uint32_t(n));
                } else if (input.host == 3) {
                    continue;
                } else if (input.host == 0) {
                    if (input.object >= _chains)
                        return _Bad(at + ": chain " + _N(input.object) +
                                    " out of range");
                } else if (input.host == 1 || input.host == 2) {
                    if (input.object >= _slots)
                        return _Bad(at + ": slot " + _N(input.object) +
                                    " out of range");
                } else if (input.host == 4) {
                    if (input.object >= graph->lookups.size())
                        return _Bad(at + ": lookup " + _N(input.object) +
                                    " out of range");
                } else if (input.host == 5) {
                    if (input.object >= graph->writtenInputs.size())
                        return _Bad(at + ": written input " + _N(input.object) +
                                    " out of range");
                } else {
                    return _Bad(at + ": rig value " + _N(size_t(input.host)) +
                                " is not a point chain, a matrix, a lookup, "
                                "a written input or a constant");
                }
            }
        }
        for (size_t k = 0; k < graph->order.size(); ++k) {
            const auto &pair = graph->order[k];
            if (pair.first < 0 || size_t(pair.first) >= nodes ||
                pair.second < 0 || size_t(pair.second) >= nodes ||
                pair.first == pair.second)
                return _Bad("op_graph.order[" + _N(k) +
                            "] names no pair of distinct nodes");
            after[size_t(pair.first)].push_back(uint32_t(pair.second));
        }
        std::vector<uint32_t> waiting(nodes, 0), ready;
        for (const auto &next : after)
            for (const uint32_t n : next)
                ++waiting[n];
        for (size_t n = 0; n < nodes; ++n)
            if (!waiting[n])
                ready.push_back(uint32_t(n));
        for (size_t at = 0; at < ready.size(); ++at)
            for (const uint32_t n : after[ready[at]])
                if (--waiting[n] == 0)
                    ready.push_back(n);
        if (ready.size() != nodes)
            return _Bad("op_graph: its nodes run in a cycle");
        std::set<std::string> names;
        for (size_t o = 0; o < graph->outputs.size(); ++o) {
            const std::string row = "op_graph.outputs[" + _N(o) + "]";
            if (!graph->outputs[o])
                return _Bad(row + " is missing");
            const fb::RigExecWireOpGraphOutput &output = *graph->outputs[o];
            if (output.node >= nodes)
                return _Bad(row + ": node " + _N(output.node) +
                            " out of range");
            if (output.type >= coreTypes)
                return _Bad(row + ": type " + _N(output.type) +
                            " is past manifest core_types");
            if (output.name.empty() || !names.insert(output.name).second)
                return _Bad(row + ": name is empty or repeated");
        }
        for (size_t c = 0; c < graph->chains.size(); ++c) {
            const std::string row = "op_graph.chains[" + _N(c) + "]";
            if (!graph->chains[c])
                return _Bad(row + " is missing");
            const fb::RigExecWireOpChain &chain = *graph->chains[c];
            if (chain.pointChain >= _chains)
                return _Bad(row + ": point chain " + _N(chain.pointChain) +
                            " out of range");
            std::vector<int> cut;
            for (const auto &revision :
                 _f.geometry->chains[chain.pointChain].revisions)
                if (RigExecFormatIsRangeRevision(revision)) {
                    for (const auto &chunk : revision.chunks)
                        cut.push_back(chunk.begin);
                    cut.push_back(revision.chunks.back().end);
                    break;
                }
            if (chain.bounds != cut)
                return _Bad(row +
                            ": its bounds are not the vertex groups of "
                            "point chain " +
                            _N(chain.pointChain));
            if (cut.size() - 1 > kMaxOpChainGroups)
                return _Bad(row + ": " + _N(cut.size() - 1) +
                            " vertex groups, past the " +
                            _N(kMaxOpChainGroups) + " a range chain runs in");
            for (const uint32_t node : chain.members)
                if (node >= graph->nodes.size())
                    return _Bad(row + ": member " + _N(node) + " out of range");
            if (!chain.writes.empty() &&
                chain.writes.size() !=
                    chain.members.size() * (chain.bounds.size() - 1))
                return _Bad(row + ": writes holds " + _N(chain.writes.size()) +
                            " flags for " + _N(chain.members.size()) +
                            " members");
        }
        return _OpLookupOwners();
    }

    /// Each node's lookups read only what the node runs for, which its
    /// step's declared reads cover: a property node its own chain revision,
    /// a packet node its own weight object and its provider's base frame, a
    /// placement node one pose version, and a field node its own field and
    /// its consumer's entering points, a provider matrix node its own
    /// slot's rest frame, a frame record's node its record's rest frame,
    /// pose version and commit gates, a provider refresh node its own
    /// refresh's frames, prior constraint gates and blocking parents, a
    /// revision lookup the revision its node stores, a commit node its own
    /// commit's versions and candidates, and a provider operation's node its
    /// own operation's inputs. A List lookup's elements are its node's
    /// lookups. A ChainVersion lookup on any other node is a range chain
    /// member's group read, which Open checks.
    bool _OpLookupOwners()
    {
        const fb::RigExecWireOpGraph &graph = *_f.opGraph;
        std::vector<int64_t> stores(graph.nodes.size(), -1);
        for (const auto &output : graph.hostOutputs)
            if (output && output->target == 4 &&
                output->node < graph.nodes.size())
                stores[output->node] = int64_t(output->object);
        // A node feeding a storing node reads that node's revision too: a
        // plugin mover's op feeds the MoverBlend that stores it.
        for (size_t m = 0; m < graph.nodes.size(); ++m)
            if (stores[m] >= 0)
                for (const auto &input : graph.nodes[m]->inputs)
                    if (input->node >= 0 &&
                        size_t(input->node) < graph.nodes.size() &&
                        stores[size_t(input->node)] < 0)
                        stores[size_t(input->node)] = stores[m];
        for (size_t n = 0; n < graph.nodes.size(); ++n) {
            size_t poses = 0;
            std::vector<uint32_t> owned;
            for (const auto &input : graph.nodes[n]->inputs) {
                if (input->host == 5) {
                    const int64_t w = _constraintNode[n];
                    if (input->object >= graph.writtenInputs.size() ||
                        !graph.writtenInputs[input->object] ||
                        graph.writtenInputs[input->object]->kind != 0 ||
                        _constraintSolve[n] >= 0 || !_ConstraintCommit(w) ||
                        _ConstraintAt(w).deltaBase !=
                            int32_t(graph.writtenInputs[input->object]->object))
                        return _Bad("op_graph.nodes[" + _N(n) +
                                    "]: written input " + _N(input->object) +
                                    " is no delta base its node measures "
                                    "against");
                    continue;
                }
                if (input->host != 4)
                    continue;
                const fb::RigExecWireOpLookup &entry =
                    *graph.lookups[input->object];
                if (entry.source != 5) {
                    owned.push_back(input->object);
                    continue;
                }
                for (int32_t e = 0; e < entry.part; ++e)
                    owned.push_back(entry.object + uint32_t(e));
            }
            for (const uint32_t at : owned) {
                const fb::RigExecWireOpLookup &lookup = *graph.lookups[at];
                const auto bad = [&](const char *why) {
                    return _Bad("op_graph.nodes[" + _N(n) + "]: lookup " +
                                _N(at) + why);
                };
                const int64_t refresh = _refreshOf[n];
                if (refresh >= 0 && _f.pose &&
                    _Has(_f.pose->providerRefreshes, refresh)) {
                    const auto &r = _f.pose->providerRefreshes[size_t(refresh)];
                    bool owns = false;
                    if (lookup.source == 1) {
                        owns = lookup.object ==
                               (lookup.part ? r.baseRead : r.finRead);
                        for (const auto &carry : r.carries)
                            owns = owns || lookup.object ==
                                               (lookup.part ? carry.baseRead
                                                            : carry.finRead);
                    } else if (lookup.source == 13) {
                        for (const auto &prior : r.priorConstraints)
                            owns =
                                owns || (lookup.read == 3 &&
                                         lookup.object == prior.first &&
                                         lookup.part == int32_t(prior.second));
                    } else if (lookup.source == 14) {
                        owns = int64_t(lookup.object) == refresh;
                    } else if (lookup.source == 15) {
                        for (const auto &carry : r.carries)
                            owns =
                                owns || std::find(carry.blockingSlots.begin(),
                                                  carry.blockingSlots.end(),
                                                  int32_t(lookup.object)) !=
                                            carry.blockingSlots.end();
                    }
                    if (!owns)
                        return bad(" reads what its node's provider refresh "
                                   "does not");
                    continue;
                }
                if (lookup.source == 14 || lookup.source == 15)
                    return bad(" reads a refresh input on a node that "
                               "refreshes no provider");
                if (lookup.source == 16) {
                    if (_providerOpOf[n] != int64_t(lookup.object))
                        return bad(" reads the inputs of a provider operation "
                                   "its node does not run");
                    continue;
                }
                if (lookup.source == 17) {
                    if (_answerOf[n] != int64_t(lookup.object))
                        return bad(" reads the candidates of a provider value "
                                   "its node does not answer");
                    continue;
                }
                const int64_t object = int64_t(lookup.object);
                const int64_t record = _frameRecordOf[n];
                const fb::FrameRecord *frame =
                    record >= 0 && _f.pose &&
                            _Has(_f.pose->frameRecords, record)
                        ? &_f.pose->frameRecords[size_t(record)]
                        : nullptr;
                if (lookup.source == 12) {
                    if (_providerSlotOf[n] >= 0
                            ? object != _providerSlotOf[n]
                            : !frame || lookup.object != frame->slot())
                        return bad(" reads a rest frame of a slot its node "
                                   "does not store");
                    continue;
                }
                if (lookup.source == 13) {
                    if (!frame || lookup.object != frame->commit())
                        return bad(" reads the gates of a commit its node's "
                                   "record does not name");
                    continue;
                }
                if (lookup.source == 35) {
                    if (_solverOf[n] != object)
                        return bad(" reads a solver its node does not run");
                    continue;
                }
                if (lookup.source == 1 && _solverOf[n] >= 0) {
                    const auto &solver = _f.pose->solvers[size_t(_solverOf[n])];
                    const auto reads = [&](int32_t slot, uint32_t version) {
                        return slot >= 0 && lookup.object == version;
                    };
                    if (lookup.part != 0 ||
                        !(reads(solver.start, solver.startRead) ||
                          reads(solver.root, solver.rootRead) ||
                          reads(solver.mid, solver.midRead) ||
                          reads(solver.end, solver.endRead) ||
                          reads(solver.pole, solver.poleRead)))
                        return bad(" reads a pose frame its solver does "
                                   "not read");
                    continue;
                }
                if (lookup.source == 1 && _providerSlotOf[n] >= 0)
                    continue;
                if (lookup.source == 1 && _constraintSolve[n] >= 0) {
                    if (lookup.part != 0 ||
                        lookup.object !=
                            _f.pose->commits[size_t(_constraintSolve[n])]
                                .targetRead)
                        return bad(" reads a pose frame other than its "
                                   "constraint's target");
                    continue;
                }
                if (_ConstraintLookup(lookup.source)) {
                    const bool present = lookup.source == 22 &&
                                         lookup.read == 32 &&
                                         _commitNode[n] == object;
                    if (_constraintNode[n] != object && !present)
                        return bad(" reads a constraint its node does not "
                                   "solve");
                    continue;
                }
                if (lookup.source == 1 && record >= 0) {
                    if (!frame || lookup.part != 0 ||
                        lookup.object != frame->version())
                        return bad(" reads a pose frame other than its "
                                   "record's version");
                    continue;
                }
                if (lookup.source == 0) {
                    const size_t c = _propertyChainOf[n];
                    if (c == kNoProperty || lookup.object != c ||
                        (lookup.read == 0
                             ? _propertyPartOf[n] != 1
                             : lookup.part != int32_t(_propertyPartOf[n]) - 1))
                        return bad(" reads a property revision its node does "
                                   "not run");
                } else if (lookup.source == 1) {
                    ++poses;
                    if (lookup.object >= (lookup.part ? _basePool : _finPool))
                        return bad(" reads no pose frame of the program");
                    if (_placementSlot[n] >= 0)
                        continue;
                    if (lookup.part == 0 &&
                        _presentedFin.count(lookup.object) != 0)
                        continue;
                    const int64_t w = _packetObject[n];
                    const int32_t slot =
                        w >= 0 && _f.geometry &&
                                _Has(_f.geometry->weightObjects, w)
                            ? _f.geometry->weightObjects[size_t(w)].providerSlot
                            : -1;
                    if (slot < 0 || size_t(slot) >= _bodyBaseLast.size() ||
                        lookup.part != 1 ||
                        lookup.object != _bodyBaseLast[size_t(slot)])
                        return bad(" reads a pose frame its node's step does "
                                   "not read");
                } else if (lookup.source == 2) {
                    if (_packetObject[n] != object)
                        return bad(" reads a weight its node does not build");
                } else if (lookup.source == 3) {
                    if (_fieldNode[n] < 0)
                        continue;
                    const auto &field =
                        _f.geometry->weightFields[size_t(_fieldNode[n])];
                    if (field.form != fb::WeightFieldForm::Revision ||
                        !_Has(_f.geometry->revisionIndex, field.consumer) ||
                        _f.geometry->revisionIndex[size_t(field.consumer)]
                                .first != int32_t(lookup.object) ||
                        _f.geometry->revisionIndex[size_t(field.consumer)]
                                .second != lookup.part)
                        return bad(" reads points other than those entering "
                                   "its field's consumer");
                } else if (lookup.source == 4 && _fieldNode[n] != object) {
                    return bad(" reads a field its node does not weigh");
                } else if ((lookup.source == 10 || lookup.source == 38) &&
                           stores[n] != object) {
                    return bad(" reads the inputs of a revision its node does "
                               "not store");
                } else if (lookup.source == 18 && _commitNode[n] != object) {
                    return bad(" reads a commit its node does not write "
                               "back");
                } else if (lookup.source == 27 && _avarNode[n] != object) {
                    return bad(" reads the avar bindings of a slot its node "
                               "does not store");
                } else if (lookup.source == 28 &&
                           _checkpointNode[n] != object) {
                    return bad(" reads the inputs of a checkpoint its node "
                               "does not store");
                } else if (lookup.source == 29 &&
                           _interpolatorNode[n] != object) {
                    return bad(" reads the inputs of a pose interpolator its "
                               "node does not store");
                } else if (lookup.source == 40 && _derivedNode[n] != object) {
                    return bad(" reads the inputs of a derived target its "
                               "node does not store");
                } else if (lookup.source == 30 && _restNode[n] != object) {
                    return bad(" reads the rest inputs of a compose group its "
                               "node does not store");
                } else if (lookup.source == 31 && _ladderNode[n] != object) {
                    return bad(" reads the ladder inputs of a compose group "
                               "its node does not store");
                }
            }
            if (_placementSlot[n] >= 0 && poses != 1)
                return _Bad("op_graph.nodes[" + _N(n) +
                            "]: places a volume "
                            "from " +
                            _N(poses) + " pose version lookups");
        }
        return true;
    }

    bool _Bad(std::string what)
    {
        _error = std::move(what);
        return false;
    }

    // ----------------------------------------------------------- helpers

    bool _PathId(uint32_t id, unsigned roles, const std::string &row,
                 const char *field, long index = -1)
    {
        if (id >= _f.paths.size()) {
            return _Bad(_At(row, field, index) + ": path id " + _N(id) +
                        " out of range (" + _N(_f.paths.size()) + " paths)");
        }
        unsigned role = _Zero;
        if (id != 0) {
            switch (_f.paths[id].kind()) {
            case PathKind::Prim:
                role = _Prim;
                break;
            case PathKind::Property:
                role = _Property;
                break;
            case PathKind::Token:
                role = _Token;
                break;
            default:
                role = 0;
                break;
            }
        }
        if (!(roles & role)) {
            return _Bad(_At(row, field, index) + ": path id " + _N(id) +
                        " is not a " + _RoleNames(roles));
        }
        return true;
    }

    template <class Ids>
    bool _PathIds(const Ids &ids, unsigned roles, const std::string &row,
                  const char *field)
    {
        for (size_t k = 0; k < ids.size(); ++k) {
            if (!_PathId(ids[k], roles, row, field, long(k))) {
                return false;
            }
        }
        return true;
    }

    static std::string _RoleNames(unsigned roles)
    {
        std::string out;
        const auto add = [&](unsigned bit, const char *name) {
            if (roles & bit) {
                out += out.empty() ? "" : " or ";
                out += name;
            }
        };
        add(_Zero, "0");
        add(_Prim, "prim");
        add(_Property, "property");
        add(_Token, "token");
        return out;
    }

    /// An index into a table of \p count entries, or -1 when \p none.
    bool _Index(int64_t value, size_t count, bool none, const std::string &row,
                const char *field, long index = -1)
    {
        if ((none && value == -1) ||
            (value >= 0 && uint64_t(value) < uint64_t(count))) {
            return true;
        }
        return _Bad(_At(row, field, index) + ": " + std::to_string(value) +
                    " out of range (" + _N(count) + ")");
    }

    template <class Values>
    bool _Indices(const Values &values, size_t count, bool none,
                  const std::string &row, const char *field)
    {
        for (size_t k = 0; k < values.size(); ++k) {
            if (!_Index(int64_t(values[k]), count, none, row, field, long(k))) {
                return false;
            }
        }
        return true;
    }

    bool _Bools(const std::vector<uint8_t> &values, const std::string &row,
                const char *field)
    {
        for (size_t k = 0; k < values.size(); ++k) {
            if (values[k] > 1) {
                return _Bad(_At(row, field, long(k)) + ": " + _N(values[k]) +
                            " is not 0 or 1");
            }
        }
        return true;
    }

    bool _Size(size_t size, size_t want, const std::string &row,
               const char *field)
    {
        if (size != want) {
            return _Bad(_At(row, field) + ": " + _N(size) +
                        " entries, expected " + _N(want));
        }
        return true;
    }

    bool _Pool(uint32_t id, size_t poolSize, const std::string &row,
               const char *field)
    {
        if (id >= poolSize) {
            return _Bad(_At(row, field) + ": pool id " + _N(id) +
                        " out of range (" + _N(poolSize) + ")");
        }
        return true;
    }

    /// Every rule of one bound read: tag, mode and flags in range, the
    /// constant a value of the read's tag, the walk inside the slots and
    /// typed for the read (a scalar read walks an array slot only to take
    /// one element a PointElement candidate selects, an array read walks
    /// slots of its own tag), the pinned hop inside the
    /// walk and only where a Baked varying read takes it, override numbers
    /// only on Baked reads, a Raw read over one slot, and an array read Raw
    /// or Resolved, crossing no chain, with a pool constant. \p tag and
    /// \p modes are what the site admits.
    // File-owned proof index: no cross-file cache and no source queries.
    void _IndexSourceBackedOwners()
    {
        if (_sourceBackedIndexed)
            return;
        _sourceBackedIndexed = true;
        if (!_f.pose || !_f.slotMeta)
            return;
        using Key = std::tuple<uint8_t, uint32_t, int32_t, uint32_t>;
        struct Owners {
            std::set<size_t> rests, signs, constraints;
        };
        std::map<Key, Owners> sites;
        const auto direct = [&](const RigExecWireInput *read) {
            return read &&
                   read->flags == _Flags(fb::InputReadFlags::SourceBacked) &&
                   read->mode == ReadMode::Baked && read->sampleTime == 0 &&
                   read->selected == 0 && read->walk.size() == 1 &&
                   read->walk[0] < _f.inputs.size() &&
                   _f.inputs[read->walk[0]].type() == read->tag &&
                   (read->tag == InputTag::Double ||
                    read->tag == InputTag::Vec3d) &&
                   read->propertyCandidates.empty() &&
                   read->doubleCandidates.empty() &&
                   read->rawFallbackSlot == -1;
        };
        const auto key = [](const RigExecWireInput &read) {
            return Key{uint8_t(read.tag), read.constant, read.overrideIndex,
                       read.walk[0]};
        };
        const char *names[] = {SchemaAttrText::restTx, SchemaAttrText::restTy,
                               SchemaAttrText::restTz, SchemaAttrText::restRx,
                               SchemaAttrText::restRy, SchemaAttrText::restRz};
        for (size_t slot = 0;
             slot < _f.pose->ladders.size() && slot < _f.slotMeta->paths.size();
             ++slot) {
            const uint32_t path = _f.slotMeta->paths[slot];
            if (path >= _f.paths.size())
                continue;
            for (size_t k = 0;
                 k < _f.pose->ladders[slot].restAvars.size() && k < 6; ++k) {
                const auto *body = &_f.pose->ladders[slot].restAvars[k];
                if (direct(body) && body->tag == InputTag::Double &&
                    _SlotIs(int32_t(body->walk[0]), path, names[k])) {
                    _sourceBackedOwners.insert(body);
                    sites[key(*body)].rests.insert(slot);
                }
            }
            const auto *sign = _f.pose->ladders[slot].rotationSign.get();
            if (direct(sign) && sign->tag == InputTag::Vec3d &&
                _SlotIs(int32_t(sign->walk[0]), path,
                        SchemaAttrText::avarsRotationSign) &&
                sign->constant < _f.values.size() &&
                _f.values[sign->constant].tag == InputTag::Vec3d &&
                _f.values[sign->constant].vec3d &&
                (*_f.values[sign->constant].vec3d)[0] == 1.0 &&
                (*_f.values[sign->constant].vec3d)[1] == 1.0 &&
                (*_f.values[sign->constant].vec3d)[2] == 1.0) {
                _sourceBackedOwners.insert(sign);
                sites[key(*sign)].signs.insert(slot);
            }
        }
        for (size_t index = 0; index < _f.pose->constraints.size(); ++index) {
            const auto &constraint = _f.pose->constraints[index];
            const auto *body = constraint.offset.get();
            if (constraint.path < _f.paths.size() && direct(body) &&
                body->tag == InputTag::Vec3d &&
                _SlotIs(int32_t(body->walk[0]), constraint.path,
                        SchemaAttrText::inputsTranslationOffset)) {
                _sourceBackedOwners.insert(body);
                sites[key(*body)].constraints.insert(index);
            }
        }
        for (const auto &step : _f.steps) {
            if (step.object < 0)
                continue;
            for (const auto &read : step.headInputReads) {
                if (!direct(&read))
                    continue;
                const auto found = sites.find(key(read));
                if (found == sites.end())
                    continue;
                bool eligible = false;
                if (const int64_t restGroup = _RestGroupOf(step);
                    restGroup >= 0 &&
                    size_t(restGroup) < _f.pose->composeGroups.size()) {
                    const auto &group =
                        _f.pose->composeGroups[size_t(restGroup)];
                    if (group.begin >= 0 && group.end >= group.begin) {
                        const auto at = found->second.rests.lower_bound(
                            size_t(group.begin));
                        eligible = at != found->second.rests.end() &&
                                   *at < size_t(group.end);
                    }
                } else if (const int64_t ladderGroup = _LadderGroupOf(step);
                           ladderGroup >= 0 &&
                           size_t(ladderGroup) <
                               _f.pose->composeGroups.size()) {
                    const auto &group =
                        _f.pose->composeGroups[size_t(ladderGroup)];
                    if (group.begin >= 0 && group.end >= group.begin) {
                        const auto at = found->second.signs.lower_bound(
                            size_t(group.begin));
                        eligible = at != found->second.signs.end() &&
                                   *at < size_t(group.end);
                    }
                } else if (_ConstraintOf(step, true) >= 0 &&
                           size_t(_ConstraintOf(step, true)) <
                               _f.pose->walkSteps.size()) {
                    const auto &walk =
                        _f.pose->walkSteps[size_t(_ConstraintOf(step, true))];
                    eligible =
                        !walk.solverBatch && walk.index >= 0 &&
                        size_t(walk.index) < _f.pose->constraints.size() &&
                        found->second.constraints.count(size_t(walk.index)) !=
                            0;
                }
                if (eligible)
                    _sourceBackedOwners.insert(&read);
            }
        }
    }

    /// Whether \p input, a Vec3f read, takes one element of the Vec3f
    /// array in \p slot: a candidate on that slot answers through a
    /// PointElement read of that slot's points.
    bool _SelectsElement(const RigExecWireInput &input, uint32_t slot) const
    {
        if (input.tag != InputTag::Vec3f ||
            _f.inputs[slot].type() != InputTag::Vec3fArray)
            return false;
        for (const auto &candidate : input.propertyCandidates)
            if (candidate.slot == slot && candidate.crossDomain >= 0 &&
                size_t(candidate.crossDomain) < _f.crossDomainReads.size()) {
                const auto &cross =
                    _f.crossDomainReads[size_t(candidate.crossDomain)];
                if (cross.kind == fb::CrossDomainReadKind::PointElement &&
                    cross.source == _f.inputs[slot].name())
                    return true;
            }
        return false;
    }

    bool _Read(const RigExecWireInput *input, int tag, unsigned modes,
               const std::string &row, const char *field, long index = -1)
    {
        const auto where = [&] { return _At(row, field, index); };
        if (!input) {
            return _Bad(where() + ": missing");
        }
        if (input->tag > InputTag::MAX || input->mode > ReadMode::MAX ||
            input->sampleTime > 1 ||
            (input->flags & ~_Flags(fb::InputReadFlags::ANY)) != 0) {
            return _Bad(where() + ": tag, mode or flags out of range");
        }
        if ((input->flags & _Flags(fb::InputReadFlags::SourceBacked)) != 0 &&
            (input->flags != _Flags(fb::InputReadFlags::SourceBacked) ||
             input->mode != ReadMode::Baked || input->sampleTime != 0 ||
             input->selected != 0 || input->walk.size() != 1 ||
             (input->tag != InputTag::Double &&
              input->tag != InputTag::Vec3d) ||
             !input->propertyCandidates.empty() ||
             !input->doubleCandidates.empty() || input->rawFallbackSlot != -1))
            return _Bad(where() + ": invalid source-backed direct read");
        const bool array = RigExecFormatIsArrayTag(input->tag);
        if (tag == _AnyTag && array) {
            return _Bad(where() + ": tag " + _N(size_t(input->tag)) +
                        " is an array tag, which this site does not read");
        }
        if (tag == _AnyArrayTag && !array) {
            return _Bad(where() + ": tag " + _N(size_t(input->tag)) +
                        " is not an array tag");
        }
        if (tag >= 0 && input->tag != InputTag(tag)) {
            return _Bad(where() + ": tag " + _N(size_t(input->tag)) +
                        ", expected " + _N(size_t(tag)));
        }
        if (!(modes & (1u << unsigned(input->mode)))) {
            return _Bad(where() + ": read mode " + _N(size_t(input->mode)) +
                        " is not admitted here");
        }
        if (input->constant >= _f.values.size() ||
            _f.values[input->constant].tag != input->tag) {
            return _Bad(where() + ": constant " + _N(input->constant) +
                        " is not a value of the read's tag");
        }
        if (input->walk.size() > 32767) {
            return _Bad(where() + ": walk too long");
        }
        for (size_t k = 0; k < input->walk.size(); ++k) {
            if (input->walk[k] >= _f.inputs.size()) {
                return _Bad(where() + ".walk[" + _N(k) + "]: slot " +
                            _N(input->walk[k]) + " out of range (" +
                            _N(_f.inputs.size()) + " slots)");
            }
            const InputTag hop = _f.inputs[input->walk[k]].type();
            if (!array && RigExecFormatIsArrayTag(hop) &&
                !_SelectsElement(*input, input->walk[k])) {
                return _Bad(where() + ".walk[" + _N(k) + "]: slot " +
                            _N(input->walk[k]) +
                            " is an array input, which a scalar read never "
                            "walks");
            }
            if (array && hop != input->tag) {
                return _Bad(where() + ".walk[" + _N(k) + "]: slot " +
                            _N(input->walk[k]) + " holds " + _TagName(hop) +
                            ", not the read's " + _TagName(input->tag));
            }
        }
        const auto candidates = [&](const auto &list) {
            for (size_t k = 0; k < list.size(); ++k) {
                const auto &candidate = list[k];
                const auto kind = fb::PropertyCandidateKind(candidate.kind);
                if (candidate.slot >= _f.inputs.size() ||
                    candidate.kind >
                        uint8_t(fb::PropertyCandidateKind::PhasedRecord) ||
                    (kind == fb::PropertyCandidateKind::SlotOnly
                         ? candidate.version != -1
                         : candidate.version < 0))
                    return _Bad(where() + ": malformed property candidate");
                if (candidate.poseWeight < -1 ||
                    (candidate.poseWeight >= 0 &&
                     size_t(candidate.poseWeight) >=
                         _f.pose->poseWeightPaths.size()) ||
                    candidate.crossDomain < -1 ||
                    (candidate.crossDomain >= 0 &&
                     size_t(candidate.crossDomain) >=
                         _f.crossDomainReads.size()))
                    return _Bad(where() +
                                ": candidate typed source index out of range");
                if (candidate.poseWeight >= 0 && input->tag != InputTag::Float)
                    return _Bad(where() +
                                ": pose weight candidate requires Float read");
                if (candidate.poseWeight >= 0 && candidate.crossDomain >= 0)
                    return _Bad(
                        where() +
                        ": incompatible pose and cross-domain candidates");
                if (candidate.crossDomain >= 0) {
                    const auto &cross =
                        _f.crossDomainReads[size_t(candidate.crossDomain)];
                    if ((cross.kind == fb::CrossDomainReadKind::PointElement &&
                         input->tag != InputTag::Vec3f) ||
                        (cross.kind == fb::CrossDomainReadKind::Points &&
                         input->tag != InputTag::Vec3fArray) ||
                        (cross.kind == fb::CrossDomainReadKind::PoseFrame &&
                         input->tag != InputTag::Matrix4d))
                        return _Bad(
                            where() +
                            ": cross-domain candidate type differs from read");
                }
                const auto &slot = _f.inputs[candidate.slot];
                if (kind == fb::PropertyCandidateKind::ChainFinal) {
                    if (slot.chain() < 0 ||
                        size_t(slot.chain()) >= _f.propertyChains.size())
                        return _Bad(where() + ": candidate names no chain hop");
                    const auto &chain = _f.propertyChains[size_t(slot.chain())];
                    if (candidate.version !=
                        int32_t(chain.versionBase + chain.revisions.size()))
                        return _Bad(
                            where() +
                            ": candidate version is not its chain final");
                } else if (kind == fb::PropertyCandidateKind::PhasedRecord) {
                    if (slot.phased() < 0 ||
                        size_t(slot.phased()) >= _f.phasedConsumers.size() ||
                        candidate.version !=
                            int32_t(_f.phasedConsumers[size_t(slot.phased())]
                                        .version))
                        return _Bad(
                            where() +
                            ": candidate version is not its phased record");
                }
            }
            return true;
        };
        if (!candidates(input->propertyCandidates) ||
            !candidates(input->doubleCandidates))
            return false;
        for (const auto &candidate : input->doubleCandidates)
            if (candidate.poseWeight >= 0)
                return _Bad(
                    where() +
                    ": Double traversal cannot use Float pose publication");
        if (input->rawFallbackSlot < -1 ||
            (input->rawFallbackSlot >= 0 &&
             size_t(input->rawFallbackSlot) >= _f.inputs.size()) ||
            (!input->doubleCandidates.empty() &&
             input->tag != InputTag::Float && input->tag != InputTag::Bool) ||
            (input->mode == ReadMode::Raw &&
             (!input->propertyCandidates.empty() ||
              !input->doubleCandidates.empty())))
            return _Bad(where() +
                        ": invalid property binding fallback or double tail");
        _readUses.emplace_back(input, where());
        if (array) {
            if (input->mode != ReadMode::Raw &&
                input->mode != ReadMode::Resolved) {
                return _Bad(where() + ": an array read is Raw or Resolved");
            }
            if ((input->flags & (_Flags(fb::InputReadFlags::ViaChain) |
                                 _Flags(fb::InputReadFlags::LongWay))) != 0) {
                return _Bad(where() + ": an array read crosses no chain "
                                      "and reads no long way");
            }
        }
        const bool baked = input->mode == ReadMode::Baked;
        const bool varying =
            (input->flags & _Flags(fb::InputReadFlags::Varying)) != 0;
        const bool longWay =
            (input->flags & _Flags(fb::InputReadFlags::LongWay)) != 0;
        const bool sourceBacked =
            (input->flags & _Flags(fb::InputReadFlags::SourceBacked)) != 0;
        if (sourceBacked) {
            if (input->flags != _Flags(fb::InputReadFlags::SourceBacked) ||
                !baked || input->sampleTime != 0 || input->selected != 0 ||
                input->walk.size() != 1 ||
                (input->tag != InputTag::Double &&
                 input->tag != InputTag::Vec3d) ||
                !input->propertyCandidates.empty() ||
                !input->doubleCandidates.empty() ||
                input->rawFallbackSlot != -1 ||
                _f.inputs[input->walk[0]].type() != input->tag)
                return _Bad(where() + ": invalid source-backed direct read");
            _IndexSourceBackedOwners();
            const bool owner = _sourceBackedOwners.count(input) != 0;
            if (!owner)
                return _Bad(
                    where() +
                    ": source-backed read has no eligible numeric owner");
        }
        if (input->selected < -1 ||
            (input->selected >= 0 &&
             (size_t(input->selected) >= input->walk.size() || !baked ||
              (!varying && !sourceBacked) || longWay))) {
            return _Bad(where() + ": selected " +
                        std::to_string(input->selected) +
                        " is not a pinned hop of a Baked varying read");
        }
        if (!baked && longWay) {
            return _Bad(where() + ": LongWay on a read that is not Baked");
        }
        if (input->mode == ReadMode::Raw && input->walk.size() != 1) {
            return _Bad(where() + ": a Raw read walks exactly one slot");
        }
        if (input->overrideIndex != -1) {
            if (!baked || input->overrideIndex < 0 ||
                uint32_t(input->overrideIndex) >= _overrideCount ||
                input->walk.empty()) {
                return _Bad(where() + ": override number " +
                            std::to_string(input->overrideIndex) +
                            " on a read that cannot hold it (" +
                            _N(_overrideCount) + " override numbers)");
            }
            _overrideUses.push_back(uint32_t(input->overrideIndex));
        }
        return true;
    }

    bool _ReadPtr(const std::unique_ptr<RigExecWireInput> &input, int tag,
                  unsigned modes, const std::string &row, const char *field)
    {
        return _Read(input.get(), tag, modes, row, field);
    }

    bool _Phase(const RigExecWireReadPhase &phase, const std::string &row,
                const char *field, long index = -1)
    {
        if (phase.kind > uint8_t(fb::ReadPhaseKind::MAX)) {
            return _Bad(_At(row, field, index) + ": read phase kind " +
                        _N(phase.kind) + " out of range");
        }
        return _PathId(phase.prim, _AnyPath, row, field, index);
    }

    /// A space switch's read version: present, its anchor -1 or a slot,
    /// and each recompose entry a slot the compose has avars for.
    bool _FrameVersion(const fb::RigExecWireFrameVersion *read,
                       const std::string &where)
    {
        if (!read) {
            return _Bad(where + ": missing");
        }
        if (!_Index(read->context, _f.pose->spaceCheckpoints.size(), true,
                    where, "context"))
            return false;
        if (read->context >= 0) {
            if (read->anchor != -1 || !read->recompose.empty())
                return _Bad(where +
                            ": checkpoint read also carries an inline version");
            return true;
        }
        if (!read->recompose.empty())
            return _Bad(
                where +
                ": inline recomposition requires a checkpoint operation");
        if (!_Index(read->anchor, _slots, true, where, "anchor") ||
            !_Indices(read->recompose, _slots, false, where, "recompose")) {
            return false;
        }
        for (size_t k = 0; k < read->recompose.size(); ++k) {
            if (_f.slotMeta->slotKind[size_t(read->recompose[k])] !=
                fb::SlotKind::FirstFramePose) {
                return _Bad(_At(where, "recompose", long(k)) +
                            ": not a FirstFramePose slot");
            }
        }
        return true;
    }

    /// The version of a world source or of a missing space: the compose
    /// never reads it, and the program leaves it at {-1, []}.
    bool _UnreadVersion(const fb::RigExecWireFrameVersion &read,
                        const std::string &where)
    {
        if (read.context != -1 || read.anchor != -1 ||
            !read.recompose.empty()) {
            return _Bad(where + ": reads no slot, so its version is "
                                "{-1, []}");
        }
        return true;
    }

    /// Scheduling belongs to the serialized typed producer graph. Switch
    /// descriptor enumeration does not choose a provider version.
    bool _ResolvedAnchor(const fb::RigExecWireFrameVersion &,
                         const std::vector<int32_t> &, size_t,
                         const std::string &)
    {
        return true;
    }

    bool _ClusterSet(const fb::RigExecWireClusterSet *set,
                     const std::string &where)
    {
        if (!set) {
            return _Bad(where + ": missing");
        }
        if (set->clusters != _clusters ||
            set->words.size() != (_clusters + 63) / 64) {
            return _Bad(where + ": covers " + _N(set->clusters) +
                        " clusters in " + _N(set->words.size()) +
                        " words; the program has " + _N(_clusters));
        }
        if (_clusters % 64 != 0 &&
            (set->words.back() >> (_clusters % 64)) != 0) {
            return _Bad(where + ": bits set past the last cluster");
        }
        return true;
    }

    // -------------------------------------------------------- the rules

    bool _Root()
    {
        if (_f.formatVersion != RigExecFormatVersion) {
            return _Bad("format_version is " + _N(_f.formatVersion) +
                        "; this reader reads " + _N(RigExecFormatVersion));
        }
        if (!_f.slotMeta || !_f.constants || !_f.clustering || !_f.cones ||
            !_f.pose || !_f.geometry || !_f.commonGraph) {
            return _Bad("a required root table is missing");
        }
        _slots = _f.slotMeta->paths.size();
        _clusters = _f.clustering->clusters.size();
        _steps = _f.steps.size();
        _chains = _f.geometry->chains.size();
        for (const auto &chain : _f.geometry->chains) {
            _revisions += chain.revisions.size();
            _derived += chain.derived.size();
        }
        _weights = _f.geometry->weightObjects.size();
        while (_stepBacked < _weights &&
               !_f.geometry->weightObjects[_stepBacked].envelopeOnly) {
            ++_stepBacked;
        }
        _overrideCount = _f.pose->overrideCount;
        // A windowed op names a step, and reads at most the longest window any
        // windowed operation may ask for.
        for (size_t w = 0; w < _f.windowedOps.size(); ++w) {
            const auto &op = _f.windowedOps[w];
            if (op.step < 0 || size_t(op.step) >= _steps)
                return _Bad(_At("windowed_ops", "step", long(w)) +
                            ": out of range");
            if (op.frames == 0 || op.frames > RigExecHarmonicsMaxWindowFrames)
                return _Bad(_At("windowed_ops", "frames", long(w)) +
                            ": out of range");
        }
        // Published scalar primvars name distinct float or double property
        // chains.
        {
            std::vector<char> seen(_f.propertyChains.size(), 0);
            for (size_t k = 0; k < _f.scalarPrimvarChains.size(); ++k) {
                const uint32_t c = _f.scalarPrimvarChains[k];
                if (size_t(c) >= _f.propertyChains.size() || seen[c] ||
                    (_f.propertyChains[c].valueType !=
                         fb::PropertyValueType::Float &&
                     _f.propertyChains[c].valueType !=
                         fb::PropertyValueType::Double))
                    return _Bad(
                        _At("scalar_primvar_chains", "", long(k)) +
                        ": not a distinct float or double property chain");
                seen[c] = 1;
            }
        }
        return true;
    }

    /// Whether text(a) < text(b) byte-wise, for prim and property nodes of a
    /// valid tree, without composing either text: both walk up to their
    /// common ancestor, then the first differing byte decides. Over a
    /// sorted sequence the walks visit each node at most twice in all.
    bool _TextLess(uint32_t a, uint32_t b) const
    {
        constexpr uint32_t none = UINT32_MAX;
        // x and y climb from a and b; the two nodes below each, on its
        // path, are kept for the bytes that follow the common prefix.
        uint32_t x = a, xChild = none, xGrandchild = none;
        uint32_t y = b, yChild = none, yGrandchild = none;
        const auto up = [&](uint32_t &at, uint32_t &child,
                            uint32_t &grandchild) {
            grandchild = child;
            child = at;
            at = _f.paths[at].parent();
        };
        while (_depth[x] > _depth[y]) {
            up(x, xChild, xGrandchild);
        }
        while (_depth[y] > _depth[x]) {
            up(y, yChild, yGrandchild);
        }
        if (x == y) {
            // Equal, or one is an ancestor and its text a proper prefix.
            return x == a && a != b;
        }
        while (x != y) {
            up(x, xChild, xGrandchild);
            up(y, yChild, yGrandchild);
        }
        // xChild and yChild are distinct children of the common ancestor:
        // the texts agree up to their separators.
        const auto separator = [&](uint32_t node) {
            return _f.paths[node].kind() == PathKind::Prim ? '/' : '.';
        };
        if (separator(xChild) != separator(yChild)) {
            return separator(xChild) < separator(yChild);
        }
        const std::string &nameA = _f.names[_f.paths[xChild].name()];
        const std::string &nameB = _f.names[_f.paths[yChild].name()];
        const size_t common = std::min(nameA.size(), nameB.size());
        const int order = std::memcmp(nameA.data(), nameB.data(), common);
        if (order != 0) {
            return order < 0;
        }
        // Names are unique, so one is a proper prefix of the other; the
        // shorter text continues with a separator, or ends (-1).
        const auto next = [&](uint32_t grandchild) {
            return grandchild == none ? -1 : int(separator(grandchild));
        };
        if (nameA.size() < nameB.size()) {
            return next(xGrandchild) < int((unsigned char)nameB[common]);
        }
        if (nameB.size() < nameA.size()) {
            return int((unsigned char)nameA[common]) < next(yGrandchild);
        }
        return false;
    }

    /// The path tree: names and nodes, every node unique and canonical so
    /// equal ids mean equal text; then every node's depth.
    bool _Paths()
    {
        if (_f.names.empty() || !_f.names[0].empty()) {
            return _Bad("names[0] is not the empty string");
        }
        std::unordered_set<std::string_view> names;
        names.reserve(_f.names.size());
        for (size_t k = 1; k < _f.names.size(); ++k) {
            if (_f.names[k].empty() ||
                !names.insert(std::string_view(_f.names[k])).second) {
                return _Bad("names[" + _N(k) + "] is empty or repeated");
            }
        }
        if (_f.paths.empty() || _f.paths[0].parent() != 0 ||
            _f.paths[0].name() != 0 || _f.paths[0].kind() != PathKind::None) {
            return _Bad("paths[0] is not {0, 0, None}");
        }
        std::vector<std::tuple<uint32_t, uint32_t, uint8_t>> keys;
        keys.reserve(_f.paths.size());
        for (size_t i = 1; i < _f.paths.size(); ++i) {
            const fb::PathNode &node = _f.paths[i];
            const std::string where = "paths[" + _N(i) + "]";
            if (node.name() == 0 || node.name() >= _f.names.size()) {
                return _Bad(where + ": name " + _N(node.name()) +
                            " out of range");
            }
            const std::string &name = _f.names[node.name()];
            const bool component =
                name.find_first_of("/.") == std::string::npos;
            switch (node.kind()) {
            case PathKind::Prim:
                if (node.parent() >= i ||
                    (node.parent() != 0 &&
                     _f.paths[node.parent()].kind() != PathKind::Prim) ||
                    !component) {
                    return _Bad(where + ": malformed prim node");
                }
                break;
            case PathKind::Property:
                if (node.parent() == 0 || node.parent() >= i ||
                    _f.paths[node.parent()].kind() != PathKind::Prim ||
                    !component) {
                    return _Bad(where + ": malformed property node");
                }
                break;
            case PathKind::Token:
                if (node.parent() != 0) {
                    return _Bad(where + ": a token node has a parent");
                }
                break;
            default:
                return _Bad(where + ": kind " + _N(size_t(node.kind())) +
                            " out of range");
            }
            keys.emplace_back(node.parent(), node.name(), uint8_t(node.kind()));
        }
        std::sort(keys.begin(), keys.end());
        if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
            return _Bad("paths: two nodes name the same path");
        }
        // Depths, not texts: composing every text costs the square of the
        // tree's depth.
        _depth.assign(_f.paths.size(), 0);
        for (size_t i = 1; i < _f.paths.size(); ++i) {
            _depth[i] = _depth[_f.paths[i].parent()] + 1;
        }
        return _PathId(_f.rig, _Prim, "file", "rig");
    }

    bool _Values()
    {
        if (_f.values.empty() || _f.values[0].tag != InputTag::Double ||
            _f.values[0].bits != 0) {
            return _Bad("values[0] is not Double +0.0");
        }
        for (size_t i = 0; i < _f.values.size(); ++i) {
            const fb::RigExecWireValue &value = _f.values[i];
            const std::string where = "values[" + _N(i) + "]";
            if (value.tag > InputTag::MAX) {
                return _Bad(where + ": tag out of range");
            }
            if (bool(value.matrix) != (value.tag == InputTag::Matrix4d) ||
                bool(value.vec3d) != (value.tag == InputTag::Vec3d) ||
                bool(value.vec3f) != (value.tag == InputTag::Vec3f) ||
                bool(value.vec3i) != (value.tag == InputTag::Vec3i)) {
                return _Bad(where + ": its members do not match its tag");
            }
            if (RigExecFormatIsArrayTag(value.tag)) {
                if (!_ArrayValue(value, where)) {
                    return false;
                }
                continue;
            }
            if (value.array != 0) {
                return _Bad(where + ": an array pool id on a scalar value");
            }
            bool ok = true;
            switch (value.tag) {
            case InputTag::Bool:
                ok = value.bits <= 1;
                break;
            case InputTag::Float:
            case InputTag::Int:
                ok = (value.bits >> 32) == 0;
                break;
            case InputTag::Token:
                ok = (value.bits >> 32) == 0;
                if (ok && !_PathId(uint32_t(value.bits), _TokenOrZero, where,
                                   "bits")) {
                    return false;
                }
                break;
            case InputTag::Matrix4d:
            case InputTag::Vec3d:
            case InputTag::Vec3f:
                ok = value.bits == 0;
                break;
            default:
                break;
            }
            if (!ok) {
                return _Bad(where + ": bits do not fit the tag");
            }
        }
        return true;
    }

    /// The pool an array tag's elements live in, by size.
    size_t _PoolSize(InputTag tag) const
    {
        switch (tag) {
        case InputTag::IntArray:
            return _f.intArrays.size();
        case InputTag::FloatArray:
            return _f.floatArrays.size();
        case InputTag::DoubleArray:
            return _f.doubleArrays.size();
        case InputTag::Vec2fArray:
            return _f.vec2fArrays.size();
        case InputTag::Vec3fArray:
            return _f.vec3fArrays.size();
        case InputTag::Vec3dArray:
            return _f.vec3dArrays.size();
        case InputTag::Matrix4dArray:
            return _f.matrix4dArrays.size();
        case InputTag::TokenArray:
            return _f.tokenArrays.size();
        case InputTag::BoolArray:
            return _f.boolArrays.size();
        default:
            return 0;
        }
    }

    /// An array value: no bits, and its elements in the pool of its tag.
    bool _ArrayValue(const fb::RigExecWireValue &value,
                     const std::string &where)
    {
        if (value.bits != 0) {
            return _Bad(where + ": bits or members on an array value");
        }
        return _Pool(value.array, _PoolSize(value.tag), where, "array");
    }

    bool _Pools()
    {
        const auto first = [&](const auto &pool, const char *name) {
            if (pool.empty() || !pool[0].v.empty()) {
                return _Bad(std::string(name) + "[0] is not the empty array");
            }
            return true;
        };
        return first(_f.intArrays, "int_arrays") &&
               first(_f.floatArrays, "float_arrays") &&
               first(_f.doubleArrays, "double_arrays") &&
               first(_f.vec2fArrays, "vec2f_arrays") &&
               first(_f.vec3fArrays, "vec3f_arrays") &&
               first(_f.vec3dArrays, "vec3d_arrays") &&
               first(_f.matrix4dArrays, "matrix4d_arrays") &&
               first(_f.tokenArrays, "token_arrays") &&
               first(_f.boolArrays, "bool_arrays") &&
               std::all_of(_f.boolArrays.begin(), _f.boolArrays.end(),
                           [](const auto &row) {
                               return std::all_of(
                                   row.v.begin(), row.v.end(),
                                   [](uint8_t value) { return value <= 1; });
                           });
    }

    /// The input list: typed defaults, back references to the chains and
    /// phased consumers, the listed prefix sorted by path text, unique
    /// names.
    bool _Slots()
    {
        if (_f.listedInputs > _f.inputs.size()) {
            return _Bad("listed_inputs exceeds the input count");
        }
        std::vector<uint8_t> named(_f.paths.size(), 0);
        for (size_t i = 0; i < _f.inputs.size(); ++i) {
            const fb::InputSlot &slot = _f.inputs[i];
            const std::string where = "inputs[" + _N(i) + "]";
            if (!_PathId(slot.name(), _Property, where, "name")) {
                return false;
            }
            if (named[slot.name()]) {
                return _Bad(where + ": a second slot for " +
                            RigExecFormatPathText(_f, slot.name()));
            }
            named[slot.name()] = 1;
            if (slot.type() >= InputTag::Vec3dArray && i < _f.listedInputs)
                return _Bad(where + ": provider-only values cannot be public");
            const bool listed =
                (slot.flags() & uint8_t(fb::InputSlotFlags::Listed)) != 0;
            if (slot.type() > InputTag::MAX ||
                (slot.flags() & ~uint8_t(fb::InputSlotFlags::ANY)) != 0 ||
                slot.value() >= _f.values.size() ||
                _f.values[slot.value()].tag != slot.type() ||
                listed != (i < _f.listedInputs)) {
                return _Bad(where + ": malformed type, flags or default");
            }
            if (RigExecFormatIsArrayTag(slot.type()) &&
                (slot.chain() != -1 || slot.phased() != -1)) {
                return _Bad(where + ": an array slot names a chain or a "
                                    "phased consumer");
            }
            if (slot.chain() != -1 &&
                (slot.chain() < 0 ||
                 size_t(slot.chain()) >= _f.propertyChains.size() ||
                 _f.propertyChains[size_t(slot.chain())].target != i)) {
                return _Bad(where + ": names a chain that does not "
                                    "target it");
            }
            if (slot.phased() != -1 &&
                (slot.phased() < 0 ||
                 size_t(slot.phased()) >= _f.phasedConsumers.size() ||
                 _f.phasedConsumers[size_t(slot.phased())].consumer != i)) {
                return _Bad(where + ": names a phased consumer that does "
                                    "not publish at it");
            }
            if (i > 0 && i < _f.listedInputs &&
                !_TextLess(_f.inputs[i - 1].name(), slot.name())) {
                return _Bad(where + ": listed inputs are not sorted by "
                                    "path text");
            }
        }
        return true;
    }

    bool _SlotMeta()
    {
        const fb::RigExecWireSlotMeta &m = *_f.slotMeta;
        const std::string row = "slot_meta";
        if (!_PathIds(m.paths, _Prim, row, "paths") ||
            !_Size(m.slotKind.size(), _slots, row, "slot_kind") ||
            !_Size(m.providerActive.size(), _slots, row, "provider_active") ||
            !_Size(m.parent.size(), _slots, row, "parent") ||
            !_Size(m.propParent.size(), _slots, row, "prop_parent") ||
            !_Size(m.needFinal.size(), _slots, row, "need_final") ||
            !_Size(m.needBase.size(), _slots, row, "need_base") ||
            !_Indices(m.parent, _slots, true, row, "parent") ||
            !_Indices(m.propParent, _slots, true, row, "prop_parent") ||
            !_Bools(m.needFinal, row, "need_final") ||
            !_Bools(m.needBase, row, "need_base")) {
            return false;
        }
        if (!_Bools(m.providerActive, row, "provider_active"))
            return false;
        for (size_t k = 0; k < m.slotKind.size(); ++k) {
            if (m.slotKind[k] > fb::SlotKind::MAX) {
                return _Bad(_At(row, "slot_kind", long(k)) + ": out of range");
            }
        }
        const auto pairs = [&](const std::vector<int32_t> &slots,
                               const std::vector<uint32_t> &paths,
                               const char *slotField, const char *pathField) {
            return _Size(paths.size(), slots.size(), row, pathField) &&
                   _Indices(slots, _slots, false, row, slotField) &&
                   _PathIds(paths, _Prim, row, pathField);
        };
        if (!pairs(m.xformSlots, m.xformPaths, "xform_slots", "xform_paths") ||
            !pairs(m.jointSlots, m.jointPaths, "joint_slots", "joint_paths") ||
            !pairs(m.controlSlots, m.controlPaths, "control_slots",
                   "control_paths") ||
            !_Size(m.solverArrayElements.size(), m.solverArrayPaths.size(), row,
                   "solver_array_elements") ||
            !_PathIds(m.solverArrayPaths, _AnyPath, row,
                      "solver_array_paths")) {
            return false;
        }
        if (!_Size(m.publicationRoles.size(), _slots, row,
                   "publication_roles") ||
            !_Indices(m.solverArrayElements, _f.pose->solvers.size(), false,
                      row, "solver_array_elements"))
            return false;
        std::vector<uint8_t> roles(_slots, 0);
        for (int slot : m.jointSlots)
            roles[size_t(slot)] |= uint8_t(1);
        for (int slot : m.controlSlots)
            roles[size_t(slot)] |= uint8_t(2);
        if (roles != m.publicationRoles)
            return _Bad(row + ": publication_roles differs from actual "
                              "joint/control membership");
        const auto permutation = [&](const std::vector<int32_t> &order,
                                     size_t count, const char *field) {
            if (!_Size(order.size(), count, row, field)) {
                return false;
            }
            std::vector<uint8_t> seen(count, 0);
            for (size_t k = 0; k < order.size(); ++k) {
                if (order[k] < 0 || size_t(order[k]) >= count ||
                    seen[size_t(order[k])]) {
                    return _Bad(_At(row, field, long(k)) +
                                ": not a permutation");
                }
                seen[size_t(order[k])] = 1;
            }
            return true;
        };
        return permutation(m.jointPublishOrder, m.jointSlots.size(),
                           "joint_publish_order") &&
               permutation(m.controlPublishOrder, m.controlSlots.size(),
                           "control_publish_order") &&
               permutation(m.solverPublishOrder, m.solverArrayPaths.size(),
                           "solver_publish_order");
    }

    bool _Constants()
    {
        const fb::RigExecWireConstants &c = *_f.constants;
        const std::string row = "constants";
        if (!_Size(c.restM.size(), _slots, row, "rest_m") ||
            !_Size(c.restPts.size(), _slots, row, "rest_pts") ||
            !_Size(c.restFrames.size(), _slots, row, "rest_frames") ||
            !_Size(c.selfD.size(), _slots, row, "self_d") ||
            !_Size(c.parentDinv.size(), _slots, row, "parent_dinv") ||
            !_Size(c.rotOrder.size(), _slots, row, "rot_order") ||
            !_Size(c.restRoundTrip.size(), _slots, row, "rest_round_trip") ||
            !_Size(c.defaultRoundTrip.size(), _slots, row,
                   "default_round_trip") ||
            !_Size(c.posedAuthored.size(), _slots, row, "posed_authored") ||
            !_Size(c.posedAuthoredM.size(), _slots, row, "posed_authored_m") ||
            !_Size(c.noScaleAvars.size(), _slots, row, "no_scale_avars") ||
            !_Size(c.avarConstants.size(), _slots * 11, row,
                   "avar_constants") ||
            !_Size(c.rotationSign.size(), _slots, row, "rotation_sign") ||
            !_PathIds(c.rotOrder, _TokenOrZero, row, "rot_order") ||
            !_Bools(c.posedAuthored, row, "posed_authored") ||
            !_Bools(c.noScaleAvars, row, "no_scale_avars")) {
            return false;
        }
        for (size_t k = 0; k < c.rotationSign.size(); ++k) {
            if (c.rotationSign[k] > 7) {
                return _Bad(_At(row, "rotation_sign", long(k)) +
                            ": more than three bits");
            }
        }
        return true;
    }

    /// "step N (<label>)", the program's name for a step in its refusals.
    std::string _StepName(size_t step) const
    {
        return "step " + _N(step) + " (" + RigExecFormatStepLabel(_f, step) +
               ")";
    }

    /// The volume slot the VolumePlacement node op step \p step runs
    /// places, or -1 for any other step.
    int64_t _PlacementSlotOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _placementSlot.size()
                   ? _placementSlot[size_t(step.object)]
                   : -1;
    }

    /// The weight object whose packet the op step \p step builds, or -1 for
    /// any other step.
    int64_t _FieldStoredBy(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _fieldStored.size()
                   ? _fieldStored[size_t(step.object)]
                   : -1;
    }

    /// The weight field the op step \p step weighs part of, or -1 for any
    /// other step.
    int64_t _FieldOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _fieldNode.size()
                   ? _fieldNode[size_t(step.object)]
                   : -1;
    }

    /// The frame record whose matrix the op step \p step stores, or -1 for
    /// any other step.
    int64_t _FrameRecordOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _frameRecordOf.size()
                   ? _frameRecordOf[size_t(step.object)]
                   : -1;
    }

    /// The provider refresh the op step \p step runs, or -1 for any other
    /// step.
    int64_t _RefreshOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _refreshOf.size()
                   ? _refreshOf[size_t(step.object)]
                   : -1;
    }

    /// The compose group whose rest the op step \p step stores, or -1 for
    /// any other step.
    int64_t _RestGroupOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _restNode.size()
                   ? _restNode[size_t(step.object)]
                   : -1;
    }

    /// The compose group whose first pose the op step \p step stores, or -1
    /// for any other step.
    int64_t _ComposeGroupOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _composeNode.size()
                   ? _composeNode[size_t(step.object)]
                   : -1;
    }

    /// The compose group whose ladder the op step \p step stores, or -1 for
    /// any other step.
    int64_t _LadderGroupOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _ladderNode.size()
                   ? _ladderNode[size_t(step.object)]
                   : -1;
    }

    /// The pose interpolator whose weights the op step \p step stores, or -1
    /// for any other step.
    int64_t _InterpolatorOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _interpolatorNode.size()
                   ? _interpolatorNode[size_t(step.object)]
                   : -1;
    }

    /// The space checkpoint whose switch frame the op step \p step stores,
    /// or -1 for any other step.
    int64_t _CheckpointOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _checkpointNode.size()
                   ? _checkpointNode[size_t(step.object)]
                   : -1;
    }

    /// The slot whose avars the op step \p step stores, or -1 for any
    /// other step.
    int64_t _AvarSlotOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _avarNode.size()
                   ? _avarNode[size_t(step.object)]
                   : -1;
    }

    /// The provider op whose result the op step \p step stores, or -1 for
    /// any other step.
    /// The provider value producer whose answer the op step \p step stores,
    /// or -1 for any other step.
    int64_t _AnswerOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _answerOf.size()
                   ? _answerOf[size_t(step.object)]
                   : -1;
    }

    /// The provider program's producers, as ProviderCandidates lookups and
    /// ProviderAnswer outputs number them.
    eval::spaces::ProviderProducers _Producers() const
    {
        eval::spaces::ProviderProducers producers;
        if (_f.providerProgram) {
            producers.operations = _f.providerProgram->ops.size();
            producers.sampled = _f.providerProgram->sampled.size();
            producers.external = _f.providerProgram->externalInputs.size();
            producers.routed = _f.providerProgram->routedInputs.size();
        }
        if (_f.pose)
            producers.frames = _f.pose->providerFrameInputs.size();
        return producers;
    }

    /// The provider value producer \p index names, or UINT64_MAX.
    uint64_t _AnsweredValue(uint64_t index) const
    {
        using Producer = eval::spaces::ProviderProducer;
        Producer part = Producer::Operation;
        size_t row = 0;
        if (!_Producers().Of(index, &part, &row))
            return UINT64_MAX;
        const auto &p = *_f.providerProgram;
        switch (part) {
        case Producer::Operation:
            return p.ops[row].output;
        case Producer::Sampled:
            return p.sampled[row].value;
        case Producer::External:
            return p.externalInputs[row].value;
        case Producer::Routed:
            return p.routedInputs[row].value;
        case Producer::PoseFrame:
            return _f.pose->providerFrameInputs[row].value;
        }
        return UINT64_MAX;
    }

    int64_t _ProviderOpOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _providerOpOf.size()
                   ? _providerOpOf[size_t(step.object)]
                   : -1;
    }

    int64_t _PacketObjectOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _packetObject.size()
                   ? _packetObject[size_t(step.object)]
                   : -1;
    }

    /// One VolumePlacement op step places one volume: its one write that
    /// slot of WeightFrames (WeightFramesBase for the base placement), and no
    /// other step placing the same slot. \p placer maps each slot to the
    /// step that places it, or -1.
    bool _VolumePlacement(size_t i, std::vector<int64_t> *placer)
    {
        const fb::RigExecWireStep &step = _f.steps[i];
        const uint32_t slot = uint32_t(_PlacementSlotOf(step));
        const auto domain = _placementBase[size_t(step.object)]
                                ? fb::SlotDomain::WeightFramesBase
                                : fb::SlotDomain::WeightFrames;
        const int64_t lookup = _placementLookup[size_t(step.object)];
        if (lookup < 0 || size_t(lookup) >= _f.opGraph->lookups.size() ||
            !_f.opGraph->lookups[size_t(lookup)] ||
            _f.opGraph->lookups[size_t(lookup)]->source != 1) {
            return _Bad(_StepName(i) + " places from no pose version lookup");
        }
        const fb::RigExecWireOpLookup &version =
            *_f.opGraph->lookups[size_t(lookup)];
        const auto frames =
            version.part ? fb::SlotDomain::PoseBase : fb::SlotDomain::PoseFin;
        if (std::none_of(step.reads.begin(), step.reads.end(),
                         [&](const fb::SlotRange &range) {
                             return range.domain() == frames &&
                                    range.begin() <= version.object &&
                                    version.object < range.end();
                         })) {
            return _Bad(_StepName(i) + " looks up " +
                        fb::EnumNameSlotDomain(frames) + "[" +
                        _N(version.object) + "], which it does not read");
        }
        if (step.writes.size() != 1 || step.writes[0].domain() != domain ||
            step.writes[0].begin() != slot ||
            step.writes[0].end() != slot + 1) {
            return _Bad(_StepName(i) + " writes other than WeightFrames[" +
                        _N(slot) + "]");
        }
        const int64_t first = (*placer)[slot];
        if (first >= 0) {
            return _Bad(_StepName(i) + " places volume slot " + _N(slot) +
                        " again; " + _StepName(size_t(first)) +
                        " already does");
        }
        (*placer)[slot] = int64_t(i);
        return true;
    }

    /// An op step storing a provider's or a frame record's matrix writes
    /// exactly the slots it stores, and declares the pose versions and
    /// commit tables its lookups read.
    bool _SpaceOp(size_t i)
    {
        const fb::RigExecWireStep &step = _f.steps[i];
        if (step.kind != fb::StepKind::OpNode || !_f.opGraph ||
            !_Has(_f.opGraph->nodes, step.object) ||
            !_f.opGraph->nodes[size_t(step.object)])
            return true;
        const uint64_t node = uint64_t(step.object);
        if (const int64_t answer = _AnswerOf(step); answer >= 0) {
            const uint64_t value = _AnsweredValue(uint64_t(answer));
            if (step.writes.size() != 1 ||
                step.writes[0].domain() != fb::SlotDomain::SpaceValue ||
                step.writes[0].begin() != value ||
                step.writes[0].end() != value + 1)
                return _Bad(_StepName(i) + " writes other than SpaceValue[" +
                            _N(value) + "]");
            return true;
        }
        if (const int64_t op = _ProviderOpOf(step); op >= 0) {
            const auto &provider = _f.providerProgram->ops[size_t(op)];
            if (step.writes.size() != 1 ||
                step.writes[0].domain() != fb::SlotDomain::SpaceValue ||
                step.writes[0].begin() != provider.output ||
                step.writes[0].end() != provider.output + 1)
                return _Bad(_StepName(i) + " writes other than SpaceValue[" +
                            _N(provider.output) + "]");
            for (const uint64_t input : provider.inputs)
                if (input != UINT64_MAX &&
                    !_Declares(i, fb::SlotDomain::SpaceValue, input))
                    return _Bad(_StepName(i) + " looks up SpaceValue[" +
                                _N(input) + "], which it does not read");
            return true;
        }
        const bool refresh = _RefreshOf(step) >= 0;
        if (_matrixStores.empty()) {
            // Index the matrix stores (targets 7 to 10) by node once,
            // instead of scanning every host output for every op step.
            _matrixStores.resize(_f.opGraph->nodes.size());
            const auto &outputs = _f.opGraph->hostOutputs;
            for (size_t k = 0; k < outputs.size(); ++k)
                if (outputs[k] && outputs[k]->target >= 7 &&
                    outputs[k]->target <= 10 &&
                    outputs[k]->node < _matrixStores.size())
                    _matrixStores[size_t(outputs[k]->node)].push_back(k);
        }
        std::set<std::pair<fb::SlotDomain, uint32_t>> stores;
        for (const size_t k : _matrixStores[size_t(node)])
            if (const auto &output = _f.opGraph->hostOutputs[k])
                stores.emplace(output->target == 7 ? fb::SlotDomain::FinalMatrix
                               : output->target == 8
                                   ? fb::SlotDomain::BaseMatrix
                                   : fb::SlotDomain::FrameMatrix,
                               output->object);
        if (stores.empty() && !refresh)
            return true;
        if (!refresh) {
            uint64_t written = 0;
            for (const fb::SlotRange &range : step.writes)
                written += uint64_t(range.end()) - range.begin();
            std::set<std::pair<fb::SlotDomain, uint32_t>> writes;
            if (written == stores.size())
                for (const fb::SlotRange &range : step.writes)
                    for (uint32_t slot = range.begin(); slot < range.end();
                         ++slot)
                        writes.emplace(range.domain(), slot);
            if (writes != stores)
                return _Bad(_StepName(i) + " writes other than the matrices "
                                           "it stores");
        }
        const auto declared = [&](const fb::RigExecWireOpLookup &lookup) {
            uint64_t object = lookup.object;
            if (lookup.source == 14) {
                if (!_Has(_f.pose->providerRefreshes, lookup.object))
                    return true;
                const auto &refresh = _f.pose->providerRefreshes[lookup.object];
                object = lookup.read ? refresh.currentValue : refresh.baseValue;
            }
            const auto domain =
                lookup.source == 13   ? fb::SlotDomain::CommitTable
                : lookup.source == 14 ? fb::SlotDomain::SpaceValue
                : lookup.part         ? fb::SlotDomain::PoseBase
                                      : fb::SlotDomain::PoseFin;
            return !(lookup.source == 1 || lookup.source == 13 ||
                     lookup.source == 14) ||
                   _Declares(i, domain, object) ||
                   _Bad(_StepName(i) + " looks up " +
                        fb::EnumNameSlotDomain(domain) + "[" + _N(object) +
                        "], which it does not read");
        };
        for (const auto &input : _f.opGraph->nodes[size_t(node)]->inputs) {
            if (!input || input->host != 4 ||
                !_Has(_f.opGraph->lookups, input->object) ||
                !_f.opGraph->lookups[size_t(input->object)])
                continue;
            const fb::RigExecWireOpLookup &lookup =
                *_f.opGraph->lookups[size_t(input->object)];
            if (lookup.source != 5) {
                if (!declared(lookup))
                    return false;
                continue;
            }
            for (int32_t e = 0; e < lookup.part; ++e) {
                const uint64_t at = uint64_t(lookup.object) + uint64_t(e);
                if (at < _f.opGraph->lookups.size() &&
                    _f.opGraph->lookups[size_t(at)] &&
                    !declared(*_f.opGraph->lookups[size_t(at)]))
                    return false;
            }
        }
        return true;
    }

    bool _Steps()
    {
        // The VolumePlacements step of each volume slot. With one step per
        // volume and no other writer of WeightFrames, the step graph's
        // producer check puts each volume's step before every reader of its
        // slot.
        std::vector<int64_t> placer(_slots, -1), basePlacer(_slots, -1);
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const fb::RigExecWireStep &step = _f.steps[i];
            const std::string row = "steps[" + _N(i) + "]";
            if (!*fb::EnumNameStepKind(step.kind)) {
                return _Bad(row + ": kind out of range");
            }
            if (!_Indices(step.overrideInputs, _overrideCount, false, row,
                          "override_inputs")) {
                return false;
            }
            for (const auto *ranges : {&step.reads, &step.writes}) {
                for (const fb::SlotRange &range : *ranges) {
                    if (!*fb::EnumNameSlotDomain(range.domain()) ||
                        range.begin() > range.end()) {
                        return _Bad(row + ": malformed slot range");
                    }
                }
            }
        }
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const fb::RigExecWireStep &step = _f.steps[i];
            if (!_SpaceOp(i))
                return false;
            if (const int64_t object = _PacketObjectOf(step); object >= 0) {
                size_t packets = 0;
                bool others = false;
                for (const fb::SlotRange &write : step.writes) {
                    if (write.domain() == fb::SlotDomain::WeightPacket &&
                        write.begin() == uint32_t(object) &&
                        write.end() == uint32_t(object) + 1)
                        ++packets;
                    else
                        others =
                            others || write.domain() != fb::SlotDomain::OpValue;
                }
                if (packets != 1 || others)
                    return _Bad(_StepName(i) +
                                " writes other than the WeightPacket of "
                                "weight object " +
                                _N(object));
                continue;
            }
            if (_PlacementSlotOf(step) >= 0) {
                if (!_VolumePlacement(i, _placementBase[size_t(step.object)]
                                             ? &basePlacer
                                             : &placer)) {
                    return false;
                }
                continue;
            }
            for (const fb::SlotRange &range : step.writes) {
                if (range.domain() == fb::SlotDomain::WeightFrames ||
                    range.domain() == fb::SlotDomain::WeightFramesBase) {
                    return _Bad(_StepName(i) +
                                " writes WeightFrames, which only a "
                                "VolumePlacement op step writes");
                }
            }
        }
        const std::vector<uint8_t> &volumes = _f.constants->noScaleAvars;
        for (size_t slot = 0; slot < volumes.size(); ++slot) {
            if (volumes[slot] &&
                ((placer[slot] < 0 &&
                  !_ExcludedValue(fb::SlotDomain::WeightFrames,
                                  uint32_t(slot))) ||
                 (basePlacer[slot] < 0 &&
                  !_ExcludedValue(fb::SlotDomain::WeightFramesBase,
                                  uint32_t(slot))))) {
                return _Bad(
                    "volume slot " + _N(slot) + " (" +
                    RigExecFormatPathText(_f, _f.slotMeta->paths[slot]) +
                    ") has no VolumePlacement op step");
            }
        }
        return true;
    }

    /// Every step and cluster index, edge order, producers, membership, the
    /// partition and the acyclic cluster graph: the rules the runtime's
    /// reader applies, in its words. It runs after the phase bindings, so a
    /// reader ordered before what it is bound to is named by the binding's
    /// own rule rather than as an unproduced read.
    bool _ExcludedValue(fb::SlotDomain domain, uint32_t slot) const
    {
        if (!_f.commonGraph)
            return false;
        for (uint64_t id : _f.commonGraph->excludedValues) {
            if (id >= _f.commonGraph->valueSpecs.size())
                continue;
            const auto &spec = _f.commonGraph->valueSpecs[size_t(id)];
            if (spec.domain == uint32_t(domain) && spec.slot == slot)
                return true;
        }
        return false;
    }

    bool _CrossDomainTables()
    {
        for (size_t i = 0; i < _f.crossDomainReads.size(); ++i) {
            const auto &read = _f.crossDomainReads[i];
            const std::string row = "cross_domain_reads[" + _N(i) + "]";
            if (!_Phase(read.phase, row, "phase"))
                return false;
            if (read.kind > fb::CrossDomainReadKind::Points ||
                !_PathId(read.consumer, _Property | _Prim, row, "consumer") ||
                !_PathId(read.source, _Property | _Prim, row, "source") ||
                !_PathId(read.reader, _Property | _Prim | _Zero, row, "reader"))
                return _Bad(row + ": invalid kind/owning paths");
            if (read.kind == fb::CrossDomainReadKind::PointElement ||
                read.kind == fb::CrossDomainReadKind::Points) {
                if (read.kind == fb::CrossDomainReadKind::PointElement &&
                    read.element < 0)
                    return _Bad(row + ": selected element is negative");
                for (const auto &candidate : read.points)
                    if (candidate.first < 0 ||
                        size_t(candidate.first) >= _f.geometry->chains.size() ||
                        candidate.second < 0 ||
                        size_t(candidate.second) >
                            _f.geometry->chains[size_t(candidate.first)]
                                .revisions.size())
                        return _Bad(
                            row +
                            ": points candidate exceeds actual chain versions");
                for (const auto &candidate : read.points) {
                    if (_f.geometry->chains[size_t(candidate.first)].target !=
                        read.source)
                        return _Bad(
                            row +
                            ": point candidate belongs to another source");
                    if (read.phase.kind == uint8_t(fb::ReadPhaseKind::Base) &&
                        candidate.second != 0)
                        return _Bad(
                            row + ": Base point candidate is not version zero");
                }
                if (read.finalPoints !=
                    (read.phase.kind == uint8_t(fb::ReadPhaseKind::Final)))
                    return _Bad(row +
                                ": point final selection differs from phase");
                if (read.rawSlot < -1 ||
                    (read.rawSlot >= 0 &&
                     (size_t(read.rawSlot) >= _f.inputs.size() ||
                      _f.inputs[size_t(read.rawSlot)].type() !=
                          InputTag::Vec3fArray)))
                    return _Bad(row +
                                ": raw points fallback has incompatible slot");
            } else if (read.kind == fb::CrossDomainReadKind::PoseFrame) {
                if (read.provider < 0 || size_t(read.provider) >= _slots)
                    return _Bad(row + ": provider slot exceeds actual pose");
                if (RigExecFormatPathText(_f, read.source) !=
                    RigExecFormatPathText(
                        _f, _f.slotMeta->paths[size_t(read.provider)]) +
                        "." + SchemaAttrText::posedSpace)
                    return _Bad(
                        row +
                        ": pose frame source belongs to another provider");
                if (read.baseFrame !=
                    (read.phase.kind == uint8_t(fb::ReadPhaseKind::Base)))
                    return _Bad(row + ": pose frame pool differs from phase");
                std::set<uint32_t> ownedFrames{uint32_t(read.provider)};
                const auto note = [&](const auto &values, size_t index) {
                    if (index < values.size())
                        ownedFrames.insert(values[index]);
                };
                bool written = false;
                for (const auto &commit : _f.pose->commits) {
                    if (read.baseFrame && !commit.solverOutput)
                        continue;
                    for (size_t k = 0; k < commit.slots.size(); ++k)
                        if (commit.slots[k] == read.provider) {
                            const auto &writes = read.baseFrame
                                                     ? commit.slotBaseWrites
                                                     : commit.slotWrites;
                            const auto &carry = read.baseFrame
                                                    ? commit.slotBaseCarry
                                                    : commit.slotCarry;
                            note(writes, k);
                            note(carry, k);
                            written = written || k < writes.size();
                        }
                    for (size_t k = 0; k < commit.propagate.size(); ++k)
                        if (commit.propagate[k].first == read.provider) {
                            const auto &writes =
                                read.baseFrame ? commit.descendantBaseWrites
                                               : commit.descendantWrites;
                            const auto &carry = read.baseFrame
                                                    ? commit.descendantBaseCarry
                                                    : commit.descendantCarry;
                            note(writes, k);
                            note(carry, k);
                            written = written || k < writes.size();
                        }
                }
                for (const auto &refresh : _f.pose->providerRefreshes) {
                    if (refresh.slot == read.provider) {
                        ownedFrames.insert(read.baseFrame ? refresh.baseWrite
                                                          : refresh.finWrite);
                        ownedFrames.insert(read.baseFrame ? refresh.baseRead
                                                          : refresh.finRead);
                    }
                    for (const auto &carry : refresh.carries)
                        if (carry.slot == read.provider) {
                            ownedFrames.insert(read.baseFrame ? carry.baseWrite
                                                              : carry.finWrite);
                            ownedFrames.insert(read.baseFrame ? carry.baseRead
                                                              : carry.finRead);
                        }
                }
                if (written)
                    ownedFrames.insert(uint32_t(_slots) +
                                       uint32_t(read.provider));
                for (uint32_t version : read.frames)
                    if (!ownedFrames.count(version))
                        return _Bad(
                            row +
                            ": frame version belongs to another provider");
                for (uint32_t version : read.frames)
                    if (!_GraphValueSlot(
                            uint32_t(read.baseFrame ? fb::SlotDomain::PoseBase
                                                    : fb::SlotDomain::PoseFin),
                            version))
                        return _Bad(
                            row +
                            ": frame candidate exceeds actual version storage");
            } else if (read.kind == fb::CrossDomainReadKind::SpaceValue) {
                if (read.spaceValue < 0 ||
                    !_GraphValueSlot(uint32_t(fb::SlotDomain::SpaceValue),
                                     uint32_t(read.spaceValue)))
                    return _Bad(
                        row +
                        ": provider expression value exceeds actual storage");
            } else if (read.kind == fb::CrossDomainReadKind::PropertyResult) {
                if (read.propertyChain < 0 ||
                    size_t(read.propertyChain) >= _f.propertyChains.size())
                    return _Bad(row +
                                ": property candidate has no chain owner");
                const auto &chain =
                    _f.propertyChains[size_t(read.propertyChain)];
                if (_f.inputs[chain.target].name() != read.source)
                    return _Bad(row +
                                ": property source belongs to another chain");
                if (read.phase.kind == uint8_t(fb::ReadPhaseKind::Base) &&
                    read.propertyVersion != chain.versionBase)
                    return _Bad(row +
                                ": Base property source is not version zero");
                if (read.phase.kind == uint8_t(fb::ReadPhaseKind::Final) &&
                    read.propertyVersion !=
                        chain.versionBase + chain.revisions.size())
                    return _Bad(row +
                                ": Final property source is not final version");
                if (read.propertyVersion < chain.versionBase ||
                    uint64_t(read.propertyVersion) >
                        uint64_t(chain.versionBase) + chain.revisions.size())
                    return _Bad(row + ": property candidate version differs "
                                      "from actual owner");
            }
        }
        return true;
    }

    bool _RequireCandidateReads(size_t owner, const RigExecWireInput &input)
    {
        const auto require = [&](fb::SlotDomain domain, uint32_t slot) {
            return _BodyRead(owner, domain, slot) ||
                   _Bad(_StepName(owner) +
                        ": nested input omitted typed producer read");
        };
        for (const auto *segment :
             {&input.propertyCandidates, &input.doubleCandidates})
            for (const auto &hop : *segment) {
                if (hop.version >= 0 && !require(fb::SlotDomain::PropertyResult,
                                                 uint32_t(hop.version)))
                    return false;
                if (hop.poseWeight >= 0 && !require(fb::SlotDomain::PoseWeight,
                                                    uint32_t(hop.poseWeight)))
                    return false;
                if (hop.crossDomain >= 0 &&
                    !_RequireCrossRead(owner, size_t(hop.crossDomain)))
                    return false;
            }
        return true;
    }

    /// Whether step \p owner declares what cross-domain read \p index
    /// reads.
    bool _RequireCrossRead(size_t owner, size_t index)
    {
        const auto require = [&](fb::SlotDomain domain, uint32_t slot) {
            return _BodyRead(owner, domain, slot) ||
                   _Bad(_StepName(owner) +
                        ": nested input omitted typed producer read");
        };
        const auto &cross = _f.crossDomainReads[index];
        if (cross.kind == fb::CrossDomainReadKind::PropertyResult)
            return require(fb::SlotDomain::PropertyResult,
                           cross.propertyVersion);
        if (cross.kind == fb::CrossDomainReadKind::SpaceValue)
            return require(fb::SlotDomain::SpaceValue,
                           uint32_t(cross.spaceValue));
        if (cross.kind == fb::CrossDomainReadKind::PoseFrame) {
            for (uint32_t version : cross.frames)
                if (!require(cross.baseFrame ? fb::SlotDomain::PoseBase
                                             : fb::SlotDomain::PoseFin,
                             version))
                    return false;
            return true;
        }
        for (const auto &point : cross.points) {
            if (cross.finalPoints) {
                if (!require(fb::SlotDomain::ChainPoints,
                             uint32_t(point.first)))
                    return false;
            } else if (point.second == 0) {
                if (!require(fb::SlotDomain::ChainBase, uint32_t(point.first)))
                    return false;
            } else {
                const uint32_t revision =
                    uint32_t(
                        _f.geometry->chainRevisionBegin[size_t(point.first)]) +
                    uint32_t(point.second) - 1;
                if (!_DeclaresGroups(owner, uint64_t(point.first),
                                     uint32_t(point.second)) &&
                    (!require(fb::SlotDomain::RevisionDone, revision) ||
                     !require(fb::SlotDomain::ChainDirty, revision)))
                    return false;
            }
        }
        return true;
    }

    bool _SolverSemanticRequirements()
    {
        const auto &solvers = _f.pose->solvers;
        std::vector<int64_t> active(solvers.size(), -1);
        std::map<std::string, size_t> solverKeys;
        for (size_t i = 0; i < solvers.size(); ++i) {
            const auto &solver = solvers[i];
            if (!solver.solveDescriptorKey.empty()) {
                const std::string prefix =
                    RigExecFormatPathText(_f, solver.path) +
                    "/category:" + std::to_string(_kSolveCategory) + "/";
                if (solver.solveDescriptorKey.compare(0, prefix.size(),
                                                      prefix) != 0 ||
                    !solverKeys.emplace(solver.solveDescriptorKey, i).second)
                    return _Bad("pose.solvers: invalid or duplicate canonical "
                                "Solve identity");
            }
        }
        for (size_t step = 0; step < _f.steps.size(); ++step) {
            const auto &body = _f.steps[step];
            const int64_t solve = _SolveOf(body);
            if (solve < 0) {
                if (!body.semanticPredecessorKeys.empty())
                    return _Bad(_StepName(step) +
                                ": semantic prerequisites on a non-Solve body");
                continue;
            }
            if (!_Has(solvers, solve))
                return _Bad(_StepName(step) + ": invalid semantic Solve owner");
            const size_t owner = size_t(solve);
            if (active[owner] >= 0)
                return _Bad(_StepName(step) +
                            ": duplicate semantic Solve owner");
            active[owner] = int64_t(step);
            if (!solvers[owner].solveDescriptorKey.empty() &&
                body.descriptorKey != solvers[owner].solveDescriptorKey)
                return _Bad(
                    _StepName(step) +
                    ": canonical Solve identity differs from its solver");
        }
        std::unordered_map<std::string, size_t> commonKeys;
        commonKeys.reserve(_f.commonGraph->ops.size());
        for (size_t i = 0; i < _f.commonGraph->ops.size(); ++i)
            if (!commonKeys.emplace(_f.commonGraph->ops[i].key, i).second)
                return _Bad(
                    "common_graph: duplicate semantic operation identity");
        for (size_t i = 0; i < solvers.size(); ++i) {
            const auto &solver = solvers[i];
            const std::string type = RigExecFormatPathText(_f, solver.type);
            const auto supported = [&](const std::string &port) {
                if (type == SchemaTypeName::RigExecFkChain)
                    return port == SchemaAttrText::rigExecControls ||
                           port == SchemaAttrText::rigExecStartFrame;
                if (type == SchemaTypeName::RigExecSkeleton2d)
                    return port == SchemaAttrText::rigExecStartFrame;
                if (type == SchemaTypeName::RigExecTwoBoneIk)
                    return port == SchemaAttrText::rigExecRootControl ||
                           port == SchemaAttrText::rigExecEffectorControl ||
                           port == SchemaAttrText::rigExecPoleControl ||
                           port == SchemaAttrText::rigExecSpace;
                if (type == SchemaTypeName::RigExecSpringIk)
                    return port == SchemaAttrText::rigExecRootControl ||
                           port == SchemaAttrText::rigExecEffectorControl ||
                           port == SchemaAttrText::rigExecPoleControl ||
                           port == SchemaAttrText::rigExecSpace;
                if (type == SchemaTypeName::RigExecBlendPointFrames)
                    return port == SchemaAttrText::rigExecInputA ||
                           port == SchemaAttrText::rigExecInputB;
                if (type == SchemaTypeName::RigExecTwistDistribution)
                    return port == SchemaAttrText::rigExecStart ||
                           port == SchemaAttrText::rigExecEnd;
                if (type == SchemaTypeName::RigExecRibbon)
                    return port == SchemaAttrText::rigExecDriverCurve ||
                           port == SchemaAttrText::rigExecStartFrame ||
                           port == SchemaAttrText::rigExecEndFrame ||
                           port == SchemaAttrText::rigExecTwistFrames;
                if (type == SchemaTypeName::RigExecSplineIk)
                    return port == SchemaAttrText::rigExecRootControl ||
                           port == SchemaAttrText::rigExecMidControl ||
                           port == SchemaAttrText::rigExecEndControl ||
                           port == SchemaAttrText::rigExecSpace;
                return false;
            };
            std::set<std::pair<std::string, int32_t>> facts;
            std::set<std::string> expected;
            std::set<std::string> singlePorts;
            for (const auto &requirement : solver.relationshipRequirements) {
                if (!supported(requirement.port) ||
                    !_Has(solvers, requirement.solver) ||
                    !facts.emplace(requirement.port, requirement.solver)
                         .second ||
                    (!(type == SchemaTypeName::RigExecFkChain &&
                       requirement.port == SchemaAttrText::rigExecControls) &&
                     !(type == SchemaTypeName::RigExecRibbon &&
                       requirement.port !=
                           SchemaAttrText::rigExecDriverCurve) &&
                     !singlePorts.insert(requirement.port).second))
                    return _Bad("pose.solvers[" + _N(i) +
                                "]: invalid or duplicate solver relationship "
                                "requirement");
                if (type == SchemaTypeName::RigExecBlendPointFrames &&
                    ((requirement.port == SchemaAttrText::rigExecInputA &&
                      requirement.solver != solver.inA) ||
                     (requirement.port == SchemaAttrText::rigExecInputB &&
                      requirement.solver != solver.inB)))
                    return _Bad("pose.solvers[" + _N(i) +
                                "]: relationship target differs from its "
                                "numerical solver binding");
                const size_t target = size_t(requirement.solver);
                const auto &key = solvers[target].solveDescriptorKey;
                if (key.empty())
                    return _Bad("pose.solvers[" + _N(i) +
                                "]: relationship target has no canonical Solve "
                                "identity");
                expected.insert(key);
                if (active[target] < 0 &&
                    (!_ExcludedValue(fb::SlotDomain::Aggregate,
                                     uint32_t(target)) ||
                     !_ExcludedValue(fb::SlotDomain::Candidates,
                                     uint32_t(target))))
                    return _Bad("pose.solvers[" + _N(i) +
                                "]: relationship target has no Solve producer "
                                "or typed exclusion");
            }
            if (type == SchemaTypeName::RigExecBlendPointFrames &&
                ((solver.inA >= 0 &&
                  !facts.count({SchemaAttrText::rigExecInputA, solver.inA})) ||
                 (solver.inB >= 0 &&
                  !facts.count({SchemaAttrText::rigExecInputB, solver.inB}))))
                return _Bad("pose.solvers[" + _N(i) +
                            "]: numerical solver binding has no relationship "
                            "requirement");
            if (active[i] < 0) {
                if (!expected.empty() &&
                    (!_ExcludedValue(fb::SlotDomain::Aggregate, uint32_t(i)) ||
                     !_ExcludedValue(fb::SlotDomain::Candidates, uint32_t(i))))
                    return _Bad("pose.solvers[" + _N(i) +
                                "]: required solver has no Solve producer or "
                                "typed exclusion");
                continue;
            }
            const size_t step = size_t(active[i]);
            const auto &body = _f.steps[step];
            const std::set<std::string> actual(
                body.semanticPredecessorKeys.begin(),
                body.semanticPredecessorKeys.end());
            if (actual.size() != body.semanticPredecessorKeys.size() ||
                actual != expected ||
                !std::is_sorted(body.semanticPredecessorKeys.begin(),
                                body.semanticPredecessorKeys.end()))
                return _Bad(_StepName(step) +
                            ": semantic prerequisites differ from supported "
                            "solver relationships");
            for (const auto &key : expected) {
                const size_t target = solverKeys.at(key);
                if (active[target] < 0) {
                    // A surviving solver may read an excluded aggregate through
                    // its explicit typed fallback, exactly as runtime closure does.
                    if (!_ExcludedValue(fb::SlotDomain::Aggregate,
                                        uint32_t(target)) ||
                        !_ExcludedValue(fb::SlotDomain::Candidates,
                                        uint32_t(target)))
                        return _Bad(_StepName(step) +
                                    ": excluded semantic prerequisite lacks "
                                    "typed fallback");
                    continue;
                }
                if (std::find(body.preds.begin(), body.preds.end(),
                              int32_t(active[target])) == body.preds.end())
                    return _Bad(_StepName(step) +
                                ": generated graph omitted semantic solver "
                                "prerequisite");
                const auto after = commonKeys.find(body.descriptorKey),
                           before = commonKeys.find(key);
                if (after == commonKeys.end() || before == commonKeys.end() ||
                    std::find(
                        _f.commonGraph->ops[after->second].predecessors.begin(),
                        _f.commonGraph->ops[after->second].predecessors.end(),
                        uint32_t(before->second)) ==
                        _f.commonGraph->ops[after->second].predecessors.end())
                    return _Bad(
                        _StepName(step) +
                        ": common graph omitted semantic solver prerequisite");
            }
        }
        // Reconstruct edges from typed producers plus declared relationships.
        // Serialized predecessor lists are outputs of this proof, never its inputs.
        if (!_f.commonGraph->ops.empty()) {
            const auto &ops = _f.commonGraph->ops;
            if (ops.size() != _f.steps.size())
                return _Bad(
                    "common_graph: semantic projection body count differs");
            using Run = std::tuple<uint32_t, uint64_t, uint64_t>;
            const auto normalize = [](std::vector<Run> runs) {
                std::sort(runs.begin(), runs.end());
                std::vector<Run> result;
                for (const auto &run : runs) {
                    if (std::get<1>(run) == std::get<2>(run))
                        continue;
                    if (!result.empty() &&
                        std::get<0>(result.back()) == std::get<0>(run) &&
                        std::get<2>(result.back()) >= std::get<1>(run))
                        std::get<2>(result.back()) = std::max(
                            std::get<2>(result.back()), std::get<2>(run));
                    else
                        result.push_back(run);
                }
                return result;
            };
            std::unordered_map<uint64_t, size_t> producers;
            producers.reserve(_f.commonGraph->valueSpecs.size());
            std::unordered_map<std::string, size_t> bodyKeys;
            bodyKeys.reserve(_f.steps.size());
            for (size_t i = 0; i < _f.steps.size(); ++i)
                if (!bodyKeys.emplace(_f.steps[i].descriptorKey, i).second)
                    return _Bad("steps: duplicate semantic body identity");
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto &op = ops[i];
                const auto body = bodyKeys.find(op.key);
                if (body == bodyKeys.end() ||
                    op.kind != uint32_t(_f.steps[body->second].kind))
                    return _Bad("common_graph: invalid semantic body or "
                                "imported predecessor authority");
                const auto project = [&](const std::vector<uint64_t> &ids,
                                         std::vector<Run> *runs) {
                    for (uint64_t id : ids) {
                        if (id >= _f.commonGraph->valueSpecs.size())
                            return false;
                        const auto &value =
                            _f.commonGraph->valueSpecs[size_t(id)];
                        runs->emplace_back(value.domain, uint64_t(value.slot),
                                           uint64_t(value.slot) + 1);
                    }
                    return true;
                };
                for (const auto *ids : {&op.reads, &op.writes}) {
                    std::vector<Run> actual, wanted;
                    if (!project(*ids, &actual))
                        return _Bad("common_graph: semantic projection value "
                                    "out of range");
                    const auto &ranges = ids == &op.reads
                                             ? _f.steps[body->second].reads
                                             : _f.steps[body->second].writes;
                    for (const auto &range : ranges)
                        wanted.emplace_back(uint32_t(range.domain()),
                                            range.begin(), range.end());
                    if (normalize(std::move(actual)) !=
                        normalize(std::move(wanted)))
                        return _Bad("common_graph: semantic typed projection "
                                    "differs from body");
                }
                for (uint64_t value : op.writes)
                    if (!producers.emplace(value, i).second)
                        return _Bad(
                            "common_graph: duplicate semantic typed producer");
            }
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto &op = ops[i];
                const size_t body = bodyKeys.at(op.key);
                std::set<uint32_t> expected;
                for (uint64_t value : op.reads) {
                    const auto producer = producers.find(value);
                    if (producer != producers.end())
                        expected.insert(uint32_t(producer->second));
                }
                for (const auto &key : _f.steps[body].semanticPredecessorKeys) {
                    const auto producer = commonKeys.find(key);
                    if (producer == commonKeys.end()) {
                        const auto solver = solverKeys.find(key);
                        if (solver == solverKeys.end() ||
                            !_ExcludedValue(fb::SlotDomain::Aggregate,
                                            uint32_t(solver->second)) ||
                            !_ExcludedValue(fb::SlotDomain::Candidates,
                                            uint32_t(solver->second)))
                            return _Bad(
                                "common_graph: semantic prerequisite has no "
                                "active producer or typed fallback");
                        continue;
                    }
                    expected.insert(uint32_t(producer->second));
                }
                std::set<uint32_t> described;
                for (uint32_t predecessor : op.descriptorPredecessors)
                    if (!expected.count(predecessor) ||
                        !described.insert(predecessor).second)
                        return _Bad("common_graph: imported predecessor is not "
                                    "a typed or semantic requirement");
                const std::set<uint32_t> actual(op.predecessors.begin(),
                                                op.predecessors.end());
                if (actual.size() != op.predecessors.size() ||
                    actual != expected)
                    return _Bad("common_graph: predecessors differ from typed "
                                "and semantic producers");
                std::set<int32_t> bodyExpected;
                for (uint32_t before : expected)
                    bodyExpected.insert(int32_t(bodyKeys.at(ops[before].key)));
                const auto &preds = _f.steps[body].preds;
                if (std::set<int32_t>(preds.begin(), preds.end()) !=
                    bodyExpected)
                    return _Bad(_StepName(body) +
                                ": predecessors differ from typed and semantic "
                                "producers");
            }
        }
        return true;
    }

    bool _ConsumerLeafSites()
    {
        const auto validate = [&](const fb::RigExecWireExternalDeclaredInput
                                      &site,
                                  const std::string &row) {
            if (!_PathId(site.path, _Property, row, "path") ||
                site.time > fb::ExternalInputTime::AtDefault ||
                site.flavour > fb::ExternalInputFlavour::Present)
                return _Bad(row + ": invalid owning leaf descriptor");
            if (!_ReadPtr(site.read, site.read ? int(site.read->tag) : _AnyTag,
                          _AnyMode, row, "read"))
                return false;
            if (site.allowFloatToDouble &&
                site.read->tag != RigExecWireInputTag::Double)
                return _Bad(row +
                            ": float widening requires a Double transport tag");
            if (site.read->overrideIndex >= 0 || site.exactVersion < -1 ||
                site.exactRecord < -1 || site.exactValueType < -1 ||
                site.exactValueType > 3)
                return _Bad(row + ": invalid owning leaf producer metadata");
            if (site.exactVersion >= 0 &&
                !_GraphValueSlot(uint32_t(fb::SlotDomain::PropertyResult),
                                 uint32_t(site.exactVersion)))
                return _Bad(
                    row + ": exact producer version exceeds property storage");
            if (site.exactRecord >= 0) {
                if (size_t(site.exactRecord) >= _f.phasedConsumers.size() ||
                    int32_t(
                        _f.phasedConsumers[size_t(site.exactRecord)].version) !=
                        site.exactVersion)
                    return _Bad(
                        row +
                        ": record does not own the exact producer version");
            }
            if (site.exactVersion >= 0) {
                int actual = -1;
                if (site.exactRecord >= 0)
                    actual = int(_f.phasedConsumers[size_t(site.exactRecord)]
                                     .consumerType);
                else
                    for (const auto &chain : _f.propertyChains)
                        if (uint32_t(site.exactVersion) >= chain.versionBase &&
                            uint64_t(site.exactVersion) <=
                                uint64_t(chain.versionBase) +
                                    chain.revisions.size()) {
                            actual = int(chain.valueType);
                            break;
                        }
                if (actual < 0 || actual != site.exactValueType)
                    return _Bad(
                        row +
                        ": exact producer arm differs from its actual owner");
            }
            if (site.exactVersion < 0 &&
                (site.exactRecord >= 0 || site.exactValueType >= 0))
                return _Bad(row +
                            ": typed producer metadata has no exact version");
            if (site.bodyWalk &&
                ((site.exactVersion >= 0 &&
                  (site.read->tag != RigExecWireInputTag::Double ||
                   site.allowFloatToDouble)) ||
                 !_ReadPtr(site.bodyWalk, int(site.read->tag), _AnyMode, row,
                           "body_walk")))
                return _Bad(row + ": invalid owning bound walk");
            for (const auto *segment :
                 {&site.read->propertyCandidates, &site.read->doubleCandidates})
                for (const auto &hop : *segment)
                    if (hop.kind !=
                            uint8_t(fb::PropertyCandidateKind::SlotOnly) ||
                        hop.version != -1 || hop.crossDomain >= 0 ||
                        hop.poseWeight >= 0)
                        return _Bad(
                            row +
                            ": sampled fallback contains a computed producer");
            _sampledLeafReads.insert(site.read.get());
            if (site.bodyWalk)
                _boundWalkReads.insert(site.bodyWalk.get());
            return true;
        };
        for (size_t c = 0; c < _f.geometry->chains.size(); ++c) {
            const auto &chain = _f.geometry->chains[c];
            const auto check = [&](const fb::RigExecWireRevision &rev,
                                   const std::string &row) {
                for (size_t k = 0; k < rev.leafSites.size(); ++k)
                    if (!validate(rev.leafSites[k],
                                  row + ".leaf_sites[" + _N(k) + "]"))
                        return false;
                // Sparse normalization consumes the shape's raw Default opinions,
                // not the serialized normalized layout or a produced point version.
                std::map<std::string,
                         const fb::RigExecWireExternalDeclaredInput *>
                    sparseSites;
                std::set<std::string> repeatedSparseSites;
                for (const auto &site : rev.leafSites) {
                    const std::string path =
                        RigExecFormatPathText(_f, site.path);
                    if (!sparseSites.emplace(path, &site).second)
                        repeatedSparseSites.insert(path);
                }
                for (const auto &channel : rev.blendChannels)
                    for (const auto &sample : channel.samples) {
                        if (!sample.blendShape) {
                            if (sample.shapeValid)
                                return _Bad(row + ": dense blend sample has "
                                                  "sparse shape fact");
                            continue;
                        }
                        if (!_PathId(sample.blendShape, _Prim, row,
                                     "blend_shape"))
                            return false;
                        const auto requireSparse = [&](const char *attribute,
                                                       InputTag tag) {
                            const std::string path =
                                RigExecFormatPathText(_f, sample.blendShape) +
                                "." + attribute;
                            if (repeatedSparseSites.count(path))
                                return _Bad(row + ": sparse blend source has "
                                                  "duplicate owning leaf site");
                            const auto at = sparseSites.find(path);
                            const auto *found =
                                at == sparseSites.end() ? nullptr : at->second;
                            if (!found || !found->read ||
                                found->read->tag != tag ||
                                found->time !=
                                    fb::ExternalInputTime::AtDefault ||
                                found->flavour !=
                                    fb::ExternalInputFlavour::Raw ||
                                found->exactVersion != -1 ||
                                found->exactRecord != -1 ||
                                found->exactValueType != -1)
                                return _Bad(
                                    row + ": sparse blend source requires "
                                          "exact Raw Default owning leaf site");
                            const auto &read = *found->read;
                            const bool source =
                                read.mode == ReadMode::Raw &&
                                read.walk.size() == 1 && read.sampleTime == 1 &&
                                _f.inputs[read.walk.front()].name() ==
                                    found->path;
                            const bool missing =
                                read.mode == ReadMode::Resolved &&
                                read.walk.empty() &&
                                read.propertyCandidates.empty() &&
                                read.doubleCandidates.empty() &&
                                read.rawFallbackSlot == -1;
                            if (found->bodyWalk || (!source && !missing))
                                return _Bad(
                                    row +
                                    ": sparse blend source requires raw "
                                    "Default head or missing-source fallback");
                            if (missing) {
                                const auto &fallback = _f.values[read.constant];
                                const bool empty =
                                    tag == InputTag::Vec3fArray
                                        ? _f.vec3fArrays[fallback.array]
                                              .v.empty()
                                        : _f.intArrays[fallback.array]
                                              .v.empty();
                                if (!empty)
                                    return _Bad(
                                        row + ": missing sparse blend source "
                                              "requires empty typed fallback");
                            }
                            return true;
                        };
                        if (!requireSparse("offsets", InputTag::Vec3fArray) ||
                            !requireSparse("pointIndices", InputTag::IntArray))
                            return false;
                    }
                return true;
            };
            for (size_t r = 0; r < chain.revisions.size(); ++r)
                if (!check(chain.revisions[r], "geometry.chain[" + _N(c) +
                                                   "].revision[" + _N(r) + "]"))
                    return false;
            for (size_t r = 0; r < chain.derived.size(); ++r)
                if (!check(*chain.derived[r].revision,
                           "geometry.chain[" + _N(c) + "].derived[" + _N(r) +
                               "]"))
                    return false;
        }
        return true;
    }

    bool _GraphValueSlot(uint32_t domain, uint32_t slot) const
    {
        using D = fb::SlotDomain;
        uint64_t width = 0;
        switch (D(domain)) {
        case D::Avars:
        case D::PosedM:
        case D::FinalMatrix:
        case D::BaseMatrix:
        case D::WeightFrames:
        case D::WeightFramesBase:
        case D::Rest:
        case D::Ladder:
            width = _slots;
            break;
        case D::PoseBase:
            width = _basePool;
            break;
        case D::PoseFin:
            width = _finPool;
            break;
        case D::Aggregate:
        case D::SolverPoints:
        case D::Candidates:
            width = _f.pose->solvers.size();
            break;
        case D::CommitTable:
            width = _f.pose->commits.size();
            break;
        case D::ConstraintDelta:
            width = _f.geometry->deltaBasePaths.size();
            break;
        case D::PropertyResult:
            width = _f.phasedConsumers.size();
            for (const auto &chain : _f.propertyChains)
                width += chain.revisions.size() + 1;
            break;
        case D::ChainBase:
        case D::ChainPoints:
        case D::ChainInput:
            width = _chains;
            break;
        case D::RevisionPacket:
        case D::RevisionTransforms:
        case D::RevisionDone:
        case D::ChainDirty:
            width = _revisions;
            break;
        case D::RevisionOut:
            for (size_t i = 0; i < _f.geometry->revisionChunkBase.size(); ++i)
                if (_f.geometry->revisionChunkBase[i] >= 0 &&
                    slot >= uint32_t(_f.geometry->revisionChunkBase[i]) &&
                    uint64_t(slot) -
                            uint32_t(_f.geometry->revisionChunkBase[i]) <
                        uint64_t(_f.geometry->revisionChunkCount[i]))
                    return true;
            return false;
        case D::OpValue:
        case D::OpGroupValue:
            return _f.opGraph != nullptr;
        case D::DerivedOut:
        case D::DerivedBase:
            width = _derived;
            break;
        case D::WeightPacket:
            width = _weights;
            break;
        case D::PoseWeight:
            width = _f.pose->poseWeightPaths.size();
            break;
        case D::FrameMatrix:
            width = _f.pose->frameRecords.size();
            break;
        case D::WeightField:
            width = _f.geometry->weightFields.size();
            break;
        case D::SpaceValue:
            width =
                _f.providerProgram ? _f.providerProgram->valueKeys.size() : 0;
            break;
        case D::SpaceLeaf:
            width = _f.providerProgram ? _f.providerProgram->sampled.size() : 0;
            break;
        case D::ConstraintInputs:
            width = _f.pose->constraintArrays.size();
            break;
        case D::SwitchFrame:
            width = _f.pose->spaceCheckpoints.size();
            break;
        case D::RequiredStageFramesAdmission:
            width = 1;
            break;
        default:
            return false;
        }
        return uint64_t(slot) < width;
    }

    bool _StepGraph()
    {
        if (_f.commonGraph) {
            std::set<std::pair<uint32_t, uint32_t>> typedValues;
            for (size_t i = 0; i < _f.commonGraph->valueSpecs.size(); ++i) {
                const auto &spec = _f.commonGraph->valueSpecs[i];
                if (!typedValues.insert({spec.domain, spec.slot}).second)
                    return _Bad("common_graph.value_specs: duplicate typed "
                                "storage identity");
                if (!_GraphValueSlot(spec.domain, spec.slot))
                    return _Bad("common_graph.value_specs[" + _N(i) +
                                "]: typed slot exceeds its owning storage");
            }
        }
        std::vector<RigExecStepGraphRange> sampledPoseSeeds;
        if (_f.commonGraph)
            for (uint64_t id : _f.commonGraph->leaves) {
                const auto &graph = *_f.commonGraph;
                if (id >= graph.valueSpecs.size())
                    return _Bad("common_graph.leaves: value ID out of range");
                if (std::find(graph.excludedValues.begin(),
                              graph.excludedValues.end(),
                              id) != graph.excludedValues.end())
                    continue;
                const auto &spec = graph.valueSpecs[size_t(id)];
                const auto domain = fb::SlotDomain(spec.domain);
                const bool source =
                    domain == fb::SlotDomain::SolverPoints ||
                    domain == fb::SlotDomain::SpaceLeaf ||
                    domain == fb::SlotDomain::DerivedBase ||
                    domain == fb::SlotDomain::ChainInput ||
                    domain == fb::SlotDomain::ConstraintInputs ||
                    domain == fb::SlotDomain::RequiredStageFramesAdmission;
                const bool poseSeed = (domain == fb::SlotDomain::PoseBase ||
                                       domain == fb::SlotDomain::PoseFin) &&
                                      spec.slot < _f.slotMeta->paths.size() &&
                                      std::find(_f.slotMeta->xformSlots.begin(),
                                                _f.slotMeta->xformSlots.end(),
                                                int32_t(spec.slot)) !=
                                          _f.slotMeta->xformSlots.end();
                if (!source && !poseSeed)
                    return _Bad("common_graph.leaves: produced domain has no "
                                "active producer or exclusion");
                if (poseSeed)
                    sampledPoseSeeds.push_back(
                        {uint8_t(domain), spec.slot, spec.slot + 1});
            }
        std::vector<RigExecStepGraphRange> excluded =
            std::move(sampledPoseSeeds);
        if (_f.commonGraph)
            for (uint64_t id : _f.commonGraph->excludedValues) {
                const auto &graph = *_f.commonGraph;
                if (id >= graph.valueSpecs.size() ||
                    std::find(graph.leaves.begin(), graph.leaves.end(), id) ==
                        graph.leaves.end())
                    return _Bad("common_graph.excluded_values: not a declared "
                                "value leaf");
                const auto &spec = graph.valueSpecs[size_t(id)];
                if (spec.domain > uint32_t(fb::SlotDomain::MAX) ||
                    !*fb::EnumNameSlotDomain(fb::SlotDomain(spec.domain)) ||
                    spec.slot == UINT32_MAX)
                    return _Bad(
                        "common_graph.excluded_values: invalid typed value");
                for (const auto &step : _f.steps)
                    for (const auto &write : step.writes)
                        if (uint32_t(write.domain()) == spec.domain &&
                            spec.slot >= write.begin() &&
                            spec.slot < write.end())
                            return _Bad("common_graph.excluded_values: active "
                                        "writer remains");
                excluded.push_back(
                    {uint8_t(spec.domain), spec.slot, spec.slot + 1});
            }
        const std::string why = RigExecStepGraphError(_f.steps, *_f.clustering,
                                                      _GraphRange, excluded);
        return why.empty() || _Bad(why);
    }

    bool _WeightFieldTables()
    {
        std::vector<int64_t> producers(_f.geometry->weightFields.size(), -1);
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            if (const int64_t stored = _FieldStoredBy(step); stored >= 0) {
                if (!_Has(_f.geometry->weightFields, stored))
                    return _Bad(_StepName(i) +
                                ": invalid WeightField descriptor");
                const size_t field = size_t(stored);
                if (producers[field] >= 0)
                    return _Bad(_StepName(i) +
                                ": duplicate WeightField producer");
                producers[field] = int64_t(i);
                size_t own = 0;
                for (const auto &range : step.writes)
                    if (range.domain() == fb::SlotDomain::WeightField &&
                        (range.begin() != uint32_t(field) ||
                         range.end() != uint32_t(field + 1) || own++))
                        return _Bad(_StepName(i) +
                                    ": WeightField output ownership differs");
                if (!own)
                    return _Bad(_StepName(i) +
                                ": WeightField output ownership differs");
            } else {
                for (const auto &range : step.writes)
                    if (range.domain() == fb::SlotDomain::WeightField)
                        return _Bad(
                            _StepName(i) +
                            ": non-WeightField producer writes a field");
            }
        }
        for (size_t f = 0; f < _f.geometry->weightFields.size(); ++f) {
            const auto &field = _f.geometry->weightFields[f];
            const std::string who = "WeightField " + _N(f);
            if (producers[f] < 0 &&
                !_ExcludedValue(fb::SlotDomain::WeightField, uint32_t(f)))
                return _Bad(who + ": no producer");
            if (field.form > fb::WeightFieldForm::MAX ||
                field.placementPhase > fb::WeightFieldPlacementPhase::MAX ||
                !_Has(_f.geometry->weightObjects, field.object))
                return _Bad(who + ": invalid form, placement phase or object");
            if (field.form == fb::WeightFieldForm::EnvelopeProperty) {
                if (!_Has(_f.propertyChains, field.consumer) ||
                    field.part <= 0 ||
                    size_t(field.part) >
                        _f.propertyChains[size_t(field.consumer)]
                            .revisions.size())
                    return _Bad(who + ": property consumer out of range");
                const auto &revision = _f.propertyChains[size_t(field.consumer)]
                                           .revisions[size_t(field.part - 1)];
                if (revision.weightField != int32_t(f) ||
                    revision.envelope != field.object)
                    return _Bad(
                        who + ": property consumer backlink or object differs");
            } else if (field.form == fb::WeightFieldForm::EnvelopeConstraint) {
                if (!_Has(_f.pose->walkSteps, field.consumer) ||
                    field.part != 0)
                    return _Bad(who + ": constraint consumer out of range");
                const auto &walk = _f.pose->walkSteps[size_t(field.consumer)];
                if (walk.solverBatch || !_Has(_f.pose->constraints, walk.index))
                    return _Bad(who + ": consumer is not a constraint walk");
                const auto &constraint =
                    _f.pose->constraints[size_t(walk.index)];
                if (constraint.weightField != int32_t(f) ||
                    constraint.weightObjectIndex != field.object ||
                    constraint.pointsTarget != 0)
                    return _Bad(
                        who +
                        ": constraint consumer backlink or object differs");
            } else {
                if (!_Has(_f.geometry->revisionIndex, field.consumer) ||
                    field.part != 0)
                    return _Bad(who + ": revision consumer out of range");
                const auto &entry =
                    _f.geometry->revisionIndex[size_t(field.consumer)];
                const auto &revision = _f.geometry->chains[size_t(entry.first)]
                                           .revisions[size_t(entry.second)];
                if (revision.weightField != int32_t(f) ||
                    revision.weightObject != field.object)
                    return _Bad(
                        who + ": revision consumer backlink or object differs");
            }
            std::vector<int32_t> reachable, pending{field.object};
            std::set<int32_t> seen;
            while (!pending.empty()) {
                const int32_t object = pending.back();
                pending.pop_back();
                if (!seen.insert(object).second)
                    continue;
                if (!_Has(_f.geometry->weightObjects, object))
                    return _Bad(who + ": closure object out of range");
                reachable.push_back(object);
                const auto &weight = _f.geometry->weightObjects[size_t(object)];
                if (weight.base >= 0)
                    pending.push_back(weight.base);
                pending.insert(pending.end(), weight.inputs.begin(),
                               weight.inputs.end());
            }
            if (!std::is_sorted(field.availableChains.begin(),
                                field.availableChains.end()) ||
                std::adjacent_find(field.availableChains.begin(),
                                   field.availableChains.end()) !=
                    field.availableChains.end())
                return _Bad(who + ": publication context is not canonical");
            for (int32_t chain : field.availableChains)
                if (!_Has(_f.propertyChains, chain))
                    return _Bad(who +
                                ": publication context chain out of range");
            std::vector<int32_t> expectedContext;
            const size_t contextEnd =
                field.form == fb::WeightFieldForm::EnvelopeProperty
                    ? size_t(field.consumer)
                    : _f.propertyChains.size();
            for (size_t c = 0; c < contextEnd; ++c)
                expectedContext.push_back(int32_t(c));
            if (field.availableChains != expectedContext)
                return _Bad(who +
                            ": publication context differs from its consumer");
            if (field.scalarReads.size() != field.scalarObjects.size() ||
                field.scalarReads.size() != field.scalarMembers.size())
                return _Bad(who + ": scalar descriptor cardinality differs");
            std::set<std::pair<int32_t, uint8_t>> members;
            for (size_t r = 0; r < field.scalarReads.size(); ++r) {
                if (!_Has(_f.geometry->weightObjects, field.scalarObjects[r]) ||
                    field.scalarMembers[r] > fb::WeightFieldScalarMember::MAX ||
                    !members
                         .emplace(field.scalarObjects[r],
                                  uint8_t(field.scalarMembers[r]))
                         .second)
                    return _Bad(who + ": invalid or duplicate scalar member");
                if (field.scalarReads[r].tag != InputTag::Float ||
                    field.scalarReads[r].mode != ReadMode::Resolved)
                    return _Bad(who +
                                ": scalar read is not a resolved float read");
                _weightScalarContexts.emplace(&field.scalarReads[r],
                                              &field.availableChains);
                if (!_Read(&field.scalarReads[r], -1, _Resolved, who,
                           "scalar_reads", long(r)))
                    return false;
                if (producers[f] >= 0 &&
                    !_RequireCandidateReads(size_t(producers[f]),
                                            field.scalarReads[r]))
                    return false;
                if (producers[f] >= 0)
                    for (const auto *segment :
                         {&field.scalarReads[r].propertyCandidates,
                          &field.scalarReads[r].doubleCandidates})
                        for (const auto &candidate : *segment)
                            for (int32_t available : field.availableChains) {
                                if (!_Has(_f.propertyChains, available))
                                    return _Bad(who + ": publication context "
                                                      "chain out of range");
                                const auto &chain =
                                    _f.propertyChains[size_t(available)];
                                const uint32_t path =
                                    _f.inputs[candidate.slot].name();
                                if (_f.inputs[chain.target].name() == path &&
                                    !_BodyRead(
                                        size_t(producers[f]),
                                        fb::SlotDomain::PropertyResult,
                                        chain.versionBase +
                                            uint32_t(chain.revisions.size())))
                                    return _Bad(who +
                                                ": missing contextual "
                                                "weight field chain read");
                                for (const auto &record : _f.phasedConsumers)
                                    if (record.chain == available &&
                                        _f.inputs[record.consumer].name() ==
                                            path &&
                                        !_BodyRead(
                                            size_t(producers[f]),
                                            fb::SlotDomain::PropertyResult,
                                            record.version))
                                        return _Bad(who +
                                                    ": missing contextual "
                                                    "weight field record read");
                            }
            }
            for (int32_t slot : field.volumes)
                if (slot < 0 || size_t(slot) >= _f.slotMeta->paths.size())
                    return _Bad(who + ": placement slot out of range");
            if (producers[f] >= 0)
                for (int32_t slot : field.volumes)
                    if (!_BodyRead(size_t(producers[f]),
                                   field.placementPhase ==
                                           fb::WeightFieldPlacementPhase::Base
                                       ? fb::SlotDomain::WeightFramesBase
                                       : fb::SlotDomain::WeightFrames,
                                   uint32_t(slot)))
                        return _Bad(
                            who + ": missing selected placement producer read");
            for (const auto &point : field.pointReads) {
                if (!_Has(_f.geometry->weightObjects, point.object) ||
                    point.leaf < 0 || point.leaf > 2 || !point.binding)
                    return _Bad(who + ": malformed point read owner");
                if (!_Phase(point.binding->phase, who, "point_read.phase"))
                    return false;
                for (const auto &candidate : point.binding->candidates) {
                    if (candidate.chain() < 0 ||
                        size_t(candidate.chain()) >=
                            _f.geometry->chains.size() ||
                        candidate.version() < 0 ||
                        size_t(candidate.version()) >
                            _f.geometry->chains[size_t(candidate.chain())]
                                .revisions.size())
                        return _Bad(who + ": point read version out of range");
                    if (producers[f] < 0)
                        continue;
                    const size_t owner = size_t(producers[f]);
                    if (point.binding->finalRead) {
                        if (!_BodyRead(owner, fb::SlotDomain::ChainPoints,
                                       uint32_t(candidate.chain())))
                            return _Bad(
                                who + ": missing phased points producer read");
                    } else if (candidate.version() == 0) {
                        if (!_BodyRead(owner, fb::SlotDomain::ChainBase,
                                       uint32_t(candidate.chain())) &&
                            !_SamplesBase(owner, uint32_t(candidate.chain())))
                            return _Bad(who +
                                        ": missing phased base producer read");
                    } else {
                        const uint32_t revision =
                            uint32_t(_f.geometry->chainRevisionBegin[size_t(
                                candidate.chain())]) +
                            uint32_t(candidate.version()) - 1;
                        if (!_DeclaresGroups(owner, candidate.chain(),
                                             candidate.version()) &&
                            (!_BodyRead(owner, fb::SlotDomain::RevisionDone,
                                        revision) ||
                             !_BodyRead(owner, fb::SlotDomain::ChainDirty,
                                        revision)))
                            return _Bad(
                                who +
                                ": missing phased revision producer read");
                    }
                }
            }
        }
        for (size_t c = 0; c < _f.propertyChains.size(); ++c) {
            const auto &chain = _f.propertyChains[c];
            for (size_t r = 0; r < chain.revisions.size(); ++r) {
                const auto &revision = chain.revisions[r];
                if ((revision.envelope >= 0) != (revision.weightField >= 0) ||
                    (revision.weightField >= 0 &&
                     !_Has(_f.geometry->weightFields, revision.weightField)))
                    return _Bad("PropertyRevision chain " + _N(c) + " part " +
                                _N(r + 1) + ": missing or foreign WeightField");
            }
        }
        for (size_t c = 0; c < _f.pose->constraints.size(); ++c) {
            const auto &constraint = _f.pose->constraints[c];
            const bool envelope =
                constraint.weightObject != 0 && constraint.pointsTarget == 0;
            if (envelope != (constraint.weightField >= 0) ||
                (constraint.weightField >= 0 &&
                 !_Has(_f.geometry->weightFields, constraint.weightField)))
                return _Bad("Constraint " + _N(c) +
                            ": missing or foreign WeightField");
        }
        return true;
    }

    bool _ProviderTables()
    {
        if (!_f.providerProgram) {
            for (size_t i = 0; i < _f.steps.size(); ++i)
                if (_AnswerOf(_f.steps[i]) >= 0)
                    return _Bad(_StepName(i) + ": missing provider program");
            return true;
        }
        const auto &p = *_f.providerProgram;
        const size_t n = p.valueKeys.size();
        if (p.defaults.size() != n)
            return _Bad("provider default/value cardinality differs");
        std::set<std::string> keys;
        for (size_t i = 0; i < n; ++i) {
            if (p.valueKeys[i].empty() || !keys.insert(p.valueKeys[i]).second)
                return _Bad("provider value keys are empty or duplicated");
            const auto &v = p.defaults[i];
            using Kind = fb::ProviderValueKind;
            if (v.kind > Kind::Vec3i ||
                bool(v.scalarDouble) != (v.kind == Kind::Double) ||
                bool(v.scalarFloat) != (v.kind == Kind::Float) ||
                bool(v.vector) != (v.kind == Kind::Vector) ||
                bool(v.matrix) != (v.kind == Kind::Matrix) ||
                bool(v.vec3f) != (v.kind == Kind::Vec3f) ||
                bool(v.vec2f) != (v.kind == Kind::Vec2f) ||
                bool(v.vec3i) != (v.kind == Kind::Vec3i) ||
                (v.kind == Kind::Frame && (v.framePoints.size() != 4 ||
                                           (v.frameFlags & ~uint32_t(31)))) ||
                (v.kind != Kind::Frame &&
                 (!v.framePoints.empty() || v.frameFlags)) ||
                (v.kind != Kind::FloatArray && !v.floats.empty()) ||
                (v.kind != Kind::DoubleArray && !v.doubles.empty()) ||
                (v.kind != Kind::Vec3fArray && !v.vec3fs.empty()) ||
                (v.kind != Kind::Vec3dArray && !v.vec3ds.empty()) ||
                (v.kind != Kind::IntArray && !v.ints.empty()) ||
                (v.kind != Kind::MatrixArray && !v.matrices.empty()) ||
                (v.kind != Kind::TokenArray && !v.tokens.empty()) ||
                (v.kind != Kind::BoolArray && !v.bools.empty()) ||
                (v.kind != Kind::Vec2fArray && !v.vec2fs.empty()))
                return _Bad("provider value " + _N(i) +
                            ": malformed typed state");
            for (uint8_t bit : v.bools)
                if (bit > 1)
                    return _Bad("provider value " + _N(i) +
                                ": invalid bool array byte");
            uint64_t count = 1;
            switch (v.kind) {
            case Kind::Empty:
                count = 0;
                break;
            case Kind::FloatArray:
                count = v.floats.size();
                break;
            case Kind::DoubleArray:
                count = v.doubles.size();
                break;
            case Kind::Vec3fArray:
                count = v.vec3fs.size();
                break;
            case Kind::Vec3dArray:
                count = v.vec3ds.size();
                break;
            case Kind::IntArray:
                count = v.ints.size();
                break;
            case Kind::MatrixArray:
                count = v.matrices.size();
                break;
            case Kind::TokenArray:
                count = v.tokens.size();
                break;
            case Kind::BoolArray:
                count = v.bools.size();
                break;
            case Kind::Vec2fArray:
                count = v.vec2fs.size();
                break;
            default:
                break;
            }
            if (v.initialized && v.count != count)
                return _Bad("provider value " + _N(i) +
                            ": typed count differs from payload");
        }
        size_t propertyVersions = _f.phasedConsumers.size();
        for (const auto &chain : _f.propertyChains)
            propertyVersions += chain.revisions.size() + 1;
        std::vector<int> writers(n, -1);
        for (size_t i = 0; i < p.ops.size(); ++i) {
            const auto &op = p.ops[i];
            if (op.kind > 12 || op.kind == 8 || op.kind == 9 ||
                op.output >= n || op.owner.empty())
                return _Bad("provider op " + _N(i) +
                            ": invalid kind/output/owner");
            // An affine frame expression names its expression and its inputs
            // match that expression's layout; every other kind names none.
            const bool affine =
                op.kind == uint32_t(RigExecProviderOpKind::AffineFrame);
            if (affine ? !RigExecAffineFrameInputsMatch(
                             op.affineKind, op.inputs.size(), op.affineTargets)
                       : (op.affineKind != 0 || op.affineTargets != 0))
                return _Bad(
                    "provider op " + _N(i) +
                    ": affine frame expression does not match its inputs");
            if (writers[size_t(op.output)] >= 0)
                return _Bad("provider op " + _N(i) +
                            ": duplicate output producer");
            writers[size_t(op.output)] = int(i);
            for (auto input : op.inputs)
                if (input != UINT64_MAX && input >= n)
                    return _Bad("provider op " + _N(i) +
                                ": input out of range");
        }
        for (auto value : p.leaves)
            if (value >= n)
                return _Bad("provider leaf value out of range");
        const auto leaves = [&](const auto &rows, bool sampled) {
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto &leaf = rows[i];
                if (leaf.value >= n || leaf.path.empty())
                    return _Bad("provider bridge value/path invalid");
                if (writers[size_t(leaf.value)] >= 0)
                    return _Bad("provider bridge duplicates producer");
                writers[size_t(leaf.value)] = int(p.ops.size() + i);
                if (sampled) {
                    if (leaf.inputSlot < -1 ||
                        (leaf.inputSlot >= 0 &&
                         size_t(leaf.inputSlot) >= _f.inputs.size()))
                        return _Bad("provider sampled input slot out of range");
                    if (leaf.propertyVersion < -1 ||
                        (leaf.propertyVersion >= 0 &&
                         size_t(leaf.propertyVersion) >= propertyVersions))
                        return _Bad(
                            "provider sampled property version out of range");
                } else {
                    if (leaf.providerSlot < 0 ||
                        size_t(leaf.providerSlot) >=
                            _f.slotMeta->paths.size() ||
                        RigExecFormatPathText(
                            _f,
                            _f.slotMeta->paths[size_t(leaf.providerSlot)]) !=
                            leaf.path)
                        return _Bad("provider external slot out of range");
                }
            }
            return true;
        };
        if (!leaves(p.sampled, true) || !leaves(p.externalInputs, false))
            return false;
        for (size_t i = 0; i < p.routedInputs.size(); ++i) {
            const auto &route = p.routedInputs[i];
            if (route.value >= n || route.consumer.empty() ||
                route.source.empty() || route.readPhase.empty() ||
                !_Has(_f.crossDomainReads, route.crossRead))
                return _Bad("provider routed input " + _N(i) +
                            ": invalid value/context/cross read");
            if (writers[size_t(route.value)] >= 0)
                return _Bad("provider routed input " + _N(i) +
                            ": duplicate output producer");
            writers[size_t(route.value)] = int(p.ops.size() + p.sampled.size() +
                                               p.externalInputs.size() + i);
            const auto &read = _f.crossDomainReads[size_t(route.crossRead)];
            if (RigExecFormatPathText(_f, read.consumer) != route.consumer ||
                RigExecFormatPathText(_f, read.source) != route.source)
                return _Bad("provider routed input " + _N(i) +
                            ": cross read ownership differs");
        }
        std::vector<uint8_t> bodyOps(p.ops.size()),
            bodySampled(p.sampled.size()),
            bodyExternal(p.externalInputs.size()),
            bodyRouted(p.routedInputs.size()),
            bodyFrames(_f.pose->providerFrameInputs.size());
        const eval::spaces::ProviderProducers producers = _Producers();
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            if (const int64_t op = _ProviderOpOf(step); op >= 0) {
                if (size_t(op) >= p.ops.size() || bodyOps[size_t(op)]++)
                    return _Bad(_StepName(i) +
                                ": missing or duplicate provider op body");
                for (uint64_t input : p.ops[size_t(op)].inputs)
                    if (input != UINT64_MAX &&
                        !_BodyRead(i, fb::SlotDomain::SpaceValue, input))
                        return _Bad(_StepName(i) +
                                    ": missing SpaceValue operand read");
                continue;
            }
            const int64_t answer = _AnswerOf(step);
            if (answer < 0)
                continue;
            eval::spaces::ProviderProducer producer;
            size_t row = 0;
            const auto contains = [&](const auto &, fb::SlotDomain domain,
                                      uint64_t slot) {
                return _BodyRead(i, domain, slot);
            };
            uint64_t output = UINT64_MAX;
            // Named only on a refusal: building the label scans the file.
            const auto who = [&] { return _StepName(i); };
            if (!producers.Of(uint64_t(answer), &producer, &row))
                return _Bad(who() + ": answers no provider value producer");
            const size_t object = row;
            const int part = int(producer);
            if (part == 0) {
                if (object >= p.ops.size() || bodyOps[object]++)
                    return _Bad(who() +
                                ": missing or duplicate provider op body");
                const auto &op = p.ops[object];
                if (op.kind != uint32_t(RigExecProviderOpKind::Attribute))
                    return _Bad(who() + ": provider operation " + _N(object) +
                                " runs as an op node");
                output = op.output;
                for (uint64_t input : op.inputs)
                    if (input != UINT64_MAX &&
                        !contains(step.reads, fb::SlotDomain::SpaceValue,
                                  input))
                        return _Bad(who() +
                                    ": missing SpaceValue operand read");
            } else if (part == 2) {
                if (object >= p.sampled.size() || bodySampled[object]++)
                    return _Bad(who() +
                                ": missing or duplicate provider sampled body");
                const auto &leaf = p.sampled[object];
                output = leaf.value;
                if (!contains(step.reads, fb::SlotDomain::SpaceLeaf, object))
                    return _Bad(who() + ": missing SpaceLeaf read");
                if (leaf.propertyVersion != -1)
                    return _Bad(who() + ": raw provider source cannot select a "
                                        "property version");
            } else if (part == 1) {
                if (object >= p.externalInputs.size() || bodyExternal[object]++)
                    return _Bad(
                        who() +
                        ": missing or duplicate provider external body");
                const auto &leaf = p.externalInputs[object];
                output = leaf.value;
                if (leaf.computation ==
                    SchemaComputationText::computeRestFrame) {
                    if (leaf.providerSlot >= 0 &&
                        !contains(step.reads, fb::SlotDomain::Rest,
                                  uint32_t(leaf.providerSlot)))
                        return _Bad(who() + ": missing provider Rest read");
                } else if (leaf.computation ==
                               SchemaComputationText::computePointFrame ||
                           leaf.computation ==
                               SchemaComputationText::computeBasePointFrame) {
                    uint32_t expected = uint32_t(leaf.providerSlot);
                    if (leaf.frameVersion != int32_t(expected))
                        return _Bad(who() +
                                    ": provider frame version belongs to "
                                    "another phase or owner");
                    if (leaf.providerSlot >= 0 &&
                        (leaf.frameVersion < 0 ||
                         !_GraphValueSlot(uint32_t(fb::SlotDomain::PoseBase),
                                          uint32_t(leaf.frameVersion)) ||
                         !contains(step.reads, fb::SlotDomain::PoseBase,
                                   uint32_t(leaf.frameVersion))))
                        return _Bad(
                            who() +
                            ": missing or invalid provider PoseBase read");
                } else if (leaf.computation !=
                           SchemaComputationText::interveningSpace) {
                    return _Bad(who() +
                                ": unsupported provider external computation");
                }
            } else if (part == 3) {
                if (object >= p.routedInputs.size() || bodyRouted[object]++)
                    return _Bad(who() +
                                ": missing or duplicate provider routed body");
                const auto &route = p.routedInputs[object];
                output = route.value;
                const auto &read = _f.crossDomainReads[size_t(route.crossRead)];
                if (read.kind == fb::CrossDomainReadKind::PropertyResult &&
                    !contains(step.reads, fb::SlotDomain::PropertyResult,
                              read.propertyVersion))
                    return _Bad(who() + ": missing routed PropertyResult read");
                if (read.kind == fb::CrossDomainReadKind::SpaceValue &&
                    !contains(step.reads, fb::SlotDomain::SpaceValue,
                              uint32_t(read.spaceValue)))
                    return _Bad(who() + ": missing routed SpaceValue read");
                if (read.kind == fb::CrossDomainReadKind::PoseFrame)
                    for (uint32_t frame : read.frames)
                        if (!contains(step.reads,
                                      read.baseFrame ? fb::SlotDomain::PoseBase
                                                     : fb::SlotDomain::PoseFin,
                                      frame))
                            return _Bad(who() +
                                        ": missing routed pose frame read");
                if (read.kind == fb::CrossDomainReadKind::Points ||
                    read.kind == fb::CrossDomainReadKind::PointElement)
                    for (const auto &point : read.points) {
                        const uint32_t chain = uint32_t(point.first);
                        if (read.finalPoints &&
                            !contains(step.reads, fb::SlotDomain::ChainPoints,
                                      chain))
                            return _Bad(who() +
                                        ": missing routed ChainPoints read");
                        if (!read.finalPoints && point.second == 0 &&
                            !contains(step.reads, fb::SlotDomain::ChainBase,
                                      chain))
                            return _Bad(who() +
                                        ": missing routed ChainBase read");
                        if (!read.finalPoints && point.second > 0) {
                            const uint32_t revision =
                                uint32_t(
                                    _f.geometry->chainRevisionBegin[chain]) +
                                uint32_t(point.second) - 1;
                            std::vector<std::pair<fb::SlotDomain, uint64_t>>
                                groups;
                            const bool grouped =
                                _GroupReads(chain, uint32_t(point.second),
                                            &groups) &&
                                std::all_of(groups.begin(), groups.end(),
                                            [&](const auto &read) {
                                                return contains(
                                                    step.reads, read.first,
                                                    uint32_t(read.second));
                                            });
                            if (!grouped &&
                                (!contains(step.reads,
                                           fb::SlotDomain::RevisionDone,
                                           revision) ||
                                 !contains(step.reads,
                                           fb::SlotDomain::ChainDirty,
                                           revision)))
                                return _Bad(
                                    who() +
                                    ": missing routed point-version read");
                        }
                    }
            } else if (part == 4) {
                if (object >= _f.pose->providerFrameInputs.size() ||
                    bodyFrames[object]++)
                    return _Bad(who() +
                                ": missing or duplicate provider frame body");
                const auto &frame = _f.pose->providerFrameInputs[object];
                output = frame.value;
                if (frame.slot < 0 || size_t(frame.slot) >= _slots ||
                    output >= n ||
                    !_PathId(frame.reader, _Prim, who(), "reader") ||
                    (p.defaults[size_t(output)].kind !=
                         fb::ProviderValueKind::Frame &&
                     p.defaults[size_t(output)].kind !=
                         fb::ProviderValueKind::Empty) ||
                    !_GraphValueSlot(uint32_t(frame.base
                                                  ? fb::SlotDomain::PoseBase
                                                  : fb::SlotDomain::PoseFin),
                                     frame.version) ||
                    !contains(step.reads,
                              frame.base ? fb::SlotDomain::PoseBase
                                         : fb::SlotDomain::PoseFin,
                              frame.version))
                    return _Bad(
                        who() +
                        ": invalid or undeclared contextual provider frame");
                std::set<uint32_t> owned{uint32_t(frame.slot)};
                for (const auto &commit : _f.pose->commits) {
                    if (frame.base && !commit.solverOutput)
                        continue;
                    const auto &target =
                        frame.base ? commit.slotBaseWrites : commit.slotWrites;
                    const auto &carry =
                        frame.base ? commit.slotBaseCarry : commit.slotCarry;
                    for (size_t k = 0; k < commit.slots.size(); ++k)
                        if (commit.slots[k] == frame.slot) {
                            if (k < target.size())
                                owned.insert(target[k]);
                            if (k < carry.size())
                                owned.insert(carry[k]);
                        }
                    const auto &desc = frame.base ? commit.descendantBaseWrites
                                                  : commit.descendantWrites;
                    const auto &descCarry = frame.base
                                                ? commit.descendantBaseCarry
                                                : commit.descendantCarry;
                    for (size_t k = 0; k < commit.propagate.size(); ++k)
                        if (commit.propagate[k].first == frame.slot) {
                            if (k < desc.size())
                                owned.insert(desc[k]);
                            if (k < descCarry.size())
                                owned.insert(descCarry[k]);
                        }
                }
                for (const auto &refresh : _f.pose->providerRefreshes) {
                    if (refresh.slot == frame.slot)
                        owned.insert(frame.base ? refresh.baseWrite
                                                : refresh.finWrite);
                    for (const auto &carry : refresh.carries)
                        if (carry.slot == frame.slot)
                            owned.insert(frame.base ? carry.baseWrite
                                                    : carry.finWrite);
                }
                if (!owned.count(frame.version))
                    return _Bad(
                        who() +
                        ": provider frame version belongs to another owner");
                if (writers[size_t(output)] >= 0)
                    return _Bad(who() +
                                ": provider frame output has another producer");
                writers[size_t(output)] = int(p.ops.size() + p.sampled.size() +
                                              p.externalInputs.size() +
                                              p.routedInputs.size() + object);
            } else
                return _Bad(who() + ": unsupported provider body part");
            if (step.writes.size() != 1 ||
                step.writes[0].domain() != fb::SlotDomain::SpaceValue ||
                step.writes[0].begin() != output ||
                step.writes[0].end() != output + 1)
                return _Bad(who() + ": provider output ownership differs");
        }
        const auto complete = [&](const auto &rows, const auto &seen) {
            for (size_t i = 0; i < rows.size(); ++i)
                if (!seen[i] && !_ExcludedValue(fb::SlotDomain::SpaceValue,
                                                uint32_t(rows[i].output)))
                    return false;
            return true;
        };
        if (!complete(p.ops, bodyOps))
            return _Bad("provider op has no body or excluded output");
        const auto bridges = [&](const auto &rows, const auto &seen) {
            for (size_t i = 0; i < rows.size(); ++i)
                if (!seen[i] && !_ExcludedValue(fb::SlotDomain::SpaceValue,
                                                uint32_t(rows[i].value)))
                    return false;
            return true;
        };
        if (!bridges(p.sampled, bodySampled) ||
            !bridges(p.externalInputs, bodyExternal) ||
            !bridges(p.routedInputs, bodyRouted) ||
            !bridges(_f.pose->providerFrameInputs, bodyFrames))
            return _Bad("provider bridge has no body or excluded output");
        return true;
    }

    // The common graph proves its rows against Step declarations. This
    // separate check proves those declarations contain the actual body SSA
    // bindings, so a self-consistent graph cannot hide a body dependency.
    bool _PoseBodyDeclarations()
    {
        using D = fb::SlotDomain;
        using K = fb::StepKind;
        const auto &pose = *_f.pose;
        // Count exact kind/object identities once for this immutable file.
        // Invalid objects remain subject to the unchanged body/range checks.
        std::vector<size_t> checkpointProducers(pose.spaceCheckpoints.size(),
                                                0);
        std::vector<size_t> refreshProducers(pose.providerRefreshes.size(), 0);
        for (const auto &step : _f.steps) {
            if (step.object < 0)
                continue;
            if (const int64_t checkpoint = _CheckpointOf(step);
                checkpoint >= 0 &&
                size_t(checkpoint) < checkpointProducers.size())
                ++checkpointProducers[size_t(checkpoint)];
        }
        for (const auto &step : _f.steps)
            if (const int64_t refresh = _RefreshOf(step);
                refresh >= 0 && size_t(refresh) < refreshProducers.size())
                ++refreshProducers[size_t(refresh)];
        std::vector<uint32_t> finLast(_slots), baseLast(_slots);
        for (size_t slot = 0; slot < _slots; ++slot)
            finLast[slot] = baseLast[slot] = uint32_t(slot);
        for (const auto &commit : pose.commits) {
            for (int32_t slot : commit.slots) {
                finLast[size_t(slot)] = uint32_t(_slots + size_t(slot));
                if (commit.solverOutput)
                    baseLast[size_t(slot)] = uint32_t(_slots + size_t(slot));
            }
            for (const auto &entry : commit.propagate) {
                finLast[size_t(entry.first)] =
                    uint32_t(_slots + size_t(entry.first));
                if (commit.solverOutput)
                    baseLast[size_t(entry.first)] =
                        uint32_t(_slots + size_t(entry.first));
            }
        }
        for (const auto &refresh : pose.providerRefreshes) {
            finLast[size_t(refresh.slot)] = baseLast[size_t(refresh.slot)] =
                uint32_t(_slots + size_t(refresh.slot));
            for (const auto &carry : refresh.carries)
                finLast[size_t(carry.slot)] = baseLast[size_t(carry.slot)] =
                    uint32_t(_slots + size_t(carry.slot));
        }
        _bodyFinLast = finLast;
        _bodyBaseLast = baseLast;
        for (size_t context = 0; context < pose.spaceCheckpoints.size();
             ++context) {
            const auto &record = pose.spaceCheckpoints[context];
            const std::string label =
                "pose.space_checkpoints[" + _N(context) + "]";
            if (record.key.empty())
                return _Bad(label + ": empty key");
            if (!_Index(record.anchor, _slots, true, label, "anchor") ||
                !_Indices(record.recompose, _slots, false, label, "recompose"))
                return false;
            for (int slot : record.recompose)
                if (_f.slotMeta->slotKind[size_t(slot)] !=
                    fb::SlotKind::FirstFramePose)
                    return _Bad(label + ": recompose is not a provider");
            const size_t producers = checkpointProducers[context];
            if (producers > 1 ||
                (producers == 0 &&
                 !_ExcludedValue(D::SwitchFrame, uint32_t(context))))
                return _Bad("pose.space_checkpoints[" + _N(context) +
                            "]: missing or duplicate producer");
        }
        for (size_t context = 0; context < pose.providerRefreshes.size();
             ++context) {
            const auto &refresh = pose.providerRefreshes[context];
            const size_t producers = refreshProducers[context];
            bool excluded = _ExcludedValue(D::PoseBase, refresh.baseWrite) &&
                            _ExcludedValue(D::PoseFin, refresh.finWrite);
            for (const auto &carry : refresh.carries)
                excluded = excluded &&
                           _ExcludedValue(D::PoseBase, carry.baseWrite) &&
                           _ExcludedValue(D::PoseFin, carry.finWrite);
            if (producers > 1 || (!producers && !excluded))
                return _Bad("pose.provider_refreshes[" + _N(context) +
                            "]: missing or duplicate producer");
        }
        for (size_t owner = 0; owner < _f.steps.size(); ++owner) {
            const auto &step = _f.steps[owner];
            std::set<std::pair<D, uint32_t>> reads, writes;
            const auto read = [&](D domain, uint32_t value) {
                reads.emplace(domain, value);
            };
            const auto readAll = [&](D domain, const auto &values) {
                for (auto value : values)
                    read(domain, uint32_t(value));
            };
            const auto writeAll = [&](D domain, const auto &values) {
                for (auto value : values)
                    writes.emplace(domain, uint32_t(value));
            };
            if (const int64_t restGroup = _RestGroupOf(step),
                ladderGroup = _LadderGroupOf(step);
                restGroup >= 0 || ladderGroup >= 0) {
                const bool restBody = restGroup >= 0;
                const int64_t object = restBody ? restGroup : ladderGroup;
                if (!_Has(pose.composeGroups, object))
                    return _Bad(_StepName(owner) + ": invalid compose group");
                const auto &group = pose.composeGroups[size_t(object)];
                for (int32_t slot = group.begin; slot < group.end; ++slot) {
                    if (_f.slotMeta->slotKind[size_t(slot)] !=
                        fb::SlotKind::FirstFramePose)
                        continue;
                    const auto &values = pose.ladders[size_t(slot)].spaceValues;
                    for (size_t channel = 0; channel < values.size(); ++channel)
                        if ((restBody ? channel == 0 : channel != 0) &&
                            values[channel] >= 0)
                            read(D::SpaceValue, uint32_t(values[channel]));
                }
            } else if (const int64_t object = _CheckpointOf(step);
                       object >= 0) {
                if (size_t(object) >= pose.spaceCheckpoints.size())
                    return _Bad(_StepName(owner) + ": invalid checkpoint body");
                const auto &checkpoint = pose.spaceCheckpoints[size_t(object)];
                if (checkpoint.key.empty() ||
                    !_Index(checkpoint.anchor, _slots, true, _StepName(owner),
                            "anchor") ||
                    !_Indices(checkpoint.recompose, _slots, false,
                              _StepName(owner), "recompose"))
                    return false;
                if (checkpoint.anchor >= 0)
                    read(D::PosedM, uint32_t(checkpoint.anchor));
                for (int slot : checkpoint.recompose) {
                    if (pose.ladders.size() <= size_t(slot) ||
                        _f.slotMeta->slotKind[size_t(slot)] !=
                            fb::SlotKind::FirstFramePose)
                        return _Bad(_StepName(owner) +
                                    ": checkpoint recompose is not a provider");
                    read(D::Avars, uint32_t(slot));
                    read(D::Ladder, uint32_t(slot));
                }
                writes.emplace(D::SwitchFrame, uint32_t(object));
            } else if (const int64_t index = _RefreshOf(step); index >= 0) {
                if (size_t(index) >= pose.providerRefreshes.size())
                    return _Bad(_StepName(owner) +
                                ": invalid provider refresh body");
                const auto &refresh = pose.providerRefreshes[size_t(index)];
                if (!_f.providerProgram ||
                    refresh.baseValue >= _f.providerProgram->valueKeys.size() ||
                    refresh.currentValue >=
                        _f.providerProgram->valueKeys.size() ||
                    (_f.providerProgram->defaults[size_t(refresh.baseValue)]
                             .kind != fb::ProviderValueKind::Frame &&
                     _f.providerProgram->defaults[size_t(refresh.baseValue)]
                             .kind != fb::ProviderValueKind::Empty) ||
                    (_f.providerProgram->defaults[size_t(refresh.currentValue)]
                             .kind != fb::ProviderValueKind::Frame &&
                     _f.providerProgram->defaults[size_t(refresh.currentValue)]
                             .kind != fb::ProviderValueKind::Empty))
                    return _Bad(
                        _StepName(owner) +
                        ": provider refresh has invalid expression values");
                const auto expressionOwned = [&](uint64_t value) {
                    size_t producers = 0;
                    for (const auto &op : _f.providerProgram->ops)
                        if (op.output == value &&
                            op.kind ==
                                uint32_t(RigExecProviderOpKind::PosedFrame) &&
                            op.owner ==
                                RigExecFormatPathText(
                                    _f,
                                    _f.slotMeta->paths[size_t(refresh.slot)]))
                            ++producers;
                    return producers == 1;
                };
                if (!expressionOwned(refresh.baseValue) ||
                    !expressionOwned(refresh.currentValue))
                    return _Bad(_StepName(owner) +
                                ": provider refresh expression belongs to "
                                "another owner or kind");
                read(D::SpaceValue, uint32_t(refresh.baseValue));
                read(D::SpaceValue, uint32_t(refresh.currentValue));
                read(D::PoseBase, refresh.baseRead);
                read(D::PoseFin, refresh.finRead);
                writes.emplace(D::PoseBase, refresh.baseWrite);
                writes.emplace(D::PoseFin, refresh.finWrite);
                for (const auto &carry : refresh.carries) {
                    read(D::PoseBase, carry.baseRead);
                    read(D::PoseFin, carry.finRead);
                    writes.emplace(D::PoseBase, carry.baseWrite);
                    writes.emplace(D::PoseFin, carry.finWrite);
                    for (int32_t blocker : carry.blockingSlots) {
                        if (!_Has(pose.ladders, blocker) ||
                            !pose.ladders[size_t(blocker)].parentSpace)
                            return _Bad(_StepName(owner) +
                                        ": provider refresh blocker lacks "
                                        "parent-space binding");
                        if (!_RequireCandidateReads(
                                owner,
                                *pose.ladders[size_t(blocker)].parentSpace))
                            return false;
                        const std::string rawPath =
                            RigExecFormatPathText(
                                _f, _f.slotMeta->paths[size_t(blocker)]) +
                            "." + SchemaAttrText::parentSpace;
                        size_t rawRow = 0, rawMatches = 0;
                        for (size_t index = 0;
                             index < _f.providerProgram->sampled.size();
                             ++index)
                            if (_f.providerProgram->sampled[index].path ==
                                rawPath) {
                                rawRow = index;
                                ++rawMatches;
                            }
                        if (rawMatches != 1)
                            return _Bad(_StepName(owner) +
                                        ": provider refresh blocker lacks "
                                        "exact raw source");
                        const auto &raw = _f.providerProgram->sampled[rawRow];
                        if (raw.propertyVersion != -1 || raw.inputSlot < 0 ||
                            size_t(raw.inputSlot) >= _f.inputs.size() ||
                            _f.inputs[size_t(raw.inputSlot)].type() !=
                                InputTag::Matrix4d ||
                            RigExecFormatPathText(
                                _f, _f.inputs[size_t(raw.inputSlot)].name()) !=
                                rawPath)
                            return _Bad(_StepName(owner) +
                                        ": provider refresh blocker raw source "
                                        "type or identity differs");
                        read(D::SpaceLeaf, uint32_t(rawRow));
                    }
                }
                for (const auto &guard : refresh.priorConstraints)
                    read(D::CommitTable, guard.first);
                std::set<std::pair<D, uint32_t>> declared;
                for (const auto &range : step.writes)
                    for (uint32_t slot = range.begin(); slot < range.end();
                         ++slot)
                        declared.emplace(range.domain(), slot);
                if (declared != writes)
                    return _Bad(_StepName(owner) +
                                ": provider refresh write ownership differs");
            } else if (const int64_t composeGroup = _ComposeGroupOf(step);
                       composeGroup >= 0) {
                if (!_Has(pose.composeGroups, composeGroup))
                    return _Bad(_StepName(owner) + ": invalid compose group");
                const auto &group = pose.composeGroups[size_t(composeGroup)];
                for (const auto &sw : pose.spaceSwitches)
                    if (sw.slot >= int32_t(group.begin) &&
                        sw.slot < int32_t(group.end)) {
                        const auto version =
                            [&](const fb::RigExecWireFrameVersion &value) {
                                if (value.context >= 0)
                                    read(D::SwitchFrame,
                                         uint32_t(value.context));
                            };
                        version(*sw.parentRead);
                        version(*sw.spaceRead);
                        for (const auto &value : sw.sourceReads)
                            version(value);
                    }
                for (const auto &ac : pose.autoClavicles) {
                    if (ac.slot < group.begin || ac.slot >= group.end)
                        continue;
                    for (const auto &frame : ac.frames) {
                        if (frame.slot < 0)
                            continue;
                        if (frame.computation == 2)
                            read(D::Rest, uint32_t(frame.slot));
                        else if (frame.computation == 1)
                            read(D::Ladder, uint32_t(frame.slot));
                        else if (frame.recompose.empty() &&
                                 frame.slot != ac.slot)
                            read(D::PoseFin, uint32_t(frame.slot));
                        for (int child : frame.recompose) {
                            read(D::Avars, uint32_t(child));
                            read(D::Ladder, uint32_t(child));
                        }
                    }
                    for (const auto &input : ac.scalars)
                        if (!_RequireCandidateReads(owner, input))
                            return false;
                }
            } else if (const int64_t si = _SolverOf(step); si >= 0) {
                if (!_Has(pose.solvers, si))
                    return _Bad(_StepName(owner) +
                                ": solver body object out of range");
                const auto &solver = pose.solvers[size_t(si)];
                readAll(D::PoseFin, solver.controlReads);
                for (const int32_t input : {solver.inA, solver.inB})
                    if (input >= 0)
                        read(D::Aggregate, uint32_t(input));
                if (solver.ribbonPointsRead >= 0 &&
                    !_RequireCrossRead(owner, size_t(solver.ribbonPointsRead)))
                    return false;
                for (const auto binding :
                     {std::make_pair(solver.start, solver.startRead),
                      std::make_pair(solver.root, solver.rootRead),
                      std::make_pair(solver.mid, solver.midRead),
                      std::make_pair(solver.end, solver.endRead),
                      std::make_pair(solver.pole, solver.poleRead),
                      std::make_pair(solver.spaceSlot,
                                     uint32_t(solver.spaceRead))})
                    if (binding.first >= 0)
                        read(D::PoseFin, binding.second);
                for (size_t k = 0; k < solver.restReads.size(); ++k)
                    if (k < solver.restIsLive.size() && solver.restIsLive[k])
                        read(D::PoseFin, solver.restReads[k]);
            } else if (const int64_t ip = _InterpolatorOf(step); ip >= 0) {
                if (!_Has(pose.poseInterpolators, ip))
                    return _Bad(_StepName(owner) +
                                ": interpolator body object out of range");
                const auto &interp = pose.poseInterpolators[size_t(ip)];
                if (interp.driverSlot >= 0)
                    read(D::PoseFin, finLast[size_t(interp.driverSlot)]);
                if (interp.parentSlot >= 0)
                    read(D::PoseFin, finLast[size_t(interp.parentSlot)]);
                for (size_t e = 0; e < interp.extraDriverSlots.size() &&
                                   e < interp.extraParentSlots.size();
                     ++e) {
                    read(D::PoseFin,
                         finLast[size_t(interp.extraDriverSlots[e])]);
                    if (interp.extraParentSlots[e] >= 0)
                        read(D::PoseFin,
                             finLast[size_t(interp.extraParentSlots[e])]);
                }
            } else if (_CommitOf(step) >= 0) {
                if (!_Has(pose.commits, _CommitOf(step)))
                    return _Bad(_StepName(owner) +
                                ": commit body object out of range");
                const auto &commit = pose.commits[size_t(_CommitOf(step))];
                if (const int64_t cw = _ConstraintOf(step); cw >= 0) {
                    if (!_Has(pose.walkSteps, cw) ||
                        pose.walkSteps[size_t(cw)].solverBatch ||
                        !_Has(pose.constraints,
                              pose.walkSteps[size_t(cw)].index))
                        return _Bad(_StepName(owner) +
                                    ": constraint body object out of range");
                    const auto &c = pose.constraints[size_t(
                        pose.walkSteps[size_t(cw)].index)];
                    if (commit.sourceReads.size() < c.sources.size() ||
                        commit.poleReads.size() < c.poleObjects.size())
                        return _Bad(
                            _StepName(owner) +
                            ": incomplete constraint body SSA bindings");
                    for (size_t k = 0; k < c.sources.size(); ++k)
                        if (c.sources[k] >= 0)
                            read(D::PoseFin, commit.sourceReads[k]);
                    if (c.target >= 0)
                        read(D::PoseFin, commit.targetRead);
                    readAll(D::PoseFin, commit.targetReads);
                    if (c.worldUpObject >= 0)
                        read(D::PoseFin, commit.worldUpRead);
                    if (c.spaceSlot >= 0)
                        read(D::PosedM, uint32_t(c.spaceSlot));
                    if (c.effector >= 0)
                        read(D::PoseFin, commit.effectorRead);
                    for (size_t k = 0; k < c.poleObjects.size(); ++k)
                        if (c.poleObjects[k] >= 0)
                            read(D::PoseFin, commit.poleReads[k]);
                    const auto ancestors = [&](const auto &values) {
                        for (const auto &value : values) {
                            read(D::PoseFin, value.fin);
                            read(D::PoseBase, value.base);
                        }
                    };
                    for (const auto &values : commit.sourceAncestors)
                        ancestors(values.v);
                    for (const auto &values : commit.poleAncestors)
                        ancestors(values.v);
                    ancestors(commit.worldUpAncestors);
                    ancestors(commit.effectorAncestors);
                    if (c.ikFkMatch) {
                        if (c.sources.size() != 10)
                            return _Bad(_StepName(owner) +
                                        ": IK/FK match needs ten frame inputs");
                        for (size_t k = 5; k < 10; ++k)
                            read(D::Avars, uint32_t(c.sources[k]));
                        read(D::PoseBase, baseLast[size_t(c.sources[6])]);
                    }
                }
                const bool apply = _ConstraintOf(step) < 0;
                if (apply) {
                    // What it applies: a constraint's solved candidates, or
                    // those of every solver in the batch.
                    const size_t w = size_t(_CommitOf(step));
                    if (!_Has(pose.walkSteps, w))
                        return _Bad(_StepName(owner) +
                                    ": commit body walk step out of range");
                    if (pose.walkSteps[w].solverBatch)
                        readAll(D::Candidates, pose.walkSteps[w].batchSolvers);
                    else
                        read(D::CommitTable, uint32_t(w));
                    readAll(D::PoseFin, commit.slotReads);
                    const size_t end = commit.propagate.size();
                    if (commit.descendantReads.size() < end ||
                        commit.closestReads.size() < end)
                        return _Bad(
                            _StepName(owner) +
                            ": incomplete propagation body SSA bindings");
                    for (size_t k = 0; k < end; ++k) {
                        read(D::PoseFin, commit.descendantReads[k]);
                        read(D::PoseFin, commit.closestReads[k]);
                    }
                }
                if (apply) {
                    writeAll(D::PoseFin, commit.slotWrites);
                    writeAll(D::PoseFin, commit.descendantWrites);
                    writeAll(D::PoseBase, commit.slotBaseWrites);
                    writeAll(D::PoseBase, commit.descendantBaseWrites);
                    const auto carries = [&](D domain, const auto &values) {
                        for (auto value : values) {
                            if (!writes.count({domain, uint32_t(value)}))
                                read(domain, uint32_t(value));
                        }
                    };
                    carries(D::PoseFin, commit.slotCarry);
                    carries(D::PoseFin, commit.descendantCarry);
                    carries(D::PoseBase, commit.slotBaseCarry);
                    carries(D::PoseBase, commit.descendantBaseCarry);
                }
            }
            for (const auto &value : reads)
                if (!_BodyRead(owner, value.first, value.second))
                    return _Bad(_StepName(owner) + ": body SSA missing read " +
                                fb::EnumNameSlotDomain(value.first) + "[" +
                                _N(value.second) + "]");
            for (const auto &value : writes) {
                const bool declared =
                    std::any_of(step.writes.begin(), step.writes.end(),
                                [&](const auto &range) {
                                    return range.domain() == value.first &&
                                           range.begin() <= value.second &&
                                           value.second < range.end();
                                });
                if (!declared)
                    return _Bad(_StepName(owner) + ": body SSA missing write " +
                                fb::EnumNameSlotDomain(value.first) + "[" +
                                _N(value.second) + "]");
            }
        }
        return true;
    }

    void _CollectGeometryBodyReads()
    {
        using D = fb::SlotDomain;
        using K = fb::StepKind;
        const auto &g = *_f.geometry;
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            const auto read = [&](D domain, uint32_t slot) {
                _bodyReads[i].emplace(domain, slot);
            };
            const auto point = [&](uint32_t chain, uint32_t version) {
                std::vector<std::pair<D, uint64_t>> groups;
                if (version == 0)
                    read(D::ChainBase, chain);
                else if (_GroupReads(chain, version, &groups))
                    for (const auto &[domain, slot] : groups)
                        read(domain, uint32_t(slot));
            };
            if (_PacketObjectOf(step) >= 0 &&
                _Has(g.weightObjects, _PacketObjectOf(step))) {
                const auto &weight =
                    g.weightObjects[size_t(_PacketObjectOf(step))];
                if (weight.base >= 0)
                    read(D::WeightPacket, uint32_t(weight.base));
                for (int32_t input : weight.inputs)
                    read(D::WeightPacket, uint32_t(input));
                if (weight.providerSlot >= 0 &&
                    size_t(weight.providerSlot) < _bodyBaseLast.size())
                    read(D::PoseBase,
                         _bodyBaseLast[size_t(weight.providerSlot)]);
                continue;
            }
            if (const int64_t f = _FieldOf(step);
                f >= 0 && _Has(g.weightFields, f)) {
                const auto &field = g.weightFields[size_t(f)];
                std::vector<std::pair<D, uint64_t>> groups;
                if (field.form == fb::WeightFieldForm::Revision &&
                    _Has(g.revisionIndex, field.consumer)) {
                    const auto &index = g.revisionIndex[size_t(field.consumer)];
                    read(D::ChainBase, uint32_t(index.first));
                    // An op chain's own version is read through its groups.
                    if (index.second > 0 &&
                        _GroupReads(uint64_t(index.first),
                                    uint32_t(index.second), &groups))
                        for (const auto &[domain, slot] : groups)
                            read(domain, uint32_t(slot));
                }
                for (int32_t slot : field.volumes)
                    read(field.placementPhase ==
                                 fb::WeightFieldPlacementPhase::Base
                             ? D::WeightFramesBase
                             : D::WeightFrames,
                         uint32_t(slot));
                continue;
            }
            if (_PlacementSlotOf(step) >= 0) {
                const size_t node = size_t(step.object);
                const int64_t lookup = _placementLookup[node];
                if (lookup >= 0 &&
                    size_t(lookup) < _f.opGraph->lookups.size() &&
                    _f.opGraph->lookups[size_t(lookup)] &&
                    _f.opGraph->lookups[size_t(lookup)]->source == 1) {
                    const auto &version = *_f.opGraph->lookups[size_t(lookup)];
                    read(version.part ? D::PoseBase : D::PoseFin,
                         version.object);
                }
                continue;
            }
            if (const int64_t cw = _ConstraintOf(step, true);
                cw >= 0 && _Has(_f.pose->walkSteps, cw)) {
                const auto &walk = _f.pose->walkSteps[size_t(cw)];
                if (!walk.solverBatch &&
                    _Has(_f.pose->constraints, walk.index)) {
                    const auto &constraint =
                        _f.pose->constraints[size_t(walk.index)];
                    if (constraint.weightField >= 0)
                        read(D::WeightField, uint32_t(constraint.weightField));
                }
            }
            // An op chain's tail: every revision's join, which reads its
            // packet, its transforms when it folds them, its weight packet
            // and the groups it writes, then the status sweep.
            if (step.kind == K::OpChainTail && _Has(g.chains, step.object) &&
                _Has(_groupWritten, step.object)) {
                const size_t c = size_t(step.object);
                const auto &chain = g.chains[c];
                read(D::ChainBase, uint32_t(c));
                for (size_t r = 0; r < chain.revisions.size(); ++r) {
                    const auto &revision = chain.revisions[r];
                    const uint32_t id =
                        uint32_t(g.chainRevisionBegin[c]) + uint32_t(r);
                    read(D::RevisionPacket, id);
                    if (revision.op == uint8_t(fb::RevisionOp::Matrix))
                        read(D::RevisionTransforms, id);
                    if (revision.weightObject >= 0)
                        read(D::WeightPacket, uint32_t(revision.weightObject));
                    if (r < _groupWritten[c].size())
                        for (size_t k = 0; k < _groupWritten[c][r].size(); ++k)
                            if (_groupWritten[c][r][k])
                                read(D::RevisionOut,
                                     uint32_t(revision.chunkBase) +
                                         uint32_t(k));
                }
                continue;
            }
        }
    }

    /// What the op steps read through their nodes: the values other nodes
    /// compute for them, and the poses, matrices, chains and solver frames
    /// their inputs name. Of what DeclarePortReads (bakedOpNodes.cpp)
    /// declares for a node it follows the values of other nodes, the chain
    /// and matrix inputs, and the Matrix, FrameRecord, ConstraintDelta and
    /// RevisionLeaf ChainBase and DriverFrames lookups; it does not follow a
    /// blend sample's or a blend channel's reads. A read added there must be
    /// added here. It may name more than a step reads, since _BodyRead keeps
    /// only what the step declares.
    void _CollectNodeBodyReads()
    {
        using D = fb::SlotDomain;
        using K = fb::StepKind;
        if (!_f.opGraph)
            return;
        const auto &graph = *_f.opGraph;
        const auto &g = *_f.geometry;
        // The steps running each node, and the nodes each step runs.
        std::vector<std::vector<size_t>> stepsOf(graph.nodes.size());
        std::vector<std::vector<uint32_t>> nodesOf(_f.steps.size());
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            if (step.kind == K::OpNode && _Has(graph.nodes, step.object))
                nodesOf[i] = {uint32_t(step.object)};
            else if ((step.kind == K::OpChainHead ||
                      step.kind == K::OpChainRange) &&
                     _Has(graph.chains, step.object) &&
                     graph.chains[size_t(step.object)])
                nodesOf[i] = graph.chains[size_t(step.object)]->members;
            for (const uint32_t node : nodesOf[i])
                if (node < stepsOf.size())
                    stepsOf[node].push_back(i);
        }
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto read = [&](D domain, uint64_t slot) {
                if (slot <= UINT32_MAX)
                    _BodyRead(i, domain, slot);
            };
            const auto groups = [&](uint64_t chain, uint32_t version) {
                std::vector<std::pair<D, uint64_t>> slots;
                if (version == 0)
                    read(D::ChainBase, chain);
                else if (_GroupReads(chain, version, &slots))
                    for (const auto &[domain, slot] : slots)
                        read(domain, slot);
            };
            const auto lookUp = [&](const fb::RigExecWireOpLookup &lookup) {
                switch (lookup.source) {
                case 1: // PoseVersion
                    read(lookup.part ? D::PoseBase : D::PoseFin, lookup.object);
                    break;
                case 3: // ChainVersion
                    if (_Has(g.chains, lookup.object) && lookup.part >= 0)
                        groups(lookup.object, uint32_t(lookup.part));
                    break;
                case 6: // Matrix
                    read(lookup.part ? D::BaseMatrix : D::FinalMatrix,
                         lookup.object);
                    break;
                case 7: // FrameRecord
                    read(D::FrameMatrix, lookup.object);
                    break;
                case 8: // ConstraintDelta
                    read(D::ConstraintDelta, lookup.object);
                    break;
                case 10: // RevisionLeaf
                    if (_Has(g.revisionIndex, lookup.object)) {
                        const auto &index =
                            g.revisionIndex[size_t(lookup.object)];
                        read(D::ChainBase, uint64_t(index.first));
                        // DriverFrames: the frames of the revision's solver,
                        // whose index nothing here checked: _BodyRead drops
                        // one the step does not declare.
                        if (lookup.read == 56 && _Has(g.chains, index.first) &&
                            _Has(g.chains[size_t(index.first)].revisions,
                                 index.second)) {
                            const int32_t solver =
                                g.chains[size_t(index.first)]
                                    .revisions[size_t(index.second)]
                                    .driverFramesSolver;
                            if (solver >= 0)
                                read(D::Aggregate, uint64_t(solver));
                        }
                    }
                    break;
                case 13: // CommitRecordGate
                    read(D::CommitTable, lookup.object);
                    break;
                case 14: // ProviderFrame
                    if (_Has(_f.pose->providerRefreshes, lookup.object)) {
                        const auto &refresh =
                            _f.pose->providerRefreshes[size_t(lookup.object)];
                        read(D::SpaceValue, lookup.read ? refresh.currentValue
                                                        : refresh.baseValue);
                    }
                    break;
                default:
                    break;
                }
            };
            for (const uint32_t n : nodesOf[i]) {
                if (n >= graph.nodes.size() || !graph.nodes[n])
                    continue;
                for (const auto &input : graph.nodes[n]->inputs) {
                    if (!input)
                        continue;
                    if (_Has(stepsOf, input->node))
                        for (const size_t from : stepsOf[size_t(input->node)])
                            for (const auto &write : _f.steps[from].writes)
                                if (from != i &&
                                    (write.domain() == D::OpValue ||
                                     write.domain() == D::OpGroupValue))
                                    for (uint32_t slot = write.begin();
                                         slot < write.end(); ++slot)
                                        read(write.domain(), slot);
                    if (input->host == 0 && _Has(g.chains, input->object))
                        groups(input->object,
                               uint32_t(g.chains[size_t(input->object)]
                                            .revisions.size()));
                    else if (input->host == 1)
                        read(D::FinalMatrix, input->object);
                    else if (input->host == 2)
                        read(D::BaseMatrix, input->object);
                    if (input->host != 4 || !_Has(graph.lookups, input->object))
                        continue;
                    const auto &lookup = graph.lookups[size_t(input->object)];
                    if (!lookup)
                        continue;
                    if (lookup->source != 5 && lookup->source != 9) {
                        lookUp(*lookup);
                        continue;
                    }
                    for (int32_t e = 0; e < lookup->part; ++e) {
                        const uint64_t at =
                            uint64_t(lookup->object) + uint64_t(e);
                        if (at >= graph.lookups.size())
                            break;
                        const auto &element = graph.lookups[size_t(at)];
                        if (!element)
                            continue;
                        if (element->source != 9) {
                            lookUp(*element);
                            continue;
                        }
                        // A List of Selected transforms.
                        for (int32_t k = 0; k < element->part; ++k) {
                            const uint64_t one =
                                uint64_t(element->object) + uint64_t(k);
                            if (one >= graph.lookups.size())
                                break;
                            if (graph.lookups[size_t(one)])
                                lookUp(*graph.lookups[size_t(one)]);
                        }
                    }
                }
            }
        }
    }

    bool _RequiredStageFrames()
    {
        using D = fb::SlotDomain;
        using K = fb::StepKind;
        _CollectGeometryBodyReads();
        _CollectNodeBodyReads();
        const auto *admission = _f.pose->requiredStageFramesAdmission.get();
        if (!admission || admission->admitted > 1 ||
            (admission->admitted ? admission->firstBadTarget != -1
                                 : admission->firstBadTarget < 0 ||
                                       size_t(admission->firstBadTarget) >=
                                           _f.slotMeta->xformSlots.size()))
            return _Bad("pose.required_stage_frames_admission: invalid "
                        "admission or first failed target");
        for (uint64_t id : _f.commonGraph->excludedValues)
            if (id < _f.commonGraph->valueSpecs.size() &&
                _f.commonGraph->valueSpecs[size_t(id)].domain ==
                    uint32_t(D::RequiredStageFramesAdmission))
                return _Bad("common_graph.excluded_values: required "
                            "stage-frame admission cannot be excluded");
        const auto prep = [this](const RigExecWireStep &step) {
            return _PropertyPart(step, nullptr, nullptr) ||
                   _RestGroupOf(step) >= 0 || _LadderGroupOf(step) >= 0;
        };
        std::map<std::pair<D, uint32_t>, std::vector<size_t>> producers;
        std::vector<size_t> pending;
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            for (const auto &range : step.writes) {
                if (range.domain() == D::RequiredStageFramesAdmission)
                    return _Bad(
                        _StepName(i) +
                        ": required stage-frame admission is source-only");
            }
            if (!prep(step))
                continue;
            pending.push_back(i);
            size_t propertyChain = 0, propertyPart = 0;
            if (_PropertyPart(step, &propertyChain, &propertyPart)) {
                const auto &chain = _f.propertyChains[propertyChain];
                const auto &revision = chain.revisions[propertyPart - 1];
                if (propertyPart > 1 &&
                    !_BodyRead(i, D::PropertyResult,
                               chain.versionBase + uint32_t(propertyPart) - 1))
                    return false;
                if (revision.weightField >= 0 &&
                    !_BodyRead(i, D::WeightField,
                               uint32_t(revision.weightField)))
                    return _Bad(_StepName(i) +
                                ": missing actual property weight-field read");
                for (const auto *read :
                     {revision.enabled.get(), revision.defaultWeight.get(),
                      revision.value.get(), revision.min.get(),
                      revision.max.get()})
                    if (read && !_RequireCandidateReads(i, *read))
                        return false;
            }
            // These memo bindings were checked against the exact body bindings above.
            for (const auto &read : step.headInputReads)
                if (!_RequireCandidateReads(i, read))
                    return false;
        }
        // Only actual body reads can be queried by ancestry. Intersect each
        // writer range with those keys instead of expanding unused slots.
        std::set<std::pair<D, uint32_t>> actualReads;
        for (const auto &owner : _bodyReads)
            actualReads.insert(owner.second.begin(), owner.second.end());
        for (size_t i = 0; i < _f.steps.size(); ++i)
            for (const auto &range : _f.steps[i].writes) {
                auto read = actualReads.lower_bound(
                    std::make_pair(range.domain(), range.begin()));
                for (; read != actualReads.end() &&
                       read->first == range.domain() &&
                       read->second < range.end();
                     ++read)
                    producers[*read].push_back(i);
            }
        std::set<size_t> ancestors;
        while (!pending.empty()) {
            const size_t owner = pending.back();
            pending.pop_back();
            if (!ancestors.insert(owner).second)
                continue;
            const auto found = _bodyReads.find(owner);
            if (found == _bodyReads.end())
                continue;
            for (const auto &read : found->second) {
                const auto producer = producers.find(read);
                if (producer != producers.end())
                    pending.insert(pending.end(), producer->second.begin(),
                                   producer->second.end());
            }
        }
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            const bool helper = _FieldOf(step) >= 0 || _AnswerOf(step) >= 0 ||
                                _ProviderOpOf(step) >= 0;
            const bool required = !prep(step) && _AvarSlotOf(step) < 0 &&
                                  !(helper && ancestors.count(i));
            size_t count = 0;
            for (const auto &range : step.reads)
                if (range.domain() == D::RequiredStageFramesAdmission) {
                    if (range.begin() != 0 || range.end() != 1)
                        return _Bad(_StepName(i) +
                                    ": required stage-frame admission must "
                                    "read exactly source slot zero");
                    ++count;
                }
            if (count != size_t(required))
                return _Bad(_StepName(i) +
                            ": required stage-frame admission read differs "
                            "from actual preparation role");
        }
        return true;
    }

    bool _HeadChecks()
    {
        const size_t slots = _f.slotMeta->paths.size();
        size_t versions = 0;
        for (size_t c = 0; c < _f.propertyChains.size(); ++c) {
            versions += _f.propertyChains[c].revisions.size() + 1;
        }
        for (size_t r = 0; r < _f.phasedConsumers.size(); ++r)
            if (_f.phasedConsumers[r].version != versions++)
                return _Bad("PropertyRevision record " + _N(r) +
                            ": noncanonical version");
        std::vector<int64_t> writers(versions, -1);
        std::vector<int64_t> rest(slots, -1), ladder(slots, -1);
        const auto producerDomain = [](fb::SlotDomain domain) {
            return domain == fb::SlotDomain::PropertyResult ||
                   domain == fb::SlotDomain::Rest ||
                   domain == fb::SlotDomain::Ladder;
        };
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            size_t propertyChain = 0, propertyPart = 0;
            const bool property =
                _PropertyPart(step, &propertyChain, &propertyPart);
            const int64_t restGroup = _RestGroupOf(step);
            const int64_t ladderGroup = _LadderGroupOf(step);
            const bool kindHead =
                property || restGroup >= 0 || ladderGroup >= 0 ||
                (_FieldOf(step) >= 0 &&
                 _Has(_f.geometry->weightFields, _FieldOf(step)) &&
                 _f.geometry->weightFields[size_t(_FieldOf(step))].form !=
                     fb::WeightFieldForm::Revision);
            if (step.isHead != kindHead)
                return _Bad(_StepName(i) +
                            ": head category differs from its body kind");
            for (const auto &range : step.writes) {
                if (!producerDomain(range.domain()))
                    continue;
                if (!step.isHead)
                    return _Bad(_StepName(i) + ": region writes a head domain");
                auto *table =
                    range.domain() == fb::SlotDomain::PropertyResult ? &writers
                    : range.domain() == fb::SlotDomain::Rest         ? &rest
                                                                     : &ladder;
                if (range.end() > table->size())
                    return _Bad(_StepName(i) + ": head write out of range");
                if (step.kind != fb::StepKind::OpNode ||
                    (range.domain() == fb::SlotDomain::PropertyResult &&
                     !property) ||
                    (range.domain() == fb::SlotDomain::Rest && restGroup < 0) ||
                    (range.domain() == fb::SlotDomain::Ladder &&
                     ladderGroup < 0))
                    return _Bad(_StepName(i) +
                                ": wrong head domain writer kind");
                for (uint32_t v = range.begin(); v < range.end(); ++v) {
                    if ((*table)[v] >= 0)
                        return _Bad(_StepName(i) +
                                    ": duplicate head domain writer");
                    (*table)[v] = int64_t(i);
                }
            }
            if (property) {
                const auto &chain = _f.propertyChains[propertyChain];
                std::set<uint32_t> expected{chain.versionBase +
                                            uint32_t(propertyPart)};
                if (propertyPart == 1)
                    expected.insert(chain.versionBase);
                for (const auto &record : _f.phasedConsumers)
                    if (record.chain == uint32_t(propertyChain) &&
                        (record.applied == uint32_t(propertyPart) ||
                         (propertyPart == 1 && record.applied == 0)))
                        expected.insert(record.version);
                std::set<uint32_t> actual;
                for (const auto &range : step.writes) {
                    if (range.domain() != fb::SlotDomain::PropertyResult)
                        return _Bad(_StepName(i) +
                                    ": property part writes a foreign domain");
                    for (uint32_t v = range.begin(); v < range.end(); ++v)
                        actual.insert(v);
                }
                if (actual != expected)
                    return _Bad(_StepName(i) +
                                ": property version/record ownership differs");
                if (propertyPart > 1 &&
                    !_Declares(i, fb::SlotDomain::PropertyResult,
                               chain.versionBase + uint32_t(propertyPart) - 1))
                    return _Bad(_StepName(i) +
                                ": part does not declare predecessor version");
            } else if (restGroup >= 0 || ladderGroup >= 0) {
                const int64_t object = restGroup >= 0 ? restGroup : ladderGroup;
                if (!_Has(_f.pose->composeGroups, object))
                    return _Bad(_StepName(i) + ": invalid compose group");
                const auto &group = _f.pose->composeGroups[size_t(object)];
                const auto domain = restGroup >= 0 ? fb::SlotDomain::Rest
                                                   : fb::SlotDomain::Ladder;
                if (step.part != -1 || step.writes.size() != 1 ||
                    step.writes[0].domain() != domain ||
                    step.writes[0].begin() != uint32_t(group.begin) ||
                    step.writes[0].end() != uint32_t(group.end))
                    return _Bad(_StepName(i) +
                                ": compose output is not its group range");
            }
            for (const auto slot : step.headInputSlots)
                if (slot >= _f.inputs.size())
                    return _Bad(_StepName(i) + ": memo slot out of range");
            if (!std::is_sorted(step.headInputSlots.begin(),
                                step.headInputSlots.end()) ||
                std::adjacent_find(step.headInputSlots.begin(),
                                   step.headInputSlots.end()) !=
                    step.headInputSlots.end())
                return _Bad(_StepName(i) +
                            ": memo slots are not sorted unique");
            if (property) {
                const auto &chain = _f.propertyChains[propertyChain];
                std::set<uint32_t> expectedSlots;
                bool volatileBody = false;
                if (propertyPart == 1)
                    expectedSlots.insert(chain.target);
                {
                    const auto &revision = chain.revisions[propertyPart - 1];
                    volatileBody = false;

                    for (const auto *input :
                         {revision.enabled.get(), revision.defaultWeight.get(),
                          revision.value.get(), revision.min.get(),
                          revision.max.get()}) {
                        if (!input)
                            continue;
                        for (const auto *list : {&input->propertyCandidates,
                                                 &input->doubleCandidates})
                            for (const auto &candidate : *list) {
                                if (!(_f.inputs[candidate.slot].type() >=
                                      InputTag::IntArray))
                                    expectedSlots.insert(candidate.slot);
                                // An element of a sampled array keys on it.
                                if (candidate.crossDomain >= 0 &&
                                    size_t(candidate.crossDomain) <
                                        _f.crossDomainReads.size()) {
                                    const auto &cross =
                                        _f.crossDomainReads[size_t(
                                            candidate.crossDomain)];
                                    if (cross.kind == fb::CrossDomainReadKind::
                                                          PointElement &&
                                        cross.rawSlot >= 0)
                                        expectedSlots.insert(
                                            uint32_t(cross.rawSlot));
                                }
                            }
                    }
                    // A path also memoizes its curve's points.
                    if (revision.op == fb::PropertyOp::Path &&
                        revision.pathPoints >= 0)
                        expectedSlots.insert(uint32_t(revision.pathPoints));
                }
                if (std::set<uint32_t>(step.headInputSlots.begin(),
                                       step.headInputSlots.end()) !=
                        expectedSlots ||
                    !step.headInputReads.empty())
                    return _Bad(_StepName(i) + ": property memo does not cover "
                                               "exactly its body inputs");
                if (step.headAlwaysRuns != volatileBody)
                    return _Bad(_StepName(i) + ": volatile property memo flag "
                                               "differs from its envelope");
            } else if (step.headAlwaysRuns)
                return _Bad(_StepName(i) + ": non-property head is volatile");
            if (property) {
                if (step.headVaryingLeaves)
                    return _Bad(_StepName(i) +
                                ": raw head carries binding-varying flag");
            }
            if (const int64_t restGroup = _RestGroupOf(step),
                ladderGroup = _LadderGroupOf(step);
                restGroup >= 0 || ladderGroup >= 0) {
                const bool restBody = restGroup >= 0;
                const auto &group = _f.pose->composeGroups[size_t(
                    restBody ? restGroup : ladderGroup)];
                std::vector<const RigExecWireInput *> expected;
                for (int slot = group.begin; slot < group.end; ++slot) {
                    if (_f.slotMeta->slotKind[size_t(slot)] !=
                        fb::SlotKind::FirstFramePose)
                        continue;
                    const auto &ladderBody = _f.pose->ladders[size_t(slot)];
                    if (restBody) {
                        for (const auto &read : ladderBody.restAvars)
                            expected.push_back(&read);
                        expected.push_back(ladderBody.restSpace.get());
                    } else {
                        expected.push_back(ladderBody.posedSpace.get());
                        expected.push_back(ladderBody.defaultSpace.get());
                        expected.push_back(ladderBody.parentSpace.get());
                        expected.push_back(ladderBody.parentDefaultSpace.get());
                        expected.push_back(ladderBody.avarDefaultSpace.get());
                        expected.push_back(ladderBody.posedDefaultSpace.get());
                        expected.push_back(ladderBody.rotationSign.get());
                        for (const auto &read : ladderBody.defaultAvars)
                            expected.push_back(&read);
                        expected.push_back(ladderBody.rotationOrder.get());
                    }
                }
                const auto same = [](const auto &a, const auto &b) {
                    return a.tag == b.tag && a.mode == b.mode &&
                           a.flags == b.flags && a.constant == b.constant &&
                           a.selected == b.selected &&
                           a.overrideIndex == b.overrideIndex &&
                           a.walk == b.walk &&
                           a.propertyCandidates == b.propertyCandidates &&
                           a.doubleCandidates == b.doubleCandidates &&
                           a.rawFallbackSlot == b.rawFallbackSlot;
                };
                bool varying = false;
                if (!step.headInputSlots.empty() ||
                    step.headInputReads.size() != expected.size())
                    return _Bad(_StepName(i) + ": compose memo does not cover "
                                               "exactly its body bindings");
                for (size_t r = 0; r < expected.size(); ++r) {
                    if (!expected[r] ||
                        !same(*expected[r], step.headInputReads[r]))
                        return _Bad(_StepName(i) +
                                    ": compose memo binding order or value "
                                    "differs from its body");
                    varying =
                        varying || (expected[r]->flags &
                                    uint16_t(fb::InputReadFlags::Varying));
                }
                if (step.headVaryingLeaves != varying)
                    return _Bad(
                        _StepName(i) +
                        ": compose binding-varying flag differs from its body");
            }
            for (const auto &pair : step.shadowedReads)
                if (pair.first < 0 || size_t(pair.first) >= versions ||
                    pair.second < 0 ||
                    size_t(pair.second) >= _f.phasedConsumers.size() ||
                    !_Declares(i, fb::SlotDomain::PropertyResult,
                               uint32_t(pair.first)))
                    return _Bad(_StepName(i) +
                                ": invalid shadowed property read");
            const size_t registered = _overrideUses.size();
            const std::string name =
                step.headInputReads.empty() ? std::string() : _StepName(i);
            for (size_t r = 0; r < step.headInputReads.size(); ++r)
                if (!_Read(&step.headInputReads[r],
                           int(step.headInputReads[r].tag), _AnyMode, name,
                           "head_input_reads", long(r)))
                    return false;
            _overrideUses.resize(registered);
        }
        std::map<const RigExecWireInput *, size_t> owners;
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            for (const auto &read : step.headInputReads)
                owners.emplace(&read, i);
            size_t propertyChain = 0, propertyPart = 0;
            if (!_PropertyPart(step, &propertyChain, &propertyPart))
                continue;
            const auto &revision =
                _f.propertyChains[propertyChain].revisions[propertyPart - 1];
            for (const auto *read :
                 {revision.enabled.get(), revision.defaultWeight.get(),
                  revision.value.get(), revision.min.get(), revision.max.get()})
                owners.emplace(read, i);
        }
        for (const auto &[input, label] : _readUses) {
            if (input->mode == ReadMode::Raw)
                continue;
            const auto owner = owners.find(input);
            // Bound property reads use per-consumer typed phase authority;
            // producer chain discovery order does not constrain visibility.
            size_t ownerChain = 0;
            const int readerChain =
                owner != owners.end() && _PropertyPart(_f.steps[owner->second],
                                                       &ownerChain, nullptr)
                    ? int(ownerChain)
                    : -1;
            // Property revisions own entering phases and suppress later target overlays.
            // Ordinary readers retain conditional Final fallbacks after typed records.
            const auto scalar = _weightScalarContexts.find(input);
            const auto fieldKind = [&](uint32_t slot) {
                auto kind = fb::PropertyCandidateKind::SlotOnly;
                if (scalar == _weightScalarContexts.end())
                    return kind;
                // Weight-field overlays are per-consumer publication contexts, in
                // chain target/record order, distinct from ordinary bindings.
                for (int32_t c : *scalar->second) {
                    if (_f.propertyChains[size_t(c)].target == slot)
                        kind = fb::PropertyCandidateKind::ChainFinal;
                    for (const auto &record : _f.phasedConsumers)
                        if (record.chain == uint32_t(c) &&
                            record.consumer == slot)
                            kind = fb::PropertyCandidateKind::PhasedRecord;
                }
                return kind;
            };
            // Resolved weight-field/path reads consult the publication overlay at
            // every hop; their target Final remains a valid later fallback.
            using CandidateKind = fb::PropertyCandidateKind;
            std::map<uint32_t, CandidateKind> expectedProperty, expectedDouble;
            std::set<uint32_t> selected;
            const bool sourceOnly = _sampledLeafReads.count(input) != 0;
            const bool boundWalk = owner != owners.end() ||
                                   input->mode == ReadMode::Baked ||
                                   _boundWalkReads.count(input) != 0;
            const auto derive = [&](uint32_t slotId, InputTag readAs) {
                const auto &slot = _f.inputs[slotId];
                const bool ownEntering = boundWalk && readerChain >= 0 &&
                                         slot.chain() == readerChain &&
                                         input->mode == ReadMode::Pinned &&
                                         !input->walk.empty() &&
                                         input->walk.front() == slotId;
                const bool chain = slot.chain() >= 0 && !ownEntering &&
                                   (readerChain < 0 ||
                                    !selected.count(uint32_t(slot.chain())));
                const bool record =
                    slot.phased() >= 0 &&
                    (!boundWalk || input->mode != ReadMode::Pinned);
                const auto kind = scalar != _weightScalarContexts.end()
                                      ? fieldKind(slotId)
                                  : sourceOnly ? CandidateKind::SlotOnly
                                  : chain      ? CandidateKind::ChainFinal
                                  : record     ? CandidateKind::PhasedRecord
                                               : CandidateKind::SlotOnly;
                if (readerChain >= 0 && record &&
                    _ChainTargetTag(_f.phasedConsumers[size_t(slot.phased())]
                                        .consumerType) == readAs)
                    selected.insert(
                        _f.phasedConsumers[size_t(slot.phased())].chain);
                return kind;
            };
            size_t typedDoubleStart = input->walk.size();
            if (!input->doubleCandidates.empty()) {
                for (size_t k = 0; k < input->walk.size(); ++k)
                    if (_f.inputs[input->walk[k]].type() == InputTag::Double) {
                        typedDoubleStart = k;
                        break;
                    }
                if (typedDoubleStart == input->walk.size())
                    return _Bad(label + ": Double traversal has no Double hop");
            }
            // The Float prefix includes the first Double hop; the Double
            // suffix revisits it with its exact type and carries selected records.
            const size_t prefixEnd = typedDoubleStart < input->walk.size()
                                         ? typedDoubleStart + 1
                                         : input->walk.size();
            if (!input->propertyCandidates.empty() ||
                input->doubleCandidates.empty())
                for (size_t k = 0; k < prefixEnd; ++k)
                    expectedProperty.emplace(
                        input->walk[k], derive(input->walk[k], input->tag));
            for (size_t k = typedDoubleStart; k < input->walk.size(); ++k)
                expectedDouble.emplace(
                    input->walk[k], derive(input->walk[k], InputTag::Double));
            auto requiredDouble = expectedDouble;
            // DoubleTail starts a fresh cycle guard at its Double boundary.
            // A cycle can revisit the Float prefix after the required suffix.
            // Those optional hops retain exact typed phase and version checks.
            if (typedDoubleStart < input->walk.size())
                for (size_t k = 0; k < typedDoubleStart; ++k)
                    expectedDouble.emplace(
                        input->walk[k],
                        derive(input->walk[k], InputTag::Double));
            if (!sourceOnly)
                for (const auto &segment :
                     {std::make_pair(&expectedProperty,
                                     &input->propertyCandidates),
                      std::make_pair(&requiredDouble,
                                     &input->doubleCandidates)})
                    for (const auto &[slotId, expected] : *segment.first) {
                        if (expected == CandidateKind::SlotOnly)
                            continue;
                        bool found = false;
                        for (const auto &candidate : *segment.second)
                            found =
                                found || (candidate.slot == slotId &&
                                          candidate.kind == uint8_t(expected));
                        if (!found)
                            return _Bad((owner == owners.end()
                                             ? label
                                             : _StepName(owner->second)) +
                                        ": chain crossing lacks its property "
                                        "candidate at input slot " +
                                        std::to_string(slotId));
                    }
            size_t doubleStart = 0;
            if (!input->doubleCandidates.empty()) {
                if (input->walk.empty())
                    return _Bad(label + ": double segment has no walk");
                const uint32_t start =
                    input->propertyCandidates.empty()
                        ? input->walk.front()
                        : input->propertyCandidates.back().slot;
                const auto at =
                    std::find(input->walk.begin(), input->walk.end(), start);
                if (at == input->walk.end() ||
                    _f.inputs[start].type() != InputTag::Double ||
                    input->doubleCandidates.front().slot != start)
                    return _Bad(
                        label +
                        ": double segment does not start at its double hop");
                doubleStart = size_t(at - input->walk.begin());
                const size_t suffix = input->walk.size() - doubleStart;
                if (input->doubleCandidates.size() < suffix)
                    return _Bad(label +
                                ": double segment omits its walk suffix");
                for (size_t k = 0; k < suffix; ++k)
                    if (input->doubleCandidates[k].slot !=
                        input->walk[doubleStart + k])
                        return _Bad(
                            label +
                            ": double segment differs from its walk suffix");
            }
            for (const auto *list :
                 {&input->propertyCandidates, &input->doubleCandidates}) {
                size_t previous = 0;
                bool first = true;
                for (const auto &candidate : *list) {
                    const auto &expectedSegment =
                        list == &input->doubleCandidates ? expectedDouble
                                                         : expectedProperty;
                    const auto typed = expectedSegment.find(candidate.slot);
                    if (typed == expectedSegment.end())
                        return _Bad(
                            label +
                            ": candidate is outside its typed walk segment");
                    const auto expected = typed->second;
                    if (candidate.kind != uint8_t(expected))
                        return _Bad(
                            label +
                            ": candidate kind disagrees with its reader phase "
                            "at input slot " +
                            std::to_string(candidate.slot) + " (kind " +
                            std::to_string(candidate.kind) + ", expected " +
                            std::to_string(uint8_t(expected)) + ", version " +
                            std::to_string(candidate.version) +
                            ", cross-domain " +
                            std::to_string(candidate.crossDomain) + ")");
                    const bool raw = list == &input->doubleCandidates ||
                                     input->doubleCandidates.empty();
                    if (candidate.raw != raw)
                        return _Bad(
                            label +
                            ": candidate raw flag disagrees with its segment");
                    const auto at = std::find(
                        input->walk.begin(), input->walk.end(), candidate.slot);
                    if (at == input->walk.end())
                        return _Bad(label +
                                    ": candidate slot is not on its walk");
                    size_t position = size_t(at - input->walk.begin());
                    if (list == &input->doubleCandidates)
                        position =
                            (position + input->walk.size() - doubleStart) %
                            input->walk.size();
                    if (!first && position <= previous)
                        return _Bad(
                            label +
                            ": property candidates are out of walk order");
                    first = false;
                    previous = position;
                    if (candidate.version >= 0 && owner != owners.end() &&
                        !_Declares(owner->second,
                                   fb::SlotDomain::PropertyResult,
                                   uint32_t(candidate.version)))
                        return _Bad(
                            _StepName(owner->second) +
                            ": candidate version is not a declared read");
                }
            }
            if (input->rawFallbackSlot >= 0 &&
                (input->walk.empty() ||
                 input->rawFallbackSlot != int32_t(input->walk.front())))
                return _Bad(label + ": own raw fallback is not its head slot");
        }
        for (size_t v = 0; v < writers.size(); ++v)
            if (writers[v] < 0 &&
                !_ExcludedValue(fb::SlotDomain::PropertyResult, uint32_t(v)))
                return _Bad("PropertyRevision version " + _N(v) +
                            ": no writer");
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const auto &step = _f.steps[i];
            for (const auto &range : step.reads) {
                if (!producerDomain(range.domain()))
                    continue;
                const auto *table =
                    range.domain() == fb::SlotDomain::PropertyResult ? &writers
                    : range.domain() == fb::SlotDomain::Rest         ? &rest
                                                                     : &ladder;
                if (range.end() > table->size())
                    return _Bad(_StepName(i) + ": head read out of range");
                for (uint32_t v = range.begin(); v < range.end(); ++v)
                    if (((*table)[v] < 0 &&
                         !_ExcludedValue(range.domain(), v)) ||
                        ((*table)[v] >= 0 && size_t((*table)[v]) >= i))
                        return _Bad(_StepName(i) +
                                    ": head read has no earlier producer");
            }
            const auto require = [&](fb::SlotDomain domain, int slot) {
                if (slot < 0 || size_t(slot) >= slots)
                    return true;
                if ((domain == fb::SlotDomain::Rest ||
                     domain == fb::SlotDomain::Ladder) &&
                    _f.slotMeta->slotKind[size_t(slot)] !=
                        fb::SlotKind::FirstFramePose)
                    return true;
                return _BodyRead(i, domain, uint32_t(slot)) ||
                       _Bad(
                           _StepName(i) + ": missing " +
                           rigExecStepGraphDetail::DomainName(uint8_t(domain)) +
                           "[" + _N(size_t(slot)) + "] read");
            };
            if (const int64_t restGroup = _RestGroupOf(step),
                ladderGroup = _LadderGroupOf(step);
                restGroup >= 0 || ladderGroup >= 0) {
                const auto &group = _f.pose->composeGroups[size_t(
                    restGroup >= 0 ? restGroup : ladderGroup)];
                const bool ladderBody = ladderGroup >= 0;
                for (int slot = group.begin; slot < group.end; ++slot) {
                    if (ladderBody && !require(fb::SlotDomain::Rest, slot))
                        return false;
                    if (_f.slotMeta->slotKind[size_t(slot)] !=
                        fb::SlotKind::FirstFramePose)
                        continue;
                    const int parent = _f.slotMeta->parent[size_t(slot)];
                    if (parent >= 0 &&
                        (parent < group.begin || parent >= group.end)) {
                        if (!require(fb::SlotDomain::Rest, parent) ||
                            (ladderBody &&
                             !require(fb::SlotDomain::Ladder, parent)))
                            return false;
                    }
                }
            }
            if (step.kind == fb::StepKind::OpNode && _f.opGraph &&
                _Has(_f.opGraph->nodes, step.object) &&
                _f.opGraph->nodes[size_t(step.object)])
                for (const auto &input :
                     _f.opGraph->nodes[size_t(step.object)]->inputs)
                    if (input && input->host == 4 &&
                        _Has(_f.opGraph->lookups, input->object) &&
                        _f.opGraph->lookups[size_t(input->object)] &&
                        _f.opGraph->lookups[size_t(input->object)]->source ==
                            12 &&
                        !require(fb::SlotDomain::Rest,
                                 int(_f.opGraph->lookups[size_t(input->object)]
                                         ->object)))
                        return false;
            if (const int64_t si = _SolverOf(step);
                si >= 0 && _Has(_f.pose->solvers, si))
                for (const auto slot : _f.pose->solvers[size_t(si)].restSlots)
                    if (!require(fb::SlotDomain::Rest, slot))
                        return false;
            if (const int64_t composeGroup = _ComposeGroupOf(step);
                composeGroup >= 0 &&
                _Has(_f.pose->composeGroups, composeGroup)) {
                const auto &group =
                    _f.pose->composeGroups[size_t(composeGroup)];
                for (int slot = group.begin; slot < group.end; ++slot)
                    if (!require(fb::SlotDomain::Ladder, slot))
                        return false;
                for (const int slot : group.parentSlots)
                    if (!require(fb::SlotDomain::Ladder, slot))
                        return false;
                for (const auto &sw : _f.pose->spaceSwitches) {
                    if (sw.slot < group.begin || sw.slot >= group.end)
                        continue;
                    for (const int slot : sw.sourceSlots)
                        if (!require(fb::SlotDomain::Ladder, slot))
                            return false;
                    if (!require(fb::SlotDomain::Ladder, sw.spaceSlot) ||
                        !require(fb::SlotDomain::Ladder,
                                 _f.slotMeta->parent[size_t(sw.slot)]))
                        return false;
                    for (const auto *read :
                         {sw.parentRead.get(), sw.spaceRead.get()})
                        if (read)
                            for (const auto slot : read->recompose)
                                if (!require(fb::SlotDomain::Ladder, slot))
                                    return false;
                    for (const auto &read : sw.sourceReads)
                        for (const auto slot : read.recompose)
                            if (!require(fb::SlotDomain::Ladder, slot))
                                return false;
                }
            }
            if (const int64_t ip = _InterpolatorOf(step);
                ip >= 0 && _Has(_f.pose->poseInterpolators, ip)) {
                const auto &interp = _f.pose->poseInterpolators[size_t(ip)];
                if (interp.valueInputs.empty() &&
                    (!require(fb::SlotDomain::Rest, interp.driverSlot) ||
                     !require(fb::SlotDomain::Rest, interp.parentSlot)))
                    return false;
                for (size_t e = 0; e < interp.extraDriverSlots.size() &&
                                   e < interp.extraParentSlots.size();
                     ++e) {
                    if (!require(fb::SlotDomain::Rest,
                                 interp.extraDriverSlots[e]) ||
                        !require(fb::SlotDomain::Rest,
                                 interp.extraParentSlots[e]))
                        return false;
                }
            }
            if (const int64_t cw = _ConstraintOf(step, true);
                cw >= 0 && _Has(_f.pose->walkSteps, cw)) {
                const auto &walk = _f.pose->walkSteps[size_t(cw)];
                if (walk.solverBatch || !_Has(_f.pose->constraints, walk.index))
                    continue;
                const auto &constraint =
                    _f.pose->constraints[size_t(walk.index)];
                if (!constraint.useAnimatedTs)
                    for (const int slot : constraint.targetSlots)
                        if (!require(fb::SlotDomain::Rest, slot))
                            return false;
                if (RigExecFormatPathText(_f, constraint.type) ==
                    SchemaTypeName::RigExecMatrixMover)
                    for (const int slot : constraint.sources)
                        if (!require(fb::SlotDomain::Rest, slot))
                            return false;
                if (constraint.ikFkMatch) {
                    for (size_t k = 0; k < constraint.sources.size(); ++k)
                        if ((k < 3 || k >= 5) &&
                            !require(fb::SlotDomain::Rest,
                                     constraint.sources[k]))
                            return false;
                    if (!require(fb::SlotDomain::Rest, constraint.spaceSlot))
                        return false;
                }
                if (!require(fb::SlotDomain::Ladder, constraint.spaceSlot))
                    return false;
            }
        }
        return true;
    }

    /// A step's read or write range as the step graph checks it.
    static RigExecStepGraphRange _GraphRange(const fb::SlotRange &range)
    {
        return RigExecStepGraphRange{uint8_t(range.domain()), range.begin(),
                                     range.end()};
    }

    bool _Cones()
    {
        const fb::RigExecWireCones &c = *_f.cones;
        const std::string row = "cones";
        if (!_ClusterSet(c.poseClusters.get(), "cones.pose_clusters")) {
            return false;
        }
        // Ordinary producer metadata names a real cluster. An explicitly
        // excluded Avars producer has no active cluster in the common graph.
        if (!_Size(c.avarCluster.size(), _slots, row, "avar_cluster") ||
            !_Indices(c.avarCluster, _clusters, true, row, "avar_cluster") ||
            !_Size(c.chainBaseClusters.size(), _chains, row,
                   "chain_base_clusters") ||
            !_Size(c.revisionClusters.size(), _revisions, row,
                   "revision_clusters") ||
            !_Size(c.revisionStaticCluster.size(), _revisions, row,
                   "revision_static_cluster") ||
            !_Indices(c.revisionStaticCluster, _clusters, true, row,
                      "revision_static_cluster") ||
            !_Indices(c.varyingSteps, _steps, false, row, "varying_steps") ||
            !_Indices(c.overrideSteps, _steps, false, row, "override_steps")) {
            return false;
        }
        for (size_t slot = 0; slot < c.avarCluster.size(); ++slot)
            if (c.avarCluster[slot] < 0 &&
                !_ExcludedValue(fb::SlotDomain::Avars, uint32_t(slot)))
                return _Bad("cones.avar_cluster[" + _N(slot) +
                            "]: missing active Avars producer without an "
                            "excluded value");
        // A revision a cycle set aside has no step, so no static cluster.
        for (size_t r = 0; r < c.revisionStaticCluster.size(); ++r)
            if (c.revisionStaticCluster[r] < 0 &&
                !c.revisionClusters[r].v.empty())
                return _Bad("cones.revision_static_cluster[" + _N(r) +
                            "]: missing for a revision that has steps");
        for (const auto *lists : {&c.chainBaseClusters, &c.revisionClusters}) {
            for (size_t k = 0; k < lists->size(); ++k) {
                if (!_Indices((*lists)[k].v, _clusters, false,
                              row +
                                  (lists == &c.chainBaseClusters
                                       ? ".chain_base_clusters["
                                       : ".revision_clusters[") +
                                  _N(k) + "]",
                              "v")) {
                    return false;
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------- pose domain

    bool _Pose()
    {
        const fb::RigExecWireDomainPose &p = *_f.pose;
        if (!_Size(p.ladders.size(), _slots, "pose", "ladders") ||
            !_Bools(p.restChainVaries, "pose", "rest_chain_varies") ||
            !_Indices(p.ladderOverrides, _overrideCount, false, "pose",
                      "ladder_overrides") ||
            !_PathIds(p.poseWeightPaths, _AnyPath, "pose",
                      "pose_weight_paths") ||
            !_Indices(p.guideSolvers, p.solvers.size(), false, "pose",
                      "guide_solvers")) {
            return false;
        }
        for (size_t i = 0; i < p.ladders.size(); ++i) {
            if (!_Ladder(p.ladders[i], "pose.ladders[" + _N(i) + "]")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.poseInterpolators.size(); ++i) {
            if (!_Interpolator(p.poseInterpolators[i],
                               "pose.pose_interpolators[" + _N(i) + "]")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.solvers.size(); ++i) {
            if (!_Solver(p.solvers[i], "pose.solvers[" + _N(i) + "]")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.constraints.size(); ++i) {
            if (!_Constraint(p.constraints[i],
                             "pose.constraints[" + _N(i) + "]")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.constraintArrays.size(); ++i) {
            if (!_ConstraintArrays(p.constraintArrays[i],
                                   "pose.constraint_arrays[" + _N(i) + "]")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.nativeSources.size(); ++i) {
            const fb::RigExecWireNativeSource &source = p.nativeSources[i];
            const std::string row = "pose.native_sources[" + _N(i) + "]";
            if (!_PathId(source.path, _AnyPath, row, "path") ||
                !_Indices(source.ancestorSlots, _slots, false, row,
                          "ancestor_slots")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.walkSteps.size(); ++i) {
            const fb::RigExecWireWalkStep &walk = p.walkSteps[i];
            const std::string row = "pose.walk_steps[" + _N(i) + "]";
            if (!_Indices(walk.batchSolvers, p.solvers.size(), false, row,
                          "batch_solvers")) {
                return false;
            }
        }
        for (size_t i = 0; i < p.composeGroups.size(); ++i) {
            const fb::RigExecWireComposeGroup &group = p.composeGroups[i];
            const std::string row = "pose.compose_groups[" + _N(i) + "]";
            if (group.begin < 0 || group.begin > group.end ||
                size_t(group.end) > _slots) {
                return _Bad(row + ": slot range out of range");
            }
            if (!_Indices(group.parentSlots, _slots, true, row,
                          "parent_slots")) {
                return false;
            }
        }
        if (!_Commits(p)) {
            return false;
        }
        if (!_Size(p.jointBindingSolvers.size(), p.jointBindingJoints.size(),
                   "pose", "joint_binding_solvers") ||
            !_Size(p.jointBindingElements.size(), p.jointBindingJoints.size(),
                   "pose", "joint_binding_elements") ||
            !_PathIds(p.jointBindingJoints, _AnyPath, "pose",
                      "joint_binding_joints")) {
            return false;
        }
        for (size_t k = 0; k < p.jointBindingSolvers.size(); ++k) {
            const std::string row = "pose.joint_binding_solvers[" + _N(k) + "]";
            if (!_Size(p.jointBindingElements[k].v.size(),
                       p.jointBindingSolvers[k].v.size(), row, "elements") ||
                !_PathIds(p.jointBindingSolvers[k].v, _AnyPath, row, "v")) {
                return false;
            }
        }
        if (p.hasPropertyChains != !_f.propertyChains.empty()) {
            return _Bad("pose.has_property_chains disagrees with "
                        "property_chains");
        }
        std::set<int> clavicleTargets;
        for (size_t i = 0; i < p.autoClavicles.size(); ++i) {
            const auto &ac = p.autoClavicles[i];
            const auto row = "pose.auto_clavicles[" + _N(i) + "]";
            if (!_Index(ac.slot, _slots, false, row, "slot") ||
                !clavicleTargets.insert(ac.slot).second ||
                !_Size(ac.basis.size(), 9, row, "basis") ||
                !_Size(ac.frames.size(), 13, row, "frames") ||
                !_Size(ac.scalarIndices.size(), 11, row, "scalar_indices") ||
                ac.kernel < 0 || ac.kernel > 1)
                return _Bad(row + ": malformed clavicle record");
            const auto count = ac.widths.size();
            if (ac.swings.size() / 4 != count || ac.swings.size() % 4 ||
                ac.gains.size() != count ||
                (count && (ac.weights.size() / count != count ||
                           ac.weights.size() % count)) ||
                (!count && !ac.weights.empty()))
                return _Bad(row + ": invalid swing dimensions");
            for (size_t k = 0; k < 13; ++k) {
                const auto &read = ac.frames[k];
                const bool optional =
                    k == 8 || k == 9 || (k >= 10 && !ac.hasLimb);
                if (!_Index(read.slot, _slots, optional, row, "frame.slot") ||
                    read.computation > 2 ||
                    !_Indices(read.recompose, _slots, false, row,
                              "frame.recompose"))
                    return _Bad(row + ": invalid frame read");
                int parent = ac.slot;
                for (int child : read.recompose) {
                    if (_f.slotMeta->parent[size_t(child)] != parent)
                        return _Bad(row + ": invalid entering subtree");
                    parent = child;
                }
                if (!read.recompose.empty() && parent != read.slot)
                    return _Bad(row +
                                ": entering subtree ends at wrong provider");
            }
            if (ac.frames[0].slot != ac.slot)
                return _Bad(row + ": target frame mismatch");
            if (!_Indices(ac.scalarIndices, ac.scalars.size(), true, row,
                          "scalar_indices"))
                return false;
            for (const auto &input : ac.scalars) {
                if (input.tag != InputTag::Float &&
                    input.tag != InputTag::Double)
                    return _Bad(row + ": scalar type must be float or double");
                if (!_Read(&input, int(input.tag), _Baked, row, "scalars"))
                    return false;
            }
        }
        // Slot -> the switch storing it. The runtime looks a switch up by
        // its slot, so a slot is switched at most once.
        std::vector<int32_t> switchOf(_slots, -1);
        for (size_t i = 0; i < p.spaceSwitches.size(); ++i) {
            const fb::RigExecWireSpaceSwitch &sw = p.spaceSwitches[i];
            const std::string row = "pose.space_switches[" + _N(i) + "]";
            if (!_Index(sw.slot, _slots, false, row, "slot")) {
                return false;
            }
            if (switchOf[size_t(sw.slot)] != -1) {
                return _Bad(row + ".slot: slot " + _N(size_t(sw.slot)) +
                            " is already switched by "
                            "pose.space_switches[" +
                            _N(size_t(switchOf[size_t(sw.slot)])) + "]");
            }
            switchOf[size_t(sw.slot)] = int32_t(i);
        }
        for (size_t i = 0; i < p.spaceSwitches.size(); ++i) {
            const fb::RigExecWireSpaceSwitch &sw = p.spaceSwitches[i];
            const std::string row = "pose.space_switches[" + _N(i) + "]";
            if (!_Indices(sw.sourceSlots, _slots, true, row, "source_slots") ||
                !_Index(sw.spaceSlot, _slots, true, row, "space_slot") ||
                !_ReadPtr(
                    sw.active,
                    int(sw.tokenIndex ? InputTag::Token : InputTag::Double),
                    _Baked, row, "active")) {
                return false;
            }
            if (!sw.filters.empty() &&
                !_Size(sw.filters.size(), sw.sourceSlots.size(), row,
                       "filters")) {
                return false;
            }
            for (size_t k = 0; k < sw.filters.size(); ++k) {
                if (sw.filters[k] > uint8_t(fb::RotationFilter::MAX)) {
                    return _Bad(_At(row, "filters", long(k)) +
                                ": out of range");
                }
            }
            if (!_FrameVersion(sw.parentRead.get(), row + ".parent_read") ||
                !_FrameVersion(sw.spaceRead.get(), row + ".space_read") ||
                (sw.spaceSlot == -1 &&
                 !_UnreadVersion(*sw.spaceRead, row + ".space_read")) ||
                !_Size(sw.sourceReads.size(), sw.sourceSlots.size(), row,
                       "source_reads") ||
                !_ResolvedAnchor(*sw.parentRead, switchOf, i,
                                 row + ".parent_read") ||
                !_ResolvedAnchor(*sw.spaceRead, switchOf, i,
                                 row + ".space_read")) {
                return false;
            }
            for (size_t k = 0; k < sw.sourceReads.size(); ++k) {
                const std::string at = _At(row, "source_reads", long(k));
                if (!_FrameVersion(&sw.sourceReads[k], at) ||
                    (sw.sourceSlots[k] == -1 &&
                     !_UnreadVersion(sw.sourceReads[k], at)) ||
                    !_ResolvedAnchor(sw.sourceReads[k], switchOf, i, at)) {
                    return false;
                }
            }
        }
        std::vector<uint8_t> avarSeen(_slots * 11, 0);
        for (size_t i = 0; i < p.avarBindings.size(); ++i) {
            const fb::RigExecWireAvarBinding &binding = p.avarBindings[i];
            const std::string row = "pose.avar_bindings[" + _N(i) + "]";
            if (!_Index(binding.flat, _slots * 11, false, row, "flat") ||
                !_ReadPtr(binding.read, int(InputTag::Double), _Baked, row,
                          "read")) {
                return false;
            }
            if (avarSeen[binding.flat] ||
                _f.slotMeta->slotKind[binding.flat / 11] !=
                    fb::SlotKind::FirstFramePose) {
                return _Bad(row + ": a second binding of the avar, or an "
                                  "avar of a slot without avars");
            }
            avarSeen[binding.flat] = 1;
        }
        return true;
    }

    bool _Ladder(const fb::RigExecWireLadder &ladder, const std::string &row)
    {
        const int matrix = int(InputTag::Matrix4d);
        if (!ladder.spaceValues.empty() && ladder.spaceValues.size() != 7)
            return _Bad(row + ": space_values must be empty or contain the "
                              "seven declared space channels");
        for (int32_t value : ladder.spaceValues)
            if (value < -1 ||
                (value >= 0 &&
                 (!_f.providerProgram ||
                  size_t(value) >= _f.providerProgram->valueKeys.size())))
                return _Bad(
                    row +
                    ": space_values references an unknown provider value");
        if (!_ReadPtr(ladder.restSpace, matrix, _Baked, row, "rest_space") ||
            !_ReadPtr(ladder.defaultSpace, matrix, _Baked, row,
                      "default_space") ||
            !_ReadPtr(ladder.posedSpace, matrix, _Baked, row, "posed_space") ||
            !_ReadPtr(ladder.parentSpace, matrix, _Baked, row,
                      "parent_space") ||
            !_ReadPtr(ladder.parentDefaultSpace, matrix, _Baked, row,
                      "parent_default_space") ||
            !_ReadPtr(ladder.avarDefaultSpace, matrix, _Baked, row,
                      "avar_default_space") ||
            !_ReadPtr(ladder.posedDefaultSpace, matrix, _Baked, row,
                      "posed_default_space") ||
            !_ReadPtr(ladder.rotationSign, int(InputTag::Vec3d), _Baked, row,
                      "rotation_sign") ||
            !_ReadPtr(ladder.rotationOrder, int(InputTag::Token), _Baked, row,
                      "rotation_order") ||
            !_Size(ladder.restAvars.size(), 6, row, "rest_avars") ||
            !_Size(ladder.defaultAvars.size(), 6, row, "default_avars")) {
            return false;
        }
        for (size_t k = 0; k < 6; ++k) {
            if (!_Read(&ladder.restAvars[k], int(InputTag::Double), _Baked, row,
                       "rest_avars", long(k)) ||
                !_Read(&ladder.defaultAvars[k], int(InputTag::Double), _Baked,
                       row, "default_avars", long(k))) {
                return false;
            }
        }
        return true;
    }

    bool _Interpolator(const fb::RigExecWirePoseInterpolator &interp,
                       const std::string &row)
    {
        if (!_PathId(interp.path, _AnyPath, row, "path") ||
            !_Index(interp.driverSlot, _slots, true, row, "driver_slot") ||
            !_Index(interp.parentSlot, _slots, true, row, "parent_slot") ||
            !_ReadPtr(interp.enabled, int(InputTag::Bool), _Baked, row,
                      "enabled")) {
            return false;
        }
        const bool method = interp.solve == 1, network = interp.solve == 2,
                   maps = interp.solve == 3;
        if (interp.solve > 3)
            return _Bad(row + ": solve out of range");
        // An ML mover reads frames and any number of dials together.
        if (!network && !maps &&
            (interp.valueInputs.size() > 3 ||
             (!interp.valueInputs.empty() && interp.driverSlot >= 0))) {
            return _Bad(row + ": value_inputs hold at most three dials of "
                              "a numeric driver");
        }
        if (network != bool(interp.mask) || (maps && interp.driverSlot >= 0)) {
            return _Bad(row + ": an ML network needs its mask and animated "
                              "maps read no frame");
        }
        if (interp.mask &&
            !_ReadPtr(interp.mask, int(InputTag::Float), _Baked, row, "mask")) {
            return false;
        }
        // A dial is read in its own precision: a float property as a float.
        for (size_t k = 0; k < interp.valueInputs.size(); ++k) {
            const int tag = interp.valueInputs[k].tag == InputTag::Float
                                ? int(InputTag::Float)
                                : int(InputTag::Double);
            if (!_Read(&interp.valueInputs[k], tag, _Baked, row, "value_inputs",
                       long(k))) {
                return false;
            }
        }
        if (interp.extraDriverSlots.size() != interp.extraParentSlots.size() ||
            (!method && !network && !interp.extraDriverSlots.empty())) {
            return _Bad(row + ": extra driver and parent slots must be "
                              "parallel and belong to a RigLogic solve");
        }
        for (size_t k = 0; k < interp.extraDriverSlots.size(); ++k) {
            if (interp.extraDriverSlots[k] < 0 ||
                !_Index(interp.extraDriverSlots[k], _slots, false, row,
                        "extra_driver_slots") ||
                !_Index(interp.extraParentSlots[k], _slots, true, row,
                        "extra_parent_slots")) {
                return _Bad(_At(row, "extra_driver_slots", long(k)) +
                            ": out of range");
            }
        }
        const auto inRange = [&](int slot) {
            return slot >= interp.weightBegin && slot < interp.weightEnd;
        };
        if (interp.weightBegin < 0 || interp.weightBegin > interp.weightEnd ||
            size_t(interp.weightEnd) > _f.pose->poseWeightPaths.size() ||
            !std::all_of(interp.poseSlots.begin(), interp.poseSlots.end(),
                         inRange) ||
            !std::all_of(interp.disabledSlots.begin(),
                         interp.disabledSlots.end(), inRange)) {
            return _Bad(row + ": pose and disabled slots must lie in its "
                              "weight range");
        }
        if (interp.primvarSlots.size() != interp.primvarSources.size() ||
            (!maps && !interp.primvarSlots.empty())) {
            return _Bad(row + ": primvar slots and sources must be parallel "
                              "and belong to animated maps");
        }
        for (size_t k = 0; k < interp.primvarSlots.size(); ++k) {
            if (interp.primvarSlots[k] < interp.weightBegin ||
                interp.primvarSlots[k] >= interp.weightEnd ||
                interp.primvarSources[k] < 0 ||
                size_t(interp.primvarSources[k]) >= interp.poseSlots.size()) {
                return _Bad(_At(row, "primvar_slots", long(k)) +
                            ": out of range");
            }
        }
        return true;
    }

    /// A RigExecSkeleton2d's table: one entry per bone in solve order, a
    /// permutation of the joints, every parent and bone space solved before
    /// its child, kRigExecBone2dChannelCount channel reads per bone, the
    /// tip, space, candidate and control arrays
    /// (rigExecMath/skeleton2dKernel.h) and one active-index read per space
    /// switch. The row's controls are the outside parent spaces.
    bool _Skeleton2d(const fb::RigExecWireSolver &s, const std::string &row)
    {
        const fb::RigExecWireSkeleton2d &k = *s.skeleton2d;
        const size_t perBone = kRigExecBone2dChannelCount;
        const size_t n = k.solveOrder.size();
        const size_t outside = s.controls.size();
        bool ok = k.parent.size() == n && k.flags.size() == n &&
                  k.limits.size() == 2 * n && k.scaling.size() == n &&
                  k.squashFactor.size() == n && k.maxStretch.size() == n &&
                  k.tipBone.size() == n && k.tip.size() == 2 * n &&
                  k.channels.size() == n * perBone &&
                  s.jointRests.size() == n && s.controlReads.size() == outside;
        ok = ok && k.spaceBegin.size() == n && k.spaceCount.size() == n &&
             k.spaceSelector.size() == n && k.targetBegin.size() == n &&
             k.targetCount.size() == n && k.angleController.size() == n &&
             k.posController.size() == n && k.scaleController.size() == n &&
             k.controlFactors.size() == 4 * n;
        std::vector<char> seen(ok ? n : 0, 0);
        for (size_t e = 0; ok && e < n; ++e) {
            ok = k.solveOrder[e] < n && !seen[k.solveOrder[e]] &&
                 k.parent[e] >= -1 && k.parent[e] < int32_t(e) &&
                 k.scaling[e] <= uint8_t(RigExecBone2dScaling::Uniform) &&
                 std::isfinite(k.limits[2 * e]) &&
                 std::isfinite(k.limits[2 * e + 1]) &&
                 std::isfinite(k.squashFactor[e]) &&
                 std::isfinite(k.maxStretch[e]) && k.tipBone[e] >= -1 &&
                 k.tipBone[e] < int32_t(n) && std::isfinite(k.tip[2 * e]) &&
                 std::isfinite(k.tip[2 * e + 1]);
            if (ok) {
                ok = k.spaceBegin[e] <= k.spaceSources.size() &&
                     k.spaceCount[e] <=
                         k.spaceSources.size() - k.spaceBegin[e] &&
                     (k.spaceCount[e] == 0 ? k.spaceSelector[e] == -1
                                           : (k.spaceSelector[e] >= 0 &&
                                              size_t(k.spaceSelector[e]) <
                                                  k.selectorChannels.size())) &&
                     k.targetBegin[e] <= k.targetCandidates.size() &&
                     k.targetCount[e] <=
                         k.targetCandidates.size() - k.targetBegin[e] &&
                     k.angleController[e] >= -1 &&
                     k.angleController[e] < int32_t(n) &&
                     k.posController[e] >= -1 &&
                     k.posController[e] < int32_t(n) &&
                     k.scaleController[e] >= -1 &&
                     k.scaleController[e] < int32_t(n) &&
                     std::isfinite(k.controlFactors[4 * e]) &&
                     std::isfinite(k.controlFactors[4 * e + 1]) &&
                     std::isfinite(k.controlFactors[4 * e + 2]) &&
                     std::isfinite(k.controlFactors[4 * e + 3]);
            }
            if (ok)
                seen[k.solveOrder[e]] = 1;
        }
        for (size_t e = 0; ok && e < n; ++e) {
            for (uint32_t c = 0; ok && c < k.spaceCount[e]; ++c) {
                const int32_t space = k.spaceSources[k.spaceBegin[e] + c];
                ok = space < int32_t(e) &&
                     (space >= -1 ||
                      size_t(int64_t(-2) - int64_t(space)) < outside);
            }
        }
        for (size_t e = 0; ok && e < k.targetCandidates.size(); ++e) {
            ok = k.targetCandidates[e] >= 0 &&
                 k.targetCandidates[e] < int32_t(n);
        }
        if (!ok) {
            return _Bad(row + ".skeleton2d: malformed 2D skeleton");
        }
        for (size_t f = 0; f < k.channels.size(); ++f) {
            const size_t c = f % perBone;
            const int tag = RigExecBone2dChannelIsBool(c)
                                ? int(InputTag::Bool)
                                : int(InputTag::Double);
            if (!_Read(&k.channels[f], tag, _Baked, row, "skeleton2d.channels",
                       long(f))) {
                return false;
            }
        }
        for (size_t g = 0; g < k.selectorChannels.size(); ++g) {
            if (!_Read(&k.selectorChannels[g], int(InputTag::Double), _Baked,
                       row, "skeleton2d.selector_channels", long(g))) {
                return false;
            }
        }
        return true;
    }

    /// A solver's joint groups: member ranges in bounds, one selector read
    /// per group, members naming a 2D skeleton's bones or an FK chain's
    /// joints (joint_group_parents: one acyclic parent per joint).
    bool _JointGroups(const fb::RigExecWireSolver &s, const std::string &row)
    {
        if (s.jointGroups.empty() && s.jointGroupMembers.empty() &&
            s.jointGroupSelectors.empty() && s.jointGroupParents.empty()) {
            return true;
        }
        const size_t n = s.skeleton2d ? s.skeleton2d->solveOrder.size()
                                      : s.jointGroupParents.size();
        bool ok = s.jointGroupSelectors.size() == s.jointGroups.size() &&
                  (!s.skeleton2d || s.jointGroupParents.empty());
        for (size_t g = 0; ok && g < s.jointGroups.size(); ++g) {
            const fb::RigExecWireJointGroup &group = s.jointGroups[g];
            ok = group.memberBegin <= s.jointGroupMembers.size() &&
                 group.memberCount <=
                     s.jointGroupMembers.size() - group.memberBegin;
        }
        for (size_t e = 0; ok && e < s.jointGroupMembers.size(); ++e) {
            ok = s.jointGroupMembers[e] < n;
        }
        for (size_t j = 0; ok && j < s.jointGroupParents.size(); ++j) {
            int32_t a = s.jointGroupParents[j];
            for (size_t step = 0; ok && a >= 0; ++step) {
                ok = a < int32_t(n) && step < n;
                if (ok)
                    a = s.jointGroupParents[size_t(a)];
            }
            ok = ok && a == -1;
        }
        if (!ok) {
            return _Bad(row + ".joint_groups: malformed joint groups");
        }
        for (size_t g = 0; g < s.jointGroupSelectors.size(); ++g) {
            if (!_Read(&s.jointGroupSelectors[g], int(InputTag::Double), _Baked,
                       row, "joint_group_selectors", long(g))) {
                return false;
            }
        }
        return true;
    }

    bool _Solver(const fb::RigExecWireSolver &s, const std::string &row)
    {
        const int dbl = int(InputTag::Double);
        const int flt = int(InputTag::Float);
        if (!_PathId(s.path, _AnyPath, row, "path") ||
            !_PathId(s.type, _TokenOrZero, row, "type") ||
            !_Bools(s.restIsLive, row, "rest_is_live") ||
            !_Indices(s.restOverrides, _overrideCount, false, row,
                      "rest_overrides") ||
            !_Index(s.start, _slots, true, row, "start") ||
            !_Index(s.root, _slots, true, row, "root") ||
            !_Index(s.mid, _slots, true, row, "mid") ||
            !_Index(s.end, _slots, true, row, "end") ||
            !_Index(s.pole, _slots, true, row, "pole") ||
            !_Index(s.spaceSlot, _slots, true, row, "space_slot") ||
            !_Index(s.inA, _slots, true, row, "in_a") ||
            !_Index(s.inB, _slots, true, row, "in_b") ||
            !_Size(s.ikRests.size(), 3, row, "ik_rests") ||
            !_PathId(s.ribbonPointsPath, _AnyPath, row, "ribbon_points_path")) {
            return false;
        }
        if (s.scaleMode > uint8_t(fb::ScaleBlend::MAX)) {
            return _Bad(row + ": scale_mode out of range");
        }
        if (s.ribbonPointsRead < -1 ||
            (s.ribbonPointsRead >= 0 &&
             (size_t(s.ribbonPointsRead) >= _f.crossDomainReads.size() ||
              _f.crossDomainReads[size_t(s.ribbonPointsRead)].kind !=
                  fb::CrossDomainReadKind::Points ||
              _f.crossDomainReads[size_t(s.ribbonPointsRead)].source !=
                  s.ribbonPointsPath)))
            return _Bad(row + ": ribbon_points_read is not a Points read of "
                              "the driver curve");
        for (size_t k = 0; k < s.outputs.size(); ++k) {
            if (!_Index(s.outputs[k].first, _slots, false, row, "outputs",
                        long(k))) {
                return false;
            }
        }
        if (s.skeleton2d && !_Skeleton2d(s, row)) {
            return false;
        }
        if (!_JointGroups(s, row)) {
            return false;
        }
        return _ReadPtr(s.bend, dbl, _Baked, row, "bend") &&
               _ReadPtr(s.upperOffset, dbl, _Baked, row, "upper_offset") &&
               _ReadPtr(s.lowerOffset, dbl, _Baked, row, "lower_offset") &&
               _ReadPtr(s.stretch, flt, _Baked, row, "stretch") &&
               _ReadPtr(s.softness, flt, _Baked, row, "softness") &&
               (!s.pin || _ReadPtr(s.pin, flt, _Baked, row, "pin")) &&
               (!s.upperScale ||
                _ReadPtr(s.upperScale, dbl, _Baked, row, "upper_scale")) &&
               (!s.lowerScale ||
                _ReadPtr(s.lowerScale, dbl, _Baked, row, "lower_scale")) &&
               (!s.softDistance ||
                _ReadPtr(s.softDistance, flt, _Baked, row, "soft_distance")) &&
               (!s.limbTwist ||
                _ReadPtr(s.limbTwist, flt, _Baked, row, "limb_twist")) &&
               (!s.springBias ||
                _ReadPtr(s.springBias, flt, _Baked, row, "spring_bias")) &&
               (!s.springMaxReach || _ReadPtr(s.springMaxReach, flt, _Baked,
                                              row, "spring_max_reach")) &&
               _ReadPtr(s.ikSpace, int(InputTag::Matrix4d), _Baked, row,
                        "ik_space") &&
               _ReadPtr(s.blendWeight, flt, _Baked, row, "blend_weight") &&
               _ReadPtr(s.preserveVolume, dbl, _Baked, row,
                        "preserve_volume") &&
               _ReadPtr(s.midFollowWeight, dbl, _Baked, row,
                        "mid_follow_weight") &&
               _ReadPtr(s.roll, dbl, _Baked, row, "roll") &&
               _ReadPtr(s.twist, dbl, _Baked, row, "twist") &&
               _ReadPtr(s.minLengthRatio, dbl, _Baked, row,
                        "min_length_ratio") &&
               _ReadPtr(s.twistTurns, dbl, _Baked, row, "twist_turns") &&
               _ReadPtr(s.ribbonSampleCount, int(InputTag::Int), _Baked, row,
                        "ribbon_sample_count");
    }

    bool _Constraint(const fb::RigExecWireConstraint &c, const std::string &row)
    {
        if (!_PathId(c.path, _AnyPath, row, "path") ||
            !_PathId(c.type, _TokenOrZero, row, "type") ||
            !_PathId(c.weightObject, _PrimOrZero, row, "weight_object") ||
            !_PathId(c.worldUpType, _TokenOrZero, row, "world_up_type") ||
            !_PathId(c.pointsTarget, _AnyPath, row, "points_target") ||
            !_PathId(c.deltaBasePath, _AnyPath, row, "delta_base_path") ||
            !_PathId(c.worldUpPath, _AnyPath, row, "world_up_path") ||
            !_PathId(c.effectorPath, _AnyPath, row, "effector_path") ||
            !_PathIds(c.sourcePaths, _AnyPath, row, "source_paths") ||
            !_Index(c.target, _slots, true, row, "target") ||
            !_Indices(c.targetSlots, _slots, true, row, "target_slots") ||
            !_Index(c.spaceSlot, _slots, true, row, "space_slot") ||
            !_Index(c.arrays, _f.pose->constraintArrays.size(), true, row,
                    "arrays") ||
            !_Index(c.weightObjectIndex, _weights, true, row,
                    "weight_object_index") ||
            !_Bools(c.ikRestLive, row, "ik_rest_live")) {
            return false;
        }
        if (c.order > uint8_t(fb::EulerOrder::MAX) ||
            c.ikMode > uint8_t(fb::SingleChainIkMode::MAX) ||
            (c.flags & ~uint8_t(fb::ConstraintFlags::ANY)) != 0) {
            return _Bad(row + ": order, ik_mode or flags out of range");
        }
        if ((c.flags & RigExecWireConstraintPreserveJointOrientation) &&
            !c.singleChainIk) {
            return _Bad(row + ": preserve joint orientation outside a "
                              "SingleChainIK constraint");
        }
        const bool envelope = c.weightObject != 0 && c.pointsTarget == 0;
        if ((c.weightObjectIndex >= 0) != envelope ||
            (envelope &&
             _f.geometry->weightObjects[size_t(c.weightObjectIndex)].path !=
                 c.weightObject)) {
            return _Bad(row + ": weight_object_index does not name the "
                              "envelope of its weight object");
        }
        const int b = int(InputTag::Bool);
        const int v = int(InputTag::Vec3d);
        return _ReadPtr(c.enabled, b, _Baked, row, "enabled") &&
               _ReadPtr(c.defaultWeight, int(InputTag::Float), _Baked, row,
                        "default_weight") &&
               _ReadPtr(c.offset, v, _Baked, row, "offset") &&
               _ReadPtr(c.affectX, b, _Baked, row, "affect_x") &&
               _ReadPtr(c.affectY, b, _Baked, row, "affect_y") &&
               _ReadPtr(c.affectZ, b, _Baked, row, "affect_z") &&
               _ReadPtr(c.tX, b, _Baked, row, "t_x") &&
               _ReadPtr(c.tY, b, _Baked, row, "t_y") &&
               _ReadPtr(c.tZ, b, _Baked, row, "t_z") &&
               _ReadPtr(c.rX, b, _Baked, row, "r_x") &&
               _ReadPtr(c.rY, b, _Baked, row, "r_y") &&
               _ReadPtr(c.rZ, b, _Baked, row, "r_z") &&
               _ReadPtr(c.sX, b, _Baked, row, "s_x") &&
               _ReadPtr(c.sY, b, _Baked, row, "s_y") &&
               _ReadPtr(c.sZ, b, _Baked, row, "s_z") &&
               _ReadPtr(c.aimVector, v, _Baked, row, "aim_vector") &&
               _ReadPtr(c.upVector, v, _Baked, row, "up_vector") &&
               _ReadPtr(c.rotationOffset, v, _Baked, row, "rotation_offset") &&
               _ReadPtr(c.worldUpVector, v, _Baked, row, "world_up_vector") &&
               _ReadPtr(c.poleVector, v, _Baked, row, "pole_vector") &&
               _ReadPtr(c.twistDegrees, int(InputTag::Double), _Baked, row,
                        "twist_degrees") &&
               (!c.stretch || _ReadPtr(c.stretch, int(InputTag::Float), _Baked,
                                       row, "stretch")) &&
               _Match(c, row) && _Harmonics(c, row);
    }

    // A harmonics constraint's fields: absent on every other constraint. Its
    // window names a windowed op.
    bool _Harmonics(const fb::RigExecWireConstraint &c, const std::string &row)
    {
        if (!c.harmonics) {
            if (!c.harmonicsScalars.empty() || !c.harmonicsConstants.empty() ||
                c.window != -1)
                return _Bad(row + ": harmonics fields on another constraint");
            return true;
        }
        if (c.harmonicsScalars.size() != 3 ||
            c.harmonicsConstants.size() != 3 || c.targetSlots.size() != 1 ||
            !c.sources.empty())
            return _Bad(row + ": harmonics field counts");
        RigExecHarmonicsSettings settings;
        settings.waves = RigExecToReal(c.harmonicsConstants[0]);
        settings.waveLength = RigExecToReal(c.harmonicsConstants[1]);
        settings.frequency = RigExecToReal(c.harmonicsConstants[2]);
        settings.ignoreFirstFrame = c.harmonicsIgnoreFirstFrame;
        if (!RigExecHarmonicsSettingsValid(settings))
            return _Bad(row + ": harmonics window is invalid");
        if (c.window < 0 || size_t(c.window) >= _f.windowedOps.size())
            return _Bad(row + ": window names no windowed op");
        if (_f.windowedOps[size_t(c.window)].frames !=
            uint32_t(RigExecHarmonicsWindowFrames(settings)))
            return _Bad(row +
                        ": window frames disagree with the harmonics settings");
        for (size_t k = 0; k < c.harmonicsScalars.size(); ++k) {
            const auto &input = c.harmonicsScalars[k];
            const int tag = input ? int(input->tag) : -1;
            const int type =
                tag == int(InputTag::Float) ? tag : int(InputTag::Double);
            const std::string field = "harmonics_scalars[" + _N(k) + "]";
            if (!_ReadPtr(input, type, _Baked, row, field.c_str()))
                return false;
        }
        return true;
    }

    // An IK/FK match's fields: absent on every other constraint.
    bool _Match(const fb::RigExecWireConstraint &c, const std::string &row)
    {
        if (!c.ikFkMatch) {
            if (!c.matchScalars.empty() || !c.matchConstants.empty() ||
                !c.matchPoleSourceRides.empty() || c.matchPoleSwitch != -1)
                return _Bad(row + ": IK/FK match fields on another constraint");
            return true;
        }
        if (c.matchScalars.size() != 7 || c.matchConstants.size() != 4 ||
            !c.targetSlots.empty() || c.sources.size() != 10)
            return _Bad(row + ": IK/FK match field counts");
        for (const int32_t slot : c.sources)
            if (slot < 0)
                return _Bad(row + ": IK/FK match reads a frame no slot holds");
        if (!_Index(c.matchPoleSwitch, _f.pose->spaceSwitches.size(), true, row,
                    "match_pole_switch") ||
            !_Bools(c.matchPoleSourceRides, row, "match_pole_source_rides"))
            return false;
        const size_t sources =
            c.matchPoleSwitch >= 0
                ? _f.pose->spaceSwitches[size_t(c.matchPoleSwitch)]
                      .sourceSlots.size()
                : 0;
        if (c.matchPoleSourceRides.size() != sources)
            return _Bad(row + ": match_pole_source_rides does not parallel the "
                              "pole's switch");
        for (size_t k = 0; k < c.matchScalars.size(); ++k) {
            const auto &input = c.matchScalars[k];
            const int tag = input ? int(input->tag) : -1;
            const int type =
                tag == int(InputTag::Float) ? tag : int(InputTag::Double);
            const std::string field = "match_scalars[" + _N(k) + "]";
            if (!_ReadPtr(input, type, _Baked, row, field.c_str()))
                return false;
        }
        return true;
    }

    bool _ConstraintArrays(const fb::RigExecWireConstraintArrays &a,
                           const std::string &row)
    {
        if (!_PathId(a.prim, _PrimOrZero, row, "prim")) {
            return false;
        }
        if (!_Size(a.rawSlots.size(), 4, row, "raw_slots"))
            return false;
        for (size_t k = 0; k < 4; ++k) {
            const int slot = a.rawSlots[k];
            if (slot < -1 || (slot >= 0 && size_t(slot) >= _f.inputs.size()))
                return _Bad(_At(row, "raw_slots", long(k)) + ": out of range");
            if (slot >= 0) {
                const auto expected = (k == 1 || k == 2)
                                          ? fb::InputTag::Vec3dArray
                                          : fb::InputTag::FloatArray;
                if (_f.inputs[size_t(slot)].type() != expected)
                    return _Bad(_At(row, "raw_slots", long(k)) +
                                ": wrong raw array type");
            }
        }
        if (a.ok && !_Size(a.weights.size(), a.sourceCount, row, "weights")) {
            return false;
        }
        if (a.ok && a.parentOffsets &&
            (!_Size(a.translationOffsets.size(), a.sourceCount, row,
                    "translation_offsets") ||
             !_Size(a.rotationOffsets.size(), a.sourceCount, row,
                    "rotation_offsets"))) {
            return false;
        }
        if (a.readPole && a.poleOk &&
            !_Size(a.poleWeights.size(), a.poleCount, row, "pole_weights")) {
            return false;
        }
        return true;
    }

    /// Commit writes and propagation inside the slots, and every fin and
    /// base version below the pools the runtime sizes from them: the seeds,
    /// the last writes, then the arena of the writes before them.
    bool _Commits(const fb::RigExecWireDomainPose &p)
    {
        std::vector<uint32_t> finWrites(_slots, 0);
        std::vector<uint32_t> baseWrites(_slots, 0);
        uint64_t finMax = 0, baseMax = 0;
        bool haveFin = false, haveBase = false;
        const auto fin = [&](uint32_t v) {
            haveFin = true;
            finMax = std::max<uint64_t>(finMax, v);
        };
        const auto base = [&](uint32_t v) {
            haveBase = true;
            baseMax = std::max<uint64_t>(baseMax, v);
        };
        const auto ancestors =
            [&](const std::vector<RigExecWireAncestorRead> &reads,
                const std::string &row, const char *field) {
                for (size_t k = 0; k < reads.size(); ++k) {
                    if (!_Index(reads[k].slot, _slots, true, row, field,
                                long(k))) {
                        return false;
                    }
                    fin(reads[k].fin);
                    base(reads[k].base);
                }
                return true;
            };
        for (size_t i = 0; i < p.commits.size(); ++i) {
            const fb::RigExecWireCommit &commit = p.commits[i];
            const std::string row = "pose.commits[" + _N(i) + "]";
            if (!_PathId(commit.moverPath, _AnyPath, row, "mover_path")) {
                return false;
            }
            for (size_t k = 0; k < commit.slots.size(); ++k) {
                if (commit.slots[k] < 0 || size_t(commit.slots[k]) >= _slots ||
                    k >= commit.slotWrites.size()) {
                    return _Bad(_At(row, "slots", long(k)) +
                                ": a commit write names no slot");
                }
                const size_t slot = size_t(commit.slots[k]);
                ++finWrites[slot];
                fin(commit.slotWrites[k]);
                if (k < commit.slotReads.size()) {
                    fin(commit.slotReads[k]);
                }
                if (k < commit.slotCarry.size()) {
                    fin(commit.slotCarry[k]);
                }
                if (commit.solverOutput && k < commit.slotBaseWrites.size()) {
                    ++baseWrites[slot];
                    base(commit.slotBaseWrites[k]);
                }
                if (commit.solverOutput && k < commit.slotBaseCarry.size()) {
                    base(commit.slotBaseCarry[k]);
                }
            }
            for (size_t k = 0; k < commit.propagate.size(); ++k) {
                const int32_t slotIndex = commit.propagate[k].first;
                if (slotIndex < 0 || size_t(slotIndex) >= _slots ||
                    k >= commit.descendantWrites.size()) {
                    return _Bad(_At(row, "propagate", long(k)) +
                                ": a propagation write names no slot");
                }
                const size_t slot = size_t(slotIndex);
                ++finWrites[slot];
                fin(commit.descendantWrites[k]);
                if (k < commit.descendantReads.size()) {
                    fin(commit.descendantReads[k]);
                }
                if (k < commit.closestReads.size()) {
                    fin(commit.closestReads[k]);
                }
                if (k < commit.descendantCarry.size()) {
                    fin(commit.descendantCarry[k]);
                }
                if (commit.solverOutput &&
                    k < commit.descendantBaseWrites.size()) {
                    ++baseWrites[slot];
                    base(commit.descendantBaseWrites[k]);
                }
                if (commit.solverOutput &&
                    k < commit.descendantBaseCarry.size()) {
                    base(commit.descendantBaseCarry[k]);
                }
            }
            for (uint32_t v : commit.sourceReads) {
                fin(v);
            }
            fin(commit.worldUpRead);
            fin(commit.targetRead);
            for (uint32_t v : commit.targetReads) {
                fin(v);
            }
            fin(commit.effectorRead);
            for (uint32_t v : commit.poleReads) {
                fin(v);
            }
            if (!ancestors(commit.effectorAncestors, row,
                           "effector_ancestors") ||
                !ancestors(commit.worldUpAncestors, row,
                           "world_up_ancestors")) {
                return false;
            }
            for (const auto *lists :
                 {&commit.poleAncestors, &commit.sourceAncestors}) {
                for (const fb::RigExecWireAncestorReadList &list : *lists) {
                    if (!ancestors(list.v, row, "ancestors")) {
                        return false;
                    }
                }
            }
        }
        for (const fb::RigExecWireSolver &solver : p.solvers) {
            for (uint32_t v : solver.restReads) {
                fin(v);
            }
            for (uint32_t v : solver.controlReads) {
                fin(v);
            }
            fin(solver.rootRead);
            fin(solver.midRead);
            fin(solver.endRead);
            fin(solver.poleRead);
            if (solver.start >= 0) {
                fin(solver.startRead);
            }
            if (solver.spaceSlot >= 0) {
                fin(solver.spaceRead);
            }
        }
        std::set<std::string> refreshKeys;
        for (size_t i = 0; i < p.providerRefreshes.size(); ++i) {
            const auto &refresh = p.providerRefreshes[i];
            const std::string row = "pose.provider_refreshes[" + _N(i) + "]";
            if (refresh.key.empty() ||
                !refreshKeys.insert(refresh.key).second || refresh.slot < 0 ||
                size_t(refresh.slot) >= _slots ||
                refresh.checkpoint > p.walkSteps.size() ||
                !_PathId(refresh.reader, _Prim, row, "reader"))
                return _Bad(row +
                            ": invalid or duplicate provider refresh context");
            uint32_t reader = _f.rig;
            if (refresh.checkpoint < p.walkSteps.size()) {
                const auto &walk = p.walkSteps[size_t(refresh.checkpoint)];
                if (walk.solverBatch) {
                    if (walk.batchSolvers.empty() ||
                        !_Has(p.solvers, walk.batchSolvers.back()))
                        return _Bad(row + ": invalid solver reader context");
                    reader = p.solvers[size_t(walk.batchSolvers.back())].path;
                } else {
                    if (!_Has(p.constraints, walk.index))
                        return _Bad(row +
                                    ": invalid constraint reader context");
                    reader = p.constraints[size_t(walk.index)].path;
                }
            }
            if (refresh.reader != reader ||
                refresh.key !=
                    "providerRefresh:" + RigExecFormatPathText(_f, reader) +
                        ":" + std::to_string(refresh.checkpoint) + ":" +
                        RigExecFormatPathText(
                            _f, _f.slotMeta->paths[size_t(refresh.slot)]))
                return _Bad(row + ": provider refresh key or reader differs "
                                  "from canonical context");
            const auto frames = [&](int32_t slot, uint32_t br, uint32_t fr,
                                    uint32_t bw, uint32_t fw) {
                if (slot < 0 || size_t(slot) >= _slots || br == bw ||
                    fr == fw || bw < _slots || fw < _slots)
                    return false;
                ++baseWrites[size_t(slot)];
                ++finWrites[size_t(slot)];
                base(br);
                base(bw);
                fin(fr);
                fin(fw);
                return true;
            };
            if (!frames(refresh.slot, refresh.baseRead, refresh.finRead,
                        refresh.baseWrite, refresh.finWrite))
                return _Bad(
                    row + ": refresh target lacks fresh owned frame versions");
            std::set<int32_t> carrySlots;
            for (const auto &carry : refresh.carries) {
                if (carry.slot == refresh.slot ||
                    !carrySlots.insert(carry.slot).second ||
                    !frames(carry.slot, carry.baseRead, carry.finRead,
                            carry.baseWrite, carry.finWrite))
                    return _Bad(row + ": invalid or duplicate refresh carry");
                int32_t ancestor = carry.slot;
                while (ancestor >= 0 && ancestor != refresh.slot)
                    ancestor = _f.slotMeta->propParent[size_t(ancestor)];
                if (ancestor != refresh.slot)
                    return _Bad(
                        row +
                        ": refresh carry is outside its provider subtree");
                std::set<int32_t> blockers;
                for (int32_t blocker : carry.blockingSlots)
                    if (blocker < 0 || size_t(blocker) >= _slots ||
                        !blockers.insert(blocker).second)
                        return _Bad(row +
                                    ": invalid or duplicate carry blocker");
                std::vector<int32_t> expectedBlockers;
                for (int32_t at = carry.slot; at >= 0 && at != refresh.slot;
                     at = _f.slotMeta->propParent[size_t(at)])
                    if (_f.slotMeta->slotKind[size_t(at)] ==
                        fb::SlotKind::FirstFramePose)
                        expectedBlockers.push_back(at);
                if (carry.blockingSlots != expectedBlockers)
                    return _Bad(row + ": carry blocker ancestry differs");
            }
            std::set<std::pair<uint32_t, uint32_t>> guards;
            for (const auto &guard : refresh.priorConstraints)
                if (guard.first >= refresh.checkpoint ||
                    guard.first >= p.commits.size() ||
                    p.commits[guard.first].solverOutput ||
                    guard.second >= p.commits[guard.first].slots.size() ||
                    p.commits[guard.first].slots[guard.second] !=
                        refresh.slot ||
                    !guards.emplace(guard.first, guard.second).second)
                    return _Bad(
                        row + ": invalid or duplicate prior constraint guard");
        }
        for (const auto &frame : p.providerFrameInputs) {
            if (frame.base)
                base(frame.version);
            else
                fin(frame.version);
        }
        std::map<uint32_t, int32_t> baseOwners, finOwners;
        for (size_t slot = 0; slot < _slots; ++slot) {
            baseOwners[uint32_t(slot)] = finOwners[uint32_t(slot)] =
                int32_t(slot);
            if (baseWrites[slot])
                baseOwners[uint32_t(_slots + slot)] = int32_t(slot);
            if (finWrites[slot])
                finOwners[uint32_t(_slots + slot)] = int32_t(slot);
        }
        const auto assign = [&](auto &owners, uint32_t version, int32_t slot) {
            const auto found = owners.find(version);
            if (found != owners.end() && found->second != slot)
                return false;
            owners[version] = slot;
            return true;
        };
        for (const auto &commit : p.commits) {
            for (size_t k = 0; k < commit.slots.size(); ++k) {
                if (k < commit.slotWrites.size() &&
                    !assign(finOwners, commit.slotWrites[k], commit.slots[k]))
                    return _Bad(
                        "pose: frame version has multiple provider owners");
                if (commit.solverOutput && k < commit.slotBaseWrites.size() &&
                    !assign(baseOwners, commit.slotBaseWrites[k],
                            commit.slots[k]))
                    return _Bad(
                        "pose: frame version has multiple provider owners");
            }
            for (size_t k = 0; k < commit.propagate.size(); ++k) {
                if (k < commit.descendantWrites.size() &&
                    !assign(finOwners, commit.descendantWrites[k],
                            commit.propagate[k].first))
                    return _Bad(
                        "pose: frame version has multiple provider owners");
                if (commit.solverOutput &&
                    k < commit.descendantBaseWrites.size() &&
                    !assign(baseOwners, commit.descendantBaseWrites[k],
                            commit.propagate[k].first))
                    return _Bad(
                        "pose: frame version has multiple provider owners");
            }
        }
        for (const auto &refresh : p.providerRefreshes) {
            if (!assign(baseOwners, refresh.baseWrite, refresh.slot) ||
                !assign(finOwners, refresh.finWrite, refresh.slot))
                return _Bad("pose: refresh frame belongs to another provider");
            for (const auto &carry : refresh.carries)
                if (!assign(baseOwners, carry.baseWrite, carry.slot) ||
                    !assign(finOwners, carry.finWrite, carry.slot))
                    return _Bad("pose: refresh carry frame belongs to another "
                                "provider");
        }
        const auto owned = [&](const auto &owners, uint32_t version,
                               int32_t slot) {
            const auto found = owners.find(version);
            return found != owners.end() && found->second == slot;
        };
        for (const auto &refresh : p.providerRefreshes) {
            if (!owned(baseOwners, refresh.baseRead, refresh.slot) ||
                !owned(finOwners, refresh.finRead, refresh.slot))
                return _Bad(
                    "pose: refresh entering frame belongs to another provider");
            for (const auto &carry : refresh.carries)
                if (!owned(baseOwners, carry.baseRead, carry.slot) ||
                    !owned(finOwners, carry.finRead, carry.slot))
                    return _Bad("pose: refresh carry entering frame belongs to "
                                "another provider");
        }
        uint64_t finArena = 0, baseArena = 0;
        for (size_t s = 0; s < _slots; ++s) {
            finArena += finWrites[s] > 0 ? finWrites[s] - 1 : 0;
            baseArena += baseWrites[s] > 0 ? baseWrites[s] - 1 : 0;
        }
        const uint64_t finPool = 2 * uint64_t(_slots) + finArena;
        const uint64_t basePool = 2 * uint64_t(_slots) + baseArena;
        if ((haveFin && finMax >= finPool) ||
            (haveBase && baseMax >= basePool)) {
            return _Bad("pose: a version reference exceeds the version "
                        "pools");
        }
        _finPool = finPool;
        _basePool = basePool;
        return true;
    }

    // --------------------------------------------------- geometry domain

    bool _Geometry()
    {
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        const std::string row = SchemaValueText::geometry;
        // The dense indices enumerate the chains' revisions and derived
        // targets chain-major, which is how the runtime addresses them.
        if (!_Size(g.revisionIndex.size(), _revisions, row, "revision_index") ||
            !_Size(g.derivedIndex.size(), _derived, row, "derived_index") ||
            !_Size(g.chainRevisionBegin.size(), _chains, row,
                   "chain_revision_begin") ||
            !_Size(g.chainRevisionEnd.size(), _chains, row,
                   "chain_revision_end") ||
            !_Size(g.chainChunkBegin.size(), _chains, row,
                   "chain_chunk_begin") ||
            !_Size(g.chainChunkEnd.size(), _chains, row, "chain_chunk_end") ||
            !_Size(g.revisionChunkBase.size(), _revisions, row,
                   "revision_chunk_base") ||
            !_Size(g.revisionChunkCount.size(), _revisions, row,
                   "revision_chunk_count")) {
            return false;
        }
        size_t id = 0, derivedId = 0;
        for (size_t c = 0; c < _chains; ++c) {
            const fb::RigExecWireChain &chain = g.chains[c];
            if (g.chainRevisionBegin[c] != int32_t(id) ||
                g.chainRevisionEnd[c] != int32_t(id + chain.revisions.size())) {
                return _Bad(row + ": chain_revision range of chain " + _N(c) +
                            " does not match its revisions");
            }
            // A revision owns one RevisionOut id per chunk; the chain's chunk
            // range holds every id it owns.
            const size_t groups = RigExecFormatChainGroups(_f, c);
            int64_t owned = 0;
            for (size_t r = 0; r < chain.revisions.size(); ++r, ++id) {
                const fb::RigExecWireRevision &revision = chain.revisions[r];
                const size_t count = revision.chunks.size();
                if (g.revisionIndex[id].first != int32_t(c) ||
                    g.revisionIndex[id].second != int32_t(r) ||
                    g.revisionChunkCount[id] != int32_t(count) ||
                    g.revisionChunkBase[id] != revision.chunkBase) {
                    return _Bad(row +
                                ": revision_index or chunk tables "
                                "disagree at revision " +
                                _N(id));
                }
                owned += int64_t(count);
            }
            if (groups > 0 &&
                int64_t(g.chainChunkEnd[c]) - int64_t(g.chainChunkBegin[c]) !=
                    owned) {
                return _Bad(row + ": chain_chunk range of chain " + _N(c) +
                            " does not hold its revisions' " +
                            _N(size_t(owned)) + " RevisionOut ids");
            }
            for (size_t d = 0; d < chain.derived.size(); ++d, ++derivedId) {
                if (g.derivedIndex[derivedId].first != int32_t(c) ||
                    g.derivedIndex[derivedId].second != int32_t(d)) {
                    return _Bad(row + ": derived_index disagrees at " +
                                _N(derivedId));
                }
            }
        }
        // The group writers, from the revision ranges checked above; the
        // step rules, the constants and the body reads all read them.
        _groupWritten.assign(_chains, {});
        _groupEntering.assign(_chains, {});
        for (size_t c = 0; c < _chains; ++c) {
            RigExecFormatGroupWriters(_f, c, &_groupWritten[c],
                                      &_groupEntering[c]);
        }
        for (size_t c = 0, first = 0; c < _chains; ++c) {
            if (!_Chain(g.chains[c], "geometry.chains[" + _N(c) + "]", first)) {
                return false;
            }
            first += g.chains[c].revisions.size();
        }
        if (!_WeightObjects(g) ||
            !_Size(g.falloffLuts.size(), g.falloffPaths.size(), row,
                   "falloff_luts") ||
            !_PathIds(g.falloffPaths, _AnyPath, row, "falloff_paths") ||
            !_PathIds(g.currentPhaseWeights, _AnyPath, row,
                      "current_phase_weights") ||
            !_PathIds(g.deltaBasePaths, _AnyPath, row, "delta_base_paths")) {
            return false;
        }
        return _PathReads(g) && _RangeSteps() && _GroupConstants();
    }

    /// An op chain's tail joins every revision of its chain: it declares
    /// each group a revision writes or passes on. Group k of the version
    /// entering revision r is the RevisionOut slot of the last earlier
    /// revision that writes k, else the chain base
    /// (RigExecFormatGroupWriters).
    bool _RangeSteps()
    {
        using D = fb::SlotDomain;
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        for (size_t i = 0; i < _f.steps.size(); ++i) {
            const fb::RigExecWireStep &step = _f.steps[i];
            if (step.kind != fb::StepKind::OpChainTail ||
                !_Has(g.chains, step.object) ||
                !_Has(_groupWritten, step.object))
                continue;
            const size_t c = size_t(step.object);
            const std::vector<std::vector<char>> &written = _groupWritten[c];
            for (size_t r = 0;
                 r < written.size() && r < g.chains[c].revisions.size(); ++r) {
                const uint64_t base =
                    uint64_t(int64_t(g.chains[c].revisions[r].chunkBase));
                for (size_t k = 0; k < written[r].size(); ++k) {
                    // A written group, or the entering group it passes on.
                    uint64_t slot = base + k;
                    if (!written[r][k]) {
                        const int w = _groupEntering[c][r][k];
                        if (w < 0)
                            continue;
                        const fb::RigExecWireRevision &writer =
                            g.chains[c].revisions[size_t(w)];
                        slot = uint64_t(int64_t(writer.chunkBase)) + k +
                               (RigExecFormatIsRangeRevision(writer)
                                    ? 0
                                    : writer.chunks.size());
                    }
                    if (!_Declares(i, D::RevisionOut, slot))
                        return _Bad(_StepName(i) +
                                    " does not declare RevisionOut[" +
                                    _N(slot) + "]");
                }
            }
        }
        return true;
    }

    /// Whether input slot \p slot is private and unanimated: no integration
    /// can set it, and its default is its value at every time.
    bool _PrivateConstant(uint32_t slot) const
    {
        const uint8_t flags = _f.inputs[slot].flags();
        return (flags & (uint8_t(fb::InputSlotFlags::Listed) |
                         uint8_t(fb::InputSlotFlags::Animated))) == 0;
    }

    /// Whether \p value is a Float holding 0 (either sign).
    static bool _FloatZero(const fb::RigExecWireValue &value)
    {
        if (value.tag != InputTag::Float) {
            return false;
        }
        const uint32_t bits = uint32_t(value.bits);
        float f = 1.0f;
        std::memcpy(&f, &bits, sizeof f);
        return f == 0.0f;
    }

    /// What the Range roles and gates of a chain with groups rest on, as
    /// private constants (format 20). A Range Skin's rigExec:skinningMethod
    /// and rigExec:elementSize reads are one hop over a private, unanimated
    /// slot (or a static value) and the method classicLinear; a Range lattice's
    /// rigExec:evaluation (format 21) is likewise one, holding legacy. A
    /// Range revision that writes fewer parts than the chain has groups is
    /// gated: its weight object is a static sparse weight, neither
    /// current-phase nor operation-domain, whose default weight reads one
    /// private, unanimated slot holding 0 (its Baked constant 0 too) and
    /// whose indices are a private slot, every index of whose default
    /// inside the chain's points lies in a written part.
    bool _GroupConstants()
    {
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        for (size_t c = 0; c < _chains; ++c) {
            const std::vector<std::vector<char>> &written = _groupWritten[c];
            if (written.empty()) {
                continue;
            }
            const fb::RigExecWireChain &chain = g.chains[c];
            for (size_t r = 0; r < chain.revisions.size(); ++r) {
                const fb::RigExecWireRevision &revision = chain.revisions[r];
                if (!RigExecFormatIsRangeRevision(revision)) {
                    continue;
                }
                const std::string row =
                    "geometry.chains[" + _N(c) + "].revisions[" + _N(r) + "]";
                if (revision.op == uint8_t(fb::RevisionOp::Skin) &&
                    !revision.wholeRole &&
                    !_RangeSkinConstants(revision, row)) {
                    return false;
                }
                if (revision.op == uint8_t(fb::RevisionOp::Lattice) &&
                    !revision.wholeRole &&
                    !_RangeLatticeConstants(revision, row)) {
                    return false;
                }
                const size_t groups = written[r].size();
                const size_t count =
                    size_t(std::count(written[r].begin(), written[r].end(), 1));
                if (count == groups) {
                    continue;
                }
                const std::string gated = row + ": writes " + _N(count) +
                                          " of " + _N(groups) + " groups";
                if (revision.weightObject < 0) {
                    return _Bad(gated + ", but has no weight object to "
                                        "gate on");
                }
                const fb::RigExecWireWeightObject &w =
                    g.weightObjects[size_t(revision.weightObject)];
                const std::string object =
                    " weight object " + _N(size_t(revision.weightObject));
                if (RigExecFormatPathText(_f, w.type) !=
                        SchemaTypeName::RigExecStaticWeight ||
                    RigExecFormatPathText(_f, w.representation) !=
                        SchemaValueText::sparse) {
                    return _Bad(gated + ", but" + object +
                                " is not a static sparse weight");
                }
                if (revision.weightCurrentPhase ||
                    revision.weightOperationDomain) {
                    return _Bad(gated + ", but its weight is current-phase "
                                        "or operation-domain");
                }
                const RigExecWireInput *d = w.defaultWeight.get();
                const uint8_t avoid = uint8_t(fb::InputReadFlags::Varying) |
                                      uint8_t(fb::InputReadFlags::ViaChain);
                if (!d || d->walk.size() != 1 || (d->flags & avoid) != 0 ||
                    !_PrivateConstant(d->walk[0]) ||
                    !_FloatZero(_DefaultOf(int32_t(d->walk[0]))) ||
                    (d->mode == fb::ReadMode::Baked &&
                     !_FloatZero(_f.values[d->constant]))) {
                    return _Bad(gated + ", but" + object +
                                "'s default weight is not one private, "
                                "unanimated slot holding 0");
                }
                if (w.indicesSlot < 0 ||
                    (_f.inputs[size_t(w.indicesSlot)].flags() &
                     uint8_t(fb::InputSlotFlags::Listed)) != 0) {
                    return _Bad(gated + ", but" + object +
                                "'s indices are not a private slot");
                }
                const int64_t points = revision.chunks.back().end;
                const std::vector<int32_t> &indices =
                    _f.intArrays[_DefaultOf(w.indicesSlot).array].v;
                for (const int32_t index : indices) {
                    if (index < 0 || int64_t(index) >= points) {
                        continue;
                    }
                    size_t k = 0;
                    while (k + 1 < groups &&
                           int64_t(revision.chunks[k].end) <= index) {
                        ++k;
                    }
                    if (!written[r][k]) {
                        return _Bad(gated + ", but index " +
                                    std::to_string(index) + " of" + object +
                                    " lies in part " + _N(k) +
                                    ", which no step writes");
                    }
                }
            }
        }
        return true;
    }

    /// A Range Skin's method, element size and joint indices as private
    /// constants, the method classicLinear (_GroupConstants).
    bool _RangeSkinConstants(const fb::RigExecWireRevision &revision,
                             const std::string &row)
    {
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        const std::string mover = RigExecFormatPathText(_f, revision.moverPath);
        for (const char *attribute : {SchemaAttrText::rigExecSkinningMethod,
                                      SchemaAttrText::rigExecElementSize}) {
            const bool method =
                std::strcmp(attribute, SchemaAttrText::rigExecSkinningMethod) ==
                0;
            const std::string path = mover + "." + attribute;
            for (const fb::RigExecWirePathRead &read : g.pathReads) {
                if (read.rest || RigExecFormatPathText(_f, read.path) != path) {
                    continue;
                }
                std::string text = "classicLinear";
                if (read.read) {
                    const uint32_t head =
                        read.read->walk.empty() ? 0 : read.read->walk[0];
                    if (read.read->walk.size() != 1 ||
                        !_PrivateConstant(head)) {
                        return _Bad(row + ": a Range Skin's " + attribute +
                                    " is not one private, unanimated slot");
                    }
                    const fb::RigExecWireValue &value =
                        _DefaultOf(int32_t(head));
                    if (method) {
                        text = value.tag == InputTag::Token
                                   ? RigExecFormatPathText(_f,
                                                           uint32_t(value.bits))
                                   : std::string();
                    }
                } else if (method && read.value) {
                    text = read.value->tag == fb::PathTag::Token
                               ? RigExecFormatPathText(
                                     _f, uint32_t(read.value->bits))
                               : std::string();
                }
                if (method && text != "classicLinear" &&
                    text != "dualQuaternion") {
                    return _Bad(row + ": unsupported Range Skin method '" +
                                text + "'");
                }
            }
        }
        return true;
    }

    /// A Range lattice's rigExec:evaluation reads (format 21): one hop over
    /// a private, unanimated slot (or a static value) holding legacy, the
    /// one evaluation with a group form.
    bool _RangeLatticeConstants(const fb::RigExecWireRevision &revision,
                                const std::string &row)
    {
        const std::string path = RigExecFormatPathText(_f, revision.moverPath) +
                                 "." + SchemaAttrText::rigExecEvaluation;
        for (const fb::RigExecWirePathRead &read : _f.geometry->pathReads) {
            if (read.rest || RigExecFormatPathText(_f, read.path) != path) {
                continue;
            }
            std::string text = "legacy";
            if (read.read) {
                const uint32_t head =
                    read.read->walk.empty() ? 0 : read.read->walk[0];
                if (read.read->walk.size() != 1 || !_PrivateConstant(head)) {
                    return _Bad(row + ": a Range lattice's "
                                      "rigExec:evaluation is not one "
                                      "private, unanimated slot");
                }
                const fb::RigExecWireValue &value = _DefaultOf(int32_t(head));
                text = value.tag == InputTag::Token
                           ? RigExecFormatPathText(_f, uint32_t(value.bits))
                           : std::string();
            } else if (read.value && read.value->tag == fb::PathTag::Token) {
                text = RigExecFormatPathText(_f, uint32_t(read.value->bits));
            }
            if (text != "legacy") {
                return _Bad(row +
                            ": a Range lattice's rigExec:evaluation "
                            "holds '" +
                            text + "', not legacy");
            }
        }
        return true;
    }

    /// An input slot field: -1, or a slot of tag \p tag.
    bool _InputSlotOf(int32_t slot, InputTag tag, const std::string &row,
                      const char *field)
    {
        if (slot == -1) {
            return true;
        }
        if (!_Index(slot, _f.inputs.size(), false, row, field)) {
            return false;
        }
        if (_f.inputs[size_t(slot)].type() != tag) {
            return _Bad(_At(row, field) + ": slot " + _N(size_t(slot)) +
                        " is not a " + _TagName(tag) + " input");
        }
        return true;
    }

    /// The default of input slot \p slot.
    const fb::RigExecWireValue &_DefaultOf(int32_t slot) const
    {
        return _f.values[_f.inputs[size_t(slot)].value()];
    }

    /// Whether input slot \p slot is attribute \p name of the prim at path
    /// id \p prim, so that a set of one attribute reaches only its reads.
    bool _SlotIs(int32_t slot, uint32_t prim, const char *name) const
    {
        return RigExecFormatPathText(_f, _f.inputs[size_t(slot)].name()) ==
               RigExecFormatPathText(_f, prim) + "." + name;
    }

    /// The input slots whose path text is \p text, from a table spelled
    /// once per validation.
    const std::vector<uint32_t> &_SlotsNamed(const std::string &text)
    {
        if (_slotsByText.empty())
            for (size_t slot = 0; slot < _f.inputs.size(); ++slot)
                _slotsByText[RigExecFormatPathText(_f, _f.inputs[slot].name())]
                    .push_back(uint32_t(slot));
        const auto found = _slotsByText.find(text);
        return found == _slotsByText.end() ? _noSlots : found->second;
    }

    /// \p chain, whose revisions take flat ids from \p firstRevision. Its
    /// base slot is the target's points input, a float3[] slot whose
    /// default is the base itself. Its Range revisions all cut the
    /// chain's one group partition, so that a group step for part k reads group k of what came before.
    bool _Chain(const fb::RigExecWireChain &chain, const std::string &row,
                size_t firstRevision)
    {
        if (!_PathId(chain.target, _AnyPath, row, "target") ||
            !_Pool(chain.base, _f.vec3fArrays.size(), row, "base")) {
            return false;
        }
        if (!chain.haveBase && chain.base != 0) {
            return _Bad(row + ": a base without have_base");
        }
        if (!_InputSlotOf(chain.baseSlot, InputTag::Vec3fArray, row,
                          "base_slot")) {
            return false;
        }
        if (chain.baseSlot != -1) {
            const std::string at = _At(row, "base_slot");
            const std::string slot = "slot " + _N(size_t(chain.baseSlot));
            const fb::RigExecWireValue &value = _DefaultOf(chain.baseSlot);
            if (!chain.haveBase) {
                return _Bad(at + ": a base slot on a chain without a base");
            }
            if (_f.inputs[size_t(chain.baseSlot)].name() != chain.target) {
                return _Bad(at + ": " + slot +
                            " is not the chain target's input");
            }
            if (value.array != chain.base) {
                return _Bad(at + ": " + slot +
                            "'s default is not the chain's base");
            }
        }
        for (size_t r = 0; r < chain.revisions.size(); ++r) {
            if (!_Revision(chain.revisions[r], false,
                           row + ".revisions[" + _N(r) + "]",
                           firstRevision + r)) {
                return false;
            }
        }
        // The chain's group partition is its first Range revision's; every
        // other one cuts the same groups.
        const fb::RigExecWireRevision *partition = nullptr;
        for (const fb::RigExecWireRevision &revision : chain.revisions) {
            if (RigExecFormatIsRangeRevision(revision)) {
                partition = &revision;
                break;
            }
        }
        for (size_t r = 0; partition && r < chain.revisions.size(); ++r) {
            const fb::RigExecWireRevision &revision = chain.revisions[r];
            if (&revision == partition) {
                continue;
            }
            bool same = revision.chunks.size() == partition->chunks.size();
            for (size_t k = 0; same && k < revision.chunks.size(); ++k) {
                same = revision.chunks[k].begin == partition->chunks[k].begin &&
                       revision.chunks[k].end == partition->chunks[k].end;
            }
            if (!same) {
                return _Bad(row + ".revisions[" + _N(r) +
                            "]: its point ranges differ from revisions[" +
                            _N(size_t(partition - chain.revisions.data())) +
                            "]'s, the chain's partition");
            }
        }
        for (size_t d = 0; d < chain.derived.size(); ++d) {
            const fb::RigExecWireDerived &derived = chain.derived[d];
            const std::string at = row + ".derived[" + _N(d) + "]";
            if (!_PathId(derived.target, _AnyPath, at, "target") ||
                !_Pool(derived.base, _f.vec3fArrays.size(), at, "base")) {
                return false;
            }
            if (!derived.haveBase && derived.base != 0) {
                return _Bad(at + ": a base without have_base");
            }
            if (!derived.revision) {
                return _Bad(at + ".revision: missing");
            }
            if (!_Revision(*derived.revision, true, at + ".revision", 0)) {
                return false;
            }
        }
        return true;
    }

    /// Revision \p r, flat id \p id when not \p derived.
    bool _Revision(const fb::RigExecWireRevision &r, bool derived,
                   const std::string &row, size_t id)
    {
        if (!*fb::EnumNameRevisionOp(fb::RevisionOp(r.op))) {
            return _Bad(row + ": revision op " + _N(r.op) + " is unknown");
        }
        if (!_PathId(r.moverPath, _AnyPath, row, "mover_path") ||
            !_PathId(r.target, _AnyPath, row, "target") ||
            !_PathId(r.moverPrim, _PrimOrZero, row, "mover_prim") ||
            !_PathId(r.weightFieldTarget, _AnyPath, row,
                     "weight_field_target") ||
            !_PathIds(r.shaderDials, _AnyPath, row, "shader_dials") ||
            !_Indices(r.influenceSlots, _slots, false, row,
                      "influence_slots") ||
            !_Index(r.transformSlot, _slots, true, row, "transform_slot") ||
            !_Index(r.transformSpaceSlot, _slots, true, row,
                    "transform_space_slot") ||
            !_Index(r.carrySpaceSlot, _slots, true, row, "carry_space_slot") ||
            !_Index(r.weightObject, _weights, true, row, "weight_object")) {
            return false;
        }
        if (derived ? bool(r.defaultWeight) : !r.defaultWeight) {
            return _Bad(row + ".default_weight: present on a derived "
                              "revision or missing on a main one");
        }
        if (r.defaultWeight && !_ReadPtr(r.defaultWeight, int(InputTag::Float),
                                         _Resolved, row, "default_weight")) {
            return false;
        }
        if (!r.binding) {
            return _Bad(row + ".binding: missing");
        }
        if (!_Binding(*r.binding, row + ".binding")) {
            return false;
        }
        if ((r.binding->normalsPerCorner ||
             (r.binding->normalsLeftHanded &&
              r.op != uint8_t(fb::RevisionOp::DeltaMush))) &&
            r.op != uint8_t(fb::RevisionOp::RecomputeNormals)) {
            return _Bad(row + ".binding: a normals layout outside a "
                              "RecomputeNormals revision");
        }
        for (size_t ch = 0; ch < r.blendChannels.size(); ++ch) {
            if (!_BlendChannel(r.blendChannels[ch],
                               row + ".blend_channels[" + _N(ch) + "]")) {
                return false;
            }
        }
        if (!_ExtendedSettings(r, row)) {
            return false;
        }
        return derived || _Chunks(r, row);
    }

    /// The frame providers of a Delta Mush, lattice or surface revision
    /// \p r, as many as the op takes.
    bool _ExtendedSettings(const fb::RigExecWireRevision &r,
                           const std::string &row)
    {
        if (!RigExecFormatExtendedInfluencesValid(r.op,
                                                  r.influenceSlots.size())) {
            return _Bad(_At(row, "influence_slots") + ": " +
                        _N(r.influenceSlots.size()) + " frame providers on a " +
                        fb::EnumNameRevisionOp(fb::RevisionOp(r.op)) +
                        " revision");
        }
        return true;
    }

    /// A main revision's vertex ranges, as the bake cuts them. A Range Skin
    /// keys each range by ascending positions in influence_slots, its ranges
    /// its chain's groups, none empty. Any other revision has no key, a
    /// sparse blend's its channels, and is at most one range unless it is a
    /// Range revision, whose two or more non-empty ranges tile its chain's
    /// points from 0, one group each.
    bool _Chunks(const fb::RigExecWireRevision &r, const std::string &row)
    {
        const bool keyed = RigExecFormatIsKeyedRevision(r);
        const bool ranges = RigExecFormatIsRangeRevision(r);
        const bool blendGroups = RigExecFormatIsChunkBlend(r);
        if (r.wholeRole &&
            (!ranges || r.op == uint8_t(fb::RevisionOp::Matrix) ||
             !RigExecFormatRunsAsOps(r))) {
            return _Bad(row + ": whole_role on no whole op member");
        }
        if (!keyed) {
            if (ranges && !RigExecFormatIsRangeOp(r.op) &&
                !RigExecFormatRunsAsOps(r)) {
                return _Bad(row + ": " + _N(r.chunks.size()) +
                            " chunks on an op with no ranges");
            }
            for (size_t k = 0; k < r.chunks.size(); ++k) {
                if (blendGroups) {
                    const auto &key = r.chunks[k].key;
                    for (size_t j = 0; j < key.size(); ++j)
                        if (!_Has(r.blendChannels, key[j]) ||
                            (j && key[j] <= key[j - 1]))
                            return _Bad(_At(row, "chunks", long(k)) +
                                        ": invalid blend channel key");
                    std::vector<int32_t> expected;
                    for (size_t c = 0; c < r.blendChannels.size(); ++c) {
                        bool touches = false;
                        for (const auto &sample : r.blendChannels[c].samples) {
                            if (!sample.blendShape || !sample.hasLayout ||
                                sample.indices.empty())
                                touches = true;
                            for (int i : sample.indices)
                                touches = touches || (i >= r.chunks[k].begin &&
                                                      i < r.chunks[k].end);
                        }
                        if (touches)
                            expected.push_back(int32_t(c));
                    }
                    if (key != expected)
                        return _Bad(_At(row, "chunks", long(k)) +
                                    ": blend key differs from sample support");
                } else if (!r.chunks[k].key.empty()) {
                    return _Bad(_At(row, "chunks", long(k)) +
                                ": a key on an unkeyed revision");
                }
            }
            if (!ranges) {
                return true;
            }
            int64_t at = 0;
            for (size_t k = 0; k < r.chunks.size(); ++k) {
                const fb::RigExecWireChunk &chunk = r.chunks[k];
                if (chunk.begin != at || chunk.end < chunk.begin ||
                    (chunk.end == chunk.begin && r.chunks.size() > 1)) {
                    return _Bad(_At(row, "chunks", long(k)) +
                                ": point range [" +
                                std::to_string(chunk.begin) + ", " +
                                std::to_string(chunk.end) +
                                ") is empty or does not continue the "
                                "chain's point partition at " +
                                std::to_string(at));
                }
                at = chunk.end;
            }
            return true;
        }
        if (r.chunks.empty()) {
            return _Bad(row + ": a keyed skin with no chunk");
        }
        const size_t influences = r.influenceSlots.size();
        uint64_t at = 0;
        for (size_t k = 0; k < r.chunks.size(); ++k) {
            const fb::RigExecWireChunk &chunk = r.chunks[k];
            const std::string where = _At(row, "chunks", long(k));
            const std::string range = "[" + std::to_string(chunk.begin) + ", " +
                                      std::to_string(chunk.end) + ")";
            if (chunk.begin < 0 || uint64_t(chunk.begin) != at) {
                return _Bad(where + ": vertex range " + range +
                            " does not continue the partition at " +
                            std::to_string(at));
            }
            if (chunk.end < chunk.begin) {
                return _Bad(where + ": vertex range " + range +
                            " ends before it begins");
            }
            if (ranges && chunk.end == chunk.begin) {
                return _Bad(where + ": vertex range " + range +
                            " is an empty group of a Range Skin");
            }
            at = uint64_t(chunk.end);
            for (size_t j = 0; j < chunk.key.size(); ++j) {
                const int32_t position = chunk.key[j];
                if (position < 0 || size_t(position) >= influences ||
                    (j > 0 && position <= chunk.key[j - 1])) {
                    return _Bad(_At(where, "key", long(j)) + ": " +
                                std::to_string(position) +
                                " is not an ascending influence position "
                                "below " +
                                _N(influences));
                }
            }
        }
        return true;
    }

    bool _Binding(const fb::RigExecWireRevisionBinding &b,
                  const std::string &row)
    {
        // bind_coords is rigExec:bindCoordinates' own target, which an
        // authoring error can aim at a prim: every evaluator then reads no
        // coordinates there, and so does the runtime.
        for (const uint32_t *id :
             {&b.moverPath, &b.target, &b.transform, &b.transformSpace,
              &b.weightObject, &b.driverFrames, &b.bindCoords}) {
            if (!_PathId(*id, _AnyPath, row, "path role")) {
                return false;
            }
        }
        // The roles the binders build as attribute paths.
        const std::pair<uint32_t, const char *> attributes[] = {
            {b.base, "base"},
            {b.topologyCounts, "topology_counts"},
            {b.topologyIndices, "topology_indices"},
            {b.cagePoints, "cage_points"},
            {b.surfacePoints, "surface_points"},
            {b.driverCurvePoints, "driver_curve_points"},
            {b.driverCurveOrder, "driver_curve_order"},
            {b.driverCurveKnots, "driver_curve_knots"},
            {b.widths, "widths"}};
        for (const auto &[id, field] : attributes) {
            if (!_PathId(id, _Property | _Zero, row, field)) {
                return false;
            }
        }
        if (!_PathIds(b.influences, _AnyPath, row, "influences") ||
            !_PathIds(b.blendInputs, _AnyPath, row, "blend_inputs") ||
            !_PathIds(b.blendSampleInputs, _AnyPath, row,
                      "blend_sample_inputs") ||
            !_PathIds(b.phaseInputs, _AnyPath, row, "phase_inputs") ||
            !_Size(b.blendSamples.size(), b.blendSampleInputs.size(), row,
                   "blend_samples") ||
            !_Size(b.phases.size(), b.phaseInputs.size(), row, "phases") ||
            !_Phase(b.transformPhase, row, "transform_phase")) {
            return false;
        }
        for (size_t k = 0; k < b.phases.size(); ++k) {
            if (!_Phase(b.phases[k], row, "phases", long(k))) {
                return false;
            }
        }
        for (size_t k = 0; k < b.blendSamples.size(); ++k) {
            const std::string at = row + ".blend_samples[" + _N(k) + "]";
            for (size_t s = 0; s < b.blendSamples[k].v.size(); ++s) {
                const fb::RigExecWireBlendSampleBinding &sample =
                    b.blendSamples[k].v[s];
                if (!_PathId(sample.sample, _AnyPath, at, "sample", long(s)) ||
                    !_PathId(sample.points, _AnyPath, at, "points", long(s)) ||
                    !_PathId(sample.blendShape, _AnyPath, at, "blend_shape",
                             long(s)) ||
                    !_Phase(sample.phase, at, "phase", long(s))) {
                    return false;
                }
            }
        }
        return true;
    }

    bool _BlendChannel(const fb::RigExecWireBlendChannel &channel,
                       const std::string &row)
    {
        if (!_PathId(channel.weight, channel.weightValid ? _Property : _Zero,
                     row, "weight") ||
            !_PathId(channel.weightPath, _AnyPath, row, "weight_path") ||
            !_ReadPtr(channel.weightRead, int(InputTag::Float), _Resolved, row,
                      "weight_read")) {
            return false;
        }
        for (size_t s = 0; s < channel.samples.size(); ++s) {
            const fb::RigExecWireBlendSample &sample = channel.samples[s];
            const std::string at = row + ".samples[" + _N(s) + "]";
            if (!_PathId(sample.samplePath, _AnyPath, at, "sample_path") ||
                !_PathId(sample.activation,
                         sample.activationValid ? _Property : _Zero, at,
                         "activation") ||
                !_PathId(sample.points, sample.pointsValid ? _Property : _Zero,
                         at, "points") ||
                !_PathId(sample.pointsPath, _AnyPath, at, "points_path") ||
                !_PathId(sample.blendShape, _AnyPath, at, "blend_shape") ||
                !_Phase(sample.phase, at, "phase") ||
                !_Pool(sample.pointsValue, _f.vec3fArrays.size(), at,
                       "points_value") ||
                !_ReadPtr(sample.activationRead, int(InputTag::Float),
                          _Resolved, at, "activation_read")) {
                return false;
            }
            // A dense sample's points read through its slots.
            if (sample.pointsRead) {
                if (sample.blendShape != 0) {
                    return _Bad(at + ".points_read: on a sample with a blend "
                                     "shape");
                }
                if (!_ReadPtr(sample.pointsRead, int(InputTag::Vec3fArray),
                              _Resolved | _Raw, at, "points_read")) {
                    return false;
                }
                const std::vector<uint32_t> &walk = sample.pointsRead->walk;
                if (walk.empty() ||
                    _f.inputs[walk[0]].name() != sample.pointsPath) {
                    return _Bad(at + ".points_read: a read headed by "
                                     "points_path expected");
                }
            }
            // Offsets pair with indices, or, with no indices, run over
            // every point (UsdSkelBlendShape's dense form). A layout the
            // accumulation applies indexes only the points it counts.
            const bool dense =
                sample.indices.empty() &&
                uint64_t(sample.offsets.size()) == sample.pointCount;
            if (!dense && !_Size(sample.offsets.size(), sample.indices.size(),
                                 at, "offsets")) {
                return false;
            }
            if (sample.layoutValid) {
                for (size_t k = 0; k < sample.indices.size(); ++k) {
                    const int32_t index = sample.indices[k];
                    if (index < 0 || uint64_t(index) >= sample.pointCount) {
                        return _Bad(_At(at, "indices", long(k)) + ": " +
                                    std::to_string(index) +
                                    " outside the layout's " +
                                    _N(sample.pointCount) + " points");
                    }
                }
            }
        }
        return true;
    }

    bool _WeightObjects(const fb::RigExecWireDomainGeometry &g)
    {
        bool envelopeSeen = false;
        for (size_t i = 0; i < g.weightObjects.size(); ++i) {
            const fb::RigExecWireWeightObject &w = g.weightObjects[i];
            const std::string row = "geometry.weight_objects[" + _N(i) + "]";
            if (envelopeSeen && !w.envelopeOnly) {
                return _Bad(row + ": step-backed after an envelope-only "
                                  "entry");
            }
            envelopeSeen = envelopeSeen || w.envelopeOnly;
            if (!_PathId(w.path, _Prim, row, "path") ||
                !_PathId(w.type, _TokenOrZero, row, "type") ||
                !_PathId(w.representation, _TokenOrZero, row,
                         "representation") ||
                !_PathId(w.rangePolicy, _TokenOrZero, row, "range_policy") ||
                !_PathId(w.combineMode, _TokenOrZero, row, "combine_mode") ||
                !_PathId(w.planeAxis, _TokenOrZero, row, "plane_axis") ||
                !_PathId(w.planeBounds, _TokenOrZero, row, "plane_bounds") ||
                !_PathId(w.fieldPlaneAxis, _TokenOrZero, row,
                         "field_plane_axis") ||
                !_PathId(w.fieldPlaneBounds, _TokenOrZero, row,
                         "field_plane_bounds") ||
                !_PathIds(w.combineTargetPoints, _AnyPath, row,
                          "combine_target_points") ||
                !_PathIds(w.targetPoints, _AnyPath, row, "target_points") ||
                !_PathIds(w.samplePoints, _AnyPath, row, "sample_points") ||
                !_PathIds(w.curvePoints, _AnyPath, row, "curve_points") ||
                !_Size(w.combineTargetValid.size(),
                       w.combineTargetPoints.size(), row,
                       "combine_target_valid") ||
                !_Size(w.targetValid.size(), w.targetPoints.size(), row,
                       "target_valid") ||
                !_Size(w.sampleValid.size(), w.samplePoints.size(), row,
                       "sample_valid") ||
                !_Size(w.curveValid.size(), w.curvePoints.size(), row,
                       "curve_valid") ||
                !_Bools(w.combineTargetValid, row, "combine_target_valid") ||
                !_Bools(w.targetValid, row, "target_valid") ||
                !_Bools(w.sampleValid, row, "sample_valid") ||
                !_Bools(w.curveValid, row, "curve_valid") ||
                !_Index(w.providerSlot, _slots, true, row, "provider_slot")) {
                return false;
            }
            // The painted arrays and the weight field's points, as input slots:
            // typed, with pool defaults; the painted ones are the object's
            // own attributes. The field's attribute is the one the stage
            // resolves its relationship to, which the file does not hold.
            const std::tuple<int32_t, InputTag, const char *, const char *>
                slots[] = {{w.valuesSlot, InputTag::FloatArray, "values_slot",
                            SchemaAttrText::rigExecValues},
                           {w.indicesSlot, InputTag::IntArray, "indices_slot",
                            SchemaAttrText::rigExecIndices},
                           {w.fieldSamplesSlot, InputTag::Vec3fArray,
                            "field_samples_slot", nullptr},
                           {w.fieldCurveSlot, InputTag::Vec3fArray,
                            "field_curve_slot", nullptr}};
            for (const auto &[slot, tag, field, attribute] : slots) {
                if (!_InputSlotOf(slot, tag, row, field)) {
                    return false;
                }
                if (slot != -1 && attribute &&
                    !_SlotIs(slot, w.path, attribute)) {
                    return _Bad(_At(row, field) + ": slot " + _N(size_t(slot)) +
                                " is not the object's " + attribute + " input");
                }
            }
            for (const auto &entry :
                 {std::make_pair(w.fieldPlaneAxisSlot,
                                 SchemaAttrText::rigExecPlaneAxis),
                  std::make_pair(w.fieldPlaneBoundsSlot,
                                 SchemaAttrText::rigExecPlaneBounds)}) {
                const int32_t slot = entry.first;
                if (!_InputSlotOf(slot, InputTag::Token, row, entry.second))
                    return false;
                if (slot >= 0 && (!_SlotIs(slot, w.path, entry.second) ||
                                  (_f.inputs[size_t(slot)].flags() &
                                   uint8_t(fb::InputSlotFlags::Listed))))
                    return _Bad(row +
                                ": weight field token must be its private raw "
                                "attribute slot");
            }
            // Dependency order bounds the weight field's recursion.
            if (!_Index(w.base, _weights, true, row, "base") ||
                !_Indices(w.inputs, _weights, false, row, "inputs")) {
                return false;
            }
            const unsigned mode = w.envelopeOnly ? _Resolved : _Baked;
            const int f = int(InputTag::Float);
            const std::pair<const std::unique_ptr<RigExecWireInput> *,
                            const char *>
                reads[] = {
                    {&w.defaultWeight, "default_weight"},
                    {&w.driver, "driver"},
                    {&w.scale, "scale"},
                    {&w.bias, "bias"},
                    {&w.strength, "strength"},
                    {&w.invert, "invert"},
                    {&w.falloffMin, "falloff_min"},
                    {&w.falloffMax, "falloff_max"},
                    {&w.scaleXPos, "scale_x_pos"},
                    {&w.scaleYPos, "scale_y_pos"},
                    {&w.scaleZPos, "scale_z_pos"},
                    {&w.scaleXNeg, "scale_x_neg"},
                    {&w.scaleYNeg, "scale_y_neg"},
                    {&w.scaleZNeg, "scale_z_neg"},
                    {&w.scaleX, "scale_x"},
                    {&w.scaleY, "scale_y"},
                    {&w.scaleZ, "scale_z"},
                    {&w.extentU, "extent_u"},
                    {&w.extentV, "extent_v"},
                };
            for (const auto &read : reads) {
                if (!_ReadPtr(*read.first, f, mode, row, read.second)) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Path reads sorted strictly by (path, rest), each a static value, a
    /// live connection-following scalar read headed by its own attribute,
    /// or an array read headed by it: Raw or Resolved when live, Raw at
    /// rest, where it also holds the Default-time value of its type.
    bool _PathReads(const fb::RigExecWireDomainGeometry &g)
    {
        for (size_t i = 0; i < g.pathReads.size(); ++i) {
            const fb::RigExecWirePathRead &read = g.pathReads[i];
            const std::string row = "geometry.path_reads[" + _N(i) + "]";
            if (!_PathId(read.path, _Property, row, "path")) {
                return false;
            }
            if (i > 0) {
                const fb::RigExecWirePathRead &prev = g.pathReads[i - 1];
                if (std::make_pair(prev.path, prev.rest) >=
                    std::make_pair(read.path, read.rest)) {
                    return _Bad(row + ": not sorted strictly by (path, "
                                      "rest)");
                }
            }
            if (read.read && RigExecFormatIsArrayTag(read.read->tag)) {
                if (!_ArrayPathRead(read, row)) {
                    return false;
                }
                continue;
            }
            if (bool(read.value) == bool(read.read)) {
                return _Bad(row + ": holds both or neither of value and "
                                  "read");
            }
            if (read.read) {
                if (!_ReadPtr(read.read, _AnyTag, _Resolved, row, "read")) {
                    return false;
                }
                if (read.rest || read.read->walk.empty() ||
                    _f.inputs[read.read->walk[0]].name() != read.path) {
                    return _Bad(row + ".read: a live read headed by its "
                                      "own attribute expected");
                }
                continue;
            }
            if (read.headFallback) {
                return _Bad(row + ": head_fallback on a static value");
            }
            if (!_PathValue(*read.value, row + ".value")) {
                return false;
            }
        }
        return true;
    }

    bool _ArrayPathRead(const fb::RigExecWirePathRead &read,
                        const std::string &row)
    {
        if (!_ReadPtr(read.read, _AnyArrayTag, _Resolved | _Raw, row, "read")) {
            return false;
        }
        if (read.read->walk.empty() ||
            _f.inputs[read.read->walk[0]].name() != read.path) {
            return _Bad(row + ".read: an array read headed by its own "
                              "attribute expected");
        }
        if (read.headFallback) {
            return _Bad(row + ": head_fallback on an array read");
        }
        if (read.rest != bool(read.value)) {
            return _Bad(row + ": an array read holds a value exactly when "
                              "it reads at rest");
        }
        if (!read.rest) {
            return true;
        }
        if (read.read->mode != ReadMode::Raw) {
            return _Bad(row + ".read: an array read at rest is Raw");
        }
        if (!_PathValue(*read.value, row + ".value")) {
            return false;
        }
        if (read.value->tag != _PathArrayTag(read.read->tag)) {
            return _Bad(row + ".value: tag " + _N(size_t(read.value->tag)) +
                        " is not the read's " + _TagName(read.read->tag));
        }
        return true;
    }

    bool _PathValue(const fb::RigExecWirePathValue &value,
                    const std::string &row)
    {
        using Tag = fb::PathTag;
        if (value.tag > Tag::MAX) {
            return _Bad(row + ": tag out of range");
        }
        if (bool(value.matrix) != (value.tag == Tag::Matrix4d) ||
            bool(value.vec3d) != (value.tag == Tag::Vec3d) ||
            bool(value.vec3i) != (value.tag == Tag::Vec3i)) {
            return _Bad(row + ": its members do not match its tag");
        }
        size_t pool = 0;
        switch (value.tag) {
        case Tag::IntArray:
            pool = _f.intArrays.size();
            break;
        case Tag::FloatArray:
            pool = _f.floatArrays.size();
            break;
        case Tag::Vec2fArray:
            pool = _f.vec2fArrays.size();
            break;
        case Tag::Vec3fArray:
            pool = _f.vec3fArrays.size();
            break;
        case Tag::DoubleArray:
            pool = _f.doubleArrays.size();
            break;
        default:
            break;
        }
        if (pool != 0) {
            if (value.bits != 0) {
                return _Bad(row + ": bits on an array value");
            }
            return _Pool(value.array, pool, row, "array");
        }
        if (value.array != 0) {
            return _Bad(row + ": an array id on a scalar value");
        }
        switch (value.tag) {
        case Tag::Bool:
            return value.bits <= 1 ? true : _Bad(row + ": bool bits");
        case Tag::Int:
        case Tag::Float:
            return (value.bits >> 32) == 0 ? true : _Bad(row + ": 32-bit bits");
        case Tag::Token:
            return (value.bits >> 32) == 0 ? _PathId(uint32_t(value.bits),
                                                     _TokenOrZero, row, "bits")
                                           : _Bad(row + ": token bits");
        case Tag::Double:
            return true;
        default:
            return value.bits == 0 ? true
                                   : _Bad(row + ": bits its tag does not "
                                                "use");
        }
    }

    // ---------------------------------------------------- phase bindings

    /// What a phased read was bound to at bake, against the steps that
    /// evaluate and read it: frame records and their FrameMatrix steps, the
    /// record lists an AtPrim transform phase folds, and the chain versions
    /// a phased point read or blend sample reads. A reader declares what
    /// it reads, so the step graph's producer check orders it after the
    /// writer. A record's PoseFin version is ordered here instead: the step
    /// graph sees one PoseFin slot per provider, which all of the
    /// provider's versions share.
    bool _PhaseBindings()
    {
        return _PhaseSteps() && _FrameRecords() && _RevisionPhases();
    }

    /// Where a revision's phase tables sit: revision \p index of chain
    /// \p chain, or the revision of its derived target \p index.
    struct _RevisionRow {
        size_t chain = 0;
        size_t index = 0;
        bool derived = false;
    };

    std::string _RowText(const _RevisionRow &row) const
    {
        return "geometry.chains[" + _N(row.chain) +
               (row.derived ? "].derived[" + _N(row.index) + "].revision"
                            : "].revisions[" + _N(row.index) + "]");
    }

    /// "step N (<label>)" when \p step names a step, else \p row's text.
    std::string _ReaderName(int64_t step, const _RevisionRow &row) const
    {
        return step >= 0 ? _StepName(size_t(step)) : _RowText(row);
    }

    /// The path of provider slot \p slot, which is in range.
    std::string _SlotText(size_t slot) const
    {
        return RigExecFormatPathText(_f, _f.slotMeta->paths[slot]);
    }

    // Record only reads reconstructed from validated body fields, never extra declarations.
    bool _BodyRead(size_t step, fb::SlotDomain domain, uint64_t slot)
    {
        if (!_Declares(step, domain, slot))
            return false;
        _bodyReads[step].emplace(domain, uint32_t(slot));
        return true;
    }

    /// Whether step \p step samples chain \p c's base: reads its input and
    /// writes ChainBase, as an op step running the chain-inputs body does.
    bool _SamplesBase(size_t step, uint32_t c)
    {
        for (const fb::SlotRange &range : _f.steps[step].writes)
            if (range.domain() == fb::SlotDomain::ChainBase &&
                range.begin() <= c && c < range.end())
                return _BodyRead(step, fb::SlotDomain::ChainInput, c);
        return false;
    }

    /// Whether step \p step declares a read of slot \p slot of \p domain.
    bool _Declares(size_t step, fb::SlotDomain domain, uint64_t slot) const
    {
        for (const fb::SlotRange &range : _f.steps[step].reads) {
            if (range.domain() == domain && range.begin() <= slot &&
                slot < range.end()) {
                return true;
            }
        }
        return false;
    }

    /// The steps the phase tables name, met in index order: each frame
    /// record's one FrameMatrix step, which writes that record's slot of
    /// FrameMatrix and nothing else, while no other step writes the domain;
    /// each commit's first and last step; and the op chain head of each
    /// revision.
    bool _PhaseSteps()
    {
        const fb::RigExecWireDomainPose &p = *_f.pose;
        const size_t records = p.frameRecords.size();
        _played.clear();
        _played.reserve(_steps);
        for (size_t s = 0; s < _steps; ++s) {
            _played.push_back(s);
        }
        _playAt.assign(_steps, 0);
        for (size_t k = 0; k < _played.size(); ++k) {
            _playAt[_played[k]] = k;
        }
        _recordStep.assign(records, -1);
        _commitFirst.assign(p.commits.size(), -1);
        _commitLast.assign(p.commits.size(), -1);
        _staticStep.assign(_revisions, -1);
        for (const size_t i : _played) {
            const fb::RigExecWireStep &step = _f.steps[i];
            if (const int64_t record = _FrameRecordOf(step); record >= 0) {
                if (!_Has(p.frameRecords, record)) {
                    return _Bad(_StepName(i) + " names frame record " +
                                std::to_string(record) + " of " + _N(records));
                }
                const size_t o = size_t(record);
                if (_recordStep[o] >= 0) {
                    return _Bad(_StepName(i) +
                                " evaluates the same frame record as " +
                                _StepName(size_t(_recordStep[o])));
                }
                _recordStep[o] = int64_t(i);
                if (step.writes.size() != 1 ||
                    step.writes[0].domain() != fb::SlotDomain::FrameMatrix ||
                    step.writes[0].begin() != o ||
                    step.writes[0].end() != o + 1) {
                    return _Bad(_StepName(i) +
                                " writes other than "
                                "FrameMatrix[" +
                                _N(o) + "]");
                }
                continue;
            }
            for (const fb::SlotRange &range : step.writes) {
                if (range.domain() == fb::SlotDomain::FrameMatrix) {
                    return _Bad(_StepName(i) +
                                " writes FrameMatrix, which only a "
                                "FrameMatrix step writes");
                }
            }
            const auto first = [i](std::vector<int64_t> *table,
                                   int32_t object) {
                if (_Has(*table, object) && (*table)[size_t(object)] < 0) {
                    (*table)[size_t(object)] = int64_t(i);
                }
            };
            if (const int64_t w = _CommitOf(step);
                w >= 0 && _Has(_commitLast, w)) {
                first(&_commitFirst, int32_t(w));
                _commitLast[size_t(w)] = int64_t(i);
            }
        }
        // An op chain's head reads its member revisions' phased points.
        const fb::RigExecWireOpGraph *graph = _f.opGraph.get();
        for (const size_t i : _played) {
            const fb::RigExecWireStep &step = _f.steps[i];
            if (!graph || step.kind != fb::StepKind::OpChainHead ||
                !_Has(graph->chains, step.object) ||
                !graph->chains[size_t(step.object)])
                continue;
            const auto &members = graph->chains[size_t(step.object)]->members;
            for (const auto &output : graph->hostOutputs)
                if (output && output->target == 4 &&
                    std::find(members.begin(), members.end(), output->node) !=
                        members.end() &&
                    _Has(_staticStep, output->object) &&
                    _staticStep[size_t(output->object)] < 0)
                    _staticStep[size_t(output->object)] = int64_t(i);
        }
        return true;
    }

    /// Each frame record: in range; a constraint's names a target and
    /// position -1, a solver's target -1 and the position of its provider
    /// in the commit's slots; evaluated by its FrameMatrix step, which reads
    /// the provider's PoseFin slot and the commit's table and runs after
    /// the step that writes the record's version and after the commit's
    /// first step, which writes the table. As the program's own check, a
    /// version below the slot count is that slot's compose and every other
    /// one a commit's write-back, written by the commit's last step.
    bool _FrameRecords()
    {
        const fb::RigExecWireDomainPose &p = *_f.pose;
        if (p.frameRecords.empty()) {
            return true;
        }
        for (size_t r = 0; r < p.frameRecords.size(); ++r) {
            const fb::FrameRecord &record = p.frameRecords[r];
            if (_recordStep[r] < 0) {
                // No step to name: the record's own row, then the missing
                // step.
                const std::string row = "pose.frame_records[" + _N(r) + "]";
                if (!_Index(int64_t(record.slot()), _slots, false, row,
                            "slot") ||
                    !_Index(int64_t(record.commit()), p.commits.size(), false,
                            row, "commit") ||
                    !_Index(int64_t(record.version()), size_t(_finPool), false,
                            row, "version") ||
                    !_PathId(record.moverLabel(), _AnyPath, row,
                             "mover_label")) {
                    return false;
                }
                return _Bad("frame record " + _N(r) + " of " +
                            _SlotText(record.slot()) + " after " +
                            RigExecFormatPathText(_f, record.moverLabel()) +
                            " has no FrameMatrix step");
            }
            // Named only on a violation: this runs over every record at
            // each Open.
            const size_t reader = size_t(_recordStep[r]);
            const auto step = [this, reader] { return _StepName(reader); };
            if (record.slot() >= _slots) {
                return _Bad(step() + " names slot " + _N(record.slot()) +
                            " of " + _N(_slots));
            }
            if (record.commit() >= p.commits.size()) {
                return _Bad(step() + " names commit " + _N(record.commit()) +
                            " of " + _N(p.commits.size()));
            }
            if (uint64_t(record.version()) >= _finPool) {
                return _Bad(step() + " is bound to PoseFin version " +
                            _N(record.version()) + ", which no step writes");
            }
            // Every other id names a prim, property or token (_Paths), so
            // the range is the whole of the label's rule.
            if (record.moverLabel() >= _f.paths.size()) {
                return _Bad(step() + " names mover label path id " +
                            _N(record.moverLabel()) + " of " +
                            _N(_f.paths.size()));
            }
            if (!p.commits[record.commit()].solverOutput) {
                if (record.target() < 0 || record.position() != -1) {
                    return _Bad(
                        step() + " records commit " + _N(record.commit()) +
                        ", a constraint's, at target " +
                        std::to_string(record.target()) + " and position " +
                        std::to_string(record.position()) +
                        "; a constraint's record has a target and "
                        "position -1");
                }
            } else if (record.target() != -1) {
                return _Bad(step() + " records commit " + _N(record.commit()) +
                            ", a solver's, at target " +
                            std::to_string(record.target()) +
                            "; a solver's record has target -1");
            }
        }

        // Which step writes each PoseFin version, and of which slot. One
        // writer per version.
        std::vector<int64_t> writer(size_t(_finPool), -1);
        std::vector<int64_t> slotOf(size_t(_finPool), -1);
        const auto write = [&](uint64_t entry, size_t step, int64_t slot) {
            if (writer[entry] >= 0) {
                return _Bad(_StepName(step) + " writes PoseFin version " +
                            _N(entry) + ", which " +
                            _StepName(size_t(writer[entry])) + " writes too");
            }
            writer[entry] = int64_t(step);
            slotOf[entry] = slot;
            return true;
        };
        for (const size_t i : _played) {
            const fb::RigExecWireStep &step = _f.steps[i];
            const int64_t composeGroup = _ComposeGroupOf(step);
            if (composeGroup < 0 || !_Has(p.composeGroups, composeGroup)) {
                continue;
            }
            const fb::RigExecWireComposeGroup &group =
                p.composeGroups[size_t(composeGroup)];
            for (int32_t slot = group.begin; slot < group.end; ++slot) {
                if (!write(uint64_t(slot), i, slot)) {
                    return false;
                }
            }
        }
        for (size_t w = 0; w < p.commits.size(); ++w) {
            const fb::RigExecWireCommit &commit = p.commits[w];
            if (_commitLast[w] < 0) {
                continue;
            }
            const size_t last = size_t(_commitLast[w]);
            // Each entry is inside the pool (_Commits).
            for (size_t k = 0; k < commit.slots.size(); ++k) {
                if (!write(commit.slotWrites[k], last, commit.slots[k])) {
                    return false;
                }
            }
            for (size_t k = 0; k < commit.propagate.size(); ++k) {
                if (!write(commit.descendantWrites[k], last,
                           commit.propagate[k].first)) {
                    return false;
                }
            }
        }

        for (size_t r = 0; r < p.frameRecords.size(); ++r) {
            const fb::FrameRecord &record = p.frameRecords[r];
            const size_t reader = size_t(_recordStep[r]);
            const auto step = [this, reader] { return _StepName(reader); };
            const uint32_t version = record.version();
            const int64_t by = writer[version];
            if (by < 0 || _playAt[size_t(by)] >= _playAt[reader]) {
                std::string line =
                    step() + " is bound to PoseFin version " + _N(version);
                if (slotOf[version] >= 0) {
                    line += " of " + _SlotText(size_t(slotOf[version]));
                }
                return _Bad(line + (by < 0
                                        ? std::string(", which no step "
                                                      "writes")
                                        : ", which " + _StepName(size_t(by)) +
                                              " writes at or after it"));
            }
            if (slotOf[version] != int64_t(record.slot())) {
                return _Bad(step() + " is bound to PoseFin version " +
                            _N(version) + " of " +
                            _SlotText(size_t(slotOf[version])) +
                            ", not of the provider it records");
            }
            const fb::RigExecWireCommit &commit = p.commits[record.commit()];
            if (commit.solverOutput &&
                (!_Has(commit.slots, record.position()) ||
                 commit.slots[size_t(record.position())] !=
                     int32_t(record.slot()))) {
                return _Bad(step() + " reads position " +
                            std::to_string(record.position()) + " of commit " +
                            _N(record.commit()) +
                            ", which is not the provider it records");
            }
            const int64_t head = _commitFirst[record.commit()];
            if (head < 0 || _playAt[size_t(head)] >= _playAt[reader]) {
                return _Bad(step() + " reads the exit of commit " +
                            _N(record.commit()) + ", which " +
                            (head < 0 ? std::string("no step writes")
                                      : _StepName(size_t(head)) +
                                            " writes at or after it"));
            }
            if (!_BodyRead(reader, fb::SlotDomain::PoseFin, record.version())) {
                return _Bad(step() + " does not declare PoseFin[" +
                            _N(record.version()) + "]");
            }
            if (!_BodyRead(reader, fb::SlotDomain::CommitTable,
                           record.commit())) {
                return _Bad(step() + " does not declare CommitTable[" +
                            _N(record.commit()) + "]");
            }
        }
        return true;
    }

    /// The phase tables of every revision, main ones then derived ones,
    /// chain-major as their ids.
    bool _RevisionPhases()
    {
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        size_t id = 0;
        for (size_t c = 0; c < _chains; ++c) {
            const fb::RigExecWireChain &chain = g.chains[c];
            for (size_t r = 0; r < chain.revisions.size(); ++r, ++id) {
                if (!_RevisionTables(chain.revisions[r], _staticStep[id],
                                     _staticStep[id], "OpChainHead",
                                     "OpChainHead", {c, r, false})) {
                    return false;
                }
            }
        }
        id = 0;
        for (size_t c = 0; c < _chains; ++c) {
            const fb::RigExecWireChain &chain = g.chains[c];
            for (size_t d = 0; d < chain.derived.size(); ++d, ++id) {
                if (!_RevisionTables(*chain.derived[d].revision, -1, -1,
                                     "Derived", "Derived", {c, d, true})) {
                    return false;
                }
            }
        }
        return true;
    }

    /// One revision's frame-record lists and point bindings: the lists only
    /// under an AtPrim transform phase, the influence lists one per
    /// influence slot, every record in range and of the provider it stands
    /// for; one point binding per phased input, naming that input and its
    /// phase; a binding on exactly the dense blend samples with a non-base
    /// phase, naming the sample's points and phase; every candidate in
    /// range. \p fold and \p reader are the first steps of \p foldKind and
    /// \p readerKind that read them, which name the refusals.
    bool _RevisionTables(const fb::RigExecWireRevision &r, int64_t fold,
                         int64_t reader, const char *foldKind,
                         const char *readerKind, const _RevisionRow &row)
    {
        const fb::RigExecWireDomainPose &p = *_f.pose;
        const fb::RigExecWireRevisionBinding &b = *r.binding;
        // The names below are composed only for a violation: this runs over
        // every revision, binding and blend sample at each Open.
        const auto folder = [&] { return _ReaderName(fold, row); };
        const bool records =
            !r.transformRecords.empty() || !r.influenceRecords.empty();
        if (records &&
            b.transformPhase.kind != uint8_t(fb::ReadPhaseKind::AtPrim)) {
            return _Bad(folder() + " holds frame records for a transform "
                                   "phase that is not AtPrim");
        }
        if (!r.influenceRecords.empty() &&
            r.influenceRecords.size() != r.influenceSlots.size()) {
            return _Bad(folder() + " holds " + _N(r.influenceRecords.size()) +
                        " influence record lists for " +
                        _N(r.influenceSlots.size()) + " influence slots");
        }
        // Record \p k of the transform's list (\p influence -1) or of
        // influence \p influence's, whose provider is slot \p slot (-1:
        // none).
        const auto listed = [&](uint32_t k, int64_t slot, int64_t influence) {
            if (k >= p.frameRecords.size()) {
                return _Bad(folder() + " reads frame record " + _N(k) + " of " +
                            _N(p.frameRecords.size()));
            }
            const uint32_t provider = p.frameRecords[k].slot();
            if (int64_t(provider) != slot) {
                return _Bad(folder() + " reads frame record " + _N(k) + " of " +
                            _SlotText(provider) + " for " +
                            (influence < 0
                                 ? std::string("its transform")
                                 : "influence " + _N(size_t(influence))) +
                            ", whose provider is " +
                            (slot >= 0 ? _SlotText(size_t(slot))
                                       : std::string("no slot")));
            }
            return true;
        };
        for (const uint32_t k : r.transformRecords) {
            if (!listed(k, r.transformSlot, -1)) {
                return false;
            }
        }
        for (size_t i = 0; i < r.influenceRecords.size(); ++i) {
            for (const uint32_t k : r.influenceRecords[i].v) {
                if (!listed(k, r.influenceSlots[i], int64_t(i))) {
                    return false;
                }
            }
        }
        if (records && fold < 0 && !row.derived && !RigExecFormatRunsAsOps(r)) {
            return _Bad(_RowText(row) + ": frame records with no " +
                        std::string(foldKind) + " step to read them");
        }

        const auto who = [&] { return _ReaderName(reader, row); };
        if (r.pointBindings.size() != b.phaseInputs.size()) {
            return _Bad(who() + " holds " + _N(r.pointBindings.size()) +
                        " point bindings for " + _N(b.phaseInputs.size()) +
                        " phased inputs");
        }
        bool bound = !r.pointBindings.empty();
        for (size_t i = 0; i < r.pointBindings.size(); ++i) {
            const RigExecWirePointsBinding &binding = r.pointBindings[i];
            const auto input = [&] {
                return RigExecFormatPathText(_f, binding.inputPath);
            };
            if (binding.inputPath != b.phaseInputs[i]) {
                return _Bad(who() + " binds " + input() + " for phased input " +
                            _N(i) + ", which is " +
                            RigExecFormatPathText(_f, b.phaseInputs[i]));
            }
            if (binding.phase.kind != b.phases[i].kind ||
                binding.phase.prim != b.phases[i].prim) {
                return _Bad(who() + " binds " + input() +
                            " at a phase other than the one it declares");
            }
            if (!_Candidates(binding, who, input)) {
                return false;
            }
        }
        for (size_t ch = 0; ch < r.blendChannels.size(); ++ch) {
            const fb::RigExecWireBlendChannel &channel = r.blendChannels[ch];
            for (size_t s = 0; s < channel.samples.size(); ++s) {
                const fb::RigExecWireBlendSample &sample = channel.samples[s];
                const auto at = [&] {
                    return "blend_channels[" + _N(ch) + "].samples[" + _N(s) +
                           "]";
                };
                const bool phased =
                    sample.blendShape == 0 &&
                    sample.phase.kind != uint8_t(fb::ReadPhaseKind::Base);
                if (!sample.pointBinding) {
                    if (phased) {
                        return _Bad(who() + " leaves " + at() +
                                    " unbound, "
                                    "though it reads phased points");
                    }
                    continue;
                }
                if (!phased) {
                    return _Bad(who() + " binds " + at() +
                                ", which reads no phased points");
                }
                const RigExecWirePointsBinding &binding = *sample.pointBinding;
                const auto input = [&] {
                    return RigExecFormatPathText(_f, binding.inputPath);
                };
                if (binding.inputPath != sample.pointsPath) {
                    return _Bad(who() + " binds " + at() + " to " + input() +
                                ", not to its points " +
                                RigExecFormatPathText(_f, sample.pointsPath));
                }
                if (binding.phase.kind != sample.phase.kind ||
                    binding.phase.prim != sample.phase.prim) {
                    return _Bad(who() + " binds " + at() +
                                " at a phase other than its own");
                }
                if (binding.diagnoseMiss) {
                    return _Bad(who() + " binds " + at() +
                                " with a miss diagnostic, which a blend "
                                "sample never emits");
                }
                if (!_Candidates(binding, who, input)) {
                    return false;
                }
                bound = true;
            }
        }
        if (bound && reader < 0 && !row.derived) {
            return _Bad(_RowText(row) + ": point bindings with no " +
                        std::string(readerKind) + " step to read them");
        }
        return true;
    }

    /// Every candidate of \p binding a chain of the file and a version of
    /// it, 0 the authored base to the revision count; a final read one
    /// candidate, the chain's published points at its last version. \p who
    /// and \p input compose the reader's and the input's names for a
    /// refusal.
    template <class Who, class Input>
    bool _Candidates(const RigExecWirePointsBinding &binding, const Who &who,
                     const Input &input)
    {
        const auto &chains = _f.geometry->chains;
        for (const fb::PointVersion &candidate : binding.candidates) {
            const int32_t c = candidate.chain();
            const int32_t v = candidate.version();
            if (!_Has(chains, c)) {
                return _Bad(who() + " binds " + input() + " to chain " +
                            std::to_string(c) + " of " + _N(_chains));
            }
            const size_t last = chains[size_t(c)].revisions.size();
            if (v < 0 || uint64_t(v) > last) {
                return _Bad(who() + " binds " + input() + " to version " +
                            std::to_string(v) + " of chain " +
                            std::to_string(c) +
                            (v < 0 ? std::string(", which is no version")
                                   : ", past its last version " + _N(last)));
            }
        }
        if (!binding.finalRead) {
            return true;
        }
        if (binding.candidates.size() != 1) {
            return _Bad(who() + " binds " + input() + " as a final read of " +
                        _N(binding.candidates.size()) +
                        " candidates; a final read has one");
        }
        const fb::PointVersion &only = binding.candidates[0];
        const size_t last = chains[size_t(only.chain())].revisions.size();
        if (uint64_t(only.version()) != last) {
            return _Bad(who() + " binds " + input() +
                        " as a final read of version " +
                        std::to_string(only.version()) + " of chain " +
                        std::to_string(only.chain()) +
                        ", not its last version " + _N(last));
        }
        return true;
    }

    /// The slots version \p version of chain \p c is read through, group by
    /// group: each group's last writer's RevisionOut slot, or the chain
    /// base, as an op chain member reads its own chain's version. False for
    /// a chain without groups.
    bool _GroupReads(uint64_t c, uint32_t version,
                     std::vector<std::pair<fb::SlotDomain, uint64_t>> *out)
    {
        if (c >= _groupWritten.size() || _groupWritten[c].empty() ||
            version > _groupWritten[c].size())
            return false;
        const fb::RigExecWireDomainGeometry &g = *_f.geometry;
        const std::vector<std::vector<char>> &written = _groupWritten[c];
        for (size_t k = 0; k < written[0].size(); ++k) {
            int writer = -1;
            for (size_t q = version; q > 0 && writer < 0; --q)
                if (k < written[q - 1].size() && written[q - 1][k])
                    writer = int(q - 1);
            if (writer < 0) {
                out->emplace_back(fb::SlotDomain::ChainBase, c);
                continue;
            }
            const uint64_t id =
                uint64_t(g.chainRevisionBegin[c]) + uint64_t(writer);
            const fb::RigExecWireRevision &revision =
                g.chains[c].revisions[size_t(writer)];
            out->emplace_back(fb::SlotDomain::RevisionOut,
                              uint64_t(g.revisionChunkBase[id]) +
                                  (RigExecFormatIsRangeRevision(revision)
                                       ? k
                                       : revision.chunks.size() + k));
        }
        return true;
    }

    /// Step \p step reads version \p version of chain \p c through its
    /// groups (_GroupReads).
    bool _DeclaresGroups(size_t step, uint64_t c, uint32_t version)
    {
        std::vector<std::pair<fb::SlotDomain, uint64_t>> slots;
        if (!_GroupReads(c, version, &slots))
            return false;
        for (const auto &[domain, slot] : slots)
            if (!_BodyRead(step, domain, slot))
                return false;
        return true;
    }

    // --------------------------------------------------- property chains

    bool _PropertyChains()
    {
        for (size_t c = 0; c < _f.propertyChains.size(); ++c) {
            const fb::RigExecWirePropertyChain &chain = _f.propertyChains[c];
            const std::string row = "property_chains[" + _N(c) + "]";
            if (chain.valueType > fb::PropertyValueType::MAX ||
                chain.target >= _f.inputs.size() ||
                _f.inputs[chain.target].chain() != int32_t(c)) {
                return _Bad(row + ": malformed value type or target");
            }
            if (_f.inputs[chain.target].type() !=
                _ChainTargetTag(chain.valueType)) {
                return _Bad(row + ": target slot " + _N(chain.target) +
                            " has tag " +
                            _N(size_t(_f.inputs[chain.target].type())) +
                            ", not its value type's " +
                            _N(size_t(_ChainTargetTag(chain.valueType))));
            }
            const InputTag tag = _ChainReadTag(chain.valueType);
            const bool scalar = _IsScalar(chain.valueType);
            for (size_t r = 0; r < chain.revisions.size(); ++r) {
                const fb::RigExecWirePropertyRevision &revision =
                    chain.revisions[r];
                const std::string at = row + ".revisions[" + _N(r) + "]";
                if (revision.op > fb::PropertyOp::MAX) {
                    return _Bad(at + ": op out of range");
                }
                if (!_PathId(revision.mover, _PrimOrZero, at, "mover") ||
                    !_Index(revision.envelope, _weights, true, at,
                            "envelope")) {
                    return false;
                }
                // _PinnedRead: Pinned over at most the attribute itself, or
                // Resolved over a connection's walk.
                const unsigned modes = _Pinned | _Resolved;
                if (!_ReadPtr(revision.enabled, int(InputTag::Bool), modes, at,
                              "enabled") ||
                    !_ReadPtr(revision.defaultWeight, int(InputTag::Float),
                              modes, at, "default_weight") ||
                    !_ReadPtr(revision.value, int(tag), modes, at, "value") ||
                    !_ReadPtr(revision.min, int(tag), modes, at,
                              SchemaValueText::min) ||
                    !_ReadPtr(revision.max, int(tag), modes, at,
                              SchemaValueText::max)) {
                    return false;
                }
                for (const auto *input :
                     {revision.enabled.get(), revision.defaultWeight.get(),
                      revision.value.get(), revision.min.get(),
                      revision.max.get()}) {
                    if (input->mode == ReadMode::Pinned &&
                        input->walk.size() > 1) {
                        return _Bad(at + ": a Pinned read walks more than "
                                         "its own attribute");
                    }
                }
                if (chain.valueType == fb::PropertyValueType::Matrix4d &&
                    (!revision.min->walk.empty() ||
                     !revision.max->walk.empty())) {
                    return _Bad(at + ": a matrix chain's min and max read "
                                     "nothing");
                }
                if (!(scalar && revision.op == fb::PropertyOp::Curve) &&
                    (!revision.keys.empty() || !revision.tangents.empty())) {
                    return _Bad(at + ": keys or tangents on a revision "
                                     "that is not a scalar curve");
                }
                const bool path = revision.op == fb::PropertyOp::Path;
                if ((revision.op == fb::PropertyOp::Quantize || path) &&
                    !scalar) {
                    return _Bad(at + ": quantize or path on a revision "
                                     "that is not scalar");
                }
                if (!path &&
                    (revision.pathPoints != -1 || revision.pathValid)) {
                    return _Bad(at + ": path settings on a revision that is "
                                     "not a path");
                }
                if (path &&
                    (revision.pathBasis > fb::PathBasis::MAX ||
                     revision.pathComponent > fb::PathComponent::MAX ||
                     revision.pathPoints < -1 ||
                     (revision.pathPoints >= 0 &&
                      (size_t(revision.pathPoints) >= _f.inputs.size() ||
                       _f.inputs[size_t(revision.pathPoints)].type() !=
                           InputTag::Vec3fArray)) ||
                     (revision.pathValid && revision.pathPoints < 0))) {
                    return _Bad(at + ": malformed path settings or points "
                                     "slot");
                }
            }
        }
        for (size_t k = 0; k < _f.phasedConsumers.size(); ++k) {
            const fb::RigExecWirePhasedConsumer &phased = _f.phasedConsumers[k];
            const std::string row = "phased_consumers[" + _N(k) + "]";
            if (phased.chain >= _f.propertyChains.size() ||
                (k > 0 && phased.chain < _f.phasedConsumers[k - 1].chain) ||
                phased.consumer >= _f.inputs.size() ||
                _f.inputs[phased.consumer].phased() != int32_t(k) ||
                phased.consumerType > fb::PropertyValueType::MAX) {
                return _Bad(row + ": malformed");
            }
            const fb::RigExecWirePropertyChain &chain =
                _f.propertyChains[phased.chain];
            if ((phased.consumerType != chain.valueType &&
                 !(_IsScalar(phased.consumerType) &&
                   _IsScalar(chain.valueType))) ||
                phased.applied > chain.revisions.size()) {
                return _Bad(row + ": does not fit its chain");
            }
            // The consumer first, then the walk's attributes short of the
            // target.
            bool hops =
                !phased.hops.empty() && phased.hops[0] == phased.consumer;
            for (uint32_t hop : phased.hops) {
                hops = hops && hop < _f.inputs.size() && hop != chain.target;
            }
            if (!hops) {
                return _Bad(row + ": malformed hops");
            }
            for (size_t j = 0; j < phased.hops.size(); ++j) {
                if (RigExecFormatIsArrayTag(_f.inputs[phased.hops[j]].type())) {
                    return _Bad(_At(row, "hops", long(j)) + ": slot " +
                                _N(phased.hops[j]) + " is an array input");
                }
            }
        }
        return true;
    }

    // --------------------------------------------------- external movers

    bool _External()
    {
        const auto &chains = _f.geometry->chains;
        for (size_t c = 0; c < chains.size(); ++c) {
            for (size_t r = 0; r < chains[c].revisions.size(); ++r) {
                if (chains[c].revisions[r].op ==
                        uint8_t(fb::RevisionOp::External) &&
                    !chains[c].revisions[r].rangeRole) {
                    return _Bad("geometry.chains[" + _N(c) + "].revisions[" +
                                _N(r) +
                                "]: a plugin mover that runs as no op node");
                }
            }
        }
        return true;
    }

    /// Baked override numbers: each used by exactly one read, together
    /// covering [0, override_count).
    bool _Overrides()
    {
        std::sort(_overrideUses.begin(), _overrideUses.end());
        if (_overrideUses.size() != _overrideCount) {
            return _Bad("pose.override_count is " + _N(_overrideCount) +
                        " but " + _N(_overrideUses.size()) +
                        " reads carry override numbers");
        }
        for (size_t k = 0; k < _overrideUses.size(); ++k) {
            if (_overrideUses[k] != k) {
                return _Bad("override number " + _N(k) +
                            " is held by no read or by two");
            }
        }
        return true;
    }

    bool _Presentation()
    {
        if (_f.presentation.empty()) {
            return true;
        }
        const size_t size = _f.presentation.size();
        if (size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
            return _Bad("presentation is past the FlatBuffers size limit");
        }
        if (!_Budget(_f.presentation.data(), size)
                 .Root(fb::PresentationTypeTable())) {
            return _Bad("presentation's objects do not fit its bytes "
                        "(shared, overlapping or out of range)");
        }
        flatbuffers::Verifier verifier(_f.presentation.data(), size,
                                       _VerifierOptions(size));
        if (!fb::VerifyPresentationBuffer(verifier)) {
            return _Bad("presentation is not a valid REXP buffer");
        }
        return true;
    }

    bool _sourceBackedIndexed = false;
    std::unordered_set<const RigExecWireInput *> _sourceBackedOwners;
    std::vector<uint32_t> _bodyFinLast, _bodyBaseLast;
    std::set<uint32_t> _presentedFin;
    std::map<size_t, std::set<std::pair<fb::SlotDomain, uint32_t>>> _bodyReads;
    // _SpaceOp's index: host outputs storing a matrix, by op node.
    std::vector<std::vector<size_t>> _matrixStores;
    /// Per chain, RigExecFormatGroupWriters' tables (empty without groups).
    std::vector<std::vector<std::vector<char>>> _groupWritten;
    std::vector<std::vector<std::vector<int>>> _groupEntering;
    const RigExecWireFile &_f;
    std::vector<size_t> _propertyChainOf, _propertyPartOf;
    /// Per op node: the volume slot it places (-1 for none), whether its
    /// base placement, and the lookup its frame input reads (-1 for none).
    std::vector<int64_t> _placementSlot, _placementLookup;
    /// Per op node: the weight object whose packet it stores, or -1.
    std::vector<int64_t> _packetObject;
    /// Per op node: the weight field it weighs part of, and the field whose
    /// weights it stores; -1 for none.
    std::vector<int64_t> _fieldNode, _fieldStored;
    /// Per op node: the frame record whose matrix it stores, or -1.
    std::vector<int64_t> _frameRecordOf, _providerSlotOf;
    /// Per op node: the commit whose PoseCommit it runs, or -1.
    std::vector<int64_t> _commitNode;
    /// Per op node: the constraint commit whose mover it solves or whose
    /// delta it measures, or -1; and the commit whose mover it solves.
    std::vector<int64_t> _constraintNode, _constraintSolve;

    /// Whether \p w is a walk step committing a constraint.
    bool _ConstraintCommit(int64_t w) const
    {
        return _f.pose && _Has(_f.pose->commits, w) &&
               _Has(_f.pose->walkSteps, w) &&
               !_f.pose->walkSteps[size_t(w)].solverBatch &&
               _Has(_f.pose->constraints, _f.pose->walkSteps[size_t(w)].index);
    }

    /// Constraint commit \p w's constraint; \p w must pass
    /// _ConstraintCommit.
    const fb::RigExecWireConstraint &_ConstraintAt(int64_t w) const
    {
        return _f.pose
            ->constraints[size_t(_f.pose->walkSteps[size_t(w)].index)];
    }

    /// Whether host output target \p target stores a constraint node's
    /// result.
    static bool _ConstraintTarget(uint8_t target)
    {
        return (target >= 22 && target <= 24) || (target >= 42 && target <= 45);
    }

    /// Whether lookup source \p source reads a constraint commit's inputs.
    static bool _ConstraintLookup(uint8_t source)
    {
        return (source >= 19 && source <= 25) || source == 36 || source == 37;
    }

    /// The constraint commit a constraint op step solves, or -1; with
    /// \p delta, also the step measuring its delta.
    int64_t _ConstraintOf(const fb::RigExecWireStep &step,
                          bool delta = false) const
    {
        if (step.kind != fb::StepKind::OpNode || step.object < 0 ||
            size_t(step.object) >= _constraintNode.size())
            return -1;
        return delta ? _constraintNode[size_t(step.object)]
                     : _constraintSolve[size_t(step.object)];
    }
    /// Per op node: the slot whose avars its AvarInputs stores, or -1.
    std::vector<int64_t> _avarNode;
    /// Per op node: the space checkpoint whose switch frame it stores, or -1.
    std::vector<int64_t> _checkpointNode;
    /// Per op node: the pose interpolator whose weights it stores, or -1.
    std::vector<int64_t> _interpolatorNode;
    /// Per op node: the compose group whose rest it stores, or -1.
    std::vector<int64_t> _restNode;
    /// Per op node: the compose group whose ladder it stores, or -1.
    std::vector<int64_t> _ladderNode;
    /// Per op node: the compose group whose first pose it stores, or -1.
    std::vector<int64_t> _composeNode;

    /// Per op node: the solver whose frames it stores, or -1; and the
    /// solver it runs for: that one, or the one of the node it feeds.
    std::vector<int64_t> _solveNode, _solverOf, _derivedNode;

    /// The solver a solver's op node runs, or -1.
    int64_t _SolverOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _solverOf.size()
                   ? _solverOf[size_t(step.object)]
                   : -1;
    }
    /// The solver whose frames an op node stores, keeping its Solve
    /// identity; -1 otherwise.
    int64_t _SolveOf(const fb::RigExecWireStep &step) const
    {
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _solveNode.size()
                   ? _solveNode[size_t(step.object)]
                   : -1;
    }

    /// The commit a constraint or PoseCommit op step works on, or -1.
    int64_t _CommitOf(const fb::RigExecWireStep &step) const
    {
        if (_ConstraintOf(step) >= 0)
            return _ConstraintOf(step);
        return step.kind == fb::StepKind::OpNode && step.object >= 0 &&
                       size_t(step.object) < _commitNode.size()
                   ? _commitNode[size_t(step.object)]
                   : -1;
    }
    /// Per op node: the provider refresh it runs, or -1.
    std::vector<int64_t> _refreshOf;
    /// Per op node: the provider value producer whose answer it stores
    /// (host output 52), or -1.
    std::vector<int64_t> _answerOf;
    /// Per op node: the provider op whose result it stores (host output
    /// 28 or 29), or -1.
    std::vector<int64_t> _providerOpOf;
    std::vector<uint8_t> _placementBase;
    std::string _error;
    size_t _slots = 0;
    size_t _clusters = 0;
    size_t _steps = 0;
    size_t _chains = 0;
    size_t _revisions = 0;
    size_t _derived = 0;
    size_t _weights = 0;
    size_t _stepBacked = 0;
    uint32_t _overrideCount = 0;
    /// The PoseFin versions the commits size: version references are
    /// below it.
    uint64_t _finPool = 0;
    uint64_t _basePool = 0;
    std::vector<uint32_t> _overrideUses;
    std::vector<std::pair<const RigExecWireInput *, std::string>> _readUses;
    std::set<const RigExecWireInput *> _sampledLeafReads;
    std::set<const RigExecWireInput *> _boundWalkReads;
    std::map<const RigExecWireInput *, const std::vector<int32_t> *>
        _weightScalarContexts;
    /// Per path node: 0 for paths[0], else its parent's depth plus one.
    std::vector<uint32_t> _depth;
    /// The steps in playback order, and each step's position in it.
    std::vector<size_t> _played;
    std::vector<size_t> _playAt;
    /// Per frame record, commit, revision id and derived id: the step
    /// _PhaseSteps maps to it, or -1.
    std::vector<int64_t> _recordStep;
    std::vector<int64_t> _commitFirst;
    std::vector<int64_t> _commitLast;
    std::vector<int64_t> _staticStep;
};

} // namespace

bool
RigExecFormatValidate(const fb::RigExecWireFile &file, std::string *error)
{
    if (!RigExecManifestValidate(file, error))
        return false;
    return _Validator(file).Run(error);
}

size_t
RigExecFormatChainGroups(const fb::RigExecWireFile &file, size_t chain)
{
    if (!file.geometry || chain >= file.geometry->chains.size()) {
        return 0;
    }
    for (const fb::RigExecWireRevision &revision :
         file.geometry->chains[chain].revisions) {
        if (RigExecFormatIsRangeRevision(revision)) {
            return revision.chunks.size();
        }
    }
    return 0;
}

void
RigExecFormatGroupWriters(const fb::RigExecWireFile &file, size_t chain,
                          std::vector<std::vector<char>> *written,
                          std::vector<std::vector<int>> *enteringWriter)
{
    written->clear();
    enteringWriter->clear();
    const size_t groups = RigExecFormatChainGroups(file, chain);
    if (groups == 0) {
        return;
    }
    const fb::RigExecWireDomainGeometry &g = *file.geometry;
    const std::vector<fb::RigExecWireRevision> &revisions =
        g.chains[chain].revisions;
    const size_t count = revisions.size();
    written->assign(count, std::vector<char>(groups, 0));
    enteringWriter->assign(count, std::vector<int>(groups, -1));
    // The chain's revisions take flat ids from its chain_revision_begin.
    // Range-checked, so an unvalidated file only yields fewer written parts.
    if (chain < g.chainRevisionBegin.size() &&
        g.chainRevisionBegin[chain] >= 0) {
        const int64_t first = g.chainRevisionBegin[chain];
        // A range chain member stores the groups its writes name into the
        // revision its ChainGroup host output names.
        const fb::RigExecWireOpGraph *graph = file.opGraph.get();
        for (size_t i = 0; graph && i < graph->hostOutputs.size(); ++i) {
            const fb::RigExecWireOpHostOutput *output =
                graph->hostOutputs[i].get();
            const int64_t r = output ? int64_t(output->object) - first : -1;
            if (!output || output->target != 4 || r < 0 ||
                uint64_t(r) >= count ||
                !RigExecFormatIsRangeRevision(revisions[size_t(r)])) {
                continue;
            }
            for (const auto &chain : graph->chains) {
                const auto &members = chain->members;
                const auto member =
                    std::find(members.begin(), members.end(), output->node);
                if (member == members.end() ||
                    chain->bounds.size() != groups + 1) {
                    continue;
                }
                const size_t row = size_t(member - members.begin()) * groups;
                for (size_t k = 0; k < groups; ++k) {
                    if (chain->writes.empty() ||
                        (row + k < chain->writes.size() &&
                         chain->writes[row + k])) {
                        (*written)[size_t(r)][k] = 1;
                    }
                }
            }
        }
    }
    for (size_t k = 0; k < groups; ++k) {
        int last = -1;
        for (size_t r = 0; r < count; ++r) {
            (*enteringWriter)[r][k] = last;
            if ((*written)[r][k]) {
                last = int(r);
            }
        }
    }
}

namespace {

// The settings attributes format 21 adds, per op, in assembly order.
constexpr const char *_kDeltaMushSettings[] = {
    SchemaAttrText::inputsSmoothing,
    SchemaAttrText::inputsFrameTransport,
    SchemaAttrText::inputsSmoothWeights,
    SchemaAttrText::inputsEdges,
    SchemaAttrText::inputsOnlySmooth,
    SchemaAttrText::inputsComputationToTarget};
constexpr const char *_kLatticeSettings[] = {
    SchemaAttrText::rigExecEvaluation,
    SchemaAttrText::rigExecInterpolationU,
    SchemaAttrText::rigExecInterpolationV,
    SchemaAttrText::rigExecInterpolationW,
    SchemaAttrText::rigExecOrigin,
    SchemaAttrText::rigExecSpacing,
    SchemaAttrText::rigExecStrength,
    SchemaAttrText::rigExecMask,
    SchemaAttrText::rigExecCageMatrix,
    SchemaAttrText::rigExecTargetMatrix,
    SchemaAttrText::rigExecPointSpace};
constexpr const char *_kSurfaceSettings[] = {
    SchemaAttrText::rigExecSnapMode,      SchemaAttrText::rigExecOffset,
    SchemaAttrText::rigExecMask,          SchemaAttrText::rigExecTriangles,
    SchemaAttrText::rigExecSurfaceMatrix, SchemaAttrText::rigExecTargetMatrix,
    SchemaAttrText::rigExecPointSpace};

} // namespace

const char *const *
RigExecFormatExtendedSettingNames(uint8_t op, size_t *count)
{
    const auto list = [count](const auto &names) {
        *count = std::size(names);
        return static_cast<const char *const *>(names);
    };
    switch (fb::RevisionOp(op)) {
    case fb::RevisionOp::DeltaMush:
        return list(_kDeltaMushSettings);
    case fb::RevisionOp::Lattice:
        return list(_kLatticeSettings);
    case fb::RevisionOp::SurfaceProject:
        return list(_kSurfaceSettings);
    default:
        *count = 0;
        return nullptr;
    }
}

bool
RigExecFormatExtendedInfluencesValid(uint8_t op, size_t influences)
{
    switch (fb::RevisionOp(op)) {
    case fb::RevisionOp::DeltaMush:
        return influences <= 1;
    case fb::RevisionOp::Lattice:
    case fb::RevisionOp::SurfaceProject:
        return influences == 0 || influences == 2;
    default:
        return true;
    }
}

namespace {

std::string
_VersionRefusal(uint32_t version)
{
    return "unsupported .rigexec format version " + _N(version) +
           " (this reader reads " + _N(RigExecFormatVersion) + "); rebake";
}

/// Open after the identifier checks: copy, version probe, bounding walk,
/// verifier, unpack, validate.
bool
_OpenAligned(const uint8_t *bytes, size_t size,
             std::unique_ptr<fb::RigExecWireFile> *file, std::string *error)
{
    std::vector<_AlignedBlock> storage((size + 15) / 16);
    std::memcpy(storage.data(), bytes, size);
    const uint8_t *data = storage.data()->bytes;
    const flatbuffers::Verifier::Options options = _VerifierOptions(size);

    // The version first, from the root table alone, so a file of another
    // format version is named as such rather than as malformed.
    {
        flatbuffers::Verifier probe(data, size, options);
        const size_t root = probe.VerifyOffset<flatbuffers::uoffset_t>(0);
        const auto *table =
            reinterpret_cast<const flatbuffers::Table *>(data + root);
        if (root != 0 && table->VerifyTableStart(probe) &&
            table->VerifyField<uint32_t>(probe, fb::File::VT_FORMATVERSION,
                                         sizeof(uint32_t))) {
            const uint32_t version =
                table->GetField<uint32_t>(fb::File::VT_FORMATVERSION, 0);
            if (version != RigExecFormatVersion) {
                return _Fail(error, _VersionRefusal(version));
            }
        }
    }
    if (!_Budget(data, size).Root(fb::FileTypeTable())) {
        return _Fail(error, "malformed .rigexec: its objects do not fit its "
                            "bytes (shared, overlapping or out of range)");
    }
    flatbuffers::Verifier verifier(data, size, options);
    if (!fb::VerifyFileBuffer(verifier)) {
        return _Fail(error, "malformed .rigexec: the FlatBuffers verifier "
                            "refused it");
    }
    const fb::File *root = fb::GetFile(data);
    if (root->formatVersion() != RigExecFormatVersion) {
        return _Fail(error, _VersionRefusal(root->formatVersion()));
    }
    std::unique_ptr<fb::RigExecWireFile> unpacked(root->UnPack());
    std::string why;
    if (!RigExecManifestResolve(unpacked.get(), &why)) {
        return _Fail(error, "invalid .rigexec: " + why);
    }
    if (!RigExecFormatValidate(*unpacked, &why)) {
        return _Fail(error, "invalid .rigexec: " + why);
    }
    *file = std::move(unpacked);
    return true;
}

} // namespace

bool
RigExecFormatPropertyPart(const RigExecWireFile &file,
                          const RigExecWireStep &step, size_t *chain,
                          size_t *part)
{
    return step.kind == fb::StepKind::OpNode &&
           _PropertyNodeParts(file).Of(step.object, chain, part);
}

bool
RigExecFormatOpen(const uint8_t *bytes, size_t size,
                  std::unique_ptr<fb::RigExecWireFile> *file,
                  std::string *error)
{
    if (file) {
        file->reset();
    }
    if (!file) {
        return _Fail(error, "no file to open into");
    }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        if (!bytes || size < 8) {
            return _Fail(error, "not a .rigexec file (" + _N(size) + " bytes)");
        }
        transport::Buffer decoded;
        if (transport::IsEnvelope(bytes, size)) {
            if (!transport::Decode(bytes, size, &decoded, error))
                return false;
            bytes = decoded.data.get();
            size = decoded.size;
            if (size < 8)
                return _Fail(error,
                             "not a .rigexec file (decoded payload too short)");
            // Exactly one transport layer; raw identifier validation follows.
        }
        if (std::memcmp(bytes, RigExecFormatIdentifier, 4) == 0) {
            // "v4" names the FlatBuffer generation of the format, not
            // format_version.
            return _Fail(error,
                         "not a v4 .rigexec (old REXB container); rebake");
        }
        if (std::memcmp(bytes + 4, RigExecFormatIdentifier, 4) != 0) {
            return _Fail(error, "not a .rigexec file (file identifier is not "
                                "REXB)");
        }
        if (size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
            return _Fail(error, "malformed .rigexec: " + _N(size) +
                                    " bytes is past the FlatBuffers limit");
        }
        return _OpenAligned(bytes, size, file, error);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (const std::bad_alloc &) {
        file->reset();
        return _Fail(error, "cannot open .rigexec: out of memory");
    }
#endif
}

bool
RigExecFormatWrite(const fb::RigExecWireFile &file, std::vector<uint8_t> *bytes,
                   std::string *error)
{
    if (!bytes) {
        return _Fail(error, "no buffer to write into");
    }
    bytes->clear(); // Preserve the public clear-on-failure contract.
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        std::string why;
        if (!RigExecFormatValidate(file, &why)) {
            return _Fail(error, "invalid .rigexec: " + why);
        }
        // Every file written is the current format version.
        if (file.formatVersion != RigExecFormatVersion) {
            return _Fail(error, "invalid .rigexec: format_version is " +
                                    _N(file.formatVersion) +
                                    "; a writer writes " +
                                    _N(RigExecFormatVersion));
        }
        flatbuffers::FlatBufferBuilder builder(1u << 16);
        fb::FinishFileBuffer(builder, fb::File::Pack(builder, &file));
        if (builder.GetSize() >= FLATBUFFERS_MAX_BUFFER_SIZE)
            return _Fail(error,
                         "cannot write .rigexec: past the FlatBuffers limit");
        std::vector<uint8_t> candidate;
        if (!transport::Encode(builder.GetBufferPointer(), builder.GetSize(),
                               &candidate, error))
            return false;
        if (candidate.empty())
            candidate.assign(builder.GetBufferPointer(),
                             builder.GetBufferPointer() + builder.GetSize());
        bytes->swap(candidate);
        return true;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (const std::bad_alloc &) {
        return _Fail(error, "cannot write .rigexec: out of memory");
    }
#endif
}

std::string
RigExecFormatPathText(const fb::RigExecWireFile &file, uint32_t id)
{
    // Ancestors first: parent < id along every chain, so the walk ends.
    std::vector<uint32_t> chain;
    uint32_t at = id;
    while (at != 0 && at < file.paths.size() &&
           file.paths[at].kind() != PathKind::None) {
        chain.push_back(at);
        const fb::PathNode &node = file.paths[at];
        if (node.kind() == PathKind::Token || node.parent() >= at) {
            break;
        }
        at = node.parent();
    }
    std::string text;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const fb::PathNode &node = file.paths[*it];
        const std::string &name = node.name() < file.names.size()
                                      ? file.names[node.name()]
                                      : std::string();
        switch (node.kind()) {
        case PathKind::Prim:
            text += "/" + name;
            break;
        case PathKind::Property:
            text += "." + name;
            break;
        default:
            text += name;
            break;
        }
    }
    return text;
}

namespace {

/// RigExecBakedStepKindName.
const char *
_StepKindName(fb::StepKind kind)
{
    switch (kind) {
    case fb::StepKind::OpNode:
        return "OpNode";
    case fb::StepKind::OpChainHead:
        return "OpChainHead";
    case fb::StepKind::OpChainRange:
        return "OpChainRange";
    case fb::StepKind::OpChainTail:
        return "OpChainTail";
    }
    return "unknown";
}

/// The text after the kind: the path of the object \p step works on, in
/// StepLabel's words. False when an index is past its table.
bool
_StepObject(const RigExecWireFile &file, const fb::RigExecWireStep &step,
            std::string *out)
{
    const auto text = [&file](uint32_t id) {
        return RigExecFormatPathText(file, id);
    };
    const fb::RigExecWireSlotMeta *meta = file.slotMeta.get();
    const fb::RigExecWireDomainPose *pose = file.pose.get();
    const fb::RigExecWireDomainGeometry *geometry = file.geometry.get();
    const int32_t object = step.object;
    switch (step.kind) {
    case fb::StepKind::OpNode: {
        if (!file.opGraph || !_Has(file.opGraph->nodes, object))
            return false;
        // This node's host outputs, in table order: each rule below scans
        // them once, instead of the whole table.
        std::vector<const std::remove_reference_t<
            decltype(*file.opGraph->hostOutputs.front())> *>
            nodeOutputs;
        for (const auto &output : file.opGraph->hostOutputs)
            if (output && output->node == uint64_t(object))
                nodeOutputs.push_back(output.get());
        for (const auto *output : nodeOutputs) {
            if (!output || output->node != uint64_t(object))
                continue;
            if ((output->target == 7 || output->target == 8) && meta &&
                _Has(meta->paths, output->object)) {
                *out = text(meta->paths[output->object]) +
                       (output->target == 7 ? " final" : " base");
                return true;
            }
            if (output->target == 37 && file.providerProgram) {
                eval::spaces::ProviderProducers producers;
                producers.operations = file.providerProgram->ops.size();
                producers.sampled = file.providerProgram->sampled.size();
                producers.external =
                    file.providerProgram->externalInputs.size();
                producers.routed = file.providerProgram->routedInputs.size();
                producers.frames = pose ? pose->providerFrameInputs.size() : 0;
                eval::spaces::ProviderProducer part;
                size_t row = 0;
                if (!producers.Of(output->object, &part, &row))
                    return false;
                using Producer = eval::spaces::ProviderProducer;
                const auto &p = *file.providerProgram;
                const uint64_t value =
                    part == Producer::Operation  ? p.ops[row].output
                    : part == Producer::Sampled  ? p.sampled[row].value
                    : part == Producer::External ? p.externalInputs[row].value
                    : part == Producer::Routed
                        ? p.routedInputs[row].value
                        : pose->providerFrameInputs[row].value;
                if (!_Has(p.valueKeys, value))
                    return false;
                *out = p.valueKeys[size_t(value)];
                return true;
            }
            if ((output->target == 15 || output->target == 16) &&
                file.providerProgram &&
                _Has(file.providerProgram->ops, output->object) &&
                _Has(file.providerProgram->valueKeys,
                     file.providerProgram->ops[output->object].output)) {
                *out = file.providerProgram->valueKeys[size_t(
                    file.providerProgram->ops[output->object].output)];
                return true;
            }
            if (output->target == 11 && pose &&
                _Has(pose->providerRefreshes, output->object)) {
                *out = pose->providerRefreshes[size_t(output->object)].key;
                return true;
            }
            if (output->target == 9 && pose &&
                _Has(pose->frameRecords, output->object)) {
                const fb::FrameRecord &record =
                    pose->frameRecords[size_t(output->object)];
                *out = (meta && _Has(meta->paths, int64_t(record.slot()))
                            ? text(meta->paths[size_t(record.slot())])
                            : "slot " + std::to_string(record.slot())) +
                       " after " + text(record.moverLabel());
                return true;
            }
        }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) && meta &&
                output->target == 31 && _Has(meta->paths, output->object)) {
                *out = text(meta->paths[output->object]);
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 29 && pose && meta &&
                _Has(pose->composeGroups, output->object) &&
                _Has(meta->paths,
                     pose->composeGroups[size_t(output->object)].begin)) {
                *out =
                    text(meta->paths[size_t(
                        pose->composeGroups[size_t(output->object)].begin)]) +
                    " ladder";
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 28 && pose && meta &&
                _Has(pose->composeGroups, output->object) &&
                _Has(meta->paths,
                     pose->composeGroups[size_t(output->object)].begin)) {
                *out =
                    text(meta->paths[size_t(
                        pose->composeGroups[size_t(output->object)].begin)]) +
                    " rest";
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 27 && pose &&
                _Has(pose->poseInterpolators, output->object)) {
                *out =
                    text(pose->poseInterpolators[size_t(output->object)].path);
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 26 && pose &&
                _Has(pose->spaceCheckpoints, output->object)) {
                *out = pose->spaceCheckpoints[size_t(output->object)].key;
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 25 && meta &&
                _Has(meta->paths, output->object)) {
                *out = text(meta->paths[output->object]) + " avars";
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                (output->target == 1 || output->target == 2) && meta &&
                _Has(meta->paths, output->object)) {
                *out = text(meta->paths[output->object]) +
                       (output->target == 2 ? " base" : "");
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 17 && pose &&
                _Has(pose->commits, output->object)) {
                const std::string mover =
                    text(pose->commits[output->object].moverPath);
                *out = mover.empty() ? "batch " + std::to_string(output->object)
                                     : mover;
                return true;
            }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 40 && pose &&
                _Has(pose->solvers, output->object)) {
                *out = text(pose->solvers[output->object].path);
                return true;
            }
        if (_Has(file.opGraph->nodes, object) && file.opGraph->nodes[object])
            for (const auto &input : file.opGraph->nodes[object]->inputs)
                if (input && input->host == 4 && pose &&
                    _Has(file.opGraph->lookups, input->object) &&
                    file.opGraph->lookups[input->object] &&
                    file.opGraph->lookups[input->object]->source == 35 &&
                    _Has(pose->solvers,
                         file.opGraph->lookups[input->object]->object)) {
                    *out = text(
                        pose
                            ->solvers[size_t(
                                file.opGraph->lookups[input->object]->object)]
                            .path);
                    return true;
                }
        for (const auto *output : nodeOutputs)
            if (output && output->node == uint64_t(object) &&
                output->target == 3 && geometry &&
                _Has(geometry->weightObjects, output->object)) {
                *out = text(geometry->weightObjects[output->object].path);
                return true;
            }
        if (_Has(file.opGraph->nodes, object) && file.opGraph->nodes[object])
            for (const auto &input : file.opGraph->nodes[object]->inputs)
                if (input && input->host == 4 && geometry &&
                    _Has(file.opGraph->lookups, input->object) &&
                    file.opGraph->lookups[input->object] &&
                    file.opGraph->lookups[input->object]->source == 4 &&
                    _Has(geometry->weightObjects,
                         file.opGraph->lookups[input->object]->part)) {
                    *out = text(
                        geometry
                            ->weightObjects[size_t(
                                file.opGraph->lookups[input->object]->part)]
                            .path);
                    return true;
                }
        size_t chain = 0, part = 0;
        *out = _PropertyNodeParts(file).Of(object, &chain, &part)
                   ? text(file.propertyChains[chain].revisions[part - 1].mover)
                   : "op node " + std::to_string(object);
        return true;
    }
    case fb::StepKind::OpChainHead:
    case fb::StepKind::OpChainRange:
        if (!file.opGraph || !_Has(file.opGraph->chains, object))
            return false;
        *out = "op chain " + std::to_string(object);
        return true;
    case fb::StepKind::OpChainTail:
        if (!geometry || !_Has(geometry->chains, object)) {
            return false;
        }
        *out = text(geometry->chains[size_t(object)].target);
        return true;
    }
    out->clear();
    return true;
}

} // namespace

std::string
RigExecFormatStepLabel(const fb::RigExecWireFile &file, size_t step)
{
    if (step >= file.steps.size()) {
        return std::to_string(step);
    }
    const fb::RigExecWireStep &wire = file.steps[step];
    std::string object;
    if (!_StepObject(file, wire, &object)) {
        object = std::to_string(wire.object);
    }
    return std::string(_StepKindName(wire.kind)) + " " + object;
}

} // namespace rigExec
