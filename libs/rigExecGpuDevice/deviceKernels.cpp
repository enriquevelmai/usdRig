#include "rigExecGpuDevice/deviceKernels.h"

#include "rigExecMath/gpuDeformProgram.h"
#include "rigExecOps/deform/matrixDeformDevice.h"

#include <algorithm>
#include <cstring>

namespace rigExec {

namespace {

constexpr RigExecGpuAccess kDeformAccess[kRigExecGpuDeformBindingCount] = {
    RigExecGpuAccess::Read,     RigExecGpuAccess::Read, RigExecGpuAccess::Read,
    RigExecGpuAccess::Read,     RigExecGpuAccess::Read, RigExecGpuAccess::Write,
    RigExecGpuAccess::ReadWrite};

constexpr RigExecGpuAccess kMushAccess[kRigExecGpuDeltaMushBindingCount] = {
    RigExecGpuAccess::Read, RigExecGpuAccess::Read, RigExecGpuAccess::Read,
    RigExecGpuAccess::Read, RigExecGpuAccess::Write};

constexpr RigExecGpuAccess kXpbdAccess[kRigExecGpuXpbdBindingCount] = {
    RigExecGpuAccess::Read,      RigExecGpuAccess::Read, RigExecGpuAccess::Read,
    RigExecGpuAccess::Read,      RigExecGpuAccess::Read, RigExecGpuAccess::Read,
    RigExecGpuAccess::ReadWrite, RigExecGpuAccess::Write};

#ifdef RIGEXEC_GPU_WITH_VULKAN
const uint32_t kDeformSpirv[] = {
#include "gpuDeform.spv.inc"
};
const uint32_t kMushSpirv[] = {
#include "deltaMush.spv.inc"
};
const uint32_t kXpbdSpirv[] = {
#include "xpbdSolve.spv.inc"
};
const uint32_t kMatrixDeformSpirv[] = {
#include "matrixDeform.spv.inc"
};
const RigExecGpuKernelCode kDeformCode = {RigExecGpuBackend::Vulkan,
                                          kDeformSpirv, sizeof(kDeformSpirv)};
const RigExecGpuKernelCode kMushCode = {RigExecGpuBackend::Vulkan, kMushSpirv,
                                        sizeof(kMushSpirv)};
const RigExecGpuKernelCode kXpbdCode = {RigExecGpuBackend::Vulkan, kXpbdSpirv,
                                        sizeof(kXpbdSpirv)};
const RigExecGpuKernelCode kMatrixDeformCode = {
    RigExecGpuBackend::Vulkan, kMatrixDeformSpirv, sizeof(kMatrixDeformSpirv)};
constexpr uint32_t kVulkanCodeCount = 1;
constexpr const RigExecGpuKernelCode *kDeformCodeAt = &kDeformCode;
constexpr const RigExecGpuKernelCode *kMushCodeAt = &kMushCode;
constexpr const RigExecGpuKernelCode *kXpbdCodeAt = &kXpbdCode;
constexpr const RigExecGpuKernelCode *kMatrixDeformCodeAt = &kMatrixDeformCode;
#else
constexpr uint32_t kVulkanCodeCount = 0;
constexpr const RigExecGpuKernelCode *kDeformCodeAt = nullptr;
constexpr const RigExecGpuKernelCode *kMushCodeAt = nullptr;
constexpr const RigExecGpuKernelCode *kXpbdCodeAt = nullptr;
constexpr const RigExecGpuKernelCode *kMatrixDeformCodeAt = nullptr;
#endif

void
DeformHost(const RigExecGpuHostInvocation &invocation)
{
    RigExecGpuDeformUniforms u;
    std::memcpy(&u, invocation.uniforms, sizeof u);
    const RigExecGpuHostRange *b = invocation.bindings;
    RigExecGpuDeformView view;
    view.ops = reinterpret_cast<const int32_t *>(b[kRigExecGpuDeformOps].data);
    view.opCount = size_t(u.opCount);
    view.staticF =
        reinterpret_cast<const float *>(b[kRigExecGpuDeformStaticF].data);
    view.staticI =
        reinterpret_cast<const int32_t *>(b[kRigExecGpuDeformStaticI].data);
    view.frame =
        reinterpret_cast<const float *>(b[kRigExecGpuDeformFrame].data);
    const unsigned char *base = b[kRigExecGpuDeformBase].data;
    unsigned char *out = b[kRigExecGpuDeformOut].data;
    bool ok = true;
    for (uint32_t i = invocation.begin; i < invocation.end; ++i) {
        if (int32_t(i) >= u.pointCount)
            break;
        float p[3];
        std::memcpy(p, base + size_t(i) * sizeof p, sizeof p);
        ok = RigExecRunGpuDeformPoint(view, i, p) && ok;
        std::memcpy(out + size_t(i) * sizeof p, p, sizeof p);
    }
    if (!ok) {
        const int32_t failed = 1;
        std::memcpy(b[kRigExecGpuDeformStatus].data, &failed, sizeof failed);
    }
}

void
MushHost(const RigExecGpuHostInvocation &invocation)
{
    RigExecGpuDeltaMushView view;
    std::memcpy(&view.tables, invocation.uniforms, sizeof view.tables);
    const RigExecGpuHostRange *b = invocation.bindings;
    view.ints =
        reinterpret_cast<const int32_t *>(b[kRigExecGpuDeltaMushInts].data);
    view.floats =
        reinterpret_cast<const float *>(b[kRigExecGpuDeltaMushFloats].data);
    const float *entering =
        reinterpret_cast<const float *>(b[kRigExecGpuDeltaMushEntering].data);
    const float *source =
        reinterpret_cast<const float *>(b[kRigExecGpuDeltaMushSource].data);
    float *target =
        reinterpret_cast<float *>(b[kRigExecGpuDeltaMushTarget].data);
    const size_t begin = invocation.begin;
    const size_t end =
        std::min<size_t>(invocation.end, size_t(view.tables.pointCount));
    if (begin >= end)
        return;
    RigExecRunGpuDeltaMushPass(view, view.tables.pass, entering, source, target,
                               begin, end);
}

} // namespace

RigExecGpuKernelDesc
RigExecGpuDeformProgramKernel()
{
    RigExecGpuKernelDesc desc;
    desc.access = kDeformAccess;
    desc.bindingCount = kRigExecGpuDeformBindingCount;
    desc.uniformBytes = sizeof(RigExecGpuDeformUniforms);
    desc.workgroupSize = 64;
    desc.host = &DeformHost;
    desc.code = kDeformCodeAt;
    desc.codeCount = kVulkanCodeCount;
    desc.debugName = "GpuDeformProgram";
    return desc;
}

RigExecGpuKernelDesc
RigExecGpuDeltaMushKernel()
{
    RigExecGpuKernelDesc desc;
    desc.access = kMushAccess;
    desc.bindingCount = kRigExecGpuDeltaMushBindingCount;
    desc.uniformBytes = sizeof(RigExecGpuDeltaMushUniforms);
    desc.workgroupSize = kRigExecGpuDeltaMushWorkgroupSize;
    desc.host = &MushHost;
    desc.code = kMushCodeAt;
    desc.codeCount = kVulkanCodeCount;
    desc.debugName = "GpuDeltaMush";
    return desc;
}

RigExecGpuKernelDesc
RigExecGpuXpbdSolveKernel()
{
    RigExecGpuKernelDesc desc;
    desc.access = kXpbdAccess;
    desc.bindingCount = kRigExecGpuXpbdBindingCount;
    desc.uniformBytes = sizeof(RigExecGpuXpbdUniforms);
    desc.workgroupSize = kRigExecGpuXpbdWorkgroupSize;
    desc.code = kXpbdCodeAt;
    desc.codeCount = kVulkanCodeCount;
    desc.debugName = "GpuXpbdSolve";
    return desc;
}

RigExecGpuKernelDesc
RigExecGpuMatrixDeformKernel()
{
    RigExecGpuKernelDesc desc = rigExecOps::MatrixDeformDeviceKernel();
    desc.code = kMatrixDeformCodeAt;
    desc.codeCount = kVulkanCodeCount;
    return desc;
}

bool
RigExecGpuHasVulkanKernels()
{
    return kVulkanCodeCount != 0;
}

} // namespace rigExec
