#ifndef RIGEXEC_GPU_DEVICE_DEVICE_KERNELS_H
#define RIGEXEC_GPU_DEVICE_DEVICE_KERNELS_H

#include "rigExec/api/gpuDevice.h"

#include <cstdint>

namespace rigExec {

enum RigExecGpuDeformBinding : uint32_t {
    kRigExecGpuDeformOps,
    kRigExecGpuDeformStaticF,
    kRigExecGpuDeformStaticI,
    kRigExecGpuDeformFrame,
    kRigExecGpuDeformBase,
    kRigExecGpuDeformOut,
    kRigExecGpuDeformStatus,
    kRigExecGpuDeformBindingCount
};

struct RigExecGpuDeformUniforms {
    int32_t pointCount = 0;
    int32_t opCount = 0;
};

RigExecGpuKernelDesc RigExecGpuDeformProgramKernel();

enum RigExecGpuDeltaMushBinding : uint32_t {
    kRigExecGpuDeltaMushInts,
    kRigExecGpuDeltaMushFloats,
    kRigExecGpuDeltaMushEntering,
    kRigExecGpuDeltaMushSource,
    kRigExecGpuDeltaMushTarget,
    kRigExecGpuDeltaMushBindingCount
};

inline constexpr uint32_t kRigExecGpuDeltaMushWorkgroupSize = 64;

/// One pass of a delta mush (rigExecMath/gpuDeltaMushProgram.h), its
/// uniform block a RigExecGpuDeltaMushUniforms: it writes Target from Source,
/// what the pass before it wrote, and every pass has the Entering points
/// bound. Its host code is the float judge.
RigExecGpuKernelDesc RigExecGpuDeltaMushKernel();

enum RigExecGpuXpbdBinding : uint32_t {
    kRigExecGpuXpbdMeshI,
    kRigExecGpuXpbdMeshF,
    kRigExecGpuXpbdTickP,
    kRigExecGpuXpbdParams,
    kRigExecGpuXpbdGrid,
    kRigExecGpuXpbdHead,
    kRigExecGpuXpbdState,
    kRigExecGpuXpbdOut,
    kRigExecGpuXpbdBindingCount
};

enum RigExecGpuXpbdPass : int32_t {
    kRigExecGpuXpbdInit = 0,
    kRigExecGpuXpbdColor = 1,
    kRigExecGpuXpbdParticle = 2,
    kRigExecGpuXpbdCollider = 3
};

struct RigExecGpuXpbdUniforms {
    int32_t N = 0;
    int32_t M = 0;
    int32_t C = 0;
    int32_t T = 0;
    int32_t tickCount = 0;
    int32_t substeps = 0;
    float frameSeconds = 0.0f;
    float tetherSlack = 0.0f;
    int32_t oEnds = 0;
    int32_t oColor = 0;
    int32_t oAnchor = 0;
    int32_t oTris = 0;
    int32_t oKind = 0;
    int32_t oRest = 0;
    int32_t oInv = 0;
    int32_t oPin = 0;
    int32_t oTether = 0;
    int32_t pass = 0;
    int32_t tick = 0;
    int32_t sub = 0;
    int32_t color = 0;
    int32_t firstIteration = 0;
    int32_t lastIteration = 0;
};

inline constexpr uint32_t kRigExecGpuXpbdWorkgroupSize = 64;

RigExecGpuKernelDesc RigExecGpuXpbdSolveKernel();

RigExecGpuKernelDesc RigExecGpuMatrixDeformKernel();

bool RigExecGpuHasVulkanKernels();

} // namespace rigExec

#endif
