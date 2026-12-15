#ifndef RIGEXEC_GPU_GPU_RUNNER_H
#define RIGEXEC_GPU_GPU_RUNNER_H

#include "rigExecMath/gpuSolveJob.h"
#include "rigExecMath/gpuDeformProgram.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rigExec {

bool RigExecGpuDeviceAvailable(std::string *description);

size_t RigExecGpuSolveCount();

bool RigExecGpuRunDeform(std::vector<RigExecGpuDeformJob> *jobs);

bool RigExecGpuRunsDeltaMush(std::string *why);

bool RigExecGpuRunSolve(std::vector<RigExecGpuSolveJob> *jobs);

void RigExecGpuReleaseKey(uint64_t key);

void RigExecGpuRegisterDeformRunner();

void RigExecGpuRegisterSolveRunner();

} // namespace rigExec

#endif
