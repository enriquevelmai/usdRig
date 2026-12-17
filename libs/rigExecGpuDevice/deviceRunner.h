#ifndef RIGEXEC_GPU_DEVICE_DEVICE_RUNNER_H
#define RIGEXEC_GPU_DEVICE_DEVICE_RUNNER_H

#include "rigExec/api/gpuDevice.h"
#include "rigExecMath/gpuSolveJob.h"
#include "rigExecMath/gpuDeformProgram.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rigExec {

using RigExecGpuDeviceFactory = std::unique_ptr<RigExecGpuDevice> (*)(
    std::string *description, std::string *error);

class RigExecGpuDeviceRunner {
public:
    static std::unique_ptr<RigExecGpuDeviceRunner>
    Create(RigExecGpuDeviceFactory factory, std::string *error);

    ~RigExecGpuDeviceRunner();
    RigExecGpuDeviceRunner(const RigExecGpuDeviceRunner &) = delete;
    RigExecGpuDeviceRunner &operator=(const RigExecGpuDeviceRunner &) = delete;

    bool Run(std::vector<RigExecGpuDeformJob> *jobs);
    bool RunSolve(std::vector<RigExecGpuSolveJob> *jobs);
    void Release(uint64_t key);

    bool HasSolve() const;
    /// Whether the device registered the delta mush kernel; \p why takes
    /// what it said when it did not.
    bool HasMush(std::string *why = nullptr) const;
    size_t SolveCount() const;
    const std::string &Description() const;
    RigExecGpuCapabilities Capabilities() const;
    std::string LastError();

    struct Impl;

private:
    struct _Tag {
        explicit _Tag(int)
        {
        }
    };

public:
    explicit RigExecGpuDeviceRunner(_Tag);

private:
    std::unique_ptr<Impl> _impl;
};

} // namespace rigExec

#endif
