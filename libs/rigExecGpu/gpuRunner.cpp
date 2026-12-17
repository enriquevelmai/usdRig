#include "rigExecGpu/gpuRunner.h"

#include "rigExec/internal/gpuCloth.h"
#include "rigExec/internal/gpuDeformTranslation.h"

#include "rigExecGpuDevice/deviceKernels.h"
#include "rigExecGpuDevice/deviceRunner.h"
#include "rigExecGpuDevice/vulkanDevice.h"

#include <atomic>
#include <memory>
#include <thread>

namespace rigExec {

namespace {

enum _RunnerState : int { _Unstarted, _Starting, _Ready, _Failed };
std::atomic<int> _runnerState{_Unstarted};
std::atomic<RigExecGpuDeviceRunner *> _runner{nullptr};

RigExecGpuDeviceRunner *
_Runner()
{
    int state = _runnerState.load(std::memory_order_acquire);
    if (state == _Ready)
        return _runner.load(std::memory_order_acquire);
    if (state == _Failed)
        return nullptr;
    int expected = _Unstarted;
    if (_runnerState.compare_exchange_strong(expected, _Starting,
                                             std::memory_order_acq_rel)) {
        RigExecGpuDeviceRunner *runner = nullptr;
        try {
            std::string error;
            std::unique_ptr<RigExecGpuDeviceRunner> candidate =
                RigExecGpuDeviceRunner::Create(&RigExecCreateVulkanGpuDevice,
                                               &error);
            runner = candidate.release();
        } catch (...) {
            runner = nullptr;
        }
        _runner.store(runner, std::memory_order_release);
        _runnerState.store(runner ? _Ready : _Failed,
                           std::memory_order_release);
        return runner;
    }
    while ((state = _runnerState.load(std::memory_order_acquire)) == _Starting)
        std::this_thread::yield();
    return state == _Ready ? _runner.load(std::memory_order_acquire) : nullptr;
}

} // namespace

bool
RigExecGpuDeviceAvailable(std::string *description)
{
    RigExecGpuDeviceRunner *runner = _Runner();
    if (runner && description)
        *description = runner->Description();
    return runner != nullptr;
}

size_t
RigExecGpuSolveCount()
{
    if (_runnerState.load(std::memory_order_acquire) != _Ready)
        return 0;
    RigExecGpuDeviceRunner *runner = _runner.load(std::memory_order_acquire);
    return runner ? runner->SolveCount() : 0;
}

bool
RigExecGpuRunDeform(std::vector<RigExecGpuDeformJob> *jobs)
{
    RigExecGpuDeviceRunner *runner = _Runner();
    return runner && runner->Run(jobs);
}

// With no device no job runs, a delta mush's or any other.
bool
RigExecGpuRunsDeltaMush(std::string *why)
{
    RigExecGpuDeviceRunner *runner = _Runner();
    return !runner || runner->HasMush(why);
}

bool
RigExecGpuRunSolve(std::vector<RigExecGpuSolveJob> *jobs)
{
    RigExecGpuDeviceRunner *runner = _Runner();
    return runner && runner->HasSolve() && runner->RunSolve(jobs);
}

void
RigExecGpuReleaseKey(uint64_t key)
{
    if (_runnerState.load(std::memory_order_acquire) != _Ready)
        return;
    if (RigExecGpuDeviceRunner *runner =
            _runner.load(std::memory_order_acquire))
        runner->Release(key);
}

void
RigExecGpuRegisterDeformRunner()
{
    if (!RigExecGpuHasVulkanKernels())
        return;
    RigExecSetGpuDeviceReleaser(&RigExecGpuReleaseKey);
    RigExecSetGpuDeformRunner(&RigExecGpuRunDeform);
    RigExecSetGpuDeformMushProbe(&RigExecGpuRunsDeltaMush);
}

void
RigExecGpuRegisterSolveRunner()
{
    if (!RigExecGpuHasVulkanKernels())
        return;
    RigExecSetGpuDeviceReleaser(&RigExecGpuReleaseKey);
    RigExecSetGpuSolveRunner(&RigExecGpuRunSolve);
}

} // namespace rigExec
