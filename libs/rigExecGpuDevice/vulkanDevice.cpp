#include "rigExecGpuDevice/vulkanDevice.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rigExec {

namespace {

#define RX_VK_INSTANCE_FUNCTIONS(X)                                            \
    X(vkDestroyInstance)                                                       \
    X(vkEnumeratePhysicalDevices)                                              \
    X(vkGetPhysicalDeviceProperties)                                           \
    X(vkGetPhysicalDeviceQueueFamilyProperties)                                \
    X(vkGetPhysicalDeviceMemoryProperties)                                     \
    X(vkGetPhysicalDeviceFeatures)                                             \
    X(vkEnumerateDeviceExtensionProperties)                                    \
    X(vkCreateDevice)                                                          \
    X(vkGetDeviceProcAddr)

#define RX_VK_DEVICE_FUNCTIONS(X)                                              \
    X(vkDestroyDevice)                                                         \
    X(vkGetDeviceQueue)                                                        \
    X(vkCreateBuffer)                                                          \
    X(vkDestroyBuffer)                                                         \
    X(vkGetBufferMemoryRequirements)                                           \
    X(vkAllocateMemory)                                                        \
    X(vkFreeMemory)                                                            \
    X(vkBindBufferMemory)                                                      \
    X(vkMapMemory)                                                             \
    X(vkUnmapMemory)                                                           \
    X(vkCreateShaderModule)                                                    \
    X(vkDestroyShaderModule)                                                   \
    X(vkCreateDescriptorSetLayout)                                             \
    X(vkDestroyDescriptorSetLayout)                                            \
    X(vkCreatePipelineLayout)                                                  \
    X(vkDestroyPipelineLayout)                                                 \
    X(vkCreateComputePipelines)                                                \
    X(vkDestroyPipeline)                                                       \
    X(vkCreateDescriptorPool)                                                  \
    X(vkDestroyDescriptorPool)                                                 \
    X(vkResetDescriptorPool)                                                   \
    X(vkAllocateDescriptorSets)                                                \
    X(vkUpdateDescriptorSets)                                                  \
    X(vkCreateCommandPool)                                                     \
    X(vkDestroyCommandPool)                                                    \
    X(vkAllocateCommandBuffers)                                                \
    X(vkResetCommandBuffer)                                                    \
    X(vkBeginCommandBuffer)                                                    \
    X(vkEndCommandBuffer)                                                      \
    X(vkCmdBindPipeline)                                                       \
    X(vkCmdBindDescriptorSets)                                                 \
    X(vkCmdPushConstants)                                                      \
    X(vkCmdDispatch)                                                           \
    X(vkCmdCopyBuffer)                                                         \
    X(vkCmdFillBuffer)                                                         \
    X(vkCmdPipelineBarrier)                                                    \
    X(vkQueueSubmit)                                                           \
    X(vkCreateFence)                                                           \
    X(vkDestroyFence)                                                          \
    X(vkResetFences)                                                           \
    X(vkGetFenceStatus)                                                        \
    X(vkWaitForFences)                                                         \
    X(vkDeviceWaitIdle)

struct Api {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties
        vkEnumerateInstanceExtensionProperties = nullptr;
#define RX_VK_MEMBER(name) PFN_##name name = nullptr;
    RX_VK_INSTANCE_FUNCTIONS(RX_VK_MEMBER)
    RX_VK_DEVICE_FUNCTIONS(RX_VK_MEMBER)
#undef RX_VK_MEMBER
};

constexpr uint32_t kMaxOffsetAlignment = 256;
constexpr uint64_t kCopyAlignment = 4;
constexpr uint32_t kMaxBindings = 16;
constexpr uint32_t kMaxUniformBlock = 256;
constexpr uint32_t kInvocationCountBytes = sizeof(uint32_t);
constexpr uint64_t kStagingAlignment = 16;
constexpr uint64_t kMinStagingBytes = uint64_t(1) << 16;
constexpr uint64_t kDummyBytes = 256;
constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kSpirvOpCapability = 17;
constexpr uint32_t kSpirvCapabilityFloat64 = 10;
constexpr VkPipelineStageFlags kWorkStages =
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

bool
Fail(std::string *error, std::string message)
{
    if (error)
        *error = std::move(message);
    return false;
}

bool
FailVk(std::string *error, const char *what, VkResult result)
{
    return Fail(error, std::string(what) + " failed (VkResult " +
                           std::to_string(int(result)) + ")");
}

bool
Writes(RigExecGpuAccess access)
{
    return access != RigExecGpuAccess::Read;
}

uint64_t
AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

bool
UsesFloat64(const RigExecGpuKernelCode &code)
{
    const uint32_t *words = static_cast<const uint32_t *>(code.bytes);
    const size_t count = code.size / sizeof(uint32_t);
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffffu;
        const uint32_t length = words[at] >> 16;
        if (op != kSpirvOpCapability || length < 2 || at + 1 >= count)
            break;
        if (words[at + 1] == kSpirvCapabilityFloat64)
            return true;
        at += length;
    }
    return false;
}

int
TypeRank(VkPhysicalDeviceType type)
{
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return 1;
    default:
        return 0;
    }
}

class Loader {
public:
    Loader() = default;
    Loader(const Loader &) = delete;
    Loader &operator=(const Loader &) = delete;

    ~Loader()
    {
#ifdef _WIN32
        if (_module)
            FreeLibrary(_module);
#else
        if (_handle)
            dlclose(_handle);
#endif
    }

    PFN_vkGetInstanceProcAddr Load()
    {
#ifdef _WIN32
        _module = LoadLibraryA("vulkan-1.dll");
        if (!_module)
            return nullptr;
        return reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            reinterpret_cast<void (*)()>(
                GetProcAddress(_module, "vkGetInstanceProcAddr")));
#else
#ifdef __APPLE__
        const char *const names[] = {"libvulkan.1.dylib", "libvulkan.dylib",
                                     "libMoltenVK.dylib"};
#else
        const char *const names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
        for (const char *name : names) {
            _handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (_handle)
                break;
        }
        if (!_handle)
            return nullptr;
        return reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(_handle, "vkGetInstanceProcAddr"));
#endif
    }

private:
#ifdef _WIN32
    HMODULE _module = nullptr;
#else
    void *_handle = nullptr;
#endif
};

class VulkanDevice final : public RigExecGpuDevice {
public:
    VulkanDevice() = default;
    VulkanDevice(const VulkanDevice &) = delete;
    VulkanDevice &operator=(const VulkanDevice &) = delete;

    ~VulkanDevice() override
    {
        if (_device) {
            _api.vkDeviceWaitIdle(_device);
            for (Slot &slot : _buffers)
                DestroyStorage(slot.buffer, slot.memory);
            for (const Retired &r : _retired)
                DestroyStorage(r.buffer, r.memory);
            DestroyStorage(_dummy, _dummyMemory);
            for (Submission &s : _submissions) {
                DestroyStorage(s.staging, s.stagingMemory);
                if (s.pool)
                    _api.vkDestroyDescriptorPool(_device, s.pool, nullptr);
                if (s.fence)
                    _api.vkDestroyFence(_device, s.fence, nullptr);
            }
            for (Kernel &k : _kernels) {
                _api.vkDestroyPipeline(_device, k.pipeline, nullptr);
                _api.vkDestroyPipelineLayout(_device, k.pipelineLayout,
                                             nullptr);
                _api.vkDestroyDescriptorSetLayout(_device, k.setLayout,
                                                  nullptr);
            }
            if (_commandPool)
                _api.vkDestroyCommandPool(_device, _commandPool, nullptr);
            _api.vkDestroyDevice(_device, nullptr);
        }
        if (_instance && _api.vkDestroyInstance)
            _api.vkDestroyInstance(_instance, nullptr);
    }

    bool Init(std::string *description, std::string *error)
    {
        _api.vkGetInstanceProcAddr = _loader.Load();
        if (!_api.vkGetInstanceProcAddr)
            return Fail(error, "no Vulkan loader on this system");
        _api.vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
            _api.vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        _api.vkEnumerateInstanceExtensionProperties =
            reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
                _api.vkGetInstanceProcAddr(
                    nullptr, "vkEnumerateInstanceExtensionProperties"));
        if (!_api.vkCreateInstance ||
            !_api.vkEnumerateInstanceExtensionProperties)
            return Fail(error, "the Vulkan loader lacks vkCreateInstance");
        if (!CreateInstance(error) || !PickPhysicalDevice(error) ||
            !CreateDevice(error))
            return false;
        VkCommandPoolCreateInfo poolInfo{
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = _queueFamily;
        VkResult r = _api.vkCreateCommandPool(_device, &poolInfo, nullptr,
                                              &_commandPool);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateCommandPool", r);
        if (!CreateStorage(kDummyBytes, &_dummy, &_dummyMemory, error))
            return false;
        _pendingZero.push_back(_dummy);
        if (description) {
            const uint32_t v = _properties.apiVersion;
            *description = std::string("Vulkan ") +
                           std::to_string(VK_API_VERSION_MAJOR(v)) + "." +
                           std::to_string(VK_API_VERSION_MINOR(v)) + "." +
                           std::to_string(VK_API_VERSION_PATCH(v)) + " / " +
                           _properties.deviceName;
        }
        return true;
    }

    RigExecGpuCapabilities Capabilities() const override
    {
        return _caps;
    }

    RigExecGpuKernel RegisterKernel(const RigExecGpuKernelDesc &desc,
                                    std::string *error) override
    {
        if (!OnOwner(error))
            return {};
        const std::string name = desc.debugName ? desc.debugName : "kernel";
        const RigExecGpuKernelCode *code = nullptr;
        for (uint32_t i = 0; desc.code && i < desc.codeCount; ++i) {
            const RigExecGpuKernelCode &c = desc.code[i];
            if (c.backend == RigExecGpuBackend::Vulkan && c.bytes &&
                c.size >= 20 && c.size % 4 == 0 &&
                static_cast<const uint32_t *>(c.bytes)[0] == kSpirvMagic) {
                code = &c;
                break;
            }
        }
        if (!code) {
            Fail(error, name + ": no SPIR-V for the Vulkan device");
            return {};
        }
        if (desc.bindingCount > _caps.maxBindings ||
            (desc.bindingCount && !desc.access)) {
            Fail(error, name + ": bindings exceed the device or lack access");
            return {};
        }
        if (desc.uniformBytes % 4 ||
            desc.uniformBytes > _caps.maxUniformBytes || !desc.workgroupSize ||
            desc.workgroupSize >
                _properties.limits.maxComputeWorkGroupSize[0] ||
            desc.workgroupSize >
                _properties.limits.maxComputeWorkGroupInvocations) {
            Fail(error, name + ": uniform block or workgroup size unusable");
            return {};
        }
        if (UsesFloat64(*code) && !_float64) {
            Fail(error, name + ": needs shaderFloat64, which " +
                            _properties.deviceName + " lacks");
            return {};
        }
        Kernel kernel;
        kernel.access.assign(desc.access, desc.access + desc.bindingCount);
        kernel.uniformBytes = desc.uniformBytes;
        kernel.workgroupSize = desc.workgroupSize;
        kernel.name = name;
        if (!BuildPipeline(*code, &kernel, error)) {
            DestroyKernel(kernel);
            return {};
        }
        _kernels.push_back(std::move(kernel));
        RigExecGpuKernel handle;
        handle.index = uint32_t(_kernels.size() - 1);
        return handle;
    }

    RigExecGpuBuffer CreateBuffer(const RigExecGpuBufferDesc &desc,
                                  std::string *error) override
    {
        if (!OnOwner(error))
            return {};
        if (!desc.bytes || desc.bytes > _caps.maxBufferBytes || !desc.usage) {
            Fail(error, "buffer size or usage unusable");
            return {};
        }
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (!CreateStorage(desc.bytes, &buffer, &memory, error))
            return {};
        uint32_t index = uint32_t(_buffers.size());
        if (!_free.empty()) {
            index = _free.back();
            _free.pop_back();
        } else {
            _buffers.emplace_back();
        }
        Slot &slot = _buffers[index];
        slot.buffer = buffer;
        slot.memory = memory;
        slot.bytes = desc.bytes;
        slot.usage = desc.usage;
        slot.alive = true;
        slot.lastUse = 0;
        _pendingZero.push_back(buffer);
        RigExecGpuBuffer handle;
        handle.index = index;
        handle.generation = slot.generation;
        return handle;
    }

    void DestroyBuffer(RigExecGpuBuffer buffer) override
    {
        if (!OnOwner(nullptr) || !Find(buffer))
            return;
        Slot &slot = _buffers[buffer.index];
        _pendingZero.erase(
            std::remove(_pendingZero.begin(), _pendingZero.end(), slot.buffer),
            _pendingZero.end());
        if (slot.lastUse > _completed)
            _retired.push_back({slot.buffer, slot.memory, slot.lastUse});
        else
            DestroyStorage(slot.buffer, slot.memory);
        slot.buffer = VK_NULL_HANDLE;
        slot.memory = VK_NULL_HANDLE;
        slot.bytes = 0;
        slot.alive = false;
        if (++slot.generation == 0)
            slot.generation = 1;
        _free.push_back(buffer.index);
    }

    RigExecGpuFence Submit(const RigExecGpuCommandList &list,
                           std::string *error) override
    {
        if (!OnOwner(error) || !Check(list, error))
            return {};
        if (_lost) {
            Fail(error, "the Vulkan device was lost");
            return {};
        }
        if (!Retire(false, 0, error))
            return {};
        Submission *s = Acquire(error);
        if (!s || !Prepare(list, s, error))
            return {};
        if (!Record(list, s, error))
            return {};
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &s->commands;
        const VkResult r = _api.vkQueueSubmit(_queue, 1, &submit, s->fence);
        if (r != VK_SUCCESS) {
            s->downloads.clear();
            if (r == VK_ERROR_DEVICE_LOST)
                _lost = true;
            FailVk(error, "vkQueueSubmit", r);
            return {};
        }
        s->value = ++_submitted;
        s->inFlight = true;
        _pendingZero.clear();
        for (const uint32_t index : _touched)
            _buffers[index].lastUse = s->value;
        RigExecGpuFence fence;
        fence.value = s->value;
        return fence;
    }

    bool IsComplete(RigExecGpuFence fence) const override
    {
        if (std::this_thread::get_id() != _owner || !fence.value ||
            fence.value > _submitted)
            return false;
        if (fence.value <= _completed)
            return true;
        Retire(false, 0, nullptr);
        return fence.value <= _completed;
    }

    bool Wait(RigExecGpuFence fence, std::string *error) override
    {
        if (!OnOwner(error))
            return false;
        if (!fence.value || fence.value > _submitted)
            return Fail(error, "fence was never submitted");
        if (fence.value <= _completed)
            return true;
        return Retire(true, fence.value, error) && fence.value <= _completed;
    }

private:
    struct Slot {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t bytes = 0;
        uint32_t usage = 0;
        uint32_t generation = 1;
        bool alive = false;
        uint64_t lastUse = 0;
    };

    struct Kernel {
        std::vector<RigExecGpuAccess> access;
        uint32_t uniformBytes = 0;
        uint32_t workgroupSize = 0;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::string name;
    };

    struct Retired {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t after = 0;
    };

    struct Download {
        uint64_t stagingOffset = 0;
        void *destination = nullptr;
        uint64_t bytes = 0;
    };

    struct Submission {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        uint32_t poolSets = 0;
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        unsigned char *mapped = nullptr;
        uint64_t stagingBytes = 0;
        std::vector<Download> downloads;
        uint64_t value = 0;
        bool inFlight = false;
    };

    bool OnOwner(std::string *error) const
    {
        return std::this_thread::get_id() == _owner ||
               Fail(error, "device called off its owning thread");
    }

    bool CreateInstance(std::string *error)
    {
        uint32_t count = 0;
        _api.vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        _api.vkEnumerateInstanceExtensionProperties(nullptr, &count,
                                                    available.data());
        std::vector<const char *> extensions;
        bool portability = false;
        for (const VkExtensionProperties &e : available) {
            if (std::strcmp(e.extensionName,
                            VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) ==
                0) {
                extensions.push_back(
                    VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                portability = true;
            }
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "rigExec";
        app.pEngineName = "rigExec";
        app.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        info.enabledExtensionCount = uint32_t(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        if (portability)
            info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        const VkResult r = _api.vkCreateInstance(&info, nullptr, &_instance);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateInstance", r);
        bool complete = true;
#define RX_VK_LOAD(name)                                                       \
    _api.name = reinterpret_cast<PFN_##name>(                                  \
        _api.vkGetInstanceProcAddr(_instance, #name));                         \
    complete = complete && _api.name;
        RX_VK_INSTANCE_FUNCTIONS(RX_VK_LOAD)
#undef RX_VK_LOAD
        return complete ||
               Fail(error, "the Vulkan instance lacks a core 1.0 function");
    }

    bool PickPhysicalDevice(std::string *error)
    {
        uint32_t count = 0;
        VkResult r =
            _api.vkEnumeratePhysicalDevices(_instance, &count, nullptr);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkEnumeratePhysicalDevices", r);
        std::vector<VkPhysicalDevice> devices(count);
        r = _api.vkEnumeratePhysicalDevices(_instance, &count, devices.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE)
            return FailVk(error, "vkEnumeratePhysicalDevices", r);
        devices.resize(count);
        int best = -1;
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties properties;
            _api.vkGetPhysicalDeviceProperties(candidate, &properties);
            if (properties.limits.minStorageBufferOffsetAlignment >
                kMaxOffsetAlignment)
                continue;
            uint32_t families = 0;
            _api.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families,
                                                          nullptr);
            std::vector<VkQueueFamilyProperties> family(families);
            _api.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families,
                                                          family.data());
            uint32_t compute = ~uint32_t(0);
            for (uint32_t i = 0; i < families; ++i) {
                if (family[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    compute = i;
                    break;
                }
            }
            if (compute == ~uint32_t(0))
                continue;
            const int rank = TypeRank(properties.deviceType);
            if (rank > best) {
                best = rank;
                _physical = candidate;
                _properties = properties;
                _queueFamily = compute;
            }
        }
        if (best < 0)
            return Fail(error, "no Vulkan device with a compute queue");
        _api.vkGetPhysicalDeviceMemoryProperties(_physical, &_memory);
        return true;
    }

    bool CreateDevice(std::string *error)
    {
        VkPhysicalDeviceFeatures supported{};
        _api.vkGetPhysicalDeviceFeatures(_physical, &supported);
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderFloat64 = supported.shaderFloat64;
        _float64 = supported.shaderFloat64 == VK_TRUE;
        uint32_t count = 0;
        _api.vkEnumerateDeviceExtensionProperties(_physical, nullptr, &count,
                                                  nullptr);
        std::vector<VkExtensionProperties> available(count);
        _api.vkEnumerateDeviceExtensionProperties(_physical, nullptr, &count,
                                                  available.data());
        std::vector<const char *> extensions;
        for (const VkExtensionProperties &e : available)
            if (std::strcmp(e.extensionName, "VK_KHR_portability_subset") == 0)
                extensions.push_back("VK_KHR_portability_subset");
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue{
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueFamilyIndex = _queueFamily;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queue;
        info.enabledExtensionCount = uint32_t(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        info.pEnabledFeatures = &enabled;
        const VkResult r =
            _api.vkCreateDevice(_physical, &info, nullptr, &_device);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateDevice", r);
        bool complete = true;
#define RX_VK_LOAD(name)                                                       \
    _api.name = reinterpret_cast<PFN_##name>(                                  \
        _api.vkGetDeviceProcAddr(_device, #name));                             \
    complete = complete && _api.name;
        RX_VK_DEVICE_FUNCTIONS(RX_VK_LOAD)
#undef RX_VK_LOAD
        if (!complete) {
            if (_api.vkDestroyDevice)
                _api.vkDestroyDevice(_device, nullptr);
            _device = VK_NULL_HANDLE;
            return Fail(error, "the Vulkan device lacks a core 1.0 function");
        }
        _api.vkGetDeviceQueue(_device, _queueFamily, 0, &_queue);
        const VkPhysicalDeviceLimits &limits = _properties.limits;
        _caps.backend = RigExecGpuBackend::Vulkan;
        _caps.maxBufferBytes = limits.maxStorageBufferRange;
        _caps.bindingOffsetAlignment = uint32_t(
            std::max<VkDeviceSize>(limits.minStorageBufferOffsetAlignment, 4));
        _caps.maxBindings =
            std::min(kMaxBindings, limits.maxPerStageDescriptorStorageBuffers);
        _caps.maxUniformBytes =
            std::min(kMaxUniformBlock, limits.maxPushConstantsSize) -
            kInvocationCountBytes;
        _caps.hostExact = false;
        return true;
    }

    int MemoryType(uint32_t allowed, VkMemoryPropertyFlags want) const
    {
        for (uint32_t i = 0; i < _memory.memoryTypeCount; ++i)
            if ((allowed & (1u << i)) &&
                (_memory.memoryTypes[i].propertyFlags & want) == want)
                return int(i);
        return -1;
    }

    bool Allocate(VkDeviceSize bytes, VkBufferUsageFlags usage,
                  const VkMemoryPropertyFlags *preferences, size_t count,
                  VkBuffer *buffer, VkDeviceMemory *memory, std::string *error)
    {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = _api.vkCreateBuffer(_device, &info, nullptr, buffer);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateBuffer", r);
        VkMemoryRequirements needs;
        _api.vkGetBufferMemoryRequirements(_device, *buffer, &needs);
        int type = -1;
        for (size_t i = 0; i < count && type < 0; ++i)
            type = MemoryType(needs.memoryTypeBits, preferences[i]);
        if (type < 0) {
            _api.vkDestroyBuffer(_device, *buffer, nullptr);
            *buffer = VK_NULL_HANDLE;
            return Fail(error, "no Vulkan memory type fits the buffer");
        }
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = needs.size;
        alloc.memoryTypeIndex = uint32_t(type);
        r = _api.vkAllocateMemory(_device, &alloc, nullptr, memory);
        if (r == VK_SUCCESS)
            r = _api.vkBindBufferMemory(_device, *buffer, *memory, 0);
        if (r != VK_SUCCESS) {
            DestroyStorage(*buffer, *memory);
            *buffer = VK_NULL_HANDLE;
            *memory = VK_NULL_HANDLE;
            return FailVk(error, "vkAllocateMemory", r);
        }
        return true;
    }

    bool CreateStorage(uint64_t bytes, VkBuffer *buffer, VkDeviceMemory *memory,
                       std::string *error)
    {
        const VkMemoryPropertyFlags preferences[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
        return Allocate(bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        preferences, 2, buffer, memory, error);
    }

    void DestroyStorage(VkBuffer buffer, VkDeviceMemory memory) const
    {
        if (buffer)
            _api.vkDestroyBuffer(_device, buffer, nullptr);
        if (memory)
            _api.vkFreeMemory(_device, memory, nullptr);
    }

    bool BuildPipeline(const RigExecGpuKernelCode &code, Kernel *kernel,
                       std::string *error)
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings(
            kernel->access.size());
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo setInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.bindingCount = uint32_t(bindings.size());
        setInfo.pBindings = bindings.data();
        VkResult r = _api.vkCreateDescriptorSetLayout(
            _device, &setInfo, nullptr, &kernel->setLayout);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateDescriptorSetLayout", r);
        VkPushConstantRange push{};
        push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push.offset = 0;
        push.size = kernel->uniformBytes + kInvocationCountBytes;
        VkPipelineLayoutCreateInfo layoutInfo{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &kernel->setLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        r = _api.vkCreatePipelineLayout(_device, &layoutInfo, nullptr,
                                        &kernel->pipelineLayout);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreatePipelineLayout", r);
        VkShaderModuleCreateInfo moduleInfo{
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code.size;
        moduleInfo.pCode = static_cast<const uint32_t *>(code.bytes);
        VkShaderModule module = VK_NULL_HANDLE;
        r = _api.vkCreateShaderModule(_device, &moduleInfo, nullptr, &module);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateShaderModule", r);
        const VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo specialization{};
        specialization.mapEntryCount = 1;
        specialization.pMapEntries = &entry;
        specialization.dataSize = sizeof(uint32_t);
        specialization.pData = &kernel->workgroupSize;
        VkComputePipelineCreateInfo info{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &specialization;
        info.layout = kernel->pipelineLayout;
        r = _api.vkCreateComputePipelines(_device, VK_NULL_HANDLE, 1, &info,
                                          nullptr, &kernel->pipeline);
        _api.vkDestroyShaderModule(_device, module, nullptr);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkCreateComputePipelines", r);
        return true;
    }

    void DestroyKernel(const Kernel &kernel)
    {
        if (kernel.pipeline)
            _api.vkDestroyPipeline(_device, kernel.pipeline, nullptr);
        if (kernel.pipelineLayout)
            _api.vkDestroyPipelineLayout(_device, kernel.pipelineLayout,
                                         nullptr);
        if (kernel.setLayout)
            _api.vkDestroyDescriptorSetLayout(_device, kernel.setLayout,
                                              nullptr);
    }

    const Slot *Find(RigExecGpuBuffer buffer) const
    {
        if (!buffer.IsValid() || buffer.index >= _buffers.size())
            return nullptr;
        const Slot &slot = _buffers[buffer.index];
        return slot.alive && slot.generation == buffer.generation ? &slot
                                                                  : nullptr;
    }

    static bool Inside(const Slot &slot, uint64_t offset, uint64_t bytes)
    {
        return offset <= slot.bytes && bytes <= slot.bytes - offset;
    }

    bool CheckCopy(const RigExecGpuCommandList::Command &c, uint32_t usage,
                   const void *host, std::string *error) const
    {
        const Slot *slot = Find(c.buffer);
        if (!slot)
            return Fail(error, "copy names no live buffer");
        if (!(slot->usage & usage))
            return Fail(error, "copy uses a buffer against its usage");
        if (!Inside(*slot, c.offset, c.bytes) || c.offset % kCopyAlignment ||
            c.bytes % kCopyAlignment)
            return Fail(error, "copy range leaves its buffer or is unaligned");
        if (c.bytes && !host)
            return Fail(error, "copy has no host memory");
        return true;
    }

    bool CheckDispatch(const RigExecGpuCommandList &list,
                       const RigExecGpuCommandList::Command &c,
                       std::string *error) const
    {
        if (!c.kernel.IsValid() || c.kernel.index >= _kernels.size())
            return Fail(error, "dispatch names no registered kernel");
        const Kernel &kernel = _kernels[c.kernel.index];
        if (c.bindingCount != kernel.access.size() ||
            c.uniformBytes != kernel.uniformBytes)
            return Fail(error, kernel.name +
                                   ": bindings or uniform size differ from "
                                   "the registered kernel");
        const uint64_t groups =
            (uint64_t(c.invocations) + kernel.workgroupSize - 1) /
            kernel.workgroupSize;
        if (groups > _properties.limits.maxComputeWorkGroupCount[0])
            return Fail(error, kernel.name +
                                   ": more invocations than one dispatch "
                                   "of this device reaches");
        const RigExecGpuBinding *bindings =
            list.Bindings().data() + c.firstBinding;
        for (uint32_t i = 0; i < c.bindingCount; ++i) {
            const RigExecGpuBinding &b = bindings[i];
            const Slot *slot = Find(b.buffer);
            if (!slot || !(slot->usage & RigExecGpuBufferStorage))
                return Fail(error, kernel.name + ": binding " +
                                       std::to_string(i) +
                                       " names no live storage buffer");
            if (!Inside(*slot, b.offset, b.bytes) ||
                b.offset % _caps.bindingOffsetAlignment ||
                b.bytes > _properties.limits.maxStorageBufferRange)
                return Fail(error, kernel.name + ": binding " +
                                       std::to_string(i) +
                                       " leaves its buffer or is unaligned");
            for (uint32_t j = 0; j < i; ++j) {
                const RigExecGpuBinding &o = bindings[j];
                if (o.buffer.index != b.buffer.index || !o.bytes || !b.bytes ||
                    !(Writes(kernel.access[i]) || Writes(kernel.access[j])))
                    continue;
                if (o.offset < b.offset + b.bytes &&
                    b.offset < o.offset + o.bytes)
                    return Fail(error, kernel.name + ": bindings " +
                                           std::to_string(j) + " and " +
                                           std::to_string(i) +
                                           " overlap where one is written");
            }
        }
        return true;
    }

    bool Check(const RigExecGpuCommandList &list, std::string *error) const
    {
        using Kind = RigExecGpuCommandList::Kind;
        for (const RigExecGpuCommandList::Command &c : list.Commands()) {
            const bool ok = c.kind == Kind::Upload
                                ? CheckCopy(c, RigExecGpuBufferUploadTarget,
                                            c.source, error)
                            : c.kind == Kind::Download
                                ? CheckCopy(c, RigExecGpuBufferDownloadSource,
                                            c.destination, error)
                                : CheckDispatch(list, c, error);
            if (!ok)
                return false;
        }
        return true;
    }

    bool Retire(bool block, uint64_t upTo, std::string *error) const
    {
        for (;;) {
            Submission *next = nullptr;
            for (Submission &s : _submissions)
                if (s.inFlight && (!next || s.value < next->value))
                    next = &s;
            if (!next)
                break;
            VkResult r = _api.vkGetFenceStatus(_device, next->fence);
            if (r == VK_NOT_READY) {
                if (!block || next->value > upTo)
                    break;
                r = _api.vkWaitForFences(_device, 1, &next->fence, VK_TRUE,
                                         UINT64_MAX);
            }
            if (r != VK_SUCCESS) {
                _lost = true;
                return FailVk(error, "waiting on a Vulkan fence", r);
            }
            for (const Download &d : next->downloads)
                std::memcpy(d.destination, next->mapped + d.stagingOffset,
                            size_t(d.bytes));
            next->downloads.clear();
            _api.vkResetFences(_device, 1, &next->fence);
            next->inFlight = false;
            _completed = next->value;
        }
        size_t kept = 0;
        for (const Retired &r : _retired) {
            if (r.after <= _completed)
                DestroyStorage(r.buffer, r.memory);
            else
                _retired[kept++] = r;
        }
        _retired.resize(kept);
        return true;
    }

    Submission *Acquire(std::string *error)
    {
        for (Submission &s : _submissions)
            if (!s.inFlight)
                return &s;
        Submission s;
        VkCommandBufferAllocateInfo info{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = _commandPool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkResult r = _api.vkAllocateCommandBuffers(_device, &info, &s.commands);
        if (r != VK_SUCCESS) {
            FailVk(error, "vkAllocateCommandBuffers", r);
            return nullptr;
        }
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r = _api.vkCreateFence(_device, &fenceInfo, nullptr, &s.fence);
        if (r != VK_SUCCESS) {
            FailVk(error, "vkCreateFence", r);
            return nullptr;
        }
        _submissions.push_back(std::move(s));
        return &_submissions.back();
    }

    bool Prepare(const RigExecGpuCommandList &list, Submission *s,
                 std::string *error)
    {
        using Kind = RigExecGpuCommandList::Kind;
        uint64_t staging = 0;
        uint32_t dispatches = 0;
        for (const RigExecGpuCommandList::Command &c : list.Commands()) {
            if (c.kind == Kind::Dispatch)
                ++dispatches;
            else if (c.bytes)
                staging = AlignUp(staging, kStagingAlignment) + c.bytes;
        }
        if (staging > s->stagingBytes) {
            if (s->stagingMemory)
                _api.vkUnmapMemory(_device, s->stagingMemory);
            DestroyStorage(s->staging, s->stagingMemory);
            s->staging = VK_NULL_HANDLE;
            s->stagingMemory = VK_NULL_HANDLE;
            s->mapped = nullptr;
            s->stagingBytes = 0;
            const uint64_t bytes =
                std::max(kMinStagingBytes, AlignUp(staging, kMinStagingBytes));
            const VkMemoryPropertyFlags preferences[] = {
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
            if (!Allocate(bytes,
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          preferences, 2, &s->staging, &s->stagingMemory,
                          error))
                return false;
            void *mapped = nullptr;
            const VkResult r = _api.vkMapMemory(_device, s->stagingMemory, 0,
                                                VK_WHOLE_SIZE, 0, &mapped);
            if (r != VK_SUCCESS)
                return FailVk(error, "vkMapMemory", r);
            s->mapped = static_cast<unsigned char *>(mapped);
            s->stagingBytes = bytes;
        }
        if (dispatches > s->poolSets) {
            if (s->pool)
                _api.vkDestroyDescriptorPool(_device, s->pool, nullptr);
            s->pool = VK_NULL_HANDLE;
            s->poolSets = 0;
            const uint32_t sets = std::max(dispatches, 16u);
            VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      sets * _caps.maxBindings};
            VkDescriptorPoolCreateInfo info{
                VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            info.maxSets = sets;
            info.poolSizeCount = 1;
            info.pPoolSizes = &size;
            const VkResult r =
                _api.vkCreateDescriptorPool(_device, &info, nullptr, &s->pool);
            if (r != VK_SUCCESS)
                return FailVk(error, "vkCreateDescriptorPool", r);
            s->poolSets = sets;
        } else if (s->pool) {
            _api.vkResetDescriptorPool(_device, s->pool, 0);
        }
        return true;
    }

    void Barrier(VkCommandBuffer commands) const
    {
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        _api.vkCmdPipelineBarrier(commands, kWorkStages, kWorkStages, 0, 1,
                                  &barrier, 0, nullptr, 0, nullptr);
    }

    void Touch(RigExecGpuBuffer buffer)
    {
        _touched.push_back(buffer.index);
    }

    bool Record(const RigExecGpuCommandList &list, Submission *s,
                std::string *error)
    {
        using Kind = RigExecGpuCommandList::Kind;
        VkCommandBuffer cb = s->commands;
        _api.vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo begin{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult r = _api.vkBeginCommandBuffer(cb, &begin);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkBeginCommandBuffer", r);
        _touched.clear();
        s->downloads.clear();
        bool pending = false;
        for (VkBuffer zero : _pendingZero) {
            _api.vkCmdFillBuffer(cb, zero, 0, VK_WHOLE_SIZE, 0);
            pending = true;
        }
        uint64_t staging = 0;
        // The sets the last dispatches wrote, and the dispatch each was
        // written for: passes that swap two buffers come back to a set of
        // two dispatches before, so a run of them writes three in all.
        constexpr size_t kRecentSets = 4;
        VkDescriptorSet sets[kRecentSets] = {};
        const RigExecGpuCommandList::Command *wrote[kRecentSets] = {};
        size_t written = 0;
        for (const RigExecGpuCommandList::Command &c : list.Commands()) {
            if (c.kind != Kind::Dispatch && !c.bytes)
                continue;
            if (c.kind == Kind::Dispatch && !c.invocations)
                continue;
            if (pending)
                Barrier(cb);
            pending = true;
            if (c.kind == Kind::Upload) {
                staging = AlignUp(staging, kStagingAlignment);
                std::memcpy(s->mapped + staging, c.source, size_t(c.bytes));
                const VkBufferCopy region{staging, c.offset, c.bytes};
                _api.vkCmdCopyBuffer(cb, s->staging,
                                     _buffers[c.buffer.index].buffer, 1,
                                     &region);
                staging += c.bytes;
                Touch(c.buffer);
                continue;
            }
            if (c.kind == Kind::Download) {
                staging = AlignUp(staging, kStagingAlignment);
                const VkBufferCopy region{c.offset, staging, c.bytes};
                _api.vkCmdCopyBuffer(cb, _buffers[c.buffer.index].buffer,
                                     s->staging, 1, &region);
                s->downloads.push_back({staging, c.destination, c.bytes});
                staging += c.bytes;
                Touch(c.buffer);
                continue;
            }
            const Kernel &kernel = _kernels[c.kernel.index];
            const RigExecGpuBinding *bindings =
                list.Bindings().data() + c.firstBinding;
            size_t recent = 0;
            while (recent < kRecentSets &&
                   !(wrote[recent] && SameBindings(list, *wrote[recent], c)))
                ++recent;
            if (recent == kRecentSets) {
                recent = written++ % kRecentSets;
                wrote[recent] = &c;
                if (!WriteSet(kernel, bindings, c.bindingCount, s,
                              &sets[recent], error)) {
                    _api.vkEndCommandBuffer(cb);
                    return false;
                }
            }
            const VkDescriptorSet set = sets[recent];
            for (uint32_t i = 0; i < c.bindingCount; ++i)
                Touch(bindings[i].buffer);
            _api.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   kernel.pipeline);
            _api.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         kernel.pipelineLayout, 0, 1, &set, 0,
                                         nullptr);
            unsigned char push[kMaxUniformBlock];
            if (c.uniformBytes)
                std::memcpy(push, list.Uniforms().data() + c.firstUniform,
                            c.uniformBytes);
            std::memcpy(push + c.uniformBytes, &c.invocations,
                        kInvocationCountBytes);
            _api.vkCmdPushConstants(
                cb, kernel.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                c.uniformBytes + kInvocationCountBytes, push);
            _api.vkCmdDispatch(cb,
                               (c.invocations + kernel.workgroupSize - 1) /
                                   kernel.workgroupSize,
                               1, 1);
        }
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        _api.vkCmdPipelineBarrier(cb, kWorkStages, VK_PIPELINE_STAGE_HOST_BIT,
                                  0, 1, &host, 0, nullptr, 0, nullptr);
        r = _api.vkEndCommandBuffer(cb);
        if (r != VK_SUCCESS) {
            s->downloads.clear();
            return FailVk(error, "vkEndCommandBuffer", r);
        }
        return true;
    }

    static bool SameBindings(const RigExecGpuCommandList &list,
                             const RigExecGpuCommandList::Command &a,
                             const RigExecGpuCommandList::Command &b)
    {
        if (a.kernel.index != b.kernel.index ||
            a.bindingCount != b.bindingCount)
            return false;
        const RigExecGpuBinding *x = list.Bindings().data() + a.firstBinding;
        const RigExecGpuBinding *y = list.Bindings().data() + b.firstBinding;
        for (uint32_t i = 0; i < a.bindingCount; ++i)
            if (x[i].buffer.index != y[i].buffer.index ||
                x[i].buffer.generation != y[i].buffer.generation ||
                x[i].offset != y[i].offset || x[i].bytes != y[i].bytes)
                return false;
        return true;
    }

    bool WriteSet(const Kernel &kernel, const RigExecGpuBinding *bindings,
                  uint32_t count, Submission *s, VkDescriptorSet *set,
                  std::string *error)
    {
        VkDescriptorSetAllocateInfo info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorPool = s->pool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &kernel.setLayout;
        const VkResult r = _api.vkAllocateDescriptorSets(_device, &info, set);
        if (r != VK_SUCCESS)
            return FailVk(error, "vkAllocateDescriptorSets", r);
        VkDescriptorBufferInfo buffers[kMaxBindings];
        VkWriteDescriptorSet writes[kMaxBindings];
        for (uint32_t i = 0; i < count; ++i) {
            const RigExecGpuBinding &b = bindings[i];
            if (b.bytes) {
                buffers[i] = {_buffers[b.buffer.index].buffer, b.offset,
                              b.bytes};
            } else {
                buffers[i] = {_dummy, 0, VK_WHOLE_SIZE};
            }
            writes[i] =
                VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = *set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        _api.vkUpdateDescriptorSets(_device, count, writes, 0, nullptr);
        return true;
    }

    const std::thread::id _owner = std::this_thread::get_id();
    Loader _loader;
    Api _api;
    VkInstance _instance = VK_NULL_HANDLE;
    VkPhysicalDevice _physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties _properties{};
    VkPhysicalDeviceMemoryProperties _memory{};
    VkDevice _device = VK_NULL_HANDLE;
    VkQueue _queue = VK_NULL_HANDLE;
    uint32_t _queueFamily = 0;
    VkCommandPool _commandPool = VK_NULL_HANDLE;
    VkBuffer _dummy = VK_NULL_HANDLE;
    VkDeviceMemory _dummyMemory = VK_NULL_HANDLE;
    bool _float64 = false;
    RigExecGpuCapabilities _caps;
    std::vector<Slot> _buffers;
    std::vector<uint32_t> _free;
    std::vector<Kernel> _kernels;
    std::vector<VkBuffer> _pendingZero;
    std::vector<uint32_t> _touched;
    mutable std::vector<Submission> _submissions;
    mutable std::vector<Retired> _retired;
    mutable uint64_t _completed = 0;
    mutable bool _lost = false;
    uint64_t _submitted = 0;
};

} // namespace

std::unique_ptr<RigExecGpuDevice>
RigExecCreateVulkanGpuDevice(std::string *description, std::string *error)
{
    if (description)
        description->clear();
    auto device = std::make_unique<VulkanDevice>();
    if (!device->Init(description, error))
        return nullptr;
    return device;
}

} // namespace rigExec
