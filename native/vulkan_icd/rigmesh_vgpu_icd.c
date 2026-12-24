#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vk_icd.h>
#include <vulkan/vulkan.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#define RIGMESH_EXPORT __declspec(dllexport)
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#define RIGMESH_EXPORT __attribute__((visibility("default")))
#endif

#define RIGMESH_MAX_CMDS 64
#define RIGMESH_BACKEND_LEN 128

typedef enum RigmeshCmdKind {
    RIGMESH_CMD_COPY_BUFFER = 1,
    RIGMESH_CMD_FILL_BUFFER = 2
} RigmeshCmdKind;

typedef struct RigmeshPoolStatusEXT {
    char active_backend[RIGMESH_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t frame_index;
    uint32_t switched_without_restart;
    uint64_t aggregated_memory_bytes;
} RigmeshPoolStatusEXT;

typedef VkResult(VKAPI_PTR *PFN_vkRigmeshGetPoolStatusEXT)(VkDevice device, RigmeshPoolStatusEXT *pStatus);
typedef VkResult(VKAPI_PTR *PFN_vkRigmeshSwitchBackendEXT)(VkDevice device, const char *pBackendKey, const char *pReason);

typedef struct RigmeshMemory {
    uint8_t *host_ptr;
    VkDeviceSize size;
    int mapped;
} RigmeshMemory;

typedef struct RigmeshBuffer {
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    RigmeshMemory *memory;
    VkDeviceSize memory_offset;
} RigmeshBuffer;

typedef struct RigmeshCmd {
    RigmeshCmdKind kind;
    RigmeshBuffer *src;
    RigmeshBuffer *dst;
    VkDeviceSize src_offset;
    VkDeviceSize dst_offset;
    VkDeviceSize size;
    uint32_t fill_data;
} RigmeshCmd;

typedef struct RigmeshDevice RigmeshDevice;

typedef struct RigmeshQueue {
    VK_LOADER_DATA loader_data;
    RigmeshDevice *device;
} RigmeshQueue;

typedef struct RigmeshCommandPool {
    uint32_t queue_family_index;
} RigmeshCommandPool;

typedef struct RigmeshCommandBuffer {
    VK_LOADER_DATA loader_data;
    RigmeshDevice *device;
    int recording;
    uint32_t cmd_count;
    RigmeshCmd cmds[RIGMESH_MAX_CMDS];
} RigmeshCommandBuffer;

typedef struct RigmeshFence {
    int signaled;
} RigmeshFence;

struct RigmeshDevice {
    VK_LOADER_DATA loader_data;
    RigmeshQueue queue;
    char active_backend[RIGMESH_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t frame_index;
    uint32_t switched_without_restart;
    uint64_t aggregated_memory_bytes;
};

typedef struct RigmeshPhysicalDevice {
    VK_LOADER_DATA loader_data;
    uint64_t aggregated_memory_bytes;
} RigmeshPhysicalDevice;

typedef struct RigmeshInstance {
    VK_LOADER_DATA loader_data;
    RigmeshPhysicalDevice physical_device;
} RigmeshInstance;

static uint64_t rigmesh_configured_memory_bytes(void) {
    const char *env = getenv("RIGMESH_VGPU_MEMORY_MB");
    if (env != NULL && env[0] != '\0') {
        unsigned long long mb = strtoull(env, NULL, 10);
        if (mb > 0) {
            return (uint64_t)mb * 1024ULL * 1024ULL;
        }
    }
    return 8192ULL * 1024ULL * 1024ULL;
}

static void rigmesh_notify_bridge(const char *backend_key, const char *reason) {
    const char *addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (addr == NULL || addr[0] == '\0' || token == NULL || token[0] == '\0') {
        return;
    }

    char host[64];
    const char *colon = strrchr(addr, ':');
    if (colon == NULL) {
        return;
    }
    size_t host_len = (size_t)(colon - addr);
    if (host_len == 0 || host_len >= sizeof(host)) {
        return;
    }
    memcpy(host, addr, host_len);
    host[host_len] = '\0';
    int port = atoi(colon + 1);
    if (port <= 0 || port > 65535) {
        return;
    }

    char json[512];
    int jlen = snprintf(
        json,
        sizeof(json),
        "{\"op\":\"switch_backend\",\"token\":\"%s\",\"session_id\":\"icd-default\",\"target_backend_key\":\"%s\",\"reason\":\"%s\"}",
        token,
        backend_key,
        reason != NULL ? reason : "icd_live_switch"
    );
    if (jlen <= 0 || (size_t)jlen >= sizeof(json)) {
        return;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return;
    }
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) {
        WSACleanup();
        return;
    }
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return;
    }
#endif

    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &sin.sin_addr) == 1 &&
        connect(fd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
        uint8_t prefix[12];
        uint32_t hlen = htonl((uint32_t)jlen);
        uint32_t plen = 0;
        memcpy(prefix, "RM01", 4);
        memcpy(prefix + 4, &hlen, 4);
        memcpy(prefix + 8, &plen, 4);
#ifdef _WIN32
        send(fd, (const char *)prefix, sizeof(prefix), 0);
        send(fd, json, jlen, 0);
#else
        (void)send(fd, prefix, sizeof(prefix), 0);
        (void)send(fd, json, (size_t)jlen, 0);
#endif
    }

#ifdef _WIN32
    closesocket(fd);
    WSACleanup();
#else
    close(fd);
#endif
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEnumerateInstanceVersion(uint32_t *pApiVersion) {
    if (pApiVersion == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *pApiVersion = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEnumerateInstanceExtensionProperties(
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties
) {
    (void)pLayerName;
    (void)pProperties;
    if (pPropertyCount != NULL) {
        *pPropertyCount = 0;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount,
    VkLayerProperties *pProperties
) {
    (void)pProperties;
    if (pPropertyCount != NULL) {
        *pPropertyCount = 0;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkInstance *pInstance
) {
    (void)pCreateInfo;
    (void)pAllocator;
    RigmeshInstance *inst = (RigmeshInstance *)calloc(1, sizeof(RigmeshInstance));
    if (inst == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    set_loader_magic_value(inst);
    set_loader_magic_value(&inst->physical_device);
    inst->physical_device.aggregated_memory_bytes = rigmesh_configured_memory_bytes();
    *pInstance = (VkInstance)inst;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    free(instance);
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEnumeratePhysicalDevices(
    VkInstance instance,
    uint32_t *pPhysicalDeviceCount,
    VkPhysicalDevice *pPhysicalDevices
) {
    RigmeshInstance *inst = (RigmeshInstance *)instance;
    if (pPhysicalDeviceCount == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPhysicalDevices == NULL) {
        *pPhysicalDeviceCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceCount == 0) {
        return VK_INCOMPLETE;
    }
    pPhysicalDevices[0] = (VkPhysicalDevice)&inst->physical_device;
    *pPhysicalDeviceCount = 1;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties *pProperties
) {
    (void)physicalDevice;
    memset(pProperties, 0, sizeof(*pProperties));
    pProperties->apiVersion = VK_API_VERSION_1_3;
    pProperties->driverVersion = VK_MAKE_VERSION(0, 1, 0);
    pProperties->vendorID = 0x1D6B;
    pProperties->deviceID = 0x524D;
    pProperties->deviceType = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
    snprintf(pProperties->deviceName, sizeof(pProperties->deviceName), "%s", "Rigmesh Virtual Pooled GPU");
    pProperties->limits.maxMemoryAllocationCount = 4096;
    pProperties->limits.maxStorageBufferRange = 1024U * 1024U * 1024U;
    pProperties->limits.maxUniformBufferRange = 65536U;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2 *pProperties
) {
    rm_vkGetPhysicalDeviceProperties(physicalDevice, &pProperties->properties);
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures *pFeatures
) {
    (void)physicalDevice;
    memset(pFeatures, 0, sizeof(*pFeatures));
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2 *pFeatures
) {
    rm_vkGetPhysicalDeviceFeatures(physicalDevice, &pFeatures->features);
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkFormatProperties *pFormatProperties
) {
    (void)physicalDevice;
    (void)format;
    if (pFormatProperties != NULL) {
        memset(pFormatProperties, 0, sizeof(*pFormatProperties));
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkFormatProperties2 *pFormatProperties
) {
    if (pFormatProperties != NULL) {
        rm_vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &pFormatProperties->formatProperties);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkImageType type,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImageCreateFlags flags,
    VkImageFormatProperties *pImageFormatProperties
) {
    (void)physicalDevice;
    (void)format;
    (void)type;
    (void)tiling;
    (void)usage;
    (void)flags;
    if (pImageFormatProperties != NULL) {
        memset(pImageFormatProperties, 0, sizeof(*pImageFormatProperties));
    }
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
    VkImageFormatProperties2 *pImageFormatProperties
) {
    (void)physicalDevice;
    (void)pImageFormatInfo;
    if (pImageFormatProperties != NULL) {
        memset(&pImageFormatProperties->imageFormatProperties, 0, sizeof(pImageFormatProperties->imageFormatProperties));
    }
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice physicalDevice,
    VkFormat format,
    VkImageType type,
    VkSampleCountFlagBits samples,
    VkImageUsageFlags usage,
    VkImageTiling tiling,
    uint32_t *pPropertyCount,
    VkSparseImageFormatProperties *pProperties
) {
    (void)physicalDevice;
    (void)format;
    (void)type;
    (void)samples;
    (void)usage;
    (void)tiling;
    (void)pProperties;
    if (pPropertyCount != NULL) {
        *pPropertyCount = 0;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceSparseImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
    uint32_t *pPropertyCount,
    VkSparseImageFormatProperties2 *pProperties
) {
    (void)physicalDevice;
    (void)pFormatInfo;
    (void)pProperties;
    if (pPropertyCount != NULL) {
        *pPropertyCount = 0;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties *pMemoryProperties
) {
    RigmeshPhysicalDevice *pd = (RigmeshPhysicalDevice *)physicalDevice;
    memset(pMemoryProperties, 0, sizeof(*pMemoryProperties));
    pMemoryProperties->memoryHeapCount = 1;
    pMemoryProperties->memoryHeaps[0].size = pd->aggregated_memory_bytes;
    pMemoryProperties->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    pMemoryProperties->memoryTypeCount = 1;
    pMemoryProperties->memoryTypes[0].propertyFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    pMemoryProperties->memoryTypes[0].heapIndex = 0;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties2 *pMemoryProperties
) {
    rm_vkGetPhysicalDeviceMemoryProperties(physicalDevice, &pMemoryProperties->memoryProperties);
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physicalDevice,
    uint32_t *pQueueFamilyPropertyCount,
    VkQueueFamilyProperties *pQueueFamilyProperties
) {
    (void)physicalDevice;
    if (pQueueFamilyProperties == NULL) {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    if (*pQueueFamilyPropertyCount > 0) {
        memset(&pQueueFamilyProperties[0], 0, sizeof(VkQueueFamilyProperties));
        pQueueFamilyProperties[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        pQueueFamilyProperties[0].queueCount = 1;
        pQueueFamilyProperties[0].timestampValidBits = 64;
        *pQueueFamilyPropertyCount = 1;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice physicalDevice,
    uint32_t *pQueueFamilyPropertyCount,
    VkQueueFamilyProperties2 *pQueueFamilyProperties
) {
    if (pQueueFamilyProperties == NULL) {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    if (*pQueueFamilyPropertyCount > 0) {
        uint32_t count = 1;
        rm_vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, &pQueueFamilyProperties[0].queueFamilyProperties);
        *pQueueFamilyPropertyCount = 1;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice,
    const char *pLayerName,
    uint32_t *pPropertyCount,
    VkExtensionProperties *pProperties
) {
    (void)physicalDevice;
    (void)pLayerName;
    (void)pProperties;
    if (pPropertyCount != NULL) {
        *pPropertyCount = 0;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice
) {
    (void)pCreateInfo;
    (void)pAllocator;
    RigmeshPhysicalDevice *pd = (RigmeshPhysicalDevice *)physicalDevice;
    RigmeshDevice *dev = (RigmeshDevice *)calloc(1, sizeof(RigmeshDevice));
    if (dev == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    set_loader_magic_value(dev);
    set_loader_magic_value(&dev->queue);
    dev->queue.device = dev;
    dev->aggregated_memory_bytes = pd->aggregated_memory_bytes;
    snprintf(dev->active_backend, sizeof(dev->active_backend), "%s", "local:dgpu.0");
    *pDevice = (VkDevice)dev;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    free(device);
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetDeviceQueue(
    VkDevice device,
    uint32_t queueFamilyIndex,
    uint32_t queueIndex,
    VkQueue *pQueue
) {
    (void)queueFamilyIndex;
    (void)queueIndex;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    *pQueue = (VkQueue)&dev->queue;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateBuffer(
    VkDevice device,
    const VkBufferCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkBuffer *pBuffer
) {
    (void)device;
    (void)pAllocator;
    RigmeshBuffer *buf = (RigmeshBuffer *)calloc(1, sizeof(RigmeshBuffer));
    if (buf == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    buf->size = pCreateInfo->size;
    buf->usage = pCreateInfo->usage;
    *pBuffer = (VkBuffer)(uintptr_t)buf;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyBuffer(
    VkDevice device,
    VkBuffer buffer,
    const VkAllocationCallbacks *pAllocator
) {
    (void)device;
    (void)pAllocator;
    free((void *)(uintptr_t)buffer);
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetBufferMemoryRequirements(
    VkDevice device,
    VkBuffer buffer,
    VkMemoryRequirements *pMemoryRequirements
) {
    (void)device;
    RigmeshBuffer *buf = (RigmeshBuffer *)(uintptr_t)buffer;
    pMemoryRequirements->size = buf->size;
    pMemoryRequirements->alignment = 16;
    pMemoryRequirements->memoryTypeBits = 1;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkAllocateMemory(
    VkDevice device,
    const VkMemoryAllocateInfo *pAllocateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDeviceMemory *pMemory
) {
    (void)device;
    (void)pAllocator;
    RigmeshMemory *mem = (RigmeshMemory *)calloc(1, sizeof(RigmeshMemory));
    if (mem == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    mem->size = pAllocateInfo->allocationSize;
    mem->host_ptr = (uint8_t *)calloc(1, mem->size > 0 ? (size_t)mem->size : 1);
    if (mem->host_ptr == NULL) {
        free(mem);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    *pMemory = (VkDeviceMemory)(uintptr_t)mem;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkFreeMemory(
    VkDevice device,
    VkDeviceMemory memory,
    const VkAllocationCallbacks *pAllocator
) {
    (void)device;
    (void)pAllocator;
    RigmeshMemory *mem = (RigmeshMemory *)(uintptr_t)memory;
    if (mem != NULL) {
        free(mem->host_ptr);
        free(mem);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkBindBufferMemory(
    VkDevice device,
    VkBuffer buffer,
    VkDeviceMemory memory,
    VkDeviceSize memoryOffset
) {
    (void)device;
    RigmeshBuffer *buf = (RigmeshBuffer *)(uintptr_t)buffer;
    RigmeshMemory *mem = (RigmeshMemory *)(uintptr_t)memory;
    buf->memory = mem;
    buf->memory_offset = memoryOffset;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkMapMemory(
    VkDevice device,
    VkDeviceMemory memory,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkMemoryMapFlags flags,
    void **ppData
) {
    (void)device;
    (void)size;
    (void)flags;
    RigmeshMemory *mem = (RigmeshMemory *)(uintptr_t)memory;
    mem->mapped = 1;
    *ppData = mem->host_ptr + offset;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    (void)device;
    RigmeshMemory *mem = (RigmeshMemory *)(uintptr_t)memory;
    mem->mapped = 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateCommandPool(
    VkDevice device,
    const VkCommandPoolCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkCommandPool *pCommandPool
) {
    (void)device;
    (void)pAllocator;
    RigmeshCommandPool *pool = (RigmeshCommandPool *)calloc(1, sizeof(RigmeshCommandPool));
    if (pool == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    pool->queue_family_index = pCreateInfo->queueFamilyIndex;
    *pCommandPool = (VkCommandPool)(uintptr_t)pool;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    const VkAllocationCallbacks *pAllocator
) {
    (void)device;
    (void)pAllocator;
    free((void *)(uintptr_t)commandPool);
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkAllocateCommandBuffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo *pAllocateInfo,
    VkCommandBuffer *pCommandBuffers
) {
    RigmeshDevice *dev = (RigmeshDevice *)device;
    for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
        RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)calloc(1, sizeof(RigmeshCommandBuffer));
        if (cb == NULL) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        set_loader_magic_value(cb);
        cb->device = dev;
        pCommandBuffers[i] = (VkCommandBuffer)cb;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkFreeCommandBuffers(
    VkDevice device,
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer *pCommandBuffers
) {
    (void)device;
    (void)commandPool;
    for (uint32_t i = 0; i < commandBufferCount; i++) {
        free(pCommandBuffers[i]);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo *pBeginInfo
) {
    (void)pBeginInfo;
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    cb->recording = 1;
    cb->cmd_count = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    cb->recording = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkResetCommandBuffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    (void)flags;
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    cb->recording = 0;
    cb->cmd_count = 0;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferCopy *pRegions
) {
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    for (uint32_t i = 0; i < regionCount && cb->cmd_count < RIGMESH_MAX_CMDS; i++) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        cmd->kind = RIGMESH_CMD_COPY_BUFFER;
        cmd->src = (RigmeshBuffer *)(uintptr_t)srcBuffer;
        cmd->dst = (RigmeshBuffer *)(uintptr_t)dstBuffer;
        cmd->src_offset = pRegions[i].srcOffset;
        cmd->dst_offset = pRegions[i].dstOffset;
        cmd->size = pRegions[i].size;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdFillBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize size,
    uint32_t data
) {
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    if (cb->cmd_count < RIGMESH_MAX_CMDS) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        cmd->kind = RIGMESH_CMD_FILL_BUFFER;
        cmd->dst = (RigmeshBuffer *)(uintptr_t)dstBuffer;
        cmd->dst_offset = dstOffset;
        cmd->size = size;
        cmd->fill_data = data;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateFence(
    VkDevice device,
    const VkFenceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkFence *pFence
) {
    (void)device;
    (void)pAllocator;
    RigmeshFence *fence = (RigmeshFence *)calloc(1, sizeof(RigmeshFence));
    if (fence == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    fence->signaled = (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    *pFence = (VkFence)(uintptr_t)fence;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyFence(
    VkDevice device,
    VkFence fence,
    const VkAllocationCallbacks *pAllocator
) {
    (void)device;
    (void)pAllocator;
    free((void *)(uintptr_t)fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkWaitForFences(
    VkDevice device,
    uint32_t fenceCount,
    const VkFence *pFences,
    VkBool32 waitAll,
    uint64_t timeout
) {
    (void)device;
    (void)waitAll;
    (void)timeout;
    for (uint32_t i = 0; i < fenceCount; i++) {
        RigmeshFence *f = (RigmeshFence *)(uintptr_t)pFences[i];
        if (!f->signaled) {
            return VK_TIMEOUT;
        }
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkResetFences(
    VkDevice device,
    uint32_t fenceCount,
    const VkFence *pFences
) {
    (void)device;
    for (uint32_t i = 0; i < fenceCount; i++) {
        RigmeshFence *f = (RigmeshFence *)(uintptr_t)pFences[i];
        f->signaled = 0;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo *pSubmits,
    VkFence fence
) {
    RigmeshQueue *q = (RigmeshQueue *)queue;
    for (uint32_t s = 0; s < submitCount; s++) {
        for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; c++) {
            RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)pSubmits[s].pCommandBuffers[c];
            for (uint32_t i = 0; i < cb->cmd_count; i++) {
                const RigmeshCmd *cmd = &cb->cmds[i];
                if (cmd->kind == RIGMESH_CMD_COPY_BUFFER && cmd->src != NULL && cmd->dst != NULL &&
                    cmd->src->memory != NULL && cmd->dst->memory != NULL) {
                    uint8_t *src_ptr = cmd->src->memory->host_ptr + cmd->src->memory_offset + cmd->src_offset;
                    uint8_t *dst_ptr = cmd->dst->memory->host_ptr + cmd->dst->memory_offset + cmd->dst_offset;
                    memcpy(dst_ptr, src_ptr, (size_t)cmd->size);
                } else if (cmd->kind == RIGMESH_CMD_FILL_BUFFER && cmd->dst != NULL && cmd->dst->memory != NULL) {
                    VkDeviceSize fill_size = cmd->size == VK_WHOLE_SIZE ? (cmd->dst->size - cmd->dst_offset) : cmd->size;
                    uint8_t *dst_ptr = cmd->dst->memory->host_ptr + cmd->dst->memory_offset + cmd->dst_offset;
                    for (VkDeviceSize off = 0; off + 4 <= fill_size; off += 4) {
                        memcpy(dst_ptr + off, &cmd->fill_data, 4);
                    }
                }
            }
        }
    }
    q->device->frame_index++;
    if (fence != VK_NULL_HANDLE) {
        RigmeshFence *f = (RigmeshFence *)(uintptr_t)fence;
        f->signaled = 1;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkQueueWaitIdle(VkQueue queue) {
    (void)queue;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkDeviceWaitIdle(VkDevice device) {
    (void)device;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkRigmeshGetPoolStatusEXT(
    VkDevice device,
    RigmeshPoolStatusEXT *pStatus
) {
    if (device == VK_NULL_HANDLE || pStatus == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RigmeshDevice *dev = (RigmeshDevice *)device;
    memset(pStatus, 0, sizeof(*pStatus));
    snprintf(pStatus->active_backend, sizeof(pStatus->active_backend), "%s", dev->active_backend);
    pStatus->switch_count = dev->switch_count;
    pStatus->frame_index = dev->frame_index;
    pStatus->switched_without_restart = dev->switched_without_restart;
    pStatus->aggregated_memory_bytes = dev->aggregated_memory_bytes;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkRigmeshSwitchBackendEXT(
    VkDevice device,
    const char *pBackendKey,
    const char *pReason
) {
    if (device == VK_NULL_HANDLE || pBackendKey == NULL || pBackendKey[0] == '\0') {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RigmeshDevice *dev = (RigmeshDevice *)device;
    snprintf(dev->active_backend, sizeof(dev->active_backend), "%s", pBackendKey);
    dev->switch_count++;
    dev->switched_without_restart = 1;
    rigmesh_notify_bridge(pBackendKey, pReason);
    return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rm_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    (void)device;
    if (pName == NULL) {
        return NULL;
    }
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)rm_vkGetDeviceProcAddr;
    if (strcmp(pName, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)rm_vkDestroyDevice;
    if (strcmp(pName, "vkGetDeviceQueue") == 0) return (PFN_vkVoidFunction)rm_vkGetDeviceQueue;
    if (strcmp(pName, "vkCreateBuffer") == 0) return (PFN_vkVoidFunction)rm_vkCreateBuffer;
    if (strcmp(pName, "vkDestroyBuffer") == 0) return (PFN_vkVoidFunction)rm_vkDestroyBuffer;
    if (strcmp(pName, "vkGetBufferMemoryRequirements") == 0) return (PFN_vkVoidFunction)rm_vkGetBufferMemoryRequirements;
    if (strcmp(pName, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)rm_vkAllocateMemory;
    if (strcmp(pName, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)rm_vkFreeMemory;
    if (strcmp(pName, "vkBindBufferMemory") == 0) return (PFN_vkVoidFunction)rm_vkBindBufferMemory;
    if (strcmp(pName, "vkMapMemory") == 0) return (PFN_vkVoidFunction)rm_vkMapMemory;
    if (strcmp(pName, "vkUnmapMemory") == 0) return (PFN_vkVoidFunction)rm_vkUnmapMemory;
    if (strcmp(pName, "vkCreateCommandPool") == 0) return (PFN_vkVoidFunction)rm_vkCreateCommandPool;
    if (strcmp(pName, "vkDestroyCommandPool") == 0) return (PFN_vkVoidFunction)rm_vkDestroyCommandPool;
    if (strcmp(pName, "vkAllocateCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_vkAllocateCommandBuffers;
    if (strcmp(pName, "vkFreeCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_vkFreeCommandBuffers;
    if (strcmp(pName, "vkBeginCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkBeginCommandBuffer;
    if (strcmp(pName, "vkEndCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkEndCommandBuffer;
    if (strcmp(pName, "vkResetCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkResetCommandBuffer;
    if (strcmp(pName, "vkCmdCopyBuffer") == 0) return (PFN_vkVoidFunction)rm_vkCmdCopyBuffer;
    if (strcmp(pName, "vkCmdFillBuffer") == 0) return (PFN_vkVoidFunction)rm_vkCmdFillBuffer;
    if (strcmp(pName, "vkCreateFence") == 0) return (PFN_vkVoidFunction)rm_vkCreateFence;
    if (strcmp(pName, "vkDestroyFence") == 0) return (PFN_vkVoidFunction)rm_vkDestroyFence;
    if (strcmp(pName, "vkWaitForFences") == 0) return (PFN_vkVoidFunction)rm_vkWaitForFences;
    if (strcmp(pName, "vkResetFences") == 0) return (PFN_vkVoidFunction)rm_vkResetFences;
    if (strcmp(pName, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)rm_vkQueueSubmit;
    if (strcmp(pName, "vkQueueWaitIdle") == 0) return (PFN_vkVoidFunction)rm_vkQueueWaitIdle;
    if (strcmp(pName, "vkDeviceWaitIdle") == 0) return (PFN_vkVoidFunction)rm_vkDeviceWaitIdle;
    if (strcmp(pName, "vkRigmeshGetPoolStatusEXT") == 0) return (PFN_vkVoidFunction)rm_vkRigmeshGetPoolStatusEXT;
    if (strcmp(pName, "vkRigmeshSwitchBackendEXT") == 0) return (PFN_vkVoidFunction)rm_vkRigmeshSwitchBackendEXT;
    return NULL;
}

RIGMESH_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pSupportedVersion) {
    if (pSupportedVersion == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (*pSupportedVersion > 5) {
        *pSupportedVersion = 5;
    }
    return VK_SUCCESS;
}

RIGMESH_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName) {
    (void)instance;
    if (pName == NULL) {
        return NULL;
    }
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)vk_icdGetInstanceProcAddr;
    if (strcmp(pName, "vkEnumerateInstanceVersion") == 0) return (PFN_vkVoidFunction)rm_vkEnumerateInstanceVersion;
    if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0) return (PFN_vkVoidFunction)rm_vkEnumerateInstanceExtensionProperties;
    if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0) return (PFN_vkVoidFunction)rm_vkEnumerateInstanceLayerProperties;
    if (strcmp(pName, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)rm_vkCreateInstance;
    if (strcmp(pName, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)rm_vkDestroyInstance;
    if (strcmp(pName, "vkEnumeratePhysicalDevices") == 0) return (PFN_vkVoidFunction)rm_vkEnumeratePhysicalDevices;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFeatures;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFeatures2;
    if (strcmp(pName, "vkGetPhysicalDeviceFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceSparseImageFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceSparseImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceSparseImageFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceSparseImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceMemoryProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceMemoryProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceQueueFamilyProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceQueueFamilyProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceQueueFamilyProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceQueueFamilyProperties2;
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)rm_vkEnumerateDeviceExtensionProperties;
    if (strcmp(pName, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)rm_vkCreateDevice;
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)rm_vkGetDeviceProcAddr;
    return rm_vkGetDeviceProcAddr(VK_NULL_HANDLE, pName);
}

RIGMESH_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char *pName) {
    (void)instance;
    if (pName == NULL) {
        return NULL;
    }
    if (strcmp(pName, "vkGetPhysicalDeviceProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFeatures;
    if (strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFeatures2;
    if (strcmp(pName, "vkGetPhysicalDeviceFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceImageFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceSparseImageFormatProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceSparseImageFormatProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceSparseImageFormatProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceSparseImageFormatProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceMemoryProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceMemoryProperties2;
    if (strcmp(pName, "vkGetPhysicalDeviceQueueFamilyProperties") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceQueueFamilyProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceQueueFamilyProperties2") == 0) return (PFN_vkVoidFunction)rm_vkGetPhysicalDeviceQueueFamilyProperties2;
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) return (PFN_vkVoidFunction)rm_vkEnumerateDeviceExtensionProperties;
    return NULL;
}
