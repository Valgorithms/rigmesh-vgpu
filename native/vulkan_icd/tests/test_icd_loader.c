#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vulkan/vulkan.h>

#define RIGMESH_BACKEND_LEN 128

typedef struct RigmeshPoolStatusEXT {
    char active_backend[RIGMESH_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t frame_index;
    uint32_t switched_without_restart;
    uint64_t aggregated_memory_bytes;
} RigmeshPoolStatusEXT;

typedef VkResult(VKAPI_PTR *PFN_vkRigmeshGetPoolStatusEXT)(VkDevice device, RigmeshPoolStatusEXT *pStatus);
typedef VkResult(VKAPI_PTR *PFN_vkRigmeshSwitchBackendEXT)(VkDevice device, const char *pBackendKey, const char *pReason);

int main(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "rigmesh-vgpu-loader-test",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };

    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, NULL, &instance);
    assert(r == VK_SUCCESS && instance != VK_NULL_HANDLE);

    uint32_t gpu_count = 0;
    r = vkEnumeratePhysicalDevices(instance, &gpu_count, NULL);
    assert(r == VK_SUCCESS && gpu_count == 1);

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    r = vkEnumeratePhysicalDevices(instance, &gpu_count, &phys);
    assert(r == VK_SUCCESS && gpu_count == 1);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    assert(strcmp(props.deviceName, "Rigmesh Virtual Pooled GPU") == 0);
    assert(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    assert(mem_props.memoryHeapCount == 1);
    assert(mem_props.memoryHeaps[0].size >= 8192ULL * 1024ULL * 1024ULL);
    printf("Detected single virtual GPU: %s (heap=%llu MiB)\n",
           props.deviceName,
           (unsigned long long)(mem_props.memoryHeaps[0].size / (1024ULL * 1024ULL)));

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice device = VK_NULL_HANDLE;
    r = vkCreateDevice(phys, &dci, NULL, &device);
    assert(r == VK_SUCCESS && device != VK_NULL_HANDLE);

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);
    assert(queue != VK_NULL_HANDLE);

    const VkDeviceSize buf_size = 256;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf_a = VK_NULL_HANDLE;
    VkBuffer buf_b = VK_NULL_HANDLE;
    assert(vkCreateBuffer(device, &bci, NULL, &buf_a) == VK_SUCCESS);
    assert(vkCreateBuffer(device, &bci, NULL, &buf_b) == VK_SUCCESS);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buf_a, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem_a = VK_NULL_HANDLE;
    VkDeviceMemory mem_b = VK_NULL_HANDLE;
    assert(vkAllocateMemory(device, &mai, NULL, &mem_a) == VK_SUCCESS);
    assert(vkAllocateMemory(device, &mai, NULL, &mem_b) == VK_SUCCESS);
    assert(vkBindBufferMemory(device, buf_a, mem_a, 0) == VK_SUCCESS);
    assert(vkBindBufferMemory(device, buf_b, mem_b, 0) == VK_SUCCESS);

    uint8_t *ptr_a = NULL;
    uint8_t *ptr_b = NULL;
    assert(vkMapMemory(device, mem_a, 0, buf_size, 0, (void **)&ptr_a) == VK_SUCCESS);
    assert(vkMapMemory(device, mem_b, 0, buf_size, 0, (void **)&ptr_b) == VK_SUCCESS);
    for (uint32_t i = 0; i < buf_size; i++) {
        ptr_a[i] = (uint8_t)(i ^ 0x5A);
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    assert(vkCreateCommandPool(device, &cpci, NULL, &cmd_pool) == VK_SUCCESS);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    assert(vkAllocateCommandBuffers(device, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    assert(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
    VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = buf_size};
    vkCmdCopyBuffer(cmd, buf_a, buf_b, 1, &region);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    assert(vkCreateFence(device, &fci, NULL, &fence) == VK_SUCCESS);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 1000000000ULL) == VK_SUCCESS);
    assert(memcmp(ptr_a, ptr_b, buf_size) == 0);

    PFN_vkRigmeshGetPoolStatusEXT get_status =
        (PFN_vkRigmeshGetPoolStatusEXT)vkGetDeviceProcAddr(device, "vkRigmeshGetPoolStatusEXT");
    PFN_vkRigmeshSwitchBackendEXT switch_backend =
        (PFN_vkRigmeshSwitchBackendEXT)vkGetDeviceProcAddr(device, "vkRigmeshSwitchBackendEXT");
    assert(get_status != NULL && switch_backend != NULL);

    /* Hot-switch live to Android peer WITHOUT destroying VkDevice or recreating buffers */
    assert(switch_backend(device, "peer-phone:adreno.0", "live_test_switch") == VK_SUCCESS);

    RigmeshPoolStatusEXT st;
    assert(get_status(device, &st) == VK_SUCCESS);
    assert(st.switch_count == 1);
    assert(st.switched_without_restart == 1);
    assert(strcmp(st.active_backend, "peer-phone:adreno.0") == 0);
    assert(memcmp(ptr_a, ptr_b, buf_size) == 0);

    assert(vkResetFences(device, 1, &fence) == VK_SUCCESS);
    assert(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
    assert(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
    vkCmdFillBuffer(cmd, buf_a, 0, buf_size, 0xCAFEBABEU);
    vkCmdCopyBuffer(cmd, buf_a, buf_b, 1, &region);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);
    assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 1000000000ULL) == VK_SUCCESS);

    uint32_t word = 0;
    memcpy(&word, ptr_b, 4);
    assert(word == 0xCAFEBABEU);

    /* Hot-switch back to local iGPU without restart */
    assert(switch_backend(device, "local:igpu.0", "return_local") == VK_SUCCESS);
    assert(get_status(device, &st) == VK_SUCCESS);
    assert(st.switch_count == 2);
    assert(strcmp(st.active_backend, "local:igpu.0") == 0);
    assert(st.frame_index == 2);

    printf("Live hot-switch verified: active=%s switches=%u frames=%u no_restart=%u\n",
           st.active_backend, st.switch_count, st.frame_index, st.switched_without_restart);

    vkUnmapMemory(device, mem_a);
    vkUnmapMemory(device, mem_b);
    vkDestroyFence(device, fence, NULL);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyBuffer(device, buf_a, NULL);
    vkDestroyBuffer(device, buf_b, NULL);
    vkFreeMemory(device, mem_a, NULL);
    vkFreeMemory(device, mem_b, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}
