#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vulkan/vulkan.h>

#define RIGMESH_BACKEND_LEN 128
#define RIGMESH_MAX_BACKENDS 8

typedef struct RigmeshPoolStatusEXT {
    char active_backend[RIGMESH_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t frame_index;
    uint32_t switched_without_restart;
    uint64_t aggregated_memory_bytes;
} RigmeshPoolStatusEXT;

typedef struct RigmeshBackendMetricsEXT {
    uint32_t loaded_backend_count;
    int32_t active_backend_index;
    uint32_t real_backend_submits;
    uint32_t shadow_fallback_submits;
    uint32_t per_backend_submits[RIGMESH_MAX_BACKENDS];
    char active_icd_device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} RigmeshBackendMetricsEXT;

typedef VkResult(VKAPI_PTR *PFN_vkRigmeshGetPoolStatusEXT)(VkDevice device, RigmeshPoolStatusEXT *pStatus);
typedef VkResult(VKAPI_PTR *PFN_vkRigmeshSwitchBackendEXT)(VkDevice device, const char *pBackendKey, const char *pReason);
typedef VkResult(VKAPI_PTR *PFN_vkRigmeshGetBackendMetricsEXT)(VkDevice device, RigmeshBackendMetricsEXT *pMetrics);

/*
 * Compiled with: glslangValidator -V --vn kAdd100ComputeSpv add100.comp
 *
 * #version 450
 * layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
 * layout(std430, set = 0, binding = 0) buffer DataBuf {
 *     uint values[];
 * };
 * void main() {
 *     uint idx = gl_GlobalInvocationID.x;
 *     values[idx] = values[idx] + 100u;
 * }
 */
static const uint32_t kAdd100ComputeSpv[] = {
    0x07230203,0x00010000,0x0008000b,0x00000020,0x00000000,0x00020011,0x00000001,0x0006000b,
    0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
    0x0006000f,0x00000005,0x00000004,0x6e69616d,0x00000000,0x0000000b,0x00060010,0x00000004,
    0x00000011,0x00000001,0x00000001,0x00000001,0x00030003,0x00000002,0x000001c2,0x00040005,
    0x00000004,0x6e69616d,0x00000000,0x00030005,0x00000008,0x00786469,0x00080005,0x0000000b,
    0x475f6c67,0x61626f6c,0x766e496c,0x7461636f,0x496e6f69,0x00000044,0x00040005,0x00000011,
    0x61746144,0x00667542,0x00050006,0x00000011,0x00000000,0x756c6176,0x00007365,0x00030005,
    0x00000013,0x00000000,0x00040047,0x0000000b,0x0000000b,0x0000001c,0x00040047,0x00000010,
    0x00000006,0x00000004,0x00030047,0x00000011,0x00000003,0x00050048,0x00000011,0x00000000,
    0x00000023,0x00000000,0x00040047,0x00000013,0x00000021,0x00000000,0x00040047,0x00000013,
    0x00000022,0x00000000,0x00040047,0x0000001f,0x0000000b,0x00000019,0x00020013,0x00000002,
    0x00030021,0x00000003,0x00000002,0x00040015,0x00000006,0x00000020,0x00000000,0x00040020,
    0x00000007,0x00000007,0x00000006,0x00040017,0x00000009,0x00000006,0x00000003,0x00040020,
    0x0000000a,0x00000001,0x00000009,0x0004003b,0x0000000a,0x0000000b,0x00000001,0x0004002b,
    0x00000006,0x0000000c,0x00000000,0x00040020,0x0000000d,0x00000001,0x00000006,0x0003001d,
    0x00000010,0x00000006,0x0003001e,0x00000011,0x00000010,0x00040020,0x00000012,0x00000002,
    0x00000011,0x0004003b,0x00000012,0x00000013,0x00000002,0x00040015,0x00000014,0x00000020,
    0x00000001,0x0004002b,0x00000014,0x00000015,0x00000000,0x00040020,0x00000018,0x00000002,
    0x00000006,0x0004002b,0x00000006,0x0000001b,0x00000064,0x0004002b,0x00000006,0x0000001e,
    0x00000001,0x0006002c,0x00000009,0x0000001f,0x0000001e,0x0000001e,0x0000001e,0x00050036,
    0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000007,
    0x00000008,0x00000007,0x00050041,0x0000000d,0x0000000e,0x0000000b,0x0000000c,0x0004003d,
    0x00000006,0x0000000f,0x0000000e,0x0003003e,0x00000008,0x0000000f,0x0004003d,0x00000006,
    0x00000016,0x00000008,0x0004003d,0x00000006,0x00000017,0x00000008,0x00060041,0x00000018,
    0x00000019,0x00000013,0x00000015,0x00000017,0x0004003d,0x00000006,0x0000001a,0x00000019,
    0x00050080,0x00000006,0x0000001c,0x0000001a,0x0000001b,0x00060041,0x00000018,0x0000001d,
    0x00000013,0x00000015,0x00000016,0x0003003e,0x0000001d,0x0000001c,0x000100fd,0x00010038
};

static void setup_instance_and_device(VkInstance *out_inst, VkPhysicalDevice *out_phys, VkDevice *out_dev, VkQueue *out_q) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "rigmesh-vgpu-loader-test",
        .applicationVersion = VK_MAKE_VERSION(0, 2, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    assert(vkCreateInstance(&ici, NULL, out_inst) == VK_SUCCESS && *out_inst != VK_NULL_HANDLE);

    uint32_t gpu_count = 0;
    assert(vkEnumeratePhysicalDevices(*out_inst, &gpu_count, NULL) == VK_SUCCESS && gpu_count == 1);
    assert(vkEnumeratePhysicalDevices(*out_inst, &gpu_count, out_phys) == VK_SUCCESS && gpu_count == 1);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(*out_phys, &props);
    assert(strcmp(props.deviceName, "Rigmesh Virtual Pooled GPU") == 0);
    assert(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(*out_phys, &mem_props);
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
    assert(vkCreateDevice(*out_phys, &dci, NULL, out_dev) == VK_SUCCESS && *out_dev != VK_NULL_HANDLE);
    vkGetDeviceQueue(*out_dev, 0, 0, out_q);
    assert(*out_q != VK_NULL_HANDLE);
}

static int run_shadow_test(void) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    setup_instance_and_device(&instance, &phys, &device, &queue);

    const VkDeviceSize buf_size = 256;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf_a = VK_NULL_HANDLE, buf_b = VK_NULL_HANDLE;
    assert(vkCreateBuffer(device, &bci, NULL, &buf_a) == VK_SUCCESS);
    assert(vkCreateBuffer(device, &bci, NULL, &buf_b) == VK_SUCCESS);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buf_a, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem_a = VK_NULL_HANDLE, mem_b = VK_NULL_HANDLE;
    assert(vkAllocateMemory(device, &mai, NULL, &mem_a) == VK_SUCCESS);
    assert(vkAllocateMemory(device, &mai, NULL, &mem_b) == VK_SUCCESS);
    assert(vkBindBufferMemory(device, buf_a, mem_a, 0) == VK_SUCCESS);
    assert(vkBindBufferMemory(device, buf_b, mem_b, 0) == VK_SUCCESS);

    uint8_t *ptr_a = NULL, *ptr_b = NULL;
    assert(vkMapMemory(device, mem_a, 0, buf_size, 0, (void **)&ptr_a) == VK_SUCCESS);
    assert(vkMapMemory(device, mem_b, 0, buf_size, 0, (void **)&ptr_b) == VK_SUCCESS);
    for (uint32_t i = 0; i < buf_size; i++) {
        ptr_a[i] = (uint8_t)(i ^ 0x5A);
    }

    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = 0};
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

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 1000000000ULL) == VK_SUCCESS);
    assert(memcmp(ptr_a, ptr_b, buf_size) == 0);

    PFN_vkRigmeshGetPoolStatusEXT get_status =
        (PFN_vkRigmeshGetPoolStatusEXT)vkGetDeviceProcAddr(device, "vkRigmeshGetPoolStatusEXT");
    PFN_vkRigmeshSwitchBackendEXT switch_backend =
        (PFN_vkRigmeshSwitchBackendEXT)vkGetDeviceProcAddr(device, "vkRigmeshSwitchBackendEXT");
    assert(get_status != NULL && switch_backend != NULL);

    assert(switch_backend(device, "peer-phone:adreno.0", "live_test_switch") == VK_SUCCESS);
    RigmeshPoolStatusEXT st;
    assert(get_status(device, &st) == VK_SUCCESS);
    assert(st.switch_count == 1 && st.switched_without_restart == 1);
    assert(strcmp(st.active_backend, "peer-phone:adreno.0") == 0);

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

    assert(switch_backend(device, "local:igpu.0", "return_local") == VK_SUCCESS);
    assert(get_status(device, &st) == VK_SUCCESS);
    assert(st.switch_count == 2 && st.frame_index == 2);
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

static int run_real_compute_test(void) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    setup_instance_and_device(&instance, &phys, &device, &queue);

    PFN_vkRigmeshGetPoolStatusEXT get_status =
        (PFN_vkRigmeshGetPoolStatusEXT)vkGetDeviceProcAddr(device, "vkRigmeshGetPoolStatusEXT");
    PFN_vkRigmeshSwitchBackendEXT switch_backend =
        (PFN_vkRigmeshSwitchBackendEXT)vkGetDeviceProcAddr(device, "vkRigmeshSwitchBackendEXT");
    PFN_vkRigmeshGetBackendMetricsEXT get_metrics =
        (PFN_vkRigmeshGetBackendMetricsEXT)vkGetDeviceProcAddr(device, "vkRigmeshGetBackendMetricsEXT");
    assert(get_status != NULL && switch_backend != NULL && get_metrics != NULL);

    RigmeshBackendMetricsEXT metrics;
    assert(get_metrics(device, &metrics) == VK_SUCCESS);
    assert(metrics.loaded_backend_count == 2);
    assert(metrics.active_backend_index == 0);
    assert(metrics.active_icd_device_name[0] != '\0');
    printf("Loaded %u real Vulkan ICD backends; active[0]=%s\n",
           metrics.loaded_backend_count, metrics.active_icd_device_name);

    const VkDeviceSize buf_size = 4 * sizeof(uint32_t);
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    assert(vkCreateBuffer(device, &bci, NULL, &buf) == VK_SUCCESS);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    assert(vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
    assert(vkBindBufferMemory(device, buf, mem, 0) == VK_SUCCESS);

    uint32_t *values = NULL;
    assert(vkMapMemory(device, mem, 0, buf_size, 0, (void **)&values) == VK_SUCCESS);
    values[0] = 1;
    values[1] = 2;
    values[2] = 3;
    values[3] = 4;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(kAdd100ComputeSpv),
        .pCode = kAdd100ComputeSpv,
    };
    VkShaderModule shader = VK_NULL_HANDLE;
    assert(vkCreateShaderModule(device, &smci, NULL, &shader) == VK_SUCCESS);

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    assert(vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl) == VK_SUCCESS);

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    assert(vkCreatePipelineLayout(device, &plci, NULL, &pipe_layout) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName = "main",
        },
        .layout = pipe_layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    assert(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline) == VK_SUCCESS);

    VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    assert(vkCreateDescriptorPool(device, &dpci, NULL, &desc_pool) == VK_SUCCESS);

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    assert(vkAllocateDescriptorSets(device, &dsai, &desc_set) == VK_SUCCESS);

    VkDescriptorBufferInfo dbi = {.buffer = buf, .offset = 0, .range = buf_size};
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = desc_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(device, 1, &write, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = 0};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    assert(vkCreateCommandPool(device, &cmdpci, NULL, &cmd_pool) == VK_SUCCESS);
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
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, NULL);
    vkCmdDispatch(cmd, 4, 1, 1);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    assert(vkCreateFence(device, &fci, NULL, &fence) == VK_SUCCESS);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};

    /* Frame 1 on real backend 0 (local:lvp.0) */
    assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) == VK_SUCCESS);
    assert(values[0] == 101 && values[1] == 102 && values[2] == 103 && values[3] == 104);
    assert(get_metrics(device, &metrics) == VK_SUCCESS);
    assert(metrics.per_backend_submits[0] == 1 && metrics.per_backend_submits[1] == 0);
    printf("Frame 1 [backend 0]: [%u, %u, %u, %u]\n", values[0], values[1], values[2], values[3]);

    /* Hot-switch live to backend 1 (local:lvp.1) WITHOUT recreating device, buffer, pipeline, or descriptor set */
    assert(switch_backend(device, "local:lvp.1", "live_compute_migration") == VK_SUCCESS);
    assert(vkResetFences(device, 1, &fence) == VK_SUCCESS);

    /* Frame 2 reuses the exact same command buffer & handles on backend 1 */
    assert(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) == VK_SUCCESS);
    assert(values[0] == 201 && values[1] == 202 && values[2] == 203 && values[3] == 204);

    assert(get_metrics(device, &metrics) == VK_SUCCESS);
    assert(metrics.real_backend_submits == 2);
    assert(metrics.shadow_fallback_submits == 0);
    assert(metrics.per_backend_submits[0] == 1 && metrics.per_backend_submits[1] == 1);
    assert(metrics.active_backend_index == 1);

    RigmeshPoolStatusEXT st;
    assert(get_status(device, &st) == VK_SUCCESS);
    assert(st.switch_count == 1 && st.frame_index == 2 && st.switched_without_restart == 1);
    assert(strcmp(st.active_backend, "local:lvp.1") == 0);
    printf("Frame 2 [backend 1]: [%u, %u, %u, %u] | real_submits=%u switches=%u icd=%s\n",
           values[0], values[1], values[2], values[3],
           metrics.real_backend_submits, st.switch_count, metrics.active_icd_device_name);

    vkUnmapMemory(device, mem);
    vkDestroyFence(device, fence, NULL);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkFreeDescriptorSets(device, desc_pool, 1, &desc_set);
    vkDestroyDescriptorPool(device, desc_pool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyPipelineLayout(device, pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyBuffer(device, buf, NULL);
    vkFreeMemory(device, mem, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}

static int run_bridge_poll_test(void) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    setup_instance_and_device(&instance, &phys, &device, &queue);

    PFN_vkRigmeshGetPoolStatusEXT get_status =
        (PFN_vkRigmeshGetPoolStatusEXT)vkGetDeviceProcAddr(device, "vkRigmeshGetPoolStatusEXT");
    assert(get_status != NULL);

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);

    RigmeshPoolStatusEXT st;
    assert(get_status(device, &st) == VK_SUCCESS);
    printf("BRIDGE_POLL active=%s switches=%u frames=%u no_restart=%u\n",
           st.active_backend, st.switch_count, st.frame_index, st.switched_without_restart);

    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--real-compute") == 0) {
        return run_real_compute_test();
    }
    if (argc > 1 && strcmp(argv[1], "--bridge-poll") == 0) {
        return run_bridge_poll_test();
    }
    return run_shadow_test();
}
