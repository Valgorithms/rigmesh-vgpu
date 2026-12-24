#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vk_icd.h>
#include <vulkan/vulkan.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#define RIGMESH_EXPORT
typedef HMODULE RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return LoadLibraryA(path); }
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) FreeLibrary(h); }
static FARPROC rigmesh_dlsym_raw(RigmeshLibHandle h, const char *sym) { return GetProcAddress(h, sym); }
#define RIGMESH_LOAD_SYM(dst, lib, name) do { FARPROC _p = rigmesh_dlsym_raw((lib), (name)); memcpy(&(dst), &_p, sizeof(dst)); } while (0)
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define RIGMESH_EXPORT __attribute__((visibility("default")))
typedef void *RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) dlclose(h); }
static void *rigmesh_dlsym_raw(RigmeshLibHandle h, const char *sym) { return dlsym(h, sym); }
#define RIGMESH_LOAD_SYM(dst, lib, name) do { void *_p = rigmesh_dlsym_raw((lib), (name)); memcpy(&(dst), &_p, sizeof(dst)); } while (0)
#endif

#define RIGMESH_MAX_BACKENDS 8
#define RIGMESH_MAX_CMDS 256
#define RIGMESH_MAX_BINDINGS 16
#define RIGMESH_MAX_SET_LAYOUTS 8
#define RIGMESH_MAX_BARRIERS 8
#define RIGMESH_MAX_TRACKED_BUFS 64
#define RIGMESH_BACKEND_LEN 128
#define RIGMESH_ENTRY_LEN 64

typedef enum RigmeshCmdKind {
    RIGMESH_CMD_COPY_BUFFER = 1,
    RIGMESH_CMD_FILL_BUFFER = 2,
    RIGMESH_CMD_BIND_PIPELINE = 3,
    RIGMESH_CMD_BIND_DESCRIPTOR_SETS = 4,
    RIGMESH_CMD_DISPATCH = 5,
    RIGMESH_CMD_PIPELINE_BARRIER = 6
} RigmeshCmdKind;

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

typedef struct RigmeshNativeBackend {
    int loaded;
    char backend_key[RIGMESH_BACKEND_LEN];
    char icd_device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    RigmeshLibHandle lib;

    PFN_vk_icdNegotiateLoaderICDInterfaceVersion negotiate;
    PFN_vk_icdGetInstanceProcAddr get_instance_proc_addr;

    PFN_vkCreateInstance create_instance;
    PFN_vkDestroyInstance destroy_instance;
    PFN_vkEnumeratePhysicalDevices enumerate_physical_devices;
    PFN_vkGetPhysicalDeviceProperties get_physical_device_properties;
    PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_family_properties;
    PFN_vkCreateDevice create_device;
    PFN_vkGetDeviceProcAddr get_device_proc_addr;

    PFN_vkDestroyDevice destroy_device;
    PFN_vkGetDeviceQueue get_device_queue;
    PFN_vkCreateBuffer create_buffer;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements;
    PFN_vkAllocateMemory allocate_memory;
    PFN_vkFreeMemory free_memory;
    PFN_vkBindBufferMemory bind_buffer_memory;
    PFN_vkMapMemory map_memory;
    PFN_vkUnmapMemory unmap_memory;
    PFN_vkCreateShaderModule create_shader_module;
    PFN_vkDestroyShaderModule destroy_shader_module;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout;
    PFN_vkCreatePipelineLayout create_pipeline_layout;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout;
    PFN_vkCreateComputePipelines create_compute_pipelines;
    PFN_vkDestroyPipeline destroy_pipeline;
    PFN_vkCreateDescriptorPool create_descriptor_pool;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets;
    PFN_vkUpdateDescriptorSets update_descriptor_sets;
    PFN_vkCreateCommandPool create_command_pool;
    PFN_vkDestroyCommandPool destroy_command_pool;
    PFN_vkAllocateCommandBuffers allocate_command_buffers;
    PFN_vkFreeCommandBuffers free_command_buffers;
    PFN_vkBeginCommandBuffer begin_command_buffer;
    PFN_vkEndCommandBuffer end_command_buffer;
    PFN_vkResetCommandBuffer reset_command_buffer;
    PFN_vkCmdCopyBuffer cmd_copy_buffer;
    PFN_vkCmdFillBuffer cmd_fill_buffer;
    PFN_vkCmdBindPipeline cmd_bind_pipeline;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets;
    PFN_vkCmdDispatch cmd_dispatch;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier;
    PFN_vkCreateFence create_fence;
    PFN_vkDestroyFence destroy_fence;
    PFN_vkWaitForFences wait_for_fences;
    PFN_vkResetFences reset_fences;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkQueueWaitIdle queue_wait_idle;
    PFN_vkDeviceWaitIdle device_wait_idle;

    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t queue_family_index;
    VkDevice device;
    VkQueue queue;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
} RigmeshNativeBackend;

typedef struct RigmeshDevice RigmeshDevice;

typedef struct RigmeshMemory {
    uint8_t *host_ptr;
    VkDeviceSize size;
    int mapped;
} RigmeshMemory;

typedef struct RigmeshBuffer {
    RigmeshDevice *device;
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    RigmeshMemory *memory;
    VkDeviceSize memory_offset;
    VkBuffer real_buf[RIGMESH_MAX_BACKENDS];
    VkDeviceMemory real_mem[RIGMESH_MAX_BACKENDS];
    VkDeviceSize real_alloc_size[RIGMESH_MAX_BACKENDS];
} RigmeshBuffer;

typedef struct RigmeshShaderModule {
    RigmeshDevice *device;
    uint32_t *code;
    size_t code_size;
    VkShaderModule real_module[RIGMESH_MAX_BACKENDS];
} RigmeshShaderModule;

typedef struct RigmeshDescriptorSetLayout {
    RigmeshDevice *device;
    uint32_t binding_count;
    VkDescriptorSetLayoutBinding *bindings;
    VkDescriptorSetLayout real_layout[RIGMESH_MAX_BACKENDS];
} RigmeshDescriptorSetLayout;

typedef struct RigmeshPipelineLayout {
    RigmeshDevice *device;
    uint32_t set_layout_count;
    RigmeshDescriptorSetLayout *set_layouts[RIGMESH_MAX_SET_LAYOUTS];
    VkPipelineLayout real_layout[RIGMESH_MAX_BACKENDS];
} RigmeshPipelineLayout;

typedef struct RigmeshPipeline {
    RigmeshDevice *device;
    VkPipelineBindPoint bind_point;
    RigmeshShaderModule *shader_module;
    RigmeshPipelineLayout *layout;
    char entry_name[RIGMESH_ENTRY_LEN];
    VkPipeline real_pipeline[RIGMESH_MAX_BACKENDS];
} RigmeshPipeline;

typedef struct RigmeshDescriptorPool {
    RigmeshDevice *device;
    uint32_t max_sets;
    uint32_t pool_size_count;
    VkDescriptorPoolSize *pool_sizes;
    VkDescriptorPool real_pool[RIGMESH_MAX_BACKENDS];
} RigmeshDescriptorPool;

typedef struct RigmeshDescriptorBindingState {
    int used;
    uint32_t binding;
    VkDescriptorType descriptor_type;
    RigmeshBuffer *buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} RigmeshDescriptorBindingState;

typedef struct RigmeshDescriptorSet {
    RigmeshDevice *device;
    RigmeshDescriptorPool *pool;
    RigmeshDescriptorSetLayout *layout;
    RigmeshDescriptorBindingState bindings[RIGMESH_MAX_BINDINGS];
    uint8_t dirty[RIGMESH_MAX_BACKENDS];
    VkDescriptorSet real_set[RIGMESH_MAX_BACKENDS];
} RigmeshDescriptorSet;

typedef struct RigmeshBufferBarrierCopy {
    VkAccessFlags src_access_mask;
    VkAccessFlags dst_access_mask;
    uint32_t src_queue_family;
    uint32_t dst_queue_family;
    RigmeshBuffer *buffer;
    VkDeviceSize offset;
    VkDeviceSize size;
} RigmeshBufferBarrierCopy;

typedef struct RigmeshCmd {
    RigmeshCmdKind kind;
    RigmeshBuffer *src;
    RigmeshBuffer *dst;
    VkDeviceSize src_offset;
    VkDeviceSize dst_offset;
    VkDeviceSize size;
    uint32_t fill_data;
    VkPipelineBindPoint bind_point;
    RigmeshPipeline *pipeline;
    RigmeshPipelineLayout *pipeline_layout;
    uint32_t first_set;
    uint32_t set_count;
    RigmeshDescriptorSet *sets[RIGMESH_MAX_SET_LAYOUTS];
    uint32_t group_x;
    uint32_t group_y;
    uint32_t group_z;
    VkPipelineStageFlags src_stage_mask;
    VkPipelineStageFlags dst_stage_mask;
    VkDependencyFlags dependency_flags;
    uint32_t barrier_count;
    RigmeshBufferBarrierCopy barriers[RIGMESH_MAX_BARRIERS];
} RigmeshCmd;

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
    uint32_t backend_count;
    int32_t active_backend_index;
    uint32_t real_backend_submits;
    uint32_t shadow_fallback_submits;
    uint32_t per_backend_submits[RIGMESH_MAX_BACKENDS];
    RigmeshNativeBackend backends[RIGMESH_MAX_BACKENDS];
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

static const char *rigmesh_session_id(void) {
    const char *sid = getenv("RIGMESH_VGPU_SESSION_ID");
    return (sid != NULL && sid[0] != '\0') ? sid : "icd-default";
}

static int rigmesh_find_mem_type(
    const VkPhysicalDeviceMemoryProperties *props,
    uint32_t type_bits,
    VkMemoryPropertyFlags required_flags,
    VkMemoryPropertyFlags preferred_flags
) {
    int fallback = -1;
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        if ((type_bits & (1U << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags f = props->memoryTypes[i].propertyFlags;
        if ((f & required_flags) == required_flags) {
            if ((f & preferred_flags) == preferred_flags) {
                return (int)i;
            }
            if (fallback < 0) {
                fallback = (int)i;
            }
        }
    }
    return fallback;
}

static int rigmesh_read_exact(
#ifdef _WIN32
    SOCKET fd,
#else
    int fd,
#endif
    uint8_t *buf,
    size_t len
) {
    size_t got = 0;
    while (got < len) {
#ifdef _WIN32
        int n = recv(fd, (char *)(buf + got), (int)(len - got), 0);
#else
        ssize_t n = recv(fd, buf + got, len - got, 0);
#endif
        if (n <= 0) {
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

static int rigmesh_send_all(
#ifdef _WIN32
    SOCKET fd,
#else
    int fd,
#endif
    const uint8_t *buf,
    size_t len
) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = send(fd, (const char *)(buf + sent), (int)(len - sent), 0);
#else
        ssize_t n = send(fd, buf + sent, len - sent, 0);
#endif
        if (n <= 0) {
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int rigmesh_bridge_exchange(const char *json_req, char *json_resp, size_t resp_cap) {
    const char *addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    if (addr == NULL || addr[0] == '\0') {
        return -1;
    }
    if (json_resp != NULL && resp_cap > 0) {
        json_resp[0] = '\0';
    }

    char host[64];
    const char *colon = strrchr(addr, ':');
    if (colon == NULL) {
        return -1;
    }
    size_t host_len = (size_t)(colon - addr);
    if (host_len == 0 || host_len >= sizeof(host)) {
        return -1;
    }
    memcpy(host, addr, host_len);
    host[host_len] = '\0';
    int port = atoi(colon + 1);
    if (port <= 0 || port > 65535) {
        return -1;
    }

    size_t jlen = strlen(json_req);
    int ok = -1;

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return -1;
    }
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) {
        WSACleanup();
        return -1;
    }
    DWORD timeout_ms = 200;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 200000;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &sin.sin_addr) == 1 &&
        connect(fd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
        uint8_t prefix[12];
        uint32_t hlen_be = htonl((uint32_t)jlen);
        uint32_t plen_be = 0;
        memcpy(prefix, "RM01", 4);
        memcpy(prefix + 4, &hlen_be, 4);
        memcpy(prefix + 8, &plen_be, 4);

        if (rigmesh_send_all(fd, prefix, sizeof(prefix)) == 0 &&
            rigmesh_send_all(fd, (const uint8_t *)json_req, jlen) == 0) {
            if (json_resp != NULL && resp_cap > 1) {
                uint8_t rprefix[12];
                if (rigmesh_read_exact(fd, rprefix, sizeof(rprefix)) == 0 &&
                    memcmp(rprefix, "RM01", 4) == 0) {
                    uint32_t rhl_be = 0;
                    uint32_t rpl_be = 0;
                    memcpy(&rhl_be, rprefix + 4, 4);
                    memcpy(&rpl_be, rprefix + 8, 4);
                    uint32_t rhl = ntohl(rhl_be);
                    uint32_t rpl = ntohl(rpl_be);
                    if (rhl < resp_cap && rpl == 0) {
                        if (rigmesh_read_exact(fd, (uint8_t *)json_resp, rhl) == 0) {
                            json_resp[rhl] = '\0';
                            ok = 0;
                        }
                    }
                }
            } else {
                ok = 0;
            }
        }
    }

#ifdef _WIN32
    closesocket(fd);
    WSACleanup();
#else
    close(fd);
#endif
    return ok;
}

static int rigmesh_extract_json_string(const char *json, const char *key, char *out, size_t out_cap) {
    char pattern[96];
    int plen = snprintf(pattern, sizeof(pattern), "\"%s\":\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pattern)) {
        return 0;
    }
    const char *start = strstr(json, pattern);
    if (start == NULL) {
        return 0;
    }
    start += plen;
    size_t i = 0;
    while (*start != '\0' && *start != '"' && i + 1 < out_cap) {
        if (*start == '\\' && start[1] != '\0') {
            start++;
        }
        out[i++] = *start++;
    }
    out[i] = '\0';
    return i > 0;
}

static void rigmesh_bridge_open_session(void) {
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token == NULL || token[0] == '\0') {
        return;
    }
    char req[512];
    char resp[1024];
    int n = snprintf(
        req,
        sizeof(req),
        "{\"op\":\"open_session\",\"token\":\"%s\",\"session_id\":\"%s\",\"application_id\":\"vulkan-icd\"}",
        token,
        rigmesh_session_id()
    );
    if (n > 0 && (size_t)n < sizeof(req)) {
        (void)rigmesh_bridge_exchange(req, resp, sizeof(resp));
    }
}

static void rigmesh_notify_bridge(const char *backend_key, const char *reason) {
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token == NULL || token[0] == '\0') {
        return;
    }
    char req[512];
    char resp[1024];
    int n = snprintf(
        req,
        sizeof(req),
        "{\"op\":\"switch_backend\",\"token\":\"%s\",\"session_id\":\"%s\",\"target_backend_key\":\"%s\",\"reason\":\"%s\"}",
        token,
        rigmesh_session_id(),
        backend_key,
        reason != NULL ? reason : "icd_live_switch"
    );
    if (n > 0 && (size_t)n < sizeof(req)) {
        (void)rigmesh_bridge_exchange(req, resp, sizeof(resp));
    }
}

static int rigmesh_find_backend_index(const RigmeshDevice *dev, const char *backend_key) {
    for (uint32_t i = 0; i < dev->backend_count; i++) {
        if (dev->backends[i].loaded && strcmp(dev->backends[i].backend_key, backend_key) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void rigmesh_switch_backend_internal(
    RigmeshDevice *dev,
    const char *backend_key,
    const char *reason,
    int notify_bridge
) {
    if (dev->active_backend_index >= 0 && (uint32_t)dev->active_backend_index < dev->backend_count) {
        RigmeshNativeBackend *cur = &dev->backends[dev->active_backend_index];
        if (cur->loaded && cur->queue_wait_idle != NULL && cur->queue != VK_NULL_HANDLE) {
            (void)cur->queue_wait_idle(cur->queue);
        }
    }

    int next_idx = rigmesh_find_backend_index(dev, backend_key);
    dev->active_backend_index = next_idx;
    snprintf(dev->active_backend, sizeof(dev->active_backend), "%s", backend_key);
    dev->switch_count++;
    dev->switched_without_restart = 1;

    if (notify_bridge) {
        rigmesh_notify_bridge(backend_key, reason);
    }
}

static void rigmesh_bridge_poll_switch(RigmeshDevice *dev) {
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token == NULL || token[0] == '\0') {
        return;
    }
    char req[384];
    char resp[1024];
    int n = snprintf(
        req,
        sizeof(req),
        "{\"op\":\"poll_switch\",\"token\":\"%s\",\"session_id\":\"%s\"}",
        token,
        rigmesh_session_id()
    );
    if (n <= 0 || (size_t)n >= sizeof(req)) {
        return;
    }
    if (rigmesh_bridge_exchange(req, resp, sizeof(resp)) != 0) {
        return;
    }
    if (strstr(resp, "\"ok\":true") == NULL) {
        return;
    }
    char desired[RIGMESH_BACKEND_LEN];
    if (rigmesh_extract_json_string(resp, "active_backend_key", desired, sizeof(desired)) &&
        strcmp(desired, dev->active_backend) != 0) {
        rigmesh_switch_backend_internal(dev, desired, "bridge_poll_switch", 0);
    }
}

static void rigmesh_backend_destroy(RigmeshNativeBackend *nb) {
    if (!nb->loaded) {
        return;
    }
    if (nb->device != VK_NULL_HANDLE) {
        if (nb->device_wait_idle != NULL) {
            (void)nb->device_wait_idle(nb->device);
        }
        if (nb->fence != VK_NULL_HANDLE && nb->destroy_fence != NULL) {
            nb->destroy_fence(nb->device, nb->fence, NULL);
        }
        if (nb->cmd_buf != VK_NULL_HANDLE && nb->cmd_pool != VK_NULL_HANDLE && nb->free_command_buffers != NULL) {
            nb->free_command_buffers(nb->device, nb->cmd_pool, 1, &nb->cmd_buf);
        }
        if (nb->cmd_pool != VK_NULL_HANDLE && nb->destroy_command_pool != NULL) {
            nb->destroy_command_pool(nb->device, nb->cmd_pool, NULL);
        }
        if (nb->destroy_device != NULL) {
            nb->destroy_device(nb->device, NULL);
        }
    }
    if (nb->instance != VK_NULL_HANDLE && nb->destroy_instance != NULL) {
        nb->destroy_instance(nb->instance, NULL);
    }
    if (nb->lib != NULL) {
        rigmesh_dlclose(nb->lib);
    }
    memset(nb, 0, sizeof(*nb));
}

static int rigmesh_backend_load_one(RigmeshNativeBackend *nb, const char *backend_key, const char *lib_path) {
    memset(nb, 0, sizeof(*nb));
    snprintf(nb->backend_key, sizeof(nb->backend_key), "%s", backend_key);

    nb->lib = rigmesh_dlopen(lib_path);
    if (nb->lib == NULL) {
        return -1;
    }

    RIGMESH_LOAD_SYM(nb->negotiate, nb->lib, "vk_icdNegotiateLoaderICDInterfaceVersion");
    RIGMESH_LOAD_SYM(nb->get_instance_proc_addr, nb->lib, "vk_icdGetInstanceProcAddr");
    if (nb->get_instance_proc_addr == NULL) {
        rigmesh_dlclose(nb->lib);
        memset(nb, 0, sizeof(*nb));
        return -1;
    }

    if (nb->negotiate != NULL) {
        uint32_t ver = 5;
        if (nb->negotiate(&ver) != VK_SUCCESS) {
            rigmesh_dlclose(nb->lib);
            memset(nb, 0, sizeof(*nb));
            return -1;
        }
    }

    nb->create_instance = (PFN_vkCreateInstance)nb->get_instance_proc_addr(VK_NULL_HANDLE, "vkCreateInstance");
    if (nb->create_instance == NULL) {
        rigmesh_dlclose(nb->lib);
        memset(nb, 0, sizeof(*nb));
        return -1;
    }

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rigmesh-vgpu-proxy";
    app.applicationVersion = VK_MAKE_VERSION(0, 2, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (nb->create_instance(&ici, NULL, &nb->instance) != VK_SUCCESS || nb->instance == VK_NULL_HANDLE) {
        rigmesh_dlclose(nb->lib);
        memset(nb, 0, sizeof(*nb));
        return -1;
    }

    nb->loaded = 1;
    nb->destroy_instance = (PFN_vkDestroyInstance)nb->get_instance_proc_addr(nb->instance, "vkDestroyInstance");
    nb->enumerate_physical_devices = (PFN_vkEnumeratePhysicalDevices)nb->get_instance_proc_addr(nb->instance, "vkEnumeratePhysicalDevices");
    nb->get_physical_device_properties = (PFN_vkGetPhysicalDeviceProperties)nb->get_instance_proc_addr(nb->instance, "vkGetPhysicalDeviceProperties");
    nb->get_physical_device_memory_properties = (PFN_vkGetPhysicalDeviceMemoryProperties)nb->get_instance_proc_addr(nb->instance, "vkGetPhysicalDeviceMemoryProperties");
    nb->get_queue_family_properties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)nb->get_instance_proc_addr(nb->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    nb->create_device = (PFN_vkCreateDevice)nb->get_instance_proc_addr(nb->instance, "vkCreateDevice");
    nb->get_device_proc_addr = (PFN_vkGetDeviceProcAddr)nb->get_instance_proc_addr(nb->instance, "vkGetDeviceProcAddr");

    if (nb->enumerate_physical_devices == NULL || nb->get_physical_device_properties == NULL ||
        nb->get_physical_device_memory_properties == NULL || nb->get_queue_family_properties == NULL ||
        nb->create_device == NULL || nb->get_device_proc_addr == NULL) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    uint32_t pd_count = 0;
    if (nb->enumerate_physical_devices(nb->instance, &pd_count, NULL) != VK_SUCCESS || pd_count == 0) {
        rigmesh_backend_destroy(nb);
        return -1;
    }
    VkPhysicalDevice pd_list[4];
    if (pd_count > 4) {
        pd_count = 4;
    }
    if (nb->enumerate_physical_devices(nb->instance, &pd_count, pd_list) != VK_SUCCESS && pd_count == 0) {
        rigmesh_backend_destroy(nb);
        return -1;
    }
    nb->physical_device = pd_list[0];

    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    nb->get_physical_device_properties(nb->physical_device, &props);
    snprintf(nb->icd_device_name, sizeof(nb->icd_device_name), "%s", props.deviceName);
    nb->get_physical_device_memory_properties(nb->physical_device, &nb->mem_props);

    uint32_t qf_count = 0;
    nb->get_queue_family_properties(nb->physical_device, &qf_count, NULL);
    if (qf_count == 0) {
        rigmesh_backend_destroy(nb);
        return -1;
    }
    if (qf_count > 16) {
        qf_count = 16;
    }
    VkQueueFamilyProperties qfs[16];
    nb->get_queue_family_properties(nb->physical_device, &qf_count, qfs);

    uint32_t chosen_qf = 0;
    int found_both = 0;
    int found_compute = 0;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
            (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            chosen_qf = i;
            found_both = 1;
            break;
        }
        if (!found_compute && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            chosen_qf = i;
            found_compute = 1;
        }
    }
    (void)found_both;
    nb->queue_family_index = chosen_qf;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = nb->queue_family_index;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (nb->create_device(nb->physical_device, &dci, NULL, &nb->device) != VK_SUCCESS || nb->device == VK_NULL_HANDLE) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

#define RM_LOAD_DEV(field, fn_type, name) \
    nb->field = (fn_type)nb->get_device_proc_addr(nb->device, name)

    RM_LOAD_DEV(destroy_device, PFN_vkDestroyDevice, "vkDestroyDevice");
    RM_LOAD_DEV(get_device_queue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
    RM_LOAD_DEV(create_buffer, PFN_vkCreateBuffer, "vkCreateBuffer");
    RM_LOAD_DEV(destroy_buffer, PFN_vkDestroyBuffer, "vkDestroyBuffer");
    RM_LOAD_DEV(get_buffer_memory_requirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    RM_LOAD_DEV(allocate_memory, PFN_vkAllocateMemory, "vkAllocateMemory");
    RM_LOAD_DEV(free_memory, PFN_vkFreeMemory, "vkFreeMemory");
    RM_LOAD_DEV(bind_buffer_memory, PFN_vkBindBufferMemory, "vkBindBufferMemory");
    RM_LOAD_DEV(map_memory, PFN_vkMapMemory, "vkMapMemory");
    RM_LOAD_DEV(unmap_memory, PFN_vkUnmapMemory, "vkUnmapMemory");
    RM_LOAD_DEV(create_shader_module, PFN_vkCreateShaderModule, "vkCreateShaderModule");
    RM_LOAD_DEV(destroy_shader_module, PFN_vkDestroyShaderModule, "vkDestroyShaderModule");
    RM_LOAD_DEV(create_descriptor_set_layout, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    RM_LOAD_DEV(destroy_descriptor_set_layout, PFN_vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    RM_LOAD_DEV(create_pipeline_layout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout");
    RM_LOAD_DEV(destroy_pipeline_layout, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
    RM_LOAD_DEV(create_compute_pipelines, PFN_vkCreateComputePipelines, "vkCreateComputePipelines");
    RM_LOAD_DEV(destroy_pipeline, PFN_vkDestroyPipeline, "vkDestroyPipeline");
    RM_LOAD_DEV(create_descriptor_pool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool");
    RM_LOAD_DEV(destroy_descriptor_pool, PFN_vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
    RM_LOAD_DEV(allocate_descriptor_sets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
    RM_LOAD_DEV(update_descriptor_sets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
    RM_LOAD_DEV(create_command_pool, PFN_vkCreateCommandPool, "vkCreateCommandPool");
    RM_LOAD_DEV(destroy_command_pool, PFN_vkDestroyCommandPool, "vkDestroyCommandPool");
    RM_LOAD_DEV(allocate_command_buffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
    RM_LOAD_DEV(free_command_buffers, PFN_vkFreeCommandBuffers, "vkFreeCommandBuffers");
    RM_LOAD_DEV(begin_command_buffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer");
    RM_LOAD_DEV(end_command_buffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer");
    RM_LOAD_DEV(reset_command_buffer, PFN_vkResetCommandBuffer, "vkResetCommandBuffer");
    RM_LOAD_DEV(cmd_copy_buffer, PFN_vkCmdCopyBuffer, "vkCmdCopyBuffer");
    RM_LOAD_DEV(cmd_fill_buffer, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
    RM_LOAD_DEV(cmd_bind_pipeline, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
    RM_LOAD_DEV(cmd_bind_descriptor_sets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    RM_LOAD_DEV(cmd_dispatch, PFN_vkCmdDispatch, "vkCmdDispatch");
    RM_LOAD_DEV(cmd_pipeline_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
    RM_LOAD_DEV(create_fence, PFN_vkCreateFence, "vkCreateFence");
    RM_LOAD_DEV(destroy_fence, PFN_vkDestroyFence, "vkDestroyFence");
    RM_LOAD_DEV(wait_for_fences, PFN_vkWaitForFences, "vkWaitForFences");
    RM_LOAD_DEV(reset_fences, PFN_vkResetFences, "vkResetFences");
    RM_LOAD_DEV(queue_submit, PFN_vkQueueSubmit, "vkQueueSubmit");
    RM_LOAD_DEV(queue_wait_idle, PFN_vkQueueWaitIdle, "vkQueueWaitIdle");
    RM_LOAD_DEV(device_wait_idle, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");
#undef RM_LOAD_DEV

    if (nb->get_device_queue == NULL || nb->create_buffer == NULL || nb->allocate_memory == NULL ||
        nb->bind_buffer_memory == NULL || nb->map_memory == NULL || nb->unmap_memory == NULL ||
        nb->create_command_pool == NULL || nb->allocate_command_buffers == NULL ||
        nb->begin_command_buffer == NULL || nb->end_command_buffer == NULL ||
        nb->reset_command_buffer == NULL || nb->create_fence == NULL ||
        nb->wait_for_fences == NULL || nb->reset_fences == NULL || nb->queue_submit == NULL) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    nb->get_device_queue(nb->device, nb->queue_family_index, 0, &nb->queue);
    if (nb->queue == VK_NULL_HANDLE) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = nb->queue_family_index;
    if (nb->create_command_pool(nb->device, &cpci, NULL, &nb->cmd_pool) != VK_SUCCESS) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = nb->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (nb->allocate_command_buffers(nb->device, &cbai, &nb->cmd_buf) != VK_SUCCESS) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (nb->create_fence(nb->device, &fci, NULL, &nb->fence) != VK_SUCCESS) {
        rigmesh_backend_destroy(nb);
        return -1;
    }

    return 0;
}

static void rigmesh_load_configured_backends(RigmeshDevice *dev) {
    const char *spec = getenv("RIGMESH_VGPU_BACKENDS");
    if (spec == NULL || spec[0] == '\0') {
        dev->active_backend_index = -1;
        return;
    }

    size_t len = strlen(spec);
    char *copy = (char *)malloc(len + 1);
    if (copy == NULL) {
        dev->active_backend_index = -1;
        return;
    }
    memcpy(copy, spec, len + 1);

    char *cursor = copy;
    while (cursor != NULL && *cursor != '\0' && dev->backend_count < RIGMESH_MAX_BACKENDS) {
        char *comma = strchr(cursor, ',');
        if (comma != NULL) {
            *comma = '\0';
        }
        char *eq = strchr(cursor, '=');
        if (eq != NULL) {
            *eq = '\0';
            const char *key = cursor;
            const char *path = eq + 1;
            if (key[0] != '\0' && path[0] != '\0') {
                if (rigmesh_backend_load_one(&dev->backends[dev->backend_count], key, path) == 0) {
                    dev->backend_count++;
                }
            }
        }
        cursor = (comma != NULL) ? (comma + 1) : NULL;
    }
    free(copy);

    if (dev->backend_count > 0) {
        dev->active_backend_index = 0;
        snprintf(dev->active_backend, sizeof(dev->active_backend), "%s", dev->backends[0].backend_key);
    } else {
        dev->active_backend_index = -1;
    }
}

static VkResult rigmesh_ensure_buffer(RigmeshBuffer *buf, int bi) {
    if (buf == NULL || buf->device == NULL || bi < 0 || bi >= RIGMESH_MAX_BACKENDS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (buf->real_buf[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &buf->device->backends[bi];
    if (!nb->loaded) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = buf->size > 0 ? buf->size : 1;
    bci.usage = buf->usage |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer real_buf = VK_NULL_HANDLE;
    VkResult r = nb->create_buffer(nb->device, &bci, NULL, &real_buf);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    nb->get_buffer_memory_requirements(nb->device, real_buf, &req);

    int mtype = rigmesh_find_mem_type(
        &nb->mem_props,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
    if (mtype < 0) {
        nb->destroy_buffer(nb->device, real_buf, NULL);
        return VK_ERROR_MEMORY_MAP_FAILED;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size > 0 ? req.size : bci.size;
    mai.memoryTypeIndex = (uint32_t)mtype;

    VkDeviceMemory real_mem = VK_NULL_HANDLE;
    r = nb->allocate_memory(nb->device, &mai, NULL, &real_mem);
    if (r != VK_SUCCESS) {
        nb->destroy_buffer(nb->device, real_buf, NULL);
        return r;
    }

    r = nb->bind_buffer_memory(nb->device, real_buf, real_mem, 0);
    if (r != VK_SUCCESS) {
        nb->free_memory(nb->device, real_mem, NULL);
        nb->destroy_buffer(nb->device, real_buf, NULL);
        return r;
    }

    buf->real_buf[bi] = real_buf;
    buf->real_mem[bi] = real_mem;
    buf->real_alloc_size[bi] = mai.allocationSize;
    return VK_SUCCESS;
}

static VkResult rigmesh_ensure_shader_module(RigmeshShaderModule *sm, int bi) {
    if (sm == NULL || sm->device == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (sm->real_module[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &sm->device->backends[bi];
    if (!nb->loaded || nb->create_shader_module == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sm->code_size;
    smci.pCode = sm->code;
    return nb->create_shader_module(nb->device, &smci, NULL, &sm->real_module[bi]);
}

static VkResult rigmesh_ensure_desc_set_layout(RigmeshDescriptorSetLayout *dsl, int bi) {
    if (dsl == NULL || dsl->device == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (dsl->real_layout[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &dsl->device->backends[bi];
    if (!nb->loaded || nb->create_descriptor_set_layout == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorSetLayoutCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = dsl->binding_count;
    ci.pBindings = dsl->bindings;
    return nb->create_descriptor_set_layout(nb->device, &ci, NULL, &dsl->real_layout[bi]);
}

static VkResult rigmesh_ensure_pipeline_layout(RigmeshPipelineLayout *pl, int bi) {
    if (pl == NULL || pl->device == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pl->real_layout[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &pl->device->backends[bi];
    if (!nb->loaded || nb->create_pipeline_layout == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorSetLayout real_sets[RIGMESH_MAX_SET_LAYOUTS];
    memset(real_sets, 0, sizeof(real_sets));
    for (uint32_t i = 0; i < pl->set_layout_count; i++) {
        VkResult r = rigmesh_ensure_desc_set_layout(pl->set_layouts[i], bi);
        if (r != VK_SUCCESS) {
            return r;
        }
        real_sets[i] = pl->set_layouts[i]->real_layout[bi];
    }
    VkPipelineLayoutCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = pl->set_layout_count;
    ci.pSetLayouts = real_sets;
    return nb->create_pipeline_layout(nb->device, &ci, NULL, &pl->real_layout[bi]);
}

static VkResult rigmesh_ensure_pipeline(RigmeshPipeline *p, int bi) {
    if (p == NULL || p->device == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (p->real_pipeline[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &p->device->backends[bi];
    if (!nb->loaded || nb->create_compute_pipelines == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult r = rigmesh_ensure_shader_module(p->shader_module, bi);
    if (r != VK_SUCCESS) {
        return r;
    }
    r = rigmesh_ensure_pipeline_layout(p->layout, bi);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkComputePipelineCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = p->shader_module->real_module[bi];
    ci.stage.pName = p->entry_name;
    ci.layout = p->layout->real_layout[bi];
    return nb->create_compute_pipelines(nb->device, VK_NULL_HANDLE, 1, &ci, NULL, &p->real_pipeline[bi]);
}

static VkResult rigmesh_ensure_desc_pool(RigmeshDescriptorPool *dp, int bi) {
    if (dp == NULL || dp->device == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (dp->real_pool[bi] != VK_NULL_HANDLE) {
        return VK_SUCCESS;
    }
    RigmeshNativeBackend *nb = &dp->device->backends[bi];
    if (!nb->loaded || nb->create_descriptor_pool == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorPoolCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = dp->max_sets;
    ci.poolSizeCount = dp->pool_size_count;
    ci.pPoolSizes = dp->pool_sizes;
    return nb->create_descriptor_pool(nb->device, &ci, NULL, &dp->real_pool[bi]);
}

static VkResult rigmesh_ensure_desc_set(RigmeshDescriptorSet *ds, int bi) {
    if (ds == NULL || ds->device == NULL || ds->pool == NULL || ds->layout == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RigmeshNativeBackend *nb = &ds->device->backends[bi];
    if (!nb->loaded || nb->allocate_descriptor_sets == NULL || nb->update_descriptor_sets == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (ds->real_set[bi] == VK_NULL_HANDLE) {
        VkResult r = rigmesh_ensure_desc_pool(ds->pool, bi);
        if (r != VK_SUCCESS) {
            return r;
        }
        r = rigmesh_ensure_desc_set_layout(ds->layout, bi);
        if (r != VK_SUCCESS) {
            return r;
        }
        VkDescriptorSetAllocateInfo ai;
        memset(&ai, 0, sizeof(ai));
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = ds->pool->real_pool[bi];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &ds->layout->real_layout[bi];
        r = nb->allocate_descriptor_sets(nb->device, &ai, &ds->real_set[bi]);
        if (r != VK_SUCCESS) {
            return r;
        }
        ds->dirty[bi] = 1;
    }

    if (ds->dirty[bi]) {
        VkDescriptorBufferInfo buf_infos[RIGMESH_MAX_BINDINGS];
        VkWriteDescriptorSet writes[RIGMESH_MAX_BINDINGS];
        uint32_t wcount = 0;
        memset(buf_infos, 0, sizeof(buf_infos));
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < RIGMESH_MAX_BINDINGS; i++) {
            const RigmeshDescriptorBindingState *b = &ds->bindings[i];
            if (!b->used || b->buffer == NULL) {
                continue;
            }
            VkResult r = rigmesh_ensure_buffer(b->buffer, bi);
            if (r != VK_SUCCESS) {
                return r;
            }
            buf_infos[wcount].buffer = b->buffer->real_buf[bi];
            buf_infos[wcount].offset = b->offset;
            buf_infos[wcount].range = b->range;

            writes[wcount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[wcount].dstSet = ds->real_set[bi];
            writes[wcount].dstBinding = b->binding;
            writes[wcount].descriptorCount = 1;
            writes[wcount].descriptorType = b->descriptor_type;
            writes[wcount].pBufferInfo = &buf_infos[wcount];
            wcount++;
        }
        if (wcount > 0) {
            nb->update_descriptor_sets(nb->device, wcount, writes, 0, NULL);
        }
        ds->dirty[bi] = 0;
    }
    return VK_SUCCESS;
}

static void rigmesh_track_buffer(
    RigmeshBuffer **list,
    uint8_t *writable,
    uint32_t *count,
    RigmeshBuffer *buf,
    uint8_t is_writable
) {
    if (buf == NULL) {
        return;
    }
    for (uint32_t i = 0; i < *count; i++) {
        if (list[i] == buf) {
            if (is_writable) {
                writable[i] = 1;
            }
            return;
        }
    }
    if (*count < RIGMESH_MAX_TRACKED_BUFS) {
        list[*count] = buf;
        writable[*count] = is_writable;
        (*count)++;
    }
}

/* --- Instance & Physical Device Entry Points --- */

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
    pProperties->driverVersion = VK_MAKE_VERSION(0, 2, 0);
    pProperties->vendorID = 0x1D6B;
    pProperties->deviceID = 0x524D;
    pProperties->deviceType = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
    snprintf(pProperties->deviceName, sizeof(pProperties->deviceName), "%s", "Rigmesh Virtual Pooled GPU");
    pProperties->limits.maxMemoryAllocationCount = 4096;
    pProperties->limits.maxStorageBufferRange = 1024U * 1024U * 1024U;
    pProperties->limits.maxUniformBufferRange = 65536U;
    pProperties->limits.maxComputeWorkGroupCount[0] = 65535U;
    pProperties->limits.maxComputeWorkGroupCount[1] = 65535U;
    pProperties->limits.maxComputeWorkGroupCount[2] = 65535U;
    pProperties->limits.maxComputeWorkGroupInvocations = 1024U;
    pProperties->limits.maxComputeWorkGroupSize[0] = 1024U;
    pProperties->limits.maxComputeWorkGroupSize[1] = 1024U;
    pProperties->limits.maxComputeWorkGroupSize[2] = 64U;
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

/* --- Device Entry Points --- */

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
    dev->active_backend_index = -1;
    snprintf(dev->active_backend, sizeof(dev->active_backend), "%s", "local:dgpu.0");
    rigmesh_load_configured_backends(dev);
    rigmesh_bridge_open_session();
    *pDevice = (VkDevice)dev;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    if (dev != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            rigmesh_backend_destroy(&dev->backends[i]);
        }
        free(dev);
    }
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
    (void)pAllocator;
    RigmeshBuffer *buf = (RigmeshBuffer *)calloc(1, sizeof(RigmeshBuffer));
    if (buf == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    buf->device = (RigmeshDevice *)device;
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
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshBuffer *buf = (RigmeshBuffer *)(uintptr_t)buffer;
    if (buf != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (!nb->loaded) {
                continue;
            }
            if (buf->real_buf[i] != VK_NULL_HANDLE && nb->destroy_buffer != NULL) {
                nb->destroy_buffer(nb->device, buf->real_buf[i], NULL);
            }
            if (buf->real_mem[i] != VK_NULL_HANDLE && nb->free_memory != NULL) {
                nb->free_memory(nb->device, buf->real_mem[i], NULL);
            }
        }
        free(buf);
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkGetBufferMemoryRequirements(
    VkDevice device,
    VkBuffer buffer,
    VkMemoryRequirements *pMemoryRequirements
) {
    (void)device;
    RigmeshBuffer *buf = (RigmeshBuffer *)(uintptr_t)buffer;
    pMemoryRequirements->size = buf->size;
    pMemoryRequirements->alignment = 256;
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

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateShaderModule(
    VkDevice device,
    const VkShaderModuleCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkShaderModule *pShaderModule
) {
    (void)pAllocator;
    if (pCreateInfo == NULL || pCreateInfo->pCode == NULL || pCreateInfo->codeSize == 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RigmeshShaderModule *sm = (RigmeshShaderModule *)calloc(1, sizeof(RigmeshShaderModule));
    if (sm == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    sm->device = (RigmeshDevice *)device;
    sm->code_size = pCreateInfo->codeSize;
    sm->code = (uint32_t *)malloc(sm->code_size);
    if (sm->code == NULL) {
        free(sm);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    memcpy(sm->code, pCreateInfo->pCode, sm->code_size);
    *pShaderModule = (VkShaderModule)(uintptr_t)sm;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyShaderModule(
    VkDevice device,
    VkShaderModule shaderModule,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshShaderModule *sm = (RigmeshShaderModule *)(uintptr_t)shaderModule;
    if (sm != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (nb->loaded && sm->real_module[i] != VK_NULL_HANDLE && nb->destroy_shader_module != NULL) {
                nb->destroy_shader_module(nb->device, sm->real_module[i], NULL);
            }
        }
        free(sm->code);
        free(sm);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateDescriptorSetLayout(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDescriptorSetLayout *pSetLayout
) {
    (void)pAllocator;
    RigmeshDescriptorSetLayout *dsl = (RigmeshDescriptorSetLayout *)calloc(1, sizeof(RigmeshDescriptorSetLayout));
    if (dsl == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    dsl->device = (RigmeshDevice *)device;
    dsl->binding_count = pCreateInfo->bindingCount;
    if (dsl->binding_count > 0) {
        dsl->bindings = (VkDescriptorSetLayoutBinding *)calloc(dsl->binding_count, sizeof(VkDescriptorSetLayoutBinding));
        if (dsl->bindings == NULL) {
            free(dsl);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        memcpy(dsl->bindings, pCreateInfo->pBindings, dsl->binding_count * sizeof(VkDescriptorSetLayoutBinding));
    }
    *pSetLayout = (VkDescriptorSetLayout)(uintptr_t)dsl;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyDescriptorSetLayout(
    VkDevice device,
    VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshDescriptorSetLayout *dsl = (RigmeshDescriptorSetLayout *)(uintptr_t)descriptorSetLayout;
    if (dsl != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (nb->loaded && dsl->real_layout[i] != VK_NULL_HANDLE && nb->destroy_descriptor_set_layout != NULL) {
                nb->destroy_descriptor_set_layout(nb->device, dsl->real_layout[i], NULL);
            }
        }
        free(dsl->bindings);
        free(dsl);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreatePipelineLayout(
    VkDevice device,
    const VkPipelineLayoutCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkPipelineLayout *pPipelineLayout
) {
    (void)pAllocator;
    if (pCreateInfo->setLayoutCount > RIGMESH_MAX_SET_LAYOUTS) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    RigmeshPipelineLayout *pl = (RigmeshPipelineLayout *)calloc(1, sizeof(RigmeshPipelineLayout));
    if (pl == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    pl->device = (RigmeshDevice *)device;
    pl->set_layout_count = pCreateInfo->setLayoutCount;
    for (uint32_t i = 0; i < pl->set_layout_count; i++) {
        pl->set_layouts[i] = (RigmeshDescriptorSetLayout *)(uintptr_t)pCreateInfo->pSetLayouts[i];
    }
    *pPipelineLayout = (VkPipelineLayout)(uintptr_t)pl;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyPipelineLayout(
    VkDevice device,
    VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshPipelineLayout *pl = (RigmeshPipelineLayout *)(uintptr_t)pipelineLayout;
    if (pl != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (nb->loaded && pl->real_layout[i] != VK_NULL_HANDLE && nb->destroy_pipeline_layout != NULL) {
                nb->destroy_pipeline_layout(nb->device, pl->real_layout[i], NULL);
            }
        }
        free(pl);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateComputePipelines(
    VkDevice device,
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkComputePipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator,
    VkPipeline *pPipelines
) {
    (void)pipelineCache;
    (void)pAllocator;
    for (uint32_t i = 0; i < createInfoCount; i++) {
        RigmeshPipeline *p = (RigmeshPipeline *)calloc(1, sizeof(RigmeshPipeline));
        if (p == NULL) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        p->device = (RigmeshDevice *)device;
        p->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
        p->shader_module = (RigmeshShaderModule *)(uintptr_t)pCreateInfos[i].stage.module;
        p->layout = (RigmeshPipelineLayout *)(uintptr_t)pCreateInfos[i].layout;
        snprintf(p->entry_name, sizeof(p->entry_name), "%s", pCreateInfos[i].stage.pName != NULL ? pCreateInfos[i].stage.pName : "main");
        pPipelines[i] = (VkPipeline)(uintptr_t)p;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyPipeline(
    VkDevice device,
    VkPipeline pipeline,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshPipeline *p = (RigmeshPipeline *)(uintptr_t)pipeline;
    if (p != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (nb->loaded && p->real_pipeline[i] != VK_NULL_HANDLE && nb->destroy_pipeline != NULL) {
                nb->destroy_pipeline(nb->device, p->real_pipeline[i], NULL);
            }
        }
        free(p);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkCreateDescriptorPool(
    VkDevice device,
    const VkDescriptorPoolCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDescriptorPool *pDescriptorPool
) {
    (void)pAllocator;
    RigmeshDescriptorPool *dp = (RigmeshDescriptorPool *)calloc(1, sizeof(RigmeshDescriptorPool));
    if (dp == NULL) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    dp->device = (RigmeshDevice *)device;
    dp->max_sets = pCreateInfo->maxSets;
    dp->pool_size_count = pCreateInfo->poolSizeCount;
    if (dp->pool_size_count > 0) {
        dp->pool_sizes = (VkDescriptorPoolSize *)calloc(dp->pool_size_count, sizeof(VkDescriptorPoolSize));
        if (dp->pool_sizes == NULL) {
            free(dp);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        memcpy(dp->pool_sizes, pCreateInfo->pPoolSizes, dp->pool_size_count * sizeof(VkDescriptorPoolSize));
    }
    *pDescriptorPool = (VkDescriptorPool)(uintptr_t)dp;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkDestroyDescriptorPool(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    const VkAllocationCallbacks *pAllocator
) {
    (void)pAllocator;
    RigmeshDevice *dev = (RigmeshDevice *)device;
    RigmeshDescriptorPool *dp = (RigmeshDescriptorPool *)(uintptr_t)descriptorPool;
    if (dp != NULL) {
        for (uint32_t i = 0; i < dev->backend_count; i++) {
            RigmeshNativeBackend *nb = &dev->backends[i];
            if (nb->loaded && dp->real_pool[i] != VK_NULL_HANDLE && nb->destroy_descriptor_pool != NULL) {
                nb->destroy_descriptor_pool(nb->device, dp->real_pool[i], NULL);
            }
        }
        free(dp->pool_sizes);
        free(dp);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkAllocateDescriptorSets(
    VkDevice device,
    const VkDescriptorSetAllocateInfo *pAllocateInfo,
    VkDescriptorSet *pDescriptorSets
) {
    for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
        RigmeshDescriptorSet *ds = (RigmeshDescriptorSet *)calloc(1, sizeof(RigmeshDescriptorSet));
        if (ds == NULL) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        ds->device = (RigmeshDevice *)device;
        ds->pool = (RigmeshDescriptorPool *)(uintptr_t)pAllocateInfo->descriptorPool;
        ds->layout = (RigmeshDescriptorSetLayout *)(uintptr_t)pAllocateInfo->pSetLayouts[i];
        pDescriptorSets[i] = (VkDescriptorSet)(uintptr_t)ds;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkFreeDescriptorSets(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets
) {
    (void)device;
    (void)descriptorPool;
    for (uint32_t i = 0; i < descriptorSetCount; i++) {
        free((void *)(uintptr_t)pDescriptorSets[i]);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL rm_vkUpdateDescriptorSets(
    VkDevice device,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites,
    uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet *pDescriptorCopies
) {
    (void)device;
    (void)descriptorCopyCount;
    (void)pDescriptorCopies;
    for (uint32_t i = 0; i < descriptorWriteCount; i++) {
        const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
        RigmeshDescriptorSet *ds = (RigmeshDescriptorSet *)(uintptr_t)w->dstSet;
        if (ds == NULL || w->pBufferInfo == NULL || w->descriptorCount == 0) {
            continue;
        }
        int slot = -1;
        for (int s = 0; s < RIGMESH_MAX_BINDINGS; s++) {
            if (ds->bindings[s].used && ds->bindings[s].binding == w->dstBinding) {
                slot = s;
                break;
            }
            if (slot < 0 && !ds->bindings[s].used) {
                slot = s;
            }
        }
        if (slot >= 0) {
            ds->bindings[slot].used = 1;
            ds->bindings[slot].binding = w->dstBinding;
            ds->bindings[slot].descriptor_type = w->descriptorType;
            ds->bindings[slot].buffer = (RigmeshBuffer *)(uintptr_t)w->pBufferInfo[0].buffer;
            ds->bindings[slot].offset = w->pBufferInfo[0].offset;
            ds->bindings[slot].range = w->pBufferInfo[0].range;
            memset(ds->dirty, 1, sizeof(ds->dirty));
        }
    }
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
        memset(cmd, 0, sizeof(*cmd));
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
        memset(cmd, 0, sizeof(*cmd));
        cmd->kind = RIGMESH_CMD_FILL_BUFFER;
        cmd->dst = (RigmeshBuffer *)(uintptr_t)dstBuffer;
        cmd->dst_offset = dstOffset;
        cmd->size = size;
        cmd->fill_data = data;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdBindPipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline
) {
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    if (cb->cmd_count < RIGMESH_MAX_CMDS) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        memset(cmd, 0, sizeof(*cmd));
        cmd->kind = RIGMESH_CMD_BIND_PIPELINE;
        cmd->bind_point = pipelineBindPoint;
        cmd->pipeline = (RigmeshPipeline *)(uintptr_t)pipeline;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t *pDynamicOffsets
) {
    (void)dynamicOffsetCount;
    (void)pDynamicOffsets;
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    if (cb->cmd_count < RIGMESH_MAX_CMDS && descriptorSetCount <= RIGMESH_MAX_SET_LAYOUTS) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        memset(cmd, 0, sizeof(*cmd));
        cmd->kind = RIGMESH_CMD_BIND_DESCRIPTOR_SETS;
        cmd->bind_point = pipelineBindPoint;
        cmd->pipeline_layout = (RigmeshPipelineLayout *)(uintptr_t)layout;
        cmd->first_set = firstSet;
        cmd->set_count = descriptorSetCount;
        for (uint32_t i = 0; i < descriptorSetCount; i++) {
            cmd->sets[i] = (RigmeshDescriptorSet *)(uintptr_t)pDescriptorSets[i];
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    if (cb->cmd_count < RIGMESH_MAX_CMDS) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        memset(cmd, 0, sizeof(*cmd));
        cmd->kind = RIGMESH_CMD_DISPATCH;
        cmd->group_x = groupCountX;
        cmd->group_y = groupCountY;
        cmd->group_z = groupCountZ;
    }
}

static VKAPI_ATTR void VKAPI_CALL rm_vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier *pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier *pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier *pImageMemoryBarriers
) {
    (void)memoryBarrierCount;
    (void)pMemoryBarriers;
    (void)imageMemoryBarrierCount;
    (void)pImageMemoryBarriers;
    RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)commandBuffer;
    if (cb->cmd_count < RIGMESH_MAX_CMDS) {
        RigmeshCmd *cmd = &cb->cmds[cb->cmd_count++];
        memset(cmd, 0, sizeof(*cmd));
        cmd->kind = RIGMESH_CMD_PIPELINE_BARRIER;
        cmd->src_stage_mask = srcStageMask;
        cmd->dst_stage_mask = dstStageMask;
        cmd->dependency_flags = dependencyFlags;
        uint32_t n = bufferMemoryBarrierCount < RIGMESH_MAX_BARRIERS ? bufferMemoryBarrierCount : RIGMESH_MAX_BARRIERS;
        cmd->barrier_count = n;
        for (uint32_t i = 0; i < n; i++) {
            cmd->barriers[i].src_access_mask = pBufferMemoryBarriers[i].srcAccessMask;
            cmd->barriers[i].dst_access_mask = pBufferMemoryBarriers[i].dstAccessMask;
            cmd->barriers[i].src_queue_family = pBufferMemoryBarriers[i].srcQueueFamilyIndex;
            cmd->barriers[i].dst_queue_family = pBufferMemoryBarriers[i].dstQueueFamilyIndex;
            cmd->barriers[i].buffer = (RigmeshBuffer *)(uintptr_t)pBufferMemoryBarriers[i].buffer;
            cmd->barriers[i].offset = pBufferMemoryBarriers[i].offset;
            cmd->barriers[i].size = pBufferMemoryBarriers[i].size;
        }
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

static VkResult rigmesh_execute_on_real_backend(
    RigmeshDevice *dev,
    int bi,
    uint32_t submitCount,
    const VkSubmitInfo *pSubmits
) {
    RigmeshNativeBackend *nb = &dev->backends[bi];
    RigmeshBuffer *tracked[RIGMESH_MAX_TRACKED_BUFS];
    uint8_t writable[RIGMESH_MAX_TRACKED_BUFS];
    uint32_t tracked_count = 0;
    memset(tracked, 0, sizeof(tracked));
    memset(writable, 0, sizeof(writable));

    for (uint32_t s = 0; s < submitCount; s++) {
        for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; c++) {
            RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)pSubmits[s].pCommandBuffers[c];
            for (uint32_t i = 0; i < cb->cmd_count; i++) {
                const RigmeshCmd *cmd = &cb->cmds[i];
                if (cmd->kind == RIGMESH_CMD_COPY_BUFFER) {
                    rigmesh_track_buffer(tracked, writable, &tracked_count, cmd->src, 0);
                    rigmesh_track_buffer(tracked, writable, &tracked_count, cmd->dst, 1);
                } else if (cmd->kind == RIGMESH_CMD_FILL_BUFFER) {
                    rigmesh_track_buffer(tracked, writable, &tracked_count, cmd->dst, 1);
                } else if (cmd->kind == RIGMESH_CMD_BIND_PIPELINE) {
                    VkResult r = rigmesh_ensure_pipeline(cmd->pipeline, bi);
                    if (r != VK_SUCCESS) {
                        return r;
                    }
                } else if (cmd->kind == RIGMESH_CMD_BIND_DESCRIPTOR_SETS) {
                    VkResult r = rigmesh_ensure_pipeline_layout(cmd->pipeline_layout, bi);
                    if (r != VK_SUCCESS) {
                        return r;
                    }
                    for (uint32_t d = 0; d < cmd->set_count; d++) {
                        r = rigmesh_ensure_desc_set(cmd->sets[d], bi);
                        if (r != VK_SUCCESS) {
                            return r;
                        }
                        for (uint32_t b = 0; b < RIGMESH_MAX_BINDINGS; b++) {
                            if (cmd->sets[d]->bindings[b].used) {
                                rigmesh_track_buffer(tracked, writable, &tracked_count, cmd->sets[d]->bindings[b].buffer, 1);
                            }
                        }
                    }
                } else if (cmd->kind == RIGMESH_CMD_PIPELINE_BARRIER) {
                    for (uint32_t b = 0; b < cmd->barrier_count; b++) {
                        rigmesh_track_buffer(tracked, writable, &tracked_count, cmd->barriers[b].buffer, 1);
                    }
                }
            }
        }
    }

    /* Upload host shadow bytes onto the target real Vulkan backend. */
    for (uint32_t i = 0; i < tracked_count; i++) {
        RigmeshBuffer *buf = tracked[i];
        VkResult r = rigmesh_ensure_buffer(buf, bi);
        if (r != VK_SUCCESS) {
            return r;
        }
        if (buf->memory != NULL && buf->memory->host_ptr != NULL && buf->size > 0 &&
            buf->memory_offset + buf->size <= buf->memory->size) {
            void *mapped = NULL;
            r = nb->map_memory(nb->device, buf->real_mem[bi], 0, buf->size, 0, &mapped);
            if (r != VK_SUCCESS) {
                return r;
            }
            memcpy(mapped, buf->memory->host_ptr + buf->memory_offset, (size_t)buf->size);
            nb->unmap_memory(nb->device, buf->real_mem[bi]);
        }
    }

    VkResult r = nb->reset_command_buffer(nb->cmd_buf, 0);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkCommandBufferBeginInfo bi_info;
    memset(&bi_info, 0, sizeof(bi_info));
    bi_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = nb->begin_command_buffer(nb->cmd_buf, &bi_info);
    if (r != VK_SUCCESS) {
        return r;
    }

    for (uint32_t s = 0; s < submitCount; s++) {
        for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; c++) {
            RigmeshCommandBuffer *cb = (RigmeshCommandBuffer *)pSubmits[s].pCommandBuffers[c];
            for (uint32_t i = 0; i < cb->cmd_count; i++) {
                const RigmeshCmd *cmd = &cb->cmds[i];
                if (cmd->kind == RIGMESH_CMD_COPY_BUFFER && cmd->src != NULL && cmd->dst != NULL) {
                    VkBufferCopy region;
                    region.srcOffset = cmd->src_offset;
                    region.dstOffset = cmd->dst_offset;
                    region.size = cmd->size;
                    nb->cmd_copy_buffer(nb->cmd_buf, cmd->src->real_buf[bi], cmd->dst->real_buf[bi], 1, &region);
                } else if (cmd->kind == RIGMESH_CMD_FILL_BUFFER && cmd->dst != NULL) {
                    nb->cmd_fill_buffer(nb->cmd_buf, cmd->dst->real_buf[bi], cmd->dst_offset, cmd->size, cmd->fill_data);
                } else if (cmd->kind == RIGMESH_CMD_BIND_PIPELINE && cmd->pipeline != NULL && nb->cmd_bind_pipeline != NULL) {
                    nb->cmd_bind_pipeline(nb->cmd_buf, cmd->bind_point, cmd->pipeline->real_pipeline[bi]);
                } else if (cmd->kind == RIGMESH_CMD_BIND_DESCRIPTOR_SETS && cmd->pipeline_layout != NULL && nb->cmd_bind_descriptor_sets != NULL) {
                    VkDescriptorSet real_sets[RIGMESH_MAX_SET_LAYOUTS];
                    for (uint32_t d = 0; d < cmd->set_count; d++) {
                        real_sets[d] = cmd->sets[d]->real_set[bi];
                    }
                    nb->cmd_bind_descriptor_sets(
                        nb->cmd_buf,
                        cmd->bind_point,
                        cmd->pipeline_layout->real_layout[bi],
                        cmd->first_set,
                        cmd->set_count,
                        real_sets,
                        0,
                        NULL
                    );
                } else if (cmd->kind == RIGMESH_CMD_DISPATCH && nb->cmd_dispatch != NULL) {
                    nb->cmd_dispatch(nb->cmd_buf, cmd->group_x, cmd->group_y, cmd->group_z);
                } else if (cmd->kind == RIGMESH_CMD_PIPELINE_BARRIER && nb->cmd_pipeline_barrier != NULL) {
                    VkBufferMemoryBarrier real_barriers[RIGMESH_MAX_BARRIERS];
                    memset(real_barriers, 0, sizeof(real_barriers));
                    for (uint32_t b = 0; b < cmd->barrier_count; b++) {
                        real_barriers[b].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                        real_barriers[b].srcAccessMask = cmd->barriers[b].src_access_mask;
                        real_barriers[b].dstAccessMask = cmd->barriers[b].dst_access_mask;
                        real_barriers[b].srcQueueFamilyIndex = cmd->barriers[b].src_queue_family;
                        real_barriers[b].dstQueueFamilyIndex = cmd->barriers[b].dst_queue_family;
                        real_barriers[b].buffer = cmd->barriers[b].buffer->real_buf[bi];
                        real_barriers[b].offset = cmd->barriers[b].offset;
                        real_barriers[b].size = cmd->barriers[b].size;
                    }
                    nb->cmd_pipeline_barrier(
                        nb->cmd_buf,
                        cmd->src_stage_mask,
                        cmd->dst_stage_mask,
                        cmd->dependency_flags,
                        0,
                        NULL,
                        cmd->barrier_count,
                        cmd->barrier_count > 0 ? real_barriers : NULL,
                        0,
                        NULL
                    );
                }
            }
        }
    }

    r = nb->end_command_buffer(nb->cmd_buf);
    if (r != VK_SUCCESS) {
        return r;
    }

    r = nb->reset_fences(nb->device, 1, &nb->fence);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkSubmitInfo real_submit;
    memset(&real_submit, 0, sizeof(real_submit));
    real_submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    real_submit.commandBufferCount = 1;
    real_submit.pCommandBuffers = &nb->cmd_buf;

    r = nb->queue_submit(nb->queue, 1, &real_submit, nb->fence);
    if (r != VK_SUCCESS) {
        return r;
    }

    r = nb->wait_for_fences(nb->device, 1, &nb->fence, VK_TRUE, 5000000000ULL);
    if (r != VK_SUCCESS) {
        return r;
    }

    /* Read back modified buffers into host shadow memory so live backend switches stay coherent. */
    for (uint32_t i = 0; i < tracked_count; i++) {
        if (!writable[i]) {
            continue;
        }
        RigmeshBuffer *buf = tracked[i];
        if (buf->memory != NULL && buf->memory->host_ptr != NULL && buf->size > 0 &&
            buf->memory_offset + buf->size <= buf->memory->size) {
            void *mapped = NULL;
            r = nb->map_memory(nb->device, buf->real_mem[bi], 0, buf->size, 0, &mapped);
            if (r != VK_SUCCESS) {
                return r;
            }
            memcpy(buf->memory->host_ptr + buf->memory_offset, mapped, (size_t)buf->size);
            nb->unmap_memory(nb->device, buf->real_mem[bi]);
        }
    }

    dev->real_backend_submits++;
    dev->per_backend_submits[bi]++;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo *pSubmits,
    VkFence fence
) {
    RigmeshQueue *q = (RigmeshQueue *)queue;
    RigmeshDevice *dev = q->device;

    /* Check coordinator bridge for pending live switches before executing the frame. */
    rigmesh_bridge_poll_switch(dev);

    if (dev->active_backend_index >= 0 && (uint32_t)dev->active_backend_index < dev->backend_count) {
        VkResult r = rigmesh_execute_on_real_backend(dev, dev->active_backend_index, submitCount, pSubmits);
        if (r != VK_SUCCESS) {
            return r;
        }
    } else {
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
        dev->shadow_fallback_submits++;
    }

    dev->frame_index++;
    if (fence != VK_NULL_HANDLE) {
        RigmeshFence *f = (RigmeshFence *)(uintptr_t)fence;
        f->signaled = 1;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkQueueWaitIdle(VkQueue queue) {
    RigmeshQueue *q = (RigmeshQueue *)queue;
    RigmeshDevice *dev = q->device;
    if (dev->active_backend_index >= 0 && (uint32_t)dev->active_backend_index < dev->backend_count) {
        RigmeshNativeBackend *nb = &dev->backends[dev->active_backend_index];
        if (nb->loaded && nb->queue_wait_idle != NULL) {
            return nb->queue_wait_idle(nb->queue);
        }
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkDeviceWaitIdle(VkDevice device) {
    RigmeshDevice *dev = (RigmeshDevice *)device;
    for (uint32_t i = 0; i < dev->backend_count; i++) {
        RigmeshNativeBackend *nb = &dev->backends[i];
        if (nb->loaded && nb->device_wait_idle != NULL) {
            (void)nb->device_wait_idle(nb->device);
        }
    }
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
    rigmesh_switch_backend_internal(dev, pBackendKey, pReason, 1);
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL rm_vkRigmeshGetBackendMetricsEXT(
    VkDevice device,
    RigmeshBackendMetricsEXT *pMetrics
) {
    if (device == VK_NULL_HANDLE || pMetrics == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RigmeshDevice *dev = (RigmeshDevice *)device;
    memset(pMetrics, 0, sizeof(*pMetrics));
    pMetrics->loaded_backend_count = dev->backend_count;
    pMetrics->active_backend_index = dev->active_backend_index;
    pMetrics->real_backend_submits = dev->real_backend_submits;
    pMetrics->shadow_fallback_submits = dev->shadow_fallback_submits;
    memcpy(pMetrics->per_backend_submits, dev->per_backend_submits, sizeof(pMetrics->per_backend_submits));
    if (dev->active_backend_index >= 0 && (uint32_t)dev->active_backend_index < dev->backend_count) {
        snprintf(
            pMetrics->active_icd_device_name,
            sizeof(pMetrics->active_icd_device_name),
            "%s",
            dev->backends[dev->active_backend_index].icd_device_name
        );
    }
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
    if (strcmp(pName, "vkCreateShaderModule") == 0) return (PFN_vkVoidFunction)rm_vkCreateShaderModule;
    if (strcmp(pName, "vkDestroyShaderModule") == 0) return (PFN_vkVoidFunction)rm_vkDestroyShaderModule;
    if (strcmp(pName, "vkCreateDescriptorSetLayout") == 0) return (PFN_vkVoidFunction)rm_vkCreateDescriptorSetLayout;
    if (strcmp(pName, "vkDestroyDescriptorSetLayout") == 0) return (PFN_vkVoidFunction)rm_vkDestroyDescriptorSetLayout;
    if (strcmp(pName, "vkCreatePipelineLayout") == 0) return (PFN_vkVoidFunction)rm_vkCreatePipelineLayout;
    if (strcmp(pName, "vkDestroyPipelineLayout") == 0) return (PFN_vkVoidFunction)rm_vkDestroyPipelineLayout;
    if (strcmp(pName, "vkCreateComputePipelines") == 0) return (PFN_vkVoidFunction)rm_vkCreateComputePipelines;
    if (strcmp(pName, "vkDestroyPipeline") == 0) return (PFN_vkVoidFunction)rm_vkDestroyPipeline;
    if (strcmp(pName, "vkCreateDescriptorPool") == 0) return (PFN_vkVoidFunction)rm_vkCreateDescriptorPool;
    if (strcmp(pName, "vkDestroyDescriptorPool") == 0) return (PFN_vkVoidFunction)rm_vkDestroyDescriptorPool;
    if (strcmp(pName, "vkAllocateDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_vkAllocateDescriptorSets;
    if (strcmp(pName, "vkFreeDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_vkFreeDescriptorSets;
    if (strcmp(pName, "vkUpdateDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_vkUpdateDescriptorSets;
    if (strcmp(pName, "vkCreateCommandPool") == 0) return (PFN_vkVoidFunction)rm_vkCreateCommandPool;
    if (strcmp(pName, "vkDestroyCommandPool") == 0) return (PFN_vkVoidFunction)rm_vkDestroyCommandPool;
    if (strcmp(pName, "vkAllocateCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_vkAllocateCommandBuffers;
    if (strcmp(pName, "vkFreeCommandBuffers") == 0) return (PFN_vkVoidFunction)rm_vkFreeCommandBuffers;
    if (strcmp(pName, "vkBeginCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkBeginCommandBuffer;
    if (strcmp(pName, "vkEndCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkEndCommandBuffer;
    if (strcmp(pName, "vkResetCommandBuffer") == 0) return (PFN_vkVoidFunction)rm_vkResetCommandBuffer;
    if (strcmp(pName, "vkCmdCopyBuffer") == 0) return (PFN_vkVoidFunction)rm_vkCmdCopyBuffer;
    if (strcmp(pName, "vkCmdFillBuffer") == 0) return (PFN_vkVoidFunction)rm_vkCmdFillBuffer;
    if (strcmp(pName, "vkCmdBindPipeline") == 0) return (PFN_vkVoidFunction)rm_vkCmdBindPipeline;
    if (strcmp(pName, "vkCmdBindDescriptorSets") == 0) return (PFN_vkVoidFunction)rm_vkCmdBindDescriptorSets;
    if (strcmp(pName, "vkCmdDispatch") == 0) return (PFN_vkVoidFunction)rm_vkCmdDispatch;
    if (strcmp(pName, "vkCmdPipelineBarrier") == 0) return (PFN_vkVoidFunction)rm_vkCmdPipelineBarrier;
    if (strcmp(pName, "vkCreateFence") == 0) return (PFN_vkVoidFunction)rm_vkCreateFence;
    if (strcmp(pName, "vkDestroyFence") == 0) return (PFN_vkVoidFunction)rm_vkDestroyFence;
    if (strcmp(pName, "vkWaitForFences") == 0) return (PFN_vkVoidFunction)rm_vkWaitForFences;
    if (strcmp(pName, "vkResetFences") == 0) return (PFN_vkVoidFunction)rm_vkResetFences;
    if (strcmp(pName, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)rm_vkQueueSubmit;
    if (strcmp(pName, "vkQueueWaitIdle") == 0) return (PFN_vkVoidFunction)rm_vkQueueWaitIdle;
    if (strcmp(pName, "vkDeviceWaitIdle") == 0) return (PFN_vkVoidFunction)rm_vkDeviceWaitIdle;
    if (strcmp(pName, "vkRigmeshGetPoolStatusEXT") == 0) return (PFN_vkVoidFunction)rm_vkRigmeshGetPoolStatusEXT;
    if (strcmp(pName, "vkRigmeshSwitchBackendEXT") == 0) return (PFN_vkVoidFunction)rm_vkRigmeshSwitchBackendEXT;
    if (strcmp(pName, "vkRigmeshGetBackendMetricsEXT") == 0) return (PFN_vkVoidFunction)rm_vkRigmeshGetBackendMetricsEXT;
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
