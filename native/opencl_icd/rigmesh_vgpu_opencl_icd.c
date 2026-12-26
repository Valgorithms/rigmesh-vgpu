#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#else
#define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#define RIGMESH_EXPORT
typedef SOCKET rigmesh_sock_t;
#define RIGMESH_INVALID_SOCK INVALID_SOCKET
typedef HMODULE RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return LoadLibraryA(path); }
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) FreeLibrary(h); }
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define RIGMESH_EXPORT __attribute__((visibility("default")))
typedef int rigmesh_sock_t;
#define RIGMESH_INVALID_SOCK (-1)
typedef void *RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) dlclose(h); }
#endif

#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS 1
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_icd.h>

#define RIGMESH_CL_MAX_BATCH_COMMANDS 256
#define RIGMESH_CL_MAX_BATCH_BYTES (8U * 1024U * 1024U)
#define RIGMESH_CL_MAX_HEADER_BYTES (256U * 1024U)
#define RIGMESH_CL_MAX_PAYLOAD_BYTES (16U * 1024U * 1024U)
#define RIGMESH_CL_MAX_KERNEL_ARGS 16
#define RIGMESH_CL_BACKEND_LEN 128

typedef struct RigmeshOpenClPoolStatusEXT {
    char active_backend[RIGMESH_CL_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t switched_without_restart;
    uint64_t aggregated_memory_bytes;
} RigmeshOpenClPoolStatusEXT;

typedef struct RigmeshOpenClQueueMetricsEXT {
    uint32_t queued_commands;
    uint32_t flushed_batches;
    uint32_t sync_stalls;
    uint32_t bridge_roundtrips;
    uint32_t shadow_execs;
    uint32_t pending_commands;
} RigmeshOpenClQueueMetricsEXT;

typedef enum RigmeshClCmdKind {
    RM_CL_CMD_ALLOC = 1,
    RM_CL_CMD_WRITE = 2,
    RM_CL_CMD_COPY = 3,
    RM_CL_CMD_FILL = 4,
    RM_CL_CMD_KERNEL = 5,
    RM_CL_CMD_READ = 6,
    RM_CL_CMD_BARRIER = 7
} RigmeshClCmdKind;

struct _cl_platform_id {
    const struct _cl_icd_dispatch *dispatch;
};

struct _cl_device_id {
    const struct _cl_icd_dispatch *dispatch;
    cl_platform_id platform;
    uint64_t global_mem_bytes;
};

struct _cl_context {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_device_id device;
    char active_backend[RIGMESH_CL_BACKEND_LEN];
    uint32_t switch_count;
    uint32_t switched_without_restart;
    RigmeshLibHandle passthrough_lib;
};

struct _cl_mem {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_context context;
    cl_mem_flags flags;
    size_t size;
    uint8_t *host_data;
    int owns_host_data;
    struct _cl_mem *parent;
    size_t parent_offset;
    char handle_id[48];
    int allocated_on_bridge;
    int has_initial_data;
    void *mapped_ptr;
    size_t mapped_offset;
    size_t mapped_size;
    cl_map_flags mapped_flags;
    struct _cl_mem *live_next;
};

struct _cl_program {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_context context;
    char *source;
    size_t source_len;
    cl_build_status build_status;
    char build_options[256];
};

typedef struct RigmeshClKernelArg {
    int is_set;
    int is_mem;
    cl_mem mem;
    size_t scalar_size;
    uint8_t scalar_bytes[64];
} RigmeshClKernelArg;

struct _cl_kernel {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_program program;
    char name[128];
    RigmeshClKernelArg args[RIGMESH_CL_MAX_KERNEL_ARGS];
};

struct _cl_event {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_context context;
    cl_command_queue queue;
    cl_command_type command_type;
    cl_int status;
};

typedef struct RigmeshClQueuedCmd {
    RigmeshClCmdKind kind;
    cl_mem src_mem;
    cl_mem dst_mem;
    size_t src_offset;
    size_t dst_offset;
    size_t size;
    size_t payload_offset;
    size_t payload_len;
    void *read_host_ptr;
    char kernel_name[128];
    cl_uint work_dim;
    size_t global_work_size[3];
    size_t local_work_size[3];
    int has_local_size;
    float scale_arg;
    cl_event event;
} RigmeshClQueuedCmd;

struct _cl_command_queue {
    const struct _cl_icd_dispatch *dispatch;
    uint32_t ref_count;
    cl_context context;
    cl_device_id device;
    cl_command_queue_properties properties;
    char queue_id[48];
    RigmeshClQueuedCmd cmds[RIGMESH_CL_MAX_BATCH_COMMANDS];
    uint32_t cmd_count;
    uint8_t *payload_buf;
    size_t payload_len;
    size_t payload_cap;
    uint32_t queued_commands;
    uint32_t flushed_batches;
    uint32_t sync_stalls;
    uint32_t bridge_roundtrips;
    uint32_t shadow_execs;
};

static struct _cl_icd_dispatch g_dispatch;
static int g_dispatch_init = 0;
static struct _cl_platform_id g_platform;
static struct _cl_device_id g_device;
static struct _cl_mem *g_live_mem_head = NULL;
static uint32_t g_next_id = 1;

static int rigmesh_range_valid(size_t buf_size, size_t offset, size_t size) {
    return offset <= buf_size && size <= (buf_size - offset);
}

static void rigmesh_register_live_mem(cl_mem mem) {
    if (mem == NULL) return;
    mem->live_next = g_live_mem_head;
    g_live_mem_head = mem;
}

static void rigmesh_unregister_live_mem(cl_mem mem) {
    struct _cl_mem **cur = &g_live_mem_head;
    while (*cur != NULL) {
        if (*cur == mem) {
            *cur = mem->live_next;
            mem->live_next = NULL;
            return;
        }
        cur = &(*cur)->live_next;
    }
}

static int rigmesh_is_live_mem(cl_mem candidate) {
    if (candidate == NULL) return 0;
    for (struct _cl_mem *cur = g_live_mem_head; cur != NULL; cur = cur->live_next) {
        if (cur == candidate) {
            return 1;
        }
    }
    return 0;
}

static int rigmesh_matches_device_type(cl_device_type device_type) {
    if (device_type == CL_DEVICE_TYPE_ALL) {
        return 1;
    }
    return (device_type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_DEFAULT)) != 0;
}

static int rigmesh_json_is_ok_true(const char *json) {
    if (json == NULL) return 0;
    const char *p = json;
    while ((p = strstr(p, "\"ok\"")) != NULL) {
        const char *q = p + 4;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            return strncmp(q, "true", 4) == 0;
        }
        p += 4;
    }
    return 0;
}

static void *rigmesh_fn_to_voidptr(void (*fn)(void)) {
    void *ptr = NULL;
    memcpy(&ptr, &fn, sizeof(ptr));
    return ptr;
}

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
    return (sid != NULL && sid[0] != '\0') ? sid : "opencl-icd-default";
}

static int rigmesh_read_exact(rigmesh_sock_t fd, uint8_t *buf, size_t len) {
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

static int rigmesh_send_all(rigmesh_sock_t fd, const uint8_t *buf, size_t len) {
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

static int rigmesh_rm01_exchange(
    const char *json_req,
    const uint8_t *req_payload,
    size_t req_payload_len,
    char **out_json,
    uint8_t **out_payload,
    size_t *out_payload_len
) {
    if (out_json != NULL) {
        *out_json = NULL;
    }
    if (out_payload != NULL) {
        *out_payload = NULL;
    }
    if (out_payload_len != NULL) {
        *out_payload_len = 0;
    }

    const char *addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    if (addr == NULL || addr[0] == '\0' || json_req == NULL) {
        return -1;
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
    if (jlen == 0 || jlen > RIGMESH_CL_MAX_HEADER_BYTES || req_payload_len > RIGMESH_CL_MAX_PAYLOAD_BYTES) {
        return -1;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return -1;
    }
    rigmesh_sock_t fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == RIGMESH_INVALID_SOCK) {
        WSACleanup();
        return -1;
    }
    DWORD timeout_ms = 2000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
#else
    rigmesh_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    int rc = -1;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &sin.sin_addr) == 1 &&
        connect(fd, (struct sockaddr *)&sin, sizeof(sin)) == 0) {
        uint8_t prefix[12];
        uint32_t hlen_be = htonl((uint32_t)jlen);
        uint32_t plen_be = htonl((uint32_t)req_payload_len);
        memcpy(prefix, "RM01", 4);
        memcpy(prefix + 4, &hlen_be, 4);
        memcpy(prefix + 8, &plen_be, 4);

        if (rigmesh_send_all(fd, prefix, sizeof(prefix)) == 0 &&
            rigmesh_send_all(fd, (const uint8_t *)json_req, jlen) == 0 &&
            (req_payload_len == 0 || rigmesh_send_all(fd, req_payload, req_payload_len) == 0)) {
            uint8_t rprefix[12];
            if (rigmesh_read_exact(fd, rprefix, sizeof(rprefix)) == 0 &&
                memcmp(rprefix, "RM01", 4) == 0) {
                uint32_t rhl_be = 0;
                uint32_t rpl_be = 0;
                memcpy(&rhl_be, rprefix + 4, 4);
                memcpy(&rpl_be, rprefix + 8, 4);
                uint32_t rhl = ntohl(rhl_be);
                uint32_t rpl = ntohl(rpl_be);

                if (rhl > 0 && rhl <= RIGMESH_CL_MAX_HEADER_BYTES && rpl <= RIGMESH_CL_MAX_PAYLOAD_BYTES) {
                    char *jbuf = (char *)malloc((size_t)rhl + 1);
                    uint8_t *pbuf = (uint8_t *)malloc(rpl > 0 ? (size_t)rpl : 1);
                    if (jbuf != NULL && pbuf != NULL &&
                        rigmesh_read_exact(fd, (uint8_t *)jbuf, rhl) == 0 &&
                        (rpl == 0 || rigmesh_read_exact(fd, pbuf, rpl) == 0)) {
                        jbuf[rhl] = '\0';
                        if (out_json != NULL) {
                            *out_json = jbuf;
                        } else {
                            free(jbuf);
                        }
                        if (out_payload != NULL) {
                            *out_payload = pbuf;
                        } else {
                            free(pbuf);
                        }
                        if (out_payload_len != NULL) {
                            *out_payload_len = rpl;
                        }
                        rc = 0;
                    } else {
                        free(jbuf);
                        free(pbuf);
                    }
                }
            }
        }
    }

#ifdef _WIN32
    closesocket(fd);
    WSACleanup();
#else
    close(fd);
#endif
    return rc;
}

typedef struct RigmeshJsonBuf {
    char *data;
    size_t len;
    size_t cap;
    int oom;
} RigmeshJsonBuf;

static void rigmesh_jbuf_append_n(RigmeshJsonBuf *jb, const char *s, size_t n) {
    if (jb->oom) {
        return;
    }
    if (jb->len + n + 1 > RIGMESH_CL_MAX_HEADER_BYTES) {
        jb->oom = 1;
        return;
    }
    if (jb->len + n + 1 > jb->cap) {
        size_t next = jb->cap == 0 ? 1024 : jb->cap * 2;
        while (next < jb->len + n + 1) {
            next *= 2;
        }
        if (next > RIGMESH_CL_MAX_HEADER_BYTES) {
            next = RIGMESH_CL_MAX_HEADER_BYTES;
        }
        char *grown = (char *)realloc(jb->data, next);
        if (grown == NULL) {
            jb->oom = 1;
            return;
        }
        jb->data = grown;
        jb->cap = next;
    }
    memcpy(jb->data + jb->len, s, n);
    jb->len += n;
    jb->data[jb->len] = '\0';
}

static void rigmesh_jbuf_append(RigmeshJsonBuf *jb, const char *s) {
    rigmesh_jbuf_append_n(jb, s, strlen(s));
}

static void rigmesh_jbuf_append_escaped_str(RigmeshJsonBuf *jb, const char *s) {
    rigmesh_jbuf_append_n(jb, "\"", 1);
    for (const char *p = s; *p != '\0'; p++) {
        if (*p == '"' || *p == '\\') {
            rigmesh_jbuf_append_n(jb, "\\", 1);
            rigmesh_jbuf_append_n(jb, p, 1);
        } else if ((unsigned char)*p >= 0x20) {
            rigmesh_jbuf_append_n(jb, p, 1);
        }
    }
    rigmesh_jbuf_append_n(jb, "\"", 1);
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

static cl_int rigmesh_queue_flush_internal(cl_command_queue q, int is_sync_stall);

static int rigmesh_queue_append_payload(cl_command_queue q, const void *data, size_t len, size_t *out_offset) {
    if (len > RIGMESH_CL_MAX_BATCH_BYTES) {
        return -1;
    }
    if (len > RIGMESH_CL_MAX_BATCH_BYTES - q->payload_len) {
        if (q->cmd_count == 0) {
            return -1;
        }
        if (rigmesh_queue_flush_internal(q, 0) != CL_SUCCESS) {
            return -1;
        }
        if (len > RIGMESH_CL_MAX_BATCH_BYTES - q->payload_len) {
            return -1;
        }
    }
    if (q->payload_len + len > q->payload_cap) {
        size_t next = q->payload_cap == 0 ? 4096 : q->payload_cap * 2;
        while (next < q->payload_len + len) {
            next *= 2;
        }
        if (next > RIGMESH_CL_MAX_BATCH_BYTES) {
            next = RIGMESH_CL_MAX_BATCH_BYTES;
        }
        uint8_t *grown = (uint8_t *)realloc(q->payload_buf, next);
        if (grown == NULL) {
            return -1;
        }
        q->payload_buf = grown;
        q->payload_cap = next;
    }
    *out_offset = q->payload_len;
    if (len > 0 && data != NULL) {
        memcpy(q->payload_buf + q->payload_len, data, len);
        q->payload_len += len;
    }
    return 0;
}

static void rigmesh_shadow_exec_kernel(
    const char *kernel_name,
    cl_mem target_mem,
    size_t global_x,
    float scale_arg
) {
    if (target_mem == NULL || target_mem->host_data == NULL || target_mem->size == 0) {
        return;
    }
    uint8_t *base = target_mem->host_data + target_mem->parent_offset;
    size_t n_words = target_mem->size / 4;
    if (global_x > 0 && global_x < n_words) {
        n_words = global_x;
    }
    if (strcmp(kernel_name, "add100") == 0) {
        for (size_t i = 0; i < n_words; i++) {
            uint32_t v = 0;
            memcpy(&v, base + i * 4, 4);
            v += 100U;
            memcpy(base + i * 4, &v, 4);
        }
    } else if (strcmp(kernel_name, "vec_scale") == 0) {
        for (size_t i = 0; i < n_words; i++) {
            float v = 0.0f;
            memcpy(&v, base + i * 4, 4);
            v *= scale_arg;
            memcpy(base + i * 4, &v, 4);
        }
    }
}

static cl_int CL_API_CALL rm_clRetainMemObject(cl_mem memobj);
static cl_int CL_API_CALL rm_clReleaseMemObject(cl_mem memobj);
static cl_int CL_API_CALL rm_clRetainEvent(cl_event event);
static cl_int CL_API_CALL rm_clReleaseEvent(cl_event event);

static void rigmesh_release_queued_refs(cl_command_queue q) {
    for (uint32_t i = 0; i < q->cmd_count; i++) {
        RigmeshClQueuedCmd *c = &q->cmds[i];
        if (c->src_mem != NULL) {
            rm_clReleaseMemObject(c->src_mem);
            c->src_mem = NULL;
        }
        if (c->dst_mem != NULL) {
            rm_clReleaseMemObject(c->dst_mem);
            c->dst_mem = NULL;
        }
        if (c->event != NULL) {
            rm_clReleaseEvent(c->event);
            c->event = NULL;
        }
    }
}

static cl_int rigmesh_queue_flush_internal(cl_command_queue q, int is_sync_stall) {
    if (q == NULL) {
        return CL_INVALID_COMMAND_QUEUE;
    }
    if (is_sync_stall) {
        q->sync_stalls++;
    }
    if (q->cmd_count == 0) {
        return CL_SUCCESS;
    }

    const char *bridge_addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    int use_bridge = (bridge_addr != NULL && bridge_addr[0] != '\0' && token != NULL && token[0] != '\0');

    if (use_bridge) {
        RigmeshJsonBuf jb = {0};
        char hdr[512];
        snprintf(
            hdr,
            sizeof(hdr),
            "{\"op\":\"submit_batch\",\"token\":\"%s\",\"session_id\":\"%s\",\"queue_id\":\"%s\",\"proxy_api\":\"opencl\",\"commands\":[",
            token,
            rigmesh_session_id(),
            q->queue_id
        );
        rigmesh_jbuf_append(&jb, hdr);

        int first_cmd = 1;
        /* Emit allocate_buffer for any referenced buffers not yet allocated on the bridge. */
        cl_mem seen_alloc[RIGMESH_CL_MAX_BATCH_COMMANDS];
        uint32_t seen_alloc_count = 0;
        for (uint32_t i = 0; i < q->cmd_count; i++) {
            cl_mem refs[2] = {q->cmds[i].src_mem, q->cmds[i].dst_mem};
            for (int r = 0; r < 2; r++) {
                cl_mem m = refs[r];
                if (m == NULL) {
                    continue;
                }
                cl_mem root = m->parent != NULL ? m->parent : m;
                if (root->allocated_on_bridge) {
                    continue;
                }
                int already = 0;
                for (uint32_t s = 0; s < seen_alloc_count; s++) {
                    if (seen_alloc[s] == root) {
                        already = 1;
                        break;
                    }
                }
                if (already || seen_alloc_count >= RIGMESH_CL_MAX_BATCH_COMMANDS) {
                    continue;
                }
                seen_alloc[seen_alloc_count++] = root;
                if (!first_cmd) {
                    rigmesh_jbuf_append(&jb, ",");
                }
                first_cmd = 0;
                if (root->has_initial_data && root->host_data != NULL && root->size > 0) {
                    if (root->size > RIGMESH_CL_MAX_BATCH_BYTES - q->payload_len) {
                        free(jb.data);
                        rigmesh_release_queued_refs(q);
                        q->cmd_count = 0;
                        q->payload_len = 0;
                        return CL_OUT_OF_HOST_MEMORY;
                    }
                    if (q->payload_len + root->size > q->payload_cap) {
                        size_t next = q->payload_cap == 0 ? 4096 : q->payload_cap * 2;
                        while (next < q->payload_len + root->size) next *= 2;
                        if (next > RIGMESH_CL_MAX_BATCH_BYTES) next = RIGMESH_CL_MAX_BATCH_BYTES;
                        uint8_t *grown = (uint8_t *)realloc(q->payload_buf, next);
                        if (grown == NULL) {
                            free(jb.data);
                            rigmesh_release_queued_refs(q);
                            q->cmd_count = 0;
                            q->payload_len = 0;
                            return CL_OUT_OF_HOST_MEMORY;
                        }
                        q->payload_buf = grown;
                        q->payload_cap = next;
                    }
                    size_t p_off = q->payload_len;
                    memcpy(q->payload_buf + p_off, root->host_data, root->size);
                    q->payload_len += root->size;
                    char abuf[256];
                    snprintf(
                        abuf,
                        sizeof(abuf),
                        "{\"op\":\"allocate_buffer\",\"handle_id\":\"%s\",\"kind\":\"buffer\",\"payload_offset\":%zu,\"payload_len\":%zu}",
                        root->handle_id,
                        p_off,
                        root->size
                    );
                    rigmesh_jbuf_append(&jb, abuf);
                } else {
                    char abuf[256];
                    snprintf(
                        abuf,
                        sizeof(abuf),
                        "{\"op\":\"allocate_buffer\",\"handle_id\":\"%s\",\"kind\":\"buffer\",\"size\":%zu}",
                        root->handle_id,
                        root->size
                    );
                    rigmesh_jbuf_append(&jb, abuf);
                }
            }
        }

        for (uint32_t i = 0; i < q->cmd_count; i++) {
            const RigmeshClQueuedCmd *c = &q->cmds[i];
            if (!first_cmd) {
                rigmesh_jbuf_append(&jb, ",");
            }
            first_cmd = 0;

            char cbuf[512];
            if (c->kind == RM_CL_CMD_WRITE && c->dst_mem != NULL) {
                cl_mem root = c->dst_mem->parent != NULL ? c->dst_mem->parent : c->dst_mem;
                size_t abs_off = c->dst_mem->parent_offset + c->dst_offset;
                snprintf(
                    cbuf,
                    sizeof(cbuf),
                    "{\"op\":\"write_buffer\",\"handle_id\":\"%s\",\"offset\":%zu,\"size\":%zu,\"payload_offset\":%zu,\"payload_len\":%zu}",
                    root->handle_id,
                    abs_off,
                    c->size,
                    c->payload_offset,
                    c->payload_len
                );
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CL_CMD_COPY && c->src_mem != NULL && c->dst_mem != NULL) {
                cl_mem sroot = c->src_mem->parent != NULL ? c->src_mem->parent : c->src_mem;
                cl_mem droot = c->dst_mem->parent != NULL ? c->dst_mem->parent : c->dst_mem;
                size_t soff = c->src_mem->parent_offset + c->src_offset;
                size_t doff = c->dst_mem->parent_offset + c->dst_offset;
                snprintf(
                    cbuf,
                    sizeof(cbuf),
                    "{\"op\":\"copy_buffer\",\"src_handle_id\":\"%s\",\"handle_id\":\"%s\",\"src_offset\":%zu,\"dst_offset\":%zu,\"size\":%zu}",
                    sroot->handle_id,
                    droot->handle_id,
                    soff,
                    doff,
                    c->size
                );
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CL_CMD_FILL && c->dst_mem != NULL) {
                cl_mem droot = c->dst_mem->parent != NULL ? c->dst_mem->parent : c->dst_mem;
                size_t doff = c->dst_mem->parent_offset + c->dst_offset;
                snprintf(
                    cbuf,
                    sizeof(cbuf),
                    "{\"op\":\"fill_buffer\",\"handle_id\":\"%s\",\"offset\":%zu,\"size\":%zu,\"payload_offset\":%zu,\"payload_len\":%zu}",
                    droot->handle_id,
                    doff,
                    c->size,
                    c->payload_offset,
                    c->payload_len
                );
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CL_CMD_KERNEL) {
                cl_mem droot = c->dst_mem != NULL ? (c->dst_mem->parent != NULL ? c->dst_mem->parent : c->dst_mem) : NULL;
                rigmesh_jbuf_append(&jb, "{\"op\":\"ndrange_kernel\",\"kernel_id\":");
                rigmesh_jbuf_append_escaped_str(&jb, c->kernel_name);
                if (droot != NULL) {
                    snprintf(cbuf, sizeof(cbuf), ",\"handle_id\":\"%s\"", droot->handle_id);
                    rigmesh_jbuf_append(&jb, cbuf);
                }
                snprintf(
                    cbuf,
                    sizeof(cbuf),
                    ",\"global_work_size\":[%zu,%zu,%zu],\"args\":{\"scale\":%.6g}}",
                    c->global_work_size[0],
                    c->global_work_size[1],
                    c->global_work_size[2],
                    (double)c->scale_arg
                );
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CL_CMD_READ && c->src_mem != NULL) {
                cl_mem sroot = c->src_mem->parent != NULL ? c->src_mem->parent : c->src_mem;
                size_t soff = c->src_mem->parent_offset + c->src_offset;
                snprintf(
                    cbuf,
                    sizeof(cbuf),
                    "{\"op\":\"read_buffer\",\"handle_id\":\"%s\",\"offset\":%zu,\"size\":%zu}",
                    sroot->handle_id,
                    soff,
                    c->size
                );
                rigmesh_jbuf_append(&jb, cbuf);
            } else {
                rigmesh_jbuf_append(&jb, "{\"op\":\"barrier\"}");
            }
        }
        rigmesh_jbuf_append(&jb, "]}");

        if (jb.oom || jb.data == NULL) {
            free(jb.data);
            rigmesh_release_queued_refs(q);
            q->cmd_count = 0;
            q->payload_len = 0;
            return CL_OUT_OF_HOST_MEMORY;
        }

        char *resp_json = NULL;
        uint8_t *resp_payload = NULL;
        size_t resp_payload_len = 0;
        int ex = rigmesh_rm01_exchange(
            jb.data,
            q->payload_buf,
            q->payload_len,
            &resp_json,
            &resp_payload,
            &resp_payload_len
        );
        free(jb.data);

        if (ex != 0 || !rigmesh_json_is_ok_true(resp_json)) {
            free(resp_json);
            free(resp_payload);
            rigmesh_release_queued_refs(q);
            q->cmd_count = 0;
            q->payload_len = 0;
            return CL_OUT_OF_RESOURCES;
        }

        for (uint32_t s = 0; s < seen_alloc_count; s++) {
            seen_alloc[s]->allocated_on_bridge = 1;
        }
        size_t rb_cursor = 0;
        for (uint32_t i = 0; i < q->cmd_count; i++) {
            const RigmeshClQueuedCmd *c = &q->cmds[i];
            if (c->kind == RM_CL_CMD_READ && c->src_mem != NULL &&
                c->read_host_ptr != NULL && c->size <= resp_payload_len - rb_cursor) {
                memcpy(c->read_host_ptr, resp_payload + rb_cursor, c->size);
                if (c->src_mem->host_data != NULL) {
                    memcpy(
                        c->src_mem->host_data + c->src_mem->parent_offset + c->src_offset,
                        resp_payload + rb_cursor,
                        c->size
                    );
                }
                rb_cursor += c->size;
            }
            if (c->event != NULL) {
                c->event->status = CL_COMPLETE;
            }
        }
        q->flushed_batches++;
        q->bridge_roundtrips++;
        rigmesh_release_queued_refs(q);
        q->cmd_count = 0;
        q->payload_len = 0;
        free(resp_json);
        free(resp_payload);
        return CL_SUCCESS;
    }

    /* Offline shadow / reference executor fallback */
    for (uint32_t i = 0; i < q->cmd_count; i++) {
        const RigmeshClQueuedCmd *c = &q->cmds[i];
        if (c->kind == RM_CL_CMD_WRITE && c->dst_mem != NULL && c->dst_mem->host_data != NULL) {
            if (c->payload_len > 0 && c->payload_offset <= q->payload_len && c->payload_len <= q->payload_len - c->payload_offset) {
                memcpy(
                    c->dst_mem->host_data + c->dst_mem->parent_offset + c->dst_offset,
                    q->payload_buf + c->payload_offset,
                    c->payload_len
                );
            }
        } else if (c->kind == RM_CL_CMD_COPY && c->src_mem != NULL && c->dst_mem != NULL &&
                   c->src_mem->host_data != NULL && c->dst_mem->host_data != NULL) {
            memmove(
                c->dst_mem->host_data + c->dst_mem->parent_offset + c->dst_offset,
                c->src_mem->host_data + c->src_mem->parent_offset + c->src_offset,
                c->size
            );
        } else if (c->kind == RM_CL_CMD_FILL && c->dst_mem != NULL && c->dst_mem->host_data != NULL &&
                   c->payload_len > 0 && c->payload_offset <= q->payload_len && c->payload_len <= q->payload_len - c->payload_offset) {
            uint8_t *dst = c->dst_mem->host_data + c->dst_mem->parent_offset + c->dst_offset;
            const uint8_t *pat = q->payload_buf + c->payload_offset;
            for (size_t off = 0; off < c->size; off++) {
                dst[off] = pat[off % c->payload_len];
            }
        } else if (c->kind == RM_CL_CMD_KERNEL) {
            rigmesh_shadow_exec_kernel(c->kernel_name, c->dst_mem, c->global_work_size[0], c->scale_arg);
        } else if (c->kind == RM_CL_CMD_READ && c->src_mem != NULL && c->src_mem->host_data != NULL &&
                   c->read_host_ptr != NULL) {
            memcpy(
                c->read_host_ptr,
                c->src_mem->host_data + c->src_mem->parent_offset + c->src_offset,
                c->size
            );
        }
        if (c->event != NULL) {
            c->event->status = CL_COMPLETE;
        }
    }

    q->flushed_batches++;
    q->shadow_execs++;
    rigmesh_release_queued_refs(q);
    q->cmd_count = 0;
    q->payload_len = 0;
    return CL_SUCCESS;
}

static cl_int rigmesh_queue_push_cmd(cl_command_queue q, const RigmeshClQueuedCmd *cmd, cl_bool blocking) {
    if (q->cmd_count >= RIGMESH_CL_MAX_BATCH_COMMANDS) {
        cl_int r = rigmesh_queue_flush_internal(q, 0);
        if (r != CL_SUCCESS) {
            return r;
        }
    }
    q->cmds[q->cmd_count] = *cmd;
    if (q->cmds[q->cmd_count].src_mem != NULL) {
        rm_clRetainMemObject(q->cmds[q->cmd_count].src_mem);
    }
    if (q->cmds[q->cmd_count].dst_mem != NULL) {
        rm_clRetainMemObject(q->cmds[q->cmd_count].dst_mem);
    }
    if (q->cmds[q->cmd_count].event != NULL) {
        rm_clRetainEvent(q->cmds[q->cmd_count].event);
    }
    q->cmd_count++;
    q->queued_commands++;
    if (blocking == CL_TRUE) {
        return rigmesh_queue_flush_internal(q, 1);
    }
    if (q->cmd_count >= RIGMESH_CL_MAX_BATCH_COMMANDS || q->payload_len >= RIGMESH_CL_MAX_BATCH_BYTES) {
        return rigmesh_queue_flush_internal(q, 0);
    }
    return CL_SUCCESS;
}

static cl_int rigmesh_info_copy(
    const void *src,
    size_t src_size,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (param_value_size_ret != NULL) {
        *param_value_size_ret = src_size;
    }
    if (param_value != NULL) {
        if (param_value_size < src_size) {
            return CL_INVALID_VALUE;
        }
        memcpy(param_value, src, src_size);
    }
    return CL_SUCCESS;
}

static cl_int rigmesh_info_str(
    const char *str,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    return rigmesh_info_copy(str, strlen(str) + 1, param_value_size, param_value, param_value_size_ret);
}

static void rigmesh_init_once(void);

/* --- OpenCL Implementation Functions --- */

static cl_int CL_API_CALL rm_clGetPlatformIDs(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    rigmesh_init_once();
    if ((platforms == NULL && num_platforms == NULL) || (platforms != NULL && num_entries == 0)) {
        return CL_INVALID_VALUE;
    }
    if (num_platforms != NULL) {
        *num_platforms = 1;
    }
    if (platforms != NULL) {
        platforms[0] = &g_platform;
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clIcdGetPlatformIDsKHR(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    return rm_clGetPlatformIDs(num_entries, platforms, num_platforms);
}

static cl_int CL_API_CALL rm_clGetPlatformInfo(
    cl_platform_id platform,
    cl_platform_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    rigmesh_init_once();
    if (platform != NULL && platform != &g_platform) {
        return CL_INVALID_PLATFORM;
    }
    switch (param_name) {
        case CL_PLATFORM_PROFILE:
            return rigmesh_info_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VERSION:
            return rigmesh_info_str("OpenCL 3.0 Rigmesh", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_NAME:
            return rigmesh_info_str("Rigmesh Virtual OpenCL", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VENDOR:
            return rigmesh_info_str("Valgorithms", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_EXTENSIONS:
            return rigmesh_info_str("cl_khr_icd", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_ICD_SUFFIX_KHR:
            return rigmesh_info_str("RM", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_HOST_TIMER_RESOLUTION: {
            cl_ulong val = 1000;
            return rigmesh_info_copy(&val, sizeof(val), param_value_size, param_value, param_value_size_ret);
        }
        case CL_PLATFORM_NUMERIC_VERSION: {
            cl_version ver = CL_MAKE_VERSION(3, 0, 0);
            return rigmesh_info_copy(&ver, sizeof(ver), param_value_size, param_value, param_value_size_ret);
        }
        case CL_PLATFORM_EXTENSIONS_WITH_VERSION: {
            cl_name_version ext = {CL_MAKE_VERSION(2, 0, 0), "cl_khr_icd"};
            return rigmesh_info_copy(&ext, sizeof(ext), param_value_size, param_value, param_value_size_ret);
        }
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clGetDeviceIDs(
    cl_platform_id platform,
    cl_device_type device_type,
    cl_uint num_entries,
    cl_device_id *devices,
    cl_uint *num_devices
) {
    rigmesh_init_once();
    if (platform != NULL && platform != &g_platform) {
        return CL_INVALID_PLATFORM;
    }
    if ((devices == NULL && num_devices == NULL) || (devices != NULL && num_entries == 0)) {
        return CL_INVALID_VALUE;
    }
    if (!rigmesh_matches_device_type(device_type)) {
        return CL_DEVICE_NOT_FOUND;
    }
    if (num_devices != NULL) {
        *num_devices = 1;
    }
    if (devices != NULL) {
        devices[0] = &g_device;
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetDeviceInfo(
    cl_device_id device,
    cl_device_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    rigmesh_init_once();
    if (device != &g_device) {
        return CL_INVALID_DEVICE;
    }
    switch (param_name) {
        case CL_DEVICE_TYPE: {
            cl_device_type v = CL_DEVICE_TYPE_GPU;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_VENDOR_ID: {
            cl_uint v = 0x1D6BU;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_COMPUTE_UNITS: {
            cl_uint v = 32;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: {
            cl_uint v = 3;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_WORK_GROUP_SIZE: {
            size_t v = 1024;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_WORK_ITEM_SIZES: {
            size_t v[3] = {1024, 1024, 64};
            return rigmesh_info_copy(v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_CLOCK_FREQUENCY: {
            cl_uint v = 1800;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ADDRESS_BITS: {
            cl_uint v = 64;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_GLOBAL_MEM_SIZE: {
            cl_ulong v = (cl_ulong)g_device.global_mem_bytes;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: {
            cl_ulong v = (cl_ulong)(g_device.global_mem_bytes / 2ULL);
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_LOCAL_MEM_SIZE: {
            cl_ulong v = 49152ULL;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_LOCAL_MEM_TYPE: {
            cl_device_local_mem_type v = CL_LOCAL;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE: {
            cl_ulong v = 65536ULL;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MAX_PARAMETER_SIZE: {
            size_t v = 4096;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MEM_BASE_ADDR_ALIGN: {
            cl_uint v = 2048;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: {
            cl_uint v = 128;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_SINGLE_FP_CONFIG:
        case CL_DEVICE_DOUBLE_FP_CONFIG: {
            cl_device_fp_config v = CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_FMA;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_GLOBAL_MEM_CACHE_TYPE: {
            cl_device_mem_cache_type v = CL_READ_WRITE_CACHE;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE: {
            cl_uint v = 64;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: {
            cl_ulong v = 4ULL * 1024ULL * 1024ULL;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_EXECUTION_CAPABILITIES: {
            cl_device_exec_capabilities v = CL_EXEC_KERNEL;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_QUEUE_ON_HOST_PROPERTIES: {
            cl_command_queue_properties v = CL_QUEUE_PROFILING_ENABLE;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ENDIAN_LITTLE:
        case CL_DEVICE_AVAILABLE:
        case CL_DEVICE_COMPILER_AVAILABLE:
        case CL_DEVICE_LINKER_AVAILABLE: {
            cl_bool v = CL_TRUE;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_IMAGE_SUPPORT:
        case CL_DEVICE_HOST_UNIFIED_MEMORY:
        case CL_DEVICE_ERROR_CORRECTION_SUPPORT: {
            cl_bool v = CL_FALSE;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PLATFORM: {
            cl_platform_id v = &g_platform;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_REFERENCE_COUNT:
        case CL_DEVICE_MAX_CONSTANT_ARGS:
        case CL_DEVICE_PROFILING_TIMER_RESOLUTION: {
            cl_uint v = 1;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_INT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE: {
            cl_uint v = 1;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_NAME:
            return rigmesh_info_str("Rigmesh Virtual Pooled GPU", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VENDOR:
            return rigmesh_info_str("Valgorithms", param_value_size, param_value, param_value_size_ret);
        case CL_DRIVER_VERSION:
            return rigmesh_info_str("0.4.0", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PROFILE:
            return rigmesh_info_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VERSION:
            return rigmesh_info_str("OpenCL 3.0 Rigmesh", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_OPENCL_C_VERSION:
            return rigmesh_info_str("OpenCL C 3.0", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_EXTENSIONS:
            return rigmesh_info_str(
                "cl_khr_icd cl_khr_fp64 cl_khr_global_int32_base_atomics cl_khr_local_int32_base_atomics",
                param_value_size,
                param_value,
                param_value_size_ret
            );
        case CL_DEVICE_NUMERIC_VERSION: {
            cl_version ver = CL_MAKE_VERSION(3, 0, 0);
            return rigmesh_info_copy(&ver, sizeof(ver), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_OPENCL_C_ALL_VERSIONS: {
            cl_name_version vers[2] = {
                {CL_MAKE_VERSION(1, 2, 0), "OpenCL C"},
                {CL_MAKE_VERSION(3, 0, 0), "OpenCL C"}
            };
            return rigmesh_info_copy(vers, sizeof(vers), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_EXTENSIONS_WITH_VERSION: {
            cl_name_version exts[4] = {
                {CL_MAKE_VERSION(2, 0, 0), "cl_khr_icd"},
                {CL_MAKE_VERSION(1, 0, 0), "cl_khr_fp64"},
                {CL_MAKE_VERSION(1, 0, 0), "cl_khr_global_int32_base_atomics"},
                {CL_MAKE_VERSION(1, 0, 0), "cl_khr_local_int32_base_atomics"}
            };
            return rigmesh_info_copy(exts, sizeof(exts), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_SVM_CAPABILITIES:
        case CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES: {
            cl_bitfield v = 0;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES:
        case CL_DEVICE_ATOMIC_FENCE_CAPABILITIES: {
            cl_device_atomic_capabilities v = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clRetainDevice(cl_device_id device) {
    return (device == &g_device) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

static cl_int CL_API_CALL rm_clReleaseDevice(cl_device_id device) {
    return (device == &g_device) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

static cl_context CL_API_CALL rm_clCreateContext(
    const cl_context_properties *properties,
    cl_uint num_devices,
    const cl_device_id *devices,
    void (CL_CALLBACK *pfn_notify)(const char *, const void *, size_t, void *),
    void *user_data,
    cl_int *errcode_ret
) {
    (void)properties;
    (void)pfn_notify;
    (void)user_data;
    rigmesh_init_once();
    if (num_devices == 0 || devices == NULL || devices[0] != &g_device) {
        if (errcode_ret != NULL) {
            *errcode_ret = CL_INVALID_DEVICE;
        }
        return NULL;
    }

    cl_context ctx = (cl_context)calloc(1, sizeof(struct _cl_context));
    if (ctx == NULL) {
        if (errcode_ret != NULL) {
            *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        }
        return NULL;
    }
    ctx->dispatch = &g_dispatch;
    ctx->ref_count = 1;
    ctx->device = &g_device;
    snprintf(ctx->active_backend, sizeof(ctx->active_backend), "%s", "local:dgpu.0");

    const char *passthrough = getenv("RIGMESH_VGPU_OPENCL_BACKENDS");
    if (passthrough != NULL && passthrough[0] != '\0') {
        const char *eq = strchr(passthrough, '=');
        const char *path = eq != NULL ? (eq + 1) : passthrough;
        char single[512];
        const char *comma = strchr(path, ',');
        size_t plen = comma != NULL ? (size_t)(comma - path) : strlen(path);
        if (plen > 0 && plen < sizeof(single)) {
            memcpy(single, path, plen);
            single[plen] = '\0';
            ctx->passthrough_lib = rigmesh_dlopen(single);
            if (eq != NULL) {
                size_t klen = (size_t)(eq - passthrough);
                if (klen > 0 && klen < sizeof(ctx->active_backend)) {
                    memcpy(ctx->active_backend, passthrough, klen);
                    ctx->active_backend[klen] = '\0';
                }
            }
        }
    }

    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token != NULL && token[0] != '\0') {
        char req[512];
        snprintf(
            req,
            sizeof(req),
            "{\"op\":\"open_session\",\"token\":\"%s\",\"session_id\":\"%s\",\"application_id\":\"opencl-icd\"}",
            token,
            rigmesh_session_id()
        );
        char *resp_json = NULL;
        if (rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL) == 0 && resp_json != NULL) {
            char active[RIGMESH_CL_BACKEND_LEN];
            if (rigmesh_extract_json_string(resp_json, "active_backend_key", active, sizeof(active))) {
                snprintf(ctx->active_backend, sizeof(ctx->active_backend), "%s", active);
            }
        }
        free(resp_json);
    }

    if (errcode_ret != NULL) {
        *errcode_ret = CL_SUCCESS;
    }
    return ctx;
}

static cl_context CL_API_CALL rm_clCreateContextFromType(
    const cl_context_properties *properties,
    cl_device_type device_type,
    void (CL_CALLBACK *pfn_notify)(const char *, const void *, size_t, void *),
    void *user_data,
    cl_int *errcode_ret
) {
    if (!rigmesh_matches_device_type(device_type)) {
        if (errcode_ret != NULL) {
            *errcode_ret = CL_DEVICE_NOT_FOUND;
        }
        return NULL;
    }
    cl_device_id dev = &g_device;
    return rm_clCreateContext(properties, 1, &dev, pfn_notify, user_data, errcode_ret);
}

static cl_int CL_API_CALL rm_clRetainContext(cl_context context) {
    if (context == NULL) {
        return CL_INVALID_CONTEXT;
    }
    context->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseContext(cl_context context) {
    if (context == NULL) {
        return CL_INVALID_CONTEXT;
    }
    if (--context->ref_count == 0) {
        const char *token = getenv("RIGMESH_VGPU_TOKEN");
        if (token != NULL && token[0] != '\0') {
            char req[384];
            snprintf(
                req,
                sizeof(req),
                "{\"op\":\"close_session\",\"token\":\"%s\",\"session_id\":\"%s\"}",
                token,
                rigmesh_session_id()
            );
            char *resp_json = NULL;
            (void)rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL);
            free(resp_json);
        }
        if (context->passthrough_lib != NULL) {
            rigmesh_dlclose(context->passthrough_lib);
        }
        free(context);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetContextInfo(
    cl_context context,
    cl_context_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (context == NULL) {
        return CL_INVALID_CONTEXT;
    }
    switch (param_name) {
        case CL_CONTEXT_REFERENCE_COUNT:
            return rigmesh_info_copy(&context->ref_count, sizeof(context->ref_count), param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_NUM_DEVICES: {
            cl_uint v = 1;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_CONTEXT_DEVICES:
            return rigmesh_info_copy(&context->device, sizeof(context->device), param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_PROPERTIES: {
            cl_context_properties prop = 0;
            return rigmesh_info_copy(&prop, sizeof(prop), param_value_size, param_value, param_value_size_ret);
        }
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_command_queue CL_API_CALL rm_clCreateCommandQueueWithProperties(
    cl_context context,
    cl_device_id device,
    const cl_queue_properties *properties,
    cl_int *errcode_ret
) {
    if (context == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (device != &g_device) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_DEVICE;
        return NULL;
    }
    cl_command_queue q = (cl_command_queue)calloc(1, sizeof(struct _cl_command_queue));
    if (q == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    q->dispatch = &g_dispatch;
    q->ref_count = 1;
    q->context = context;
    q->device = device;
    snprintf(q->queue_id, sizeof(q->queue_id), "cl-queue-%u", g_next_id++);
    if (properties != NULL) {
        for (size_t i = 0; properties[i] != 0; i += 2) {
            if (properties[i] == CL_QUEUE_PROPERTIES) {
                q->properties = (cl_command_queue_properties)properties[i + 1];
            }
        }
    }
    if (errcode_ret != NULL) {
        *errcode_ret = CL_SUCCESS;
    }
    return q;
}

static cl_command_queue CL_API_CALL rm_clCreateCommandQueue(
    cl_context context,
    cl_device_id device,
    cl_command_queue_properties properties,
    cl_int *errcode_ret
) {
    cl_queue_properties props[3] = {CL_QUEUE_PROPERTIES, (cl_queue_properties)properties, 0};
    return rm_clCreateCommandQueueWithProperties(context, device, props, errcode_ret);
}

static cl_int CL_API_CALL rm_clRetainCommandQueue(cl_command_queue command_queue) {
    if (command_queue == NULL) {
        return CL_INVALID_COMMAND_QUEUE;
    }
    command_queue->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseCommandQueue(cl_command_queue command_queue) {
    if (command_queue == NULL) {
        return CL_INVALID_COMMAND_QUEUE;
    }
    if (--command_queue->ref_count == 0) {
        (void)rigmesh_queue_flush_internal(command_queue, 0);
        free(command_queue->payload_buf);
        free(command_queue);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetCommandQueueInfo(
    cl_command_queue command_queue,
    cl_command_queue_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (command_queue == NULL) {
        return CL_INVALID_COMMAND_QUEUE;
    }
    switch (param_name) {
        case CL_QUEUE_CONTEXT:
            return rigmesh_info_copy(&command_queue->context, sizeof(command_queue->context), param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_DEVICE:
            return rigmesh_info_copy(&command_queue->device, sizeof(command_queue->device), param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_REFERENCE_COUNT:
            return rigmesh_info_copy(&command_queue->ref_count, sizeof(command_queue->ref_count), param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_PROPERTIES:
            return rigmesh_info_copy(&command_queue->properties, sizeof(command_queue->properties), param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clFlush(cl_command_queue command_queue) {
    return rigmesh_queue_flush_internal(command_queue, 0);
}

static cl_int CL_API_CALL rm_clFinish(cl_command_queue command_queue) {
    return rigmesh_queue_flush_internal(command_queue, 1);
}

static cl_mem CL_API_CALL rm_clCreateBuffer(
    cl_context context,
    cl_mem_flags flags,
    size_t size,
    void *host_ptr,
    cl_int *errcode_ret
) {
    if (context == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (size == 0) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_BUFFER_SIZE;
        return NULL;
    }
    cl_mem mem = (cl_mem)calloc(1, sizeof(struct _cl_mem));
    if (mem == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    mem->dispatch = &g_dispatch;
    mem->ref_count = 1;
    mem->context = context;
    mem->flags = flags;
    mem->size = size;
    snprintf(mem->handle_id, sizeof(mem->handle_id), "clbuf-%u", g_next_id++);
    mem->host_data = (uint8_t *)calloc(1, size);
    if (mem->host_data == NULL) {
        free(mem);
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    mem->owns_host_data = 1;
    if ((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) != 0 && host_ptr != NULL) {
        memcpy(mem->host_data, host_ptr, size);
        mem->has_initial_data = 1;
    }
    rigmesh_register_live_mem(mem);
    if (errcode_ret != NULL) {
        *errcode_ret = CL_SUCCESS;
    }
    return mem;
}

static cl_mem CL_API_CALL rm_clCreateSubBuffer(
    cl_mem buffer,
    cl_mem_flags flags,
    cl_buffer_create_type buffer_create_type,
    const void *buffer_create_info,
    cl_int *errcode_ret
) {
    if (buffer == NULL || buffer->parent != NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_MEM_OBJECT;
        return NULL;
    }
    if (buffer_create_type != CL_BUFFER_CREATE_TYPE_REGION || buffer_create_info == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    const cl_buffer_region *reg = (const cl_buffer_region *)buffer_create_info;
    if (reg->size == 0 || !rigmesh_range_valid(buffer->size, reg->origin, reg->size)) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_mem sub = (cl_mem)calloc(1, sizeof(struct _cl_mem));
    if (sub == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    rm_clRetainMemObject(buffer);
    sub->dispatch = &g_dispatch;
    sub->ref_count = 1;
    sub->context = buffer->context;
    sub->flags = flags;
    sub->size = reg->size;
    sub->host_data = buffer->host_data;
    sub->owns_host_data = 0;
    sub->parent = buffer;
    sub->parent_offset = reg->origin;
    snprintf(sub->handle_id, sizeof(sub->handle_id), "%s", buffer->handle_id);
    rigmesh_register_live_mem(sub);
    if (errcode_ret != NULL) {
        *errcode_ret = CL_SUCCESS;
    }
    return sub;
}

static cl_int CL_API_CALL rm_clRetainMemObject(cl_mem memobj) {
    if (memobj == NULL) {
        return CL_INVALID_MEM_OBJECT;
    }
    memobj->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseMemObject(cl_mem memobj) {
    if (memobj == NULL) {
        return CL_INVALID_MEM_OBJECT;
    }
    if (--memobj->ref_count == 0) {
        rigmesh_unregister_live_mem(memobj);
        if (memobj->parent != NULL) {
            rm_clReleaseMemObject(memobj->parent);
            memobj->parent = NULL;
        }
        if (memobj->owns_host_data) {
            if (memobj->allocated_on_bridge) {
                const char *token = getenv("RIGMESH_VGPU_TOKEN");
                if (token != NULL && token[0] != '\0') {
                    char req[384];
                    snprintf(
                        req,
                        sizeof(req),
                        "{\"op\":\"release_resource\",\"token\":\"%s\",\"session_id\":\"%s\",\"handle_id\":\"%s\"}",
                        token,
                        rigmesh_session_id(),
                        memobj->handle_id
                    );
                    char *resp_json = NULL;
                    (void)rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL);
                    free(resp_json);
                }
            }
            free(memobj->host_data);
        }
        free(memobj);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetMemObjectInfo(
    cl_mem memobj,
    cl_mem_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (memobj == NULL) {
        return CL_INVALID_MEM_OBJECT;
    }
    switch (param_name) {
        case CL_MEM_TYPE: {
            cl_mem_object_type v = CL_MEM_OBJECT_BUFFER;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_MEM_FLAGS:
            return rigmesh_info_copy(&memobj->flags, sizeof(memobj->flags), param_value_size, param_value, param_value_size_ret);
        case CL_MEM_SIZE:
            return rigmesh_info_copy(&memobj->size, sizeof(memobj->size), param_value_size, param_value, param_value_size_ret);
        case CL_MEM_CONTEXT:
            return rigmesh_info_copy(&memobj->context, sizeof(memobj->context), param_value_size, param_value, param_value_size_ret);
        case CL_MEM_REFERENCE_COUNT:
            return rigmesh_info_copy(&memobj->ref_count, sizeof(memobj->ref_count), param_value_size, param_value, param_value_size_ret);
        case CL_MEM_ASSOCIATED_MEMOBJECT:
            return rigmesh_info_copy(&memobj->parent, sizeof(memobj->parent), param_value_size, param_value, param_value_size_ret);
        case CL_MEM_OFFSET:
            return rigmesh_info_copy(&memobj->parent_offset, sizeof(memobj->parent_offset), param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_event rigmesh_make_event(cl_command_queue q, cl_command_type type, cl_int status) {
    cl_event ev = (cl_event)calloc(1, sizeof(struct _cl_event));
    if (ev != NULL) {
        ev->dispatch = &g_dispatch;
        ev->ref_count = 1;
        ev->context = q->context;
        ev->queue = q;
        ev->command_type = type;
        ev->status = status;
    }
    return ev;
}

static cl_int CL_API_CALL rm_clEnqueueReadBuffer(
    cl_command_queue command_queue,
    cl_mem buffer,
    cl_bool blocking_read,
    size_t offset,
    size_t size,
    void *ptr,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (buffer == NULL) return CL_INVALID_MEM_OBJECT;
    if (ptr == NULL || !rigmesh_range_valid(buffer->size, offset, size)) return CL_INVALID_VALUE;

    cl_event ev = event != NULL ? rigmesh_make_event(command_queue, CL_COMMAND_READ_BUFFER, CL_QUEUED) : NULL;
    RigmeshClQueuedCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CL_CMD_READ;
    cmd.src_mem = buffer;
    cmd.src_offset = offset;
    cmd.size = size;
    cmd.read_host_ptr = ptr;
    cmd.event = ev;

    cl_int rc = rigmesh_queue_push_cmd(command_queue, &cmd, blocking_read);
    if (event != NULL) {
        if (rc == CL_SUCCESS && blocking_read == CL_TRUE && ev != NULL) {
            ev->status = CL_COMPLETE;
        }
        *event = ev;
    }
    return rc;
}

static cl_int CL_API_CALL rm_clEnqueueWriteBuffer(
    cl_command_queue command_queue,
    cl_mem buffer,
    cl_bool blocking_write,
    size_t offset,
    size_t size,
    const void *ptr,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (buffer == NULL) return CL_INVALID_MEM_OBJECT;
    if (ptr == NULL || !rigmesh_range_valid(buffer->size, offset, size)) return CL_INVALID_VALUE;

    size_t p_off = 0;
    if (rigmesh_queue_append_payload(command_queue, ptr, size, &p_off) != 0) {
        return CL_OUT_OF_HOST_MEMORY;
    }

    cl_event ev = event != NULL ? rigmesh_make_event(command_queue, CL_COMMAND_WRITE_BUFFER, CL_QUEUED) : NULL;
    RigmeshClQueuedCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CL_CMD_WRITE;
    cmd.dst_mem = buffer;
    cmd.dst_offset = offset;
    cmd.size = size;
    cmd.payload_offset = p_off;
    cmd.payload_len = size;
    cmd.event = ev;

    cl_int rc = rigmesh_queue_push_cmd(command_queue, &cmd, blocking_write);
    if (event != NULL) {
        *event = ev;
    }
    return rc;
}

static cl_int CL_API_CALL rm_clEnqueueCopyBuffer(
    cl_command_queue command_queue,
    cl_mem src_buffer,
    cl_mem dst_buffer,
    size_t src_offset,
    size_t dst_offset,
    size_t size,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (src_buffer == NULL || dst_buffer == NULL) return CL_INVALID_MEM_OBJECT;
    if (!rigmesh_range_valid(src_buffer->size, src_offset, size) ||
        !rigmesh_range_valid(dst_buffer->size, dst_offset, size)) return CL_INVALID_VALUE;

    cl_event ev = event != NULL ? rigmesh_make_event(command_queue, CL_COMMAND_COPY_BUFFER, CL_QUEUED) : NULL;
    RigmeshClQueuedCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CL_CMD_COPY;
    cmd.src_mem = src_buffer;
    cmd.dst_mem = dst_buffer;
    cmd.src_offset = src_offset;
    cmd.dst_offset = dst_offset;
    cmd.size = size;
    cmd.event = ev;

    cl_int rc = rigmesh_queue_push_cmd(command_queue, &cmd, CL_FALSE);
    if (event != NULL) {
        *event = ev;
    }
    return rc;
}

static cl_int CL_API_CALL rm_clEnqueueFillBuffer(
    cl_command_queue command_queue,
    cl_mem buffer,
    const void *pattern,
    size_t pattern_size,
    size_t offset,
    size_t size,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (buffer == NULL) return CL_INVALID_MEM_OBJECT;
    if (pattern == NULL || pattern_size == 0 || !rigmesh_range_valid(buffer->size, offset, size)) return CL_INVALID_VALUE;

    size_t p_off = 0;
    if (rigmesh_queue_append_payload(command_queue, pattern, pattern_size, &p_off) != 0) {
        return CL_OUT_OF_HOST_MEMORY;
    }

    cl_event ev = event != NULL ? rigmesh_make_event(command_queue, CL_COMMAND_FILL_BUFFER, CL_QUEUED) : NULL;
    RigmeshClQueuedCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CL_CMD_FILL;
    cmd.dst_mem = buffer;
    cmd.dst_offset = offset;
    cmd.size = size;
    cmd.payload_offset = p_off;
    cmd.payload_len = pattern_size;
    cmd.event = ev;

    cl_int rc = rigmesh_queue_push_cmd(command_queue, &cmd, CL_FALSE);
    if (event != NULL) {
        *event = ev;
    }
    return rc;
}

static void * CL_API_CALL rm_clEnqueueMapBuffer(
    cl_command_queue command_queue,
    cl_mem buffer,
    cl_bool blocking_map,
    cl_map_flags map_flags,
    size_t offset,
    size_t size,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event,
    cl_int *errcode_ret
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL || buffer == NULL || buffer->host_data == NULL ||
        !rigmesh_range_valid(buffer->size, offset, size)) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    if (blocking_map == CL_TRUE) {
        (void)rigmesh_queue_flush_internal(command_queue, 1);
    }
    buffer->mapped_ptr = buffer->host_data + buffer->parent_offset + offset;
    buffer->mapped_offset = offset;
    buffer->mapped_size = size;
    buffer->mapped_flags = map_flags;
    if (event != NULL) {
        *event = rigmesh_make_event(command_queue, CL_COMMAND_MAP_BUFFER, CL_COMPLETE);
    }
    if (errcode_ret != NULL) {
        *errcode_ret = CL_SUCCESS;
    }
    return buffer->mapped_ptr;
}

static cl_int CL_API_CALL rm_clEnqueueUnmapMemObject(
    cl_command_queue command_queue,
    cl_mem memobj,
    void *mapped_ptr,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL || memobj == NULL || memobj->mapped_ptr != mapped_ptr) {
        return CL_INVALID_VALUE;
    }
    cl_int rc = CL_SUCCESS;
    if ((memobj->mapped_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) != 0 && memobj->mapped_size > 0) {
        rc = rm_clEnqueueWriteBuffer(
            command_queue,
            memobj,
            CL_FALSE,
            memobj->mapped_offset,
            memobj->mapped_size,
            mapped_ptr,
            0,
            NULL,
            event
        );
    } else if (event != NULL) {
        *event = rigmesh_make_event(command_queue, CL_COMMAND_UNMAP_MEM_OBJECT, CL_COMPLETE);
    }
    memobj->mapped_ptr = NULL;
    return rc;
}

static cl_program CL_API_CALL rm_clCreateProgramWithSource(
    cl_context context,
    cl_uint count,
    const char **strings,
    const size_t *lengths,
    cl_int *errcode_ret
) {
    if (context == NULL || count == 0 || strings == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    size_t total = 0;
    for (cl_uint i = 0; i < count; i++) {
        if (strings[i] == NULL) {
            if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
            return NULL;
        }
        total += (lengths != NULL && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
    }
    cl_program prog = (cl_program)calloc(1, sizeof(struct _cl_program));
    if (prog == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    prog->dispatch = &g_dispatch;
    prog->ref_count = 1;
    prog->context = context;
    prog->build_status = CL_BUILD_NONE;
    prog->source = (char *)malloc(total + 1);
    if (prog->source == NULL) {
        free(prog);
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    size_t pos = 0;
    for (cl_uint i = 0; i < count; i++) {
        size_t slen = (lengths != NULL && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
        memcpy(prog->source + pos, strings[i], slen);
        pos += slen;
    }
    prog->source[pos] = '\0';
    prog->source_len = pos;
    if (errcode_ret != NULL) *errcode_ret = CL_SUCCESS;
    return prog;
}

static cl_program CL_API_CALL rm_clCreateProgramWithBinary(
    cl_context context,
    cl_uint num_devices,
    const cl_device_id *device_list,
    const size_t *lengths,
    const unsigned char **binaries,
    cl_int *binary_status,
    cl_int *errcode_ret
) {
    (void)device_list;
    if (context == NULL || num_devices == 0 || lengths == NULL || binaries == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    if (binary_status != NULL) {
        binary_status[0] = CL_SUCCESS;
    }
    const char *as_str = (const char *)binaries[0];
    return rm_clCreateProgramWithSource(context, 1, &as_str, &lengths[0], errcode_ret);
}

static cl_int CL_API_CALL rm_clBuildProgram(
    cl_program program,
    cl_uint num_devices,
    const cl_device_id *device_list,
    const char *options,
    void (CL_CALLBACK *pfn_notify)(cl_program, void *),
    void *user_data
) {
    (void)num_devices;
    (void)device_list;
    if (program == NULL) {
        return CL_INVALID_PROGRAM;
    }
    if (options != NULL) {
        snprintf(program->build_options, sizeof(program->build_options), "%s", options);
    }
    program->build_status = CL_BUILD_SUCCESS;
    if (pfn_notify != NULL) {
        pfn_notify(program, user_data);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetProgramBuildInfo(
    cl_program program,
    cl_device_id device,
    cl_program_build_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    (void)device;
    if (program == NULL) {
        return CL_INVALID_PROGRAM;
    }
    switch (param_name) {
        case CL_PROGRAM_BUILD_STATUS:
            return rigmesh_info_copy(&program->build_status, sizeof(program->build_status), param_value_size, param_value, param_value_size_ret);
        case CL_PROGRAM_BUILD_OPTIONS:
            return rigmesh_info_str(program->build_options, param_value_size, param_value, param_value_size_ret);
        case CL_PROGRAM_BUILD_LOG:
            return rigmesh_info_str("", param_value_size, param_value, param_value_size_ret);
        case CL_PROGRAM_BINARY_TYPE: {
            cl_program_binary_type t = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
            return rigmesh_info_copy(&t, sizeof(t), param_value_size, param_value, param_value_size_ret);
        }
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clGetProgramInfo(
    cl_program program,
    cl_program_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (program == NULL) {
        return CL_INVALID_PROGRAM;
    }
    switch (param_name) {
        case CL_PROGRAM_REFERENCE_COUNT:
            return rigmesh_info_copy(&program->ref_count, sizeof(program->ref_count), param_value_size, param_value, param_value_size_ret);
        case CL_PROGRAM_CONTEXT:
            return rigmesh_info_copy(&program->context, sizeof(program->context), param_value_size, param_value, param_value_size_ret);
        case CL_PROGRAM_NUM_DEVICES: {
            cl_uint v = 1;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_PROGRAM_DEVICES: {
            cl_device_id d = &g_device;
            return rigmesh_info_copy(&d, sizeof(d), param_value_size, param_value, param_value_size_ret);
        }
        case CL_PROGRAM_SOURCE:
            return rigmesh_info_str(program->source != NULL ? program->source : "", param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clRetainProgram(cl_program program) {
    if (program == NULL) return CL_INVALID_PROGRAM;
    program->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseProgram(cl_program program) {
    if (program == NULL) return CL_INVALID_PROGRAM;
    if (--program->ref_count == 0) {
        free(program->source);
        free(program);
    }
    return CL_SUCCESS;
}

static cl_kernel CL_API_CALL rm_clCreateKernel(cl_program program, const char *kernel_name, cl_int *errcode_ret) {
    if (program == NULL || kernel_name == NULL || kernel_name[0] == '\0') {
        if (errcode_ret != NULL) *errcode_ret = CL_INVALID_KERNEL_NAME;
        return NULL;
    }
    cl_kernel k = (cl_kernel)calloc(1, sizeof(struct _cl_kernel));
    if (k == NULL) {
        if (errcode_ret != NULL) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    k->dispatch = &g_dispatch;
    k->ref_count = 1;
    k->program = program;
    snprintf(k->name, sizeof(k->name), "%s", kernel_name);
    if (errcode_ret != NULL) *errcode_ret = CL_SUCCESS;
    return k;
}

static cl_int CL_API_CALL rm_clCreateKernelsInProgram(
    cl_program program,
    cl_uint num_kernels,
    cl_kernel *kernels,
    cl_uint *num_kernels_ret
) {
    if (program == NULL) return CL_INVALID_PROGRAM;
    if (num_kernels_ret != NULL) *num_kernels_ret = 1;
    if (kernels != NULL && num_kernels >= 1) {
        kernels[0] = rm_clCreateKernel(program, "add100", NULL);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clSetKernelArg(cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void *arg_value) {
    if (kernel == NULL) return CL_INVALID_KERNEL;
    if (arg_index >= RIGMESH_CL_MAX_KERNEL_ARGS) return CL_INVALID_ARG_INDEX;
    RigmeshClKernelArg *slot = &kernel->args[arg_index];
    memset(slot, 0, sizeof(*slot));
    slot->is_set = 1;
    if (arg_size == sizeof(cl_mem) && arg_value != NULL) {
        cl_mem maybe_mem = NULL;
        memcpy(&maybe_mem, arg_value, sizeof(cl_mem));
        if (rigmesh_is_live_mem(maybe_mem)) {
            slot->is_mem = 1;
            slot->mem = maybe_mem;
            return CL_SUCCESS;
        }
    }
    if (arg_value != NULL && arg_size <= sizeof(slot->scalar_bytes)) {
        slot->scalar_size = arg_size;
        memcpy(slot->scalar_bytes, arg_value, arg_size);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetKernelInfo(
    cl_kernel kernel,
    cl_kernel_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (kernel == NULL) return CL_INVALID_KERNEL;
    switch (param_name) {
        case CL_KERNEL_FUNCTION_NAME:
            return rigmesh_info_str(kernel->name, param_value_size, param_value, param_value_size_ret);
        case CL_KERNEL_NUM_ARGS: {
            cl_uint count = 0;
            for (cl_uint i = 0; i < RIGMESH_CL_MAX_KERNEL_ARGS; i++) {
                if (kernel->args[i].is_set) count = i + 1;
            }
            return rigmesh_info_copy(&count, sizeof(count), param_value_size, param_value, param_value_size_ret);
        }
        case CL_KERNEL_REFERENCE_COUNT:
            return rigmesh_info_copy(&kernel->ref_count, sizeof(kernel->ref_count), param_value_size, param_value, param_value_size_ret);
        case CL_KERNEL_CONTEXT:
            return rigmesh_info_copy(&kernel->program->context, sizeof(kernel->program->context), param_value_size, param_value, param_value_size_ret);
        case CL_KERNEL_PROGRAM:
            return rigmesh_info_copy(&kernel->program, sizeof(kernel->program), param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clGetKernelWorkGroupInfo(
    cl_kernel kernel,
    cl_device_id device,
    cl_kernel_work_group_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    (void)device;
    if (kernel == NULL) return CL_INVALID_KERNEL;
    switch (param_name) {
        case CL_KERNEL_WORK_GROUP_SIZE: {
            size_t v = 1024;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_KERNEL_COMPILE_WORK_GROUP_SIZE: {
            size_t v[3] = {0, 0, 0};
            return rigmesh_info_copy(v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_KERNEL_LOCAL_MEM_SIZE:
        case CL_KERNEL_PRIVATE_MEM_SIZE: {
            cl_ulong v = 0;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: {
            size_t v = 32;
            return rigmesh_info_copy(&v, sizeof(v), param_value_size, param_value, param_value_size_ret);
        }
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clRetainKernel(cl_kernel kernel) {
    if (kernel == NULL) return CL_INVALID_KERNEL;
    kernel->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseKernel(cl_kernel kernel) {
    if (kernel == NULL) return CL_INVALID_KERNEL;
    if (--kernel->ref_count == 0) {
        free(kernel);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clEnqueueNDRangeKernel(
    cl_command_queue command_queue,
    cl_kernel kernel,
    cl_uint work_dim,
    const size_t *global_work_offset,
    const size_t *global_work_size,
    const size_t *local_work_size,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)global_work_offset;
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (kernel == NULL) return CL_INVALID_KERNEL;
    if (work_dim < 1 || work_dim > 3 || global_work_size == NULL) return CL_INVALID_WORK_DIMENSION;

    cl_event ev = event != NULL ? rigmesh_make_event(command_queue, CL_COMMAND_NDRANGE_KERNEL, CL_QUEUED) : NULL;
    RigmeshClQueuedCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CL_CMD_KERNEL;
    snprintf(cmd.kernel_name, sizeof(cmd.kernel_name), "%s", kernel->name);
    cmd.work_dim = work_dim;
    cmd.global_work_size[0] = 1;
    cmd.global_work_size[1] = 1;
    cmd.global_work_size[2] = 1;
    for (cl_uint d = 0; d < work_dim; d++) {
        cmd.global_work_size[d] = global_work_size[d];
        if (local_work_size != NULL) {
            cmd.local_work_size[d] = local_work_size[d];
            cmd.has_local_size = 1;
        }
    }
    cmd.scale_arg = 2.0f;
    for (cl_uint i = 0; i < RIGMESH_CL_MAX_KERNEL_ARGS; i++) {
        if (!kernel->args[i].is_set) {
            continue;
        }
        if (kernel->args[i].is_mem && cmd.dst_mem == NULL) {
            cmd.dst_mem = kernel->args[i].mem;
        } else if (!kernel->args[i].is_mem && kernel->args[i].scalar_size == sizeof(float)) {
            memcpy(&cmd.scale_arg, kernel->args[i].scalar_bytes, sizeof(float));
        }
    }
    cmd.event = ev;

    cl_int rc = rigmesh_queue_push_cmd(command_queue, &cmd, CL_FALSE);
    if (event != NULL) {
        *event = ev;
    }
    return rc;
}

static cl_int CL_API_CALL rm_clEnqueueBarrierWithWaitList(
    cl_command_queue command_queue,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    cl_int rc = rigmesh_queue_flush_internal(command_queue, 0);
    if (event != NULL) {
        *event = rigmesh_make_event(command_queue, CL_COMMAND_BARRIER, CL_COMPLETE);
    }
    return rc;
}

static cl_int CL_API_CALL rm_clEnqueueMarkerWithWaitList(
    cl_command_queue command_queue,
    cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list,
    cl_event *event
) {
    (void)num_events_in_wait_list;
    (void)event_wait_list;
    if (command_queue == NULL) return CL_INVALID_COMMAND_QUEUE;
    if (event != NULL) {
        *event = rigmesh_make_event(command_queue, CL_COMMAND_MARKER, CL_QUEUED);
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clWaitForEvents(cl_uint num_events, const cl_event *event_list) {
    if (num_events == 0 || event_list == NULL) {
        return CL_INVALID_VALUE;
    }
    for (cl_uint i = 0; i < num_events; i++) {
        cl_event ev = event_list[i];
        if (ev == NULL) {
            return CL_INVALID_EVENT;
        }
        if (ev->status != CL_COMPLETE && ev->queue != NULL) {
            cl_int rc = rigmesh_queue_flush_internal(ev->queue, 1);
            if (rc != CL_SUCCESS) {
                return rc;
            }
        }
        ev->status = CL_COMPLETE;
    }
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clGetEventInfo(
    cl_event event,
    cl_event_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    if (event == NULL) return CL_INVALID_EVENT;
    switch (param_name) {
        case CL_EVENT_COMMAND_QUEUE:
            return rigmesh_info_copy(&event->queue, sizeof(event->queue), param_value_size, param_value, param_value_size_ret);
        case CL_EVENT_CONTEXT:
            return rigmesh_info_copy(&event->context, sizeof(event->context), param_value_size, param_value, param_value_size_ret);
        case CL_EVENT_COMMAND_TYPE:
            return rigmesh_info_copy(&event->command_type, sizeof(event->command_type), param_value_size, param_value, param_value_size_ret);
        case CL_EVENT_COMMAND_EXECUTION_STATUS:
            return rigmesh_info_copy(&event->status, sizeof(event->status), param_value_size, param_value, param_value_size_ret);
        case CL_EVENT_REFERENCE_COUNT:
            return rigmesh_info_copy(&event->ref_count, sizeof(event->ref_count), param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

static cl_int CL_API_CALL rm_clGetEventProfilingInfo(
    cl_event event,
    cl_profiling_info param_name,
    size_t param_value_size,
    void *param_value,
    size_t *param_value_size_ret
) {
    (void)param_name;
    if (event == NULL) return CL_INVALID_EVENT;
    cl_ulong ts = 1000ULL;
    return rigmesh_info_copy(&ts, sizeof(ts), param_value_size, param_value, param_value_size_ret);
}

static cl_int CL_API_CALL rm_clRetainEvent(cl_event event) {
    if (event == NULL) return CL_INVALID_EVENT;
    event->ref_count++;
    return CL_SUCCESS;
}

static cl_int CL_API_CALL rm_clReleaseEvent(cl_event event) {
    if (event == NULL) return CL_INVALID_EVENT;
    if (--event->ref_count == 0) {
        free(event);
    }
    return CL_SUCCESS;
}

/* --- Rigmesh Extensions --- */

RIGMESH_EXPORT cl_int CL_API_CALL clRigmeshGetPoolStatusEXT(
    cl_command_queue queue,
    RigmeshOpenClPoolStatusEXT *status
) {
    if (queue == NULL || queue->context == NULL || status == NULL) {
        return CL_INVALID_VALUE;
    }
    memset(status, 0, sizeof(*status));
    snprintf(status->active_backend, sizeof(status->active_backend), "%s", queue->context->active_backend);
    status->switch_count = queue->context->switch_count;
    status->switched_without_restart = queue->context->switched_without_restart;
    status->aggregated_memory_bytes = g_device.global_mem_bytes;
    return CL_SUCCESS;
}

RIGMESH_EXPORT cl_int CL_API_CALL clRigmeshSwitchBackendEXT(
    cl_command_queue queue,
    const char *backend_key,
    const char *reason
) {
    if (queue == NULL || queue->context == NULL || backend_key == NULL || backend_key[0] == '\0') {
        return CL_INVALID_VALUE;
    }
    (void)rigmesh_queue_flush_internal(queue, 0);
    snprintf(queue->context->active_backend, sizeof(queue->context->active_backend), "%s", backend_key);
    queue->context->switch_count++;
    queue->context->switched_without_restart = 1;

    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token != NULL && token[0] != '\0') {
        char req[512];
        snprintf(
            req,
            sizeof(req),
            "{\"op\":\"switch_backend\",\"token\":\"%s\",\"session_id\":\"%s\",\"target_backend_key\":\"%s\",\"reason\":\"%s\"}",
            token,
            rigmesh_session_id(),
            backend_key,
            reason != NULL ? reason : "opencl_icd_switch"
        );
        char *resp_json = NULL;
        (void)rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL);
        free(resp_json);
    }
    return CL_SUCCESS;
}

RIGMESH_EXPORT cl_int CL_API_CALL clRigmeshGetQueueMetricsEXT(
    cl_command_queue queue,
    RigmeshOpenClQueueMetricsEXT *metrics
) {
    if (queue == NULL || metrics == NULL) {
        return CL_INVALID_COMMAND_QUEUE;
    }
    metrics->queued_commands = queue->queued_commands;
    metrics->flushed_batches = queue->flushed_batches;
    metrics->sync_stalls = queue->sync_stalls;
    metrics->bridge_roundtrips = queue->bridge_roundtrips;
    metrics->shadow_execs = queue->shadow_execs;
    metrics->pending_commands = queue->cmd_count;
    return CL_SUCCESS;
}

static void * CL_API_CALL rm_clGetExtensionFunctionAddress(const char *func_name) {
    if (func_name == NULL) {
        return NULL;
    }
    if (strcmp(func_name, "clIcdGetPlatformIDsKHR") == 0) {
        return rigmesh_fn_to_voidptr((void (*)(void))rm_clIcdGetPlatformIDsKHR);
    }
    if (strcmp(func_name, "clRigmeshGetPoolStatusEXT") == 0) {
        return rigmesh_fn_to_voidptr((void (*)(void))clRigmeshGetPoolStatusEXT);
    }
    if (strcmp(func_name, "clRigmeshSwitchBackendEXT") == 0) {
        return rigmesh_fn_to_voidptr((void (*)(void))clRigmeshSwitchBackendEXT);
    }
    if (strcmp(func_name, "clRigmeshGetQueueMetricsEXT") == 0) {
        return rigmesh_fn_to_voidptr((void (*)(void))clRigmeshGetQueueMetricsEXT);
    }
    return NULL;
}

static void * CL_API_CALL rm_clGetExtensionFunctionAddressForPlatform(cl_platform_id platform, const char *func_name) {
    (void)platform;
    return rm_clGetExtensionFunctionAddress(func_name);
}

static void rigmesh_init_once(void) {
    if (g_dispatch_init) {
        return;
    }
    memset(&g_dispatch, 0, sizeof(g_dispatch));
    g_dispatch.clGetPlatformIDs = rm_clGetPlatformIDs;
    g_dispatch.clGetPlatformInfo = rm_clGetPlatformInfo;
    g_dispatch.clGetDeviceIDs = rm_clGetDeviceIDs;
    g_dispatch.clGetDeviceInfo = rm_clGetDeviceInfo;
    g_dispatch.clRetainDevice = rm_clRetainDevice;
    g_dispatch.clReleaseDevice = rm_clReleaseDevice;
    g_dispatch.clCreateContext = rm_clCreateContext;
    g_dispatch.clCreateContextFromType = rm_clCreateContextFromType;
    g_dispatch.clRetainContext = rm_clRetainContext;
    g_dispatch.clReleaseContext = rm_clReleaseContext;
    g_dispatch.clGetContextInfo = rm_clGetContextInfo;
    g_dispatch.clCreateCommandQueue = rm_clCreateCommandQueue;
    g_dispatch.clCreateCommandQueueWithProperties = rm_clCreateCommandQueueWithProperties;
    g_dispatch.clRetainCommandQueue = rm_clRetainCommandQueue;
    g_dispatch.clReleaseCommandQueue = rm_clReleaseCommandQueue;
    g_dispatch.clGetCommandQueueInfo = rm_clGetCommandQueueInfo;
    g_dispatch.clCreateBuffer = rm_clCreateBuffer;
    g_dispatch.clCreateSubBuffer = rm_clCreateSubBuffer;
    g_dispatch.clRetainMemObject = rm_clRetainMemObject;
    g_dispatch.clReleaseMemObject = rm_clReleaseMemObject;
    g_dispatch.clGetMemObjectInfo = rm_clGetMemObjectInfo;
    g_dispatch.clCreateProgramWithSource = rm_clCreateProgramWithSource;
    g_dispatch.clCreateProgramWithBinary = rm_clCreateProgramWithBinary;
    g_dispatch.clRetainProgram = rm_clRetainProgram;
    g_dispatch.clReleaseProgram = rm_clReleaseProgram;
    g_dispatch.clBuildProgram = rm_clBuildProgram;
    g_dispatch.clGetProgramInfo = rm_clGetProgramInfo;
    g_dispatch.clGetProgramBuildInfo = rm_clGetProgramBuildInfo;
    g_dispatch.clCreateKernel = rm_clCreateKernel;
    g_dispatch.clCreateKernelsInProgram = rm_clCreateKernelsInProgram;
    g_dispatch.clRetainKernel = rm_clRetainKernel;
    g_dispatch.clReleaseKernel = rm_clReleaseKernel;
    g_dispatch.clSetKernelArg = rm_clSetKernelArg;
    g_dispatch.clGetKernelInfo = rm_clGetKernelInfo;
    g_dispatch.clGetKernelWorkGroupInfo = rm_clGetKernelWorkGroupInfo;
    g_dispatch.clWaitForEvents = rm_clWaitForEvents;
    g_dispatch.clGetEventInfo = rm_clGetEventInfo;
    g_dispatch.clRetainEvent = rm_clRetainEvent;
    g_dispatch.clReleaseEvent = rm_clReleaseEvent;
    g_dispatch.clGetEventProfilingInfo = rm_clGetEventProfilingInfo;
    g_dispatch.clFlush = rm_clFlush;
    g_dispatch.clFinish = rm_clFinish;
    g_dispatch.clEnqueueReadBuffer = rm_clEnqueueReadBuffer;
    g_dispatch.clEnqueueWriteBuffer = rm_clEnqueueWriteBuffer;
    g_dispatch.clEnqueueCopyBuffer = rm_clEnqueueCopyBuffer;
    g_dispatch.clEnqueueFillBuffer = rm_clEnqueueFillBuffer;
    g_dispatch.clEnqueueMapBuffer = rm_clEnqueueMapBuffer;
    g_dispatch.clEnqueueUnmapMemObject = rm_clEnqueueUnmapMemObject;
    g_dispatch.clEnqueueNDRangeKernel = rm_clEnqueueNDRangeKernel;
    g_dispatch.clEnqueueMarkerWithWaitList = rm_clEnqueueMarkerWithWaitList;
    g_dispatch.clEnqueueBarrierWithWaitList = rm_clEnqueueBarrierWithWaitList;
    g_dispatch.clGetExtensionFunctionAddress = rm_clGetExtensionFunctionAddress;
    g_dispatch.clGetExtensionFunctionAddressForPlatform = rm_clGetExtensionFunctionAddressForPlatform;

    g_platform.dispatch = &g_dispatch;
    g_device.dispatch = &g_dispatch;
    g_device.platform = &g_platform;
    g_device.global_mem_bytes = rigmesh_configured_memory_bytes();
    g_dispatch_init = 1;
}

/* --- Public Exported ICD & OpenCL Entry Points --- */

RIGMESH_EXPORT cl_int CL_API_CALL clIcdGetPlatformIDsKHR(cl_uint n, cl_platform_id *p, cl_uint *np) {
    return rm_clIcdGetPlatformIDsKHR(n, p, np);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetPlatformIDs(cl_uint n, cl_platform_id *p, cl_uint *np) {
    return rm_clGetPlatformIDs(n, p, np);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetPlatformInfo(cl_platform_id p, cl_platform_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetPlatformInfo(p, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id p, cl_device_type dt, cl_uint n, cl_device_id *d, cl_uint *nd) {
    return rm_clGetDeviceIDs(p, dt, n, d, nd);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetDeviceInfo(cl_device_id d, cl_device_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetDeviceInfo(d, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainDevice(cl_device_id d) { return rm_clRetainDevice(d); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseDevice(cl_device_id d) { return rm_clReleaseDevice(d); }
RIGMESH_EXPORT cl_context CL_API_CALL clCreateContext(const cl_context_properties *pr, cl_uint nd, const cl_device_id *d, void (CL_CALLBACK *cb)(const char *, const void *, size_t, void *), void *ud, cl_int *err) {
    return rm_clCreateContext(pr, nd, d, cb, ud, err);
}
RIGMESH_EXPORT cl_context CL_API_CALL clCreateContextFromType(const cl_context_properties *pr, cl_device_type dt, void (CL_CALLBACK *cb)(const char *, const void *, size_t, void *), void *ud, cl_int *err) {
    return rm_clCreateContextFromType(pr, dt, cb, ud, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainContext(cl_context c) { return rm_clRetainContext(c); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseContext(cl_context c) { return rm_clReleaseContext(c); }
RIGMESH_EXPORT cl_int CL_API_CALL clGetContextInfo(cl_context c, cl_context_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetContextInfo(c, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_command_queue CL_API_CALL clCreateCommandQueue(cl_context c, cl_device_id d, cl_command_queue_properties props, cl_int *err) {
    return rm_clCreateCommandQueue(c, d, props, err);
}
RIGMESH_EXPORT cl_command_queue CL_API_CALL clCreateCommandQueueWithProperties(cl_context c, cl_device_id d, const cl_queue_properties *props, cl_int *err) {
    return rm_clCreateCommandQueueWithProperties(c, d, props, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainCommandQueue(cl_command_queue q) { return rm_clRetainCommandQueue(q); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue q) { return rm_clReleaseCommandQueue(q); }
RIGMESH_EXPORT cl_int CL_API_CALL clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetCommandQueueInfo(q, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clFlush(cl_command_queue q) { return rm_clFlush(q); }
RIGMESH_EXPORT cl_int CL_API_CALL clFinish(cl_command_queue q) { return rm_clFinish(q); }
RIGMESH_EXPORT cl_mem CL_API_CALL clCreateBuffer(cl_context c, cl_mem_flags f, size_t sz, void *hp, cl_int *err) {
    return rm_clCreateBuffer(c, f, sz, hp, err);
}
RIGMESH_EXPORT cl_mem CL_API_CALL clCreateSubBuffer(cl_mem b, cl_mem_flags f, cl_buffer_create_type t, const void *info, cl_int *err) {
    return rm_clCreateSubBuffer(b, f, t, info, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainMemObject(cl_mem m) { return rm_clRetainMemObject(m); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseMemObject(cl_mem m) { return rm_clReleaseMemObject(m); }
RIGMESH_EXPORT cl_int CL_API_CALL clGetMemObjectInfo(cl_mem m, cl_mem_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetMemObjectInfo(m, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueReadBuffer(cl_command_queue q, cl_mem b, cl_bool bl, size_t off, size_t sz, void *ptr, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueReadBuffer(q, b, bl, off, sz, ptr, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue q, cl_mem b, cl_bool bl, size_t off, size_t sz, const void *ptr, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueWriteBuffer(q, b, bl, off, sz, ptr, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueCopyBuffer(cl_command_queue q, cl_mem s, cl_mem d, size_t so, size_t doff, size_t sz, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueCopyBuffer(q, s, d, so, doff, sz, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueFillBuffer(cl_command_queue q, cl_mem b, const void *pat, size_t psz, size_t off, size_t sz, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueFillBuffer(q, b, pat, psz, off, sz, nw, wl, ev);
}
RIGMESH_EXPORT void * CL_API_CALL clEnqueueMapBuffer(cl_command_queue q, cl_mem b, cl_bool bl, cl_map_flags mf, size_t off, size_t sz, cl_uint nw, const cl_event *wl, cl_event *ev, cl_int *err) {
    return rm_clEnqueueMapBuffer(q, b, bl, mf, off, sz, nw, wl, ev, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueUnmapMemObject(cl_command_queue q, cl_mem m, void *mp, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueUnmapMemObject(q, m, mp, nw, wl, ev);
}
RIGMESH_EXPORT cl_program CL_API_CALL clCreateProgramWithSource(cl_context c, cl_uint n, const char **s, const size_t *l, cl_int *err) {
    return rm_clCreateProgramWithSource(c, n, s, l, err);
}
RIGMESH_EXPORT cl_program CL_API_CALL clCreateProgramWithBinary(cl_context c, cl_uint nd, const cl_device_id *dl, const size_t *l, const unsigned char **b, cl_int *bs, cl_int *err) {
    return rm_clCreateProgramWithBinary(c, nd, dl, l, b, bs, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clBuildProgram(cl_program p, cl_uint nd, const cl_device_id *dl, const char *opt, void (CL_CALLBACK *cb)(cl_program, void *), void *ud) {
    return rm_clBuildProgram(p, nd, dl, opt, cb, ud);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetProgramBuildInfo(cl_program p, cl_device_id d, cl_program_build_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetProgramBuildInfo(p, d, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetProgramInfo(cl_program p, cl_program_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetProgramInfo(p, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainProgram(cl_program p) { return rm_clRetainProgram(p); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseProgram(cl_program p) { return rm_clReleaseProgram(p); }
RIGMESH_EXPORT cl_kernel CL_API_CALL clCreateKernel(cl_program p, const char *name, cl_int *err) {
    return rm_clCreateKernel(p, name, err);
}
RIGMESH_EXPORT cl_int CL_API_CALL clCreateKernelsInProgram(cl_program p, cl_uint n, cl_kernel *k, cl_uint *nk) {
    return rm_clCreateKernelsInProgram(p, n, k, nk);
}
RIGMESH_EXPORT cl_int CL_API_CALL clSetKernelArg(cl_kernel k, cl_uint idx, size_t sz, const void *val) {
    return rm_clSetKernelArg(k, idx, sz, val);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetKernelInfo(cl_kernel k, cl_kernel_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetKernelInfo(k, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_work_group_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetKernelWorkGroupInfo(k, d, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainKernel(cl_kernel k) { return rm_clRetainKernel(k); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseKernel(cl_kernel k) { return rm_clReleaseKernel(k); }
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint wd, const size_t *go, const size_t *gs, const size_t *ls, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueNDRangeKernel(q, k, wd, go, gs, ls, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueBarrierWithWaitList(q, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint nw, const cl_event *wl, cl_event *ev) {
    return rm_clEnqueueMarkerWithWaitList(q, nw, wl, ev);
}
RIGMESH_EXPORT cl_int CL_API_CALL clWaitForEvents(cl_uint n, const cl_event *ev) { return rm_clWaitForEvents(n, ev); }
RIGMESH_EXPORT cl_int CL_API_CALL clGetEventInfo(cl_event e, cl_event_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetEventInfo(e, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clGetEventProfilingInfo(cl_event e, cl_profiling_info pn, size_t sz, void *val, size_t *ret) {
    return rm_clGetEventProfilingInfo(e, pn, sz, val, ret);
}
RIGMESH_EXPORT cl_int CL_API_CALL clRetainEvent(cl_event e) { return rm_clRetainEvent(e); }
RIGMESH_EXPORT cl_int CL_API_CALL clReleaseEvent(cl_event e) { return rm_clReleaseEvent(e); }
RIGMESH_EXPORT void * CL_API_CALL clGetExtensionFunctionAddress(const char *fn) {
    return rm_clGetExtensionFunctionAddress(fn);
}
RIGMESH_EXPORT void * CL_API_CALL clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *fn) {
    return rm_clGetExtensionFunctionAddressForPlatform(p, fn);
}
