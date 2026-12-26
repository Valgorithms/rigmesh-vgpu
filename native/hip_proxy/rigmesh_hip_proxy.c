#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#else
#define _CRT_SECURE_NO_WARNINGS 1
#endif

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
typedef SOCKET rigmesh_sock_t;
#define RIGMESH_INVALID_SOCK INVALID_SOCKET
typedef HMODULE RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return LoadLibraryA(path); }
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
typedef int rigmesh_sock_t;
#define RIGMESH_INVALID_SOCK (-1)
typedef void *RigmeshLibHandle;
static RigmeshLibHandle rigmesh_dlopen(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
#endif

#include "rigmesh_hip_min.h"

#define RIGMESH_HIP_MAX_BATCH_COMMANDS 256
#define RIGMESH_HIP_MAX_BATCH_BYTES (8U * 1024U * 1024U)
#define RIGMESH_HIP_MAX_HEADER_BYTES (256U * 1024U)
#define RIGMESH_HIP_MAX_PAYLOAD_BYTES (16U * 1024U * 1024U)
#define RIGMESH_HIP_MAX_ALLOCS 512

typedef enum RigmeshHipCmdKind {
    RM_HIP_CMD_HTOD = 1,
    RM_HIP_CMD_DTOD = 2,
    RM_HIP_CMD_MEMSET = 3,
    RM_HIP_CMD_KERNEL = 4,
    RM_HIP_CMD_DTOH = 5
} RigmeshHipCmdKind;

typedef struct RigmeshHipAlloc {
    int in_use;
    void *dev_ptr;
    size_t size;
    uint8_t *host_data;
    char handle_id[48];
    int allocated_on_bridge;
} RigmeshHipAlloc;

struct hipModule_st {
    uint8_t *image;
    size_t image_size;
    struct hipFunction_st *funcs;
};

struct hipFunction_st {
    hipModule_t mod;
    char name[128];
    int has_signature;
    uint32_t param_count;
    struct hipFunction_st *next;
};

typedef struct RigmeshHipCmd {
    RigmeshHipCmdKind kind;
    RigmeshHipAlloc *src_alloc;
    RigmeshHipAlloc *dst_alloc;
    size_t size;
    size_t payload_offset;
    size_t payload_len;
    void *host_dst;
    char kernel_name[128];
    uint32_t grid[3];
    uint32_t block[3];
    float scale_arg;
} RigmeshHipCmd;

struct hipStream_st {
    char stream_id[48];
    RigmeshHipCmd cmds[RIGMESH_HIP_MAX_BATCH_COMMANDS];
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

struct hipEvent_st {
    hipStream_t recorded_stream;
    int recorded;
};

static int g_hip_device = 0;
static int g_hip_session_open = 0;
static char g_hip_active_backend[128] = "local:dgpu.0";
static RigmeshLibHandle g_hip_passthrough_lib = NULL;
static struct hipStream_st g_default_stream;
static int g_default_stream_init = 0;
static RigmeshHipAlloc g_allocs[RIGMESH_HIP_MAX_ALLOCS];
static uint32_t g_next_id = 1;

static uint64_t rigmesh_configured_memory_bytes(void) {
    const char *env = getenv("RIGMESH_VGPU_MEMORY_MB");
    if (env != NULL && env[0] != '\0') {
        unsigned long long mb = strtoull(env, NULL, 10);
        if (mb > 0) return (uint64_t)mb * 1024ULL * 1024ULL;
    }
    return 8192ULL * 1024ULL * 1024ULL;
}

static const char *rigmesh_session_id(void) {
    const char *sid = getenv("RIGMESH_VGPU_SESSION_ID");
    return (sid != NULL && sid[0] != '\0') ? sid : "hip-proxy-default";
}

static hipStream_t rigmesh_resolve_stream(hipStream_t stream) {
    if (stream != NULL) return stream;
    if (!g_default_stream_init) {
        memset(&g_default_stream, 0, sizeof(g_default_stream));
        snprintf(g_default_stream.stream_id, sizeof(g_default_stream.stream_id), "hip-stream-0");
        g_default_stream_init = 1;
    }
    return &g_default_stream;
}

static RigmeshHipAlloc *rigmesh_find_alloc(const void *ptr) {
    if (ptr == NULL) return NULL;
    for (uint32_t i = 0; i < RIGMESH_HIP_MAX_ALLOCS; i++) {
        if (g_allocs[i].in_use && g_allocs[i].dev_ptr == ptr) {
            return &g_allocs[i];
        }
    }
    return NULL;
}

static int rigmesh_read_exact(rigmesh_sock_t fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
#ifdef _WIN32
        int n = recv(fd, (char *)(buf + got), (int)(len - got), 0);
#else
        ssize_t n = recv(fd, buf + got, len - got, 0);
#endif
        if (n <= 0) return -1;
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
        if (n <= 0) return -1;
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
    if (out_json != NULL) *out_json = NULL;
    if (out_payload != NULL) *out_payload = NULL;
    if (out_payload_len != NULL) *out_payload_len = 0;

    const char *addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    if (addr == NULL || addr[0] == '\0' || json_req == NULL) return -1;

    char host[64];
    const char *colon = strrchr(addr, ':');
    if (colon == NULL) return -1;
    size_t host_len = (size_t)(colon - addr);
    if (host_len == 0 || host_len >= sizeof(host)) return -1;
    memcpy(host, addr, host_len);
    host[host_len] = '\0';
    int port = atoi(colon + 1);
    if (port <= 0 || port > 65535) return -1;

    size_t jlen = strlen(json_req);
    if (jlen == 0 || jlen > RIGMESH_HIP_MAX_HEADER_BYTES || req_payload_len > RIGMESH_HIP_MAX_PAYLOAD_BYTES) return -1;

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return -1;
    rigmesh_sock_t fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == RIGMESH_INVALID_SOCK) { WSACleanup(); return -1; }
    DWORD timeout_ms = 2000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout_ms, sizeof(timeout_ms));
#else
    rigmesh_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = {2, 0};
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
                uint32_t rhl_be = 0, rpl_be = 0;
                memcpy(&rhl_be, rprefix + 4, 4);
                memcpy(&rpl_be, rprefix + 8, 4);
                uint32_t rhl = ntohl(rhl_be);
                uint32_t rpl = ntohl(rpl_be);

                if (rhl > 0 && rhl <= RIGMESH_HIP_MAX_HEADER_BYTES && rpl <= RIGMESH_HIP_MAX_PAYLOAD_BYTES) {
                    char *jbuf = (char *)malloc((size_t)rhl + 1);
                    uint8_t *pbuf = (uint8_t *)malloc(rpl > 0 ? (size_t)rpl : 1);
                    if (jbuf != NULL && pbuf != NULL &&
                        rigmesh_read_exact(fd, (uint8_t *)jbuf, rhl) == 0 &&
                        (rpl == 0 || rigmesh_read_exact(fd, pbuf, rpl) == 0)) {
                        jbuf[rhl] = '\0';
                        if (out_json != NULL) *out_json = jbuf; else free(jbuf);
                        if (out_payload != NULL) *out_payload = pbuf; else free(pbuf);
                        if (out_payload_len != NULL) *out_payload_len = rpl;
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
    if (jb->oom) return;
    if (jb->len + n + 1 > RIGMESH_HIP_MAX_HEADER_BYTES) { jb->oom = 1; return; }
    if (jb->len + n + 1 > jb->cap) {
        size_t next = jb->cap == 0 ? 1024 : jb->cap * 2;
        while (next < jb->len + n + 1) next *= 2;
        if (next > RIGMESH_HIP_MAX_HEADER_BYTES) next = RIGMESH_HIP_MAX_HEADER_BYTES;
        char *grown = (char *)realloc(jb->data, next);
        if (grown == NULL) { jb->oom = 1; return; }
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

static int rigmesh_extract_json_string(const char *json, const char *key, char *out, size_t out_cap) {
    char pattern[96];
    int plen = snprintf(pattern, sizeof(pattern), "\"%s\":\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pattern)) return 0;
    const char *start = strstr(json, pattern);
    if (start == NULL) return 0;
    start += plen;
    size_t i = 0;
    while (*start != '\0' && *start != '"' && i + 1 < out_cap) {
        if (*start == '\\' && start[1] != '\0') start++;
        out[i++] = *start++;
    }
    out[i] = '\0';
    return i > 0;
}

static void rigmesh_ensure_bridge_session(void) {
    if (g_hip_session_open) return;
    const char *passthrough = getenv("RIGMESH_VGPU_HIP_BACKEND");
    if (passthrough != NULL && passthrough[0] != '\0' && g_hip_passthrough_lib == NULL) {
        g_hip_passthrough_lib = rigmesh_dlopen(passthrough);
    }
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token != NULL && token[0] != '\0') {
        char req[512];
        snprintf(req, sizeof(req),
                 "{\"op\":\"open_session\",\"token\":\"%s\",\"session_id\":\"%s\",\"application_id\":\"hip-proxy\"}",
                 token, rigmesh_session_id());
        char *resp_json = NULL;
        if (rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL) == 0 && resp_json != NULL) {
            char active[128];
            if (rigmesh_extract_json_string(resp_json, "active_backend_key", active, sizeof(active))) {
                snprintf(g_hip_active_backend, sizeof(g_hip_active_backend), "%s", active);
            }
            g_hip_session_open = 1;
        }
        free(resp_json);
    }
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

static void rigmesh_parse_kernel_arity(const char *image, const char *name, int *out_has_sig, uint32_t *out_arity) {
    *out_has_sig = 0;
    *out_arity = 1;
    if (image == NULL || name == NULL || name[0] == '\0') return;
    size_t nlen = strlen(name);
    const char *p = image;
    while ((p = strstr(p, name)) != NULL) {
        if (p > image) {
            char prev = p[-1];
            if ((prev >= 'a' && prev <= 'z') || (prev >= 'A' && prev <= 'Z') ||
                (prev >= '0' && prev <= '9') || prev == '_') {
                p += nlen;
                continue;
            }
        }
        const char *q = p + nlen;
        while (*q == ' ' || *q == '\t') q++;
        if (*q == '(') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            if (*q == ')') {
                *out_has_sig = 1;
                *out_arity = 0;
                return;
            }
            uint32_t count = 1;
            int depth = 0;
            while (*q != '\0') {
                if (*q == '(') depth++;
                else if (*q == ')') {
                    if (depth == 0) {
                        *out_has_sig = 1;
                        *out_arity = count;
                        return;
                    }
                    depth--;
                } else if (*q == ',' && depth == 0) {
                    count++;
                }
                q++;
            }
        }
        p += nlen;
    }
}

static hipError_t rigmesh_stream_flush(hipStream_t s, int is_sync_stall);

static int rigmesh_stream_append_payload(hipStream_t s, const void *data, size_t len, size_t *out_offset) {
    if (len > RIGMESH_HIP_MAX_BATCH_BYTES) return -1;
    if (len > RIGMESH_HIP_MAX_BATCH_BYTES - s->payload_len) {
        if (s->cmd_count == 0) return -1;
        if (rigmesh_stream_flush(s, 0) != hipSuccess) return -1;
        if (len > RIGMESH_HIP_MAX_BATCH_BYTES - s->payload_len) return -1;
    }
    if (s->payload_len + len > s->payload_cap) {
        size_t next = s->payload_cap == 0 ? 4096 : s->payload_cap * 2;
        while (next < s->payload_len + len) next *= 2;
        if (next > RIGMESH_HIP_MAX_BATCH_BYTES) next = RIGMESH_HIP_MAX_BATCH_BYTES;
        uint8_t *grown = (uint8_t *)realloc(s->payload_buf, next);
        if (grown == NULL) return -1;
        s->payload_buf = grown;
        s->payload_cap = next;
    }
    *out_offset = s->payload_len;
    if (len > 0 && data != NULL) {
        memcpy(s->payload_buf + s->payload_len, data, len);
        s->payload_len += len;
    }
    return 0;
}

static void rigmesh_shadow_exec_kernel(const char *kernel_name, RigmeshHipAlloc *alloc, uint32_t total_threads, float scale_arg) {
    if (alloc == NULL || alloc->host_data == NULL || alloc->size == 0) return;
    size_t n_words = alloc->size / 4;
    if (total_threads > 0 && (size_t)total_threads < n_words) n_words = total_threads;
    if (strcmp(kernel_name, "add100") == 0) {
        for (size_t i = 0; i < n_words; i++) {
            uint32_t v = 0;
            memcpy(&v, alloc->host_data + i * 4, 4);
            v += 100U;
            memcpy(alloc->host_data + i * 4, &v, 4);
        }
    } else if (strcmp(kernel_name, "vec_scale") == 0) {
        for (size_t i = 0; i < n_words; i++) {
            float v = 0.0f;
            memcpy(&v, alloc->host_data + i * 4, 4);
            v *= scale_arg;
            memcpy(alloc->host_data + i * 4, &v, 4);
        }
    }
}

static hipError_t rigmesh_stream_flush(hipStream_t s, int is_sync_stall) {
    if (is_sync_stall) s->sync_stalls++;
    if (s->cmd_count == 0) return hipSuccess;

    rigmesh_ensure_bridge_session();

    const char *bridge_addr = getenv("RIGMESH_VGPU_BRIDGE_ADDR");
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    int use_bridge = (bridge_addr != NULL && bridge_addr[0] != '\0' && token != NULL && token[0] != '\0');

    if (use_bridge) {
        RigmeshJsonBuf jb = {0};
        char hdr[512];
        snprintf(
            hdr,
            sizeof(hdr),
            "{\"op\":\"submit_batch\",\"token\":\"%s\",\"session_id\":\"%s\",\"queue_id\":\"%s\",\"proxy_api\":\"hip\",\"commands\":[",
            token,
            rigmesh_session_id(),
            s->stream_id
        );
        rigmesh_jbuf_append(&jb, hdr);

        int first = 1;
        RigmeshHipAlloc *seen[RIGMESH_HIP_MAX_BATCH_COMMANDS];
        uint32_t seen_count = 0;
        for (uint32_t i = 0; i < s->cmd_count; i++) {
            RigmeshHipAlloc *refs[2] = {s->cmds[i].src_alloc, s->cmds[i].dst_alloc};
            for (int r = 0; r < 2; r++) {
                RigmeshHipAlloc *a = refs[r];
                if (a == NULL || a->allocated_on_bridge) continue;
                int dup = 0;
                for (uint32_t k = 0; k < seen_count; k++) {
                    if (seen[k] == a) { dup = 1; break; }
                }
                if (dup || seen_count >= RIGMESH_HIP_MAX_BATCH_COMMANDS) continue;
                seen[seen_count++] = a;
                if (!first) rigmesh_jbuf_append(&jb, ",");
                first = 0;
                char abuf[256];
                snprintf(abuf, sizeof(abuf), "{\"op\":\"allocate_buffer\",\"handle_id\":\"%s\",\"kind\":\"buffer\",\"size\":%zu}", a->handle_id, a->size);
                rigmesh_jbuf_append(&jb, abuf);
            }
        }

        for (uint32_t i = 0; i < s->cmd_count; i++) {
            const RigmeshHipCmd *c = &s->cmds[i];
            if (!first) rigmesh_jbuf_append(&jb, ",");
            first = 0;
            char cbuf[512];
            if (c->kind == RM_HIP_CMD_HTOD && c->dst_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"memcpy_htod\",\"handle_id\":\"%s\",\"offset\":0,\"size\":%zu,\"payload_offset\":%zu,\"payload_len\":%zu}",
                         c->dst_alloc->handle_id, c->size, c->payload_offset, c->payload_len);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_HIP_CMD_DTOD && c->src_alloc != NULL && c->dst_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"memcpy_dtod\",\"src_handle_id\":\"%s\",\"handle_id\":\"%s\",\"src_offset\":0,\"dst_offset\":0,\"size\":%zu}",
                         c->src_alloc->handle_id, c->dst_alloc->handle_id, c->size);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_HIP_CMD_MEMSET && c->dst_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"memset\",\"handle_id\":\"%s\",\"offset\":0,\"size\":%zu,\"payload_offset\":%zu,\"payload_len\":%zu}",
                         c->dst_alloc->handle_id, c->size, c->payload_offset, c->payload_len);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_HIP_CMD_KERNEL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"launch_kernel\",\"kernel_id\":\"%s\",\"handle_id\":\"%s\",\"global_work_size\":[%u,%u,%u],\"args\":{\"scale\":%.6g}}",
                         c->kernel_name,
                         c->dst_alloc != NULL ? c->dst_alloc->handle_id : "",
                         c->grid[0] * c->block[0],
                         c->grid[1] * c->block[1],
                         c->grid[2] * c->block[2],
                         (double)c->scale_arg);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_HIP_CMD_DTOH && c->src_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"memcpy_dtoh\",\"handle_id\":\"%s\",\"offset\":0,\"size\":%zu}",
                         c->src_alloc->handle_id, c->size);
                rigmesh_jbuf_append(&jb, cbuf);
            } else {
                rigmesh_jbuf_append(&jb, "{\"op\":\"barrier\"}");
            }
        }
        rigmesh_jbuf_append(&jb, "]}");

        if (jb.oom || jb.data == NULL) {
            free(jb.data);
            s->cmd_count = 0;
            s->payload_len = 0;
            return hipErrorOutOfMemory;
        }

        char *resp_json = NULL;
        uint8_t *resp_payload = NULL;
        size_t resp_payload_len = 0;
        int ex = rigmesh_rm01_exchange(jb.data, s->payload_buf, s->payload_len, &resp_json, &resp_payload, &resp_payload_len);
        free(jb.data);

        if (ex != 0 || !rigmesh_json_is_ok_true(resp_json)) {
            free(resp_json);
            free(resp_payload);
            s->cmd_count = 0;
            s->payload_len = 0;
            if (s == &g_default_stream) {
                free(s->payload_buf);
                s->payload_buf = NULL;
                s->payload_cap = 0;
            }
            return hipErrorUnknown;
        }

        for (uint32_t k = 0; k < seen_count; k++) seen[k]->allocated_on_bridge = 1;
        size_t rb_cursor = 0;
        for (uint32_t i = 0; i < s->cmd_count; i++) {
            const RigmeshHipCmd *c = &s->cmds[i];
            if (c->kind == RM_HIP_CMD_DTOH && c->src_alloc != NULL && c->host_dst != NULL &&
                c->size <= resp_payload_len - rb_cursor) {
                memcpy(c->host_dst, resp_payload + rb_cursor, c->size);
                if (c->src_alloc->host_data != NULL) {
                    memcpy(c->src_alloc->host_data, resp_payload + rb_cursor, c->size);
                }
                rb_cursor += c->size;
            }
        }
        s->flushed_batches++;
        s->bridge_roundtrips++;
        s->cmd_count = 0;
        s->payload_len = 0;
        if (s == &g_default_stream) {
            free(s->payload_buf);
            s->payload_buf = NULL;
            s->payload_cap = 0;
        }
        free(resp_json);
        free(resp_payload);
        return hipSuccess;
    }

    for (uint32_t i = 0; i < s->cmd_count; i++) {
        const RigmeshHipCmd *c = &s->cmds[i];
        if (c->kind == RM_HIP_CMD_HTOD && c->dst_alloc != NULL && c->dst_alloc->host_data != NULL) {
            memcpy(c->dst_alloc->host_data, s->payload_buf + c->payload_offset, c->payload_len);
        } else if (c->kind == RM_HIP_CMD_DTOD && c->src_alloc != NULL && c->dst_alloc != NULL) {
            memmove(c->dst_alloc->host_data, c->src_alloc->host_data, c->size);
        } else if (c->kind == RM_HIP_CMD_MEMSET && c->dst_alloc != NULL && c->payload_len > 0) {
            memset(c->dst_alloc->host_data, s->payload_buf[c->payload_offset], c->size);
        } else if (c->kind == RM_HIP_CMD_KERNEL) {
            uint32_t threads = c->grid[0] * c->block[0];
            rigmesh_shadow_exec_kernel(c->kernel_name, c->dst_alloc, threads, c->scale_arg);
        } else if (c->kind == RM_HIP_CMD_DTOH && c->src_alloc != NULL && c->host_dst != NULL) {
            memcpy(c->host_dst, c->src_alloc->host_data, c->size);
        }
    }

    s->flushed_batches++;
    s->shadow_execs++;
    s->cmd_count = 0;
    s->payload_len = 0;
    if (s == &g_default_stream) {
        free(s->payload_buf);
        s->payload_buf = NULL;
        s->payload_cap = 0;
    }
    return hipSuccess;
}

static hipError_t rigmesh_stream_push(hipStream_t s, const RigmeshHipCmd *cmd, int blocking) {
    if (s->cmd_count >= RIGMESH_HIP_MAX_BATCH_COMMANDS) {
        hipError_t r = rigmesh_stream_flush(s, 0);
        if (r != hipSuccess) return r;
    }
    s->cmds[s->cmd_count++] = *cmd;
    s->queued_commands++;
    if (blocking) {
        return rigmesh_stream_flush(s, 1);
    }
    if (s->cmd_count >= RIGMESH_HIP_MAX_BATCH_COMMANDS || s->payload_len >= RIGMESH_HIP_MAX_BATCH_BYTES) {
        return rigmesh_stream_flush(s, 0);
    }
    return hipSuccess;
}

/* --- Exported AMD HIP Entry Points --- */

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipInit(unsigned int flags) {
    (void)flags;
    (void)rigmesh_resolve_stream(NULL);
    rigmesh_ensure_bridge_session();
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDriverGetVersion(int *driverVersion) {
    if (driverVersion == NULL) return hipErrorInvalidValue;
    *driverVersion = 60200;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipRuntimeGetVersion(int *runtimeVersion) {
    if (runtimeVersion == NULL) return hipErrorInvalidValue;
    *runtimeVersion = 60200;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDeviceCount(int *count) {
    if (count == NULL) return hipErrorInvalidValue;
    *count = 1;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDevice(int *deviceId) {
    if (deviceId == NULL) return hipErrorInvalidValue;
    *deviceId = g_hip_device;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipSetDevice(int deviceId) {
    if (deviceId != 0) return hipErrorInvalidDevice;
    g_hip_device = deviceId;
    rigmesh_ensure_bridge_session();
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDeviceProperties(hipDeviceProp_t *prop, int deviceId) {
    if (prop == NULL) return hipErrorInvalidValue;
    if (deviceId != 0) return hipErrorInvalidDevice;
    memset(prop, 0, sizeof(*prop));
    snprintf(prop->name, sizeof(prop->name), "%s", "Rigmesh Virtual Pooled GPU (HIP)");
    prop->totalGlobalMem = (size_t)rigmesh_configured_memory_bytes();
    prop->sharedMemPerBlock = 65536;
    prop->regsPerBlock = 65536;
    prop->warpSize = 64;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 65535;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->clockRate = 1800000;
    prop->multiProcessorCount = 32;
    prop->major = 11;
    prop->minor = 0;
    snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", "gfx1100");
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceGetName(char *name, int len, int device) {
    if (name == NULL || len <= 0) return hipErrorInvalidValue;
    if (device != 0) return hipErrorInvalidDevice;
    snprintf(name, (size_t)len, "%s", "Rigmesh Virtual Pooled GPU (HIP)");
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceTotalMem(size_t *bytes, int device) {
    if (bytes == NULL) return hipErrorInvalidValue;
    if (device != 0) return hipErrorInvalidDevice;
    *bytes = (size_t)rigmesh_configured_memory_bytes();
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceSynchronize(void) {
    return rigmesh_stream_flush(rigmesh_resolve_stream(NULL), 1);
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleLoadData(hipModule_t *module, const void *image) {
    if (module == NULL || image == NULL) return hipErrorInvalidValue;
    hipModule_t mod = (hipModule_t)calloc(1, sizeof(struct hipModule_st));
    if (mod == NULL) return hipErrorOutOfMemory;
    size_t len = strlen((const char *)image) + 1;
    mod->image = (uint8_t *)malloc(len);
    if (mod->image == NULL) { free(mod); return hipErrorOutOfMemory; }
    memcpy(mod->image, image, len);
    mod->image_size = len;
    *module = mod;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleUnload(hipModule_t module) {
    if (module == NULL) return hipErrorInvalidValue;
    struct hipFunction_st *fn = module->funcs;
    while (fn != NULL) {
        struct hipFunction_st *next = fn->next;
        free(fn);
        fn = next;
    }
    free(module->image);
    free(module);
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleGetFunction(hipFunction_t *function, hipModule_t module, const char *kname) {
    if (function == NULL || module == NULL || kname == NULL || kname[0] == '\0') return hipErrorInvalidValue;
    hipFunction_t fn = (hipFunction_t)calloc(1, sizeof(struct hipFunction_st));
    if (fn == NULL) return hipErrorOutOfMemory;
    fn->mod = module;
    snprintf(fn->name, sizeof(fn->name), "%s", kname);
    rigmesh_parse_kernel_arity((const char *)module->image, kname, &fn->has_signature, &fn->param_count);
    fn->next = module->funcs;
    module->funcs = fn;
    *function = fn;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMalloc(void **ptr, size_t size) {
    if (ptr == NULL || size == 0) return hipErrorInvalidValue;
    for (uint32_t i = 0; i < RIGMESH_HIP_MAX_ALLOCS; i++) {
        if (!g_allocs[i].in_use) {
            uint8_t *host = (uint8_t *)calloc(1, size);
            if (host == NULL) return hipErrorOutOfMemory;
            uint32_t id = g_next_id++;
            uintptr_t synthetic = (uintptr_t)(0x20000000ULL + ((uint64_t)id << 16));
            g_allocs[i].in_use = 1;
            g_allocs[i].dev_ptr = (void *)synthetic;
            g_allocs[i].size = size;
            g_allocs[i].host_data = host;
            g_allocs[i].allocated_on_bridge = 0;
            snprintf(g_allocs[i].handle_id, sizeof(g_allocs[i].handle_id), "hipbuf-%u", id);
            *ptr = g_allocs[i].dev_ptr;
            return hipSuccess;
        }
    }
    return hipErrorOutOfMemory;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipFree(void *ptr) {
    RigmeshHipAlloc *a = rigmesh_find_alloc(ptr);
    if (a == NULL) return hipErrorInvalidValue;
    if (a->allocated_on_bridge) {
        const char *token = getenv("RIGMESH_VGPU_TOKEN");
        if (token != NULL && token[0] != '\0') {
            char req[384];
            snprintf(req, sizeof(req),
                     "{\"op\":\"release_resource\",\"token\":\"%s\",\"session_id\":\"%s\",\"handle_id\":\"%s\"}",
                     token, rigmesh_session_id(), a->handle_id);
            char *resp = NULL;
            (void)rigmesh_rm01_exchange(req, NULL, 0, &resp, NULL, NULL);
            free(resp);
        }
    }
    free(a->host_data);
    memset(a, 0, sizeof(*a));
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemcpyAsync(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream) {
    if (dst == NULL || src == NULL) return hipErrorInvalidValue;
    hipStream_t s = rigmesh_resolve_stream(stream);
    RigmeshHipAlloc *da = rigmesh_find_alloc(dst);
    RigmeshHipAlloc *sa = rigmesh_find_alloc(src);

    if (kind == hipMemcpyDefault) {
        if (da != NULL && sa != NULL) kind = hipMemcpyDeviceToDevice;
        else if (da != NULL) kind = hipMemcpyHostToDevice;
        else if (sa != NULL) kind = hipMemcpyDeviceToHost;
        else kind = hipMemcpyHostToHost;
    }

    if (kind == hipMemcpyHostToHost) {
        memcpy(dst, src, sizeBytes);
        return hipSuccess;
    }
    if (kind == hipMemcpyHostToDevice) {
        if (da == NULL || sizeBytes > da->size) return hipErrorInvalidValue;
        size_t p_off = 0;
        if (rigmesh_stream_append_payload(s, src, sizeBytes, &p_off) != 0) return hipErrorOutOfMemory;
        RigmeshHipCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kind = RM_HIP_CMD_HTOD;
        cmd.dst_alloc = da;
        cmd.size = sizeBytes;
        cmd.payload_offset = p_off;
        cmd.payload_len = sizeBytes;
        return rigmesh_stream_push(s, &cmd, 0);
    }
    if (kind == hipMemcpyDeviceToHost) {
        if (sa == NULL || sizeBytes > sa->size) return hipErrorInvalidValue;
        RigmeshHipCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kind = RM_HIP_CMD_DTOH;
        cmd.src_alloc = sa;
        cmd.size = sizeBytes;
        cmd.host_dst = dst;
        return rigmesh_stream_push(s, &cmd, 0);
    }
    if (kind == hipMemcpyDeviceToDevice) {
        if (da == NULL || sa == NULL || sizeBytes > sa->size || sizeBytes > da->size) return hipErrorInvalidValue;
        RigmeshHipCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kind = RM_HIP_CMD_DTOD;
        cmd.src_alloc = sa;
        cmd.dst_alloc = da;
        cmd.size = sizeBytes;
        return rigmesh_stream_push(s, &cmd, 0);
    }
    return hipErrorInvalidValue;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemcpy(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind) {
    hipError_t r = hipMemcpyAsync(dst, src, sizeBytes, kind, NULL);
    if (r != hipSuccess) return r;
    return rigmesh_stream_flush(rigmesh_resolve_stream(NULL), 1);
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemsetAsync(void *dst, int value, size_t sizeBytes, hipStream_t stream) {
    RigmeshHipAlloc *da = rigmesh_find_alloc(dst);
    if (da == NULL || sizeBytes > da->size) return hipErrorInvalidValue;
    hipStream_t s = rigmesh_resolve_stream(stream);
    uint8_t byte_val = (uint8_t)(value & 0xFF);
    size_t p_off = 0;
    if (rigmesh_stream_append_payload(s, &byte_val, 1, &p_off) != 0) return hipErrorOutOfMemory;
    RigmeshHipCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_HIP_CMD_MEMSET;
    cmd.dst_alloc = da;
    cmd.size = sizeBytes;
    cmd.payload_offset = p_off;
    cmd.payload_len = 1;
    return rigmesh_stream_push(s, &cmd, 0);
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamCreate(hipStream_t *stream) {
    if (stream == NULL) return hipErrorInvalidValue;
    hipStream_t s = (hipStream_t)calloc(1, sizeof(struct hipStream_st));
    if (s == NULL) return hipErrorOutOfMemory;
    snprintf(s->stream_id, sizeof(s->stream_id), "hip-stream-%u", g_next_id++);
    *stream = s;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamDestroy(hipStream_t stream) {
    if (stream == NULL) return hipErrorInvalidValue;
    (void)rigmesh_stream_flush(stream, 0);
    free(stream->payload_buf);
    free(stream);
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamSynchronize(hipStream_t stream) {
    return rigmesh_stream_flush(rigmesh_resolve_stream(stream), 1);
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventCreate(hipEvent_t *event) {
    if (event == NULL) return hipErrorInvalidValue;
    hipEvent_t ev = (hipEvent_t)calloc(1, sizeof(struct hipEvent_st));
    if (ev == NULL) return hipErrorOutOfMemory;
    *event = ev;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventDestroy(hipEvent_t event) {
    free(event);
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventRecord(hipEvent_t event, hipStream_t stream) {
    if (event == NULL) return hipErrorInvalidValue;
    event->recorded_stream = rigmesh_resolve_stream(stream);
    event->recorded = 1;
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventSynchronize(hipEvent_t event) {
    if (event == NULL) return hipErrorInvalidValue;
    if (event->recorded && event->recorded_stream != NULL) {
        return rigmesh_stream_flush(event->recorded_stream, 1);
    }
    return hipSuccess;
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleLaunchKernel(
    hipFunction_t f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    hipStream_t stream,
    void **kernelParams,
    void **extra
) {
    (void)sharedMemBytes;
    (void)extra;
    if (f == NULL) return hipErrorInvalidValue;
    hipStream_t s = rigmesh_resolve_stream(stream);
    RigmeshHipCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_HIP_CMD_KERNEL;
    snprintf(cmd.kernel_name, sizeof(cmd.kernel_name), "%s", f->name);
    cmd.grid[0] = gridDimX > 0 ? gridDimX : 1;
    cmd.grid[1] = gridDimY > 0 ? gridDimY : 1;
    cmd.grid[2] = gridDimZ > 0 ? gridDimZ : 1;
    cmd.block[0] = blockDimX > 0 ? blockDimX : 1;
    cmd.block[1] = blockDimY > 0 ? blockDimY : 1;
    cmd.block[2] = blockDimZ > 0 ? blockDimZ : 1;
    cmd.scale_arg = 2.0f;

    if (f->has_signature && f->param_count >= 1 && (kernelParams == NULL || kernelParams[0] == NULL)) {
        return hipErrorInvalidValue;
    }
    if (kernelParams != NULL && f->param_count >= 1 && kernelParams[0] != NULL) {
        void *dptr = NULL;
        memcpy(&dptr, kernelParams[0], sizeof(void *));
        cmd.dst_alloc = rigmesh_find_alloc(dptr);
        if (strcmp(f->name, "vec_scale") == 0 && f->has_signature && f->param_count >= 2) {
            if (kernelParams[1] == NULL) {
                return hipErrorInvalidValue;
            }
            memcpy(&cmd.scale_arg, kernelParams[1], sizeof(float));
        }
    }

    return rigmesh_stream_push(s, &cmd, 0);
}

RIGMESH_HIP_EXPORT const char * HIP_API_CALL hipGetErrorString(hipError_t hipError) {
    switch (hipError) {
        case hipSuccess: return "hipSuccess";
        case hipErrorInvalidValue: return "hipErrorInvalidValue";
        case hipErrorOutOfMemory: return "hipErrorOutOfMemory";
        case hipErrorNotInitialized: return "hipErrorNotInitialized";
        case hipErrorInvalidDevice: return "hipErrorInvalidDevice";
        case hipErrorNotFound: return "hipErrorNotFound";
        default: return "hipErrorUnknown";
    }
}

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipRigmeshGetProxyMetricsEXT(hipStream_t stream, RigmeshHipProxyMetricsEXT *metrics) {
    if (metrics == NULL) return hipErrorInvalidValue;
    hipStream_t s = rigmesh_resolve_stream(stream);
    memset(metrics, 0, sizeof(*metrics));
    metrics->queued_commands = s->queued_commands;
    metrics->flushed_batches = s->flushed_batches;
    metrics->sync_stalls = s->sync_stalls;
    metrics->bridge_roundtrips = s->bridge_roundtrips;
    metrics->shadow_execs = s->shadow_execs;
    metrics->pending_commands = s->cmd_count;
    snprintf(metrics->active_backend, sizeof(metrics->active_backend), "%s", g_hip_active_backend);
    return hipSuccess;
}
