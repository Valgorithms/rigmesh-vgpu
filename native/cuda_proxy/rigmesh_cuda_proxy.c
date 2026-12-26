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
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) FreeLibrary(h); }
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
static void rigmesh_dlclose(RigmeshLibHandle h) { if (h != NULL) dlclose(h); }
#endif

#include "rigmesh_cuda_min.h"

#define RIGMESH_CU_MAX_BATCH_COMMANDS 256
#define RIGMESH_CU_MAX_BATCH_BYTES (8U * 1024U * 1024U)
#define RIGMESH_CU_MAX_HEADER_BYTES (256U * 1024U)
#define RIGMESH_CU_MAX_PAYLOAD_BYTES (16U * 1024U * 1024U)
#define RIGMESH_CU_MAX_ALLOCS 512

typedef enum RigmeshCuCmdKind {
    RM_CU_CMD_HTOD = 1,
    RM_CU_CMD_DTOD = 2,
    RM_CU_CMD_KERNEL = 3,
    RM_CU_CMD_DTOH = 4
} RigmeshCuCmdKind;

typedef struct RigmeshCuAlloc {
    int in_use;
    CUdeviceptr dptr;
    size_t size;
    uint8_t *host_data;
    char handle_id[48];
    int allocated_on_bridge;
} RigmeshCuAlloc;

struct CUctx_st {
    int initialized;
    CUdevice device;
    char active_backend[128];
    RigmeshLibHandle passthrough_lib;
};

struct CUmod_st {
    uint8_t *image;
    size_t image_size;
    struct CUfunc_st *funcs;
};

struct CUfunc_st {
    CUmodule mod;
    char name[128];
    int has_signature;
    uint32_t param_count;
    struct CUfunc_st *next;
};

typedef struct RigmeshCuCmd {
    RigmeshCuCmdKind kind;
    RigmeshCuAlloc *src_alloc;
    RigmeshCuAlloc *dst_alloc;
    size_t size;
    size_t payload_offset;
    size_t payload_len;
    void *host_dst;
    char kernel_name[128];
    uint32_t grid[3];
    uint32_t block[3];
    float scale_arg;
} RigmeshCuCmd;

struct CUstream_st {
    char stream_id[48];
    RigmeshCuCmd cmds[RIGMESH_CU_MAX_BATCH_COMMANDS];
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

struct CUevent_st {
    CUstream recorded_stream;
    int recorded;
};

static int g_cu_initialized = 0;
static CUcontext g_current_ctx = NULL;
static struct CUstream_st g_default_stream;
static int g_default_stream_init = 0;
static RigmeshCuAlloc g_allocs[RIGMESH_CU_MAX_ALLOCS];
static uint32_t g_next_id = 1;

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
    return (sid != NULL && sid[0] != '\0') ? sid : "cuda-proxy-default";
}

static CUstream rigmesh_resolve_stream(CUstream hStream) {
    if (hStream != NULL) {
        return hStream;
    }
    if (!g_default_stream_init) {
        memset(&g_default_stream, 0, sizeof(g_default_stream));
        snprintf(g_default_stream.stream_id, sizeof(g_default_stream.stream_id), "cuda-stream-0");
        g_default_stream_init = 1;
    }
    return &g_default_stream;
}

static RigmeshCuAlloc *rigmesh_find_alloc(CUdeviceptr dptr) {
    for (uint32_t i = 0; i < RIGMESH_CU_MAX_ALLOCS; i++) {
        if (g_allocs[i].in_use && g_allocs[i].dptr == dptr) {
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
    if (jlen == 0 || jlen > RIGMESH_CU_MAX_HEADER_BYTES || req_payload_len > RIGMESH_CU_MAX_PAYLOAD_BYTES) return -1;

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

                if (rhl > 0 && rhl <= RIGMESH_CU_MAX_HEADER_BYTES && rpl <= RIGMESH_CU_MAX_PAYLOAD_BYTES) {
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
    if (jb->len + n + 1 > RIGMESH_CU_MAX_HEADER_BYTES) { jb->oom = 1; return; }
    if (jb->len + n + 1 > jb->cap) {
        size_t next = jb->cap == 0 ? 1024 : jb->cap * 2;
        while (next < jb->len + n + 1) next *= 2;
        if (next > RIGMESH_CU_MAX_HEADER_BYTES) next = RIGMESH_CU_MAX_HEADER_BYTES;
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

static CUresult rigmesh_stream_flush(CUstream s, int is_sync_stall);

static int rigmesh_stream_append_payload(CUstream s, const void *data, size_t len, size_t *out_offset) {
    if (len > RIGMESH_CU_MAX_BATCH_BYTES) return -1;
    if (len > RIGMESH_CU_MAX_BATCH_BYTES - s->payload_len) {
        if (s->cmd_count == 0) return -1;
        if (rigmesh_stream_flush(s, 0) != CUDA_SUCCESS) return -1;
        if (len > RIGMESH_CU_MAX_BATCH_BYTES - s->payload_len) return -1;
    }
    if (s->payload_len + len > s->payload_cap) {
        size_t next = s->payload_cap == 0 ? 4096 : s->payload_cap * 2;
        while (next < s->payload_len + len) next *= 2;
        if (next > RIGMESH_CU_MAX_BATCH_BYTES) next = RIGMESH_CU_MAX_BATCH_BYTES;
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

static void rigmesh_shadow_exec_kernel(const char *kernel_name, RigmeshCuAlloc *alloc, uint32_t total_threads, float scale_arg) {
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

static CUresult rigmesh_stream_flush(CUstream s, int is_sync_stall) {
    if (is_sync_stall) {
        s->sync_stalls++;
    }
    if (s->cmd_count == 0) {
        return CUDA_SUCCESS;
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
            "{\"op\":\"submit_batch\",\"token\":\"%s\",\"session_id\":\"%s\",\"queue_id\":\"%s\",\"proxy_api\":\"cuda\",\"commands\":[",
            token,
            rigmesh_session_id(),
            s->stream_id
        );
        rigmesh_jbuf_append(&jb, hdr);

        int first = 1;
        RigmeshCuAlloc *seen[RIGMESH_CU_MAX_BATCH_COMMANDS];
        uint32_t seen_count = 0;
        for (uint32_t i = 0; i < s->cmd_count; i++) {
            RigmeshCuAlloc *refs[2] = {s->cmds[i].src_alloc, s->cmds[i].dst_alloc};
            for (int r = 0; r < 2; r++) {
                RigmeshCuAlloc *a = refs[r];
                if (a == NULL || a->allocated_on_bridge) continue;
                int dup = 0;
                for (uint32_t k = 0; k < seen_count; k++) {
                    if (seen[k] == a) { dup = 1; break; }
                }
                if (dup || seen_count >= RIGMESH_CU_MAX_BATCH_COMMANDS) continue;
                seen[seen_count++] = a;
                if (!first) rigmesh_jbuf_append(&jb, ",");
                first = 0;
                char abuf[256];
                snprintf(abuf, sizeof(abuf), "{\"op\":\"allocate_buffer\",\"handle_id\":\"%s\",\"kind\":\"buffer\",\"size\":%zu}", a->handle_id, a->size);
                rigmesh_jbuf_append(&jb, abuf);
            }
        }

        for (uint32_t i = 0; i < s->cmd_count; i++) {
            const RigmeshCuCmd *c = &s->cmds[i];
            if (!first) rigmesh_jbuf_append(&jb, ",");
            first = 0;
            char cbuf[512];
            if (c->kind == RM_CU_CMD_HTOD && c->dst_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"htod\",\"handle_id\":\"%s\",\"offset\":0,\"size\":%zu,\"payload_offset\":%zu,\"payload_len\":%zu}",
                         c->dst_alloc->handle_id, c->size, c->payload_offset, c->payload_len);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CU_CMD_DTOD && c->src_alloc != NULL && c->dst_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"dtod\",\"src_handle_id\":\"%s\",\"handle_id\":\"%s\",\"src_offset\":0,\"dst_offset\":0,\"size\":%zu}",
                         c->src_alloc->handle_id, c->dst_alloc->handle_id, c->size);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CU_CMD_KERNEL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"launch_kernel\",\"kernel_id\":\"%s\",\"handle_id\":\"%s\",\"global_work_size\":[%u,%u,%u],\"args\":{\"scale\":%.6g}}",
                         c->kernel_name,
                         c->dst_alloc != NULL ? c->dst_alloc->handle_id : "",
                         c->grid[0] * c->block[0],
                         c->grid[1] * c->block[1],
                         c->grid[2] * c->block[2],
                         (double)c->scale_arg);
                rigmesh_jbuf_append(&jb, cbuf);
            } else if (c->kind == RM_CU_CMD_DTOH && c->src_alloc != NULL) {
                snprintf(cbuf, sizeof(cbuf), "{\"op\":\"dtoh\",\"handle_id\":\"%s\",\"offset\":0,\"size\":%zu}",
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
            return CUDA_ERROR_OUT_OF_MEMORY;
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
            return CUDA_ERROR_UNKNOWN;
        }

        for (uint32_t k = 0; k < seen_count; k++) seen[k]->allocated_on_bridge = 1;
        size_t rb_cursor = 0;
        for (uint32_t i = 0; i < s->cmd_count; i++) {
            const RigmeshCuCmd *c = &s->cmds[i];
            if (c->kind == RM_CU_CMD_DTOH && c->src_alloc != NULL && c->host_dst != NULL &&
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
        return CUDA_SUCCESS;
    }

    for (uint32_t i = 0; i < s->cmd_count; i++) {
        const RigmeshCuCmd *c = &s->cmds[i];
        if (c->kind == RM_CU_CMD_HTOD && c->dst_alloc != NULL && c->dst_alloc->host_data != NULL) {
            memcpy(c->dst_alloc->host_data, s->payload_buf + c->payload_offset, c->payload_len);
        } else if (c->kind == RM_CU_CMD_DTOD && c->src_alloc != NULL && c->dst_alloc != NULL) {
            memmove(c->dst_alloc->host_data, c->src_alloc->host_data, c->size);
        } else if (c->kind == RM_CU_CMD_KERNEL) {
            uint32_t threads = c->grid[0] * c->block[0];
            rigmesh_shadow_exec_kernel(c->kernel_name, c->dst_alloc, threads, c->scale_arg);
        } else if (c->kind == RM_CU_CMD_DTOH && c->src_alloc != NULL && c->host_dst != NULL) {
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
    return CUDA_SUCCESS;
}

static CUresult rigmesh_stream_push(CUstream s, const RigmeshCuCmd *cmd, int blocking) {
    if (s->cmd_count >= RIGMESH_CU_MAX_BATCH_COMMANDS) {
        CUresult r = rigmesh_stream_flush(s, 0);
        if (r != CUDA_SUCCESS) return r;
    }
    s->cmds[s->cmd_count++] = *cmd;
    s->queued_commands++;
    if (blocking) {
        return rigmesh_stream_flush(s, 1);
    }
    if (s->cmd_count >= RIGMESH_CU_MAX_BATCH_COMMANDS || s->payload_len >= RIGMESH_CU_MAX_BATCH_BYTES) {
        return rigmesh_stream_flush(s, 0);
    }
    return CUDA_SUCCESS;
}

/* --- Exported CUDA Driver API Entry Points --- */

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuInit(unsigned int Flags) {
    (void)Flags;
    g_cu_initialized = 1;
    (void)rigmesh_resolve_stream(NULL);
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDriverGetVersion(int *driverVersion) {
    if (driverVersion == NULL) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 12040;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetCount(int *count) {
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (count == NULL) return CUDA_ERROR_INVALID_VALUE;
    *count = 1;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (device == NULL || ordinal != 0) return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (name == NULL || len <= 0 || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    snprintf(name, (size_t)len, "%s", "Rigmesh Virtual Pooled GPU (CUDA)");
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (bytes == NULL || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    *bytes = (size_t)rigmesh_configured_memory_bytes();
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
    return cuDeviceTotalMem_v2(bytes, dev);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (pi == NULL || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = 32; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 8; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 6; return CUDA_SUCCESS;
        default: *pi = 1; return CUDA_SUCCESS;
    }
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    (void)flags;
    if (!g_cu_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (pctx == NULL || dev != 0) return CUDA_ERROR_INVALID_VALUE;

    CUcontext ctx = (CUcontext)calloc(1, sizeof(struct CUctx_st));
    if (ctx == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    ctx->initialized = 1;
    ctx->device = dev;
    snprintf(ctx->active_backend, sizeof(ctx->active_backend), "%s", "local:dgpu.0");

    const char *passthrough = getenv("RIGMESH_VGPU_CUDA_BACKEND");
    if (passthrough != NULL && passthrough[0] != '\0') {
        ctx->passthrough_lib = rigmesh_dlopen(passthrough);
    }

    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token != NULL && token[0] != '\0') {
        char req[512];
        snprintf(req, sizeof(req),
                 "{\"op\":\"open_session\",\"token\":\"%s\",\"session_id\":\"%s\",\"application_id\":\"cuda-proxy\"}",
                 token, rigmesh_session_id());
        char *resp_json = NULL;
        if (rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL) == 0 && resp_json != NULL) {
            char active[128];
            if (rigmesh_extract_json_string(resp_json, "active_backend_key", active, sizeof(active))) {
                snprintf(ctx->active_backend, sizeof(ctx->active_backend), "%s", active);
            }
        }
        free(resp_json);
    }

    g_current_ctx = ctx;
    *pctx = ctx;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxDestroy_v2(CUcontext ctx) {
    if (ctx == NULL) return CUDA_ERROR_INVALID_CONTEXT;
    const char *token = getenv("RIGMESH_VGPU_TOKEN");
    if (token != NULL && token[0] != '\0') {
        char req[384];
        snprintf(req, sizeof(req), "{\"op\":\"close_session\",\"token\":\"%s\",\"session_id\":\"%s\"}",
                 token, rigmesh_session_id());
        char *resp_json = NULL;
        (void)rigmesh_rm01_exchange(req, NULL, 0, &resp_json, NULL, NULL);
        free(resp_json);
    }
    if (ctx->passthrough_lib != NULL) rigmesh_dlclose(ctx->passthrough_lib);
    if (g_current_ctx == ctx) g_current_ctx = NULL;
    free(ctx);
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx) {
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxGetCurrent(CUcontext *pctx) {
    if (pctx == NULL) return CUDA_ERROR_INVALID_VALUE;
    *pctx = g_current_ctx;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxSynchronize(void) {
    return rigmesh_stream_flush(rigmesh_resolve_stream(NULL), 1);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image) {
    return cuModuleLoadDataEx(module, image, 0, NULL, NULL);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, void *options, void **optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    if (module == NULL || image == NULL) return CUDA_ERROR_INVALID_VALUE;
    CUmodule mod = (CUmodule)calloc(1, sizeof(struct CUmod_st));
    if (mod == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    size_t len = strlen((const char *)image) + 1;
    mod->image = (uint8_t *)malloc(len);
    if (mod->image == NULL) { free(mod); return CUDA_ERROR_OUT_OF_MEMORY; }
    memcpy(mod->image, image, len);
    mod->image_size = len;
    *module = mod;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleUnload(CUmodule hmod) {
    if (hmod == NULL) return CUDA_ERROR_INVALID_VALUE;
    struct CUfunc_st *fn = hmod->funcs;
    while (fn != NULL) {
        struct CUfunc_st *next = fn->next;
        free(fn);
        fn = next;
    }
    free(hmod->image);
    free(hmod);
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    if (hfunc == NULL || hmod == NULL || name == NULL || name[0] == '\0') return CUDA_ERROR_INVALID_VALUE;
    CUfunction fn = (CUfunction)calloc(1, sizeof(struct CUfunc_st));
    if (fn == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    fn->mod = hmod;
    snprintf(fn->name, sizeof(fn->name), "%s", name);
    rigmesh_parse_kernel_arity((const char *)hmod->image, name, &fn->has_signature, &fn->param_count);
    fn->next = hmod->funcs;
    hmod->funcs = fn;
    *hfunc = fn;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (dptr == NULL || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    for (uint32_t i = 0; i < RIGMESH_CU_MAX_ALLOCS; i++) {
        if (!g_allocs[i].in_use) {
            uint8_t *host = (uint8_t *)calloc(1, bytesize);
            if (host == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
            uint32_t id = g_next_id++;
            g_allocs[i].in_use = 1;
            g_allocs[i].dptr = 0x10000000ULL + ((uint64_t)id << 16);
            g_allocs[i].size = bytesize;
            g_allocs[i].host_data = host;
            g_allocs[i].allocated_on_bridge = 0;
            snprintf(g_allocs[i].handle_id, sizeof(g_allocs[i].handle_id), "cubuf-%u", id);
            *dptr = g_allocs[i].dptr;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemFree_v2(CUdeviceptr dptr) {
    RigmeshCuAlloc *a = rigmesh_find_alloc(dptr);
    if (a == NULL) return CUDA_ERROR_INVALID_VALUE;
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
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    RigmeshCuAlloc *dst = rigmesh_find_alloc(dstDevice);
    if (dst == NULL || srcHost == NULL || ByteCount > dst->size) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = rigmesh_resolve_stream(hStream);
    size_t p_off = 0;
    if (rigmesh_stream_append_payload(s, srcHost, ByteCount, &p_off) != 0) return CUDA_ERROR_OUT_OF_MEMORY;
    RigmeshCuCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CU_CMD_HTOD;
    cmd.dst_alloc = dst;
    cmd.size = ByteCount;
    cmd.payload_offset = p_off;
    cmd.payload_len = ByteCount;
    return rigmesh_stream_push(s, &cmd, 0);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    CUresult r = cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, NULL);
    if (r != CUDA_SUCCESS) return r;
    return rigmesh_stream_flush(rigmesh_resolve_stream(NULL), 1);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    RigmeshCuAlloc *src = rigmesh_find_alloc(srcDevice);
    if (src == NULL || dstHost == NULL || ByteCount > src->size) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = rigmesh_resolve_stream(hStream);
    RigmeshCuCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CU_CMD_DTOH;
    cmd.src_alloc = src;
    cmd.size = ByteCount;
    cmd.host_dst = dstHost;
    return rigmesh_stream_push(s, &cmd, 0);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    CUresult r = cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, NULL);
    if (r != CUDA_SUCCESS) return r;
    return rigmesh_stream_flush(rigmesh_resolve_stream(NULL), 1);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    RigmeshCuAlloc *src = rigmesh_find_alloc(srcDevice);
    RigmeshCuAlloc *dst = rigmesh_find_alloc(dstDevice);
    if (src == NULL || dst == NULL || ByteCount > src->size || ByteCount > dst->size) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = rigmesh_resolve_stream(hStream);
    RigmeshCuCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CU_CMD_DTOD;
    cmd.src_alloc = src;
    cmd.dst_alloc = dst;
    cmd.size = ByteCount;
    return rigmesh_stream_push(s, &cmd, 0);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    (void)Flags;
    if (phStream == NULL) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = (CUstream)calloc(1, sizeof(struct CUstream_st));
    if (s == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    snprintf(s->stream_id, sizeof(s->stream_id), "cuda-stream-%u", g_next_id++);
    *phStream = s;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamDestroy_v2(CUstream hStream) {
    if (hStream == NULL) return CUDA_ERROR_INVALID_VALUE;
    (void)rigmesh_stream_flush(hStream, 0);
    free(hStream->payload_buf);
    free(hStream);
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
    return rigmesh_stream_flush(rigmesh_resolve_stream(hStream), 1);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    (void)Flags;
    if (phEvent == NULL) return CUDA_ERROR_INVALID_VALUE;
    CUevent ev = (CUevent)calloc(1, sizeof(struct CUevent_st));
    if (ev == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    *phEvent = ev;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventDestroy_v2(CUevent hEvent) {
    free(hEvent);
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
    if (hEvent == NULL) return CUDA_ERROR_INVALID_VALUE;
    hEvent->recorded_stream = rigmesh_resolve_stream(hStream);
    hEvent->recorded = 1;
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventSynchronize(CUevent hEvent) {
    if (hEvent == NULL) return CUDA_ERROR_INVALID_VALUE;
    if (hEvent->recorded && hEvent->recorded_stream != NULL) {
        return rigmesh_stream_flush(hEvent->recorded_stream, 1);
    }
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuLaunchKernel(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void **kernelParams,
    void **extra
) {
    (void)sharedMemBytes;
    (void)extra;
    if (f == NULL) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = rigmesh_resolve_stream(hStream);
    RigmeshCuCmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kind = RM_CU_CMD_KERNEL;
    snprintf(cmd.kernel_name, sizeof(cmd.kernel_name), "%s", f->name);
    cmd.grid[0] = gridDimX > 0 ? gridDimX : 1;
    cmd.grid[1] = gridDimY > 0 ? gridDimY : 1;
    cmd.grid[2] = gridDimZ > 0 ? gridDimZ : 1;
    cmd.block[0] = blockDimX > 0 ? blockDimX : 1;
    cmd.block[1] = blockDimY > 0 ? blockDimY : 1;
    cmd.block[2] = blockDimZ > 0 ? blockDimZ : 1;
    cmd.scale_arg = 2.0f;

    if (f->has_signature && f->param_count >= 1 && (kernelParams == NULL || kernelParams[0] == NULL)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (kernelParams != NULL && f->param_count >= 1 && kernelParams[0] != NULL) {
        CUdeviceptr dptr = 0;
        memcpy(&dptr, kernelParams[0], sizeof(CUdeviceptr));
        cmd.dst_alloc = rigmesh_find_alloc(dptr);
        if (strcmp(f->name, "vec_scale") == 0 && f->has_signature && f->param_count >= 2) {
            if (kernelParams[1] == NULL) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            memcpy(&cmd.scale_arg, kernelParams[1], sizeof(float));
        }
    }

    return rigmesh_stream_push(s, &cmd, 0);
}

#define RM_CU_PROC(sym_name, fn_ptr) \
    do { if (strcmp(symbol, (sym_name)) == 0) { void (*_fp)(void) = (void (*)(void))(fn_ptr); memcpy(pfn, &_fp, sizeof(*pfn)); if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS; return CUDA_SUCCESS; } } while (0)

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    cuuint64_t flags,
    CUdriverProcAddressQueryResult *symbolStatus
) {
    (void)cudaVersion;
    (void)flags;
    if (symbol == NULL || pfn == NULL) return CUDA_ERROR_INVALID_VALUE;

    RM_CU_PROC("cuInit", cuInit);
    RM_CU_PROC("cuDriverGetVersion", cuDriverGetVersion);
    RM_CU_PROC("cuDeviceGetCount", cuDeviceGetCount);
    RM_CU_PROC("cuDeviceGet", cuDeviceGet);
    RM_CU_PROC("cuDeviceGetName", cuDeviceGetName);
    RM_CU_PROC("cuDeviceTotalMem_v2", cuDeviceTotalMem_v2);
    RM_CU_PROC("cuDeviceTotalMem", cuDeviceTotalMem);
    RM_CU_PROC("cuDeviceGetAttribute", cuDeviceGetAttribute);
    RM_CU_PROC("cuCtxCreate_v2", cuCtxCreate_v2);
    RM_CU_PROC("cuCtxCreate", cuCtxCreate_v2);
    RM_CU_PROC("cuCtxDestroy_v2", cuCtxDestroy_v2);
    RM_CU_PROC("cuCtxDestroy", cuCtxDestroy_v2);
    RM_CU_PROC("cuCtxSetCurrent", cuCtxSetCurrent);
    RM_CU_PROC("cuCtxGetCurrent", cuCtxGetCurrent);
    RM_CU_PROC("cuCtxSynchronize", cuCtxSynchronize);
    RM_CU_PROC("cuModuleLoadData", cuModuleLoadData);
    RM_CU_PROC("cuModuleLoadDataEx", cuModuleLoadDataEx);
    RM_CU_PROC("cuModuleUnload", cuModuleUnload);
    RM_CU_PROC("cuModuleGetFunction", cuModuleGetFunction);
    RM_CU_PROC("cuMemAlloc_v2", cuMemAlloc_v2);
    RM_CU_PROC("cuMemAlloc", cuMemAlloc_v2);
    RM_CU_PROC("cuMemFree_v2", cuMemFree_v2);
    RM_CU_PROC("cuMemFree", cuMemFree_v2);
    RM_CU_PROC("cuMemcpyHtoD_v2", cuMemcpyHtoD_v2);
    RM_CU_PROC("cuMemcpyHtoD", cuMemcpyHtoD_v2);
    RM_CU_PROC("cuMemcpyDtoH_v2", cuMemcpyDtoH_v2);
    RM_CU_PROC("cuMemcpyDtoH", cuMemcpyDtoH_v2);
    RM_CU_PROC("cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2);
    RM_CU_PROC("cuMemcpyHtoDAsync", cuMemcpyHtoDAsync_v2);
    RM_CU_PROC("cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2);
    RM_CU_PROC("cuMemcpyDtoHAsync", cuMemcpyDtoHAsync_v2);
    RM_CU_PROC("cuMemcpyDtoDAsync_v2", cuMemcpyDtoDAsync_v2);
    RM_CU_PROC("cuMemcpyDtoDAsync", cuMemcpyDtoDAsync_v2);
    RM_CU_PROC("cuStreamCreate", cuStreamCreate);
    RM_CU_PROC("cuStreamDestroy_v2", cuStreamDestroy_v2);
    RM_CU_PROC("cuStreamDestroy", cuStreamDestroy_v2);
    RM_CU_PROC("cuStreamSynchronize", cuStreamSynchronize);
    RM_CU_PROC("cuEventCreate", cuEventCreate);
    RM_CU_PROC("cuEventDestroy_v2", cuEventDestroy_v2);
    RM_CU_PROC("cuEventDestroy", cuEventDestroy_v2);
    RM_CU_PROC("cuEventRecord", cuEventRecord);
    RM_CU_PROC("cuEventSynchronize", cuEventSynchronize);
    RM_CU_PROC("cuLaunchKernel", cuLaunchKernel);
    RM_CU_PROC("cuGetProcAddress", cuGetProcAddress);
    RM_CU_PROC("cuGetProcAddress_v2", cuGetProcAddress_v2);
    RM_CU_PROC("cuGetErrorString", cuGetErrorString);
    RM_CU_PROC("cuRigmeshGetProxyMetricsEXT", cuRigmeshGetProxyMetricsEXT);

    *pfn = NULL;
    if (symbolStatus != NULL) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return CUDA_ERROR_NOT_FOUND;
}

#undef RM_CU_PROC

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags) {
    return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, NULL);
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr) {
    if (pStr == NULL) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
        case CUDA_SUCCESS: *pStr = "no error"; break;
        case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *pStr = "not initialized"; break;
        case CUDA_ERROR_INVALID_CONTEXT: *pStr = "invalid context"; break;
        case CUDA_ERROR_NOT_FOUND: *pStr = "named symbol not found"; break;
        default: *pStr = "unknown error"; break;
    }
    return CUDA_SUCCESS;
}

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuRigmeshGetProxyMetricsEXT(CUstream stream, RigmeshCudaProxyMetricsEXT *metrics) {
    if (metrics == NULL) return CUDA_ERROR_INVALID_VALUE;
    CUstream s = rigmesh_resolve_stream(stream);
    memset(metrics, 0, sizeof(*metrics));
    metrics->queued_commands = s->queued_commands;
    metrics->flushed_batches = s->flushed_batches;
    metrics->sync_stalls = s->sync_stalls;
    metrics->bridge_roundtrips = s->bridge_roundtrips;
    metrics->shadow_execs = s->shadow_execs;
    metrics->pending_commands = s->cmd_count;
    snprintf(metrics->active_backend, sizeof(metrics->active_backend), "%s",
             g_current_ctx != NULL ? g_current_ctx->active_backend : "local:dgpu.0");
    return CUDA_SUCCESS;
}
