#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "rigmesh_hip_min.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
static void rigmesh_test_setenv(const char *k, const char *v) { _putenv_s(k, v != NULL ? v : ""); }
#else
static void rigmesh_test_setenv(const char *k, const char *v) {
    if (v != NULL) setenv(k, v, 1); else unsetenv(k);
}
#endif

static void run_hip_regression_tests(void) {
    void *d_f = NULL;
    float f_in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float f_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    assert(hipMalloc(&d_f, sizeof(f_in)) == hipSuccess);

    hipStream_t s = NULL;
    assert(hipStreamCreate(&s) == hipSuccess);

    /* FAIL-4: 1-arg kernelParams on vec_scale without 2-arg signature must NOT OOB-read kernelParams[1] */
    hipModule_t mod_1arg = NULL;
    hipFunction_t fn_1arg = NULL;
    assert(hipModuleLoadData(&mod_1arg, "vec_scale(float*)") == hipSuccess);
    assert(hipModuleGetFunction(&fn_1arg, mod_1arg, "vec_scale") == hipSuccess);
    assert(hipMemcpyAsync(d_f, f_in, sizeof(f_in), hipMemcpyHostToDevice, s) == hipSuccess);
    void *one_arg[1] = {&d_f};
    assert(hipModuleLaunchKernel(fn_1arg, 1, 1, 1, 4, 1, 1, 0, s, one_arg, NULL) == hipSuccess);
    assert(hipMemcpyAsync(f_out, d_f, sizeof(f_out), hipMemcpyDeviceToHost, s) == hipSuccess);
    assert(hipStreamSynchronize(s) == hipSuccess);
    assert(f_out[0] == 2.0f && f_out[3] == 8.0f);

    /* FAIL-4b: 2-arg signature vec_scale(float*,float) uses kernelParams[1] safely */
    hipModule_t mod_2arg = NULL;
    hipFunction_t fn_2arg = NULL;
    assert(hipModuleLoadData(&mod_2arg, "vec_scale(float*, float)") == hipSuccess);
    assert(hipModuleGetFunction(&fn_2arg, mod_2arg, "vec_scale") == hipSuccess);
    float scale = 3.0f;
    void *two_args[2] = {&d_f, &scale};
    assert(hipModuleLaunchKernel(fn_2arg, 1, 1, 1, 4, 1, 1, 0, s, two_args, NULL) == hipSuccess);
    assert(hipMemcpyAsync(f_out, d_f, sizeof(f_out), hipMemcpyDeviceToHost, s) == hipSuccess);
    assert(hipStreamSynchronize(s) == hipSuccess);
    assert(f_out[0] == 6.0f && f_out[3] == 24.0f);

    /* FAIL-6a: 4096 pending + 8 MiB async write auto-flushes cleanly without OOM */
    size_t eight_mib = 8U * 1024U * 1024U;
    uint8_t *big = (uint8_t *)calloc(1, eight_mib);
    assert(big != NULL);
    void *d_big = NULL;
    assert(hipMalloc(&d_big, eight_mib) == hipSuccess);
    uint8_t small[4096];
    memset(small, 0xCD, sizeof(small));
    assert(hipMemcpyAsync(d_big, small, sizeof(small), hipMemcpyHostToDevice, s) == hipSuccess);
    assert(hipMemcpyAsync(d_big, big, eight_mib, hipMemcpyHostToDevice, s) == hipSuccess);
    assert(hipStreamSynchronize(s) == hipSuccess);
    RigmeshHipProxyMetricsEXT m;
    assert(hipRigmeshGetProxyMetricsEXT(s, &m) == hipSuccess);
    assert(m.flushed_batches >= 4);
    assert(hipFree(d_big) == hipSuccess);
    free(big);

    /* FAIL-6b: bridge failure surfaces as error, not silent shadow fallback */
    if (getenv("RIGMESH_VGPU_BRIDGE_ADDR") == NULL) {
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", "127.0.0.1:1");
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", "bad-tok");
        assert(hipMemcpyAsync(d_f, f_in, sizeof(f_in), hipMemcpyHostToDevice, s) == hipSuccess);
        assert(hipStreamSynchronize(s) != hipSuccess);
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", NULL);
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", NULL);
    }

    assert(hipModuleUnload(mod_1arg) == hipSuccess);
    assert(hipModuleUnload(mod_2arg) == hipSuccess);
    assert(hipStreamDestroy(s) == hipSuccess);
    assert(hipFree(d_f) == hipSuccess);
}

int main(int argc, char **argv) {
    int bridge_mode = (argc > 1 && strcmp(argv[1], "--bridge-roundtrip") == 0);

    assert(hipInit(0) == hipSuccess);
    int dver = 0, rver = 0, count = 0;
    assert(hipDriverGetVersion(&dver) == hipSuccess && dver > 0);
    assert(hipRuntimeGetVersion(&rver) == hipSuccess && rver > 0);
    assert(hipGetDeviceCount(&count) == hipSuccess && count == 1);
    assert(hipSetDevice(0) == hipSuccess);

    hipDeviceProp_t prop;
    assert(hipGetDeviceProperties(&prop, 0) == hipSuccess);
    assert(strstr(prop.name, "Rigmesh Virtual Pooled GPU") != NULL);
    assert(prop.totalGlobalMem >= 8192ULL * 1024ULL * 1024ULL);

    hipStream_t stream = NULL;
    assert(hipStreamCreate(&stream) == hipSuccess && stream != NULL);

    void *d_a = NULL;
    void *d_b = NULL;
    const uint32_t in_vals[4] = {1U, 2U, 3U, 4U};
    uint32_t out_vals[4] = {0, 0, 0, 0};
    assert(hipMalloc(&d_a, sizeof(in_vals)) == hipSuccess && d_a != NULL);
    assert(hipMalloc(&d_b, sizeof(in_vals)) == hipSuccess && d_b != NULL);

    hipModule_t mod = NULL;
    hipFunction_t fn = NULL;
    assert(hipModuleLoadData(&mod, "HSACO_ADD100") == hipSuccess);
    assert(hipModuleGetFunction(&fn, mod, "add100") == hipSuccess);

    assert(hipMemsetAsync(d_b, 0, sizeof(in_vals), stream) == hipSuccess);
    assert(hipMemcpyAsync(d_a, in_vals, sizeof(in_vals), hipMemcpyHostToDevice, stream) == hipSuccess);
    assert(hipMemcpyAsync(d_b, d_a, sizeof(in_vals), hipMemcpyDeviceToDevice, stream) == hipSuccess);
    void *kargs[1] = {&d_b};
    assert(hipModuleLaunchKernel(fn, 1, 1, 1, 4, 1, 1, 0, stream, kargs, NULL) == hipSuccess);
    assert(hipMemcpyAsync(out_vals, d_b, sizeof(out_vals), hipMemcpyDeviceToHost, stream) == hipSuccess);

    RigmeshHipProxyMetricsEXT metrics;
    assert(hipRigmeshGetProxyMetricsEXT(stream, &metrics) == hipSuccess);
    assert(metrics.queued_commands == 5 && metrics.flushed_batches == 0 && metrics.pending_commands == 5);

    assert(hipStreamSynchronize(stream) == hipSuccess);
    assert(out_vals[0] == 101U && out_vals[1] == 102U && out_vals[2] == 103U && out_vals[3] == 104U);

    assert(hipRigmeshGetProxyMetricsEXT(stream, &metrics) == hipSuccess);
    assert(metrics.flushed_batches == 1 && metrics.sync_stalls == 1);
    if (bridge_mode) {
        assert(metrics.bridge_roundtrips == 1);
        printf("HIP_BRIDGE_OK backend=%s roundtrips=%u out=[%u,%u,%u,%u]\n",
               metrics.active_backend, metrics.bridge_roundtrips,
               out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    } else {
        printf("HIP_PROXY_OK device=%s mem_mib=%llu batches=%u queued=%u out=[%u,%u,%u,%u]\n",
               prop.name, (unsigned long long)(prop.totalGlobalMem / (1024ULL * 1024ULL)),
               metrics.flushed_batches, metrics.queued_commands,
               out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }

    assert(hipFree(d_a) == hipSuccess);
    assert(hipFree(d_b) == hipSuccess);
    assert(hipModuleUnload(mod) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);
    if (!bridge_mode) {
        run_hip_regression_tests();
    }
    return 0;
}
