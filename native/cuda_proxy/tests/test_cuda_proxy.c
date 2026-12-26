#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "rigmesh_cuda_min.h"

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

static void run_cuda_regression_tests(void) {
    CUdeviceptr d_f = 0;
    float f_in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float f_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    assert(cuMemAlloc_v2(&d_f, sizeof(f_in)) == CUDA_SUCCESS);

    CUstream s = NULL;
    assert(cuStreamCreate(&s, 0) == CUDA_SUCCESS);

    /* FAIL-4: 1-arg kernelParams on vec_scale without 2-arg signature must NOT OOB-read kernelParams[1] */
    CUmodule mod_1arg = NULL;
    CUfunction fn_1arg = NULL;
    assert(cuModuleLoadData(&mod_1arg, "vec_scale(float*)") == CUDA_SUCCESS);
    assert(cuModuleGetFunction(&fn_1arg, mod_1arg, "vec_scale") == CUDA_SUCCESS);
    assert(cuMemcpyHtoDAsync_v2(d_f, f_in, sizeof(f_in), s) == CUDA_SUCCESS);
    void *one_arg[1] = {&d_f};
    assert(cuLaunchKernel(fn_1arg, 1, 1, 1, 4, 1, 1, 0, s, one_arg, NULL) == CUDA_SUCCESS);
    assert(cuMemcpyDtoHAsync_v2(f_out, d_f, sizeof(f_out), s) == CUDA_SUCCESS);
    assert(cuStreamSynchronize(s) == CUDA_SUCCESS);
    assert(f_out[0] == 2.0f && f_out[3] == 8.0f);

    /* FAIL-4b: 2-arg signature vec_scale(float*,float) uses kernelParams[1] safely */
    CUmodule mod_2arg = NULL;
    CUfunction fn_2arg = NULL;
    assert(cuModuleLoadData(&mod_2arg, "vec_scale(float*, float)") == CUDA_SUCCESS);
    assert(cuModuleGetFunction(&fn_2arg, mod_2arg, "vec_scale") == CUDA_SUCCESS);
    float scale = 3.0f;
    void *two_args[2] = {&d_f, &scale};
    assert(cuLaunchKernel(fn_2arg, 1, 1, 1, 4, 1, 1, 0, s, two_args, NULL) == CUDA_SUCCESS);
    assert(cuMemcpyDtoHAsync_v2(f_out, d_f, sizeof(f_out), s) == CUDA_SUCCESS);
    assert(cuStreamSynchronize(s) == CUDA_SUCCESS);
    assert(f_out[0] == 6.0f && f_out[3] == 24.0f);

    /* FAIL-6a: 4096 pending + 8 MiB async write auto-flushes cleanly without OOM */
    size_t eight_mib = 8U * 1024U * 1024U;
    uint8_t *big = (uint8_t *)calloc(1, eight_mib);
    assert(big != NULL);
    CUdeviceptr d_big = 0;
    assert(cuMemAlloc_v2(&d_big, eight_mib) == CUDA_SUCCESS);
    uint8_t small[4096];
    memset(small, 0xCD, sizeof(small));
    assert(cuMemcpyHtoDAsync_v2(d_big, small, sizeof(small), s) == CUDA_SUCCESS);
    assert(cuMemcpyHtoDAsync_v2(d_big, big, eight_mib, s) == CUDA_SUCCESS);
    assert(cuStreamSynchronize(s) == CUDA_SUCCESS);
    RigmeshCudaProxyMetricsEXT m;
    assert(cuRigmeshGetProxyMetricsEXT(s, &m) == CUDA_SUCCESS);
    assert(m.flushed_batches >= 4);
    assert(cuMemFree_v2(d_big) == CUDA_SUCCESS);
    free(big);

    /* FAIL-6b: bridge failure surfaces as error, not silent shadow fallback */
    if (getenv("RIGMESH_VGPU_BRIDGE_ADDR") == NULL) {
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", "127.0.0.1:1");
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", "bad-tok");
        assert(cuMemcpyHtoDAsync_v2(d_f, f_in, sizeof(f_in), s) == CUDA_SUCCESS);
        assert(cuStreamSynchronize(s) != CUDA_SUCCESS);
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", NULL);
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", NULL);
    }

    assert(cuModuleUnload(mod_1arg) == CUDA_SUCCESS);
    assert(cuModuleUnload(mod_2arg) == CUDA_SUCCESS);
    assert(cuStreamDestroy_v2(s) == CUDA_SUCCESS);
    assert(cuMemFree_v2(d_f) == CUDA_SUCCESS);
}

int main(int argc, char **argv) {
    int bridge_mode = (argc > 1 && strcmp(argv[1], "--bridge-roundtrip") == 0);

    assert(cuInit(0) == CUDA_SUCCESS);
    int ver = 0, count = 0;
    assert(cuDriverGetVersion(&ver) == CUDA_SUCCESS && ver >= 12000);
    assert(cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 1);

    CUdevice dev = -1;
    assert(cuDeviceGet(&dev, 0) == CUDA_SUCCESS && dev == 0);
    char name[128] = {0};
    assert(cuDeviceGetName(name, sizeof(name), dev) == CUDA_SUCCESS);
    assert(strstr(name, "Rigmesh Virtual Pooled GPU") != NULL);

    size_t total_mem = 0;
    assert(cuDeviceTotalMem_v2(&total_mem, dev) == CUDA_SUCCESS);
    assert(total_mem >= 8192ULL * 1024ULL * 1024ULL);

    CUcontext ctx = NULL;
    assert(cuCtxCreate_v2(&ctx, 0, dev) == CUDA_SUCCESS && ctx != NULL);

    CUstream stream = NULL;
    assert(cuStreamCreate(&stream, 0) == CUDA_SUCCESS && stream != NULL);

    CUdeviceptr d_a = 0, d_b = 0;
    const uint32_t in_vals[4] = {1U, 2U, 3U, 4U};
    uint32_t out_vals[4] = {0, 0, 0, 0};
    assert(cuMemAlloc_v2(&d_a, sizeof(in_vals)) == CUDA_SUCCESS && d_a != 0);
    assert(cuMemAlloc_v2(&d_b, sizeof(in_vals)) == CUDA_SUCCESS && d_b != 0);

    CUmodule mod = NULL;
    CUfunction fn = NULL;
    assert(cuModuleLoadData(&mod, "PTX_ADD100") == CUDA_SUCCESS);
    assert(cuModuleGetFunction(&fn, mod, "add100") == CUDA_SUCCESS);

    void *fn_ptr = NULL;
    CUdriverProcAddressQueryResult qres = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    assert(cuGetProcAddress_v2("cuLaunchKernel", &fn_ptr, 12040, 0, &qres) == CUDA_SUCCESS);
    assert(fn_ptr != NULL && qres == CU_GET_PROC_ADDRESS_SUCCESS);

    assert(cuMemcpyHtoDAsync_v2(d_a, in_vals, sizeof(in_vals), stream) == CUDA_SUCCESS);
    assert(cuMemcpyDtoDAsync_v2(d_b, d_a, sizeof(in_vals), stream) == CUDA_SUCCESS);
    void *kargs[1] = {&d_b};
    assert(cuLaunchKernel(fn, 1, 1, 1, 4, 1, 1, 0, stream, kargs, NULL) == CUDA_SUCCESS);
    assert(cuMemcpyDtoHAsync_v2(out_vals, d_b, sizeof(out_vals), stream) == CUDA_SUCCESS);

    RigmeshCudaProxyMetricsEXT metrics;
    assert(cuRigmeshGetProxyMetricsEXT(stream, &metrics) == CUDA_SUCCESS);
    assert(metrics.queued_commands == 4 && metrics.flushed_batches == 0 && metrics.pending_commands == 4);

    assert(cuStreamSynchronize(stream) == CUDA_SUCCESS);
    assert(out_vals[0] == 101U && out_vals[1] == 102U && out_vals[2] == 103U && out_vals[3] == 104U);

    assert(cuRigmeshGetProxyMetricsEXT(stream, &metrics) == CUDA_SUCCESS);
    assert(metrics.flushed_batches == 1 && metrics.sync_stalls == 1);
    if (bridge_mode) {
        assert(metrics.bridge_roundtrips == 1);
        printf("CUDA_BRIDGE_OK backend=%s roundtrips=%u out=[%u,%u,%u,%u]\n",
               metrics.active_backend, metrics.bridge_roundtrips,
               out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    } else {
        printf("CUDA_PROXY_OK device=%s mem_mib=%llu batches=%u queued=%u out=[%u,%u,%u,%u]\n",
               name, (unsigned long long)(total_mem / (1024ULL * 1024ULL)),
               metrics.flushed_batches, metrics.queued_commands,
               out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }

    assert(cuMemFree_v2(d_a) == CUDA_SUCCESS);
    assert(cuMemFree_v2(d_b) == CUDA_SUCCESS);
    assert(cuModuleUnload(mod) == CUDA_SUCCESS);
    assert(cuStreamDestroy_v2(stream) == CUDA_SUCCESS);
    if (!bridge_mode) {
        run_cuda_regression_tests();
    }
    assert(cuCtxDestroy_v2(ctx) == CUDA_SUCCESS);
    return 0;
}
