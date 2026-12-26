#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS 1
#include <CL/cl.h>

#ifdef _WIN32
static void rigmesh_test_setenv(const char *k, const char *v) { _putenv_s(k, v != NULL ? v : ""); }
#else
static void rigmesh_test_setenv(const char *k, const char *v) {
    if (v != NULL) setenv(k, v, 1); else unsetenv(k);
}
#endif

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

typedef cl_int(CL_API_CALL *PFN_clRigmeshGetPoolStatusEXT)(cl_command_queue, RigmeshOpenClPoolStatusEXT *);
typedef cl_int(CL_API_CALL *PFN_clRigmeshSwitchBackendEXT)(cl_command_queue, const char *, const char *);
typedef cl_int(CL_API_CALL *PFN_clRigmeshGetQueueMetricsEXT)(cl_command_queue, RigmeshOpenClQueueMetricsEXT *);

static cl_platform_id find_rigmesh_platform(void) {
    cl_uint nplat = 0;
    assert(clGetPlatformIDs(0, NULL, &nplat) == CL_SUCCESS && nplat >= 1);
    cl_platform_id plats[16];
    if (nplat > 16) nplat = 16;
    assert(clGetPlatformIDs(nplat, plats, NULL) == CL_SUCCESS);
    for (cl_uint i = 0; i < nplat; i++) {
        char name[128] = {0};
        if (clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(name), name, NULL) == CL_SUCCESS &&
            strcmp(name, "Rigmesh Virtual OpenCL") == 0) {
            return plats[i];
        }
    }
    return NULL;
}

static int run_opencl_icd_test(int bridge_mode) {
    cl_platform_id plat = find_rigmesh_platform();
    assert(plat != NULL);

    cl_device_id dev = NULL;
    cl_uint ndev = 0;
    assert(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &ndev) == CL_SUCCESS && ndev == 1 && dev != NULL);

    char dname[128] = {0};
    cl_ulong gmem = 0;
    assert(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL) == CL_SUCCESS);
    assert(strcmp(dname, "Rigmesh Virtual Pooled GPU") == 0);
    assert(clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL) == CL_SUCCESS);
    assert(gmem >= 8192ULL * 1024ULL * 1024ULL);

    cl_int err = CL_SUCCESS;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    assert(err == CL_SUCCESS && ctx != NULL);

    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    assert(err == CL_SUCCESS && q != NULL);

    PFN_clRigmeshGetPoolStatusEXT get_status = NULL;
    PFN_clRigmeshSwitchBackendEXT switch_backend = NULL;
    PFN_clRigmeshGetQueueMetricsEXT get_metrics = NULL;
    {
        void *p1 = clGetExtensionFunctionAddressForPlatform(plat, "clRigmeshGetPoolStatusEXT");
        void *p2 = clGetExtensionFunctionAddressForPlatform(plat, "clRigmeshSwitchBackendEXT");
        void *p3 = clGetExtensionFunctionAddressForPlatform(plat, "clRigmeshGetQueueMetricsEXT");
        memcpy(&get_status, &p1, sizeof(get_status));
        memcpy(&switch_backend, &p2, sizeof(switch_backend));
        memcpy(&get_metrics, &p3, sizeof(get_metrics));
    }
    assert(get_status != NULL && switch_backend != NULL && get_metrics != NULL);

    const uint32_t initial[4] = {1U, 2U, 3U, 4U};
    uint32_t out[4] = {0, 0, 0, 0};

    cl_mem buf_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(initial), NULL, &err);
    assert(err == CL_SUCCESS && buf_a != NULL);
    cl_mem buf_b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(initial), NULL, &err);
    assert(err == CL_SUCCESS && buf_b != NULL);

    const char *src = "__kernel void add100(__global uint *v) { v[get_global_id(0)] += 100u; }";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    assert(err == CL_SUCCESS && prog != NULL);
    assert(clBuildProgram(prog, 1, &dev, "", NULL, NULL) == CL_SUCCESS);
    cl_kernel kern = clCreateKernel(prog, "add100", &err);
    assert(err == CL_SUCCESS && kern != NULL);
    assert(clSetKernelArg(kern, 0, sizeof(cl_mem), &buf_b) == CL_SUCCESS);

    /* Async coalesced sequence: write -> fill -> copy -> kernel -> async read, 0 flushes until finish/read */
    uint32_t zero = 0;
    size_t gsize = 4;
    size_t lsize = 1;
    cl_event evt = NULL;
    assert(clEnqueueWriteBuffer(q, buf_a, CL_FALSE, 0, sizeof(initial), initial, 0, NULL, NULL) == CL_SUCCESS);
    assert(clEnqueueFillBuffer(q, buf_b, &zero, sizeof(zero), 0, sizeof(initial), 0, NULL, NULL) == CL_SUCCESS);
    assert(clEnqueueCopyBuffer(q, buf_a, buf_b, 0, 0, sizeof(initial), 0, NULL, NULL) == CL_SUCCESS);
    assert(clEnqueueNDRangeKernel(q, kern, 1, NULL, &gsize, &lsize, 0, NULL, &evt) == CL_SUCCESS);

    RigmeshOpenClQueueMetricsEXT qm;
    assert(get_metrics(q, &qm) == CL_SUCCESS);
    assert(qm.queued_commands == 4 && qm.flushed_batches == 0 && qm.pending_commands == 4);

    /* Blocking read flushes the entire 5-command batch in 1 roundtrip */
    assert(clEnqueueReadBuffer(q, buf_b, CL_TRUE, 0, sizeof(out), out, 0, NULL, NULL) == CL_SUCCESS);
    assert(out[0] == 101U && out[1] == 102U && out[2] == 103U && out[3] == 104U);

    assert(get_metrics(q, &qm) == CL_SUCCESS);
    assert(qm.queued_commands == 5 && qm.flushed_batches == 1 && qm.sync_stalls == 1);
    if (bridge_mode) {
        assert(qm.bridge_roundtrips == 1);
    }

    assert(switch_backend(q, "peer-phone:adreno.0", "opencl_live_switch") == CL_SUCCESS);
    RigmeshOpenClPoolStatusEXT st;
    assert(get_status(q, &st) == CL_SUCCESS);
    assert(st.switch_count == 1 && st.switched_without_restart == 1);
    assert(strcmp(st.active_backend, "peer-phone:adreno.0") == 0);

    if (bridge_mode) {
        printf(
            "OPENCL_BRIDGE_OK active=%s switches=%u roundtrips=%u out=[%u,%u,%u,%u]\n",
            st.active_backend,
            st.switch_count,
            qm.bridge_roundtrips,
            out[0], out[1], out[2], out[3]
        );
    } else {
        printf(
            "OPENCL_ICD_OK device=%s mem_mib=%llu batches=%u queued=%u out=[%u,%u,%u,%u]\n",
            dname,
            (unsigned long long)(gmem / (1024ULL * 1024ULL)),
            qm.flushed_batches,
            qm.queued_commands,
            out[0], out[1], out[2], out[3]
        );
    }

    if (evt != NULL) clReleaseEvent(evt);
    clReleaseKernel(kern);
    clReleaseProgram(prog);
    clReleaseMemObject(buf_a);
    clReleaseMemObject(buf_b);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    return 0;
}

static void run_opencl_regression_tests(void) {
    cl_platform_id plat = find_rigmesh_platform();
    assert(plat != NULL);

    /* FAIL-5: CL_DEVICE_TYPE_CPU must return CL_DEVICE_NOT_FOUND */
    cl_device_id cpu_dev = NULL;
    cl_uint ncpu = 0;
    assert(clGetDeviceIDs(plat, CL_DEVICE_TYPE_CPU, 1, &cpu_dev, &ncpu) == CL_DEVICE_NOT_FOUND);
    cl_int cerr = CL_SUCCESS;
    assert(clCreateContextFromType(NULL, CL_DEVICE_TYPE_CPU, NULL, NULL, &cerr) == NULL);
    assert(cerr == CL_DEVICE_NOT_FOUND);

    cl_device_id dev = NULL;
    cl_uint ndev = 0;
    assert(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &ndev) == CL_SUCCESS && ndev == 1);

    cl_int err = CL_SUCCESS;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    assert(err == CL_SUCCESS && ctx != NULL);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    assert(err == CL_SUCCESS && q != NULL);

    PFN_clRigmeshGetQueueMetricsEXT get_metrics = NULL;
    void *pm = clGetExtensionFunctionAddressForPlatform(plat, "clRigmeshGetQueueMetricsEXT");
    memcpy(&get_metrics, &pm, sizeof(get_metrics));
    assert(get_metrics != NULL);

    /* FAIL-1: 8-byte scalar pointer-sized value in clSetKernelArg must not SEGV */
    const char *src = "__kernel void add100(__global uint *v, ulong scalar) {}";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    assert(err == CL_SUCCESS);
    assert(clBuildProgram(prog, 1, &dev, "", NULL, NULL) == CL_SUCCESS);
    cl_kernel kern = clCreateKernel(prog, "add100", &err);
    assert(err == CL_SUCCESS);
    uint64_t dangerous_scalar = 0xDEADBEEF12345678ULL;
    assert(clSetKernelArg(kern, 1, sizeof(uint64_t), &dangerous_scalar) == CL_SUCCESS);

    /* FAIL-2: SIZE_MAX integer wraparound bounds checks */
    uint8_t dummy[16] = {0};
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16, NULL, &err);
    assert(err == CL_SUCCESS && buf != NULL);
    assert(clEnqueueWriteBuffer(q, buf, CL_FALSE, SIZE_MAX - 4, 8, dummy, 0, NULL, NULL) == CL_INVALID_VALUE);
    assert(clEnqueueReadBuffer(q, buf, CL_TRUE, SIZE_MAX - 4, 8, dummy, 0, NULL, NULL) == CL_INVALID_VALUE);
    assert(clEnqueueFillBuffer(q, buf, dummy, 4, SIZE_MAX - 4, 8, 0, NULL, NULL) == CL_INVALID_VALUE);
    assert(clEnqueueCopyBuffer(q, buf, buf, SIZE_MAX - 4, 0, 8, 0, NULL, NULL) == CL_INVALID_VALUE);
    assert(clEnqueueMapBuffer(q, buf, CL_TRUE, CL_MAP_READ, SIZE_MAX - 4, 8, 0, NULL, NULL, &err) == NULL);
    assert(err == CL_INVALID_VALUE);
    cl_buffer_region bad_reg = {SIZE_MAX - 4, 8};
    assert(clCreateSubBuffer(buf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &bad_reg, &err) == NULL);
    assert(err == CL_INVALID_VALUE);

    /* FAIL-3: UAF prevention on sub-buffer parent & queued-cmd release before clFinish */
    cl_buffer_region good_reg = {4, 8};
    cl_mem sub = clCreateSubBuffer(buf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &good_reg, &err);
    assert(err == CL_SUCCESS && sub != NULL);
    cl_mem transient = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16, NULL, &err);
    assert(err == CL_SUCCESS && transient != NULL);
    uint32_t vals[4] = {1U, 2U, 3U, 4U};
    assert(clEnqueueWriteBuffer(q, transient, CL_FALSE, 0, sizeof(vals), vals, 0, NULL, NULL) == CL_SUCCESS);
    assert(clSetKernelArg(kern, 0, sizeof(cl_mem), &transient) == CL_SUCCESS);
    size_t gs = 4, ls = 1;
    cl_event qevt = NULL;
    assert(clEnqueueNDRangeKernel(q, kern, 1, NULL, &gs, &ls, 0, NULL, &qevt) == CL_SUCCESS);
    assert(clReleaseMemObject(transient) == CL_SUCCESS);
    assert(clReleaseMemObject(buf) == CL_SUCCESS);
    /* sub still holds retained parent; queued ops still hold retained transient */
    uint32_t sub_vals[2] = {7U, 8U};
    assert(clEnqueueWriteBuffer(q, sub, CL_TRUE, 0, sizeof(sub_vals), sub_vals, 0, NULL, NULL) == CL_SUCCESS);
    assert(clWaitForEvents(1, &qevt) == CL_SUCCESS);
    assert(clReleaseEvent(qevt) == CL_SUCCESS);
    assert(clReleaseMemObject(sub) == CL_SUCCESS);

    /* FAIL-6a: 4096 pending bytes + 8 MiB write auto-flushes prior batch without OOM */
    size_t eight_mib = 8U * 1024U * 1024U;
    uint8_t *big = (uint8_t *)calloc(1, eight_mib);
    assert(big != NULL);
    cl_mem big_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, eight_mib, NULL, &err);
    assert(err == CL_SUCCESS && big_buf != NULL);
    uint8_t small[4096];
    memset(small, 0xAB, sizeof(small));
    assert(clEnqueueWriteBuffer(q, big_buf, CL_FALSE, 0, sizeof(small), small, 0, NULL, NULL) == CL_SUCCESS);
    assert(clEnqueueWriteBuffer(q, big_buf, CL_FALSE, 0, eight_mib, big, 0, NULL, NULL) == CL_SUCCESS);
    assert(clFinish(q) == CL_SUCCESS);
    RigmeshOpenClQueueMetricsEXT qm;
    assert(get_metrics(q, &qm) == CL_SUCCESS);
    assert(qm.flushed_batches >= 2);
    assert(clReleaseMemObject(big_buf) == CL_SUCCESS);
    free(big);

    /* FAIL-6b: bridge failure surfaces as CL_OUT_OF_RESOURCES, not silent shadow fallback */
    if (getenv("RIGMESH_VGPU_BRIDGE_ADDR") == NULL) {
        cl_mem b2 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16, NULL, &err);
        assert(err == CL_SUCCESS);
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", "127.0.0.1:1");
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", "bad-tok");
        assert(clEnqueueWriteBuffer(q, b2, CL_FALSE, 0, sizeof(vals), vals, 0, NULL, NULL) == CL_SUCCESS);
        assert(clFinish(q) != CL_SUCCESS);
        rigmesh_test_setenv("RIGMESH_VGPU_BRIDGE_ADDR", NULL);
        rigmesh_test_setenv("RIGMESH_VGPU_TOKEN", NULL);
        assert(clReleaseMemObject(b2) == CL_SUCCESS);
    }

    clReleaseKernel(kern);
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
}

int main(int argc, char **argv) {
    int bridge_mode = (argc > 1 && strcmp(argv[1], "--bridge-roundtrip") == 0);
    if (!bridge_mode) {
        run_opencl_regression_tests();
    }
    return run_opencl_icd_test(bridge_mode);
}
