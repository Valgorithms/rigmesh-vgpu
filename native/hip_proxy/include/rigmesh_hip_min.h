#ifndef RIGMESH_HIP_MIN_H
#define RIGMESH_HIP_MIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
    #define HIP_API_CALL __stdcall
    #define RIGMESH_HIP_EXPORT
#else
    #define HIP_API_CALL
    #define RIGMESH_HIP_EXPORT __attribute__((visibility("default")))
#endif

typedef enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorNotInitialized = 3,
    hipErrorInvalidDevice = 101,
    hipErrorNotFound = 500,
    hipErrorUnknown = 999
} hipError_t;

typedef enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault = 4
} hipMemcpyKind;

typedef struct hipStream_st *hipStream_t;
typedef struct hipEvent_st *hipEvent_t;
typedef struct hipModule_st *hipModule_t;
typedef struct hipFunction_st *hipFunction_t;

typedef struct hipDeviceProp_t {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    int multiProcessorCount;
    int major;
    int minor;
    char gcnArchName[256];
} hipDeviceProp_t;

typedef struct RigmeshHipProxyMetricsEXT {
    uint32_t queued_commands;
    uint32_t flushed_batches;
    uint32_t sync_stalls;
    uint32_t bridge_roundtrips;
    uint32_t shadow_execs;
    uint32_t pending_commands;
    char active_backend[128];
} RigmeshHipProxyMetricsEXT;

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipInit(unsigned int flags);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDriverGetVersion(int *driverVersion);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipRuntimeGetVersion(int *runtimeVersion);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDeviceCount(int *count);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDevice(int *deviceId);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipSetDevice(int deviceId);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipGetDeviceProperties(hipDeviceProp_t *prop, int deviceId);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceGetName(char *name, int len, int device);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceTotalMem(size_t *bytes, int device);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipDeviceSynchronize(void);

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleLoadData(hipModule_t *module, const void *image);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleUnload(hipModule_t module);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleGetFunction(hipFunction_t *function, hipModule_t module, const char *kname);

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMalloc(void **ptr, size_t size);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipFree(void *ptr);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemcpy(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemcpyAsync(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipMemsetAsync(void *dst, int value, size_t sizeBytes, hipStream_t stream);

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamCreate(hipStream_t *stream);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamDestroy(hipStream_t stream);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipStreamSynchronize(hipStream_t stream);

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventCreate(hipEvent_t *event);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventDestroy(hipEvent_t event);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventRecord(hipEvent_t event, hipStream_t stream);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipEventSynchronize(hipEvent_t event);

RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipModuleLaunchKernel(
    hipFunction_t f,
    unsigned int gridDimX,
    unsigned int gridDimY,
    unsigned int gridDimZ,
    unsigned int blockDimX,
    unsigned int blockDimY,
    unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    hipStream_t stream,
    void **kernelParams,
    void **extra
);

RIGMESH_HIP_EXPORT const char * HIP_API_CALL hipGetErrorString(hipError_t hipError);
RIGMESH_HIP_EXPORT hipError_t HIP_API_CALL hipRigmeshGetProxyMetricsEXT(hipStream_t stream, RigmeshHipProxyMetricsEXT *metrics);

#ifdef __cplusplus
}
#endif

#endif /* RIGMESH_HIP_MIN_H */
