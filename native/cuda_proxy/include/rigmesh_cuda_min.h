#ifndef RIGMESH_CUDA_MIN_H
#define RIGMESH_CUDA_MIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
    #define CUDAAPI __stdcall
    #define RIGMESH_CUDA_EXPORT
#else
    #define CUDAAPI
    #define RIGMESH_CUDA_EXPORT __attribute__((visibility("default")))
#endif

typedef uint64_t CUdeviceptr;
typedef uint64_t cuuint64_t;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;

typedef enum CUresult_enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_UNKNOWN = 999
} CUresult;

typedef enum CUdevice_attribute_enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
} CUdevice_attribute;

typedef enum CUdriverProcAddressQueryResult_enum {
    CU_GET_PROC_ADDRESS_SUCCESS = 0,
    CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1,
    CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2
} CUdriverProcAddressQueryResult;

typedef struct RigmeshCudaProxyMetricsEXT {
    uint32_t queued_commands;
    uint32_t flushed_batches;
    uint32_t sync_stalls;
    uint32_t bridge_roundtrips;
    uint32_t shadow_execs;
    uint32_t pending_commands;
    char active_backend[128];
} RigmeshCudaProxyMetricsEXT;

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuInit(unsigned int Flags);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDriverGetVersion(int *driverVersion);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetCount(int *count);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice dev);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice dev);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxDestroy_v2(CUcontext ctx);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxGetCurrent(CUcontext *pctx);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuCtxSynchronize(void);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, void *options, void **optionValues);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleUnload(CUmodule hmod);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemFree_v2(CUdeviceptr dptr);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamCreate(CUstream *phStream, unsigned int Flags);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamDestroy_v2(CUstream hStream);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuStreamSynchronize(CUstream hStream);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventCreate(CUevent *phEvent, unsigned int Flags);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventDestroy_v2(CUevent hEvent);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuEventSynchronize(CUevent hEvent);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuLaunchKernel(
    CUfunction f,
    unsigned int gridDimX,
    unsigned int gridDimY,
    unsigned int gridDimZ,
    unsigned int blockDimX,
    unsigned int blockDimY,
    unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void **kernelParams,
    void **extra
);

RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    cuuint64_t flags,
    CUdriverProcAddressQueryResult *symbolStatus
);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr);
RIGMESH_CUDA_EXPORT CUresult CUDAAPI cuRigmeshGetProxyMetricsEXT(CUstream stream, RigmeshCudaProxyMetricsEXT *metrics);

#ifdef __cplusplus
}
#endif

#endif /* RIGMESH_CUDA_MIN_H */
