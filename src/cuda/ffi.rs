#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::os::raw::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub type NvrtcResult = c_int;
pub type NvrtcProgram = *mut c_void;
pub const NVRTC_SUCCESS: NvrtcResult = 0;

pub type CublasStatus = c_int;
pub type CublasHandle = *mut c_void;
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

pub const CUBLAS_COMPUTE_16F: c_int = 64;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

extern "C" {
    // CUDA Driver API
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSynchronize() -> CUresult;
    pub fn cuGetErrorString(error: CUresult, pstr: *mut *const c_char) -> CUresult;

    pub fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    pub fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    pub fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, byte_count: usize) -> CUresult;
    pub fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, byte_count: usize) -> CUresult;
    pub fn cuMemcpyDtoDAsync_v2(
        dst: CUdeviceptr,
        src: CUdeviceptr,
        byte_count: usize,
        hstream: CUstream,
    ) -> CUresult;
    pub fn cuMemsetD8Async(dst: CUdeviceptr, uc: u8, n: usize, hstream: CUstream) -> CUresult;

    pub fn cuStreamCreate(phstream: *mut CUstream, flags: c_uint) -> CUresult;
    pub fn cuStreamSynchronize(hstream: CUstream) -> CUresult;
    pub fn cuStreamBeginCapture_v2(hStream: CUstream, mode: c_int) -> CUresult;
    pub fn cuStreamEndCapture(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult;
    pub fn cuGraphInstantiateWithFlags(
        phGraphExec: *mut CUgraphExec,
        hGraph: CUgraph,
        flags: u64,
    ) -> CUresult;
    pub fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult;
    pub fn cuGraphExecDestroy(hGraphExec: CUgraphExec) -> CUresult;
    pub fn cuGraphDestroy(hGraph: CUgraph) -> CUresult;

    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleGetFunction(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    pub fn cuFuncSetAttribute(hfunc: CUfunction, attrib: c_int, value: c_int) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        hstream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;

    // NVRTC
    pub fn nvrtcCreateProgram(
        prog: *mut NvrtcProgram,
        src: *const c_char,
        name: *const c_char,
        num_headers: c_int,
        headers: *const *const c_char,
        include_names: *const *const c_char,
    ) -> NvrtcResult;
    pub fn nvrtcCompileProgram(
        prog: NvrtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> NvrtcResult;
    pub fn nvrtcGetPTXSize(prog: NvrtcProgram, ptx_size_ret: *mut usize) -> NvrtcResult;
    pub fn nvrtcGetPTX(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult;
    pub fn nvrtcGetProgramLogSize(prog: NvrtcProgram, log_size_ret: *mut usize) -> NvrtcResult;
    pub fn nvrtcGetProgramLog(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult;
    pub fn nvrtcDestroyProgram(prog: *mut NvrtcProgram) -> NvrtcResult;

    // cuBLAS
    pub fn cublasCreate_v2(handle: *mut CublasHandle) -> CublasStatus;
    pub fn cublasDestroy_v2(handle: CublasHandle) -> CublasStatus;
    pub fn cublasSetStream_v2(handle: CublasHandle, stream: CUstream) -> CublasStatus;
    pub fn cublasSetMathMode(handle: CublasHandle, mode: c_int) -> CublasStatus;
    pub fn cublasSgemm_v2(
        handle: CublasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const c_void,
        lda: c_int,
        b: *const c_void,
        ldb: c_int,
        beta: *const f32,
        c: *mut c_void,
        ldc: c_int,
    ) -> CublasStatus;
    pub fn cublasGemmEx(
        handle: CublasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        atype: c_int,
        lda: c_int,
        b: *const c_void,
        btype: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        ctype: c_int,
        ldc: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> CublasStatus;
    pub fn cublasGemmStridedBatchedEx(
        handle: CublasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        atype: c_int,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        btype: c_int,
        ldb: c_int,
        stride_b: i64,
        beta: *const c_void,
        c: *mut c_void,
        ctype: c_int,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> CublasStatus;
}

pub fn check_cu(res: CUresult, ctx: &str) -> Result<(), String> {
    if res == CUDA_SUCCESS {
        return Ok(());
    }
    let mut err_ptr: *const c_char = std::ptr::null();
    let msg = unsafe {
        if cuGetErrorString(res, &mut err_ptr) == CUDA_SUCCESS && !err_ptr.is_null() {
            std::ffi::CStr::from_ptr(err_ptr)
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUresult({})", res)
        }
    };
    Err(format!("CUDA error in {}: {} (code {})", ctx, msg, res))
}

pub fn check_cublas(res: CublasStatus, ctx: &str) -> Result<(), String> {
    if res == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(format!("cuBLAS error in {}: status {}", ctx, res))
    }
}
