use std::os::raw::c_void;
use std::sync::{Mutex, OnceLock};

use super::allocator::CachingAllocator;
use super::ffi::*;
use super::jit::KernelCache;

pub struct CudaRuntime {
    #[allow(dead_code)]
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub stream: CUstream,
    pub cublas: CublasHandle,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub device_name: String,
    pub allocator: CachingAllocator,
    pub kernels: KernelCache,
    pub kernels_loaded: bool,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

static RUNTIME: OnceLock<Mutex<CudaRuntime>> = OnceLock::new();

impl CudaRuntime {
    fn init() -> Result<Self, String> {
        check_cu(unsafe { cuInit(0) }, "cuInit")?;

        let mut device: CUdevice = 0;
        check_cu(unsafe { cuDeviceGet(&mut device, 0) }, "cuDeviceGet")?;

        let mut name_buf = [0i8; 256];
        check_cu(
            unsafe { cuDeviceGetName(name_buf.as_mut_ptr(), 256, device) },
            "cuDeviceGetName",
        )?;
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let mut cc_major: i32 = 0;
        let mut cc_minor: i32 = 0;
        let mut sm_count: i32 = 0;
        check_cu(
            unsafe {
                cuDeviceGetAttribute(
                    &mut cc_major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                )
            },
            "cc_major",
        )?;
        check_cu(
            unsafe {
                cuDeviceGetAttribute(
                    &mut cc_minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                )
            },
            "cc_minor",
        )?;
        check_cu(
            unsafe {
                cuDeviceGetAttribute(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device,
                )
            },
            "sm_count",
        )?;

        let mut ctx: CUcontext = std::ptr::null_mut();
        check_cu(
            unsafe { cuDevicePrimaryCtxRetain(&mut ctx, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        check_cu(unsafe { cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")?;

        let mut stream: CUstream = std::ptr::null_mut();
        check_cu(unsafe { cuStreamCreate(&mut stream, 0) }, "cuStreamCreate")?;

        let mut cublas: CublasHandle = std::ptr::null_mut();
        check_cublas(unsafe { cublasCreate_v2(&mut cublas) }, "cublasCreate_v2")?;
        check_cublas(
            unsafe { cublasSetStream_v2(cublas, stream) },
            "cublasSetStream_v2",
        )?;
        // Enable TF32 Tensor Cores for FP32 GEMMs on Ampere/Ada/Blackwell
        check_cublas(
            unsafe { cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH) },
            "cublasSetMathMode",
        )?;

        let kernels = KernelCache::new(cc_major, cc_minor);

        Ok(Self {
            device,
            ctx,
            stream,
            cublas,
            cc_major,
            cc_minor,
            sm_count,
            device_name,
            allocator: CachingAllocator::new(),
            kernels,
            kernels_loaded: false,
        })
    }

    #[inline]
    pub fn ensure_current(&self) -> Result<(), String> {
        check_cu(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent")
    }

    #[inline]
    pub fn sync(&self) -> Result<(), String> {
        check_cu(
            unsafe { cuStreamSynchronize(self.stream) },
            "cuStreamSynchronize",
        )
    }

    pub fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        check_cu(
            unsafe {
                cuLaunchKernel(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    pub fn htod(&self, dst: CUdeviceptr, src: *const c_void, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu(
            unsafe { cuMemcpyHtoD_v2(dst, src, bytes) },
            "cuMemcpyHtoD_v2",
        )
    }

    pub fn dtoh(&self, dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.sync()?;
        check_cu(
            unsafe { cuMemcpyDtoH_v2(dst, src, bytes) },
            "cuMemcpyDtoH_v2",
        )
    }

    pub fn dtod(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu(
            unsafe { cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream) },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    pub fn zero(&self, dst: CUdeviceptr, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        check_cu(
            unsafe { cuMemsetD8Async(dst, 0, bytes, self.stream) },
            "cuMemsetD8Async",
        )
    }

    pub fn graph_begin_capture(&mut self) -> Result<(), String> {
        self.sync()?;
        check_cu(
            unsafe { cuStreamBeginCapture_v2(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED) },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn graph_end_capture(&mut self) -> Result<u64, String> {
        let mut graph: CUgraph = std::ptr::null_mut();
        check_cu(
            unsafe { cuStreamEndCapture(self.stream, &mut graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let inst_res = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe {
            let _ = cuGraphDestroy(graph);
        }
        check_cu(inst_res, "cuGraphInstantiateWithFlags")?;
        Ok(exec as u64)
    }

    pub fn graph_abort_capture(&mut self) {
        let mut graph: CUgraph = std::ptr::null_mut();
        unsafe {
            let _ = cuStreamEndCapture(self.stream, &mut graph);
            if !graph.is_null() {
                let _ = cuGraphDestroy(graph);
            }
        }
    }

    pub fn graph_launch(&self, handle: u64) -> Result<(), String> {
        check_cu(
            unsafe { cuGraphLaunch(handle as CUgraphExec, self.stream) },
            "cuGraphLaunch",
        )
    }

    pub fn graph_destroy(&self, handle: u64) -> Result<(), String> {
        if handle != 0 {
            check_cu(
                unsafe { cuGraphExecDestroy(handle as CUgraphExec) },
                "cuGraphExecDestroy",
            )
        } else {
            Ok(())
        }
    }
}

pub fn get_runtime() -> Result<&'static Mutex<CudaRuntime>, String> {
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }
    let rt = CudaRuntime::init()?;
    let _ = RUNTIME.set(Mutex::new(rt));
    Ok(RUNTIME.get().unwrap())
}
