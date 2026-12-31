use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::c_char;

use super::ffi::{
    check_cu, cuModuleGetFunction, cuModuleLoadData, nvrtcCompileProgram, nvrtcCreateProgram,
    nvrtcDestroyProgram, nvrtcGetPTX, nvrtcGetPTXSize, nvrtcGetProgramLog, nvrtcGetProgramLogSize,
    CUfunction, CUmodule, NvrtcProgram, NVRTC_SUCCESS,
};

pub struct KernelCache {
    modules: Vec<CUmodule>,
    functions: HashMap<String, CUfunction>,
    arch_flag: String,
}

impl KernelCache {
    pub fn new(cc_major: i32, cc_minor: i32) -> Self {
        // Use virtual compute_XY so PTX JITs cleanly across drivers & Blackwell sm_120
        let arch_flag = format!("--gpu-architecture=compute_{}{}", cc_major, cc_minor);
        Self {
            modules: Vec::new(),
            functions: HashMap::new(),
            arch_flag,
        }
    }

    pub fn get(&self, name: &str) -> Option<CUfunction> {
        self.functions.get(name).copied()
    }

    pub fn compile_and_register(
        &mut self,
        source: &str,
        kernel_names: &[&str],
    ) -> Result<(), String> {
        let c_src = CString::new(source).map_err(|e| e.to_string())?;
        let c_name = CString::new("colure_jit.cu").unwrap();

        let mut prog: NvrtcProgram = std::ptr::null_mut();
        let res = unsafe {
            nvrtcCreateProgram(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if res != NVRTC_SUCCESS {
            return Err(format!("nvrtcCreateProgram failed: {}", res));
        }

        let opt_arch = CString::new(self.arch_flag.as_str()).unwrap();
        let opt_fast = CString::new("--use_fast_math").unwrap();
        let opt_std = CString::new("--std=c++17").unwrap();
        let options = [opt_arch.as_ptr(), opt_fast.as_ptr(), opt_std.as_ptr()];

        let compile_res =
            unsafe { nvrtcCompileProgram(prog, options.len() as i32, options.as_ptr()) };
        if compile_res != NVRTC_SUCCESS {
            let mut log_size: usize = 0;
            unsafe {
                nvrtcGetProgramLogSize(prog, &mut log_size);
            }
            let mut log_buf = vec![0u8; log_size.max(1)];
            unsafe {
                nvrtcGetProgramLog(prog, log_buf.as_mut_ptr() as *mut c_char);
                nvrtcDestroyProgram(&mut prog);
            }
            let log_str = String::from_utf8_lossy(&log_buf);
            return Err(format!(
                "NVRTC compilation failed (code {}):\n{}",
                compile_res, log_str
            ));
        }

        let mut ptx_size: usize = 0;
        unsafe {
            nvrtcGetPTXSize(prog, &mut ptx_size);
        }
        let mut ptx = vec![0u8; ptx_size];
        unsafe {
            nvrtcGetPTX(prog, ptx.as_mut_ptr() as *mut c_char);
            nvrtcDestroyProgram(&mut prog);
        }

        let mut module: CUmodule = std::ptr::null_mut();
        check_cu(
            unsafe { cuModuleLoadData(&mut module, ptx.as_ptr() as *const std::os::raw::c_void) },
            "cuModuleLoadData",
        )?;
        self.modules.push(module);

        for &kname in kernel_names {
            let c_kname = CString::new(kname).unwrap();
            let mut func: CUfunction = std::ptr::null_mut();
            check_cu(
                unsafe { cuModuleGetFunction(&mut func, module, c_kname.as_ptr()) },
                &format!("cuModuleGetFunction({})", kname),
            )?;
            self.functions.insert(kname.to_string(), func);
        }
        Ok(())
    }
}
