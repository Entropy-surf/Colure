use std::sync::{Mutex, OnceLock};

#[inline]
unsafe fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
}

pub struct WgpuRuntime {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub rmsnorm_pipe: wgpu::ComputePipeline,
    pub swiglu_pipe: wgpu::ComputePipeline,
    pub gemm_pipe: wgpu::ComputePipeline,
    pub int4_gemv_pipe: wgpu::ComputePipeline,
}

unsafe impl Send for WgpuRuntime {}
unsafe impl Sync for WgpuRuntime {}

static WGPU_RUNTIME: OnceLock<Option<Mutex<WgpuRuntime>>> = OnceLock::new();

impl WgpuRuntime {
    fn init() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("colure-wgpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let make_pipe = |label: &str, src: &str, entry: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let rmsnorm_pipe = make_pipe(
            "rmsnorm",
            include_str!("../../shaders/rmsnorm.wgsl"),
            "rmsnorm_fwd",
        );
        let swiglu_pipe = make_pipe(
            "swiglu",
            include_str!("../../shaders/swiglu.wgsl"),
            "swiglu_fwd",
        );
        let gemm_pipe = make_pipe("gemm", include_str!("../../shaders/gemm.wgsl"), "gemm_f32");
        let int4_gemv_pipe = make_pipe(
            "int4_gemv",
            include_str!("../../shaders/int4_gemv.wgsl"),
            "fused_int4_gemv",
        );

        Some(Self {
            device,
            queue,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            rmsnorm_pipe,
            swiglu_pipe,
            gemm_pipe,
            int4_gemv_pipe,
        })
    }

    fn upload_buf(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (bytes.len() as u64).max(16);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            self.queue.write_buffer(&buf, 0, bytes);
        }
        buf
    }

    fn run_and_read(
        &self,
        pipe: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        out_buf: &wgpu::Buffer,
        out_bytes: usize,
        groups: (u32, u32, u32),
        dst_ptr: *mut u8,
    ) -> Result<(), String> {
        let read_size = (out_bytes as u64).max(16);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("colure-staging"),
            size: read_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("colure-wgpu-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("colure-compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        encoder.copy_buffer_to_buffer(out_buf, 0, &staging, 0, out_bytes as u64);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..out_bytes as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "wgpu map channel failed".to_string())?
            .map_err(|e| format!("wgpu map error: {:?}", e))?;
        let data = slice.get_mapped_range();
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, out_bytes);
        }
        drop(data);
        staging.unmap();
        Ok(())
    }
}

pub fn get_runtime() -> Option<&'static Mutex<WgpuRuntime>> {
    WGPU_RUNTIME
        .get_or_init(|| WgpuRuntime::init().map(Mutex::new))
        .as_ref()
}

pub fn has_wgpu() -> bool {
    get_runtime().is_some()
}

pub fn device_description() -> String {
    if let Some(lock) = get_runtime() {
        if let Ok(rt) = lock.lock() {
            return format!("Colure WGPU ({} / {})", rt.adapter_name, rt.backend_name);
        }
    }
    "Colure WGPU (unavailable)".to_string()
}

pub fn rmsnorm_fwd(
    x_p: u64,
    w_p: u64,
    y_p: u64,
    n: usize,
    d: usize,
    eps: f32,
) -> Result<(), String> {
    let lock = get_runtime().ok_or_else(|| "WGPU adapter unavailable".to_string())?;
    let rt = lock.lock().map_err(|_| "mutex poisoned".to_string())?;
    let total = n * d;
    let x_bytes = unsafe { std::slice::from_raw_parts(x_p as *const u8, total * 4) };
    let w_bytes = unsafe { std::slice::from_raw_parts(w_p as *const u8, d * 4) };
    let params: [u32; 4] = [n as u32, d as u32, eps.to_bits(), 0];

    let x_buf = rt.upload_buf("x", x_bytes, wgpu::BufferUsages::STORAGE);
    let w_buf = rt.upload_buf("w", w_bytes, wgpu::BufferUsages::STORAGE);
    let y_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("y"),
        size: ((total * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let p_buf = rt.upload_buf(
        "params",
        unsafe { as_bytes(&params) },
        wgpu::BufferUsages::UNIFORM,
    );

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rmsnorm-bg"),
        layout: &rt.rmsnorm_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: x_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: w_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: y_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: p_buf.as_entire_binding(),
            },
        ],
    });
    rt.run_and_read(
        &rt.rmsnorm_pipe,
        &bg,
        &y_buf,
        total * 4,
        (n as u32, 1, 1),
        y_p as *mut u8,
    )
}

pub fn swiglu_fwd(gate_p: u64, up_p: u64, out_p: u64, n: usize) -> Result<(), String> {
    let lock = get_runtime().ok_or_else(|| "WGPU adapter unavailable".to_string())?;
    let rt = lock.lock().map_err(|_| "mutex poisoned".to_string())?;
    let g_bytes = unsafe { std::slice::from_raw_parts(gate_p as *const u8, n * 4) };
    let u_bytes = unsafe { std::slice::from_raw_parts(up_p as *const u8, n * 4) };
    let params: [u32; 4] = [n as u32, 0, 0, 0];

    let g_buf = rt.upload_buf("gate", g_bytes, wgpu::BufferUsages::STORAGE);
    let u_buf = rt.upload_buf("up", u_bytes, wgpu::BufferUsages::STORAGE);
    let o_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: ((n * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let p_buf = rt.upload_buf(
        "params",
        unsafe { as_bytes(&params) },
        wgpu::BufferUsages::UNIFORM,
    );

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("swiglu-bg"),
        layout: &rt.swiglu_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: g_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: o_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: p_buf.as_entire_binding(),
            },
        ],
    });
    rt.run_and_read(
        &rt.swiglu_pipe,
        &bg,
        &o_buf,
        n * 4,
        ((n as u32).div_ceil(256), 1, 1),
        out_p as *mut u8,
    )
}

pub fn gemm_f32(
    a_p: u64,
    b_p: u64,
    c_p: u64,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
) -> Result<(), String> {
    let lock = get_runtime().ok_or_else(|| "WGPU adapter unavailable".to_string())?;
    let rt = lock.lock().map_err(|_| "mutex poisoned".to_string())?;
    let a_bytes = unsafe { std::slice::from_raw_parts(a_p as *const u8, m * k * 4) };
    let b_bytes = unsafe { std::slice::from_raw_parts(b_p as *const u8, n * k * 4) };
    let params: [u32; 4] = [m as u32, n as u32, k as u32, if trans_b { 1 } else { 0 }];

    let a_buf = rt.upload_buf("a", a_bytes, wgpu::BufferUsages::STORAGE);
    let b_buf = rt.upload_buf("b", b_bytes, wgpu::BufferUsages::STORAGE);
    let c_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("c"),
        size: ((m * n * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let p_buf = rt.upload_buf(
        "params",
        unsafe { as_bytes(&params) },
        wgpu::BufferUsages::UNIFORM,
    );

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gemm-bg"),
        layout: &rt.gemm_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: a_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: c_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: p_buf.as_entire_binding(),
            },
        ],
    });
    rt.run_and_read(
        &rt.gemm_pipe,
        &bg,
        &c_buf,
        m * n * 4,
        ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
        c_p as *mut u8,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fused_int4_gemm(
    x_p: u64,
    wq_p: u64,
    sc_p: u64,
    zp_p: u64,
    y_p: u64,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<(), String> {
    let lock = get_runtime().ok_or_else(|| "WGPU adapter unavailable".to_string())?;
    let rt = lock.lock().map_err(|_| "mutex poisoned".to_string())?;
    let num_groups = k / group_size;
    let x_bytes = unsafe { std::slice::from_raw_parts(x_p as *const u8, m * k * 4) };
    let wq_bytes = unsafe { std::slice::from_raw_parts(wq_p as *const u8, n * (k / 8) * 4) };
    let sc_bytes = unsafe { std::slice::from_raw_parts(sc_p as *const u8, n * num_groups * 4) };
    let zp_bytes = unsafe { std::slice::from_raw_parts(zp_p as *const u8, n * num_groups * 4) };
    let params: [u32; 4] = [m as u32, n as u32, k as u32, group_size as u32];

    let x_buf = rt.upload_buf("x", x_bytes, wgpu::BufferUsages::STORAGE);
    let wq_buf = rt.upload_buf("wq", wq_bytes, wgpu::BufferUsages::STORAGE);
    let sc_buf = rt.upload_buf("sc", sc_bytes, wgpu::BufferUsages::STORAGE);
    let zp_buf = rt.upload_buf("zp", zp_bytes, wgpu::BufferUsages::STORAGE);
    let y_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("y"),
        size: ((m * n * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let p_buf = rt.upload_buf(
        "params",
        unsafe { as_bytes(&params) },
        wgpu::BufferUsages::UNIFORM,
    );

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("int4-bg"),
        layout: &rt.int4_gemv_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: x_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wq_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sc_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: zp_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: y_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: p_buf.as_entire_binding(),
            },
        ],
    });
    rt.run_and_read(
        &rt.int4_gemv_pipe,
        &bg,
        &y_buf,
        m * n * 4,
        ((n as u32).div_ceil(64), m as u32, 1),
        y_p as *mut u8,
    )
}
