pub mod amp;
pub mod deltanet;
pub mod deltanet_wy;
pub mod elementwise;
pub mod optimizer;
pub mod quant;
pub mod transformer;

use crate::cuda::context::CudaRuntime;

pub fn ensure_all_kernels(rt: &mut CudaRuntime) -> Result<(), String> {
    if rt.kernels_loaded {
        return Ok(());
    }
    if rt.kernels.get("rmsnorm_fwd_f32").is_none() {
        rt.kernels.compile_and_register(
            transformer::TRANSFORMER_KERNELS_SRC,
            transformer::TRANSFORMER_KERNEL_NAMES,
        )?;
    }
    if rt.kernels.get("add_f32").is_none() {
        rt.kernels.compile_and_register(
            elementwise::ELEMENTWISE_KERNELS_SRC,
            elementwise::ELEMENTWISE_KERNEL_NAMES,
        )?;
    }
    if rt.kernels.get("fused_adamw_f32").is_none() {
        rt.kernels.compile_and_register(
            optimizer::OPTIMIZER_KERNELS_SRC,
            optimizer::OPTIMIZER_KERNEL_NAMES,
        )?;
    }
    if rt.kernels.get("quantize_int4_groupwise_f32").is_none() {
        rt.kernels
            .compile_and_register(quant::QUANT_KERNELS_SRC, quant::QUANT_KERNEL_NAMES)?;
    }
    if rt.kernels.get("householder_deltanet_fwd_f32").is_none() {
        rt.kernels.compile_and_register(
            deltanet::DELTANET_KERNELS_SRC,
            deltanet::DELTANET_KERNEL_NAMES,
        )?;
    }
    if rt.kernels.get("deltanet_wy_norm_gate_f32").is_none() {
        rt.kernels.compile_and_register(
            deltanet_wy::DELTANET_WY_KERNELS_SRC,
            deltanet_wy::DELTANET_WY_KERNEL_NAMES,
        )?;
    }
    if rt.kernels.get("cast_f32_to_f16").is_none() {
        rt.kernels
            .compile_and_register(amp::AMP_KERNELS_SRC, amp::AMP_KERNEL_NAMES)?;
    }
    rt.kernels_loaded = true;
    Ok(())
}
