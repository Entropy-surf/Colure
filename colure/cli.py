from __future__ import annotations

import argparse
import sys

import colure


def _cmd_info() -> None:
    info = colure.cuda.device_info()
    avail = ["cpu"]
    if colure._core.lib.colure_has_cuda():
        avail.insert(0, "cuda")
    if colure._core.lib.colure_has_wgpu():
        avail.insert(1 if "cuda" in avail else 0, "wgpu")
    print(f"Colure {getattr(colure, '__version__', '2.0.0')}")
    print(f"  Active backend: {colure.get_device()}")
    print(f"  Available:      {', '.join(avail)}")
    print(f"  Device:         {info['name']}")
    print(f"  CC:             {info['compute_capability'][0]}.{info['compute_capability'][1]}")
    print(f"  SMs / Threads:  {info['sm_count']}")


def _cmd_bench() -> None:
    from benchmarks import bench_vs_pytorch as b

    info = colure.cuda.device_info()
    print(
        f"GPU: {info['name']} | Compute Capability "
        f"{info['compute_capability'][0]}.{info['compute_capability'][1]} | {info['sm_count']} SMs"
    )
    b.bench_fused_ops()
    b.bench_llm_training()
    b.bench_quantized_decode()
    b.bench_householder_deltanet()
    b.bench_long_context_wy_vs_sdpa()
    b.bench_dynamic_jit_fusion()
    b.bench_conv2d()
    b.bench_triple_backend()


def _cmd_demo() -> None:
    from examples import train_mini_llm

    train_mini_llm.main()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colure",
        description="Colure: Ultra-fast, low-VRAM, multi-backend AI framework",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show active backend and device details")
    sub.add_parser("bench", help="Run head-to-head benchmarks vs PyTorch")
    sub.add_parser("demo", help="Run end-to-end Hybrid LLM training & quantization demo")

    args = parser.parse_args(argv)
    if args.command == "info":
        _cmd_info()
    elif args.command == "bench":
        _cmd_bench()
    elif args.command == "demo":
        _cmd_demo()
    else:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
