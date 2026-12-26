#!/usr/bin/env python3
"""Standalone benchmark for ParticleStream's pure-adversarial causal memory primitives.

Benchmarks on CPU and (when available) CUDA without writing any files or artifacts:
  1. Primitive 1A: ``causal_decay_reset_scan`` vs ``causal_decay_reset_scan_sequential``
     (forward and forward+backward).
  2. Primitive 1B: ``scan_hebbian_stream_memory`` vs ``scan_hebbian_stream_memory_sequential``
     (forward and forward+backward).
  3. Primitive 2: ``MultiScaleRFFDeltaMemory`` WY-parallel ``forward`` vs
     ``forward_sequential``, plus the 4-op ``T == 1`` autoregressive fast path.

Reports both exact fp32 / fp64 max-abs numerical parity and algorithmic speedup ratios.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import time

import torch

from particlestream import (
    MultiScaleRFFDeltaMemory,
    causal_decay_reset_scan,
    causal_decay_reset_scan_sequential,
    scan_hebbian_stream_memory,
    scan_hebbian_stream_memory_sequential,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(
    fn: Callable[[], object],
    device: torch.device,
    *,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    elapsed = time.perf_counter() - t0
    return (elapsed / float(iters)) * 1000.0


def _bench_primitive1_scan(device: torch.device, *, batch: int, channels: int, seq_lens: tuple[int, ...], warmup: int, iters: int) -> None:
    print(f"\n### Primitive 1A: `causal_decay_reset_scan` (B={batch}, C={channels}, device={device})")
    print("| Mode | T | Vectorized (ms) | Sequential (ms) | Speedup | fp32 max|diff| | fp64 max|diff| |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    gen = torch.Generator(device="cpu").manual_seed(0)
    for t_len in seq_lens:
        u32 = torch.randn((batch, t_len, channels), generator=gen, dtype=torch.float32).to(device)
        d32 = torch.linspace(0.50, 0.99, channels, dtype=torch.float32).to(device)
        rst = (torch.rand((batch, t_len), generator=gen) < 0.08).to(device)
        act = (torch.rand((batch, t_len), generator=gen) > 0.05).to(device)
        h0_32 = torch.randn((batch, channels), generator=gen, dtype=torch.float32).to(device)

        u64 = u32.double()
        d64 = d32.double()
        h0_64 = h0_32.double()

        # Forward parity & timing
        with torch.no_grad():
            s_vec32, f_vec32 = causal_decay_reset_scan(u32, d32, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True)
            s_seq32, f_seq32 = causal_decay_reset_scan_sequential(u32, d32, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True)
            err32 = max(
                float((s_vec32 - s_seq32).abs().max().item()),
                float((f_vec32 - f_seq32).abs().max().item()),
            )
            s_vec64, f_vec64 = causal_decay_reset_scan(u64, d64, episode_reset=rst, active_mask=act, init_state=h0_64, ema=True)
            s_seq64, f_seq64 = causal_decay_reset_scan_sequential(u64, d64, episode_reset=rst, active_mask=act, init_state=h0_64, ema=True)
            err64 = max(
                float((s_vec64 - s_seq64).abs().max().item()),
                float((f_vec64 - f_seq64).abs().max().item()),
            )

            ms_vec = _time_ms(
                lambda: causal_decay_reset_scan(u32, d32, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True),
                device,
                warmup=warmup,
                iters=iters,
            )
            ms_seq = _time_ms(
                lambda: causal_decay_reset_scan_sequential(u32, d32, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True),
                device,
                warmup=warmup,
                iters=iters,
            )
        print(f"| fwd | {t_len} | {ms_vec:.3f} | {ms_seq:.3f} | {ms_seq / max(ms_vec, 1e-9):.2f}x | {err32:.2e} | {err64:.2e} |")

        # Forward + backward parity & timing
        def _grad_diff(u_in: torch.Tensor, d_in: torch.Tensor, h0_in: torch.Tensor) -> float:
            u_v, d_v = u_in.detach().clone().requires_grad_(True), d_in.detach().clone().requires_grad_(True)
            sv, _ = causal_decay_reset_scan(u_v, d_v, episode_reset=rst, active_mask=act, init_state=h0_in, ema=True)
            sv.square().mean().backward()
            u_s, d_s = u_in.detach().clone().requires_grad_(True), d_in.detach().clone().requires_grad_(True)
            ss, _ = causal_decay_reset_scan_sequential(u_s, d_s, episode_reset=rst, active_mask=act, init_state=h0_in, ema=True)
            ss.square().mean().backward()
            assert u_v.grad is not None and u_s.grad is not None and d_v.grad is not None and d_s.grad is not None
            return max(
                float((u_v.grad - u_s.grad).abs().max().item()),
                float((d_v.grad - d_s.grad).abs().max().item()),
            )

        gerr32 = _grad_diff(u32, d32, h0_32)
        gerr64 = _grad_diff(u64, d64, h0_64)

        def _fwd_bwd_vec() -> None:
            uv = u32.detach().requires_grad_(True)
            dv = d32.detach().requires_grad_(True)
            sv, _ = causal_decay_reset_scan(uv, dv, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True)
            sv.square().mean().backward()

        def _fwd_bwd_seq() -> None:
            us = u32.detach().requires_grad_(True)
            ds = d32.detach().requires_grad_(True)
            ss, _ = causal_decay_reset_scan_sequential(us, ds, episode_reset=rst, active_mask=act, init_state=h0_32, ema=True)
            ss.square().mean().backward()

        ms_vec_bwd = _time_ms(_fwd_bwd_vec, device, warmup=warmup, iters=iters)
        ms_seq_bwd = _time_ms(_fwd_bwd_seq, device, warmup=warmup, iters=iters)
        print(f"| fwd+bwd | {t_len} | {ms_vec_bwd:.3f} | {ms_seq_bwd:.3f} | {ms_seq_bwd / max(ms_vec_bwd, 1e-9):.2f}x | {gerr32:.2e} | {gerr64:.2e} |")


def _bench_primitive1_hebbian(device: torch.device, *, batch: int, mem_dim: int, seq_lens: tuple[int, ...], warmup: int, iters: int) -> None:
    print(f"\n### Primitive 1B: `scan_hebbian_stream_memory` (B={batch}, d_mem={mem_dim}, device={device})")
    print("| Mode | T | Vectorized (ms) | Sequential (ms) | Speedup | fp32 max|diff| | fp64 max|diff| |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    gen = torch.Generator(device="cpu").manual_seed(1)
    for t_len in seq_lens:
        k32 = torch.tanh(torch.randn((batch, t_len, mem_dim), generator=gen, dtype=torch.float32)).to(device)
        v32 = torch.tanh(torch.randn((batch, t_len, mem_dim), generator=gen, dtype=torch.float32)).to(device)
        d32 = torch.linspace(0.50, 0.99, mem_dim, dtype=torch.float32).to(device)
        rst = (torch.rand((batch, t_len), generator=gen) < 0.08).to(device)
        act = (torch.rand((batch, t_len), generator=gen) > 0.05).to(device)

        k64, v64, d64 = k32.double(), v32.double(), d32.double()

        with torch.no_grad():
            c_v32, s_v32 = scan_hebbian_stream_memory(k32, v32, d32, active_mask=act, episode_reset=rst)
            c_s32, s_s32 = scan_hebbian_stream_memory_sequential(k32, v32, d32, active_mask=act, episode_reset=rst)
            err32 = max(
                float((c_v32 - c_s32).abs().max().item()),
                float((s_v32 - s_s32).abs().max().item()),
            )
            c_v64, s_v64 = scan_hebbian_stream_memory(k64, v64, d64, active_mask=act, episode_reset=rst)
            c_s64, s_s64 = scan_hebbian_stream_memory_sequential(k64, v64, d64, active_mask=act, episode_reset=rst)
            err64 = max(
                float((c_v64 - c_s64).abs().max().item()),
                float((s_v64 - s_s64).abs().max().item()),
            )

            ms_vec = _time_ms(
                lambda: scan_hebbian_stream_memory(k32, v32, d32, active_mask=act, episode_reset=rst),
                device,
                warmup=warmup,
                iters=iters,
            )
            ms_seq = _time_ms(
                lambda: scan_hebbian_stream_memory_sequential(k32, v32, d32, active_mask=act, episode_reset=rst),
                device,
                warmup=warmup,
                iters=iters,
            )
        print(f"| fwd | {t_len} | {ms_vec:.3f} | {ms_seq:.3f} | {ms_seq / max(ms_vec, 1e-9):.2f}x | {err32:.2e} | {err64:.2e} |")

        def _grad_diff(k_in: torch.Tensor, v_in: torch.Tensor, d_in: torch.Tensor) -> float:
            kv, vv = k_in.detach().clone().requires_grad_(True), v_in.detach().clone().requires_grad_(True)
            cv, _ = scan_hebbian_stream_memory(kv, vv, d_in, active_mask=act, episode_reset=rst)
            cv.square().mean().backward()
            ks, vs = k_in.detach().clone().requires_grad_(True), v_in.detach().clone().requires_grad_(True)
            cs, _ = scan_hebbian_stream_memory_sequential(ks, vs, d_in, active_mask=act, episode_reset=rst)
            cs.square().mean().backward()
            assert kv.grad is not None and ks.grad is not None and vv.grad is not None and vs.grad is not None
            return max(
                float((kv.grad - ks.grad).abs().max().item()),
                float((vv.grad - vs.grad).abs().max().item()),
            )

        gerr32 = _grad_diff(k32, v32, d32)
        gerr64 = _grad_diff(k64, v64, d64)

        def _fwd_bwd_vec() -> None:
            kv = k32.detach().requires_grad_(True)
            vv = v32.detach().requires_grad_(True)
            cv, _ = scan_hebbian_stream_memory(kv, vv, d32, active_mask=act, episode_reset=rst)
            cv.square().mean().backward()

        def _fwd_bwd_seq() -> None:
            ks = k32.detach().requires_grad_(True)
            vs = v32.detach().requires_grad_(True)
            cs, _ = scan_hebbian_stream_memory_sequential(ks, vs, d32, active_mask=act, episode_reset=rst)
            cs.square().mean().backward()

        ms_vec_bwd = _time_ms(_fwd_bwd_vec, device, warmup=warmup, iters=iters)
        ms_seq_bwd = _time_ms(_fwd_bwd_seq, device, warmup=warmup, iters=iters)
        print(f"| fwd+bwd | {t_len} | {ms_vec_bwd:.3f} | {ms_seq_bwd:.3f} | {ms_seq_bwd / max(ms_vec_bwd, 1e-9):.2f}x | {gerr32:.2e} | {gerr64:.2e} |")


def _bench_primitive2_rff(device: torch.device, *, batch: int, dim: int, d_k: int, seq_lens: tuple[int, ...], warmup: int, iters: int) -> None:
    print(f"\n### Primitive 2: `MultiScaleRFFDeltaMemory` (B={batch}, D={dim}, d_k={d_k}, k_wins=(2, 3), device={device})")
    print("| Mode | T | WY-Parallel / Fast (ms) | Sequential (ms) | Speedup | fp32 max|diff| | fp64 max|diff| |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=d_k, omega=5.0, gamma=0.999, seed=2026).to(device)
    gen = torch.Generator(device="cpu").manual_seed(2)

    for t_len in (1, *seq_lens):
        x32 = torch.randn((batch, t_len, dim), generator=gen, dtype=torch.float32).to(device) * 0.5
        rst = (torch.rand((batch, t_len), generator=gen) < 0.08).to(device)
        act = (torch.rand((batch, t_len), generator=gen) > 0.05).to(device)
        init32 = mem.init_state(batch, device=device, dtype=torch.float32)

        # Warm init state for T == 1 so the 4-op fast path exercises active write+read.
        if t_len == 1:
            warm_x = torch.randn((batch, 6, dim), generator=gen, dtype=torch.float32).to(device) * 0.5
            _, _, init32 = mem(warm_x)
            rst = torch.zeros((batch, 1), device=device, dtype=torch.bool)
            act = torch.ones((batch, 1), device=device, dtype=torch.bool)

        x64 = x32.double()
        init64 = init32.double()

        with torch.no_grad():
            r_v32, h_v32, s_v32 = mem(x32, active_mask=act, episode_reset=rst, init_state=init32)
            r_s32, h_s32, s_s32 = mem.forward_sequential(x32, active_mask=act, episode_reset=rst, init_state=init32)
            err32 = max(
                float((r_v32 - r_s32).abs().max().item()),
                float((h_v32 - h_s32).abs().max().item()),
                float((s_v32 - s_s32).abs().max().item()),
            )
            r_v64, h_v64, s_v64 = mem(x64, active_mask=act, episode_reset=rst, init_state=init64)
            r_s64, h_s64, s_s64 = mem.forward_sequential(x64, active_mask=act, episode_reset=rst, init_state=init64)
            err64 = max(
                float((r_v64 - r_s64).abs().max().item()),
                float((h_v64 - h_s64).abs().max().item()),
                float((s_v64 - s_s64).abs().max().item()),
            )

            mode_label = "T=1 fast" if t_len == 1 else "WY-parallel"
            ms_vec = _time_ms(
                lambda: mem(x32, active_mask=act, episode_reset=rst, init_state=init32),
                device,
                warmup=warmup,
                iters=iters,
            )
            ms_seq = _time_ms(
                lambda: mem.forward_sequential(x32, active_mask=act, episode_reset=rst, init_state=init32),
                device,
                warmup=warmup,
                iters=iters,
            )
        print(f"| {mode_label} | {t_len} | {ms_vec:.3f} | {ms_seq:.3f} | {ms_seq / max(ms_vec, 1e-9):.2f}x | {err32:.2e} | {err64:.2e} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ParticleStream causal memory primitives.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cpu-iters", type=int, default=5)
    parser.add_argument("--cpu-warmup", type=int, default=1)
    parser.add_argument("--cuda-iters", type=int, default=15)
    parser.add_argument("--cuda-warmup", type=int, default=3)
    args = parser.parse_args(argv)

    if args.device == "auto":
        devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        devices = [torch.device("cuda")]
    else:
        devices = [torch.device("cpu")]

    print("# ParticleStream Causal Memory Primitives Benchmark")
    print(f"- PyTorch: `{torch.__version__}` · CUDA available: `{torch.cuda.is_available()}`")
    if any(d.type == "cuda" for d in devices):
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"- CUDA device 0: `{gpu_name}` "
            "(note: wall-clock timings reflect shared GPU load if other jobs are running; "
            "numerical parity errors and algorithmic speedup ratios remain exact)."
        )

    for dev in devices:
        warmup = args.cuda_warmup if dev.type == "cuda" else args.cpu_warmup
        iters = args.cuda_iters if dev.type == "cuda" else args.cpu_iters
        _bench_primitive1_scan(dev, batch=args.batch, channels=64, seq_lens=(32, 64, 128), warmup=warmup, iters=iters)
        _bench_primitive1_hebbian(dev, batch=args.batch, mem_dim=32, seq_lens=(32, 64, 128), warmup=warmup, iters=iters)
        _bench_primitive2_rff(dev, batch=args.batch, dim=16, d_k=512, seq_lens=(16, 48, 96), warmup=warmup, iters=iters)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
