# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
GPU-side training throughput benchmark on synthetic data (no data loader): forward + backward + AdamW step.

    python bench/hardware/train_throughput.py                                   # default sweep for the L model
    python bench/hardware/train_throughput.py --n_layer 6 --n_embd 256 --n_head 8 --micro 6 24 48 --compile 0 1

Reports tokens/s, ms per optimizer step (at a fixed tokens-per-step budget) and peak memory.
--linear_attn '' hybrid4 --gdn_kernel torch fla: Gated DeltaNet layers (musicar/model/linear_attn.py) and their kernel.
--mem_cap_gb 64: cap the memory torch may use (a 64 GB H100 on an 80 GB card); --out FILE: one JSON line per config.
--profile: time per phase (forward / backward incl. checkpoint recompute / clip / optimizer) and the top CUDA kernels.
Steps carry NVTX ranges; for a timeline in Nsight Systems:
    nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi -o logs/prof/x python bench/hardware/train_throughput.py ... --profile
"""

import argparse
import os
import time
from contextlib import nullcontext

# same allocator setting as train.py (fewer fragmentation OOMs); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False to compare
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from musicar.training.fp8 import convert_fp8, refresh_fp8_weights
from musicar.training.profile import kernel_report
from musicar.model.gpt import GPT, MusicConfig

BACKENDS = {
    'default': None,
    'flash': SDPBackend.FLASH_ATTENTION,
    'efficient': SDPBackend.EFFICIENT_ATTENTION,
    'cudnn': SDPBackend.CUDNN_ATTENTION,
    'math': SDPBackend.MATH,
}


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--n_layer', type=int, default=12)
    p.add_argument('--n_embd', type=int, default=512)
    p.add_argument('--n_head', type=int, default=8)
    p.add_argument('--n_kv_head', type=int, default=0, help='GQA key / value heads (0 = n_head)')
    p.add_argument('--block', type=int, default=512)
    p.add_argument('--pos_emb', default='learned', choices=['learned', 'rope'])
    p.add_argument('--tokens_per_step', type=int, default=30720)
    p.add_argument('--micro', type=int, nargs='+', default=[6, 12, 30, 60])
    p.add_argument('--compile', type=int, nargs='+', default=[0, 1])
    p.add_argument('--attn', nargs='+', default=['default'], choices=list(BACKENDS))
    p.add_argument('--fp8', type=int, nargs='+', default=[0])
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--optim', default='adamw', choices=['adamw', 'muon', 'muon_bf16'])
    p.add_argument('--act_ckpt', type=int, nargs='+', default=[0], help='checkpointed blocks (-1 = all)')
    p.add_argument('--n_programs', type=int, default=0, help='129 = the multi-instrument model')
    p.add_argument('--norm', default='layernorm', choices=['layernorm', 'rmsnorm'])
    p.add_argument('--mlp', default='gelu', choices=['gelu', 'swiglu'])
    p.add_argument('--qk_norm', type=int, default=0)
    p.add_argument('--ckpt_save', default='', help="selective checkpointing: 'attn' | 'attn,mm' (model.act_ckpt_save)")
    p.add_argument('--fp8_recipe', default='tensorwise', choices=['tensorwise', 'rowwise', 'rowwise_with_gw_hp'])
    p.add_argument('--fp8_skip', default='', help="Linear name suffixes kept in bf16, e.g. 'attn.c_proj'")
    p.add_argument('--fp8_cache', type=int, default=0, help='cast each fp8 weight once per step (tensorwise)')
    p.add_argument('--compile_ns', type=int, default=0, help='Muon: compile the batched Newton-Schulz')
    p.add_argument('--linear_attn', nargs='+', default=[''], help="MusicConfig.linear_attn values, '' = full attention")
    p.add_argument('--gdn_kernel', nargs='+', default=['torch'], choices=['torch', 'fla'],
                   help='linear attention kernel (ignored without linear_attn)')
    p.add_argument('--profile', action='store_true', help='profile one config (first of each list): top CUDA kernels')
    p.add_argument('--profile_steps', type=int, default=2, help='steps timed per phase in --profile')
    p.add_argument('--mem_cap_gb', type=float, default=0, help='cap torch memory at this many GB (0 = whole GPU)')
    p.add_argument('--out', default='', help='append one JSON line per config to this file')
    return p.parse_args()


def bench(args, micro, compiled, attn, fp8, profile=False, act_ckpt=0, linear_attn='', gdn_kernel='torch'):
    import musicar.model.linear_attn as la
    la.KERNEL = gdn_kernel
    torch.manual_seed(0)
    cfg = MusicConfig(n_layer=args.n_layer, n_embd=args.n_embd, n_head=args.n_head, n_kv_head=args.n_kv_head,
                      block_size=args.block, pos_emb=args.pos_emb, dropout=0.0, label_smoothing=0.0,
                      n_programs=args.n_programs, norm=args.norm, mlp=args.mlp, qk_norm=bool(args.qk_norm), linear_attn=linear_attn)
    model = GPT(cfg).cuda()
    model.act_ckpt = act_ckpt
    model.act_ckpt_save = args.ckpt_save
    if fp8:  # only transformer matmuls; heads/embeddings stay bf16
        skip = ','.join(filter(None, [args.fp8_skip, 'attn.ab_proj' if linear_attn else '']))  # as train.py
        convert_fp8(model.transformer.h, args.fp8_recipe, skip, cache_weights=bool(args.fp8_cache))
        refresh_fp8_weights(model)
    if args.optim == 'adamw':
        from musicar.training.optim import build_adamw
        opt = build_adamw(model, 0.1, 6e-4, (0.9, 0.95), 'cuda')
    else:
        from musicar.training.optim import build_muon_optimizer
        opt = build_muon_optimizer(model, 0.1, 1e-3, (0.9, 0.95), 'cuda',
                                   momentum_dtype=torch.bfloat16 if args.optim == 'muon_bf16' else None,
                                   compile_ns=bool(args.compile_ns))
    fwd = torch.compile(model) if compiled else model
    accum = max(1, args.tokens_per_step // (micro * args.block))
    sizes = (cfg.pitch_size, cfg.velocity_size, cfg.duration_size, cfg.delta_time_size)
    X = tuple(torch.randint(0, s, (micro, args.block), device='cuda') for s in sizes)
    Y = tuple(torch.randint(0, s, (micro, args.block), device='cuda') for s in sizes)
    kw = {}
    if args.n_programs:
        kw['program'] = torch.randint(0, args.n_programs, (micro, args.block), device='cuda')
        Y = Y + (torch.randint(0, args.n_programs, (micro, args.block), device='cuda'),)
    backend = sdpa_kernel(BACKENDS[attn]) if BACKENDS[attn] is not None else nullcontext()

    phases = {}

    def phase(name, timed):
        """NVTX range; with timed=True also synchronize and add the wall time to phases[name]."""
        class Range:
            def __enter__(self):
                torch.cuda.nvtx.range_push(name)
                if timed:
                    torch.cuda.synchronize()
                    self.t = time.perf_counter()

            def __exit__(self, *exc):
                if timed:
                    torch.cuda.synchronize()
                    phases[name] = phases.get(name, 0.0) + time.perf_counter() - self.t
                torch.cuda.nvtx.range_pop()
        return Range()

    def step(timed=False):
        for _ in range(accum):
            with phase('forward', timed), torch.autocast('cuda', dtype=torch.bfloat16):
                _, loss = fwd(*X, targets=Y, **kw)
            with phase('backward', timed):
                (loss / accum).backward()
        with phase('clip', timed):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with phase('optimizer', timed):
            opt.step()
            opt.zero_grad(set_to_none=True)
            refresh_fp8_weights(model)

    with backend:
        for _ in range(3):  # warmup (+ compilation)
            step()
        torch.cuda.synchronize()
        if profile:
            for _ in range(args.profile_steps):
                step(timed=True)
            total = sum(phases.values())
            print(f'  time per step by phase ({args.profile_steps} steps, synchronized):')
            for name, t_ in phases.items():
                print(f'    {name:<12}{1000 * t_ / args.profile_steps:9.0f} ms {100 * t_ / total:6.1f}%')
            from torch.profiler import profile as prof, ProfilerActivity
            torch.cuda.profiler.start()  # capture range for nsys --capture-range=cudaProfilerApi
            with prof(activities=[ProfilerActivity.CUDA]) as pr:
                step()
                torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            print(kernel_report(pr.key_averages()))
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / args.steps
    tokens = accum * micro * args.block
    return tokens / dt, dt * 1000, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30


def record(args, n, **kw):
    """--out: one JSON line with the shape, the settings and the result of a config."""
    if not args.out:
        return
    import json
    keys = ('n_layer', 'n_embd', 'n_head', 'block', 'tokens_per_step', 'optim', 'fp8_recipe', 'ckpt_save', 'n_programs',
            'mem_cap_gb')
    rec = dict({k: getattr(args, k) for k in keys}, params=n, device=torch.cuda.get_device_name(), **kw)
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def main():
    args = parse_args()
    if args.mem_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_cap_gb * 2**30 / total))
    with torch.device('meta'):  # count only: no 7 GB fp32 copy of a 1.8B model on the CPU
        n = sum(p.numel() for p in GPT(MusicConfig(n_layer=args.n_layer, n_embd=args.n_embd, n_head=args.n_head,
                                                   n_kv_head=args.n_kv_head, mlp=args.mlp,
                                                   qk_norm=bool(args.qk_norm))).parameters())
    print(f"model {args.n_layer}L x {args.n_embd} ({n / 1e6:.1f}M), block {args.block} {args.pos_emb}, "
          f"{args.tokens_per_step:,} tokens/step, {torch.cuda.get_device_name()}")
    print(f"optimizer {args.optim}, n_programs {args.n_programs}")
    print(f"{'micro':>6}{'compile':>8}{'attn':>10}{'fp8':>5}{'ckpt':>5}{'linear':>9}{'kernel':>7}{'tok/s':>11}"
          f"{'ms/step':>9}{'peak GB':>9}{'resv GB':>9}")
    if args.profile:
        print(bench(args, args.micro[0], args.compile[0], args.attn[0], args.fp8[0], profile=True,
                    act_ckpt=args.act_ckpt[0], linear_attn=args.linear_attn[0], gdn_kernel=args.gdn_kernel[0]))
        return
    variants = [(la, k) for la in args.linear_attn for k in (args.gdn_kernel if la else ['torch'])]
    for fp8 in args.fp8:
        for attn in args.attn:
            for compiled in args.compile:
                for micro in args.micro:
                    for ck in args.act_ckpt:
                        for la, kernel in variants:
                            head = f"{micro:>6}{compiled:>8}{attn:>10}{fp8:>5}{ck:>5}{la or 'full':>9}{kernel:>7}"
                            cfg = dict(micro=micro, compile=compiled, attn=attn, fp8=fp8, act_ckpt=ck,
                                       linear_attn=la, kernel=kernel)
                            try:
                                tps, ms, mem, resv = bench(args, micro, compiled, attn, fp8, act_ckpt=ck,
                                                           linear_attn=la, gdn_kernel=kernel)
                                print(f"{head}{tps:>11,.0f}{ms:>9.0f}{mem:>9.2f}{resv:>9.2f}", flush=True)
                                record(args, n, **cfg, tok_s=tps, ms_step=ms, peak_gb=mem, reserved_gb=resv)
                            except Exception as e:  # OOM, unsupported backend, ...
                                msg = f'{type(e).__name__}: {str(e).splitlines()[0][:70]}'
                                print(f"{head}   failed: {msg}", flush=True)
                                record(args, n, **cfg, error=msg)
                            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
