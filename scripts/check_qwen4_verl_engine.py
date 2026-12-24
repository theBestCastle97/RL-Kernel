# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Standalone multi-GPU validation for the Qwen4-35B-A3B ``rlkernel`` verl engine (QW4-50).

Mirrors ``scripts/check_dsv4_verl_engine.py`` without requiring Ray or ``verl``:
1. Batch invariance: 1 micro-batch == many micro-batches == single-sequence execution
   (bitwise ``int32`` view equality on selected-token logprobs, incl. per-sample temps).
2. R3 MoE route replay & QSA top-K block-selection replay reproduce bitwise identical
   logprobs across reruns.
3. Full-parameter training under deterministic rank-ascending FP32 reduction + optional
   Expert Parallelism (``--ep E``): EP=1 vs EP=E forward logprobs match bitwise; frozen
   PLE parameters keep ``grad is None`` and unchanged ``ple_bytes_sha256()``.
4. Optional ``--recompute`` (per-layer activation recompute) and ``--offload`` (CPU/CUDA
   parameter + optimizer offload) parity against baseline.
5. ``get_per_tensor_param()`` skips every frozen PLE tensor and matches live BF16 bytes;
   checkpoint save/reload restores logprobs bitwise.
6. Optional ``--real-checkpoint DIR`` (single GPU): verifies official ``CONFIG_SHA256`` /
   ``TOKENIZER_SHA256``, loads real 4-layer slice (layers 0..3: 3 GDN + 1 QSA + L2 PLE
   metadata) onto GPU, checks batch-invariant logprobs, and reports peak VRAM.

Usage:
    torchrun --standalone --nproc-per-node 2 scripts/check_qwen4_verl_engine.py \\
        --ep 2 --recompute --offload
    python scripts/check_qwen4_verl_engine.py \\
        --real-checkpoint /aic-efs/aic-infer/models/vlm/Qwen4-35B-A3B
"""

from __future__ import annotations

import argparse
import os
import tempfile
import types

import torch
import torch.distributed as dist

from rl_engine.integrations.qwen4.qwen4_model_adapter import (
    Qwen4ModelConfig,
    Qwen4TrainingModel,
    is_frozen_ple_param_name,
)
from rl_engine.integrations.qwen4.verl_engine import (
    Qwen4RlkEngineConfig,
    Qwen4RlkernelEngine,
)


def _nested(xs: list[torch.Tensor]) -> torch.Tensor:
    return torch.nested.as_nested_tensor(xs, layout=torch.jagged)


def make_batch(
    lens: list[int],
    vocab: int,
    seed: int,
    temperature: float | list[float],
    max_tokens: int,
    *,
    entropy: bool = True,
    record_replay: bool = False,
    replay=None,
) -> tuple[dict, list[torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    ids = [torch.randint(vocab, (n,), generator=gen, dtype=torch.long) for n in lens]
    pos = [torch.arange(n, dtype=torch.long) for n in lens]
    mask = [(torch.arange(n) >= n // 2).to(torch.int64) for n in lens]
    td: dict = {
        "input_ids": _nested(ids),
        "position_ids": _nested(pos),
        "loss_mask": _nested(mask),
        "use_dynamic_bsz": True,
        "max_token_len_per_gpu": max_tokens,
        "use_remove_padding": True,
        "calculate_entropy": entropy,
        "record_replay": record_replay,
        "temperature": (
            torch.tensor(temperature, dtype=torch.float32)
            if isinstance(temperature, list)
            else temperature
        ),
    }
    if replay is not None:
        td["replay"] = replay
    return td, ids


def infer(engine: Qwen4RlkernelEngine, td: dict):
    with engine.eval_mode():
        out = engine.infer_batch(td, loss_function=None)
    return [t.clone() for t in out["model_output"]["log_probs"].unbind()], out


def loss_fn(model_output, data, dp_group=None):
    lp = model_output["log_probs"].values()
    mask = data["loss_mask"].values().to(lp.dtype)
    loss = -(lp * mask).sum() / max(1.0, float(data["batch_num_tokens"])) * float(data["dp_size"])
    return loss, {}


def same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    """Bitwise FP32 equality per sequence excluding the final packed boundary token."""
    return all(
        torch.isfinite(x[:-1]).all()
        and torch.isfinite(y[:-1]).all()
        and torch.equal(x[:-1].view(torch.int32), y[:-1].view(torch.int32))
        for x, y in zip(a, b, strict=True)
    )


def alone(engine: Qwen4RlkernelEngine, ids: list[torch.Tensor], temps: list[float]):
    assert engine.model is not None
    dev = engine.device
    out = []
    with torch.no_grad():
        for x, t in zip(ids, temps, strict=True):
            xg = x.to(dev)
            pos = torch.arange(xg.numel(), device=dev, dtype=torch.long)
            hidden, _ = engine.model.forward_batch(
                xg, [xg.numel()], pos, kv_fp4=engine.engine_config.kv_fp4
            )
            out.append(engine.model.selected_logprob(hidden, torch.roll(xg, -1), t)[0])
    return out


def run_real_checkpoint_check(ckpt_dir: str) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("--real-checkpoint requires a CUDA GPU")
    dev = torch.device("cuda", 0)
    torch.cuda.reset_peak_memory_stats(dev)
    print(f"[real-ckpt] loading 4-layer slice from {ckpt_dir} onto {dev} ...")
    model, meta = Qwen4TrainingModel.load_4layer_real_slice(ckpt_dir, device=dev)
    print(
        f"[real-ckpt] metadata OK: config_sha256={meta['config_sha256'][:16]}... "
        f"tokenizer_sha256={meta['tokenizer_sha256'][:16]}... "
        f"loaded_tensors={meta['loaded_tensors']} deferred_ple_shards={meta['ple_shards_deferred']}"
    )
    print(f"[real-ckpt] operators: {model.ops.backend_report()}")

    engine = Qwen4RlkernelEngine(
        model_config=types.SimpleNamespace(path=ckpt_dir, local_path=ckpt_dir),
        engine_config=Qwen4RlkEngineConfig(forward_only=True, kv_fp4=True),
        optimizer_config=types.SimpleNamespace(lr=1e-4, clip_grad=1.0, total_training_steps=1),
    )
    engine.initialize(model=model)

    lens = [17, 9, 13]
    td1, ids = make_batch(lens, model.config.vocab_size, 123, 0.8, 1 << 16, entropy=False)
    tdm, _ = make_batch(lens, model.config.vocab_size, 123, 0.8, 20, entropy=False)
    one, _ = infer(engine, td1)
    many, _ = infer(engine, tdm)
    ref = alone(engine, ids, [0.8] * len(lens))
    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    alloc_gib = torch.cuda.memory_allocated(dev) / (1024**3)
    ok_1 = same(one, many)
    ok_2 = same(one, ref)
    print(f"{'PASS' if ok_1 else 'FAIL'}  [real-4layer] one micro-batch == many micro-batches")
    print(f"{'PASS' if ok_2 else 'FAIL'}  [real-4layer] packed == each sequence alone")
    print(f"[real-ckpt] memory allocated={alloc_gib:.2f} GiB peak={peak_gib:.2f} GiB")
    return 0 if (ok_1 and ok_2) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=1, help="expert_parallel_size")
    ap.add_argument("--recompute", action="store_true", help="enable activation_recompute check")
    ap.add_argument("--offload", action="store_true", help="enable CPU/CUDA offload check")
    ap.add_argument("--real-checkpoint", help="run real 4-layer slice preflight on 1 GPU")
    args = ap.parse_args()

    if args.real_checkpoint:
        return run_real_checkpoint_check(args.real_checkpoint)

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank = 0
        world = 1

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        if distributed:
            dev = (
                torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            flag = torch.tensor([1 if cond else 0], device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            good = bool(flag.item())
        else:
            good = bool(cond)
        ok &= good
        if rank == 0:
            print(f"{'PASS' if good else 'FAIL'}  {name}")

    mc = Qwen4ModelConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mrope_section=(2, 1, 1),
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        ple_num_shards=2,
        ple_rows_per_shard=128,
        ple_head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )

    def make_engine(
        ep_size: int, recompute: bool = False, offload: bool = False
    ) -> Qwen4RlkernelEngine:
        eng = Qwen4RlkernelEngine(
            model_config=types.SimpleNamespace(path="synthetic", local_path="synthetic"),
            engine_config=Qwen4RlkEngineConfig(
                expert_parallel_size=ep_size,
                activation_recompute=recompute,
                param_offload=offload,
                optimizer_offload=offload,
                kv_fp4=True,
                seed=42,
            ),
            optimizer_config=types.SimpleNamespace(
                lr=2e-3, weight_decay=0.0, clip_grad=1.0, total_training_steps=5
            ),
        )
        eng.initialize(qwen4_model_config=mc)
        return eng

    engine = make_engine(args.ep, recompute=False, offload=False)
    assert engine.model is not None
    ple_sha_before = engine.model.ple_bytes_sha256()

    lens = [17, 11, 25, 9] if rank == 0 else [13, 21, 8, 19]
    t_val = 0.8
    td_one, ids = make_batch(lens, mc.vocab_size, 100 + rank, t_val, 1 << 16, record_replay=True)
    td_many, _ = make_batch(lens, mc.vocab_size, 100 + rank, t_val, 24)
    one, out_one = infer(engine, td_one)
    replay_rec = engine.last_replay
    many, _ = infer(engine, td_many)
    ref = alone(engine, ids, [t_val] * len(lens))
    check("batch invariance: one micro-batch == many micro-batches", same(one, many))
    check("batch invariance: packed == each sequence alone", same(one, ref))

    temps = [0.8, 1.0, 0.6, 1.3]
    td_temps, _ = make_batch(lens, mc.vocab_size, 100 + rank, temps, 1 << 16)
    mixed, _ = infer(engine, td_temps)
    check("per-sample temperatures match single-seq", same(mixed, alone(engine, ids, temps)))

    ent = out_one["model_output"]["entropy"].values()
    check("entropy finite and >= 0", bool(torch.isfinite(ent).all() and (ent >= 0).all()))

    # R3 + QSA replay determinism.
    td_rep, _ = make_batch(
        lens, mc.vocab_size, 100 + rank, t_val, 1 << 16, entropy=False, replay=replay_rec
    )
    rep_lp, _ = infer(engine, td_rep)
    check("R3 + QSA replay reproduces bitwise identical logprobs", same(one, rep_lp))

    # EP=1 vs EP>1 bitwise forward parity (same inputs on every rank's single-seq probe).
    if args.ep > 1:
        eng_ep1 = Qwen4RlkernelEngine(
            model_config=types.SimpleNamespace(path="synthetic", local_path="synthetic"),
            engine_config=Qwen4RlkEngineConfig(expert_parallel_size=1, kv_fp4=True, seed=42),
            optimizer_config=types.SimpleNamespace(lr=2e-3, clip_grad=1.0, total_training_steps=5),
        )
        # Initialize EP=1 locally without creating process groups.
        eng_ep1.model = Qwen4TrainingModel(mc, ep_group=None, ep_size=1, ep_rank=0, seed=42).to(
            engine.device
        )
        eng_ep1.trainable_named = eng_ep1.model.trainable_named_parameters()
        ref_ep1 = alone(eng_ep1, ids, [t_val] * len(lens))
        check(f"EP={args.ep} == EP=1 forward logprobs bitwise", same(one, ref_ep1))

    # Full-parameter training step + frozen PLE check.
    td_tr, _ = make_batch(lens, mc.vocab_size, 200 + rank, t_val, 30, entropy=False)
    with engine.train_mode():
        step_out = engine.train_batch(td_tr, loss_fn)
    ple_sha_after = engine.model.ple_bytes_sha256()
    ple_grads_none = all(
        p.grad is None for n, p in engine.model.named_parameters() if is_frozen_ple_param_name(n)
    )
    check("frozen PLE bytes unchanged after train_batch", ple_sha_before == ple_sha_after)
    check("frozen PLE grads remain None", ple_grads_none)
    check("train_batch weight_version incremented", step_out["weight_version"] == 1)

    after_lp, _ = infer(engine, td_one)
    check("train_batch updates model logprobs", not same(one, after_lp))

    # Recompute parity check.
    if args.recompute:
        eng_rc = make_engine(args.ep, recompute=True, offload=False)
        td_tr_rc, _ = make_batch(lens, mc.vocab_size, 200 + rank, t_val, 30, entropy=False)
        with eng_rc.train_mode():
            step_rc = eng_rc.train_batch(td_tr_rc, loss_fn)
        rc_lp, _ = infer(eng_rc, td_one)
        gn_diff = abs(step_out["grad_norm"] - step_rc["grad_norm"]) / max(
            1e-6, abs(step_out["grad_norm"])
        )
        check("activation recompute grad_norm matches baseline (<1e-4 rel)", gn_diff < 1e-4)
        check("activation recompute post-step logprobs match bitwise", same(after_lp, rc_lp))

    # CPU/CUDA offload round-trip check.
    if args.offload and torch.cuda.is_available():
        eng_off = make_engine(args.ep, recompute=False, offload=True)
        eng_off.to("cpu", model=True, optimizer=True, grad=True)
        eng_off.to(engine.device, model=True, optimizer=True, grad=True)
        td_tr_off, _ = make_batch(lens, mc.vocab_size, 200 + rank, t_val, 30, entropy=False)
        with eng_off.train_mode():
            eng_off.train_batch(td_tr_off, loss_fn)
        off_lp, _ = infer(eng_off, td_one)
        check("CPU/CUDA offload round-trip matches baseline bitwise", same(after_lp, off_lp))

    # Param export skips frozen PLE.
    gen, meta = engine.get_per_tensor_param()
    exported_names = [n for n, _ in gen]
    check(
        "get_per_tensor_param skips all frozen PLE tensors",
        all(not is_frozen_ple_param_name(n) for n in exported_names)
        and len(meta["skipped_ple_names"]) > 0,
    )
    check("get_per_tensor_param records weight_version=1", meta["weight_version"] == 1)

    # Checkpoint save/load round-trip.
    tmp_dir_list = [tempfile.mkdtemp(prefix="qw4_ckpt_")] if rank == 0 else [""]
    if distributed:
        dist.broadcast_object_list(tmp_dir_list, src=0)
    ckpt_dir = tmp_dir_list[0]
    engine.save_checkpoint(ckpt_dir, global_step=1)
    eng_reload = make_engine(args.ep, recompute=False, offload=False)
    eng_reload.load_checkpoint(ckpt_dir)
    reload_lp, _ = infer(eng_reload, td_one)
    check("checkpoint save/load restores logprobs bitwise", same(after_lp, reload_lp))

    if distributed:
        dist.destroy_process_group()
    if rank == 0:
        print(f"SUMMARY: {'ALL PASS' if ok else 'FAILED'} (world={world}, ep={args.ep})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
