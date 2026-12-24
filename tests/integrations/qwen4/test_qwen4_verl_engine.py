# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Qwen4-35B-A3B full-parameter ``rlkernel`` verl engine (QW4-50)."""

from __future__ import annotations

import os
import socket
import types
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.integrations.qwen4.qwen4_model_adapter import (
    Qwen4ModelConfig,
    Qwen4OperatorRegistry,
    Qwen4ReplayState,
    Qwen4TrainingModel,
    is_frozen_ple_param_name,
)
from rl_engine.integrations.qwen4.verl_engine import (
    Qwen4RlkActorConfig,
    Qwen4RlkEngineConfig,
    Qwen4RlkernelEngine,
    _rank_ordered_fp32_reduce,
)


def _small_config() -> Qwen4ModelConfig:
    return Qwen4ModelConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        hc_lowrank=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mrope_section=(1, 1, 0),
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        ple_num_shards=2,
        ple_rows_per_shard=64,
        ple_head_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )


def _make_batch(
    lens, vocab, seed, temperature=0.8, max_tokens=1024, *, replay=None, record=False, entropy=False
):
    gen = torch.Generator().manual_seed(seed)
    ids = [torch.randint(vocab, (n,), generator=gen, dtype=torch.long) for n in lens]
    pos = [torch.arange(n, dtype=torch.long) for n in lens]
    mask = [(torch.arange(n) >= n // 2).to(torch.int64) for n in lens]
    td = {
        "input_ids": torch.nested.as_nested_tensor(ids, layout=torch.jagged),
        "position_ids": torch.nested.as_nested_tensor(pos, layout=torch.jagged),
        "loss_mask": torch.nested.as_nested_tensor(mask, layout=torch.jagged),
        "use_dynamic_bsz": True,
        "max_token_len_per_gpu": max_tokens,
        "use_remove_padding": True,
        "calculate_entropy": entropy,
        "record_replay": record,
        "temperature": (
            torch.tensor(temperature, dtype=torch.float32)
            if isinstance(temperature, list)
            else temperature
        ),
    }
    if replay is not None:
        td["replay"] = replay
    return td, ids


def _loss_fn(model_output, data, dp_group=None):
    lp = model_output["log_probs"].values()
    mask = data["loss_mask"].values().to(lp.dtype)
    loss = -(lp * mask).sum() / max(1.0, float(data["batch_num_tokens"])) * float(data["dp_size"])
    return loss, {}


def _make_engine(
    *,
    strict_mode: bool = False,
    kv_fp4: bool = True,
    recompute: bool = False,
    ple_frozen: bool = True,
    seed: int = 7,
) -> Qwen4RlkernelEngine:
    cfg = Qwen4RlkEngineConfig(
        kv_fp4=kv_fp4,
        activation_recompute=recompute,
        strict_mode=strict_mode,
        ple_frozen=ple_frozen,
        seed=seed,
    )
    eng = Qwen4RlkernelEngine(
        model_config=types.SimpleNamespace(path="synthetic", local_path="synthetic"),
        engine_config=cfg,
        optimizer_config=types.SimpleNamespace(
            lr=1e-3, weight_decay=0.0, clip_grad=1.0, total_training_steps=4
        ),
    )
    eng.initialize(qwen4_model_config=_small_config())
    return eng


def test_hydra_yaml_layout_and_targets():
    root = (
        Path(__file__).resolve().parents[3] / "rl_engine" / "integrations" / "qwen4" / "verl_config"
    )
    expected = [
        "__init__.py",
        "model_engine/rlkernel.yaml",
        "engine/rlkernel.yaml",
        "actor/rlkernel_actor.yaml",
        "ref/rlkernel_ref.yaml",
        "critic/rlkernel_critic.yaml",
    ]
    for rel in expected:
        assert (root / rel).is_file(), f"missing Hydra config file: {rel}"

    eng_yaml = yaml.safe_load((root / "engine/rlkernel.yaml").read_text())
    assert eng_yaml["_target_"] == "rl_engine.integrations.qwen4.verl_engine.Qwen4RlkEngineConfig"
    assert eng_yaml["strategy"] == "rlkernel"
    assert eng_yaml["full_param"] is True
    assert eng_yaml["ple_frozen"] is True
    assert eng_yaml["enable_r3_replay"] is True
    assert eng_yaml["enable_qsa_replay"] is True

    actor_yaml = yaml.safe_load((root / "actor/rlkernel_actor.yaml").read_text())
    assert actor_yaml["_target_"] == "rl_engine.integrations.qwen4.verl_engine.Qwen4RlkActorConfig"


def test_config_rejects_unfrozen_ple_and_strict_kv_fp4_off():
    with pytest.raises(ValueError, match="ple_frozen"):
        Qwen4RlkEngineConfig(ple_frozen=False)

    with pytest.raises(ValueError, match="full_param"):
        Qwen4RlkEngineConfig(full_param=False)

    # strict_mode with missing WS1 providers fails closed in registry.
    with pytest.raises(RuntimeError, match="strict_mode=True"):
        Qwen4OperatorRegistry(strict_mode=True)

    # Low-precision mismatch rejected by QW4-05 Endpoint validation.
    with pytest.raises(ContractResolveError):
        Qwen4RlkEngineConfig(gdn_state_dtype="invalid_dtype")

    actor_cfg = Qwen4RlkActorConfig()
    assert actor_cfg.strategy == "rlkernel"
    assert actor_cfg.engine is actor_cfg.rlkernel


def test_batch_invariance_and_per_sample_temperatures():
    eng = _make_engine(kv_fp4=True)
    assert eng.model is not None
    lens = [9, 13, 7]
    td_one, ids = _make_batch(
        lens, eng.model.config.vocab_size, 11, temperature=0.8, max_tokens=1024, entropy=True
    )
    td_many, _ = _make_batch(lens, eng.model.config.vocab_size, 11, temperature=0.8, max_tokens=12)

    with eng.eval_mode():
        lp_one = list(eng.infer_batch(td_one)["model_output"]["log_probs"].unbind())
        lp_many = list(eng.infer_batch(td_many)["model_output"]["log_probs"].unbind())

    for a, b in zip(lp_one, lp_many, strict=True):
        assert torch.equal(a[:-1].view(torch.int32), b[:-1].view(torch.int32))

    # Single-sequence equivalence
    with torch.no_grad():
        for x, packed in zip(ids, lp_one, strict=True):
            xg = x.to(eng.device)
            h, _ = eng.model.forward_batch(
                xg, [xg.numel()], torch.arange(xg.numel(), device=eng.device)
            )
            solo = eng.model.selected_logprob(h, torch.roll(xg, -1), 0.8)[0]
            assert torch.equal(solo[:-1].view(torch.int32), packed[:-1].view(torch.int32))

    # Per-sample temperatures
    temps = [0.6, 1.0, 1.4]
    td_t, _ = _make_batch(lens, eng.model.config.vocab_size, 11, temperature=temps, max_tokens=1024)
    with eng.eval_mode():
        lp_t = list(eng.infer_batch(td_t)["model_output"]["log_probs"].unbind())
    with torch.no_grad():
        for x, t, packed in zip(ids, temps, lp_t, strict=True):
            xg = x.to(eng.device)
            h, _ = eng.model.forward_batch(
                xg, [xg.numel()], torch.arange(xg.numel(), device=eng.device)
            )
            solo = eng.model.selected_logprob(h, torch.roll(xg, -1), t)[0]
            assert torch.equal(solo[:-1].view(torch.int32), packed[:-1].view(torch.int32))


def test_r3_and_qsa_replay_determinism_and_drift_detection():
    eng = _make_engine(kv_fp4=True)
    assert eng.model is not None
    lens = [12, 8]
    # Scale expert & HC mixer weights so a flipped route isn't rounded away at BF16 ULP.
    with torch.no_grad():
        for layer in eng.model.model.language_model.layers:
            layer.mlp.experts.down_proj.mul_(10.0)
            layer.attn_hyper_connection.input_mix_weight_down.weight.mul_(4.0)
            layer.attn_hyper_connection.input_mix_weight_up.weight.mul_(4.0)
            layer.mlp_hyper_connection.input_mix_weight_down.weight.mul_(4.0)
            layer.mlp_hyper_connection.input_mix_weight_up.weight.mul_(4.0)
        eng.model.model.language_model.hyper_connection_mixer.input_mix_weight_down.weight.mul_(4.0)
        eng.model.model.language_model.hyper_connection_mixer.input_mix_weight_up.weight.mul_(4.0)

    td, _ = _make_batch(lens, eng.model.config.vocab_size, 21, record=True)
    with eng.eval_mode():
        base_lp = list(eng.infer_batch(td)["model_output"]["log_probs"].unbind())
    replay = eng.last_replay
    assert replay is not None
    assert len(replay.r3_routes) == 4
    assert 3 in replay.qsa_selected_blocks
    assert len(replay.route_hashes) == 4

    # Exact replay reproduces bitwise identical finite logprobs.
    td_rep, _ = _make_batch(lens, eng.model.config.vocab_size, 21, replay=replay)
    with eng.eval_mode():
        rep_lp = list(eng.infer_batch(td_rep)["model_output"]["log_probs"].unbind())
    for a, b in zip(base_lp, rep_lp, strict=True):
        assert torch.isfinite(a[:-1]).all()
        assert torch.isfinite(b[:-1]).all()
        assert torch.equal(a[:-1].view(torch.int32), b[:-1].view(torch.int32))

    # Perturbing R3 routes across layers changes logprobs (drift detection works).
    perturbed_routes = {
        k: (v + 1) % eng.model.config.num_experts for k, v in replay.r3_routes.items()
    }
    bad_replay = Qwen4ReplayState(
        r3_routes=perturbed_routes,
        qsa_selected_blocks=replay.qsa_selected_blocks,
        weight_version=replay.weight_version,
    )
    td_bad, _ = _make_batch(lens, eng.model.config.vocab_size, 21, replay=bad_replay)
    with eng.eval_mode():
        bad_lp = list(eng.infer_batch(td_bad)["model_output"]["log_probs"].unbind())
    assert any(not torch.equal(a[:-1], b[:-1]) for a, b in zip(base_lp, bad_lp, strict=True))


def test_frozen_ple_export_skip_and_checkpoint_tamper_rejection(tmp_path: Path):
    eng = _make_engine(kv_fp4=True)
    assert eng.model is not None
    ple_sha_before = eng.model.ple_bytes_sha256()
    ple_names = eng.model.frozen_ple_param_names()
    assert len(ple_names) > 0

    td, _ = _make_batch([8, 10], eng.model.config.vocab_size, 33, max_tokens=10)
    with eng.train_mode():
        out = eng.train_batch(td, _loss_fn)
    assert out["weight_version"] == 1
    assert eng.model.ple_bytes_sha256() == ple_sha_before
    for name, p in eng.model.named_parameters():
        if is_frozen_ple_param_name(name):
            assert p.grad is None

    # Export streams trainable BF16 tensors and skips every frozen PLE parameter.
    gen, meta = eng.get_per_tensor_param()
    exported = list(gen)
    assert len(exported) == len(eng.trainable_named)
    assert all(not is_frozen_ple_param_name(n) for n, _ in exported)
    assert set(meta["skipped_ple_names"]) == set(ple_names)
    assert meta["ple_sha256"] == ple_sha_before

    # Checkpoint round-trip matches bitwise.
    ckpt_dir = str(tmp_path / "ckpt")
    eng.save_checkpoint(ckpt_dir, global_step=1)
    with eng.eval_mode():
        want_lp = list(eng.infer_batch(td)["model_output"]["log_probs"].unbind())

    eng2 = _make_engine(kv_fp4=True)
    eng2.load_checkpoint(ckpt_dir)
    assert eng2.weight_version == 1
    with eng2.eval_mode():
        got_lp = list(eng2.infer_batch(td)["model_output"]["log_probs"].unbind())
    for a, b in zip(want_lp, got_lp, strict=True):
        assert torch.equal(a[:-1].view(torch.int32), b[:-1].view(torch.int32))

    # Tampering with frozen PLE bytes causes load_checkpoint to fail closed.
    eng3 = _make_engine(kv_fp4=True)
    assert eng3.model is not None
    with torch.no_grad():
        for name, p in eng3.model.named_parameters():
            if is_frozen_ple_param_name(name) and p.dtype == torch.bfloat16:
                p.add_(1.0)
                break
    with pytest.raises(ValueError, match="frozen PLE SHA256 mismatch"):
        eng3.load_checkpoint(ckpt_dir)


def test_activation_recompute_and_cpu_offload_parity():
    eng_base = _make_engine(recompute=False, seed=19)
    eng_rc = _make_engine(recompute=True, seed=19)
    assert eng_base.model is not None
    td, _ = _make_batch([9, 11], eng_base.model.config.vocab_size, 44, max_tokens=12)

    with eng_base.train_mode():
        r_base = eng_base.train_batch(td, _loss_fn)
    with eng_rc.train_mode():
        r_rc = eng_rc.train_batch(td, _loss_fn)
    assert abs(r_base["grad_norm"] - r_rc["grad_norm"]) <= 1e-4 * max(1.0, abs(r_base["grad_norm"]))

    # Round-trip CPU offload/restore on current device.
    dev = eng_base.device
    with eng_base.eval_mode():
        lp_before = list(eng_base.infer_batch(td)["model_output"]["log_probs"].unbind())
    eng_base.to("cpu", model=True, optimizer=True, grad=True)
    eng_base.to(dev, model=True, optimizer=True, grad=True)
    with eng_base.eval_mode():
        lp_after = list(eng_base.infer_batch(td)["model_output"]["log_probs"].unbind())
    for a, b in zip(lp_before, lp_after, strict=True):
        assert torch.equal(a[:-1].view(torch.int32), b[:-1].view(torch.int32))


def test_entropy_disallowed_during_training():
    eng = _make_engine()
    assert eng.model is not None
    td, _ = _make_batch([8, 6], eng.model.config.vocab_size, 55, entropy=True)
    with pytest.raises(NotImplementedError, match="entropy"):
        with eng.train_mode():
            eng.train_batch(td, _loss_fn)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_ep2_worker(rank: int, world_size: int, port: int, results_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # Force CPU model execution for Gloo test.
        mc = _small_config()
        ep_grp = dist.new_group([0, 1])
        m_ep = Qwen4TrainingModel(mc, ep_group=ep_grp, ep_size=2, ep_rank=rank, seed=7)
        m_ref = Qwen4TrainingModel(mc, ep_group=None, ep_size=1, ep_rank=0, seed=7)

        # Verify rank-ascending FP32 reduction matches exact sequential sum.
        local = torch.full((4,), float(rank + 1) * 1.25, dtype=torch.float32)
        reduced = _rank_ordered_fp32_reduce(local, ep_grp, average=True)
        assert torch.equal(reduced, torch.full((4,), 1.875, dtype=torch.float32))

        lens = [6, 5] if rank == 0 else [7, 4]
        gen = torch.Generator().manual_seed(300 + rank)
        ids = torch.randint(mc.vocab_size, (sum(lens),), generator=gen, dtype=torch.long)
        pos = torch.cat([torch.arange(n, dtype=torch.long) for n in lens])

        with torch.no_grad():
            h_ep, _ = m_ep.forward_batch(ids, lens, pos, kv_fp4=True)
            lp_ep, _ = m_ep.selected_logprob(h_ep, torch.roll(ids, -1), 0.8)
            h_ref, _ = m_ref.forward_batch(ids, lens, pos, kv_fp4=True)
            lp_ref, _ = m_ref.selected_logprob(h_ref, torch.roll(ids, -1), 0.8)

        assert torch.equal(lp_ep.view(torch.int32), lp_ref.view(torch.int32))
        if rank == 0:
            Path(results_file).write_text("OK")
    finally:
        dist.destroy_process_group()


def test_gloo_ep2_bitwise_parity_and_rank_ordered_reduce(tmp_path: Path):
    port = _pick_free_port()
    rf = str(tmp_path / "ep2_ok.txt")
    mp.spawn(_gloo_ep2_worker, args=(2, port, rf), nprocs=2, join=True)
    assert Path(rf).read_text() == "OK"
