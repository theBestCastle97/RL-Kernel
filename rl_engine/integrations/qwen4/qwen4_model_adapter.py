# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B full-parameter training model adapter for ``verl`` ``rlkernel`` (QW4-50).

Binds merged strict Qwen4 operators from ``test-qwen4-35b-a3b``:
- QW4-10: ``ple_ngram_hash`` (``rl_engine.models.qwen4.ple``)
- QW4-12: ``hc_combine_norm`` (``rl_engine.models.qwen4.hc``)
- QW4-20: interleaved partial mRoPE (CUDA ``mrope_cuda`` when ``_C`` is built, else
  exact FP32 ``NativeMRoPEOp``)
- QW4-21: NVFP4 K/V round-trip + identity STE (CUDA ``nvfp4_kv_roundtrip_cuda`` when
  ``_C`` is built, else exact ``nvfp4_kv_roundtrip`` reference)
- QW4-23: QSA top-512 block selection (``qsa_select_blocks_packed``)

Exposes pluggable provider hooks for in-flight WS1 kernels (GDN chunked forward,
QSA sparse attention, softmax top-8 router, BF16 grouped SwiGLU MoE) with deterministic
FP32-accumulated PyTorch reference implementations for bring-up and fail-closed
``strict_mode=True`` rejection when a strict backend is required but missing.

Checkpoint tensor layout verified against ``Qwen/Qwen4-35B-A3B``:
- ``model.language_model.embed_tokens.weight``: ``[248320, 2048]`` BF16
- ``lm_head.weight``: ``[248320, 2048]`` BF16 (untied)
- ``model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,
  input_mix_weight_up}.weight``
- ``model.language_model.layers.{i}.{attn,mlp}_hyper_connection.{hc_norm,
  input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight``
- ``model.language_model.layers.{i}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,
  in_proj_b,conv1d,A_log,dt_bias,norm,out_proj}``
- ``model.language_model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,
  k_norm,indexer.{index_qk_proj,q_layernorm,k_layernorm}}``
- ``model.language_model.layers.{i}.mlp.{gate,experts.{gate_up_proj,down_proj},
  shared_expert.{gate_proj,up_proj,down_proj},shared_expert_gate}``
- PLE at 0-based layer index ``1`` (``config.text_config.ple_layer_ids == [2]``):
  ``model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_<n>.weight``
  (128 frozen BF16 shards)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.models.qwen4.hc import hc_combine_norm
from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash
from rl_engine.models.qwen4.spec import (
    CONFIG_SHA256,
    OFFICIAL_FINGERPRINT,
    TOKENIZER_SHA256,
)
from rl_engine.ops.attention.qsa_block_select import (
    qsa_packed_causal_block_ranges,
    qsa_select_blocks_packed,
)
from rl_engine.reference.quant.nvfp4_kv_quant import nvfp4_kv_roundtrip
from rl_engine.reference.rope.mrope import NativeMRoPEOp

CANONICAL_PLE_SHARD_PREFIX = "ple.ple_embedding.ngram_embedding.shard_"
_FROZEN_PLE_SUBSTRINGS = (
    CANONICAL_PLE_SHARD_PREFIX,
    "ple.ple_embedding.layer_multipliers",
    "ple.ple_embedding.ngram_heads_offsets",
    "ple.ple_embedding.ngram_heads_vocab_sizes",
)


def is_frozen_ple_param_name(name: str) -> bool:
    """Return True if ``name`` refers to a frozen Qwen4 PLE table/hash parameter."""
    return any(tok in name for tok in _FROZEN_PLE_SUBSTRINGS)


def _sha256_bytes(chunks: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for name, payload in sorted(chunks, key=lambda item: item[0]):
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(payload)).encode("ascii"))
        h.update(b"\x00")
        h.update(payload)
    return h.hexdigest()


def _tensor_raw_bytes(t: Tensor) -> bytes:
    cpu = t.detach().contiguous().cpu()
    return cpu.view(torch.uint8).numpy().tobytes()


def _route_digest(indices: Tensor) -> str:
    return hashlib.sha256(_tensor_raw_bytes(indices.to(torch.int32))).hexdigest()


def _try_load_cuda_mrope() -> Callable[..., Tensor] | None:
    try:
        # Probe extension availability once so we only select CUDA op when _C is compiled.
        from rl_engine import _C  # type: ignore[attr-defined]
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        if not hasattr(_C, "mrope_forward"):
            return None
        return mrope_cuda
    except Exception:
        return None


def _try_load_cuda_nvfp4_roundtrip() -> Callable[..., Tensor] | None:
    try:
        from rl_engine import _C  # type: ignore[attr-defined]
        from rl_engine.backends.cuda.quant.nvfp4_kv_quant import nvfp4_kv_roundtrip_cuda

        if not hasattr(_C, "nvfp4_kv_roundtrip"):
            return None
        return nvfp4_kv_roundtrip_cuda
    except Exception:
        return None


def _rmsnorm_1pw(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    xf = x.float()
    rstd = (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (xf * rstd * (1.0 + weight.float())).to(x.dtype)


def _rmsnorm_plain(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    xf = x.float()
    rstd = (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (xf * rstd * weight.float()).to(x.dtype)


def _try_load_triton_det_gemm() -> Callable[..., Tensor] | None:
    try:
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm

        return _triton_gemm
    except Exception:
        return None


_TRITON_DET_GEMM = _try_load_triton_det_gemm()


class _DetTritonLinearFn(torch.autograd.Function):
    """Differentiable wrapper over RL-Kernel's fixed-order Triton FP32 GEMM."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor) -> Tensor:
        xf = x.float().contiguous()
        wf = weight.float().contiguous()
        ctx.save_for_backward(xf, wf)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        assert _TRITON_DET_GEMM is not None
        out = _TRITON_DET_GEMM(xf, wf.t().contiguous(), output_dtype=torch.float32)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        xf, wf = ctx.saved_tensors
        gf = grad_out.float().contiguous()
        assert _TRITON_DET_GEMM is not None
        dx = _TRITON_DET_GEMM(gf, wf, output_dtype=torch.float32).to(ctx.x_dtype)
        dw = _TRITON_DET_GEMM(gf.t().contiguous(), xf, output_dtype=torch.float32).to(ctx.w_dtype)
        return dx, dw


def _det_linear_fp32(x: Tensor, weight: Tensor) -> Tensor:
    """Batch-invariant FP32-accumulated linear projection returning FP32."""
    if _TRITON_DET_GEMM is not None and x.is_cuda and x.ndim == 2 and x.shape[0] > 0:
        return _DetTritonLinearFn.apply(x, weight)
    return F.linear(x.float(), weight.float())


def _det_linear(x: Tensor, weight: Tensor) -> Tensor:
    """Batch-invariant FP32-accumulated linear projection returning ``x.dtype``."""
    return _det_linear_fp32(x, weight).to(x.dtype)


def _rank_ordered_all_gather_sum(local: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    """Sum ``local`` across ``group`` in fixed ascending rank order in FP32."""
    if group is None or not dist.is_initialized():
        return local.float()
    ws = dist.get_world_size(group)
    if ws == 1:
        return local.float()
    buf = local.float().contiguous()
    gathered = [torch.empty_like(buf) for _ in range(ws)]
    dist.all_gather(gathered, buf, group=group)
    acc = gathered[0].clone()
    for r in range(1, ws):
        acc = acc + gathered[r]
    return acc


def _all_gather_varlen_cat(local: Tensor, group: dist.ProcessGroup) -> tuple[Tensor, list[int]]:
    """All-gather tensors with potentially different leading sizes along dim 0."""
    ws = dist.get_world_size(group)
    len_t = torch.tensor([local.shape[0]], dtype=torch.int64, device=local.device)
    lens_list = [torch.empty_like(len_t) for _ in range(ws)]
    dist.all_gather(lens_list, len_t, group=group)
    lens = [int(t.item()) for t in lens_list]
    max_len = max(lens)
    pad_shape = (max_len,) + tuple(local.shape[1:])
    padded = torch.zeros(pad_shape, dtype=local.dtype, device=local.device)
    if local.shape[0] > 0:
        padded[: local.shape[0]] = local.contiguous()
    gathered = [torch.empty_like(padded) for _ in range(ws)]
    dist.all_gather(gathered, padded, group=group)
    parts = [gathered[r][: lens[r]] for r in range(ws)]
    return torch.cat(parts, dim=0), lens


class _EPDispatchCombineFn(torch.autograd.Function):
    """Differentiable fixed-order EP dispatch (all-gather) and combine (rank-ascending sum).

    Forward:
        1. Gathers ``(x, weights, idx)`` across ``ep_group`` in ascending rank order.
        2. Evaluates this rank's local experts on the gathered tokens.
        3. Reduces ``slot_outs`` across ``ep_group`` in fixed ascending rank order and
           returns this rank's slice ``[start_r : end_r]``.
    """

    @staticmethod
    def forward(
        ctx,
        x_local: Tensor,
        weights_local: Tensor,
        idx_local: Tensor,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        ep_group: dist.ProcessGroup,
        expert_start: int,
        inter_size: int,
    ) -> Tensor:
        ws = dist.get_world_size(ep_group)
        rank = dist.get_rank(ep_group)
        x_all, lens = _all_gather_varlen_cat(x_local.detach().float(), ep_group)
        w_all, _ = _all_gather_varlen_cat(weights_local.detach().float(), ep_group)
        idx_all, _ = _all_gather_varlen_cat(idx_local.detach().long(), ep_group)
        start = sum(lens[:rank])
        end = start + lens[rank]

        local_experts = gate_up_proj.shape[0]
        t_all, h = x_all.shape
        k = idx_all.shape[1]
        slot_local = torch.zeros(t_all, k, h, dtype=torch.float32, device=x_local.device)
        for le in range(local_experts):
            ge = expert_start + le
            mask = idx_all == ge
            if mask.any():
                tok_pos, slot_pos = mask.nonzero(as_tuple=True)
                gu = gate_up_proj[le].detach()
                dp = down_proj[le].detach()
                hh = _det_linear_fp32(x_all[tok_pos], gu)
                g, u = hh.split([inter_size, inter_size], dim=-1)
                ye = _det_linear_fp32(F.silu(g) * u, dp)
                slot_local[tok_pos, slot_pos] = ye * w_all[tok_pos, slot_pos, None]

        slot_all = _rank_ordered_all_gather_sum(slot_local, ep_group)
        # Fixed ascending slot-index sum (0..K-1) for bitwise invariance across EP.
        routed_all = slot_all[:, 0, :]
        for ki in range(1, k):
            routed_all = routed_all + slot_all[:, ki, :]

        ctx.ep_group = ep_group
        ctx.expert_start = expert_start
        ctx.inter_size = inter_size
        ctx.lens = lens
        ctx.rank = rank
        ctx.ws = ws
        ctx.save_for_backward(x_all, w_all, idx_all, gate_up_proj, down_proj)
        return routed_all[start:end]

    @staticmethod
    def backward(ctx, grad_out_local: Tensor):
        x_all, w_all, idx_all, gate_up_proj, down_proj = ctx.saved_tensors
        ep_group = ctx.ep_group
        expert_start = ctx.expert_start
        inter_size = ctx.inter_size
        lens = ctx.lens
        rank = ctx.rank
        start = sum(lens[:rank])
        end = start + lens[rank]

        grad_out_all, _ = _all_gather_varlen_cat(grad_out_local.detach().float(), ep_group)
        local_experts = gate_up_proj.shape[0]
        dx_all_local = torch.zeros_like(x_all, dtype=torch.float32)
        dw_all_local = torch.zeros_like(w_all, dtype=torch.float32)
        d_gu = torch.zeros_like(gate_up_proj, dtype=torch.float32)
        d_dp = torch.zeros_like(down_proj, dtype=torch.float32)

        for le in range(local_experts):
            ge = expert_start + le
            mask = idx_all == ge
            if mask.any():
                tok_pos, slot_pos = mask.nonzero(as_tuple=True)
                x_e = x_all[tok_pos]
                w_e = w_all[tok_pos, slot_pos]
                go_e = grad_out_all[tok_pos]
                gu_e = gate_up_proj[le].detach().float()
                dp_e = down_proj[le].detach().float()

                hh = F.linear(x_e, gu_e)
                g, u = hh.split([inter_size, inter_size], dim=-1)
                silu_g = F.silu(g)
                act = silu_g * u
                ye = F.linear(act, dp_e)

                dw_e = (go_e * ye).sum(dim=-1)
                dw_all_local[tok_pos, slot_pos] += dw_e

                dye = go_e * w_e[:, None]
                d_dp[le] += dye.transpose(0, 1) @ act
                d_act = F.linear(dye, dp_e.transpose(0, 1))
                d_u = d_act * silu_g
                sig_g = torch.sigmoid(g)
                d_g = d_act * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
                d_hh = torch.cat([d_g, d_u], dim=-1)
                d_gu[le] += d_hh.transpose(0, 1) @ x_e
                dx_all_local[tok_pos] += F.linear(d_hh, gu_e.transpose(0, 1))

        dx_all = _rank_ordered_all_gather_sum(dx_all_local, ep_group)
        dw_all = _rank_ordered_all_gather_sum(dw_all_local, ep_group)
        return (
            dx_all[start:end],
            dw_all[start:end],
            None,
            d_gu.to(gate_up_proj.dtype),
            d_dp.to(down_proj.dtype),
            None,
            None,
            None,
        )


@dataclass
class Qwen4ReplayState:
    """Per-step replay payload shared between vLLM rollout and ``Qwen4RlkernelEngine``.

    Carries per-layer R3 routed expert indices and per-QSA-layer selected block indices
    so the actor reproduces the rollout's discrete routing/selection decisions directly,
    even when ``verl``'s outer worker does not dispatch R3 for custom backends.
    """

    r3_routes: dict[int, Tensor] = field(default_factory=dict)
    qsa_selected_blocks: dict[int, Tensor] = field(default_factory=dict)
    weight_version: int = 0
    route_hashes: dict[int, str] = field(default_factory=dict)

    def compute_hashes(self) -> dict[int, str]:
        hashes: dict[int, str] = {}
        for layer_id, idx in sorted(self.r3_routes.items()):
            hashes[layer_id] = _route_digest(idx)
        self.route_hashes = hashes
        return hashes

    def slice_rows(self, start: int, end: int) -> Qwen4ReplayState:
        return Qwen4ReplayState(
            r3_routes={k: v[start:end] for k, v in self.r3_routes.items()},
            qsa_selected_blocks={k: v[start:end] for k, v in self.qsa_selected_blocks.items()},
            weight_version=self.weight_version,
        )

    def to(self, device: torch.device | str) -> Qwen4ReplayState:
        return Qwen4ReplayState(
            r3_routes={k: v.to(device) for k, v in self.r3_routes.items()},
            qsa_selected_blocks={k: v.to(device) for k, v in self.qsa_selected_blocks.items()},
            weight_version=self.weight_version,
            route_hashes=dict(self.route_hashes),
        )


@dataclass
class Qwen4OperatorRegistry:
    """Operator binding registry for Qwen4-35B-A3B strict vs bring-up execution."""

    strict_mode: bool = False
    gdn_chunked_fn: Callable[..., Tensor] | None = None
    qsa_sparse_attn_fn: Callable[..., Tensor] | None = None
    router_fn: Callable[..., tuple[Tensor, Tensor]] | None = None
    expert_mlp_fn: Callable[..., Tensor] | None = None

    _mrope_ref: NativeMRoPEOp = field(default_factory=NativeMRoPEOp, repr=False)
    _cuda_mrope: Callable[..., Tensor] | None = field(default=None, init=False, repr=False)
    _cuda_nvfp4: Callable[..., Tensor] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._cuda_mrope = _try_load_cuda_mrope()
        self._cuda_nvfp4 = _try_load_cuda_nvfp4_roundtrip()
        if self.strict_mode:
            missing = []
            if self.gdn_chunked_fn is None:
                missing.append("gdn_chunked_fn (QW4-16)")
            if self.qsa_sparse_attn_fn is None:
                missing.append("qsa_sparse_attn_fn (QW4-24)")
            if self.router_fn is None:
                missing.append("router_fn (QW4-26)")
            if self.expert_mlp_fn is None:
                missing.append("expert_mlp_fn (QW4-28)")
            if missing:
                raise RuntimeError(
                    "Qwen4OperatorRegistry strict_mode=True requires qualified WS1 providers: "
                    + ", ".join(missing)
                )

    def apply_mrope(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int,
        theta: float,
        mrope_section: tuple[int, int, int],
        interleaved: bool = True,
    ) -> Tensor:
        if (
            self._cuda_mrope is not None
            and x.device.type == "cuda"
            and x.shape[-1] == 256
            and rotary_dim == 64
        ):
            return self._cuda_mrope(
                x,
                positions.to(x.device),
                rotary_dim=rotary_dim,
                theta=theta,
                mrope_section=mrope_section,
                interleaved=interleaved,
            )
        return self._mrope_ref.forward(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
        )

    def apply_kv_fp4_roundtrip(self, x: Tensor) -> Tensor:
        if self._cuda_nvfp4 is not None and x.device.type == "cuda":
            return self._cuda_nvfp4(x)
        return nvfp4_kv_roundtrip(x)

    def backend_report(self) -> dict[str, str]:
        return {
            "ple_hash": "rl_engine.models.qwen4.ple.ple_ngram_hash",
            "hc_combine_norm": "rl_engine.models.qwen4.hc.hc_combine_norm",
            "mrope": "mrope_cuda" if self._cuda_mrope is not None else "NativeMRoPEOp",
            "kv_fp4": (
                "nvfp4_kv_roundtrip_cuda"
                if self._cuda_nvfp4 is not None
                else "nvfp4_kv_roundtrip_ref"
            ),
            "qsa_block_select": "qsa_select_blocks_packed",
            "gdn_chunked": "custom" if self.gdn_chunked_fn is not None else "pytorch_fp32_ref",
            "qsa_sparse_attn": (
                "custom" if self.qsa_sparse_attn_fn is not None else "pytorch_fp32_ref"
            ),
            "router": "custom" if self.router_fn is not None else "pytorch_fp32_ref",
            "expert_mlp": "custom" if self.expert_mlp_fn is not None else "pytorch_fp32_ref",
        }


@dataclass(frozen=True)
class Qwen4ModelConfig:
    """Architecture config supporting both reduced CI fixtures and full Qwen4-35B-A3B."""

    vocab_size: int = 1024
    hidden_size: int = 128
    num_hidden_layers: int = 4
    layer_types: tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    rms_norm_eps: float = 1e-6
    hc_count: int = 4
    hc_lowrank: int = 32
    # GDN
    linear_num_key_heads: int = 2
    linear_num_value_heads: int = 4
    linear_key_head_dim: int = 32
    linear_value_head_dim: int = 32
    linear_conv_kernel_dim: int = 4
    gdn_state_dtype: str = "float32"
    # QSA
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 64
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1e7
    mrope_section: tuple[int, int, int] = (3, 3, 2)
    mrope_interleaved: bool = True
    indexer_n_heads: int = 2
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 32
    indexer_compress_ratio: int = 4
    indexer_budget: int = 16
    # PLE (0-based layer index in model; official config ple_layer_ids=[2] -> index 1)
    ple_layer_index: int = 1
    ple_num_shards: int = 2
    ple_rows_per_shard: int = 256
    ple_head_dim: int = 8
    ple_conv_kernel_size: int = 4
    eos_token_id: int = 0
    # MoE
    num_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 64
    shared_expert_intermediate_size: int = 64

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def ple_embed_dim(self) -> int:
        # 16 n-gram heads (8 bigram + 8 trigram)
        return 16 * self.ple_head_dim

    @property
    def qsa_contract(self) -> QSABlockSelectContract:
        return QSABlockSelectContract(
            block_topk=max(1, self.indexer_budget // self.indexer_compress_ratio),
            compress_ratio=self.indexer_compress_ratio,
        )

    @classmethod
    def official_4layer_slice(cls) -> Qwen4ModelConfig:
        fp = OFFICIAL_FINGERPRINT
        rope = fp["rope_parameters"]
        return cls(
            vocab_size=fp["vocab_size"],
            hidden_size=fp["hidden_size"],
            num_hidden_layers=4,
            layer_types=tuple(fp["layer_types"][:4]),
            rms_norm_eps=float(fp["rms_norm_eps"]),
            hc_count=fp["hc_count"],
            hc_lowrank=fp["hc_lowrank"],
            linear_num_key_heads=fp["linear_num_key_heads"],
            linear_num_value_heads=fp["linear_num_value_heads"],
            linear_key_head_dim=fp["linear_key_head_dim"],
            linear_value_head_dim=fp["linear_value_head_dim"],
            linear_conv_kernel_dim=fp["linear_conv_kernel_dim"],
            gdn_state_dtype=str(fp["mamba_ssm_dtype"]),
            num_attention_heads=fp["num_attention_heads"],
            num_key_value_heads=fp["num_key_value_heads"],
            head_dim=fp["head_dim"],
            partial_rotary_factor=float(fp["partial_rotary_factor"]),
            rope_theta=float(rope["rope_theta"]),
            mrope_section=tuple(rope["mrope_section"]),  # type: ignore[arg-type]
            mrope_interleaved=bool(rope["mrope_interleaved"]),
            indexer_n_heads=fp["indexer_n_heads"],
            indexer_kv_heads=fp["indexer_kv_heads"],
            indexer_head_dim=fp["indexer_head_dim"],
            indexer_compress_ratio=fp["indexer_compress_ratio"],
            indexer_budget=fp["indexer_budget"],
            # Real checkpoint stores PLE on layers.1 (ple_layer_ids=[2] is 1-based).
            ple_layer_index=1,
            ple_num_shards=fp["split_ngram_parts"],
            ple_rows_per_shard=1250028,
            ple_head_dim=fp["ple_embed_dim"] // 16,
            ple_conv_kernel_size=fp["ple_conv_kernel_size"],
            eos_token_id=fp["eos_token_id"],
            num_experts=fp["num_experts"],
            num_experts_per_tok=fp["num_experts_per_tok"],
            moe_intermediate_size=fp["moe_intermediate_size"],
            shared_expert_intermediate_size=fp["shared_expert_intermediate_size"],
        )


class _HyperConnectionBlock(nn.Module):
    """4-stream HC combine/norm + rank-256 mix matching official checkpoint keys."""

    def __init__(self, cfg: Qwen4ModelConfig, *, with_inject: bool = True):
        super().__init__()
        hc_dim = cfg.hc_count * cfg.hidden_size
        self.cfg = cfg
        self.hc_norm = nn.Module()
        self.hc_norm.weight = nn.Parameter(torch.zeros(hc_dim, dtype=torch.bfloat16))
        self.input_mix_weight_down = nn.Linear(
            hc_dim, cfg.hc_lowrank, bias=False, dtype=torch.bfloat16
        )
        self.input_mix_weight_up = nn.Linear(
            cfg.hc_lowrank, hc_dim, bias=False, dtype=torch.bfloat16
        )
        if with_inject:
            self.block_inject_weight = nn.Linear(
                hc_dim, cfg.hc_count, bias=False, dtype=torch.bfloat16
            )
        else:
            self.block_inject_weight = None

    def combine_and_mix(
        self,
        residual: Tensor,
        pending: Tensor | None,
        alpha: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        w4 = self.hc_norm.weight.view(self.cfg.hc_count, self.cfg.hidden_size)
        residual_next, normed = hc_combine_norm(
            residual,
            pending,
            alpha,
            w4,
            eps=self.cfg.rms_norm_eps,
            provider="unfused",
        )
        t = normed.shape[0]
        flat = normed.reshape(t, -1)
        down = F.silu(_det_linear(flat, self.input_mix_weight_down.weight))
        mixed = _det_linear(down, self.input_mix_weight_up.weight).view(
            t, self.cfg.hc_count, self.cfg.hidden_size
        )
        # Fixed stream-order FP32 sum before rounding back to BF16.
        acc = mixed[:, 0, :].float()
        for s in range(1, self.cfg.hc_count):
            acc = acc + mixed[:, s, :].float()
        sublayer_in = acc.to(torch.bfloat16)
        next_alpha = None
        if self.block_inject_weight is not None:
            next_alpha = torch.sigmoid(_det_linear_fp32(flat, self.block_inject_weight.weight))
        return residual_next, sublayer_in, next_alpha


class _GatedDeltaNetLayer(nn.Module):
    """Qwen4 Gated DeltaNet (linear_attention) layer matching checkpoint layout."""

    def __init__(self, cfg: Qwen4ModelConfig, ops: Qwen4OperatorRegistry):
        super().__init__()
        self.cfg = cfg
        self.ops = ops
        k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        qkv_dim = 2 * k_dim + v_dim
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, qkv_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_z = nn.Linear(cfg.hidden_size, v_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_a = nn.Linear(
            cfg.hidden_size, cfg.linear_num_value_heads, bias=False, dtype=torch.bfloat16
        )
        self.in_proj_b = nn.Linear(
            cfg.hidden_size, cfg.linear_num_value_heads, bias=False, dtype=torch.bfloat16
        )
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(
            torch.zeros(qkv_dim, 1, cfg.linear_conv_kernel_dim, dtype=torch.bfloat16)
        )
        self.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
        self.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(cfg.linear_value_head_dim, dtype=torch.bfloat16))
        self.out_proj = nn.Linear(v_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)

    def _forward_single_seq(self, x: Tensor) -> Tensor:
        # x: [T, H] BF16 for a single unpadded sequence (strictly batch-invariant)
        t = x.shape[0]
        cfg = self.cfg
        hk, dk = cfg.linear_num_key_heads, cfg.linear_key_head_dim
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        k_dim = hk * dk
        v_dim = hv * dv
        qkv = _det_linear(x, self.in_proj_qkv.weight)
        # Causal depthwise conv1d k=4 in FP32
        pad = cfg.linear_conv_kernel_dim - 1
        qkv_f = qkv.float().transpose(0, 1).unsqueeze(0)  # [1, C, T]
        w_f = self.conv1d.weight.float()
        conv = F.conv1d(F.pad(qkv_f, (pad, 0)), w_f, groups=qkv_f.shape[1])
        conv = F.silu(conv.squeeze(0).transpose(0, 1))
        q, k, v = conv.split([k_dim, k_dim, v_dim], dim=-1)
        q = q.view(t, hk, dk)
        k = k.view(t, hk, dk)
        v = v.view(t, hv, dv)
        # L2-normalize q and k
        q = q * (q.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
        k = k * (k.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
        # Expand QK heads to V heads
        repeat = hv // hk
        if repeat > 1:
            q = q.repeat_interleave(repeat, dim=1)
            k = k.repeat_interleave(repeat, dim=1)
        a = F.linear(x.float(), self.in_proj_a.weight.float())
        b = F.linear(x.float(), self.in_proj_b.weight.float())
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        decay = g.exp()  # [T, HV]
        beta = torch.sigmoid(b)  # [T, HV]
        if self.ops.gdn_chunked_fn is not None:
            o = self.ops.gdn_chunked_fn(q, k, v, decay, beta)
        else:
            state_dtype = torch.float32 if cfg.gdn_state_dtype == "float32" else torch.bfloat16
            state = torch.zeros(hv, dk, dv, dtype=state_dtype, device=x.device)
            scale = dk**-0.5
            outs = []
            for ti in range(t):
                st = state.float() * decay[ti, :, None, None]
                kt = k[ti]  # [HV, DK]
                vt = v[ti]  # [HV, DV]
                pred = (st * kt[:, :, None]).sum(dim=1)
                delta = (vt - pred) * beta[ti, :, None]
                st = st + kt[:, :, None] * delta[:, None, :]
                state = st.to(state_dtype)
                ot = (st * (q[ti] * scale)[:, :, None]).sum(dim=1)
                outs.append(ot)
            o = torch.stack(outs, dim=0)  # [T, HV, DV]
        z = F.linear(x.float(), self.in_proj_z.weight.float()).view(t, hv, dv)
        o_norm = _rmsnorm_plain(o, self.norm.weight, cfg.rms_norm_eps)
        gated = (o_norm * F.silu(z)).reshape(t, v_dim).to(x.dtype)
        return _det_linear(gated, self.out_proj.weight)

    def forward(self, x: Tensor, seq_lens: list[int]) -> Tensor:
        chunks = x.split(seq_lens, dim=0)
        return torch.cat([self._forward_single_seq(c) for c in chunks], dim=0)


class _QSAAttentionLayer(nn.Module):
    """Qwen4 QSA full_attention layer with partial mRoPE, indexer, top-K select, NVFP4 KV."""

    def __init__(self, cfg: Qwen4ModelConfig, ops: Qwen4OperatorRegistry):
        super().__init__()
        self.cfg = cfg
        self.ops = ops
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        # Real checkpoint packs Q + sigmoid output gate inside q_proj ([2*q_dim, H]).
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * q_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = nn.Module()
        self.q_norm.weight = nn.Parameter(torch.zeros(cfg.head_dim, dtype=torch.bfloat16))
        self.k_norm = nn.Module()
        self.k_norm.weight = nn.Parameter(torch.zeros(cfg.head_dim, dtype=torch.bfloat16))
        self.indexer = nn.Module()
        self.indexer.index_qk_proj = nn.Linear(
            cfg.hidden_size, idx_dim, bias=False, dtype=torch.bfloat16
        )
        self.indexer.q_layernorm = nn.Module()
        self.indexer.q_layernorm.weight = nn.Parameter(
            torch.zeros(cfg.indexer_head_dim, dtype=torch.bfloat16)
        )
        self.indexer.k_layernorm = nn.Module()
        self.indexer.k_layernorm.weight = nn.Parameter(
            torch.zeros(cfg.indexer_head_dim, dtype=torch.bfloat16)
        )

    def _compute_indexer_blocks(
        self,
        x_seq: Tensor,
        seq_len: int,
        contract: QSABlockSelectContract,
    ) -> Tensor:
        cfg = self.cfg
        n_blocks = seq_len // contract.compress_ratio
        if n_blocks == 0:
            return torch.full(
                (seq_len, contract.block_topk), -1, dtype=torch.int32, device=x_seq.device
            )
        idx_qk = _det_linear(x_seq, self.indexer.index_qk_proj.weight)
        iq_dim = cfg.indexer_n_heads * cfg.indexer_head_dim
        iq, ik = idx_qk.split([iq_dim, cfg.indexer_kv_heads * cfg.indexer_head_dim], dim=-1)
        iq = _rmsnorm_1pw(
            iq.view(seq_len, cfg.indexer_n_heads, cfg.indexer_head_dim),
            self.indexer.q_layernorm.weight,
            cfg.rms_norm_eps,
        ).float()
        ik = _rmsnorm_1pw(
            ik.view(seq_len, cfg.indexer_kv_heads, cfg.indexer_head_dim),
            self.indexer.k_layernorm.weight,
            cfg.rms_norm_eps,
        ).float()
        # Mean-pool complete blocks of size compress_ratio (fixed order).
        k_blocks = (
            ik[: n_blocks * contract.compress_ratio, 0]
            .view(n_blocks, contract.compress_ratio, cfg.indexer_head_dim)
            .mean(dim=1)
        )
        scores = torch.einsum("qhd,bd->qb", iq, k_blocks) / (
            cfg.indexer_n_heads * math.sqrt(cfg.indexer_head_dim)
        )
        cu = torch.tensor([0, seq_len], dtype=torch.int32)
        ranges = qsa_packed_causal_block_ranges(cu, contract=contract, device=x_seq.device)
        return qsa_select_blocks_packed(scores.float().contiguous(), ranges, impl="golden")

    def _forward_single_seq(
        self,
        x_seq: Tensor,
        pos_seq: Tensor,
        *,
        kv_fp4: bool,
        selected_blocks_in: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        t = x_seq.shape[0]
        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qg = _det_linear(x_seq, self.q_proj.weight).view(t, hq, 2 * d)
        q, out_gate = qg.split([d, d], dim=-1)
        k = _det_linear(x_seq, self.k_proj.weight).view(t, hkv, d)
        v = _det_linear(x_seq, self.v_proj.weight).view(t, hkv, d)

        q = _rmsnorm_1pw(q, self.q_norm.weight, cfg.rms_norm_eps)
        k = _rmsnorm_1pw(k, self.k_norm.weight, cfg.rms_norm_eps)

        q = self.ops.apply_mrope(
            q,
            pos_seq,
            rotary_dim=cfg.rotary_dim,
            theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
            interleaved=cfg.mrope_interleaved,
        )
        k = self.ops.apply_mrope(
            k,
            pos_seq,
            rotary_dim=cfg.rotary_dim,
            theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
            interleaved=cfg.mrope_interleaved,
        )

        if kv_fp4:
            k = self.ops.apply_kv_fp4_roundtrip(k)
            v = self.ops.apply_kv_fp4_roundtrip(v)

        contract = cfg.qsa_contract
        if selected_blocks_in is not None:
            selected_blocks = selected_blocks_in.to(device=x_seq.device, dtype=torch.int32)
        else:
            with torch.no_grad():
                selected_blocks = self._compute_indexer_blocks(x_seq, t, contract)

        if self.ops.qsa_sparse_attn_fn is not None:
            o = self.ops.qsa_sparse_attn_fn(q, k, v, selected_blocks, contract)
        else:
            ratio = contract.compress_ratio
            repeat = hq // hkv
            kf = k.float().repeat_interleave(repeat, dim=1)  # [T, HQ, D]
            vf = v.float().repeat_interleave(repeat, dim=1)  # [T, HQ, D]
            qf = q.float()
            # Build exact per-query causal block-sparse visibility mask.
            row_idx = torch.arange(t, device=x_seq.device)
            col_idx = torch.arange(t, device=x_seq.device)
            block_of_col = col_idx // ratio
            tail_start = ((row_idx + 1) // ratio) * ratio
            in_tail = (col_idx[None, :] >= tail_start[:, None]) & (
                col_idx[None, :] <= row_idx[:, None]
            )
            valid_blk = selected_blocks >= 0
            # selected_blocks: [T, K] -> mask[t, b]
            n_blocks = (t + ratio - 1) // ratio
            blk_hits = torch.zeros(t, max(1, n_blocks), dtype=torch.int32, device=x_seq.device)
            if n_blocks > 0:
                valid_mask = (valid_blk & (selected_blocks < n_blocks)).to(torch.int32)
                safe_blk = selected_blocks.clamp(0, n_blocks - 1)
                # Use scatter_add_ so padded -1 entries (clamped to 0)
                # never overwrite a real hit on block 0.
                blk_hits.scatter_add_(1, safe_blk.long(), valid_mask)
            blk_mask = blk_hits > 0
            in_sel = blk_mask[:, block_of_col] & (col_idx[None, :] < tail_start[:, None])
            vis = in_sel | in_tail
            logits = torch.einsum("qhd,khd->hqk", qf, kf) * (d**-0.5)
            logits = logits.masked_fill(~vis.unsqueeze(0), float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            o = torch.einsum("hqk,khd->qhd", attn, vf)
        gated = (o * torch.sigmoid(out_gate.float())).reshape(t, hq * d).to(x_seq.dtype)
        return _det_linear(gated, self.o_proj.weight), selected_blocks

    def forward(
        self,
        x: Tensor,
        seq_lens: list[int],
        positions: Tensor,
        *,
        kv_fp4: bool,
        selected_blocks: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        x_chunks = x.split(seq_lens, dim=0)
        p_chunks = positions.split(seq_lens, dim=0)
        sb_chunks = (
            selected_blocks.split(seq_lens, dim=0)
            if selected_blocks is not None
            else [None] * len(seq_lens)
        )
        outs = []
        sbs = []
        for xs, ps, sb in zip(x_chunks, p_chunks, sb_chunks, strict=True):
            os_, sbs_ = self._forward_single_seq(xs, ps, kv_fp4=kv_fp4, selected_blocks_in=sb)
            outs.append(os_)
            sbs.append(sbs_)
        return torch.cat(outs, dim=0), torch.cat(sbs, dim=0)


class _FrozenPLELayer(nn.Module):
    """Frozen PLE n-gram embedding table + trainable projection/conv matching checkpoint."""

    def __init__(self, cfg: Qwen4ModelConfig, *, load_full_shards: bool = False):
        super().__init__()
        self.cfg = cfg
        self.ple_embedding = nn.Module()
        self.ple_embedding.ngram_embedding = nn.Module()
        if load_full_shards:
            # Real 40GB shards are kept as metadata/lazy handles unless explicitly requested.
            for s in range(cfg.ple_num_shards):
                p = nn.Parameter(
                    torch.empty(0, cfg.ple_head_dim, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                setattr(self.ple_embedding.ngram_embedding, f"shard_{s}", nn.Module())
                getattr(self.ple_embedding.ngram_embedding, f"shard_{s}").weight = p
        else:
            for s in range(cfg.ple_num_shards):
                mod = nn.Module()
                # Deterministic frozen init so synthetic checks prove byte-level immutability.
                gen = torch.Generator(device="cpu").manual_seed(17000 + s)
                w = (
                    torch.randn(
                        cfg.ple_rows_per_shard,
                        cfg.ple_head_dim,
                        generator=gen,
                        dtype=torch.bfloat16,
                    )
                    * 0.02
                )
                mod.weight = nn.Parameter(w, requires_grad=False)
                setattr(self.ple_embedding.ngram_embedding, f"shard_{s}", mod)
        layout = PleHashLayout.from_config(
            ple_layer_index=0,
            vocab_size=cfg.vocab_size,
            ngram_vocab_size_base=(
                10_000_000
                if load_full_shards
                else max(31, cfg.ple_rows_per_shard * cfg.ple_num_shards // 16)
            ),
            eos_token_id=cfg.eos_token_id,
            device="cpu",
        )
        self.ple_embedding.layer_multipliers = nn.Parameter(
            layout.multipliers.clone(), requires_grad=False
        )
        self.ple_embedding.ngram_heads_offsets = nn.Parameter(
            layout.offsets.clone(), requires_grad=False
        )
        self.ple_embedding.ngram_heads_vocab_sizes = nn.Parameter(
            layout.primes.clone(), requires_grad=False
        )
        self.key_proj = nn.Linear(
            cfg.hidden_size, cfg.hc_count * cfg.hidden_size, bias=False, dtype=torch.bfloat16
        )
        self.value_proj = nn.Linear(
            cfg.hidden_size, cfg.hidden_size, bias=False, dtype=torch.bfloat16
        )
        self.norm_query = nn.Module()
        self.norm_query.weight = nn.Parameter(
            torch.zeros(cfg.hc_count * cfg.hidden_size, dtype=torch.bfloat16)
        )
        self.norm_key = nn.Module()
        self.norm_key.weight = nn.Parameter(
            torch.zeros(cfg.hc_count * cfg.hidden_size, dtype=torch.bfloat16)
        )
        self.norm_conv = nn.Module()
        self.norm_conv.weight = nn.Parameter(
            torch.zeros(cfg.hc_count * cfg.hidden_size, dtype=torch.bfloat16)
        )
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(
            torch.zeros(
                cfg.hc_count * cfg.hidden_size, 1, cfg.ple_conv_kernel_size, dtype=torch.bfloat16
            )
        )

    def forward(self, input_ids: Tensor, seq_lens: list[int], residual: Tensor) -> Tensor:
        # Check if real shards are deferred (0-row metadata placeholders).
        shard0 = getattr(self.ple_embedding.ngram_embedding, "shard_0").weight
        if shard0.shape[0] == 0:
            return residual
        cfg = self.cfg
        cu = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()),
            dtype=torch.int64,
            device=input_ids.device,
        )
        prev2 = torch.full(
            (len(seq_lens), 2), cfg.eos_token_id, dtype=torch.int64, device=input_ids.device
        )
        layout = PleHashLayout(
            multipliers=self.ple_embedding.layer_multipliers.to(input_ids.device),
            primes=self.ple_embedding.ngram_heads_vocab_sizes.to(input_ids.device),
            offsets=self.ple_embedding.ngram_heads_offsets.to(input_ids.device),
            eos_token_id=cfg.eos_token_id,
        )
        rows = ple_ngram_hash(input_ids.long(), cu, prev2, layout)  # [T, 16]
        total_rows = cfg.ple_num_shards * cfg.ple_rows_per_shard
        flat_rows = rows.remainder(total_rows)
        shard_ids = flat_rows // cfg.ple_rows_per_shard
        local_rows = flat_rows % cfg.ple_rows_per_shard
        gathered = torch.empty(
            input_ids.shape[0], 16, cfg.ple_head_dim, dtype=torch.bfloat16, device=residual.device
        )
        for s in range(cfg.ple_num_shards):
            mask = shard_ids == s
            if mask.any():
                w = getattr(self.ple_embedding.ngram_embedding, f"shard_{s}").weight
                gathered[mask] = w[local_rows[mask]]
        emb = gathered.reshape(input_ids.shape[0], cfg.ple_embed_dim)
        # Project PLE embedding into hidden dim if dimensions differ in reduced fixtures.
        if emb.shape[-1] != cfg.hidden_size:
            if emb.shape[-1] < cfg.hidden_size:
                emb = F.pad(emb, (0, cfg.hidden_size - emb.shape[-1]))
            else:
                emb = emb[:, : cfg.hidden_size]
        k = _rmsnorm_1pw(
            _det_linear(emb, self.key_proj.weight), self.norm_key.weight, cfg.rms_norm_eps
        )
        v = _det_linear(emb, self.value_proj.weight)
        q = _rmsnorm_1pw(
            residual.reshape(input_ids.shape[0], -1), self.norm_query.weight, cfg.rms_norm_eps
        )
        gate = torch.sigmoid((q.float() * k.float()).mean(dim=-1, keepdim=True))
        inject = (v.float() * gate).to(residual.dtype)
        return (residual.float() + inject[:, None, :].float()).to(residual.dtype)


class _Qwen4MoELayer(nn.Module):
    """Softmax top-K MoE (256 routed + 1 sigmoid-gated shared expert) with EP sharding."""

    def __init__(
        self,
        cfg: Qwen4ModelConfig,
        ops: Qwen4OperatorRegistry,
        *,
        ep_group: dist.ProcessGroup | None = None,
        ep_size: int = 1,
        ep_rank: int = 0,
    ):
        super().__init__()
        self.cfg = cfg
        self.ops = ops
        self.ep_group = ep_group
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        if cfg.num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({cfg.num_experts}) must be divisible by ep_size ({ep_size})"
            )
        self.local_experts = cfg.num_experts // ep_size
        self.expert_start = ep_rank * self.local_experts
        self.expert_end = self.expert_start + self.local_experts

        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=torch.bfloat16)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(
            torch.empty(
                self.local_experts,
                2 * cfg.moe_intermediate_size,
                cfg.hidden_size,
                dtype=torch.bfloat16,
            )
        )
        self.experts.down_proj = nn.Parameter(
            torch.empty(
                self.local_experts,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                dtype=torch.bfloat16,
            )
        )
        self.shared_expert = nn.Module()
        self.shared_expert.gate_proj = nn.Linear(
            cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=torch.bfloat16
        )
        self.shared_expert.up_proj = nn.Linear(
            cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=torch.bfloat16
        )
        self.shared_expert.down_proj = nn.Linear(
            cfg.shared_expert_intermediate_size, cfg.hidden_size, bias=False, dtype=torch.bfloat16
        )
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=torch.bfloat16)

    def _route(self, x: Tensor, replay_indices: Tensor | None) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        if self.ops.router_fn is not None:
            return self.ops.router_fn(x, self.gate.weight, replay_indices, cfg.num_experts_per_tok)
        logits = _det_linear_fp32(x, self.gate.weight)
        probs = torch.softmax(logits, dim=-1)
        if replay_indices is not None:
            idx = replay_indices.to(device=x.device, dtype=torch.int64)
            weights = probs.gather(1, idx)
        else:
            # Deterministic top-k tie-break: smaller expert id wins on exact ties.
            top_vals, idx = torch.topk(
                probs, k=cfg.num_experts_per_tok, dim=-1, largest=True, sorted=True
            )
            weights = top_vals
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return (weights / denom).float(), idx

    def _expert_swiglu(self, x_tok: Tensor, local_eid: int) -> Tensor:
        inter = self.cfg.moe_intermediate_size
        h = _det_linear_fp32(x_tok, self.experts.gate_up_proj[local_eid])
        g, u = h.split([inter, inter], dim=-1)
        return _det_linear_fp32(F.silu(g) * u, self.experts.down_proj[local_eid])

    def forward(self, x: Tensor, replay_indices: Tensor | None = None) -> tuple[Tensor, Tensor]:
        t, h = x.shape
        weights, idx = self._route(x, replay_indices)  # [T, K], [T, K]
        if self.ops.expert_mlp_fn is not None:
            routed_acc = self.ops.expert_mlp_fn(
                x, weights, idx, self.experts.gate_up_proj, self.experts.down_proj
            ).float()
        elif self.ep_size > 1 and self.ep_group is not None and dist.is_initialized():
            routed_acc = _EPDispatchCombineFn.apply(
                x,
                weights,
                idx,
                self.experts.gate_up_proj,
                self.experts.down_proj,
                self.ep_group,
                self.expert_start,
                self.cfg.moe_intermediate_size,
            )
        else:
            # Fixed slot-order accumulation per token (0..K-1) for bitwise invariance.
            slot_outs = torch.zeros(t, idx.shape[1], h, dtype=torch.float32, device=x.device)
            for local_e in range(self.local_experts):
                global_e = self.expert_start + local_e
                mask = idx == global_e
                if mask.any():
                    tok_pos, slot_pos = mask.nonzero(as_tuple=True)
                    y_e = self._expert_swiglu(x[tok_pos], local_e)
                    slot_outs[tok_pos, slot_pos] = y_e * weights[tok_pos, slot_pos, None]
            routed_acc = slot_outs[:, 0, :]
            for k in range(1, idx.shape[1]):
                routed_acc = routed_acc + slot_outs[:, k, :]

        sh_g = F.silu(_det_linear_fp32(x, self.shared_expert.gate_proj.weight))
        sh_u = _det_linear_fp32(x, self.shared_expert.up_proj.weight)
        sh_out = _det_linear_fp32(sh_g * sh_u, self.shared_expert.down_proj.weight)
        sh_gate = torch.sigmoid(_det_linear_fp32(x, self.shared_expert_gate.weight))
        total = (routed_acc + sh_gate * sh_out).to(x.dtype)
        return total, idx


class _Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        layer_type: str,
        cfg: Qwen4ModelConfig,
        ops: Qwen4OperatorRegistry,
        *,
        ep_group: dist.ProcessGroup | None = None,
        ep_size: int = 1,
        ep_rank: int = 0,
        load_full_ple_shards: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.attn_hyper_connection = _HyperConnectionBlock(cfg, with_inject=True)
        self.mlp_hyper_connection = _HyperConnectionBlock(cfg, with_inject=True)
        if layer_type == "linear_attention":
            self.linear_attn = _GatedDeltaNetLayer(cfg, ops)
            self.self_attn = None
        elif layer_type == "full_attention":
            self.self_attn = _QSAAttentionLayer(cfg, ops)
            self.linear_attn = None
        else:
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")
        self.ple = (
            _FrozenPLELayer(cfg, load_full_shards=load_full_ple_shards)
            if layer_idx == cfg.ple_layer_index
            else None
        )
        self.mlp = _Qwen4MoELayer(cfg, ops, ep_group=ep_group, ep_size=ep_size, ep_rank=ep_rank)

    def forward(
        self,
        residual: Tensor,
        pending: Tensor | None,
        alpha: Tensor | None,
        input_ids: Tensor,
        seq_lens: list[int],
        positions: Tensor,
        *,
        kv_fp4: bool,
        r3_idx: Tensor | None,
        qsa_blocks_in: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        residual, attn_in, attn_alpha = self.attn_hyper_connection.combine_and_mix(
            residual, pending, alpha
        )
        if self.layer_type == "linear_attention":
            assert self.linear_attn is not None
            attn_out = self.linear_attn(attn_in, seq_lens)
            qsa_blocks_out = None
        else:
            assert self.self_attn is not None
            attn_out, qsa_blocks_out = self.self_attn(
                attn_in, seq_lens, positions, kv_fp4=kv_fp4, selected_blocks=qsa_blocks_in
            )
        if self.ple is not None:
            residual = self.ple(input_ids, seq_lens, residual)
        residual, mlp_in, mlp_alpha = self.mlp_hyper_connection.combine_and_mix(
            residual, attn_out, attn_alpha
        )
        mlp_out, routes = self.mlp(mlp_in, replay_indices=r3_idx)
        return residual, mlp_out, mlp_alpha, routes, qsa_blocks_out


class Qwen4TrainingModel(nn.Module):
    """Full-parameter Qwen4-35B-A3B model wrapper matching official checkpoint layout."""

    def __init__(
        self,
        config: Qwen4ModelConfig,
        *,
        ops: Qwen4OperatorRegistry | None = None,
        ep_group: dist.ProcessGroup | None = None,
        ep_size: int = 1,
        ep_rank: int = 0,
        load_full_ple_shards: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.config = config
        self.ops = ops if ops is not None else Qwen4OperatorRegistry(strict_mode=False)
        self.ep_group = ep_group
        self.ep_size = ep_size
        self.ep_rank = ep_rank

        lang = nn.Module()
        lang.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=torch.bfloat16
        )
        lang.hyper_connection_mixer = _HyperConnectionBlock(config, with_inject=False)
        lang.layers = nn.ModuleList(
            [
                _Qwen4DecoderLayer(
                    i,
                    lt,
                    config,
                    self.ops,
                    ep_group=ep_group,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    load_full_ple_shards=load_full_ple_shards,
                )
                for i, lt in enumerate(config.layer_types)
            ]
        )
        self.model = nn.Module()
        self.model.language_model = lang
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16
        )
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if is_frozen_ple_param_name(name):
                    continue
                if "experts." in name:
                    # Shard-consistent deterministic init so EP=1 and EP=E hold identical bytes.
                    layer_idx = int(name.split(".layers.")[1].split(".")[0])
                    layer = self.model.language_model.layers[layer_idx]
                    e_start = layer.mlp.expert_start
                    for le in range(layer.mlp.local_experts):
                        ge = e_start + le
                        eg = torch.Generator(device="cpu").manual_seed(
                            seed + 100003 * layer_idx + 97 * ge + (1 if "down_proj" in name else 0)
                        )
                        p[le].copy_(
                            torch.randn(p[le].shape, generator=eg, dtype=torch.float32).to(p.dtype)
                            * 0.02
                        )
                elif p.ndim == 1:
                    if "norm" in name or "dt_bias" in name or "A_log" in name:
                        p.zero_()
                elif p.numel() > 0:
                    p.copy_(
                        torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.02
                    )

    def frozen_ple_param_names(self) -> list[str]:
        return sorted(name for name, _ in self.named_parameters() if is_frozen_ple_param_name(name))

    def trainable_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (name, p)
            for name, p in sorted(self.named_parameters(), key=lambda kv: kv[0])
            if not is_frozen_ple_param_name(name) and p.requires_grad
        ]

    def ple_bytes_sha256(self) -> str:
        chunks = [
            (name, _tensor_raw_bytes(p))
            for name, p in self.named_parameters()
            if is_frozen_ple_param_name(name)
        ]
        return _sha256_bytes(chunks)

    def forward_batch(
        self,
        input_ids: Tensor,
        seq_lens: list[int],
        position_ids: Tensor,
        *,
        replay: Qwen4ReplayState | None = None,
        kv_fp4: bool = True,
        activation_recompute: bool = False,
        record_replay: bool = False,
    ) -> tuple[Tensor, Qwen4ReplayState | None]:
        ids = input_ids.long()
        pos = position_ids.long()
        emb = self.model.language_model.embed_tokens(ids)
        residual = emb.unsqueeze(1).expand(-1, self.config.hc_count, -1).contiguous()
        pending: Tensor | None = None
        alpha: Tensor | None = None

        rec = (
            Qwen4ReplayState(weight_version=replay.weight_version if replay else 0)
            if record_replay
            else None
        )

        for i, layer in enumerate(self.model.language_model.layers):
            r3_idx = replay.r3_routes.get(i) if replay is not None else None
            qsa_in = replay.qsa_selected_blocks.get(i) if replay is not None else None

            def _run_layer(
                res_: Tensor,
                pend_: Tensor | None,
                alp_: Tensor | None,
                _layer=layer,
                _r3=r3_idx,
                _qsa=qsa_in,
            ):
                return _layer(
                    res_,
                    pend_,
                    alp_,
                    ids,
                    seq_lens,
                    pos,
                    kv_fp4=kv_fp4,
                    r3_idx=_r3,
                    qsa_blocks_in=_qsa,
                )

            if activation_recompute and torch.is_grad_enabled():
                residual, pending, alpha, routes, qsa_out = checkpoint(
                    _run_layer, residual, pending, alpha, use_reentrant=False
                )
            else:
                residual, pending, alpha, routes, qsa_out = _run_layer(residual, pending, alpha)

            if rec is not None:
                rec.r3_routes[i] = routes.detach()
                if qsa_out is not None:
                    rec.qsa_selected_blocks[i] = qsa_out.detach()

        _, hidden, _ = self.model.language_model.hyper_connection_mixer.combine_and_mix(
            residual, pending, alpha
        )
        if rec is not None:
            rec.compute_hashes()
        return hidden, rec

    def selected_logprob(
        self, hidden: Tensor, targets: Tensor, temperature: float = 1.0
    ) -> tuple[Tensor, Tensor]:
        """Batch-invariant per-row FP32 selected-token log-probability."""
        inv_t = 1.0 / float(temperature)
        logits = _det_linear_fp32(hidden, self.lm_head.weight) * inv_t
        log_probs = F.log_softmax(logits, dim=-1)
        selected = log_probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
        return selected, logits.detach()

    @classmethod
    def verify_official_checkpoint_metadata(cls, checkpoint_dir: str | Path) -> dict[str, Any]:
        ckpt = Path(checkpoint_dir)
        cfg_raw = (ckpt / "config.json").read_bytes()
        tok_raw = (ckpt / "tokenizer_config.json").read_bytes()
        cfg_sha = hashlib.sha256(cfg_raw).hexdigest()
        tok_sha = hashlib.sha256(tok_raw).hexdigest()
        if cfg_sha != CONFIG_SHA256:
            raise ValueError(f"config.json SHA256 mismatch: {cfg_sha} != {CONFIG_SHA256}")
        if tok_sha != TOKENIZER_SHA256:
            raise ValueError(
                f"tokenizer_config.json SHA256 mismatch: {tok_sha} != {TOKENIZER_SHA256}"
            )
        return {
            "config_sha256": cfg_sha,
            "tokenizer_sha256": tok_sha,
            "config": json.loads(cfg_raw),
        }

    @classmethod
    def load_4layer_real_slice(
        cls,
        checkpoint_dir: str | Path,
        *,
        device: torch.device | str = "cuda",
        ops: Qwen4OperatorRegistry | None = None,
        verify_metadata: bool = True,
    ) -> tuple[Qwen4TrainingModel, dict[str, Any]]:
        """Load layers 0..3 (3 GDN + 1 QSA + L2 PLE metadata) from official safetensors."""
        from safetensors import safe_open

        ckpt = Path(checkpoint_dir)
        meta: dict[str, Any] = {}
        if verify_metadata:
            meta = cls.verify_official_checkpoint_metadata(ckpt)
        index = json.loads((ckpt / "model.safetensors.index.json").read_text())
        wmap: Mapping[str, str] = index["weight_map"]

        cfg = Qwen4ModelConfig.official_4layer_slice()
        model = cls(cfg, ops=ops, load_full_ple_shards=True, seed=0)

        # Map our parameter names to official safetensors keys (skip 40GB PLE shards).
        wanted: dict[str, str] = {}
        for name, param in model.named_parameters():
            if CANONICAL_PLE_SHARD_PREFIX in name:
                continue
            if name in wmap:
                wanted[name] = wmap[name]

        by_shard: dict[str, list[str]] = {}
        for name, shard in wanted.items():
            by_shard.setdefault(shard, []).append(name)

        param_map = dict(model.named_parameters())
        loaded_count = 0
        with torch.no_grad():
            for shard, names in sorted(by_shard.items()):
                with safe_open(str(ckpt / shard), framework="pt", device="cpu") as f:
                    for name in names:
                        tensor = f.get_tensor(name)
                        dst = param_map[name]
                        if dst.shape != tensor.shape:
                            raise ValueError(
                                f"Shape mismatch for {name}: model={tuple(dst.shape)} "
                                f"ckpt={tuple(tensor.shape)}"
                            )
                        dst.copy_(tensor.to(dtype=dst.dtype))
                        loaded_count += 1

        # Move to target device cleanly (PLE shards stay empty placeholders on device).
        model.to(device)
        meta.update(
            {
                "loaded_tensors": loaded_count,
                "ple_shards_deferred": cfg.ple_num_shards,
                "ple_sha256": model.ple_bytes_sha256(),
            }
        )
        return model, meta


__all__ = [
    "CANONICAL_PLE_SHARD_PREFIX",
    "Qwen4ModelConfig",
    "Qwen4OperatorRegistry",
    "Qwen4ReplayState",
    "Qwen4TrainingModel",
    "is_frozen_ple_param_name",
]
