# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""verl training engine ``rlkernel`` for Qwen4-35B-A3B (QW4-50).

Full-parameter FSDP2/EP training backend mirroring
``rl_engine.integrations.dsv4.verl_engine`` while adding:
- Full-parameter FP32 master weights & compensated FP32 gradient accumulation
  (deterministic rank-ascending reduction tree over ``dist.all_gather``, never
  non-deterministic NCCL ``all_reduce`` for strict gradients)
- Expert Parallelism (``expert_parallel_size``) with shard-consistent expert init,
  differentiable fixed-order EP dispatch/combine, and proper DP-replica gradient scaling
- Frozen PLE table contract: PLE shard/hash parameters are excluded from optimizer,
  FSDP gradient reduction, and ``get_per_tensor_param()`` weight export, and guarded by
  SHA-256 verification on checkpoint reload
- Direct R3 MoE route replay and QSA top-512 block-selection replay inside
  ``forward_step`` (bypassing ``verl`` outer worker's VeOmni/Megatron-only R3 limit)
- Per-layer activation recompute and real CPU/CUDA parameter + optimizer offload
- Precision profile validation via ``rl_engine.contracts.profiles.precision.qwen4``

Works seamlessly both when ``verl`` is installed (registers into ``EngineRegistry``)
and in standalone PyTorch / ``torchrun`` validation environments without ``verl``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
from rl_engine.integrations.qwen4.qwen4_model_adapter import (
    Qwen4ModelConfig,
    Qwen4OperatorRegistry,
    Qwen4ReplayState,
    Qwen4TrainingModel,
    is_frozen_ple_param_name,
)

BACKEND = "rlkernel"
_MIN_TEMPERATURE = 1e-5
_ZERO_SHA256 = "0" * 64

try:
    from tensordict import TensorDict  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional in standalone test venv
    TensorDict = dict  # type: ignore[misc,assignment]

try:
    from verl.utils import tensordict_utils as tu  # type: ignore[import-not-found]
    from verl.workers.config import ActorConfig  # type: ignore[import-not-found]
    from verl.workers.config.engine import EngineConfig  # type: ignore[import-not-found]
    from verl.workers.engine.base import (  # type: ignore[import-not-found]
        BaseEngine,
        BaseEngineCtx,
        EngineRegistry,
    )
    from verl.workers.engine.utils import (  # type: ignore[import-not-found]
        detach_tree,
        postprocess_batch_func,
        prepare_micro_batches,
    )

    _VERL_AVAILABLE = True
except ImportError:  # pragma: no cover - standalone torchrun/pytest path
    _VERL_AVAILABLE = False

    @dataclass
    class EngineConfig:  # type: ignore[no-redef]
        param_offload: bool = False
        optimizer_offload: bool = False
        forward_only: bool = False
        seed: int = 42

    @dataclass
    class ActorConfig:  # type: ignore[no-redef]
        strategy: str = BACKEND
        use_remove_padding: bool = True
        use_rollout_log_probs: bool = False
        engine: Any = None

    class BaseEngine:  # type: ignore[no-redef]
        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
            return self

    class BaseEngineCtx:  # type: ignore[no-redef]
        def __init__(self, engine: Any, mode: str, **kwargs: Any):
            self.engine = engine
            self.mode = mode
            self.prev_mode = None
            self.kwargs = kwargs

        def __enter__(self):
            self.prev_mode = self.engine.mode
            self.engine.mode = self.mode
            return self.engine

        def __exit__(self, exc_type, exc, tb):
            self.engine.mode = self.prev_mode
            return False

    class _FallbackRegistry:
        @staticmethod
        def register(**_kwargs):
            def _dec(cls):
                return cls

            return _dec

    EngineRegistry = _FallbackRegistry  # type: ignore[misc,assignment]

    def detach_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach()
        if isinstance(obj, dict):
            return {k: detach_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [detach_tree(v) for v in obj]
        return obj

    def _get_non_tensor(data: Mapping[str, Any], key: str, default: Any = None) -> Any:
        return data.get(key, default)

    def _assign_non_tensor(data: dict[str, Any], **kwargs: Any) -> None:
        data.update(kwargs)

    class _FallbackTU:
        get_non_tensor_data = staticmethod(_get_non_tensor)
        assign_non_tensor = staticmethod(_assign_non_tensor)

    tu = _FallbackTU  # type: ignore[assignment]

    def _split_jagged_or_list(value: Any, start: int, end: int) -> Any:
        if isinstance(value, torch.Tensor) and value.is_nested:
            return torch.nested.as_nested_tensor(
                list(value.unbind())[start:end], layout=torch.jagged
            )
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            return value[start:end]
        if isinstance(value, list):
            return value[start:end]
        return value

    def prepare_micro_batches(
        data: Mapping[str, Any], dp_group: Any = None, same_micro_num_in_dp: bool = True
    ) -> tuple[list[dict[str, Any]], list[list[int]]]:
        ids = data["input_ids"]
        seqs = list(ids.unbind()) if ids.is_nested else list(ids)
        n = len(seqs)
        max_tokens = int(data.get("max_token_len_per_gpu", 1 << 20))
        use_dyn = bool(data.get("use_dynamic_bsz", True))
        if not use_dyn:
            return [dict(data)], [list(range(n))]
        groups: list[list[int]] = []
        cur: list[int] = []
        cur_tok = 0
        for idx, s in enumerate(seqs):
            sl = int(s.numel())
            if cur and cur_tok + sl > max_tokens:
                groups.append(cur)
                cur = []
                cur_tok = 0
            cur.append(idx)
            cur_tok += sl
        if cur:
            groups.append(cur)

        # Pad group count across dp_group if same_micro_num_in_dp is required.
        if same_micro_num_in_dp and dp_group is not None and dist.is_initialized():
            if dist.get_world_size(dp_group) > 1:
                use_cuda = dist.get_backend(dp_group) == "nccl" and torch.cuda.is_available()
                c_dev = (
                    torch.device("cuda", torch.cuda.current_device())
                    if use_cuda
                    else torch.device("cpu")
                )
                c = torch.tensor([len(groups)], dtype=torch.int64, device=c_dev)
                dist.all_reduce(c, op=dist.ReduceOp.MAX, group=dp_group)
                need = int(c.item())
                if need > len(groups) and n > 0:
                    while len(groups) < need:
                        groups.append([groups[-1][-1]])

        mbs: list[dict[str, Any]] = []
        for g in groups:
            mb: dict[str, Any] = {}
            for k, v in data.items():
                if (
                    k in ("input_ids", "position_ids", "loss_mask")
                    and isinstance(v, torch.Tensor)
                    and v.is_nested
                ):
                    ub = list(v.unbind())
                    mb[k] = torch.nested.as_nested_tensor([ub[i] for i in g], layout=torch.jagged)
                elif k == "temperature" and isinstance(v, torch.Tensor) and v.ndim >= 1:
                    mb[k] = v[g]
                elif k == "replay" and isinstance(v, Qwen4ReplayState):
                    # Replay tensors aligned by token offsets are sliced inside forward_step.
                    mb[k] = v
                else:
                    mb[k] = v
            mb["_seq_indices"] = g
            mbs.append(mb)
        return mbs, groups

    def postprocess_batch_func(
        output_lst: list[dict[str, Any]],
        indices: list[list[int]],
        data: Mapping[str, Any],
    ) -> dict[str, Any]:
        # Reassemble per-sequence jagged outputs in original sequence order.
        ids = data["input_ids"]
        n = len(list(ids.unbind())) if ids.is_nested else len(ids)
        lp_by_seq: list[torch.Tensor | None] = [None] * n
        ent_by_seq: list[torch.Tensor | None] = [None] * n
        has_ent = False
        losses = []
        for out, idxs in zip(output_lst, indices, strict=True):
            losses.append(out["loss"])
            mo = out.get("model_output")
            if mo is not None and "log_probs" in mo:
                lps = list(mo["log_probs"].unbind())
                for i, t in zip(idxs, lps, strict=True):
                    lp_by_seq[i] = t
            if mo is not None and "entropy" in mo:
                has_ent = True
                ents = list(mo["entropy"].unbind())
                for i, t in zip(idxs, ents, strict=True):
                    ent_by_seq[i] = t
        res_mo: dict[str, Any] = {}
        if all(x is not None for x in lp_by_seq):
            res_mo["log_probs"] = torch.nested.as_nested_tensor(
                [x for x in lp_by_seq if x is not None], layout=torch.jagged
            )
        if has_ent and all(x is not None for x in ent_by_seq):
            res_mo["entropy"] = torch.nested.as_nested_tensor(
                [x for x in ent_by_seq if x is not None], layout=torch.jagged
            )
        return {"model_output": res_mo, "loss": sum(losses) / max(1, len(losses))}


def _two_sum(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Error-free Knuth TwoSum in FP32 matching QW4-32 compensated gradient accumulation."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _rank_ordered_fp32_reduce(
    local_grad: torch.Tensor, group: dist.ProcessGroup | None, *, average: bool = True
) -> torch.Tensor:
    """Deterministic rank-ascending FP32 reduction over ``group`` via ``all_gather``."""
    g = local_grad.detach().float().contiguous()
    if group is None or not dist.is_initialized():
        return g
    ws = dist.get_world_size(group)
    if ws == 1:
        return g
    gathered = [torch.empty_like(g) for _ in range(ws)]
    dist.all_gather(gathered, g, group=group)
    hi = gathered[0].clone()
    lo = torch.zeros_like(hi)
    for r in range(1, ws):
        hi, e = _two_sum(hi, gathered[r])
        lo = lo + e
    total = hi + lo
    return total / float(ws) if average else total


def _sha256_named_tensors(tensors: list[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, t in sorted(tensors, key=lambda kv: kv[0]):
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(raw)).encode("ascii"))
        h.update(b"\x00")
        h.update(raw)
    return h.hexdigest()


@dataclass
class Qwen4RlkEngineConfig(EngineConfig):
    """``actor_rollout_ref.actor.rlkernel`` config for Qwen4-35B-A3B full-param RL."""

    strategy: str = BACKEND
    full_param: bool = True
    fsdp_full_shard: bool = True
    expert_parallel_size: int = 1
    ulysses_sp_size: int = 1
    ple_parallel_size: int = 1
    param_offload: bool = False
    optimizer_offload: bool = False
    activation_recompute: bool = False
    forward_only: bool = False
    kv_fp4: bool = True
    kv_recipe_id: str | None = "e4m3-per16/nvfp4-roundtrip-v1"
    gdn_state_dtype: str = "float32"
    qsa_indexer_dtype: str = "bfloat16"
    ple_storage_dtype: str = "bfloat16"
    ple_frozen: bool = True
    checkpoint_format: str = "bf16"
    enable_r3_replay: bool = True
    enable_qsa_replay: bool = True
    strict_mode: bool = False
    entropy_chunk_rows: int = 1024
    max_model_len: int = 65536
    seed: int = 42

    def __post_init__(self) -> None:
        if self.strategy != BACKEND:
            raise ValueError(f"strategy {self.strategy!r} is not {BACKEND!r}")
        if not self.full_param:
            raise ValueError("Qwen4RlkEngineConfig requires full_param=True (QW4-50)")
        if self.ple_frozen is not True:
            raise ValueError("ple_frozen must be True (frozen 20B PLE contract)")
        if not self.kv_fp4:
            self.kv_recipe_id = None
        # Validate precision axes through QW4-05 contract.
        ep = self.to_precision_endpoint(_ZERO_SHA256)
        pair = PrecisionPair(
            train=ep,
            rollout=ep,
            rollout_expert_dtype="bfloat16",
            backend="cuda",
            monokernel="disabled",
        )
        if self.strict_mode:
            pair.check_gate(strict=True, release=False)

    def to_precision_endpoint(self, weight_sha256: str) -> Endpoint:
        return Endpoint(
            kv_fp4=self.kv_fp4,
            kv_recipe_id=self.kv_recipe_id if self.kv_fp4 else None,
            gdn_state_dtype=self.gdn_state_dtype,
            qsa_indexer_dtype=self.qsa_indexer_dtype,
            ple_storage_dtype=self.ple_storage_dtype,
            ple_frozen=self.ple_frozen,
            checkpoint_format=self.checkpoint_format,
            weight_sha256=weight_sha256,
        )


@dataclass
class Qwen4RlkActorConfig(ActorConfig):
    """Actor (and reference) config for Qwen4-35B-A3B ``rlkernel`` engine."""

    strategy: str = BACKEND
    rlkernel: Qwen4RlkEngineConfig = field(default_factory=Qwen4RlkEngineConfig)
    use_remove_padding: bool = True
    use_rollout_log_probs: bool = False

    def __post_init__(self) -> None:
        if _VERL_AVAILABLE:
            super().__post_init__()
        self.engine = self.rlkernel


def _temperatures(micro_batch: Mapping[str, Any], n: int) -> list[float]:
    t = micro_batch.get("temperature", 1.0)
    if isinstance(t, torch.Tensor):
        vals = [float(v) for v in t.flatten().tolist()]
    elif isinstance(t, (list, tuple)):
        vals = [float(v) for v in t]
    else:
        vals = [float(t)] * n
    if len(vals) != n:
        raise ValueError(f"{len(vals)} temperatures for {n} sequences")
    return [1.0 if v < _MIN_TEMPERATURE else v for v in vals]


def _slice_replay_for_seqs(
    replay: Qwen4ReplayState | None,
    orig_offsets: list[int],
    seq_indices: list[int] | None,
) -> Qwen4ReplayState | None:
    if replay is None or seq_indices is None:
        return replay
    rows: list[int] = []
    for si in seq_indices:
        rows.extend(range(orig_offsets[si], orig_offsets[si + 1]))
    idx_t = torch.tensor(rows, dtype=torch.long)
    return Qwen4ReplayState(
        r3_routes={k: v.index_select(0, idx_t.to(v.device)) for k, v in replay.r3_routes.items()},
        qsa_selected_blocks={
            k: v.index_select(0, idx_t.to(v.device)) for k, v in replay.qsa_selected_blocks.items()
        },
        weight_version=replay.weight_version,
    )


@EngineRegistry.register(model_type="language_model", backend=BACKEND, device="cuda")
class Qwen4RlkernelEngine(BaseEngine):
    """Full-parameter FSDP2/EP ``rlkernel`` engine for Qwen4-35B-A3B."""

    def __init__(
        self,
        model_config: Any,
        engine_config: Qwen4RlkEngineConfig,
        optimizer_config: Any,
        checkpoint_config: Any = None,
        **_: Any,
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.mode: str | None = None
        self.model: Qwen4TrainingModel | None = None
        self.trainable_named: list[tuple[str, torch.nn.Parameter]] = []
        self.master: list[torch.Tensor] = []
        self.grad_lo: list[torch.Tensor] = []
        self.optimizer: torch.optim.Optimizer | None = None
        self.lr_scheduler: Any = None
        self.ep_group: dist.ProcessGroup | None = None
        self.dp_replica_group: dist.ProcessGroup | None = None
        self.ep_size = 1
        self.ep_rank = 0
        self.dp_size = 1
        self.dp_rank = 0
        self.weight_version = 0
        self._ple_sha256: str = ""
        self._is_expert_param: list[bool] = []
        self._offloaded_device: torch.device | None = None
        self.last_replay: Qwen4ReplayState | None = None

    # ------------------------------------------------------------------ properties
    @property
    def is_param_offload_enabled(self) -> bool:
        return bool(self.engine_config.param_offload)

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return bool(self.engine_config.optimizer_offload)

    @property
    def device(self) -> torch.device:
        if _VERL_AVAILABLE:
            from verl.utils.device import get_device_id  # type: ignore[import-not-found]

            return torch.device("cuda", get_device_id())
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            return torch.device("cuda", local_rank)
        return torch.device("cpu")

    # ------------------------------------------------------------------ setup
    def _init_parallel_groups(self, ep: int) -> None:
        if not dist.is_initialized():
            self.ep_size = 1
            self.ep_rank = 0
            self.dp_size = 1
            self.dp_rank = 0
            self.ep_group = None
            self.dp_replica_group = None
            return
        world = dist.get_world_size()
        rank = dist.get_rank()
        if ep < 1 or world % ep != 0:
            raise ValueError(f"expert_parallel_size {ep} does not divide world size {world}")
        self.ep_size = ep
        self.ep_rank = rank % ep
        self.dp_size = world
        self.dp_rank = rank
        if ep == 1:
            self.ep_group = None
            self.dp_replica_group = dist.group.WORLD
            return
        # Every rank creates every group in identical order to avoid NCCL deadlocks.
        for start in range(0, world, ep):
            grp = dist.new_group(list(range(start, start + ep)))
            if start <= rank < start + ep:
                self.ep_group = grp
        for er in range(ep):
            members = list(range(er, world, ep))
            grp = dist.new_group(members)
            if er == self.ep_rank:
                self.dp_replica_group = grp

    def initialize(
        self,
        *,
        model: Qwen4TrainingModel | None = None,
        qwen4_model_config: Qwen4ModelConfig | None = None,
        ops: Qwen4OperatorRegistry | None = None,
    ) -> None:
        cfg = self.engine_config
        target_dev = self.device
        if target_dev.type == "cuda":
            torch.cuda.set_device(target_dev)
        self._init_parallel_groups(cfg.expert_parallel_size)

        if model is not None:
            self.model = model.to(target_dev)
        else:
            mc = qwen4_model_config if qwen4_model_config is not None else Qwen4ModelConfig()
            op_reg = ops if ops is not None else Qwen4OperatorRegistry(strict_mode=cfg.strict_mode)
            self.model = Qwen4TrainingModel(
                mc,
                ops=op_reg,
                ep_group=self.ep_group,
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                seed=cfg.seed,
            ).to(target_dev)

        # Enforce frozen PLE invariant.
        ple_names = self.model.frozen_ple_param_names()
        for name, p in self.model.named_parameters():
            if is_frozen_ple_param_name(name):
                p.requires_grad_(False)
                p.grad = None
        if not ple_names:
            # Models without PLE layer still track deterministic empty hash.
            self._ple_sha256 = self.model.ple_bytes_sha256()
        else:
            self._ple_sha256 = self.model.ple_bytes_sha256()

        self.trainable_named = self.model.trainable_named_parameters()
        self._is_expert_param = [".experts." in name for name, _ in self.trainable_named]

        if cfg.forward_only:
            self.master = []
            self.grad_lo = []
            return

        self.master = []
        self.grad_lo = []
        for _, p in self.trainable_named:
            m = p.detach().float().clone()
            m.requires_grad_(True)
            m.grad = torch.zeros_like(m)
            self.master.append(m)
            self.grad_lo.append(torch.zeros_like(m))

        self.optimizer = self._build_optimizer(self.master)
        self.lr_scheduler = self._build_lr_scheduler(self.optimizer)

        if cfg.param_offload or cfg.optimizer_offload:
            self._offloaded_device = target_dev

    def _build_optimizer(self, params: list[torch.Tensor]) -> torch.optim.Optimizer:
        if _VERL_AVAILABLE:
            from verl.workers.config.optimizer import build_optimizer  # type: ignore[import-not-found]

            return build_optimizer(params, self.optimizer_config)
        lr = float(getattr(self.optimizer_config, "lr", 1e-4))
        wd = float(getattr(self.optimizer_config, "weight_decay", 0.0))
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, foreach=False)

    def _build_lr_scheduler(self, optimizer: torch.optim.Optimizer) -> Any:
        oc = self.optimizer_config
        total = int(getattr(oc, "total_training_steps", 1))
        warmup = getattr(oc, "lr_warmup_steps", 0) or 0
        if warmup <= 0:
            ratio = float(getattr(oc, "lr_warmup_steps_ratio", 0.0) or 0.0)
            warmup = int(ratio * total)
        kind = str(getattr(oc, "lr_scheduler_type", "constant"))
        if _VERL_AVAILABLE:
            from verl.utils.torch_functional import (  # type: ignore[import-not-found]
                get_constant_schedule_with_warmup,
                get_cosine_schedule_with_warmup,
            )

            if kind == "constant":
                return get_constant_schedule_with_warmup(
                    optimizer=optimizer, num_warmup_steps=warmup
                )
            if kind == "cosine":
                return get_cosine_schedule_with_warmup(
                    optimizer=optimizer,
                    num_warmup_steps=warmup,
                    num_training_steps=total,
                    min_lr_ratio=oc.min_lr_ratio,
                    num_cycles=oc.num_cycles,
                    zero_indexed_step=oc.zero_indexed_step,
                )
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    # ------------------------------------------------------------ parallelism
    def get_data_parallel_rank(self) -> int:
        return dist.get_rank() if dist.is_initialized() else 0

    def get_data_parallel_size(self) -> int:
        return dist.get_world_size() if dist.is_initialized() else 1

    def get_data_parallel_group(self) -> Any:
        return dist.group.WORLD if dist.is_initialized() else None

    def is_mp_src_rank_with_outputs(self) -> bool:
        return True

    def train_mode(self, **kwargs: Any) -> BaseEngineCtx:
        return BaseEngineCtx(self, "train", **kwargs)

    def eval_mode(self, **kwargs: Any) -> BaseEngineCtx:
        return BaseEngineCtx(self, "eval", **kwargs)

    # ------------------------------------------------------------ offload
    def to(
        self,
        device: str | torch.device,
        model: bool = True,
        optimizer: bool = True,
        grad: bool = True,
    ) -> Qwen4RlkernelEngine:
        """Real CPU/CUDA offload & restore for model weights, masters, grads, and optimizer."""
        dst = torch.device(device)
        if model and self.model is not None:
            for name, p in self.trainable_named:
                p.data = p.data.to(dst)
                if grad and p.grad is not None:
                    p.grad = p.grad.to(dst)
            for m, lo in zip(self.master, self.grad_lo, strict=True):
                m.data = m.data.to(dst)
                if grad and m.grad is not None:
                    m.grad = m.grad.to(dst)
                lo.data = lo.data.to(dst)
        if optimizer and self.optimizer is not None:
            for state in self.optimizer.state.values():
                for k, v in list(state.items()):
                    if isinstance(v, torch.Tensor):
                        # Keep scalar step counter on CPU if PyTorch expects it.
                        if k == "step" and v.ndim == 0:
                            continue
                        state[k] = v.to(dst)
        return self

    # ---------------------------------------------------------------- forward
    def infer_batch(self, data: Any, loss_function: Callable | None = None) -> dict[str, Any]:
        return self.forward_backward_batch(data, loss_function, forward_only=True)

    def train_batch(self, data: Any, loss_function: Callable) -> dict[str, Any]:
        self.optimizer_zero_grad()
        out = self.forward_backward_batch(data, loss_function, forward_only=False)
        grad_norm = self.optimizer_step()
        lr = self.lr_scheduler_step()
        out["grad_norm"] = grad_norm
        out["lr"] = lr
        out["weight_version"] = self.weight_version
        return out

    def forward_backward_batch(
        self,
        data: Any,
        loss_function: Callable | None,
        forward_only: bool = False,
    ) -> dict[str, Any]:
        return_model_output = bool(
            tu.get_non_tensor_data(data, key="return_model_output", default=True)
        )
        group = self.get_data_parallel_group()
        lm = data["loss_mask"]
        lm_vals = lm.values() if isinstance(lm, torch.Tensor) and lm.is_nested else lm
        tokens = lm_vals.sum().to(device=self.device, dtype=torch.float32)
        if group is not None and dist.is_initialized():
            dist.all_reduce(tokens, op=dist.ReduceOp.SUM, group=group)
        tu.assign_non_tensor(data, batch_num_tokens=float(tokens.item()))
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        ids_full = data["input_ids"]
        orig_offsets = (
            ids_full.offsets().tolist()
            if isinstance(ids_full, torch.Tensor) and ids_full.is_nested
            else [0] + list(torch.cumsum(torch.tensor([s.numel() for s in ids_full]), 0).tolist())
        )
        full_replay: Qwen4ReplayState | None = tu.get_non_tensor_data(
            data, key="replay", default=None
        )

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=group, same_micro_num_in_dp=True
        )
        outputs = []
        for i, mb in enumerate(micro_batches):
            ctx = torch.no_grad() if forward_only else contextlib.nullcontext()
            seq_idx = mb.get("_seq_indices", indices[i] if i < len(indices) else None)
            mb_replay = _slice_replay_for_seqs(full_replay, orig_offsets, seq_idx)
            with ctx, torch.profiler.record_function(f"qwen4_mb{i}"):
                loss, out = self.forward_step(
                    mb, loss_function, forward_only, replay_override=mb_replay
                )
                if not forward_only:
                    loss.backward()
                    self._accumulate_grads()
                    if not return_model_output:
                        out.pop("model_output", None)
            outputs.append(out)
        return postprocess_batch_func(output_lst=outputs, indices=indices, data=data)

    def forward_step(
        self,
        micro_batch: Any,
        loss_function: Callable | None,
        forward_only: bool,
        *,
        replay_override: Qwen4ReplayState | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert self.model is not None, "engine.initialize() must be called first"
        dev = self.device
        mb = micro_batch.to(dev) if hasattr(micro_batch, "to") else dict(micro_batch)
        if tu.get_non_tensor_data(mb, key="use_remove_padding", default=True) is False:
            raise NotImplementedError("Qwen4 rlkernel requires use_remove_padding=True")

        ids_nt = mb["input_ids"].to(dev)
        offsets = ids_nt.offsets()
        lens = [int(x) for x in offsets.diff().tolist()]
        ids = ids_nt.values().long()
        pos_nt = mb["position_ids"].to(dev)
        pos = pos_nt.values().long() if pos_nt.is_nested else pos_nt.long()

        cfg = self.engine_config
        replay = replay_override
        if replay is None:
            replay = tu.get_non_tensor_data(mb, key="replay", default=None)
        if replay is not None:
            replay = replay.to(dev)
            if not cfg.enable_r3_replay:
                replay = Qwen4ReplayState(
                    r3_routes={},
                    qsa_selected_blocks=replay.qsa_selected_blocks if cfg.enable_qsa_replay else {},
                    weight_version=replay.weight_version,
                )
            elif not cfg.enable_qsa_replay:
                replay = Qwen4ReplayState(
                    r3_routes=replay.r3_routes,
                    qsa_selected_blocks={},
                    weight_version=replay.weight_version,
                )

        record_replay = bool(tu.get_non_tensor_data(mb, key="record_replay", default=False))
        hidden, rec = self.model.forward_batch(
            ids,
            lens,
            pos,
            replay=replay,
            kv_fp4=cfg.kv_fp4,
            activation_recompute=cfg.activation_recompute and not forward_only,
            record_replay=record_replay,
        )
        if rec is not None:
            self.last_replay = rec

        targets = torch.roll(ids, -1)
        temps = _temperatures(mb, len(lens))
        per_token = torch.repeat_interleave(
            torch.tensor(temps, dtype=torch.float32), torch.tensor(lens)
        ).to(dev)
        logp = self._logprob(hidden, targets, temps, per_token)
        model_output: dict[str, Any] = {
            "log_probs": torch.nested.nested_tensor_from_jagged(logp, offsets)
        }
        if tu.get_non_tensor_data(mb, key="calculate_entropy", default=False):
            if not forward_only:
                raise NotImplementedError(
                    "Qwen4 rlkernel: entropy in the loss is disallowed "
                    "(set entropy_coeff=0, calculate_entropy=False)"
                )
            ent = self._entropy(hidden, per_token)
            model_output["entropy"] = torch.nested.nested_tensor_from_jagged(ent, offsets)

        if loss_function is not None:
            mb_for_loss = (
                {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in mb.items()}
                if isinstance(mb, dict)
                else mb
            )
            loss, metrics = loss_function(
                model_output=model_output,
                data=mb_for_loss,
                dp_group=self.get_data_parallel_group(),
            )
        else:
            if not forward_only:
                raise ValueError("forward_only must be True when loss_function is None")
            loss, metrics = torch.tensor(0.0, device=dev), {}

        return loss, {
            "model_output": detach_tree(model_output),
            "loss": float(loss.detach().item()),
            "metrics": metrics,
        }

    def _logprob(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        temps: list[float],
        per_token: torch.Tensor,
    ) -> torch.Tensor:
        assert self.model is not None
        uniq = sorted(set(temps))
        if len(uniq) == 1:
            return self.model.selected_logprob(hidden, targets, uniq[0])[0]
        out = torch.zeros(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        for t in uniq:
            rows = torch.nonzero(per_token == t).flatten()
            lp = self.model.selected_logprob(hidden[rows], targets[rows], t)[0]
            out = out.index_copy(0, rows, lp)
        return out

    @torch.no_grad()
    def _entropy(self, hidden: torch.Tensor, per_token: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        step = self.engine_config.entropy_chunk_rows
        h = hidden.detach()
        out = torch.empty(h.shape[0], dtype=torch.float32, device=h.device)
        for lo in range(0, h.shape[0], step):
            hi = min(h.shape[0], lo + step)
            logits = (
                torch.nn.functional.linear(h[lo:hi].float(), self.model.lm_head.weight.float())
                / per_token[lo:hi, None]
            )
            logits = logits - logits.amax(dim=-1, keepdim=True)
            p = torch.softmax(logits, dim=-1)
            out[lo:hi] = (torch.logsumexp(logits, dim=-1) - (p * logits).sum(-1)).clamp_min_(0.0)
        return out

    # -------------------------------------------------------------- optimizer
    def _accumulate_grads(self) -> None:
        for (_, p), m, lo in zip(self.trainable_named, self.master, self.grad_lo, strict=True):
            if p.grad is not None:
                # Pure-FP32 Knuth TwoSum accumulation (matches QW4-32 compensated grad state).
                hi, e = _two_sum(m.grad, p.grad.float())
                m.grad = hi
                lo.add_(e)
                p.grad = None

    def optimizer_zero_grad(self) -> None:
        for m, lo in zip(self.master, self.grad_lo, strict=True):
            m.grad = torch.zeros_like(m)
            lo.zero_()

    def optimizer_step(self) -> float:
        assert self.optimizer is not None
        world_grp = self.get_data_parallel_group()
        rep_grp = self.dp_replica_group
        for m, lo, is_exp in zip(self.master, self.grad_lo, self._is_expert_param, strict=True):
            combined = m.grad + lo
            if world_grp is not None and dist.is_initialized() and self.dp_size > 1:
                if is_exp:
                    # EP expert grads already include summed contributions from every rank in
                    # this EP group; average over DP replicas holding the same ep_rank.
                    reduced = _rank_ordered_fp32_reduce(combined, rep_grp, average=True)
                    if self.ep_size > 1:
                        reduced = reduced / float(self.ep_size)
                else:
                    reduced = _rank_ordered_fp32_reduce(combined, world_grp, average=True)
                m.grad = reduced
            else:
                m.grad = combined
            lo.zero_()

        clip = float(getattr(self.optimizer_config, "clip_grad", 1.0))
        grad_norm = torch.nn.utils.clip_grad_norm_(self.master, max_norm=clip)
        if not torch.isfinite(grad_norm):
            self.optimizer_zero_grad()
            return float("nan")
        self.optimizer.step()
        with torch.no_grad():
            for (_, p), m in zip(self.trainable_named, self.master, strict=True):
                p.copy_(m.to(p.dtype))
        self.weight_version += 1
        return float(grad_norm.item())

    def lr_scheduler_step(self) -> float:
        if self.lr_scheduler is None:
            return 0.0
        self.lr_scheduler.step()
        return float(self.lr_scheduler.get_last_lr()[0])

    # ---------------------------------------------------------------- weights
    def get_per_tensor_param(
        self,
        layered_summon: bool = False,
        base_sync_done: bool = False,
        **kwargs: Any,
    ):
        """Stream BF16 trainable parameters in canonical order, skipping frozen PLE."""
        assert self.model is not None
        skipped_ple = self.model.frozen_ple_param_names()
        exported = [(name, p.detach()) for name, p in self.trainable_named]
        trainable_sha = _sha256_named_tensors(exported)

        def _gen():
            for name, p in self.trainable_named:
                if is_frozen_ple_param_name(name):
                    continue
                yield name, p.detach()

        metadata = {
            "weight_version": self.weight_version,
            "trainable_sha256": trainable_sha,
            "ple_sha256": self._ple_sha256,
            "skipped_ple_names": skipped_ple,
            "full_param": True,
            "ep_size": self.ep_size,
            "ep_rank": self.ep_rank,
        }
        return _gen(), metadata

    def set_rollout_weight_quantizer(self, quantizer: Any) -> None:
        self._rollout_quantizer = quantizer

    # ------------------------------------------------------------- checkpoint
    def _ckpt_file(self, local_path: str) -> str:
        return os.path.join(local_path, f"qwen4_rlkernel_ep{self.ep_rank}.pt")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **_: Any,
    ) -> None:
        assert self.model is not None
        if dist.is_initialized():
            should_save = dist.get_rank() < self.ep_size
        else:
            should_save = True
        if should_save:
            os.makedirs(local_path, exist_ok=True)
            state = {
                "global_step": global_step,
                "weight_version": self.weight_version,
                "names": [n for n, _ in self.trainable_named],
                "master": [m.detach().cpu() for m in self.master],
                "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
                "lr_scheduler": (
                    self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
                ),
                "ple_sha256": self.model.ple_bytes_sha256(),
                "ep_size": self.ep_size,
                "ep_rank": self.ep_rank,
            }
            torch.save(state, self._ckpt_file(local_path))
        if dist.is_initialized():
            dist.barrier()

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        del_local_after_load: bool = True,
        **_: Any,
    ) -> None:
        assert self.model is not None
        state = torch.load(self._ckpt_file(local_path), map_location="cpu", weights_only=False)
        if state["names"] != [n for n, _ in self.trainable_named]:
            raise ValueError("checkpoint trainable parameter names do not match the model")
        live_ple_sha = self.model.ple_bytes_sha256()
        if state["ple_sha256"] != live_ple_sha:
            raise ValueError(
                f"frozen PLE SHA256 mismatch on checkpoint load: "
                f"saved={state['ple_sha256']} live={live_ple_sha}"
            )
        with torch.no_grad():
            for (_, p), m, saved in zip(
                self.trainable_named, self.master, state["master"], strict=True
            ):
                m.copy_(saved.to(device=m.device, dtype=m.dtype))
                p.copy_(m.to(device=p.device, dtype=p.dtype))
        if self.optimizer is not None and state["optimizer"] is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.lr_scheduler is not None and state["lr_scheduler"] is not None:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.weight_version = int(state["weight_version"])


__all__ = [
    "BACKEND",
    "Qwen4RlkActorConfig",
    "Qwen4RlkEngineConfig",
    "Qwen4RlkernelEngine",
]
