# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B verl integration package (QW4-50: full-parameter ``rlkernel`` engine).

Imports are kept lazy so sibling modules from other Qwen4 PRs can coexist cleanly
without pulling in optional runtime dependencies (``verl``, ``tensordict``, etc.).
"""

__all__ = [
    "Qwen4ModelConfig",
    "Qwen4OperatorRegistry",
    "Qwen4ReplayState",
    "Qwen4RlkActorConfig",
    "Qwen4RlkEngineConfig",
    "Qwen4RlkernelEngine",
    "Qwen4TrainingModel",
]


def __getattr__(name: str):
    if name in (
        "Qwen4ModelConfig",
        "Qwen4OperatorRegistry",
        "Qwen4ReplayState",
        "Qwen4TrainingModel",
    ):
        from rl_engine.integrations.qwen4 import qwen4_model_adapter

        return getattr(qwen4_model_adapter, name)
    if name in (
        "Qwen4RlkActorConfig",
        "Qwen4RlkEngineConfig",
        "Qwen4RlkernelEngine",
    ):
        from rl_engine.integrations.qwen4 import verl_engine

        return getattr(verl_engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
