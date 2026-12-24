# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hydra config groups selecting the Qwen4-35B-A3B ``rlkernel`` verl engine (QW4-50).

    python -m verl.trainer.main_ppo \\
        'hydra.searchpath=[pkg://rl_engine.integrations.qwen4.verl_config]' \\
        model_engine=rlkernel \\
        actor_rollout_ref.model.external_lib=rl_engine.integrations.qwen4.verl_engine ...
"""
