# Copyright 2026 The SOD-Ascend Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import pytest
import torch

from verl.trainer.distillation.losses import compute_stepwise_opd_weights
from verl.workers.config.distillation import DistillationLossConfig


def _trajectory_from_divergences(divergences: list[float]):
    """Build two-token assistant steps separated by one tool token."""
    student = []
    teacher = []
    mask = []
    for index, divergence in enumerate(divergences):
        student.extend([0.0, 0.0])
        teacher.extend([-divergence, -divergence])
        mask.extend([1, 1])
        if index != len(divergences) - 1:
            student.append(0.0)
            teacher.append(100.0)  # Tool observations must not affect d_k.
            mask.append(0)
    return (
        torch.tensor([student], dtype=torch.float32, requires_grad=True),
        torch.tensor([teacher], dtype=torch.float32),
        torch.tensor([mask], dtype=torch.bool),
    )


@pytest.mark.parametrize(
    ("divergences", "expected_weights"),
    [
        # Stable and erroneous examples are taken from Appendix G of the paper.
        ([0.497, 0.278, 0.216, 0.277, 0.348, 0.262], [1.0, 1.2, 1.2, 1.2, 1.2, 1.2]),
        (
            [0.218, 0.305, 0.476, 0.713, 1.284],
            [1.0, 0.218 / 0.305, 0.218 / 0.476, 0.218 / 0.713, 0.218 / 1.284],
        ),
        # Recovery must restore supervision after the middle error window.
        (
            [0.216, 0.298, 0.385, 0.527, 0.285, 0.193, 0.158],
            [1.0, 0.216 / 0.298, 0.216 / 0.385, 0.216 / 0.527, 0.216 / 0.285, 0.216 / 0.193, 1.2],
        ),
    ],
)
def test_stepwise_weights_match_paper_patterns(divergences, expected_weights):
    student, teacher, response_mask = _trajectory_from_divergences(divergences)

    token_weights, step_divergences, step_weights, valid_steps = compute_stepwise_opd_weights(
        student, teacher, response_mask, epsilon=1e-9, delta=0.2
    )

    num_steps = len(divergences)
    torch.testing.assert_close(step_divergences[0, :num_steps], torch.tensor(divergences), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        step_weights[0, :num_steps], torch.tensor(expected_weights), rtol=1e-5, atol=1e-6
    )
    assert valid_steps[0, :num_steps].all()
    assert not token_weights.requires_grad


def test_tool_observations_and_padding_are_unweighted_step_boundaries():
    student = torch.zeros((2, 9), dtype=torch.float32)
    teacher = torch.tensor(
        [
            [-0.2, -0.2, -99.0, -99.0, -0.4, -0.4, 0.0, 0.0, 0.0],
            [-0.3, -0.3, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    response_mask = torch.tensor(
        [
            [1, 1, 0, 0, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )

    token_weights, step_divergences, step_weights, valid_steps = compute_stepwise_opd_weights(
        student, teacher, response_mask
    )

    torch.testing.assert_close(step_divergences[0, :2], torch.tensor([0.2, 0.4]))
    torch.testing.assert_close(step_weights[0, :2], torch.tensor([1.0, 0.5]), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(token_weights[0], torch.tensor([1.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0]))
    assert valid_steps.sum(dim=1).tolist() == [2, 1]
    torch.testing.assert_close(token_weights[1, :3], torch.ones(3))


def test_stepwise_configuration_rejects_non_sod_losses():
    with pytest.raises(ValueError, match="loss_mode='k1'"):
        DistillationLossConfig(loss_mode="k3", stepwise_enable=True)

    with pytest.raises(ValueError, match="greater than zero"):
        DistillationLossConfig(loss_mode="k1", stepwise_enable=True, stepwise_epsilon=0.0)

    with pytest.raises(ValueError, match="non-negative"):
        DistillationLossConfig(loss_mode="k1", stepwise_enable=True, stepwise_delta=-0.1)
