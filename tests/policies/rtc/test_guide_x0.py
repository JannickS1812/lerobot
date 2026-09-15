#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``RTCProcessor.guide_x0`` must agree with ``denoise_step``.

``guide_x0`` exists so x0-parameterised denoisers (xVLA) can skip the velocity
round trip. That shortcut is only legitimate while the two produce the same
clean sample, so the equivalence is pinned here rather than argued in a comment.
"""

import pytest
import torch

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

BATCH, CHUNK, DIM = 2, 12, 4


def _processor(schedule: RTCAttentionSchedule) -> RTCProcessor:
    return RTCProcessor(
        RTCConfig(
            enabled=True,
            execution_horizon=6,
            prefix_attention_schedule=schedule,
            max_guidance_weight=10.0,
        )
    )


@pytest.mark.parametrize(
    "schedule",
    [
        RTCAttentionSchedule.ZEROS,
        RTCAttentionSchedule.ONES,
        RTCAttentionSchedule.LINEAR,
        RTCAttentionSchedule.EXP,
    ],
)
@pytest.mark.parametrize("time", [1.0, 0.7, 0.3, 0.1])
@pytest.mark.parametrize("prev_len", [CHUNK, 4, 1])
def test_guide_x0_matches_the_velocity_path(schedule, time, prev_len):
    """Including short leftovers, where both sides clamp the horizon and pad."""
    torch.manual_seed(0)
    processor = _processor(schedule)
    delay, horizon = 2, 6

    x_t = torch.randn(BATCH, CHUNK, DIM)
    x0 = torch.randn(BATCH, CHUNK, DIM)  # what the denoiser predicts
    prev = torch.randn(BATCH, prev_len, DIM)

    # Velocity path: hand denoise_step a field consistent with this x0, then map
    # the guided velocity back to a clean sample.
    def as_velocity(x):
        return (x - x0) / time

    v_guided = processor.denoise_step(
        x_t=x_t,
        prev_chunk_left_over=prev,
        inference_delay=delay,
        time=time,
        original_denoise_step_partial=as_velocity,
        execution_horizon=horizon,
    )
    from_velocity = x_t - time * v_guided

    # x0 path.
    from_x0 = processor.guide_x0(
        x0, time, prev, inference_delay=delay, execution_horizon=horizon
    )

    torch.testing.assert_close(from_x0, from_velocity, rtol=1e-5, atol=1e-6)


def test_guide_x0_is_a_no_op_without_a_previous_chunk():
    processor = _processor(RTCAttentionSchedule.LINEAR)
    x0 = torch.randn(BATCH, CHUNK, DIM)
    assert processor.guide_x0(x0, 0.5, None) is x0


def test_shared_config_stays_permissive_about_scheduling_fields():
    """``RTCConfig`` must not police fields only a scheduler gives meaning to.

    pi0/pi0.5/SmolVLA never read ``execution_horizon`` when disabled, so
    validating it here would reject configs that are legal for every policy but
    xVLA. The bounds live in ``XVLAConfig.validate_rtc``, next to the scheduler
    that gives them meaning -- which is also where ``rtc_inference_delay``
    lives, since upstream passes that per call rather than storing it.
    """
    RTCConfig(enabled=False, execution_horizon=0)
    RTCConfig(enabled=True, execution_horizon=10)
