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

"""Real-Time Chunking on xVLA.

These drive the real ``generate_actions`` / ``select_action`` code paths with a
stubbed Florence-2 and transformer, so they run on CPU with no checkpoint. The
stub stands in for the collaborators, never for the logic under test.
"""

import pytest
import torch
from torch import nn

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.xvla.configuration_xvla import XVLAConfig
from lerobot.policies.xvla.modeling_xvla import XVLAModel, XVLAPolicy

BATCH, CHUNK, DIM, STEPS = 2, 12, 4, 4
GRIPPER_IDX = (1,)


class _StubActionSpace(nn.Module):
    """Same contract as EE6DActionSpace, including the in-place postprocess."""

    gripper_idx = GRIPPER_IDX
    dim_action = DIM

    def preprocess(self, proprio, action, mode="train"):  # noqa: ARG002
        proprio_m, action_m = proprio.clone(), action.clone()
        action_m[..., self.gripper_idx] = 0.0
        return proprio_m, action_m

    def postprocess(self, action):
        if action.size(-1) > max(self.gripper_idx):
            action[..., self.gripper_idx] = torch.sigmoid(action[..., self.gripper_idx])
        return action


class _StubModel(nn.Module):
    """xVLA's sampler over a stub denoiser: the real loop, fake collaborators."""

    generate_actions = XVLAModel.generate_actions
    _rtc_enabled = XVLAModel._rtc_enabled

    def __init__(self, config: XVLAConfig, nonlinear: bool = True, rtc_processor=None):
        super().__init__()
        self.config = config
        self.rtc_processor = rtc_processor
        self.chunk_size = CHUNK
        self.dim_action = DIM
        self.action_space = _StubActionSpace()
        self.nonlinear = nonlinear

    def _get_target_dtype(self):
        return torch.float32

    def forward_vlm(self, input_ids, image_input, image_mask):  # noqa: ARG002
        return {"cond": input_ids.to(torch.float32).view(-1, 1, 1)}

    def transformer(self, *, domain_id, action_with_noise, proprio, t, cond):  # noqa: ARG002
        _, seq, dim = action_with_noise.shape
        base = (
            cond * 100.0
            + torch.arange(seq, dtype=torch.float32).view(1, seq, 1)
            + torch.arange(dim, dtype=torch.float32).view(1, 1, dim) * 0.01
        ).expand_as(action_with_noise)
        if not self.nonlinear:
            return base.clone()
        # Respond to x_t, so guidance that ignored the denoiser would show up.
        return base + 0.1 * torch.tanh(action_with_noise)


class _StubPolicy(XVLAPolicy):
    """XVLAPolicy with the Florence-2 stack swapped out."""

    def __init__(self, config: XVLAConfig, nonlinear: bool = True):
        nn.Module.__init__(self)
        self.config = config
        self.init_rtc_processor()
        self.model = _StubModel(config, nonlinear=nonlinear, rtc_processor=self.rtc_processor)
        self.reset()

    def _build_model_inputs(self, batch):
        obs_id = batch["obs_id"]
        return {
            "input_ids": obs_id,
            "image_input": torch.zeros(obs_id.shape[0], 1, 3, 4, 4),
            "image_mask": torch.ones(obs_id.shape[0], 1, dtype=torch.bool),
            "domain_id": torch.zeros(obs_id.shape[0], dtype=torch.long),
            "proprio": torch.zeros(obs_id.shape[0], DIM),
        }


def _config(*, horizon=0, schedule=RTCAttentionSchedule.LINEAR, enabled=True, **kw) -> XVLAConfig:
    rtc_config = (
        RTCConfig(
            enabled=enabled,
            execution_horizon=horizon,
            prefix_attention_schedule=schedule,
            max_guidance_weight=10.0,
        )
        if horizon
        else None
    )
    return XVLAConfig(
        chunk_size=CHUNK, n_action_steps=kw.pop("n_action_steps", CHUNK),
        num_denoising_steps=STEPS, rtc_config=rtc_config, **kw
    )


def _batch(obs_id: int) -> dict[str, torch.Tensor]:
    return {"obs_id": torch.full((BATCH,), float(obs_id))}


def _sample(policy, batch, prev=None, delay=0, horizon=6, seed=0, **kw):
    torch.manual_seed(seed)
    inputs = policy._build_model_inputs(batch)
    return policy.model.generate_actions(
        **inputs,
        steps=STEPS,
        prev_chunk_left_over=prev,
        inference_delay=delay,
        execution_horizon=horizon,
        **kw,
    )


def test_guided_sampling_matches_the_closed_form():
    """Guidance applied in x0 space must equal the documented blend."""
    policy = _StubPolicy(_config(horizon=6), nonlinear=True)
    prev = torch.randn(BATCH, CHUNK, DIM)

    got = _sample(policy, _batch(0), prev=prev, delay=2, horizon=6, return_raw=True)

    processor = policy.rtc_processor
    # Independent oracle: prefix weights and the guidance schedule, rederived.
    weights = processor.get_prefix_weights(2, 6, CHUNK).view(1, CHUNK, 1)
    torch.manual_seed(0)
    x1 = torch.randn(BATCH, CHUNK, DIM)
    expected = torch.zeros_like(x1)
    proprio = torch.zeros(BATCH, DIM)
    cond = _batch(0)["obs_id"].view(-1, 1, 1)
    for i in range(STEPS, 0, -1):
        time = i / STEPS
        x_t = x1 * time + expected * (1 - time)
        _, x_m = policy.model.action_space.preprocess(proprio, x_t)
        x0 = policy.model.transformer(
            domain_id=None, action_with_noise=x_m, proprio=proprio, t=time, cond=cond
        )
        tau = 1 - time
        inv_r2 = (time**2 + tau**2) / (time**2)
        c = float("inf") if tau == 0 else time / tau
        guidance_weight = min(c * inv_r2, processor.rtc_config.max_guidance_weight)
        expected = x0 + (time * guidance_weight * weights) * (prev - x0)

    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_zero_prefix_weights_reproduce_vanilla_sampling():
    """Delay 0 under the ``zeros`` schedule weights nothing -- sampling is untouched."""
    policy = _StubPolicy(_config(horizon=6, schedule=RTCAttentionSchedule.ZEROS), nonlinear=True)
    prev = torch.randn(BATCH, CHUNK, DIM)

    guided = _sample(policy, _batch(0), prev=prev, delay=0, horizon=6, return_raw=True)
    torch.manual_seed(0)
    inputs = policy._build_model_inputs(_batch(0))
    vanilla = policy.model.generate_actions(**inputs, steps=STEPS, return_raw=True)

    torch.testing.assert_close(guided, vanilla, rtol=1e-5, atol=1e-6)


def test_return_raw_skips_postprocess():
    """RTC targets must stay pre-sigmoid; execution copies get postprocessed."""
    policy = _StubPolicy(_config(), nonlinear=False)
    inputs = policy._build_model_inputs(_batch(0))

    torch.manual_seed(0)
    raw = policy.model.generate_actions(**inputs, steps=STEPS, return_raw=True)
    torch.manual_seed(0)
    cooked = policy.model.generate_actions(**inputs, steps=STEPS)

    gripper = GRIPPER_IDX[0]
    torch.testing.assert_close(cooked[..., gripper], torch.sigmoid(raw[..., gripper]))
    others = [d for d in range(DIM) if d != gripper]
    torch.testing.assert_close(cooked[..., others], raw[..., others])


def test_select_action_refuses_rtc_like_its_siblings():
    """RTC is a predict_action_chunk feature; scheduling belongs to the caller.

    pi0, pi0.5 and SmolVLA all assert here for the same reason: the policy has
    nowhere to put an in-flight chunk, so a caller that wants RTC has to drive
    the chunks itself. Failing loudly beats silently running a different
    replan cadence than the caller intended.
    """
    policy = _StubPolicy(_config(horizon=6), nonlinear=False)
    assert policy._rtc_enabled()

    with pytest.raises(AssertionError, match="use it with predict_action_chunk"):
        policy.select_action(_batch(0))


def test_select_action_without_rtc_uses_the_action_queue():
    """The default path is untouched: no rtc_config, no behaviour change."""
    policy = _StubPolicy(_config(n_action_steps=4), nonlinear=False)
    assert policy.rtc_processor is None and not policy._rtc_enabled()

    emitted = [policy.select_action(_batch(step))[0, 0].item() for step in range(6)]

    # One chunk drains for n_action_steps, then a fresh chunk from the new obs.
    assert emitted[:4] == [0, 1, 2, 3]
    assert emitted[4:] == [400, 401]


def test_predict_action_chunk_forwards_the_rtc_kwargs():
    """The caller-facing contract: same kwargs pi0.5 accepts, plus return_raw."""
    policy = _StubPolicy(_config(horizon=6), nonlinear=True)
    prev = torch.randn(BATCH, CHUNK, DIM)

    torch.manual_seed(0)
    guided = policy.predict_action_chunk(
        _batch(0), prev_chunk_left_over=prev, inference_delay=2,
        execution_horizon=6, return_raw=True,
    )
    torch.manual_seed(0)
    unguided = policy.predict_action_chunk(_batch(0), return_raw=True)

    assert not torch.allclose(guided, unguided)


def test_rtc_processor_is_shared_with_the_model():
    """init_rtc_processor must reach the model, as in pi0.5."""
    policy = _StubPolicy(_config(horizon=6), nonlinear=False)
    assert policy.model.rtc_processor is policy.rtc_processor is not None

    disabled = _StubPolicy(_config(), nonlinear=False)
    assert disabled.model.rtc_processor is None
