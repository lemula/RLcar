import math
import numpy as np
import pytest
from sac_residual_tracking.core import ResidualState


def test_observation_order_padding_history_and_raw_differences():
    state = ResidualState()
    first = state.observation(.1, .2, 3., .01)
    np.testing.assert_allclose(first.reshape(8, 7), np.tile([.1, 0, .2, 0, 3, 0, .01], (8, 1)))
    second = state.observation(.15, .1, 4., .02).reshape(8, 7)
    np.testing.assert_allclose(second[:-1], first.reshape(8, 7)[1:])
    np.testing.assert_allclose(second[-1], [.15, .05, .1, -.1, 4., 1., .02], atol=1e-7)
    assert second.dtype == np.float32


def test_fusion_matches_amplitude_then_step_then_total_limit_order():
    state = ResidualState()
    assert state.fuse(9.99, 100., 10.) == 10.
    assert state.residual == .1
    assert state.fuse(0., -100., 10.) == 0.
    for _ in range(100): state.fuse(0., 100., 10.)
    assert state.residual == 2.
    state.reset()
    assert state.residual == 0 and not state.history and state.previous is None


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_nonfinite_features_and_actions_rejected(bad):
    state = ResidualState()
    with pytest.raises(ValueError): state.observation(bad, 0, 0, 0)
    with pytest.raises(ValueError): state.fuse(0, bad, 10)


@pytest.mark.parametrize('limit,step', [(0, .1), (2, 0), (math.nan, .1), (2, math.inf)])
def test_bounds_must_be_finite_positive(limit, step):
    with pytest.raises(ValueError): ResidualState(limit, step)
