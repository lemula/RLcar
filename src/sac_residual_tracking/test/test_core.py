import math
import pytest
from sac_residual_tracking.core import ResidualState


def test_fusion_matches_amplitude_then_step_then_total_limit_order():
    state = ResidualState()
    assert state.fuse(9.99, 100., 10.) == 10.
    assert state.residual == .1
    assert state.fuse(0., -100., 10.) == 0.
    for _ in range(100): state.fuse(0., 100., 10.)
    assert state.residual == 2.
    state.reset()
    assert state.residual == 0


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_nonfinite_actions_rejected(bad):
    state = ResidualState()
    with pytest.raises(ValueError): state.fuse(0, bad, 10)


@pytest.mark.parametrize('limit,step', [(0, .1), (2, 0), (math.nan, .1), (2, math.inf)])
def test_bounds_must_be_finite_positive(limit, step):
    with pytest.raises(ValueError): ResidualState(limit, step)
