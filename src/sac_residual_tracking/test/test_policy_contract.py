import json
import pytest
from sac_residual_tracking.policy import SacPolicy


@pytest.mark.parametrize('change', [
    {'use_pid_base':False}, {'window_len':4}, {'action_dim':2}, {'sample_time':.1},
    {'residual_limit':float('nan')},
])
def test_incompatible_training_contract_rejected_before_loading_torch(tmp_path, change):
    env = dict(use_pid_base=True, feature_dim=7, window_len=8, obs_dim=56,
               action_dim=1, sample_time=.05, residual_limit=2., residual_rate_limit=.1)
    env.update(change)
    p = tmp_path/'config.json'
    p.write_text(json.dumps(dict(carsim_env=env, sac=dict(hidden_dim=16, backbone_type='gru'))))
    with pytest.raises(ValueError): SacPolicy('does-not-exist.pt', str(p), .05)


def test_missing_weights_never_creates_random_policy():
    with pytest.raises(ValueError): SacPolicy('', '', .05)
