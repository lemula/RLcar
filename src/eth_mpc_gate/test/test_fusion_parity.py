"""Verify SHA-256 provenance and exact TorchScript replay parity for NumPy V3 weights."""
import pytest

from eth_mpc_gate.fusion import default_model_dir, load_fusion_network
from eth_mpc_gate.replay import verify_torchscript_parity


def test_weights_sha256_and_shapes():
    net = load_fusion_network(default_model_dir())
    assert net.threshold == pytest.approx(0.3, abs=1e-6)
    assert net.mpc_gains.shape == (2, 41)
    assert len(net.weights_sha256) == 64


def test_torchscript_replay_parity():
    result = verify_torchscript_parity(default_model_dir())
    assert result['max_abs_fused_deg_diff'] < 1e-4
    assert result['max_abs_alpha_diff'] < 1e-5
