"""Exercise conversion, asynchronous feedback and invalid-state rejection."""

import math
from types import SimpleNamespace as NS

import pytest

from state_receive.mocap_state import MocapConfig, MocapStateProcessor


def rigid(identity=7, x=1000.0, y=0.0, yaw=0.0, tracked=True):
    return NS(Id=identity, Name=f"car{identity}", X=x, Y=y, Z=0.0,
              qx=0.0, qy=0.0, qz=math.sin(yaw / 2), qw=math.cos(yaw / 2),
              IsTrack=tracked, QualityGrade=1)


def frame(identity=1, bodies=None, stamp=None):
    return NS(FrameId=identity, TimeStamp=identity if stamp is None else stamp,
              rigidBodys=[rigid()] if bodies is None else bodies)


def test_mm_to_rear_axle_without_old_imu_offset():
    state = MocapStateProcessor(MocapConfig()).process(frame(), 0.0)
    assert state.position == pytest.approx((0.3, 0.0, 0.0))
    assert state.rigid_position == pytest.approx((1.0, 0.0, 0.0))
    assert not state.velocity_ready


def test_rotated_offset_and_heading():
    state = MocapStateProcessor(MocapConfig()).process(
        frame(bodies=[rigid(yaw=math.pi / 2)]), 0.0)
    assert state.position == pytest.approx((1.0, -0.7, 0.0))
    assert state.yaw == pytest.approx(math.pi / 2)


@pytest.mark.parametrize('direction', [1, -1])
def test_regression_signed_speed_at_120_hz(direction):
    processor = MocapStateProcessor(MocapConfig())
    for i in range(40):
        t = i / 120.0
        state = processor.process(frame(i + 1, [rigid(
            x=1000.0 + direction * 150.0 * t)]), t)
    assert state.velocity_ready
    assert state.longitudinal_speed == pytest.approx(direction * 0.15)
    assert state.lateral_speed == pytest.approx(0.0)


def test_velocity_is_rear_axle_velocity_with_rotating_lever_arm():
    processor = MocapStateProcessor(MocapConfig())
    for i in range(40):
        t = i / 120.0
        state = processor.process(frame(i + 1, [rigid(yaw=0.2 * t)]), t)
    assert state.yaw_rate == pytest.approx(0.2)
    assert abs(state.longitudinal_speed) < 0.003
    assert state.lateral_speed == pytest.approx(-0.14, abs=0.003)


def test_selector_never_switches_to_another_body_after_loss():
    processor = MocapStateProcessor(MocapConfig())
    processor.process(frame(), 0.0)
    with pytest.raises(ValueError, match='missing or ambiguous'):
        processor.process(frame(2, [rigid(8)]), 0.01)


def test_multiple_bodies_require_selector():
    with pytest.raises(ValueError, match='ambiguous'):
        MocapStateProcessor(MocapConfig()).process(
            frame(bodies=[rigid(7), rigid(8)]), 0.0)
    state = MocapStateProcessor(MocapConfig(rigid_body_id=8)).process(
        frame(bodies=[rigid(7), rigid(8)]), 0.0)
    assert state.rigid_body_id == 8


@pytest.mark.parametrize('bad_frame', [
    frame(bodies=[rigid(tracked=False)]),
    frame(bodies=[rigid(x=float('nan'))]),
])
def test_invalid_tracking_and_position(bad_frame):
    with pytest.raises(ValueError):
        MocapStateProcessor(MocapConfig()).process(bad_frame, 0.0)


def test_zero_quaternion_is_rejected():
    sample = rigid()
    sample.qw = 0.0
    with pytest.raises(ValueError, match='quaternion'):
        MocapStateProcessor(MocapConfig()).process(frame(bodies=[sample]), 0.0)


@pytest.mark.parametrize('next_id,next_stamp', [(1, 2), (0, 2), (2, 1)])
def test_duplicate_out_of_order_and_frozen_timestamp(next_id, next_stamp):
    processor = MocapStateProcessor(MocapConfig())
    processor.process(frame(), 0.0)
    with pytest.raises(ValueError):
        processor.process(frame(next_id, stamp=next_stamp), 0.01)


def test_frame_id_rollover():
    processor = MocapStateProcessor(MocapConfig())
    processor.process(frame(2**32 - 1, stamp=10), 0.0)
    state = processor.process(frame(0, stamp=11), 0.01)
    assert state.frame_id == 0


@pytest.mark.parametrize('first_stamp,next_stamp', [(0, 0), (1, 0)])
def test_zero_or_reset_source_timestamp_cannot_be_refreshed_by_frame_id(
        first_stamp, next_stamp):
    processor = MocapStateProcessor(MocapConfig())
    processor.process(frame(stamp=first_stamp), 0.0)
    with pytest.raises(ValueError, match='timestamp'):
        processor.process(frame(2, stamp=next_stamp), 0.01)


def test_gap_requires_new_velocity_warmup():
    processor = MocapStateProcessor(MocapConfig())
    for i in range(20):
        state = processor.process(frame(i + 1), i / 120.0)
    assert state.velocity_ready
    state = processor.process(frame(21), 1.0)
    assert not state.velocity_ready


def test_source_time_scaling_avoids_receive_jitter_in_speed():
    processor = MocapStateProcessor(MocapConfig(source_timestamp_scale=0.001))
    for i in range(15):
        state = processor.process(frame(
            i + 1, [rigid(x=1000.0 + 1.5 * i)], stamp=1000 + 10 * i),
            0.02 * i)
    assert state.longitudinal_speed == pytest.approx(0.15)


def test_stale_synchronized_timestamp_rejected():
    processor = MocapStateProcessor(MocapConfig(
        source_timestamp_scale=0.001, source_timestamp_is_unix=True))
    with pytest.raises(ValueError, match='stale'):
        processor.process(frame(stamp=1000), 0.0, wall_time=2.0)


def test_position_jump_rejected():
    processor = MocapStateProcessor(MocapConfig())
    processor.process(frame(), 0.0)
    with pytest.raises(ValueError, match='jump'):
        processor.process(frame(2, [rigid(x=2000.0)]), 0.01)


@pytest.mark.parametrize('kwargs', [
    {'position_scale': 0}, {'velocity_min_duration': 1.0},
    {'source_timestamp_is_unix': True}, {'max_abs_speed': float('nan')},
])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        MocapConfig(**kwargs)


def camera_frame(identity=1, camera_time=1_000_000, coarse_time=3936, bodies=None):
    sample = frame(identity, bodies=bodies, stamp=coarse_time)
    sample.uCameraSyncTime = camera_time
    sample.uBroadcastTime = camera_time + 2000
    return sample


def test_stationary_camera_stream_with_coarse_legacy_counter():
    processor = MocapStateProcessor(MocapConfig(
        source_timestamp_field='uCameraSyncTime', source_timestamp_scale=1e-6))
    for i in range(40):
        state = processor.process(camera_frame(
            i + 1, 1_000_000 + round(i * 1e6 / 120)), i / 120)
    assert state.velocity_ready
    assert state.longitudinal_speed == pytest.approx(0.0)
    assert state.lateral_speed == pytest.approx(0.0)
    assert state.yaw_rate == pytest.approx(0.0)
    assert state.source_timestamp == 1_000_000 + round(39 * 1e6 / 120)


def test_camera_sample_time_avoids_network_jitter_in_speed():
    processor = MocapStateProcessor(MocapConfig(
        source_timestamp_field='uCameraSyncTime', source_timestamp_scale=1e-6))
    for i in range(20):
        state = processor.process(camera_frame(
            i + 1, 1_000_000 + i * 10_000,
            bodies=[rigid(x=1000.0 + 1.5 * i)]), i * .02)
    assert state.longitudinal_speed == pytest.approx(.15)


@pytest.mark.parametrize('next_camera_time', [1_000_000, 999_999, 0])
def test_frozen_or_reset_selected_camera_timestamp_is_rejected(next_camera_time):
    processor = MocapStateProcessor(MocapConfig(
        source_timestamp_field='uCameraSyncTime', source_timestamp_scale=1e-6))
    processor.process(camera_frame(), 0.0)
    with pytest.raises(ValueError, match='timestamp'):
        processor.process(camera_frame(2, next_camera_time, coarse_time=3937), .01)


def test_missing_selected_timestamp_has_no_silent_fallback():
    processor = MocapStateProcessor(MocapConfig(source_timestamp_field='uCameraSyncTime'))
    with pytest.raises(ValueError, match='missing'):
        processor.process(frame(), 0.0)


def test_unix_checks_use_selected_timestamp():
    processor = MocapStateProcessor(MocapConfig(
        source_timestamp_field='uCameraSyncTime', source_timestamp_scale=1e-6,
        source_timestamp_is_unix=True))
    processor.process(camera_frame(coarse_time=42), 0.0, wall_time=1.01)
    with pytest.raises(ValueError, match='stale'):
        processor.process(camera_frame(2, 1_010_000, coarse_time=42), .01, wall_time=2.0)


def test_broadcast_timestamp_can_be_selected_explicitly():
    processor = MocapStateProcessor(MocapConfig(source_timestamp_field='uBroadcastTime'))
    state = processor.process(camera_frame(), 0.0)
    assert state.source_timestamp == 1_002_000


def test_invalid_timestamp_field_is_rejected():
    with pytest.raises(ValueError, match='source_timestamp_field'):
        MocapConfig(source_timestamp_field='typo')
