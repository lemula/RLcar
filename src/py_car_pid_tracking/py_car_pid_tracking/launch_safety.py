"""Validate the explicit operator mode before changing emergency input gating."""


def safety_overrides(test_mode, manual_ack, pid, source, safety):
    """Return launch-only safety overrides; all launches still start disabled."""
    def boolean(value):
        text = str(value).lower()
        if text not in {'true', 'false'}:
            raise ValueError('operator-mode arguments must be true or false')
        return text == 'true'

    if not boolean(test_mode):
        return {'start_enabled': False}
    if not boolean(manual_ack):
        raise ValueError('software_estop_test_mode requires manual_hardware_estop_ack:=true')
    if not pid.get('use_local_coordinates') or not source.get('local_frame_enabled'):
        raise ValueError('PID operator ground-test mode requires local coordinates')
    for key in ['require_localization_valid', 'require_steering_feedback', 'require_stm32_connection']:
        if not safety.get(key):
            raise ValueError('PID ground-test mode requires '+key)
    if not safety.get('required_firmware_id') or safety.get('max_measured_speed', 0) <= 0:
        raise ValueError('PID ground-test mode requires firmware and measured-speed bounds')
    pairs = [
        (pid.get('local_frame_id'), source.get('local_frame_id')),
        (pid.get('local_origin_topic'), source.get('local_origin_topic')),
        (safety.get('odom_topic'), source.get('output_odom_topic')),
        (safety.get('localization_valid_topic'), source.get('state_valid_topic')),
        (safety.get('expected_frame_id'), source.get('output_frame_id')),
        (pid.get('raw_steering_topic'), safety.get('raw_steering_topic')),
        (pid.get('raw_speed_topic'), safety.get('raw_speed_topic')),
        (pid.get('controller_valid_topic'), safety.get('controller_valid_topic')),
    ]
    if any(a is None or a != b for a, b in pairs):
        raise ValueError('PID/source/safety wiring mismatch in operator ground-test mode')
    return {'start_enabled': False, 'require_emergency_topic': False}
