import pytest

from sac_residual_tracking.test_cli import launch_command


def test_py_car_syntax_forwards_tuple_and_explicit_launch_options():
    result = launch_command(['--near-zero-delay', '8,9,8,9',
                             'compensation_enabled:=true', 'output_enabled:=false'])
    assert result[:4] == ['ros2', 'launch', 'sac_residual_tracking', 'pure_pursuit_sac_delay.launch.py']
    assert result[4:] == ['near_zero_delay:=8,9,8,9',
                          'compensation_enabled:=true', 'output_enabled:=false']
    assert not any('start_serial_bridge:=true' == item for item in result)


@pytest.mark.parametrize('args', [[], ['--near-zero-delay','9,8,8,9'],
    ['--near-zero-delay','8,9,8,9','near_zero_delay:=0,0,0,0'],
    ['--near-zero-delay','8,9,8,9','--enable'],
    ['--near-zero-delay','8,9,8,9','output_enabled']])
def test_invalid_or_ambiguous_cli_fails_before_launch(args):
    with pytest.raises(SystemExit):
        launch_command(args)
