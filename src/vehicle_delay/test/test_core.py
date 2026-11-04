import pytest

from vehicle_delay.core import CommandSession, DelayLine, DelaySpec, Sample


def test_zero_delay_selects_current_sample():
    line=DelayLine(DelaySpec())
    sample=Sample(1,0.0,'now')
    assert line.step(sample) is sample


def test_fixed_delay_has_empty_warmup_then_exact_step_shift():
    line=DelayLine(DelaySpec(2,2))
    result=[line.step(i) for i in range(5)]
    assert result == [None,None,0,1,2]


def test_variable_delay_is_bounded_and_selected_sequence_never_reverses():
    line=DelayLine(DelaySpec(4,8))
    previous_delay=4
    previous_sequence=-1
    for i in range(500):
        sample=line.step(Sample(i,float(i),i))
        assert 4 <= line.requested_steps <= 8
        assert line.requested_steps <= previous_delay+1
        previous_delay=line.requested_steps
        if sample is not None:
            assert sample.sequence >= previous_sequence
            assert sample.sequence == i-line.requested_steps
            previous_sequence=sample.sequence


def test_separate_channel_seed_scales_can_avoid_source_correlation():
    left=DelayLine(DelaySpec(0,8,seed_scale=1000))
    right=DelayLine(DelaySpec(0,8,seed_scale=2000))
    pairs=[]
    for i in range(100):
        left.step(i)
        right.step(i)
        pairs.append((left.requested_steps,right.requested_steps))
    assert any(a != b for a,b in pairs)


def test_command_delay_warms_up_and_keeps_fixed_throttle_live():
    session=CommandSession(DelaySpec(2,2))
    outputs=[session.step(0.01*i,0.15,float(i),True) for i in range(4)]
    assert outputs[:2] == [(0.0,0.0),(0.0,0.0)]
    assert outputs[2] == (0.0,0.15)
    assert outputs[3] == (0.01,0.15)


def test_whole_pair_mode_delays_throttle_when_explicitly_selected():
    session=CommandSession(DelaySpec(1,1),delay_throttle=True)
    assert session.step(0.1,0.1,0.0,True) == (0.0,0.0)
    assert session.step(0.2,0.15,1.0,True) == (0.1,0.1)


@pytest.mark.parametrize('throttle,permitted',[(0.0,True),(0.15,False),(-0.1,True),
                                            (float('nan'),True)])
def test_stop_cancels_old_history_and_recovery_cannot_replay_it(throttle,permitted):
    session=CommandSession(DelaySpec(2,2))
    for i in range(5):
        session.step(0.4,0.15,float(i),True)
    assert session.ready
    assert session.step(0.4,throttle,6.0,permitted) == (0.0,0.0)
    assert not session.ready
    outputs=[session.step(0.02,0.15,7.0+i,True) for i in range(5)]
    assert outputs[:2] == [(0.0,0.0),(0.0,0.0)]
    assert all(angle in {0.0,0.02} for angle,_ in outputs)


@pytest.mark.parametrize('args',[(-1,2),(4,3),(0,2001),(0,0,0),(0.0,2)])
def test_invalid_delay_spec_rejected(args):
    with pytest.raises(ValueError):
        DelaySpec(*args)
