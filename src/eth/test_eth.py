import math
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .carsim import CarSim, PathProjection, prepare_run
from .cli import ALL_SCENES, DEFAULT_SCENES, LOCAL_SIMFILE, STAGES, Curriculum, load, probe, train, train_student
from .learning import Student, Teacher, deterministic, distill, gae, ppo_update
from .plant import carsim_backend, trajectory_generation
from .protocol import (DELAYS, DELTA_LIMIT, DT, LATENT, MAX_DELAY, OBS, PRIV, PRIV_SCALE, SCALE, WINDOW, Case, DelaySchedule,
                       ObservationHistory, RewardWeights, frame, received_command, reward_terms, steering_command)
from .ref import ts_objectives


class ProtocolTests(unittest.TestCase):
    def test_saturation_then_delay(self):
        self.assertEqual(steering_command(28., 20.), (30., 2.))
        self.assertEqual(steering_command(-28., -6.), (-30., -2.))
        self.assertEqual(steering_command(10., -6.), (5., -5.))
        self.assertEqual(steering_command(30., -5.), (25., -5.))
        self.assertEqual(received_command([12., 8.], 15., 0), 15.)
        self.assertEqual(received_command([12., 8.], 15., 1), 12.)
        self.assertEqual(received_command([12., 8.], 15., 2), 8.)
        with self.assertRaises(ValueError):
            steering_command(0., float('nan'))

    def test_history_delays_plant_only_and_keeps_15_past_frames(self):
        history = ObservationHistory()
        for i in range(21):
            row = np.full(OBS, i, dtype=np.float32)
            row[8] = -i
            queue = np.arange(-i, -i+MAX_DELAY)
            delayed, current, privileged = history.push(row, (2, 3), queue)
        np.testing.assert_allclose((delayed*SCALE)[:, 0], np.arange(3, 19), rtol=1e-6)
        self.assertEqual((OBS, PRIV), (14, 29))
        np.testing.assert_array_equal(delayed[-1], current)
        np.testing.assert_allclose((current*SCALE)[9:], 18.)
        np.testing.assert_allclose(privileged*PRIV_SCALE, [*[20.]*13, *queue, 3.], rtol=1e-6)
        np.testing.assert_allclose((delayed*SCALE)[:, 8], -np.arange(5, 21), rtol=1e-6)

    def test_rates_in_si_and_wrap(self):
        state = SimpleNamespace(beta=.01, yaw_rate=.2, vx=36., steering_feedback_deg=3.)
        row = frame(state, 2., -math.pi+.01, [.01]*5, (1.9, math.pi-.01), 4.)
        np.testing.assert_allclose(row, [2., .1/DT, -math.pi+.01, .02/DT, .01, .2, 10., 3., 4., *[.01]*5],
                                   rtol=1e-6, atol=1e-8)

    def test_projection_is_continuous(self):
        x = np.arange(8.)
        proj = PathProjection(dict(x=x, y=x*0, s=x, curvature=x*0))
        self.assertEqual(proj.measure(SimpleNamespace(x=.25, y=-2., yaw=0.)), (-2., 0., 0.))
        self.assertEqual(proj.station, .25)
        proj.measure(SimpleNamespace(x=.45, y=2., yaw=0.))
        self.assertEqual(proj.station, .45)

    def test_preview_clips_at_route_end(self):
        x = np.arange(10.)
        proj = PathProjection(dict(x=x, y=x*0, s=x, curvature=x*.01))
        proj.station = 1.
        np.testing.assert_allclose(proj.preview(10.), [.01, .035, .06, .085, .09])

    def test_reward_terms_and_terminal_flags(self):
        w = RewardWeights()
        terms = reward_terms(w, .8, .3, math.radians(5), 1., math.radians(20),
                             -2., 5., 10., success=True, failure=False)
        expected = dict(lateral=1.5/math.e, heading=.8/math.e, lateral_rate=-.1, heading_rate=-.05,
                        increment=-.2, progress=.3, improvement=.25, success=30., failure=0.)
        self.assertEqual(set(terms), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(terms[name], value)
        terms = reward_terms(w, 0., 0., 0., 0., 0., 0., -.25, 10., success=False, failure=True)
        self.assertAlmostEqual(sum(terms.values()), 2.3-.15-30.)
        with self.assertRaises(ValueError):
            RewardWeights(wy=float('inf'))

    def test_delay_schedule_pairing_and_no_old_packet_replay(self):
        case = Case(4, 25, (2, 7, 10, 15), (3, 9), hold=1)
        schedule, repeat = DelaySchedule(case), DelaySchedule(case)
        last = schedule.current
        for i in range(1, 50):
            now = schedule.advance(i)
            self.assertEqual(now, repeat.advance(i))
            self.assertTrue(all(new <= old+1 for old, new in zip(last, now)))
            self.assertTrue(2 <= now[0] <= 7 and 10 <= now[1] <= 15)
            last = now


class CarSimAdapterTests(unittest.TestCase):
    def test_bundled_car_and_tracks_load_from_package(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            local_sim = prepare_run(carsim_backend, LOCAL_SIMFILE, Path(tmp)/'run', 25, 2)
            input_par = local_sim.with_name('input.par').read_bytes()
            self.assertIn(b'C-Class, Hatchback', input_par)
            self.assertIn(b'PORTS_EXP 1,9', input_par)
            self.assertIn(b'EXPORT Steer_L1', input_par)
            self.assertIn(b'EXPORT Steer_R1', input_par)
            for scene in ALL_SCENES:
                route = trajectory_generation.generate_trajectory(scene, x_res=1.)
                self.assertTrue(np.isfinite(route['curvature']).all())
                self.assertTrue((np.diff(route['s']) > 0.).all())
                self.assertGreater(route['s'][-1], 400.)

    def test_figure_eight_projection_stays_on_branch_at_crossing(self):
        with redirect_stdout(StringIO()):
            route = trajectory_generation.generate_trajectory(3, x_res=.5)
        projection = PathProjection(route)
        for i, (x, y, yaw) in enumerate(zip(route['x'], route['y'], route['yaw'])):
            ey, heading, _ = projection.measure(SimpleNamespace(x=x, y=y, yaw=yaw))
            self.assertAlmostEqual(projection.station, route['s'][i], delta=1.)
            self.assertLess(abs(ey), .1)
            self.assertLess(abs(heading), .1)

    def test_defaults_cover_new_routes_and_keep_scene_seven_held_out(self):
        self.assertEqual(DEFAULT_SCENES['train-teacher'], tuple(range(1, 7)))
        self.assertEqual(DEFAULT_SCENES['distill'], DEFAULT_SCENES['train-teacher'])
        self.assertEqual(DEFAULT_SCENES['evaluate'], tuple(range(1, 8)))
        planner = Curriculum(7, DEFAULT_SCENES['train-teacher'], (25, 36))
        cases = {(case.scene, case.speed_kmh, case.bounds) for case in (planner.next() for _ in range(72))}
        self.assertEqual(len(cases), 72)
        self.assertEqual({scene for scene, _, _ in cases}, set(range(1, 7)))

    def test_stages_and_segments(self):
        for stage, size in enumerate((3, 6, 24, 60, 72), start=1):
            planner = Curriculum(7, *STAGES[stage])
            cases = [planner.next() for _ in range(size)]
            self.assertEqual(len({(c.scene, c.speed_kmh, c.bounds) for c in cases}), size)
            self.assertTrue(all(c.segment_m in (100., 200., 300.) and c.scene != 7 for c in cases))
        self.assertEqual(STAGES[1], ((0, 1, 2), (25,), DELAYS[:1]))

    def test_probe_covers_selected_scenes_and_speeds(self):
        class FakeProbe:
            def reset(self, case):
                self.case, self.time = case, 0

            def step(self, _action):
                self.time += 1
                angle = float(self.time > self.case.bounds[2])
                obs = np.zeros((WINDOW, OBS), np.float32)
                return (obs, obs[-1], np.zeros(PRIV)), 0., False, False, dict(applied_deg=angle, wheel_feedback_deg=angle)

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            output = Path(tmp)
            probe(FakeProbe(), SimpleNamespace(scenes=(1, 2, 3), speeds=(25, 36), output=output))
            self.assertEqual(len(list(output.glob('*.csv'))), 12)
            summary = json.loads((output/'status.json').read_text())
            self.assertEqual(summary, dict(status='complete', completed_cases=12, probe_ticks=288, training=False))

    def test_private_run_handles_seven_and_nine_ports_and_preserves_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'base.par'
            template = root/'base.sim'
            backend = SimpleNamespace(CarSimBackend=SimpleNamespace(_resolve_input_par_path=lambda _: str(source)))
            template.write_text('\n'.join(['SET_MACRO $(OUTPUT_FILE_PREFIX)$ original', 'PORTS_EXP 1,7']+
                                          [f'{key} original' for key in
                                           ('INPUT', 'FILEBASE', 'INPUTARCHIVE', 'ECHO', 'FINAL', 'LOGFILE', 'ERDFILE')]),
                                encoding='ascii')
            for n in (7, 9):
                exports = ['Xo', 'Yo', 'Beta', 'Yaw', 'AVz', 'Vx', 'Vy']
                if n == 9:
                    exports += ['Steer_L1', 'Steer_R1']
                original = b'# C-Class, Hatchback \xd7\n'+'\n'.join(
                    ['IMPORT IMP_STEER_L1 Replace 0', 'IMPORT IMP_STEER_R1 Replace 0', 'IMPORT IMP_SPEED Replace 25',
                     'TSTOP 85', 'SPEED_TARGET_CONSTANT 25', f'PORTS_EXP 1,{n}']+
                    [f'EXPORT {name}' for name in exports]).encode('ascii')
                source.write_bytes(original)
                dest = root/f'run{n}'
                local = prepare_run(backend, template, dest, 36, 10)
                par = (dest/'input.par').read_bytes()
                self.assertIn(b'\xd7', par)
                self.assertEqual(par.count(b'EXPORT Steer_L1'), 1)
                self.assertEqual(par.count(b'EXPORT Steer_R1'), 1)
                self.assertIn(b'IMP_SPEED Replace 36', par)
                self.assertIn(b'TSTOP 11.000000', par)
                self.assertIn('PORTS_EXP 1,9', local.read_text(encoding='ascii'))
                self.assertEqual(source.read_bytes(), original)

    def test_direct_closed_loop_uses_separate_delay_channels(self):
        class FakePlant:
            plant_dt, control_steps = DT, 1

            def __init__(self, _path, _dt, speed, **_kwargs):
                self.x, self.speed, self.command, self.feedback = 0., speed, 0., 0.

            def state(self):
                return SimpleNamespace(x=self.x, y=0., yaw=0., beta=0., yaw_rate=0., vx=self.speed,
                                       steering_feedback_deg=self.feedback)

            def set_control(self, steer, speed):
                self.command, self.speed = steer, speed

            def step_control_interval(self):
                self.x += self.speed/3.6*DT
                self.feedback = self.command*.8

            def terminate(self):
                pass

        x = np.linspace(0., 50., 501)
        trajectory = SimpleNamespace(generate_trajectory=lambda *_args, **_kw: dict(x=x, y=x*0, s=x, yaw=x*0,
                                                                                     curvature=x*0))
        with CarSim(SimpleNamespace(CarSimBackend=FakePlant), trajectory, None, None, RewardWeights()) as env:
            env.simfiles[25, 2] = Path('fake.sim')
            env.reset(Case(4, 25, (1, 1, 2, 2), (11, 17), seconds=2))
            commands, feedback = [], []
            for tick in range(4):
                obs, reward, done, truncated, info = env.step(8. if tick == 0 else 0.)
                self.assertFalse(done or truncated)
                self.assertAlmostEqual(reward, sum(v for k, v in info.items() if k.startswith('r_')))
                commands.append(info['applied_deg'])
                feedback.append(float(obs[0][-1, 7]*SCALE[7]))
                self.assertAlmostEqual(float(obs[0][-1, 8]*SCALE[8]), 5.)
            self.assertEqual(commands, [0., 0., 5., 5.])
            np.testing.assert_allclose(feedback, [0., 0., 0., 4.], atol=1e-6)
            np.testing.assert_allclose((obs[2]*PRIV_SCALE)[13:17], 5.)
            env.reset(Case(0, 25, DELAYS[0], (11, 17), seconds=2, segment_m=5., start_fraction=.9))
            for _ in range(40):
                _, _, done, timeout, row = env.step(0.)
                if done or timeout:
                    break
            self.assertEqual(row['reason'], 'finish')
            self.assertEqual(row['r_success'], 30.)
            self.assertAlmostEqual(env.path_length, 5.)
            env.reset(Case(0, 25, DELAYS[0], (11, 17), seconds=2, offset_m=-.4, heading_rad=.02))
            np.testing.assert_allclose(env.last_error, [-.4, .02], atol=1e-6)
            self.assertEqual(env.path_length, 400.)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_separate_policy_interfaces(self):
        torch.manual_seed(7)
        t, s = Teacher(), Student()
        history = np.zeros((WINDOW, OBS), np.float32)
        history[:, 6] = 1.
        current = history[-1]
        priv = np.ones(PRIV, np.float32)
        s.actor.load_state_dict(t.actor.state_dict())
        self.assertAlmostEqual(t.log_std.item(), -3.2, places=5)
        a, z = deterministic(s, (history, None, None))
        b, zz = deterministic(s, (history, current, priv))
        self.assertEqual(a, b)
        np.testing.assert_array_equal(z, zz)
        x, y = deterministic(t, (None, current, priv))
        self.assertEqual(x, 0.)
        self.assertEqual(y.shape, (LATENT,))
        _, changed = deterministic(t, (None, current, priv*0.))
        self.assertFalse(np.allclose(y, changed))

    def test_finite_ppo_and_two_distillation_gradients(self):
        torch.manual_seed(10)
        rng = np.random.default_rng(10)
        n = 8
        h = rng.normal(size=(n, WINDOW, OBS)).astype(np.float32)
        d = rng.random((n, PRIV), dtype=np.float32)
        teacher = Teacher()
        with torch.no_grad():
            mean, latent = teacher(torch.from_numpy(h[:, -1]), torch.from_numpy(d))
            distribution = teacher.distribution(mean)
            raw = distribution.sample()
            logp = distribution.log_prob(raw)
        adv = np.linspace(-1., 1., n, dtype=np.float32)
        before = teacher.actor[-1].weight.detach().clone()
        logs = ppo_update(teacher, teacher.optimizer(3e-4, 3e-4),
                          (h[:, -1], d, raw.numpy(), logp.numpy(), adv, adv), 'cpu', rng, epochs=1)
        self.assertTrue(all(math.isfinite(x) for x in logs.values()))
        self.assertFalse(torch.equal(before, teacher.actor[-1].weight))
        student = Student()
        before = student.gru.weight_ih_l0.detach().clone()
        scores = distill(student, torch.optim.Adam(student.parameters()), h, DELTA_LIMIT*mean.tanh().numpy(),
                         latent.numpy(), 'cpu', rng, .25, epochs=1)
        self.assertAlmostEqual(scores['total_loss'], scores['action_loss']+.25*scores['latent_loss'], places=6)
        self.assertFalse(torch.equal(before, student.gru.weight_ih_l0))

    def test_ported_objectives_preserve_loss_and_freeze_labels(self):
        ratio = torch.tensor([.6, 1., 1.5, 1.4])
        adv = torch.tensor([-1., 2., 3., -4.])
        expected = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
        torch.testing.assert_close(ts_objectives.clipped_surrogate(ratio, adv), expected)
        z = torch.tensor([[1., 1.]], requires_grad=True)
        target = torch.tensor([[3., 5.]], requires_grad=True)
        loss = ts_objectives.history_encoder_loss(z, target, torch.tensor([2., 4.]))
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNone(target.grad)

    def test_gae_timeout_bootstraps_but_does_not_connect_episodes(self):
        adv, _ = gae(np.array([1., 10.]), np.array([4., 0.]), np.array([7., 9.]),
                     np.array([False, True]), np.array([True, False]), gamma=.5)
        np.testing.assert_allclose(adv, [.5, 10.])

    def test_teacher_checkpoint_to_student_bootstrap_and_dagger_on_fake_plant(self):
        class FakeEnvironment:
            def reset(self, case):
                self.case, self.tick = case, 0
                self.history = ObservationHistory()
                return self.history.push(np.zeros(OBS, np.float32), (0, 0), [0.]*MAX_DELAY)

            def step(self, action):
                self.tick += 1
                frame = np.zeros(OBS, np.float32)
                frame[8] = action
                obs = self.history.push(frame, (0, 0), [action]*MAX_DELAY)
                timeout = self.tick == 4
                return obs, 1.-abs(action), False, timeout, {'reason': 'time_limit' if timeout else ''}

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            teacher_out, student_out = Path(tmp)/'teacher', Path(tmp)/'student'
            teacher_out.mkdir()
            student_out.mkdir()
            common = dict(seed=3, scenes=(4,), speeds=(25,), device='cpu', lr=3e-4, delays=DELAYS)
            train(FakeEnvironment(), SimpleNamespace(**common, output=teacher_out, steps=16, rollout=8,
                                                    teacher=None, log_std=-3.2, critic_lr=3e-4, stage=5))
            teacher = teacher_out/'final_model.pt'
            train_student(FakeEnvironment(), SimpleNamespace(**common, output=student_out, teacher=teacher,
                          bootstrap=8, dagger_samples=8, dagger_rounds=1, latent_weight=.25, epochs=1))
            self.assertIsInstance(load(student_out/'final_model.pt', 'student'), Student)
            updates = [json.loads(x) for x in (student_out/'updates.jsonl').read_text().splitlines()]
            self.assertEqual([row['rollin'] for row in updates], ['teacher', 'student'])
            self.assertEqual(updates[1]['samples'], 16)
            with np.load(student_out/'dataset_1.npz') as data:
                self.assertEqual(data['history'].shape, (8, WINDOW, OBS))


if __name__ == '__main__':
    unittest.main()
