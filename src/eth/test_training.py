"""Controller isolation, predictor timing and finite-gradient checks without a solver."""
import unittest
import numpy as np
import torch

from .finetune import StudentPPO
from .learning import Student, Teacher
from .mentor import advice
from .protocol import OBS, PRIV, WINDOW, PRIV_SCALE
from .refine import paths, sample, rollout


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actor_cannot_see_privileged_data(self):
        torch.manual_seed(12)
        policy = StudentPPO(Student(), Teacher().critic, -3.8)
        x = torch.randn(3,WINDOW,OBS)
        p = torch.randn(3,PRIV,requires_grad=True)
        a,z = policy(x,p)
        b,w = policy(x,-p)
        torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        torch.testing.assert_close(z,w,atol=0.,rtol=0.)
        self.assertFalse(torch.allclose(policy.value(x,p),policy.value(x,-p)))
        a.square().mean().backward()
        self.assertIsNone(p.grad)
        self.assertTrue(all(t.grad is None for t in policy.critic.parameters()))

    def test_reference_predictor(self):
        for speed in (25,36):
            for lag in range(16):
                x = np.zeros(PRIV)
                x[6] = speed/3.6
                x[-1] = lag
                self.assertEqual(advice(x/PRIV_SCALE),0.)
                x[0] = .5
                positive = advice(x/PRIV_SCALE)
                self.assertLess(positive,0.)
                x[0] = -.5
                self.assertAlmostEqual(advice(x/PRIV_SCALE),-positive)
                x[0] = 0.
                x[-2] = 10.
                if lag < 15:
                    self.assertEqual(advice(x/PRIV_SCALE),0.)
                else:
                    self.assertLess(advice(x/PRIV_SCALE),0.)

    def test_distill_rollout_keeps_teacher_frozen(self):
        torch.manual_seed(42)
        teacher = Teacher().requires_grad_(False)
        courses = paths()
        for corners in (False,True):
            model = Student()
            data = sample(np.random.default_rng(1),courses,6,45,'cpu',corners)
            self.assertTrue((data[-1].diff(dim=0)<=1).all())
            objective,metrics = rollout(model,teacher,data,.3,corners,.2)
            objective.backward()
            self.assertTrue(torch.isfinite(metrics).all())
            self.assertTrue(all(torch.isfinite(t.grad).all() for t in model.parameters()))
            self.assertTrue(all(t.grad is None for t in teacher.parameters()))

    def test_delayed_reward_trace(self):
        from .cli import collect_ppo
        from .protocol import Case, DELAYS
        obs = (np.zeros((WINDOW,OBS),np.float32),np.zeros(OBS,np.float32),np.zeros(PRIV,np.float32))
        class Trial:
            case = Case(6,36,DELAYS[5],(1,2))
            tick = 0

            def step(self,action):
                self.tick+=1
                return obs,float(self.tick==31),False,False,dict(reason='')

        actor=StudentPPO(Student(),Teacher().critic,-3.8)
        for param in actor.critic.parameters():
            torch.nn.init.zeros_(param)
        for decay in (.95,.985):
            _,data,*_ = collect_ppo(Trial(),actor,obs,None,31,history_policy=True,gae_lambda=decay)
            self.assertAlmostEqual(float(data[4][0]),(.99*decay)**30,places=5)

    def test_turn_sampling_keeps_the_normal_curriculum(self):
        from .finetune import TurnCurriculum, Curriculum
        from .protocol import DELAYS
        sampler = TurnCurriculum(687,DELAYS)
        normal = Curriculum(687, range(1,7), (25,36), DELAYS)
        seen = set()
        for i in range(72):
            original=sampler.next()
            self.assertEqual(original,normal.next())
            seen.add((original.scene,original.speed_kmh,original.bounds))
            curve=sampler.next()
            self.assertIn(curve.scene,(5,6))
            self.assertIn(curve.speed_kmh,(25,36))
            self.assertIn(curve.bounds,DELAYS)
            self.assertTrue(0.<=curve.start_fraction<=1.)
            self.assertEqual(curve.segment_m,180.)
        self.assertEqual(len(seen),72)

    def test_paired_comparison(self):
        from .compare_students import shared
        a = dict(station_m=np.array([.1,.5,.5,.45,1.]),ey_m=np.array([1.,1.,5.,7.,1.]),
                 sensor_delay=np.array([0,1,2,3,4]),actuator_delay=np.array([1,2,3,4,5]))
        b = dict(station_m=np.array([.1,.2,.3,.4,.5,1.,1.5]),ey_m=np.zeros(7),
                 sensor_delay=np.arange(7),actuator_delay=np.arange(1,8))
        end,scores=shared(a,b)
        self.assertEqual(end,1.)
        self.assertEqual(scores,[1.,0.])
        b['sensor_delay'][0]=1
        with self.assertRaises(AssertionError):
            shared(a,b)

    def test_excursion_duration_and_recovery(self):
        from .excursions import intervals,blocks,project
        from .protocol import DT
        e = np.r_[1.1,-2.5,.5,.5,np.full(6,.7),np.zeros(20),1.2]
        t = DT*np.arange(1,len(e)+1)
        trace = dict(time_s=t,station_m=t*10,ey_m=e,x_m=t*10,y_m=e)
        got = intervals(trace)
        self.assertEqual(len(got),2)
        self.assertEqual(got[0]['duration_s'],2*DT)
        self.assertAlmostEqual(got[0]['recovery_s'],9*DT)
        self.assertEqual(got[1]['recovery_s'],'')
        self.assertEqual(len(blocks(e>10)),0)
        grid = np.arange(0.,20.,.1)
        path = (grid,np.column_stack([grid,grid*0.]))
        self.assertAlmostEqual(project(path,trace),0.)
        trace['y_m'] = e+.2
        with self.assertRaises(ValueError):
            project(path,trace)

    def test_window_matches_screen_delay_stream(self):
        from .challenge import select
        from .protocol import DelaySchedule
        rows = [dict(scene=6,start=1780,speed=36,model='frozen',delay=5,peak=i,seed=370907+13*i)
                for i in range(8)]
        (case,start,peak),=select(rows,1)
        self.assertEqual(case.seeds,(370998,372034))
        self.assertEqual(case.segment_m,195.)
        self.assertLess(abs(start-1780.),.11)
        self.assertEqual(peak,7.)
        self.assertEqual(DelaySchedule(case).current,(10,10))
        rows[0]['scene']=7
        with self.assertRaises(ValueError):
            select(rows,1)

    def test_search_folds_into_unchanged_student(self):
        from .response_search import Population, folded, costs, scenarios
        net=Student().eval()
        weight=torch.linspace(-.7,.4,18)
        params=torch.stack([weight,torch.zeros_like(weight)])
        x=torch.randn(8,WINDOW,OBS)
        with torch.no_grad():
            y,z=Population(net,params,4)(x)
            for i,ref in enumerate((folded(net,weight),net)):
                sl=slice(4*i,4*(i+1))
                mean,latent=ref(x[sl])
                torch.testing.assert_close(mean,y[sl],atol=2.e-6,rtol=1.e-5)
                torch.testing.assert_close(latent,z[sl],atol=2.e-6,rtol=1.e-5)
        d=scenarios(np.random.default_rng(921),paths(),12,336,2,'cpu')
        self.assertEqual(d[0][:12],d[0][12:])
        self.assertTrue(torch.equal(d[1][:12],d[1][12:]))
        self.assertTrue(torch.equal(d[2][:,:12],d[2][:,12:]))
        trace=np.zeros((336,24,3))
        trace[5,15,0]=np.nan
        score=costs(trace,params.numpy(),12)[0]
        self.assertGreater(score[1],score[0])

    def test_training_turn_cases(self):
        import argparse
        from .drive import cases
        from .protocol import DELAYS
        a=argparse.Namespace(scenes=[5,6],speeds=[36],delays=[5],segments=20,seed=9701,fit_turns=True)
        batch=list(cases(a))
        self.assertEqual(batch,list(cases(a)))
        self.assertEqual(len(set(c.key for c in batch)),20)
        self.assertEqual({c.scene for c in batch},{5,6})
        self.assertTrue(all(c.segment_m==195. and 0.<c.start_fraction<1. and c.bounds==DELAYS[5] for c in batch))

    def test_parameter_interpolation(self):
        from .interpolate import interpolate
        a,b=Student(),Student()
        before=a.convs[0].weight.detach().clone()
        out=interpolate(a,b,.25)
        for dst,l,r in zip(out.parameters(),a.parameters(),b.parameters()):
            torch.testing.assert_close(dst,.75*l+.25*r)
        torch.testing.assert_close(before,a.convs[0].weight)
        with self.assertRaises(ValueError):
            interpolate(a,b,1.01)

    def test_search_regular_guard(self):
        from .response_search import costs
        t=np.zeros((16,24,3))
        t[:,:3,0]=.4
        t[4,10,0]=6.
        q=np.zeros((2,18))
        costs0=costs(t,q,12)[0]
        scores=costs(t,q,12,conserve=True)[0]
        self.assertGreater(scores[0],costs0[0])
        self.assertEqual(scores[1],0.)

    def test_training_hard_selection(self):
        from unittest.mock import patch
        from .response_search import mine
        trace=np.zeros((32,12,3))
        trace[29,:,0]=[20,10,5,3,1,2,6,-9,2,3,4,7]
        pool=list(range(12)),torch.arange(12)[:,None],torch.arange(12)[None,:,None]
        with patch('eth.response_search.simulate',return_value=trace):
            specs,roads,lag=mine(None,None,pool,6,2)
        self.assertEqual(specs,[4,5,6,0,1,7]*2)
        self.assertEqual(specs,roads[:,0].tolist())
        self.assertEqual(specs,lag[0,:,0].tolist())

    def test_replay_raw_windows(self):
        from .export_student import raw_windows
        from .protocol import SCALE
        x=torch.arange((WINDOW+2)*OBS,dtype=torch.float32).reshape(-1,OBS)
        rows=[{f'input_{i}':str(float(v)) for i,v in enumerate(row)} for row in x]
        w=raw_windows(rows)
        self.assertEqual(w.shape,(WINDOW+2,WINDOW,OBS))
        raw=x*torch.from_numpy(SCALE)
        torch.testing.assert_close(w[0],raw[:1].expand(WINDOW,-1))
        torch.testing.assert_close(w[-1],raw[2:])
        torch.testing.assert_close(w[:,-1],raw)
        torch.testing.assert_close(w[3,-4:],raw[:4])

    def test_release_gate(self):
        from .export_student import require_full,SimulationPolicy
        from .protocol import SCALE
        trials=[dict(scene=s,speed=v,delay=d,seed=123,finished=1,reason='finish')
                for s in range(1,8) for v in (25,36) for d in range(6)]
        require_full(trials)
        for bad in [trials[:-1],trials[:-1]+[trials[0]],trials[:-1]+[dict(trials[-1],seed=2)],
                    trials[:-1]+[dict(trials[-1],finished=0)]]:
            with self.assertRaises(ValueError):
                require_full(bad)
        net=Student().eval()
        policy=SimulationPolicy(net)
        x=torch.randn(WINDOW,OBS)
        torch.testing.assert_close(policy(x*torch.from_numpy(SCALE)),5.*net(x[None])[0][0].tanh())
        with self.assertRaises(ValueError):
            policy(x[1:])
        x[0,1]=torch.nan
        with self.assertRaises(ValueError):
            policy(x)

    def test_timing_label_is_training_only(self):
        from .refine import timing_penalty
        v=torch.tensor([7.,10.])
        road=torch.full((32,2),.1,requires_grad=True)
        aligned=torch.tensor([15.,16.699244]).expand(32,2)
        self.assertLess(float(timing_penalty(road,aligned,v)),1e-6)
        wrong=torch.zeros(32,2,requires_grad=True)
        loss=timing_penalty(road,wrong,v)
        loss.backward()
        self.assertGreater(float(loss.detach()),0.)
        self.assertTrue((wrong.grad<0).all())
        self.assertIsNone(road.grad)

    def test_recovery_subset(self):
        from .refine import add_recovery_cases
        courses=paths()
        rng=np.random.default_rng(49)
        data=sample(rng,courses,32,180,'cpu',True,True)
        old = [a.clone() for a in data]
        add_recovery_cases(rng,courses,data)
        self.assertTrue(torch.isfinite(data[1]).all())
        for i in (0,1,2,3):
            self.assertTrue(torch.equal(old[i][12:],data[i][12:]))
        self.assertTrue(torch.equal(old[-1][:,12:],data[-1][:,12:]))
        self.assertTrue((data[-1].diff(dim=0)<=1).all())
        self.assertTrue((data[-1]>=0).all() and (data[-1]<=15).all())
        self.assertGreater(float(data[1][:12].abs().max()),.08)

    def test_targeted_screen_same_ages(self):
        from .corner_screen import setup
        general=setup(811,2,1.,acute=True)
        targeted=setup(811,2,1.,acute=True,extreme_only=True)
        selected=[i for i,(_,_,v,d,_) in enumerate(general[0]) if v==36 and d==5]
        self.assertEqual(len(targeted[0]),6)
        self.assertEqual(targeted[0],[general[0][i] for i in selected])
        self.assertTrue(torch.equal(general[1][selected],targeted[1]))
        self.assertTrue(torch.equal(general[2][:,selected],targeted[2]))
        with self.assertRaises(ValueError):
            setup(811,2,1.,extreme_only=True)

    def test_long_approach_sampling(self):
        from .refine import add_recovery_cases
        courses=paths()
        rng=np.random.default_rng(781)
        n,ticks=144,336
        k=3*n//8
        short=sample(rng,courses,8,210,'cpu',True,True)
        with self.assertRaises(ValueError):
            add_recovery_cases(rng,courses,short,long_approach=True)
        data=sample(rng,courses,n,ticks,'cpu',True,True)
        old=[a.clone() for a in data]
        add_recovery_cases(rng,courses,data,long_approach=True)
        self.assertTrue(all(torch.isfinite(a).all() for a in data))
        for i in (0,1,2,3):
            self.assertTrue(torch.equal(data[i][k:],old[i][k:]))
        lag=data[-1]
        self.assertTrue(torch.equal(lag[:,k:],old[-1][:,k:]))
        self.assertTrue((lag.diff(dim=0)<=1).all())
        self.assertTrue((lag>=0).all() and (lag<=15).all())
        late=lag[145:260,:k,1]
        held=(late==15).unfold(0,24,1).all(-1).any(0)
        self.assertGreaterEqual(int(held.sum()),5)
        self.assertTrue((data[1][:k,450:625].abs().amax(1)>.08).any())
        high=int((lag[0,:k,1]>=10).sum())
        add_recovery_cases(rng,courses,data,long_approach=True,mixed_lag=True)
        self.assertLess(int((data[-1][0,:k,1]>=10).sum()),high)
        self.assertTrue(torch.equal(data[-1][:,k:],old[-1][:,k:]))

    def test_staggered_delays(self):
        from .refine import shifted_targets,add_recovery_cases
        target=np.array([[10,15],[11,12],[12,10],[11,12],[3,4]])
        lag=shifted_targets(target,np.array([1,1,1,1,0],bool),
                            np.array([-25,-12,1,16,-9]),np.tile([14,15],(5,1)))
        np.testing.assert_array_equal(lag,[[14,13],[14,15],[12,15],[11,12],[3,4]])
        self.assertEqual(target[0,1],15)
        rng=np.random.default_rng(173)
        tracks=paths()
        data=sample(rng,tracks,64,320,'cpu',True,True)
        old=data[-1].clone()
        add_recovery_cases(rng,tracks,data,long_approach=True,staggered=True)
        self.assertTrue((data[-1].diff(dim=0)<=1).all())
        self.assertTrue(torch.equal(old[:,24:],data[-1][:,24:]))
        self.assertTrue((data[-1][:,:24,1]==15).any())
        with self.assertRaises(ValueError):
            add_recovery_cases(rng,tracks,data,long_approach=True,staggered=True,mixed_lag=True)

    def test_truncate_keeps_full_dynamics(self):
        rng=np.random.default_rng(920)
        fit={v:dict(cap=1.,knots=[.25,.4,.55,.7,.8],
                    coef=rng.normal(0.,.04,(10,3)).tolist()) for v in ('25','36')}
        x=sample(rng,paths(),8,116,'cpu',True,True)
        model=Student()
        teacher=Teacher().requires_grad_(False)
        def trial(block):
            return rollout(model,teacher,x,.2,True,.3,True,fit,recovery=True,backprop_ticks=block)
        with self.assertRaises(ValueError):
            trial(12)
        with torch.no_grad():
            base,metrics=trial(0)
        loss,actual=trial(50)
        torch.testing.assert_close(loss,base)
        torch.testing.assert_close(actual,metrics)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_wide_response_separates_wheel_from_tire_force(self):
        from .identify import identify,held_errors
        rng=np.random.default_rng(127)
        inputs=rng.uniform(-1.5,1.5,size=(1600,4))
        inputs[:,3]=inputs[:,2]*.9+rng.uniform(-.15,.15,size=len(inputs))
        force=np.clip(inputs[:,2],-.95,.95)
        data=np.column_stack((inputs,.2*inputs[:,0]+.2*force,.5*inputs[:,1]+.1*force,inputs[:,2]))
        fit=identify(data[:1200],36,wide=True)
        self.assertLess(fit['radius'],.98)
        errors=held_errors(fit,data[1200:])
        self.assertGreater(errors['over20']['count'],50)
        self.assertLess(errors['over20']['wheel_deg'],1.e-8)
        self.assertEqual(len(fit['coef']),len(identify(data[:1200],25,wide=True)['coef']))

    def test_calibration_basis_and_gradients(self):
        from .identify import basis, response, response_parameters

        rng = np.random.default_rng(172)
        setup = {v:dict(cap=.98 if v=='36' else 1.4,knots=[.25,.4,.55,.7,.8],
                        coef=rng.normal(0.,.05,(10,3)).tolist()) for v in ('25','36')}
        raw = rng.uniform(-1.5,1.5,size=(40,4))
        matrix = torch.tensor(raw,requires_grad=True)
        beta,r,applied,previous = matrix.T
        v = torch.tensor([25./3.6]*20+[10.]*20,dtype=torch.float64)
        pars = response_parameters(setup,v)
        nb,nr,wheel = response(pars,beta/10,r,applied*20,previous*20)
        actual = torch.stack([nb*10,nr,wheel/20],1)
        expected = np.vstack([basis(x,f['knots'],f['cap'])@np.asarray(f['coef'])
                              for f,x in zip(setup.values(),np.split(raw,2))])
        np.testing.assert_allclose(actual.detach().numpy(),expected,atol=1e-12)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(matrix.grad).all())
        teacher = Teacher().requires_grad_(False)
        model = Student()
        x = sample(rng,paths(),12,40,'cpu',True,True)
        loss,metrics = rollout(model,teacher,x,.2,True,.3,True,setup,recovery=True,anticipate=True)
        loss.backward()
        self.assertTrue(torch.isfinite(metrics).all())
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in model.parameters()))
        self.assertTrue(all(t.grad is None for t in teacher.parameters()))


if __name__ == '__main__':
    unittest.main()
