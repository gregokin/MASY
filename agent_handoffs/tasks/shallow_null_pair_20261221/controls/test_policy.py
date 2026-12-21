"""Meaningful event selection and native immutable-parameter checks."""
from dataclasses import asdict
from types import SimpleNamespace
import unittest
import numpy as np
from maple_syrup.pond_event import PondCompletionPolicy
import completion_policy as p


class Tests(unittest.TestCase):
    def setUp(self):
        self.base=PondCompletionPolicy(hold_s=1.,max_depth_change_m=1e-4,max_unit_discharge_m2_s=1e-3,deposit_mobile_at_flow_end=True)
        self.mask=np.ones((2,3),dtype=bool);self.g=SimpleNamespace(nx=3,ny=2,dx_m=.25,dy_m=.25)

    def test_native_limits_only(self):
        policies,record=p.build(self.base,self.mask,self.g,plan_sha256='1'*64)
        for event,policy in policies.items():
            fields=asdict(self.base);fields.update(max_depth_m=p.MAXIMA[event],surface_volume_m3=p.MEAN*.375)
            self.assertEqual(asdict(policy),fields)
        self.assertEqual(record['active_area_m2'],.375)

    def test_event_scope_and_cleanup(self):
        class Base:
            def water(s,event,*a,**k):return s.completion
            def restart_identity_fields(s):return {}
            def profile_record(s):return {}
        cls=p.run_type(Base,'1'*64,lambda:None);run=cls()
        run.mask=self.mask;run.context=SimpleNamespace(geometry=self.g);run.completion=self.base
        original=run.restart_identity_fields()
        for cursor,event in enumerate(('wind_1','water_1','wind_2','water_2')):
            run.next_event_index=cursor
            self.assertEqual(run.water(event).max_depth_m,2e-4 if event=='water_2' else 1e-4)
            self.assertEqual(run.completion.max_depth_m,1e-4)
            self.assertEqual(run.restart_identity_fields(),original)
        with self.assertRaises(ValueError):run.water('water_1')
        with self.assertRaises(ValueError):run.water('unknown')

    def test_exception_restores_static_carrier(self):
        class Base:
            def water(s,*a):raise RuntimeError('native refusal')
        cls=p.run_type(Base,'1'*64,lambda:None);run=cls()
        run.mask=self.mask;run.context=SimpleNamespace(geometry=self.g);run.completion=self.base;run.next_event_index=3
        with self.assertRaises(RuntimeError):run.water('water_2')
        self.assertEqual(run.completion.max_depth_m,1e-4)

    def test_wrong_base_or_footprint_refused(self):
        from dataclasses import replace
        for base,mask in ((replace(self.base,max_depth_m=1e-4),self.mask),
                          (self.base,np.zeros((2,3),dtype=bool)),(self.base,self.mask.astype(float))):
            with self.assertRaises(ValueError):p.build(base,mask,self.g,plan_sha256='1'*64)


if __name__=='__main__':unittest.main()
