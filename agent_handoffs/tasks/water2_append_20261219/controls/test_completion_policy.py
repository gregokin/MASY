"""Genuine native parameter constructors; no physical event or device context."""
from pathlib import Path
from dataclasses import asdict, replace
from types import SimpleNamespace
import copy
import importlib.util
import unittest

import numpy as np
from maple_syrup.pond_event import PondCompletionPolicy

spec = importlib.util.spec_from_file_location('append_policy_under_test',Path(__file__).with_name('completion_policy.py'))
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
PLAN='3'*64


class CompletionParameters(unittest.TestCase):
    def setUp(self):
        self.base=PondCompletionPolicy(hold_s=1.,max_depth_change_m=1e-4,
            max_unit_discharge_m2_s=.001,deposit_mobile_at_flow_end=True)
        self.mask=np.array([[True,True,False],[True,True,False]])
        self.geometry=SimpleNamespace(nx=3,ny=2,dx_m=.25,dy_m=.25)
        self.old,self.revision=policy.legacy_module().build(self.base,self.mask,self.geometry,
            plan_sha256=policy.LEGACY_PLAN_SHA)

    def build(self,base=None,mask=None,revision=None):
        return policy.build(self.base if base is None else base,
            self.mask if mask is None else mask,self.geometry,
            prefix_revision=self.revision if revision is None else revision,plan_sha256=PLAN)

    def test_ordinary_constructor_and_restored_boundary_produce_same_identity(self):
        a,ar=self.build();b,br=self.build(base=self.old)
        self.assertEqual(asdict(a),asdict(b));self.assertEqual(ar,br)
        self.assertEqual(a.max_depth_m,2e-4)
        self.assertEqual(a.surface_volume_m3,self.old.surface_volume_m3)

    def test_only_maximum_changes_relative_to_actual_100um_policy(self):
        new,record=self.build(base=self.old)
        expected={**asdict(self.old),'max_depth_m':2e-4}
        self.assertEqual(asdict(new),expected)
        self.assertEqual(record['previous_native_policy'],asdict(self.old))
        self.assertEqual(record['effective_native_policy'],expected)
        self.assertEqual(record['applied_event_ids'],['water_2'])
        self.assertEqual(record['prefix_completion_revision'],self.revision)
        self.assertEqual(self.old.max_depth_m,1e-4)
        self.assertEqual(self.base.max_depth_m,1e-8)

    def test_actual_area_and_mask_are_reauthenticated(self):
        changed=self.mask.copy();changed[0,2]=True
        with self.assertRaises(ValueError):self.build(mask=changed)
        changed=self.mask.copy();changed[0,0]=False;changed[0,2]=True
        with self.assertRaises(ValueError):self.build(mask=changed)

    def test_no_hidden_change_to_another_native_completion_field(self):
        for name,value in [('hold_s',2.),('max_unit_discharge_m2_s',.002),
                           ('outlet_discharge_m3_s',1e-8),('max_depth_m',3e-4)]:
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.build(base=replace(self.old,**{name:value}))

    def test_inconsistent_prefix_record_refuses(self):
        changed=copy.deepcopy(self.revision);changed['controller_plan_sha256']='0'*64
        with self.assertRaises(ValueError):self.build(revision=changed)
        changed=copy.deepcopy(self.revision);changed['effective_native_policy']['max_depth_m']=2e-4
        with self.assertRaises(ValueError):self.build(revision=changed)

    def test_new_parameter_identity_requires_new_plan(self):
        _,first=self.build()
        _,second=policy.build(self.base,self.mask,self.geometry,prefix_revision=self.revision,plan_sha256='4'*64)
        self.assertNotEqual(first,second)
        self.assertEqual(first['effective_native_policy'],second['effective_native_policy'])


if __name__=='__main__':unittest.main()
