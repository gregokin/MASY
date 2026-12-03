"""Root's concrete bounded preauthorization after independent qualification."""
from pathlib import Path
import json,hashlib,subprocess,os
T=Path(__file__).resolve().parent;ROOT=Path('/home/okin/MASY')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
selection=json.loads((T/'final_review_source_selection.json').read_bytes())
submitted={}
for original,item in selection.items():
 assert sha(original)==item['sha256']==sha(item['submitted']),original
 submitted[original]=item['sha256'];submitted[item['submitted']]=item['sha256']
for path in (T/'final_review_author').rglob('*'):
 if path.is_file():submitted[str(path)]=sha(path)
ref=json.loads((T/'native_runtime_02/prepared.json').read_bytes())['lock']
checkpoint=json.loads((T/'fresh_restart_preflight_01_LOCAL_ONLY/model/last_checkpoint.json').read_bytes())
assert sha(checkpoint['path'])==checkpoint['sha256']
receipts={}
for name in ('n1_cpu_test_receipt_02_LOCAL_ONLY.json','n2_host_test_receipt_01.json','n2_gpu_test_receipt_03_LOCAL_ONLY.json','n1_gpu_test_receipt_03_LOCAL_ONLY.json','small_fresh_receipt_01_LOCAL_ONLY.json','original_wind2_roundtrip_receipt_LOCAL_ONLY.json','environment_recheck_preparation_LOCAL_ONLY.json'):
 path=T/name;item=json.loads(path.read_bytes())
 if 'exit_code' in item:assert item['exit_code']==0,name
 if 'passed' in item:assert item['passed'] is True,name
 if 'complete' in item:assert item['complete'] is True,name
 receipts[str(path)]=sha(path)
roundtrip=json.loads((T/'original_wind2_roundtrip_receipt_LOCAL_ONLY.json').read_bytes())
assert roundtrip['physical_arrays_equal']==30 and roundtrip['wind_blocks_executed']==0 and roundtrip['water_steps_executed']==0
supervisor=T.parent/'per_event_supervision_20261201/controls/supervisor.py'
controls={str(path):sha(path) for path in (supervisor,T/'controls/restart_supervisor.py',T/'launch_final_water.py',T/'conditional_review_and_run.py',T/'launch_claude.py',T/'final_review_prompt_01.md',T/'final_review_source_selection.json',T/'native_runtime_02/prepared.json',T/'native_runtime_02/qualification.json',Path(ref['path']),Path(checkpoint['path']))}
old=json.loads((T.parent/'second_water_retry_20261202/guard_config_01.json').read_bytes())
run=T/'final_water_from_wind2_01_LOCAL_ONLY'
assert not run.exists()
old.update(event_ids=['water_2'],run_dir=str(run),expected_model_entry='launch_final_water.py',state_path=str(T/'final_water_guard_state_LOCAL_ONLY.json'),exit_path=str(T/'final_water_guard_exit_LOCAL_ONLY.json'),command=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(T/'launch_final_water.py'),'{run}'],environment={})
old['expected_sha256']={k:v for k,v in controls.items() if not k.endswith('final_review_source_selection.json')}
assert len(old['expected_sha256'])<60
path=T/'final_water_guard_template.json';path.write_text(json.dumps(old,indent=2)+'\n');controls[str(path)]=sha(path)
# The standalone adapter's imported module binds only the event roster to the
# verified remainder; all original production resource constants are unchanged.
import importlib.util,sys
spec=importlib.util.spec_from_file_location('root_actual_guard_config',supervisor);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
module.EVENT_IDS=('water_2',);cfg=module.load_config(str(path),'spawn')
assert cfg.event_wall_s==144000 and cfg.cpu_soft_s==576000 and cfg.rss_limit_bytes==6<<30
actual_policy={
 'schema':'masy.conditional_restart_acceptance.v1','codex_pre_authorized':True,
 'authorized_scope':'exact accepted source publication plus final-water-only retry from original wind2; no earlier transport, physics changes, different GPU, new source selection or automatic error retry',
 'earliest_review_utc':'2026-12-03T04:22:00+00:00','ready_grace_s':3600,'claude_wall_limit_s':1800,
 'runtime_lock':ref,'restart_checkpoint':checkpoint,
 'inputs':{'path':str(T.parent/'paired_rotated_crop_runs_20261201/inputs_wind_02_LOCAL_ONLY'),'sha256':'fc1aabe96fc4887d671a0b7a74f41c939459bfbfa4530919d2e4a385e5a7aab5'},
 'environment_manifest':{'path':str(T.parent/'second_water_retry_20261202/environment_manifest_LOCAL_ONLY.json'),'sha256':'6cec3b95b82bd1dc14063da517f01cbf31341197cfc73e170b0fd021db0f64f5'},
 'submitted_sources':submitted,'controls':controls,'verification_receipts':receipts,
 'supervisor':{'path':str(supervisor),'sha256':sha(supervisor)},'guard_template':str(path),'run_directory':str(run),
 'repositories':[
  {'path':str(T/'syrup_worktree'),'branch':'integration/masy-accepted-restart-20261202','expected_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=T/'syrup_worktree',text=True).strip()},
  {'path':str(ROOT),'branch':'integration/masy-irregular-20261123','expected_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'record_acceptance_docs':True}],
 'owned_docs':{str(T/name):sha(T/name) for name in ('current_prompt.md','claude_report.md','codex_review.md','verification.md','orchestration_state.md')}
}
assert actual_policy['repositories'][0]['expected_head']=='370fbdcff518be1ae146adb45466d446f1d4ba69'
path=T/'conditional_acceptance_policy.json';path.write_text(json.dumps(actual_policy,indent=2)+'\n')
path.chmod(0o444)
receipt={'path':str(path),'sha256':sha(path),'review_source_files':len(list((T/'final_review_author').rglob('*'))),'production_guard_config_validated':True,'water2_only':True}
(T/'automatic_policy_reference_LOCAL_ONLY.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
