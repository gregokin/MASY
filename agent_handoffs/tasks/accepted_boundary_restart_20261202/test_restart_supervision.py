from pathlib import Path
import importlib.util,json,sys
import pytest
T=Path(__file__).resolve().parent

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
adapter=load('restart_adapter_test',T/'controls/restart_supervisor.py')
base=load('original_supervisor_test',T.parent/'per_event_supervision_20261201/controls/supervisor.py')


def test_final_water_guard_uses_new_launch_clock_and_preserves_real_prefix(tmp_path):
 model=tmp_path/'model';model.mkdir();history=model/'surface_history_LOCAL_ONLY';history.mkdir();(history/'index.jsonl').write_text('')
 cls=adapter.projected_metadata_class(base,('wind_1','water_1','wind_2'))
 metadata=cls(str(tmp_path),('water_2',))
 clock=base.EventClock(('water_2',),144000,1000.0)
 for full,expected in [([],None),(['wind_1','water_1','wind_2'],[]),(['wind_1','water_1','wind_2','water_2'],['water_2'])]:
  raw=json.dumps({'accepted_events':[{'event_id':x} for x in full],'counters':{'wind_blocks':0},'stage':'storm','active_event':'water_2'})
  (model/'progress.json').write_text(raw)
  ids,mtimes,errors=metadata.poll()
  assert ids==expected and not mtimes
  clock.observe(ids,mtimes,1010.0,20.0)
  assert clock.current_event_id=='water_2' and clock.elapsed(20.0)==10.0
  assert (model/'progress.json').read_text()==raw
 assert clock.resolved and clock.accepted==1
 assert clock.expired(144011.0)


def test_foreign_progress_and_wrong_remaining_roster_refuse(tmp_path):
 model=tmp_path/'model';model.mkdir()
 cls=adapter.projected_metadata_class(base,('wind_1','water_1','wind_2'))
 with pytest.raises(base.MetadataError):cls(str(tmp_path),('wind_1','water_2'))
 metadata=cls(str(tmp_path),('water_2',))
 (model/'progress.json').write_text(json.dumps({'accepted_events':[{'event_id':'wind_1'},{'event_id':'wind_2'}]}))
 ids,_,errors=metadata.poll()
 assert ids is None and errors


def test_production_config_accepts_only_verified_remaining_roster(tmp_path, monkeypatch):
 # Exercise the actual production config parser with its fixed resource policy.
 original=Path(base.SELF_PATH)
 import hashlib
 doc=json.loads((T.parent/'second_water_retry_20261202/guard_config_01.json').read_bytes())
 doc.update(event_ids=['water_2'],run_dir=str(tmp_path/'not_created_run'),
            state_path=str(tmp_path/'state.json'),exit_path=str(tmp_path/'exit.json'),
            command=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(T/'launch_final_water.py'),'{run}'],
            expected_model_entry='launch_final_water.py',expected_sha256={str(original):hashlib.sha256(original.read_bytes()).hexdigest()})
 monkeypatch.setattr(base,'EVENT_IDS',('water_2',))
 path=tmp_path/'config.json';path.write_text(json.dumps(doc))
 config=base.load_config(str(path),'spawn')
 assert config.event_ids==('water_2',) and config.event_wall_s==144000
 assert config.cpu_soft_s==576000 and config.rss_limit_bytes==6<<30
 doc['event_ids']=['wind_1','water_1','wind_2','water_2'];path.write_text(json.dumps(doc))
 with pytest.raises(base.Refusal):base.load_config(str(path),'spawn')
