"""Freeze matched physical files and explicit zero-shear records locally."""
from pathlib import Path
import json
import shutil
from contract import TASK,sha,read,publish,need


def main():
    references = {
        'full':(TASK.parent/'water2_append_20261219/inputs_01_LOCAL_ONLY',
            'c53cf1d94968f8a88990a18373b2442a7b1054c59f06e7ae5eb31827c93ed4e4'),
        'short':(TASK.parent/'shallow_basal_drainage_20261207/short_inputs_01_LOCAL_ONLY',
            '8daadd3073da75ff8c281e878ebedbc82c39696877d63d1e45a3b81c5b6a961c')}
    refs={};receipts={}
    for role,(source,expected) in references.items():
        before = read(source/'input_manifest.json',expected)
        target=TASK/(role+'_inputs_01_LOCAL_ONLY');target.mkdir(exist_ok=False)
        for name,digest in before['files'].items():
            need(sha(source/name)==digest,'original input changed: '+name)
            p=target/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,p)
        # Retain exactly the native closed four-row schema. Its scenario_kind is
        # 'wind' even at zero shear. The comparison label is separate and explicit.
        duration=600. if role=='full' else .1
        blocks=12 if role=='full' else 2
        for name,direction in [('wind_1.yaml',90.),('wind_2.yaml',270.)]:
            text='wind_forcing:\n  blocks:\n'+''.join(
                '  - shear_velocity_m_s: 0.0\n    direction_deg: '+str(direction)+'\n    duration_s: '+str(duration)+'\n'
                for _ in range(blocks))
            (target/name).write_text(text)
        shutil.copyfile(target/'wind_1.yaml',target/'case/wind.yaml')
        rain=600 if role=='full' else 2
        (target/'scenario.csv').write_text(
            '# schema=masy.bare_shallow_wind_water_wind_water_sequence.v1\n'
            f'# water_duration_s={rain}\n# water_intensity_mm_h=1080\n'
            '# event_chunk_s=1\n# max_event_calls=7200\n# max_recession_occurrences=16\n'
            '# water_movie_interval_s=10\n# recession_movie_interval_s=60\n'
            'event_id,event_type,event_file\nwind_1,wind,wind_1.yaml\nwater_1,water,\n'
            'wind_2,wind,wind_2.yaml\nwater_2,water,\n')
        manifest={**before,'schema':'masy.paired_bare_inputs.shallow_wind_loss_wtww.v1',
            'scenario_kind':'wind','controls':{**before['controls'],
                'wind_soil_water_policy':'remove_net_erosion',
                'hydraulics':read(references['full'][0]/'input_manifest.json',references['full'][1])['controls']['hydraulics']},
            'files':{name:sha(target/name) for name in before['files']},
            'provenance':{**before.get('provenance',{}),
                'comparison_kind':'null_water_null_water','source_manifest_sha256':expected,
                'zero_shear_velocity_m_s':0.,'null_blocks_per_period':blocks,
                'null_block_duration_s':duration,'avalanche_and_creep_remain_native':True,
                'no_real_wind_prefix_reused':True,
                'native_schema_note':'closed four-row wind schema; both wind records have exactly zero shear'}}
        if role=='full':
            need(manifest['genesis']==before['genesis'] and manifest['controls']==before['controls'],'matched physical authorities changed')
        changed=[name for name in before['files'] if sha(target/name)!=before['files'][name]]
        need(set(changed)<= {'wind_1.yaml','wind_2.yaml','case/wind.yaml','scenario.csv'},'non-forcing physical input changed')
        publish(target/'input_manifest.json',manifest)
        need(sha(source/'input_manifest.json')==expected,'original manifest changed during freeze')
        for name,digest in before['files'].items():need(sha(source/name)==digest,'original source changed during freeze')
        refs[role]=dict(path=str(target),sha256=sha(target/'input_manifest.json'))
        receipts[role]=dict(source_manifest_sha256=expected,changed_files=changed,
            unchanged_genesis=manifest['genesis'],null_period_duration_s=duration*blocks,
            storm_duration_s=rain,storm_intensity_mm_h=1080,physical_controls=manifest['controls'])
    publish(TASK/'input_refs_LOCAL_ONLY.json',refs)
    publish(TASK/'input_preparation_LOCAL_ONLY.json',receipts)


if __name__=='__main__':main()
