"""Actual loopback API tests; no physics and no externally exposed service."""
from pathlib import Path
import http.client
import json
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from masy.gui.service import Service
from masy.gui.server import make_server


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.service=Service(self.temp.name, {'maple':'/missing','syrup':'/missing','leaf':'/missing'})
        self.patch=mock.patch.object(self.service.native,'call',return_value={'manual_parameters':False,'native_validation':False,'details':['Test worker']})
        self.patch.start();self.addCleanup(self.patch.stop)
        self.server=make_server(self.service,0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.stop)
        self.port=self.server.server_address[1]
        status,b=self.request('GET','/api/bootstrap');self.assertEqual(status,200);self.token=b['csrf_token'];self.scope=b['library']['scope']

    def stop(self):
        self.server.shutdown();self.server.server_close();self.thread.join(3)

    def request(self,method,path,data=None,headers=None):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=20)
        h={'Content-Type':'application/json'}
        if getattr(self,'token',None):h['X-MSL-Token']=self.token
        if getattr(self,'scope',None):h['X-MSL-Library']=self.scope
        h.update(headers or {})
        raw=json.dumps(data) if data is not None else None
        c.request(method,path,body=raw,headers=h);r=c.getresponse();body=r.read();status=r.status;c.close()
        return status,json.loads(body)

    def test_loopback_create_reopen_and_conflict(self):
        status,case=self.request('POST','/api/cases',{'name':'HTTP','mode':'maple'});self.assertEqual(status,200)
        status,c=self.request('GET','/api/cases/'+case['id']);self.assertEqual(c,case)
        status,new=self.request('PUT','/api/cases/'+case['id'],{'base_revision':1,'name':'Updated'});self.assertEqual(new['revision'],2)
        status,error=self.request('PUT','/api/cases/'+case['id'],{'base_revision':1,'name':'Stale'});self.assertEqual(status,409)

    def test_cross_origin_and_missing_token_cannot_write(self):
        for headers in ({'X-MSL-Token':''},{'Origin':'https://elsewhere.example'},{'Host':'attacker.example:'+str(self.port)}):
            status,_=self.request('POST','/api/cases',{'name':'No','mode':'maple'},headers)
            self.assertEqual(status,403)
        self.assertEqual(self.service.store.list_cases(),[])

    def test_browser_numeric_guards_and_boolean_types_over_http(self):
        # JavaScript JSON.stringify writes parsed 1.0/0.0 as 1/0. Send those
        # browser values through the real endpoint against float-authored YAML.
        files={'case.yaml':'x: 1.0\nvalues: [0.0, 1.0]\nflag: true\n','model.yaml':'{}\n','wind.yaml':'{}\n'}
        status,result=self.request('POST','/api/editor/render',{'files':files,'edits':[
            {'file':'case.yaml','path':['x'],'value':2,'expect':1},
            {'file':'case.yaml','path':['values',0],'op':'remove','expect':0},
        ]})
        self.assertEqual(status,200,result)
        status,parsed=self.request('POST','/api/editor/parse',{'files':result['files']})
        self.assertEqual(status,200)
        self.assertEqual(parsed['documents']['case.yaml'],{'x':2,'values':[1.0],'flag':True})
        for path,expected in ((['x'],1),(['flag'],1)):
            status,_=self.request('POST','/api/editor/render',{'files':result['files'],'edits':[
                {'file':'case.yaml','path':path,'value':3,'expect':expected}]})
            self.assertEqual(status,409)

    def test_get_has_no_mutating_route_and_static_traversal_is_refused(self):
        for path in ('/api/cases','/../store.py','/api/cases/../../export'):
            status,_=self.request('GET',path);self.assertEqual(status,404)

    def test_library_scope_refuses_stale_tabs_and_schedule_routes_save_exact_versions(self):
        status,original=self.request('POST','/api/cases',{'name':'Original','mode':'maple'})
        self.assertEqual(status,200)
        previous=self.service.store
        destination=str(Path(self.temp.name)/'another-library')
        status,opened=self.request('POST','/api/libraries/open',{'path':destination,'create':True})
        self.assertEqual(status,200,opened)
        for method,path,data in [('POST','/api/cases',{'name':'Stale','mode':'maple'}),
                                 ('GET','/api/cases/'+original['id'],None),
                                 ('GET','/api/cases/'+original['id']+'/export',None)]:
            status,error=self.request(method,path,data)
            self.assertEqual((status,error['error']['code']),(409,'library_changed'))
        self.assertEqual(previous.get(original['id']),original)
        self.scope=opened['bootstrap']['library']['scope']
        status,case=self.request('POST','/api/cases',{'name':'Destination','mode':'maple'})
        self.assertEqual(status,200)
        document={'schema':'masy.dense_schedule.v1','events':[{'kind':'wind','duration_s':5.,'shear_velocity_m_s':.3,'direction_deg_cw_from_north':0.}]}
        status,schedule=self.request('POST','/api/schedules',{'name':'Sequential','schedule':document})
        self.assertEqual(status,200,schedule)
        status,attached=self.request('POST','/api/cases/'+case['id']+'/schedule',{'base_revision':case['revision'],'schedule_id':schedule['schedule_id'],'schedule_revision':1})
        self.assertEqual(status,200,attached)
        self.assertFalse(attached['execution_ready'])
        status,duplicate=self.request('POST','/api/cases/'+case['id']+'/duplicate',{})
        self.assertEqual(status,200,duplicate)
        self.assertEqual(duplicate['schedule_binding'],attached['case']['schedule_binding'])
        self.assertEqual(duplicate['files'],case['files'])
        status,stale=self.request('PUT','/api/schedules/'+schedule['schedule_id'],{'base_revision':True,'name':'No'})
        self.assertEqual(status,400,stale)
        raw = json.dumps(document).replace('5.0', '-0.0')
        status,invalid = self.request('POST','/api/schedules/parse',{'text':raw})
        self.assertEqual((status,invalid['error']['code']),(400,'schedule_value'))


if __name__=='__main__':unittest.main()
