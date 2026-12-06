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
        status,b=self.request('GET','/api/bootstrap');self.assertEqual(status,200);self.token=b['csrf_token']

    def stop(self):
        self.server.shutdown();self.server.server_close();self.thread.join(3)

    def request(self,method,path,data=None,headers=None):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=20)
        h={'Content-Type':'application/json'}
        if getattr(self,'token',None):h['X-MSL-Token']=self.token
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


if __name__=='__main__':unittest.main()
