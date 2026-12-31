import json,threading,unittest
from http.client import HTTPConnection
from workbench.serve62 import create
from workbench.provider62 import build,encode,RESERVE,CAP

class ServiceTests(unittest.TestCase):
    def test_limits(self):
        self.assertLessEqual(RESERVE*CAP,1480000)
        p=dict(g=3,defect=5,goal=0,hold=10,fee=15,train=[0]*6,history=[[2,1.02,-.103,0.23,2]]*6,prior=[[1,0.15]]*4)
        self.assertLess(len(encode(build(p)))+96,2400)
        for bad in [dict(seed="CN02"),dict(history=[[1,1,2,3,"name"]]),dict(train=[float("nan")]*6),dict(prior=[[99,1]])]:
            with self.assertRaises(ValueError):build(p|bad)
        calls=[]
        def stub(key,packet):
            calls.append(packet)
            return {"ideas":{"a":"neutral(x)"}}
        with create(stub) as s:
            thread=threading.Thread(target=s.serve_forever,daemon=True)
            thread.start()
            try:
                def request(method,path,headers=None,body=None):
                    c=HTTPConnection(s.host,timeout=5)
                    c.request(method,path,body,headers or {})
                    res=c.getresponse()
                    data=res.read()
                    c.close()
                    self.assertNotIn(b"test-password",data)
                    return res.status
                self.assertEqual(request("GET","/"),404)
                self.assertEqual(request("GET","/"+s.route),200)
                payload=encode(dict(key="test-password",packet=p))
                headers={"Origin":"http://"+s.host,"X-Session":s.token,"Content-Type":"application/json"}
                for change in [dict(Origin="null"),{"X-Session":"x"},{"Host":"invalid"}]:
                    self.assertEqual(request("POST","/generate",headers|change,payload),403)
                self.assertEqual(request("POST","/generate",headers,"{}"),400)
                for expected in [200,200,200,429]:
                    self.assertEqual(request("POST","/generate",headers,payload),expected)
                self.assertEqual(calls,[p,p,p])
            finally:s.shutdown()
