"""Loopback classroom mode. A single serial worker. No provider connections."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json,sys
from demo7e import sample,execute,OUT,HOME
import numpy as np
from datetime import datetime,timezone
from uuid import uuid4
PORT=8757
HOST=f"127.0.0.1:{PORT}"
URL="http://"+HOST
LIMIT=64*1024**2
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def answer(self,code,msg="",mime="text/plain"):
        b=msg.encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(b)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.headers.get("Host")!=HOST:return self.answer(403)
        routes={"/":"index.html","/index.html":"index.html","/factor.html":"../../index.html"}
        if self.path not in routes:return self.answer(404)
        name=routes[self.path]
        self.answer(200,(HOME/name).read_text(encoding="utf8"),"text/html" if name.endswith(".html") else "text/plain")
    def do_POST(self):
        if self.path!="/demo" or self.headers.get("Origin")!=URL or self.headers.get("Host")!=HOST or self.headers.get("Content-Type")!="application/json":
            return self.answer(403)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=LIMIT:return self.answer(413)
            body=json.loads(self.rfile.read(n))
            seed=body["seed"]
            if type(seed)!=int or not 0<=seed<1000000:return self.answer(400)
            z=body.get("panel")
            source="synthetic" if z is None else "import"
            if z is None:z=sample(seed)
            else:
                for k in ("member","ind","prices","flags","star","final","growth","vol"):z[k]=np.asarray(z[k])
            data=execute(z)
            data.update(source=source,seed=seed if source=="synthetic" else None,created=datetime.now(timezone.utc).isoformat(),run=uuid4().hex)
            payload=json.dumps(data,allow_nan=False)
            folder=OUT/"demos"
            folder.mkdir(exist_ok=True)
            (folder/(data["run"]+".json")).write_text(payload,encoding="utf8")
        except Exception:return self.answer(400,"Please check panel layout.")
        self.answer(200,payload,"application/json")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    with HTTPServer(("127.0.0.1",PORT),Handler) as s:
        print(URL,flush=True)
        s.serve_forever()
