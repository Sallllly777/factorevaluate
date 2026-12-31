"""Single-user loopback only. No directory or file endpoints and no credential store."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets, json, threading, webbrowser
from workbench.provider62 import ensure,propose,build,encode

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def send_data(self,status,body=b"",mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","frame-ancestors 'none'; object-src 'none'")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s=self.server
        if self.headers.get("Host")!=s.host or self.path!="/"+s.route:
            return self.send_data(404)
        return self.send_data(200,s.page,"text/html")

    def do_POST(self):
        s=self.server
        if (self.path!="/generate" or self.headers.get("Host")!=s.host
            or self.headers.get("Origin")!="http://"+s.host
            or self.headers.get("X-Session")!=s.token
            or self.headers.get("Content-Type")!="application/json"):
            return self.send_data(403)
        try:
            size=int(self.headers.get("Content-Length","0"))
            ensure(0<size<=2400 and not self.headers.get("Transfer-Encoding"))
            obj=json.loads(self.rfile.read(size))
            ensure(set(obj)=={"key","packet"})
            build(obj["packet"])
        except Exception:
            return self.send_data(400)
        with s.guard:
            if not s.left:return self.send_data(429)
            s.left-=1
        try:
            result=s.provider(obj["key"],obj["packet"])
            body=encode(result).encode()
        except Exception as exc:
            return self.send_data(401 if str(exc)=="HTTP 401" else 502)
        return self.send_data(200,body)

def create(provider=propose):
    s=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    s.host="127.0.0.1:"+str(s.server_port)
    s.route,s.token=secrets.token_urlsafe(24),secrets.token_urlsafe(32)
    s.left,s.guard,s.provider=3,threading.Lock(),provider
    html=(Path(__file__).resolve().parents[1]/"index.html").read_text(encoding="utf8")
    s.page=(html.replace("connect-src 'none'","connect-src 'self'",1)
            .replace("●　离线计算","●　本机服务",1)
            .replace("</head>",'<meta name="session62" content="'+s.token+'"></head>',1)).encode()
    return s

if __name__=="__main__":
    with create() as server:
        url="http://"+server.host+"/"+server.route+"#v=task"
        print("Local research only. Up to 3 calls. Stop with Ctrl+C.",url)
        webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
