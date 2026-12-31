"""Run from the repository root. No key on disk, command line or child process."""
import sys, os, getpass, subprocess, shutil, warnings, threading, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from provider62 import CAP,RESERVE,balance,build,propose,encode,ensure,json,re,time,Decimal

root=Path(".local/workbench62")
mock="--mock" in sys.argv
folder=root/("preflight" if mock else "receipts")
status=root/("mock.json" if mock else "status.json")
folder.mkdir(parents=True,exist_ok=True)
lock=threading.Lock()
failed=threading.Event()
state={"phase":"ready","count":0}
def update(**changes):
    state.update(changes)
    t=status.with_suffix(".tmp")
    t.write_text(encode(state))
    t.replace(status)

def run():
    key=None
    if not mock:
        ensure(sys.stdin.isatty())
        warnings.simplefilter("error",getpass.GetPassWarning)
        print("6D.2 | DeepSeek Flash | max 216 decisions | CNY 1.48")
        update(phase="waiting")
        key=getpass.getpass("Enter your API key here (hidden), then Enter: ").strip()
        before=balance(key)
        print("Authenticated. Keep this window open.")
        first=root/"start.json"
        if not first.exists():
            first.write_text(encode(before))
        before=json.loads(first.read_text())
    start=time.monotonic()
    update(phase="running")
    flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
    child=subprocess.Popen([shutil.which("node"),"workbench/runner62.js","mock" if mock else "flash"],
             stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8",creationflags=flags)
    def process(line):
        try:
            if failed.is_set():return
            msg=json.loads(line)
            name,p=msg["id"],msg["p"]
            ensure(re.fullmatch(r"([0-9]|[12][0-9]|3[0-5])\.[01]\.[123]",name) and int(name[-1])==p["g"])
            digest=hashlib.sha256(encode(build(p)).encode()).hexdigest()
            intent=folder/(name+".intent")
            out=folder/(name+".json")
            if out.exists() and not mock:
                ensure(intent.read_text()==digest)
                receipt=json.loads(out.read_text())
            elif mock:
                receipt={"ideas":{"a":"smooth(attenuate(x),5)","b":"mix(x,r,60)","aAim":0,"bAim":3}}
            else:
                with intent.open("x") as f:f.write(digest)
                receipt=propose(key,p)
                with out.open("x") as f:f.write(encode(receipt))
            with lock:
                if failed.is_set():return
                child.stdin.write(encode(dict(id=name,receipt=receipt))+"\n")
                child.stdin.flush()
                update(count=state["count"]+1,seconds=round(time.monotonic()-start))
                if state["count"]%6==0:print(state["count"],"/",CAP,flush=True)
        except Exception as exc:
            failed.set()
            with lock:
                state["error"]=str(exc) if re.fullmatch("HTTP [0-9]{3}",str(exc)) else type(exc).__name__
                if child.poll() is None:child.terminate()
    with ThreadPoolExecutor(4) as pool:
        for line in child.stdout:
            pool.submit(process,line)
    ensure(child.wait()==0 and state["count"]==CAP and not failed.is_set())
    update(phase="complete",seconds=round(time.monotonic()-start))
    if not mock:
        try:
            delta=[str(Decimal(a)-Decimal(b)) for a,b in zip(before,balance(key))]
            update(balance_delta=delta)
        except Exception:
            update(balance_delta=None)
        print("Done. You can close this window.")
if __name__=="__main__":
    try:run()
    except Exception as e:
        update(phase="stopped",error=state.get("error",str(e) if re.fullmatch("HTTP [0-9]{3}",str(e)) else type(e).__name__))
        print("Stopped:",state["error"])
        sys.exit(1)
