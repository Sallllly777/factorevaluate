"""Fixed destination and schema shared by the local console and web service."""
import json
import math
import re
import time
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from http.client import HTTPSConnection

CAP=216
RESERVE=6848  # millionths of a yuan per decision
MODEL="deepseek-flash"
ZONE=timezone(timedelta(hours=8))
SYSTEM="""Design two distinct factor edits for x (current signal, higher=long), one conservative and one complementary. Repair defect and optimize goal. Return JSON only with keys a,b (formula strings), aAim,bAim (intended defect codes). Each must contain x and 1-5 nested calls, depth <=3. Leaves x,r (short reversal),s (size),b (beta),v (volatility),l (liquidity). Each node reranked. Calls by id 0-9: neutral(y) removes four styles, attenuate(y) halves exposure, reverse(y), innovation(y) minus rolling mean, abs(y), smooth(y,N) N in 3 5 10 15, add(y,z), sub(y,z), mul(y,z), mix(y,z,W) W percent on first in 20 30 40 50 60 70 80. At most one smooth or innovation. No arithmetic symbols. g=generation. defect: 0 exposure 1 turnover 2 weak returns 3 recent decay 4 drawdown 5 healthy. goal 0 net 1 risk 2 low cost. hold days, fee bp. train=[daily net bp,recent net,drawdown bp,exposure,turnover,objective]. history=[edit id,daily gain,exposure change,turnover change,match]. IDs 0-7 neutral,attenuate,smooth5,smooth15,reverse,innovation,blend reversal,liquidity scale. prior=[root call id,training objective gain] fallback 11-18 in history order."""

def ensure(condition,msg="invalid request"):
    if not condition:
        raise ValueError(msg)


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def build(p):
    ensure(isinstance(p,dict) and set(p)==set("g defect goal hold fee train history prior".split()))
    for k,allowed in [("g",[1,2,3]),("defect",range(6)),("goal",range(3)),("hold",[1,5,10]),("fee",[0,5,10,15])]:
        ensure(type(p[k]) is int and p[k] in allowed)
    def numbers(a,n):
        ensure(type(a) is list and len(a)==n and all(type(x) in (float,int) and math.isfinite(x)
                 and abs(x)<1e6 and x==round(x,3) for x in a))
    numbers(p["train"],6)
    for k,limit,width in [("history",6,5),("prior",4,2)]:
        ensure(type(p[k]) is list and len(p[k])<=limit)
        for row in p[k]:
            numbers(row,width)
            ensure(type(row[0]) is int and row[0] in (range(8) if k=="history" else range(19)))
    body={"model":MODEL,"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":encode(p)}],
          "temperature":0.2,"max_tokens":256,"response_format":{"type":"json_object"},"thinking":{"type":"disabled"}}
    ensure(len(encode(body).encode())+96<=2400,"prompt cap")
    return body


def request(key,body=None):
    ensure(isinstance(key,str) and re.fullmatch(r"[!-~]{12,512}",key),"invalid key format")
    conn=HTTPSConnection("api.deepseek.com",timeout=50)
    try:
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"}
        conn.request("GET" if body is None else "POST","/user/balance" if body is None else "/chat/completions",
                     None if body is None else encode(body).encode(),headers)
        response=conn.getresponse()
        raw=response.read(65537)
        ensure(response.status==200,"HTTP "+str(response.status))
        ensure(len(raw)<65537 and key.encode() not in raw,"invalid response")
        return json.loads(raw)
    finally:
        conn.close()


def balance(key):
    data=request(key)
    row=next(x for x in data["balance_infos"] if x["currency"]=="CNY")
    return [str(Decimal(row[k])) for k in ["total_balance","granted_balance","topped_up_balance"]]


def band(stamp):
    t=datetime.fromtimestamp(stamp,ZONE)
    return 2 if t.weekday()<5 and (9<=t.hour<12 or 14<=t.hour<18) else 1


def propose(key,packet):
    body=build(packet)
    t=time.time()
    result=request(key,body)
    done=time.time()
    usage=result["usage"]
    hit,miss,out=[usage[k] for k in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens")]
    ensure(min(hit,miss,out)>=0 and hit+miss==usage["prompt_tokens"]<=2400 and out<=256,"usage cap")
    stamp=result.get("created",int(t))
    price=band(stamp)
    accrued=(hit*2+miss*100+out*400)*price
    ideas={}
    try:
        ans=json.loads(result["choices"][0]["message"]["content"])
        if isinstance(ans,dict):
            for k in ["a","b"]:
                s=ans.get(k)
                if isinstance(s,str) and re.fullmatch("[a-zA-Z0-9(), ]{1,120}",s):
                    ideas[k]=s
                if type(ans.get(k+"Aim")) is int and ans[k+"Aim"] in range(6):
                    ideas[k+"Aim"]=ans[k+"Aim"]
    except (ValueError,TypeError,IndexError,KeyError):
        pass
    return {"ideas":ideas,"hit":hit,"miss":miss,"output":out,"cost":accrued/1e8,"tariff":price,
            "boundary":band(t)!=band(done),"ms":round((done-t)*1000),"model":MODEL}
