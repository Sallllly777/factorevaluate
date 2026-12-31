"""Generate the README interval plot and the machine-readable paired audit."""
from .replay import ROOT, check
from .review6e import verify
import json

def figure(stats):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 405" width="1120" height="405" role="img">',
         '<title>四组收益配对差与 95% 循环区块重采样区间</title>',
         '<rect width="1120" height="405" rx="16" fill="#f2f7f6"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#143c37">']
    def label(x,y,name,size=18,weight=400,color="#143c37",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{name}</text>')
    label(32,42,"提案方式与历史经验的收益差",25,700)
    label(1085,42,"每边 5 bp    /    单位 bp",17,400,"#4b6965","end")
    label(32,88,"对照组别",16,600)
    label(1055,88,"净差     [ 95% 区间 ]",16,600,anchor="end")
    px=lambda v:round(615+v*1.23,3)
    for v in [-200,-100,0,100]:
        x=px(v)
        col="#486761" if v==0 else "#d1dfdc"
        svg.append(f'<path d="M{x} 98V328" stroke="{col}" stroke-width="1.5"/>')
        label(x,88,str(v),16,400,"#496a65","middle")
    for i,(name,key) in enumerate([("模型加记忆 − 规则加记忆","LM-RM"),("模型加记忆 − 模型","LM-L"),
                                    ("规则加记忆 − 规则","RM-R"),("模型 − 规则","L-R")]):
        stat=stats[key];lo,hi=stat["intervals"]["10"];x=stat["diff"]
        y=127+57*i
        col="#007564" if x>0 else "#b04d34"
        label(32,y+6,name,18)
        svg.append(f'<path d="M{px(lo)} {y} H{px(hi)} M{px(lo)} {y-6}v12 M{px(hi)} {y-6}v12" stroke="{col}" stroke-width="3"/>')
        svg.append(f'<circle cx="{px(x)}" cy="{y}" r="7" fill="{col}" stroke="#fff" stroke-width="2"/>')
        label(1081,y+6,f"{x:+.2f}   [{lo:.2f}, {hi:.2f}]",17,600,col,"end")
    label(32,376,"82 个留出日  ·  10 日循环区块  ·  5,000 次配对抽样  ·  圆点表示实际差额，横线表示区间。",17,400,"#486660")
    return "\n".join(svg+["</g></svg>"])+"\n"

def outputs(stats,save=False):
    for path,data in [("docs/paired.svg",figure(stats)),
            ("reports/research6/paired6e.json",json.dumps(stats,indent=2,sort_keys=True)+"\n")]:
        if save:(ROOT/path).write_bytes(data.encode())
        else:check((ROOT/path).read_bytes()==data.encode(),"stale figure or statistics "+path)

if __name__=="__main__":outputs(verify(),True)
