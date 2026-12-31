"""Offline report. Reads published results only. No replay and no external resources."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

install()

import csv
import hashlib
import json
from html import escape
from itertools import accumulate

ROOT = Path("reports/memory_v1")
report_path = next(
    p
    for p in ROOT.glob("results-*.json")
    if all(
        hashlib.sha256((ROOT / n).read_bytes()).hexdigest() == h
        for n, h in json.loads(p.read_text(encoding="utf8"))["files"].items()
    )
)
r = json.loads(report_path.read_text(encoding="utf8"))
with (ROOT / "daily.csv").open(encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))
names = ("prior_dynamic", "loop_R0_dynamic", "loop_R1_dynamic")
series = [[x for x in data if x["strategy"] == k] for k in names]
if not all(len(x) == 479 for x in series) or [x["account"] for x in series[1]] != [
    x["account"] for x in series[2]
]:
    raise ValueError("Report requires identical R0/R1 accounts and 479 days")


def chart(col):
    a, b = [list(accumulate(float(x[col]) for x in rows)) for rows in series[:2]]
    low, high = min(*a, *b, 0), max(*a, *b, 0)

    def y(v):
        return 20 + 225 * (high - v) / (high - low)

    def path(seq):
        return " ".join(f"{65 + 810 * i / 478:.2f},{y(v):.2f}" for i, v in enumerate(seq))

    parts = ['<svg viewBox="0 0 900 290" role="img" aria-label="原组合和两组进化结果的累计收益">']
    for mark in [low, 0, high]:
        parts.append(
            f'<path d="M60 {y(mark)}h820" stroke="#ccd5da"/><text x="3" y="{y(mark) + 4}">{mark:.0f}</text>'
        )
    for i, lab in [(0, "2024 上半年"), (115, "2024 下半年"), (238, "2025")]:
        x = 65 + 810 * i / 478
        parts.append(
            f'<path d="M{x} 20v225" stroke="#ccd5da" stroke-dasharray="4 5"/><text x="{x}" y="277">{lab}</text>'
        )
    for seq, color in [(a, "#007568"), (b, "#be531d")]:
        parts.append(f'<polyline points="{path(seq)}" fill="none" stroke="{color}" stroke-width="2"/>')
    return "".join(parts) + "</svg>"


def table(head, rows):
    def td(z):
        return "<td>" + escape(f"{z:+.3f}" if isinstance(z, float) else str(z)) + "</td>"

    return (
        "<div><table><thead><tr>"
        + "".join(td(z) for z in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(td(z) for z in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


metrics = r["totals"]
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>沪深300 · 条件记忆回放</title>
<style>body{background:#f4f6f7;color:#18303c;font:16px/1.7 system-ui;margin:0}main{max-width:980px;margin:32px auto;padding:0 16px}
section{background:white;border:1px solid #dce4e7;border-radius:12px;padding:20px;margin:16px 0}
h1,h2{line-height:1.35;margin:8px 0 16px}h2{font-size:21px}small,footer{color:#476475}div{overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td{text-align:right;padding:7px 10px;border-bottom:1px solid #dde5e7}td:first-child{text-align:left}
thead{font-weight:600;background:#edf4f3}label{padding:6px;cursor:pointer}svg{width:100%;font-size:14px;fill:#526579}
figure{display:none;margin:12px 0}input:checked+label{color:#006957;font-weight:700}
#c0:checked~.c0,#c1:checked~.c1,#c2:checked~.c2,#c3:checked~.c3{display:block}
a{color:#006957}b{font-weight:700}</style><main><small>FACTOR EVOLUTION　/　05 A + B　/　沪深300历史开发样本</small>
<h1>三次改选，最终持仓逐日相同</h1>
<p>每组 9 次验证、2 次通过。R1 增加历史窗口后，直接父本改善次数从 6 次升至 7 次。相对固定组合的平均增量下降，两组都在第一折和第三折替换了原组合。</p>
<section><h2>累计价差 · bp，按单侧固定本金</h2>
<p><b style="color:#007568">━ 原动态组合</b>　　 <b style="color:#be531d">━ R0 与 R1 重合</b>　　点选费用口径</p>"""
figures = ""
for i, (col, label) in enumerate(
    [
        ("net_bp", "5 bp 历史口径"),
        ("after_public_bp", "仅公开收费"),
        ("gross_bp", "未扣费"),
        ("stress_net_bp", "10 bp 压力"),
    ]
):
    html += f'<input type="radio" name="curve" id="c{i}" {"checked" if not i else ""}><label for="c{i}">{label}</label>'
    figures += (
        f'<figure class="c{i}">'
        + chart(col)
        + table(
            ["策略", "2024 上", "2024 下", "2025", "全期日均"],
            [
                [title, *[f[k][col] for f in r["folds"].values()], metrics[k][col]]
                for k, title in zip(names, ["原组合", "R0", "R1"], strict=True)
            ],
        )
        + "</figure>"
    )
html += (
    figures
    + """<small>公开收费单独重算。按成交额双向 0.641 bp 与卖出额 5 bp 计，缺少券商净佣金、最低收费、冲击及融券费用。5 与 10 bp 仅用于历史对照和压力测试，三种收费口径互不叠加。</small></section>
<section><h2>验证机会用在了哪里</h2>"""
)
e = r["efficiency"]
html += table(
    ["闭环决策", "相对 R0 改选", "胜父本", "准入", "对父本 bp/日", "对锚 bp/日"],
    [
        [
            label,
            e[k]["changed"],
            e[k]["positive_parent"],
            e[k]["admitted"],
            e[k]["mean_parent"],
            e[k]["mean_anchor"],
        ]
        for k, label in [
            ("loop_R0", "R0 无历史"),
            ("loop_cold", "仅同组历史"),
            ("loop_count", "拒绝计数"),
            ("loop_unanimous", "全窗口一致"),
            ("loop_R1", "R1 条件记忆"),
        ]
    ],
)
html += "<p>三折各 24 次表达式、6 个账户。R1 另有 136 次历史配对、175 个去重模拟账户。固定池审计额外补算未选候选，结果不回流。</p></section><section><h2>训练合格者在留后期的表现</h2>"
html += table(
    ["时期", "候选", "日均 5 bp 口径", "仅公开收费", "同期原组合 5 bp", "相对原组合"],
    [
        [
            f,
            k.split("_")[2],
            m["net_bp"],
            m["after_public_bp"],
            v["prior_dynamic"]["net_bp"],
            m["net_bp"] - v["prior_dynamic"]["net_bp"],
        ]
        for f, v in r["folds"].items()
        for k, m in v.items()
        if k.startswith("diagnostic") and k.endswith("dynamic")
    ],
)
html += """<p>全部四个训练合格者在所属留后期均弱于原组合。该表是在封存后补做的诊断，不能回填到训练期。</p></section>
<footer>2022—2025 年数据，479 个已见留后日。次日开盘至再下一开盘，前后 20% 多空，折间冷启动，未计期末强平。假设可融券。模型请求为零。<br>
<a href="choices.csv">验证决策</a> · <a href="pool.csv">固定池审计</a> · <a href="daily.csv">逐日账单</a> · <a href="eligible.csv">候选诊断</a></footer></main></html>"""
(ROOT / "index.html").write_text(html, encoding="utf8")
