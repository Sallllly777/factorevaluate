"""Reserve three fully settled audit blocks before every outer fold."""

from pathlib import Path
from time import perf_counter

from fe_memory.base import check, digest, file_hash, inputs, read, seal

from factor_evolution.library import cn_seed as cs
from factor_evolution.search.contracts import START

HERE = Path("modules/llm_v1")
RULES = read(HERE / "rules.json")
OUT = Path("reports/llm_v1/controls")
BASE = Path(".local/llm_v1/controls")


def version(*files):
    return digest({k: file_hash(HERE / k) for k in ("offline.py", "rules.json", "prefix.py", *files)})[
        :18
    ]


def schedule(cut):
    size, n, gap = RULES["signals"], RULES["review_windows"], RULES["purge"]
    search = cut - n * (size + gap)
    windows = [(end - size, end) for end in range(search + size + gap, cut + 1, size + gap)]
    check(search > START + 120 and len(windows) == n and windows[-1][1] == cut and gap >= 2)
    return search, windows


def roster_path():
    return BASE / version() / "prefix.json"


def main(verify=False):
    start = perf_counter()
    data, src, cal = inputs()
    cfg = cs.read(cs.PLAN)
    days = data["mask"].index
    cuts = {k: schedule(v[0])[0] for k, v in cal.items()}
    last = max(cuts.values())
    scores = {k: s.iloc[:last] for k, s in data["scores"].items()}
    print("Prefix similarity", cuts, flush=True)
    table = {
        k: cs.features(s, scores["cap02"], data["label"].iloc[:last], data["mask"].iloc[:last])
        for k, s in scores.items()
    }
    pairs = cs.daily_similarity({k: s.iloc[START:] for k, s in scores.items()}, cfg["events"])
    output = {}
    for name, cut in cuts.items():
        train = days[START:cut]
        stats = {k: cs.stats(t.loc[train]) for k, t in table.items()}
        for k in cfg["events"]:
            t = table[k].loc[train]
            active = float(((t.n >= 200) & (t.distinct >= 2)).mean())
            stats[k]["ok"] = stats[k]["coverage"] >= 0.95 and active >= cfg["event_min_days"]
        metrics = {k: dict(x, exact=False, review=False) for k, x in cs.summarize(pairs, train).items()}
        valid = cs.select(cfg["checks"]["union"], metrics)["keep"]
        pick = cs.pick(valid, stats, metrics, data["ids"], cfg)
        output[name] = dict(
            cut=cut,
            valuation=str(days[cut + 1].date()),
            last_signal=str(train[-1].date()),
            first_test=str(days[cut + 2].date()),
            policies={"rolling": pick},
        )
        print(name, output[name]["valuation"], pick["members"], flush=True)
    if verify:
        check(roster_path().exists())
    seal(roster_path(), dict(snapshot=src["snapshot"], choices=output))
    print(roster_path(), digest(output), perf_counter() - start)
