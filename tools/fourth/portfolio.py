"""Common signal construction and executable daily ledgers."""

from pathlib import Path

import numpy as np
import pandas as pd
from generation_buffer import buffered
from generation_exposure import scaling

from factor_evolution.evaluation.replay import replay
from factor_evolution.evaluation.scores import quintile_target
from factor_evolution.expression.contracts import digest
from factor_evolution.expression.operators.exposure import styles
from factor_evolution.expression.research import file_hash
from factor_evolution.library.hs300 import read, write
from factor_evolution.library.portfolios import plan_id, recipe, render
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START, canonical
from factor_evolution.search.generations.engine import STYLES
from factor_evolution.search.report import paired

from .evidence import comparable, measured


def score_target(score, mask):
    return quintile_target(score, mask & np.isfinite(score))


def risk_stats(held, days, z, risk):
    result = {}
    for k, v in z.items():
        x = v.loc[days].to_numpy()
        result[k + "_abs"] = abs(np.nansum(held * x, axis=1))
        result[k + "_missing"] = np.where(np.isfinite(x), 0, abs(held)).sum(axis=1)
    labels = risk["industry"].loc[days].fillna("unknown")
    codes, groups = pd.factorize(labels.to_numpy().ravel())
    bins = codes + np.repeat(np.arange(len(days)) * len(groups), held.shape[1])
    exp = np.bincount(bins, held.ravel(), minlength=len(days) * len(groups)).reshape(len(days), -1)
    result["industry_l1"] = abs(exp).sum(axis=1)
    return pd.DataFrame(result, index=days)


class Panel:
    def __init__(self, data, stop):
        self.stop = stop
        self.mask = canonical(data["mask"].iloc[:stop])
        self.labels = data["label"].iloc[START:stop] if stop < len(data["label"]) else None
        self.ids = data["ids"]
        self.task = data["task"]
        self.scores = {self.ids[k]: canonical(data["scores"][k].iloc[:stop]) for k in self.ids}
        self.risk = {k: x.iloc[:stop] for k, x in data["risk"].items()}
        self.eligible = data["raw"].iloc[:stop]
        self.raw = {k: x.iloc[:stop] for k, x in data["panels"].items()}
        self.z = {}
        for k in STYLES:
            x = self.risk[k].where(self.mask)
            self.z[k] = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1, ddof=0), axis=0)
        fixed = recipe([self.ids["cap02"], self.ids["CORD20"]], window=10)
        self.fixed = plan_id(fixed)
        self.anchor = render(fixed, self.scores, self.mask)
        self.scores[self.fixed] = self.anchor
        self.targets = {}
        self.diagnostics = {}

    def score(self, node):
        if node is None:
            return self.anchor
        if node["plan_id"] != plan_id(node["plan"]) or node["plan"]["inputs"] != [
            self.fixed,
            node["id"],
        ]:
            raise ValueError("Invalid child")
        alias = node["alias"]
        if node["id"] not in self.scores:
            # Reuse the frozen inner panel. Only the new cross-sectional layer is evaluated.
            tree = node["tree"]
            if (
                self.task.compile(tree).root.digest != node["id"]
                or tree["op"] != "cs_style_neut"
                or self.task.compile(tree["args"][0]).root.digest != self.ids[alias]
                or tree["args"][1:] != [{"field": k} for k in STYLES]
            ):
                raise ValueError("Invalid structural edit")
            x = styles(
                self.raw[alias].where(self.eligible),
                *[self.risk[k].where(self.eligible) for k in STYLES],
            )
            self.scores[node["id"]] = canonical(x.where(self.mask).rank(axis=1, pct=True))
        return render(node["plan"], self.scores, self.mask)

    def target(self, node):
        key = node["plan_id"] if node else self.fixed
        if key not in self.targets:
            self.targets[key] = score_target(self.score(node), self.mask)
        return self.targets[key]

    def execute(self, node, cut, start, mode, band):
        target = self.target(node)
        exposure = (target * self.z["vol20"]).sum(axis=1).abs()
        limit, scale = scaling(exposure, cut, START)
        if mode == "constant":
            scale[:] = scale.iloc[START:cut].mean()
        elif mode == "raw":
            scale[:] = 1.0
        elif mode != "dynamic":
            raise ValueError("Unknown size mode")
        if band:
            # Inherit yesterday's target, never the prohibited next-open trading flags.
            score = buffered(self.score(node).where(self.mask), start, self.stop, band)
            target = score_target(score, self.mask)
        return target.mul(scale, axis=0), {"limit": limit, "mean": float(scale.iloc[start:].mean())}


class Accounts:
    def __init__(self, data, panel, start, folder, db, verify):
        self.data = data
        self.panel = panel
        self.start = start
        self.folder = Path(folder)
        self.cache = {}
        self.files = {}
        self.db = db
        self.verify = verify
        self.protocol = {
            "snapshot": panel.task.snapshot,
            "start": start,
            "stop": panel.stop,
            "mask": panel_hash(panel.mask),
            "fee": 5,
            "execution": panel.task.execution,
            "risk": digest(
                {k: panel_hash(x) for k, x in panel.z.items()}
                | {"industry": digest(pd.util.hash_pandas_object(panel.risk["industry"]).tolist())}
            ),
            "calendar": digest([str(x) for x in panel.mask.index]),
        }

    def simulate(self, target):
        held = []
        data = self.data
        daily, events, blocked = replay(
            target.reindex(data["mask"].index, fill_value=0.0),
            data["size"],
            data["market"],
            data["permits"],
            self.start,
            stop=self.panel.stop,
            cost_bp=5,
            positions=held,
            trace=True,
        )
        pos = pd.DataFrame(np.array(held), index=daily.index, columns=target.columns)
        daily = daily.join(risk_stats(pos.to_numpy(), daily.index, self.panel.z, self.panel.risk))
        for event in blocked:
            event["signal"] = str(event["signal"])
            event["opening"] = str(event["opening"])
        return {"positions": pos, "daily": daily, "target": target.loc[daily.index]}, {
            "events": events,
            "blocked": blocked,
        }

    def get(self, target):
        if not target.index.equals(self.panel.mask.index) or not target.columns.equals(
            self.panel.mask.columns
        ):
            raise ValueError("Mismatched target axes")
        key = digest([self.protocol, panel_hash(target.iloc[self.start :])])
        if key in self.cache:
            return key
        folder = self.folder / key
        meta = folder / "meta.json"
        if self.verify and not meta.exists():
            raise ValueError("Missing frozen account")
        if not meta.exists() or self.verify:
            frames, events = measured(self.db, str(self.folder), key, lambda: self.simulate(target))
            if not self.verify:
                folder.mkdir(exist_ok=True, parents=True)
                for name, x in frames.items():
                    x.to_parquet(folder / (name + ".parquet"))
                write(folder / "events.json", events)
                files = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}
                write(meta, {"protocol": self.protocol, "key": key, "files": files})
        m = read(meta)
        comparable(m["protocol"], self.protocol)
        if (
            m["key"] != key
            or set(m["files"])
            != {"positions.parquet", "daily.parquet", "events.json", "target.parquet"}
            or any(file_hash(folder / k) != v for k, v in m["files"].items())
        ):
            raise ValueError("Account checksum mismatch")
        if self.verify:
            for name, x in frames.items():
                pd.testing.assert_frame_equal(
                    x, pd.read_parquet(folder / (name + ".parquet")), check_exact=True, check_freq=False
                )
            if digest(events) != digest(read(folder / "events.json")):
                raise ValueError("Events differ")
        self.cache[key] = pd.read_parquet(folder / "daily.parquet")
        self.files[key] = file_hash(meta)
        return key

    def pair(self, left, right):
        comparable(self.protocol, read(self.folder / right / "meta.json")["protocol"])
        comparable(self.protocol, read(self.folder / left / "meta.json")["protocol"])
        return paired(self.cache[left], self.cache[right])
