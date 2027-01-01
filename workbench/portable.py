"""Public evidence lock, deterministic site builder and allow-listed course export."""

import hashlib
import json
import re
import zipfile
from collections import defaultdict

from . import freeze, review6e, figures6e
from .analytics import tape
from .replay import POOLS, ROOT, SOURCES, G, check, load_data, read, rows

PIN = "workbench/evidence.lock.json"
BASKET_SHA = "0234b8bd752c7c80e40462394775ada8565cafd2366865ef403709f55ba7f860"
STOCK_SHA = "b9ce285ddec49ed50e6ace817a0ee8dba24f4da0ffe047baeb0742db56f7c1be"


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def pin():
    freeze.verify()
    files = SOURCES + [G + n for n in list(read(G + "package.json")) + ["package.json"]]
    frozen = json.loads(freeze.LOCK.read_bytes())
    for key in frozen:
        if key.startswith("modules/"):
            files.append(key)
    meta = {
        "archive": freeze.digest(freeze.LOCK),
        "files": {k: freeze.digest(ROOT / k) for k in sorted(files)},
    }
    for k, h in meta["files"].items():
        if k.startswith(("reports/", "modules/")):
            check(frozen[k] == h, k)
    with (ROOT / PIN).open("x", encoding="utf8", newline="\n") as fp:
        json.dump(meta, fp, indent=2)


def audit():
    check(freeze.digest(ROOT / "reports/research6/study62.json") ==
          "cf0e6f50e20cb2bc340c14b3dcbf6022a6e6befee4b4f592e7dc4dcd2083a2ac", "study62 changed")
    check(freeze.digest(ROOT / "workbench/baskets.json") == BASKET_SHA, "basket panel changed")
    lock = read(PIN)
    for name, h in lock["files"].items():
        path = ROOT / name
        check(
            path.resolve().is_relative_to(ROOT)
            and path.is_file()
            and not path.is_symlink()
            and freeze.digest(path) == h,
            "file mismatch " + name,
        )
    from reports.governance_v1.review_g import audit as review

    review(ROOT / G)
    return load_data()


def meta():
    lock = read(PIN)
    return {
        "version": read("workbench/registry.json")["version"],
        "archive": lock["archive"],
        "baskets": BASKET_SHA,
        "privatePanel": STOCK_SHA,
        "data": fingerprint(lock["files"]),
        "code": fingerprint({p: freeze.digest(ROOT / p) for p in app_files()}),
        "registry": read("workbench/registry.json"),
    }


def app_files():
    return [
        "lab.py",
        "workbench/__init__.py",
        "workbench/freeze.py",
        "workbench/portable.py",
        "workbench/replay.py",
        "workbench/config.json",
        "workbench/registry.json",
        "workbench/index.template.html",
        "workbench/style.css",
        "workbench/app.js",
        "workbench/review6e.py",
        "workbench/figures6e.py",
        "workbench/overview.js",
        "workbench/overview.css",
        "workbench/risk.js",
        "workbench/engine.js",
        "workbench/proposals.js",
        "workbench/liveui.js",
        "workbench/live.css",
        "workbench/provider62.py",
        "workbench/serve62.py",
        "workbench/batch62.py",
        "workbench/runner62.js",
        "workbench/study62.py",
        "reports/research6/study62.json",
        "reports/research6/study62.csv",
        "workbench/tasks.js",
        "workbench/studio.css",
        "workbench/analytics.py",
    ]


def site(data):
    periods = {}
    for sample in POOLS:
        arms = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
        for row in rows(G + sample + "_daily.csv"):
            cell = arms[row["arm"]][row["period"]]
            cell[0] += float(row["gross_bp"])
            cell[1] += float(row["traded"])
        periods[sample] = arms
    formulas = {x["name"]: x["formula"] for x in read("design/m4_formula_sources.json")["rows"]}
    cn = read("design/cn12_v1.json")
    formulas.update({name: x["formula"] for name, x in cn.items()})
    stats = review6e.verify()
    figures6e.outputs(stats)
    payload = dict(
        **data,
        meta=meta(),
        periods=periods,
        defaults=read("workbench/config.json"),
        formulas=formulas,
        names={name: x["title"] for name, x in cn.items()},
        review6e=stats,
        study62=read("reports/research6/study62.json"),
        baskets=read("workbench/baskets.json"),
        tapes={k: tape(k) for k in POOLS},
    )

    def load(k):
        return (ROOT / "workbench" / k).read_text(encoding="utf8")

    return (
        load("index.template.html")
        .replace("@@STYLE@@", load("style.css") + load("studio.css") + load("live.css") + load("overview.css"))
        .replace("@@APP@@", "\n".join(load(k) for k in ("risk.js", "engine.js", "proposals.js", "liveui.js", "tasks.js", "overview.js", "app.js")))
        .replace("@@DATA@@", encode(payload).replace("<", "\\u003c"))
    ).encode()


def release():
    names = (
        set(read(PIN)["files"])
        | set(app_files())
        | {
            PIN,
            ".gitignore",
            ".gitattributes",
            "README.md",
            "contracts/cn_exits_2025.json",
            "contracts/hs300_events.json",
            "contracts/public_quarters_2023_2025.csv",
            "design/fourth_v1.json",
            "design/gtja191_v1.json",
            "design/m3_candidates.json",
            "design/module4_freeze_v1.json",
            "design/policy_example.json",
            "design/three_generations_v1.json",
            "docs/execution.svg",
            "research/7a/coverage21.py",
            "research/7b/transfer21.py",
            "research/7d/overlay.py",
            "research/7d/auxrun.py",
            "examples/factors.json",
            "examples/library_cap05.json",
            "reports/cn36_v1.json",
            "reports/cn_next_seeds.json",
            "reports/cn_seed_v1.json",
            "reports/filings_v2.csv",
            "reports/library_preview_v1.json",
            "reports/m3_task.json",
            "reports/neutral_v1.json",
            "research/7a/design.json",
            "research/7a/longbook.py",
            "research/7a/provider7.py",
            "research/7a/report7.py",
            "research/7a/screen.py",
            "research/7b/book.py",
            "research/7b/extras.py",
            "research/7b/policy.py",
            "research/7c/allocation.py",
            "research/7c/base7c.py",
            "research/7c/client.py",
            "research/7c/evaluate7c.py",
            "research/7c/genes.py",
            "research/7c/learn.py",
            "research/7c/screen7c.py",
            "research/7d/ask7d.py",
            "research/7d/audit7d.py",
            "research/7d/common.py",
            "research/7d/demo7d.py",
            "research/7d/optimise.py",
            "research/7d/profile7d.py",
            "research/7d/risk7d.py",
            "research/7d/run7d.py",
            "research/7d/select7d.py",
            "research/7e/allocation7e.py",
            "research/7e/api7e.py",
            "research/7e/base7e.py",
            "research/7e/check.cjs",
            "research/7e/demo7e.py",
            "research/7e/index.html",
            "research/7e/ledger.json",
            "research/7e/manifest.json",
            "research/7e/page7e.py",
            "research/7e/requirements.txt",
            "research/7e/run7e.py",
            "research/7e/select7e.py",
            "research/7e/serve7e.py",
            "research/7e/test7e.py",
            "research/7e/verify7e.py",
            "research/7e/view.tpl",
            "index.html",
            "docs/paired.svg",
            "reports/research6/paired6e.json",
            "pyproject.toml",
            "workbench/test_lab.py",
            "workbench/smoke.js",
            "workbench/baskets.json",
            "workbench/prepare_panel.py",
            "workbench/test_cd.js",
            "workbench/test62.js",
            "workbench/test_home.js",
            "workbench/test62.py",
            "docs/live.png",
            "reports/research6/paired.csv",
            "design/ta_cn.LICENSE.txt",
            "contracts/operators.meta.lock.json",
            ".github/workflows/check.yml",
            ".github/workflows/pages.yml",
            "design/cn_seed_v1.json",
            "reports/operators_v14.json",
            "reports/llm_v1/study5c4/verified.json",
        }
    )
    for root in ["src", "tests", "tools"]:
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / root).rglob("*.py"))
    bundle = {}
    for name in sorted(names):
        p = ROOT / name
        check(
            p.is_file()
            and not p.is_symlink()
            and p.resolve().is_relative_to(ROOT)
            and not set(p.parts) & {".local", ".git", ".venv", ".bootstrap", "__pycache__"}
            and (
                p.suffix.lower()
                in {
                    ".md",
                    ".py",
                    ".js",
                    ".cjs",
                    ".tpl",
                    ".css",
                    ".html",
                    ".csv",
                    ".json",
                    ".png",
                    ".svg",
                    ".toml",
                    ".txt",
                    ".yml",
                }
                or name in (".gitignore", ".gitattributes")
            ),
            name,
        )
        body = p.read_bytes()
        check(
            not re.search(
                rb"(?i)sk-[a-z0-9_-]{20,}|gh[pousr]_[a-z0-9]{30,}|github_pat_[a-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY|[A-Z]:[\\/]+(?:Users|pku)",
                body,
            ),
            name,
        )
        bundle[name] = body
    for name, body in bundle.items():
        if name == "README.md" or (name.startswith("docs/") and name.endswith(".md")):
            for target in re.findall(r"\]\(([^)\n]+)\)", body.decode("utf8")):
                if target.startswith(("http://","https://","#")):
                    continue
                link = (ROOT/name).parent / target.split("#")[0]
                key = link.resolve().relative_to(ROOT.resolve()).as_posix().rstrip("/")
                check(key in bundle or any(item.startswith(key+"/") for item in bundle), name+" broken link "+target)
    out = ROOT / "dist/factor-evolution-github.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for name, body in bundle.items():
            z.writestr(
                zipfile.ZipInfo("factor-evolution/" + name), body, compress_type=zipfile.ZIP_DEFLATED
            )
    print(out, len(bundle), "files", freeze.digest(out))
