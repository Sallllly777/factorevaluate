"""Build a local, allowlisted course review bundle. No raw data or network client."""

import json
import re
import zipfile
from hashlib import sha256
from pathlib import Path

from review5c5 import audit

ROOT = Path("reports/llm_v1/study5c5")


def build():
    files = [
        ROOT / "index.html",
        ROOT / "brief.md",
        *[Path("modules/llm_v1") / (name + "5c5.py") for name in ("diagnose", "review", "dashboard")],
    ]
    for sample in ("dev", "test"):
        audit(sample)
        files.extend(
            ROOT / sample / (n + ".csv")
            for n in (
                "summary",
                "daily",
                "periods",
                "pairs",
                "scores",
                "memory",
                "choices",
                "transfer",
                "efficiency",
                "edits",
                "sensitivity",
            )
        )
        files.append(ROOT / sample / "manifest.json")
    contents = {p.as_posix(): p.read_bytes() for p in files}
    note = Path("docs/module5c5.md").read_text(encoding="utf8")
    note = note.replace(" · [阶段判断](../../../wiki/analyses/多代精英组合的跨期检验.md)", "").split(
        "从行情完整复算需要"
    )[0]
    contents["docs/module5c5.md"] = note.encode()
    contents["README.md"] = """# 因子进化 · 5C.5 课程核账包

[一页研究结论](reports/llm_v1/study5c5/brief.md) 汇总收益、对照、成本和已知局限。

解压后用浏览器打开 [对照看板](reports/llm_v1/study5c5/index.html)。先选开发期与新增时段，再切换基准与费用，比较强制末代、审核与精英组合。可用 Python 3.10 以上版本在解压目录运行下列命令。只需标准库，无网络请求。

```
python -B modules/llm_v1/review5c5.py
```

脚本从组合级日账核对毛收益、费用、累计收益、最大回撤、配对及逐期差额，并重新生成看板和诊断表。详见 [实验说明](docs/module5c5.md)。这里保留汇总和匿名化研究路径。重算选股及原始撮合还需要本地行情、代码环境和决策档案。

教学用多空回放，固定单侧本金，5 bp 为情景费用，未计借券、冲击、研究费用及强平。报告中模型成本是用量应计。所有材料仅供本地复核。
""".encode()
    for name, body in contents.items():
        if re.search(
            rb"sk-[0-9a-zA-Z_-]{16,}|Bearer |Authorization|api_key|[A-Z]:\\Users|[sS][hHzZ]\.?[0-9]{6}",
            body,
            re.I,
        ):
            raise ValueError(name)
    contents["checksums.json"] = json.dumps(
        {k: sha256(v).hexdigest() for k, v in contents.items()}, indent=2
    ).encode()
    dest = ROOT / "course-review.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, data in contents.items():
            z.writestr(path, data)
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or set(z.namelist()) != set(contents):
            raise ValueError("zip check")
        for path, h in json.loads(z.read("checksums.json")).items():
            if sha256(z.read(path)).hexdigest() != h:
                raise ValueError(path)
    print(len(contents), dest.stat().st_size)


if __name__ == "__main__":
    build()
