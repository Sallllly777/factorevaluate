"""Closed score-edit vocabulary. Live process never opens research accounts."""

from grammar53 import paths
from ledger import Book
from protocol import MODEL, canonical, require

VERSION = "5C.4-v1"
OPS = ("neutral", "decay5", "decay15", "reverse", "attenuate", "contrarian", "innovation", "liquid")


def interpret(p, ans):
    require(
        type(ans) is dict
        and set(ans) == {"id"}
        and type(ans["id"]) is int
        and 1 <= ans["id"] <= len(p["options"])
    )
    return ans


def valid(values, n):
    require(
        type(values) is list
        and len(values) == n
        and all(type(z) in (float, int) and abs(z) < 1e5 for z in values)
    )


def build(p):
    require(
        set(p) == {"role", "seed", "first", "options", "current", "history"} and p["role"] == "replace"
    )
    paths(p["seed"])
    require(p["first"] in OPS and p["options"] == [k for k in OPS if k != p["first"]])
    valid(p["current"], 7)
    require(type(p["history"]) is list and len(p["history"]) <= 5)
    for r in p["history"]:
        require(type(r) is list and len(r) == 2 and r[0] in OPS)
        valid(r[1], 4)
    msg = "Repair a failed daily equity factor. Higher rank predicts outperformance. Seed is a prefix tree, first is its already applied transform. Pick ONE distinct next transform on this current signal. Current diagnostics: mean daily bp vs buffered basket net of turnover, last 60 days relative bp, excess traded fraction, changes in absolute size, beta, volatility, liquidity exposures (each ceiling +0.15). History if present: settled edits [action,[daily net improvement vs its parent, change of excess risk, turnover change, fraction of positive blocks]]. First history entry is this lineage; others are prior repairs and can be noisy. Favor robust net gain with limited risk. Transform definitions: neutral=residual on all four styles; decay5/decay15=linear smoothing; reverse=invert ranks; attenuate=remove half fitted style component; contrarian=blend 30% short-term return reversal; innovation=deviation from 15 day mean; liquid=downweight centered signal in illiquid stocks. Reply only JSON object with key id, an integer ONE-BASED position in options. No other keys."
    body = dict(
        model=MODEL,
        messages=[
            dict(role="system", content=msg),
            dict(role="user", content=canonical({k: v for k, v in p.items() if k != "role"})),
        ],
        stream=False,
        max_tokens=384,
        temperature=0,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
    )
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


class Editor(Book):
    interpret = staticmethod(interpret)
    build = staticmethod(build)
    template = VERSION

    def quota(self, role):
        require(role == "replace")
        return 48
