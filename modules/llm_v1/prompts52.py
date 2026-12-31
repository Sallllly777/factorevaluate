"""Closed schema. No free text, dates, instrument names or plan identifiers leave the machine."""

from ledger import Book
from protocol import MODEL, canonical, decision, require

PROBE = dict(
    role="replace",
    options=[
        dict(
            id="C1",
            net=0.2,
            parent=0.3,
            gross=0.25,
            turn=0.4,
            edit="weight5",
            votes=[1, -1, 0],
            review=[0.2, -0.1, 0.5],
            risk=False,
        )
    ],
)
TEMPLATE = "5C.2.1"


def packets(rows, t):
    arms = ["L0", "L1"]
    if int(t[-2:]) % 2 == 0:
        arms.reverse()
    for arm in arms:
        opts = []
        for i, r in enumerate(rows, 1):
            require(r["accepted"] and not r["reasons"])
            typ = {
                "structure": "neutral",
                "decay": "decay" + str(r["parameter"]),
                "weight": "weight" + str(round(r["parameter"] * 100))
                if r["action"] == "weight"
                else None,
            }[r["action"]]
            history = arm == "L1"
            risk = any(k not in ("no_majority", "leave_one_out") for k in r["stable"]["reasons"])
            opts.append(
                dict(
                    id=f"C{i}",
                    net=round(r["anchor_gain"], 7),
                    parent=round(r["parent_gain"], 7),
                    gross=round(r["gross"], 7),
                    turn=round(r["train_traded"], 7),
                    edit=typ,
                    votes=r["signs"] if history else [],
                    review=[round(b["net"], 6) for b in r["blocks"]] if history else [],
                    risk=risk if history else None,
                )
            )
        packet = dict(role="replace", options=opts)
        build(packet)
        yield arm, packet


def basic(p):
    require(set(p) == {"role", "options"} and p["role"] == "replace" and type(p["options"]) is list)
    opts = []
    for x in p["options"]:
        require(set(x) == set(PROBE["options"][0]))
        require(x["edit"] in ("decay3", "decay5", "decay10", "weight5", "weight10", "neutral"))
        require(
            type(x["review"]) is list
            and (
                (len(x["review"]) == 3 and type(x["risk"]) is bool)
                or (not x["review"] and not x["votes"] and x["risk"] is None)
            )
        )
        for val in [x["net"], x["parent"], x["gross"], x["turn"], *x["review"]]:
            require(type(val) in (float, int) and abs(val) < 10000)
        opts.append({k: x[k] for k in ("id", "net", "parent", "votes")})
    from protocol import validate

    obj = dict(role="replace", options=opts)
    validate(obj)
    return obj


def build(p):
    basic(p)
    instructions = (
        "Select ONE prequalified variant or keep the existing portfolio for the next ~20 trading days. Maximize expected net incremental return after 5 bp per traded notional. "
        "Inputs: training net and gross increments vs existing, parent = net increment vs parent, all bp/day. turn = daily traded notional per side capital. Edit decayN in days, weightN percent, neutral = style residual. "
        "When available, votes in time order are past exact edits: 1 beat parent and existing with gates passed, -1 lost to both, 0 other. review = subsequent three settled 40-day net increments vs existing; risk true if review limits breached. History is noisy. Missing history is unknown. "
        "Respond only JSON with five keys. REPLACE chooses target. KEEP rejects the most relevant target. ABSTAIN if unable, target null and empty arrays. Cite ALL positive vote IDs in support, ALL negative vote IDs in counter for target, never review IDs. Number from 1. edit always null. Example for [1,-1,0]: "
        '{"action":"KEEP","target":"C1","support":["C1.W1"],"counter":["C1.W2"],"edit":null}'
    )
    body = dict(
        model=MODEL,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        stream=False,
        max_tokens=384,
        temperature=0,
        messages=[dict(role="system", content=instructions), dict(role="user", content=canonical(p))],
    )
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


def interpret(p, a):
    return decision(basic(p), a)


class StudyBook(Book):
    template = TEMPLATE
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "replace")
        return 49


def resolve(r, options, default):
    if not options:
        return None
    if r["state"] != "valid" or r["decision"]["action"] == "ABSTAIN":
        return default
    if r["decision"]["action"] == "KEEP":
        return None
    require(r["decision"]["action"] == "REPLACE")
    return options[int(r["decision"]["target"][1:]) - 1]["id"]
