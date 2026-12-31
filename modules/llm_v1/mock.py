"""Entirely offline. Billing fixtures are synthetic and isolated from the live ledger."""

from pathlib import Path

from ledger import Book
from protocol import ABSTAIN, MODEL, SYNTHETIC, canonical, require, sha


def fixture(packet):
    o = packet["options"][0]
    a = {"replace": "KEEP", "allocate": "ALLOCATE", "edit": "EDIT"}[packet["role"]]
    ans = dict(
        action=a, target=o["id"], support=[], counter=[], edit=["ts_mean", 10] if a == "EDIT" else None
    )
    for j, v in enumerate(o["votes"], 1):
        if v:
            ans["support" if v == 1 else "counter"].append(f"C1.W{j}")
    return ans


def reply(content, number=0):
    return 200, canonical(
        dict(
            id=f"fixture-{number}",
            model=MODEL,
            usage=dict(
                prompt_tokens=80,
                prompt_cache_hit_tokens=5,
                prompt_cache_miss_tokens=75,
                completion_tokens=20,
                total_tokens=100,
                completion_tokens_details=dict(reasoning_tokens=2),
            ),
            choices=[dict(message=dict(content=content), finish_reason="stop")],
        )
    )


def invoice():
    return dict(
        provider="mock",
        run="demo",
        model=MODEL,
        currency="CNY",
        ref="synthetic-only",
        billed_at="2026-12-29T10:00:00+08:00",
        status="settled",
        ids=["fixture-0", "fixture-1", "fixture-2"],
        hit=15,
        miss=225,
        output=60,
        total="0.0012",
        credit="0.0002",
        cash="0.001",
    )


def timeout(_):
    raise TimeoutError()


def demo():
    b = Book(":memory:", "mock", (3, 12000, 30000))
    payload = fixture(SYNTHETIC)
    out = []
    try:
        for i, v in enumerate((canonical(payload), "", canonical(dict(payload, support=["C7.W2"])))):
            row = b.call("demo", str(i), SYNTHETIC, lambda _, v=v, i=i: reply(v, i))
            out.append(row["state"])
        replay = b.call("demo", "0", SYNTHETIC, timeout)
        require(
            out == ["valid", "invalid", "invalid"]
            and replay["cached"]
            and replay["decision"] == payload
        )
        require(b.reconcile(invoice()) == "0.001")
    finally:
        b.close()
    b = Book(":memory:", "mock", (1, 4000, 10000))
    try:
        t = b.call("demo", "timeout", SYNTHETIC, timeout)
        require(t["decision"] == ABSTAIN and t["state"] == "unknown")
    finally:
        b.close()
    return dict(
        states=out,
        cache=True,
        batch_fixture_matched=True,
        timeout=t["state"],
        live_calls=0,
        paid_cny="0",
    )


def main(verify=False):
    from fe_memory.base import read, seal
    from pack import DEST, packets

    path = Path("reports/llm_v1/controls/mock.json")
    packets_in = read(DEST)
    require(packets_in == packets())
    if verify:
        require(path.exists())
    result = demo()
    for i, p in enumerate(packets_in):
        b = Book(":memory:", "mock", (1, 5000, 25000))
        try:
            row = b.call("fixture", str(i), p, lambda _, p=p: reply(canonical(fixture(p))))
            require(row["state"] == "valid" and row["decision"] == fixture(p))
        finally:
            b.close()
    result.update(packet_hash=sha(packets_in), fixtures=len(packets_in))
    seal(path, result)
    print(result)
