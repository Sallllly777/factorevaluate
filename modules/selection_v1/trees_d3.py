"""Offline LightGBM comparison; keep the system and offline guard enabled on import."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install


def main():
    guard = install()
    import lightgbm as lgb
    import numpy as np
    import study_d3 as d
    from fit_d3 import MIN, dataset, features, walk

    # Some numerical libraries probe host capabilities at import. Probes stay blocked.
    d.check(set(guard) <= {"subprocess.Popen"})
    blocked = dict(guard)
    out = []
    for past, r in walk(dataset()):
        x = [v for u in past for v in u["candidates"]]
        p = [0.5] * 3
        if len(x) >= MIN:
            ds = lgb.Dataset(
                np.array([features(v) for v in x], dtype=float),
                label=np.array([int(v["y"] > 1e-7) for v in x]),
            )
            model = lgb.train(
                dict(
                    objective="binary",
                    learning_rate=0.05,
                    num_leaves=3,
                    min_data_in_leaf=8,
                    lambda_l2=8,
                    deterministic=True,
                    force_col_wise=True,
                    num_threads=1,
                    verbosity=-1,
                    seed=53,
                ),
                ds,
                num_boost_round=20,
            )
            p = model.predict(np.array([features(v) for v in r["candidates"]]), num_threads=1).tolist()
        out.extend(p)
    d.check(len(out) == 216 and guard == blocked)
    d.seal(
        d.ROOT / "trees.json",
        dict(
            code=d.file_hash(Path(__file__)),
            data=d.file_hash(d.ROOT / "pools.json"),
            pred=out,
            blocked=blocked,
            version=lgb.__version__,
        ),
    )
    print("Offline LightGBM", len(out), blocked)


if __name__ == "__main__":
    main()
