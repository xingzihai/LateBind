"""Check public V100-72h statistics without model or dataset access."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def table(name):
    with Path(name + ".csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check():
    train = table("training_metrics")
    scores = table("evaluation_metrics")
    summary = json.loads(Path("experiment_summary.json").read_text())
    nll = json.loads(Path("heldout_nll.json").read_text())
    assert len(train) == len(scores) == 150 and len(nll) == 132
    assert {r["job"] for r in train} == {r["job"] for r in scores}
    for key in ("step", "inputs", "answers"):
        assert sum(int(r[key]) for r in train) == summary[key]
    for row in scores:
        if row["repo_ce"]:
            v = nll[row["job"]]
            assert len(v) == 72
            np.testing.assert_allclose(np.mean(v), float(row["repo_ce"]), atol=1e-12, rtol=0)

    draws = np.random.default_rng(7242).integers(72, size=(10000, 72))
    grouped = defaultdict(list)
    pairs = table("paired_comparisons")
    for row in pairs:
        label, arm, batch, seed = (row[k] for k in ("contrast", "arm", "batch", "seed"))
        key = label, arm, batch

        def values(mode, model):
            return np.asarray(nll[f"{mode}-{seed}-{model}"])

        def effect(model):
            return values("B" + batch, model) - values("A" + batch, model)

        if seed == "mean":
            diff = np.mean(grouped[key], axis=0)
        else:
            if label == "DID":
                diff = effect("C0") - effect("T")
            elif label == "J1-J0":
                diff = values(batch + "J1", arm) - values(batch + "J0", arm)
            elif label in ("B-A", "S1-S2", "S2-B"):
                left, right = label.split("-")
                diff = values(left + batch, arm) - values(right + batch, arm)
            else:
                left, right = label.split("-")
                diff = values("B" + batch, left) - values("B" + batch, right)
            grouped[key].append(diff)
        low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        expected = [float(row[k]) for k in ("delta", "lo", "hi")]
        np.testing.assert_allclose([diff.mean(), low, high], expected, atol=1e-12, rtol=0)
        assert np.count_nonzero(diff > 0) == int(row["positive_repos"])
    print(f"Verified {len(train)} jobs, {len(nll)} held-out scores and {len(pairs)} paired rows.")


if __name__ == "__main__":
    check()
