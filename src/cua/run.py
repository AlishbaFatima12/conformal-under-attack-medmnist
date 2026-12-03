"""Run the full experiment and write results/metrics.csv.

For each dataset and seed:
  1. train a small CNN on the official train split (fixed epochs, val never used for training or selection);
  0. check exchangeability: calibrate on official val, test on official test, clean images only;
  2. pool official val + test, split 50/50 at random (per seed) into calibration and test, then
     calibrate split conformal (alpha = 0.1) two ways:
       standard    - clean calibration images;
       adversarial - calibration images attacked with PGD at eps_cal (an empirical defence, no guarantee);
  3. evaluate on the official test split: clean, Gaussian noise, and PGD at several eps.

Usage:  python -m cua.run            (all datasets, 5 seeds)
        python -m cua.run --quick    (one dataset, one seed, 2 epochs; for a smoke test)
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import torch

from . import attacks, conformal, data
from .model import SmallCNN, predict_proba, train

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache" / "models"

ALPHA = 0.1
EPOCHS = 10
SEEDS = [0, 1, 2]
NOISE = [0.05, 0.10]
EPS = [1 / 255, 2 / 255, 4 / 255, 8 / 255]
EPS_CAL = 4 / 255


def get_model(name: str, split: dict, seed: int, epochs: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    c_in = split["train"].x.shape[1]
    k = len(data.DATASETS[name]["classes"])
    model = SmallCNN(c_in, k)
    path = CACHE / f"{name}_seed{seed}_ep{epochs}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model.eval()
    train(model, split["train"].x, split["train"].y, epochs=epochs, seed=seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model.eval()


def run_one(name: str, seed: int, epochs: int, writer: csv.DictWriter) -> None:
    split = data.load(name)
    model = get_model(name, split, seed, epochs)
    g = torch.Generator().manual_seed(1000 + seed)

    # (a) Official splits, clean only: are MedMNIST's val and test exchangeable at all?
    val, off_test = split["val"], split["test"]
    p_val, p_off = predict_proba(model, val.x), predict_proba(model, off_test.x)
    for score in ("LAC", "APS"):
        if score == "LAC":
            q = conformal.conformal_quantile(conformal.lac_scores(p_val, val.y), ALPHA)
            sets = conformal.lac_sets(p_off, q)
        else:
            q = conformal.conformal_quantile(conformal.aps_scores(p_val, val.y, torch.Generator().manual_seed(seed)), ALPHA)
            sets = conformal.aps_sets(p_off, q, torch.Generator().manual_seed(seed + 7))
        writer.writerow({"dataset": name, "seed": seed, "score": score, "calibration": "standard",
                         "condition": "clean_official_split", "strength": 0.0, "qhat": q,
                         **conformal.set_metrics(sets, off_test.y, p_off)})

    # (b) Main protocol: pool val + test and split at random, so calibration and test are exchangeable
    #     and any loss of coverage below is caused by the tampering alone.
    x_pool = torch.cat([val.x, off_test.x]); y_pool = torch.cat([val.y, off_test.y])
    perm = torch.randperm(len(y_pool), generator=torch.Generator().manual_seed(seed))
    half = len(perm) // 2
    cal = data.Split(x_pool[perm[:half]], y_pool[perm[:half]])
    test = data.Split(x_pool[perm[half:]], y_pool[perm[half:]])

    # calibration probabilities: clean and attacked
    p_cal = {"standard": predict_proba(model, cal.x),
             "adversarial": predict_proba(model, attacks.pgd(model, cal.x, cal.y, EPS_CAL, generator=g))}
    qhat = {}
    for cal_kind, p in p_cal.items():
        qhat[("LAC", cal_kind)] = conformal.conformal_quantile(conformal.lac_scores(p, cal.y), ALPHA)
        qhat[("APS", cal_kind)] = conformal.conformal_quantile(
            conformal.aps_scores(p, cal.y, torch.Generator().manual_seed(seed)), ALPHA)

    # test conditions
    conditions = [("clean", 0.0, test.x)]
    conditions += [("noise", s, attacks.gaussian_noise(test.x, s, g)) for s in NOISE]
    conditions += [("pgd", e, attacks.pgd(model, test.x, test.y, e, generator=g)) for e in EPS]

    for cond, strength, x in conditions:
        p = predict_proba(model, x)
        for (score, cal_kind), q in qhat.items():
            if score == "LAC":
                sets = conformal.lac_sets(p, q)
            else:
                sets = conformal.aps_sets(p, q, torch.Generator().manual_seed(seed + 7))
            row = {"dataset": name, "seed": seed, "score": score, "calibration": cal_kind,
                   "condition": cond, "strength": round(strength * 255, 3) if cond == "pgd" else strength,
                   "qhat": q, **conformal.set_metrics(sets, test.y, p)}
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    names = ["pneumoniamnist"] if args.quick else list(data.DATASETS)
    seeds = [0] if args.quick else SEEDS
    epochs = 2 if args.quick else EPOCHS
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / ("metrics_quick.csv" if args.quick else "metrics.csv")
    fields = ["dataset", "seed", "score", "calibration", "condition", "strength", "qhat", "accuracy", "coverage",
              "mean_set_size", "singleton_rate", "silent_error_rate", "referral_rate", "empty_rate"]
    torch.set_num_threads(os.cpu_count() or 1)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name in names:
            for seed in seeds:
                t = time.time()
                run_one(name, seed, epochs, w)
                f.flush()
                print(f"{name} seed {seed}: {time.time() - t:.0f}s", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
