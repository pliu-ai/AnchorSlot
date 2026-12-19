#!/usr/bin/env python3
"""Official 218-crop 5-fold CV evaluator with source-volume paired bootstrap CIs.

Replaces the legacy crop-level bootstrap and removes all external ``exec()`` / cluster
path dependencies. Resamples imaging source volumes (N=17) with replacement, keeping all
crops belonging to each sampled source volume and recomputing pooled official CellMap
class metrics for every bootstrap draw.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

INSTANCE_CLASSES = frozenset({"cell", "endo", "ld", "lyso", "mito", "mt", "np", "nuc", "perox", "ves"})
POOL_KEYS = ("tp", "fp", "fn", "hausdorff_norm_sum", "n_hausdorff")
METRICS = ("overall", "semantic", "instance")
DEFAULT_VARIANTS = ("TS_w0.65_g0.15", "TS_w0.65_g0.15_veto")
DEFAULT_CROP_TO_SOURCE = Path(__file__).resolve().parents[2] / "configs" / "cellmap" / "crop_to_source_219.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combine(crops: Mapping[str, Mapping[str, Mapping[str, float]]]) -> Dict[str, float]:
    """Exact pooled CellMap scoring formulas matching evaluator commit 0300239."""
    pool: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for classes in crops.values():
        for label, m in classes.items():
            for k in POOL_KEYS:
                pool[label][k] += float(m.get(k, 0.0))
    sem, inst = [], []
    for label, m in pool.items():
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        if label in INSTANCE_CLASSES:
            denom = 2.0 * tp + fp + fn
            count = m["n_hausdorff"]
            if denom == 0.0 and count == 0.0:
                val = 1.0
            else:
                f1 = (2.0 * tp / denom) if denom > 0.0 else 0.0
                h = (m["hausdorff_norm_sum"] / count) if count > 0.0 else 0.0
                val = math.sqrt(f1 * h)
            inst.append(val)
        else:
            denom = tp + fp + fn
            sem.append((tp / denom) if denom > 0.0 else 1.0)
    s_mean = mean(sem) if sem else 0.0
    i_mean = mean(inst) if inst else 0.0
    return {
        "semantic": s_mean,
        "instance": i_mean,
        "overall": math.sqrt(s_mean * i_mean),
    }


def load_metrics(path: Path) -> Dict[str, dict]:
    m = json.loads(path.read_text())
    crops = {k: v for k, v in m.items() if k.startswith("crop")}
    if "overall_score" in m:
        assert abs(combine(crops)["overall"] - float(m["overall_score"])) < 1e-12
    if "num_evals_done" in m and "total_evals" in m:
        assert int(m["num_evals_done"]) == int(m["total_evals"])
    return crops


def _strip_fold_prefix(key: str) -> str:
    return key.split(":", 1)[1] if ":" in key else key


def source_volume_paired_bootstrap(
    crops_a: Mapping[str, Mapping[str, Mapping[str, float]]],
    crops_b: Mapping[str, Mapping[str, Mapping[str, float]]],
    crop_to_source: Mapping[str, str],
    *,
    num_draws: int = 10000,
    seed: int = 20261008,
) -> Dict[str, Dict[str, object]]:
    """Exact paired bootstrap resampling at the imaging source-volume level.

    Every selected source volume brings all of its crops into the pooled CellMap
    class denominator (preserving within-source correlation and avoiding crop-level
    pseudoreplication).
    """
    keys = sorted(crops_a)
    if set(keys) != set(crops_b):
        raise ValueError("Paired models must contain identical crop keys.")
    if not keys:
        raise ValueError("Empty crop dictionary.")

    missing = sorted({_strip_fold_prefix(k) for k in keys if _strip_fold_prefix(k) not in crop_to_source})
    if missing:
        raise KeyError(f"Crops missing from crop_to_source mapping: {missing[:10]}")

    sources = sorted({crop_to_source[_strip_fold_prefix(k)] for k in keys})
    all_labels = sorted({lbl for k in keys for lbl in crops_a[k]})
    lbl_idx = {lbl: i for i, lbl in enumerate(all_labels)}
    src_idx = {s: i for i, s in enumerate(sources)}
    inst_mask = np.array([lbl in INSTANCE_CLASSES for lbl in all_labels], dtype=bool)
    sem_mask = ~inst_mask

    n_src, n_lbl = len(sources), len(all_labels)
    arr_a = np.zeros((n_src, n_lbl, len(POOL_KEYS)), dtype=np.float64)
    arr_b = np.zeros((n_src, n_lbl, len(POOL_KEYS)), dtype=np.float64)
    pres = np.zeros((n_src, n_lbl), dtype=np.float64)

    for k in keys:
        si = src_idx[crop_to_source[_strip_fold_prefix(k)]]
        for lbl, d in crops_a[k].items():
            li = lbl_idx[lbl]
            pres[si, li] = 1.0
            for ki, pk in enumerate(POOL_KEYS):
                arr_a[si, li, ki] += float(d.get(pk, 0.0))
        for lbl, d in crops_b[k].items():
            li = lbl_idx[lbl]
            for ki, pk in enumerate(POOL_KEYS):
                arr_b[si, li, ki] += float(d.get(pk, 0.0))

    def _score_batch(weights: np.ndarray, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pooled = np.einsum("bs,slk->blk", weights, arr)
        active = (weights @ pres) > 0.0
        tp, fp, fn, hsum, n_h = (pooled[:, :, i] for i in range(5))

        s_den = tp[:, sem_mask] + fp[:, sem_mask] + fn[:, sem_mask]
        s_val = np.where(s_den > 0.0, tp[:, sem_mask] / np.where(s_den > 0.0, s_den, 1.0), 1.0)
        s_act = active[:, sem_mask]
        sem = (s_val * s_act).sum(axis=1) / np.maximum(s_act.sum(axis=1), 1.0)

        i_den = 2.0 * tp[:, inst_mask] + fp[:, inst_mask] + fn[:, inst_mask]
        i_cnt = n_h[:, inst_mask]
        f1 = np.where(i_den > 0.0, 2.0 * tp[:, inst_mask] / np.where(i_den > 0.0, i_den, 1.0), 0.0)
        hs = np.where(i_cnt > 0.0, hsum[:, inst_mask] / np.where(i_cnt > 0.0, i_cnt, 1.0), 0.0)
        i_val = np.where((i_den == 0.0) & (i_cnt == 0.0), 1.0, np.sqrt(f1 * hs))
        i_act = active[:, inst_mask]
        inst = (i_val * i_act).sum(axis=1) / np.maximum(i_act.sum(axis=1), 1.0)

        return sem, inst, np.sqrt(sem * inst)

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_src, size=(int(num_draws), n_src))
    weights = np.zeros((int(num_draws), n_src), dtype=np.float64)
    np.add.at(weights, (np.arange(int(num_draws))[:, None], draws), 1.0)

    sa, ia, oa = _score_batch(weights, arr_a)
    sb, ib, ob = _score_batch(weights, arr_b)

    pa, pb = combine(crops_a), combine(crops_b)
    deltas = {"overall": ob - oa, "semantic": sb - sa, "instance": ib - ia}
    out: Dict[str, Dict[str, object]] = {}
    for m in METRICS:
        lo, hi = (float(v) for v in np.percentile(deltas[m], [2.5, 97.5]))
        out[m] = {
            "base": float(pa[m]),
            "new": float(pb[m]),
            "diff": float(pb[m] - pa[m]),
            "ci95": [lo, hi],
            "num_sources": n_src,
            "num_crops": len(keys),
            "num_draws": int(num_draws),
            "seed": int(seed),
            "bootstrap_unit": "source_volume",
        }
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-fold CV paired source-volume bootstrap evaluator.")
    parser.add_argument("--cv5-eval-dir", type=Path, required=True, help="Directory holding flat_f{3..7} and gh_f{3..7}.")
    parser.add_argument("--v2-eval-dir", type=Path, required=True, help="Directory holding f{3..7}/scores/<variant>.")
    parser.add_argument("--crop-to-source", type=Path, default=DEFAULT_CROP_TO_SOURCE, help="JSON mapping cropN -> source.")
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--folds", nargs="+", type=int, default=[3, 4, 5, 6, 7])
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--out-json", type=Path, required=True, help="Output JSON report path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    crop_to_source = json.loads(args.crop_to_source.read_text())
    variants = tuple(args.variants)
    models = ["flat", "Gmix0.5", *variants]
    pooled_crops: Dict[str, Dict[str, dict]] = {m: {} for m in models}
    fold_scores: Dict[str, Dict[int, Dict[str, float]]] = {m: {} for m in models}
    input_hashes: Dict[str, str] = {"crop_to_source": sha256_file(args.crop_to_source)}
    avail_folds = []

    for f in args.folds:
        paths = {
            "flat": args.cv5_eval_dir / f"flat_f{f}/score/latest_official_metrics_extended.json",
            "Gmix0.5": args.cv5_eval_dir / f"gh_f{f}/scores/Gmix0.5/latest_official_metrics_extended.json",
            **{v: args.v2_eval_dir / f"f{f}/scores/{v}/latest_official_metrics_extended.json" for v in variants},
        }
        if not all(p.is_file() for p in paths.values()):
            missing = [k for k, p in paths.items() if not p.is_file()]
            print(f"[skip] fold {f} missing: {missing}")
            continue
        avail_folds.append(f)
        for k, p in paths.items():
            input_hashes[f"f{f}:{k}"] = sha256_file(p)
        loaded = {k: load_metrics(p) for k, p in paths.items()}
        keep = sorted(loaded["flat"])
        for k in models:
            assert set(keep) <= set(loaded[k])
            fold_scores[k][f] = combine({c: loaded[k][c] for c in keep})
            for c in keep:
                pooled_crops[k][f"{f}:{c}"] = loaded[k][c]

    if not avail_folds:
        raise SystemExit("No complete folds scored.")

    pooled = {k: combine(pooled_crops[k]) for k in models}
    comparisons = {}
    for v in variants:
        for base in ("Gmix0.5", "flat"):
            res = source_volume_paired_bootstrap(
                pooled_crops[base],
                pooled_crops[v],
                crop_to_source,
                num_draws=args.draws,
                seed=args.seed,
            )
            for m in METRICS:
                res[m]["folds_won"] = sum(fold_scores[v][f][m] > fold_scores[base][f][m] for f in avail_folds)
            comparisons[f"{v}_vs_{base}"] = res
            print(
                f"{v} vs {base}: "
                + " | ".join(
                    f"{m} {res[m]['diff']:+.4f} CI=[{res[m]['ci95'][0]:+.4f}, {res[m]['ci95'][1]:+.4f}]"
                    for m in METRICS
                )
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "bootstrap_unit": "source_volume",
        "seed": int(args.seed),
        "draws": int(args.draws),
        "folds": avail_folds,
        "crops": len(pooled_crops["flat"]),
        "input_sha256": input_hashes,
        "fold_scores": fold_scores,
        "pooled": pooled,
        "comparisons": comparisons,
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
