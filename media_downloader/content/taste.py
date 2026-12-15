"""Hierarchical (partially pooled) ridge taste model, numpy only.

Features come from a project's taxonomy: one-hot categorical levels, centred and
scaled ordinals, log duration for video formats and slide-count buckets. A global
ridge fit is followed by per-page ridge deviations shrunk toward it (pages with
fewer than 12 posts get none). Posts are weighted by their page's neighbour
weight. Hyperparameters are picked by leave-one-page-out error; validation also
reports a per-page time split, each against a no-content baseline.

A project's own page is scored by ``posterior``: the neighbour-weighted prior,
updated with that page's own labelled outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np

from .resonance import compute_resonance, POOLED_BELOW
from .store import home, latest_labels, now

SLIDE_BUCKETS = ("1", "2-4", "5-8", "9+")
VIDEO_FORMATS = ("reel-short", "long-video")


def feature_names(taxonomy):
    names = [f"{key}={level}" for key, spec in taxonomy["categorical"].items() for level in spec["values"]]
    return names + list(taxonomy["ordinal"]) + ["log1p(duration_s)"] + [f"slide_count={b}" for b in SLIDE_BUCKETS]


def build_design(posts, labels, taxonomy, id_key="post_id"):
    """(X, feature names, ids) for posts that have labels. ``id_key`` names the id field; ``tobio_post_id``
    style keys work too, and ``post_id`` is tried first for compatibility."""
    names = feature_names(taxonomy)
    rows, ids = [], []
    for raw in posts:
        p = dict(raw)
        pid = p.get("post_id", p.get(id_key))
        if pid not in labels:
            continue
        lab = labels[pid]
        row = [float(lab.get(key) == level) for key, spec in taxonomy["categorical"].items() for level in spec["values"]]
        for key, spec in taxonomy["ordinal"].items():
            mid = (spec["min"] + spec["max"]) / 2
            row.append((float(lab.get(key, mid)) - mid) / ((spec["max"] - spec["min"]) / 2 or 1))
        fmt = lab.get("publishing_format", p.get("publishing_format"))
        row.append(float(np.log1p(max(float(p.get("duration_s") or 0), 0))) if fmt in VIDEO_FORMATS else 0.0)
        count = int(p.get("slide_count") or 1)
        bucket = "1" if count <= 1 else "2-4" if count <= 4 else "5-8" if count <= 8 else "9+"
        row.extend(float(bucket == b) for b in SLIDE_BUCKETS)
        rows.append(row)
        ids.append(pid)
    return np.asarray(rows, dtype=float).reshape((-1, len(names))), names, ids


def page_weights(con):
    return {r["page_id"]: r["neighbour_weight"] for r in con.execute("SELECT page_id, neighbour_weight FROM pages")}


def dataset(con, taxonomy):
    """(X, y, weights, posts, names) for usable, labelled corpus posts."""
    resonance = compute_resonance(con)
    posts = [dict(r) for r in con.execute("SELECT * FROM posts ORDER BY post_id") if resonance[r["post_id"]]["usable"]]
    X, names, ids = build_design(posts, latest_labels(con), taxonomy)
    by_id = {p["post_id"]: p for p in posts}
    weights_by_page = page_weights(con)
    selected = [by_id[i] for i in ids]
    y = np.array([resonance[i]["primary"] for i in ids])
    w = np.array([weights_by_page[p["page_id"]] for p in selected], dtype=float)
    return X, y, w, selected, names


def ridge(X, y, w, penalty):
    precision = X.T @ (w[:, None] * X) + max(penalty, 1e-9) * np.eye(X.shape[1])
    inverse = np.linalg.inv(precision)
    return inverse @ (X.T @ (w * y)), inverse


def hierarchical(X, y, w, page_ids, lam, tau):
    beta, inv = ridge(X, y, w, lam)
    residual = y - X @ beta
    sigma = max(float(np.average(residual ** 2, weights=w)) if w.sum() else 1.0, 1e-6)
    deltas, covs, ns = {}, {}, {}
    for page in sorted(set(page_ids)):
        mask = page_ids == page
        ns[page] = int(mask.sum())
        if ns[page] < POOLED_BELOW:
            deltas[page], covs[page] = np.zeros(X.shape[1]), tau ** 2 * np.eye(X.shape[1])
        else:
            delta, dinv = ridge(X[mask], residual[mask], w[mask], sigma / tau ** 2)
            deltas[page], covs[page] = delta, sigma * dinv
    return beta, sigma * inv, sigma, deltas, covs, ns


def neighbour_delta(deltas, weights, width):
    total = sum(weights.get(p, 0) for p in deltas)
    return sum((weights.get(p, 0) * d for p, d in deltas.items()), np.zeros(width)) / total if total else np.zeros(width)


def select_hyperparameters(X, y, w, pages, weights, lam=None, tau=None, lams=(1.0, 10.0, 100.0), taus=(0.15, 0.5, 1.5)):
    best = (float("inf"), 10.0 if lam is None else lam, 0.5 if tau is None else tau)
    if len(set(pages)) < 2:
        return best[1:]
    for l in (lams if lam is None else [lam]):
        for t in (taus if tau is None else [tau]):
            errors = []
            for page in sorted(set(pages)):
                test = pages == page
                b, _, _, d, _, _ = hierarchical(X[~test], y[~test], w[~test], pages[~test], l, t)
                prediction = X[test] @ (b + neighbour_delta(d, weights, X.shape[1]))
                errors.append(float(np.mean((y[test] - prediction) ** 2)))
            candidate = (float(np.mean(errors)), float(l), float(t))
            if candidate < best:
                best = candidate
    return best[1:]


def spearman(a, b):
    def ranks(v):
        v = np.asarray(v)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v), dtype=float)
        start = 0
        while start < len(v):
            end = start + 1
            while end < len(v) and v[order[end]] == v[order[start]]:
                end += 1
            r[order[start:end]] = (start + end - 1) / 2
            start = end
        return r
    if len(a) < 2:
        return 0.0
    a, b = ranks(a), ranks(b)
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0


def validation_arrays(X, y, w, posts, weights, lam, tau, train_share=0.75):
    pages = np.array([p["page_id"] for p in posts])
    loo_y, loo_pred, loo_base, time_y, time_pred, time_base = [], [], [], [], [], []
    errors = {}
    for page in sorted(set(pages)):
        test = pages == page
        if (~test).sum():
            b, _, _, d, _, _ = hierarchical(X[~test], y[~test], w[~test], pages[~test], lam, tau)
            pred = X[test] @ (b + neighbour_delta(d, weights, X.shape[1]))
            loo_y.extend(y[test]); loo_pred.extend(pred)
            # A held-out page has no observed mean; use the training corpus mean.
            loo_base.extend([float(np.mean(y[~test]))] * int(test.sum()))
            errors[page] = float(np.mean((y[test] - pred) ** 2))
    train = np.zeros(len(y), dtype=bool)
    for page in sorted(set(pages)):
        indices = sorted(np.flatnonzero(pages == page), key=lambda i: posts[i]["published_at"] or "")
        train[indices[:max(1, int(len(indices) * train_share))]] = True
    if train.any() and (~train).any():
        b, _, _, d, _, _ = hierarchical(X[train], y[train], w[train], pages[train], lam, tau)
        for i in np.flatnonzero(~train):
            page = pages[i]
            time_y.append(y[i]); time_pred.append(float(X[i] @ (b + d.get(page, 0))))
            time_base.append(float(np.mean(y[train & (pages == page)])))

    def result(actual, predicted, baseline):
        return {"n": len(actual), "spearman": spearman(actual, predicted),
                "baseline_spearman": spearman(actual, baseline),
                "mse": float(np.mean((np.array(actual) - predicted) ** 2)) if actual else None}
    loo = result(loo_y, loo_pred, loo_base)
    timesplit = result(time_y, time_pred, time_base)
    return {"leave_one_page_out": loo, "time_split": timesplit, "n": len(y), "pages": len(set(pages)),
            "per_page_cv_mse": errors,
            "beats_baseline": bool(loo["n"] and timesplit["n"] and loo["spearman"] > loo["baseline_spearman"]
                                   and timesplit["spearman"] > timesplit["baseline_spearman"])}


@dataclass
class Fit:
    beta_global: np.ndarray
    cov_global: np.ndarray
    sigma2: float
    tau: float
    delta_page: dict
    cov_page: dict
    feature_names: list
    n: dict
    fit_id: str
    lam_global: float
    taxonomy: dict
    validation: dict


def fits_dir(con, directory=None) -> Path:
    return Path(directory) if directory else home(con) / "fits"


def fit(con, taxonomy, lam_global=None, tau=None, *, directory=None, extra_metadata=None):
    """Fit, validate and save (``<directory>/<fit_id>.npz`` + ``.json`` and a ``fits`` row).
    ``extra_metadata(fit) -> dict`` adds project fields, such as an own-page snapshot, to the saved JSON."""
    if (lam_global is not None and lam_global <= 0) or (tau is not None and tau <= 0):
        raise ValueError("lambda and tau must be positive")
    X, y, w, posts, names = dataset(con, taxonomy)
    if not len(y) or not w.sum():
        raise ValueError("No usable labelled neighbour posts with positive neighbour weight; "
                         "collect and label posts first.")
    pages = np.array([p["page_id"] for p in posts])
    weights = page_weights(con)
    lam_global, tau = select_hyperparameters(X, y, w, pages, weights, lam_global, tau)
    if lam_global <= 0 or tau <= 0:
        raise ValueError("lambda and tau must be positive")
    beta, cov, sigma, deltas, covs, ns = hierarchical(X, y, w, pages, lam_global, tau)
    validation = validation_arrays(X, y, w, posts, weights, lam_global, tau)
    fit_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    fitted = Fit(beta, cov, sigma, tau, deltas, covs, names, ns, fit_id, lam_global, taxonomy, validation)
    out = fits_dir(con, directory)
    out.mkdir(parents=True, exist_ok=True)
    page_order = sorted(ns)
    np.savez(out / f"{fit_id}.npz", beta_global=beta, cov_global=cov,
             delta_page=np.array([deltas[p] for p in page_order]), cov_page=np.array([covs[p] for p in page_order]))
    metadata = dict(fit_id=fit_id, created_at=now(), feature_names=names, n=ns, pages=page_order, sigma2=sigma, tau=tau,
                    lam_global=lam_global, taxonomy=taxonomy, validation=validation)
    if extra_metadata:
        metadata.update(extra_metadata(fitted))
    (out / f"{fit_id}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    con.execute("INSERT INTO fits VALUES (?,?,?,?)", (fit_id, metadata["created_at"], taxonomy["version"],
                                                       json.dumps(metadata)))
    con.commit()
    return fitted


def load_fit(con, fit_id=None, *, directory=None):
    row = con.execute("SELECT fit_id FROM fits ORDER BY created_at DESC LIMIT 1").fetchone() if fit_id is None \
        else [fit_id]
    if row is None:
        raise ValueError("No saved fit; refit first.")
    path = fits_dir(con, directory) / row[0]
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as arrays:
        return Fit(arrays["beta_global"], arrays["cov_global"], meta["sigma2"], meta["tau"],
                   dict(zip(meta["pages"], arrays["delta_page"])), dict(zip(meta["pages"], arrays["cov_page"])),
                   meta["feature_names"], meta["n"], meta["fit_id"], meta["lam_global"], meta["taxonomy"],
                   meta["validation"])


def prior(fit, weights):
    """Neighbour-weighted prior mean and covariance for a page outside the corpus (the project's own)."""
    mean = fit.beta_global + neighbour_delta(fit.delta_page, weights, len(fit.feature_names))
    return mean, fit.cov_global + fit.tau ** 2 * np.eye(len(mean))


def posterior(fit, weights, X=None, y=None):
    """Conjugate update of the neighbour prior with the own page's design ``X`` and resonance ``y``.
    Returns {mean, cov, prior_weight (share of precision from the prior), n}."""
    mean0, cov0 = prior(fit, weights)
    if X is None or not len(X):
        return {"mean": mean0, "cov": cov0, "prior_weight": 1.0, "n": 0}
    precision0 = np.linalg.inv(cov0)
    precision = precision0 + X.T @ X / fit.sigma2
    cov = np.linalg.inv(precision)
    mean = cov @ (precision0 @ mean0 + X.T @ np.asarray(y) / fit.sigma2)
    return {"mean": mean, "cov": cov, "prior_weight": float(np.trace(precision0) / np.trace(precision)), "n": len(X)}


def summarise(fit, page_id, mean, cov, n, labels, *, pooled_only=False, gap_supply=0.1):
    """Taste table (coef, se) sorted best first, supply shares of each categorical level among ``labels``,
    and gaps: levels whose coef clears one se but supply is under ``gap_supply``."""
    taste = sorted([{"feature": name, "coef": float(value), "se": float(np.sqrt(max(cov[i, i], 0)))}
                    for i, (name, value) in enumerate(zip(fit.feature_names, mean))], key=lambda x: -x["coef"])
    supply = {f"{key}={level}": sum(l.get(key) == level for l in labels) / max(len(labels), 1)
              for key, spec in fit.taxonomy["categorical"].items() for level in spec["values"]}
    return {"page_id": page_id, "fit_id": fit.fit_id, "n": n, "pooled_only": pooled_only, "taste": taste,
            "supply": supply,
            "gaps": [dict(t, supply_share=supply[t["feature"]]) for t in taste
                     if t["feature"] in supply and t["coef"] > t["se"] and supply[t["feature"]] < gap_supply],
            "cv_error": fit.validation.get("per_page_cv_mse", {}).get(page_id)}


def page_profile(fit, page_id, con):
    """Taste profile of a corpus page."""
    if page_id not in fit.n:
        raise ValueError(f"No fitted posts for page {page_id}")
    labels = latest_labels(con)
    usable = compute_resonance(con)
    labs = [labels[r[0]] for r in con.execute("SELECT post_id FROM posts WHERE page_id=?", (page_id,))
            if r[0] in labels and usable[r[0]]["usable"]]
    return summarise(fit, page_id, fit.beta_global + fit.delta_page[page_id], fit.cov_global + fit.cov_page[page_id],
                     fit.n[page_id], labs, pooled_only=fit.n[page_id] < POOLED_BELOW)


def save_profile(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", result["page_id"]).strip(".") or "page"
    path = directory / f"{name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def validate(con, taxonomy):
    X, y, w, posts, _ = dataset(con, taxonomy)
    if not len(y) or not w.sum():
        return {"n": 0, "pages": 0, "beats_baseline": False, "reason": "No usable labelled data."}
    weights = page_weights(con)
    pages = np.array([p["page_id"] for p in posts])
    lam, tau = select_hyperparameters(X, y, w, pages, weights)
    return validation_arrays(X, y, w, posts, weights, lam, tau)
