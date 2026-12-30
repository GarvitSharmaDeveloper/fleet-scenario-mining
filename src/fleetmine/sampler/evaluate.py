"""Measure what a sampling strategy buys over uniform random sampling at the
same budget.

A *cell* is a combination of scenario type, weather, time of day and road
type. A cell is *rare* when it holds less than ``rare_share`` of all
scenarios. Rare-event coverage is the fraction of rare cells that have at
least one scenario in the sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fleetmine.sampler.diversity import cell_keys, sample

STRATEGIES = ["uniform", "inverse_frequency", "k_center", "stratified"]


def coverage_metrics(cells: np.ndarray, chosen: np.ndarray, rare: set[str]) -> dict:
    picked = cells[chosen]
    covered = set(picked)
    return {
        "rare_cell_coverage": len(covered & rare) / len(rare) if rare else float("nan"),
        "cell_coverage": len(covered) / len(set(cells)),
        "rare_share_of_sample": float(np.isin(picked, list(rare)).mean()) if rare else float("nan"),
    }


def compare(df: pd.DataFrame, budget_fraction: float = 0.05, rare_share: float = 0.005, seeds: int = 20) -> dict:
    cells = cell_keys(df).to_numpy()
    shares = pd.Series(cells).value_counts(normalize=True)
    rare = set(shares[shares < rare_share].index)
    budget = max(1, int(round(len(df) * budget_fraction)))

    runs: dict[str, list[dict]] = {s: [] for s in STRATEGIES}
    for seed in range(seeds):
        for strategy in STRATEGIES:
            runs[strategy].append(coverage_metrics(cells, sample(df, budget, strategy, seed), rare))

    def stat(strategy: str, key: str) -> dict:
        values = np.array([r[key] for r in runs[strategy]])
        return {"mean": round(float(values.mean()), 4), "std": round(float(values.std(ddof=1)), 4),
                "min": round(float(values.min()), 4), "max": round(float(values.max()), 4)}

    out = {
        "scenarios": len(df), "budget": budget, "budget_fraction": budget_fraction, "rare_share": rare_share,
        "cells": int(len(shares)), "rare_cells": len(rare),
        "share_of_scenarios_in_rare_cells": round(float(shares[shares < rare_share].sum()), 4),
        "seeds": seeds, "strategies": {},
    }
    uniform = np.array([r["rare_cell_coverage"] for r in runs["uniform"]])
    for strategy in STRATEGIES:
        entry = {key: stat(strategy, key) for key in ("rare_cell_coverage", "cell_coverage", "rare_share_of_sample")}
        if strategy != "uniform":
            # same seed index on both sides; the ratio's spread comes from both samplers
            ratios = np.array([r["rare_cell_coverage"] for r in runs[strategy]]) / uniform
            entry["rare_coverage_ratio_vs_uniform"] = {
                "mean": round(float(ratios.mean()), 3), "std": round(float(ratios.std(ddof=1)), 3),
                "min": round(float(ratios.min()), 3), "max": round(float(ratios.max()), 3),
                "ratio_of_means": round(float(np.mean([r["rare_cell_coverage"] for r in runs[strategy]]) / uniform.mean()), 3),
            }
        out["strategies"][strategy] = entry
    return out


def sensitivity(df: pd.DataFrame, budgets=(0.02, 0.05, 0.10, 0.20), rare_shares=(0.0025, 0.005, 0.01), seeds: int = 10,
                strategy: str = "stratified") -> list[dict]:
    """The headline ratio depends on the budget and on what counts as rare,
    so report it over a grid rather than at one convenient point."""
    rows = []
    for b in budgets:
        for r in rare_shares:
            res = compare(df, b, r, seeds)
            s = res["strategies"][strategy]
            rows.append({
                "budget_fraction": b, "rare_share": r, "rare_cells": res["rare_cells"],
                "uniform_coverage": res["strategies"]["uniform"]["rare_cell_coverage"]["mean"],
                f"{strategy}_coverage": s["rare_cell_coverage"]["mean"],
                "ratio_mean": s["rare_coverage_ratio_vs_uniform"]["mean"],
                "ratio_std": s["rare_coverage_ratio_vs_uniform"]["std"],
            })
    return rows
