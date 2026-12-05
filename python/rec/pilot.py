"""Interactive/CLI pilot study, ablation sweep, cold-slice summary, and research CLI.

Replaces the non-duplicated workflow logic from the former web studio
(6-step proposal study, 3-seed spread, 11-arm bench sweep, user lookup,
and research/slide/protocol queries) on top of ``rec.engine`` and ``research``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from .data import DATA
from .engine import Session, create_session, default_config, evaluate, recommend_user, train_epoch

try:
    from research import (
        COLD_STEPS,
        DECK_RULES,
        OWNERS,
        PROTOCOL_FILE_PATHS,
        REPORT_SECTIONS,
        SLIDES,
        TALK_MINUTES,
        THEMES,
        export_talk_markdown,
        format_slide_notes,
        search_findings,
    )

    _HAS_RESEARCH = True
except ImportError:
    _HAS_RESEARCH = False
    THEMES = ()

STUDY_ARMS: dict[str, list[dict[str, Any]]] = {
    "baselines": [
        {"id": "bpr", "label": "BPR", "cfg": {"model": "bpr", "layers": 0, "epochs": 12}},
        {"id": "knn", "label": "ItemKNN", "cfg": {"model": "knn", "layers": 0, "epochs": 1}},
    ],
    "graph": [
        {
            "id": "light",
            "label": "LightGCN K=3",
            "cfg": {"model": "lightgcn", "layers": 3, "combine": "uniform", "self_loops": False, "epochs": 12},
        },
        {
            "id": "ngcf",
            "label": "NGCF-lite K=3",
            "cfg": {"model": "ngcf", "layers": 3, "lr": 0.01, "self_loops": False, "epochs": 12},
        },
    ],
    "ablation": [
        {"id": "k1", "label": "1 layer", "cfg": {"model": "lightgcn", "layers": 1, "combine": "uniform", "self_loops": False, "epochs": 10}},
        {"id": "k2", "label": "2 layers", "cfg": {"model": "lightgcn", "layers": 2, "combine": "uniform", "self_loops": False, "epochs": 10}},
        {"id": "k4", "label": "4 layers", "cfg": {"model": "lightgcn", "layers": 4, "combine": "uniform", "self_loops": False, "epochs": 10}},
        {"id": "last", "label": "Last layer only", "cfg": {"model": "lightgcn", "layers": 3, "combine": "last", "self_loops": False, "epochs": 10}},
        {"id": "loop", "label": "Self-loops", "cfg": {"model": "lightgcn", "layers": 3, "combine": "uniform", "self_loops": True, "epochs": 10}},
        {"id": "d32", "label": "Dim 32", "cfg": {"model": "lightgcn", "layers": 3, "dim": 32, "epochs": 10}},
        {"id": "d64", "label": "Dim 64", "cfg": {"model": "lightgcn", "layers": 3, "dim": 64, "epochs": 10}},
        {"id": "regL", "label": "L2 1e-5", "cfg": {"model": "lightgcn", "layers": 3, "reg": 1e-5, "epochs": 10}},
        {"id": "regH", "label": "L2 1e-3", "cfg": {"model": "lightgcn", "layers": 3, "reg": 1e-3, "epochs": 10}},
    ],
    "extensions": [
        {"id": "learned", "label": "Learned mix", "cfg": {"model": "lightgcn", "layers": 3, "combine": "learned", "self_loops": False, "epochs": 12}},
        {"id": "side", "label": "Genre fusion", "cfg": {"model": "side", "layers": 3, "combine": "uniform", "self_loops": False, "epochs": 12}},
    ],
}

def dataset_facts(data: dict[str, Any] = DATA) -> dict[str, Any]:
    """Compute summary counts and sparsity for the MovieLens pilot dataset."""
    n_u = len(data["users"])
    n_i = len(data["items"])
    cold_users = sum(1 for role in data["roles"] if role == 1)
    deg = [0] * n_i
    for _, item in data["train"]:
        deg[item] += 1
    tail_items = sum(1 for count in deg if count <= 5)
    sparsity = 1.0 - len(data["train"]) / (n_u * n_i)
    return {
        "source": data["source"],
        "n_users": n_u,
        "n_items": n_i,
        "train_edges": len(data["train"]),
        "test_edges": len(data["test"]),
        "sparsity": sparsity,
        "cold_users": cold_users,
        "tail_items": tail_items,
        "genres": len(data["genreNames"]),
    }

def fit_arm(cfg_overrides: dict[str, Any], seed: int = 2020, data: dict[str, Any] = DATA) -> tuple[dict[str, Any], Session]:
    """Train one arm configuration and return ``(metrics, session)``."""
    cfg = {**default_config(), "seed": seed, **cfg_overrides}
    session = create_session(data, cfg)
    epochs = 1 if cfg["model"] == "knn" else int(cfg["epochs"])
    for _ in range(epochs):
        train_epoch(session)
    return evaluate(session), session

def mean_std(values: list[float]) -> tuple[float, float]:
    """Return sample mean and standard deviation (ddof=1 when len >= 2)."""
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, math.sqrt(var)

def run_seed_comparison(seeds: tuple[int, ...] = (2020, 2021, 2022), data: dict[str, Any] = DATA) -> list[dict[str, Any]]:
    """Run BPR and LightGCN K=3 across multiple seeds and summarize mean +/- std."""
    arms = [STUDY_ARMS["baselines"][0], STUDY_ARMS["graph"][0]]
    summary: list[dict[str, Any]] = []
    for arm in arms:
        all_recalls: list[float] = []
        cold_recalls: list[float] = []
        for seed in seeds:
            metrics, _ = fit_arm(arm["cfg"], seed=seed, data=data)
            all_recalls.append(metrics["all"]["recall"])
            cold_recalls.append(metrics["cold"]["recall"])
        all_m, all_s = mean_std(all_recalls)
        cold_m, cold_s = mean_std(cold_recalls)
        summary.append(
            {
                "label": arm["label"],
                "seeds": list(seeds),
                "all_mean": all_m,
                "all_std": all_s,
                "cold_mean": cold_m,
                "cold_std": cold_s,
            }
        )
    return summary

def build_sweep_arms(dim: int = 16, epochs: int = 12, seed: int = 2020) -> list[dict[str, Any]]:
    """Build the 11-arm proposal sweep configuration list."""
    base = {"dim": dim, "epochs": epochs, "seed": seed}
    return [
        {"label": "BPR (K=0)", "cfg": {**base, "model": "bpr", "layers": 0}},
        {"label": "ItemKNN", "cfg": {**base, "model": "knn", "layers": 0, "epochs": 1}},
        {"label": "LightGCN K=1", "cfg": {**base, "model": "lightgcn", "layers": 1, "combine": "uniform", "self_loops": False}},
        {"label": "LightGCN K=2", "cfg": {**base, "model": "lightgcn", "layers": 2, "combine": "uniform", "self_loops": False}},
        {"label": "LightGCN K=3", "cfg": {**base, "model": "lightgcn", "layers": 3, "combine": "uniform", "self_loops": False}},
        {"label": "LightGCN K=4", "cfg": {**base, "model": "lightgcn", "layers": 4, "combine": "uniform", "self_loops": False}},
        {"label": "Last layer only", "cfg": {**base, "model": "lightgcn", "layers": 3, "combine": "last", "self_loops": False}},
        {"label": "Self-loops", "cfg": {**base, "model": "lightgcn", "layers": 3, "combine": "uniform", "self_loops": True}},
        {"label": "Learned mix", "cfg": {**base, "model": "lightgcn", "layers": 3, "combine": "learned", "self_loops": False}},
        {"label": "Genre fusion", "cfg": {**base, "model": "side", "layers": 3, "combine": "uniform", "self_loops": False}},
        {"label": "NGCF-lite", "cfg": {**base, "model": "ngcf", "layers": 3, "self_loops": False, "lr": 0.01}},
    ]

def format_pilot_claim(rows: list[dict[str, Any]]) -> str:
    """Format the summary claim string from a completed 11-arm pilot sweep."""
    by_label = {row["label"]: row["metrics"] for row in rows}
    light = by_label.get("LightGCN K=3")
    bpr = by_label.get("BPR (K=0)")
    last = by_label.get("Last layer only")
    side = by_label.get("Genre fusion")
    if not (light and bpr and last and side):
        return ""
    return " ".join(
        [
            "Pilot only -- MovieLens subset, 66 users, cold cohort truncated to 3 training edges. Not ml-1m.",
            f"Uniform LightGCN K=3 Recall@10 {light['all']['recall']:.3f} (cold {light['cold']['recall']:.3f}) vs BPR {bpr['all']['recall']:.3f}.",
            f"Last-layer-only user cosine {last['smoothness']:.2f} vs uniform {light['smoothness']:.2f}.",
            f"Genre fusion tail Recall@10 {side['tail']['recall']:.3f} vs LightGCN {light['tail']['recall']:.3f}.",
            "Replace this sentence with the RecBole ml-1m result before the Week 12 talk.",
        ]
    )

def run_proposal_sweep(dim: int = 16, epochs: int = 12, seed: int = 2020, data: dict[str, Any] = DATA) -> dict[str, Any]:
    """Run all 11 arms of the pilot proposal sweep and generate the claim summary."""
    rows: list[dict[str, Any]] = []
    for arm in build_sweep_arms(dim=dim, epochs=epochs, seed=seed):
        metrics, _ = fit_arm(arm["cfg"], seed=seed, data=data)
        rows.append({"label": arm["label"], "metrics": metrics})
    return {"rows": rows, "claim": format_pilot_claim(rows)}

def recommend_titles(session: Session, user_index: int, k: int = 8, data: dict[str, Any] = DATA) -> dict[str, Any]:
    """Return top-K unseen movie recommendations with titles for a pilot user index."""
    if not 0 <= user_index < len(data["users"]):
        raise IndexError(f"user_index {user_index} out of range 0..{len(data['users']) - 1}")
    picks = recommend_user(session, user_index, k=k)
    train_count = sum(1 for u, _ in data["train"] if u == user_index)
    return {
        "user": data["users"][user_index],
        "cold": data["roles"][user_index] == 1,
        "train_count": train_count,
        "picks": [
            {"item": p["item"], "title": data["items"][p["item"]]["t"], "score": p["score"]}
            for p in picks
        ],
    }

def _print_model_table(rows: list[dict[str, Any]]) -> None:
    print(f"{'Model':<18} {'R@10':>6} {'N@10':>6} {'H@10':>6} {'ColdR':>6} {'TailR':>6} {'Cosine':>7}")
    for row in rows:
        m = row["metrics"]
        print(
            f"{row['label']:<18} "
            f"{m['all']['recall']:>6.3f} {m['all']['ndcg']:>6.3f} {m['all']['hr']:>6.3f} "
            f"{m['cold']['recall']:>6.3f} {m['tail']['recall']:>6.3f} {m['smoothness']:>7.3f}"
        )

def _print_cold_report(metrics: dict[str, Any]) -> None:
    drop = metrics["all"]["recall"] - metrics["cold"]["recall"]
    print(f"Recall drop (all - cold): {drop:.3f} | Coverage@10: {metrics['coverage']:.3f} | Cosine: {metrics['smoothness']:.3f}")
    print(f"{'Slice':<16} {'n':>4} {'R@10':>6} {'N@10':>6} {'H@10':>6} {'R@20':>6}")
    for label, key in (
        ("All users", "all"),
        ("Cold users <=5", "cold"),
        ("Warm users", "warm"),
        ("Tail films <=5", "tail"),
        ("Head films", "head"),
    ):
        s = metrics[key]
        print(f"{label:<16} {s['n']:>4} {s['recall']:>6.3f} {s['ndcg']:>6.3f} {s['hr']:>6.3f} {s['recall20']:>6.3f}")

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="COMP 4330SEF pilot study & research CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("facts", help="Print MovieLens pilot dataset statistics")

    p_study = sub.add_parser("study", help="Run the 6-step proposal pilot study")
    p_study.add_argument(
        "--step",
        default="all",
        choices=["all", "baselines", "graph", "seeds", "ablation", "cold", "extensions"],
    )

    p_sweep = sub.add_parser("sweep", help="Run the 11-arm proposal sweep")
    p_sweep.add_argument("--dim", type=int, default=16)
    p_sweep.add_argument("--epochs", type=int, default=12)
    p_sweep.add_argument("--seed", type=int, default=2020)

    p_train = sub.add_parser("train", help="Train a single custom pilot setting")
    p_train.add_argument("--model", default="lightgcn", choices=["bpr", "lightgcn", "side", "ngcf", "knn"])
    p_train.add_argument("--layers", type=int, default=3)
    p_train.add_argument("--combine", default="uniform", choices=["uniform", "last", "learned"])
    p_train.add_argument("--self-loops", action="store_true")
    p_train.add_argument("--dim", type=int, default=16)
    p_train.add_argument("--epochs", type=int, default=16)
    p_train.add_argument("--seed", type=int, default=2020)

    p_rec = sub.add_parser("recommend", help="Fit LightGCN K=3 and recommend top-K movies for a user")
    p_rec.add_argument("--user", type=int, default=0, help="Pilot user index (0..65)")
    p_rec.add_argument("--k", type=int, default=8)
    p_rec.add_argument("--epochs", type=int, default=12)

    if _HAS_RESEARCH:
        p_find = sub.add_parser("findings", help="Search the 62 paper/implementation findings")
        p_find.add_argument("--theme", default="All", choices=["All", *THEMES])
        p_find.add_argument("--query", default="")

        p_slides = sub.add_parser("slides", help="Inspect talk and backup slides")
        p_slides.add_argument("--part", default="All", choices=["All", "Talk", "Backup"])
        p_slides.add_argument("--markdown", action="store_true")
        p_slides.add_argument("--notes", action="store_true")

        sub.add_parser("protocol", help="Print team ownership, cold steps, report rubric, and config paths")

    args = parser.parse_args(argv)

    if args.cmd == "facts":
        facts = dataset_facts()
        for key, value in facts.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
        return

    if args.cmd == "study":
        light_metrics = None
        if args.step in ("all", "baselines"):
            print("== Step 2: Baselines ==")
            _print_model_table([{"label": a["label"], "metrics": fit_arm(a["cfg"])[0]} for a in STUDY_ARMS["baselines"]])
        if args.step in ("all", "graph", "cold"):
            print("== Step 3: Graph ==")
            graph_rows = []
            for arm in STUDY_ARMS["graph"]:
                m, _ = fit_arm(arm["cfg"])
                if arm["id"] == "light":
                    light_metrics = m
                graph_rows.append({"label": arm["label"], "metrics": m})
            if args.step in ("all", "graph"):
                _print_model_table(graph_rows)
        if args.step in ("all", "seeds"):
            print("== Step 3b: 3-Seed Spread ==")
            for row in run_seed_comparison():
                print(
                    f"{row['label']:<14} R@10={row['all_mean']:.3f} +/- {row['all_std']:.3f} | "
                    f"Cold R@10={row['cold_mean']:.3f} +/- {row['cold_std']:.3f}"
                )
        if args.step in ("all", "ablation"):
            print("== Step 4: One-Factor Ablation ==")
            _print_model_table([{"label": a["label"], "metrics": fit_arm(a["cfg"])[0]} for a in STUDY_ARMS["ablation"]])
        if args.step in ("all", "cold") and light_metrics is not None:
            print("== Step 5: Cold Slices (LightGCN K=3) ==")
            _print_cold_report(light_metrics)
        if args.step in ("all", "extensions"):
            print("== Step 6: Extensions ==")
            _print_model_table([{"label": a["label"], "metrics": fit_arm(a["cfg"])[0]} for a in STUDY_ARMS["extensions"]])
        return

    if args.cmd == "sweep":
        res = run_proposal_sweep(dim=args.dim, epochs=args.epochs, seed=args.seed)
        _print_model_table(res["rows"])
        print("\n" + res["claim"])
        return

    if args.cmd == "train":
        cfg = {
            "model": args.model,
            "layers": 0 if args.model in ("bpr", "knn") else args.layers,
            "combine": args.combine,
            "self_loops": False if args.model == "ngcf" else args.self_loops,
            "dim": args.dim,
            "lr": 0.01 if args.model == "ngcf" else default_config()["lr"],
            "epochs": args.epochs,
        }
        metrics, _ = fit_arm(cfg, seed=args.seed)
        _print_cold_report(metrics)
        print("alphas:", ", ".join(f"{a:.2f}" for a in metrics["alphas"]) or "n/a")
        return

    if args.cmd == "recommend":
        _, session = fit_arm({"model": "lightgcn", "layers": 3, "epochs": args.epochs})
        rec = recommend_titles(session, args.user, k=args.k)
        role = "cold" if rec["cold"] else "warm"
        print(f"User {rec['user']} ({role}, {rec['train_count']} train films):")
        for idx, pick in enumerate(rec["picks"], start=1):
            print(f"  {idx}. {pick['title']} ({pick['score']:.3f})")
        return

    if args.cmd == "findings":
        items = search_findings(theme=args.theme, query=args.query)
        print(f"{len(items)} finding(s) matched:")
        for item in items:
            print(f"[{item['id']} | {item['theme']}] {item['point']}\n  -> {item['change']} ({item['source']})")
        return

    if args.cmd == "slides":
        if args.markdown:
            print(export_talk_markdown())
            return
        print(f"Talk duration: {TALK_MINUTES:.1f} min (6.0 min cap)")
        for slide in SLIDES:
            if args.part != "All" and slide["part"] != args.part:
                continue
            print("\n" + ("=" * 60))
            if args.notes:
                print(format_slide_notes(slide))
            else:
                print(f"[{slide['id']} | {slide['part']}] {slide['kicker']}")
                print(f"Claim: {slide['claim']}")
                for line in slide["lines"]:
                    print(f"  - {line}")
        if args.part == "All":
            print("\nDeck rules:")
            for rule in DECK_RULES:
                print(f"  * {rule['title']}: {rule['body']}")
        return

    if args.cmd == "protocol":
        print("Owners:")
        for owner in OWNERS:
            print(f"  - {owner['name']}: {owner['owns']} ({owner['file']})")
        print("\nCold slice steps:")
        for idx, step in enumerate(COLD_STEPS, start=1):
            print(f"  {idx}. {step}")
        print("\nReport sections:")
        for sec in REPORT_SECTIONS:
            print(f"  - {sec['section']} ({sec['weight']}): {sec['note']}")
        print("\nProtocol files:")
        for label, path in PROTOCOL_FILE_PATHS.items():
            status = "ok" if path.exists() else "missing"
            print(f"  - {label} [{status}]")

if __name__ == "__main__":
    main()
