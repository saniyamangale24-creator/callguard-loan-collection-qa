"""Evaluate all three approaches on both tasks and write everything to results/.

Approaches evaluated (call-level, against data/labels/labels.csv):

* ``regex``          - rules applied to all 100 calls (no training).
* ``ml_call_cv``     - out-of-fold predictions, 5-fold StratifiedGroupKFold grouped by call.
* ``ml_template_cv`` - out-of-fold predictions, 5-fold StratifiedGroupKFold grouped by
                       dialogue template (no script seen in training is in its test fold).
* ``ml_holdout``     - one stratified 70/30 split of calls (30 test calls).
* ``llm``            - LLM on all 100 calls (cached responses are reused).

Outputs: metrics.csv/.md, ml_utterance_metrics.csv, predictions.csv, errors.md,
call_lists.md, summary.json and charts (*.png).

Usage:  python -m src.evaluate [--llm auto|skip] [--rpm 8]
  --llm auto  run the LLM when a key is configured or responses are cached (default)
  --rpm       max live LLM requests per minute (free-tier friendly)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, train_test_split  # noqa: E402

from src import detectors  # noqa: E402
from src.common import text_model as tm  # noqa: E402
from src.common.llm_client import LLMError, LLMUnavailable, config_from_env  # noqa: E402
from src.common.schema import DetectionResult  # noqa: E402
from src.loader import Utterance, iter_calls  # noqa: E402
from src.privacy import ml_detector as privacy_ml  # noqa: E402
from src.privacy.ordering import decide  # noqa: E402
from src.profanity import ml_detector as profanity_ml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42

TARGETS = [("agent_profanity", "profanity", "Agent profanity"),
           ("customer_profanity", "profanity", "Customer profanity"),
           ("privacy_violation", "privacy", "Privacy violation")]
APPROACH_NAMES = {
    "regex": "Regex",
    "ml_call_cv": "ML (5-fold CV, grouped by call)",
    "ml_template_cv": "ML (5-fold CV, grouped by template)",
    "ml_holdout": "ML (30% held-out calls)",
    "llm": "LLM",
}
# Reference categorical palette, fixed order (identity follows the approach, never its rank).
COLORS = {"regex": "#257de0", "ml_call_cv": "#f47230", "ml_template_cv": "#00b894",
          "ml_holdout": "#f2a600", "llm": "#ee7fac"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CallResults = dict[str, dict[str, DetectionResult]]  # call_id -> task -> result


# --------------------------------------------------------------------------- helpers
def predicted(target: str, r: DetectionResult) -> bool:
    """Call-level prediction for one evaluation target."""
    if target == "agent_profanity":
        return bool(r.details["agent_present"])
    if target == "customer_profanity":
        return bool(r.details["customer_present"])
    return bool(r.present)


def short(text: str, n: int = 70) -> str:
    """Truncate a snippet for tables."""
    return text if len(text) <= n else text[: n - 1] + "…"


def gold_turns(utt: pd.DataFrame) -> dict[str, dict]:
    """Gold evidence per call: profane turns per side and the ordering turns."""
    out = {}
    for cid, g in utt.groupby("call_id"):
        d = decide(g["speaker"].tolist(), g["is_disclosure"].astype(bool).tolist(),
                   g["is_verification"].astype(bool).tolist())
        out[cid] = {
            "Agent": g[(g.is_profane == 1) & (g.speaker == "Agent")][["turn", "text"]].values.tolist(),
            "Customer": g[(g.is_profane == 1) & (g.speaker == "Customer")][["turn", "text"]].values.tolist(),
            "disclosure": d.first_disclosure_turn, "verification": d.verification_completed_turn,
        }
    return out


def reason(target: str, r: DetectionResult, gold: dict, false_positive: bool) -> str:
    """Short human-readable reason for a false positive / false negative."""
    if target != "privacy_violation":
        side = "Agent" if target == "agent_profanity" else "Customer"
        if false_positive:
            parts = [f"t{e.turn} “{short(e.text, 50)}”" + (f" terms={e.terms}" if e.terms else "")
                     + (f" p={e.score:.2f}" if e.score is not None else "")
                     for e in r.evidence if e.speaker == side]
            msg = "flagged " + "; ".join(parts)
        else:
            missed = "; ".join(f"t{t} “{short(x, 50)}”" for t, x in gold[side])
            msg = f"missed {missed}"
            p = r.details.get(f"{side.lower()}_max_prob")
            if p is not None:
                msg += f" (max p={p:.2f})"
    else:
        msg = (f"pred disclosure=t{r.details.get('first_disclosure_turn')}, "
               f"verification=t{r.details.get('verification_completed_turn')} vs gold "
               f"disclosure=t{gold['disclosure']}, verification=t{gold['verification']}")
    if r.details.get("rationale"):
        msg += f" — LLM: {short(r.details['rationale'], 90)}"
    return msg


# --------------------------------------------------------------------------- approaches
def run_regex(calls: dict[str, list[Utterance]]) -> CallResults:
    """Regex on every call."""
    for u in list(calls.values())[:3]:  # warm-up (regex compilation)
        detectors.run("profanity", "regex", u), detectors.run("privacy", "regex", u)
    return {cid: {t: detectors.run(t, "regex", u) for t in ("profanity", "privacy")} for cid, u in calls.items()}


def ml_latencies(calls: dict[str, list[Utterance]]) -> dict[str, float]:
    """Mean per-call inference latency of the shipped (final) models."""
    first = next(iter(calls.values()))
    detectors.run("profanity", "ml", first), detectors.run("privacy", "ml", first)  # load + warm-up
    lat = {t: [detectors.run(t, "ml", u).latency_ms for u in calls.values()] for t in ("profanity", "privacy")}
    return {t: float(np.mean(v)) for t, v in lat.items()}


def results_from_probs(calls: dict[str, list[Utterance]], utt: pd.DataFrame,
                       probs: dict[str, np.ndarray], call_ids: list[str]) -> CallResults:
    """Aggregate turn probabilities to call results with the same code the detectors use."""
    out: CallResults = {}
    for cid in call_ids:
        idx = np.flatnonzero(utt["call_id"].to_numpy() == cid)
        u = calls[cid]
        out[cid] = {"profanity": profanity_ml.aggregate(u, probs["profane"][idx]),
                    "privacy": privacy_ml.aggregate(u, probs["disclosure"][idx], probs["verification"][idx])}
    return out


def oof_probs(utt: pd.DataFrame, frame: pd.DataFrame, groups: np.ndarray) -> dict[str, np.ndarray]:
    """Out-of-fold utterance probabilities for the three models (5-fold, grouped)."""
    out = {}
    for kind in tm.KINDS:
        y = utt[tm.LABEL_COLUMN[kind]].to_numpy()
        p = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, te in cv.split(frame, y, groups):
            p[te] = tm.predict_proba(tm.fit(kind, frame.iloc[tr], y[tr]), frame.iloc[te])
        out[kind] = p
    return out


def holdout_probs(utt: pd.DataFrame, frame: pd.DataFrame, labels: pd.DataFrame
                  ) -> tuple[dict[str, np.ndarray], list[str]]:
    """Train on 70% of calls, predict the other 30% (stratified by call label combination)."""
    combo = labels["agent_profanity"] + 2 * labels["customer_profanity"] + 4 * labels["privacy_violation"]
    train_ids, test_ids = train_test_split(labels["call_id"], test_size=0.3, stratify=combo, random_state=SEED)
    tr = utt["call_id"].isin(set(train_ids)).to_numpy()
    out = {}
    for kind in tm.KINDS:
        y = utt[tm.LABEL_COLUMN[kind]].to_numpy()
        p = np.full(len(y), np.nan)
        p[~tr] = tm.predict_proba(tm.fit(kind, frame[tr], y[tr]), frame[~tr])
        out[kind] = p
    return out, sorted(test_ids)


def run_llm(calls: dict[str, list[Utterance]], rpm: float) -> tuple[Optional[CallResults], str]:
    """LLM on every call (cache first). Returns (results or None, status message)."""
    cfg = config_from_env()
    results: CallResults = {}
    errors = 0
    for i, (cid, u) in enumerate(calls.items()):
        results[cid] = {}
        for task in ("profanity", "privacy"):
            try:
                r = detectors.run(task, "llm", u, cfg)
            except LLMUnavailable:
                return None, (f"not run: no {cfg.provider} API key configured and responses not cached "
                              f"({len(results) - 1}/{len(calls)} calls available)")
            except LLMError as exc:
                errors += 1
                print(f"  LLM error on {cid}/{task}: {exc}")
                r = DetectionResult(False, None, [], None, 0.0, task, "llm",
                                    {"agent_present": False, "customer_present": False, "error": str(exc)})
            results[cid][task] = r
            if not r.details.get("cached", True) and rpm > 0:
                time.sleep(60.0 / rpm)
        if (i + 1) % 10 == 0:
            print(f"  LLM: {i + 1}/{len(calls)} calls")
    status = f"run: {cfg.provider}/{cfg.model}" + (f" ({errors} failed requests counted as negative)" if errors else "")
    return results, status


# --------------------------------------------------------------------------- metrics
def score(labels: pd.DataFrame, res: CallResults, target: str) -> dict:
    """Classification metrics for one target over the calls present in ``res``."""
    ids = [c for c in labels["call_id"] if c in res]
    task = "privacy" if target == "privacy_violation" else "profanity"
    y = labels.set_index("call_id").loc[ids, target].to_numpy().astype(int)
    p = np.array([int(predicted(target, res[c][task])) for c in ids])
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"n": len(ids), "accuracy": (tp + tn) / len(ids), "precision": prec, "recall": rec, "f1": f1,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "fp_ids": [c for c, yy, pp in zip(ids, y, p) if pp and not yy],
            "fn_ids": [c for c, yy, pp in zip(ids, y, p) if yy and not pp]}


def utterance_metrics(utt: pd.DataFrame, probs: dict[str, np.ndarray], scheme: str) -> list[dict]:
    """Turn-level P/R/F1 of the three ML models for one evaluation scheme."""
    rows = []
    for kind in tm.KINDS:
        mask = ~np.isnan(probs[kind])
        y = utt[tm.LABEL_COLUMN[kind]].to_numpy()[mask]
        p = (probs[kind][mask] >= tm.DEFAULT_THRESHOLD).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
        rows.append({"scheme": scheme, "model": kind, "n_turns": int(mask.sum()), "positives": int(y.sum()),
                     "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
    return rows


def regex_utterance_metrics(utt: pd.DataFrame, calls: dict[str, list[Utterance]]) -> list[dict]:
    """Turn-level agreement of the regex rules with the gold turn labels."""
    from src.privacy.regex_detector import label_turns
    from src.profanity.regex_detector import find_terms

    prof, disc, verif = [], [], []
    for cid, u in calls.items():
        d, v, _ = label_turns(u)
        prof += [int(bool(find_terms(x.text))) for x in u]
        disc += [int(x) for x in d]
        verif += [int(x) for x in v]
    rows = []
    for kind, pred in (("profane", prof), ("disclosure", disc), ("verification", verif)):
        y = utt[tm.LABEL_COLUMN[kind]].to_numpy()
        prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        rows.append({"scheme": "regex (rules, all turns)", "model": kind, "n_turns": len(y),
                     "positives": int(y.sum()), "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(f1, 4)})
    return rows


ASSUMED_OUTPUT_TOKENS = 80  # the JSON answers are ~40-80 tokens; the upper end is used


def llm_cost_estimate(calls: dict[str, list[Utterance]]) -> pd.DataFrame:
    """Pre-run cost estimate from the real prompts (chars/4 ~ tokens) for each priced model."""
    from src.common.llm_client import PRICES_PER_M
    from src.privacy import llm_detector as pl
    from src.profanity import llm_detector as fl

    rows = []
    for task, mod in (("profanity", fl), ("privacy", pl)):
        chars = [len(mod.SYSTEM_PROMPT) + len(mod.build_user_prompt(u)) for u in calls.values()]
        tok_in = float(np.mean(chars)) / 4.0
        for model, (p_in, p_out) in PRICES_PER_M.items():
            rows.append({"task": task, "model": model, "est_input_tokens": round(tok_in),
                         "assumed_output_tokens": ASSUMED_OUTPUT_TOKENS,
                         "est_cost_per_1k_calls_usd": round((tok_in * p_in + ASSUMED_OUTPUT_TOKENS * p_out) / 1e3, 4)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- charts
def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_metric_bars(metrics: pd.DataFrame, approaches: list[str], value: str, path: Path,
                      title: str, fmt: Callable[[float], str], log: bool = False, per_target: bool = True,
                      legend_names: Optional[dict[str, str]] = None) -> None:
    """Grouped bar chart: one group per target, one bar per approach, direct value labels."""
    groups = [t for t, _, _ in TARGETS] if per_target else ["profanity", "privacy"]
    names = {t: n for t, _, n in TARGETS} if per_target else {"profanity": "Profanity", "privacy": "Privacy"}
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
    width = 0.8 / len(approaches)
    for i, a in enumerate(approaches):
        vals = []
        for g in groups:
            sel = metrics[(metrics.approach == a) & ((metrics.target == g) if per_target else (metrics.task == g))]
            vals.append(float(sel[value].iloc[0]) if len(sel) else np.nan)
        xs = np.arange(len(groups)) + (i - (len(approaches) - 1) / 2) * width
        bars = ax.bar(xs, vals, width - 0.02, color=COLORS[a], label=(legend_names or APPROACH_NAMES)[a],
                      edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                            fontsize=9, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(len(groups)), [names[g] for g in groups], color=INK)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel("ms per call", color=INK2, fontsize=9)
    else:
        ax.set_ylim(0, 1.12)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=min(len(approaches), 3), loc="upper left",
              bbox_to_anchor=(0, -0.1), labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_confusion(metrics: pd.DataFrame, approaches: list[str], path: Path) -> None:
    """Grid of 2x2 confusion matrices (rows: targets, columns: approaches)."""
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#84b9f3", "#1757ac"])
    fig, axes = plt.subplots(len(TARGETS), len(approaches), figsize=(2.3 * len(approaches), 6.6), dpi=150,
                             squeeze=False)
    for r, (target, _, tname) in enumerate(TARGETS):
        for c, a in enumerate(approaches):
            ax = axes[r][c]
            m = metrics[(metrics.approach == a) & (metrics.target == target)].iloc[0]
            cm = np.array([[m.tn, m.fp], [m.fn, m.tp]])
            ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(cm.max(), 1))
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                        color="white" if v > cm.max() * 0.6 else INK)
            ax.set_xticks([0, 1], ["pred 0", "pred 1"], fontsize=7, color=INK2)
            ax.set_yticks([0, 1], ["true 0", "true 1"], fontsize=7, color=INK2)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(APPROACH_NAMES[a].replace(" (", "\n("), fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(tname, fontsize=9, color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    """Run the full evaluation and write all artefacts to results/."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["auto", "skip"], default="auto")
    ap.add_argument("--rpm", type=float, default=8.0)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    labels = pd.read_csv(ROOT / "data/labels/labels.csv")
    utt = pd.read_csv(ROOT / "data/labels/utterances.csv").sort_values(["call_id", "turn"]).reset_index(drop=True)
    calls = dict(iter_calls(ROOT / "data/raw"))
    frame = tm.frame_from_labels(utt)
    gold = gold_turns(utt)
    all_ids = list(calls)

    print("Regex ...")
    res: dict[str, CallResults] = {"regex": run_regex(calls)}
    print("ML: call-grouped CV, template-grouped CV, hold-out ...")
    p_call = oof_probs(utt, frame, utt["call_id"].to_numpy())
    p_tpl = oof_probs(utt, frame, utt["template_id"].to_numpy())
    p_hold, hold_ids = holdout_probs(utt, frame, labels)
    res["ml_call_cv"] = results_from_probs(calls, utt, p_call, all_ids)
    res["ml_template_cv"] = results_from_probs(calls, utt, p_tpl, all_ids)
    res["ml_holdout"] = results_from_probs(calls, utt, p_hold, hold_ids)
    ml_lat = ml_latencies(calls)

    llm_status = "skipped (--llm skip)"
    if args.llm != "skip":
        print("LLM ...")
        llm_res, llm_status = run_llm(calls, args.rpm)
        if llm_res is not None:
            res["llm"] = llm_res
    print(f"LLM {llm_status}")
    approaches = list(res)

    # ---- metrics table
    rows = []
    for a in approaches:
        for target, task, tname in TARGETS:
            m = score(labels, res[a], target)
            rs = [res[a][c][task] for c in res[a]]
            if a == "regex":
                lat = float(np.mean([r.latency_ms for r in rs]))
            elif a.startswith("ml"):
                lat = ml_lat[task]
            else:
                lat = float(np.mean([r.latency_ms for r in rs]))
            costs = [r.details.get("cost_usd") for r in rs]
            cost = (float(np.mean([c for c in costs if c is not None])) * 1000
                    if a == "llm" and any(c is not None for c in costs) else 0.0)
            toks_in = float(np.mean([r.details.get("input_tokens", 0) for r in rs])) if a == "llm" else 0.0
            toks_out = float(np.mean([r.details.get("output_tokens", 0) for r in rs])) if a == "llm" else 0.0
            rows.append({"target": target, "task": task, "target_name": tname, "approach": a,
                         "approach_name": APPROACH_NAMES[a], **m, "avg_latency_ms": lat,
                         "cost_per_1k_calls_usd": cost, "avg_input_tokens": toks_in, "avg_output_tokens": toks_out})
    metrics = pd.DataFrame(rows)
    out = metrics.drop(columns=["fp_ids", "fn_ids"]).copy()
    out["fp_ids"] = metrics["fp_ids"].map(" ".join)
    out["fn_ids"] = metrics["fn_ids"].map(" ".join)
    out.round(4).to_csv(RESULTS / "metrics.csv", index=False)

    md = ["| Target | Approach | n | Acc | Prec | Rec | F1 | TP | FP | FN | TN | Latency/call (ms) | Cost / 1k calls (USD) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, m in metrics.iterrows():
        md.append(f"| {m.target_name} | {m.approach_name} | {m.n} | {m.accuracy:.3f} | {m.precision:.3f} | "
                  f"{m.recall:.3f} | {m.f1:.3f} | {m.tp} | {m.fp} | {m.fn} | {m.tn} | {m.avg_latency_ms:.2f} | "
                  f"{m.cost_per_1k_calls_usd:.4f} |")
    (RESULTS / "metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- utterance-level ML metrics
    um = (regex_utterance_metrics(utt, calls) + utterance_metrics(utt, p_call, "ml call-grouped CV")
          + utterance_metrics(utt, p_tpl, "ml template-grouped CV") + utterance_metrics(utt, p_hold, "ml hold-out"))
    pd.DataFrame(um).to_csv(RESULTS / "ml_utterance_metrics.csv", index=False)
    llm_cost_estimate(calls).to_csv(RESULTS / "llm_cost_estimate.csv", index=False)

    # ---- per-call predictions
    pred = labels[["call_id", "template_id", "agent_profanity", "customer_profanity", "privacy_violation"]].copy()
    for a in approaches:
        for target, task, _ in TARGETS:
            pred[f"{a}__{target}"] = [int(predicted(target, res[a][c][task])) if c in res[a] else None
                                      for c in pred.call_id]
        for task in ("profanity", "privacy"):
            pred[f"{a}__{task}_confidence"] = [res[a][c][task].confidence if c in res[a] else None
                                               for c in pred.call_id]
    pred.to_csv(RESULTS / "predictions.csv", index=False)

    # ---- error analysis
    err = ["# False positives / false negatives\n", f"LLM status: {llm_status}\n"]
    for _, m in metrics.iterrows():
        task = m.task
        if not m.fp_ids and not m.fn_ids:
            err.append(f"## {m.target_name} — {m.approach_name}\n\nNo errors (n={m.n}).\n")
            continue
        err.append(f"## {m.target_name} — {m.approach_name}\n\n| Call | Type | Reason |\n|---|---|---|")
        for cid in m.fp_ids:
            err.append(f"| {cid} | FP | {reason(m.target, res[m.approach][cid][task], gold[cid], True)} |")
        for cid in m.fn_ids:
            err.append(f"| {cid} | FN | {reason(m.target, res[m.approach][cid][task], gold[cid], False)} |")
        err.append("")
    (RESULTS / "errors.md").write_text("\n".join(err) + "\n", encoding="utf-8")

    # ---- call lists
    cl = ["# Call IDs flagged by each approach\n",
          "ML lists are out-of-fold predictions (each call predicted by a model that never saw it); "
          "the hold-out list covers its 30 test calls only.\n"]
    for target, task, tname in TARGETS:
        cl.append(f"## {tname}\n")
        g = labels.loc[labels[target] == 1, "call_id"].tolist()
        cl.append(f"- **Ground truth** ({len(g)}): {', '.join(g)}")
        for a in approaches:
            ids = [c for c in res[a] if predicted(target, res[a][c][task])]
            cl.append(f"- **{APPROACH_NAMES[a]}** ({len(ids)}): {', '.join(ids) or '—'}")
        cl.append("")
    (RESULTS / "call_lists.md").write_text("\n".join(cl) + "\n", encoding="utf-8")

    # ---- charts
    chart_metric_bars(metrics, approaches, "f1", RESULTS / "f1_comparison.png", "F1 score by target and approach",
                      lambda v: f"{v:.2f}")
    lat_approaches = [a for a in ("regex", "ml_call_cv", "llm") if a in approaches]
    chart_metric_bars(metrics[metrics.target != "customer_profanity"], lat_approaches, "avg_latency_ms",
                      RESULTS / "latency.png", "Mean latency per call (ms, log scale)",
                      lambda v: f"{v:.1f}" if v < 100 else f"{v:,.0f}", log=True, per_target=False,
                      legend_names={"regex": "Regex", "ml_call_cv": "ML (shipped model)", "llm": "LLM"})
    chart_confusion(metrics, approaches, RESULTS / "confusion_matrices.png")

    summary = {"llm_status": llm_status, "llm_ran": "llm" in res, "n_calls": len(calls),
               "holdout_test_calls": hold_ids, "approaches": approaches,
               "metrics": json.loads(out.round(4).to_json(orient="records"))}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("\n" + "\n".join(md))
    print("\n" + (RESULTS / "call_lists.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
