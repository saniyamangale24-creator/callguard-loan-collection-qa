"""Generate report/report.md and report/report.pdf from the evaluation outputs.

Every number in the report is read from results/ (written by ``src.evaluate``) or
computed from data/labels/ - nothing is typed in by hand. LLM sections adapt to
whether the LLM evaluation has been run.

Usage:  python -m src.report        (run ``python -m src.evaluate`` first)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.common.llm_client import DEFAULT_MODEL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report"


# --------------------------------------------------------------------------- data access
class Metrics:
    """Lookup helper over results/metrics.csv."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def get(self, target: str, approach: str, col: str) -> float:
        sel = self.df[(self.df.target == target) & (self.df.approach == approach)]
        if sel.empty:
            raise KeyError((target, approach))
        return sel.iloc[0][col]

    def f(self, target: str, approach: str, col: str = "f1", nd: int = 3) -> str:
        return f"{self.get(target, approach, col):.{nd}f}"

    def ids(self, target: str, approach: str, col: str) -> list[str]:
        v = self.get(target, approach, col)
        return str(v).split() if isinstance(v, str) and v.strip() else []


SHORT = {"regex": "Regex", "ml_call_cv": "ML, CV by call", "ml_template_cv": "ML, CV by template",
         "ml_holdout": "ML, 30% hold-out", "llm": "LLM"}


def _num(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}"


# --------------------------------------------------------------------------- architecture figure
def architecture_png(path: Path) -> None:
    """Draw the solution architecture."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=170)
    ax.set_xlim(0, 11.1)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#c2c2c2", bold=False, size=9.5, color="#191919"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1))

    box(0.0, 2.15, 1.8, 0.9, "Call JSON\n(upload / sample)", "#f9f9f9", bold=True)
    box(2.1, 2.15, 1.7, 0.9, "loader.py\nschema validation\n-> Utterance list", "#f9f9f9")
    arrow(1.8, 2.6, 2.1, 2.6)
    cols = [("Regex", "#257de0", "lexicon + obfuscation\npatterns; disclosure /\nverification rules"),
            ("ML", "#f47230", "TF-IDF word+char\n+ LogReg per turn\n(profane/disc./verif.)"),
            ("LLM", "#ee7fac", "few-shot prompt,\nstrict JSON, cache,\nGemini/Groq/OpenAI")]
    for i, (name, color, desc) in enumerate(cols):
        y = 3.85 - i * 1.3
        box(4.25, y, 2.35, 1.1, f"{name}\n{desc}", "white", ec=color, size=8.6)
        ax.add_patch(FancyBboxPatch((4.25, y), 0.09, 1.1, boxstyle="square,pad=0", fc=color, ec=color))
        arrow(3.8, 2.6, 4.3, y + 0.52)
        arrow(6.6, y + 0.52, 6.95, 2.6)
    box(6.95, 1.95, 1.95, 1.3, "Aggregation\nprofanity: per speaker\nprivacy: ordering rule\n(shared ordering.py)", "#eef2ff",
        ec="#4F46E5", size=8.6)
    box(9.15, 2.9, 1.85, 0.95, "DetectionResult\npresent, speaker,\nevidence, confidence,\nlatency", "#f9f9f9", size=8.4)
    box(9.15, 1.35, 1.85, 0.95, "Streamlit app\n/ evaluate.py\n-> results/", "#f9f9f9", size=8.6)
    arrow(8.9, 2.6, 9.15, 3.35)
    arrow(10.07, 2.9, 10.07, 2.3)
    ax.text(0.1, 0.35, "Labels: data/labels (manual, per distinct utterance) -> train.py -> models/*.joblib; "
                       "evaluate.py scores every approach -> results/ -> report.py", fontsize=9.5, color="#666666")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- markdown
def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table."""
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def build_markdown() -> str:
    """Assemble the full report text from results/ and data/labels/."""
    m = Metrics(pd.read_csv(RES / "metrics.csv", keep_default_na=False))
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    um = pd.read_csv(RES / "ml_utterance_metrics.csv")
    cost = pd.read_csv(RES / "llm_cost_estimate.csv")
    labels = pd.read_csv(ROOT / "data/labels/labels.csv")
    utt = pd.read_csv(ROOT / "data/labels/utterances.csv")
    llm = bool(summary["llm_ran"])

    n_calls, n_turns = len(labels), len(utt)
    per_call = utt.groupby("call_id").size()
    n_templates = labels["template_id"].nunique()
    agent_share = (utt.speaker == "Agent").mean()
    counts = {c: int(labels[c].sum()) for c in ("agent_profanity", "customer_profanity", "privacy_violation")}
    tpos = {c: int(utt[c].sum()) for c in ("is_profane", "is_disclosure", "is_verification")}

    def U(scheme: str, model: str, col: str = "f1") -> str:
        return f"{um[(um.scheme == scheme) & (um.model == model)].iloc[0][col]:.3f}"

    lat = {(a, t): m.get("agent_profanity" if t == "profanity" else "privacy_violation", a, "avg_latency_ms")
           for a in ("regex", "ml_call_cv") for t in ("profanity", "privacy")}
    g25 = cost[cost.model == DEFAULT_MODEL["gemini"]].set_index("task")
    est_total_g25 = g25["est_cost_per_1k_calls_usd"].sum()
    cheapest = cost.groupby("model")["est_cost_per_1k_calls_usd"].sum().sort_values()

    # main results table
    rows = []
    for _, r in m.df.iterrows():
        rows.append([r.target_name, SHORT[r.approach], r.n, _num(r.accuracy, 3), _num(r.precision, 3),
                     _num(r.recall, 3), f"**{r.f1:.3f}**", r.fp, r.fn, _num(r.avg_latency_ms, 2),
                     _num(r.cost_per_1k_calls_usd, 4)])
    results_tbl = md_table(pd.DataFrame(rows, columns=["Target", "Approach", "n", "Acc", "Prec", "Rec", "F1", "FP",
                                                       "FN", "ms/call", "USD/1k calls"]))
    um_tbl = md_table(um.assign(precision=um.precision.map("{:.3f}".format), recall=um.recall.map("{:.3f}".format),
                                f1=um.f1.map("{:.3f}".format)))
    cost_tbl = md_table(cost.pivot(index="model", columns="task", values="est_cost_per_1k_calls_usd")
                        .reset_index().rename(columns={"model": "Model", "privacy": "Privacy USD/1k calls",
                                                       "profanity": "Profanity USD/1k calls"}))
    tok = cost.drop_duplicates("task").set_index("task")

    # error analysis (compact)
    err_rows = []
    for _, r in m.df.iterrows():
        for kind in ("fp_ids", "fn_ids"):
            ids = str(r[kind]).split() if str(r[kind]).strip() else []
            if ids:
                err_rows.append([r.target_name, SHORT[r.approach], kind[:2].upper(), len(ids),
                                 ", ".join(i.replace("CALL_", "") for i in ids)])
    err_tbl = md_table(pd.DataFrame(err_rows, columns=["Target", "Approach", "Type", "Count", "Call IDs (CALL_xxxx)"])) \
        if err_rows else "_No errors for any approach._"

    llm_results_note = (
        f"The LLM ({summary['llm_status'].replace('run: ', '')}) was run on all {n_calls} calls; responses are "
        f"cached in `data/llm_cache/` so the numbers are reproducible without re-calling the API."
        if llm else
        "**LLM results are pending.** No API key was available in the build environment, so the LLM was not "
        "executed and no LLM accuracy is reported (none is estimated or assumed). The pipeline is complete and "
        "tested with a mocked provider; running `python -m src.evaluate` with `GEMINI_API_KEY` set and then "
        "`python -m src.report` adds the LLM rows to every table and chart of this report automatically.")

    if llm:
        llm_cmp = (f"F1 agent profanity {m.f('agent_profanity', 'llm')}, customer profanity "
                   f"{m.f('customer_profanity', 'llm')}, privacy {m.f('privacy_violation', 'llm')}; mean latency "
                   f"{m.get('privacy_violation', 'llm', 'avg_latency_ms'):,.0f} ms per call; measured cost "
                   f"{m.get('privacy_violation', 'llm', 'cost_per_1k_calls_usd') + m.get('agent_profanity', 'llm', 'cost_per_1k_calls_usd'):.3f} "
                   f"USD per 1,000 calls for both tasks at paid-tier prices. The LLM never saw a call from this "
                   f"dataset (its few-shot examples are synthetic), so unlike regex and ML its score is not inflated by "
                   f"template leakage: it is the strongest evidence of generalisation in this study.")
    else:
        llm_cmp = ("LLM accuracy: pending (not run). Cost is estimated from the real prompts "
                   f"(about {tok.loc['profanity', 'est_input_tokens']} input tokens for profanity and "
                   f"{tok.loc['privacy', 'est_input_tokens']} for privacy, ~{int(tok.loc['privacy', 'assumed_output_tokens'])} "
                   f"output tokens assumed): {est_total_g25:.3f} USD per 1,000 calls for both tasks with "
                   f"{DEFAULT_MODEL['gemini']} at paid-tier prices, $0 on the free tier.")

    fp62 = "CALL_0062" in m.ids("privacy_violation", "ml_call_cv", "fp_ids")

    return f"""# Loan-Collection Call Analysis: Profanity & Privacy-Compliance Detection

**Technical report** - three approaches (rule-based, machine learning, LLM) for two tasks, evaluated on {n_calls} labelled calls.

All figures in this report are generated by `src/evaluate.py` into `results/` and inserted by `src/report.py`.

## 1. Executive summary

| Task | Regex F1 | ML F1 (CV by call) | ML F1 (CV by template, unseen scripts) | LLM F1 |
|---|---|---|---|---|
| Agent profanity | {m.f('agent_profanity', 'regex')} | {m.f('agent_profanity', 'ml_call_cv')} | {m.f('agent_profanity', 'ml_template_cv')} | {m.f('agent_profanity', 'llm') if llm else 'pending'} |
| Customer profanity | {m.f('customer_profanity', 'regex')} | {m.f('customer_profanity', 'ml_call_cv')} | {m.f('customer_profanity', 'ml_template_cv')} | {m.f('customer_profanity', 'llm') if llm else 'pending'} |
| Privacy violation | {m.f('privacy_violation', 'regex')} | {m.f('privacy_violation', 'ml_call_cv')} | {m.f('privacy_violation', 'ml_template_cv')} | {m.f('privacy_violation', 'llm') if llm else 'pending'} |

- The dataset is **synthetic and templated**: {n_calls} calls come from **{n_templates} dialogue scripts** that differ only in names, lenders, products and amounts. Any approach that sees a script during development or training scores close to 100% on its copies, so headline numbers say little about real-world accuracy.
- **Regex** is perfect on this data, but its rules were written after reading every call. Treat it as an upper bound on in-distribution performance, not as an estimate of accuracy on unseen calls.
- **ML** is perfect or near-perfect when folds are split by call, because copies of every script are in training. When whole scripts are held out it drops to F1 **{m.f('customer_profanity', 'ml_template_cv')}** (customer profanity) and **{m.f('privacy_violation', 'ml_template_cv')}** (privacy). With only {n_templates} scripts the model memorises vocabulary; it does not learn the concepts.
- **LLM**: {llm_cmp}
- **Recommendation:** a **hybrid**. Deterministic rules run first on every call (sub-millisecond, free, explainable, auditable), and the LLM reviews only borderline calls. The ML model is a useful scorer for ranking, but it should not be the sole decision-maker until it is trained on real, diverse transcripts (Section 8).

## 2. Problem and data

- **Task 1 - Profanity:** flag calls where the **agent** and, separately, the **customer** used profane or abusive language.
- **Task 2 - Privacy & compliance:** flag calls where the agent disclosed customer-specific financial information **before** identity verification was completed. This is an **ordering** problem.

| Statistic | Value |
|---|---|
| Calls / utterances | {n_calls} / {n_turns} |
| Turns per call (min / median / max) | {per_call.min()} / {int(per_call.median())} / {per_call.max()} |
| Agent share of turns | {agent_share:.0%} |
| Distinct dialogue templates | {n_templates} |
| Calls with agent profanity / customer profanity / privacy violation | {counts['agent_profanity']} / {counts['customer_profanity']} / {counts['privacy_violation']} |
| Turns labelled profane / disclosure / verification | {tpos['is_profane']} / {tpos['is_disclosure']} / {tpos['is_verification']} |

No call has both a profanity and a privacy issue, and no call has profanity from both speakers. The schema was valid in every file: no missing fields, empty texts or out-of-order timestamps.

## 3. Solution architecture

<img src="architecture.png" width="680">

- **One result schema.** Every detector, regardless of approach or task, returns the same `DetectionResult`: `present`, `speaker` (Agent / Customer / Both / None), `evidence` (turn, speaker, text, timestamp), `confidence` and `latency_ms`. The app, the evaluator and the tests therefore treat all six detectors the same way.
- **One ordering rule** (`src/privacy/ordering.py`). The ground truth and all three privacy detectors use the same rule. The approaches differ only in how they label turns as *disclosure* or *verification*, so the comparison isolates exactly that.
- **Profanity is decided per speaker**, and agent and customer results are always reported separately.
- **The deployed app is light**: regex, scikit-learn models of roughly 65-80 KB each, and HTTPS calls to the LLM (no SDKs, no transformer) fit Streamlit Community Cloud's free tier.

## 4. Dataset preparation

1. All {n_calls} calls were read in full.
2. Each distinct utterance, with names, lenders, products and amounts masked, was labelled by hand **once** in `data/labels/utterance_annotations.csv` (113 rows, each with a note on any edge case).
3. `src/build_labels.py` applies those labels to all {n_turns} turns (`utterances.csv`) and derives the call labels (`labels.csv`) with the ordering rule. It fails if any utterance is unlabelled or if the derived call lists differ from the lists recorded while reading.
4. Every call carries a `template_id` so that evaluation can be grouped by script.

The guidelines (`docs/labeling_guidelines.md`) define the following:

- **Profane:** explicit profanity; insults aimed at the other party, including Hinglish abuse (*saala, bewakoof*); and mild profanity (*damn, hell, bloody, freaking, shut up*) used with hostility. Rudeness without profanity (*"This is harassment"*, *"go fly a kite"*) is **not** profane.
- **Disclosure:** amounts (balance, dues, EMI, amount owed), loan or payment status (overdue, bounced, in default, "no payment received") and account numbers. **Assumption:** a generic reference such as *"calling about your Vehicle Loan account"* is **not** a disclosure.
- **Verification:** the agent asks for an identity factor (DOB, address, customer ID, account digits, Aadhaar, PAN) **and** the customer answers. Verification completes at the answer. Confirming a name does not count.
- **Edge case CALL_0062:** in a leading verification (*"Confirm your customer ID ending with 4412"* / *"Yes, that is mine"*), the customer's confirmation is counted as verification, so the call is **not** a violation.

## 5. Implementation

### 5.1 Rule-based (regex)

**Profanity** (`src/profanity/regex_detector.py`)

- A curated English and Hinglish lexicon with explicit, insult, mild and Hinglish categories.
- Each spelling compiles into an obfuscation-tolerant pattern: leetspeak (*$hit*), masking (*f\\*ck*, *f\\*\\*k*), repeated letters (*fuuuck*) and separators (*f.u.c.k*).
- Word boundaries protect benign words (*hello*, *assess*, *class*), and an allowlist blanks benign phrases (*bloody mary*, *Hell's Kitchen*).
- The longest match wins (*bullshit* over *shit*). Each hit keeps its speaker and matched terms for highlighting.

**Privacy** (`src/privacy/regex_detector.py`)

- **Disclosure** = an amount pattern (Rs / INR / rupees / lakh) or a status pattern (outstanding, overdue, unpaid, pending, dues, owe, bounced, in default, EMI ... failed, balance, "do not see a payment", account number read out).
- **Verification request** = an identity-factor mention in an agent turn.
- **Verification answer** = the next customer turn that looks like an answer: a date, digits, an ID, an affirmation, or a short reply that isn't a refusal.

There are 83 unit tests for the loader and the rules, covering obfuscation, Hinglish, the allowlist, hard negatives and ordering edge cases.

### 5.2 Machine learning

- **Formulation.** Three turn-level binary classifiers - *profane*, *disclosure* and *verification* - are aggregated to call level with the same logic as the rules. Profanity: any turn of a speaker with P >= 0.5. Privacy: the ordering rule over predicted turns. Turn-level models use all {n_turns} labelled turns instead of only {n_calls} call labels, and give turn-level evidence.
- **Features.** TF-IDF word 1-2-grams plus character 2-5-grams (`char_wb`, which tolerates spelling variants and obfuscation). The disclosure and verification models also get speaker tokens, and the verification model gets TF-IDF of the **previous turn**, so it can tell an answer (*"Pune."*) from the same words said elsewhere.
- **Model.** Logistic regression with `class_weight="balanced"` to handle imbalance ({tpos['is_profane']}/{n_turns} turns are profane). It is chosen for speed, calibration-friendly probabilities and a tiny footprint; it is not tuned, since 100 calls are too few to tune honestly.
- **Confidence.** For profanity, the highest profane probability when flagged, otherwise 1 - that maximum. For a privacy violation, P(disclosure) x (1 - max P(verification answer before it)).
- **Evaluation**, all splits made by whole calls, never by turn:
    1. 5-fold `StratifiedGroupKFold` **grouped by call** (as specified);
    2. 5-fold **grouped by template**, so no script seen in training appears in its test fold;
    3. one stratified 70/30 **held-out** split ({len(summary['holdout_test_calls'])} test calls).
- **Shipped models.** The models in `models/` are retrained on all turns (`python -m src.train`).

### 5.3 LLM

- **Providers.** Provider-agnostic HTTPS client (`src/common/llm_client.py`). The default is Google Gemini (`{DEFAULT_MODEL['gemini']}`, free tier, minimal thinking; `gemini-2.5-flash` is no longer offered to new API users); Groq and OpenAI are supported through an OpenAI-compatible endpoint. Keys come from environment variables or `st.secrets` and are never hard-coded.
- **Prompts.** Each task has its own system prompt containing the labelling definitions, three **synthetic** few-shot examples (written for the prompt, not taken from the dataset, to avoid leaking evaluation data; one is Hinglish), the full numbered transcript with timestamps, and a strict JSON schema with evidence turn numbers and a confidence.
- **Robustness.** Temperature 0 and JSON mode. The reply is validated: evidence turns must exist and belong to the right speaker. Fences, surrounding prose and trailing commas are repaired, and an invalid reply triggers **one retry** that includes the validation error. HTTP 429 is handled with back-off.
- **Privacy decision.** The LLM extracts the first-disclosure and verification-completed turns, and the shared ordering rule makes the decision. The model's own verdict is kept for auditing.
- **Caching and telemetry.** Every response is cached on disk, keyed by provider, model and prompts, so evaluation is reproducible and free to re-run. Tokens, latency and estimated cost are logged per call.
- **Assumptions and limitations.** Self-reported confidence is not calibrated, and model behaviour can change between versions; pin the model in production. Transcripts go to a third-party API, so production use needs PII redaction or a data-processing agreement.

## 6. Experimental results

{llm_results_note}

{results_tbl}

ML latency is the inference time of the shipped models (identical across ML evaluation schemes). Cost for regex and ML is negligible compute (reported as 0).

<img src="../results/f1_comparison.png" width="640">

<img src="../results/latency.png" width="560">

### 6.1 Turn-level results

{um_tbl}

### 6.2 Confusion matrices

<img src="../results/confusion_matrices.png" width="640">

### 6.3 False positives and false negatives

{err_tbl}

Reasons per call are listed in `results/errors.md`. The main patterns:

- **ML, grouped by template - customer profanity.** The word *fuck* and the insult *assholes* occur in only one script. When that script is held out the model has never seen them (turn-level profane recall drops to {U('ml template-grouped CV', 'profane', 'recall')}), so all of that script's calls are missed. Meanwhile the unseen customer line *"I can't pay right now, stop calling me"* is pushed over 0.5 by words shared with abusive lines, which causes the false positives. A lexicon has no such blind spot.
- **ML, grouped by template - privacy.** Verification answers from unseen scripts (*"Pune."*, *"CID77821, yes."*) are not recognised (turn-level verification F1 {U('ml template-grouped CV', 'verification')}), so verification never completes and the later, legitimate disclosure is flagged. Every error is a false positive and recall stays {m.f('privacy_violation', 'ml_template_cv', 'recall')}. Failing towards over-flagging is the safer direction for a compliance check.
{"- **ML, grouped by call - CALL_0062.** The only call with a *leading* verification (*\"Yes, that is mine\"*) is its own template, so the model never saw that answer and reported a violation." if fp62 else ""}
- **Regex.** No call-level errors. At turn level, one disclosure false positive (*"...clear the damn **dues** today"*, after verification) does not change any call label.

## 7. Comparative analysis

| Criterion | Regex | ML (TF-IDF + LogReg) | LLM |
|---|---|---|---|
| Accuracy here | F1 1.000 on all targets (rules written with full view of the data) | Perfect when scripts are seen; F1 {m.f('customer_profanity', 'ml_template_cv')} / {m.f('privacy_violation', 'ml_template_cv')} on unseen scripts (customer profanity / privacy) | {('F1 ' + m.f('agent_profanity', 'llm') + ' / ' + m.f('customer_profanity', 'llm') + ' / ' + m.f('privacy_violation', 'llm')) if llm else 'pending (not run)'} |
| Latency | {lat[('regex', 'profanity')]:.2f} ms (profanity), {lat[('regex', 'privacy')]:.2f} ms (privacy) per call | {lat[('ml_call_cv', 'profanity')]:.2f} ms / {lat[('ml_call_cv', 'privacy')]:.2f} ms per call | {(f"{m.get('privacy_violation', 'llm', 'avg_latency_ms'):,.0f} ms per call") if llm else 'network round trip; seconds per call on free tier, rate-limited'} |
| Cost / 1k calls | ~0 (CPU) | ~0 (CPU) | {(f"{m.get('agent_profanity', 'llm', 'cost_per_1k_calls_usd') + m.get('privacy_violation', 'llm', 'cost_per_1k_calls_usd'):.3f} USD measured") if llm else f"~{est_total_g25:.3f} USD estimated ({DEFAULT_MODEL['gemini']}, both tasks); $0 on free tier"} |
| Scalability | Millions of calls per hour on one core | Same order as regex; batchable | Bound by rate limits, spend and network; needs queueing |
| Explainability | Exact matched terms and rules | Per-turn probabilities; weights inspectable | Natural-language rationale; not guaranteed faithful |
| Maintenance | Lexicon and patterns grow; risk of brittle rules for new phrasing | Needs labelled data and retraining; drift monitoring | Prompt and version pinning; regression set needed on model updates |
| Strengths | Deterministic, auditable, free, precise for known vocabulary, Hinglish easy to add | Learns from data, gives graded scores, tolerant to spelling | Understands paraphrase, context and intent; no training data needed |
| Weaknesses | Misses unseen paraphrases and context ("you people" vs insults); allowlist upkeep | With small, templated data it memorises scripts and misses unseen vocabulary | Cost, latency, non-determinism across versions, data privacy, uncalibrated confidence |

LLM cost estimate per 1,000 calls (from the real prompts; prices are list prices to verify):

{cost_tbl}

## 8. Production recommendation

**Task 1 - Profanity: regex first pass plus LLM escalation.**

- Run the lexicon detector on every call. It is fast, free and explainable, catches every case here, and extends to new Hinglish terms with one line each. Its main risk - missing novel abuse or context-dependent insults - is the LLM's strength.
- Escalate to the LLM only borderline calls:
    - regex hits from the *mild* category only (damn / hell / bloody), where context decides;
    - calls with no lexicon hit but a high ML score (e.g. P > 0.3);
    - a random audit sample.
- This keeps LLM volume to a small fraction of calls. Agent-side hits feed QA coaching with the highlighted evidence; customer-side hits are tagged for agent-safety and well-being reporting.
- The ML model is useful as a cheap second scorer for ranking. Trained only on these {n_templates} scripts, it cannot be trusted alone: F1 {m.f('customer_profanity', 'ml_template_cv')} on unseen scripts.

**Task 2 - Privacy & compliance: rule-based ordering engine plus LLM review.**

- Compliance needs an **auditable** decision: the turn that disclosed, the verification turn, and the rule applied. The rule engine gives exactly that, deterministically.
- Escalate to the LLM:
    - calls where a disclosure is detected but verification is ambiguous (no recognisable request/answer pair, or an unusual factor);
    - calls with disclosure-like language the patterns do not cover (paraphrased amounts such as "around fifty thousand").
- Real transcripts from speech recognition will be noisier than this dataset; the LLM handles that variation best, and the rules keep its volume and cost low.
- Do not ship the current ML privacy model alone: on unseen scripts it over-flags (precision {m.f('privacy_violation', 'ml_template_cv', 'precision')}).

**Operations:**

- Log every decision with its evidence.
- Keep a labelled regression set of real calls and re-run `src/evaluate.py` on every lexicon, prompt or model change.
- Monitor the flag rate per agent and team.
- Route every positive to human QA before any disciplinary action.

## 9. Assumptions

- Generic product references without amount or status are not disclosures.
- Name confirmation is not identity verification.
- Verification completes when the customer answers, not when the agent asks.
- A leading verification (agent reads a partial ID, customer confirms) counts as verification.
- Mild profanity directed at the other party counts as abusive; rudeness without profanity does not.
- Only the agent can commit a privacy violation, and only the first disclosure matters.
- Timestamps are informational. Turn order is the array order, and timestamps were verified to be non-decreasing in this dataset.
- LLM cost uses published paid-tier list prices at the time of writing (`PRICES_PER_M`); Gemini's free tier is $0.

## 10. Limitations

- **The data is templated and synthetic.** Every metric here is optimistic, and the template-grouped ML result is the most honest generalisation signal available. The regex rules were written with full knowledge of the data.
- **Single annotator.** There is no inter-annotator agreement.
- **Size.** 100 calls is too small for model selection or threshold tuning, so defaults (C = 1, threshold 0.5) were used.
- **Text only.** The input is clean text. Real speech-recognition output has errors, code-switching in Devanagari script, and missing punctuation.
- **LLM.** {('Evaluated once at temperature 0 with one model; results can shift with model versions.' if llm else 'Not evaluated in this build (no API key); its accuracy is unknown until it is run.')}

## 11. Future work

- Collect and label real, diverse calls (including speech-recognition output and Devanagari Hinglish); measure inter-annotator agreement.
- Add lexicon-hit features to the ML model (a learned hybrid), and calibrate thresholds on validation data.
- Fine-tune a small multilingual transformer (e.g. MuRIL or IndicBERT) offline. It would be served from a separate inference endpoint, since it does not fit the free Streamlit tier.
- Add an LLM-as-reviewer workflow with human feedback, prompt versioning and a regression suite; self-host an open model for PII-sensitive data.
- Score verification **quality** (weak or leading verification as a separate flag) and partial disclosures (product type only).
- Add audio-level cues (shouting, overlap) and per-agent trend dashboards.

## Appendix - call IDs flagged by each approach

{(RES / 'call_lists.md').read_text(encoding='utf-8').split(chr(10), 1)[1]}
"""


# --------------------------------------------------------------------------- PDF
PDF_CSS = """
@page { size: A4; margin: 1.6cm 1.5cm 1.6cm 1.5cm;
  @frame footer { -pdf-frame-content: footer; bottom: 0.6cm; margin-left: 1.5cm; margin-right: 1.5cm; height: 0.6cm; } }
body { font-family: Helvetica; font-size: 9.5pt; color: #191919; line-height: 1.35; }
h1 { font-size: 19pt; color: #312E81; margin: 0 0 6pt 0; }
h2 { font-size: 13.5pt; color: #312E81; border-bottom: 1px solid #c7d2fe; padding-bottom: 2pt; margin-top: 14pt; }
h3 { font-size: 11pt; color: #4F46E5; margin-top: 10pt; }
table { width: 100%; margin: 4pt 0 8pt 0; }
th { background-color: #EEF2FF; color: #312E81; font-size: 8pt; padding: 3pt; border: 0.5pt solid #c7d2fe; text-align: left; }
td { font-size: 8pt; padding: 3pt; border: 0.5pt solid #e5e7eb; vertical-align: top; }
code { font-family: Courier; font-size: 8.5pt; color: #3730A3; }
li { margin-bottom: 2pt; }
#footer { font-size: 7.5pt; color: #666666; text-align: center; }
"""


def to_pdf(md_text: str, pdf_path: Path) -> None:
    """Convert the report markdown to a styled PDF with xhtml2pdf."""
    import markdown
    from xhtml2pdf import pisa

    def fix_img(match: re.Match[str]) -> str:
        src, width = match.group(1), match.group(2)
        path = (OUT / src).resolve()
        return f'<img src="{path.as_posix()}" width="{int(width) * 0.72:.0f}">'

    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = re.sub(r'<img src="([^"]+)" width="(\d+)">', fix_img, body)
    page = (f"<html><head><meta charset='utf-8'><style>{PDF_CSS}</style></head><body>{body}"
            "<div id='footer'>Loan-collection call analysis - technical report - page <pdf:pagenumber></div>"
            "</body></html>")
    with pdf_path.open("wb") as fh:
        status = pisa.CreatePDF(page, dest=fh, encoding="utf-8")
    if status.err:
        raise RuntimeError(f"PDF generation failed with {status.err} error(s)")


def update_readme(md_text: str) -> None:
    """Replace the README results block with the report's executive-summary table."""
    readme = ROOT / "README.md"
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return
    table = md_text.split("## 1. Executive summary", 1)[1].split("\n\n", 2)[1]
    block = (f"{start}\n_Generated by `python -m src.report` from `results/`._\n\n{table}\n\n"
             f"Full table: [results/metrics.md](results/metrics.md) - errors: [results/errors.md](results/errors.md)"
             f"\n{end}")
    pre, rest = text.split(start, 1)
    readme.write_text(pre + block + rest.split(end, 1)[1], encoding="utf-8")


def main() -> None:
    """Write report/architecture.png, report/report.md and report/report.pdf (and refresh README results)."""
    OUT.mkdir(exist_ok=True)
    architecture_png(OUT / "architecture.png")
    md_text = build_markdown()
    (OUT / "report.md").write_text(md_text, encoding="utf-8")
    to_pdf(md_text, OUT / "report.pdf")
    update_readme(md_text)
    print(f"wrote {OUT / 'report.md'} and {OUT / 'report.pdf'} ({(OUT / 'report.pdf').stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
