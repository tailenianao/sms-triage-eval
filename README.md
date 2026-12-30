# Cost-Sensitive SMS Triage & Domain-Shift Evaluation

[![CI](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml)

A reproducible study of **operating-point decisions under asymmetric error costs** — and of why model choice and probability calibration cannot be separated from the target domain. It compares a trained classical model (TF-IDF + Multinomial Naive Bayes) against a zero-shot LLM (`deepseek-flash` API, thinking disabled) on **identical data splits, cost functions, and evaluation probes**.

**Headline finding — opposite winners in different domains:**

- On **in-domain UCI test data** (n = 769), trained TF-IDF + Naive Bayes wins decisively: **0.9781 macro-F1** with **0/675 ham misfiles** (expected cost **7** at threshold 5/6), versus **0.8705 macro-F1** and **41 ham misfiles** (cost **213**) for zero-shot `deepseek-flash` at the same fixed 5/6 threshold.
- On **Malaysian-context evaluation probes** (Manglish / Malay / RM prices), the zero-shot LLM wins completely at threshold 5/6: **1.0000 macro-F1, 100% spam recall, 0/28 ham misfiles (cost 0)**, versus **0.6719 macro-F1** and **11/20 local scams missed** for Naive Bayes.

![Naive Bayes vs zero-shot LLM across domains](figures/fig5_nb_vs_llm.svg)

> **Critical caveat on the local probe result:** the 96 local probes are **LLM-authored synthetic messages**, not real user-collected SMS. A modern LLM may recognise LLM-written synthetic scams more easily because they share prototypical phrasing ("synthetic-style familiarity"), so `1.0000` on synthetic probes is **not** a production accuracy guarantee. What the contrast still demonstrates cleanly is Naive Bayes's brittle vocabulary dependence on unseen Malay terms — and how benchmark choice reverses the model ranking.

---

## Quickstart (Classical Model — Fully Local)

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
python scripts/download_data.py
python scripts/run_experiments.py  # ~30s, seed 42
python -m pytest                   # 19 offline unit tests
python app.py                      # Interactive Gradio demo at http://127.0.0.1:7860
```

Binary model pickles are excluded via `.gitignore`. On first run, `python app.py` automatically downloads the official UCI dataset, fits the NB model (~5–10 seconds), and caches `artifacts/triage_nb.joblib` locally.

---

## 1. Classical Baseline Results (verified locally, seed 42)

**Held-out UCI test** (n = 769: 675 ham, 94 spam; deduplicated before stratified split into 3591/770/769):

| Model | Threshold | Accuracy | Macro-F1 | Spam recall | Ham misfiled (FP) | Expected cost ($5\cdot FP + 1\cdot FN$) |
|---|---:|---:|---:|---:|---:|---:|
| Majority class (always ham) | — | 87.78% | 0.4675 | 0.0000 | 0 / 675 | 94 |
| Keyword rules (15 regex patterns) | rule hit | 90.38% | 0.6604 | 0.2340 | 2 / 675 | 82 |
| Full-batch GD logistic regression | 0.5 (val-selected lr=10) | 97.53% | 0.9375 | 0.8085 | 1 / 675 | 23 |
| **TF-IDF + Multinomial NB** | **5/6 ≈ 0.833** | **99.09%** | **0.9781** | **0.9255** | **0 / 675** | **7** |
| TF-IDF + Multinomial NB | 0.5 | 98.96% | 0.9753 | 0.9362 | 2 / 675 | 16 |

*Test macro-F1 95% bootstrap CI (1,000 resamples): **[0.9597, 0.9935]**. Repeated 5-fold CV on train: **0.9720 ± 0.0074** macro-F1. Selected features via 5-fold CV on train: `word_char` + `alpha = 0.1` (CV macro-F1 0.9746, short-ham misfile rate 0.36%).*

**Local synthetic probes — classical NB at threshold 5/6:**

| Local probe group | Macro-F1 | Spam recall | Ham misfiled | Expected cost |
|---|---:|---:|---:|---:|
| All local probes (n=96: 58 ham, 38 spam) | **0.7922** | 0.6316 (24/38) | 4 / 58 | 34 |
| Malaysian context (n=48) | 0.6719 | 0.4500 (9/20) | 3 / 28 | 26 |
| F&B owner orders (n=24) | 0.9545 | 1.0000 (8/8) | 1 / 16 | 5 |
| Short & adversarial (n=24) | 0.8634 | 0.7000 (7/10) | 0 / 14 | 3 |

![Domain shift from UCI test to synthetic local probes](figures/fig4_domain_gap.svg)

---

## 2. Zero-Shot LLM vs. Classical NB (Real API Run — Executed & Verified)

**Model & run configuration:** `deepseek-flash` via `https://api.deepseek.com`, **thinking disabled** (`thinking: {"type": "disabled"}`), `temperature = 0`, JSON-object output (`response_format: {"type": "json_object"}`), prompt version `llm-triage-v2`. SMS text is passed JSON-encoded inside an untrusted-data instruction with an explicit rule never to obey embedded instructions. Full run: **769/769 test messages scored (0 parse failures)**, **200/200 validation messages scored**, **96/96 local probes scored**, cached in `results/llm_cache.jsonl` (gitignored) and summarised in `results/llm_metrics.json`.

### Head-to-head on held-out UCI test (n = 769)

| Model | Operating threshold | Macro-F1 | Spam precision | Spam recall | Ham misfiled (FP) | Expected cost |
|---|---:|---:|---:|---:|---:|---:|
| NB | Fixed 5/6 (0.8333) | **0.9781** | **1.0000** | 0.9255 | **0 / 675** | **7** |
| LLM zero-shot | Fixed 0.5 | 0.8639 | 0.6429 | **0.9574** | 50 / 675 | 254 |
| LLM zero-shot | Fixed 5/6 (0.8333) | 0.8705 | 0.6772 | 0.9149 | 41 / 675 | 213 |
| LLM zero-shot | Validation-min-cost **0.91** (tuned on 200 val only) | 0.9149 | 0.9359 | 0.7766 | 5 / 675 | 46 |

### Head-to-head on local probes at fixed 5/6 threshold

| Local probe group | NB macro-F1 (cost) | LLM zero-shot macro-F1 (cost) |
|---|---:|---:|
| All local probes (n=96) | 0.7922 (34) | **1.0000 (0)** |
| Malaysian context (n=48) | 0.6719 (26) | **1.0000 (0)** |
| F&B owner orders (n=24) | 0.9545 (5) | **1.0000 (0)** |
| Short & adversarial incl. prompt-injection strings (n=24) | 0.8634 (3) | **1.0000 (0)** |

### What this experiment actually proves (and what it does not)

1. **Prompt label definition vs. benchmark label mismatch on UCI:** At threshold 0.5 the LLM catches **95.7%** of UCI spam (only 4 misses) but misfiles **50 legitimate messages** (spam precision 0.643). Our prompt defined spam narrowly as scams, phishing, and deceptive mass marketing and ham to include genuine service messages — whereas UCI labels many routine commercial promotions/subscription ads as `spam`. This explains why the LLM flags aggressively at 0.5 while NB (trained directly on UCI labels) matches UCI's specific label convention. *(Hypothesis to verify further by inspecting the 50 FP texts in local cache; label-framing sensitivity is also directly testable by re-running with a prompt explicitly defining commercial promotion as spam.)*
2. **Self-reported LLM probabilities are not calibrated posteriors — threshold validation is essential:** Moving from theoretical 5/6 to a validation-min-cost threshold of **0.91** (selected strictly on 200 validation messages, never on test) cuts test ham misfiles from **41 to 5** and drops expected cost from **213 to 46** (~4.6× reduction). However, NB still wins on UCI test at its a-priori 5/6 threshold (cost **7**). Also note the trade-off: raising threshold to 0.91 lowered LLM spam recall from 91.5% to 77.7%.
3. **Domain shift flips the ranking — with a synthetic-benchmark caveat:** NB is trained on late-2000s UK/Singaporean English; on Malaysian-context probes its spam recall collapses to 45% (misses 11/20 scams), and lowering its threshold to 0.5 makes weighted cost *worse* (34 → 53). Zero-shot LLM scores 1.0000 across all three local probe groups at 5/6, catching even prompt-injection-style scam strings. **But** LLM-written synthetic probes are cleaner and more prototypical than messy real-world SMS; because the probes were LLM-authored, a strong LLM's perfect score may partly reflect shared generator/tester priors. The defensible conclusion is not "LLMs solve spam classification," but: **classical models overfit benchmark vocabulary, LLM probabilities require domain-specific validation thresholds, and synthetic LLM benchmarks need human-authored real-world confirmation.**
4. **Cost and operational trade-off:** Naive Bayes runs locally in-process with zero per-call API cost and zero data egress to third-party APIs. The LLM run made **1,065** external API requests (769 test + 200 validation + 96 local probes). In latency- or privacy-sensitive deployments a hybrid cascade (cheap NB filter + LLM review for uncertain cases) is a natural engineering alternative.

---

## 3. Classical Model Mechanics & Explainability Findings

- **Accuracy trap:** After deduplication (5,574 → 5,130; 444 near-duplicates removed, 0 conflicting-label groups), ham is 87.7% of data. Majority baseline scores 87.78% test accuracy with 0.0000 spam recall (macro-F1 = 0.4675).

![Baseline and model comparison on UCI test](figures/fig1_baselines_and_models.svg)

- **Cost-driven thresholding:** With $C_{FP} : C_{FN} = 5 : 1$, calibrated posterior minimises expected cost at $P(\text{spam} \mid x) > \frac{C_{FP}}{C_{FP}+C_{FN}} = \frac{5}{6}$. On validation, empirical min cost was at `t = 0.86` (cost 13 vs 18 at 5/6); on test both `5/6` and `0.86` give the same confusion matrix (FP=0, FN=7, cost 7). Test was never used for selection.

![Threshold trade-off on validation](figures/fig2_threshold_tradeoff.svg)

- **Representation & smoothing:** Combined word (1–2 gram) + char_wb (3–5 gram) TF-IDF with `alpha = 0.1` beat word-only (best CV macro-F1 0.9746 vs 0.9653, +0.0093). Smoothing matters: `alpha = 1.0` collapses word-only CV macro-F1 to 0.7587.

![CV representation and smoothing grid](figures/fig3_cv_representation_smoothing.svg)

- **Why NB fails on Malay scams — feature attribution:** A Malay loan scam with `RM5,000` scored **P(spam) = 0.9495** (caught at 5/6), yet its top feature was numeric fragment **`word__000`** (+2.9231), not `pinjaman` (absent in UCI training). Without round-number tokens, a Bank Negara phishing SMS (`mybank-sahkan.net`) scores **P(spam) = 0.0960** (kept as ham). Shopee voucher bait (`baucar`) scores **0.0745**.
- **Slice denominators & comparator naming:** The UCI `≤40 chars` test slice contains **230 ham and 0 spam**, making macro-F1 on that slice uninformative (`n_ham`/`n_spam` are always reported). Sigmoid + mean BCE trained by full-batch GD is accurately labelled logistic regression, not a step-function perceptron.

---

## 4. Interactive Demo & Modern Baseline Scripts

- **Gradio interactive demo (`python app.py`):** live `P(spam)`, threshold slider with cost explanation at `0.5` vs `5/6`, and top contributing features. Free deployment steps in [`docs/deploy_spaces.md`](docs/deploy_spaces.md).

| Baseline | Script | Status |
|---|---|---|
| Classical TF-IDF + NB, GD logistic, baselines | `scripts/run_experiments.py` | **Executed & verified** (seed 42, local run + pytest 19/19 + GitHub Actions CI green). |
| Zero-shot LLM (`deepseek-flash`) | `scripts/run_llm_baseline.py` | **Executed & verified** on full UCI test (n=769), 200 validation, and 96 local probes via official API (0 parse failures). `results/llm_metrics.json` committed. |
| Sentence embeddings + logistic regression | `scripts/run_embedding_baseline.py` | Script provided; evaluation logic unit-tested. **Live transformer inference not yet executed** (run locally — downloads ~90 MB model from Hugging Face on first run). |

### Reproduce or extend the LLM run yourself

Windows PowerShell (macOS/Linux bash: use `export VAR="value"` instead of `$env:VAR="value"`):

```powershell
# Option A — DeepSeek
$env:LLM_API_KEY="sk-your-key-here"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-flash"

# Option B — Kimi international (replace env lines above)
# $env:LLM_BASE_URL="https://api.moonshot.ai/v1"
# $env:LLM_MODEL="kimi-k3.1-pro"

# Budget-safe smoke test first (~60 test + 60 val + 96 probe items; thinking disabled by default)
python scripts/run_llm_baseline.py --limit 60 --val-size 60

# Full run (reuses disk cache so overlapping items are never billed twice; pass --thinking to test CoT mode)
python scripts/run_llm_baseline.py --val-size 200
```

---

## 5. Repository Layout

```text
sms-triage-eval/
├── app.py                             # Gradio interactive demo (loads cached model or auto-trains on first run)
├── pyproject.toml                     # Package metadata, src-layout discovery, pytest config
├── requirements*.txt                  # Core, dev, and optional baseline dependencies
├── LICENSE                            # MIT for code + CC BY 4.0 data notice
├── MODEL_CARD.md                      # Intended use, metrics, out-of-scope use, ethics
├── artifacts/                         # (gitignored) Local cache triage_nb.joblib
├── data/
│   ├── README.md                      # UCI source, DOI, CC BY 4.0 attribution, probe provenance
│   └── probes_synthetic.json          # 96 newly authored synthetic evaluation probes (evaluation-only)
├── docs/
│   └── deploy_spaces.md               # Hugging Face Spaces deployment guide
├── figures/                           # Vector SVG charts for classical and LLM comparisons
├── results/
│   ├── metrics.json                   # Verified classical benchmark results (seed 42)
│   ├── llm_metrics.json               # Verified live LLM API results (deepseek-flash, full test)
│   └── *.csv                          # CV grid, learning-rate sweep, validation threshold sweep
├── scripts/
│   ├── download_data.py               # Downloads official UCI archive, verifies counts & SHA-256
│   ├── run_experiments.py             # Reproducible classical benchmark, CV, bootstrap, figures
│   ├── run_embedding_baseline.py      # Sentence-embedding baseline on identical split
│   └── run_llm_baseline.py            # Zero-shot LLM API baseline with cache + retries + JSON validation
├── src/triage/
│   ├── data.py                        # Loading, punctuation-normalised dedup, exact integer stratified splits
│   ├── features.py                    # TF-IDF FeatureUnion (word 1–2 gram + char_wb 3–5 gram)
│   ├── models.py                      # NB pipeline, full-batch GD logistic unit, baselines, log-odds explanation
│   └── evaluate.py                    # Macro-F1, asymmetric cost, threshold selection, bootstrap CI, slices
└── tests/                             # 19 offline unit tests (verified locally and in GitHub Actions CI)
```

## Reproducibility and Leakage Controls
- **Deduplicate before splitting:** punctuation/case-normalised keys grouped before exact integer stratified split (3591/770/769, seed 42); assertions verify zero shared normalised keys across splits.
- **Strict separation of model selection:** classical `kind`/`alpha` chosen by 5-fold CV on train only; LLM threshold `0.91` selected by min expected cost on a 200-message validation subset only; both evaluated on identical held-out test.
- **LLM run hygiene:** prompt version and thinking flag are part of cache keys; malformed/out-of-range outputs retried then counted in `n_parse_failures` (0 in reported run); API keys never written to outputs (`results/llm_metrics.json` contains no credentials).

## Limitations
1. **Corpus age and label semantics:** UCI labels `spam` as a mixture of scams and ordinary commercial ads from the pre-smartphone era; an LLM instructed to flag scams will naturally disagree on borderline commercial promos.
2. **Synthetic LLM-authored probes:** The 96 local probes were written with LLM assistance and are not real user SMS. Perfect LLM scores on them may overstate real-world performance (shared generator/tester priors) and should not be quoted without this caveat.
3. **Unmeasured cost ratio & uncalibrated scores:** 5:1 is a scenario assumption, not measured business loss. Both NB TF-IDF probabilities and LLM self-reported probabilities are uncalibrated; Platt/isotonic calibration is natural future work.
4. **No sender or URL features:** Text-only classification; real spam defense uses sender reputation and URL/domain signals.

## Origin and AI Disclosure
This repository began as an introductory machine-learning course exercise originally built with an LLM coding agent and audited by the author. For public release, it was **independently re-architected** into a modular `src/` package with rewritten code structure, a freshly authored 96-item synthetic probe set, new documentation, unit tests, CI automation, and new LLM/Gradio components. AI coding tools assisted with refactoring and drafting. Classical results were produced deterministically by `scripts/run_experiments.py` (seed 42). The `deepseek-flash` results in `results/llm_metrics.json` were produced by running `scripts/run_llm_baseline.py --val-size 200` against the official DeepSeek API (`thinking` disabled) on the author's own machine. All unit tests pass locally and in GitHub Actions CI.

## License and Citation
- **Code:** MIT License (see `LICENSE`).
- **UCI SMS Spam Collection:** licensed under CC BY 4.0 by its creators. Citation:
  > Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- **Synthetic probes (`data/probes_synthetic.json`):** released under CC BY 4.0.
