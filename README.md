# Cost-Sensitive SMS Triage & Domain-Shift Evaluation

[![CI](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml)

A reproducible text-classification study of **operating-point decisions under asymmetric error costs** — and of how badly a model's held-out benchmark score can overstate its usefulness on a different language/register domain.

Most spam-filter demos stop at a high accuracy number. This project asks four harder questions:

1. Why is **87.8% accuracy** trivial to fake on imbalanced SMS data?
2. How does a **5:1 error-cost ratio** translate into a decision threshold ($P(\text{spam})$ cut-off), and what does that cost on unseen data?
3. Does a model that scores **0.9781 macro-F1** on UCI spam survive Malaysian-context messages (Manglish / Malay / RM prices)? (Spoiler: **no** — it drops to **0.7922 macro-F1** on local synthetic probes.)
4. When a linear probabilistic model flags a Malay loan-scam message correctly, is it actually understanding Malay words? Feature log-odds decomposition on that example shows the strongest single cue is the numeric fragment **`000`**, not Malay words like `pinjaman`.

![Domain shift from UCI test to synthetic local probes](figures/fig4_domain_gap.svg)

---

## TL;DR Results (verified by running `scripts/run_experiments.py`, seed 42)

**Held-out UCI test** (n = 769: 675 ham, 94 spam; disjoint from training after punctuation-normalised deduplication):

| Model | Threshold | Accuracy | Macro-F1 | Spam recall | Ham misfiled (FP) | Expected cost ($5\cdot FP + 1\cdot FN$) |
|---|---:|---:|---:|---:|---:|---:|
| Majority class (always ham) | — | 87.78% | 0.4675 | 0.0000 | 0 / 675 | 94 |
| Keyword rules (15 regex patterns) | rule hit | 90.38% | 0.6604 | 0.2340 | 2 / 675 | 82 |
| Full-batch GD logistic regression | 0.5 (val-selected lr=10) | 97.53% | 0.9375 | 0.8085 | 1 / 675 | 23 |
| **TF-IDF + Multinomial NB (this model)** | **5/6 ≈ 0.833** | **99.09%** | **0.9781** | **0.9255** | **0 / 675** | **7** |
| TF-IDF + Multinomial NB | 0.5 | 98.96% | 0.9753 | 0.9362 | 2 / 675 | 16 |

*Test macro-F1 95% bootstrap CI (1,000 resamples): **[0.9597, 0.9935]**. Repeated 5-fold CV on train (5 repeats × 5 folds): **0.9720 ± 0.0074** macro-F1.*

**Unseen synthetic local probes** (n = 96: 58 ham, 38 spam; never used in training or selection; 0 text overlap with UCI):

| Local probe group | Threshold | Macro-F1 | Spam recall | Ham misfiled | Expected cost |
|---|---:|---:|---:|---:|---:|
| All local probes (n=96) | 5/6 | **0.7922** | 0.6316 (24/38) | 4 / 58 | 34 |
| All local probes (n=96) | 0.5 | 0.7653 | 0.6579 (25/38) | 8 / 58 | 53 |
| Malaysian context (n=48) | 5/6 | 0.6719 | 0.4500 (9/20) | 3 / 28 | 26 |
| F&B owner orders (n=24) | 5/6 | 0.9545 | 1.0000 (8/8) | 1 / 16 | 5 |
| Short & adversarial (n=24) | 5/6 | 0.8634 | 0.7000 (7/10) | 0 / 14 | 3 |
| Logistic (GD) on all local probes | 0.5 | 0.5501 | 0.1842 (7/38) | 0 / 58 | — |

> **Important provenance note on local probes:** these 96 messages are **synthetic LLM-authored stress-test items**, not real SMS collected from users. They measure behaviour on specific scenario patterns, not population-level accuracy on real Malaysian inboxes.

---

## Quickstart

Requires Python 3.10+.

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

# 2. Fetch UCI data from the official source and verify counts/SHA-256
python scripts/download_data.py

# 3. Run all experiments, tests, and generate figures + metrics.json + model artifact (~30s)
python scripts/run_experiments.py
python -m pytest

# 4. Launch the interactive Gradio demo at http://127.0.0.1:7860
python app.py
```

Binary model pickles are excluded via `.gitignore` rather than committed. On first run, `python app.py` automatically downloads the official UCI dataset (if missing), fits the NB model (~5–10 seconds total), and caches `artifacts/triage_nb.joblib` locally. Running `python scripts/run_experiments.py` first builds the CV-selected model (`word_char`, `alpha = 0.1`) and regenerates `results/metrics.json` and the `figures/*.svg` vector charts.

---

## Key Findings

### 1. Class imbalance makes raw accuracy meaningless
After removing 444 exact/near duplicates (5,574 → 5,130 messages; 0 conflicting-label groups), 87.7% of the corpus is ham. Predicting `ham` for everything scores **87.78% test accuracy** yet achieves **0.0 spam recall** and **0.4675 macro-F1** ($\text{cost} = 94$). A 15-pattern keyword baseline does only slightly better on macro-F1 (0.6604) because it misses 72 of 94 test spam messages. Macro-F1 and ham-misfile rate together give a far more honest view than accuracy.

![Baseline and model comparison on UCI test](figures/fig1_baselines_and_models.svg)

### 2. Cost model & threshold selection (validation only, never test)
Burying a legitimate customer message ($C_{FP}$) is declared **5 times** costlier than letting a spam message through ($C_{FN}$). If probabilities are calibrated, expected cost is minimised by predicting spam when

$$P(\text{spam} \mid x) > \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{5}{5 + 1} = \frac{5}{6} \approx 0.8333.$$

We fixed this threshold **a priori** from the cost model. On **validation**, empirical cost minimum occurred at `t = 0.86` (cost 13, versus 18 at `5/6`), and macro-F1 peaked at `t = 0.63` (val macro-F1 0.9726). On **test**, `5/6` produced FP=0, FN=7 (expected cost **7**), beating the default `0.5` (FP=2, FN=6, expected cost **16**). The validation-min-cost threshold `0.86` gave the **same test confusion matrix** as `5/6` here, but we do not rely on test outcomes to choose between them.

![Threshold trade-off on validation](figures/fig2_threshold_tradeoff.svg)

### 3. Representation and smoothing (5-fold CV on training split only)
We ran 15 `(kind, alpha)` configurations × 5 folds under a short-message ham misfile ceiling of 8% (ham messages ≤ 40 characters). The selected configuration was **`word_char` with `alpha = 0.1`** (mean CV macro-F1 **0.9746**, short-ham misfile rate **0.36%**).

- Best word-only CV macro-F1: **0.9653**
- Best character n-gram-only CV macro-F1: **0.9692**
- Best combined word+char CV macro-F1: **0.9746** (+0.0093 over word-only)

Character n-grams help modestly on UCI macro-F1 (+0.0093 at best settings), not as a dramatic rescue. Unsurprisingly for linear bag-of-n-grams probabilities, scores cluster near 0 and 1, so thresholds between ~0.3 and ~0.8 move very few UCI decisions.

![CV representation and smoothing grid](figures/fig3_cv_representation_smoothing.svg)

### 4. Domain shift — the central negative result (and what explainability reveals)
On UCI's own test split (mostly late-2000s UK spam and Singaporean English student SMS), macro-F1 is **0.9781**. On our unseen Malaysian-context synthetic probes it falls to **0.6719**, catching only **9 of 20** local spam messages at the 5/6 threshold. By contrast, English-heavy F&B owner orders transfer relatively well (macro-F1 **0.9545**, catching 8/8 owner-scenario spam).

Inspecting actual model scores shows *why*:
- A loan scam containing `RM5,000` scored **P(spam) = 0.9495** (caught at 5/6), but its single largest positive feature contribution came from the generic numeric token **`word__000`** (+2.9231), not from Malay vocabulary such as `pinjaman` (unseen in UCI training).
- A Bank Negara phishing SMS without a large round-number cue (`mybank-sahkan.net`) scored **P(spam) = 0.0960** and was kept as ham, with top evidence coming from `word__net` (+0.8347) rather than the banking threat.
- Other low-scoring local scams (`P(spam)` values from our run):
  - Shopee voucher bait (`baucar`, `Tahniah`): **0.0745** — missed.
  - Fake traffic fine (`Saman trafik Polis`, discount 50%): **0.1395** — missed.

Also note the threshold trade-off on local probes: lowering threshold from `5/6` to `0.5` only raises spam recall from 0.632 to 0.658, while **doubling ham false positives** from 4 to 8 and **increasing total weighted cost** from 34 to 53. Threshold tweaking alone cannot fix a vocabulary/domain mismatch — the right fix is a real labelled local training corpus plus a *separate* held-out local test set (never re-tune on your test probes).

On prompt-injection-style strings (e.g., `ADV-009`, a fake `[SYSTEM NOTICE] Safety override` message), the TF-IDF model treats text purely statistically (it scored `0.3761`, missed at 5/6 because it contains `ham`, `label` and official-sounding words). Our LLM baseline script includes explicit instruction-hierarchy defenses and JSON-encoded untrusted inputs to test this class of attack properly (see below).

### 5. Baseline failure modes and slice denominators
- **Slice size matters:** our fixed two-class macro-F1 counts both `ham` and `spam` equally. On the UCI `≤40 chars` test slice (`n = 230`), there are **230 ham and 0 spam** — so macro-F1 on that slice is vacuous because no positive examples exist to evaluate recall on. Always check `n_ham` and `n_spam` alongside slice metrics (both are stored in `results/metrics.json`).
- **Full-batch GD logistic regression:** we name this comparator precisely. Sigmoid activation + mean binary cross-entropy trained with full-batch gradient descent is *unregularised logistic regression*, not a step-function perceptron. Learning rates `0.01` and `0.1` under-fit within 250 epochs (test spam recall 0.0); `lr = 10` (selected by lowest validation cost) reaches test macro-F1 0.9375, still well below NB (0.9781), and on local probes at `0.5` catches only 7/38 spam messages (0 ham false positives, but 0/20 Malaysian-context spam caught at `0.5`).

---

## Interactive Demo (Gradio)

```bash
python app.py
```

Features:
- Live `P(spam)` breakdown and predicted label as you drag the **threshold slider**.
- Side-by-side comparison of the current threshold against `0.5` and `5/6`, with explicit cost consequences if the message were truly ham or truly spam.
- Top signed log-likelihood feature contributions explaining the prediction.

**Free public hosting on Hugging Face Spaces:** step-by-step instructions (web upload or git push, ~3 minutes) are in [`docs/deploy_spaces.md`](docs/deploy_spaces.md). First startup downloads UCI and fits the model in ~10 seconds; no binary model pickle is committed to git.

---

## Extending to Modern Baselines (Embedding & LLM Zero-Shot)

Both scripts reuse the **exact same deduplicated split (`seed=42`) and cost metrics** as the classical pipeline.

| Baseline | Script | Status in this release |
|---|---|---|
| Sentence embeddings + logistic regression | `scripts/run_embedding_baseline.py` | Code complete; evaluation logic unit-tested with synthetic vectors. **Live model inference not run here** (build environment timed out reaching Hugging Face). Run locally — first run downloads ~90 MB model. |
| Zero-shot LLM classifier (OpenAI-compatible API) | `scripts/run_llm_baseline.py` | Code complete; JSON parsing, retries, HTTP-error handling, prompt-escape resistance, thinking-mode control, and disk caching **unit-tested with mocked transports**. **Live API calls not run here** (requires your API key). |

### Run the embedding baseline locally
```bash
pip install -r requirements-extra.txt
python scripts/run_embedding_baseline.py --model sentence-transformers/all-MiniLM-L6-v2
```
Saves `results/embedding_metrics.json` and prints a direct comparison against `results/metrics.json` at the fixed `5/6` threshold.

### Run the zero-shot LLM baseline locally
Any OpenAI-compatible `/chat/completions` endpoint works. Thinking mode is **disabled by default** (`--thinking` enables it) so fast binary classification stays cheap, and sample API errors (401/402/404/400) are printed to the console.

**Windows PowerShell (verified current provider settings):**

Example A — DeepSeek (`platform.deepseek.com` → API Keys; model `deepseek-flash` per official docs):
```powershell
$env:LLM_API_KEY="sk-your-key-here"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-flash"
python scripts/run_llm_baseline.py --limit 60 --val-size 60
```

Example B — Kimi / Moonshot international (`platform.moonshot.ai` → API Keys; model `kimi-k3.1-pro` per official docs):
```powershell
$env:LLM_API_KEY="sk-your-key-here"
$env:LLM_BASE_URL="https://api.moonshot.ai/v1"
$env:LLM_MODEL="kimi-k3.1-pro"
python scripts/run_llm_baseline.py --limit 60 --val-size 60
```

**macOS / Linux bash equivalent:**
```bash
export LLM_API_KEY="sk-your-key-here"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-flash"
python scripts/run_llm_baseline.py --limit 60 --val-size 60
```

The smoke test above scores 60 test + 60 validation + 96 local-probe messages (~180–216 requests, results cached on disk). After checking quality, run the full held-out test (cached items are never re-billed):
```bash
python scripts/run_llm_baseline.py --val-size 200
```

Design details worth knowing for interviews:
- **Prompt-injection defense:** SMS text is passed via `json.dumps` inside an untrusted-data instruction with an explicit system rule never to obey commands inside the SMS body (tested against delimiter-breakout strings in `tests/test_llm_baseline.py`).
- **Resumable disk cache:** `results/llm_cache.jsonl` is keyed by `sha256(model + thinking_mode + prompt_version + text)`; re-running never re-calls already scored texts, and switching `--thinking` never reuses stale non-thinking answers.
- **Honest failure accounting:** malformed or out-of-range probabilities are retried with backoff, then recorded as `None` and reported in `n_parse_failures` — never silently dropped from denominators without reporting counts, with up to 3 sample error messages printed live.
- **LLM self-reported probabilities are uncalibrated:** compare fixed `0.5`, fixed `5/6`, and validation-tuned `min_cost` thresholds side by side rather than assuming `0.5` is optimal.

---

## Repository Layout

```text
sms-triage-eval/
├── app.py                             # Gradio interactive demo (loads cached model or auto-trains on first run)
├── pyproject.toml                     # Package metadata, src-layout discovery, pytest config
├── requirements*.txt                  # Core, dev, and optional baseline dependencies
├── LICENSE                            # MIT for code + CC BY 4.0 data notice
├── MODEL_CARD.md                      # Intended use, metrics, out-of-scope use, ethics
├── artifacts/
│   └── (gitignored)                   # Local cache triage_nb.joblib created by run_experiments.py or app.py
├── data/
│   ├── README.md                      # UCI source, DOI, CC BY 4.0 attribution, probe provenance
│   └── probes_synthetic.json          # 96 synthetic evaluation probes (evaluation-only)
├── docs/
│   └── deploy_spaces.md               # Hugging Face Spaces deployment guide
├── figures/                           # 4 vector SVG charts (matplotlib equivalents regenerated by run_experiments.py)
├── results/                           # metrics.json + summary CSV tables (machine-readable evidence)
├── scripts/
│   ├── download_data.py               # Downloads official UCI archive, verifies counts & SHA-256
│   ├── run_experiments.py             # Reproducible classical benchmark, CV, bootstrap, figures
│   ├── run_embedding_baseline.py      # Optional sentence-embedding baseline on identical split
│   └── run_llm_baseline.py            # Zero-shot LLM API baseline with cache + retries + JSON validation
├── src/triage/
│   ├── data.py                        # Loading, punctuation-normalised dedup, exact integer stratified splits
│   ├── features.py                    # TF-IDF FeatureUnion (word 1–2 gram + char_wb 3–5 gram)
│   ├── models.py                      # NB pipeline, full-batch GD logistic unit, baselines, log-odds explanation
│   └── evaluate.py                    # Macro-F1, asymmetric cost, threshold selection, bootstrap CI, slices
└── tests/                             # 19 offline unit tests (verified locally and in GitHub Actions CI)
```

## Reproducibility and Leakage Controls
- **Deduplicate before splitting:** punctuation/case-normalised keys are grouped before `train_test_split` (stratified 70/15/15 = 3591/770/769, seed 42). Assertions verify zero shared normalised keys across splits.
- **Strict separation of model selection:** `kind` and `alpha` are chosen by 5-fold CV on train only; threshold `5/6` is fixed by the cost model; test and local probes are never used for selection.
- **Deterministic seeds:** all CV shuffling, bootstrap resampling, and subsampling use fixed seeds (`42`).
- **Unit tests:** numerical finite-difference gradient check on `GDLogisticClassifier`, confusion/cost hand-checks, dedup conflict handling, prompt-escape and cache tests, offline Gradio logic tests. Tests run locally via `python -m pytest` and automatically on every push via GitHub Actions (`.github/workflows/ci.yml`).

## Limitations
1. **Corpus age and geography:** UCI SMS Spam Collection is predominantly pre-smartphone UK spam and Singaporean student ham; modern phishing, short URLs, and Southeast Asian code-switching are under-represented.
2. **Synthetic local probes:** our 96 local probes were authored with LLM assistance and not collected from real users. They are useful to expose vocabulary blind spots, not to estimate deployment prevalence.
3. **Assumed 5:1 cost ratio:** 5:1 is a transparent scenario assumption, not a measured business loss figure. Changing it changes the Bayes threshold linearly via $C_{FP}/(C_{FP}+C_{FN})$.
4. **NB probability calibration:** Multinomial NB with TF-IDF produces overconfident scores near 0 and 1. Calibration (Platt scaling or isotonic regression on validation) is a natural next step, especially for comparing `0.5` against LLM/embedding probabilities.
5. **No sender or URL features:** SMS text is the only feature; real deployments also exploit sender reputation, link domains, and historical interaction graphs.

## Origin and AI Disclosure
This repository began as an introductory machine-learning course exercise that was originally built with an LLM coding agent and audited by the author. For public release, the project was **independently re-architected** into a modular `src/` package with rewritten code structure, a freshly authored 96-item synthetic probe set, new documentation, unit tests, CI automation, and new interactive/modern-baseline components. AI coding tools assisted with refactoring and drafting. All classical results reported in this README, `MODEL_CARD.md`, `results/`, and `figures/` were produced by executing `scripts/run_experiments.py` deterministically in Python (seed 42), and the unit tests were run with `pytest`. The embedding and live LLM baseline scripts are provided for local execution and are explicitly labelled above as not executed here.

## License and Citation
- **Code:** MIT License (see `LICENSE`).
- **UCI SMS Spam Collection:** licensed under CC BY 4.0 by its creators. Citation:
  > Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- **Synthetic probes (`data/probes_synthetic.json`):** released under CC BY 4.0.
