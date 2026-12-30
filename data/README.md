# Data Sources, Licensing, and Usage Rules

## 1. UCI SMS Spam Collection (primary corpus)

Raw message files are **not committed** to this repository. Fetch them with:

```bash
python scripts/download_data.py
```

This downloads the official ZIP from the UCI Machine Learning Repository and extracts
`SMSSpamCollection` into `data/raw/` (listed in `.gitignore`), then verifies row counts
and records the SHA-256 checksum in `data/raw/download_manifest.json`.

- **Source page:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **DOI:** https://doi.org/10.24432/C5CC84
- **Citation:** Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/
- **Size:** 5,574 messages (4,827 ham, 747 spam) before deduplication; 5,130 after removing 444 exact/near duplicates and 0 conflicting-label groups.

**Known provenance and privacy notes:**
- The corpus combines Grumbletext (UK spam), the NUS SMS Corpus (Singaporean student ham), Caroline Tagg's doctoral corpus, and the SMS Spam Corpus v0.1. Most messages predate smartphones.
- Some raw messages contain phone numbers or abbreviated codes. Raw data is kept out of git, and examples printed by our scripts pass through `mask_pii()` to mask long digit sequences.

## 2. Synthetic local-context probes (`probes_synthetic.json`)

- **96 newly authored messages** across three groups: `malaysian_context` (48), `owner_orders` (24), and `short_adversarial` (24), with 58 ham and 38 spam labels in total.
- **How they were created:** Authored with LLM assistance for this independent repository without inspecting model predictions. They are **not** real user-collected SMS.
- **Rule:** Evaluation only. Never use them for training, cross-validation, calibration, or threshold selection.
- **Limitation:** Synthetic probes reflect an LLM's priors about Malaysian messaging and may miss how real users write Manglish, abbreviate, or frame scams. Treat results as a qualitative robustness stress test.
- **License:** Released under CC BY 4.0 alongside the documentation.
