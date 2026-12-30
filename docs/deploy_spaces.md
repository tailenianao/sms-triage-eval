# Deploying the Interactive Demo to Hugging Face Spaces

This repository does **not** commit binary model pickles. `app.py` automatically downloads the official UCI dataset (~200 KB) and fits a Multinomial Naive Bayes model on first startup (~10 seconds), then caches the model locally.

## Option A — Upload via web UI (fastest, ~3 minutes)

1. Create a new Space at https://huggingface.co/new-space:
   - **Space name:** e.g. `sms-triage-demo`
   - **License:** `mit`
   - **SDK:** `Gradio`
2. In the Space repo web UI, create a minimal `README.md` with this exact YAML block at the very top:

   ```yaml
   ---
   title: Cost-Sensitive SMS Triage
   emoji: 📩
   colorFrom: blue
   colorTo: green
   sdk: gradio
   app_file: app.py
   pinned: false
   ---

   Interactive demo of cost-sensitive SMS triage and domain shift.
   ```

3. Upload these files from this GitHub repository (keep folder structure):
   - `app.py`
   - `requirements.txt`
   - `src/` (all 5 `.py` files under `src/triage/`, and create `src/triage/` paths when uploading)
   - `results/metrics.json` (optional — lets the fallback trainer use the CV-selected `kind` and `alpha`)
   - `data/probes_synthetic.json` (optional reference)

4. Wait for the Space build to finish (~2 minutes for dependency installation). On first app boot it downloads UCI and trains in ~10 seconds.

## Option B — Push from local git

Add the Space as a second remote and push a `space` branch containing `app.py`, `requirements.txt`, `src/`, and the Space YAML `README.md`:

```bash
git checkout -b space
git remote add space https://huggingface.co/spaces/<your-hf-username>/sms-triage-demo
git push space space:main
```
