# Podcast LTX Service (Lean Setup)

Minimal web UI for script-to-video generation using LTX + Gemma prompt enhancement.

This repo is intentionally lean:
- no model weights in git
- no generated videos in git
- everything heavy is pulled from Hugging Face at setup time

## 1) Clone + Run (single command after clone)

```bash
git clone <YOUR_REPO_URL> && cd podcast_ltx_service && bash bootstrap.sh
```

What `bootstrap.sh` does:
1. Creates local virtualenv (`.venv`)
2. Installs Python deps from `requirements.txt`
3. Clones upstream LTX code (`LTX-2`) if missing
4. Installs `ltx-core` and `ltx-pipelines` in editable mode
5. Downloads required model assets from Hugging Face
6. Starts server on `http://0.0.0.0:8998`

## 2) Hugging Face access

If model access is gated, login first:

```bash
huggingface-cli login
```

## 3) Run again later

```bash
source .venv/bin/activate
bash run_server.sh
```

## 4) Minimal Git strategy (only necessary files)

`.gitignore` excludes large/ephemeral data:
- `models/`
- `outputs/`
- `.cache/`
- `.venv/`
- local `LTX-2/` checkout

Recommended initial push:

```bash
git init
git add README.md .gitignore server.py run_server.sh bootstrap.sh download_assets.py requirements.txt
git commit -m "Lean reproducible podcast LTX service setup"
git branch -M main
git remote add origin <YOUR_REPO_URL>
git push -u origin main
```

## 5) Environment overrides (optional)

You can override default paths without editing code:

```bash
PODCAST_LTX_MODEL_ROOT=/data/models GEMMA_ROOT=/data/models/gemma-3-12b-it-qat-q4_0-unquantized bash run_server.sh
```

