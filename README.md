# Quanvolution Lab

Quanvolutional neural networks (Henderson et al., 2019) compared against classical controls under the same conditions,
with an interactive site where you can inspect a quantum filter, draw digits and train your own model.

**Live site: https://rajde13.github.io/quanvolution-lab/**

> Work in progress. The write-up and screenshots will land here.

## Development setup (Windows)

Everything runs on the CPU by design; PyTorch is installed from the CPU-only wheel index. The 4-qubit circuits
collapse into one 16×16 matrix multiply, so quantum features for all 60,000 MNIST images take about a second.

The project lives in a OneDrive folder, so the large Python environment and the data caches are kept outside it.
In each new terminal:

```powershell
. .\scripts\dev.ps1
uv sync
uv run pytest
```

VS Code's integrated terminal sets these variables automatically (`.vscode/settings.json`).

## The API

A small FastAPI service runs what needs Python: circuits in PennyLane (with noise and shots) and short training jobs
whose progress streams to the page. The site still works when it is offline.

```powershell
uv sync --extra api
uv run uvicorn quanvlab.api.app:app --port 7860   # http://localhost:7860/docs
docker build -t quanvlab-api .                    # the image used for hosting
```

| Endpoint | Does |
|---|---|
| `GET /health` | versions, limits, queue length |
| `POST /simulate` | one 2x2 patch through a circuit in PennyLane |
| `POST /jobs/train` | queue a training run (up to 5,000 images, 5 epochs, 120 s) |
| `GET /jobs/{id}/events` | live progress as Server-Sent Events |

Settings: `QUANVLAB_CORS_ORIGINS` (comma-separated sites allowed to call it) and `QUANVLAB_TRUSTED_PROXIES` (number of
proxies in front of it, used for the per-visitor rate limits).

## Running the experiments

```powershell
uv run python -m quanvlab.runner run tune e1 e2 e3 e4 e5 --quick   # whole pipeline on tiny grids, ~1.5 min
uv run python -m quanvlab.runner status                            # progress of the full grids (965 runs)
uv run python -m quanvlab.runner aggregate                         # summaries -> results/*.json
uv run python -m quanvlab.export samples                           # sample pictures -> web/public/samples
uv sync --extra export; uv run python -m quanvlab.export models    # demo classifiers -> web/public/models (ONNX)
```

The full grids run on Google Colab's GPU with `notebooks/colab_experiments.ipynb`, which saves every finished run to
Google Drive and resumes after a disconnect. Every run uses the same protocol: a fixed 6,000-image validation set for
early stopping and tuning, class-balanced training subsets per seed, the test set used only after training, 5 seeds, and
95% Student-t intervals (paired across seeds when comparing two front-ends). The 120 tuning runs use a separate seed.

Web app (needs Node 22.12+; with nvm-windows run `nvm use 24.11.1` first):

```powershell
cd web
npm install
npm run dev
```

Every push to `main` that passes the checks publishes the site to GitHub Pages (`.github/workflows/ci.yml`). The
repository needs Settings > Pages > Source set to "GitHub Actions" once.
