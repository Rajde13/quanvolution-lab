# Quanvolution Lab

Quanvolutional neural networks (Henderson et al., 2019) compared against classical controls under the same conditions,
with an interactive site where you can inspect a quantum filter, draw digits and train your own model.

> Work in progress. Results, live demo link and screenshots will land here.

## Development setup (Windows)

The project lives in a OneDrive folder, so the large Python environment and the data caches are kept outside it.
In each new terminal:

```powershell
. .\scripts\dev.ps1
uv sync
uv run pytest
```

VS Code's integrated terminal sets these variables automatically (`.vscode/settings.json`).

Web app (needs Node 22.12+; with nvm-windows run `nvm use 24.11.1` first):

```powershell
cd web
npm install
npm run dev
```
