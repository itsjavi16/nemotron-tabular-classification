# Setup Guide — Nemotron Classification Project

## Hardware Requirements

| Device | GPU | VRAM | RAM | Purpose |
|---|---|---|---|---|
| Local laptop | RTX 4060 Laptop | 8 GB | 32 GB | Nemotron Nano 4B experiments |
| FDS workstation | RTX 5000 Ada | 32 GB | 128 GB | Nemotron Nano 30B experiments |

---

## Step 1 — Clone the Repository

```bash
git clone https://github.com/itsjavi16/nemotron-tabular-classification.git
cd nemotron-tabular-classification
```

---

## Step 2 — Install Miniconda (if not already installed)

Download from: https://docs.anaconda.com/miniconda/

- Windows: run the `.exe` installer, check **Add to PATH**
- Restart your terminal after installing

---

## Step 3 — Create the Conda Environment

### Local laptop (Nano 4B experiments)

```bash
conda create -n nemotron-local python=3.11 -y
conda activate nemotron-local
pip install -r requirements.txt
python -m ipykernel install --user --name nemotron-local --display-name "Nemotron Local (4B)"
```

### FDS workstation (Nano 30B experiments)

```bash
conda create -n nemotron-fds python=3.11 -y
conda activate nemotron-fds
pip install -r requirements.txt
python -m ipykernel install --user --name nemotron-fds --display-name "Nemotron FDS (30B)"
```

---

## Step 4 — Install Ollama

Download from: https://ollama.com

### Pull the Nemotron models

**Local laptop (Nano 4B):**
```bash
ollama pull nemotron-3-nano:4b
```

**FDS workstation (Nano 30B):**
```bash
ollama pull nemotron-3-nano:30b-a3b-q4_K_M
```

Make sure Ollama is running before launching any notebooks:
```bash
ollama serve
```

---

## Step 5 — Download the Dataset

The dataset downloads automatically on first run of `01_baselines.ipynb`, which also writes the train/test split to `data/`.

```python
from datasets import load_dataset
ds = load_dataset("nvidia/Nemotron-Personas-USA")
```

> **Note:** First download is ~2.7 GB. Make sure you are on a good internet connection.

---

## Step 6 — Open VSCode and Select Kernel

1. Open the repo folder in VSCode
2. Open any `.ipynb` notebook
3. Click the kernel selector (top-right corner)
4. Choose **Nemotron Local (4B)** or **Nemotron FDS (30B)**

---

## Step 7 — (Optional) Fine-tuning setup

Only needed for `06_finetune_lora.ipynb` on the FDS workstation:

```bash
pip install -r requirements-finetune.txt
```

Create a file called `.env` in the repo root (it is gitignored, never commit it):

```
HF_TOKEN=hf_your_token_here
```

---

## Project Structure

See the layout in [`README.md`](README.md#repository-layout).

---

## Running Order

Run notebooks in numeric order:

1. `00_setup_verification.ipynb` — checks the environment, GPU and Ollama
2. `01_baselines.ipynb` — downloads the data, creates the split, trains RF and XGBoost
3. `02_prompt_engineering.ipynb` — builds and tests the prompt pipeline
4. `03_nano4b.ipynb` — Nano 4B experiments (laptop)
5. `04_nano30b.ipynb` — Nano 30B experiments (FDS workstation)
6. `05_error_analysis.ipynb` — error analysis
7. `06_finetune_lora.ipynb` — LoRA fine-tuning (optional, not yet run)

Then rebuild the final table and chart:

```bash
python -m src.make_results_table
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `conda: command not found` | Open Anaconda Prompt instead of regular terminal |
| `ollama: command not found` | Install Ollama from ollama.com and restart terminal |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in the correct conda env |
| Kernel not showing in VSCode | Run `python -m ipykernel install --user --name nemotron-local` |
| Dataset download fails | Check internet connection — needs ~2.7 GB download |
| Ollama connection refused | Run `ollama serve` in a separate terminal |
| CUDA out of memory | Reduce batch size or use a smaller quantization |