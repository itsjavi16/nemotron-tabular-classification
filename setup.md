# Setup Guide — Nemotron Classification Project

## Hardware Requirements

| Device | GPU | VRAM | RAM | Purpose |
|---|---|---|---|---|
| Local laptop | RTX 4060 Laptop | 8 GB | 32 GB | Nemotron Nano 4B experiments |
| FDS workstation | RTX 5000 Ada | 32 GB | 128 GB | Nemotron Nano 30B experiments |
| Desktop (fine-tuning) | RTX 5060 Ti | 16 GB | 32 GB | LoRA fine-tuning of Nano 4B (notebook 06) |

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

Only needed for `06_finetune_lora.ipynb`. It needs an NVIDIA GPU with **16 GB+ VRAM** (the model alone is about 8 GB in BF16), about **10 GB of free disk** for the model download, and a Hugging Face account.

There are two ways to set it up. **Start with Option A.** Option B is only worth it if training turns out too slow.

### Option A — Windows with Anaconda (simplest)

The model's Mamba layers run on a pure-PyTorch path here. It is slower than the Linux kernels, but it gives the same results.

**1. Update the NVIDIA driver.** Install the latest Game Ready or Studio driver from the NVIDIA app or nvidia.com, then restart. Check it in a terminal:

```
nvidia-smi
```

The top-right of the table should show `CUDA Version: 12.8` or higher.

**2. Create a separate environment** in **Anaconda Prompt**, so the experiment environment stays untouched:

```
conda create -n nemotron-ft python=3.11 -y
conda activate nemotron-ft
```

**3. Install PyTorch with CUDA.** Go to https://pytorch.org/get-started/locally/, choose *Stable · Windows · Pip · Python* and the **newest CUDA version listed** (RTX 50-series cards need CUDA 12.8 or newer), then run the command it shows. It looks like:

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Plain `pip install torch` on Windows installs a CPU-only build. Use the command from the website.

**4. Check that PyTorch sees the GPU:**

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

You want `True`, your GPU's name, and a list that includes `sm_120` (RTX 50-series) or your card's architecture.

**5. Install the rest**, from the repo folder:

```
cd /d "path\to\nemotron-tabular-classification"
pip install -r requirements.txt -r requirements-finetune.txt
python -m ipykernel install --user --name nemotron-ft --display-name "Nemotron Fine-tune"
```

**6. Hugging Face access.**
- Create a **Read** token at https://huggingface.co/settings/tokens.
- Create `.env` in the repo root (it is gitignored, never commit it):
  ```
  HF_TOKEN=hf_your_token_here
  ```
- While signed in, open https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 and accept the license if the page asks.

**7. Run the notebook.** Open `notebooks/06_finetune_lora.ipynb` in VS Code, pick the **Nemotron Fine-tune** kernel, and run the cells in order. Section 1 checks everything above and marks problems with ✗. The first run downloads about 8 GB into `C:\Users\<you>\.cache\huggingface`.

### Option B — WSL2 (Linux inside Windows, faster)

Linux can use the optional `mamba-ssm` / `causal-conv1d` CUDA kernels, which speed up the 21 Mamba layers.

1. In **PowerShell as administrator**: `wsl --install -d Ubuntu`, restart, and create a Linux user when Ubuntu opens. The Windows NVIDIA driver from Option A step 1 is all WSL2 needs. Do **not** install a Linux GPU driver inside Ubuntu.
2. In Ubuntu, check the GPU is visible: `nvidia-smi`
3. Install Miniconda, then clone the repo **inside Linux** (not under `/mnt/c`, which is slow and collides with OneDrive):
   ```bash
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && bash Miniconda3-latest-Linux-x86_64.sh
   # close and reopen the Ubuntu terminal, then:
   git clone https://github.com/itsjavi16/nemotron-tabular-classification.git ~/nemotron-tabular-classification
   cd ~/nemotron-tabular-classification
   cp -r "/mnt/c/path/to/your/windows/copy/data" .   # train/test split
   cp "/mnt/c/path/to/your/windows/copy/.env" .     # HF token
   ```
4. Create the environment. On Linux, plain `pip install torch` already includes CUDA:
   ```bash
   conda create -n nemotron-ft python=3.11 -y && conda activate nemotron-ft
   pip install torch
   pip install -r requirements.txt -r requirements-finetune.txt
   ```
5. Optional fast kernels. These compile against your CUDA setup and can take a while. If they fail, skip them: the notebook still works.
   ```bash
   pip install causal-conv1d mamba-ssm --no-build-isolation
   ```
6. Open the folder from VS Code with the **WSL** extension (`code .` inside Ubuntu), pick the `nemotron-ft` interpreter, and run the notebook.

### What the notebook produces

- `models/nano4b-lora-education/`: the LoRA adapter (gitignored)
- `results/finetune_loss.png`: training and validation loss
- `results/finetune_raw.csv`: per-row predictions on the 615 test rows
- An updated `results/summary_table.csv` and headline chart that include the fine-tuned model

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