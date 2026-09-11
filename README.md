# Nemotron Tabular Classification

Comparing NVIDIA's Nemotron Nano LLMs (4B vs. 30B) against traditional ML baselines (Random Forest, XGBoost) for tabular data classification.

## Overview

This project explores whether prompting a local LLM on *serialized* tabular data can match or beat classic ML classifiers and whether scaling from a 4B to a 30B parameter model meaningfully closes that gap. Experiments run on the [`nvidia/Nemotron-Personas-USA`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA) dataset, with all LLM inference performed locally via [Ollama](https://ollama.com).

## Approach

1. **Baselines**: Train Random Forest and XGBoost classifiers directly on the tabular features to establish a traditional-ML performance floor.
2. **Serialization & Prompting**: Convert each tabular row into a natural-language description and build structured prompts so an LLM can classify it.
3. **LLM Inference**
   - **Nemotron Nano 4B**: run locally on a laptop (RTX 4060, 8 GB VRAM)
   - **Nemotron Nano 30B**: run on a workstation (RTX 5000 Ada, 32 GB VRAM)
4. **Parsing & Evaluation**: Extract structured labels from free-text LLM responses and compute accuracy, F1, and other metrics for an apples-to-apples comparison against the baselines.
5. **Analysis**: Error analysis and fine-tuning to understand where and why the LLMs under- or over-perform relative to traditional ML.

## Project Structure

```
nemotron-tabular-classification/
├── data/
│   └── personas_sample_500.csv     # 500-row LLM test sample (gitignored)
├── models/                         # Model files (gitignored)
├── notebooks/
│   ├── week1_baselines.ipynb       # RF and XGBoost baselines
│   ├── week2_prompts.ipynb         # Prompt engineering pipeline
│   ├── week3_nano4b_results.ipynb  # Nano 4B experiments + K-Means
│   ├── week4_nano30b_results.ipynb # Nano 30B experiments (FDS workstation)
│   └── week5_analysis.ipynb        # Error analysis + fine-tuning
├── src/
│   ├── serialize.py                # Row → natural language
│   ├── prompts.py                  # Prompt builders
│   ├── parse_response.py           # Extract label from LLM response
│   ├── infer_local.py              # Ollama inference (local/4B)
│   ├── infer_fds.py                # Ollama inference (workstation/30B)
│   └── evaluate.py                 # Metrics computation
├── results/
│   └── metrics.csv                 # All experiment results
├── requirements.txt
├── setup.md                        # Full setup guide
└── README.md
```

## Setup

Full environment, Conda, and Ollama setup instructions are in [`setup.md`](setup.md). Quick version:

```bash
git clone https://github.com/itsjavi16/nemotron-tabular-classification.git
cd nemotron-tabular-classification
conda create -n nemotron-local python=3.11 -y
conda activate nemotron-local
pip install -r requirements.txt

# Pull the models via Ollama
ollama pull nemotron-3-nano:4b
ollama pull nemotron-3-nano:30b-a3b-q4_K_M
ollama serve
```

## Running the Experiments

Run notebooks in order:

1. `week1_baselines.ipynb`: RF and XGBoost baselines
2. `week2_prompts.ipynb`: Prompt pipeline
3. `week3_nano4b_results.ipynb`: Nano 4B experiments
4. `week4_nano30b_results.ipynb`: Nano 30B experiments
5. `week5_analysis.ipynb`: Error analysis and fine-tuning

## Results

See [`results/metrics.csv`](results/metrics.csv) for full experiment metrics comparing RF, XGBoost, Nemotron 4B, and Nemotron 30B on the classification task.

## Tech Stack

Python · scikit-learn · XGBoost · Ollama · Nemotron Nano (4B / 30B) · Jupyter

## License

MIT
