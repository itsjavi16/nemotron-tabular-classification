# Nemotron Tabular Classification

**Can a small, locally run LLM classify tabular data as well as a trained XGBoost model, using nothing but a prompt?**

This project compares NVIDIA's **Nemotron Nano** models (4B and 30B-A3B), run locally with [Ollama](https://ollama.com), against Random Forest and XGBoost on a binary tabular task: predicting whether a person is college-educated from five demographic fields in [`nvidia/Nemotron-Personas-USA`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA).

Built during the six-week FDS-Emerge summer fellowship (2026) of the [M.S. in Foundations of Data Science](https://grad.ncsu.edu/programs/foundations-of-data-science) at NC State University.

**Interactive results:** https://itsjavi16.github.io/nemotron-tabular-classification/

![Accuracy with 95% confidence intervals](results/headline_accuracy.png)

## Key findings

1. **Nemotron Nano 30B matches a trained XGBoost with zero training.** Prompted zero-shot, it scored 73.5% vs. XGBoost's 70.9%. XGBoost was trained on 2,460 labelled rows. The 2.6-point gap is **not statistically significant** (paired McNemar test, p = 0.16), so the fair reading is that the two are *on par*.
2. **Few-shot examples help the small model and hurt the large one.** Five labelled examples lifted the 4B model from 64.4% to 70.4% (p = 0.02), bringing it level with XGBoost. The same examples dropped the 30B model to 62.4%, because its reasoning got much longer (≈1,060 tokens per answer vs. ≈190).
3. **Reasoning didn't buy accuracy here.** Suppressing the 30B model's step-by-step reasoning gave the same accuracy (73.5% vs. 73.0%, p = 0.77) and was about 15% faster.
4. **Occupation does most of the work.** It is the top feature for both RF and XGBoost (≈38% importance), and LLM accuracy tracks how clear-cut an occupation is. Ambiguous occupations such as *manager* (≈50/50 college rate) cap every model's accuracy.
5. **Fine-tuning closes most of the gap.** LoRA fine-tuning the 4B model on 1,000 labelled rows (13.5 minutes on a 16 GB RTX 5060 Ti) raised it from 64.4% to 71.2% (p = 0.003). That ties XGBoost and leaves it 2.3 points behind the 30B model, a gap that isn't statistically significant (p = 0.14). It also answers in about 0.2 s per row, since it outputs a single label with no reasoning.
6. **The cost is speed.** XGBoost predicts in microseconds. Nemotron takes 3–4 seconds per row on a consumer or workstation GPU (≈10 s with few-shot reasoning on).

## Results

All models are scored on the same 615-row held-out test set (279 college / 336 not college). An answer the LLM did not finish or that could not be parsed counts as **wrong**.

| Model | Accuracy (95% CI) | Macro F1 | Balanced acc. | Unparsed | Time / row |
|---|---|---|---|---|---|
| **Nano 30B zero-shot, reasoning off** | **73.5%** (69.9–76.8) | 0.733 | 0.733 | 0 | 3.6 s |
| Nano 30B zero-shot, reasoning on | 73.0% (69.4–76.4) | 0.729 | 0.731 | 0 | 4.2 s |
| Nano 4B fine-tuned (LoRA) | 71.2% (67.5–74.7) | 0.712 | 0.715 | 0 | 0.2 s* |
| XGBoost | 70.9% (67.2–74.4) | 0.707 | 0.707 | 0 | < 1 ms |
| Nano 4B few-shot | 70.4% (66.7–73.9) | 0.706 | 0.710 | 3 | 4.2 s |
| Nano 4B zero-shot | 64.4% (60.5–68.1) | 0.621 | 0.626 | 0 | 3.1 s |
| Random Forest | 64.4% (60.5–68.1) | 0.640 | 0.640 | 0 | < 1 ms |
| Nano 30B few-shot, reasoning on | 62.4% (58.6–66.2) | 0.652 | 0.633 | 52 | 10.7 s |

- **Source of truth:** `results/summary_table.csv` and `results/significance_vs_xgboost.csv`. Both are regenerated from the raw per-row predictions by `python -m src.make_results_table`. [`results/README.md`](results/README.md) explains every file in that folder.
- **Unparsed answers.** Of the 30B few-shot run's 52, 36 hit the 2,048-token output limit mid-reasoning and 16 were request errors or timeouts. Scored only on the rows that did parse, that run reaches 68.2%. Earlier tables in the notebooks used that "parsed-only" convention, which is why some numbers there differ slightly.
- **Balanced accuracy vs. AUC.** The LLMs output a hard label, not a probability, so their "AUC" is really balanced accuracy, and the table reports it under that name. With probabilities, RF and XGBoost reach an AUC of 0.680 and 0.745.
- **Hardware.** 4B ran on an RTX 4060 laptop (8 GB). 30B (MoE, 3B active parameters, Q4_K_M) ran on an RTX 5000 Ada workstation (32 GB). LoRA fine-tuning ran on an RTX 5060 Ti desktop (16 GB).
- \* **Fine-tuned speed.** The fine-tuned model runs in Hugging Face `transformers` rather than Ollama and outputs one label with no reasoning, so its time per row isn't directly comparable with the prompted runs.

## Interactive site and app

The [project site](https://itsjavi16.github.io/nemotron-tabular-classification/) (`docs/`, served by GitHub Pages) shows the results, lets you explore every model's predictions, and scores new people with the trained XGBoost model directly in the browser. Rebuild its data with `python -m src.build_site`.

For live Nemotron answers, `app/streamlit_app.py` is a Streamlit app with three tabs:

- **Overview:** the results chart with hover details, and the key findings.
- **Explore the predictions:** accuracy by age and by occupation for every model, and a browser of the people where two models disagree.
- **Try it:** describe a person and get XGBoost's prediction instantly. With [Ollama](https://ollama.com) running locally, it also asks Nemotron Nano 4B and 30B live and shows their reasoning.

Run it locally:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The live Nemotron answers need Ollama with `nemotron-3-nano:4b` and/or `nemotron-3-nano:30b-a3b-q4_K_M` pulled. Without Ollama (for example on Streamlit Community Cloud) everything else works and the live section explains how to enable it.

## Method

1. **Data.** We sampled 5,000 adults from Nemotron-Personas-USA (a synthetic, census-grounded dataset) and kept occupations with at least 20 rows. That leaves 3,075 rows, split 80/20 (stratified, seed 42) into 2,460 train and 615 test. Features: `age`, `sex`, `marital_status`, `occupation`, `state`. Label: `college` (associate's or higher) vs. `not_college`.
2. **Baselines.** Random Forest (100 trees) and XGBoost (100 trees, depth 6), with label-encoded features.
3. **Serialization.** Each row becomes one sentence, e.g. *"A 35-year-old male, divorced, working as a shipping receiving or inventory clerk. Located in OK."*
4. **Prompting.** Zero-shot; few-shot with 5 fixed labelled examples; and, for 30B, a prompt that suppresses reasoning. Temperature is 0.1.
5. **Evaluation.** Accuracy with Wilson 95% intervals, macro F1, and balanced accuracy, plus exact McNemar tests on the paired per-row predictions.
6. **Fine-tuning.** LoRA (rank 16) on the 4B model, with adapters on the attention, MLP and Mamba input projections, trained on 1,000 balanced rows from the training split for 3 epochs, with loss on the label only.
7. **Error analysis.** Agreement between models, accuracy by occupation and age, tree feature importances, and K-Means clusters.

## Repository layout

```
├── notebooks/
│   ├── 00_setup_verification.ipynb   # check environment, GPU, Ollama
│   ├── 01_baselines.ipynb            # data sampling/split, EDA, RF + XGBoost
│   ├── 02_prompt_engineering.ipynb   # serialization + prompt design
│   ├── 03_nano4b.ipynb               # Nano 4B zero/few-shot (laptop)
│   ├── 04_nano30b.ipynb              # Nano 30B zero/few-shot/no-reasoning (workstation)
│   ├── 05_error_analysis.ipynb       # agreement, attribution, manager experiment
│   └── 06_finetune_lora.ipynb        # LoRA fine-tuning of 4B
├── docs/                             # GitHub Pages site (index.html + generated data.js)
├── app/
│   ├── streamlit_app.py              # interactive results + live demo
│   ├── live.py                       # XGBoost scoring and Ollama client for the app
│   └── assets/                       # saved XGBoost model + per-person predictions
├── src/
│   ├── serialize.py                  # row -> sentence
│   ├── prompts.py                    # zero-shot / few-shot / no-reasoning prompts
│   ├── infer.py                      # Ollama client (4B and 30B settings)
│   ├── parse_response.py             # extract label + reasoning trace
│   ├── baselines.py                  # RF + XGBoost, identical to notebook 01
│   ├── evaluate.py                   # metrics, confidence intervals, McNemar
│   ├── make_results_table.py         # rebuild results table + headline chart
│   ├── export_app_assets.py          # rebuild app/assets from data/ and results/
│   └── build_site.py                 # rebuild docs/data.js for the site
├── results/                          # raw predictions, metrics, figures
├── data/                             # train/test split (gitignored, created by 01)
├── requirements.txt                  # everything for the notebooks and the app
├── requirements-finetune.txt         # extra deps for notebook 06 (install PyTorch first)
└── setup.md                          # full environment guide
```

## Reproducing

```bash
git clone https://github.com/itsjavi16/nemotron-tabular-classification.git
cd nemotron-tabular-classification
conda create -n nemotron python=3.11 -y && conda activate nemotron
pip install -r requirements.txt

# Rebuild the results table and chart from the saved predictions (no GPU needed)
python -m src.make_results_table
```

To rerun the experiments, install Ollama, pull the models (`ollama pull nemotron-3-nano:4b` and `ollama pull nemotron-3-nano:30b-a3b-q4_K_M`), start `ollama serve`, and run the notebooks in numeric order. See [`setup.md`](setup.md) for details.

## Limitations and next steps

- **Small test set.** At 615 rows, differences under about 4 points are within noise. A larger test set would separate the top models.
- **Few training rows for the baselines.** XGBoost saw only 2,460 rows of a roughly 1M-row dataset. Training it on far more data shows where the LLM's advantage in the scarce-data setting ends.
- **Few-shot token budget.** Raising `max_tokens` for 30B few-shot, or turning reasoning off for that run, would remove most unparsed answers.
- **Fine-tuning scale.** Fine-tuning used 1,000 rows and a single seed. More rows, the 30B model, or several seeds would show how far fine-tuning can go and how stable the gain is.
- **LLM feature ablation.** The ablation setup in notebook 05 builds the perturbed inputs but doesn't yet rerun the model on them. Running it would show directly which fields Nemotron relies on.
- **Synthetic data.** Nemotron-Personas-USA is synthetic, so results describe that distribution, not real people.

## Tech stack

Python · pandas · scikit-learn · XGBoost · Ollama · Streamlit · Plotly · GitHub Pages · Hugging Face Transformers · PEFT (LoRA) · TRL · NVIDIA Nemotron Nano (4B, 30B-A3B) · Jupyter

## Author

**Javi Brito** ([@itsjavi16](https://github.com/itsjavi16)), M.S. in Foundations of Data Science, NC State University. FDS-Emerge summer fellowship, 2026.

## License

MIT, see [LICENSE](LICENSE).
