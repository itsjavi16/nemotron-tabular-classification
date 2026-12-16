"""Nemotron Nano vs. classical ML on tabular data: interactive results and live demo.

Run locally:   streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(ROOT))

import live  # noqa: E402

REPO_URL = "https://github.com/itsjavi16/nemotron-tabular-classification"

st.set_page_config(page_title="Nemotron Nano vs. XGBoost", page_icon="📊", layout="wide")

# ---------- colors (validated categorical slots + blue sequential ramp) ----------
C_PROMPTED, C_CLASSICAL, C_FINETUNED = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = [[0.0, "#cce3fd"], [0.33, "#9dc8f7"], [0.66, "#6aabf1"], [1.0, "#257de0"]]

CLASSICAL = {"Random Forest", "XGBoost"}
FINETUNED = {"Nano 4B fine-tuned (LoRA)"}
MODEL_ORDER = [
    "Nano 30B zero-shot (reasoning off)", "Nano 30B zero-shot (reasoning on)", "Nano 4B fine-tuned (LoRA)",
    "XGBoost", "Nano 4B few-shot", "Nano 4B zero-shot", "Random Forest", "Nano 30B few-shot (reasoning on)",
]
SHORT_2L = {
    "Nano 30B zero-shot (reasoning off)": "30B<br>no reasoning",
    "Nano 30B zero-shot (reasoning on)": "30B<br>reasoning",
    "Nano 30B few-shot (reasoning on)": "30B<br>few-shot",
    "Nano 4B fine-tuned (LoRA)": "4B<br>fine-tuned",
    "Nano 4B few-shot": "4B<br>few-shot",
    "Nano 4B zero-shot": "4B<br>zero-shot",
    "XGBoost": "XGBoost",
    "Random Forest": "Random<br>Forest",
}
SHORT = {
    "Nano 30B zero-shot (reasoning off)": "30B no-reason",
    "Nano 30B zero-shot (reasoning on)": "30B reason",
    "Nano 30B few-shot (reasoning on)": "30B few-shot",
    "Nano 4B fine-tuned (LoRA)": "4B fine-tuned",
    "Nano 4B few-shot": "4B few-shot",
    "Nano 4B zero-shot": "4B zero-shot",
    "XGBoost": "XGBoost",
    "Random Forest": "Random Forest",
}
PLOT_CONFIG = {"displayModeBar": False}


def group_of(model: str) -> str:
    if model in CLASSICAL:
        return "Classical ML (trained on 2,460 rows)"
    if model in FINETUNED:
        return "Nemotron 4B, LoRA fine-tuned (1,000 rows)"
    return "Nemotron Nano, prompted only"


GROUP_COLOR = {
    "Nemotron Nano, prompted only": C_PROMPTED,
    "Nemotron 4B, LoRA fine-tuned (1,000 rows)": C_FINETUNED,
    "Classical ML (trained on 2,460 rows)": C_CLASSICAL,
}


def pretty(value: str) -> str:
    return str(value).replace("_", " ")


def base_layout(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    return fig


# ---------- data ----------
@st.cache_data
def load_data():
    summary = pd.read_csv(ROOT / "results" / "summary_table.csv")
    sig = pd.read_csv(ROOT / "results" / "significance_vs_xgboost.csv")
    preds = pd.read_csv(APP_DIR / "assets" / "test_predictions.csv")
    return summary, sig, preds


@st.cache_resource
def load_model():
    return live.load_xgb()


summary, sig, preds = load_data()
models = [m for m in MODEL_ORDER if m in preds.columns]

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "Can a small LLM classify tabular data as well as a trained XGBoost model, using only a prompt?\n\n"
        "This app compares **NVIDIA Nemotron Nano** (4B and 30B, run locally with Ollama) with Random Forest "
        "and XGBoost on predicting whether a person is college-educated from 5 demographic fields "
        "in the synthetic [Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA) dataset."
    )
    st.markdown(f"[Code and full write-up on GitHub]({REPO_URL})")
    st.caption("Javi Brito, M.S. in Foundations of Data Science, NC State University. FDS-Emerge summer fellowship, 2026.")

st.title("Nemotron Nano vs. classical ML on tabular data")
st.caption("615 held-out test people · every model scored on the same rows · unparsed LLM answers count as wrong")

tab_overview, tab_explore, tab_try = st.tabs(["Overview", "Explore the predictions", "Try it"])

# =====================================================================
# Overview
# =====================================================================
with tab_overview:
    acc = summary.set_index("model")["accuracy"]
    p = sig.set_index("model")["mcnemar_p"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best Nemotron: 30B, prompt only", f"{acc['Nano 30B zero-shot (reasoning off)']:.1%}",
              f"{acc['Nano 30B zero-shot (reasoning off)'] - acc['XGBoost']:+.1%} vs XGBoost "
              f"(p = {p['Nano 30B zero-shot (reasoning off)']:.2f}, not significant)", delta_color="off", delta_arrow="off")
    c2.metric("XGBoost, trained on 2,460 rows", f"{acc['XGBoost']:.1%}", "the classical baseline", delta_color="off", delta_arrow="off")
    if "Nano 4B fine-tuned (LoRA)" in acc:
        c3.metric("Nano 4B, LoRA fine-tuned", f"{acc['Nano 4B fine-tuned (LoRA)']:.1%}",
                  f"{acc['Nano 4B fine-tuned (LoRA)'] - acc['Nano 4B zero-shot']:+.1%} vs 4B zero-shot", delta_color="off", delta_arrow="off")

    t = summary.set_index("model").loc[[m for m in reversed(MODEL_ORDER) if m in set(summary["model"])]].reset_index()
    fig = go.Figure()
    for i, row in t.iterrows():
        fig.add_trace(go.Scatter(x=[row["acc_ci_low"], row["acc_ci_high"]], y=[row["model"]] * 2, mode="lines",
                                 line=dict(color="#9c9c9c", width=3), hoverinfo="skip", showlegend=False))
    shown = set()
    for _, row in t.iterrows():
        g = group_of(row["model"])
        ms = "—" if pd.isna(row["ms_per_row"]) else f"{row['ms_per_row'] / 1000:.1f} s"
        fig.add_trace(go.Scatter(
            x=[row["accuracy"]], y=[row["model"]], mode="markers", name=g, legendgroup=g,
            showlegend=g not in shown, marker=dict(size=14, color=GROUP_COLOR[g], line=dict(color="white", width=2)),
            hovertemplate=(f"<b>{row['model']}</b><br>Accuracy {row['accuracy']:.1%} "
                           f"(95% CI {row['acc_ci_low']:.1%}–{row['acc_ci_high']:.1%})<br>"
                           f"Macro F1 {row['macro_f1']:.3f} · unparsed {int(row['unparsed'])}<br>"
                           f"Time per row: {ms}<extra></extra>"),
        ))
        shown.add(g)
    fig.add_trace(go.Scatter(x=t["acc_ci_high"] + 0.004, y=t["model"], mode="text", showlegend=False,
                             text=[f"{v:.1%}" for v in t["accuracy"]], textposition="middle right",
                             textfont=dict(color=INK, size=13), hoverinfo="skip"))
    fig.add_vline(x=0.5, line=dict(color="#cccccc", dash="dot", width=1))
    fig.update_xaxes(range=[0.48, 0.82], tickformat=".0%", gridcolor=GRID, zeroline=False,
                     title=dict(text="Test accuracy · bars = 95% confidence interval", font=dict(color=INK_2, size=12)))
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=13))
    st.plotly_chart(base_layout(fig, 430), width="stretch", config=PLOT_CONFIG)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### What we found")
        st.markdown(
            "1. **Nemotron 30B matches a trained XGBoost with no training.** 73.5% vs 70.9%: "
            "the gap is not statistically significant, so the two are on par.\n"
            "2. **Few-shot examples help the small model and hurt the large one.** Five examples lift 4B from "
            "64.4% to 70.4%, but drop 30B to 62.4% (longer reasoning, more answers cut off).\n"
            "3. **Reasoning didn't buy accuracy.** 30B with reasoning off is as accurate and about 15% faster.\n"
            "4. **Fine-tuning closes most of the gap.** LoRA on 1,000 rows (13.5 min on an RTX 5060 Ti) takes "
            "4B from 64.4% to 71.2%, statistically tied with the 30B.\n"
            "5. **Occupation does most of the work**, and ambiguous jobs like *manager* cap every model."
        )
    with right:
        st.markdown("#### The catch: speed")
        st.markdown(
            "XGBoost answers in **under a millisecond**. Prompted Nemotron takes **3–4 seconds per person** "
            "on a GPU (about 10 s with few-shot reasoning). The fine-tuned 4B answers in about **0.2 s**, because it "
            "outputs one word with no reasoning."
        )
    with st.expander("Full results table"):
        show = summary.copy()
        show["95% CI"] = show.apply(lambda r: f"{r['acc_ci_low']:.1%} – {r['acc_ci_high']:.1%}", axis=1)
        show["Time / row"] = show["ms_per_row"].apply(lambda v: "< 1 ms" if pd.isna(v) else f"{v / 1000:.1f} s")
        show = show.merge(sig[["model", "mcnemar_p"]], on="model", how="left")
        show["p vs XGBoost"] = show["mcnemar_p"].apply(lambda v: "—" if pd.isna(v) else ("< 0.001" if v < 0.001 else f"{v:.3f}"))
        show = show.sort_values("accuracy", ascending=False)
        st.dataframe(
            show[["model", "accuracy", "95% CI", "macro_f1", "balanced_accuracy", "unparsed", "Time / row", "p vs XGBoost"]],
            hide_index=True, width="stretch",
            column_config={
                "model": "Model",
                "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.3f"),
                "balanced_accuracy": st.column_config.NumberColumn("Balanced acc.", format="%.3f"),
                "unparsed": "Unparsed",
            },
        )

# =====================================================================
# Explore
# =====================================================================
with tab_explore:
    st.markdown("Where does each model get it right or wrong? Cells show accuracy; hover for counts.")
    chosen = st.multiselect("Models", models, default=models, format_func=lambda m: m, key="explore_models")
    if not chosen:
        st.info("Pick at least one model.")
    else:
        cols = [m for m in models if m in chosen]
        correct = pd.DataFrame({m: preds[m] == preds["true_label"] for m in cols})

        def heatmap(groups: pd.Series, order: list, labels: list, height: int):
            z, hover = [], []
            for g in order:
                mask = groups == g
                n = int(mask.sum())
                row_acc = correct[mask].mean()
                z.append([row_acc[m] for m in cols])
                hover.append([f"{SHORT[m]}: {int(correct[mask][m].sum())}/{n} right" for m in cols])
            fig = go.Figure(go.Heatmap(
                z=z, x=[SHORT_2L[m] for m in cols], y=labels, zmin=0.3, zmax=1.0, colorscale=BLUE_RAMP,
                text=[[f"{v:.0%}" for v in r] for r in z], texttemplate="%{text}", textfont=dict(color=INK, size=12),
                customdata=hover, hovertemplate="%{y}<br>%{customdata}<extra></extra>", xgap=2, ygap=2,
                colorbar=dict(title="Accuracy", tickformat=".0%", thickness=12),
            ))
            fig.update_xaxes(side="top", tickangle=0, tickfont=dict(color=INK, size=12))
            fig.update_yaxes(tickfont=dict(color=INK, size=12))
            fig.update_yaxes(autorange="reversed")
            return base_layout(fig, height)

        st.markdown("#### Accuracy by age")
        bins = [17, 29, 44, 59, 74, 200]
        names = ["18–29", "30–44", "45–59", "60–74", "75+"]
        age_group = pd.cut(preds["age"], bins=bins, labels=names).astype(str)
        age_labels = [f"{a} (n={int((age_group == a).sum())}, {preds.loc[age_group == a, 'true_label'].eq('college').mean():.0%} college)"
                      for a in names]
        st.plotly_chart(heatmap(age_group, names, age_labels, 300), width="stretch", config=PLOT_CONFIG)

        st.markdown("#### Accuracy by occupation")
        occ_counts = preds["occupation"].value_counts()
        min_n = st.slider("Only occupations with at least this many test people", 5, int(occ_counts.max()), 12, key="min_n")
        occ_stats = preds.groupby("occupation").agg(n=("true_label", "size"),
                                                    college=("true_label", lambda s: (s == "college").mean()))
        occ_stats = occ_stats[occ_stats["n"] >= min_n].sort_values("college", ascending=False)
        occ_labels = [f"{pretty(o)} (n={int(r.n)}, {r.college:.0%} college)" for o, r in occ_stats.iterrows()]
        st.caption("Sorted from most to least college-educated. Jobs near 50% college are the hardest for every model.")
        st.plotly_chart(heatmap(preds["occupation"], list(occ_stats.index), occ_labels, 120 + 30 * len(occ_stats)),
                        width="stretch", config=PLOT_CONFIG)

    st.markdown("#### Where two models disagree")
    a_col, b_col, f_col = st.columns([2, 2, 3])
    model_a = a_col.selectbox("Model A", models, index=models.index("Nano 30B zero-shot (reasoning off)"), key="dis_a")
    model_b = b_col.selectbox("Model B", models, index=models.index("XGBoost"), key="dis_b")
    which = f_col.radio("Show people where…", ["A right, B wrong", "B right, A wrong", "both wrong"],
                        horizontal=True, key="dis_filter")
    a_ok = preds[model_a] == preds["true_label"]
    b_ok = preds[model_b] == preds["true_label"]
    mask = {"A right, B wrong": a_ok & ~b_ok, "B right, A wrong": ~a_ok & b_ok, "both wrong": ~a_ok & ~b_ok}[which]
    st.caption(f"{int(mask.sum())} of {len(preds)} people")
    view = preds[mask].copy()
    view["Person"] = view.apply(lambda r: live.describe(r.to_dict()), axis=1)
    for c in ["true_label", model_a, model_b]:
        view[c] = view[c].map(pretty)
    view = view.rename(columns={"true_label": "Truth", model_a: f"A: {SHORT[model_a]}", model_b: f"B: {SHORT[model_b]}"})
    st.dataframe(view[["Person", "Truth", f"A: {SHORT[model_a]}", f"B: {SHORT[model_b]}"]].reset_index(drop=True),
                 hide_index=True, width="stretch", height=320)

# =====================================================================
# Try it
# =====================================================================
with tab_try:
    model, encoders = load_model()
    age_min, age_max = encoders["_age_range"]

    if "try_age" not in st.session_state:
        # Default: test person #54, a clear case every model got right
        r = preds.loc[preds["row_id"] == 54].iloc[0]
        st.session_state.update(try_age=int(r["age"]), try_sex=r["sex"], try_marital=r["marital_status"],
                                try_occupation=r["occupation"], try_state=r["state"], try_row=54)

    def pick_random_person():
        r = preds.sample(1).iloc[0]
        st.session_state.update(try_age=int(r["age"]), try_sex=r["sex"], try_marital=r["marital_status"],
                                try_occupation=r["occupation"], try_state=r["state"], try_row=int(r["row_id"]))

    def clear_row():
        st.session_state["try_row"] = None

    st.markdown("Describe a person, or load a random one from the test set to compare with the saved predictions.")
    st.button("🎲 Random person from the test set", on_click=pick_random_person)
    f1, f2, f3, f4, f5 = st.columns([1.2, 1, 1.3, 2.6, 0.9])
    f1.slider("Age", age_min, age_max, key="try_age", on_change=clear_row)
    f2.selectbox("Sex", encoders["sex"], key="try_sex", on_change=clear_row)
    f3.selectbox("Marital status", encoders["marital_status"], format_func=pretty, key="try_marital", on_change=clear_row)
    f4.selectbox("Occupation", encoders["occupation"], format_func=pretty, key="try_occupation", on_change=clear_row)
    f5.selectbox("State", encoders["state"], key="try_state", on_change=clear_row)

    person = {"age": st.session_state.try_age, "sex": st.session_state.try_sex,
              "marital_status": st.session_state.try_marital, "occupation": st.session_state.try_occupation,
              "state": st.session_state.try_state}
    st.markdown(f"> *{live.describe(person)}*")

    left, right = st.columns(2)
    with left:
        st.markdown("#### XGBoost")
        prob = live.xgb_predict(model, encoders, person)
        label = "college" if prob >= 0.5 else "not_college"
        st.metric("Prediction", pretty(label), f"{prob:.0%} probability of college", delta_color="off", delta_arrow="off")
        st.progress(prob)
        st.caption("Trained on 2,460 people · answers in under a millisecond")

        row_id = st.session_state.get("try_row")
        if row_id is not None:
            r = preds.loc[preds["row_id"] == row_id].iloc[0]
            st.markdown(f"#### In the experiment · truth: **{pretty(r['true_label'])}**")
            saved = pd.DataFrame({
                "Model": models,
                "Predicted": [pretty(r[m]) for m in models],
                "Correct": ["✓" if r[m] == r["true_label"] else "✗" for m in models],
            })
            st.dataframe(saved, hide_index=True, width="stretch")

    with right:
        st.markdown("#### Nemotron (live)")
        status = live.ollama_status()
        available = {name: cfg for name, cfg in live.LIVE_CONFIGS.items() if cfg["model"] in status["models"]}
        if not status["running"]:
            st.info(
                "Live Nemotron answers need a local GPU with [Ollama](https://ollama.com), so they're off in the "
                "hosted version. To try it, clone the repo, pull the models and run "
                "`streamlit run app/streamlit_app.py` on your machine. The saved predictions for test-set people "
                "are on the left."
            )
        elif not available:
            st.warning("Ollama is running, but no Nemotron model is pulled. Run: "
                       "`ollama pull nemotron-3-nano:4b` (and optionally `nemotron-3-nano:30b-a3b-q4_K_M`).")
        else:
            acc_by_model = summary.set_index("model")["accuracy"]
            choice = st.multiselect(
                "Setups to run", list(available), default=[n for n in ["Nano 4B few-shot", "Nano 30B zero-shot (reasoning off)"] if n in available],
                format_func=lambda n: f"{SHORT[n]} · {acc_by_model.get(n, float('nan')):.1%} in the experiment",
                key="live_models",
            )
            if any("30B" in n for n in choice):
                st.caption("The 30B model needs more VRAM than a 16 GB card has, so it runs partly on the CPU and can take a minute.")
            if st.button("Ask Nemotron", type="primary", disabled=not choice):
                for name in choice:
                    with st.status(f"{name}: thinking…", expanded=False) as box:
                        result = live.ask_nemotron(person, available[name])
                        if "error" in result:
                            box.update(label=f"{name}: request failed", state="error")
                            st.write(result["error"])
                            continue
                        tokens = f" · {result['tokens']} tokens" if result.get("tokens") else ""
                        box.update(label=f"{name}: **{pretty(result['label'])}** · {result['seconds']:.1f} s{tokens}",
                                   state="complete")
                        if result["reasoning"]:
                            st.markdown("**Reasoning**")
                            st.text(result["reasoning"])
                        st.markdown("**Answer**")
                        st.text(result["answer"] or "(empty)")
                st.caption("Click a result to see the model's reasoning.")

st.divider()
st.caption(f"Built with Streamlit · data: NVIDIA Nemotron-Personas-USA (synthetic) · [source code]({REPO_URL})")
