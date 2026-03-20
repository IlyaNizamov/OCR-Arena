import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from references import get_reference, compute_accuracy

FORMULA_TASK = "Распознать формулы (LaTeX)"
BENCH_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks"

st.set_page_config(page_title="Графики бенчмарка", page_icon="📈", layout="wide")
st.title("📈 Графики бенчмарка")

# ── Load benchmark files ─────────────────────────────────────────────────────
if not BENCH_DIR.exists() or not list(BENCH_DIR.glob("benchmark_*.json")):
    st.info("Нет сохранённых бенчмарков. Запустите бенчмарк на странице «Benchmark».")
    st.stop()

bench_files = sorted(BENCH_DIR.glob("benchmark_*.json"), reverse=True)
file_labels = [f.stem for f in bench_files]

selected_labels = st.multiselect(
    "Выберите файлы бенчмарка",
    file_labels,
    default=[file_labels[0]] if file_labels else [],
)

if not selected_labels:
    st.info("Выберите хотя бы один файл.")
    st.stop()

# Merge results and compute error_rate
all_results = []
for label in selected_labels:
    fpath = BENCH_DIR / f"{label}.json"
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    for r in data["results"]:
        task = r.get("task", "")
        ref = get_reference(r.get("image_name", ""), task)
        if task == FORMULA_TASK or ref is None or r.get("error") or not r.get("result"):
            r["error_rate"] = None
        else:
            acc = compute_accuracy(ref, r["result"], task)
            r["error_rate"] = round((1 - acc) * 100, 1) if acc is not None else None
    all_results.extend(data["results"])

models = list(dict.fromkeys(r["model"] for r in all_results))
tasks_in_data = list(dict.fromkeys(r["task"] for r in all_results))
tasks_with_scores = [t for t in tasks_in_data if t != FORMULA_TASK]

if not tasks_with_scores:
    st.info("Нет задач с эталонами для построения графиков.")
    st.stop()

# ── Task selector ────────────────────────────────────────────────────────────
selected_task = st.selectbox("Задача", ["Все задачи (среднее)"] + tasks_with_scores)

# ── Build chart data ─────────────────────────────────────────────────────────
chart_models = []
chart_accuracy = []
chart_duration = []

for model in models:
    if selected_task == "Все задачи (среднее)":
        rates = [r["error_rate"] for r in all_results
                 if r["model"] == model and r["error_rate"] is not None]
        durs = [r["duration_sec"] for r in all_results
                if r["model"] == model and r.get("duration_sec")]
    else:
        rates = [r["error_rate"] for r in all_results
                 if r["model"] == model and r["task"] == selected_task and r["error_rate"] is not None]
        durs = [r["duration_sec"] for r in all_results
                if r["model"] == model and r["task"] == selected_task and r.get("duration_sec")]

    if rates:
        chart_models.append(model)
        chart_accuracy.append(round(100 - sum(rates) / len(rates), 1))
        chart_duration.append(round(sum(durs) / len(durs), 1) if durs else 0)

if not chart_models:
    st.info("Нет данных для выбранной задачи.")
    st.stop()

df = pd.DataFrame({
    "Модель": chart_models,
    "Точность (%)": chart_accuracy,
    "Время (с)": chart_duration,
}).sort_values("Точность (%)", ascending=False)

# ── Charts ───────────────────────────────────────────────────────────────────
bars = alt.Chart(df).mark_bar().encode(
    x=alt.X("Точность (%):Q", scale=alt.Scale(domain=[0, 100])),
    y=alt.Y("Модель:N", sort="-x"),
    color=alt.Color(
        "Точность (%):Q",
        scale=alt.Scale(domain=[0, 60, 90, 100], range=["#da3633", "#d29922", "#238636", "#238636"]),
        legend=None,
    ),
).properties(title="Точность распознавания")

text = bars.mark_text(align="left", dx=3).encode(
    text=alt.Text("Точность (%):Q", format=".1f"),
)

st.altair_chart(bars + text, use_container_width=True)

bars_dur = alt.Chart(df).mark_bar().encode(
    x=alt.X("Время (с):Q"),
    y=alt.Y("Модель:N", sort=alt.EncodingSortField(field="Точность (%)", order="descending")),
    color=alt.value("#1f77b4"),
).properties(title="Среднее время обработки")

text_dur = bars_dur.mark_text(align="left", dx=3).encode(
    text=alt.Text("Время (с):Q", format=".1f"),
)

st.altair_chart(bars_dur + text_dur, use_container_width=True)
