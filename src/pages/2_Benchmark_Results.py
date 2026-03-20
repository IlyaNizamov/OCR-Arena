import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
from pathlib import Path

import streamlit as st

from references import compare, get_reference, compute_accuracy

FORMULA_TASK = "Распознать формулы (LaTeX)"

BENCH_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks"

st.set_page_config(page_title="Результаты бенчмарка", page_icon="📊", layout="wide")
st.title("📊 Результаты бенчмарка")

# ── Load benchmark files ─────────────────────────────────────────────────────
if not BENCH_DIR.exists() or not list(BENCH_DIR.glob("benchmark_*.json")):
    st.info("Нет сохранённых бенчмарков. Запустите бенчмарк на странице «Benchmark».")
    st.stop()

bench_files = sorted(BENCH_DIR.glob("benchmark_*.json"), reverse=True)
file_labels = [f.stem for f in bench_files]

selected_labels = st.multiselect(
    "Выберите файлы бенчмарка для сравнения",
    file_labels,
    default=[file_labels[0]] if file_labels else [],
)

if not selected_labels:
    st.info("Выберите хотя бы один файл.")
    st.stop()

# Merge results from selected files and compute reference + error_rate
all_results = []
for label in selected_labels:
    fpath = BENCH_DIR / f"{label}.json"
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    for r in data["results"]:
        r["_source"] = label
        # Compute reference and error_rate from current etalons
        task = r.get("task", "")
        ref = get_reference(r.get("image_name", ""), task)
        r["reference"] = ref
        if task == FORMULA_TASK or ref is None or r.get("error") or not r.get("result"):
            r["error_rate"] = None
        else:
            acc = compute_accuracy(ref, r["result"], task)
            r["error_rate"] = round((1 - acc) * 100, 1) if acc is not None else None
    all_results.extend(data["results"])

# ── Build pivot ──────────────────────────────────────────────────────────────
models = list(dict.fromkeys(r["model"] for r in all_results))
images = list(dict.fromkeys(r["image_name"] for r in all_results))

# Index: (model, image_name) → result entry
result_map: dict[tuple[str, str], dict] = {}
for r in all_results:
    key = (r["model"], r["image_name"])
    result_map[key] = r

# ── Summary table ────────────────────────────────────────────────────────────
st.subheader("Сводная таблица")

header = "| Изображение | Задача | " + " | ".join(models) + " |"
sep = "|---|---| " + " | ".join("---" for _ in models) + " |"
rows = []

for fname in images:
    task = ""
    cells = []
    for model in models:
        entry = result_map.get((model, fname))
        if entry is None:
            cells.append("—")
            continue
        task = entry.get("task", "")
        if entry.get("error"):
            cells.append("❌ ошибка")
        elif entry["error_rate"] is None:
            dur = entry.get("duration_sec", "")
            cells.append(f"✅ {dur}с" if dur else "✅")
        else:
            er = entry["error_rate"]
            icon = "✅" if er == 0 else "⚠️" if er < 20 else "❌"
            cells.append(f"{icon} {er}%")
    rows.append(f"| {fname} | {task} | " + " | ".join(cells) + " |")

# Average row
avg_cells = []
for model in models:
    rates = [result_map[(model, fname)]["error_rate"]
             for fname in images
             if (model, fname) in result_map and result_map[(model, fname)]["error_rate"] is not None]
    if rates:
        avg = sum(rates) / len(rates)
        avg_cells.append(f"**{avg:.1f}%**")
    else:
        avg_cells.append("—")
rows.append(f"| **Среднее** | | " + " | ".join(avg_cells) + " |")

# Average duration row
dur_cells = []
for model in models:
    durs = [result_map[(model, fname)].get("duration_sec", 0)
            for fname in images
            if (model, fname) in result_map]
    if durs:
        avg_dur = sum(durs) / len(durs)
        dur_cells.append(f"**{avg_dur:.1f}с**")
    else:
        dur_cells.append("—")
rows.append(f"| **Ср. время** | | " + " | ".join(dur_cells) + " |")

st.markdown("\n".join([header, sep] + rows))

# ── Detailed comparison per image ────────────────────────────────────────────
st.subheader("Детальное сравнение")

for fname in images:
    entries = [(model, result_map.get((model, fname))) for model in models if (model, fname) in result_map]
    if not entries:
        continue

    task = entries[0][1].get("task", "")
    with st.expander(f"📄 {fname} — {task}", expanded=False):
        for model, entry in entries:
            st.divider()
            # Header row: model name + metrics
            metric_parts = [f"**{model}**"]
            if entry.get("error"):
                st.markdown(f"**{model}** — ❌ Ошибка: {entry['error']}")
                continue
            er = entry.get("error_rate")
            dur = entry.get("duration_sec", "")
            if er is not None:
                icon = "✅" if er == 0 else "⚠️" if er < 20 else "❌"
                metric_parts.append(f"{icon} Ошибок: {er}%")
            if dur:
                metric_parts.append(f"⏱ {dur}с")
            st.markdown(" · ".join(metric_parts))

            result_text = entry.get("result", "")
            with st.expander("📝 Markdown (рендер)"):
                st.markdown(result_text)
            with st.expander("📋 Исходный текст"):
                st.code(result_text, language="markdown")

            ref = entry.get("reference")
            if ref is not None and result_text:
                with st.expander("📊 Сравнение с эталоном"):
                    diff_html, _ = compare(ref, result_text, task)
                    st.html(diff_html)
