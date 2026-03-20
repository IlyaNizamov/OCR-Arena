import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from app import (
    LOCAL_MODELS,
    OPENROUTER_MODELS,
    TASK_PROMPTS,
    run_qianfan,
    run_glm_ocr,
    run_qwen3vl,
    run_openrouter,
)
from references import REFERENCES, get_reference, compute_accuracy

FORMULA_TASK = "Распознать формулы (LaTeX)"

DEMO_DIR = Path(__file__).resolve().parent.parent.parent / "demo"
BENCH_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks"

# Derive image → task mapping from references
DEMO_IMAGE_TASKS: dict[str, str] = {}
for fname, task_name in REFERENCES:
    DEMO_IMAGE_TASKS[fname] = task_name
# Formula images have no reference — add manually
DEMO_IMAGE_TASKS.setdefault("006.jpg", FORMULA_TASK)


def run_model(model_name: str, model_info: dict, img: Image.Image,
              prompt: str, max_tokens: int, api_key: str) -> str:
    mtype = model_info["type"]
    if mtype == "qianfan":
        return run_qianfan(img, prompt, max_tokens, 12)
    elif mtype == "glm_ocr":
        return run_glm_ocr(img, prompt, max_tokens)
    elif mtype == "openrouter":
        return run_openrouter(img, prompt, max_tokens, api_key, model_info["path"])
    else:
        return run_qwen3vl(img, prompt, max_tokens)


st.set_page_config(page_title="Бенчмарк", page_icon="🏋", layout="wide")
st.title("🏋 Бенчмарк моделей")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("OpenRouter API")
    api_key = st.text_input(
        "API Key", type="password",
        value=os.getenv("OPENROUTER", ""),
        key="bench_api",
    )

    st.header("Модели")
    available = dict(LOCAL_MODELS)
    if api_key:
        available.update(OPENROUTER_MODELS)

    selected_models = []
    for name in available:
        if st.checkbox(name, key=f"bench_{name}"):
            selected_models.append(name)

    st.header("Настройки")
    max_tokens = st.slider("max_new_tokens", 256, 16384, 4096, step=256, key="bench_tokens")

# ── Demo images preview ──────────────────────────────────────────────────────
st.subheader("Демо-изображения")
demo_files = sorted(DEMO_IMAGE_TASKS.keys())

cols = st.columns(min(len(demo_files), 6))
for i, fname in enumerate(demo_files):
    img_path = DEMO_DIR / fname
    if img_path.exists():
        with cols[i % len(cols)]:
            st.image(str(img_path), caption=f"{fname}\n{DEMO_IMAGE_TASKS[fname]}",
                     use_container_width=True)

if not selected_models:
    st.info("Выберите модели в боковой панели.")
    st.stop()

total_runs = len(selected_models) * len(demo_files)
st.write(f"**Выбрано моделей:** {len(selected_models)} · "
         f"**Изображений:** {len(demo_files)} · "
         f"**Всего прогонов:** {total_runs}")

# ── Run benchmark ────────────────────────────────────────────────────────────
if st.button("🚀 Запустить бенчмарк", type="primary", use_container_width=True):
    BENCH_DIR.mkdir(exist_ok=True)
    results = []
    progress = st.progress(0, text="Запуск бенчмарка…")
    step = 0

    for model_name in selected_models:
        model_info = available[model_name]
        for fname in demo_files:
            task = DEMO_IMAGE_TASKS[fname]
            prompt = TASK_PROMPTS.get(task, "")
            if not prompt:
                continue

            img_path = DEMO_DIR / fname
            if not img_path.exists():
                continue

            img = Image.open(img_path)
            step += 1
            progress.progress(
                step / total_runs,
                text=f"{model_name} → {fname} ({step}/{total_runs})",
            )

            t0 = time.time()
            error_msg = None
            try:
                result_text = run_model(model_name, model_info, img, prompt, max_tokens, api_key)
            except Exception as e:
                result_text = ""
                error_msg = str(e)
            duration = time.time() - t0

            entry = {
                "model": model_name,
                "image_name": fname,
                "task": task,
                "prompt": prompt,
                "result": result_text,
                "duration_sec": round(duration, 2),
            }
            if error_msg:
                entry["error"] = error_msg

            results.append(entry)

    progress.progress(1.0, text="Готово!")

    # Save JSON
    bench_data = {
        "timestamp": datetime.now().isoformat(),
        "settings": {"max_tokens": max_tokens},
        "results": results,
    }
    filename = f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = BENCH_DIR / filename

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(bench_data, f, ensure_ascii=False, indent=2)

    st.success(f"Результаты сохранены: `{filepath}`")

    # ── Quick summary table ──────────────────────────────────────────────
    st.subheader("Сводка")

    # Compute error_rate from current references
    for r in results:
        ref = get_reference(r["image_name"], r["task"])
        if r["task"] == FORMULA_TASK or ref is None or r.get("error") or not r["result"]:
            r["_error_rate"] = None
        else:
            acc = compute_accuracy(ref, r["result"], r["task"])
            r["_error_rate"] = round((1 - acc) * 100, 1) if acc is not None else None

    models_in_run = list(dict.fromkeys(r["model"] for r in results))
    header = "| Изображение | Задача | " + " | ".join(models_in_run) + " |"
    sep = "|---|---| " + " | ".join("---" for _ in models_in_run) + " |"
    rows = []

    for fname in demo_files:
        task = DEMO_IMAGE_TASKS[fname]
        cells = []
        for model in models_in_run:
            entry = next((r for r in results if r["model"] == model and r["image_name"] == fname), None)
            if entry is None:
                cells.append("—")
            elif entry.get("error"):
                cells.append("❌ ошибка")
            elif entry["_error_rate"] is None:
                cells.append(f"✅ {entry['duration_sec']}с")
            else:
                er = entry["_error_rate"]
                icon = "✅" if er == 0 else "⚠️" if er < 20 else "❌"
                cells.append(f"{icon} {er}% ошибок")
        rows.append(f"| {fname} | {task} | " + " | ".join(cells) + " |")

    # Average row
    avg_cells = []
    for model in models_in_run:
        rates = [r["_error_rate"] for r in results if r["model"] == model and r["_error_rate"] is not None]
        if rates:
            avg = sum(rates) / len(rates)
            avg_cells.append(f"**{avg:.1f}%**")
        else:
            avg_cells.append("—")
    rows.append(f"| **Среднее** | | " + " | ".join(avg_cells) + " |")

    st.markdown("\n".join([header, sep] + rows))
