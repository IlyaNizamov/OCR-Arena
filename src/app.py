import io
import os
import base64
import torch
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, AutoModelForImageTextToText, AutoProcessor
from PIL import Image
from references import get_reference, compare

# ── Model registry ───────────────────────────────────────────────────────────

LOCAL_MODELS = {
    "Qianfan-OCR (4B) — локальная": {
        "path": "baidu/Qianfan-OCR",
        "type": "qianfan",
        "description": "OCR-специализированная модель, 192 языка, ~12-20 ГБ VRAM",
    },
    "Qwen3-VL (4B) — локальная": {
        "path": "Qwen/Qwen3-VL-4B-Instruct",
        "type": "qwen3vl",
        "description": "Мощная VLM общего назначения, ~12-14 ГБ VRAM",
    },
"GLM-OCR (0.9B) — локальная": {
        "path": "zai-org/GLM-OCR",
        "type": "glm_ocr",
        "description": "Лёгкая OCR-модель 0.9B (CogViT + GLM-0.5B), ~2-4 ГБ VRAM",
    },
}

OPENROUTER_MODELS = {
    "Qwen3-VL (8B) — OpenRouter": {
        "path": "qwen/qwen3-vl-8b-instruct",
        "type": "openrouter",
        "description": "Qwen3-VL 8B через OpenRouter API",
    },
    "Qwen3-VL (30B) — OpenRouter": {
        "path": "qwen/qwen3-vl-30b-a3b-instruct",
        "type": "openrouter",
        "description": "Qwen3-VL 30B (MoE, 3B active) через OpenRouter API",
    },
    "Qwen3-VL (235B) — OpenRouter": {
        "path": "qwen/qwen3-vl-235b-a22b-instruct",
        "type": "openrouter",
        "description": "Qwen3-VL 235B (MoE, 22B active) через OpenRouter API",
    },
    "GPT-5.4 — OpenRouter": {
        "path": "openai/gpt-5.4",
        "type": "openrouter",
        "description": "OpenAI GPT-5.4 через OpenRouter API",
    },
    "Qwen3.5 (35B-A3B) — OpenRouter": {
        "path": "qwen/qwen3.5-35b-a3b",
        "type": "openrouter",
        "description": "Qwen3.5 35B (MoE, 3B active) через OpenRouter API",
    },
    "Qwen3.5 (122B-A10B) — OpenRouter": {
        "path": "qwen/qwen3.5-122b-a10b",
        "type": "openrouter",
        "description": "Qwen3.5 122B (MoE, 10B active) через OpenRouter API",
    },
    "Qwen3.5 Flash — OpenRouter": {
        "path": "qwen/qwen3.5-flash-02-23",
        "type": "openrouter",
        "description": "Qwen3.5 Flash через OpenRouter API",
    },
    "Qwen3.5 (397B-A17B) — OpenRouter": {
        "path": "qwen/qwen3.5-397b-a17b",
        "type": "openrouter",
        "description": "Qwen3.5 397B (MoE, 17B active) через OpenRouter API",
    },
    "Qwen3-VL (8B) Thinking — OpenRouter": {
        "path": "qwen/qwen3-vl-8b-thinking",
        "type": "openrouter",
        "description": "Qwen3-VL 8B Thinking через OpenRouter API",
    },
    "Kimi K2.5 — OpenRouter": {
        "path": "moonshotai/kimi-k2.5",
        "type": "openrouter",
        "description": "Moonshot Kimi K2.5 через OpenRouter API",
    },
    "GLM-4.6V — OpenRouter": {
        "path": "z-ai/glm-4.6v",
        "type": "openrouter",
        "description": "Zhipu GLM-4.6V через OpenRouter API",
    },
    "Gemini 3.1 Pro — OpenRouter": {
        "path": "google/gemini-3.1-pro-preview",
        "type": "openrouter",
        "description": "Google Gemini 3.1 Pro Preview через OpenRouter API",
    },
    "Mistral Small — OpenRouter": {
        "path": "mistralai/mistral-small-2603",
        "type": "openrouter",
        "description": "Mistral Small 2603 через OpenRouter API",
    },
}

MODELS = {**LOCAL_MODELS}

# ── Qianfan-OCR image preprocessing ─────────────────────────────────────────

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size: int) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image: Image.Image, input_size: int = 448, max_num: int = 12) -> torch.Tensor:
    image = image.convert("RGB")
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    return torch.stack(pixel_values)


# ── Model loading with VRAM management ───────────────────────────────────────
# Only one local model is kept in VRAM at a time.
# Switching to a different model unloads the previous one first.

import gc

_loaded: dict = {}  # {"type": str, "model": ..., "tokenizer_or_processor": ...}


def _unload_current():
    """Unload the currently loaded local model from VRAM."""
    if not _loaded:
        return
    del _loaded["model"]
    del _loaded["tokenizer_or_processor"]
    _loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_model(model_type: str):
    """Load model if not already loaded; unload previous model if different."""
    if _loaded.get("type") == model_type:
        return _loaded["model"], _loaded["tokenizer_or_processor"]

    _unload_current()

    if model_type == "qianfan":
        path = LOCAL_MODELS["Qianfan-OCR (4B) — локальная"]["path"]
        model = AutoModel.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        ).eval()
        tok_or_proc = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    elif model_type == "glm_ocr":
        path = LOCAL_MODELS["GLM-OCR (0.9B) — локальная"]["path"]
        model = AutoModelForImageTextToText.from_pretrained(
            path,
            torch_dtype="auto",
            device_map="auto",
        ).eval()
        tok_or_proc = AutoProcessor.from_pretrained(path)

    elif model_type == "qwen3vl":
        path = LOCAL_MODELS["Qwen3-VL (4B) — локальная"]["path"]
        model = AutoModelForImageTextToText.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        tok_or_proc = AutoProcessor.from_pretrained(path)

    else:
        raise ValueError(f"Unknown local model type: {model_type}")

    _loaded["type"] = model_type
    _loaded["model"] = model
    _loaded["tokenizer_or_processor"] = tok_or_proc
    return model, tok_or_proc


# ── Inference functions ──────────────────────────────────────────────────────


def run_qianfan(img: Image.Image, prompt: str, max_tokens: int, max_tiles: int) -> str:
    model, tokenizer = _ensure_model("qianfan")
    pixel_values = load_image(img, max_num=max_tiles).to(torch.bfloat16).to(model.device)
    with torch.no_grad():
        return model.chat(
            tokenizer,
            pixel_values=pixel_values,
            question=prompt,
            generation_config={"max_new_tokens": max_tokens},
        )


def run_glm_ocr(img: Image.Image, prompt: str, max_tokens: int) -> str:
    model, processor = _ensure_model("glm_ocr")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img.convert("RGB")},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_tokens)
    return processor.decode(
        generated_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )


def run_qwen3vl(img: Image.Image, prompt: str, max_tokens: int) -> str:
    model, processor = _ensure_model("qwen3vl")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img.convert("RGB")},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def run_openrouter(img: Image.Image, prompt: str, max_tokens: int, api_key: str, model_path: str) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode()

    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model_path,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"].get("message", str(data["error"])))
    return data["choices"][0]["message"]["content"]


# ── Prompt templates ─────────────────────────────────────────────────────────

TASK_PROMPTS = {
    "Документ → Markdown": "Parse this document to Markdown.",
    "Документ → Markdown (thinking)": "Parse this document to Markdown.<think>",
    "Распознать таблицу": "Parse the table in this image to Markdown.",
    "Распознать формулы (LaTeX)": (
        "На изображении математические формулы (возможно рукописные). "
        "Распознай каждую формулу и запиши в формате LaTeX.\n"
        "Верни результат в виде нумерованного списка, каждая формула обёрнута в $$:\n"
        "1. $$U_1 = N_1 \\times N_2 + \\frac{N_2(N_2+1)}{2} - \\sum R_2$$\n"
        "2. $$...$$\n\n"
        "Сохраняй все индексы, дроби, суммы, скобки и операторы точно как на изображении.\n"
        "Формулы должны идти строго в том же порядке и расположении, что и на скане — "
        "не переноси и не разделяй их произвольно.\n"
        "Если несколько выражений записаны на одной строке (через разделитель |, ;, запятую или просто рядом), "
        "они должны остаться в одном пункте списка как единая строка — НЕ разбивай их на отдельные пункты."
    ),
    "Описать диаграмму/график": "Describe the chart or diagram in this image in detail.",
    "Извлечь ключевые поля (JSON)": "Extract all key fields from this document as JSON.",
    "Паспорт РФ": (
        "Это скан паспорта гражданина Российской Федерации. "
        "Извлеки все данные и верни строго в формате JSON:\n"
        "{\n"
        '  "фамилия": "",\n'
        '  "имя": "",\n'
        '  "отчество": "",\n'
        '  "пол": "",\n'
        '  "дата_рождения": "ДД.ММ.ГГГГ",\n'
        '  "место_рождения": "",\n'
        '  "серия_номер": "ХХХХ ХХХХХХ",\n'
        '  "дата_выдачи": "ДД.ММ.ГГГГ",\n'
        '  "кем_выдан": "",\n'
        '  "код_подразделения": "ХХХ-ХХХ"\n'
        "}\n"
        "Если поле не читается — укажи null."
    ),
    "Водительское удостоверение": (
        "Это скан водительского удостоверения. "
        "Извлеки все данные и верни строго в формате JSON:\n"
        "{\n"
        '  "фамилия": "",\n'
        '  "имя": "",\n'
        '  "отчество": "",\n'
        '  "дата_рождения": "ДД.ММ.ГГГГ",\n'
        '  "место_рождения": "",\n'
        '  "дата_выдачи": "ДД.ММ.ГГГГ",\n'
        '  "дата_окончания": "ДД.ММ.ГГГГ",\n'
        '  "номер": "",\n'
        '  "кем_выдан": "",\n'
        '  "категории": ["A", "A1", "B", "B1", "C", "C1", "D", "D1", "BE", "CE", "DE", "C1E", "D1E", "M", "Tm", "Tb"]\n'
        "}\n"
        "Если поле не читается — укажи null."
    ),
    "Счёт / накладная → номенклатура": (
        "Это скан счёта-фактуры, товарной накладной или акта выполненных работ. "
        "Найди таблицу с позициями и для каждой строки извлеки данные.\n"
        "Верни результат строго как JSON-массив (НЕ оборачивай в объект, начинай сразу с [):\n"
        "[\n"
        "  {\n"
        '    "№": 1,\n'
        '    "наименование": "Описание товара или услуги",\n'
        '    "количество": 1,\n'
        '    "единица": "шт",\n'
        '    "цена": 100.00,\n'
        '    "сумма": 100.00\n'
        "  }\n"
        "]\n"
        "Числовые значения — числами, не строками. "
        "Если поле не читается или отсутствует в документе — укажи null. "
        "Не додумывай значения, которых нет в документе."
    ),
    "Бюллетень голосования": (
        "Это бюллетень для голосования. В таблице есть пронумерованные пункты. "
        'Для каждого пункта есть три колонки: "за", "против", "воздержался". '
        "В каждой строке стоит отметка (галочка V) в одной из колонок.\n\n"
        "Определи, в какой колонке стоит отметка для каждого пункта.\n"
        "Верни результат строго в формате JSON:\n"
        '{"1": "за", "2": "за", "3": "против", ...}\n\n'
        'Допустимые значения: "за", "против", "воздержался".\n'
        'Если отметка не читается — укажи "неразборчиво".'
    ),
    "Рукописный текст": (
        "На изображении рукописный текст на русском языке. "
        "Распознай текст максимально точно, сохраняя оригинальную пунктуацию и орфографию.\n"
        "Если слово разбито переносом на две строки, объедини его в целое слово.\n"
        "Верни только распознанный текст без комментариев."
    ),
    "Свой промпт": None,
}

# ── Streamlit UI ─────────────────────────────────────────────────────────────


def main():
    st.set_page_config(page_title="OCR Arena", page_icon="📄", layout="wide")
    st.markdown(
        '<style>'
        '[data-testid="stTabs"] .stMarkdown p,'
        '[data-testid="stTabs"] .stMarkdown li,'
        '[data-testid="stTabs"] .stMarkdown td,'
        '[data-testid="stTabs"] .stMarkdown th'
        '{ font-size:18px !important; line-height:1.8 !important; }'
        '</style>',
        unsafe_allow_html=True,
    )
    st.title("📄 OCR Arena — распознавание и сравнение моделей")

    # Sidebar — settings
    with st.sidebar:
        st.header("OpenRouter API")
        api_key = st.text_input(
            "API Key", type="password",
            value=os.getenv("OPENROUTER", ""),
            placeholder="sk-or-...",
        )

        # Build available models list
        available_models = dict(LOCAL_MODELS)
        if api_key:
            available_models.update(OPENROUTER_MODELS)

        st.header("Модель")
        model_name = st.selectbox("Выберите модель", list(available_models.keys()))
        model_info = available_models[model_name]
        st.caption(model_info["description"])

        st.header("Настройки")
        task = st.selectbox("Задача", list(TASK_PROMPTS.keys()))
        max_tokens = st.slider("max_new_tokens", 256, 16384, 4096, step=256)
        if model_info["type"] == "qianfan":
            max_tiles = st.slider("Макс. тайлов (качество ↔ скорость)", 1, 12, 12)
        else:
            max_tiles = None

    # File uploader
    uploaded = st.file_uploader(
        "Загрузите изображение",
        type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
        accept_multiple_files=True,
    )

    # Custom prompt
    if TASK_PROMPTS[task] is None:
        prompt = st.text_area("Введите свой промпт", height=100)
    else:
        prompt = TASK_PROMPTS[task]
        st.info(f"**Промпт:** `{prompt}`")

    if not uploaded:
        st.info("Загрузите одно или несколько изображений для распознавания.")
        return

    if not prompt:
        st.warning("Введите промпт для обработки.")
        return

    # Show uploaded images
    cols = st.columns(min(len(uploaded), 4))
    images: list[Image.Image] = []
    for i, f in enumerate(uploaded):
        f.seek(0)
        img = Image.open(io.BytesIO(f.read()))
        images.append(img)
        with cols[i % len(cols)]:
            st.image(img, caption=f.name, use_container_width=True)

    # Run inference
    if st.button("🚀 Распознать", type="primary", use_container_width=True):
        for i, img in enumerate(images):
            with st.spinner(f"Обработка {uploaded[i].name} ({model_name})…"):
                if model_info["type"] == "qianfan":
                    response = run_qianfan(img, prompt, max_tokens, max_tiles)
                elif model_info["type"] == "glm_ocr":
                    response = run_glm_ocr(img, prompt, max_tokens)
                elif model_info["type"] == "openrouter":
                    response = run_openrouter(img, prompt, max_tokens, api_key, model_info["path"])
                else:
                    response = run_qwen3vl(img, prompt, max_tokens)

            st.subheader(f"Результат: {uploaded[i].name}")

            tab_md, tab_raw = st.tabs(["Markdown (рендер)", "Исходный текст"])
            with tab_md:
                st.markdown(response)
            with tab_raw:
                st.code(response, language="markdown")

            st.download_button(
                f"⬇ Скачать результат ({uploaded[i].name})",
                data=response,
                file_name=f"{uploaded[i].name}.md",
                mime="text/markdown",
                key=f"dl_{i}",
            )

            # ── Reference comparison ────────────────────────────────
            ref = get_reference(uploaded[i].name, task)
            if ref is not None:
                with st.expander("📊 Сравнение с эталоном", expanded=True):
                    diff_html, _ = compare(ref, response, task)
                    st.html(diff_html)


if __name__ == "__main__":
    main()
