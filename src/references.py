import json
import difflib
import re

# ── Reference answers ────────────────────────────────────────────────────────
# Key: (filename, task_name), Value: reference answer string

REFERENCES: dict[tuple[str, str], str] = {
    ("001.jpg", "Бюллетень голосования"): json.dumps(
        {"1": "за", "2": "против", "3": "против", "4": "против", "5": "против", "6": "против",
         "7": "против", "8": "против", "9": "против", "10": "против", "11": "против", "12": "за"},
        ensure_ascii=False,
    ),
    ("002.jpg", "Паспорт РФ"): json.dumps(
        {
            "фамилия": "АНАНД",
            "имя": "ОМКАР",
            "отчество": "ВИКТОРОВИЧ",
            "пол": "МУЖ",
            "дата_рождения": "16.09.1988",
            "место_рождения": "ГОРОД МОСКВА",
            "серия_номер": "45 11 532704",
            "дата_выдачи": None,
            "кем_выдан": None,
            "код_подразделения": None,
        },
        ensure_ascii=False,
    ),
    ("003.jpg", "Водительское удостоверение"): json.dumps(
        {
            "фамилия": "Куленко",
            "имя": "Кристина",
            "отчество": "Сергеевна",
            "дата_рождения": "02.09.1994",
            "место_рождения": "Ростовская обл.",
            "дата_выдачи": "24.01.2018",
            "дата_окончания": "24.01.2028",
            "номер": "61 35 414035",
            "кем_выдан": "ГИБДД 6100",
            "категории": ["B", "B1", "M"],
        },
        ensure_ascii=False,
    ),
    ("004.jpg", "Счёт / накладная → номенклатура"): json.dumps(
        [
            {"№": 1, "наименование": "То 20000", "количество": None, "единица": None, "цена": 16295.81, "сумма": 16295.81},
            {"№": 2, "наименование": "Защита картера: установить", "количество": None, "единица": None, "цена": 277.81, "сумма": 277.81},
            {"№": 3, "наименование": "Промывка системы смазки двигателя перед заменой масла", "количество": None, "единица": None, "цена": 277.81, "сумма": 277.81},
            {"№": 4, "наименование": "Короткий тест", "количество": None, "единица": None, "цена": 277.81, "сумма": 277.81},
            {"№": 5, "наименование": "Тест акб", "количество": None, "единица": None, "цена": 277.81, "сумма": 277.81},
            {"№": 6, "наименование": "Обслуживание тормозных механизмов", "количество": None, "единица": None, "цена": 277.81, "сумма": 277.81},
            {"№": 7, "наименование": "Очистка подкапотного пространства", "количество": None, "единица": None, "цена": 138.94, "сумма": 138.94},
        ],
        ensure_ascii=False,
    ),
    # ("006.jpg", "Распознать формулы (LaTeX)"): (
    #     r"1. $$\nabla = ik\,\frac{\partial}{\partial x_k}\ ;\ "
    #     r"\Delta = \left(ik\,\frac{\partial}{\partial x_k}\right) * "
    #     r"\left(ik\,\frac{\partial}{\partial x_k}\right) = "
    #     r"\frac{\partial^2}{\partial x_1} + \frac{\partial^2}{\partial x_3} + "
    #     r"\frac{\partial^2}{\partial x_i}$$"
    # ),
    ("007.jpg", "Рукописный текст"): (
        "Сильный ветер шумел в вершинах островов, и вместе с шумом деревьев "
        "доносилось беспокойное кряканье озябших уток. Уже в течение двух часов "
        "плот несло по быстрине, и не видно было ни берегов, ни неба. Подняв "
        "воротник кожаной куртки, Аня сидела на ящиках и, сжимаясь от холода, "
        "смотрела в темноту, где давно изсчезли огоньки города."
    ),
}

# Tasks that produce JSON output
_JSON_TASKS = {
    "Паспорт РФ",
    "Водительское удостоверение",
    "Счёт / накладная → номенклатура",
    "Бюллетень голосования",
    "Извлечь ключевые поля (JSON)",
}


def get_reference(filename: str, task: str) -> str | None:
    """Return reference answer for a demo file+task pair, or None."""
    return REFERENCES.get((filename, task))


def _extract_json(text: str):
    """Try to parse JSON from text, stripping markdown fences if needed."""
    text = text.strip()
    # Strip ```json ... ``` wrappers
    m = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    result = json.loads(text)
    # Unwrap {"key": [...]} → [...] when model wraps array in an object
    if isinstance(result, dict) and len(result) == 1:
        val = next(iter(result.values()))
        if isinstance(val, list):
            return val
    return result


_CSS = """
<style>
.ref-table { border-collapse: collapse; width: 100%; font-size: 14px; margin: 8px 0; }
.ref-table th { background: #23272e; color: #c9d1d9; padding: 8px 12px; text-align: left; border-bottom: 2px solid #444; }
.ref-table td { padding: 6px 12px; border-bottom: 1px solid #30363d; }
.ref-row-ok { background: #0d1f0d; }
.ref-row-err { background: #2d0b0b; }
.ref-row-ok td:first-child { border-left: 4px solid #2ea043; }
.ref-row-err td:first-child { border-left: 4px solid #f85149; }
.ref-val-ok { color: #3fb950; font-weight: 600; }
.ref-val-err { color: #f85149; font-weight: 600; }
.ref-badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 13px; font-weight: 600; }
.ref-badge-ok { background: #238636; color: #fff; }
.ref-badge-err { background: #da3633; color: #fff; }
.ref-summary { display: flex; align-items: center; gap: 12px; margin: 8px 0 12px 0; }
.ref-bar-bg { flex: 1; height: 10px; background: #da3633; border-radius: 5px; overflow: hidden; max-width: 300px; }
.ref-bar-fill { height: 100%; background: #238636; border-radius: 5px 0 0 5px; transition: width .3s; }
.ref-score { font-size: 22px; font-weight: 700; }
.ref-score-good { color: #3fb950; }
.ref-score-mid { color: #d29922; }
.ref-score-bad { color: #f85149; }
.ref-diff { line-height: 1.8; font-size: 15px; margin: 8px 0; }
.ref-word-ok { color: #c9d1d9; }
.ref-word-del { background: #3d1214; color: #f85149; text-decoration: line-through; padding: 1px 3px; border-radius: 3px; }
.ref-word-ins { background: #0d2818; color: #3fb950; padding: 1px 3px; border-radius: 3px; }
.ref-section-title { font-weight: 600; color: #c9d1d9; margin: 16px 0 4px 0; font-size: 14px; }
</style>
"""


def _esc(text: str) -> str:
    """Escape HTML special characters."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _normalize(v):
    if v is None:
        return "null"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


def _normalize_cmp(v, key: str = ""):
    """Normalize for comparison: case-insensitive, space-insensitive for number fields."""
    s = _normalize(v).lower()
    # For fields containing numbers/series — ignore spaces (e.g. "45 11 532704" vs "4511 532704")
    if key in ("серия_номер", "номер", "код_подразделения"):
        s = s.replace(" ", "")
    return s


def _score_class(ratio: float) -> str:
    if ratio >= 0.9:
        return "ref-score-good"
    if ratio >= 0.6:
        return "ref-score-mid"
    return "ref-score-bad"


def _summary_bar(matched: int, total: int) -> str:
    pct = (matched / total * 100) if total else 0
    ratio = matched / total if total else 0
    cls = _score_class(ratio)
    return (
        f'<div class="ref-summary">'
        f'<span class="ref-score {cls}">{matched}/{total}</span>'
        f'<div class="ref-bar-bg"><div class="ref-bar-fill" style="width:{pct:.0f}%"></div></div>'
        f'<span style="color:#8b949e">({pct:.0f}%)</span>'
        f'</div>'
    )


def _summary_pct(ratio: float) -> str:
    pct = ratio * 100
    cls = _score_class(ratio)
    return (
        f'<div class="ref-summary">'
        f'<span class="ref-score {cls}">{pct:.0f}%</span>'
        f'<div class="ref-bar-bg"><div class="ref-bar-fill" style="width:{pct:.0f}%"></div></div>'
        f'</div>'
    )


def _compare_json_objects(ref_obj: dict, act_obj: dict) -> tuple[str, int, int]:
    all_keys = list(ref_obj.keys())
    for k in act_obj:
        if k not in all_keys:
            all_keys.append(k)

    rows_html = []
    matched = 0
    total = len(all_keys)
    for key in all_keys:
        ref_val = _normalize(ref_obj.get(key))
        act_val = _normalize(act_obj.get(key))
        ok = _normalize_cmp(ref_obj.get(key), key) == _normalize_cmp(act_obj.get(key), key)
        if ok:
            matched += 1
        row_cls = "ref-row-ok" if ok else "ref-row-err"
        val_cls = "ref-val-ok" if ok else "ref-val-err"
        badge = '<span class="ref-badge ref-badge-ok">OK</span>' if ok else '<span class="ref-badge ref-badge-err">ERR</span>'
        rows_html.append(
            f'<tr class="{row_cls}">'
            f"<td>{_esc(key)}</td>"
            f"<td>{_esc(ref_val)}</td>"
            f'<td class="{val_cls}">{_esc(act_val)}</td>'
            f"<td>{badge}</td>"
            f"</tr>"
        )

    table = (
        '<table class="ref-table">'
        "<thead><tr><th>Поле</th><th>Эталон</th><th>Модель</th><th></th></tr></thead>"
        "<tbody>" + "".join(rows_html) + "</tbody></table>"
    )
    return table, matched, total


def _compare_json_arrays(ref_list: list, act_list: list) -> tuple[str, int, int]:
    total_fields = 0
    matched_fields = 0
    sections = []

    max_len = max(len(ref_list), len(act_list))
    for idx in range(max_len):
        ref_item = ref_list[idx] if idx < len(ref_list) else {}
        act_item = act_list[idx] if idx < len(act_list) else {}

        if isinstance(ref_item, dict) and isinstance(act_item, dict):
            table, m, t = _compare_json_objects(ref_item, act_item)
            matched_fields += m
            total_fields += t
            sections.append(f'<div class="ref-section-title">Строка {idx + 1}</div>{table}')
        else:
            total_fields += 1
            if str(ref_item).lower() == str(act_item).lower():
                matched_fields += 1

    count_note = ""
    if len(act_list) < len(ref_list):
        count_note = f'<p style="color:#d29922">&#9888; Модель вернула меньше строк ({len(act_list)} вместо {len(ref_list)})</p>'
    elif len(act_list) > len(ref_list):
        count_note = f'<p style="color:#d29922">&#9888; Модель вернула больше строк ({len(act_list)} вместо {len(ref_list)})</p>'

    return "".join(sections) + count_note, matched_fields, total_fields


def _compare_text(reference: str, actual: str) -> tuple[str, float]:
    ref_words = reference.split()
    act_words = actual.strip().split()

    sm = difflib.SequenceMatcher(None, ref_words, act_words)
    ratio = sm.ratio()

    parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(f'<span class="ref-word-ok">{_esc(" ".join(ref_words[i1:i2]))}</span>')
        elif tag == "replace":
            parts.append(f'<span class="ref-word-del">{_esc(" ".join(ref_words[i1:i2]))}</span>')
            parts.append(f'<span class="ref-word-ins">{_esc(" ".join(act_words[j1:j2]))}</span>')
        elif tag == "delete":
            parts.append(f'<span class="ref-word-del">{_esc(" ".join(ref_words[i1:i2]))}</span>')
        elif tag == "insert":
            parts.append(f'<span class="ref-word-ins">{_esc(" ".join(act_words[j1:j2]))}</span>')

    html = f'<div class="ref-diff">{" ".join(parts)}</div>'
    return html, ratio


def _tokenize_latex(text: str) -> list[str]:
    """Split LaTeX into tokens: commands, braces, operators, digits, letters."""
    import re
    return re.findall(r'\\[a-zA-Z]+|\\.|[{}()\[\]]|\$\$?|\d+|[a-zA-Z_]+|[^\s]', text)


def _inline_diff(ref_tokens: list[str], act_tokens: list[str]) -> str:
    """Produce inline HTML highlighting token-level differences."""
    sm = difflib.SequenceMatcher(None, ref_tokens, act_tokens)
    parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(_esc("".join(ref_tokens[i1:i2])))
        elif tag == "replace":
            parts.append(f'<span style="background:#5d0f17;color:#ff7b72;text-decoration:line-through">{_esc("".join(ref_tokens[i1:i2]))}</span>')
            parts.append(f'<span style="background:#0d3321;color:#3fb950">{_esc("".join(act_tokens[j1:j2]))}</span>')
        elif tag == "delete":
            parts.append(f'<span style="background:#5d0f17;color:#ff7b72;text-decoration:line-through">{_esc("".join(ref_tokens[i1:i2]))}</span>')
        elif tag == "insert":
            parts.append(f'<span style="background:#0d3321;color:#3fb950">{_esc("".join(act_tokens[j1:j2]))}</span>')
    return "".join(parts)


def _compare_latex(reference: str, actual: str) -> tuple[str, float]:
    ref_lines = reference.strip().splitlines()
    act_lines = actual.strip().splitlines()

    # Token-level ratio for accuracy score
    ref_tokens = _tokenize_latex(reference)
    act_tokens = _tokenize_latex(actual)
    ratio = difflib.SequenceMatcher(None, ref_tokens, act_tokens).ratio()

    # Line-level matching, then inline diff for changed lines
    sm = difflib.SequenceMatcher(None, ref_lines, act_lines)
    parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for line in ref_lines[i1:i2]:
                parts.append(f'<div style="color:#8b949e">&nbsp; {_esc(line)}</div>')
        elif tag == "replace":
            for ref_l, act_l in zip(ref_lines[i1:i2], act_lines[j1:j2]):
                rt = _tokenize_latex(ref_l)
                at = _tokenize_latex(act_l)
                parts.append(f'<div style="font-family:monospace">&nbsp; {_inline_diff(rt, at)}</div>')
            # Handle unequal line counts
            for line in ref_lines[i1 + (j2 - j1):i2]:
                parts.append(f'<div class="ref-word-del">- {_esc(line)}</div>')
            for line in act_lines[j1 + (i2 - i1):j2]:
                parts.append(f'<div class="ref-word-ins">+ {_esc(line)}</div>')
        elif tag == "delete":
            for line in ref_lines[i1:i2]:
                parts.append(f'<div class="ref-word-del">- {_esc(line)}</div>')
        elif tag == "insert":
            for line in act_lines[j1:j2]:
                parts.append(f'<div class="ref-word-ins">+ {_esc(line)}</div>')

    html = '<div style="font-family:monospace; font-size:13px; line-height:1.6">' + "".join(parts) + "</div>"
    if ratio == 1.0:
        html = '<div style="color:#3fb950; font-weight:600">&#10004; Полное совпадение</div>'
    return html, ratio


def compute_accuracy(reference: str, actual: str, task: str) -> float | None:
    """Return accuracy ratio 0..1, or None if comparison fails."""
    if task in _JSON_TASKS:
        try:
            ref_obj = _extract_json(reference)
            act_obj = _extract_json(actual)
        except (json.JSONDecodeError, ValueError):
            return None
        if isinstance(ref_obj, list):
            _, matched, total = _compare_json_arrays(ref_obj, act_obj if isinstance(act_obj, list) else [])
        elif isinstance(ref_obj, dict):
            _, matched, total = _compare_json_objects(ref_obj, act_obj if isinstance(act_obj, dict) else {})
        else:
            return None
        return matched / total if total else None

    if task == "Распознать формулы (LaTeX)":
        _, ratio = _compare_latex(reference, actual)
        return ratio

    _, ratio = _compare_text(reference, actual)
    return ratio


def compare(reference: str, actual: str, task: str) -> tuple[str, str]:
    """Compare model output with reference.

    Returns (html_body, summary_html). Both contain HTML with embedded CSS.
    """
    if task in _JSON_TASKS:
        try:
            ref_obj = _extract_json(reference)
            act_obj = _extract_json(actual)
        except (json.JSONDecodeError, ValueError) as e:
            return f"<p style='color:#f85149'>Не удалось распарсить JSON: {_esc(str(e))}</p>", ""

        if isinstance(ref_obj, list):
            body, matched, total = _compare_json_arrays(ref_obj, act_obj if isinstance(act_obj, list) else [])
        elif isinstance(ref_obj, dict):
            body, matched, total = _compare_json_objects(ref_obj, act_obj if isinstance(act_obj, dict) else {})
        else:
            return "<p>Неподдерживаемый формат JSON</p>", ""

        summary = _summary_bar(matched, total)
        return _CSS + summary + body, summary

    if task == "Распознать формулы (LaTeX)":
        body, ratio = _compare_latex(reference, actual)
        summary = _summary_pct(ratio)
        return _CSS + summary + body, summary

    # Default: text comparison
    body, ratio = _compare_text(reference, actual)
    summary = _summary_pct(ratio)
    return _CSS + summary + body, summary
