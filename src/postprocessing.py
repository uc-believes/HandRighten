"""
Postprocessing: cleans up raw OCR output to improve final accuracy.
"""

from spellchecker import SpellChecker


def filter_low_confidence(results: list[dict], min_confidence: float = 0.5) -> list[dict]:
    """Drop OCR lines below a confidence threshold (likely garbage)."""
    return [r for r in results if r["confidence"] >= min_confidence]


def correct_spelling(text: str, lang: str = "en") -> str:
    """
    Run basic spell correction on English text.
    Note: pyspellchecker only supports a handful of languages (en, es, fr, de, pt, ru).
    For other languages, skip this step or swap in a language-specific corrector.
    """
    supported = {"en", "es", "fr", "de", "pt", "ru"}
    if lang not in supported:
        return text  # no-op for unsupported languages

    spell = SpellChecker(language=lang)
    words = text.split()
    corrected = []
    for w in words:
        prefix_len = 0
        while prefix_len < len(w) and not w[prefix_len].isalnum():
            prefix_len += 1
        suffix_len = 0
        while suffix_len < len(w) - prefix_len and not w[len(w) - 1 - suffix_len].isalnum():
            suffix_len += 1

        prefix = w[:prefix_len]
        suffix = w[len(w) - suffix_len :] if suffix_len > 0 else ""
        stripped = w[prefix_len : len(w) - suffix_len] if suffix_len > 0 else w[prefix_len:]

        if not stripped or not stripped.isalpha():
            corrected.append(w)
            continue
        fix = spell.correction(stripped)
        corrected.append(prefix + (fix if fix else stripped) + suffix)
    return " ".join(corrected)


def _box_metrics(item: dict) -> tuple[float, float, float] | None:
    """Return (x_min, y_center, height) for an OCR result dict, or None if no valid box."""
    box = item.get("box")
    if not box:
        return None
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
    except (TypeError, ValueError, IndexError):
        return None
    if not xs or not ys:
        return None
    y_min, y_max = min(ys), max(ys)
    return min(xs), (y_min + y_max) / 2.0, max(1.0, y_max - y_min)


def group_lines_by_reading_order(results: list[dict]) -> list[list[dict]]:
    """Group OCR detections into horizontal rows sorted top-to-bottom, left-to-right."""
    with_boxes: list[tuple[float, float, float, dict]] = []
    without_boxes: list[dict] = []
    for item in results:
        metrics = _box_metrics(item)
        if metrics is None:
            without_boxes.append(item)
        else:
            x_min, y_center, height = metrics
            with_boxes.append((x_min, y_center, height, item))

    if not with_boxes:
        return [[item] for item in without_boxes]

    with_boxes.sort(key=lambda entry: (entry[1], entry[0]))

    rows: list[list[tuple[float, float, float, dict]]] = []
    for entry in with_boxes:
        _, y_center, height, _ = entry
        if not rows:
            rows.append([entry])
            continue
        last_row = rows[-1]
        row_y = sum(e[1] for e in last_row) / len(last_row)
        row_h = sum(e[2] for e in last_row) / len(last_row)
        if abs(y_center - row_y) <= 0.5 * max(height, row_h):
            last_row.append(entry)
        else:
            rows.append([entry])

    grouped: list[list[dict]] = []
    for row in rows:
        row.sort(key=lambda entry: entry[0])
        grouped.append([entry[3] for entry in row])
    for item in without_boxes:
        grouped.append([item])
    return grouped


def clean_text(results: list[dict], min_confidence: float = 0.5, lang: str = "en",
                spell_correct: bool = True) -> str:
    """Full postprocessing pipeline: filter -> sort/group lines -> join -> (optional) spell correct."""
    filtered = filter_low_confidence(results, min_confidence)
    rows = group_lines_by_reading_order(filtered)
    joined = "\n".join(" ".join(r["text"].strip() for r in row if r["text"].strip()) for row in rows)
    if spell_correct:
        joined = "\n".join(correct_spelling(line, lang) for line in joined.split("\n"))
    return joined
