"""Attach slide OCR lines to the slide element (table, chart, photo, illustration) they sit in.

PaddleOCR and the slide-element detector both run on the same scene keyframe and both store boxes
normalized to 0..1 of that image, so a line belongs to an element when the centre of its box lies
inside the element's box. No model is involved: this is plain geometry on stored results.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# Burned-in subtitles run along the bottom of the frame, often across a chart or photo drawn above
# them. Lines centred below this height are never attached to an element.
CAPTION_BAND_TOP = 0.88


def _area(box: List[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _contains(box: List[float], x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def link_ocr_to_elements(elements: List[Dict[str, Any]], ocr_blocks: List[Dict[str, Any]]) -> int:
    """Give every element `ocr_line_indices` and `text` (its lines, " | " joined, in OCR order).

    A line inside nested element boxes goes to the smallest one (a chart inside a larger
    illustration keeps its own labels). Returns how many lines were attached.
    """
    owned: List[List[Dict[str, Any]]] = [[] for _ in elements]
    for block in ocr_blocks or []:
        box = block.get("bbox_norm")
        if not box or len(box) != 4:
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if cy >= CAPTION_BAND_TOP:
            continue
        owner: Optional[int] = None
        for i, element in enumerate(elements):
            ebox = element.get("bbox_norm")
            if ebox and _contains(ebox, cx, cy) and (owner is None or _area(ebox) < _area(elements[owner]["bbox_norm"])):
                owner = i
        if owner is not None:
            owned[owner].append(block)

    for element, blocks in zip(elements, owned):
        element["ocr_line_indices"] = [b.get("line_index") for b in blocks]
        element["text"] = " | ".join((b.get("text") or "").strip() for b in blocks if (b.get("text") or "").strip())
    return sum(len(blocks) for blocks in owned)


def element_text_stats(scenes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """How much slide OCR ended up inside elements, per label, plus every element that holds text."""
    stats: Dict[str, Any] = {
        "ocr_lines": 0, "ocr_lines_in_elements": 0, "elements": 0, "elements_with_text": 0,
        "by_label": {}, "examples": [],
    }
    for index, scene in enumerate(scenes or []):
        stats["ocr_lines"] += len(scene.get("ocr_blocks") or [])
        for element in (scene.get("detected_objects") or {}).get("slide_elements") or []:
            label = element.get("label", "")
            per_label = stats["by_label"].setdefault(label, {"elements": 0, "with_text": 0, "lines": 0})
            lines = len(element.get("ocr_line_indices") or [])
            stats["elements"] += 1
            per_label["elements"] += 1
            per_label["lines"] += lines
            stats["ocr_lines_in_elements"] += lines
            if element.get("text"):
                stats["elements_with_text"] += 1
                per_label["with_text"] += 1
                stats["examples"].append({
                    "scene": index,
                    "start": scene.get("start_seconds", scene.get("start_time")),
                    "label": label,
                    "confidence": element.get("confidence"),
                    "bbox_norm": element.get("bbox_norm"),
                    "text": element["text"],
                })
    return stats
