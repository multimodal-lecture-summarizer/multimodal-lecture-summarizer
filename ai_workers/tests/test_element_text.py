"""OCR lines are attached to the slide element whose box holds their centre."""

from ai_workers.modules.visual_v2.element_text import element_text_stats, link_ocr_to_elements


def block(index, text, box):
    return {"line_index": index, "text": text, "bbox_norm": box}


def test_lines_go_to_the_box_that_holds_their_centre_and_the_smallest_when_nested():
    illustration = {"label": "illustration", "bbox_norm": [0.0, 0.0, 1.0, 0.9]}
    chart = {"label": "chart", "bbox_norm": [0.5, 0.2, 0.9, 0.6]}
    lines = [
        block(0, "System overview", [0.1, 0.05, 0.4, 0.1]),   # only in the illustration
        block(1, "Throughput", [0.55, 0.25, 0.7, 0.3]),       # in both: the chart is smaller
        block(2, "0 10 20 30", [0.55, 0.55, 0.85, 0.58]),     # chart axis
        block(3, "half outside", [0.85, 0.3, 0.99, 0.35]),    # centre 0.92 is right of the chart
    ]

    linked = link_ocr_to_elements([illustration, chart], lines)

    assert linked == 4
    assert chart["ocr_line_indices"] == [1, 2]
    assert chart["text"] == "Throughput | 0 10 20 30"
    assert illustration["ocr_line_indices"] == [0, 3]


def test_burned_in_captions_and_malformed_blocks_are_never_attached():
    photo = {"label": "photo", "bbox_norm": [0.0, 0.0, 1.0, 1.0]}
    lines = [
        block(0, "So today I will introduce core slicing", [0.1, 0.9, 0.9, 0.95]),
        {"line_index": 1, "text": "no box"},
        block(2, "", [0.2, 0.2, 0.3, 0.3]),
    ]

    assert link_ocr_to_elements([photo], lines) == 1  # the empty-text block is counted, not printed
    assert photo["ocr_line_indices"] == [2]
    assert photo["text"] == ""


def test_elements_without_lines_still_get_empty_fields():
    table = {"label": "table", "bbox_norm": [0.1, 0.1, 0.2, 0.2]}
    assert link_ocr_to_elements([table], []) == 0
    assert (table["ocr_line_indices"], table["text"]) == ([], "")


def test_stats_count_lines_inside_elements_per_label():
    scenes = [
        {"start_seconds": 12.0, "ocr_blocks": [{}, {}, {}],
         "detected_objects": {"slide_elements": [
             {"label": "table", "confidence": 0.8, "bbox_norm": [0, 0, 1, 1], "ocr_line_indices": [0, 1], "text": "A | B"},
             {"label": "chart", "ocr_line_indices": [], "text": ""},
         ]}},
        {"ocr_blocks": [{}], "detected_objects": {"keyframe_bboxes": []}},
    ]

    stats = element_text_stats(scenes)

    assert (stats["ocr_lines"], stats["ocr_lines_in_elements"]) == (4, 2)
    assert (stats["elements"], stats["elements_with_text"]) == (2, 1)
    assert stats["by_label"]["table"] == {"elements": 1, "with_text": 1, "lines": 2}
    assert stats["by_label"]["chart"] == {"elements": 1, "with_text": 0, "lines": 0}
    assert stats["examples"] == [{"scene": 0, "start": 12.0, "label": "table", "confidence": 0.8,
                                  "bbox_norm": [0, 0, 1, 1], "text": "A | B"}]
