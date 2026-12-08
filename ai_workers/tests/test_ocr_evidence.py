import json

from ai_workers.modules.summarization.ocr_evidence import (
    MAX_OCR_SHARE,
    layout_units,
    merge_speech_and_ocr,
    split_ocr_lines,
)


def _utts(n=10, words=20):
    return [
        {"start": float(i * 10), "end": float(i * 10 + 9), "text": " ".join(f"w{i}x{j}" for j in range(words))}
        for i in range(n)
    ]


def _plain(utterances):
    return " ".join((u.get("text") or "").strip() for u in utterances if (u.get("text") or "").strip())


def _slide(start, ocr):
    return {"start_seconds": start, "ocr_text": ocr}


def test_no_ocr_is_byte_identical_to_transcript():
    utts = _utts()
    for slides in ([], [_slide(0, "")], [_slide(0, None)], [None, "junk"], [_slide(0, "12 | -- | a")]):
        source, stats = merge_speech_and_ocr(utts, slides)
        assert source == _plain(utts)
        assert stats["ocr_words"] == 0 and stats["slides_used"] == 0


def test_blank_utterances_are_skipped_like_the_plain_transcript():
    utts = [{"start": 0, "text": "  "}, {"start": 1, "text": " hello world "}, {"start": 2, "text": None}]
    source, _ = merge_speech_and_ocr(utts, [])
    assert source == "hello world"


def test_slide_in_the_middle_precedes_first_utterance_at_or_after_its_start():
    utts = _utts()
    source, stats = merge_speech_and_ocr(utts, [_slide(35.0, "Gradient descent basics")])
    block = "Slide: Gradient descent basics."
    assert stats["slides_used"] == 1
    assert source.index(block) < source.index("w4x0")
    assert source.index(block) > source.index("w3x19")


def test_slide_starting_exactly_at_utterance_start_goes_before_it():
    source, _ = merge_speech_and_ocr(_utts(), [_slide(20.0, "Learning rate")])
    assert source.index("Slide: Learning rate.") < source.index("w2x0")


def test_slide_after_last_utterance_goes_last():
    source, _ = merge_speech_and_ocr(_utts(), [_slide(999.0, "Final remarks")])
    assert source.endswith("Slide: Final remarks.")


def test_slides_out_of_order_are_placed_by_time():
    slides = [_slide(60.0, "Second topic"), _slide(10.0, "First topic")]
    source, _ = merge_speech_and_ocr(_utts(), slides)
    assert source.index("First topic") < source.index("Second topic")


def test_footer_repeated_on_every_slide_appears_once():
    slides = [_slide(i * 20.0, f"Topic number {i} | Course Footer 2024") for i in range(4)]
    source, _ = merge_speech_and_ocr(_utts(), slides)
    assert source.count("Course Footer 2024") == 1
    assert source.count("Slide:") == 4


def test_progressive_slide_only_adds_new_lines():
    slides = [
        _slide(0.0, "Agenda | First point"),
        _slide(30.0, "Agenda | First point | Second point"),
    ]
    source, _ = merge_speech_and_ocr(_utts(), slides)
    assert source.count("First point") == 1
    assert source.count("Agenda") == 1
    assert source.count("Second point") == 1


def test_noise_lines_are_dropped():
    source, stats = merge_speech_and_ocr(_utts(), [_slide(0.0, "12 | -- | a | Real content")])
    assert "Slide: Real content." in source
    assert stats["ocr_words"] == 3  # two content words plus the Slide: prefix


def test_long_ocr_stays_within_share_and_last_slide_survives():
    utts = _utts(n=10, words=20)  # 200 transcript words
    slides = [
        _slide(i * 10.0, " | ".join(f"slide{i} line{j} alpha" for j in range(30)))
        for i in range(10)
    ]
    source, stats = merge_speech_and_ocr(utts, slides)
    assert stats["transcript_words"] == 200
    assert 0 < stats["ocr_words"] <= int(200 * MAX_OCR_SHARE)
    assert "slide9" in source


def test_zero_share_returns_plain_transcript():
    utts = [{"start": 0.0, "text": "tiny transcript"}]
    source, stats = merge_speech_and_ocr(utts, [_slide(0.0, "Some slide text here")])
    assert source == "tiny transcript"
    assert stats["ocr_words"] == 0


def test_removing_slide_blocks_restores_transcript():
    utts = _utts()
    slides = [_slide(0.0, "Intro heading"), _slide(45.0, "Middle heading | Detail text")]
    source, _ = merge_speech_and_ocr(utts, slides)
    stripped = source.replace("Slide: Intro heading.", "").replace("Slide: Middle heading. Detail text.", "")
    assert " ".join(stripped.split()) == _plain(utts)


def test_split_ocr_lines_handles_pipe_and_newline():
    assert split_ocr_lines("A | B\nC") == ["A", "B", "C"]
    assert split_ocr_lines(None) == []
    assert split_ocr_lines("  spaced   out  |  ") == ["spaced out"]


def _layout_slide(start, lines, elements):
    """A keyframe as the worker stores it: OCR blocks in engine order plus slide elements."""
    blocks = [{"line_index": i, "text": text} for i, text in enumerate(lines)]
    return {
        "start_seconds": start,
        "ocr_text": " | ".join(lines),
        "ocr_blocks": blocks,
        "detected_objects": {"slide_elements": elements},
    }


def _element(label, indices, lines):
    return {"label": label, "ocr_line_indices": indices, "text": " | ".join(lines[i] for i in indices)}


LINES = ["Training results", "epoch", "loss", "1", "0.82", "10", "0.31", "Loss falls quickly"]
TABLE = _element("table", [1, 2, 3, 4, 5, 6], LINES)


def test_layout_groups_element_lines_where_its_first_line_sits():
    utts = _utts(n=20)
    source, stats = merge_speech_and_ocr(utts, [_layout_slide(0.0, LINES, [TABLE])], layout=True)
    assert source.startswith(
        "Slide: Training results. Table: epoch; loss; 1; 0.82; 10; 0.31. Loss falls quickly. "
    )
    assert stats["element_units"] == 1


def test_layout_off_keeps_the_flat_lines():
    utts = _utts(n=20)
    slide = _layout_slide(0.0, ["Training results", "epoch loss", "Loss falls"], [])
    flat, _ = merge_speech_and_ocr(utts, [{"start_seconds": 0.0, "ocr_text": slide["ocr_text"]}])
    off, stats = merge_speech_and_ocr(utts, [_layout_slide(0.0, LINES, [TABLE])], layout=False)
    assert "Table:" not in off and stats["element_units"] == 0
    # No element owns a line: layout gives exactly the flat output.
    same, _ = merge_speech_and_ocr(utts, [slide], layout=True)
    assert same == flat


def test_slide_without_ocr_blocks_falls_back_to_flat_text():
    utts = _utts(n=20)
    slide = {"start_seconds": 0.0, "ocr_text": "Heading | Body text",
             "detected_objects": {"slide_elements": [{"label": "table", "ocr_line_indices": [1], "text": "Body text"}]}}
    source, stats = merge_speech_and_ocr(utts, [slide], layout=True)
    assert source.startswith("Slide: Heading. Body text. ")
    assert stats["element_units"] == 0


def test_element_without_words_is_dropped_like_noise():
    lines = ["Accuracy over time", "0", "20", "40"]
    units = layout_units({
        "ocr_blocks": [{"line_index": i, "text": t} for i, t in enumerate(lines)],
        "slide_elements": [_element("chart", [1, 2, 3], lines)],
    })
    assert units == [("Accuracy over time", None)]


def test_labels_map_to_readable_prefixes():
    lines = ["Network diagram input layer", "Photo of the lab bench"]
    units = layout_units({
        "ocr_blocks": [{"line_index": i, "text": t} for i, t in enumerate(lines)],
        "slide_elements": [_element("illustration", [0], lines), _element("photo", [1], lines)],
    })
    assert units == [("Figure:", ["Network diagram input layer"]), ("Photo:", ["Photo of the lab bench"])]


def test_long_table_is_cut_to_the_slide_share():
    cells = [f"cell{i}" for i in range(80)]
    lines = ["Results table"] + cells
    table = _element("table", list(range(1, 81)), lines)
    utts = _utts(n=40)  # 800 words -> share 60 per slide
    source, stats = merge_speech_and_ocr(utts, [_layout_slide(0.0, lines, [table])], layout=True)
    block = source.split(" w0x0")[0]
    assert block.startswith("Slide: Results table. Table: cell0; cell1;")
    assert stats["ocr_words"] == 60 and stats["element_units"] == 1


def test_repeated_table_on_next_keyframe_appears_once():
    utts = _utts(n=20)
    slides = [_layout_slide(0.0, LINES, [TABLE]), _layout_slide(50.0, LINES, [TABLE])]
    source, stats = merge_speech_and_ocr(utts, slides, layout=True)
    assert source.count("Table:") == 1 and stats["slides_used"] == 1


def test_element_cells_are_deduped_against_earlier_lines():
    utts = _utts(n=20)
    first = _layout_slide(0.0, ["Model overview", "Encoder block"], [])
    lines = ["Model overview", "Encoder block", "Decoder block"]
    figure = _element("illustration", [0, 1, 2], lines)
    source, stats = merge_speech_and_ocr(utts, [first, _layout_slide(50.0, lines, [figure])], layout=True)
    assert source.count("Model overview") == 1 and source.count("Encoder block") == 1
    assert "Slide: Figure: Decoder block." in source
    assert stats["element_units"] == 1


def test_element_with_only_seen_words_is_dropped_even_with_new_numbers():
    utts = _utts(n=20)
    lines = ["Training results", "epoch", "loss", "2", "0.55"]
    later = _layout_slide(50.0, lines, [_element("table", [1, 2, 3, 4], lines)])
    source, stats = merge_speech_and_ocr(utts, [_layout_slide(0.0, LINES, [TABLE]), later], layout=True)
    assert source.count("Table:") == 1 and "0.55" not in source
    assert stats["slides_used"] == 1


def test_numeric_cells_stay_in_an_element_with_a_new_word():
    utts = _utts(n=20)
    lines = ["Training results", "epoch", "accuracy", "1", "0.82"]
    later = _layout_slide(50.0, lines, [_element("table", [1, 2, 3, 4], lines)])
    source, _ = merge_speech_and_ocr(utts, [_layout_slide(0.0, LINES, [TABLE]), later], layout=True)
    assert "Slide: Table: accuracy; 1; 0.82." in source


def test_element_covering_most_of_the_slide_is_not_grouped():
    lines = ["Lab tour", "Bench one", "Bench two"]
    slide = {
        "ocr_blocks": [{"line_index": i, "text": t} for i, t in enumerate(lines)],
        "slide_elements": [dict(_element("photo", [0, 1, 2], lines), bbox_norm=[0.0, 0.0, 1.0, 0.9])],
    }
    assert layout_units(slide) is None
    slide["slide_elements"].append(dict(_element("photo", [2], lines), bbox_norm=[0.5, 0.5, 0.9, 0.9]))
    assert layout_units(slide) == [("Lab tour", None), ("Bench one", None), ("Photo:", ["Bench two"])]


def test_stored_json_fields_are_read():
    utts = _utts(n=20)
    live = _layout_slide(0.0, LINES, [TABLE])
    stored = {
        "start_seconds": 0.0,
        "ocr_text": live["ocr_text"],
        "ocr_blocks_json": json.dumps(live["ocr_blocks"]),
        "detected_objects_json": json.dumps(live["detected_objects"]),
    }
    assert merge_speech_and_ocr(utts, [stored], layout=True) == merge_speech_and_ocr(utts, [live], layout=True)
