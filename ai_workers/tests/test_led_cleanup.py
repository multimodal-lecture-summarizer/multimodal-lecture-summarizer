from ai_workers.modules.summarization.led_cleanup import clean_led_output


def test_keyword_and_subject_classification_tail_is_cut():
    raw = (
        "we show that by increasing transaction hit rate we are able to see significant performance "
        "improvements on a range of different workloads . * \n keywords : * transaction , cache , hash . + \n"
        " * ams subject classification ( 2010 ) : * 60j05 , 60j10 , 60g60 ."
    )
    text, removed = clean_led_output(raw)
    assert text == (
        "We show that by increasing transaction hit rate we are able to see significant performance "
        "improvements on a range of different workloads."
    )
    assert "metadata_tail" in removed


def test_key_words_tail_with_stray_asterisk():
    raw = "sharing links solves this problem by separating polling from the shared link . * \n key words : * link , link sharing ."
    text, _ = clean_led_output(raw)
    assert text == "Sharing links solves this problem by separating polling from the shared link."


def test_other_paper_metadata_tails():
    for tail in ("pacs numbers : 05.45.-a", "msc 2010 : 68t05", "index terms : learning",
                 "comments : 12 pages , 4 figures", "* corresponding author . e-mail : a@b.org",
                 "journal - ref : phys . rev . 12"):
        text, removed = clean_led_output(f"the model predicts the class of each sample well . {tail}")
        assert text == "The model predicts the class of each sample well.", tail
        assert removed


def test_ordinary_words_that_look_like_markers_are_kept():
    raw = "the reviewers left many comments . the paper was published by acm . the e-mail filter flags spam ."
    text, removed = clean_led_output(raw)
    assert text == "The reviewers left many comments. The paper was published by acm. The e-mail filter flags spam."
    assert removed == []


def test_slide_echo_is_removed_and_text_before_it_kept():
    raw = (
        "our methodology also applies to other smartnic architectures . Slide: our work:the most comprehensive "
        "characterization on SmartNIC . smartnics are a popular choice for distributed applications . "
        "the decoupling allows conservative exploration of the search space . Slide: Slantro ."
    )
    text, removed = clean_led_output(raw)
    assert text == (
        "Our methodology also applies to other smartnic architectures. Smartnics are a popular choice for "
        "distributed applications. The decoupling allows conservative exploration of the search space."
    )
    assert removed == ["slide_echo"]


def test_slide_marker_mid_sentence_keeps_the_spoken_part():
    text, _ = clean_led_output("the speaker compares three baselines on latency Slide: p99 latency over time .")
    assert text == "The speaker compares three baselines on latency."


def test_placeholders_references_and_paper_layout_are_dropped():
    raw = (
        "the energy is given by @xmath0 . logistic regression predicts probabilities [ 1 , 3 - 5 ] . "
        "the paper is organized as follows . results are shown in fig . 2 . "
        "the code is available online at https://example.org/x ."
    )
    text, removed = clean_led_output(raw)
    assert text == "Logistic regression predicts probabilities. The code is available online."
    assert {"placeholder", "reference", "paper_layout", "url_or_email"} <= set(removed)


def test_tokenizer_spacing_is_normalized_and_sentences_capitalized():
    raw = "in this talk , we introduce hash - based caching ( hbc ) . it ' s simple : one key per group ."
    text, removed = clean_led_output(raw)
    assert text == "In this talk, we introduce hash-based caching (hbc). It's simple: one key per group."
    assert removed == []


def test_closing_quote_and_doubled_words():
    text, _ = clean_led_output('we formulated "trolley problems . " these are included in in the paper .')
    assert text == 'We formulated "trolley problems." These are included in the paper.'


def test_symbol_only_fragments_are_dropped():
    text, removed = clean_led_output("learning improves with experience . * + . 1 , 2 .")
    assert text == "Learning improves with experience."
    assert "fragment" in removed


def test_everything_removed_gives_empty_text():
    assert clean_led_output("keywords : a , b , c .")[0] == ""
    assert clean_led_output("")[0] == ""
