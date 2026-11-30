"""Prepare and verify instruction-following training examples."""
import ast
import json
from pathlib import Path


def _list(v):
    return ast.literal_eval(v) if isinstance(v, str) else list(v)


def _n(g):
    return int(g["N"])


def _relation(g, kind):
    """IFEval relation kwargs for an at least / at most quantifier, else None ("around")."""
    q = g.get("quantifier")
    if q == "at least":
        return dict(relation="at least", n=_n(g))
    if q == "at most":
        return dict(relation="less than", n=_n(g) + 1)
    return None


def instructions(g):
    """[(instruction id, kwargs)] for one RLVR ground truth, or None if not expressible."""
    f = g["func_name"]
    plain = {"validate_lowercase": "change_case:english_lowercase", "validate_uppercase": "change_case:english_capital",
             "validate_no_commas": "punctuation:no_comma", "validate_quotation": "startend:quotation",
             "validate_json_format": "detectable_format:json_format", "validate_title": "detectable_format:title",
             "validate_two_responses": "combination:two_responses"}
    if f in plain:
        return [(plain[f], {})]
    if f == "validate_end":
        return [("startend:end_checker", dict(end_phrase=g["end_phrase"]))]
    if f == "verify_postscript":
        return [("detectable_content:postscript", dict(postscript_marker=g["postscript_marker"]))]
    if f == "validate_forbidden_words":
        return [("keywords:forbidden_words", dict(forbidden_words=_list(g["forbidden_words"])))]
    if f == "verify_keywords":
        return [("keywords:existence", dict(keywords=_list(g["keyword_list"])))]
    if f == "validate_highlighted_sections":
        return [("detectable_format:number_highlighted_sections", dict(num_highlights=_n(g)))]
    if f == "validate_placeholders":
        return [("detectable_content:number_placeholders", dict(num_placeholders=_n(g)))]
    if f == "verify_bullet_points":
        return [("detectable_format:number_bullet_lists", dict(num_bullets=_n(g)))]
    if f == "verify_paragraph_count":
        return [("length_constraints:number_paragraphs", dict(num_paragraphs=_n(g)))]
    if f == "validate_paragraphs":
        return [("length_constraints:nth_paragraph_first_word",
                 dict(num_paragraphs=_n(g), nth_paragraph=int(g["i"]), first_word=g["first_word"]))]
    if f == "validate_sections":
        return [("detectable_format:multiple_sections", dict(section_spliter=g["section_splitter"], num_sections=_n(g)))]
    if f == "validate_repeat_prompt":
        return [("combination:repeat_prompt", dict(prompt_to_repeat=g["original_prompt"]))]
    if f == "verify_keyword_frequency":
        return [("keywords:frequency", dict(keyword=g["word"], frequency=_n(g), relation="at least")),
                ("keywords:frequency", dict(keyword=g["word"], frequency=_n(g) + 1, relation="less than"))]
    if f == "verify_letter_frequency":
        return [("keywords:letter_frequency", dict(letter=g["letter"], let_frequency=_n(g), let_relation="at least")),
                ("keywords:letter_frequency", dict(letter=g["letter"], let_frequency=_n(g) + 1, let_relation="less than"))]
    counted = {"validate_word_constraint": ("length_constraints:number_words", "num_words", "relation"),
               "verify_sentence_constraint": ("length_constraints:number_sentences", "num_sentences", "relation"),
               "validate_frequency_capital_words": ("change_case:capital_word_frequency", "capital_frequency", "capital_relation")}
    if f in counted:
        iid, key, rel = counted[f]
        r = _relation(g, iid)
        return None if r is None else [(iid, {key: r["n"], rel: r["relation"]})]
    return None


def rlvr_rows(root, known_ids):
    import pandas as pd
    df = pd.read_parquet(next((Path(root) / "allenai__RLVR-IFeval").rglob("*.parquet")))
    rows, dropped = [], 0
    for i, r in enumerate(df.to_dict("records")):
        inst = instructions(json.loads(r["ground_truth"]))
        if inst is None or any(iid not in known_ids for iid, _ in inst):
            dropped += 1
            continue
        messages = ast.literal_eval(r["messages"]) if isinstance(r["messages"], str) else list(r["messages"])
        prompt = messages[0]["content"]
        rows.append(dict(task="ifeval", id=f"ifeval/rlvr/{i}", question=prompt,
                         meta=dict(prompt=prompt, instruction_id_list=[x for x, _ in inst], kwargs=[k for _, k in inst])))
    if dropped > len(df) // 4:
        raise RuntimeError(f"Dropped {dropped} of {len(df)} RLVR-IFeval rows")
    return rows
