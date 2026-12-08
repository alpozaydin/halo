"""Scorer tests with hand-written responses: each scorer gets a case it must pass and a case it must fail, and
each test first asserts that the parser extracted something, so a silent parse failure cannot pass as a 'wrong
answer' test."""

import json

from geneval.config import BENCHES
from geneval.data import Item, bfcl_item, gsm8k_item, ifeval_item, math500_item, mmlu_pro_item, user
from geneval.scorers import score
from geneval.scorers.basic import anls, relaxed_match
from geneval.scorers.bfcl import parse_atem
from geneval.scorers.extract import last_boxed, mcq_letter


def R(content="", tool_calls=None, finish="stop"):
    return {"content": content, "reasoning": "r", "tool_calls": tool_calls or [], "finish_reason": finish}


# ---- MCQ ---------------------------------------------------------------------------------------------------------
MMLU_ROW = {"question_id": 70, "question": "Q?", "options": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
            "answer": "I", "answer_index": 8, "category": "business"}


def test_mcq_right_wrong_and_unparsed():
    it = mmlu_pro_item(MMLU_ROW, 0)
    b = BENCHES["mmlu_pro"]
    ok = score(b, it, R("Some thinking.\n**Answer: I**"))
    assert ok["parsed"] == "I" and ok["score"] == 1.0
    bad = score(b, it, R("Answer: (C) because ..."))
    assert bad["parsed"] == "C" and bad["score"] == 0.0
    none = score(b, it, R("I am not sure."))
    assert none["parsed"] is None and none["parse_fail"] and none["score"] == 0.0


def test_mcq_letter_fallbacks():
    assert mcq_letter("so \\boxed{\\text{B}}", 4) == "B"
    assert mcq_letter("The answer is (D).", 4) == "D"
    assert mcq_letter("Cevap: C", 4) == "C"
    assert mcq_letter("Answer: J", 4) is None  # J is not an option of a 4-choice question


# ---- math --------------------------------------------------------------------------------------------------------
def test_gsm8k_numeric():
    it = gsm8k_item({"question": "Q", "answer": "work\n#### 1,234"}, 5)
    assert it.gold == "1234" and it.id == "test-5"
    b = BENCHES["gsm8k"]
    ok = score(b, it, R("... \\boxed{1,234}"))
    assert ok["parsed"] == 1234.0 and ok["score"] == 1.0
    bad = score(b, it, R("\\boxed{1235}"))
    assert bad["parsed"] == 1235.0 and bad["score"] == 0.0
    dollars = score(b, it, R("\\boxed{\\$1234.00}"))
    assert dollars["score"] == 1.0
    fallback = score(b, it, R("The total is 1234 dollars."))
    assert fallback["fallback"] and fallback["score"] == 1.0


def test_math500_symbolic():
    it = math500_item({"problem": "P", "answer": "\\left( 3, \\frac{\\pi}{2} \\right)", "unique_id": "t/1",
                       "level": "2", "subject": "Precalculus"}, 0)
    b = BENCHES["math500"]
    ok = score(b, it, R("so \\boxed{(3, \\frac{\\pi}{2})}"))
    assert ok["parsed"] == "(3, \\frac{\\pi}{2})" and ok["score"] == 1.0
    bad = score(b, it, R("\\boxed{(3, \\pi)}"))
    assert bad["parsed"] and bad["score"] == 0.0
    frac = math500_item({"problem": "P", "answer": "\\frac{1}{2}", "unique_id": "t/2"}, 0)
    assert score(b, frac, R("\\boxed{0.5}"))["score"] == 1.0
    assert score(b, frac, R("\\boxed{\\dfrac12}"))["score"] == 1.0
    assert last_boxed("a \\boxed{x^{2}} b \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


# ---- IFEval --------------------------------------------------------------------------------------------------------
def test_ifeval_official_checkers():
    row = {"key": 1, "prompt": "Write about cats. Do not use any commas. Answer in all lowercase letters.",
           "instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase"],
           "kwargs": [{}, {}]}
    it = ifeval_item(row, 0)
    b = BENCHES["ifeval"]
    ok = score(b, it, R("cats are small and soft. they sleep a lot."))
    assert ok["inst_strict"] == [True, True] and ok["score"] == 1.0
    bad = score(b, it, R("Cats are small, soft and sleepy."))
    assert bad["inst_strict"] == [False, False] and bad["score"] == 0.0


def test_ifeval_kwargs_and_loose():
    row = {"key": 2, "prompt": "List things. Use exactly 2 bullet points.",
           "instruction_id_list": ["detectable_format:number_bullet_lists"],
           "kwargs": [{"num_bullets": 2, "num_words": None}]}
    it = ifeval_item(row, 0)
    b = BENCHES["ifeval"]
    assert score(b, it, R("* one\n* two"))["score"] == 1.0
    assert score(b, it, R("* one\n* two\n* three"))["score"] == 0.0
    # loose accepts the answer once a preamble line is dropped; strict does not
    row2 = {"key": 3, "prompt": "Wrap your entire response with double quotation marks.",
            "instruction_id_list": ["startend:quotation"], "kwargs": [{}]}
    r = score(b, ifeval_item(row2, 0), R('Sure:\n"hello there"'))
    assert r["prompt_strict"] == 0.0 and r["prompt_loose"] == 1.0


# ---- BFCL -----------------------------------------------------------------------------------------------------------
SIMPLE = {"id": "simple_1", "question": [[{"role": "user", "content": "Factorial of 5"}]],
          "function": [{"name": "math.factorial", "description": "d", "parameters": {
              "type": "dict", "properties": {"number": {"type": "integer"}, "exact": {"type": "boolean"}},
              "required": ["number"]}}]}
SIMPLE_GT = {"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [5], "exact": ["", True]}}]}
PARALLEL = {"id": "parallel_0", "question": [[{"role": "user", "content": "play"}]],
            "function": [{"name": "spotify.play", "description": "d", "parameters": {
                "type": "dict", "properties": {"artist": {"type": "string"}, "duration": {"type": "integer"}},
                "required": ["artist", "duration"]}}]}
PARALLEL_GT = {"id": "parallel_0", "ground_truth": [
    {"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
    {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}}]}


def test_bfcl_schema_and_names():
    it = bfcl_item(SIMPLE, SIMPLE_GT, "simple")
    fn = it.tools[0]["function"]
    assert fn["name"] == "math_factorial" and fn["parameters"]["type"] == "object"
    assert it.gold["name_map"] == {"math_factorial": "math.factorial"}


def test_bfcl_simple():
    it = bfcl_item(SIMPLE, SIMPLE_GT, "simple")
    b = BENCHES["bfcl"]
    ok = score(b, it, R(tool_calls=[{"name": "math_factorial", "arguments": '{"number": 5}'}]))
    assert ok["n_calls"] == 1 and ok["score"] == 1.0
    wrong_val = score(b, it, R(tool_calls=[{"name": "math_factorial", "arguments": '{"number": 6}'}]))
    assert wrong_val["n_calls"] == 1 and wrong_val["score"] == 0.0
    extra = score(b, it, R(tool_calls=[{"name": "math_factorial", "arguments": '{"number": 5, "foo": 1}'}]))
    assert extra["n_calls"] == 1 and extra["score"] == 0.0
    coerced = score(b, it, R(tool_calls=[{"name": "math_factorial", "arguments": '{"number": "5"}'}]))
    assert coerced["coerced"] == 1 and coerced["score"] == 1.0
    nocall = score(b, it, R("The factorial of 5 is 120."))
    assert nocall["n_calls"] == 0 and nocall["parse_fail"] and nocall["score"] == 0.0


def test_bfcl_atem_fallback():
    it = bfcl_item(SIMPLE, SIMPLE_GT, "simple")
    text = ('to=math_factorial\n<atem:function_calls>\n<atem:invoke name="math_factorial">\n'
            '<atem:parameter name="number">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
    assert parse_atem(text) == [{"name": "math_factorial", "arguments": {"number": "5"}}]
    r = score(BENCHES["bfcl"], it, R(text))
    assert r["atem_fallback"] and r["n_calls"] == 1 and r["score"] == 1.0


def test_bfcl_parallel_any_order():
    it = bfcl_item(PARALLEL, PARALLEL_GT, "parallel")
    b = BENCHES["bfcl"]
    calls = [{"name": "spotify_play", "arguments": '{"artist": "maroon 5", "duration": 15}'},
             {"name": "spotify_play", "arguments": '{"artist": "Taylor Swift", "duration": 20}'}]
    ok = score(b, it, R(tool_calls=calls))
    assert ok["n_calls"] == 2 and ok["score"] == 1.0
    one = score(b, it, R(tool_calls=calls[:1]))
    assert one["n_calls"] == 1 and one["score"] == 0.0


def test_bfcl_irrelevance():
    row = dict(SIMPLE, id="irrelevance_0")
    it = bfcl_item(row, None, "irrelevance")
    b = BENCHES["bfcl"]
    assert score(b, it, R("No tool can do this."))["score"] == 1.0
    called = score(b, it, R(tool_calls=[{"name": "math_factorial", "arguments": '{"number": 1}'}]))
    assert called["n_calls"] == 1 and called["score"] == 0.0


def test_bfcl_list_of_dicts_and_empty_list_params():
    row = {"id": "simple_96", "question": [[{"role": "user", "content": "q"}]], "function": [{
        "name": "database.query", "description": "d", "parameters": {"type": "dict", "properties": {
            "table": {"type": "string"},
            "conditions": {"type": "array", "items": {"type": "dict", "properties": {
                "field": {"type": "string"}, "operation": {"type": "string"}, "value": {"type": "string"}}}},
            "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["table", "conditions"]}}]}
    gt = {"id": "simple_96", "ground_truth": [{"database.query": {"table": ["user"], "tags": [], "conditions": [[
        {"field": ["age"], "operation": [">"], "value": ["25"]},
        {"field": ["job"], "operation": ["="], "value": ["engineer"]}]]}}]}
    it = bfcl_item(row, gt, "simple")
    b = BENCHES["bfcl"]
    good = [{"field": "age", "operation": ">", "value": "25"}, {"field": "job", "operation": "=", "value": "engineer"}]
    ok = score(b, it, R(tool_calls=[{"name": "database_query",
                                     "arguments": json.dumps({"table": "user", "conditions": good})}]))
    assert ok["n_calls"] == 1 and ok["score"] == 1.0
    swapped = score(b, it, R(tool_calls=[{"name": "database_query",
                                          "arguments": json.dumps({"table": "user", "conditions": good[::-1]})}]))
    assert swapped["n_calls"] == 1 and swapped["score"] == 0.0  # BFCL compares lists in order
    filled = score(b, it, R(tool_calls=[{"name": "database_query", "arguments": json.dumps(
        {"table": "user", "conditions": good, "tags": ["x"]})}]))
    assert filled["n_calls"] == 1 and filled["score"] == 0.0


# ---- VQA -------------------------------------------------------------------------------------------------------------
def test_relaxed_and_anls():
    assert relaxed_match("10.4", "10") and not relaxed_match("10.6", "10")
    assert relaxed_match("Yes", "yes") and not relaxed_match("no", "yes")
    assert anls("0.28", ["0.28"]) == 1.0
    assert 0.5 < anls("itc limited", ["ITC Limited."]) < 1.0
    assert anls("totally different", ["0.28"]) == 0.0
    it = Item("chartqa", "x", user("q"), gold=["14"])
    r = score(BENCHES["chartqa"], it, R("Counting bars.\nAnswer: 14"))
    assert r["parsed"] == "14" and r["score"] == 1.0
    wrong = score(BENCHES["chartqa"], it, R("Answer: 16"))
    assert wrong["parsed"] == "16" and wrong["score"] == 0.0


# ---- flags -------------------------------------------------------------------------------------------------------------
def test_flags_truncation_leak_empty():
    it = gsm8k_item({"question": "Q", "answer": "#### 3"}, 0)
    b = BENCHES["gsm8k"]
    r = score(b, it, R("", finish="length"))
    assert r["truncated"] and r["empty_content"] and r["score"] == 0.0
    leak = score(b, it, R("<|start|>assistant to=self<|message|>hmm \\boxed{3}"))
    assert leak["leak"] and leak["score"] == 1.0
