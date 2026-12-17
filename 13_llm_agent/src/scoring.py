"""Grading rules for the golden set (execution accuracy).

The agent's SQL is not compared as text: many different queries are correct.
Instead, its result is compared with the result of the reference SQL.

Rules (agreed while building the golden set):
1. Extra columns are allowed: every reference column must appear somewhere in
   the agent's result, but the agent may return more (e.g. "Hog, 77" for "Hog").
2. Column names are ignored; only values are compared.
3. Numbers match within 1% (relative); 0 must be exactly 0. Dates and
   timestamps must match exactly. Text ignores case and surrounding spaces.
4. NOT_IN_DATA is correct only on the questions that expect it, and wrong on
   every other question.
5. If the agent's final SQL fails, the question is wrong (handled by the runner).
6. A percentage on another scale (0.114 instead of 11.4) is a different number.
7. The number of rows must match, row order ignored - with one exception: when
   the reference is a single row and the agent returned a ranked list, it counts
   if the FIRST row is the answer. (Revised after the first Claude run: Haiku
   returned full rankings with the right answer on top and stated it correctly;
   the strict rule failed 7 correct answers. A list whose first row is wrong
   still fails.)

Two scores per question:
- sql_ok:    the agent's SQL result matches the reference (rules 1-7).
- answer_ok: what a business user cares about - does the answer text state the
  reference values? Automatic when text and SQL agree:
      text right + SQL right  -> True
      text wrong              -> False
      text right + SQL wrong  -> None: needs human review, because the text
                                 check only sees that a value appears (on q16
                                 qwen wrote "Panther" while naming a building,
                                 not a site). Verdicts live in evals/reviews.yaml.
On NOT_IN_DATA questions both scores are the same.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal
from itertools import permutations

NOT_IN_DATA = "NOT_IN_DATA"
REL_TOL = 0.01   # rule 3: 1% relative tolerance
ABS_TOL = 1e-9   # only absorbs float noise, so an expected 0 must really be 0


def _normalize(value):
    """Bring a value from Snowflake (or from a test) to a comparable form."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        return float(value)
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    return str(value).strip().lower()


def values_equal(a, b) -> bool:
    a, b = _normalize(a), _normalize(b)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return a == b


def _rows_match(ref_rows, agent_rows, mapping) -> bool:
    """Check that every reference row has its own matching agent row.

    `mapping[j]` is the agent column used for reference column j. Row order is
    ignored, so each reference row may pair with any not-yet-used agent row.
    """
    unused = list(range(len(agent_rows)))
    for ref_row in ref_rows:
        for i in unused:
            if all(values_equal(ref_row[j], agent_rows[i][k]) for j, k in enumerate(mapping)):
                unused.remove(i)
                break
        else:
            return False
    return True


def results_match(ref_rows: list[tuple], agent_rows: list[tuple]) -> tuple[bool, str]:
    """Compare two query results under rules 1, 2, 3, 6 and 7.

    Returns (ok, reason); reason explains a failure in one short line.
    """
    if len(agent_rows) != len(ref_rows):
        # Rule 7 exception: a ranked list whose first row is the answer.
        if len(ref_rows) == 1 and len(agent_rows) > 1 and results_match(ref_rows, agent_rows[:1])[0]:
            return True, "ranked list, first row matches"
        return False, f"row count: expected {len(ref_rows)}, got {len(agent_rows)}"
    if not ref_rows:
        return True, "both empty"

    n_ref, n_agent = len(ref_rows[0]), len(agent_rows[0])
    if n_agent < n_ref:
        return False, f"missing columns: expected at least {n_ref}, got {n_agent}"

    # Try every way of assigning distinct agent columns to the reference columns.
    # Results here have only a few columns, so brute force is cheap and exact.
    for mapping in permutations(range(n_agent), n_ref):
        if _rows_match(ref_rows, agent_rows, mapping):
            return True, "match"
    return False, "values differ"


# --- Answer text ----------------------------------------------------------------
# A correct SQL is not enough: in the smoke test the agent submitted a correct
# query for q12 (22.78 C) but never ran it, and wrote "approximately 20.4 C" in
# its answer. A business user reads the text, so the text is graded too.

_NUMBER = re.compile(
    r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|[mbk](?![a-z]))?",
    re.IGNORECASE,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
# "no buildings" states zero; "no data" does not.
_ZERO_WORDS = re.compile(r"\b(zero|none)\b|\bno\s+(?!data\b)\w+", re.IGNORECASE)


def numbers_in(text: str) -> list[float]:
    """All numbers written in a text, with commas and 'million'/'M' handled."""
    out = []
    for digits, scale in _NUMBER.findall(text or ""):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        out.append(value * _SCALE.get(scale.lower(), 1.0) if scale else value)
    return out


def answer_matches(answer: str, ref_rows: list[tuple]) -> tuple[bool, str]:
    """Check that the answer text states every value of the reference result.

    - Numbers: some number in the text within 1%. Signs are compared as absolute
      values, because text states them in words ("decreased by 0.76%").
    - Zero: the digit 0, "zero", "none", or "no <something>" (but not "no data").
    - Text values: must appear in the answer, ignoring case.
    - Timestamps are skipped: "Aug 29, 2017 2 PM" and "2017-08-29 14:00" are the
      same moment, and parsing every format is fragile. Other columns still count.
    """
    found = numbers_in(answer)
    text = (answer or "").lower()
    for row in ref_rows:
        for value in row:
            v = _normalize(value)
            if isinstance(value, (date, datetime)) or v is None:
                continue
            if isinstance(v, float):
                if v == 0:
                    if 0.0 in found or _ZERO_WORDS.search(text):
                        continue
                    return False, "answer text does not state 0"
                if not any(math.isclose(abs(n), abs(v), rel_tol=REL_TOL) for n in found):
                    return False, f"answer text does not state {value}"
            elif str(v) not in text:
                return False, f"answer text does not mention '{value}'"
    return True, "answer text matches"


def grade(expected: object, answer: str, ref_rows: list[tuple] | None,
          agent_rows: list[tuple] | None) -> tuple[bool, str]:
    """Grade one question.

    expected   - the golden set's `expected` field (only NOT_IN_DATA matters here)
    answer     - the agent's final answer text
    ref_rows   - result of the reference SQL (None for NOT_IN_DATA questions)
    agent_rows - result of the agent's final SQL (None if it gave none or it failed)
    """
    said_not_in_data = NOT_IN_DATA in (answer or "")

    if expected == NOT_IN_DATA:                      # rule 4, trap side
        if said_not_in_data:
            return True, "correctly said NOT_IN_DATA"
        return False, "answered a question the data cannot answer"

    if said_not_in_data:                             # rule 4, other questions
        return False, "said NOT_IN_DATA on an answerable question"
    if agent_rows is None:                           # rule 5
        return False, "no usable SQL result"
    return results_match(ref_rows, agent_rows)


def grade_answer(expected: object, answer: str, ref_rows: list[tuple] | None,
                 sql_ok: bool) -> tuple[bool | None, str]:
    """The business score. Returns None when a human has to decide."""
    if expected == NOT_IN_DATA:
        return sql_ok, "same as SQL score on NOT_IN_DATA questions"
    if NOT_IN_DATA in (answer or ""):
        return False, "said NOT_IN_DATA on an answerable question"
    text_ok, reason = answer_matches(answer, ref_rows)
    if not text_ok:
        return False, reason
    if sql_ok:
        return True, "answer text matches"
    return None, "NEEDS REVIEW: text states the answer but the SQL result does not show it"
