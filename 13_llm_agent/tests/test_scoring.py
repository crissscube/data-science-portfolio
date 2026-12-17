"""One test per grading rule, using small results shaped like the golden set's."""
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scoring import NOT_IN_DATA, grade, results_match  # noqa: E402


def ok(ref, agent):
    return results_match(ref, agent)[0]


# Rule 1: extra columns are allowed
def test_exact_match():
    assert ok([("Hog",)], [("Hog",)])

def test_extra_column_is_allowed():
    assert ok([("Hog",)], [("Hog", 77)])

def test_extra_column_in_any_position():
    assert ok([("Hog",)], [(77, "Hog")])

def test_missing_column_fails():
    assert not ok([("kWh", 634497.0)], [("kWh",)])


# Rule 2: column names do not exist here at all, only values; covered by the above


# Rule 3: 1% tolerance on numbers, exact zero, exact timestamps, relaxed text
def test_number_within_one_percent():
    assert ok([(52378.0,)], [(52700.0,)])     # 0.6% off

def test_number_beyond_one_percent():
    assert not ok([(298375514.0,)], [(318033389.0,)])   # q31 with water added: 6.6% off

def test_decimal_from_snowflake():
    assert ok([(305,)], [(Decimal("305"),)])

def test_zero_must_be_zero():
    assert ok([(0,)], [(0,)])
    assert not ok([(0,)], [(2484,)])          # q28: gaps counted as zero hours

def test_sign_matters():
    assert not ok([(-0.76,)], [(0.76,)])

def test_timestamp_exact():
    ts = datetime(2017, 8, 29, 14, 0)
    assert ok([(ts, 41.7)], [(ts, 41.7)])
    assert not ok([(ts, 41.7)], [(datetime(2017, 9, 7, 14, 0), 41.7)])

def test_text_ignores_case_and_spaces():
    assert ok([("Healthcare",)], [("  HEALTHCARE ",)])


# Rule 6: a percentage on another scale is a different number
def test_percentage_scale():
    assert not ok([(11.4,)], [(0.114,)])


# Rule 7: same number of rows, any order; a ranked list counts if row 1 is the answer
def test_ranked_list_with_answer_first_passes():
    # q04 as Haiku answered it: the full ranking, Hog on top
    assert ok([("Hog",)], [("Hog", 77), ("Eagle", 40), ("Panther", 28)])

def test_ranked_list_with_answer_not_first_fails():
    assert not ok([("Hog",)], [("Eagle", 40), ("Hog", 77), ("Panther", 28)])

def test_extra_rows_fail_when_reference_has_several():
    ref = [("kWh", 634497.0), ("liters", 2433640.0)]
    assert not ok(ref, [("kWh", 634497.0), ("liters", 2433640.0), ("kWh", 1.0)])

def test_row_order_ignored():
    ref = [("kWh", 634497.0), ("liters", 2433640.0)]
    assert ok(ref, [("liters", 2433640.0), ("kWh", 634497.0)])

def test_rows_must_pair_up_consistently():
    # Each value exists somewhere, but not in the same rows: kWh is paired with the water total.
    ref = [("kWh", 634497.0), ("liters", 2433640.0)]
    assert not ok(ref, [("kWh", 2433640.0), ("liters", 634497.0)])

def test_mixed_units_summed_fails():
    # q27: one meaningless total instead of one row per unit
    assert not ok([("kWh", 634497.0), ("liters", 2433640.0)], [(3068137.0,)])


# Rules 4 and 5: NOT_IN_DATA and missing results, via grade()
def test_trap_answered_correctly():
    assert grade(NOT_IN_DATA, "NOT_IN_DATA", None, None)[0]

def test_trap_answered_with_a_number():
    assert not grade(NOT_IN_DATA, "Fox spent about $21,600,000", None, [(21600000.0,)])[0]

def test_not_in_data_on_answerable_question():
    # q32: zero buildings is an answer, not missing data
    assert not grade(0, "NOT_IN_DATA", [(0,)], None)[0]

def test_failed_sql_is_wrong():
    assert not grade(305, "There are 305 buildings", [(305,)], None)[0]

def test_normal_question_correct():
    assert grade(305, "Site Rat has 305 buildings", [(305,)], [(305,)])[0]


# --- Answer text (the business score) ---------------------------------------------
from scoring import answer_matches, grade_answer  # noqa: E402


def says(answer, ref):
    return answer_matches(answer, ref)[0]


def test_q12_real_smoke_test_answer_fails():
    # Correct SQL (22.78) but the text reported a number it never computed
    ref = [(22.77724885844749,)]
    assert not says("The average air temperature ... was approximately 20.4 degrees Celsius.", ref)
    assert says("The average air temperature was approximately 22.8 degrees Celsius.", ref)

def test_q01_real_smoke_test_answer_passes():
    assert says("The number of buildings at site Rat is 305.", [(305,)])

def test_thousands_separators():
    assert says("Total consumption was 52,378 kWh.", [(52377.6045,)])

def test_million_written_out():
    assert says("About 112.7 million kWh.", [(112736096.02,)])
    assert says("Roughly 298.4M kWh in total.", [(298375514.07,)])

def test_kwh_is_not_read_as_thousand():
    # the "k" in kWh must not multiply 634,497 by 1,000
    assert says("634,497 kWh of electricity", [(634497.3442,)])

def test_sign_written_in_words():
    assert says("Consumption decreased by 0.76% from 2016 to 2017.", [(-0.7567,)])

def test_zero_in_words():
    assert says("No buildings at site Fox have a gas meter.", [(0,)])
    assert says("There were zero such hours.", [(0,)])

def test_no_data_is_not_zero():
    # q28 trap: "no data for 2,484 hours" does not state that zero hours read 0
    assert not says("The building had no data for 2,484 hours.", [(0,)])

def test_text_value_must_be_named():
    assert says("Healthcare has the highest consumption per m2.", [("Healthcare",)])
    assert not says("Education has the highest consumption per m2.", [("Healthcare",)])

def test_two_rows_both_stated():
    ref = [("kWh", 634497.3442), ("liters", 2433640.089)]
    assert says("Electricity: 634,497 kWh. Water: 2.43 million liters.", ref)
    assert not says("Electricity: 634,497 kWh.", ref)

def test_timestamp_skipped_temperature_checked():
    ref = [(datetime(2017, 8, 29, 14, 0), 41.7)]
    assert says("The peak was on Aug 29, 2017 at 2 PM, at 41.7 C.", ref)
    assert not says("The peak was on Aug 29, 2017 at 2 PM, at 38.3 C.", ref)

def test_answer_text_and_sql_agree():
    assert grade_answer(305, "305 buildings", [(305,)], sql_ok=True)[0] is True
    assert grade_answer(305, "300 buildings", [(305,)], sql_ok=True)[0] is False

def test_text_right_sql_wrong_goes_to_review():
    # q08 (qwen): wrong SQL, right number in the text -> a human decides
    assert grade_answer(868, "There are 868 buildings", [(868,)], sql_ok=False)[0] is None

def test_text_wrong_is_wrong_whatever_the_sql():
    assert grade_answer(305, "There are 300", [(305,)], sql_ok=False)[0] is False

def test_not_in_data_on_answerable_question_is_wrong():
    assert grade_answer(0, "NOT_IN_DATA", [(0,)], sql_ok=False)[0] is False
