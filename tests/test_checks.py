"""Tests for the deterministic checks. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import pytest

from agentreplay.checks import (answer_names, check_answer_format, is_noop, normalize_code,
                                value_in_output, whole_task)

# ---- no-op guard -------------------------------------------------------------------------------

ORIGINAL = """import pandas as pd
df = pd.read_csv('t.csv')
# keep TMAX and TMIN
filtered = df[df['obs_type'].isin(['TMAX', 'TMIN'])]
print(filtered.head())
"""


def test_noop_ignores_comments_blank_lines_and_prints():
    repaired = """import pandas as pd

# Load the dataset
df = pd.read_csv("t.csv")   # same file
filtered = df[df['obs_type'].isin(['TMAX', 'TMIN'])]  # same filter
print("Filtered:")
print(filtered.head())
print(
    filtered['obs_type'].unique()
)
"""
    assert is_noop(ORIGINAL, repaired)


def test_changed_computation_is_not_noop():
    assert not is_noop(ORIGINAL, ORIGINAL.replace("'TMIN'", "'TMIN', 'PRCP'"))
    assert not is_noop(ORIGINAL, ORIGINAL + "df.columns = df.columns.str.strip()\n")
    assert not is_noop(None, ORIGINAL)


def test_prints_inside_blocks_are_dropped():
    a = "for c in cols:\n    x = c.strip()\n    print(x)\n"
    b = "for c in cols:\n    x = c.strip()\n"
    assert is_noop(a, b)
    assert normalize_code("if ok:\n    print(1)\n") == "if ok:\n    pass"


def test_noop_fallback_for_code_that_does_not_parse():
    a = "x = (1\nprint(x)\n"
    assert is_noop(a, "# comment\nx = (1\n\nprint('x is', x)\n")
    assert not is_noop(a, "x = (2\n")


# ---- whole-task flag ---------------------------------------------------------------------------

def replayed(final, outputs, codes):
    steps = [{"step": i, "output": o, "code": c} for i, (o, c) in enumerate(zip(outputs, codes))]
    return {"final_answer": final, "stop_reason": "answered", "steps": steps}


def test_whole_task_when_repaired_step_prints_the_answer_and_worker_stops():
    r = replayed("@mean[68.0] @n[3]", ["(3, 1)", "mean 68.0\nn = 3"], ["a", "b"])
    assert whole_task(r, 1)


def test_not_whole_task_when_worker_runs_more_code_or_value_missing():
    assert not whole_task(replayed("@mean[68.0]", ["mean 68.0", "68.0"], ["b", "c"]), 0)
    assert whole_task(replayed("@mean[68.0]", ["mean 68.0", ""], ["b", None]), 0)  # a nudge is not code
    assert not whole_task(replayed("@mean[68.0] @n[4]", ["mean 68.0 n 3"], ["b"]), 0)
    assert not whole_task(replayed(None, ["mean 68.0"], ["b"]), 0)


def test_value_in_output_matches_numbers_at_answer_precision():
    assert value_in_output("58.64", "Median TMAX: 58.6412")
    assert value_in_output('"58.64"', "58.64")
    assert value_in_output("Kuwait", "outliers: ['Kuwait']")
    assert not value_in_output("58.65", "58.64")


# ---- answer format -----------------------------------------------------------------------------

DOUBLED = ('@@median_tmax["median_TMAX"]\n@median_tmin["median_TMIN"]\n@range_tmax["range_TMAX"]\n'
           '@range_tmin["range_TMIN"]\n\nwhere "median_TMAX" and "median_TMIN" are numbers')
SIMPLE = '@mean_volume[mean value]\n@std_volume[standard deviation value]\nwhere "mean value" is a number'


def test_template_names_with_doubled_at_and_prose():
    assert answer_names(DOUBLED) == ["median_tmax", "median_tmin", "range_tmax", "range_tmin"]
    assert answer_names(SIMPLE) == ["mean_volume", "std_volume"]
    assert answer_names("Give the answer as a number.") == []


def test_valid_answers_pass():
    assert check_answer_format("@mean_volume[12.50] @std_volume[3.10]", SIMPLE) == []
    assert check_answer_format("FINAL: @mean_volume[ 12.5 ]\n@std_volume[3.1]", SIMPLE) == []
    assert check_answer_format("@x[{'a': 1, 'b': 2}]", "@x[{'a':val_1, 'b':val_2}]") == []
    assert check_answer_format("anything", "Give the answer as a number.") == []


def test_doubled_at_copied_from_template_passes():
    ok = "@@median_tmax[58.64]\n@median_tmin[0.00]\n@range_tmax[125.82]\n@range_tmin[0.00]"
    assert check_answer_format(ok, DOUBLED) == []


def test_quoted_values_fail():
    bad = '@@median_tmax["58.64"]\n@median_tmin["0.00"]\n@range_tmax["125.82"]\n@range_tmin[0.00]'
    problems = check_answer_format(bad, DOUBLED)
    assert len(problems) == 3 and all("quoted" in p for p in problems)
    assert "quoted" in check_answer_format("@outlier_countries['Kuwait', 'Saudi Arabia']",
                                           "@outlier_countries[list_of_strings]")[0]


def test_missing_names_fail():
    assert check_answer_format("@111[111]", "@number_of_outliers[number_of_outliers]") == \
        ["@number_of_outliers is missing"]
    assert check_answer_format("@mean_volume[1]", SIMPLE) == ["@std_volume is missing"]


def test_missing_brackets_fail():
    fmt = "@neg_length_corr[a]\n@neu_length_corr[b]"
    problems = check_answer_format("@neg_length_corr[-0.10] @neu_length_corr0.42", fmt)
    assert problems == ["@neu_length_corr has no [value] in square brackets"]
    assert "square brackets" in check_answer_format("@missing_values_per_column{'A': 0}",
                                                    "@missing_values_per_column[{'A':val_1}]")[0]


def test_repeated_names_fail_but_empty_values_pass():
    assert check_answer_format("@mean_volume[1] @mean_volume[2] @std_volume[3]", SIMPLE) == \
        ["@mean_volume appears 2 times"]
    # Some DABench gold answers are empty (e.g. no outliers), so [] is a valid value.
    assert check_answer_format("@mean_volume[] @std_volume[3]", SIMPLE) == []


def test_value_run_into_the_name_is_not_a_longer_template_name():
    fmt = "@corr[a] @corr2[b]"
    assert check_answer_format("@corr[0.1] @corr2[0.2]", fmt) == []
    assert check_answer_format("@corr0.1 @corr2[0.2]", fmt) == ["@corr has no [value] in square brackets"]


@pytest.mark.parametrize("answer", [None, ""])
def test_no_answer_lists_every_name(answer):
    assert check_answer_format(answer, SIMPLE) == ["@mean_volume is missing", "@std_volume is missing"]


# ---- routing: format-only failure or not --------------------------------------------------------

from agentreplay.checks import answer_values, format_only_failure  # noqa: E402

MEANS = "@mean_age[mean_age]\n@mean_sex[mean_sex]\n@mean_bmi[mean_bmi]\n@mean_children[mean_children]"
PRINTED = "age 0.461\nsex 0.505\nbmi 0.3956\nchildren 0.219\nnumber of outliers: 111\nKuwait\nSaudi Arabia"


def test_values_read_from_malformed_answers():
    assert answer_values("@111[111]", "@number_of_outliers[n]") == ["111", "111"]
    assert answer_values("@neg_corr-0.10@neu_corr0.42", "@neg_corr[a] @neu_corr[b]") == ["-0.10", "0.42"]
    assert answer_values("{'age': 0.461, 'bmi': 0.3956}", MEANS) == ["0.461", "0.3956"]  # keys aren't values
    assert answer_values("@c['Kuwait', 'Saudi Arabia']", "@c[list]") == ["Kuwait", "Saudi Arabia"]
    assert answer_values("@c[Kuwait, Saudi Arabia", "@c[list]") == []  # no closing bracket, no quotes
    assert answer_values('@name["station_name"] @count[0]', '@name["station_name"] @count[n]') == ["station_name", "0"]


def test_route_28_like_missing_values_goes_to_code():
    # Every value written was printed, but two of the four names have no value at all.
    answer = "{'age': 0.461, 'bmi': 0.3956}"
    assert check_answer_format(answer, MEANS) and not format_only_failure(answer, MEANS, PRINTED)


def test_route_447_like_printed_value_goes_to_final():
    fmt = "@number_of_outliers[number_of_outliers]"
    assert format_only_failure("@111[111]", fmt, PRINTED)
    assert format_only_failure("@c['Kuwait', 'Saudi Arabia']", "@c[list_of_strings]", PRINTED)
    assert format_only_failure("{'age': 0.461, 'sex': 0.505, 'bmi': 0.3956, 'children': 0.219}", MEANS, PRINTED)


def test_route_760_like_placeholder_not_printed_goes_to_code():
    fmt = '@most_missing_station_name["station_name"]\n@most_missing_station_count[num_missing_obs]'
    answer = '@most_missing_station_name["station_name"] @most_missing_station_count[0]'
    assert check_answer_format(answer, fmt)
    assert not format_only_failure(answer, fmt, "Columns: ['station', 'datetime']\nmissing: 0")


def test_route_needs_a_format_failure_and_an_answer():
    assert not format_only_failure("@number_of_outliers[111]", "@number_of_outliers[n]", PRINTED)  # well formed
    assert not format_only_failure(None, "@number_of_outliers[n]", PRINTED)
    assert not format_only_failure("@111[112]", "@number_of_outliers[n]", PRINTED)  # 112 never printed


# ---- format_route: the routing decision on any answer -------------------------------------------

from agentreplay.checks import format_route  # noqa: E402

ROUTE_TASK = {"format": "@number_of_outliers[number_of_outliers]"}
ROUTE_TRACE = {"steps": [{"step": 0, "output": "number of outliers: 111"}, {"step": 1, "output": None}],
               "final_answer": "@number_of_outliers[5]"}


@pytest.mark.parametrize("answer, route, reason", [
    ("@111[111]", "format_check", "format_only"),            # 447-like: printed value, broken line
    ("@111[112]", "diagnosis", "not_format_only"),           # 112 was never printed
    ("@number_of_outliers[111]", "diagnosis", "well_formed"),
    (None, "diagnosis", "no_answer"),
])
def test_format_route_cases(answer, route, reason):
    d = format_route(ROUTE_TASK, ROUTE_TRACE, answer)
    assert (d["route"], d["reason"]) == (route, reason)
    assert bool(d["problems"]) == (reason in ("format_only", "not_format_only"))


def test_format_route_checks_the_given_answer_not_the_traces():
    # The trace's own answer is well formed; a baseline's malformed answer on the same steps routes to FINAL.
    assert format_route(ROUTE_TASK, ROUTE_TRACE, "@111[111]")["route"] == "format_check"
