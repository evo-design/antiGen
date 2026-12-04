"""The emergence grid's column headers, which are an AXIS and not decoration.

`sc2_results` panels G/H/L plot these headers as "Date (t, years into pandemic)" and
panel L filters on `x >= 2` meaning "from two years in". So a header that does not
carry the real t mislabels the axis and silently redefines that filter.
"""
import datetime

import pytest

from antiGen.eval import PANDEMIC_START, emergence_step_labels


def test_undated_grid_keeps_the_index_convention():
    """The published arm reads pssms/<variant>/time_<t>.csv, which IS 0.1-year spaced.

    Every published emergence CSV was written with this convention, so it has to stay
    bit-identical or re-running the published arm would move its headers.
    """
    assert emergence_step_labels(4) == ["t_0.1", "t_0.2", "t_0.3", "t_0.4"]
    assert emergence_step_labels(60)[-1] == "t_6.0"


def test_dated_grid_labels_itself_from_its_dates():
    """The revised arm's grid is QUARTERLY, so the index convention is wrong by 2.5x."""
    dates = ["2021-01-01", "2021-04-01", "2026-01-01"]
    got = emergence_step_labels(3, dates)
    origin = datetime.date.fromisoformat(PANDEMIC_START)
    for lab, d in zip(got, dates):
        want = (datetime.date.fromisoformat(d) - origin).days / 365.25
        assert float(lab[2:]) == pytest.approx(want, abs=5e-5)
    # The bug this replaces: 21 quarterly steps came out as t_0.1 .. t_2.1, so the
    # five-year span read as 2.1 years and panel L's `x >= 2` kept two points.
    assert float(got[-1][2:]) > 6.0


def test_a_date_object_and_its_iso_string_agree():
    """load_counts_series may hand back either; the labeller must not care."""
    iso, obj = "2023-07-01", datetime.date(2023, 7, 1)
    assert emergence_step_labels(1, [iso]) == emergence_step_labels(1, [obj])


def test_a_length_mismatch_is_refused_rather_than_zipped_short():
    """zip() would silently truncate and slide every curve; this must raise."""
    with pytest.raises(ValueError, match="emergence step"):
        emergence_step_labels(3, ["2021-01-01", "2021-04-01"])


def test_the_origin_is_the_figure_s_own_constant():
    """fig2_sc2_benchmarks.R has PANDEMIC_START <- as.Date("2019-12-20").

    An emergence axis drawn against a different origin would not sit on the same
    ruler as the gating panel beside it.
    """
    assert PANDEMIC_START == "2019-12-20"
