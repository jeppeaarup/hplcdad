import re
from datetime import datetime

import numpy as np
import pytest

from hplcdad import DADMeta, DADRun, DADSequence


def make_run(name, sequence, method=None, when=datetime(2026, 10, 21, 14, 3), number=None):
    meta = DADMeta(
        sample_name=name,
        sequence=sequence,
        injection_datetime=when,
        injection_number=number,
        method=method,
    )
    return DADRun(np.array([0.0, 1.0]), np.array([200.0, 202.0]), np.zeros((2, 2)), meta)


@pytest.fixture
def seq():
    return DADSequence([
        make_run("Brew 1", "Spike 2026-10", "Bitter_acids", number=1),
        make_run("QC", "Spike 2026-10", "Bitter_acids", number=2),
        make_run("QC", "Calibration", "Phenolics", datetime(2026, 11, 3, 9, 0), number=12),
        make_run("Brew 2", "Calibration", None, number=None),
        make_run("Pre-QC", "Spike 2026-10", "Bitter_acids", number=13),
    ])


def test_string_match_searches_sample_name(seq):
    assert seq.filter(match="QC").names == ["QC", "QC", "Pre-QC"]
    assert seq.filter(match=r"^QC$").names == ["QC", "QC"]
    # "Spike" is only in the sequence field, so a string match does not see it.
    assert len(seq.filter(match="Spike")) == 0


def test_dict_match_on_sequence(seq):
    assert seq.filter(match={"sequence": r"^Spike"}).names == ["Brew 1", "QC", "Pre-QC"]


def test_dict_with_several_fields_needs_all(seq):
    picked = seq.filter(match={"sequence": r"^Spike", "sample_name": r"^Brew"})
    assert picked.names == ["Brew 1"]


def test_dict_combines_with_exact_fields_and_predicate(seq):
    picked = seq.filter(match={"sequence": r"Spike|Calib"}, sample_name="QC")
    assert [r.meta.sequence for r in picked] == ["Spike 2026-10", "Calibration"]
    picked = seq.filter(
        lambda run: run.meta.injection_number == 2, match={"method": r"^Bitter"}
    )
    assert picked.names == ["QC"]


def test_none_field_never_matches(seq):
    # Brew 2 has method None; even a match-anything pattern leaves it out.
    assert "Brew 2" not in seq.filter(match={"method": r".*"}).names
    assert len(seq.filter(match={"method": r".*"})) == 4


def test_non_text_fields_match_their_text_form(seq):
    assert seq.filter(match={"injection_datetime": r"^2026-11"}).names == ["QC"]
    assert seq.filter(match={"injection_number": r"^1\d$"}).names == ["QC", "Pre-QC"]


def test_unknown_field_is_refused(seq):
    with pytest.raises(ValueError, match="Unknown metadata field 'sequnce'"):
        seq.filter(match={"sequnce": "Spike"})


def test_invalid_regex_is_refused(seq):
    with pytest.raises(re.error):
        seq.filter(match={"sequence": "Spike("})


def test_wrong_match_type_is_refused(seq):
    with pytest.raises(TypeError, match="str .* or a dict"):
        seq.filter(match=["Spike"])


def test_no_conditions_keeps_everything(seq):
    assert seq.filter().names == seq.names
