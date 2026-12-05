import tempfile
from pathlib import Path

import numpy as np
import pytest

from deck.builder import ParamSpec, make_deck


def test_make_deck_formats_parameters_and_sets_shutin():
    with tempfile.TemporaryDirectory() as tmp:
        template = Path(tmp) / "template.dat"
        template.write_text(
            "*INUNIT *SI\n"
            "*OPERATE *MAX *STG 1.0E+06\n"
            "*OPERATE *MAX *BHP 30000.0\n"
            "DATE 2001 01 01\n"
            "*STOP\n",
            encoding="ascii",
        )
        out = Path(tmp) / "test.dat"

        make_deck(
            template,
            out,
            params={"stg_rate": 5e5, "bhp": 35000},
            shutin_year=2001,
        )

        text = out.read_text(encoding="ascii")
        assert "5.000000E+05" in text
        assert "35000.000" in text
        assert "*SHUTIN 1" in text


def test_default_param_spec_formatter():
    spec = next(
        spec
        for spec in __import__("deck.builder", fromlist=["DEFAULT_SPECS"]).DEFAULT_SPECS
        if spec.name == "stg_rate"
    )
    assert spec.formatter(500000.0) == "5.000000E+05"
