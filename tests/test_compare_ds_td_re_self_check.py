# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the self-check that ``compare_ds_td_re.py`` otherwise runs only on ``--verify``.

It compares the published comparison's quadrature, crossing and spread
calculations with scipy and with simulated children.
"""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "compare_ds_td_re.py"


def test_the_comparison_calculations_match_their_reference_values(capsys):
    spec = importlib.util.spec_from_file_location("compare_ds_td_re_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._verify()
    assert "self-check OK" in capsys.readouterr().out
