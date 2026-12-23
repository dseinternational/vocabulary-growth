# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check that the one-off experiment scripts still import and say what they do.

``scripts/experiments/`` holds dated research records that nothing else runs, so
a change to a definition or a shared signature can break one unnoticed. These
tests import each script, build the definitions its arms name and check small
parts of the output, all without sampling.
"""

import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from vocab_growth import environment as env
from vocab_growth.models import definitions as D

EXPERIMENTS = Path(__file__).parents[1] / "scripts" / "experiments"
#: Scripts without a main guard run when imported, so they are not listed here.
GUARDED = sorted(
    path.stem
    for path in EXPERIMENTS.glob("*.py")
    if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8")
)


def _spec(name):
    return importlib.util.spec_from_file_location(
        f"{name}_experiment_under_test", EXPERIMENTS / f"{name}.py"
    )


@pytest.fixture
def load(monkeypatch):
    """Import one experiment by path, undoing its changes to ``sys`` afterwards."""

    def _load(name):
        spec = _spec(name)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    return _load


@pytest.fixture
def output_root(tmp_path):
    env.set_output_root(str(tmp_path))
    yield tmp_path
    env.set_output_root(None)


@pytest.mark.parametrize("name", GUARDED)
def test_the_experiment_imports(load, name):
    load(name)


# --- arm definitions ------------------------------------------------------------


@pytest.mark.parametrize(
    ("design", "baseline", "in_cells"),
    [
        ("within-cells", "within", True),
        ("population-cells", "population", True),
        ("within-marginal", "within", False),
        ("population-marginal", "population", False),
    ],
)
def test_the_sign_lag_designs_are_what_their_labels_say(
    load, design, baseline, in_cells
):
    definition = load("vg25_sign_lag_modes").definition_for(design)
    D.validate_model_definition(definition)
    assert (definition.sign_lag_baseline, definition.sign_lag_in_cells) == (
        baseline,
        in_cells,
    )


@pytest.mark.parametrize(("arm", "clamped"), [("baseline", False), ("clamped", True)])
def test_the_clamp_arms_build(load, arm, clamped):
    definition = load("clamp_arm").arm_definition(arm)
    D.validate_model_definition(definition)
    assert definition.clamp_mean_above_hi_anchor is clamped
    assert definition.config_name != D.VG01.config_name


def test_the_length_scale_arms_differ_only_in_the_length_scale(load):
    module = load("vg13_ell_arm")
    baseline, rescaled = (module.arm_definition(arm) for arm in module.ARMS)
    for definition in (baseline, rescaled):
        D.validate_model_definition(definition)
    assert baseline.ell_months_range != rescaled.ell_months_range
    assert baseline == dataclasses.replace(
        rescaled,
        ell_months_range=baseline.ell_months_range,
        config_name=baseline.config_name,
    )


@pytest.mark.parametrize("model", ["vg11", "vg12"])
def test_the_marginalisation_arms_build(load, model):
    module = load("marginal_arm")
    explicit = module.arm_definition(model, "explicit", 20)
    marginal = module.arm_definition(model, "marginal", 40)
    assert getattr(explicit, "singleton_marginalisation", None) is None
    assert marginal.singleton_marginalisation.n_nodes == 40


def test_the_sex_arms_state_whether_they_carry_sex(load):
    module = load("vg20_sex_arm")
    arms = {arm: module.arm_definition(arm, 0.5) for arm in module.ARMS}
    assert {arm: d.sex_effect_sigma for arm, d in arms.items()} == {
        "control": None,
        "sex": 0.5,
        "full": None,
    }


def test_the_cross_definition_arms_keep_their_own_directories(load):
    module = load("vg10_under_vg20_truth")
    source, target = module.source_definition(0.368), module.target_definition(0.368)
    D.validate_model_definition(source)
    D.validate_model_definition(target)
    assert source.config_name != D.VG20.config_name
    assert target.config_name != D.VG10.config_name


# --- the pinned-correlation simulation --------------------------------------------


def test_the_pinned_simulation_reaches_the_stored_fit_through_the_real_simulator(
    load, monkeypatch, output_root
):
    """Run ``simulate_replicate`` itself, so a changed call to the patched function fails."""
    from vocab_growth.recovery import simulate as sim

    module = load("vg10_under_vg20_truth")
    registered = D.MODEL_REGISTRY["vg20"]
    fit_dir = output_root / "models" / f"{registered.model_id}-{registered.config_name}"
    fit_dir.mkdir(parents=True)
    (fit_dir / "trace.nc").touch()

    class _Reached(Exception):
        pass

    received = {}

    def stored_truth(trace_path, free_rv_names, **kwargs):
        received.update(kwargs, trace_path=trace_path)
        posterior = xr.Dataset({"rho_uq_raw": (("chain", "draw"), [[0.9]])})
        return SimpleNamespace(
            tree=xr.DataTree.from_dict({"posterior": posterior}), provenance={}
        )

    def stop_after_truth(truth, model):
        received["truth"] = truth
        raise _Reached

    context = SimpleNamespace(model=SimpleNamespace(free_RVs=[]), analysis_df=[])
    monkeypatch.setattr(sim, "_prepared_context", lambda *a, **k: (context, None))
    monkeypatch.setattr(sim, "_current_source_data_hash", lambda: "data-hash")
    monkeypatch.setattr(sim, "truth_from_trace", stored_truth)
    monkeypatch.setattr(sim, "_with_deterministics", stop_after_truth)

    with pytest.raises(_Reached):
        module.simulate_pinned(1, 0.2, "test")

    assert received["trace_path"] == str(fit_dir / "trace.nc")
    assert received["definition"] == registered
    assert received["source_data_hash"] == "data-hash"
    pinned = received["truth"].tree["posterior"]["rho_uq_raw"]
    assert float(pinned.squeeze()) == pytest.approx(module.raw_for(0.2))


# --- ages past the reporting cap ---------------------------------------------------


def _capped_summary(prefixes, ages=(18, 24, 36, 48, 60, 72)):
    table = {"age_months": np.array(ages, dtype=float)}
    for prefix in prefixes:
        table[f"{prefix}_median"] = np.linspace(0.1, 0.9, len(ages))
        table[f"{prefix}_ci_lo"] = table[f"{prefix}_median"] - 0.05
        table[f"{prefix}_ci_hi"] = table[f"{prefix}_median"] + 0.05
    return pd.DataFrame(table)


def test_model_dependence_does_not_relabel_the_last_reported_age(
    load, monkeypatch, tmp_path, capsys
):
    module = load("model_dependence_of_reported_quantities")
    monkeypatch.setattr(module, "BASE", str(tmp_path))
    for directory in module.MODELS.values():
        (tmp_path / directory).mkdir()
        _capped_summary(["p"]).to_csv(
            tmp_path / directory / "posterior_summary_u.csv", index=False
        )
    module.compare("posterior_summary_u.csv", "p", 810, "understood")
    rows = {
        line.split()[0]: line
        for line in capsys.readouterr().out.splitlines()
        if re.match(r"\s+\d+ ", line)
    }
    assert f"{0.9 * 810:.2f}" in rows["72"]
    assert f"{0.9 * 810:.2f}" not in rows["84"]


def test_individual_trajectories_do_not_relabel_the_last_reported_age(load, tmp_path):
    module = load("vg19_individual_trajectories")
    _capped_summary(["q"]).to_csv(tmp_path / "posterior_summary_q.csv", index=False)
    assert module.population_logit(tmp_path, "q", 72) == pytest.approx(np.log(9))
    assert module.population_logit(tmp_path, "q", 84) is None


# --- sex effect ---------------------------------------------------------------------


def _sexed_rows(n=120, seed=1):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.uniform(10, 80, n),
            "sex": np.where(np.arange(n) % 2, "F", "M"),
            "child": np.arange(n),
        }
    )
    return frame, rng.normal(size=n)


def test_repeating_every_administration_does_not_narrow_the_sex_effect(load):
    module = load("sex_effect_by_study")
    frame, y = _sexed_rows()
    once = module.female_effect(frame, y)
    twice = module.female_effect(pd.concat([frame, frame]), np.tile(y, 2))
    assert twice["est"] == pytest.approx(once["est"])
    # Equal up to the CR1 correction for the number of rows.
    assert twice["se"] == pytest.approx(once["se"], rel=0.02)


def test_the_clustered_standard_error_matches_statsmodels(load):
    sm = pytest.importorskip("statsmodels.api")
    module = load("sex_effect_by_study")
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(90), rng.normal(size=(90, 2))])
    y, child = rng.normal(size=90), np.repeat(np.arange(30), 3)
    _, se = module.ols_clustered(X, y, child)
    expected = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": child}).bse
    np.testing.assert_allclose(se, expected)


def test_the_sex_effect_applies_both_age_limits(load, monkeypatch, tmp_path):
    module = load("sex_effect_by_study")
    pd.DataFrame(
        {"study": "uk_01", "subject_id": range(5), "sex": "F", "age": [5, 8, 40, 115, 173]}
    ).to_csv(tmp_path / "vocab_data_merged.csv", index=False)
    pd.DataFrame(
        {
            "typically_developing": [True],
            "language": "English (American)",
            "sex": "Female",
            "form": "WG",
            "child_id": 1,
        }
    ).to_csv(tmp_path / "wordbank_administration_data.csv", index=False)
    pd.DataFrame({"sex": [1], "group": "TD", "subject_id": 1}).to_csv(
        tmp_path / "vocab_data_es_01.csv", index=False
    )
    monkeypatch.setattr(module.du.local_env, "DATA_DIR", str(tmp_path))
    ds, _, _ = module.load()
    assert ds["age"].tolist() == [8, 40, 115]


# --- outputs that must not overwrite or go stale ------------------------------------


def _repeater_record(minutes):
    return {
        "profile": {"rows": 1, "children": 1, "studies": 1, "repeater_share": 1.0},
        "score": {
            "min_bfmi": 0.5,
            "energy_sd_over_sqrt_half_d": None,
            "divergences": 0,
            "max_rhat": None,
            "min_ess": None,
            "ridges": {},
            "posteriors": {},
        },
        "elapsed_seconds": 60.0 * minutes,
    }


def test_each_seed_of_the_repeaters_cut_keeps_its_own_summary(load, tmp_path):
    module = load("vg13_repeaters_cut")
    for seed, minutes in ((module.DEFAULT_SEED, 1), (48, 2)):
        name = module.arm_record_name("baseline", seed)
        (tmp_path / f"{name}.json").write_text(json.dumps(_repeater_record(minutes)))
        module.write_summary(str(tmp_path), seed)
    first = pd.read_csv(tmp_path / "summary.csv")
    assert first["minutes"].tolist() == [1.0]
    assert len(list(tmp_path.glob("summary*.csv"))) == 2


def test_the_ridge_arm_names_its_simulation_settings(load):
    module = load("vg16_within_ridge_arm")
    seed = module.DEFAULT_SEED
    settings = [
        ("truth-zero", "within", "within", seed),
        ("truth-zero", "within", "population", seed),
        ("truth-zero", "within", "within", seed + 1),
        ("truth-zero", "population", "within", seed),
        ("truth-plus", "within", "within", seed),
    ]
    names = [module.arm_config_name(*setting) for setting in settings]
    assert len(set(names)) == len(settings)
    assert names[0] == "vg16-within-ridge-truth-zero"


def test_a_second_rhat_scan_reads_the_refitted_trace(load, monkeypatch, output_root):
    module = load("rhat_gate_calibration")
    trace = output_root / "models" / "VG01-x" / "trace.nc"
    trace.parent.mkdir(parents=True)
    trace.touch()
    monkeypatch.setattr(sys, "argv", ["rhat", "--output-dir", str(output_root)])

    def scan_with(max_rhat):
        summary = {
            "model": "VG01-x",
            "n_parameters": 1,
            "max_rhat_parameters": max_rhat,
            "n_over_1.01_parameters": 0,
            "max_rhat_reported": max_rhat,
            "n_over_1.01_reported": 0,
        }
        params = pd.DataFrame(
            {"model": ["VG01-x"], "variable": "tau", "r_hat": max_rhat, "ess": 900.0}
        )
        monkeypatch.setattr(module, "scan_model", lambda *_: (summary, params))
        assert module.main() == 0

    scan_with(1.05)
    scan_with(1.001)
    out = output_root / "comparisons" / "rhat_calibration"
    assert pd.read_csv(out / "rhat_by_model.csv")["max_rhat_parameters"].tolist() == [1.001]
    assert pd.read_csv(out / "rhat_by_parameter.csv")["r_hat"].tolist() == [1.001]


def test_an_interrupted_rhat_scan_resumes(load, monkeypatch, output_root):
    module = load("rhat_gate_calibration")
    for name in ("VG01-x", "VG02-x"):
        trace = output_root / "models" / name / "trace.nc"
        trace.parent.mkdir(parents=True)
        trace.touch()
    monkeypatch.setattr(sys, "argv", ["rhat", "--output-dir", str(output_root)])
    scanned = []

    def scan(label, _path):
        scanned.append(label)
        if scanned == ["VG01-x", "VG02-x"]:
            raise KeyboardInterrupt
        summary = {
            "model": label,
            "n_parameters": 1,
            "max_rhat_parameters": 1.0,
            "n_over_1.01_parameters": 0,
            "max_rhat_reported": 1.0,
            "n_over_1.01_reported": 0,
        }
        return summary, pd.DataFrame(
            {"model": [label], "variable": "tau", "r_hat": 1.0, "ess": 900.0}
        )

    monkeypatch.setattr(module, "scan_model", scan)
    with pytest.raises(KeyboardInterrupt):
        module.main()
    assert module.main() == 0
    assert scanned == ["VG01-x", "VG02-x", "VG02-x"]
    out = output_root / "comparisons" / "rhat_calibration"
    assert sorted(pd.read_csv(out / "rhat_by_model.csv")["model"]) == ["VG01-x", "VG02-x"]
    assert len(pd.read_csv(out / "rhat_by_parameter.csv")) == 2


def test_the_geometry_comparison_creates_its_summary_directory(monkeypatch, tmp_path):
    """The script has no main guard: importing it with no traces runs it to the end."""
    spec = _spec("compare_arms")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(tmp_path / "compare_arms.py")
    monkeypatch.setattr("os.path.isfile", lambda _path: False)
    spec.loader.exec_module(module)
    assert json.loads((tmp_path / "geom" / "summary.json").read_text()) == []


# --- printed statements ---------------------------------------------------------------


def test_the_likelihood_ratio_rows_count_the_parameters_they_remove(
    load, monkeypatch, capsys
):
    module = load("four_by_four_gate1")
    removed = []

    def fit(_blocks, free_pairs, *, zero_slopes=(), start=None):
        full = 4 + len(module.PAIRS)
        removed.append(full - (4 - len(zero_slopes) + len(free_pairs)))
        return SimpleNamespace(fun=0.0, x=np.zeros(4 + len(free_pairs) + 2))

    monkeypatch.setattr(module, "paired_residuals", lambda: (None, None))
    monkeypatch.setattr(module, "blocks_of", lambda *_: [(None, None, None, 1)])
    monkeypatch.setattr(module, "fit", fit)
    module.main()
    printed = [int(n) for n in re.findall(r"\((\d+) df\)", capsys.readouterr().out)]
    # `removed` also holds the full model's own zero, once per subset.
    assert printed == [n for n in removed if n]


def test_the_restricted_icc_interval_bootstraps_the_printed_estimate(
    load, monkeypatch, capsys
):
    """Resampling every child exactly once must return the point estimate."""
    module = load("rank_stability")
    rng = np.random.default_rng(5)
    children = np.repeat(np.arange(80), 3)
    age = rng.uniform(10, 25, 240) + np.tile([0, 4, 30], 80)
    module_frame = pd.DataFrame(
        {
            "study": np.where(children % 2, "a", "b"),
            "subject_id": children,
            "age": age,
            "spoken": np.clip(
                np.exp(age / 12 + rng.normal(0, 0.6, 80)[children]), 1, 600
            ).round(),
            "survey_vocab_max": 680,
        }
    )
    monkeypatch.setattr(module.du, "load_combined_data", lambda: module_frame)
    monkeypatch.setattr(
        module, "RNG", SimpleNamespace(choice=lambda items, **_: np.asarray(items))
    )
    module.report("ds", "spoken", 1, max_age=30)
    match = re.search(
        r"variance\) = ([\d.]+)  \[([\d.]+), ([\d.]+)\]", capsys.readouterr().out
    )
    point, low, high = map(float, match.groups())
    assert low == high == point


def test_a_gompertz_fit_on_the_asymptote_bound_is_not_identified(load):
    module = load("gompertz_comparison")
    ages = np.arange(8.0, 91.0)
    inside = module.gompertz(ages, 0.05, 40.0, 0.7 * 810)
    beyond = module.gompertz(ages, 0.04, 60.0, 2.0 * 810)
    assert module.fit_gompertz(ages, inside, 810, free_amax=True)[-1]
    assert not module.fit_gompertz(ages, beyond, 810, free_amax=True)[-1]
    # A step is steeper than the largest growth rate allowed.
    step = np.where(ages < 30.5, 0.0, 810.0)
    assert not module.fit_gompertz(ages, step, 810)[-1]


def test_the_projection_caption_describes_the_run_it_labels(load):
    module = load("vg11_forward_projection")
    families = pd.DataFrame(
        {
            "age_months": [48, 72, 48, 72],
            "family": ["logistic", "logistic", "hill", "hill"],
            "median": [300.0, 400.0, 310.0, 442.0],
        }
    )
    text = module.caption(families, 10.0, 27.0)
    assert "10-27 months" in text
    assert "42 words at 6 years" in text


def test_the_replication_run_reports_only_its_own_conditions(
    load, monkeypatch, output_root, capsys
):
    module = load("subject_scale_replication")
    fitted = {
        "tau_median": 0.8,
        "tau_mean": 0.8,
        "tau_sd": 0.05,
        "kappa_median": 25.0,
        "max_rhat": 1.0,
        "rhat_tau": 1.0,
    }
    monkeypatch.setattr(module, "fit", lambda *a, **k: fitted)
    monkeypatch.setattr(
        sys,
        "argv",
        ["replication", "--conditions", "observed-mix", "--replicates", "1"]
        + ["--children", "500", "--output-dir", str(output_root)],
    )
    module.main()
    printed = capsys.readouterr().out
    assert "observed-mix" in printed
    assert "empirical-ages" not in printed
    assert "all-singleton" not in printed


def test_the_partition_loss_is_the_same_at_the_same_parameters(load, monkeypatch):
    module = load("calibrate_partition")
    repeats = []

    def minimize(loss, theta, **_kwargs):
        repeats.append((loss(theta), loss(theta)))
        return SimpleNamespace(x=np.asarray(theta), fun=repeats[-1][0])

    monkeypatch.setattr(module.optimize, "minimize", minimize)
    module.main(0.1041)
    assert all(first == second for first, second in repeats)


def test_a_pipeline_arm_is_not_labelled_as_lacking_the_pipeline(
    load, monkeypatch, output_root
):
    import dse_research_utils.environment.setup as setup

    from vocab_growth.models import common

    module = load("vg20_sex_arm")
    monkeypatch.setattr(setup, "init_script", lambda *a, **k: None)
    monkeypatch.setattr(common, "run_fit_pipeline", lambda *a, **k: None)
    args = SimpleNamespace(
        arm="control", sigma=0.5, config="test", output_dir=str(output_root)
    )
    assert module.fit(args) == 0
    directory = Path(module.arm_dir(str(output_root), "control", 0.5))
    marker = json.loads((directory / "exploratory_output.json").read_text())
    assert marker["publishable"] is False
    assert marker["missing_artefacts"] == []
    assert "does not run the shared fit pipeline" not in marker["summary"]
