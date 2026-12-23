# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The VM campaign's lists stay in step with the registries.

``scripts/vm/campaign.sh`` names models, sensitivity arms, recovery targets and
the truth settings of designed recovery cells. A renamed or newly registered arm
or parameter would otherwise surface as a failed step, or a silently skipped
one, a day or two into a campaign on a VM.

The reporting plan of 12 December 2026 (#415) schedules part of the registry.
Every registered model and arm is either scheduled or listed as deferred, so
work left out of a campaign is recorded rather than dropped silently.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from vocab_growth.models.catalogue import CATALOGUE, publication_models
from vocab_growth.recovery.spec import supported_models
from vocab_growth.recovery.truth_overrides import parse_truth_override
from vocab_growth.sensitivity.registry import VARIANTS, build_variant

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "vm"
CAMPAIGN = (SCRIPTS / "campaign.sh").read_text(encoding="utf-8")
# The script without its comments, which name targets the campaign does not run.
CODE = "\n".join(
    line for line in CAMPAIGN.splitlines() if not line.lstrip().startswith("#")
)


def _array_body(name: str) -> str:
    match = re.search(rf"^{name}=\((.*?)\)$", CAMPAIGN, flags=re.S | re.M)
    assert match, f"{name} is not defined in campaign.sh"
    return match.group(1)


def _array(name: str) -> list[tuple[str, str]]:
    return re.findall(r'"(vg\d\d) ([a-z0-9-]+)"', _array_body(name))


def _models(name: str) -> list[str]:
    return _array_body(name).split()


ARRAYS = ("C_DS_ARMS", "C_TD_ARMS", "D_DS_ARMS", "D_TD_ARMS")
DEFERRED_ARM_ARRAYS = ("DEFERRED_ARMS", "DEFERRED_GATE_ARMS")
DEFERRED_MODEL_ARRAYS = ("DEFERRED_HISTORICAL", "DEFERRED_COMPARATORS", "DEFERRED_SEPARATE")
DEFERRED_MODELS = [model for name in DEFERRED_MODEL_ARRAYS for model in _models(name)]
SCHEDULED_ARMS = [pair for name in ARRAYS for pair in _array(name)]
DEFERRED_ARMS = [pair for name in DEFERRED_ARM_ARRAYS for pair in _array(name)]
# The executable code outside the deferred lists, which name models only to
# say that nothing runs them.
SCHEDULE = (
    CODE[:CODE.index("DEFERRED_HISTORICAL=(")]
    + CODE[CODE.index("sens_spec() {"):]
)


def _driver_models(step: str) -> list[str]:
    match = re.search(rf'"{step}::[^"]*-Models ([a-z0-9,]+)"', CAMPAIGN)
    assert match, f"no driver step {step}"
    return match.group(1).split(",")


REFITTED = [
    model
    for step in re.findall(r'"([AB]-fit-[a-z]+)::', CAMPAIGN)
    for model in _driver_models(step)
]


requires_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="requires POSIX bash"
)
FUNCTIONS = CAMPAIGN[CAMPAIGN.index("log() {"):CAMPAIGN.index("command=${1:-}")]


def _planned(stages: str) -> dict[str, list[str]]:
    """Each step the stages would run, with the arguments bash would pass it."""
    harness = """
STATE=/nonexistent PLAN_ONLY=1 POOL=1
PY=(python)
DRIVER=(pwsh scripts/run_replication.ps1)
for stage in "$@"; do "stage_$stage"; done
"""
    result = subprocess.run(["bash", "-c", FUNCTIONS + harness, "test", *stages],
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    steps = (line.removeprefix("todo  ").split(" :: ") for line in result.stdout.splitlines())
    return {name: command.split() for name, command in steps}


@pytest.mark.parametrize("name", (*ARRAYS, *DEFERRED_ARM_ARRAYS))
def test_every_arm_named_is_registered(name):
    unknown = [pair for pair in _array(name) if pair not in VARIANTS]
    assert not unknown, f"{name} names unregistered arms: {unknown}"


def test_every_deferred_model_is_registered():
    assert len(DEFERRED_MODELS) == len(set(DEFERRED_MODELS)), "a model is deferred twice"
    assert set(DEFERRED_MODELS) <= set(CATALOGUE), sorted(set(DEFERRED_MODELS) - set(CATALOGUE))


def test_every_registered_arm_is_scheduled_once_or_deferred():
    """A newly registered arm fails here until someone schedules or defers it."""
    assert len(SCHEDULED_ARMS) == len(set(SCHEDULED_ARMS)), "an arm is scheduled twice"
    listed = DEFERRED_ARMS
    assert len(listed) == len(set(listed)), "an arm is deferred twice"
    # Arms of a deferred model are deferred with it. The arm lists are for
    # arms of a model the campaign still fits.
    assert not {model for model, _ in listed} & set(DEFERRED_MODELS)
    deferred = set(listed) | {pair for pair in VARIANTS if pair[0] in DEFERRED_MODELS}
    scheduled = set(SCHEDULED_ARMS)
    assert not scheduled & deferred, sorted(scheduled & deferred)
    assert scheduled | deferred == set(VARIANTS), sorted(set(VARIANTS) - scheduled - deferred)


def test_every_model_the_schedule_names_is_refitted():
    """An arm, recovery cell, score or comparison needs its baseline fit.

    Arms are compared with the baseline, recovery draws its truth from it, and
    a comparison reads it. A model that only stage A or B would have fitted,
    and that neither does, fails a step days into the campaign.
    """
    named = {model.lower() for model in re.findall(r"\b[vV][gG]\d\d\b", SCHEDULE)}
    assert named <= set(REFITTED), sorted(named - set(REFITTED))


def test_stage_p_compares_every_model_with_scheduled_arms():
    """A model whose arms are fitted but never compared has no robustness matrix."""
    match = re.search(
        r'for model in ((?:vg\d\d ?)+); do\n\s+specs\+=\("\$\(sens_spec ', CAMPAIGN
    )
    assert match, "stage P's compare_sensitivity loop is not where this test expects"
    compared = match.group(1).split()
    assert len(compared) == len(set(compared)), "a model is compared twice"
    assert set(compared) == {model for model, _ in SCHEDULED_ARMS}


@requires_bash
def test_a_model_with_deferred_arms_compares_only_its_scheduled_arms():
    """Otherwise VG10's matrix lists its sixteen deferred arms as unfitted."""
    harness = 'PY=(py); for model in "$@"; do sens_spec "$model"; done'
    models = sorted({model for model, _ in SCHEDULED_ARMS})
    result = subprocess.run(["bash", "-c", FUNCTIONS + harness, "test", *models],
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    partial = {model for model, _ in DEFERRED_ARMS}
    for model, line in zip(models, result.stdout.splitlines(), strict=True):
        prefix = f"P-sens-{model}::py scripts/compare_sensitivity.py {model}"
        assert line.startswith(prefix), line
        selected = line[len(prefix):].split()[1::2]
        if model in partial:
            assert selected == [v for m, v in SCHEDULED_ARMS if m == model]
        else:
            assert selected == [], f"{model} compares all its arms"


MODEL_PAGES = Path(__file__).resolve().parents[1] / "docs" / "models"


def test_stage_p_rerenders_every_page_that_reads_a_comparison():
    """Stage A renders the pages before recovery and robustness tables exist.

    A page that reads one and is not re-rendered is published saying none is
    available. Re-rendering a page that reads none would only cost time.
    """
    match = re.search(
        r'for model in ((?:vg\d\d ?)+); do\n\s+specs\+=\("P-render-', CAMPAIGN
    )
    assert match, "stage P's re-render loop is not where this test expects"
    rendered = match.group(1).split()
    assert len(rendered) == len(set(rendered)), "a page is re-rendered twice"
    reading = {
        key for key in CATALOGUE
        if re.search(
            r"render_(?:robustness|recovery)_matrix\(",
            (MODEL_PAGES / key / "index.qmd").read_text(encoding="utf-8"),
        )
    }
    # A deferred model has no fit, so its page cannot be rendered.
    assert set(rendered) == reading & set(REFITTED), sorted(set(rendered) ^ (reading & set(REFITTED)))
    assert reading - set(REFITTED) <= set(DEFERRED_MODELS)
    # After the robustness matrices those pages read, before the figure sync.
    assert CAMPAIGN.index('"P-sens-') < CAMPAIGN.index('"P-render-') < CAMPAIGN.index("    step P-sync ")


@requires_bash
def test_stage_p_rechecks_book_inputs_and_stops_after_failed_sync(tmp_path):
    """Exercise two campaign passes without running fits or rendering a book."""
    harness = """
STATE=$1
mkdir -p "$STATE/logs"
PY=(mock_python)
DRIVER=(true)
require_clean() { return 0; }
mock_python() {
    echo "$*" >> "$STATE/calls"
    [[ $1 != scripts/sync_report_figures.py || ${FAIL_SYNC:-0} == 0 ]]
}
stage_P || exit 1
FAIL_SYNC=1
stage_P && exit 2
exit 0
"""
    result = subprocess.run(["bash", "-c", FUNCTIONS + harness, "test", str(tmp_path)],
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert sum("sync_report_figures.py" in c for c in calls) == 2
    assert sum("scripts/render_reports.py docs/report" in c for c in calls) == 1
    assert sum("scripts/fit_model.py vg20 " in c for c in calls) == 2


def _script(name: str):
    path = SCRIPTS.parent / name
    spec = importlib.util.spec_from_file_location("campaign_test_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@requires_bash
def test_stage_p_profiles_us03_comprehension_against_refitted_models(
    tmp_path, require_prepared_data
):
    """#289 task 2.3: us_03's comprehension offset by month, against the refit.

    Every model in the profile is fitted to us_03, so each scheduled step must
    pass the in-sample study check with the arguments it will receive. The frame
    must be tracked, because the VM clone has nothing else.
    """
    steps = [
        argv[argv.index("scripts/predict_new_study_checks.py") + 1:]
        for argv in _planned("P").values()
        if "scripts/predict_new_study_checks.py" in argv
    ]
    assert steps, "stage P no longer profiles us_03"
    checks = _script("predict_new_study_checks.py")
    for argv in steps:
        args = checks.parse_args(argv)
        # us_03's expressive count is spoken and signed words together.
        assert args.command == "profile", "only the comprehension profile can read us_03"
        models = args.models.split(",")
        assert set(models) <= set(REFITTED), sorted(set(models) - set(REFITTED))
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", args.frame],
            cwd=SCRIPTS.parents[1], capture_output=True, text=True,
        )
        assert tracked.returncode == 0, f"{args.frame} is not tracked, so a VM clone lacks it"

        fits = {}
        for model in models:
            directory = tmp_path / model
            directory.mkdir(exist_ok=True)
            frame, _ = checks.build_analysis_frame(model, CATALOGUE[model].definition)
            counts = frame["study"].value_counts().to_dict()
            (directory / "fit_manifest.json").write_text(
                json.dumps({"data": {"rows": len(frame), "source_row_counts": counts}})
            )
            fits[model] = str(directory)
        # The check that run_profile makes for these arguments.
        kind = "in_sample_fits" if args.in_sample else "external_fits"
        frame, _ = checks.pns.load_frame(
            str(SCRIPTS.parents[1] / args.frame), require_spoken=False, study=args.study,
            **{kind: fits},
        )
        assert len(frame)
        for scheme in args.bands:
            assert checks._parse_bands(scheme)


@requires_bash
def test_the_memory_watcher_sees_every_script_that_fits():
    source = (SCRIPTS.parent / "memwatch.ps1").read_text(encoding="utf-8")
    pattern = re.search(r"\$Pattern = '([^']+)'", source).group(1)
    fitting = {
        word for argv in _planned("ABCD").values() for word in argv if word.endswith(".py")
    }
    assert fitting
    unseen = {script for script in fitting if not re.search(pattern, script)}
    assert not unseen, sorted(unseen)


@pytest.fixture
def pinned_checkout(tmp_path):
    """A tagged checkout, its environment file and stand-ins for the VM's tools."""
    checkout = tmp_path / "home" / "checkout"
    (checkout / "scripts" / "vm").mkdir(parents=True)
    shutil.copy2(SCRIPTS / "campaign.sh", checkout / "scripts" / "vm")
    git = ["git", "-C", str(checkout), "-c", "user.name=test", "-c", "user.email=test",
           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    for command in (["init", "--quiet"], ["add", "--all"],
                    ["commit", "--quiet", "-m", "test"], ["tag", "fits/2026-01-01"]):
        subprocess.run([*git, *command], check=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in {
        "setsid": 'exec "$@"',
        "systemd-run": 'while [ "$1" != -- ]; do shift; done; shift; exec "$@"',
        "pwsh": "exit 0",
        "uv": "exit 0",
        "pnpm": "exit 0",
    }.items():
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
    }
    environment.pop("VG_VM_ENV", None)
    return checkout, tmp_path / "output", environment


def _campaign(pinned_checkout, output, *arguments):
    """Run the script by a relative path from the directory above the checkout."""
    checkout, _, environment = pinned_checkout
    env_file = checkout.parent / "vm.env"
    env_file.write_text(f"DSE_VOCAB_GROWTH_OUTPUT_DIR='{output}'\n")
    return subprocess.run(
        ["bash", "checkout/scripts/vm/campaign.sh", *arguments],
        cwd=checkout.parent, env={**environment, "VG_VM_ENV": str(env_file)},
        text=True, capture_output=True, check=False, timeout=60,
    )


@requires_bash
def test_launch_works_from_outside_the_checkout(pinned_checkout):
    output = pinned_checkout[1]
    result = _campaign(pinned_checkout, output, "launch", "B")
    assert result.returncode == 0, result.stderr
    assert "launched vg-campaign-" in result.stdout
    done = output / "campaign/fits-2026-01-01/B-fit-ds.ok"
    deadline = time.monotonic() + 30
    while not done.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert done.exists()
    usage = _campaign(pinned_checkout, output)
    assert "campaign.sh plan" in usage.stdout


@requires_bash
def test_a_launch_that_cannot_start_is_not_reported_as_launched(pinned_checkout):
    checkout, output, _ = pinned_checkout
    (checkout.parents[1] / "tools" / "systemd-run").write_text("#!/bin/sh\nexit 1\n")
    result = _campaign(pinned_checkout, output, "launch", "B")
    assert result.returncode == 1
    assert "launched" not in result.stdout
    assert "stopped at once" in result.stderr


@requires_bash
def test_an_output_root_with_a_space_is_refused(pinned_checkout):
    """Steps are split into words, so their paths cannot hold a space."""
    result = _campaign(pinned_checkout, "/data/my output", "plan", "A")
    assert result.returncode == 1
    assert "may not contain a space" in result.stderr


@requires_bash
def test_bootstrap_writes_an_environment_file_that_keeps_its_values(pinned_checkout):
    checkout, _, environment = pinned_checkout
    home = checkout.parent
    output, clone = home / "my output", home / "my clone"
    result = subprocess.run(
        ["bash", str(SCRIPTS / "bootstrap.sh"), "fits/2026-01-01",
         "--output-root", str(output), "--checkout", str(clone)],
        env={**environment, "VG_REPO_URL": str(checkout)},
        text=True, capture_output=True, check=False, timeout=60,
    )
    env_file = home / ".config/vocabulary-growth/vm.env"
    assert env_file.is_file(), result.stdout + result.stderr
    values = subprocess.run(
        ["bash", "-c", 'source "$1" && printf "%s\n" "$DSE_VOCAB_GROWTH_OUTPUT_DIR" '
         '"$QUARTO_PYTHON" "$PYTENSOR_FLAGS"', "test", str(env_file)],
        env=environment, text=True, capture_output=True, check=True,
    ).stdout.splitlines()
    assert values[:2] == [str(output), f"{clone}/.venv/bin/python"]
    assert values[2].startswith("base_compiledir=/")


def test_typically_developing_arms_run_serially_and_ds_arms_pool():
    """Keep the campaign's TD fits serial to limit concurrent memory demand."""
    td = {key for key, model in CATALOGUE.items() if "td" in model.definition.config_name.split("-")}
    for name in ("C_TD_ARMS", "D_TD_ARMS"):
        assert {model for model, _ in _array(name)} <= td
    for name in ("C_DS_ARMS", "D_DS_ARMS"):
        assert not {model for model, _ in _array(name)} & td
    assert re.search(r'arms C 1 "\$\{C_TD_ARMS\[@\]\}"', CAMPAIGN)
    assert re.search(r'arms D 1 "\$\{D_TD_ARMS\[@\]\}"', CAMPAIGN)


def test_stage_a_is_the_publication_scope():
    refitted = _driver_models("A-fit-ds") + _driver_models("A-fit-td")
    assert sorted(refitted) == sorted(publication_models())


def test_every_registered_model_is_refitted_once_or_deferred():
    assert len(REFITTED) == len(set(REFITTED)), "a model is refitted twice"
    assert not set(REFITTED) & set(DEFERRED_MODELS), sorted(set(REFITTED) & set(DEFERRED_MODELS))
    assert set(REFITTED) | set(DEFERRED_MODELS) == set(CATALOGUE), sorted(
        set(CATALOGUE) - set(REFITTED) - set(DEFERRED_MODELS)
    )
    assert not set(publication_models()) & set(DEFERRED_MODELS)


def test_every_recovery_target_is_supported_and_its_variant_registered():
    targets = re.findall(r"\$\{REC\[\*\]\} (vg\d\d)( --variant ([a-z0-9-]+))?", CAMPAIGN)
    assert targets
    for model, _, variant in targets:
        assert model in supported_models(), model
        if variant:
            assert (model, variant) in VARIANTS


# Publication-scope models the campaign does not recover, each with its reason.
# Remove an entry when its recovery step is added.
UNRECOVERED_PUBLICATION_MODELS: dict[str, str] = {}


def test_every_publication_model_is_recovered_or_exempted():
    """VG24 went unrecovered for three months because nothing asked for it.

    Recovering a sensitivity variant does not recover the model of record, and a
    publication model the harness cannot recover still needs a stated reason.
    """
    steps = re.findall(r"\$\{REC\[\*\]\} (vg\d\d)( --variant)?", CODE)
    recovered = {model for model, variant in steps if not variant}
    unrecovered = set(publication_models()) - recovered
    exempt = set(UNRECOVERED_PUBLICATION_MODELS)

    assert unrecovered == exempt, sorted(unrecovered ^ exempt)


def _designed_cells() -> dict[tuple[str, str | None], list[str]]:
    """Every ``--set-truth`` a recovery step passes, by model and variant."""
    cells: dict[tuple[str, str | None], list[str]] = {}
    for model, rest in re.findall(r'\$\{REC\[\*\]\} (vg\d\d)([^"]*)"', CODE):
        words = rest.split()
        # Each word with the one after it. A flag left without a value is missed
        # here rather than failing collection, and the count check then fails.
        pairs = list(pairwise(words))
        variant = next((value for flag, value in pairs if flag == "--variant"), None)
        settings = [value for flag, value in pairs if flag == "--set-truth"]
        if settings:
            cells.setdefault((model, variant), []).extend(settings)
    return cells


DESIGNED_CELLS = _designed_cells()


def test_every_truth_setting_in_the_campaign_is_found():
    """Keep the parametrised check below from passing vacuously on a rewritten step."""
    found = sum(len(settings) for settings in DESIGNED_CELLS.values())
    written = CODE.count("--set-truth")
    assert found and found == written, (
        f"read {found} of {written} truth settings; write each as "
        "`--set-truth NAME=VALUE` inside a ${REC[*]} recovery step"
    )


@pytest.mark.parametrize(
    ("model", "variant"),
    sorted(DESIGNED_CELLS, key=str),
    ids=lambda value: value or "record",
)
def test_every_truth_setting_names_a_free_variable_it_can_set(
    model, variant, tmp_path, monkeypatch
):
    """A ``--set-truth`` name is otherwise checked only when stage C simulates.

    ``recovery.truth_overrides`` refuses a name that is not a free variable of
    the simulated definition, and ``independent`` needs a packed covariance
    factor. Both were confirmed by hand in the #415 item 2.6 dry run; this keeps
    them true when a parameter is renamed before a later tag. Simulation checks
    a number only for a finite result, so this also keeps it in its variable's
    support: a truth outside it is one no refit can reach.
    """
    import pymc as pm
    from pymc.distributions.transforms import CholeskyCovPacked
    from support.synthetic_graphs import build_synthetic_model

    cell = f"{model} {variant or 'record'}"
    entry = CATALOGUE[model]
    definition = build_variant(model, variant)[0] if variant else entry.definition
    graph = build_synthetic_model(
        definition, entry.engine, output_dir=str(tmp_path), monkeypatch=monkeypatch
    ).model
    free = {rv.name for rv in graph.free_RVs}
    shapes = graph.eval_rv_shapes()
    point = graph.initial_point()

    for setting in DESIGNED_CELLS[(model, variant)]:
        override = parse_truth_override(setting)
        assert override.name in free, f"{cell}: {setting} names no free variable"
        rv = graph[override.name]
        if override.transform == "independent":
            # Only LKJCholeskyCov's packed factor carries this transform. A
            # vector that merely has a triangular length would be reshaped.
            assert isinstance(graph.rvs_to_transforms.get(rv), CholeskyCovPacked), (
                f"{cell}: {override.name} is not a packed covariance factor"
            )
        elif override.transform is None:
            # The density at the setting, with every other variable at the
            # model's initial point.
            value = np.full(tuple(int(size) for size in shapes[override.name]), override.value)
            (density,) = graph.replace_rvs_by_values([pm.logp(rv, value)])
            logp = graph.compile_fn(
                density, inputs=graph.value_vars, on_unused_input="ignore"
            )(point)
            assert np.all(np.isfinite(logp)), (
                f"{cell}: {setting} is outside the support of {override.name}"
            )


def test_every_refit_replaces_the_model_of_record_deliberately():
    assert "-ReplaceModelOfRecord" in CAMPAIGN


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="needs a POSIX bash; on Windows `bash` may resolve to the WSL stub",
)
@pytest.mark.parametrize("script", ["campaign.sh", "bootstrap.sh"])
def test_the_scripts_parse(script):
    result = subprocess.run(
        ["bash", "-n", str(SCRIPTS / script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
