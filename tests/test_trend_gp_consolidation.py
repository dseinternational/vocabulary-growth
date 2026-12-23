# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check graph names and structure built by the shared trend/HSGP helpers.

Build registered models without sampling. Check free variable names, retained
reporting deterministics and the two-anchor or three-anchor mean structure.
These checks protect the reporting interface; graph names alone do not prove
likelihood equivalence. Real-data builds require the prepared database and skip
when it is absent.
"""

import os

import dse_research_utils.statistics.models.sampling as sampling
import pytest

import vocab_growth.data_utils as vocab_data_utils
from vocab_growth.models import common
from vocab_growth.models import common_bivariate as cb
from vocab_growth.models import common_bivariate_re as cbr
from vocab_growth.models import common_joint_modality as cj
from vocab_growth.models import common_trivariate as ct
from vocab_growth.models import common_univariate_re as cur
from vocab_growth.models.catalogue import CATALOGUE
from vocab_growth.models.common import ModelFitContext
from vocab_growth.models.definitions import MODEL_REGISTRY

_DEFS = {definition.model_id: definition for definition in MODEL_REGISTRY.values()}


def _build_uncached(model_id, tmp_path, monkeypatch):
    """Build one registered model through its catalogued engine, without sampling."""
    if not os.path.exists(vocab_data_utils.VOCABULARY_DATA_PATH):
        pytest.skip("prepared vocabulary DuckDB not available")
    # The model-graph render shells out to graphviz `dot`; not needed here.
    for mod in (common, cur, cb, cbr, ct, cj):
        monkeypatch.setattr(mod, "render_model_graph", lambda *a, **k: None, raising=False)
    d = _DEFS[model_id]
    ctx = ModelFitContext(
        reporting=common.reporting_configuration(d, str(tmp_path)),
        sampling=sampling.get_sampling_configuration("dev"),
    )
    os.makedirs(ctx.reporting.output_dir, exist_ok=True)
    engine = CATALOGUE[model_id.lower()].engine
    for step in ("prepare", "priors", "build"):
        engine.resolve(step)(ctx, d)
    return ctx.model


@pytest.fixture(scope="session")
def _built_models():
    """Cache one graph per requested registered model in this worker.

    Tests only read the graphs, so repeated structural checks can reuse them.
    """
    return {}


@pytest.fixture
def build(_built_models, tmp_path_factory, monkeypatch):
    def _build_or_reuse(model_id):
        if model_id not in _built_models:
            _built_models[model_id] = _build_uncached(
                model_id, tmp_path_factory.mktemp(model_id), monkeypatch
            )
        return _built_models[model_id]

    return _build_or_reuse


@pytest.mark.parametrize("model_id", _DEFS)
def test_every_registered_model_builds(model_id, build):
    """Catch registry combinations that definition-only validation cannot see."""
    model = build(model_id)

    assert model.free_RVs
    assert model.observed_RVs


def _names(m):
    return (
        {v.name for v in m.free_RVs},
        {d.name for d in m.deterministics},
        set(m.named_vars),
    )


def test_common_vg01_graph(build):
    free, det, named = _names(build("VG01"))
    assert {"p_slope_low", "p_slope_hi", "ell_unit", "eta"} <= free
    assert {"slope", "intercept", "ell", "g", "f_all"} <= det
    assert "f_q_all" not in named


def test_univariate_re_vg11_graph(build):
    free, det, _ = _names(build("VG11"))
    assert {"p_slope_low", "p_slope_hi", "ell_unit", "eta"} <= free
    assert {"delta_subject_raw"} <= free
    assert {"slope", "intercept", "ell", "g", "f_all"} <= det
    assert "delta_subject" in det
    # VG11 carries the variance partition, so the subject scale and the young
    # dispersion anchor are derived from one shared budget rather than sampled as
    # competing free scales. Both keep their names for downstream consumers.
    assert {"v_total", "subject_variance_share"} <= free
    assert {"tau_subject", "kappa_excess_young"} <= det
    # ...and the centred study block, so `delta` is sampled directly.
    assert "delta" in free
    assert "delta_raw" not in free | det


def test_bivariate_vg05_graph(build):
    free, det, named = _names(build("VG05"))
    assert {"p_slope_low_u", "p_slope_hi_u", "p_slope_low_q", "p_slope_hi_q"} <= free
    # The q-side latent is `h_all`, never `f_q_all`.
    assert {"g_u", "f_u_all", "g_q", "h_all"} <= det
    assert "f_q_all" not in named


def test_bivariate_re_vg10_graph(build):
    _, det, named = _names(build("VG10"))
    assert {"g_u", "f_u_all", "g_q", "h_all"} <= det
    assert "f_q_all" not in named


def test_trivariate_vg14_graph(build):
    free, det, _ = _names(build("VG14"))
    # Trace-memory engine: full-grid GP latents are plain tensors, not stored.
    assert {"g_u", "f_u_all", "g_q", "h_all"}.isdisjoint(det)
    # The slope/intercept/ell scalars are still stored.
    assert {"slope_u", "slope_q", "ell_u", "ell_q", "ell_sign"} <= det
    # Signed mean is a three-anchor tent -> three free anchor RVs + two segment
    # slopes as Deterministics; no intercept-only intercept_sign, no single slope.
    assert {"p_slope_low_sign", "p_slope_mid_sign", "p_slope_hi_sign"} <= free
    assert "intercept_sign" not in free
    assert {"slope_up_sign", "slope_dn_sign"} <= det
    assert "slope_sign" not in det


def test_joint_vg15_graph(build):
    free, det, _ = _names(build("VG15"))
    assert {"g_u", "f_u_all", "g_q", "h_all"}.isdisjoint(det)
    assert {"slope_u", "slope_q", "ell_sign"} <= det
    assert {"p_slope_low_sign", "p_slope_mid_sign", "p_slope_hi_sign"} <= free
    assert "intercept_sign" not in free
    assert {"slope_up_sign", "slope_dn_sign"} <= det
    assert "slope_sign" not in det
