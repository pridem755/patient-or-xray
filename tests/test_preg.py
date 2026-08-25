from __future__ import annotations

import pandas as pd
import pytest

from pxr.config import load_config
from pxr.prereg import PreregError, render_analysis_plan

REAL = "config/study_config.yaml"


@pytest.fixture
def cfg():
    return load_config(REAL)


@pytest.fixture
def tiers():
    return pd.DataFrame([
        {"label": "Atelectasis", "tier": "primary", "n_powered": 8,
         "n_gating_cells": 8, "worst_mde": 0.056, "reason": "all cells powered"},
        {"label": "Cardiomegaly", "tier": "primary", "n_powered": 8,
         "n_gating_cells": 8, "worst_mde": 0.059, "reason": "all cells powered"},
        {"label": "Pneumonia", "tier": "exploratory", "n_powered": 6,
         "n_gating_cells": 8, "worst_mde": 0.150, "reason": "powered at 1/2 sites"},
    ])


@pytest.fixture
def coupling():
    return pd.DataFrame([
        {"site": "mimic-cxr", "term": "age_decade", "odds_ratio": 1.4076,
         "ci_low": 1.3945, "ci_high": 1.4208, "p_value": 0.0},
    ])


@pytest.fixture
def cohorts():
    return pd.DataFrame([
        {"site": "mimic-cxr", "patients": "60,511", "AP": "41.7%"},
    ])


class TestRendering:
    def test_states_the_primary_family(self, cfg, tiers, coupling, cohorts):
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "**Primary (2).** Atelectasis, Cardiomegaly" in plan
        assert "Pneumonia" in plan

    def test_reads_values_from_config_not_hardcoded(self, cfg, tiers, coupling, cohorts):
        """A plan that drifts from the config is worse than no plan."""
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert cfg.config_hash in plan
        assert str(cfg.primary_age_threshold) in plan
        assert cfg.model["architecture"] in plan
        assert cfg.model["early_stopping"]["monitor"] in plan

    def test_names_the_single_inferential_site(self, cfg, tiers, coupling, cohorts):
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert cfg.inferential_sites == ["mimic-cxr"]
        for site in cfg.inferential_sites:
            assert site in plan

    def test_records_why_the_second_institution_was_withdrawn(self, cfg, tiers,
                                                             coupling, cohorts):
        """Section 17 of the refactor brief: keep an honest historical record."""
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "0.51" in plan and "0.52" in plan
        assert "not** established" in plan or "not established" in plan
        assert "model validity, not by the MIMIC result" in plan

    def test_does_not_claim_replication_or_transport(self, cfg, tiers, coupling, cohorts):
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "No replication stage" in plan
        assert "loses external replication" in plan
        assert "none is offered as a substitute for it" in plan

    def test_records_all_three_outcomes_as_prespecified(self, cfg, tiers, coupling, cohorts):
        """None of the three is the hoped-for result; all are publishable."""
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        for outcome in ("demographic_attenuation", "demographically_robust",
                        "demographic_masking"):
            assert outcome in plan

    def test_states_that_the_names_claim_only_what_is_adjusted(self, cfg, tiers,
                                                               coupling, cohorts):
        """Only measured age and sex are standardised, so the names must be narrow."""
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "acquisition-associated" in plan.lower()
        assert "measured" in plan

    def test_states_what_the_freeze_does_not_guarantee(self, cfg, tiers, coupling, cohorts):
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "does not make the study assumption-free" in plan
        assert "different labellers" in plan

    def test_includes_sensitivity_when_supplied(self, cfg, tiers, coupling, cohorts):
        sens = pd.DataFrame({"FNR=20%": ["primary"], "stable": [True]},
                            index=["Atelectasis"])
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts, sensitivity=sens)
        assert "Sensitivity of the tier assignment" in plan

    def test_omits_sensitivity_section_when_absent(self, cfg, tiers, coupling, cohorts):
        plan = render_analysis_plan(cfg, tiers, coupling, cohorts)
        assert "Sensitivity of the tier assignment" not in plan


class TestGuards:
    def test_no_primary_label_refuses_to_render(self, cfg, coupling, cohorts):
        """An unresolved gate must not be frozen into a plan."""
        empty = pd.DataFrame([{"label": "Pneumonia", "tier": "exploratory"}])
        with pytest.raises(PreregError, match="no label reached the primary tier"):
            render_analysis_plan(cfg, empty, coupling, cohorts)

    def test_malformed_tier_table_rejected(self, cfg, coupling, cohorts):
        with pytest.raises(PreregError, match="must contain"):
            render_analysis_plan(cfg, pd.DataFrame([{"name": "x"}]), coupling, cohorts)


class TestPlanRecordsEveryDecision:
    """The frozen plan must state what the code does."""

    def _plan(self, cfg, tiers, coupling, cohorts):
        return render_analysis_plan(cfg, tiers, coupling, cohorts)

    def test_it_names_the_confirmatory_test(self, cfg, tiers, coupling, cohorts):
        assert "two-proportion" in self._plan(cfg, tiers, coupling, cohorts)

    def test_it_refuses_the_inverted_interval(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "not inverted into a p-value" in plan

    def test_it_records_the_multiplicity_scope(self, cfg, tiers, coupling, cohorts):
        assert "within site" in self._plan(cfg, tiers, coupling, cohorts)

    def test_it_states_the_analysis_population(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "complete-demographic" in plan
        assert "different denominators" in plan

    def test_it_distinguishes_the_fingerprint_from_the_hash(self, cfg, tiers,
                                                            coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "split_fingerprint" in plan
        assert "still" in plan and "partition the patients differently" in plan

    def test_it_states_the_hierarchical_reading(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "hierarchical" in plan
        assert "no disparity was detected" in plan

    def test_it_carries_all_four_hashes(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        for value in (cfg.cohort_hash, cfg.split_hash, cfg.model_hash,
                      cfg.analysis_hash):
            assert value in plan

    def test_it_states_the_positivity_bounds(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        positivity = cfg.analysis["positivity"]
        for key in ("min_positives_per_cell", "max_reweight_ratio",
                    "max_reweight_distance", "max_dropped_share"):
            assert str(positivity[key]) in plan

    def test_it_records_the_design_inversion(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "before any result" in plan

    def test_it_states_the_causal_ceiling(self, cfg, tiers, coupling, cohorts):
        plan = self._plan(cfg, tiers, coupling, cohorts)
        assert "does not establish" in plan
        assert "confounding by indication" in plan.lower()