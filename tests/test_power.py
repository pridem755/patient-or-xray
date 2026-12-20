from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.stats.power import (
    PowerError,
    add_age_group,
    apply_coarsening_ladder,
    assign_tiers,
    cell_positive_counts,
    closed_form_power,
    evaluate_cells,
    minimum_detectable_effect,
    simulate_power,
)

LABELS = ["Cardiomegaly", "Pneumonia", "No Finding"]


def make_cohort(site="mimic-cxr", n=400, seed=0):
    """A synthetic cohort with a common label and a rare one."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)],
        "site": site,
        "view": rng.choice(["AP", "PA"], n),
        "sex": rng.choice(["Female", "Male"], n),
        "age": rng.integers(20, 90, n).astype(float),
        "age_bin": rng.choice(["18-39", "40-59", "60-79", "80+"], n),
        "Cardiomegaly": rng.binomial(1, 0.5, n).astype(float),   # Give ample positives.
        "Pneumonia": rng.binomial(1, 0.01, n).astype(float),     # Give Pneumonia few positives.
        "No Finding": rng.binomial(1, 0.5, n).astype(float),
    })


class TestSimulatePower:
    def test_agrees_with_closed_form_in_the_large_sample_regime(self):
        """Where the normal approximation is sound, simulation must match it."""
        rng = np.random.default_rng(0)
        sim = simulate_power(3000, 3000, 0.30, 0.36, replicates=6000, rng=rng)
        exact = closed_form_power(3000, 3000, 0.30, 0.36)
        assert abs(sim - exact) < 0.03

    def test_power_increases_with_effect_size(self):
        rng = np.random.default_rng(1)
        small = simulate_power(500, 500, 0.30, 0.32, rng=rng)
        large = simulate_power(500, 500, 0.30, 0.45, rng=rng)
        assert large > small

    def test_power_increases_with_sample_size(self):
        rng = np.random.default_rng(2)
        few = simulate_power(50, 50, 0.30, 0.40, rng=rng)
        many = simulate_power(5000, 5000, 0.30, 0.40, rng=rng)
        assert many > few

    def test_null_effect_rejects_at_about_alpha(self):
        """With no true difference, rejection should sit near the nominal level."""
        rng = np.random.default_rng(3)
        power = simulate_power(2000, 2000, 0.30, 0.30, alpha=0.05,
                               replicates=8000, rng=rng)
        assert 0.02 < power < 0.09

    def test_empty_group_has_no_power(self):
        assert simulate_power(0, 100, 0.3, 0.5) == 0.0

    def test_deterministic_under_a_seed(self):
        a = simulate_power(200, 200, 0.3, 0.4, rng=np.random.default_rng(7))
        b = simulate_power(200, 200, 0.3, 0.4, rng=np.random.default_rng(7))
        assert a == b

    def test_invalid_rate_rejected(self):
        with pytest.raises(PowerError, match="rates must lie"):
            simulate_power(10, 10, 0.3, 1.5)


class TestMinimumDetectableEffect:
    def test_more_positives_detect_smaller_gaps(self):
        rng = np.random.default_rng(0)
        big = minimum_detectable_effect(5000, 5000, replicates=800, rng=rng)
        small = minimum_detectable_effect(150, 150, replicates=800, rng=rng)
        assert big < small

    def test_matches_closed_form_mde_when_large(self):
        """Cross-check against the analytic MDE in the regime it is valid."""
        rng = np.random.default_rng(1)
        mde = minimum_detectable_effect(4000, 4000, baseline=0.30,
                                        replicates=1500, rng=rng)
        analytic = next(
            d / 1000 for d in range(1, 500)
            if closed_form_power(4000, 4000, 0.30, 0.30 + d / 1000) >= 0.80
        )
        assert abs(mde - analytic) < 0.02

    def test_tiny_cells_are_undetectable(self):
        assert np.isnan(minimum_detectable_effect(1, 1))
        assert np.isnan(minimum_detectable_effect(0, 500))

    def test_result_lies_in_the_feasible_range(self):
        rng = np.random.default_rng(2)
        mde = minimum_detectable_effect(300, 300, baseline=0.30, rng=rng)
        assert 0 < mde < 0.71

    def test_invalid_baseline_rejected(self):
        with pytest.raises(PowerError, match="baseline"):
            minimum_detectable_effect(100, 100, baseline=0.0)


class TestCellCounts:
    """Cells are now one per site x label, split by acquisition rather than demography."""

    def test_counts_positives_not_patients(self):
        """Precision comes from positives; cohort size is irrelevant to the gate."""
        frame = make_cohort(n=1000)
        counts = cell_positive_counts(frame, ["Pneumonia"])       # Count cells for the 1% label.
        row = counts.iloc[0]
        assert row["n_a"] + row["n_b"] < 100 < len(frame)

    def test_one_row_per_label(self):
        """The whole positive cohort splits two ways, not eight."""
        frame = make_cohort(n=4000)
        counts = cell_positive_counts(frame, ["Cardiomegaly", "Pneumonia"])
        assert len(counts) == 2
        assert set(counts.label) == {"Cardiomegaly", "Pneumonia"}

    def test_arms_are_the_acquisition_levels(self):
        counts = cell_positive_counts(make_cohort(n=4000), ["Cardiomegaly"])
        row = counts.iloc[0]
        assert row["stratum"] == "view"
        assert (row["level_a"], row["level_b"]) == ("PA", "AP")

    def test_demographic_imbalance_between_arms_is_reported(self):
        """Standardisation has to close this, so it is visible before the analysis."""
        counts = cell_positive_counts(make_cohort(n=6000), ["Cardiomegaly"],
                                      adjust_for=["age_group", "sex"])
        columns = [c for c in counts.columns if "_in_" in c]
        assert any("age_group" in c for c in columns)
        assert any("sex" in c for c in columns)

    def test_age_group_derived_when_absent(self):
        frame = make_cohort(n=2000).drop(columns=["age_group"], errors="ignore")
        counts = cell_positive_counts(frame, ["Cardiomegaly"],
                                      adjust_for=["age_group"], age_threshold=65)
        assert any("age_group" in c for c in counts.columns)

    def test_missing_exposure_column_raises(self):
        frame = make_cohort(n=500).drop(columns=["view"])
        with pytest.raises(PowerError, match="view"):
            cell_positive_counts(frame, ["Cardiomegaly"])

    def test_cells_are_far_larger_than_the_demographic_design_allowed(self):
        """The point of the inversion: the gate stops being the binding constraint."""
        frame = make_cohort(n=40000)
        counts = cell_positive_counts(frame, ["Cardiomegaly"])
        row = counts.iloc[0]
        assert min(row["n_a"], row["n_b"]) > 1000


class TestEvaluateCells:
    def test_rare_labels_are_not_powered(self):
        """A 10-point gap needs cells in the low thousands, not the low hundreds."""
        counts = cell_positive_counts(make_cohort(n=12000), LABELS)
        table = evaluate_cells(counts, replicates=400, seed=0)
        rare = table[table.label == "Pneumonia"]
        common = table[table.label == "Cardiomegaly"]
        assert not rare.powered.any()
        assert common.powered.any()

    def test_reproducible_across_runs(self):
        counts = cell_positive_counts(make_cohort(), LABELS)
        a = evaluate_cells(counts, replicates=300, seed=11)
        b = evaluate_cells(counts, replicates=300, seed=11)
        pd.testing.assert_frame_equal(a, b)

    def test_meaningful_effect_threshold_governs_the_verdict(self):
        counts = cell_positive_counts(make_cohort(n=600), LABELS)
        strict = evaluate_cells(counts, replicates=400, seed=0, meaningful_effect=0.02)
        lax = evaluate_cells(counts, replicates=400, seed=0, meaningful_effect=0.50)
        assert lax.powered.sum() >= strict.powered.sum()


class TestCoarseningLadder:
    LADDER = ["demote_label_to_exploratory", "report_descriptively_only"]

    def test_unknown_rung_rejected(self):
        with pytest.raises(PowerError, match="unknown coarsening"):
            apply_coarsening_ladder({"s": make_cohort()}, LABELS, ["invent_something"])

    def test_data_derived_age_pooling_is_rejected(self):
        """A median taken from the cohorts would make the contrast data-dependent."""
        with pytest.raises(PowerError, match="Stratum pooling is no longer a rung"):
            apply_coarsening_ladder({"s": make_cohort()}, LABELS,
                                    ["pool_age_bins_to_median_split"])

    def test_ladder_returns_a_table_and_a_rung_per_label(self):
        cohorts = {"mimic-cxr": make_cohort("mimic-cxr", 800, seed=1)}
        table, applied = apply_coarsening_ladder(
            cohorts, LABELS, self.LADDER, replicates=300, seed=0
        )
        assert set(applied) == set(LABELS)
        assert set(table.columns) >= {"site", "label", "stratum", "mde", "powered"}

    def test_hopeless_label_is_demoted(self):
        cohorts = {"mimic-cxr": make_cohort("mimic-cxr", 400, seed=2)}
        _, applied = apply_coarsening_ladder(
            cohorts, LABELS, self.LADDER, replicates=300, seed=0
        )
        assert applied["Pneumonia"] in {
            "demote_label_to_exploratory", "report_descriptively_only"
        }


class TestTierAssignment:
    def _table(self, powered_by_label):
        rows = []
        for label, flags in powered_by_label.items():
            for site, ok in flags.items():
                rows.append({"site": site, "label": label, "view": "AP",
                             "stratum": "sex", "mde": 0.05 if ok else 0.4,
                             "powered": ok})
        return pd.DataFrame(rows)

    def test_all_cells_powered_is_primary(self):
        table = self._table({"Cardiomegaly": {"a": True, "b": True}})
        tiers = assign_tiers(table, ["Cardiomegaly"])
        assert tiers.iloc[0].tier == "primary"

    def test_partial_power_is_exploratory(self):
        table = self._table({"Edema": {"a": True, "b": False}})
        tiers = assign_tiers(table, ["Edema"])
        assert tiers.iloc[0].tier == "exploratory"
        assert "1/2 cells" in tiers.iloc[0].reason

    def test_no_power_anywhere_is_descriptive(self):
        table = self._table({"Pneumonia": {"a": False, "b": False}})
        tiers = assign_tiers(table, ["Pneumonia"])
        assert tiers.iloc[0].tier == "descriptive"

    def test_secondary_lane_never_reaches_primary(self):
        """No Finding has inverted error semantics; it cannot join the family."""
        table = self._table({"No Finding": {"a": True, "b": True}})
        tiers = assign_tiers(table, ["No Finding"], secondary_lane=["No Finding"])
        assert tiers.iloc[0].tier == "exploratory"
        assert "inverted" in tiers.iloc[0].reason

    def test_absent_label_is_descriptive_not_an_error(self):
        tiers = assign_tiers(pd.DataFrame(columns=["site", "label", "powered", "mde"]),
                             ["Ghost"])
        assert tiers.iloc[0].tier == "descriptive"

    def test_tiers_are_ordered_primary_first(self):
        table = pd.concat([
            self._table({"Pneumonia": {"a": False}}),
            self._table({"Cardiomegaly": {"a": True}}),
        ])
        tiers = assign_tiers(table, ["Pneumonia", "Cardiomegaly"])
        assert list(tiers.tier) == ["primary", "descriptive"]


class TestInferentialSites:
    """A descriptive site must not demote a label powered where it counts."""

    def _table(self, flags):
        return pd.DataFrame([
            {"site": site, "label": label, "view": "AP", "stratum": "sex",
             "mde": 0.05 if ok else 0.4, "powered": ok}
            for label, sites in flags.items() for site, ok in sites.items()
        ])

    def test_descriptive_site_does_not_gate(self):
        table = self._table({"Cardiomegaly": {"mimic-cxr": True, "site-b": True,
                                              "site-c": False}})
        without = assign_tiers(table, ["Cardiomegaly"])
        with_gate = assign_tiers(table, ["Cardiomegaly"],
                                 inferential_sites=["mimic-cxr", "site-b"])
        assert without.iloc[0].tier == "exploratory"      # Confirm the ungated site drags it down.
        assert with_gate.iloc[0].tier == "primary"        # Confirm gating uses the two cells.

    def test_excluded_site_cells_are_still_reported(self):
        table = self._table({"Cardiomegaly": {"mimic-cxr": True, "site-b": True,
                                              "site-c": False}})
        tiers = assign_tiers(table, ["Cardiomegaly"],
                             inferential_sites=["mimic-cxr", "site-b"])
        assert tiers.iloc[0].n_cells == 3          # Expect every cell counted.
        assert tiers.iloc[0].n_gating_cells == 2   # Expect only two cells to decide the tier.

    def test_failure_at_an_inferential_site_still_demotes(self):
        table = self._table({"Edema": {"mimic-cxr": False, "site-b": True,
                                       "site-c": True}})
        tiers = assign_tiers(table, ["Edema"], inferential_sites=["mimic-cxr", "site-b"])
        assert tiers.iloc[0].tier == "exploratory"

    def test_unknown_inferential_site_raises(self):
        table = self._table({"Edema": {"mimic-cxr": True}})
        with pytest.raises(PowerError, match="no cells from inferential_sites"):
            assign_tiers(table, ["Edema"], inferential_sites=["padchest"])


class TestAgeGroup:
    """The inferential age split is a fixed clinical value, not a data quantile."""

    def test_threshold_split_is_correct(self):
        df = pd.DataFrame({"age": [30.0, 64.9, 65.0, 90.0]})
        groups = list(add_age_group(df)["age_group"])
        assert groups == ["<65", "<65", ">=65", ">=65"]

    def test_threshold_does_not_depend_on_the_data(self):
        """Two cohorts with very different age distributions split identically."""
        young = add_age_group(pd.DataFrame({"age": [20.0, 30.0, 40.0]}))
        old = add_age_group(pd.DataFrame({"age": [70.0, 80.0, 90.0]}))
        assert set(young["age_group"]) == {"<65"}
        assert set(old["age_group"]) == {">=65"}

    def test_missing_age_column_raises(self):
        with pytest.raises(PowerError, match="age"):
            add_age_group(pd.DataFrame({"sex": ["Male"]}))

    def test_derived_automatically_when_absent(self):
        """Still derived, but now for adjustment rather than to define cells.

        The stratum column names the exposure now, so age appears in the imbalance
        columns rather than as a comparison of its own.
        """
        cohort = make_cohort().drop(columns=["age_bin"])
        counts = cell_positive_counts(cohort, LABELS, adjust_for=["age_group"])
        assert set(counts.stratum) == {"view"}
        assert any("age_group" in column for column in counts.columns)


class TestLadderRespectsInferentialSites:
    """A descriptive site must not trigger a demotion."""

    LADDER = ["demote_label_to_exploratory", "report_descriptively_only"]

    def _cohorts(self):
        """Two rich sites and one thin one, all with the same labels."""
        rich_a = make_cohort("mimic-cxr", 30000, seed=1)
        rich_b = make_cohort("site-b", 30000, seed=2)
        thin = make_cohort("site-c", 300, seed=3)
        return {"mimic-cxr": rich_a, "site-b": rich_b, "site-c": thin}

    def test_thin_site_demotes_everything_when_not_excluded(self):
        _, applied = apply_coarsening_ladder(
            self._cohorts(), ["Cardiomegaly"], self.LADDER, replicates=400, seed=0
        )
        assert applied["Cardiomegaly"] == "demote_label_to_exploratory"

    def test_thin_site_does_not_demote_when_descriptive(self):
        _, applied = apply_coarsening_ladder(
            self._cohorts(), ["Cardiomegaly"], self.LADDER,
            inferential_sites=["mimic-cxr", "site-b"], replicates=400, seed=0,
        )
        assert applied["Cardiomegaly"] == "none"

    def test_failure_at_an_inferential_site_still_demotes(self):
        cohorts = self._cohorts()
        cohorts["mimic-cxr"] = make_cohort("mimic-cxr", 300, seed=4)   # Thin the remaining site.
        _, applied = apply_coarsening_ladder(
            cohorts, ["Cardiomegaly"], self.LADDER,
            inferential_sites=["mimic-cxr", "site-b"], replicates=400, seed=0,
        )
        assert applied["Cardiomegaly"] == "demote_label_to_exploratory"

    def test_unknown_inferential_site_raises(self):
        with pytest.raises(PowerError, match="no cells from inferential_sites"):
            apply_coarsening_ladder(
                self._cohorts(), ["Cardiomegaly"], self.LADDER,
                inferential_sites=["padchest"], replicates=200, seed=0,
            )


class TestStrataMatchTheAnalysis:
    """The gate must report imbalance over the strata standardisation reweights."""

    def test_the_age_bands_match_fairness(self):
        from pxr.stats.fairness import DEFAULT_AGE_BANDS as fairness_bands
        from pxr.stats.power import DEFAULT_AGE_BANDS as power_bands

        assert power_bands == fairness_bands

    def test_the_band_labels_match_fairness(self):
        from pxr.stats.fairness import DEFAULT_AGE_BAND_LABELS as fairness_labels
        from pxr.stats.power import DEFAULT_AGE_BAND_LABELS as power_labels

        assert power_labels == fairness_labels

    def test_the_config_names_the_same_strata_throughout(self):
        from pxr.config import load_config
        from pxr.stats.fairness import DEFAULT_ADJUSTMENT_STRATA

        cfg = load_config("config/study_config.yaml")
        assert tuple(cfg.analysis["adjust_for"]) == DEFAULT_ADJUSTMENT_STRATA
        assert (tuple(cfg.analysis["positivity"]["strata"])
                == DEFAULT_ADJUSTMENT_STRATA)

    def test_add_age_band_agrees_with_fairness(self):
        from pxr.stats.fairness import add_age_band as fairness_band
        from pxr.stats.power import add_age_band as power_band

        frame = pd.DataFrame({"age": [20.0, 45.0, 70.0, 85.0]})
        assert list(power_band(frame).age_band) == list(fairness_band(frame).age_band)

    def test_imbalance_is_reported_over_the_bands(self):
        frame = make_cohort(n=6000)
        counts = cell_positive_counts(frame, ["Cardiomegaly"],
                                      adjust_for=["age_band", "sex"])
        columns = [c for c in counts.columns if "age_band=" in c]
        assert len(columns) == 8      # Expect four bands x two arms.

    def test_an_out_of_range_age_leaves_the_band_missing(self):
        from pxr.stats.power import add_age_band

        banded = add_age_band(pd.DataFrame({"age": [15.0, 45.0, 130.0]}))
        assert banded.age_band.isna().sum() == 2

    def test_missing_age_column_raises(self):
        from pxr.stats.power import add_age_band

        with pytest.raises(PowerError, match="age"):
            add_age_band(pd.DataFrame({"sex": ["Male"]}))


class TestSupplementaryContrastsAreMarked:
    """Demographic contrasts no longer define inferential cells."""

    def test_the_constant_is_renamed(self):
        import pxr.stats.power as power

        assert "SUPPLEMENTARY_CONTRASTS" in power.__all__
        assert "DEFAULT_CONTRASTS" not in power.__all__

    def test_the_exposure_is_the_default(self):
        from pxr.stats.power import DEFAULT_EXPOSURE, DEFAULT_EXPOSURE_LEVELS

        assert DEFAULT_EXPOSURE == "view"
        assert DEFAULT_EXPOSURE_LEVELS == ("PA", "AP")

    def test_cells_are_one_per_label(self):
        counts = cell_positive_counts(make_cohort(n=4000),
                                      ["Cardiomegaly", "Pneumonia"])
        assert len(counts) == 2
        assert set(counts.stratum) == {"view"}


class TestPoweredTestMatchesReportedTest:
    """The gate must power the test Notebook 09 runs."""

    def test_simulated_power_agrees_with_two_proportion_test(self):
        from pxr.stats.fairness import two_proportion_test
        from pxr.stats.power import simulate_power

        rng = np.random.default_rng(0)
        n_a = n_b = 2000
        p_a, p_b = 0.30, 0.36
        hits = 0
        trials = 300
        for _ in range(trials):
            x_a, x_b = rng.binomial(n_a, p_a), rng.binomial(n_b, p_b)
            frame = pd.DataFrame({
                "view": ["PA"] * n_a + ["AP"] * n_b,
                "Cardiomegaly_true": np.ones(n_a + n_b),
                "Cardiomegaly_predicted": np.concatenate([
                    np.zeros(x_a), np.ones(n_a - x_a),
                    np.zeros(x_b), np.ones(n_b - x_b),
                ]),
            })
            hits += two_proportion_test(frame, "Cardiomegaly")["p_value"] < 0.05
        simulated = simulate_power(n_a, n_b, p_a, p_b, replicates=20000,
                                   rng=np.random.default_rng(1))
        assert abs(hits / trials - simulated) < 0.05


class TestTwoSidedDetectableEffect:
    """Both directions are searched and the harder one returned."""

    def test_it_is_symmetric_about_a_half(self):
        """A one-sided search would give very different answers here."""
        rng = np.random.default_rng(0)
        low = minimum_detectable_effect(3000, 3000, baseline=0.15,
                                        replicates=8000, rng=rng)
        high = minimum_detectable_effect(3000, 3000, baseline=0.85,
                                         replicates=8000, rng=rng)
        assert abs(low - high) < 0.01

    def test_a_larger_sample_detects_a_smaller_effect(self):
        rng = np.random.default_rng(0)
        small = minimum_detectable_effect(300, 300, baseline=0.30,
                                          replicates=8000, rng=rng)
        large = minimum_detectable_effect(6000, 6000, baseline=0.30,
                                          replicates=8000, rng=rng)
        assert large < small

    def test_the_search_is_stable_across_seeds(self):
        """A label near the cutoff must not be classified by simulation noise."""
        values = [
            minimum_detectable_effect(3000, 3000, baseline=0.30, replicates=20000,
                                      rng=np.random.default_rng(seed))
            for seed in range(4)
        ]
        assert max(values) - min(values) < 0.002


class TestSupplementaryAgeGroup:
    """A missing age must not fall silently into the older group."""

    def test_a_missing_age_raises(self):
        from pxr.stats.power import add_age_group

        with pytest.raises(PowerError, match="no age"):
            add_age_group(pd.DataFrame({"age": [40.0, np.nan]}))

    def test_it_can_be_dropped_explicitly(self):
        from pxr.stats.power import add_age_group

        kept = add_age_group(pd.DataFrame({"age": [40.0, np.nan, 70.0]}),
                             on_missing="drop")
        assert len(kept) == 2
        assert set(kept.age_group) == {"<65", ">=65"}

    def test_an_unknown_mode_raises(self):
        from pxr.stats.power import add_age_group

        with pytest.raises(PowerError, match="on_missing"):
            add_age_group(pd.DataFrame({"age": [40.0]}), on_missing="ignore")

    def test_the_threshold_is_applied(self):
        from pxr.stats.power import add_age_group

        banded = add_age_group(pd.DataFrame({"age": [64.0, 65.0]}), 65)
        assert list(banded.age_group) == ["<65", ">=65"]

class TestMdeSeedStability:
    def _cells(self):
        return pd.DataFrame({"label": ["big", "small"], "n_a": [3000, 300],
                             "n_b": [3000, 300]})

    def test_one_row_per_label_and_seed(self):
        from pxr.stats.power import mde_seed_stability

        per_seed, summary = mde_seed_stability(self._cells(), meaningful_effect=0.06,
                                               seeds=range(3), replicates=500)
        assert len(per_seed) == 6 and list(summary.label) == ["big", "small"]
        assert (summary.seeds == 3).all()

    def test_a_large_cell_always_clears_and_a_small_one_never(self):
        from pxr.stats.power import mde_seed_stability

        _, summary = mde_seed_stability(self._cells(), meaningful_effect=0.06,
                                        seeds=range(4), replicates=1000)
        summary = summary.set_index("label")
        assert summary.loc["big", "share_clearing"] == 1.0
        assert summary.loc["small", "share_clearing"] == 0.0
        assert summary.loc["big", "closed_form_power_worse_direction"] > 0.8

    def test_a_seed_reproduces_the_direct_call(self):
        from pxr.stats.power import mde_seed_stability, minimum_detectable_effect

        per_seed, _ = mde_seed_stability(self._cells().iloc[:1], meaningful_effect=0.06,
                                         seeds=[7], replicates=500)
        direct = minimum_detectable_effect(3000, 3000, replicates=500,
                                           rng=np.random.default_rng(7))
        assert per_seed.mde.iloc[0] == direct

    def test_a_label_does_not_depend_on_its_neighbours(self):
        from pxr.stats.power import mde_seed_stability

        alone, _ = mde_seed_stability(self._cells().iloc[1:], meaningful_effect=0.06,
                                      seeds=[1, 2], replicates=500)
        both, _ = mde_seed_stability(self._cells(), meaningful_effect=0.06,
                                     seeds=[1, 2], replicates=500)
        assert list(alone.mde) == list(both[both.label == "small"].mde)

    def test_missing_columns_are_refused(self):
        from pxr.stats.power import PowerError, mde_seed_stability

        with pytest.raises(PowerError):
            mde_seed_stability(pd.DataFrame({"label": ["x"]}), meaningful_effect=0.06,
                               seeds=[1])
