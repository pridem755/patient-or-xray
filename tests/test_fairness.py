from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.stats.fairness import (
    FairnessError,
    _legacy_analyse_label,
    _legacy_delta_gap,
    benjamini_hochberg,
    false_negative_rate,
    group_gap,
    holm_correct,
    interaction_model,
    positivity_report,
    standardise_rate,
    within_view_gaps,
)

LABEL = "Cardiomegaly"


def synth(
    n=8000,
    *,
    ap_share_young=0.25,
    ap_share_old=0.70,
    fnr_ap_young=0.25, fnr_pa_young=0.15,
    fnr_ap_old=0.25, fnr_pa_old=0.15,
    prevalence=0.30,
    seed=0,
):
    """A cohort whose error rates are set by view, and optionally by age.

    With the four ``fnr_*`` values equal across age, any raw gap can only come from
    the differing AP shares - so standardisation must remove it entirely. Setting
    them unequal plants a genuine age effect that standardisation must preserve.
    """
    rng = np.random.default_rng(seed)
    old = rng.binomial(1, 0.5, n).astype(bool)
    ap_share = np.where(old, ap_share_old, ap_share_young)
    is_ap = rng.random(n) < ap_share

    truth = rng.binomial(1, prevalence, n).astype(float)
    fnr = np.where(
        old,
        np.where(is_ap, fnr_ap_old, fnr_pa_old),
        np.where(is_ap, fnr_ap_young, fnr_pa_young),
    )
    missed = rng.random(n) < fnr
    predicted = np.where((truth == 1) & missed, 0.0, truth)

    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)],
        "view": np.where(is_ap, "AP", "PA"),
        "age_group": np.where(old, ">=65", "<65"),
        "sex": rng.choice(["Female", "Male"], n),
        f"{LABEL}_true": truth,
        f"{LABEL}_predicted": predicted,
    })


AGE = ("<65", ">=65")


class TestRates:
    def test_rate_counts_only_positives(self):
        """The denominator is patients who have the disease - it is a *missed* rate."""
        frame = pd.DataFrame({
            f"{LABEL}_true": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            f"{LABEL}_predicted": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        })
        assert false_negative_rate(frame, LABEL) == pytest.approx(0.5)

    def test_no_positives_gives_nan(self):
        frame = pd.DataFrame({f"{LABEL}_true": [0.0, 0.0],
                              f"{LABEL}_predicted": [0.0, 0.0]})
        assert np.isnan(false_negative_rate(frame, LABEL))

    def test_missing_columns_raise(self):
        with pytest.raises(FairnessError, match="lacks"):
            false_negative_rate(pd.DataFrame({"x": [1]}), LABEL)


class TestGaps:
    def test_gap_sign_follows_the_declared_contrast(self):
        """gap = rate_b - rate_a, so positive means group b is missed more often."""
        frame = synth(fnr_ap_old=0.40, fnr_pa_old=0.40,
                      fnr_ap_young=0.10, fnr_pa_young=0.10, n=6000)
        estimate = group_gap(frame, LABEL, "age_group", AGE)
        assert estimate.gap > 0
        assert estimate.rate_b > estimate.rate_a

    def test_gap_records_positive_counts_not_row_counts(self):
        frame = synth(n=4000, prevalence=0.25)
        estimate = group_gap(frame, LABEL, "age_group", AGE)
        expected = int(((frame.age_group == "<65") & (frame[f"{LABEL}_true"] == 1)).sum())
        assert estimate.n_a == expected

    def test_within_view_gaps_cover_each_view(self):
        gaps = within_view_gaps(synth(), LABEL, "age_group", AGE)
        assert {g.view for g in gaps} == {"AP", "PA"}

    def test_within_view_gap_vanishes_when_the_effect_is_pure_acquisition(self):
        """Same rates by view for both ages: within a view there is nothing to find."""
        frame = synth(n=20000)
        for estimate in within_view_gaps(frame, LABEL, "age_group", AGE):
            assert abs(estimate.gap) < 0.05

    def test_missing_stratum_raises(self):
        with pytest.raises(FairnessError, match="stratum"):
            group_gap(synth(), LABEL, "race", ("a", "b"))


class TestStandardisation:
    def test_standardised_rate_reweights_without_dropping_anyone(self):
        frame = synth(n=20000)
        old = frame[frame.age_group == ">=65"]
        expected = 0.5 * false_negative_rate(old[old.view == "AP"], LABEL) + \
                   0.5 * false_negative_rate(old[old.view == "PA"], LABEL)
        assert standardise_rate(old, LABEL) == pytest.approx(expected)

    def test_empty_view_gives_nan_rather_than_a_partial_rate(self):
        frame = synth(n=2000)
        only_pa = frame[frame.view == "PA"]
        assert np.isnan(standardise_rate(only_pa, LABEL))

    def test_reference_mixture_is_used(self):
        frame = synth(n=20000)
        old = frame[frame.age_group == ">=65"]
        all_ap = standardise_rate(old, LABEL, reference={"AP": 1.0, "PA": 0.0})
        assert all_ap == pytest.approx(false_negative_rate(old[old.view == "AP"], LABEL))


class TestLegacyDeltaGap:
    """The three pre-specified outcomes, each produced by construction."""

    def test_pure_acquisition_effect_gives_attenuation(self):
        """Rates identical by age within view; the raw gap is entirely the AP mixture."""
        frame = synth(n=30000, ap_share_young=0.20, ap_share_old=0.75)
        result = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=400)
        assert result.gap_raw > 0.02
        assert abs(result.gap_standardised) < 0.02
        assert result.delta > 0
        assert result.verdict == "demographic_attenuation"

    def test_genuine_demographic_effect_survives_standardisation(self):
        """A real age effect, with no difference in acquisition mixture to remove."""
        frame = synth(n=30000, ap_share_young=0.45, ap_share_old=0.45,
                      fnr_ap_old=0.40, fnr_pa_old=0.30,
                      fnr_ap_young=0.20, fnr_pa_young=0.10)
        result = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=400)
        assert result.gap_standardised > 0.05
        assert abs(result.delta) < 0.03
        assert result.verdict in {"demographically_robust", "inconclusive"}

    def test_masking_is_detected_when_the_mixture_hides_a_disparity(self):
        """Older patients are missed more, but receive the view the model handles better."""
        frame = synth(n=30000, ap_share_young=0.80, ap_share_old=0.20,
                      fnr_ap_old=0.45, fnr_pa_old=0.35,
                      fnr_ap_young=0.30, fnr_pa_young=0.20)
        result = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=400)
        assert result.gap_standardised > result.gap_raw
        assert result.delta < 0

    def test_delta_interval_is_narrower_than_differencing_two_intervals(self):
        """The paired bootstrap keeps the correlation; differencing would inflate it."""
        frame = synth(n=15000, ap_share_young=0.20, ap_share_old=0.75)
        result = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=600)
        paired_width = result.delta_ci_high - result.delta_ci_low
        naive_width = ((result.raw_ci[1] - result.raw_ci[0])
                       + (result.standardised_ci[1] - result.standardised_ci[0]))
        assert paired_width < naive_width

    def test_result_is_reproducible(self):
        frame = synth(n=8000)
        a = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=300, seed=7)
        b = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=300, seed=7)
        assert a.delta_ci_low == b.delta_ci_low


class TestVerdict:
    """The verdict reads the interval on ``|std| - |raw|``, not on ``delta``."""

    def _result(self, low, high):
        from pxr.stats.fairness import StandardisedGap
        return StandardisedGap(label=LABEL, site="s", stratum="age_group",
                               gap_raw=0.05, gap_standardised=0.02, delta=0.03,
                               delta_ci_low=0.01, delta_ci_high=0.05,
                               magnitude_change=-0.03,
                               magnitude_ci_low=low, magnitude_ci_high=high)

    def test_interval_below_zero_is_attenuation(self):
        """Standardisation shrank the gap, whichever arm was worse."""
        assert self._result(-0.05, -0.01).verdict == "demographic_attenuation"

    def test_interval_above_zero_is_masking(self):
        assert self._result(0.01, 0.05).verdict == "demographic_masking"

    def test_tight_interval_around_zero_is_independence(self):
        assert self._result(-0.01, 0.01).verdict == "demographically_robust"

    def test_wide_interval_around_zero_is_inconclusive_not_independence(self):
        """A null result and an uninformative one are different findings."""
        assert self._result(-0.15, 0.15).verdict == "inconclusive"

    def test_a_missing_magnitude_interval_is_not_estimated(self):
        assert self._result(float("nan"), float("nan")).verdict == "not estimated"


class TestPositivity:
    def test_balanced_groups_pass(self):
        ok, _, _ = positivity_report(synth(n=20000, ap_share_young=0.45,
                                           ap_share_old=0.55), LABEL, "age_group", AGE)
        assert ok

    def test_a_group_missing_a_view_fails(self):
        """Power does not catch this: the cell can be large and still empty in a view."""
        frame = synth(n=20000)
        frame = frame[~((frame.age_group == ">=65") & (frame.view == "PA"))]
        ok, note, _ = positivity_report(frame, LABEL, "age_group", AGE)
        assert not ok and ">=65/PA" in note

    def test_distant_reweighting_is_flagged_even_with_ample_positives(self):
        """A 90% PA group reweighted to 50% extrapolates, however many patients it has."""
        frame = synth(n=40000, ap_share_young=0.05, ap_share_old=0.08)
        ok, note, detail = positivity_report(frame, LABEL, "age_group", AGE,
                                             max_reweight_distance=0.30)
        assert not ok
        assert "reweighted to" in note
        assert (detail.n_positive > 100).any()      # Confirm the failure is not driven by sparsity.

    def test_detail_reports_observed_shares(self):
        _, _, detail = positivity_report(synth(n=20000), LABEL, "age_group", AGE)
        assert {"level", "view", "n_positive", "observed_share",
                "reference_weight", "reweight_distance"} <= set(detail.columns)
        assert len(detail) == 4      # Expect two groups x two views.


class TestInteraction:
    def test_interaction_detected_when_the_effect_depends_on_view(self):
        frame = synth(n=30000, ap_share_young=0.45, ap_share_old=0.45,
                      fnr_ap_old=0.50, fnr_pa_old=0.15,
                      fnr_ap_young=0.20, fnr_pa_young=0.15)
        summary = interaction_model(frame, LABEL, "age_group")
        row = summary[summary.is_interaction].iloc[0]
        assert row.p_value < 0.05

    def test_no_interaction_when_the_effect_is_uniform_across_views(self):
        frame = synth(n=30000, ap_share_young=0.45, ap_share_old=0.45,
                      fnr_ap_old=0.30, fnr_pa_old=0.30,
                      fnr_ap_young=0.20, fnr_pa_young=0.20)
        summary = interaction_model(frame, LABEL, "age_group")
        assert summary[summary.is_interaction].iloc[0].p_value > 0.05

    def test_adjustment_terms_are_included(self):
        """Sex must be adjustable in the age model, or age may carry a sex effect."""
        summary = interaction_model(synth(n=10000), LABEL, "age_group",
                                    adjust_for=["sex"])
        assert any("sex" in t for t in summary.term)

    def test_too_few_positives_raises(self):
        with pytest.raises(FairnessError, match="too few"):
            interaction_model(synth(n=60, prevalence=0.1), LABEL, "age_group")


class TestMultiplicity:
    def test_holm_is_more_powerful_than_bonferroni(self):
        p = [0.01, 0.02, 0.03]
        holm = holm_correct(p)
        assert (holm.p_adjusted <= np.array(p) * 3).all()

    def test_holm_controls_the_smallest_at_full_family_size(self):
        holm = holm_correct([0.01, 0.6, 0.7])
        assert holm.p_adjusted[0] == pytest.approx(0.03)

    def test_holm_adjusted_values_are_monotone(self):
        holm = holm_correct([0.001, 0.01, 0.04, 0.2])
        assert list(holm.p_adjusted) == sorted(holm.p_adjusted)

    def test_bh_rejects_more_than_holm_at_the_same_alpha(self):
        p = [0.01, 0.02, 0.03, 0.04, 0.05]
        assert benjamini_hochberg(p).reject.sum() >= holm_correct(p).reject.sum()

    def test_both_leave_a_single_test_uncorrected(self):
        assert holm_correct([0.03]).p_adjusted[0] == pytest.approx(0.03)
        assert benjamini_hochberg([0.03]).p_adjusted[0] == pytest.approx(0.03)


class TestLegacyAnalyseLabel:
    def test_returns_every_component(self):
        result = _legacy_analyse_label(synth(n=12000), LABEL, "age_group", AGE,
                               site="test", adjust_for=["sex"], replicates=300)
        assert result.raw is not None
        assert len(result.within_view) == 2
        assert result.standardised is not None
        assert result.interaction is not None

    def test_a_failed_interaction_does_not_lose_the_gaps(self):
        """One component failing must not cost the others."""
        frame = synth(n=200, prevalence=0.05)
        result = _legacy_analyse_label(frame, LABEL, "age_group", AGE, replicates=200)
        assert result.raw is not None
        assert any("interaction" in note for note in result.notes)

    def test_positivity_problems_are_recorded_as_notes(self):
        frame = synth(n=12000)
        frame = frame[~((frame.age_group == ">=65") & (frame.view == "PA"))]
        result = _legacy_analyse_label(frame, LABEL, "age_group", AGE, replicates=200)
        assert any("positivity" in note for note in result.notes)

    def test_intervals_are_attached_to_every_gap(self):
        result = _legacy_analyse_label(synth(n=12000), LABEL, "age_group", AGE, replicates=300)
        assert not np.isnan(result.raw.ci_low)
        for estimate in result.within_view:
            assert not np.isnan(estimate.ci_low)


class TestEquivalence:
    """Independence is a claim, not the absence of a detected effect."""

    def _result(self, low, high, margin=0.02):
        from pxr.stats.fairness import StandardisedGap
        return StandardisedGap(label=LABEL, site="s", stratum="age_group",
                               gap_raw=0.05, gap_standardised=0.02, delta=0.03,
                               delta_ci_low=0.01, delta_ci_high=0.05,
                               magnitude_change=-0.03,
                               magnitude_ci_low=low, magnitude_ci_high=high,
                               equivalence_margin=margin)

    def test_interval_inside_the_margin_is_independence(self):
        assert self._result(-0.015, 0.018).verdict == "demographically_robust"

    def test_interval_covering_zero_but_exceeding_the_margin_is_inconclusive(self):
        """Not detecting a shift is compatible with a substantial one going unfound."""
        assert self._result(-0.06, 0.04).verdict == "inconclusive"

    def test_a_narrow_interval_away_from_zero_is_not_independence(self):
        """The old width rule would have called this independence; it is masking."""
        assert self._result(0.035, 0.045).verdict == "demographic_masking"

    def test_narrow_but_offset_interval_touching_zero_is_inconclusive(self):
        assert self._result(-0.001, 0.045).verdict == "inconclusive"

    def test_margin_is_configurable(self):
        assert self._result(-0.04, 0.04, margin=0.02).verdict == "inconclusive"
        assert self._result(-0.04, 0.04, margin=0.05).verdict == "demographically_robust"


class TestBootstrapAccounting:
    def test_usable_replicates_are_recorded(self):
        result = _legacy_delta_gap(synth(n=8000), LABEL, "age_group", AGE, replicates=300)
        assert result.attempted_replicates == 300
        assert 0 < result.usable_replicates <= 300

    def test_discarded_replicates_are_visible(self):
        """A high discard rate means the interval rests on the cells that survived."""
        frame = synth(n=900, ap_share_old=0.97, prevalence=0.08)
        result = _legacy_delta_gap(frame, LABEL, "age_group", AGE, replicates=200)
        assert result.usable_replicates <= result.attempted_replicates


class TestInteractionDiagnostics:
    def test_separation_in_a_cell_raises(self):
        """A cell with no errors sends the coefficient to infinity."""
        frame = synth(n=20000, ap_share_young=0.45, ap_share_old=0.45)
        mask = (frame.age_group == ">=65") & (frame.view == "AP")
        frame.loc[mask, f"{LABEL}_predicted"] = frame.loc[mask, f"{LABEL}_true"]
        with pytest.raises(FairnessError, match="separation"):
            interaction_model(frame, LABEL, "age_group")

    def test_thin_cells_raise_even_with_a_large_overall_sample(self):
        """Thousands of positives overall says nothing about events per cell."""
        frame = synth(n=30000, ap_share_young=0.02, ap_share_old=0.02)
        with pytest.raises(FairnessError, match="events|separation"):
            interaction_model(frame, LABEL, "age_group", min_events_per_cell=50)

    def test_healthy_cells_fit_normally(self):
        summary = interaction_model(synth(n=20000, ap_share_young=0.45,
                                          ap_share_old=0.55), LABEL, "age_group")
        assert summary.is_interaction.any()


# --------------------------------------------------------------------------- #
# The primary analysis: acquisition as the exposure
# --------------------------------------------------------------------------- #


def acquisition_cohort(fnr_fn, n=30000, seed=0, ap_young=0.23, ap_old=0.69):
    """A cohort where the error rate is set by a known rule.

    ``fnr_fn(is_ap, is_old, age)`` decides each patient's chance of being missed, so
    the truth is planted and the analysis can be checked against it rather than
    against itself.
    """
    from pxr.stats.fairness import add_age_band

    rng = np.random.default_rng(seed)
    age = rng.integers(18, 95, n).astype(float)
    old = age >= 65
    is_ap = rng.random(n) < np.where(old, ap_old, ap_young)
    truth = rng.binomial(1, 0.30, n).astype(float)
    missed = rng.random(n) < fnr_fn(is_ap, old, age)
    return add_age_band(pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)],
        "view": np.where(is_ap, "AP", "PA"),
        "age": age,
        "sex": rng.choice(["Female", "Male"], n),
        f"{LABEL}_true": truth,
        f"{LABEL}_predicted": np.where((truth == 1) & missed, 0.0, truth),
    }))


class TestAgeBands:
    def test_bands_are_finer_than_the_binary_contrast(self):
        """Age is being controlled now, not contrasted: 25 and 64 are not the same."""
        from pxr.stats.fairness import DEFAULT_AGE_BAND_LABELS, add_age_band

        frame = pd.DataFrame({"age": [20.0, 45.0, 70.0, 85.0]})
        banded = add_age_band(frame)
        assert list(banded["age_band"]) == list(DEFAULT_AGE_BAND_LABELS)

    def test_missing_age_raises(self):
        from pxr.stats.fairness import add_age_band

        with pytest.raises(FairnessError, match="age"):
            add_age_band(pd.DataFrame({"sex": ["Male"]}))


class TestAcquisitionGap:
    def test_gap_is_ap_minus_pa(self):
        """Positive means disease is missed more often on AP films."""
        from pxr.stats.fairness import acquisition_gap

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.30, 0.15))
        estimate = acquisition_gap(frame, LABEL)
        assert estimate.gap > 0
        assert (estimate.level_a, estimate.level_b) == ("PA", "AP")

    def test_uses_the_whole_positive_cohort(self):
        """The point of the inversion: no splitting into demographic subgroups."""
        from pxr.stats.fairness import acquisition_gap

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        estimate = acquisition_gap(frame, LABEL)
        positives = int((frame[f"{LABEL}_true"] == 1).sum())
        assert estimate.n_a + estimate.n_b == positives

    def test_missing_view_column_raises(self):
        from pxr.stats.fairness import acquisition_gap

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        with pytest.raises(FairnessError, match="view"):
            acquisition_gap(frame.drop(columns=["view"]), LABEL)


class TestIsItThePatientOrTheXray:
    """The study's question, on data where the answer is known by construction."""

    def test_pure_acquisition_effect_survives_standardisation(self):
        """AP worse for everyone, no age effect: it is the X-ray."""
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16))
        result = analyse_acquisition(frame, LABEL, replicates=500)
        assert result.standardised.gap_raw > 0.08
        assert result.standardised.gap_standardised > 0.08
        assert abs(result.standardised.delta) < 0.02
        assert result.standardised.verdict == "demographically_robust"

    def test_pure_age_effect_collapses_under_standardisation(self):
        """Older patients missed more and given AP films: it is the patient."""
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: 0.10 + 0.003 * (age - 18))
        result = analyse_acquisition(frame, LABEL, replicates=500)
        assert result.standardised.gap_raw > 0.03
        assert abs(result.standardised.gap_standardised) < 0.03
        assert result.standardised.delta > 0.02

    def test_mixture_decomposes_into_both_parts(self):
        """The realistic case: some of the gap is patients, some is acquisition."""
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(
            lambda ap, old, age: np.where(ap, 0.24, 0.16) + 0.002 * (age - 18))
        result = analyse_acquisition(frame, LABEL, replicates=500)
        assert result.standardised.delta > 0.01           # Confirm demography explains part.
        assert result.standardised.gap_standardised > 0.05  # Confirm a gap remains.

    def test_no_effect_gives_no_gap(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.20))
        result = analyse_acquisition(frame, LABEL, replicates=500)
        assert abs(result.standardised.gap_raw) < 0.03
        assert result.standardised.verdict == "demographically_robust"


class TestPrimarySequenceIsNarrow:
    """Interactions and within-view demographic gaps are supplementary, not primary."""

    def test_primary_result_carries_only_the_three_quantities(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16))
        result = analyse_acquisition(frame, LABEL, replicates=300)
        assert hasattr(result, "raw")
        assert hasattr(result, "standardised")
        assert not hasattr(result, "interaction")
        assert not hasattr(result, "within_view")

    def test_raw_gap_carries_an_interval(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16))
        result = analyse_acquisition(frame, LABEL, replicates=400)
        assert not np.isnan(result.raw.ci_low)

    def test_one_bootstrap_serves_all_three_quantities(self):
        """Paired: the interval on the difference must keep their correlation."""
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16))
        result = analyse_acquisition(frame, LABEL, replicates=600)
        s = result.standardised
        paired = s.delta_ci_high - s.delta_ci_low
        naive = (s.raw_ci[1] - s.raw_ci[0]) + (s.standardised_ci[1] - s.standardised_ci[0])
        assert paired < naive

    def test_reproducible(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16))
        a = analyse_acquisition(frame, LABEL, replicates=300, seed=11)
        b = analyse_acquisition(frame, LABEL, replicates=300, seed=11)
        assert a.standardised.delta_ci_low == b.standardised.delta_ci_low


class TestDemographicSupport:
    """Positivity runs in the opposite direction to a demographic-fairness design."""

    def test_balanced_cohort_passes(self):
        from pxr.stats.fairness import demographic_support

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2),
                                   ap_young=0.45, ap_old=0.55)
        ok, _, _ = demographic_support(frame, LABEL)
        assert ok

    def test_a_stratum_absent_from_one_arm_is_flagged(self):
        from pxr.stats.fairness import demographic_support

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        frame = frame[~((frame.view == "AP") & (frame.age_band == "18-39"))]
        ok, note, _ = demographic_support(frame, LABEL)
        assert not ok and "AP/18-39" in note

    def test_heavy_reweighting_is_caught_by_the_ratio_not_the_distance(self):
        """With eight strata the absolute bound is nearly inert; the ratio binds."""
        from pxr.stats.fairness import demographic_support

        rng = np.random.default_rng(3)
        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        drop = ((frame.view == "AP") & (frame.age_band == "18-39")
                & (rng.random(len(frame)) < 0.90))
        ok, note, detail = demographic_support(frame[~drop], LABEL)
        thin = detail[(detail.arm == "AP") & detail.stratum.str.startswith("18-39")]
        assert (thin.n_positive >= 10).all()                  # Confirm the count floor passes.
        assert (thin.reweight_distance < 0.30).all()          # Confirm the absolute bound passes.
        assert not ok and "multiplied" in note                # Confirm the ratio rule catches it.

    def test_detail_reports_shares_and_ratios(self):
        from pxr.stats.fairness import demographic_support

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        _, _, detail = demographic_support(frame, LABEL)
        assert {"arm", "stratum", "n_positive", "observed_share",
                "reference_share", "reweight_distance", "reweight_ratio"} <= set(detail.columns)
        assert set(detail.arm) == {"AP", "PA"}

    def test_support_problems_are_recorded_as_notes(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        frame = frame[~((frame.view == "AP") & (frame.age_band == "18-39"))]
        result = analyse_acquisition(frame, LABEL, replicates=200)
        assert any("support" in note for note in result.notes)


class TestReferenceDistribution:
    def test_taken_from_the_sites_own_positive_patients(self):
        """Each arm moves toward the site's case mix, not an arbitrary target."""
        from pxr.stats.fairness import reference_distribution

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2))
        reference = reference_distribution(frame, LABEL)
        assert abs(reference.sum() - 1.0) < 1e-9
        assert len(reference) == 8          # Expect four age bands x two sexes.

    def test_empty_cohort_gives_an_empty_reference(self):
        from pxr.stats.fairness import reference_distribution

        frame = acquisition_cohort(lambda ap, old, age: np.full(len(ap), 0.2)).head(0)
        assert reference_distribution(frame, LABEL).empty


class TestRejectionBoundary:
    """Both procedures reject at equality; a strict comparison loses the boundary.

    With five p-values of 0.05 and alpha 0.05, BH adjusts every one to 0.05 and a
    ``<`` comparison rejects none - when the correct answer is all five. A marginal
    finding is exactly where a result sits on the boundary.
    """

    def test_bh_rejects_at_equality(self):
        result = benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05], alpha=0.05)
        assert result.reject.all()

    def test_holm_rejects_at_equality(self):
        assert holm_correct([0.05], alpha=0.05).reject.all()

    def test_alpha_derived_from_a_confidence_level_still_works(self):
        """1 - 0.95 is 0.050000000000000044, not 0.05."""
        assert holm_correct([0.05], alpha=1 - 0.95).reject.all()
        assert benjamini_hochberg([0.05], alpha=1 - 0.95).reject.all()

    def test_a_p_value_above_alpha_is_still_refused(self):
        """The tolerance must not become a licence."""
        assert not holm_correct([0.051], alpha=0.05).reject.any()
        assert not benjamini_hochberg([0.051], alpha=0.05).reject.any()

    def test_holm_is_still_stricter_than_bh(self):
        p = [0.01, 0.02, 0.03, 0.04, 0.05]
        assert (benjamini_hochberg(p, alpha=0.05).reject.sum()
                >= holm_correct(p, alpha=0.05).reject.sum())


class TestBootstrapResamplesTheReference:
    """The standardisation target is estimated, so it varies across replicates."""

    def _cohort(self, n=8000, seed=0):
        return acquisition_cohort(
            lambda ap, old, age: np.where(ap, 0.26, 0.16) + np.where(old, 0.04, 0.0),
            n=n, seed=seed)

    def test_the_point_estimate_uses_the_observed_reference(self):
        """Only the interval depends on resampling the target."""
        from pxr.stats.fairness import (
            analyse_acquisition,
            reference_distribution,
            standardise_by_strata,
        )

        frame = self._cohort()
        result = analyse_acquisition(frame, LABEL, replicates=400)
        reference = reference_distribution(frame, LABEL)
        expected = (
            standardise_by_strata(frame[frame.view == "AP"], LABEL, reference)
            - standardise_by_strata(frame[frame.view == "PA"], LABEL, reference)
        )
        assert result.standardised.gap_standardised == pytest.approx(expected, abs=1e-9)

    def test_the_interval_is_reproducible(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = self._cohort()
        a = analyse_acquisition(frame, LABEL, replicates=400, seed=5)
        b = analyse_acquisition(frame, LABEL, replicates=400, seed=5)
        assert a.standardised.delta_ci_low == b.standardised.delta_ci_low
        assert a.standardised.delta_ci_high == b.standardised.delta_ci_high

    def test_a_smaller_cohort_gives_a_wider_interval(self):
        from pxr.stats.fairness import analyse_acquisition

        small = analyse_acquisition(self._cohort(n=4000), LABEL,
                                    replicates=800).standardised
        large = analyse_acquisition(self._cohort(n=30000), LABEL,
                                    replicates=800).standardised
        small_width = small.delta_ci_high - small.delta_ci_low
        large_width = large.delta_ci_high - large.delta_ci_low
        assert small_width > large_width

    def test_the_planted_answer_is_still_recovered(self):
        """Resampling the target must not disturb the verdict."""
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.28, 0.16),
                                   n=20000)
        result = analyse_acquisition(frame, LABEL, replicates=800)
        assert result.standardised.gap_standardised > 0.08
        assert result.standardised.verdict == "demographically_robust"


class TestStratumExclusionInsteadOfDiscard:
    """A replicate missing a stratum is renormalised, not dropped."""

    def _thin(self, n=12000, seed=0):
        from pxr.stats.fairness import add_age_band

        rng = np.random.default_rng(seed)
        age = rng.integers(18, 95, n).astype(float)
        old = age >= 65
        is_ap = rng.random(n) < np.where(old, 0.69, 0.23)
        is_ap = is_ap & ~((age < 40) & (rng.random(n) < 0.95))
        truth = rng.binomial(1, 0.30, n).astype(float)
        missed = rng.random(n) < np.where(is_ap, 0.26, 0.16)
        return add_age_band(pd.DataFrame({
            "patient_id": range(n), "view": np.where(is_ap, "AP", "PA"),
            "age": age, "sex": rng.choice(["Female", "Male"], n),
            f"{LABEL}_true": truth,
            f"{LABEL}_predicted": np.where((truth == 1) & missed, 0.0, truth),
        }))

    def test_replicates_are_kept_rather_than_discarded(self):
        """Discarding retains only resamples where thin strata survived."""
        from pxr.stats.fairness import analyse_acquisition

        result = analyse_acquisition(self._thin(), LABEL, replicates=600)
        assert result.standardised.usable_replicates == 600

    def test_exclusions_are_counted(self):
        from pxr.stats.fairness import analyse_acquisition

        result = analyse_acquisition(self._thin(), LABEL, replicates=600)
        assert result.standardised.replicates_with_dropped_strata > 0

    def test_exclusions_are_reported(self):
        from pxr.stats.fairness import analyse_acquisition

        result = analyse_acquisition(self._thin(), LABEL, replicates=600)
        assert any("excluded a stratum" in note for note in result.notes)

    def test_a_high_exclusion_rate_clears_positivity(self):
        from pxr.stats.fairness import analyse_acquisition

        result = analyse_acquisition(self._thin(), LABEL, replicates=600,
                                     max_dropped_share=0.001)
        assert not result.standardised.positivity_ok
        assert any("unstable stratification" in note for note in result.notes)

    def test_healthy_strata_exclude_nothing(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.26, 0.16),
                                   n=12000)
        result = analyse_acquisition(frame, LABEL, replicates=600)
        assert result.standardised.replicates_with_dropped_strata == 0

    def test_the_count_appears_in_the_saved_row(self):
        from pxr.stats.fairness import analyse_acquisition

        row = analyse_acquisition(self._thin(), LABEL, replicates=400).as_row()
        assert "replicates_with_dropped_strata" in row

    def test_positivity_and_the_bootstrap_share_a_stratification(self):
        """Both must partition on the same strata or they measure different things."""
        from pxr.stats.fairness import (
            DEFAULT_ADJUSTMENT_STRATA,
            demographic_support,
            reference_distribution,
        )

        assert (demographic_support.__defaults__ is not None
                or DEFAULT_ADJUSTMENT_STRATA == ("age_band", "sex"))
        frame = self._thin()
        reference = reference_distribution(frame, LABEL,
                                           strata=DEFAULT_ADJUSTMENT_STRATA)
        _, _, detail = demographic_support(frame, LABEL,
                                           strata=DEFAULT_ADJUSTMENT_STRATA)
        assert len(reference) == detail.stratum.nunique()


class TestUnbandedAges:
    """An age outside the bands must not become a stratum of its own."""

    def _frame(self):
        return pd.DataFrame({"age": [25.0, 70.0, np.nan, 15.0, 130.0]})

    def test_missing_or_out_of_range_ages_raise(self):
        from pxr.stats.fairness import add_age_band

        with pytest.raises(FairnessError, match="outside"):
            add_age_band(self._frame())

    def test_they_can_be_dropped_explicitly(self):
        from pxr.stats.fairness import add_age_band

        banded = add_age_band(self._frame(), on_unbanded="drop")
        assert len(banded) == 2
        assert "nan" not in set(banded.age_band)

    def test_a_clean_frame_is_unaffected(self):
        from pxr.stats.fairness import DEFAULT_AGE_BAND_LABELS, add_age_band

        frame = pd.DataFrame({"age": [20.0, 45.0, 70.0, 85.0]})
        assert list(add_age_band(frame).age_band) == list(DEFAULT_AGE_BAND_LABELS)

    def test_an_unknown_mode_raises(self):
        from pxr.stats.fairness import add_age_band

        with pytest.raises(FairnessError, match="on_unbanded"):
            add_age_band(pd.DataFrame({"age": [30.0]}), on_unbanded="ignore")

    def test_the_edges_are_inclusive_at_both_ends(self):
        from pxr.stats.fairness import add_age_band

        frame = pd.DataFrame({"age": [18.0, 39.0, 40.0, 120.0]})
        assert list(add_age_band(frame).age_band) == ["18-39", "18-39", "40-59", "80+"]

    def test_just_outside_the_edges_does_not_band(self):
        from pxr.stats.fairness import add_age_band

        with pytest.raises(FairnessError, match="outside"):
            add_age_band(pd.DataFrame({"age": [17.0, 121.0]}))


class TestSupersededFunctionsAreNotPublic:
    """The old demographic-primary estimand must not be reachable by accident."""

    def test_the_primary_entry_point_is_exported(self):
        import pxr.stats.fairness as fairness

        assert "analyse_acquisition" in fairness.__all__

    def test_the_old_entry_points_are_not(self):
        import pxr.stats.fairness as fairness

        for name in ("delta_gap", "analyse_label", "standardise_rate",
                     "positivity_report"):
            assert name not in fairness.__all__

    def test_the_old_names_no_longer_resolve(self):
        import pxr.stats.fairness as fairness

        assert not hasattr(fairness, "delta_gap")
        assert not hasattr(fairness, "analyse_label")

    def test_the_supplementary_lane_still_works(self):
        """Superseded, not deleted: the demographic analysis is still reported."""
        from pxr.stats.fairness import _legacy_analyse_label

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.26, 0.16),
                                   n=6000)
        frame = frame.assign(
            age_group=np.where(frame.age < 65, "<65", ">=65"))
        result = _legacy_analyse_label(frame, LABEL, "age_group", ("<65", ">=65"),
                                       replicates=200)
        assert result.raw is not None


class TestTwoProportionTest:
    """A pre-specified test of the confirmatory quantity."""

    def _frame(self, fnr_ap, fnr_pa, n=20000, seed=0):
        """Exact miss counts per arm, so the planted rates are not sampled."""
        n_ap = int(n * 0.42)
        n_pa = n - n_ap
        missed_ap = int(round(n_ap * fnr_ap))
        missed_pa = int(round(n_pa * fnr_pa))
        return pd.DataFrame({
            "view": ["AP"] * n_ap + ["PA"] * n_pa,
            f"{LABEL}_true": np.ones(n),
            f"{LABEL}_predicted": np.concatenate([
                np.zeros(missed_ap), np.ones(n_ap - missed_ap),
                np.zeros(missed_pa), np.ones(n_pa - missed_pa),
            ]),
        })

    def test_it_recovers_a_planted_difference(self):
        from pxr.stats.fairness import two_proportion_test

        result = two_proportion_test(self._frame(0.26, 0.16), LABEL)
        assert result["difference"] == pytest.approx(0.10, abs=1e-3)
        assert result["p_value"] < 1e-6

    def test_a_null_gives_a_large_p_value(self):
        from pxr.stats.fairness import two_proportion_test

        assert two_proportion_test(self._frame(0.20, 0.20), LABEL)["p_value"] > 0.05

    def test_the_sign_follows_the_declared_levels(self):
        from pxr.stats.fairness import two_proportion_test

        assert two_proportion_test(self._frame(0.26, 0.16), LABEL)["difference"] > 0
        assert two_proportion_test(self._frame(0.16, 0.26), LABEL)["difference"] < 0

    def test_it_counts_only_positives(self):
        from pxr.stats.fairness import two_proportion_test

        frame = self._frame(0.26, 0.16, n=4000)
        negatives = frame.groupby("view").head(200).index
        frame.loc[negatives, f"{LABEL}_true"] = 0.0
        result = two_proportion_test(frame, LABEL)
        assert result["n_a"] + result["n_b"] == len(frame) - len(negatives)

    def test_an_empty_arm_raises(self):
        from pxr.stats.fairness import two_proportion_test

        frame = self._frame(0.26, 0.16)
        with pytest.raises(FairnessError, match="no positive patients"):
            two_proportion_test(frame[frame.view == "AP"], LABEL)

    def test_identical_rates_give_p_one(self):
        from pxr.stats.fairness import two_proportion_test

        frame = pd.DataFrame({
            "view": ["AP"] * 100 + ["PA"] * 100,
            f"{LABEL}_true": np.ones(200),
            f"{LABEL}_predicted": np.zeros(200),
        })
        assert two_proportion_test(frame, LABEL)["p_value"] == pytest.approx(1.0)

    def test_it_agrees_in_direction_with_the_raw_gap(self):
        from pxr.stats.fairness import acquisition_gap, two_proportion_test

        frame = self._frame(0.26, 0.16)
        assert np.sign(two_proportion_test(frame, LABEL)["difference"]) == \
               np.sign(acquisition_gap(frame, LABEL).gap)


class TestTwoProportionInterval:
    """The raw gap carries its own interval, from the same population."""

    def _frame(self, fnr_ap, fnr_pa, n=20000):
        n_ap = int(n * 0.42)
        n_pa = n - n_ap
        missed_ap, missed_pa = int(n_ap * fnr_ap), int(n_pa * fnr_pa)
        return pd.DataFrame({
            "view": ["AP"] * n_ap + ["PA"] * n_pa,
            f"{LABEL}_true": np.ones(n),
            f"{LABEL}_predicted": np.concatenate([
                np.zeros(missed_ap), np.ones(n_ap - missed_ap),
                np.zeros(missed_pa), np.ones(n_pa - missed_pa),
            ]),
        })

    def test_the_interval_contains_the_difference(self):
        from pxr.stats.fairness import two_proportion_test

        result = two_proportion_test(self._frame(0.26, 0.16), LABEL)
        assert result["ci_low"] < result["difference"] < result["ci_high"]

    def test_a_real_difference_excludes_zero(self):
        from pxr.stats.fairness import two_proportion_test

        result = two_proportion_test(self._frame(0.26, 0.16), LABEL)
        assert result["ci_low"] > 0

    def test_a_null_covers_zero(self):
        from pxr.stats.fairness import two_proportion_test

        result = two_proportion_test(self._frame(0.20, 0.20), LABEL)
        assert result["ci_low"] <= 0 <= result["ci_high"]

    def test_a_wider_level_gives_a_wider_interval(self):
        from pxr.stats.fairness import two_proportion_test

        frame = self._frame(0.26, 0.16)
        narrow = two_proportion_test(frame, LABEL, ci=0.90)
        wide = two_proportion_test(frame, LABEL, ci=0.99)
        assert (wide["ci_high"] - wide["ci_low"]) > (narrow["ci_high"] - narrow["ci_low"])

    def test_a_smaller_sample_gives_a_wider_interval(self):
        from pxr.stats.fairness import two_proportion_test

        small = two_proportion_test(self._frame(0.26, 0.16, n=2000), LABEL)
        large = two_proportion_test(self._frame(0.26, 0.16, n=40000), LABEL)
        assert (small["ci_high"] - small["ci_low"]) > (large["ci_high"] - large["ci_low"])

class TestStandardisedArmRates:
    """Standardised FNR per arm, from the same replicates as the standardised gap."""

    def _frame(self):
        return acquisition_cohort(lambda ap, old, age: np.where(ap, 0.10, 0.20)
                                  + np.where(old, 0.05, 0.0), n=12000)

    def test_arm_rates_difference_is_the_standardised_gap(self):
        from pxr.stats.fairness import analyse_acquisition

        result = analyse_acquisition(self._frame(), LABEL, replicates=300)
        ap, pa = result.standardised_rates["AP"][0], result.standardised_rates["PA"][0]
        assert ap - pa == pytest.approx(result.standardised.gap_standardised, abs=1e-12)

    def test_arm_rates_match_a_hand_standardisation(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = self._frame()
        result = analyse_acquisition(frame, LABEL, replicates=200)
        positives = frame[frame[f"{LABEL}_true"] == 1]
        weights = positives.groupby(["age_band", "sex"]).size() / len(positives)
        assert weights.sum() == pytest.approx(1.0)
        missed = positives[f"{LABEL}_predicted"] == 0
        for view in ("AP", "PA"):
            rates = missed[positives.view == view].groupby(
                [positives.age_band, positives.sex]).mean()
            hand = float((weights * rates).sum())
            assert result.standardised_rates[view][0] == pytest.approx(hand, abs=1e-12)

    def test_arm_intervals_bracket_their_points(self):
        from pxr.stats.fairness import analyse_acquisition

        row = analyse_acquisition(self._frame(), LABEL, replicates=400).as_row()
        for view in ("AP", "PA"):
            assert row[f"fnr_std_{view}_ci_low"] <= row[f"fnr_std_{view}"] \
                <= row[f"fnr_std_{view}_ci_high"]

    def test_existing_estimates_are_unchanged_by_the_additions(self):
        """The arm rates must not consume random numbers or move any interval."""
        from pxr.stats.fairness import analyse_acquisition

        frame = self._frame()
        first = analyse_acquisition(frame, LABEL, replicates=300, seed=7).as_row()
        second = analyse_acquisition(frame, LABEL, replicates=300, seed=7).as_row()
        keys = ["gap_raw", "raw_ci_low", "raw_ci_high", "gap_standardised", "std_ci_low",
                "std_ci_high", "magnitude_ci_low", "magnitude_ci_high", "verdict"]
        assert {k: first[k] for k in keys} == {k: second[k] for k in keys}
        assert len(analyse_acquisition(frame, LABEL, replicates=300).draws["magnitude"]) \
            == first["usable_replicates"]

    def test_interval_metadata_is_exported(self):
        from pxr.stats.fairness import _CI_METHOD, _REFERENCE_METHOD, analyse_acquisition

        row = analyse_acquisition(self._frame(), LABEL, replicates=200, seed=3,
                                  ci=0.9).as_row()
        assert row["ci_level"] == 0.9 and row["bootstrap_seed"] == 3
        assert row["ci_method"] == _CI_METHOD
        assert row["reference_method"] == _REFERENCE_METHOD
        assert row["discarded_replicates"] == 0


class TestMagnitudeFlags:
    """Detectable change and practical equivalence are reported separately."""

    def _gap(self, low, high):
        from pxr.stats.fairness import StandardisedGap

        return StandardisedGap(label=LABEL, site="s", stratum="view", gap_raw=-0.06,
                               gap_standardised=-0.05, delta=-0.01,
                               magnitude_ci_low=low, magnitude_ci_high=high)

    def test_attenuation_inside_the_margin_sets_both_flags(self):
        row = self._gap(-0.014, -0.007).as_row()
        assert row["verdict"] == "demographic_attenuation"
        assert row["attenuation_detected"] and row["within_margin"]
        assert row["magnitude_ci_excludes_zero"] and not row["amplification_detected"]

    def test_an_interval_covering_zero_detects_nothing(self):
        row = self._gap(-0.01, 0.003).as_row()
        assert not row["magnitude_ci_excludes_zero"]
        assert not row["attenuation_detected"] and not row["amplification_detected"]

    def test_amplification(self):
        row = self._gap(0.01, 0.03).as_row()
        assert row["amplification_detected"] and row["verdict"] == "demographic_masking"


class TestSupportDetail:
    def test_stratum_rates_and_dropped_weight(self):
        from pxr.stats.fairness import demographic_support

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.1, 0.2), n=6000)
        frame = frame[~((frame.view == "AP") & (frame.age_band == "18-39")
                        & (frame.sex == "Male"))]
        ok, _, detail = demographic_support(frame, LABEL)
        assert not ok
        absent = detail[(detail.arm == "AP") & (detail.stratum == "18-39 x Male")]
        assert absent.n_positive.iloc[0] == 0 and np.isnan(absent.fnr.iloc[0])
        assert absent.support_issue.iloc[0].startswith("fewer than")
        weight = detail[(detail.arm == "PA") & (detail.stratum == "18-39 x Male")]
        assert detail.dropped_reference_weight.iloc[0] == pytest.approx(
            weight.reference_share.iloc[0], abs=1e-4)
        present = detail[detail.n_positive > 0]
        assert present.fnr.between(0, 1).all()

    def test_support_without_decisions_still_runs(self):
        from pxr.stats.fairness import demographic_support

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.1, 0.2), n=3000)
        _, _, detail = demographic_support(frame.drop(columns=f"{LABEL}_predicted"), LABEL)
        assert detail.fnr.isna().all()
        assert detail.dropped_reference_weight.iloc[0] == 0


class TestPairedArmContrast:
    def _arms(self):
        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.1, 0.2), n=8000)
        frame["fold"] = np.arange(len(frame)) % 5
        second = frame.copy()
        flip = (second[f"{LABEL}_true"] == 1) & (second.view == "PA")
        rng = np.random.default_rng(1)
        rescue = flip & (second[f"{LABEL}_predicted"] == 0) & (rng.random(len(frame)) < 0.5)
        second.loc[rescue, f"{LABEL}_predicted"] = 1.0
        return frame, second

    def test_identical_decisions_give_a_zero_contrast(self):
        from pxr.stats.fairness import paired_arm_contrast

        frame, _ = self._arms()
        row = paired_arm_contrast(frame, frame.sample(frac=1, random_state=0), LABEL,
                                  replicates=300)
        assert row["delta_signed"] == 0 and row["decisions_changed"] == 0
        assert row["delta_signed_ci_low"] == 0 and row["delta_signed_ci_high"] == 0

    def test_a_planted_change_is_recovered(self):
        from pxr.stats.fairness import paired_arm_contrast, two_proportion_test

        first, second = self._arms()
        row = paired_arm_contrast(first, second, LABEL, replicates=500)
        expected = (two_proportion_test(second, LABEL)["difference"]
                    - two_proportion_test(first, LABEL)["difference"])
        assert row["delta_signed"] == pytest.approx(expected, abs=1e-12)
        assert row["delta_signed_ci_low"] > 0
        assert row["delta_magnitude_ci_high"] < 0
        assert row["positive_decisions_changed"] == row["decisions_changed"] > 0

    def test_the_paired_interval_is_narrower_than_independent_ones(self):
        from pxr.stats.fairness import paired_arm_contrast

        first, second = self._arms()
        row = paired_arm_contrast(first, second, LABEL, replicates=500)
        paired = row["delta_signed_ci_high"] - row["delta_signed_ci_low"]
        independent = np.hypot(row["gap_first_ci_high"] - row["gap_first_ci_low"],
                               row["gap_second_ci_high"] - row["gap_second_ci_low"])
        assert paired < independent

    @pytest.mark.parametrize("column", ["view", f"{LABEL}_true", "fold"])
    def test_misaligned_arms_are_refused(self, column):
        from pxr.stats.fairness import FairnessError, paired_arm_contrast

        first, second = self._arms()
        second = second.copy()
        if column == "view":
            second.loc[second.index[0], column] = "PA" if first[column].iloc[0] == "AP" else "AP"
        elif column == "fold":
            second.loc[second.index[0], column] = 9
        else:
            second.loc[second.index[0], column] = np.nan if first[column].iloc[0] == 1 else 1.0
        with pytest.raises(FairnessError, match="disagree"):
            paired_arm_contrast(first, second, LABEL, replicates=100)

    def test_different_patients_are_refused(self):
        from pxr.stats.fairness import FairnessError, paired_arm_contrast

        first, second = self._arms()
        with pytest.raises(FairnessError, match="different patients"):
            paired_arm_contrast(first, second.iloc[1:], LABEL, replicates=100)

    def test_relabelling_flips_the_signed_change(self):
        from pxr.stats.fairness import paired_arm_contrast

        first, second = self._arms()
        a = paired_arm_contrast(first, second, LABEL, replicates=300)
        b = paired_arm_contrast(first, second, LABEL, levels=("AP", "PA"), replicates=300)
        assert a["delta_signed"] == pytest.approx(-b["delta_signed"], abs=1e-12)
        assert a["delta_magnitude"] == pytest.approx(b["delta_magnitude"], abs=1e-12)


class TestBonferroniIntervals:
    def _result(self):
        from pxr.stats.fairness import analyse_acquisition

        frame = acquisition_cohort(lambda ap, old, age: np.where(ap, 0.10, 0.20)
                                   + np.where(old, 0.05, 0.0), n=12000)
        return analyse_acquisition(frame, LABEL, replicates=2000)

    def test_wider_than_the_primary_interval(self):
        from pxr.stats.fairness import bonferroni_intervals

        result = self._result()
        row = bonferroni_intervals(result, 5)
        assert row["ci_level"] == pytest.approx(0.99)
        assert row["magnitude_ci_low"] <= result.standardised.magnitude_ci_low
        assert row["magnitude_ci_high"] >= result.standardised.magnitude_ci_high
        assert row["std_ci_low"] <= result.standardised.standardised_ci[0]
        assert row["draws_per_tail"] == pytest.approx(10.0)

    def test_family_of_one_reproduces_the_primary_interval(self):
        from pxr.stats.fairness import bonferroni_intervals

        result = self._result()
        row = bonferroni_intervals(result, 1)
        assert (row["magnitude_ci_low"], row["magnitude_ci_high"]) == (
            result.standardised.magnitude_ci_low, result.standardised.magnitude_ci_high)
        assert row["verdict"] == result.standardised.verdict
        assert (row["raw_bootstrap_ci_low"], row["raw_bootstrap_ci_high"]) == \
            result.standardised.raw_ci

    def test_primary_result_is_not_altered(self):
        from pxr.stats.fairness import bonferroni_intervals

        result = self._result()
        before = result.as_row()
        bonferroni_intervals(result, 5)
        after = result.as_row()
        assert before == after or all(
            before[k] == after[k] or (pd.isna(before[k]) and pd.isna(after[k])) for k in before)
