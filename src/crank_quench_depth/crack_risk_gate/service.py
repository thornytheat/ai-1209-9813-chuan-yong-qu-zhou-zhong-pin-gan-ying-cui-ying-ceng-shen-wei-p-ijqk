"""Quench-crack outlier attenuation, quarantine, and overflow-safe stress normalization."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import NormalizedJournalSample
from crank_quench_depth.crack_risk_gate.contracts import (
    CrackGateConfig,
    CrackGateDecision,
    CrackGateOutcome,
    CrackHoldRecord,
    GateSpecVersionError,
)


def safe_logistic_prob(score: float) -> float:
    """Numerically stable sigmoid mapping (-inf, +inf) into [0.0, 1.0] without overflow."""
    if not math.isfinite(score):
        raise ValueError(f"stress score must be finite, got {score!r}")
    if score >= 0.0:
        return 1.0 if score > 700.0 else 1.0 / (1.0 + math.exp(-score))
    if score < -700.0:
        return 0.0
    exp_s = math.exp(score)
    return exp_s / (1.0 + exp_s)


def normalize_stress_distribution(raw_scores: Sequence[float]) -> Tuple[Tuple[float, ...], Tuple[float, ...], float]:
    """Max-shifted log-domain normalization safe for extreme positive/negative stress scores."""
    if not raw_scores:
        return (), (), 0.0
    for val in raw_scores:
        if not math.isfinite(val):
            raise ValueError(f"non-finite stress score: {val!r}")

    pivot = max(raw_scores)
    shifted_exps = [0.0 if (v - pivot) < -745.0 else math.exp(v - pivot) for v in raw_scores]
    sum_exp = math.fsum(shifted_exps)
    if sum_exp <= 0.0 or not math.isfinite(sum_exp):
        n = len(raw_scores)
        return tuple(1.0 / n for _ in raw_scores), tuple(-math.log(n) for _ in raw_scores), pivot

    log_partition = pivot + math.log(sum_exp)
    log_probs = tuple(val - log_partition for val in raw_scores)
    probs = tuple(0.0 if lp < -745.0 else math.exp(lp) for lp in log_probs)
    p_total = math.fsum(probs)
    if p_total > 0.0:
        probs = tuple(p / p_total for p in probs)
    return probs, log_probs, log_partition


class CrackRiskGateService:
    """Evaluates induction scan shards for overheat/crack outliers with version fencing."""

    def __init__(self, config: CrackGateConfig | None = None, active_spec_version: int = 1) -> None:
        self._config = config or CrackGateConfig()
        self._config.validate()
        if active_spec_version < 1:
            raise ValueError("active_spec_version must be >= 1")
        self._active_spec_version = active_spec_version

    @property
    def config(self) -> CrackGateConfig:
        return self._config

    @property
    def active_spec_version(self) -> int:
        return self._active_spec_version

    def sync_spec_version(self, new_spec_version: int) -> None:
        """Advance or roll back gate fence version so stale shards are rejected."""
        if new_spec_version < 1:
            raise ValueError("new_spec_version must be >= 1")
        self._active_spec_version = new_spec_version

    def compute_stress_score(self, sample: NormalizedJournalSample) -> float:
        """Compute composite thermal-shock and overheat stress logit for a journal sample."""
        cfg = self._config
        temp_excess = max(0.0, sample.raw_pyro_temp_c - cfg.nominal_pyro_c)
        z_shock = max(abs(sample.pyro_z), abs(sample.freq_z), abs(sample.spray_z))
        return (
            cfg.stress_bias
            + cfg.stress_temp_slope * temp_excess
            + cfg.stress_grad_slope * abs(sample.raw_thermal_grad)
            + 0.35 * max(0.0, z_shock - 1.5)
        )

    def _attenuation_scale(self, stress_prob: float, z_mag: float) -> float:
        cfg = self._config
        span = max(1e-9, cfg.quarantine_prob_threshold - cfg.attenuate_prob_threshold)
        prob_ratio = max(0.0, min(1.0, (stress_prob - cfg.attenuate_prob_threshold) / span))
        prob_scale = 1.0 - prob_ratio * (1.0 - cfg.min_attenuated_scale)
        z_scale = (cfg.z_attenuate_threshold / z_mag) if z_mag > cfg.z_attenuate_threshold else 1.0
        return max(cfg.min_attenuated_scale, min(prob_scale, z_scale))

    def _quarantine_reasons(self, sample: NormalizedJournalSample, prob: float) -> str:
        cfg = self._config
        reasons: List[str] = []
        if sample.raw_pyro_temp_c >= cfg.overheat_quarantine_c:
            reasons.append("overheat_pyro_limit")
        if abs(sample.raw_thermal_grad) >= cfg.grad_quarantine_c_mm:
            reasons.append("thermal_gradient_shock")
        if prob >= cfg.quarantine_prob_threshold:
            reasons.append("stress_prob_exceeded")
        return "+".join(reasons)

    def hard_quarantine_reasons(self, sample: NormalizedJournalSample) -> str:
        """Physical-limit quarantine reasons that depend only on raw sensor values.

        These rules never depend on z-scores or on any cross-record distribution, so they
        can be evaluated *before* calibration moments are fitted. Records flagged here must
        be excluded from the global calibration baseline so overheated journals cannot skew
        the standardized features of the good journals in the same lot.
        """
        return self._quarantine_reasons(sample, prob=0.0)

    def classify_hard_quarantine(self, samples: Sequence[NormalizedJournalSample]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Split samples into (admitted_candidate_record_ids, hard_hold_record_ids).

        The split is based exclusively on deterministic raw-value physical thresholds and is
        therefore independent of batching, ordering, and normalization statistics.
        """
        ordered = sorted(
            samples,
            key=lambda s: (s.coil_zone, s.throw_id, s.journal_kind, s.pass_index, s.scan_ts_ms, s.record_id),
        )
        admitted: List[str] = []
        held: List[str] = []
        for smp in ordered:
            if self.hard_quarantine_reasons(smp):
                held.append(smp.record_id)
            else:
                admitted.append(smp.record_id)
        return tuple(admitted), tuple(held)

    def evaluate(
        self,
        samples: Sequence[NormalizedJournalSample],
        batch_spec_version: int | None = None,
    ) -> CrackGateOutcome:
        """Gate normalized journal samples, attenuating outliers and quarantining crack risks."""
        ver = self._active_spec_version if batch_spec_version is None else batch_spec_version
        if ver != self._active_spec_version:
            raise GateSpecVersionError(f"batch spec_version {ver} rejected (active {self._active_spec_version})")

        ordered = sorted(
            samples,
            key=lambda s: (s.coil_zone, s.throw_id, s.journal_kind, s.pass_index, s.scan_ts_ms, s.record_id),
        )
        if not ordered:
            return CrackGateOutcome(spec_version=self._active_spec_version, decisions=())
        for smp in ordered:
            if smp.spec_version != self._active_spec_version:
                raise GateSpecVersionError(f"sample '{smp.record_id}' stale spec {smp.spec_version} != {self._active_spec_version}")

        raw_scores = [self.compute_stress_score(smp) for smp in ordered]
        shares, _, log_part = normalize_stress_distribution(raw_scores)
        decisions: List[CrackGateDecision] = []
        weight_overrides: Dict[str, float] = {}
        holds: List[CrackHoldRecord] = []
        admitted, attenuated, quarantined = 0, 0, 0
        cfg = self._config

        for smp, score, share in zip(ordered, raw_scores, shares):
            prob = safe_logistic_prob(score)
            z_mag = max(abs(smp.pyro_z), abs(smp.freq_z), abs(smp.spray_z))
            q_reason = self._quarantine_reasons(smp, prob)
            if q_reason:
                quarantined += 1
                weight_overrides[smp.record_id] = 0.0
                decisions.append(CrackGateDecision(smp.record_id, "quarantined", score, prob, share, 0.0, 0.0, q_reason))
                holds.append(
                    CrackHoldRecord(
                        smp.record_id, smp.crankshaft_id, smp.throw_id, smp.coil_zone,
                        self._active_spec_version, smp.raw_pyro_temp_c, smp.raw_thermal_grad, score, prob, q_reason,
                    )
                )
            elif prob >= cfg.attenuate_prob_threshold or z_mag >= cfg.z_attenuate_threshold:
                scale = self._attenuation_scale(prob, z_mag)
                eff_w = smp.sample_weight * scale
                attenuated += 1
                weight_overrides[smp.record_id] = eff_w
                decisions.append(CrackGateDecision(smp.record_id, "attenuated", score, prob, share, scale, eff_w, "outlier_thermal_attenuation"))
            else:
                admitted += 1
                weight_overrides[smp.record_id] = smp.sample_weight
                decisions.append(CrackGateDecision(smp.record_id, "admitted", score, prob, share, 1.0, smp.sample_weight, "within_quench_envelope"))

        return CrackGateOutcome(
            self._active_spec_version, tuple(decisions), weight_overrides, tuple(holds),
            admitted, attenuated, quarantined, log_part,
        )
