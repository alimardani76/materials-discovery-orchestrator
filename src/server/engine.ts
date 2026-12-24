import {
  type AdmissibleClaimUpdate,
  type ApprovalStatus,
  type BlindExecutionCommand,
  type CampaignConfig,
  type CandidateProtocol,
  type ClaimExclusivity,
  type ContrastArmSpec,
  type ContrastEvaluationResult,
  type ControlStatus,
  type CovarianceAssumption,
  type EndpointRole,
  type EquivalenceGroup,
  type EvidenceDependencyRef,
  type EvidenceRecord,
  type ExperimentPlan,
  type ExperimentRequest,
  type ExperimentScore,
  type ForecastOutcome,
  type FrozenPrediction,
  type HypothesisRecord,
  type HypothesisStatus,
  type IntegrationResult,
  type IntegrationVerdict,
  type PredictionOutcome,
  type ScientificQuestionDiscrepancy,
  type ScientificQuestionState,
  type TestbedSpec,
  type TrustedImplicationRule,
  newId,
  utcNowIso,
} from "./schemas.ts";

export const CONF_Z_95 = 1.96;
const DECISIVE_OUTCOMES = new Set<PredictionOutcome>(["higher", "lower", "unchanged"]);

export const SYNTHETIC_CHARGE_BALANCE_RULE: TrustedImplicationRule = {
  rule_id: "rule_charge_balance_unit_fe_v1",
  rule_kind: "charge_balance_unit_fe",
  source: "reviewed_domain_definition",
  operator_approved: true,
  applies_to_exclusivity: "exclusive",
  target_observable: "faradaic_efficiency",
  target_unit: "fraction",
  expected_reference: 1.0,
  tolerance: 0.12,
  required_assumptions: [
    "matched_collection_interval",
    "complete_o2_recovery",
    "no_storage_or_loss",
  ],
  required_quality_checks: [
    "gc_o2_calibration",
    "charge_balance_check",
    "complete_o2_recovery",
  ],
  min_independent_replicates: 2,
  rejection_scope:
    "Exclusive all-anodic-charge-to-O2 claim rejected within verified charge-balance and O2-recovery scope (no specific side reaction identified).",
};

function fmtSigned(val: number): string {
  return val >= 0 ? `+${val.toFixed(3)}` : val.toFixed(3);
}

function roundTo(val: number, digits: number): number {
  const factor = 10 ** digits;
  return Math.round(val * factor) / factor;
}

export function classifyObservedOutcome(
  evidence: EvidenceRecord,
  decisionDelta: number,
  fallbackBaseline: number | null = null
): [PredictionOutcome, number | null, number | null, string] {
  if (evidence.observable_value === null) {
    return [
      "unobservable",
      null,
      evidence.uncertainty,
      "Observation is missing (None); cannot compare against prediction.",
    ];
  }

  const numericCheck = [
    evidence.observable_value,
    evidence.baseline_value,
    fallbackBaseline,
    evidence.uncertainty,
    evidence.detection_limit,
    decisionDelta,
  ];
  if (
    numericCheck.some((v) => v !== null && !Number.isFinite(Number(v))) ||
    decisionDelta <= 0 ||
    (evidence.detection_limit !== null && evidence.detection_limit < 0)
  ) {
    return ["unobservable", null, null, "Invalid non-finite value or measurement bounds."];
  }

  if (evidence.uncertainty === null || evidence.uncertainty < 0) {
    return [
      "unobservable",
      null,
      null,
      "Measurement uncertainty is missing; refusing to assume zero error or fabricate precision.",
    ];
  }

  if (evidence.quality_flags.includes("missing_uncertainty")) {
    return [
      "unobservable",
      null,
      null,
      "Evidence explicitly flagged 'missing_uncertainty'; comparison treated as inconclusive.",
    ];
  }

  const baseline = evidence.baseline_value !== null ? evidence.baseline_value : fallbackBaseline;
  if (baseline === null) {
    return [
      "unknown",
      null,
      roundTo(evidence.uncertainty, 4),
      "No baseline reference value available for directional comparison.",
    ];
  }

  const unc = Number(evidence.uncertainty);
  const halfWidth = CONF_Z_95 * unc;
  const base = Number(baseline);

  if (evidence.below_lod) {
    if (evidence.detection_limit === null) {
      return [
        "unobservable",
        null,
        roundTo(unc, 4),
        "Flagged below_lod without a reported detection_limit.",
      ];
    }
    const lod = Number(evidence.detection_limit);
    const upperDelta = lod + halfWidth - base;
    const lowerDelta = evidence.non_negative_observable ? 0.0 - halfWidth - base : -Infinity;

    if (upperDelta < -decisionDelta) {
      return [
        "lower",
        null,
        roundTo(unc, 4),
        `Left-censored below LOD=${lod}: upper delta bound ${fmtSigned(upperDelta)} lies strictly below -${decisionDelta} (baseline=${base.toFixed(3)}).`,
      ];
    }
    if (lowerDelta >= -decisionDelta && upperDelta <= decisionDelta) {
      return [
        "unchanged",
        null,
        roundTo(unc, 4),
        `Left-censored below LOD=${lod}: entire plausible delta range [${fmtSigned(lowerDelta)}, ${fmtSigned(upperDelta)}] lies inside +/-${decisionDelta}.`,
      ];
    }
    return [
      "unobservable",
      null,
      roundTo(unc, 4),
      `Left-censored below LOD=${lod}: plausible delta range [${fmtSigned(lowerDelta)}, ${fmtSigned(upperDelta)}] overlaps +/-${decisionDelta}; unresolved.`,
    ];
  }

  const deltaObs = Number(evidence.observable_value) - base;
  const low = deltaObs - halfWidth;
  const high = deltaObs + halfWidth;

  if (low > decisionDelta) {
    return [
      "higher",
      roundTo(deltaObs, 4),
      roundTo(unc, 4),
      `Delta=${fmtSigned(deltaObs)} (95% CI [${fmtSigned(low)}, ${fmtSigned(high)}]) lies strictly above +${decisionDelta}.`,
    ];
  }
  if (high < -decisionDelta) {
    return [
      "lower",
      roundTo(deltaObs, 4),
      roundTo(unc, 4),
      `Delta=${fmtSigned(deltaObs)} (95% CI [${fmtSigned(low)}, ${fmtSigned(high)}]) lies strictly below -${decisionDelta}.`,
    ];
  }
  if (low >= -decisionDelta && high <= decisionDelta) {
    return [
      "unchanged",
      roundTo(deltaObs, 4),
      roundTo(unc, 4),
      `Delta=${fmtSigned(deltaObs)} (95% CI [${fmtSigned(low)}, ${fmtSigned(high)}]) lies entirely inside +/-${decisionDelta}.`,
    ];
  }
  return [
    "mixed_or_drift",
    roundTo(deltaObs, 4),
    roundTo(unc, 4),
    `Delta=${fmtSigned(deltaObs)} (95% CI [${fmtSigned(low)}, ${fmtSigned(high)}]) overlaps +/-${decisionDelta}; unresolved.`,
  ];
}

function isClose(a: number, b: number, relTol = 1e-9, absTol = 1e-9): boolean {
  return Math.abs(a - b) <= Math.max(relTol * Math.max(Math.abs(a), Math.abs(b)), absTol);
}

export function inferEndpointRole(
  observableName: string,
  meta: { is_control?: boolean; is_reference_or_blank?: boolean; is_proxy_only?: boolean }
): EndpointRole {
  if (observableName === "overpotential_margin_V") return "thermodynamic_feasibility";
  if (meta.is_control && meta.is_reference_or_blank) return "routine_control";
  if (meta.is_proxy_only || observableName === "raw_current_mA_cm2") return "current_proxy";
  if (observableName === "faradaic_efficiency") return "faradaic_efficiency";
  if (observableName === "ecsa_ratio") return "surface_area_ratio";
  if (observableName === "surface_fe_fraction") return "surface_composition";
  if (observableName === "electrolyte_fe_uM") return "electrolyte_concentration";
  if (observableName === "o2_rate_geom_nmol_s_cm2" || observableName === "o2_rate_ecsa_norm_nmol_s_cm2") {
    return "primary_o2_rate";
  }
  return "other";
}

function determineControlStatus(
  evidence: EvidenceRecord,
  requiredControls: string[]
): ControlStatus {
  if (evidence.control_passed === false || evidence.quality_flags.includes("instrumental_drift_present")) {
    return "failed";
  }
  if (evidence.control_passed === true) {
    const verifiedSet = new Set(evidence.verified_checks ?? []);
    if (verifiedSet.size > 0 && requiredControls.some((c) => !verifiedSet.has(c))) {
      return "unknown";
    }
    return "verified";
  }
  if (requiredControls.length > 0) {
    return "unknown";
  }
  return "not_applicable";
}

function resolveDependencyRef(evidence: EvidenceRecord): EvidenceDependencyRef {
  const rawDep =
    evidence.dependency_key ||
    (typeof evidence.raw_metadata?.dependency_key === "string"
      ? evidence.raw_metadata.dependency_key
      : undefined) ||
    (typeof evidence.raw_metadata?.raw_measurement_id === "string"
      ? evidence.raw_metadata.raw_measurement_id
      : undefined) ||
    (typeof evidence.raw_metadata?.parent_evidence_id === "string"
      ? evidence.raw_metadata.parent_evidence_id
      : undefined) ||
    `${evidence.source_locator}::${evidence.sample_id}::${evidence.cell_id}::${evidence.observable_name}::${evidence.run_order}`;

  return {
    dependency_key: rawDep,
    evidence_id: evidence.evidence_id,
    request_id: evidence.request_id,
    sample_id: evidence.sample_id,
    batch_id: evidence.batch_id,
    cell_id: evidence.cell_id,
    observable_name: evidence.observable_name,
  };
}

export function integrateEvidenceDeterministic(input: {
  campaignId: string;
  cycleNumber: number;
  evidence: EvidenceRecord;
  frozenPredictions: FrozenPrediction[];
  hypothesesById: Record<string, HypothesisRecord>;
}): IntegrationResult[] {
  const { campaignId, cycleNumber, evidence, frozenPredictions, hypothesesById } = input;
  const results: IntegrationResult[] = [];
  const controlFailed = evidence.control_passed === false;
  const hasDriftFlag = evidence.quality_flags.includes("instrumental_drift_present");
  const conditionMismatch = evidence.quality_flags.some(
    (f) => f === "operating_condition_mismatch" || f === "missing_observation_metadata"
  );
  const depRef = resolveDependencyRef(evidence);
  const materialState: Record<string, unknown> = {
    sample_id: evidence.sample_id,
    batch_id: evidence.batch_id,
    cell_id: evidence.cell_id,
    run_order: evidence.run_order,
    ...evidence.operating_conditions,
    ...evidence.precursor_recipe,
  };

  for (const pred of frozenPredictions) {
    const hyp = hypothesesById[pred.hypothesis_id];
    const reqControls =
      (pred.required_controls && pred.required_controls.length > 0
        ? pred.required_controls
        : evidence.controls_required) ?? [];
    const endpointRole =
      pred.endpoint_role ??
      inferEndpointRole(evidence.observable_name, {
        is_control: evidence.is_control,
        is_reference_or_blank: evidence.is_reference_or_blank,
        is_proxy_only: evidence.is_proxy_only,
      });
    const controlStatus = determineControlStatus(evidence, reqControls);
    const exclusivity: ClaimExclusivity =
      pred.exclusivity ?? hyp?.exclusivity ?? "conditional";
    const trustedRule =
      pred.trusted_implication_rule ?? hyp?.trusted_implication_rule ?? null;
    const assumptions = Array.from(
      new Set([...(pred.assumptions ?? []), ...(hyp?.assumptions ?? [])])
    );

    const identity = {
      campaign_id: campaignId,
      hypothesis_id: pred.hypothesis_id,
      hypothesis_version: pred.hypothesis_version,
      prediction_id: pred.prediction_id,
      evidence_id: evidence.evidence_id,
      request_id: evidence.request_id,
      protocol_id: pred.protocol_id,
      sample_id: evidence.sample_id,
      batch_id: evidence.batch_id,
      cell_id: evidence.cell_id,
      run_order: evidence.run_order,
    };

    let conditionReason = "";
    const reasonCodes: string[] = [];
    if (
      pred.request_id !== evidence.request_id ||
      pred.campaign_id !== evidence.campaign_id ||
      evidence.campaign_id !== campaignId ||
      !pred.frozen_before_execution
    ) {
      conditionReason = "Evidence/prediction identity or pre-execution freeze mismatch.";
      reasonCodes.push("identity_or_freeze_mismatch");
    } else if (
      pred.baseline_reference_value !== null &&
      evidence.baseline_value !== null &&
      !isClose(pred.baseline_reference_value, evidence.baseline_value)
    ) {
      conditionReason = "Reported baseline differs from the pre-execution reference.";
      reasonCodes.push("baseline_mismatch");
    } else if (conditionMismatch) {
      conditionReason = "Imported evidence lacks required metadata or conditions do not match.";
      reasonCodes.push(
        evidence.quality_flags.includes("operating_condition_mismatch")
          ? "operating_condition_mismatch"
          : "missing_observation_metadata"
      );
    }

    if (conditionReason) {
      results.push({
        integration_id: `int_${evidence.evidence_id}_${pred.prediction_id}`,
        campaign_id: campaignId,
        cycle_number: cycleNumber,
        evidence_id: evidence.evidence_id,
        request_id: evidence.request_id,
        prediction_id: pred.prediction_id,
        hypothesis_id: pred.hypothesis_id,
        hypothesis_version: pred.hypothesis_version,
        predicted_outcome: pred.expected_outcome,
        observed_outcome: "unobservable",
        observed_delta: null,
        combined_uncertainty: null,
        decision_delta: pred.decision_delta,
        verdict: "incompatible",
        explanation: conditionReason,
        timestamp_utc: utcNowIso(),
        forecast_result: "unresolved",
        identity,
        material_state: pred.material_state ?? materialState,
        scope: pred.scope ?? "conditional_forecast",
        endpoint_role: endpointRole,
        comparison: {
          predicted_outcome: pred.expected_outcome,
          observed_outcome: "unobservable",
          baseline_value: evidence.baseline_value,
          observed_value: evidence.observable_value,
          observed_delta: null,
          combined_uncertainty: null,
          decision_delta: pred.decision_delta,
          censoring_applied: evidence.below_lod,
        },
        units: evidence.observable_unit || pred.observable_unit,
        assumptions,
        required_controls: reqControls,
        control_status: controlStatus,
        evidence_dependencies: depRef,
        reason_codes: reasonCodes,
        contributes_relative_support: false,
        exclusivity,
        trusted_implication_rule: trustedRule,
        verified_checks: [...(evidence.verified_checks ?? [])],
        verified_assumptions: [...(evidence.verified_assumptions ?? [])],
      });
      continue;
    }

    if (pred.observable_name !== evidence.observable_name) {
      results.push({
        integration_id: `int_${evidence.evidence_id}_${pred.prediction_id}`,
        campaign_id: campaignId,
        cycle_number: cycleNumber,
        evidence_id: evidence.evidence_id,
        request_id: evidence.request_id,
        prediction_id: pred.prediction_id,
        hypothesis_id: pred.hypothesis_id,
        hypothesis_version: pred.hypothesis_version,
        predicted_outcome: pred.expected_outcome,
        observed_outcome: "unobservable",
        observed_delta: null,
        combined_uncertainty: null,
        decision_delta: pred.decision_delta,
        verdict: "incompatible",
        explanation: `Observable mismatch: predicted '${pred.observable_name}' but received '${evidence.observable_name}'.`,
        timestamp_utc: utcNowIso(),
        forecast_result: "unresolved",
        identity,
        material_state: pred.material_state ?? materialState,
        scope: pred.scope ?? "conditional_forecast",
        endpoint_role: endpointRole,
        comparison: {
          predicted_outcome: pred.expected_outcome,
          observed_outcome: "unobservable",
          baseline_value: evidence.baseline_value,
          observed_value: evidence.observable_value,
          observed_delta: null,
          combined_uncertainty: null,
          decision_delta: pred.decision_delta,
          censoring_applied: evidence.below_lod,
        },
        units: evidence.observable_unit || pred.observable_unit,
        assumptions,
        required_controls: reqControls,
        control_status: controlStatus,
        evidence_dependencies: depRef,
        reason_codes: ["observable_mismatch"],
        contributes_relative_support: false,
        exclusivity,
        trusted_implication_rule: trustedRule,
        verified_checks: [...(evidence.verified_checks ?? [])],
        verified_assumptions: [...(evidence.verified_assumptions ?? [])],
      });
      continue;
    }

    if (pred.observable_unit && evidence.observable_unit && pred.observable_unit !== evidence.observable_unit) {
      results.push({
        integration_id: `int_${evidence.evidence_id}_${pred.prediction_id}`,
        campaign_id: campaignId,
        cycle_number: cycleNumber,
        evidence_id: evidence.evidence_id,
        request_id: evidence.request_id,
        prediction_id: pred.prediction_id,
        hypothesis_id: pred.hypothesis_id,
        hypothesis_version: pred.hypothesis_version,
        predicted_outcome: pred.expected_outcome,
        observed_outcome: "unobservable",
        observed_delta: null,
        combined_uncertainty: null,
        decision_delta: pred.decision_delta,
        verdict: "incompatible",
        explanation: `Unit mismatch: predicted '${pred.observable_unit}' but received '${evidence.observable_unit}'.`,
        timestamp_utc: utcNowIso(),
        forecast_result: "unresolved",
        identity,
        material_state: pred.material_state ?? materialState,
        scope: pred.scope ?? "conditional_forecast",
        endpoint_role: endpointRole,
        comparison: {
          predicted_outcome: pred.expected_outcome,
          observed_outcome: "unobservable",
          baseline_value: evidence.baseline_value,
          observed_value: evidence.observable_value,
          observed_delta: null,
          combined_uncertainty: null,
          decision_delta: pred.decision_delta,
          censoring_applied: evidence.below_lod,
        },
        units: evidence.observable_unit || pred.observable_unit,
        assumptions,
        required_controls: reqControls,
        control_status: controlStatus,
        evidence_dependencies: depRef,
        reason_codes: ["unit_mismatch"],
        contributes_relative_support: false,
        exclusivity,
        trusted_implication_rule: trustedRule,
        verified_checks: [...(evidence.verified_checks ?? [])],
        verified_assumptions: [...(evidence.verified_assumptions ?? [])],
      });
      continue;
    }

    const [obsOutcome, obsDelta, combUnc, detail] = classifyObservedOutcome(
      evidence,
      pred.decision_delta,
      pred.baseline_reference_value
    );

    let verdict: IntegrationVerdict;
    let forecastResult: ForecastOutcome;
    let reason: string;
    let contributesRelativeSupport = false;

    if (evidence.observable_name === "overpotential_margin_V") {
      verdict = "inconclusive";
      forecastResult = "unresolved";
      reason = "Thermodynamic sanity check establishes feasibility only, not a material mechanism.";
      reasonCodes.push("thermodynamic_feasibility_only", "absence_of_direct_evidence_not_contradiction");
    } else if (obsOutcome === "unobservable" || obsOutcome === "unknown" || obsOutcome === "mixed_or_drift") {
      verdict = "inconclusive";
      forecastResult = "unresolved";
      reason = `Inconclusive measurement: ${detail}`;
      reasonCodes.push("unresolved_observation", "absence_of_direct_evidence_not_contradiction");
    } else if (
      pred.expected_outcome === "unknown" ||
      pred.expected_outcome === "unobservable" ||
      pred.expected_outcome === "mixed_or_drift"
    ) {
      verdict = "inconclusive";
      forecastResult = "unresolved";
      reason = `Hypothesis made no decisive prediction (${pred.expected_outcome}). ${detail}`;
      reasonCodes.push("non_decisive_forecast", "absence_of_direct_evidence_not_contradiction");
    } else if (controlFailed) {
      reasonCodes.push("control_failed_suspends_conclusion");
      if (hyp && (hyp.kind === "artefact" || hyp.kind === "confounder")) {
        if (pred.expected_outcome === obsOutcome) {
          verdict = "supported";
          forecastResult = "match";
          reason = `Control failed and observed '${obsOutcome}' matched frozen artefact/confounder prediction. ${detail}`;
          reasonCodes.push("forecast_match");
        } else {
          verdict = "contradicted";
          forecastResult = "miss";
          reason = `Control failed, BUT artefact/confounder predicted '${pred.expected_outcome}' while '${obsOutcome}' was observed. ${detail}`;
          reasonCodes.push("forecast_miss_conditional");
        }
      } else {
        verdict = "inconclusive";
        forecastResult = "unresolved";
        reason = `Reference/blank control failed; interpretation suspended for intrinsic mechanism claims until confounder is resolved. ${detail}`;
      }
    } else if (hasDriftFlag) {
      verdict = "inconclusive";
      forecastResult = "unresolved";
      reason = `Instrumental drift flagged; comparison inconclusive. ${detail}`;
      reasonCodes.push("instrumental_drift_suspends_conclusion");
    } else if (pred.expected_outcome === obsOutcome) {
      verdict = "supported";
      forecastResult = "match";
      reason = `Observed '${obsOutcome}' matched frozen prediction. ${detail}`;
      reasonCodes.push("forecast_match");
      if (endpointRole === "routine_control") {
        contributesRelativeSupport = false;
        reasonCodes.push("routine_blank_no_relative_support");
      } else if (controlStatus === "unknown") {
        contributesRelativeSupport = false;
        reasonCodes.push("control_unverified_suspends_conclusion");
      } else if (!evidence.is_proxy_only && endpointRole !== "surface_area_ratio") {
        contributesRelativeSupport = true;
      }
    } else {
      verdict = "contradicted";
      forecastResult = "miss";
      reason = `Predicted '${pred.expected_outcome}' but observed '${obsOutcome}'. ${detail}`;
      reasonCodes.push("forecast_miss_conditional");
      if (controlStatus === "unknown") {
        reasonCodes.push("control_unverified_suspends_conclusion");
      }
    }

    if (endpointRole === "surface_area_ratio") {
      reasonCodes.push("area_ratio_no_o2_comparison", "non_eliminative_structural_metric");
    } else if (endpointRole === "current_proxy") {
      reasonCodes.push("proxy_endpoint_non_eliminative");
    } else if (endpointRole === "routine_control" && !reasonCodes.includes("routine_blank_no_relative_support")) {
      reasonCodes.push("routine_blank_no_relative_support");
    }

    if (!trustedRule && forecastResult === "miss") {
      reasonCodes.push("missing_trusted_implication_rule");
    }

    const effectiveBaseline =
      evidence.baseline_value !== null ? evidence.baseline_value : pred.baseline_reference_value;

    results.push({
      integration_id: `int_${evidence.evidence_id}_${pred.prediction_id}`,
      campaign_id: campaignId,
      cycle_number: cycleNumber,
      evidence_id: evidence.evidence_id,
      request_id: evidence.request_id,
      prediction_id: pred.prediction_id,
      hypothesis_id: pred.hypothesis_id,
      hypothesis_version: pred.hypothesis_version,
      predicted_outcome: pred.expected_outcome,
      observed_outcome: obsOutcome,
      observed_delta: obsDelta,
      combined_uncertainty: combUnc,
      decision_delta: pred.decision_delta,
      verdict,
      explanation: reason,
      timestamp_utc: utcNowIso(),
      forecast_result: forecastResult,
      identity,
      material_state: pred.material_state ?? materialState,
      scope: pred.scope ?? (trustedRule ? "scoped_claim" : "conditional_forecast"),
      endpoint_role: endpointRole,
      comparison: {
        predicted_outcome: pred.expected_outcome,
        observed_outcome: obsOutcome,
        baseline_value: effectiveBaseline,
        observed_value: evidence.observable_value,
        observed_delta: obsDelta,
        combined_uncertainty: combUnc,
        decision_delta: pred.decision_delta,
        censoring_applied: evidence.below_lod,
      },
      units: evidence.observable_unit || pred.observable_unit,
      assumptions,
      required_controls: reqControls,
      control_status: controlStatus,
      evidence_dependencies: depRef,
      reason_codes: Array.from(new Set(reasonCodes)),
      contributes_relative_support: contributesRelativeSupport,
      exclusivity,
      trusted_implication_rule: trustedRule,
      verified_checks: [...(evidence.verified_checks ?? [])],
      verified_assumptions: [...(evidence.verified_assumptions ?? [])],
    });
  }

  return results;
}

function dependencyKeyForResult(r: IntegrationResult): string {
  return r.evidence_dependencies?.dependency_key || r.evidence_id;
}

function deduplicateByDependency(
  hypothesisId: string,
  allIntegrations: IntegrationResult[]
): { items: IntegrationResult[]; duplicatesRemoved: number } {
  const byDep = new Map<string, IntegrationResult>();
  let duplicatesRemoved = 0;
  for (const r of allIntegrations) {
    if (r.hypothesis_id !== hypothesisId) continue;
    const key = dependencyKeyForResult(r);
    if (byDep.has(key)) {
      duplicatesRemoved += 1;
      continue;
    }
    byDep.set(key, r);
  }
  return { items: Array.from(byDep.values()), duplicatesRemoved };
}

function isRoutineBlankResult(r: IntegrationResult): boolean {
  return (
    r.endpoint_role === "routine_control" ||
    Boolean(r.reason_codes?.includes("routine_blank_no_relative_support"))
  );
}

function evaluateScopedRejectionGate(input: {
  hypothesis?: HypothesisRecord;
  deduped: IntegrationResult[];
}): {
  rejected: boolean;
  rejectionScope: string | null;
  reasonCodes: string[];
} {
  const { hypothesis, deduped } = input;
  const misses = deduped.filter(
    (r) => (r.forecast_result ?? (r.verdict === "contradicted" ? "miss" : "unresolved")) === "miss"
  );
  if (misses.length === 0) {
    return { rejected: false, rejectionScope: null, reasonCodes: [] };
  }

  const exclusivity: ClaimExclusivity =
    hypothesis?.exclusivity ??
    misses.find((r) => r.exclusivity)?.exclusivity ??
    "conditional";
  const rule =
    hypothesis?.trusted_implication_rule ??
    misses.find((r) => r.trusted_implication_rule)?.trusted_implication_rule ??
    null;

  if (!rule) {
    return {
      rejected: false,
      rejectionScope: null,
      reasonCodes: ["missing_trusted_implication_rule", "conditional_forecast_only"],
    };
  }

  const trustedSource =
    rule.source === "reviewed_domain_definition" ||
    (rule.source === "operator_approved_implication" && rule.operator_approved === true);
  if (!trustedSource) {
    return {
      rejected: false,
      rejectionScope: null,
      reasonCodes: ["untrusted_implication_rule"],
    };
  }

  if (exclusivity !== rule.applies_to_exclusivity) {
    return {
      rejected: false,
      rejectionScope: null,
      reasonCodes: [
        exclusivity === "nonexclusive"
          ? "nonexclusive_claim_compatible"
          : "claim_not_preregistered_exclusive",
      ],
    };
  }

  const blockReasons = new Set<string>();
  const qualifyingReplicates: IntegrationResult[] = [];

  for (const r of misses) {
    const obsName = r.evidence_dependencies?.observable_name ?? "";
    const obsMatches =
      obsName === rule.target_observable &&
      r.units === rule.target_unit &&
      r.endpoint_role !== "routine_control" &&
      r.endpoint_role !== "current_proxy" &&
      r.endpoint_role !== "surface_area_ratio";

    if (!obsMatches) {
      blockReasons.add("endpoint_outside_rule_scope");
      continue;
    }

    if (r.verdict === "incompatible") {
      blockReasons.add("incompatible_or_unfrozen_prediction");
      continue;
    }

    const checksSet = new Set(r.verified_checks ?? []);
    const assumptionsSet = new Set(r.verified_assumptions ?? []);
    const missingChecks = rule.required_quality_checks.filter((c) => !checksSet.has(c));
    const missingAssumptions = rule.required_assumptions.filter((a) => !assumptionsSet.has(a));

    if (r.control_status === "failed") {
      blockReasons.add("control_failed_suspends_conclusion");
      continue;
    }
    if (r.control_status === "unknown") {
      blockReasons.add("control_unverified_suspends_conclusion");
      continue;
    }
    if (missingChecks.length > 0) {
      blockReasons.add("missing_required_quality_checks");
      if (missingChecks.includes("complete_o2_recovery")) {
        blockReasons.add("missing_o2_recovery_check");
      }
      continue;
    }
    if (missingAssumptions.length > 0) {
      blockReasons.add("missing_required_assumptions");
      if (missingAssumptions.includes("complete_o2_recovery")) {
        blockReasons.add("missing_o2_recovery_check");
      }
      continue;
    }

    const obsVal = r.comparison?.observed_value;
    const unc = r.comparison?.combined_uncertainty ?? r.combined_uncertainty;
    const censoring = Boolean(r.comparison?.censoring_applied);
    if (obsVal === null || obsVal === undefined || unc === null || unc <= 0 || censoring) {
      blockReasons.add("insufficient_precision_or_censoring");
      continue;
    }

    if (CONF_Z_95 * unc > rule.tolerance) {
      blockReasons.add("insufficient_precision_for_tolerance");
      continue;
    }

    const upperBound = obsVal + CONF_Z_95 * unc;
    if (upperBound >= rule.expected_reference - rule.tolerance) {
      blockReasons.add("interval_not_entirely_below_tolerance");
      continue;
    }

    qualifyingReplicates.push(r);
  }

  const requiredReplicates = Math.max(2, rule.min_independent_replicates);
  if (qualifyingReplicates.length >= requiredReplicates) {
    return {
      rejected: true,
      rejectionScope: rule.rejection_scope,
      reasonCodes: ["scoped_rejection_verified"],
    };
  }

  if (qualifyingReplicates.length > 0 && blockReasons.size === 0) {
    blockReasons.add("insufficient_independent_replication");
  }
  return {
    rejected: false,
    rejectionScope: null,
    reasonCodes: Array.from(blockReasons),
  };
}

export function evaluateAdmissibleClaimUpdate(input: {
  hypothesisId: string;
  hypothesis?: HypothesisRecord;
  allIntegrations: IntegrationResult[];
  proxyEvidenceIds?: Set<string>;
}): AdmissibleClaimUpdate {
  const { hypothesisId, hypothesis, allIntegrations, proxyEvidenceIds = new Set() } = input;
  const { items: deduped, duplicatesRemoved } = deduplicateByDependency(
    hypothesisId,
    allIntegrations
  );

  const reasonCodes = new Set<string>();
  if (duplicatesRemoved > 0) {
    reasonCodes.add("shared_evidence_dependency_deduplicated");
  }

  let matches = 0;
  let misses = 0;
  let unresolved = 0;
  let relativeSup = 0;

  const materialStates: Array<Record<string, unknown>> = [];
  const endpointRoles = new Set<EndpointRole>();
  const units = new Set<string>();
  const assumptions = new Set<string>(hypothesis?.assumptions ?? []);
  const reqControls = new Set<string>();
  const dependencies: EvidenceDependencyRef[] = [];
  let hasFailedControl = false;
  let hasUnknownControl = false;
  let hasVerifiedControl = false;

  for (const r of deduped) {
    for (const rc of r.reason_codes ?? []) {
      reasonCodes.add(rc);
    }
    if (r.material_state) materialStates.push(r.material_state);
    if (r.endpoint_role) endpointRoles.add(r.endpoint_role);
    if (r.units) units.add(r.units);
    for (const a of r.assumptions ?? []) assumptions.add(a);
    for (const c of r.required_controls ?? []) reqControls.add(c);
    if (r.evidence_dependencies) dependencies.push(r.evidence_dependencies);

    if (r.control_status === "failed") hasFailedControl = true;
    else if (r.control_status === "unknown") hasUnknownControl = true;
    else if (r.control_status === "verified") hasVerifiedControl = true;

    const outcome =
      r.forecast_result ??
      (r.verdict === "supported" ? "match" : r.verdict === "contradicted" ? "miss" : "unresolved");
    const routineBlank = isRoutineBlankResult(r);
    const isProxy =
      proxyEvidenceIds.has(r.evidence_id) ||
      r.endpoint_role === "current_proxy" ||
      r.endpoint_role === "surface_area_ratio";

    if (outcome === "match") {
      matches += 1;
      if (
        !routineBlank &&
        !isProxy &&
        r.contributes_relative_support !== false &&
        r.control_status !== "failed" &&
        r.control_status !== "unknown"
      ) {
        relativeSup += 1;
      }
    } else if (outcome === "miss") {
      misses += 1;
    } else {
      unresolved += 1;
    }
  }

  const controlStatus: ControlStatus = hasFailedControl
    ? "failed"
    : hasUnknownControl
      ? "unknown"
      : hasVerifiedControl
        ? "verified"
        : "not_applicable";

  const scopedGate = evaluateScopedRejectionGate({ hypothesis, deduped });
  for (const rc of scopedGate.reasonCodes) reasonCodes.add(rc);

  let status: HypothesisStatus;
  let label: HypothesisRecord["relative_support_label"];
  let scope: string;
  let summary: string;

  if (scopedGate.rejected) {
    status = "falsified";
    label = "falsified";
    scope = scopedGate.rejectionScope ?? "scoped_rejected";
    summary = `Scoped rejection verified across ${misses} independent replicate(s): ${scope} No particular side reaction is identified.`;
  } else if (deduped.length === 0) {
    status = "active";
    label = "plausible_untested";
    scope = "untested";
    reasonCodes.add("untested_claim");
    summary = "Claim untested against experimental records; kept active.";
  } else if (hasFailedControl || hasUnknownControl) {
    status = "unresolved";
    label = "unresolved";
    scope = "control_suspended";
    summary = hasFailedControl
      ? "Conclusion suspended: required control or drift check failed."
      : "Conclusion suspended: required quality checks or controls remain unverified.";
  } else if (misses > 0) {
    status = "active";
    label = relativeSup > 0 ? "mixed" : "weakened";
    scope = "conditional_discrepancy_open";
    summary = `Forecast miss (${misses}) recorded under conditional assumptions without a satisfied scoped-rejection rule; mechanism remains open (not eliminated).`;
  } else if (relativeSup > 0) {
    status = "active";
    label = "supported";
    scope = "conditional_consistent";
    summary = `Consistent with ${relativeSup} independent non-proxy, non-blank check(s); conditional consistency only, not proof.`;
  } else if (matches > 0 && Array.from(deduped).every((r) => isRoutineBlankResult(r))) {
    status = "active";
    label = "plausible_untested";
    scope = "routine_blank_neutral";
    summary = "Routine reference/blank passed; contributes no relative support between competing claims.";
  } else {
    status = "unresolved";
    label = "unresolved";
    scope = "unresolved_or_proxy_only";
    summary = "Observed endpoint is inconclusive, proxy-only, or structural ratio; mechanism remains unresolved.";
  }

  return {
    hypothesis_id: hypothesisId,
    hypothesis_version: hypothesis?.version ?? 1,
    identity: {
      campaign_id: hypothesis?.campaign_id ?? deduped[0]?.campaign_id ?? "",
      hypothesis_id: hypothesisId,
      hypothesis_version: hypothesis?.version ?? 1,
    },
    material_state: materialStates,
    scope,
    endpoint_roles: Array.from(endpointRoles),
    comparison: {
      matches,
      misses,
      unresolved,
      distinct_independent_checks: deduped.length,
      deduplicated_observations: duplicatesRemoved,
    },
    units: Array.from(units),
    assumptions: Array.from(assumptions),
    required_controls: Array.from(reqControls),
    control_status: controlStatus,
    evidence_dependencies: dependencies,
    reason_codes: Array.from(reasonCodes).sort(),
    status,
    relative_support_label: label,
    support_count: relativeSup,
    contradiction_count: misses,
    inconclusive_count: unresolved,
    deterministic_summary: summary,
  };
}

export function computeSupportCounters(
  hypothesisId: string,
  allIntegrations: IntegrationResult[],
  proxyEvidenceIds: Set<string> = new Set(),
  hypothesis?: HypothesisRecord
): [number, number, number, number, HypothesisRecord["relative_support_label"]] {
  const update = evaluateAdmissibleClaimUpdate({
    hypothesisId,
    hypothesis,
    allIntegrations,
    proxyEvidenceIds,
  });
  return [
    update.support_count,
    update.contradiction_count,
    update.inconclusive_count,
    update.support_count,
    update.relative_support_label,
  ];
}

export function enforceScientificStatusRules(input: {
  hypothesisId: string;
  llmProposedStatus?: HypothesisStatus;
  allIntegrations: IntegrationResult[];
  proxyEvidenceIds?: Set<string>;
  hypothesis?: HypothesisRecord;
}): [HypothesisStatus, number, number, number, HypothesisRecord["relative_support_label"], string] {
  const { hypothesisId, allIntegrations, proxyEvidenceIds, hypothesis } = input;
  const update = evaluateAdmissibleClaimUpdate({
    hypothesisId,
    hypothesis,
    allIntegrations,
    proxyEvidenceIds,
  });
  return [
    update.status,
    update.support_count,
    update.contradiction_count,
    update.inconclusive_count,
    update.relative_support_label,
    ` [Deterministic decision: ${update.reason_codes.join(", ")}]`,
  ];
}

export function deriveScientificQuestionState(input: {
  campaign: CampaignConfig;
  hypotheses: HypothesisRecord[];
  evidence: EvidenceRecord[];
  requests: ExperimentRequest[];
  integrations: IntegrationResult[];
}): ScientificQuestionState {
  const { campaign, hypotheses, evidence, requests, integrations } = input;
  const proxyEvIds = new Set(
    evidence.filter((e) => e.is_proxy_only || e.is_control).map((e) => e.evidence_id)
  );
  const reqById = new Map(requests.map((r) => [r.request_id, r]));

  const claimUpdates = hypotheses.map((h) =>
    evaluateAdmissibleClaimUpdate({
      hypothesisId: h.hypothesis_id,
      hypothesis: h,
      allIntegrations: integrations,
      proxyEvidenceIds: proxyEvIds,
    })
  );

  const activeIds = claimUpdates
    .filter((u) => u.status !== "falsified" && u.status !== "unresolved")
    .map((u) => u.hypothesis_id)
    .sort();
  const rejectedIds = claimUpdates
    .filter((u) => u.status === "falsified")
    .map((u) => u.hypothesis_id)
    .sort();
  const unresolvedIds = claimUpdates
    .filter((u) => u.status === "unresolved")
    .map((u) => u.hypothesis_id)
    .sort();

  const observedQuantities: ScientificQuestionState["observed_quantities"] = [];
  const discrepancies: ScientificQuestionDiscrepancy[] = [];
  let postTransferO2Resolved = false;

  const sortedEvidence = evidence
    .slice()
    .sort((a, b) => a.run_order - b.run_order || a.evidence_id.localeCompare(b.evidence_id));

  for (const ev of sortedEvidence) {
    const req = reqById.get(ev.request_id);
    const protocolId = req?.protocol_id ?? String(ev.raw_metadata?.imported_protocol_id ?? "");
    const reqControls = req?.controls_required ?? ev.controls_required ?? [];
    const ctrlStatus = determineControlStatus(ev, reqControls);
    const role = inferEndpointRole(ev.observable_name, {
      is_control: ev.is_control,
      is_reference_or_blank: req?.is_reference_or_blank ?? ev.is_reference_or_blank,
      is_proxy_only: ev.is_proxy_only,
    });

    observedQuantities.push({
      evidence_id: ev.evidence_id,
      protocol_id: protocolId,
      observable_name: ev.observable_name,
      observable_value: ev.observable_value,
      uncertainty: ev.uncertainty,
      baseline_value: ev.baseline_value,
      units: ev.observable_unit,
      control_status: ctrlStatus,
      endpoint_role: role,
      scope: ev.operating_conditions.transfer_to_clean ? "post_transfer" : "no_transfer",
    });

    const evInts = integrations.filter((r) => r.evidence_id === ev.evidence_id);
    const hasMiss = evInts.some((r) => (r.forecast_result ?? (r.verdict === "contradicted" ? "miss" : "unresolved")) === "miss");
    const nominalDelta = req?.decision_delta ?? campaign.decision_delta_default;
    const isFarBelowNominal =
      ev.observable_value !== null &&
      ev.baseline_value !== null &&
      ev.uncertainty !== null &&
      Math.abs(ev.observable_value - ev.baseline_value) - CONF_Z_95 * ev.uncertainty > nominalDelta &&
      !ev.is_reference_or_blank;

    if (hasMiss || ev.control_passed === false || isFarBelowNominal) {
      const reasons = Array.from(
        new Set(evInts.flatMap((r) => r.reason_codes ?? []))
      ).sort();
      const valStr =
        ev.observable_value === null
          ? "MISSING"
          : `${ev.observable_value}${ev.uncertainty !== null ? ` ± ${ev.uncertainty}` : ""} ${ev.observable_unit}`;
      const baseStr = ev.baseline_value !== null ? ` vs nominal ${ev.baseline_value}` : "";
      discrepancies.push({
        evidence_id: ev.evidence_id,
        protocol_id: protocolId,
        observable_name: ev.observable_name,
        observed_value: ev.observable_value,
        uncertainty: ev.uncertainty,
        baseline_value: ev.baseline_value,
        units: ev.observable_unit,
        control_status: ctrlStatus,
        reason_codes: reasons,
        summary: `${protocolId || ev.observable_name}: observed ${valStr}${baseStr} (${ctrlStatus} controls; explanation open).`,
      });
    }
  }

  const postTransferArms = sortedEvidence.filter(
    (ev) =>
      ev.observable_name === "o2_rate_geom_nmol_s_cm2" &&
      ev.operating_conditions?.transfer_to_clean === true
  );
  const latestBPost =
    [...postTransferArms]
      .reverse()
      .find((ev) => !ev.is_control && !(reqById.get(ev.request_id)?.is_reference_or_blank ?? ev.is_reference_or_blank)) ??
    null;
  const latestAPost =
    [...postTransferArms]
      .reverse()
      .find((ev) => Boolean(reqById.get(ev.request_id)?.is_reference_or_blank ?? ev.is_reference_or_blank)) ??
    null;
  const controlAuditChecks = sortedEvidence.filter(
    (ev) =>
      ev.is_control ||
      Boolean(reqById.get(ev.request_id)?.is_reference_or_blank ?? ev.is_reference_or_blank)
  );
  const postTransferContrast =
    latestBPost || latestAPost
      ? evaluateTwoArmContrast({
          contrastId: "post_transfer_o2_contrast",
          label: "Post-transfer O2 persistence (B_post - A_post)",
          armB: latestBPost,
          armA: latestAPost,
          controlChecks: controlAuditChecks,
          effectMargin:
            (latestBPost ? reqById.get(latestBPost.request_id)?.decision_delta : undefined) ?? 2.5,
        })
      : null;

  postTransferO2Resolved = Boolean(
    postTransferContrast &&
      (postTransferContrast.outcome === "positive_persistence" ||
        postTransferContrast.outcome === "bounded_null_equivalent")
  );

  const allReasonCodes = Array.from(
    new Set([
      ...claimUpdates.flatMap((u) => u.reason_codes),
      ...(postTransferO2Resolved ? ["post_transfer_o2_measured"] : ["post_transfer_o2_unresolved"]),
      ...(postTransferContrast ? postTransferContrast.reason_codes : []),
    ])
  ).sort();

  const nonRejectedCount = activeIds.length + unresolvedIds.length;
  const resolved =
    postTransferO2Resolved &&
    rejectedIds.length > 0 &&
    nonRejectedCount <= 1 &&
    discrepancies.every((d) => d.control_status === "verified");

  const parts: string[] = [];
  if (observedQuantities.length === 0) {
    parts.push("No experimental observations recorded yet.");
  } else {
    parts.push(
      `Observed ${observedQuantities.length} run(s); ${nonRejectedCount} non-eliminated claim(s) and ${rejectedIds.length} scoped rejection(s).`
    );
  }
  if (discrepancies.length > 0) {
    parts.push(`Discrepancy flagged: ${discrepancies.map((d) => d.summary).join(" ")}`);
  }
  if (postTransferContrast) {
    parts.push(postTransferContrast.summary);
  } else if (!postTransferO2Resolved) {
    parts.push("Post-transfer oxygen production comparison remains unresolved.");
  }

  return {
    campaign_id: campaign.campaign_id,
    question: campaign.scientific_question,
    status: campaign.status,
    resolved,
    post_transfer_o2_resolved: postTransferO2Resolved,
    active_claim_ids: activeIds,
    rejected_claim_ids: rejectedIds,
    unresolved_claim_ids: unresolvedIds,
    discrepancies_flagged: discrepancies,
    observed_quantities: observedQuantities,
    reason_codes: allReasonCodes,
    bounded_conclusion: parts.join(" "),
    post_transfer_contrast: postTransferContrast,
  };
}

export function groupEquivalenceClasses(
  activeHypotheses: HypothesisRecord[],
  predictionMatrix: Record<string, Record<string, PredictionOutcome>>,
  candidateProtocolIds: string[]
): EquivalenceGroup[] {
  const buckets = new Map<string, { sig: PredictionOutcome[]; hids: string[] }>();
  for (const hyp of activeHypotheses) {
    const sig = candidateProtocolIds.map(
      (pid) => predictionMatrix[hyp.hypothesis_id]?.[pid] ?? "unknown"
    );
    const key = sig.join("|");
    const entry = buckets.get(key) ?? { sig, hids: [] };
    entry.hids.push(hyp.hypothesis_id);
    buckets.set(key, entry);
  }

  const sortedEntries = Array.from(buckets.values()).sort(
    (a, b) => b.hids.length - a.hids.length || a.hids[0].localeCompare(b.hids[0])
  );

  return sortedEntries.map((entry, idx) => {
    const sigMap: Record<string, PredictionOutcome> = {};
    candidateProtocolIds.forEach((pid, i) => {
      sigMap[pid] = entry.sig[i];
    });
    const note =
      entry.hids.length > 1
        ? `${entry.hids.length} distinct hypotheses share identical predictions across currently available protocols; additional observables/conditions are needed to separate them.`
        : "Unique prediction signature among active hypotheses.";
    return {
      group_id: `EQ${idx + 1}`,
      hypothesis_ids: [...entry.hids].sort(),
      prediction_signature: sigMap,
      distinct_mechanisms_note: note,
    };
  });
}

export function isControlFollowupNeeded(evidenceHistory: EvidenceRecord[]): [boolean, string] {
  const pending = new Map<string, EvidenceRecord>();
  for (const ev of evidenceHistory) {
    if (ev.observable_name === "overpotential_margin_V") continue;
    const key = `${ev.cell_id}::${ev.observable_name}`;
    const hasMetaErr = ev.quality_flags.some(
      (f) => f === "operating_condition_mismatch" || f === "missing_observation_metadata"
    );
    if (ev.control_passed === false || ev.quality_flags.includes("instrumental_drift_present")) {
      pending.set(key, ev);
    } else if (ev.control_passed === true && !hasMetaErr) {
      pending.delete(key);
    }
  }
  if (pending.size > 0) {
    const vals = Array.from(pending.values());
    const ev = vals[vals.length - 1];
    return [true, `Unresolved control/drift on ${ev.cell_id}/${ev.observable_name}; relevant control required.`];
  }
  return [false, ""];
}

function hasUnverifiedProxyGain(evidenceHistory: EvidenceRecord[]): boolean {
  let lastProxyIdx = -1;
  for (let idx = 0; idx < evidenceHistory.length; idx += 1) {
    const ev = evidenceHistory[idx];
    if (ev.is_proxy_only && ev.baseline_value !== null && ev.observable_value !== null) {
      if (Math.abs(ev.observable_value - ev.baseline_value) > 1.5 * (ev.uncertainty ?? 0.5)) {
        lastProxyIdx = idx;
      }
    }
  }
  if (lastProxyIdx === -1) return false;
  return !evidenceHistory.slice(lastProxyIdx + 1).some((ev) => !ev.is_proxy_only && !ev.is_control);
}

function pairs<T>(items: T[]): Array<[T, T]> {
  const out: Array<[T, T]> = [];
  for (let i = 0; i < items.length; i += 1) {
    for (let j = i + 1; j < items.length; j += 1) {
      out.push([items[i], items[j]]);
    }
  }
  return out;
}

export function evaluateTwoArmContrast(input: {
  contrastId: string;
  label: string;
  armB: EvidenceRecord | null;
  armA: EvidenceRecord | null;
  controlChecks?: EvidenceRecord[];
  effectMargin: number;
  equivalenceMargin?: number;
  covarianceAssumption?: CovarianceAssumption;
  covariance?: number | null;
}): ContrastEvaluationResult {
  const {
    contrastId,
    label,
    armB,
    armA,
    controlChecks = [],
    effectMargin,
    equivalenceMargin = effectMargin,
    covarianceAssumption = "independent_zero_cov",
    covariance = null,
  } = input;

  if (!armB || !armA) {
    return {
      contrast_id: contrastId,
      label,
      outcome: "unresolved_missing_arm",
      difference_estimate: null,
      difference_variance: null,
      difference_sd: null,
      ci_lower: null,
      ci_upper: null,
      censoring_bounds: null,
      covariance_assumption: covarianceAssumption,
      covariance_used: null,
      equivalence_margin: equivalenceMargin,
      design_type: "incomplete",
      sample_ids: { arm_b: armB?.sample_id ?? null, arm_a: armA?.sample_id ?? null },
      units: armB?.observable_unit || armA?.observable_unit || "",
      reason_codes: ["missing_matched_arm_or_baseline"],
      summary: `Contrast '${label}' cannot be resolved: missing ${!armB ? "treatment arm B" : "matched control/baseline arm A"}.`,
    };
  }

  const sameSample = armB.sample_id === armA.sample_id;
  const bothTransferStateDiffers =
    Boolean(armB.operating_conditions?.transfer_to_clean) !== Boolean(armA.operating_conditions?.transfer_to_clean);
  const designType: ContrastEvaluationResult["design_type"] = sameSample
    ? "same_sample"
    : bothTransferStateDiffers
      ? "distinct_sample_pre_and_post"
      : "distinct_sample_between_run";

  const failedControls = [armB, armA, ...controlChecks].filter(
    (ev) =>
      ev.control_passed === false ||
      ev.quality_flags.includes("instrumental_drift_present") ||
      ev.quality_flags.includes("reference_control_failed_anomaly_detected")
  );
  if (failedControls.length > 0) {
    return {
      contrast_id: contrastId,
      label,
      outcome: "suspended_control_failed",
      difference_estimate: null,
      difference_variance: null,
      difference_sd: null,
      ci_lower: null,
      ci_upper: null,
      censoring_bounds: null,
      covariance_assumption: covarianceAssumption,
      covariance_used: null,
      equivalence_margin: equivalenceMargin,
      design_type: designType,
      sample_ids: { arm_b: armB.sample_id, arm_a: armA.sample_id },
      units: armB.observable_unit,
      reason_codes: ["control_or_carryover_failed_suspends_contrast"],
      summary: `Contrast '${label}' suspended: carryover, blank, or drift control failed on ${failedControls.map((e) => e.evidence_id).join(", ")}.`,
    };
  }

  const unitMismatch = armB.observable_unit !== armA.observable_unit;
  const condTimeB = armB.operating_conditions?.conditioning_time_s;
  const condTimeA = armA.operating_conditions?.conditioning_time_s;
  const condTimeMismatch =
    condTimeB !== undefined &&
    condTimeA !== undefined &&
    Number(condTimeB) !== Number(condTimeA);
  const transferMismatch =
    bothTransferStateDiffers &&
    !label.toLowerCase().includes("pre vs post") &&
    !label.toLowerCase().includes("pre_vs_post");

  if (unitMismatch || condTimeMismatch || transferMismatch || armB.observable_name !== armA.observable_name) {
    return {
      contrast_id: contrastId,
      label,
      outcome: "unresolved_unmatched_conditions",
      difference_estimate: null,
      difference_variance: null,
      difference_sd: null,
      ci_lower: null,
      ci_upper: null,
      censoring_bounds: null,
      covariance_assumption: covarianceAssumption,
      covariance_used: null,
      equivalence_margin: equivalenceMargin,
      design_type: designType,
      sample_ids: { arm_b: armB.sample_id, arm_a: armA.sample_id },
      units: armB.observable_unit || armA.observable_unit,
      reason_codes: ["unmatched_arm_conditions_or_units"],
      summary: `Contrast '${label}' unresolved: units or conditioning/transfer conditions do not match between arms.`,
    };
  }

  if (
    armB.observable_value === null ||
    armA.observable_value === null ||
    armB.uncertainty === null ||
    armA.uncertainty === null ||
    !Number.isFinite(armB.uncertainty) ||
    !Number.isFinite(armA.uncertainty) ||
    armB.uncertainty < 0 ||
    armA.uncertainty < 0 ||
    armB.quality_flags.includes("missing_uncertainty") ||
    armA.quality_flags.includes("missing_uncertainty")
  ) {
    return {
      contrast_id: contrastId,
      label,
      outcome: "unresolved_missing_uncertainty",
      difference_estimate: null,
      difference_variance: null,
      difference_sd: null,
      ci_lower: null,
      ci_upper: null,
      censoring_bounds: null,
      covariance_assumption: covarianceAssumption,
      covariance_used: null,
      equivalence_margin: equivalenceMargin,
      design_type: designType,
      sample_ids: { arm_b: armB.sample_id, arm_a: armA.sample_id },
      units: armB.observable_unit,
      reason_codes: ["missing_uncertainty"],
      summary: `Contrast '${label}' unresolved: missing observable value or uncertainty on one or both arms.`,
    };
  }

  if (covarianceAssumption === "known_covariance" && (covariance === null || !Number.isFinite(covariance))) {
    return {
      contrast_id: contrastId,
      label,
      outcome: "unresolved_missing_uncertainty",
      difference_estimate: null,
      difference_variance: null,
      difference_sd: null,
      ci_lower: null,
      ci_upper: null,
      censoring_bounds: null,
      covariance_assumption: covarianceAssumption,
      covariance_used: null,
      equivalence_margin: equivalenceMargin,
      design_type: designType,
      sample_ids: { arm_b: armB.sample_id, arm_a: armA.sample_id },
      units: armB.observable_unit,
      reason_codes: ["missing_known_covariance"],
      summary: `Contrast '${label}' unresolved: known_covariance selected but Cov(A,B) was not provided.`,
    };
  }

  const sb = armB.uncertainty;
  const sa = armA.uncertainty;
  const maxCov = sb * sa;
  let covUsed: number;
  if (covarianceAssumption === "independent_zero_cov") {
    covUsed = 0.0;
  } else if (covarianceAssumption === "known_covariance") {
    covUsed = Math.max(-maxCov, Math.min(maxCov, Number(covariance)));
  } else {
    // Unknown covariance: worst-case conservative positive variance bound Var(B-A) <= (sb + sa)^2
    covUsed = -maxCov;
  }

  const diffVar = Math.max(0.0, sb * sb + sa * sa - 2.0 * covUsed);
  const diffSd = Math.sqrt(diffVar);

  // Left-censoring interval bounds for non-negative below-LOD readings
  const bLower = armB.below_lod ? 0.0 : armB.observable_value;
  const bUpper = armB.below_lod ? (armB.detection_limit ?? 0.0) : armB.observable_value;
  const aLower = armA.below_lod ? 0.0 : armA.observable_value;
  const aUpper = armA.below_lod ? (armA.detection_limit ?? 0.0) : armA.observable_value;

  const diffMin = bLower - aUpper;
  const diffMax = bUpper - aLower;
  const diffEstimate = roundTo(0.5 * (diffMin + diffMax), 4);
  const ciLower = roundTo(diffMin - CONF_Z_95 * diffSd, 4);
  const ciUpper = roundTo(diffMax + CONF_Z_95 * diffSd, 4);
  const censoringBounds = armB.below_lod || armA.below_lod
    ? { lower: roundTo(diffMin, 4), upper: roundTo(diffMax, 4) }
    : null;

  let outcome: ContrastEvaluationResult["outcome"];
  const reasonCodes: string[] = [designType];
  if (covarianceAssumption === "unknown_conservative") {
    reasonCodes.push("unknown_covariance_conservative_bound");
  }
  if (censoringBounds) {
    reasonCodes.push("left_censored_lod_bounds_applied");
  }

  if (ciLower > 0 && ciLower >= equivalenceMargin) {
    outcome = "positive_persistence";
    reasonCodes.push("contrast_ci_above_margin");
  } else if (Math.max(Math.abs(ciLower), Math.abs(ciUpper)) <= equivalenceMargin) {
    outcome = "bounded_null_equivalent";
    reasonCodes.push("contrast_ci_within_equivalence_margin");
  } else {
    outcome = "unresolved_noisy";
    reasonCodes.push("contrast_ci_straddles_zero_or_margin");
  }

  const sampleNote =
    designType === "distinct_sample_pre_and_post"
      ? `Distinct samples (${armB.sample_id} vs ${armA.sample_id}); not single-electrode longitudinal tracking.`
      : `Samples ${armB.sample_id} vs ${armA.sample_id} (${designType}).`;

  return {
    contrast_id: contrastId,
    label,
    outcome,
    difference_estimate: diffEstimate,
    difference_variance: roundTo(diffVar, 4),
    difference_sd: roundTo(diffSd, 4),
    ci_lower: ciLower,
    ci_upper: ciUpper,
    censoring_bounds: censoringBounds,
    covariance_assumption: covarianceAssumption,
    covariance_used: roundTo(covUsed, 4),
    equivalence_margin: equivalenceMargin,
    design_type: designType,
    sample_ids: { arm_b: armB.sample_id, arm_a: armA.sample_id },
    units: armB.observable_unit,
    reason_codes: reasonCodes,
    summary:
      `${label}: B-A=${diffEstimate} ± ${roundTo(diffSd, 4)} ${armB.observable_unit} ` +
      `(95% CI [${ciLower}, ${ciUpper}] vs margin ±${equivalenceMargin}) -> ${outcome}. ${sampleNote}`,
  };
}

function detectGoalAndCapabilityGaps(
  scientificQuestion: string,
  testbed: TestbedSpec
): {
  goalMode: ExperimentPlan["goal_mode"];
  missingCapabilities: string[];
  untestableReason: string;
} {
  const q = scientificQuestion.toLowerCase();
  const corpus = `${testbed.domain_summary} ${Object.keys(testbed.observable_definitions).join(" ")} ${Object.values(testbed.observable_definitions).join(" ")}`.toLowerCase();

  // Check if question asks for instrumentation/capabilities absent from testbed
  const unsupportedProbes: Array<{ re: RegExp; capability: string }> = [
    { re: /\b(operando\s+xas|xanes|exafs|m[oö]ssbauer|raman|synchrotron)\b/i, capability: "operando_spectroscopy_or_xas" },
    { re: /\b(18o|o-?18|isotop(e|ic)\s+label)\b/i, capability: "isotopic_o18_mass_spectrometry" },
    { re: /\b(atomic[- ]site|crystal\s+facet|stm|tem|hrtem)\b/i, capability: "atomic_site_operando_microscopy" },
    { re: /\b(dft|ab[- ]initio|density\s+functional)\b/i, capability: "quantum_chemical_dft_solver" },
  ];
  const missingCapabilities: string[] = [];
  for (const probe of unsupportedProbes) {
    if (probe.re.test(q) && !probe.re.test(corpus)) {
      missingCapabilities.push(probe.capability);
    }
  }
  if (missingCapabilities.length > 0) {
    return {
      goalMode: "unsupported_capability",
      missingCapabilities,
      untestableReason: `Untestable with current capabilities: requires ${missingCapabilities.join(", ")}; proxies will not be substituted.`,
    };
  }

  if (/\b(transfer|persist|purified|post[- ]transfer|carryover)\b/i.test(q)) {
    const hasCleanTransferO2 = testbed.baseline_protocols.some(
      (p) =>
        p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
        Boolean(p.intervention_params.transfer_to_clean) &&
        !p.is_control
    );
    const hasShamTransfer = testbed.baseline_protocols.some(
      (p) =>
        p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
        Boolean(p.intervention_params.transfer_to_clean) &&
        p.is_reference_or_blank
    );
    const missing: string[] = [];
    if (!hasCleanTransferO2) missing.push("post_transfer_calibrated_o2_protocol");
    if (!hasShamTransfer) missing.push("matched_sham_transfer_control_arm");
    if (missing.length > 0) {
      return {
        goalMode: "unsupported_capability",
        missingCapabilities: missing,
        untestableReason: `Untestable transfer-persistence contrast: missing ${missing.join(", ")}; proxies/area ratios cannot substitute.`,
      };
    }
    return {
      goalMode: "post_transfer_persistence",
      missingCapabilities: [],
      untestableReason: "",
    };
  }

  if (/\b(faradaic|side[- ]current|parasitic|corrosion)\b/i.test(q)) {
    const hasFe = testbed.baseline_protocols.some((p) => p.observable_name === "faradaic_efficiency");
    return {
      goalMode: hasFe ? "faradaic_side_current" : "unsupported_capability",
      missingCapabilities: hasFe ? [] : ["faradaic_efficiency_gas_quantification"],
      untestableReason: hasFe ? "" : "Missing Faradaic efficiency / gas collection protocol.",
    };
  }

  if (/\b(ecsa|rough|capacitance|surface\s+area|intrinsic\s+turnover)\b/i.test(q)) {
    return {
      goalMode: "surface_area_ecsa",
      missingCapabilities: [],
      untestableReason: "",
    };
  }

  if (/\b(carryover|glassware|contaminat|icp-ms|dissolved\s+fe)\b/i.test(q)) {
    return {
      goalMode: "carryover_audit",
      missingCapabilities: [],
      untestableReason: "",
    };
  }

  return {
    goalMode: "mechanism_discrimination",
    missingCapabilities: [],
    untestableReason: "",
  };
}

export function buildExperimentPlan(input: {
  scientificQuestion: string;
  testbed: TestbedSpec;
  evidenceHistory: EvidenceRecord[];
  requests?: ExperimentRequest[];
  executedProtocolCounts?: Record<string, number>;
  remainingCost: number;
  remainingTimeHr: number;
  remainingCycles: number;
  maxCycles?: number;
  costBudgetTotal?: number;
  timeBudgetTotal?: number;
  covarianceAssumption?: CovarianceAssumption;
}): ExperimentPlan {
  const {
    scientificQuestion,
    testbed,
    evidenceHistory,
    requests = [],
    executedProtocolCounts = {},
    remainingCost,
    remainingTimeHr,
    remainingCycles,
    maxCycles = remainingCycles,
    costBudgetTotal = remainingCost,
    timeBudgetTotal = remainingTimeHr,
    covarianceAssumption = "independent_zero_cov",
  } = input;

  const { goalMode, missingCapabilities, untestableReason } = detectGoalAndCapabilityGaps(
    scientificQuestion,
    testbed
  );
  const byId = new Map(testbed.baseline_protocols.map((p) => [p.protocol_id, p]));
  const reqById = new Map(requests.map((r) => [r.request_id, r]));
  const executedSet = new Set(
    Object.entries(executedProtocolCounts)
      .filter(([, count]) => count > 0)
      .map(([pid]) => pid)
  );
  const evByProto = new Map<string, EvidenceRecord>();
  for (const ev of evidenceHistory) {
    const pid = reqById.get(ev.request_id)?.protocol_id ?? String(ev.raw_metadata?.imported_protocol_id ?? "");
    if (pid) evByProto.set(pid, ev);
  }

  const pickByPred = (pred: (p: CandidateProtocol) => boolean): CandidateProtocol | undefined =>
    testbed.baseline_protocols.find(pred);

  const bPost = pickByPred(
    (p) =>
      p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
      Boolean(p.intervention_params.transfer_to_clean) &&
      Number(p.intervention_params.electrolyte_fe_uM ?? 0) > 1.0 &&
      Number(p.intervention_params.prep_fe_frac ?? 0) === 0 &&
      !p.is_control
  );
  const aPost =
    (bPost?.requires_comparison_protocol_id ? byId.get(bPost.requires_comparison_protocol_id) : undefined) ??
    pickByPred(
      (p) =>
        p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
        Boolean(p.intervention_params.transfer_to_clean) &&
        p.is_reference_or_blank
    );
  const bPre = pickByPred(
    (p) =>
      p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
      !p.intervention_params.transfer_to_clean &&
      Number(p.intervention_params.electrolyte_fe_uM ?? 0) > 1.0 &&
      !p.is_control
  );
  const aPre =
    (bPre?.requires_comparison_protocol_id ? byId.get(bPre.requires_comparison_protocol_id) : undefined) ??
    pickByPred(
      (p) =>
        p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
        !p.intervention_params.transfer_to_clean &&
        p.is_reference_or_blank &&
        Number(p.intervention_params.conditioning_time_s ?? 0) === 3600
    ) ??
    pickByPred((p) => p.is_reference_or_blank && p.observable_name === "o2_rate_geom_nmol_s_cm2");

  const carryoverProto = pickByPred(
    (p) =>
      p.is_control &&
      p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
      String(p.intervention_params.cell_role ?? "") === "working_cell"
  );
  const residualFeProto = pickByPred((p) => p.observable_name === "electrolyte_fe_uM");
  const prepO2Proto = pickByPred(
    (p) =>
      p.observable_name === "o2_rate_geom_nmol_s_cm2" &&
      Number(p.intervention_params.prep_fe_frac ?? 0) > 0 &&
      !p.intervention_params.transfer_to_clean
  );
  const feProto = pickByPred((p) => p.observable_name === "faradaic_efficiency");
  const ecsaProto = pickByPred((p) => p.observable_name === "ecsa_ratio");
  const ecsaNormProto = pickByPred((p) => p.observable_name === "o2_rate_ecsa_norm_nmol_s_cm2");

  const makeArm = (
    armId: string,
    label: string,
    role: ContrastArmSpec["role"],
    proto: CandidateProtocol | undefined,
    required = true,
    prereqIds: string[] = []
  ): ContrastArmSpec => {
    const pid = proto?.protocol_id ?? null;
    const ev = pid ? evByProto.get(pid) : undefined;
    return {
      arm_id: armId,
      label,
      role,
      protocol_id: pid,
      required,
      completed: Boolean(pid && (executedSet.has(pid) || ev)),
      evidence_id: ev?.evidence_id ?? null,
      sample_id: ev?.sample_id ?? null,
      prerequisite_protocol_ids: prereqIds,
      matched_conditions: proto ? { ...proto.intervention_params } : {},
      required_controls: proto ? [...proto.controls_required] : [],
      endpoint: proto?.observable_name ?? "",
      units: proto?.observable_unit ?? "",
      expected_cost: proto?.expected_cost ?? 0,
      expected_duration_hr: proto?.expected_duration_hr ?? 0,
    };
  };

  let arms: ContrastArmSpec[] = [];
  const dependencies: ExperimentPlan["dependencies"] = [];
  let primaryEndpoint = testbed.default_reference_observable;
  let primaryUnits = "nmol s^-1 cm^-2";
  let effectMargin = testbed.default_decision_delta;

  if (goalMode === "unsupported_capability") {
    arms = [];
  } else if (goalMode === "post_transfer_persistence") {
    arms = [
      makeArm("B_post", "Fe-conditioned transferred to clean cell (B_post)", "treatment", bPost, true, aPost ? [aPost.protocol_id] : []),
      makeArm("A_post", "Low-Fe matched sham-transfer control (A_post)", "sham_control", aPost, true),
      makeArm("carryover_check", "Working-cell carryover audit / blank control", "carryover_control", carryoverProto, true),
      makeArm("B_pre", "Fe-conditioned prior to transfer (B_pre, distinct sample)", "baseline_pre", bPre, true, aPre ? [aPre.protocol_id] : []),
      makeArm("A_pre", "Low-Fe matched pre-transfer baseline (A_pre, 3600 s)", "baseline_pre", aPre, true),
      makeArm("residual_fe", "Electrolyte dissolved Fe check (ICP-MS, >= 0.05 uM LOD)", "residual_check", residualFeProto, true),
    ];
    if (aPost && bPost) dependencies.push({ from: "A_post", to: "B_post", kind: "prerequisite_control" });
    if (aPre && bPre) dependencies.push({ from: "A_pre", to: "B_pre", kind: "baseline_pair" });
    if (carryoverProto) dependencies.push({ from: "carryover_check", to: "B_post", kind: "carryover_gate" });
  } else if (goalMode === "faradaic_side_current") {
    primaryEndpoint = "faradaic_efficiency";
    primaryUnits = "fraction";
    effectMargin = feProto?.decision_delta ?? 0.12;
    arms = [
      makeArm("FE_prep", "Faradaic efficiency charge-balance audit", "treatment", feProto, true, prepO2Proto ? [prepO2Proto.protocol_id] : []),
      makeArm("O2_prep", "Calibrated O2 rate of Fe-prepared film", "baseline_pre", prepO2Proto, true),
      makeArm("Blank_ref", "Clean-cell blank reference", "sham_control", aPre, true),
    ];
  } else if (goalMode === "surface_area_ecsa") {
    primaryEndpoint = "o2_rate_ecsa_norm_nmol_s_cm2";
    primaryUnits = "nmol s^-1 cm_ECSA^-2";
    effectMargin = ecsaNormProto?.decision_delta ?? 3.0;
    arms = [
      makeArm("ECSA_norm_post", "ECSA-normalized intrinsic O2 activity post-transfer", "treatment", ecsaNormProto, true, ecsaProto ? [ecsaProto.protocol_id] : []),
      makeArm("ECSA_ratio", "Double-layer capacitance ECSA ratio after conditioning", "baseline_pre", ecsaProto, true),
      makeArm("B_post", "Geometric O2 rate post-transfer", "baseline_pre", bPost, true),
      makeArm("A_post", "Matched sham-transfer control", "sham_control", aPost, true),
    ];
  } else if (goalMode === "carryover_audit") {
    primaryEndpoint = "electrolyte_fe_uM";
    primaryUnits = "uM";
    effectMargin = residualFeProto?.decision_delta ?? 0.2;
    arms = [
      makeArm("carryover_check", "Working-cell bare-Ni carryover audit", "carryover_control", carryoverProto, true),
      makeArm("residual_fe", "ICP-MS dissolved Fe measurement", "residual_check", residualFeProto, true),
      makeArm("Blank_ref", "Acid-cleaned clean reference blank", "sham_control", aPre, true),
    ];
  } else {
    arms = [
      makeArm("O2_prep", "Fe-prepared purified O2 rate", "treatment", prepO2Proto, true),
      makeArm("B_post", "Fe-conditioned transferred to clean cell (B_post)", "treatment", bPost, true),
      makeArm("A_post", "Matched sham-transfer control (A_post)", "sham_control", aPost, true),
      makeArm("B_pre", "Fe-conditioned uptake O2 rate (B_pre)", "baseline_pre", bPre, true),
      makeArm("Blank_ref", "Clean-cell blank reference", "sham_control", aPre, true),
    ];
  }

  const remainingArms = arms.filter((a) => a.required && !a.completed);
  const smallestSequence = arms.filter((a) => a.required && a.protocol_id).map((a) => a.protocol_id!);
  const totalCompleteCost = roundTo(
    arms.filter((a) => a.required).reduce((s, a) => s + a.expected_cost, 0),
    3
  );
  const totalCompleteTime = roundTo(
    arms.filter((a) => a.required).reduce((s, a) => s + a.expected_duration_hr, 0),
    3
  );
  const totalCompleteCycles = smallestSequence.length;

  const remainingCostNeeded = roundTo(remainingArms.reduce((s, a) => s + a.expected_cost, 0), 3);
  const remainingTimeNeeded = roundTo(remainingArms.reduce((s, a) => s + a.expected_duration_hr, 0), 3);
  const feasibleComplete =
    goalMode !== "unsupported_capability" &&
    remainingArms.length <= remainingCycles &&
    remainingCostNeeded <= remainingCost + 1e-9 &&
    remainingTimeNeeded <= remainingTimeHr + 1e-9;

  // Compute partial attainable plan within remaining {cycles, cost, time}
  const steps: ExperimentPlan["partial_attainable_plan"]["steps"] = [];
  let usedCost = 0;
  let usedTime = 0;
  const unresolvedSubquestions: string[] = [];

  for (const arm of remainingArms) {
    if (!arm.protocol_id) continue;
    const fitsCycles = steps.length + 1 <= remainingCycles;
    const fitsCost = usedCost + arm.expected_cost <= remainingCost + 1e-9;
    const fitsTime = usedTime + arm.expected_duration_hr <= remainingTimeHr + 1e-9;
    if (fitsCycles && fitsCost && fitsTime) {
      const proto = byId.get(arm.protocol_id);
      steps.push({
        arm_id: arm.arm_id,
        protocol_id: arm.protocol_id,
        title: proto?.title ?? arm.label,
        role: arm.role,
        cost: arm.expected_cost,
        duration_hr: arm.expected_duration_hr,
        satisfies_subquestion: arm.label,
      });
      usedCost = roundTo(usedCost + arm.expected_cost, 3);
      usedTime = roundTo(usedTime + arm.expected_duration_hr, 3);
    } else {
      unresolvedSubquestions.push(arm.label);
    }
  }

  const plannedStepIds = new Set(steps.map((s) => s.arm_id));
  const missingActions = remainingArms
    .filter((a) => !plannedStepIds.has(a.arm_id))
    .map((a) => ({
      arm_id: a.arm_id,
      protocol_id: a.protocol_id,
      title: (a.protocol_id ? byId.get(a.protocol_id)?.title : undefined) ?? a.label,
      cost: a.expected_cost,
      duration_hr: a.expected_duration_hr,
      reason:
        steps.length >= remainingCycles
          ? `Requires additional cycle beyond limit (${remainingCycles}).`
          : `Exceeds remaining budget (cost=${remainingCost.toFixed(2)}, time=${remainingTimeHr.toFixed(1)}h).`,
    }));

  const prioritizedNext = remainingArms
    .map((a) => a.protocol_id)
    .filter((pid): pid is string => Boolean(pid));

  return {
    plan_id: `plan_${goalMode}_e${evidenceHistory.length}_c${remainingCycles}`,
    goal_mode: goalMode,
    question_summary: scientificQuestion,
    capable: goalMode !== "unsupported_capability",
    untestable_reason: untestableReason,
    missing_capabilities: missingCapabilities,
    arms,
    dependencies,
    matched_conditions: [
      "E_applied_V_vs_RHE = 1.55 V",
      "conditioning_time_s matched across B_pre/A_pre and B_post/A_post (3600 s)",
      "transfer_duration_s matched across B_post and A_post (3600 s)",
      "electrolyte_volume_L = 0.05 L",
    ],
    sample_cell_history_requirements: [
      "Distinct fresh electrode per run (pre- and post-transfer contrasts are distinct-sample comparisons, not single-electrode tracking).",
      "Acid-cleaned isolated transfer cell required for both B_post and sham-transfer A_post.",
      "Working-cell reuse requires explicit carryover/residual Fe audit.",
    ],
    primary_endpoint: primaryEndpoint,
    primary_units: primaryUnits,
    effect_margin: effectMargin,
    equivalence_margin: effectMargin,
    precision_assumptions:
      "Expected 1-sigma precision 0.6 nmol s^-1 cm^-2 per O2 arm (~0.85 SD for independent B-A difference, 95% half-width ~1.66 < 2.5 margin). Unknown covariance defaults to conservative Cauchy-Schwarz bound.",
    covariance_assumption: covarianceAssumption,
    decision_rule:
      "Compute B_post - A_post and B_pre - A_pre with explicit Var(B-A)=Var(B)+Var(A)-2*Cov(A,B), LOD censoring, and carryover/blank control gates. Positive persistence requires 95% CI lower bound >= margin; bounded null requires full CI within +/-margin.",
    budget_limit: {
      max_cycles: maxCycles,
      cost_budget: costBudgetTotal,
      time_budget_hr: timeBudgetTotal,
    },
    feasible_complete_under_budget: feasibleComplete,
    partial_attainable_plan: {
      steps,
      total_cost: usedCost,
      total_time_hr: usedTime,
      cycles_used: steps.length,
      unresolved_subquestions: unresolvedSubquestions,
    },
    minimum_additional_actions_for_complete_contrast: missingActions,
    smallest_complete_contrast_budget: {
      total_cycles: totalCompleteCycles,
      total_cost: totalCompleteCost,
      total_time_hr: totalCompleteTime,
      protocol_sequence: smallestSequence,
    },
    prioritized_next_protocol_ids: prioritizedNext,
  };
}

export function rankCandidateExperiments(input: {
  testbed: TestbedSpec;
  activeHypotheses: HypothesisRecord[];
  predictionMatrix: Record<string, Record<string, PredictionOutcome>>;
  remainingCost: number;
  remainingTimeHr: number;
  remainingCycles?: number;
  executedProtocolCounts: Record<string, number>;
  evidenceHistory: EvidenceRecord[];
  scientificQuestion?: string;
  plan?: ExperimentPlan;
  costWeight?: number;
  timeWeight?: number;
}): [ExperimentScore[], EquivalenceGroup[]] {
  const {
    testbed,
    activeHypotheses,
    predictionMatrix,
    remainingCost,
    remainingTimeHr,
    remainingCycles = 6,
    executedProtocolCounts,
    evidenceHistory,
    scientificQuestion = "",
    plan: providedPlan,
    costWeight = 0.65,
    timeWeight = 0.35,
  } = input;

  const plan =
    providedPlan ??
    (scientificQuestion.trim()
      ? buildExperimentPlan({
          scientificQuestion,
          testbed,
          evidenceHistory,
          executedProtocolCounts,
          remainingCost,
          remainingTimeHr,
          remainingCycles,
        })
      : null);

  if (plan && !plan.capable) {
    return [
      testbed.baseline_protocols.map((proto) => ({
        protocol_id: proto.protocol_id,
        title: proto.title,
        feasible: false,
        infeasibility_reason: plan.untestable_reason,
        forced_control_priority: false,
        equivalence_groups_separated: 0,
        pairwise_splits: 0,
        total_pairs: 0,
        precision_to_delta_ratio: roundTo(proto.expected_precision / Math.max(proto.decision_delta, 1e-9), 3),
        precision_adequate: proto.expected_precision / Math.max(proto.decision_delta, 1e-9) <= 0.5,
        expected_cost: proto.expected_cost,
        expected_duration_hr: proto.expected_duration_hr,
        composite_score: 0.0,
        predicted_by_hypothesis: {},
        justification: `Capability gap: ${plan.untestable_reason}`,
      })),
      [],
    ];
  }

  const protocols = testbed.baseline_protocols;
  const protoById = new Map(protocols.map((p) => [p.protocol_id, p]));
  const feasiblePids = protocols
    .filter((p) => p.expected_cost <= remainingCost && p.expected_duration_hr <= remainingTimeHr)
    .map((p) => p.protocol_id);
  const eqGroups = groupEquivalenceClasses(activeHypotheses, predictionMatrix, feasiblePids);

  const [needControl, controlReason] = isControlFollowupNeeded(evidenceHistory);
  const proxyNeedsFollowup = hasUnverifiedProxyGain(evidenceHistory);
  const maxCost = Math.max(...protocols.map((p) => p.expected_cost), 1.0);
  const maxTime = Math.max(...protocols.map((p) => p.expected_duration_hr), 1.0);
  const totalHypPairs = (activeHypotheses.length * (activeHypotheses.length - 1)) / 2;

  const priorityOrder = new Map<string, number>();
  if (plan) {
    plan.prioritized_next_protocol_ids.forEach((pid, idx) => {
      if (!priorityOrder.has(pid)) priorityOrder.set(pid, idx);
    });
  }

  const bestCheapSplits = new Map<number, number>();
  for (const p of protocols) {
    if (!feasiblePids.includes(p.protocol_id) || (executedProtocolCounts[p.protocol_id] ?? 0) >= 1) {
      continue;
    }
    let es = 0;
    for (const [g1, g2] of pairs(eqGroups)) {
      const o1 = g1.prediction_signature[p.protocol_id] ?? "unknown";
      const o2 = g2.prediction_signature[p.protocol_id] ?? "unknown";
      if (DECISIVE_OUTCOMES.has(o1) && DECISIVE_OUTCOMES.has(o2) && o1 !== o2) {
        es += 1;
      }
    }
    bestCheapSplits.set(p.level, Math.max(bestCheapSplits.get(p.level) ?? 0, es));
  }

  const eqPairs = pairs(eqGroups);
  const hypPairs = pairs(activeHypotheses);
  const scores: ExperimentScore[] = [];

  for (const proto of protocols) {
    const predMap: Record<string, PredictionOutcome> = {};
    for (const h of activeHypotheses) {
      predMap[h.hypothesis_id] = predictionMatrix[h.hypothesis_id]?.[proto.protocol_id] ?? "unknown";
    }
    const precRatio = proto.expected_precision / Math.max(proto.decision_delta, 1e-9);
    const precisionOk = precRatio <= 0.5;

    const compId = proto.requires_comparison_protocol_id;
    const compProto = compId && (executedProtocolCounts[compId] ?? 0) === 0 ? protoById.get(compId) : undefined;
    const effCost = roundTo(proto.expected_cost + (compProto?.expected_cost ?? 0), 3);
    const effDuration = roundTo(proto.expected_duration_hr + (compProto?.expected_duration_hr ?? 0), 3);

    if (proto.expected_cost > remainingCost) {
      scores.push({
        protocol_id: proto.protocol_id,
        title: proto.title,
        feasible: false,
        infeasibility_reason: `Exceeds remaining cost budget (${proto.expected_cost.toFixed(2)} > ${remainingCost.toFixed(2)}).`,
        forced_control_priority: false,
        equivalence_groups_separated: 0,
        pairwise_splits: 0,
        total_pairs: 0,
        precision_to_delta_ratio: roundTo(precRatio, 3),
        precision_adequate: precisionOk,
        expected_cost: proto.expected_cost,
        expected_duration_hr: proto.expected_duration_hr,
        effective_cost_with_prerequisites: effCost,
        effective_duration_with_prerequisites_hr: effDuration,
        composite_score: 0.0,
        predicted_by_hypothesis: predMap,
        justification: "Infeasible due to cost constraint.",
      });
      continue;
    }

    if (proto.expected_duration_hr > remainingTimeHr) {
      scores.push({
        protocol_id: proto.protocol_id,
        title: proto.title,
        feasible: false,
        infeasibility_reason: `Exceeds remaining time budget (${proto.expected_duration_hr.toFixed(2)}h > ${remainingTimeHr.toFixed(2)}h).`,
        forced_control_priority: false,
        equivalence_groups_separated: 0,
        pairwise_splits: 0,
        total_pairs: 0,
        precision_to_delta_ratio: roundTo(precRatio, 3),
        precision_adequate: precisionOk,
        expected_cost: proto.expected_cost,
        expected_duration_hr: proto.expected_duration_hr,
        effective_cost_with_prerequisites: effCost,
        effective_duration_with_prerequisites_hr: effDuration,
        composite_score: 0.0,
        predicted_by_hypothesis: predMap,
        justification: "Infeasible due to time constraint.",
      });
      continue;
    }

    let eqSplits = 0;
    for (const [g1, g2] of eqPairs) {
      const o1 = g1.prediction_signature[proto.protocol_id] ?? "unknown";
      const o2 = g2.prediction_signature[proto.protocol_id] ?? "unknown";
      if (DECISIVE_OUTCOMES.has(o1) && DECISIVE_OUTCOMES.has(o2) && o1 !== o2) {
        eqSplits += 1;
      }
    }

    let pairSplits = 0;
    for (const [h1, h2] of hypPairs) {
      const o1 = predMap[h1.hypothesis_id];
      const o2 = predMap[h2.hypothesis_id];
      if (DECISIVE_OUTCOMES.has(o1) && DECISIVE_OUTCOMES.has(o2) && o1 !== o2) {
        pairSplits += 1;
      }
    }

    const normEffort = Math.max(
      costWeight * (effCost / maxCost) + timeWeight * (effDuration / maxTime),
      0.05
    );

    const priorRuns = executedProtocolCounts[proto.protocol_id] ?? 0;
    const repeatPenalty = priorRuns >= 1 && !(needControl && proto.is_control) ? 0.2 : 1.0;
    const precisionPenalty = precisionOk ? 1.0 : 0.5;

    let tierFactor = 1.0;
    let tierNote = "";
    if (
      proto.level >= 3 &&
      !priorityOrder.has(proto.protocol_id) &&
      Array.from(bestCheapSplits.entries()).some(
        ([lv, sp]) => lv < proto.level && sp >= eqSplits && sp > 0
      )
    ) {
      tierFactor = 0.45;
      tierNote = "Deferred: cheaper lower-tier test separates equivalent groups first.";
    }

    let proxyBoost = 1.0;
    if (
      proxyNeedsFollowup &&
      !proto.is_proxy_only &&
      !proto.is_control &&
      (proto.level === 2 || proto.level === 3)
    ) {
      proxyBoost = 1.6;
      tierNote = `${tierNote} Boosted: verifies prior proxy-only signal.`.trim();
    } else if (proto.is_proxy_only) {
      proxyBoost = proxyNeedsFollowup ? 0.2 : plan ? 0.35 : 0.7;
    }

    let goalWeight = 1.0;
    if (plan) {
      const idx = priorityOrder.get(proto.protocol_id);
      if (idx !== undefined && priorRuns === 0) {
        goalWeight = 2.8 - Math.min(idx, 5) * 0.25;
        tierNote = `${tierNote} Aligned with goal contrast (${plan.goal_mode}).`.trim();
      } else if (proto.observable_name === plan.primary_endpoint && priorRuns === 0) {
        goalWeight = 1.5;
      }
    }

    const lastEv = evidenceHistory[evidenceHistory.length - 1];
    const forcedPriority = Boolean(
      needControl &&
        proto.is_reference_or_blank &&
        (priorRuns === 0 ||
          (lastEv &&
            proto.observable_name === lastEv.observable_name &&
            proto.intervention_params.cell_role === lastEv.cell_id &&
            priorRuns < 2))
    );

    const neededAsPairedControl =
      protocols.some(
        (other) =>
          other.requires_comparison_protocol_id === proto.protocol_id &&
          (executedProtocolCounts[other.protocol_id] ?? 0) >= 1
      ) ||
      Boolean(
        plan?.arms.some(
          (arm) =>
            arm.completed &&
            arm.prerequisite_protocol_ids.includes(proto.protocol_id)
        )
      );

    let composite = 0.0;
    if (forcedPriority) {
      composite = 100.0 + eqSplits / normEffort;
    } else if (priorRuns >= 2) {
      composite = 0.01 * (eqSplits / normEffort);
    } else if (eqSplits > 0) {
      composite =
        ((eqSplits + 0.1 * pairSplits) / normEffort) *
        repeatPenalty *
        precisionPenalty *
        tierFactor *
        proxyBoost *
        goalWeight;
    } else if (neededAsPairedControl && priorRuns === 0) {
      // Matched sham-transfer / baseline control immediately follows its executed treatment arm
      composite = (3.0 / Math.max(normEffort, 0.3)) * precisionPenalty * goalWeight;
    } else if (plan && priorityOrder.has(proto.protocol_id) && priorRuns === 0) {
      composite = (0.45 / Math.max(normEffort, 0.3)) * precisionPenalty * (goalWeight * 0.5);
    } else if (proto.level === 0 && priorRuns === 0) {
      composite = 0.85 / normEffort;
    } else if (proto.is_control && priorRuns === 0) {
      composite = (0.35 / normEffort) * precisionPenalty;
    }

    const reasons: string[] = [];
    if (forcedPriority) {
      reasons.push(`FORCED CONTROL PRIORITY: ${controlReason}`);
    }
    reasons.push(
      `Tier L${proto.level}: separates ${eqSplits} equiv.-group pair(s) (${pairSplits}/${totalHypPairs} hyp. pairs).`
    );
    if (compProto) {
      reasons.push(`Requires comparison arm ${compProto.protocol_id} (combined cost=${effCost}, time=${effDuration}h).`);
    }
    if (proto.is_proxy_only) {
      reasons.push("Proxy-only observable (deprioritized vs direct contrast arms).");
    }
    if (tierNote) reasons.push(tierNote);
    if (!precisionOk) {
      reasons.push(`Precision/delta=${precRatio.toFixed(2)} (>0.50); penalized.`);
    }
    if (priorRuns > 0) {
      reasons.push(`Already executed ${priorRuns}x.`);
    }
    reasons.push(`Cost=${proto.expected_cost.toFixed(2)}, time=${proto.expected_duration_hr.toFixed(1)}h.`);

    scores.push({
      protocol_id: proto.protocol_id,
      title: proto.title,
      feasible: true,
      infeasibility_reason: "",
      forced_control_priority: forcedPriority,
      equivalence_groups_separated: eqSplits,
      pairwise_splits: pairSplits,
      total_pairs: totalHypPairs,
      precision_to_delta_ratio: roundTo(precRatio, 3),
      precision_adequate: precisionOk,
      expected_cost: proto.expected_cost,
      expected_duration_hr: proto.expected_duration_hr,
      effective_cost_with_prerequisites: effCost,
      effective_duration_with_prerequisites_hr: effDuration,
      goal_alignment_weight: roundTo(goalWeight, 3),
      composite_score: roundTo(composite, 4),
      predicted_by_hypothesis: predMap,
      justification: reasons.join(" "),
    });
  }

  scores.sort((a, b) => {
    if (a.feasible !== b.feasible) return a.feasible ? -1 : 1;
    if (a.composite_score !== b.composite_score) return b.composite_score - a.composite_score;
    return a.expected_cost - b.expected_cost;
  });

  return [scores, eqGroups];
}

export function buildBlindExperimentRequest(input: {
  campaignId: string;
  cycleNumber: number;
  protocol: CandidateProtocol;
  runOrder: number;
  rankingJustification: string;
  approvalStatus?: ApprovalStatus;
  modifiesRequestId?: string | null;
  predictionVersion?: number;
  overrideParams?: Record<string, unknown> | null;
}): ExperimentRequest {
  const {
    campaignId,
    cycleNumber,
    protocol,
    runOrder,
    rankingJustification,
    approvalStatus = "pending",
    modifiesRequestId = null,
    predictionVersion = 1,
    overrideParams = null,
  } = input;

  const params: Record<string, unknown> = { ...protocol.intervention_params };
  if (overrideParams) {
    Object.assign(params, overrideParams);
  }
  const cellRole = String(params.cell_role ?? "working_cell");
  const roPad = String(runOrder).padStart(2, "0");

  return {
    request_id: newId("req"),
    campaign_id: campaignId,
    cycle_number: cycleNumber,
    protocol_id: protocol.protocol_id,
    title: protocol.title,
    sample_id: `${campaignId}_s${roPad}`,
    batch_id: `batch_${Math.floor((runOrder - 1) / 4) + 1}`,
    cell_id: cellRole,
    run_order: runOrder,
    intervention_params: params,
    controls_required: [...protocol.controls_required],
    observable_name: protocol.observable_name,
    observable_unit: protocol.observable_unit,
    target_precision: protocol.expected_precision,
    decision_delta: protocol.decision_delta,
    expected_cost: protocol.expected_cost,
    expected_duration_hr: protocol.expected_duration_hr,
    is_control: protocol.is_control,
    is_reference_or_blank: protocol.is_reference_or_blank,
    is_proxy_only: protocol.is_proxy_only,
    non_negative_observable: protocol.non_negative_observable,
    stop_conditions: [...protocol.stop_conditions],
    approval_status: approvalStatus,
    approval_note: "",
    ranking_justification: rankingJustification,
    modifies_request_id: modifiesRequestId,
    prediction_version: predictionVersion,
    created_at_utc: utcNowIso(),
  };
}

export function toBlindCommand(req: ExperimentRequest): BlindExecutionCommand {
  return {
    __brand: "BlindExecutionCommand",
    request_id: req.request_id,
    campaign_id: req.campaign_id,
    protocol_id: req.protocol_id,
    sample_id: req.sample_id,
    batch_id: req.batch_id,
    cell_id: req.cell_id,
    run_order: req.run_order,
    intervention_params: { ...req.intervention_params },
    controls_required: [...req.controls_required],
    observable_name: req.observable_name,
    observable_unit: req.observable_unit,
    target_precision: req.target_precision,
    decision_delta: req.decision_delta,
    is_control: req.is_control,
    is_reference_or_blank: req.is_reference_or_blank,
    is_proxy_only: req.is_proxy_only,
    non_negative_observable: req.non_negative_observable,
    stop_conditions: [...req.stop_conditions],
  };
}
