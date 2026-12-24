import crypto from "node:crypto";

export function utcNowIso(): string {
  return new Date().toISOString();
}

export function newId(prefix: string): string {
  return `${prefix}_${crypto.randomUUID().replace(/-/g, "").slice(0, 10)}`;
}

// ---------------------------------------------------------------------------
// Controlled vocabularies (strictly material-agnostic)
// ---------------------------------------------------------------------------

export type ProviderType = "simulator" | "historical_replay" | "manual_upload" | "external_api";
export type OriginType = "synthetic" | "historical_replay" | "manual_upload" | "literature" | "external_api";
export type HypothesisStatus = "active" | "weakened" | "falsified" | "surviving" | "unresolved";
export type HypothesisKind = "physical_mechanism" | "artefact" | "confounder" | "unexpected_alternative";
export type PredictionOutcome = "higher" | "lower" | "unchanged" | "mixed_or_drift" | "unobservable" | "unknown";
export type IntegrationVerdict = "supported" | "contradicted" | "inconclusive" | "incompatible";
export type ApprovalStatus = "pending" | "approved" | "modified" | "rejected" | "executed" | "aborted";
export type RelativeSupportLabel =
  | "strongest_surviving"
  | "supported"
  | "plausible_untested"
  | "mixed"
  | "weakened"
  | "falsified"
  | "unresolved";
export type CampaignStatus = "active" | "resolved" | "unresolved_stopped" | "budget_exhausted" | "error";
export type ForecastOutcome = "match" | "miss" | "unresolved";
export type EndpointRole =
  | "primary_o2_rate"
  | "faradaic_efficiency"
  | "current_proxy"
  | "surface_area_ratio"
  | "surface_composition"
  | "electrolyte_concentration"
  | "routine_control"
  | "thermodynamic_feasibility"
  | "other";
export type ControlStatus = "verified" | "failed" | "unknown" | "not_applicable";
export type ClaimExclusivity = "exclusive" | "nonexclusive" | "conditional";

export interface TrustedImplicationRule {
  rule_id: string;
  rule_kind: "charge_balance_unit_fe";
  source: "reviewed_domain_definition" | "operator_approved_implication";
  operator_approved: boolean;
  applies_to_exclusivity: "exclusive";
  target_observable: string;
  target_unit: string;
  expected_reference: number;
  tolerance: number;
  required_assumptions: string[];
  required_quality_checks: string[];
  min_independent_replicates: number;
  rejection_scope: string;
}

export interface EvidenceDependencyRef {
  dependency_key: string;
  evidence_id: string;
  request_id: string;
  sample_id: string;
  batch_id: string;
  cell_id: string;
  observable_name: string;
}

// ---------------------------------------------------------------------------
// Core persisted scientific records (domain layer)
// ---------------------------------------------------------------------------

export interface PhysicalParameterRangeSpec {
  min: number;
  max: number;
  distribution: "uniform" | "log_uniform";
  unit: string;
  description: string;
  consistency_note?: string;
}

export interface PhysicalEnvironmentParameters {
  k_up_L_mol_s: number;
  k_dis_s: number;
  k_seg_s: number;
  gain_surf_dec: number;
  gain_prep_dec: number;
  parasite_j_mA_cm2_per_prep: number;
  carryover_fraction: number;
  initial_working_cell_fe_uM: number;
  k_etch_L_mol_s: number;
  ecsa_max: number;
  drift_o2_per_run: number;
  noise_scale: number;
}

export interface RevealedEnvironment {
  seed: number;
  parameters: PhysicalEnvironmentParameters;
  assumed_ranges: Record<keyof PhysicalEnvironmentParameters, PhysicalParameterRangeSpec>;
  sampling_notes: string;
}

export interface CampaignConfig {
  campaign_id: string;
  scientific_question: string;
  testbed_id: string;
  provider_type: ProviderType;
  scenario_id: string | null; // Benchmark-only identifier; null for continuously sampled discovery campaigns
  model_id: string;
  total_cost_budget: number;
  total_time_budget_hr: number;
  remaining_cost_budget: number;
  remaining_time_budget_hr: number;
  max_cycles: number;
  max_llm_calls_per_cycle: number;
  decision_delta_default: number;
  status: CampaignStatus;
  resolution_summary: string;
  created_at_utc: string;
  updated_at_utc: string;
}

export function createCampaignConfig(
  input: Omit<
    CampaignConfig,
    | "campaign_id"
    | "max_cycles"
    | "max_llm_calls_per_cycle"
    | "decision_delta_default"
    | "status"
    | "resolution_summary"
    | "created_at_utc"
    | "updated_at_utc"
  > &
    Partial<
      Pick<
        CampaignConfig,
        | "campaign_id"
        | "max_cycles"
        | "max_llm_calls_per_cycle"
        | "decision_delta_default"
        | "status"
        | "resolution_summary"
        | "created_at_utc"
        | "updated_at_utc"
      >
    >
): CampaignConfig {
  const now = utcNowIso();
  return {
    campaign_id: input.campaign_id ?? newId("cmp"),
    scientific_question: input.scientific_question,
    testbed_id: input.testbed_id,
    provider_type: input.provider_type,
    scenario_id: input.scenario_id ?? null,
    model_id: input.model_id,
    total_cost_budget: input.total_cost_budget,
    total_time_budget_hr: input.total_time_budget_hr,
    remaining_cost_budget: input.remaining_cost_budget,
    remaining_time_budget_hr: input.remaining_time_budget_hr,
    max_cycles: input.max_cycles ?? 8,
    max_llm_calls_per_cycle: input.max_llm_calls_per_cycle ?? 4,
    decision_delta_default: input.decision_delta_default ?? 1.0,
    status: input.status ?? "active",
    resolution_summary: input.resolution_summary ?? "",
    created_at_utc: input.created_at_utc ?? now,
    updated_at_utc: input.updated_at_utc ?? now,
  };
}

export interface CandidateProtocol {
  protocol_id: string;
  title: string;
  description: string;
  level: number;
  intervention_params: Record<string, unknown>;
  controls_required: string[];
  observable_name: string;
  observable_unit: string;
  expected_precision: number;
  decision_delta: number;
  expected_cost: number;
  expected_duration_hr: number;
  is_control: boolean;
  is_reference_or_blank: boolean;
  is_proxy_only: boolean;
  non_negative_observable: boolean;
  stop_conditions: string[];
  requires_comparison_protocol_id: string | null;
}

export interface TestbedSpec {
  testbed_id: string;
  name: string;
  domain_summary: string;
  observable_definitions: Record<string, string>;
  default_reference_observable: string;
  reference_values: Record<string, number>;
  default_decision_delta: number;
  baseline_protocols: CandidateProtocol[];
  limitations_checklist: string[];
  available_controls: string[];
  parameter_bounds: Record<string, [number, number]>;
}

export interface HypothesisRecord {
  hypothesis_id: string;
  campaign_id: string;
  version: number;
  cycle_created: number;
  cycle_updated: number;
  statement: string;
  kind: HypothesisKind;
  assumptions: string[];
  falsifiers: string[];
  coexists_with: string[];
  status: HypothesisStatus;
  relative_support_label: RelativeSupportLabel;
  support_count: number;
  contradiction_count: number;
  inconclusive_count: number;
  rationale: string;
  parent_hypothesis_id: string | null;
  origin: "llm_generated" | "critic_generated" | "revised" | "manual";
  exclusivity?: ClaimExclusivity;
  trusted_implication_rule?: TrustedImplicationRule | null;
  reason_codes?: string[];
  llm_conjecture_note?: string;
  model_id: string;
  prompt_hash: string;
  timestamp_utc: string;
}

export function createHypothesisRecord(
  input: Omit<
    HypothesisRecord,
    | "assumptions"
    | "falsifiers"
    | "coexists_with"
    | "status"
    | "relative_support_label"
    | "support_count"
    | "contradiction_count"
    | "inconclusive_count"
    | "rationale"
    | "parent_hypothesis_id"
    | "origin"
    | "model_id"
    | "prompt_hash"
    | "timestamp_utc"
  > &
    Partial<HypothesisRecord>
): HypothesisRecord {
  return {
    hypothesis_id: input.hypothesis_id,
    campaign_id: input.campaign_id,
    version: input.version,
    cycle_created: input.cycle_created,
    cycle_updated: input.cycle_updated,
    statement: input.statement,
    kind: input.kind,
    assumptions: input.assumptions ?? [],
    falsifiers: input.falsifiers ?? [],
    coexists_with: input.coexists_with ?? [],
    status: input.status ?? "active",
    relative_support_label: input.relative_support_label ?? "plausible_untested",
    support_count: input.support_count ?? 0,
    contradiction_count: input.contradiction_count ?? 0,
    inconclusive_count: input.inconclusive_count ?? 0,
    rationale: input.rationale ?? "",
    parent_hypothesis_id: input.parent_hypothesis_id ?? null,
    origin: input.origin ?? "llm_generated",
    exclusivity: input.exclusivity ?? "conditional",
    trusted_implication_rule: input.trusted_implication_rule ?? null,
    reason_codes: input.reason_codes ?? [],
    llm_conjecture_note: input.llm_conjecture_note ?? "",
    model_id: input.model_id ?? "",
    prompt_hash: input.prompt_hash ?? "",
    timestamp_utc: input.timestamp_utc ?? utcNowIso(),
  };
}

export interface ExperimentRequest {
  request_id: string;
  campaign_id: string;
  cycle_number: number;
  protocol_id: string;
  title: string;
  sample_id: string;
  batch_id: string;
  cell_id: string;
  run_order: number;
  intervention_params: Record<string, unknown>;
  controls_required: string[];
  observable_name: string;
  observable_unit: string;
  target_precision: number;
  decision_delta: number;
  expected_cost: number;
  expected_duration_hr: number;
  is_control: boolean;
  is_reference_or_blank: boolean;
  is_proxy_only: boolean;
  non_negative_observable: boolean;
  stop_conditions: string[];
  approval_status: ApprovalStatus;
  approval_note: string;
  ranking_justification: string;
  modifies_request_id: string | null;
  prediction_version: number;
  created_at_utc: string;
}

export interface FrozenPrediction {
  prediction_id: string;
  campaign_id: string;
  cycle_number: number;
  request_id: string;
  prediction_version: number;
  protocol_id: string;
  hypothesis_id: string;
  hypothesis_version: number;
  observable_name: string;
  observable_unit: string;
  expected_outcome: PredictionOutcome;
  baseline_reference_value: number | null;
  decision_delta: number;
  reasoning: string;
  frozen_before_execution: boolean;
  exclusivity?: ClaimExclusivity;
  trusted_implication_rule?: TrustedImplicationRule | null;
  assumptions?: string[];
  required_controls?: string[];
  scope?: string;
  endpoint_role?: EndpointRole;
  material_state?: Record<string, unknown>;
  model_id: string;
  prompt_hash: string;
  created_at_utc: string;
}

export function createFrozenPrediction(
  input: Omit<
    FrozenPrediction,
    | "prediction_id"
    | "prediction_version"
    | "observable_unit"
    | "baseline_reference_value"
    | "frozen_before_execution"
    | "model_id"
    | "prompt_hash"
    | "created_at_utc"
  > &
    Partial<FrozenPrediction>
): FrozenPrediction {
  return {
    prediction_id: input.prediction_id ?? newId("prd"),
    campaign_id: input.campaign_id,
    cycle_number: input.cycle_number,
    request_id: input.request_id,
    prediction_version: input.prediction_version ?? 1,
    protocol_id: input.protocol_id,
    hypothesis_id: input.hypothesis_id,
    hypothesis_version: input.hypothesis_version,
    observable_name: input.observable_name,
    observable_unit: input.observable_unit ?? "",
    expected_outcome: input.expected_outcome,
    baseline_reference_value: input.baseline_reference_value ?? null,
    decision_delta: input.decision_delta,
    reasoning: input.reasoning,
    frozen_before_execution: input.frozen_before_execution ?? true,
    exclusivity: input.exclusivity ?? "conditional",
    trusted_implication_rule: input.trusted_implication_rule ?? null,
    assumptions: input.assumptions ?? [],
    required_controls: input.required_controls ?? [],
    scope: input.scope ?? "conditional_forecast",
    endpoint_role: input.endpoint_role,
    material_state: input.material_state,
    model_id: input.model_id ?? "",
    prompt_hash: input.prompt_hash ?? "",
    created_at_utc: input.created_at_utc ?? utcNowIso(),
  };
}

export interface EvidenceRecord {
  evidence_id: string;
  campaign_id: string;
  request_id: string;
  provider_type: ProviderType;
  origin_type: OriginType;
  source_locator: string;
  sample_id: string;
  batch_id: string;
  cell_id: string;
  run_order: number;
  precursor_recipe: Record<string, unknown>;
  measured_state: Record<string, unknown>;
  operating_conditions: Record<string, unknown>;
  observable_name: string;
  observable_value: number | null;
  observable_unit: string;
  non_negative_observable: boolean;
  is_proxy_only: boolean;
  is_control: boolean;
  is_reference_or_blank?: boolean;
  controls_required?: string[];
  verified_checks?: string[];
  verified_assumptions?: string[];
  dependency_key?: string;
  baseline_value: number | null;
  uncertainty: number | null;
  detection_limit: number | null;
  below_lod: boolean;
  control_passed: boolean | null;
  actual_cost: number;
  actual_duration_hr: number;
  quality_flags: string[];
  limitations: string[];
  assumptions_note: string;
  raw_metadata: Record<string, unknown>;
  timestamp_utc: string;
}

export function createEvidenceRecord(
  input: Omit<
    EvidenceRecord,
    | "evidence_id"
    | "precursor_recipe"
    | "measured_state"
    | "operating_conditions"
    | "observable_value"
    | "non_negative_observable"
    | "is_proxy_only"
    | "is_control"
    | "baseline_value"
    | "uncertainty"
    | "detection_limit"
    | "below_lod"
    | "control_passed"
    | "actual_cost"
    | "actual_duration_hr"
    | "quality_flags"
    | "limitations"
    | "assumptions_note"
    | "raw_metadata"
    | "timestamp_utc"
  > &
    Partial<EvidenceRecord>
): EvidenceRecord {
  const defaultDepKey = `${input.source_locator}::${input.sample_id}::${input.cell_id}::${input.observable_name}::${input.run_order}`;
  return {
    evidence_id: input.evidence_id ?? newId("ev"),
    campaign_id: input.campaign_id,
    request_id: input.request_id,
    provider_type: input.provider_type,
    origin_type: input.origin_type,
    source_locator: input.source_locator,
    sample_id: input.sample_id,
    batch_id: input.batch_id,
    cell_id: input.cell_id,
    run_order: input.run_order,
    precursor_recipe: input.precursor_recipe ?? {},
    measured_state: input.measured_state ?? {},
    operating_conditions: input.operating_conditions ?? {},
    observable_name: input.observable_name,
    observable_value: input.observable_value ?? null,
    observable_unit: input.observable_unit,
    non_negative_observable: input.non_negative_observable ?? true,
    is_proxy_only: input.is_proxy_only ?? false,
    is_control: input.is_control ?? false,
    is_reference_or_blank: input.is_reference_or_blank ?? false,
    controls_required: input.controls_required ?? [],
    verified_checks: input.verified_checks ?? [],
    verified_assumptions: input.verified_assumptions ?? [],
    dependency_key: input.dependency_key ?? defaultDepKey,
    baseline_value: input.baseline_value ?? null,
    uncertainty: input.uncertainty ?? null,
    detection_limit: input.detection_limit ?? null,
    below_lod: input.below_lod ?? false,
    control_passed: input.control_passed ?? null,
    actual_cost: input.actual_cost ?? 0.0,
    actual_duration_hr: input.actual_duration_hr ?? 0.0,
    quality_flags: input.quality_flags ?? [],
    limitations: input.limitations ?? [],
    assumptions_note: input.assumptions_note ?? "",
    raw_metadata: input.raw_metadata ?? {},
    timestamp_utc: input.timestamp_utc ?? utcNowIso(),
  };
}

export interface ForecastResult {
  forecast_result: ForecastOutcome;
  identity: {
    campaign_id: string;
    hypothesis_id: string;
    hypothesis_version: number;
    prediction_id: string;
    evidence_id: string;
    request_id: string;
    protocol_id: string;
    sample_id: string;
    batch_id: string;
    cell_id: string;
    run_order: number;
  };
  material_state: Record<string, unknown>;
  scope: string;
  endpoint_role: EndpointRole;
  comparison: {
    predicted_outcome: PredictionOutcome;
    observed_outcome: PredictionOutcome;
    baseline_value: number | null;
    observed_value: number | null;
    observed_delta: number | null;
    combined_uncertainty: number | null;
    decision_delta: number;
    censoring_applied: boolean;
  };
  units: string;
  assumptions: string[];
  required_controls: string[];
  control_status: ControlStatus;
  evidence_dependencies: EvidenceDependencyRef;
  reason_codes: string[];
}

export interface IntegrationResult {
  integration_id: string;
  campaign_id: string;
  cycle_number: number;
  evidence_id: string;
  request_id: string;
  prediction_id: string;
  hypothesis_id: string;
  hypothesis_version: number;
  predicted_outcome: PredictionOutcome;
  observed_outcome: PredictionOutcome;
  observed_delta: number | null;
  combined_uncertainty: number | null;
  decision_delta: number;
  verdict: IntegrationVerdict;
  explanation: string;
  timestamp_utc: string;
  forecast_result?: ForecastOutcome;
  identity?: ForecastResult["identity"];
  material_state?: Record<string, unknown>;
  scope?: string;
  endpoint_role?: EndpointRole;
  comparison?: ForecastResult["comparison"];
  units?: string;
  assumptions?: string[];
  required_controls?: string[];
  control_status?: ControlStatus;
  evidence_dependencies?: EvidenceDependencyRef;
  reason_codes?: string[];
  contributes_relative_support?: boolean;
  exclusivity?: ClaimExclusivity;
  trusted_implication_rule?: TrustedImplicationRule | null;
  verified_checks?: string[];
  verified_assumptions?: string[];
}

export interface AdmissibleClaimUpdate {
  hypothesis_id: string;
  hypothesis_version: number;
  identity: {
    campaign_id: string;
    hypothesis_id: string;
    hypothesis_version: number;
  };
  material_state: Array<Record<string, unknown>>;
  scope: string;
  endpoint_roles: EndpointRole[];
  comparison: {
    matches: number;
    misses: number;
    unresolved: number;
    distinct_independent_checks: number;
    deduplicated_observations: number;
  };
  units: string[];
  assumptions: string[];
  required_controls: string[];
  control_status: ControlStatus;
  evidence_dependencies: EvidenceDependencyRef[];
  reason_codes: string[];
  status: HypothesisStatus;
  relative_support_label: RelativeSupportLabel;
  support_count: number;
  contradiction_count: number;
  inconclusive_count: number;
  deterministic_summary: string;
}

export interface ScientificQuestionDiscrepancy {
  evidence_id: string;
  protocol_id: string;
  observable_name: string;
  observed_value: number | null;
  uncertainty: number | null;
  baseline_value: number | null;
  units: string;
  control_status: ControlStatus;
  reason_codes: string[];
  summary: string;
}

export interface ScientificQuestionState {
  campaign_id: string;
  question: string;
  status: CampaignStatus;
  resolved: boolean;
  post_transfer_o2_resolved: boolean;
  active_claim_ids: string[];
  rejected_claim_ids: string[];
  unresolved_claim_ids: string[];
  discrepancies_flagged: ScientificQuestionDiscrepancy[];
  observed_quantities: Array<{
    evidence_id: string;
    protocol_id: string;
    observable_name: string;
    observable_value: number | null;
    uncertainty: number | null;
    baseline_value: number | null;
    units: string;
    control_status: ControlStatus;
    endpoint_role: EndpointRole;
    scope: string;
  }>;
  reason_codes: string[];
  bounded_conclusion: string;
  post_transfer_contrast?: ContrastEvaluationResult | null;
  experiment_plan?: ExperimentPlan | null;
}

export interface InterpretationEvent {
  event_id: string;
  campaign_id: string;
  cycle_number: number;
  triggering_evidence_id: string | null;
  summary: string;
  hypothesis_changes: Array<Record<string, unknown>>;
  new_hypotheses_added: string[];
  unresolved_uncertainties: string[];
  abstention_recommended: boolean;
  abstention_reason: string;
  caveat: string;
  timestamp_utc: string;
}

export interface EquivalenceGroup {
  group_id: string;
  hypothesis_ids: string[];
  prediction_signature: Record<string, PredictionOutcome>;
  distinct_mechanisms_note: string;
}

export interface ExperimentScore {
  protocol_id: string;
  title: string;
  feasible: boolean;
  infeasibility_reason: string;
  forced_control_priority: boolean;
  equivalence_groups_separated: number;
  pairwise_splits: number;
  total_pairs: number;
  precision_to_delta_ratio: number;
  precision_adequate: boolean;
  expected_cost: number;
  expected_duration_hr: number;
  effective_cost_with_prerequisites?: number;
  effective_duration_with_prerequisites_hr?: number;
  goal_alignment_weight?: number;
  composite_score: number;
  predicted_by_hypothesis: Record<string, PredictionOutcome>;
  justification: string;
}

export type CovarianceAssumption =
  | "independent_zero_cov"
  | "known_covariance"
  | "unknown_conservative";

export interface ContrastArmSpec {
  arm_id: string;
  label: string;
  role: "treatment" | "sham_control" | "baseline_pre" | "carryover_control" | "residual_check" | "proxy";
  protocol_id: string | null;
  required: boolean;
  completed: boolean;
  evidence_id: string | null;
  sample_id: string | null;
  prerequisite_protocol_ids: string[];
  matched_conditions: Record<string, unknown>;
  required_controls: string[];
  endpoint: string;
  units: string;
  expected_cost: number;
  expected_duration_hr: number;
}

export interface ContrastEvaluationResult {
  contrast_id: string;
  label: string;
  outcome:
    | "positive_persistence"
    | "bounded_null_equivalent"
    | "unresolved_noisy"
    | "unresolved_missing_arm"
    | "unresolved_missing_uncertainty"
    | "unresolved_unmatched_conditions"
    | "suspended_control_failed";
  difference_estimate: number | null;
  difference_variance: number | null;
  difference_sd: number | null;
  ci_lower: number | null;
  ci_upper: number | null;
  censoring_bounds: { lower: number; upper: number } | null;
  covariance_assumption: CovarianceAssumption;
  covariance_used: number | null;
  equivalence_margin: number;
  design_type: "distinct_sample_between_run" | "distinct_sample_pre_and_post" | "same_sample" | "incomplete";
  sample_ids: { arm_b: string | null; arm_a: string | null };
  units: string;
  reason_codes: string[];
  summary: string;
}

export interface ExperimentPlan {
  plan_id: string;
  goal_mode: "post_transfer_persistence" | "faradaic_side_current" | "surface_area_ecsa" | "carryover_audit" | "mechanism_discrimination" | "unsupported_capability";
  question_summary: string;
  capable: boolean;
  untestable_reason: string;
  missing_capabilities: string[];
  arms: ContrastArmSpec[];
  dependencies: Array<{ from: string; to: string; kind: "prerequisite_control" | "baseline_pair" | "carryover_gate" }>;
  matched_conditions: string[];
  sample_cell_history_requirements: string[];
  primary_endpoint: string;
  primary_units: string;
  effect_margin: number;
  equivalence_margin: number;
  precision_assumptions: string;
  covariance_assumption: CovarianceAssumption;
  decision_rule: string;
  budget_limit: {
    max_cycles: number;
    cost_budget: number;
    time_budget_hr: number;
  };
  feasible_complete_under_budget: boolean;
  partial_attainable_plan: {
    steps: Array<{
      arm_id: string;
      protocol_id: string;
      title: string;
      role: string;
      cost: number;
      duration_hr: number;
      satisfies_subquestion: string;
    }>;
    total_cost: number;
    total_time_hr: number;
    cycles_used: number;
    unresolved_subquestions: string[];
  };
  minimum_additional_actions_for_complete_contrast: Array<{
    arm_id: string;
    protocol_id: string | null;
    title: string;
    cost: number;
    duration_hr: number;
    reason: string;
  }>;
  smallest_complete_contrast_budget: {
    total_cycles: number;
    total_cost: number;
    total_time_hr: number;
    protocol_sequence: string[];
  };
  prioritized_next_protocol_ids: string[];
}

export interface CachedDocumentExtract {
  doc_sha256: string;
  source_locator: string;
  model_id: string;
  prompt_hash: string;
  extracted_claims: Array<Record<string, unknown>>;
  units_and_conditions: string[];
  uncertainties: string[];
  limitations: string[];
  extracted_at_utc: string;
}

export interface RuntimeEvent {
  campaign_id: string;
  cycle_number: number;
  node_name: string;
  event_type: string;
  message: string;
  payload: Record<string, unknown>;
  timestamp_utc: string;
}

export interface BenchmarkRun {
  benchmark_id: string;
  scenario_id: string;
  strategy_name: string;
  cost_budget: number;
  time_budget_hr: number;
  cost_used: number;
  time_used_hr: number;
  experiments_run: number;
  llm_calls_used: number;
  resolved_correctly: boolean;
  abstained_appropriately: boolean;
  false_elimination: boolean;
  caught_confounder_or_unexpected: boolean;
  distinctions_resolved: number;
  distinctions_per_cost: number;
  final_surviving_hypotheses: string[];
  ground_truth_label: string;
  notes: string;
  timestamp_utc: string;
}

export interface BlindExecutionCommand {
  __brand: "BlindExecutionCommand";
  request_id: string;
  campaign_id: string;
  protocol_id: string;
  sample_id: string;
  batch_id: string;
  cell_id: string;
  run_order: number;
  intervention_params: Record<string, unknown>;
  controls_required: string[];
  observable_name: string;
  observable_unit: string;
  target_precision: number;
  decision_delta: number;
  is_control: boolean;
  is_reference_or_blank: boolean;
  is_proxy_only: boolean;
  non_negative_observable: boolean;
  stop_conditions: string[];
}

export type MechanismTag =
  | "prep_fe_incorporation"
  | "conditioning_fe_uptake"
  | "continuous_fe_supply"
  | "parasitic_current_proxy"
  | "cell_carryover_contamination"
  | "ecsa_surface_area_etching"
  | "instrumental_drift"
  | "unresolved_or_other";

export type MechanismPolarity = "supported_cause" | "coexisting_cause" | "ruled_out" | "unresolved";

export interface MechanismAssessment {
  tag: MechanismTag;
  polarity: MechanismPolarity;
  evidence_basis: string;
}

export interface StructuredBenchmarkConclusion {
  assessments: MechanismAssessment[];
  overall_summary: string;
  abstained_as_unresolved: boolean;
}

// ---------------------------------------------------------------------------
// Strict Gemini DTOs & JSON Schemas (flat, typed, lowercase JSON Schema types)
// ---------------------------------------------------------------------------

export interface LLMDocumentClaim {
  claim: string;
  source_quote_or_locator: string;
  conditions: string;
  observable_and_units: string;
  uncertainty: string;
  limitation: string;
  is_negative_result: boolean;
}

export interface LLMDocumentExtractionResponse {
  claims: LLMDocumentClaim[];
  missing_metadata_warnings: string[];
}

export interface LLMHypothesisDraft {
  hypothesis_id: string;
  statement: string;
  kind: HypothesisKind;
  assumptions: string[];
  falsifiers: string[];
  coexists_with: string[];
  rationale: string;
}

export interface LLMHypothesisGenerationResponse {
  hypotheses: LLMHypothesisDraft[];
  open_questions: string[];
}

export interface LLMCriticResponse {
  additional_hypotheses: LLMHypothesisDraft[];
  potential_confounders: string[];
  missing_controls: string[];
  measurement_limitations: string[];
  suggested_protocol_gap: string;
}

export interface LLMHypothesisRevisionItem {
  hypothesis_id: string;
  new_status?: HypothesisStatus;
  updated_statement: string;
  updated_assumptions: string[];
  updated_falsifiers: string[];
  revision_rationale: string;
}

export interface LLMRefinementResponse {
  revisions: LLMHypothesisRevisionItem[];
  new_hypotheses: LLMHypothesisDraft[];
  interpretation_summary: string;
  unresolved_uncertainties: string[];
  recommend_abstention: boolean;
  abstention_reason: string;
}

export interface LLMPredictionCell {
  hypothesis_id: string;
  protocol_id: string;
  expected_outcome: PredictionOutcome;
  reasoning: string;
}

export interface LLMPredictionMatrixResponse {
  predictions: LLMPredictionCell[];
  ambiguity_notes: string[];
}

export interface LLMStandaloneDecisionResponseV2 {
  chosen_protocol_id: string | null;
  stop_and_conclude: boolean;
  assessments: MechanismAssessment[];
  reasoning: string;
  abstain_as_unresolved: boolean;
}

const HYPOTHESIS_KIND_ENUM = ["physical_mechanism", "artefact", "confounder", "unexpected_alternative"];
const HYPOTHESIS_STATUS_ENUM = ["active", "weakened", "falsified", "surviving", "unresolved"];
const PREDICTION_OUTCOME_ENUM = ["higher", "lower", "unchanged", "mixed_or_drift", "unobservable", "unknown"];
const MECHANISM_TAG_ENUM = [
  "prep_fe_incorporation",
  "conditioning_fe_uptake",
  "continuous_fe_supply",
  "parasitic_current_proxy",
  "cell_carryover_contamination",
  "ecsa_surface_area_etching",
  "instrumental_drift",
  "unresolved_or_other",
];
const MECHANISM_POLARITY_ENUM = ["supported_cause", "coexisting_cause", "ruled_out", "unresolved"];

const HYPOTHESIS_DRAFT_SCHEMA = {
  type: "object",
  properties: {
    hypothesis_id: { type: "string", description: "Stable slug, e.g., H1, H2, H_artefact_1" },
    statement: { type: "string" },
    kind: { type: "string", enum: HYPOTHESIS_KIND_ENUM },
    assumptions: { type: "array", items: { type: "string" } },
    falsifiers: { type: "array", items: { type: "string" } },
    coexists_with: { type: "array", items: { type: "string" } },
    rationale: { type: "string" },
  },
  required: ["hypothesis_id", "statement", "kind", "assumptions", "falsifiers", "coexists_with", "rationale"],
};

const MECHANISM_ASSESSMENT_SCHEMA = {
  type: "object",
  properties: {
    tag: { type: "string", enum: MECHANISM_TAG_ENUM },
    polarity: { type: "string", enum: MECHANISM_POLARITY_ENUM },
    evidence_basis: { type: "string" },
  },
  required: ["tag", "polarity", "evidence_basis"],
};

export const LLMDocumentExtractionJsonSchema = {
  type: "object",
  properties: {
    claims: {
      type: "array",
      items: {
        type: "object",
        properties: {
          claim: { type: "string" },
          source_quote_or_locator: { type: "string" },
          conditions: { type: "string" },
          observable_and_units: { type: "string" },
          uncertainty: { type: "string" },
          limitation: { type: "string" },
          is_negative_result: { type: "boolean" },
        },
        required: [
          "claim",
          "source_quote_or_locator",
          "conditions",
          "observable_and_units",
          "uncertainty",
          "limitation",
          "is_negative_result",
        ],
      },
    },
    missing_metadata_warnings: { type: "array", items: { type: "string" } },
  },
  required: ["claims", "missing_metadata_warnings"],
};

export const LLMHypothesisGenerationJsonSchema = {
  type: "object",
  properties: {
    hypotheses: { type: "array", items: HYPOTHESIS_DRAFT_SCHEMA },
    open_questions: { type: "array", items: { type: "string" } },
  },
  required: ["hypotheses", "open_questions"],
};

export const LLMCriticJsonSchema = {
  type: "object",
  properties: {
    additional_hypotheses: { type: "array", items: HYPOTHESIS_DRAFT_SCHEMA },
    potential_confounders: { type: "array", items: { type: "string" } },
    missing_controls: { type: "array", items: { type: "string" } },
    measurement_limitations: { type: "array", items: { type: "string" } },
    suggested_protocol_gap: { type: "string" },
  },
  required: [
    "additional_hypotheses",
    "potential_confounders",
    "missing_controls",
    "measurement_limitations",
    "suggested_protocol_gap",
  ],
};

export const LLMRefinementJsonSchema = {
  type: "object",
  properties: {
    revisions: {
      type: "array",
      items: {
        type: "object",
        properties: {
          hypothesis_id: { type: "string" },
          new_status: { type: "string", enum: HYPOTHESIS_STATUS_ENUM },
          updated_statement: { type: "string" },
          updated_assumptions: { type: "array", items: { type: "string" } },
          updated_falsifiers: { type: "array", items: { type: "string" } },
          revision_rationale: { type: "string" },
        },
        required: [
          "hypothesis_id",
          "updated_statement",
          "updated_assumptions",
          "updated_falsifiers",
          "revision_rationale",
        ],
      },
    },
    new_hypotheses: { type: "array", items: HYPOTHESIS_DRAFT_SCHEMA },
    interpretation_summary: { type: "string" },
    unresolved_uncertainties: { type: "array", items: { type: "string" } },
    recommend_abstention: { type: "boolean" },
    abstention_reason: { type: "string" },
  },
  required: [
    "revisions",
    "new_hypotheses",
    "interpretation_summary",
    "unresolved_uncertainties",
    "recommend_abstention",
    "abstention_reason",
  ],
};

export const LLMPredictionMatrixJsonSchema = {
  type: "object",
  properties: {
    predictions: {
      type: "array",
      items: {
        type: "object",
        properties: {
          hypothesis_id: { type: "string" },
          protocol_id: { type: "string" },
          expected_outcome: { type: "string", enum: PREDICTION_OUTCOME_ENUM },
          reasoning: { type: "string" },
        },
        required: ["hypothesis_id", "protocol_id", "expected_outcome", "reasoning"],
      },
    },
    ambiguity_notes: { type: "array", items: { type: "string" } },
  },
  required: ["predictions", "ambiguity_notes"],
};

export const LLMStandaloneDecisionV2JsonSchema = {
  type: "object",
  properties: {
    chosen_protocol_id: { type: "string" },
    stop_and_conclude: { type: "boolean" },
    assessments: { type: "array", items: MECHANISM_ASSESSMENT_SCHEMA },
    reasoning: { type: "string" },
    abstain_as_unresolved: { type: "boolean" },
  },
  required: ["stop_and_conclude", "assessments", "reasoning", "abstain_as_unresolved"],
};

export const StructuredBenchmarkConclusionJsonSchema = {
  type: "object",
  properties: {
    assessments: { type: "array", items: MECHANISM_ASSESSMENT_SCHEMA },
    overall_summary: { type: "string" },
    abstained_as_unresolved: { type: "boolean" },
  },
  required: ["assessments", "overall_summary", "abstained_as_unresolved"],
};

export class SchemaValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SchemaValidationError";
  }
}

export function validateJsonSchema(
  value: unknown,
  schema: Record<string, unknown>,
  path = "$"
): void {
  const schemaType = schema.type;
  if (schemaType === "object") {
    if (typeof value !== "object" || value === null || Array.isArray(value)) {
      throw new SchemaValidationError(`Schema mismatch at ${path}: expected object.`);
    }
    const obj = value as Record<string, unknown>;
    const required = Array.isArray(schema.required) ? (schema.required as string[]) : [];
    for (const reqKey of required) {
      if (!(reqKey in obj) || obj[reqKey] === undefined || obj[reqKey] === null) {
        throw new SchemaValidationError(
          `Schema mismatch at ${path}: missing required property '${reqKey}'.`
        );
      }
    }
    const props = (schema.properties ?? {}) as Record<string, Record<string, unknown>>;
    for (const [propKey, propSchema] of Object.entries(props)) {
      if (propKey in obj && obj[propKey] !== undefined) {
        if (!required.includes(propKey) && obj[propKey] === null) {
          continue;
        }
        validateJsonSchema(obj[propKey], propSchema, `${path}.${propKey}`);
      }
    }
    return;
  }

  if (schemaType === "array") {
    if (!Array.isArray(value)) {
      throw new SchemaValidationError(`Schema mismatch at ${path}: expected array.`);
    }
    const itemSchema = schema.items as Record<string, unknown> | undefined;
    if (itemSchema) {
      for (let i = 0; i < value.length; i += 1) {
        validateJsonSchema(value[i], itemSchema, `${path}[${i}]`);
      }
    }
    return;
  }

  if (schemaType === "string") {
    if (typeof value !== "string") {
      throw new SchemaValidationError(`Schema mismatch at ${path}: expected string.`);
    }
    if (Array.isArray(schema.enum) && !schema.enum.includes(value)) {
      throw new SchemaValidationError(
        `Schema mismatch at ${path}: value '${value}' is not in enum [${schema.enum.join(", ")}].`
      );
    }
    return;
  }

  if (schemaType === "boolean") {
    if (typeof value !== "boolean") {
      throw new SchemaValidationError(`Schema mismatch at ${path}: expected boolean.`);
    }
    return;
  }

  if (schemaType === "number" || schemaType === "integer") {
    if (
      typeof value !== "number" ||
      !Number.isFinite(value) ||
      (schemaType === "integer" && !Number.isInteger(value))
    ) {
      throw new SchemaValidationError(`Schema mismatch at ${path}: expected ${schemaType}.`);
    }
  }
}
