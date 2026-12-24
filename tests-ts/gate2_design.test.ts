import assert from "node:assert/strict";
import test from "node:test";
import { ScientificMemoryDB, SimulatorStateStore } from "../src/server/db.ts";
import {
  buildExperimentPlan,
  deriveScientificQuestionState,
  evaluateTwoArmContrast,
  rankCandidateExperiments,
  toBlindCommand,
} from "../src/server/engine.ts";
import { DiscoveryOrchestrator, shortlistProtocols } from "../src/server/graph.ts";
import type { LLMCallMeta, LLMClient } from "../src/server/llm.ts";
import { getNiFeTestbedSpec } from "../src/server/providers/ni_fe_spec.ts";
import { ManualUploadProvider } from "../src/server/providers/replay_manual.ts";
import { NiFeSimulatorProvider } from "../src/server/providers/simulator.ts";
import {
  createCampaignConfig,
  createEvidenceRecord,
  type PredictionOutcome,
} from "../src/server/schemas.ts";

function makeO2Evidence(opts: {
  evidenceId?: string;
  requestId: string;
  sampleId: string;
  cellId?: string;
  runOrder: number;
  value: number | null;
  uncertainty: number | null;
  baseline?: number | null;
  transferToClean?: boolean;
  conditioningTimeS?: number;
  isControl?: boolean;
  isReferenceOrBlank?: boolean;
  controlPassed?: boolean | null;
  belowLod?: boolean;
  detectionLimit?: number | null;
  qualityFlags?: string[];
  protocolId?: string;
}) {
  return createEvidenceRecord({
    evidence_id: opts.evidenceId,
    campaign_id: "cmp_gate2",
    request_id: opts.requestId,
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "gate2_fixture",
    sample_id: opts.sampleId,
    batch_id: "batch_1",
    cell_id: opts.cellId ?? (opts.transferToClean ? "clean_transfer_cell" : "working_cell"),
    run_order: opts.runOrder,
    observable_name: "o2_rate_geom_nmol_s_cm2",
    observable_value: opts.value,
    observable_unit: "nmol s^-1 cm^-2",
    baseline_value: opts.baseline ?? 5.2,
    uncertainty: opts.uncertainty,
    detection_limit: opts.detectionLimit ?? 0.4,
    below_lod: opts.belowLod ?? false,
    control_passed: opts.controlPassed ?? true,
    is_control: opts.isControl ?? false,
    is_reference_or_blank: opts.isReferenceOrBlank ?? false,
    controls_required: ["sham_transfer_control", "purified_electrolyte_blank"],
    verified_checks: opts.controlPassed === false ? [] : ["sham_transfer_control", "purified_electrolyte_blank"],
    quality_flags: opts.qualityFlags ?? [],
    operating_conditions: {
      E_applied_V_vs_RHE: 1.55,
      transfer_to_clean: opts.transferToClean ?? true,
      conditioning_time_s: opts.conditioningTimeS ?? 3600,
    },
    raw_metadata: opts.protocolId ? { imported_protocol_id: opts.protocolId } : {},
  });
}

test("Gate 2 contrast evaluator covers positive persistence, bounded null, noisy/unknown covariance, LOD censoring, missing arm, and failed control", () => {
  const armBPositive = makeO2Evidence({
    requestId: "req_b1",
    sampleId: "sample_B_post_1",
    runOrder: 1,
    value: 14.8,
    uncertainty: 0.45,
    transferToClean: true,
    protocolId: "P4_group_b_transfer_clean_o2",
  });
  const armASham = makeO2Evidence({
    requestId: "req_a1",
    sampleId: "sample_A_post_1",
    runOrder: 2,
    value: 5.1,
    uncertainty: 0.45,
    transferToClean: true,
    isControl: true,
    isReferenceOrBlank: true,
    protocolId: "P4a_sham_transfer_clean_o2",
  });

  // 1) Clear positive persistence contrast with independent zero-covariance check
  const posRes = evaluateTwoArmContrast({
    contrastId: "c_pos",
    label: "Post-transfer B_post vs A_post",
    armB: armBPositive,
    armA: armASham,
    effectMargin: 2.5,
  });
  assert.equal(posRes.outcome, "positive_persistence");
  assert.equal(posRes.design_type, "distinct_sample_between_run");
  assert.ok(Math.abs((posRes.difference_estimate ?? 0) - 9.7) < 1e-4);
  assert.ok(Math.abs((posRes.difference_variance ?? 0) - (0.45 ** 2 + 0.45 ** 2)) < 1e-3);
  assert.ok((posRes.ci_lower ?? 0) >= 2.5);

  // Distinct sample pre vs post labeling never pretends to be same-electrode longitudinal tracking
  const armBPre = makeO2Evidence({
    requestId: "req_bpre",
    sampleId: "sample_B_pre_2",
    runOrder: 3,
    value: 16.0,
    uncertainty: 0.45,
    transferToClean: false,
  });
  const preVsPost = evaluateTwoArmContrast({
    contrastId: "c_pre_post",
    label: "Pre vs post conditioning activity",
    armB: armBPositive,
    armA: armBPre,
    effectMargin: 2.5,
  });
  assert.equal(preVsPost.design_type, "distinct_sample_pre_and_post");
  assert.ok(preVsPost.summary.includes("not single-electrode longitudinal tracking"));

  // 2) Bounded null / equivalence result
  const armBNull = makeO2Evidence({
    requestId: "req_b_null",
    sampleId: "sample_B_null",
    runOrder: 4,
    value: 5.4,
    uncertainty: 0.4,
    transferToClean: true,
  });
  const armANull = makeO2Evidence({
    requestId: "req_a_null",
    sampleId: "sample_A_null",
    runOrder: 5,
    value: 5.2,
    uncertainty: 0.4,
    transferToClean: true,
    isControl: true,
    isReferenceOrBlank: true,
  });
  const eqRes = evaluateTwoArmContrast({
    contrastId: "c_eq",
    label: "Post-transfer B_post vs A_post",
    armB: armBNull,
    armA: armANull,
    effectMargin: 2.5,
    equivalenceMargin: 2.5,
  });
  assert.equal(eqRes.outcome, "bounded_null_equivalent");
  assert.ok((eqRes.ci_upper ?? 99) <= 2.5 && (eqRes.ci_lower ?? -99) >= -2.5);

  // 3a) Unresolved noisy contrast & conservative unknown covariance bound Var <= (sb + sa)^2
  const armBNoisy = makeO2Evidence({
    requestId: "req_bn",
    sampleId: "sample_B_n",
    runOrder: 6,
    value: 8.6,
    uncertainty: 1.5,
    transferToClean: true,
  });
  const armANoisy = makeO2Evidence({
    requestId: "req_an",
    sampleId: "sample_A_n",
    runOrder: 7,
    value: 5.2,
    uncertainty: 1.4,
    transferToClean: true,
    isControl: true,
    isReferenceOrBlank: true,
  });
  const noisyUnknownCov = evaluateTwoArmContrast({
    contrastId: "c_noisy_cov",
    label: "Noisy contrast",
    armB: armBNoisy,
    armA: armANoisy,
    effectMargin: 2.5,
    covarianceAssumption: "unknown_conservative",
  });
  assert.equal(noisyUnknownCov.outcome, "unresolved_noisy");
  assert.ok(noisyUnknownCov.reason_codes.includes("unknown_covariance_conservative_bound"));
  assert.ok(Math.abs((noisyUnknownCov.difference_variance ?? 0) - (1.5 + 1.4) ** 2) < 1e-3);

  // 3b) Missing uncertainty / missing known covariance -> unresolved_missing_uncertainty
  const armBMissingUnc = makeO2Evidence({
    requestId: "req_bmu",
    sampleId: "sample_B_mu",
    runOrder: 8,
    value: 14.0,
    uncertainty: null,
    transferToClean: true,
  });
  const missUncRes = evaluateTwoArmContrast({
    contrastId: "c_miss_unc",
    label: "Missing uncertainty contrast",
    armB: armBMissingUnc,
    armA: armASham,
    effectMargin: 2.5,
  });
  assert.equal(missUncRes.outcome, "unresolved_missing_uncertainty");

  const missCovRes = evaluateTwoArmContrast({
    contrastId: "c_miss_cov",
    label: "Missing covariance contrast",
    armB: armBPositive,
    armA: armASham,
    effectMargin: 2.5,
    covarianceAssumption: "known_covariance",
    covariance: null,
  });
  assert.equal(missCovRes.outcome, "unresolved_missing_uncertainty");

  // 4) Left-censoring (below LOD) bounds
  const armBCensored = makeO2Evidence({
    requestId: "req_bc",
    sampleId: "sample_B_cens",
    runOrder: 9,
    value: 0.0,
    uncertainty: 0.4,
    belowLod: true,
    detectionLimit: 0.8,
    transferToClean: true,
  });
  const censRes = evaluateTwoArmContrast({
    contrastId: "c_cens",
    label: "Censored contrast",
    armB: armBCensored,
    armA: armANull,
    effectMargin: 2.5,
  });
  assert.ok(censRes.censoring_bounds !== null);
  assert.deepEqual(censRes.censoring_bounds, { lower: -5.2, upper: -4.4 });
  assert.ok(censRes.reason_codes.includes("left_censored_lod_bounds_applied"));

  // 5) Single transferred arm without matched control -> unresolved_missing_arm
  const singleArmRes = evaluateTwoArmContrast({
    contrastId: "c_single",
    label: "Single transferred arm",
    armB: armBPositive,
    armA: null,
    effectMargin: 2.5,
  });
  assert.equal(singleArmRes.outcome, "unresolved_missing_arm");

  const cfg = createCampaignConfig({
    scientific_question: "Does conditioning advantage persist after clean-cell transfer?",
    testbed_id: "ni_fe_oer",
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "test",
    total_cost_budget: 12,
    total_time_budget_hr: 16,
    remaining_cost_budget: 12,
    remaining_time_budget_hr: 16,
    max_cycles: 3,
  });
  const qMissingA = deriveScientificQuestionState({
    campaign: cfg,
    hypotheses: [],
    evidence: [armBPositive],
    requests: [],
    integrations: [],
  });
  assert.equal(qMissingA.post_transfer_o2_resolved, false);
  assert.equal(qMissingA.post_transfer_contrast?.outcome, "unresolved_missing_arm");

  // 6) Failed carryover / blank control suspends contrast
  const failedCarryover = makeO2Evidence({
    requestId: "req_carry_fail",
    sampleId: "sample_carry_fail",
    runOrder: 10,
    value: 11.4,
    uncertainty: 0.45,
    transferToClean: false,
    isControl: true,
    isReferenceOrBlank: true,
    controlPassed: false,
  });
  const suspendedRes = evaluateTwoArmContrast({
    contrastId: "c_susp",
    label: "Post-transfer B_post vs A_post",
    armB: armBPositive,
    armA: armASham,
    controlChecks: [failedCarryover],
    effectMargin: 2.5,
  });
  assert.equal(suspendedRes.outcome, "suspended_control_failed");
});

test("Gate 2 budget/cycle planner under 3 cycles / 12 cost / 16 h vs smallest complete budget and inadequate budget", () => {
  const testbed = getNiFeTestbedSpec();

  const plan3x12x16 = buildExperimentPlan({
    scientificQuestion:
      "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
    testbed,
    evidenceHistory: [],
    remainingCost: 12,
    remainingTimeHr: 16,
    remainingCycles: 3,
    maxCycles: 3,
    costBudgetTotal: 12,
    timeBudgetTotal: 16,
  });

  assert.equal(plan3x12x16.capable, true);
  assert.equal(plan3x12x16.goal_mode, "post_transfer_persistence");
  assert.equal(plan3x12x16.feasible_complete_under_budget, false);
  assert.equal(plan3x12x16.partial_attainable_plan.cycles_used, 3);
  assert.ok(plan3x12x16.partial_attainable_plan.total_cost <= 12);
  assert.ok(plan3x12x16.partial_attainable_plan.total_time_hr <= 16);
  assert.deepEqual(
    plan3x12x16.partial_attainable_plan.steps.map((s) => s.protocol_id),
    [
      "P4_group_b_transfer_clean_o2",
      "P4a_sham_transfer_clean_o2",
      "P6_group_a_working_cell_audit",
    ]
  );
  assert.ok(
    plan3x12x16.minimum_additional_actions_for_complete_contrast.some(
      (a) => a.protocol_id === "P3_cond_fe_uptake_o2"
    )
  );
  assert.ok(plan3x12x16.smallest_complete_contrast_budget.total_cycles >= 6);
  assert.ok(plan3x12x16.smallest_complete_contrast_budget.total_cost > 10);

  // Inadequate budget stops short of unaffordable post-transfer arms
  const planTiny = buildExperimentPlan({
    scientificQuestion:
      "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
    testbed,
    evidenceHistory: [],
    remainingCost: 1.0,
    remainingTimeHr: 1.0,
    remainingCycles: 1,
  });
  assert.equal(planTiny.partial_attainable_plan.steps.length, 0);
  assert.ok(planTiny.minimum_additional_actions_for_complete_contrast.length > 0);
});

test("Gate 2 shortlist & ranking keep P4 and sham P4a ahead of cheap proxy P1, and respond sensitively to scientific goal vs capability gap", async () => {
  const testbed = getNiFeTestbedSpec();

  // Direct transfer-persistence plan shortlists P4 & P4a within 5 slots and ranks P4 above proxy P1
  const transferPlan = buildExperimentPlan({
    scientificQuestion:
      "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
    testbed,
    evidenceHistory: [],
    remainingCost: 12,
    remainingTimeHr: 16,
    remainingCycles: 3,
  });
  const shortlistTransfer = shortlistProtocols(testbed.baseline_protocols, {}, false, transferPlan);
  const transferIds = shortlistTransfer.map((p) => p.protocol_id);
  assert.ok(transferIds.includes("P4_group_b_transfer_clean_o2"));
  assert.ok(transferIds.includes("P4a_sham_transfer_clean_o2"));

  // Varying ONLY scientific_question shifts priority across transfer, Faradaic side-current, and ECSA goals
  const fePlan = buildExperimentPlan({
    scientificQuestion: "Is apparent activity actually parasitic Faradaic side current or corrosion?",
    testbed,
    evidenceHistory: [],
    remainingCost: 12,
    remainingTimeHr: 16,
    remainingCycles: 3,
  });
  assert.equal(fePlan.goal_mode, "faradaic_side_current");
  assert.equal(fePlan.prioritized_next_protocol_ids[0], "P7_faradaic_efficiency_prep_c");

  const ecsaPlan = buildExperimentPlan({
    scientificQuestion: "Is activity gain explained by ECSA roughening rather than intrinsic turnover?",
    testbed,
    evidenceHistory: [],
    remainingCost: 12,
    remainingTimeHr: 16,
    remainingCycles: 3,
  });
  assert.equal(ecsaPlan.goal_mode, "surface_area_ecsa");
  assert.equal(ecsaPlan.prioritized_next_protocol_ids[0], "P11_ecsa_normalized_o2_after_transfer");

  // Ranking with equal discrimination between proxy P1 and direct transfer P4 chooses P4
  const hyps = [
    {
      hypothesis_id: "H_persist",
      campaign_id: "c",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Persistent surface Fe active site.",
      kind: "physical_mechanism" as const,
      assumptions: [],
      falsifiers: [],
      coexists_with: [],
      status: "active" as const,
      relative_support_label: "plausible_untested" as const,
      support_count: 0,
      contradiction_count: 0,
      inconclusive_count: 0,
      rationale: "",
      parent_hypothesis_id: null,
      origin: "manual" as const,
      model_id: "m",
      prompt_hash: "p",
      timestamp_utc: "2026-01-01T00:00:00Z",
    },
    {
      hypothesis_id: "H_cont",
      campaign_id: "c",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Requires continuing dissolved Fe.",
      kind: "artefact" as const,
      assumptions: [],
      falsifiers: [],
      coexists_with: [],
      status: "active" as const,
      relative_support_label: "plausible_untested" as const,
      support_count: 0,
      contradiction_count: 0,
      inconclusive_count: 0,
      rationale: "",
      parent_hypothesis_id: null,
      origin: "manual" as const,
      model_id: "m",
      prompt_hash: "p",
      timestamp_utc: "2026-01-01T00:00:00Z",
    },
  ];
  const predMatrix: Record<string, Record<string, PredictionOutcome>> = {
    H_persist: {
      P1_lowfe_screen_current: "higher",
      P4_group_b_transfer_clean_o2: "higher",
      P4a_sham_transfer_clean_o2: "unchanged",
    },
    H_cont: {
      P1_lowfe_screen_current: "unchanged",
      P4_group_b_transfer_clean_o2: "unchanged",
      P4a_sham_transfer_clean_o2: "unchanged",
    },
  };
  const [scores] = rankCandidateExperiments({
    testbed,
    activeHypotheses: hyps,
    predictionMatrix: predMatrix,
    remainingCost: 12,
    remainingTimeHr: 16,
    remainingCycles: 3,
    executedProtocolCounts: {},
    evidenceHistory: [],
    plan: transferPlan,
  });
  const p4Score = scores.find((s) => s.protocol_id === "P4_group_b_transfer_clean_o2")!;
  const p1Score = scores.find((s) => s.protocol_id === "P1_lowfe_screen_current")!;
  assert.ok(p4Score.composite_score > p1Score.composite_score);
  assert.equal(p4Score.effective_cost_with_prerequisites, 4.2);

  // Unsupported capability question reports gap without substituting proxy or running prediction matrix
  const db = new ScientificMemoryDB();
  const cfgGap = createCampaignConfig({
    scientific_question: "Determine local Fe-O bond coordination via operando XAS during OER.",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "gap-double",
    total_cost_budget: 12,
    total_time_budget_hr: 16,
    remaining_cost_budget: 12,
    remaining_time_budget_hr: 16,
    max_cycles: 3,
  });
  db.createCampaign(cfgGap);
  const calledRoles: string[] = [];
  const meta: LLMCallMeta = {
    model_id: "gap-double",
    prompt_hash: "gap",
    input_tokens: 10,
    output_tokens: 10,
    latency_ms: 0,
  };
  const llmGap: LLMClient = {
    model_id: "gap-double",
    async generateStructured<T>(input: Parameters<LLMClient["generateStructured"]>[0]): Promise<[T, LLMCallMeta]> {
      calledRoles.push(input.role);
      if (input.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H_xas",
                statement: "Octahedral Fe coordination drives OER.",
                kind: "physical_mechanism",
                assumptions: ["Operando XAS available"],
                falsifiers: ["No Fe-O peak shift"],
                coexists_with: [],
                rationale: "Capability gap test.",
              },
            ],
            open_questions: ["Missing operando XAS."],
          } as T,
          meta,
        ];
      }
      if (input.role === "adversarial_critic") {
        return [
          {
            additional_hypotheses: [],
            potential_confounders: [],
            missing_controls: ["operando XAS beamline"],
            measurement_limitations: [],
            suggested_protocol_gap: "Operando XAS unavailable.",
          } as T,
          meta,
        ];
      }
      throw new Error(`Should not call ${input.role} on untestable capability gap`);
    },
  };

  const orchGap = new DiscoveryOrchestrator({
    db,
    llm: llmGap,
    testbed,
    provider: new ManualUploadProvider(),
    campaignId: cfgGap.campaign_id,
  });
  const stGap = await orchGap.invokeStart();
  assert.equal(stGap.done, true);
  assert.equal(stGap.shortlisted_protocol_ids.length, 0);
  assert.ok(!calledRoles.includes("prediction_matrix"));
  assert.equal(db.getCampaign(cfgGap.campaign_id)?.status, "unresolved_stopped");
  assert.ok(db.getCampaign(cfgGap.campaign_id)?.resolution_summary.includes("operando_spectroscopy_or_xas"));
});

test("Gate 2 executes end-to-end planned transfer contrast on both NiFeSimulatorProvider and ManualUploadProvider", async () => {
  const testbed = getNiFeTestbedSpec();

  // Path A: NiFeSimulatorProvider (verifies P4a sham arm isolates conditioning cell cleanly)
  const simStore = new SimulatorStateStore();
  const simProvider = new NiFeSimulatorProvider("S2_coexisting", 42, {
    stateStore: simStore,
    campaignId: "cmp_sim_g2",
  });
  const dbSim = new ScientificMemoryDB();
  const cfgSim = createCampaignConfig({
    campaign_id: "cmp_sim_g2",
    scientific_question:
      "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
    testbed_id: testbed.testbed_id,
    provider_type: "simulator",
    scenario_id: "S2_coexisting",
    model_id: "g2-sim-double",
    total_cost_budget: 12,
    total_time_budget_hr: 16,
    remaining_cost_budget: 12,
    remaining_time_budget_hr: 16,
    max_cycles: 3,
  });
  dbSim.createCampaign(cfgSim);

  const meta: LLMCallMeta = {
    model_id: "g2-sim-double",
    prompt_hash: "g2_sim",
    input_tokens: 10,
    output_tokens: 10,
    latency_ms: 0,
  };
  const makeContrastLLM = (): LLMClient => ({
    model_id: "g2-sim-double",
    async generateStructured<T>(input: Parameters<LLMClient["generateStructured"]>[0]): Promise<[T, LLMCallMeta]> {
      if (input.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H_persist",
                statement: "Fe incorporated during conditioning persists after clean-cell transfer.",
                kind: "physical_mechanism",
                assumptions: ["Clean transfer cell"],
                falsifiers: ["Post-transfer O2 rate drops to sham control"],
                coexists_with: [],
                rationale: "Persistence hypothesis.",
              },
              {
                hypothesis_id: "H_solution_only",
                statement: "Continuing dissolved trace Fe is strictly required; transfer erases activity.",
                kind: "artefact",
                assumptions: ["Rapid leaching"],
                falsifiers: ["Post-transfer O2 exceeds sham control"],
                coexists_with: [],
                rationale: "Transient hypothesis.",
              },
            ],
            open_questions: [],
          } as T,
          meta,
        ];
      }
      if (input.role === "adversarial_critic") {
        return [
          {
            additional_hypotheses: [],
            potential_confounders: ["Working cell carryover"],
            missing_controls: [],
            measurement_limitations: [],
            suggested_protocol_gap: "",
          } as T,
          meta,
        ];
      }
      if (input.role === "prediction_matrix") {
        const pids = [...input.userPrompt.matchAll(/^- (P\w+):/gm)].map((m) => m[1]);
        const predictions = ["H_persist", "H_solution_only"].flatMap((hid) =>
          pids.map((pid) => ({
            hypothesis_id: hid,
            protocol_id: pid,
            expected_outcome:
              pid === "P4_group_b_transfer_clean_o2"
                ? hid === "H_persist"
                  ? "higher"
                  : "unchanged"
                : "unchanged",
            reasoning: "Test prediction.",
          }))
        );
        return [{ predictions, ambiguity_notes: [] } as T, meta];
      }
      if (input.role === "sequential_refinement") {
        return [
          {
            revisions: [],
            new_hypotheses: [],
            interpretation_summary: "Cycle reviewed.",
            unresolved_uncertainties: [],
            recommend_abstention: false,
            abstention_reason: "",
          } as T,
          meta,
        ];
      }
      throw new Error(`Unexpected role: ${input.role}`);
    },
  });

  const orchSim = new DiscoveryOrchestrator({
    db: dbSim,
    llm: makeContrastLLM(),
    testbed,
    provider: simProvider,
    campaignId: cfgSim.campaign_id,
    autoApprove: true,
  });
  await orchSim.invokeStart();

  const simReqs = dbSim.listExperimentRequests(cfgSim.campaign_id);
  const simExecutedPids = simReqs.filter((r) => r.approval_status === "executed").map((r) => r.protocol_id);
  assert.ok(simExecutedPids.includes("P4_group_b_transfer_clean_o2"));
  assert.ok(simExecutedPids.includes("P4a_sham_transfer_clean_o2"));
  assert.ok(!simExecutedPids.includes("P1_lowfe_screen_current"));

  // Check sham control passed in isolated simulator execution
  const shamEvidence = dbSim.listEvidence(cfgSim.campaign_id).find((ev) =>
    simReqs.find((r) => r.request_id === ev.request_id && r.protocol_id === "P4a_sham_transfer_clean_o2")
  );
  assert.ok(shamEvidence);
  assert.equal(shamEvidence.control_passed, true);
  simStore.close();

  // Path B: ManualUploadProvider executing P4 then P4a (proves two acquisition paths)
  const dbMan = new ScientificMemoryDB();
  const manProvider = new ManualUploadProvider();
  const cfgMan = createCampaignConfig({
    campaign_id: "cmp_man_g2",
    scientific_question:
      "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "g2-man-double",
    total_cost_budget: 12,
    total_time_budget_hr: 16,
    remaining_cost_budget: 12,
    remaining_time_budget_hr: 16,
    max_cycles: 2,
  });
  dbMan.createCampaign(cfgMan);

  const orchMan = new DiscoveryOrchestrator({
    db: dbMan,
    llm: makeContrastLLM(),
    testbed,
    provider: manProvider,
    campaignId: cfgMan.campaign_id,
  });

  // Cycle 1: proposes P4_group_b_transfer_clean_o2
  let st = await orchMan.invokeStart();
  assert.equal(st.pending_interrupt?.request.protocol_id, "P4_group_b_transfer_clean_o2");
  let reqId = String(st.pending_interrupt!.request.request_id);
  st = await orchMan.invokeResume({ action: "approve" });
  manProvider.submitForRequest(reqId, {
    protocol_id: "P4_group_b_transfer_clean_o2",
    observable_name: "o2_rate_geom_nmol_s_cm2",
    observable_unit: "nmol s^-1 cm^-2",
    observable_value: 15.6,
    baseline_value: 5.2,
    uncertainty: 0.45,
    control_passed: true,
    operating_conditions: { transfer_to_clean: true, conditioning_time_s: 3600 },
  });
  st = await orchMan.invokeResume({ uploaded: true });

  // Cycle 2: proposes P4a_sham_transfer_clean_o2
  assert.equal(st.pending_interrupt?.request.protocol_id, "P4a_sham_transfer_clean_o2");
  reqId = String(st.pending_interrupt!.request.request_id);
  st = await orchMan.invokeResume({ action: "approve" });
  manProvider.submitForRequest(reqId, {
    protocol_id: "P4a_sham_transfer_clean_o2",
    observable_name: "o2_rate_geom_nmol_s_cm2",
    observable_unit: "nmol s^-1 cm^-2",
    observable_value: 5.15,
    baseline_value: 5.2,
    uncertainty: 0.45,
    control_passed: true,
    operating_conditions: { transfer_to_clean: true, conditioning_time_s: 3600 },
  });
  await orchMan.invokeResume({ uploaded: true });

  const qMan = deriveScientificQuestionState({
    campaign: dbMan.getCampaign(cfgMan.campaign_id)!,
    hypotheses: dbMan.getLatestHypotheses(cfgMan.campaign_id),
    evidence: dbMan.listEvidence(cfgMan.campaign_id),
    requests: dbMan.listExperimentRequests(cfgMan.campaign_id),
    integrations: dbMan.listIntegrationResults(cfgMan.campaign_id),
  });
  assert.equal(qMan.post_transfer_o2_resolved, true);
  assert.equal(qMan.post_transfer_contrast?.outcome, "positive_persistence");
  assert.equal(qMan.post_transfer_contrast?.design_type, "distinct_sample_between_run");
  // Verify P4a command can also build safely through blind boundary
  const shamProto = testbed.baseline_protocols.find((p) => p.protocol_id === "P4a_sham_transfer_clean_o2")!;
  assert.ok(toBlindCommand(dbMan.listExperimentRequests(cfgMan.campaign_id)[1]).protocol_id === shamProto.protocol_id);
});
