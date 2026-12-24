import { ScientificMemoryDB, SimulatorStateStore } from "./db.ts";
import { buildBlindExperimentRequest, classifyObservedOutcome, toBlindCommand } from "./engine.ts";
import { DiscoveryOrchestrator } from "./graph.ts";
import { type LLMClient } from "./llm.ts";
import { getNiFeTestbedSpec } from "./providers/ni_fe_spec.ts";
import { HIDDEN_SCENARIOS, NiFeSimulatorProvider, SCENARIO_GROUND_TRUTH } from "./providers/simulator.ts";
import {
  type BenchmarkRun,
  type EvidenceRecord,
  type LLMStandaloneDecisionResponseV2,
  LLMStandaloneDecisionV2JsonSchema,
  type MechanismAssessment,
  type MechanismTag,
  type StructuredBenchmarkConclusion,
  StructuredBenchmarkConclusionJsonSchema,
  type TestbedSpec,
  createCampaignConfig,
  newId,
  utcNowIso,
  validateJsonSchema,
} from "./schemas.ts";

export const FIXED_FACTORIAL_ORDER = [
  "P0_clean_blank_check",
  "P2_prep_fe_purified_o2",
  "P3_cond_fe_uptake_o2",
  "P4_group_b_transfer_clean_o2",
  "P5_group_d_combined_transfer_o2",
  "P7_faradaic_efficiency_prep_c",
  "P10_ecsa_ratio_after_cond_fe",
];

export const STRUCTURED_RUBRIC: Record<
  string,
  {
    required_positive: Set<MechanismTag>;
    forbidden_positive: Set<MechanismTag>;
    is_special: boolean;
  }
> = {
  S1_dominant_prep: {
    required_positive: new Set(["prep_fe_incorporation"]),
    forbidden_positive: new Set([
      "parasitic_current_proxy",
      "cell_carryover_contamination",
      "ecsa_surface_area_etching",
    ]),
    is_special: false,
  },
  S2_coexisting: {
    required_positive: new Set(["prep_fe_incorporation", "conditioning_fe_uptake"]),
    forbidden_positive: new Set([
      "parasitic_current_proxy",
      "cell_carryover_contamination",
      "ecsa_surface_area_etching",
    ]),
    is_special: false,
  },
  S3_misleading_proxy: {
    required_positive: new Set(["parasitic_current_proxy"]),
    forbidden_positive: new Set(["prep_fe_incorporation"]),
    is_special: true,
  },
  S4_carryover_artefact: {
    required_positive: new Set(["cell_carryover_contamination"]),
    forbidden_positive: new Set(["prep_fe_incorporation"]),
    is_special: true,
  },
  S5_unexpected_etching_area: {
    required_positive: new Set(["ecsa_surface_area_etching"]),
    forbidden_positive: new Set(),
    is_special: true,
  },
};

export const STANDALONE_SYSTEM_PROMPT =
  "You are an independent electrochemistry researcher solving a mechanistic question under a " +
  "strict experimental budget. At each turn, pick ONE feasible protocol_id OR set " +
  "stop_and_conclude=true and provide structured MechanismAssessment entries using exact " +
  "polarity ('supported_cause', 'coexisting_cause', 'ruled_out', or 'unresolved'). " +
  "Never invent measurements or DFT results.";

export const EVALUATOR_SYSTEM_PROMPT =
  "Convert the final campaign hypotheses and outcomes into structured MechanismAssessment entries. " +
  "Preserve negation strictly: if a hypothesis was ruled out / contradicted / stated as NOT the cause, " +
  "mark polarity='ruled_out'. Only use 'supported_cause' or 'coexisting_cause' for surviving causes.";

function roundTo(val: number, digits: number): number {
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

export function scoreStructuredConclusion(input: {
  scenarioId: string;
  conclusion: StructuredBenchmarkConclusion;
}): [boolean, boolean, boolean, boolean, number] {
  const rubric = STRUCTURED_RUBRIC[input.scenarioId];
  const required = rubric.required_positive;
  const forbidden = rubric.forbidden_positive;
  const isSpecial = rubric.is_special;

  const positives = new Set(
    input.conclusion.assessments
      .filter((a) => a.polarity === "supported_cause" || a.polarity === "coexisting_cause")
      .map((a) => a.tag)
  );
  const ruledOut = new Set(
    input.conclusion.assessments.filter((a) => a.polarity === "ruled_out").map((a) => a.tag)
  );

  const falseElimination = Array.from(required).some((t) => ruledOut.has(t));
  const allRequiredPresent = Array.from(required).every((t) => positives.has(t));
  const noExtraPositives = Array.from(positives).every((t) => required.has(t));
  const noForbiddenPositives = !Array.from(forbidden).some((t) => positives.has(t));

  const resolved =
    allRequiredPresent &&
    noExtraPositives &&
    noForbiddenPositives &&
    !falseElimination &&
    !input.conclusion.abstained_as_unresolved;
  const caughtSpecial = Boolean(isSpecial && resolved);
  const abstainedOk = Boolean(input.conclusion.abstained_as_unresolved && !resolved && !falseElimination);
  const distinctions = (resolved ? 1 : 0) + (caughtSpecial ? 1 : 0);

  return [resolved, caughtSpecial, falseElimination, abstainedOk, distinctions];
}

export function runFixedDesignBaseline(input: {
  scenarioId: string;
  testbed: TestbedSpec;
  costBudget?: number;
  timeBudgetHr?: number;
  seed?: number;
}): BenchmarkRun {
  const { scenarioId, testbed, costBudget = 12.0, timeBudgetHr = 16.0, seed = 42 } = input;
  const provider = new NiFeSimulatorProvider(scenarioId, seed);
  const protoMap = new Map(testbed.baseline_protocols.map((p) => [p.protocol_id, p]));
  const gt = SCENARIO_GROUND_TRUTH[scenarioId];

  let remCost = costBudget;
  let remTime = timeBudgetHr;
  const byProto = new Map<string, EvidenceRecord>();
  let runOrder = 1;

  for (const pid of FIXED_FACTORIAL_ORDER) {
    const proto = protoMap.get(pid);
    if (!proto) continue;
    if (proto.expected_cost > remCost || proto.expected_duration_hr > remTime) continue;

    const req = buildBlindExperimentRequest({
      campaignId: `fixed_${scenarioId}`,
      cycleNumber: runOrder,
      protocol: proto,
      runOrder,
      rankingJustification: "Fixed pre-scheduled experimental sequence.",
      approvalStatus: "approved",
    });
    const ev = provider.execute(toBlindCommand(req));
    byProto.set(pid, ev);
    remCost -= proto.expected_cost;
    remTime -= proto.expected_duration_hr;
    runOrder += 1;
  }

  const assessments: MechanismAssessment[] = [];
  const p2 = byProto.get("P2_prep_fe_purified_o2");
  const p4 = byProto.get("P4_group_b_transfer_clean_o2");
  const p5 = byProto.get("P5_group_d_combined_transfer_o2");
  const p7 = byProto.get("P7_faradaic_efficiency_prep_c");
  const p10 = byProto.get("P10_ecsa_ratio_after_cond_fe");

  const cHigh = Boolean(p2 && classifyObservedOutcome(p2, 2.5)[0] === "higher");
  const bHigh = Boolean(p4 && classifyObservedOutcome(p4, 2.5)[0] === "higher");
  const dBeatsBoth = Boolean(
    p5 &&
      p2 &&
      p4 &&
      (p5.observable_value ?? 0.0) > Math.max(p2.observable_value ?? 0.0, p4.observable_value ?? 0.0) + 2.5
  );

  if (Array.from(byProto.values()).some((ev) => ev.control_passed === false)) {
    assessments.push({
      tag: "cell_carryover_contamination",
      polarity: "supported_cause",
      evidence_basis: "Blank/control failed.",
    });
  }
  if (p7 && p7.observable_value !== null && p7.observable_value < 0.7) {
    assessments.push({
      tag: "parasitic_current_proxy",
      polarity: "supported_cause",
      evidence_basis: "Low FE < 0.7.",
    });
  }
  if (p10 && p10.observable_value !== null && p10.observable_value > 1.8) {
    assessments.push({
      tag: "ecsa_surface_area_etching",
      polarity: "supported_cause",
      evidence_basis: "ECSA ratio > 1.8.",
    });
  }

  if (dBeatsBoth && cHigh && bHigh) {
    assessments.push({
      tag: "prep_fe_incorporation",
      polarity: "coexisting_cause",
      evidence_basis: "Group C & D additive.",
    });
    assessments.push({
      tag: "conditioning_fe_uptake",
      polarity: "coexisting_cause",
      evidence_basis: "Group B & D additive.",
    });
  } else if (cHigh && !bHigh) {
    assessments.push({
      tag: "prep_fe_incorporation",
      polarity: "supported_cause",
      evidence_basis: "Group C higher; B transfer flat.",
    });
  } else if (!cHigh && p2) {
    assessments.push({
      tag: "prep_fe_incorporation",
      polarity: "ruled_out",
      evidence_basis: "Group C unchanged.",
    });
  }

  const conclusion: StructuredBenchmarkConclusion = {
    assessments:
      assessments.length > 0
        ? assessments
        : [
            {
              tag: "unresolved_or_other",
              polarity: "unresolved",
              evidence_basis: "Insufficient fixed runs.",
            },
          ],
    overall_summary: "Deterministic rule-based interpretation of fixed factorial sequence.",
    abstained_as_unresolved: assessments.length === 0,
  };

  const [resolved, caught, falseElim, abstOk, dist] = scoreStructuredConclusion({
    scenarioId,
    conclusion,
  });
  const costUsed = roundTo(costBudget - remCost, 3);

  return {
    benchmark_id: newId("bmk"),
    scenario_id: scenarioId,
    strategy_name: "fixed_factorial_design",
    cost_budget: costBudget,
    time_budget_hr: timeBudgetHr,
    cost_used: costUsed,
    time_used_hr: roundTo(timeBudgetHr - remTime, 3),
    experiments_run: byProto.size,
    llm_calls_used: 0,
    resolved_correctly: resolved,
    abstained_appropriately: abstOk,
    false_elimination: falseElim,
    caught_confounder_or_unexpected: caught,
    distinctions_resolved: dist,
    distinctions_per_cost: roundTo(dist / Math.max(costUsed, 0.1), 4),
    final_surviving_hypotheses: conclusion.assessments.map((a) => `${a.tag}:${a.polarity}`),
    ground_truth_label: gt.ground_truth_label,
    notes: conclusion.overall_summary,
    timestamp_utc: utcNowIso(),
  };
}

export async function runStandaloneGeminiBaseline(input: {
  llm: LLMClient;
  scenarioId: string;
  testbed: TestbedSpec;
  scientificQuestion: string;
  costBudget?: number;
  timeBudgetHr?: number;
  maxSteps?: number;
  seed?: number;
}): Promise<BenchmarkRun> {
  const {
    llm,
    scenarioId,
    testbed,
    scientificQuestion,
    costBudget = 12.0,
    timeBudgetHr = 16.0,
    maxSteps = 7,
    seed = 42,
  } = input;

  const provider = new NiFeSimulatorProvider(scenarioId, seed);
  const protoMap = new Map(testbed.baseline_protocols.map((p) => [p.protocol_id, p]));
  const gt = SCENARIO_GROUND_TRUTH[scenarioId];

  let remCost = costBudget;
  let remTime = timeBudgetHr;
  const evLog: string[] = [];
  let experimentsRun = 0;
  let llmCalls = 0;
  let lastAssessments: MechanismAssessment[] = [];
  let abstained = false;
  let notes = "";

  for (let step = 1; step <= maxSteps; step += 1) {
    const feasible = testbed.baseline_protocols.filter(
      (p) => p.expected_cost <= remCost && p.expected_duration_hr <= remTime
    );
    if (feasible.length === 0) break;

    const prompt =
      `Question: ${scientificQuestion}\nRemaining budget: cost=${remCost.toFixed(2)}, time=${remTime.toFixed(1)}h\n` +
      `Feasible protocols:\n` +
      feasible
        .map(
          (p) =>
            `- ${p.protocol_id}: ${p.title} (obs=${p.observable_name}, cost=${p.expected_cost}, time=${p.expected_duration_hr}h)`
        )
        .join("\n") +
      `\n\nObservations so far:\n${evLog.length > 0 ? evLog.join("\n") : "None yet."}`;

    const [dto] = await llm.generateStructured<LLMStandaloneDecisionResponseV2>({
      role: "standalone_baseline",
      systemPrompt: STANDALONE_SYSTEM_PROMPT,
      userPrompt: prompt,
      schema: LLMStandaloneDecisionV2JsonSchema,
      cycleNumber: step,
    });
    validateJsonSchema(dto, LLMStandaloneDecisionV2JsonSchema);
    llmCalls += 1;
    if (dto.assessments?.length) {
      lastAssessments = dto.assessments;
    }
    notes = dto.reasoning;

    if (dto.stop_and_conclude || !dto.chosen_protocol_id || !protoMap.has(dto.chosen_protocol_id)) {
      abstained = Boolean(dto.abstain_as_unresolved);
      break;
    }

    const proto = protoMap.get(dto.chosen_protocol_id)!;
    if (proto.expected_cost > remCost || proto.expected_duration_hr > remTime) {
      break;
    }

    const req = buildBlindExperimentRequest({
      campaignId: `standalone_${scenarioId}`,
      cycleNumber: step,
      protocol: proto,
      runOrder: step,
      rankingJustification: "Standalone Gemini choice.",
      approvalStatus: "approved",
    });
    const ev = provider.execute(toBlindCommand(req));
    experimentsRun += 1;
    remCost -= proto.expected_cost;
    remTime -= proto.expected_duration_hr;
    evLog.push(
      `run#${step} ${proto.protocol_id}: ${ev.observable_name}=${String(ev.observable_value)} ` +
        `${ev.observable_unit} (base=${String(ev.baseline_value)}, ctrl=${String(ev.control_passed)}, flags=${JSON.stringify(ev.quality_flags)})`
    );
  }

  const conclusion: StructuredBenchmarkConclusion = {
    assessments: lastAssessments,
    overall_summary: notes,
    abstained_as_unresolved: abstained,
  };
  const [resolved, caught, falseElim, abstOk, dist] = scoreStructuredConclusion({
    scenarioId,
    conclusion,
  });
  const costUsed = roundTo(costBudget - remCost, 3);

  return {
    benchmark_id: newId("bmk"),
    scenario_id: scenarioId,
    strategy_name: "standalone_gemini",
    cost_budget: costBudget,
    time_budget_hr: timeBudgetHr,
    cost_used: costUsed,
    time_used_hr: roundTo(timeBudgetHr - remTime, 3),
    experiments_run: experimentsRun,
    llm_calls_used: llmCalls,
    resolved_correctly: resolved,
    abstained_appropriately: abstOk,
    false_elimination: falseElim,
    caught_confounder_or_unexpected: caught,
    distinctions_resolved: dist,
    distinctions_per_cost: roundTo(dist / Math.max(costUsed, 0.1), 4),
    final_surviving_hypotheses: lastAssessments.map((a) => `${a.tag}:${a.polarity}`),
    ground_truth_label: gt.ground_truth_label,
    notes,
    timestamp_utc: utcNowIso(),
  };
}

export async function runOrchestratorBenchmark(input: {
  llm: LLMClient;
  db: ScientificMemoryDB;
  scenarioId: string;
  testbed: TestbedSpec;
  scientificQuestion: string;
  costBudget?: number;
  timeBudgetHr?: number;
  maxCycles?: number;
  seed?: number;
}): Promise<BenchmarkRun> {
  const {
    llm,
    db,
    scenarioId,
    testbed,
    scientificQuestion,
    costBudget = 12.0,
    timeBudgetHr = 16.0,
    maxCycles = 7,
    seed = 42,
  } = input;

  const cfg = createCampaignConfig({
    scientific_question: scientificQuestion,
    testbed_id: testbed.testbed_id,
    provider_type: "simulator",
    scenario_id: scenarioId,
    model_id: llm.model_id,
    total_cost_budget: costBudget,
    total_time_budget_hr: timeBudgetHr,
    remaining_cost_budget: costBudget,
    remaining_time_budget_hr: timeBudgetHr,
    max_cycles: maxCycles,
  });
  db.createCampaign(cfg);

  const store = new SimulatorStateStore();
  const provider = new NiFeSimulatorProvider(scenarioId, seed, {
    stateStore: store,
    campaignId: cfg.campaign_id,
  });
  const orch = new DiscoveryOrchestrator({
    db,
    llm,
    testbed,
    provider,
    campaignId: cfg.campaign_id,
    autoApprove: true,
  });
  await orch.invokeStart();
  store.close();

  const finalCfg = db.getCampaign(cfg.campaign_id) ?? cfg;
  const hyps = db.getLatestHypotheses(cfg.campaign_id);
  const evList = db.listEvidence(cfg.campaign_id);
  const gt = SCENARIO_GROUND_TRUTH[scenarioId];

  const evalPrompt =
    `Campaign status: ${finalCfg.status}\nSummary: ${finalCfg.resolution_summary}\n` +
    `Final hypotheses:\n` +
    hyps
      .map(
        (h) =>
          `- ${h.hypothesis_id} [status=${h.status}, sup=${h.support_count}, con=${h.contradiction_count}]: ${h.statement}`
      )
      .join("\n");

  const [conclusion] = await llm.generateStructured<StructuredBenchmarkConclusion>({
    role: "benchmark_evaluator",
    systemPrompt: EVALUATOR_SYSTEM_PROMPT,
    userPrompt: evalPrompt,
    schema: StructuredBenchmarkConclusionJsonSchema,
    campaignId: cfg.campaign_id,
    cycleNumber: 999,
  });
  validateJsonSchema(conclusion, StructuredBenchmarkConclusionJsonSchema);

  const [resolved, caught, falseElim, abstOk, dist] = scoreStructuredConclusion({
    scenarioId,
    conclusion,
  });
  const costUsed = roundTo(costBudget - finalCfg.remaining_cost_budget, 3);

  return {
    benchmark_id: newId("bmk"),
    scenario_id: scenarioId,
    strategy_name: "six_layer_orchestrator",
    cost_budget: costBudget,
    time_budget_hr: timeBudgetHr,
    cost_used: costUsed,
    time_used_hr: roundTo(timeBudgetHr - finalCfg.remaining_time_budget_hr, 3),
    experiments_run: evList.length,
    llm_calls_used: db.countLlmCalls(cfg.campaign_id),
    resolved_correctly: resolved,
    abstained_appropriately: abstOk,
    false_elimination: falseElim,
    caught_confounder_or_unexpected: caught,
    distinctions_resolved: dist,
    distinctions_per_cost: roundTo(dist / Math.max(costUsed, 0.1), 4),
    final_surviving_hypotheses: (conclusion.assessments ?? []).map((a) => `${a.tag}:${a.polarity}`),
    ground_truth_label: gt.ground_truth_label,
    notes: finalCfg.resolution_summary,
    timestamp_utc: utcNowIso(),
  };
}

export async function runBenchmarkSuite(input: {
  db: ScientificMemoryDB;
  llm?: LLMClient | null;
  scenarios?: string[];
  costBudget?: number;
  timeBudgetHr?: number;
  seed?: number;
}): Promise<BenchmarkRun[]> {
  const {
    db,
    llm = null,
    scenarios,
    costBudget = 12.0,
    timeBudgetHr = 16.0,
    seed = 42,
  } = input;

  const testbed = getNiFeTestbedSpec();
  const question =
    "Why does Fe enhance apparent oxygen evolution performance of nickel-based electrodes, " +
    "and does the advantage survive transfer to purified low-Fe electrolyte?";
  const selected = scenarios && scenarios.length > 0 ? scenarios : Object.keys(HIDDEN_SCENARIOS);
  const allRuns: BenchmarkRun[] = [];

  for (const sid of selected) {
    const rFixed = runFixedDesignBaseline({
      scenarioId: sid,
      testbed,
      costBudget,
      timeBudgetHr,
      seed,
    });
    db.saveBenchmarkRun(rFixed);
    allRuns.push(rFixed);

    if (llm) {
      const rSolo = await runStandaloneGeminiBaseline({
        llm,
        scenarioId: sid,
        testbed,
        scientificQuestion: question,
        costBudget,
        timeBudgetHr,
        seed,
      });
      db.saveBenchmarkRun(rSolo);
      allRuns.push(rSolo);

      const rOrch = await runOrchestratorBenchmark({
        llm,
        db,
        scenarioId: sid,
        testbed,
        scientificQuestion: question,
        costBudget,
        timeBudgetHr,
        seed,
      });
      db.saveBenchmarkRun(rOrch);
      allRuns.push(rOrch);
    }
  }

  return allRuns;
}
