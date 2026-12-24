import test from "node:test";
import assert from "node:assert/strict";

import {
  FIXED_FACTORIAL_ORDER,
  runFixedDesignBaseline,
  scoreStructuredConclusion,
} from "../src/server/benchmarks.ts";
import { ScientificMemoryDB, SimulatorStateStore } from "../src/server/db.ts";
import {
  buildBlindExperimentRequest,
  classifyObservedOutcome,
  enforceScientificStatusRules,
  groupEquivalenceClasses,
  integrateEvidenceDeterministic,
  rankCandidateExperiments,
  toBlindCommand,
} from "../src/server/engine.ts";
import { DiscoveryOrchestrator } from "../src/server/graph.ts";
import { type LLMCallMeta, type LLMClient, extractDocumentCached } from "../src/server/llm.ts";
import { ManualEvidencePendingError, validateBlindCommand } from "../src/server/providers/base.ts";
import { getNiFeTestbedSpec } from "../src/server/providers/ni_fe_spec.ts";
import {
  HistoricalReplayProvider,
  ManualUploadProvider,
  parseEvidenceCsvOrJson,
} from "../src/server/providers/replay_manual.ts";
import { HIDDEN_SCENARIOS, NiFeSimulatorProvider } from "../src/server/providers/simulator.ts";
import {
  type EvidenceRecord,
  type FrozenPrediction,
  type HypothesisRecord,
  type IntegrationResult,
  type StructuredBenchmarkConclusion,
  createCampaignConfig,
  createEvidenceRecord,
  createFrozenPrediction,
  createHypothesisRecord,
} from "../src/server/schemas.ts";

class ScriptedTestLLM implements LLMClient {
  readonly model_id = "offline-test-double";
  readonly calls: string[] = [];

  async generateStructured<T>(params: {
    role: string;
    systemPrompt: string;
    userPrompt: string;
    schema: Record<string, unknown>;
    campaignId?: string | null;
    cycleNumber?: number;
  }): Promise<[T, LLMCallMeta]> {
    this.calls.push(params.role);
    const meta: LLMCallMeta = {
      model_id: this.model_id,
      prompt_hash: `test_${params.role}_${params.cycleNumber ?? 0}`,
      input_tokens: 100,
      output_tokens: 50,
      latency_ms: 5,
    };

    if (params.role === "evidence_extraction") {
      return [
        {
          claims: [
            {
              claim: "Sample Fe carryover followed a cleaner failure.",
              source_quote_or_locator: "test_doc:p1",
              conditions: "Alkaline OER",
              observable_and_units: "mA cm^-2",
              uncertainty: "not reported",
              limitation: "No gas quantification",
              is_negative_result: true,
            },
          ],
          missing_metadata_warnings: ["Missing ICP-MS blank."],
        } as T,
        meta,
      ];
    }

    if (params.role === "hypothesis_generation") {
      return [
        {
          hypotheses: [
            {
              hypothesis_id: "H1_prep",
              statement: "Preparation-stage Fe incorporation dominates activity.",
              kind: "physical_mechanism",
              assumptions: ["Bulk Fe stays active after clean transfer"],
              falsifiers: ["No activity gain for Group C"],
              coexists_with: [],
              rationale: "Nominal synthesis hypothesis.",
            },
            {
              hypothesis_id: "H2_prep_dup",
              statement: "Synthesis-loaded Fe drives retained catalytic sites.",
              kind: "physical_mechanism",
              assumptions: ["Equivalent observable behavior to H1"],
              falsifiers: ["No gain on Group C"],
              coexists_with: [],
              rationale: "Paraphrased duplicate for equivalence-group test.",
            },
            {
              hypothesis_id: "H3_carryover",
              statement: "Cell Fe carryover contamination causes apparent Ni activity.",
              kind: "artefact",
              assumptions: ["Dirty cell retains Fe"],
              falsifiers: ["Clean cell shows identical jump"],
              coexists_with: [],
              rationale: "Confounder check.",
            },
          ],
          open_questions: ["Does clean blank pass?"],
        } as T,
        meta,
      ];
    }

    if (params.role === "adversarial_critic") {
      return [
        {
          additional_hypotheses: [],
          potential_confounders: ["Residual cell Fe carryover"],
          missing_controls: ["acid_cleaned_cell_log"],
          measurement_limitations: ["Geometric O2 mixes intrinsic activity and ECSA"],
          suggested_protocol_gap: "Need ECSA ratio if geometric O2 diverges from XPS.",
        } as T,
        meta,
      ];
    }

    if (params.role === "prediction_matrix" || params.role === "reprediction_modified") {
      const cells: Array<{
        hypothesis_id: string;
        protocol_id: string;
        expected_outcome: string;
        reasoning: string;
      }> = [];
      for (const pid of [
        "P0_clean_blank_check",
        "P2_prep_fe_purified_o2",
        "P4_group_b_transfer_clean_o2",
        "P6_group_a_working_cell_audit",
        "P10_ecsa_ratio_after_cond_fe",
      ]) {
        if (!params.userPrompt.includes(pid)) continue;
        if (pid === "P2_prep_fe_purified_o2") {
          cells.push({
            hypothesis_id: "H1_prep",
            protocol_id: pid,
            expected_outcome: "higher",
            reasoning: "Prep Fe boosts O2.",
          });
          cells.push({
            hypothesis_id: "H2_prep_dup",
            protocol_id: pid,
            expected_outcome: "higher",
            reasoning: "Same signature.",
          });
          cells.push({
            hypothesis_id: "H3_carryover",
            protocol_id: pid,
            expected_outcome: "mixed_or_drift",
            reasoning: "Depends on cell.",
          });
          cells.push({
            hypothesis_id: "H4_new_etch",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "Needs electrolyte Fe.",
          });
        } else if (pid === "P10_ecsa_ratio_after_cond_fe") {
          cells.push({
            hypothesis_id: "H1_prep",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No area change.",
          });
          cells.push({
            hypothesis_id: "H2_prep_dup",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No area change.",
          });
          cells.push({
            hypothesis_id: "H3_carryover",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No area change.",
          });
          cells.push({
            hypothesis_id: "H4_new_etch",
            protocol_id: pid,
            expected_outcome: "higher",
            reasoning: "Etching expands ECSA.",
          });
        } else if (pid === "P6_group_a_working_cell_audit") {
          cells.push({
            hypothesis_id: "H1_prep",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "Bare Ni inactive.",
          });
          cells.push({
            hypothesis_id: "H2_prep_dup",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "Bare Ni inactive.",
          });
          cells.push({
            hypothesis_id: "H3_carryover",
            protocol_id: pid,
            expected_outcome: "higher",
            reasoning: "Dirty cell activates Ni.",
          });
          cells.push({
            hypothesis_id: "H4_new_etch",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No Fe spike.",
          });
        } else {
          cells.push({
            hypothesis_id: "H1_prep",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No prep Fe.",
          });
          cells.push({
            hypothesis_id: "H2_prep_dup",
            protocol_id: pid,
            expected_outcome: "unchanged",
            reasoning: "No prep Fe.",
          });
          cells.push({
            hypothesis_id: "H3_carryover",
            protocol_id: pid,
            expected_outcome: "mixed_or_drift",
            reasoning: "Cell dependent.",
          });
          cells.push({
            hypothesis_id: "H4_new_etch",
            protocol_id: pid,
            expected_outcome: "higher",
            reasoning: "Fe exposure etches.",
          });
        }
      }
      return [{ predictions: cells, ambiguity_notes: [] } as T, meta];
    }

    if (params.role === "sequential_refinement") {
      return [
        {
          revisions: [
            {
              hypothesis_id: "H1_prep",
              new_status: "falsified",
              updated_statement: "Preparation-stage Fe incorporation dominates activity.",
              updated_assumptions: ["Refuted by Group C observation"],
              updated_falsifiers: ["No gain for Group C"],
              revision_rationale: "Contradicted by pre-registered observation.",
            },
          ],
          new_hypotheses: [
            {
              hypothesis_id: "H4_new_etch",
              statement: "Fe-assisted etching expands ECSA/surface area without intrinsic promotion.",
              kind: "unexpected_alternative",
              assumptions: ["Etching increases capacitance"],
              falsifiers: ["ECSA ratio remains ~1.0"],
              coexists_with: [],
              rationale: "Proposed dynamically after initial hypotheses failed.",
            },
          ],
          interpretation_summary:
            "Falsified H1_prep; dynamically added unexpected etching explanation H4_new_etch.",
          unresolved_uncertainties: ["ECSA ratio not yet measured."],
          recommend_abstention: false,
          abstention_reason: "",
        } as T,
        meta,
      ];
    }

    throw new Error(`Unexpected role in ScriptedTestLLM: ${params.role}`);
  }
}

test("mass conservation across all hidden scenarios and protocols", () => {
  const testbed = getNiFeTestbedSpec();
  const protoMap = new Map(testbed.baseline_protocols.map((p) => [p.protocol_id, p]));
  const protocolIds = [
    "P0_clean_blank_check",
    "P2_prep_fe_purified_o2",
    "P4_group_b_transfer_clean_o2",
    "P5_group_d_combined_transfer_o2",
  ];
  for (const sid of Object.keys(HIDDEN_SCENARIOS)) {
    const sim = new NiFeSimulatorProvider(sid, 123);
    protocolIds.forEach((pid, i) => {
      const idx = i + 1;
      const req = buildBlindExperimentRequest({
        campaignId: "c_mass",
        cycleNumber: idx,
        protocol: protoMap.get(pid)!,
        runOrder: idx,
        rankingJustification: "Conservation check",
      });
      const ev = sim.execute(toBlindCommand(req));
      const err = Number(ev.raw_metadata.ode_mass_balance_error_mol);
      assert.ok(err < 1e-12, `Mass conservation failed in ${sid}/${pid}: err=${err}`);
    });
  }
});

test("hidden scenarios produce expected physical signatures", () => {
  const testbed = getNiFeTestbedSpec();
  const pm = new Map(testbed.baseline_protocols.map((p) => [p.protocol_id, p]));

  const runOne = (
    sid: string,
    pid: string,
    ro = 1,
    sim?: NiFeSimulatorProvider
  ): EvidenceRecord => {
    const provider = sim ?? new NiFeSimulatorProvider(sid, 7);
    const req = buildBlindExperimentRequest({
      campaignId: `sig_${sid}`,
      cycleNumber: ro,
      protocol: pm.get(pid)!,
      runOrder: ro,
      rankingJustification: "Signature test",
    });
    return provider.execute(toBlindCommand(req));
  };

  // S1: Prep dominant
  const s1c = runOne("S1_dominant_prep", "P2_prep_fe_purified_o2");
  const s1b = runOne("S1_dominant_prep", "P4_group_b_transfer_clean_o2");
  assert.ok(s1c.observable_value !== null && s1c.observable_value > 12.0);
  assert.ok(s1b.observable_value !== null && s1b.observable_value < 8.5);

  // S2: Coexisting (combined D beats single C and single B)
  const s2c = runOne("S2_coexisting", "P2_prep_fe_purified_o2");
  const s2b = runOne("S2_coexisting", "P4_group_b_transfer_clean_o2");
  const s2d = runOne("S2_coexisting", "P5_group_d_combined_transfer_o2");
  assert.ok((s2c.observable_value ?? 0) > 10.0 && (s2b.observable_value ?? 0) > 10.0);
  assert.ok(
    (s2d.observable_value ?? 0) > (s2c.observable_value ?? 0) &&
      (s2d.observable_value ?? 0) > (s2b.observable_value ?? 0)
  );

  // S3: Misleading raw current proxy vs true O2 & FE
  const s3cur = runOne("S3_misleading_proxy", "P1_lowfe_screen_current");
  const s3o2 = runOne("S3_misleading_proxy", "P2_prep_fe_purified_o2");
  const s3fe = runOne("S3_misleading_proxy", "P7_faradaic_efficiency_prep_c");
  assert.ok((s3cur.observable_value ?? 0) > 8.0);
  assert.ok((s3o2.observable_value ?? 99) < 8.5);
  assert.ok((s3fe.observable_value ?? 99) < 0.45);

  // S4: Dirty working cell carryover artefact vs clean reference cell
  const sim4 = new NiFeSimulatorProvider("S4_carryover_artefact", 7);
  const s4dirty = runOne("S4_carryover_artefact", "P6_group_a_working_cell_audit", 1, sim4);
  const s4clean = runOne("S4_carryover_artefact", "P0_clean_blank_check", 2, sim4);
  assert.ok((s4dirty.observable_value ?? 0) > 10.0 && s4dirty.control_passed === false);
  assert.ok((s4clean.observable_value ?? 99) < 8.5 && s4clean.control_passed === true);

  // S5: Unexpected Fe-assisted etching expands ECSA while intrinsic activity stays flat
  const s5o2 = runOne("S5_unexpected_etching_area", "P4_group_b_transfer_clean_o2");
  const s5ecsa = runOne("S5_unexpected_etching_area", "P10_ecsa_ratio_after_cond_fe");
  const s5norm = runOne("S5_unexpected_etching_area", "P11_ecsa_normalized_o2_after_transfer");
  assert.ok((s5o2.observable_value ?? 0) > 12.0);
  assert.ok((s5ecsa.observable_value ?? 0) > 2.2);
  assert.ok((s5norm.observable_value ?? 99) < 8.5);
});

test("blinding guard blocks information leakage and non-projected requests", () => {
  const testbed = getNiFeTestbedSpec();
  const req = buildBlindExperimentRequest({
    campaignId: "c_blind",
    cycleNumber: 1,
    protocol: testbed.baseline_protocols[1],
    runOrder: 1,
    rankingJustification: "Separates H1 vs H3",
    overrideParams: { hypotheses: ["H1"] },
  });
  assert.throws(
    () => validateBlindCommand(req as unknown as ReturnType<typeof toBlindCommand>),
    TypeError
  );
  assert.throws(() => validateBlindCommand(toBlindCommand(req)), /Blinding violation/);

  const reqClean = buildBlindExperimentRequest({
    campaignId: "c",
    cycleNumber: 1,
    protocol: testbed.baseline_protocols[1],
    runOrder: 1,
    rankingJustification: "Separates H1 vs H3",
  });
  const cmd = toBlindCommand(reqClean);
  assert.equal("ranking_justification" in cmd, false);
  const badCmd = {
    ...cmd,
    intervention_params: { nested: { expected_outcome: "higher" } },
  };
  assert.throws(() => validateBlindCommand(badCmd), /Blinding violation/);
});

test("duplicate execution guard and atomic execution accounting", () => {
  const db = new ScientificMemoryDB();
  const cfg = createCampaignConfig({
    scientific_question: "Q",
    testbed_id: "ni_fe_oer_provisional_v1",
    provider_type: "simulator",
    scenario_id: "S1_dominant_prep",
    model_id: "test",
    total_cost_budget: 10.0,
    total_time_budget_hr: 10.0,
    remaining_cost_budget: 10.0,
    remaining_time_budget_hr: 10.0,
  });
  db.createCampaign(cfg);
  const proto = getNiFeTestbedSpec().baseline_protocols[0];
  const req = buildBlindExperimentRequest({
    campaignId: cfg.campaign_id,
    cycleNumber: 1,
    protocol: proto,
    runOrder: 1,
    rankingJustification: "idem test",
    approvalStatus: "approved",
  });
  db.saveExperimentRequest(req);
  const sim = new NiFeSimulatorProvider("S1_dominant_prep", 42);
  const ev = sim.execute(toBlindCommand(req));

  assert.equal(db.claimExperimentExecution(cfg.campaign_id, req.request_id), true);
  assert.equal(db.claimExperimentExecution(cfg.campaign_id, req.request_id), false);

  db.recordExecution(req, ev);
  db.recordExecution(req, ev);
  assert.equal(db.listEvidence(cfg.campaign_id).length, 1);
  assert.ok(
    Math.abs((db.getCampaign(cfg.campaign_id)?.remaining_cost_budget ?? 0) - (10.0 - proto.expected_cost)) < 1e-9
  );
  assert.equal(db.getExperimentRequest(req.request_id)?.approval_status, "executed");
  db.close();
});

test("missing, incompatible, contradictory, failed control, and LOD censoring semantics", () => {
  const hMech: HypothesisRecord = createHypothesisRecord({
    hypothesis_id: "H_m",
    campaign_id: "c",
    version: 1,
    cycle_created: 1,
    cycle_updated: 1,
    statement: "Intrinsic mechanism",
    kind: "physical_mechanism",
  });
  const hArt: HypothesisRecord = createHypothesisRecord({
    hypothesis_id: "H_a",
    campaign_id: "c",
    version: 1,
    cycle_created: 1,
    cycle_updated: 1,
    statement: "Cell artefact",
    kind: "artefact",
  });
  const preds: FrozenPrediction[] = [
    createFrozenPrediction({
      campaign_id: "c",
      cycle_number: 1,
      request_id: "r",
      protocol_id: "p",
      hypothesis_id: "H_m",
      hypothesis_version: 1,
      observable_name: "o2",
      expected_outcome: "higher",
      baseline_reference_value: 5.0,
      decision_delta: 2.5,
      reasoning: "x",
    }),
    createFrozenPrediction({
      campaign_id: "c",
      cycle_number: 1,
      request_id: "r",
      protocol_id: "p",
      hypothesis_id: "H_a",
      hypothesis_version: 1,
      observable_name: "o2",
      expected_outcome: "unchanged",
      baseline_reference_value: 5.0,
      decision_delta: 2.5,
      reasoning: "x",
    }),
  ];
  const hmap = { H_m: hMech, H_a: hArt };

  const evMissing = createEvidenceRecord({
    campaign_id: "c",
    request_id: "r",
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "lab",
    sample_id: "s",
    batch_id: "b",
    cell_id: "c1",
    run_order: 1,
    observable_name: "o2",
    observable_value: null,
    observable_unit: "",
    baseline_value: 5.0,
    uncertainty: 0.5,
  });
  const resM = integrateEvidenceDeterministic({
    campaignId: "c",
    cycleNumber: 1,
    evidence: evMissing,
    frozenPredictions: preds,
    hypothesesById: hmap,
  });
  assert.ok(resM.every((r) => r.verdict === "inconclusive"));

  const evMismatch = { ...evMissing, observable_name: "ecsa_ratio", observable_value: 2.0 };
  const resX = integrateEvidenceDeterministic({
    campaignId: "c",
    cycleNumber: 1,
    evidence: evMismatch,
    frozenPredictions: preds,
    hypothesesById: hmap,
  });
  assert.ok(resX.every((r) => r.verdict === "incompatible"));

  const evFlat = { ...evMissing, observable_value: 5.1, uncertainty: 0.4 };
  const resF = integrateEvidenceDeterministic({
    campaignId: "c",
    cycleNumber: 1,
    evidence: evFlat,
    frozenPredictions: preds,
    hypothesesById: hmap,
  });
  assert.deepEqual(
    Object.fromEntries(resF.map((r) => [r.hypothesis_id, r.verdict])),
    { H_m: "contradicted", H_a: "supported" }
  );

  const evCtrl = { ...evMissing, observable_value: 15.0, control_passed: false };
  const resC = integrateEvidenceDeterministic({
    campaignId: "c",
    cycleNumber: 1,
    evidence: evCtrl,
    frozenPredictions: preds,
    hypothesesById: hmap,
  });
  assert.deepEqual(
    Object.fromEntries(resC.map((r) => [r.hypothesis_id, r.verdict])),
    { H_m: "inconclusive", H_a: "contradicted" }
  );

  // Left-censored LOD: baseline=10, lod=1 -> lower with null delta
  const evLod = createEvidenceRecord({
    campaign_id: "c",
    request_id: "r",
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "lab",
    sample_id: "s",
    batch_id: "b",
    cell_id: "c1",
    run_order: 1,
    observable_name: "o2_rate_geom_nmol_s_cm2",
    observable_value: 0.0,
    observable_unit: "nmol s^-1 cm^-2",
    baseline_value: 10.0,
    uncertainty: 0.2,
    detection_limit: 1.0,
    below_lod: true,
    non_negative_observable: true,
  });
  const [lodOutcome, lodDelta] = classifyObservedOutcome(evLod, 2.5);
  assert.equal(lodOutcome, "lower");
  assert.equal(lodDelta, null);
});

test("missing uncertainty never fabricated and replay rejects protocol/metadata mismatches", () => {
  const testbed = getNiFeTestbedSpec();
  const proto = testbed.baseline_protocols[1];
  const cmd = toBlindCommand(
    buildBlindExperimentRequest({
      campaignId: "c",
      cycleNumber: 1,
      protocol: proto,
      runOrder: 1,
      rankingJustification: "j",
    })
  );
  const manual = new ManualUploadProvider();
  manual.submitForRequest(cmd.request_id, {
    protocol_id: cmd.protocol_id,
    observable_value: 15.0,
    baseline_value: 5.0,
  });
  const ev = manual.execute(cmd);
  assert.equal(ev.uncertainty, null);
  assert.ok(ev.quality_flags.includes("missing_uncertainty"));
  assert.equal(classifyObservedOutcome(ev, 2.5)[0], "unobservable");

  const p2 = testbed.baseline_protocols.find((p) => p.protocol_id === "P2_prep_fe_purified_o2")!;
  const cmd2 = toBlindCommand(
    buildBlindExperimentRequest({
      campaignId: "c",
      cycleNumber: 1,
      protocol: p2,
      runOrder: 1,
      rankingJustification: "j",
    })
  );
  const replayMiss = new HistoricalReplayProvider(
    [
      {
        protocol_id: "P3_cond_fe_uptake_o2",
        observable_name: p2.observable_name,
        observable_value: 25.0,
        uncertainty: 0.5,
      },
    ],
    "mismatch.json"
  );
  const evMiss = replayMiss.execute(cmd2);
  assert.equal(evMiss.observable_value, null);
  assert.ok(evMiss.quality_flags.includes("missing_in_replay_dataset"));

  const replayCond = new HistoricalReplayProvider(
    [
      {
        protocol_id: "P2_prep_fe_purified_o2",
        observable_name: p2.observable_name,
        observable_value: 25.0,
        uncertainty: 0.5,
        operating_conditions: { prep_fe_frac: 0.4 },
      },
    ],
    "cond_mismatch.json"
  );
  const evCond = replayCond.execute(cmd2);
  assert.equal(evCond.operating_conditions.prep_fe_frac, 0.4);
  assert.ok(evCond.quality_flags.includes("operating_condition_mismatch"));

  // Missing unit/observable_name metadata -> incompatible
  const evMetaMissing = new HistoricalReplayProvider([
    {
      protocol_id: p2.protocol_id,
      observable_value: 25.0,
      uncertainty: 0.2,
      baseline_value: 5.2,
    },
  ]).execute(cmd2);
  assert.equal(evMetaMissing.observable_unit, "not_reported");
  assert.ok(evMetaMissing.quality_flags.includes("missing_observation_metadata"));

  // CSV RFC-4180 parsing
  const csvParsed = parseEvidenceCsvOrJson(
    'protocol_id,observable_value,quality_flags\n"P2_prep_fe_purified_o2",18.5,"a;b"\n',
    "csv"
  );
  assert.equal(csvParsed.length, 1);
  assert.equal(csvParsed[0].protocol_id, "P2_prep_fe_purified_o2");
});

test("equivalence grouping, experiment ranking, status rules, and negation-safe scoring", () => {
  const testbed = getNiFeTestbedSpec();
  const hyps = [
    createHypothesisRecord({
      hypothesis_id: "H1",
      campaign_id: "c",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "A",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H1_dup",
      campaign_id: "c",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "A paraphrased",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H2",
      campaign_id: "c",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "B",
      kind: "artefact",
    }),
  ];
  const matrix = {
    H1: { P2_prep_fe_purified_o2: "higher", P0_clean_blank_check: "unchanged" },
    H1_dup: { P2_prep_fe_purified_o2: "higher", P0_clean_blank_check: "unchanged" },
    H2: { P2_prep_fe_purified_o2: "unchanged", P0_clean_blank_check: "higher" },
  } as const;
  const groups = groupEquivalenceClasses(hyps, matrix, [
    "P2_prep_fe_purified_o2",
    "P0_clean_blank_check",
  ]);
  assert.equal(groups.length, 2);

  const [scores] = rankCandidateExperiments({
    testbed,
    activeHypotheses: hyps,
    predictionMatrix: matrix,
    remainingCost: 10.0,
    remainingTimeHr: 10.0,
    executedProtocolCounts: {},
    evidenceHistory: [],
  });
  const p2 = scores.find((s) => s.protocol_id === "P2_prep_fe_purified_o2")!;
  assert.equal(p2.equivalence_groups_separated, 1);

  // Status enforcement guards: LLM proposals and conditional forecast misses cannot falsify claims
  const [st1, , , , , note1] = enforceScientificStatusRules({
    hypothesisId: "H1",
    llmProposedStatus: "falsified",
    allIntegrations: [],
  });
  assert.equal(st1, "active");
  assert.ok(note1.includes("untested_claim"));

  const ints: IntegrationResult[] = [1, 2].map((i) => ({
    integration_id: `int_${i}`,
    campaign_id: "c",
    cycle_number: i,
    evidence_id: `e${i}`,
    request_id: `r${i}`,
    prediction_id: `p${i}`,
    hypothesis_id: "H1",
    hypothesis_version: 1,
    predicted_outcome: "higher",
    observed_outcome: "unchanged",
    observed_delta: 0.1,
    combined_uncertainty: 0.4,
    decision_delta: 2.5,
    verdict: "contradicted",
    forecast_result: "miss",
    control_status: "verified",
    explanation: "mismatch",
    timestamp_utc: new Date().toISOString(),
  }));
  const [st2, , con2, , rel2, note2] = enforceScientificStatusRules({
    hypothesisId: "H1",
    llmProposedStatus: "falsified",
    allIntegrations: ints,
  });
  assert.notEqual(st2, "falsified");
  assert.equal(st2, "active");
  assert.equal(rel2, "weakened");
  assert.equal(con2, 2);
  assert.ok(note2.includes("missing_trusted_implication_rule"));

  // Negation-safe benchmark scoring + abstention
  const negated: StructuredBenchmarkConclusion = {
    assessments: [
      {
        tag: "prep_fe_incorporation",
        polarity: "ruled_out",
        evidence_basis: "Contradicted.",
      },
    ],
    overall_summary: "Preparation-stage Fe incorporation is NOT the cause.",
    abstained_as_unresolved: false,
  };
  const [resolved, , falseElim, , dist] = scoreStructuredConclusion({
    scenarioId: "S1_dominant_prep",
    conclusion: negated,
  });
  assert.equal(resolved, false);
  assert.equal(falseElim, true);
  assert.equal(dist, 0);

  const abstainedScore = scoreStructuredConclusion({
    scenarioId: "S5_unexpected_etching_area",
    conclusion: {
      assessments: [
        { tag: "ecsa_surface_area_etching", polarity: "supported_cause", evidence_basis: "f" },
        { tag: "prep_fe_incorporation", polarity: "supported_cause", evidence_basis: "f" },
      ],
      overall_summary: "Unresolved",
      abstained_as_unresolved: true,
    },
  });
  assert.equal(abstainedScore[0], false);
  assert.equal(abstainedScore[1], false);
  assert.equal(abstainedScore[4], 0);
});

test("document extraction cache, simulator state persistence, and full orchestrator pause/modify/resume workflow", async () => {
  const db = new ScientificMemoryDB();
  const llm = new ScriptedTestLLM();
  const testbed = getNiFeTestbedSpec();

  const e1 = await extractDocumentCached({
    llm,
    db,
    sourceLocator: "doc1",
    text: "Fe carryover example.",
  });
  const e2 = await extractDocumentCached({
    llm,
    db,
    sourceLocator: "doc1",
    text: "Fe carryover example.",
  });
  assert.equal(e1.doc_sha256, e2.doc_sha256);
  assert.deepEqual(llm.calls, ["evidence_extraction"]);

  // Simulator persistence
  const store = new SimulatorStateStore();
  const s1 = new NiFeSimulatorProvider("S4_carryover_artefact", 9, {
    stateStore: store,
    campaignId: "cmp_sim_persist",
  });
  const p6 = testbed.baseline_protocols.find((p) => p.protocol_id === "P6_group_a_working_cell_audit")!;
  s1.execute(
    toBlindCommand(
      buildBlindExperimentRequest({
        campaignId: "cmp_sim_persist",
        cycleNumber: 1,
        protocol: p6,
        runOrder: 1,
        rankingJustification: "j",
      })
    )
  );
  const s2 = new NiFeSimulatorProvider("S4_carryover_artefact", 9, {
    stateStore: store,
    campaignId: "cmp_sim_persist",
  });
  assert.equal(s2.exportState().run_counter, 1);

  // Full orchestrator workflow: start -> modify (reprediction v2) -> approve -> revise (H4_new_etch added; H1_prep NOT falsified by 1 conditional miss or LLM proposal)
  const cfg = createCampaignConfig({
    scientific_question: "Test Fe OER mechanisms",
    testbed_id: testbed.testbed_id,
    provider_type: "simulator",
    scenario_id: "S5_unexpected_etching_area",
    model_id: llm.model_id,
    total_cost_budget: 10.0,
    total_time_budget_hr: 12.0,
    remaining_cost_budget: 10.0,
    remaining_time_budget_hr: 12.0,
    max_cycles: 3,
  });
  db.createCampaign(cfg);
  const sim = new NiFeSimulatorProvider("S5_unexpected_etching_area", 11);
  const orch = new DiscoveryOrchestrator({
    db,
    llm,
    testbed,
    provider: sim,
    campaignId: cfg.campaign_id,
  });

  const st1 = await orch.invokeStart();
  assert.ok(st1.pending_interrupt && st1.pending_interrupt.type === "experiment_approval");

  const st2 = await orch.invokeResume({
    action: "modify",
    protocol_id: "P2_prep_fe_purified_o2",
    override_params: {},
  });
  assert.ok(st2.pending_interrupt && st2.pending_interrupt.request.prediction_version === 2);

  const st3 = await orch.invokeResume({ action: "approve" });
  assert.ok(st3.pending_interrupt);
  const latestHyps = Object.fromEntries(
    db.getLatestHypotheses(cfg.campaign_id).map((h) => [h.hypothesis_id, h])
  );
  assert.ok("H4_new_etch" in latestHyps);
  assert.notEqual(latestHyps.H1_prep.status, "falsified");
  assert.equal(latestHyps.H1_prep.status, "unresolved");
  assert.equal(latestHyps.H1_prep.relative_support_label, "unresolved");
  assert.ok(latestHyps.H1_prep.reason_codes?.includes("missing_trusted_implication_rule"));
  assert.ok(latestHyps.H1_prep.reason_codes?.includes("control_unverified_suspends_conclusion"));
  assert.equal(db.listEvidence(cfg.campaign_id).length, 1);

  // Manual upload workflow pause/resume
  const cfgM = createCampaignConfig({
    scientific_question: "Manual provider test",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: llm.model_id,
    total_cost_budget: 10.0,
    total_time_budget_hr: 12.0,
    remaining_cost_budget: 10.0,
    remaining_time_budget_hr: 12.0,
    max_cycles: 2,
  });
  db.createCampaign(cfgM);
  const manual = new ManualUploadProvider();
  const orchM = new DiscoveryOrchestrator({
    db,
    llm,
    testbed,
    provider: manual,
    campaignId: cfgM.campaign_id,
  });
  const sm1 = await orchM.invokeStart();
  assert.equal(sm1.pending_interrupt?.type, "experiment_approval");

  const sm2 = await orchM.invokeResume({ action: "approve" });
  assert.equal(sm2.pending_interrupt?.type, "manual_evidence_required");

  // Resuming without uploading should throw ManualEvidencePendingError
  await assert.rejects(() => orchM.invokeResume({ uploaded: true }), ManualEvidencePendingError);

  const reqObj = sm2.pending_interrupt!.request;
  manual.submitForRequest(String(reqObj.request_id), {
    protocol_id: reqObj.protocol_id,
    observable_name: reqObj.observable_name,
    observable_unit: reqObj.observable_unit,
    observable_value: 5.3,
    baseline_value: 5.2,
    uncertainty: 0.4,
    control_passed: true,
    operating_conditions: reqObj.intervention_params,
  });
  const sm3 = await orchM.invokeResume({ uploaded: true });
  assert.ok(sm3.pending_interrupt);
  assert.equal(db.listEvidence(cfgM.campaign_id).length, 1);
  assert.equal(db.listEvidence(cfgM.campaign_id)[0].origin_type, "manual_upload");
  db.close();
});

test("fixed factorial baseline respects cost and time budgets", () => {
  const testbed = getNiFeTestbedSpec();
  assert.ok(FIXED_FACTORIAL_ORDER.length === 7);
  for (const sid of Object.keys(HIDDEN_SCENARIOS)) {
    const res = runFixedDesignBaseline({
      scenarioId: sid,
      testbed,
      costBudget: 6.0,
      timeBudgetHr: 8.0,
      seed: 42,
    });
    assert.ok(res.cost_used <= 6.0 + 1e-6);
    assert.ok(res.time_used_hr <= 8.0 + 1e-6);
  }
});
