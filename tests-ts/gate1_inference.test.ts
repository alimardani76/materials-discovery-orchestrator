import test from "node:test";
import assert from "node:assert/strict";

import { ScientificMemoryDB } from "../src/server/db.ts";
import {
  deriveScientificQuestionState,
  enforceScientificStatusRules,
  evaluateAdmissibleClaimUpdate,
  integrateEvidenceDeterministic,
  SYNTHETIC_CHARGE_BALANCE_RULE,
} from "../src/server/engine.ts";
import { DiscoveryOrchestrator } from "../src/server/graph.ts";
import type { LLMCallMeta, LLMClient } from "../src/server/llm.ts";
import { getNiFeTestbedSpec } from "../src/server/providers/ni_fe_spec.ts";
import { ManualUploadProvider } from "../src/server/providers/replay_manual.ts";
import {
  createCampaignConfig,
  createEvidenceRecord,
  createFrozenPrediction,
  createHypothesisRecord,
  type EvidenceRecord,
  type FrozenPrediction,
  type HypothesisRecord,
  type HypothesisStatus,
} from "../src/server/schemas.ts";

/**
 * Fallback 3-round offline fixture built from existing protocol definitions
 * and the prompt's historical fallback observations (not a full replay file).
 * All five original claims + round-2 redox claim are conditional with no
 * certified logical implication.
 */
function buildFallbackRoundObservations() {
  const testbed = getNiFeTestbedSpec();
  const p7 = testbed.baseline_protocols.find((p) => p.protocol_id === "P7_faradaic_efficiency_prep_c")!;
  const p0 = testbed.baseline_protocols.find((p) => p.protocol_id === "P0_clean_blank_check")!;
  const p10 = testbed.baseline_protocols.find((p) => p.protocol_id === "P10_ecsa_ratio_after_cond_fe")!;
  return { testbed, p7, p0, p10 };
}

async function runFallbackWorkflowWithModelStatus(
  proposedStatus: HypothesisStatus,
  options?: { abortAtEnd?: boolean; maxCycles?: number }
) {
  const { testbed, p7, p0, p10 } = buildFallbackRoundObservations();
  const db = new ScientificMemoryDB();
  const provider = new ManualUploadProvider();
  const cfg = createCampaignConfig({
    scientific_question:
      "Evaluate Fe effects on Ni OER and whether conditioning advantages persist after clean-cell transfer.",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "adversarial-replay-fixture",
    total_cost_budget: 20,
    total_time_budget_hr: 20,
    remaining_cost_budget: 20,
    remaining_time_budget_hr: 20,
    max_cycles: options?.maxCycles ?? 4,
  });
  db.createCampaign(cfg);

  const meta: LLMCallMeta = {
    model_id: "adversarial-replay-fixture",
    prompt_hash: "fallback_fixture",
    input_tokens: 10,
    output_tokens: 10,
    latency_ms: 0,
  };

  let addedRedox = false;

  const llm: LLMClient = {
    model_id: "adversarial-replay-fixture",
    async generateStructured<T>(input: Parameters<LLMClient["generateStructured"]>[0]): Promise<[T, LLMCallMeta]> {
      if (input.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H_seg",
                statement: "Fe segregates to surface active sites during preparation.",
                kind: "physical_mechanism",
                assumptions: ["Nominal Fe distribution reflects active surface state."],
                falsifiers: ["Lower O2 Faradaic efficiency on Fe-prepared film if exclusive."],
                coexists_with: ["H_intr", "H_morph", "H_trace", "H4"],
                rationale: "Initial proposal.",
              },
              {
                hypothesis_id: "H_intr",
                statement: "Intrinsic electronic promotion increases turnover frequency at Ni-Fe centers.",
                kind: "physical_mechanism",
                assumptions: ["Electronic structure shift dominates OER kinetics."],
                falsifiers: ["Unchanged intrinsic OER after normalization."],
                coexists_with: ["H_seg", "H_morph", "H_trace", "H4"],
                rationale: "Initial proposal.",
              },
              {
                hypothesis_id: "H_morph",
                statement: "Morphology or electrochemically active surface area change elevates apparent activity.",
                kind: "physical_mechanism",
                assumptions: ["Double-layer capacitance tracks active OER area."],
                falsifiers: ["No ECSA expansion accompanying apparent enhancement."],
                coexists_with: ["H_seg", "H_intr", "H_trace", "H4"],
                rationale: "Initial proposal.",
              },
              {
                hypothesis_id: "H_trace",
                statement: "Ongoing trace Fe deposition from electrolyte drives apparent enhancement.",
                kind: "physical_mechanism",
                assumptions: ["Trace dissolved Fe sustains activity only while supplied."],
                falsifiers: ["Clean-cell transfer retains full advantage without Fe."],
                coexists_with: ["H_seg", "H_intr", "H_morph", "H4"],
                rationale: "Initial proposal.",
              },
              {
                hypothesis_id: "H4",
                statement: "Partial side-current contribution reduces O2 Faradaic efficiency under preparation/conditioning.",
                kind: "confounder",
                assumptions: ["Non-OER anodic charge contributes measurably to total current."],
                falsifiers: ["Unit O2 Faradaic efficiency across conditions."],
                coexists_with: ["H_seg", "H_intr", "H_morph", "H_trace"],
                rationale: "Initial proposal.",
              },
            ],
            open_questions: ["Post-transfer O2 comparison remains unmeasured."],
          } as T,
          meta,
        ];
      }

      if (input.role === "adversarial_critic") {
        // Add subsurface redox only in round 2 if not yet added by refinement
        const addRedoxNow = input.cycleNumber === 2 && !addedRedox;
        if (addRedoxNow) addedRedox = true;
        return [
          {
            additional_hypotheses: addRedoxNow
              ? [
                  {
                    hypothesis_id: "H_redox",
                    statement: "Subsurface Ni/Fe redox transformation accounts for conditioning effects.",
                    kind: "unexpected_alternative",
                    assumptions: ["Subsurface redox alters apparent anodic charge or restructuring."],
                    falsifiers: ["Post-transfer O2 rate matches bare Ni under verified controls."],
                    coexists_with: ["H4"],
                    rationale: "Added in round 2.",
                  },
                ]
              : [],
            potential_confounders: ["Side-current contribution and unverified checks."],
            missing_controls: ["charge_balance_check", "post_transfer_o2_comparison"],
            measurement_limitations: ["ECSA ratio alone cannot measure O2 production."],
            suggested_protocol_gap: "Direct post-transfer O2 contrast missing.",
          } as T,
          meta,
        ];
      }

      if (input.role === "prediction_matrix" || input.role === "reprediction_modified") {
        const currentHyps = db.getLatestHypotheses(cfg.campaign_id);
        const idsInPrompt = [...input.userPrompt.matchAll(/^- (H\w+) \(/gm)].map((m) => m[1]);
        const targetIds = idsInPrompt.length > 0 ? idsInPrompt : currentHyps.map((h) => h.hypothesis_id);
        const pidsInPrompt = [...input.userPrompt.matchAll(/^- (P\w+):/gm)].map((m) => m[1]);
        const targetProtoMatch = input.userPrompt.match(/Protocol:\s*(P\w+)/);
        const targetPids =
          pidsInPrompt.length > 0
            ? pidsInPrompt
            : targetProtoMatch
              ? [targetProtoMatch[1]]
              : [p7.protocol_id, p0.protocol_id, p10.protocol_id];

        const predictions: Array<{
          hypothesis_id: string;
          protocol_id: string;
          expected_outcome: string;
          reasoning: string;
        }> = [];

        for (const hid of targetIds) {
          for (const pid of targetPids) {
            let expected_outcome = "unknown";
            if (pid === p7.protocol_id) {
              expected_outcome = hid === "H4" ? "lower" : "unchanged";
            } else if (pid === p0.protocol_id) {
              expected_outcome = hid === "H_redox" || hid === "H4" ? "unchanged" : "unobservable";
            } else if (pid === p10.protocol_id) {
              expected_outcome = hid === "H_redox" ? "unchanged" : hid === "H4" ? "higher" : "unobservable";
            }
            predictions.push({
              hypothesis_id: hid,
              protocol_id: pid,
              expected_outcome,
              reasoning: `Conditional fixture forecast for ${hid} on ${pid}.`,
            });
          }
        }
        return [{ predictions, ambiguity_notes: [] } as T, meta];
      }

      if (input.role === "sequential_refinement") {
        const currentHyps = db.getLatestHypotheses(cfg.campaign_id);
        const revisions = currentHyps.map((h) => {
          let new_status: HypothesisStatus = proposedStatus;
          if (input.cycleNumber === 2 && h.hypothesis_id === "H4") {
            new_status = proposedStatus === "falsified" ? "surviving" : proposedStatus;
          }
          if (input.cycleNumber === 4 && h.hypothesis_id !== "H_redox") {
            new_status = proposedStatus === "falsified" ? "surviving" : proposedStatus;
          }
          return {
            hypothesis_id: h.hypothesis_id,
            new_status,
            updated_statement: h.statement,
            updated_assumptions: h.assumptions,
            updated_falsifiers: h.falsifiers,
            revision_rationale: `Adversarial model proposal: ${new_status}.`,
          };
        });
        const new_hypotheses =
          input.cycleNumber === 2 && !addedRedox
            ? [
                {
                  hypothesis_id: "H_redox",
                  statement: "Subsurface Ni/Fe redox transformation accounts for conditioning effects.",
                  kind: "unexpected_alternative",
                  assumptions: ["Subsurface redox alters apparent anodic charge or restructuring."],
                  falsifiers: ["Post-transfer O2 rate matches bare Ni under verified controls."],
                  coexists_with: ["H4"],
                  rationale: "Added in round 2.",
                },
              ]
            : [];
        if (new_hypotheses.length > 0) addedRedox = true;

        return [
          {
            revisions,
            new_hypotheses,
            interpretation_summary: `Adversarial model summary proposing ${proposedStatus}.`,
            unresolved_uncertainties: ["Unrecorded checks remain unknown; post-transfer O2 not measured."],
            recommend_abstention: false,
            abstention_reason: "",
          } as T,
          meta,
        ];
      }

      throw new Error(`Unexpected role: ${input.role}`);
    },
  };

  const orch = new DiscoveryOrchestrator({
    db,
    llm,
    testbed,
    provider,
    campaignId: cfg.campaign_id,
  });

  // Round 1: P7 on fresh batch_1 sample_1
  let state = await orch.invokeStart();
  assert.equal(state.pending_interrupt?.type, "experiment_approval");
  if (state.pending_interrupt.request.protocol_id !== p7.protocol_id) {
    state = await orch.invokeResume({
      action: "modify",
      protocol_id: p7.protocol_id,
      override_params: {},
    });
  }
  const req1 = state.pending_interrupt!.request;
  state = await orch.invokeResume({ action: "approve" });
  assert.equal(state.pending_interrupt?.type, "manual_evidence_required");
  provider.submitForRequest(String(req1.request_id), {
    protocol_id: p7.protocol_id,
    sample_id: req1.sample_id,
    batch_id: req1.batch_id,
    cell_id: req1.cell_id,
    observable_name: p7.observable_name,
    observable_value: 0.1837,
    observable_unit: p7.observable_unit,
    baseline_value: 0.99,
    uncertainty: 0.0258,
    control_passed: null,
    operating_conditions: req1.intervention_params,
  });
  state = await orch.invokeResume({ uploaded: true });

  const afterRound1Hyps = Object.fromEntries(
    db.getLatestHypotheses(cfg.campaign_id).map((h) => [h.hypothesis_id, h])
  );

  // Round 2: P0 on fresh batch_1 sample_2
  assert.equal(state.pending_interrupt?.type, "experiment_approval");
  if (state.pending_interrupt.request.protocol_id !== p0.protocol_id) {
    state = await orch.invokeResume({
      action: "modify",
      protocol_id: p0.protocol_id,
      override_params: {},
    });
  }
  const req2 = state.pending_interrupt!.request;
  state = await orch.invokeResume({ action: "approve" });
  assert.equal(state.pending_interrupt?.type, "manual_evidence_required");
  provider.submitForRequest(String(req2.request_id), {
    protocol_id: p0.protocol_id,
    sample_id: req2.sample_id,
    batch_id: req2.batch_id,
    cell_id: req2.cell_id,
    observable_name: p0.observable_name,
    observable_value: 4.7722,
    observable_unit: p0.observable_unit,
    baseline_value: 5.2,
    uncertainty: 0.4648,
    control_passed: true,
    operating_conditions: req2.intervention_params,
  });
  state = await orch.invokeResume({ uploaded: true });

  // Round 3: P10 on fresh batch_1 sample_3
  assert.equal(state.pending_interrupt?.type, "experiment_approval");
  if (state.pending_interrupt.request.protocol_id !== p10.protocol_id) {
    state = await orch.invokeResume({
      action: "modify",
      protocol_id: p10.protocol_id,
      override_params: {},
    });
  }
  const req3 = state.pending_interrupt!.request;
  state = await orch.invokeResume({ action: "approve" });
  assert.equal(state.pending_interrupt?.type, "manual_evidence_required");
  provider.submitForRequest(String(req3.request_id), {
    protocol_id: p10.protocol_id,
    sample_id: req3.sample_id,
    batch_id: req3.batch_id,
    cell_id: req3.cell_id,
    observable_name: p10.observable_name,
    observable_value: 1.7515,
    observable_unit: p10.observable_unit,
    baseline_value: 1.0,
    uncertainty: 0.0826,
    control_passed: null,
    operating_conditions: req3.intervention_params,
  });
  state = await orch.invokeResume({ uploaded: true });

  if (options?.abortAtEnd && state.pending_interrupt) {
    state = await orch.invokeResume({ action: "abort", note: "Stop after round 3." });
  }

  const finalHyps = Object.fromEntries(
    db.getLatestHypotheses(cfg.campaign_id).map((h) => [h.hypothesis_id, h])
  );
  const integrations = db.listIntegrationResults(cfg.campaign_id);
  const finalCampaign = db.getCampaign(cfg.campaign_id)!;
  const questionState = deriveScientificQuestionState({
    campaign: finalCampaign,
    hypotheses: db.getLatestHypotheses(cfg.campaign_id),
    evidence: db.listEvidence(cfg.campaign_id),
    requests: db.listExperimentRequests(cfg.campaign_id),
    integrations,
  });
  db.close();
  return {
    state,
    afterRound1Hyps,
    finalHyps,
    integrations,
    finalCampaign,
    questionState,
  };
}

test("Gate 1 offline 3-round fallback replay: no mechanism elimination, blank neutrality, P10 structural ratio, P7 discrepancy, and invariance", async () => {
  const { p7, p0, p10 } = buildFallbackRoundObservations();
  const baseClaims: HypothesisRecord[] = [
    createHypothesisRecord({
      hypothesis_id: "H_seg",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Segregation",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H_intr",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Intrinsic promotion",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H_morph",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Morphology",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H_trace",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Ongoing trace Fe deposition",
      kind: "physical_mechanism",
    }),
    createHypothesisRecord({
      hypothesis_id: "H4",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 1,
      cycle_updated: 1,
      statement: "Partial side-current contribution",
      kind: "confounder",
    }),
    createHypothesisRecord({
      hypothesis_id: "H_redox",
      campaign_id: "c_direct",
      version: 1,
      cycle_created: 2,
      cycle_updated: 2,
      statement: "Subsurface redox",
      kind: "unexpected_alternative",
    }),
  ];
  const claimsMap = Object.fromEntries(baseClaims.map((h) => [h.hypothesis_id, h]));

  const predR1: FrozenPrediction[] = baseClaims
    .filter((h) => h.cycle_created === 1)
    .map((h) =>
      createFrozenPrediction({
        campaign_id: "c_direct",
        cycle_number: 1,
        request_id: "req_p7",
        protocol_id: p7.protocol_id,
        hypothesis_id: h.hypothesis_id,
        hypothesis_version: 1,
        observable_name: p7.observable_name,
        observable_unit: p7.observable_unit,
        baseline_reference_value: 0.99,
        expected_outcome: h.hypothesis_id === "H4" ? "lower" : "unchanged",
        decision_delta: 0.12,
        reasoning: "Conditional fixture forecast.",
      })
    );
  const ev1: EvidenceRecord = createEvidenceRecord({
    campaign_id: "c_direct",
    request_id: "req_p7",
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "fallback_r1",
    sample_id: "s1",
    batch_id: "b1",
    cell_id: "c1",
    run_order: 1,
    observable_name: p7.observable_name,
    observable_value: 0.1837,
    observable_unit: p7.observable_unit,
    baseline_value: 0.99,
    uncertainty: 0.0258,
    control_passed: null,
  });
  const intR1 = integrateEvidenceDeterministic({
    campaignId: "c_direct",
    cycleNumber: 1,
    evidence: ev1,
    frozenPredictions: predR1,
    hypothesesById: claimsMap,
  });

  const predR2: FrozenPrediction[] = ["H_redox", "H4"].map((hid) =>
    createFrozenPrediction({
      campaign_id: "c_direct",
      cycle_number: 2,
      request_id: "req_p0",
      protocol_id: p0.protocol_id,
      hypothesis_id: hid,
      hypothesis_version: 1,
      observable_name: p0.observable_name,
      observable_unit: p0.observable_unit,
      baseline_reference_value: 5.2,
      expected_outcome: "unchanged",
      decision_delta: 2.5,
      reasoning: "Conditional fixture forecast.",
    })
  );
  const ev2: EvidenceRecord = createEvidenceRecord({
    campaign_id: "c_direct",
    request_id: "req_p0",
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "fallback_r2",
    sample_id: "s2",
    batch_id: "b1",
    cell_id: "c_ref",
    run_order: 2,
    is_control: true,
    is_reference_or_blank: true,
    observable_name: p0.observable_name,
    observable_value: 4.7722,
    observable_unit: p0.observable_unit,
    baseline_value: 5.2,
    uncertainty: 0.4648,
    control_passed: true,
  });
  const intR2 = integrateEvidenceDeterministic({
    campaignId: "c_direct",
    cycleNumber: 2,
    evidence: ev2,
    frozenPredictions: predR2,
    hypothesesById: claimsMap,
  });

  const predR3: FrozenPrediction[] = ["H_redox", "H4"].map((hid) =>
    createFrozenPrediction({
      campaign_id: "c_direct",
      cycle_number: 3,
      request_id: "req_p10",
      protocol_id: p10.protocol_id,
      hypothesis_id: hid,
      hypothesis_version: 1,
      observable_name: p10.observable_name,
      observable_unit: p10.observable_unit,
      baseline_reference_value: 1.0,
      expected_outcome: hid === "H_redox" ? "unchanged" : "higher",
      decision_delta: 0.45,
      reasoning: "Conditional fixture forecast.",
    })
  );
  const ev3: EvidenceRecord = createEvidenceRecord({
    campaign_id: "c_direct",
    request_id: "req_p10",
    provider_type: "manual_upload",
    origin_type: "manual_upload",
    source_locator: "fallback_r3",
    sample_id: "s3",
    batch_id: "b1",
    cell_id: "c_xfer",
    run_order: 3,
    observable_name: p10.observable_name,
    observable_value: 1.7515,
    observable_unit: p10.observable_unit,
    baseline_value: 1.0,
    uncertainty: 0.0826,
    control_passed: null,
  });
  const intR3 = integrateEvidenceDeterministic({
    campaignId: "c_direct",
    cycleNumber: 3,
    evidence: ev3,
    frozenPredictions: predR3,
    hypothesesById: claimsMap,
  });

  const allDirectInts = [...intR1, ...intR2, ...intR3];
  for (const hid of ["H_seg", "H_intr", "H_morph", "H_trace", "H4", "H_redox"]) {
    const resActive = enforceScientificStatusRules({
      hypothesisId: hid,
      hypothesis: claimsMap[hid],
      llmProposedStatus: "active",
      allIntegrations: allDirectInts,
    });
    const resSurviving = enforceScientificStatusRules({
      hypothesisId: hid,
      hypothesis: claimsMap[hid],
      llmProposedStatus: "surviving",
      allIntegrations: allDirectInts,
    });
    const resFalsified = enforceScientificStatusRules({
      hypothesisId: hid,
      hypothesis: claimsMap[hid],
      llmProposedStatus: "falsified",
      allIntegrations: allDirectInts,
    });
    assert.equal(resActive[0], resFalsified[0]);
    assert.equal(resSurviving[0], resFalsified[0]);
    assert.notEqual(resFalsified[0], "falsified", `${hid} must NOT be falsified from conditional forecasts`);
  }

  // Passed P0 routine blank must contribute 0 relative support
  const p0OnlyUpdate = evaluateAdmissibleClaimUpdate({
    hypothesisId: "H_redox",
    hypothesis: claimsMap.H_redox,
    allIntegrations: intR2,
  });
  assert.equal(p0OnlyUpdate.support_count, 0);
  assert.ok(p0OnlyUpdate.reason_codes.includes("routine_blank_no_relative_support"));

  // P10 remains an area ratio and cannot give independent support or resolve transfer persistence
  assert.ok(intR3.every((r) => r.endpoint_role === "surface_area_ratio"));
  assert.ok(intR3.every((r) => r.contributes_relative_support === false));

  // Order reversal, renaming, and repeated dependent observation invariance
  const renameMap: Record<string, string> = {
    H_seg: "Claim_Alpha",
    H_intr: "Claim_Beta",
    H_morph: "Claim_Gamma",
    H_trace: "Claim_Delta",
    H4: "Claim_Epsilon",
    H_redox: "Claim_Zeta",
  };
  const reversedRenamedClaims = Object.fromEntries(
    baseClaims
      .slice()
      .reverse()
      .map((h) => [renameMap[h.hypothesis_id], { ...h, hypothesis_id: renameMap[h.hypothesis_id] }])
  );
  const renamedInts = allDirectInts.map((r) => ({
    ...r,
    hypothesis_id: renameMap[r.hypothesis_id],
  }));
  // Repeat a dependent P7 observation sharing the exact same dependency_key
  const repeatedDependentEv1: EvidenceRecord = {
    ...ev1,
    evidence_id: "ev_dep_duplicate",
    dependency_key: ev1.dependency_key,
  };
  const dupInts = integrateEvidenceDeterministic({
    campaignId: "c_direct",
    cycleNumber: 1,
    evidence: repeatedDependentEv1,
    frozenPredictions: predR1.map((p) => ({
      ...p,
      hypothesis_id: renameMap[p.hypothesis_id],
    })),
    hypothesesById: reversedRenamedClaims,
  });
  const renamedPlusDup = [...renamedInts, ...dupInts].reverse();

  for (const origHid of Object.keys(renameMap)) {
    const origUpd = evaluateAdmissibleClaimUpdate({
      hypothesisId: origHid,
      hypothesis: claimsMap[origHid],
      allIntegrations: allDirectInts,
    });
    const newHid = renameMap[origHid];
    const revUpd = evaluateAdmissibleClaimUpdate({
      hypothesisId: newHid,
      hypothesis: reversedRenamedClaims[newHid],
      allIntegrations: renamedPlusDup,
    });
    assert.equal(revUpd.status, origUpd.status, `Reversed/renamed/duplicate status mismatch for ${origHid}`);
    assert.equal(revUpd.relative_support_label, origUpd.relative_support_label);
    assert.equal(revUpd.support_count, origUpd.support_count);
    assert.equal(revUpd.contradiction_count, origUpd.contradiction_count);
    assert.ok(revUpd.comparison.deduplicated_observations >= (dupInts.some((d) => d.hypothesis_id === newHid) ? 1 : 0));
  }

  // Full orchestrator workflow check varying ONLY returned LLM status
  const outActive = await runFallbackWorkflowWithModelStatus("active", { maxCycles: 3, abortAtEnd: false });
  const outSurviving = await runFallbackWorkflowWithModelStatus("surviving", { maxCycles: 3, abortAtEnd: false });
  const outFalsified = await runFallbackWorkflowWithModelStatus("falsified", { maxCycles: 3, abortAtEnd: false });

  for (const hid of ["H_seg", "H_intr", "H_morph", "H_trace"]) {
    assert.notEqual(outFalsified.afterRound1Hyps[hid].status, "falsified");
    assert.equal(outFalsified.afterRound1Hyps[hid].status, outActive.afterRound1Hyps[hid].status);
  }
  for (const hid of ["H_seg", "H_intr", "H_morph", "H_trace", "H4", "H_redox"]) {
    assert.notEqual(outFalsified.finalHyps[hid].status, "falsified");
    assert.equal(outFalsified.finalHyps[hid].status, outActive.finalHyps[hid].status);
    assert.equal(outSurviving.finalHyps[hid].status, outActive.finalHyps[hid].status);
    assert.equal(
      outFalsified.finalHyps[hid].relative_support_label,
      outActive.finalHyps[hid].relative_support_label
    );
  }
  assert.deepEqual(outFalsified.state.focused_hypothesis_ids, outActive.state.focused_hypothesis_ids);
  assert.equal(outFalsified.finalCampaign.resolution_summary, outActive.finalCampaign.resolution_summary);
  assert.equal(outFalsified.questionState.post_transfer_o2_resolved, false);
  assert.ok(outFalsified.questionState.discrepancies_flagged.some((d) => d.protocol_id === p7.protocol_id));
  assert.ok(outFalsified.questionState.bounded_conclusion.toLowerCase().includes("unresolved"));
});

test("Gate 1 positive scoped-rejection test under synthetic trusted charge-balance rule vs missing recovery check and nonexclusive claim", () => {
  const { p7 } = buildFallbackRoundObservations();

  const hExclusive = createHypothesisRecord({
    hypothesis_id: "H_excl_oer",
    campaign_id: "c_pos",
    version: 1,
    cycle_created: 1,
    cycle_updated: 1,
    statement: "Exclusive OER claim: 100% of anodic charge produces O2.",
    kind: "physical_mechanism",
    exclusivity: "exclusive",
    trusted_implication_rule: SYNTHETIC_CHARGE_BALANCE_RULE,
  });
  const hNonExclusive = createHypothesisRecord({
    hypothesis_id: "H_cat_nonexcl",
    campaign_id: "c_pos",
    version: 1,
    cycle_created: 1,
    cycle_updated: 1,
    statement: "Nonexclusive Fe catalytic contribution increases O2 rate alongside possible side currents.",
    kind: "physical_mechanism",
    exclusivity: "nonexclusive",
    trusted_implication_rule: null,
  });
  const hypsMap = { H_excl_oer: hExclusive, H_cat_nonexcl: hNonExclusive };

  // Two independent replicate samples with matched interval, calibration, complete_o2_recovery, no storage/loss, and verified controls
  const replicateInts = [1, 2].flatMap((idx) => {
    const reqId = `req_cb_${idx}`;
    const preds: FrozenPrediction[] = [
      createFrozenPrediction({
        campaign_id: "c_pos",
        cycle_number: idx,
        request_id: reqId,
        protocol_id: p7.protocol_id,
        hypothesis_id: "H_excl_oer",
        hypothesis_version: 1,
        observable_name: "faradaic_efficiency",
        observable_unit: "fraction",
        baseline_reference_value: 1.0,
        expected_outcome: "unchanged",
        decision_delta: 0.05,
        exclusivity: "exclusive",
        trusted_implication_rule: SYNTHETIC_CHARGE_BALANCE_RULE,
        reasoning: "Preregistered exclusive charge balance.",
      }),
      createFrozenPrediction({
        campaign_id: "c_pos",
        cycle_number: idx,
        request_id: reqId,
        protocol_id: p7.protocol_id,
        hypothesis_id: "H_cat_nonexcl",
        hypothesis_version: 1,
        observable_name: "faradaic_efficiency",
        observable_unit: "fraction",
        baseline_reference_value: 1.0,
        expected_outcome: "lower",
        decision_delta: 0.05,
        exclusivity: "nonexclusive",
        reasoning: "Nonexclusive catalytic contribution allows lower FE.",
      }),
    ];
    const ev = createEvidenceRecord({
      campaign_id: "c_pos",
      request_id: reqId,
      provider_type: "manual_upload",
      origin_type: "manual_upload",
      source_locator: `synth_cb_${idx}`,
      sample_id: `sample_cb_${idx}`,
      batch_id: `batch_cb_${idx}`,
      cell_id: `cell_cb_${idx}`,
      run_order: idx,
      observable_name: "faradaic_efficiency",
      observable_value: 0.62,
      observable_unit: "fraction",
      baseline_value: 1.0,
      uncertainty: 0.02,
      control_passed: true,
      controls_required: [...SYNTHETIC_CHARGE_BALANCE_RULE.required_quality_checks],
      verified_checks: [...SYNTHETIC_CHARGE_BALANCE_RULE.required_quality_checks],
      verified_assumptions: [...SYNTHETIC_CHARGE_BALANCE_RULE.required_assumptions],
    });
    return integrateEvidenceDeterministic({
      campaignId: "c_pos",
      cycleNumber: idx,
      evidence: ev,
      frozenPredictions: preds,
      hypothesesById: hypsMap,
    });
  });

  // Positive scoped rejection when all checks & recovery verified
  const exclPass = evaluateAdmissibleClaimUpdate({
    hypothesisId: "H_excl_oer",
    hypothesis: hExclusive,
    allIntegrations: replicateInts,
  });
  const nonExclPass = evaluateAdmissibleClaimUpdate({
    hypothesisId: "H_cat_nonexcl",
    hypothesis: hNonExclusive,
    allIntegrations: replicateInts,
  });
  assert.equal(exclPass.status, "falsified");
  assert.ok(exclPass.reason_codes.includes("scoped_rejection_verified"));
  assert.equal(exclPass.scope, SYNTHETIC_CHARGE_BALANCE_RULE.rejection_scope);
  assert.ok(exclPass.deterministic_summary.toLowerCase().includes("no particular side reaction"));
  assert.notEqual(nonExclPass.status, "falsified");
  assert.equal(nonExclPass.status, "active");

  // Removing complete_o2_recovery must block rejection while keeping nonexclusive claim compatible
  const intsNoRecovery = replicateInts.map((r) => ({
    ...r,
    verified_checks: (r.verified_checks ?? []).filter((c) => c !== "complete_o2_recovery"),
    verified_assumptions: (r.verified_assumptions ?? []).filter((a) => a !== "complete_o2_recovery"),
  }));
  const exclNoRecovery = evaluateAdmissibleClaimUpdate({
    hypothesisId: "H_excl_oer",
    hypothesis: hExclusive,
    allIntegrations: intsNoRecovery,
  });
  const nonExclNoRecovery = evaluateAdmissibleClaimUpdate({
    hypothesisId: "H_cat_nonexcl",
    hypothesis: hNonExclusive,
    allIntegrations: intsNoRecovery,
  });
  assert.notEqual(exclNoRecovery.status, "falsified");
  assert.ok(exclNoRecovery.reason_codes.includes("missing_o2_recovery_check"));
  assert.notEqual(nonExclNoRecovery.status, "falsified");
});

test("Gate 1 single-source decision consistency across skipped-refinement, edited-protocol, resumed, and final-cycle paths", async () => {
  const { testbed, p7 } = buildFallbackRoundObservations();
  const db = new ScientificMemoryDB();
  const provider = new ManualUploadProvider();
  const cfg = createCampaignConfig({
    scientific_question: "Does conditioning persistence survive clean-cell transfer?",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "consistency-test-double",
    total_cost_budget: 10,
    total_time_budget_hr: 10,
    remaining_cost_budget: 10,
    remaining_time_budget_hr: 10,
    max_cycles: 2,
  });
  db.createCampaign(cfg);

  const meta: LLMCallMeta = {
    model_id: "consistency-test-double",
    prompt_hash: "cons_test",
    input_tokens: 10,
    output_tokens: 10,
    latency_ms: 0,
  };

  let cycle2Abstained = false;
  const llm: LLMClient = {
    model_id: "consistency-test-double",
    async generateStructured<T>(input: Parameters<LLMClient["generateStructured"]>[0]): Promise<[T, LLMCallMeta]> {
      if (input.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H_a",
                statement: "Mechanism A holds.",
                kind: "physical_mechanism",
                assumptions: ["Assumption A"],
                falsifiers: ["Counter A"],
                coexists_with: ["H_b"],
                rationale: "Initial A.",
              },
              {
                hypothesis_id: "H_b",
                statement: "Side current / artefact B holds.",
                kind: "confounder",
                assumptions: ["Assumption B"],
                falsifiers: ["Counter B"],
                coexists_with: ["H_a"],
                rationale: "Initial B.",
              },
            ],
            open_questions: ["Post-transfer O2 unresolved."],
          } as T,
          meta,
        ];
      }
      if (input.role === "adversarial_critic") {
        return [
          {
            additional_hypotheses: [],
            potential_confounders: [],
            missing_controls: [],
            measurement_limitations: [],
            suggested_protocol_gap: "",
          } as T,
          meta,
        ];
      }
      if (input.role === "prediction_matrix" || input.role === "reprediction_modified") {
        const pidsInPrompt = [...input.userPrompt.matchAll(/^- (P\w+):/gm)].map((m) => m[1]);
        const targetProtoMatch = input.userPrompt.match(/Protocol:\s*(P\w+)/);
        const targetPids =
          pidsInPrompt.length > 0
            ? pidsInPrompt
            : targetProtoMatch
              ? [targetProtoMatch[1]]
              : [p7.protocol_id];
        const predictions = ["H_a", "H_b"].flatMap((hid) =>
          targetPids.map((pid) => ({
            hypothesis_id: hid,
            protocol_id: pid,
            expected_outcome: hid === "H_b" && pid === p7.protocol_id ? "lower" : "unchanged",
            reasoning: "Conditional forecast.",
          }))
        );
        return [{ predictions, ambiguity_notes: [] } as T, meta];
      }
      if (input.role === "sequential_refinement") {
        cycle2Abstained = true;
        return [
          {
            revisions: [
              {
                hypothesis_id: "H_a",
                new_status: "falsified",
                updated_statement: "Mechanism A holds.",
                updated_assumptions: ["Assumption A"],
                updated_falsifiers: ["Counter A"],
                revision_rationale: "Model prematurely proposes falsified while recommending abstention.",
              },
            ],
            new_hypotheses: [],
            interpretation_summary: "Model abstains on cycle 2.",
            unresolved_uncertainties: ["Post-transfer O2 still unmeasured."],
            recommend_abstention: true,
            abstention_reason: "Insufficient evidence to eliminate Mechanism A.",
          } as T,
          meta,
        ];
      }
      throw new Error(`Unexpected role: ${input.role}`);
    },
  };

  const orch = new DiscoveryOrchestrator({
    db,
    llm,
    testbed,
    provider,
    campaignId: cfg.campaign_id,
  });

  // Start -> modify protocol (edited-protocol path) -> approve -> manual upload -> cycle 2 skipped-refinement stops campaign
  let st = await orch.invokeStart();
  st = await orch.invokeResume({ action: "modify", protocol_id: p7.protocol_id, override_params: {} });
  assert.equal(st.pending_interrupt?.request.prediction_version, 2);
  const reqId = String(st.pending_interrupt!.request.request_id);
  st = await orch.invokeResume({ action: "approve" });
  provider.submitForRequest(reqId, {
    protocol_id: p7.protocol_id,
    observable_name: p7.observable_name,
    observable_value: 0.25,
    observable_unit: p7.observable_unit,
    baseline_value: 0.99,
    uncertainty: 0.03,
    control_passed: true,
    operating_conditions: st.pending_interrupt!.request.intervention_params,
  });
  st = await orch.invokeResume({ uploaded: true });

  assert.equal(cycle2Abstained, true);
  assert.equal(st.done, true);
  const finalCampaign = db.getCampaign(cfg.campaign_id)!;
  const latestHyps = db.getLatestHypotheses(cfg.campaign_id);
  const qState = deriveScientificQuestionState({
    campaign: finalCampaign,
    hypotheses: latestHyps,
    evidence: db.listEvidence(cfg.campaign_id),
    requests: db.listExperimentRequests(cfg.campaign_id),
    integrations: db.listIntegrationResults(cfg.campaign_id),
  });

  // Even when refinement recommends abstention & stops campaign early, deterministic decision source governs
  const hA = latestHyps.find((h) => h.hypothesis_id === "H_a")!;
  assert.notEqual(hA.status, "falsified");
  assert.ok(finalCampaign.resolution_summary.includes(qState.bounded_conclusion));
  db.close();
});


