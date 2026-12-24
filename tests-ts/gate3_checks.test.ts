import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import test from "node:test";
import { createApp } from "../server.ts";
import { ScientificMemoryDB, SimulatorStateStore } from "../src/server/db.ts";
import { readCampaign } from "../src/Dashboard.tsx";
import type { LLMCallMeta, LLMClient } from "../src/server/llm.ts";
import { ManualUploadProvider } from "../src/server/providers/replay_manual.ts";
import { getNiFeTestbedSpec } from "../src/server/providers/ni_fe_spec.ts";
import { DiscoveryOrchestrator } from "../src/server/graph.ts";
import { GeminiUsageLimiter } from "../src/server/security.ts";
import { createCampaignConfig } from "../src/server/schemas.ts";

async function startServer(options?: Parameters<typeof createApp>[0]) {
  const created = createApp(options);
  const srv = http.createServer(created.app);
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  return {
    baseUrl,
    ...created,
    close: () => new Promise<void>((resolve, reject) => srv.close((err) => (err ? reject(err) : resolve()))),
  };
}

function makeGate3Llm(promptCapture: string[]): LLMClient {
  const meta: LLMCallMeta = {
    model_id: "gate3-offline-double",
    prompt_hash: "gate3_hash",
    input_tokens: 12,
    output_tokens: 12,
    latency_ms: 0,
  };
  return {
    model_id: "gate3-offline-double",
    async generateStructured<T>(input: Parameters<LLMClient["generateStructured"]>[0]): Promise<[T, LLMCallMeta]> {
      promptCapture.push(`${input.systemPrompt}\n${input.userPrompt}`);
      if (input.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H_persist",
                statement: "Fe incorporated during conditioning persists after clean-cell transfer.",
                kind: "physical_mechanism",
                assumptions: ["Clean transfer cell"],
                falsifiers: ["Post-transfer O2 rate matches sham control"],
                coexists_with: [],
                rationale: "Persistence mechanism.",
              },
              {
                hypothesis_id: "H_carryover",
                statement: "Working-cell carryover Fe drives elevated apparent activity.",
                kind: "artefact",
                assumptions: ["Residual Fe retained on rinse"],
                falsifiers: ["Clean blank matches baseline while transfer stays high"],
                coexists_with: [],
                rationale: "Carryover artefact.",
              },
            ],
            open_questions: ["Post-transfer O2 contrast needed."],
          } as T,
          meta,
        ];
      }
      if (input.role === "adversarial_critic") {
        return [
          {
            additional_hypotheses: [],
            potential_confounders: ["Carryover"],
            missing_controls: [],
            measurement_limitations: [],
            suggested_protocol_gap: "",
          } as T,
          meta,
        ];
      }
      if (input.role === "prediction_matrix" || input.role === "reprediction_modified") {
        const pids = [...input.userPrompt.matchAll(/^- (P\w+):/gm)].map((m) => m[1]);
        const target = pids.length > 0 ? pids : ["P4_group_b_transfer_clean_o2"];
        return [
          {
            predictions: ["H_persist", "H_carryover"].flatMap((hid) =>
              target.map((pid) => ({
                hypothesis_id: hid,
                protocol_id: pid,
                expected_outcome:
                  pid === "P4_group_b_transfer_clean_o2"
                    ? hid === "H_persist"
                      ? "higher"
                      : "unchanged"
                    : "unchanged",
                reasoning: "Offline deterministic fixture.",
              }))
            ),
            ambiguity_notes: [],
          } as T,
          meta,
        ];
      }
      if (input.role === "sequential_refinement") {
        return [
          {
            revisions: [
              {
                hypothesis_id: "H_persist",
                new_status: "falsified",
                updated_statement: "Fe incorporated during conditioning persists after clean-cell transfer.",
                updated_assumptions: ["Clean transfer cell"],
                updated_falsifiers: ["Post-transfer O2 rate matches sham control"],
                revision_rationale: "Adversarial LLM proposal that must be ignored by deterministic ledger.",
              },
            ],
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
  };
}

test("Gate 3 offline HTTP campaign lifecycle: no leakage, reject blocks execution, restart survival, and API/UI/export share one ledger", async () => {
  const db = new ScientificMemoryDB();
  const simStateStore = new SimulatorStateStore();
  const prompts: string[] = [];
  const usageLimiter = new GeminiUsageLimiter({ maxCallsPerMinute: 60, maxCallsPerHour: 200, maxCallsPerCampaign: 40 });

  const srv1 = await startServer({
    db,
    simStateStore,
    usageLimiter,
    getEnvPasscode: () => "gate3-passcode",
    generateEnvironmentSeed: () => 135792468,
    createLlmClient: () => makeGate3Llm(prompts),
  });

  let token = "";
  let cid = "";
  let lastStreamFrame: Record<string, unknown> | null = null;

  try {
    const loginRes = await fetch(`${srv1.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "gate3-passcode" }),
    });
    assert.equal(loginRes.status, 200);
    token = (await loginRes.json()).token;

    const authHeaders = {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    };

    // Start campaign with live NDJSON stream
    const createRes = await fetch(`${srv1.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: {
        ...authHeaders,
        Accept: "application/x-ndjson",
      },
      body: JSON.stringify({
        scientific_question:
          "Does Fe conditioning advantage persist after transfer to purified low-Fe electrolyte?",
        cost_budget: 12,
        time_budget: 16,
        max_cycles: 2,
      }),
    });
    assert.equal(createRes.status, 200);

    const leakPattern = /135792468|k_up_L_mol_s|k_diss_per_s|carryover_fraction|faradaic_eff_prep|drift_o2_per_run|scenario_id":"S\d/;
    cid = await readCampaign(createRes, (frame) => {
      lastStreamFrame = frame as unknown as Record<string, unknown>;
      assert.doesNotMatch(JSON.stringify(frame), leakPattern);
    });
    assert.ok(cid);
    assert.ok(lastStreamFrame);

    // Active GET with reveal=true & active export must NOT reveal hidden environment parameters
    const activeGet = await (
      await fetch(`${srv1.baseUrl}/api/campaigns/${cid}?reveal=true`, { headers: authHeaders })
    ).json();
    assert.equal(activeGet.campaign.status, "active");
    assert.equal(activeGet.revealed_environment, null);
    assert.equal(activeGet.revealed_scenario, null);
    assert.doesNotMatch(JSON.stringify(activeGet), leakPattern);

    const activeExport = await (
      await fetch(`${srv1.baseUrl}/api/campaigns/${cid}/export`, { headers: authHeaders })
    ).json();
    assert.equal(activeExport.revealed_environment, null);
    assert.doesNotMatch(JSON.stringify(activeExport), leakPattern);

    // Reject first proposed protocol and confirm zero execution + zero cost charge
    const firstProto = String(activeGet.pending_interrupt.request.protocol_id);
    const budgetBeforeReject = activeGet.campaign.remaining_cost_budget;
    const rejectRes = await fetch(`${srv1.baseUrl}/api/campaigns/${cid}/resume`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ payload: { action: "reject", note: "Skip this protocol for audit" } }),
    });
    assert.equal(rejectRes.status, 200);

    const afterReject = await (
      await fetch(`${srv1.baseUrl}/api/campaigns/${cid}`, { headers: authHeaders })
    ).json();
    assert.equal(afterReject.evidence.length, 0);
    assert.equal(afterReject.campaign.remaining_cost_budget, budgetBeforeReject);
    assert.ok(afterReject.pending_interrupt, "Alternative proposal must be generated after reject");
    assert.notEqual(afterReject.pending_interrupt.request.protocol_id, firstProto);
  } finally {
    await srv1.close();
  }

  // Simulate process/server restart against persisted DB & SimulatorStateStore
  const srv2 = await startServer({
    db,
    simStateStore,
    usageLimiter,
    getEnvPasscode: () => "gate3-passcode",
    createLlmClient: () => makeGate3Llm(prompts),
  });

  try {
    const loginRes2 = await fetch(`${srv2.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "gate3-passcode" }),
    });
    const token2 = (await loginRes2.json()).token;
    const authHeaders2 = {
      Authorization: `Bearer ${token2}`,
      "Content-Type": "application/json",
    };

    // Pending approval survives restart!
    const afterRestart = await (
      await fetch(`${srv2.baseUrl}/api/campaigns/${cid}`, { headers: authHeaders2 })
    ).json();
    assert.ok(afterRestart.pending_interrupt, "Pending approval must survive restart");

    // Approve cycle 1 -> run cycle 2 -> approve cycle 2 -> campaign reaches max_cycles=2
    let current = afterRestart;
    let safety = 0;
    while (current.campaign.status === "active" && current.pending_interrupt && safety < 5) {
      safety += 1;
      const res = await fetch(`${srv2.baseUrl}/api/campaigns/${cid}/resume`, {
        method: "POST",
        headers: authHeaders2,
        body: JSON.stringify({ payload: { action: "approve" } }),
      });
      assert.equal(res.status, 200);
      current = await (
        await fetch(`${srv2.baseUrl}/api/campaigns/${cid}?reveal=true`, { headers: authHeaders2 })
      ).json();
    }

    assert.notEqual(current.campaign.status, "active");
    // Only AFTER termination are hidden parameters revealed (without categorical scenario forced on continuous env)
    assert.ok(current.revealed_environment);
    assert.equal(current.revealed_environment.seed, 135792468);
    assert.equal(current.revealed_scenario, null);

    // Fetch export & compare single-source ledger consistency across API GET and Export JSON
    const exported = await (
      await fetch(`${srv2.baseUrl}/api/campaigns/${cid}/export`, { headers: authHeaders2 })
    ).json();

    assert.deepEqual(exported.claim_updates, current.claim_updates);
    assert.deepEqual(exported.question_state, current.question_state);
    assert.deepEqual(exported.experiment_plan.partial_attainable_plan, current.experiment_plan.partial_attainable_plan);
    assert.deepEqual(exported.evidence_records.length, current.evidence.length);
    assert.equal(exported.campaign.remaining_cost_budget, current.campaign.remaining_cost_budget);
    assert.equal(exported.campaign.remaining_time_budget_hr, current.campaign.remaining_time_budget_hr);

    // Ensure prompts sent to LLM never contained hidden physical parameter keys or seeds
    const allPromptText = prompts.join("\n");
    assert.doesNotMatch(allPromptText, /135792468|k_up_L_mol_s|k_diss_per_s|carryover_fraction/);

    // Verify offline benchmark suite endpoint works via HTTP without LLM
    const bmkRes = await fetch(`${srv2.baseUrl}/api/benchmarks/run`, {
      method: "POST",
      headers: authHeaders2,
      body: JSON.stringify({ scenarios: ["S1_dominant_prep", "S4_carryover_artefact"] }),
    });
    assert.equal(bmkRes.status, 200);
    const bmkJson = await bmkRes.json();
    assert.equal(bmkJson.new_runs.length, 2);

    const bmkLiveBlocked = await fetch(`${srv2.baseUrl}/api/benchmarks/run`, {
      method: "POST",
      headers: authHeaders2,
      body: JSON.stringify({ scenarios: ["S1_dominant_prep"], include_llm: true }),
    });
    assert.equal(bmkLiveBlocked.status, 400);
  } finally {
    await srv2.close();
  }
});

test("Gate 3 debits actual_cost/duration_hr when positive and prevents duplicate charges", async () => {
  const db = new ScientificMemoryDB();
  const provider = new ManualUploadProvider();
  const testbed = getNiFeTestbedSpec();
  const cfg = createCampaignConfig({
    scientific_question: "Does conditioning advantage persist after transfer?",
    testbed_id: testbed.testbed_id,
    provider_type: "manual_upload",
    scenario_id: null,
    model_id: "cost-double",
    total_cost_budget: 10,
    total_time_budget_hr: 10,
    remaining_cost_budget: 10,
    remaining_time_budget_hr: 10,
    max_cycles: 2,
  });
  db.createCampaign(cfg);

  const prompts: string[] = [];
  const orch = new DiscoveryOrchestrator({
    db,
    llm: makeGate3Llm(prompts),
    testbed,
    provider,
    campaignId: cfg.campaign_id,
  });

  let st = await orch.invokeStart();
  const req = st.pending_interrupt!.request;
  const reqId = String(req.request_id);
  st = await orch.invokeResume({ action: "approve" });
  assert.equal(st.pending_interrupt?.type, "manual_evidence_required");

  // Upload evidence with explicit actual_cost = 3.75 and actual_duration_hr = 4.25
  provider.submitForRequest(reqId, {
    protocol_id: req.protocol_id,
    observable_name: req.observable_name,
    observable_unit: req.observable_unit,
    observable_value: 14.5,
    baseline_value: 5.2,
    uncertainty: 0.45,
    control_passed: true,
    actual_cost: 3.75,
    actual_duration_hr: 4.25,
    operating_conditions: { transfer_to_clean: true, conditioning_time_s: 3600 },
  });
  st = await orch.invokeResume({ uploaded: true });

  const updated = db.getCampaign(cfg.campaign_id)!;
  assert.equal(updated.remaining_cost_budget, 6.25);
  assert.equal(updated.remaining_time_budget_hr, 5.75);

  // Calling recordExecution again for same request must be an idempotent no-op
  const ev = db.listEvidence(cfg.campaign_id)[0];
  const savedReq = db.getExperimentRequest(reqId)!;
  db.recordExecution(savedReq, ev);
  const afterDup = db.getCampaign(cfg.campaign_id)!;
  assert.equal(afterDup.remaining_cost_budget, 6.25);
  assert.equal(afterDup.remaining_time_budget_hr, 5.75);
});
